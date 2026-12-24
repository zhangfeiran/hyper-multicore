# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check joint replay ownership with real Torch checkpoint hooks and CPU stand-ins for device kernels."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from hyper_multicore.modules.mega_moe.backends.bf16 import autograd as op
from hyper_multicore.modules.mega_moe.frozen_bank import FrozenBankJoint
from hyper_multicore.modules.mega_moe.hot_replica.checkpoint import ReplayCheckpoint, route_record
from hyper_multicore.modules.mega_moe.route import RouteMetadata
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.workspace import MegaMoeWorkspace, _spec_workspace_bytes


def _workspace():
    return MegaMoeWorkspace(
        shared=True, event_counter_bytes=4, expert_buffer=torch.empty(8, 4), backward_expert_buffer=torch.empty(8, 4),
        routed_buffer=torch.empty(6, 4), gmm_workspace=torch.empty(1), swiglu_grad_workspace=torch.empty(1),
        forward_event_counters=torch.empty(4), backward_event_counters=torch.empty(4), completion_event=Mock(),
    )


def test_joint_receive_area_follows_shared_resource_configuration(monkeypatch):
    opts = dict(local_num_tokens=128, hidden_size=4096, intermediate_size=1536,
                num_experts=512, top_k=8, ep_size=16, auto_tokens=True, dispatch_mode="push",
                dispatch_split=128, combine_split=128, initial_capacity_factor=None, capacity_growth_factor=None)
    monkeypatch.delenv("HMC_A3_JOINT_REPLAY_BUFFERS", raising=False)
    monkeypatch.delenv("HMC_A3_SKIP_FIRST_F_SAVE", raising=False)
    assert not FrozenBankJoint._resolve_specification(opts)["joint_replay_buffers"]
    monkeypatch.setenv("HMC_A3_SKIP_FIRST_F_SAVE", "1")
    assert FrozenBankJoint._resolve_specification(opts)["joint_replay_buffers"]
    monkeypatch.setenv("HMC_A3_JOINT_REPLAY_BUFFERS", "0")
    assert not FrozenBankJoint._resolve_specification(opts)["joint_replay_buffers"]


def test_joint_receive_area_survives_rebind_and_prevents_restart_during_handoff(monkeypatch):
    spec = MegaMoeSpec(3, 4, 2, 2, 2, 1.25, 8, 1, None, 0, 24, joint_replay_buffers=True)
    opts = vars(spec)
    normal = _spec_workspace_bytes(dict(opts, joint_replay_buffers=False), torch.bfloat16, receive_capacity=8)
    joint = _spec_workspace_bytes(opts, torch.bfloat16, receive_capacity=8)
    ws = _workspace()
    targets = dict(ws._allocation_specs(spec, torch.bfloat16, 8))
    extra = targets["backward_expert_buffer"]
    assert joint - normal == 8 * 4 * 2 + extra.alignment_bytes - 1
    tensors = tuple(torch.empty(a.shape, dtype=a.dtype) for a in targets.values())
    ws.bind_restarted_allocations(spec, torch.bfloat16, "cpu", 8, tensors)
    assert ws.backward_expert_buffer.shape == ws.expert_buffer.shape
    assert ws.backward_expert_buffer.data_ptr() != ws.expert_buffer.data_ptr()
    first, second, owner = Mock(), Mock(), object()
    monkeypatch.setattr(torch.npu, "current_stream", lambda *_: first)
    ws.claim()
    ws.reserve_replay(owner)
    ws.release()
    assert not ws.can_close()
    with pytest.raises(RuntimeError, match="active workspace"):
        ws.validate_restart_allocations(spec, torch.bfloat16, 8, ())
    with pytest.raises(RuntimeError, match="ownership"):
        ws.claim()
    monkeypatch.setattr(torch.npu, "current_stream", lambda *_: second)
    ws.claim(replay_owner=owner)
    second.wait_event.assert_called_once_with(ws.completion_event)
    ws.release()
    assert ws.can_close()


@pytest.mark.parametrize("case", [
    "borrow", "disabled", "other_consumer", "failed_unpack", "claimed", "no_pack", "retained", "multiple",
])
def test_joint_checkpoint_buffers(monkeypatch, case):
    """A token-wise linear expert makes dX, both dW and dProb independently checkable."""
    ws = _workspace()
    spec = MegaMoeSpec(3, 4, 2, 2, 2, 1.25, 8, 1, None, 0, 24, auto_tokens=True,
                       expert_weight_layout="EOI", joint_replay_buffers=case != "disabled")
    plan = SimpleNamespace(spec=spec, reuse_backward_dispatch=True, weight_grad_dtype=None,
                           gmm1_recompute_config=None, gmm2_recompute_config=None,
                           event_counter_bytes=None, bwd_runtime_config_tensor=None)
    meta = RouteMetadata(*(torch.zeros(1, dtype=torch.int64) for _ in range(6)),
                         torch.tensor([3, 6]), 6, all_experts_active=True)
    ids = torch.tensor([[0, 1]] * 3, dtype=torch.int32)
    mapping = torch.arange(6, dtype=torch.int32)
    stream = Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda *_: stream)
    monkeypatch.setattr(op, "_checkpoint_storage_supported", lambda *_: True)
    monkeypatch.setattr(op, "_skip_first_forward_save",
                        lambda *_: case != "no_pack" and torch._C._current_graph_task_id() == -1)
    monkeypatch.setattr(op, "_with_frozen_bank", lambda *_: None)
    seen = []

    def launch_forward(plan, meta, rows, w1, w2, execution, **kwargs):
        execution.dispatch[:6].copy_(rows)
        execution.combine.copy_(rows * w1 * w2)
        execution.intermediates.up_proj.zero_()
        execution.intermediates.activation.zero_()

    def unpermute(rows, indices, probs):
        return (rows.view(3, 2, 4) * probs.unsqueeze(-1)).sum(1)

    def unpermute_grad(rows, dy, indices, probs, source, dp):
        assert rows.data_ptr() != source.data_ptr()
        seen.append(rows.data_ptr() == ws.routed_buffer.data_ptr())
        dp.copy_((rows.view(3, 2, 4) * dy.unsqueeze(1)).sum(-1))
        source.copy_((dy.unsqueeze(1) * probs.unsqueeze(-1)).view(6, 4))

    def launch_backward(plan, saved, source, execution, **kwargs):
        assert execution.dispatch is (ws.backward_expert_buffer if spec.joint_replay_buffers else ws.expert_buffer)
        seen.append(saved.dispatch.data_ptr() == ws.expert_buffer.data_ptr())
        execution.dispatch[:6].copy_(source)
        dx = execution.dispatch[:6] * saved.weight1 * saved.weight2
        dw = (execution.dispatch[:6] * saved.dispatch).sum()
        execution.intermediates.grad_weight1.copy_(dw * saved.weight2)
        execution.intermediates.grad_weight2.copy_(dw * saved.weight1)
        execution.grad_x.copy_(dx)

    monkeypatch.setattr(op, "_launch_forward_kernel", launch_forward)
    monkeypatch.setattr(op, "_launch_backward_kernel", launch_backward)
    monkeypatch.setattr(op, "load_torch_npu", lambda: SimpleNamespace(npu_moe_token_unpermute=unpermute))
    monkeypatch.setattr(op.multicore_ops, "mega_moe_unpermute_grad_out", unpermute_grad)
    monkeypatch.setattr(op.multicore_ops, "moe_token_permute_grad", lambda dx, *args: dx.view(3, 2, 4).sum(1))

    def block(x, w1, w2, probs):
        record, replay = route_record(ws, executor=ws)
        if case == "multiple":
            route_record(ws, executor=ws)
        route = SimpleNamespace(metadata=meta, checkpoint_record=record, unpermute_mapping=mapping,
                                routed_tokens=x.detach().repeat_interleave(2, dim=0))
        claimed = case == "claimed"
        if claimed:
            ws.claim()
        try:
            y = op.execute_mega_moe_with_permutation(
                x, ids, w1, w2, route, plan, ws, topk_weights=probs,
                frozen_weights=(w1.detach(), w2.detach()), workspace_claimed=claimed,
            )
        finally:
            if claimed:
                ws.release()
        if replay and case == "failed_unpack":
            assert ws.replay_owner is record.replay_key
            raise RuntimeError("interrupted replay")
        return y.square() if case == "other_consumer" else y

    inputs = [torch.arange(12.).view(3, 4), torch.tensor([2.]), torch.tensor([3.]),
              torch.tensor([[0.25, 0.75]] * 3)]
    for value in inputs:
        value.requires_grad_()
    tape = ReplayCheckpoint(lambda: 1)
    with set_checkpoint_early_stop(False):
        out = checkpoint(block, *inputs, use_reentrant=False, context_fn=tape.contexts)
    ws.expert_buffer.fill_(float("nan"))
    ws.routed_buffer.fill_(float("nan"))
    if case == "failed_unpack":
        with pytest.raises(RuntimeError, match="interrupted replay"):
            out.sum().backward()
    else:
        x, w1, w2, probs = inputs
        reference = (x[:, None, :] * w1 * w2 * probs[..., None]).sum(1)
        if case == "other_consumer":
            reference = reference.square()
        torch.testing.assert_close(out, reference)
        actual = torch.autograd.grad(out.sum(), inputs, retain_graph=case == "retained")
        expected = torch.autograd.grad(reference.sum(), inputs)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert seen == [case in ("borrow", "claimed", "no_pack")] * 2
    assert ws.replay_owner is None and not ws.in_use
    ws.claim()
    ws.release()
