# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Exercise the public policy, pruned native queues and real PyTorch checkpoint hooks."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from hyper_multicore import MegaMoeActivationPolicy, MegaMoeExperts, mega_moe_checkpoint_contexts
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import module as moe_module
from hyper_multicore.modules.mega_moe.backends.bf16.plan import _build_runtime_artifacts, _build_task_values
from hyper_multicore.modules.mega_moe.backends.mxfp8 import execution as mx
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.checkpoint import checkpoint_invocation
from hyper_multicore.modules.mega_moe.replay import ACTIVATION_GMM2, build_stage_replay, replay_stages
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType, validate_runtime_config
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.gmm import GroupedMatmulTaskMode


def test_public_policy_and_validation():
    policy = MegaMoeActivationPolicy(dispatch="offload", gmm1="recompute")
    layer = MegaMoeExperts(hidden_size=128, intermediate_size=64, num_experts=4, top_k=2, activation_policy=policy)
    assert layer.activation_policy == policy
    with pytest.raises(ValueError, match="gmm1"):
        MegaMoeActivationPolicy(gmm1="swap-out-weights")
    with pytest.raises(TypeError, match="activation_policy"):
        MegaMoeExperts(hidden_size=128, intermediate_size=64, num_experts=4, top_k=2, activation_policy="recompute")


def test_explicit_stage_policy_takes_precedence_over_post8_projection_flags(monkeypatch):
    for stage in ("GMM1", "GMM2"):
        monkeypatch.setenv(f"HYPER_MULTICORE_MEGA_MOE_RECOMPUTE_{stage}", "1")
    options = dict(hidden_size=128, intermediate_size=64, num_experts=4, top_k=2)
    for policy in (None, MegaMoeActivationPolicy(), MegaMoeActivationPolicy(gmm1="offload")):
        layer = MegaMoeExperts(**options, activation_policy=policy)
        try:
            spec = layer._resource_group.specification
            assert (spec["recompute_gmm1"], spec["recompute_gmm2"]) == (policy is None, policy is None)
            assert layer.activation_policy == (policy or MegaMoeActivationPolicy())
        finally:
            layer.close()


@pytest.mark.parametrize("mode", ["push", "pull"])
def test_hot_replica_keeps_post8_checkpoint_ownership(monkeypatch, mode):
    monkeypatch.setattr(moe_module, "_resolve_ep_size", lambda group: 2)
    monkeypatch.setenv("HYPER_MULTICORE_MEGA_MOE_RECOMPUTE_GMM1", "1")
    monkeypatch.setenv("HYPER_MULTICORE_MEGA_MOE_RECOMPUTE_GMM2", "1")
    tuning = MegaMoeTuningOptions(expert_placement=HotReplicaPlanner(), dispatch_mode=mode)
    options = dict(hidden_size=128, intermediate_size=64, num_experts=4, top_k=2, tuning_options=tuning)
    layer = MegaMoeExperts(**options)
    try:
        spec = layer._resource_group.specification
        assert not layer.activation_policy.enabled and not spec["recompute_gmm1"] and not spec["recompute_gmm2"]
        value = torch.ones(1)
        with mega_moe_checkpoint_contexts()[0], pytest.raises(ValueError, match="ordinary expert placement"):
            checkpoint_invocation(layer, None, value, value, value, (), None)
        with pytest.raises(ValueError, match="ordinary expert placement"):
            MegaMoeExperts(**options, activation_policy=MegaMoeActivationPolicy(activation="offload"))
    finally:
        layer.close()


@pytest.mark.parametrize("precision,arch", [("bf16", 2201), ("bf16", 3510), ("mxfp8", 3510)])
@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("projections", ["keep", "recompute"])
def test_native_slices(precision, arch, mode, projections):
    policy = MegaMoeActivationPolicy(dispatch="recompute", gmm1=projections, activation="recompute", gmm2=projections)
    spec = MegaMoeSpec(128, 512, 128, 8, 2, 1.25, 256, 2, None, 1, 4, dispatch_mode=mode,
                       precision=precision, architecture=arch, activation_policy=policy)
    if precision == "mxfp8":
        full = build_mxfp8_runtime(spec, forward=True)
        graph, config = full.graph, full.config
    else:
        graph, config, _, _ = _build_runtime_artifacts(spec)
    stages = replay_stages(spec)
    assert (ACTIVATION_GMM2 in stages) == (projections == "recompute")
    assert ("activation" in stages) == (projections == "keep")
    for stage, nodes in stages.items():
        replay = build_stage_replay(spec, graph, config, stage, nodes)
        validate_runtime_config(replay, _build_task_values(spec), spec.num_cube_cores)
        assert serialize_runtime_config(replay)
        tasks = replay.all_tasks[:replay.task_num]
        assert len(tasks) >= sum(graph.get_op(name).task_num for name in nodes) > 0
        if stage == "activation" and precision == "bf16":
            assert all(t.task_type == TaskType.TASK_SWI_GLU and t.inputs[0].input_position == 2 for t in tasks)
        transport = [t for t in tasks if t.task_type in (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, TaskType.TASK_SHMEM_GET_MEM)]
        assert bool(transport) == (stage in ("dispatch", "gmm2", ACTIVATION_GMM2))
        assert bool(replay.ready_event) == bool(transport)
        assert bool(replay.completion_event) == (bool(transport) and mode == "pull")
        if stage == "dispatch" and precision == "bf16":
            waits = {t.dependent_event for t in tasks if t.task_type == TaskType.TASK_TERMINATE}
            assert len(waits) == spec.local_experts
            assert all(replay.all_event_num_triggers[e] > 0 for e in waits)
        if precision == "mxfp8" and stage in ("dispatch", "activation", ACTIVATION_GMM2):
            quant = [t for t in tasks if t.task_type in (143, 145)]
            assert quant and all(t.num_outputs == (4 if projections == "recompute" else 2) for t in quant)
            port = 18 if stage == "dispatch" else 21
            assert all(t.outputs[t.num_outputs - 2].input_position == port for t in quant)
        if stage == ACTIVATION_GMM2:
            activation = [t for t in tasks if t.task_type in (TaskType.TASK_SWI_GLU, TaskType.TASK_MX_SWIGLU_QUANT)]
            down = [t for t in tasks if t.task_type in (TaskType.TASK_GROUPED_MATMUL, TaskType.TASK_MX_GMM)]
            assert all(t.dependent_event == EVENT_INVALID_ID for t in activation)
            assert {t.dependent_event for t in down} == {t.trigger_event for t in activation}
            assert {t.dependent_event for t in transport} == {t.trigger_event for t in down}
            assert len({t.trigger_event for t in activation}) == spec.local_experts
            assert {t.inputs[0].input_position for t in activation} == ({2} if precision == "bf16" else {7})
            assert {t.inputs[0].input_position for t in down} == {8}
            if config.queue_layout:
                assert [(q.ready_depth, q.wait_mode, q.poll_interval_us) for q in replay.worker_queues] == [
                    (q.ready_depth, q.wait_mode, q.poll_interval_us) for q in config.worker_queues]
        if stage in ("gmm1", "activation"):
            assert all(t.dependent_event == EVENT_INVALID_ID for t in tasks)


def test_batched_down_projection_waits_for_every_activation_in_the_fused_tail():
    spec = MegaMoeSpec(128, 512, 128, 8, 2, 1.25, 256, 2, None, 0, 4, batch_experts=True,
                       activation_policy=MegaMoeActivationPolicy(activation="recompute", gmm2="recompute"))
    graph, original, _, _ = _build_runtime_artifacts(spec)
    cfg = build_stage_replay(spec, graph, original, ACTIVATION_GMM2, replay_stages(spec)[ACTIVATION_GMM2])
    cube = [cfg.all_tasks[i] for i in cfg.cube_task_indices[:cfg.task_index_num[0]]]
    vector = [cfg.all_tasks[i] for i in cfg.vector_task_indices[:cfg.task_index_num[1]]]
    assert len(cube) == spec.num_cube_cores
    assert all(t.extra_value_1 == GroupedMatmulTaskMode.BATCHED for t in cube)
    first = cube[0].dependent_event
    assert all(t.dependent_event == first for t in cube)
    assert {t.trigger_event for t in vector if t.task_type == TaskType.TASK_SWI_GLU} == set(
        range(first, first + spec.local_experts))


def test_mxfp8_fused_tail_binds_both_axes_and_preserves_dw_inputs(monkeypatch):
    """Inspect the actual launch operands and the tensors passed on to TN."""
    rows, width = 65, 128
    spec = MegaMoeSpec(128, 512, width, 8, 2, 1.25, 256, 2, None, 0, 4,
                       precision="mxfp8", architecture=3510,
                       activation_policy=MegaMoeActivationPolicy(activation="recompute", gmm2="recompute"))
    payload = torch.zeros(64, dtype=torch.uint8)
    forward = SimpleNamespace(host=SimpleNamespace(buffer_count=27), gmm=payload, quant=payload)
    plan = SimpleNamespace(spec=spec, forward=forward, replay={ACTIVATION_GMM2: payload})
    metadata = SimpleNamespace(plan=plan, capacity=rows, source_rows=6)
    gate = torch.empty(rows, 2 * width, dtype=torch.bfloat16)
    routed = torch.empty(256, spec.hidden_size, dtype=torch.bfloat16)
    group = torch.tensor([0, 1, 64, 65], dtype=torch.int64)
    offsets = (group,) * 6
    inputs = (payload, payload, None, None, gate, None, torch.ones(3, 2), group, group, *offsets, *(None,) * 5)
    workspace = SimpleNamespace(routed_buffer=routed, prepare_event_counters=lambda *, forward: payload)
    w2 = SimpleNamespace(col_data=payload.clone(), col_scale=payload.clone())
    captured = []

    def launch(buffers, runtime, events, diagnostic, descriptor, *, direction):
        assert runtime is payload and events is payload and direction == "forward"
        assert descriptor.numel() == 592
        assert buffers[7] is gate and buffers[9] is w2.col_data and buffers[24] is w2.col_scale
        assert buffers[12] is routed and buffers[11].shape == (rows, spec.hidden_size)
        row, rs, col, cs = (buffers[n] for n in (8, 20, 21, 22))
        assert row.shape == col.shape == (rows, width) and row.data_ptr() != col.data_ptr()
        assert rs.shape == (rows, width // 64, 2) and cs.shape == (2 + spec.local_experts, width, 2)
        assert row.dtype == col.dtype == torch.float8_e4m3fn and rs.dtype == cs.dtype == torch.uint8
        captured.append((col, cs))

    monkeypatch.setattr(mx, "launch_mxfp8_experts", launch)
    execution = mx.MXFP8Execution(SimpleNamespace(workspace=workspace))
    restored = execution._restore_activations(routed[:3], inputs, metadata, None, w2)
    assert len(captured) == 1
    assert restored[2] is captured[0][0] and restored[3] is captured[0][1]
    assert restored[4] is gate and restored[5].data_ptr() == routed.data_ptr()
    assert restored[5].shape == (metadata.source_rows, spec.hidden_size)


def test_checkpoint_keeps_original_gradient_edges_and_replays_an_opaque_call_once():
    owner = SimpleNamespace(_planner=None)
    calls = []
    hidden = torch.randn(5, requires_grad=True)
    weight = torch.randn(5, requires_grad=True)

    def moe(value, ids, probs, weights, counts):
        calls.append(1)
        return (value * weights[0]).cos()

    def block(value):
        routed = checkpoint_invocation(owner, moe, value.sin(), value.detach(), value, (weight,), None)
        return (routed * value).sin()

    reference = block(hidden)
    expected = torch.autograd.grad(reference.sum(), (hidden, weight))
    calls.clear()
    actual = checkpoint(block, hidden, use_reentrant=False, context_fn=mega_moe_checkpoint_contexts)
    for retain in (True, False):
        gradients = torch.autograd.grad(actual.sum(), (hidden, weight), retain_graph=retain)
        assert all(torch.equal(a, b) for a, b in zip(gradients, expected))
    assert torch.equal(actual, reference)
    assert calls == [1]
