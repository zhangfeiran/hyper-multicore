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
"""BF16 device placement, large local banks and checkpoint regression."""
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeSchedulerOptions, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe.hot_replica.bf16.native import load_bridge
from tests.torch._test_mega_moe_device_route import _reject_route_readback


@contextmanager
def _ep():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        yield rank, torch.device("npu", rank)
    finally:
        dist.destroy_process_group()


def _expert(hidden, intermediate, home, top_k, planner=None, *, group=None, numerics=None, activation=None, **tuning):
    group = dist.group.WORLD if group is None else group
    return MegaMoeExperts(
        hidden_size=hidden, intermediate_size=intermediate, num_experts=home * dist.get_world_size(group),
        top_k=top_k, ep_group=group, activation=activation, numerics_options=numerics,
        tuning_options=MegaMoeTuningOptions(expert_placement=planner, **tuning),
    )


def _train(op, ids, inputs, upstream, *, counts=None):
    hidden, probs, *weights = inputs
    output = op(hidden, ids, probs, expert_weights=tuple(weights), tokens_per_expert=counts)
    return (output, *torch.autograd.grad(output, inputs, upstream))


def _compare(observed, reference, *, rtol=0, atol=0):
    for actual, expected in zip(observed, reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _receipt(rank, **fields):
    if result_dir := os.environ.get("HOT_REPLICA_TEST_RESULTS"):
        (Path(result_dir) / f"rank{rank}.json").write_text(json.dumps({"rank": rank, **fields}))


def _check_empty_partials(device):
    """The upper 32 local experts need a separate zero mask, including bit 63."""
    bridge = load_bridge()
    ids = torch.arange(64, dtype=torch.int32, device=device)
    copies = torch.stack((torch.full_like(ids, -1), ids))
    rows = torch.ones(128, dtype=torch.int64)
    rows[[0, 31, 34, 63]] = 0
    role = bridge.replica_role(copies, rows.cumsum(0).to(device), 0, False)
    scratch = torch.ones((2, 64, 64), dtype=torch.float32, device=device)
    headers = torch.zeros((2, 16), dtype=torch.int64)
    headers[:, :5] = torch.tensor([64, 64, 1, 8, 8])
    for i, projection in enumerate(scratch):
        headers[i, 12] = projection.data_ptr()
    bridge.replica_bands(role, headers.view(torch.uint8).flatten().to(device), 64, False)
    expected = rows[:64].float().view(1, 64, 1)
    torch.testing.assert_close(scratch.cpu(), expected.expand_as(scratch), atol=0, rtol=0)


def _device_replica_batches(rank, device, hidden, intermediate, home, top_k):
    """Include empty sources that must still serve as guests and an all-empty step."""
    def _sample(*shape):
        return (torch.randn(shape, device=device, dtype=torch.bfloat16) * .02).requires_grad_()

    for owner, length in ((rank, 512), (0, (511, 0, 65, 127)[rank]), (2, 1),
                          (3, (0, 191, 512, 0)[rank]), (0, 0), (rank, 512)):
        ids = torch.arange(owner * home, owner * home + top_k, dtype=torch.int32, device=device)
        x = _sample(length, hidden)
        probs = torch.rand(length, top_k, device=device).softmax(-1).requires_grad_()
        inputs = x, probs, _sample(home, hidden, 2 * intermediate), _sample(home, intermediate, hidden)
        yield ids.expand(length, top_k).contiguous(), inputs, torch.randn_like(x) * .2


def test_device_replica_training():
    """Each backward must retain its own plan when later forwards reverse the placement."""
    shape = 512, 256, 8, 8
    with _ep() as (rank, device):
        torch.manual_seed(1847 + rank)
        _check_empty_partials(device)
        for dtype in (None, "float32"):
            batches = list(_device_replica_batches(rank, device, *shape))
            options = MegaMoeNumericsOptions(partial_weight_grad_dtype=dtype, apply_probs_before_fc2=dtype is None)
            with closing(_expert(*shape, numerics=options, dispatch_mode="push")) as ordinary:
                expected = [_train(ordinary, *batch) for batch in batches]
            planner = HotReplicaPlanner(receive_capacity_percent=160)
            with closing(_expert(*shape, planner, numerics=options, dispatch_mode="push",
                                 device_route_token_bound=512)) as op:
                _train(op, *batches[0])
                with _reject_route_readback():
                    outputs = [op(x, ids, p, expert_weights=(w1, w2)) for ids, (x, p, w1, w2), _ in batches]
                    calls = zip(outputs, batches, expected, strict=True)
                    for output, (_, inputs, dy), reference in reversed(list(calls)):
                        actual = (output, *torch.autograd.grad(output, inputs, dy))
                        _compare(actual, reference, rtol=.02, atol=.002)
                owner = op._resource_group.resources.placement  # pylint: disable=protected-access
                assert owner.replica_slots_per_rank == 3
                assert owner.pool.statistics["device_gradient_tables"] == len(batches) + 1
                assert owner.pool.statistics["device_publications"] >= len(batches)
        _receipt(rank)


def test_placement_checkpoint_and_close():
    """Compare both layouts with exact training, including trusted counts and recomputation."""
    tokens, hidden, intermediate, home, top_k = 512, 512, 256, 4, 2
    with _ep() as (rank, device):
        torch.manual_seed(437 + rank)
        hidden_states = torch.randn((tokens, hidden), device=device, dtype=torch.bfloat16).requires_grad_()
        upstream = torch.randn_like(hidden_states) * .02
        ids = torch.arange(top_k, device=device, dtype=torch.int32).expand(tokens, -1).contiguous()
        counts = torch.bincount(ids.cpu().flatten().long(), minlength=home * dist.get_world_size()).int().to(device)
        probs = torch.rand(tokens, top_k, device=device).softmax(-1).requires_grad_()
        geometry = hidden, intermediate, home, top_k
        opts = MegaMoeNumericsOptions(partial_weight_grad_dtype="float32")
        for transpose in (False, True):
            def _weight(rows, columns, eoi=transpose):
                shape = (home, columns, rows) if eoi else (home, rows, columns)
                return (torch.randn(shape, device=device, dtype=torch.float32) * .02).requires_grad_()

            inputs = hidden_states, probs, _weight(hidden, 2 * intermediate), _weight(intermediate, hidden)
            with closing(_expert(*geometry, numerics=opts, dispatch_mode="push")) as reference:
                expected = _train(reference, ids, inputs, upstream, counts=counts)
            with closing(_expert(*geometry, HotReplicaPlanner(receive_capacity_percent=160),
                                 numerics=opts, dispatch_mode="push", device_route_token_bound=tokens)) as op:
                def _call(x, p, first, second, executor=op):
                    return executor(x, ids, p, expert_weights=(first, second), tokens_per_expert=counts)

                output = checkpoint(_call, *inputs, use_reentrant=False)
                actual = (output, *torch.autograd.grad(output, inputs, upstream))
                _compare(actual, expected, rtol=.02, atol=.002)
                for grad, ref in zip(actual[-2:], expected[-2:], strict=True):
                    # Casting BF16 back to FP32 would pass the dtype check alone.
                    assert grad.dtype == ref.dtype == torch.float32
                    assert torch.linalg.vector_norm(grad - ref) <= 1e-5 * torch.linalg.vector_norm(ref)
                pool = op._resource_group.resources.placement.pool  # pylint: disable=protected-access
                assert pool.statistics["device_publications"] >= 2
            assert pool.closed
        _receipt(rank)


def test_compact_replica_backward():
    """Check that EP8 compact backward completes and matches dense execution without replicas."""
    tokens, hidden, intermediate, home, top_k = 8192, 2560, 768, 64, 8
    with _ep() as (rank, device):
        torch.manual_seed(437 + rank)

        # Start with one expert per rank. Redirect 3/4 of rank 0's routes to four hot
        # experts on rank 3. The offset keeps the two rank 3 choices distinct.
        rows = torch.arange(tokens) + rank
        ids = home * torch.arange(top_k) + rows[:, None] % home
        hot_rows = 3 * tokens // 4
        ids[:hot_rows, 0] = 3 * home + (rows[:hot_rows] + 1) % 4
        ids = ids.to(device, dtype=torch.int32)

        def _sample(*shape):
            return (torch.randn(shape, device=device, dtype=torch.bfloat16) * .02).requires_grad_()

        x = _sample(tokens, hidden)
        upstream = torch.randn_like(x) * .02
        w13 = _sample(home, hidden, 2 * intermediate)
        w2 = _sample(home, intermediate, hidden)
        probs = torch.rand(tokens, top_k, device=device).softmax(-1).requires_grad_()
        inputs = x, probs, w13, w2

        shape = hidden, intermediate, home, top_k
        numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32")
        with closing(_expert(*shape, planner=HotReplicaPlanner(receive_capacity_percent=160),
                             numerics=numerics, dispatch_mode="push", device_route_token_bound=tokens)) as op:
            output = op(x, ids, probs, expert_weights=(w13, w2))
            torch.npu.synchronize()
            placement = op._resource_group.resources.placement  # pylint: disable=protected-access
            assert placement.statistics["fp32_band_bindings"] == 1
            print(f"Rank {rank} completed HotReplica forward, starting backward", flush=True)
            gradients = torch.autograd.grad(output, inputs, upstream)
            torch.npu.synchronize()

            dense = MegaMoeSchedulerOptions(lowering="dense")
            with closing(_expert(*shape, numerics=numerics, dispatch_mode="push", scheduler=dense)) as reference:
                expected = _train(reference, ids, inputs, upstream)
                _compare((output, *gradients), expected, rtol=.02, atol=.002)
