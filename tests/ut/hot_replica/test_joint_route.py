# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check physical HotReplica descriptors and the lifetime of scheduled count readbacks."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hyper_multicore.modules.mega_moe import frozen_bank, route
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import prefetch
from hyper_multicore.modules.mega_moe.hot_replica.planner.hot_replica import HotReplicaPlanner
from hyper_multicore.modules.mega_moe.hot_replica.planner.plan import ExpertReplicaConfig
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec


def _spec(rank=0):
    return MegaMoeSpec(128, 4096, 1408, 256, 8, 1.25, 16384, 16, None, rank, 24, auto_tokens=True)


def _check_metadata(actual, expected):
    for a, b in ((actual, expected), (actual.for_kernel(4096), expected.for_kernel(4096))):
        for field in ("dispatch_src_off", "dispatch_target_off", "dispatch_size", "combine_src_off",
                      "combine_target_off", "combine_size", "group_list"):
            torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=0, atol=0)
        assert a.expert_capacity == b.expert_capacity
        assert a.all_experts_active == b.all_experts_active


@pytest.mark.parametrize("slots", [1, 2, 4, 8])
@pytest.mark.parametrize("rank", [0, 5, 15])
def test_joint_metadata_uses_physical_width_and_preserves_empty_slots(slots, rank):
    """Exercise no local traffic, fully active slots, and one idle guest."""
    spec = _spec(rank)
    physical = replace(spec, num_experts=16 * (16 + slots))
    table = torch.arange(16 * physical.num_experts, dtype=torch.int32).reshape(16, -1) % 37
    table[:, :physical.local_experts] = 0
    table[:, -1] = 0
    counts = table.numpy()
    loads = counts.reshape(16, 16, -1).sum(axis=(0, 2))
    expected = route._host_count_metadata(counts, spec, max(1, int(loads[rank])), "cpu")
    fallback, local, peak = frozen_bank._joint_route_metadata(counts, table, spec, 111, 128)
    _check_metadata(fallback, expected)
    assert (local, peak) == (loads[rank], max(loads))

    def packed(matrix, geometry, capacity):
        assert matrix is table and geometry == physical
        return route._compute_route_metadata(table[rank], matrix, None, geometry, capacity)

    with (patch.object(frozen_bank, "_packed_route_metadata", packed),
          patch.object(frozen_bank, "_host_count_metadata", side_effect=AssertionError)):
        actual, _, _ = frozen_bank._joint_route_metadata(counts, table, spec, 111, 128)
    assert (actual.local_num_tokens, actual.plan_tokens) == (111, 128)
    _check_metadata(actual, expected)


def test_home_descriptors_use_gathered_counts_and_reuse_same_snapshot():
    """A header-strided view must reference the original wire, never its control words."""
    spec = _spec(3)
    wire = torch.ones((16, 259), dtype=torch.int32)
    wire[:, :3] = torch.tensor([0, 32, 13])
    snapshot = route.PlacementWireCache().read(wire, spec, None)
    hidden = torch.empty((32, 0))

    reference = route._compute_route_metadata(wire[3, 3:], wire[:, 3:], None, spec, 256)
    with (patch.object(route, "_packed_route_metadata", return_value=reference) as native,
          patch.object(route, "_host_count_metadata", side_effect=AssertionError)):
        actual = snapshot.ordinary_metadata(spec, hidden, wire)
        assert snapshot.ordinary_metadata(spec, hidden, wire) is actual
        matrix = native.call_args.args[0]
        assert matrix.data_ptr() == wire[:, 3:].data_ptr() and matrix.stride() == (259, 1)
    _check_metadata(actual, route._host_count_metadata(wire[:, 3:].numpy(), spec, 256, "cpu"))


def test_joint_search_reuses_only_gen_totals_and_uploads_only_accepted_routes():
    """AR stays at home even when a hot GEN expert needs a guest slot."""
    spec = replace(_spec(), ep_size=2, top_k=2, num_experts=16)
    gen, ar = 12288, 16
    wire = torch.tensor([[0, gen + ar, 13, gen, gen, 0, 0, ar, ar, 0, 0] + [0] * 8] * 2, dtype=torch.int32)
    snapshot = route.PlacementWireCache().read(wire, spec, None)
    config = ExpertReplicaConfig(8, 2, 4)
    planner = HotReplicaPlanner()
    binding = SimpleNamespace(fused=True)
    placement = SimpleNamespace(bounded=SimpleNamespace(config=config, nodes=(0, 0)), bind=Mock(return_value=binding))
    resources = SimpleNamespace(spec=spec)
    hidden = torch.empty((gen + ar, 0))
    ids = torch.tensor([[0, 1]] * gen + [[4, 5]] * ar, dtype=torch.int32)

    def select():
        return frozen_bank.FrozenBankJoint._select_gen_replicas(
            SimpleNamespace(bank_home=4), resources, SimpleNamespace(placement=placement), planner,
            hidden, ids, wire, snapshot.summary, snapshot.source_rows, None, 13, snapshot=snapshot,
        )

    with patch.object(planner, "_search", wraps=planner._search) as search:
        assert select() is binding
        assert search.call_args.kwargs["totals"] == [2 * gen, 2 * gen] + [0] * 6
        expected = planner._search(*search.call_args.args)
    joint = binding.joint_route
    assert joint.borrowed_capacity == expected.compact_borrowed_width
    logical = joint.counts_by_source.reshape(2, 2, -1)
    torch.testing.assert_close(logical[:, :, 4:8], wire[:, 3:].reshape(2, 2, 8)[:, :, 4:])
    original = torch.tensor(expected.dispatch_counts, dtype=torch.int32).reshape(2, 2, 8)
    torch.testing.assert_close(torch.cat((logical[:, :, :4], logical[:, :, 8:]), dim=2),
                               original[:, :, :4 + joint.borrowed_capacity])
    assert torch.equal(joint.virtual_ids[gen:], ids[gen:])
    placement.bind.return_value = None
    with patch.object(frozen_bank, "_upload_route_tensor", side_effect=AssertionError):
        assert select() is None


def test_readback_reuse_waits_for_consumption_and_preserves_prior_snapshot():
    """Two outstanding copies need separate storage even for identical shapes."""
    cache = route.PlacementWireCache()
    wire = torch.ones((16, 259), dtype=torch.int32)
    wire[:, :3] = torch.tensor([0, 32, 13])
    control = object()
    spec = _spec()
    empty = torch.empty
    with (patch.object(prefetch, "_start_dynamic_gather", return_value=(wire, None)),
          patch.object(torch, "empty", side_effect=lambda shape, **kw: empty(shape, dtype=kw["dtype"])),
          patch.object(torch.npu, "Event", side_effect=Mock),
          patch.object(torch.Tensor, "record_stream")):
        first = prefetch._gather_to_host(wire[0], spec, control, wire_cache=cache)
        second = prefetch._gather_to_host(wire[0], spec, control, wire_cache=cache)
        assert first.host is not second.host
        placement = SimpleNamespace(wire_cache=cache)
        old = first.snapshot(placement, spec, None)
        first.ready.synchronize.assert_called_once()
        wire[0, 3:5] = torch.tensor([0, 2])
        third = prefetch._gather_to_host(wire[0], spec, control, wire_cache=cache)
        assert third.host is first.host and third.ready is first.ready
        assert third.snapshot(placement, spec, None).wire[0, 3] == 0
        assert second.snapshot(placement, spec, None).wire[0, 3] == old.wire[0, 3] == 1
        cache.clear()
        assert cache.readback is None
