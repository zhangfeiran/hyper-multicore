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
"""CPU contracts for planner count formats and optional execution dependencies."""

from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from hyper_multicore.experimental import HotReplicaPlanner, PlacementRequest
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import render_geometry
from hyper_multicore.modules.mega_moe.hot_replica.planner import hot_replica, receive
from hyper_multicore.modules.mega_moe.hot_replica.planner.aligned import materialize_aligned_moves
from hyper_multicore.modules.mega_moe.hot_replica.planner.plan import ExpertReplicaConfig
from hyper_multicore.modules.mega_moe.hot_replica.planner.receive import (
    ReplicaCost, SourceQuota, receive_limit, select_replica_plan,
)


class TestHotReplicaPlacement(unittest.TestCase):
    """Reject invalid metadata before any optional device kernel is called."""

    def test_receive_limit_is_exact_and_auto_has_no_limit(self) -> None:
        self.assertIsNone(receive_limit("auto", 525, 4))
        self.assertEqual(receive_limit(102, 525, 4), 134)
        self.assertEqual(receive_limit(100, 525, 4), 132)

    def test_capacity_placement_preserves_source_quotas(self) -> None:
        """Conserve each source quota for both wire dtypes."""
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                counts = torch.tensor([[4, 0], [2, 0]], dtype=dtype)
                plan = select_replica_plan(counts.numpy(), ExpertReplicaConfig(2, 2, 1), soft_target=3)
                ids = torch.zeros(4, 1, dtype=torch.int32)
                geometry = render_geometry(plan, SimpleNamespace(rank_id=0), ids.device, 4, prepare_metadata=False)
                result = geometry.lower(torch.empty(4, 4), ids, torch.arange(4, dtype=torch.int32))
                torch.testing.assert_close(result.virtual_ids, torch.tensor([[0], [0], [0], [3]], dtype=torch.int32))
                torch.testing.assert_close(result.counts_by_source,
                                           torch.tensor([[3, 0, 0, 1], [0, 0, 0, 2]], dtype=torch.int32))
                torch.testing.assert_close(result.copies, torch.tensor([[-1], [0]], dtype=torch.int32))
                self.assertEqual((result.receive_capacity, result.published_slots), (3, 0))

    def test_full_guest_budget_can_balance_an_empty_home_rank(self) -> None:
        """An empty rank needs all eight guest slots to reach the exact EP mean."""
        experts, ranks, home = 128, 16, 8
        counts = tuple(tuple(1024 if source == expert // home and source else 0 for expert in range(experts))
                       for source in range(ranks))
        with self.assertRaisesRegex(ValueError, "receive limit"):
            select_replica_plan(counts, ExpertReplicaConfig(experts, ranks, home - 1), limit=7680)
        placement = select_replica_plan(counts, ExpertReplicaConfig(experts, ranks, home), limit=7680)
        self.assertEqual(placement.replica_slots_used[0], home)
        self.assertEqual(placement.destination_loads, (7680,) * ranks)

    def test_wide_counts_reject_overflow_before_allocator(self) -> None:
        """A large INT64 wire count must never wrap to a negative planner value."""
        request = PlacementRequest(((2**31, 0), (0, 0)), 2**31, 2**31, 0, 4, 4, 24, False)
        with self.assertRaisesRegex(ValueError, "INT32 planner limit"):
            HotReplicaPlanner().plan(request)

    def test_invalid_topologies_fail_before_allocator(self) -> None:
        """An invalid rank or expert extent cannot launch an asymmetric plan."""
        request = PlacementRequest(((0, 0), (0, 0)), 0, 0, 0, 4, 4, 24, False)
        for changes in ({"counts_by_source": ((0, 0, 0),) * 2}, {"rank": 2}, {"counts_by_source": ()}):
            with self.subTest(changes=changes):
                with (
                    patch.object(hot_replica, "select_replica_plan") as allocate,
                    self.assertRaises(ValueError),
                ):
                    HotReplicaPlanner().plan(replace(request, **changes))
                allocate.assert_not_called()


    def test_compiled_prefix_selector_matches_python(self) -> None:
        """Use the production extension and compare exact moves, including tie-breaking."""
        planner_dir = Path(receive.__file__).parents[1]
        rng = Random(64)
        config = ExpertReplicaConfig(12, 4, 2)
        with tempfile.TemporaryDirectory() as directory, patch.object(receive, "_backend", None):
            library = planner_dir.parents[2] / "host/_replica_host.so"
            if (planner_dir / "csrc/replica_planner.cpp").is_file():
                build = [sys.executable, str(planner_dir / "build.py"), "--phase", "planner", "--output-dir", directory]
                subprocess.run(build, check=True)
                library = Path(directory) / library.name
            elif not library.is_file():
                self.skipTest("Installed wheel has no optional A3 Host Planner")
            with patch.object(receive, "_PLANNER_ABI", -1), self.assertRaisesRegex(RuntimeError, "ABI mismatch"):
                receive.load_replica_planner(library)
            receive.load_replica_planner(library)
            for case in range(80):
                quantum = 64 if case % 5 == 0 else 1
                scale = 40 if quantum == 64 else 1
                counts = tuple(tuple(rng.randrange(12) * scale for _ in range(12)) for _ in range(4))
                totals = tuple(map(sum, zip(*counts)))
                loads = [sum(totals[start:start + 3]) for start in range(0, 12, 3)]
                target = (sum(loads) + 3) // 4
                levels = (target, (target + max(loads) + 1) // 2)
                nodes = (0, 0, 1, 1)
                costs = receive.ReplicaCost(
                    2., ((1., 4.), (1.25, 1.)), search_single_slot=bool(case % 2),
                    matrix_copy=3. if case % 7 == 0 else 0.,
                )
                multiplier = 1.5 if case % 3 else 1.
                capacity = target if case % 4 == 0 else None
                peer_edges = (
                    ((True, True, False, True), (True, True, True, True),
                     (False, True, True, True), (True, True, True, True))
                    if case % 6 == 0 else ()
                )
                minimum_rows = 1 if capacity is not None else (64 if quantum == 64 else 1)
                # pylint: disable-next=protected-access
                expected = receive._select_python_prefixes(
                    totals, loads, config, levels, quantum, nodes, multiplier, costs, counts,
                    capacity, peer_edges, minimum_rows,
                )
                with self.subTest(case=case):
                    moves, peak = receive.select_prefix(
                        totals, counts, config, quantum, levels, nodes, multiplier, costs,
                        capacity, minimum_rows, peer_edges,
                    )
                    self.assertEqual((tuple(moves), peak), (tuple(expected[0]), expected[1]))
            self.assertIsNone(receive.select_prefix(
                totals, counts, config, 1, (2**30 + 1,), nodes, multiplier, costs, None,
            ))
            aligned_counts = ((150, 0), (43, 0))
            aligned_config = ExpertReplicaConfig(2, 2, 1)
            native_plan = select_replica_plan(
                aligned_counts, aligned_config, quantum=64, limit=129,
                source_quota=SourceQuota.RANK_ORDER, materialize=materialize_aligned_moves,
            )
            native_plan.validate()
            with patch.object(receive, "_backend", None):
                python_plan = select_replica_plan(
                    aligned_counts, aligned_config, quantum=64, limit=129,
                    source_quota=SourceQuota.RANK_ORDER, materialize=materialize_aligned_moves,
                )
            self.assertEqual(native_plan.dispatch_counts, python_plan.dispatch_counts)
            self.assertEqual(native_plan.intervals, python_plan.intervals)


def _capacity_plan(matrix, config, *, quantum, limit, row_credit=0):
    """Use K64 interval materialization for the MXFP8 precision."""
    return select_replica_plan(
        matrix, config, quantum=quantum, limit=limit, prices=ReplicaCost(phases=((row_credit, row_credit),)),
        materialize=materialize_aligned_moves if quantum == 64 else None,
    )


def test_explicit_limit_balances_bf16_and_k64():
    # One exact pair per hot owner; the two precisions differ only at lowering.
    counts = ((512, 0, 512, 0, 0, 0, 0, 0),) * 4
    config = ExpertReplicaConfig(8, 4, 2)
    for quantum in (1, 64):
        plan = _capacity_plan(counts, config, quantum=quantum, limit=1024)
        plan.validate()
        assert plan.destination_loads == (1024,) * 4
        assert plan.maximum_transfer_degree == 1


def test_shared_search_uses_only_reachable_peer_for_hard_limit():
    config = ExpertReplicaConfig(3, 3, 1)
    counts = ((64, 0, 0),) * 3
    edges = ((True, False, True), (False, True, True), (True, True, True))
    plan = select_replica_plan(counts, config, limit=96, nodes=(0, 0, 1), peer_edges=edges)
    plan.validate()
    assert plan.destination_loads == (96, 0, 96)
    edge, = plan.transfers
    assert (edge.owner_rank, edge.target_rank) == (0, 2)


def test_k64_capacity_allows_multiple_guests_and_a_short_tail():
    config = ExpertReplicaConfig(4, 4, 1)
    matrix = ((129, 0, 0, 0), (128, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))
    plan = _capacity_plan(matrix, config, quantum=64, limit=65)
    plan.validate()
    assert sorted(plan.destination_loads) == [64, 64, 64, 65]
    assert len(plan.transfers) == 3


def test_mx_uses_its_minimum_move_only_for_optional_replication():
    config = ExpertReplicaConfig(2, 2, 1)
    counts = ((1024, 0),) * 2
    prices = ReplicaCost(minimum_replica_rows=8192)
    options = dict(quantum=64, prices=prices, materialize=materialize_aligned_moves)
    assert select_replica_plan(counts, config, **options) is None
    plan = select_replica_plan(counts, config, limit=1024, **options)
    assert plan.destination_loads == (1024, 1024)


@pytest.mark.parametrize("quantum,limit", [(1, 5), (64, 226)])
def test_small_hard_cap_can_repair_an_unsuccessful_candidate(quantum, limit):
    rng = np.random.default_rng(3)
    wire = rng.integers(0, 3, (3, 6))
    if quantum == 64:
        wire = wire * 40 + rng.integers(0, 8, wire.shape)
    plan = _capacity_plan(tuple(map(tuple, wire.tolist())), ExpertReplicaConfig(6, 3, 1),
                               quantum=quantum, limit=limit)
    plan.validate()
    assert max(plan.destination_loads) <= limit


def test_capacity_repair_budget_applies_to_a_four_rank_layout():
    wire = ((1, 2, 3, 3, 0, 0, 3, 3),) + ((0,) * 8,) * 3
    plan = _capacity_plan(wire, ExpertReplicaConfig(8, 4, 1), quantum=1, limit=4)
    plan.validate()
    assert max(plan.destination_loads) == 4
    assert max(plan.replica_slots_used) == 1


def test_k64_rebalances_full_blocks_without_moving_short_tails():
    totals = (148, 304, 336, 101, 40, 211, 233, 272, 225, 250, 320, 320, 324, 301, 252, 321)
    counts = (totals,) + ((0,) * 16,) * 7
    plan = _capacity_plan(counts, ExpertReplicaConfig(16, 8, 2), quantum=64, limit=555)
    plan.validate()
    assert max(plan.destination_loads) <= 555
    for edge in plan.transfers:
        start, end = plan.intervals[edge.target_slot + edge.target_rank * plan.config.slots_per_rank]
        assert start % 64 == end % 64 == 0


@pytest.mark.parametrize("quantum", [1, 64])
def test_hard_limit_allows_a_cheaper_plan_below_the_first_feasible_peak(quantum):
    matrix = ((256, 0, 0, 0),) + ((0,) * 4,) * 3
    config = ExpertReplicaConfig(4, 4, 1)
    for credit, expected in [(0, (64, 3)), (80, (128, 1))]:
        plan = _capacity_plan(matrix, config, quantum=quantum, limit=128, row_credit=credit)
        plan.validate()
        assert (max(plan.destination_loads), len(plan.transfers)) == expected
