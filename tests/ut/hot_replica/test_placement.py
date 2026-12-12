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
import torch

from hyper_multicore.experimental import HotReplicaPlanner, PlacementRequest
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import BoundedPlacement, render_geometry
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.hot_replica.planner.plan import ExpertReplicaConfig
from hyper_multicore.modules.mega_moe.hot_replica.planner import hot_replica, receive
from hyper_multicore.modules.mega_moe.hot_replica.planner.receive import receive_limit, select_replica_plan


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
            self._check_native_push_layout()
            self._check_automatic_wire()
            for case in range(80):
                counts = tuple(tuple(rng.randrange(12) for _ in range(12)) for _ in range(4))
                totals = tuple(map(sum, zip(*counts)))
                loads = [sum(totals[start:start + 3]) for start in range(0, 12, 3)]
                target = (sum(loads) + 3) // 4
                levels = (target, (target + max(loads) + 1) // 2)
                nodes = (0, 0, 1, 1)
                costs = receive.ReplicaCost(2., ((1., 4.), (1.25, 1.)), search_single_slot=bool(case % 2))
                multiplier = 1.5 if case % 3 else 1.
                capacity = target if case % 4 == 0 else None
                # pylint: disable-next=protected-access
                expected = receive._select_python_prefixes(
                    totals, loads, config, levels, nodes, multiplier, costs, counts, capacity,
                )
                with self.subTest(case=case):
                    moves, peak = receive.select_prefix(
                        totals, counts, config, levels, nodes, multiplier, costs, capacity,
                    )
                    self.assertEqual((tuple(moves), peak), (tuple(expected[0]), expected[1]))
            self.assertIsNone(receive.select_prefix(
                totals, counts, config, (2**30 + 1,), nodes, multiplier, costs, None,
            ))

    def _check_native_push_layout(self) -> None:
        """Check the production selector and both row orders against the ordinary materializer."""
        rng = np.random.default_rng(64)
        planner = HotReplicaPlanner(cross_node_cost=1.5)
        prices = receive.ReplicaCost(1., ((1., 3.), (1., .5)), search_single_slot=True)
        device = torch.device("cpu")
        for ranks, home in ((2, 3), (4, 3), (8, 4), (16, 6)):
            counts = rng.integers(0, 32, size=(ranks, ranks * home), dtype=np.int32)
            counts[:, :home] += 80
            counts[-1] = 0
            nodes = tuple(r // 2 for r in range(ranks))
            maximum = int(counts.sum(1).max())
            for rank in range(ranks):
                spec = MegaMoeSpec(128, 5120, 1792, ranks * home, 1, 1., 128, ranks, None, rank, 24, auto_tokens=True)
                bounded = BoundedPlacement(spec, nodes=nodes)
                for indexed in (False, True):
                    with self.subTest(ranks=ranks, rank=rank, indexed=indexed):
                        bounded.packed_push = False
                        expected = bounded._render(planner, counts, prices, None, device, maximum, indexed)
                        self.assertIsNotNone(expected)
                        bounded.packed_push = True
                        actual = bounded._render(planner, counts, prices, None, device, maximum, indexed)
                        self._assert_same_geometry(actual, expected)
                self.assertEqual(bounded.packed_calls, 2)

        balanced = np.ones_like(counts)
        self.assertIsNone(bounded._render(planner, balanced, prices, None, device, maximum, False))
        with patch.object(planner, "_search", return_value=None) as fallback:
            bounded._render(planner, counts, prices, 128, device, maximum, False)
        fallback.assert_called_once()
        self.assertEqual(bounded.packed_calls, 3)

    def _check_automatic_wire(self):
        """Keep the Host water levels, topology order, byte bounds and fallback exact."""
        rng = np.random.default_rng(234)
        for i in range(40):
            ranks, home = (4, 5) if i % 2 else (8, 4)
            nodes = tuple(r // 2 for r in range(ranks))
            rank = i % ranks
            mult = (1., .5, 2., 1.25)[i % 4]
            planner = HotReplicaPlanner(cross_node_cost=mult)
            budget = (1, 3, home)[i % 3]
            prices = receive.ReplicaCost(float(i), ((2.5, 3.), (1., .5)), search_single_slot=True)
            wire = rng.integers(0, 21, (ranks, ranks * home + 3), dtype=np.int32)
            wire[:, 3:3 + home] += i % 6 * 5
            counts = wire[:, 3:]
            spec = MegaMoeSpec(4096, 128, 32, ranks * home, 1, 1., 4096, ranks, None, rank, 24)
            bp = BoundedPlacement(spec, nodes=nodes, replica_slots_per_rank=budget)
            args = planner, counts, prices, None, torch.device("cpu"), int(counts.sum(1).max()), i % 3 == 0
            with self.subTest(i=i), patch.object(receive, "_backend", None):
                expected = bp._render(*args)
            bp.packed_push = True
            actual = bp._render(*args)
            self.assertEqual(bp.packed_calls, 1)
            if expected is None:
                self.assertIsNone(actual)
            else:
                self._assert_same_geometry(actual, expected)
        for invalid in (-1, 2**18 + 1):
            counts[-1, -1] = invalid
            self.assertIsNone(receive.select_push_layout(
                counts, bp.config, nodes, prices, limit=None, cross_node_cost=mult,
                rank=rank, hidden=128, alignment=512, indexed=False,
            ))
        with patch.object(receive, "_backend", SimpleNamespace(PLANNER_ABI=3)):
            self.assertIsNone(receive.select_push_layout(
                np.zeros_like(counts), bp.config, nodes, prices, limit=None, cross_node_cost=mult,
                rank=rank, hidden=128, alignment=512, indexed=False,
            ))

    def _assert_same_geometry(self, actual, expected):
        for field in ("owners", "owner_rows", "width", "local", "peak", "published_slots"):
            self.assertEqual(getattr(actual, field), getattr(expected, field))
        for field in ("copies", "sorted_ids", "counts"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), atol=0, rtol=0)
        self.assertEqual(actual.metadata._elements[0], expected.metadata._elements[0])
        for h in (1, expected.metadata._elements[0]):
            route = actual.metadata.for_kernel(h)
            ref = expected.metadata.for_kernel(h)
            for field, value in vars(ref).items():
                if field == "_elements":
                    continue
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(getattr(route, field), value, atol=0, rtol=0)
                else:
                    self.assertEqual(getattr(route, field), value)
