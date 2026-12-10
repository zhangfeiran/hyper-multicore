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
"""Validate placement transfer cost accounting."""

from dataclasses import replace

import pytest

from hyper_multicore.modules.mega_moe.hot_replica.planner.aligned import materialize_aligned_moves
from hyper_multicore.modules.mega_moe.hot_replica.planner.api import PlacementRequest
from hyper_multicore.modules.mega_moe.hot_replica.planner.plan import ExpertReplicaConfig
from hyper_multicore.modules.mega_moe.hot_replica.planner.hot_replica import HotReplicaPlanner, as_placement
from hyper_multicore.modules.mega_moe.hot_replica.planner.receive import (
    ReplicaCapacityError, ReplicaCost, SourceQuota, bf16_cost, select_replica_plan,
)


def test_cost_charges_the_busy_owner_and_guest_in_each_stage():
    """Evaluate distinct endpoint loads using the production BF16 cost model."""
    training = bf16_cost(5120, 1792, 24, True)
    inference = bf16_cost(5120, 1792, 24, False)
    assert training.transfer(2, 1) > training.transfer(1, 2)
    assert inference.transfer(2, 1) == inference.transfer(1, 2)
    assert training.transfer(2, 1) > training.transfer(1, 1)
    assert training.setup > bf16_cost(6144, 2048, 24, True).setup


@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf"), "1"])
def test_cross_node_cost_requires_a_finite_positive_multiplier(value):
    """Reject invalid or ambiguous values before EP resource binding."""
    with pytest.raises(ValueError, match="finite positive multiplier"):
        HotReplicaPlanner(cross_node_cost=value)


def test_cross_node_cost_is_part_of_ep_planner_identity():
    """Two EP members may only share a planner configuration with the same charge."""
    assert HotReplicaPlanner(cross_node_cost=1).configuration_key() == HotReplicaPlanner().configuration_key()
    assert HotReplicaPlanner(cross_node_cost=0.75).configuration_key() != HotReplicaPlanner().configuration_key()


def test_cross_node_cost_does_not_veto_mandatory_receive_capacity():
    """A required BF16 capacity plan still has to satisfy the actual row limit."""
    counts = [[1024, 1024, 0, 0]] * 4
    plan = select_replica_plan(counts, ExpertReplicaConfig(4, 4, 1), receive_capacity_percent=100,
                               nodes=(0, 0, 1, 1), prices=ReplicaCost(1e4, ((100., 100.),)),
                               cross_node_cost=2.0)
    assert max(plan.destination_loads) <= 2048
    plan.validate()


@pytest.mark.parametrize(("home_count", "receive_percent", "uses_replica"), [
    (10000, "auto", False),
    (10000, 100, True),
    (15500, "auto", True),
])
def test_builtin_planner_scores_independently_of_committed_receive_rows(home_count, receive_percent, uses_replica):
    """Keep the same quotas across growth and retain explicit capacity requirements."""
    other_count = 16000 - home_count
    counts = ((home_count, home_count, other_count, other_count),) * 2
    request = PlacementRequest(counts, 4 * home_count, 64000, 0, 5120, 1792, 24, True, rank_nodes=(0, 0))
    planner = HotReplicaPlanner(replica_slots_per_rank=1, receive_capacity_percent=receive_percent)
    expected = planner.plan(request)
    assert (expected is not None) == uses_replica
    for capacity in (16000, 32000, 40064, 64000):
        assert planner.plan(replace(request, ordinary_receive_capacity=capacity)) == expected


def test_equal_replica_cost_prefers_fewer_cross_node_token_rows():
    """Use source quotas for a tie even when every whole-matrix edge costs 1.0."""
    replicas = 6
    counts = []
    for rank in range(16):
        row = [0] * 96
        for position in range(4096 * 8):
            expert = (position + 13 * rank) % 24 + 48 * (rank // 8)
            row[expert] += 1
        counts.append(row)
    config = ExpertReplicaConfig(96, 16, replicas)
    options = {"nodes": (0,) * 8 + (1,) * 8, "prices": ReplicaCost(phases=((896., 896.),))}
    neutral = select_replica_plan(counts, config, **options, cross_node_cost=1.0)
    expensive = select_replica_plan(counts, config, **options, cross_node_cost=2.0)
    assert neutral == expensive and sum(neutral.replica_slots_used) > 0
    for rank, slots in enumerate(neutral.slot_to_logical):
        assert all(expert // config.home_experts // 8 == rank // 8
                   for expert in slots[config.home_experts:] if expert >= 0)
    neutral.validate()


@pytest.mark.parametrize(("arch", "precision", "engine", "charge_whole_copies", "minimum_rows"), [
    (2201, "bf16", "mte", False, 1),
    (3510, "bf16", "udma", True, 1),
    (3510, "mxfp8", "udma", False, 8192),
])
def test_training_auto_uses_the_backend_coefficients(arch, precision, engine, charge_whole_copies, minimum_rows):
    """Select the backend coefficients in the common score and preserve the explicit limit."""
    planner = HotReplicaPlanner()
    prices, limit, _ = planner._policy(5120, 1792, 32 if arch == 3510 else 24, True, engine,
                                       60000, 32768 * 16, 16, architecture=arch, precision=precision)
    assert (prices.matrix_copy > 0) == charge_whole_copies
    assert prices.minimum_replica_rows == minimum_rows
    assert limit is None
    hard = HotReplicaPlanner(receive_capacity_percent=102)
    hard_prices, limit, _ = hard._policy(5120, 1792, 32 if arch == 3510 else 24, True, engine,
                                         60000, 32768 * 16, 16, architecture=arch, precision=precision)
    assert hard_prices.matrix_copy == 0
    assert limit == 33424


def test_a5_bf16_forward_prices_replica_copies_after_home_admission(monkeypatch):
    """Reuse recompute prices for an admitted auto forward in the measured A5 scope."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "8")
    auto = HotReplicaPlanner()
    scope = {"architecture": 3510, "rank_nodes": (0,) * 8 + (1,) * 8}
    peak, total = 67152, 32768 * 16
    forward = auto._policy(5120, 1792, 32, False, "udma", peak, total, 16, **scope)
    recompute = auto._policy(5120, 1792, 32, True, "udma", peak, total, 16, **scope)
    assert forward == recompute and forward[0].matrix_copy > 0 and not forward[2]

    kept_home = auto._policy(5120, 1792, 32, False, "udma", 52415, total, 16, **scope)
    assert kept_home[2] and kept_home[0].matrix_copy == 0
    hard = HotReplicaPlanner(receive_capacity_percent=105)
    price, limit, keep_home = hard._policy(5120, 1792, 32, False, "udma", peak, total, 16, **scope)
    assert price.matrix_copy == 0 and limit == 34407 and not keep_home
    pull = auto._policy(5120, 1792, 32, False, "udma", peak, total, 16, dispatch_mode="pull", **scope)
    assert pull[0].matrix_copy == 0
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "16")
    assert auto._policy(5120, 1792, 32, False, "udma", peak, total, 16, **scope)[0].matrix_copy == 0


def test_matrix_copy_charge_can_reject_an_optional_plan_but_respects_a_hard_limit():
    """Charge every additional matrix without discarding a required placement."""
    counts = ((4096, 0, 0, 0),) * 4
    config = ExpertReplicaConfig(4, 4, 1)
    assert select_replica_plan(counts, config, prices=ReplicaCost()) is not None
    # The water-filling target can choose one move splitting the expert in half.
    # Its 8192 rows of relief cannot pay an optional copy priced at 9000 rows.
    prices = ReplicaCost(matrix_copy=9000.)
    assert select_replica_plan(counts, config, prices=prices) is None
    required = select_replica_plan(counts, config, prices=prices, limit=4096)
    required.validate()
    assert max(required.destination_loads) == 4096


def test_automatic_budget_can_choose_a_separate_single_slot_trajectory():
    """A full-budget trajectory can miss a cheaper physical width at the same exposed cost."""
    counts = (
        (2, 20, 9, 3, 17, 0, 20, 2, 3, 0, 20, 20),
        (0, 0, 17, 17, 20, 0, 3, 20, 0, 5, 3, 5),
        (3, 5, 1, 0, 0, 5, 0, 0, 1, 0, 0, 3),
        (0, 17, 17, 1, 20, 1, 0, 17, 5, 20, 20, 0),
    )
    budget = ExpertReplicaConfig(12, 4, 3)
    prices = ReplicaCost(setup=1., phases=((3., 3.),))
    full = select_replica_plan(counts, budget, prices=prices)
    one = select_replica_plan(counts, replace(budget, replica_slots_per_rank=1), prices=prices)
    auto = select_replica_plan(counts, budget, prices=replace(prices, search_single_slot=True))
    assert full.compact_borrowed_width == 2
    assert as_placement(auto) == as_placement(one)
    auto.validate()


def test_automatic_waterfill_handles_heavy_and_moderate_skew_across_scales():
    """Exact water-filling targets find the peak-vs-copy optimum across skew regimes."""
    nodes, config = (0,) * 16 + (1,) * 16, ExpertReplicaConfig(96, 32, 3)
    prices, planner = bf16_cost(5120, 1792, 24, True, search_single_slot=True), HotReplicaPlanner()
    cases = (
        # (hot_base, delta_per_cold, cold, max_peak, min_edges, max_edges, check_planner, check_owner0)
        (341, 33, 308, 40000, 1, 12, True, False),   # EP32 rho=4 T=4K
        (341, 11, 330, 38000, 3, 8, False, False),   # EP32 rho=2 T=4K
        (341, 55, 286, 42000, 1, 16, False, True),   # EP32 rho=6 T=4K
        (85, 19, 66, 16000, 1, 8, False, False),     # EP32 rho=8 T=1K
    )
    for base, step, cold, max_peak, min_edges, max_edges, check_planner, check_owner0 in cases:
        row = (base + step * 93, base, base) + (cold,) * 93
        counts = (row,) * 32
        plan = select_replica_plan(counts, config, nodes=nodes, prices=prices)
        plan.validate()
        assert max(plan.destination_loads) <= max_peak
        assert min_edges <= sum(plan.replica_slots_used) <= max_edges
        if check_planner:
            mean = sum(row)
            req = PlacementRequest(counts, 4 * mean, mean * 32, 0, 5120, 1792, 24, True, rank_nodes=nodes)
            assert planner.plan(req) == as_placement(plan)
        if check_owner0:
            assert {e // 3 for r in plan.slot_to_logical for e in r[3:] if e >= 0} == {0}


def test_multi_slot_search_preserves_a_required_wide_layout():
    """Failure of the one-slot budget cannot veto a feasible wider placement."""
    counts = ((10, 10, 10, 0, 0, 0),) * 2
    prices = ReplicaCost(setup=1e4, matrix_copy=1e4, search_single_slot=True)
    with pytest.raises(ReplicaCapacityError):
        select_replica_plan(counts, ExpertReplicaConfig(6, 2, 1), prices=prices, limit=30)
    plan = select_replica_plan(counts, ExpertReplicaConfig(6, 2, 3), prices=prices, limit=30)
    assert plan.compact_borrowed_width == 2
    assert plan.destination_loads == (30, 30)
    plan.validate()


def test_materialized_admission_keeps_hard_capacity_requests():
    """Apply measured admission only after materializing an optional placement."""
    counts = ((4096, 0, 0, 0),) * 4
    config = ExpertReplicaConfig(4, 4, 1)
    prices = ReplicaCost(admission=ReplicaCost(setup=14000.))
    assert select_replica_plan(counts, config, prices=prices) is None
    assert max(select_replica_plan(counts, config, prices=prices, limit=4096).destination_loads) == 4096


def test_aligned_plan_intersects_original_source_rows_and_preserves_the_tail():
    """Lower K64 cuts using global expert row order even across source ranks."""
    plan = select_replica_plan(
        ((150, 0), (43, 0)), ExpertReplicaConfig(2, 2, 1), quantum=64, limit=129,
        source_quota=SourceQuota.RANK_ORDER, materialize=materialize_aligned_moves,
    )
    assert plan.intervals == ((0, 128), (0, 0), (0, 0), (128, 193))
    assert plan.dispatch_counts == ((128, 0, 0, 22), (0, 0, 0, 43))
    plan.validate()


def test_search_and_capacity_repair_respect_peer_edges():
    """An unreachable edge cannot satisfy an explicit receive limit."""
    counts = ((64, 0), (64, 0))
    config = ExpertReplicaConfig(2, 2, 1)
    edges = ((True, False), (False, True))
    assert select_replica_plan(counts, config, peer_edges=edges) is None
    with pytest.raises(ReplicaCapacityError):
        select_replica_plan(counts, config, peer_edges=edges, limit=64)


def test_measured_admission_uses_the_same_cost_and_keeps_the_qualified_scope(monkeypatch):
    """Retain the measured admission price for the matching training transport."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "16")
    nodes = (0,) * 8 + (1,) * 8
    planner = HotReplicaPlanner()
    args = (3072, 1152, 32, True, "udma", 49152, 32768 * 16, 16)
    scope = {"architecture": 3510, "precision": "mxfp8", "rank_nodes": nodes}
    price, _, _ = planner._policy(*args, **scope)
    guard = price.admission
    assert guard is not None
    assert guard.transfer(4, 1) + guard.setup > 49152 - 32768
    assert guard.transfer(1, 1) + guard.setup < 49152 - 32768
    assert HotReplicaPlanner(cross_node_cost=1.)._policy(*args, **scope)[0].admission is None
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "8")
    assert planner._policy(*args, **scope)[0].admission is None
