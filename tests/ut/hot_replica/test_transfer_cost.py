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

from hyper_multicore.modules.mega_moe.hot_replica.planner.api import PlacementRequest
from hyper_multicore.modules.mega_moe.hot_replica.planner.capacity import ExpertReplicaConfig
from hyper_multicore.modules.mega_moe.hot_replica.planner.hot_replica import HotReplicaPlanner, as_placement
from hyper_multicore.modules.mega_moe.hot_replica.planner.receive import ReplicaCost, bf16_cost, select_replica_plan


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


def test_automatic_budget_can_choose_a_separate_single_slot_trajectory():
    """A full-budget trajectory can miss a cheaper physical width at the same exposed cost."""
    counts = (
        (8, 14, 9, 13, 22, 23, 17, 21, 22, 15, 4, 6),
        (9, 6, 1, 18, 23, 17, 1, 23, 10, 1, 1, 18),
        (15, 16, 16, 5, 1, 16, 2, 5, 2, 19, 2, 21),
        (7, 12, 3, 18, 7, 18, 19, 1, 19, 2, 13, 21),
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
    """Incremental water-filling finds the peak-vs-copy optimum without hardcoded gates."""
    nodes = (0,) * 16 + (1,) * 16
    config = ExpertReplicaConfig(96, 32, 3)
    prices = bf16_cost(5120, 1792, 24, True, search_single_slot=True)
    planner = HotReplicaPlanner()

    # EP32 rho=4 (T=4K): avoid both 1-edge 81,920 and 29-edge mean fragmentation.
    row4 = (341 + 33 * 93, 341, 341) + (308,) * 93
    counts4 = (row4,) * 32
    mean4 = sum(row4)
    plan4 = select_replica_plan(counts4, config, nodes=nodes, prices=prices)
    request4 = PlacementRequest(counts4, 4 * mean4, mean4 * 32, 0, 5120, 1792, 24, True, rank_nodes=nodes)
    plan4.validate()
    assert max(plan4.destination_loads) <= 40000
    assert sum(plan4.replica_slots_used) <= 12
    assert planner.plan(request4) == as_placement(plan4)

    # EP32 rho=2 (T=4K): do not stall at the 1-edge 49,152 midpoint cliff.
    row2 = (341 + 11 * 93, 341, 341) + (330,) * 93
    counts2 = (row2,) * 32
    plan2 = select_replica_plan(counts2, config, nodes=nodes, prices=prices)
    plan2.validate()
    assert max(plan2.destination_loads) <= 38000
    assert 3 <= sum(plan2.replica_slots_used) <= 8

    # EP32 rho=6 (T=4K): avoid 29+ copy fragmentation and keep cold guests from relaying.
    row6 = (341 + 55 * 93, 341, 341) + (286,) * 93
    counts6 = (row6,) * 32
    plan6 = select_replica_plan(counts6, config, nodes=nodes, prices=prices)
    plan6.validate()
    assert max(plan6.destination_loads) <= 42000
    assert sum(plan6.replica_slots_used) <= 16
    owners6 = {e // 3 for row in plan6.slot_to_logical for e in row[3:] if e >= 0}
    assert owners6 == {0}

    # EP32 rho=8 small-batch (T=1K): adapt above 1.5x mean when edge/mean is large.
    row8_small = (85 + 19 * 93, 85, 85) + (66,) * 93
    counts8_small = (row8_small,) * 32
    plan8_small = select_replica_plan(counts8_small, config, nodes=nodes, prices=prices)
    plan8_small.validate()
    assert max(plan8_small.destination_loads) <= 16000
    assert sum(plan8_small.replica_slots_used) <= 8
