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
"""Lightweight tuning options for the public MegaMoe expert module."""

from dataclasses import dataclass
from typing import Literal

from hyper_multicore.modules.mega_moe.hot_replica.planner.api import BasePlanner


@dataclass(frozen=True)
class MegaMoeSchedulerOptions:
    """Experimental lowering, ordering and bounded local ready selection.

    Args:
        policy: On arch35, ``None`` uses ``"two_expert_pipeline"`` to interleave
            neighboring experts. ``"builder_order"`` keeps the builder's math order.
            On arch22, use ``None`` to let lowering choose the schedule.
        queue_ready_lookahead: ``0`` runs FIFO, ``1`` checks only the head, and
            ``8`` selects the first ready task within eight slots. ``None`` uses
            FIFO on arch35 and a 256-slot Vector window on arch22 compact.
        batch_experts: On arch22 BF16, ``True`` batches GMMs by stage and disables
            per-expert pipeline ordering. ``None`` is equivalent to ``False``.
        nominal_schedule: On arch22 BF16 compact, ``True`` limits the lane count
            using nominal rows per group. ``None`` is equivalent to ``False``.
        lowering: ``"auto"`` selects compact for eligible arch22 BF16 plans;
            ``"dense"`` uses fixed partitions and ``"compact"`` requires eligibility.
            On arch35, both precisions use dense lowering.
        prioritize_routed_backward: On Ascend950 MXFP8 Push, complete expert
            input gradients before scheduling weight gradients on the home-only path.
    """
    policy: str | None = None
    queue_ready_lookahead: int | None = None
    batch_experts: bool | None = None
    nominal_schedule: bool | None = None
    lowering: Literal["auto", "dense", "compact"] = "auto"
    prioritize_routed_backward: bool = False


@dataclass(frozen=True)
class MegaMoeTuningOptions:
    """Select experimental execution policies without changing model semantics.

    Pass this immutable value to ``MegaMoeExperts(tuning_options=...)``.
    The executor validates and normalizes its fields during construction; all
    corresponding EP ranks must use the same effective configuration. Fields,
    accepted values and default policies may change between releases.

    Args:
        dispatch_mode: ``"push"`` uses PUT dispatch; ``"pull"`` uses GET dispatch.
            Both modes use PUT for combine.
        initial_capacity_factor: Initial reservation multiplier for Push receive
            rows or Pull source tokens. ``None`` selects 1.25 for Push and 1.0 for Pull.
        capacity_growth_factor: Growth multiplier for source tokens and the Push
            receive reservation. ``None`` selects 1.25; 1.0 grows to the aligned demand. Explicit
            factors must be finite numbers at least 1, excluding bool.
        dispatch_split: Dispatch tile rows in forward and backward; a positive
            integer multiple of 128, excluding bool.
        combine_split: Combine tile rows, with the same constraints as dispatch.
        scheduler: Optional per-instance math scheduling and lowering options.
        expert_placement: Experimental HotReplica planner for multi-rank EP.
            Supports A3/A5 BF16 and A5 MXFP8 Push. None keeps experts on home ranks.
        replica_bank: "shared" leases one compatible bank across serial
            layers and "dedicated" reserves a bank for this resource group.
            MXFP8 shares weight prefetch buffers and the FP32 gradient bank.
        max_source_tokens: Fixed upper bound on tokens submitted by each EP rank.
            Set together with max_receive_rows to use A5 MXFP8 Push device routing.
        max_receive_rows: Fixed upper bound on the sum of received Top-K rows per
            rank. The device rejects routes exceeding either bound without dropping rows.
        fixed_replica_experts: With both device-routing bounds, one logical expert
            to borrow per EP rank (or -1 for an unused slot). Each owner may donate
            one expert and may not also borrow. The device chooses the number of
            rows sent over these fixed edges.
        device_replica_planner: Use bounded A5 MXFP8 device placement and its
            device-driven weight and FP32 gradient transfers. Each rank can borrow
            one expert over a same-node MTE edge.
    """

    dispatch_mode: Literal["push", "pull"] = "push"
    initial_capacity_factor: float | None = None
    capacity_growth_factor: float | None = None
    dispatch_split: int = 128
    combine_split: int = 128
    scheduler: MegaMoeSchedulerOptions | None = None
    expert_placement: BasePlanner | None = None
    replica_bank: Literal["shared", "dedicated"] = "shared"
    max_source_tokens: int | None = None
    max_receive_rows: int | None = None
    fixed_replica_experts: tuple[int, ...] | None = None
    device_replica_planner: bool = False
