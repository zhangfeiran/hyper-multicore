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
"""Validate custom quotas and materialize MegaMoE's virtual routes."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..mega_moe.route_metadata import RouteMetadata
from ..mega_moe.route import _permute_topk_input
from ._planner.plan import ExpertExecutionPlan
from .planner import validate_quotas as validate_quotas


@dataclass(frozen=True)
class _LoweredPlacement:
    """Per-invocation route and weight-copy metadata owned by MegaMoE."""

    virtual_ids: torch.Tensor
    counts_by_source: torch.Tensor
    copies: torch.Tensor
    borrowed_capacity: int
    receive_capacity: int
    local_receive_capacity: int
    published_slots: int
    copies_by_rank: tuple[tuple[int, ...], ...]
    owner_rows: tuple[int, ...]
    route_metadata: RouteMetadata | None


def remap_expert_ids(hidden, ids, sorted_ids, inverse):
    """Map stable logical occurrences to their physical expert IDs."""
    if (inverse is None and ids.device.type == "npu" and
            0 < ids.numel() <= 32768 and ids.shape[1] <= 8):
        _, inverse = _permute_topk_input(hidden.new_zeros((ids.shape[0], 1)), ids.int())
    if inverse is not None:
        return sorted_ids.index_select(0, inverse.flatten()).view_as(ids)
    order = torch.argsort(ids.flatten().float(), stable=True)
    remapped = torch.empty_like(sorted_ids)
    remapped.scatter_(0, order, sorted_ids)
    return remapped.view_as(ids)


def validate_lowered_ids(ids: torch.Tensor, virtual_ids: torch.Tensor, plan: ExpertExecutionPlan, rank: int) -> None:
    """Check the generated token order and all physical quotas on this source."""
    if (virtual_ids.shape != ids.shape or virtual_ids.device != ids.device
            or virtual_ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Lowered IDs must be integers on the source Top-K shape and device")
    physical = virtual_ids.flatten().to(device="cpu", dtype=torch.int64)
    if physical.numel() and (int(physical.min()) < 0 or int(physical.max()) >= plan.config.physical_experts):
        raise ValueError("Lowered IDs exceed the physical expert range")
    logical = torch.tensor(plan.physical_to_logical, dtype=torch.int64)
    if not torch.equal(logical[physical], ids.flatten().to(device="cpu", dtype=torch.int64)):
        raise ValueError("Lowered IDs changed the logical expert at a source Top-K position")
    histogram = physical.bincount(minlength=plan.config.physical_experts)
    if tuple(histogram.tolist()) != plan.dispatch_counts[rank]:
        raise ValueError("Lowered IDs disagree with the source's physical dispatch quotas")
