# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Prepare bounded replica quotas for the shared BF16 executor."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from hyper_multicore.modules.mega_moe.route import PlacementWire, RouteMetadata, _host_count_metadata, _upload_route_tensor
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec

from ..placement import _LoweredPlacement, remap_expert_ids
from ..planner.capacity import ExpertReplicaConfig
from ..planner.hot_replica import HotReplicaPlanner, replica_slot_budget
from ..planner.plan import ExpertExecutionPlan
from ..planner.receive import ReplicaCost
from ..render import render_plan



def supports_bounded_placement(spec: MegaMoeSpec) -> bool:
    """A3 MTE Push and Pull use the same agreed quota plan."""
    return spec.architecture == 2201 and spec.transport_engine == "mte"


@dataclass(frozen=True)
class _Geometry:
    """Cached routing tables and capacity shared by calls with equal source counts."""

    sorted_ids: torch.Tensor
    counts: torch.Tensor
    copies: torch.Tensor
    owners: tuple[tuple[int, ...], ...]
    width: int
    peak: int
    local: int
    metadata: RouteMetadata | None
    owner_rows: tuple[int, ...]
    published_slots: int

    def lower(self, hidden: torch.Tensor, ids: torch.Tensor, inverse: torch.Tensor | None) -> _LoweredPlacement:
        """Remap this call's original Top-K order against the cached geometry."""
        remapped = remap_expert_ids(hidden, ids, self.sorted_ids, inverse)
        return _LoweredPlacement(
            remapped, self.counts, self.copies, self.width, self.peak, self.local,
            self.published_slots, self.owners, self.owner_rows, self.metadata,
        )


def render_geometry(
    plan: ExpertExecutionPlan, spec: MegaMoeSpec, device: torch.device, maximum: int,
    *, borrowed: int | None = None, prepare_metadata: bool = True,
) -> _Geometry:
    """Pack count rows and only active guest columns in the common route format."""
    config = plan.config
    rank = spec.rank_id
    if borrowed is None:
        borrowed = plan.compact_borrowed_width
    sorted_ids, table, owners = render_plan(plan, rank, borrowed)
    items = (sorted_ids, table, np.asarray(owners, dtype=np.int32))
    ids, counts, copies = (_upload_route_tensor(torch.from_numpy(item), device) for item in items)
    receive = plan.destination_loads
    metadata = None
    if prepare_metadata:
        metadata = _host_count_metadata(table, spec, max(1, receive[rank]), device)
        metadata = replace(metadata, plan_tokens=max(128, ((maximum + 127) // 128) * 128),
                           local_num_tokens=len(items[0]) // spec.top_k)
    published = max((slot + 1 for slot, expert in enumerate(owners[rank]) if expert >= 0), default=0)
    return _Geometry(ids, counts, copies, owners, borrowed, max(receive), receive[rank], metadata,
                     plan.destination_counts[rank][:config.home_experts], published)


class BoundedPlacement:
    """Cache the last immutable geometry for one execution resource."""

    def __init__(self, spec: MegaMoeSpec, *, replica_slots_per_rank: int | None = None,
                 nodes: tuple[int, ...] = ()) -> None:
        """Fix the topology and slot budget for this resource lifetime."""
        self.spec = spec
        slots = replica_slot_budget(spec.local_experts, replica_slots_per_rank)
        self.config = ExpertReplicaConfig(spec.num_experts, spec.ep_size, slots)
        self.nodes = nodes
        self.snapshot = None
        self.key = None
        self.geometry = None

    def clear(self) -> None:
        """Release cached device tensors owned by the last rendered geometry."""
        self.key = None
        self.snapshot = None
        self.geometry = None

    def select(
        self, hidden: torch.Tensor, ids: torch.Tensor, counts: torch.Tensor, source_rows: list[int],
        inverse: torch.Tensor | None, prices: ReplicaCost, snapshot: PlacementWire | None = None,
        *, planner: HotReplicaPlanner, host_rows: list[list[int]] | None = None, limit: int | None = None,
    ) -> _LoweredPlacement | None:
        """Choose and materialize one plan for the agreed counts and receive budget."""
        spec = self.spec
        if snapshot is not None:
            wire = snapshot.wire[:, 3:]
        elif host_rows is not None:
            wire = np.asarray(host_rows, dtype=np.int32)[:, 3:]
        else:
            wire = counts.cpu().numpy()

        stream = torch.npu.current_stream(hidden.device) if hidden.device.type == "npu" else None
        key = (prices, hidden.device, stream, torch.is_inference_mode_enabled(), limit)
        if self.key != key or not np.array_equal(self.snapshot, wire):
            plan = planner._search(wire, self.config, self.nodes, prices, limit)  # pylint: disable=protected-access
            maximum = max(source_rows) // spec.top_k
            geometry = None if plan is None else render_geometry(
                plan, spec, hidden.device, maximum, prepare_metadata=not spec.batch_experts,
            )
            self.key, self.snapshot, self.geometry = key, wire.copy(), geometry
        return None if self.geometry is None else self.geometry.lower(hidden, ids, inverse)
