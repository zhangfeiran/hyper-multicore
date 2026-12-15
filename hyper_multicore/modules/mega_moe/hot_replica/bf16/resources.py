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
"""Internal placement and weight binding for the existing BF16 execution backend."""

from __future__ import annotations

import weakref
from typing import Any

import torch

from hyper_multicore.modules.mega_moe.heap_manager import _WorkspaceLayout
from hyper_multicore.modules.mega_moe.route import PreparedTopKRoute

from ..placement import _LoweredPlacement
from ..mx_gradient import MXGradientPool
from ..device_route import prepare_device_route
from .native import load_bridge
from .bank import ExpertWeightBinding, ReplicaExecutionMode, SharedExpertPool
from .pipeline import ReplicaPipeline


_SHARED_BANKS = weakref.WeakKeyDictionary()


def _get_mega_bank(hidden, owner, *, tokens, received, preferred_receive=None, pipeline=False,
                   mx_guest_slots=None):
    """Register a HotReplica allocation in the existing MegaMoE heap transaction."""
    parent = owner.parent
    spec = parent.spec
    manager = parent.heap_manager
    dedicated = owner.dedicated_bank
    owner_id = id(owner) if dedicated else None
    extent = owner.bank_extent if pipeline else None
    cube_cores = spec.num_cube_cores
    key = (spec.local_experts, spec.hidden_size, spec.intermediate_size, hidden.dtype, owner_id, extent,
           cube_cores)
    if mx_guest_slots is not None:
        key += (spec.ep_group, spec.expert_weight_layout, spec.transport_engine, mx_guest_slots)
    with manager.access():
        banks = _SHARED_BANKS.setdefault(manager, weakref.WeakValueDictionary())
        pool = banks.get(key)
        if pool is None or pool.closed:
            pool_type = SharedExpertPool if mx_guest_slots is None else MXGradientPool
            options = ({"pipeline": pipeline and dedicated} if mx_guest_slots is None else
                       {"guest_slots": mx_guest_slots})
            pool = pool_type(
                hidden, spec.ep_group, spec.local_experts, spec.intermediate_size,
                spec.num_cube_cores, spec.expert_weight_layout, root=manager, access=manager.access,
                **options,
            )
            reservation = {
                "kind": pool.pool_kind, "layout": spec.expert_weight_layout, "local_experts": spec.local_experts,
            }
            signature = (
                pool.pool_kind, spec.local_experts, spec.hidden_size, spec.intermediate_size,
                str(hidden.dtype), spec.expert_weight_layout, cube_cores,
            )
            if pipeline:
                if not dedicated:
                    pool.pipeline = ReplicaPipeline(pool, shared_layouts=True)
                pool.bank_experts = extent
                signature += (pool.bank_experts,)
            if mx_guest_slots is not None:
                signature += (mx_guest_slots,)
            layout = _WorkspaceLayout(pool.allocation_bytes, signature, spec.local_experts)
            added = manager.reserve(
                ((reservation, layout),), allow_resize=True,
                workspace_growth=(parent.workspace, tokens, received), preferred_receive=preferred_receive,
            )
            try:
                manager.bind(pool, spec, reservation)
            except Exception:
                manager.rollback_reservations(added, None)
                raise
            try:
                pool.allocate()
            except Exception:
                manager.close_workspace(pool)
                manager.rollback_reservations(added, None)
                raise
            banks[key] = pool
            pool.owners = set()
        pool.owners.add(owner)
        return pool


def _release_mega_bank(owner):
    """Close a bank when its last placement owner has been released."""
    pool = owner.pool
    if pool is not None:
        manager = owner.parent.heap_manager
        with manager.access():
            if len(pool.owners) == 1 and owner in pool.owners and not pool.closed:
                manager.close_workspace(pool)
            pool.owners.discard(owner)
            owner.pool = None


class PlacementResources:
    """Own BF16 weight and gradient storage for a device-planned route."""

    @staticmethod
    def initial_bank_bytes(parent: Any, tensor: torch.Tensor, *, dedicated: bool) -> int:
        """Include the mandatory bank in the first adaptive heap reservation."""
        spec = parent.spec
        manager = parent.heap_manager
        pool = SharedExpertPool(
            tensor, spec.ep_group, spec.local_experts, spec.intermediate_size,
            spec.num_cube_cores, spec.expert_weight_layout, root=manager, access=manager.access,
        )
        pool.bank_experts = _bank_extent(spec)
        pool.pipeline = ReplicaPipeline(pool, shared_layouts=not dedicated)
        return pool.allocation_bytes

    def __init__(self, parent: Any, specification: dict[str, Any], *, rank_nodes: tuple[int, ...]) -> None:
        """Retain a fixed guest budget and acquire the bank on first use."""
        self.parent = parent
        self.pool = None
        self.replica_slots_per_rank = specification["replica_slots_per_rank"]
        self.receive_capacity_percent = specification["receive_capacity_percent"]
        self.rank_nodes = rank_nodes
        self.dedicated_bank = specification.get("replica_bank") == "dedicated"
        self.bank_extent = _bank_extent(parent.spec)
        self.device_route = None
        self.mte_edges = ()
        self.statistics = {"invocations": 0, "placements": 0}

    def prepare_route(
        self, hidden: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor,
        supplied_counts: torch.Tensor | None, mask: int,
    ) -> PreparedTopKRoute:
        """Use logical source permutation for the device plan, including empty plans."""
        return prepare_device_route(self, hidden, ids, probs, supplied_counts, mask)

    def bind_device(
        self, hidden: torch.Tensor, placement: _LoweredPlacement, bands: bool,
    ) -> ExpertWeightBinding:
        """Keep the same device edge table through publication and gradient return."""
        del bands  # BF16 always uses contiguous source intervals.
        spec = self.parent.spec
        bf16 = spec.partial_weight_grad_dtype != "float32"
        role = load_bridge().replica_role(
            placement.copies, placement.route_metadata.group_list, spec.rank_id, bf16,
        )
        if self.pool is None:
            self.pool = _get_mega_bank(
                hidden, self, tokens=spec.local_num_tokens, received=placement.receive_capacity, pipeline=True,
            )
        mode = ReplicaExecutionMode.BF16_BAND if bf16 else ReplicaExecutionMode.FP32_BAND
        return ExpertWeightBinding(self.pool, placement, spec.expert_weight_layout, mode, role,
                                   full_projection=spec.architecture == 3510)

    def record_submission(self, mode: ReplicaExecutionMode) -> None:
        """Count a submitted forward using the final execution protocol."""
        self.statistics["placements"] += 1
        mode_key = mode.value + "_bindings"
        self.statistics[mode_key] = self.statistics.get(mode_key, 0) + 1

    def can_close(self) -> bool:
        """Allow close after retained bank users have drained."""
        return self.pool is None or self.pool.can_close()

    def close(self) -> None:
        """Release the placement's ownership of the expert bank."""
        _release_mega_bank(self)


def _bank_extent(spec):
    """Owners need one BF16 weight span and one partial dW span per projection."""
    return (3 if spec.partial_weight_grad_dtype == "float32" else 2) * spec.local_experts
