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

from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import os
import weakref
from typing import Any, TYPE_CHECKING

import numpy as np
import torch

from hyper_multicore import _collective
from hyper_multicore.modules.mega_moe import a3_indexed

from hyper_multicore.modules.mega_moe.heap_manager import _HeapCapacityError, _WorkspaceLayout
from hyper_multicore.modules.mega_moe.route import (
    PlacementWire, PlacementWireCache, RouteMetadata, _host_count_metadata, _METADATA_ALIGNMENT,
    _route_from_fields, _upload_route_tensor,
)
from hyper_multicore.modules.mega_moe.spec import (
    MegaMoeSpec, _COMMUNICATION_SPLIT, _align_capacity, _resolve_receive_capacity,
)

from ..checkpoint import is_checkpointing
from ..placement import _LoweredPlacement, remap_expert_ids, validate_lowered_ids, validate_quotas
from ..planner.api import BasePlanner, PlacementRequest
from ..planner.hot_replica import HotReplicaPlanner, replica_slot_budget
from ..planner.plan import ExpertExecutionPlan, ExpertReplicaConfig
from ..planner.receive import ReplicaCost, receive_limit, select_push_layout
from .bank import ExpertWeightBinding, ReplicaExecutionMode, SharedExpertPool
from .device_route import device_bounds
from .pipeline import ReplicaPipeline, fused_replica_slots, supports_bounded_placement, supports_pipeline

_PUSH_GEOMETRY_CACHE_ENTRIES = 16
_PUSH_GEOMETRY_CACHE_BYTES = 8 * 1024 * 1024

if TYPE_CHECKING:
    from hyper_multicore.modules.mega_moe.route import _RouteSummary


def _indexed_maps(slots: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Lower contiguous logical runs into both physical row maps."""
    lengths = counts[slots]
    active = lengths != 0
    slots, lengths = slots[active], lengths[active]
    starts = lengths.cumsum(dtype=np.int32) - lengths
    offsets = counts.cumsum(dtype=np.int32) - counts
    logical_starts = np.zeros_like(offsets)
    logical_starts[slots] = starts
    positions = np.arange(int(lengths.sum()), dtype=np.int32)
    maps = np.empty((2, positions.size), dtype=np.int32)
    np.add(positions, np.repeat(offsets[slots] - starts, lengths), out=maps[0])
    np.add(positions, np.repeat(logical_starts - offsets, counts), out=maps[1])
    return maps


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

    def storage_bytes(self) -> int:
        """Count resident device tables, including the shared metadata buffer."""
        tensors = [self.sorted_ids, self.counts, self.copies]
        if self.metadata is not None:
            tensors.append(self.metadata.group_list)
        allocations = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
        return sum(allocations.values())

    def lower(self, hidden: torch.Tensor, ids: torch.Tensor, inverse: torch.Tensor | None,
              *, indexed: bool = False) -> _LoweredPlacement:
        """Remap this call's original Top-K order against the cached geometry."""
        if indexed:
            logical_to_physical, physical_to_logical = self.sorted_ids.unbind(0)
            return _LoweredPlacement(
                None, self.counts, self.copies, self.width, self.peak, self.local,
                self.published_slots, self.owners, self.owner_rows, self.metadata,
                logical_to_physical.index_select(0, inverse.reshape(-1)), physical_to_logical,
            )
        remapped = remap_expert_ids(hidden, ids, self.sorted_ids, inverse)
        return _LoweredPlacement(
            remapped, self.counts, self.copies, self.width, self.peak, self.local,
            self.published_slots, self.owners, self.owner_rows, self.metadata,
        )


def render_geometry(
    plan: ExpertExecutionPlan, spec: MegaMoeSpec, device: torch.device, maximum: int,
    *, borrowed: int | None = None, prepare_metadata: bool = True, indexed: bool = False,
) -> _Geometry:
    """Pack count rows and only active guest columns in the common route format."""
    config = plan.config
    rank, home, ranks, full = spec.rank_id, config.home_experts, config.ep_size, config.slots_per_rank
    if borrowed is None:
        borrowed = plan.compact_borrowed_width
    width = home + borrowed
    if any(expert >= 0 for row in plan.slot_to_logical for expert in row[width:]):
        raise ValueError("render_plan cannot truncate active guest slots")
    owners = tuple(row[home:width] for row in plan.slot_to_logical)
    table = np.frombuffer(plan.dispatch_counts_bytes, dtype=np.int32).reshape(ranks, ranks, full)
    if np.any(table[:, :, width:]):
        raise ValueError("render_plan cannot truncate nonzero guest dispatch counts")
    table = table[:, :, :width].copy().reshape(ranks, -1)
    logical = np.asarray(plan.slot_to_logical, dtype=np.int32)[:, :width].reshape(-1)
    slots = np.argsort(logical, kind="stable").astype(np.int32, copy=False)
    sorted_ids = _indexed_maps(slots, table[rank]) if indexed else np.repeat(slots, table[rank, slots])
    items = (sorted_ids, table, np.asarray(owners, dtype=np.int32))
    ids, counts, copies = (_upload_route_tensor(torch.from_numpy(item), device) for item in items)
    receive = plan.destination_loads
    metadata = None
    if prepare_metadata:
        metadata = _host_count_metadata(table, spec, max(1, receive[rank]), device)
        metadata = replace(metadata, plan_tokens=max(128, ((maximum + 127) // 128) * 128),
                           local_num_tokens=int(table[rank].sum()) // spec.top_k)
    published = max((slot + 1 for slot, expert in enumerate(owners[rank]) if expert >= 0), default=0)
    return _Geometry(ids, counts, copies, owners, borrowed, max(receive), receive[rank], metadata,
                     plan.destination_counts[rank][:home], published)


@lru_cache(maxsize=64)
def _layout_fields(ranks: int, home: int, guest: int):
    """Offsets of the compact count table, copies and the standard 13 route fields."""
    width = home + guest
    columns = ranks * width
    sizes = (ranks * columns, ranks * guest, *([columns] * 4), width, *([columns] * 8))
    offset, fields = 0, []
    for i, size in enumerate(sizes):
        dtype = torch.int32 if i in (0, 1, 7, 8, 13, 14) else torch.int64
        end = offset + size * dtype.itemsize
        fields.append((offset, end, dtype))
        offset = end + (-end) % _METADATA_ALIGNMENT
    return offset, fields


def _unpack_push_layout(result, spec, device, maximum, indexed) -> _Geometry:
    """Upload small tables once, keeping the source order out of saved route storage."""
    packet, mapping, owners, owner_rows, local, peak, active = result
    ranks, guest = spec.ep_size, len(owners[0])
    expected, fields = _layout_fields(ranks, spec.local_experts, guest)
    if len(packet) != expected or len(mapping) % (spec.top_k * (8 if indexed else 4)):
        raise RuntimeError("Invalid native Push table size")
    buffer = _upload_route_tensor(torch.frombuffer(packet, dtype=torch.uint8), device)
    counts, copies, *route = [buffer[start:end].view(dtype) for start, end, dtype in fields]
    ids = (torch.frombuffer(mapping, dtype=torch.int32) if mapping else torch.empty(0, dtype=torch.int32))
    if indexed:
        ids = ids.view(2, -1)
    ids = _upload_route_tensor(ids, device)
    metadata = _route_from_fields(route, max(1, local), spec.hidden_size, bool(active))
    metadata = replace(metadata, plan_tokens=max(128, _align_capacity(maximum)),
                       local_num_tokens=ids.shape[-1] // spec.top_k)
    published = sum(expert >= 0 for expert in owners[spec.rank_id])
    return _Geometry(ids, counts.view(ranks, -1), copies.view(ranks, guest), owners, guest, peak, local,
                     metadata, owner_rows, published)


class BoundedPlacement:
    """Cache immutable routing geometry within one execution resource."""

    def __init__(self, spec: MegaMoeSpec, *, replica_slots_per_rank: int | None = None,
                 nodes: tuple[int, ...] = ()) -> None:
        """Fix the topology and slot budget for this resource lifetime."""
        self.spec = spec
        slots = replica_slot_budget(spec.local_experts, replica_slots_per_rank)
        self.config = ExpertReplicaConfig(spec.num_experts, spec.ep_size, slots)
        self.nodes = nodes
        self.snapshot = self.key = self.geometry = None
        history = (spec.architecture == 2201 and spec.dispatch_mode == "push"
                   and os.environ.get("HMC_A3_PUSH_GEOMETRY_HISTORY") == "1")
        self.packed_push = (spec.architecture == 2201 and spec.dispatch_mode == "push" and not spec.batch_experts
                            and spec.ep_size * spec.num_experts <= 16384
                            and os.environ.get("HMC_A3_PACKED_PLANNER") == "1")
        self.packed_calls = 0
        self._push_history = OrderedDict() if history else None
        self._history_bytes = 0

    def clear(self) -> None:
        """Release cached device tensors owned by the last rendered geometry."""
        self.key = self.snapshot = self.geometry = None
        if self._push_history is not None:
            self._push_history.clear()
        self._history_bytes = 0

    def select(
        self, hidden: torch.Tensor, ids: torch.Tensor, counts: torch.Tensor, source_rows: list[int],
        inverse: torch.Tensor | None, prices: ReplicaCost, snapshot: PlacementWire | None = None,
        *, planner: HotReplicaPlanner, host_rows: list[list[int]] | None = None, limit: int | None = None,
        indexed: bool = False,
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
        key = (prices, hidden.device, stream, torch.is_inference_mode_enabled(), limit, indexed)
        if self.key != key or not np.array_equal(self.snapshot, wire):
            history = self._push_history
            history_key = (key, wire.tobytes()) if history is not None else None
            cached = history.get(history_key) if history is not None else None
            if cached is not None:
                geometry, _ = cached
                history.move_to_end(history_key)
            else:
                maximum = max(source_rows) // spec.top_k
                geometry = self._render(planner, wire, prices, limit, hidden.device, maximum, indexed)
                if history is not None:
                    self._remember_push_geometry(history_key, geometry)
            self.key, self.snapshot, self.geometry = key, wire.copy(), geometry
        return None if self.geometry is None else self.geometry.lower(hidden, ids, inverse, indexed=indexed)

    def _render(self, planner, wire, prices, limit, device, maximum, indexed):
        """Choose the packed ABI only for the canonical A3 planner and supported tables."""
        spec = self.spec
        if self.packed_push and type(planner) is HotReplicaPlanner and wire.dtype == np.int32:
            result = select_push_layout(wire, self.config, self.nodes, prices, limit=limit,
                                        cross_node_cost=planner.cross_node_cost, rank=spec.rank_id,
                                        hidden=spec.hidden_size, alignment=_METADATA_ALIGNMENT, indexed=indexed)
            if result is not None:
                self.packed_calls += 1
                return _unpack_push_layout(result, spec, device, maximum, indexed) if result else None
        plan = planner._search(wire, self.config, self.nodes, prices, limit)  # pylint: disable=protected-access
        return None if plan is None else render_geometry(
            plan, spec, device, maximum, prepare_metadata=not spec.batch_experts, indexed=indexed,
        )

    def _remember_push_geometry(self, key, geometry):
        """Keep exact counts and reusable tensors across interleaved layers."""
        size = len(key[1]) + (0 if geometry is None else geometry.storage_bytes())
        if size > _PUSH_GEOMETRY_CACHE_BYTES:
            return
        history = self._push_history
        while len(history) >= _PUSH_GEOMETRY_CACHE_ENTRIES or self._history_bytes + size > _PUSH_GEOMETRY_CACHE_BYTES:
            _, (_, evicted) = history.popitem(last=False)
            self._history_bytes -= evicted
        history[key] = geometry, size
        self._history_bytes += size


_SHARED_BANKS = weakref.WeakKeyDictionary()


def _get_mega_bank(hidden, owner, *, tokens, received, preferred_receive=None, pipeline=False):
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
    with manager.access():
        banks = _SHARED_BANKS.setdefault(manager, weakref.WeakValueDictionary())
        pool = banks.get(key)
        if pool is None or pool.closed:
            pool = SharedExpertPool(
                hidden, spec.ep_group, spec.local_experts, spec.intermediate_size,
                spec.num_cube_cores, spec.expert_weight_layout, root=manager, access=manager.access,
                pipeline=pipeline and dedicated,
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


class PlacementResources:
    """Select BF16 routes and own their lazy expert bank."""

    def __init__(self, parent: Any, specification: dict[str, Any], shared: bool, *,
                 bf16_partials: bool = False, rank_nodes: tuple[int, ...] = ()) -> None:
        """Attach lazy placement resources to one existing BF16 owner."""
        self.parent = parent
        self.shared = shared
        self.pool = None
        self.replica_slots_per_rank = specification.get("replica_slots_per_rank")
        self.cross_node_cost = specification.get("cross_node_cost")
        self.receive_capacity_percent = specification.get("receive_capacity_percent")
        self.rank_nodes = rank_nodes
        planner_key = specification.get("planner_key") or ()
        built_in = planner_key[:2] == (HotReplicaPlanner.__module__, HotReplicaPlanner.__qualname__)
        spec = parent.spec
        can_split_weights = supports_bounded_placement(spec)
        self.requires_fused_return = can_split_weights and spec.expert_weight_layout == "EIO"
        supported = built_in and can_split_weights
        self.bounded = (BoundedPlacement(spec, replica_slots_per_rank=self.replica_slots_per_rank,
                                        nodes=rank_nodes)
                        if supported else None)
        self.wire_cache = PlacementWireCache.for_spec(spec) if supported else None
        self.indexed_push = self.wire_cache is not None and a3_indexed.qualify(
            spec, specification.get("indexed_push", False), rank_nodes)
        self.dedicated_bank = specification.get("replica_bank") == "dedicated"
        self.pipeline_enabled = False
        if can_split_weights:
            fp32_partials = self._uses_fp32_partials()
            self.pipeline_enabled = (fp32_partials or bf16_partials) and supports_pipeline(
                spec, 1, bank_experts=self.bank_extent, bf16_partials=not fp32_partials)
        self.device_bounds = device_bounds(self, specification.get("device_bounds"))
        self.statistics = {
            "invocations": 0, "placement_candidates": 0, "placements": 0,
            "heap_rejections": 0, "protocol_rejections": 0,
            "route_replays": 0, "route_replay_misses": 0, "skipped_recomputes": 0,
        }

    def select(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        gathered: torch.Tensor,
        summary: _RouteSummary,
        source_rows: list[int],
        inverse: torch.Tensor | None,
        autograd_mask: int,
        *,
        planner: BasePlanner,
        host_rows: list[list[int]] | None = None,
        snapshot: PlacementWire | None = None,
        indexed: bool = False,
    ) -> ExpertWeightBinding | None:
        """Choose a virtual route only after the existing count exchange validates it."""
        self.statistics["invocations"] += 1
        spec = self.parent.spec
        total = sum(source_rows)
        checkpointing = is_checkpointing()
        training = checkpointing or (bool(autograd_mask & 1) and bool(autograd_mask & 0b11110))
        if self.bounded is None:
            limit = receive_limit(self.receive_capacity_percent, total, spec.ep_size)
            request = self.request(hidden, gathered, summary, total, training, checkpointing, host_rows)
            placement = self._select_custom(planner, request, hidden, ids, inverse, limit,
                                            mandatory=limit is not None and summary.maximum > limit)
        else:
            prices, limit, keep_home = planner._policy(  # pylint: disable=protected-access
                spec.hidden_size, spec.intermediate_size, spec.num_cube_cores, training,
                spec.transport_engine, summary.maximum, total, spec.ep_size,
            )
            if keep_home:
                return None
            placement = self.bounded.select(
                hidden, ids, gathered[:, 3:], source_rows, inverse, prices, snapshot,
                planner=planner, host_rows=host_rows, limit=limit, indexed=indexed,
            )
        mandatory = limit is not None and summary.maximum > limit
        return self.bind(hidden, placement, tokens=summary.plan_tokens,
                         mandatory=mandatory, training=training)

    def _select_custom(self, planner, request, hidden, ids, inverse, limit, *, mandatory):
        """Converge bad quotas and verify that every EP rank will execute the same dispatch."""
        placement, signature, failure = None, None, None
        try:
            result = planner.plan(request)
            if result is not None:
                spec = self.parent.spec
                slots = spec.local_experts
                if isinstance(planner, HotReplicaPlanner):
                    slots = replica_slot_budget(slots, planner.replica_slots_per_rank)
                plan = validate_quotas(result, request, slots=slots)
                if plan is not None:
                    peak = max(plan.destination_loads)
                    if limit is not None and peak > limit:
                        raise ValueError(f"Expert placement exceeds receive limit {limit} rows")
                    width = plan.config.replica_slots_per_rank
                    geometry = render_geometry(plan, spec, ids.device, 0, borrowed=width, prepare_metadata=False)
                    placement = geometry.lower(hidden, ids, inverse)
                    validate_lowered_ids(ids, placement.virtual_ids, plan, spec.rank_id)
                    counts_digest = sha256(plan.dispatch_counts_bytes).digest()
                    signature = (width, placement.copies_by_rank, counts_digest)
            if mandatory and placement is None:
                raise ValueError(f"No expert placement found within receive limit {limit} rows")
        except Exception as error:  # pylint: disable=broad-exception-caught
            failure = error
        report = None if failure is None else _collective.failure_report(failure)
        results = _collective.exchange(
            (signature, report), group=self.parent.spec.ep_group, failure_prefix="HotReplica planner agreement",
        )
        signatures, failures = zip(*results)
        if any(failures):
            details = _collective.format_collective_failures(failures)
            raise ValueError(f"HotReplica planner rejected input on {details}") from failure
        if any(candidate != signatures[0] for candidate in signatures):
            raise ValueError("HotReplica planner placement differs across EP ranks")
        return placement

    def request(
        self, hidden: torch.Tensor, gathered: torch.Tensor, summary: _RouteSummary,
        total: int, training: bool, checkpointing: bool, host_rows: list[list[int]] | None,
    ) -> PlacementRequest:
        """Pass immutable logical counts from the count exchange to the custom planner."""
        spec = self.parent.spec
        rows = gathered[:, 3:].tolist() if host_rows is None else [row[3:] for row in host_rows]
        workspace = self.parent.workspace if spec.dispatch_mode == "push" else None
        return PlacementRequest(
            tuple(tuple(row) for row in rows), summary.maximum, total, spec.rank_id, hidden.shape[-1],
            spec.intermediate_size, spec.num_cube_cores, training, checkpointing=checkpointing,
            apply_probs_before_fc2=spec.apply_probs_before_fc2,
            ordinary_receive_capacity=(workspace.capacity_floor or None) if workspace is not None else None,
            rank_nodes=self.rank_nodes, dispatch_mode=spec.dispatch_mode, transport_engine=spec.transport_engine,
        )

    def _ensure_bank(self, hidden: torch.Tensor, placement: _LoweredPlacement, tokens: int, mandatory: bool) -> bool:
        """Lazily reserve and bind the shared or dedicated expert bank."""
        if self.pool is not None:
            return True
        spec = self.parent.spec
        source = max(_COMMUNICATION_SPLIT, _align_capacity(tokens))
        preferred = None
        if self.shared and spec.dispatch_mode == "push":
            source_rows = source * spec.top_k
            preferred = _resolve_receive_capacity(spec.initial_capacity_factor, source_rows, spec.ep_size)
            limit = receive_limit(self.receive_capacity_percent, source_rows * spec.ep_size, spec.ep_size)
            if limit is not None:
                preferred = min(preferred, _align_capacity(limit))
        try:
            self.pool = _get_mega_bank(
                hidden, self, tokens=source, received=placement.receive_capacity,
                preferred_receive=preferred, pipeline=self.pipeline_enabled,
            )
            return True
        except _HeapCapacityError:
            self.statistics["heap_rejections"] += 1
            if mandatory:
                raise
            return False

    def bind(
        self, hidden: torch.Tensor, placement: _LoweredPlacement | None, *, tokens: int,
        mandatory: bool = False, training: bool = False, device_role: torch.Tensor | None = None,
    ) -> ExpertWeightBinding | None:
        """Use a prepared placement to bind the existing BF16 runtime."""
        if placement is None:
            return None
        spec = self.parent.spec
        experts = spec.num_experts + spec.ep_size * placement.borrowed_capacity
        if tuple(placement.counts_by_source.shape) != (spec.ep_size, experts):
            raise ValueError("Expert placement counts must match the EP group and borrowed capacity")
        self.statistics["placement_candidates"] += 1
        mode, slots = self._execution_mode(placement, device_role)
        if training and mode is ReplicaExecutionMode.STAGED:
            self.statistics["protocol_rejections"] += 1
            if not mandatory:
                return None
            dtype = "FP32" if self._uses_fp32_partials() else "BF16"
            raise RuntimeError(
                f"No fused dW band protocol with {dtype} partials fits the HotReplica training placement"
            )
        if not self._ensure_bank(hidden, placement, tokens, mandatory):
            return None
        if mode is not ReplicaExecutionMode.STAGED and (
                self.pool.pipeline is None or self.pool.blocks != spec.num_cube_cores):
            raise RuntimeError("The selected HotReplica protocol does not match its bank")
        return ExpertWeightBinding(
            self.pool, placement, spec.expert_weight_layout, mandatory=mandatory,
            execution_mode=mode, fused_slots=slots, device_role=device_role,
        )

    def record_submission(self, mode: ReplicaExecutionMode) -> None:
        """Count a submitted forward using the final execution protocol."""
        self.statistics["placements"] += 1
        mode_key = mode.value + "_bindings"
        self.statistics[mode_key] = self.statistics.get(mode_key, 0) + 1

    def _execution_mode(self, placement, device_role=None):
        """Check whether the configured partial dtype fits the active slots."""
        if self.pipeline_enabled and (placement.copies_by_rank or device_role is not None):
            fp32_partials = self._uses_fp32_partials()
            slots = fused_replica_slots(
                self.parent.spec, placement, bank_experts=self.bank_extent, bf16_partials=not fp32_partials)
            if slots:
                mode = ReplicaExecutionMode.FP32_BAND if fp32_partials else ReplicaExecutionMode.BF16_BAND
                return mode, slots
        return ReplicaExecutionMode.STAGED, None

    def _uses_fp32_partials(self):
        """Use the same partial-gradient dtype as the ordinary placed launch."""
        spec = self.parent.spec
        return spec.partial_weight_grad_dtype == "float32"

    @property
    def bank_extent(self) -> int:
        """Keep the guest partial suffix aligned without overlapping weights."""
        spec = self.parent.spec
        extent = (3 if self._uses_fp32_partials() else 2) * spec.local_experts
        if extent % 2 and self.requires_fused_return and spec.hidden_size * spec.intermediate_size % 2:
            # One BF16 expert record makes the end of both allocations a valid FP32 base.
            extent += 1
        return extent

    def can_close(self) -> bool:
        """Allow close after retained bank users have drained."""
        return self.pool is None or self.pool.can_close()

    def close(self) -> None:
        """Release the placement's ownership of the expert bank."""
        if self.bounded is not None:
            self.bounded.clear()
        if self.wire_cache is not None:
            self.wire_cache.clear()
        pool, self.pool = self.pool, None
        if pool is not None:
            manager = self.parent.heap_manager
            with manager.access():
                pool.owners.discard(self)
                if not pool.owners and not pool.closed:
                    manager.close_workspace(pool)
