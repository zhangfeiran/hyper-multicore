# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bind aligned Ascend950 routes to the shared MegaMoe MXFP8 executor."""

import os
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np
import torch

from hyper_multicore.torch import ops as multicore_ops

from .. import route
from ..heap_manager import _HeapCapacityError
from .bf16.resources import _get_mega_bank, _release_mega_bank
from .mx_fixed_route import (
    MXDeviceReplicaRoute, MXFixedReplicaRoute, guest_bands, local_empty_dispatch, logical_source, phase_invariant_source,
    home_prefix, replica_share_mask, spread_sources,
)
from .mx_gradient import MXGradientPool
from .mx_checkpoint import prepare_output_replay
from .mx_prefetch import MXDeviceWeightPrefetch, MXWeightPrefetch
from .placement import _LoweredPlacement
from .planner.aligned import materialize_aligned_moves
from .planner.plan import ExpertReplicaConfig
from .planner.hot_replica import HotReplicaPlanner, replica_slot_budget
from .planner.receive import SourceQuota, receive_limit, select_replica_plan


_TRAINING_MASK = 1 << 7
_SNAPSHOT_MAX_BYTES = 256 * 1024
_GEOMETRY_CACHE_ENTRIES = 8
_GEOMETRY_CACHE_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class MXBindings:
    """Bind the invocation's exact quotas to serial weight and FP32 return storage."""

    placement: _LoweredPlacement
    prefetch: MXDeviceWeightPrefetch | MXWeightPrefetch
    gradients: MXGradientPool
    local_empty_dispatch: bool = False
    banded: bool = False


@dataclass(frozen=True)
class _MXCountSnapshot:
    """Source counts and expert totals from the same validated route."""

    counts: np.ndarray
    expert_totals: np.ndarray


@dataclass(frozen=True)
class _MXGeometry:
    """Exact device route descriptors and host transfer ownership."""

    sorted_ids: torch.Tensor
    counts: torch.Tensor
    copies: torch.Tensor
    owners: tuple
    loads: tuple
    rows: tuple
    metadata: route.RouteMetadata

    def storage_bytes(self):
        """Count backing storage once for offset views and the packed quota input."""
        views = (self.metadata,) if self.metadata._elements is None else (self.metadata, self.metadata._elements[1])
        storages = {}
        for tensor in (self.sorted_ids, self.counts, self.copies,
                       *(value for view in views for value in vars(view).values() if isinstance(value, torch.Tensor))):
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        return sum(storages.values())


def _snapshot_summary(gathered, spec, source_rows):
    """Use the same exact readback for count agreement and an active B2 plan."""
    wire = gathered.cpu().numpy()
    counts = wire[:, 3:]
    expert_totals = counts.sum(0, dtype=np.int64)
    expert_loads = expert_totals.reshape(spec.ep_size, spec.local_experts)
    rows = np.column_stack((wire[:, :3], counts.sum(1, dtype=np.int64), counts.min(1), counts.max(1),
                            expert_loads.sum(1), expert_loads.min(1))).tolist()
    result = route._summarize_dynamic_rows(rows, spec, all_experts_active=rows[spec.rank_id][7] > 0)
    source_rows.extend(row[3] for row in rows)
    return result, _MXCountSnapshot(counts, expert_totals)


def _source_indices(hidden, ids, spec):
    """Match the native permutation order using a single aligned payload tile."""
    if not ids.numel():
        return ids.new_empty(0, dtype=torch.int32), None
    (_, indices), counts = route._permute_and_count(hidden.new_empty((hidden.shape[0], 16)), ids, spec)
    return indices, counts


def _source_row_mode(hidden, ids, spec, mask):
    """Select a logical source transformation without reading any device values."""
    mode = os.getenv('HYPER_MULTICORE_A5_MX_SOURCE_ROWS', 'off')
    if mode not in ('off', 'packet', 'bf16', 'both', 'words', 'words_bf16'):
        raise ValueError('HYPER_MULTICORE_A5_MX_SOURCE_ROWS must be off, packet, bf16, both, words or words_bf16')
    if (mode == 'off' or spec.architecture != 3510 or spec.top_k != 8
            or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous()
            or not 0 < hidden.shape[1] <= 5120 or hidden.shape[1] % 64
            or ids.numel() * hidden.shape[1] >= 1 << 32):
        return 'off'
    kind = 'packet' if mask & route._SOURCE_FP8_PACKET_MASK else 'bf16'
    if mode in ('words', 'words_bf16'):
        if kind == 'packet':
            return 'words'
        return 'narrow' if mode == 'words_bf16' else 'off'
    return 'narrow' if mode in ('both', kind) else 'off'


def _permute_packet_words(packet, ids):
    """Use the native 16-bit copy path for the whole aligned data-and-scale packet."""
    rows, inverse = route._permute_topk_input(packet.view(torch.bfloat16), ids)
    return rows.view(torch.int8), inverse


def _expand_source_rows(rows, inverse):
    """Preserve the native stable logical order, including the scale bytes in packets."""
    return multicore_ops.mx_top8_rows(rows, inverse, expand=True), inverse


def _render_geometry(plan, spec, tokens, plan_tokens, device):
    """Materialize the selected aligned quotas in the common Push descriptor."""
    rank, config = spec.rank_id, plan.config
    home, stride = config.home_experts, config.slots_per_rank
    borrowed = plan.compact_borrowed_width
    width = home + borrowed
    owners = tuple(row[home:width] for row in plan.slot_to_logical)
    runs = plan.source_runs_for(rank)
    slots = np.fromiter((slot // stride * width + slot % stride for slot, _ in runs),
                        dtype=np.int32, count=len(runs))
    lengths = np.fromiter((rows for _, rows in runs), dtype=np.int64, count=len(runs))
    if lengths.sum() != tokens * spec.top_k:
        raise ValueError("MX placement quotas do not cover the current source")
    host_counts = np.frombuffer(plan.dispatch_counts_bytes, dtype=np.int32).reshape(config.ep_size, config.ep_size, stride)
    host_counts = host_counts[:, :, :width].reshape(-1)
    host_copies = np.asarray(owners, dtype=np.int32).reshape(-1)
    packed = np.concatenate((host_counts, host_copies, np.repeat(slots, lengths)))
    uploaded = route._upload_route_tensor(torch.from_numpy(packed), device)
    count_end = host_counts.size
    copy_end = count_end + host_copies.size
    counts = uploaded[:count_end].view(config.ep_size, config.ep_size * width)
    copies = uploaded[count_end:copy_end].view(config.ep_size, borrowed)
    sorted_ids = uploaded[copy_end:]
    loads = plan.destination_loads
    virtual_spec = replace(spec, num_experts=spec.ep_size * width)
    metadata = route._compute_route_metadata(counts[rank], counts, None, virtual_spec, max(1, loads[rank]))
    metadata = replace(metadata, local_num_tokens=tokens, plan_tokens=plan_tokens)
    return _MXGeometry(sorted_ids, counts, copies, owners, loads, plan.destination_counts[rank][:width], metadata)


class MXPlacementResources:
    """Select MXFP8 routes and own their lazy prefetch and FP32 return banks."""

    @staticmethod
    def initial_bank_bytes(parent, tensor, requested):
        """Size the mandatory first bank without allocating or binding it."""
        spec = parent.spec
        manager = parent.heap_manager
        pool = MXGradientPool(
            tensor, spec.ep_group, spec.local_experts, spec.intermediate_size,
            spec.num_cube_cores, spec.expert_weight_layout, root=manager, access=manager.access,
            guest_slots=replica_slot_budget(spec.local_experts, requested), device_edges=True,
        )
        return pool.allocation_bytes

    def __init__(self, parent, *, replica_slots_per_rank=None, dedicated_bank=False, cross_node_cost=None,
                 receive_capacity_percent=None, rank_nodes=(), fixed_replica_experts=None,
                 device_replica_planner=False, mte_edges=()):
        self.parent = parent
        self.pool = None
        self.dedicated_bank = dedicated_bank
        self.replica_slots_per_rank = replica_slots_per_rank
        self.cross_node_cost = cross_node_cost
        self.receive_capacity_percent = receive_capacity_percent
        self.planner = HotReplicaPlanner(replica_slots_per_rank=replica_slots_per_rank,
                                         cross_node_cost=cross_node_cost,
                                         receive_capacity_percent=receive_capacity_percent)
        spec = parent.spec
        slots = replica_slot_budget(spec.local_experts, replica_slots_per_rank)
        self.config = ExpertReplicaConfig(spec.num_experts, spec.ep_size, slots)
        self.nodes = rank_nodes or (0,) * spec.ep_size
        self.fixed_replica_experts = fixed_replica_experts
        self.device_replica_planner = device_replica_planner
        self.mte_edges = mte_edges
        self._bounded_route = None
        self._geometry_cache = OrderedDict()
        self._geometry_cache_bytes = 0
        self._previous_active = False
        self.statistics = dict(invocations=0, placements=0, mx_full_route_readbacks=0,
                               mx_packed_route_readbacks=0, mx_packed_home_routes=0, mx_geometry_hits=0,
                               mx_geometry_misses=0, mx_geometry_cache_peak_bytes=0)

    def _read_route(self, gathered, hidden, stream, source_rows, *, use_snapshot):
        spec, workspace = self.parent.spec, self.parent.workspace
        if use_snapshot:
            if self._previous_active:
                summary, snapshot = _snapshot_summary(gathered, spec, source_rows)
                self.statistics["mx_full_route_readbacks"] += 1
                return summary, None, None, snapshot
            packed = route._read_packed_dynamic_route(gathered, spec, hidden.shape[0], source_rows)
            if packed is not None:
                self.statistics["mx_packed_route_readbacks"] += 1
                return packed[0], None, packed[1], None
        summary, raw, metadata = route._read_cached_route(gathered, spec, workspace, hidden.device,
                                                          source_rows, stream=stream)
        return summary, raw, metadata, None

    def prepare_route(self, hidden, ids, probs, supplied_counts, mask, *, training):
        """Gather logical counts once and materialize only the route selected for this invocation."""
        parent = self.parent
        spec, workspace = parent.spec, parent.workspace
        flat_ids = route._validate_topk_inputs(hidden, ids, probs)
        if supplied_counts is not None:
            try:
                route._validate_supplied_counts(supplied_counts, spec.num_experts, flat_ids.device)
            except (TypeError, ValueError):
                if spec.ep_size == 1:
                    raise
                mask |= route._INVALID_COUNTS_MASK
        stream = torch.npu.current_stream(hidden.device)
        if self.fixed_replica_experts is not None or self.device_replica_planner:
            return self._prepare_bounded_replicas(hidden, ids, flat_ids, supplied_counts, mask, stream, probs)
        inverse = None
        router_counts = supplied_counts is not None
        if not router_counts and hidden.shape[0] * max(spec.hidden_size, spec.top_k) <= 2**31 - 1:
            inverse, supplied_counts = _source_indices(hidden, ids, spec)
        # Checkpoint forward and recomputation use the same training policy.
        mask |= _TRAINING_MASK if training else 0
        counts, payload, _ = route._dynamic_route_payload(
            hidden, flat_ids, spec, supplied_counts, mask, workspace, stream=stream)
        workspace.wait_for_reuse(stream=stream)
        gathered, work = route._start_dynamic_gather(payload, spec)
        if work is not None:
            work.wait()
        source_rows = []
        use_snapshot = (training and spec.auto_tokens and spec.ep_size * spec.num_experts > route._HOST_ROUTE_MAX_COUNTS
                        and gathered.numel() * gathered.element_size() <= _SNAPSHOT_MAX_BYTES)
        summary, raw, metadata, snapshot = self._read_route(gathered, hidden, stream, source_rows,
                                                            use_snapshot=use_snapshot)
        self.statistics["invocations"] += 1
        geometry = self._select(hidden, gathered, summary, raw, source_rows, mask, stream,
                                snapshot=snapshot, use_snapshot=use_snapshot)
        if geometry is not None:
            try:
                placed = self._prepare_virtual(hidden, ids, gathered, geometry, summary.plan_tokens, inverse, mask)
            except _HeapCapacityError:
                limit = receive_limit(self.planner.receive_capacity_percent, sum(source_rows), spec.ep_size)
                if limit is not None and summary.maximum > limit:
                    raise
            else:
                self._previous_active = True
                self.statistics["placements"] += 1
                return placed
        self._previous_active = False
        if metadata is not None and use_snapshot:
            self.statistics["mx_packed_home_routes"] += 1
        parent.prepare_auto_workspace(summary.plan_tokens, summary.maximum, hidden)
        permuted = route._permute_topk_input(hidden, ids)
        return route._finalize_dynamic_route(
            permuted, counts, summary, raw, metadata, None, gathered, spec, workspace,
            hidden.device, hidden.shape[0])

    def _prepare_bounded_replicas(self, hidden, ids, flat_ids, supplied_counts, mask, stream, probs):
        """Prepare bounded physical slots and the invocation's weight and gradient edges."""
        parent, spec = self.parent, self.parent.spec
        mask = route._source_packet_mask(spec, mask)
        workspace = parent.workspace
        if self._bounded_route is None:
            if self.fixed_replica_experts is None:
                self._bounded_route = MXDeviceReplicaRoute(spec, self.nodes, hidden.device, mte_edges=self.mte_edges)
            else:
                self._bounded_route = MXFixedReplicaRoute(self.fixed_replica_experts, spec, hidden.device)
        planner = self._bounded_route
        if self.fixed_replica_experts is None:
            mask |= replica_share_mask(spec)
        tokens = hidden.shape[0]
        valid = tokens <= spec.max_local_num_tokens and not (mask & route._INVALID_ROUTE_INPUT_MASK)
        logical = logical_source(mask)
        bands = guest_bands(mask)
        if local_empty_dispatch(mask):
            capability = getattr(torch.ops.hyper_multicore, 'mega_moe_mxfp8_local_empty_dispatch', None)
            if capability is None or not capability():
                raise RuntimeError("The loaded MXFP8 provider lacks local empty Dispatch credits")
        replay = (prepare_output_replay(self, hidden, ids, probs, supplied_counts, mask, stream)
                  if phase_invariant_source(mask) and spec.apply_probs_before_fc2 and spec.dispatch_mode == 'push'
                  else None)
        if replay is not None and replay.keep_state:
            # TN needs the true column quantization. Send the original BF16 rows once.
            mask &= ~route._SOURCE_FP8_PACKET_MASK
        permuted = None
        source_map = None
        row_mode = 'off'
        if valid and logical:
            if route._can_fuse_count(hidden, spec, supplied_counts):
                row_mode = _source_row_mode(hidden, ids, spec, mask)
                if row_mode == 'narrow':
                    source_map, supplied_counts = _source_indices(hidden, ids, spec)
                elif not (mask & route._SOURCE_FP8_PACKET_MASK):
                    permuted, supplied_counts = route._permute_and_count(hidden, ids, spec)
        elif valid:
            inverse, computed = _source_indices(hidden, ids, spec)
            if supplied_counts is None:
                supplied_counts = computed
        else:
            inverse = flat_ids.new_empty(0, dtype=torch.int32)
        counts, payload, invalid = route._dynamic_route_payload(
            hidden, flat_ids, spec, supplied_counts, mask, workspace, stream=stream,
        )
        if replay is not None:
            payload = replay.contribute(payload)
        workspace.wait_for_reuse(stream=stream)
        gathered, work = route._start_dynamic_gather(payload, spec)
        try:
            # A logical source needs only local IDs, so its permutation can overlap the gather.
            permutation_input = hidden if invalid else route._bounded_permutation_input(hidden, mask)
            if logical and not invalid and permuted is None:
                if source_map is not None:
                    permuted = _expand_source_rows(permutation_input, source_map)
                elif row_mode == 'words':
                    permuted = _permute_packet_words(permutation_input, ids)
                else:
                    permuted = route._permute_topk_input(permutation_input, ids)
        finally:
            if work is not None:
                work.wait()
        if replay is not None:
            gathered = replay.resolve(gathered)
        active_spec = parent._route_spec(spec.ep_size * planner.width)
        if invalid:
            # Preserve collective participation and reject the same wire on every device.
            flat_ids = flat_ids[:0]
        if logical:
            prefix = home_prefix(mask)
            virtual_wire, copies, offsets, sizes = planner.prepare_logical(
                gathered, spec.rank_id, spec.hidden_size, bands=bands, spread=spread_sources(mask), prefix=prefix)
            metadata = route._unpack_route_offsets(
                offsets, sizes, active_spec, active_spec.receive_capacity, guest_bands=bands, home_prefix=prefix)
            metadata = metadata.with_active_experts(False, tokens, active_spec.local_num_tokens)
            virtual_ids = None
        else:
            if self.fixed_replica_experts is None:
                virtual_wire, virtual_ids, copies = planner.prepare(gathered, flat_ids, inverse, spec.rank_id)
            else:
                virtual_wire, virtual_ids = planner.prepare(gathered, flat_ids, inverse, spec.rank_id)
                copies = planner.copies
            metadata = route._bounded_route_metadata(virtual_wire, active_spec, tokens)
        if invalid:
            stream.synchronize()
            raise RuntimeError("Input exceeds max_source_tokens or has invalid MegaMoe route participation")
        cap = spec.max_receive_rows
        placement = _LoweredPlacement(
            virtual_ids=None if logical else virtual_ids.view_as(ids),
            counts_by_source=virtual_wire[:, 3:], copies=copies,
            borrowed_capacity=1, receive_capacity=cap, local_receive_capacity=cap, published_slots=1,
            copies_by_rank=None if self.device_replica_planner else planner.copies_by_rank,
            owner_rows=None, route_metadata=metadata,
        )
        if self.pool is None:
            self._allocate_banks(hidden, spec.local_num_tokens, cap)
        parent.prepare_auto_workspace(spec.local_num_tokens, cap, hidden)
        routed, mapping = permuted if logical else route._permute_topk_input(permutation_input, placement.virtual_ids)
        self.statistics["invocations"] += 1
        self.statistics["placements"] += 1
        start = 3 + spec.rank_id * planner.width
        received = (virtual_wire[:, start:start + planner.width] if bands else
                    metadata.combine_size.reshape(spec.ep_size, planner.width))
        return route.PreparedTopKRoute(
            routed, mapping, counts, received, metadata,
            maximum_received_slots=cap,
            weight_binding=MXBindings(placement, self.pool.prefetch, self.pool, local_empty_dispatch(mask), bands),
            checkpoint_record=replay,
        )

    def _select(self, hidden, gathered, summary, raw, source_rows, mask, stream, *, snapshot=None, use_snapshot=False):
        spec = self.parent.spec
        tokens, peak = summary.plan_tokens, summary.maximum
        prices, limit, keep_home = self.planner._policy(  # pylint: disable=protected-access
            spec.hidden_size, spec.intermediate_size, spec.num_cube_cores, bool(mask & _TRAINING_MASK),
            spec.transport_engine, peak, sum(source_rows), spec.ep_size,
            architecture=spec.architecture, precision="mxfp8", rank_nodes=self.nodes,
        )
        if keep_home:
            return None
        totals = None
        if snapshot is not None:
            counts, totals = snapshot.counts, snapshot.expert_totals.tolist()
        elif raw is not None:
            counts = np.asarray(raw, dtype=np.int32)[:, 3:]
        else:
            counts = gathered.cpu().numpy()[:, 3:]
            if use_snapshot:
                self.statistics["mx_full_route_readbacks"] += 1
        key = (counts.tobytes(), prices, limit, tokens, hidden.shape[0], stream)
        cache = self._geometry_cache
        if key in cache:
            cache.move_to_end(key)
            self.statistics["mx_geometry_hits"] += 1
            return cache[key][0]
        plan = select_replica_plan(
            counts, self.config, quantum=64, limit=limit, nodes=self.nodes, totals=totals,
            prices=prices, source_quota=SourceQuota.RANK_ORDER, materialize=materialize_aligned_moves,
            cross_node_cost=self.planner.cross_node_cost,
        )
        geometry = None if plan is None else _render_geometry(plan, spec, hidden.shape[0], tokens, hidden.device)
        self._retain_geometry(key, geometry, entries=_GEOMETRY_CACHE_ENTRIES if use_snapshot else 1)
        self.statistics["mx_geometry_misses"] += 1
        return geometry

    def _retain_geometry(self, key, geometry, *, entries):
        size = len(key[0]) + (geometry.storage_bytes() if geometry is not None else 0)
        if size > _GEOMETRY_CACHE_BYTES:
            return
        cache = self._geometry_cache
        while len(cache) >= entries or self._geometry_cache_bytes + size > _GEOMETRY_CACHE_BYTES:
            _, (_, released) = cache.popitem(last=False)
            self._geometry_cache_bytes -= released
        cache[key] = geometry, size
        self._geometry_cache_bytes += size
        self.statistics["mx_geometry_cache_peak_bytes"] = max(self.statistics["mx_geometry_cache_peak_bytes"],
                                                               self._geometry_cache_bytes)

    def can_close(self):
        """Check whether saved graphs still reference the FP32 return bank."""
        return self.pool is None or self.pool.can_close()

    def close(self):
        """Release the bank and cached route metadata."""
        _release_mega_bank(self)
        self._geometry_cache.clear()
        self._geometry_cache_bytes = 0

    def _prepare_virtual(self, hidden, ids, gathered, geometry, tokens, inverse, mask=0):
        parent = self.parent
        spec = parent.spec
        if inverse is None:
            inverse, _ = _source_indices(hidden, ids, spec)
        virtual_ids = geometry.sorted_ids.index_select(0, inverse.flatten()).view_as(ids)
        peak, local = max(geometry.loads), geometry.loads[spec.rank_id]
        slots = geometry.copies.shape[1]
        placement = _LoweredPlacement(
            virtual_ids=virtual_ids, counts_by_source=geometry.counts, copies=geometry.copies,
            borrowed_capacity=slots, receive_capacity=peak, local_receive_capacity=local,
            published_slots=slots, copies_by_rank=geometry.owners, owner_rows=geometry.rows,
            route_metadata=geometry.metadata,
        )
        if self.pool is None:
            self._allocate_banks(hidden, tokens, peak)
        parent.prepare_auto_workspace(tokens, peak, hidden)
        permuted = route._permute_topk_input(hidden, virtual_ids)
        prepared = route._finalize_dynamic_route(
            permuted, geometry.counts[spec.rank_id], route._RouteSummary(max(1, local), tokens, peak), None,
            geometry.metadata, None, gathered, parent._route_spec(geometry.counts.shape[1]),
            parent.workspace, hidden.device, hidden.shape[0])
        return replace(prepared, weight_binding=MXBindings(placement, self.pool.prefetch, self.pool),
                       tensor_dump=bool(mask & route._TENSOR_DUMP_MASK))

    def _allocate_banks(self, hidden, tokens, received):
        """Reserve the first placed route's capacity together with its FP32 bank."""
        parent = self.parent
        manager = parent.heap_manager

        with manager.access():
            if self.pool is not None:
                return
            self.pool = _get_mega_bank(hidden, self, tokens=tokens, received=received,
                                       mx_guest_slots=self.config.replica_slots_per_rank,
                                       mx_device_edges=self.device_replica_planner)
            try:
                if not self.device_replica_planner:
                    self.pool.prefetch.prewarm_channels()
            except Exception:
                _release_mega_bank(self)
                raise
