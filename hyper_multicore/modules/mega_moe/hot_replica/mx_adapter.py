# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bind aligned Ascend950 routes to the shared MegaMoe MXFP8 executor."""

from dataclasses import dataclass

import torch

from hyper_multicore._loader import load_torch_npu
from .. import route
from ..backends.mxfp8.launch import _require_mxfp8_capability
from ..spec import MegaMoeSpec
from .bf16.resources import _get_mega_bank, _release_mega_bank
from .mx_fixed_route import HOME_PREFIX, MXDeviceReplicaRoute, use_home_prefix
from .mx_gradient import MXGradientPool
from .mx_prefetch import MXDeviceWeightPrefetch
from .placement import _LoweredPlacement
from .planner.hot_replica import replica_slot_budget


_SOURCE_FP8_PACKET_MASK = 1 << 8


def _source_packet_mask(spec: MegaMoeSpec, mask: int) -> int:
    """Agree on the physical dispatch format through the bounded count wire."""
    if not mask & 1:
        width = _source_packet_width(spec.hidden_size)
        if width <= 128 * 1024 and width * spec.max_local_num_tokens <= 2**31 - 1:
            return mask | _SOURCE_FP8_PACKET_MASK
    return mask


def _source_packet_width(hidden_size: int) -> int:
    """Return the byte stride of an FP8 row, its E8M0 scales and padding."""
    return (hidden_size + hidden_size // 32 + 31) // 32 * 32


def _bounded_permutation_input(hidden: torch.Tensor, mask: int) -> torch.Tensor:
    """Quantize each original token once and append its aligned E8M0 bytes."""
    if not mask & _SOURCE_FP8_PACKET_MASK:
        return hidden
    _require_mxfp8_capability("source_packet")
    tokens, width = hidden.shape
    scales_width = width // 32
    packet_width = _source_packet_width(width)
    padding = packet_width - width - scales_width
    if tokens == 0:
        return hidden.new_empty((0, packet_width), dtype=torch.int8)
    data, scales = load_torch_npu().npu_dynamic_mx_quant(
        hidden.contiguous(), axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, scale_alg=1,
    )
    parts = (data.view(torch.int8), scales.view(torch.int8).reshape(tokens, scales_width))
    if padding:
        parts += (hidden.new_zeros((tokens, padding), dtype=torch.int8),)
    return torch.cat(parts, dim=1)


def _permute_packet_words(packet, ids):
    """Use the native 16-bit copy path for the whole aligned data-and-scale packet."""
    rows, inverse = route._permute_topk_input(packet.view(torch.bfloat16), ids)
    return rows.view(torch.int8), inverse


def _permute_bounded_input(hidden, ids, spec, mask):
    """Keep B0's route and wire intact while moving packed rows as 16-bit words."""
    source = _bounded_permutation_input(hidden, mask)
    if (mask & _SOURCE_FP8_PACKET_MASK and spec.top_k == 8 and hidden.dtype == torch.bfloat16
            and hidden.is_contiguous() and 0 < hidden.shape[1] <= 5120 and not hidden.shape[1] % 64
            and ids.numel() * hidden.shape[1] < 1 << 32):
        return _permute_packet_words(source, ids)
    return route._permute_topk_input(source, ids)


@dataclass(frozen=True)
class MXBindings:
    """Bind the invocation's exact quotas to serial weight and FP32 return storage."""

    placement: _LoweredPlacement
    prefetch: MXDeviceWeightPrefetch
    gradients: MXGradientPool
    banded: bool = False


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
            guest_slots=replica_slot_budget(spec.local_experts, requested),
        )
        return pool.allocation_bytes

    def __init__(self, parent, *, replica_slots_per_rank, dedicated_bank, receive_capacity_percent,
                 rank_nodes, mte_edges):
        self.parent = parent
        self.pool = None
        self.dedicated_bank = dedicated_bank
        self.replica_slots_per_rank = replica_slots_per_rank
        self.receive_capacity_percent = receive_capacity_percent
        self.nodes = rank_nodes
        self.mte_edges = mte_edges
        self._bounded_route = None
        self.statistics = dict(invocations=0, placements=0)

    def prepare_route(self, hidden, ids, probs, supplied_counts, mask):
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
        mask = _source_packet_mask(spec, mask)
        bands = use_home_prefix(spec)
        if bands:
            mask |= HOME_PREFIX
        if self._bounded_route is None:
            self._bounded_route = MXDeviceReplicaRoute(
                spec, self.nodes, hidden.device, mte_edges=self.mte_edges,
                receive_percent=self.receive_capacity_percent, slots=self.replica_slots_per_rank,
            )
        planner = self._bounded_route
        tokens = hidden.shape[0]
        valid = tokens <= spec.max_local_num_tokens and not mask & route._INVALID_ROUTE_INPUT_MASK
        permuted = None
        if valid and not mask & _SOURCE_FP8_PACKET_MASK and route._can_fuse_count(hidden, spec, supplied_counts):
            permuted, supplied_counts = route._permute_and_count(hidden, ids, spec)
        counts, payload, invalid = route._dynamic_route_payload(
            hidden, flat_ids, spec, supplied_counts, mask, workspace, stream=stream,
        )
        workspace.wait_for_reuse(stream=stream)
        gathered, work = route._start_dynamic_gather(payload, spec)
        try:
            # A logical source needs only local IDs, so its permutation can overlap the gather.
            if not invalid and permuted is None:
                permuted = _permute_bounded_input(hidden, ids, spec, mask)
        finally:
            if work is not None:
                work.wait()
        active_spec = parent._route_spec(spec.ep_size * planner.width)
        virtual_wire, copies, offsets, sizes = planner.prepare(gathered, spec.rank_id, spec.hidden_size, bands)
        metadata = route._unpack_route_offsets(
            offsets, sizes, active_spec, active_spec.receive_capacity, guest_bands=bands, home_prefix=bands)
        metadata = metadata.with_active_experts(False, tokens, active_spec.local_num_tokens)
        if invalid:
            stream.synchronize()
            raise RuntimeError("Input exceeds device_route_token_bound or has invalid MegaMoe route participation")
        cap = spec.max_receive_rows
        placement = _LoweredPlacement(
            virtual_ids=None, copies_by_rank=None,
            counts_by_source=virtual_wire[:, 3:], copies=copies,
            borrowed_capacity=copies.shape[1], receive_capacity=cap, local_receive_capacity=cap,
            published_slots=copies.shape[1],
            owner_rows=None, route_metadata=metadata,
        )
        if self.pool is None:
            self._allocate_banks(hidden, spec.local_num_tokens, cap)
        parent.prepare_auto_workspace(spec.local_num_tokens, cap, hidden)
        routed, mapping = permuted
        self.statistics["invocations"] += 1
        self.statistics["placements"] += 1
        start = 3 + spec.rank_id * planner.width
        received = (virtual_wire[:, start:start + planner.width] if bands else
                    metadata.combine_size.reshape(spec.ep_size, planner.width))
        return route.PreparedTopKRoute(
            routed, mapping, counts, received, metadata,
            maximum_received_slots=cap,
            weight_binding=MXBindings(placement, self.pool.prefetch, self.pool, bands),
        )

    def can_close(self):
        """Check whether saved graphs still reference the FP32 return bank."""
        return self.pool is None or self.pool.can_close()

    def close(self):
        """Release the bank and cached route metadata."""
        _release_mega_bank(self)

    def _allocate_banks(self, hidden, tokens, received):
        """Reserve the first placed route's capacity together with its FP32 bank."""
        parent = self.parent
        manager = parent.heap_manager

        with manager.access():
            if self.pool is not None:
                return
            self.pool = _get_mega_bank(hidden, self, tokens=tokens, received=received,
                                       mx_guest_slots=self.replica_slots_per_rank)
