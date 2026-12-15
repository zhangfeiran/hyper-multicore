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
"""Bind aligned Ascend950 routes to the shared MegaMoe MXFP8 executor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hyper_multicore._loader import load_torch_npu
from ..route import PreparedTopKRoute, _permute_topk_input
from ..backends.mxfp8 import replica_launch
from ..spec import MegaMoeSpec
from .bf16.resources import _get_mega_bank, _release_mega_bank
from .device_route import prepare_device_route, use_home_prefix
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
    replica_launch.require_mxfp8_source_packet()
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
    rows, inverse = _permute_topk_input(packet.view(torch.bfloat16), ids)
    return rows.view(torch.int8), inverse


def _permute_bounded_input(hidden, ids, spec, mask):
    """Keep B0's route and wire intact while moving packed rows as 16-bit words."""
    source = _bounded_permutation_input(hidden, mask)
    if (mask & _SOURCE_FP8_PACKET_MASK and spec.top_k == 8 and hidden.dtype == torch.bfloat16
            and hidden.is_contiguous() and 0 < hidden.shape[1] <= 5120 and not hidden.shape[1] % 64
            and ids.numel() * hidden.shape[1] < 1 << 32):
        return _permute_packet_words(source, ids)
    return _permute_topk_input(source, ids)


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
    def initial_bank_bytes(parent: Any, tensor: torch.Tensor, requested: int) -> int:
        """Size the mandatory first bank without allocating or binding it."""
        spec = parent.spec
        manager = parent.heap_manager
        pool = MXGradientPool(
            tensor, spec.ep_group, spec.local_experts, spec.intermediate_size,
            spec.num_cube_cores, spec.expert_weight_layout, root=manager, access=manager.access,
            guest_slots=replica_slot_budget(spec.local_experts, requested),
        )
        return pool.allocation_bytes

    def __init__(
        self, parent: Any, *, replica_slots_per_rank: int, dedicated_bank: bool, receive_capacity_percent: int,
        rank_nodes: tuple[int, ...], mte_edges: tuple[tuple[bool, ...], ...],
    ) -> None:
        """Bind MXFP8 storage and topology to one execution resource."""
        self.parent = parent
        self.pool = None
        self.dedicated_bank = dedicated_bank
        self.replica_slots_per_rank = replica_slots_per_rank
        self.receive_capacity_percent = receive_capacity_percent
        self.rank_nodes = rank_nodes
        self.mte_edges = mte_edges
        self.device_route = None
        self.statistics = {"invocations": 0, "placements": 0}

    def prepare_route(
        self, hidden: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor,
        supplied_counts: torch.Tensor | None, mask: int,
    ) -> PreparedTopKRoute:
        """Gather logical counts once and materialize only the route selected for this invocation."""
        spec = self.parent.spec
        mask = _source_packet_mask(spec, mask)
        return prepare_device_route(
            self, hidden, ids, probs, supplied_counts, mask, bands=use_home_prefix(spec),
            packet_permute=_permute_bounded_input if mask & _SOURCE_FP8_PACKET_MASK else None,
        )

    def bind_device(self, hidden: torch.Tensor, placement: _LoweredPlacement, bands: bool) -> MXBindings:
        """Lease the MXFP8 projections and FP32 return buffers for the device plan."""
        if self.pool is None:
            self._allocate_banks(hidden, self.parent.spec.local_num_tokens, placement.receive_capacity)
        self.statistics["placements"] += 1
        return MXBindings(placement, self.pool.prefetch, self.pool, bands)

    def can_close(self) -> bool:
        """Check whether saved graphs still reference the FP32 return bank."""
        return self.pool is None or self.pool.can_close()

    def close(self) -> None:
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
