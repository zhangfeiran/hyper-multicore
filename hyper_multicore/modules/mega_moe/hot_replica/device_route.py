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
"""Plan device placement and retain the logical source order for BF16 and MXFP8."""

from __future__ import annotations

from typing import Any, Callable

import torch

from hyper_multicore._device import device_ub_bytes
from hyper_multicore.torch import ops as multicore_ops
from ..route import (
    PreparedTopKRoute, _INVALID_COUNTS_MASK, _INVALID_ROUTE_INPUT_MASK, _can_fuse_count, _dynamic_route_payload,
    _permute_and_count, _permute_topk_input, _start_dynamic_gather, _unpack_route_offsets, _upload_route_tensor,
    _validate_supplied_counts, _validate_topk_inputs,
)
from ..spec import MegaMoeSpec
from .placement import _LoweredPlacement

# The count header carries only the physical layout choice. All ranks run
# the same K64 planner, including the capacity repair pass.
HOME_PREFIX = 1 << 12


def use_home_prefix(spec: MegaMoeSpec) -> bool:
    """Source-local exchange requires full Dispatch messages and a paired FIFO."""
    return (spec.transport_engine == "udma" and spec.dispatch_split >= spec.local_num_tokens
            and not spec.ready_depth and spec.local_experts > 1
            and spec.schedule_policy in ("auto", "two_expert_pipeline"))


class DeviceReplicaRoute:
    """Try ordinary single-guest placement before planning K64 capacity repair."""

    def __init__(
        self, spec: MegaMoeSpec, rank_nodes: tuple[int, ...], device: torch.device, *,
        mte_edges: tuple[tuple[bool, ...], ...] = (), receive_percent: int, slots: int,
    ) -> None:
        """Keep topology tensors and capacity bounds for one execution resource."""
        self.slots = slots
        self.width = spec.local_experts + slots
        self.cap = spec.max_receive_rows
        self.receive_percent = receive_percent
        ub = device_ub_bytes(torch.device(device).index)
        if ub is None:
            raise RuntimeError("Bounded replica planning requires the NPU UB size")
        nodes = _upload_route_tensor(torch.tensor(rank_nodes, dtype=torch.int32), device)
        allowed = mte_edges or ((1,) * spec.ep_size,) * spec.ep_size
        edges = _upload_route_tensor(torch.tensor(allowed, dtype=torch.int32), device)
        self.native_inputs = nodes, edges, ub, spec.max_local_num_tokens, spec.top_k

    def prepare(
        self, gathered: torch.Tensor, rank: int, hidden_size: int, prefix: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Preserve logical source order through both phases of the exchange."""
        nodes, edges, ub, source_cap, top_k = self.native_inputs
        return multicore_ops.capacity_replica_route(
            gathered, nodes, edges, rank, ub, self.cap, source_cap, top_k, hidden_size,
            self.receive_percent, self.slots, prefix,
        )


def _count_participation(spec, supplied_counts, device, mask):
    """Keep a malformed count vector in the collective so all EP ranks reject together."""
    if supplied_counts is not None:
        try:
            _validate_supplied_counts(supplied_counts, spec.num_experts, device)
        except (TypeError, ValueError):
            if spec.ep_size == 1:
                raise
            mask |= _INVALID_COUNTS_MASK
    return mask


def prepare_device_route(
    backend: Any, hidden: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor, supplied_counts: torch.Tensor | None,
    mask: int, *, bands: bool = False, packet_permute: Callable | None = None,
) -> PreparedTopKRoute:
    """Gather only logical counts. Executing the device plan never requires a Host decision."""
    parent = backend.parent
    spec, workspace = parent.spec, parent.workspace
    flat_ids = _validate_topk_inputs(hidden, ids, probs)
    mask = _count_participation(spec, supplied_counts, flat_ids.device, mask)
    stream = torch.npu.current_stream(hidden.device)
    if bands:
        mask |= HOME_PREFIX
    if backend.device_route is None:
        backend.device_route = DeviceReplicaRoute(
            spec, backend.rank_nodes, hidden.device, mte_edges=backend.mte_edges,
            receive_percent=backend.receive_capacity_percent, slots=backend.replica_slots_per_rank,
        )
    planner = backend.device_route
    tokens = hidden.shape[0]
    valid = tokens <= spec.max_local_num_tokens and not mask & _INVALID_ROUTE_INPUT_MASK
    permuted = None
    if valid and packet_permute is None and _can_fuse_count(hidden, spec, supplied_counts):
        permuted, supplied_counts = _permute_and_count(hidden, ids, spec)
    counts, payload, invalid = _dynamic_route_payload(
        hidden, flat_ids, spec, supplied_counts, mask, workspace, stream=stream,
    )
    workspace.wait_for_reuse(stream=stream)
    gathered, work = _start_dynamic_gather(payload, spec)
    try:
        # A logical source needs only local IDs, so its permutation can overlap the gather.
        if not invalid and permuted is None:
            permuted = (packet_permute(hidden, ids, spec, mask) if packet_permute else
                        _permute_topk_input(hidden, ids))
    finally:
        if work is not None:
            work.wait()
    active_spec = parent._route_spec(spec.ep_size * planner.width)  # pylint: disable=protected-access
    virtual_wire, copies, offsets, sizes = planner.prepare(gathered, spec.rank_id, spec.hidden_size, bands)
    metadata = _unpack_route_offsets(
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
    binding = backend.bind_device(hidden, placement, bands)
    parent.prepare_auto_workspace(spec.local_num_tokens, cap, hidden)
    routed, mapping = permuted
    backend.statistics["invocations"] += 1
    start = 3 + spec.rank_id * planner.width
    received = (virtual_wire[:, start:start + planner.width] if bands else
                metadata.combine_size.reshape(spec.ep_size, planner.width))
    return PreparedTopKRoute(
        routed, mapping, counts, received, metadata,
        maximum_received_slots=cap,
        weight_binding=binding,
    )
