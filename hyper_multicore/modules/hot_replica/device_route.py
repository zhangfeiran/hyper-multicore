# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded A3 Push placement from one device count gather to the physical route."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from ..mega_moe import route
from ..mega_moe.spec import _align_capacity
from ._planner.receive import bf16_cost
from .checkpoint import is_checkpointing
from .native import load_native_extension
from .placement import _LoweredPlacement, remap_expert_ids
from .prefetch import _control_stream


@dataclass
class DeviceRoute:
    """Per-invocation allocation owned through any delayed expert or backward call."""

    rows: torch.Tensor
    table: torch.Tensor
    sorted_ids: torch.Tensor
    ready: torch.npu.Event

    def consume(self, hidden, ids, resources, prepare_workspace):
        spec = resources.spec
        placement = resources.placement
        source, received = placement.device_route_bounds
        source = _align_capacity(source)
        stream = torch.npu.current_stream(hidden.device)
        stream.wait_event(self.ready)
        for tensor in (self.rows, self.table, self.sorted_ids):
            tensor.record_stream(stream)
        resources.workspace.wait_for_reuse(stream=stream)
        virtual_spec = replace(spec, num_experts=self.table.shape[1])
        virtual_ids = remap_expert_ids(hidden, ids, self.sorted_ids, None)
        counts = self.table[spec.rank_id]
        metadata = route._compute_route_metadata(counts, self.table, None, virtual_spec, received)
        metadata = metadata.with_active_experts(False, hidden.shape[0], source)
        slots = virtual_spec.local_experts - spec.local_experts
        guests = self.rows[:, 16:16 + slots]
        lowered = _LoweredPlacement(virtual_ids, self.table, guests, slots, received, received,
                                    slots, (), (), metadata, device_plan=self.rows)
        binding = placement.bind(hidden, lowered, tokens=source, mandatory=True)
        prepare_workspace(source, received, placed=True)
        permuted = route._materialize_route_permutation(hidden, virtual_ids, virtual_spec, resources.workspace)
        placement.statistics["invocations"] += 1
        placement.statistics["device_routes"] = placement.statistics.get("device_routes", 0) + 1
        return route.PreparedTopKRoute(
            routed_tokens=permuted[0], unpermute_mapping=permuted[1], tokens_per_expert=counts,
            received_counts=metadata.combine_size.view(spec.ep_size, virtual_spec.local_experts),
            maximum_received_slots=received, metadata=metadata, weight_binding=binding,
        )


def start_device_route(hidden, ids, probs, counts, resources, mask, *, scheduled):
    """Use a fixed-size histogram when the caller omits trusted final Top-K counts."""
    spec = resources.spec
    source, received = resources.placement.device_route_bounds
    stream = _control_stream(resources, hidden.device) if scheduled else torch.npu.current_stream(hidden.device)
    training = is_checkpointing() or (mask & 13) == 13
    # Include the cost mode in the same EP agreement as autograd flags.
    mask = route._route_input_mask(counts, spec, hidden.device, mask) | (int(training) << 10)
    mask |= int(spec.partial_weight_grad_dtype != "float32") << 11
    mask |= int(spec.num_cube_cores == 24) << 12
    prices = bf16_cost(spec.hidden_size, spec.intermediate_size, spec.num_cube_cores, training)
    with torch.npu.stream(stream), torch.inference_mode(False), torch.no_grad():
        flat = route._validate_topk_inputs(hidden, ids, probs)
        ids.record_stream(stream)
        if counts is not None and not mask & route._INVALID_COUNTS_MASK:
            counts.record_stream(stream)
        if counts is None and not flat.numel():
            counts = torch.zeros(spec.num_experts, device=hidden.device, dtype=torch.int32)
        _, payload, _ = route._dynamic_route_payload(hidden, flat, spec, counts, mask,
                                                    resources.workspace, stream=stream)
        gathered, work = route._start_dynamic_gather(payload, spec)
        if work is not None:
            work.wait()
        bridge = load_native_extension("_hot_replica_shared_bridge")
        render = bridge.bounded_route
        if spec.partial_weight_grad_dtype != "float32":
            render = getattr(bridge, "bounded_native_route", render)
        rows, table, sorted_ids = render(
            gathered, spec.rank_id, hidden.shape[0], source, received, spec.num_cube_cores,
            int(59 * prices.setup), training,
        )
        ready = torch.npu.Event()
        ready.record(stream)
    return DeviceRoute(rows, table, sorted_ids, ready)
