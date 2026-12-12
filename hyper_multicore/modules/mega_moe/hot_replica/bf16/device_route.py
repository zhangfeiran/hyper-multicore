# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed storage bounds for the A3 device-selected BF16 Push route."""

from __future__ import annotations

from dataclasses import replace

import torch

from ... import route
from ...spec import _align_capacity
from ..placement import _LoweredPlacement, remap_expert_ids
from .native import load_bridge, shadow_push_quotas


def device_bounds(placement, setting: str | None) -> tuple[int, int] | None:
    """Keep unsupported types, hard limits and multi-node policies on the Host."""
    if not setting or setting == "0" or placement.bounded is None or not placement.pipeline_enabled:
        return None
    spec = placement.parent.spec
    if (spec.dispatch_mode != "push" or not spec.auto_tokens or spec.batch_experts or spec.apply_probs_before_fc2
            or spec.architecture != 2201 or spec.transport_engine != "mte" or spec.ep_size != 16 or spec.top_k != 8
            or spec.num_experts not in (96, 128) or spec.num_cube_cores not in (20, 24)
            or spec.hidden_size * spec.intermediate_size % 16 or spec.hidden_size * spec.intermediate_size >= 2**27
            or len(placement.rank_nodes) != 16 or len(set(placement.rank_nodes)) != 1
            or placement.indexed_push or placement.receive_capacity_percent is not None):
        return None
    parts = setting.split(",")
    if len(parts) != 2 or not all(value.isdecimal() for value in parts):
        raise ValueError("HMC_A3_DEVICE_PLANNER expects maximum source tokens and received rows separated by a comma")
    source, received = map(int, parts)
    if not (0 < source <= 16384 and 0 < received <= source * 8 * spec.ep_size
            and max(_align_capacity(received), _align_capacity(source) * 8) * spec.hidden_size < 2**31):
        raise ValueError(f"Invalid A3 device route bounds {setting}")
    return source, received


def _local_wire(hidden, ids, probs, counts, resources, mask):
    """Produce the ordinary count wire. Input errors must reach the same EP decision."""
    spec = resources.spec
    try:
        flat = route._validate_topk_inputs(hidden, ids, probs)
    except (TypeError, ValueError):
        mask |= route._INVALID_TOPK_MASK
        flat = ids.reshape(-1)
    if counts is not None:
        try:
            route._validate_supplied_counts(counts, spec.num_experts, hidden.device)
        except (TypeError, ValueError):
            mask |= route._INVALID_COUNTS_MASK
    if mask & route._INVALID_ROUTE_INPUT_MASK or hidden.shape[0] > 16384 or not hidden.shape[0]:
        counts = torch.zeros(spec.num_experts, dtype=torch.int32, device=hidden.device)
    if counts is None:
        payload, inverse, _ = load_bridge().ordered_route(ids, spec.num_experts, mask)
        return payload, inverse
    _, payload, _ = route._dynamic_route_payload(hidden, flat, spec, counts, mask, resources.workspace)
    return payload, None


def prepare_device_route(hidden, ids, probs, counts, resources, mask, prepare_workspace):
    """Admit one gathered plan, bind its immutable role and keep all rows on device."""
    spec, placement = resources.spec, resources.placement
    source, received = placement.device_bounds
    slots = placement.bounded.config.replica_slots_per_rank
    training = bool(mask & route._CHECKPOINT_MASK or (mask & 1 and mask & 0b11110))
    payload, inverse = _local_wire(hidden, ids, probs, counts, resources, mask)
    resources.workspace.wait_for_reuse()
    gathered, work = route._start_dynamic_gather(payload, spec)
    work.wait()
    rows = shadow_push_quotas(gathered, hidden=spec.hidden_size, intermediate=spec.intermediate_size,
                              cores=spec.num_cube_cores, training=training, budget=slots)
    table, sorted_ids, role = load_bridge().replica_route(
        gathered, rows, spec.rank_id, hidden.shape[0], source, received, slots,
        spec.partial_weight_grad_dtype != "float32",
    )
    virtual = replace(spec, num_experts=table.shape[1])
    logical = table[spec.rank_id]
    tokens = _align_capacity(source)
    metadata = route._compute_route_metadata(logical, table, None, virtual, received)
    metadata = metadata.with_active_experts(False, hidden.shape[0], tokens)
    virtual_ids = remap_expert_ids(hidden, ids, sorted_ids, inverse)
    guests = rows[:, 8 + spec.local_experts:8 + virtual.local_experts]
    lowered = _LoweredPlacement(virtual_ids, table, guests, slots, received, received, slots, (), (), metadata)
    binding = placement.bind(hidden, lowered, tokens=tokens, mandatory=True, training=training, device_role=role)
    prepare_workspace(tokens, received, placed=True)
    permuted, mapping = route._materialize_route_permutation(hidden, virtual_ids, virtual, resources.workspace)
    stats = placement.statistics
    stats["invocations"] += 1
    stats["device_routes"] = stats.get("device_routes", 0) + 1
    return route.PreparedTopKRoute(
        routed_tokens=permuted, unpermute_mapping=mapping, tokens_per_expert=logical,
        received_counts=metadata.combine_size.view(spec.ep_size, virtual.local_experts),
        metadata=metadata, maximum_received_slots=received, weight_binding=binding,
    )
