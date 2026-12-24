# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Overlap HotReplica's EP metadata exchange with independent caller work."""

from dataclasses import dataclass
from typing import Any

import torch

from ...route import (
    _INVALID_COUNTS_MASK, _can_fuse_count, _count_and_inverse, _dynamic_route_payload,
    _start_dynamic_gather, _validate_supplied_counts, _validate_topk_inputs,
)
from ..checkpoint import local_replay_vote, resolve_replay_vote


@dataclass
class PendingWire:
    """Keep asynchronous gather and pinned D2H storage alive until consumption."""

    payload: torch.Tensor
    gathered: torch.Tensor
    work: Any
    host: torch.Tensor
    ready: Any
    inverse: torch.Tensor | None = None

    def snapshot(self, placement, spec, stream):
        """Publish the completed wire and preserve device operands on the consumer."""
        self.ready.synchronize()
        self.payload.record_stream(stream)
        self.gathered.record_stream(stream)
        if self.inverse is not None:
            self.inverse.record_stream(stream)
        return placement.wire_cache.read_staged(self.host, self.ready, spec, stream)


def _control_stream(resources, device):
    placement = resources.placement
    if placement is None or placement.wire_cache is None or not resources.spec.auto_tokens:
        raise ValueError("Scheduled routing requires bounded placement with automatic capacity")
    producer = torch.npu.current_stream(device)
    control = placement.route_control_stream
    if control is None:
        control = placement.route_control_stream = torch.npu.Stream(device=device)
    control.wait_stream(producer)
    return control


def _gather_to_host(payload, spec, control, inverse=None, *, wire_cache=None):
    gathered, work = _start_dynamic_gather(payload, spec)
    if work is not None:
        work.wait()
    if wire_cache is None:
        host = torch.empty(gathered.shape, dtype=gathered.dtype, device="cpu", pin_memory=True)
        ready = torch.npu.Event()
    else:
        host, ready = wire_cache.acquire_readback(gathered)
    host.copy_(gathered, non_blocking=True)
    ready.record(control)
    return PendingWire(payload, gathered, work, host, ready, inverse)


def start_replay_vote(record, hidden, ids, probs, counts, resources, mask):
    """Submit the usual replay vote without waiting on the host yet."""
    flag = local_replay_vote(record, hidden, ids, probs, counts, resources.spec, mask)
    control = _control_stream(resources, hidden.device)
    with torch.npu.stream(control):
        flag.record_stream(control)
        pending = _gather_to_host(flag, resources.spec, control)

    def finish():
        pending.ready.synchronize()
        return resolve_replay_vote(record, pending.host.flatten().tolist())

    return finish


def start_wire(hidden, ids, probs, counts, resources, mask):
    """Submit the existing count exchange and stage the result for host selection."""
    spec = resources.spec
    control = _control_stream(resources, hidden.device)
    with torch.npu.stream(control), torch.inference_mode(False), torch.no_grad():
        flat = _validate_topk_inputs(hidden, ids, probs)
        if counts is not None:
            try:
                _validate_supplied_counts(counts, spec.num_experts, flat.device)
            except (TypeError, ValueError):
                if spec.ep_size == 1:
                    raise
                mask |= _INVALID_COUNTS_MASK
        ids.record_stream(control)
        if counts is not None and not mask & _INVALID_COUNTS_MASK:
            counts.record_stream(control)
        inverse = None
        within_limit = hidden.shape[0] * max(spec.hidden_size, spec.top_k) <= 2**31 - 1
        if within_limit and _can_fuse_count(hidden, spec, counts):
            inverse, counts = _count_and_inverse(hidden, ids, spec)
        _, payload, _ = _dynamic_route_payload(hidden, flat, spec, counts, mask)
        return _gather_to_host(payload, spec, control, inverse, wire_cache=resources.placement.wire_cache)
