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
"""Per-invocation routing and leases shared by all expert precision backends."""
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from functools import partial
from collections.abc import Iterator
from typing import TYPE_CHECKING
import torch
from hyper_multicore.diagnostics.api import is_tensor_dump_active
from .heap_manager import _HeapCapacityError
from .hot_replica.checkpoint import agree_replay, route_record
from .route import (
    _CHECKPOINT_MASK, _DIRECT_REPLAY_MASK, _EXPERT_WEIGHT_GRAD_MASK, _INVALID_WEIGHT_MASK, _TENSOR_DUMP_MASK,
    PreparedTopKRoute, _can_push_in_place, _materialize_route_permutation, _prepare_placed_route, prepare_topk_route,
)

if TYPE_CHECKING:
    from .hot_replica.planner.api import BasePlanner
    from .resources import _MegaMoeExecutionResources


def _route_participation_mask(
    hidden: torch.Tensor, probs: torch.Tensor, weights: tuple[torch.Tensor, torch.Tensor],
    weight_error: bool, tensor_dump: bool,
) -> int:
    """Encode autograd, input-error, and dump participation for the route collective."""
    if weight_error:
        mask = _INVALID_WEIGHT_MASK
    else:
        mask = (int(torch.is_grad_enabled()) | (int(hidden.requires_grad) << 1)
                | (int(weights[0].requires_grad) << 2) | (int(weights[1].requires_grad) << 3)
                | (int(probs.requires_grad) << 4))
    return mask | _TENSOR_DUMP_MASK if tensor_dump else mask


def prepare_expert_invocation(
    hidden: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor,
    counts: torch.Tensor | None, weights: tuple[torch.Tensor, torch.Tensor],
    resources: "_MegaMoeExecutionResources", *, weight_error: bool = False,
    planner: "BasePlanner | None" = None, select_placement=None, scheduled=False, executor=None,
) -> AbstractContextManager[PreparedTopKRoute]:
    """Converge input errors on the existing route collective before physical binding.

    Pull source publication and consumption share one lease. Automatic capacity
    changes happen before claiming that lease. No precision implementation may
    repeat route preparation or add a second validation collective.
    """
    placement = getattr(resources, "placement", None)
    tensor_dump = placement is not None and is_tensor_dump_active()
    mask = _route_participation_mask(hidden, probs, weights, weight_error, tensor_dump)
    pull = resources.spec.dispatch_mode == "pull"
    push_in_place = _can_push_in_place(hidden, resources.spec, resources.workspace)
    leased_workspace = None

    def prepare_workspace(tokens: int, received: int, *, placed: bool = False) -> None:
        """Prepare the capacity before claiming a source publication lease."""
        nonlocal leased_workspace
        try:
            resources.prepare_auto_workspace(tokens, received, hidden)
        except _HeapCapacityError:
            if placed:
                placement.statistics["heap_rejections"] += 1
            raise
        if push_in_place:
            resources.workspace.claim()
        if pull or push_in_place:
            leased_workspace = resources.workspace

    from .hot_replica import checkpoint
    from .hot_replica.bf16 import prefetch

    record, replay = None, False
    pending, finish_vote = None, None
    if placement is not None:
        record, replay = route_record(resources) if executor is None else route_record(resources, executor)
        if record is not None or replay:
            mask |= _CHECKPOINT_MASK
        mask = checkpoint.direct_joint_replay_mask(record, hidden, ids, probs, counts, mask)
    direct_replay = replay and bool(mask & _DIRECT_REPLAY_MASK)
    if scheduled and not direct_replay:
        if replay:
            finish_vote = prefetch.start_replay_vote(record, hidden, ids, probs, counts, resources, mask)
        else:
            pending = prefetch.start_wire(hidden, ids, probs, counts, resources, mask)
    elif replay and not direct_replay:
        finish_vote = partial(agree_replay, record, hidden, ids, probs, counts, resources.spec, mask)

    @contextmanager
    def consume() -> Iterator[PreparedTopKRoute]:
        nonlocal record, leased_workspace
        try:
            if direct_replay or (finish_vote is not None and finish_vote()):
                placement.statistics["route_replays"] += 1
                if direct_replay:
                    placement.statistics["direct_joint_replays"] = placement.statistics.get("direct_joint_replays", 0) + 1
                yield _restore_checkpoint_route(record, hidden, ids, resources, prepare_workspace, tensor_dump,
                                                claim_workspace=push_in_place)
                return
            if replay:
                placement.statistics["route_replay_misses"] += 1
                record = None

            options = {"autograd_mask": mask}
            selector = select_placement
            if selector is None and planner is not None:
                selector = partial(placement.select, planner=planner)
            if selector is not None:
                options["select_placement"] = selector
                options["placement_wire_cache"] = placement.wire_cache
            if resources.spec.auto_tokens:
                options["prepare_workspace"] = prepare_workspace
            elif pull:
                with torch.inference_mode(False):
                    resources.workspace.ensure(resources.spec, hidden.dtype, hidden.device)
                resources.workspace.claim()
                leased_workspace = resources.workspace
            with torch.inference_mode(False), torch.no_grad():
                if pending is None:
                    route = prepare_topk_route(hidden, ids, probs, resources.spec, counts,
                                               workspace=resources.workspace, **options)
                else:
                    stream = torch.npu.current_stream(hidden.device)
                    if not pull:
                        resources.workspace.wait_for_reuse(stream=stream)
                    snapshot = pending.snapshot(placement, resources.spec, stream)
                    route = _prepare_placed_route(
                        hidden, ids, resources.spec, resources.workspace, None, pending.payload[3:],
                        pending.gathered, None, stream, prepare_workspace, selector, mask,
                        snapshot=snapshot, inverse=pending.inverse,
                    )
            if tensor_dump:
                _reject_active_replica_dump(route)
            if not pull and not resources.spec.auto_tokens:
                with torch.inference_mode(False):
                    resources.ensure_capacity(route.maximum_received_slots)
            if push_in_place and leased_workspace is not None:
                route = replace(route, workspace_claimed=True)
            if getattr(resources.spec, "dynamic_tokens", False) and not mask & _EXPERT_WEIGHT_GRAD_MASK:
                route = replace(route, weight_gradients_required=False)
            yield _record_checkpoint_route(route, record, counts, ids, mask)
        finally:
            if leased_workspace is not None:
                leased_workspace.release()

    return consume()


def _reject_active_replica_dump(route: PreparedTopKRoute) -> None:
    """Reject only a final, EP-agreed replica binding, before any kernel launch."""
    if route.weight_binding is not None and route.tensor_dump:
        raise RuntimeError("Active HotReplica does not support Tensor Dump; disable expert placement "
                           "to capture ordinary MegaMoE")


def _restore_checkpoint_route(record, hidden, ids, resources, prepare_workspace, tensor_dump, *,
                              claim_workspace=False):
    """Reuse agreed descriptors, publishing a fresh permutation if recompute is required."""
    route = replace(record.route, checkpoint_record=record, tensor_dump=tensor_dump)
    _reject_active_replica_dump(route)
    if tensor_dump:
        record.allow_activation = False
    resources.workspace.wait_for_reuse()
    claimed = False
    if not record.allow_activation:
        with torch.inference_mode(False), torch.no_grad():
            if claim_workspace or resources.spec.dispatch_mode == "pull":
                prepare_workspace(route.metadata.plan_tokens, route.maximum_received_slots)
                claimed = True
            binding = route.weight_binding
            virtual_ids = binding.route.virtual_ids if binding is not None else ids
            rows, mapping = _materialize_route_permutation(hidden, virtual_ids, resources.spec, resources.workspace)
        route = replace(route, routed_tokens=rows, unpermute_mapping=mapping)
    return replace(route, workspace_claimed=claimed)


def _record_checkpoint_route(route, record, counts, ids, mask):
    """Keep the route descriptors and placement with the checkpoint invocation."""
    if record is None:
        return route
    record.supplied_counts = counts.detach().clone() if counts is not None else None
    saved_counts = record.supplied_counts if route.tokens_per_expert is counts else route.tokens_per_expert
    record.route = replace(route, routed_tokens=None, unpermute_mapping=None, tokens_per_expert=saved_counts)
    if not mask & _DIRECT_REPLAY_MASK:
        record.ids = ids.detach().clone()
    record.source_rows = ids.shape[0]
    record.stream = torch.npu.current_stream(ids.device)
    record.autograd_mask = mask
    return replace(route, checkpoint_record=record)
