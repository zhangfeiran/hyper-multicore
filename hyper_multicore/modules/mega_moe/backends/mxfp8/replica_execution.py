# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Orchestrate native MX expert graphs without retaining gathered weight views."""

from dataclasses import dataclass, replace
from functools import partial
import os
from typing import Any

import torch
import torch_npu

from hyper_multicore.torch import ops as multicore_ops

from .replica_autograd import MXFP8ForwardState
from .diagnostics import current_mx_profile_scope, mx_profile_capture_enabled, profile_mx_launch
from .launch import launch_mxfp8_experts
from .replica_launch import (prepare_mxfp8_launch, require_mxfp8_packet_empty_credits,
                     require_mxfp8_packet_row_offsets, require_mxfp8_row_quant_input)
from .weights import MXFP8PhysicalWeight
from ...probability_abi import ProbabilityPlane
from ...route import PreparedTopKRoute


def _top8_mode(spec, rows: torch.Tensor, mapping: torch.Tensor) -> str:
    """Select using invocation metadata alone, without inspecting a device value."""
    mode = os.getenv('HYPER_MULTICORE_A5_MX_TOKEN_IO', 'off')
    if mode not in ('off', 'reduce', 'expand', 'both'):
        raise ValueError('HYPER_MULTICORE_A5_MX_TOKEN_IO must be off, reduce, expand or both')
    if (mode == 'off' or spec.architecture != 3510 or spec.top_k != 8
            or not 0 < spec.hidden_size <= 5120 or spec.hidden_size % 64
            or rows.dtype != torch.bfloat16 or not rows.is_contiguous()
            or mapping.dtype != torch.int32 or mapping.ndim != 1 or not mapping.is_contiguous()
            or mapping.numel() * spec.hidden_size >= 1 << 32):
        return 'off'
    return mode


def _reduce_topk(spec, rows: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
    if _top8_mode(spec, rows, mapping) in ('reduce', 'both'):
        return multicore_ops.mx_top8_rows(rows, mapping, expand=False)
    return multicore_ops.moe_token_permute_grad(rows, mapping, rows.shape[0] // spec.top_k, spec.top_k)


@dataclass(frozen=True)
class _ExecutionMetadata:
    plan: Any
    hidden_shape: tuple[int, ...]
    source_rows: int
    probs_dtype: torch.dtype
    all_experts_active: bool = False


def _quantized_buffers(rows: int, columns: int, experts: int, device: Any,
                       *, row_only: bool = False) -> tuple[torch.Tensor, ...]:
    """Allocate the row and column axes and their packed scales."""
    row = torch.empty((rows, columns), dtype=torch.float8_e4m3fn, device=device)
    row_scale = torch.empty((rows, columns // 64, 2), dtype=torch.uint8, device=device)
    if row_only:
        empty = torch.empty(0, dtype=torch.uint8, device=device)
        return row, row_scale, empty, empty
    column = torch.empty_like(row)
    column_scale = torch.empty(((rows + 63) // 64 + experts, columns, 2), dtype=torch.uint8, device=device)
    return row, row_scale, column, column_scale


class MXFP8Execution:
    """Own one autograd invocation's orchestration while borrowing serial resources."""

    def __init__(self, resources: Any, *, nograd_no_clone: bool = True,
                 placement=None, weight_prefetch=None, gradient_pool=None) -> None:
        self.resources = resources
        self.nograd_no_clone = nograd_no_clone
        self._profile_scope = None
        self.placement = placement
        self.weight_prefetch = weight_prefetch
        self.gradient_pool = gradient_pool

    def _launch(self, buffers, runtime, events, plan, direction="forward"):
        """Submit the graph with exact buffer bounds and optional profiling."""
        if events.numel() < runtime.event_capacity * 4:
            raise ValueError("MX event storage is smaller than the graph")
        launch_graph = partial(launch_mxfp8_experts, direction=direction)
        if mx_profile_capture_enabled():
            scope = current_mx_profile_scope() or self._profile_scope
            if direction == 'forward':
                self._profile_scope = scope
            elif scope is not None:
                scope = {**scope, 'phase': 'backward'}
            profile_mx_launch(buffers, runtime, events, direction,
                              prepare_mxfp8_launch, launch_graph, scope=scope)
            return
        launch = prepare_mxfp8_launch(buffers, runtime.runtime, events, plan.spec)
        # Disabled diagnostics never read this binding, matching the BF16 adapter.
        launch_graph(buffers, runtime.runtime, events, events, launch)

    def forward(self, hidden: torch.Tensor, route: PreparedTopKRoute, probs: torch.Tensor,
                weight1: MXFP8PhysicalWeight, weight2: MXFP8PhysicalWeight,
                retain_backward: bool) -> MXFP8ForwardState:
        """Prepare MX operands and restore the forward output to token order."""
        resources, workspace = self.resources, self.resources.workspace
        device = hidden.device
        metadata = route.metadata
        pull = resources.spec.dispatch_mode == "pull"
        # Symmetric transport keeps its reservation. Rank-local activations
        # and their retained backward storage only need this route's live rows.
        capacity = metadata.expert_capacity
        plan_capacity = capacity if pull else workspace.expert_capacity
        route_experts = None if self.placement is None else self.placement.counts_by_source.shape[1]
        replay = route.checkpoint_record if self.placement is not None else None
        save_state = retain_backward or (replay is not None and replay.keep_state)
        packed_input = route.routed_tokens.dtype == torch.int8
        if packed_input and (save_state or pull):
            raise RuntimeError("Packed MXFP8 input requires an unsaved Push forward")
        row_only_input = not save_state and os.environ.get("HYPER_MULTICORE_A5_MX_FORWARD_ROW_QUANT_X") == "1"
        if row_only_input or packed_input:
            require_mxfp8_row_quant_input()
        packet_row_offsets = (
            packed_input and os.environ.get("HYPER_MULTICORE_A5_MX_PACKET_ROW_OFFSETS") == "1"
        )
        if packet_row_offsets:
            require_mxfp8_packet_row_offsets()
        packet_fold_empty = (
            packed_input and os.environ.get("HYPER_MULTICORE_A5_MX_PACKET_FOLD_EMPTY") == "1"
        )
        if packet_fold_empty:
            require_mxfp8_packet_empty_credits()
        binding = route.weight_binding
        plan = resources.plan_for_capacity(plan_capacity, device, tokens=metadata.plan_tokens,
                                           route_experts=route_experts, row_only_input=row_only_input or packed_input,
                                           packed_input=packed_input, packet_row_offsets=packet_row_offsets,
                                           packet_fold_empty=packet_fold_empty,
                                           local_empty=bool(binding and binding.local_empty_dispatch),
                                           guest_bands=bool(binding and binding.banded),
                                           home_prefix=metadata._dispatch_wire is not None)
        spec = plan.spec
        transport = metadata.for_kernel(spec.hidden_size)
        dispatch = transport
        if packed_input:
            packet_width = route.routed_tokens.shape[1]
            dispatch = metadata if packet_row_offsets else metadata.for_kernel(packet_width)
        if pull:
            dispatch_buffer = torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device)
            source_buffer = workspace.source_buffer
        else:
            source_buffer = route.routed_tokens
        forward = plan.forward
        weight_placement = self.placement
        up = None
        if replay is not None and replay.agreed is not None and replay.record is not None:
            if not retain_backward or packed_input or pull or not spec.apply_probs_before_fc2:
                raise RuntimeError('MX checkpoint output must restore a training Push forward')
            # A miss on any source keeps every Down and Combine, including its credits.
            if replay.keep_up:
                up, weight_placement = replay.projection(self.placement)
            if replay.rebuild_activation:
                prefix = forward.checkpoint_input
            elif replay.keep_state:
                prefix = forward.checkpoint_state
            else:
                prefix = forward.checkpoint_activation if replay.keep_up else forward.checkpoint_prefix
            chosen = torch.where(replay.agreed, prefix, forward.runtime)
            forward = replace(forward, runtime=chosen)
        columns = replay.take_columns() if replay is not None else None
        full_state = columns is not None and not replay.rebuild_activation
        x_row, x_scale, x_col, x_col_scale = _quantized_buffers(
            capacity, spec.hidden_size, spec.local_experts, device,
            row_only=row_only_input or packed_input or columns is not None)
        a_row, a_scale, a_col, a_col_scale = _quantized_buffers(
            capacity, spec.intermediate_size, spec.local_experts, device, row_only=full_state)
        if columns is not None:
            x_col, x_col_scale = columns[:2]
        if full_state:
            a_col, a_col_scale, origin = columns[2:]
        if up is None:
            up = torch.empty((capacity, 2 * spec.intermediate_size), dtype=torch.bfloat16, device=device)
        down = torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device)
        if not pull:
            workspace.claim()
        try:
            if not pull:
                dispatch_buffer = workspace.expert_buffer
                if packed_input:
                    dispatch_buffer = dispatch_buffer.view(torch.uint8).view(-1)[:capacity * packet_width]
            routed_buffer = workspace.routed_buffer
            buffers = [
                dispatch_buffer, dispatch.dispatch_target_off, source_buffer,
                dispatch.dispatch_src_off, dispatch.dispatch_payload(),
                weight1.col_data, metadata.group_list, up, a_row, weight2.col_data, metadata.group_list, down,
                routed_buffer, transport.combine_target_off,
                transport.combine_src_off, transport.combine_size,
                x_row, x_scale, x_col, x_col_scale, a_scale, a_col, a_col_scale,
                weight1.col_scale, weight2.col_scale, forward.gmm, forward.quant,
            ]
            probabilities = probs.float().contiguous()
            auxiliary = ()
            if spec.apply_probs_before_fc2:
                planes = workspace.probabilities(spec)
                if probabilities.numel():
                    torch_npu.npu_scatter_nd_update_(
                        planes.slice(probabilities.numel()), route.unpermute_mapping.view(-1, 1),
                        probabilities.reshape(-1))
                if replay is not None and replay.rebuild_activation:
                    received = planes.planes[ProbabilityPlane.RECEIVED, :capacity]
                    if columns is not None:
                        # Done before the device-ready handshake. A remote veto
                        # runs the original Dispatch and overwrites the live rows.
                        received.copy_(columns[2])
                if not full_state:
                    origin = up.new_empty((capacity, spec.intermediate_size) if save_state else (0,))
                auxiliary = (planes.raw, origin)
                if columns is None and replay is not None and replay.keep_state and replay.agreed is not None:
                    replay.restore_columns(x_col, x_col_scale, a_col, a_col_scale, origin)
            events = workspace.prepare_event_counters(forward=True, counter_bytes=forward.event_capacity * 4)
            if self.placement is None:
                self._launch([*buffers, *auxiliary] if auxiliary else buffers, forward, events, plan)
            else:
                with self.weight_prefetch.lease((weight1, weight2), weight_placement,
                                                backward=False) as (guests, ready):
                    self._launch([*buffers, *guests, ready, *auxiliary], forward, events, plan)
            expert_output = routed_buffer[:route.routed_tokens.shape[0]]
            if spec.apply_probs_before_fc2:
                output = _reduce_topk(spec, expert_output, route.unpermute_mapping)
                if replay is not None:
                    saved = (x_col, x_col_scale, a_col, a_col_scale, origin)
                    if replay.rebuild_activation and replay.vote is None:
                        saved = (x_col, x_col_scale, received.clone())
                    output = replay.restore(output, up, saved)
                probability_input = origin
            else:
                if (retain_backward and not pull and source_buffer.numel()
                        and source_buffer.untyped_storage().data_ptr() != hidden.untyped_storage().data_ptr()):
                    # The private buffer keeps the dProbs input alive beyond the workspace lease.
                    expert_output = source_buffer.copy_(expert_output)
                elif retain_backward or not self.nograd_no_clone:
                    expert_output = expert_output.clone()
                output = torch_npu.npu_moe_token_unpermute(expert_output, route.unpermute_mapping, probs=probabilities)
                probability_input = expert_output
            if (self.nograd_no_clone and not retain_backward
                    and output.untyped_storage().data_ptr() == routed_buffer.untyped_storage().data_ptr()):
                raise RuntimeError('No-grad MX unpermute output must not alias shared routed storage.')
            saved = ((x_col, x_col_scale, a_col, a_col_scale, up, probability_input, probabilities,
                      route.unpermute_mapping, metadata.group_list, transport.dispatch_target_off,
                      transport.dispatch_src_off, transport.dispatch_payload(), transport.combine_target_off,
                      transport.combine_src_off, transport.combine_size) if retain_backward else ())
            return MXFP8ForwardState(
                output.reshape_as(hidden), saved,
                _ExecutionMetadata(plan, tuple(hidden.shape), route.routed_tokens.shape[0], probs.dtype,
                                   metadata.all_experts_active), workspace,
            )
        finally:
            if not pull:
                workspace.release()

    def _allocate_weight_gradients(self, weights, dtype, device, all_experts_active):
        """Initialize only outputs that the full-K TN producers can skip."""
        if self.placement is None or self.placement.owner_rows is None:
            allocate = torch.empty if all_experts_active else torch.zeros
            return tuple(allocate(weight.logical_shape, dtype=dtype, device=device) for weight in weights)
        owners = tuple(torch.empty(weight.logical_shape, dtype=dtype, device=device) for weight in weights)
        counts = self.placement.owner_rows[:owners[0].shape[0]]
        for slot, count in enumerate(counts):
            if count == 0:
                for weight in owners:
                    weight[slot].zero_()
        return owners

    def backward(self, gradient: torch.Tensor, saved: tuple[torch.Tensor, ...], metadata: _ExecutionMetadata,
                 weight1: MXFP8PhysicalWeight, weight2: MXFP8PhysicalWeight) -> tuple[torch.Tensor, ...]:
        """Run the backward graph on the saved route and current weights."""
        workspace, plan = self.resources.workspace, metadata.plan
        spec, device = plan.spec, gradient.device
        (x_col, x_col_scale, a_col, a_col_scale, up, probability_input, probs, mapping, group_list,
         dispatch_target, dispatch_source, dispatch_size, combine_target, combine_source, combine_size) = saved
        capacity = x_col.shape[0]
        dy_row, dy_scale, dy_col, dy_col_scale = _quantized_buffers(
            capacity, spec.hidden_size, spec.local_experts, device)
        du_row, du_scale, du_col, du_col_scale = _quantized_buffers(
            capacity, 2 * spec.intermediate_size, spec.local_experts, device)
        pull = spec.dispatch_mode == 'pull'
        expand = (not pull and spec.apply_probs_before_fc2 and metadata.source_rows > 0
                  and _top8_mode(spec, gradient, mapping) in ('expand', 'both'))
        if pull:
            source = workspace.source_buffer[:metadata.source_rows]
        elif not expand:
            source = torch.empty((metadata.source_rows, spec.hidden_size), dtype=torch.bfloat16, device=device)
        dispatch = torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device) if pull else None
        da = torch.empty((capacity, spec.intermediate_size), dtype=torch.bfloat16, device=device)
        dx = torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device)
        partial_dtype = torch.float32 if spec.partial_weight_grad_dtype == "float32" else torch.bfloat16
        bounded = spec.max_receive_rows is not None
        dw1, dw2 = self._allocate_weight_gradients((weight1, weight2), partial_dtype, device,
                                                   metadata.all_experts_active or bounded)
        if bounded:
            multicore_ops.zero_empty_expert_gradients(dw1, dw2, group_list[:dw1.shape[0]])
        workspace.claim()
        try:
            if not pull:
                dispatch = workspace.expert_buffer
            routed_buffer = workspace.routed_buffer
            flat_gradient = gradient.reshape(-1, spec.hidden_size).contiguous()
            auxiliary = ()
            if spec.apply_probs_before_fc2:
                planes = workspace.probabilities(spec)
                auxiliary = (planes.raw, probability_input)
                if expand:
                    source = multicore_ops.mx_top8_rows(flat_gradient, mapping, expand=True)
                    torch_npu.npu_scatter_nd_update_(
                        planes.slice(metadata.source_rows), mapping.view(-1, 1), probs.reshape(-1))
                elif metadata.source_rows:
                    multicore_ops.moe_token_permute_from_mapping_out(
                        flat_gradient, mapping, probs, source, planes.slice(metadata.source_rows))
            else:
                grad_probs = torch.empty_like(probs)
                multicore_ops.mega_moe_unpermute_grad_out(
                    probability_input, flat_gradient, mapping, probs, source, grad_probs,
                )
            buffers = [
                dispatch, dispatch_target, workspace.source_buffer if pull else source,
                dispatch_source, dispatch_size,
                a_col, dw2, weight2.row_data, da, up, du_row, weight1.row_data, dx,
                routed_buffer, combine_target, combine_source,
                combine_size, x_col, dw1, group_list, dy_row, dy_scale, dy_col, dy_col_scale,
                a_col_scale, weight2.row_scale, du_scale, du_col, du_col_scale, weight1.row_scale, x_col_scale,
                plan.backward.gmm, plan.backward.quant,
            ]
            events = workspace.prepare_event_counters(forward=False, counter_bytes=plan.backward.event_capacity * 4)
            if self.placement is None:
                self._launch([*buffers, *auxiliary] if auxiliary else buffers,
                             plan.backward, events, plan, direction="backward")
            else:
                gradient_options = {"device_groups": group_list} if bounded else {}
                with self.weight_prefetch.lease((weight1, weight2), self.placement,
                                                backward=True) as (guests, ready), \
                        self.gradient_pool.native_return(self.placement, plan.backward, (dw1, dw2),
                                                         **gradient_options) as returns:
                    self._launch([*buffers, *guests, ready, *returns, *auxiliary],
                                 plan.backward, events, plan, direction="backward")
            if spec.apply_probs_before_fc2:
                grad_probs = planes.slice(metadata.source_rows, gradient=True).index_select(0, mapping).reshape_as(probs)
            grad_hidden = _reduce_topk(spec, routed_buffer[:metadata.source_rows], mapping)
            return grad_hidden.reshape(metadata.hidden_shape), grad_probs.to(metadata.probs_dtype), dw1, dw2
        finally:
            workspace.release()
