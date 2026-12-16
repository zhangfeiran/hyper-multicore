# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Orchestrate native MX expert graphs without retaining gathered weight views."""

from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import torch_npu

from hyper_multicore.torch import ops as multicore_ops

from .autograd import MXFP8ForwardState
from .diagnostics import current_mx_profile_scope, mx_profile_capture_enabled, profile_mx_launch
from .launch import launch_mxfp8_experts
from .replica_launch import (prepare_mxfp8_launch, require_mxfp8_packet_empty_credits,
                     require_mxfp8_packet_row_offsets, require_mxfp8_row_quant_input)
from .weights import MXFP8PhysicalWeight
from ...route import PreparedTopKRoute


def _top8_mode(spec, rows: torch.Tensor, mapping: torch.Tensor) -> str:
    """Select using invocation metadata alone, without inspecting a device value."""
    if (spec.architecture != 3510 or spec.top_k != 8
            or not 0 < spec.hidden_size <= 5120 or spec.hidden_size % 64
            or rows.dtype != torch.bfloat16 or not rows.is_contiguous()
            or mapping.dtype != torch.int32 or mapping.ndim != 1 or not mapping.is_contiguous()
            or mapping.numel() * spec.hidden_size >= 1 << 32):
        return 'off'
    return 'both'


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
                retain_backward: bool, shared_weights=None) -> MXFP8ForwardState:
        """Prepare MX operands and restore the forward output to token order."""
        if shared_weights is not None:
            raise ValueError("MXFP8 replicas do not support fused shared experts")
        resources, workspace = self.resources, self.resources.workspace
        device = hidden.device
        metadata = route.metadata
        capacity = metadata.expert_capacity
        packed_input = route.routed_tokens.dtype == torch.int8
        if packed_input and retain_backward:
            raise RuntimeError("Packed MXFP8 input requires an unsaved Push forward")
        if not retain_backward:
            require_mxfp8_row_quant_input()
        if packed_input:
            require_mxfp8_packet_row_offsets()
            require_mxfp8_packet_empty_credits()
        plan = resources.plan_for_capacity(
            workspace.expert_capacity, device, tokens=metadata.plan_tokens,
            route_experts=self.placement.counts_by_source.shape[1], row_only_input=not retain_backward,
            packed_input=packed_input, guest_bands=route.weight_binding.banded,
        )
        spec = plan.spec
        transport = metadata.for_kernel(spec.hidden_size)
        dispatch = metadata if packed_input else transport
        source_buffer = route.routed_tokens
        forward = plan.forward
        x_row, x_scale, x_col, x_col_scale = _quantized_buffers(
            capacity, spec.hidden_size, spec.local_experts, device,
            row_only=not retain_backward)
        a_row, a_scale, a_col, a_col_scale = _quantized_buffers(
            capacity, spec.intermediate_size, spec.local_experts, device)
        up = torch.empty((capacity, 2 * spec.intermediate_size), dtype=torch.bfloat16, device=device)
        down = torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device)
        workspace.claim()
        try:
            dispatch_buffer = workspace.expert_buffer
            if packed_input:
                dispatch_buffer = dispatch_buffer.view(torch.uint8).view(-1)[:capacity * source_buffer.shape[1]]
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
                origin = up.new_empty((capacity, spec.intermediate_size) if retain_backward else (0,))
                auxiliary = (planes.raw, origin)
            events = workspace.prepare_event_counters(forward=True, counter_bytes=forward.event_capacity * 4)
            with self.weight_prefetch.lease((weight1, weight2), self.placement,
                                            backward=False) as (guests, ready):
                self._launch([*buffers, *guests, ready, *auxiliary], forward, events, plan)
            expert_output = routed_buffer[:route.routed_tokens.shape[0]]
            if spec.apply_probs_before_fc2:
                output = _reduce_topk(spec, expert_output, route.unpermute_mapping)
                probability_input = origin
            else:
                if (retain_backward and source_buffer.numel()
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
            workspace.release()

    def backward(self, gradient: torch.Tensor, saved: tuple[torch.Tensor, ...], metadata: _ExecutionMetadata,
                 weight1: MXFP8PhysicalWeight, weight2: MXFP8PhysicalWeight,
                 shared_weights=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        """Run the backward graph on the saved route and current weights."""
        if shared_weights is not None:
            raise ValueError("MXFP8 replicas do not support fused shared experts")
        workspace, plan = self.resources.workspace, metadata.plan
        spec, device = plan.spec, gradient.device
        (x_col, x_col_scale, a_col, a_col_scale, up, probability_input, probs, mapping, group_list,
         dispatch_target, dispatch_source, dispatch_size, combine_target, combine_source, combine_size) = saved
        capacity = x_col.shape[0]
        dy_row, dy_scale, dy_col, dy_col_scale = _quantized_buffers(
            capacity, spec.hidden_size, spec.local_experts, device)
        du_row, du_scale, du_col, du_col_scale = _quantized_buffers(
            capacity, 2 * spec.intermediate_size, spec.local_experts, device)
        expand = (spec.apply_probs_before_fc2 and metadata.source_rows > 0
                  and _top8_mode(spec, gradient, mapping) == 'both')
        if not expand:
            source = torch.empty((metadata.source_rows, spec.hidden_size), dtype=torch.bfloat16, device=device)
        da = torch.empty((capacity, spec.intermediate_size), dtype=torch.bfloat16, device=device)
        dx = torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device)
        dw1, dw2 = (torch.empty(weight.logical_shape, dtype=torch.float32, device=device)
                    for weight in (weight1, weight2))
        multicore_ops.zero_empty_expert_gradients(dw1, dw2, group_list[:dw1.shape[0]])
        workspace.claim()
        try:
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
                dispatch, dispatch_target, source,
                dispatch_source, dispatch_size,
                a_col, dw2, weight2.row_data, da, up, du_row, weight1.row_data, dx,
                routed_buffer, combine_target, combine_source,
                combine_size, x_col, dw1, group_list, dy_row, dy_scale, dy_col, dy_col_scale,
                a_col_scale, weight2.row_scale, du_scale, du_col, du_col_scale, weight1.row_scale, x_col_scale,
                plan.backward.gmm, plan.backward.quant,
            ]
            events = workspace.prepare_event_counters(forward=False, counter_bytes=plan.backward.event_capacity * 4)
            with self.weight_prefetch.lease((weight1, weight2), self.placement,
                                            backward=True) as (guests, ready), \
                    self.gradient_pool.native_return(self.placement, plan.backward, (dw1, dw2),
                                                     device_groups=group_list) as returns:
                self._launch([*buffers, *guests, ready, *returns, *auxiliary],
                             plan.backward, events, plan, direction="backward")
            if spec.apply_probs_before_fc2:
                grad_rows = planes.slice(metadata.source_rows, gradient=True)
                grad_probs = grad_rows.index_select(0, mapping).reshape_as(probs)
            grad_hidden = _reduce_topk(spec, routed_buffer[:metadata.source_rows], mapping)
            return grad_hidden.reshape(metadata.hidden_shape), grad_probs.to(metadata.probs_dtype), dw1, dw2, None
        finally:
            workspace.release()
