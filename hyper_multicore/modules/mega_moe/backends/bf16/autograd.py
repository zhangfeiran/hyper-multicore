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
"""Differentiable autograd function for the low-level MegaMoe ABI."""

from __future__ import annotations

import logging
import os
import struct

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from types import CodeType
from typing import Any

import torch
from torch.utils import checkpoint as checkpoint_api

from hyper_multicore.scheduler.config import RuntimeConfigC
from hyper_multicore._loader import NativeComponentUnavailableError, get_multicore_paths, load_torch_npu
from hyper_multicore.diagnostics.api import is_tensor_dump_active
from hyper_multicore.torch import ops as multicore_ops

from ...activation_policy import DEFAULT_ACTIVATION_POLICY, load_activation, store_activation
from ...replay import ACTIVATION_GMM2
from ...probability_abi import ProbabilityPlane
from ...probability import PROBABILITY_PLANES, probability_stride
from .plan import MegaMoePlan, record_plan_stream
from ...route import PreparedTopKRoute, RouteMetadata, _upload_route_tensor, restore_topk_output
from ...spec import _align_capacity
from ...workspace import MegaMoeWorkspace


@dataclass(frozen=True)
class _ForwardIntermediates:
    """Forward tensors owned by one autograd invocation."""

    up_proj: Any
    activation: Any
    down_proj: Any


@dataclass(frozen=True)
class _SavedBackwardState:
    """Forward tensors and route metadata restored by backward."""

    dispatch: Any
    up_proj: Any
    activation: Any
    weight1: Any
    weight2: Any
    group_list: Any
    all_experts_active: torch.Tensor
    dispatch_src_off: Any
    dispatch_target_off: Any
    dispatch_size: Any
    combine_src_off: Any
    combine_target_off: Any
    combine_size: Any


@dataclass(frozen=True)
class _BackwardIntermediates:
    """Backward tensors owned by one autograd invocation."""

    grad_weight1: Any
    grad_weight2: Any
    act_grad: Any
    swiglu_grad: Any
    gate_dx: Any


@dataclass(frozen=True)
class _ForwardExecution:
    """Borrowed workspace and event state for one forward launch."""

    dispatch: Any
    source: Any
    combine: Any
    event_counters: Any
    gmm_workspace: Any
    intermediates: _ForwardIntermediates


@dataclass(frozen=True)
class _BackwardExecution:
    """Borrowed workspace and event state for one backward launch."""

    dispatch: Any
    grad_x: Any
    event_counters: Any
    gmm_workspace: Any
    swiglu_workspace: Any
    intermediates: _BackwardIntermediates


def _workspace_tensor(tensor: Any | None, name: str) -> Any:
    """Return an initialized workspace tensor or raise an invariant error."""
    if tensor is None:
        raise RuntimeError(f"MegaMoe workspace {name} is not initialized.")
    return tensor


def _dispatch_and_source(spec: Any, workspace: Any, rows: Any, capacity: int) -> tuple[Any, Any]:
    """Select transport storage while retaining a source-ready stream dependency."""
    if getattr(spec, "dispatch_mode", "push") == "push":
        return _workspace_tensor(workspace.expert_buffer, "expert_buffer"), rows
    source = _workspace_tensor(workspace.source_buffer, "source_buffer")[:rows.shape[0]]
    if source.data_ptr() != rows.data_ptr():
        source.copy_(rows)
    dispatch = torch.empty((capacity, spec.hidden_size), dtype=rows.dtype, device=rows.device)
    return dispatch, source


def _kernel_workspace(workspace: MegaMoeWorkspace, spec: Any) -> torch.Tensor:
    """Use the reserved native scratch port for declared probability planes."""
    if spec.apply_probs_before_fc2:
        return workspace.probabilities(spec).raw
    return _workspace_tensor(workspace.gmm_workspace, "gmm_workspace")


def _stage_probabilities(
    workspace: MegaMoeWorkspace, mapping: torch.Tensor, probs: torch.Tensor, spec: Any,
) -> None:
    """Publish source probabilities in the current expert-major permutation."""
    if probs.numel():
        # Preserve local input bounds: the upstream scatter tiling depends on this shape.
        load_torch_npu().npu_scatter_nd_update_(
            workspace.probabilities(spec).slice(probs.numel()),
            mapping.view(-1, 1), probs.reshape(-1))


def _restore_unweighted_output(rows: torch.Tensor, mapping: torch.Tensor, top_k: int) -> torch.Tensor:
    """The transpose of token expansion sums Top-K rows without weighting again."""
    return multicore_ops.moe_token_permute_grad(rows, mapping, rows.shape[0] // top_k, top_k)


def _single_backward() -> bool:
    """Only allow destructive reuse when this backward consumes the graph."""
    keep_graph = getattr(torch._C._autograd, "_get_current_graph_task_keep_graph", None)  # pylint: disable=protected-access
    return keep_graph is not None and not keep_graph() and not torch.is_grad_enabled() and not is_tensor_dump_active()


def _can_reuse_saved_up_proj(ctx: Any, saved: _SavedBackwardState, grad_output: Any) -> bool:
    """Reuse saved up_proj storage for swiglu_grad when the graph will not replay."""
    if not _single_backward():
        return False
    if getattr(ctx, "activation_reservation", None) is not None:
        return False
    up_proj = saved.up_proj
    return (
        up_proj.is_contiguous()
        and up_proj.dtype == grad_output.dtype
        and up_proj.device == grad_output.device
        and tuple(up_proj.shape) == (saved.dispatch.shape[0], ctx.plan.spec.intermediate_size * 2)
    )


def _stage_backward_source(
    ctx: Any, grad_output: Any, permutation_inputs: tuple[Any, ...], saved: _SavedBackwardState | None = None,
) -> tuple[Any, Any]:
    """Stage backward tokens and probabilities before expert scratch allocation."""
    if ctx.plan.spec.apply_probs_before_fc2:
        mapping, probs = permutation_inputs
        source = (ctx.workspace.source_buffer[:ctx.source_rows]
                  if ctx.plan.spec.dispatch_mode == "pull" else grad_output.new_empty(
                      (ctx.source_rows, ctx.plan.spec.hidden_size)))
        if ctx.source_rows:
            # Consume the saved exact permutation instead of sorting expert IDs again.
            multicore_ops.moe_token_permute_from_mapping_out(
                grad_output.contiguous(), mapping, probs, source,
                ctx.workspace.probabilities(ctx.plan.spec).slice(ctx.source_rows))
        return source, None
    if getattr(ctx.plan.spec, "dispatch_mode", "push") == "push":
        if not ctx.has_unpermute:
            return grad_output, None
        # GMM2 recomputation and borrowed Combine outputs occupy routed_buffer.
        # UnpermuteGrad forbids aliasing the expert output with its gradient.
        if permutation_inputs[1] is None or getattr(ctx, "borrowed_replay", False) is True:
            source = grad_output.new_empty((ctx.source_rows, ctx.plan.spec.hidden_size))
        else:
            source = _workspace_tensor(ctx.workspace.routed_buffer, "routed_buffer")[:ctx.source_rows]
    else:
        source = _workspace_tensor(ctx.workspace.source_buffer, "source_buffer")[:ctx.source_rows]
        if not ctx.has_unpermute:
            source.copy_(grad_output)
            return source, None
    mapping, expert_output, probs = permutation_inputs
    if expert_output is None:
        # Ranks without source rows can still owe Combine sends to other ranks.
        expert_output = _recompute_gmm2(ctx.plan, saved, ctx.workspace)[:ctx.source_rows]
    grad_probs = torch.empty_like(probs)
    if ctx.source_rows:
        multicore_ops.mega_moe_unpermute_grad_out(expert_output, grad_output, mapping, probs, source, grad_probs)
    return source, grad_probs.to(ctx.topk_dtype) if ctx.needs_input_grad[7] else None


@lru_cache(maxsize=1)
def _checkpoint_pack_signatures():
    """Resolve the private hook identities only on the qualified Torch ABI."""
    if torch.__version__.split("+")[0] != "2.7.1":
        return None
    try:
        _, adapter = get_multicore_paths()
    except (ImportError, NativeComponentUnavailableError):
        return None
    checkpoint_hook = getattr(checkpoint_api, "_checkpoint_hook", None)
    meta_extractor = getattr(checkpoint_api, "_default_meta_extractor", None)
    if checkpoint_hook is None or meta_extractor is None:
        return None

    library = adapter.with_name("_checkpoint_pack_271.so")
    if not library.is_file():
        return None
    spec = spec_from_file_location(f"{__package__}._checkpoint_pack_271", library)
    if spec is None or spec.loader is None:
        return None
    try:
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
    except ImportError:
        return None
    code = next((part for part in checkpoint_hook.__init__.__code__.co_consts
                 if isinstance(part, CodeType) and part.co_name == "pack_hook"
                 and part.co_freevars == ("frame",)), None)
    return (module.active_pack, meta_extractor, code) if code is not None else None


# Only a replay entered synchronously by the matching backward can lend its buffers.
_UNPACKING_JOINT: ContextVar[Any] = ContextVar("hmc_unpacking_joint", default=None)
_SINGLE_BACKWARD_PACK: ContextVar[Any] = ContextVar("hmc_single_backward_checkpoint_pack", default=None)


def checkpoint_with_single_backward(function: Any, *args: Any, context_fn: Any = None, **kwargs: Any) -> Any:
    """Use Torch checkpoint with a caller guarantee that the graph is used once."""
    options = {} if context_fn is None else {"context_fn": context_fn}
    if (os.environ.get("HMC_A3_SKIP_FIRST_F_SAVE") != "1" or kwargs.get("use_reentrant") is not False
            or torch.compiler.is_compiling() or kwargs.get("debug", False)
            or getattr(checkpoint_api, "_checkpoint_debug_enabled", False)
            or torch._C._current_graph_task_id() != -1):  # pylint: disable=protected-access
        return checkpoint_api.checkpoint(function, *args, **options, **kwargs)
    signatures = _checkpoint_pack_signatures()
    if signatures is None or signatures[0]() is not None:
        return checkpoint_api.checkpoint(function, *args, **options, **kwargs)

    @contextmanager
    def _forward_context(context: Any) -> Any:
        """Bind the active Torch checkpoint pack hook during first forward."""
        # Torch installs its pack hook before entering the caller context.
        pack = signatures[0]()
        with context:
            token = _SINGLE_BACKWARD_PACK.set(pack)
            try:
                yield
            finally:
                _SINGLE_BACKWARD_PACK.reset(token)

    def _contexts() -> tuple[Any, Any]:
        """Wrap caller checkpoint contexts so first forward marks its pack hook."""
        if context_fn is None:
            return _forward_context(nullcontext()), nullcontext()
        forward, replay = context_fn()
        return _forward_context(forward), replay

    return checkpoint_api.checkpoint(function, *args, context_fn=_contexts, **kwargs)


def _checkpoint_storage_supported(spec, tensor):
    return (spec.architecture == 2201 and spec.dispatch_mode == "push" and not spec.apply_probs_before_fc2
            and spec.dispatch_split == 128 and spec.transport_engine == "mte"
            and tensor.dtype == torch.bfloat16 and tensor.device.type == "npu"
            and not is_tensor_dump_active())


def _skip_first_forward_save(spec, tensor):
    pack = _SINGLE_BACKWARD_PACK.get()
    if pack is None or not _checkpoint_storage_supported(spec, tensor):
        return False
    active_pack, metadata, original = _checkpoint_pack_signatures()
    return (active_pack() is pack and getattr(pack, "__code__", None) is original
            and pack.__closure__[0].cell_contents.metadata_fn is metadata)


def _allocate_forward_intermediates(
    spec: Any,
    capacity: int,
    routed_tokens: Any,
    dispatch: Any,
    *, skip_first_save: bool = False,
) -> _ForwardIntermediates:
    """Allocate outputs whose received rows are overwritten before use."""
    # GMM and SwiGLU cover the received prefix; an empty rank reads no rows.
    up_proj = torch.empty(
        (capacity, spec.intermediate_size * 2),
        dtype=routed_tokens.dtype,
        device=routed_tokens.device,
    )
    activation = torch.empty(
        (capacity, spec.intermediate_size),
        dtype=routed_tokens.dtype,
        device=routed_tokens.device,
    )
    padded = _align_capacity(capacity) if skip_first_save else 0
    if skip_first_save and dispatch.is_contiguous() and 2 * padded <= dispatch.shape[0]:
        # The first forward only needs the metadata of this tensor after Combine.
        down_proj = dispatch[-padded:][:capacity]
    else:
        down_proj = torch.empty_like(dispatch[:capacity])
    return _ForwardIntermediates(up_proj, activation, down_proj)


def _allocate_backward_intermediates(
    spec: Any,
    capacity: int,
    grad_output: Any,
    weight1: Any,
    weight2: Any,
    reusable_dispatch: Any | None = None,
    *, weight_grad_dtype: torch.dtype | None = None,
    group_list: torch.Tensor | None = None,
    all_experts_active: bool = False,
    reusable_swiglu_grad: Any | None = None,
    weight_gradients: bool = True,
) -> _BackwardIntermediates:
    """Allocate overwritten activations and zero-safe expert gradients."""
    if not weight_gradients:
        grad_weight1 = grad_weight2 = None
    elif group_list is None:
        # Without count metadata, cold rows cannot be identified; initialize every expert.
        grad_weight1 = torch.zeros_like(weight1, dtype=weight_grad_dtype)
        grad_weight2 = torch.zeros_like(weight2, dtype=weight_grad_dtype)
    else:
        grad_weight1 = torch.empty_like(weight1, dtype=weight_grad_dtype, memory_format=torch.contiguous_format)
        grad_weight2 = torch.empty_like(weight2, dtype=weight_grad_dtype, memory_format=torch.contiguous_format)
        if not all_experts_active:
            multicore_ops.zero_empty_expert_gradients(grad_weight1, grad_weight2, group_list)
    act_grad = torch.empty(
        (capacity, spec.intermediate_size),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    swiglu_grad = (
        reusable_swiglu_grad
        if reusable_swiglu_grad is not None
        else torch.empty(
            (capacity, spec.intermediate_size * 2),
            dtype=grad_output.dtype,
            device=grad_output.device,
        )
    )
    gate_dx = reusable_dispatch if reusable_dispatch is not None else torch.empty(
        (capacity, spec.hidden_size),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    # Empty experts must retain exact zero gradients on the baseline kernel.
    return _BackwardIntermediates(grad_weight1, grad_weight2, act_grad, swiglu_grad, gate_dx)


def _native_weight_operand(weight: torch.Tensor, plan: MegaMoePlan) -> torch.Tensor:
    """Prepare one expert operand without copying native EOI storage."""
    if plan.spec.expert_weight_layout == "EOI":
        return weight
    return weight.contiguous()


def _saved_backward_state(saved_tensors: tuple[Any, ...]) -> tuple[_SavedBackwardState, tuple[Any, ...]]:
    """Restore the common backward operands and the optional permutation operands."""
    ordinary_tensors = 13
    return _SavedBackwardState(*saved_tensors[:ordinary_tensors]), saved_tensors[ordinary_tensors:]


def _backward_route_tensors(metadata: RouteMetadata) -> tuple[torch.Tensor, ...]:
    """Save the activity proof with the group list that checkpoint replay supplies."""
    # A CPU scalar carries the already computed flag without a device readback.
    all_experts_active = torch.scalar_tensor(metadata.all_experts_active, dtype=torch.bool, device="cpu")
    return (metadata.group_list, all_experts_active, metadata.dispatch_src_off, metadata.dispatch_target_off,
            metadata.dispatch_size, metadata.combine_src_off, metadata.combine_target_off, metadata.combine_size)


def _prepare_forward_execution(
    workspace: MegaMoeWorkspace,
    plan: MegaMoePlan,
    routed_tokens: Any,
    capacity: int,
    *, skip_first_save: bool = False,
) -> _ForwardExecution:
    """Resolve workspace, event counters, and intermediate tensors for forward."""
    dispatch, source = _dispatch_and_source(plan.spec, workspace, routed_tokens, capacity)
    combine = _workspace_tensor(workspace.routed_buffer, "routed_buffer")
    return _ForwardExecution(
        dispatch=dispatch,
        source=source,
        combine=combine,
        event_counters=workspace.prepare_event_counters(forward=True, counter_bytes=plan.event_counter_bytes),
        gmm_workspace=_kernel_workspace(workspace, plan.spec),
        intermediates=_allocate_forward_intermediates(
            plan.spec,
            capacity,
            routed_tokens,
            dispatch,
            skip_first_save=skip_first_save,
        ),
    )


def _prepare_backward_execution(
    workspace: MegaMoeWorkspace,
    plan: MegaMoePlan,
    saved: _SavedBackwardState,
    grad_output: Any,
    *, owner_weights: tuple[torch.Tensor, ...] | None = None,
    reusable_swiglu_grad: Any | None = None,
) -> _BackwardExecution:
    """Resolve workspace, event counters, and intermediate tensors for backward."""
    if plan.spec.dispatch_mode == "pull":
        dispatch = torch.empty_like(saved.dispatch)
    elif getattr(plan.spec, "joint_replay_buffers", False) is True:
        # The receive address is collective, even when a rank took the owned-copy path.
        dispatch = _workspace_tensor(workspace.backward_expert_buffer, "backward_expert_buffer")
    else:
        dispatch = _workspace_tensor(workspace.expert_buffer, "expert_buffer")
    grad_x = _workspace_tensor(workspace.routed_buffer, "routed_buffer")
    weights = (saved.weight1, saved.weight2) if owner_weights is None else owner_weights
    groups = saved.group_list[:weights[0].shape[0]] if weights[0].shape[0] < saved.group_list.numel() else saved.group_list
    weight_gradients = getattr(plan, "weight_gradients", True)
    return _BackwardExecution(
        dispatch=dispatch,
        grad_x=grad_x,
        event_counters=workspace.prepare_event_counters(forward=False, counter_bytes=plan.event_counter_bytes),
        gmm_workspace=_kernel_workspace(workspace, plan.spec),
        swiglu_workspace=_workspace_tensor(
            workspace.swiglu_grad_workspace,
            "swiglu_grad_workspace",
        ),
        intermediates=_allocate_backward_intermediates(
            plan.spec,
            saved.dispatch.shape[0],
            grad_output,
            *weights,
            dispatch[:saved.dispatch.shape[0]] if plan.reuse_backward_dispatch else None,
            weight_grad_dtype=(plan.weight_grad_dtype if owner_weights is None
                               else weights[0].dtype),
            group_list=groups,
            all_experts_active=weight_gradients and bool(saved.all_experts_active.item()),
            reusable_swiglu_grad=reusable_swiglu_grad,
            weight_gradients=weight_gradients,
        ),
    )


def _restore_input_gradient(ctx: Any, grad_x: Any, permutation_inputs: tuple[Any, ...]) -> Any:
    """Return an owned input gradient while the workspace lease is held."""
    if not ctx.needs_input_grad[0]:
        return None
    grad_x = grad_x[:ctx.source_rows]
    if not ctx.has_permutation:
        return grad_x.clone()
    (unpermute_mapping,) = permutation_inputs
    spec = ctx.plan.spec
    if ctx.token_rows == 0:
        return grad_x[:0].clone()
    # Consume the shared gradient before release records completion.
    # The permutation gradient owns its reduced [T, H] output.
    return multicore_ops.moe_token_permute_grad(
        grad_x, unpermute_mapping, ctx.token_rows, spec.top_k
    )


def _save_forward_state(
    ctx: Any,
    plan: MegaMoePlan,
    workspace: MegaMoeWorkspace,
    execution: _ForwardExecution,
    owner_weights: tuple[Any, Any],
    metadata: RouteMetadata,
    permutation_inputs: tuple[Any, ...],
    topk_weights: torch.Tensor | None,
    *, original_input: torch.Tensor | None = None, skip_first_save: bool = False, borrow_replay: bool = False,
    frozen_weights: tuple[torch.Tensor, ...] = (),
) -> Any:
    """Return the token output and save owned or leased expert rows for backward."""
    spec = plan.spec
    policy = getattr(plan.spec, "activation_policy", DEFAULT_ACTIVATION_POLICY)
    output = execution.combine[:ctx.source_rows]
    if not spec.apply_probs_before_fc2 and not skip_first_save and not borrow_replay:
        output = output.clone()
    intermediates = execution.intermediates
    if policy.dispatch == "recompute":
        saved_dispatch = original_input
    elif borrow_replay:
        saved_dispatch = execution.dispatch[:metadata.expert_capacity]
    elif spec.dispatch_mode == "pull":
        saved_dispatch = execution.dispatch
    else:
        # Combine has consumed down_proj before SHMEM dispatch is reused.
        saved_dispatch = intermediates.down_proj
        if not skip_first_save:
            saved_dispatch.copy_(execution.dispatch[:metadata.expert_capacity])
    if ctx.has_unpermute:
        if not spec.apply_probs_before_fc2:
            probs = topk_weights.float().contiguous()
            saved_output = None if plan.gmm2_recompute_config is not None else store_activation(output, policy.gmm2)
            permutation_inputs += (saved_output, probs)
        ctx.topk_dtype = topk_weights.dtype
        if spec.apply_probs_before_fc2:
            output = _restore_unweighted_output(output, permutation_inputs[0], spec.top_k)
        elif ctx.source_rows:
            output = load_torch_npu().npu_moe_token_unpermute(output, permutation_inputs[0], probs=probs)
        elif skip_first_save:
            output = output.new_empty(output.shape)
        else:
            output = output[:0]
    ctx.plan = plan
    ctx.workspace = workspace
    up_proj = intermediates.up_proj if plan.gmm1_recompute_config is None else None
    activation = intermediates.activation
    extra = ()
    if policy.enabled:
        ctx.replay_capacity = metadata.expert_capacity
        if plan.spec.apply_probs_before_fc2 and policy.activation == "recompute" and policy.dispatch != "recompute":
            received = workspace.probabilities(plan.spec).planes[ProbabilityPlane.RECEIVED]
            extra = (received[:metadata.expert_capacity].clone(),)
        if policy.dispatch != "recompute":
            saved_dispatch = store_activation(saved_dispatch, policy.dispatch)
        up_proj = store_activation(up_proj, policy.gmm1)
        activation = store_activation(activation, policy.activation)
    ctx.save_for_backward(
        saved_dispatch,
        up_proj, activation, *owner_weights, *_backward_route_tensors(metadata), *permutation_inputs, *extra,
        *frozen_weights,
    )
    workspace.track_graph(ctx)
    if ctx.weight_binding is not None:
        ctx.weight_binding.track_graph(ctx)
    return output


_CAPTURED_WEIGHT_GRADS: tuple[torch.Tensor, torch.Tensor] | None = None


def _release_completed_graph(ctx: Any, workspace: MegaMoeWorkspace) -> None:
    """Keep retained graphs alive; older engines conservatively wait for context GC."""
    # The engine's retention flag avoids unpacking saved tensors or guessing from output references.
    autograd = getattr(torch._C, "_autograd", None)  # pylint: disable=protected-access
    keep_graph = getattr(autograd, "_get_current_graph_task_keep_graph", None)
    # The optional C++ callable is not visible to static inference.
    if callable(keep_graph) and not keep_graph():  # pylint: disable=not-callable
        workspace.release_graph(ctx)


def _diagnostic_parameters(
    plan: MegaMoePlan, parameters: tuple[Any, ...], workspace: torch.Tensor,
    tilings: tuple[Any, ...] = (),
) -> tuple[Any, ...]:
    """Expose the existing scalar scratch at its real native ABI position."""
    if not plan.spec.apply_probs_before_fc2:
        return parameters
    stride = probability_stride(plan.spec)
    planes = workspace.view(torch.float32).reshape(-1)[:PROBABILITY_PLANES * stride].view(
        PROBABILITY_PLANES, stride)
    return (*parameters, *tilings, planes)


def _diagnostic_runtime(runtime, ordinary, extended):
    """Keep the current replica suffix after the profiler's scheduler header."""
    if extended is None:
        return runtime
    if runtime.numel() != ordinary.numel():
        raise RuntimeError("MegaMoE profiler changed the replica runtime extension offset")
    start = RuntimeConfigC.extension_offset.offset
    end = RuntimeConfigC.extension_version.offset + 4
    return torch.cat((runtime[:start], extended[start:end], runtime[end:], extended[ordinary.numel():]))


def _replica_trace_tags(plan, binding):
    if binding is None or not binding.fused:
        return None
    ep_rank = plan.spec.rank_id
    return {
        "replica_mode": binding.mode.value,
        "replica_ep_rank": str(ep_rank),
        "replica_home_slots": str(binding.pool.local_experts),
        "replica_physical_slots": str(plan.spec.local_experts),
        "replica_guest_experts": ",".join(map(str, binding.placement.copies_by_rank[ep_rank])),
    }


def _with_frozen_bank(ordinary, override, weights, stream):
    """Append the frozen projection addresses after the optional replica record."""
    runtime = ordinary if override is None else override
    if not weights:
        return override
    w13, w2 = weights
    for weight in weights:
        weight.record_stream(stream)
    padding = -runtime.numel() % 8
    host = bytearray(b"\0" * padding + struct.pack(
        "<4Q", 0x48594D4F4542414E, w13.shape[0], w13.data_ptr(), w2.data_ptr()))
    tail = _upload_route_tensor(torch.frombuffer(host, dtype=torch.uint8), w13.device)
    runtime = runtime.view(torch.uint8)
    if override is not None:
        return torch.cat((runtime, tail))
    offset = runtime.numel() + padding
    marker = bytearray(struct.pack("<II", offset, 1))
    encoded = _upload_route_tensor(torch.frombuffer(marker, dtype=torch.uint8), w13.device)
    header = RuntimeConfigC.extension_offset.offset
    return torch.cat((runtime[:header], encoded, runtime[header + 8:], tail))


def _launch_forward_kernel(
    plan: MegaMoePlan,
    metadata: RouteMetadata,
    routed_tokens: Any,
    weight1: Any,
    weight2: Any,
    execution: _ForwardExecution,
    *, stream: Any = None, weight_binding: Any = None, frozen_weights: tuple[torch.Tensor, ...] = (),
) -> None:
    """Launch the internal forward ABI with prepared buffers and metadata."""
    spec = plan.spec
    kernel_parameters = (
        execution.dispatch,
        metadata.dispatch_target_off,
        _native_source(routed_tokens),
        metadata.dispatch_src_off,
        metadata.dispatch_size,
        weight1,
        metadata.group_list,
        execution.intermediates.up_proj,
        execution.intermediates.activation,
        weight2,
        metadata.group_list,
        execution.intermediates.down_proj,
        execution.combine,
        metadata.combine_target_off,
        metadata.combine_src_off,
        metadata.combine_size,
    )
    runtime_override = weight_binding.runtime(plan.fwd_runtime_config_tensor) if weight_binding is not None else None
    if frozen_weights:
        runtime_override = _with_frozen_bank(plan.fwd_runtime_config_tensor, runtime_override, frozen_weights, stream)
    if not plan.fwd_diagnostics.requires_diagnostic_launch:
        runtime = plan.fwd_runtime_config_tensor if runtime_override is None else runtime_override
        record_plan_stream(plan, runtime, stream=stream)
        multicore_ops.mega_moe(
            *kernel_parameters,
            execution.gmm_workspace,
            plan.up_proj_tiling,
            plan.swiglu_tiling,
            plan.down_proj_tiling,
            runtime,
            execution.event_counters,
            spec.rank_id,
            spec.ep_size,
            spec.num_experts,
            spec.hidden_size,
            getattr(spec, "plan_tokens", spec.local_num_tokens),
        )
        return

    with plan.fwd_diagnostics.launch(
        _diagnostic_parameters(plan, kernel_parameters, execution.gmm_workspace),
        direction="forward",
        event_counters=execution.event_counters,
        tags=_replica_trace_tags(plan, weight_binding),
    ) as diagnostic_call:
        runtime = _diagnostic_runtime(
            diagnostic_call.runtime_config_tensor, plan.fwd_runtime_config_tensor, runtime_override,
        )
        record_plan_stream(plan, runtime, stream=stream)
        multicore_ops.mega_moe_with_diagnostic_buffer(
            *kernel_parameters,
            execution.gmm_workspace,
            plan.up_proj_tiling,
            plan.swiglu_tiling,
            plan.down_proj_tiling,
            runtime,
            diagnostic_call.event_counters,
            diagnostic_call.diagnostic_buffer,
            spec.rank_id,
            spec.ep_size,
            spec.num_experts,
            spec.hidden_size,
            getattr(spec, "plan_tokens", spec.local_num_tokens),
        )


def _recompute_gmm1(
    plan: MegaMoePlan, saved: _SavedBackwardState, workspace: MegaMoeWorkspace,
) -> torch.Tensor:
    """Regenerate GMM1 using the leased workspace and the owned dispatched input."""
    up_proj = saved.dispatch.new_empty((saved.dispatch.shape[0], 2 * plan.spec.intermediate_size))
    events = torch.zeros(plan.event_counter_bytes, dtype=torch.uint8, device=up_proj.device)
    _launch_projection_recompute(
        plan, saved, workspace, plan.gmm1_recompute_config, events,
        saved.dispatch, up_proj, up_proj.new_empty((1, 1)),
    )
    return up_proj


def _recompute_gmm2(
    plan: MegaMoePlan, saved: _SavedBackwardState, workspace: MegaMoeWorkspace,
) -> torch.Tensor:
    """Recover unweighted expert outputs in source order for the probability gradient."""
    down_proj = torch.empty_like(saved.dispatch)
    events = workspace.prepare_event_counters(forward=True, counter_bytes=plan.event_counter_bytes)
    _launch_projection_recompute(
        plan, saved, workspace, plan.gmm2_recompute_config, events,
        saved.activation, down_proj.new_empty((1, 1)), down_proj,
    )
    return _workspace_tensor(workspace.routed_buffer, "routed_buffer")


def _launch_projection_recompute(
    plan: MegaMoePlan, saved: _SavedBackwardState, workspace: MegaMoeWorkspace,
    runtime: torch.Tensor, events: torch.Tensor, projection_input: torch.Tensor,
    up_proj: torch.Tensor, down_proj: torch.Tensor,
) -> None:
    """Use the forward ABI with the chosen projection input in its read-only port."""
    spec = plan.spec
    record_plan_stream(plan, runtime, stream=workspace.lease_stream)
    multicore_ops.mega_moe(
        _workspace_tensor(workspace.expert_buffer, "expert_buffer"), saved.dispatch_target_off,
        projection_input, saved.dispatch_src_off, saved.dispatch_size, saved.weight1, saved.group_list, up_proj,
        projection_input.new_empty((1, 1)), saved.weight2, saved.group_list, down_proj,
        _workspace_tensor(workspace.routed_buffer, "routed_buffer"),
        saved.combine_target_off, saved.combine_src_off, saved.combine_size,
        _kernel_workspace(workspace, spec), plan.up_proj_tiling, plan.swiglu_tiling, plan.down_proj_tiling,
        runtime, events, spec.rank_id, spec.ep_size, spec.num_experts, spec.hidden_size, spec.plan_tokens,
    )


def _replay_stage(ctx, saved, stage, source, *, dispatch=None, up=None, activation=None, down=None):
    """Launch only the selected native tasks with their original math and transfer layout."""
    plan, workspace = ctx.plan, ctx.workspace
    spec = plan.spec
    runtime = plan.replay_configs[stage]
    communication = dispatch is not None or down is not None
    events = (workspace.prepare_event_counters(forward=True, counter_bytes=plan.event_counter_bytes) if communication else
              torch.zeros(plan.event_counter_bytes, dtype=torch.uint8, device=source.device))
    # Keep saved read-only operands off the mutable output ports of the forward op.
    dummy = source.new_empty((1, 1))
    combine = workspace.routed_buffer if down is not None else dummy
    dispatch = dispatch if dispatch is not None else dummy
    up = up if up is not None else dummy
    act = activation if activation is not None else dummy
    down = down if down is not None else dummy
    record_plan_stream(plan, runtime, stream=workspace.lease_stream)
    multicore_ops.mega_moe(
        dispatch, saved.dispatch_target_off, _native_source(source), saved.dispatch_src_off,
        saved.dispatch_size, saved.weight1, saved.group_list, up, act, saved.weight2,
        saved.group_list, down, combine, saved.combine_target_off, saved.combine_src_off,
        saved.combine_size, _kernel_workspace(workspace, spec), plan.up_proj_tiling, plan.swiglu_tiling,
        plan.down_proj_tiling, runtime, events, spec.rank_id, spec.ep_size, spec.num_experts,
        spec.hidden_size, spec.plan_tokens,
    )


def _restore_activations(ctx, saved, permutation, gradient):
    """Recover missing values in dataflow order while the backward workspace is leased."""
    spec, workspace = ctx.plan.spec, ctx.workspace
    policy, rows = spec.activation_policy, ctx.replay_capacity
    device = gradient.device
    dispatch = load_activation(saved.dispatch, policy.dispatch, device)
    up = load_activation(saved.up_proj, policy.gmm1, device)
    activation = load_activation(saved.activation, policy.activation, device)
    mapping = permutation[0]
    if spec.apply_probs_before_fc2:
        probs = permutation[1]
        if len(permutation) == 3:
            received = workspace.probabilities(spec).planes[ProbabilityPlane.RECEIVED]
            received[:rows].copy_(permutation[2])
        permutation = (mapping, probs)
    else:
        probs = permutation[2]
    if policy.dispatch == "recompute":
        hidden = dispatch
        source = (workspace.source_buffer[:ctx.source_rows] if spec.dispatch_mode == "pull" else
                  hidden.new_empty((ctx.source_rows, spec.hidden_size)))
        if ctx.source_rows:
            ordered_probs = (workspace.probabilities(spec).slice(ctx.source_rows)
                             if spec.apply_probs_before_fc2 else probs.new_empty(ctx.source_rows))
            multicore_ops.moe_token_permute_from_mapping_out(
                hidden.contiguous(), mapping, probs, source, ordered_probs)
        dispatch = (workspace.expert_buffer[:rows] if spec.dispatch_mode == "push"
                    else hidden.new_empty((rows, spec.hidden_size)))
        _replay_stage(ctx, saved, "dispatch", source, dispatch=dispatch)
        if spec.dispatch_mode == "push":
            # The ordinary backward Dispatch writes dY into this symmetric buffer.
            dispatch = dispatch.clone()
    if up is None:
        up = gradient.new_empty((rows, 2 * spec.intermediate_size))
        _replay_stage(ctx, saved, "gmm1", dispatch, up=up)
    fused_tail = ACTIVATION_GMM2 in ctx.plan.replay_configs
    if activation is None:
        activation = gradient.new_empty((rows, spec.intermediate_size))
        if not fused_tail:
            _replay_stage(ctx, saved, "activation", up, activation=activation)
    if not spec.apply_probs_before_fc2:
        output = load_activation(permutation[1], policy.gmm2, device)
        if output is None:
            down = gradient.new_empty((rows, spec.hidden_size))
            if fused_tail:
                _replay_stage(ctx, saved, ACTIVATION_GMM2, up, activation=activation, down=down)
            else:
                _replay_stage(ctx, saved, "gmm2", activation, down=down)
            output = workspace.routed_buffer[:ctx.source_rows]
        permutation = (mapping, output, probs)
    return replace(saved, dispatch=dispatch, up_proj=up, activation=activation), permutation


def _launch_backward_kernel(
    plan: MegaMoePlan,
    saved: _SavedBackwardState,
    grad_output: Any,
    execution: _BackwardExecution,
    *, stream: Any = None, weight_binding: Any = None, runtime_override: torch.Tensor | None = None,
) -> None:
    """Launch the internal backward ABI with prepared buffers and metadata."""
    spec = plan.spec
    gradients = execution.intermediates
    grad_weight2, grad_weight1 = gradients.grad_weight2, gradients.grad_weight1
    if not getattr(plan, "weight_gradients", True):
        # Required ports of the existing operator stay bound. No task in the
        # frozen-weight graph reads or writes either of these tensors.
        grad_weight2 = grad_output.new_empty((1, 1, 1))
        grad_weight1 = grad_output.new_empty((1, 1, 1))
    kernel_parameters = (
        execution.dispatch,
        saved.dispatch_target_off,
        _native_source(grad_output),
        saved.dispatch_src_off,
        saved.dispatch_size,
        saved.activation,
        grad_weight2,
        saved.weight2,
        gradients.act_grad,
        saved.up_proj,
        gradients.swiglu_grad,
        saved.weight1,
        gradients.gate_dx,
        execution.grad_x,
        saved.combine_target_off,
        saved.combine_src_off,
        saved.combine_size,
        saved.dispatch,
        grad_weight1,
        saved.group_list,
    )
    skip_dump = weight_binding is not None and is_tensor_dump_active()
    if skip_dump:
        logging.getLogger(__name__).warning(
            "Skipping Tensor Dump for active HotReplica backward; disable expert placement to capture ordinary MegaMoE"
        )
    if skip_dump or not plan.bwd_diagnostics.requires_diagnostic_launch:
        runtime = plan.bwd_runtime_config_tensor if runtime_override is None else runtime_override
        record_plan_stream(plan, runtime, stream=stream)
        multicore_ops.mega_moe_grad(
            *kernel_parameters,
            plan.act_grad_tiling,
            plan.gate_grad_tiling,
            plan.w1_grad_tiling,
            plan.w2_grad_tiling,
            plan.swiglu_grad_tiling,
            execution.gmm_workspace,
            execution.swiglu_workspace,
            runtime,
            execution.event_counters,
            spec.rank_id,
            spec.ep_size,
            spec.num_experts,
            spec.hidden_size,
            getattr(spec, "plan_tokens", spec.local_num_tokens),
        )
        return

    with plan.bwd_diagnostics.launch(
        _diagnostic_parameters(plan, kernel_parameters, execution.gmm_workspace, (
            plan.act_grad_tiling, plan.gate_grad_tiling, plan.w1_grad_tiling,
            plan.w2_grad_tiling, plan.swiglu_grad_tiling)),
        direction="backward",
        event_counters=execution.event_counters,
        tags=_replica_trace_tags(plan, weight_binding),
    ) as diagnostic_call:
        runtime = _diagnostic_runtime(
            diagnostic_call.runtime_config_tensor, plan.bwd_runtime_config_tensor, runtime_override,
        )
        record_plan_stream(plan, runtime, stream=stream)
        multicore_ops.mega_moe_grad_with_diagnostic_buffer(
            *kernel_parameters,
            plan.act_grad_tiling,
            plan.gate_grad_tiling,
            plan.w1_grad_tiling,
            plan.w2_grad_tiling,
            plan.swiglu_grad_tiling,
            execution.gmm_workspace,
            execution.swiglu_workspace,
            runtime,
            diagnostic_call.event_counters,
            diagnostic_call.diagnostic_buffer,
            spec.rank_id,
            spec.ep_size,
            spec.num_experts,
            spec.hidden_size,
            getattr(spec, "plan_tokens", spec.local_num_tokens),
        )


def _native_source(tensor: torch.Tensor) -> torch.Tensor:
    """Keep a non-null ABI pointer and preserve empty symmetric source storage."""
    if tensor.shape[0] == 0:
        row_elements = tensor.shape[1]
        required_bytes = (tensor.storage_offset() + row_elements) * tensor.element_size()
        if tensor.untyped_storage().nbytes() >= required_bytes:
            # Pull derives remote addresses from this local symmetric base even on empty ranks.
            return tensor.as_strided((1, row_elements), (row_elements, 1))
        return tensor.new_empty((1, tensor.shape[1]))
    return tensor.contiguous()


# Torch declares variadic autograd hooks; concrete functions use operator-specific signatures.
def _validate_forward_probabilities(plan, permutation, topk_weights):
    """Check the selected probability placement before leasing a workspace."""
    spec = plan.spec
    if topk_weights is not None and permutation is None:
        raise ValueError("Integrated output unpermutation requires an input permutation.")
    if spec.apply_probs_before_fc2 and topk_weights is None:
        raise ValueError("Pre-FC2 weighting requires the original Top-K probabilities and permutation.")


class _MegaMoeFunction(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Autograd bridge for the in-place forward/backward custom ops."""

    @staticmethod
    # pylint: disable-next=arguments-differ
    def forward(
        ctx: Any,
        routed_tokens: Any,
        weight1: Any,
        weight2: Any,
        route: RouteMetadata,
        plan: MegaMoePlan,
        workspace: MegaMoeWorkspace,
        permutation: tuple[Any, Any, Any] | None,
        topk_weights: torch.Tensor | None,
        workspace_claimed: bool,
        weight_binding: Any = None,
        frozen_weights: tuple[torch.Tensor, ...] = (),
        replay_key: object | None = None,
    ) -> Any:
        """Launch the BF16 forward op and save owned backward inputs.

        Args:
            ctx: Autograd context for saved backward state.
            routed_tokens: Expert-major token rows.
            weight1: Local gate and up-projection weights.
            weight2: Local down-projection weights.
            route: Route offsets, sizes and group metadata.
            plan: Shape-specific forward and backward descriptors.
            workspace: Reusable directional execution buffers.
            permutation: Optional routed rows, expert IDs and inverse mapping
                when the first tensor argument contains original token rows.
            topk_weights: Optional Router weights for pull source-output gradients.
            workspace_claimed: Whether the caller owns the forward workspace lease.

        Returns:
            Owned token-major rows with integrated unpermutation, otherwise expert-major rows.
        """
        spec = plan.spec
        _validate_forward_probabilities(plan, permutation, topk_weights)
        metadata = route.for_kernel(spec.hidden_size)
        original_input = routed_tokens
        permutation_inputs = ()
        if permutation is not None:
            routed_tokens, _, unpermute_mapping = permutation
            if ctx.needs_input_grad[0] or topk_weights is not None:
                permutation_inputs = (unpermute_mapping,)
        ctx.source_rows = routed_tokens.shape[0]
        ctx.token_rows = ctx.source_rows // spec.top_k
        ctx.has_permutation = permutation is not None
        ctx.has_unpermute = topk_weights is not None
        if workspace_claimed:
            if not workspace.in_use:
                raise RuntimeError("MegaMoe forward requires the caller-held workspace lease.")
        else:
            if not spec.auto_tokens:
                workspace.ensure(spec, routed_tokens.dtype, routed_tokens.device)
            workspace.claim()
        execution = None
        ctx.weight_binding = weight_binding
        ctx.has_frozen_bank = bool(frozen_weights)
        owner_weights = weight1, weight2
        acquired = False
        launched = False
        try:
            if weight_binding is not None:
                weight1, weight2 = weight_binding.acquire(owner_weights)
                acquired = True
            # Dispatch and combine overwrite disjoint route ranges before consumers run.
            capacity = metadata.expert_capacity
            skip_first_save = ctx.has_unpermute and _skip_first_forward_save(spec, routed_tokens)
            ctx.replay_key = replay_key
            ctx.borrowed_replay = False
            execution = _prepare_forward_execution(
                workspace,
                plan,
                routed_tokens,
                capacity,
                skip_first_save=skip_first_save,
            )
            if spec.apply_probs_before_fc2:
                probs = topk_weights.float().contiguous()
                _stage_probabilities(workspace, unpermute_mapping, probs, spec)
                permutation_inputs += (probs,)
            bank = {"frozen_weights": frozen_weights} if frozen_weights else {}
            _launch_forward_kernel(
                plan,
                metadata,
                execution.source,
                weight1,
                weight2,
                execution, stream=workspace.lease_stream,
                weight_binding=weight_binding, **bank)
            launched = True
            owner = _UNPACKING_JOINT.get()
            borrow = (owner is not None and replay_key is not None and owner.replay_key is replay_key
                      and owner.workspace is workspace and not skip_first_save
                      and _checkpoint_storage_supported(spec, routed_tokens))
            if borrow:
                workspace.reserve_replay(replay_key)
                owner.borrowed_replay = True
            return _save_forward_state(
                ctx, plan, workspace, execution, owner_weights, metadata, permutation_inputs, topk_weights,
                original_input=original_input, skip_first_save=skip_first_save, borrow_replay=borrow,
                frozen_weights=frozen_weights,
            )
        finally:
            if acquired:
                if not launched and weight_binding.fused:
                    weight_binding.pool.pipeline.invalidate()
                weight_binding.release()
            if not workspace_claimed:
                workspace.release(stream=workspace.lease_stream)

    @staticmethod
    # pylint: disable-next=arguments-differ
    def backward(ctx: Any, grad_output: Any) -> tuple[Any, ...]:
        """Launch the BF16 backward op into zero-safe gradient buffers.

        Args:
            ctx: Autograd context populated by ``forward``.
            grad_output: Expert-major output gradient rows.

        Returns:
            Gradients aligned with the differentiable forward inputs.
        """
        workspace = ctx.workspace
        try:
            # A matching route record identifies replay even without the first-forward pack hook.
            borrow = ctx.replay_key is not None and _single_backward()
            token = _UNPACKING_JOINT.set(ctx) if borrow else None
            try:
                # Unpacking may synchronously enter the matching non-reentrant replay.
                saved_tensors = ctx.saved_tensors
            finally:
                if token is not None:
                    _UNPACKING_JOINT.reset(token)
            ctx.maybe_clear_saved_tensors()
            saved, permutation_inputs = _saved_backward_state(saved_tensors)
            del saved_tensors
            dx, dw1, dw2, dp = _backward_with_state(ctx, grad_output, saved, permutation_inputs)
        finally:
            if ctx.borrowed_replay:
                workspace.cancel_replay(ctx.replay_key)
                ctx.borrowed_replay = False
        _release_completed_graph(ctx, workspace)
        if ctx.weight_binding is not None:
            ctx.weight_binding.release_graph(ctx)
        gradients = (dx, dw1, dw2, None, None, None, None, dp, None, None, None, None)
        return gradients[:len(ctx.needs_input_grad)]


def _backward_with_state(ctx, grad_output, saved, permutation_inputs):
    """Run the native gradient launch for eager and explicit graph state."""
    plan = ctx.plan
    workspace = ctx.workspace
    frozen_weights = ()
    if getattr(ctx, "has_frozen_bank", False) is True:
        frozen_weights, permutation_inputs = permutation_inputs[-2:], permutation_inputs[:-2]
    if getattr(ctx, "borrowed_replay", False) is True:
        workspace.claim(replay_owner=ctx.replay_key)
    else:
        workspace.claim()
    binding = ctx.weight_binding
    owner_weights = saved.weight1, saved.weight2
    acquired = False
    try:
        if binding is not None:
            operands = binding.acquire(owner_weights, backward=True)
            acquired = True
            saved = replace(saved, weight1=operands[0], weight2=operands[1])
        if getattr(plan.spec, "activation_policy", DEFAULT_ACTIVATION_POLICY).enabled:
            saved, permutation_inputs = _restore_activations(ctx, saved, permutation_inputs, grad_output)
        if saved.up_proj is None:
            saved = replace(saved, up_proj=_recompute_gmm1(plan, saved, workspace))
        source, grad_topk_weights = _stage_backward_source(ctx, grad_output, permutation_inputs, saved)
        saved_probabilities = permutation_inputs[-1] if plan.spec.apply_probs_before_fc2 else None
        permutation_inputs = permutation_inputs[:1]
        fused_owner_weights = owner_weights if acquired and binding.fused else None
        execution = _prepare_backward_execution(
            workspace,
            plan,
            saved,
            grad_output,
            owner_weights=fused_owner_weights,
            reusable_swiglu_grad=saved.up_proj if _can_reuse_saved_up_proj(ctx, saved, grad_output) else None,
        )
        grad_weight1 = execution.intermediates.grad_weight1
        grad_weight2 = execution.intermediates.grad_weight2
        override = None
        if fused_owner_weights is not None or frozen_weights:
            runtime = plan.bwd_runtime_config_tensor
            if fused_owner_weights is not None:
                weight_grads = (grad_weight1, grad_weight2) if grad_weight1 is not None else None
                override = binding.runtime(runtime, weight_grads)
            if frozen_weights:
                override = _with_frozen_bank(runtime, override, frozen_weights, workspace.lease_stream)
        _launch_backward_kernel(
            plan,
            saved,
            source,
            execution, stream=workspace.lease_stream,
            weight_binding=binding,
            runtime_override=override,
        )
        if plan.spec.apply_probs_before_fc2 and ctx.needs_input_grad[7]:
            grad_topk_weights = (
                workspace.probabilities(plan.spec).slice(ctx.source_rows, gradient=True).index_select(
                0, permutation_inputs[0]).reshape_as(saved_probabilities).to(ctx.topk_dtype)
                if ctx.source_rows else saved_probabilities.new_empty(
                    saved_probabilities.shape, dtype=ctx.topk_dtype))
        # Release ordinary scratch before allocating the owned token gradient;
        # SHMEM remains leased until the current-stream work is recorded.
        if binding is not None and grad_weight1 is not None:
            binding.record_gradient_return()
        if grad_weight1 is not None and os.environ.get("HP_MEGA_MOE_CAPTURE_DW") == "1":
            global _CAPTURED_WEIGHT_GRADS  # pylint: disable=global-statement
            _CAPTURED_WEIGHT_GRADS = (grad_weight1.detach().clone(),
                                      grad_weight2.detach().clone())
        grad_x = execution.grad_x
        del execution
        grad_input = _restore_input_gradient(ctx, grad_x, permutation_inputs)
        return grad_input, grad_weight1, grad_weight2, grad_topk_weights
    finally:
        if acquired:
            binding.release()
        workspace.release(stream=workspace.lease_stream)


class _CheckpointedMegaMoeFunction(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Bind a retained forward to the same BF16 backward used for ordinary calls."""

    @staticmethod
    # pylint: disable-next=arguments-differ
    def forward(
        ctx: Any, flat: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, metadata: RouteMetadata,
        plan: MegaMoePlan, workspace: MegaMoeWorkspace, activation: tuple[Any, ...], probs: torch.Tensor,
        weight_binding: Any,
    ) -> torch.Tensor:
        """Restore the saved output and capture the current owner weights."""
        output, dispatch, up, act, mapping, reservation = activation
        ctx.source_rows = mapping.numel()
        ctx.token_rows = flat.shape[0]
        ctx.has_permutation = ctx.has_unpermute = True
        ctx.topk_dtype = probs.dtype
        ctx.activation_reservation = reservation
        ctx.replay_key = None
        ctx.borrowed_replay = False
        ctx.weight_binding = weight_binding
        ctx.plan = plan
        ctx.workspace = workspace
        metadata = metadata.for_kernel(plan.spec.hidden_size)
        w1 = _native_weight_operand(w1, plan)
        w2 = _native_weight_operand(w2, plan)
        ctx.save_for_backward(
            dispatch, up, act, w1, w2, *_backward_route_tensors(metadata), mapping, probs.float().contiguous(),
        )
        workspace.track_graph(ctx)
        if weight_binding is not None:
            weight_binding.track_graph(ctx)
        return output

    backward = staticmethod(_MegaMoeFunction.backward)


def execute_mega_moe(
    routed_tokens: Any,
    weight1: Any,
    weight2: Any,
    route: RouteMetadata,
    plan: MegaMoePlan,
    workspace: MegaMoeWorkspace,
) -> Any:
    """Execute expert-major rows through the differentiable BF16 kernels.

    Args:
        routed_tokens: Expert-major token rows.
        weight1: Local gate and up-projection weights in the plan-selected layout.
        weight2: Local down-projection weights in the plan-selected layout.
        route: Route offsets, sizes and group metadata.
        plan: Shape-specific forward and backward descriptors.
        workspace: Reusable directional execution buffers.

    Returns:
        Expert-major output rows with independent storage.
    """
    # Input-output weight views are materialized outside Function.forward so
    # gradients reach the caller's original weights. Output-input storage is native.
    return _MegaMoeFunction.apply(
        routed_tokens,
        _native_weight_operand(weight1, plan),
        _native_weight_operand(weight2, plan),
        route,
        plan,
        workspace,
        None,
        None,
        False,
    )


def execute_mega_moe_with_permutation(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    route: PreparedTopKRoute,
    plan: MegaMoePlan,
    workspace: MegaMoeWorkspace,
    *,
    topk_weights: torch.Tensor | None = None,
    workspace_claimed: bool = False,
    weight_binding: Any = None,
    frozen_weights: tuple[torch.Tensor, ...] = (),
) -> torch.Tensor:
    """Include input permutation backward within the workspace lease.

    Args:
        hidden_states: Original flattened token rows.
        topk_ids: Expert IDs used to prepare the routed rows.
        weight1: Local gate and up-projection weights in the plan-selected layout.
        weight2: Local down-projection weights in the plan-selected layout.
        route: Rows and metadata prepared without recording autograd operations.
        plan: Shape-specific native descriptors.
        workspace: Reusable communication buffers.
        topk_weights: Optional Router probabilities for integrated output unpermutation.
        workspace_claimed: Borrow a caller-held forward lease without releasing it.
            Backward always acquires its own lease on the original workspace.

    Returns:
        Owned expert-major rows, or token-major rows when topk_weights is provided,
        differentiable with respect to input tokens, expert weights and Router probabilities.
    """
    replay_key = None
    if (frozen_weights and plan.spec.joint_replay_buffers and topk_weights is not None
            and route.checkpoint_record is not None):
        replay_key = route.checkpoint_record.replay_key
    return _MegaMoeFunction.apply(
        hidden_states,
        _native_weight_operand(weight1, plan),
        _native_weight_operand(weight2, plan),
        route.metadata,
        plan,
        workspace,
        (route.routed_tokens, topk_ids, route.unpermute_mapping),
        topk_weights,
        workspace_claimed,
        weight_binding,
        frozen_weights,
        replay_key,
    )


def _finish_no_grad_output(
    execution: _ForwardExecution, route: PreparedTopKRoute, plan: MegaMoePlan,
    topk_weights: torch.Tensor, save_activation: Any,
) -> torch.Tensor:
    """Unpermute no-grad output and optionally retain checkpoint activations."""
    rows = route.routed_tokens.shape[0]
    if plan.spec.apply_probs_before_fc2:
        output = (_restore_unweighted_output(execution.combine[:rows], route.unpermute_mapping, plan.spec.top_k)
                  if rows else route.routed_tokens.new_empty((0, plan.spec.hidden_size)))
        if save_activation is not None:
            parts = execution.intermediates
            dispatch = execution.dispatch
            if plan.spec.dispatch_mode == "push":
                # Push's dispatch aliases the leased symmetric receive buffer.
                parts.down_proj.copy_(dispatch[:route.metadata.expert_capacity])
                dispatch = parts.down_proj
            save_activation(output, dispatch, parts.up_proj, parts.activation, route.unpermute_mapping)
        return output
    if not rows:
        return route.routed_tokens.new_empty((0, plan.spec.hidden_size))
    return restore_topk_output(execution.combine[:rows], route.unpermute_mapping, topk_weights)


def _claim_no_grad_workspace(plan: MegaMoePlan, route: PreparedTopKRoute, workspace: MegaMoeWorkspace,
                             workspace_claimed: bool) -> None:
    """Validate or acquire the forward workspace lease for no-autograd execution."""
    if workspace_claimed:
        if not workspace.in_use:
            raise RuntimeError("Inference requires the caller-held workspace lease")
        return
    if not plan.spec.auto_tokens:
        workspace.ensure(plan.spec, route.routed_tokens.dtype, route.routed_tokens.device)
    workspace.claim()


def _execute_mega_moe_without_autograd(
    topk_weights: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    route: PreparedTopKRoute,
    plan: MegaMoePlan,
    workspace: MegaMoeWorkspace,
    *, workspace_claimed: bool = False, weight_binding: Any = None, save_activation=None,
) -> torch.Tensor:
    """Restore owned token outputs before releasing inference-only scratch.

    Initial reentrant-checkpoint forwards need neither a backward dispatch copy
    nor an owned expert-major intermediate. Consume both SHMEM views on their
    leased stream; only the unpermuted, independently owned output escapes.
    """
    if torch.is_grad_enabled():
        raise RuntimeError("The no-autograd path requires a no_grad context")
    _claim_no_grad_workspace(plan, route, workspace, workspace_claimed)
    acquired = False
    launched = False
    try:
        # The fused descriptor still reads owner storage after acquire returns
        # guest bank views. Retain any contiguous copies through the launch.
        owner_weights = _native_weight_operand(weight1, plan), _native_weight_operand(weight2, plan)
        weight1, weight2 = owner_weights
        if weight_binding is not None:
            weight1, weight2 = weight_binding.acquire(owner_weights)
            acquired = True
        execution = _prepare_forward_execution(
            workspace, plan, route.routed_tokens, route.metadata.expert_capacity)
        if plan.spec.apply_probs_before_fc2:
            _stage_probabilities(workspace, route.unpermute_mapping, topk_weights.float().contiguous(), plan.spec)
        _launch_forward_kernel(
            plan, route.metadata.for_kernel(plan.spec.hidden_size), execution.source, weight1,
            weight2, execution, stream=workspace.lease_stream,
            weight_binding=weight_binding)
        launched = True
        if acquired and route.checkpoint_record is not None and weight_binding.fused:
            # This stream has consumed the guest operands, including both
            # projection-ready events, so their prefix can now be captured.
            weight_binding.save_snapshot((weight1, weight2))
        return _finish_no_grad_output(execution, route, plan, topk_weights, save_activation)
    finally:
        if acquired:
            if not launched and weight_binding.fused:
                weight_binding.pool.pipeline.invalidate()
            weight_binding.release()
        if not workspace_claimed:
            workspace.release(stream=workspace.lease_stream)
