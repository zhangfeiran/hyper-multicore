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
"""Build the static graph and tiling plan for managed MegaMoe execution."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from hyper_multicore.diagnostics import MegaKernelDiagnostics, prepare_mega_kernel_diagnostics
from hyper_multicore.modules.mega_moe.backends.bf16.backward.gen_runtime_data import (
    build_config_for_rank as build_backward_config,
)
from hyper_multicore.modules.mega_moe.backends.bf16.backward.graph import (
    build_backward_graph,
)
from hyper_multicore.modules.mega_moe.backends.bf16.backward.storage import can_reuse_backward_dispatch
from hyper_multicore.modules.mega_moe.backends.bf16.backward.tiling_tables import (
    get_act_grad_tiling_bytes,
    get_gate_grad_tiling_bytes,
    get_w1_grad_tiling_bytes,
    get_w2_grad_tiling_bytes,
)
from hyper_multicore.modules.mega_moe.backends.bf16.forward.gen_runtime_data import (
    build_config_for_rank as build_forward_config,
)
from hyper_multicore.modules.mega_moe.backends.bf16.forward.graph import (
    build_forward_graph,
)
from hyper_multicore.modules.mega_moe.backends.bf16.forward.tiling_tables import (
    get_down_proj_tiling_bytes,
    get_up_proj_tiling_bytes,
)
from hyper_multicore.modules.mega_moe.schedule import configure_expert_queues
from hyper_multicore.scheduler.config import (
    EVENT_INVALID_ID,
    FAST_DEPENDENCY_POLL_INTERVAL_US,
    RuntimeConfigC,
    TaskSplitValue,
    validate_runtime_config,
)
from hyper_multicore.scheduler.graph import ComputeGraph
from hyper_multicore.scheduler.runtime import allocate_runtime_config, serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import install_strided_worker_queues
from hyper_multicore.tasks.gmm import GroupedMatmulTaskMode

from ...diagnostics import REPLICA_TRACE_STAGES, _mega_moe_owner_options, _adapt_mega_moe_diagnostic_graph
from ...probability import (
    PROBABILITY_POSITION_FORWARD, PROBABILITY_POSITION_BACKWARD,
)

from ...schedule_policy import (
    MegaMoeSchedulePolicy, compact_graph,
)
from ...replay import build_stage_replay, replay_stages
from ...spec import MegaMoeSpec, _COMMUNICATION_SPLIT, _align_capacity
from ...task_dump import attach_view_resolver
from .activation import prepare_activation_tiling


@dataclass(frozen=True)
class MegaMoePlan:
    """Rank-local schedules and tiling tensors for forward and backward."""

    spec: MegaMoeSpec
    forward_graph: ComputeGraph
    fwd_diagnostics: MegaKernelDiagnostics
    event_counter_bytes: int
    up_proj_tiling: Any
    swiglu_tiling: Any
    down_proj_tiling: Any
    backward_graph: ComputeGraph
    bwd_diagnostics: MegaKernelDiagnostics
    act_grad_tiling: Any
    gate_grad_tiling: Any
    w1_grad_tiling: Any
    w2_grad_tiling: Any
    swiglu_grad_tiling: Any
    reuse_backward_dispatch: bool = False
    weight_grad_dtype: torch.dtype | None = None
    weight_gradients: bool = True
    gmm1_recompute_config: torch.Tensor | None = None
    gmm2_recompute_config: torch.Tensor | None = None
    replay_configs: dict = field(default_factory=dict, repr=False, compare=False)
    _recorded_streams: set = field(default_factory=set, repr=False, compare=False)

    @property
    def fwd_runtime_config_tensor(self) -> Any:
        """Return the original ordinary forward RuntimeConfig."""
        return self.fwd_diagnostics.runtime_config_tensor

    @property
    def bwd_runtime_config_tensor(self) -> Any:
        """Return the original ordinary backward RuntimeConfig."""
        return self.bwd_diagnostics.runtime_config_tensor


    def record_stream(self, runtime_config_tensor: Any, *, stream: Any = None) -> None:
        """Register immutable plan storage once per stream, preserving allocator lifetime."""
        if not isinstance(runtime_config_tensor, torch.Tensor) or runtime_config_tensor.device.type != "npu":
            return
        if stream is None:
            stream = torch.npu.current_stream(runtime_config_tensor.device)
        # Reading npu_stream can drain the PTA queue while Python holds the GIL.
        key = (runtime_config_tensor.device, stream.stream_id)
        if key not in self._recorded_streams:
            tensors = [value for value in vars(self).values() if isinstance(value, torch.Tensor)]
            tensors.extend((self.fwd_runtime_config_tensor, self.bwd_runtime_config_tensor,
                            self.gmm1_recompute_config, self.gmm2_recompute_config))
            for tensor in tensors:
                if isinstance(tensor, torch.Tensor) and tensor.device.type == "npu":
                    tensor.record_stream(stream)
            self._recorded_streams.add(key)
        if (runtime_config_tensor is not self.fwd_runtime_config_tensor
                and runtime_config_tensor is not self.bwd_runtime_config_tensor
                and runtime_config_tensor is not self.gmm1_recompute_config
                and runtime_config_tensor is not self.gmm2_recompute_config):
            # Diagnostic buffers are per invocation and cannot share the ordinary cache.
            runtime_config_tensor.record_stream(stream)


# Keep the existing free-function call sites without another Python wrapper call.
record_plan_stream = MegaMoePlan.record_stream


def _tensor_from_bytes(data: bytes, device: Any) -> torch.Tensor:
    """Copy serialized runtime data into a device uint8 tensor."""
    array = np.frombuffer(bytearray(data), dtype=np.uint8).copy()
    return torch.from_numpy(array).to(device=device, dtype=torch.uint8)


def _build_task_values(spec: MegaMoeSpec) -> TaskSplitValue:
    """Translate rank-local token shape into scheduler task coordinates.

    Args:
        spec: Validated local-token and expert topology specification.

    Returns:
        Scheduler values whose single partition is the rank-local input.
    """
    return TaskSplitValue(
        tp=1,
        ep=spec.ep_size,
        seq_size=spec.plan_tokens,
        all_expert_num=spec.num_experts,
        top_k=spec.top_k,
        dispatch_mode=spec.dispatch_mode,
    )


def _uses_explicit_queues(spec: MegaMoeSpec) -> bool:
    """Validate the device-specific queue and lowering contract."""
    explicit_queues = spec.architecture == 3510
    if explicit_queues and (spec.batch_experts or spec.nominal_schedule or spec.lowering == "compact"):
        raise ValueError("arch35 requires dense per-expert lowering")
    if not explicit_queues and spec.schedule_policy != "auto":
        raise ValueError("Named MegaMoE schedule policies require arch35")
    return explicit_queues


def _communication_splits(spec: MegaMoeSpec, explicit_queues: bool) -> tuple[int, int]:
    """Resolve the default communication splits for large arch35 Pull routes."""
    dispatch_split, combine_split = spec.dispatch_split, spec.combine_split
    if (explicit_queues and spec.auto_tokens and spec.lowering == "auto"
            and spec.dispatch_mode == "pull" and spec.transport_engine == "mte"):
        # Coarsen default descriptors when EP already supplies communication
        # concurrency. Keep at least four fragments at large source lengths.
        fragments = max(4, 2 * spec.num_cube_cores // spec.ep_size)
        rows = (spec.plan_tokens + fragments - 1) // fragments
        split = min(_align_capacity(rows), 8 * _COMMUNICATION_SPLIT)
        if dispatch_split == _COMMUNICATION_SPLIT:
            dispatch_split = split
        if combine_split == _COMMUNICATION_SPLIT:
            combine_split = split
    return dispatch_split, combine_split


def _build_runtime_artifacts(
    spec: MegaMoeSpec, weight_grad_dtype: torch.dtype | None = None, *,
    replica_pipeline: bool = False, reserve_merge_workers: bool = False, weight_gradients: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """Build forward/backward graphs and their serialized RuntimeConfig objects."""
    explicit_queues = _uses_explicit_queues(spec)
    task_values = _build_task_values(spec)
    dispatch_split, combine_split = _communication_splits(spec, explicit_queues)
    forward_graph = build_forward_graph(
        task_values,
        dispatch_sv=dispatch_split,
        swiglu_sv=spec.swiglu_split,
        combine_sv=combine_split,
        hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size,
        num_cube_cores=spec.num_cube_cores,
        activation_parameters=spec.activation_parameters,
        apply_probs_before_fc2=spec.apply_probs_before_fc2,
        expert_weight_layout=spec.expert_weight_layout,
    )
    compact_dispatch = spec.dispatch_mode == "push" or spec.compact_pull
    compact = (not explicit_queues and spec.lowering != "dense" and compact_dispatch
               and spec.intermediate_size < 2048
               and compact_graph(forward_graph, task_values, 2 * spec.num_cube_cores, spec.nominal_schedule))
    if not compact and (spec.lowering == "compact" or spec.nominal_schedule):
        raise ValueError("The requested compact lowering is unavailable for this MegaMoE configuration")
    forward_graph.propagate_splits(task_values)
    attach_view_resolver(forward_graph)
    forward_data = build_forward_config(
        forward_graph,
        task_values,
        spec.rank_id,
        spec.num_cube_cores,
    )
    backward_graph = build_backward_graph(
        task_values,
        dispatch_sv=dispatch_split,
        swiglu_sv=spec.swiglu_split,
        combine_sv=combine_split,
        hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size,
        num_cube_cores=spec.num_cube_cores,
        activation_parameters=spec.activation_parameters,
        apply_probs_before_fc2=spec.apply_probs_before_fc2,
        expert_weight_layout=spec.expert_weight_layout,
        weight_gradients=weight_gradients,
    )
    if weight_gradients and weight_grad_dtype == torch.float32:
        for name in ("w1_grad", "w2_grad"):
            backward_graph.get_op(name).outputs[0].dtype_size = 4
    if compact:
        compact_graph(backward_graph, task_values, 2 * spec.num_cube_cores, spec.nominal_schedule)
    backward_graph.propagate_splits(task_values)
    attach_view_resolver(backward_graph)
    backward_data = build_backward_config(
        backward_graph,
        task_values,
        spec.rank_id,
        spec.num_cube_cores,
    )
    if explicit_queues:
        forward_data = configure_expert_queues(
            forward_data, forward_graph, spec, forward=True)
        backward_data = configure_expert_queues(
            backward_data, backward_graph, spec, forward=False)
    else:
        _schedule_arch22(
            spec, task_values, forward_graph, forward_data, backward_graph, backward_data,
            compact=compact, replica_pipeline=replica_pipeline, reserve_merge_workers=reserve_merge_workers,
        )
    return forward_graph, forward_data, backward_graph, backward_data


def _schedule_frozen_bank(forward, backward, cubes, home):
    """Keep per-expert GMMs and remove the frozen bank's dW producers."""
    for task_id in forward.cube_task_indices[:forward.task_index_num[0]]:
        forward.all_tasks[task_id].extra_value_1 = GroupedMatmulTaskMode.SINGLE_GROUP
    active = []
    for task_id in backward.cube_task_indices[:backward.task_index_num[0]]:
        task = backward.all_tasks[task_id]
        expert = task.task_index // cubes
        if home <= expert < 2 * home and task.outputs[0].input_position in (6, 18):
            event = task.trigger_event
            if event:
                backward.all_event_num_triggers[event] -= 1
            continue
        task.extra_value_1 = GroupedMatmulTaskMode.SINGLE_GROUP
        active.append(task_id)
    backward.cube_task_indices[:len(active)] = active
    backward.task_index_num[0] = len(active)
    if backward.queue_layout:
        for lane in range(cubes):
            backward.worker_queues[lane].end = len(active)


def _schedule_arch22(
    spec, task_values, forward_graph, forward_data, backward_graph, backward_data, *,
    compact, replica_pipeline, reserve_merge_workers,
) -> None:
    """Configure dependency lookahead, projection waves and replica consumers."""
    if not compact and spec.ready_depth not in (None, 0):
        raise ValueError("Ready lookahead on arch22 requires compact lowering")
    policy = MegaMoeSchedulePolicy(
        vector_ready_queue=bool(compact),
        vector_ready_depth=256 if spec.ready_depth is None else spec.ready_depth,
        pipeline_vector=bool(compact) and not spec.batch_experts,
        pipeline_cube=bool(compact) and not spec.batch_experts,
        batch_experts=spec.batch_experts,
        dependency_poll_interval=FAST_DEPENDENCY_POLL_INTERVAL_US,
    )
    # Complete backward projection waves in builder order for replica gradient returns.
    backward_policy = replace(policy, pipeline_cube=False) if replica_pipeline else policy
    for graph, config, schedule, forward in (
        (forward_graph, forward_data, policy, True), (backward_graph, backward_data, backward_policy, False),
    ):
        schedule.apply(config, graph, task_values, spec.num_cube_cores, forward=forward)
        if replica_pipeline and not schedule.pipeline_cube:
            for task_id in config.cube_task_indices[:config.task_index_num[0]]:
                config.all_tasks[task_id].extra_value_1 = GroupedMatmulTaskMode.SINGLE_GROUP
    if compact and reserve_merge_workers:
        end = backward_data.task_index_num[1]
        for worker, queue in enumerate(backward_data.worker_queues[spec.num_cube_cores:]):
            queue.begin = min(worker // 2, end) if worker % 2 else end
            queue.stride = spec.num_cube_cores


def _prepare_diagnostics(
    spec: MegaMoeSpec,
    forward_graph: ComputeGraph,
    forward_config: Any,
    backward_graph: ComputeGraph,
    backward_config: Any,
    device: Any,
    *,
    replica_pipeline: bool,
) -> tuple[MegaKernelDiagnostics, MegaKernelDiagnostics]:
    """Bind forward/backward plans to the public diagnostics integration API."""
    topology = _build_task_values(spec)
    topology.rank_id = spec.rank_id
    options = {
        "kernel_name": "mega_moe",
        "graph_adapter": _adapt_mega_moe_diagnostic_graph,
        "device": device,
        "rank": dist.get_rank() if dist.is_initialized() else spec.rank_id,
        **_mega_moe_owner_options(topology, num_cube_cores=spec.num_cube_cores),
    }
    backward_options = {}
    if replica_pipeline:
        options.update(profile_extra_stages=REPLICA_TRACE_STAGES, profile_extra_aic_records_per_task=1)
        # Per projection: reduce, longest ready wait, drain, publish and at
        # most one ACK wait per guest. The physical width bounds guest slots.
        backward_options["profile_extra_aiv_records_per_worker"] = 2 * (4 + spec.local_experts)
    return (
        prepare_mega_kernel_diagnostics(
            forward_graph, forward_config,
            parameter_count=PROBABILITY_POSITION_FORWARD + 1 if spec.apply_probs_before_fc2 else 16, **options),
        prepare_mega_kernel_diagnostics(
            backward_graph, backward_config,
            parameter_count=PROBABILITY_POSITION_BACKWARD + 1 if spec.apply_probs_before_fc2 else 20,
            **options, **backward_options),
    )


def _build_projection_recompute_config(
    spec: MegaMoeSpec, graph: ComputeGraph, forward: RuntimeConfigC, *, down: bool = False,
) -> RuntimeConfigC:
    """Replay one projection and retain Combine when the source rank needs the output."""
    projection = graph.get_op("down_proj" if down else "up_proj")
    cubes = [index for index in forward.cube_task_indices[:forward.task_index_num[0]]
             if forward.all_tasks[index].tiling_data_position == projection.tiling_position]
    vectors = []
    if down:
        # Combine is the final forward stage. Keep its original queue order and terminal task.
        combine_start = forward.task_num - graph.get_op("combine").task_num
        vectors = [index for index in forward.vector_task_indices[:forward.task_index_num[1]]
                   if index >= combine_start]

    config = allocate_runtime_config(len(cubes) + len(vectors), forward.event_capacity,
                                     spec.local_experts, forward.num_workers)
    config.dynamic_data = forward.dynamic_data
    config.task_validator = graph.task_validator
    config.atomic_add_values[0] = 1
    config.task_num = len(cubes) + len(vectors)
    config.task_index_num[0] = len(cubes)
    config.task_index_num[1] = len(vectors)
    for index, original in enumerate(cubes):
        config.all_tasks[index] = forward.all_tasks[original]
        task = config.all_tasks[index]
        # Port 2 is read-only in the native forward ABI. The saved input is owned by autograd.
        task.inputs[0].input_position = 2
        task.dependent_event = EVENT_INVALID_ID
        if task.extra_value_1 == GroupedMatmulTaskMode.BATCHED:
            task.extra_value_1 = GroupedMatmulTaskMode.BATCHED_READY
        config.cube_task_indices[index] = index
    if down:
        # The peers still publish into symmetric storage. Keep the original entry and Combine credits.
        config.ready_event = forward.ready_event
        config.all_event_num_triggers[:] = forward.all_event_num_triggers[:]
        for index, original in enumerate(vectors):
            destination = len(cubes) + index
            config.all_tasks[destination] = forward.all_tasks[original]
            config.vector_task_indices[index] = destination
        if forward.queue_layout:
            config = install_strided_worker_queues(
                config, vector_ready_depth=forward.worker_queues[spec.num_cube_cores].ready_depth,
            )
    validate_runtime_config(config, _build_task_values(spec), spec.num_cube_cores)
    return config


def build_mega_moe_plan(
    spec: MegaMoeSpec, device: Any, *, weight_grad_dtype: torch.dtype | None = None,
    replica_pipeline: bool = False, reserve_merge_workers: bool = False, weight_gradients: bool = True,
    frozen_home_experts: int = 0,
) -> MegaMoePlan:
    """Build trimmed dense forward/backward runtime images without fusion slots.

    Args:
        spec: Validated local-token and expert topology specification.
        device: NPU device receiving serialized descriptors and tiling tensors.
        weight_grad_dtype: Keep partial expert weight gradients in FP32.
        replica_pipeline: Use one GMM group per split weight destination.
        reserve_merge_workers: Give the even AIV lanes to owner gradient consumers.

    Returns:
        Rank-local forward and backward runtime resources.
    """
    if weight_grad_dtype not in (None, torch.float32):
        raise ValueError("Partial expert gradients support only the native dtype or FP32")
    if replica_pipeline and (spec.architecture != 2201 or spec.batch_experts):
        raise ValueError("BF16 replica pipeline requires per-expert GMMs")
    if reserve_merge_workers and not (replica_pipeline and weight_gradients):
        raise ValueError("A3 replica merge workers require a split-weight plan with weight gradients")
    forward_graph, forward_config, backward_graph, backward_config = _build_runtime_artifacts(
        spec, weight_grad_dtype, replica_pipeline=replica_pipeline, reserve_merge_workers=reserve_merge_workers,
        weight_gradients=weight_gradients)
    if frozen_home_experts:
        if (spec.architecture != 2201 or spec.batch_experts or spec.dispatch_mode != "push"
                or not 0 < 2 * frozen_home_experts <= spec.local_experts):
            raise ValueError("Frozen expert banks require A3 Push and per-expert GMMs")
        _schedule_frozen_bank(forward_config, backward_config, spec.num_cube_cores, frozen_home_experts)
    fwd_diagnostics, bwd_diagnostics = _prepare_diagnostics(
        spec, forward_graph, forward_config, backward_graph, backward_config, device, replica_pipeline=replica_pipeline,
    )
    gmm_options = {
        "hidden_size": spec.hidden_size,
        "intermediate_size": spec.intermediate_size,
        "num_groups": (1 if replica_pipeline or frozen_home_experts or (
                       not spec.batch_experts and hasattr(forward_graph.get_op("dispatch"), "compact_lanes"))
                       else spec.local_experts),
        "num_cube_cores": spec.num_cube_cores,
    }
    gmm1_recompute_config = gmm2_recompute_config = None
    if spec.architecture == 2201 and spec.dispatch_mode == "push":
        if spec.recompute_gmm1:
            replay = _build_projection_recompute_config(spec, forward_graph, forward_config)
            gmm1_recompute_config = _tensor_from_bytes(serialize_runtime_config(replay), device)
        if spec.recompute_gmm2 and not spec.apply_probs_before_fc2:
            replay = _build_projection_recompute_config(spec, forward_graph, forward_config, down=True)
            gmm2_recompute_config = _tensor_from_bytes(serialize_runtime_config(replay), device)
    act_grad_tiling = _tensor_from_bytes(
        get_act_grad_tiling_bytes(backward_graph.get_op("act_grad").split_value, **gmm_options), device)
    # The existing native ABI requires tiling tensors for both dW slots.
    # The input-gradient graph has no task that dereferences those slots.
    w1_grad_tiling = w2_grad_tiling = act_grad_tiling
    if weight_gradients:
        w1_grad_tiling = _tensor_from_bytes(
            get_w1_grad_tiling_bytes(backward_graph.get_op("w1_grad").split_value,
                                    expert_weight_layout=spec.expert_weight_layout, **gmm_options), device)
        w2_grad_tiling = _tensor_from_bytes(
            get_w2_grad_tiling_bytes(backward_graph.get_op("w2_grad").split_value,
                                    expert_weight_layout=spec.expert_weight_layout, **gmm_options), device)
    return MegaMoePlan(
        gmm1_recompute_config=gmm1_recompute_config,
        gmm2_recompute_config=gmm2_recompute_config,
        spec=spec,
        event_counter_bytes=forward_config.event_capacity * 4,
        replay_configs={
            stage: _tensor_from_bytes(serialize_runtime_config(
                build_stage_replay(spec, forward_graph, forward_config, stage, nodes)), device)
            for stage, nodes in replay_stages(spec).items()
        },
        weight_grad_dtype=weight_grad_dtype,
        weight_gradients=weight_gradients,
        reuse_backward_dispatch=weight_gradients and can_reuse_backward_dispatch(
            backward_config, spec.local_experts, spec.num_cube_cores,
        ),
        forward_graph=forward_graph,
        fwd_diagnostics=fwd_diagnostics,
        up_proj_tiling=_tensor_from_bytes(
            get_up_proj_tiling_bytes(forward_graph.get_op("up_proj").split_value, **gmm_options),
            device,
        ),
        swiglu_tiling=_tensor_from_bytes(
            prepare_activation_tiling(
                spec.activation_parameters, intermediate_size=spec.intermediate_size,
                num_cube_cores=spec.num_cube_cores,
                backward=False, rows_per_task=forward_graph.get_op("activation").split_value,
            ),
            device,
        ),
        down_proj_tiling=_tensor_from_bytes(
            get_down_proj_tiling_bytes(forward_graph.get_op("down_proj").split_value, **gmm_options),
            device,
        ),
        backward_graph=backward_graph,
        bwd_diagnostics=bwd_diagnostics,
        act_grad_tiling=act_grad_tiling,
        gate_grad_tiling=_tensor_from_bytes(
            get_gate_grad_tiling_bytes(backward_graph.get_op("gate_grad").split_value, **gmm_options),
            device,
        ),
        w1_grad_tiling=w1_grad_tiling,
        w2_grad_tiling=w2_grad_tiling,
        swiglu_grad_tiling=_tensor_from_bytes(
            prepare_activation_tiling(
                spec.activation_parameters, intermediate_size=spec.intermediate_size,
                num_cube_cores=spec.num_cube_cores,
                backward=True, rows_per_task=backward_graph.get_op("activation").split_value,
            ),
            device,
        ),
    )
