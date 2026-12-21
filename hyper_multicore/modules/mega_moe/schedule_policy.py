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
"""MegaMoE descriptor compaction, batching and dependency-preserving queue order."""
import math
from collections import Counter, defaultdict

from typing import Any
from dataclasses import dataclass, replace

from hyper_multicore.tasks.gmm import GroupedMatmulTaskMode
from hyper_multicore.scheduler.config import RuntimeConfigC, TaskSplitValue, TaskType
from hyper_multicore.tasks.activation import ACTIVATION_TASK_TYPES
from hyper_multicore.scheduler.graph import ComputeGraph, OpType
from hyper_multicore.scheduler.worker_queues import install_strided_worker_queues
from .spec import MegaMoeSpec, _COMMUNICATION_SPLIT, _align_capacity


_PIPELINE_EXPERTS = 2


def _use_worker_grid(spec: MegaMoeSpec, workers: int) -> bool:
    """Budget one round of independent slots for each expert in the two-expert pipeline."""
    if spec.lowering != "auto":
        return spec.lowering == "compact"
    return spec.num_experts >= _PIPELINE_EXPERTS * workers


def _fixed_pull_fallback(spec: MegaMoeSpec) -> MegaMoeSpec:
    """Preserve BF16's existing automatic MTE Pull coarsening on small queues."""
    if not (spec.auto_tokens and spec.precision == "bf16" and spec.dispatch_mode == "pull"
            and spec.transport_engine == "mte"):
        return spec
    fragments = max(4, 2 * spec.num_cube_cores // spec.ep_size)
    split = min(_align_capacity(math.ceil(spec.plan_tokens / fragments)), 8 * _COMMUNICATION_SPLIT)
    return replace(
        spec,
        dispatch_split=split if spec.dispatch_split == _COMMUNICATION_SPLIT else spec.dispatch_split,
        combine_split=split if spec.combine_split == _COMMUNICATION_SPLIT else spec.combine_split,
    )


def fixed_transfer_spec(spec: MegaMoeSpec) -> MegaMoeSpec:
    """Bound whole-expert fixed-row grids without changing the selected route or queue owners."""
    workers = spec.num_cube_cores
    if spec.compute_split is not None or spec.lowering == "dense":
        return spec
    if not _use_worker_grid(spec, workers):
        return _fixed_pull_fallback(spec)
    # Each remote PUT and each UDMA peer has a single queue owner. Only MTE
    # reads (and local copies) have independent workers for the same peer.
    lanes = max(1, workers // spec.ep_size)
    parallel_read = spec.dispatch_mode == "pull" and spec.transport_engine == "mte"
    parallel_rows = _align_capacity(math.ceil(spec.plan_tokens / lanes))
    serial_rows = _align_capacity(spec.plan_tokens)
    return replace(
        spec,
        dispatch_split=parallel_rows if parallel_read or spec.ep_size == 1 else serial_rows,
        combine_split=parallel_rows if spec.ep_size == 1 else serial_rows,
    )


def _runtime_width(spec: MegaMoeSpec, workers: int) -> int:
    """Size one expert's communication round, independently of the fixed transfer granularity."""
    if spec.nominal_schedule or spec.batch_experts:
        return 0
    if not _use_worker_grid(spec, workers):
        return 0
    # Cap fan-out by the mean routed blocks per worker over the lookahead.
    # This estimate only sizes the grid. Each lane drains its actual rows.
    tiles = math.ceil(spec.plan_tokens / spec.swiglu_split)
    full = min(tiles, math.ceil(workers / spec.ep_size))
    blocks = math.ceil(spec.plan_tokens * spec.top_k / (workers * spec.swiglu_split))
    width = min(full, _PIPELINE_EXPERTS * blocks)
    # An underfilled round should at least remove transfer fragments. Otherwise
    # keep the split-based estimate, which can still save activation descriptors.
    fragments = math.ceil(spec.plan_tokens / min(spec.dispatch_split, spec.combine_split))
    if spec.lowering == "auto" and fragments <= width < full:
        return 0
    return width


def _partitions(graph, spec, workers, width, explicit_queues):
    """Return each persistent operator with its lane and descriptor counts."""
    activation_width = min(workers, width * spec.ep_size) if width else workers
    partitions = []
    original = compact = 0
    for op in graph.topological_sort():
        if op.op_type == OpType.ALLTOALL and not explicit_queues:
            groups = spec.num_experts
            tiles = math.ceil(spec.plan_tokens / op.split_value)
            lanes = width or min(math.ceil(workers / spec.ep_size), tiles)
        elif op.op_type in ACTIVATION_TASK_TYPES:
            groups = spec.local_experts
            tiles = math.ceil(spec.ep_size * spec.plan_tokens / op.split_value)
            lanes = min(activation_width, tiles)
        else:
            continue
        if spec.nominal_schedule:
            lanes = min(lanes, math.ceil(spec.plan_tokens * spec.top_k / (groups * op.split_value)))
        original += groups * tiles
        compact += groups * lanes
        partitions.append((op, lanes, groups * lanes))
    return partitions, original, compact


def _needs_savings(spec, explicit_queues, width):
    """Only automatic split-based grids require a compression estimate."""
    return not explicit_queues and not width and not spec.nominal_schedule and spec.lowering == "auto"


def compact_graph(graph: ComputeGraph, spec: MegaMoeSpec, *, explicit_queues: bool) -> bool:
    """Bind persistent lanes before event counts are emitted for either direction."""
    if spec.lowering == "dense":
        return False
    workers = spec.num_cube_cores if explicit_queues else 2 * spec.num_cube_cores
    if explicit_queues:
        if not _use_worker_grid(spec, workers):
            return False
    elif spec.dispatch_mode == "pull" and not spec.compact_pull:
        return False
    width = 0 if explicit_queues else _runtime_width(spec, workers)
    partitions, original, compact = _partitions(graph, spec, workers, width, explicit_queues)
    # Keep the descriptor-saving fallback for small and batched shared queues.
    if _needs_savings(spec, explicit_queues, width) and original < 4 * compact:
        return False
    for op, lanes, count in partitions:
        op.compact_lanes = lanes
        op.split_spec.task_num_fn = lambda unused, n=count: n
    return True


def pipeline_vector_queue(config: RuntimeConfigC, graph: ComputeGraph, topology: TaskSplitValue) -> None:
    """Pipeline dispatch, activation and return with two experts in flight."""
    dispatch = graph.get_op("dispatch")
    activation = graph.get_op("activation")
    combine = graph.get_op("combine")
    ids = list(config.vector_task_indices[:config.task_index_num[1]])
    experts = topology.single_rank_expert_num
    dispatch_ids = ids[:dispatch.task_num]
    begin = dispatch.task_num
    act_ids = ids[begin:begin + activation.task_num]
    com_ids = ids[begin + activation.task_num:begin + activation.task_num + combine.task_num]
    dis_groups = [[] for _ in range(experts)]
    act_groups = [[] for _ in range(experts)]
    com_groups = [[] for _ in range(experts)]
    for task_id in dispatch_ids:
        task = config.all_tasks[task_id]
        owner = (task.task_index // dispatch.compact_lanes) % experts
        dis_groups[owner].append(task_id)
    for task_id in act_ids:
        task = config.all_tasks[task_id]
        act_groups[task.task_index // activation.compact_lanes].append(task_id)
    for task_id in com_ids:
        task = config.all_tasks[task_id]
        owner = (task.task_index // combine.compact_lanes) % experts
        com_groups[owner].append(task_id)
    reordered = []
    for expert in range(experts):
        reordered.extend(dis_groups[expert])
        if expert >= 1:
            reordered.extend(act_groups[expert - 1])
        if expert >= 2:
            reordered.extend(com_groups[expert - 2])
    reordered.extend(act_groups[-1])
    if experts >= 2:
        reordered.extend(com_groups[-2])
    reordered.extend(com_groups[-1])
    reordered.extend(ids[begin + activation.task_num + combine.task_num:])
    if sorted(reordered) != sorted(ids):
        raise RuntimeError("DAG pipeline lost or duplicated task descriptors")
    for index, task_id in enumerate(reordered):
        config.vector_task_indices[index] = task_id


def pipeline_cube_queue(
    config: RuntimeConfigC, graph: ComputeGraph, topology: TaskSplitValue, workers: int,
    *, forward: bool,
) -> None:
    """Keep producer/consumer projections near each other for bounded expert lookahead."""
    ids = list(config.cube_task_indices[:config.task_index_num[0]])
    stages = defaultdict(lambda: defaultdict(list))
    roles = {}
    start = 0
    for operator in graph.topological_sort():
        for task_id in range(start, start + operator.task_num):
            roles[task_id] = operator.name
        start += operator.task_num
    for task_id in ids:
        task = config.all_tasks[task_id]
        stages[roles[task_id]][task.task_index // workers].append(task_id)
    first_stages = ("up_proj",) if forward else ("w2_grad", "act_grad")
    second_stages = ("down_proj",) if forward else ("gate_grad", "w1_grad")
    reordered = []
    for expert in range(topology.single_rank_expert_num):
        for stage in first_stages:
            reordered.extend(stages[stage][expert])
        if expert:
            for stage in second_stages:
                reordered.extend(stages[stage][expert-1])
    for stage in second_stages:
        reordered.extend(stages[stage][topology.single_rank_expert_num-1])
    if sorted(reordered) != sorted(ids):
        raise RuntimeError("Expert Cube pipeline lost or duplicated tasks")
    for index, task_id in enumerate(reordered):
        config.cube_task_indices[index] = task_id


def collapse_batched_tasks(config: Any, num_cube_cores: int) -> None:
    """Keep one GMM per stage and account for every remaining producer."""
    ids = list(config.cube_task_indices[:config.task_index_num[0]])
    vectors = list(config.vector_task_indices[:config.task_index_num[1]])
    stages, mapping, retained = {}, {}, []
    removed = Counter()
    for task_id in ids:
        task = config.all_tasks[task_id]
        assert task.task_type == TaskType.TASK_GROUPED_MATMUL
        stage = task.tiling_data_position
        if task.task_index < num_cube_cores:
            # Current native ABI: 2 waits for the original per-expert producer;
            # BATCHED_READY consumes the already-collapsed stage event.
            task.extra_value_1 = GroupedMatmulTaskMode.BATCHED
            retained.append(task_id)
            stages.setdefault(stage, task.trigger_event)
        else:
            removed[task.trigger_event] += 1
    for task_id in ids:
        task = config.all_tasks[task_id]
        mapping[task.trigger_event] = stages[task.tiling_data_position]
    # Weight-gradient stages share the final event with Vector completion.
    # Subtract only removed producers, preserving all remaining producers.
    for event, count in removed.items():
        assert config.all_event_num_triggers[event] >= count
        config.all_event_num_triggers[event] -= count
    for task_id in retained + vectors:
        task = config.all_tasks[task_id]
        if task.dependent_event in mapping:
            task.dependent_event = mapping[task.dependent_event]
            if task.task_type == TaskType.TASK_GROUPED_MATMUL:
                task.extra_value_1 = GroupedMatmulTaskMode.BATCHED_READY
    config.task_index_num[0] = len(retained)
    for index, task_id in enumerate(retained):
        config.cube_task_indices[index] = task_id
    for task_id in retained + vectors:
        task = config.all_tasks[task_id]
        if task.dependent_event:
            assert config.all_event_num_triggers[task.dependent_event] > 0


@dataclass(frozen=True)
class MegaMoeSchedulePolicy:
    """Independent task ordering and ready selection after granularity lowering."""

    vector_ready_queue: bool = False
    vector_ready_depth: int = 256
    pipeline_vector: bool = False
    pipeline_cube: bool = False
    batch_experts: bool = False
    dependency_poll_interval: int = 5

    def apply(self, config: RuntimeConfigC, graph: ComputeGraph, topology: TaskSplitValue, workers: int,
              *, forward: bool) -> None:
        """Schedule existing typed stages while preserving their task/credit contract."""
        if not self.vector_ready_queue:
            config.queue_layout = 0
            config.worker_queue_offset = 0
            if hasattr(config, "worker_queues"):
                del config.worker_queues
            if config.completion_event:
                config.all_event_num_triggers[config.completion_event] = config.num_workers
        if self.batch_experts and (self.pipeline_vector or self.pipeline_cube):
            raise ValueError("expert batching and per-expert pipeline ordering are separate policies")
        queue = list(config.cube_task_indices[:config.task_index_num[0]])
        queue += list(config.vector_task_indices[:config.task_index_num[1]])
        for task_id in queue:
            config.all_tasks[task_id].dependency_poll_interval_us = self.dependency_poll_interval
        if self.batch_experts:
            collapse_batched_tasks(config, workers)
        elif self.pipeline_vector:
            pipeline_vector_queue(config, graph, topology)
        if self.pipeline_cube:
            pipeline_cube_queue(config, graph, topology, workers, forward=forward)
            for task_id in config.cube_task_indices[:config.task_index_num[0]]:
                config.all_tasks[task_id].extra_value_1 = GroupedMatmulTaskMode.SINGLE_GROUP
        if self.vector_ready_queue:
            install_strided_worker_queues(config, vector_ready_depth=self.vector_ready_depth)
