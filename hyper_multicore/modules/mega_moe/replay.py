# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Compile activation recovery from the exact lowered forward plan and its worker owners."""
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskDescC, TaskType
from hyper_multicore.scheduler.runtime import allocate_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues
from hyper_multicore.tasks.gmm import GroupedMatmulTaskMode


def replay_stages(spec):
    """Yield ordered backward demands and the original nodes producing each value."""
    mx = spec.precision == "mxfp8"
    nodes = {
        "dispatch": ("dispatch", "quant_x") if mx else ("dispatch",),
        "gmm1": ("up" if mx else "up_proj",),
        "activation": ("swiglu_quant" if mx else "activation",),
        "gmm2": ("down" if mx else "down_proj", "combine"),
    }
    return {name: ops for name, ops in nodes.items() if getattr(spec.activation_policy, name) == "recompute"}


def _worker_tasks(cfg, cubes):
    """Read the physical FIFO of every worker, including the legacy odd AIV layout."""
    lanes = cfg.num_workers // 2
    for kind, (indices, workers) in enumerate(((cfg.cube_task_indices, lanes),
                                               (cfg.vector_task_indices, 2 * lanes))):
        for lane in range(workers):
            if cfg.queue_layout:
                queue = cfg.worker_queues[lane if kind == 0 else cubes + lane]
                positions = range(queue.begin, queue.end, queue.stride)
            elif kind == 0:
                positions = range(lane, cfg.task_index_num[kind], lanes)
            else:
                positions = range(lane // 2, cfg.task_index_num[kind], lanes) if lane % 2 else ()
            yield [indices[index] for index in positions]


def build_stage_replay(spec, graph, full, stage, nodes):
    """Cut incoming edges from owned tensors and preserve in-slice peer completion.

    A Dispatch-only slice needs a local wait for each received expert even when
    the source rank has zero tokens. Place these waits on Cube workers so no
    communication worker is blocked behind its own outstanding transfers.
    """
    selected = {}
    start = 0
    for op in graph.topological_sort():
        if op.name in nodes:
            selected.update((index, op.name) for index in range(start, start + op.task_num))
        start += op.task_num
    if "combine" in nodes:
        selected[full.task_num] = "terminate"
    fences = spec.local_experts if nodes == ("dispatch",) else 0
    cfg = allocate_runtime_config(len(selected) + fences, full.event_capacity, spec.local_experts, full.num_workers)
    cfg.dynamic_data = full.dynamic_data
    cfg.protocol_version = full.protocol_version
    cfg.atomic_add_values[:] = full.atomic_add_values[:]
    cfg.all_event_num_triggers[:] = full.all_event_num_triggers[:]
    communication = "dispatch" in nodes or "combine" in nodes
    if communication:
        cfg.ready_event, cfg.completion_event = full.ready_event, full.completion_event
    if hasattr(full, "task_validator"):
        cfg.task_validator = full.task_validator
    remap = {original: index for index, original in enumerate(selected)}
    for original, name in selected.items():
        index = remap[original]
        cfg.all_tasks[index] = full.all_tasks[original]
        task = cfg.all_tasks[index]
        if name == nodes[0] and name != "dispatch":
            task.dependent_event = EVENT_INVALID_ID
            if spec.precision == "bf16":
                # Only port 2 is a read-only activation in the ordinary native ABI.
                task.inputs[0].input_position = 2
                if task.task_type == TaskType.TASK_GROUPED_MATMUL and task.extra_value_1 == GroupedMatmulTaskMode.BATCHED:
                    task.extra_value_1 = GroupedMatmulTaskMode.BATCHED_READY
        if spec.precision == "mxfp8" and name in ("swiglu_quant", "quant_x"):
            consumer = spec.activation_policy.gmm1 if stage == "dispatch" else spec.activation_policy.gmm2
            if consumer != "recompute":
                task.outputs[0], task.outputs[1] = task.outputs[2], task.outputs[3]
                task.num_outputs = 2
    cubes = spec.num_cube_cores
    queues = [[remap[i] for i in queue if i in remap] for queue in _worker_tasks(full, cubes)]
    if fences:
        dispatch = graph.get_op("dispatch")
        tiles = dispatch.task_num // spec.num_experts
        for expert in range(fences):
            index = len(selected) + expert
            # The destination signals one event per global expert on its owner.
            original = (spec.rank_id * spec.local_experts + expert) * tiles
            fence = TaskDescC()
            fence.task_type = TaskType.TASK_TERMINATE
            fence.dependent_event = full.all_tasks[original].trigger_event
            fence.trigger_event = full.all_tasks[full.task_num].trigger_event
            cfg.all_tasks[index] = fence
            queues[expert % cubes].append(index)
    for kind, group in enumerate((queues[:cubes], queues[cubes:])):
        indices = cfg.cube_task_indices if kind == 0 else cfg.vector_task_indices
        flat = [i for queue in group for i in queue]
        cfg.task_index_num[kind] = len(flat)
        indices[:len(flat)] = flat
    cfg.task_num = len(selected) + fences
    return install_worker_queues(cfg, queues[:cubes], queues[cubes:])
