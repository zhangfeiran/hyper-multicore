from dataclasses import dataclass, replace
from types import MappingProxyType
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.scheduler.worker_queues import install_worker_queues
from ...transport import TRANSPORT_TASKS, transport_queues

TWO_EXPERT_PIPELINE = 'two_expert_pipeline'
BUILDER_ORDER = 'builder_order'
MX_GRADIENT_CUBE_CORES = 32
REPLICA_HELPERS = 4

@dataclass(frozen=True)
class ExpertStages:
    """Bind logical math roles to existing task ranges, without changing the DAG."""
    ranges: dict
    cubes: tuple
    vectors: tuple
    cores: int
    experts: int
    forward: bool
    original_cubes: tuple
    original_vectors: tuple

    def tasks(self, role, expert, lane):
        """Return the tasks for an expert stage and worker."""
        begin, count = self.ranges[role]
        if count % self.experts:
            raise ValueError(f'Stage {role} does not partition over local experts')
        width = count // self.experts
        return range(begin + expert * width + lane, begin + (expert + 1) * width, self.cores)


def _expert_stages(graph, spec, forward, cfg, mx_activation_first):
    """Identify which expert and math stage own each scheduled task."""
    # These are mathematical roles, not descriptor ports or physical worker IDs.
    aliases = {'activation': 'swiglu_quant', 'dw_down': 'dw2', 'dw_up': 'dw1',
               'quant_input': 'quant_x' if forward else 'quant_dy', 'activation_grad': 'swiglu_grad_quant'}
    cubes = ('up', 'down')
    if not forward:
        cubes = ('da', 'dw_down', 'dw_up', 'dx') if mx_activation_first else ('dw_down', 'da', 'dw_up', 'dx')
    vectors = ('quant_input', 'activation' if forward else 'activation_grad')
    offsets, offset = {}, 0
    for op in graph.topological_sort():
        offsets[op.name] = (offset, op.task_num)
        offset += op.task_num
    ranges = {role: offsets[aliases.get(role, role)] for role in (*cubes, *vectors)}
    def project(indices, roles):
        queues = [[] for _ in range(spec.num_cube_cores)]
        for tid in indices:
            for role in roles:
                begin, count = ranges[role]
                if begin <= tid < begin + count:
                    width = count // spec.local_experts
                    queues[(tid - begin) % width % spec.num_cube_cores].append(int(tid))
                    break
        return tuple(tuple(queue) for queue in queues)
    return ExpertStages(MappingProxyType(ranges), cubes, vectors, spec.num_cube_cores,
                        spec.local_experts, forward,
                        project(cfg.cube_task_indices[:cfg.task_index_num[0]], cubes),
                        project(cfg.vector_task_indices[:cfg.task_index_num[1]], vectors))


def _two_expert_pipeline(stages):
    """Interleave adjacent experts; leave task coverage and dependencies intact."""
    cubes = [[] for _ in range(stages.cores)]
    vectors = [[] for _ in range(2 * stages.cores)]
    front = 1 if stages.forward else 2
    for lane in range(stages.cores):
        for expert in range(stages.experts + 1):
            if expert < stages.experts:
                for role in stages.cubes[:front]:
                    cubes[lane].extend(stages.tasks(role, expert, lane))
            if expert:
                for role in stages.cubes[front:]:
                    cubes[lane].extend(stages.tasks(role, expert - 1, lane))
        if len(stages.vectors) == 2:
            vectors[2 * lane].extend(stages.tasks(stages.vectors[0], 0, lane))
        for expert in range(stages.experts):
            if len(stages.vectors) == 2 and expert + 1 < stages.experts:
                vectors[2 * lane].extend(stages.tasks(stages.vectors[0], expert + 1, lane))
            vectors[2 * lane].extend(stages.tasks(stages.vectors[-1], expert, lane))
    return cubes, vectors


def _interleave_vector_waves(stages, vectors):
    """Quantize one half ahead of the activation, leaving the next expert's Dispatch off the first path."""
    # The Cube stage keeps its full width. Each paired vector lane owns
    # its strided tiles across both stages, excluding the four helpers.
    stages = replace(stages, cores=stages.cores - REPLICA_HELPERS)
    for lane in range(REPLICA_HELPERS):
        vectors[2 * lane] = []
    for lane in range(stages.cores):
        queue = []
        previous = ()
        for expert in range(stages.experts):
            quant, act = (stages.tasks(role, expert, lane) for role in stages.vectors)
            if len(quant) != 2 or len(act) != 2:
                raise ValueError("Each MX vector wave requires both task lanes")
            for start in (0, 1):
                queue.extend(quant[start:start + 1])
                queue.extend(previous)
                previous = act[start:start + 1]
        queue.extend(previous)
        vectors[2 * (lane + REPLICA_HELPERS)] = queue


def _row_wave_pipeline(stages):
    """Pipe two successive M ranges per local expert, preserving the original vector lookahead."""
    cubes, vectors = _two_expert_pipeline(stages)
    front, back = stages.cubes
    for lane in range(stages.cores):
        work = []
        previous = None
        for expert in range(stages.experts):
            starts = stages.tasks(front, expert, lane)
            ends = stages.tasks(back, expert, lane)
            if len(starts) != 2 or len(ends) != 2:
                raise ValueError("Each row wave requires a complete pair of Cube tasks")
            for begin, end in zip(starts, ends):
                work.append(begin)
                if previous is not None:
                    work.append(previous)
                previous = end
        work.append(previous)
        cubes[lane] = work
    return cubes, vectors


def _builder_order(stages):
    """Keep builder math order on the shared fixed owners; communication owner queues remain fixed."""
    vectors = [[] for _ in range(2 * stages.cores)]
    for lane, queue in enumerate(stages.original_vectors):
        vectors[2 * lane] = list(queue)
    return [list(queue) for queue in stages.original_cubes], vectors


def _reserve_replica_workers(vectors):
    """Free four even AIVs and keep math producers ordered."""
    lanes = vectors[::2]
    reserved = REPLICA_HELPERS
    if len(lanes) <= reserved:
        raise ValueError("Replica helpers require additional math workers")
    if len(lanes) != MX_GRADIENT_CUBE_CORES or len({len(queue) for queue in lanes}) != 1:
        raise ValueError(f"MX gradient helpers require {MX_GRADIENT_CUBE_CORES} equal logical math queues")
    # Keep MXFP8's producer window order when distributing its multiple stages.
    work = [task for position in zip(*lanes) for task in position]
    active = len(lanes) - reserved
    for lane in range(len(lanes)):
        vectors[2 * lane] = [] if lane < reserved else work[lane - reserved::active]


# Add implemented policies here; no placeholder strategies or dynamic plugins.
_POLICIES = {TWO_EXPERT_PIPELINE: _two_expert_pipeline, BUILDER_ORDER: _builder_order}


def configure_expert_queues(cfg, graph, spec, *, forward, activation_first, guest_bands, local_stripes):
    """Compile a policy over fixed QP0 owners and serialize the existing queue ABI."""
    # Bits 5..7 carry packed offsets, empty credits and stripes on this wire.
    if spec.udma_dual_qp or spec.pair_peer_puts:
        raise ValueError("Replica transport cannot use ordinary dual or paired puts")
    if spec.schedule_policy == 'auto':
        spec = replace(spec, schedule_policy=TWO_EXPERT_PIPELINE)
    stages = _expert_stages(graph, spec, forward, cfg, activation_first)
    if stages.cores != MX_GRADIENT_CUBE_CORES or spec.schedule_policy not in _POLICIES:
        raise ValueError("Unsupported MX replica scheduler geometry")
    if guest_bands:
        cubes, math = _row_wave_pipeline(stages) if forward else _two_expert_pipeline(stages)
        _interleave_vector_waves(stages, math)
    else:
        cubes, math = _POLICIES[spec.schedule_policy](stages)
        _reserve_replica_workers(math)
    communication = [tid for tid in cfg.vector_task_indices[:cfg.task_index_num[1]]
                     if cfg.all_tasks[tid].task_type in (*TRANSPORT_TASKS, TaskType.TASK_TERMINATE)]
    if local_stripes:
        # Insert the extra local stripes beside their first piece. Retain
        # the original relative order even on lanes that serve several peers.
        pieces = {}
        for tid in communication:
            task = cfg.all_tasks[tid]
            sizes = task.inputs[3]
            pieces.setdefault((task.task_type, sizes.input_position, sizes.base_ptr_offset), []).append(tid)
        communication = [tid for parts in pieces.values() for tid in parts]
    # MxGradientWorker assigns team 1 to odd workers 3,5,7,9. Leaving
    # those queues empty lets them enter the return protocol immediately.
    # Worker 1 must remain eligible for the terminate task.
    reserved = tuple(range(3, 3 + 2 * REPLICA_HELPERS, 2)) if guest_bands and not forward else ()
    vectors = transport_queues(cfg, spec, communication, local_stripes=local_stripes, reserved=reserved)
    if spec.architecture == 3510 and spec.precision == 'mxfp8' and spec.transport_engine == 'udma':
        # These queues own arithmetic dependencies only. Transport keeps its QP0 polling interval.
        for queue in (*cubes, *math):
            for tid in queue:
                cfg.all_tasks[tid].dependency_poll_interval_us = 5
    for queue, compute in zip(vectors, math):
        queue.extend(compute)
    result = install_worker_queues(cfg, cubes, vectors, cube_ready_depth=spec.ready_depth or 0,
                                   vector_ready_depths=[(spec.ready_depth or 0) if i % 2 == 0 else 0
                                                        for i in range(2 * stages.cores)])
    result.schedule_info = {'policy': spec.schedule_policy, 'precision': spec.precision,
                            'phase': 'forward' if forward else 'backward',
                            'ep_size': spec.ep_size, 'ep_rank': spec.rank_id,
                            'stages': dict(stages.ranges)}
    if guest_bands:
        result.schedule_info['mx_direct_workers'] = stages.cores - REPLICA_HELPERS
    if reserved:
        result.schedule_info['mx_return_workers'] = reserved
    if guest_bands:
        result.schedule_info['mx_vector_waves'] = True
    return result
