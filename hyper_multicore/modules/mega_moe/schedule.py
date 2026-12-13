"""MoE scheduling policies; task mathematics, transport and runtime remain separate."""
import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

from hyper_multicore.experimental import MegaMoeSchedulerOptions
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues
from .transport import TRANSPORT_TASKS, transport_queues

TWO_EXPERT_PIPELINE = 'two_expert_pipeline'
BUILDER_ORDER = 'builder_order'
MX_GRADIENT_CUBE_CORES = 32
REPLICA_HELPERS = 4


def validate_schedule_options(options):
    """Validate explicit options before binding a device-specific profile."""
    if options is not None and not isinstance(options, MegaMoeSchedulerOptions):
        raise TypeError('scheduler must be MegaMoeSchedulerOptions or None')
    options = options or MegaMoeSchedulerOptions()
    if options.policy is not None:
        describe_schedule_policy(options.policy)
    value = options.queue_ready_lookahead
    if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value not in (0, 1, 8)):
        raise ValueError('MegaMoE queue ready lookahead must be 0, 1 or 8')
    if not isinstance(options.prioritize_routed_backward, bool):
        raise TypeError('prioritize_routed_backward must be a boolean')
    if options.lowering not in ('auto', 'dense', 'compact'):
        raise ValueError('MegaMoE lowering must be auto, dense or compact')
    for name, flag in (('batch_experts', options.batch_experts), ('nominal_schedule', options.nominal_schedule)):
        if flag is not None and not isinstance(flag, bool):
            raise TypeError(f'{name} must be bool or None')
    return options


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
    deferred_cubes: tuple = ()

    def tasks(self, role, expert, lane):
        """Return the tasks for an expert stage and worker."""
        begin, count = self.ranges[role]
        if count % self.experts:
            raise ValueError(f'Stage {role} does not partition over local experts')
        width = count // self.experts
        return range(begin + expert * width + lane, begin + (expert + 1) * width, self.cores)


def _expert_stages(graph, spec, forward, cfg, mx_activation_first, prioritize_routed):
    """Identify which expert and math stage own each scheduled task."""
    # These are mathematical roles, not descriptor ports or physical worker IDs.
    if spec.precision == 'bf16':
        activation = graph.get_op('activation')
        aliases = {'up': 'up_proj', 'down': 'down_proj', 'dw_down': 'w2_grad', 'da': 'act_grad',
                   'dx': 'gate_grad', 'dw_up': 'w1_grad',
                   'activation': activation.name, 'activation_grad': activation.name}
    else:
        aliases = {'activation': 'swiglu_quant', 'dw_down': 'dw2', 'dw_up': 'dw1',
                   'quant_input': 'quant_x' if forward else 'quant_dy', 'activation_grad': 'swiglu_grad_quant'}
    cubes = ('up', 'down') if forward else ('dw_down', 'da', 'dx', 'dw_up')
    vectors = ('activation',) if forward else ('activation_grad',)
    if spec.precision == 'mxfp8':
        if not forward:
            cubes = ('da', 'dw_down', 'dw_up', 'dx') if mx_activation_first else ('dw_down', 'da', 'dw_up', 'dx')
        vectors = ('quant_input', *vectors)
    offsets, offset = {}, 0
    for op in graph.topological_sort():
        offsets[op.name] = (offset, op.task_num)
        offset += op.task_num
    deferred = ()
    if prioritize_routed:
        cubes, deferred = ('da', 'dx'), ('dw_down', 'dw_up')
    all_cubes = (*cubes, *deferred)
    ranges = {role: offsets[aliases.get(role, role)] for role in (*all_cubes, *vectors)}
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
                        project(cfg.cube_task_indices[:cfg.task_index_num[0]], all_cubes),
                        project(cfg.vector_task_indices[:cfg.task_index_num[1]], vectors), deferred)


def _two_expert_pipeline(stages):
    """Interleave adjacent experts; leave task coverage and dependencies intact."""
    cubes = [[] for _ in range(stages.cores)]
    vectors = [[] for _ in range(2 * stages.cores)]
    front = 1 if stages.forward or stages.deferred_cubes else 2
    for lane in range(stages.cores):
        for expert in range(stages.experts + 1):
            if expert < stages.experts:
                for role in stages.cubes[:front]:
                    cubes[lane].extend(stages.tasks(role, expert, lane))
            if expert:
                for role in stages.cubes[front:]:
                    cubes[lane].extend(stages.tasks(role, expert - 1, lane))
        for role in stages.deferred_cubes:
            for expert in range(stages.experts):
                cubes[lane].extend(stages.tasks(role, expert, lane))
        if len(stages.vectors) == 2:
            vectors[2 * lane].extend(stages.tasks(stages.vectors[0], 0, lane))
        for expert in range(stages.experts):
            if len(stages.vectors) == 2 and expert + 1 < stages.experts:
                vectors[2 * lane].extend(stages.tasks(stages.vectors[0], expert + 1, lane))
            vectors[2 * lane].extend(stages.tasks(stages.vectors[-1], expert, lane))
    return cubes, vectors


def _interleave_vector_waves(stages, vectors, *, direct_workers=False):
    """Quantize one half ahead of the activation, leaving the next expert's Dispatch off the first path."""
    reserved = REPLICA_HELPERS if direct_workers else 0
    per_half = 1 if direct_workers else 2
    if direct_workers:
        # A lane owns the same strided tiles throughout both stages. Leave
        # QP and replica workers alone. The Cube stage keeps its full width.
        stages = replace(stages, cores=stages.cores - reserved)
        for lane in range(reserved):
            vectors[2 * lane] = []
    for lane in range(stages.cores):
        queue = []
        previous = ()
        for expert in range(stages.experts):
            quant, act = (stages.tasks(role, expert, lane) for role in stages.vectors)
            if len(quant) != 2 * per_half or len(act) != 2 * per_half:
                raise ValueError("Each MX vector wave requires both task lanes")
            for start in (0, per_half):
                queue.extend(quant[start:start + per_half])
                queue.extend(previous)
                previous = act[start:start + per_half]
        queue.extend(previous)
        vectors[2 * (lane + reserved)] = queue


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
        for role in stages.deferred_cubes:
            for expert in range(stages.experts):
                work.extend(stages.tasks(role, expert, lane))
        cubes[lane] = work
    return cubes, vectors


def _interleave_guest_bands(cfg, stages, cubes, math, transport, peers):
    """Hide the two guest deliveries behind different home projections, preserving each FIFO's lookahead."""
    homes = stages.experts - 1
    order = list(range(2 * homes))
    order.insert(homes // 2 * 2, 2 * homes)
    order.insert(len(order) - 2, 2 * homes + 1)
    # Use a common permutation for Q/U/S/D. A lane keeps its operands,
    # trigger counts, and its position within the projection.
    mapped = {}
    for begin, count in stages.ranges.values():
        width, extra = divmod(count, len(order))
        if extra or not width:
            raise ValueError("Guest interleaving needs two full waves in every forward stage")
        for wave, source in enumerate(order):
            for lane in range(width):
                mapped[begin + wave * width + lane] = begin + source * width + lane
    for queue in (*cubes, *math):
        queue[:] = [mapped[t] for t in queue]

    # One message per home, two per guest. The suffix uses the appended
    # offset-table row. Preserve RATR ties and keep the final fence last.
    message_order = {wave: i for i, wave in enumerate(order)}
    dispatch_count = (stages.experts + 1) * peers

    def position(tid):
        task = cfg.all_tasks[tid]
        if task.task_type == TaskType.TASK_TERMINATE:
            return 2, 0
        suffix = task.inputs[3].base_ptr_offset >= stages.experts * peers
        wave = 2 * (task.task_index % stages.experts) + int(suffix)
        return int(tid >= dispatch_count), message_order[wave]

    for queue in transport:
        queue.sort(key=position)
    return tuple(order)


def _builder_order(stages):
    """Keep builder math order on the shared fixed owners; communication owner queues remain fixed."""
    vectors = [[] for _ in range(2 * stages.cores)]
    for lane, queue in enumerate(stages.original_vectors):
        vectors[2 * lane] = list(queue)
    return [list(queue) for queue in stages.original_cubes], vectors


REPLICA_HELPERS = 4


def _reserve_replica_workers(vectors, *, mx_gradient_helpers):
    """Free four even AIVs and keep math producers ordered."""
    lanes = vectors[::2]
    reserved = REPLICA_HELPERS
    if len(lanes) <= reserved:
        raise ValueError("Replica helpers require additional math workers")
    if mx_gradient_helpers:
        if len(lanes) != MX_GRADIENT_CUBE_CORES or len({len(queue) for queue in lanes}) != 1:
            raise ValueError(f"MX gradient helpers require {MX_GRADIENT_CUBE_CORES} equal logical math queues")
        # Keep MXFP8's producer window order when distributing its multiple stages.
        work = [task for position in zip(*lanes) for task in position]
    else:
        # BF16 has one vector math stage per phase. Task IDs keep its expert
        # order even when the logical math queues have unequal lengths.
        work = sorted(task for lane in lanes for task in lane)
    active = len(lanes) - reserved
    for lane in range(len(lanes)):
        vectors[2 * lane] = [] if lane < reserved else work[lane - reserved::active]


# Add implemented policies here; no placeholder strategies or dynamic plugins.
_POLICIES = {TWO_EXPERT_PIPELINE: _two_expert_pipeline, BUILDER_ORDER: _builder_order}


def list_schedule_policies():
    """List the supported explicit scheduling policies."""
    return tuple(_POLICIES)


def describe_schedule_policy(name):
    """Describe the requested scheduling policy."""
    if name not in _POLICIES:
        raise ValueError(f'Unknown MegaMoE schedule policy {name!r}; available: {list_schedule_policies()}')
    return {'name': name, 'precision': ['bf16', 'mxfp8'], 'phases': ['forward', 'backward'],
            'queue_ready_lookahead': [0, 1, 8], 'transport_fifo': True,
            'architecture': 'arch35'}


def configure_expert_queues(
    cfg, graph, spec, *, forward, mx_gradient_helpers=False, mx_activation_first=False, bf16_replica_helpers=False,
    dx_join_tasks=(), local_compute=False, row_waves=False, wave_lookahead=False, direct_workers=False,
    interleave_guest=False, local_stripes=False, reserve_return=False,
):
    """Compile a policy over fixed QP0 owners and serialize the existing queue ABI."""
    if spec.schedule_policy == 'auto':
        spec = replace(spec, schedule_policy=TWO_EXPERT_PIPELINE)
    stages = _expert_stages(graph, spec, forward, cfg, mx_activation_first, bool(dx_join_tasks))
    describe_schedule_policy(spec.schedule_policy)
    mx_helpers = mx_gradient_helpers or (forward and spec.precision == 'mxfp8' and spec.device_replica_planner)
    if direct_workers and (not wave_lookahead or stages.cores != MX_GRADIENT_CUBE_CORES or not mx_helpers):
        raise ValueError("MX direct workers require a replica pipeline with paired vector waves")
    cubes, math = _row_wave_pipeline(stages) if row_waves else _POLICIES[spec.schedule_policy](stages)
    if wave_lookahead:
        _interleave_vector_waves(stages, math, direct_workers=direct_workers)
    if mx_gradient_helpers:
        if forward or spec.precision != 'mxfp8' or spec.transport_engine != 'udma':
            raise ValueError("MX gradient helpers require the backward UDMA graph")
    if (mx_helpers or bf16_replica_helpers) and not direct_workers:
        _reserve_replica_workers(math, mx_gradient_helpers=mx_helpers)
    communication = [tid for tid in cfg.vector_task_indices[:cfg.task_index_num[1]]
                     if cfg.all_tasks[tid].task_type in (*TRANSPORT_TASKS, TaskType.TASK_TERMINATE)]
    for expert, tid in enumerate(dx_join_tasks):
        math[2 * (expert % stages.cores)].append(tid)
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
    reserved = tuple(range(3, 3 + 2 * REPLICA_HELPERS, 2)) if reserve_return else ()
    vectors = transport_queues(cfg, spec, communication, local_stripes=local_stripes, reserved=reserved)
    if interleave_guest:
        guest_order = _interleave_guest_bands(cfg, stages, cubes, math, vectors, spec.ep_size)
    if local_compute:
        if communication or mx_helpers or bf16_replica_helpers or dx_join_tasks or spec.precision != 'mxfp8':
            raise ValueError("Local MX compute queues cannot own communication or replica tasks")
        # Each logical stage has two vector tasks per Cube. No odd vector
        # worker is needed for peer transfers when dispatch is external.
        for worker in range(0, len(math), 2):
            queue = math[worker]
            math[worker], math[worker + 1] = queue[::2], queue[1::2]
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
    if direct_workers:
        result.schedule_info['mx_direct_workers'] = stages.cores - REPLICA_HELPERS
    if reserved:
        result.schedule_info['mx_return_workers'] = reserved
    if interleave_guest:
        result.schedule_info['mx_forward_wave_order'] = guest_order
    if wave_lookahead:
        result.schedule_info['mx_vector_waves'] = True
    if dx_join_tasks:
        result.schedule_info['prioritize_routed_backward'] = True
    return result


def explain_schedule(cfg):
    """Export static queues and actual dependencies without device reads or logging."""
    if cfg.queue_layout != 2:
        return {'layout': 'implicit'}
    cubes = cfg.num_workers // 2
    queues = []
    for worker, queue in enumerate(cfg.worker_queues):
        indices = cfg.cube_task_indices if worker < cubes else cfg.vector_task_indices
        tasks = [int(tid) for tid in indices[queue.begin:queue.end:queue.stride]]
        queues.append({'kind': 'aic' if worker < cubes else 'aiv',
                       'worker': worker if worker < cubes else worker - cubes,
                       'queue_ready_lookahead': queue.ready_depth, 'tasks': tasks})
    ids = [tid for queue in queues for tid in queue['tasks']]
    result = {'layout': 'explicit', 'schedule': getattr(cfg, 'schedule_info', {}), 'queues': queues,
            'tasks': {tid: {'type': int(cfg.all_tasks[tid].task_type),
                            'dependent_event': int(cfg.all_tasks[tid].dependent_event),
                            'trigger_event': int(cfg.all_tasks[tid].trigger_event)} for tid in ids},
            'event_triggers': list(cfg.all_event_num_triggers[:cfg.event_capacity])}
    result['plan_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    result['runtime_sha256'] = hashlib.sha256(serialize_runtime_config(cfg)).hexdigest()
    return result


def main():
    """Inspect or compare the scheduling policies from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('list', 'describe', 'compare'))
    parser.add_argument('items', nargs='*')
    args = parser.parse_args()
    if args.action == 'list':
        result = [describe_schedule_policy(name) for name in list_schedule_policies()]
    elif args.action == 'describe' and len(args.items) == 1:
        result = describe_schedule_policy(args.items[0])
    elif args.action == 'compare' and len(args.items) == 2:
        a, b = (json.loads(Path(path).read_text(encoding="utf-8")) for path in args.items)
        result = {key: {'left': a.get(key), 'right': b.get(key)}
                  for key in a.keys() | b.keys() if a.get(key) != b.get(key)}
    else:
        parser.error('describe requires one policy; compare requires two exported JSON paths')
        return
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
