# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Schedule MX expert math alongside independent replica transfers."""
from dataclasses import replace

from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.scheduler.worker_queues import install_worker_queues
from ...schedule import (BUILDER_ORDER, REPLICA_HELPERS, TWO_EXPERT_PIPELINE, _builder_vector_queues,
                         _expert_stage_aliases, _interleave_cube_queues, _project_stages, _stage_offsets,
                         _two_expert_vector_queues)
from ...transport import TRANSPORT_TASKS, transport_queues

MX_GRADIENT_CUBE_CORES = 32


def _expert_stages(graph, spec, forward, cfg, mx_activation_first):
    """Keep both gradient projections ahead of dX in the replica schedule."""
    aliases = _expert_stage_aliases(graph, spec, forward)
    cubes = ('up', 'down')
    if not forward:
        cubes = ('da', 'dw_down', 'dw_up', 'dx') if mx_activation_first else ('dw_down', 'da', 'dw_up', 'dx')
    vectors = ('quant_input', 'activation' if forward else 'activation_grad')
    return _project_stages(spec, cfg, aliases, _stage_offsets(graph), cubes, vectors,
                           front=1 if forward else 2, tail=len(cubes))


def _interleave_vector_waves(stages):
    """Quantize one half ahead of the activation, leaving the next expert's Dispatch off the first path."""
    # The Cube stage keeps its full width. Each paired vector lane owns
    # its strided tiles across both stages, excluding the four helpers.
    vectors = [[] for _ in range(2 * stages.cores)]
    stages = replace(stages, cores=stages.cores - REPLICA_HELPERS)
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
    return vectors


def _row_wave_pipeline(stages):
    """Pipe two successive M ranges per local expert, preserving the original vector lookahead."""
    cubes = []
    front, back = stages.front_cubes + stages.tail_cubes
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
        cubes.append(work)
    return cubes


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


def _replica_math_queues(stages, policy, forward, guest_bands):
    """Keep the replica's front-first order and reserve its vector helpers."""
    if guest_bands:
        cubes = _row_wave_pipeline(stages) if forward else _interleave_cube_queues(stages, advance_tail=False)
        return cubes, _interleave_vector_waves(stages)
    if policy == BUILDER_ORDER:
        cubes = [list(queue) for queue in stages.builder_cubes]
        math = _builder_vector_queues(stages)
    else:
        cubes = _interleave_cube_queues(stages, advance_tail=False)
        math = _two_expert_vector_queues(stages)
    _reserve_replica_workers(math)
    return cubes, math


def configure_expert_queues(cfg, graph, spec, *, forward, activation_first, guest_bands, local_stripes):
    """Compile a policy over fixed QP0 owners and serialize the existing queue ABI."""
    # Bits 5..7 carry packed offsets, empty credits and stripes on this wire.
    if spec.udma_dual_qp or spec.pair_peer_puts:
        raise ValueError("Replica transport cannot use ordinary dual or paired puts")
    if spec.schedule_policy == 'auto':
        spec = replace(spec, schedule_policy=TWO_EXPERT_PIPELINE)
    stages = _expert_stages(graph, spec, forward, cfg, activation_first)
    if stages.cores != MX_GRADIENT_CUBE_CORES or spec.schedule_policy not in (TWO_EXPERT_PIPELINE, BUILDER_ORDER):
        raise ValueError("Unsupported MX replica scheduler geometry")
    cubes, math = _replica_math_queues(stages, spec.schedule_policy, forward, guest_bands)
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
