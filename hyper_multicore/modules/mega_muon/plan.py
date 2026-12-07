# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compile matrix-local Newton–Schulz dependencies into HMC worker queues."""
from collections import Counter
from itertools import zip_longest
from math import isqrt

from hyper_multicore.scheduler.config import (
    ATOMIC_ADD_VALUE_LEN, EVENT_INVALID_ID, MIN_EVENT_CAPACITY, TaskAiCoreType, TaskType,
)
from hyper_multicore.scheduler.runtime import allocate_runtime_config, serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues

_CUBE = TaskAiCoreType.TASK_AICORE_CUBE
_VECTOR = TaskAiCoreType.TASK_AICORE_VECTOR
_TILE = 256


def tile_group_size(shapes, cubes, soc_name):
    """Expose independent tiles on A3 when at most eight update tiles per Cube are available."""
    if soc_name.startswith('ascend910_93'):
        rectangles = sum(((m + _TILE - 1) // _TILE) * ((n + _TILE - 1) // _TILE) for m, n in shapes)
        if rectangles <= min(160, 8 * cubes):
            return 1
    return 4


def _matrix_tasks(index, shape, rounds, vector_mirror, group_size):
    """Yield groups in dependency order. An event tuple names a single generation."""
    m, n = shape
    rows = (m + _TILE - 1) // _TILE
    triangle = rows * (rows + 1) // 2
    rectangle = rows * ((n + _TILE - 1) // _TILE)
    previous = None
    for iteration in range(rounds):
        a_full = (index, iteration, 'A')
        b_full = (index, iteration, 'B')
        x_next = (index, iteration, 'X')
        for start in range(0, triangle, group_size):
            count = min(group_size, triangle - start)
            # Off-diagonal tiles require a visible upper half on arch22.
            last_row = (isqrt(8 * start + 1) - 1) // 2
            diagonal_only = count == 1 and start == last_row * (last_row + 1) // 2 + last_row
            mirror = vector_mirror and not diagonal_only
            ready = (index, iteration, 'mirror', start) if mirror else a_full
            yield (_CUBE, TaskType.TASK_NS_GRAM, iteration, start, count, previous, ready)
            if mirror:
                yield (_VECTOR, TaskType.TASK_NS_MIRROR, iteration, start, count, ready, a_full)
        for start in range(0, triangle, group_size):
            count = min(group_size, triangle - start)
            ready = (index, iteration, 'poly', start)
            yield (_CUBE, TaskType.TASK_NS_SQUARE, iteration, start, count, a_full, ready)
            yield (_VECTOR, TaskType.TASK_NS_POLY, iteration, start, count, ready, b_full)
        for start in range(0, rectangle, group_size):
            count = min(group_size, rectangle - start)
            ready = (index, iteration, 'add', start)
            yield (_CUBE, TaskType.TASK_NS_UPDATE, iteration, start, count, b_full, ready)
            yield (_VECTOR, TaskType.TASK_NS_ADD, iteration, start, count, ready, x_next)
        previous = x_next


def build_schedule(shapes, rounds, cubes, vector_mirror, group_size=4):
    """Serialize disjoint matrix chains with one credit per completed group."""
    chains = [_matrix_tasks(i, shape, rounds, vector_mirror, group_size) for i, shape in enumerate(shapes)]
    work = [(i, task) for group in zip_longest(*chains) for i, task in enumerate(group) if task is not None]
    credits = Counter(task[-1] for _, task in work)
    events = {key: index for index, key in enumerate(credits, start=1)}
    capacity = max(MIN_EVENT_CAPACITY, (len(events) + ATOMIC_ADD_VALUE_LEN + 15) // 16 * 16)
    cfg = allocate_runtime_config(len(work), capacity, num_workers=2 * cubes)
    cfg.task_num = len(work)
    cfg.atomic_add_values[0] = 1
    for key, count in credits.items():
        cfg.all_event_num_triggers[events[key]] = count
    cube_queues = [[] for _ in range(cubes)]
    vector_queues = [[] for _ in range(2 * cubes)]
    for tid, (matrix, (core, kind, iteration, first, count, dependency, trigger)) in enumerate(work):
        task = cfg.all_tasks[tid]
        task.task_type, task.task_aicore_type = kind, core
        task.extra_value_0, task.extra_value_1 = matrix, iteration
        task.task_index, task.task_split_value = first, count
        task.dependent_event = EVENT_INVALID_ID if dependency is None else events[dependency]
        task.trigger_event = events[trigger]
        slot = 0 if core == _CUBE else 1
        queues = cube_queues if slot == 0 else vector_queues
        indices = cfg.cube_task_indices if slot == 0 else cfg.vector_task_indices
        offset = cfg.task_index_num[slot]
        queues[offset % len(queues)].append(tid)
        indices[offset] = tid
        cfg.task_index_num[slot] += 1
    cfg = install_worker_queues(cfg, cube_queues, vector_queues, cube_ready_depth=4,
                                vector_ready_depths=[4] * len(vector_queues))
    return serialize_runtime_config(cfg), capacity
