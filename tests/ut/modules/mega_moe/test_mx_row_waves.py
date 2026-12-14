# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""A5 bounded row ranges must leave full expert communication and FP32 TN intact."""
from collections import Counter, OrderedDict
from dataclasses import replace
import struct
from types import SimpleNamespace

import pytest

from hyper_multicore.diagnostics.common.graph import validate_mega_kernel_diagnostic_contract
from hyper_multicore.modules.mega_moe.backends.mxfp8.backend import Resources
from hyper_multicore.modules.mega_moe.backends.mxfp8.diagnostics import MxProfileOwnerContext, resolve_mx_profile_owner
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.schedule import explain_schedule
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.tasks.gmm_mxfp8 import MxGmmDescriptor
from hyper_multicore.tasks.quantization_mxfp8 import MxQuantDescriptor


def _spec(hot, rank, depth):
    return MegaMoeSpec(
        local_num_tokens=4096, hidden_size=5120, intermediate_size=1792, num_experts=8 * (6 + hot),
        top_k=8, initial_capacity_factor=5.0, receive_capacity=65536, ep_size=8, ep_group=None, rank_id=rank,
        num_cube_cores=32, dispatch_mode="push", dispatch_split=4096, combine_split=4096,
        architecture=3510, transport_engine="udma", precision="mxfp8", prioritize_routed_backward=True,
        partial_weight_grad_dtype="float32", device_replica_planner=hot, max_receive_rows=65536, ready_depth=depth,
    )


@pytest.mark.parametrize('ep', [8, 16, 48])
@pytest.mark.parametrize('split_dx', [False, True])
def test_dx_joins_activation_without_delaying_any_tn_producer(ep, split_dx):
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    opts = dict(forward=False, home_experts=6, split_activation=True, gradient_helpers=True,
                direct_workers=True, wave_lookahead=True, guest_bands=True, split_dx=split_dx,
                reserve_return=True, local_stripes='combine', rotate_cubes=True)
    before = build_mxfp8_runtime(spec, **opts)
    after = build_mxfp8_runtime(spec, independent_dx=True, **opts)
    old, new = _stages(before), _stages(after)
    assert before.gradient_ready_events == after.gradient_ready_events
    assert after.config.schedule_info['mx_dx_from_activation']
    assert explain_schedule(before.config)['queues'] == explain_schedule(after.config)['queues']
    for e in range(7):
        grad = {t.trigger_event for t in new['swiglu_grad_quant'][e * 56:(e + 1) * 56]}
        assert len(grad) == 1 and after.config.all_event_num_triggers[next(iter(grad))] == 56
        tn = after.gradient_ready_events[1][e]
        assert after.config.all_event_num_triggers[tn] == 32 and tn not in grad
        for lane in range(32):
            i = e * 32 + lane
            assert bytes(old['dw1'][i]) == bytes(new['dw1'][i])
            assert new['dw1'][i].trigger_event == tn and new['dw1'][i].dependent_event in grad
            for part in range(1 + split_dx):
                j = (e * (1 + split_dx) + part) * 32 + lane
                assert old['dx'][j].dependent_event == tn and new['dx'][j].dependent_event in grad
                assert old['dx'][j].trigger_event == new['dx'][j].trigger_event
    with pytest.raises(ValueError, match='Independent dX'):
        build_mxfp8_runtime(replace(spec, ready_depth=8), independent_dx=True, **opts)


def _transport(runtime):
    cfg = runtime.config
    return [(row["worker"], [bytes(cfg.all_tasks[i]) for i in row["tasks"]])
            for row in explain_schedule(cfg)["queues"] if row["kind"] == "aiv" and row["worker"] % 2]


def _stages(runtime):
    cfg = runtime.config
    by_name = {}
    offset = 0
    for op in runtime.graph.topological_sort():
        by_name[op.name] = cfg.all_tasks[offset:offset + op.task_num]
        offset += op.task_num
    assert offset == cfg.task_num
    return by_name


@pytest.mark.parametrize("phase,hot", [("F", False), ("R", False), ("B", False), ("F", True), ("R", True)])
@pytest.mark.parametrize("rank,depth", [(0, 0), (3, 8), (7, 0)])
def test_wave_ready_and_full_expert_fences(phase, hot, rank, depth):
    """Check both per-half records, new events, all-rank Push credits and guest buffer bindings."""
    spec = _spec(hot, rank, depth)
    opts = dict(forward=phase != "B", home_experts=6 if hot else None, row_only_input=phase == "F",
                packed_input=phase == "F", packet_row_offsets=phase == "F", packet_fold_empty=phase == "F")
    original = build_mxfp8_runtime(spec, **opts)
    candidate = build_mxfp8_runtime(spec, **opts, row_waves=True)
    cfg = candidate.config
    assert cfg.task_num == original.config.task_num + spec.local_experts * 128
    assert _transport(original) and _transport(original) == _transport(candidate)
    assert cfg.ready_event == original.config.ready_event
    assert cfg.event_capacity == original.config.event_capacity
    before, after = _stages(original), _stages(candidate)
    pipeline = ("up", "swiglu_quant", "down") if phase != "B" else ("da", "swiglu_grad_quant", "dx")
    for name in set(before) - set(pipeline):
        assert len(before[name]) == len(after[name])
        for base, task in zip(before[name], after[name]):
            if name in ("dw1", "dw2"):
                old = original.gmm_descriptors[128 * base.extra_value_0:128 * (base.extra_value_0 + 1)]
                new = candidate.gmm_descriptors[128 * task.extra_value_0:128 * (task.extra_value_0 + 1)]
                assert new == old
                task = type(task).from_buffer_copy(task)
                task.extra_value_0 = base.extra_value_0
            assert bytes(task) == bytes(base)
    context = MxProfileOwnerContext(spec)
    for expert in range(spec.local_experts):
        for wave in range(2):
            previous = None
            for index, name in enumerate(pipeline):
                width = 64 if index == 1 else 32
                op = candidate.graph.get_op(name)
                start = (2 * expert + wave) * width
                tasks = after[name][start:start + width]
                event, = {t.trigger_event for t in tasks}
                wait, = {t.dependent_event for t in tasks}
                if previous is not None:
                    assert previous == wait
                previous = event
                assert cfg.all_event_num_triggers[event] == (2 * width if index == 2 else width)
                for lane, task in enumerate(tasks):
                    base = before[name][expert * width + lane]
                    assert resolve_mx_profile_owner(op, task, context) == rank * spec.local_experts + expert
                    assert task.extra_value_1 == base.extra_value_1
                    assert bytes(task.inputs) == bytes(base.inputs)
                    if index == 1:
                        offset = 64 * task.extra_value_0
                        assert struct.unpack_from("<H", candidate.quant_descriptors, offset + 4) == (4,)
                        assert struct.unpack_from("<Q", candidate.quant_descriptors, offset + 56) == (1 + wave,)
                    else:
                        desc = MxGmmDescriptor.from_buffer_copy(candidate.gmm_descriptors, 128 * task.extra_value_0)
                        assert desc.version == 2 and desc.flags == 1 | ((wave + 1) << 2)
                        assert desc.group_list_offset == expert * 8 and desc.cube_index == lane
                if index == 0:
                    assert wait == before[name][expert * width].dependent_event
                if index == 2:
                    assert event == before[name][expert * width].trigger_event
    emitted = Counter(t.trigger_event for name in pipeline for t in after[name])
    assert len(emitted) == 5 * spec.local_experts
    assert all(cfg.all_event_num_triggers[k] == v for k, v in emitted.items())
    assert cfg.all_tasks[cfg.task_num].task_type == TaskType.TASK_TERMINATE


def test_row_wave_domains():
    """Refuse incompatible transport, backward schedule, or range records."""
    spec = _spec(False, 1, 0)
    for key, value in (("dispatch_mode", "pull"), ("schedule_policy", "builder_order")):
        with pytest.raises(ValueError, match="A5 Push"):
            build_mxfp8_runtime(replace(spec, **{key: value}), forward=True, row_waves=True)
    with pytest.raises(ValueError, match="dX priority"):
        build_mxfp8_runtime(_spec(True, 1, 0), forward=False, home_experts=6, gradient_helpers=True, row_waves=True)
    for wave in (-1, 3, False):
        with pytest.raises(ValueError):
            MxQuantDescriptor(5120, 0, row_wave=wave)


@pytest.mark.parametrize("ep", [8, 32, 48])
@pytest.mark.parametrize("packed", [True, False])
def test_input_waves_keep_probabilities_and_dispatch(ep, packed):
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    opts = dict(forward=True, home_experts=6, row_only_input=packed, packed_input=packed)
    full = build_mxfp8_runtime(spec, **opts)
    halves = build_mxfp8_runtime(spec, **opts, row_waves=True, split_input=True)
    assert _transport(full) == _transport(halves)
    before, after = _stages(full), _stages(halves)
    cfg = halves.config
    assert cfg.task_num == full.config.task_num + 192 * 7
    emitted = Counter()
    for j in range(7):
        for wave in range(2):
            previous = before['quant_x'][64 * j].dependent_event
            for op, count in [('quant_x', 64), ('up', 32), ('swiglu_quant', 64), ('down', 32)]:
                start = (2 * j + wave) * count
                tasks = after[op][start:start + count]
                event = tasks[0].trigger_event
                for task in tasks:
                    assert task.dependent_event == previous and task.trigger_event == event
                    emitted[event] += 1
                    if count == 64:
                        at = task.extra_value_0 * 64
                        version, = struct.unpack_from('<H', halves.quant_descriptors, at + 4)
                        port, stride, part = struct.unpack_from('<IQQ', halves.quant_descriptors, at + 44)
                        assert part == 1 + wave
                        if op == 'quant_x':
                            assert (version, port, stride) == (4, 0, 0)
                        else:
                            assert version == 5 and port > 0 and stride > 0
                previous = event
            assert previous == before['down'][32 * j].trigger_event
    assert len(emitted) == 7 * 7
    assert all(cfg.all_event_num_triggers[k] == v for k, v in emitted.items())


def test_rotated_projection_ownership_and_cached_plans(monkeypatch):
    resources = Resources.__new__(Resources)
    resources.spec = replace(_spec(True, 1, 0), num_experts=48)
    resources.workspace = SimpleNamespace(event_experts=56)
    resources._plans = OrderedDict()
    resources._plan_cache_size = 4
    resources._token_capacity = 4096
    monkeypatch.setenv('HYPER_MULTICORE_A5_MX_ROW_WAVES', 'stream_workers')
    key = 'HYPER_MULTICORE_A5_MX_CUBE_ROTATION'

    def select(mode):
        monkeypatch.setenv(key, mode)
        return resources.plan_for_capacity(65536, 'cpu', route_experts=56, guest_bands=True)

    original = select('off')
    forward = select('forward')
    both = select('both')
    assert select('off') is original
    assert select('forward') is forward
    assert select('both') is both
    assert original.backward.host.gmm_descriptors == forward.backward.host.gmm_descriptors
    assert both.forward.host.gmm_descriptors == forward.forward.host.gmm_descriptors
    for direction in ('forward', 'backward'):
        before = getattr(original, direction).host
        after = getattr(both, direction).host
        assert not before.config.schedule_info.get('mx_rotate_cubes')
        assert after.config.schedule_info['mx_rotate_cubes']
        assert before.quant_descriptors == after.quant_descriptors
        assert len(before.gmm_descriptors) == len(after.gmm_descriptors)
        assert before.gmm_descriptors != after.gmm_descriptors
        groups = {}
        for offset in range(0, len(before.gmm_descriptors), 128):
            old = MxGmmDescriptor.from_buffer_copy(before.gmm_descriptors, offset)
            new = MxGmmDescriptor.from_buffer_copy(after.gmm_descriptors, offset)
            slot = old.group_list_offset // 8
            lanes = groups.setdefault((slot, old.x_scale_position, old.flags), [])
            lanes.append(new.cube_index)
            if old.layout != 2:
                shift = slot * 8 + 4 * (old.n == 5120) + 16 * (old.flags >> 2 == 2)
                old.cube_index = (old.cube_index - shift) % 32
            assert bytes(old) == bytes(new)
        assert groups and all(sorted(x) == list(range(32)) for x in groups.values())
    with pytest.raises(ValueError, match='CUBE_ROTATION'):
        select('bad')


@pytest.mark.parametrize('tail', ['rows', 'tn', 'both'])
def test_mx_tail_keeps_matrix_contract(monkeypatch, tail):
    resources = Resources.__new__(Resources)
    resources.spec = replace(_spec(True, 1, 0), num_experts=48)
    resources.workspace = SimpleNamespace(event_experts=56)
    resources._plans = OrderedDict()
    resources._plan_cache_size = 4
    resources._token_capacity = 4096
    monkeypatch.setenv('HYPER_MULTICORE_A5_MX_ROW_WAVES', 'stream_workers')
    monkeypatch.setenv('HYPER_MULTICORE_A5_MX_CUBE_ROTATION', 'both')

    def plan(mode):
        monkeypatch.setenv('HYPER_MULTICORE_A5_MX_GMM_TAIL', mode)
        return resources.plan_for_capacity(65536, 'cpu', route_experts=56, guest_bands=True)

    stock, changed = plan('off'), plan(tail)
    assert stock is not changed and plan('off') is stock
    for attr in ('forward', 'backward'):
        before, after = (getattr(p, attr).host for p in (stock, changed))
        assert before.quant_descriptors == after.quant_descriptors
        assert before.gradient_ready_events == after.gradient_ready_events
        assert len(before.gmm_descriptors) == len(after.gmm_descriptors)
        altered = 0
        for offset in range(0, len(before.gmm_descriptors), 128):
            old = MxGmmDescriptor.from_buffer_copy(before.gmm_descriptors, offset)
            new = MxGmmDescriptor.from_buffer_copy(after.gmm_descriptors, offset)
            kind = 'tn' if old.layout == 2 else 'rows'
            if tail in ('both', kind):
                old.flags |= 1 << 4
                altered += 1
            assert bytes(old) == bytes(new)
        assert after.config.schedule_info.get('mx_tail_records', 0) == altered
        assert bool(altered) == (attr == 'backward' or tail != 'tn')
    with pytest.raises(ValueError, match='GMM_TAIL'):
        plan('bad')


def test_wave_plan_lifetime(monkeypatch):
    """A later wave request must not modify an already retained plan."""
    resources = Resources.__new__(Resources)
    resources.spec = _spec(False, 1, 0)
    resources._plans = OrderedDict()
    resources._plan_cache_size = 4
    resources._token_capacity = 4096
    key = "HYPER_MULTICORE_A5_MX_ROW_WAVES"
    plans = {}
    for mode in ("off", "stream_train"):
        monkeypatch.setenv(key, mode)
        plans[mode] = resources.plan_for_capacity(65536, "cpu")
        for attr, width in (("forward", 192), ("backward", 160)):
            base = getattr(plans["off"], attr).host.config.task_num
            expected = base + width * resources.spec.local_experts * int(mode == "stream_train")
            assert getattr(plans[mode], attr).host.config.task_num == expected
    monkeypatch.setenv(key, "off")
    assert resources.plan_for_capacity(65536, "cpu") is plans["off"]
    monkeypatch.setenv(key, "bad")
    with pytest.raises(ValueError, match="ROW_WAVES"):
        resources.plan_for_capacity(65536, "cpu")


@pytest.mark.parametrize('ep', [8, 32, 48])
def test_activation_waves_join_before_both_full_tn(ep):
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    options = dict(forward=False, home_experts=6, gradient_helpers=True)
    full = build_mxfp8_runtime(spec, **options)
    halves = build_mxfp8_runtime(spec, **options, split_activation=True)
    before, after = _stages(full), _stages(halves)
    assert halves.gradient_ready_events == full.gradient_ready_events
    assert _transport(full) == _transport(halves)
    cfg = halves.config
    assert cfg.task_num == full.config.task_num + 160 * 7
    for j in range(7):
        start = 2 * j
        first = after['quant_dy'][start * 64]
        second = after['quant_dy'][(start + 1) * 64]
        assert first.dependent_event == before['quant_dy'][j * 64].dependent_event
        assert second.dependent_event == first.trigger_event != second.trigger_event
        assert cfg.all_event_num_triggers[second.trigger_event] == 64
        for wave in (start, start + 1):
            quant = after['quant_dy'][wave * 64]
            da = after['da'][wave * 32]
            swiglu = after['swiglu_grad_quant'][wave * 64]
            assert da.dependent_event == quant.trigger_event
            assert swiglu.dependent_event == da.trigger_event
            assert swiglu.trigger_event == after['swiglu_grad_quant'][start * 64].trigger_event
            assert cfg.all_event_num_triggers[swiglu.trigger_event] == 128
            assert swiglu.task_type != TaskType.TASK_BEGIN_TASK_GRAPH
        assert all(t.dependent_event == second.trigger_event for t in after['dw2'][j * 32:(j + 1) * 32])
        assert all(t.dependent_event == swiglu.trigger_event for t in after['dw1'][j * 32:(j + 1) * 32])
        for k in ('dw2', 'dw1', 'dx'):
            assert len(before[k]) == len(after[k]) == 7 * 32
            assert before[k][j * 32].trigger_event == after[k][j * 32].trigger_event
    assert cfg.all_tasks[cfg.task_num].task_type == TaskType.TASK_TERMINATE


@pytest.mark.parametrize("ep", [8, 32, 48])
@pytest.mark.parametrize("phase", ["F", "R", "B"])
def test_windowed_quantization_queue_keeps_producers_before_consumers(ep, phase):
    """Issue one half of lookahead. The adjacent expert never gates the first activation."""
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    forward = phase != "B"
    options = dict(forward=forward, home_experts=6, row_only_input=phase == "F", packed_input=phase == "F",
                   row_waves=forward, split_input=forward, split_activation=not forward, gradient_helpers=not forward)
    base = build_mxfp8_runtime(spec, **options)
    current = build_mxfp8_runtime(spec, wave_lookahead=True, **options)
    assert base.quant_descriptors == current.quant_descriptors
    assert base.gmm_descriptors == current.gmm_descriptors
    assert base.gradient_ready_events == current.gradient_ready_events
    assert _transport(base) == _transport(current)
    queues = explain_schedule(current.config)["queues"]
    original = explain_schedule(base.config)["queues"]
    stages = current.config.schedule_info['stages']
    q = stages['quant_input'][0]
    a = stages['activation' if forward else 'activation_grad'][0]
    order = [q]
    for i in range(14):
        if i + 1 < 14:
            order.append(q + (i + 1) * 64)
        order.append(a + i * 64)
    work = [start + lane for start in order for lane in range(64)]
    for before, after in zip(original, queues):
        if after['kind'] != 'aiv' or after['worker'] % 2:
            assert before == after
            continue
        lane = after['worker'] // 2 - 4
        assert after["tasks"] == (work[lane::28] if lane >= 0 else [])
    with pytest.raises(ValueError, match="paired quantization"):
        build_mxfp8_runtime(spec, forward=True, home_experts=6, row_waves=True, wave_lookahead=True)


@pytest.mark.parametrize("ep", [8, 48])
@pytest.mark.parametrize("phase", ["F", "R", "B"])
def test_direct_quant_workers(ep, phase):
    """One complete set of workers per half. Preserve all full-K joins and QP owners."""
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    forward = phase != "B"
    opts = dict(forward=forward, home_experts=6, row_only_input=phase == "F", packed_input=phase == "F",
                row_waves=forward, split_input=forward, split_activation=not forward, gradient_helpers=not forward,
                wave_lookahead=True)
    ref, obj = [build_mxfp8_runtime(spec, direct_workers=k, **opts) for k in (False, True)]
    cfg = obj.config
    validate_mega_kernel_diagnostic_contract(obj.graph, cfg, 68)
    assert cfg.schedule_info["mx_direct_workers"] == 28
    assert ref.config.task_num - cfg.task_num == 7 * 4 * (64 - 28)
    assert obj.gmm_descriptors == ref.gmm_descriptors
    assert obj.gradient_ready_events == ref.gradient_ready_events
    assert _transport(obj) == _transport(ref)
    assert len(obj.quant_descriptors) == 7 * 4 * 28 * 64
    before, after = _stages(ref), _stages(obj)
    for role in before:
        if role not in ("quant_x", "quant_dy", "swiglu_quant", "swiglu_grad_quant"):
            assert [(t.dependent_event, t.trigger_event) for t in before[role]] == [
                (t.dependent_event, t.trigger_event) for t in after[role]]
            continue
        for index, task in enumerate(after[role]):
            part, lane = divmod(index, 28)
            offset = task.extra_value_0 * 64
            assert struct.unpack_from("<III", obj.quant_descriptors, offset + 12) == (part // 2, lane, 28)
            assert struct.unpack_from("<Q", obj.quant_descriptors, offset + 56) == (1 + part % 2,)
            prev = before[role][part * 64]
            assert (task.dependent_event, task.trigger_event) == (prev.dependent_event, prev.trigger_event)
            count = cfg.all_event_num_triggers[task.trigger_event]
            assert count in (28, 56) and count * 64 == ref.config.all_event_num_triggers[prev.trigger_event] * 28
    stages = cfg.schedule_info["stages"]
    q = stages["quant_input"][0]
    a = stages["activation" if forward else "activation_grad"][0]
    order = [q]
    for part in range(14):
        if part < 13:
            order.append(q + (part + 1) * 28)
        order.append(a + part * 28)
    for row in explain_schedule(cfg)["queues"]:
        if row["kind"] == "aiv" and row["worker"] % 2 == 0:
            lane = row["worker"] // 2 - 4
            assert row["tasks"] == ([start + lane for start in order] if lane >= 0 else [])
    with pytest.raises(ValueError, match="direct workers"):
        build_mxfp8_runtime(spec, direct_workers=True, **dict(opts, wave_lookahead=False))


@pytest.mark.parametrize("ep", [8, 16, 48, 64])
@pytest.mark.parametrize("packed", [True, False])
def test_guest_bands_between_home_waves(ep, packed):
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    opts = dict(forward=True, home_experts=6, row_only_input=packed, packed_input=packed, row_waves=True,
                split_input=True, direct_workers=True, wave_lookahead=True)
    with pytest.raises(ValueError, match="Interleaving"):
        build_mxfp8_runtime(spec, interleave_guest=True, **opts)
    base, new = [build_mxfp8_runtime(spec, interleave_guest=flag, guest_bands=True, **opts).config
                 for flag in (False, True)]
    order = (0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 13, 10, 11)
    assert new.schedule_info["mx_forward_wave_order"] == order
    assert new.task_num == base.task_num
    assert bytes(new.all_tasks) == bytes(base.all_tasks)
    assert bytes(new.all_event_num_triggers) == bytes(base.all_event_num_triggers)
    stages = new.schedule_info["stages"]
    for a, b in zip(explain_schedule(base)["queues"], explain_schedule(new)["queues"], strict=True):
        assert sorted(a["tasks"]) == sorted(b["tasks"])
        if not b["tasks"]:
            continue
        if b["kind"] == "aiv" and b["worker"] % 2:
            last = (-1, -1)
            for tid in b["tasks"]:
                if tid == new.task_num:
                    assert b["tasks"][-1] == tid
                    continue
                idx = tid if tid < 8 * ep else tid - new.task_num + 8 * ep
                wave = 13 if idx >= 7 * ep else 2 * (idx % 7)
                position = (int(tid >= 8 * ep), order.index(wave))
                assert position >= last
                last = position
            continue
        front, back = ("up", "down") if b["kind"] == "aic" else ("quant_input", "activation")
        lane = b["worker"] if front == "up" else b["worker"] // 2 - 4
        width = stages[front][1] // 14
        projected = [(stages[front][0] + wave * width + lane, stages[back][0] + wave * width + lane)
                     for wave in order]
        expected = [projected[0][0]]
        for i, (_, end) in enumerate(projected):
            if i + 1 < len(order):
                expected.append(projected[i + 1][0])
            expected.append(end)
        assert b["tasks"] == expected


@pytest.mark.parametrize("ep", [8, 16, 48, 64])
@pytest.mark.parametrize("phase", ["F", "R", "B"])
def test_home_prefix_keeps_one_task_and_two_ordered_fences(ep, phase):
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    forward = phase != "B"
    opts = dict(forward=forward, home_experts=6, row_only_input=phase == "F", packed_input=phase == "F",
                row_waves=forward, split_input=forward, split_activation=not forward, gradient_helpers=not forward,
                direct_workers=True, wave_lookahead=True, guest_bands=True, independent_dx=not forward)
    original = build_mxfp8_runtime(spec, **opts)
    runtime = build_mxfp8_runtime(spec, home_prefix=True, **opts)
    cfg = runtime.config
    assert cfg.schedule_info["mx_home_prefix"]
    assert runtime.gradient_ready_events == original.gradient_ready_events
    assert explain_schedule(cfg)["queues"] == explain_schedule(original.config)["queues"]
    start, count = cfg.schedule_info["stages"]["quant_input"]
    assert count == 7 * 56
    tasks = cfg.all_tasks
    tails = set()
    for j in range(6):
        front = (ep - 1) * 7 + j + 1
        tail = tasks[start + j * 56 + 28].dependent_event
        assert cfg.all_event_num_triggers[tail] == ep
        assert tail > 7 * ep and tail not in tails
        tails.add(tail)
        for lane in range(28):
            assert tasks[start + j * 56 + lane].dependent_event == front
            assert tasks[start + j * 56 + 28 + lane].dependent_event == tail
        for i in range(j, ep * 7, 7):
            assert tasks[i].task_index == tasks[i].inputs[3].base_ptr_offset == i
            assert tasks[i].trigger_event == i + 1
            assert tasks[i].extra_value_0 == (1 << 30) | tail
    for i in [*range(6, ep * 7, 7), *range(ep * 7, ep * 8)]:
        assert bytes(tasks[i]) == bytes(original.config.all_tasks[i])
    with pytest.raises(ValueError, match="prefixes"):
        build_mxfp8_runtime(spec, home_prefix=True, local_stripes='both', **opts)


@pytest.mark.parametrize("ep", [8, 48, 64])
@pytest.mark.parametrize("phase", ["F", "R", "B"])
@pytest.mark.parametrize("sparse", [False, True])
def test_two_guest_bands_have_disjoint_arrival_and_return_events(ep, phase, sparse):
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    forward = phase != "B"
    opts = dict(forward=forward, home_experts=6, row_only_input=phase == "F", packed_input=phase == "F",
                row_waves=forward, split_input=forward, split_activation=not forward, gradient_helpers=not forward,
                direct_workers=True, wave_lookahead=True, local_empty=sparse)
    base, candidate = [build_mxfp8_runtime(spec, guest_bands=bands, **opts) for bands in (False, True)]
    cfg = candidate.config
    assert cfg.schedule_info["mx_guest_bands"]
    assert base.gradient_ready_events == candidate.gradient_ready_events
    assert cfg.task_num == base.config.task_num + 2 * ep
    tasks = cfg.all_tasks[:cfg.task_num]
    queues = explain_schedule(cfg)["queues"]
    owner = {tid: (q["kind"], q["worker"], i) for q in queues for i, tid in enumerate(q["tasks"])}
    assert sorted(owner) == list(range(cfg.task_num + 1))  # includes the final termination fence
    stages = cfg.schedule_info["stages"]
    start, count = stages['quant_input']
    q0 = start + count - 56
    q1 = q0 + 28
    event = tasks[q1].dependent_event
    assert event != tasks[q0].dependent_event == ep * 7
    assert cfg.all_event_num_triggers[event] == ep
    for i in range(28):
        assert tasks[q1 + i].dependent_event == event
        assert owner[q0 + i][:2] == owner[q1 + i][:2] and owner[q0 + i][2] < owner[q1 + i][2]
    if forward:
        start, count = stages["down"]
        down = [tasks[start + count - width].trigger_event for width in (64, 32)]
        assert down[0] != down[1] and all(cfg.all_event_num_triggers[e] == 32 for e in down)
    else:
        start, count = stages["dw_down"]
        assert all(tasks[i].dependent_event == tasks[q1].trigger_event for i in range(start + count - 32, start + count))
    for peer in range(ep):
        for base_id in (0, cfg.task_num - 8 * ep):
            a, b = base_id + peer * 7 + 6, base_id + 7 * ep + peer
            one, two = tasks[a], tasks[b]
            assert owner[a][:2] == owner[b][:2] and owner[a][2] < owner[b][2]
            assert one.task_index == two.task_index == 7 * peer + 6
            assert all(two.inputs[j].base_ptr_offset == ep * 7 + peer for j in (0, 2, 3))
            if base_id:
                assert one.trigger_event == two.trigger_event
                assert cfg.all_event_num_triggers[two.trigger_event] == 8 * ep
                if forward:
                    assert [one.dependent_event, two.dependent_event] == down
                else:
                    assert one.dependent_event == two.dependent_event
            else:
                assert one.trigger_event == 7 * (peer + 1) and two.trigger_event == event
                assert one.extra_value_0 == two.extra_value_0 == ((15 if forward else 16) if sparse else 0)


@pytest.mark.parametrize("ep", [8, 48, 64])
def test_guest_dx_releases_only_produced_rows(ep):
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    opts = dict(forward=False, home_experts=6, split_activation=True, gradient_helpers=True,
                direct_workers=True, wave_lookahead=True, guest_bands=True)
    base = build_mxfp8_runtime(spec, **opts)
    run = build_mxfp8_runtime(spec, split_dx=True, **opts)
    cfg = run.config
    assert cfg.schedule_info["mx_guest_dx_bands"]
    assert run.gradient_ready_events == base.gradient_ready_events
    assert cfg.task_num == base.config.task_num + 7 * 32
    stages, before = _stages(run), _stages(base)
    assert len(stages['dx']) == 7 * 64
    queues = explain_schedule(cfg)["queues"]
    owner = {tid: (q["kind"], q["worker"], i) for q in queues for i, tid in enumerate(q["tasks"])}
    assert sorted(owner) == list(range(cfg.task_num + 1))
    first_dx = cfg.schedule_info['stages']['dx'][0]
    for e in range(7):
        target = stages['dw1'][e * 32].trigger_event
        work = stages['dx'][e * 64:(e + 1) * 64]
        assert {t.dependent_event for t in work} == {target} == {
            t.dependent_event for t in before['dx'][e * 32:(e + 1) * 32]}
        for lane in range(32):
            a = owner[first_dx + e * 64 + lane]
            b = owner[first_dx + e * 64 + 32 + lane]
            assert a[:2] == b[:2] and a[2] + 1 == b[2]
        events = [work[i].trigger_event for i in (0, 32)]
        assert all(t.trigger_event == events[i // 32] for i, t in enumerate(work))
        assert len(set(events)) == (2 if e == 6 else 1)
        assert all(cfg.all_event_num_triggers[k] == (32 if e == 6 else 64) for k in events)
        for peer in range(ep):
            assert stages['combine'][7 * peer + e].dependent_event == events[0]
            if e == 6:
                assert stages['combine'][7 * ep + peer].dependent_event == events[1]
    with pytest.raises(ValueError, match='guest bands'):
        build_mxfp8_runtime(spec, split_dx=True, **dict(opts, guest_bands=False))


@pytest.mark.parametrize("ep", [8, 16, 32, 48])
@pytest.mark.parametrize("phase", ["F", "R", "B"])
@pytest.mark.parametrize("selection", ["combine", "both", "dispatch"])
def test_local_copy_stripes_preserve_remote_order_and_dependencies(ep, phase, selection):
    spec = replace(_spec(True, ep - 2, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    forward = phase != "B"
    opts = dict(forward=forward, home_experts=6, row_only_input=phase == "F", packed_input=phase == "F",
                row_waves=forward, split_input=forward, split_activation=not forward, gradient_helpers=not forward,
                direct_workers=True, wave_lookahead=True, guest_bands=True)
    base, variant = [build_mxfp8_runtime(spec, local_stripes=key, **opts) for key in ("off", selection)]
    assert variant.gradient_ready_events == base.gradient_ready_events
    cfg = variant.config
    queues = explain_schedule(cfg)["queues"]
    owners = {i: q["worker"] for q in queues for i in q["tasks"]}
    assert sorted(owners) == list(range(cfg.task_num + 1))
    def remote(runtime):
        result = {}
        for q in explain_schedule(runtime.config)["queues"]:
            transfers = []
            for i in q["tasks"]:
                t = runtime.config.all_tasks[i]
                if t.task_type != TaskType.TASK_SHMEM_PUT_MEM_SIGNAL:
                    continue
                if t.task_index // (t.task_split_num // ep) != spec.rank_id:
                    transfers.append(bytes(t))
            if transfers:
                result[q["worker"]] = transfers
        return result
    assert remote(variant) == remote(base)
    for name, port in (("dispatch", 4), ("combine", 15 if forward else 16)):
        stripes = 8 if selection in ("both", name) else 1
        tasks = [(i, t) for i, t in enumerate(cfg.all_tasks[:cfg.task_num])
                 if t.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL and t.inputs[3].input_position == port]
        assert len(tasks) == (ep + stripes - 1) * 8
        for j in range(8):
            offset = spec.rank_id * 7 + j if j < 7 else 7 * ep + spec.rank_id
            tiles = [(i, t) for i, t in tasks if t.inputs[3].base_ptr_offset == offset]
            assert len(tiles) == stripes and len({owners[i] for i, _ in tiles}) == stripes
            assert len({(t.trigger_event, t.dependent_event) for _, t in tiles}) == 1
            event = tiles[0][1].trigger_event
            assert cfg.all_event_num_triggers[event] == (ep + stripes - 1) * (1 if name == "dispatch" else 8)
            for index, (_, t) in enumerate(tiles):
                assert all(t.inputs[k].base_ptr_offset == offset for k in (0, 2, 3))
                assert t.task_split_num == spec.num_experts * stripes
                assert t.task_split_value == 4096 // stripes
                assert t.task_index == (spec.rank_id * 7 + min(j, 6)) * stripes + index


@pytest.mark.parametrize("ep", [8, 16, 32, 48, 64])
@pytest.mark.parametrize("local", ["off", "both"])
def test_second_team_owns_no_token_or_math_task(ep, local):
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    opts = dict(forward=False, home_experts=6, gradient_helpers=True, split_activation=True,
                wave_lookahead=True, direct_workers=True, guest_bands=True, local_stripes=local)
    control, dedicated = [build_mxfp8_runtime(spec, **opts, reserve_return=flag) for flag in (False, True)]
    assert dedicated.gradient_ready_events == control.gradient_ready_events
    assert dedicated.config.schedule_info["mx_return_workers"] == (3, 5, 7, 9)
    assert "mx_return_workers" not in control.config.schedule_info
    peers = {}
    for q in explain_schedule(dedicated.config)["queues"]:
        for i in q["tasks"]:
            task = dedicated.config.all_tasks[i]
            assert bytes(task) == bytes(control.config.all_tasks[i])
            if q["kind"] != "aiv":
                continue
            assert q["worker"] not in (3, 5, 7, 9)
            if task.task_type == TaskType.TASK_TERMINATE:
                assert q["worker"] == 1
            if task.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL:
                peer = task.task_index // (task.task_split_num // ep)
                if peer != spec.rank_id:
                    assert peers.setdefault(peer, q["worker"]) == q["worker"]
    assert set(peers) == set(range(ep)) - {spec.rank_id}
    with pytest.raises(ValueError, match="Reserved return workers"):
        build_mxfp8_runtime(spec, forward=False, home_experts=6, gradient_helpers=True, reserve_return=True)


def test_two_guest_bands_require_lane_order():
    spec = replace(_spec(True, 3, 1), apply_probs_before_fc2=True)
    with pytest.raises(ValueError, match='FIFO'):
        build_mxfp8_runtime(spec, forward=False, home_experts=6, gradient_helpers=True, direct_workers=True,
                            split_activation=True, wave_lookahead=True, guest_bands=True)


@pytest.mark.parametrize("ep", [8, 48])
@pytest.mark.parametrize("phase", ["F", "R", "B"])
def test_receiver_credits_only_mark_unsplit_dispatch(ep, phase):
    """Every self task has the original per-slot event, regardless of its own row count."""
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    forward = phase != "B"
    opts = dict(forward=forward, home_experts=6, row_only_input=phase == "F", packed_input=phase == "F",
                row_waves=forward, split_input=forward, split_activation=not forward, gradient_helpers=not forward,
                direct_workers=True, wave_lookahead=True)
    baseline, candidate = [build_mxfp8_runtime(spec, local_empty=k, **opts) for k in (False, True)]
    base, cfg = baseline.config, candidate.config
    assert cfg.schedule_info["mx_local_empty_dispatch"]
    assert bytes(cfg.all_event_num_triggers) == bytes(base.all_event_num_triggers)
    assert explain_schedule(cfg)["queues"] == explain_schedule(base)["queues"]
    assert baseline.gradient_ready_events == candidate.gradient_ready_events
    assert cfg.task_num == base.task_num
    for i in range(cfg.task_num):
        task = cfg.all_tasks[i]
        if i < ep * 7:
            assert task.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL
            assert task.inputs[3].input_position == 4 and task.inputs[3].base_ptr_offset == i
            assert task.trigger_event == i + 1 and cfg.all_event_num_triggers[i + 1] == ep
            assert task.extra_value_0 == (15 if forward else 16)
            task.extra_value_0 = 0
        assert bytes(task) == bytes(base.all_tasks[i])
    with pytest.raises(ValueError, match="Local empty"):
        build_mxfp8_runtime(replace(spec, dispatch_split=2048), local_empty=True, **opts)


@pytest.mark.parametrize("ep", [8, 48])
@pytest.mark.parametrize("phase", ["F", "R", "B"])
def test_ready_head_interval(ep, phase):
    """Only admission polling changes. The task waits and ready generation are identical."""
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    forward = phase != "B"
    opts = dict(forward=forward, home_experts=6, row_only_input=phase == "F", packed_input=phase == "F",
                row_waves=forward, split_input=forward, split_activation=not forward, gradient_helpers=not forward,
                wave_lookahead=True)
    ref, obj = [build_mxfp8_runtime(spec, ready_head=k, **opts) for k in (False, True)]
    base, cfg = ref.config, obj.config
    assert cfg.schedule_info["mx_ready_head_us"] == 5
    assert cfg.ready_event == base.ready_event and cfg.ready_event > 0
    assert cfg.completion_event == base.completion_event == 0
    assert bytes(cfg.all_tasks) == bytes(base.all_tasks)
    assert bytes(cfg.all_event_num_triggers) == bytes(base.all_event_num_triggers)
    assert ref.gmm_descriptors == obj.gmm_descriptors and ref.quant_descriptors == obj.quant_descriptors
    assert ref.gradient_ready_events == obj.gradient_ready_events
    assert explain_schedule(cfg)["queues"] == explain_schedule(base)["queues"]
    assert all((q.wait_mode, q.poll_interval_us) == (1, 10) for q in base.worker_queues)
    assert all((q.wait_mode, q.poll_interval_us, q.ready_depth) == (0, 5, 0) for q in cfg.worker_queues)
    with pytest.raises(ValueError, match="FIFO"):
        build_mxfp8_runtime(replace(spec, ready_depth=2), ready_head=True, **opts)


@pytest.mark.parametrize("phase", ["F", "R", "B"])
@pytest.mark.parametrize("ep", [8, 48])
def test_diagnostic_wave_ports(phase, ep):
    """Both halves of each home or guest projection bind its original operands."""
    forward = phase != "B"
    packed = phase == "F"
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    plan = build_mxfp8_runtime(
        spec, forward=forward, home_experts=6, gradient_helpers=not forward, row_only_input=packed,
        packed_input=packed, packet_row_offsets=packed, packet_fold_empty=packed,
        row_waves=forward, split_input=forward, split_activation=not forward, wave_lookahead=True,
    )
    validate_mega_kernel_diagnostic_contract(plan.graph, plan.config, 68)
    tasks = _stages(plan)["up" if forward else "da"]
    # Even the second wave of the last home expert must reject a guest weight.
    tasks[6 * 64 - 1].inputs[1].input_position = tasks[6 * 64].inputs[1].input_position
    with pytest.raises(ValueError, match="input1 parameter position disagrees"):
        validate_mega_kernel_diagnostic_contract(plan.graph, plan.config, 68)


@pytest.mark.parametrize('ep', [8, 16, 48, 64])
@pytest.mark.parametrize('phase,prefix,stripes', [('F', False, 'off'), ('R', True, 'combine')])
def test_home_output_keeps_one_push_per_peer_and_both_fences(ep, phase, prefix, stripes):
    spec = replace(_spec(True, ep - 1, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    opts = dict(forward=True, home_experts=6, row_only_input=phase == 'F', packed_input=phase == 'F',
                row_waves=True, split_input=True, direct_workers=True, wave_lookahead=True,
                guest_bands=True, home_prefix=prefix, local_stripes=stripes)
    base, new = [build_mxfp8_runtime(spec, home_output=x, **opts).config for x in (False, True)]
    assert new.schedule_info['mx_home_output']
    assert 'mx_home_output' not in base.schedule_info
    assert explain_schedule(new)['queues'] == explain_schedule(base)['queues']
    assert new.task_num == base.task_num
    down = new.schedule_info['stages']['down'][0]
    tasks = new.all_tasks
    n = 0
    independent = set()
    for slot in range(6):
        base_id = down + 64 * slot
        first, second = (tasks[base_id + k].trigger_event for k in (0, 32))
        assert first != second and second == base.all_tasks[base_id].trigger_event
        independent.update([first, second])
        assert new.all_event_num_triggers[first] == new.all_event_num_triggers[second] == 32
        for lane in range(32):
            assert tasks[base_id + lane].trigger_event == first
            assert tasks[base_id + lane + 32].trigger_event == second
        for i in range(new.task_num):
            t, orig = tasks[i], base.all_tasks[i]
            if t.num_inputs != 4 or t.inputs[3].input_position != 15:
                continue
            index = t.inputs[3].base_ptr_offset
            if index >= ep * 7 or index % 7 == 6 or index // 7 == ep - 1:
                assert bytes(t) == bytes(orig)
                continue
            if index % 7 != slot:
                continue
            assert t.task_index == index and t.task_split_num == 7 * ep
            assert t.num_outputs == 1 and t.outputs[0].input_position == 12
            assert t.inputs[1].data_type == 2
            assert [t.inputs[q].input_position for q in range(4)] == [13, 11, 14, 15]
            assert all(t.inputs[q].base_ptr_offset == index for q in (0, 2, 3))
            assert t.dependent_event == first and orig.dependent_event == second
            assert t.extra_value_0 == ((1 << 29) | second)
            assert orig.trigger_event == t.trigger_event
            assert base.all_event_num_triggers[t.trigger_event] == new.all_event_num_triggers[t.trigger_event]
            n += 1
    assert len(independent) == 12 and n == 6 * (ep - 1)
    # These events must be triggered exclusively by the expected Cube lanes.
    assert all(t.trigger_event not in independent for i, t in enumerate(tasks[:new.task_num])
               if not down <= i < down + 6 * 64)
    with pytest.raises(ValueError, match='Home output'):
        build_mxfp8_runtime(spec, home_output=True, **dict(opts, guest_bands=False, home_prefix=False))


def test_output_wave_cache_and_backward_are_independent(monkeypatch):
    resources = Resources.__new__(Resources)
    resources.spec = replace(_spec(True, 1, 0), num_experts=48)
    resources.workspace = SimpleNamespace(event_experts=56)
    resources._plans = OrderedDict()
    resources._plan_cache_size = 4
    resources._token_capacity = 4096
    monkeypatch.setenv('HYPER_MULTICORE_A5_MX_ROW_WAVES', 'stream_workers')

    def plan(mode):
        monkeypatch.setenv('HYPER_MULTICORE_A5_MX_OUTPUT_WAVES', mode)
        return resources.plan_for_capacity(65536, 'cpu', route_experts=56, guest_bands=True)

    base = plan('off')
    trial = plan('home')
    assert trial is not base and base is plan('off') and trial is plan('home')
    assert trial.forward.host.config.schedule_info['mx_home_output']
    assert explain_schedule(trial.backward.host.config) == explain_schedule(base.backward.host.config)
    with pytest.raises(ValueError, match='OUTPUT_WAVES'):
        plan('split')


@pytest.mark.parametrize("hot", [False, True])
@pytest.mark.parametrize("phase", ["F", "R", "B"])
def test_striped_put_keeps_original_payload_events_and_peer_owners(hot, phase):
    spec = replace(_spec(hot, 1, 0), apply_probs_before_fc2=True)
    opts = dict(forward=phase != "B", home_experts=6 if hot else None,
                gradient_helpers=hot and phase == "B")
    if hot:
        opts.update(guest_bands=True, home_prefix=True, home_output=phase != "B", direct_workers=True,
                    row_waves=phase != "B", split_input=phase != "B", split_activation=phase == "B",
                    wave_lookahead=True, split_dx=phase == "B")
    if phase == "F":
        opts.update(row_only_input=True, packed_input=True, packet_row_offsets=True, packet_fold_empty=True)
    ref = build_mxfp8_runtime(spec, **opts)
    striped = build_mxfp8_runtime(spec, put="stripe", **opts)
    assert striped.config.schedule_info["mx_second_qp"] == (5 if hot else 1)
    assert bytes(striped.config.all_event_num_triggers) == bytes(ref.config.all_event_num_triggers)
    for name in ("dispatch", "combine"):
        for a, b in zip(_stages(ref)[name], _stages(striped)[name], strict=True):
            assert b.extra_value_1 == a.extra_value_1 | (1 << 7) | ((1 << 9) if hot else 0)
            b.extra_value_1 = a.extra_value_1
            assert bytes(a) == bytes(b)
    assert _transport(ref) == _transport(striped)


def test_striped_put_rejects_incompatible_transports():
    for spec in (replace(_spec(False, 0, 0), transport_engine="mte"),
                 replace(_spec(False, 0, 0), dispatch_mode="pull")):
        with pytest.raises(ValueError, match="UDMA Push"):
            build_mxfp8_runtime(spec, forward=True, put="stripe")


def test_striped_put_cache_checks_bound_qps(monkeypatch):
    from hyper_multicore import shmem
    resources = Resources.__new__(Resources)
    resources.spec = replace(_spec(True, 1, 0), num_experts=48)
    resources.workspace = SimpleNamespace(event_experts=56)
    resources._plans = OrderedDict()
    resources._plan_cache_size = 4
    resources._token_capacity = 4096
    config = dict(data_engine="mte_udma", udma_qp_num=5)
    monkeypatch.setattr(shmem, "debug_state", lambda: {"config": config})
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "8")
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_ROW_WAVES", "stream_workers")

    def select(mode):
        monkeypatch.setenv("HYPER_MULTICORE_A5_MX_PUT", mode)
        return resources.plan_for_capacity(65536, "cpu", route_experts=56, guest_bands=True)

    original = select("off")
    with pytest.raises(ValueError, match="QP5"):
        select("stripe")
    config["udma_qp_num"] = 8
    striped = select("stripe")
    assert striped is not original
    assert select("off") is original
    assert select("stripe") is striped
    for phase in ("forward", "backward"):
        assert getattr(striped, phase).host.config.schedule_info["mx_second_qp"] == 5


@pytest.mark.parametrize('ep,rank', [(2, 0), (8, 7), (16, 8), (48, 11), (64, 63)])
@pytest.mark.parametrize('early', [1, 2])
def test_early_dispatch_heads_keep_peer_owner_and_original_credits(ep, rank, early):
    local = 7
    spec = replace(_spec(True, rank, 0), ep_size=ep, num_experts=ep * local, apply_probs_before_fc2=True)
    opts = dict(forward=True, home_experts=6, guest_bands=True, home_prefix=True, home_output=True,
                row_waves=True, split_input=True, wave_lookahead=True, direct_workers=True, put='stripe')
    baseline = build_mxfp8_runtime(spec, **opts)
    after = build_mxfp8_runtime(spec, early_heads=early, **opts)
    cfg = after.config
    assert cfg.schedule_info['mx_early_heads'] == early
    assert cfg.all_event_num_triggers[:] == baseline.config.all_event_num_triggers[:]
    assert baseline.gradient_ready_events == after.gradient_ready_events
    assert baseline.gmm_descriptors == after.gmm_descriptors
    assert baseline.quant_descriptors == after.quant_descriptors
    head, tail = 1 << 28, 1 << 27
    extra = early * (ep - 1)
    count = ep * (local + 1)
    assert cfg.task_num == baseline.config.task_num + extra
    # Restore the old task ids by dropping only suffix tasks. The order of
    # every other task on every compute and transfer worker must be unchanged.
    before = explain_schedule(baseline.config)['queues']
    copies = Counter()
    for q, original in zip(explain_schedule(cfg)['queues'], before, strict=True):
        previous, opened, has_tail = [], {}, False
        for tid in q['tasks']:
            if tid >= count + extra:
                previous.append(tid - extra)
                continue
            t = cfg.all_tasks[tid]
            peer, slot = divmod(t.task_index, local)
            if tid < count:
                previous.append(tid)
                if peer == spec.rank_id or slot >= early:
                    assert not t.extra_value_0 & (head | tail)
                    continue
                assert t.extra_value_0 & (head | tail) == head
                assert not has_tail
                opened[t.task_index] = t
            else:
                assert t.extra_value_0 & (head | tail) == tail
                has_tail = True
                first = opened.pop(t.task_index)
                assert first.extra_value_0 ^ t.extra_value_0 == head | tail
                assert first.trigger_event == t.trigger_event and first.dependent_event == t.dependent_event
                assert first.extra_value_1 == t.extra_value_1
                copies[peer, slot] += 1
        assert not opened and previous == original['tasks']
    assert copies == Counter((p, j) for p in range(ep) if p != rank for j in range(early))
    with pytest.raises(ValueError, match='Early heads'):
        build_mxfp8_runtime(spec, **dict(opts, home_prefix=False, early_heads=early))

    with pytest.raises(ValueError, match='Early heads'):
        build_mxfp8_runtime(spec, **dict(opts, early_heads=3))


@pytest.mark.parametrize('ep', [8, 16, 48, 64])
@pytest.mark.parametrize('phase', ['F', 'R', 'B', 'splitB', 'earlyF', 'earlyR'])
@pytest.mark.parametrize('put', ['off', 'stripe'])
def test_remote_combine_drains_only_after_final_guest_band(ep, phase, put):
    rank = ep // 2
    spec = replace(_spec(True, rank, 0), ep_size=ep, num_experts=ep * 7, apply_probs_before_fc2=True)
    early = phase.startswith('early')
    phase = phase.removeprefix('early')
    forward = phase in ('F', 'R')
    opts = dict(forward=forward, home_experts=6, gradient_helpers=not forward,
                row_waves=forward, split_input=forward, split_activation=not forward,
                row_only_input=phase == 'F', packed_input=phase == 'F',
                direct_workers=True, wave_lookahead=True, guest_bands=True, home_prefix=True,
                local_stripes='combine' if phase in ('F', 'splitB') else 'off',
                home_output=forward, early_heads=2 if early else 0, split_dx=phase == 'splitB')
    ref, alt = [build_mxfp8_runtime(spec, peer_drain=x, put=put, **opts).config for x in (False, True)]
    assert alt.schedule_info['mx_peer_drain'] and 'mx_peer_drain' not in ref.schedule_info
    queues = explain_schedule(alt)['queues']
    assert queues == explain_schedule(ref)['queues']
    assert list(alt.all_event_num_triggers) == list(ref.all_event_num_triggers)
    seen = {peer: [] for peer in range(ep) if peer != rank}
    for q in queues:
        for i in q['tasks']:
            t, src = alt.all_tasks[i], ref.all_tasks[i]
            if t.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL and t.inputs[3].input_position == 4:
                assert not t.extra_value_0 & (1 << 26)
            peer = t.task_index // max(t.task_split_num // ep, 1)
            if t.num_inputs == 4 and t.inputs[3].input_position == (15 if forward else 16) and peer != rank:
                assert q['kind'] == 'aiv' and q['queue_ready_lookahead'] == 0
                assert t.extra_value_0 == (src.extra_value_0 | (1 << 26))
                assert t.extra_value_1 & 640 == (640 if put == 'stripe' else 0)
                seen[peer].append((q['worker'], t.inputs[3].base_ptr_offset, t.trigger_event))
                t.extra_value_0 ^= 1 << 26
            assert bytes(t) == bytes(src)
    for peer, records in seen.items():
        assert len(records) == 8 and len({v[0] for v in records}) == 1
        assert records[-1][1] == ep * 7 + peer
        assert sorted(v[1] for v in records[:-1]) == list(range(peer * 7, peer * 7 + 7))
        assert len({v[2] for v in records}) == 1
    with pytest.raises(ValueError, match='Peer drain'):
        build_mxfp8_runtime(replace(spec, apply_probs_before_fc2=False), peer_drain=True, **opts)


def test_peer_drain_cache_and_event_checks(monkeypatch):
    resources = Resources.__new__(Resources)
    resources.spec = replace(_spec(True, 1, 0), num_experts=48, apply_probs_before_fc2=True)
    resources.workspace = SimpleNamespace(event_experts=56)
    resources._plans = OrderedDict()
    resources._plan_cache_size = 4
    resources._token_capacity = 4096
    monkeypatch.setenv('HYPER_MULTICORE_A5_MX_ROW_WAVES', 'stream_bands_dx')
    monkeypatch.setenv('HYPER_MULTICORE_A5_MX_OUTPUT_WAVES', 'home')
    monkeypatch.setenv('HYPER_MULTICORE_A5_MX_LOCAL_STRIPES', 'combine')

    def plan(mode):
        monkeypatch.setenv('HYPER_MULTICORE_A5_MX_COMBINE_DRAIN', mode)
        return resources.plan_for_capacity(65536, 'cpu', route_experts=56, guest_bands=True, home_prefix=True)

    ref, trial = plan('off'), plan('peer')
    assert ref is not trial and ref is plan('off') and trial is plan('peer')
    assert trial.forward.host.config.schedule_info['mx_peer_drain']
    assert trial.backward.host.config.schedule_info['mx_peer_drain']
    with pytest.raises(ValueError, match='COMBINE_DRAIN'):
        plan('unknown')
