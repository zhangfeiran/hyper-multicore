# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""A5 bounded row ranges must leave full expert communication and FP32 TN intact."""
from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_multicore.modules.mega_moe.backends.mxfp8 import replica_backend
from hyper_multicore.modules.mega_moe.backends.mxfp8.replica_execution import _quantized_buffers
from hyper_multicore.modules.mega_moe.backends.mxfp8.replica_graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.replica_schedule import (
    _expert_stages as _replica_stages, _replica_math_queues,
)
from hyper_multicore.modules.mega_moe.schedule import (
    TWO_EXPERT_PIPELINE, _expert_stages as _plain_stages, _two_expert_cube_queues, explain_schedule,
)
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.tasks.gmm_mxfp8 import MX_GMM_TASK_TYPE


def _spec(hot, rank, depth):
    return MegaMoeSpec(
        local_num_tokens=4096, hidden_size=5120, intermediate_size=1792, num_experts=8 * (6 + hot),
        top_k=8, initial_capacity_factor=5.0, receive_capacity=65536, ep_size=8, ep_group=None, rank_id=rank,
        num_cube_cores=32, dispatch_mode="push", dispatch_split=4096, combine_split=4096,
        architecture=3510, transport_engine="udma", precision="mxfp8",
        partial_weight_grad_dtype="float32", device_replica_planner=hot, max_receive_rows=65536, ready_depth=depth,
    )


def _check_gradient_events(runtime, home, local):
    """Every TN lane must trigger the fence for its own projection and destination bank."""
    cfg = runtime.config
    assert len(runtime.gradient_ready_events) == 2
    for events, ports in zip(runtime.gradient_ready_events, ((6, 38), (18, 39))):
        assert len(set(events)) == local
        producers = [task for task in cfg.all_tasks[:cfg.task_num]
                     if task.task_type == MX_GMM_TASK_TYPE and task.outputs[0].input_position in ports]
        assert len(producers) == local * 32
        for task in producers:
            expert = task.task_index // 32
            assert task.outputs[0].input_position == ports[expert >= home]
            assert task.trigger_event == events[expert]
            assert cfg.all_event_num_triggers[task.trigger_event] == 32


@pytest.mark.parametrize("ep,home,slots", [(8, 6, 1), (16, 8, 2), (32, 6, 2), (48, 6, 2), (64, 8, 3)])
@pytest.mark.parametrize("phase", ["F", "R", "B"])
@pytest.mark.parametrize("stripe", [False, True])
def test_replica_fifo_coverage_and_fences(ep, home, slots, phase, stripe):
    rank, local = ep // 2, home + slots
    spec = replace(_spec(True, rank, 0), ep_size=ep, num_experts=ep * local, apply_probs_before_fc2=True,
                   hidden_size=3584 if home == 8 else 5120)
    forward = phase != "B"
    runtime = build_mxfp8_runtime(spec, forward=forward, home_experts=home, guest_bands=True, stripe=stripe,
                                  row_only_input=phase == "F", packed_input=phase == "F")
    cfg = runtime.config
    info = cfg.schedule_info
    assert info["mx_direct_workers"] == 28 and info["mx_ready_head_us"] == 5
    assert info["mx_home_prefix"] and info["mx_peer_drain"]
    assert info.get("mx_second_qp") == (5 if stripe else None)
    if forward:
        assert info["mx_early_heads"] == 2 and info["mx_home_output"]
    else:
        assert info["mx_guest_dx_bands"] and info["mx_dx_from_activation"]
        assert info["mx_return_workers"] == (3, 5, 7, 9)
        _check_gradient_events(runtime, home, local)
    queues = explain_schedule(cfg)["queues"]
    assigned = [tid for queue in queues for tid in queue["tasks"]]
    assert sorted(assigned) == list(range(cfg.task_num + 1))
    seen = {peer: [] for peer in range(ep) if peer != rank}
    for q in queues:
        for i in q['tasks']:
            t = cfg.all_tasks[i]
            if t.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL and t.inputs[3].input_position == 4:
                assert not t.extra_value_0 & (1 << 26)
                assert t.extra_value_1 & 96 == (96 if phase == "F" else 0)
            peer = t.task_index // max(t.task_split_num // ep, 1)
            if t.num_inputs == 4 and t.inputs[3].input_position == (15 if forward else 16) and peer != rank:
                assert q['kind'] == 'aiv' and q['queue_ready_lookahead'] == 0
                assert t.extra_value_0 & (1 << 26)
                assert t.extra_value_1 & 640 == (640 if stripe else 0)
                seen[peer].append((q['worker'], t.inputs[3].base_ptr_offset, t.trigger_event))
    for peer, records in seen.items():
        assert len(records) == local + 1 and len({v[0] for v in records}) == 1
        assert records[-1][1] == ep * local + peer
        assert sorted(v[1] for v in records[:-1]) == list(range(peer * local, peer * local + local))
        assert len({v[2] for v in records}) == 1


@pytest.mark.parametrize("forward", [True, False])
def test_segmented_dispatch_has_no_prefix_dependencies(forward):
    spec = replace(_spec(True, 0, 0), dispatch_split=2048, combine_split=2048)
    run = build_mxfp8_runtime(spec, forward=forward, home_experts=6, guest_bands=False, stripe=False)
    assert "mx_guest_bands" not in run.config.schedule_info
    with pytest.raises(ValueError, match="unsplit"):
        build_mxfp8_runtime(spec, forward=forward, home_experts=6, guest_bands=True, stripe=False)


def test_plan_identity_tracks_geometry_and_format(monkeypatch):
    """Plan reuse must follow geometry and packet format, independent of route values."""
    def _fresh():
        resources = replica_backend.Resources.__new__(replica_backend.Resources)
        resources.spec = replace(_spec(True, 0, 0), num_experts=48, apply_probs_before_fc2=True)
        resources.workspace = SimpleNamespace(event_experts=72)
        vars(resources).update(_plans=OrderedDict(), _plan_cache_size=8, _token_capacity=4096)
        return resources

    def _plan(owner, **overrides):
        args = {"tokens": 4096, "capacity": 65536, "route_experts": 64, "row_only_input": True,
                "packed_input": False, "guest_bands": True}
        return owner.plan_for_capacity(device=torch.device("cpu"), **{**args, **overrides})

    state = Mock(return_value={"config": {"udma_qp_count": 5}})
    monkeypatch.setattr(replica_backend.shmem, "debug_state", state)
    owner = _fresh()
    first = _plan(owner)
    assert first.forward.host.buffer_count == 34 and first.backward.host.buffer_count == 43
    assert not first.forward.host.gradient_ready_events and len(first.backward.host.gradient_ready_events) == 2
    assert first.forward.host.native_operator == "HyperMegaMoeMxfp8"
    assert first.backward.host.native_operator == "HyperMegaMoeMxfp8Grad"
    for runtime in (first.forward, first.backward):
        assert runtime.host.transport_schedule == f"{owner.spec.schedule_policy}/QP1"
        assert runtime.wave is runtime.bmm is runtime.shared_group is None
        assert runtime.wave_scratch_bytes == 0 and "diagnostics" not in vars(runtime)
        assert "mx_second_qp" not in runtime.host.config.schedule_info
    variants = [{"tokens": 2048}, {"capacity": 32768}, {"route_experts": 56}, {"row_only_input": False},
                {"guest_bands": False}, {"packed_input": True}, {"tokens": 1024}]
    plans = [_plan(owner, **change) for change in variants]
    assert len({id(p) for p in [first, *plans]}) == 8
    dispatch = plans[5].forward.host.graph.get_op("dispatch")
    assert dispatch.param_positions == [1, 2, 3, 4, 0, 32]
    assert dispatch.inputs[1].dtype_size == dispatch.outputs[0].dtype_size == 1
    assert _plan(owner) is first and state.call_count == 8
    _plan(owner, tokens=512)
    assert _plan(owner) is first and _plan(owner, tokens=2048) is not plans[0]
    with pytest.raises(ValueError, match="source capacity"):
        _plan(owner, tokens=4097)
    assert state.call_count == 10
    for qps in (6, 8, 16, 32):
        state.return_value = {"config": {"udma_qp_count": qps}}
        assert _plan(_fresh()).backward.host.config.schedule_info["mx_second_qp"] == 5


@pytest.mark.parametrize("rows", [0, 127, 128])
def test_quantized_axes_and_empty_column_alias(rows):
    row, scale, column, scales = _quantized_buffers(rows, 128, 8, "cpu")
    assert row.shape == column.shape == (rows, 128)
    assert row.dtype == column.dtype == torch.float8_e4m3fn
    assert scale.shape == (rows, 2, 2) and scales.shape == ((rows + 63) // 64 + 8, 128, 2)
    assert scale.dtype == scales.dtype == torch.uint8
    assert all(x.is_contiguous() for x in (row, scale, column, scales))
    _, _, column, scales = _quantized_buffers(rows, 128, 8, "cpu", row_only=True)
    assert column is scales and column.dtype == torch.uint8 and column.numel() == 0


@pytest.mark.parametrize("option", ["udma_dual_qp", "pair_peer_puts"])
def test_replica_wire_rejects_ordinary_put_options(option):
    spec = replace(_spec(True, 0, 0), **{option: True})
    with pytest.raises(ValueError, match="ordinary dual or paired"):
        build_mxfp8_runtime(spec, forward=True, home_experts=6, guest_bands=True,
                            row_only_input=True, packed_input=True, stripe=True)


def _math_fixture(experts, forward, bands):
    """Assign distinct task IDs to each synthetic projection and worker."""
    names = ("quant_x", "up", "swiglu_quant", "down") if forward else (
        "quant_dy", "dw2", "da", "swiglu_grad_quant", "dw1", "dx")
    ops, labels, cubes, vectors = [], [], [], []
    for name in names:
        if "quant" in name:
            tasks, width = vectors, 56 if bands else 64
        else:
            tasks, width = cubes, 64 if bands and not name.startswith("dw") else 32
        ops.append(SimpleNamespace(name=name, task_num=experts * width))
        tasks.extend(range(len(labels), len(labels) + experts * width))
        labels.extend(f"{name}:{expert}" for expert in range(experts) for _ in range(width))
    graph = SimpleNamespace(topological_sort=lambda: ops)
    cfg = SimpleNamespace(cube_task_indices=cubes, vector_task_indices=vectors,
                          task_index_num=(len(cubes), len(vectors)))
    return graph, cfg, labels


@pytest.mark.parametrize("experts", [2, 3, 6, 8, 11])
@pytest.mark.parametrize("forward,activation_first,bands", [
    (True, False, False), (False, False, False), (False, True, False), (True, False, True), (False, True, True),
])
def test_pipeline_covers_every_lane_and_preserves_tail_order(experts, forward, activation_first, bands):
    """The ordinary short tail and the replica front-first tail have distinct orders."""
    spec = replace(_spec(True, 0, 0), num_experts=8 * experts)
    graph, cfg, labels = _math_fixture(experts, forward, bands)
    hot = _replica_stages(graph, spec, forward, cfg, activation_first)
    plain = _plain_stages(graph, spec, forward, cfg, (), ())
    assert hot.builder_cubes == plain.builder_cubes and hot.builder_vectors == plain.builder_vectors
    compute, math = _replica_math_queues(hot, TWO_EXPERT_PIPELINE, forward, bands)
    assert not any(math[:8]) and not any(math[1::2])
    assert sorted(tid for queue in compute + math for tid in queue) == list(range(len(labels)))
    if experts == 3 and not bands:
        actual = [labels[tid] for tid in compute[0]]
        if forward:
            default = _two_expert_cube_queues(plain, "mxfp8", True)
            assert [labels[tid] for tid in default[0]] == "up:0 up:1 down:0 down:1 up:2 down:2".split()
            assert actual == "up:0 up:1 down:0 up:2 down:1 down:2".split()
        elif activation_first:
            assert actual == "da:0 dw2:0 da:1 dw2:1 dw1:0 dx:0 da:2 dw2:2 dw1:1 dx:1 dw1:2 dx:2".split()
        else:
            assert actual == "dw2:0 da:0 dw2:1 da:1 dw1:0 dx:0 dw2:2 da:2 dw1:1 dx:1 dw1:2 dx:2".split()
