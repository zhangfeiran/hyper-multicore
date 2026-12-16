# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""A5 bounded row ranges must leave full expert communication and FP32 TN intact."""
from dataclasses import replace

import pytest

from hyper_multicore.modules.mega_moe.backends.mxfp8.replica_graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.schedule import explain_schedule
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.tasks.gmm_mxfp8 import MX_GMM_TASK_TYPE


def _spec(rank):
    return MegaMoeSpec(
        local_num_tokens=4096, hidden_size=5120, intermediate_size=1792, num_experts=56,
        top_k=8, initial_capacity_factor=5.0, receive_capacity=65536, ep_size=8, ep_group=None, rank_id=rank,
        num_cube_cores=32, dispatch_mode="push", dispatch_split=4096, combine_split=4096,
        architecture=3510, transport_engine="udma", precision="mxfp8",
        partial_weight_grad_dtype="float32", device_replica_planner=True, max_receive_rows=65536, ready_depth=0,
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
    spec = replace(_spec(rank), ep_size=ep, num_experts=ep * local, apply_probs_before_fc2=True,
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
    spec = replace(_spec(0), dispatch_split=2048, combine_split=2048)
    run = build_mxfp8_runtime(spec, forward=forward, home_experts=6, guest_bands=False, stripe=False)
    assert "mx_guest_bands" not in run.config.schedule_info
    with pytest.raises(ValueError, match="unsplit"):
        build_mxfp8_runtime(spec, forward=forward, home_experts=6, guest_bands=True, stripe=False)
