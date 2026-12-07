# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compare the public list contract and the serialized matrix dependencies."""
from collections import Counter

import pytest
import torch

from hyper_multicore import newton_schulz
from hyper_multicore.experimental import apply_muon_update_, mega_muon_ns, muon_nesterov_step
from hyper_multicore.modules.mega_muon import plan
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType


@pytest.mark.parametrize("rounds", [1, 2, 5])
def test_mixed_inputs(rounds):
    base = torch.randn(11, 7, requires_grad=True)
    inputs = [base, base.mT, base[:, ::2], torch.empty(0, 3), torch.zeros(3, 4)]
    coeffs = [(1.5, -0.5, 0.25)] * rounds
    snapshot = base.detach().clone()
    outputs = mega_muon_ns(inputs, coefficients=coeffs, epsilon=1e-7)
    for x, result in zip(inputs, outputs, strict=True):
        torch.testing.assert_close(result, newton_schulz(x, coefficients=coeffs, epsilon=1e-7))
        assert not result.requires_grad
    outputs[0].zero_()
    torch.testing.assert_close(base, snapshot)


def test_preflight():
    x = torch.ones(4, 8)
    kwargs = dict(coefficients=[(1., 0., 0.)], epsilon=1e-7)
    assert mega_muon_ns([], **kwargs) == []
    with pytest.raises(ValueError, match="needs 384"):
        mega_muon_ns([x], max_matrix_buffer_bytes=383, **kwargs)
    with pytest.raises(ValueError, match="2D"):
        mega_muon_ns([x, x[0]], **kwargs)
    with pytest.raises(ValueError, match="epsilon"):
        mega_muon_ns([], coefficients=[(1., 0., 0.)], epsilon=-1)


def test_a3_window_granularity():
    shapes = [(1024, 4096)] * 2 + [(512, 2048), (1024, 1024)]
    assert plan.tile_group_size(shapes, 24, "ascend910_9382") == 1
    assert plan.tile_group_size(shapes, 19, "ascend910_9382") == 4
    assert plan.tile_group_size(shapes + [(64, 64)], 32, "ascend910_9382") == 4
    assert plan.tile_group_size(shapes, 24, "ascend950") == 4


@pytest.mark.parametrize("mirror,group_size,expected", [(True, 4, 275), (False, 4, 255), (True, 1, 965)])
def test_schedule_credits_and_coverage(monkeypatch, mirror, group_size, expected):
    # Inspect the actual assembled config before wire serialization.
    monkeypatch.setattr(plan, 'serialize_runtime_config', lambda cfg: cfg)
    shapes = [(64, 1024), (320, 448), (1024, 4096)]
    cfg, capacity = plan.build_schedule(shapes, 5, 4, mirror, group_size)
    assert cfg.task_num == expected
    queues = []
    for i, view in enumerate(cfg.worker_queues):
        table = cfg.cube_task_indices if i < 4 else cfg.vector_task_indices
        queues.append(list(table[view.begin:view.end]))
    assert sorted(t for q in queues for t in q) == list(range(expected))
    counters = Counter()
    coverage = Counter()
    while any(queues):
        progressed = False
        for queue in queues:
            if not queue:
                continue
            task = cfg.all_tasks[queue[0]]
            wait = task.dependent_event
            if wait != EVENT_INVALID_ID and counters[wait] < cfg.all_event_num_triggers[wait]:
                continue
            queue.pop(0)
            progressed = True
            assert task.trigger_event + 8 <= capacity
            counters[task.trigger_event] += 1
            for tile in range(task.task_index, task.task_index + task.task_split_value):
                coverage[task.extra_value_0, task.extra_value_1, task.task_type, tile] += 1
        assert progressed, "deadlock with FIFO workers"
    assert all(value == cfg.all_event_num_triggers[key] for key, value in counters.items())
    for matrix, (tri, rect) in enumerate([(1, 4), (3, 4), (10, 64)]):
        for k in range(5):
            for kind in (TaskType.TASK_NS_GRAM, TaskType.TASK_NS_SQUARE, TaskType.TASK_NS_POLY,
                         TaskType.TASK_NS_UPDATE, TaskType.TASK_NS_ADD):
                for tile in range(rect if kind in (TaskType.TASK_NS_UPDATE, TaskType.TASK_NS_ADD) else tri):
                    assert coverage[matrix, k, kind, tile] == 1


def test_legacy_momentum_and_scaled_parameter_update():
    """Use unequal momentum coefficients and retain BF16 scaling before the FP32 add."""
    rng = torch.Generator().manual_seed(17)
    grad, state, weight = (torch.randn((7, 9), generator=rng) for _ in range(3))
    expected_state, expected_weight = state.clone(), weight.clone()
    first, second, scale, decay, alpha = .92, .83, 12.8, .99999, -.003
    destination = torch.empty((7, 9), dtype=torch.bfloat16)
    for index in range(3):
        expected, = torch._foreach_add([grad], [expected_state], alpha=first)
        expected_state.mul_(second).add_(grad)
        expected.mul_(first).add_(grad)
        scaled = expected.bfloat16().mul_(scale)
        expected_weight.mul_(decay)
        torch._foreach_add_([expected_weight], [scaled], alpha=alpha)
        out = destination if index % 2 else None
        update = muon_nesterov_step(grad, state, first, second, out=out)
        assert out is None or update is out
        snapshot = update.clone()
        apply_muon_update_(weight, update, scale, decay, alpha)
        assert torch.equal(state, expected_state)
        assert torch.equal(update, expected.bfloat16()) and torch.equal(update, snapshot)
        assert torch.equal(weight, expected_weight)
    with pytest.raises(ValueError, match="independent storage"):
        muon_nesterov_step(grad, grad, first, second)


@pytest.mark.parametrize("grad_scale", [0.0, 0.137])
def test_muon_nesterov_scales_the_gradient_before_both_updates(grad_scale):
    grad = torch.randn(7, 9)
    original = grad.clone()
    state = torch.randn_like(grad)
    expected_state = state.clone()
    expected = muon_nesterov_step(grad * grad_scale, expected_state, .92, .83)
    out = torch.empty_like(grad, dtype=torch.bfloat16)
    actual = muon_nesterov_step(grad, state, .92, .83, out=out, grad_scale=grad_scale)

    assert actual is out
    assert torch.equal(state, expected_state)
    assert torch.equal(actual, expected)
    assert torch.equal(grad, original)
