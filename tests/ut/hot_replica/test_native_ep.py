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
"""Native EP collective ordering and sparse-traffic regression tests."""

import sys
from types import SimpleNamespace
import weakref

import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from hyper_multicore.modules.hot_replica._planner.capacity import ExpertReplicaConfig
from hyper_multicore.modules.hot_replica._planner.plan import ExpertExecutionPlan
from hyper_multicore.modules.hot_replica import native_ep


def test_weight_peers_follow_expert_owner_and_guest_slot_order():
    plan = ExpertExecutionPlan(
        ExpertReplicaConfig(6, 3, 2),
        logical_counts=((0,) * 6,) * 3,
        slot_to_logical=((0, 1, 4, 2), (2, 3, 0, 4), (4, 5, 0, 2)),
        dispatch_counts=((0,) * 12,) * 3,
    )
    exchange, slots = native_ep._WeightExchange.from_plan(plan, 0, group=None)
    assert slots == (3, 2)
    assert exchange.owners == (0, 0)
    assert exchange.send == (0, 1, 1)
    assert exchange.receive == (0, 1, 1)


def test_token_reorder_aligns_received_rows_with_guest_weights():
    plan = ExpertExecutionPlan(
        ExpertReplicaConfig(6, 3, 2),
        logical_counts=((0,) * 6,) * 3,
        slot_to_logical=((0, 1, 4, 2), (2, 3, 0, 4), (4, 5, 0, 2)),
        dispatch_counts=(
            (0, 2, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0),
            (0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0),
            (2, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0),
        ),
    )
    send, receive, order = native_ep._token_order(plan, 0, (0, 1, 3, 2), torch.device("cpu"))
    assert send == (3, 1, 0)
    assert receive == (3, 1, 4)
    assert order.tolist() == [4, 5, 0, 1, 3, 7, 2, 6]


def test_token_all_to_all_backward_reverses_peer_splits(monkeypatch):
    calls = []

    def exchange(rows, send, receive, group):
        calls.append((send, receive, group))
        return rows.clone()

    monkeypatch.setattr(native_ep, "_exchange", exchange)
    rows = torch.randn(3, 4, requires_grad=True)
    group = SimpleNamespace()
    native_ep._TokenExchange.apply(rows, (0, 3), (1, 2), group).sum().backward()
    assert calls == [((0, 3), (1, 2), group), ((1, 2), (0, 3), group)]


def test_weight_gradient_keeps_fp32_grouped_partials_through_return(monkeypatch):
    rows = torch.tensor([[2, 4], [1, 3], [5, 2]], dtype=torch.bfloat16)
    dy = torch.tensor([[1, 3], [2, 1], [0, 4]], dtype=torch.bfloat16)
    weight = torch.empty((2, 2, 2), dtype=rows.dtype)

    def grouped(output, x, value, boundaries, *, transpose_x, group_type):
        assert x.dtype == value.dtype == torch.bfloat16
        assert output.dtype == torch.float32 and boundaries.tolist() == [2, 2, 3]
        assert transpose_x and group_type == 2
        output[0].add_(x[:2].float().T @ value[:2].float())
        output[2].add_(x[2:].float().T @ value[2:].float())

    def return_grad(home, guest):
        assert home.dtype == guest.dtype == torch.float32
        assert torch.count_nonzero(home[1]).item() == 0
        home[0].add_(guest[0])
        return home

    fake_npu = SimpleNamespace(npu_grouped_matmul_add_=grouped)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)
    exchange = SimpleNamespace(receive=(1,), return_grad=return_grad)

    result = native_ep._weight_grad(rows, dy, (2, 0, 1), weight, exchange)
    expected = (rows.float().T @ dy.float()).to(rows.dtype)
    assert result.dtype == weight.dtype
    assert torch.equal(result[0], expected)
    assert torch.count_nonzero(result[1]).item() == 0


def test_checkpoint_uses_replay_guests_and_releases_forward_guests(monkeypatch):
    def matmul(inputs, weights, groups):
        return torch.cat([x @ w for x, w in zip(inputs.split(groups.tolist()), weights)])

    def swiglu(values, *, dim):
        gate, value = values.chunk(2, dim)
        return torch.nn.functional.silu(gate) * value

    def swiglu_backward(dy, values, *, dim):
        gate, value = values.chunk(2, dim)
        sigma = gate.sigmoid()
        return torch.cat((dy * value * sigma * (1 + gate * (1 - sigma)), dy * gate * sigma), dim)

    monkeypatch.setattr(native_ep, "_grouped_matmul", matmul)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(
        npu_swiglu=swiglu, npu_swiglu_backward=swiglu_backward,
    ))
    weights = (torch.ones(1, 2, 2), torch.ones(1, 1, 2))
    initial = torch.tensor([[.1, .2], [.3, .4], [.5, .6]])
    replica = object.__new__(native_ep.NativeHotReplica)
    recorded = []

    def prefetch(weight):
        guest = weight * 2
        recorded.append(weakref.ref(guest))
        return guest

    exchange = SimpleNamespace(prefetch=prefetch)

    def run(rows):
        return native_ep._NativeExperts.apply(rows, *weights, (2, 1), exchange)

    rows = initial.clone().requires_grad_()
    expected = run(rows)
    expected.sum().backward()
    expected_dx = rows.grad.clone()
    assert len(recorded) == 4

    recorded.clear()
    rows = initial.clone().requires_grad_()
    with set_checkpoint_early_stop(False):
        actual = checkpoint(
            run, rows, use_reentrant=False,
            context_fn=lambda: (replica.checkpoint_scope(), replica.checkpoint_scope()),
        )
    assert len(recorded) == 2 and all(ref() is None for ref in recorded)
    actual.sum().backward()
    assert len(recorded) == 4
    assert torch.equal(actual, expected)
    assert torch.equal(rows.grad, expected_dx)
