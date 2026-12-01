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

from types import SimpleNamespace

import torch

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
