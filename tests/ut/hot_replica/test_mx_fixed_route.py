# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""The MX route has one entry for both narrow and expanded placement."""
from types import SimpleNamespace

import pytest

from hyper_multicore.modules.mega_moe.hot_replica import mx_fixed_route as route


@pytest.mark.parametrize("length, prefixed", [(4096, True), (8192, False)])
def test_bounded_replica_layout(monkeypatch, length, prefixed):
    spec = SimpleNamespace(transport_engine="udma", dispatch_split=4096, schedule_policy="auto",
                           local_num_tokens=length, max_local_num_tokens=length, ready_depth=0,
                           local_experts=8, ep_size=48, num_experts=384, top_k=8, max_receive_rows=65536)
    monkeypatch.setattr(route, "device_ub_bytes", lambda _: 253952)
    monkeypatch.setattr(route, "_upload_route_tensor", lambda tensor, _: tensor)
    monkeypatch.setattr(route.multicore_ops, "capacity_replica_route", lambda *args: args)
    planner = route.MXDeviceReplicaRoute(spec, (0,) * 48, "cpu", receive_percent=200, slots=2)
    assert route.use_home_prefix(spec) == prefixed
    wire, nodes, edges, *params = planner.prepare("wire", 3, 3584, prefixed)
    assert wire == "wire" and nodes.numel() == 48 and edges.shape == (48, 48)
    assert params == [3, 253952, 65536, length, 8, 3584, 200, 2, prefixed]
