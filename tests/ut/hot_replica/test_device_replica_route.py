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
"""The common device route supports narrow and expanded placement."""
from types import SimpleNamespace

import pytest

from hyper_multicore.modules.mega_moe.hot_replica import device_route as route


@pytest.mark.parametrize("length, prefixed", [(4096, True), (8192, False)])
def test_bounded_replica_layout(monkeypatch, length, prefixed):
    """Verify the topology and budget forwarded to the common native operator."""
    spec = SimpleNamespace(transport_engine="udma", dispatch_split=4096, schedule_policy="auto",
                           local_num_tokens=length, max_local_num_tokens=length, ready_depth=0,
                           local_experts=8, ep_size=48, num_experts=384, top_k=8, max_receive_rows=65536)
    monkeypatch.setattr(route, "device_ub_bytes", lambda _: 253952)
    monkeypatch.setattr(route, "_upload_route_tensor", lambda tensor, _: tensor)
    monkeypatch.setattr(route.multicore_ops, "capacity_replica_route", lambda *args: args)
    planner = route.DeviceReplicaRoute(spec, (0,) * 48, "cpu", receive_percent=200, slots=2)
    assert route.use_home_prefix(spec) == prefixed
    wire, nodes, edges, *params = planner.prepare("wire", 3, 3584, prefixed)
    assert wire == "wire" and nodes.numel() == 48 and edges.shape == (48, 48)
    assert params == [3, 253952, 65536, length, 8, 3584, 200, 2, prefixed]
