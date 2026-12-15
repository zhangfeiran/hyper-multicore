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
"""Exercise the placement and resource cleanup without starting a device runtime."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_multicore.modules.mega_moe.hot_replica.bf16 import bank
from hyper_multicore.modules.mega_moe.hot_replica.bf16.bank import _ordered_transfers
from hyper_multicore.modules.mega_moe import invocation, route


def test_reject_replica_dump_before_launch(monkeypatch):
    """All ranks must see the unsupported dump request before execution."""
    hidden = torch.ones((1, 64))
    result = SimpleNamespace(weight_binding=Mock(), tensor_dump=True)
    placement = Mock()
    placement.prepare_route.return_value = result
    resources = SimpleNamespace(placement=placement, spec=SimpleNamespace(dispatch_mode="push"))
    monkeypatch.setattr(invocation, "is_tensor_dump_active", lambda: True)
    with pytest.raises(RuntimeError, match="Tensor Dump"):
        with invocation.prepare_expert_invocation(hidden, hidden, hidden, None, (hidden, hidden), resources):
            pytest.fail("cannot launch the replica worker with tensor dump")
    assert placement.prepare_route.call_args.args[-1] & route._TENSOR_DUMP_MASK  # pylint: disable=protected-access


def test_retry_free_skips_an_already_released_symmetric_allocation(monkeypatch):
    pool = SimpleNamespace(weights=("first", "second"), pipeline=None)
    free = Mock(side_effect=[None, RuntimeError("busy"), None])
    monkeypatch.setattr(bank.shmem, "free", free)
    with pytest.raises(RuntimeError, match="busy"):
        bank.SharedExpertPool._free(pool)  # pylint: disable=protected-access
    assert pool.weights == ("second",)
    bank.SharedExpertPool._free(pool)  # pylint: disable=protected-access
    assert [c.args for c in free.call_args_list] == [("first",), ("second",), ("second",)]
    assert not pool.weights


def test_root_serializes_copy_lanes_before_another_bank_submits(monkeypatch):
    """A second bank waits for the first publication before its own launch."""
    root, current = Mock(), Mock()
    first, second = (Mock(root=root, access=nullcontext), Mock(root=root, access=nullcontext))
    root_done = Mock()
    npu = SimpleNamespace(current_stream=Mock(return_value=current), Event=Mock(return_value=root_done))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    with _ordered_transfers(first):
        pass
    with _ordered_transfers(second):
        assert [call.args[0] for call in current.wait_event.call_args_list] == [root_done]
