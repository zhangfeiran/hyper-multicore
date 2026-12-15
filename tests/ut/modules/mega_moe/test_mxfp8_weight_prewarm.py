# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the MXFP8 weight-channel prewarm without a device."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_multicore.modules.mega_moe.hot_replica import mx_adapter, mx_prefetch


@pytest.fixture
def weight_prefetch(monkeypatch):
    """Provide two group identities with the same ordered members."""
    dist = mx_prefetch.dist
    work = Mock()
    batch = Mock(return_value=[work])
    monkeypatch.setattr(dist, "get_rank", lambda group: 1)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [3, 8, 10])
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "P2POp", lambda op, tensor, peer, group: (op, tensor, peer, group))
    monkeypatch.setattr(dist, "batch_isend_irecv", batch)
    monkeypatch.setattr(torch.npu, "Stream", lambda device: Mock(), raising=False)
    monkeypatch.setattr(torch.npu, "Event", Mock(), raising=False)
    monkeypatch.setattr(torch.npu, "current_stream", Mock(), raising=False)
    monkeypatch.setattr(torch.npu, "stream", lambda stream: nullcontext(), raising=False)

    def make(group):
        return mx_prefetch.MXWeightPrefetch(group, torch.device("cpu"), home_experts=6, guest_slots=6)

    return make, batch, work


def test_weight_channels_warm_once_per_group(weight_prefetch):
    """Match both directions for each peer and share completion across layers."""
    make, batch, work = weight_prefetch
    first_group, other_group = Mock(), Mock()
    first, second, other = make(first_group), make(first_group), make(other_group)
    first.prewarm_channels()
    second.prewarm_channels()
    other.prewarm_channels()

    assert batch.call_count == 2
    assert work.wait.call_count == 2
    first.stream.synchronize.assert_called_once()
    second.stream.synchronize.assert_not_called()
    other.stream.synchronize.assert_called_once()
    dist = mx_prefetch.dist
    for submission, group in zip(batch.call_args_list, (first_group, other_group), strict=True):
        requests, = submission.args
        assert [(op, peer, actual_group) for op, _, peer, actual_group in requests] == [
            (dist.irecv, 3, group), (dist.isend, 3, group),
            (dist.isend, 10, group), (dist.irecv, 10, group),
        ]
        assert all(tensor.shape == (32,) and tensor.dtype == torch.uint8 for _, tensor, _, _ in requests)
        assert requests[0][1].data_ptr() != requests[3][1].data_ptr()


def test_failed_weight_prewarm_can_retry(weight_prefetch):
    """A failed exchange must leave the group eligible for prewarm."""
    make, batch, work = weight_prefetch
    batch.side_effect = [RuntimeError("test exchange failure"), [work]]
    group = Mock()
    first, retry = make(group), make(group)
    with pytest.raises(RuntimeError, match="MXFP8 HotReplica channel prewarm .*test exchange failure"):
        first.prewarm_channels()
    retry.prewarm_channels()
    first.prewarm_channels()

    assert batch.call_count == 2
    first.stream.synchronize.assert_not_called()
    retry.stream.synchronize.assert_called_once()


@pytest.mark.parametrize("rank_nodes", [(0, 0, 0, 0), (0,) * 8 + (1,) * 8, tuple(i // 8 for i in range(128))])
def test_first_mx_bank_prewarms_ep_group(monkeypatch, rank_nodes):
    """Use the bank's weight group for both single- and multi-node placement."""
    spec = SimpleNamespace(ep_size=len(rank_nodes), local_experts=6, num_experts=6 * len(rank_nodes))
    parent = SimpleNamespace(spec=spec, heap_manager=SimpleNamespace(access=nullcontext))
    owner = mx_adapter.MXPlacementResources(parent, rank_nodes=rank_nodes)
    hidden = Mock()
    pool = Mock()
    allocate = Mock(return_value=pool)
    monkeypatch.setattr(mx_adapter, "_get_mega_bank", allocate)

    assert owner.pool is None
    owner._allocate_banks(hidden, tokens=4096, received=32768)
    owner._allocate_banks(hidden, tokens=4096, received=32768)

    assert owner.pool is pool
    allocate.assert_called_once_with(hidden, owner, tokens=4096, received=32768,
                                     mx_guest_slots=owner.config.replica_slots_per_rank, mx_device_edges=False)
    pool.prefetch.prewarm_channels.assert_called_once_with()
