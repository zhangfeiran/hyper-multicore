# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""MX gradient reader modes use identical source lifetimes and FP32 completion records."""
from contextlib import nullcontext
from unittest.mock import Mock, patch
import struct
from types import SimpleNamespace

import pytest
import torch

from hyper_multicore.modules.mega_moe.hot_replica.bf16 import native
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import _get_mega_bank, _release_mega_bank
from hyper_multicore.modules.mega_moe.hot_replica.mx_prefetch import _device_weight_descriptor
from hyper_multicore.modules.mega_moe.hot_replica.mx_gradient import (
    GRADIENT_HELPERS, MXGradientPool, MXGradientStorage, pack_mx_backward_returns, pack_mx_gradient_return,
)


def _inputs():
    placement = SimpleNamespace(borrowed_capacity=1, copies=torch.full((8, 1), -1, dtype=torch.int32))
    storage = MXGradientStorage(256, 512, 768, 1024, 1280, 1536, 1 << 19)
    return placement, 2, 6, tuple(range(60, 67)), 5120 * 3584, storage, 21, 8


def test_minimum_qp_set_keeps_token_and_helper_queues_disjoint():
    args = _inputs()
    v = pack_mx_gradient_return(*args[:-1], 5)
    assert v == pack_mx_gradient_return(*args)
    assert struct.unpack_from("<32Q", v, 23 * 8) == (1, 2, 3, 4) * 8
    with pytest.raises(ValueError, match="four unowned"):
        pack_mx_gradient_return(*args[:-1], 4)
    fields = struct.unpack("<55Q", v)
    assert fields[:4] == (17, 2, 1, 21)
    assert fields[10:12] == (args[0].copies.data_ptr(), 4)
    assert fields[16:23] == args[3]
    assert struct.unpack_from("<3Q", pack_mx_backward_returns(v, v)) == (3, 3, 58)


@pytest.mark.parametrize("backward", [False, True])
def test_batched_weight_descriptors(backward):
    packet = _device_weight_descriptor(1, 64, 512, 8, 2, 4096, backward=backward)
    assert struct.unpack("<8Q", packet) == (1, 64, 576, 8, 2, 4096, 1088, 3 if backward else 2)


@pytest.mark.parametrize("guest_slots", [2, 6])
def test_mx_gradient_bank_registers_with_workspace_growth(guest_slots):
    """Reserve the FP32 guest inbox and both projections in the route transaction."""
    hidden = torch.empty((0, 128), dtype=torch.bfloat16)
    spec = SimpleNamespace(local_experts=6, hidden_size=128, intermediate_size=64, num_cube_cores=24,
                           ep_group=object(), expert_weight_layout="EIO", architecture=3510, transport_engine="udma")
    manager = Mock()
    manager.access.side_effect = nullcontext
    workspace = object()
    parent = SimpleNamespace(spec=spec, heap_manager=manager, workspace=workspace)
    owner = Mock(bounded=None, dedicated_bank=False)
    owner.parent = parent
    with (patch("torch.distributed.get_rank", return_value=0),
          patch("torch.distributed.get_world_size", return_value=16),
          patch.object(MXGradientPool, "allocate") as allocate):
        pool = _get_mega_bank(hidden, owner, mx_guest_slots=guest_slots, tokens=4096, received=32768)
    assert manager.reserve.call_args.kwargs['workspace_growth'] == (workspace, 4096, 32768)
    ((key, layout),), = manager.reserve.call_args.args
    assert key["kind"] == "hot_replica_mx_gradients"
    assert pool.guest_slots == guest_slots
    assert layout.collective_signature[-1] == guest_slots
    fp32_guests = guest_slots * 3 * spec.hidden_size * spec.intermediate_size * 4
    flags = (3 * pool.flag_words + GRADIENT_HELPERS * 4 * 16) * 4
    scratch = GRADIENT_HELPERS * 2 * pool.chunk_elements * 4
    weights = (2 * GRADIENT_HELPERS + 16) * guest_slots * 64 + 3 * 128 * 66 * guest_slots
    assert layout.required_bytes == fp32_guests + flags + scratch + weights + 1024
    assert owner in pool.owners and pool.pipeline is None
    manager.bind.assert_called_once_with(pool, spec, key)
    allocate.assert_called_once_with()


def test_mx_bank_shares_compatible_owners_and_closes_only_after_last_owner():
    hidden = torch.empty((0, 128), dtype=torch.bfloat16)
    spec = SimpleNamespace(local_experts=6, hidden_size=128, intermediate_size=64, num_cube_cores=32,
                           ep_group=object(), expert_weight_layout="EIO", architecture=3510, transport_engine="udma")
    manager = Mock()
    manager.access.side_effect = nullcontext
    parent = SimpleNamespace(spec=spec, heap_manager=manager, workspace=object())
    owners = [Mock(dedicated_bank=dedicated, pool=None) for dedicated in (False, False, False, True)]
    for owner in owners:
        owner.parent = parent
    with (patch("torch.distributed.get_rank", return_value=0),
          patch("torch.distributed.get_world_size", return_value=2),
          patch.object(MXGradientPool, "allocate") as allocate):
        for owner, slots in zip(owners, (2, 2, 1, 2)):
            owner.pool = _get_mega_bank(hidden, owner, tokens=1024, received=2048, mx_guest_slots=slots)
    pool = owners[0].pool
    assert owners[1].pool is pool
    assert len({pool, owners[2].pool, owners[3].pool}) == allocate.call_count == 3
    _release_mega_bank(owners[0])
    manager.close_workspace.assert_not_called()
    _release_mega_bank(owners[1])
    manager.close_workspace.assert_called_once_with(pool)


def test_a5_mte_peers_require_both_directions_and_refresh_after_restart():
    """A half-reachable peer cannot enter either replica protocol."""
    manager = Mock(root_group=object(), members=(4, 9, 12), epoch=0)
    rows = ((True, True, True), (True, True, True), (False, True, True))
    with (
        patch.object(torch.distributed, "get_rank", return_value=0),
        patch.object(native, "_local_mte_peers", return_value=rows[0]) as probe,
        patch.object(native._collective, "exchange", return_value=[(row, None) for row in rows]) as agree,
    ):
        edges = native.replica_mte_edges(None, manager)
        assert edges == ((True, True, False), (True, True, True), (False, True, True))
        assert native.replica_mte_edges(None, manager) is edges
        probe.assert_called_once_with(None, 0, 3)
        manager.epoch += 1
        agree.return_value = [((True, True, True), None)] * 3
        assert native.replica_mte_edges(None, manager) == ()
        assert probe.call_count == 2
