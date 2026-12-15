# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""MX gradient reader modes use identical source lifetimes and FP32 completion records."""
import struct
from types import SimpleNamespace

import pytest
import torch

from hyper_multicore.modules.mega_moe.hot_replica.mx_gradient import (
    MXGradientStorage, pack_mx_backward_returns, pack_mx_gradient_return,
)


def _inputs():
    placement = SimpleNamespace(borrowed_capacity=1, copies=torch.full((8, 1), -1, dtype=torch.int32))
    storage = MXGradientStorage(256, 512, 768, 1024, 1280, 1536, 1 << 19)
    return placement, 2, 6, tuple(range(60, 67)), 5120 * 3584, storage, 21, 8


def test_minimum_qp_set_keeps_token_and_helper_queues_disjoint():
    args = _inputs()
    v = pack_mx_gradient_return(*args[:-1], 5, device_edges=True)
    assert v == pack_mx_gradient_return(*args, device_edges=True)
    assert struct.unpack_from("<32Q", v, 23 * 8) == (1, 2, 3, 4) * 8
    with pytest.raises(ValueError, match="four unowned"):
        pack_mx_gradient_return(*args[:-1], 4, device_edges=True)


@pytest.mark.parametrize("mode,version", [("auto", 10), ("pipeline", 11), ("mapped", 12)])
def test_device_record_modes_keep_addresses_epoch_events_and_qps(mode, version):
    """Switch the reader only and retain the W13 release of both projections."""
    args = _inputs()
    base = pack_mx_gradient_return(*args, device_edges=True)
    new = pack_mx_gradient_return(*args, device_edges=True, read_mode=mode)
    assert struct.unpack_from("<Q", new)[0] == version
    assert base[8:] == new[8:]
    assert struct.unpack_from("<7Q", new, 16 * 8) == args[3]
    assert struct.unpack_from("<32Q", new, 23 * 8) == (1, 2, 3, 4) * 8
    header = struct.pack("<3Q", 3, 3, 3 + len(base) // 8)
    assert pack_mx_backward_returns(base, new) == header + base + new


@pytest.mark.parametrize("mode,device", [("other", True), ("mapped", False), ("pipeline", False)])
def test_read_mode_rejection(mode, device):
    """A host edge cannot silently switch protocols."""
    with pytest.raises(ValueError, match="read mode"):
        pack_mx_gradient_return(*_inputs(), device_edges=device, read_mode=mode)


@pytest.mark.parametrize("mode", ["auto", "pipeline", "mapped"])
def test_skip_empty_preserves_dependencies(mode):
    """The owner may skip its own empty task only. Guest TN events stay in the record."""
    args = _inputs()
    base = pack_mx_gradient_return(*args, device_edges=True, read_mode=mode)
    skip = pack_mx_gradient_return(*args, device_edges=True, read_mode=mode, skip_empty=True)
    assert skip == base[:88] + struct.pack("<Q", 1) + base[96:]


def test_skip_empty_rejects_host_routes():
    """Host-planned edges do not guarantee prezeroed TN output."""
    with pytest.raises(ValueError, match="prezeroed device"):
        pack_mx_gradient_return(*_inputs(), device_edges=False, skip_empty=True)


def test_multi_slot_return_preserves_each_guest_event_and_peer_qps():
    """Keep the event table per slot and the QP table per peer."""
    placement, rank, home, events, *rest = _inputs()
    placement.borrowed_capacity = 2
    placement.copies = torch.full((8, 2), -1, dtype=torch.int32)
    placement.copies[0] = torch.tensor([12, 13])
    raw = pack_mx_gradient_return(placement, rank, home, events + (67,), *rest,
                                  device_edges=True, read_mode="grouped", skip_empty=True)
    words = struct.unpack(f"<{len(raw) // 8}Q", raw)
    assert words[2] == 2 and words[10] == placement.copies.data_ptr()
    assert words[15] == 24 and words[16:24] == tuple(range(60, 68))
    assert words[24:] == (1, 2, 3, 4) * 8


@pytest.mark.parametrize("mode,teams,version", [
    ("pair", 2, 13), ("parallel", 4, 13), ("adaptive", 4, 14),
    ("grouped", 4, 17), ("twin_up", 4, 18), ("twin_both", 4, 19),
])
def test_parallel_return_is_bounded_and_keeps_full_tn_fences_and_peer_qps(mode, teams, version):
    """Team partitioning changes neither producer fences nor the QP0 owner."""
    args = _inputs()
    ref = pack_mx_gradient_return(*args, device_edges=True)
    raw = pack_mx_gradient_return(*args, device_edges=True, read_mode=mode, skip_empty=True)
    assert raw == struct.pack("<Q", version) + ref[8:88] + struct.pack("<Q", teams) + ref[96:]
    with pytest.raises(ValueError, match="bounded"):
        pack_mx_gradient_return(*args, device_edges=True, read_mode=mode)
    with pytest.raises(ValueError, match="read mode"):
        pack_mx_gradient_return(*args, read_mode=mode, skip_empty=True)
    storage = MXGradientStorage(256, 512, 768, 1024, 1280, 1536, 24)
    with pytest.raises(ValueError, match="aligned team banks"):
        pack_mx_gradient_return(*args[:5], storage, *args[6:], device_edges=True, read_mode=mode, skip_empty=True)
