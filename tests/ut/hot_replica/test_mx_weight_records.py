# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Protect backward QP ownership and the existing MTE credit protocol."""
import struct

import pytest

from hyper_multicore.modules.mega_moe.hot_replica.mx_prefetch import _device_weight_descriptor


_KEY = "HYPER_MULTICORE_A5_MX_WEIGHT_PREFETCH"


@pytest.mark.parametrize("policy, mode", [(None, 0), ("mte", 0), ("udma", 1), ("batch", 2)])
def test_forward_weight_mode(monkeypatch, policy, mode):
    if policy is None:
        monkeypatch.delenv(_KEY, raising=False)
    else:
        monkeypatch.setenv(_KEY, policy)
    args = (47, 512, 256, 6, 1, 4096)
    mte = struct.pack("<7Q", 47, 512, 768, 6, 1, 4096, 1024)
    assert _device_weight_descriptor(*args, backward=True) == mte
    expected = mte + (struct.pack("<Q", mode) if mode else b"")
    assert _device_weight_descriptor(*args, backward=False) == expected


def test_backward_batch_requires_one_slot_and_explicit_queue_handoff(monkeypatch):
    monkeypatch.setenv(_KEY, "batch_both")
    args = (47, 512, 256, 6, 1, 4096)
    for backward, mode in ((False, 2), (True, 3)):
        expected = struct.pack("<8Q", 47, 512, 768, 6, 1, 4096, 1024, mode)
        assert _device_weight_descriptor(*args, backward=backward) == expected
        with pytest.raises(ValueError, match="one guest"):
            _device_weight_descriptor(1, 512, 512, 6, 2, 4096, backward=backward)


def test_unsupported_weight_descriptor(monkeypatch):
    monkeypatch.setenv(_KEY, "batch")
    with pytest.raises(ValueError, match="one guest"):
        _device_weight_descriptor(1, 512, 512, 6, 2, 4096, backward=False)
    monkeypatch.setenv(_KEY, "unknown")
    with pytest.raises(ValueError, match="weight prefetch"):
        _device_weight_descriptor(1, 512, 256, 6, 1, 4096, backward=False)
