# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Top8 row transforms operate only on contiguous supported metadata."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hyper_multicore.modules.mega_moe import route
from hyper_multicore.modules.mega_moe.backends.mxfp8 import replica_execution as execution
from hyper_multicore.modules.mega_moe.hot_replica import mx_adapter

KEY = 'HYPER_MULTICORE_A5_MX_TOKEN_IO'


def _run(inputs, mapping, **updates):
    spec = SimpleNamespace(**({'architecture': 3510, 'top_k': 8, 'hidden_size': inputs.shape[-1]} | updates))
    with patch.object(execution.multicore_ops, 'mx_top8_rows', return_value=True) as new, \
            patch.object(execution.multicore_ops, 'moe_token_permute_grad', return_value=False) as old:
        fast = execution._reduce_topk(spec, inputs, mapping)
        if fast:
            new.assert_called_once_with(inputs, mapping, expand=False)
            old.assert_not_called()
        else:
            old.assert_called_once_with(inputs, mapping, inputs.shape[0] // spec.top_k, spec.top_k)
            new.assert_not_called()
        return fast


@pytest.mark.parametrize('mode', ['off', 'reduce', 'expand', 'both'])
def test_top8_eligibility(monkeypatch, mode):
    monkeypatch.setenv(KEY, mode)
    mapping = torch.arange(32, dtype=torch.int32)
    x = torch.empty(32, 5120, dtype=torch.bfloat16)
    assert _run(x, mapping) == (mode in ('reduce', 'both'))
    assert _run(x[:, :64].contiguous(), mapping) == (mode in ('reduce', 'both'))
    for bad in (x.float(), x[:, ::2], x[:, :160].contiguous(),
                torch.empty(32, 6144, dtype=x.dtype)):
        assert not _run(bad, mapping)
    assert not _run(x, mapping, architecture=2201)
    assert not _run(x, mapping, top_k=4)
    assert not _run(x, mapping.long())
    assert not _run(x, mapping.reshape(4, 8))
    assert not _run(x, mapping.repeat(2)[::2])
    monkeypatch.setenv(KEY, 'typo')
    with pytest.raises(ValueError, match='TOKEN_IO'):
        _run(x, mapping)


def test_top8_offset_guard(monkeypatch):
    monkeypatch.setenv(KEY, 'both')
    spec = SimpleNamespace(architecture=3510, top_k=8, hidden_size=4096)
    x = torch.empty(1 << 20, 4096, device='meta', dtype=torch.bfloat16)
    ids = torch.empty(1 << 20, device='meta', dtype=torch.int32)
    assert execution._top8_mode(spec, x, ids) == 'off'
    assert execution._top8_mode(spec, x[:-8], ids[:-8]) == 'both'


@pytest.mark.parametrize('mode', ['off', 'packet', 'bf16', 'both', 'words', 'words_bf16'])
def test_logical_source_modes(monkeypatch, mode):
    key = 'HYPER_MULTICORE_A5_MX_SOURCE_ROWS'
    monkeypatch.setenv(key, mode)
    spec = SimpleNamespace(architecture=3510, top_k=8)
    packet = mx_adapter.route._SOURCE_FP8_PACKET_MASK
    x = torch.empty(8, 5120, dtype=torch.bfloat16)
    ids = torch.empty(8, 8, dtype=torch.int32)
    use = mx_adapter._source_row_mode
    packed = 'narrow' if mode in ('packet', 'both') else 'off'
    assert use(x, ids, spec, packet) == ('words' if mode.startswith('words') else packed)
    assert use(x, ids, spec, 0) == ('narrow' if mode in ('bf16', 'both', 'words_bf16') else 'off')
    for bad in (x.float(), x[:, ::2], x[:, :160].contiguous(), torch.empty(8, 6144, dtype=x.dtype)):
        assert use(bad, ids, spec, packet) == 'off'
    assert use(x, ids, SimpleNamespace(architecture=2201, top_k=8), 0) == 'off'
    assert use(x, ids, SimpleNamespace(architecture=3510, top_k=4), packet) == 'off'
    assert use(x, torch.empty(1 << 20, device='meta'), spec, 0) == 'off'
    monkeypatch.setenv(key, 'typo')
    with pytest.raises(ValueError, match='SOURCE_ROWS'):
        use(x, ids, spec, packet)


def test_expand_source_preserves_map():
    rows = torch.empty(8, 5280, dtype=torch.int8)
    inverse = torch.arange(64, dtype=torch.int32)
    with patch.object(mx_adapter.multicore_ops, 'mx_top8_rows', return_value=rows) as op:
        output, mapping = mx_adapter._expand_source_rows(rows, inverse)
        assert output is rows and mapping is inverse
        op.assert_called_once_with(rows, inverse, expand=True)


def test_packet_words_preserve_all_bit_patterns():
    packet = torch.arange(65536, dtype=torch.int32).short().view(torch.int8).view(128, 1024)
    ids = torch.arange(128)

    def permute(words, route_ids):
        assert words.dtype == torch.bfloat16 and words.data_ptr() == packet.data_ptr()
        return words.flip(0), route_ids

    with patch.object(mx_adapter.route, '_permute_topk_input', side_effect=permute):
        result, mapping = mx_adapter._permute_packet_words(packet, ids)
    assert mapping is ids and torch.equal(packet.flip(0), result)


@pytest.mark.parametrize("mode,arch,k,packed,as_words", [
    ('off', 3510, 8, True, False),
    ('words', 3510, 8, True, True),
    ('words_bf16', 3510, 8, True, True),
    ('packet', 3510, 8, True, False),
    ('words', 3510, 8, False, False),
    ('words', 3510, 4, True, False),
    ('words', 2201, 8, True, False),
])
def test_bounded_b0_row_copy_uses_only_aligned_packets(monkeypatch, mode, arch, k, packed, as_words):
    monkeypatch.setenv('HYPER_MULTICORE_A5_MX_SOURCE_ROWS', mode)
    spec = SimpleNamespace(architecture=arch, top_k=k)
    ids = torch.arange(4 * k).reshape(4, k).int()
    x = torch.zeros((4, 5120), dtype=torch.bfloat16)
    source = torch.arange(4 * 5280, dtype=torch.int32).to(torch.int8).view(4, 5280) if packed else x
    mask = route._SOURCE_FP8_PACKET_MASK if packed else 1
    inverse = torch.arange(ids.numel(), dtype=torch.int32)

    def reorder(data, topk):
        assert topk is ids and data.data_ptr() == source.data_ptr()
        assert data.dtype == (torch.bfloat16 if as_words else source.dtype)
        assert data.shape[1] == (2640 if as_words else source.shape[1])
        return data.repeat_interleave(k, 0), inverse

    with patch.object(route, '_bounded_permutation_input', return_value=source) as prepare, \
            patch.object(route, '_permute_topk_input', side_effect=reorder) as run:
        rows, mapping = route._permute_bounded_input(x, ids, spec, mask)
    prepare.assert_called_once_with(x, mask)
    run.assert_called_once()
    assert mapping is inverse and rows.dtype == source.dtype
    assert torch.equal(rows, source.repeat_interleave(k, 0))
