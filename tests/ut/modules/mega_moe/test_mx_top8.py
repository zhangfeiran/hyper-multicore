# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Top8 row transforms operate only on contiguous supported metadata."""
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_multicore.modules.mega_moe.hot_replica import mx_adapter
from hyper_multicore.modules.mega_moe.backends.mxfp8 import replica_execution as execution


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


def test_top8_eligibility():
    mapping = torch.arange(32, dtype=torch.int32)
    x = torch.empty(32, 5120, dtype=torch.bfloat16)
    assert _run(x, mapping)
    assert _run(x[:, :64].contiguous(), mapping)
    for bad in (x.float(), x[:, ::2], x[:, :160].contiguous(),
                torch.empty(32, 6144, dtype=x.dtype)):
        assert not _run(bad, mapping)
    assert not _run(x, mapping, architecture=2201)
    assert not _run(x, mapping, top_k=4)
    assert not _run(x, mapping.long())
    assert not _run(x, mapping.reshape(4, 8))
    assert not _run(x, mapping.repeat(2)[::2])


def test_top8_offset_guard():
    spec = SimpleNamespace(architecture=3510, top_k=8, hidden_size=4096)
    x = torch.empty(1 << 20, 4096, device='meta', dtype=torch.bfloat16)
    ids = torch.empty(1 << 20, device='meta', dtype=torch.int32)
    assert execution._top8_mode(spec, x, ids) == 'off'
    assert execution._top8_mode(spec, x[:-8], ids[:-8]) == 'both'


def test_packet_words_preserve_all_bit_patterns():
    packet = torch.arange(65536, dtype=torch.int32).short().view(torch.int8).view(128, 1024)
    ids = torch.arange(128)

    def permute(words, route_ids):
        assert words.dtype == torch.bfloat16 and words.data_ptr() == packet.data_ptr()
        return words.flip(0), route_ids

    with patch.object(mx_adapter.route, '_permute_topk_input', side_effect=permute):
        result, mapping = mx_adapter._permute_packet_words(packet, ids)
    assert mapping is ids and torch.equal(packet.flip(0), result)
