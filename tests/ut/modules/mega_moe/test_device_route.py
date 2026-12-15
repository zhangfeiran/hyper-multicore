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
"""Device routing configuration and the no-readback routing contract."""
from contextlib import closing, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import route
from hyper_multicore.modules.mega_moe.route import _prepare_device_metadata_route, _unpack_route_offsets
from tests.ut.modules.mega_moe.test_preparation import specification, packed_metadata


@pytest.mark.parametrize("mode", ["push", "pull"])
def test_ordinary_route_reads_exact_counts(mode):
    """The unplaced executor must accept real skew without a configured ceiling."""
    kwargs = {"hidden_size": 512, "intermediate_size": 128, "num_experts": 8, "top_k": 2}
    with closing(MegaMoeExperts(**kwargs, tuning_options=MegaMoeTuningOptions(dispatch_mode=mode))) as op:
        spec = op._resource_group.specification
        assert not spec["hot_replica"]
        assert spec["max_receive_rows"] is None and spec["max_local_num_tokens"] is None
    with pytest.raises(ValueError, match="expert_placement"):
        MegaMoeExperts(**kwargs, tuning_options=MegaMoeTuningOptions(dispatch_mode=mode, device_route_token_bound=8))
    with pytest.raises(TypeError, match="route_mode"):
        MegaMoeTuningOptions(route_mode="bounded_device")


@pytest.mark.parametrize("dispatch_mode", ["pull", "push"])
def test_exact_indexed_route_uses_group_bound_and_local_execution_capacity(monkeypatch, dispatch_mode):
    """Different source lengths share a record stride while retaining only real token slots."""
    pull = dispatch_mode == "pull"
    spec = replace(specification(), fuse_token_permute=True, dispatch_mode=dispatch_mode,
                   forward_dispatch_dtype="bf16" if pull else "mxfp8")
    hidden = torch.ones((3, spec.hidden_size), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1]] * 3, dtype=torch.int32)
    wire = torch.tensor([[0, 3, 15, 3, 3, 0, 0], [0, 129, 15, 10, 10, 119, 119]], dtype=torch.int32)
    counts = wire[:, 3:]
    metadata = _unpack_route_offsets(*packed_metadata(counts, spec), spec, 256)
    fields = ('dispatch_src_off', 'dispatch_target_off', 'dispatch_size', 'combine_src_off',
              'combine_target_off', 'combine_size', 'group_list')
    views = [getattr(metadata.for_kernel(unit), name) for unit in (1, spec.hidden_size) for name in fields]
    workspace = SimpleNamespace(routed_slots=0, expert_capacity=0, source_buffer=None, dispatch_indices=None,
                                route_preparation_stream=Mock())
    extent = 256 * spec.top_k
    record_begin, scratch_words = 6 * extent, 8 * extent + 3 * spec.ep_size

    def _reserve(tokens, maximum):
        assert (tokens, maximum) == (256, 238)
        workspace.routed_slots = extent
        workspace.source_buffer = torch.empty((extent, spec.hidden_size), dtype=hidden.dtype)
        workspace.dispatch_indices = torch.zeros(scratch_words, dtype=torch.int32)

    def _indexed(*operands, scratch_bytes, pull, wave_compute_rows, source_token_bound):
        assert operands[4:7] == (238, 3, 2)
        assert pull == (dispatch_mode == "pull")
        assert not scratch_bytes and not wave_compute_rows and source_token_bound == 256
        assert operands[9].numel() == ids.numel()
        storage = operands[10]
        if pull:
            assert storage.numel() == scratch_words
            storage[record_begin:].fill_(5)
        return views

    monkeypatch.setattr(route.torch.npu, 'current_stream', lambda _: Mock())
    monkeypatch.setattr(route.torch.npu, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(route, '_dynamic_route_payload', lambda *_, **__: (counts[0], wire, False))
    monkeypatch.setattr(route, '_start_dynamic_gather', lambda *_: (wire, Mock()))
    monkeypatch.setattr(route.multicore_ops, 'bounded_indexed_route', _indexed)
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda *_: None)
    monkeypatch.setattr(route, 'device_ub_bytes', lambda _: 256 * 1024)
    result = _prepare_device_metadata_route(hidden, ids, ids.flatten(), spec, None, workspace, 15, _reserve,
                                    probabilities=torch.ones_like(ids, dtype=torch.float32))
    assert result.indexed_dispatch and result.maximum_received_slots == 238
    assert result.metadata.expert_capacity == 26
    assert result.unpermute_mapping.numel() == ids.numel()
    if pull:
        assert result.indexed_layout_mapping.numel() == extent
        assert result.unpermute_mapping.data_ptr() == result.indexed_layout_mapping.data_ptr()
        assert int(workspace.dispatch_indices[record_begin]) == 5
    else:
        assert result.indexed_layout_mapping is None
        assert result.dispatch_records.numel() == 2 * ids.numel()
