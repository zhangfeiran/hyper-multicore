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
"""Master binds the borrowed expert layout from the parent's current weights."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import resources as mega_moe_adapter
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import _get_mega_bank
from hyper_multicore.modules.mega_moe.hot_replica.bf16.pipeline import (
    ReplicaPipeline, _band_layout,
)
from hyper_multicore.modules.mega_moe.hot_replica.bf16.bank import ExpertWeightBinding, ReplicaExecutionMode, SharedExpertPool
from hyper_multicore.modules.mega_moe.heap_manager import _HeapManager


def _builtin_placement(parent, *, replica_bank):
    options = {"replica_slots_per_rank": 2, "receive_capacity_percent": 200, "replica_bank": replica_bank}
    return mega_moe_adapter.PlacementResources(parent, options, rank_nodes=(0,) * parent.spec.ep_size)


def test_wide_replica_projection_fits_the_kernel_band_table():
    """Widen dW bands when a projection exceeds the normal 64-band span."""
    assert _band_layout((8192, 3584)) == (292, 29)
    assert _band_layout((8192, 9216)) == (128, 64)
    assert _band_layout((9216, 8192)) == (144, 64)


@pytest.mark.parametrize(("layout", "bands"), [("EIO", 41), ("EOI", 42)])
def test_replica_signal_extent_follows_the_physical_gradient_rows(layout, bands):
    """Budget each projection's actual row bands and keep over-width placement valid."""
    pool = SimpleNamespace(hidden=5248, intermediate=2688,
                           expert_weight_layout=layout, ranks=32, blocks=24, local_experts=6)
    expected_words = (3 * pool.ranks + 2 + bands * pool.blocks) * pool.local_experts * 16
    assert ReplicaPipeline(pool).signal_words == expected_words
    assert ReplicaPipeline(pool, shared_layouts=True).signal_words == (
        (3 * pool.ranks + 2 + 42 * pool.blocks) * pool.local_experts * 16
    )


def test_replica_banks_share_only_compatible_owners():
    """Reserve weights and flags with a compatible workspace, once per physical bank."""
    spec = SimpleNamespace(
        architecture=2201, batch_experts=False, dispatch_mode="push", transport_engine="mte",
        ep_group=None, ep_size=4, local_experts=6, num_experts=24, hidden_size=256,
        intermediate_size=128, num_cube_cores=24, expert_weight_layout="EIO",
        partial_weight_grad_dtype=None,
    )
    hidden = torch.empty((0, spec.hidden_size), dtype=torch.bfloat16)
    manager = _HeapManager(None, hidden)
    with (patch("torch.distributed.get_rank", return_value=0),
          patch("torch.distributed.get_world_size", return_value=spec.ep_size),
           patch.object(manager, "reserve") as reserve, patch.object(manager, "bind"),
          patch.object(SharedExpertPool, "allocate")):
        owners, pools = [], []
        for layout, partial_dtype, policy in [("EIO", None, "shared"), ("EOI", None, "shared"),
                                              ("EOI", "float32", "shared"), ("EOI", None, "dedicated")]:
            current = SimpleNamespace(**{**vars(spec), "expert_weight_layout": layout,
                                         "partial_weight_grad_dtype": partial_dtype})
            parent = SimpleNamespace(spec=current, heap_manager=manager, workspace=object())
            owners.append(_builtin_placement(parent, replica_bank=policy))
            pools.append(_get_mega_bank(hidden, owners[-1], tokens=4096, received=32768, pipeline=True))
    assert pools[0] is pools[1]
    assert [pool.bank_experts for pool in pools] == [12, 12, 18, 12]
    assert all(pools[3] is not pool for pool in pools[:3])
    assert pools[0].pipeline.shared_layouts
    assert reserve.call_count == 3
    for index, call in zip((0, 2, 3), reserve.call_args_list, strict=True):
        pool = pools[index]
        assert call.kwargs["workspace_growth"] == (owners[index].parent.workspace, 4096, 32768)
        ((_, layout),), = call.args
        weight_bytes = 3 * pool.bank_experts * spec.hidden_size * spec.intermediate_size * hidden.element_size()
        assert layout.required_bytes == weight_bytes + 1536 + 4 * pool.pipeline.signal_words


@pytest.mark.parametrize("partial, extent", [("float32", 18), (None, 12), ("native", 12)])
@pytest.mark.parametrize("layout", ["EIO", "EOI"])
@pytest.mark.parametrize("dedicated", [True, False])
def test_first_bank_reservation_matches_real_allocation(layout, partial, extent, dedicated):
    """Shared banks reserve the larger of both layouts, dedicated banks only their own."""
    spec = SimpleNamespace(local_experts=6, ep_size=4, ep_group=None, num_cube_cores=24,
                           hidden_size=5248, intermediate_size=2688, expert_weight_layout=layout,
                           partial_weight_grad_dtype=partial)
    hidden = torch.empty((0, spec.hidden_size), dtype=torch.bfloat16)
    parent = SimpleNamespace(spec=spec, heap_manager=Mock())
    with (patch("torch.distributed.get_rank", return_value=0),
          patch("torch.distributed.get_world_size", return_value=4)):
        size = mega_moe_adapter.PlacementResources.initial_bank_bytes(parent, hidden, dedicated=dedicated)
    bands = 41 if dedicated and layout == "EIO" else 42
    words = (3 * 4 + 2 + bands * 24) * 6 * 16
    assert size == 6 * extent * spec.hidden_size * spec.intermediate_size + 1536 + 4 * words


@pytest.mark.parametrize(("home", "layout"), [(4, "EOI"), (6, "EIO"), (8, "EOI")])
def test_fused_bank_rebuilds_flags_and_restores_a_retained_binding(home, layout):
    """Restart gives the flags independent storage and the retained graph can republish weights."""
    hidden = torch.empty((0, 16), dtype=torch.bfloat16)
    manager = _HeapManager(None, hidden)
    with (patch("torch.distributed.get_rank", return_value=0),
          patch("torch.distributed.get_world_size", return_value=2)):
        pool = SharedExpertPool(hidden, None, home, 16, 2, layout, root=manager,
                                access=manager.access, pipeline=True)
    pool.bank_experts = 3 * home
    shapes = pool._bank_shapes()  # pylint: disable=protected-access
    pool.weights = tuple(torch.full(shape, 2, dtype=hidden.dtype) for shape in shapes)
    pool.pipeline.storage = torch.full((pool.pipeline.signal_words,), 5, dtype=torch.int32)
    placement = SimpleNamespace(borrowed_capacity=home)
    binding = ExpertWeightBinding(pool, placement, layout, ReplicaExecutionMode.FP32_BAND, Mock())
    with (patch("torch.npu.Event"), patch("torch.npu.current_stream"), patch.object(torch.Tensor, "record_stream"),
          patch("hyper_multicore.shmem.barrier") as barrier):
        old, specifications = pool._allocations(hidden.dtype)  # pylint: disable=protected-access
        assert old[-1] is pool.pipeline.storage
        assert len(old) == len(specifications) == 3
        replacement = tuple(torch.empty(shape, dtype=dtype) for shape, dtype in specifications)
        pool.bind_restarted_allocations(None, hidden.dtype, hidden.device, 0, replacement)
        barrier.assert_called_once_with(blocking=False)
        assert pool.pipeline.epoch == 0
        assert pool.pipeline.storage is replacement[-1] and not torch.count_nonzero(replacement[-1])
        pool.leased_banks = pool.weights
        with patch.object(pool.pipeline, "_publish_device_weights") as publish:
            pool.pipeline.begin(pool.weights, binding, backward=False)
            pool.pipeline.begin(pool.weights, binding, backward=True)
        publish.assert_called_once()
        assert binding.weight_epoch == 1 and binding.gradient_epoch == 2
        assert pool.statistics["fused_backward_resident_hits"] == 1


@pytest.mark.parametrize(("backward", "fresh_cast", "record"), [
    (False, False, True),
    (False, True, False),
    (True, False, True),
])
def test_weight_publication_tracks_external_and_replayed_storage(backward, fresh_cast, record):
    """Only a fresh forward conversion is guaranteed to use this exact stream."""
    pool = Mock(local_experts=1, ranks=2, rank=0, blocks=2, generation=0, statistics={})
    pool.leased_banks = (torch.empty(2), torch.empty(2))
    pipeline = ReplicaPipeline(pool)
    pipeline.storage = torch.zeros(256, dtype=torch.int32)
    pipeline.peer_bases = Mock()
    weights = (Mock(), Mock())
    binding = Mock()
    binding.placement.borrowed_capacity = 1
    with (patch("torch.npu.current_stream") as stream,
          patch("hyper_multicore.modules.mega_moe.hot_replica.bf16.pipeline.load_bridge") as bridge):
        pipeline.begin(weights, binding, backward, fresh_cast=fresh_cast)
        bridge.return_value.publish_weights.assert_called_once()
        for weight in weights:
            if record:
                weight.record_stream.assert_called_once_with(stream.return_value)
            else:
                weight.record_stream.assert_not_called()
