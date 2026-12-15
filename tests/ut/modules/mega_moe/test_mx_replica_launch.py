# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the boundary between indexed and replica launches without a device."""
import subprocess
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import module
from hyper_multicore.modules.mega_moe.backends.mxfp8 import launch_contract
from hyper_multicore.modules.mega_moe.spec import _initial_receive_capacity
from tests.common.native_sources import native_source


def _resolved(layer):
    # Inspect the same private specification and launch backend for each mode.
    spec = layer._resource_group.specification  # pylint: disable=protected-access
    replica = layer._backend.__name__.endswith(".replica_backend")  # pylint: disable=protected-access
    return spec, replica


def _experts(tuning, precision="mxfp8"):
    with patch.object(module, "_resolve_ep_size", return_value=4):
        return MegaMoeExperts(
            hidden_size=512, intermediate_size=256, num_experts=24, top_k=8, precision=precision,
            numerics_options=MegaMoeNumericsOptions(
                apply_probs_before_fc2=True, partial_weight_grad_dtype="float32"),
            tuning_options=tuning,
        )


@pytest.mark.parametrize("name", [
    "max_source_tokens", "max_receive_rows", "device_replica_planner", "fixed_replica_experts", "fix_router",
])
def test_device_replica_test_controls_are_not_public(name):
    """Keep internal replay settings out of the experimental API."""
    with pytest.raises(TypeError, match=name):
        MegaMoeTuningOptions(**{name: 1})


def test_mx_host_placement_is_rejected_before_resource_binding():
    with closing(_experts(MegaMoeTuningOptions(dispatch_mode="push"))) as layer:
        spec, replica = _resolved(layer)
        assert not replica and spec["max_receive_rows"] is None
    with pytest.raises(ValueError, match="bounded_device"):
        _experts(MegaMoeTuningOptions(dispatch_mode="push", expert_placement=HotReplicaPlanner()))


@pytest.mark.parametrize("bound, planner, error", [
    (4096, None, "indexed MXFP8 Push"),
    (None, HotReplicaPlanner(receive_capacity_percent=200), "device_route_token_bound"),
    (True, HotReplicaPlanner(receive_capacity_percent=200), "positive integer"),
    (0, HotReplicaPlanner(receive_capacity_percent=200), "positive integer"),
    (2**22, HotReplicaPlanner(receive_capacity_percent=200), "INT32 route limit"),
    (4096, HotReplicaPlanner(), "receive_capacity_percent"),
    (4096, HotReplicaPlanner(receive_capacity_percent=None), "receive_capacity_percent"),
    (4096, HotReplicaPlanner(receive_capacity_percent=2**31), "receive_capacity_percent"),
    (4096, HotReplicaPlanner(receive_capacity_percent=2**30), "receive capacity"),
    (4096, HotReplicaPlanner(cross_node_cost=2, receive_capacity_percent=200), "cross_node_cost"),
])
def test_bounded_mx_rejects_unsupported_configuration_before_allocation(bound, planner, error):
    """Reject impossible bounds and unsupported planner policies at construction."""
    tuning = MegaMoeTuningOptions(dispatch_mode="push", route_mode="bounded_device",
                                  device_route_token_bound=bound, expert_placement=planner)
    with pytest.raises(ValueError, match=error):
        _experts(tuning)


@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
@pytest.mark.parametrize("requested, percent, slots, resolved", [
    (None, 267, 1, 267), (None, 200, 2, 200), (None, 150, 3, 150),
    (None, 125, 5, 125), (1, "auto", 1, 267), (2, "auto", 2, 169),
    (1, 200, 1, 200), (3, 200, 3, 200),
])
def test_bounded_replica_slot_budget(precision, requested, percent, slots, resolved):
    """Resolve the missing limit without changing explicit budgets."""
    tuning = MegaMoeTuningOptions(
        route_mode="bounded_device", device_route_token_bound=4096,
        expert_placement=HotReplicaPlanner(replica_slots_per_rank=requested, receive_capacity_percent=percent),
    )
    with closing(_experts(tuning, precision)) as layer:
        spec, _ = _resolved(layer)
        assert spec["device_replica_planner"] and spec["dispatch_mode"] == "push"
        assert spec["replica_slots_per_rank"] == slots
        assert spec["receive_capacity_percent"] == resolved
        assert spec["max_receive_rows"] == (32768 * resolved + 99) // 100


def test_device_bf16_cannot_fall_back_to_host_planning():
    """An unsupported combination fails before an EP group or bank is bound."""
    class CustomPlanner(HotReplicaPlanner):
        """Overriding the built-in search is legal only in the Host path."""

    planner = HotReplicaPlanner(receive_capacity_percent=160)
    for mode, policy in (("pull", planner), ("push", CustomPlanner(receive_capacity_percent=160))):
        with pytest.raises(ValueError, match="Push and the built-in planner"):
            _experts(MegaMoeTuningOptions(
                route_mode="bounded_device", device_route_token_bound=4096,
                dispatch_mode=mode, expert_placement=policy,
            ), "bf16")
    with pytest.raises(ValueError, match="device_route_token_bound"):
        _experts(MegaMoeTuningOptions(route_mode="bounded_device", expert_placement=planner), "bf16")


def test_bounded_mx_does_not_plan_against_padded_storage():
    """Only the allocation rounds up to the tile size."""
    tuning = MegaMoeTuningOptions(
        route_mode="bounded_device", device_route_token_bound=127,
        expert_placement=HotReplicaPlanner(receive_capacity_percent=133),
    )
    with closing(_experts(tuning)) as layer:
        spec, replica = _resolved(layer)
        assert replica and spec["replica_slots_per_rank"] == 4
        assert spec["max_local_num_tokens"] == 127 and spec["local_num_tokens"] == 128
        assert spec["max_receive_rows"] == 1352  # ceil(127 * 8 * 1.33)
        assert _initial_receive_capacity(spec) == 1408


def test_bounded_replica_push_keeps_fifo():
    """Explicit replica workers must not inherit indexed transport or priority lookahead."""
    with patch.object(module, "_resolve_ep_size", return_value=48):
        experts = MegaMoeExperts(
            hidden_size=5120, intermediate_size=1792, num_experts=288, top_k=8, precision="mxfp8",
            numerics_options=MegaMoeNumericsOptions(
                apply_probs_before_fc2=True, partial_weight_grad_dtype="float32"),
            tuning_options=MegaMoeTuningOptions(
                route_mode="bounded_device", device_route_token_bound=4096,
                expert_placement=HotReplicaPlanner(replica_slots_per_rank=1, receive_capacity_percent=200)),
        )
    try:
        spec, replica = _resolved(experts)
        assert spec["hot_replica"] and spec["dispatch_mode"] == "push"
        assert spec["replica_slots_per_rank"] == 1 and spec["ready_depth"] == 0
        assert spec["max_local_num_tokens"] == spec["device_route_token_bound"] == 4096
        assert spec["max_receive_rows"] == 65536 and spec["device_replica_planner"]
        assert not spec["udma_dual_qp"] and not spec["pair_peer_puts"]
        assert replica
    finally:
        experts.close()


@pytest.mark.parametrize("buffers", [27, 29, 32, 34, 33, 35, 41, 43])
def test_replica_epoch_and_probability_ports_use_a_distinct_version(buffers):
    """Whole-expert and borrowed graphs share the byte list, with different worker protocols."""
    def launch(**options):
        data = launch_contract.serialize_mx_launch_metadata(
            [128] * buffers, rank=0, ep=8, experts=56, hidden=5120, local_tokens=4096,
            cube_count=32, runtime_bytes=1024, event_bytes=4096, **options)
        return launch_contract.MxLaunchDescriptor.from_buffer_copy(data)

    assert launch().version == 1
    replica = launch(replica=True)
    assert replica.version == 17 and replica.buffer_count == buffers
    with pytest.raises(ValueError, match="replica worker"):
        launch(replica=True, indexed_dispatch=True)


def test_replica_launch_selects_a_separate_worker_from_host_visible_bounds():
    """The original descriptor stays byte-compatible and only replicas carry the table size."""
    args = dict(rank=0, ep=8, experts=56, hidden=5120, local_tokens=4096,
                cube_count=32, runtime_bytes=1024, event_bytes=4096)
    plain = launch_contract.serialize_mx_launch_metadata([128] * 32, **args)
    replica = launch_contract.serialize_mx_launch_metadata([128] * 32, **args, replica=True)
    assert len(plain) == 680
    assert len(replica) == 688
    assert int.from_bytes(replica[680:], "little") == launch_contract.RUNTIME_INPUT_COUNT


def test_packed_source_checks_the_replica_provider_before_quantizing(monkeypatch):
    """The lazy import must resolve even if an EP source contributes no rows."""
    import torch
    from hyper_multicore.modules.mega_moe.hot_replica import mx_adapter
    from hyper_multicore.modules.mega_moe.backends.mxfp8 import replica_launch

    calls = []
    monkeypatch.setattr(replica_launch, "require_mxfp8_source_packet", lambda: calls.append(True))
    hidden = torch.empty((0, 5120), dtype=torch.bfloat16)
    result = mx_adapter._bounded_permutation_input(hidden, mx_adapter._SOURCE_FP8_PACKET_MASK)
    assert calls == [True] and result.shape == (0, 5280) and result.dtype == torch.int8


def test_replica_gmm_descriptor_flags(tmp_path):
    """Validate both row waves and TN prezeroing at the device worker boundary."""
    contracts = Path("hyper_multicore/ops/common/mega_moe/contracts")
    header = native_source(contracts / "mx_gmm_descriptor.h", tmp_path)
    native_source(contracts / "mx_row_wave.h", tmp_path)
    source = tmp_path / "flags.cpp"
    source.write_text("""
#include <cassert>
#include "mx_gmm_descriptor.h"

using namespace MulticoreMx;
int main() {
  MxGmmDescriptor r{};
  r.magic = MX_GMM_MAGIC;
  r.size = sizeof(r);
  r.cube_count = 1;
  r.n = r.base_m = r.base_n = r.base_k = 128;
  r.k_al1 = r.k_bl1 = r.scale_k = 256;
  r.db_l0c = 2;
  for (uint32_t layout = 0; layout <= static_cast<uint32_t>(MxLayout::TN); ++layout) {
    r.layout = layout;
    const bool tn = layout == static_cast<uint32_t>(MxLayout::TN);
    r.output_dtype = static_cast<uint32_t>(tn ? MxOutput::FP32 : MxOutput::BF16);
    for (uint32_t flags = 0; flags < 32; ++flags) {
      r.flags = flags;
      r.version = MX_GMM_VERSION;
      const bool whole = flags <= 1;
      assert(IsMxGmmDescriptorValid(r, false) == whole);
      assert(IsMxGmmDescriptorValid(r, true) == (whole || (tn && flags <= 3)));
      r.version = MX_GMM_WAVE_VERSION;
      assert(!IsMxGmmDescriptorValid(r, false));
      assert(IsMxGmmDescriptorValid(r, true) == (!tn && (flags == 5 || flags == 9)));
    }
  }
}
""")
    binary = tmp_path / "flags"
    subprocess.run(["g++", "-std=c++17", "-I", header.parent, source, "-o", binary], check=True)
    subprocess.run([binary], check=True)


def test_device_placement_invocation_and_lifecycle():
    """Run the public invocation and teardown contracts up to the first device operation."""
    from types import SimpleNamespace
    import torch
    from hyper_multicore.modules.mega_moe.hot_replica.mx_adapter import MXPlacementResources
    from hyper_multicore.modules.mega_moe.resources import _MegaMoeExecutionResources
    from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec

    options = MegaMoeTuningOptions(route_mode="bounded_device", device_route_token_bound=256,
                                   expert_placement=HotReplicaPlanner(receive_capacity_percent=200))
    with closing(_experts(options)) as layer:
        spec = MegaMoeSpec(local_num_tokens=256, hidden_size=512, intermediate_size=256, num_experts=24,
                           top_k=8, initial_capacity_factor=4.0, receive_capacity=4096, ep_size=4, ep_group=None,
                           rank_id=0, num_cube_cores=32, precision="mxfp8", device_replica_planner=True)
        parent = SimpleNamespace(spec=spec)
        parent.placement = MXPlacementResources(parent, replica_slots_per_rank=2, dedicated_bank=False,
                                                 receive_capacity_percent=200, rank_nodes=(0,) * 4, mte_edges=())
        x = torch.empty(1, 512)
        with (patch.object(layer, "_prepare_forward_inputs", return_value=(x, False, None)),
              patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True),
              patch.object(layer, "_get_execution_resources", return_value=parent),
              patch.object(parent.placement, "prepare_route", autospec=True) as prepare):
            with layer._prepare_invocation(x, None, x, None, (x, x)) as (_, resources, route):
                assert resources is parent and route is prepare.return_value
            prepare.assert_called_once()
        assert _MegaMoeExecutionResources.lifecycle_signature(parent)[1] == (False, 2, 200, None)
        parent.placement.close()
