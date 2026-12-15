# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the boundary between indexed and replica launches without a device."""
import subprocess
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeSchedulerOptions, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import module
from hyper_multicore.modules.mega_moe.backends.mxfp8 import launch_contract
from hyper_multicore.modules.mega_moe.module import _MXRouteReplayOptions
from hyper_multicore.modules.mega_moe.spec import _initial_receive_capacity
from tests.common.native_sources import native_source


def _resolved(layer):
    # Inspect the same private specification and launch backend for each mode.
    spec = layer._resource_group.specification  # pylint: disable=protected-access
    replica = layer._backend.__name__.endswith(".replica_backend")  # pylint: disable=protected-access
    return spec, replica


def _mx_experts(tuning):
    with patch.object(module, "_resolve_ep_size", return_value=4):
        return MegaMoeExperts(
            hidden_size=512, intermediate_size=256, num_experts=24, top_k=8, precision="mxfp8",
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


@pytest.mark.parametrize("placement", [None, HotReplicaPlanner(), HotReplicaPlanner(receive_capacity_percent=200)])
def test_exact_push_keeps_dynamic_storage_with_or_without_placement(placement):
    """A host planner can still use an explicit percentage with dynamic storage."""
    with closing(_mx_experts(MegaMoeTuningOptions(dispatch_mode="push", expert_placement=placement))) as layer:
        spec, replica = _resolved(layer)
        assert spec["route_mode"] == "exact" and spec["auto_tokens"]
        assert spec["hot_replica"] == (placement is not None)
        assert not spec["device_replica_planner"]
        assert spec["max_receive_rows"] is None and spec["max_local_num_tokens"] is None
        assert replica == (placement is not None)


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
        _mx_experts(tuning)


@pytest.mark.parametrize("requested, percent, slots, resolved", [
    (None, 267, 1, 267), (None, 200, 2, 200), (None, 150, 3, 150),
    (None, 125, 5, 125), (1, "auto", 1, 267), (2, "auto", 2, 169),
    (1, 200, 1, 200), (3, 200, 3, 200),
])
def test_bounded_replica_slot_budget(requested, percent, slots, resolved):
    """Resolve the missing limit without changing explicit budgets."""
    tuning = MegaMoeTuningOptions(
        route_mode="bounded_device", device_route_token_bound=4096,
        expert_placement=HotReplicaPlanner(replica_slots_per_rank=requested, receive_capacity_percent=percent),
    )
    with closing(_mx_experts(tuning)) as layer:
        spec, _ = _resolved(layer)
        assert spec["replica_slots_per_rank"] == slots
        assert spec["receive_capacity_percent"] == resolved
        assert spec["max_receive_rows"] == (32768 * resolved + 99) // 100


def test_bounded_mx_does_not_plan_against_padded_storage():
    """Only the allocation rounds up to the tile size."""
    tuning = MegaMoeTuningOptions(
        route_mode="bounded_device", device_route_token_bound=127,
        expert_placement=HotReplicaPlanner(receive_capacity_percent=133),
    )
    with closing(_mx_experts(tuning)) as layer:
        spec, replica = _resolved(layer)
        assert replica and spec["replica_slots_per_rank"] == 4
        assert spec["max_local_num_tokens"] == 127 and spec["local_num_tokens"] == 128
        assert spec["max_receive_rows"] == 1352  # ceil(127 * 8 * 1.33)
        assert _initial_receive_capacity(spec) == 1408


@pytest.mark.parametrize("copies", [None, (-1, -1, -1, 0)])
def test_internal_route_replay_keeps_its_absolute_limit(copies):
    """Preserve the internal fixed and home-only replay modes."""
    tuning = _MXRouteReplayOptions(
        device_route_token_bound=128, max_receive_rows=2400, fixed_replica_experts=copies,
    )
    with closing(_mx_experts(tuning)) as layer:
        spec, replica = _resolved(layer)
        assert spec["fixed_replica_experts"] == copies
        assert spec["hot_replica"] == (copies is not None)
        assert spec["max_receive_rows"] == 2400 and not spec["device_replica_planner"]
        assert replica


def test_bounded_replica_push_keeps_fifo():
    """Explicit replica workers must not inherit indexed transport or priority lookahead."""
    with patch.object(module, "_resolve_ep_size", return_value=48):
        experts = MegaMoeExperts(
            hidden_size=5120, intermediate_size=1792, num_experts=288, top_k=8, precision="mxfp8",
            numerics_options=MegaMoeNumericsOptions(
                apply_probs_before_fc2=True, partial_weight_grad_dtype="float32"),
            tuning_options=MegaMoeTuningOptions(
                route_mode="bounded_device", device_route_token_bound=4096,
                expert_placement=HotReplicaPlanner(replica_slots_per_rank=1, receive_capacity_percent=200),
                scheduler=MegaMoeSchedulerOptions(prioritize_routed_backward=True)),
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


def test_local_compute_and_replica_bind_the_same_native_submitter():
    """Check imports of the local-only adapter as well as the normal placement backend."""
    from hyper_multicore.modules.mega_moe.backends.mxfp8 import launch, local, replica_execution

    assert local.launch_mxfp8_experts is launch.launch_mxfp8_experts
    assert replica_execution.launch_mxfp8_experts is launch.launch_mxfp8_experts


def test_packed_source_checks_the_replica_provider_before_quantizing(monkeypatch):
    """The lazy import must resolve even if an EP source contributes no rows."""
    import torch
    from hyper_multicore.modules.mega_moe import route
    from hyper_multicore.modules.mega_moe.backends.mxfp8 import replica_launch

    calls = []
    monkeypatch.setattr(replica_launch, "require_mxfp8_source_packet", lambda: calls.append(True))
    hidden = torch.empty((0, 5120), dtype=torch.bfloat16)
    result = route._bounded_permutation_input(hidden, route._SOURCE_FP8_PACKET_MASK)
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
