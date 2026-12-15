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
"""Regression coverage for single-backend placement and original-route fallback."""

# These integration tests inspect private route metadata and collective state.
# pylint: disable=protected-access

from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import Mock, patch

import pytest
import torch
from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import module, resources as resource_module
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import native
from hyper_multicore.modules.mega_moe.hot_replica.bf16.bank import ExpertWeightBinding, ReplicaExecutionMode


@pytest.mark.parametrize("options", [
    {}, {"replica_slots_per_rank": True}, {"replica_slots_per_rank": 0},
    {"receive_capacity_percent": 99}, {"receive_capacity_percent": 2**31},
    {"receive_capacity_percent": None}, {"receive_capacity_percent": False},
])
def test_invalid_placement_budget(options):
    with pytest.raises(ValueError):
        HotReplicaPlanner(**options)


@pytest.mark.parametrize("case", ["pull", "unbounded", "single", "slots", "custom"])
def test_unsupported_configuration_fails_before_binding(case):
    planner = HotReplicaPlanner(replica_slots_per_rank=5 if case == "slots" else 2)
    options = MegaMoeTuningOptions(expert_placement=object() if case == "custom" else planner,
                                   dispatch_mode="pull" if case == "pull" else None,
                                   device_route_token_bound=None if case == "unbounded" else 1024)
    with patch.object(module, "_resolve_ep_size", return_value=1 if case == "single" else 2), \
            pytest.raises(TypeError if case == "custom" else ValueError):
        MegaMoeExperts(hidden_size=128, intermediate_size=128, num_experts=8, top_k=2, tuning_options=options)


@pytest.mark.parametrize(("name", "arch", "message"), [
    ("Ascend910B2", 2201, "ascend910_93"),
    ("Ascend950", 3510, "no arch35 BF16 HotReplica"),
    ("Ascend910_9391", 2201, "no arch22 BF16 HotReplica"),
])
def test_placement_requires_supported_device_and_native_artifacts(name, arch, message):
    """Require supported hardware and a framework adapter that carries HotReplica."""
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu", index=5), dtype=torch.bfloat16)
    native._selection.cache_clear()
    with (
        patch.object(resource_module, "load_torch_npu"),
        patch.object(resource_module, "query_npu_arch", return_value=arch),
        patch.object(torch.npu, "get_device_name", return_value=name) as device_name,
        patch.object(native, "validate_native_compatibility", return_value={
            "variant": {}, "manifest": {"architectures": {"arch22": {"npu_arch": 2201}, "arch35": {"npu_arch": 3510}}},
        }) as manifest,
        pytest.raises((RuntimeError, ValueError), match=message),
    ):
        resource_module._require_bf16(tensor)
    device_name.assert_called_once_with(5)
    assert manifest.called == (arch == 3510 or name.startswith("Ascend910_93"))


def test_failed_weight_publication_releases_bank():
    pool = Mock()
    pool.pipeline.begin.side_effect = RuntimeError("launch failed")
    binding = ExpertWeightBinding(pool, Mock(), "EOI", ReplicaExecutionMode.FP32_BAND, Mock())
    with patch("hyper_multicore.modules.mega_moe.hot_replica.bf16.bank._ordered_transfers", return_value=nullcontext()):
        with pytest.raises(RuntimeError, match="launch failed"):
            binding.acquire((Mock(), Mock()))
    pool.pipeline.invalidate.assert_called_once()
    pool.release.assert_called_once()


def test_configuration_mismatch_fails_before_optional_capability_collective():
    """A disagreement on receive budgets must precede HotReplica collectives."""
    cls = resource_module._MegaMoeExecutionResources
    group = object()
    spec = SimpleNamespace(local_num_tokens=128, ep_size=2, ep_group=group, expert_weight_layout="EIO",
                           architecture=2201)
    specification = {"hot_replica": True, "ep_group": group, "receive_capacity_percent": 150}
    owner = cls.__new__(cls)
    owner.spec = spec

    def _agree(results, local, **_kwargs):
        """Capture one valid resource report to replay as the other EP rank."""
        results[:] = [local, local]

    with patch.object(resource_module.dist, "all_gather_object", side_effect=_agree) as gather:
        owner._validate_distributed_configuration((specification,))
    remote = gather.call_args.args[1]

    def _disagree(results, local, **_kwargs):
        results[:] = [local, remote]

    with (
        patch.object(resource_module, "bind_mega_moe_spec", return_value=spec),
        patch.object(resource_module.dist, "is_initialized", return_value=True),
        patch.object(resource_module.dist, "all_gather_object", side_effect=_disagree),
        patch.object(resource_module, "require_capability") as gate,
        patch.object(resource_module, "_get_heap_manager") as heap,
        pytest.raises(ValueError, match="configurations differ"),
    ):
        local = dict(specification, receive_capacity_percent=200)
        cls(local, torch.empty(1, 1), expert_weight_layout="EIO", shared=False, active_specifications=(local,))
    gate.assert_not_called()
    heap.assert_not_called()


def test_ascend950_requires_fp32_gradient_return_artifact():
    """Do not substitute partial BF16 bands for the A5 FP32 return protocol."""
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu", index=0), dtype=torch.bfloat16)
    with (
        patch.object(resource_module, "load_torch_npu"),
        patch.object(resource_module, "query_npu_arch", return_value=3510),
        patch.object(torch.npu, "get_device_name", return_value="Ascend950"),
        patch.object(resource_module, "load_replica_capabilities", return_value={}) as capabilities,
    ):
        with pytest.raises(RuntimeError, match="device gradient return"):
            resource_module._require_bf16(tensor)
        capabilities.return_value = {"bf16_replica_fp32_return": True}
        assert not resource_module._require_bf16(tensor)


@pytest.mark.parametrize("arch,engine", [(2201, "mte"), (3510, "udma")])
def test_first_bf16_placement_loads_capacity_repair_before_checking_ops(arch, engine):
    """Cold starts without a previous B0 launch must register the planner first."""
    spec = SimpleNamespace(precision="bf16", architecture=arch, transport_engine=engine,
                           hidden_size=3584, intermediate_size=1792, ep_size=16, local_experts=8,
                           partial_weight_grad_dtype="float32")
    ops = SimpleNamespace()
    bridge = Mock()
    with (
        patch.object(torch.ops, "hyper_multicore", ops),
        patch.object(resource_module.multicore_ops, "_load_native",
                     side_effect=lambda: setattr(ops, "capacity_replica_route_k64", Mock())),
        patch.object(resource_module, "load_bridge", return_value=bridge),
    ):
        resource_module._require_device_replica(spec, False, 2)
        bridge.replica_role_words.assert_called_once_with(16, 8, 2)
        spec.partial_weight_grad_dtype = "bfloat16"
        if arch == 3510:
            with pytest.raises(ValueError, match="float32 partial"):
                resource_module._require_device_replica(spec, True, 2)
        else:
            with pytest.raises(RuntimeError, match="partial-gradient bands"):
                resource_module._require_device_replica(spec, False, 2)
            spec.transport_engine = "udma"
            with pytest.raises(ValueError, match="MTE"):
                resource_module._require_device_replica(spec, True, 2)
        bridge.replica_role_words.assert_called_once()
