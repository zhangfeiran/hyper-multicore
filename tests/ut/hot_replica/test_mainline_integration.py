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

from dataclasses import replace
import struct
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import Mock, patch

import pytest
import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import invocation, module, route, resources as resource_module
from hyper_multicore.modules.mega_moe.hot_replica import checkpoint as replay, mx_adapter
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import bank, native
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import resources as placement_module
from hyper_multicore.modules.mega_moe.hot_replica.bf16.bank import ReplicaExecutionMode
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import (
    ExpertWeightBinding, PlacementResources, _get_mega_bank, _release_mega_bank,
)
from hyper_multicore.modules.mega_moe.hot_replica.mx_gradient import (
    GRADIENT_HELPERS, MXGradientPool, MXGradientStorage, pack_mx_gradient_return,
)
from hyper_multicore.modules.mega_moe.hot_replica.planner.plan import ExpertExecutionPlan, ExpertReplicaConfig, _replica_transfers
from hyper_multicore.modules.mega_moe.hot_replica.planner.receive import ReplicaCost
from hyper_multicore.modules.mega_moe.numerics import MegaMoeNumericsOptions
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.workspace import _workspace_event_experts


@pytest.mark.parametrize(("precision", "mode", "planner", "ranks", "error", "message"), [
    ("bf16", "push", True, 2, TypeError, "expert_placement"),
    ("bf16", "push", HotReplicaPlanner(), 1, ValueError, "EP group"),
    ("mxfp8", "push", HotReplicaPlanner(), 2, ValueError, "float32 partial weight gradients"),
    ("mxfp8", "pull", HotReplicaPlanner(), 2, ValueError, "Push and the built-in planner"),
])
def test_unsupported_configuration_fails_before_binding(precision, mode, planner, ranks, error, message):
    """Reject unsupported placement options before device resource binding."""
    with patch.object(module, "_resolve_ep_size", return_value=ranks), pytest.raises(error, match=message):
        MegaMoeExperts(
            hidden_size=128, intermediate_size=128, num_experts=4, top_k=2, precision=precision,
            tuning_options=MegaMoeTuningOptions(dispatch_mode=mode, expert_placement=planner),
        )


@pytest.mark.parametrize("mode", [None, "push", "pull"])
def test_bf16_transports_accept_the_same_placement_limits(mode):
    """Both transports bind explicit topology, receive and guest-slot settings."""
    with patch.object(module, "_resolve_ep_size", return_value=2):
        planner = HotReplicaPlanner(replica_slots_per_rank=7, receive_capacity_percent=102, cross_node_cost=1.5)
        expert = MegaMoeExperts(
            hidden_size=128, intermediate_size=128, num_experts=16, top_k=2,
            tuning_options=MegaMoeTuningOptions(dispatch_mode=mode, expert_placement=planner),
        )
    try:
        spec = expert._resource_group.specification  # pylint: disable=protected-access
        assert spec["dispatch_mode"] == (mode or "push") and spec["hot_replica"]
        limits = spec["replica_slots_per_rank"], spec["receive_capacity_percent"], spec["cross_node_cost"]
        owner = SimpleNamespace(spec=MegaMoeSpec(128, 128, 128, 16, 2, None, 256, 2, None, 0, 24))
        owner.placement = PlacementResources(owner, spec, False)
        assert resource_module._MegaMoeExecutionResources.lifecycle_signature(owner)[1] == (False, *limits)
        assert limits == (7, 102, 1.5)
    finally:
        expert.close()


@pytest.mark.parametrize("slots", [None, 1, 2, 6])
def test_mx_budget_sizes_the_route_and_workspace(slots):
    from hyper_multicore.modules.mega_moe import module

    with patch.object(module, "_resolve_ep_size", return_value=2):
        expert = MegaMoeExperts(
            hidden_size=128, intermediate_size=128, num_experts=12, top_k=2, precision="mxfp8",
            numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype="float32"),
            tuning_options=MegaMoeTuningOptions(expert_placement=HotReplicaPlanner(replica_slots_per_rank=slots)),
        )
    try:
        options = expert._resource_group.specification  # pylint: disable=protected-access
        parent = SimpleNamespace(spec=SimpleNamespace(num_experts=12, ep_size=2, local_experts=6))
        resources = mx_adapter.MXPlacementResources(parent, replica_slots_per_rank=options["replica_slots_per_rank"])
        cap = 6 if slots is None else slots
        assert resources.config.replica_slots_per_rank == cap
        assert _workspace_event_experts(options) == resources.config.physical_experts == 12 + 2 * cap
    finally:
        expert.close()


@pytest.mark.parametrize("runtime_rows", [False, True])
@pytest.mark.parametrize("manifest_capabilities", [False, True])
def test_a3_bf16_pull_requires_runtime_row_get(tmp_path, runtime_rows, manifest_capabilities):
    """Check capability agreement against both legacy and current ascend910_93 wheels."""
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu", index=0), dtype=torch.bfloat16)
    artifacts = {"soc": "ascend910_93", "bridge": "bridge.so", "kernels": "kernels.so"}
    (tmp_path / artifacts["bridge"]).touch()
    (tmp_path / artifacts["kernels"]).touch()
    build_info = {"a3_replica_bf16_partials": True}
    if runtime_rows:
        build_info["a3_bf16_pull_runtime_rows"] = True
    selected = {"root": tmp_path, "variant": {"hot_replica": artifacts}, "build_info": build_info}
    architecture = {"npu_arch": 2201, "shmem_root": "shmem/lib/arch22"}
    if manifest_capabilities:
        architecture["capabilities"] = {"bf16_replica_partials": True, "bf16_pull_runtime_rows": runtime_rows}
        build_info.clear()
    selected["manifest"] = {"architectures": {"arch22": architecture}}
    native._selection.cache_clear()
    with (
        patch.object(resource_module, "load_torch_npu"),
        patch.object(resource_module, "query_npu_arch", return_value=2201),
        patch.object(torch.npu, "get_device_name", return_value="Ascend910_9391"),
        patch.object(native, "validate_native_compatibility", return_value=selected),
        patch.object(resource_module._collective, "exchange", side_effect=lambda value, **_: [value, value]),
    ):
        assert resource_module.require_capability(tensor, None) == (True, (0, 0))
        expected = nullcontext() if runtime_rows else pytest.raises(RuntimeError, match="runtime-row GET support")
        with expected:
            assert resource_module.require_capability(tensor, None, dispatch_mode="pull") == (True, (0, 0))
    native._selection.cache_clear()


@pytest.mark.parametrize(("name", "arch", "message"), [
    ("Ascend910B2", 2201, "ascend910_93"),
    ("Ascend950", 3510, "ascend910_93"),
    ("Ascend910_9391", 2201, "no arch22 BF16 HotReplica"),
])
def test_placement_requires_a3_and_the_optional_native_artifacts(name, arch, message):
    """Require both ascend910_93 hardware and a framework adapter that carries HotReplica."""
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu", index=5), dtype=torch.bfloat16)
    native._selection.cache_clear()
    with (
        patch.object(resource_module, "load_torch_npu"),
        patch.object(resource_module, "query_npu_arch", return_value=arch),
        patch.object(torch.npu, "get_device_name", return_value=name) as device_name,
        patch.object(native, "validate_native_compatibility", return_value={
            "variant": {}, "manifest": {"architectures": {"arch22": {"npu_arch": 2201}}},
        }) as manifest,
        pytest.raises((RuntimeError, ValueError), match=message),
    ):
        resource_module._require_a3(tensor)
    device_name.assert_called_once_with(5)
    assert manifest.called == name.startswith("Ascend910_93")


def test_failed_weight_publication_releases_bank():
    pool = Mock(requires_mte_edges=False)
    pool.prefetch.side_effect = RuntimeError("launch failed")
    binding = ExpertWeightBinding(pool, SimpleNamespace(copies=object(), borrowed_capacity=1), "EOI")
    with pytest.raises(RuntimeError, match="launch failed"):
        binding.acquire((object(), object()))
    pool.release.assert_called_once()


def test_failed_split_publication_drains_streams_before_bank_release():
    pool = Mock(requires_mte_edges=False)
    pool.pipeline.begin.side_effect = RuntimeError("peer copy failed")
    binding = ExpertWeightBinding(pool, Mock(), "EIO", execution_mode=ReplicaExecutionMode.FP32_BAND)
    with patch.object(bank, "_ordered_transfers",
               return_value=nullcontext()), pytest.raises(RuntimeError, match="peer copy failed"):
        binding.acquire((object(), object()))
    assert [name for name, _, _ in pool.method_calls][-2:] == ["pipeline.complete", "release"]
    assert pool.pipeline.resident is None


def test_staged_binding_rejects_gradient_return():
    """Staged weights are forward-only and cannot claim a backward lease."""
    pool = Mock()
    binding = ExpertWeightBinding(pool, Mock(), "EOI")
    with pytest.raises(RuntimeError, match="requires a fused dW band protocol"):
        binding.acquire((torch.empty(1),), backward=True)
    pool.claim.assert_not_called()


def test_configuration_mismatch_fails_before_optional_capability_collective():
    """A disagreement on custom planner settings must precede HotReplica collectives."""
    cls = resource_module._MegaMoeExecutionResources
    group = object()
    spec = SimpleNamespace(local_num_tokens=128, ep_size=2, ep_group=group, expert_weight_layout="EIO",
                           architecture=2201)
    specification = {"hot_replica": True, "ep_group": group, "planner_key": ("example", "Skew", 1.5)}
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
        local = dict(specification, planner_key=("example", "Skew", 2.0))
        cls(local, torch.empty(1, 1), expert_weight_layout="EIO", shared=False, active_specifications=(local,))
    gate.assert_not_called()
    heap.assert_not_called()


@pytest.mark.parametrize(("case", "error", "message"), [
    ("reuse", None, ""),
    ("changed_input", None, ""),
    ("changed_version", None, ""),
    ("dump_mismatch", None, ""),
    ("changed_counts", RuntimeError, "original expert layout"),
    ("bad_local_counts", ValueError, "tokens_per_expert"),
    ("bad_peer_weight", ValueError, "expert weights"),
])
def test_checkpoint_vote(monkeypatch, case, error, message):
    """Agree on reuse, or converge rank-local failures without preparing a new layout."""
    monkeypatch.setattr(torch.npu, "current_stream", lambda _device: "stream")
    hidden, probs, ids = torch.ones(1, 4), torch.ones(1, 2), torch.tensor([[0, 1]], dtype=torch.int32)
    counts = torch.ones(2, dtype=torch.int32)
    spec = SimpleNamespace(ep_size=2, ep_group=object(), num_experts=2)
    meta = route.PreparedTopKRoute(hidden, ids, counts, counts, object())
    tape = replay.ReplayCheckpoint(Mock(side_effect=(0, int(case == "changed_version"))))
    owner = object()
    with tape.scope(False):
        record, _ = replay.route_record(owner)
        invocation._record_checkpoint_route(meta, record, counts, ids, 15)
        record.inputs, record.input_versions = (hidden, probs), (0, 0)
        record.activation = object()
    assert record.supplied_counts.data_ptr() != counts.data_ptr()

    def _gather(out, flag, **_kwargs):
        out.copy_(flag.expand_as(out))
        if case == "dump_mismatch":
            out[1] |= route._TENSOR_DUMP_MASK
        if case == "bad_peer_weight":
            out[1] = route._INVALID_WEIGHT_MASK

    monkeypatch.setattr(replay.dist, "all_gather_into_tensor", _gather)
    if case == "changed_input":
        hidden.add_(1)
    if case == "changed_counts":
        counts.add_(1)
    expected = nullcontext() if error is None else pytest.raises(error, match=message)
    with tape.scope(True, non_reentrant=case == "changed_counts"), expected:
        restored, _ = replay.route_record(owner)
        ok = replay.agree_replay(restored, hidden, ids, probs,
                                 counts[:1] if case == "bad_local_counts" else counts, spec, 15)
        assert ok == (case in ("reuse", "changed_input"))
        assert restored.allow_activation == (case == "reuse")


def test_nonreentrant_checkpoint_context_can_replay_a_retained_graph():
    """Reset the replay cursor for each retained backward through the same checkpoint."""
    tape = replay.ReplayCheckpoint(lambda: 0)
    owner = object()
    phases = []

    def layer(value: torch.Tensor) -> torch.Tensor:
        """Record the checkpoint phase before returning the CPU result."""
        record, is_replay = replay.route_record(owner)
        assert record.owner is owner
        phases.append(is_replay)
        return value.square()

    value = torch.tensor([2.0], device="cpu", requires_grad=True)
    # An installed NPU backend can become the checkpoint fallback even for CPU inputs.
    with patch.object(DefaultDeviceType, "get_device_type", return_value="cpu"):
        result = checkpoint(layer, value, use_reentrant=False, context_fn=tape.contexts)
        result.backward(retain_graph=True)
        result.backward()
    torch.testing.assert_close(value.grad, value.new_tensor([8.0]))
    assert phases == [False, True, True] and not replay.is_checkpointing()


def test_a5_bounded_placement_reuses_both_phases_of_the_same_route():
    """Retain distinct prices and B0 results until source counts or peer reachability change."""
    spec = MegaMoeSpec(128, 4096, 1408, 8, 2, 1.25, 384, 2, None, 0, 32, architecture=3510)
    placement = placement_module.BoundedPlacement(spec)
    hidden = torch.zeros(4, 128)
    ids = torch.zeros(4, 2, dtype=torch.int32)
    counts = torch.zeros(2, 8, dtype=torch.int32)
    counts[:, 0] = 8
    planner = Mock()
    training, forward = ReplicaCost(), ReplicaCost(matrix_copy=4.)
    peers = ((True, True), (True, True))
    geometry = Mock()
    planner._search.side_effect = lambda *args, **kwargs: object() if args[3] == training else None

    def select(prices, peer_edges=peers):
        return placement.select(hidden, ids, counts, [8, 8], None, prices, planner=planner, peer_edges=peer_edges)

    with patch.object(placement_module, "render_geometry", return_value=geometry) as render:
        assert select(training) is geometry.lower.return_value
        assert select(forward) is None
        assert select(training) is geometry.lower.return_value
        assert select(forward) is None
        assert planner._search.call_count == 2 and render.call_count == 1

        counts[0, :2] = torch.tensor([7, 1], dtype=counts.dtype)
        select(training)
        assert planner._search.call_count == 3
        select(training, ((True, False), (False, True)))
        assert planner._search.call_count == 4
        placement.clear()
        assert placement.geometry is None
        select(training, ((True, False), (False, True)))
        assert planner._search.call_count == 5


@pytest.mark.parametrize("batch_experts", [False, True])
def test_a3_wide_receive_limit_uses_the_same_plan_as_auto(batch_experts):
    """Keep the same geometry across checkpoint phases, nonbinding caps and heap growth."""
    spec = MegaMoeSpec(128, 4096, 1408, 8, 2, 1.25, 384, 2, None, 0, 24,
                       expert_weight_layout="EOI", batch_experts=batch_experts, auto_tokens=True)
    parent = SimpleNamespace(spec=spec, workspace=SimpleNamespace(capacity_floor=384))
    tokens = 12288
    hidden = torch.empty(1, spec.hidden_size, dtype=torch.bfloat16).expand(tokens, -1)
    ids = torch.arange(2, dtype=torch.int32).expand(tokens, -1).contiguous()
    counts = [tokens, tokens, 0, 0, 0, 0, 0, 0]
    wire = torch.tensor([[0, tokens, 13, *counts]]*2, dtype=torch.int32)
    snapshot = route.PlacementWireCache().read(wire, spec, None)

    def _select(percent, checkpointing, mask):
        planner = HotReplicaPlanner(receive_capacity_percent=percent)
        options = {"planner_key": (type(planner).__module__, type(planner).__qualname__),
                   "receive_capacity_percent": planner.receive_capacity_percent}
        resources = PlacementResources(parent, options, False, bf16_partials=True, rank_nodes=(0, 0))
        with (
            patch.object(resources, "bind", side_effect=lambda _, placement, **_kwargs: placement),
            patch.object(placement_module, "is_checkpointing", return_value=checkpointing),
        ):
            placed = resources.select(hidden, ids, wire, snapshot.summary, snapshot.source_rows, None,
                                      mask, planner=planner, snapshot=snapshot)
            geometry = resources.bounded.geometry
            with patch.object(parent.workspace, "capacity_floor", snapshot.summary.maximum):
                grown = resources.select(hidden, ids, wire, snapshot.summary, snapshot.source_rows, None,
                                          mask, planner=planner, snapshot=snapshot)
            assert geometry is not None and resources.bounded.geometry is geometry
            torch.testing.assert_close(grown.virtual_ids, placed.virtual_ids)
            return placed
    auto = _select("auto", False, 13)
    assert auto is not None
    for percent, checkpointing, mask in (("auto", True, 0), (200, False, 13), (200, True, 0)):
        placed = _select(percent, checkpointing, mask)
        assert placed is not None
        assert (placed.receive_capacity, placed.borrowed_capacity) == (auto.receive_capacity, auto.borrowed_capacity)
        for field in ("virtual_ids", "counts_by_source", "copies"):
            torch.testing.assert_close(getattr(placed, field), getattr(auto, field))
def test_manifest_checks_custom_policy_settings():
    """Different settings on two ranks fail in the resource configuration exchange."""
    cls = resource_module._MegaMoeExecutionResources
    validate = cls._validate_distributed_configuration
    owner = object.__new__(cls)
    owner.spec = SimpleNamespace(ep_size=2, ep_group=object(), expert_weight_layout="EIO", architecture=2201)
    def agree(results, local, **_kwargs):
        results[:] = [local, local]

    def manifest(key):
        with patch.object(resource_module.dist, "all_gather_object", side_effect=agree) as gather:
            validate(owner, ({"planner_key": ("example", "Skew", key)},))
        return gather.call_args.args[1]

    remote = manifest("1.5")
    def mismatch(results, local, group):
        assert group is owner.spec.ep_group
        results[:] = [local, remote]

    with patch.object(resource_module.dist, "all_gather_object", side_effect=mismatch):
        with pytest.raises(ValueError, match="configurations differ"):
            validate(owner, ({"planner_key": ("example", "Skew", "2.0")},))


def test_mx_transfer_slots_match_the_execution_plan_and_gradient_record():
    """The wire record indexes guest banks while TN events index physical slots."""
    config = ExpertReplicaConfig(num_experts=12, ep_size=2, replica_slots_per_rank=2)
    home = config.home_experts
    copies = ((-1, 8), (1, -1))
    physical = (tuple(range(home)) + copies[0], tuple(range(home, 2 * home)) + copies[1])
    counts = ((0,) * config.num_experts,) * config.ep_size
    dispatch = ((0,) * config.physical_experts,) * config.ep_size
    plan = ExpertExecutionPlan(config, counts, physical, dispatch)
    plan.validate()
    edges = _replica_transfers(copies, home)
    assert edges == plan.transfers
    assert [(edge.target_rank, edge.target_slot, edge.guest_slot(home)) for edge in edges] == [
        (0, home + 1, 1), (1, home, 0),
    ]

    placement = SimpleNamespace(borrowed_capacity=2, copies_by_rank=copies)
    storage = MXGradientStorage(256, 512, 768, 1024, 1280, 1536, 256)
    events = tuple(range(100, 100 + config.slots_per_rank))
    payload = pack_mx_gradient_return(placement, 0, home, events, 128, storage, 1, 16)
    words = struct.unpack(f"<{len(payload) // 8}Q", payload)
    assert words[16:19] == (1, 1, events[home + 1])  # Incoming owner, guest bank, TN event.
    assert words[19:23] == (1, 0, 1, events[1])  # Target, guest bank, owner slot and event.


@pytest.mark.parametrize("local_experts", (4, 6, 8))
def test_mx_snapshot_reuses_validated_totals_in_the_active_plan(local_experts):
    """The validated snapshot takes the same exact placement as the raw count path."""
    ep, tokens, top_k = 32, 4096, 8
    spec = MegaMoeSpec(local_num_tokens=tokens, hidden_size=5120, intermediate_size=1792,
                       num_experts=ep * local_experts, top_k=top_k, initial_capacity_factor=4,
                       receive_capacity=ep * tokens * top_k, ep_size=ep, ep_group=None,
                       rank_id=0, num_cube_cores=32, auto_tokens=True, architecture=3510, precision="mxfp8")
    resource = mx_adapter.MXPlacementResources(SimpleNamespace(spec=spec, workspace=object()))
    assert resource.config.replica_slots_per_rank == local_experts
    resource.nodes = tuple(rank // 8 for rank in range(ep))
    resource._previous_active = True
    wire = torch.zeros((ep, spec.num_experts + 3), dtype=torch.int32)
    wire[:, 1] = tokens
    wire[:, 2] = mx_adapter._TRAINING_MASK
    wire[:, 3:3 + top_k] = tokens
    hidden = SimpleNamespace(shape=(tokens, spec.hidden_size), device=wire.device)
    source_rows = []
    summary, _, _, snapshot = resource._read_route(wire, hidden, None, source_rows, use_snapshot=True)

    def _geometry(plan, *_):
        return SimpleNamespace(plan=plan, storage_bytes=lambda: 0)

    with patch.object(mx_adapter, "_render_geometry", side_effect=_geometry):
        baseline = resource._select(hidden, wire, summary, wire.tolist(), source_rows,
                                    mx_adapter._TRAINING_MASK, None)
        other = mx_adapter.MXPlacementResources(resource.parent, rank_nodes=resource.nodes)
        with patch.object(mx_adapter, "select_replica_plan", wraps=mx_adapter.select_replica_plan) as planner:
            actual = other._select(hidden, wire, summary, None, source_rows, mx_adapter._TRAINING_MASK, None,
                                   snapshot=snapshot, use_snapshot=True)
            repeated = other._select(hidden, wire, summary, None, source_rows, mx_adapter._TRAINING_MASK, None,
                                     snapshot=snapshot, use_snapshot=True)
            planner.assert_called_once()
            assert planner.call_args.kwargs["totals"] == snapshot.expert_totals.tolist()
    assert baseline.plan.transfers
    baseline.plan.validate()
    assert actual.plan == baseline.plan
    assert repeated is actual

    # A negative expert count is invalid even when the source sum is correct.
    wire[0, 3 + top_k] = -1
    wire[0, 4 + top_k] = 1
    with pytest.raises(RuntimeError, match="actual distinct Top-K"):
        resource._read_route(wire, hidden, None, [], use_snapshot=True)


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
    flags = (3 * pool.flag_words + GRADIENT_HELPERS * 16) * 4
    scratch = GRADIENT_HELPERS * 2 * pool.chunk_elements * 4
    assert layout.required_bytes == fp32_guests + flags + scratch + 1024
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


def test_mx_capability_checks_cube_geometry_before_loading_replica_artifacts() -> None:
    """Converge a device limitation during binding, before a hotspot can allocate guest resources."""
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu", index=3), dtype=torch.bfloat16)
    with (
        patch.object(resource_module, "load_torch_npu"),
        patch.object(resource_module, "query_npu_arch", return_value=3510),
        patch.object(resource_module, "validate_native_compatibility") as manifest,
        patch.object(resource_module._collective, "exchange", side_effect=lambda value, **_: [value]),
        pytest.raises(RuntimeError, match="HotReplica capability failed.*requires 32 Cube cores, got 24"),
    ):
        resource_module.require_capability(tensor, None, mx_cube_cores=24)
    manifest.assert_not_called()


def test_a5_bf16_requires_its_own_replica_artifacts(tmp_path):
    """The arch35 BF16 bank is independent of the arch22 and MX artifacts."""
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu", index=0), dtype=torch.bfloat16)
    artifacts = {"soc": "ascend950", "bridge": "bridge.so", "kernels": "kernels.so",
                 "kernel_pipeline": resource_module.A5_BF16_KERNEL_PIPELINE_VERSION}
    selected = {"root": tmp_path, "variant": {"hot_replica_bf16_arch35": artifacts}}
    (tmp_path / artifacts["bridge"]).touch()
    with (
        patch.object(resource_module, "validate_native_compatibility", return_value=selected),
        patch.object(resource_module._collective, "exchange", side_effect=lambda value, **_: [value]),
    ):
        with pytest.raises(RuntimeError, match="Ascend950 BF16 HotReplica artifact is missing: kernels"):
            resource_module.require_capability(tensor, None, architecture=3510)
        (tmp_path / artifacts["kernels"]).touch()
        assert resource_module.require_capability(tensor, None, architecture=3510) == (True, (0,))


def test_a5_mte_peers_require_both_directions_and_refresh_after_restart():
    """A half-reachable peer cannot enter either replica protocol."""
    manager = Mock(root_group=object(), members=(4, 9, 12), epoch=0)
    rows = ((True, True, True), (True, True, True), (False, True, True))
    with (
        patch.object(torch.distributed, "get_rank", return_value=0),
        patch.object(native, "_local_mte_peers", return_value=rows[0]) as probe,
        patch.object(native._collective, "exchange", return_value=[(row, None) for row in rows]) as agree,
    ):
        edges = native.a5_mte_edges(None, manager)
        assert edges == ((True, True, False), (True, True, True), (False, True, True))
        assert native.a5_mte_edges(None, manager) is edges
        probe.assert_called_once_with(None, 0, 3)
        manager.epoch += 1
        agree.return_value = [((True, True, True), None)] * 3
        assert native.a5_mte_edges(None, manager) == ()
        assert probe.call_count == 2


def test_a5_rejects_stale_edges_before_acquiring_bank():
    """A checkpoint or pending backward rechecks its edges after a heap restart."""
    pool = Mock(requires_mte_edges=True, local_experts=2)
    placement = SimpleNamespace(copies_by_rank=((-1,), (0,)))
    binding = ExpertWeightBinding(pool, placement, "EIO", execution_mode=ReplicaExecutionMode.FP32_BAND)
    with (
        patch.object(bank, "a5_mte_edges", return_value=((True, False), (False, True))),
        pytest.raises(RuntimeError, match=r"edge \(0, 1\).*MTE"),
    ):
        binding.acquire((object(), object()), backward=True)
    pool.claim.assert_not_called()


def test_device_prefetch_does_not_save_unused_checkpoint_weights():
    pool = Mock()
    pool.pipeline.device_prefetch = True
    binding = ExpertWeightBinding(pool, Mock(), "EIO", execution_mode=ReplicaExecutionMode.FP32_BAND)
    binding.save_snapshot((object(), object()))
    assert binding.snapshot is None


def test_mx_placement_retains_lifecycle_identity_and_rejects_active_tensor_dump():
    """MX placement preserves lifecycle identity and rejects active Tensor Dump."""
    spec = MegaMoeSpec(128, 128, 128, 16, 2, None, 256, 2, None, 0, 32, architecture=3510, precision="mxfp8")
    owner = SimpleNamespace(spec=spec)
    owner.placement = mx_adapter.MXPlacementResources(
        owner, replica_slots_per_rank=4, dedicated_bank=True, cross_node_cost=1.5, receive_capacity_percent=102,
    )
    assert resource_module._MegaMoeExecutionResources.lifecycle_signature(owner)[1] == (True, 4, 102, 1.5)

    hidden, ids = torch.empty(2, 8), torch.zeros(2, 1, dtype=torch.int32)
    prepared = route.PreparedTopKRoute(hidden, ids, ids, ids, Mock(), weight_binding=Mock(), tensor_dump=True)
    resources = SimpleNamespace(
        spec=SimpleNamespace(dispatch_mode="push", precision="mxfp8"),
        workspace=Mock(),
        placement=SimpleNamespace(prepare_route=Mock(return_value=prepared)),
    )
    with (
        patch.object(invocation, "is_tensor_dump_active", return_value=True),
        pytest.raises(RuntimeError, match="Active HotReplica does not support Tensor Dump"),
    ):
        with invocation.prepare_expert_invocation(hidden, ids, hidden, None, (hidden, hidden), resources):
            pytest.fail("active MX placement must not launch during Tensor Dump")


@pytest.mark.parametrize(("mode", "transport", "manifest_pipeline", "fused"), [
    ("push", "mte", True, True), ("push", "udma", True, True), ("pull", "udma", True, True),
    ("pull", "udma", False, False), ("pull", "mte", True, False),
])
def test_a5_bf16_hard_limit_picks_active_quotas_with_either_execution(mode, transport, manifest_pipeline, fused):
    """A hard limit spills a small overload with both fused and separate replica execution."""
    planner = HotReplicaPlanner(replica_slots_per_rank=1, receive_capacity_percent=100, cross_node_cost=1.5)
    spec = MegaMoeSpec(1024, 256, 256, 12, 1, 4, 2048, 2, None, 0, 32, auto_tokens=True,
                       architecture=3510, dispatch_mode=mode, transport_engine=transport)
    settings = {"receive_capacity_percent": 100, "replica_slots_per_rank": 1, "cross_node_cost": 1.5,
                "planner_key": (type(planner).__module__, type(planner).__qualname__, planner.configuration_key())}
    parent = SimpleNamespace(spec=spec, workspace=None)
    resource = PlacementResources(parent, settings, False, a5_pipeline=manifest_pipeline, rank_nodes=(0, 1))
    assert resource.pipeline_enabled is fused
    ids = torch.tensor([0] * 544 + [6] * 480, dtype=torch.int32).view(-1, 1)
    hidden = torch.empty((1024, 256), dtype=torch.bfloat16)
    wire = torch.zeros((2, 15), dtype=torch.int32)
    wire[:, 3], wire[:, 9] = 544, 480
    summary = route._RouteSummary(1088, 1024, 1088)
    with (patch.object(resource, "bind", side_effect=lambda _, placement, **_kwargs: placement),
          patch.object(resource, "_peer_edges", return_value=()) as peers):
        placed = resource.select(hidden, ids, wire, summary, [1024, 1024], torch.arange(1024), 13,
                                 planner=planner, host_rows=wire.tolist())
        peers.return_value = ((True, False), (False, True))
        with pytest.raises(ValueError, match="bidirectional MTE"):
            resource.select(hidden, ids, wire, summary, [1024, 1024], torch.arange(1024), 13,
                            planner=planner, host_rows=wire.tolist())
    assert placed.receive_capacity == 1024
    assert placed.borrowed_capacity == 1
    assert placed.counts_by_source.sum(1).tolist() == [1024, 1024]


def test_a5_mx_hard_limit_spills_a_k64_group_before_optional_admission():
    spec = MegaMoeSpec(1024, 256, 256, 12, 1, 4, 2048, 2, None, 0, 32, auto_tokens=True,
                       architecture=3510, precision="mxfp8")
    parent = SimpleNamespace(spec=spec, workspace=None, prepare_auto_workspace=Mock(),
                             _route_spec=lambda experts: replace(spec, num_experts=experts))
    resources = mx_adapter.MXPlacementResources(parent, replica_slots_per_rank=2,
                                                receive_capacity_percent=100, rank_nodes=(0, 1))
    wire = torch.zeros((2, 15), dtype=torch.int32)
    wire[:, 3], wire[:, 9] = 544, 480
    hidden = torch.empty((1024, 256), dtype=torch.bfloat16)
    with patch.object(mx_adapter, "_render_geometry", wraps=mx_adapter._render_geometry) as render:
        geometry = resources._select(hidden, wire, route._RouteSummary(1088, 1024, 1088),
                                     wire.tolist(), [1024, 1024], mx_adapter._TRAINING_MASK, None)
    plan = render.call_args.args[0]
    plan.validate()
    assert plan.destination_loads == (1024, 1024)
    edge, = plan.transfers
    assert plan.intervals[edge.target_rank * plan.config.slots_per_rank + edge.target_slot] == (1024, 1088)
    ids = torch.tensor([0] * 544 + [6] * 480, dtype=torch.int32).view(-1, 1)
    inverse = torch.arange(1024, dtype=torch.int32)
    resources.pool = Mock(prefetch=object())
    with patch.object(route, "_permute_topk_input", return_value=(hidden, inverse)) as permute:
        prepared = resources._prepare_virtual(hidden, ids, wire, geometry, 1024, inverse)
    binding = prepared.weight_binding
    assert binding.gradients is resources.pool
    assert binding.placement.route_metadata is prepared.metadata is geometry.metadata
    assert resources.config.replica_slots_per_rank == 2
    assert binding.placement.published_slots == binding.placement.borrowed_capacity == 1
    assert binding.placement.counts_by_source.shape == (2, 14)
    assert binding.placement.virtual_ids.tolist() == [[0]] * 544 + [[7]] * 480
    assert prepared.maximum_received_slots == binding.placement.local_receive_capacity == 1024
    assert permute.call_args.args[1] is binding.placement.virtual_ids
    parent.prepare_auto_workspace.assert_called_once_with(1024, 1024, hidden)
