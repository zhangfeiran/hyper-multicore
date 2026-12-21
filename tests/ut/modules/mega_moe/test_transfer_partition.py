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
"""Check planned coverage, event counts and queue ownership across transport protocols."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import resources
from hyper_multicore.modules.mega_moe.backends.bf16.plan import _build_runtime_artifacts
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.resources import _MegaMoeExecutionResources
from hyper_multicore.modules.mega_moe.schedule import explain_schedule
from hyper_multicore.modules.mega_moe.schedule_policy import fixed_transfer_spec
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.transport import validate_peer_pairs, validate_transport_owners
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.alltoall import ShmemTaskPartition


def _spec(**changes):
    """Use asymmetric splits so the two stage grids cannot be confused."""
    spec = MegaMoeSpec(8192, 2048, 512, 256, 8, None, 8192, 4, None, 0, 24,
                       ready_depth=8, dispatch_split=4096, combine_split=256)
    return replace(spec, **changes)


def _check_transfers(cfg, spec, lanes):
    """Validate every transfer, including credits from peers with no rows."""
    transfers = [t for t in cfg.all_tasks[:cfg.task_num] if t.task_type in
                 (TaskType.TASK_SHMEM_GET_MEM, TaskType.TASK_SHMEM_PUT_MEM_SIGNAL)]
    assert len(transfers) == 2 * spec.num_experts * lanes
    assert all(t.task_split_num == spec.num_experts * lanes and
               t.extra_value_1 & ShmemTaskPartition.RUNTIME_ROWS for t in transfers)
    assert sum(t.task_type == TaskType.TASK_SHMEM_GET_MEM for t in transfers) == (
        spec.num_experts * lanes if spec.dispatch_mode == "pull" else 0)
    assert cfg.all_event_num_triggers[transfers[0].trigger_event] == spec.ep_size * lanes
    assert serialize_runtime_config(cfg)


@pytest.mark.parametrize("ep,cubes,tokens,lanes", [
    (1, 20, 512, 2), (2, 24, 4096, 12), (4, 24, 128, 1), (4, 24, 8192, 12),
    (8, 24, 4096, 6), (16, 22, 2048, 3), (32, 24, 4096, 2), (64, 24, 4096, 1),
])
@pytest.mark.parametrize("mode", ["push", "pull"])
def test_runtime_grids(ep, cubes, tokens, lanes, mode):
    """Cover small buckets, non-integral worker ratios and more peers than workers."""
    spec = _spec(ep_size=ep, num_cube_cores=cubes, num_experts=max(ep, 64), schedule_tokens=tokens,
                 dispatch_mode=mode, compact_pull=True, lowering="compact")
    fwd, forward, bwd, backward = _build_runtime_artifacts(spec)
    for graph, cfg in ((fwd, forward), (bwd, backward)):
        assert graph.get_op("dispatch").compact_lanes == graph.get_op("combine").compact_lanes == lanes
        assert graph.get_op("activation").compact_lanes == min(2 * cubes, ep * lanes)
        _check_transfers(cfg, spec, lanes)


@pytest.mark.parametrize("mode", ["push", "pull"])
def test_split_and_merge_owners_share_thresholds(mode):
    """Reserving return workers must never change a wire credit on the owner rank."""
    spec = _spec(ep_size=8, num_experts=72, schedule_tokens=2048, dispatch_mode=mode,
                 compact_pull=True, lowering="compact")
    for owner in (False, True):
        _, _, _, cfg = _build_runtime_artifacts(
            spec, replica_pipeline=True, reserve_merge_workers=owner)
        _check_transfers(cfg, spec, 6)
        if owner:
            assert all(q.begin == cfg.task_index_num[1] for q in cfg.worker_queues[spec.num_cube_cores::2])


@pytest.mark.parametrize("tokens,split", [(2048, 128), (8192, 256)])
def test_small_skew_counterexamples_keep_dense_default(tokens, split):
    """A low saving on a small grid may still lose to the FIFO plan."""
    spec = _spec(num_experts=32, top_k=2, intermediate_size=768, schedule_tokens=tokens,
                 dispatch_split=split, combine_split=split)
    _, auto, _, _ = _build_runtime_artifacts(spec)
    _, dense, _, _ = _build_runtime_artifacts(replace(spec, lowering="dense"))
    assert serialize_runtime_config(auto) == serialize_runtime_config(dense)
    _, compact, _, _ = _build_runtime_artifacts(replace(spec, lowering="compact"))
    _check_transfers(compact, spec, 2 if tokens == 2048 else 6)


@pytest.mark.parametrize("engine,mode,d_tiles", [("udma", "push", 1), ("udma", "pull", 1),
                                                ("mte", "push", 1), ("mte", "pull", 4)])
def test_explicit_owners_and_activation(engine, mode, d_tiles):
    """Preserve fixed-row transfer metadata alongside persistent BF16 activations."""
    spec = _spec(architecture=3510, transport_engine=engine, num_cube_cores=32, ep_size=8, num_experts=64,
                 dispatch_mode=mode, dispatch_split=128, lowering="compact", intermediate_size=2048)
    g, f, b, d = _build_runtime_artifacts(spec)
    for graph, cfg in ((g, f), (b, d)):
        assert graph.get_op("activation").compact_lanes == 32
        for name, tiles in (("dispatch", d_tiles), ("combine", 1)):
            op = graph.get_op(name)
            assert op.task_num == tiles * spec.num_experts
            assert not hasattr(op, "compact_lanes")
            assert op.split_value * tiles >= spec.plan_tokens
        assert serialize_runtime_config(cfg)


@pytest.mark.parametrize("mode", ["push", "pull"])
def test_mx_compact_preserves_dual_qp_and_pairing(mode):
    """Compact the fixed row grid before serializing the MX queues."""
    tuning = MegaMoeTuningOptions(dispatch_mode=mode, scheduler=MegaMoeSchedulerOptions(lowering="compact"))
    layer = MegaMoeExperts(hidden_size=512, intermediate_size=512, num_experts=64,
                           top_k=4, precision="mxfp8", tuning_options=tuning)
    layer.close()
    original = _spec(local_num_tokens=2176, ep_size=64, num_experts=128, num_cube_cores=32,
                     precision="mxfp8", architecture=3510, transport_engine="udma", dispatch_mode=mode,
                     udma_dual_qp=True, pair_peer_puts=True, lowering="compact", dispatch_split=128)
    spec = fixed_transfer_spec(original)
    assert original.dispatch_split == 128 and spec.dispatch_split == spec.combine_split == 2176
    for forward in (True, False):
        plan = build_mxfp8_runtime(spec, forward=forward)
        queues = [q["tasks"] for q in explain_schedule(plan.config)["queues"] if q["kind"] == "aiv"]
        validate_transport_owners(plan.config, spec, queues)
        validate_peer_pairs(plan.config, spec, queues)
        assert plan.graph.get_op("dispatch").task_num == plan.graph.get_op("combine").task_num == spec.num_experts


def test_fixed_rows_preserve_wave_and_explicit_dense():
    """Row dependency tables and exact fixed partition requests retain both original splits."""
    spec = _spec(architecture=3510, transport_engine="udma", precision="mxfp8")
    for preserved in (replace(spec, lowering="dense"), replace(spec, compute_split=256, schedule_policy="token_wave")):
        assert fixed_transfer_spec(preserved) is preserved


@pytest.mark.parametrize("capability", [False, True])
def test_runtime_get_capability(capability):
    """Bind ordinary Pull from the validated native backend without a device name match."""
    owner = _MegaMoeExecutionResources.__new__(_MegaMoeExecutionResources)
    owner.spec = _spec(dispatch_mode="pull", ep_size=1)
    sdk = {"npu_arch": 2201, "capabilities": {"bf16_pull_runtime_rows": capability}}
    selected = {"manifest": {"architectures": {"arch22": sdk}}}
    with patch.object(resources, "validate_native_compatibility", return_value=selected):
        # pylint: disable-next=protected-access
        owner._validate_distributed_configuration(({},), device=SimpleNamespace(index=0))
    assert owner.spec.compact_pull == capability


@pytest.mark.parametrize("field", [-3, -2])
def test_different_worker_budget_or_get_support_fails_before_allocation(field):
    """Incompatible worker counts and selected backend flags change event thresholds."""
    owner = _MegaMoeExecutionResources.__new__(_MegaMoeExecutionResources)
    owner.spec = _spec()

    def gather(reports: list, value: tuple, **_kwargs: object) -> None:
        """Inject one incompatible peer into the EP manifest."""
        manifest, has_ub, failure = value
        peer = list(manifest)
        peer[field] = 32 if field == -3 else True
        reports[:] = [value] * 3 + [(tuple(peer), has_ub, failure)]

    with (patch.object(resources.dist, "all_gather_object", side_effect=gather),
          pytest.raises(ValueError, match="configurations differ")):
        # pylint: disable-next=protected-access
        owner._validate_distributed_configuration(({},))


@pytest.mark.parametrize("ep,experts,tokens,top_k,split,expected", [
    (2, 48, 2048, 8, 4096, None), (2, 96, 2048, 4, 4096, None),
    (2, 128, 4096, 4, 256, 6), (4, 256, 4096, 8, 4096, 12),
    (4, 256, 8192, 8, 256, 12), (4, 256, 512, 8, 128, 2), (4, 256, 128, 8, 4096, 1),
    (8, 128, 4096, 4, 256, 6), (16, 128, 4096, 4, 256, 3),
])
def test_auto_pressure_and_lane_budget(ep, experts, tokens, top_k, split, expected):
    """Preserve measured small and underfilled controls while sizing larger pipelines."""
    spec = _spec(ep_size=ep, num_experts=experts, schedule_tokens=tokens, top_k=top_k,
                 dispatch_split=split, combine_split=split)
    graph, forward, _, backward = _build_runtime_artifacts(spec)
    assert getattr(graph.get_op("dispatch"), "compact_lanes", None) == expected
    if expected:
        for cfg in (forward, backward):
            _check_transfers(cfg, spec, expected)


def test_small_mte_pull_retains_automatic_tiling():
    """Keep existing automatic BF16 coarsening while honoring asymmetric user splits."""
    spec = _spec(architecture=3510, transport_engine="mte", num_experts=32, ep_size=8,
                 num_cube_cores=32, dispatch_mode="pull", auto_tokens=True, dispatch_split=128)
    tiled = fixed_transfer_spec(spec)
    assert tiled.dispatch_split == 1024 and tiled.combine_split == 256
    assert fixed_transfer_spec(replace(spec, lowering="dense")).dispatch_split == 128
