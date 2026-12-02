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
"""Exercise the public policy, pruned native queues and real PyTorch checkpoint hooks."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from hyper_multicore import MegaMoeActivationPolicy, MegaMoeExperts, mega_moe_checkpoint_contexts
from hyper_multicore.modules.mega_moe.backends.bf16.plan import _build_runtime_artifacts, _build_task_values
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.checkpoint import checkpoint_invocation
from hyper_multicore.modules.mega_moe.replay import ACTIVATION_GMM2, build_stage_replay, replay_stages
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType, validate_runtime_config
from hyper_multicore.scheduler.runtime import serialize_runtime_config


def test_public_policy_and_validation():
    policy = MegaMoeActivationPolicy(dispatch="offload", gmm1="recompute")
    layer = MegaMoeExperts(hidden_size=128, intermediate_size=64, num_experts=4, top_k=2, activation_policy=policy)
    assert layer.activation_policy == policy
    with pytest.raises(ValueError, match="gmm1"):
        MegaMoeActivationPolicy(gmm1="swap-out-weights")
    with pytest.raises(TypeError, match="activation_policy"):
        MegaMoeExperts(hidden_size=128, intermediate_size=64, num_experts=4, top_k=2, activation_policy="recompute")


@pytest.mark.parametrize("precision,arch", [("bf16", 2201), ("bf16", 3510), ("mxfp8", 3510)])
@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("projections", ["keep", "recompute"])
def test_native_slices(precision, arch, mode, projections):
    policy = MegaMoeActivationPolicy(dispatch="recompute", gmm1=projections, activation="recompute", gmm2=projections)
    spec = MegaMoeSpec(128, 512, 128, 8, 2, 1.25, 256, 2, None, 1, 4, dispatch_mode=mode,
                       precision=precision, architecture=arch, activation_policy=policy)
    if precision == "mxfp8":
        full = build_mxfp8_runtime(spec, forward=True)
        graph, config = full.graph, full.config
    else:
        graph, config, _, _ = _build_runtime_artifacts(spec)
    stages = replay_stages(spec)
    assert (ACTIVATION_GMM2 in stages) == (projections == "recompute")
    assert ("activation" in stages) == (projections == "keep")
    for stage, nodes in stages.items():
        replay = build_stage_replay(spec, graph, config, stage, nodes)
        validate_runtime_config(replay, _build_task_values(spec), spec.num_cube_cores)
        assert serialize_runtime_config(replay)
        tasks = replay.all_tasks[:replay.task_num]
        assert len(tasks) >= sum(graph.get_op(name).task_num for name in nodes) > 0
        if stage == "activation" and precision == "bf16":
            assert all(t.task_type == TaskType.TASK_SWI_GLU and t.inputs[0].input_position == 2 for t in tasks)
        transport = [t for t in tasks if t.task_type in (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, TaskType.TASK_SHMEM_GET_MEM)]
        assert bool(transport) == (stage in ("dispatch", "gmm2", ACTIVATION_GMM2))
        assert bool(replay.ready_event) == bool(transport)
        assert bool(replay.completion_event) == (bool(transport) and mode == "pull")
        if stage == "dispatch" and precision == "bf16":
            waits = {t.dependent_event for t in tasks if t.task_type == TaskType.TASK_TERMINATE}
            assert len(waits) == spec.local_experts
            assert all(replay.all_event_num_triggers[e] > 0 for e in waits)
        if precision == "mxfp8" and stage in ("dispatch", "activation", ACTIVATION_GMM2):
            quant = [t for t in tasks if t.task_type in (143, 145)]
            assert quant and all(t.num_outputs == (4 if projections == "recompute" else 2) for t in quant)
            port = 18 if stage == "dispatch" else 21
            assert all(t.outputs[t.num_outputs - 2].input_position == port for t in quant)
        if stage == ACTIVATION_GMM2:
            activation = [t for t in tasks if t.task_type in (TaskType.TASK_SWI_GLU, TaskType.TASK_MX_SWIGLU_QUANT)]
            down = [t for t in tasks if t.task_type in (TaskType.TASK_GROUPED_MATMUL, TaskType.TASK_MX_GMM)]
            assert all(t.dependent_event == EVENT_INVALID_ID for t in activation)
            assert {t.dependent_event for t in down} == {t.trigger_event for t in activation}
            assert {t.dependent_event for t in transport} == {t.trigger_event for t in down}
            assert len({t.trigger_event for t in activation}) == spec.local_experts
            assert {t.inputs[0].input_position for t in activation} == ({2} if precision == "bf16" else {7})
            assert {t.inputs[0].input_position for t in down} == {8}
            if config.queue_layout:
                assert [(q.ready_depth, q.wait_mode, q.poll_interval_us) for q in replay.worker_queues] == [
                    (q.ready_depth, q.wait_mode, q.poll_interval_us) for q in config.worker_queues]
        if stage in ("gmm1", "activation"):
            assert all(t.dependent_event == EVENT_INVALID_ID for t in tasks)


def test_checkpoint_keeps_original_gradient_edges_and_replays_an_opaque_call_once():
    owner = SimpleNamespace(_planner=None)
    calls = []
    hidden = torch.randn(5, requires_grad=True)
    weight = torch.randn(5, requires_grad=True)

    def moe(value, ids, probs, weights, counts):
        calls.append(1)
        return (value * weights[0]).cos()

    def block(value):
        routed = checkpoint_invocation(owner, moe, value.sin(), value.detach(), value, (weight,), None)
        return (routed * value).sin()

    reference = block(hidden)
    expected = torch.autograd.grad(reference.sum(), (hidden, weight))
    calls.clear()
    actual = checkpoint(block, hidden, use_reentrant=False, context_fn=mega_moe_checkpoint_contexts)
    for retain in (True, False):
        gradients = torch.autograd.grad(actual.sum(), (hidden, weight), retain_graph=retain)
        assert all(torch.equal(a, b) for a, b in zip(gradients, expected))
    assert torch.equal(actual, reference)
    assert calls == [1]
