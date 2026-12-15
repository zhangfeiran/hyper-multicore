# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test byte equality, replay scope, and exact MX worker dependencies on CPU."""

from dataclasses import dataclass

import pytest
import torch

from hyper_multicore.modules.mega_moe.backends.mxfp8.replica_backend import _checkpoint_config, _device_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.replica_graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.hot_replica.checkpoint import ReplayCheckpoint
from hyper_multicore.modules.mega_moe.hot_replica.mx_checkpoint import prepare_output_replay
from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import phase_invariant_source, replica_share_mask
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.replica_quantization_mxfp8 import MX_SWIGLU_TASK

ENV = 'HYPER_MULTICORE_A5_MX_CHECKPOINT_OUTPUT'


@pytest.mark.parametrize("ep,rank", [(8, 3), (32, 9), (48, 42)])
@pytest.mark.parametrize("waves", [False, True])
@pytest.mark.parametrize("keep_up", [True, False])
def test_prefix_keeps_every_dependency_and_qp(ep, rank, waves, keep_up):
    spec = MegaMoeSpec(local_num_tokens=4096, hidden_size=5120, intermediate_size=1792, num_experts=ep * 7,
                       top_k=8, initial_capacity_factor=5., receive_capacity=65536, ep_size=ep, ep_group=None,
                       rank_id=rank, num_cube_cores=32, dispatch_mode='push', dispatch_split=4096, combine_split=4096,
                       architecture=3510, transport_engine='udma', precision='mxfp8', prioritize_routed_backward=True,
                       partial_weight_grad_dtype='float32', device_replica_planner=True, max_receive_rows=65536,
                       apply_probs_before_fc2=True)
    host = build_mxfp8_runtime(spec, forward=True, home_experts=6,
                               row_waves=waves, split_input=waves, wave_lookahead=waves)
    full = host.config
    original = serialize_runtime_config(full)
    prefix = _checkpoint_config(host, 'up' if keep_up else 'output')
    assert serialize_runtime_config(full) == original
    assert bytes(prefix.worker_queues) == bytes(full.worker_queues)
    assert bytes(prefix.all_event_num_triggers) == bytes(full.all_event_num_triggers)
    assert prefix.ready_event == full.ready_event
    changed = 0
    for index in range(full.task_num + 1):
        task, old = prefix.all_tasks[index], full.all_tasks[index]
        if task.task_type != old.task_type:
            changed += 1
            assert task.task_type == TaskType.TASK_BEGIN_TASK_GRAPH
            assert old.outputs[0].input_position in ((7, 11, 12) if keep_up else (11, 12))
            task.task_type = old.task_type
        assert bytes(task) == bytes(old)
    assert changed == ep * 7 + 7 * 32 * (1 + int(keep_up)) * (1 + int(waves))
    runtime = _device_runtime(host, 'cpu', spec)
    vote = torch.tensor([True])
    config = runtime.checkpoint_activation if keep_up else runtime.checkpoint_prefix
    assert torch.equal(torch.where(vote, config, runtime.runtime), config)
    assert not torch.equal(runtime.runtime, config)
    assert torch.equal(torch.where(~vote, config, runtime.runtime), runtime.runtime)
    stripped = _checkpoint_config(host, 'state')
    assert runtime.checkpoint_state.numel() == runtime.runtime.numel()
    assert not torch.equal(config, runtime.checkpoint_state)
    final = full.all_tasks[full.task_num].dependent_event
    assert full.ready_event == stripped.ready_event != final
    assert bytes(full.worker_queues) == bytes(stripped.worker_queues)
    assert bytes(stripped.all_tasks[full.task_num]) == bytes(full.all_tasks[full.task_num])
    tasks = stripped.all_tasks[:full.task_num]
    assert all(t.task_type == TaskType.TASK_BEGIN_TASK_GRAPH and t.dependent_event == EVENT_INVALID_ID
               and t.trigger_event != full.ready_event and t.trigger_event < stripped.event_capacity for t in tasks)
    assert sum(t.trigger_event == final for t in tasks) == stripped.all_event_num_triggers[final]
    activation = _checkpoint_config(host, 'input')
    assert runtime.checkpoint_input.numel() == runtime.runtime.numel()
    assert bytes(activation.worker_queues) == bytes(full.worker_queues)
    assert bytes(activation.all_event_num_triggers) == bytes(full.all_event_num_triggers)
    activated = 0
    for index in range(full.task_num):
        candidate = activation.all_tasks[index]
        reference = full.all_tasks[index]
        if reference.task_type == MX_SWIGLU_TASK:
            assert candidate.dependent_event == EVENT_INVALID_ID
            candidate.dependent_event = reference.dependent_event
            assert bytes(candidate) == bytes(reference)
            activated += 1
        else:
            assert bytes(candidate) == bytes(tasks[index])
    assert activated == host.graph.get_op('swiglu_quant').task_num > 0
    assert serialize_runtime_config(full) == original


@pytest.mark.parametrize('miss', ['none', 'owner', 'signed_zero', 'ids', 'score', 'count', 'stream', 'version',
                                  'peer', 'shape', 'policy'])
def test_checkpoint_falls_back_as_a_group(monkeypatch, miss):
    monkeypatch.setenv(ENV, '1')
    owner, stream = object(), object()
    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    ids, p, counts = torch.arange(4), torch.ones(4), torch.ones(4, dtype=torch.int32)
    version = 7
    tape = ReplayCheckpoint(lambda: version)
    def vote(mask):
        return prepare_output_replay(owner, x, ids, p, counts, mask, stream)
    f = torch.randn_like(x)
    expected = f.clone()
    wire = torch.tensor([0, 4, 0, 1, 1, 1, 1], dtype=torch.int32)
    assert vote(0) is None
    with tape.scope(False):
        state = vote(256)
        assert state.contribute(wire) is wire
        assert state.restore(f) is f
    f.fill_(2)
    if miss == 'version':
        version += 1
    elif miss == 'owner':
        owner = object()
    elif miss == 'stream':
        stream = object()
    elif miss == 'signed_zero':
        x[0, 1] = -0.
    elif miss == 'ids':
        ids[1] = 2
    elif miss == 'score':
        p[0] = .5
    elif miss == 'count':
        counts[3] = 2
    elif miss == 'shape':
        ids = ids.view(4, 1)
    for _ in range(2):
        with tape.scope(True):
            state = vote(1 | (4096 if miss == 'policy' else 0))
            batch = state.contribute(wire).repeat(4, 1)
            if miss == 'peer':
                batch[-1, -1] = 0
            assert torch.equal(state.resolve(batch), wire.expand(4, -1))
            backup = torch.zeros_like(x)
            value = state.restore(backup)
            assert torch.equal(value, expected if miss == 'none' else backup)
            assert state.agreed.item() == (miss == 'none')
            value.fill_(4)


def test_output_checkpoint_is_explicit_and_reentrant(monkeypatch):
    x = torch.ones(1)
    args = (x, x, x, x, None, 0, object())
    monkeypatch.delenv(ENV, raising=False)
    with ReplayCheckpoint(lambda: 1).scope(False):
        assert prepare_output_replay(*args) is None
    monkeypatch.setenv(ENV, '1')
    with ReplayCheckpoint(lambda: 1).scope(False, non_reentrant=True):
        assert prepare_output_replay(*args) is None
    with ReplayCheckpoint(lambda: None).scope(False):
        assert prepare_output_replay(*args) is None


def test_up_replay_preserves_epoch_table_and_handles_remote_miss(monkeypatch):
    @dataclass(frozen=True)
    class Table:
        copies: torch.Tensor

    monkeypatch.setenv(ENV, 'up')
    x, ids, p = torch.ones(4), torch.arange(4), torch.full((4,), .25)
    y, up = x * 2, torch.arange(16).view(4, 4)
    expected = up.clone()
    ctx = ReplayCheckpoint(lambda: 7)
    owner, stream = object(), object()
    original = torch.tensor([[-1], [2], [-1], [6]], dtype=torch.int32)
    placement = Table(original.clone())

    def run(mask):
        return prepare_output_replay(owner, x, ids, p, None, mask, stream)

    with ctx.scope(False):
        state = run(256)
        assert state.restore(y, up) is y
    for peer in [2, 0, 1, 2]:
        with ctx.scope(True):
            state = run(1)
            header = torch.arange(5, dtype=torch.int32)
            wire = state.contribute(header).repeat(4, 1)
            wire[1, -1] = peer
            assert torch.equal(state.resolve(wire), header.expand(4, -1))
            activation, projection = state.projection(placement)
            assert torch.equal(activation, expected)
            activation.zero_()
            assert state.agreed.item() == (peer == 2)
            table = torch.full_like(original, -1) if peer == 2 else original
            assert torch.equal(projection.copies, table)
            assert torch.equal(original, placement.copies)
            assert torch.equal(state.restore(x), y if peer == 2 else x)


@pytest.mark.parametrize('policy,active', [('fill', True), ('window', True), ('phase', False), ('forward', False)])
def test_checkpoint_needs_the_same_layout(monkeypatch, policy, active):
    monkeypatch.setenv('HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE', '1')
    monkeypatch.setenv('HYPER_MULTICORE_A5_MX_REPLICA_SHARE', f'multi_owner_{policy}')
    assert phase_invariant_source(replica_share_mask()) == active


def test_private_checkpoint_columns(monkeypatch):
    monkeypatch.setenv(ENV, 'state')
    owner, stream = object(), object()
    x = torch.arange(4).bfloat16()
    ids = torch.arange(4)
    tape = ReplayCheckpoint(lambda: 42)
    columns = (torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn), ids.to(torch.uint8), x)
    with tape.scope(False):
        original = prepare_output_replay(owner, x, ids, x, None, 256, stream)
        original.restore(x, x, columns)
    for emitter in [0, 1, 2, 3, 3]:
        with tape.scope(True):
            replay = prepare_output_replay(owner, x, ids, x, None, 1, stream)
            payload = replay.contribute(ids.int()).repeat(2, 1)
            payload[0, -1] = emitter
            replay.resolve(payload)
            assert replay.agreed.item() == (emitter == 3)
            target = [torch.empty_like(t) for t in columns]
            replay.restore_columns(*target)
            for output, source in zip(target, columns, strict=True):
                assert torch.equal(output.view(torch.uint8), source.view(torch.uint8))
                assert output.data_ptr() != source.data_ptr()
                output.view(torch.uint8).zero_()


@pytest.mark.parametrize('mode', ['up_once', 'state_once', 'input_once'])
@pytest.mark.parametrize('remote_miss', [False, True])
def test_first_replay_takes_storage_even_when_a_peer_vetoes(monkeypatch, mode, remote_miss):
    @dataclass(frozen=True)
    class Placement:
        copies: torch.Tensor

    monkeypatch.setenv(ENV, mode)
    owner, stream = object(), object()
    x = torch.arange(4).bfloat16()
    ids = torch.arange(4)
    up = x.repeat(2)
    columns = (ids, x)
    tape = ReplayCheckpoint(lambda: 1)
    with tape.scope(False):
        original = prepare_output_replay(owner, x, ids, x, None, 256, stream)
        original.restore(x, up, columns)
    for attempt in range(3):
        with tape.scope(True):
            replay = prepare_output_replay(owner, x, ids, x, None, 1, stream)
            payload = replay.contribute(ids.int()).repeat(2, 1)
            if remote_miss:
                payload[0, -1] = 0
            replay.resolve(payload)
            assert replay.agreed.item() == (attempt == 0 and not remote_miss)
            if attempt == 0:
                live, _ = replay.projection(Placement(ids.int()))
                assert live.data_ptr() == up.data_ptr()
                if mode != 'up_once':
                    assert [a.data_ptr() for a in replay.take_columns()] == [a.data_ptr() for a in columns]
                else:
                    assert replay.take_columns() is None
                live.zero_()
            else:
                assert replay.record is None and replay.take_columns() is None
                backup = torch.randn_like(x)
                assert replay.restore(backup) is backup


@pytest.mark.parametrize('peer,changed', [(4, False), (3, False), (4, True)])
def test_input_replay_requires_the_same_local_and_remote_graph(monkeypatch, peer, changed):
    monkeypatch.setenv(ENV, 'input_once')
    owner, stream = object(), object()
    x = torch.arange(4).bfloat16()
    inputs = owner, x, torch.arange(4), x, None
    tape = ReplayCheckpoint(lambda: 1)
    with tape.scope(False):
        original = prepare_output_replay(*inputs, 0, stream)
        assert original.rebuild_activation and original.keep_up and original.keep_state
        original.restore(x, torch.ones(4), (x, x, x.float()))
    if changed:
        monkeypatch.setenv(ENV, 'state_once')
    with tape.scope(True):
        replay = prepare_output_replay(*inputs, 1, stream)
        payload = replay.contribute(torch.tensor([1], dtype=torch.int32)).repeat(2, 1)
        assert payload[0, -1].item() == (0 if changed else 4)
        payload[1, -1] = peer
        replay.resolve(payload)
        assert replay.agreed.item() == (peer == 4 and not changed)
