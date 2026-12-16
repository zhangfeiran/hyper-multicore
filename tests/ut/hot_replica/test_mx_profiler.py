# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise replica runtime bindings through the common MXFP8 profiler."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from hyper_multicore.modules.mega_moe.backends.mxfp8 import backend, execution
from hyper_multicore.modules.mega_moe.backends.mxfp8.backend import _DeviceRuntime
from hyper_multicore.modules.mega_moe.backends.mxfp8.execution import _submit_mx_launch
from hyper_multicore.modules.mega_moe.backends.mxfp8.diagnostics import profile_mx_launch


def test_replica_launch_uses_profiler_buffers_without_token_waves(monkeypatch):
    @contextmanager
    def launch(parameters, **options):
        assert parameters[0] == 'x' and parameters[-4:-2] == [raw, 'events']
        assert options['capture_trace_annotation'] is None
        yield SimpleNamespace(runtime_config_tensor='profiled', event_counters='active', diagnostic_buffer='trace')

    monkeypatch.setattr(backend, 'prepare_mx_diagnostics', lambda *_: SimpleNamespace(launch=launch))
    raw = SimpleNamespace(device='cpu')
    runtime = _DeviceRuntime(raw, None, None, None, 1, None, None, None)
    calls = []
    profile_mx_launch(['x'], runtime, 'events', 'forward', lambda *_: 'descriptor', lambda *args: calls.append(args))
    assert calls == [(['x'], 'profiled', 'active', 'trace', 'descriptor')]


def test_submit_scopes_and_event_bounds(monkeypatch):
    """Substitute all three profiler bindings and preserve the first forward scope."""

    raw = SimpleNamespace(device='cpu')
    runtime = _DeviceRuntime(raw, None, None, None, 2, None, 'plan', None)
    owner = SimpleNamespace(profile_scope=None)
    launches, scopes = [], []

    @contextmanager
    def _capture(parameters, **options):
        assert parameters[0] == "x"
        scopes.append(options['tags'])
        yield SimpleNamespace(runtime_config_tensor='profiled', event_counters='active', diagnostic_buffer='trace')

    monkeypatch.setattr(backend, 'prepare_mx_diagnostics', lambda *_: SimpleNamespace(launch=_capture))
    monkeypatch.setattr(execution, 'launch_mxfp8_experts', lambda *args, **kw: launches.append((args, kw)))
    events = SimpleNamespace(numel=lambda: 8)
    enabled, scope = False, None
    monkeypatch.setattr(execution, 'mx_profile_capture_enabled', lambda: enabled)
    monkeypatch.setattr(execution, 'current_mx_profile_scope', lambda: scope)

    def _submit(direction, **options):
        _submit_mx_launch(owner, ['x'], runtime, events, direction,
                                    lambda _b, r, e, s: (r, e, s), **options)

    with pytest.raises(ValueError, match="event storage"):
        _submit_mx_launch(owner, [], runtime, SimpleNamespace(numel=lambda: 7), 'forward', None)
    _submit('forward')
    assert 'diagnostics' not in vars(runtime)
    assert launches[0][0][1:] == (raw, events, events, (raw, events, 'plan'))
    enabled, scope = True, {'layer': 5}
    _submit('forward')
    scope = None
    _submit('forward', capture_phase='backward')
    _submit('backward')
    assert scopes == [{'layer': 5}, {'layer': 5, 'phase': 'backward'}, {'layer': 5, 'phase': 'backward'}]
    for args, _ in launches[1:]:
        assert args[1:] == ('profiled', 'active', 'trace', ('profiled', 'active', 'plan'))
    enabled = False
    _submit('backward')
    assert launches[-1][0][1:] == launches[0][0][1:]
