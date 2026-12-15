# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise replica runtime bindings through the common MXFP8 profiler."""

from contextlib import contextmanager
from types import SimpleNamespace

from hyper_multicore.modules.mega_moe.backends.mxfp8 import replica_backend as backend
from hyper_multicore.modules.mega_moe.backends.mxfp8.diagnostics import profile_mx_launch


def test_replica_launch_uses_profiler_buffers_without_token_waves(monkeypatch):
    @contextmanager
    def launch(parameters, **options):
        assert parameters[0] == 'x' and parameters[-4:-2] == [raw, 'events']
        assert options['capture_trace_annotation'] is None
        yield SimpleNamespace(runtime_config_tensor='profiled', event_counters='active', diagnostic_buffer='trace')

    monkeypatch.setattr(backend, 'prepare_mx_diagnostics', lambda *_: SimpleNamespace(launch=launch))
    raw = SimpleNamespace(device='cpu')
    runtime = backend._DeviceRuntime(raw, None, None, 1, None, None)
    calls = []
    profile_mx_launch(['x'], runtime, 'events', 'forward', lambda *_: 'descriptor', lambda *args: calls.append(args))
    assert calls == [(['x'], 'profiled', 'active', 'trace', 'descriptor')]
