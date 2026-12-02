# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Single-device multi-matrix standard Newton–Schulz."""
from collections.abc import Sequence
from functools import lru_cache

import torch

from hyper_multicore._core_spec import get_device_core_spec
from hyper_multicore.modules.newton_schulz.function import _supports_fused_ns, _validate_iteration, newton_schulz
from hyper_multicore.torch.ops import _load_native
from .plan import build_schedule, tile_group_size

_DEFAULT_WINDOW_BYTES = 256 << 20


@lru_cache(maxsize=16)
def _device_plan(device, stream_id, shapes, coefficients, cubes, soc_name):
    # Stream-local immutable uploads can be reused immediately by subsequent calls.
    del stream_id
    group_size = tile_group_size(shapes, cubes, soc_name)
    config, event_count = build_schedule(shapes, len(coefficients), cubes, not soc_name.startswith("ascend950"),
                                         group_size=group_size)
    anchor = torch.empty(0, dtype=torch.uint8, device=device)
    rows, cols = zip(*shapes)
    metadata = torch.ops.hyper_multicore._mega_muon_metadata(
        anchor, rows, cols, [v for row in coefficients for v in row], len(config), event_count * 4,
    )
    runtime = torch.frombuffer(bytearray(config), dtype=torch.uint8).to(device)
    return runtime, metadata.to(device), event_count


def _execute(matrices, coefficients, epsilon):
    _load_native()
    device = matrices[0].device
    shapes = tuple(tuple(sorted(x.shape)) for x in matrices)
    limits = get_device_core_spec(device.index)
    cubes = min(limits.num_cube_cores, limits.num_vector_cores // 2)
    if cubes < 1:
        raise RuntimeError("MegaMuon needs one Cube and two Vector workers")
    soc_name = torch.npu.get_device_name(device).lower()
    stream = torch.npu.current_stream(device)
    config, metadata, event_count = _device_plan(device, stream.stream_id, shapes, coefficients, cubes, soc_name)
    elements = [m * n for m, n in shapes]
    even = matrices[0].new_empty(sum(elements))
    odd = torch.empty_like(even)
    gram = even.new_empty(sum(m * m for m, _ in shapes))
    poly = torch.empty_like(gram)
    for original, bank, shape in zip(matrices, even.split(elements), shapes):
        source = original.mT if original.shape[0] > original.shape[1] else original
        torch.div(source, source.norm(dim=(-2, -1), keepdim=True) + epsilon, out=bank.view(shape))
    counters = torch.zeros(event_count, dtype=torch.int32, device=device)
    torch.ops.hyper_multicore._mega_muon_run(even, odd, gram, poly, config, metadata, counters, cubes)
    result = odd if len(coefficients) % 2 else even
    return [bank.view(shape).mT if x.shape[0] > x.shape[1] else bank.view(shape)
            for bank, shape, x in zip(result.split(elements), shapes, matrices)]


@torch.no_grad()
def mega_muon_ns(matrices: Sequence[torch.Tensor], *, coefficients: Sequence[tuple[float, float, float]],
                 epsilon: float, max_matrix_buffer_bytes: int | None = None) -> list[torch.Tensor]:
    """Return one orthogonalized update per two-dimensional floating-point input.

    Eligible BF16 matrices share a multi-round kernel. The optional byte limit
    bounds the two square and two rectangular matrix banks in one window.
    Caller inputs, retained earlier results, plans and event counters are extra.
    By default use 256 MiB windows and admit larger individual matrices alone.
    """
    _validate_iteration(coefficients, epsilon)
    coefficients = tuple(tuple(float(v) for v in row) for row in coefficients)
    if max_matrix_buffer_bytes is not None and (type(max_matrix_buffer_bytes) is not int
                                                 or max_matrix_buffer_bytes <= 0):
        raise ValueError("max_matrix_buffer_bytes must be a positive integer")
    if isinstance(matrices, torch.Tensor):
        raise TypeError("expected a sequence of 2D matrices")
    matrices = tuple(matrices)
    sizes = []
    for x in matrices:
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or not x.is_floating_point():
            raise ValueError("MegaMuon requires 2D floating-point matrices")
        if x.device != matrices[0].device:
            raise ValueError("MegaMuon matrices must share one device")
        m, n = sorted(x.shape)
        size = 2 * x.element_size() * m * (m + n)
        if max_matrix_buffer_bytes is not None and size > max_matrix_buffer_bytes:
            raise ValueError(f"matrix {tuple(x.shape)} needs {size} matrix-buffer bytes")
        sizes.append(size)

    results, pending = [], []
    limit = max_matrix_buffer_bytes or _DEFAULT_WINDOW_BYTES
    used = 0
    for x, size in zip(matrices, sizes):
        supported = _supports_fused_ns(x)
        if pending and (used + size > limit or not supported):
            results.extend(_execute(pending, coefficients, epsilon))
            pending, used = [], 0
        if supported:
            pending.append(x)
            used += size
        else:
            results.append(newton_schulz(x, coefficients=coefficients, epsilon=epsilon))
    if pending:
        results.extend(_execute(pending, coefficients, epsilon))
    return results
