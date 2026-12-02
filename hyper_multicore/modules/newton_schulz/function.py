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
"""Fused BF16 Newton–Schulz iteration for Ascend NPUs."""

import math
from collections.abc import Sequence
from functools import lru_cache

import torch

from hyper_multicore.torch.ops import _newton_schulz_step_same_stream_out


@lru_cache(maxsize=None)
def _is_fused_ns_device(device: torch.device) -> bool:
    return torch.npu.get_device_name(device).lower().startswith(("ascend910b", "ascend910_93", "ascend950"))


def _supports_fused_ns(inputs: torch.Tensor) -> bool:
    if inputs.device.type != "npu" or inputs.dtype != torch.bfloat16 or inputs.ndim not in (2, 3):
        return False
    rows, cols = inputs.shape[-2:]
    # The device copies 64-element rows using a 16-bit stride in 32-byte blocks.
    return (
        0 < inputs.numel() <= 2**31 - 1
        and max(rows, cols) <= (2**16 - 1) * 16 + 64
        and rows % 64 == 0
        and cols % 64 == 0
        and _is_fused_ns_device(inputs.device)
    )


def _validate_iteration(coefficients, epsilon):
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    if not coefficients or any(len(row) != 3 or not all(map(math.isfinite, row)) for row in coefficients):
        raise ValueError("coefficients must be a nonempty sequence of finite triples")


@torch.no_grad()
def newton_schulz(
    x: torch.Tensor, *, coefficients: Sequence[tuple[float, float, float]], epsilon: float,
) -> torch.Tensor:
    """Orthogonalize a floating-point matrix or matrix batch, without tracking gradients.

    Normalize each matrix by its Frobenius norm plus epsilon and apply one
    quintic iteration per coefficient triple. Eligible BF16 Ascend matrices
    use the fused kernel. Other floating-point matrices use Torch matmul.
    The result preserves the input shape, dtype and device.
    """
    if x.ndim not in (2, 3) or not x.is_floating_point():
        raise ValueError("newton_schulz requires a floating-point matrix or matrix batch")
    _validate_iteration(coefficients, epsilon)
    fused = _supports_fused_ns(x)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + epsilon)
    if fused:
        x = x.contiguous()
    gram = x.new_empty((*x.shape[:-1], x.size(-2)))
    poly = torch.empty_like(gram)
    out = x.new_empty(x.shape)
    for a, b, c in coefficients:
        if fused:
            _newton_schulz_step_same_stream_out(x, a, b, c, gram=gram, poly=poly, out=out)
            x, out = out, x
        else:
            torch.matmul(x, x.mT, out=gram)
            torch.matmul(gram, gram, out=poly)
            gram.mul_(b).add_(poly.mul_(c))
            torch.matmul(gram, x, out=out)
            x.mul_(a).add_(out)
    return x.mT if transposed else x
