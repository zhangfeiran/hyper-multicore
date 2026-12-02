# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Pointwise legacy Muon momentum and Nesterov update."""
from functools import lru_cache

import torch

from hyper_multicore._core_spec import get_device_core_spec
from hyper_multicore.torch import ops


@lru_cache(maxsize=16)
def _is_ascend910_9382(device):
    return torch.npu.get_device_name(device).lower() == "ascend910_9382"


def _vector_cores(first, second):
    if (first.device.type == "npu" and _is_ascend910_9382(first.device)
            and 0 < first.numel() < 2**31 and first.numel() % 16 == 0
            and all(x.is_contiguous() and x.data_ptr() % 32 == 0 for x in (first, second))):
        import torch_npu

        if all(torch_npu.get_npu_format(x) in (0, 2) for x in (first, second)):
            return min(48, get_device_core_spec(first.device.index).num_vector_cores)
    return 0


@torch.no_grad()
def muon_nesterov_step(grad: torch.Tensor, state: torch.Tensor, first: float, second: float) -> torch.Tensor:
    """Update an independent FP32 momentum buffer in place and return the BF16 NS input.

    For old momentum m and gradient g, store second*m + g and return
    BF16(first*(g + first*m) + g). Each FP32 multiply and addition in the
    buffer update rounds separately. Input gradient and state must be disjoint.
    """
    if grad.shape != state.shape or grad.device != state.device or grad.dtype != torch.float32 or state.dtype != grad.dtype:
        raise ValueError("expected FP32 gradient and momentum with matching shape and device")
    if grad.numel() and grad.untyped_storage().data_ptr() == state.untyped_storage().data_ptr():
        raise ValueError("gradient and momentum must have independent storage")
    cores = _vector_cores(grad, state)
    if cores:
        ops._load_native()
        return torch.ops.hyper_multicore._muon_nesterov(grad, state, first, second, cores)

    (update,) = torch._foreach_add([grad], [state], alpha=first)
    state.mul_(second).add_(grad)
    return update.mul_(first).add_(grad).bfloat16()


@torch.no_grad()
def apply_muon_update_(param: torch.Tensor, update: torch.Tensor, scale: float, decay: float, alpha: float,
                       *, update_on_current_stream: bool = False) -> None:
    """Scale the BF16 update and add it to the decayed FP32 parameter.

    Set update_on_current_stream only for a temporary allocated and consumed
    exclusively on the current NPU stream. The default retains external inputs.
    """
    if (param.shape != update.shape or param.device != update.device
            or param.dtype != torch.float32 or update.dtype != torch.bfloat16):
        raise ValueError("expected matching FP32 parameter and BF16 update")
    if param.numel() and param.untyped_storage().data_ptr() == update.untyped_storage().data_ptr():
        raise ValueError("parameter and update must have independent storage")
    if not update.is_contiguous():
        if update.device.type == "npu" and not update_on_current_stream:
            update.record_stream(torch.npu.current_stream(update.device))
        update = update.contiguous()
        update_on_current_stream = True
    cores = _vector_cores(param, update)
    if cores:
        ops._load_native()
        torch.ops.hyper_multicore._apply_muon_update_(param, update, scale, decay, alpha, cores, update_on_current_stream)
    else:
        torch._foreach_mul_([param], decay)
        torch._foreach_add_([param], [update * scale], alpha=alpha)
