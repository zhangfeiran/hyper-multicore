# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Byte-alias launch adapter for the native MXFP8 MegaMoE ABI."""

from functools import lru_cache
from collections.abc import Sequence

import torch

from .launch import require_mxfp8_backend
from ...route import _upload_route_tensor
from ...spec import MegaMoeSpec
from .launch_contract import serialize_mx_launch_metadata


@lru_cache(maxsize=1)
def require_mxfp8_before_fc2() -> None:
    """Require V3 weighted SwiGLU records before emitting them to a native provider."""
    require_mxfp8_backend()
    capability = getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_before_fc2", None)
    if capability is None or not capability():
        raise RuntimeError("The loaded MXFP8 provider lacks before-FC2 probability weighting")


@lru_cache(maxsize=1)
def require_mxfp8_row_quant_input() -> None:
    """Bind the two-output forward task to a native provider that accepts it."""
    require_mxfp8_backend()
    capability = getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_row_quant_input", None)
    if capability is None or not capability():
        raise RuntimeError("The loaded MXFP8 provider lacks row-only input quantization")


@lru_cache(maxsize=1)
def require_mxfp8_source_packet() -> None:
    """Bind the packed dispatch wire to the matching native provider."""
    require_mxfp8_backend()
    capability = getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_source_packet", None)
    if capability is None or not capability():
        raise RuntimeError("The loaded MXFP8 provider lacks packed source dispatch")


@lru_cache(maxsize=1)
def require_mxfp8_packet_row_offsets() -> None:
    """Verify that packed Dispatch applies its own packet stride."""
    require_mxfp8_backend()
    capability = getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_packet_row_offsets", None)
    if capability is None or not capability():
        raise RuntimeError("The loaded MXFP8 provider lacks packed Dispatch row offsets")


@lru_cache(maxsize=1)
def require_mxfp8_packet_empty_credits() -> None:
    """Verify that packed Dispatch can aggregate empty tail credits."""
    require_mxfp8_backend()
    capability = getattr(torch.ops.hyper_multicore, "mega_moe_mxfp8_packet_empty_credits", None)
    if capability is None or not capability():
        raise RuntimeError("The loaded MXFP8 provider lacks packed Dispatch credit folding")


def serialize_mxfp8_launch(buffers: Sequence[torch.Tensor], runtime: torch.Tensor,
                         events: torch.Tensor, spec: MegaMoeSpec) -> bytes:
    """Serialize exact current byte bounds without reading device tensor contents."""
    return serialize_mx_launch_metadata(
        [tensor.numel() * tensor.element_size() for tensor in buffers],
        rank=spec.rank_id, ep=spec.ep_size, experts=spec.num_experts, hidden=spec.hidden_size,
        local_tokens=spec.local_num_tokens, cube_count=spec.num_cube_cores,
        runtime_bytes=runtime.numel(), event_bytes=events.numel(), replica=True,
    )


def prepare_mxfp8_launch(buffers: Sequence[torch.Tensor], runtime: torch.Tensor,
                         events: torch.Tensor, spec: MegaMoeSpec) -> torch.Tensor:
    """Upload the bounds of the current native operands."""
    metadata = serialize_mxfp8_launch(buffers, runtime, events, spec)
    return _upload_route_tensor(torch.frombuffer(bytearray(metadata), dtype=torch.uint8), runtime.device)
