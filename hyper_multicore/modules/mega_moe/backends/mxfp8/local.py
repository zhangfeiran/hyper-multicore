# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""B0 compute for expert-major rows owned by an external token dispatcher."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hyper_multicore._core_spec import get_device_core_spec
from hyper_multicore.torch import ops as multicore_ops
from ...numerics import SwiGLUParameters
from ...spec import MegaMoeSpec
from .replica_backend import _device_runtime
from .replica_execution import _quantized_buffers
from .replica_graph import build_mxfp8_runtime
from .launch import launch_mxfp8_experts
from .replica_launch import prepare_mxfp8_launch, require_mxfp8_before_fc2
from .weights import MXFP8ExpertWeightBinding


@dataclass(frozen=True)
class LocalState:
    """Retain activations only. The caller owns group and probability lifetimes."""

    x_col: torch.Tensor
    x_scale: torch.Tensor
    a_col: torch.Tensor
    a_scale: torch.Tensor
    up: torch.Tensor
    origin: torch.Tensor


class MXFP8LocalExperts:
    """Run the standard MX expert tasks without SHMEM, routing or replica tasks.

    External dispatch must supply sorted BF16 rows, their FP32 probabilities,
    and contiguous INT64 cumulative endpoints ending at the actual row count.
    The latter is a device-side contract, never read back for scheduling. The
    caller orders weight availability, input lifetime and the final reduction.
    """

    def __init__(self, hidden: int, intermediate: int, experts: int, capacity: int,
                 device: torch.device, activation: SwiGLUParameters) -> None:
        if min(experts, hidden, intermediate, capacity) <= 0 or hidden % 64 or intermediate % 64:
            raise ValueError("Invalid local MX expert geometry")
        require_mxfp8_before_fc2()
        cores = get_device_core_spec(device.index)
        if cores.num_vector_cores < 2 * cores.num_cube_cores:
            raise ValueError("Local MX compute requires two vector workers per Cube")
        self.device = device
        self.spec = MegaMoeSpec(
            local_num_tokens=capacity, hidden_size=hidden, intermediate_size=intermediate,
            num_experts=experts, top_k=1, initial_capacity_factor=None, receive_capacity=capacity,
            ep_size=1, ep_group=None, rank_id=0, num_cube_cores=cores.num_cube_cores,
            apply_probs_before_fc2=True, activation_parameters=activation,
            precision="mxfp8", architecture=3510, partial_weight_grad_dtype="float32",
        )
        self.shapes = ((experts, hidden, 2 * intermediate), (experts, intermediate, hidden))
        self.runtimes = {}
        self.empty = torch.empty(0, device=device, dtype=torch.uint8)

    def _runtime(self, forward: bool, row_only: bool = False) -> Any:
        key = (forward, row_only)
        if key not in self.runtimes:
            host = build_mxfp8_runtime(self.spec, forward=forward, row_only_input=row_only, local_compute=True)
            self.runtimes[key] = _device_runtime(host, self.device, self.spec)
        return self.runtimes[key]

    def _launch(self, buffers, runtime, direction):
        if len(buffers) != runtime.host.buffer_count:
            raise ValueError("Local MX launch does not match the graph")
        events = torch.zeros(runtime.event_capacity * 4, dtype=torch.uint8, device=self.device)
        launch = prepare_mxfp8_launch(buffers, runtime.runtime, events, self.spec)
        launch_mxfp8_experts(buffers, runtime.runtime, events, events, launch, direction=direction)

    def _validate(self, x, probs, groups, weights, phase):
        if (x.ndim != 2 or x.shape[1] != self.spec.hidden_size or x.dtype != torch.bfloat16
                or x.shape[0] > self.spec.receive_capacity or probs.numel() != x.shape[0]
                or probs.dtype != torch.float32 or groups.shape != (self.spec.local_experts,)
                or groups.dtype != torch.int64 or len(weights) != 2
                or any(t.device != self.device or not t.is_contiguous() for t in (x, probs, groups))
                or any(w.device != self.device for w in weights)):
            raise ValueError("Invalid local MX rows, probabilities, group list or weights")
        return tuple(MXFP8ExpertWeightBinding(w, s).resolve(phase) for w, s in zip(weights, self.shapes))

    def forward(self, x, probs, groups, weights, *, retain_backward: bool):
        """Return routed FC2 output and, for recompute/training, owned saved activations."""
        w1, w2 = self._validate(x, probs, groups, weights, "forward")
        rows, h = x.shape
        width, experts = self.spec.intermediate_size, self.spec.local_experts
        runtime = self._runtime(True, not retain_backward)
        xr, xs, xc, xcs = _quantized_buffers(rows, h, experts, x.device, row_only=not retain_backward)
        ar, asc, ac, acs = _quantized_buffers(rows, width, experts, x.device)
        up = x.new_empty((rows, 2 * width))
        origin = x.new_empty((rows, width)) if retain_backward else self.empty
        output = torch.empty_like(x)
        # Keep the B0 port order. Transport operands are empty and unreferenced.
        empty = self.empty
        if rows:
            self._launch([
                x, empty, empty, empty, empty, w1.col_data, groups, up, ar, w2.col_data, groups, output,
                empty, empty, empty, empty, xr, xs, xc, xcs, asc, ac, acs, w1.col_scale, w2.col_scale,
                runtime.gmm, runtime.quant, probs, origin,
            ], runtime, "forward")
        return output, LocalState(xc, xcs, ac, acs, up, origin) if retain_backward else None

    def backward(self, dy, probs, groups, weights, state: LocalState):
        """Produce routed BF16 dX, FP32 dP and both local FP32 TN results."""
        w1, w2 = self._validate(dy, probs, groups, weights, "backward")
        rows, h = dy.shape
        width, experts = self.spec.intermediate_size, self.spec.local_experts
        if state.origin.shape != (rows, width):
            raise ValueError("Local MX backward must match its saved forward rows")
        dx, dp = torch.empty_like(dy), torch.empty_like(probs)
        dw1, dw2 = (torch.empty(s, dtype=torch.float32, device=dy.device) for s in self.shapes)
        if not rows:
            return dx, dp, dw1.zero_(), dw2.zero_()
        runtime = self._runtime(False)
        multicore_ops.zero_empty_expert_gradients(dw1, dw2, groups)
        yr, ys, yc, ycs = _quantized_buffers(rows, h, experts, dy.device)
        ur, us, uc, ucs = _quantized_buffers(rows, 2 * width, experts, dy.device)
        da = dy.new_empty((rows, width))
        empty = self.empty
        self._launch([
            dy, empty, empty, empty, empty, state.a_col, dw2, w2.row_data, da, state.up, ur, w1.row_data,
            dx, empty, empty, empty, empty, state.x_col, dw1, groups, yr, ys, yc, ycs, state.a_scale,
            w2.row_scale, us, uc, ucs, w1.row_scale, state.x_scale, runtime.gmm, runtime.quant,
            probs, state.origin, dp,
        ], runtime, "backward")
        return dx, dp, dw1, dw2
