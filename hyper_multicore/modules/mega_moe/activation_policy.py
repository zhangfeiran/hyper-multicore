# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Per-invocation retention of expert activations across forward and backward."""
from dataclasses import dataclass
from typing import Literal

import torch

Action = Literal["keep", "recompute", "offload"]


@dataclass(frozen=True)
class MegaMoeActivationPolicy:
    """Select the fate of each routed activation. Offload uses pinned CPU memory.

    dispatch controls the received expert input, gmm1 the gate/up projection,
    activation the FC2 input, and gmm2 the unweighted routed result used for dProbs.
    The last value is absent for before-FC2 weighting.
    """

    dispatch: Action = "keep"
    gmm1: Action = "keep"
    activation: Action = "keep"
    gmm2: Action = "keep"

    def __post_init__(self):
        for name, action in vars(self).items():
            if action not in ("keep", "recompute", "offload"):
                raise ValueError(f"{name} must be keep, recompute or offload, got {action!r}")

    @property
    def enabled(self):
        """Whether any stage has a nondefault action."""
        return any(action != "keep" for action in vars(self).values())


DEFAULT_ACTIVATION_POLICY = MegaMoeActivationPolicy()


def store_activation(tensor, action):
    """Pack an owned activation without moving weights, routing or other saved tensors."""
    if action == "recompute":
        return None
    if action == "keep" or tensor is None:
        return tensor
    # The producer stream orders D2H after the native launch. The host tensor
    # remains an ordinary autograd saved tensor, including under checkpoint hooks.
    host = torch.empty_like(tensor, device="cpu", pin_memory=True)
    host.copy_(tensor.detach(), non_blocking=True)
    return host


def offload_completion(device):
    """Order later H2D on any backward stream after the forward D2H copies."""
    return torch.npu.current_stream(device).record_event()


def load_activation(tensor, action, device):
    """Restore on the consuming stream after it has waited on the pack event."""
    if action == "offload" and tensor is not None:
        return tensor.to(device=device, non_blocking=True)
    return tensor
