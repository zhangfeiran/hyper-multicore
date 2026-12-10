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
"""Ownership contract for MegaMoE allocations rebuilt by the SHMEM heap."""

from typing import Any, Protocol

import torch

from hyper_multicore import _collective
from hyper_multicore.shmem._lifecycle import _AllocationReplacement

from .spec import MegaMoeSpec


class RestartableSymmetricOwner(Protocol):
    """Describe, validate and bind one owner's ordered symmetric allocations."""

    capacity_floor: int

    def describe_restart_allocations(
        self, spec: MegaMoeSpec, dtype: torch.dtype, receive_capacity: int,
    ) -> tuple[_AllocationReplacement, ...]:
        """Describe replacements without changing the owner."""
        raise NotImplementedError

    def validate_restart_allocations(
        self, spec: MegaMoeSpec, dtype: torch.dtype, current_capacity: int,
        replacements: tuple[_AllocationReplacement, ...],
    ) -> bool:
        """Check the frozen preflight mapping and report materialization."""
        raise NotImplementedError

    def validate_restarted_allocations(
        self, spec: MegaMoeSpec, dtype: torch.dtype, receive_capacity: int, tensors: tuple[torch.Tensor, ...],
    ) -> None:
        """Check this owner's result slice before any owner binds it."""
        raise NotImplementedError

    def bind_restarted_allocations(
        self, spec: MegaMoeSpec, dtype: torch.dtype, device: Any, receive_capacity: int,
        tensors: tuple[torch.Tensor, ...],
    ) -> None:
        """Publish a validated result slice."""
        raise NotImplementedError

    def close(self) -> None:
        """Drain and release the owner's symmetric storage."""
        raise NotImplementedError


def agree_symmetric_teardown(group: Any, remaining: tuple[bool, ...], *, owner: str) -> None:
    """Ensure peers will free the same ordered allocations, including on retry."""
    peers = _collective.exchange(remaining, group=group, failure_prefix=f"{owner} symmetric teardown")
    if any(peer != remaining for peer in peers):
        raise RuntimeError(f"{owner} partial symmetric teardown differs across ranks; restart the process")
