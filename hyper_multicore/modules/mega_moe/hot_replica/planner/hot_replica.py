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
"""Configure device placement without allocating execution workspaces."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, kw_only=True)
class HotReplicaPlanner:
    """Set per-rank guest and receive budgets. Either budget implies the other.

    The percentage is relative to the live mean number of routed rows. The
    token ceiling sizes the allocation. Explicit limits can make a route
    infeasible, in which case device validation rejects the invocation.
    """

    replica_slots_per_rank: int | None = None
    receive_capacity_percent: int | Literal["auto"] | None = "auto"

    def __post_init__(self) -> None:
        slots, percent = self.replica_slots_per_rank, self.receive_capacity_percent
        # Only plain integers are valid collective configuration values.
        # pylint: disable=unidiomatic-typecheck
        if slots is not None and (type(slots) is not int or slots <= 0):
            raise ValueError("replica_slots_per_rank must be a positive integer")
        if percent is None or percent == "auto":
            if slots is None:
                raise ValueError("HotReplica requires receive_capacity_percent or replica_slots_per_rank")
            object.__setattr__(self, "receive_capacity_percent", "auto")
        elif type(percent) is not int or not 100 <= percent < 2**31:
            raise ValueError('receive_capacity_percent must be an INT32 at least 100 or "auto"')
        # pylint: enable=unidiomatic-typecheck


def replica_slot_budget(home: int, requested: int | None) -> int:
    """Return the effective slot cap and reject out-of-range explicit requests."""
    if requested is not None and requested > home:
        raise ValueError(f"Requested {requested} guest slots, but at most {home} are supported per rank")
    return home if requested is None else requested
