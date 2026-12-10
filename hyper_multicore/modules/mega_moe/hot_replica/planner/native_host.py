# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Native implementation of the host planner's prefix search."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from threading import Lock
from typing import Any


_backend = None
_BACKEND_LOCK = Lock()
_PLANNER_ABI = 4


def load_replica_planner(library: Path) -> None:
    """Bind the planner built for the selected SHMEM adapter's Python ABI."""
    global _backend  # pylint: disable=global-statement
    with _BACKEND_LOCK:
        if _backend is not None:
            if Path(_backend.__file__).resolve() != library.resolve():
                raise RuntimeError("Replica planner is already loaded from another adapter")
            return
        spec = importlib.util.spec_from_file_location(__package__ + "._replica_host", library)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load Replica planner from {library}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        abi = getattr(module, "PLANNER_ABI", None)
        if abi != _PLANNER_ABI:
            raise RuntimeError(f"Replica planner ABI mismatch: expected {_PLANNER_ABI}, got {abi!r}")
        _backend = module


def select_prefix(
    totals: Any, counts: Any, config: Any, levels: tuple[int, ...], nodes: tuple[int, ...],
    multiplier: float, prices: Any, capacity: int | None, *, search_waterfill: bool = False,
) -> tuple[list[tuple[int, int, int, int, int]], int] | None:
    """Parse the counts once and return the winning moves and best visited peak."""
    if getattr(_backend, "PLANNER_ABI", None) != _PLANNER_ABI:
        return None
    if len(prices.phases) > 2 or max(*levels, capacity or 0) > 2**30:
        return None
    ranks = config.ep_size
    # ABI 4 adds incremental water-filling alongside bounded-target prefix search.
    return _backend.select_prefix(
        tuple(totals), counts, ranks, config.replica_slots_per_rank, 1, levels,
        nodes or (0,) * ranks, prices.phases, multiplier, prices.compute, prices.setup,
        -1 if capacity is None else capacity, prices.search_single_slot, search_waterfill,
    )
