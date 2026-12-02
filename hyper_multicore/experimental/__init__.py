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
"""Public experimental APIs whose signatures may change between releases.

These APIs support the documented behavior in the current release, but do not
carry the compatibility guarantees of the stable model-facing interfaces.
Importing tuning options does not load the MegaMoe executor or initialize an
NPU runtime.
"""

from hyper_multicore.modules.base_planner import BasePlanner, ExpertPlacement, PlacementRequest
from hyper_multicore.modules.hot_replica.planner import HotReplicaPlanner

from ._mega_moe import MegaMoeTuningOptions, MegaMoeSchedulerOptions

__all__ = [
    "DistributedMegaMuon", "MuonShardPlan",
    "MegaMoeTuningOptions", "MegaMoeSchedulerOptions",
    "BasePlanner", "ExpertPlacement", "PlacementRequest", "HotReplicaPlanner", "mega_muon_ns", "muon_nesterov_step", "apply_muon_update_",
]


def __getattr__(name):
    if name in ("DistributedMegaMuon", "MuonShardPlan"):
        from hyper_multicore.modules.mega_muon import distributed

        return getattr(distributed, name)
    if name == "mega_muon_ns":
        from hyper_multicore.modules.mega_muon.function import mega_muon_ns

        return mega_muon_ns
    if name == "apply_muon_update_":
        from hyper_multicore.modules.mega_muon.momentum import apply_muon_update_

        return apply_muon_update_
    if name == "muon_nesterov_step":
        from hyper_multicore.modules.mega_muon.momentum import muon_nesterov_step

        return muon_nesterov_step
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

