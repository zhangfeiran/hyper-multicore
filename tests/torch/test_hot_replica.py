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
"""Launch the HotReplica device regressions."""
from pathlib import Path

import pytest

from tests.common.mark_utils import arg_mark

from tests.common.multicore._case_launcher import run_multicore_case
from tests.common.multicore._test_env import prepare_multicore_test_environment, without_inherited_rank_environment
from tests.common.port_utils import allocate_port


def _run(monkeypatch, tmp_path, case, *, ranks=2, timeout=420, edge=False):
    prepare_multicore_test_environment()
    monkeypatch.setenv("EDGE_OUT" if edge else "HOT_REPLICA_TEST_RESULTS", str(tmp_path))
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT", f"tcp://127.0.0.1:{allocate_port()}")
    worker = "_test_hot_replica_edge_cases.py" if edge else "_test_hot_replica.py"
    with without_inherited_rank_environment():
        run_multicore_case(str(Path(__file__).with_name(worker)), case, num_proc=ranks, timeout=timeout)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_device_replica_training(monkeypatch, tmp_path):
    """Exercise the on-device BF16 route and both return protocols on four ranks."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    _run(monkeypatch, tmp_path, "test_device_replica_training", ranks=4)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_compact_replica_backward(monkeypatch, tmp_path):
    """Run the compact HotReplica backward regression on eight A3 devices."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    _run(monkeypatch, tmp_path, "test_compact_replica_backward", ranks=8, timeout=120)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_placement_checkpoint_and_close(monkeypatch, tmp_path):
    """Check both weight layouts and bank teardown under recomputation."""
    _run(monkeypatch, tmp_path, "test_placement_checkpoint_and_close")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("ranks", [2, 4])
def test_placement_edge_cases(monkeypatch, tmp_path, ranks):
    """Exercise both layouts, probability positions, splits and graph lifetimes."""
    _run(monkeypatch, tmp_path / "edge-results", "test_placement_edge_cases", ranks=ranks, timeout=600, edge=True)
