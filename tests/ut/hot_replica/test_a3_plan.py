# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compare the A3 device algorithm against the unrestricted Host planner."""

import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hyper_multicore.modules.mega_moe.hot_replica.bf16 import native
from hyper_multicore.modules.mega_moe.hot_replica.planner import receive
from hyper_multicore.modules.mega_moe.hot_replica.planner.plan import ExpertReplicaConfig

_SOURCE = """
#include "a3_plan.h"
using namespace A3Plan;
extern "C" void quotas(const int *wire, int *rows, int experts, int cores, int setup,
                       bool training, int budget, int limit) {
  int plans[kCandidates * kCandidateWords], scratch[kLowerScratchWords];
  for (int i = 0; i < kCandidates; ++i) {
    Search(wire, plans + i * kCandidateWords, scratch, experts, i, budget, cores, setup, training, limit);
  }
  for (int i = 0; i < kRanks; ++i) {
    Lower(wire, plans, rows + i * kRowWords, scratch, experts, i);
  }
}
"""


class TestA3Plan(unittest.TestCase):
    """Exercise the shared integer search and row ABI on a CPU-only checkout."""

    @classmethod
    def setUpClass(cls):
        source = Path(native.__file__).parents[1] / "csrc"
        compiler = shutil.which("g++")
        if not compiler or not (source / "a3_plan.h").is_file():
            raise unittest.SkipTest("The A3 C++ algorithm test needs the source tree and g++")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quotas.so"
            subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC",
                            "-I", str(source), "-x", "c++", "-", "-shared", "-o", str(path)],
                           input=_SOURCE, check=True, text=True)
            cls.quotas = ctypes.CDLL(str(path)).quotas
            cls.quotas.restype = None
            matrix = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS")
            cls.quotas.argtypes = [matrix, matrix, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_bool, ctypes.c_int, ctypes.c_int]

    def plan_quotas(self, wire, cores, setup, training, budget, limit, serial):
        rows = np.empty((16, 280), np.int32)
        self.quotas(wire, rows, wire.shape[1] - 3, cores, setup, training, budget, limit)
        return rows

    def _plan(self, wire, *, cores=24, training=True, budget=6, limit=None):
        with patch.object(native, "load_bridge", return_value=self):
            return native.shadow_push_quotas(wire, hidden=5120, intermediate=1792, cores=cores,
                                             training=training, budget=budget, limit=limit)

    def test_quota_and_guest_order(self):
        """Include uneven sources, complete ties, odd slot caps and both phase prices."""
        rng = np.random.default_rng(64)
        for experts in (96, 128):
            home = experts // 16
            for i in range(28):
                budget = (0, 1, 3, home)[i % 4]
                cfg = ExpertReplicaConfig(experts, 16, budget)
                training, cores = bool(i % 3), (24 if i % 5 else 20)
                wire = np.zeros((16, experts + 3), np.int32)
                wire[:, 1] = rng.integers(0, 16385, 16) if i % 3 else 4096
                wire[::2, 2] = 1 << 12
                for group in rng.permutation(experts).reshape(8, -1):
                    probs = rng.dirichlet(np.full(len(group), .1))
                    for r, size in enumerate(wire[:, 1]):
                        wire[r, group + 3] = rng.multinomial(size, probs)
                if i % 7 == 1:
                    wire[:, 3:] = 0
                    wire[:, 3:11] = wire[:, 1:2]
                with self.subTest(experts=experts, case=i), patch.object(receive, "_backend", None):
                    prices = receive.bf16_cost(5120, 1792, cores, training, search_single_slot=True)
                    plan = receive.select_replica_plan(wire[:, 3:], cfg, prices=prices)
                    rows = self._plan(wire, cores=cores, training=training, budget=budget)
                    self._check_table(rows, wire, cfg, plan)

    def _check_table(self, rows, wire, cfg, plan):
        stride = cfg.slots_per_rank
        slots, quotas = rows[:, 8:24], rows[:, 24:].reshape(16, 16, 16).transpose(1, 0, 2)
        if plan is None:
            stride = cfg.home_experts
            np.testing.assert_array_equal(slots[:, :stride], np.arange(cfg.num_experts).reshape(16, -1))
            np.testing.assert_array_equal(quotas[:, :, :stride], wire[:, 3:].reshape(16, 16, -1))
        else:
            np.testing.assert_array_equal(slots[:, :stride], plan.slot_to_logical)
            np.testing.assert_array_equal(quotas[:, :, :stride].reshape(16, -1), plan.dispatch_counts)
        self.assertTrue((slots[:, stride:] == -1).all() and not quotas[:, :, stride:].any())
        width = plan.compact_borrowed_width if plan else 0
        used = int((slots[:, cfg.home_experts:] >= 0).sum())
        header = [1, width, used, int(quotas.sum((0, 2)).max()), 0, 0, 0, 0]
        np.testing.assert_array_equal(rows[:, :8], np.tile(header, (16, 1)))

    def test_full_guest_keeps_equal_peak_prefixes(self):
        """Several donors share a peak. Only the last move reduces it."""
        for home in (6, 8):
            experts = 16 * home
            wire = np.zeros((16, experts + 3), np.int32)
            wire[:, 1] = 16384
            wire[:, 3::home] = 8192
            wire[:, 3:3 + home * home:home] += 1024
            wire[:, 3 + 15 * home] -= home * 1024
            cfg = ExpertReplicaConfig(experts, 16, home)
            prices = receive.bf16_cost(5120, 1792, 24, True, search_single_slot=True)
            with self.subTest(home=home), patch.object(receive, "_backend", None):
                plan = receive.select_replica_plan(wire[:, 3:], cfg, prices=prices)
                rows = self._plan(wire, budget=home)
                self.assertEqual(rows[15, 2], home)
                np.testing.assert_array_equal(rows[15, 8 + home:8 + 2 * home], np.arange(home) * home)
                self._check_table(rows, wire, cfg, plan)

    def test_status_distinguishes_repair_from_proven_infeasibility(self):
        wire = np.zeros((16, 99), np.int32)
        self._check_table(self._plan(wire), wire, ExpertReplicaConfig(96, 16, 6), None)
        wire[:, 1] = wire[:, 3:11] = 4096
        self.assertTrue((self._plan(wire, limit=32767)[:, 0] == -2).all())
        self.assertTrue((self._plan(wire, limit=32768)[:, 0] == -3).all())
        with self.assertRaises(ValueError):
            self._plan(wire, limit=-1)
        for col, value in ((0, 1), (1, 16385), (2, 1), (2, 1 << 9), (3, -1), (3, 4097), (3, 0)):
            damaged = wire.copy()
            damaged[-1, col] = value
            rows = self._plan(damaged)
            self.assertTrue((rows[:, 0] == -1).all() and not rows[:, 24:].any())
