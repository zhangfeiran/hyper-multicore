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
#include "a3_roles.h"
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

extern "C" void publish(const int *rows, int *role, int rank, int home) {
  Roles(rows, role, rank, home, home, false);
  Publication(rows, role, rank);
}

extern "C" void render(const int *wire, const int *rows, int rank, int home, int slots,
                       bool bf16, int *role, int *order) {
  Roles(rows, role, rank, home, slots, bf16);
  auto source = wire + rank * (kRanks * home + 3);
  for (int i = 0; i < source[1] * 8; i += 2048) {
    SortedTile(rows, source + 3, order + i, rank, kRanks * home,
               home + slots, i, Min(i + 2048, source[1] * 8));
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
            library = ctypes.CDLL(str(path))
            cls.quotas = library.quotas
            cls.quotas.restype = None
            matrix = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS")
            cls.quotas.argtypes = [matrix, matrix, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_bool, ctypes.c_int, ctypes.c_int]

            cls.render = library.render
            cls.render.restype = None
            vector = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
            cls.publish = library.publish
            cls.publish.restype = None
            cls.publish.argtypes = [matrix, vector, ctypes.c_int, ctypes.c_int]
            cls.render.argtypes = [matrix, matrix, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_bool, vector, vector]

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

    def test_physical_occurrences_and_band_order(self):
        """Exercise padding, empty slots and fully remote owners in both band protocols."""
        for home in (6, 8):
            for slots in (1, home):
                wire = np.zeros((16, 16 * home + 3), np.int32)
                wire[:, 1] = wire[:, 3:11] = 4097
                wire[-1] = 0
                rows = self._plan(wire, budget=slots)
                self.assertGreater(rows[0, 2], 1)
                width = home + slots
                logical = rows[:, 8:8 + width].ravel()
                physical = np.argsort(logical, kind="stable")
                for rank in range(16):
                    with self.subTest(home=home, slots=slots, rank=rank):
                        count = rows[:, 24 + 16 * rank:24 + 16 * rank + width].ravel()
                        ordered = np.repeat(physical, count[physical])
                        ids = np.full(8 * wire[rank, 1], -1, np.int32)
                        guests = rows[:, 8 + home:8 + width]
                        owned = [(r, s, e % home) for r, row in enumerate(guests)
                                 for s, e in enumerate(row) if e >= 0 and e // home == rank]
                        recv = [e // home for e in guests[rank]]
                        touched = sorted({e for _, _, e in owned})
                        mapping = [touched.index(e) + 1 if e in touched else 0 for e in range(home)]
                        empty = sum(1 << j for j, e in enumerate(touched) if not rows[rank, 24 + e::16].any())
                        active = sum(x >= 0 for x in recv)
                        self.assertFalse(owned and active)
                        for bf16 in (False, True):
                            role = np.empty(536, np.int32)
                            self.render(wire, rows, rank, home, slots, bf16, role, ids)
                            np.testing.assert_array_equal(ids, ordered)
                            edges = sorted(owned, key=lambda t: t[2]) if bf16 else owned
                            last = {t[2]: j for j, t in enumerate(edges)}
                            words = [v for j, t in enumerate(edges) for v in (*t, int(last[t[2]] == j))]
                            expected = [len(owned), active, home, slots, empty, 0, 0, 0, *words, *mapping, *recv]
                            np.testing.assert_array_equal(role[:len(expected)], expected)

    def test_publication_exchanges_only_repeated_experts_on_busy_senders(self):
        """The band map stays intact, every slice goes to every other receiver exactly once."""
        for home in (6, 8):
            for copies in (1, 4, 5, 10, 14):
                rows = np.zeros((16, 280), np.int32)
                guests = rows[:, 8 + home:8 + 2 * home]
                guests.fill(-1)
                for peer in range(2, 2 + copies):
                    guests[peer, :home] = np.arange(home)
                    if peer % 2:
                        guests[peer, -1] = home
                rows[:, 2] = (guests >= 0).sum()
                owners = np.bincount(guests[guests >= 0] // home, minlength=16)
                for rank in range(16):
                    with self.subTest(home=home, copies=copies, rank=rank):
                        role = np.empty(536, np.int32)
                        self.publish(rows, role, rank, home)
                        self.assertEqual(role[0], owners[rank])
                        expected = []
                        mask = split = 0
                        if owners[rank] >= 5:
                            for i in range(home):
                                if (guests == rank * home + i).sum() > 1:
                                    split |= 1 << i
                        for slot, e in enumerate(guests[rank]):
                            if e < 0 or owners[e // home] < 5:
                                continue
                            matches = list(zip(*np.where(guests == e)))
                            index = matches.index((rank, slot))
                            for peer, other in matches:
                                if peer != rank:
                                    expected.append([peer, other, slot, 16 * len(matches) + index])
                                    mask |= 1 << peer
                        np.testing.assert_array_equal(role[5:8], [len(expected), mask, split])
                        if expected:
                            np.testing.assert_array_equal(role[24:].reshape(-1, 4)[:len(expected)], expected)
                            np.testing.assert_array_equal(role[8 + home:8 + 2 * home], guests[rank] // home)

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
