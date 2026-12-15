# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the same destination partition used for the return and its ACK."""
import subprocess
from pathlib import Path

from tests.common.native_sources import native_source


def test_mx_gradient_target_ownership(tmp_path):
    """Every FP32 element has one writer across all guests of its expert."""
    header = native_source(Path("hyper_multicore/ops/common/mega_moe/contracts/mx_replica_edges.h"), tmp_path)
    unit = tmp_path / "targets.cpp"
    unit.write_text(r"""
#include <cassert>
#include "mx_replica_edges.h"
using namespace MulticoreMx;

void check(const unsigned *experts, unsigned length, unsigned workers) {
  MxGradientTargets targets;
  for (unsigned i = 0; i < length; ++i) targets.Add(experts[i]);
  MxGradientTeam teams[4] = {MxGradientWorker(0), MxGradientWorker(3), MxGradientWorker(11), MxGradientWorker(19)};
  for (auto &t : teams) targets.Assign(t, workers);
  const unsigned expected = workers < 10 || targets.distinct < 2 ? 1 :
                            workers < 26 || length < 4 || targets.distinct == 2 ? 2 :
                            targets.distinct == 3 ? 3 : 4;
  unsigned owners[64] = {}, hits[4] = {};
  for (auto &t : teams) {
    assert(t.count == expected);
    if (t.id >= t.count) continue;
    MxGradientPair pair;
    for (unsigned i = 0; i < length; ++i) {
      const auto expert = experts[i];
      if (!MxGradientAssigned(t, expert, i)) continue;
      assert(owners[expert] == 0 || owners[expert] == t.id + 1);
      owners[expert] = t.id + 1;
      pair.Add(i);
      ++hits[t.id];
    }
    if (length) assert(hits[t.id]);
    assert(pair.count == hits[t.id]);
    if (pair.count == 2) {
      assert(pair.first < pair.second && pair.second < length);
      assert(owners[experts[pair.first]] == t.id + 1 && owners[experts[pair.second]] == t.id + 1);
    }
    assert(!MxGradientPair::Enabled(17, t.count, true));
    assert(!MxGradientPair::Enabled(18, t.count, false));
    assert(MxGradientPair::Enabled(18, t.count, true) == (expected == 4));
    assert(MxGradientPair::Enabled(19, t.count, false) == (expected == 4));
    assert(MxGradientPair::Enabled(19, t.count, true) == (expected == 4));
  }
  assert(hits[0] + hits[1] + hits[2] + hits[3] == length);
  for (unsigned i = 0; i < length; ++i) assert(owners[experts[i]]);
}

int main() {
  const unsigned choices[] = {0, 2, 31, 63};
  const unsigned budgets[] = {8, 10, 25, 26, 64};
  for (unsigned workers : budgets) {
    for (unsigned length = 0; length <= 8; ++length) {
      for (unsigned code = 0; code < (1U << (2 * length)); ++code) {
        unsigned experts[8];
        for (unsigned i = 0; i < length; ++i) experts[i] = choices[(code >> (2 * i)) & 3];
        check(experts, length, workers);
      }
    }
    const unsigned six[] = {2, 4, 2, 1, 3, 5, 0, 1};
    check(six, 8, workers);
  }
}
""")
    binary = tmp_path / "targets"
    subprocess.run(["g++", "-std=c++17", "-O2", "-I", str(header.parent), str(unit), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
