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
"""Check the device placement code against legal, adversarial Top8 distributions."""

import subprocess
from pathlib import Path

from tests.common.native_sources import native_source


def test_k64_capacity_plan(tmp_path):
    """Every migrated row belongs to exactly one contiguous slice of its source expert."""
    header = native_source(Path("hyper_multicore/ops/common/mega_moe/replica_capacity.h"), tmp_path)
    unit = tmp_path / "capacity.cpp"
    unit.write_text(r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <random>
#include <vector>
#include "replica_capacity.h"
using namespace hyper_multicore::moe_route;

struct View {
    std::vector<int> &values;
    int GetValue(int i) { return values.at(i); }
    void SetValue(int i, int n) { values.at(i) = n; }
};

constexpr int ranks = 48, home = 6, experts = ranks * home;
void check(int percent, int slots, int tokens, const std::vector<int> &rows, int required = 0) {
    std::vector<int> totals = rows, loads(ranks), retained(experts), access(ranks * ranks, 1);
    std::vector<int> ids(ranks * slots), lo(ids.size()), hi(ids.size());
    ReplicaCapacityPlan<View> plan{{ids}, {lo}, {hi}, ranks, home, slots};
    int live = (tokens * 8 * percent + 99 * ranks + ranks - 1) / (100 * ranks);
    int reserved = (4096 * 8 * percent + 99) / 100;
    int cap = ReplicaRepairLimit(live, reserved, slots, percent);
    assert(live <= cap && cap <= reserved);
    plan.Clear();
    assert(plan.Repair({totals}, {access}, {loads}, {retained}, cap));
    assert(totals == rows);
    std::vector<int> act(ranks), ends = rows;
    int active = 0;
    for (int e = 0; e < experts; ++e) act[e / home] += retained[e];
    for (int r = 0; r < ranks; ++r) {
        int used = 0;
        for (int j = 0; j < slots; ++j) {
            int i = r * slots + j, e = ids[i];
            if (e < 0) continue;
            assert(e < experts && e / home != r);
            assert(j == 0 || ids[i - 1] != e);
            assert(lo[i] >= 0 && lo[i] % 64 == 0 && lo[i] < hi[i] && hi[i] == ends[e]);
            ends[e] = lo[i];
            act[r] += hi[i] - lo[i];
            ++used;
        }
        active = std::max(active, used);
    }
    assert(active >= required && ends == retained);
    for (int n : act) assert(n <= cap);
}

int main() {
    assert(ReplicaRepairLimit(16, 65536, 2, 200) == 768);
    assert(ReplicaRepairLimit(1, 128, 2, 200) == 128);
    assert(ReplicaRepairLimit(0, 128, 2, 200) == 0);
    std::mt19937 rng(261215);
    std::array<int, experts> order{};
    for (int e = 0; e < experts; ++e) order[e] = e;
    for (int tokens : {48, 2303, 2304, 4096 * ranks}) {
        for (int n = 8; n <= experts; ++n) {
            std::vector<int> count(experts);
            for (int e = 0; e < n; ++e) count[e] = tokens * 8 / n + (e < tokens * 8 % n);
            check(200, 2, tokens, count, n == 90 && tokens == 4096 * ranks ? 2 : 0);
            check(150, 3, tokens, count, n == 150 && tokens == 4096 * ranks ? 3 : 0);
            check(125, 5, tokens, count);
            check(267, 1, tokens, count);
            std::fill(count.begin(), count.end(), 0);
            for (int left = tokens; left > 0;) {
                int batch = 1 + rng() % left;
                std::shuffle(order.begin(), order.end(), rng);
                for (int k = 0; k < 8; ++k) count[order[k]] += batch;
                left -= batch;
            }
            check(200, 2, tokens, count);
            check(150, 3, tokens, count);
        }
    }
    std::vector<int> ids(96), lo(96), hi(96), counts(experts), loads(ranks), retained(experts);
    std::vector<int> disconnected(ranks * ranks);
    for (int i = 0; i < 8; ++i) counts[i] = 4096 * ranks;
    ReplicaCapacityPlan<View> plan{{ids}, {lo}, {hi}, ranks, home, 2};
    plan.Clear();
    assert(!plan.Repair({counts}, {disconnected}, {loads}, {retained}, 65536));
}
""", encoding="utf-8")
    binary = tmp_path / "capacity"
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", str(header.parent), str(unit), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
