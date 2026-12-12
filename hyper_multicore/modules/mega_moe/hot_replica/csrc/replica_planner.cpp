// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
#include <tuple>
#include <vector>

#include "csrc/packed_layout.h"
#include "csrc/prefix_search.h"

namespace ReplicaHost {
namespace {
using Rows = std::vector<int64_t>;
// The CPython L format requires the type returned by PyLong_AsLongLong.
using PyLongValue = decltype(PyLong_AsLongLong(nullptr));

bool ReadBoundedTuple(PyObject *value, Py_ssize_t max_size, int64_t limit, Rows *out) {
  if (!PyTuple_CheckExact(value) || PyTuple_GET_SIZE(value) == 0 || PyTuple_GET_SIZE(value) > max_size) {
    return false;
  }
  out->reserve(PyTuple_GET_SIZE(value));
  int64_t remaining = limit;
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(value); ++i) {
    PyObject *item = PyTuple_GET_ITEM(value, i);
    if (!PyLong_CheckExact(item)) return false;
    int overflow = 0;
    const auto current = PyLong_AsLongLongAndOverflow(item, &overflow);
    if (overflow || current < 0 || current > remaining) return false;
    remaining -= current;
    out->push_back(current);
  }
  return true;
}

bool ReadSearch(PyObject *totals, PyObject *topology, int ranks, int budget, Rows *weights, Rows *nodes) {
  // A total of 2^30 rows bounds every quadratic score by 2^60.
  return ranks > 0 && ranks <= 128 && budget >= 0 && budget <= 4096 &&
         ReadBoundedTuple(totals, 4096, int64_t{1} << 30, weights) &&
         weights->size() % ranks == 0 && ReadBoundedTuple(topology, ranks, INT64_MAX, nodes) &&
         nodes->size() == static_cast<size_t>(ranks);
}

Rows HomeLoads(const Rows &weights, int home, int ranks) {
  Rows loads(ranks);
  for (size_t expert = 0; expert < weights.size(); ++expert) loads[expert / home] += weights[expert];
  return loads;
}

bool InvalidPhase(const PhasePrices::value_type &phase) {
  return !std::isfinite(phase.first) || !std::isfinite(phase.second);
}

bool ReadPhases(PyObject *tuple, PhasePrices *out) {
  if (!PyTuple_Check(tuple)) return false;
  out->reserve(PyTuple_GET_SIZE(tuple));
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(tuple); ++i) {
    double sent, received;
    if (!PyArg_ParseTuple(PyTuple_GET_ITEM(tuple, i), "dd", &sent, &received)) return false;
    out->emplace_back(sent, received);
  }
  return std::none_of(out->begin(), out->end(), InvalidPhase);
}

bool ReadCountMatrix(PyObject *matrix, int ranks, int experts, std::vector<Rows> *rows) {
  if (!PyTuple_CheckExact(matrix) || PyTuple_GET_SIZE(matrix) != ranks) return false;
  rows->resize(ranks);
  for (int rank = 0; rank < ranks; ++rank) {
    if (!ReadBoundedTuple(PyTuple_GET_ITEM(matrix, rank), experts, int64_t{1} << 30, &(*rows)[rank]) ||
        (*rows)[rank].size() != static_cast<size_t>(experts)) return false;
  }
  return true;
}

using PrefixKey = std::tuple<double, int, double, size_t, int64_t>;

struct PrefixSelection {
  int64_t peak;
  int64_t best_seen;
  bool has_best;
  PrefixKey best;
  std::vector<PrefixMove> moves;
};

struct PrefixScore {
  PyLongValue capacity;
  double compute, setup;
};

bool ConsiderPrefixes(std::vector<PrefixMove> moves, int ranks, int slots, const PrefixScore &score,
                      const PhasePrices &phases, PrefixSelection *selection, int *width) {
  std::vector<int> occupied(ranks);
  size_t accepted = 0;
  double weighted_edges = 0.;
  for (size_t i = 0; i < moves.size(); ++i) {
    const auto &move = moves[i];
    selection->best_seen = std::min(selection->best_seen, move.peak);
    weighted_edges += move.charge;
    if (!occupied.empty() && ++occupied[move.guest] > *width) *width = std::min(slots, std::max(1, *width * 2));
    if (score.capacity >= 0 && move.peak > score.capacity) continue;
    const double delta = (move.peak - selection->peak) * score.compute + score.setup +
        TransferCost(move.sent, move.received, phases);
    if (!std::isfinite(delta) || !std::isfinite(weighted_edges)) return false;
    const auto key = std::make_tuple(delta, *width, weighted_edges, i + 1, move.peak);
    if (!selection->has_best || key < selection->best) {
      selection->best = key;
      selection->has_best = true;
      accepted = i + 1;
    }
  }
  if (accepted != 0) {
    moves.resize(accepted);
    selection->moves = std::move(moves);
  }
  return true;
}

PyObject *BuildPrefixResult(const PrefixSelection &selection) {
  PyObject *result = PyList_New(selection.moves.size());
  if (result == nullptr) return nullptr;
  for (size_t i = 0; i < selection.moves.size(); ++i) {
    const auto &move = selection.moves[i];
    PyObject *row = Py_BuildValue("(iiiLL)", move.owner, move.guest, move.expert,
                                  static_cast<PyLongValue>(move.first), static_cast<PyLongValue>(move.last));
    if (row == nullptr) {
      Py_DECREF(result);
      return nullptr;
    }
    PyList_SET_ITEM(result, i, row);
  }
  return Py_BuildValue("NL", result, static_cast<PyLongValue>(selection.best_seen));
}

struct SelectInputs {
  Rows weights, nodes, targets;
  std::vector<Rows> counts;
  PhasePrices phases;
};

bool ParseSelectInputs(PyObject *totals, PyObject *matrix, PyObject *levels, PyObject *topology,
                       PyObject *phase_tuple, int ranks, int slots, int quantum, double multiplier,
                       const PrefixScore &score, SelectInputs *out) {
  if (quantum != 1 || !std::isfinite(multiplier) || !std::isfinite(score.compute) ||
      !std::isfinite(score.setup)) return false;
  constexpr Py_ssize_t max_targets = 5;
  if (!ReadBoundedTuple(levels, max_targets, int64_t{max_targets} << 30, &out->targets) ||
      !ReadSearch(totals, topology, ranks, slots, &out->weights, &out->nodes) ||
      !ReadCountMatrix(matrix, ranks, out->weights.size(), &out->counts)) return false;
  return ReadPhases(phase_tuple, &out->phases);
}

struct LayoutRequest {
  int rank, hidden, alignment, indexed;
};

PyObject *BuildIntRow(const int32_t *begin, int length) {
  auto *result = PyTuple_New(length);
  if (!result) return nullptr;
  for (int i = 0; i < length; ++i) {
    auto *value = PyLong_FromLong(begin[i]);
    if (!value) {
      Py_DECREF(result);
      return nullptr;
    }
    PyTuple_SET_ITEM(result, i, value);
  }
  return result;
}

PyObject *BuildLayoutResult(const PushLayout &layout, int rank) {
  PyObject *owners = PyTuple_New(layout.ranks);
  if (!owners) return nullptr;
  for (int r = 0; r < layout.ranks; ++r) {
    auto *row = BuildIntRow(layout.logical.data() + r * layout.width + layout.home, layout.guest);
    if (!row) {
      Py_DECREF(owners);
      return nullptr;
    }
    PyTuple_SET_ITEM(owners, r, row);
  }
  auto *home = BuildIntRow(layout.slots.data() + rank * layout.width, layout.home);
  if (!home) {
    Py_DECREF(owners);
    return nullptr;
  }
  auto *metadata = PyByteArray_FromStringAndSize(reinterpret_cast<const char *>(layout.metadata.data()),
                                                 layout.metadata.size());
  if (!metadata) {
    Py_DECREF(home);
    Py_DECREF(owners);
    return nullptr;
  }
  auto *mapping = PyByteArray_FromStringAndSize(reinterpret_cast<const char *>(layout.mapping.data()),
                                                layout.mapping.size() * sizeof(int32_t));
  if (!mapping) {
    Py_DECREF(home);
    Py_DECREF(owners);
    Py_DECREF(metadata);
    return nullptr;
  }
  return Py_BuildValue("NNNNiii", metadata, mapping, owners, home, layout.loads[rank],
                       *std::max_element(layout.loads.begin(), layout.loads.end()), int(layout.all_active));
}

PyObject *MakeLayout(const SelectInputs &inputs, const PrefixSelection &selection, const LayoutRequest &request,
                     int budget, const PrefixScore &score) {
  // None delegates to the full reference (including mandatory capacity repair).
  // An empty tuple denotes an admitted, zero-replica home plan.
  if (selection.moves.empty()) {
    if (!selection.has_best) Py_RETURN_NONE;
    return PyTuple_New(0);
  }
  const int ranks = inputs.nodes.size();
  const int home = inputs.weights.size() / ranks;
  if (request.rank < 0 || request.rank >= ranks || request.hidden < 1 || request.alignment != 512 ||
      ranks * inputs.weights.size() > 16384 || budget > home) Py_RETURN_NONE;
  Rows totals(inputs.weights.size());
  for (const auto &source : inputs.counts) {
    // Bound the two temporary maps to 2 MiB per rank even for direct calls.
    if (std::accumulate(source.begin(), source.end(), int64_t{0}) > (1 << 18)) Py_RETURN_NONE;
    for (size_t e = 0; e < totals.size(); ++e) totals[e] += source[e];
  }
  if (totals != inputs.weights) Py_RETURN_NONE;
  std::vector<int> occupied(ranks);
  int guest = 1;
  for (const auto &move : selection.moves) {
    if (++occupied[move.guest] > guest) guest = std::min(guest * 2, budget);
  }
  PushLayout layout(ranks, home, guest);
  layout.Distribute(inputs.counts, inputs.nodes, inputs.weights, selection.moves);
  if (score.capacity >= 0 && *std::max_element(layout.loads.begin(), layout.loads.end()) > score.capacity) {
    Py_RETURN_NONE;
  }
  if (!layout.Pack(request.rank, request.hidden, request.alignment)) Py_RETURN_NONE;
  layout.MakeMapping(inputs.counts[request.rank], request.rank, request.indexed);
  return BuildLayoutResult(layout, request.rank);
}

PyObject *Select(PyObject *args, const LayoutRequest *layout) {
  PyObject *totals, *matrix, *levels, *topology, *phase_tuple;
  int ranks, slots, quantum, search_single_slot;
  PrefixScore score;
  double multiplier;
  if (!PyArg_ParseTuple(args, "OOiiiOOOdddLp", &totals, &matrix, &ranks, &slots, &quantum,
                        &levels, &topology, &phase_tuple, &multiplier, &score.compute, &score.setup,
                        &score.capacity, &search_single_slot)) return nullptr;
  try {
    SelectInputs inputs;
    if (!ParseSelectInputs(totals, matrix, levels, topology, phase_tuple, ranks, slots, quantum,
                           multiplier, score, &inputs)) {
      if (PyErr_Occurred()) return nullptr;
      Py_RETURN_NONE;
    }
    const auto loads = HomeLoads(inputs.weights, inputs.weights.size() / ranks, ranks);
    const auto peak = *std::max_element(loads.begin(), loads.end());
    PrefixSelection selection{peak, peak, score.capacity < 0, {0., 0, 0., 0, peak}, {}};
    const int compare_ranks = search_single_slot && slots > 1 ? ranks : 0;
    for (const auto target : inputs.targets) {
      for (const int budget : {slots, 1}) {
        auto moves = SearchPrefixes(inputs.weights, loads, inputs.nodes, inputs.counts,
                                    budget, target, multiplier, inputs.phases);
        int width = 0;
        if (!ConsiderPrefixes(std::move(moves), compare_ranks, slots, score, inputs.phases, &selection, &width)) {
          Py_RETURN_NONE;
        }
        if (width <= 1) break;
      }
    }
    if (layout) return MakeLayout(inputs, selection, *layout, slots, score);
    return BuildPrefixResult(selection);
  } catch (const std::bad_alloc &) {
    return PyErr_NoMemory();
  }
}

}  // namespace

PyObject *SelectPrefix(PyObject *, PyObject *args) { return Select(args, nullptr); }

PyObject *SelectPushLayout(PyObject *, PyObject *args) {
  PyObject *query;
  LayoutRequest request{};
  if (!PyArg_ParseTuple(args, "O!iiip", &PyTuple_Type, &query, &request.rank, &request.hidden,
                        &request.alignment, &request.indexed)) return nullptr;
  return Select(query, &request);
}
}  // namespace ReplicaHost

namespace {
PyMethodDef methods[] = {
  {"select_push_layout", ReplicaHost::SelectPushLayout, METH_VARARGS, "Render the selected A3 Push prefix."},
  {"select_prefix", ReplicaHost::SelectPrefix, METH_VARARGS, "Choose a capacity-legal prefix across target loads."},
  {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_replica_host", nullptr, -1, methods, nullptr, nullptr, nullptr};
}  // namespace

PyMODINIT_FUNC PyInit__replica_host() {
  PyObject *result = PyModule_Create(&module);
  if (result != nullptr && PyModule_AddIntConstant(result, "PLANNER_ABI", 3) < 0) {
    Py_DECREF(result);
    return nullptr;
  }
  return result;
}
