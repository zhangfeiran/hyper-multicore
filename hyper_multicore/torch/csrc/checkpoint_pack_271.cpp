/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <Python.h>
#include <ATen/SavedTensorHooks.h>
#include <torch/csrc/PyInterpreter.h>

namespace {
PyObject *active_pack(PyObject *, PyObject *) {
  try {
    auto hooks = at::SavedTensorDefaultHooks::get_hooks();
    if (!hooks) {
      Py_RETURN_NONE;
    }
    return Py_NewRef(hooks->first.ptr(getPyInterpreter()));
  } catch (const std::exception &error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  }
}

PyMethodDef methods[] = {
  {"active_pack", active_pack, METH_NOARGS, "Get the current thread's active saved-tensor pack hook."},
  {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_checkpoint_pack_271", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__checkpoint_pack_271() { return PyModule_Create(&module); }
