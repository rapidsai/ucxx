/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once

#include <Python.h>

#include <memory>

namespace ucxx {

namespace python {

/**
 * @brief Create a `std::shared_ptr<void>` owning a new reference to a Python object.
 *
 * Must be called with the GIL held, e.g., to pass Python objects as user data to UCXX
 * callbacks. The last copy may be released from any thread, but not while another thread
 * holding the GIL waits for it: the deleter acquires the GIL, or leaks the reference if
 * the interpreter is not initialized anymore.
 *
 * @param[in] object  the Python object to reference, may be `nullptr`.
 *
 * @returns The pointer owning a reference to `object`, or `nullptr`.
 */
[[nodiscard]] inline std::shared_ptr<void> createPythonObjectReference(PyObject* object)
{
  if (object == nullptr) {
    return nullptr;
  }
  Py_INCREF(object);
  return std::shared_ptr<void>(object, [](void* ptr) {
    if (!Py_IsInitialized()) {
      return;
    }
    PyGILState_STATE state = PyGILState_Ensure();
    Py_DECREF(reinterpret_cast<PyObject*>(ptr));
    PyGILState_Release(state);
  });
}

}  // namespace python

}  // namespace ucxx
