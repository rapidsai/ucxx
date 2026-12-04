/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once

#include <Python.h>

#include <atomic>
#include <memory>

namespace ucxx {

namespace python {

namespace detail {

/**
 * @brief Whether the Python interpreter is about to finalize, see `setPythonFinalizing()`.
 */
inline std::atomic<bool>& pythonFinalizing()
{
  static std::atomic<bool> finalizing{false};
  return finalizing;
}

}  // namespace detail

/**
 * @brief Mark the Python interpreter as finalizing.
 *
 * Called by the Python bindings from an `atexit` hook. From then on, Python object
 * references owned by `createPythonObjectReference()` are leaked instead of released:
 * once the interpreter is finalizing, acquiring the GIL from a thread other than the main
 * thread may hang or terminate that thread. `Py_FinalizeEx()` runs the `atexit` hooks
 * before it starts finalizing, so this also covers deleters starting shortly before.
 * `Py_IsFinalizing()` would not, and is not part of the stable ABI before Python 3.13.
 */
inline void setPythonFinalizing() { detail::pythonFinalizing().store(true); }

/**
 * @brief Create a `std::shared_ptr<void>` owning a new reference to a Python object.
 *
 * Must be called with the GIL held, e.g., to pass Python objects as user data to UCXX
 * callbacks. The last copy may be released from any thread, but not while another thread
 * holding the GIL waits for it: the deleter acquires the GIL, or leaks the reference if
 * the interpreter is about to finalize (see `setPythonFinalizing()`) or not initialized
 * anymore (`Py_IsInitialized()` returns false from when finalization starts). This is
 * best effort, a deleter that passed the checks just before may still acquire the GIL
 * during finalization.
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
    if (detail::pythonFinalizing().load() || !Py_IsInitialized()) {
      return;
    }
    PyGILState_STATE state = PyGILState_Ensure();
    Py_DECREF(reinterpret_cast<PyObject*>(ptr));
    PyGILState_Release(state);
  });
}

}  // namespace python

}  // namespace ucxx
