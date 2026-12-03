# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import subprocess
import sys
import threading
import weakref

import pytest

import ucxx._lib.libucxx as ucx_api


class _Arg:
    pass


@pytest.mark.parametrize("replace", [True, False])
def test_progress_thread_start_callback(replace):
    """The start callback runs on the progress thread with its arguments, which the
    worker keeps alive until the callback is replaced or the worker is destroyed.
    """
    ctx = ucx_api.UCXContext(
        feature_flags=(ucx_api.Feature.TAG, ucx_api.Feature.WAKEUP)
    )
    worker = ucx_api.UCXWorker(ctx)
    started = threading.Event()
    result = {}

    def _start_callback(arg, *, key):
        result["thread"] = threading.get_ident()
        result["arg"] = id(arg)
        result["key"] = key
        started.set()

    arg = _Arg()
    arg_id = id(arg)
    arg_ref = weakref.ref(arg)
    worker.set_progress_thread_start_callback(
        _start_callback, cb_args=(arg,), cb_kwargs={"key": "value"}
    )
    del arg

    worker.start_progress_thread()
    assert started.wait(timeout=10)
    worker.stop_progress_thread()

    assert result == {"thread": result["thread"], "arg": arg_id, "key": "value"}
    assert result["thread"] != threading.get_ident()
    assert arg_ref() is not None

    if replace:
        worker.set_progress_thread_start_callback(lambda: None)
    else:
        del worker
    assert arg_ref() is None


_LEAKED_AT_EXIT_SCRIPT = """
import atexit
import weakref

def _release_at_exit():
    # Registered before importing UCXX, so it runs after the UCXX `atexit` hook.
    worker.set_progress_thread_start_callback(lambda: None)
    print("released" if arg_ref() is None else "leaked", flush=True)

atexit.register(_release_at_exit)

import ucxx._lib.libucxx as ucx_api

class _Arg:
    pass

ctx = ucx_api.UCXContext(feature_flags=(ucx_api.Feature.TAG,))
worker = ucx_api.UCXWorker(ctx)
arg = _Arg()
arg_ref = weakref.ref(arg)
worker.set_progress_thread_start_callback(lambda arg: None, cb_args=(arg,))
del arg
assert arg_ref() is not None
"""


def test_callback_data_leaked_at_exit():
    """Python objects owned by C++ are leaked, not released, once the interpreter exits.

    Releasing them requires the GIL, which threads other than the main thread may not
    acquire safely once the interpreter is finalizing.
    """
    result = subprocess.run(
        [sys.executable, "-c", _LEAKED_AT_EXIT_SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "leaked"
