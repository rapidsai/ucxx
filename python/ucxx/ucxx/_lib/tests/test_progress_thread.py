# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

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
