# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import asyncio
import gc
import threading
import time
import warnings
from queue import Queue

import numpy as np
import pytest

import ucxx
import ucxx._lib.libucxx as ucx_api
from ucxx._lib_async.notifier_thread import (
    _notifierThread,
    _schedule_request_notifier,
)


class _ShutdownWhileReadyWorker:
    """Fake worker where a request completes while shutdown is requested.

    `wait_request_notifier()` returns `Ready`, consuming the ready state, with
    "shutdown" already enqueued for the notifier thread.
    """

    def __init__(self, q):
        self._q = q
        self.notified = threading.Event()

    def populate_python_futures_pool(self):
        pass

    def clear_python_futures_pool(self):
        pass

    def wait_request_notifier(self, period_ns):
        self._q.put("shutdown")
        return ucx_api.PythonRequestNotifierWaitState.Ready

    def run_request_notifier(self):
        self.notified.set()


@pytest.mark.asyncio
async def test_notifier_thread_notifies_before_shutdown():
    """Completed requests must be notified even if shutdown was requested.

    Otherwise, their futures would only be set once another request completes while
    a notifier thread is running, which may never happen, leaving awaiters hanging.
    """
    q = Queue()
    worker = _ShutdownWhileReadyWorker(q)
    thread = threading.Thread(
        target=_notifierThread, args=(asyncio.get_running_loop(), worker, q)
    )
    thread.start()

    # Keep the event loop running, the notifier runs in it.
    start = time.monotonic()
    while thread.is_alive() or not worker.notified.is_set():
        if time.monotonic() - start > 10:
            break
        await asyncio.sleep(0.01)
    thread.join()

    assert worker.notified.is_set()


@pytest.mark.asyncio
async def test_notifier_thread_stops_promptly_and_restarts():
    """Stopping the notifier thread must not wait for its wait period to expire,
    and a restarted notifier thread must keep notifying request completions."""
    ctx = ucxx.core._get_ctx()
    if ctx.notifier_thread is None:
        pytest.skip("Requires the notifier thread (`UCXPY_ENABLE_PYTHON_FUTURE=1`)")

    server_eps = asyncio.Queue()
    listener = ucxx.create_listener(server_eps.put)
    client_ep = await ucxx.create_endpoint(ucxx.get_address(), listener.port)
    server_ep = await server_eps.get()

    for i in range(3):
        # Let the notifier thread wait for notifications.
        await asyncio.sleep(0.1)
        start = time.monotonic()
        ctx.stop_notifier_thread()
        elapsed = time.monotonic() - start
        # The notifier thread waits for up to 1 s.
        assert elapsed < 0.5, f"stopping the notifier thread took {elapsed:.3f} s"

        ctx.start_notifier_thread()
        send_buf = np.full(8, i, dtype=np.uint8)
        recv_buf = np.empty_like(send_buf)
        await asyncio.wait_for(
            asyncio.gather(client_ep.send(send_buf), server_ep.recv(recv_buf)), 10
        )
        np.testing.assert_array_equal(recv_buf, send_buf)

    await client_ep.close()
    await server_ep.close()
    listener.close()


@pytest.mark.asyncio
async def test_schedule_request_notifier_closed_event_loop():
    """Scheduling the request notifier in a closed event loop must not leave behind
    a coroutine that is never awaited."""
    event_loop = asyncio.new_event_loop()
    event_loop.close()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _schedule_request_notifier(None, event_loop)
        gc.collect()

    assert not [w for w in caught if "never awaited" in str(w.message)]
