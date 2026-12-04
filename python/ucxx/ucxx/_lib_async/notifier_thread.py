# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import asyncio
import logging
from concurrent.futures import TimeoutError

import ucxx._lib.libucxx as ucx_api

logger = logging.getLogger("ucx")


async def _run_request_notifier(worker):
    return worker.run_request_notifier()


async def _notifier_coroutine(worker):
    worker.populate_python_futures_pool()
    finished = worker.wait_request_notifier()
    if finished:
        return True

    # Notify all enqueued waiting futures
    await _run_request_notifier(worker)

    return False


def _schedule_request_notifier(worker, event_loop):
    """Run the request notifier in the event loop, setting futures of completed
    requests."""
    coroutine = _run_request_notifier(worker)
    try:
        task = asyncio.run_coroutine_threadsafe(coroutine, event_loop)
    except RuntimeError as e:
        # The event loop is closed, there is nothing left to notify. Close the
        # coroutine, which would otherwise never be awaited.
        coroutine.close()
        logger.debug(f"Notifier Thread could not schedule request notifier: {e}")
        return
    try:
        task.result(0.01)
    except TimeoutError:
        # Do NOT cancel the task here. run_request_notifier() sets asyncio
        # Futures for completed UCX requests; cancelling leaves them unset and
        # causes send/recv to hang.
        #
        # This is also the expected path when stopping the notifier thread from the
        # event loop, which is blocked joining this thread, if a request completed
        # right before. The task then runs once `stop_notifier_thread()` returns.
        logger.debug("Notifier Thread Result Timeout (task left scheduled)")
    except Exception as e:
        logger.debug(f"Notifier Thread Result Exception: {e}")


def _notifierThread(event_loop, worker, q):
    logger.debug("Starting Notifier Thread")
    asyncio.set_event_loop(event_loop)
    shutdown = False

    while True:
        worker.populate_python_futures_pool()
        state = worker.wait_request_notifier(period_ns=int(1e9))  # 1 second timeout

        if not q.empty():
            q_val = q.get()
            if q_val == "shutdown":
                logger.debug("_notifierThread shutting down")
                shutdown = True
            else:
                logger.warning(
                    f"_notifierThread got unknown message from IPC queue: {q_val}"
                )

        if state == ucx_api.PythonRequestNotifierWaitState.Ready:
            # Notify all enqueued waiting futures. This must happen also if shutdown
            # was requested, `wait_request_notifier()` already consumed the ready
            # state. Otherwise, the futures of requests that completed would only
            # be notified once another request completes while a notifier thread is
            # running, which may never happen, leaving their awaiters hanging.
            _schedule_request_notifier(worker, event_loop)

        # Only the queue decides when to shut down. `stop_notifier_thread()` also
        # calls `stop_request_notifier_thread()` to wake this thread up, but if the
        # stop request doesn't end a wait, e.g., because it arrives after the wait
        # returned `Ready` or timed out, the C++ notifier keeps it until a subsequent
        # wait consumes it. If this thread exits on the queued shutdown request
        # before that, the next notifier thread's first wait returns `Shutdown`,
        # which must not stop it.
        if shutdown is True:
            break

    # Clear all Python futures to ensure no references are held to the
    # `ucxx::Worker` that will prevent destructors from running.
    worker.clear_python_futures_pool()
