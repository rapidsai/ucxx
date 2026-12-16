# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import asyncio
import multiprocessing as mp
import time

import numpy as np

import ucxx._lib.libucxx as ucx_api
from ucxx._lib.arr import Array
from ucxx.testing import join_processes, run_in_subprocess, terminate_process

mp = mp.get_context("spawn")


def _am_recv_future_created_on_progress_thread():
    # The futures pool is populated from a thread with an event loop, as the
    # notifier thread does.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    ctx = ucx_api.UCXContext()
    sender = ucx_api.UCXWorker(ctx)
    receiver = ucx_api.UCXWorker(ctx, enable_python_future=True)
    send_ep = ucx_api.UCXEndpoint.create_from_worker_address(
        sender, receiver.address, False
    )
    recv_ep = ucx_api.UCXEndpoint.create_from_worker_address(
        receiver, sender.address, False
    )

    receiver.populate_python_futures_pool()
    # An empty pool, as after the notifier thread stopped: the active message
    # request is then created with a new future on the progress thread, which has no
    # event loop.
    receiver.clear_python_futures_pool()
    receiver.start_progress_thread()

    msg = np.arange(64, dtype=np.uint8)
    send_req = send_ep.am_send(Array(msg))
    deadline = time.monotonic() + 10
    while not send_req.completed:
        assert time.monotonic() < deadline
        sender.progress()
    send_req.check_error()
    # Received by the progress thread before any receive is posted.
    while not recv_ep.am_probe():
        assert time.monotonic() < deadline
        sender.progress()

    recv_req = recv_ep.am_recv()
    while not recv_req.completed:
        assert time.monotonic() < deadline
        sender.progress()
    recv_req.check_error()
    np.testing.assert_array_equal(np.asarray(recv_req.recv_buffer), msg)

    receiver.stop_progress_thread()
    loop.close()


def test_am_recv_future_created_on_progress_thread():
    error_queue = mp.Queue()
    proc = mp.Process(
        target=run_in_subprocess,
        args=(_am_recv_future_created_on_progress_thread, error_queue),
    )
    proc.start()
    join_processes([proc], timeout=30)
    terminate_process(proc, error_queue=error_queue)
