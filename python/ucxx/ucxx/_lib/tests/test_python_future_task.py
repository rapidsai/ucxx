# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import asyncio
import gc
import multiprocessing as mp
import sys
import weakref

import pytest

from ucxx.testing import join_processes, run_in_subprocess, terminate_process

mp = mp.get_context("spawn")

# Large enough not to be a cached (immortal) small integer.
FIRST_ID = 1 << 40


async def _run_tasks(fail):
    from ucxx.examples.python_future_task_app import PythonFutureTaskApplication

    app = PythonFutureTaskApplication(asyncio.get_running_loop())
    num_tasks = 20

    futures = [
        app.submit(duration=0.0, id=FIRST_ID + i, fail=fail) for i in range(num_tasks)
    ]
    future_refs = [weakref.ref(f) for f in futures]
    results = await asyncio.gather(*futures, return_exceptions=True)
    del futures

    if fail:
        for r in results:
            assert isinstance(r, RuntimeError)
    else:
        assert results == [FIRST_ID + i for i in range(num_tasks)]

    # Let the application thread release the completed tasks, the application then
    # releases their futures when destroyed.
    await asyncio.sleep(0.5)
    del app
    gc.collect()

    # A leaked `call_soon_threadsafe()` handle keeps the future alive.
    assert all(ref() is None for ref in future_refs)
    if not fail:
        # Only referenced by `results` and the `getrefcount()` argument, the task
        # must not keep a reference to the converted result.
        for r in results:
            assert sys.getrefcount(r) == 2


def _python_future_task(fail):
    asyncio.run(_run_tasks(fail))


@pytest.mark.parametrize("fail", [False, True])
def test_python_future_task(fail):
    error_queue = mp.Queue()
    proc = mp.Process(
        target=run_in_subprocess, args=(_python_future_task, error_queue, fail)
    )
    proc.start()
    join_processes([proc], timeout=60)
    terminate_process(proc, error_queue=error_queue)
