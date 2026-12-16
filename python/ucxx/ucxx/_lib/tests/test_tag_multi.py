# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import time

import pytest

import ucxx._lib.libucxx as ucx_api


def test_tag_recv_multi_cancel_all_completed():
    """A multi-buffer receive that completes with an error before receiving all its
    frames is never filled, `all_completed` must still become true.
    """
    ctx = ucx_api.UCXContext(feature_flags=(ucx_api.Feature.TAG,))
    worker = ucx_api.UCXWorker(ctx)
    ep = ucx_api.UCXEndpoint.create_from_worker_address(
        worker, worker.address, endpoint_error_handling=False
    )

    buffer_requests = ep.tag_recv_multi(ucx_api.UCXXTag(0))
    assert not buffer_requests.all_completed

    buffer_requests.cancel()

    # Don't query `completed` before `all_completed`, it caches the completion.
    deadline = time.monotonic() + 10
    while not buffer_requests.all_completed and time.monotonic() < deadline:
        worker.progress()

    assert buffer_requests.all_completed
    assert buffer_requests.completed
    with pytest.raises(ucx_api.UCXCanceledError):
        buffer_requests.check_error()
    assert buffer_requests.py_buffers == []
