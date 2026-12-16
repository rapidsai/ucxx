# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import ucxx._lib.libucxx as ucx_api
from ucxx._lib.arr import Array


def _create_loopback_endpoint():
    ctx = ucx_api.UCXContext(feature_flags=(ucx_api.Feature.TAG,))
    worker = ucx_api.UCXWorker(ctx, enable_python_future=False)
    ep = ucx_api.UCXEndpoint.create_from_worker_address(
        worker, worker.address, endpoint_error_handling=False
    )
    return worker, ep


def _progress_until_completed(worker, requests):
    while not all(r.completed for r in requests):
        worker.progress()
    for r in requests:
        r.check_error()


def test_request_future_without_python_future_is_none():
    worker, ep = _create_loopback_endpoint()
    send_buf = Array(bytearray(8))
    recv_buf = Array(bytearray(8))

    requests = [
        ep.tag_recv(recv_buf, ucx_api.UCXXTag(0)),
        ep.tag_send(send_buf, ucx_api.UCXXTag(0)),
    ]
    for request in requests:
        assert request.future is None

    _progress_until_completed(worker, requests)


def test_buffer_requests_future_without_python_future_is_none():
    worker, ep = _create_loopback_endpoint()

    requests = [
        ep.tag_recv_multi(ucx_api.UCXXTag(0)),
        ep.tag_send_multi((Array(bytearray(8)),), ucx_api.UCXXTag(0)),
    ]
    for request in requests:
        assert request.future is None

    _progress_until_completed(worker, requests)
