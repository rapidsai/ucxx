# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import weakref

import pytest

import ucxx._lib.libucxx as ucx_api


def test_listener_ip_port():
    ctx = ucx_api.UCXContext()
    worker = ucx_api.UCXWorker(ctx)

    def _listener_handler(conn_request):
        pass

    listener = ucx_api.UCXListener.create(
        worker=worker, port=0, cb_func=_listener_handler
    )

    assert isinstance(listener.ip, str) and listener.ip
    assert (
        isinstance(listener.port, int) and listener.port >= 0 and listener.port <= 65535
    )


def test_listener_close():
    ctx = ucx_api.UCXContext()
    worker = ucx_api.UCXWorker(ctx)

    def _listener_handler(conn_request):
        pass

    listener = ucx_api.UCXListener.create(
        worker=worker, port=0, cb_func=_listener_handler
    )
    port = listener.port

    assert not listener.closed
    listener.close()
    assert listener.closed
    assert listener.port == port

    # Closing is idempotent
    listener.close()
    assert listener.closed


@pytest.mark.parametrize("explicit_close", [True, False])
def test_listener_callback_data_released(explicit_close):
    """Closing or releasing the listener releases the callback arguments.

    The server endpoint keeps the C++ listener alive, the callback arguments must
    nevertheless be released when the listener is closed or the Python listener
    released.
    """
    ctx = ucx_api.UCXContext(feature_flags=(ucx_api.Feature.TAG,))
    worker = ucx_api.UCXWorker(ctx)
    server_endpoints = []

    class CallbackArg:
        pass

    cb_arg = CallbackArg()
    cb_arg_ref = weakref.ref(cb_arg)

    def _listener_handler(server_endpoint, cb_arg):
        server_endpoints.append(server_endpoint)

    listener = ucx_api.UCXListener.create(
        worker=worker,
        port=0,
        cb_func=_listener_handler,
        cb_args=(cb_arg,),
        deliver_endpoint=True,
    )
    del cb_arg

    client = ucx_api.UCXEndpoint.create(
        worker, "127.0.0.1", listener.port, endpoint_error_handling=True
    )
    while not server_endpoints:
        worker.progress()

    assert cb_arg_ref() is not None

    if explicit_close:
        listener.close()
        assert listener.closed
    else:
        del listener

    assert cb_arg_ref() is None

    del client
    server_endpoints.clear()
