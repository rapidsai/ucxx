/**
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <ucxx/api.h>

#include "include/utils.h"

namespace {

class EndpointTest : public ::testing::Test {
 protected:
  std::shared_ptr<ucxx::Context> _context{
    ucxx::contextBuilder(ucxx::Context::defaultFeatureFlags).build()};
  std::shared_ptr<ucxx::Context> _remoteContext{
    ucxx::contextBuilder(ucxx::Context::defaultFeatureFlags).build()};
  std::shared_ptr<ucxx::Worker> _worker{nullptr};
  std::shared_ptr<ucxx::Worker> _remoteWorker{nullptr};

  virtual void SetUp()
  {
    _worker       = _context->workerBuilder().build();
    _remoteWorker = _remoteContext->workerBuilder().build();
  }
};

TEST_F(EndpointTest, HandleIsValid)
{
  auto ep = _worker->endpointBuilder(_worker->addressBuilder().build()).build();
  _worker->progress();

  ASSERT_TRUE(ep->getHandle() != nullptr);
}

TEST_F(EndpointTest, IsAlive)
{
  GTEST_SKIP()
    << "Connecting to worker via its UCX address doesn't seem to call endpoint error handler";
  auto ep = _worker->endpointBuilder(_remoteWorker->addressBuilder().build()).build();
  _worker->progress();
  _remoteWorker->progress();

  ASSERT_TRUE(ep->isAlive());

  std::vector<int> buf{123};
  std::shared_ptr<ucxx::Request> send_req =
    ep->tagSendBuilder(buf.data(), buf.size() * sizeof(int), ucxx::Tag{0}).build();
  while (!send_req->isCompleted()) {
    _worker->progress();
  }

  _remoteWorker  = nullptr;
  _remoteContext = nullptr;
  _worker->progress();
  ASSERT_FALSE(ep->isAlive());
}

TEST(AddressTest, EmptyAddressRejected)
{
  EXPECT_THROW(std::ignore = ucxx::AddressBuilder("").build(), std::invalid_argument);
}

/**
 * Run `f` on a separate thread and wait at most `timeout` for it to finish.
 *
 * A deadlocked thread cannot be recovered, so the test binary is aborted if `f` does not
 * finish in time instead of hanging the whole test run.
 */
void runWithDeadlockTimeout(std::function<void()> f,
                            std::chrono::milliseconds timeout = std::chrono::seconds(30))
{
  auto finished = std::make_shared<std::promise<void>>();
  auto future   = finished->get_future();
  std::thread([f = std::move(f), finished]() {
    try {
      f();
      finished->set_value();
    } catch (...) {
      finished->set_exception(std::current_exception());
    }
  }).detach();

  if (future.wait_for(timeout) != std::future_status::ready) {
    std::cerr << "Operation did not complete within " << timeout.count()
              << "ms, assuming deadlock and aborting" << std::endl;
    std::abort();
  }
  future.get();
}

/**
 * Connects a client endpoint to a server endpoint created by a listener on the same worker,
 * both with endpoint error handling enabled. The worker is progressed by the test itself.
 */
class EndpointCloseTest : public ::testing::Test {
 protected:
  std::shared_ptr<ucxx::Context> _context{
    ucxx::contextBuilder(ucxx::Context::defaultFeatureFlags).build()};
  std::shared_ptr<ucxx::Worker> _worker{nullptr};
  std::shared_ptr<ucxx::Listener> _listener{nullptr};
  std::shared_ptr<ucxx::Endpoint> _serverEndpoint{nullptr};
  std::shared_ptr<ucxx::Endpoint> _clientEndpoint{nullptr};

  static void listenerCallback(std::shared_ptr<ucxx::Listener> listener,
                               ucp_conn_request_h connRequest,
                               std::shared_ptr<void> arg)
  {
    auto test             = static_cast<EndpointCloseTest*>(arg.get());
    test->_serverEndpoint = listener->endpointBuilder(connRequest).build();
  }

  void SetUp() override
  {
    _worker = _context->workerBuilder().build();
    // Non-owning callback data: the test owns the listener.
    _listener =
      _worker
        ->listenerBuilder(0, listenerCallback, std::shared_ptr<void>(std::shared_ptr<void>{}, this))
        .build();
    _clientEndpoint = _worker->endpointBuilder("127.0.0.1", _listener->getPort()).build();
    ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5), [this]() {
      _worker->progress();
      return _serverEndpoint != nullptr;
    }));
  }

  void TearDown() override
  {
    _clientEndpoint = nullptr;
    _serverEndpoint = nullptr;
    _listener       = nullptr;
  }

  // Close the client and progress until the server's error callback has run.
  void closeClientAndWaitForServerError()
  {
    _clientEndpoint->closeBlocking();
    ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5), [this]() {
      _worker->progress();
      return !_serverEndpoint->isAlive();
    }));
  }
};

TEST_F(EndpointCloseTest, CloseCallbackCanCloseAndRemoveItselfOnPeerError)
{
  auto called   = std::make_shared<std::atomic<bool>>(false);
  auto endpoint = _serverEndpoint.get();
  // Mimics the Python `ep.set_close_callback(lambda: ep.abort())`.
  endpoint->setCloseCallback(
    [endpoint](ucs_status_t, ucxx::EndpointCloseCallbackUserData data) {
      endpoint->closeBlocking();
      endpoint->setCloseCallback(nullptr, nullptr);
      *std::static_pointer_cast<std::atomic<bool>>(data) = true;
    },
    called);

  runWithDeadlockTimeout([this]() { closeClientAndWaitForServerError(); });

  EXPECT_TRUE(*called);
}

TEST_F(EndpointCloseTest, CloseCallbackCanRemoveItselfOnCloseBlocking)
{
  auto called   = std::make_shared<std::atomic<bool>>(false);
  auto endpoint = _clientEndpoint.get();
  endpoint->setCloseCallback(
    [endpoint](ucs_status_t, ucxx::EndpointCloseCallbackUserData data) {
      endpoint->setCloseCallback(nullptr, nullptr);
      *std::static_pointer_cast<std::atomic<bool>>(data) = true;
    },
    called);

  runWithDeadlockTimeout([endpoint]() { endpoint->closeBlocking(); });

  EXPECT_TRUE(*called);
}

TEST_F(EndpointCloseTest, CloseCallbackCanRemoveItselfOnNonBlockingClose)
{
  auto called   = std::make_shared<std::atomic<bool>>(false);
  auto endpoint = _clientEndpoint.get();
  endpoint->setCloseCallback(
    [endpoint](ucs_status_t, ucxx::EndpointCloseCallbackUserData data) {
      endpoint->setCloseCallback(nullptr, nullptr);
      *std::static_pointer_cast<std::atomic<bool>>(data) = true;
    },
    called);

  runWithDeadlockTimeout([this, endpoint]() {
    auto closeRequest = endpoint->closeBuilder().build();
    ASSERT_NE(closeRequest, nullptr);
    ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5), [this, &closeRequest]() {
      _worker->progress();
      return closeRequest->isCompleted();
    }));
  });

  EXPECT_TRUE(*called);
}

TEST_F(EndpointCloseTest, RemoveCloseCallbackWaitsForRunningCallback)
{
  struct CallbackState {
    std::promise<void> started{};
    std::atomic<bool> finished{false};
  };
  auto state = std::make_shared<CallbackState>();
  _clientEndpoint->setCloseCallback(
    [](ucs_status_t, ucxx::EndpointCloseCallbackUserData data) {
      auto state = std::static_pointer_cast<CallbackState>(data);
      state->started.set_value();
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      state->finished = true;
    },
    state);

  auto startedFuture = state->started.get_future();
  auto endpoint      = _clientEndpoint;
  std::thread closeThread([endpoint]() { endpoint->closeBlocking(); });

  startedFuture.wait();
  _clientEndpoint->setCloseCallback(nullptr, nullptr);
  EXPECT_TRUE(state->finished);

  closeThread.join();
}

TEST_F(EndpointCloseTest, CloseBlockingAfterPeerErrorClosesUcpEndpoint)
{
  closeClientAndWaitForServerError();

  _serverEndpoint->closeBlocking();

  // The UCP endpoint is released only by `ucp_ep_close_nbx()`.
  EXPECT_EQ(_serverEndpoint->getHandle(), nullptr);
}

TEST_F(EndpointCloseTest, NonBlockingCloseAfterPeerErrorClosesUcpEndpoint)
{
  closeClientAndWaitForServerError();

  auto closeRequest = _serverEndpoint->closeBuilder().build();
  ASSERT_NE(closeRequest, nullptr);
  ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5), [this, &closeRequest]() {
    _worker->progress();
    return closeRequest->isCompleted();
  }));
  EXPECT_EQ(_serverEndpoint->getHandle(), nullptr);
}

TEST_F(EndpointCloseTest, DestroyAfterPeerErrorClosesUcpEndpoint)
{
  bool clientClosed = false;
  _clientEndpoint->setCloseCallback(
    [&clientClosed](ucs_status_t, ucxx::EndpointCloseCallbackUserData) { clientClosed = true; },
    nullptr);

  // Error on the client is caused by closing the server.
  _serverEndpoint->closeBlocking();
  ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5), [this]() {
    _worker->progress();
    return !_clientEndpoint->isAlive();
  }));
  ASSERT_TRUE(clientClosed);

  // `~Endpoint()` must close the errored UCP endpoint, a regression would leak it and
  // only be visible with a leak checker.
  _clientEndpoint = nullptr;
}

TEST_F(EndpointCloseTest, NonBlockingCloseClearsHandle)
{
  auto closeRequest = _clientEndpoint->closeBuilder().build();
  ASSERT_NE(closeRequest, nullptr);
  ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5), [this, &closeRequest]() {
    _worker->progress();
    return closeRequest->isCompleted();
  }));

  ASSERT_EQ(_clientEndpoint->getHandle(), nullptr);
  std::vector<int> buffer{123};
  EXPECT_THROW(
    std::ignore =
      _clientEndpoint->tagSendBuilder(buffer.data(), buffer.size() * sizeof(int), ucxx::Tag{0})
        .build(),
    ucxx::Error);
}

TEST_F(EndpointCloseTest, LocalCloseBeforePeerError)
{
  // The client closes first, its error callback never runs: its error callback context
  // must be released when the UCP endpoint closes, a regression would only be visible
  // with a leak checker.
  _clientEndpoint->closeBlocking();
  ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5), [this]() {
    _worker->progress();
    return !_serverEndpoint->isAlive();
  }));
  EXPECT_EQ(_clientEndpoint->getHandle(), nullptr);
}

TEST(EndpointCreateTest, InvalidWorkerAddressThrows)
{
  auto context = ucxx::contextBuilder(ucxx::Context::defaultFeatureFlags).build();
  auto worker  = context->workerBuilder().build();
  auto address = ucxx::AddressBuilder(std::string(64, '\0')).build();

  // The error callback context allocated for `ucp_ep_create()` must be released when it
  // fails, a regression would only be visible with a leak checker.
  EXPECT_THROW(std::ignore = worker->endpointBuilder(address).endpointErrorHandling(true).build(),
               ucxx::Error);
}

TEST(EndpointCloseProgressThreadTest, CloseRequestCanceledBeforeSubmissionStillCloses)
{
  auto context = ucxx::contextBuilder(ucxx::Context::defaultFeatureFlags).build();
  auto worker  = context->workerBuilder().delayedSubmission(true).build();
  // The listener callback runs on the progress thread, publish the endpoint through a
  // promise to synchronize with the test thread.
  std::promise<std::shared_ptr<ucxx::Endpoint>> serverEndpointPromise;
  auto serverEndpointFuture = serverEndpointPromise.get_future();
  auto listener =
    worker
      ->listenerBuilder(
        0,
        [](std::shared_ptr<ucxx::Listener> listener,
           ucp_conn_request_h connRequest,
           std::shared_ptr<void> arg) {
          static_cast<std::promise<std::shared_ptr<ucxx::Endpoint>>*>(arg.get())->set_value(
            listener->endpointBuilder(connRequest).build());
        },
        std::shared_ptr<void>(std::shared_ptr<void>{}, &serverEndpointPromise))
      .build();
  worker->startProgressThread(true);

  auto clientEndpoint = worker->endpointBuilder("127.0.0.1", listener->getPort()).build();
  ASSERT_EQ(serverEndpointFuture.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  auto serverEndpoint = serverEndpointFuture.get();
  ASSERT_NE(serverEndpoint, nullptr);

  // Block the progress thread so the close request is canceled before its delayed
  // submission runs.
  std::promise<void> progressThreadBlocked;
  std::promise<void> releaseProgressThread;
  auto releaseProgressThreadFuture = releaseProgressThread.get_future();
  std::thread blockProgressThread(
    [&worker, &progressThreadBlocked, &releaseProgressThreadFuture]() {
      std::ignore = worker->registerGenericPre(
        [&progressThreadBlocked, &releaseProgressThreadFuture]() {
          progressThreadBlocked.set_value();
          releaseProgressThreadFuture.wait();
        },
        0);
    });
  progressThreadBlocked.get_future().wait();

  auto closeRequest = clientEndpoint->closeBuilder().build();
  ASSERT_NE(closeRequest, nullptr);
  closeRequest->cancel();

  releaseProgressThread.set_value();
  blockProgressThread.join();

  ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5),
                              [&closeRequest]() { return closeRequest->isCompleted(); }));
  EXPECT_EQ(closeRequest->getStatus(), UCS_OK);
  EXPECT_EQ(clientEndpoint->getHandle(), nullptr);

  clientEndpoint = nullptr;
  serverEndpoint = nullptr;
  listener       = nullptr;
  worker->stopProgressThread();
}

TEST_F(EndpointTest, ForceCloseRequestDoesNotWaitForPeer)
{
  std::shared_ptr<ucxx::Endpoint> serverEndpoint{nullptr};
  auto listener = _remoteWorker
                    ->listenerBuilder(
                      0,
                      [](std::shared_ptr<ucxx::Listener> listener,
                         ucp_conn_request_h connRequest,
                         std::shared_ptr<void> arg) {
                        *static_cast<std::shared_ptr<ucxx::Endpoint>*>(arg.get()) =
                          listener->endpointBuilder(connRequest).build();
                      },
                      std::shared_ptr<void>(std::shared_ptr<void>{}, &serverEndpoint))
                    .build();
  auto endpoint = _worker->endpointBuilder("127.0.0.1", listener->getPort()).build();
  ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5), [this, &serverEndpoint]() {
    _worker->progress();
    _remoteWorker->progress();
    return serverEndpoint != nullptr;
  }));
  std::vector<int> sendBuffer{123};
  std::vector<int> recvBuffer(1);
  std::vector<std::shared_ptr<ucxx::Request>> requests{
    endpoint->tagSendBuilder(sendBuffer.data(), sendBuffer.size() * sizeof(int), ucxx::Tag{0})
      .build(),
    serverEndpoint
      ->tagRecvBuilder(
        recvBuffer.data(), recvBuffer.size() * sizeof(int), ucxx::Tag{0}, ucxx::TagMaskFull)
      .build()};
  ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5), [this, &requests]() {
    _worker->progress();
    _remoteWorker->progress();
    return requests[0]->isCompleted() && requests[1]->isCompleted();
  }));

  // The peer is not progressed anymore: a flush-mode close waits for its disconnect, a
  // forced close completes without it, showing `UCP_EP_CLOSE_FLAG_FORCE` reached UCP.
  auto closeRequest =
    ucxx::requestEndpointCloseBuilder(endpoint, ucxx::data::EndpointClose(true)).build();
  ASSERT_NE(closeRequest, nullptr);
  EXPECT_TRUE(loopWithTimeout(std::chrono::seconds(2), [this, &closeRequest]() {
    _worker->progress();
    return closeRequest->isCompleted();
  }));
  EXPECT_EQ(closeRequest->getStatus(), UCS_OK);
  EXPECT_EQ(endpoint->getHandle(), nullptr);

  // Let the peer complete its side before tearing down.
  std::ignore = loopWithTimeout(std::chrono::seconds(5), [this, &closeRequest]() {
    _worker->progress();
    _remoteWorker->progress();
    return closeRequest->isCompleted();
  });
}

TEST_F(EndpointTest, ForceCloseRequestWithoutErrorHandlingFlushes)
{
  auto endpoint = _worker->endpointBuilder(_worker->addressBuilder().build())
                    .endpointErrorHandling(false)
                    .build();

  // UCP rejects a forced close of an endpoint without error handling, the close must
  // fall back to flush mode and close the endpoint.
  auto closeRequest =
    ucxx::requestEndpointCloseBuilder(endpoint, ucxx::data::EndpointClose(true)).build();
  ASSERT_NE(closeRequest, nullptr);
  ASSERT_TRUE(loopWithTimeout(std::chrono::seconds(5), [this, &closeRequest]() {
    _worker->progress();
    return closeRequest->isCompleted();
  }));
  EXPECT_EQ(closeRequest->getStatus(), UCS_OK);
  EXPECT_EQ(endpoint->getHandle(), nullptr);
}

}  // namespace
