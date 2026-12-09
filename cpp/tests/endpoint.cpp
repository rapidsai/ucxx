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

}  // namespace
