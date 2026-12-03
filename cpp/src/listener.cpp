/**
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <tuple>
#include <utility>

#include <ucp/api/ucp.h>

#include <internal/constructors.h>
#include <ucxx/exception.h>
#include <ucxx/listener.h>

#include <ucxx/utils/callback_notifier.h>
#include <ucxx/utils/sockaddr.h>
#include <ucxx/utils/ucx.h>

namespace ucxx {

/**
 * @brief State passed to UCP as the connection handler argument.
 *
 * Holds everything `Listener::connCallback()` needs, so that it never accesses the
 * `ucxx::Listener` object:
 *
 * - Lifetime: if the UCP listener cannot be destroyed (see `Listener::close()`), this state
 *   is leaked together with the callback, its data and the worker instead of leaving UCP
 *   with a dangling pointer, and it rejects all connection requests delivered afterwards.
 * - Construction: UCP may deliver connection requests as soon as `ucp_listener_create()`
 *   started listening, before the constructor returns. They wait until
 *   `ConstructorFactory::createListener()` marks the listener `Ready`, or the constructor
 *   or destructor marks it `Failed`. The wait is bounded: until then only non-blocking
 *   steps run, which neither call user code nor wait for the worker to be progressed, and
 *   requests are only delivered by a thread progressing the worker, which is not the one
 *   constructing the listener. `constructionTimeout` is only a safety net.
 * - Locking: `mutex` is never held while destroying the UCP listener, waiting for the
 *   progress thread or calling the user callback, which may thus call `close()` or
 *   `reject()`.
 */
struct Listener::CallbackContext {
  /**
   * @brief Construction state of the owning `ucxx::Listener`.
   */
  enum class State {
    Constructing,  ///< Being constructed, connection requests wait for it to complete
    Ready,         ///< Fully constructed and owned by a `std::shared_ptr`
    Failed,        ///< Construction failed, connection requests are rejected
  };

  const void* owner{nullptr};        ///< The owning `ucxx::Listener`, for logging only
  std::atomic<bool> closing{false};  ///< Whether `close()` was called
  std::atomic<bool> closeTimedOut{false};  ///< Whether `close()` timed out destroying `handle`
  std::mutex mutex{};                ///< Protects all members below, except for the constant ones
  std::condition_variable stateChanged{};  ///< Notified when `state` changes
  State state{State::Constructing};        ///< Construction state of the owning listener
  std::weak_ptr<Listener> listener{};      ///< The owning listener, set when ready
  ucp_listener_h handle{nullptr};          ///< The UCP listener handle
  bool destroying{false};                  ///< Whether `handle` is being destroyed
  ListenerConnectionCallbackUserFunction callback{nullptr};  ///< User-defined callback
  ListenerConnectionCallbackUserData callbackData{nullptr};  ///< Data passed to `callback`
  std::shared_ptr<Worker> worker{nullptr};                   ///< Keeps the worker alive if leaked
  const uint64_t constructionTimeout{0};  ///< Safety-net timeout waiting for construction
  const std::function<void()> onConstructionWait{};  ///< Internal hook, for testing
  const std::function<void()> onCloseWait{};         ///< Internal hook, for testing

  CallbackContext(const void* owner,
                  ListenerConnectionCallbackUserFunction callback,
                  ListenerConnectionCallbackUserData callbackData,
                  const detail::ListenerInternalOptions& options)
    : owner(owner),
      callback(std::move(callback)),
      callbackData(std::move(callbackData)),
      constructionTimeout(options.constructionTimeout),
      onConstructionWait(options.onConstructionWait),
      onCloseWait(options.onCloseWait)
  {
  }

  /**
   * @brief Complete construction, releasing connection requests waiting for it.
   *
   * Has no effect if construction already completed or failed.
   *
   * @param[in] newState  the new state, either `State::Ready` or `State::Failed`.
   * @param[in] owner     the owning listener if `newState` is `State::Ready`.
   */
  void completeConstruction(State newState, std::weak_ptr<Listener> owner = {})
  {
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (state != State::Constructing) {
        return;
      }
      state    = newState;
      listener = std::move(owner);
    }
    stateChanged.notify_all();
  }

  ucp_listener_h getHandle()
  {
    std::lock_guard<std::mutex> lock(mutex);
    return handle;
  }

  void reject(ucp_conn_request_h connRequest)
  {
    // Do not hold `mutex` while rejecting (see `Listener::destroyHandle()`), UCP
    // keeps the listener alive until the listener callback this is called from returns.
    auto handle = getHandle();
    if (handle == nullptr) {
      ucxx_warn(
        "ucxx::Listener %p is closed, cannot reject connection request %p", owner, connRequest);
      return;
    }

    auto status = ucp_listener_reject(handle, connRequest);
    if (status != UCS_OK) {
      ucxx_warn("ucxx::Listener %p failed to reject connection request %p: %s",
                owner,
                connRequest,
                ucs_status_string(status));
    }
  }
};

Listener::Listener(std::shared_ptr<Worker> worker,
                   std::string host,
                   uint16_t port,
                   ListenerConnectionCallbackUserFunction callback,
                   ListenerConnectionCallbackUserData callbackData,
                   const detail::ListenerInternalOptions& options)
  : _closeTimeout(options.closeTimeout)
{
  if (worker == nullptr || worker->getHandle() == nullptr) {
    throw ucxx::Error("Worker not initialized");
  }
  if (!callback) {
    utils::ucsErrorThrow(UCS_ERR_INVALID_PARAM, "Listener callback must not be empty");
  }

  _callbackContext =
    std::make_unique<CallbackContext>(this, std::move(callback), std::move(callbackData), options);

  ucp_listener_params_t params = {
    .field_mask   = UCP_LISTENER_PARAM_FIELD_SOCK_ADDR | UCP_LISTENER_PARAM_FIELD_CONN_HANDLER,
    .conn_handler = {.cb = connCallback, .arg = _callbackContext.get()}};
  auto info               = ucxx::utils::get_addrinfo(host.empty() ? nullptr : host.c_str(), port);
  params.sockaddr.addr    = info->ai_addr;
  params.sockaddr.addrlen = info->ai_addrlen;

  // Connection requests may be delivered from now on, the steps until the listener is
  // ready must not block (see `CallbackContext`).
  ucp_listener_h handle{nullptr};
  utils::ucsErrorThrow(ucp_listener_create(worker->getHandle(), &params, &handle));
  {
    std::lock_guard<std::mutex> lock(_callbackContext->mutex);
    _callbackContext->handle = handle;
  }
  ucxx_trace("ucxx::Listener created: %p, UCP handle: %p", this, handle);
  setParent(worker);  // Required by `close()` if construction fails.

  try {
    ucp_listener_attr_t attr = {.field_mask = UCP_LISTENER_ATTR_FIELD_SOCKADDR};
    utils::ucsErrorThrow(ucp_listener_query(handle, &attr));

    char ipString[INET6_ADDRSTRLEN];
    char portString[INET6_ADDRSTRLEN];
    ucxx::utils::sockaddr_get_ip_port_str(&attr.sockaddr, ipString, portString, INET6_ADDRSTRLEN);

    _ip   = std::string(ipString);
    _port = static_cast<uint16_t>(atoi(portString));
  } catch (...) {
    // The destructor does not run if the constructor throws.
    closeOrLeak();
    throw;
  }
}

Listener::~Listener() { closeOrLeak(); }

void Listener::closeOrLeak()
{
  // Connection requests waiting for a construction that did not complete (e.g., if it
  // failed) are rejected, they must not block closing.
  _callbackContext->completeConstruction(CallbackContext::State::Failed);

  // Waiting again after a timeout would most likely time out too, delaying destruction.
  if (!_callbackContext->closeTimedOut.load()) {
    close();
  }

  if (!isClosed()) {
    // UCP may still call `connCallback()` with the callback context, which `close()` set
    // to closing, so it rejects connection requests. The UCP listener needs its worker.
    auto callbackContext    = _callbackContext.release();
    callbackContext->worker = std::static_pointer_cast<Worker>(_parent);
    ucxx_error(
      "ucxx::Listener %p could not destroy the UCP listener %p, leaking it and its "
      "callback context %p to prevent a use-after-free",
      this,
      callbackContext->getHandle(),
      callbackContext);
  }
}

void Listener::connCallback(ucp_conn_request_h connRequest, void* arg)
{
  auto callbackContext = reinterpret_cast<CallbackContext*>(arg);

  auto state = CallbackContext::State::Constructing;
  std::shared_ptr<Listener> listener{nullptr};
  ListenerConnectionCallbackUserFunction callback{nullptr};
  ListenerConnectionCallbackUserData callbackData{nullptr};
  {
    std::unique_lock<std::mutex> lock(callbackContext->mutex);
    if (callbackContext->state == CallbackContext::State::Constructing) {
      if (callbackContext->onConstructionWait) {
        lock.unlock();
        callbackContext->onConstructionWait();
        lock.lock();
      }
      callbackContext->stateChanged.wait_for(
        lock, std::chrono::nanoseconds(callbackContext->constructionTimeout), [callbackContext]() {
          return callbackContext->state != CallbackContext::State::Constructing;
        });
    }
    state = callbackContext->state;
    if (state == CallbackContext::State::Ready) {
      listener     = callbackContext->listener.lock();
      callback     = callbackContext->callback;
      callbackData = callbackContext->callbackData;
    }
  }

  const char* rejectReason = nullptr;
  if (state == CallbackContext::State::Constructing) {
    rejectReason = "timed out waiting for construction";
  } else if (state == CallbackContext::State::Failed) {
    rejectReason = "construction failed";
  } else if (callbackContext->closing.load()) {
    rejectReason = "is closing";
  } else if (listener == nullptr) {
    rejectReason = "is being destroyed";
  }
  if (rejectReason != nullptr) {
    if (state == CallbackContext::State::Constructing) {
      ucxx_error("ucxx::Listener %p %s, rejecting connection request %p",
                 callbackContext->owner,
                 rejectReason,
                 connRequest);
    } else {
      ucxx_debug("ucxx::Listener %p %s, rejecting connection request %p",
                 callbackContext->owner,
                 rejectReason,
                 connRequest);
    }
    callbackContext->reject(connRequest);
    return;
  }

  // `listener` may be the last reference, `callbackContext` must not be used afterwards.
  // Exceptions must not propagate into UCP. The request is not rejected: the callback may
  // have accepted or rejected it already, and UCP owns it once creating an endpoint from
  // it was attempted, even if that failed.
  const void* owner = callbackContext->owner;
  try {
    callback(std::move(listener), connRequest, std::move(callbackData));
  } catch (const std::exception& e) {
    ucxx_error("ucxx::Listener %p connection callback threw for connection request %p: %s",
               owner,
               connRequest,
               e.what());
  } catch (...) {
    ucxx_error(
      "ucxx::Listener %p connection callback threw for connection request %p", owner, connRequest);
  }
}

void Listener::destroyHandle()
{
  ucp_listener_h handle{nullptr};
  {
    std::lock_guard<std::mutex> lock(_callbackContext->mutex);
    if (_callbackContext->handle == nullptr || _callbackContext->destroying) {
      return;
    }
    _callbackContext->destroying = true;
    handle                       = _callbackContext->handle;
  }

  // `mutex` must not be held while destroying. Without a progress thread, another
  // thread may be progressing the multi-threaded UCP worker, holding the worker's async
  // lock that `ucp_listener_destroy()` waits for, and a listener callback executing in that
  // progress call may need `mutex` (e.g., via `getHandle()` or `reject()`). UCP
  // keeps the listener valid for such a callback until `ucp_listener_destroy()` acquires
  // the lock.
  ucp_listener_destroy(handle);
  ucxx_trace("ucxx::Listener closed: %p, UCP handle: %p", this, handle);

  // The callback cannot be called anymore, release it and its data, which may own endpoints
  // created from this listener, once `mutex` is unlocked (deleters may need other locks).
  ListenerConnectionCallbackUserFunction callback{nullptr};
  ListenerConnectionCallbackUserData callbackData{nullptr};
  std::lock_guard<std::mutex> lock(_callbackContext->mutex);
  _callbackContext->handle = nullptr;
  std::swap(callback, _callbackContext->callback);
  std::swap(callbackData, _callbackContext->callbackData);
}

void Listener::close()
{
  // Reject connection requests delivered from now on, without calling the user callback.
  _callbackContext->closing.store(true);

  if (isClosed()) {
    return;
  }

  auto worker = std::static_pointer_cast<Worker>(_parent);

  if (worker->isProgressThreadRunning()) {
    // Every caller waits for the handle to be destroyed. `registerGenericPre` executes the
    // callback immediately if called from the progress thread (e.g., from within the
    // listener callback), so the progress thread never waits for itself. The handle
    // remains valid until destroyed, so that a listener callback that is executing
    // concurrently can still use it, therefore `mutex` must not be held while
    // waiting. If the wait times out the callback is canceled and guaranteed never to
    // execute (rapidsai/ucxx#815), which is the only reason capturing `this` is safe: the
    // destructor may leak the UCP listener and free this object right after a timeout.
    if (_callbackContext->onCloseWait) {
      _callbackContext->onCloseWait();
    }
    if (!worker->registerGenericPre([this]() { destroyHandle(); }, _closeTimeout)) {
      _callbackContext->closeTimedOut.store(true);
      ucxx_error(
        "ucxx::Listener %p timed out waiting for the progress thread to destroy the UCP "
        "listener %p",
        this,
        getHandle());
      return;
    }
    std::ignore = worker->registerGenericPost([]() {}, _closeTimeout);
  } else {
    destroyHandle();
  }
}

void Listener::reject(ucp_conn_request_h connRequest) { _callbackContext->reject(connRequest); }

bool Listener::isClosed() { return _callbackContext->getHandle() == nullptr; }

namespace detail {

std::shared_ptr<Listener> ConstructorFactory::createListener(
  std::shared_ptr<Worker> worker,
  std::string host,
  uint16_t port,
  ListenerConnectionCallbackUserFunction callback,
  ListenerConnectionCallbackUserData callbackData)
{
  return createListener(std::move(worker),
                        std::move(host),
                        port,
                        std::move(callback),
                        std::move(callbackData),
                        ListenerInternalOptions{});
}

std::shared_ptr<Listener> ConstructorFactory::createListener(
  std::shared_ptr<Worker> worker,
  std::string host,
  uint16_t port,
  ListenerConnectionCallbackUserFunction callback,
  ListenerConnectionCallbackUserData callbackData,
  const ListenerInternalOptions& options)
{
  // Every `ucxx::Listener` is created here, it is ready once owned by a `std::shared_ptr`.
  auto listener = std::shared_ptr<Listener>(new Listener(std::move(worker),
                                                         std::move(host),
                                                         port,
                                                         std::move(callback),
                                                         std::move(callbackData),
                                                         options));
  if (options.beforeReady) {
    options.beforeReady(listener);
  }
  listener->_callbackContext->completeConstruction(Listener::CallbackContext::State::Ready,
                                                   listener);
  return listener;
}

}  // namespace detail

EndpointBuilder Listener::endpointBuilder(ucp_conn_request_h connRequest)
{
  return EndpointBuilder(std::static_pointer_cast<Listener>(shared_from_this()), connRequest);
}

ucp_listener_h Listener::getHandle() { return _callbackContext->getHandle(); }

uint16_t Listener::getPort() { return _port; }

std::string Listener::getIp() { return _ip; }

}  // namespace ucxx
