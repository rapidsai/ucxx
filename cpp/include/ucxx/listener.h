/**
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>

#include <ucp/api/ucp.h>

#include <ucxx/component.h>
#include <ucxx/endpoint_builder.h>
#include <ucxx/listener_builder.h>
#include <ucxx/typedefs.h>
#include <ucxx/worker.h>

namespace ucxx {

class Listener;

namespace detail {
struct ListenerInternalOptions;
}  // namespace detail

/**
 * @brief Component encapsulating a UCP listener.
 *
 * The UCP layer provides a handle to access listeners in form of `ucp_listener_h` object,
 * this class encapsulates that object and provides methods to simplify its handling.
 */
class Listener : public Component {
 private:
  struct CallbackContext;  ///< State passed to UCP, defined and documented in `listener.cpp`
  std::unique_ptr<CallbackContext> _callbackContext{nullptr};  ///< Owned unless leaked
  uint64_t _closeTimeout{0};  ///< Time in nanoseconds `close()` waits for the progress thread
  std::string _ip{};          ///< The IP address to which the listener is bound to
  uint16_t _port{0};          ///< The port to which the listener is bound to

  /**
   * @brief Private constructor of `ucxx::Listener`.
   *
   * This is the internal implementation of `ucxx::Listener` constructor, made private not
   * to be called directly.
   *
   * Instead the user should use one of the following:
   *
   * - `ucxx::Worker::listenerBuilder()`
   * - `ucxx::ListenerBuilder`
   *
   *
   * @param[in] worker        the worker from which to create the listener.
   * @param[in] host          the hostname or IP address which the listener should be
   *                          bound to, an empty string binds to all interfaces
   *                          (wildcard).
   * @param[in] port          the port which the listener should be bound to.
   * @param[in] callback      user-defined callback to be executed on incoming client
   *                          connections, must not be empty.
   * @param[in] callbackData  data to be passed to the callback.
   * @param[in] options       internal options, e.g., the time in nanoseconds `close()`
   *                          waits for the progress thread to destroy the UCP listener.
   */
  Listener(std::shared_ptr<Worker> worker,
           std::string host,
           uint16_t port,
           ListenerConnectionCallbackUserFunction callback,
           ListenerConnectionCallbackUserData callbackData,
           const detail::ListenerInternalOptions& options);

  /**
   * @brief Connection handler registered with UCP.
   *
   * Wait for construction to complete, then call the user-defined callback with the
   * listener, or reject the connection request if construction failed, the listener is
   * closing or being destroyed.
   *
   * @param[in] connRequest handle to the connection request.
   * @param[in] arg         pointer to the `CallbackContext` of the `ucxx::Listener`.
   */
  static void connCallback(ucp_conn_request_h connRequest, void* arg);

  /**
   * @brief Destroy the underlying `ucp_listener_h`, if not yet destroyed.
   */
  void destroyHandle();

  /**
   * @brief Close the listener, leaking `_callbackContext` if the UCP listener could not be
   * destroyed.
   *
   * Does not wait again if a previous `close()` timed out, leaking immediately instead.
   */
  void closeOrLeak();

 public:
  Listener()                           = delete;
  Listener(const Listener&)            = delete;
  Listener& operator=(Listener const&) = delete;
  Listener(Listener&& o)               = delete;
  Listener& operator=(Listener&& o)    = delete;

  ~Listener();

  // Allow internal construction without exposing factory functions.
  friend class detail::ConstructorFactory;

  /**
   * @brief Create a builder for an endpoint from a connection request.
   *
   * Calling this method only creates the builder. Finalizing it with `.build()` or
   * implicit conversion creates the endpoint from this listener.
   *
   * @param[in] connRequest handle to connection request delivered by a listener callback.
   * @returns Builder to configure optional endpoint parameters.
   */
  [[nodiscard]] EndpointBuilder endpointBuilder(ucp_conn_request_h connRequest);

  /**
   * @brief Close the listener, destroying the underlying `ucp_listener_h`.
   *
   * Stop accepting new connections by destroying the underlying UCP listener. Once this
   * method returns, the listener callback is not called anymore, including for
   * connection requests that were already received but not yet delivered, and it is
   * thus safe to release any resources referenced by the callback data. The callback and
   * its data are released once the UCP listener is destroyed, possibly on the progress
   * thread, a callback that is already executing keeps its own copy. Endpoints previously created
   * from this listener remain valid and may continue to keep this object alive.
   * Connection requests that are delivered after `close()` was called are rejected without
   * calling the listener callback, a listener callback that was already executing may
   * still use the listener, e.g., to create an endpoint from its connection request.
   *
   * This method is idempotent and is called by the destructor, unless a previous call
   * timed out (see below).
   *
   * When the worker progress thread is running, this method may be called from any
   * thread, and every call returns only after the UCP listener was destroyed, unless the
   * timeout described below expires. Called from the progress thread, the UCP listener
   * is destroyed immediately. Called from any other thread, it blocks until the progress
   * thread has destroyed the UCP listener, so the caller must not hold resources the
   * progress thread may need to make progress (e.g., the Python GIL).
   *
   * Without a progress thread, the UCP listener is destroyed on the calling thread, and
   * calling this method from the thread that progresses the worker is recommended. If
   * called from another thread while the worker is being progressed, it blocks until the
   * ongoing progress call returns, a listener callback executing in it may still use the
   * listener meanwhile. If another thread is already destroying the UCP listener, this
   * call returns without waiting for it to complete: connection requests delivered
   * afterwards are still rejected without calling the listener callback, but a listener
   * callback that was already executing may not have returned yet.
   *
   * Calling this method from within this listener's own callback is supported in all
   * progress modes. Calling it from within any other callback executed during worker
   * progress (e.g., endpoint or request callbacks) is not supported, and the same applies
   * to releasing the last reference to the listener there, since the destructor calls
   * this method.
   *
   * If the progress thread does not destroy the UCP listener within 10 seconds an error
   * is logged and `isClosed()` remains `false`. Connection requests delivered afterwards
   * are still rejected, and calling this method again retries destroying the UCP
   * listener. The destructor calls this method only if no previous call timed out. If the
   * UCP listener is still not destroyed then, the destructor logs an error and leaks it
   * together with a small internal state, the callback, its data and the worker, so that
   * connection requests delivered afterwards are still rejected instead of accessing the
   * destroyed object.
   *
   * @code{.cpp}
   * // listener is `std::shared_ptr<ucxx::Listener>`
   * listener->close();
   * assert(listener->isClosed());
   * @endcode
   */
  void close();

  /**
   * @brief Reject a connection request.
   *
   * Reject a connection request delivered to the listener callback, the client is
   * notified the connection was rejected. Must be called before the listener is closed,
   * for example from the listener callback.
   *
   * @param[in] connRequest handle to connection request delivered by a listener callback.
   */
  void reject(ucp_conn_request_h connRequest);

  /**
   * @brief Check whether the listener has been closed.
   *
   * @returns `true` if the underlying `ucp_listener_h` was destroyed by `close()`,
   *          `false` otherwise.
   */
  [[nodiscard]] bool isClosed();

  /**
   * @brief Get the underlying `ucp_listener_h` handle.
   *
   * Lifetime of the `ucp_listener_h` handle is managed by the `ucxx::Listener` object and
   * its ownership is non-transferrable. Once the `ucxx::Listener` is destroyed the handle
   * is not valid anymore, it is the user's responsibility to ensure the owner's lifetime
   * while using the handle. After `close()` is called, `nullptr` is returned.
   *
   * @code{.cpp}
   * // listener is `std::shared_ptr<ucxx::Listener>`
   * ucp_listener_h listenerHandle = listener->getHandle();
   * @endcode
   *
   * @returns The underlying `ucp_listener_h` handle.
   */
  [[nodiscard]] ucp_listener_h getHandle();

  /**
   * @brief Get the port to which the listener is bound to.
   *
   * Get the port to which the listener is bound to.
   *
   * @returns the port to which the listener is bound to.
   */
  [[nodiscard]] uint16_t getPort();

  /**
   * @brief Get the IP address to which the listener is bound to.
   *
   * Get the IP address to which the listener is bound to.
   *
   * @returns the IP address to which the listener is bound to.
   */
  [[nodiscard]] std::string getIp();
};

}  // namespace ucxx
