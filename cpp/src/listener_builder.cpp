/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <memory>
#include <string>
#include <utility>

#include <internal/constructors.h>
#include <ucxx/detail/builder_utils.h>
#include <ucxx/listener_builder.h>

namespace ucxx {

struct ListenerBuilder::Impl {
  std::shared_ptr<Worker> worker{nullptr};
  std::string host{};
  uint16_t port{0};
  ListenerConnectionCallbackUserFunction callback{nullptr};
  ListenerConnectionCallbackUserData callbackData{nullptr};

  Impl(std::shared_ptr<Worker> w,
       uint16_t p,
       ListenerConnectionCallbackUserFunction cb,
       ListenerConnectionCallbackUserData cbData)
    : worker(std::move(w)), port(p), callback(std::move(cb)), callbackData(std::move(cbData))
  {
  }
};

ListenerBuilder::ListenerBuilder(std::shared_ptr<Worker> worker,
                                 uint16_t port,
                                 ListenerConnectionCallbackUserFunction callback,
                                 ListenerConnectionCallbackUserData callbackData)
  : _impl(
      std::make_unique<Impl>(std::move(worker), port, std::move(callback), std::move(callbackData)))
{
}

UCXX_BUILDER_PIMPL_DEFAULTS(ListenerBuilder, Listener)

ListenerBuilder& ListenerBuilder::host(std::string host)
{
  _impl->host = std::move(host);
  return *this;
}

std::shared_ptr<Listener> ListenerBuilder::build()
{
  return detail::ConstructorFactory::createListener(
    _impl->worker, _impl->host, _impl->port, _impl->callback, _impl->callbackData);
}

}  // namespace ucxx
