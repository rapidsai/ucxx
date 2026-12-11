/**
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <internal/constructors.h>
#include <ucxx/buffer.h>
#include <ucxx/endpoint.h>
#include <ucxx/exception.h>
#include <ucxx/header.h>
#include <ucxx/request_data.h>
#include <ucxx/request_tag_multi.h>
#include <ucxx/utils/ucx.h>
#include <ucxx/worker.h>

namespace ucxx {

typedef std::pair<Tag, TagMask> TagPair;

BufferRequest::BufferRequest() { ucxx_trace_req("ucxx::BufferRequest created: %p", this); }

BufferRequest::~BufferRequest() { ucxx_trace_req("ucxx::BufferRequest destroyed: %p", this); }

RequestTagMulti::RequestTagMulti(
  std::shared_ptr<Endpoint> endpoint,
  const std::variant<data::TagMultiSend, data::TagMultiReceive> requestData,
  std::string operationName,
  const bool enablePythonFuture)
  : Request(
      endpoint, data::getRequestData(requestData), std::move(operationName), enablePythonFuture)
{
  auto worker = endpoint->getWorker();
  if (enablePythonFuture) {
    _future = worker->getFuture();
  }
}

RequestTagMulti::~RequestTagMulti()
{
  for (auto& br : _bufferRequests) {
    const auto& ptr = br->request.get();
    if (ptr != nullptr) {
      ucxx_trace_req_f(_ownerString.c_str(),
                       this,
                       _request,
                       _operationName.c_str(),
                       "destroying BufferRequest: %p",
                       br->request.get());
    }

    /**
     * FIXME: The `BufferRequest`s destructor should be doing this, but it seems a
     * reference to the object is lingering and thus it never gets destroyed. This
     * causes a chain effect that prevents `Worker` and `Context` from being destroyed
     * as well. It seems the default destructor fails only for frames, headers seem
     * to be destroyed as expected.
     */
    br->request = nullptr;
  }
}

std::shared_ptr<RequestTagMulti> detail::ConstructorFactory::createRequestTagMulti(
  std::shared_ptr<Endpoint> endpoint,
  const std::variant<data::TagMultiSend, data::TagMultiReceive> requestData,
  const bool enablePythonFuture)
{
  std::shared_ptr<RequestTagMulti> req =
    std::visit(data::dispatch{
                 [&endpoint, &enablePythonFuture](data::TagMultiSend tagMultiSend) {
                   auto req = std::shared_ptr<RequestTagMulti>(new RequestTagMulti(
                     endpoint, tagMultiSend, std::move("tagMultiSend"), enablePythonFuture));
                   req->send();
                   return req;
                 },
                 [&endpoint, &enablePythonFuture](data::TagMultiReceive tagMultiReceive) {
                   auto req = std::shared_ptr<RequestTagMulti>(new RequestTagMulti(
                     endpoint, tagMultiReceive, std::move("tagMultiRecv"), enablePythonFuture));
                   req->recvHeader();
                   return req;
                 },
               },
               requestData);

  return req;
}

static TagPair checkAndGetTagPair(const data::RequestData& requestData, std::string methodName)
{
  return std::visit(
    data::dispatch{
      [](data::TagMultiReceive tagMultiReceive) {
        return TagPair{tagMultiReceive._tag, tagMultiReceive._tagMask};
      },
      [&methodName](auto) -> TagPair {
        throw std::runtime_error(methodName + "() can only be called by a receive request.");
      },
    },
    requestData);
}

void RequestTagMulti::recvFrames()
{
  auto tagPair = checkAndGetTagPair(_requestData, std::move("recvFrames"));

  std::vector<Header> headers;

  ucxx_trace_req_f(_ownerString.c_str(),
                   this,
                   _request,
                   _operationName.c_str(),
                   "recvFrames, tag: 0x%lx, tagMask: 0x%lx, _bufferRequests.size(): "
                   "%lu",
                   tagPair.first,
                   tagPair.second,
                   _bufferRequests.size());

  for (auto& br : _bufferRequests) {
    ucxx_trace_req_f(_ownerString.c_str(),
                     this,
                     _request,
                     _operationName.c_str(),
                     "recvFrames, tag: 0x%lx, tagMask: 0x%lx, "
                     "*br->stringBuffer.size(): %lu",
                     tagPair.first,
                     tagPair.second,
                     br->stringBuffer->size());
    headers.push_back(Header(std::move(*br->stringBuffer)));
  }

  // Validate all headers and assign the total once, before posting any frame receive: a
  // frame may complete inline, and the request must not complete before the last frame.
  size_t totalFrames = 0;
  for (const auto& h : headers) {
    for (size_t i = 0; i < h.nframes; ++i) {
      if (h.isCUDA[i] && _worker->getCudaBufferType() == ucxx::BufferType::Invalid) {
        throw UnsupportedError("CUDA buffer support not enabled, no buffer type configured");
      }
    }
    totalFrames += h.nframes;
  }
  if (totalFrames == 0) {
    throw std::runtime_error("Received multi-buffer header(s) without any frames");
  }
  _totalRequests = totalFrames;

  for (auto& h : headers) {
    for (size_t i = 0; i < h.nframes; ++i) {
      const auto bufferType = h.isCUDA[i] ? _worker->getCudaBufferType() : ucxx::BufferType::Host;
      auto bufferRequest    = std::make_shared<BufferRequest>();
      bufferRequest->buffer = allocateBuffer(bufferType, h.size[i]);
      {
        std::lock_guard<std::recursive_mutex> lock(_mutex);
        _bufferRequests.push_back(bufferRequest);
      }
      auto request = static_cast<std::shared_ptr<Request>>(
        _endpoint
          ->tagRecvBuilder(bufferRequest->buffer->data(),
                           bufferRequest->buffer->getSize(),
                           tagPair.first,
                           tagPair.second)
          .callbackFunction(
            [this](ucs_status_t status, RequestCallbackUserData) { return markCompleted(status); })
          .callbackData(bufferRequest));
      {
        std::lock_guard<std::recursive_mutex> lock(_mutex);
        bufferRequest->request = std::move(request);
      }
      ucxx_trace_req_f(_ownerString.c_str(),
                       this,
                       _request,
                       _operationName.c_str(),
                       "recvFrames, tag: 0x%lx, tagMask: 0x%lx, buffer: %p",
                       tagPair.first,
                       tagPair.second,
                       bufferRequest->buffer.get());
    }
  }

  _isFilled = true;
  ucxx_trace_req_f(_ownerString.c_str(),
                   this,
                   _request,
                   _operationName.c_str(),
                   "recvFrames, tag: 0x%lx, tagMask: 0x%lx, size: %lu, isFilled: %d",
                   tagPair.first,
                   tagPair.second,
                   _bufferRequests.size(),
                   _isFilled);
};

void RequestTagMulti::markCompleted(ucs_status_t status)
{
  /**
   * Prevent reference count to self from going to zero and thus cause self to be destroyed
   * while `markCompleted()` executes.
   */
  decltype(shared_from_this()) selfReference = nullptr;
  try {
    selfReference = shared_from_this();
  } catch (std::bad_weak_ptr& exception) {
    ucxx_debug(
      "ucxx::RequestTagMulti: %p destroyed before all markCompleted() callbacks were executed",
      this);
    return;
  }

  TagPair tagPair = std::visit(
    data::dispatch{
      [](data::TagMultiSend tagMultiSend) { return TagPair{tagMultiSend._tag, TagMaskFull}; },
      [](data::TagMultiReceive tagMultiReceive) {
        return TagPair{tagMultiReceive._tag, tagMultiReceive._tagMask};
      },
      [](auto) -> TagPair { throw std::runtime_error("Unreachable"); },
    },
    _requestData);

  ucxx_trace_req_f(_ownerString.c_str(),
                   this,
                   _request,
                   _operationName.c_str(),
                   "markCompleted, tag: 0x%lx, tagMask: 0x%lx",
                   tagPair.first,
                   tagPair.second);

  std::lock_guard<std::mutex> lock(_completedRequestsMutex);

  if (_finalStatus == UCS_OK && status != UCS_OK) {
    _finalStatus = status;
  }

  if (++_completedRequests == _totalRequests) {
    setStatus(_finalStatus);

    ucxx_trace_req_f(_ownerString.c_str(),
                     this,
                     _request,
                     _operationName.c_str(),
                     "markCompleted, tag: 0x%lx, tagMask: 0x%lx, completed: %lu/%lu, "
                     "final status: %d "
                     "(%s)",
                     tagPair.first,
                     tagPair.second,
                     _completedRequests,
                     _totalRequests,
                     _finalStatus,
                     ucs_status_string(_finalStatus));
  } else {
    ucxx_trace_req_f(_ownerString.c_str(),
                     this,
                     _request,
                     _operationName.c_str(),
                     "markCompleted, tag: 0x%lx, tagMask: 0x%lx, completed: %lu/%lu",
                     tagPair.first,
                     tagPair.second,
                     _completedRequests,
                     _totalRequests);
  }
}

void RequestTagMulti::recvHeader()
{
  auto tagPair = checkAndGetTagPair(_requestData, std::move("recvHeader"));

  ucxx_trace_req_f(_ownerString.c_str(),
                   this,
                   _request,
                   _operationName.c_str(),
                   "recvHeader entering, tag: 0x%lx, tagMask: 0x%lx",
                   tagPair.first,
                   tagPair.second);

  auto bufferRequest          = std::make_shared<BufferRequest>();
  bufferRequest->stringBuffer = std::make_shared<std::string>(Header::dataSize(), 0);
  {
    std::lock_guard<std::recursive_mutex> lock(_mutex);
    _bufferRequests.push_back(bufferRequest);
  }
  // A failed header receive is handled by `recvCallback()`, which may run inline here.
  auto request = static_cast<std::shared_ptr<Request>>(
    _endpoint
      ->tagRecvBuilder(&bufferRequest->stringBuffer->front(),
                       bufferRequest->stringBuffer->size(),
                       tagPair.first,
                       tagPair.second)
      .callbackFunction(
        [this](ucs_status_t status, RequestCallbackUserData) { return recvCallback(status); }));
  {
    std::lock_guard<std::recursive_mutex> lock(_mutex);
    bufferRequest->request = std::move(request);
  }

  ucxx_trace_req_f(_ownerString.c_str(),
                   this,
                   _request,
                   _operationName.c_str(),
                   "recvHeader exiting, tag: 0x%lx, tagMask: 0x%lx",
                   tagPair.first,
                   tagPair.second);
}

void RequestTagMulti::recvCallback(ucs_status_t status)
{
  // This runs as a UCP completion callback, possibly on the progress thread, where an
  // escaping exception terminates the process: complete the request with an error instead.
  try {
    auto tagPair = checkAndGetTagPair(_requestData, std::move("recvCallback"));

    ucxx_trace_req_f(_ownerString.c_str(),
                     this,
                     _request,
                     _operationName.c_str(),
                     "recvCallback, tag: 0x%lx, tagMask: 0x%lx",
                     tagPair.first,
                     tagPair.second);

    // This only runs as the callback of a posted header receive, whose entry is the last
    // one in `_bufferRequests`. Fail rather than read an empty container.
    if (_bufferRequests.empty()) {
      throw std::logic_error("recvCallback() called without a posted header receive");
    }

    if (status == UCS_OK) {
      ucxx_trace_req_f(_ownerString.c_str(),
                       this,
                       _request,
                       _operationName.c_str(),
                       "recvCallback header received, tag: 0x%lx, tagMask: "
                       "0x%lx",
                       tagPair.first,
                       tagPair.second);
    } else {
      ucxx_trace_req_f(_ownerString.c_str(),
                       this,
                       _request,
                       _operationName.c_str(),
                       "recvCallback failed receiving header with status %d (%s), "
                       "tag: 0x%lx, "
                       "tagMask: 0x%lx",
                       status,
                       ucs_status_string(status),
                       tagPair.first,
                       tagPair.second);

      completeRecvWithError(status);
      return;
    }

    auto header = Header(*_bufferRequests.back()->stringBuffer);

    if (header.next) {
      recvHeader();
    } else {
      recvFrames();
    }
  } catch (const std::bad_alloc& e) {
    ucxx_error("ucxx::RequestTagMulti: %p, failed to receive frames: %s", this, e.what());
    completeRecvWithError(UCS_ERR_NO_MEMORY);
  } catch (const UnsupportedError& e) {
    ucxx_error("ucxx::RequestTagMulti: %p, failed to receive frames: %s", this, e.what());
    completeRecvWithError(UCS_ERR_UNSUPPORTED);
  } catch (const std::exception& e) {
    ucxx_error("ucxx::RequestTagMulti: %p, failed to receive frames: %s", this, e.what());
    completeRecvWithError(UCS_ERR_IO_ERROR);
  } catch (...) {
    ucxx_error("ucxx::RequestTagMulti: %p, failed to receive frames: unknown exception", this);
    completeRecvWithError(UCS_ERR_IO_ERROR);
  }
}

void RequestTagMulti::completeRecvWithError(ucs_status_t status)
{
  {
    std::lock_guard<std::recursive_mutex> lock(_mutex);
    if (_status != UCS_INPROGRESS) {
      return;
    }
    // Drop entries without a request, so all children exposed are valid. Either their
    // submission threw, or they were posted but the submitting thread hasn't stored the
    // request yet: such a child has already completed, e.g., the first header received
    // on the progress thread before the caller of `recvHeader()` stored it.
    _bufferRequests.erase(
      std::remove_if(_bufferRequests.begin(),
                     _bufferRequests.end(),
                     [](const BufferRequestPtr& br) { return br->request == nullptr; }),
      _bufferRequests.end());
  }

  cancel();

  std::lock_guard<std::recursive_mutex> lock(_mutex);
  if (_status == UCS_INPROGRESS) {
    setStatus(status);
  }
}

void RequestTagMulti::send()
{
  std::visit(
    data::dispatch{
      [this](data::TagMultiSend tagMultiSend) {
        const auto totalFrames = tagMultiSend._buffer.size();
        if (totalFrames == 0) {
          throw std::invalid_argument("tagMultiSend requires at least one buffer");
        }

        auto headers   = Header::buildHeaders(tagMultiSend._length, tagMultiSend._isCUDA);
        _totalRequests = totalFrames + headers.size();

        for (const auto& header : headers) {
          auto serializedHeader = std::make_shared<std::string>(std::move(header.serialize()));
          auto bufferRequest    = std::make_shared<BufferRequest>();
          _bufferRequests.push_back(bufferRequest);
          bufferRequest->request = static_cast<std::shared_ptr<Request>>(
            _endpoint
              ->tagSendBuilder(
                &serializedHeader->front(), serializedHeader->size(), tagMultiSend._tag)
              .callbackFunction([this](ucs_status_t status, RequestCallbackUserData) {
                return markCompleted(status);
              }));
          bufferRequest->stringBuffer = std::move(serializedHeader);
        }

        for (size_t i = 0; i < totalFrames; ++i) {
          auto bufferRequest = std::make_shared<BufferRequest>();
          _bufferRequests.push_back(bufferRequest);
          bufferRequest->request = static_cast<std::shared_ptr<Request>>(
            _endpoint
              ->tagSendBuilder(tagMultiSend._buffer[i], tagMultiSend._length[i], tagMultiSend._tag)
              .callbackFunction([this](ucs_status_t status, RequestCallbackUserData) {
                return markCompleted(status);
              }));
        }

        _isFilled = true;
        ucxx_trace_req_f(_ownerString.c_str(),
                         this,
                         _request,
                         _operationName.c_str(),
                         "send, tag: 0x%lx, isFilled: %d",
                         tagMultiSend._tag,
                         _isFilled);
      },
      [](auto) { throw std::runtime_error("send() can only be called by a sendrequest."); },
    },
    _requestData);
}

void RequestTagMulti::populateDelayedSubmissionImpl() {}

void RequestTagMulti::cancel()
{
  std::vector<std::shared_ptr<Request>> requests;
  {
    std::lock_guard<std::recursive_mutex> lock(_mutex);
    for (const auto& br : _bufferRequests) {
      if (br->request) {
        requests.push_back(br->request);
      }
    }
  }

  // Cancel without holding `_mutex`: a child holds its own mutex while its completion
  // callback takes `_mutex`, so holding both here could deadlock.
  for (auto& request : requests) {
    request->cancel();
  }
}

}  // namespace ucxx
