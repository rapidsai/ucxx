/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <ucxx/api.h>

#include "include/utils.h"

namespace {

using std::chrono_literals::operator""s;

constexpr ucxx::Tag MultiTag{0x5eed};

class RequestTagMultiTest : public ::testing::Test {
 protected:
  std::shared_ptr<ucxx::Context> _context{
    ucxx::contextBuilder(ucxx::Context::defaultFeatureFlags).build()};
  std::shared_ptr<ucxx::Worker> _worker{nullptr};
  std::shared_ptr<ucxx::Endpoint> _ep{nullptr};

  void SetUp() override
  {
    // No delayed submission, so requests are posted inline.
    _worker = _context->workerBuilder().build();
    _ep     = _worker->endpointBuilder(_worker->addressBuilder().build()).build();
  }

  void TearDown() override
  {
    if (_worker->isProgressThreadRunning()) {
      _worker->stopProgressThread();
    }
  }

  std::shared_ptr<ucxx::Request> sendRaw(const void* buffer, size_t length)
  {
    return _ep->tagSendBuilder(buffer, length, MultiTag).build();
  }

  std::shared_ptr<ucxx::RequestTagMulti> recvMulti()
  {
    return _ep->tagMultiRecvBuilder(MultiTag, ucxx::TagMaskFull).pythonFuture(false).build();
  }

  // Progress until every send completes, so all messages wait in the unexpected queue.
  void progressSends(const std::vector<std::shared_ptr<ucxx::Request>>& sends)
  {
    waitRequests(_worker, sends, [this]() { _worker->progress(); });
    while (_worker->progress()) {}
  }

  bool waitCompleted(const std::shared_ptr<ucxx::Request>& request,
                     std::chrono::milliseconds timeout = 10s)
  {
    return loopWithTimeout(timeout, [this, &request]() {
      if (!_worker->isProgressThreadRunning()) {
        _worker->progress();
      }
      return request->isCompleted();
    });
  }

  static void expectNoUnpostedChildren(const std::shared_ptr<ucxx::RequestTagMulti>& request)
  {
    for (const auto& br : request->_bufferRequests) {
      EXPECT_NE(br->request, nullptr);
    }
  }
};

// With more than `HeaderFramesSize` frames the total was accumulated
// per header while frames were already being received, so the request completed once
// the first header's frames arrived, before the remaining frames.
TEST_F(RequestTagMultiTest, RecvMultipleHeadersCompletesAfterLastFrame)
{
  const size_t numFrames = ucxx::HeaderFramesSize + 1;
  std::vector<int> sendData(numFrames);
  for (size_t i = 0; i < numFrames; ++i) {
    sendData[i] = static_cast<int>(i);
  }
  const std::vector<size_t> sizes(numFrames, sizeof(int));
  const std::vector<int> isCUDA(numFrames, 0);

  auto headers = ucxx::Header::buildHeaders(sizes, isCUDA);
  ASSERT_EQ(headers.size(), 2u);
  std::vector<std::string> serializedHeaders;
  for (const auto& header : headers) {
    serializedHeaders.push_back(header.serialize());
  }

  // Send both headers and all frames but the last one before posting the receive.
  std::vector<std::shared_ptr<ucxx::Request>> sends;
  for (const auto& header : serializedHeaders) {
    sends.push_back(sendRaw(header.data(), header.size()));
  }
  for (size_t i = 0; i + 1 < numFrames; ++i) {
    sends.push_back(sendRaw(&sendData[i], sizeof(int)));
  }
  progressSends(sends);

  auto recv = recvMulti();
  EXPECT_FALSE(recv->isCompleted());

  sends.push_back(sendRaw(&sendData.back(), sizeof(int)));
  progressSends(sends);
  ASSERT_TRUE(waitCompleted(recv));
  ASSERT_EQ(recv->getStatus(), UCS_OK);

  std::vector<int> recvData;
  for (const auto& br : recv->_bufferRequests) {
    if (br->buffer) {
      ASSERT_EQ(br->buffer->getSize(), sizeof(int));
      int value;
      std::memcpy(&value, br->buffer->data(), sizeof(int));
      recvData.push_back(value);
    }
  }
  EXPECT_EQ(recvData, sendData);
}

// Failing to allocate a frame announced by the peer threw from the UCP
// callback on the progress thread, terminating the process.
TEST_F(RequestTagMultiTest, RecvFrameAllocationFailureFailsOnProgressThread)
{
  _worker->startProgressThread(true);

  auto recv = recvMulti();

  std::vector<int> isCUDA{0};
  std::vector<size_t> sizes{size_t{1} << 62};
  const auto serialized = ucxx::Header(false, 1, isCUDA.data(), sizes.data()).serialize();
  auto send             = sendRaw(serialized.data(), serialized.size());

  ASSERT_TRUE(waitCompleted(send));
  ASSERT_TRUE(waitCompleted(recv));
  EXPECT_EQ(recv->getStatus(), UCS_ERR_NO_MEMORY);
  EXPECT_THROW(recv->checkError(), ucxx::NoMemoryError);
  expectNoUnpostedChildren(recv);
}

// A frame marked as CUDA on a receiver without a CUDA buffer type
// threw from the UCP callback on the progress thread, terminating the process.
TEST_F(RequestTagMultiTest, RecvCudaFrameWithoutCudaBufferTypeFailsOnProgressThread)
{
  if (_worker->getCudaBufferType() != ucxx::BufferType::Invalid) {
    GTEST_SKIP() << "Workers always have a CUDA buffer type when built with CCCL support";
  }
  _worker->startProgressThread(true);

  auto recv = recvMulti();

  int sendData = 42;
  auto send = _ep->tagMultiSendBuilder({&sendData}, {sizeof(sendData)}, {1 /* isCUDA */}, MultiTag)
                .pythonFuture(false)
                .build();

  ASSERT_TRUE(waitCompleted(recv));
  ASSERT_TRUE(waitCompleted(send));
  EXPECT_EQ(send->getStatus(), UCS_OK);
  EXPECT_EQ(recv->getStatus(), UCS_ERR_UNSUPPORTED);
  EXPECT_THROW(recv->checkError(), ucxx::UnsupportedError);
  expectNoUnpostedChildren(recv);
}

// Same as above, with the message already queued so the header
// completes inline when the receive is posted.
TEST_F(RequestTagMultiTest, RecvCudaFrameWithoutCudaBufferTypeFailsInline)
{
  if (_worker->getCudaBufferType() != ucxx::BufferType::Invalid) {
    GTEST_SKIP() << "Workers always have a CUDA buffer type when built with CCCL support";
  }
  int sendData = 42;
  auto send = _ep->tagMultiSendBuilder({&sendData}, {sizeof(sendData)}, {1 /* isCUDA */}, MultiTag)
                .pythonFuture(false)
                .build();
  progressSends({send});

  auto recv = recvMulti();

  ASSERT_TRUE(waitCompleted(recv));
  EXPECT_EQ(recv->getStatus(), UCS_ERR_UNSUPPORTED);
  expectNoUnpostedChildren(recv);
}

// A header announcing more frames than a header can hold threw
// while deserializing it inside the UCP callback.
TEST_F(RequestTagMultiTest, RecvHeaderWithTooManyFramesFails)
{
  std::vector<int> isCUDA{0};
  std::vector<size_t> sizes{sizeof(int)};
  ucxx::Header header(false, 1, isCUDA.data(), sizes.data());
  header.nframes        = ucxx::HeaderFramesSize + 1;
  const auto serialized = header.serialize();
  progressSends({sendRaw(serialized.data(), serialized.size())});

  auto recv = recvMulti();

  ASSERT_TRUE(waitCompleted(recv));
  EXPECT_EQ(recv->getStatus(), UCS_ERR_IO_ERROR);
  expectNoUnpostedChildren(recv);
}

// A header announcing no frames at all never completed the receive. A
// valid sender never produces one, so it is rejected as a malformed header.
TEST_F(RequestTagMultiTest, RecvHeaderWithoutFramesFails)
{
  std::vector<int> isCUDA{0};
  std::vector<size_t> sizes{sizeof(int)};
  ucxx::Header header(false, 1, isCUDA.data(), sizes.data());
  header.nframes        = 0;
  const auto serialized = header.serialize();
  progressSends({sendRaw(serialized.data(), serialized.size())});

  auto recv = recvMulti();

  ASSERT_TRUE(waitCompleted(recv, 2s));
  EXPECT_EQ(recv->getStatus(), UCS_ERR_IO_ERROR);
}

// A failed header receive completed the request without
// `setStatus()`, leaving it in the endpoint's in-flight set.
TEST_F(RequestTagMultiTest, CancelBeforeHeaderCompletesThroughSetStatus)
{
  auto recv = recvMulti();
  ASSERT_FALSE(recv->isCompleted());

  recv->cancel();

  ASSERT_TRUE(waitCompleted(recv));
  EXPECT_EQ(recv->getStatus(), UCS_ERR_CANCELED);
  EXPECT_EQ(_ep->cancelInflightRequests(), 0u);
}

// `recvCallback()` runs only for a posted header receive, whose entry is in
// `_bufferRequests`. If the container were empty, it posted a new header receive instead
// of failing.
TEST_F(RequestTagMultiTest, RecvCallbackWithoutHeaderFails)
{
  auto recv = recvMulti();
  ASSERT_EQ(recv->_bufferRequests.size(), 1u);
  auto header = recv->_bufferRequests.front()->request;
  recv->_bufferRequests.clear();

  recv->recvCallback(UCS_OK);

  EXPECT_TRUE(recv->isCompleted());
  EXPECT_EQ(recv->getStatus(), UCS_ERR_IO_ERROR);
  EXPECT_TRUE(recv->_bufferRequests.empty());

  // The request no longer tracks the original header receive, cancel it directly.
  recv->cancel();
  header->cancel();
  EXPECT_TRUE(waitCompleted(header));
}

// A send with no frames posted nothing and never completed.
TEST_F(RequestTagMultiTest, SendEmptyFrameListThrows)
{
  EXPECT_THROW(
    std::ignore = _ep->tagMultiSendBuilder({}, {}, {}, MultiTag).pythonFuture(false).build(),
    std::invalid_argument);
}

}  // namespace
