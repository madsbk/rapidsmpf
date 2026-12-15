/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cuda/stream>

#include <rmm/mr/cuda_memory_resource.hpp>

#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/routed.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>
#include <rapidsmpf/memory/reservation_events.hpp>
#include <rapidsmpf/memory/spill_events.hpp>
#include <rapidsmpf/statistics.hpp>

#include "communicator/metadata_payload_exchange/routes/tag_route.hpp"
#include "environment.hpp"
#include "utils.hpp"

using namespace rapidsmpf;
using namespace rapidsmpf::communicator;

using AllocateBufferFn = MetadataPayloadExchange::AllocateBufferFn;

namespace {
/// The staging chunk size of the test buffer resources with staging pools. Small, so
/// that the test payloads move in several chunks.
constexpr std::size_t test_chunk_size = 128;
/// The number of buffers per staging pool of the test buffer resources.
constexpr std::size_t test_pool_buffers = 2;
}  // namespace

class MetadataPayloadExchangeTest : public ::testing::Test {
  protected:
    void SetUp() override {
        comm = GlobalEnvironment->comm_.get();
        exchange_comm = GlobalEnvironment->comm_;
        mr = std::make_unique<rmm::mr::cuda_memory_resource>();
        br = BufferResource::create(*mr);
        stream = cuda::stream_ref{cudaStreamLegacy};

        reset_exchange([this](BufferResource*, std::size_t size) {
            return allocate_receive_buffer(size);
        });

        GlobalEnvironment->barrier();
    }

    /// Replace the exchange under test with one using the given allocator.
    void reset_exchange(
        AllocateBufferFn allocate_fn,
        OpID op_id = OpID{42},
        BufferResource* exchange_br = nullptr,
        std::optional<std::vector<Rank>> peers = std::nullopt
    ) {
        finish_and_wait();
        comm_interface = std::make_unique<RoutedMetadataPayloadExchange>(
            exchange_comm,
            op_id,
            peers.value_or(all_remote_ranks(*exchange_comm)),
            std::move(allocate_fn),
            exchange_br != nullptr ? exchange_br : br.get()
        );
    }

    /// Finish the exchange under test, if any, and progress it until it is idle.
    void finish_and_wait() {
        if (comm_interface == nullptr) {
            return;
        }
        comm_interface->finish();
        auto const deadline = Clock::now() + std::chrono::seconds{30};
        while (!comm_interface->is_idle() && Clock::now() < deadline) {
            comm_interface->progress();
            EXPECT_TRUE(comm_interface->recv().empty()) << "uncollected received message";
            EXPECT_TRUE(comm_interface->release_sent().empty())
                << "uncollected sent message";
            std::this_thread::yield();
        }
        EXPECT_TRUE(comm_interface->is_idle()) << "the exchange did not become idle";
    }

    /// Progress until @p n messages have been received.
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> receive(
        std::size_t n
    ) {
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> ret;
        while (ret.size() < n) {
            comm_interface->progress();
            std::ranges::move(comm_interface->recv(), std::back_inserter(ret));
            std::this_thread::yield();
        }
        return ret;
    }

    /// Send @p n messages of @p data_size bytes to the next rank, message `i` with
    /// metadata `{i}`, and progress until @p n messages have been received or a
    /// deadline passes.
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> send_and_receive(
        int n, std::size_t data_size
    ) {
        Rank const next_rank = (comm->rank() + 1) % comm->nranks();
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
        for (int i = 0; i < n; ++i) {
            messages.push_back(
                create_test_message(next_rank, {static_cast<std::uint8_t>(i)}, data_size)
            );
        }
        comm_interface->send(std::move(messages));
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> ret;
        auto const deadline = Clock::now() + std::chrono::seconds{30};
        while (ret.size() < safe_cast<std::size_t>(n) && Clock::now() < deadline) {
            comm_interface->progress();
            std::ranges::move(comm_interface->recv(), std::back_inserter(ret));
            std::this_thread::yield();
        }
        return ret;
    }

    /// Progress until @p n retained messages have been released, or a deadline passes.
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> release_sent(
        std::size_t n
    ) {
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> ret;
        auto const deadline = Clock::now() + std::chrono::seconds{30};
        while (ret.size() < n && Clock::now() < deadline) {
            comm_interface->progress();
            std::ranges::move(comm_interface->release_sent(), std::back_inserter(ret));
            std::this_thread::yield();
        }
        return ret;
    }

    void TearDown() override {
        finish_and_wait();
        GlobalEnvironment->barrier();
    }

    std::unique_ptr<MetadataPayloadExchange::Message> create_test_message(
        Rank peer_rank, std::vector<std::uint8_t> metadata, std::size_t data_size = 0
    ) {
        std::unique_ptr<Buffer> data_buffer = nullptr;
        if (data_size > 0) {
            data_buffer = br->make_buffer(
                stream, br->reserve_or_fail(data_size, MemoryType::DEVICE)
            );
            // Fill with test data
            std::vector<std::uint8_t> test_data(data_size);
            std::iota(test_data.begin(), test_data.end(), 0);
            data_buffer->write_access(
                [&test_data](std::byte* ptr, cuda::stream_ref stream) {
                    RAPIDSMPF_CUDA_TRY(
                        cuda_memcpy_async(ptr, test_data.data(), test_data.size(), stream)
                    );
                }
            );
            data_buffer->stream().sync();
        }

        return std::make_unique<MetadataPayloadExchange::Message>(
            peer_rank, std::move(metadata), std::move(data_buffer)
        );
    }

    /// Create a buffer resource that can spill to disk under @p temp_dir, with
    /// staging pools of @p pool_buffers buffers of `test_chunk_size` bytes.
    std::shared_ptr<BufferResource> make_disk_br(
        TempDir const& temp_dir,
        std::shared_ptr<Statistics> statistics = Statistics::disabled(),
        std::size_t pool_buffers = test_pool_buffers,
        std::unordered_map<MemoryType, std::int64_t> memory_limits = {}
    ) {
        return BufferResource::create(
            *mr,
            PinnedMemoryDisabled,
            std::move(memory_limits),
            std::nullopt,
            std::make_shared<StreamPool>(1),
            std::move(statistics),
            temp_dir.path(),
            std::chrono::milliseconds{100},
            AllowOverbooking::YES,
            1000000,
            1000000,
            test_chunk_size,
            pool_buffers
        );
    }

    /// An allocator of receive buffers on disk.
    AllocateBufferFn disk_allocator(BufferResource& disk_br) {
        return [this, &disk_br](BufferResource*, std::size_t size) {
            return disk_br.make_buffer(
                stream, disk_br.reserve_or_fail(size, MemoryType::DISK)
            );
        };
    }

    /// Create a test message whose payload is moved to disk with @p disk_br.
    std::unique_ptr<MetadataPayloadExchange::Message> create_disk_message(
        BufferResource& disk_br,
        Rank peer_rank,
        std::vector<std::uint8_t> metadata,
        std::size_t data_size,
        MetadataPayloadExchange::AfterSend after_send =
            MetadataPayloadExchange::AfterSend::DISCARD
    ) {
        auto msg = create_test_message(peer_rank, std::move(metadata), data_size);
        auto res = disk_br.reserve_or_fail(data_size, MemoryType::DISK);
        return std::make_unique<MetadataPayloadExchange::Message>(
            peer_rank,
            msg->release_metadata(),
            disk_br.move(msg->release_data(), res),
            after_send
        );
    }

    /// Check that @p buffer is disk-backed and holds the test data, by reading it back
    /// into host memory, overbooking if needed.
    void verify_disk_content(
        BufferResource& disk_br, std::unique_ptr<Buffer> buffer, std::size_t expected_size
    ) {
        ASSERT_NE(buffer, nullptr);
        EXPECT_EQ(buffer->mem_type(), MemoryType::DISK);
        auto res =
            disk_br.reserve(MemoryType::HOST, expected_size, AllowOverbooking::YES).first;
        auto in_memory = disk_br.move(std::move(buffer), res);
        in_memory->stream().sync();
        verify_data_content(in_memory.get(), expected_size);
    }

    std::unique_ptr<Buffer> allocate_receive_buffer(std::size_t size) {
        return br->make_buffer(stream, br->reserve_or_fail(size, MemoryType::DEVICE));
    }

    void wait_for_communication_complete() {
        while (!comm_interface->is_idle()) {
            comm_interface->progress();
            std::this_thread::yield();
        }
    }

    void verify_data_content(Buffer const* buffer, std::size_t expected_size) {
        ASSERT_NE(buffer, nullptr);
        EXPECT_EQ(buffer->size, expected_size);

        std::vector<std::uint8_t> received_data(expected_size);
        RAPIDSMPF_CUDA_TRY(
            cuda_memcpy_async(received_data.data(), buffer->data(), expected_size, stream)
        );
        stream.sync();

        for (std::size_t i = 0; i < expected_size; ++i) {
            EXPECT_EQ(received_data[i], static_cast<std::uint8_t>(i % 256));
        }
    }

    Communicator* comm;
    std::unique_ptr<rmm::mr::cuda_memory_resource> mr;
    cuda::stream_ref stream{cudaStreamLegacy};
    std::shared_ptr<BufferResource> br;
    /// @brief The communicator of the exchange under test.
    std::shared_ptr<Communicator> exchange_comm;
    std::unique_ptr<RoutedMetadataPayloadExchange> comm_interface;
};

TEST_F(MetadataPayloadExchangeTest, InitialState) {
    // Communication interface should start in idle state
    EXPECT_TRUE(comm_interface->is_idle());
    EXPECT_FALSE(comm_interface->is_finished());
}

TEST_F(MetadataPayloadExchangeTest, IsFinishedAfterFinish) {
    comm_interface->finish();
    EXPECT_TRUE(comm_interface->is_finished());
    // Calling `finish()` again has no effect.
    comm_interface->finish();
    EXPECT_TRUE(comm_interface->is_finished());
}

TEST_F(MetadataPayloadExchangeTest, BroadcastData) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    std::vector<std::uint8_t> test_metadata = {0xDE, 0xAD, 0xBE, 0xEF};
    constexpr std::size_t data_size = 2048;

    if (comm->rank() == 0) {
        // Rank 0 sends to all other ranks
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
        for (int r = 1; r < comm->nranks(); ++r) {
            messages.push_back(create_test_message(Rank{r}, test_metadata, data_size));
        }

        EXPECT_TRUE(comm_interface->is_idle());
        comm_interface->send(std::move(messages));
        EXPECT_FALSE(comm_interface->is_idle());

        // Rank 0 should not receive any messages
        for (int i = 0; i < 5; ++i) {
            comm_interface->progress();
            auto recvd = comm_interface->recv();
            EXPECT_TRUE(recvd.empty());
            if (comm_interface->is_idle())
                break;
            std::this_thread::yield();
        }

        wait_for_communication_complete();
        EXPECT_TRUE(comm_interface->is_idle());
    } else {
        // Other ranks only receive one message from rank 0
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
        while (received_messages.empty()) {
            comm_interface->progress();
            auto messages = comm_interface->recv();
            std::ranges::move(messages, std::back_inserter(received_messages));

            if (received_messages.empty()) {
                std::this_thread::yield();
            }
        }

        EXPECT_EQ(received_messages.size(), 1);
        auto& msg = received_messages[0];
        EXPECT_EQ(msg->peer_rank(), Rank{0});
        EXPECT_EQ(msg->metadata(), test_metadata);
        ASSERT_NE(msg->data(), nullptr);
        verify_data_content(msg->data(), data_size);

        wait_for_communication_complete();
        EXPECT_TRUE(comm_interface->is_idle());
    }
}

TEST_F(MetadataPayloadExchangeTest, SetDataOnAlreadySetData) {
    // Test that set_data throws when data is already set
    std::vector<std::uint8_t> test_metadata = {0x01};
    constexpr std::size_t data_size = 256;

    // Create a message with data already set
    auto message = create_test_message(Rank{0}, test_metadata, data_size);

    // Try to set data again - should throw
    auto buffer = allocate_receive_buffer(128);
    EXPECT_THROW(message->set_data(std::move(buffer)), std::logic_error);
}

TEST_F(MetadataPayloadExchangeTest, SendReceiveMetadataOnly) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    std::vector<std::uint8_t> test_metadata = {0x01, 0x02, 0x03, 0x04};

    // All ranks send metadata-only message to next rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(create_test_message(next_rank, test_metadata));

    EXPECT_TRUE(comm_interface->is_idle());
    comm_interface->send(std::move(messages));
    EXPECT_FALSE(comm_interface->is_idle());

    // All ranks receive from previous rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
    while (received_messages.empty()) {
        comm_interface->progress();
        auto messages = comm_interface->recv();
        std::ranges::move(messages, std::back_inserter(received_messages));

        if (received_messages.empty()) {
            std::this_thread::yield();
        }
    }

    EXPECT_EQ(received_messages.size(), 1);
    auto& msg = received_messages[0];
    EXPECT_EQ(msg->peer_rank(), prev_rank);
    EXPECT_EQ(msg->metadata(), test_metadata);
    EXPECT_EQ(msg->data(), nullptr);

    wait_for_communication_complete();

    EXPECT_TRUE(comm_interface->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, SendReceiveZeroSizedMetadataOnly) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    std::vector<std::uint8_t> test_metadata = {};

    // All ranks send metadata-only message with empty metadata to next rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(create_test_message(next_rank, test_metadata));

    EXPECT_TRUE(comm_interface->is_idle());
    comm_interface->send(std::move(messages));
    EXPECT_FALSE(comm_interface->is_idle());

    // All ranks receive from previous rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
    while (received_messages.empty()) {
        comm_interface->progress();
        auto messages = comm_interface->recv();
        std::ranges::move(messages, std::back_inserter(received_messages));

        if (received_messages.empty()) {
            std::this_thread::yield();
        }
    }

    EXPECT_EQ(received_messages.size(), 1);
    auto& msg = received_messages[0];
    EXPECT_EQ(msg->peer_rank(), prev_rank);
    EXPECT_TRUE(msg->metadata().empty());
    EXPECT_EQ(msg->metadata(), test_metadata);
    EXPECT_EQ(msg->data(), nullptr);

    wait_for_communication_complete();

    EXPECT_TRUE(comm_interface->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, SendReceiveSingleMessage) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    std::vector<std::uint8_t> test_metadata = {0xAA, 0xBB, 0xCC, 0xDD};
    constexpr std::size_t data_size = 512;

    // All ranks send single message to next rank using send method
    auto message = create_test_message(next_rank, test_metadata, data_size);

    EXPECT_TRUE(comm_interface->is_idle());
    comm_interface->send(std::move(message));
    EXPECT_FALSE(comm_interface->is_idle());

    // All ranks receive from previous rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
    while (received_messages.empty()) {
        comm_interface->progress();
        auto messages = comm_interface->recv();
        std::ranges::move(messages, std::back_inserter(received_messages));

        if (received_messages.empty()) {
            std::this_thread::yield();
        }
    }

    EXPECT_EQ(received_messages.size(), 1);
    auto& msg = received_messages[0];
    EXPECT_EQ(msg->peer_rank(), prev_rank);
    EXPECT_EQ(msg->metadata(), test_metadata);
    verify_data_content(msg->data(), data_size);

    wait_for_communication_complete();

    EXPECT_TRUE(comm_interface->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, SendReceiveWithData) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    std::vector<std::uint8_t> test_metadata = {0x10, 0x20, 0x30, 0x40};
    constexpr std::size_t data_size = 1024;

    // All ranks send message with data to next rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(create_test_message(next_rank, test_metadata, data_size));

    comm_interface->send(std::move(messages));

    // All ranks receive from previous rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
    while (received_messages.empty()) {
        comm_interface->progress();
        auto messages = comm_interface->recv();
        std::ranges::move(messages, std::back_inserter(received_messages));

        if (received_messages.empty()) {
            std::this_thread::yield();
        }
    }

    EXPECT_EQ(received_messages.size(), 1);
    auto& msg = received_messages[0];
    EXPECT_EQ(msg->peer_rank(), prev_rank);
    EXPECT_EQ(msg->metadata(), test_metadata);
    verify_data_content(msg->data(), data_size);

    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, MultipleMessages) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    constexpr int num_messages = 5;

    // All ranks send multiple messages to next rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;

    for (int i = 0; i < num_messages; ++i) {
        std::vector<std::uint8_t> metadata = {
            static_cast<std::uint8_t>(i),
            static_cast<std::uint8_t>(i + 1),
            static_cast<std::uint8_t>(i + 2)
        };
        std::size_t data_size =
            (i % 2 == 0)
                ? 0
                : (i + 1) * 100;  // Alternate between metadata-only and with-data
        messages.push_back(create_test_message(next_rank, metadata, data_size));
    }

    comm_interface->send(std::move(messages));

    // All ranks receive from previous rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
    while (received_messages.size() < num_messages) {
        comm_interface->progress();
        auto messages = comm_interface->recv();
        std::ranges::move(messages, std::back_inserter(received_messages));

        if (received_messages.empty()) {
            std::this_thread::yield();
        }
    }

    // All ranks should get all messages from previous rank
    EXPECT_EQ(received_messages.size(), num_messages);

    for (int i = 0; i < static_cast<int>(received_messages.size()); ++i) {
        auto& msg = received_messages[i];
        EXPECT_EQ(msg->peer_rank(), prev_rank);

        // Check metadata
        std::vector<std::uint8_t> expected_metadata = {
            static_cast<std::uint8_t>(i),
            static_cast<std::uint8_t>(i + 1),
            static_cast<std::uint8_t>(i + 2)
        };
        EXPECT_EQ(msg->metadata(), expected_metadata);

        // Check data presence and content
        if (i % 2 == 0) {
            EXPECT_EQ(msg->data(), nullptr);  // Even indices are metadata-only
        } else {
            EXPECT_NE(msg->data(), nullptr);  // Odd indices have data
            std::size_t expected_size = (i + 1) * 100;
            verify_data_content(msg->data(), expected_size);  // Odd indices have data
        }
    }

    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, RetriesDeferredAllocation) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    constexpr int num_messages = 3;
    constexpr std::size_t num_failures = 10;

    // Fail the first allocations, then succeed. Nothing forces an allocation. The
    // payload sizes are distinct, so the requested sizes show the allocation order.
    std::vector<std::size_t> requested_sizes;
    reset_exchange([&](BufferResource*, std::size_t size) -> std::unique_ptr<Buffer> {
        requested_sizes.push_back(size);
        if (requested_sizes.size() <= num_failures) {
            return nullptr;
        }
        return allocate_receive_buffer(size);
    });
    GlobalEnvironment->barrier();

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    for (int i = 0; i < num_messages; ++i) {
        messages.push_back(create_test_message(
            next_rank, {static_cast<std::uint8_t>(i)}, safe_cast<std::size_t>(i + 1) * 64
        ));
    }
    comm_interface->send(std::move(messages));

    auto received = receive(num_messages);
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->peer_rank(), prev_rank);
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        verify_data_content(received[i]->data(), safe_cast<std::size_t>(i + 1) * 64);
    }
    // Buffers are allocated in message order: no later message is attempted before
    // the earlier ones got their buffers.
    EXPECT_GT(requested_sizes.size(), num_failures);
    EXPECT_TRUE(std::ranges::is_sorted(requested_sizes));
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, ReceivesPayloadsCompletingOutOfOrder) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    // Alternate large and small payloads, so a small payload can finish transferring
    // before the large one in front of it.
    constexpr int num_messages = 16;
    constexpr std::size_t large_size = 16 << 20;
    constexpr std::size_t small_size = 64;
    auto payload_size = [&](int i) { return i % 2 == 0 ? large_size : small_size; };

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    for (int i = 0; i < num_messages; ++i) {
        messages.push_back(create_test_message(
            next_rank, {static_cast<std::uint8_t>(i)}, payload_size(i)
        ));
    }
    comm_interface->send(std::move(messages));

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received;
    auto const deadline = Clock::now() + std::chrono::seconds{30};
    while (received.size() < num_messages && Clock::now() < deadline) {
        comm_interface->progress();
        std::ranges::move(comm_interface->recv(), std::back_inserter(received));
        std::this_thread::yield();
    }
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        ASSERT_NE(received[i]->data(), nullptr);
        EXPECT_EQ(received[i]->data()->size, payload_size(i));
    }
    verify_data_content(received[1]->data(), small_size);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, SendableMemoryTypes) {
    for (Rank rank = 0; rank < comm->nranks(); ++rank) {
        EXPECT_TRUE(
            std::ranges::equal(comm_interface->sendable_memory_types(rank), MEMORY_TYPES)
        );
    }
}

// A disk-backed payload is staged into a memory type the route takes before it is
// sent. A retained message keeps its disk-backed payload. A device message sent after
// the staged messages to the same peer arrives after them.
TEST_F(MetadataPayloadExchangeTest, StagesDiskBackedSend) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 512;
    using AfterSend = MetadataPayloadExchange::AfterSend;

    TempDir temp_dir;
    auto statistics = Statistics::create();
    auto disk_br = make_disk_br(temp_dir, statistics);
    reset_exchange(
        [this](BufferResource*, std::size_t size) {
            return allocate_receive_buffer(size);
        },
        OpID{42},
        disk_br.get()
    );
    GlobalEnvironment->barrier();

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(
        create_disk_message(*disk_br, next_rank, {0}, data_size, AfterSend::DISCARD)
    );
    messages.push_back(
        create_disk_message(*disk_br, next_rank, {1}, data_size, AfterSend::RETAIN)
    );
    messages.push_back(create_test_message(next_rank, {2}, data_size));
    comm_interface->send(std::move(messages));

    auto received = receive(3);
    ASSERT_EQ(received.size(), 3);
    for (std::uint8_t i = 0; i < 3; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{i});
        EXPECT_EQ(received[i]->data()->mem_type(), MemoryType::DEVICE);
        verify_data_content(received[i]->data(), data_size);
    }

    auto sent = release_sent(1);
    ASSERT_EQ(sent.size(), 1);
    EXPECT_EQ(sent[0]->metadata(), std::vector<std::uint8_t>{1});
    verify_disk_content(*disk_br, sent[0]->release_data(), data_size);

    auto const stat = statistics->get_stat("metadata-payload-exchange-staging-sends");
    EXPECT_EQ(stat.count(), 2);
    EXPECT_EQ(stat.value(), 2 * data_size);
    finish_and_wait();
}

// A staging copy that fails is thrown from `progress()`, and again from every later
// `progress()` and `send()`. Rank 0 sends a disk payload to rank 1 and removes its file
// before the copy reads it. Rank 1 posts all chunk receives into a device buffer, and
// rank 0 then completes them by sending the chunks directly on the route's tag, so that
// nothing is in flight when the exchanges are destroyed. Other ranks take no part.
TEST_F(MetadataPayloadExchangeTest, StagingCopyFailureIsFatal) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr Rank sender = 0;
    constexpr Rank receiver = 1;
    constexpr std::size_t data_size = 4 * test_chunk_size;
    constexpr OpID op_id{48};
    Rank const rank = comm->rank();

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    std::optional<RoutedMetadataPayloadExchange> exchange;
    if (rank == sender || rank == receiver) {
        exchange.emplace(
            exchange_comm,
            op_id,
            std::vector<Rank>{rank == sender ? receiver : sender},
            [this](BufferResource*, std::size_t size) {
                return allocate_receive_buffer(size);
            },
            disk_br.get()
        );
    }
    GlobalEnvironment->barrier();

    auto const deadline = Clock::now() + std::chrono::seconds{30};
    if (rank == sender) {
        exchange->send(create_disk_message(*disk_br, receiver, {0x01}, data_size));
        std::vector<std::filesystem::path> files;
        for (auto const& entry :
             std::filesystem::recursive_directory_iterator(temp_dir.path()))
        {
            if (entry.is_regular_file()) {
                files.push_back(entry.path());
            }
        }
        ASSERT_EQ(files.size(), 1);
        std::filesystem::remove(files.front());

        bool thrown = false;
        while (!thrown && Clock::now() < deadline) {
            try {
                exchange->progress();
            } catch (std::runtime_error const&) {
                thrown = true;
            }
            std::this_thread::yield();
        }
        EXPECT_TRUE(thrown) << "the failed staging copy was not thrown";
        EXPECT_THROW(exchange->progress(), std::runtime_error);
        EXPECT_THROW(
            exchange->send(create_test_message(receiver, {0x02})), std::runtime_error
        );
        // Complete the chunk receives the receiver posted.
        for (std::size_t i = 0; i < data_size / test_chunk_size; ++i) {
            auto chunk = exchange_comm->send(
                std::make_unique<std::vector<std::uint8_t>>(test_chunk_size),
                receiver,
                Tag{op_id, 1}
            );
            std::ignore = exchange_comm->wait(std::move(chunk));
        }
    } else if (rank == receiver) {
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received;
        while (received.empty() && Clock::now() < deadline) {
            exchange->progress();
            received = exchange->recv();
            std::this_thread::yield();
        }
        ASSERT_EQ(received.size(), 1);
        EXPECT_EQ(received[0]->metadata(), std::vector<std::uint8_t>{0x01});
        // Observe the completion of the clear-to-send sends.
        while (!exchange->is_idle() && Clock::now() < deadline) {
            exchange->progress();
            EXPECT_TRUE(exchange->recv().empty());
            std::this_thread::yield();
        }
        EXPECT_TRUE(exchange->is_idle());
    }
    GlobalEnvironment->barrier();
}

// A failed copy from the receive staging pool into the receive buffer is thrown from
// `progress()`, and again from every later call. The payload fits in one chunk and needs
// no handshake, so the receiver has no sends in flight when it fails.
TEST_F(MetadataPayloadExchangeTest, ReceiveStagingCopyFailureIsFatal) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr Rank sender = 0;
    constexpr Rank receiver = 1;
    constexpr std::size_t data_size = test_chunk_size;
    constexpr OpID op_id{49};
    Rank const rank = comm->rank();
    auto const deadline = Clock::now() + std::chrono::seconds{30};

    if (rank == sender) {
        // The same chunk size as the receiver.
        TempDir temp_dir;
        auto sender_br = make_disk_br(temp_dir);
        RoutedMetadataPayloadExchange exchange(
            exchange_comm,
            op_id,
            {receiver},
            [this](BufferResource*, std::size_t size) {
                return allocate_receive_buffer(size);
            },
            sender_br.get()
        );
        exchange.send(create_test_message(receiver, {0x01}, data_size));
        while (!exchange.is_idle() && Clock::now() < deadline) {
            exchange.progress();
            std::this_thread::yield();
        }
        EXPECT_TRUE(exchange.is_idle()) << "the send never completed";
    } else if (rank == receiver) {
        TempDir temp_dir;
        auto disk_br = make_disk_br(temp_dir);
        RoutedMetadataPayloadExchange exchange(
            exchange_comm, op_id, {sender}, disk_allocator(*disk_br), disk_br.get()
        );

        // Hold the copy worker, so the chunk can't be copied before the receive
        // buffer's file is replaced with a directory, which makes the copy fail.
        std::promise<void> gate;
        auto blocker = disk_br->copy_worker().submit([gate = gate.get_future().share()] {
            gate.wait();
        });
        std::vector<std::filesystem::path> files;
        while (files.empty() && Clock::now() < deadline) {
            exchange.progress();
            for (auto const& entry :
                 std::filesystem::recursive_directory_iterator(temp_dir.path()))
            {
                if (entry.is_regular_file()) {
                    files.push_back(entry.path());
                }
            }
            std::this_thread::yield();
        }
        EXPECT_EQ(files.size(), 1) << "the receive buffer was never allocated";
        for (auto const& file : files) {
            std::filesystem::remove(file);
            std::filesystem::create_directory(file);
        }
        gate.set_value();
        blocker.get();

        bool thrown = false;
        while (!thrown && Clock::now() < deadline) {
            try {
                exchange.progress();
            } catch (std::runtime_error const&) {
                thrown = true;
            }
            std::this_thread::yield();
        }
        EXPECT_TRUE(thrown) << "the failed staging copy was not thrown";
        EXPECT_THROW(exchange.progress(), std::runtime_error);
    }
    GlobalEnvironment->barrier();
}

// The receiver stops at the messages a termination marker counts, and leaves the
// sender's next exchange on the same tag alone. The sender sends everything before the
// receiver reads anything, so the metadata tag holds the messages and markers of two
// exchanges back to back.
TEST_F(MetadataPayloadExchangeTest, StopsAtCountedMessages) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr Rank sender = 0;
    constexpr Rank receiver = 1;
    constexpr std::size_t data_size = 4 * test_chunk_size;
    constexpr OpID op_id{50};
    Rank const rank = comm->rank();
    auto const deadline = Clock::now() + std::chrono::seconds{30};

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    auto make_exchange = [&](Rank peer) {
        return std::make_unique<RoutedMetadataPayloadExchange>(
            exchange_comm,
            op_id,
            std::vector<Rank>{peer},
            [this](BufferResource*, std::size_t size) {
                return allocate_receive_buffer(size);
            },
            disk_br.get()
        );
    };
    // Progresses @p exchange until it is idle and returns the messages it received.
    auto drain = [&](RoutedMetadataPayloadExchange& exchange) {
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received;
        while (!exchange.is_idle() && Clock::now() < deadline) {
            exchange.progress();
            for (auto& msg : exchange.recv()) {
                received.push_back(std::move(msg));
            }
            std::ignore = exchange.release_sent();
            std::this_thread::yield();
        }
        EXPECT_TRUE(exchange.is_idle()) << "the exchange did not become idle";
        return received;
    };

    if (rank == sender) {
        // A stages its payload from disk. Nothing has to complete before the receiver
        // reads.
        auto a = make_exchange(receiver);
        a->send(create_disk_message(*disk_br, receiver, {0x0A}, data_size));
        a->finish();
        auto b = make_exchange(receiver);
        b->send(create_test_message(receiver, {0x0B}, data_size));
        b->finish();
        GlobalEnvironment->barrier();
        EXPECT_TRUE(drain(*a).empty());
        EXPECT_TRUE(drain(*b).empty());
    } else if (rank == receiver) {
        // Both termination markers go out first, so the sender's exchanges can finish.
        auto a = make_exchange(sender);
        auto b = make_exchange(sender);
        a->finish();
        b->finish();
        GlobalEnvironment->barrier();

        // Drain both before checking, so neither is destroyed with sends in flight.
        auto from_a = drain(*a);
        auto from_b = drain(*b);
        EXPECT_EQ(from_a.size(), 1);
        if (!from_a.empty()) {
            EXPECT_EQ(from_a[0]->metadata(), std::vector<std::uint8_t>{0x0A});
        }
        EXPECT_EQ(from_b.size(), 1);
        if (!from_b.empty()) {
            EXPECT_EQ(from_b[0]->metadata(), std::vector<std::uint8_t>{0x0B});
        }
    } else {
        GlobalEnvironment->barrier();
    }
}

// A receive buffer the route can't write into, such as a disk-backed one, is filled
// through the receive staging pool, in chunks.
TEST_F(MetadataPayloadExchangeTest, StagesReceiveIntoDisk) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 4 * test_chunk_size + 7;

    TempDir temp_dir;
    auto statistics = Statistics::create();
    auto disk_br = make_disk_br(temp_dir, statistics);
    reset_exchange(disk_allocator(*disk_br), OpID{42}, disk_br.get());
    GlobalEnvironment->barrier();

    comm_interface->send(create_test_message(next_rank, {0x01}, data_size));

    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    EXPECT_EQ(received[0]->metadata(), std::vector<std::uint8_t>{0x01});
    verify_disk_content(*disk_br, received[0]->release_data(), data_size);

    auto const stat = statistics->get_stat("metadata-payload-exchange-staging-receives");
    EXPECT_EQ(stat.count(), 1);
    EXPECT_EQ(stat.value(), data_size);
    EXPECT_EQ(
        statistics->get_stat("metadata-payload-exchange-chunked-transfers").count(), 1
    );
    finish_and_wait();
}

// A payload whose receiver isn't ready only holds back the later payloads to the same
// peer, not the messages to other peers. `finish()` sends the termination marker before
// the held back payload, and the peer still waits for it. The receivers hold back the
// payload by returning no buffer for its size until it is allowed.
TEST_F(MetadataPayloadExchangeTest, StagedSendDoesNotBlockOtherPeers) {
    if (comm->nranks() < 3) {
        GTEST_SKIP() << "Test requires at least 3 ranks";
    }
    Rank const rank = comm->rank();
    Rank const nranks = comm->nranks();
    constexpr std::size_t held_size = 4 * test_chunk_size;
    // Small and in device memory, so it moves right away without a handshake. A rank
    // that has received its message stops progressing at the barrier below.
    constexpr std::size_t other_size = test_chunk_size / 2;

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    bool allow_held = false;
    reset_exchange(
        [&](BufferResource*, std::size_t size) -> std::unique_ptr<Buffer> {
            if (size == held_size && !allow_held) {
                return nullptr;
            }
            return allocate_receive_buffer(size);
        },
        OpID{42},
        disk_br.get()
    );
    GlobalEnvironment->barrier();

    // A staged message to the next rank, and a device message to the rank after it.
    comm_interface->send(
        create_disk_message(*disk_br, (rank + 1) % nranks, {0x01}, held_size)
    );
    comm_interface->send(create_test_message((rank + 2) % nranks, {0x02}, other_size));

    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    EXPECT_EQ(received[0]->peer_rank(), (rank + nranks - 2) % nranks);
    EXPECT_EQ(received[0]->metadata(), std::vector<std::uint8_t>{0x02});
    verify_data_content(received[0]->data(), other_size);
    // The termination markers go out while the held back payloads still wait.
    comm_interface->finish();
    GlobalEnvironment->barrier();
    EXPECT_FALSE(comm_interface->is_idle());

    allow_held = true;
    received = receive(1);
    ASSERT_EQ(received.size(), 1);
    EXPECT_EQ(received[0]->peer_rank(), (rank + nranks - 1) % nranks);
    EXPECT_EQ(received[0]->metadata(), std::vector<std::uint8_t>{0x01});
    verify_data_content(received[0]->data(), held_size);
    finish_and_wait();
}

// Each rank sends payloads in chunks to the next rank and receives them from the
// previous rank with a `TagRoute` directly, without an exchange. Payload `i` starts with
// byte `i`, so a chunk received under the wrong key is detected.
TEST_F(MetadataPayloadExchangeTest, TagRouteMovesPayloads) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    Rank const prev_rank = (comm->rank() + comm->nranks() - 1) % comm->nranks();
    constexpr std::size_t num_payloads = 3;
    constexpr std::size_t num_chunks = 2;
    constexpr std::size_t chunk_size = 128;
    constexpr std::size_t data_size = num_chunks * chunk_size;
    auto const id_of = [](Rank sender, std::size_t i) -> Route::TransferID {
        return (safe_cast<std::uint64_t>(sender) << 32) | i;
    };
    auto const content_of = [](std::size_t i) {
        std::vector<std::uint8_t> ret(data_size);
        std::iota(ret.begin(), ret.end(), static_cast<std::uint8_t>(i));
        return ret;
    };
    auto const make_payload = [&](std::size_t i) {
        std::shared_ptr<Buffer> ret = allocate_receive_buffer(data_size);
        auto const content = content_of(i);
        ret->write_access([&](std::byte* ptr, cuda::stream_ref stream) {
            RAPIDSMPF_CUDA_TRY(
                cuda_memcpy_async(ptr, content.data(), content.size(), stream)
            );
        });
        ret->stream().sync();
        return ret;
    };

    TagRoute route(exchange_comm, Tag{OpID{47}, 1});
    EXPECT_EQ(
        route.transfer_memory_types().size(),
        ADDRESSABLE_MEMORY_TYPES.size() * ADDRESSABLE_MEMORY_TYPES.size()
    );
    EXPECT_TRUE(route.is_idle());
    EXPECT_THROW(
        route.send(next_rank, {id_of(comm->rank(), 0), 0}, nullptr, chunk_size, nullptr),
        std::logic_error
    );
    EXPECT_THROW(
        route.recv(prev_rank, {id_of(prev_rank, 0), 0}, nullptr, chunk_size, nullptr),
        std::logic_error
    );

    std::vector<std::shared_ptr<Buffer>> payloads;
    std::vector<std::shared_ptr<Buffer>> receive_buffers;
    for (std::size_t i = 0; i < num_payloads; ++i) {
        auto payload = payloads.emplace_back(make_payload(i));
        auto receive_buffer =
            receive_buffers.emplace_back(allocate_receive_buffer(data_size));
        auto* dst = receive_buffer->exclusive_data_access();
        for (std::uint64_t c = 0; c < num_chunks; ++c) {
            route.send(
                next_rank,
                {id_of(comm->rank(), i), c},
                payload->data() + c * chunk_size,
                chunk_size,
                payload
            );
            route.recv(
                prev_rank,
                {id_of(prev_rank, i), c},
                dst + c * chunk_size,
                chunk_size,
                receive_buffer
            );
        }
    }
    EXPECT_FALSE(route.is_idle());

    std::vector<Route::ChunkKey> sent;
    std::vector<Route::ChunkKey> received;
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
    while (!route.is_idle() && std::chrono::steady_clock::now() < deadline) {
        auto completed = route.progress();
        std::ranges::move(completed.sent, std::back_inserter(sent));
        std::ranges::move(completed.received, std::back_inserter(received));
        std::this_thread::yield();
    }
    ASSERT_TRUE(route.is_idle());
    ASSERT_EQ(sent.size(), num_payloads * num_chunks);
    ASSERT_EQ(received.size(), num_payloads * num_chunks);
    auto const by_key = [](Route::ChunkKey const& a, Route::ChunkKey const& b) {
        return std::tie(a.id, a.chunk) < std::tie(b.id, b.chunk);
    };
    std::ranges::sort(sent, by_key);
    std::ranges::sort(received, by_key);
    for (std::size_t i = 0; i < num_payloads; ++i) {
        for (std::uint64_t c = 0; c < num_chunks; ++c) {
            auto const k = i * num_chunks + c;
            EXPECT_EQ(sent[k], (Route::ChunkKey{id_of(comm->rank(), i), c}));
            EXPECT_EQ(received[k], (Route::ChunkKey{id_of(prev_rank, i), c}));
        }
        // Completed transfers no longer hold their buffers.
        EXPECT_EQ(payloads[i].use_count(), 1);
        EXPECT_EQ(receive_buffers[i].use_count(), 1);
        receive_buffers[i]->unlock();
        std::vector<std::uint8_t> content(data_size);
        RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(
            content.data(),
            receive_buffers[i]->data(),
            data_size,
            receive_buffers[i]->stream()
        ));
        receive_buffers[i]->stream().sync();
        EXPECT_EQ(content, content_of(i)) << "payload " << i;
    }
}

TEST_F(MetadataPayloadExchangeTest, AllRemoteRanks) {
    auto const ranks = all_remote_ranks(*comm);
    ASSERT_EQ(ranks.size(), safe_cast<std::size_t>(comm->nranks() - 1));
    EXPECT_TRUE(std::ranges::is_sorted(ranks));
    EXPECT_EQ(std::ranges::find(ranks, comm->rank()), ranks.end());
}

TEST_F(MetadataPayloadExchangeTest, RejectsInvalidPeers) {
    AllocateBufferFn const allocate_fn = [this](BufferResource*, std::size_t size) {
        return allocate_receive_buffer(size);
    };
    auto const make = [&](std::vector<Rank> peers) {
        return RoutedMetadataPayloadExchange(
            GlobalEnvironment->comm_, OpID{44}, std::move(peers), allocate_fn, br.get()
        );
    };
    EXPECT_THROW(make({comm->rank()}), std::invalid_argument);
    EXPECT_THROW(make({-1}), std::out_of_range);
    EXPECT_THROW(make({comm->nranks()}), std::out_of_range);
    if (comm->nranks() > 1) {
        Rank const next_rank = (comm->rank() + 1) % comm->nranks();
        EXPECT_THROW(make({next_rank, next_rank}), std::invalid_argument);
    }
}

TEST_F(MetadataPayloadExchangeTest, RejectsSendToNonPeer) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    reset_exchange(
        [this](BufferResource*, std::size_t size) {
            return allocate_receive_buffer(size);
        },
        OpID{44},
        nullptr,
        std::vector<Rank>{}
    );
    EXPECT_THROW(
        comm_interface->send(create_test_message(next_rank, {0x01}, 64)),
        std::invalid_argument
    );
    EXPECT_TRUE(comm_interface->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, RingPeers) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    Rank const prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    constexpr int num_messages = 3;
    constexpr std::size_t data_size = 256;

    // Messages only go to the next rank, but the previous rank is also a peer, so it
    // takes part in the termination.
    std::vector<Rank> peers{next_rank};
    if (prev_rank != next_rank) {
        peers.push_back(prev_rank);
    }
    reset_exchange(
        [this](BufferResource*, std::size_t size) {
            return allocate_receive_buffer(size);
        },
        OpID{45},
        nullptr,
        std::move(peers)
    );
    GlobalEnvironment->barrier();

    for (int i = 0; i < num_messages; ++i) {
        comm_interface->send(
            create_test_message(next_rank, {static_cast<std::uint8_t>(i)}, data_size)
        );
    }
    comm_interface->finish();
    auto received = receive(num_messages);
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->peer_rank(), prev_rank);
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        verify_data_content(received[i]->data(), data_size);
    }
    wait_for_communication_complete();
    comm_interface->progress();
    EXPECT_TRUE(comm_interface->recv().empty());
}

TEST_F(MetadataPayloadExchangeTest, SparsePeers) {
    // Ranks only exchange messages with the other ranks of the same parity. With two
    // ranks, every rank has no peers.
    std::vector<Rank> peers;
    for (Rank r = comm->rank() % 2; r < comm->nranks(); r += 2) {
        if (r != comm->rank()) {
            peers.push_back(r);
        }
    }
    reset_exchange(
        [this](BufferResource*, std::size_t size) {
            return allocate_receive_buffer(size);
        },
        OpID{46},
        nullptr,
        peers
    );
    GlobalEnvironment->barrier();

    for (Rank peer : peers) {
        comm_interface->send(
            create_test_message(peer, {static_cast<std::uint8_t>(comm->rank())}, 128)
        );
    }
    comm_interface->finish();
    auto received = receive(peers.size());
    ASSERT_EQ(received.size(), peers.size());
    std::vector<Rank> sources;
    for (auto const& msg : received) {
        sources.push_back(msg->peer_rank());
        EXPECT_EQ(
            msg->metadata(), std::vector{static_cast<std::uint8_t>(msg->peer_rank())}
        );
        verify_data_content(msg->data(), 128);
    }
    std::ranges::sort(sources);
    EXPECT_EQ(sources, peers);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, RetainsMessageAfterSend) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 512;
    using AfterSend = MetadataPayloadExchange::AfterSend;

    // Messages 0 and 2 have a payload, message 1 has none, and message 3 is
    // discarded.
    auto const make_message =
        [&](std::uint8_t i, std::size_t size, AfterSend after_send) {
            auto msg = create_test_message(next_rank, {i}, size);
            return std::make_unique<MetadataPayloadExchange::Message>(
                next_rank, msg->release_metadata(), msg->release_data(), after_send
            );
        };
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(make_message(0, data_size, AfterSend::RETAIN));
    messages.push_back(make_message(1, 0, AfterSend::RETAIN));
    messages.push_back(make_message(2, 2 * data_size, AfterSend::RETAIN));
    messages.push_back(make_message(3, data_size, AfterSend::DISCARD));
    comm_interface->send(std::move(messages));

    auto received = receive(4);
    auto sent = release_sent(3);
    ASSERT_EQ(sent.size(), 3);
    for (std::uint8_t i = 0; i < 3; ++i) {
        EXPECT_EQ(sent[i]->peer_rank(), next_rank);
        EXPECT_EQ(sent[i]->metadata(), std::vector{i});
    }
    verify_data_content(sent[0]->data(), data_size);
    EXPECT_EQ(sent[1]->data(), nullptr);
    verify_data_content(sent[2]->data(), 2 * data_size);

    ASSERT_EQ(received.size(), 4);
    for (std::uint8_t i = 0; i < 4; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{i});
    }
    wait_for_communication_complete();
    EXPECT_TRUE(comm_interface->release_sent().empty());
}

TEST_F(MetadataPayloadExchangeTest, IsNotIdleUntilReceivedMessageIsReturned) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();

    comm_interface->send(create_test_message(next_rank, {0x01}, 64));
    comm_interface->finish();
    // After finish(), the exchange is busy until the message has arrived, and then
    // until recv() has returned it.
    for (int i = 0; i < 100; ++i) {
        comm_interface->progress();
        ASSERT_FALSE(comm_interface->is_idle());
        std::this_thread::yield();
    }
    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, IsNotIdleUntilRetainedMessageIsReleased) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();

    auto msg = create_test_message(next_rank, {0x01}, 64);
    comm_interface->send(
        std::make_unique<MetadataPayloadExchange::Message>(
            next_rank,
            msg->release_metadata(),
            msg->release_data(),
            MetadataPayloadExchange::AfterSend::RETAIN
        )
    );
    auto received = receive(1);
    // Once every rank has received its message, every send has delivered its data,
    // so progress() detects the completed send. The exchange must stay busy until
    // the retained message is released.
    GlobalEnvironment->barrier();
    for (int i = 0; i < 100; ++i) {
        comm_interface->progress();
        ASSERT_FALSE(comm_interface->is_idle());
        std::this_thread::yield();
    }
    auto sent = release_sent(1);
    ASSERT_EQ(sent.size(), 1);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, RejectsEmptyAllocator) {
    EXPECT_THROW(
        RoutedMetadataPayloadExchange(
            GlobalEnvironment->comm_,
            OpID{44},
            all_remote_ranks(*comm),
            AllocateBufferFn{},
            br.get()
        ),
        std::invalid_argument
    );
}

// A payload larger than the staging chunk size waits for the receiver's clear to send,
// and then moves whole when neither side stages it.
TEST_F(MetadataPayloadExchangeTest, MovesLargePayloadWhole) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 4 * test_chunk_size + 7;

    TempDir temp_dir;
    auto statistics = Statistics::create();
    auto disk_br = make_disk_br(temp_dir, statistics);
    reset_exchange(
        [this](BufferResource*, std::size_t size) {
            return allocate_receive_buffer(size);
        },
        OpID{42},
        disk_br.get()
    );
    GlobalEnvironment->barrier();

    comm_interface->send(create_test_message(next_rank, {0x01}, data_size));
    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    EXPECT_EQ(received[0]->data()->mem_type(), MemoryType::DEVICE);
    verify_data_content(received[0]->data(), data_size);
    finish_and_wait();

    EXPECT_EQ(statistics->get_stat("metadata-payload-exchange-cts-wait").count(), 1);
    EXPECT_FALSE(statistics->has_stat("metadata-payload-exchange-chunked-transfers"));
}

// A payload on disk moves into a receive buffer on disk, staged on both sides.
TEST_F(MetadataPayloadExchangeTest, StagesFromDiskToDisk) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 5 * test_chunk_size + 3;

    TempDir temp_dir;
    auto statistics = Statistics::create();
    auto disk_br = make_disk_br(temp_dir, statistics);
    reset_exchange(disk_allocator(*disk_br), OpID{42}, disk_br.get());
    GlobalEnvironment->barrier();

    comm_interface->send(create_disk_message(*disk_br, next_rank, {0x01}, data_size));
    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    verify_disk_content(*disk_br, received[0]->release_data(), data_size);
    finish_and_wait();

    EXPECT_EQ(statistics->get_stat("metadata-payload-exchange-staging-sends").count(), 1);
    EXPECT_EQ(
        statistics->get_stat("metadata-payload-exchange-staging-receives").count(), 1
    );
}

// Many staged messages, small and large, to and from every peer share staging pools
// of a single buffer each, and all arrive intact and in order.
TEST_F(MetadataPayloadExchangeTest, StagedMessagesShareOneBufferPools) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr int num_messages = 6;
    auto const size_of = [](int i) {
        return i % 2 == 0 ? test_chunk_size / 2 : 3 * test_chunk_size + 5;
    };

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir, Statistics::disabled(), 1);
    reset_exchange(disk_allocator(*disk_br), OpID{42}, disk_br.get());
    GlobalEnvironment->barrier();

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    for (Rank peer : all_remote_ranks(*comm)) {
        for (int i = 0; i < num_messages; ++i) {
            messages.push_back(create_disk_message(
                *disk_br, peer, {static_cast<std::uint8_t>(i)}, size_of(i)
            ));
        }
    }
    comm_interface->send(std::move(messages));

    auto received = receive(safe_cast<std::size_t>(num_messages * (comm->nranks() - 1)));
    std::map<Rank, int> next_from;
    for (auto& message : received) {
        auto const i = next_from[message->peer_rank()]++;
        EXPECT_EQ(message->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        verify_disk_content(*disk_br, message->release_data(), size_of(i));
    }
    finish_and_wait();
}

// A peer with a different staging chunk size is rejected. Rank 1 uses twice the chunk
// size of rank 0, and rank 0 sends a payload that waits for a clear to send, so nothing
// is in flight once rank 1 has thrown. Other ranks take no part.
TEST_F(MetadataPayloadExchangeTest, RejectsDifferentChunkSize) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr Rank sender = 0;
    constexpr Rank receiver = 1;
    Rank const rank = comm->rank();
    auto const chunk_br = BufferResource::create(
        *mr,
        PinnedMemoryDisabled,
        {},
        std::nullopt,
        std::make_shared<StreamPool>(1),
        Statistics::disabled(),
        std::nullopt,
        std::chrono::milliseconds{100},
        AllowOverbooking::YES,
        1000000,
        1000000,
        rank == sender ? test_chunk_size : 2 * test_chunk_size
    );
    std::optional<RoutedMetadataPayloadExchange> exchange;
    if (rank == sender || rank == receiver) {
        exchange.emplace(
            exchange_comm,
            OpID{49},
            std::vector<Rank>{rank == sender ? receiver : sender},
            [this](BufferResource*, std::size_t size) {
                return allocate_receive_buffer(size);
            },
            chunk_br.get()
        );
    }
    GlobalEnvironment->barrier();
    if (rank == sender) {
        exchange->send(create_test_message(receiver, {0x01}, 4 * test_chunk_size));
        exchange->progress();
    } else if (rank == receiver) {
        bool thrown = false;
        auto const deadline = Clock::now() + std::chrono::seconds{30};
        while (!thrown && Clock::now() < deadline) {
            try {
                exchange->progress();
            } catch (std::invalid_argument const&) {
                thrown = true;
            }
            std::this_thread::yield();
        }
        EXPECT_TRUE(thrown) << "the different chunk size was not rejected";
    }
    GlobalEnvironment->barrier();
    if (rank == sender) {
        // The receiver has the metadata, so this observes the completion of its send.
        exchange->progress();
    }
    GlobalEnvironment->barrier();
}

// A payload that needs staging can't be sent without staging pools.
TEST_F(MetadataPayloadExchangeTest, StagingWithoutPoolsThrows) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir, Statistics::disabled(), 0);
    reset_exchange(
        [this](BufferResource*, std::size_t size) {
            return allocate_receive_buffer(size);
        },
        OpID{42},
        disk_br.get()
    );
    EXPECT_THROW(
        comm_interface->send(create_disk_message(*disk_br, next_rank, {0x01}, 64)),
        std::logic_error
    );
}

// The default allocator takes the first memory type with room, down to disk, and
// throws if none has room.
TEST_F(MetadataPayloadExchangeTest, FirstFitAllocatorFallsBackToDisk) {
    TempDir temp_dir;
    std::unordered_map<MemoryType, std::int64_t> const full{
        {MemoryType::DEVICE, 0}, {MemoryType::HOST, 0}
    };
    auto disk_br = make_disk_br(temp_dir, Statistics::disabled(), 0, full);
    FirstFitAllocator allocate;
    auto buffer = allocate(disk_br.get(), 64);
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(buffer->mem_type(), MemoryType::DISK);
    EXPECT_EQ(buffer->size, 64);

    // Without disk, nothing has room.
    auto full_br = BufferResource::create(*mr, PinnedMemoryDisabled, full);
    EXPECT_THROW(std::ignore = allocate(full_br.get(), 64), rapidsmpf::reservation_error);

    auto device = allocate(br.get(), 64);
    ASSERT_NE(device, nullptr);
    EXPECT_EQ(device->mem_type(), MemoryType::DEVICE);
}
