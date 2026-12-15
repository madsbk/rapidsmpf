/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <gtest/gtest.h>

#include <rmm/mr/cuda_memory_resource.hpp>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/staging_pool.hpp>

using namespace rapidsmpf;

namespace {

/// Create a buffer resource with staging pools of @p num_buffers buffers of
/// @p chunk_size bytes, and the given host memory limit.
std::shared_ptr<BufferResource> make_br(
    rmm::mr::cuda_memory_resource& mr,
    std::size_t chunk_size,
    std::size_t num_buffers,
    std::optional<std::int64_t> host_limit = std::nullopt
) {
    std::unordered_map<MemoryType, std::int64_t> limits;
    if (host_limit.has_value()) {
        limits[MemoryType::HOST] = *host_limit;
    }
    return BufferResource::create(
        mr,
        PinnedMemoryDisabled,
        std::move(limits),
        std::nullopt,
        std::make_shared<StreamPool>(1),
        Statistics::disabled(),
        std::nullopt,
        std::chrono::milliseconds{100},
        AllowOverbooking::YES,
        1000000,
        1000000,
        chunk_size,
        num_buffers
    );
}

}  // namespace

TEST(StagingPool, DisabledByDefault) {
    rmm::mr::cuda_memory_resource mr;
    auto br = BufferResource::create(mr);
    EXPECT_EQ(br->send_staging_pool(), nullptr);
    EXPECT_EQ(br->recv_staging_pool(), nullptr);
    EXPECT_EQ(br->staging_chunk_size(), std::size_t{16} << 20);
}

TEST(StagingPool, AcquiresAndReleasesBuffers) {
    rmm::mr::cuda_memory_resource mr;
    auto br = make_br(mr, 64, 2);
    ASSERT_NE(br->send_staging_pool(), nullptr);
    ASSERT_NE(br->recv_staging_pool(), nullptr);
    auto& pool = *br->send_staging_pool();
    EXPECT_EQ(pool.buffer_size(), 64);
    EXPECT_EQ(pool.num_buffers(), 2);
    EXPECT_EQ(pool.mem_type(), MemoryType::HOST);

    auto a = pool.try_acquire();
    auto b = pool.try_acquire();
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(a->size, 64);
    EXPECT_TRUE(a->is_latest_write_done());
    EXPECT_EQ(pool.try_acquire(), nullptr);

    pool.release(std::move(a));
    auto c = pool.try_acquire();
    EXPECT_NE(c, nullptr);
    pool.release(std::move(b));
    pool.release(std::move(c));
    EXPECT_THROW(pool.release(nullptr), std::invalid_argument);
}

TEST(StagingPool, ReservesMemoryWhenCreated) {
    rmm::mr::cuda_memory_resource mr;
    constexpr std::int64_t host_limit = 1 << 20;
    auto without = make_br(mr, 64, 0, host_limit);
    auto with = make_br(mr, 64, 2, host_limit);
    // Two pools of two buffers of 64 bytes.
    EXPECT_EQ(
        without->memory_available_for_reservation(MemoryType::HOST)
            - with->memory_available_for_reservation(MemoryType::HOST),
        2 * 2 * 64
    );
}

TEST(StagingPool, CreatingFailsIfThePoolsDoNotFit) {
    rmm::mr::cuda_memory_resource mr;
    EXPECT_THROW(std::ignore = make_br(mr, 64, 2, 100), rapidsmpf::reservation_error);
    EXPECT_THROW(std::ignore = make_br(mr, 0, 2), std::invalid_argument);
}

TEST(StagingPool, FromOptions) {
    rmm::mr::cuda_memory_resource mr;
    auto defaults = BufferResource::from_options(mr, config::Options{});
    EXPECT_EQ(defaults->staging_chunk_size(), std::size_t{16} << 20);
    ASSERT_NE(defaults->send_staging_pool(), nullptr);
    EXPECT_EQ(defaults->send_staging_pool()->num_buffers(), 4);

    auto br = BufferResource::from_options(
        mr,
        config::Options{std::unordered_map<std::string, std::string>{
            {"staging_chunk_size", "1KiB"}, {"staging_pool_buffers", "3"}
        }}
    );
    EXPECT_EQ(br->staging_chunk_size(), 1024);
    ASSERT_NE(br->recv_staging_pool(), nullptr);
    EXPECT_EQ(br->recv_staging_pool()->buffer_size(), 1024);
    EXPECT_EQ(br->recv_staging_pool()->num_buffers(), 3);

    auto disabled = BufferResource::from_options(
        mr,
        config::Options{
            std::unordered_map<std::string, std::string>{{"staging_pool_buffers", "0"}}
        }
    );
    EXPECT_EQ(disabled->send_staging_pool(), nullptr);

    EXPECT_THROW(
        std::ignore = BufferResource::from_options(
            mr,
            config::Options{
                std::unordered_map<std::string, std::string>{{"staging_chunk_size", "0"}}
            }
        ),
        std::invalid_argument
    );
}
