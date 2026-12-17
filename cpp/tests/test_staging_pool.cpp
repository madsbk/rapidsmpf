/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include <rmm/mr/cuda_memory_resource.hpp>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>
#include <rapidsmpf/memory/staging_pool.hpp>

#include "utils.hpp"

using namespace rapidsmpf;

namespace {

/// Create a buffer resource with staging pools of @p num_buffers buffers of
/// @p chunk_size bytes, and the given host memory limit.
std::shared_ptr<BufferResource> make_br(
    rmm::mr::cuda_memory_resource& mr,
    std::size_t chunk_size,
    std::size_t num_buffers,
    std::optional<std::int64_t> host_limit = std::nullopt,
    std::optional<PinnedPoolProperties> pinned = PinnedMemoryDisabled
) {
    std::unordered_map<MemoryType, std::int64_t> limits;
    if (host_limit.has_value()) {
        limits[MemoryType::HOST] = *host_limit;
    }
    return BufferResource::create(
        mr,
        pinned,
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
    EXPECT_EQ(br->staging_pools().send(), nullptr);
    EXPECT_EQ(br->staging_pools().recv(), nullptr);
    EXPECT_EQ(br->staging_pools().chunk_size(), std::size_t{16} << 20);
}

TEST(StagingPool, AcquiresAndGivesBackBuffers) {
    rmm::mr::cuda_memory_resource mr;
    auto br = make_br(mr, 64, 2);
    ASSERT_NE(br->staging_pools().send(), nullptr);
    ASSERT_NE(br->staging_pools().recv(), nullptr);
    auto& pool = *br->staging_pools().send();
    EXPECT_EQ(pool.buffer_size(), 64);
    EXPECT_EQ(pool.num_buffers(), 2);
    EXPECT_EQ(pool.mem_type(), MemoryType::HOST);

    auto a = pool.try_acquire();
    auto b = pool.try_acquire();
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(a->size, 64);
    EXPECT_EQ(a->stream(), br->stream_pool()->get_stream(0));
    EXPECT_TRUE(a->is_latest_write_done());
    EXPECT_NE(a->data(), b->data());
    EXPECT_EQ(pool.try_acquire(), nullptr);

    // Destroying a buffer gives it back, once the work on its stream is done.
    auto const* data = a->data();
    auto const stream = a->stream();
    a.reset();
    stream.sync();
    auto c = pool.try_acquire();
    ASSERT_NE(c, nullptr);
    EXPECT_EQ(c->data(), data);

    // The receive pool is separate.
    auto r = br->staging_pools().recv()->try_acquire();
    ASSERT_NE(r, nullptr);
    EXPECT_NE(r->data(), b->data());
    EXPECT_NE(r->data(), c->data());
}

// A taken buffer keeps its pool alive, but not the buffer resource, and stays valid
// after the buffer resource is destroyed.
TEST(StagingPool, TakenBufferOutlivesTheBufferResource) {
    rmm::mr::cuda_memory_resource mr;
    for (bool pinned : {false, true}) {
        if (pinned && !is_pinned_memory_resources_supported()) {
            continue;
        }
        auto br = make_br(
            mr,
            64,
            2,
            std::nullopt,
            pinned ? std::optional{PinnedPoolProperties{}} : PinnedMemoryDisabled
        );
        std::weak_ptr<BufferResource> weak = br;
        auto buffer = br->staging_pools().send()->try_acquire();
        ASSERT_NE(buffer, nullptr) << "pinned=" << pinned;
        EXPECT_EQ(
            buffer->mem_type(), pinned ? MemoryType::PINNED_HOST : MemoryType::HOST
        );
        br.reset();
        EXPECT_TRUE(weak.expired()) << "pinned=" << pinned;

        std::vector<std::uint8_t> const pattern(64, 42);
        buffer->write_access([&](std::byte* data, cuda::stream_ref stream) {
            RAPIDSMPF_CUDA_TRY(
                cuda_memcpy_async(data, pattern.data(), pattern.size(), stream)
            );
        });
        buffer->stream().sync();
        std::vector<std::uint8_t> copy(64);
        std::memcpy(copy.data(), buffer->data(), copy.size());
        EXPECT_EQ(copy, pattern) << "pinned=" << pinned;
        buffer.reset();
    }
}

TEST(StagingPool, CreateRejectsInvalidReservations) {
    rmm::mr::cuda_memory_resource mr;
    auto br = make_br(mr, 64, 0);
    auto reserve = [&](MemoryType mem_type, std::size_t size) {
        return br->reserve(mem_type, size, AllowOverbooking::YES).first;
    };
    EXPECT_THROW(
        std::ignore = StagingPool::create(reserve(MemoryType::DEVICE, 512), 64, 2),
        std::invalid_argument
    );
    EXPECT_THROW(
        std::ignore = StagingPool::create(reserve(MemoryType::HOST, 127), 64, 2),
        std::invalid_argument
    );
    // The size of all buffers would overflow.
    EXPECT_THROW(
        std::ignore = StagingPool::create(
            reserve(MemoryType::HOST, 512), std::numeric_limits<std::size_t>::max(), 1
        ),
        std::invalid_argument
    );
    EXPECT_THROW(
        std::ignore = StagingPools(
            reserve(MemoryType::HOST, 1024), std::numeric_limits<std::size_t>::max(), 1
        ),
        std::invalid_argument
    );
    EXPECT_NE(StagingPool::create(reserve(MemoryType::HOST, 128), 64, 2), nullptr);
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
    EXPECT_EQ(StagingPools::memory_size(64, 2), 2 * 2 * 64);
}

TEST(StagingPool, AlignsBuffers) {
    rmm::mr::cuda_memory_resource mr;
    auto br = make_br(mr, 1000, 2);
    auto& pool = *br->staging_pools().send();
    auto a = pool.try_acquire();
    auto b = pool.try_acquire();
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    for (auto const* buffer : {a.get(), b.get()}) {
        EXPECT_EQ(
            reinterpret_cast<std::uintptr_t>(buffer->data())
                % StagingPool::buffer_alignment,
            0
        );
    }
}

// A taken buffer is ready, also while its stream has other work queued.
TEST(StagingPool, TakenBufferIsReadyWhileItsStreamIsBusy) {
    rmm::mr::cuda_memory_resource mr;
    auto br = make_br(mr, 64, 2);
    auto& pool = *br->staging_pools().send();
    // The stream pool has a single stream, so every buffer uses it.
    auto const stream = br->stream_pool()->get_stream(0);
    StreamBlocker const blocker{stream};
    auto buffer = pool.try_acquire();
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(buffer->stream(), stream);
    EXPECT_TRUE(buffer->is_latest_write_done());
}

// Destroying a buffer doesn't wait for its stream, and the pool hands its memory out
// again only once the work queued on its stream up to then is done.
TEST(StagingPool, GivenBackBufferIsReusedOnceItsStreamIsDone) {
    rmm::mr::cuda_memory_resource mr;
    auto br = make_br(mr, 64, 1);
    auto& pool = *br->staging_pools().send();
    auto const stream = br->stream_pool()->get_stream(0);
    auto buffer = pool.try_acquire();
    ASSERT_NE(buffer, nullptr);
    auto const* data = buffer->data();
    {
        StreamBlocker const blocker{stream};
        buffer.reset();
        EXPECT_EQ(pool.try_acquire(), nullptr);
    }  // `blocker` unblocks and synchronizes `stream`.
    buffer = pool.try_acquire();
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(buffer->data(), data);
}

TEST(StagingPool, CreatingFailsIfThePoolsDoNotFit) {
    rmm::mr::cuda_memory_resource mr;
    EXPECT_THROW(std::ignore = make_br(mr, 64, 2, 100), rapidsmpf::reservation_error);
    EXPECT_THROW(std::ignore = make_br(mr, 0, 2), std::invalid_argument);
}

TEST(StagingPool, FromOptions) {
    rmm::mr::cuda_memory_resource mr;
    auto defaults = BufferResource::from_options(mr, config::Options{});
    EXPECT_EQ(defaults->staging_pools().chunk_size(), std::size_t{16} << 20);
    EXPECT_EQ(defaults->staging_pools().send(), nullptr);

    auto br = BufferResource::from_options(
        mr,
        config::Options{std::unordered_map<std::string, std::string>{
            {"staging_pool_chunk_size", "1KiB"}, {"staging_pool_num_chunks", "3"}
        }}
    );
    EXPECT_EQ(br->staging_pools().chunk_size(), 1024);
    ASSERT_NE(br->staging_pools().recv(), nullptr);
    EXPECT_EQ(br->staging_pools().recv()->buffer_size(), 1024);
    EXPECT_EQ(br->staging_pools().recv()->num_buffers(), 3);

    auto disabled = BufferResource::from_options(
        mr,
        config::Options{
            std::unordered_map<std::string, std::string>{{"staging_pool_num_chunks", "0"}}
        }
    );
    EXPECT_EQ(disabled->staging_pools().send(), nullptr);

    EXPECT_THROW(
        std::ignore = BufferResource::from_options(
            mr,
            config::Options{std::unordered_map<std::string, std::string>{
                {"staging_pool_chunk_size", "0"}
            }}
        ),
        std::invalid_argument
    );
}

TEST(StagingPool, PrefersPinnedHostMemory) {
    if (!is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "Pinned host memory is not supported";
    }
    rmm::mr::cuda_memory_resource mr;
    auto br = make_br(mr, 64, 2, std::nullopt, PinnedPoolProperties{});
    ASSERT_NE(br->staging_pools().send(), nullptr);
    EXPECT_EQ(br->staging_pools().send()->mem_type(), MemoryType::PINNED_HOST);
    EXPECT_EQ(br->staging_pools().recv()->mem_type(), MemoryType::PINNED_HOST);
}

TEST(StagingPool, RejectsPoolsLargerThanInt64) {
    rmm::mr::cuda_memory_resource mr;
    auto const chunk_size =
        static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) / 2 + 1;
    EXPECT_THROW(std::ignore = make_br(mr, chunk_size, 1), std::invalid_argument);
}

// The buffer resource owns its staging pools, so their buffers must not keep it alive,
// or it would never be destroyed.
TEST(StagingPool, BufferResourceIsDestroyed) {
    rmm::mr::cuda_memory_resource mr;
    for (std::size_t num_chunks : {0, 2}) {
        auto br = make_br(mr, 64, num_chunks);
        std::weak_ptr<BufferResource> weak = br;
        br.reset();
        EXPECT_TRUE(weak.expired()) << "num_chunks=" << num_chunks;
    }
}

TEST(StagingPool, PinnedBufferResourceIsDestroyed) {
    if (!is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "Pinned host memory is not supported";
    }
    rmm::mr::cuda_memory_resource mr;
    auto br = make_br(mr, 64, 2, std::nullopt, PinnedPoolProperties{});
    std::weak_ptr<BufferResource> weak = br;
    br.reset();
    EXPECT_TRUE(weak.expired());
}
