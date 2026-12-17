/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include <cuda_runtime_api.h>

#include <rapidsmpf/cuda_event.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/host_buffer.hpp>
#include <rapidsmpf/memory/host_memory_resource.hpp>
#include <rapidsmpf/memory/pinned_memory_resource.hpp>
#include <rapidsmpf/memory/staging_pool.hpp>
#include <rapidsmpf/utils/string.hpp>

namespace rapidsmpf {

namespace {
/// The allocator state of `HostMemoryResource`, without its back-reference.
using HostAllocator = cuda::mr::shared_resource<
    detail::RmmResourceAdaptorImpl<detail::HostMemoryResourceImpl>>;
/// The allocator state of `PinnedMemoryResource`, without its back-reference.
using PinnedAllocator =
    cuda::mr::shared_resource<detail::RmmResourceAdaptorImpl<cuda::pinned_memory_pool>>;

static_assert(std::is_base_of_v<HostAllocator, HostMemoryResource>);
static_assert(std::is_base_of_v<PinnedAllocator, PinnedMemoryResource>);
static_assert(!std::is_base_of_v<BackRefMixin<BufferResource>, HostAllocator>);
static_assert(!std::is_base_of_v<BackRefMixin<BufferResource>, PinnedAllocator>);
}  // namespace

/**
 * @brief The memory resource taken buffers are allocated from.
 *
 * Allocating takes a free slot of the pool, and deallocating gives it back without
 * blocking. A copy keeps the pool alive.
 */
class StagingPool::Resource {
  public:
    explicit Resource(std::shared_ptr<StagingPool> pool) noexcept
        : pool_{std::move(pool)} {}

    void* allocate(cuda::stream_ref, std::size_t size, std::size_t alignment) {
        RAPIDSMPF_EXPECTS(
            size == pool_->buffer_size_ && alignment <= buffer_alignment,
            "a staging pool only allocates buffers of its buffer size and alignment",
            std::invalid_argument
        );
        return pool_->take_slot();
    }

    void deallocate(
        cuda::stream_ref stream, void* ptr, std::size_t, std::size_t
    ) noexcept {
        pool_->give_back_slot(ptr, stream);
    }

    void* allocate_sync(std::size_t, std::size_t) {
        RAPIDSMPF_FAIL(
            "only stream-ordered allocation is supported by a staging pool",
            std::invalid_argument
        );
    }

    void deallocate_sync(void*, std::size_t, std::size_t) {
        RAPIDSMPF_FAIL(
            "only stream-ordered allocation is supported by a staging pool",
            std::invalid_argument
        );
    }

    [[nodiscard]] bool operator==(Resource const& other) const noexcept {
        return pool_ == other.pool_;
    }

    friend void get_property(Resource const&, cuda::mr::host_accessible) noexcept {}

  private:
    std::shared_ptr<StagingPool> pool_;
};

std::shared_ptr<StagingPool> StagingPool::create(
    MemoryReservation reservation, std::size_t buffer_size, std::size_t num_buffers
) {
    auto* br = reservation.br();
    RAPIDSMPF_EXPECTS(br != nullptr, "the reservation has no buffer resource");
    RAPIDSMPF_EXPECTS(
        buffer_size > 0 && num_buffers > 0,
        "a staging pool needs at least one buffer of at least one byte",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        buffer_size <= reservation.size() / num_buffers,
        "the reservation of a staging pool is too small",
        std::invalid_argument
    );
    // A copy of the allocator state of the memory resource of the buffer resource. It
    // is the base of the memory resource without its back-reference, so it doesn't
    // keep the buffer resource alive, and the buffer resource can own the pool.
    auto const mem_type = reservation.mem_type();
    cuda::mr::any_host_resource mr = [&]() -> cuda::mr::any_host_resource {
        switch (mem_type) {
        case MemoryType::HOST:
            return HostAllocator{br->host_mr_adaptor()};
        case MemoryType::PINNED_HOST:
            {
                auto pinned = br->try_pinned_mr();
                RAPIDSMPF_EXPECTS(
                    pinned.has_value(),
                    "pinned host memory is disabled",
                    std::invalid_argument
                );
                return PinnedAllocator{*pinned};
            }
        default:
            RAPIDSMPF_FAIL(
                "a staging pool supports only host and pinned host memory",
                std::invalid_argument
            );
        }
    }();
    std::shared_ptr<StagingPool> ret{new StagingPool(
        mem_type, std::move(mr), br->stream_pool(), buffer_size, num_buffers
    )};
    std::ignore = br->release(reservation, memory_size(buffer_size, num_buffers));
    return ret;
}

StagingPool::StagingPool(
    MemoryType mem_type,
    cuda::mr::any_host_resource mr,
    std::shared_ptr<StreamPool> stream_pool,
    std::size_t buffer_size,
    std::size_t num_buffers
)
    : buffer_size_{buffer_size},
      num_buffers_{num_buffers},
      mem_type_{mem_type},
      stream_pool_{std::move(stream_pool)},
      mr_{std::move(mr)} {
    RAPIDSMPF_EXPECTS(stream_pool_ != nullptr, "the stream pool cannot be NULL");
    buffers_.reserve(num_buffers_);
    events_.reserve(num_buffers_);
    free_.reserve(num_buffers_);
    pending_.reserve(num_buffers_);
    auto const stream = stream_pool_->get_stream();
    try {
        for (std::size_t i = 0; i < num_buffers_; ++i) {
            buffers_.push_back(mr_.allocate(stream, buffer_size_, buffer_alignment));
            index_.emplace(buffers_.back(), i);
            events_.emplace_back();
            free_.push_back(i);
        }
        // Taken buffers have no pending write, see `try_acquire()`.
        stream.sync();
    } catch (...) {
        // The destructor doesn't run if the constructor throws.
        for (auto* buffer : buffers_) {
            mr_.deallocate(stream, buffer, buffer_size_, buffer_alignment);
        }
        throw;
    }
}

StagingPool::~StagingPool() noexcept {
    // Taken buffers keep the pool alive, so all buffers are free or given back. Wait for
    // the work on the given back ones.
    for (auto const i : pending_) {
        events_[i].host_wait();
    }
    auto const stream = stream_pool_->get_stream();
    for (auto* buffer : buffers_) {
        mr_.deallocate(stream, buffer, buffer_size_, buffer_alignment);
    }
    RAPIDSMPF_CUDA_TRY_FATAL(cudaStreamSynchronize(stream.get()));
}

std::unique_ptr<Buffer> StagingPool::try_acquire() noexcept {
    try {
        {
            std::lock_guard lock(mutex_);
            reclaim_slots();
            if (free_.empty()) {
                return nullptr;
            }
        }
        auto const stream = stream_pool_->get_stream();
        auto host_buffer = std::make_unique<HostBuffer>(
            buffer_size_,
            stream,
            cuda::mr::any_host_resource{Resource{shared_from_this()}}
        );
        // No work on the slot is pending: the constructor synchronized the memory, and
        // a given back slot is only free again once the work on its stream is done.
        return std::unique_ptr<Buffer>(new Buffer(
            std::move(host_buffer), stream, mem_type_, Buffer::ReadyImmediately::YES
        ));
    } catch (std::bad_alloc const&) {
        // Taken concurrently since the check, or out of host memory for the objects.
        return nullptr;
    }
}

void* StagingPool::take_slot() {
    std::lock_guard lock(mutex_);
    reclaim_slots();
    if (free_.empty()) {
        throw std::bad_alloc();
    }
    auto const ret = free_.back();
    free_.pop_back();
    return buffers_[ret];
}

void StagingPool::give_back_slot(void* slot, cuda::stream_ref stream) noexcept {
    auto const i = index_.at(slot);
    // Only this buffer uses its event, and it isn't free or given back yet.
    events_[i].record(stream);
    std::lock_guard lock(mutex_);
    // Doesn't allocate, since `pending_` has room for all slots.
    pending_.push_back(i);
}

void StagingPool::reclaim_slots() {
    // Called with `mutex_` held. Doesn't allocate, since `free_` has room for all slots.
    std::erase_if(pending_, [this](std::size_t i) {
        if (!events_[i].is_ready()) {
            return false;
        }
        free_.push_back(i);
        return true;
    });
}

StagingPools::StagingPools(std::size_t chunk_size) : chunk_size_{chunk_size} {
    RAPIDSMPF_EXPECTS(
        chunk_size_ > 0,
        "the staging chunk size must be greater than zero",
        std::invalid_argument
    );
}

StagingPools::StagingPools(
    MemoryReservation reservation, std::size_t chunk_size, std::size_t num_chunks
)
    : StagingPools(chunk_size) {
    RAPIDSMPF_EXPECTS(
        num_chunks > 0, "a staging pool needs at least one chunk", std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        chunk_size_ <= reservation.size() / 2 / num_chunks,
        "the reservation of the staging pools is too small",
        std::invalid_argument
    );
    send_ = StagingPool::create(
        reservation.split(StagingPool::memory_size(chunk_size_, num_chunks)),
        chunk_size_,
        num_chunks
    );
    recv_ = StagingPool::create(std::move(reservation), chunk_size_, num_chunks);
}

std::size_t staging_pool_chunk_size_from_options(config::Options options) {
    return options.get<std::size_t>("staging_pool_chunk_size", [](auto const& s) {
        auto const value = parse_nbytes_unsigned(s);
        RAPIDSMPF_EXPECTS(
            value > 0,
            "The `staging_pool_chunk_size` option must be greater than zero",
            std::invalid_argument
        );
        return value;
    });
}

std::size_t staging_pool_num_chunks_from_options(config::Options options) {
    return options.get<std::size_t>("staging_pool_num_chunks", [](auto const& s) {
        // Parse as signed so that a negative value is rejected instead of wrapping.
        auto const value = parse_string<std::int64_t>(s);
        RAPIDSMPF_EXPECTS(
            value >= 0,
            "The `staging_pool_num_chunks` option must not be negative",
            std::invalid_argument
        );
        return static_cast<std::size_t>(value);
    });
}

}  // namespace rapidsmpf
