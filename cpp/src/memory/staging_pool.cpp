/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/staging_pool.hpp>
#include <rapidsmpf/utils/string.hpp>

namespace rapidsmpf {

StagingPool::StagingPool(
    BufferResource* br,
    MemoryReservation reservation,
    std::size_t buffer_size,
    std::size_t num_buffers
)
    : buffer_size_{buffer_size},
      num_buffers_{num_buffers},
      mem_type_{reservation.mem_type()} {
    RAPIDSMPF_EXPECTS(br != nullptr, "the buffer resource cannot be NULL");
    RAPIDSMPF_EXPECTS(
        buffer_size_ > 0 && num_buffers_ > 0,
        "a staging pool needs at least one buffer of at least one byte",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        reservation.size() / num_buffers_ >= buffer_size_,
        "the reservation of a staging pool is too small",
        std::invalid_argument
    );
    auto const stream = br->stream_pool()->get_stream();
    free_.reserve(num_buffers_);
    for (std::size_t i = 0; i < num_buffers_; ++i) {
        free_.push_back(br->make_buffer(buffer_size_, stream, reservation));
    }
    stream.sync();
}

std::unique_ptr<Buffer> StagingPool::try_acquire() noexcept {
    std::lock_guard lock(mutex_);
    if (free_.empty()) {
        return nullptr;
    }
    auto ret = std::move(free_.back());
    free_.pop_back();
    return ret;
}

void StagingPool::release(std::unique_ptr<Buffer> buffer) noexcept {
    RAPIDSMPF_EXPECTS_FATAL(
        buffer != nullptr && buffer->size == buffer_size_
            && buffer->mem_type() == mem_type_,
        "the buffer isn't a buffer of this staging pool"
    );
    std::lock_guard lock(mutex_);
    RAPIDSMPF_EXPECTS_FATAL(
        free_.size() < num_buffers_,
        "more buffers given back than taken from the staging pool"
    );
    // Doesn't allocate, since `free_` has room for all buffers.
    free_.push_back(std::move(buffer));
}

StagingPools::StagingPools(std::size_t chunk_size) : chunk_size_{chunk_size} {
    RAPIDSMPF_EXPECTS(
        chunk_size_ > 0,
        "the staging chunk size must be greater than zero",
        std::invalid_argument
    );
}

StagingPools::StagingPools(
    BufferResource* br, std::size_t chunk_size, std::size_t num_chunks
)
    : StagingPools(chunk_size) {
    if (num_chunks == 0) {
        return;
    }
    RAPIDSMPF_EXPECTS(br != nullptr, "the buffer resource cannot be NULL");
    RAPIDSMPF_EXPECTS(
        chunk_size_ <= std::numeric_limits<std::size_t>::max() / 2 / num_chunks,
        "the staging pools are too large",
        std::invalid_argument
    );
    auto const pool_size = chunk_size_ * num_chunks;
    // Prefer pinned host memory, which is faster for network and disk I/O.
    auto res = br->try_reserve(
        2 * pool_size, std::array{MemoryType::PINNED_HOST, MemoryType::HOST}
    );
    RAPIDSMPF_EXPECTS(
        res.has_value(),
        "cannot reserve " + format_nbytes(2 * pool_size)
            + " of pinned host or host memory for the staging pools without "
              "overbooking",
        rapidsmpf::reservation_error
    );
    send_ =
        std::make_unique<StagingPool>(br, res->split(pool_size), chunk_size_, num_chunks);
    recv_ = std::make_unique<StagingPool>(br, std::move(*res), chunk_size_, num_chunks);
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
