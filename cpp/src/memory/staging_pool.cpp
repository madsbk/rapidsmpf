/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdexcept>
#include <utility>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/staging_pool.hpp>

namespace rapidsmpf {

StagingPool::StagingPool(
    BufferResource* br,
    MemoryReservation reservation,
    std::size_t buffer_size,
    std::size_t num_buffers
)
    : br_{br},
      buffer_size_{buffer_size},
      num_buffers_{num_buffers},
      mem_type_{reservation.mem_type()},
      reservation_{std::move(reservation)} {
    RAPIDSMPF_EXPECTS(br_ != nullptr, "the buffer resource cannot be NULL");
    RAPIDSMPF_EXPECTS(
        buffer_size_ > 0 && num_buffers_ > 0,
        "a staging pool needs at least one buffer of at least one byte",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        reservation_->size() / num_buffers_ >= buffer_size_,
        "the reservation of a staging pool is too small",
        std::invalid_argument
    );
}

std::unique_ptr<Buffer> StagingPool::try_acquire() {
    std::lock_guard lock(mutex_);
    if (reservation_.has_value()) {
        auto const stream = br_->stream_pool()->get_stream();
        free_.reserve(num_buffers_);
        for (std::size_t i = 0; i < num_buffers_; ++i) {
            free_.push_back(br_->make_buffer(buffer_size_, stream, *reservation_));
        }
        reservation_.reset();
        stream.sync();
    }
    if (free_.empty()) {
        return nullptr;
    }
    auto ret = std::move(free_.back());
    free_.pop_back();
    return ret;
}

void StagingPool::release(std::unique_ptr<Buffer> buffer) {
    RAPIDSMPF_EXPECTS(
        buffer != nullptr && buffer->size == buffer_size_
            && buffer->mem_type() == mem_type_,
        "the buffer isn't a buffer of this staging pool",
        std::invalid_argument
    );
    std::lock_guard lock(mutex_);
    RAPIDSMPF_EXPECTS(
        free_.size() < num_buffers_,
        "more buffers given back than taken from the staging pool",
        std::logic_error
    );
    free_.push_back(std::move(buffer));
}

}  // namespace rapidsmpf
