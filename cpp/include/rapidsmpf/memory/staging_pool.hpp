/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/memory_reservation.hpp>
#include <rapidsmpf/memory/memory_type.hpp>

namespace rapidsmpf {

class BufferResource;

/**
 * @brief A fixed set of equally sized buffers for staging copies.
 *
 * The memory of the buffers is reserved when the pool is created, and the buffers are
 * allocated from that reservation on the first call to `try_acquire()`. A buffer is
 * taken with `try_acquire()` and given back with `release()`.
 *
 * Owned by `BufferResource`, see `BufferResource::send_staging_pool()` and
 * `BufferResource::recv_staging_pool()`. All methods may be called from any thread.
 */
class StagingPool {
  public:
    /**
     * @brief Create a pool whose buffers are allocated from @p reservation.
     *
     * @param br The buffer resource of the reservation. Must outlive the pool.
     * @param reservation The reservation of all the buffers, at least
     * @p buffer_size times @p num_buffers bytes.
     * @param buffer_size The size of each buffer in bytes. Must be greater than zero.
     * @param num_buffers The number of buffers. Must be greater than zero.
     *
     * @throws std::invalid_argument If @p buffer_size or @p num_buffers is zero, or if
     * @p reservation is too small.
     */
    StagingPool(
        BufferResource* br,
        MemoryReservation reservation,
        std::size_t buffer_size,
        std::size_t num_buffers
    );

    ~StagingPool() noexcept = default;

    StagingPool(StagingPool const&) = delete;
    StagingPool& operator=(StagingPool const&) = delete;
    StagingPool(StagingPool&&) = delete;
    StagingPool& operator=(StagingPool&&) = delete;

    /// @return The size of each buffer in bytes.
    [[nodiscard]] std::size_t buffer_size() const noexcept {
        return buffer_size_;
    }

    /// @return The number of buffers.
    [[nodiscard]] std::size_t num_buffers() const noexcept {
        return num_buffers_;
    }

    /// @return The memory type of the buffers.
    [[nodiscard]] MemoryType mem_type() const noexcept {
        return mem_type_;
    }

    /**
     * @brief Take a free buffer.
     *
     * The first call allocates all buffers from the reservation and waits for the
     * allocations to complete. A returned buffer is ready: its latest write is done.
     *
     * @return A buffer of `buffer_size()` bytes, or `nullptr` if all buffers are taken.
     */
    [[nodiscard]] std::unique_ptr<Buffer> try_acquire();

    /**
     * @brief Give back a buffer taken with `try_acquire()`.
     *
     * @param buffer The buffer. Must not be locked, see
     * `Buffer::exclusive_data_access()`.
     *
     * @throws std::invalid_argument If @p buffer is `nullptr` or isn't a buffer of this
     * pool's size and memory type.
     * @throws std::logic_error If more buffers are given back than were taken.
     */
    void release(std::unique_ptr<Buffer> buffer);

  private:
    BufferResource* br_;
    std::size_t const buffer_size_;
    std::size_t const num_buffers_;
    MemoryType const mem_type_;
    std::mutex mutex_;
    // The reservation, until the buffers are allocated.
    std::optional<MemoryReservation> reservation_;
    std::vector<std::unique_ptr<Buffer>> free_;
};

}  // namespace rapidsmpf
