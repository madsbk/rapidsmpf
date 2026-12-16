/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/memory_reservation.hpp>
#include <rapidsmpf/memory/memory_type.hpp>

namespace rapidsmpf {

class BufferResource;

/**
 * @brief A fixed set of equally sized buffers for staging copies.
 *
 * A staging buffer holds data on its way between memory types, for example a chunk of
 * a payload moved between disk and the network, or data spilled to disk. Since the
 * buffers are allocated when the pool is created, staging through a pool never reserves
 * or allocates memory. A buffer is taken with `try_acquire()` and given back with
 * `release()`.
 *
 * See `StagingPools` for the pools of a `BufferResource`. All methods may be called
 * from any thread.
 */
class StagingPool {
  public:
    /**
     * @brief Create a pool and allocate its buffers from @p reservation.
     *
     * Waits for the allocations to complete.
     *
     * @param br The buffer resource of the reservation.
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
     * A returned buffer is ready: its latest write is done.
     *
     * @return A buffer of `buffer_size()` bytes, or `nullptr` if all buffers are taken.
     */
    [[nodiscard]] std::unique_ptr<Buffer> try_acquire() noexcept;

    /**
     * @brief Give back a buffer taken with `try_acquire()`.
     *
     * Giving back `nullptr`, a buffer of another size or memory type, or more buffers
     * than were taken is a fatal error that terminates the process.
     *
     * @param buffer The buffer. Must not be locked, see
     * `Buffer::exclusive_data_access()`.
     */
    void release(std::unique_ptr<Buffer> buffer) noexcept;

  private:
    std::size_t const buffer_size_;
    std::size_t const num_buffers_;
    MemoryType const mem_type_;
    std::mutex mutex_;
    std::vector<std::unique_ptr<Buffer>> free_;
};

/**
 * @brief The communication staging pools of a buffer resource.
 *
 * One pool for staging sent data and one for staging received data, each with the same
 * number of buffers of `chunk_size()` bytes. The pools are separate, so that receives
 * always make progress. The buffers of both pools are reserved and allocated when the
 * pools are created, in pinned host memory if available and host memory otherwise.
 *
 * Owned by `BufferResource`, see `BufferResource::staging_pools()`.
 */
class StagingPools {
  public:
    /**
     * @brief Create disabled pools.
     *
     * @param chunk_size The size of a staging chunk in bytes. Must be greater than zero.
     *
     * @throws std::invalid_argument If @p chunk_size is zero.
     */
    explicit StagingPools(std::size_t chunk_size = std::size_t{16} << 20);

    /**
     * @brief Create the pools, and reserve and allocate their buffers.
     *
     * @param br The buffer resource to reserve and allocate the buffers from. Must
     * outlive the pools.
     * @param chunk_size The size of a staging chunk, and of each buffer, in bytes. Must
     * be greater than zero.
     * @param num_chunks The number of chunks each pool holds, one buffer per chunk. Zero
     * disables the pools.
     *
     * @throws std::invalid_argument If @p chunk_size is zero or the pools are too large.
     * @throws rapidsmpf::reservation_error If the memory of the pools can't be reserved
     * without overbooking.
     */
    StagingPools(BufferResource* br, std::size_t chunk_size, std::size_t num_chunks);

    /**
     * @brief The size of a staging chunk in bytes.
     *
     * The size of each buffer of the pools. All ranks must use the same value. See the
     * `staging_pool_chunk_size` option.
     *
     * @return The staging chunk size in bytes.
     */
    [[nodiscard]] std::size_t chunk_size() const noexcept {
        return chunk_size_;
    }

    /**
     * @brief The pool for staging sent data.
     *
     * @return The pool, or `nullptr` if the pools are disabled.
     */
    [[nodiscard]] StagingPool* send() noexcept {
        return send_.get();
    }

    /**
     * @brief The pool for staging received data.
     *
     * @return The pool, or `nullptr` if the pools are disabled.
     */
    [[nodiscard]] StagingPool* recv() noexcept {
        return recv_.get();
    }

  private:
    std::size_t chunk_size_;
    std::unique_ptr<StagingPool> send_;
    std::unique_ptr<StagingPool> recv_;
};

/**
 * @brief Get the `staging_pool_chunk_size` parameter from configuration options.
 *
 * The size of a staging chunk, and of each buffer of the staging pools. All ranks must
 * use the same value.
 *
 * @param options Configuration options.
 * @return The staging chunk size in bytes.
 *
 * @throws std::invalid_argument If the value is zero or can't be parsed.
 */
std::size_t staging_pool_chunk_size_from_options(config::Options options);

/**
 * @brief Get the `staging_pool_num_chunks` parameter from configuration options.
 *
 * The number of chunks each of the send and the receive staging pool holds, one buffer
 * per chunk. Zero disables the staging pools.
 *
 * @param options Configuration options.
 * @return The number of chunks per staging pool.
 *
 * @throws std::invalid_argument If the value is negative or can't be parsed.
 */
std::size_t staging_pool_num_chunks_from_options(config::Options options);

}  // namespace rapidsmpf
