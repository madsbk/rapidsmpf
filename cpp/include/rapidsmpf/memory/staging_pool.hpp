/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <rmm/aligned.hpp>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/cuda_event.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/memory_reservation.hpp>
#include <rapidsmpf/memory/memory_type.hpp>

namespace rapidsmpf {

class BufferResource;
class StreamPool;

/**
 * @brief A fixed set of equally sized buffers for staging copies.
 *
 * A staging buffer holds data on its way between memory types, for example a chunk of
 * a payload moved between disk and the network, or data spilled to disk. The pool
 * allocates all its buffers when it is created, so staging through a pool never
 * reserves or allocates memory. A buffer is taken with `try_acquire()` and given back
 * by destroying it.
 *
 * A taken buffer keeps the pool alive, and the pool keeps only what it needs alive: a
 * copy of the memory resource its memory was allocated from and the stream pool of the
 * buffer resource, not the `BufferResource`. So a buffer resource can own a pool, and
 * a taken buffer can outlive both.
 *
 * Supports host and pinned host memory. See `StagingPools` for the pools of a
 * `BufferResource`. All methods may be called from any thread.
 */
class StagingPool : public std::enable_shared_from_this<StagingPool> {
  public:
    /// @brief The alignment each buffer of a pool is allocated with.
    static constexpr std::size_t buffer_alignment = rmm::CUDA_ALLOCATION_ALIGNMENT;

    /**
     * @brief The memory a pool needs.
     *
     * @param buffer_size The size of each buffer in bytes.
     * @param num_buffers The number of buffers.
     * @return The size of the memory of the pool in bytes.
     */
    [[nodiscard]] static std::size_t memory_size(
        std::size_t buffer_size, std::size_t num_buffers
    ) noexcept {
        return buffer_size * num_buffers;
    }

    /**
     * @brief Create a pool and allocate its memory for @p reservation.
     *
     * The memory is allocated from the memory resource of the buffer resource of
     * @p reservation, in its memory type, which consumes the reservation. Waits for
     * the allocation to complete.
     *
     * @param reservation The reservation of all the buffers, at least
     * `memory_size(buffer_size, num_buffers)` bytes, in host or pinned host memory.
     * @param buffer_size The size of each buffer in bytes. Must be greater than zero.
     * @param num_buffers The number of buffers. Must be greater than zero.
     * @return The new pool.
     *
     * @throws std::invalid_argument If @p buffer_size or @p num_buffers is zero, if
     * @p reservation is too small, if its memory type isn't host or pinned host, or if
     * it is pinned host and pinned host memory is disabled.
     * @throws std::logic_error If @p reservation has no buffer resource.
     * @throws std::bad_alloc or rapidsmpf::cuda_error If the memory can't be allocated.
     */
    [[nodiscard]] static std::shared_ptr<StagingPool> create(
        MemoryReservation reservation, std::size_t buffer_size, std::size_t num_buffers
    );

    /// @brief Free the memory of the pool, once no buffer is taken.
    ~StagingPool() noexcept;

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
     * The buffer is associated with the next stream of the stream pool of the buffer
     * resource, and is ready: no work on its memory is pending, so its latest write is
     * done, also while its stream has other work queued. Destroying it gives it back
     * to the pool without blocking, and the pool hands its memory out again once the
     * work queued on its stream up to then is done. All reads and writes of the buffer
     * must be ordered on its stream before it is destroyed. A taken buffer may be
     * moved to another stream only if that stream outlives the buffer.
     *
     * Aborts on CUDA errors, such as failing to create the write event of the buffer
     * or to query whether a given back buffer is done.
     *
     * @return A buffer of `buffer_size()` bytes, or `nullptr` if all buffers are taken.
     */
    [[nodiscard]] std::unique_ptr<Buffer> try_acquire() noexcept;

  private:
    /// @brief The memory resource taken buffers are allocated from, see `try_acquire()`.
    class Resource;

    StagingPool(
        MemoryType mem_type,
        cuda::mr::any_host_resource mr,
        std::shared_ptr<StreamPool> stream_pool,
        std::size_t buffer_size,
        std::size_t num_buffers
    );

    /// @brief Take a free buffer, or throw `std::bad_alloc` if all are taken.
    [[nodiscard]] void* take_slot();

    /// @brief Give back a buffer taken with `take_slot()`, once @p stream is done.
    void give_back_slot(void* slot, cuda::stream_ref stream) noexcept;

    /// @brief Move the given back buffers whose stream is done to the free buffers.
    void reclaim_slots();

    std::size_t const buffer_size_;
    std::size_t const num_buffers_;
    MemoryType const mem_type_;
    std::shared_ptr<StreamPool> stream_pool_;
    /// The allocator state of the memory resource of the buffer resource, which
    /// doesn't keep the buffer resource alive.
    cuda::mr::any_host_resource mr_;
    /// The memory of all buffers.
    std::vector<void*> buffers_;
    /// The index of each buffer in `buffers_`.
    std::unordered_map<void*, std::size_t> index_;
    /// One event per buffer, recorded on its stream when it is given back.
    std::vector<CudaEvent> events_;
    std::mutex mutex_;
    /// The indices of the buffers that aren't taken and whose work is done.
    std::vector<std::size_t> free_;
    /// The indices of the given back buffers whose work may not be done yet.
    std::vector<std::size_t> pending_;
};

/**
 * @brief The communication staging pools of a buffer resource.
 *
 * One pool for staging sent data and one for staging received data, each with the same
 * number of buffers of `chunk_size()` bytes. The pools are separate, so that receives
 * always make progress. The memory of both pools is allocated when the pools are
 * created, from the reservation given to the constructor.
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
     * @brief Create the pools and allocate their buffers from @p reservation.
     *
     * @param reservation The reservation of the buffers of both pools, at least
     * `memory_size(chunk_size, num_chunks)` bytes. Half of it goes to each pool.
     * @param chunk_size The size of a staging chunk, and of each buffer, in bytes. Must
     * be greater than zero.
     * @param num_chunks The number of chunks each pool holds, one buffer per chunk. Must
     * be greater than zero.
     *
     * @throws std::invalid_argument If @p chunk_size or @p num_chunks is zero, if
     * @p reservation is too small, if its memory type isn't host or pinned host, or if
     * it is pinned host and pinned host memory is disabled.
     * @throws std::logic_error If @p reservation has no buffer resource.
     * @throws std::bad_alloc or rapidsmpf::cuda_error If the memory can't be allocated.
     */
    StagingPools(
        MemoryReservation reservation, std::size_t chunk_size, std::size_t num_chunks
    );

    /**
     * @brief The memory both pools need.
     *
     * @param chunk_size The size of a staging chunk in bytes.
     * @param num_chunks The number of chunks each pool holds.
     * @return The size of the memory of both pools in bytes.
     */
    [[nodiscard]] static std::size_t memory_size(
        std::size_t chunk_size, std::size_t num_chunks
    ) noexcept {
        return 2 * StagingPool::memory_size(chunk_size, num_chunks);
    }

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
    [[nodiscard]] StagingPool* send() const noexcept {
        return send_.get();
    }

    /**
     * @brief The pool for staging received data.
     *
     * @return The pool, or `nullptr` if the pools are disabled.
     */
    [[nodiscard]] StagingPool* recv() const noexcept {
        return recv_.get();
    }

  private:
    std::size_t chunk_size_;
    std::shared_ptr<StagingPool> send_;
    std::shared_ptr<StagingPool> recv_;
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
