/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/memory_type.hpp>

namespace rapidsmpf::communicator {

/// @brief The memory types of a payload transfer.
struct TransferMemoryTypes {
    MemoryType input;  ///< The memory type of the payload on the sender.
    MemoryType output;  ///< The memory type of the receive buffer on the receiver.

    /// @brief Compare two transfer memory types.
    /// @return Whether both the input and the output memory types are equal.
    bool operator==(TransferMemoryTypes const&) const = default;
};

/**
 * @brief Base class of the routes of a `RoutedMetadataPayloadExchange`.
 *
 * A route is the mechanism that moves the bytes of a payload from a sender to a
 * receiver, on top of a `Communicator`. It doesn't handle metadata, the handshake,
 * ordering, receive buffer allocation, staging, `AfterSend`, or termination: the
 * exchange does all of that.
 *
 * A payload is moved as one or more chunks. Each chunk is a range of bytes, identified
 * by a `ChunkKey` that the exchange assigns. On the sender, `send()` starts sending a
 * chunk, and on the receiver, `recv()` starts receiving it into memory the exchange
 * provides. The route doesn't own that memory: the exchange keeps it alive through the
 * `owner` passed with each chunk, and must not access it until `progress()` reports
 * the chunk as completed.
 *
 * The exchange calls `send()` in the order the chunks to a peer are sent, and `recv()`
 * in the same order on the receiving peer. Chunks may complete in any order.
 *
 * @note A route is not thread-safe. The exchange calls all methods from the same
 * thread, except `transfer_memory_types()`.
 */
class Route {
  public:
    /// @brief The identifier of a payload transfer, unique among the transfers of an
    /// exchange to and from all peers.
    using TransferID = std::uint64_t;

    /// @brief The identifier of a chunk of a payload transfer.
    struct ChunkKey {
        TransferID id;  ///< The transfer the chunk belongs to.
        std::uint64_t chunk;  ///< The index of the chunk within the transfer.

        /// @brief Compare two chunk keys.
        /// @return Whether both the transfer and the chunk index are equal.
        bool operator==(ChunkKey const&) const = default;
    };

    /// @brief The chunks completed by a call to `progress()`.
    struct Completed {
        std::vector<ChunkKey> sent;  ///< Completed chunk sends.
        std::vector<ChunkKey> received;  ///< Completed chunk receives.
    };

    Route() = default;
    virtual ~Route() noexcept = default;
    Route(Route const&) = delete;
    Route& operator=(Route const&) = delete;
    Route(Route&&) = delete;
    Route& operator=(Route&&) = delete;

    /**
     * @brief Get the memory types the route can move a payload between.
     *
     * The result is fixed at construction, and this method may be called from any
     * thread.
     *
     * @return The input and output memory types of the transfers the route supports.
     */
    [[nodiscard]] virtual std::span<TransferMemoryTypes const>
    transfer_memory_types() const noexcept = 0;

    /**
     * @brief Start sending a chunk to a peer.
     *
     * @param dst The destination rank.
     * @param key The key of the chunk.
     * @param data The first byte of the chunk. Its latest write must be done, and it
     * must not be modified until the send completes.
     * @param size The size of the chunk in bytes. Must be greater than zero.
     * @param owner Keeps the memory of @p data alive until the send completes.
     *
     * @throws std::logic_error If @p data is `nullptr`, @p size is zero, or @p key is
     * already in flight.
     */
    virtual void send(
        Rank dst,
        ChunkKey key,
        std::byte const* data,
        std::size_t size,
        std::shared_ptr<void const> owner
    ) = 0;

    /**
     * @brief Start receiving a chunk from a peer.
     *
     * @param src The source rank.
     * @param key The key of the chunk, as assigned by the sender.
     * @param data The first byte to receive into. The caller must have exclusive access
     * to the memory, and must not access it until the receive completes.
     * @param size The size of the chunk in bytes. Must be greater than zero.
     * @param owner Keeps the memory of @p data alive until the receive completes.
     *
     * @throws std::logic_error If @p data is `nullptr`, @p size is zero, or @p key is
     * already in flight.
     */
    virtual void recv(
        Rank src,
        ChunkKey key,
        std::byte* data,
        std::size_t size,
        std::shared_ptr<void const> owner
    ) = 0;

    /**
     * @brief Progress the chunks in flight.
     *
     * @return The chunks completed since the last call.
     */
    [[nodiscard]] virtual Completed progress() = 0;

    /**
     * @brief Check if the route has no chunks in flight.
     *
     * @return `true` if no send or receive is in flight.
     */
    [[nodiscard]] virtual bool is_idle() const = 0;
};

}  // namespace rapidsmpf::communicator
