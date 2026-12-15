/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <map>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/statistics.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::communicator {

class Route;

/**
 * @brief Exchange of messages with serialized metadata and a payload between ranks.
 *
 * A message is a `Message`: serialized metadata, an optional payload `Buffer`, and the
 * peer rank it is sent to or received from. This is the exchange used by the
 * collectives.
 *
 * The exchange sends the metadata of each message itself, and moves its payload with
 * a route. Currently, the only route moves payloads with the tag API of the
 * communicator.
 *
 * @note This class is not thread-safe. All methods except `sendable_memory_types()` must
 * be called from the same thread.
 *
 * The exchange only communicates with its `peers`: messages can only be sent to a
 * peer, are only received from peers, and `finish()` and `is_idle()` only involve
 * peers. The peers must not include the calling rank or duplicates, and the peer
 * relation must be symmetric: if rank A has rank B as a peer, rank B has rank A as a
 * peer. This is not checked: if rank B does not have rank A as a peer, rank A waits
 * forever for the termination marker of rank B and never becomes idle, and messages
 * from rank A stay unreceived on rank B, where a later exchange reusing the operation
 * ID may receive them. Use `all_remote_ranks()` to communicate with every other rank.
 *
 * An exchange is used in three steps:
 * 1. Send messages with `send()`, and call `progress()`, `recv()` and `release_sent()`
 *    regularly.
 * 2. Call `finish()` once no more messages will be sent.
 * 3. Keep calling `progress()`, `recv()` and `release_sent()` until `is_idle()` returns
 *    `true`.
 *
 * Only then can the exchange be destroyed and its operation ID be reused. Destroying it
 * earlier logs a warning.
 *
 * Messages sent to a peer are received by that peer in the order they were sent. No
 * ordering is guaranteed between messages to or from different peers.
 *
 * The metadata of a message is sent right away. Payloads to a peer start moving in the
 * order the messages were sent, so a payload waiting to move holds back the payloads of
 * later messages to its peer, but not their metadata and not messages to other peers.
 *
 * A payload of any memory type can be sent, and the receive buffer allocator may return
 * any memory type. A payload larger than `BufferResource::staging_chunk_size()`, or one
 * the route can't read, waits for the receiver to agree before it moves: the receiver
 * allocates its receive buffer, posts the receive, and only then clears the sender to
 * send. A payload moves whole, unless one side can't give the route its memory, for
 * example a payload or a receive buffer on disk. Then it moves in chunks of the staging
 * chunk size, through the staging pools of the buffer resource
 * (`BufferResource::send_staging_pool()` and `BufferResource::recv_staging_pool()`).
 * The copies to and from the pool buffers run on the copy worker
 * (`BufferResource::copy_worker()`), not on the thread calling `progress()`. The worker
 * runs one copy at a time for all users of the buffer resource, so a slow copy, such as
 * a large disk read, delays the staging copies of every peer and every exchange. Staging
 * never reserves memory, so the exchange itself never overbooks memory. Staging needs
 * the staging pools: without them, a payload that needs staging throws
 * `std::logic_error`.
 *
 * Receive buffers are allocated with the allocator given to the constructor, see
 * `AllocateBufferFn`, for the next message from each peer whose payload can be
 * received and one message ahead. There is no timeout and no forced allocation: an
 * allocator that returns `nullptr` is called again on a later call to `progress()`.
 */
class RoutedMetadataPayloadExchange {
  public:
    using Message = MetadataPayloadExchange::Message;  ///< A message.
    using AllocateBufferFn =
        MetadataPayloadExchange::AllocateBufferFn;  ///< A receive buffer allocator.
    using AfterSend = MetadataPayloadExchange::AfterSend;  ///< What happens after send.

    /**
     * @brief Constructor.
     *
     * @param comm The communicator to use for operations.
     * @param op_id The operation ID for tagging messages.
     * @param peers The ranks to communicate with.
     * @param allocate The receive buffer allocator, see `AllocateBufferFn`. A stateful
     * allocator is meant for a single exchange.
     * @param br Buffer resource passed to @p allocate, whose staging pools and copy
     * worker are used for staging, and whose statistics track communication
     * operations. Must not be `nullptr`.
     *
     * @throws std::out_of_range If a peer is not a rank of @p comm.
     * @throws std::invalid_argument If @p peers contains the calling rank or duplicates,
     * or if @p allocate is empty.
     */
    RoutedMetadataPayloadExchange(
        std::shared_ptr<Communicator> comm,
        OpID op_id,
        std::vector<Rank> peers,
        AllocateBufferFn allocate,
        BufferResource* br
    );

    RoutedMetadataPayloadExchange(RoutedMetadataPayloadExchange const&) = delete;
    RoutedMetadataPayloadExchange& operator=(RoutedMetadataPayloadExchange const&) =
        delete;
    RoutedMetadataPayloadExchange(RoutedMetadataPayloadExchange&&) = delete;
    RoutedMetadataPayloadExchange& operator=(RoutedMetadataPayloadExchange&&) = delete;

    /**
     * @brief Destructor.
     *
     * Waits for the staging copies in flight to finish. Logs a warning if the exchange
     * is not finished and idle.
     */
    ~RoutedMetadataPayloadExchange() noexcept;

    /**
     * @brief Get the memory types of payloads that can be sent to a remote rank.
     *
     * Callers must only send payloads in one of these memory types. Currently, these
     * are all memory types (`MEMORY_TYPES`), since payloads are staged when needed. The
     * result is fixed at construction, and this method may be called from any thread.
     *
     * @param dst The destination rank.
     * @return The sendable memory types in decreasing order of preference.
     */
    [[nodiscard]] std::span<MemoryType const> sendable_memory_types(Rank dst) const;

    /**
     * @brief Send a message to a peer.
     *
     * @param message The message to send.
     *
     * @throw std::invalid_argument if the destination is not a peer or the message's
     * payload is not in `sendable_memory_types()` of its destination.
     * @throw std::overflow_error if the exchange would exceed 2^32 sent messages.
     * @throw std::logic_error if the payload needs staging and the buffer resource has
     * no staging pools.
     * @throw std::exception Any exception thrown by a staging copy of an earlier
     * message, for example `std::runtime_error` if a disk payload can't be read. This is
     * a fatal, unrecoverable error, and later calls to `send()` and `progress()` throw it
     * again.
     */
    void send(std::unique_ptr<Message> message);

    /**
     * @brief Send messages to peers.
     *
     * The whole batch is validated before any message is sent.
     *
     * @param messages The messages to send.
     *
     * @throw std::invalid_argument if a destination is not a peer or a message's
     * payload is not in `sendable_memory_types()` of its destination.
     * @throw std::overflow_error if the exchange would exceed 2^32 sent messages.
     * @throw std::logic_error if a payload needs staging and the buffer resource has no
     * staging pools.
     * @throw std::exception Any exception thrown by a staging copy of an earlier
     * message, for example `std::runtime_error` if a disk payload can't be read. This is
     * a fatal, unrecoverable error, and later calls to `send()` and `progress()` throw it
     * again.
     */
    void send(std::vector<std::unique_ptr<Message>>&& messages);

    /**
     * @brief Progress the exchange.
     *
     * Receives metadata, allocates receive buffers, starts and completes payload
     * transfers, and completes sends. Completed messages are returned by `recv()` and
     * `release_sent()`.
     *
     * Any exception thrown by the receive buffer allocator or by a staging copy
     * propagates out of this function and is a fatal, unrecoverable error. A failed
     * staging copy is thrown again by every later call.
     *
     * @throws std::invalid_argument If a peer uses a different staging chunk size.
     * @throws std::logic_error If received metadata is truncated or has a corrupt
     * trailer, or if a payload needs staging and the buffer resource has no staging
     * pools.
     */
    void progress();

    /**
     * @brief Take the received messages.
     *
     * Messages from the same peer are returned in the order they were sent.
     *
     * @return The messages received since the last call.
     */
    [[nodiscard]] std::vector<std::unique_ptr<Message>> recv();

    /**
     * @brief Take the retained messages whose send has completed.
     *
     * Returns the messages sent with `AfterSend::RETAIN` whose send has completed, as
     * detected by `progress()`. A released message is unchanged: it has its peer rank,
     * metadata and payload, which can be reused. Messages to the same peer are returned
     * in the order they were sent.
     *
     * @return The sent messages.
     */
    [[nodiscard]] std::vector<std::unique_ptr<Message>> release_sent();

    /**
     * @brief Signal that no more messages will be sent.
     *
     * Sends a termination marker to every peer, telling it how many messages to expect.
     * After this, `send()` must not be called. Calling it again has no effect.
     *
     * The termination marker is sent right away, so it can arrive before payloads that
     * are still waiting to move. The peer keeps receiving until it has all the messages
     * the termination marker counts.
     */
    void finish();

    /**
     * @brief Check if `finish()` has been called.
     *
     * @return `true` if `finish()` has been called.
     */
    [[nodiscard]] bool is_finished() const;

    /**
     * @brief Check if the exchange is idle.
     *
     * Before `finish()`, `true` means no transfer is in progress, and no messages wait
     * to be returned by `recv()` or `release_sent()`. After `finish()`, `true`
     * additionally requires that every peer has sent its termination marker and all its
     * messages have been received. Then the exchange can be destroyed and its operation
     * ID reused.
     *
     * @return `true` if the exchange is idle.
     */
    [[nodiscard]] bool is_idle() const;

  private:
    /// The identifier of a payload transfer, see `Route::TransferID`.
    using TransferID = std::uint64_t;

    /// @brief Holds a buffer while the route moves its bytes. Shared with the
    /// communication futures, which keep it alive until their transfer completes.
    struct Holder {
        std::unique_ptr<Buffer> buffer;
    };

    /// @brief A chunk moved through a staging pool buffer.
    struct StagedChunk {
        std::uint64_t index{0};  ///< The index of the chunk.
        std::shared_ptr<Holder> pool_buffer;  ///< The staging pool buffer.
        /// The copy into (send) or out of (receive) the pool buffer, once started.
        /// Shared, so a failed copy throws again on every later call.
        std::shared_future<void> copy;
    };

    /// @brief A message to send whose payload chunks aren't all moving yet.
    struct Outgoing {
        TransferID id{0};
        std::size_t payload_size{0};
        std::uint8_t route{0};  ///< Index into `routes_`.
        /// Whether the route can't read the payload, so it is staged.
        bool needs_staging{false};
        /// Whether the payload waits for the receiver's clear to send.
        bool handshake{false};
        Clock::time_point sent_at{};  ///< When the metadata was sent.
        /// The payload. A retained message gets it back once it has been sent.
        std::shared_ptr<Holder> payload;
        bool started{false};  ///< Whether the payload has started moving.
        bool chunked{false};  ///< Whether the payload moves in chunks.
        std::uint64_t num_chunks{0};  ///< Known once the payload starts moving.
        std::uint64_t next_chunk{0};  ///< The next chunk to stage or send.
        /// Staged chunks whose copy into a pool buffer is in flight, in chunk order.
        std::deque<StagedChunk> staging;
    };

    /// @brief A message whose payload chunks are moving.
    struct Sending {
        std::shared_ptr<Holder> payload;
        std::uint64_t pending{0};  ///< Chunks whose send hasn't completed.
        /// Pool buffers of the staged chunks being sent, by chunk index.
        std::map<std::uint64_t, std::shared_ptr<Holder>> pool_buffers;
        bool retain{false};  ///< Whether the payload goes back to its message.
        bool all_started{false};  ///< Whether all chunks have started moving.
    };

    /// @brief A received message, waiting for its payload.
    struct Incoming {
        std::unique_ptr<Message> message;
        TransferID id{0};
        std::size_t payload_size{0};
        std::uint8_t route{0};  ///< Index into `routes_`.
        MemoryType input{MemoryType::HOST};  ///< The memory type the payload was sent in.
        bool sender_stages{false};  ///< Whether the sender stages the payload.
        bool handshake{false};  ///< Whether the sender waits for a clear to send.
        /// The receive buffer, once allocated.
        std::shared_ptr<Holder> dest;
        bool started{false};  ///< Whether the receive has started.
        /// Whether the route receives straight into `dest`, which is then locked.
        bool direct{false};
        bool chunked{false};  ///< Whether the payload moves in chunks.
        std::uint64_t num_chunks{0};  ///< Known once the receive starts.
        std::uint64_t next_chunk{0};  ///< The next chunk to post.
        std::uint64_t pending{0};  ///< Posted chunks not yet received and copied.
        /// Staged chunks whose receive or copy is in flight, by chunk index.
        std::map<std::uint64_t, StagedChunk> staged;

        [[nodiscard]] bool is_complete() const noexcept {
            return started && next_chunk == num_chunks && pending == 0;
        }
    };

    /// @brief A message sent with `AfterSend::RETAIN`, waiting for its send to complete.
    struct Retained {
        /// The message, without its payload.
        std::unique_ptr<Message> message;
        TransferID id{0};
        bool has_payload{false};
    };

    /// @brief The communication state of a single peer.
    struct PeerState {
        // Messages whose payload chunks aren't all moving, in order.
        std::deque<Outgoing> outgoing;
        // Received messages whose payload chunks aren't all posted, in order.
        std::deque<Incoming> incoming;
        // Received messages whose payload chunks are all posted, in order.
        std::deque<Incoming> in_transit;
        // Retained messages, in send order.
        std::deque<Retained> retained;
        // Messages sent to the peer.
        std::size_t messages_sent{0};
        // Messages received from the peer.
        std::size_t messages_received{0};
        // Messages sent by the peer, known once `terminated` is set.
        std::size_t messages_expected{0};
        // Whether the termination marker of the peer has been received.
        bool terminated{false};
        // Outgoing messages that use the handshake and aren't all cleared.
        std::size_t awaiting_cts{0};

        [[nodiscard]] bool received_all() const noexcept {
            return terminated && messages_received >= messages_expected;
        }

        [[nodiscard]] bool io_idle() const noexcept {
            return outgoing.empty() && incoming.empty() && in_transit.empty()
                   && retained.empty();
        }
    };

    /// @brief The clears to send received for a message.
    struct ClearToSend {
        bool chunked{false};  ///< Whether the payload moves in chunks.
        std::uint64_t cleared{0};  ///< The number of chunks the receiver has posted.
        Clock::time_point first_at{};  ///< When the first clear to send arrived.
    };

    [[nodiscard]] std::uint8_t select_route(MemoryType input) const;
    [[nodiscard]] std::size_t chunk_bytes(
        std::size_t payload_size, bool chunked, std::uint64_t index
    ) const noexcept;
    [[nodiscard]] std::uint64_t num_chunks(
        std::size_t payload_size, bool chunked
    ) const noexcept;
    [[nodiscard]] std::shared_future<void> submit_staging_copy(
        std::shared_ptr<Holder> dst,
        std::shared_ptr<Holder> src,
        std::size_t size,
        std::size_t dst_offset,
        std::size_t src_offset
    );
    void start_sends();
    /// Moves as many chunks of @p out as possible. Returns whether all are moving.
    [[nodiscard]] bool start_payload(Rank dst, Outgoing& out);
    void receive_cts();
    void send_cts(Rank dst, TransferID id, bool chunked, std::uint64_t cleared);
    void receive_metadata();
    void allocate_receive_buffers();
    void start_payload_receives();
    /// Posts as many chunk receives of @p in as possible. Returns whether all are
    /// posted.
    [[nodiscard]] bool post_receives(Rank src, Incoming& in);
    void progress_routes();
    void complete_receive_copies();
    void deliver_received();
    void release_retained();
    /// Finds a received message whose payload receive has started.
    [[nodiscard]] Incoming& receiving(TransferID id);
    /// Gives a pool buffer back to @p pool if nothing else uses it.
    static void return_to_pool(StagingPool* pool, std::shared_ptr<Holder> const& holder);

    std::shared_ptr<Communicator> comm_;
    Tag const metadata_tag_;
    Tag const cts_tag_;
    AllocateBufferFn allocate_;
    BufferResource* br_;
    std::size_t const staging_chunk_size_;
    std::shared_ptr<Statistics> statistics_;

    // The routes, in order of preference. The trailer of a message holds the index
    // of the route of its payload.
    std::vector<std::unique_ptr<Route>> routes_;
    // The memory types payloads can be sent in, in decreasing order of preference.
    std::unordered_map<Rank, PeerState> peers_;

    // Whether `finish()` has been called.
    bool finished_{false};

    // Metadata and clear-to-send sends in flight.
    std::vector<std::unique_ptr<Communicator::Future>> metadata_sends_;
    // Clears to send received for messages whose chunks aren't all moving.
    std::unordered_map<TransferID, ClearToSend> cts_received_;
    // Messages whose payload chunks are moving, by transfer ID.
    std::unordered_map<TransferID, Sending> sending_;
    // Source rank of the messages whose receive has started, by transfer ID.
    std::unordered_map<TransferID, Rank> receiving_src_;
    // Payloads of retained messages. `nullptr` while the send is in flight.
    std::unordered_map<TransferID, std::unique_ptr<Buffer>> retained_payloads_;
    // Messages ready to be returned by `recv()`.
    std::vector<std::unique_ptr<Message>> received_messages_;
    // Sent messages ready to be returned by `release_sent()`.
    std::vector<std::unique_ptr<Message>> sent_messages_;

    // Sequence number of the next message, combined with the rank into a TransferID.
    std::uint64_t next_message_id_{0};
};

}  // namespace rapidsmpf::communicator
