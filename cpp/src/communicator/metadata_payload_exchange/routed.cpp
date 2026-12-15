/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include <rapidsmpf/communicator/metadata_payload_exchange/routed.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/utils/misc.hpp>

#include "routes/tag_route.hpp"

namespace rapidsmpf::communicator {

namespace {

/// Sentinel message ID that marks a termination marker.
constexpr std::uint64_t termination_sentinel = UINT64_MAX;

/// Trailer flag: the sender stages the payload, since the route can't read it.
constexpr std::uint8_t flag_needs_staging = 1;

/// The trailer appended to the metadata of every message.
struct Trailer {
    std::uint64_t message_id;  ///< The message ID, or `termination_sentinel`.
    /// The payload size, or the number of messages sent for a termination marker.
    std::uint64_t payload_size;
    std::uint64_t chunk_size;  ///< The sender's staging chunk size.
    std::uint8_t route;  ///< The index of the route of the payload.
    std::uint8_t input;  ///< The memory type the route reads the payload from.
    std::uint8_t flags;  ///< See `flag_needs_staging`.
};

/// Size of the serialized trailer.
constexpr std::size_t trailer_size = 3 * sizeof(std::uint64_t) + 3 * sizeof(std::uint8_t);

/// @brief Copy @p value into @p p and advance @p p.
template <typename T>
void encode(std::uint8_t*& p, T const& value) {
    std::memcpy(p, &value, sizeof(T));
    p += sizeof(T);
}

/// @brief Copy from @p p into @p value and advance @p p.
template <typename T>
void decode(std::uint8_t const*& p, T& value) {
    std::memcpy(&value, p, sizeof(T));
    p += sizeof(T);
}

/**
 * @brief Append the trailer to the metadata of a message.
 *
 * Format: [metadata][message_id (8 bytes)][payload_size (8 bytes)][chunk_size (8 bytes)]
 * [route (1 byte)][input memory type (1 byte)][flags (1 byte)]
 */
std::unique_ptr<std::vector<std::uint8_t>> append_trailer(
    std::vector<std::uint8_t> metadata, Trailer const& trailer
) {
    auto ret = std::make_unique<std::vector<std::uint8_t>>(std::move(metadata));
    std::size_t const offset = ret->size();
    ret->resize(offset + trailer_size);
    auto* p = ret->data() + offset;
    encode(p, trailer.message_id);
    encode(p, trailer.payload_size);
    encode(p, trailer.chunk_size);
    encode(p, trailer.route);
    encode(p, trailer.input);
    encode(p, trailer.flags);
    return ret;
}

/// @brief Read the trailer of a received metadata message and remove it.
Trailer pop_trailer(std::vector<std::uint8_t>& msg) {
    RAPIDSMPF_EXPECTS(msg.size() >= trailer_size, "Truncated metadata");
    std::size_t const offset = msg.size() - trailer_size;
    auto const* p = msg.data() + offset;
    Trailer ret{};
    decode(p, ret.message_id);
    decode(p, ret.payload_size);
    decode(p, ret.chunk_size);
    decode(p, ret.route);
    decode(p, ret.input);
    decode(p, ret.flags);
    msg.resize(offset);
    return ret;
}

/// Size of a serialized clear to send.
constexpr std::size_t cts_size = 2 * sizeof(std::uint64_t) + sizeof(std::uint8_t);

/**
 * @brief Serialize a clear to send.
 *
 * Format: [message_id (8 bytes)][cleared chunks (8 bytes)][chunked (1 byte)]
 */
std::unique_ptr<std::vector<std::uint8_t>> encode_cts(
    std::uint64_t message_id, std::uint64_t cleared, bool chunked
) {
    auto ret = std::make_unique<std::vector<std::uint8_t>>(cts_size);
    auto* p = ret->data();
    encode(p, message_id);
    encode(p, cleared);
    encode(p, static_cast<std::uint8_t>(chunked ? 1 : 0));
    return ret;
}

/// @brief The memory types @p route takes as input, in decreasing preference.
std::vector<MemoryType> inputs_of(Route const& route) {
    std::vector<MemoryType> ret;
    for (MemoryType type : MEMORY_TYPES) {
        if (std::ranges::any_of(route.transfer_memory_types(), [&](auto const& t) {
                return t.input == type;
            }))
        {
            ret.push_back(type);
        }
    }
    return ret;
}

/// @brief The memory types @p route can write a payload sent in @p input into, in
/// decreasing preference.
std::vector<MemoryType> outputs_of(Route const& route, MemoryType input) {
    std::vector<MemoryType> ret;
    for (MemoryType type : MEMORY_TYPES) {
        if (contains(
                route.transfer_memory_types(),
                TransferMemoryTypes{.input = input, .output = type}
            ))
        {
            ret.push_back(type);
        }
    }
    return ret;
}

/// @brief Whether the future @p f is ready, without waiting.
bool is_ready(std::shared_future<void> const& f) {
    return f.wait_for(std::chrono::seconds{0}) == std::future_status::ready;
}

}  // namespace

RoutedMetadataPayloadExchange::RoutedMetadataPayloadExchange(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    std::vector<Rank> peers,
    AllocateBufferFn allocate,
    BufferResource* br
)
    : comm_{std::move(comm)},
      metadata_tag_{op_id, 0},
      cts_tag_{op_id, 2},
      allocate_{std::move(allocate)},
      br_{br},
      staging_chunk_size_{br != nullptr ? br->staging_chunk_size() : 0} {
    static_assert(std::is_same_v<TransferID, Route::TransferID>);
    RAPIDSMPF_EXPECTS(br_ != nullptr, "the buffer resource pointer cannot be NULL");
    RAPIDSMPF_EXPECTS(
        allocate_ != nullptr,
        "the receive buffer allocator cannot be empty",
        std::invalid_argument
    );
    for (Rank peer : peers) {
        RAPIDSMPF_EXPECTS(
            peer >= 0 && peer < comm_->nranks(),
            "peer is not a valid rank",
            std::out_of_range
        );
        RAPIDSMPF_EXPECTS(
            peer != comm_->rank(),
            "peers cannot include the calling rank",
            std::invalid_argument
        );
        RAPIDSMPF_EXPECTS(
            peers_.try_emplace(peer).second,
            "peers cannot contain duplicates",
            std::invalid_argument
        );
    }
    statistics_ = br_->statistics();

    routes_.push_back(std::make_unique<TagRoute>(comm_, Tag{op_id, 1}));
}

void RoutedMetadataPayloadExchange::return_to_pool(
    StagingPool* pool, std::shared_ptr<Holder> const& holder
) {
    // A holder still shared is used by a transfer or a copy in flight.
    if (pool != nullptr && holder != nullptr && holder.use_count() == 1
        && holder->buffer != nullptr)
    {
        holder->buffer->unlock();
        pool->release(std::move(holder->buffer));
    }
}

RoutedMetadataPayloadExchange::~RoutedMetadataPayloadExchange() noexcept {
    // Wait for the staging copies in flight, and give back the pool buffers that
    // nothing uses anymore. A pool buffer still used by a transfer in flight is freed
    // with its transfer instead.
    auto* const send_pool = br_->send_staging_pool();
    auto* const recv_pool = br_->recv_staging_pool();
    try {
        for (auto& [_, state] : peers_) {
            for (auto& out : state.outgoing) {
                for (auto& chunk : out.staging) {
                    if (chunk.copy.valid()) {
                        chunk.copy.wait();
                    }
                    return_to_pool(send_pool, chunk.pool_buffer);
                }
            }
            for (auto* list : {&state.incoming, &state.in_transit}) {
                for (auto& in : *list) {
                    for (auto& [_, chunk] : in.staged) {
                        if (chunk.copy.valid()) {
                            chunk.copy.wait();
                        }
                        return_to_pool(recv_pool, chunk.pool_buffer);
                    }
                }
            }
        }
        for (auto& [_, sending] : sending_) {
            for (auto& [_, holder] : sending.pool_buffers) {
                return_to_pool(send_pool, holder);
            }
        }
    } catch (...) {
        // Ignore failures to give back pool buffers.
    }
    if (finished_ && is_idle()) {
        return;
    }
    try {
        comm_->logger()->warn(
            "destroying a RoutedMetadataPayloadExchange that is not finished and idle (",
            finished_ ? "finished" : "not finished",
            ", metadata sends in flight: ",
            metadata_sends_.size(),
            ", payload transfers in flight: ",
            std::ranges::all_of(routes_, [](auto const& t) { return t->is_idle(); })
                ? "no"
                : "yes",
            ", uncollected received messages: ",
            received_messages_.size(),
            ", unreleased sent messages: ",
            sent_messages_.size(),
            ")"
        );
    } catch (...) {
        // Ignore logging failures.
    }
}

std::span<MemoryType const> RoutedMetadataPayloadExchange::sendable_memory_types(
    [[maybe_unused]] Rank dst
) const {
    // Payloads no route takes are staged, so every memory type is sendable.
    return MEMORY_TYPES;
}

std::uint8_t RoutedMetadataPayloadExchange::select_route(MemoryType input) const {
    for (std::size_t i = 0; i < routes_.size(); ++i) {
        if (contains(inputs_of(*routes_[i]), input)) {
            return safe_cast<std::uint8_t>(i);
        }
    }
    // No route takes `input`, so the payload is staged for the preferred route.
    return 0;
}

std::uint64_t RoutedMetadataPayloadExchange::num_chunks(
    std::size_t payload_size, bool chunked
) const noexcept {
    if (!chunked) {
        return 1;
    }
    return (payload_size + staging_chunk_size_ - 1) / staging_chunk_size_;
}

std::size_t RoutedMetadataPayloadExchange::chunk_bytes(
    std::size_t payload_size, bool chunked, std::uint64_t index
) const noexcept {
    if (!chunked) {
        return payload_size;
    }
    return std::min(staging_chunk_size_, payload_size - index * staging_chunk_size_);
}

std::shared_future<void> RoutedMetadataPayloadExchange::submit_staging_copy(
    std::shared_ptr<Holder> dst,
    std::shared_ptr<Holder> src,
    std::size_t size,
    std::size_t dst_offset,
    std::size_t src_offset
) {
    return br_->copy_worker()
        .submit([statistics = statistics_,
                 dst = std::move(dst),
                 src = std::move(src),
                 size,
                 dst_offset,
                 src_offset] {
            auto const t0 = Clock::now();
            buffer_copy(
                statistics,
                *dst->buffer,
                *src->buffer,
                size,
                safe_cast<std::ptrdiff_t>(dst_offset),
                safe_cast<std::ptrdiff_t>(src_offset)
            );
            dst->buffer->stream().sync();
            statistics->add_duration_stat(
                "metadata-payload-exchange-staging-copies", Clock::now() - t0
            );
        })
        .share();
}

void RoutedMetadataPayloadExchange::send(std::unique_ptr<Message> message) {
    std::vector<std::unique_ptr<Message>> messages;
    messages.push_back(std::move(message));
    send(std::move(messages));
}

void RoutedMetadataPayloadExchange::send(
    std::vector<std::unique_ptr<Message>>&& messages
) {
    auto const t0 = Clock::now();
    auto& log = *comm_->logger();

    RAPIDSMPF_EXPECTS(!finished_, "send() called after finish()");
    // The sequence of a transfer ID is 32 bits, see `TransferID`.
    constexpr std::uint64_t max_messages = std::uint64_t{1} << 32;
    RAPIDSMPF_EXPECTS(
        messages.size() <= max_messages - next_message_id_,
        "the exchange has sent too many messages",
        std::overflow_error
    );

    for (auto const& message : messages) {
        auto const dst = message->peer_rank();
        RAPIDSMPF_EXPECTS(
            peers_.contains(dst), "the destination is not a peer", std::invalid_argument
        );
        auto const* data = message->data();
        if (data == nullptr || data->size == 0) {
            continue;
        }
        RAPIDSMPF_EXPECTS(
            contains(sendable_memory_types(dst), data->mem_type()),
            "the payload's memory type is not sendable to its destination",
            std::invalid_argument
        );
        RAPIDSMPF_EXPECTS(
            contains(
                inputs_of(*routes_[select_route(data->mem_type())]), data->mem_type()
            ) || br_->send_staging_pool() != nullptr,
            "the payload needs staging, but the buffer resource has no staging pools",
            std::logic_error
        );
    }

    // Throws a failed staging copy of an earlier message before anything is sent.
    start_sends();

    for (auto&& message : messages) {
        auto const dst = message->peer_rank();
        auto& state = peers_.at(dst);
        bool const retain = message->after_send() == AfterSend::RETAIN;
        Outgoing out{
            // Format: [rank (32 bits)][sequence (32 bits)]
            .id = (safe_cast<std::uint64_t>(comm_->rank()) << 32) | next_message_id_++,
        };
        // A zero-size payload isn't moved, it stays with its message.
        out.payload_size = (message->data() != nullptr) ? message->data()->size : 0;
        MemoryType input = MemoryType::HOST;
        if (out.payload_size > 0) {
            auto payload = message->release_data();
            input = payload->mem_type();
            out.route = select_route(input);
            out.needs_staging = !contains(inputs_of(*routes_[out.route]), input);
            if (out.needs_staging) {
                // The route reads the payload from the send staging pool.
                input = br_->send_staging_pool()->mem_type();
            }
            out.handshake = out.needs_staging || out.payload_size > staging_chunk_size_;
            out.payload = std::make_shared<Holder>(Holder{std::move(payload)});
        }

        log.trace("send metadata to ", dst, " (message_id=", out.id, ")");
        // A retained message keeps its metadata, so it is copied. Otherwise, it is
        // released to avoid the copy.
        metadata_sends_.push_back(comm_->send(
            append_trailer(
                retain ? message->metadata() : message->release_metadata(),
                {.message_id = out.id,
                 .payload_size = out.payload_size,
                 .chunk_size = staging_chunk_size_,
                 .route = out.route,
                 .input = static_cast<std::uint8_t>(input),
                 .flags = out.needs_staging ? flag_needs_staging : std::uint8_t{0}}
            ),
            dst,
            metadata_tag_
        ));
        out.sent_at = Clock::now();
        state.messages_sent++;

        if (retain) {
            if (out.payload_size > 0) {
                retained_payloads_.emplace(out.id, nullptr);
            }
            state.retained.push_back(
                {.message = std::move(message),
                 .id = out.id,
                 .has_payload = out.payload_size > 0}
            );
        }
        if (out.payload_size > 0) {
            // Start the payload right away when nothing to its peer waits, so payloads
            // to different peers start in the order the messages were given.
            if (state.outgoing.empty() && !out.handshake && start_payload(dst, out)) {
                continue;
            }
            if (out.handshake) {
                state.awaiting_cts++;
            }
            state.outgoing.push_back(std::move(out));
        }
    }
    start_sends();

    statistics_->add_duration_stat(
        "metadata-payload-exchange-send-messages", Clock::now() - t0
    );
}

void RoutedMetadataPayloadExchange::start_sends() {
    for (auto& [dst, state] : peers_) {
        auto& outgoing = state.outgoing;
        // Payloads start moving in message order, so a payload that can't move yet
        // holds back the later payloads to the peer.
        while (!outgoing.empty()) {
            auto& out = outgoing.front();
            if (!start_payload(dst, out)) {
                break;
            }
            if (out.handshake) {
                state.awaiting_cts--;
                cts_received_.erase(out.id);
            }
            outgoing.pop_front();
        }
    }
}

bool RoutedMetadataPayloadExchange::start_payload(Rank dst, Outgoing& out) {
    ClearToSend const* cts = nullptr;
    if (out.handshake) {
        auto it = cts_received_.find(out.id);
        if (it == cts_received_.end()) {
            return false;
        }
        cts = &it->second;
    }
    if (!out.started) {
        // The route reads the payload directly, so its latest write must be done.
        if (!out.needs_staging && !out.payload->buffer->is_latest_write_done()) {
            return false;
        }
        out.started = true;
        out.chunked = (cts != nullptr) && cts->chunked;
        out.num_chunks = num_chunks(out.payload_size, out.chunked);
        if (cts != nullptr) {
            statistics_->add_duration_stat(
                "metadata-payload-exchange-cts-wait", cts->first_at - out.sent_at
            );
        }
        if (out.chunked) {
            statistics_->add_bytes_stat(
                "metadata-payload-exchange-chunked-transfers", out.payload_size
            );
        }
        if (out.needs_staging) {
            statistics_->add_bytes_stat(
                "metadata-payload-exchange-staging-sends", out.payload_size
            );
        }
        auto& sending = sending_[out.id];
        sending.payload = out.payload;
        sending.retain = retained_payloads_.contains(out.id);
    }
    // A chunk moves only once the receiver has posted its receive. Without a
    // handshake, the payload is a single chunk the receiver receives as it comes.
    std::uint64_t const cleared = (cts != nullptr) ? cts->cleared : out.num_chunks;
    auto& route = *routes_[out.route];
    auto& sending = sending_.at(out.id);

    if (!out.needs_staging) {
        auto const* data = out.payload->buffer->data();
        for (; out.next_chunk < cleared; ++out.next_chunk) {
            auto const i = out.next_chunk;
            route.send(
                dst,
                {.id = out.id, .chunk = i},
                data + (i * staging_chunk_size_),
                chunk_bytes(out.payload_size, out.chunked, i),
                out.payload
            );
            sending.pending++;
        }
    } else {
        // Copy the cleared chunks into send pool buffers, while there are free ones.
        auto* pool = br_->send_staging_pool();
        while (out.next_chunk < cleared) {
            auto buffer = pool->try_acquire();
            if (buffer == nullptr) {
                break;
            }
            auto const i = out.next_chunk++;
            auto holder = std::make_shared<Holder>(Holder{std::move(buffer)});
            auto copy = submit_staging_copy(
                holder,
                out.payload,
                chunk_bytes(out.payload_size, out.chunked, i),
                0,
                i * staging_chunk_size_
            );
            out.staging.push_back(
                {.index = i, .pool_buffer = std::move(holder), .copy = std::move(copy)}
            );
        }
        // Send the chunks whose copy is done, in chunk order.
        while (!out.staging.empty() && is_ready(out.staging.front().copy)) {
            auto& chunk = out.staging.front();
            // Throws again on every call if the copy failed, since the chunk stays.
            chunk.copy.get();
            route.send(
                dst,
                {.id = out.id, .chunk = chunk.index},
                chunk.pool_buffer->buffer->data(),
                chunk_bytes(out.payload_size, out.chunked, chunk.index),
                chunk.pool_buffer
            );
            sending.pool_buffers.emplace(chunk.index, std::move(chunk.pool_buffer));
            sending.pending++;
            out.staging.pop_front();
        }
    }
    bool const all_moving = out.next_chunk == out.num_chunks && out.staging.empty();
    sending.all_started = all_moving;
    return all_moving;
}

void RoutedMetadataPayloadExchange::receive_cts() {
    for (auto& [peer, state] : peers_) {
        // Only poll a peer that owes a clear to send, so that a later exchange reusing
        // the operation ID can't have its messages taken.
        if (state.awaiting_cts == 0) {
            continue;
        }
        while (auto msg = comm_->recv_from(peer, cts_tag_)) {
            RAPIDSMPF_EXPECTS(msg->size() == cts_size, "corrupt clear to send");
            auto const* p = msg->data();
            std::uint64_t id{0};
            std::uint64_t cleared{0};
            std::uint8_t chunked{0};
            decode(p, id);
            decode(p, cleared);
            decode(p, chunked);
            auto [it, inserted] = cts_received_.try_emplace(id);
            if (inserted) {
                it->second.first_at = Clock::now();
                it->second.chunked = chunked != 0;
            }
            it->second.cleared = std::max(it->second.cleared, cleared);
        }
    }
}

void RoutedMetadataPayloadExchange::send_cts(
    Rank dst, TransferID id, bool chunked, std::uint64_t cleared
) {
    metadata_sends_.push_back(
        comm_->send(encode_cts(id, cleared, chunked), dst, cts_tag_)
    );
}

void RoutedMetadataPayloadExchange::progress() {
    auto const t0 = Clock::now();

    // First, so that sends in flight are observed to complete even if a later step
    // throws, for example a failed staging copy.
    if (!metadata_sends_.empty()) {
        std::ignore = comm_->test_some(metadata_sends_);
    }
    receive_cts();
    start_sends();
    receive_metadata();
    allocate_receive_buffers();
    start_payload_receives();
    progress_routes();
    complete_receive_copies();
    deliver_received();
    release_retained();

    statistics_->add_duration_stat(
        "metadata-payload-exchange-progress", Clock::now() - t0
    );
}

std::vector<std::unique_ptr<RoutedMetadataPayloadExchange::Message>>
RoutedMetadataPayloadExchange::recv() {
    return std::move(received_messages_);
}

std::vector<std::unique_ptr<RoutedMetadataPayloadExchange::Message>>
RoutedMetadataPayloadExchange::release_sent() {
    return std::move(sent_messages_);
}

void RoutedMetadataPayloadExchange::finish() {
    if (finished_) {
        return;
    }
    finished_ = true;

    // Send a termination marker to every peer, with the number of messages sent to it
    // in place of the payload size, so the peer knows when it has received them all.
    for (auto const& [peer, state] : peers_) {
        metadata_sends_.push_back(comm_->send(
            append_trailer(
                {},
                {.message_id = termination_sentinel,
                 .payload_size = state.messages_sent,
                 .chunk_size = staging_chunk_size_,
                 .route = 0,
                 .input = 0,
                 .flags = 0}
            ),
            peer,
            metadata_tag_
        ));
    }
}

bool RoutedMetadataPayloadExchange::is_finished() const {
    return finished_;
}

bool RoutedMetadataPayloadExchange::is_idle() const {
    if (!metadata_sends_.empty() || !received_messages_.empty() || !sent_messages_.empty()
        || !sending_.empty()
        || !std::ranges::all_of(routes_, [](auto const& t) { return t->is_idle(); }))
    {
        return false;
    }
    // After finish(), also require all peers to have sent their termination markers
    // and all their messages to have been received.
    return std::ranges::all_of(peers_, [&](auto const& peer) {
        return peer.second.io_idle() && (!finished_ || peer.second.received_all());
    });
}

void RoutedMetadataPayloadExchange::receive_metadata() {
    auto& log = *comm_->logger();
    auto const t0 = Clock::now();

    // Use per-peer recv_from to avoid consuming messages belonging to a future
    // collective on the same tag (see rapidsai/rapidsmpf#927).
    // A termination marker can arrive before the staged messages it counts, so stop at
    // the counted messages, not at the marker. Later messages on the tag belong to the
    // peer's next collective.
    for (auto& [peer, state] : peers_) {
        while (!state.received_all()) {
            auto msg = comm_->recv_from(peer, metadata_tag_);
            if (!msg) {
                break;
            }
            Trailer const trailer = pop_trailer(*msg);

            if (trailer.message_id == termination_sentinel) {
                state.messages_expected = trailer.payload_size;
                state.terminated = true;
                log.trace(
                    "recv termination from ",
                    peer,
                    " (expected_messages=",
                    trailer.payload_size,
                    ")"
                );
                break;
            }
            RAPIDSMPF_EXPECTS(
                trailer.payload_size == 0
                    || (trailer.route < routes_.size()
                        && trailer.input < MEMORY_TYPES.size()
                        && contains(
                            inputs_of(*routes_[trailer.route]),
                            static_cast<MemoryType>(trailer.input)
                        )),
                "corrupt metadata trailer"
            );
            RAPIDSMPF_EXPECTS(
                trailer.chunk_size == staging_chunk_size_,
                "a peer uses a different staging chunk size",
                std::invalid_argument
            );
            state.messages_received++;
            log.trace("recv_from ", peer, " (message_id=", trailer.message_id, ")");

            bool const sender_stages = (trailer.flags & flag_needs_staging) != 0;
            state.incoming.push_back(
                Incoming{
                    .message = std::make_unique<Message>(peer, std::move(*msg), nullptr),
                    .id = trailer.message_id,
                    .payload_size = trailer.payload_size,
                    .route = trailer.route,
                    .input = static_cast<MemoryType>(trailer.input),
                    .sender_stages = sender_stages,
                    .handshake =
                        sender_stages || trailer.payload_size > staging_chunk_size_,
                }
            );
        }
    }

    statistics_->add_duration_stat(
        "metadata-payload-exchange-receive-metadata", Clock::now() - t0
    );
}

void RoutedMetadataPayloadExchange::allocate_receive_buffers() {
    // Allocate for the next message per peer whose payload can be received, and one
    // message ahead. Buffers are allocated in message order per peer.
    constexpr std::size_t max_allocated = 2;
    for (auto& [_, state] : peers_) {
        std::size_t num_allocated = 0;
        for (auto& in : state.incoming) {
            if (in.payload_size == 0) {
                continue;
            }
            if (num_allocated == max_allocated) {
                break;
            }
            ++num_allocated;
            if (in.dest != nullptr) {
                continue;
            }
            auto buffer = allocate_(br_, in.payload_size);
            if (buffer == nullptr) {
                break;
            }
            RAPIDSMPF_EXPECTS(
                buffer->size == in.payload_size,
                "the receive buffer allocator returned a buffer of the wrong size",
                std::logic_error
            );
            in.dest = std::make_shared<Holder>(Holder{std::move(buffer)});
        }
    }
}

void RoutedMetadataPayloadExchange::start_payload_receives() {
    auto const t0 = Clock::now();

    for (auto& [src, state] : peers_) {
        auto& incoming = state.incoming;
        while (!incoming.empty()) {
            auto& in = incoming.front();
            if (in.payload_size == 0) {
                // A message without payload is delivered once no earlier message from
                // the same peer is still waiting for its payload.
                if (!state.in_transit.empty()) {
                    break;
                }
                received_messages_.push_back(std::move(in.message));
                incoming.pop_front();
                continue;
            }
            if (in.dest == nullptr || !post_receives(src, in)) {
                break;
            }
            state.in_transit.push_back(std::move(in));
            incoming.pop_front();
        }
    }

    statistics_->add_duration_stat(
        "metadata-payload-exchange-setup-data-receives", Clock::now() - t0
    );
}

bool RoutedMetadataPayloadExchange::post_receives(Rank src, Incoming& in) {
    auto& route = *routes_[in.route];
    if (!in.started) {
        auto& buffer = *in.dest->buffer;
        in.direct = contains(outputs_of(route, in.input), buffer.mem_type());
        // The route writes into the receive buffer, so it must be ready.
        if (in.direct && !buffer.is_latest_write_done()) {
            return false;
        }
        RAPIDSMPF_EXPECTS(
            in.direct || br_->recv_staging_pool() != nullptr,
            "a received payload needs staging, but the buffer resource has no staging "
            "pools",
            std::logic_error
        );
        // A payload moves in chunks if either side stages it. A payload without
        // handshake is at most one chunk.
        in.chunked = in.sender_stages || !in.direct;
        in.num_chunks = num_chunks(in.payload_size, in.chunked);
        in.started = true;
        receiving_src_.emplace(in.id, src);
        if (!in.direct) {
            statistics_->add_bytes_stat(
                "metadata-payload-exchange-staging-receives", in.payload_size
            );
        }
    }
    auto const posted_before = in.next_chunk;
    if (in.direct) {
        // The receive buffer stays locked until the message is delivered.
        auto* data = in.dest->buffer->exclusive_data_access();
        for (; in.next_chunk < in.num_chunks; ++in.next_chunk) {
            auto const i = in.next_chunk;
            route.recv(
                src,
                {.id = in.id, .chunk = i},
                data + (i * staging_chunk_size_),
                chunk_bytes(in.payload_size, in.chunked, i),
                in.dest
            );
            in.pending++;
        }
    } else {
        // Receive into receive pool buffers, while there are free ones.
        auto* pool = br_->recv_staging_pool();
        while (in.next_chunk < in.num_chunks) {
            auto buffer = pool->try_acquire();
            if (buffer == nullptr) {
                break;
            }
            auto const i = in.next_chunk++;
            auto holder = std::make_shared<Holder>(Holder{std::move(buffer)});
            // The pool buffer stays locked until the chunk is received.
            route.recv(
                src,
                {.id = in.id, .chunk = i},
                holder->buffer->exclusive_data_access(),
                chunk_bytes(in.payload_size, in.chunked, i),
                holder
            );
            in.staged.emplace(
                i, StagedChunk{.index = i, .pool_buffer = std::move(holder)}
            );
            in.pending++;
        }
    }
    // Clear the sender to send the chunks posted so far.
    if (in.handshake && in.next_chunk > posted_before) {
        send_cts(src, in.id, in.chunked, in.next_chunk);
    }
    return in.next_chunk == in.num_chunks;
}

RoutedMetadataPayloadExchange::Incoming& RoutedMetadataPayloadExchange::receiving(
    TransferID id
) {
    auto& state = peers_.at(receiving_src_.at(id));
    for (auto* list : {&state.in_transit, &state.incoming}) {
        auto it = std::ranges::find(*list, id, &Incoming::id);
        if (it != list->end()) {
            return *it;
        }
    }
    RAPIDSMPF_FAIL("received a chunk of an unknown message", std::logic_error);
}

void RoutedMetadataPayloadExchange::progress_routes() {
    auto const t0 = Clock::now();
    for (auto& route : routes_) {
        auto completed = route->progress();
        for (auto const& key : completed.received) {
            auto& in = receiving(key.id);
            if (in.direct) {
                in.pending--;
                continue;
            }
            // Copy the chunk from its pool buffer into the receive buffer.
            auto& chunk = in.staged.at(key.chunk);
            chunk.pool_buffer->buffer->unlock();
            chunk.copy = submit_staging_copy(
                in.dest,
                chunk.pool_buffer,
                chunk_bytes(in.payload_size, in.chunked, key.chunk),
                key.chunk * staging_chunk_size_,
                0
            );
        }
        for (auto const& key : completed.sent) {
            auto it = sending_.find(key.id);
            RAPIDSMPF_EXPECTS(it != sending_.end(), "sent a chunk of an unknown message");
            auto& sending = it->second;
            sending.pending--;
            if (auto node = sending.pool_buffers.extract(key.chunk)) {
                br_->send_staging_pool()->release(std::move(node.mapped()->buffer));
            }
            if (sending.all_started && sending.pending == 0) {
                // The payloads of messages sent with `AfterSend::DISCARD` are freed
                // here.
                if (sending.retain) {
                    retained_payloads_.at(key.id) = std::move(sending.payload->buffer);
                }
                sending_.erase(it);
            }
        }
    }
    statistics_->add_duration_stat(
        "metadata-payload-exchange-complete-data-transfers", Clock::now() - t0
    );
}

void RoutedMetadataPayloadExchange::complete_receive_copies() {
    auto* pool = br_->recv_staging_pool();
    for (auto& [_, state] : peers_) {
        for (auto* list : {&state.incoming, &state.in_transit}) {
            for (auto& in : *list) {
                for (auto it = in.staged.begin(); it != in.staged.end();) {
                    auto& chunk = it->second;
                    if (!chunk.copy.valid() || !is_ready(chunk.copy)) {
                        ++it;
                        continue;
                    }
                    // Throws again on every call if the copy failed, since the chunk
                    // stays.
                    chunk.copy.get();
                    pool->release(std::move(chunk.pool_buffer->buffer));
                    in.pending--;
                    it = in.staged.erase(it);
                }
            }
        }
    }
}

void RoutedMetadataPayloadExchange::deliver_received() {
    auto const t0 = Clock::now();

    // Deliver in order per peer, stopping at the first message without its payload.
    for (auto& [_, state] : peers_) {
        auto& in_transit = state.in_transit;
        while (!in_transit.empty() && in_transit.front().is_complete()) {
            auto& in = in_transit.front();
            if (in.direct) {
                in.dest->buffer->unlock();
            }
            in.message->set_data(std::move(in.dest->buffer));
            receiving_src_.erase(in.id);
            received_messages_.push_back(std::move(in.message));
            in_transit.pop_front();
        }
    }

    statistics_->add_duration_stat(
        "metadata-payload-exchange-complete-data-transfers", Clock::now() - t0
    );
}

void RoutedMetadataPayloadExchange::release_retained() {
    for (auto& [_, state] : peers_) {
        auto& retained = state.retained;
        // Release messages in send order, stopping at the first incomplete send.
        while (!retained.empty()) {
            auto& r = retained.front();
            if (r.has_payload) {
                auto it = retained_payloads_.find(r.id);
                RAPIDSMPF_EXPECTS(
                    it != retained_payloads_.end(), "retained payload not found"
                );
                if (it->second == nullptr) {
                    break;
                }
                r.message->set_data(std::move(it->second));
                retained_payloads_.erase(it);
            }
            sent_messages_.push_back(std::move(r.message));
            retained.pop_front();
        }
    }
}

}  // namespace rapidsmpf::communicator
