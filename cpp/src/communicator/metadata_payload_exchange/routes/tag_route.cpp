/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tag_route.hpp"

#include <utility>

#include <rapidsmpf/error.hpp>

namespace rapidsmpf::communicator {

TagRoute::TagRoute(std::shared_ptr<Communicator> comm, Tag tag)
    : comm_{std::move(comm)}, tag_{tag} {
    RAPIDSMPF_EXPECTS(comm_ != nullptr, "the communicator cannot be NULL");
    for (MemoryType in : ADDRESSABLE_MEMORY_TYPES) {
        for (MemoryType out : ADDRESSABLE_MEMORY_TYPES) {
            transfer_memory_types_.push_back({.input = in, .output = out});
        }
    }
}

std::span<TransferMemoryTypes const> TagRoute::transfer_memory_types() const noexcept {
    return transfer_memory_types_;
}

void TagRoute::track(
    InFlight& in_flight, ChunkKey key, std::unique_ptr<Communicator::Future> future
) {
    auto const seq = next_seq_++;
    in_flight.futures.emplace(seq, std::move(future));
    in_flight.keys.emplace(seq, key);
}

void TagRoute::send(
    Rank dst,
    ChunkKey key,
    std::byte const* data,
    std::size_t size,
    std::shared_ptr<void const> owner
) {
    RAPIDSMPF_EXPECTS(data != nullptr && size > 0, "the chunk cannot be empty");
    track(sends_, key, comm_->send_range(data, size, std::move(owner), dst, tag_));
}

void TagRoute::recv(
    Rank src,
    ChunkKey key,
    std::byte* data,
    std::size_t size,
    std::shared_ptr<void const> owner
) {
    RAPIDSMPF_EXPECTS(data != nullptr && size > 0, "the chunk cannot be empty");
    track(recvs_, key, comm_->recv_range(src, tag_, data, size, std::move(owner)));
}

void TagRoute::complete(InFlight& in_flight, std::vector<ChunkKey>& out) {
    if (in_flight.futures.empty()) {
        return;
    }
    for (auto& [seq, future] : comm_->test_some(in_flight.futures)) {
        auto node = in_flight.keys.extract(seq);
        out.push_back(node.mapped());
        // Destroying the completed future releases its owner.
        future.reset();
    }
}

TagRoute::Completed TagRoute::progress() {
    Completed ret;
    complete(sends_, ret.sent);
    complete(recvs_, ret.received);
    return ret;
}

bool TagRoute::is_idle() const {
    return sends_.futures.empty() && recvs_.futures.empty();
}

}  // namespace rapidsmpf::communicator
