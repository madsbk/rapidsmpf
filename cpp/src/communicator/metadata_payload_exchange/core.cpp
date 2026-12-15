/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <utility>

#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/utils/string.hpp>

namespace rapidsmpf::communicator {

MetadataPayloadExchange::Message::Message(
    Rank peer_rank,
    std::vector<std::uint8_t>&& metadata,
    std::unique_ptr<Buffer> data,
    AfterSend after_send
)
    : peer_rank_(peer_rank),
      metadata_(std::move(metadata)),
      data_(std::move(data)),
      after_send_(after_send) {}

Buffer const* MetadataPayloadExchange::Message::data() const {
    return data_.get();
}

std::vector<std::uint8_t> MetadataPayloadExchange::Message::release_metadata() noexcept {
    return std::move(metadata_);
}

std::unique_ptr<Buffer> MetadataPayloadExchange::Message::release_data() noexcept {
    return std::move(data_);
}

void MetadataPayloadExchange::Message::set_data(std::unique_ptr<Buffer> buffer) {
    RAPIDSMPF_EXPECTS(data_ == nullptr, "data already set");
    data_ = std::move(buffer);
}

FirstFitAllocator::FirstFitAllocator(ReservationContext reservation_context)
    : reservation_context_{reservation_context} {}

std::unique_ptr<Buffer> FirstFitAllocator::operator()(
    BufferResource* br, std::size_t size
) const {
    // `try_reserve()` skips memory types the buffer resource can't reserve.
    auto res = br->try_reserve(size, MEMORY_TYPES, reservation_context_);
    RAPIDSMPF_EXPECTS(
        res.has_value(),
        "no memory type has room for a receive buffer of " + format_nbytes(size),
        rapidsmpf::reservation_error
    );
    return br->make_buffer(br->stream_pool()->get_stream(), std::move(*res));
}

}  // namespace rapidsmpf::communicator
