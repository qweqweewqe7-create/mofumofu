#pragma once

#include "speculative.hpp"

namespace rdna4 {

class NgramDrafter {
public:
    // The returned proposals refer to the supplied history. Prefer the longest
    // match, then the most recent occurrence with a known continuation.
    std::span<const std::int32_t> propose(std::span<const std::int32_t> history, unsigned max_draft);
    void reset();

private:
    unsigned misses_{}, cooldown_{};
};

// Borrows a target with batch verification support. Owns only CPU state.
std::unique_ptr<SpeculativeSession> lookup_session(Session& target);

} // namespace rdna4
