#include "drafter.hpp"

#include <algorithm>
#include <stdexcept>

namespace dsv41 {
namespace {

constexpr unsigned kMaxMisses = 4;
constexpr unsigned kMaxEmptyAttempts = 64;
constexpr unsigned kMinCooldown = 16;
constexpr unsigned kMaxCooldown = 512;

} // namespace

uint64_t SuffixDrafter::hash(size_t start, size_t length) const {
    uint64_t h = length;
    for (size_t i = start; i < start + length; ++i) {
        h = (h ^ static_cast<uint32_t>(history_[i])) * UINT64_C(1099511628211);
    }
    return h;
}

void SuffixDrafter::append(int32_t token) {
    // Only index occurrences with a known continuation.
    for (size_t len = 3; len <= 8 && len <= history_.size(); ++len) {
        const size_t start = history_.size() - len;
        const uint64_t key = hash(start, len);
        auto& index = index_[len - 3];
        auto [it, end] = index.equal_range(key);
        for (; it != end; ++it) {
            if (std::equal(history_.begin() + start, history_.end(), history_.begin() + it->second)) {
                it->second = start;
                break;
            }
        }
        if (it == end) index.emplace(key, start);
    }
    history_.push_back(token);
}

void SuffixDrafter::reset(std::span<const int32_t> confirmed) {
    history_.clear();
    history_.reserve(confirmed.size());
    for (auto& index : index_) index.clear();
    proposal_.clear();
    misses_ = 0;
    empty_attempts_ = 0;
    cooldown_ = 0;
    backoff_ = 0;
    attempted_ = false;
    for (int32_t token : confirmed) append(token);
}

DraftProposal SuffixDrafter::propose(size_t max_tokens, DraftMode mode) {
    proposal_.clear();
    attempted_ = false;
    if (cooldown_ > 0) {
        --cooldown_;
        return {};
    }
    attempted_ = mode == DraftMode::Greedy && max_tokens > 0;
    if (!attempted_) return {};
    for (size_t len = std::min<size_t>(history_.size(), 8); len >= 3; --len) {
        const size_t suffix = history_.size() - len;
        auto [it, end] = index_[len - 3].equal_range(hash(suffix, len));
        size_t continuation = 0;
        for (; it != end; ++it) {
            const size_t start = it->second;
            if (start + len > continuation &&
                std::equal(history_.begin() + start, history_.begin() + start + len,
                           history_.begin() + suffix)) {
                continuation = start + len;
            }
        }
        if (continuation) {
            // A short context match can be incidental. Limit the target work it can trigger
            // until a longer suffix matches. The caller can precheck the first proposed token.
            const size_t budget = len < 6 ? std::min<size_t>(max_tokens, 4) : max_tokens;
            auto first = history_.begin() + continuation;
            proposal_.assign(first, first + std::min(budget, history_.size() - continuation));
            break;
        }
    }
    return {proposal_, {}};
}

void SuffixDrafter::commit(size_t accepted, std::span<const int32_t> bonus) {
    if (accepted > proposal_.size()) throw std::invalid_argument("accepted token count exceeds proposal");
    if (attempted_) {
        if (proposal_.empty()) ++empty_attempts_;
        else empty_attempts_ = 0;
    }
    // Only a proposal whose first token matched the bonus was sent to the target with a draft.
    // A first-token miss is free, so it does not count against drafting.
    if (accepted > 0 && proposal_.size() > 1) {
        if (accepted < (proposal_.size() + 1) / 2) {
            ++misses_;
        } else {
            misses_ = 0;
            backoff_ = 0;
        }
    }
    if (misses_ >= kMaxMisses || empty_attempts_ >= kMaxEmptyAttempts) {
        backoff_ = backoff_ ? std::min(2 * backoff_, kMaxCooldown) : kMinCooldown;
        cooldown_ = backoff_;
        misses_ = 0;
        empty_attempts_ = 0;
    }
    for (size_t i = 0; i < accepted; ++i) append(proposal_[i]);
    for (int32_t token : bonus) append(token);
    abort();
}

void SuffixDrafter::abort() {
    proposal_.clear();
    attempted_ = false;
}

} // namespace dsv41
