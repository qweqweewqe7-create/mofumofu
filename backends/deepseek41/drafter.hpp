#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace dsv41 {

enum class DraftMode { Greedy, Sampling };

struct DraftProposal {
    std::vector<int32_t> tokens;
    // For sampling adapters, one full conditional probability distribution per draft token.
    std::vector<std::vector<float>> probabilities;
};

class IDrafter {
public:
    virtual ~IDrafter() = default;
    virtual void reset(std::span<const int32_t> confirmed) = 0;
    // Propose a continuation of the confirmed history. Greedy callers can check its first token
    // against a bonus they already know before asking the target to verify a batch.
    virtual DraftProposal propose(size_t max_tokens, DraftMode mode) = 0;
    // Append the accepted portion of the latest proposal and the optional new bonus. With the
    // greedy precheck, accepted == 0 means the first token missed the bonus (no target work).
    virtual void commit(size_t accepted, std::span<const int32_t> bonus) = 0;
    virtual void abort() = 0;
};

class SuffixDrafter final : public IDrafter {
public:
    void reset(std::span<const int32_t> confirmed) override;
    DraftProposal propose(size_t max_tokens, DraftMode mode) override;
    void commit(size_t accepted, std::span<const int32_t> bonus) override;
    void abort() override;
    // Proposals pause after repeated costly misses or empty lookups. History is still indexed and
    // drafting resumes after a cooldown that doubles while the pauses repeat.
    bool bypassed() const { return cooldown_ > 0; }

private:
    uint64_t hash(size_t start, size_t length) const;
    void append(int32_t token);

    std::vector<int32_t> history_;
    std::array<std::unordered_multimap<uint64_t, size_t>, 6> index_;
    std::vector<int32_t> proposal_;
    unsigned misses_ = 0;
    unsigned empty_attempts_ = 0;
    unsigned cooldown_ = 0;
    unsigned backoff_ = 0;
    bool attempted_ = false;
};

} // namespace dsv41
