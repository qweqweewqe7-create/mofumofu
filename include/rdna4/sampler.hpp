#pragma once
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <vector>

namespace rdna4 {
struct SamplerConfig {
    float temperature = 0.0f;
    unsigned top_k = 40;
    float top_p = 0.95f, min_p = 0.05f, repeat_penalty = 1.0f;
    unsigned repeat_last_n = 64;
    std::uint64_t seed = 42;
    bool is_greedy() const noexcept { return temperature <= 0.0f && repeat_penalty == 1.0f; }
    // Compact logits can settle a sample only when a filter drops the tail.
    bool can_sample_compact() const noexcept {
        return temperature > 0 && repeat_penalty == 1 && (top_k || min_p > 0 || top_p < 1);
    }
};

struct LogitCandidate {
    std::int32_t id;
    float logit;
};

// A partition of a finite vocabulary. Every omitted logit is <= omitted_logit_upper.
// The view remains valid until the session's next operation.
struct CompactLogits {
    std::span<const LogitCandidate> candidates;
    std::size_t vocab_size = 0;
    float omitted_logit_upper = 0;
    // Optional bounds on the sum of omitted weights with scaled gaps >= -38.
    double tail_lower = 0;
    double tail_upper = std::numeric_limits<double>::infinity();
};

struct Candidate {
    std::int32_t id;
    double weight;
};

// Normalized probabilities of the tokens Sampler::sample() can return for one row of logits.
// Items descend by weight, except when no filter is active: the whole vocabulary then stays in ID order.
struct SampleDist {
    std::vector<Candidate> items;
    double max_scaled = 0; // Largest logit after the repeat penalty and temperature.
    double prob(std::int32_t id) const;
};

class Sampler {
public:
    explicit Sampler(SamplerConfig config = {});
    const SamplerConfig& config() const noexcept { return config_; }
    // The part of history that the repeat penalty reads. Empty when the penalty is off.
    std::span<const std::int32_t> recent(std::span<const std::int32_t> history) const;
    std::int32_t sample(std::span<const float> logits, std::span<const std::int32_t> history = {});
    // allowed is a nonempty, sorted list of unique vocabulary IDs.
    std::int32_t sample_allowed(std::span<const float> logits, std::span<const std::int32_t> allowed,
                                std::span<const std::int32_t> history = {});
    // For unpenalized greedy requests, a legal vocabulary-wide winner settles the masked result.
    static std::optional<std::int32_t> finite_argmax(std::span<const float> logits);
    // An unresolved cutoff leaves the RNG untouched so the same logits can be sampled in full.
    std::optional<std::int32_t> sample_compact(const CompactLogits& logits);

    // Speculative rejection sampling (Leviathan et al. 2023, Chen et al. 2023). When the draft was drawn from
    // draft_dist, or picked without looking at the target row (null draft_dist, a point mass on draft_id),
    // out_token is distributed exactly as target. Returns false when out_token replaces the draft.
    SampleDist distribution(std::span<const float> logits, std::span<const std::int32_t> history = {});
    SampleDist distribution_allowed(std::span<const float> logits, std::span<const std::int32_t> allowed,
                                    std::span<const std::int32_t> history = {});
    // The same from compact logits, unless they leave the cutoff open.
    std::optional<SampleDist> compact_distribution(const CompactLogits& logits);
    std::int32_t sample_from(const SampleDist& dist);
    bool accept_or_resample(const SampleDist& target, std::int32_t draft_id, const SampleDist* draft_dist,
                            std::int32_t& out_token);
private:
    // Leaves the support in candidates_ (unnormalized weights) and returns its mass.
    double select(std::span<const float> logits, std::span<const std::int32_t> history, bool ranked);
    double select_allowed(std::span<const float> logits, std::span<const std::int32_t> allowed,
                          std::span<const std::int32_t> history, bool ranked);
    std::optional<double> select_compact(const CompactLogits& logits);
    SampleDist normalized(double mass) const;
    void order(std::size_t k);
    double weights(double max_scaled);
    std::optional<double> truncate(double total, double tail_lower = 0, double tail_upper = 0,
                                   std::size_t omitted = 0);
    double uniform();
    std::int32_t pick(std::span<const Candidate> items, double mass);
    SamplerConfig config_;
    std::mt19937_64 rng_;
    std::vector<Candidate> candidates_;
    std::vector<Candidate> penalized_; // Adjusted logits of the repeated tokens, by ID.
    std::vector<Candidate> scratch_;
    double max_scaled_ = 0;
};
} // namespace rdna4
