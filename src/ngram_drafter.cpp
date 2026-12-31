#include <rdna4/ngram_drafter.hpp>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace rdna4 {

unsigned Session::verify_greedy(std::int32_t, std::span<const std::int32_t>, std::int32_t&) {
    throw std::logic_error("target session lacks batch verification");
}

unsigned Session::verify_sampled(std::int32_t, std::span<const std::int32_t>, Sampler&,
                                 std::span<const std::int32_t>, std::int32_t&) {
    throw std::logic_error("target session lacks sampled batch verification");
}

void NgramDrafter::reset() {
    misses_ = cooldown_ = 0;
}

std::span<const std::int32_t> NgramDrafter::propose(std::span<const std::int32_t> history, unsigned max_draft) {
    if (!max_draft || history.size() < 3) return {};
    if (cooldown_) {
        --cooldown_;
        return {};
    }
    for (auto n = std::min<std::size_t>(6, history.size() - 1); n >= 2; --n) {
        const auto suffix = history.last(n);
        for (auto start = history.size() - n; start > 0;) {
            --start;
            const auto candidate = history.subspan(start, n);
            if (!std::equal(suffix.begin(), suffix.end(), candidate.begin())) continue;
            reset();
            const auto rest = history.subspan(start + n);
            return rest.first(std::min<std::size_t>(max_draft, rest.size()));
        }
    }
    misses_ = std::min(misses_ + 1, 6u);
    if (misses_ >= 2) cooldown_ = 1u << (misses_ - 2);
    return {};
}

namespace {
using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

class LookupSession final : public SpeculativeSession {
public:
    explicit LookupSession(Session& target) : target_(target) {
        if (target_.batch_verify_width() < 2)
            throw std::invalid_argument("--draft-lookup requires target batch verification for this model and configuration");
    }

    void reset() override {
        target_.reset();
        drafter_.reset();
        history_.clear();
        draft_ms_ = verify_ms_ = 0;
    }
    std::span<const std::int32_t> committed_tokens() const override {
        const auto committed = target_.committed_tokens();
        return committed.size() == history_.size() ? committed : std::span<const std::int32_t>{};
    }
    std::size_t rewind_prefix(std::size_t max_keep) override {
        if (history_.size() != target_.committed_tokens().size()) return 0;
        const auto kept = target_.rewind_prefix(max_keep);
        if (!kept) return 0;
        history_.resize(kept);
        drafter_.reset();
        draft_ms_ = verify_ms_ = 0;
        return kept;
    }
    bool needs_prefix_checkpoints() const override { return target_.needs_prefix_checkpoints(); }
    void save_prefix_checkpoint() override { target_.save_prefix_checkpoint(); }
    bool accepts_images() const override { return target_.accepts_images(); }
    void set_images(std::span<const ImageInput> images) override { target_.set_images(images); }
    std::span<const ImageInput> images() const override { return target_.images(); }
    ExpertCacheStats expert_cache_stats() const override { return target_.expert_cache_stats(); }
    void prefill(std::span<const std::int32_t> ids, std::span<float> logits) override {
        target_.prefill(ids, logits);
        history_.insert(history_.end(), ids.begin(), ids.end());
        logits_.resize(logits.size());
    }
    void decode(std::int32_t token, std::span<float> logits) override {
        target_.decode(token, logits);
        history_.push_back(token);
    }
    SpeculativeBlock decode_greedy(std::int32_t token, unsigned max_predictions) override {
        return run(token, max_predictions, nullptr, {});
    }
    bool supports_sampled_decode() const override { return target_.supports_sampled_verify(); }
    SpeculativeBlock decode_sampled(std::int32_t token, unsigned max_predictions, Sampler& sampler,
                                    std::span<const std::int32_t> history) override {
        return run(token, max_predictions, &sampler, history);
    }
    double last_draft_ms() const override { return draft_ms_; }
    double last_verify_ms() const override { return verify_ms_; }

private:
    std::int32_t decode_next(std::int32_t token, Sampler* sampler, std::span<const std::int32_t> history) {
        if (!sampler) {
            if (target_.has_greedy_decode()) return target_.decode_greedy(token);
            target_.decode(token, logits_);
            return static_cast<std::int32_t>(std::ranges::max_element(logits_) - logits_.begin());
        }
        if (const auto* rule = sampler->rule()) {
            target_.decode(token, logits_);
            return rule->sample(*sampler, logits_, history);
        }
        const auto& config = sampler->config();
        if (config.can_sample_compact() && target_.has_compact_decode()) {
            CompactLogits packed;
            if (target_.decode_compact(token, config, packed))
                if (const auto id = sampler->sample_compact(packed)) return *id;
            target_.read_decode_logits(logits_);
        } else {
            target_.decode(token, logits_);
        }
        return sampler->sample(logits_, history);
    }
    SpeculativeBlock run(std::int32_t token, unsigned max_predictions, Sampler* sampler,
                         std::span<const std::int32_t> history) {
        if (!max_predictions) return {};
        SpeculativeBlock block;
        const auto start = Clock::now();
        history_.push_back(token);
        const auto width = std::min({max_predictions, target_.batch_verify_width(),
                                     static_cast<unsigned>(block.tokens.size())});
        const auto proposals = drafter_.propose(history_, width - 1);
        draft_ms_ = elapsed_ms(start);
        verify_ms_ = 0;
        if (proposals.empty()) {
            block.tokens[0] = decode_next(token, sampler, history);
            block.produced = 1;
            return block;
        }
        const auto verify_start = Clock::now();
        std::int32_t next{};
        const auto accepted = sampler ? target_.verify_sampled(token, proposals, *sampler, history, next)
                                      : target_.verify_greedy(token, proposals, next);
        verify_ms_ = elapsed_ms(verify_start);
        if (accepted > proposals.size()) throw std::runtime_error("invalid batch verification result");
        std::copy_n(proposals.begin(), accepted, block.tokens.begin());
        block.tokens[accepted] = next;
        block.drafted = static_cast<unsigned>(proposals.size());
        block.produced = accepted + 1;
        history_.insert(history_.end(), block.tokens.begin(), block.tokens.begin() + accepted);
        return block;
    }

    Session& target_;
    NgramDrafter drafter_;
    std::vector<std::int32_t> history_;
    std::vector<float> logits_;
    double draft_ms_{}, verify_ms_{};
};
} // namespace

std::unique_ptr<SpeculativeSession> lookup_session(Session& target) {
    return std::make_unique<LookupSession>(target);
}

} // namespace rdna4
