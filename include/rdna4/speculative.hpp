#pragma once

#include "plan.hpp"
#include "sampler.hpp"
#include "json_grammar.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace rdna4 {

struct SpeculativeBlock {
    std::span<const float> logits; // Contiguous target rows when full logits requested; empty on fast greedy.
    unsigned produced{}, drafted{};
    std::array<std::int32_t, 16> tokens{}; // Populated when logits is empty (fast greedy path).
};

struct ConstrainedDecode {
    const JsonTokenIndex& index;
    std::span<const JsonTokenIndex::Kind> kinds;
    JsonDecodeState state;

    std::vector<std::int32_t> allowed() const { return index.allowed(state, kinds); }
    bool end(std::int32_t id) const {
        using Kind = JsonTokenIndex::Kind;
        return kinds[id] == Kind::End || (kinds[id] == Kind::FramingEnd && state.in_final());
    }
    bool allows(std::int32_t id) const {
        auto trial = state;
        return transition(trial, id, nullptr);
    }
    // What `sampler` picks for a row of logits among the tokens that may come next. Listing them walks the whole vocabulary,
    // so the likely ones are tried first. The outcome is the same.
    std::int32_t sample(Sampler& sampler, std::span<const float> logits, std::span<const std::int32_t> history) const {
        if (const auto id = sampler.sample_legal(logits, [this](std::int32_t i) { return allows(i); }, history)) return *id;
        return sampler.sample_allowed(logits, allowed(), history);
    }
    SampleDist distribution(Sampler& sampler, std::span<const float> logits, std::span<const std::int32_t> history) const {
        if (auto dist = sampler.distribution_legal(logits, [this](std::int32_t i) { return allows(i); }, history)) return *std::move(dist);
        return sampler.distribution_allowed(logits, allowed(), history);
    }
    void advance(std::int32_t id, ReplyChunks* chunks = nullptr) {
        if (!transition(state, id, chunks))
            throw std::runtime_error("structured decode returned a token outside the grammar");
    }
private:
    bool transition(JsonDecodeState& cursor, std::int32_t id, ReplyChunks* chunks) const {
        using Kind = JsonTokenIndex::Kind;
        if (id < 0 || std::size_t(id) >= kinds.size()) return false;
        const auto kind = kinds[id];
        if (end(id)) return cursor.can_finish();
        const bool framing = kind == Kind::Framing || kind == Kind::FramingEnd;
        return (kind == Kind::Text || (framing && !cursor.in_final())) &&
               cursor.advance(index.piece(id), chunks);
    }
};

class SpeculativeSession : public Session {
public:
    using Session::decode_greedy;
    // token is the latest target prediction. max_predictions bounds both verify and commit.
    virtual SpeculativeBlock decode_greedy(std::int32_t token, unsigned max_predictions) = 0;
    virtual SpeculativeBlock decode_greedy_fast(std::int32_t token, unsigned max_predictions) {
        return decode_greedy(token, max_predictions);
    }
    // One round under the sampler's settings (temperature, top-k/top-p/min-p, repeat penalty) with exact
    // rejection sampling. history holds the prompt and generated tokens, ending with token. The block carries
    // the chosen tokens in block.tokens and no logits.
    virtual bool supports_sampled_decode() const { return false; }
    virtual SpeculativeBlock decode_sampled(std::int32_t token, unsigned max_predictions, Sampler& sampler,
                                            std::span<const std::int32_t> history) {
        (void)token; (void)max_predictions; (void)sampler; (void)history;
        throw std::logic_error("sampled speculative decoding is unsupported for this backend");
    }
    // Commit the pending input and all returned tokens except the last prediction.
    // The cursor and penalty history already include the pending input.
    // By default a sampled round whose sampler has the rule: detail::accept_sampled() and RowPicker follow it.
    virtual bool supports_constrained_verify() const { return supports_sampled_decode(); }
    virtual SpeculativeBlock decode_constrained(std::int32_t token, unsigned max_predictions, Sampler& sampler,
                                               std::span<const std::int32_t> history, const ConstrainedDecode& rule) {
        struct Rule {
            Sampler& sampler;
            Rule(Sampler& s, const ConstrainedDecode& r) : sampler(s) { s.set_rule(&r); }
            ~Rule() { sampler.set_rule(nullptr); }
        } scope(sampler, rule);
        return decode_sampled(token, max_predictions, sampler, history);
    }
    virtual double last_draft_ms() const { return 0.0; }
    virtual double last_verify_ms() const { return 0.0; }
    virtual Bytes extra_vram_bytes() const { return 0; }
};

// autotune: InferenceOptions::autotune, null to measure nothing.
std::unique_ptr<ModelBackend> gemma_planned_backend(GemmaPlan, std::shared_ptr<const AutotuneConfig> autotune = {});

namespace detail {
inline unsigned accepted_prefix(std::span<const std::int32_t> draft,
                                std::span<const std::int32_t> target) {
    unsigned accepted = 0;
    while (accepted < draft.size() && accepted < target.size() && draft[accepted] == target[accepted])
        ++accepted;
    return accepted;
}

inline SpeculativeBlock sampled_block(std::span<const std::int32_t> draft, unsigned accepted, std::int32_t next) {
    SpeculativeBlock block;
    std::copy_n(draft.begin(), accepted, block.tokens.begin());
    block.tokens[accepted] = next;
    block.produced = accepted + 1;
    block.drafted = static_cast<unsigned>(draft.size());
    return block;
}

// Target distributions of consecutive rows, under the rule of the sampler if it has one. window is the penalty history and
// gains the accepted tokens.
class RowPicker {
public:
    RowPicker(Sampler& sampler, std::vector<std::int32_t>& window) : sampler_(sampler), window_(window) {
        if (sampler.rule()) cursor_.emplace(*sampler.rule());
    }
    // The reply is over. Rows behind that have no distribution.
    bool done() const { return done_; }
    SampleDist distribution(std::span<const float> logits) {
        return cursor_ ? cursor_->distribution(sampler_, logits, window_) : sampler_.distribution(logits, window_);
    }
    std::int32_t sample(std::span<const float> logits) {
        return cursor_ ? cursor_->sample(sampler_, logits, window_) : sampler_.sample(logits, window_);
    }
    void accept(std::int32_t id) {
        if (cursor_) {
            const bool end = cursor_->end(id);
            cursor_->advance(id);
            done_ = end || cursor_->state.sealed();
        }
        window_.push_back(id);
    }
private:
    Sampler& sampler_;
    std::vector<std::int32_t>& window_;
    std::optional<ConstrainedDecode> cursor_;
    bool done_ = false;
};

template <class RowFn>
    requires std::is_invocable_r_v<std::span<const float>, RowFn&, unsigned>
SpeculativeBlock verify_constrained(Sampler& sampler, std::vector<std::int32_t>& window,
                                    std::span<const std::int32_t> draft, RowFn&& row,
                                    const SampleDist* draft_dists, ConstrainedDecode cursor);

// Runs rejection sampling over the target rows of [pending token, draft...] and returns the accepted prefix
// length; next is the replacement or bonus token. window is the penalty history up to the pending token and
// gains the accepted tokens. draft_dists has one entry per draft, or is null when the draft was not sampled.
// row(i) returns target row i. It is called once per row, in order, and never past the first rejected draft, so a
// backend can fetch rows from the device on demand and reuse one row of storage.
template <class RowFn>
    requires std::is_invocable_r_v<std::span<const float>, RowFn&, unsigned>
unsigned accept_sampled(Sampler& sampler, std::vector<std::int32_t>& window, std::span<const std::int32_t> draft,
                        RowFn&& row, const SampleDist* draft_dists, std::int32_t& next) {
    if (sampler.rule()) {
        const auto block = verify_constrained(sampler, window, draft, row, draft_dists, *sampler.rule());
        next = block.tokens[block.produced - 1];
        return block.produced - 1;
    }
    for (unsigned i = 0;; ++i) {
        // Unlike sample(), this does not rank the vocabulary when no filter is active.
        const auto target = sampler.distribution(row(i), window);
        if (i == draft.size()) {
            next = sampler.sample_from(target);
            return i;
        }
        if (!sampler.accept_or_resample(target, draft[i], draft_dists ? draft_dists + i : nullptr, next)) return i;
        window.push_back(draft[i]);
    }
}

// The same over contiguous rows.
inline unsigned accept_sampled(Sampler& sampler, std::vector<std::int32_t>& window,
                               std::span<const std::int32_t> draft, std::span<const float> rows, std::size_t vocab,
                               const SampleDist* draft_dists, std::int32_t& next) {
    return accept_sampled(sampler, window, draft, [&](unsigned i) { return rows.subspan(i * vocab, vocab); },
                          draft_dists, next);
}

// The proposal law is the law actually sampled, even when it assigns mass to illegal IDs.
// The last prediction (including an accepted terminal draft) is never committed as input.
template <class RowFn>
    requires std::is_invocable_r_v<std::span<const float>, RowFn&, unsigned>
SpeculativeBlock verify_constrained(Sampler& sampler, std::vector<std::int32_t>& window,
                                    std::span<const std::int32_t> draft, RowFn&& row,
                                    const SampleDist* draft_dists, ConstrainedDecode cursor) {
    if (draft.size() >= SpeculativeBlock{}.tokens.size()) throw std::invalid_argument("too many draft tokens");
    for (unsigned i = 0;; ++i) {
        const auto logits = row(i);
        std::int32_t next;
        if (sampler.config().temperature <= 0) {
            next = cursor.sample(sampler, logits, window);
            if (i == draft.size() || next != draft[i]) return sampled_block(draft, i, next);
        } else {
            const auto target = cursor.distribution(sampler, logits, window);
            if (i == draft.size()) return sampled_block(draft, i, sampler.sample_from(target));
            if (!sampler.accept_or_resample(target, draft[i], draft_dists ? draft_dists + i : nullptr, next))
                return sampled_block(draft, i, next);
        }
        const bool end = cursor.end(next);
        cursor.advance(next);
        if (end || cursor.state.sealed()) return sampled_block(draft, i, next);
        window.push_back(next);
    }
}
}
} // namespace rdna4
