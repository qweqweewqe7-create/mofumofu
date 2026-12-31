#include <rdna4/speculative.hpp>
#include <rdna4/prefix_cache.hpp>
#include <rdna4/runtime/image_batch.hpp>

#include "backend_common.hpp"
#include "../backends/gemma4/gemma4_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace rdna4 {
namespace {
using Id = std::int32_t;
using Engine = std::shared_ptr<g4_engine_t>;

void check(int status, const char* op) {
    if (status) throw std::runtime_error(std::string("Gemma ") + op + " failed (" + std::to_string(status) + ")");
}

class GemmaSequence final : public SpeculativeSession {
public:
    GemmaSequence(Engine engine, const GemmaPlan& p, unsigned context)
        : engine_(std::move(engine)), context_(context), vocab_(g4_vocab_size(engine_.get())),
          draft_topk_(p.draft_path.empty() ? 0 : p.draft_topk), positions_(p.max_batch),
          verification_(draft_topk_ ? 3 * vocab_ : 0) { reset(); }

    void reset() override {
        ledger_.begin_reset();
        check(g4_kv_rm(engine_.get(), 0, 0, -1), "KV reset");
        g4_draft_set_h_row(engine_.get(), -1);
        position_ = 0;
        draft_seed_valid_ = false;
        draft_ms_ = verify_ms_ = 0;
        images_.clear();
        ledger_.finish_reset();
    }
    bool accepts_images() const override { return true; }
    std::span<const ImageInput> images() const override { return images_; }
    void set_images(std::span<const ImageInput> images) override {
        runtime::check_images(images, context_, positions_.size());
        images_.assign(images.begin(), images.end());
    }

    std::span<const Id> committed_tokens() const override { return ledger_.committed(); }
    std::size_t rewind_prefix(std::size_t max_keep) override {
        const auto swa_win = static_cast<std::size_t>(std::max(0, g4_swa_window(engine_.get())));
        const auto swa_cap = static_cast<std::size_t>(std::max(0, g4_swa_kv_capacity(engine_.get())));
        if (!ledger_.can_rewind(max_keep, swa_win, swa_cap) || max_keep > position_) return 0;
        ledger_.mark_poisoned();
        if (g4_kv_rm(engine_.get(), 0, static_cast<int32_t>(max_keep), -1) != 0) return 0;
        g4_draft_set_h_row(engine_.get(), -1);
        position_ = static_cast<unsigned>(max_keep);
        draft_seed_valid_ = false;
        draft_ms_ = verify_ms_ = 0;
        ledger_.truncate(max_keep);
        return max_keep;
    }

    void prefill(std::span<const Id> ids, std::span<float> logits) override {
        validate(ids);
        if (logits.size() != vocab_) throw std::invalid_argument("wrong Gemma logits size");
        const auto full = ids;
        ledger_.begin_write(full.size());
        while (!ids.empty()) {
            const auto n = runtime::image_batch(images_, position_, ids.size(), positions_.size());
            const bool last = n == ids.size();
            std::iota(positions_.begin(), positions_.begin() + n, Id(position_));
            std::vector<g4_image_rows_t> rows;
            runtime::for_images(images_, position_, n, [&](const ImageInput& image, std::size_t row) {
                rows.push_back({static_cast<int32_t>(row), static_cast<int32_t>(image.tokens()), image.rows});
            });
            check(g4_forward_images(engine_.get(), 0, ids.data(), positions_.data(), static_cast<int>(n), last ? 1 : 0,
                                    last ? logits.data() : nullptr, rows.data(), static_cast<int>(rows.size())), "forward");
            position_ += static_cast<unsigned>(n);
            ids = ids.subspan(n);
        }
        draft_seed_valid_ = true;
        ledger_.commit(full);
    }

    void decode(Id token, std::span<float> logits) override { prefill({&token, 1}, logits); }
    unsigned batch_verify_width() const override { return std::min<unsigned>(3, static_cast<unsigned>(positions_.size())); }
    unsigned verify_greedy(Id token, std::span<const Id> draft, Id& next) override {
        if (draft.size() >= batch_verify_width()) throw std::invalid_argument("Gemma verify width exceeded");
        std::array<Id, 3> tokens{token};
        std::copy(draft.begin(), draft.end(), tokens.begin() + 1);
        const auto ids = std::span(tokens).first(draft.size() + 1);
        validate(ids);
        const auto block = verify(ids);
        next = argmax(block.logits.last(vocab_));
        return block.produced - 1;
    }
    bool supports_sampled_verify() const override { return true; }
    unsigned verify_sampled(Id token, std::span<const Id> draft, Sampler& sampler, std::span<const Id> history,
                            Id& next) override {
        if (draft.size() >= batch_verify_width()) throw std::invalid_argument("Gemma verify width exceeded");
        std::array<Id, 3> tokens{token};
        std::copy(draft.begin(), draft.end(), tokens.begin() + 1);
        const auto ids = std::span(tokens).first(draft.size() + 1);
        validate(ids);
        const auto block = verify_sampled(ids, sampler, history);
        next = block.tokens[block.produced - 1];
        return block.produced - 1;
    }
    double last_draft_ms() const override { return draft_ms_; }
    double last_verify_ms() const override { return verify_ms_; }

    SpeculativeBlock decode_greedy(Id token, unsigned max_predictions) override {
        std::array<Id, 3> tokens;
        return verify(draft(token, max_predictions, tokens));
    }
    bool supports_sampled_decode() const override { return draft_topk_ != 0; }
    SpeculativeBlock decode_sampled(Id token, unsigned max_predictions, Sampler& sampler,
                                    std::span<const Id> history) override {
        std::array<Id, 3> tokens;
        return verify_sampled(draft(token, max_predictions, tokens), sampler, history);
    }

private:
    using Clock = std::chrono::steady_clock;
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    // Fills tokens with the pending token and the drafter's top choices.
    std::span<const Id> draft(Id token, unsigned max_predictions, std::array<Id, 3>& tokens) {
        validate({&token, 1});
        if (!draft_topk_ || !max_predictions || !position_)
            throw std::logic_error("Gemma MTP requires a draft model and an active prompt");
        const unsigned rows = std::min({max_predictions, context_ - position_, 3u});
        const unsigned drafted = draft_seed_valid_ ? rows - 1 : 0;
        tokens[0] = token;
        std::array<Id, 3> positions;
        std::iota(positions.begin(), positions.end(), Id(position_));
        std::array<Id, 64> ids;
        std::array<float, 64> scores;
        ledger_.mark_poisoned();
        const auto start = Clock::now();
        for (unsigned i = 0; i < drafted; ++i) {
            check(g4_draft_forward_topk(engine_.get(), 0, &tokens[i], &positions[i], 1, i,
                                        draft_topk_, ids.data(), scores.data()), "MTP draft");
            if (ids[0] < 0 || std::size_t(ids[0]) >= vocab_ || !std::isfinite(scores[0]))
                throw std::runtime_error("invalid Gemma draft prediction");
            tokens[i + 1] = ids[0];
        }
        draft_ms_ = drafted ? elapsed(start) : 0;
        return std::span(tokens).first(drafted + 1);
    }
    static Id argmax(std::span<const float> logits) {
        if (!std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("nonfinite Gemma verification logits");
        return static_cast<Id>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    // Target logits for every row, in verification_. commit_rows() must follow.
    void verify_rows(std::span<const Id> tokens) {
        ledger_.begin_write(tokens.size());
        std::array<Id, 3> positions;
        std::iota(positions.begin(), positions.end(), Id(position_));
        const auto values = tokens.size() * vocab_;
        if (verification_.size() < values) verification_.resize(values);
        check(g4_verify(engine_.get(), 0, tokens.data(), positions.data(), static_cast<int>(tokens.size()),
                        verification_.data()), "verify");
    }
    void commit_rows(std::span<const Id> tokens, unsigned accepted) {
        const auto produced = accepted + 1;
        check(g4_kv_rm(engine_.get(), 0, position_ + produced, -1), "verify rollback");
        g4_draft_set_h_row(engine_.get(), accepted);
        position_ += produced;
        draft_seed_valid_ = true;
        ledger_.commit(tokens.first(produced));
    }
    SpeculativeBlock verify_sampled(std::span<const Id> tokens, Sampler& sampler, std::span<const Id> history) {
        const auto start = Clock::now();
        verify_rows(tokens);
        const auto recent = sampler.recent(history);
        window_.assign(recent.begin(), recent.end());
        Id next = -1;
        const auto drafted = tokens.subspan(1);
        const auto accepted = detail::accept_sampled(sampler, window_, drafted, verification_, vocab_, nullptr, next);
        commit_rows(tokens, accepted);
        verify_ms_ = elapsed(start);
        return detail::sampled_block(drafted, accepted, next);
    }
    SpeculativeBlock verify(std::span<const Id> tokens) {
        const auto start = Clock::now();
        const auto drafted = static_cast<unsigned>(tokens.size() - 1);
        verify_rows(tokens);
        unsigned accepted = 0;
        while (accepted < drafted &&
               argmax(std::span(verification_).subspan(accepted * vocab_, vocab_)) == tokens[accepted + 1])
            ++accepted;
        const auto produced = accepted + 1;
        commit_rows(tokens, accepted);
        verify_ms_ = elapsed(start);
        return {{verification_.data(), produced * vocab_}, produced, drafted};
    }

    void validate(std::span<const Id> ids) const {
        if (ledger_.poisoned()) throw std::runtime_error("reset required after failed Gemma step");
        if (ids.empty() || ids.size() > context_ - position_)
            throw std::invalid_argument("Gemma token count exceeds context");
        for (const auto id : ids)
            if (id < 0 || std::size_t(id) >= vocab_) throw std::invalid_argument("Gemma token out of range");
    }

    Engine engine_;
    unsigned context_, position_{};
    std::size_t vocab_;
    int draft_topk_;
    std::vector<Id> positions_;
    std::vector<float> verification_;
    std::vector<Id> window_; // repeat-penalty history of the current round
    PrefixLedger ledger_;
    std::vector<ImageInput> images_; // of the whole sequence
    bool draft_seed_valid_{};
    double draft_ms_{}, verify_ms_{};
};

class GemmaBackend final : public ModelBackend {
public:
    GemmaBackend(GemmaPlan p, std::shared_ptr<const AutotuneConfig> autotune) : plan_(std::move(p)), autotune_(std::move(autotune)) {}
    std::size_t vocab() const override { return g4_vocab_size(engine_.get()); }
    void describe_split(PlacementPlan& out) const override {
        out.backend = backend::describe_gemma_split(model_path_, plan_);
    }

    void load(const WeightIndex& w, const ExecutionPlan& placement) override {
        if (engine_) throw std::logic_error("Gemma backend is already loaded");
        if (w.files.size() != 1 || identify(w.model) != "gemma4-31b" || placement.family != "gemma4-31b")
            throw std::invalid_argument("Gemma backend requires a single Gemma 31B GGUF");
        if (!plan_.max_ctx || !plan_.max_batch ||
            (!plan_.draft_path.empty() && (plan_.max_batch < 3 || plan_.draft_topk < 1 || plan_.draft_topk > 64)))
            throw std::invalid_argument("invalid Gemma context, prefill batch or draft top-k");
        model_path_ = w.files.front().string();
        draft_path_ = plan_.draft_path.string();
        auto p = g4_default_params();
        p.model_path = model_path_.c_str();
        p.draft_path = draft_path_.empty() ? nullptr : draft_path_.c_str();
        p.parallel_mode = plan_.mode == GemmaPlan::Tp2 ? G4_PARALLEL_TP2 : G4_PARALLEL_SINGLE;
        p.dev_small = plan_.dev_small;
        p.dev_large = plan_.dev_large;
        p.max_ctx = plan_.max_ctx;
        p.max_batch = plan_.max_batch;
        p.fast_kernels = 7;
        auto t = g4_default_tune_params();
        t.ff0_blocks = plan_.ff0_blocks;
        t.vocab0 = plan_.vocab0;
        t.swa_kv0 = plan_.swa_kv0;
        t.glb_kv0 = plan_.glb_kv0;
        t.pp_overlap = plan_.pp_overlap;
        t.pp_chunks = plan_.pp_chunks;
        t.fp8x = plan_.fp8x;
        t.autotune = autotune_.get();
        char error[2048]{};
        auto* engine = g4_load_ex(&p, &t, error, sizeof(error));
        if (!engine) throw std::runtime_error(error);
        engine_ = Engine(engine, g4_free);
    }

    std::unique_ptr<Session> create_session(std::uint32_t context) override {
        if (!engine_ || engine_.use_count() != 1 || !context || context > plan_.max_ctx)
            throw std::logic_error("one Gemma session within the loaded context is required");
        return std::make_unique<GemmaSequence>(engine_, plan_, context);
    }

private:
    GemmaPlan plan_;
    std::shared_ptr<const AutotuneConfig> autotune_;
    std::string model_path_, draft_path_;
    Engine engine_;
};
}

std::unique_ptr<ModelBackend> gemma_planned_backend(GemmaPlan p, std::shared_ptr<const AutotuneConfig> autotune) {
    return std::make_unique<GemmaBackend>(std::move(p), std::move(autotune));
}
} // namespace rdna4
