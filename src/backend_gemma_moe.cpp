// Gemma 4 26B A4B MoE adapter: maps the generic session API onto backends/gemma4moe.
//
// Single GPU only. With a planner result (--auto-plan, the default) the engine receives the planned device budget
// and resident expert count; with --no-plan it sizes itself from HIP free VRAM (MOFU_G4MOE_VRAM_MIB caps it).
// Decode without a logits buffer (--steps greedy path) returns the device argmax and skips the 1 MiB D2H copy.
#include "backend_common.hpp"
#include <rdna4/prefix_cache.hpp>
#include <rdna4/runtime/image_batch.hpp>
#include <rdna4/speculative.hpp>
#include "../backends/gemma4moe/backend.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace rdna4 {
namespace {
using Id = std::int32_t;
using Engine = std::shared_ptr<g4moe::Engine>;

std::optional<unsigned> env_mib(const char* key) {
    const char* v = std::getenv(key);
    if (!v || !*v) return std::nullopt;
    unsigned n = 0;
    auto [p, e] = std::from_chars(v, v + std::strlen(v), n);
    if (e != std::errc{} || *p || !n) throw std::invalid_argument(std::string(key) + " expects a positive MiB count");
    return n;
}

unsigned env_draft_k() {
    const char* v = std::getenv("MOFU_G4MOE_DRAFT_K");
    if (!v || !*v) return 3;
    unsigned n = 0;
    auto [p, e] = std::from_chars(v, v + std::strlen(v), n);
    if (e != std::errc{} || *p || n < 1 || n >= unsigned(g4moe::kMaxDecodeRows))
        throw std::invalid_argument("MOFU_G4MOE_DRAFT_K expects an integer in 1..3");
    return n;
}

class MoeSession final : public SpeculativeSession {
public:
    MoeSession(Engine e, unsigned context)
        : engine_(std::move(e)), context_(context), draft_k_(env_draft_k()) { reset(); }
    void reset() override {
        ledger_.begin_reset();
        engine_->reset();
        pos_ = 0;
        draft_seed_valid_ = false;
        draft_ms_ = verify_ms_ = 0.0;
        images_.clear();
        ledger_.finish_reset();
    }
    bool accepts_images() const override { return true; }
    std::span<const ImageInput> images() const override { return images_; }
    ExpertCacheStats expert_cache_stats() const override { return engine_->expert_cache_stats(); }
    void set_images(std::span<const ImageInput> images) override {
        runtime::check_images(images, context_, engine_->batch());
        images_.assign(images.begin(), images.end());
    }
    std::span<const Id> committed_tokens() const override { return ledger_.committed(); }
    std::size_t rewind_prefix(std::size_t max_keep) override {
        if (!engine_->can_rewind_draft() || max_keep > pos_ ||
            !ledger_.can_rewind(max_keep, engine_->swa_window(), engine_->swa_ring_cap())) return 0;
        ledger_.mark_poisoned();
        engine_->rewind(int(max_keep));
        pos_ = unsigned(max_keep);
        draft_seed_valid_ = false;
        draft_ms_ = verify_ms_ = 0.0;
        ledger_.truncate(max_keep);
        return max_keep;
    }
    void prefill(std::span<const Id> ids, std::span<float> logits) override {
        check(ids);
        if (logits.size() != std::size_t(engine_->vocab())) throw std::invalid_argument("wrong Gemma logits size");
        run(ids, logits.data(), nullptr);
    }
    void decode(Id token, std::span<float> logits) override { prefill({&token, 1}, logits); }
    bool has_greedy_decode() const override { return true; }
    Id decode_greedy(Id token) override {
        check({&token, 1});
        Id out = -1;
        run({&token, 1}, nullptr, &out);
        return out;
    }
    bool has_compact_decode() const override { return engine_->has_compact_decode(); }
    bool decode_compact(Id token, const SamplerConfig& config, CompactLogits& logits) override {
        const std::span<const Id> ids(&token, 1);
        check(ids);
        ledger_.begin_write(ids.size());
        const bool available = engine_->forward_compact(token, int(pos_), config, logits);
        commit(ids);
        return available;
    }
    void read_decode_logits(std::span<float> logits) override {
        if (logits.size() != std::size_t(engine_->vocab())) throw std::invalid_argument("wrong Gemma logits size");
        engine_->read_logits(logits.data());
    }
    unsigned batch_verify_width() const override { return unsigned(g4moe::kMaxDecodeRows); }
    unsigned verify_greedy(Id token, std::span<const Id> draft, Id& next) override {
        if (draft.size() >= unsigned(g4moe::kMaxDecodeRows))
            throw std::invalid_argument("Gemma 26B A4B verify width exceeded");
        std::array<Id, g4moe::kMaxDecodeRows> tokens{token};
        std::copy(draft.begin(), draft.end(), tokens.begin() + 1);
        const auto ids = std::span(tokens).first(draft.size() + 1);
        check(ids);
        const auto block = verify_block(ids, false);
        next = block.tokens[block.produced - 1];
        return block.produced - 1;
    }
    bool supports_sampled_verify() const override { return true; }
    unsigned verify_sampled(Id token, std::span<const Id> draft, Sampler& sampler, std::span<const Id> history,
                            Id& next) override {
        if (draft.size() >= unsigned(g4moe::kMaxDecodeRows))
            throw std::invalid_argument("Gemma 26B A4B verify width exceeded");
        std::array<Id, g4moe::kMaxDecodeRows> tokens{token};
        std::copy(draft.begin(), draft.end(), tokens.begin() + 1);
        const auto ids = std::span(tokens).first(draft.size() + 1);
        check(ids);
        const auto block = verify_sampled_block(ids, sampler, history, nullptr);
        next = block.tokens[block.produced - 1];
        return block.produced - 1;
    }
    SpeculativeBlock decode_greedy(Id token, unsigned max_predictions) override {
        return run_speculative(token, max_predictions, true);
    }
    SpeculativeBlock decode_greedy_fast(Id token, unsigned max_predictions) override {
        return run_speculative(token, max_predictions, false);
    }
    bool supports_sampled_decode() const override { return engine_->has_draft(); }
    SpeculativeBlock decode_sampled(Id token, unsigned max_predictions, Sampler& sampler,
                                    std::span<const Id> history) override {
        const unsigned drafted = plan_draft(token, max_predictions);
        std::array<Id, g4moe::kMaxDecodeRows> tokens{token};
        std::array<SampleDist, g4moe::kMaxDecodeRows> dists;
        ledger_.mark_poisoned();
        const auto t_d0 = Clock::now();
        const auto recent = sampler.recent(history);
        window_.assign(recent.begin(), recent.end());
        const bool greedy = sampler.config().temperature <= 0;
        for (unsigned i = 0; i < drafted; ++i) {
            if (greedy) {
                tokens[i + 1] = engine_->draft_step(tokens[i], int(pos_ + i), int(i));
                if (tokens[i + 1] < 0 || tokens[i + 1] >= engine_->vocab())
                    throw std::runtime_error("Gemma 26B A4B MTP returned out-of-range token");
                continue;
            }
            // Sampling the draft from its own filtered distribution maximizes the overlap with the target's.
            std::span<const float> logits;
            engine_->draft_step(tokens[i], int(pos_ + i), int(i), &logits);
            dists[i] = sampler.distribution(logits, window_);
            tokens[i + 1] = sampler.sample_from(dists[i]);
            window_.push_back(tokens[i + 1]);
        }
        draft_ms_ = drafted ? ms_since(t_d0) : 0.0;
        return verify_sampled_block(std::span(tokens).first(drafted + 1), sampler, history, greedy ? nullptr : dists.data());
    }
    double last_draft_ms() const override { return draft_ms_; }
    double last_verify_ms() const override { return verify_ms_; }
    Bytes extra_vram_bytes() const override { return engine_->draft_vram_bytes(); }

private:
    using Clock = std::chrono::steady_clock;
    static double ms_since(Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    unsigned plan_draft(Id token, unsigned max_predictions) const {
        check({&token, 1});
        if (!engine_->has_draft() || !max_predictions || !pos_)
            throw std::logic_error("Gemma 26B A4B MTP requires --draft and an active prompt");
        const unsigned rows = std::min({max_predictions, context_ - pos_, draft_k_ + 1u, unsigned(g4moe::kMaxDecodeRows)});
        // A forward or verify step refreshes the target hidden row after a rewind.
        return draft_seed_valid_ ? rows - 1 : 0;
    }
    SpeculativeBlock run_speculative(Id token, unsigned max_predictions, bool want_logits) {
        const unsigned drafted = plan_draft(token, max_predictions);
        std::array<Id, g4moe::kMaxDecodeRows> tokens{token};
        ledger_.mark_poisoned();
        const auto t_d0 = Clock::now();
        for (unsigned i = 0; i < drafted; ++i) {
            const Id pred = engine_->draft_step(tokens[i], int(pos_ + i), int(i));
            if (pred < 0 || pred >= engine_->vocab())
                throw std::runtime_error("Gemma 26B A4B MTP returned out-of-range token");
            tokens[i + 1] = pred;
        }
        draft_ms_ = drafted ? ms_since(t_d0) : 0.0;
        return verify_block(std::span(tokens).first(drafted + 1), want_logits);
    }
    SpeculativeBlock verify_block(std::span<const Id> tokens, bool want_logits) {
        ledger_.begin_write(tokens.size());
        const auto t_v0 = Clock::now();
        const unsigned rows = unsigned(tokens.size());
        const unsigned drafted = rows - 1;
        const std::size_t vocab = std::size_t(engine_->vocab());
        if (want_logits && verify_logits_.size() < rows * vocab) verify_logits_.resize(rows * vocab);
        std::array<Id, g4moe::kMaxDecodeRows> preds{};
        engine_->verify_batch(tokens.data(), int(rows), int(pos_), want_logits ? verify_logits_.data() : nullptr, preds.data());
        unsigned accepted = 0;
        while (accepted < drafted && preds[accepted] == tokens[accepted + 1]) ++accepted;
        const unsigned produced = accepted + 1;
        engine_->commit_verify(int(pos_ + produced - 1), int(accepted));
        // KV holds the pending input and accepted drafts. The last prediction is still pending.
        commit(tokens.first(produced));
        verify_ms_ = ms_since(t_v0);
        SpeculativeBlock out;
        out.produced = produced;
        out.drafted = drafted;
        if (want_logits) {
            out.logits = std::span<const float>(verify_logits_.data(), produced * vocab);
        } else {
            for (unsigned i = 0; i < produced; ++i) out.tokens[i] = preds[i];
        }
        return out;
    }
    SpeculativeBlock verify_sampled_block(std::span<const Id> tokens, Sampler& sampler, std::span<const Id> history,
                                          const SampleDist* draft_dists) {
        ledger_.begin_write(tokens.size());
        const auto t_v0 = Clock::now();
        std::span<const float> rows;
        engine_->verify_batch(tokens.data(), int(tokens.size()), int(pos_), nullptr, nullptr, &rows);
        const auto recent = sampler.recent(history);
        window_.assign(recent.begin(), recent.end());
        Id next = -1;
        const auto draft = tokens.subspan(1);
        const unsigned accepted = detail::accept_sampled(sampler, window_, draft, rows, std::size_t(engine_->vocab()),
                                                         draft_dists, next);
        engine_->commit_verify(int(pos_ + accepted), int(accepted));
        commit(tokens.first(accepted + 1));
        verify_ms_ = ms_since(t_v0);
        return detail::sampled_block(draft, accepted, next);
    }
    void check(std::span<const Id> ids) const {
        if (ledger_.poisoned()) throw std::runtime_error("reset required after failed Gemma 26B A4B step");
        if (ids.empty() || ids.size() > context_ - pos_) throw std::invalid_argument("Gemma 26B A4B token count exceeds context");
        for (Id id : ids)
            if (id < 0 || id >= engine_->vocab()) throw std::invalid_argument("Gemma 26B A4B token out of range");
    }
    void run(std::span<const Id> ids, float* logits, Id* argmax) {
        ledger_.begin_write(ids.size());
        engine_->forward(ids.data(), int(ids.size()), int(pos_), logits, argmax, images_);
        commit(ids);
    }
    void commit(std::span<const Id> ids) {
        pos_ += unsigned(ids.size());
        draft_seed_valid_ = true;
        ledger_.commit(ids);
    }
    Engine engine_;
    unsigned context_, pos_ = 0, draft_k_ = 2;
    PrefixLedger ledger_;
    std::vector<ImageInput> images_; // of the whole sequence
    bool draft_seed_valid_ = false;
    double draft_ms_ = 0.0, verify_ms_ = 0.0;
    std::vector<float> verify_logits_;
    std::vector<Id> window_; // repeat-penalty history of the current round
};

class MoeBackend final : public ModelBackend {
public:
    MoeBackend(InferenceOptions o, const GemmaMoePlan* plan) : opt_(o) {
        if (plan) plan_ = *plan;
    }
    std::size_t vocab() const override { return engine_ ? std::size_t(engine_->vocab()) : 0; }
    void describe_split(PlacementPlan& out) const override {
        auto split = plan_.value_or(GemmaMoePlan{});
        const auto& report = engine_->report();
        split.resident_experts = report.resident;
        split.total_experts = report.total;
        split.hybrid = report.resident < report.total;
        out.backend = split;
    }
    void load(const WeightIndex& w, const ExecutionPlan& placement) override {
        if (engine_) throw std::logic_error("Gemma 26B A4B backend is already loaded");
        if (w.files.size() != 1 || identify(w.model) != "gemma4-26b-a4b" || placement.family != "gemma4-26b-a4b")
            throw std::invalid_argument("Gemma 26B A4B backend requires a single gemma-4-26B-A4B GGUF");
        if (opt_.secondary >= 0) throw std::invalid_argument("Gemma 26B A4B runs on one GPU; use --secondary -1");
        if (opt_.placement != Placement::Frozen) throw std::invalid_argument("--placement applies to DeepSeek and QFN");
        g4moe::Options o;
        o.model_path = w.files.front().string();
        o.device = plan_ ? plan_->gpu : opt_.primary;
        o.context = opt_.context;
        o.batch = plan_ ? plan_->max_batch : opt_.batch;
        o.threads = opt_.threads;
        o.autotune = opt_.autotune;
        if (plan_) {
            o.vram_budget = plan_->vram_budget;
            o.max_resident = plan_->resident_experts;
            o.expert_cache = plan_->cache || !plan_->hybrid;
            if (plan_->cache) o.host_records = std::size_t(plan_->expert_host_bytes / plan_->record_bytes);
        }
        if (o.draft_path.empty()) {
            if (const char* d = std::getenv("MOFU_G4MOE_DRAFT"); d && *d) o.draft_path = d;
        }
        if (const auto cap = env_mib("MOFU_G4MOE_VRAM_MIB")) {
            const auto draft_vram = plan_ ? plan_->draft_vram_bytes : 0;
            const auto limit = g4moe::Bytes(*cap) * g4moe::kMiB;
            if (limit <= draft_vram) throw std::invalid_argument("Gemma 26B A4B draft exhausts MOFU_G4MOE_VRAM_MIB");
            const auto bytes = limit - draft_vram;
            o.vram_budget = o.vram_budget ? std::min(o.vram_budget, bytes) : bytes;
            o.max_resident = SIZE_MAX; // re-derive from the capped budget
        }
        if (const char* r = std::getenv("MOFU_G4MOE_RANKING"); r && *r) o.expert_ranking = r;
        if (const char* g = std::getenv("MOFU_G4MOE_GRAPH"); g && *g == '0') o.graph = false;
        if (const char* e = std::getenv("MOFU_G4MOE_CACHE"); e && *e) o.expert_cache = std::string_view(e) != "0";
        if (const char* e = std::getenv("MOFU_G4MOE_ELASTIC_KV"); e && *e) o.elastic_kv = std::string_view(e) != "0";
        if (const char* compact = std::getenv("MOFU_G4MOE_COMPACT_LOGITS"))
            o.compact_logits = std::string_view(compact) == "1";
        engine_ = g4moe::Engine::create(o);
        const auto& r = engine_->report();
        std::fprintf(stderr,
                     "[mofu] gemma4-26b-a4b: %s, ctx=%u, ubatch=%u, experts %zu/%zu in VRAM (%.2f GiB dense + %.2f GiB "
                     "experts + %.2f GiB KV + %.2f GiB scratch), host experts %.2f GiB (cpu %s), load %.1f s\n",
                     r.device_name.c_str(), o.context, std::min(o.batch, o.context), r.resident, r.total,
                     double(r.memory.dense) / double(g4moe::kGiB), double(r.memory.experts_vram) / double(g4moe::kGiB),
                     double(r.memory.kv) / double(g4moe::kGiB), double(r.memory.scratch) / double(g4moe::kGiB),
                     double(r.host_expert_bytes) / double(g4moe::kGiB), r.cpu_isa.c_str(), r.seconds);
    }
    std::unique_ptr<Session> create_session(std::uint32_t context) override {
        if (!engine_ || engine_.use_count() != 1 || !context || context > engine_->context())
            throw std::logic_error("one Gemma 26B A4B session within the loaded context is required");
        return std::make_unique<MoeSession>(engine_, context);
    }

private:
    InferenceOptions opt_;
    std::optional<GemmaMoePlan> plan_;
    Engine engine_;
};
} // namespace

std::unique_ptr<ModelBackend> gemma_moe_backend(const InferenceOptions& o, const GemmaMoePlan* plan) {
    return std::make_unique<MoeBackend>(o, plan);
}
} // namespace rdna4
