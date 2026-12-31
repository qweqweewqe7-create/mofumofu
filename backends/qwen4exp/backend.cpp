#include "backend.hpp"

#include "draft_depth.hpp"
#include "engine.hpp"
#include "kernels.hpp"

#include <rdna4/runtime/image_batch.hpp>
#include <rdna4/prefix_cache.hpp>
#include <rdna4/speculative.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

namespace qx {
namespace {
using Id = std::int32_t;
using Clock = std::chrono::steady_clock;
bool enabled(const char* name) {
    const auto* value = std::getenv(name);
    return value && std::string_view(value) == "1";
}
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Sums of stage times. Prints and starts again after 16 batches of a prompt or 256 steps, and at the change between them.
class Stages {
public:
    ~Stages() { print(); }
    void add(const char* stage, double ms) {
        const std::string_view name = stage;
        const bool batch = name.starts_with("batch");
        if (name == "batch embed" || name == "embed") {
            if (batch != batch_ || rounds_ == (batch ? 16 : 256)) print();
            batch_ = batch;
            ++rounds_;
        }
        sums_[std::string(name)] += ms;
    }

private:
    void print() {
        if (!rounds_) return;
        std::vector<std::pair<double, std::string>> order;
        double total = 0;
        for (const auto& [name, ms] : sums_) order.emplace_back(ms, name), total += ms;
        std::ranges::sort(order, std::greater{});
        std::fprintf(stderr, "[mofu] qwen4exp profile: %d %s, %.3f ms each:", rounds_, batch_ ? "batches" : "steps", total / rounds_);
        for (const auto& [ms, name] : order) std::fprintf(stderr, " | %s %.3f", name.c_str(), ms / rounds_);
        std::fputc('\n', stderr);
        sums_.clear();
        rounds_ = 0;
    }
    std::map<std::string, double> sums_;
    int rounds_ = 0;
    bool batch_ = false;
};

// The engine holds one sequence, so there is one session at a time.
struct Shared {
    std::unique_ptr<Engine> engine;
    std::mutex mutex;
    bool in_use = false;
    std::size_t vocab = 0;
    bool blocks = false; // Drafts come from a block drafter.
};

class SessionImpl final : public rdna4::SpeculativeSession {
public:
    SessionImpl(std::shared_ptr<Shared> shared, std::uint32_t context, bool images)
        : shared_(std::move(shared)), engine_(*shared_->engine), context_(context), images_on_(images),
          checkpoints_(rdna4::kv_prefix_max_checkpoints()) {
        engine_.reset();
        ledger_.finish_reset();
        before_ = engine_.stats();
    }
    ~SessionImpl() override {
        const auto s = engine_.stats();
        if (const auto routes = s.routes - before_.routes)
            std::fprintf(stderr, "[mofu] qwen4exp: %.1f%% of the experts were in VRAM, %.1f%% on the second GPU, %llu moved in\n",
                         100.0 * double(s.hits - before_.hits) / double(routes), 100.0 * double(s.away - before_.away) / double(routes),
                         static_cast<unsigned long long>(s.promoted - before_.promoted));
        if (const auto fetched = s.fetches - before_.fetches)
            std::fprintf(stderr, "[mofu] qwen4exp: %llu expert fetches outside pinned RAM, %llu from file, %.1f ms fetching\n",
                         static_cast<unsigned long long>(fetched), static_cast<unsigned long long>(s.file_reads - before_.file_reads),
                         s.fetch_ms - before_.fetch_ms);
        const std::lock_guard lock(shared_->mutex);
        shared_->in_use = false;
    }

    void reset() override {
        ledger_.begin_reset();
        engine_.reset();
        checkpoints_.clear();
        depth_.reset();
        ramp_ = {};
        images_.clear();
        ledger_.finish_reset();
    }
    std::span<const Id> committed_tokens() const override { return ledger_.committed(); }
    bool needs_prefix_checkpoints() const override { return true; }
    void save_prefix_checkpoint() override {
        if (ledger_.poisoned() || !ledger_.size() || !checkpoints_.max_slots()) return;
        auto blob = checkpoints_.buffer(blob_bytes_);
        engine_.save(blob);
        blob_bytes_ = blob.size();
        checkpoints_.save(ledger_.size(), std::move(blob));
    }
    std::size_t rewind_prefix(std::size_t keep) override {
        if (ledger_.poisoned() || !keep || keep > ledger_.size()) return 0;
        if (keep == ledger_.size()) return keep;
        const auto* saved = checkpoints_.find_best(keep);
        if (!saved) return 0;
        ledger_.mark_poisoned();
        engine_.load(saved->blob);
        const auto kept = saved->pos;
        checkpoints_.prune_after(kept);
        ledger_.truncate(kept);
        depth_.rewind();
        ramp_ = {};
        std::erase_if(images_, [&](const auto& i) { return i.begin >= kept; });
        engine_.set_images(images_);
        return kept;
    }

    bool accepts_images() const override { return images_on_; }
    std::span<const rdna4::ImageInput> images() const override { return images_; }
    // Either GPU holds a hit. The GPU reads the others from RAM; none runs on the CPU.
    rdna4::ExpertCacheStats expert_cache_stats() const override {
        const auto s = engine_.stats();
        const auto hits = s.hits + s.away - before_.hits - before_.away;
        return {.hits = hits, .misses = s.routes - before_.routes - hits, .valid = true};
    }
    void set_images(std::span<const rdna4::ImageInput> images) override {
        if (!images_on_ && !images.empty()) throw std::invalid_argument("this session does not accept images");
        rdna4::runtime::check_images(images, context_);
        images_.assign(images.begin(), images.end());
        engine_.set_images(images_);
    }

    void prefill(std::span<const Id> ids, std::span<float> last) override {
        check(ids, last.size());
        rdna4::runtime::check_part(images_, ledger_.size(), ids.size());
        write(ids, [&] {
            if (ids.size() > 1) engine_.prefill(ids.first(ids.size() - 1));
            engine_.step(ids.last(1), true, {});
            std::ranges::copy(engine_.logits(0), last.begin());
        });
    }
    bool prefill_context(std::span<const Id> ids) override {
        if (ids.size() < 2) return true;
        ids = ids.first(ids.size() - 1);
        check(ids, shared_->vocab);
        write(ids, [&] { engine_.prefill(ids); });
        return true;
    }
    void decode(Id token, std::span<float> logits) override {
        check({&token, 1}, logits.size());
        write({&token, 1}, [&] {
            engine_.step({&token, 1}, true, {});
            std::ranges::copy(engine_.logits(0), logits.begin());
        });
    }
    bool has_greedy_decode() const override { return true; }
    Id decode_greedy(Id token) override {
        Id next = 0;
        check({&token, 1}, shared_->vocab);
        write({&token, 1}, [&] { engine_.step({&token, 1}, true, {&next, 1}); });
        return next;
    }
    bool has_compact_decode() const override { return true; }
    bool decode_compact(Id token, const rdna4::SamplerConfig& c, rdna4::CompactLogits& out) override {
        if (!c.can_sample_compact()) throw std::logic_error("these sampler settings need all logits");
        check({&token, 1}, shared_->vocab);
        bool listed = false;
        write({&token, 1}, [&] { listed = enough(engine_.step_candidates(token, gap(c), c.temperature, out), 0, c, out); });
        return listed;
    }
    void read_decode_logits(std::span<float> logits) override {
        if (ledger_.poisoned() || logits.size() != shared_->vocab) throw std::invalid_argument("invalid logits read");
        std::ranges::copy(engine_.logits(0), logits.begin());
    }

    rdna4::SpeculativeBlock decode_greedy(Id token, unsigned most) override {
        return round(token, most, [&](std::span<const Id> drafts, std::span<const Id> best, Id& next) {
            unsigned n = 0;
            while (n < drafts.size() && drafts[n] == best[n]) ++n;
            next = best[n];
            return n;
        });
    }
    bool supports_sampled_decode() const override { return true; }
    rdna4::SpeculativeBlock decode_sampled(Id token, unsigned most, rdna4::Sampler& sampler, std::span<const Id> history) override {
        const auto recent = sampler.recent(history);
        std::vector<Id> window(recent.begin(), recent.end());
        return round(token, most, [&](std::span<const Id> drafts, std::span<const Id>, Id& next) {
            if (sampler.rule())
                return rdna4::detail::accept_sampled(sampler, window, drafts, [&](unsigned i) { return engine_.logits(int(i)); }, nullptr, next);
            const auto& c = sampler.config();
            for (unsigned i = 0;; ++i) {
                std::optional<rdna4::SampleDist> target;
                rdna4::CompactLogits few;
                if (c.can_sample_compact() && enough(engine_.candidates(int(i), gap(c), c.temperature, few), int(i), c, few)) target = sampler.compact_distribution(few);
                if (!target) target = sampler.distribution(engine_.logits(int(i)), window);
                if (i == drafts.size()) {
                    next = sampler.sample_from(*target);
                    return i;
                }
                if (!sampler.accept_or_resample(*target, drafts[i], nullptr, next)) return i;
                window.push_back(drafts[i]);
            }
        });
    }
    double last_draft_ms() const override { return draft_ms_; }
    double last_verify_ms() const override { return verify_ms_; }

private:
    // How far below the best logit a token can still matter. min-p has a hard cut. Top-k needs k tokens; for top-p alone
    // the bounds on the tail do the rest.
    static float gap(const rdna4::SamplerConfig& c) {
        return float(double(c.temperature) * (c.min_p > 0 ? -std::log(double(c.min_p)) + 1e-3 : c.top_k ? 16.0 : 9.0));
    }
    // Text that could go on in many ways has thousands of tokens inside top-p. Then the list has to reach further down.
    bool enough(bool listed, int row, const rdna4::SamplerConfig& c, rdna4::CompactLogits& few) {
        if (!listed || c.min_p > 0 || c.top_k || c.top_p >= 1) return listed;
        float best = -INFINITY;
        for (const auto& x : few.candidates) best = std::max(best, x.logit);
        double mass = 0;
        for (const auto& x : few.candidates) mass += std::exp(double(x.logit - best) / c.temperature);
        if (mass >= c.top_p * (mass + few.tail_upper)) return true;
        return engine_.candidates(row, 13.0f * c.temperature, c.temperature, few);
    }
    void check(std::span<const Id> ids, std::size_t logits) const {
        if (ledger_.poisoned()) throw std::logic_error("reset the session after a failed step");
        if (ids.empty() || ids.size() > context_ - ledger_.size()) throw std::invalid_argument("the context is full");
        if (logits != shared_->vocab) throw std::invalid_argument("invalid logits size");
        for (const Id id : ids)
            if (id < 0 || std::size_t(id) >= shared_->vocab) throw std::invalid_argument("token out of range");
    }
    // The session cannot go on if run() throws.
    template <class F>
    void write(std::span<const Id> ids, F&& run) {
        ledger_.begin_write(ids.size());
        run();
        ledger_.commit(ids);
    }
    // Drafts, verifies and keeps what choose(drafts, best, next) accepts.
    template <class F>
    rdna4::SpeculativeBlock round(Id token, unsigned most, F&& choose) {
        check({&token, 1}, shared_->vocab);
        if (!most) throw std::invalid_argument("no predictions wanted");
        const auto room = std::min<std::size_t>({most, context_ - ledger_.size(), std::size_t(kMaxRows)});
        std::array<Id, kMaxRows> in{token}, best{};
        std::array<float, kMaxRows> probability{};
        ledger_.begin_write(room);
        auto start = Clock::now();
        // The engine drafts strictly inside the context.
        int proposed = engine_.can_draft() ? depth_.depth() : 0;
        if (ramp_on_) proposed = ramp_.adjust(proposed, DraftDepth::kMost);
        const auto depth = std::size_t(std::min(proposed, int(room) - 1));
        const std::span drafts(in.data() + 1, depth);
        if (depth) engine_.draft(token, drafts, std::span(probability).first(depth));
        const auto rows = std::size_t(depth_.worth(std::span(probability).first(depth))) + 1;
        draft_ms_ = ms_since(start);
        start = Clock::now();
        engine_.step(std::span(in).first(rows), rows == 1, std::span(best).first(rows));
        Id next = 0;
        const unsigned accepted = choose(std::span<const Id>(drafts.first(rows - 1)), std::span<const Id>(best).first(rows), next);
        if (rows > 1) engine_.keep(int(accepted) + 1);
        verify_ms_ = ms_since(start);
        if (depth) {
            const bool next_right = accepted == rows - 1 && accepted < depth && drafts[accepted] == next;
            depth_.observe(std::span(probability).first(depth), int(accepted), next_right);
            if (ramp_on_) ramp_.observe(int(depth), int(accepted), next_right);
        }
        ledger_.commit(std::span<const Id>(in).first(accepted + 1));
        return rdna4::detail::sampled_block(drafts.first(rows - 1), accepted, next);
    }

    std::shared_ptr<Shared> shared_;
    Engine& engine_;
    std::size_t context_;
    bool images_on_;
    rdna4::PrefixLedger ledger_;
    rdna4::StateCheckpointStore checkpoints_;
    std::size_t blob_bytes_ = 0;
    std::vector<rdna4::ImageInput> images_;
    const bool ramp_on_ = !shared_->blocks && enabled("MOFU_QWEN4_MTP_RAMP");
    MtpRamp ramp_;
    DraftDepth depth_{shared_->blocks ? DraftDepth::kBlock : DraftDepth::kLayer};
    Stats before_;
    double draft_ms_ = 0, verify_ms_ = 0;
};

class Backend final : public rdna4::ModelBackend {
public:
    explicit Backend(BackendOptions o) : options_(std::move(o)) {}
    std::size_t vocab() const override {
        if (!shared_) throw std::logic_error("load the model first");
        return shared_->vocab;
    }
    void load(const rdna4::WeightIndex& index, const rdna4::ExecutionPlan&) override {
        if (shared_) throw std::logic_error("backend already loaded");
        const auto& i = options_.inference;
        Options o;
        o.device = i.primary;
        o.context = i.context;
        o.batch = i.batch > 1 ? int(std::max(64u, i.batch / 64 * 64)) : 0;
        o.draft = options_.draft;
        o.kv_q8 = options_.kv_q8;
        o.drafter = options_.drafter;
        o.reserve = options_.vram_reserve;
        o.peer = i.secondary;
        o.peer_reserve = options_.second_reserve;
        o.expert_ram = options_.expert_ram;
        o.expert_loose = options_.expert_loose;
        o.autotune = i.autotune;
        // MOFU_QWEN4_PROFILE=1: GPU time of each stage on stderr. The time stamps between the launches cost some speed.
        const auto* profile = std::getenv("MOFU_QWEN4_PROFILE");
        if (profile && std::string_view(profile) != "0") o.times = [stages = std::make_shared<Stages>()](const char* stage, double ms) { stages->add(stage, ms); };
        auto shared = std::make_shared<Shared>();
        shared->engine = Engine::load(index, o);
        shared->vocab = std::size_t(shared->engine->config().vocab);
        const auto s = shared->engine->stats();
        std::fprintf(stderr, "[mofu] qwen4exp: %zu of %zu experts in VRAM, %.2f GiB of VRAM in use, drafts %s\n", s.slots, s.experts,
                     double(s.vram) / double(1024 * rdna4::MiB), !shared->engine->can_draft() ? "off" : o.drafter.empty() ? "from the draft layer" : "from the DFlash-2 drafter");
        if (s.away_slots) std::fprintf(stderr, "[mofu] qwen4exp: %zu experts on the second GPU\n", s.away_slots);
        if (s.host_slots) {
            const auto held = s.slots + s.host_slots + s.loose_slots;
            std::fprintf(stderr, "[mofu] qwen4exp: %zu more in pinned RAM, up to %zu in ordinary RAM, %zu only in the file\n", s.host_slots, s.loose_slots,
                         s.experts > held ? s.experts - held : 0);
        }
        shared->blocks = !o.drafter.empty();
        shared_ = std::move(shared);
    }
    int active_secondary() const override { return shared_ && shared_->engine->stats().away_slots ? options_.inference.secondary : -1; }
    std::unique_ptr<rdna4::Session> create_session(std::uint32_t context) override {
        if (!shared_) throw std::logic_error("load the model first");
        if (!context || context > options_.inference.context) throw std::invalid_argument("session context exceeds load limit");
        const std::lock_guard lock(shared_->mutex);
        if (shared_->in_use) throw std::logic_error("the model already has a session");
        auto session = std::make_unique<SessionImpl>(shared_, context, options_.inference.images);
        shared_->in_use = true;
        return session;
    }

private:
    BackendOptions options_;
    std::shared_ptr<Shared> shared_;
};
} // namespace

std::unique_ptr<rdna4::ModelBackend> make_backend(BackendOptions o) { return std::make_unique<Backend>(std::move(o)); }
} // namespace qx
