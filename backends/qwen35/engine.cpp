// Qwen3.5 hybrids, dense and routed, on one or two RDNA 4 GPUs. Every layer runs on a GPU, whatever has room in its memory.
//
// Experts that do not fit in VRAM lie in pinned RAM. In decode the router kernel finds the picked ones in a table. The
// kernels that run an expert from RAM copy it on the way into the slot of a less used one, and the host learns of it after
// the token. So a step does not wait for the host, and its result does not depend on where the experts are.
// Prefill goes layer by layer through a large chunk: the mixers in smaller batches, then the experts of all tokens at once.
// The experts outside of VRAM are copied over once per chunk, while the GPU runs the others.
// A dense model that is too large leaves its first layers in pinned RAM: read in place in decode, copied over in prefill.
#include "model.hpp"

#include <rdna4/autotuner.hpp>
#include <rdna4/prefix_cache.hpp>
#include <rdna4/runtime/autotune_timer.hpp>
#include <rdna4/sampler.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <functional>
#include <ranges>

namespace q35 {
namespace {
using rdna4::CompactLogits;
using rdna4::LogitCandidate;
using rdna4::SamplerConfig;
using rdna4::runtime::copy_pinned;
using Clock = std::chrono::steady_clock;

constexpr int kCandidates = 4096;   // Logits of a compact decode.
constexpr float kDecay = 1.f / 32; // Of the use of an expert, per token.
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// The products of a layer in prefill that may take FP8 inputs, as bits of Layer::fp16.
enum Role : std::uint8_t { kMixIn = 1, kMixOut = 2, kFfnUp = 4, kFfnDown = 8 };
gpu::Fp8Room fp8_room(const Rank& r) { return {r.buffer<std::uint8_t>(Work::Fp8), std::size_t(r.layout.size[Work::Fp8])}; }
bool tiled_products() {
    static const bool tiled = setting("MOFU_QWEN35_TILED", 1, 0, 1) != 0;
    return tiled;
}

// --autotune and --reproducible: FP8 or FP16 inputs for each product of the prefill, by role and formats, timed over the
// layers in VRAM as the prefill runs them. The choice lands in Layer::fp16 before the first session. Decode has one kernel
// for each format, so there is nothing to choose there.
void tune_prefill(Model& model, const rdna4::AutotuneConfig& config) {
    using namespace rdna4;
    const auto& c = model.config();
    AutotuneSession tune(config);
    const auto override_id = env_override("MOFU_QWEN35_FP8", "fp8_wmma", "fp16_wmma");
    const bool tiled = tiled_products();
    for (std::size_t number = 0; number < model.ranks.size(); ++number) {
        auto& r = *model.ranks[number];
        r.use_device();
        const auto s = r.stream;
        // Defined inputs: zeros, then FP16 ones of a usual size where products read activations.
        check(hipMemsetAsync(r.work.data(), 0, r.layout.total, s), "clear the scratch memory");
        for (const auto b : {Work::Norm, Work::Mixed, Work::Hidden, Work::SharedHidden})
            if (r.layout.size[b] >= 2) check(hipMemsetD16Async(r.buffer<std::uint8_t>(b), 0x2c00, r.layout.size[b] / 2, s), "fill the inputs");
        const int mix_rows = std::min(model.batch, 256), ffn_rows = std::min(model.chunk, 256), E = c.E;
        const bool n_tiled = tiled && (model.batch % kTileRows == 0) && (E % 32 == 0);
        const auto room = fp8_room(r);
        auto *in = r.buffer<>(Work::In), *gates = r.buffer<>(Work::Gates), *y = r.buffer<>(Work::Out), *wide = r.buffer<>(Work::Wide);
        auto* n = r.buffer<_Float16>(Work::Norm);
        auto* mixed = r.buffer<_Float16>(Work::Mixed);
        auto* hidden = r.buffer<_Float16>(c.moe ? Work::SharedHidden : Work::Hidden);
        auto* down_out = c.moe ? static_cast<void*>(r.buffer<_Float16>(Work::Shared)) : static_cast<void*>(wide);
        const int ff = c.moe ? c.shared_ff : c.ff;
        (void)gates;

        struct Product {
            Role role{};
            bool recurrent{};
            std::vector<Matrix> parts; // Of the first layer of the group, for the shape.
            std::vector<const void*> layers, vram; // All that take the choice; those in VRAM, which are timed.
        };
        const auto group_of = [&](const Layer& l, Role role) {
            Product p;
            p.role = role, p.recurrent = l.recurrent;
            if (role == kMixIn) p.parts = l.recurrent ? std::vector<Matrix>{l.qkv, l.gate} : std::vector<Matrix>{l.q, l.k, l.v};
            else if (role == kMixOut) p.parts = {l.out};
            else if (role == kFfnUp) p.parts = {l.ffn_gate, l.ffn_up};
            else p.parts = {l.ffn_down};
            return p;
        };
        const auto signature = [](const Product& p) {
            std::string sig;
            for (const auto& m : p.parts) {
                const std::string name(rdna4::kernels::row_format(std::uint32_t(m.type)).name);
                if (sig.find(name) == std::string::npos) sig += (sig.empty() ? "" : "+") + name;
            }
            return sig;
        };
        std::vector<Product> groups;
        // Layers in pinned RAM are copied over for each chunk, which takes longer than either product: they are not timed,
        // but take the choice of their group, so that --reproducible and an override hold for them too.
        for (const auto& l : r.layers) {
            for (const Role role : {kMixIn, kMixOut, kFfnUp, kFfnDown}) {
                auto p = group_of(l, role);
                // The input of a mixer depends on its kind; the products of the feed-forward block do not.
                const auto width = [&](const Product& g) { return g.role == kMixOut ? (g.recurrent ? c.inner : c.heads * kHeadDim) : 0; };
                const auto it = std::ranges::find_if(groups, [&](const Product& g) {
                    if (g.role != role || g.parts.size() != p.parts.size() || width(g) != width(p)) return false;
                    if (role == kMixIn && g.recurrent != p.recurrent) return false;
                    for (std::size_t i = 0; i < p.parts.size(); ++i)
                        if (g.parts[i].type != p.parts[i].type || g.parts[i].rows != p.parts[i].rows) return false;
                    return true;
                });
                auto* g = it != groups.end() ? &*it : &groups.emplace_back(std::move(p));
                g->layers.push_back(&l);
                if (!l.host) g->vram.push_back(&l);
            }
        }
        for (const auto& g : groups) {
            const int M = g.role == kMixIn || g.role == kMixOut ? mix_rows : ffn_rows;
            const int cols = g.role == kMixOut ? (g.recurrent ? c.inner : c.heads * kHeadDim) : g.role == kFfnDown ? ff : E;
            const bool m_tiled = tiled && (cols % 32 == 0);
            const auto launch = [&](const Layer& l, const gpu::Fp8Room& with) {
                switch (g.role) {
                case kMixIn:
                    if (l.recurrent) {
                        const int width = c.channels() + c.inner;
                        const GemmPart parts[] = {{l.qkv, in, width}, {l.gate, in + c.channels(), width}};
                        launch_gemm(s, parts, 2, n, M, E, 1.f, n_tiled, tiled, with);
                    } else {
                        const int width = 2 * c.heads * kHeadDim, kv = c.kv_heads * kHeadDim;
                        auto *k = in + std::size_t(M) * std::size_t(width), *v = k + std::size_t(M) * std::size_t(kv);
                        const GemmPart parts[] = {{l.q, in}, {l.k, k}, {l.v, v}};
                        launch_gemm(s, parts, 3, n, M, E, 1.f, n_tiled, tiled, with);
                    }
                    break;
                case kMixOut: {
                    const GemmPart o{l.out, y};
                    launch_gemm(s, &o, 1, mixed, M, cols, 1.f, m_tiled, tiled, with);
                    break;
                }
                case kFfnUp: {
                    const bool h_tiled = tiled && (l.ffn_gate.type == l.ffn_up.type) && (ff % 32 == 0);
                    launch_swiglu_batch(s, l.ffn_gate, l.ffn_up, n, hidden, r.buffer<>(Work::Both), M, E, !c.moe && n_tiled, h_tiled, tiled, with);
                    break;
                }
                case kFfnDown: {
                    const bool h_tiled = tiled && (l.ffn_gate.type == l.ffn_up.type) && (ff % 32 == 0);
                    const GemmPart down{l.ffn_down, down_out, 0, c.moe};
                    launch_gemm(s, &down, 1, hidden, M, ff, 1 / kHiddenScale, h_tiled, tiled, with);
                    break;
                }
                }
            };
            int rows = 0;
            bool eight = false;
            for (const auto& m : g.parts) rows += m.rows, eight = eight || gpu::fp8_runs(room, m.type, M, cols);
            KernelCandidate fp8, fp16;
            fp8.id = "fp8_wmma", fp8.label = "FP8 E4M3 WMMA, activations in 128 x 256 tiles", fp8.precision = PrecisionClass::LowBit8;
            fp8.is_default = true;
            fp8.eligible = eight;
            if (!eight) fp8.ineligible_reason = fp8_prefill() ? "no FP8 kernel for this format, width or chunk" : "MOFU_QWEN35_FP8=0 leaves no FP8 room";
            fp16.id = "fp16_wmma", fp16.label = "FP16 WMMA", fp16.precision = PrecisionClass::BitExact;
            const KernelCandidate candidates[] = {fp8, fp16};
            const KernelShapeKey key{number ? "qwen35-rank1" : "qwen35", g.role == kFfnUp ? OpKind::Glu : OpKind::Prefill, signature(g),
                                     std::uint32_t(M), std::uint32_t(rows), std::uint32_t(cols), "f16", "f32"};
            // None for a group only in pinned RAM: nothing measured, the default stays unless --reproducible or an override.
            const auto timed_layers = rdna4::runtime::spread_layers(g.vram, 8);
            const auto measure = [&](const KernelCandidate& k, unsigned warmup, unsigned timed) {
                const auto with = k.id == "fp8_wmma" ? room : gpu::Fp8Room{};
                return rdna4::runtime::time_layers_hip(s, timed_layers, warmup, timed, [&](const void* l) { launch(*static_cast<const Layer*>(l), with); });
            };
            const auto d = tune.select(key, candidates, measure, override_id);
            if (d.ok() && d.selected_id == "fp16_wmma")
                for (const void* l : g.layers) const_cast<Layer*>(static_cast<const Layer*>(l))->fp16 |= g.role;
        }
        // --reproducible: FP16 inputs for every product of every layer, wherever it lies, whatever the groups held.
        if (tune.reproducible())
            for (auto& l : r.layers) l.fp16 = std::uint8_t(kMixIn | kMixOut | kFfnUp | kFfnDown);
        check(hipStreamSynchronize(s), "time the products");
        check(hipMemsetAsync(r.buffer<>(Work::Counters), 0, kCounters * sizeof(std::uint32_t), s), "clear the counters");
        check(hipStreamSynchronize(s), "clear the counters");
    }
    tune.save();
}

class HybridSession final : public rdna4::Session {
public:
    HybridSession(std::shared_ptr<Model> model, std::uint32_t context) : model_(std::move(model)), context_(context), c_(model_->config()) {
        model_->busy = true;
        best_host_.allocate(2);
        logits_host_.allocate(std::size_t(c_.vocab));
        list_.allocate(2 * kCandidates + 8);
        stats_ = setting("MOFU_QWEN35_STATS", 0, 0, 1) != 0 || out().profile.on;
        most_moves_ = std::size_t(setting("MOFU_QWEN35_MOVES", 1024, 0, 1 << 20));
        reset();
    }
    ~HybridSession() override {
        try {
            for (auto& r : model_->ranks) {
                r->use_device();
                (void)hipStreamSynchronize(r->stream);
                (void)hipStreamSynchronize(r->copies);
                settle(*r);
                upload_table(*r); // A failed step may have left it behind.
                check(hipStreamSynchronize(r->stream), "finish");
            }
            report();
        } catch (...) {}
        model_->busy = false;
    }

    void reset() override {
        ledger_.begin_reset();
        report();
        for (auto& r : model_->ranks) {
            r->use_device();
            check(hipStreamSynchronize(r->stream), "finish the last step");
            r->snapshot_to = nullptr;
            if (r->states.size()) check(hipMemsetAsync(r->states.data(), 0, r->states.size(), r->stream), "clear the states");
            if (!r->partial) continue;
            check(hipStreamSynchronize(r->copies), "finish the last step");
            settle(*r);
            upload_table(*r);
        }
        position_ = 0;
        for (auto& c : checkpoints_) spare_blobs_.push_back(std::move(c.states));
        checkpoints_.clear();
        ledger_.finish_reset();
    }
    std::span<const std::int32_t> committed_tokens() const override { return ledger_.committed(); }
    bool needs_prefix_checkpoints() const override { return true; }

    void save_prefix_checkpoint() override {
        if (ledger_.poisoned() || !position_ || find(position_)) return;
        auto* c = new_checkpoint(position_);
        if (!c) return;
        for (std::size_t i = 0; i < model_->ranks.size(); ++i) {
            auto& r = *model_->ranks[i];
            r.use_device();
            snapshot(r, i, *c);
            (void)hipStreamQuery(r.stream);
        }
        for (auto& r : model_->ranks) store_snapshot(*r);
    }
    std::size_t rewind_prefix(std::size_t most) override {
        if (ledger_.poisoned() || !most || most > position_) return 0;
        if (most == position_) return most;
        const Checkpoint* best = nullptr;
        for (const auto& c : checkpoints_) if (c.position <= most && (!best || c.position > best->position)) best = &c;
        if (!best) return 0;
        const auto to = best->position;
        ledger_.begin_write(0); // Until all states are back.
        for (std::size_t i = 0; i < model_->ranks.size(); ++i) {
            auto& r = *model_->ranks[i];
            if (!r.states.size()) continue;
            r.use_device();
            check(hipStreamSynchronize(r.stream), "restore the states");
            model_->workers->copy(r.snapshot.get(), best->states.get() + offset(i), r.states.size());
            check(hipMemcpyAsync(r.states.data(), r.snapshot.get(), r.states.size(), hipMemcpyHostToDevice, r.stream), "restore the states");
        }
        for (auto& r : model_->ranks) r->use_device(), check(hipStreamSynchronize(r->stream), "restore the states");
        ledger_.commit({});
        for (auto& c : checkpoints_) if (c.position > to) spare_blobs_.push_back(std::move(c.states));
        std::erase_if(checkpoints_, [&](const Checkpoint& c) { return c.position > to; });
        ledger_.truncate(to);
        position_ = to;
        return to;
    }

    void prefill(std::span<const std::int32_t> ids, std::span<float> last) override {
        check_input(ids, last.size());
        run(ids, true);
        read(last);
    }
    bool prefill_context(std::span<const std::int32_t> ids) override {
        if (ids.size() < 2) return true;
        ids = ids.first(ids.size() - 1);
        check_input(ids, std::size_t(c_.vocab));
        run(ids, false);
        return true;
    }
    void decode(std::int32_t token, std::span<float> logits) override { prefill({&token, 1}, logits); }

    bool has_greedy_decode() const override { return true; }
    std::int32_t decode_greedy(std::int32_t token) override {
        check_input({&token, 1}, std::size_t(c_.vocab));
        run({&token, 1}, true);
        return best_host_[0].id;
    }
    bool has_compact_decode() const override { return true; }
    bool decode_compact(std::int32_t token, const SamplerConfig& s, CompactLogits& few) override {
        if (!s.can_sample_compact()) throw std::logic_error("these sampler settings need all logits");
        check_input({&token, 1}, std::size_t(c_.vocab));
        // How far below the best logit a token can still matter. min-p has a hard cut, top-k needs k tokens, and for
        // top-p alone the bound on the omitted tail does the rest.
        const float gap = gap_ = float(double(s.temperature) * (s.min_p > 0 ? -std::log(double(s.min_p)) + 1e-3 : s.top_k ? 16. : 12.));
        run({&token, 1}, true);
        gap_ = 0;
        const auto n = std::uint32_t(list_[2 * kCandidates]);
        if (!n || n > std::uint32_t(kCandidates)) return false;
        found_.resize(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            std::memcpy(&found_[i].logit, &list_[2 * i + 1], 4);
            found_[i].id = list_[2 * i];
        }
        std::ranges::sort(found_, {}, &LogitCandidate::id);
        few = {};
        few.candidates = found_;
        few.vocab_size = std::size_t(c_.vocab);
        few.omitted_logit_upper = best_host_[0].logit - gap;
        return true;
    }
    void read_decode_logits(std::span<float> logits) override {
        if (ledger_.poisoned() || logits.size() != std::size_t(c_.vocab)) throw std::invalid_argument("invalid logits read");
        read(logits);
    }

private:
    Rank& in() { return *model_->ranks.front(); }
    Rank& out() { return *model_->ranks.back(); }
    std::size_t row_bytes(int rows = 1) const { return std::size_t(rows) * std::size_t(c_.E) * sizeof(float); }

    void check_input(std::span<const std::int32_t> ids, std::size_t logits) const {
        if (ledger_.poisoned()) throw std::runtime_error("reset required after a failed step");
        if (ids.empty() || ids.size() > context_ - position_ || logits != std::size_t(c_.vocab))
            throw std::invalid_argument("bad token count, context or logits size");
        for (const auto id : ids) if (id < 0 || id >= c_.vocab) throw std::invalid_argument("token out of range");
    }
    void run(std::span<const std::int32_t> ids, bool logits) {
        ledger_.begin_write(ids.size());
        const auto start = Clock::now();
        const bool one = ids.size() == 1;
        for (auto& r : model_->ranks) r->use_device(), r->profile.begin(r->stream);
        if (one) decode_token(ids.front(), logits);
        else prefill_tokens(ids, logits);
        (one ? decode_ms_ : prefill_ms_) += ms_since(start);
        (one ? decoded_ : prefilled_) += ids.size();
        for (auto& r : model_->ranks) {
            if (!r->profile.on) continue;
            r->use_device();
            check(hipStreamSynchronize(r->stream), "profile");
            r->profile.collect();
        }
        if (logits && best_host_[0].bad) throw std::runtime_error("qwen35: nonfinite logits");
        position_ += ids.size();
        ledger_.commit(ids);
        if (stats_ && !one) report();
    }

    // ---- One token ----

    void decode_token(std::int32_t token, bool logits) {
        const auto& ranks = model_->ranks;
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            auto& r = *ranks[i];
            r.use_device();
            const bool send = i + 1 < ranks.size();
            Begin b;
            b.counters = r.buffer<std::uint32_t>(Work::Counters);
            b.counter_count = kCounters;
            if (i) b.row = reinterpret_cast<const float*>(model_->staging[0].device());
            else if (r.embedding.w) b.table = r.embedding, b.token = token;
            else {
                model_->embed({&token, 1}, model_->embedding[0].get());
                b.row = model_->embedding[0].device();
            }
            const auto s = r.stream;
            launch_begin(s, b, {r.buffer<>(Work::X), r.layers.front().mixer_norm, r.buffer<>(Work::OneNorm), nullptr, c_.eps}, c_.E);
            r.profile.mark(s, "begin");
            for (std::size_t l = 0; l < r.layers.size(); ++l) decode_layer(r, int(l), logits);
            if (send) check(copy_pinned(model_->staging[0].device(), r.buffer<>(Work::X), row_bytes(), hipMemcpyDeviceToHost, s), "send the state");
            if (send || !logits) check(r.done.finish(s), "run the model");
            else launch_logits(r);
        }
        for (auto& r : ranks) if (r->partial) r->use_device(), settle(*r);
    }

    static Tail tail(Rank& r, const float* gamma, float eps) {
        return {r.buffer<>(Work::X), gamma, r.buffer<>(Work::OneNorm), r.buffer<std::uint32_t>(Work::Counters) + kTailCounter, eps};
    }
    Delta delta(const Layer& l) const { return {l.conv, l.shift, l.rate, l.state_norm, l.state, l.history, c_.value_heads, c_.key_heads, c_.eps}; }

    void decode_layer(Rank& r, int number, bool logits) {
        const auto s = r.stream;
        const auto& l = r.layers[std::size_t(number)];
        const int position = int(position_);
        const float* n = r.buffer<>(Work::OneNorm);
        auto* mixed = r.buffer<>(Work::OneMixed);
        auto* y = r.buffer<>(Work::OneOut);
        // The output of the feed-forward block goes into the input of the next layer.
        const auto* next = std::size_t(number) + 1 < r.layers.size() ? r.layers[std::size_t(number) + 1].mixer_norm : r.output && logits ? r.output_norm : nullptr;
        if (l.recurrent) {
            auto *qkvz = r.buffer<>(Work::OneIn), *ab = r.buffer<>(Work::OneGates);
            const GemvPart parts[] = {{l.qkv, qkvz}, {l.gate, qkvz + c_.channels()}, {l.beta, ab}, {l.alpha, ab + c_.value_heads}};
            launch_gemv(s, parts, 4, n, c_.E);
            r.profile.mark(s, "gdn projections");
            launch_delta(s, delta(l), qkvz, ab, mixed, position);
            r.profile.mark(s, "gdn state");
        } else {
            const int width = 2 * c_.heads * kHeadDim, kv = c_.kv_heads * kHeadDim;
            auto* qg = r.buffer<>(Work::OneIn);
            const GemvPart parts[] = {{l.q, qg}, {l.k, qg + width}, {l.v, qg + width + kv}};
            launch_gemv(s, parts, 3, n, c_.E);
            r.profile.mark(s, "attn projections");
            auto* q = r.buffer<_Float16>(Work::OneQuery);
            launch_store(s, {l.cache, r.rope, l.q_norm, l.k_norm, qg, qg + width, qg + width + kv, q, c_.heads, position, c_.eps}, 1);
            launch_attention(s, {l.cache, q, qg, c_.heads, position}, r.buffer<>(Work::Partial), r.buffer<std::uint32_t>(Work::Counters) + kAttentionCounter, mixed);
            r.profile.mark(s, "attention");
        }
        const GemvPart o{l.out, y};
        launch_gemv(s, &o, 1, mixed, l.recurrent ? c_.inner : c_.heads * kHeadDim, tail(r, l.ffn_norm, c_.eps));
        r.profile.mark(s, "mixer output");
        auto* hidden = r.buffer<>(Work::OneHidden);
        if (!c_.moe) {
            launch_swiglu(s, l.ffn_gate, l.ffn_up, n, hidden, c_.E);
            r.profile.mark(s, "ffn up");
            const GemvPart down{l.ffn_down, y};
            launch_gemv(s, &down, 1, hidden, c_.ff, tail(r, next, c_.eps));
            r.profile.mark(s, "ffn down");
            return;
        }
        Router a;
        a.w = l.router, a.logits = r.buffer<>(Work::RouteLogits);
        a.counter = r.buffer<std::uint32_t>(Work::Counters) + kRouteCounter;
        a.picks = r.buffer<Pick>(Work::Picks), a.weights = r.buffer<>(Work::RouteWeights);
        a.table = r.table;
        a.layer = number, a.experts = c_.experts, a.top = c_.top;
        if (r.partial) {
            auto& k = r.kinds[std::size_t(l.kind)];
            a.taken = r.buffer<std::uint32_t>(Work::Counters) + kTakenCounter + l.kind;
            a.spares = k.spares.device(), a.taken_by = k.taken_by.device();
            a.spare_count = int(k.offered.size());
            a.log = r.logs.device() + number;
            a.sequence = ++r.sequence;
            routed_ = true;
        }
        launch_route(s, a, n, c_.E);
        r.profile.mark(s, "router");
        if (r.lost) fetch_absent(r, number);
        const auto* answers = r.lost ? r.answers.device() : nullptr;
        launch_experts_up(s, l.experts, a.picks, answers, n, hidden, c_.E);
        r.profile.mark(s, "experts up");
        launch_experts_down(s, l.experts, a.picks, answers, hidden, r.buffer<>(Work::OneRows), a.weights, c_.E, tail(r, next, c_.eps));
        r.profile.mark(s, "experts down");
    }

    // With too little RAM, some experts are only in the file. Then the host has to wait for each router.
    void fetch_absent(Rank& r, int layer) {
        r.done.submit(r.stream);
        const auto start = Clock::now();
        const auto& log = r.logs[std::size_t(layer)];
        const auto* flag = reinterpret_cast<const volatile std::uint32_t*>(&log.sequence);
        for (unsigned spins = 1; *flag != r.sequence; ++spins) {
            _mm_pause();
            if ((spins & 0xfff) == 0 && Clock::now() - start > std::chrono::milliseconds(500)) {
                check(hipStreamSynchronize(r.stream), "wait for the router");
                if (*flag != r.sequence) throw std::runtime_error("qwen35: the router did not answer");
            }
        }
        _mm_lfence();
        std::vector<int> which;
        std::vector<std::uint8_t*> to;
        const auto record = r.kinds[std::size_t(r.layers[std::size_t(layer)].kind)].record;
        for (int k = 0; k < c_.top; ++k) {
            if (!(log.absent >> k & 1)) continue;
            const auto at = which.size() * record;
            r.answers[std::size_t(k)] = reinterpret_cast<std::uint64_t>(r.inbox[0].device() + at);
            which.push_back(layer * c_.experts + log.ids[k]);
            to.push_back(r.inbox[0].get() + at);
        }
        model_->read_experts(r, which, to);
        _mm_sfence();
        from_file_ += which.size();
    }

    // After a token: learns which experts moved, and offers the least used slots for the next one.
    void settle(Rank& r) {
        if (!r.partial) return;
        if (std::exchange(routed_, false)) {
            for (float& u : r.use) u *= 1 - kDecay;
            for (std::size_t l = 0; l < r.layers.size(); ++l)
                for (int k = 0; k < c_.top; ++k) {
                    const auto e = r.logs[l].ids[k];
                    if (e < 0 || e >= c_.experts) throw std::runtime_error("qwen35: invalid route");
                    const auto index = l * std::size_t(c_.experts) + std::size_t(e);
                    r.use[index] += kDecay;
                    ++routes_;
                    cold_ += r.where[index] & kOutside;
                }
        }
        const bool saved = !r.saving.empty() && r.saved.done();
        if (saved) finish_saving(r);
        bool any = false;
        for (auto& k : r.kinds) {
            bool moved = k.offered.empty() || saved;
            for (std::size_t n = 0; n < k.offered.size(); ++n) {
                const int by = std::exchange(k.taken_by[n], -1);
                if (by < 0) continue;
                auto& slot = k.slots[std::size_t(k.offered[n])];
                r.where[std::size_t(slot.index)] = r.home(slot.index);
                r.where[std::size_t(by)] = reinterpret_cast<std::uint64_t>(slot.data);
                slot.index = by;
                moved = true;
            }
            if (moved) offer(r, k);
            any |= moved;
        }
        if (r.absent && any) {
            save_cold(r);
            r.lost = std::ranges::find(r.where, kOutside) != r.where.end();
        }
        _mm_sfence();
    }

    // ---- Too little RAM for a copy of every expert ----
    // An expert needs one place, a slot or a record in RAM. So those that will lose their slot next get the records of experts
    // that will keep theirs. Only if both together are too small, the least used experts are left to the file.

    static void finish_saving(Rank& r) {
        r.saved.wait();
        for (const auto& s : r.saving) r.pinned[std::size_t(s.index)] = s.record;
        r.saving.clear();
    }
    // Records nobody needs: of the most used experts in VRAM, except for the `taboo` slots. Best last.
    static std::vector<int> donors(const Rank& r, const Kind& k, std::span<const int> taboo, std::size_t most) {
        std::vector<char> no(k.slots.size());
        for (const int s : taboo) no[std::size_t(s)] = 1;
        std::vector<int> found;
        for (std::size_t s = 0; s < k.slots.size(); ++s) if (!no[s] && r.pinned[std::size_t(k.slots[s].index)]) found.push_back(k.slots[s].index);
        const auto use = [&](int i) { return r.use[std::size_t(i)]; };
        const auto n = std::min(most, found.size());
        std::ranges::partial_sort(found, found.begin() + std::ptrdiff_t(n), std::greater{}, use);
        found.resize(n);
        std::ranges::reverse(found);
        return found;
    }
    // The least used experts outside of VRAM that have a record. Best last.
    std::vector<int> least_used(const Rank& r, std::size_t kind, std::size_t most) const {
        std::vector<int> found;
        for (std::size_t i = 0; i < r.where.size(); ++i)
            if (r.where[i] & kOutside && r.pinned[i] && std::size_t(r.layers[i / std::size_t(c_.experts)].kind) == kind) found.push_back(int(i));
        const auto n = std::min(most, found.size());
        std::ranges::partial_sort(found, found.begin() + std::ptrdiff_t(n), {}, [&](int i) { return r.use[std::size_t(i)]; });
        found.resize(n);
        std::ranges::reverse(found);
        return found;
    }
    static std::uint8_t* take_record(Rank& r, std::vector<int>& from) {
        const int index = from.back();
        from.pop_back();
        return std::exchange(r.pinned[std::size_t(index)], nullptr);
    }
    void save_cold(Rank& r) {
        if (!r.saving.empty()) return;
        constexpr std::size_t kMost = 48;
        bool left_out = false;
        for (std::size_t kind = 0; kind < r.kinds.size(); ++kind) {
            auto& k = r.kinds[kind];
            std::vector<int> need;
            for (const int s : k.cold) if (need.size() < kMost && !r.pinned[std::size_t(k.slots[std::size_t(s)].index)]) need.push_back(s);
            if (need.empty()) continue;
            auto from = donors(r, k, k.cold, need.size());
            std::vector<int> least;
            if (from.size() < need.size() && k.too_many()) least = least_used(r, kind, need.size() - from.size());
            // The most used ones first, if there are not enough records for all.
            for (const int s : std::views::reverse(need)) {
                const auto& slot = k.slots[std::size_t(s)];
                std::uint8_t* record;
                if (!from.empty()) record = take_record(r, from);
                else if (!least.empty() && r.use[std::size_t(least.back())] < r.use[std::size_t(slot.index)]) {
                    r.where[std::size_t(least.back())] = kOutside;
                    record = take_record(r, least);
                    left_out = true;
                } else break;
                check(hipMemcpyAsync(record, slot.data, k.record, hipMemcpyDeviceToHost, r.copies), "save an expert");
                r.saving.push_back({slot.index, record});
            }
        }
        if (left_out) {
            // The GPU may not look for an expert in a record that is being overwritten.
            upload_table(r);
            Event known;
            known.record(r.stream);
            known.wait();
        }
        if (!r.saving.empty()) r.saved.record(r.copies);
    }

    static void offer(Rank& r, Kind& k) {
        const auto count = std::min<std::size_t>(kMaxSpares, k.slots.size() / 2);
        k.offered.resize(k.slots.size());
        std::iota(k.offered.begin(), k.offered.end(), 0);
        const auto use = [&](int s) { return r.use[std::size_t(k.slots[std::size_t(s)].index)]; };
        const auto window = r.absent ? std::min(k.slots.size(), count * 3 / 2) : count;
        std::ranges::partial_sort(k.offered, k.offered.begin() + std::ptrdiff_t(window), {}, use);
        k.offered.resize(window);
        if (r.absent) {
            k.cold = k.offered;
            // Without a copy in RAM an expert keeps its slot, unless the file is the right place for it.
            float least = -1;
            if (k.too_many()) {
                least = 1e30f;
                const auto kind = int(&k - r.kinds.data());
                const auto experts = r.where.size() / r.layers.size();
                for (std::size_t i = 0; i < r.where.size(); ++i)
                    if (r.where[i] & kOutside && r.pinned[i] && r.layers[i / experts].kind == kind) least = std::min(least, r.use[i]);
            }
            std::erase_if(k.offered, [&](int s) { const auto i = std::size_t(k.slots[std::size_t(s)].index); return !r.pinned[i] && r.use[i] > least; });
            k.offered.resize(std::min(count, k.offered.size()));
        }
        const auto experts = int(r.where.size() / r.layers.size());
        for (std::size_t n = 0; n < k.offered.size(); ++n) {
            const auto& slot = k.slots[std::size_t(k.offered[n])];
            k.spares[n] = {reinterpret_cast<std::uint64_t>(slot.data), r.home(slot.index), std::uint32_t(slot.index), slot.index / experts};
        }
    }
    static void upload_table(Rank& r) {
        if (!r.partial) return;
        r.use_device();
        std::ranges::copy(r.where, r.table_host.get());
        check(hipMemcpyAsync(r.table, r.table_host.get(), r.where.size() * sizeof(std::uint64_t), hipMemcpyHostToDevice, r.stream), "update the expert table");
    }

    void launch_logits(Rank& r) {
        const auto s = r.stream;
        auto* logits = r.buffer<>(Work::Logits);
        auto* best = r.buffer<Best>(Work::Best);
        const GemvPart head{r.head, logits};
        launch_gemv(s, &head, 1, r.buffer<>(Work::OneNorm), c_.E);
        launch_argmax(s, logits, c_.vocab, r.buffer<Best>(Work::BestParts), best);
        if (gap_ > 0) {
            auto* found = r.buffer<std::uint32_t>(Work::Found);
            check(hipMemsetAsync(found, 0, 16, s), "clear a counter");
            launch_candidates(s, logits, c_.vocab, best, gap_, found, list_.device(), kCandidates);
            check(copy_pinned(list_.device() + 2 * kCandidates, found, 16, hipMemcpyDeviceToHost, s), "read the logits");
        }
        check(copy_pinned(best_host_.device(), best, 16, hipMemcpyDeviceToHost, s), "read the token");
        r.profile.mark(s, "head");
        check(r.done.finish(s), "run the model");
    }
    void read(std::span<float> logits) {
        auto& r = out();
        r.use_device();
        check(hipMemcpyAsync(logits_host_.get(), r.buffer<>(Work::Logits), logits.size_bytes(), hipMemcpyDeviceToHost, r.stream), "read the logits");
        check(hipStreamSynchronize(r.stream), "read the logits");
        std::memcpy(logits.data(), logits_host_.get(), logits.size_bytes());
    }

    // ---- Prefill ----

    void prefill_tokens(std::span<const std::int32_t> ids, bool logits) {
        auto &first = in(), &second = out();
        const bool dual = model_->ranks.size() > 1;
        const auto most = std::size_t(model_->chunk);
        const auto chunks = (ids.size() + most - 1) / most;
        const auto part = [&](std::size_t i) { return ids.subspan(i * most, std::min(most, ids.size() - i * most)); };
        const auto position = [&](std::size_t i) { return int(position_ + i * most); };
        // Snapshots of the recurrent states on the way, wider apart if the prompt would need more than there may be.
        const auto slots = rdna4::kv_prefix_max_checkpoints(model_->plan().checkpoint_slots);
        const auto usual = std::size_t(std::max(1u, model_->plan().checkpoint_interval));
        const auto interval = slots ? ((position_ + ids.size()) / std::max<std::size_t>(1, slots * 3 / 4) + usual - 1) / usual * usual : 0;
        const auto keep = [&](std::size_t rank, std::size_t i) {
            if (!slots || i + 1 >= chunks) return;
            const auto end = std::size_t(position(i + 1));
            if (end / std::max(interval, usual) == std::size_t(position(i)) / std::max(interval, usual)) return;
            Checkpoint* c = find(end);
            if (!c) c = new_checkpoint(end);
            if (c) snapshot(*model_->ranks[rank], rank, *c);
        };
        // With two GPUs the first one is a chunk ahead.
        const auto start = [&](std::size_t i) {
            const int side = int(i & 1), rows = int(part(i).size());
            const auto s = first.stream;
            first.use_device();
            received_[side].wait();
            embedded_[side].wait();
            if (first.embedding.w) {
                std::ranges::copy(part(i), model_->tokens[side].get());
                launch_embed(s, first.embedding, model_->tokens[side].device(), first.buffer<>(Work::X), rows, c_.E);
            } else {
                model_->embed(part(i), model_->embedding[side].get());
                check(hipMemcpyAsync(first.buffer<>(Work::X), model_->embedding[side].get(), row_bytes(rows), hipMemcpyHostToDevice, s), "upload the tokens");
            }
            embedded_[side].record(s);
            first.profile.mark(s, "embedding");
            prefill_layers(first, rows, position(i), dual);
            if (dual) {
                check(hipMemcpyAsync(model_->staging[side].get(), first.buffer<>(Work::X), row_bytes(rows), hipMemcpyDeviceToHost, s), "send the state");
                sent_[side].record(s);
                first.profile.mark(s, "send");
            }
            keep(0, i);
            (void)hipStreamQuery(s);
        };
        start(0);
        for (std::size_t i = 0; i < chunks; ++i) {
            if (!dual) {
                if (i) start(i);
                continue;
            }
            if (i + 1 < chunks) start(i + 1);
            const int side = int(i & 1), rows = int(part(i).size());
            first.use_device();
            sent_[side].wait();
            second.use_device();
            check(hipMemcpyAsync(second.buffer<>(Work::X), model_->staging[side].get(), row_bytes(rows), hipMemcpyHostToDevice, second.stream), "receive the state");
            received_[side].record(second.stream);
            second.profile.mark(second.stream, "receive");
            prefill_layers(second, rows, position(i), false);
            keep(1, i);
            (void)hipStreamQuery(second.stream);
        }
        second.use_device();
        if (logits) {
            const auto last = std::size_t(part(chunks - 1).size() - 1) * std::size_t(c_.E);
            launch_add_norm(second.stream, second.buffer<>(Work::X) + last, second.buffer<>(Work::Wide) + last, second.output_norm, nullptr,
                            second.buffer<>(Work::OneNorm), 1, c_.E, c_.eps);
            launch_logits(second);
        } else check(second.done.finish(second.stream), "run the model");
        for (auto& r : model_->ranks) {
            r->use_device();
            store_snapshot(*r);
            if (!r->partial) continue;
            if (!r->absent) {
                for (auto& k : r->kinds) offer(*r, k);
            } else {
                adapt(*r);
            }
        }
    }

    // The input is in X. The output of the last block stays in Wide unless `add` is set.
    void prefill_layers(Rank& r, int rows, int position, bool add) {
        const auto s = r.stream;
        const int E = c_.E;
        auto *x = r.buffer<>(Work::X), *wide = r.buffer<>(Work::Wide), *y = r.buffer<>(Work::Out);
        auto* n = r.buffer<_Float16>(Work::Norm);
        static const bool tiled = setting("MOFU_QWEN35_TILED", 1, 0, 1) != 0;
        const bool mixer_norm_tiled = tiled && (model_->batch % gpu::kTileRows == 0) && (E % 32 == 0);
        const bool ffn_norm_tiled = !c_.moe && mixer_norm_tiled;
        const float* before = nullptr;
        for (auto& stored : r.layers) {
            const Layer l = stored.host ? staged(r, stored) : stored;
            launch_add_norm(s, x, before, l.mixer_norm, n, nullptr, rows, E, c_.eps, mixer_norm_tiled);
            r.profile.mark(s, "norm");
            for (int m = 0; m < rows; m += model_->batch) {
                const int M = std::min(model_->batch, rows - m);
                const auto at = std::size_t(m) * std::size_t(E);
                if (l.recurrent) mix_linear(r, l, n + at, y, M, position + m, mixer_norm_tiled, tiled);
                else mix_full(r, l, n + at, y, M, position + m, mixer_norm_tiled, tiled);
                launch_add_norm(s, x + at, y, l.ffn_norm, n + at, c_.moe ? wide + at : nullptr, M, E, c_.eps, ffn_norm_tiled);
                r.profile.mark(s, "norm");
            }
            if (c_.moe) run_experts(r, l, int(&stored - r.layers.data()), rows);
            else {
                auto* hidden = r.buffer<_Float16>(Work::Hidden);
                const bool h_tiled = tiled && (l.ffn_gate.type == l.ffn_up.type) && (c_.ff % 32 == 0);
                launch_swiglu_batch(s, l.ffn_gate, l.ffn_up, n, hidden, r.buffer<>(Work::Both), rows, E,
                                    ffn_norm_tiled, h_tiled, tiled, fp8(r, l, kFfnUp));
                r.profile.mark(s, "ffn up");
                const GemmPart down{l.ffn_down, wide};
                launch_gemm(s, &down, 1, hidden, rows, c_.ff, 1 / kHiddenScale, h_tiled, tiled, fp8(r, l, kFfnDown));
                r.profile.mark(s, "ffn down");
            }
            before = wide;
            r.done.submit(s);
        }
        if (add) launch_add_norm(s, x, before, nullptr, nullptr, nullptr, rows, E, c_.eps);
        if (r.partial && !r.absent && chunk_promoted_) {
            upload_table(r);
            chunk_promoted_ = false;
        }
    }
    // Room for the FP8 inputs of the products of a role, if any. None where the autotuner kept FP16.
    static gpu::Fp8Room fp8(Rank& r, const Layer& l, Role role) { return l.fp16 & role ? gpu::Fp8Room{} : fp8_room(r); }
    Layer staged(Rank& r, const Layer& l) {
        auto* to = r.buffer<std::uint8_t>(Work::Stage);
        check(hipMemcpyAsync(to, l.base, l.bytes, hipMemcpyHostToDevice, r.stream), "copy a layer");
        r.profile.mark(r.stream, "copy");
        return l.moved(to);
    }
    void mix_linear(Rank& r, const Layer& l, const _Float16* n, float* y, int M, int position, bool n_tiled, bool tiled) {
        const auto s = r.stream;
        const int width = c_.channels() + c_.inner, gates = 2 * c_.value_heads;
        auto *qkvz = r.buffer<>(Work::In), *ab = r.buffer<>(Work::Gates);
        auto* mixed = r.buffer<_Float16>(Work::Mixed);
        const GemmPart parts[] = {{l.qkv, qkvz, width}, {l.gate, qkvz + c_.channels(), width}, {l.beta, ab, gates}, {l.alpha, ab + c_.value_heads, gates}};
        // The decays and learning rates stay in FP16: their errors would add up in the state over all tokens.
        launch_gemm(s, parts, 2, n, M, c_.E, 1.f, n_tiled, tiled, fp8(r, l, kMixIn));
        launch_gemm(s, parts + 2, 2, n, M, c_.E, 1.f, n_tiled, tiled);
        r.profile.mark(s, "gdn projections");
        const bool m_tiled = tiled && (c_.inner % 32 == 0);
        launch_delta_batch(s, delta(l), qkvz, ab, r.buffer<>(Work::Update), mixed, M, position, m_tiled);
        r.profile.mark(s, "gdn state");
        const GemmPart o{l.out, y};
        launch_gemm(s, &o, 1, mixed, M, c_.inner, 1.f, m_tiled, tiled, fp8(r, l, kMixOut));
        r.profile.mark(s, "mixer output");
    }
    void mix_full(Rank& r, const Layer& l, const _Float16* n, float* y, int M, int position, bool n_tiled, bool tiled) {
        const auto s = r.stream;
        const int width = 2 * c_.heads * kHeadDim, kv = c_.kv_heads * kHeadDim;
        auto* qg = r.buffer<>(Work::In);
        auto *k = qg + std::size_t(M) * std::size_t(width), *v = k + std::size_t(M) * std::size_t(kv);
        auto *q = r.buffer<_Float16>(Work::Update), *mixed = r.buffer<_Float16>(Work::Mixed);
        const GemmPart parts[] = {{l.q, qg}, {l.k, k}, {l.v, v}};
        launch_gemm(s, parts, 3, n, M, c_.E, 1.f, n_tiled, tiled, fp8(r, l, kMixIn));
        r.profile.mark(s, "attn projections");
        launch_store(s, {l.cache, r.rope, l.q_norm, l.k_norm, qg, k, v, q, c_.heads, position, c_.eps}, M);
        const bool m_tiled = tiled && ((c_.heads * kHeadDim) % 32 == 0);
        launch_attention_batch(s, {l.cache, q, qg, c_.heads, position}, mixed, M, m_tiled);
        r.profile.mark(s, "attention");
        const GemmPart o{l.out, y};
        launch_gemm(s, &o, 1, mixed, M, c_.heads * kHeadDim, 1.f, m_tiled, tiled, fp8(r, l, kMixOut));
        r.profile.mark(s, "mixer output");
    }

    void run_experts(Rank& r, const Layer& l, int number, int rows) {
        const auto s = r.stream;
        const int E = c_.E, routes = rows * c_.top;
        auto *wide = r.buffer<>(Work::Wide), *logits = r.buffer<>(Work::BatchLogits), *weights = r.buffer<>(Work::BatchWeights);
        auto *n = r.buffer<_Float16>(Work::Norm), *hidden = r.buffer<_Float16>(Work::Hidden), *each = r.buffer<_Float16>(Work::Rows);
        auto *shared = r.buffer<_Float16>(Work::Shared), *shared_hidden = r.buffer<_Float16>(Work::SharedHidden);
        ExpertBatch b;
        b.experts = l.experts;
        b.table = r.table + std::size_t(number) * std::size_t(c_.experts);
        b.max_tiles = max_route_tiles(rows, c_.top, c_.experts), b.E = E;
        auto *ids = r.buffer<std::int32_t>(Work::Ids), *perm = r.buffer<std::int32_t>(Work::Perm), *n_tiles = r.buffer<std::int32_t>(Work::TileCount);
        auto* tiles = r.buffer<RouteTile>(Work::Tiles);
        b.tiles = tiles, b.n_tiles = n_tiles, b.perm = perm;
        if (r.partial) std::fill_n(r.counts.get(), c_.experts, 0), _mm_sfence();
        launch_router_batch(s, l.router, wide, logits, rows, E, c_.experts + 1);
        launch_topk_batch(s, logits, ids, weights, rows, c_.experts, c_.top);
        launch_route_build(s, ids, routes, c_.experts, perm, tiles, n_tiles, r.partial ? r.counts.device() : nullptr);
        r.profile.mark(s, "router");
        if (r.partial) r.done.arm(s);
        const auto launch = [&] {
            launch_expert_batch_up(s, b, n, hidden);
            r.profile.mark(s, "experts up");
            launch_expert_batch_down(s, b, hidden, each);
            r.profile.mark(s, "experts down");
        };
        launch();
        static const bool tiled = setting("MOFU_QWEN35_TILED", 1, 0, 1) != 0;
        const bool sh_tiled = tiled && (l.ffn_gate.type == l.ffn_up.type) && (c_.shared_ff % 32 == 0);
        launch_swiglu_batch(s, l.ffn_gate, l.ffn_up, n, shared_hidden, r.buffer<>(Work::Both), rows, E, false, sh_tiled, tiled,
                            fp8(r, l, kFfnUp));
        const GemmPart down{l.ffn_down, shared, 0, true};
        launch_gemm(s, &down, 1, shared_hidden, rows, c_.shared_ff, 1 / kHiddenScale, sh_tiled, tiled, fp8(r, l, kFfnDown));
        r.profile.mark(s, "shared expert");
        if (r.partial) {
            r.done.submit(s);
            check(r.done.wait(s), "wait for the router");
            // An expert that is left out would go unnoticed.
            if (std::accumulate(r.counts.get(), r.counts.get() + c_.experts, 0) != routes) throw std::runtime_error("qwen35: the router did not answer");
            stream_experts(r, l, number, rows, b, launch);
        }
        launch_expert_sum(s, each, shared, weights, wide, rows, E, c_.top);
        r.profile.mark(s, "expert sum");
    }

    // Copies the experts of this chunk that are not in VRAM into two buffers in turn and runs them from there.
    // When all experts are backed in pinned RAM (!r.absent), hot missing experts are promoted directly into
    // cold VRAM slots from visited layers (<= number), eliminating the post-prefill PCIe re-copy in adapt().
    template<class Launch> void stream_experts(Rank& r, const Layer& l, int number, int rows, ExpertBatch& b, const Launch& launch) {
        const float weight = 1 - std::pow(1 - kDecay, float(rows));
        const auto from = std::size_t(number) * std::size_t(c_.experts);
        auto& kind = r.kinds[std::size_t(l.kind)];
        const auto record = kind.record;
        std::vector<int> missing;
        for (std::size_t e = 0; e < std::size_t(c_.experts); ++e) {
            const int n = r.counts[e];
            r.use[from + e] += weight * (float(n) / float(rows) - r.use[from + e]);
            if (n && r.where[from + e] & kOutside) missing.push_back(int(from + e));
        }

        // Plan in-place promotions against slots whose current expert belongs to layer <= number.
        // Layers < number have already completed (r.done.wait finished after this layer's router),
        // and unused slots in this layer (counts == 0) are untouched by resident launch().
        // Active slots in this layer (counts > 0) are promoted via VRAM D2D right after missing launch().
        std::vector<int> promo_slot(missing.size(), -1);
        std::vector<char> promo_d2d(missing.size(), 0);
        if (!r.absent && most_moves_ > 0 && !missing.empty() && !kind.slots.empty()) {
            std::vector<int> order(missing.size());
            std::iota(order.begin(), order.end(), 0);
            std::vector<int> victims;
            victims.reserve(kind.slots.size());
            for (int s = 0; s < int(kind.slots.size()); ++s) {
                if (kind.slots[std::size_t(s)].index / c_.experts <= number) victims.push_back(s);
            }
            const auto cap = std::min(order.size(), victims.size());
            if (cap > 0) {
                std::ranges::partial_sort(order, order.begin() + std::ptrdiff_t(cap), std::greater{},
                                          [&](int m) { return r.use[std::size_t(missing[std::size_t(m)])]; });
                std::ranges::partial_sort(victims, victims.begin() + std::ptrdiff_t(cap), std::less{},
                                          [&](int s) { return r.use[std::size_t(kind.slots[std::size_t(s)].index)]; });
                for (std::size_t p = 0; p < cap; ++p) {
                    const int m = order[p], s = victims[p];
                    const int new_idx = missing[std::size_t(m)];
                    const int old_idx = kind.slots[std::size_t(s)].index;
                    if (!(r.use[std::size_t(new_idx)] > r.use[std::size_t(old_idx)] * 1.1f + .002f)) break;
                    promo_slot[std::size_t(m)] = s;
                    const bool active_same = (old_idx / c_.experts == number) && (r.counts[std::size_t(old_idx - int(from))] > 0);
                    promo_d2d[std::size_t(m)] = active_same ? 1 : 0;
                }
            }
        }

        const auto each = std::size_t(kExpertStage / 2 / record);
        for (std::size_t i = 0; i < missing.size(); i += each) {
            const auto n = std::min(each, missing.size() - i);
            const auto now = std::span(missing).subspan(i, n);
            const int side = r.stage_side ^= 1, t = r.table_side = (r.table_side + 1) % kTables;
            auto* stage = r.buffer<std::uint8_t>(Work::Stage) + std::size_t(side) * std::size_t(kExpertStage / 2);
            r.table_used[t].wait();
            auto* table = r.stage_tables.get() + std::size_t(t) * kMaxExperts;
            std::fill_n(table, kMaxExperts, kOutside);
            std::vector<std::uint8_t*> dests(n);
            std::vector<std::pair<std::uint8_t*, std::uint8_t*>> d2ds;
            std::size_t stage_pos = 0;
            for (std::size_t k = 0; k < n; ++k) {
                const int s = promo_slot[i + k];
                if (s >= 0 && !promo_d2d[i + k]) {
                    dests[k] = kind.slots[std::size_t(s)].data;
                } else {
                    dests[k] = stage + (stage_pos++) * record;
                    if (s >= 0) d2ds.emplace_back(kind.slots[std::size_t(s)].data, dests[k]);
                }
                table[std::size_t(now[k]) - from] = reinterpret_cast<std::uint64_t>(dests[k]);
            }
            _mm_sfence();
            r.stage_used[side].block(r.copies);
            copy_over(r, now, record, side, [&](std::size_t k) { return dests[k]; });
            copied_.record(r.copies);
            copied_.block(r.stream);
            b.table = r.stage_tables.device() + std::size_t(t) * kMaxExperts;
            launch();
            for (const auto& [dst, src] : d2ds) {
                check(hipMemcpyAsync(dst, src, record, hipMemcpyDeviceToDevice, r.stream), "promote expert d2d");
            }
            r.stage_used[side].record(r.stream);
            r.table_used[t].record(r.stream);
            (void)hipStreamQuery(r.stream);
            streamed_ += n;
            for (std::size_t k = 0; k < n; ++k) {
                const int s = promo_slot[i + k];
                if (s < 0) continue;
                auto& slot = kind.slots[std::size_t(s)];
                r.where[std::size_t(slot.index)] = r.home(slot.index);
                slot.index = now[k];
                r.where[std::size_t(slot.index)] = reinterpret_cast<std::uint64_t>(slot.data);
                ++moved_;
                chunk_promoted_ = true;
            }
        }
    }
    // Copies experts into VRAM on the second stream. At most kStaging of them at once if some are only in the file.
    template<class To> void copy_over(Rank& r, std::span<const int> which, Bytes record, int side, const To& to) {
        std::vector<int> file;
        std::vector<std::uint8_t*> room;
        if (r.absent) r.inbox_used[side].wait();
        for (const int index : which)
            if (!r.pinned[std::size_t(index)]) room.push_back(r.inbox[side].get() + file.size() * record), file.push_back(index);
        if (!file.empty()) model_->read_experts(r, file, room);
        from_file_ += file.size();
        // Neighbours go in one copy, but not across two allocations.
        const auto starts_block = [&](const std::uint8_t* p) { return std::ranges::any_of(r.arena, [&](const auto& block) { return block.get() == p; }); };
        const std::uint8_t* from = nullptr;
        std::uint8_t* dest = nullptr;
        Bytes bytes = 0;
        const auto flush = [&] { if (bytes) check(hipMemcpyAsync(dest, from, bytes, hipMemcpyHostToDevice, r.copies), "copy experts"); };
        std::size_t f = 0;
        for (std::size_t k = 0; k < which.size(); ++k) {
            const auto* source = r.pinned[std::size_t(which[k])];
            if (!source) source = room[f++];
            if (bytes && source == from + bytes && to(k) == dest + bytes && !starts_block(source)) bytes += record;
            else {
                flush();
                from = source, dest = to(k), bytes = record;
            }
        }
        flush();
        if (r.absent) r.inbox_used[side].record(r.copies);
    }

    // After a prompt: experts that it used more go into the slots of less used ones.
    void adapt(Rank& r) {
        std::size_t moved = 0;
        if (!r.saving.empty()) finish_saving(r);
        for (auto& k : r.kinds) {
            const auto kind = std::size_t(&k - r.kinds.data());
            std::vector<int> outside, slots(k.slots.size());
            for (std::size_t i = 0; i < r.where.size(); ++i)
                if (r.where[i] & kOutside && std::size_t(r.layers[i / std::size_t(c_.experts)].kind) == kind) outside.push_back(int(i));
            std::iota(slots.begin(), slots.end(), 0);
            const auto use = [&](int s) { return r.use[std::size_t(k.slots[std::size_t(s)].index)]; };
            const auto most = std::ptrdiff_t(std::min({most_moves_, outside.size(), slots.size()}));
            std::ranges::partial_sort(outside, outside.begin() + most, std::greater{}, [&](int i) { return r.use[std::size_t(i)]; });
            std::ranges::partial_sort(slots, slots.begin() + most, std::less{}, use);
            std::size_t n = 0;
            while (n < std::size_t(most) && r.use[std::size_t(outside[n])] > use(slots[n]) * 1.1f + .002f) ++n;
            const auto each = std::size_t(kStaging / k.record);
            const auto leaving = [&](std::size_t i) { return k.slots[std::size_t(slots[i])].index; };
            std::vector<int> from, least;
            if (r.absent && n) {
                // Those with a copy in RAM go first: whoever takes their slot leaves a record for the next.
                std::ranges::stable_partition(slots.begin(), slots.begin() + std::ptrdiff_t(n), [&](int s) { return r.pinned[std::size_t(k.slots[std::size_t(s)].index)] != nullptr; });
                from = donors(r, k, std::span(std::as_const(slots)).first(n), n);
                if (k.too_many()) {
                    std::vector<char> comes(r.where.size());
                    for (std::size_t i = 0; i < n; ++i) comes[std::size_t(outside[i])] = 1;
                    least = least_used(r, kind, 2 * n);
                    std::erase_if(least, [&](int i) { return comes[std::size_t(i)] != 0; });
                }
            }
            for (std::size_t i = 0, side = 0; i < n; side ^= 1) {
                std::size_t count = 0;
                for (; count < each && i + count < n; ++count) {
                    if (!r.absent || r.pinned[std::size_t(leaving(i + count))]) continue;
                    auto& record = r.pinned[std::size_t(leaving(i + count))];
                    if (!from.empty()) record = take_record(r, from);
                    else if (!k.too_many() && count) break; // The next round has the records of this one.
                    else if (!least.empty() && r.use[std::size_t(least.back())] < r.use[std::size_t(leaving(i + count))]) {
                        r.where[std::size_t(least.back())] = kOutside;
                        record = take_record(r, least);
                    } else continue;
                    // The stream keeps the order: out before the next one comes in.
                    check(hipMemcpyAsync(record, k.slots[std::size_t(slots[i + count])].data, k.record, hipMemcpyDeviceToHost, r.copies), "save an expert");
                }
                const auto now = std::span(std::as_const(outside)).subspan(i, count);
                copy_over(r, now, k.record, int(side), [&](std::size_t j) { return k.slots[std::size_t(slots[i + j])].data; });
                if (r.absent) for (const int index : now) if (r.pinned[std::size_t(index)]) from.push_back(index);
                i += count;
            }
            for (std::size_t i = 0; i < n; ++i) {
                auto& slot = k.slots[std::size_t(slots[i])];
                r.where[std::size_t(slot.index)] = r.home(slot.index);
                slot.index = outside[i];
                r.where[std::size_t(slot.index)] = reinterpret_cast<std::uint64_t>(slot.data);
            }
            offer(r, k);
            moved += n;
        }
        moved_ += moved;
        if (!moved) return;
        check(hipStreamSynchronize(r.copies), "move experts");
        r.lost = r.absent && std::ranges::find(r.where, kOutside) != r.where.end();
        upload_table(r);
        (void)hipStreamQuery(r.stream);
    }

    // ---- Checkpoints ----

    struct Checkpoint {
        std::size_t position = 0;
        std::unique_ptr<std::uint8_t[]> states; // Of all ranks.
    };
    std::size_t offset(std::size_t rank) const {
        std::size_t at = 0;
        for (std::size_t i = 0; i < rank; ++i) at += model_->ranks[i]->states.size();
        return at;
    }
    Checkpoint* find(std::size_t position) {
        const auto it = std::ranges::find(checkpoints_, position, &Checkpoint::position);
        return it == checkpoints_.end() ? nullptr : &*it;
    }
    Checkpoint* new_checkpoint(std::size_t position) {
        const auto most = rdna4::kv_prefix_max_checkpoints(model_->plan().checkpoint_slots);
        if (!most) return nullptr;
        if (checkpoints_.size() >= most) {
            // The earliest one often ends a system prompt, so it stays as long as there are others.
            auto victim = checkpoints_.begin();
            if (checkpoints_.size() > 2 && victim == std::ranges::min_element(checkpoints_, {}, &Checkpoint::position)) ++victim;
            for (auto& r : model_->ranks) store_snapshot(*r); // One may still be on its way there.
            spare_blobs_.push_back(std::move(victim->states));
            checkpoints_.erase(victim);
        }
        Checkpoint c;
        c.position = position;
        if (spare_blobs_.empty()) c.states = std::make_unique_for_overwrite<std::uint8_t[]>(std::max<Bytes>(1, model_->state_bytes()));
        else c.states = std::move(spare_blobs_.back()), spare_blobs_.pop_back();
        checkpoints_.push_back(std::move(c));
        return &checkpoints_.back();
    }
    void snapshot(Rank& r, std::size_t rank, Checkpoint& c) {
        if (!r.states.size()) return;
        store_snapshot(r);
        check(hipStreamSynchronize(r.stream), "sync before snapshot");
        check(hipMemcpyAsync(r.snapshot.get(), r.states.data(), r.states.size(), hipMemcpyDeviceToHost, r.stream), "save the states");
        check(hipStreamSynchronize(r.stream), "save the states");
        model_->workers->copy(c.states.get() + offset(rank), r.snapshot.get(), r.states.size());
        r.profile.mark(r.stream, "snapshot");
    }
    void store_snapshot(Rank& r) {
        if (!r.snapshot_to) return;
        r.snapshot_taken.wait();
        model_->workers->copy(std::exchange(r.snapshot_to, nullptr), r.snapshot.get(), r.states.size());
    }

    // ---- Statistics on stderr ----

    void report() {
        if (stats_ && prefilled_)
            std::fprintf(stderr, "[qwen35] prefill: %zu tokens, %.1f ms, %.1f tok/s, %zu experts copied over, %zu moved\n", prefilled_, prefill_ms_,
                         1000. * double(prefilled_) / prefill_ms_, streamed_, moved_);
        if (stats_ && decoded_)
            std::fprintf(stderr, "[qwen35] decode: %zu tokens, %.3f ms each, %.1f%% of %zu routes in VRAM, %zu experts read from the file\n", decoded_,
                         decode_ms_ / double(decoded_), routes_ ? 100. - 100. * double(cold_) / double(routes_) : 100., routes_, from_file_);
        for (auto& r : model_->ranks) r->profile.print(prefilled_ ? "[qwen35] prefill" : "[qwen35] decode");
        prefilled_ = decoded_ = cold_ = routes_ = moved_ = streamed_ = from_file_ = 0;
        prefill_ms_ = decode_ms_ = 0;
    }

    std::shared_ptr<Model> model_;
    std::uint32_t context_;
    const Config& c_;
    rdna4::PrefixLedger ledger_;
    std::size_t position_ = 0;
    std::vector<Checkpoint> checkpoints_;
    std::vector<std::unique_ptr<std::uint8_t[]>> spare_blobs_;

    Pinned<Best> best_host_;
    Pinned<float> logits_host_;
    Pinned<std::int32_t> list_;
    float gap_ = 0;
    std::vector<LogitCandidate> found_;
    Event sent_[2], received_[2], embedded_[2], copied_;

    bool stats_ = false, routed_ = false, chunk_promoted_ = false;
    std::size_t most_moves_ = 0;
    std::size_t prefilled_ = 0, decoded_ = 0, cold_ = 0, routes_ = 0, moved_ = 0, streamed_ = 0, from_file_ = 0;
    double prefill_ms_ = 0, decode_ms_ = 0;
};

class HybridBackend final : public rdna4::ModelBackend {
public:
    HybridBackend(Qwen35Plan plan, unsigned threads, std::shared_ptr<const rdna4::AutotuneConfig> autotune)
        : plan_(std::move(plan)), threads_(threads), autotune_(std::move(autotune)) {}
    std::size_t vocab() const override { return model_ ? std::size_t(model_->config().vocab) : 0; }
    void load(const rdna4::WeightIndex& index, const rdna4::ExecutionPlan&) override {
        if (model_) throw std::logic_error("backend already loaded");
        model_ = std::make_shared<Model>(plan_, threads_, index);
        if (autotune_) tune_prefill(*model_, *autotune_);
    }
    std::unique_ptr<rdna4::Session> create_session(std::uint32_t context) override {
        if (!model_ || !context || context > plan_.context || model_->busy)
            throw std::logic_error("one active session, within the loaded context, required");
        return std::make_unique<HybridSession>(model_, context);
    }
    int active_secondary() const override { return plan_.ranks.size() > 1 ? plan_.ranks[1].gpu : -1; }
    void describe_split(rdna4::PlacementPlan& out) const override { out.backend = plan_; }

private:
    Qwen35Plan plan_;
    unsigned threads_;
    std::shared_ptr<const rdna4::AutotuneConfig> autotune_;
    std::shared_ptr<Model> model_;
};
} // namespace
} // namespace q35

namespace rdna4 {
std::unique_ptr<ModelBackend> qwen35_backend(const InferenceOptions& options, const Qwen35Plan& plan) {
    if (plan.ranks.empty() || plan.ranks.size() > 2) throw std::invalid_argument("no placement for this model");
    return std::make_unique<q35::HybridBackend>(plan, options.threads, options.autotune);
}
} // namespace rdna4
