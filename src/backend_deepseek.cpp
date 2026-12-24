// DeepSeek V4.1 Flash native backend (backends/deepseek41): primary dense GPU, optional second
// expert-lane GPU, CPU experts.
//
// Defaults follow the dedicated engine's production setup without the balanced precision tradeoffs:
// expert profile, fast decode, CPU-miss offload 4, expert warm-up, dynamic VRAM experts, explicit reserves,
// 14/12 CPU threads, batched prefill. Overrides (process environment, read once at load):
//   MOFU_DS_PROFILE=FILE|0     expert-profile.bin (0 = none); default <shard dir>\, then <parent>\expert-profile.bin
//   MOFU_DS_RESERVE_MB=A[,B]   VRAM reserve per GPU (default 1536 single, 1536,3072 dual)
//   MOFU_DS_PREFILL=N          tokens per prefill chunk, 1..4096 (overridden by --batch; <= --ctx)
//   MOFU_DS_PRESET=balanced    opt in to the Windows 1214 launcher's pruning and BF16 prefill settings
//   MOFU_DS_LANE_CHAIN=0|1     dual: pre-enqueue the expert lane once per token (default 1, off with --placement epoch)
//   MOFU_DS_FAST_DECODE=0|1, MOFU_DS_OFFLOAD_NOW=N, MOFU_DS_WARM=0|1, MOFU_DS_PLACEMENT_LAG=N (epoch, default 2)
//   MOFU_DS_RAM_TIER_GIB=N|auto, MOFU_DS_RAM_TIER_LOCK=off|minws|lock|large|auto   (Windows Tier-2.5 RAM experts)
//   MOFU_CPU_ISA=auto|scalar|avx2|avxvnni|avx512 (CPU expert kernels; read by the engine)
// Placement: frozen = no promotions (parity), async = production promotions, epoch = promotions published at token
// boundaries (same token history -> same placement). --reset-mode full restores the init-time placement.
#include "backend_common.hpp"
#include <rdna4/prefix_cache.hpp>
#include "../backends/deepseek41/engine.hpp"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace rdna4::backend {
namespace {
namespace fs = std::filesystem;

const char* env(const char* name) {
    const char* v = std::getenv(name);
    return v && *v ? v : nullptr;
}

long env_int(const char* name, long fallback, long lo, long hi) {
    const char* v = env(name);
    if (!v) return fallback;
    long n = 0;
    auto [p, e] = std::from_chars(v, v + std::strlen(v), n);
    if (e != std::errc{} || *p || n < lo || n > hi)
        throw std::invalid_argument(std::string(name) + " expects an integer in [" + std::to_string(lo) + ", " +
                                    std::to_string(hi) + "]");
    return n;
}

bool env_flag(const char* name, bool fallback) { return env_int(name, fallback ? 1 : 0, 0, 1) != 0; }

// <shard dir>\expert-profile.bin, then <shard dir>\..\expert-profile.bin.
std::string find_profile(const fs::path& shard_dir, const DeepSeekPlan* plan) {
    if (const char* v = env("MOFU_DS_PROFILE")) {
        if (std::strcmp(v, "0") == 0) return {};
        if (!fs::is_regular_file(v)) throw std::invalid_argument(std::string("MOFU_DS_PROFILE not found: ") + v);
        return fs::absolute(v).string();
    }
    if (plan) return plan->expert_profile.string();
    for (const fs::path& p : {shard_dir / "expert-profile.bin", shard_dir.parent_path() / "expert-profile.bin"}) {
        std::error_code ec;
        if (fs::is_regular_file(p, ec)) return fs::absolute(p).string();
    }
    return {};
}

std::vector<size_t> reserve_mb(bool dual, const DeepSeekPlan* plan) {
    std::vector<size_t> out = plan ? plan->reserve_mb :
        dual ? std::vector<size_t>{1536, 3072} : std::vector<size_t>{1536};
    if (const char* v = env("MOFU_DS_RESERVE_MB")) {
        std::string s = v;
        size_t index = 0;
        for (size_t a = 0; a <= s.size();) {
            size_t b = s.find(',', a);
            if (b == std::string::npos) b = s.size();
            size_t n = 0;
            auto [p, e] = std::from_chars(s.data() + a, s.data() + b, n);
            if (e != std::errc{} || p != s.data() + b || n > 16384)
                throw std::invalid_argument("MOFU_DS_RESERVE_MB expects MiB values, e.g. 1536,3072");
            if (index == out.size()) throw std::invalid_argument("MOFU_DS_RESERVE_MB: one value per GPU");
            out[index++] = n;
            a = b + 1;
        }
    }
    return out;
}

class DeepSeekContext final : public Context {
public:
    std::unique_ptr<dsv41::Dsv41Engine> ds;
    int chunk = 0;      // prefill tokens per prefill_batch call
    bool epoch = false;
    unsigned verify_width{};
    DeepSeekPlan split;
    StateCheckpointStore checkpoints{kv_prefix_max_checkpoints()};

    unsigned batch_verify_width() const override { return verify_width; }
    void describe_split(PlacementPlan& out) const override { out.backend = split; }

    unsigned verify_greedy(Id token, std::span<const Id> draft, Id& next) override {
        const auto eos = static_cast<Id>(ds->config().eos_token_id);
        draft = draft.first(std::find(draft.begin(), draft.end(), eos) - draft.begin());
        std::string error;
        if (token == eos) {
            std::vector<float> logits(vocab);
            if (!ds->forward_token(token, logits.data(), true, nullptr, &error))
                throw std::runtime_error("DeepSeek forward: " + error);
            next = static_cast<Id>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            return 0;
        }
        dsv41::VerifyResult result;
        if (!ds->verify_batch(token, draft, result, nullptr, &error))
            throw std::runtime_error("DeepSeek verify: " + error);
        next = result.next_bonus;
        return static_cast<unsigned>(result.accepted);
    }

    // Decode counters (summed over every decode token of the context's life), printed when it is destroyed.
    uint64_t tokens = 0, vram_hits = 0, cpu_evals = 0, lane_timeouts = 0, swaps = 0;

    ~DeepSeekContext() override {
        if (!ds) return;
        if (tokens)
            std::fprintf(stderr, "[mofu] deepseek decode: %llu tokens, VRAM expert hit %.1f%%, promotions/token %.2f, "
                                 "lane chain timeouts %llu\n",
                         static_cast<unsigned long long>(tokens),
                         vram_hits + cpu_evals ? 100.0 * double(vram_hits) / double(vram_hits + cpu_evals) : 0.0,
                         double(swaps) / double(tokens), static_cast<unsigned long long>(lane_timeouts));
        if (!epoch) return;
        const auto e = ds->epoch_stats();
        std::fprintf(stderr, "[mofu] token-epoch: %llu tokens, %llu waits, stall %.2f ms total (max %.2f ms), "
                             "reset restored %llu slots in %.1f ms\n",
                     static_cast<unsigned long long>(e.tokens), static_cast<unsigned long long>(e.waits), e.stall_ms,
                     e.max_stall_ms, static_cast<unsigned long long>(e.restored_slots), e.restore_ms);
    }

    void clear(ResetMode mode) override {
        checkpoints.clear();
        ds->reset(mode == ResetMode::Full ? dsv41::ResetScope::Full : dsv41::ResetScope::Kv);
    }
    std::size_t rewind_prefix(std::size_t max_keep, std::size_t) override {
        if (reset_mode == ResetMode::Full) return 0;
        const auto kept = ds->rewind(static_cast<int>(max_keep));
        if (kept > 0) {
            checkpoints.prune_after(static_cast<std::size_t>(kept));
            return static_cast<std::size_t>(kept);
        }
        const auto* saved = checkpoints.find_best(max_keep);
        if (!saved || !ds->restore_window(saved->blob, static_cast<int>(saved->pos))) return 0;
        const auto pos = saved->pos;
        checkpoints.prune_after(pos);
        return pos;
    }
    // Recent keys and values live in a ring that later tokens overwrite.
    bool needs_checkpoints() const override { return checkpoints.max_slots() && reset_mode != ResetMode::Full; }
    void save_checkpoint() override {
        auto blob = checkpoints.buffer(ds->window_bytes());
        ds->save_window(blob);
        checkpoints.save(static_cast<std::size_t>(ds->pos()), std::move(blob));
    }
    void forward(std::span<const Id> ids, unsigned, std::span<float> logits) override {
        std::string error;
        if (ids.size() > 1) {
            // Large prefill: routed experts once per chunk, dense / attention in tiles (WMMA, streamed experts).
            dsv41::BatchResult out;
            if (!ds->prefill_batch(ids, chunk, out, &error) || out.logits.size() != logits.size())
                throw std::runtime_error("DeepSeek prefill: " + error);
            std::copy(out.logits.begin(), out.logits.end(), logits.begin());
            return;
        }
        dsv41::StepProfile prof;
        if (!ds->forward_token(ids[0], logits.data(), true, &prof, &error))
            throw std::runtime_error("DeepSeek forward: " + error);
        ++tokens;
        vram_hits += uint64_t(prof.vram_exp_hits);
        cpu_evals += uint64_t(prof.cpu_exp_evals);
        lane_timeouts += uint64_t(prof.lane_chain_timeouts);
        swaps += uint64_t(prof.vram_swaps);
    }
};
} // namespace

std::shared_ptr<Context> load_deepseek(const InferenceOptions& opt, const WeightIndex& w,
                                      const DeepSeekPlan* plan, const CpuPlan* cpu) {
    auto s = std::make_shared<DeepSeekContext>();
    s->limit = opt.context;
    s->path = w.files.front().string();
    s->reset_mode = opt.reset_mode;
    const fs::path shard_dir = fs::absolute(w.files.front()).parent_path();
    if (w.files.size() > 1) {
        for (auto& e : fs::directory_iterator(shard_dir))
            if (e.path().extension() == ".gguf" && std::none_of(w.files.begin(), w.files.end(),
                [&](auto& path) { return fs::equivalent(path, e.path()); }))
                throw std::runtime_error("DeepSeek needs an isolated shard directory");
        s->path = shard_dir.string();
    }
    const bool dual = opt.secondary >= 0;
    dsv41::EngineOptions cfg;
    cfg.gpu_id = opt.primary;
    if (dual) {
        cfg.gpu_ids = {opt.primary, opt.secondary};
        cfg.dual_mode = dsv41::DualMode::Expert;
    }
    cfg.gpu_reserve_mb = reserve_mb(dual, plan);
    cfg.vram_reserve_mb = cfg.gpu_reserve_mb.front();
    cfg.cpu_threads = int(opt.threads);
    if (cpu) {
        using Isa = dsv41::CpuExpertIsa;
        constexpr Isa table[]{Isa::Scalar, Isa::Avx2, Isa::AvxVnni, Isa::Avx512};
        cfg.cpu_isa = table[unsigned(cpu->isa)];
        // This engine currently assigns worker affinity and spin policy in CpuPool.
    }
    cfg.max_context = int(s->limit);
    cfg.mmap_experts = true;
    cfg.expert_profile_path = find_profile(shard_dir, plan);
    cfg.fast_decode = env_flag("MOFU_DS_FAST_DECODE", plan ? plan->fast_decode : true);
    cfg.offload_now = int(env_int("MOFU_DS_OFFLOAD_NOW", plan ? plan->offload_now : 4, 0, 8));
    cfg.warm_experts = env_flag("MOFU_DS_WARM", plan ? plan->warm : true);
#ifdef _WIN32
    if (const char* preset = env("MOFU_DS_PRESET")) {
        if (std::strcmp(preset, "balanced") != 0)
            throw std::invalid_argument("MOFU_DS_PRESET expects balanced or an unset value");
        cfg.win_balanced_preset = true;
        std::fprintf(stderr, "[mofu] deepseek: balanced preset (CPU route pruning and BF16 prefill)\n");
    }
#endif
    if (const char* ts = env("MOFU_DS_TAIL_SKIP")) {
        char* end = nullptr;
        const float v = std::strtof(ts, &end);
        if (end == ts || *end || !std::isfinite(v) || v < 0.0f || v > 0.5f)
            throw std::invalid_argument("MOFU_DS_TAIL_SKIP expects a number in [0.0, 0.5]");
        cfg.tail_skip.ratio = v;
    }
    // Placement. Frozen: no promotions, so CPU/GPU expert placement (and the numerical path) never changes.
    cfg.vram_dynamic = opt.placement != Placement::Frozen && (!plan || plan->vram_dynamic);
    s->epoch = opt.placement == Placement::Epoch;
    cfg.placement_publish = s->epoch ? dsv41::PlacementPublish::TokenEpoch : dsv41::PlacementPublish::Async;
    cfg.placement_lag = int(env_int("MOFU_DS_PLACEMENT_LAG", 2, 1, 64));
    // The lane chain falls back to unchained lane work on a timeout, which also changes when lane uploads publish:
    // epoch placement needs it off. Its timeouts are recoverable (counted, not fatal) otherwise.
    cfg.lane_chain = dual && env_flag("MOFU_DS_LANE_CHAIN", plan ? plan->lane_chain : !s->epoch);
    if (s->epoch && cfg.lane_chain)
        std::fprintf(stderr, "[mofu] warning: MOFU_DS_LANE_CHAIN=1 with --placement epoch: a chain timeout can change "
                             "the placement between runs\n");
    // Batched prefill whenever the prompt has more than one token.
    const long def_chunk = plan ? plan->prefill_capacity : dual ? 4096 : 1024;
    const auto chunk = opt.explicit_batch ? opt.batch : env_int("MOFU_DS_PREFILL", def_chunk, 1, dsv41::kMaxPrefillLogical);
    s->chunk = int(std::min<long>(chunk, long(s->limit)));
    cfg.prefill_capacity = s->chunk;
    // Batch scratch as the dedicated engine sizes it for this prefill chunk (dsv41_parity / server): it is part of
    // the VRAM plan, so the expert placement (and the logits) match the dedicated engine's.
    cfg.batch_capacity = std::min<int>(s->chunk, dsv41::kMaxTokenBatch);
    if (plan) {
        cfg.ram_tier_bytes = plan->ram_tier_bytes;
        cfg.ram_tier_lock = static_cast<dsv41::RamTierLock>(plan->ram_tier_lock);
    }
    if (const char* v = env("MOFU_DS_RAM_TIER_GIB")) {
        if (std::strcmp(v, "auto") == 0) cfg.ram_tier_bytes.reset();
        else cfg.ram_tier_bytes = uint64_t(env_int("MOFU_DS_RAM_TIER_GIB", 0, 0, 1 << 20)) << 30;
    }
    if (const char* v = env("MOFU_DS_RAM_TIER_LOCK")) {
        const std::string m = v;
        using L = dsv41::RamTierLock;
        if (m == "off") cfg.ram_tier_lock = L::Off;
        else if (m == "minws") cfg.ram_tier_lock = L::MinWs;
        else if (m == "lock") cfg.ram_tier_lock = L::Lock;
        else if (m == "large") cfg.ram_tier_lock = L::LargePages;
        else if (m == "auto") cfg.ram_tier_lock = L::Auto;
        else throw std::invalid_argument("MOFU_DS_RAM_TIER_LOCK expects off, minws, lock, large or auto");
    }
    std::fprintf(stderr, "[mofu] deepseek: %s, threads=%d, reserve=%zu%s%s MiB, profile=%s, fast_decode=%d, "
                         "offload_now=%d, warm=%d, lane_chain=%d, prefill_chunk=%d, placement=%s%s\n",
                 dual ? "dual expert" : "single", cfg.cpu_threads, cfg.gpu_reserve_mb.front(),
                 cfg.gpu_reserve_mb.size() > 1 ? "," : "",
                 cfg.gpu_reserve_mb.size() > 1 ? std::to_string(cfg.gpu_reserve_mb[1]).c_str() : "",
                 cfg.expert_profile_path.empty() ? "none (uniform)" : cfg.expert_profile_path.c_str(),
                 cfg.fast_decode, cfg.offload_now, cfg.warm_experts, cfg.lane_chain, s->chunk,
                 opt.placement == Placement::Frozen ? "frozen" : s->epoch ? "epoch" : "async",
                 s->epoch ? (", lag " + std::to_string(cfg.placement_lag)).c_str() : "");
    s->batch = opt.batch;
    s->ds = std::make_unique<dsv41::Dsv41Engine>();
    std::string err;
    if (!s->ds->init(s->path, cfg, &err)) throw std::runtime_error("DeepSeek init: " + err);
    s->vocab = s->ds->config().vocab_size;
    if (s->ds->supports_batch()) s->verify_width = static_cast<unsigned>(cfg.batch_capacity);
    s->split.dual_mode = dual ? 1 : 0;
    s->split.reserve_mb = cfg.gpu_reserve_mb;
    s->split.ram_tier_bytes = cfg.ram_tier_bytes;
    return s;
}
} // namespace rdna4::backend
