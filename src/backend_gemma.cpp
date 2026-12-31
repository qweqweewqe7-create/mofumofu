// Gemma 4 31B native backend (backends/gemma4): TP2 on two RDNA4 GPUs, or one GPU when the model fits it.
//
// --batch sets the prefill ubatch, with MOFU_G4_UBATCH and then 1024 as fallbacks.
// Single GPU (--secondary -1) is allowed when the engine's own VRAM estimate (weights + KV(ctx) + scratch) plus a
// 512 MiB margin fits the device's free VRAM; otherwise the load is rejected before any allocation.
#include "backend_common.hpp"
#include <rdna4/prefix_cache.hpp>
#include "../backends/gemma4/gemma4_engine.h"
#include "../backends/gemma4/model_config.hpp"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace rdna4::backend {
namespace {
constexpr double kGiB = double(1ull << 30);

class GemmaContext final : public Context {
public:
    std::unique_ptr<g4_engine_t, decltype(&g4_free)> gem{nullptr, g4_free};
    std::vector<Id> positions;
    GemmaPlan split;

    void describe_split(PlacementPlan& out) const override { out.backend = describe_gemma_split(path, split); }
    void clear(ResetMode) override {
        // KV is the only per-sequence state, so Kv and Full are the same operation.
        if (g4_kv_rm(gem.get(), 0, 0, -1) != 0) throw std::runtime_error("KV reset failed");
    }
    std::size_t rewind_prefix(std::size_t max_keep, std::size_t max_written) override {
        const auto swa_win = static_cast<std::size_t>(std::max(0, g4_swa_window(gem.get())));
        const auto swa_cap = static_cast<std::size_t>(std::max(0, g4_swa_kv_capacity(gem.get())));
        if (!swa_prefix_intact(max_keep, max_written, swa_win, swa_cap)) return 0;
        if (g4_kv_rm(gem.get(), 0, static_cast<int32_t>(max_keep), -1) != 0) return 0;
        return max_keep;
    }
    void forward(std::span<const Id> ids, unsigned pos, std::span<float> logits) override {
        while (!ids.empty()) {
            unsigned n = std::min<unsigned>(batch, unsigned(ids.size()));
            bool last = n == ids.size();
            std::iota(positions.begin(), positions.begin() + n, Id(pos));
            int rc = g4_forward(gem.get(), 0, ids.data(), positions.data(), n, last ? 1 : 0,
                                last ? logits.data() : nullptr);
            if (rc) throw std::runtime_error("Gemma forward failed: " + std::to_string(rc));
            pos += n;
            ids = ids.subspan(n);
        }
    }
};

unsigned ubatch_size() {
    const char* v = std::getenv("MOFU_G4_UBATCH");
    if (!v || !*v) return 1024;
    unsigned n = 0;
    auto [p, e] = std::from_chars(v, v + std::strlen(v), n);
    if (e != std::errc{} || *p || n < 1 || n > 4096) throw std::invalid_argument("MOFU_G4_UBATCH expects 1..4096");
    return n;
}

// Single GPU: the engine's estimate for one rank against the device's free VRAM. Throws (before any
// allocation) when it does not fit.
void check_single_gpu(const InferenceOptions& opt, const std::string& path) {
    g4::GGUFFile f;
    g4::Gemma4Config cfg;
    std::string err;
    if (!f.open(path, err) || !cfg.parse_from_gguf(f, err)) throw std::runtime_error("Gemma GGUF: " + err);
    const auto plan = g4::TPShardPlan::make(cfg, G4_PARALLEL_SINGLE);
    const auto b = g4::estimate_vram_budget(cfg, f, plan, int32_t(opt.context), G4_KV_SINGLE_V);
    size_t free = 0, total = 0;
    if (hipSetDevice(opt.primary) != hipSuccess || hipMemGetInfo(&free, &total) != hipSuccess)
        throw std::runtime_error("Gemma single-GPU: cannot query device " + std::to_string(opt.primary));
    const double need = b.total_gib(0) + 0.5, have = double(free) / kGiB;
    char msg[640];
    std::snprintf(msg, sizeof msg,
                  "Gemma 31B single-GPU: needs %.2f GiB (weights %.2f + KV %.2f at ctx %u + scratch %.2f + margin 0.50) "
                  "vs device %d free %.2f / %.2f GiB",
                  need, b.weights_gib[0], b.kv_global_gib[0] + b.kv_swa_gib[0], opt.context, b.scratch_gib[0],
                  opt.primary, have, double(total) / kGiB);
    if (need > have)
        throw std::invalid_argument(std::string(msg) + " (shortfall " + std::to_string(need - have).substr(0, 4) +
                                    " GiB). Pass --secondary ID for TP2, or use a smaller quantization");
    std::fprintf(stderr, "[mofu] %s: fits, loading on one GPU\n", msg);
}

// QAT checkpoints are all Q4_0: decode has a Q4_0 GEMV, but prefill leaves the K-quant F16X / FP8 paths for the
// Q8_1-X WMMA path. Say so instead of letting the slower prefill look like a regression.
void note_q4_0(const WeightIndex& w) {
    Bytes q4_0 = 0, matrices = 0;
    for (const auto& t : w.tensors) {
        if (t.dimensions.size() < 2) continue;
        matrices += t.bytes;
        if (t.type == 2) q4_0 += t.bytes;  // GGML_TYPE_Q4_0
    }
    if (matrices && q4_0 * 2 > matrices)
        std::fprintf(stderr, "[mofu] notice: %.0f%% of the weight matrices are Q4_0 (QAT checkpoint). Decode uses the "
                             "Q4_0 GEMV; prefill cannot use the K-quant F16X/FP8 paths and runs the Q8_1-X WMMA path, "
                             "so prefill is slower than for Q4_K_M files of the same model.\n",
                     100.0 * double(q4_0) / double(matrices));
}
} // namespace

GemmaPlan describe_gemma_split(const std::string& path, GemmaPlan p) {
    g4::GGUFFile file;
    g4::Gemma4Config config;
    std::string error;
    if (!file.open(path, error) || !config.parse_from_gguf(file, error))
        throw std::runtime_error("Gemma split metadata: " + error);
    auto tune = g4_default_tune_params();
    tune.ff0_blocks = p.ff0_blocks;
    tune.vocab0 = p.vocab0;
    tune.swa_kv0 = p.swa_kv0;
    tune.glb_kv0 = p.glb_kv0;
    const auto mode = p.mode == GemmaPlan::Tp2 ? G4_PARALLEL_TP2 : G4_PARALLEL_SINGLE;
    const auto rank = g4::TPShardPlan::make(config, mode, &tune).rank[0];
    p.ff0_blocks = rank.ff_count / 256;
    p.vocab0 = rank.vocab_count;
    p.swa_kv0 = rank.swa_kv_count;
    p.glb_kv0 = rank.glb_kv_count;
    return p;
}

std::shared_ptr<Context> load_gemma(const InferenceOptions& opt, const WeightIndex& w) {
    if (opt.placement != Placement::Frozen)
        throw std::invalid_argument("--placement applies to DeepSeek only");
    if (w.files.size() != 1) throw std::invalid_argument("Gemma 31B requires a single GGUF");
    auto s = std::make_shared<GemmaContext>();
    s->limit = opt.context;
    s->path = w.files.front().string();
    s->reset_mode = opt.reset_mode;
    note_q4_0(w);
    const bool single = opt.secondary < 0;
    s->split.mode = single ? GemmaPlan::Single : GemmaPlan::Tp2;
    if (single) check_single_gpu(opt, s->path);
    auto cfg = g4_default_params();
    cfg.dev_small = single ? opt.primary : opt.secondary;
    cfg.dev_large = opt.primary;
    cfg.parallel_mode = single ? G4_PARALLEL_SINGLE : G4_PARALLEL_TP2;
    cfg.max_ctx = int32_t(s->limit);
    cfg.max_batch = int32_t(s->batch = opt.explicit_batch ? opt.batch : ubatch_size());
    cfg.fast_kernels = 7;
    cfg.model_path = s->path.c_str();
    std::fprintf(stderr, "[mofu] gemma: %s, ctx=%u, ubatch=%u\n", single ? "single GPU" : "TP2", s->limit, s->batch);
    char err[2048]{};
    auto tune = g4_default_tune_params();
    tune.autotune = opt.autotune.get();
    s->gem.reset(g4_load_ex(&cfg, &tune, err, sizeof(err)));
    if (!s->gem) throw std::runtime_error(err);
    s->vocab = g4_vocab_size(s->gem.get());
    s->positions.resize(s->batch);
    return s;
}
} // namespace rdna4::backend
