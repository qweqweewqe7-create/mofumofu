#include "engine.hpp"
#include "gpu_kernels.hpp"
#include "gpu_wmma_experts.hpp"
#include "quant_types.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <future>
#include <string>
#include <numeric>
#include <limits>
#include <type_traits>

namespace dsv41 {
namespace {

constexpr int kRouteSlots = 16;
constexpr int kRouteTail = 2 * kRouteSlots;
constexpr int kResidentTokenTile = 128;
constexpr int kLaneWarmPerLayer = 3;

template <typename T>
T* row(T* base, int i, size_t stride) {
    return base + static_cast<size_t>(i) * stride;
}

#ifdef _WIN32
// DSV41_WIN_PREFILL_PACK (Windows prefill streaming, read once): order of the streamed experts before
// the streamer groups them. Route (default) = choose_streamed order (most routes first); Kind = Tier-2
// pinned experts first, then staged ones; Interleave = alternating stream_group-sized chunks of pinned
// and staged experts. Only the order changes; the set of streamed experts is the same.
enum class WinPrefillPack { Route, Kind, Interleave };

WinPrefillPack win_prefill_pack() {
    static const WinPrefillPack mode = [] {
        const char* env = std::getenv("DSV41_WIN_PREFILL_PACK");
        if (!env || env[0] == '\0') return WinPrefillPack::Route;
        std::string v(env);
        for (auto& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        WinPrefillPack m = WinPrefillPack::Route;
        if (v == "kind") m = WinPrefillPack::Kind;
        else if (v == "interleave") m = WinPrefillPack::Interleave;
        else if (v != "route")
            std::fprintf(stderr, "[Engine] DSV41_WIN_PREFILL_PACK=%s unknown, using route\n", env);
        if (m != WinPrefillPack::Route)
            std::fprintf(stderr, "[Engine] DSV41_WIN_PREFILL_PACK=%s\n", m == WinPrefillPack::Kind ? "kind" : "interleave");
        return m;
    }();
    return mode;
}

// DSV41_WIN_PREFILL_PINNED_COST=0|1 (Windows prefill streaming, read once, default 1): choose_streamed prices
// Tier-2 pinned experts at stream_gbps (direct DMA) and staged ones at DSV41_WIN_PREFILL_STAGED_GBPS
// (default 14, host memcpy into the pinned ring + H2D), and moves experts in decreasing CPU ms saved per
// streamed ms. 0 keeps the flat stream_gbps price and the route-count order.
struct WinPrefillCost {
    bool pinned_cost = true;
    double staged_gbps = 14.0;
};

const WinPrefillCost& win_prefill_cost() {
    static const WinPrefillCost cost = [] {
        WinPrefillCost c;
        const char* env = std::getenv("DSV41_WIN_PREFILL_PINNED_COST");
        if (env && env[0] != '\0') {
            if (std::strcmp(env, "1") == 0) c.pinned_cost = true;
            else if (std::strcmp(env, "0") == 0) c.pinned_cost = false;
            else
                std::fprintf(stderr, "[Engine] ignoring DSV41_WIN_PREFILL_PINNED_COST=%s (expected 0|1)\n", env);
        }
        if (const char* g = std::getenv("DSV41_WIN_PREFILL_STAGED_GBPS"); g && g[0] != '\0') {
            char* end = nullptr;
            const double v = std::strtod(g, &end);
            if (end != g && *end == '\0' && std::isfinite(v) && v > 0.0) {
                c.staged_gbps = v;
            } else {
                std::fprintf(stderr, "[Engine] ignoring DSV41_WIN_PREFILL_STAGED_GBPS=%s (expected a positive number)\n", g);
            }
        }
        if (c.pinned_cost)
            std::fprintf(stderr, "[Engine] DSV41_WIN_PREFILL_PINNED_COST=1 (staged_gbps=%.1f)\n", c.staged_gbps);
        return c;
    }();
    return cost;
}
#endif

// Expert lane prefill tile (tokens per WMMA pass on GPU 1). Windows: DSV41_WIN_LANE_ROWS (read once),
// clamped to [256, 4096] and rounded down to a multiple of 64; default 1024 on Windows, 512 elsewhere.
#ifdef _WIN32
constexpr int kDefaultLaneRows = 1024;
#else
constexpr int kDefaultLaneRows = 512;
#endif

int lane_rows() {
#ifdef _WIN32
    static const int rows = [] {
        const char* env = std::getenv("DSV41_WIN_LANE_ROWS");
        if (!env || env[0] == '\0') return kDefaultLaneRows;
        char* end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end == env || *end != '\0' || v <= 0) {
            std::fprintf(stderr, "[Engine] ignoring DSV41_WIN_LANE_ROWS=%s (expected a positive integer)\n", env);
            return kDefaultLaneRows;
        }
        const int r = static_cast<int>(std::clamp<long>(v, 256, 4096)) / 64 * 64;
        if (r != kDefaultLaneRows) std::fprintf(stderr, "[Engine] DSV41_WIN_LANE_ROWS=%d\n", r);
        return r;
    }();
    return rows;
#else
    return kDefaultLaneRows;
#endif
}

// Windows prefill A/B toggle: integer value of `name` in [lo, hi], else `fallback` (logged when it differs).
// Callers cache the result in a function-local static. Off Windows always `fallback`.
int win_pf_env(const char* name, int fallback, int lo, int hi) {
#ifdef _WIN32
    const char* env = std::getenv(name);
    if (!env || env[0] == '\0') return fallback;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v < lo || v > hi) {
        std::fprintf(stderr, "[Engine] ignoring %s=%s (expected %d..%d), using %d\n", name, env, lo, hi, fallback);
        return fallback;
    }
    if (v != fallback) std::fprintf(stderr, "[Engine] %s=%ld\n", name, v);
    return static_cast<int>(v);
#else
    (void)name;
    (void)lo;
    (void)hi;
    return fallback;
#endif
}

// DSV41_WIN_PF_POOL_ROWS=0|1 (default 1 on Windows): ratio-2 compressor pooling in one launch per tile
// instead of one launch per group (bit-identical, 6144 -> 24 launches on 4K prefill).
bool win_pf_pool_rows() {
#ifdef _WIN32
    static const bool on = win_pf_env("DSV41_WIN_PF_POOL_ROWS", 1, 0, 1) != 0;
#else
    static const bool on = false;
#endif
    return on;
}

// DSV41_WIN_PF_ROUTER=0|1|2|3 (default 3 on Windows): F32 router logits via gpu_prefill_router_wmma
// (1 = 3-term BF16 split WMMA, 2 = 4-term BF16 split WMMA, 3 = bit-exact FP32 multi-row tiled FMA);
// 0 = gpu_prefill_project.
int win_pf_router() {
#ifdef _WIN32
    static const int mode = win_pf_env("DSV41_WIN_PF_ROUTER", 3, 0, 3);
#else
    static const int mode = 0;
#endif
    return mode;
}

// DSV41_WIN_PF_IX_WMMA=0|1 (default 1 on Windows): BF16 Indexer ix_q_b projection via gpu_prefill_bf16_wmma.
bool win_pf_ix_wmma() {
#ifdef _WIN32
    static const bool on = win_pf_env("DSV41_WIN_PF_IX_WMMA", 1, 0, 1) != 0;
#else
    static const bool on = false;
#endif
    return on;
}

// DSV41_WIN_PF_HC_ROWS=1|2|4 (default 4 on Windows): tokens per block of the prefill mHC partials kernel.
int win_pf_hc_rows() {
#ifdef _WIN32
    static const int rows = [] {
        const int r = win_pf_env("DSV41_WIN_PF_HC_ROWS", 4, 1, 4);
        if (r == 3) {
            std::fprintf(stderr, "[Engine] ignoring DSV41_WIN_PF_HC_ROWS=3 (expected 1, 2 or 4), using 4\n");
            return 4;
        }
        return r;
    }();
#else
    static const int rows = 1;
#endif
    return rows;
}

// Phase-6A Windows prefill toggles (each read once; always 0 off Windows). Default 0 = 7dddb06 behavior, except
// the Phase-6B promoted bit-exact winners DSV41_WIN_PF_X_PIPE (default 2) and DSV41_WIN_PF_EXP_DIRECT_REDUCE
// (default 1); set them to 0 to restore the 7dddb06 paths.
// DSV41_WIN_PF_X_PIPE=0|1|2 (default 2 on Windows, measured 5,713 -> 5,637 ms / 4K prefill): b.x -> host_x
// D2H per 1 / 2 dense tiles on pf_x_copy_ right after each tile's router, instead of one copy after the tile
// loop (bit-identical).
int win_pf_x_pipe() {
#ifdef _WIN32
    static const int mode = win_pf_env("DSV41_WIN_PF_X_PIPE", 2, 0, 2);
#else
    static const int mode = 0;
#endif
    return mode;
}

// DSV41_WIN_PF_COMP_WMMA=0|1: BF16 compressor comp_kv / comp_gate projections via gpu_prefill_bf16_wmma
// (BF16 hi/lo split, not bitwise equal to gpu_prefill_project; falls back when unsupported).
bool win_pf_comp_wmma() {
#ifdef _WIN32
    static const bool on = win_pf_env("DSV41_WIN_PF_COMP_WMMA", 0, 0, 1) != 0;
#else
    static const bool on = false;
#endif
    return on;
}

// DSV41_WIN_PF_EXP_MCLASS=0|1|2: resident WMMA expert jobs launched per route-count class with 1 / 2 / 4
// token tiles (1 = gate/up only, 2 = gate/up and down); bit-identical.
int win_pf_exp_mclass() {
#ifdef _WIN32
    static const int mode = win_pf_env("DSV41_WIN_PF_EXP_MCLASS", 0, 0, 2);
#else
    static const int mode = 0;
#endif
    return mode;
}

// DSV41_WIN_PF_EXP_DIRECT_REDUCE=0|1 (default 1 on Windows, measured -10.5 ms / 4K prefill): resident WMMA
// expert reduce from a host-built per-token route table instead of the per-token binary search over the jobs;
// bit-identical.
bool win_pf_exp_direct_reduce() {
#ifdef _WIN32
    static const bool on = win_pf_env("DSV41_WIN_PF_EXP_DIRECT_REDUCE", 1, 0, 1) != 0;
#else
    static const bool on = false;
#endif
    return on;
}

// DSV41_WIN_PF_LANE_EARLY=0|1 (default 1 on Windows): the expert lane (GPU 1, WMMA resident, pipelined) starts
// each wmma_rows() pass as soon as those rows of host_x are copied, while GPU 0 still runs the later dense tiles;
// needs DSV41_WIN_PF_X_PIPE (2 is used when it is 0). Bit-identical.
bool win_pf_lane_early() {
#ifdef _WIN32
    static const bool on = win_pf_env("DSV41_WIN_PF_LANE_EARLY", 1, 0, 1) != 0;
#else
    static const bool on = false;
#endif
    return on;
}

// Phase-6B/9 DSV41_WIN_PF_ATTN_KV16=0|1|2 (default 1 on Windows; always 0 off Windows), WMMA prefill attention only
// (gpu_prefill_attention_kv16_supported), bit-identical: 1 = the window rows are staged once as BF16 in the
// b.window storage (uint16_t view, no extra VRAM), appending only each tile's new rows instead of re-copying
// [0, t0 + n) per tile; 2 = 1 + a BF16 shadow of the compressed KV (b.ckv16, one source at a time, converted
// incrementally and reused by the layers sharing that source; <= kCkv16MaxBytes of prefill workspace).
int win_pf_attn_kv16() {
#ifdef _WIN32
    static const int mode = win_pf_env("DSV41_WIN_PF_ATTN_KV16", 1, 0, 2);
#else
    static const int mode = 0;
#endif
    return mode;
}

constexpr size_t kCkv16MaxBytes = 16u << 20;

// Phase-8 DSV41_WIN_PF_X_TRANSPORT=0|1 (default 1 on Windows; always 0 off Windows): GPU 0 quantizes each dense tile's x rows to
// Q8_K right after the router (packed CPU BlockQ8K rows + route tail, plus its own Q8Rows) and copies only those
// packed rows to the host instead of FP32 b.x rows (6,528 instead of 20,608 bytes per row at hidden 5120). The CPU
// experts use the rows as they are and the lane unpacks them; nobody re-quantizes x. Bitwise equal to 0 (the three
// quantizations it replaces are the same Q8_K rows). Needs WMMA resident experts on every GPU and the AVX-512 CPU
// backend; otherwise the FP32 transport is used.
bool win_pf_x_transport() {
#ifdef _WIN32
    static const bool on = win_pf_env("DSV41_WIN_PF_X_TRANSPORT", 1, 0, 1) != 0;
#else
    static const bool on = false;
#endif
    return on;
}

#ifdef _WIN32
// DSV41_WIN_PF_LANE_Y_BF16=0|1 overrides balanced mode's BF16 D2H for the WMMA expert lane.
// The lane rounds the routed output to BF16 (RNE) and GPU 0's host merge widens it back.
bool win_pf_lane_y_bf16(bool balanced) {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_WIN_PF_LANE_Y_BF16");
        return v && *v ? win_pf_env("DSV41_WIN_PF_LANE_Y_BF16", 0, 0, 1) : -1;
    }();
    return mode < 0 ? balanced : mode != 0;
}
#endif

#ifdef _WIN32
// Phase-9 DSV41_WIN_PF_LAYER_BAL=0|1 (Windows, default 0): per-layer CPU / GPU 0 / GPU 1 critical-path table printed
// to stderr after each prefill chunk. Host walls are read around the existing waits; GPU columns split the existing
// PrefillTimings spans per layer (enabled for the chunk when set, as with --prefill-profile). No extra syncs.
bool win_pf_layer_bal() {
    static const bool on = win_pf_env("DSV41_WIN_PF_LAYER_BAL", 0, 0, 1) != 0;
    return on;
}

struct WinPfLayerBalRow {
    GgmlType wob_type = GgmlType::F32;
    double wall_ms = 0, route_sync_ms = 0, cpu_ms = 0, stream_wait_ms = 0, lane_wait_ms = 0;
    size_t gpu0_routes = 0, lane_routes = 0, cpu_routes = 0, cpu_experts = 0, stream_experts = 0;
};
#endif

// gpu_quantize_q8k_packed writes the CPU BlockQ8K layout; the CPU experts read the transported rows as BlockQ8K.
static_assert(sizeof(BlockQ8K) == static_cast<size_t>(kQ8KPackedBlockBytes) &&
                  offsetof(BlockQ8K, bsums) == static_cast<size_t>(kQ8KPackedBsumsOffset) &&
                  offsetof(BlockQ8K, d) == static_cast<size_t>(kQ8KPackedDOffset) && alignof(BlockQ8K) <= 64,
              "packed Q8_K transport layout must match BlockQ8K");

// Bytes per packed Q8_K transport row: hidden / 256 BlockQ8K blocks + the route tail, 64-byte multiple (BlockQ8K
// alignment of every row).
size_t q8_transport_row_bytes(size_t hidden) {
    return ((hidden / 256) * sizeof(BlockQ8K) + kRouteTail * sizeof(float) + 63) / 64 * 64;
}

// BF16 bits -> FP32 (exact).
inline float bf16_bits_to_f32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Flushes queued work on `stream` to WDDM without waiting (Windows); no-op elsewhere.
void win_pf_kick(hipStream_t stream) {
#ifdef _WIN32
    const hipError_t e = hipStreamQuery(stream);
    if (e != hipSuccess && e != hipErrorNotReady) DSV41_HIP_CHECK(e);
#else
    (void)stream;
#endif
}

// Host spin on a GPU event (same pattern as lane_wait / spin_sync_stream).
void spin_event(hipEvent_t ev) {
    while (true) {
        const hipError_t e = hipEventQuery(ev);
        if (e == hipSuccess) break;
        if (e != hipErrorNotReady) DSV41_HIP_CHECK(e);
        DSV41_CPU_PAUSE();
    }
}

} // namespace

class PrefillTimings {
public:
    explicit PrefillTimings(bool enabled) : enabled_(enabled) {}
    ~PrefillTimings() {
        for (const auto& span : spans_) {
            HipDeviceGuard guard(span.device, std::nothrow);
            if (guard.ok()) {
                if (span.begin) (void)hipEventDestroy(span.begin);
                if (span.end) (void)hipEventDestroy(span.end);
            }
        }
    }

    size_t begin(double* output, hipStream_t stream) {
        if (!enabled_) return 0;
        int device;
        DSV41_HIP_CHECK(hipGetDevice(&device));
        spans_.push_back({nullptr, nullptr, output, device});
        auto& span = spans_.back();
#ifdef _WIN32
        span.layer = layer_;
#endif
        DSV41_HIP_CHECK(hipEventCreate(&span.begin));
        DSV41_HIP_CHECK(hipEventCreate(&span.end));
        DSV41_HIP_CHECK(hipEventRecord(span.begin, stream));
        return spans_.size() - 1;
    }
    void end(size_t index, hipStream_t stream) {
        if (enabled_) DSV41_HIP_CHECK(hipEventRecord(spans_[index].end, stream));
    }
    void collect() {
        for (auto& span : spans_) {
            HipDeviceGuard guard(span.device);
            float elapsed;
            DSV41_HIP_CHECK(hipEventElapsedTime(&elapsed, span.begin, span.end));
            *span.output += elapsed;
#ifdef _WIN32
            span.ms = elapsed;
#endif
        }
    }
#ifdef _WIN32
    // DSV41_WIN_PF_LAYER_BAL: spans begun after set_layer(l) are tagged with l (the streamer dispatcher begins its
    // spans between start_streaming and finish of the same layer); after collect(), layer_ms() sums the existing
    // spans of one output and layer, so the per-layer split needs no extra events.
    void set_layer(int layer) { layer_ = layer; }
    double layer_ms(const double* output, int layer) const {
        double ms = 0.0;
        for (const auto& span : spans_) {
            if (span.output == output && span.layer == layer) ms += span.ms;
        }
        return ms;
    }
#endif
private:
    struct Span {
        hipEvent_t begin, end;
        double* output;
        int device;
#ifdef _WIN32
        int layer = -1;
        float ms = 0.0f;
#endif
    };
    bool enabled_;
    std::vector<Span> spans_;
#ifdef _WIN32
    int layer_ = -1;
#endif
};

namespace {

// DSV41_WIN_PF_CLOCK=1 probe points (the enum exists on every platform so the call sites compile to empty
// inline calls off Windows).
enum PfClockPart : int {
    PfcMhcPre, PfcWqA, PfcWkv, PfcNormRope, PfcWqB, PfcCompressor, PfcIndexer, PfcAttn, PfcWoA, PfcWoB,
    PfcMhcPost, PfcRouter, PfcShared, PfcPartCount
};

#ifdef _WIN32
constexpr const char* kPfClockNames[PfcPartCount] = {
    "mhc_pre", "wq_a", "wkv", "norm_rope", "wq_b", "compressor", "indexer", "attn", "wo_a", "wo_b",
    "mhc_post", "router", "shared"};

// DSV41_WIN_PF_CLOCK=1 (Windows large prefill, read once, default 0): wall_clock64() probe kernels on stream_
// before/after each dense part of 5 layers per chunk (the first ratio-2 compressor layer, so the pooling is
// measured, then the first 2 other layers whose wq_b is Q8_0, the first 2 whose wq_b is Q6_K, filled up from
// the earliest remaining layers). Read back once after the chunk's final sync and printed as [WinPfClock], to
// cross-check the hipEvent spans of PrefillTimings (dense_parts_ms).
bool win_pf_clock_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("DSV41_WIN_PF_CLOCK");
        const bool v = env && env[0] != '\0' && std::strcmp(env, "0") != 0;
        if (v) std::fprintf(stderr, "[Engine] DSV41_WIN_PF_CLOCK=1: wall_clock64 probes on 5 prefill layers/chunk\n");
        return v;
    }();
    return on;
}

class WinPfClock {
public:
    static constexpr int kLayers = 5;
    WinPfClock() = default;
    WinPfClock(const WinPfClock&) = delete;
    WinPfClock& operator=(const WinPfClock&) = delete;
    ~WinPfClock() {
        if (dev_) (void)hipFree(dev_);
    }

    // types[i] = wq_b type of layer first + i; pooled[i] != 0 when that layer runs the ratio-2 compressor
    // pooling. Clears the timestamp buffer on `stream`.
    void begin(const std::vector<GgmlType>& types, const std::vector<uint8_t>& pooled, int first, int tiles,
               hipStream_t stream) {
        const int count = static_cast<int>(types.size());
        auto chosen = [&](int l) { return std::find(layers_, layers_ + n_, l) != layers_ + n_; };
        for (int i = 0; i < count && i < static_cast<int>(pooled.size()); ++i) {
            if (pooled[i]) {
                layers_[n_++] = first + i;
                break;
            }
        }
        auto take = [&](GgmlType want) {
            for (int i = 0, got = 0; i < count && got < 2 && n_ < kLayers; ++i) {
                if (types[i] == want && !chosen(first + i)) {
                    layers_[n_++] = first + i;
                    ++got;
                }
            }
        };
        take(GgmlType::Q8_0);
        take(GgmlType::Q6_K);
        for (int i = 0; i < count && n_ < kLayers; ++i) {
            if (!chosen(first + i)) layers_[n_++] = first + i;
        }
        std::sort(layers_, layers_ + n_);
        tiles_ = std::max(tiles, 1);
        if (n_ == 0) return;
        const size_t bytes = values() * sizeof(uint64_t);
        void* mem = nullptr;
        DSV41_HIP_CHECK(hipMalloc(&mem, bytes));
        dev_ = static_cast<uint64_t*>(mem);
        DSV41_HIP_CHECK(hipMemsetAsync(dev_, 0, bytes, stream));
    }
    bool on() const { return dev_ != nullptr; }
    // Probe index of layer l, -1 when l is not probed.
    int sel(int l) const {
        if (!dev_) return -1;
        for (int s = 0; s < n_; ++s)
            if (layers_[s] == l) return s;
        return -1;
    }
    uint64_t* slot(int s, int tile, int part, int edge) const {
        return dev_ + ((static_cast<size_t>(s) * tiles_ + static_cast<size_t>(tile)) * PfcPartCount + part) * 2 + edge;
    }
    // After the chunk's final stream sync: copies the timestamps back once and prints per-layer us and the
    // estimated stage total (each layer priced by the probed layers with its wq_b type, else all probed).
    void report(const std::vector<GgmlType>& types, int first, int N, int device) const {
        if (!dev_) return;
        std::vector<uint64_t> ts(values());
        DSV41_HIP_CHECK(hipMemcpy(ts.data(), dev_, ts.size() * sizeof(uint64_t), hipMemcpyDeviceToHost));
        int khz_raw = 0;
        (void)hipDeviceGetAttribute(&khz_raw, hipDeviceAttributeWallClockRate, device);
        (void)hipGetLastError();
        const double khz = khz_raw > 0 ? static_cast<double>(khz_raw) : 100000.0;
        double us[kLayers][PfcPartCount] = {};
        for (int s = 0; s < n_; ++s) {
            for (int t = 0; t < tiles_; ++t) {
                for (int p = 0; p < PfcPartCount; ++p) {
                    const size_t i = ((static_cast<size_t>(s) * tiles_ + t) * PfcPartCount + p) * 2;
                    if (ts[i] != 0 && ts[i + 1] >= ts[i]) us[s][p] += static_cast<double>(ts[i + 1] - ts[i]) / khz * 1000.0;
                }
            }
        }
        std::printf("  [WinPfClock] chunk N=%d tiles=%d wall_clock_khz=%.0f (queried=%d), GPU us per layer:\n",
                    N, tiles_, khz, khz_raw);
        std::printf("  [WinPfClock] %-6s %-6s", "layer", "wq_b");
        for (const char* name : kPfClockNames) std::printf(" %10s", name);
        std::printf(" %10s\n", "sum");
        for (int s = 0; s < n_; ++s) {
            double sum = 0.0;
            std::printf("  [WinPfClock] L%-5d %-6s", layers_[s], ggml_type_name(types[layers_[s] - first]));
            for (int p = 0; p < PfcPartCount; ++p) {
                std::printf(" %10.1f", us[s][p]);
                sum += us[s][p];
            }
            std::printf(" %10.1f\n", sum);
        }
        double est_ms[PfcPartCount] = {};
        for (size_t i = 0; i < types.size(); ++i) {
            int same = 0;
            for (int s = 0; s < n_; ++s) same += types[layers_[s] - first] == types[i];
            for (int p = 0; p < PfcPartCount; ++p) {
                double acc = 0.0;
                for (int s = 0; s < n_; ++s) {
                    if (!same || types[layers_[s] - first] == types[i]) acc += us[s][p];
                }
                est_ms[p] += acc / (same ? same : n_) / 1000.0;
            }
        }
        double est_sum = 0.0;
        std::printf("  [WinPfClock] est%-3zu %-6s", types.size(), "ms");
        for (const double v : est_ms) {
            std::printf(" %10.2f", v);
            est_sum += v;
        }
        std::printf(" %10.2f\n", est_sum);
        std::fflush(stdout);
    }

private:
    size_t values() const { return static_cast<size_t>(n_) * tiles_ * PfcPartCount * 2; }
    int layers_[kLayers] = {-1, -1, -1, -1, -1};
    int n_ = 0;
    int tiles_ = 1;
    uint64_t* dev_ = nullptr;
};
#endif

} // namespace

struct Dsv41Engine::PrefillRoutes {
    struct Token {
        std::array<int32_t, kRouteSlots> ids;
        std::array<float, kRouteSlots> weights;
        std::array<uint8_t, kRouteSlots> tier;
    };
    std::span<Token> token;
};

struct Dsv41Engine::PrefillChunk {
    int base;
    int active_k;
    std::span<const int32_t> ids;
    bool logits;
    EngramCache engram;
    std::vector<PrefillRoutes::Token> routes;
};

size_t Dsv41Engine::GpuStage::stream_group_bytes() const {
    size_t largest = 0;
    for (const auto& l : engine_.exp_layout_)
        largest = std::max(largest, (l.gate_bytes + l.up_bytes + l.down_bytes + 255) / 256 * 256);
    return largest * static_cast<size_t>(std::max(1, engine_.opts_.stream_group));
}

bool Dsv41Engine::GpuStage::wmma_layer(int layer) const {
    const auto& cfg = engine_.cfg_;
    const auto& l = engine_.exp_layout_[layer];
    const int D = static_cast<int>(cfg.hidden_size), FF = static_cast<int>(cfg.moe_intermediate_size);
    return l.gate_type == l.up_type && gpu_wmma_expert_supported(l.gate_type, FF, D) &&
           gpu_wmma_expert_supported(l.down_type, D, FF);
}

int Dsv41Engine::GpuStage::wmma_rows() const {
    // The lane copies x per pass, so it keeps a small tile (workspace limit); GPU 0 takes the whole chunk.
    const int cap = engine_.opts_.prefill_capacity;
    return lane ? std::min(cap, lane_rows()) : cap;
}

size_t Dsv41Engine::GpuStage::wmma_host_span() const {
    const auto& cfg = engine_.cfg_;
    const size_t routes = static_cast<size_t>(wmma_rows()) * cfg.num_experts_per_tok;
    size_t bytes = cfg.n_routed_experts * sizeof(WmmaExpertJob) + routes * (sizeof(int32_t) + sizeof(float));
    // Layout after the route weights (enqueue_wmma_pass): [job class indices][token counts][token routes].
    if (win_pf_exp_mclass() > 0) bytes += cfg.n_routed_experts * sizeof(int32_t);
    if (win_pf_exp_direct_reduce()) bytes += (static_cast<size_t>(wmma_rows()) + routes) * sizeof(int32_t);
    return (bytes + 255) / 256 * 256;
}

size_t Dsv41Engine::GpuStage::prefill_scratch(bool allocate) {
    if (!engine_.large_prefill_enabled()) return 0;
    const auto& cfg = engine_.cfg_;
    const size_t cap = engine_.opts_.prefill_capacity;
    const size_t ts = static_cast<size_t>(engine_.prefill_tile());
    const size_t tile = std::min<size_t>(cap, kResidentTokenTile);
    const size_t routes = tile * cfg.num_experts_per_tok;
    const size_t D = cfg.hidden_size, H = cfg.hc_mult, FF = cfg.moe_intermediate_size;
    const size_t dh = cfg.head_dim, win = cfg.sliding_window, qdim = cfg.num_attention_heads * dh;
    const size_t eg = static_cast<size_t>(cfg.engram.cols_per_layer()) * cfg.engram.head_dim;
    const size_t xs = D + kRouteTail;
    const auto& opts = engine_.opts_;
    const size_t routes_all = cap * cfg.num_experts_per_tok;
    bool all_wmma = true;
    for (int l = 0; l < static_cast<int>(engine_.exp_layout_.size()); ++l) all_wmma = all_wmma && wmma_layer(l);
    wmma_resident_ = opts.prefill_wmma > 0 && all_wmma;
    const bool stream = !lane && opts.prefill_stream && (opts.mmap_experts || !opts.lazy_experts) &&
                        D % 256 == 0 && FF % 256 == 0;
    // Q8_K x / h rows: the whole chunk on GPU 0, wmma_rows() on the lane.
    const bool q8 = stream || wmma_resident_;
    const size_t wr = static_cast<size_t>(wmma_rows());
    const size_t x_rows = lane ? (wmma_resident_ ? 2 * wr : tile) : cap;   // lane WMMA: two pass slots
    const size_t job_sets = lane && wmma_resident_ ? 2 : 1;
    // The lane workspace grows linearly with wr (two x / y pass slots, jobs / routes, Q8_K x / h, down_y):
    // 128 MiB per started 512 rows keeps the default (wr <= 512) limit unchanged and gives
    // DSV41_WIN_LANE_ROWS=1024 / 2048 / 4096 the same headroom per row.
    const size_t lane_limit = std::max<size_t>(1, (wr + kDefaultLaneRows - 1) / kDefaultLaneRows) * 128 * kMiB;
    const size_t limit = lane ? lane_limit : 2048 * kMiB;
#ifdef _WIN32
    if (stream) (void)win_prefill_cost();  // log the streaming cost model choice at init
#endif
    const size_t ring_group = stream ? stream_group_bytes() : 0;
    if (stream && (ring_group > limit / opts.stream_device_slots ||
                   ring_group > std::numeric_limits<size_t>::max() / opts.stream_host_slots))
        throw std::runtime_error("Prefill stream ring exceeds the workspace limit");
    // DSV41_WIN_PF_ATTN_KV16=2 (GPU 0, WMMA attention): rows of the BF16 compressed-KV shadow = the largest
    // d_ckv_ capacity (kv_and_scratch) of this stage's sources; 0 (nothing bound) otherwise or past the cap.
    size_t ckv16_rows = 0;
    if (!lane && win_pf_attn_kv16() == 2 && dh % 4 == 0 &&
        gpu_prefill_attention_kv16_supported(static_cast<int>(cfg.num_attention_heads), static_cast<int>(dh),
                                             static_cast<int>(cfg.qk_rope_head_dim), opts.prefill_wmma > 0)) {
        const size_t max_ctx = static_cast<size_t>(opts.max_context);
        for (int l = first_layer; l < end_layer; ++l) {
            const int source = cfg.topo[l].kv_src_idx;
            if (source < 0) continue;
            const size_t ratio = cfg.topo[cfg.kv_source_layer_ids[static_cast<size_t>(source)]].compress_ratio;
            if (ratio) ckv16_rows = std::max(ckv16_rows, (max_ctx + ratio - 1) / ratio + 2);
        }
        if (ckv16_rows * dh * sizeof(uint16_t) > kCkv16MaxBytes) {
            if (allocate) {
                std::fprintf(stderr, "[Engine] DSV41_WIN_PF_ATTN_KV16=2: compressed-KV shadow %.1f MiB exceeds "
                                     "%.0f MiB, using mode 1 (window only)\n",
                             static_cast<double>(ckv16_rows * dh * sizeof(uint16_t)) / kMiB,
                             static_cast<double>(kCkv16MaxBytes) / kMiB);
            }
            ckv16_rows = 0;
        }
    }
    auto& b = prefill_;
    auto layout = [&] {
        size_t offset = 0;
        auto bind = [&](auto*& ptr, size_t count) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            offset = (offset + 255) / 256 * 256;
            if (b.storage.data()) ptr = reinterpret_cast<T*>(b.storage.as<uint8_t>() + offset);
            offset += count * sizeof(T);
        };
        bind(b.x, x_rows * xs);
        bind(b.y, x_rows * D);
        if (!wmma_resident_) {
            bind(b.tiles, routes);
            bind(b.gather, routes);
            bind(b.ranks, routes);
            bind(b.weights, routes);
            bind(b.expert_x, routes * D);
            bind(b.expert_g, routes * FF);
            bind(b.expert_u, routes * FF);
            bind(b.expert_act, routes * FF);
            bind(b.expert_y, routes * D);
        } else {
            bind(b.wmma_jobs, job_sets * cfg.n_routed_experts);
            bind(b.wmma_tokens, job_sets * wr * cfg.num_experts_per_tok);
            bind(b.wmma_weights, job_sets * wr * cfg.num_experts_per_tok);
            // Windows A/B only (a few KiB; nothing is bound with the toggles off).
            if (win_pf_exp_mclass() > 0) bind(b.wmma_job_idx, job_sets * cfg.n_routed_experts);
            if (win_pf_exp_direct_reduce()) {
                bind(b.wmma_tok_cnt, job_sets * wr);
                bind(b.wmma_tok_idx, job_sets * wr * cfg.num_experts_per_tok);
            }
        }
        if (q8) {
            bind(b.stream_xq, wr * D);
            bind(b.stream_xd, wr * D / 256);
            bind(b.stream_xs, wr * D / 16);
            bind(b.stream_h, wr * FF);
            bind(b.stream_hq, wr * FF);
            bind(b.stream_hd, wr * FF / 256);
            bind(b.stream_hs, wr * FF / 16);
            if (lane) bind(b.down_y, wr * D);
        }
        if (lane) return offset;

        // Logical chunk (cap tokens): state that crosses tiles or the routed-expert step.
        bind(b.h0, cap * H * D);
        bind(b.pre0, cap * H);
        bind(b.pre1, cap * H);
        bind(b.post, cap * H);
        bind(b.comb, cap * H * H);
        bind(b.kv, cap * dh);
        bind(b.routed, cap * D);
        bind(b.key, cfg.kv_source_layer_ids.size() * cap * dh);
        bind(b.gate, cfg.kv_source_layer_ids.size() * cap * dh);
        bind(b.window, (win - 1 + cap) * dh);
        bind(b.window_commit, static_cast<size_t>(cfg.num_hidden_layers) * std::min(win, cap) * dh);
        // Layers that share an Indexer reuse the selection of its owner layer.
        bind(b.topk, cap * cfg.index_topk);
        bind(b.blocks, cap * cfg.candidate_topk_blocks);
        bind(b.best, cap);
        // Dense / attention tile (ts tokens).
        bind(b.router_scores, ts * cfg.n_routed_experts);
        bind(b.index_q, ts * cfg.index_n_heads * cfg.index_head_dim);
        bind(b.index_w, ts * cfg.index_n_heads);
        bind(b.index_scores, ts * kIndexerScoreFloats);
        bind(b.latent, ts * dh);
        bind(b.hc_scratch, gpu_hc_fused_supported(H, D)
                               ? ts * gpu_hc_fused_scratch_bytes(D) / sizeof(float) : 0);
        bind(b.q_low, ts * cfg.q_lora_rank);
        bind(b.q, ts * qdim);
        bind(b.attn, ts * qdim);
        // GPU 0's per-route down outputs reuse the q / attn tiles (contiguous): the expert kernels on
        // stream_aux_ start after the layer's dense tiles and the next layer's tiles wait for them.
        if (q8) {
            if (2 * ts * qdim >= wr * D) {
                if (b.storage.data()) b.down_y = b.q;
            } else {
                bind(b.down_y, wr * D);
            }
        }
        bind(b.oa, ts * cfg.o_groups * cfg.o_lora_rank);
        bind(b.engram, ts * eg);
        bind(b.engram_kv, eg ? ts * (H + 1) * D : 0);
        bind(b.shared_g, ts * FF);
        bind(b.shared_u, ts * FF);
        bind(b.shared_act, ts * FF);
        if (q8) bind(b.stream_y, cap * D);
        if (stream) {
            bind(b.stream_ring, ring_group * opts.stream_device_slots);
            bind(b.stream_jobs, cfg.n_routed_experts);
            bind(b.stream_tokens, routes_all);
            bind(b.stream_weights, routes_all);
        }
        // Last, so the other buffers keep their offsets; not bound at all unless DSV41_WIN_PF_ATTN_KV16=2.
        if (ckv16_rows) bind(b.ckv16, ckv16_rows * dh);
        return offset;
    };
    const size_t bytes = (layout() + 65535) / 65536 * 65536;
    if (bytes > limit) throw std::runtime_error("Prefill workspace exceeds the device limit");
    if (allocate) {
        b.storage.alloc(bytes);
        layout();
        if (!lane) {
            b.ckv16_rows = b.ckv16 ? static_cast<int>(ckv16_rows) : 0;
            if (b.ckv16) {
                std::fprintf(stderr, "[Engine] GPU %d: DSV41_WIN_PF_ATTN_KV16=2 compressed-KV BF16 shadow %d rows "
                                     "(%.2f MiB of the prefill workspace)\n", info.device_id, b.ckv16_rows,
                             static_cast<double>(ckv16_rows * dh * sizeof(uint16_t)) / kMiB);
            }
            if (b.hc_scratch && gpu_hc_fused_supported(H, D)) {
                DSV41_HIP_CHECK(hipMemsetAsync(b.hc_scratch, 0, ts * gpu_hc_fused_scratch_bytes(D), stream_));
                // Cache initialization can write the overlapping storage from the default stream.
                DSV41_HIP_CHECK(hipStreamSynchronize(stream_));
            }
            b.host_eg.assign(cfg.engram.layers.size() * cap * eg, 0.0f);
            b.host_selected.alloc(cap * sizeof(int));
        }
        size_t io_bytes = cap * (lane ? D : xs + D) * sizeof(float);
        const bool warm_lane = lane && opts.vram_dynamic && opts.max_vram_experts != 0 && opts.dyn_lane_swaps > 0 &&
                               (opts.prefill_wmma || opts.prefill_stream) && (opts.mmap_experts || !opts.lazy_experts);
        if (prefill_borrows_enabled() || warm_lane) {
            const size_t max_expert = stream_group_bytes() / std::max(1, opts.stream_group);
            if (warm_lane) {
                b.warm_host.alloc(std::min(kLaneWarmPerLayer, opts.dyn_lane_swaps) * max_expert, hipHostMallocPortable);
                DSV41_HIP_CHECK(hipEventCreateWithFlags(&prefill_warm_done_, hipEventDisableTiming));
            } else {
                io_bytes = std::max(io_bytes, 2 * max_expert);
            }
        }
        b.host_io.alloc(io_bytes, engine_.expert_mode_ ? hipHostMallocPortable : hipHostMallocDefault);
        // Each tile / pass queues an asynchronous copy from a distinct descriptor span.
        if (wmma_resident_) {
            b.wmma_host.alloc((cap + wr - 1) / wr * wmma_host_span());
        } else {
            b.host_experts.alloc(cap * cfg.num_experts_per_tok *
                                 (sizeof(IqExpertTile) + 2 * sizeof(int32_t) + sizeof(float)));
        }
        if (lane && wmma_resident_ && allocate && !lane_in_) {
            DSV41_HIP_CHECK(hipStreamCreateWithFlags(&lane_in_, hipStreamNonBlocking));
            DSV41_HIP_CHECK(hipStreamCreateWithFlags(&lane_out_, hipStreamNonBlocking));
            for (int s = 0; s < 2; ++s) {
                for (auto* ev : {&lane_ev_in_[s], &lane_ev_done_[s], &lane_ev_out_[s]})
                    DSV41_HIP_CHECK(hipEventCreateWithFlags(ev, hipEventDisableTiming));
            }
        }
        if (q8 && !lane && !stream_aux_) {
            DSV41_HIP_CHECK(hipStreamCreateWithFlags(&stream_aux_, hipStreamNonBlocking));
            DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev_aux_start_, hipEventDisableTiming));
            DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev_aux_done_, hipEventDisableTiming));
        }
        // DSV41_WIN_PF_X_PIPE / DSV41_WIN_PF_LANE_EARLY: the copy stream / events are set up by the first
        // run_prefill (ensure_pf_x_pipe), after load_vram_hot_experts, so they cost no expert-cache slot.
        if (stream) {
            b.stream_host.alloc(cfg.n_routed_experts * sizeof(WmmaExpertJob) + routes_all * 2 * sizeof(int32_t),
                                hipHostMallocPortable);
            PrefillStreamer::Config config;
            config.device = info.device_id;
            config.group_bytes = ring_group;
            config.host_slots = opts.stream_host_slots;
            config.device_slots = opts.stream_device_slots;
            config.group = opts.stream_group;
            config.copy_threads = opts.stream_copy_threads;
            streamer_ = std::make_unique<PrefillStreamer>();
            streamer_->init(config, b.stream_ring, stream_aux_);
        }
    }
    return bytes;
}

// DSV41_WIN_PF_X_PIPE / DSV41_WIN_PF_LANE_EARLY (GPU 0): one ready event per dense tile and one batch event
// per lane pass of a full chunk; the copies go on pf_stream_ (Tier-2 DMA / prefetch stream, idle during
// prefill) when it exists, else on a stream created here. Called from run_prefill, i.e. after the expert
// cache is allocated (a new queue reserves some VRAM on WDDM). No-op once set up or with both toggles off.
void Dsv41Engine::GpuStage::ensure_pf_x_pipe() {
    if (lane || pf_x_copy_ || !(win_pf_x_pipe() > 0 || win_pf_lane_early())) return;
    const size_t cap = engine_.opts_.prefill_capacity;
    const size_t ts = static_cast<size_t>(std::max(1, engine_.prefill_tile()));
    const size_t lr = std::max<size_t>(1, std::min<size_t>(cap, static_cast<size_t>(lane_rows())));
    DSV41_HIP_CHECK(hipEventCreateWithFlags(&pf_x_done_, hipEventDisableTiming));
    pf_x_ready_.assign((cap + ts - 1) / ts, nullptr);
    pf_x_batch_done_.assign((cap + lr - 1) / lr, nullptr);
    for (auto& ev : pf_x_ready_) DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    for (auto& ev : pf_x_batch_done_) DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    if (pf_stream_) {
        pf_x_copy_ = pf_stream_;
        pf_x_copy_owned_ = false;
    } else {
        DSV41_HIP_CHECK(hipStreamCreateWithFlags(&pf_x_copy_, hipStreamNonBlocking));
        pf_x_copy_owned_ = true;
    }
    std::fprintf(stderr, "[Engine] GPU %d: prefill b.x D2H pipe on %s (%zu tile / %zu pass events)\n",
                 info.device_id, pf_x_copy_owned_ ? "a new copy stream" : "pf_stream_", pf_x_ready_.size(),
                 pf_x_batch_done_.size());
}

bool Dsv41Engine::GpuStage::prefill_borrows_enabled() const {
    const auto& opts = engine_.opts_;
    return !lane && engine_.large_prefill_enabled() && opts.vram_dynamic && opts.max_vram_experts != 0 &&
           opts.dyn_max_swaps != 0 &&
           (opts.prefill_wmma || opts.prefill_stream) && (opts.mmap_experts || !opts.lazy_experts);
}

void Dsv41Engine::GpuStage::borrow_prefill_slots() {
    if (prefill_lease_ || prefill_slots_.empty()) return;
    // All cache readers (including the auxiliary stream) and uploads must finish before the
    // workspace can write these addresses. GPU 0 publishes its uploads on the compute stream.
    spin_sync_stream();
    if (stream_aux_) DSV41_HIP_CHECK(hipStreamSynchronize(stream_aux_));
    for (const auto& entry : prefill_slots_) {
        if (dyn_slots_.owner(entry.second) < ExpertSlots::kEmpty)
            throw std::logic_error("Prefill workspace slot is still in use");
    }
    const size_t experts = engine_.cfg_.n_routed_experts;
    for (const auto& [layer, slot] : prefill_slots_)
        dyn_slots_.borrow(slot, vram_exp_ptr_.data() + layer * experts);
    num_vram_experts_ -= prefill_slots_.size();
    prefill_lease_ = true;
    // Overlay storage held quantized weights. Reinitialize the mHC reduction counters on the
    // stream that will use them, before any tile can read them.
    if (prefill_.hc_scratch && gpu_hc_fused_supported(engine_.cfg_.hc_mult, engine_.cfg_.hidden_size)) {
        const size_t bytes = engine_.prefill_tile() * gpu_hc_fused_scratch_bytes(engine_.cfg_.hidden_size);
        DSV41_HIP_CHECK(hipMemsetAsync(prefill_.hc_scratch, 0, bytes, stream_));
    }
}

void Dsv41Engine::GpuStage::return_prefill_slots() {
    if (!prefill_lease_) return;
    for (const auto& entry : prefill_slots_) {
        if (dyn_slots_.give_back(entry.second)) ++num_vram_experts_;
    }
    prefill_lease_ = false;
}

std::vector<double> Dsv41Engine::GpuStage::prefill_scores(int layer, const PrefillRoutes& routes,
                                                         int tokens, int active_k) const {
    const size_t E = engine_.cfg_.n_routed_experts;
    const auto& score = engine_.dyn_score_;
    const double decay = engine_.opts_.dyn_decay;
    const double old_scale = std::pow(decay, tokens) / engine_.dyn_inc_;
    std::vector<double> estimate(E);
    for (size_t e = 0; e < E; ++e) estimate[e] = score[layer * E + e] * old_scale;
    double inc = 1.0;
    for (int t = tokens - 1; t >= 0; --t) {
        const auto& route = routes.token[t];
        for (int r = 0; r < active_k; ++r) estimate[route.ids[r]] += inc;
        inc *= decay;
    }
    return estimate;
}

std::vector<std::pair<int, uint32_t>>
Dsv41Engine::GpuStage::plan_prefill_warm(int layer, std::span<const double> score, bool workspace) const {
    const size_t base = layer * score.size();
    std::vector<int> victims;
    for (int s = dyn_slots_.begin(layer); s < dyn_slots_.end(layer); ++s) {
        const int32_t owner = dyn_slots_.owner(s);
        if (workspace ? owner == ExpertSlots::kEmpty && dyn_slot_chunk_[s] == -1 : owner >= ExpertSlots::kEmpty)
            victims.push_back(s);
    }
    if (victims.empty()) return {};
    auto value = [&](int s) {
        const int32_t owner = dyn_slots_.owner(s);
        return owner >= 0 ? score[owner] : 0.0;
    };
    std::stable_sort(victims.begin(), victims.end(), [&](int a, int b) { return value(a) < value(b); });
    std::vector<uint32_t> ranked(score.size());
    std::iota(ranked.begin(), ranked.end(), 0u);
    std::stable_sort(ranked.begin(), ranked.end(), [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
    const size_t limit = workspace ? victims.size()
                                   : std::min(victims.size(), static_cast<size_t>(std::min(kLaneWarmPerLayer, dyn_max_requests_)));
    std::vector<std::pair<int, uint32_t>> plan;
    for (const uint32_t e : ranked) {
        if (plan.size() == limit || !(score[e] > engine_.opts_.dyn_margin * value(victims[plan.size()]))) break;
        const size_t gi = base + e;
        if (workspace ? vram_exp_ptr_[gi] != nullptr : engine_.resident_anywhere(gi)) continue;
        plan.emplace_back(victims[plan.size()], e);
    }
    return plan;
}

void Dsv41Engine::GpuStage::upload_prefill_expert(int layer, int slot, uint32_t expert, const uint8_t* host,
                                                  size_t bytes) {
    const size_t base = static_cast<size_t>(layer) * engine_.cfg_.n_routed_experts;
    const int32_t prev = dyn_slots_.owner(slot);
    if (prev >= 0) vram_exp_ptr_[base + prev] = nullptr;
    auto* dst = dyn_slot_ptr_[slot];
    DSV41_HIP_CHECK(hipMemcpyAsync(dst, host, bytes, hipMemcpyHostToDevice, stream_));
    engine_.drop_from_other_tiers(base + expert, this);
    dyn_slots_.set_owner(slot, static_cast<int32_t>(expert));
    vram_exp_ptr_[base + expert] = dst;
}

size_t Dsv41Engine::GpuStage::warm_prefill_workspace() {
    if (!dyn_ || prefill_slots_.empty()) return 0;
    const size_t E = engine_.cfg_.n_routed_experts;
    const auto& scores = engine_.dyn_score_;
    const bool direct = !engine_.pf_host_regs_.empty() && engine_.opts_.stream_direct;
    auto* host = prefill_.host_io.as<uint8_t>();
    const size_t stage_bytes = prefill_.host_io.bytes() / 2;
    size_t staged_bytes = 0, warmed = 0;
    int buffer = 0;
    std::vector<double> score(E);
    for (int l = first_layer; l < end_layer; ++l) {
        std::copy_n(scores.data() + l * E, E, score.begin());
        const auto& layout = engine_.exp_layout_[l];
        const size_t bytes = layout.gate_bytes + layout.up_bytes + layout.down_bytes;
        const size_t base = static_cast<size_t>(l) * E;
        for (const auto& [slot, expert] : plan_prefill_warm(l, score, true)) {
            if (direct) {
                const uint8_t* src[3];
                size_t nb[3];
                if (engine_.cpu_experts_->expert_host_ptrs(static_cast<uint32_t>(l), expert, src, nb)) {
                    const int32_t prev = dyn_slots_.owner(slot);
                    if (prev >= 0) vram_exp_ptr_[base + prev] = nullptr;
                    auto* dst = dyn_slot_ptr_[slot];
                    size_t off = 0;
                    for (int k = 0; k < 3; ++k) {
                        DSV41_HIP_CHECK(hipMemcpyAsync(dst + off, src[k], nb[k], hipMemcpyHostToDevice, stream_));
                        off += nb[k];
                    }
                    engine_.drop_from_other_tiers(base + expert, this);
                    dyn_slots_.set_owner(slot, static_cast<int32_t>(expert));
                    vram_exp_ptr_[base + expert] = dst;
                    ++warmed;
                    continue;
                }
            }
            if (staged_bytes + bytes > stage_bytes) {
                // Stage into the other half while DMA reads this one.
                if (buffer) spin_sync_stream();
                buffer ^= 1;
                staged_bytes = 0;
            }
            auto* pinned = host + buffer * stage_bytes + staged_bytes;
            if (!stage_expert(l, expert, pinned)) continue;
            upload_prefill_expert(l, slot, expert, pinned, bytes);
            staged_bytes += bytes;
            ++warmed;
        }
    }
    if (warmed && !direct) spin_sync_stream();
    return warmed;
}

size_t Dsv41Engine::GpuStage::warm_prefill_lane(int layer, std::span<const double> score) {
    const auto plan = plan_prefill_warm(layer, score, false);
    if (plan.empty()) return 0;
    HipDeviceGuard guard(info.device_id);
    const bool direct = !engine_.pf_host_regs_.empty() && engine_.opts_.stream_direct;
    if (!direct && prefill_warm_pending_) DSV41_HIP_CHECK(hipEventSynchronize(prefill_warm_done_));
    auto* pinned = prefill_.warm_host.as<uint8_t>();
    const size_t base = static_cast<size_t>(layer) * engine_.cfg_.n_routed_experts;
    size_t warmed = 0;
    for (const auto& [slot, expert] : plan) {
        if (direct) {
            const uint8_t* src[3];
            size_t nb[3];
            if (engine_.cpu_experts_->expert_host_ptrs(static_cast<uint32_t>(layer), expert, src, nb)) {
                const int32_t prev = dyn_slots_.owner(slot);
                if (prev >= 0) vram_exp_ptr_[base + prev] = nullptr;
                auto* dst = dyn_slot_ptr_[slot];
                size_t off = 0;
                for (int k = 0; k < 3; ++k) {
                    DSV41_HIP_CHECK(hipMemcpyAsync(dst + off, src[k], nb[k], hipMemcpyHostToDevice, stream_));
                    off += nb[k];
                }
                engine_.drop_from_other_tiers(base + expert, this);
                dyn_slots_.set_owner(slot, static_cast<int32_t>(expert));
                vram_exp_ptr_[base + expert] = dst;
                ++warmed;
                continue;
            }
        }
        const size_t bytes = stage_expert(layer, expert, pinned);
        if (!bytes) continue;
        // The lane's copy follows its readers of the victim and runs while GPU 0 works on the next layer.
        upload_prefill_expert(layer, slot, expert, pinned, bytes);
        pinned += bytes;
        ++warmed;
    }
    if (warmed && !direct) {
        DSV41_HIP_CHECK(hipEventRecord(prefill_warm_done_, stream_));
        prefill_warm_pending_ = true;
    }
    return warmed;
}

void Dsv41Engine::GpuStage::launch_prefill_experts(int layer, const PrefillRoutes& routes,
                                                   int tokens, int active_k, const float* host_x) {
    const auto& cfg = engine_.cfg_;
    const auto& weights = engine_.exp_layout_[layer];
    const int D = static_cast<int>(cfg.hidden_size), FF = static_cast<int>(cfg.moe_intermediate_size);
    const int xs = D + kRouteTail;
    const size_t base = static_cast<size_t>(layer) * cfg.n_routed_experts;
    const int total_routes = tokens * active_k;
    auto& b = prefill_;
    auto* host_tiles = b.host_experts.as<IqExpertTile>();
    auto* host_gather = reinterpret_cast<int32_t*>(host_tiles + total_routes);
    auto* host_ranks = host_gather + total_routes;
    auto* host_weights = reinterpret_cast<float*>(host_ranks + total_routes);
    std::vector<std::vector<int>> groups(cfg.n_routed_experts);
    auto copy = [&](auto* dst, const auto* src, size_t count) {
        DSV41_HIP_CHECK(hipMemcpyAsync(dst, src, count * sizeof(*src), hipMemcpyHostToDevice, stream_));
    };

    for (int first = 0; first < tokens; first += kResidentTokenTile) {
        const int count = std::min(tokens - first, kResidentTokenTile);
        const int max_routes = count * active_k, route_base = first * active_k;
        auto* tiles = host_tiles + route_base;
        auto* gather = host_gather + route_base;
        auto* ranks = host_ranks + route_base;
        auto* scales = host_weights + route_base;
        std::fill_n(ranks, max_routes, -1);
        for (auto& group : groups) group.clear();
        for (int t = 0; t < count; ++t) {
            const auto& input = routes.token[first + t];
            for (int r = 0; r < active_k; ++r) {
                if (input.tier[r] == tier) groups[input.ids[r]].push_back(t * active_k + r);
            }
        }

        int n_tiles = 0, n_rows = 0;
        for (size_t e = 0; e < groups.size(); ++e) {
            const auto& group = groups[e];
            if (group.empty()) continue;
            const auto* ptr = vram_exp_ptr_[base + e];
            const int m = static_cast<int>(group.size());
            for (int i = 0; i < m; i += kIqTokenTile) {
                tiles[n_tiles++] = {{ptr, ptr + weights.gate_bytes, ptr + weights.gate_bytes + weights.up_bytes},
                                     n_rows + i, std::min(m - i, kIqTokenTile)};
            }
            for (int route : group) {
                const int t = route / active_k;
                ranks[route] = n_rows;
                gather[n_rows] = t;
                scales[n_rows++] = routes.token[first + t].weights[route % active_k];
            }
        }
        if (!n_rows) continue;
        const float* x = lane ? b.x : row(b.x, first, xs);
        float* y = lane ? b.y : row(b.y, first, D);
        if (lane) copy(b.x, row(host_x, first, xs), static_cast<size_t>(count) * xs);
        copy(b.tiles, tiles, n_tiles);
        copy(b.gather, gather, n_rows);
        copy(b.ranks, ranks, max_routes);
        copy(b.weights, scales, n_rows);
        gpu_gather_expert_inputs(x, b.expert_x, n_rows, D, xs, b.gather, stream_);
        if (engine_.opts_.fuse_kernels && weights.gate_type == weights.up_type) {
            gpu_iq_expert_tiles(weights.gate_type, b.tiles, n_tiles, IqProjection::SwiGLU,
                                b.expert_x, b.expert_act, FF, D, cfg.swiglu_limit, gpu_iq_tables_, stream_);
        } else {
            gpu_iq_expert_tiles(weights.gate_type, b.tiles, n_tiles, IqProjection::Gate,
                                b.expert_x, b.expert_g, FF, D, cfg.swiglu_limit, gpu_iq_tables_, stream_);
            gpu_iq_expert_tiles(weights.up_type, b.tiles, n_tiles, IqProjection::Up,
                                b.expert_x, b.expert_u, FF, D, cfg.swiglu_limit, gpu_iq_tables_, stream_);
            gpu_clamped_swiglu(b.expert_g, b.expert_u, b.expert_act, n_rows * FF, cfg.swiglu_limit, stream_);
        }
        gpu_iq_expert_tiles(weights.down_type, b.tiles, n_tiles, IqProjection::Down,
                            b.expert_act, b.expert_y, D, FF, cfg.swiglu_limit, gpu_iq_tables_, stream_);
        gpu_reduce_experts(y, b.expert_y, b.ranks, b.weights, count, active_k, D, !lane, stream_);
        if (lane) {
            DSV41_HIP_CHECK(hipMemcpyAsync(row(b.host_io.as<float>(), first, D), b.y,
                                           static_cast<size_t>(count) * D * sizeof(float),
                                           hipMemcpyDeviceToHost, stream_));
        }
    }
}

void Dsv41Engine::GpuStage::begin_aux(int tokens, bool x_quantized) {
    const int D = static_cast<int>(engine_.cfg_.hidden_size);
    auto& b = prefill_;
    DSV41_HIP_CHECK(hipMemsetAsync(b.stream_y, 0, static_cast<size_t>(tokens) * D * sizeof(float), stream_));
    DSV41_HIP_CHECK(hipEventRecord(ev_aux_start_, stream_));
    DSV41_HIP_CHECK(hipStreamWaitEvent(stream_aux_, ev_aux_start_, 0));
    // DSV41_WIN_PF_X_TRANSPORT: the dense tiles already wrote these Q8_K rows on stream_ (ordered by the event).
    if (!x_quantized)
        gpu_quantize_q8k(b.x, D + kRouteTail, tokens, D, {b.stream_xq, b.stream_xd, b.stream_xs}, stream_aux_);
}

void Dsv41Engine::GpuStage::launch_wmma_experts(int layer, const PrefillRoutes& routes, int tokens, int active_k,
                                                const float* host_x, hipStream_t stream, WmmaPassIo io) {
    const int rows = wmma_rows();
    WmmaPassState st;
    begin_wmma_passes(st, stream);
    for (int first = 0, pass = 0; first < tokens; first += rows, ++pass)
        enqueue_wmma_pass(layer, routes, pass, first, std::min(rows, tokens - first), active_k, host_x, stream, st, io);
    finish_wmma_passes(st, stream);
}

void Dsv41Engine::GpuStage::begin_wmma_passes(WmmaPassState& st, hipStream_t stream) {
    st = {};
    if (lane && lane_in_) {
        // Earlier work on `stream` may still read the slots.
        DSV41_HIP_CHECK(hipEventRecord(lane_ev_done_[0], stream));
        DSV41_HIP_CHECK(hipStreamWaitEvent(lane_in_, lane_ev_done_[0], 0));
    }
}

void Dsv41Engine::GpuStage::finish_wmma_passes(const WmmaPassState& st, hipStream_t stream) {
    // The caller's event on `stream` covers the last D2H of each slot.
    for (int s = 0; s < 2 && lane && lane_in_; ++s) {
        if (st.slot_used[s]) DSV41_HIP_CHECK(hipStreamWaitEvent(stream, lane_ev_out_[s], 0));
    }
}

void Dsv41Engine::GpuStage::enqueue_wmma_pass(int layer, const PrefillRoutes& routes, int pass, int first, int count,
                                              int active_k, const float* host_x, hipStream_t stream,
                                              WmmaPassState& st, WmmaPassIo io) {
    const auto& cfg = engine_.cfg_;
    const auto& weights = engine_.exp_layout_[layer];
    const int D = static_cast<int>(cfg.hidden_size), FF = static_cast<int>(cfg.moe_intermediate_size);
    const int xs = D + kRouteTail, experts = static_cast<int>(cfg.n_routed_experts);
    const size_t base = static_cast<size_t>(layer) * experts;
    const int rows = wmma_rows();
    auto& b = prefill_;
    const Q8Rows xq{b.stream_xq, b.stream_xd, b.stream_xs}, hq{b.stream_hq, b.stream_hd, b.stream_hs};
    auto copy = [&](auto* dst, const auto* src, size_t n) {
        DSV41_HIP_CHECK(hipMemcpyAsync(dst, src, n * sizeof(*src), hipMemcpyHostToDevice, stream));
    };
    std::vector<int> start(experts + 1, 0);
    std::vector<int> batch_job, batch_route;
    const bool pipelined = lane && lane_in_;
    bool* slot_used = st.slot_used;
    // Windows A/B (off by default): small-m job classes (1 = gate/up, 2 = gate/up + down) and the direct
    // token-route reduce. Their pinned arrays follow the route weights (wmma_host_span()).
    const int K = static_cast<int>(cfg.num_experts_per_tok);
    const int mclass = b.wmma_job_idx ? win_pf_exp_mclass() : 0;
    const bool direct = win_pf_exp_direct_reduce() && b.wmma_tok_cnt && b.wmma_tok_idx && active_k <= K;
    // Phase-8 lane transport (WmmaPassIo, both off by default). x_q8: host_x rows are packed Q8_K rows of
    // x_q8_stride bytes (copied into the x slot, unpacked into xq). y_bf16: the output leaves as BF16 from the x slot
    // (free after the unpack / quantize at the start of the pass; rows * xs floats >= count * D BF16 values).
    const size_t x_q8_stride = lane ? io.x_q8_stride : 0;
    const bool y_bf16 = lane && io.y_bf16;
    const auto* host_q8 = reinterpret_cast<const uint8_t*>(host_x);
    {
        auto* jobs = reinterpret_cast<WmmaExpertJob*>(b.wmma_host.as<uint8_t>() + pass * wmma_host_span());
        auto* route_tokens = reinterpret_cast<int32_t*>(jobs + experts);
        auto* route_weights = reinterpret_cast<float*>(route_tokens + static_cast<size_t>(rows) * cfg.num_experts_per_tok);
        auto* host_job_idx = reinterpret_cast<int32_t*>(route_weights + static_cast<size_t>(rows) * cfg.num_experts_per_tok);
        auto* host_tok_cnt = host_job_idx + (win_pf_exp_mclass() > 0 ? experts : 0);
        auto* host_tok_idx = host_tok_cnt + rows;
        // Routes of each expert in token order (rows relative to the pass).
        for (int t = 0; t < count; ++t) {
            const auto& route = routes.token[first + t];
            for (int r = 0; r < active_k; ++r) {
                if (route.tier[r] == tier) ++start[route.ids[r] + 1];
            }
        }
        for (int e = 0; e < experts; ++e) start[e + 1] += start[e];
        const int total = start[experts];
        if (!total) return;
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (int t = 0; t < count; ++t) {
            const auto& route = routes.token[first + t];
            for (int r = 0; r < active_k; ++r) {
                if (route.tier[r] != tier) continue;
                const int at = fill[route.ids[r]]++;
                route_tokens[at] = t;
                route_weights[at] = route.weights[r];
            }
        }
        // Kernel batches of at most `rows` routes (h rows); job route0 is relative to its batch.
        batch_job.assign(1, 0);
        batch_route.assign(1, 0);
        int n_jobs = 0;
        for (int e = 0; e < experts; ++e) {
            const int m = start[e + 1] - start[e];
            if (!m) continue;
            if (start[e + 1] - batch_route.back() > rows) {
                batch_job.push_back(n_jobs);
                batch_route.push_back(start[e]);
            }
            const auto* ptr = vram_exp_ptr_[base + e];
            jobs[n_jobs++] = {{ptr, ptr + weights.gate_bytes, ptr + weights.gate_bytes + weights.up_bytes},
                              start[e] - batch_route.back(), m};
        }
        batch_job.push_back(n_jobs);
        batch_route.push_back(total);

        // DSV41_WIN_PF_EXP_MCLASS: per batch, its job indices (relative to the batch's first job) grouped by
        // route-count class in job order, at the batch's own job positions of the pass array.
        std::vector<std::array<int, kWmmaJobClasses>> batch_cls;
        if (mclass > 0) {
            batch_cls.assign(batch_job.size() - 1, {0, 0, 0});
            for (size_t i = 0; i + 1 < batch_job.size(); ++i) {
                const int j0 = batch_job[i], j1 = batch_job[i + 1];
                int at = j0;
                for (int c = 0; c < kWmmaJobClasses; ++c) {
                    const int begin = at;
                    for (int j = j0; j < j1; ++j) {
                        if (wmma_job_class(jobs[j].routes) == c) host_job_idx[at++] = j - j0;
                    }
                    batch_cls[i][static_cast<size_t>(c)] = at - begin;
                }
            }
        }
        // DSV41_WIN_PF_EXP_DIRECT_REDUCE: per pass token, its route indices in ascending order (= job order).
        if (direct) {
            std::fill_n(host_tok_cnt, count, 0);
            for (int k = 0; k < total; ++k) {
                const int t = route_tokens[k];
                host_tok_idx[static_cast<size_t>(t) * K + host_tok_cnt[t]++] = k;
            }
        }

        float* out = b.stream_y;
        float* x = b.x;
        float* y = b.y;
        WmmaExpertJob* d_jobs = b.wmma_jobs;
        int32_t* d_tokens = b.wmma_tokens;
        float* d_weights = b.wmma_weights;
        int32_t* d_job_idx = mclass > 0 ? b.wmma_job_idx : nullptr;
        int32_t* d_tok_cnt = direct ? b.wmma_tok_cnt : nullptr;
        int32_t* d_tok_idx = direct ? b.wmma_tok_idx : nullptr;
        const int s = pass & 1;
        if (pipelined) {
            // Slot s was last used two passes ago: its x / jobs are free once those kernels finished,
            // its y once that D2H finished.
            const size_t route_span = static_cast<size_t>(rows) * cfg.num_experts_per_tok;
            x = row(b.x, s * rows, xs);
            y = row(b.y, s * rows, D);
            d_jobs += static_cast<size_t>(s) * experts;
            d_tokens += s * route_span;
            d_weights += s * route_span;
            if (d_job_idx) d_job_idx += static_cast<size_t>(s) * experts;
            if (d_tok_cnt) d_tok_cnt += static_cast<size_t>(s) * rows;
            if (d_tok_idx) d_tok_idx += s * route_span;
            if (slot_used[s]) DSV41_HIP_CHECK(hipStreamWaitEvent(lane_in_, lane_ev_done_[s], 0));
            // y_bf16: the x slot is also the D2H source of its last pass; the H2D must not overwrite it before then.
            if (slot_used[s] && y_bf16) DSV41_HIP_CHECK(hipStreamWaitEvent(lane_in_, lane_ev_out_[s], 0));
            auto copy_in = [&](auto* dst, const auto* src, size_t n) {
                DSV41_HIP_CHECK(hipMemcpyAsync(dst, src, n * sizeof(*src), hipMemcpyHostToDevice, lane_in_));
            };
            if (x_q8_stride) {
                copy_in(reinterpret_cast<uint8_t*>(x), host_q8 + static_cast<size_t>(first) * x_q8_stride,
                        static_cast<size_t>(count) * x_q8_stride);
            } else {
                copy_in(x, row(host_x, first, xs), static_cast<size_t>(count) * xs);
            }
            copy_in(d_jobs, jobs, n_jobs);
            copy_in(d_tokens, route_tokens, total);
            copy_in(d_weights, route_weights, total);
            if (d_job_idx) copy_in(d_job_idx, host_job_idx, n_jobs);
            if (d_tok_cnt) {
                copy_in(d_tok_cnt, host_tok_cnt, count);
                copy_in(d_tok_idx, host_tok_idx, static_cast<size_t>(count) * K);
            }
            DSV41_HIP_CHECK(hipEventRecord(lane_ev_in_[s], lane_in_));
            DSV41_HIP_CHECK(hipStreamWaitEvent(stream, lane_ev_in_[s], 0));
            if (slot_used[s]) DSV41_HIP_CHECK(hipStreamWaitEvent(stream, lane_ev_out_[s], 0));
        } else {
            if (lane && x_q8_stride) {
                copy(reinterpret_cast<uint8_t*>(b.x), host_q8 + static_cast<size_t>(first) * x_q8_stride,
                     static_cast<size_t>(count) * x_q8_stride);
            } else if (lane) {
                copy(b.x, row(host_x, first, xs), static_cast<size_t>(count) * xs);
            }
            copy(b.wmma_jobs, jobs, n_jobs);
            copy(b.wmma_tokens, route_tokens, total);
            copy(b.wmma_weights, route_weights, total);
            if (d_job_idx) copy(d_job_idx, host_job_idx, n_jobs);
            if (d_tok_cnt) {
                copy(d_tok_cnt, host_tok_cnt, count);
                copy(d_tok_idx, host_tok_idx, static_cast<size_t>(count) * K);
            }
        }
        if (lane) {
            if (x_q8_stride) gpu_unpack_q8k_packed(x, x_q8_stride, count, D, xq, stream);
            else gpu_quantize_q8k(x, xs, count, D, xq, stream);
            DSV41_HIP_CHECK(hipMemsetAsync(y, 0, static_cast<size_t>(count) * D * sizeof(float), stream));
            out = y;
        }
        for (size_t i = 0; i + 1 < batch_job.size(); ++i) {
            const int j0 = batch_job[i], r0 = batch_route[i];
            const int n = batch_job[i + 1] - j0, n_routes = batch_route[i + 1] - r0;
            WmmaJobClasses cls;
            if (d_job_idx) {
                cls.idx = d_job_idx + j0;
                for (int c = 0; c < kWmmaJobClasses; ++c) cls.n[c] = batch_cls[i][static_cast<size_t>(c)];
            }
            WmmaDirectReduce dr;
            if (d_tok_cnt) dr = {d_tok_cnt, d_tok_idx, K, r0, r0 + n_routes};
            gpu_wmma_expert_gate_up(weights.gate_type, d_jobs + j0, n, d_tokens + r0, xq, FF, D,
                                    cfg.swiglu_limit, b.stream_h, gpu_iq_tables_, stream,
                                    d_job_idx ? &cls : nullptr);
            gpu_quantize_q8k(b.stream_h, FF, n_routes, FF, hq, stream);
            gpu_wmma_expert_down(weights.down_type, d_jobs + j0, n, d_tokens + r0, d_weights + r0,
                                 hq, D, FF, out, D, gpu_iq_tables_, stream, b.down_y, count,
                                 d_job_idx && mclass >= 2 ? &cls : nullptr, d_tok_cnt ? &dr : nullptr);
        }
        // y_bf16: BF16 rows of this pass in the x slot (`x`; b.x when not pipelined), D2H'd instead of y.
        auto* y16 = reinterpret_cast<uint16_t*>(x);
        const size_t y_vals = static_cast<size_t>(count) * D;
        if (y_bf16) gpu_pack_f32_to_bf16(y, y16, y_vals, stream);
        if (pipelined) {
            DSV41_HIP_CHECK(hipEventRecord(lane_ev_done_[s], stream));
            DSV41_HIP_CHECK(hipStreamWaitEvent(lane_out_, lane_ev_done_[s], 0));
            if (y_bf16) {
                DSV41_HIP_CHECK(hipMemcpyAsync(row(b.host_io.as<uint16_t>(), first, D), y16, y_vals * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, lane_out_));
            } else {
                DSV41_HIP_CHECK(hipMemcpyAsync(row(b.host_io.as<float>(), first, D), y,
                                               static_cast<size_t>(count) * D * sizeof(float),
                                               hipMemcpyDeviceToHost, lane_out_));
            }
            DSV41_HIP_CHECK(hipEventRecord(lane_ev_out_[s], lane_out_));
            slot_used[s] = true;
        } else if (lane) {
            if (y_bf16) {
                DSV41_HIP_CHECK(hipMemcpyAsync(row(b.host_io.as<uint16_t>(), first, D), y16, y_vals * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, stream));
            } else {
                DSV41_HIP_CHECK(hipMemcpyAsync(row(b.host_io.as<float>(), first, D), b.y,
                                               static_cast<size_t>(count) * D * sizeof(float),
                                               hipMemcpyDeviceToHost, stream));
            }
        }
    }
}

std::vector<int32_t> Dsv41Engine::GpuStage::choose_streamed(int layer, const PrefillRoutes& routes, int tokens,
                                                            int active_k) const {
    const auto& cfg = engine_.cfg_;
    const auto& opts = engine_.opts_;
    const auto& layout = engine_.exp_layout_[layer];
    const int D = static_cast<int>(cfg.hidden_size), FF = static_cast<int>(cfg.moe_intermediate_size);
    if (!streamer_ || layout.gate_type != layout.up_type || !gpu_wmma_expert_supported(layout.gate_type, FF, D) ||
        !gpu_wmma_expert_supported(layout.down_type, D, FF))
        return {};
    std::vector<int> m(cfg.n_routed_experts, 0);
    for (int t = 0; t < tokens; ++t) {
        const auto& route = routes.token[t];
        for (int r = 0; r < active_k; ++r) {
            if (route.tier[r] == 2) ++m[route.ids[r]];
        }
    }
    // Estimated CPU time of the remaining experts against the streaming time of the moved ones (ms).
    // Moving experts in decreasing route count keeps the result deterministic.
    const double per_expert = opts.stream_cpu_expert_us * 1e-3, per_route = opts.stream_cpu_route_us * 1e-3;
    // Direct DMA skips the host staging memcpy (~30 GB/s effective PCIe vs ~20 GB/s staged).
    const double gbps = (streamer_->direct() && opts.stream_gbps == 20.0) ? 30.0 : opts.stream_gbps;
    const double stream_ms = static_cast<double>(layout.gate_bytes + layout.up_bytes + layout.down_bytes) /
                             (gbps * 1e6);
    std::vector<int32_t> order;
    double cpu_ms = 0.0;
    for (int e = 0; e < static_cast<int>(m.size()); ++e) {
        if (!m[e]) continue;
        cpu_ms += per_expert + per_route * m[e];
        if (m[e] >= std::max(1, opts.stream_min_routes)) order.push_back(e);
    }
#ifdef _WIN32
    if (const WinPrefillCost& wc = win_prefill_cost(); wc.pinned_cost) {
        // Per-expert transfer time: Tier-2 pinned experts DMA straight from the pinned pool (gbps), staged
        // ones go through the host memcpy into the ring (staged_gbps). Same eligible set (stream_min_routes)
        // and the same greedy stop rule, with the streaming time accumulated per expert.
        const size_t E = cfg.n_routed_experts;
        const double bytes = static_cast<double>(layout.gate_bytes + layout.up_bytes + layout.down_bytes);
        const double pinned_ms = bytes / (gbps * 1e6), staged_ms = bytes / (wc.staged_gbps * 1e6);
        std::vector<double> exp_ms(m.size(), staged_ms);
        for (const int32_t e : order) {
            // The same Tier-2 check start_streaming() uses to pick the pinned source of an expert.
            const size_t gi = static_cast<size_t>(layer) * E + static_cast<size_t>(e);
            const bool pinned = gi < zc_exp_host_.size() && zc_exp_host_[gi] != nullptr;
            if (pinned) exp_ms[static_cast<size_t>(e)] = pinned_ms;
        }
        const auto saved = [&](int32_t e) { return per_expert + per_route * m[e]; };
        // CPU ms saved per streamed ms, descending; ties: more routes, then lower id (stable), deterministic.
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const double ra = saved(a) / exp_ms[static_cast<size_t>(a)];
            const double rb = saved(b) / exp_ms[static_cast<size_t>(b)];
            if (ra != rb) return ra > rb;
            return m[a] > m[b];
        });
        size_t n = 0;
        double best = cpu_ms, stream_ms_total = 0.0;
        for (size_t i = 0; i < order.size(); ++i) {
            cpu_ms -= saved(order[i]);
            stream_ms_total += exp_ms[static_cast<size_t>(order[i])];
            if (std::max(cpu_ms, stream_ms_total) < best) {
                best = std::max(cpu_ms, stream_ms_total);
                n = i + 1;
            }
            if (stream_ms_total > cpu_ms) break;
        }
        order.resize(n);
        return order;
    }
#endif
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return m[a] > m[b]; });
    size_t n = 0;
    double best = cpu_ms;
    for (size_t i = 0; i < order.size(); ++i) {
        cpu_ms -= per_expert + per_route * m[order[i]];
        const double gpu_ms = static_cast<double>(i + 1) * stream_ms;
        if (std::max(cpu_ms, gpu_ms) < best) {
            best = std::max(cpu_ms, gpu_ms);
            n = i + 1;
        }
        if (gpu_ms > cpu_ms) break;
    }
    order.resize(n);
    return order;
}

std::vector<uint8_t*> Dsv41Engine::GpuStage::plan_promotions(int layer, const PrefillRoutes& routes, int tokens,
                                                             int active_k, const std::vector<int32_t>& ids) {
    std::vector<uint8_t*> dst(ids.size(), nullptr);
    const auto& cfg = engine_.cfg_;
    const auto& score = engine_.dyn_score_;
    if (!dyn_ || score.empty() || ids.empty()) return dst;
    const size_t E = cfg.n_routed_experts, row0 = static_cast<size_t>(layer) * E;
    const auto est = prefill_scores(layer, routes, tokens, active_k);
    std::vector<int> victims;
    for (int s = dyn_slots_.begin(layer); s < dyn_slots_.end(layer); ++s) {
        const int32_t owner = dyn_slots_.owner(s);
        if (owner >= 0 || owner == ExpertSlots::kEmpty) victims.push_back(s);
    }
    auto value = [&](int s) { return dyn_slots_.owner(s) >= 0 ? est[dyn_slots_.owner(s)] : 0.0; };
    std::stable_sort(victims.begin(), victims.end(), [&](int a, int b) { return value(a) < value(b); });
    std::vector<int> order;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!engine_.dyn_pending_[row0 + ids[i]]) order.push_back(static_cast<int>(i));
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return est[ids[a]] > est[ids[b]]; });
    for (size_t k = 0; k < order.size() && k < victims.size(); ++k) {
        const int i = order[k], slot = victims[k];
        if (!(est[ids[i]] > engine_.opts_.dyn_margin * value(slot))) break;
        chunk_promotions_.emplace_back(slot, row0 + ids[i]);
        const int32_t owner = dyn_slots_.owner(slot);
        if (owner >= 0) vram_exp_ptr_[row0 + owner] = nullptr;
        dyn_slots_.set_owner(slot, ids[i]);
        vram_exp_ptr_[row0 + ids[i]] = dyn_slot_ptr_[static_cast<size_t>(slot)];
        dst[i] = dyn_slot_ptr_[static_cast<size_t>(slot)];
    }
    return dst;
}

void Dsv41Engine::GpuStage::drop_chunk_promotions() {
    for (const auto& [slot, gi] : chunk_promotions_) {
        if (dyn_slots_.owner(slot) != static_cast<int32_t>(gi % engine_.cfg_.n_routed_experts)) continue;
        dyn_slots_.set_owner(slot, ExpertSlots::kEmpty);
        vram_exp_ptr_[gi] = nullptr;
    }
    chunk_promotions_.clear();
}

void Dsv41Engine::GpuStage::start_streaming(int layer, const std::vector<int32_t>& ids,
                                            const std::vector<int>& route0, const std::vector<uint8_t*>& promote,
                                            PrefillTimings& timings, PrefillProfile& prof) {
    const auto& cfg = engine_.cfg_;
    const auto& layout = engine_.exp_layout_[layer];
    const int D = static_cast<int>(cfg.hidden_size), FF = static_cast<int>(cfg.moe_intermediate_size);
    auto& b = prefill_;
    const size_t E = cfg.n_routed_experts;
    std::vector<PrefillStreamer::Source> sources(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        auto& s = sources[i];
        const size_t gi = static_cast<size_t>(layer) * E + static_cast<size_t>(ids[i]);
        if (!zc_exp_host_.empty() && zc_exp_host_[gi]) {
            const uint8_t* p = zc_exp_host_[gi];
            s.src[0] = p;
            s.src[1] = p + layout.gate_bytes;
            s.src[2] = p + layout.gate_bytes + layout.up_bytes;
            s.bytes[0] = layout.gate_bytes;
            s.bytes[1] = layout.up_bytes;
            s.bytes[2] = layout.down_bytes;
            s.pinned = true;
        } else if (!engine_.cpu_experts_->expert_host_ptrs(layer, ids[i], s.src, s.bytes)) {
            throw std::runtime_error("streamed expert is not host resident");
        }
        s.routes = route0[i + 1] - route0[i];
    }
    auto plan = streamer_->plan(sources, engine_.opts_.prefill_capacity);
    auto* jobs = b.stream_host.as<WmmaExpertJob>();
    for (size_t g = 0; g + 1 < plan.group_first.size(); ++g) {
        for (int i = plan.group_first[g]; i < plan.group_first[g + 1]; ++i) {
            const uint8_t* w = plan.device[i];
            jobs[i] = {{w, w + layout.gate_bytes, w + layout.gate_bytes + layout.up_bytes},
                       route0[i] - route0[plan.group_first[g]], route0[i + 1] - route0[i]};
        }
    }
    const size_t routes_all = static_cast<size_t>(engine_.opts_.prefill_capacity) * cfg.num_experts_per_tok;
    const auto* host_tokens = reinterpret_cast<const int32_t*>(jobs + cfg.n_routed_experts);
    const auto* host_weights = reinterpret_cast<const float*>(host_tokens + routes_all);
    // stream_aux_ has started after the router output (begin_aux). The pinned job and route arrays are
    // rewritten only after the host synchronizes stream_, which waits for stream_aux_.
    const auto aux = stream_aux_;
    DSV41_HIP_CHECK(hipMemcpyAsync(b.stream_jobs, jobs, ids.size() * sizeof(WmmaExpertJob),
                                   hipMemcpyHostToDevice, aux));
    DSV41_HIP_CHECK(hipMemcpyAsync(b.stream_tokens, host_tokens, route0.back() * sizeof(int32_t),
                                   hipMemcpyHostToDevice, aux));
    DSV41_HIP_CHECK(hipMemcpyAsync(b.stream_weights, host_weights, route0.back() * sizeof(float),
                                   hipMemcpyHostToDevice, aux));
    const Q8Rows xq{b.stream_xq, b.stream_xd, b.stream_xs}, hq{b.stream_hq, b.stream_hd, b.stream_hs};
    const float limit = cfg.swiglu_limit;
    std::vector<const uint8_t*> device(plan.device.begin(), plan.device.end());
    streamer_->start(std::move(sources), std::move(plan),
                     [&, xq, hq, D, FF, limit, aux, device = std::move(device)](int, int first, int count) {
        const int base = route0[first], n_routes = route0[first + count] - base;
        const size_t timing = timings.begin(&prof.stream_gpu_ms, aux);
        gpu_wmma_expert_gate_up(layout.gate_type, b.stream_jobs + first, count, b.stream_tokens + base, xq, FF, D,
                                limit, b.stream_h, gpu_iq_tables_, aux);
        gpu_quantize_q8k(b.stream_h, FF, n_routes, FF, hq, aux);
        // Route tokens ascend per expert (token-order fill); out rows are chunk rows < prefill_capacity.
        gpu_wmma_expert_down(layout.down_type, b.stream_jobs + first, count, b.stream_tokens + base,
                             b.stream_weights + base, hq, D, FF, b.stream_y, D, gpu_iq_tables_, aux, b.down_y,
                             engine_.opts_.prefill_capacity);
        timings.end(timing, aux);
        const size_t bytes = layout.gate_bytes + layout.up_bytes + layout.down_bytes;
        for (int i = first; i < first + count; ++i) {
            if (promote[i]) {
                DSV41_HIP_CHECK(hipMemcpyAsync(promote[i], device[i], bytes, hipMemcpyDeviceToDevice, aux));
            }
        }
    });
}

bool Dsv41Engine::GpuStage::run_prefill(PrefillChunk& chunk, BatchResult& result,
                                        PrefillProfile* profile, std::string* err) {
    const auto& cfg = engine_.cfg_;
    const auto& opts = engine_.opts_;
    const int N = static_cast<int>(chunk.ids.size()), D = static_cast<int>(cfg.hidden_size), H = static_cast<int>(cfg.hc_mult);
    const int dh = static_cast<int>(cfg.head_dim), rd = static_cast<int>(cfg.qk_rope_head_dim);
    const int heads = static_cast<int>(cfg.num_attention_heads), FF = static_cast<int>(cfg.moe_intermediate_size);
    const int q_rank = static_cast<int>(cfg.q_lora_rank);
    const int oa_groups = static_cast<int>(cfg.o_groups), oa_rank = static_cast<int>(cfg.o_lora_rank);
    const int oa_width = oa_groups * oa_rank, x_stride = D + kRouteTail;
    const int active_k = chunk.active_k, win = static_cast<int>(cfg.sliding_window);
    const int eg_in = static_cast<int>(cfg.engram.cols_per_layer() * cfg.engram.head_dim);
    const int tile = engine_.prefill_tile();
    const size_t hd = static_cast<size_t>(H) * D;
    // Windows prefill A/B toggles (each read once per process; defaults keep the Phase-5A kernels).
    const bool pf_pool_rows = win_pf_pool_rows();
    const int pf_router = win_pf_router();
    const bool pf_ix_wmma = win_pf_ix_wmma();
    const int pf_hc_rows = win_pf_hc_rows();
    const bool pf_comp_wmma = win_pf_comp_wmma();
    auto& b = prefill_;
    // DSV41_WIN_PF_ATTN_KV16 (0 unless gpu_prefill_attention would run its WMMA kernel). ckv16_src / ckv16_done:
    // compressed-KV source and row count currently in b.ckv16; reset per chunk (decode appends d_ckv_ rows and
    // the workspace may be overlaid by borrowed expert slots between chunks).
    const int pf_kv16 = dh % 4 == 0 && gpu_prefill_attention_kv16_supported(heads, dh, rd, opts.prefill_wmma > 0)
                            ? win_pf_attn_kv16() : 0;
    const bool pf_ckv16 = pf_kv16 == 2 && b.ckv16 != nullptr && b.ckv16_rows > 0;
    int ckv16_src = -1, ckv16_done = 0;
    auto* lane_gpu = engine_.expert_mode_ ? engine_.stages_[1].get() : nullptr;
    // Phase-6A (Windows; PF_X_PIPE default 2). PF_X_PIPE: b.x D2H per 1 / 2 dense tiles on pf_x_copy_. PF_LANE_EARLY:
    // the WMMA lane (pipelined) starts each pass once its host_x rows are copied; it needs the per-tile copies
    // and turns PF_X_PIPE=2 on when it is 0. Both need the copy stream / events sized for this chunk.
    ensure_pf_x_pipe();
    const int n_tiles = (N + tile - 1) / tile;
    const bool pf_lane_early = win_pf_lane_early() && pf_x_copy_ && lane_gpu && lane_gpu->wmma_resident_ &&
                               lane_gpu->lane_in_ && lane_gpu->wmma_rows() > 0 &&
                               (N + lane_gpu->wmma_rows() - 1) / lane_gpu->wmma_rows() <=
                                   static_cast<int>(pf_x_batch_done_.size());
    int pf_x_pipe = pf_x_copy_ ? win_pf_x_pipe() : 0;
    if (pf_lane_early && pf_x_pipe == 0) {
        pf_x_pipe = 2;
        static bool logged = false;
        if (!logged) {
            std::fprintf(stderr, "[Engine] DSV41_WIN_PF_LANE_EARLY=1: using DSV41_WIN_PF_X_PIPE=2 (per-2-tile b.x D2H)\n");
            logged = true;
        }
    }
    if (n_tiles > static_cast<int>(pf_x_ready_.size())) pf_x_pipe = 0;
    const bool lane_early = pf_lane_early && pf_x_pipe > 0;
    const int lane_early_rows = lane_early ? lane_gpu->wmma_rows() : 0;
    const int lane_early_batches = lane_early ? (N + lane_early_rows - 1) / lane_early_rows : 0;
    // Phase-8 DSV41_WIN_PF_X_TRANSPORT (Windows, default 0): packed Q8_K x rows instead of FP32 b.x rows to the host.
    // The device rows alias b.stream_y (free from the previous layer's merge on stream_ until begin_aux zeroes it
    // after the route barrier, which follows every D2H of them), the host rows alias host_x: no new memory.
    // Every consumer must read Q8_K only: GPU 0 and the lane with WMMA resident experts (the per-route IQ path reads
    // FP32 x), the CPU with the AVX-512 backend (the scalar path reads FP32 x).
    const size_t q8_row_bytes = q8_transport_row_bytes(static_cast<size_t>(D));
    bool x_q8 = false;
    if (win_pf_x_transport()) {
        const size_t cap = static_cast<size_t>(opts.prefill_capacity);
        x_q8 = D % 256 == 0 && wmma_resident_ && b.stream_xq && b.stream_xd && b.stream_xs && b.stream_y &&
               static_cast<size_t>(N) * q8_row_bytes <= cap * D * sizeof(float) &&
               static_cast<size_t>(N) * q8_row_bytes <= cap * x_stride * sizeof(float) &&
               engine_.cpu_experts_ && engine_.cpu_experts_->prefill_q8k_input() &&
               (!lane_gpu || lane_gpu->wmma_resident_);
        static bool logged = false;
        if (!logged) {
            std::fprintf(stderr, "[Engine] DSV41_WIN_PF_X_TRANSPORT=1: %s\n",
                         x_q8 ? "packed Q8_K x rows to the host" : "unavailable (needs WMMA resident experts on every "
                                                                   "GPU and AVX-512 CPU experts), using FP32 b.x");
            if (x_q8) std::fprintf(stderr, "[Engine] Q8_K transport row %zu bytes (FP32 row %zu bytes)\n", q8_row_bytes,
                                   static_cast<size_t>(x_stride) * sizeof(float));
            logged = true;
        }
    }
    auto* dev_q8 = reinterpret_cast<uint8_t*>(b.stream_y);
    // Balanced mode can transmit the WMMA lane output in BF16. The per-route IQ path keeps FP32.
#ifdef _WIN32
    const bool balanced = opts.win_balanced_preset;
    const bool lane_y_bf16 = win_pf_lane_y_bf16(balanced) && lane_gpu && lane_gpu->wmma_resident_;
#else
    constexpr bool balanced = false;
    constexpr bool lane_y_bf16 = false;
#endif
    const WmmaPassIo lane_io_opts{x_q8 ? q8_row_bytes : 0, lane_y_bf16};
    // Phase-8 DSV41_EXP_PRUNE_FINAL_CPU_ONLY (Windows, default 0): the tail skip moves after choose_streamed.
#ifdef _WIN32
    const bool prune_final_cpu = engine_.win_prune_final_cpu_only_ && opts.tail_skip.enabled();
#else
    constexpr bool prune_final_cpu = false;
#endif

    auto copy_h2d = [&](void* dst, const void* src, size_t floats) {
        DSV41_HIP_CHECK(hipMemcpyAsync(dst, src, floats * sizeof(float), hipMemcpyHostToDevice, stream_));
    };
    PrefillProfile ignored;
    auto& prof = profile ? *profile : ignored;
#ifdef _WIN32
    // Phase-9 DSV41_WIN_PF_LAYER_BAL (default 0): the GPU columns reuse the PrefillTimings spans, so they are on for
    // this chunk even without --prefill-profile (then into `ignored`).
    const bool layer_bal = win_pf_layer_bal();
    std::vector<WinPfLayerBalRow> bal_rows(layer_bal ? static_cast<size_t>(std::max(0, end_layer - first_layer)) : 0);
    PrefillTimings timings(profile != nullptr || layer_bal);
#else
    PrefillTimings timings(profile != nullptr);
#endif
#ifdef _WIN32
    // DSV41_WIN_PF_CLOCK=1: pfc(t0, part, edge) writes a wall_clock64 timestamp on the probed layers only.
    WinPfClock pf_clock;
    std::vector<GgmlType> pf_clock_types;
    if (win_pf_clock_enabled()) {
        std::vector<uint8_t> pooled;
        for (int l = first_layer; l < end_layer; ++l) {
            pf_clock_types.push_back(engine_.layers_[l].wq_b.type);
            pooled.push_back(cfg.topo[l].owns_kv_src && cfg.topo[l].compress_ratio == 2 ? 1 : 0);
        }
        pf_clock.begin(pf_clock_types, pooled, first_layer, (N + tile - 1) / tile, stream_);
    }
    int pfc_sel = -1;  // probe index of the current layer, -1 = not probed
    const auto pfc = [&](int t0, int part, int edge) {
        if (pfc_sel >= 0) gpu_win_probe_ts(pf_clock.slot(pfc_sel, t0 / tile, part, edge), stream_);
    };
#else
    constexpr auto pfc = [](int, int, int) {};
#endif
    using Dense = PrefillProfile;
    auto dense_begin = [&](Dense::DensePart part) {
        return timings.begin(&prof.dense_parts_ms[part], stream_);
    };
    auto project = [&](const GpuTensorView& w, const float* x, float* y, int n, int rows, int cols,
                       int xs, int ys, int group_rows = 0, bool exact_bf16 = false) {
        const int terms = opts.prefill_wmma > 0 && exact_bf16 ? 1 : opts.prefill_wmma;
        if (terms == 0 || !gpu_prefill_project_wmma(w.type, w.ptr, x, y, n, rows, cols, xs, ys,
                                                     group_rows, terms, stream_, 1.0f, balanced)) {
            gpu_prefill_project(w.type, w.ptr, x, y, n, rows, cols, xs, ys, group_rows, stream_);
        }
    };

    auto project_timed = [&](Dense::DensePart part, const GpuTensorView& w, const float* x, float* y,
                             int n, int rows, int cols, int xs, int ys, int group_rows = 0) {
        const size_t timing = dense_begin(part);
        // Attention writes power-of-two-scaled E4M3, exactly representable in BF16. Its
        // second activation component is zero, including when attention uses its FP32 fallback.
        project(w, x, y, n, rows, cols, xs, ys, group_rows, part == Dense::WoA && dh % 32 == 0);
        timings.end(timing, stream_);
    };

    // The logical chunk (N tokens) keeps h, x, y, routed, kv and the compressor rows; dense and attention
    // work runs on tiles of `tile` tokens, the routed experts once over the whole chunk.
    float* host_x = b.host_io.as<float>();
    float* host_y = host_x + static_cast<size_t>(opts.prefill_capacity) * x_stride;
    // All Engram layers are looked up up front, in layer order on one thread (the lookups share the
    // chunk's pending row cache), each into its own host buffer.
    const size_t eg_rows = static_cast<size_t>(opts.prefill_capacity) * eg_in;
    std::string engram_error;
    const size_t n_engram = cfg.engram.present ? cfg.engram.layers.size() : 0;
    std::vector<std::promise<bool>> engram_ready(n_engram);
    std::vector<std::future<bool>> engram;
    for (auto& ready : engram_ready) engram.push_back(ready.get_future());
    std::future<void> engram_task;  // declared after the promises: its destructor waits for the task
    if (n_engram) {
        for (int32_t id : chunk.ids) {
            const auto i = static_cast<size_t>(id);
            engine_.comp_history_.push_back(i < cfg.engram.token_map.size() ? cfg.engram.token_map[i] : 0);
        }
        engram_task = std::async(std::launch::async, [&] {
            size_t ei = 0;
            try {
                for (; ei < n_engram; ++ei) {
                    const bool ok = engine_.lookup_engram_batch(static_cast<int>(ei), static_cast<size_t>(chunk.base), N,
                                                                b.host_eg.data() + ei * eg_rows, eg_in, opts.cpu_threads,
                                                                &engram_error, &chunk.engram);
                    engram_ready[ei].set_value(ok);
                    if (!ok) break;
                }
                for (++ei; ei < n_engram; ++ei) engram_ready[ei].set_value(false);
            } catch (...) {
                for (; ei < n_engram; ++ei) engram_ready[ei].set_exception(std::current_exception());
            }
        });
    }

    for (int t = 0; t < N; ++t) {
        const auto* embedding = engine_.embed_ram_.data() +
                                static_cast<size_t>(chunk.ids[t]) * engine_.embed_row_bytes_;
        dequant_row_ref(engine_.embed_type_, embedding, row(host_x, t, x_stride), D);
    }
    copy_h2d(b.x, host_x, static_cast<size_t>(N) * x_stride);
    gpu_batch_embed(b.x, b.h0, b.pre0, N, D, H, x_stride, stream_);

    // h is updated in place. The mHC pre weights alternate between two buffers per mHC step, as in the
    // token-by-token path: a step reads the previous step's weights and writes the next ones.
    float* h = b.h0;
    float *pre = b.pre0, *pre_next = b.pre1;
    auto* selected = b.host_selected.as<int>();
    std::fill_n(selected, N, 0);
    std::vector<int> candidates(N);
    std::vector<uint8_t> has_routed(N), lane_hits(N);
    std::vector<CpuExpertInput> cpu(N);
    bool pending = false, any_routed = false;
    const bool hc_fuse = opts.fuse_kernels && gpu_hc_fused_supported(H, D);
    const size_t hc_stride = hc_fuse ? gpu_hc_fused_scratch_bytes(D) / sizeof(float) : 0;
    // Applies the pending FFN output (y + routed) of tile rows [t0, t0 + n) to h.
    auto post_tile = [&](int t0, int n) {
        if (any_routed) gpu_vec_add(row(b.y, t0, D), row(b.routed, t0, D), n * D, stream_);
        gpu_hc_post_update_rows(n, row(h, t0, hd), row(b.y, t0, D), row(b.post, t0, H), row(b.comb, t0, H * H),
                                row(h, t0, hd), H, D, D, stream_);
    };
    // mHC step for tile rows: with `apply`, first adds the pending output to h. x_pre / out_pre are the
    // pre buffers of this step.
    auto mhc_tile = [&](int t0, int n, bool apply, bool routed, const float* x_pre, float* out_pre,
                        const GpuTensorView& fn, const GpuTensorView& sc, const GpuTensorView& bs,
                        const GpuTensorView& norm) {
        const size_t timing = dense_begin(Dense::Mhc);
        const auto* fn_f = static_cast<const float*>(fn.ptr);
        const auto* sc_f = static_cast<const float*>(sc.ptr);
        const auto* bs_f = static_cast<const float*>(bs.ptr);
        const auto* norm_f = static_cast<const float*>(norm.ptr);
        float* h_t = row(h, t0, hd);
        if (hc_fuse) {
            const HcFusedRows rows{hd, static_cast<size_t>(D), static_cast<size_t>(H),
                                   static_cast<size_t>(H) * H, static_cast<size_t>(x_stride), hc_stride};
            gpu_hc_fused_rows(n, rows, h_t, apply ? row(b.y, t0, D) : nullptr,
                              apply && routed ? row(b.routed, t0, D) : nullptr, row(b.post, t0, H),
                              row(b.comb, t0, H * H), apply ? h_t : nullptr, fn_f, sc_f, bs_f, row(out_pre, t0, H),
                              row(b.post, t0, H), row(b.comb, t0, H * H), row(x_pre, t0, H), norm_f,
                              row(b.x, t0, x_stride), b.hc_scratch, D, static_cast<int>(cfg.hc_sinkhorn_iters),
                              cfg.rms_norm_eps, cfg.hc_eps, stream_, pf_hc_rows);
            timings.end(timing, stream_);
            return;
        }
        if (apply) {
            if (routed) gpu_vec_add(row(b.y, t0, D), row(b.routed, t0, D), n * D, stream_);
            gpu_hc_post_update_rows(n, h_t, row(b.y, t0, D), row(b.post, t0, H), row(b.comb, t0, H * H), h_t,
                                    H, D, D, stream_);
        }
        for (int t = t0; t < t0 + n; ++t) {
            gpu_hc_mix_split(row(h, t, hd), fn_f, sc_f, bs_f, d_hc_mix_tmp_.as<float>(),
                             row(out_pre, t, H), row(b.post, t, H), row(b.comb, t, H * H), H, D,
                             static_cast<int>(cfg.hc_sinkhorn_iters), cfg.rms_norm_eps, cfg.hc_eps, stream_);
            gpu_hc_pre_rmsnorm(row(h, t, hd), row(x_pre, t, H), norm_f, row(b.x, t, x_stride), H, D,
                               cfg.rms_norm_eps, stream_);
        }
        timings.end(timing, stream_);
    };

    const size_t source_stride = static_cast<size_t>(opts.prefill_capacity) * dh;
    const int prefix = std::min(chunk.base, win - 1);
    const int retained = std::min(N, win);
    for (int l = first_layer; l < end_layer; ++l) {
        const auto& lt = cfg.topo[l];
        const auto& lw = engine_.layers_[l];
        const float* freqs = (lt.compress_ratio == 0 ? d_freqs_win_ : d_freqs_comp_).as<float>();
#ifdef _WIN32
        pfc_sel = pf_clock.sel(l);
        // DSV41_WIN_PF_LAYER_BAL: this layer's row (nullptr when off); spans begun from here on belong to layer l.
        WinPfLayerBalRow* bal = layer_bal ? &bal_rows[static_cast<size_t>(l - first_layer)] : nullptr;
        const double bal_t0 = bal ? now_sec() : 0.0;
        if (bal) {
            timings.set_layer(l);
            bal->wob_type = lw.wo_b.type;
        }
#endif
        if (lt.engram_idx >= 0) {
            if (pending) {
                for (int t0 = 0; t0 < N; t0 += tile) post_tile(t0, std::min(tile, N - t0));
                std::swap(pre, pre_next);
                pending = false;
            }
            const double started = now_sec();
            if (!engram[lt.engram_idx].get()) {
                if (err) *err = engram_error;
                return false;
            }
            const float* host_eg = b.host_eg.data() + static_cast<size_t>(lt.engram_idx) * eg_rows;
            prof.engram_wait_ms += (now_sec() - started) * 1000.0;
            const size_t timing = timings.begin(&prof.engram_gpu_ms, stream_);
            for (int t0 = 0; t0 < N; t0 += tile) {
                const int n = std::min(tile, N - t0);
                copy_h2d(b.engram, row(host_eg, t0, eg_in), static_cast<size_t>(n) * eg_in);
                project_timed(Dense::EngramKv, lw.engram_kv, b.engram, b.engram_kv, n, (H + 1) * D, eg_in, eg_in, (H + 1) * D);
                gpu_engram_gate_add_rows(n, row(h, t0, hd), b.engram_kv, static_cast<const float*>(lw.engram_gate.ptr),
                                         H, D, cfg.rms_norm_eps, stream_);
            }
            timings.end(timing, stream_);
        }
        // pre buffers of the attention and FFN mHC steps (a step that applies pending output swaps them).
        const bool attn_apply = pending;
        if (attn_apply) std::swap(pre, pre_next);
        float* const attn_x_pre = pre;
        float* const attn_out_pre = pre_next;
        std::swap(pre, pre_next);
        float* const ffn_x_pre = pre;
        float* const ffn_out_pre = pre_next;

        const auto* ring = row(d_win_kv_.as<float>(), l, win * dh);
        const uint8_t* ckv = lt.kv_src_idx >= 0 ? d_ckv_[lt.kv_src_idx].as<uint8_t>() : nullptr;
        const int ratio = static_cast<int>(lt.compress_ratio);
        float* key = lt.owns_kv_src ? b.key + lt.kv_src_idx * source_stride : nullptr;
        float* gate = lt.owns_kv_src && ratio == 2 ? b.gate + lt.kv_src_idx * source_stride : nullptr;
        int x_batch = 0;  // PF_LANE_EARLY: next lane pass whose pf_x_batch_done_ is not recorded yet
        for (int t0 = 0; t0 < N; t0 += tile) {
            const int n = std::min(tile, N - t0), base = chunk.base + t0;
            float* x_t = row(b.x, t0, x_stride);
            size_t dense = timings.begin(&prof.dense_ms, stream_);
            pfc(t0, PfcMhcPre, 0);
            mhc_tile(t0, n, attn_apply, any_routed, attn_x_pre, attn_out_pre, lw.hc_attn_fn, lw.hc_attn_scale,
                     lw.hc_attn_base, lw.attn_norm);
            pfc(t0, PfcMhcPre, 1);
            float* kv_t = row(b.kv, t0, dh);
            pfc(t0, PfcWqA, 0);
            project_timed(Dense::WqA, lw.wq_a, x_t, b.q_low, n, q_rank, D, x_stride, q_rank);
            pfc(t0, PfcWqA, 1);
            pfc(t0, PfcWkv, 0);
            project_timed(Dense::Wkv, lw.wkv, x_t, kv_t, n, dh, D, x_stride, dh);
            pfc(t0, PfcWkv, 1);
            pfc(t0, PfcNormRope, 0);
            gpu_rmsnorm_rows(n, b.q_low, q_rank, static_cast<const float*>(lw.q_a_norm.ptr), b.q_low, q_rank,
                             q_rank, cfg.rms_norm_eps, stream_);
            gpu_rmsnorm_rows(n, kv_t, dh, static_cast<const float*>(lw.kv_a_norm.ptr), kv_t, dh, dh,
                             cfg.rms_norm_eps, stream_);
            gpu_rope_and_quant_rows(n, kv_t, dh, freqs, dh, rd, base, 1, false, 1, stream_);
            pfc(t0, PfcNormRope, 1);
            pfc(t0, PfcWqB, 0);
            project_timed(Dense::WqB, lw.wq_b, b.q_low, b.q, n, heads * dh, q_rank, q_rank, heads * dh);
            pfc(t0, PfcWqB, 1);
            if (key) {
                pfc(t0, PfcCompressor, 0);
                const size_t timing = dense_begin(Dense::Compressor);
                // DSV41_WIN_PF_COMP_WMMA=1: BF16 [dh, D] weights via gpu_prefill_bf16_wmma (else / unsupported:
                // project, as before).
                const auto comp_project = [&](const GpuTensorView& w, float* dst) {
                    if (!pf_comp_wmma || w.type != GgmlType::BF16 ||
                        !gpu_prefill_bf16_wmma(static_cast<const uint16_t*>(w.ptr), x_t, dst, n, dh, D, x_stride, dh,
                                               stream_)) {
                        project(w, x_t, dst, n, dh, D, x_stride, dh);
                    }
                };
                comp_project(lw.comp_kv, row(key, t0, dh));
                if (gate) comp_project(lw.comp_gate, row(gate, t0, dh));
                timings.end(timing, stream_);
                pfc(t0, PfcCompressor, 1);
            }
            timings.end(dense, stream_);

            pfc(t0, PfcIndexer, 0);
            const size_t indexer = timings.begin(&prof.indexer_ms, stream_);
            if (lt.owns_kv_src) {
                const int first_group = base / ratio;
                const int groups = (base + n) / ratio - first_group;
                const auto* norm = static_cast<const float*>(lw.comp_norm.ptr);
                if (ratio == 1) {
                    gpu_rmsnorm_rows(groups, row(key, first_group - chunk.base, dh), dh, norm, b.latent, dh, dh,
                                     cfg.rms_norm_eps, stream_);
                }
                const bool pool_rows = ratio == 2 && pf_pool_rows;
                if (pool_rows) {
                    // One launch for all groups; same per-group arithmetic as the loop below.
                    gpu_compressor_pool_norm_rows(key, gate, d_comp_pair_ck_[lt.kv_src_idx].as<float>(),
                                                  d_comp_pair_cg_[lt.kv_src_idx].as<float>(), norm, b.latent,
                                                  groups, first_group, chunk.base, dh, cfg.rms_norm_eps, stream_);
                }
                for (int g = 0; g < groups && ratio != 1 && !pool_rows; ++g) {
                    // Chunk-relative row of the group's last token; the pair's first row may be in the
                    // previous chunk.
                    const int t = (first_group + g + 1) * ratio - 1 - chunk.base;
                    const auto* even_key = t ? row(key, t - 1, dh) : d_comp_pair_ck_[lt.kv_src_idx].as<float>();
                    const auto* even_gate = t ? row(gate, t - 1, dh) : d_comp_pair_cg_[lt.kv_src_idx].as<float>();
                    gpu_compressor_pool_norm(even_key, row(key, t, dh), even_gate, row(gate, t, dh),
                                             norm, row(b.latent, g, dh), dh, cfg.rms_norm_eps, stream_);
                }
                const int ik_width = static_cast<int>(cfg.index_head_dim);
                if (groups) {
                    // The FP32 keys only need scratch rows: b.index_q is filled later in this tile, on this stream.
                    float* keys = b.index_q;
                    const int pos = first_group * ratio;
                    const size_t first_row = static_cast<size_t>(first_group);
                    gpu_prefill_project(lw.ix_k.type, lw.ix_k.ptr, b.latent, keys, groups, ik_width, dh, dh, ik_width,
                                        0, stream_);
                    gpu_rmsnorm_rows(groups, keys, ik_width, static_cast<const float*>(lw.ix_k_norm.ptr), keys,
                                     ik_width, ik_width, cfg.rms_norm_eps, stream_);
                    gpu_rope_quant_pack_rows(groups, keys, ik_width,
                                             d_ik_[lt.kv_src_idx].as<uint8_t>() + first_row * ik_row_bytes(ik_width),
                                             ik_row_bytes(ik_width), d_freqs_comp_.as<float>(), ik_width, rd, pos,
                                             ratio, 3, stream_);
                    gpu_rope_quant_pack_rows(groups, b.latent, dh,
                                             d_ckv_[lt.kv_src_idx].as<uint8_t>() + first_row * ckv_row_bytes(dh),
                                             ckv_row_bytes(dh), d_freqs_comp_.as<float>(), dh, rd, pos, ratio, 2,
                                             stream_);
                }
            }
            if (lt.owns_ix_src) {
                const int iw_width = static_cast<int>(cfg.index_n_heads);
                const int iq_width = iw_width * static_cast<int>(cfg.index_head_dim);
                int direct = static_cast<int>(cfg.index_topk);
                if (lt.is_cand_src)
                    direct = std::min(direct, static_cast<int>(cfg.candidate_topk_blocks * cfg.candidate_block_size));
                const int first_query = std::clamp((direct + 1) * ratio - 1 - base, 0, n);
                if (first_query < n) {
                    const float scale = 1.0f / std::sqrt(static_cast<float>(iq_width));
                    const float* ix_x = row(b.q_low, first_query, q_rank);
                    if (!pf_ix_wmma || lw.ix_q_b.type != GgmlType::BF16 ||
                        !gpu_prefill_bf16_wmma(static_cast<const uint16_t*>(lw.ix_q_b.ptr), ix_x, b.index_q,
                                               n - first_query, iq_width, q_rank, q_rank, iq_width, stream_)) {
                        gpu_prefill_project(lw.ix_q_b.type, lw.ix_q_b.ptr, ix_x, b.index_q, n - first_query,
                                            iq_width, q_rank, q_rank, iq_width, 0, stream_);
                    }
                    gpu_prefill_project(lw.ix_proj.type, lw.ix_proj.ptr, row(x_t, first_query, x_stride),
                                        b.index_w, n - first_query, iw_width, D, x_stride, iw_width, 0, stream_, scale);
                }
                // The shared Indexer restricts selection to the compressed prefix visible at p. Without
                // candidate blocks the selection runs on the GPU (score rows + exact top-k).
                const int bsz = static_cast<int>(cfg.candidate_block_size);
                const int last_comp = (base + n) / ratio;
                // Past candidate_topk_blocks blocks the candidate layers narrow the search: the source layer
                // picks the top blocks by block max, later Indexer layers score only those blocks. Both run
                // on the GPU here; a row needs room for its scores (+ block maxima on the source layer).
                const int k_blk = static_cast<int>(cfg.candidate_topk_blocks);
                const int last_blocks = (last_comp + bsz - 1) / bsz;
                const bool cand = last_blocks > k_blk && (lt.is_cand_src || lt.uses_cand);
                const bool narrowed = cand && !lt.is_cand_src;
                const size_t score_stride = narrowed
                    ? static_cast<size_t>(k_blk) * bsz
                    : static_cast<size_t>(last_comp) + (cand ? static_cast<size_t>(last_blocks) : 0);
                const int max_rows = static_cast<int>(static_cast<size_t>(tile) * kIndexerScoreFloats /
                                                      std::max<size_t>(score_stride, 1));
                const bool gpu_topk = opts.prefill_gpu_topk && cfg.index_topk <= 1024 && max_rows >= 1 &&
                                      (!cand || (k_blk <= 2048 && (k_blk - 1) * bsz >= static_cast<int>(cfg.index_topk)));
                if (gpu_topk) {
                    const int topk_width = static_cast<int>(cfg.index_topk);
                    if (first_query < n) {
                        gpu_rope_and_quant_rows(n - first_query, b.index_q, iq_width, d_freqs_comp_.as<float>(),
                                                static_cast<int>(cfg.index_head_dim), rd, base + first_query, 1,
                                                false, 3, stream_, iw_width);
                    }
                    for (int r0 = first_query; r0 < n; r0 += max_rows) {
                        const int rows = std::min(max_rows, n - r0);
                        const int i = r0 - first_query;
                        const IndexerCandidates row_cand = narrowed
                            ? IndexerCandidates{row(b.blocks, t0 + r0, k_blk), static_cast<size_t>(k_blk), k_blk, bsz}
                            : IndexerCandidates{};
                        gpu_indexer_score_rows(row(b.index_q, i, iq_width), iq_width, row(b.index_w, i, iw_width),
                                               iw_width, d_ik_[lt.kv_src_idx].as<uint8_t>(), rows, base + r0, ratio,
                                               iw_width, static_cast<int>(cfg.index_head_dim), row_cand,
                                               b.index_scores, score_stride, nullptr, opts.prefill_wmma > 0, stream_);
                        if (cand && lt.is_cand_src) {
                            float* bmax = b.index_scores + last_comp;
                            gpu_indexer_block_max_rows(b.index_scores, score_stride, rows, base + r0, ratio, bsz,
                                                       bmax, score_stride, stream_);
                            gpu_indexer_topk_rows(bmax, score_stride, rows, base + r0, ratio, k_blk,
                                                  row(b.blocks, t0 + r0, k_blk), k_blk, stream_, bsz);
                        }
                        gpu_indexer_topk_rows(b.index_scores, score_stride, rows, base + r0,
                                              ratio, topk_width, row(b.topk, t0 + r0, topk_width), topk_width,
                                              stream_, 1, row_cand);
                    }
                    if (first_query > 0) {
                        gpu_indexer_topk_rows(nullptr, 0, first_query, base, ratio, topk_width, row(b.topk, t0, topk_width),
                                              topk_width, stream_);
                    }
                    for (int t = 0; t < n; ++t) {
                        selected[t0 + t] = std::min(topk_width, (base + t + 1) / ratio);
                        if (lt.is_cand_src) {
                            const int blocks_t = ((base + t + 1) / ratio + bsz - 1) / bsz;
                            candidates[t0 + t] = blocks_t > k_blk ? k_blk : 0;
                        }
                    }
                }
                for (int t = 0; t < n && !gpu_topk; ++t) {
                    const int i = t - first_query;
                    compress_and_select(l, base + t,
                                        {row(x_t, t, x_stride), row(b.q_low, t, q_rank),
                                         row(b.topk, t0 + t, cfg.index_topk),
                                         row(b.blocks, t0 + t, cfg.candidate_topk_blocks),
                                         selected[t0 + t], candidates[t0 + t],
                                         i >= 0 ? row(b.index_q, i, iq_width) : nullptr,
                                         i >= 0 ? row(b.index_w, i, iw_width) : nullptr},
                                        {.cache_prepared = true});
                }
            } else if (lt.compress_ratio == 0) {
                std::fill_n(selected + t0, n, 0);
            }
            // Each tile owns a disjoint pinned span until the layer's route barrier.
            DSV41_HIP_CHECK(hipMemcpyAsync(b.best + t0, selected + t0, static_cast<size_t>(n) * sizeof(int),
                                           hipMemcpyHostToDevice, stream_));
            timings.end(indexer, stream_);
            pfc(t0, PfcIndexer, 1);

            pfc(t0, PfcAttn, 0);
            const size_t attention = timings.begin(&prof.attention_ms, stream_);
            const int tile_prefix = std::min(base, win - 1);
            if (pf_kv16 > 0) {
                // DSV41_WIN_PF_ATTN_KV16: BF16 view of the same window rows (row r = position chunk.base -
                // prefix + r). Tile 0 stages the ring prefix and its own rows; later tiles append only theirs
                // (b.kv rows of earlier tiles are final once their tile ran).
                auto* window16 = reinterpret_cast<uint16_t*>(b.window);
                const int row0 = t0 == 0 ? 0 : prefix + t0;
                gpu_prefill_window_bf16(ring, b.kv, window16, dh, win, chunk.base, prefix, row0,
                                        prefix + t0 + n - row0, stream_);
                const void* ckv_rows = ckv;
                bool ckv_bf16 = false;
                if (pf_ckv16 && ckv) {
                    // Rows [0, (base + n) / ratio) of the source are final here (its owner layer wrote this tile's
                    // groups above; earlier rows come from earlier tiles / layers / chunks) and bound every top-k
                    // index of this tile. Convert only the rows not in the shadow yet.
                    const auto src_ratio = static_cast<int>(
                        cfg.topo[cfg.kv_source_layer_ids[static_cast<size_t>(lt.kv_src_idx)]].compress_ratio);
                    const int need = src_ratio > 0 ? (base + n) / src_ratio : 0;
                    if (src_ratio > 0 && need <= b.ckv16_rows) {
                        if (ckv16_src != lt.kv_src_idx) {
                            ckv16_src = lt.kv_src_idx;
                            ckv16_done = 0;
                        }
                        if (need > ckv16_done) {
                            gpu_ckv_unpack_bf16(ckv, b.ckv16, dh, ckv16_done, need - ckv16_done, stream_);
                            ckv16_done = need;
                        }
                        ckv_rows = b.ckv16;
                        ckv_bf16 = true;
                    }
                }
                (void)gpu_prefill_attention_kv16(b.q, window16 + static_cast<size_t>(prefix + t0 - tile_prefix) * dh,
                                                 ckv_rows, ckv_bf16, row(b.topk, t0, cfg.index_topk),
                                                 static_cast<const float*>(lw.attn_sinks.ptr), b.attn, n, base,
                                                 tile_prefix, win, heads, dh, cfg.index_topk, b.best + t0, freqs, rd,
                                                 stream_);
            } else {
                // Window rows from position chunk.base - prefix up to the end of this tile.
                gpu_prefill_window(ring, b.kv, b.window, dh, win, chunk.base, t0 + n, false, stream_);
                gpu_prefill_attention(b.q, row(b.window, prefix + t0 - tile_prefix, dh), ckv,
                                      row(b.topk, t0, cfg.index_topk), static_cast<const float*>(lw.attn_sinks.ptr),
                                      b.attn, n, base, tile_prefix, win, heads, dh, cfg.index_topk, b.best + t0,
                                      selected + t0, freqs, rd, opts.fuse_kernels, opts.prefill_wmma > 0, stream_);
            }
            timings.end(attention, stream_);
            pfc(t0, PfcAttn, 1);
            dense = timings.begin(&prof.dense_ms, stream_);
            pfc(t0, PfcWoA, 0);
            project_timed(Dense::WoA, lw.wo_a, b.attn, b.oa, n, oa_width, (heads / oa_groups) * dh, heads * dh, oa_width, oa_rank);
            pfc(t0, PfcWoA, 1);
            pfc(t0, PfcWoB, 0);
            project_timed(Dense::WoB, lw.wo_b, b.oa, row(b.y, t0, D), n, D, oa_width, oa_width, D);
            pfc(t0, PfcWoB, 1);
            pfc(t0, PfcMhcPost, 0);
            mhc_tile(t0, n, true, false, ffn_x_pre, ffn_out_pre, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                     lw.ffn_norm);
            pfc(t0, PfcMhcPost, 1);
            pfc(t0, PfcRouter, 0);
            const size_t router = dense_begin(Dense::Router);
            const int experts = static_cast<int>(cfg.n_routed_experts);
            if (pf_router == 0 || lw.gate_inp.type != GgmlType::F32 ||
                !gpu_prefill_router_wmma(static_cast<const float*>(lw.gate_inp.ptr), x_t, b.router_scores, n,
                                         experts, D, x_stride, pf_router, stream_)) {
                gpu_prefill_project(lw.gate_inp.type, lw.gate_inp.ptr, x_t, b.router_scores, n, experts, D,
                                    x_stride, experts, 0, stream_);
            }
            gpu_prefill_router(b.router_scores, x_t, static_cast<const float*>(lw.exp_bias.ptr),
                               n, experts, active_k, x_stride, D, cfg.routed_scaling_factor, stream_);
            timings.end(router, stream_);
            pfc(t0, PfcRouter, 1);
            timings.end(dense, stream_);
            if (x_q8) {
                // DSV41_WIN_PF_X_TRANSPORT: this tile's rows (x + route tail, final after its router) -> packed Q8_K
                // rows and GPU 0's own Q8_K rows (begin_aux skips its quantization), same values as begin_aux's.
                const Q8Rows soa{b.stream_xq + static_cast<size_t>(t0) * D, b.stream_xd + static_cast<size_t>(t0) * (D / 256),
                                 b.stream_xs + static_cast<size_t>(t0) * (D / 16)};
                gpu_quantize_q8k_packed(x_t, x_stride, n, D, kRouteTail, soa, dev_q8 + static_cast<size_t>(t0) * q8_row_bytes,
                                        q8_row_bytes, stream_);
            }
            if (pf_x_pipe > 0) {
                // DSV41_WIN_PF_X_PIPE: rows [c0, t0 + n) of b.x (x + route tail) are final once this tile's router
                // ran (later tiles write only their own rows); copy every pf_x_pipe tiles and after the last one.
                const int ti = t0 / tile, t_end = t0 + n;
                if ((ti + 1) % pf_x_pipe == 0 || t_end >= N) {
                    const int g = ti / pf_x_pipe, c0 = g * pf_x_pipe * tile;
                    hipEvent_t ready = pf_x_ready_[static_cast<size_t>(ti)];
                    DSV41_HIP_CHECK(hipEventRecord(ready, stream_));
                    DSV41_HIP_CHECK(hipStreamWaitEvent(pf_x_copy_, ready, 0));
                    if (x_q8) {
                        DSV41_HIP_CHECK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(host_x) + static_cast<size_t>(c0) * q8_row_bytes,
                                                       dev_q8 + static_cast<size_t>(c0) * q8_row_bytes,
                                                       static_cast<size_t>(t_end - c0) * q8_row_bytes,
                                                       hipMemcpyDeviceToHost, pf_x_copy_));
                    } else {
                        DSV41_HIP_CHECK(hipMemcpyAsync(row(host_x, c0, x_stride), row(b.x, c0, x_stride),
                                                       static_cast<size_t>(t_end - c0) * x_stride * sizeof(float),
                                                       hipMemcpyDeviceToHost, pf_x_copy_));
                    }
                    // PF_LANE_EARLY: lane pass p may start once rows [0, its end) are on the host.
                    while (x_batch < lane_early_batches &&
                           std::min(N, (x_batch + 1) * lane_early_rows) <= t_end) {
                        DSV41_HIP_CHECK(hipEventRecord(pf_x_batch_done_[static_cast<size_t>(x_batch)], pf_x_copy_));
                        ++x_batch;
                    }
                    win_pf_kick(stream_);
                    win_pf_kick(pf_x_copy_);
                }
            }
        }
        DSV41_HIP_CHECK(hipMemcpyAsync(row(b.window_commit, l, retained * dh), row(b.kv, N - retained, dh),
                                       static_cast<size_t>(retained) * dh * sizeof(float),
                                       hipMemcpyDeviceToDevice, stream_));
        const PrefillRoutes routes{std::span(chunk.routes).subspan(static_cast<size_t>(l) * N, N)};
        const size_t expert_base = static_cast<size_t>(l) * cfg.n_routed_experts;
        std::fill(lane_hits.begin(), lane_hits.end(), 0);
        // DSV41_EXP_PRUNE_LAYER_SPEC: this layer's flat tail-skip policy (the global one without a layer spec).
        const TailSkipPolicy layer_skip = opts.tail_skip.for_layer(l);
        // Route tiers of tokens [t_begin, t_end) from their host_x rows; runs exactly once per token (all at once
        // after the route barrier, or per lane pass with PF_LANE_EARLY). Depends only on host_x and the two
        // caches' maps, which nothing changes before the experts of this layer are launched.
        auto classify = [&](int t_begin, int t_end) {
            for (int t = t_begin; t < t_end; ++t) {
                auto& input = cpu[t];
                auto& route = routes.token[t];
                input.count = 0;
                input.out = row(host_y, t, D);
                const float* tail = nullptr;
                if (x_q8) {
                    // DSV41_WIN_PF_X_TRANSPORT: packed row = D / 256 BlockQ8K blocks, then the route tail (bit copy).
                    const uint8_t* packed = reinterpret_cast<const uint8_t*>(host_x) + static_cast<size_t>(t) * q8_row_bytes;
                    input.x = nullptr;
                    input.xq = reinterpret_cast<const BlockQ8K*>(packed);
                    tail = reinterpret_cast<const float*>(packed + static_cast<size_t>(D / 256) * sizeof(BlockQ8K));
                } else {
                    input.x = row(host_x, t, x_stride);
                    input.xq = nullptr;
                    tail = input.x + D;
                }
                std::memcpy(route.ids.data(), tail, static_cast<size_t>(active_k) * sizeof(int32_t));
                std::copy_n(tail + kRouteSlots, active_k, route.weights.data());
                for (int r = 0; r < active_k; ++r) {
                    const size_t gi = expert_base + route.ids[r];
                    if (vram_exp_ptr_[gi]) {
                        route.tier[r] = 0;
                    } else if (lane_gpu && lane_gpu->vram_exp_ptr_[gi]) {
                        route.tier[r] = 1;
                    } else {
                        route.tier[r] = 2;
                    }
                }
                // Same per-token decision as the single-token path; may rescale the kept weights.
                // (DSV41_EXP_PRUNE_FINAL_CPU_ONLY: deferred until after choose_streamed, below.)
                if (layer_skip.enabled() && !prune_final_cpu) {
                    bool on_cpu[kRouteSlots], skip[kRouteSlots];
                    for (int r = 0; r < active_k; ++r) on_cpu[r] = route.tier[r] == 2;
                    apply_tail_skip(layer_skip, route.weights.data(), on_cpu, active_k, skip);
                    for (int r = 0; r < active_k; ++r) {
                        if (skip[r]) route.tier[r] = 3;
                    }
                }
            }
        };
        const double route_barrier = now_sec();
        if (pf_x_pipe > 0) {
            // Every b.x row went to host_x on pf_x_copy_ (per tile group). stream_ waits for the last copy, so the
            // sync below covers host_x and the next layer's b.x writes follow every copy.
            DSV41_HIP_CHECK(hipEventRecord(pf_x_done_, pf_x_copy_));
            DSV41_HIP_CHECK(hipStreamWaitEvent(stream_, pf_x_done_, 0));
            win_pf_kick(pf_x_copy_);
        } else if (x_q8) {
            DSV41_HIP_CHECK(hipMemcpyAsync(host_x, dev_q8, static_cast<size_t>(N) * q8_row_bytes,
                                           hipMemcpyDeviceToHost, stream_));
        } else {
            DSV41_HIP_CHECK(hipMemcpyAsync(host_x, b.x, static_cast<size_t>(N) * x_stride * sizeof(float),
                                           hipMemcpyDeviceToHost, stream_));
        }
        // DSV41_WIN_PF_LANE_EARLY: per lane pass, wait for its host_x rows, classify those tokens and queue the
        // pass on GPU 1 (same pass index / rows / slot as launch_wmma_experts), while GPU 0 runs later tiles.
        WmmaPassState lane_pass;
        size_t lane_timing = 0;
        bool lane_early_started = false;
        if (lane_early) {
            win_pf_kick(stream_);
            for (int p = 0, p0 = 0; p0 < N; ++p, p0 += lane_early_rows) {
                const int p1 = std::min(N, p0 + lane_early_rows);
                spin_event(pf_x_batch_done_[static_cast<size_t>(p)]);
                classify(p0, p1);
                bool any = false;
                for (int t = p0; t < p1 && !any; ++t) {
                    const auto& route = routes.token[t];
                    for (int r = 0; r < active_k; ++r) any = any || route.tier[r] == 1;
                }
                if (!any) continue;
                HipDeviceGuard guard(lane_gpu->info.device_id);
                if (!lane_early_started) {
                    lane_timing = timings.begin(&prof.gpu_expert_ms[1], lane_gpu->stream_);
                    lane_gpu->begin_wmma_passes(lane_pass, lane_gpu->stream_);
                    lane_early_started = true;
                }
                lane_gpu->enqueue_wmma_pass(l, routes, p, p0, p1 - p0, active_k, host_x, lane_gpu->stream_,
                                            lane_pass, lane_io_opts);
                win_pf_kick(lane_gpu->lane_in_);
                win_pf_kick(lane_gpu->stream_);
                win_pf_kick(lane_gpu->lane_out_);
            }
        }
        spin_sync_stream();
        if (profile) {
            const double ms = (now_sec() - route_barrier) * 1000.0;
            prof.host_route_sync_ms += ms;
            prof.sync_ms += ms;
        }
#ifdef _WIN32
        if (bal) bal->route_sync_ms = (now_sec() - route_barrier) * 1000.0;
#endif

        if (!lane_early) classify(0, N);
        int n_lane = 0, n_gpu = 0;
        std::vector<int32_t> stream_ids = choose_streamed(l, routes, N, active_k);
#ifdef _WIN32
        // DSV41_WIN_PREFILL_PACK=kind|interleave: reorder before slot[] / route0 / host routes / promotions /
        // sources / jobs are built, so every downstream array follows the same order. Pinned = the same
        // Tier-2 check start_streaming() uses to pick the pinned source of an expert.
        if (const WinPrefillPack pack = win_prefill_pack(); pack != WinPrefillPack::Route && stream_ids.size() > 1) {
            const size_t E = cfg.n_routed_experts;
            std::vector<int32_t> pinned_ids, staged_ids;
            pinned_ids.reserve(stream_ids.size());
            staged_ids.reserve(stream_ids.size());
            for (const int32_t e : stream_ids) {
                const size_t gi = static_cast<size_t>(l) * E + static_cast<size_t>(e);
                const bool pinned = !zc_exp_host_.empty() && zc_exp_host_[gi];
                (pinned ? pinned_ids : staged_ids).push_back(e);
            }
            if (!pinned_ids.empty() && !staged_ids.empty()) {
                std::vector<int32_t> packed;
                packed.reserve(stream_ids.size());
                if (pack == WinPrefillPack::Kind) {
                    packed.insert(packed.end(), pinned_ids.begin(), pinned_ids.end());
                    packed.insert(packed.end(), staged_ids.begin(), staged_ids.end());
                } else {
                    const size_t g = static_cast<size_t>(std::max(1, opts.stream_group));
                    size_t ip = 0, is = 0;
                    while (ip < pinned_ids.size() || is < staged_ids.size()) {
                        for (size_t k = 0; k < g && ip < pinned_ids.size(); ++k) packed.push_back(pinned_ids[ip++]);
                        for (size_t k = 0; k < g && is < staged_ids.size(); ++k) packed.push_back(staged_ids[is++]);
                    }
                }
                stream_ids = std::move(packed);
            }
        }
#endif
        std::vector<int> stream_route0;
        if (!stream_ids.empty()) {
            // Route lists of the streamed experts (tier 4), in token order.
            std::vector<int> slot(cfg.n_routed_experts, -1);
            for (size_t i = 0; i < stream_ids.size(); ++i) slot[stream_ids[i]] = static_cast<int>(i);
            stream_route0.assign(stream_ids.size() + 1, 0);
            for (int t = 0; t < N; ++t) {
                auto& route = routes.token[t];
                for (int r = 0; r < active_k; ++r) {
                    if (route.tier[r] == 2 && slot[route.ids[r]] >= 0) {
                        route.tier[r] = 4;
                        ++stream_route0[slot[route.ids[r]] + 1];
                    }
                }
            }
            for (size_t i = 0; i < stream_ids.size(); ++i) stream_route0[i + 1] += stream_route0[i];
            auto* host_jobs = b.stream_host.as<WmmaExpertJob>();
            auto* host_tokens = reinterpret_cast<int32_t*>(host_jobs + cfg.n_routed_experts);
            auto* host_weights = reinterpret_cast<float*>(host_tokens + static_cast<size_t>(opts.prefill_capacity) *
                                                                            cfg.num_experts_per_tok);
            std::vector<int> fill(stream_route0.begin(), stream_route0.end() - 1);
            for (int t = 0; t < N; ++t) {
                const auto& route = routes.token[t];
                for (int r = 0; r < active_k; ++r) {
                    if (route.tier[r] != 4) continue;
                    const int at = fill[slot[route.ids[r]]]++;
                    host_tokens[at] = t;
                    host_weights[at] = route.weights[r];
                }
            }
        }
        if (prune_final_cpu && layer_skip.enabled()) {
            // DSV41_EXP_PRUNE_FINAL_CPU_ONLY: the tail skip after streamed experts left the CPU tier, so only routes the
            // CPU really runs (tier 2) are candidates. No renormalization: GPU 0 / lane routes may already be queued
            // (PF_LANE_EARLY) with the routed weights.
            TailSkipPolicy policy = layer_skip;
            policy.renormalize = false;
            for (int t = 0; t < N; ++t) {
                auto& route = routes.token[t];
                bool on_cpu[kRouteSlots], skip[kRouteSlots];
                bool any = false;
                for (int r = 0; r < active_k; ++r) {
                    on_cpu[r] = route.tier[r] == 2;
                    any = any || on_cpu[r];
                }
                if (!any) continue;
                apply_tail_skip(policy, route.weights.data(), on_cpu, active_k, skip);
                for (int r = 0; r < active_k; ++r) {
                    if (skip[r]) route.tier[r] = 3;
                }
            }
        }
        for (int t = 0; t < N; ++t) {
            auto& input = cpu[t];
            const auto& route = routes.token[t];
            for (int r = 0; r < active_k; ++r) {
                if (route.tier[r] == 0) {
                    ++n_gpu;
                } else if (route.tier[r] == 1) {
                    ++lane_hits[t];
                    ++n_lane;
                } else if (route.tier[r] == 2) {
                    input.ids[input.count] = route.ids[r];
                    input.weights[input.count++] = route.weights[r];
                }
            }
        }
        if (n_lane) {
            HipDeviceGuard guard(lane_gpu->info.device_id);
            if (lane_early_started) {
                // PF_LANE_EARLY: every pass with lane routes is already queued (choose_streamed only moves tier 2).
                lane_gpu->finish_wmma_passes(lane_pass, lane_gpu->stream_);
                timings.end(lane_timing, lane_gpu->stream_);
            } else {
                const size_t gpu = timings.begin(&prof.gpu_expert_ms[1], lane_gpu->stream_);
                if (lane_gpu->wmma_resident_)
                    lane_gpu->launch_wmma_experts(l, routes, N, active_k, host_x, lane_gpu->stream_, lane_io_opts);
                else
                    lane_gpu->launch_prefill_experts(l, routes, N, active_k, host_x);  // FP32 (x_q8 / bf16 off here)
                timings.end(gpu, lane_gpu->stream_);
            }
            DSV41_HIP_CHECK(hipEventRecord(lane_gpu->ev_sync_, lane_gpu->stream_));
        }
        const bool resident_aux = n_gpu && wmma_resident_;
        const bool aux = resident_aux || !stream_ids.empty();
        if (aux) begin_aux(N, x_q8);
        size_t dense = timings.begin(&prof.dense_ms, stream_);
        const size_t shared = dense_begin(Dense::Shared);
        pfc(0, PfcShared, 0);  // whole layer (all tiles) in tile slot 0
        for (int t0 = 0; t0 < N; t0 += tile) {
            const int n = std::min(tile, N - t0);
            project(lw.sh_gate, row(b.x, t0, x_stride), b.shared_g, n, FF, D, x_stride, FF);
            project(lw.sh_up, row(b.x, t0, x_stride), b.shared_u, n, FF, D, x_stride, FF);
            gpu_clamped_swiglu(b.shared_g, b.shared_u, b.shared_act, FF * n, cfg.swiglu_limit, stream_);
            project(lw.sh_down, b.shared_act, row(b.y, t0, D), n, D, FF, FF, D);
        }
        pfc(0, PfcShared, 1);
        timings.end(shared, stream_);
        timings.end(dense, stream_);
        // Int8 WMMA experts (resident and streamed) run on stream_aux_ into stream_y, concurrently with the
        // shared expert on stream_.
        if (resident_aux) {
            const size_t gpu = timings.begin(&prof.gpu_expert_ms[0], stream_aux_);
            launch_wmma_experts(l, routes, N, active_k, nullptr, stream_aux_);
            timings.end(gpu, stream_aux_);
        } else if (n_gpu) {
            const size_t gpu = timings.begin(&prof.gpu_expert_ms[0], stream_);
            launch_prefill_experts(l, routes, N, active_k, host_x);
            timings.end(gpu, stream_);
        }
        // Promotions overwrite victim slots behind the resident kernels on stream_aux_ only.
        std::vector<uint8_t*> promote;
        if (!stream_ids.empty() && (resident_aux || !n_gpu)) {
            promote = plan_promotions(l, routes, N, active_k, stream_ids);
            prof.promoted += static_cast<size_t>(std::count_if(promote.begin(), promote.end(),
                                                               [](const uint8_t* p) { return p != nullptr; }));
        } else {
            promote.assign(stream_ids.size(), nullptr);
        }
        if (!stream_ids.empty()) start_streaming(l, stream_ids, stream_route0, promote, timings, prof);
        // The dispatcher refers to this scope (routes, promotions, timings): wait for it on every exit.
        struct StreamGuard {
            PrefillStreamer* streamer;
            ~StreamGuard() {
                if (!streamer) return;
                try {
                    streamer->finish();
                } catch (...) {
                }
            }
        } stream_guard{stream_ids.empty() ? nullptr : streamer_.get()};
        const double started = now_sec();
        ExpertBatchStats cpu_stats;
        const bool cpu_ok = engine_.cpu_experts_->eval_prefill(l, cpu, cpu_stats, err);
        prof.cpu_expert_ms += (now_sec() - started) * 1000.0;
#ifdef _WIN32
        if (bal) {
            bal->cpu_ms = (now_sec() - started) * 1000.0;
            bal->gpu0_routes = static_cast<size_t>(n_gpu);
            bal->lane_routes = static_cast<size_t>(n_lane);
            bal->cpu_routes = cpu_stats.routes;
            bal->cpu_experts = cpu_stats.experts;
            bal->stream_experts = stream_ids.size();
        }
#endif
        if (aux && stream_ids.empty()) {
            DSV41_HIP_CHECK(hipEventRecord(ev_aux_done_, stream_aux_));
            DSV41_HIP_CHECK(hipStreamWaitEvent(stream_, ev_aux_done_, 0));
        } else if (aux) {
            const double wait = now_sec();
            stream_guard.streamer = nullptr;
            const auto stats = streamer_->finish();
            DSV41_HIP_CHECK(hipEventRecord(ev_aux_done_, stream_aux_));
            DSV41_HIP_CHECK(hipStreamWaitEvent(stream_, ev_aux_done_, 0));
            prof.stream_wait_ms += (now_sec() - wait) * 1000.0;
#ifdef _WIN32
            if (bal) bal->stream_wait_ms = (now_sec() - wait) * 1000.0;
#endif
            prof.stream_copy_ms += stats.copy_ms;
            prof.stream_wall_ms += stats.wall_ms;
            prof.stream_slot_wait_ms += stats.host_wait_ms;
            prof.stream_groups_all_pinned += stats.groups_all_pinned;
            prof.stream_groups_all_staged += stats.groups_all_staged;
            prof.stream_groups_mixed += stats.groups_mixed;
            prof.stream_h2d_calls += stats.h2d_calls;
            prof.stream_pinned_bytes += stats.pinned_bytes;
            prof.stream_staged_bytes += stats.staged_bytes;
            prof.stream.experts += stats.experts;
            prof.stream.routes += static_cast<size_t>(stream_route0.back());
            prof.stream.weight_bytes += stats.bytes;
        }
        if (!cpu_ok) return false;
        if (chunk.logits && lane_gpu && lane_gpu->dyn_ && lane_gpu->prefill_warm_done_) {
            const double start = now_sec();
            prof.warmed[1] += lane_gpu->warm_prefill_lane(l, prefill_scores(l, routes, N, active_k));
            prof.warm_ms += (now_sec() - start) * 1000.0;
        }
        prof.cpu.experts += cpu_stats.experts;
        prof.cpu.routes += cpu_stats.routes;
        prof.cpu.weight_bytes += cpu_stats.weight_bytes;
        if (n_lane) {
            const double wait = now_sec();
            HipDeviceGuard guard(lane_gpu->info.device_id);
            lane_gpu->lane_wait();
            if (profile) {
                const double ms = (now_sec() - wait) * 1000.0;
                prof.host_lane_sync_ms += ms;
                prof.sync_ms += ms;
            }
#ifdef _WIN32
            if (bal) bal->lane_wait_ms = (now_sec() - wait) * 1000.0;
#endif
        }
        // Rows without CPU or expert-lane output are zero, so later steps add b.routed to whole tiles.
        const bool host_routed = cpu_stats.routes || n_lane;
        if (host_routed) {
            // DSV41_WIN_PF_LANE_Y_BF16: the WMMA lane rows are BF16 (uint16_t, D per row); widened while merging.
            const float* lane_io = n_lane && !lane_y_bf16 ? lane_gpu->prefill_.host_io.as<float>() : nullptr;
            const uint16_t* lane_io16 = n_lane && lane_y_bf16 ? lane_gpu->prefill_.host_io.as<uint16_t>() : nullptr;
            auto merge_range = [&](size_t first, size_t last, int) {
                for (size_t t = first; t < last; ++t) {
                    if (lane_io16 && lane_hits[t]) {
                        const uint16_t* y16 = lane_io16 + t * static_cast<size_t>(D);
                        float* out = cpu[t].out;
                        if (cpu[t].count) {
                            for (int d = 0; d < D; ++d) out[d] += bf16_bits_to_f32(y16[d]);
                        } else {
                            for (int d = 0; d < D; ++d) out[d] = bf16_bits_to_f32(y16[d]);
                        }
                        continue;
                    }
                    const float* y_lane = (lane_io && lane_hits[t]) ? row(lane_io, static_cast<int>(t), D) : nullptr;
                    if (y_lane && cpu[t].count) {
                        for (int d = 0; d < D; ++d) cpu[t].out[d] += y_lane[d];
                    } else if (y_lane) {
                        std::copy_n(y_lane, D, cpu[t].out);
                    } else if (!cpu[t].count) {
                        std::fill_n(cpu[t].out, D, 0.0f);
                    }
                }
            };
            if (N >= 64 && engine_.cpu_experts_->pool()) {
                engine_.cpu_experts_->pool()->parallel_for(static_cast<size_t>(N), 32, merge_range);
            } else {
                merge_range(0, static_cast<size_t>(N), 0);
            }
            copy_h2d(b.routed, host_y, static_cast<size_t>(N) * D);
        }
        if (aux) {
            if (host_routed) {
                gpu_vec_add(b.routed, b.stream_y, N * D, stream_);
            } else {
                DSV41_HIP_CHECK(hipMemcpyAsync(b.routed, b.stream_y, static_cast<size_t>(N) * D * sizeof(float),
                                               hipMemcpyDeviceToDevice, stream_));
            }
        }
        any_routed = host_routed || aux;
        pending = true;
#ifdef _WIN32
        if (bal) bal->wall_ms = (now_sec() - bal_t0) * 1000.0;
#endif
    }
#ifdef _WIN32
    if (layer_bal) timings.set_layer(-1);  // the output head is not a layer
#endif

    if (chunk.logits) {
        const size_t timing = timings.begin(&prof.dense_ms, stream_);
        const size_t output = dense_begin(Dense::Output);
        if (pending) {
            post_tile(N - 1, 1);
            std::swap(pre, pre_next);
        }
        const int vocab = static_cast<int>(cfg.vocab_size);
        gpu_hc_pre_rmsnorm(row(h, N - 1, hd), row(pre, N - 1, H),
                           static_cast<const float*>(engine_.output_norm_.ptr), b.x,
                           H, D, cfg.rms_norm_eps, stream_);
        const auto& head = engine_.output_head_;
        gpu_gemv(head.type, head.ptr, b.x, d_logits_.as<float>(), vocab, D, 1.0f, false, stream_);
        result.logits.resize(vocab);
        DSV41_HIP_CHECK(hipMemcpyAsync(result.logits.data(), d_logits_.data(), result.logits.size() * sizeof(float),
                                       hipMemcpyDeviceToHost, stream_));
        timings.end(output, stream_);
        timings.end(timing, stream_);
    }
    const double wait = now_sec();
    spin_sync_stream();
    if (lane_gpu && lane_gpu->prefill_warm_pending_) {
        HipDeviceGuard guard(lane_gpu->info.device_id);
        DSV41_HIP_CHECK(hipEventSynchronize(lane_gpu->prefill_warm_done_));
        lane_gpu->prefill_warm_pending_ = false;
    }
    if (profile) {
        const double ms = (now_sec() - wait) * 1000.0;
        prof.host_final_sync_ms += ms;
        prof.sync_ms += ms;
    }
#ifdef _WIN32
    if (pf_clock.on()) pf_clock.report(pf_clock_types, first_layer, N, info.device_id);
#endif
    timings.collect();
#ifdef _WIN32
    if (layer_bal && !bal_rows.empty()) {
        // GPU ms: event spans of this layer (dense = wq_a..router + shared on stream_, wo_b is part of it; attn =
        // indexer + attention; g0_exp / g1_exp = resident experts on GPU 0 / the lane; s_gpu = streamed experts).
        // Host ms: rsync = route barrier (GPU 0 dense done), cpu = CPU experts, s_wait / l_wait = waits for the
        // streamer / lane after the CPU experts, wall = host layer wall. bound = the expert phase's last finisher.
        std::fprintf(stderr, "[WinPfLayerBal] chunk base=%d N=%d layers %d..%d\n", chunk.base, N, first_layer,
                     end_layer - 1);
        std::fprintf(stderr, "[WinPfLayerBal] %3s %-5s %7s %7s %7s %7s %7s %7s %7s %7s %7s %7s %7s %6s %6s %6s %5s %5s\n",
                     "L", "wo_b", "wob", "dense", "attn", "g0_exp", "g1_exp", "s_gpu", "rsync", "cpu", "s_wait",
                     "l_wait", "wall", "g0_rt", "ln_rt", "cpu_rt", "s_exp", "bound");
        double wob_q8 = 0, wob_q6 = 0, wob_other = 0;
        int n_q8 = 0, n_q6 = 0, n_other = 0, n_lane_bound = 0, n_stream_bound = 0, n_cpu_bound = 0;
        double sum_dense = 0, sum_attn = 0, sum_g0 = 0, sum_g1 = 0, sum_sg = 0, sum_rsync = 0, sum_cpu = 0;
        double sum_sw = 0, sum_lw = 0, sum_wall = 0;
        for (int l = first_layer; l < end_layer; ++l) {
            const auto& r = bal_rows[static_cast<size_t>(l - first_layer)];
            const double wob = timings.layer_ms(&prof.dense_parts_ms[Dense::WoB], l);
            const double dense = timings.layer_ms(&prof.dense_ms, l);
            const double attn = timings.layer_ms(&prof.attention_ms, l) + timings.layer_ms(&prof.indexer_ms, l);
            const double g0 = timings.layer_ms(&prof.gpu_expert_ms[0], l);
            const double g1 = timings.layer_ms(&prof.gpu_expert_ms[1], l);
            const double sg = timings.layer_ms(&prof.stream_gpu_ms, l);
            const char* bound = "-";
            if (r.lane_wait_ms > 1.0) {
                bound = "gpu1";
                ++n_lane_bound;
            } else if (r.stream_wait_ms > 1.0) {
                bound = "gpu0s";
                ++n_stream_bound;
            } else if (r.cpu_ms > 1.0) {
                bound = "cpu";
                ++n_cpu_bound;
            }
            if (r.wob_type == GgmlType::Q8_0) {
                wob_q8 += wob;
                ++n_q8;
            } else if (r.wob_type == GgmlType::Q6_K) {
                wob_q6 += wob;
                ++n_q6;
            } else {
                wob_other += wob;
                ++n_other;
            }
            sum_dense += dense;
            sum_attn += attn;
            sum_g0 += g0;
            sum_g1 += g1;
            sum_sg += sg;
            sum_rsync += r.route_sync_ms;
            sum_cpu += r.cpu_ms;
            sum_sw += r.stream_wait_ms;
            sum_lw += r.lane_wait_ms;
            sum_wall += r.wall_ms;
            std::fprintf(stderr,
                         "[WinPfLayerBal] %3d %-5s %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f "
                         "%6zu %6zu %6zu %5zu %5s\n",
                         l, ggml_type_name(r.wob_type), wob, dense, attn, g0, g1, sg, r.route_sync_ms, r.cpu_ms,
                         r.stream_wait_ms, r.lane_wait_ms, r.wall_ms, r.gpu0_routes, r.lane_routes, r.cpu_routes,
                         r.stream_experts, bound);
        }
        std::fprintf(stderr,
                     "[WinPfLayerBal] %-9s %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f\n",
                     "sum", wob_q8 + wob_q6 + wob_other, sum_dense, sum_attn, sum_g0, sum_g1, sum_sg, sum_rsync, sum_cpu,
                     sum_sw, sum_lw, sum_wall);
        std::fprintf(stderr, "[WinPfLayerBal] wo_b Q8_0 %.1f ms / %d layers, Q6_K %.1f ms / %d layers", wob_q8, n_q8,
                     wob_q6, n_q6);
        if (n_other) std::fprintf(stderr, ", other %.1f ms / %d layers", wob_other, n_other);
        std::fprintf(stderr, "\n[WinPfLayerBal] bound: lane_wait>1ms %d, stream_wait>1ms %d, cpu %d (of %d layers)\n",
                     n_lane_bound, n_stream_bound, n_cpu_bound, end_layer - first_layer);
    }
#endif
    return true;
}

void Dsv41Engine::GpuStage::commit_prefill(const PrefillChunk& chunk) {
    const auto& cfg = engine_.cfg_;
    const int count = static_cast<int>(chunk.ids.size());
    const int win = static_cast<int>(cfg.sliding_window), dh = static_cast<int>(cfg.head_dim);
    const int retained = std::min(count, win);
    for (int l = first_layer; l < end_layer; ++l) {
        gpu_prefill_window(nullptr, row(prefill_.window_commit, l, retained * dh),
                            row(d_win_kv_.as<float>(), l, win * dh), dh, win,
                            chunk.base + count - retained, retained, true, stream_);
    }
    const size_t stride = static_cast<size_t>(engine_.opts_.prefill_capacity) * dh;
    for (size_t source = 0; source < d_comp_pair_ck_.size(); ++source) {
        if (!d_comp_pair_ck_[source].data()) continue;
        for (int t = std::max(0, count - 2); t < count; ++t) {
            const int slot = (chunk.base + t) % 2;
            gpu_copy_f32(row(d_comp_pair_ck_[source].as<float>(), slot, dh),
                         row(prefill_.key + source * stride, t, dh), dh, stream_);
            gpu_copy_f32(row(d_comp_pair_cg_[source].as<float>(), slot, dh),
                         row(prefill_.gate + source * stride, t, dh), dh, stream_);
        }
    }
    spin_sync_stream();
}

bool Dsv41Engine::execute_prefill(std::span<const int32_t> tokens, bool last, BatchResult& result,
                                  PrefillProfile* profile, std::string* err) {
    const int active_k = opts_.experts_per_tok > 0 ? opts_.experts_per_tok
                                                  : static_cast<int>(cfg_.num_experts_per_tok);
    PrefillChunk chunk{pos_, active_k, tokens, last, {}, {}};
    auto& front = *stages_[0];
    auto* lane = expert_mode_ ? stages_[1].get() : nullptr;
    bool committing = false;
    auto discard = [&] {
        front.drain();
        if (lane) {
            lane->drain();
            lane->prefill_warm_pending_ = false;
        }
        front.drop_chunk_promotions();
        front.return_prefill_slots();
        if (cfg_.engram.present) comp_history_.resize(chunk.base);
    };
    try {
        front.chunk_promotions_.clear();
        chunk.routes.resize(cfg_.num_hidden_layers * tokens.size());
        HipDeviceGuard guard(front.info.device_id);
        check_vram_reserve(front);
        if (lane) {
            HipDeviceGuard lane_guard(lane->info.device_id);
            check_vram_reserve(*lane, kPrefillLaneHeadroom);
        }
        front.borrow_prefill_slots();
        if (front.dyn_ && !front.defer_upload_) front.dyn_commit_ready();
        const bool fast = opts_.prefill_wmma > 0 || opts_.prefill_stream;
        if (lane && lane->dyn_) {
            if (fast) {
                HipDeviceGuard lane_guard(lane->info.device_id);
                lane->lane_abandon_upload();
            } else {
                for (int i = 0; i < 4; ++i) lane->lane_pump();
            }
        }
        if (!front.run_prefill(chunk, result, profile, err)) {
            discard();
            result = {};
            return false;
        }
        // The window and carry have stayed in scratch. Compressed rows are appended at
        // absolute positions and become visible only when pos_ advances.
        committing = true;
        front.commit_prefill(chunk);
        while (!chunk.engram.empty() && engram_row_cache_.size() < engram_cache_max_rows_)
            engram_row_cache_.insert(chunk.engram.extract(chunk.engram.begin()));

        GpuStage* tiers[] = {&front, lane};
        for (size_t t = 0; t < tokens.size() && (route_trace_ || !dyn_score_.empty()); ++t) {
            if (!dyn_score_.empty()) dyn_begin_token();
            for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
                const auto& route = chunk.routes[l * tokens.size() + t];
                if (route_trace_) std::fwrite(route.ids.data(), sizeof(int32_t), active_k, route_trace_);
                if (dyn_score_.empty()) continue;
                dyn_note_use(l, route.ids.data(), active_k);
                if (fast) continue;
                int32_t cpu_ids[kRouteSlots], lane_ids[kRouteSlots];
                int n_cpu = 0, n_lane = 0;
                for (int r = 0; r < active_k; ++r) {
                    if (route.tier[r] >= 2) cpu_ids[n_cpu++] = route.ids[r];
                    else if (route.tier[r] == 1) lane_ids[n_lane++] = route.ids[r];
                }
                if (n_cpu) dyn_request(l, cpu_ids, n_cpu, tiers, lane ? 2 : 1, kMaxTokenBatch);
                if (n_lane) dyn_request(l, lane_ids, n_lane, tiers, 1, kMaxTokenBatch);
            }
        }
        if (last && fast) {
            const double start = now_sec();
            front.return_prefill_slots();
            const size_t front_warmed = front.warm_prefill_workspace();
            if (profile) {
                profile->warm_ms += (now_sec() - start) * 1000.0;
                profile->warmed[0] += front_warmed;
            }
        }
        pos_ += static_cast<int>(tokens.size());
        return true;
    } catch (const HipError& e) {
        if (err) *err = e.what();
        shutdown();
        reset();
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        if (committing) {
            shutdown();
            reset();
        } else {
            discard();
        }
    }
    result = {};
    return false;
}

bool Dsv41Engine::prefill_batch(std::span<const int32_t> tokens, int chunk, BatchResult& result,
                                std::string* err, PrefillProfile* profile) {
    result = {};
    if (profile) *profile = {};
    if (!ready_ || tokens.size() > static_cast<size_t>(opts_.max_context - pos_)) {
        if (err) *err = "engine is not initialized or prompt would exceed max_context";
        return false;
    }
    const int capacity = std::max(opts_.batch_capacity, opts_.prefill_capacity);
    if (chunk < 1 || chunk > capacity || tokens.empty()) {
        if (err) *err = "invalid prefill chunk or empty prompt";
        return false;
    }
    for (int32_t id : tokens) {
        if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size) {
            if (err) *err = "token_id out of range: " + std::to_string(id);
            return false;
        }
    }

    const bool large = chunk > kMaxTokenBatch && large_prefill_enabled();
    const size_t width = large ? chunk : std::min(chunk, opts_.batch_capacity);
    const double start = now_sec();
    for (size_t i = 0; i < tokens.size(); i += width) {
        const auto rows = tokens.subspan(i, std::min(width, tokens.size() - i));
        const bool last = i + rows.size() == tokens.size();
        if (large) {
            if (!execute_prefill(rows, last, result, profile, err)) return false;
        } else {
            const auto mode = last ? LogitsMode::Last : LogitsMode::None;
            StepProfile stats;
            if (!step_batch(rows, mode, result, profile ? &stats : nullptr, err)) return false;
            if (profile) {
                profile->cpu_expert_ms += stats.cpu_experts_ms;
                profile->engram_wait_ms += stats.engram_io_ms;
                profile->cpu.experts += stats.unique_cpu_experts;
                profile->cpu.routes += stats.cpu_exp_evals;
                profile->sync_ms += stats.lane_wait_ms;
                profile->host_lane_sync_ms += stats.lane_wait_ms;
            }
        }
    }
    if (profile) profile->total_ms = (now_sec() - start) * 1000.0;
    return true;
}

} // namespace dsv41
