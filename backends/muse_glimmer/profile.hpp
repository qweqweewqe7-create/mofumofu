#pragma once
// MOFU_MUSE_PROFILE: opt-in per-forward latency breakdown for the Muse-Glimmer backend.
//   unset / 0  off: no events, no clocks, no extra syncs (the engine only tests a null pointer).
//   1          per-stage GPU timing on every rank. Decode HIP graphs are disabled while profiling,
//              because the stamps must sit between eager launches to split a step into stages.
//              Each stage boundary is a 1-thread kernel writing wall_clock64() (g4::launch_gpu_stamp). Kernels on
//              one stream start only after the previous kernel finished, so a stamp is a true completion time.
//              (hipEvent markers evidently were not: they reported wo = 0.05 ms/token for a GEMV that streams
//              ~250 MB/token on r0, i.e. the wo time landed in a neighbouring stage.) Every stamp adds one tiny
//              dispatch (~2-4 us) to the stage it closes.
//   2          wall clock + host split only; HIP graph stays as configured (compare with 1 / MOFU_MUSE_GRAPH=0
//              to measure graph-vs-eager launch overhead).
// The summary goes to stderr on reset() ("reset") and on session destruction ("final").
//
// Stage boundaries (each segment = GPU time between two consecutive stamps on one rank's stream):
//   embed             H2D (step blob / token rows + positions) + embedding lookup + layer-0 attn RMSNorm
//   attn_norm_qkv     previous layer's post-FFN norm (it also produces this layer's attn_norm) + QKV|gate GEMV/GEMM
//                     (with the fused TP2 AllReduce the post-FFN norm runs inside ffn_allreduce instead)
//   rope_kv_attn      QK-norm + RoPE + KV store + flash attention (+ gated Q8/F16 epilogue)
//   wo                attention output projection
//   attn_allreduce    TP2 spin AllReduce after wo (includes waiting for the slower rank; fused mode: + post-norm)
//   ffn_norm_gate_up  post-attn norm + residual + ffn_norm (unfused only) + gate/up (+ SwiGLU)
//   ffn_down          FFN down projection
//   ffn_allreduce     TP2 spin AllReduce after ffn_down
//   lm_head           last layer's post-FFN norm + output_norm + vocab GEMV + softcap/argmax + D2H copies

#include <hip/hip_runtime.h>

#include "../gemma4/kernels_fast.hpp" // g4::launch_gpu_stamp

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace mg::prof {

using Clock = std::chrono::steady_clock;

enum class Level : int { Off = 0, Stages = 1, Wall = 2 };

inline Level level_from_env() {
    const char * e = std::getenv("MOFU_MUSE_PROFILE");
    if (!e || !*e) return Level::Off;
    const int v = std::atoi(e);
    if (v <= 0) return Level::Off;
    return v == 2 ? Level::Wall : Level::Stages;
}

enum Stage : std::uint8_t {
    kEmbed = 0,
    kAttnNormQkv,
    kSwaAttn,    // with RoPE and the KV store
    kGlobalAttn, // the same for the layers without a window
    kWo,
    kAttnAllReduce,
    kFfnNormGateUp,
    kFfnDown,
    kFfnAllReduce,
    kLmHead,
    kStages,
    kRunStart = 0xFF, // opens a new timed run; the gap before it is not attributed to any stage
};

inline constexpr const char * kStageNames[kStages] = {
    "embed", "attn_norm_qkv", "attn_swa", "attn_global", "wo", "attn_allreduce",
    "ffn_norm_gate_up", "ffn_down", "ffn_allreduce", "lm_head",
};

enum Kind : int { kDecode = 0, kVerify = 1, kPrefill = 2, kKinds = 3 };

inline constexpr const char * kKindNames[kKinds] = {"decode (M=1)", "verify (M=1..8)", "prefill (M>1)"};

inline double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Sets a device for the scope and restores the caller's current device afterwards.
class DeviceScope {
public:
    explicit DeviceScope(int dev) {
        if (hipGetDevice(&prev_) != hipSuccess) prev_ = -1;
        if (dev >= 0 && dev != prev_ && hipSetDevice(dev) != hipSuccess) dev = prev_;
        changed_ = dev >= 0 && dev != prev_;
    }
    ~DeviceScope() {
        if (changed_ && prev_ >= 0) (void)hipSetDevice(prev_);
    }
    DeviceScope(const DeviceScope &) = delete;
    DeviceScope & operator=(const DeviceScope &) = delete;

private:
    int prev_ = -1;
    bool changed_ = false;
};

struct Segment {
    std::uint8_t stage = 0;
    float ms = 0.0f;
};

// One rank's stamp timeline for the current forward. mark() runs on the thread that drives the rank (its device
// is current there). The stamp buffer is allocated once at bind() so no allocation lands in a timed forward.
class RankTimeline {
public:
    static constexpr std::size_t kCap = 2048; // ~8 stamps/layer * 52 layers + head + verify rows

    RankTimeline() = default;
    ~RankTimeline() { destroy(); }
    RankTimeline(const RankTimeline &) = delete;
    RankTimeline & operator=(const RankTimeline &) = delete;

    void bind(int dev) {
        dev_ = dev;
        tags_.assign(kCap, 0);
        host_.assign(kCap, 0);
        DeviceScope ds(dev_);
        int khz = 0;
        if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev_) != hipSuccess || khz <= 0) khz = 100000;
        ticks_per_ms_ = static_cast<double>(khz);
        if (hipMalloc(reinterpret_cast<void **>(&stamps_), kCap * sizeof(std::uint64_t)) != hipSuccess) {
            stamps_ = nullptr;
            failed_ = true;
        }
    }
    void begin() noexcept { used_ = 0; }
    bool failed() const noexcept { return failed_; }

    void mark(hipStream_t s, std::uint8_t tag) {
        if (failed_) return;
        if (used_ >= kCap) { failed_ = true; return; }
        g4::launch_gpu_stamp(s, stamps_, static_cast<int>(used_));
        tags_[used_] = tag;
        ++used_;
    }

    // The rank's stream has been synchronized by its worker; copies the stamps and turns them into per-stage
    // segments (in order).
    bool collect(std::vector<Segment> & out) {
        out.clear();
        if (failed_) return false;
        if (used_ < 2) return true;
        DeviceScope ds(dev_);
        if (hipMemcpy(host_.data(), stamps_, used_ * sizeof(std::uint64_t), hipMemcpyDeviceToHost) != hipSuccess) {
            failed_ = true;
            return false;
        }
        for (std::size_t i = 1; i < used_; ++i) {
            if (tags_[i] == kRunStart || tags_[i] >= kStages) continue;
            const double dt = host_[i] >= host_[i - 1] ? double(host_[i] - host_[i - 1]) : 0.0;
            out.push_back(Segment{tags_[i], static_cast<float>(dt / ticks_per_ms_)});
        }
        return true;
    }

    void destroy() noexcept {
        if (stamps_) {
            DeviceScope ds(dev_);
            (void)hipFree(stamps_);
            stamps_ = nullptr;
        }
        tags_.clear();
        host_.clear();
        used_ = 0;
    }

private:
    int dev_ = -1;
    std::uint64_t * stamps_ = nullptr;
    std::vector<std::uint8_t> tags_;
    std::vector<std::uint64_t> host_;
    std::size_t used_ = 0;
    double ticks_per_ms_ = 100000.0;
    bool failed_ = false;
};

// Host-side split of one rank's forward: row lookup (memcpy from host token embeddings), enqueue
// (H2D + graph launch or eager kernel launches + D2H), and the stream-synchronize wait.
struct HostSplit {
    double lookup_ms = 0.0, enqueue_ms = 0.0, sync_ms = 0.0;
    double total() const { return lookup_ms + enqueue_ms + sync_ms; }
    void add(const HostSplit & o) { lookup_ms += o.lookup_ms; enqueue_ms += o.enqueue_ms; sync_ms += o.sync_ms; }
};

struct ProfileInfo {
    bool tp2 = false;
    double ratio_small = 0.0;
    std::int32_t q_heads[2] = {0, 0};
    std::int32_t ff[2] = {0, 0};
    std::int32_t vocab[2] = {0, 0};
    int dev[2] = {-1, -1};
    bool fused_ffn = true;
    bool fp8 = false;  // MOFU_MUSE_FP8 prefill GEMMs
    std::string graph; // e.g. "on", "off (env)", "off (profile=1 stage stamps)", "failed -> eager"
    std::string ar;    // TP2 AllReduce transports, e.g. "fused-bf16+wide-q8"
};

class Profiler {
public:
    Profiler(Level level, int n_ranks, const int * devs) : level_(level), n_ranks_(n_ranks) {
        for (int r = 0; r < n_ranks_; ++r) {
            dev_[r] = devs[r];
            if (stages()) tl_[r].bind(devs[r]);
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, devs[r]) == hipSuccess) name_[r] = prop.name;
            if (name_[r].empty()) name_[r] = "gpu" + std::to_string(devs[r]);
        }
    }

    Level level() const noexcept { return level_; }
    bool stages() const noexcept { return level_ == Level::Stages; }
    RankTimeline * timeline(int r) noexcept { return stages() ? &tl_[r] : nullptr; }

    void begin_forward() {
        t0_ = Clock::now();
        for (int r = 0; r < n_ranks_; ++r) {
            tl_[r].begin();
            host_[r] = HostSplit{};
        }
    }

    // Called by the thread driving rank r (only that thread touches host_[r] during a forward).
    void host_split(int r, Clock::time_point t_begin, Clock::time_point t_lookup,
                    Clock::time_point t_enqueued, Clock::time_point t_synced) {
        host_[r].lookup_ms += ms_between(t_begin, t_lookup);
        host_[r].enqueue_ms += ms_between(t_lookup, t_enqueued);
        host_[r].sync_ms += ms_between(t_enqueued, t_synced);
    }

    void end_forward(Kind kind, std::uint32_t tokens) {
        const double wall = ms_between(t0_, Clock::now());
        auto & c = cls_[kind];
        ++c.forwards;
        c.tokens += tokens;
        c.wall_ms += wall;
        for (int r = 0; r < n_ranks_; ++r) c.rank[r].host.add(host_[r]);
        if (!stages()) return;

        for (int r = 0; r < n_ranks_; ++r) {
            if (!tl_[r].collect(segs_[r])) { ++c.event_errors; return; }
        }
        ++c.timed;
        for (int r = 0; r < n_ranks_; ++r) {
            auto & rk = c.rank[r];
            bars_[r].clear();
            double pre = 0.0;
            for (const auto & sg : segs_[r]) {
                rk.stage_ms[std::size_t(sg.stage)] += sg.ms;
                if (sg.stage == kAttnAllReduce || sg.stage == kFfnAllReduce) {
                    bars_[r].push_back(Barrier{sg.stage, pre, double(sg.ms)});
                    pre = 0.0;
                } else {
                    pre += sg.ms;
                }
            }
        }
        if (n_ranks_ != 2 || bars_[0].size() != bars_[1].size()) return;
        for (std::size_t i = 0; i < bars_[0].size(); ++i) {
            const auto & a = bars_[0][i];
            const auto & b = bars_[1][i];
            if (a.stage != b.stage) break;
            auto & B = c.bar[a.stage == kAttnAllReduce ? 0 : 1];
            ++B.calls;
            B.pre[0] += a.pre; B.pre[1] += b.pre;
            B.ar[0] += a.ar;   B.ar[1] += b.ar;
            B.xfer += std::min(a.ar, b.ar);
            B.skew += std::fabs(a.pre - b.pre);
            if (a.pre > b.pre) ++B.r0_slower;
        }
    }

    bool empty() const noexcept {
        for (const auto & c : cls_) if (c.forwards) return false;
        return true;
    }
    void clear() noexcept { cls_ = {}; }

    void print(std::FILE * f, const char * tag, const ProfileInfo & info) const {
        std::fprintf(f, "[mofu] muse-glimmer profile (%s) level=%d mode=%s", tag, int(level_), info.tp2 ? "tp2" : "single");
        if (info.tp2) {
            std::fprintf(f, " ratio_small=%.3f q_heads0=%d q_heads1=%d ff0=%d ff1=%d vocab0=%d vocab1=%d",
                         info.ratio_small, info.q_heads[0], info.q_heads[1], info.ff[0], info.ff[1],
                         info.vocab[0], info.vocab[1]);
        } else {
            std::fprintf(f, " q_heads=%d ff=%d vocab=%d", info.q_heads[0], info.ff[0], info.vocab[0]);
        }
        std::fprintf(f, " fused_ffn=%d fp8=%d graph=%s", info.fused_ffn ? 1 : 0, info.fp8 ? 1 : 0, info.graph.c_str());
        if (info.tp2) std::fprintf(f, " ar=%s", info.ar.c_str());
        std::fprintf(f, "\n");
        for (int r = 0; r < n_ranks_; ++r)
            std::fprintf(f, "[mofu]   r%d = gpu%d %s\n", r, dev_[r], name_[r].c_str());
        for (int k = 0; k < kKinds; ++k) print_kind(f, static_cast<Kind>(k), info);
    }

private:
    struct Barrier {
        std::uint8_t stage;
        double pre; // rank compute since the previous barrier (ms)
        double ar;  // AllReduce kernel time incl. spin wait for the peer (ms)
    };
    struct BarrierAcc {
        std::uint64_t calls = 0, r0_slower = 0;
        double pre[2] = {0.0, 0.0}, ar[2] = {0.0, 0.0};
        double xfer = 0.0; // sum of min(ar_r0, ar_r1): transfer + reduce once both arrived
        double skew = 0.0; // sum of |pre_r0 - pre_r1|
    };
    struct RankAcc {
        std::array<double, kStages> stage_ms{};
        HostSplit host;
        double gpu_sum() const {
            double s = 0.0;
            for (double v : stage_ms) s += v;
            return s;
        }
    };
    struct KindAcc {
        std::uint64_t forwards = 0, tokens = 0, timed = 0, event_errors = 0;
        double wall_ms = 0.0;
        RankAcc rank[2];
        BarrierAcc bar[2]; // 0 = attention, 1 = FFN
    };

    static double pct(double v, double total) { return total > 0.0 ? 100.0 * v / total : 0.0; }

    // r0 share that equalises both ranks, assuming time scales linearly with the assigned work.
    static double balanced_share(double w0, double w1, double t0, double t1) {
        if (w0 <= 0.0 || w1 <= 0.0 || t0 <= 0.0 || t1 <= 0.0) return 0.0;
        const double s0 = w0 / t0, s1 = w1 / t1; // work per ms
        return 100.0 * s0 / (s0 + s1);
    }

    void print_kind(std::FILE * f, Kind k, const ProfileInfo & info) const {
        const auto & c = cls_[k];
        if (!c.forwards) return;
        const double per = 1.0 / double(c.forwards);
        const double wall = c.wall_ms * per;
        const double tps = c.wall_ms > 0.0 ? double(c.tokens) * 1000.0 / c.wall_ms : 0.0;
        std::fprintf(f, "[mofu]   %s: forwards=%llu tokens=%llu (%.1f/fwd) total_wall=%.3f ms/fwd %.2f tok/s\n",
                     kKindNames[k], static_cast<unsigned long long>(c.forwards),
                     static_cast<unsigned long long>(c.tokens), double(c.tokens) * per, wall, tps);

        double host_max = 0.0;
        for (int r = 0; r < n_ranks_; ++r) {
            const auto & h = c.rank[r].host;
            host_max = std::max(host_max, h.total() * per);
            std::fprintf(f, "[mofu]     host r%d: lookup=%.3f enqueue=%.3f sync_wait=%.3f ms/fwd\n",
                         r, h.lookup_ms * per, h.enqueue_ms * per, h.sync_ms * per);
        }
        std::fprintf(f, "[mofu]     host outside rank work (%s, merge, verify heads): %.3f ms/fwd\n",
                     n_ranks_ == 2 ? "pool dispatch" : "call", wall - host_max);

        if (!c.timed) {
            if (c.event_errors)
                std::fprintf(f, "[mofu]     stage stamps failed (%llu forwards)\n",
                             static_cast<unsigned long long>(c.event_errors));
            return;
        }
        const double tper = 1.0 / double(c.timed);
        const double twall = wall; // timed forwards are the same population unless stamps failed
        if (n_ranks_ == 2) {
            std::fprintf(f, "[mofu]     %-18s %9s %7s %9s %7s\n", "stage", "r0 ms", "r0 %", "r1 ms", "r1 %");
        } else {
            std::fprintf(f, "[mofu]     %-18s %9s %7s\n", "stage", "ms", "%");
        }
        for (int s = 0; s < kStages; ++s) {
            if (n_ranks_ == 1 && (s == kAttnAllReduce || s == kFfnAllReduce)) continue;
            print_row(f, kStageNames[s], c.rank[0].stage_ms[std::size_t(s)] * tper, c.rank[1].stage_ms[std::size_t(s)] * tper, twall);
        }
        const double g0 = c.rank[0].gpu_sum() * tper, g1 = c.rank[1].gpu_sum() * tper;
        print_row(f, "sum(stages)", g0, g1, twall);
        print_row(f, "unaccounted", twall - g0, twall - g1, twall);
        if (c.event_errors)
            std::fprintf(f, "[mofu]     (stage stamps failed on %llu forwards; excluded from the table)\n",
                         static_cast<unsigned long long>(c.event_errors));

        if (n_ranks_ != 2) return;
        static constexpr const char * bar_names[2] = {"attn_allreduce", "ffn_allreduce"};
        for (int b = 0; b < 2; ++b) {
            const auto & B = c.bar[b];
            if (!B.calls) continue;
            const double xfer = B.xfer * tper;
            std::fprintf(f, "[mofu]     %s: calls=%.0f/fwd xfer~%.3f wait r0=%.3f r1=%.3f ms/fwd | "
                            "pre-barrier compute r0_compute=%.3f r1_compute=%.3f skew=%.3f ms/fwd "
                            "(r0 slower at %.1f%% of barriers)\n",
                         bar_names[b], double(B.calls) * tper, xfer,
                         B.ar[0] * tper - xfer, B.ar[1] * tper - xfer,
                         B.pre[0] * tper, B.pre[1] * tper, B.skew * tper,
                         pct(double(B.r0_slower), double(B.calls)));
        }

        const auto & s0 = c.rank[0].stage_ms;
        const auto & s1 = c.rank[1].stage_ms;
        const double a0 = (s0[kAttnNormQkv] + s0[kSwaAttn] + s0[kGlobalAttn] + s0[kWo]) * tper;
        const double a1 = (s1[kAttnNormQkv] + s1[kSwaAttn] + s1[kGlobalAttn] + s1[kWo]) * tper;
        const double f0 = (s0[kFfnNormGateUp] + s0[kFfnDown]) * tper;
        const double f1 = (s1[kFfnNormGateUp] + s1[kFfnDown]) * tper;
        const double l0 = s0[kLmHead] * tper, l1 = s1[kLmHead] * tper;
        auto bal = [&](const char * what, double t0, double t1, double w0, double w1) {
            std::fprintf(f, "[mofu]     balance %-9s r0=%.3f r1=%.3f ms/fwd (r0-r1=%+.3f) r0 work=%.1f%% "
                            "-> balanced r0 share ~%.1f%%\n",
                         what, t0, t1, t0 - t1, pct(w0, w0 + w1), balanced_share(w0, w1, t0, t1));
        };
        bal("attention", a0, a1, info.q_heads[0], info.q_heads[1]);
        bal("ffn", f0, f1, info.ff[0], info.ff[1]);
        bal("lm_head", l0, l1, info.vocab[0], info.vocab[1]);
    }

    void print_row(std::FILE * f, const char * name, double v0, double v1, double wall) const {
        if (n_ranks_ == 2) {
            std::fprintf(f, "[mofu]     %-18s %9.3f %6.1f%% %9.3f %6.1f%%\n", name, v0, pct(v0, wall), v1, pct(v1, wall));
        } else {
            std::fprintf(f, "[mofu]     %-18s %9.3f %6.1f%%\n", name, v0, pct(v0, wall));
        }
    }

    Level level_ = Level::Off;
    int n_ranks_ = 1;
    int dev_[2] = {-1, -1};
    std::string name_[2];
    Clock::time_point t0_{};
    RankTimeline tl_[2];
    HostSplit host_[2];
    std::vector<Segment> segs_[2];
    std::vector<Barrier> bars_[2];
    std::array<KindAcc, kKinds> cls_{};
};

} // namespace mg::prof
