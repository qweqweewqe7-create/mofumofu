#pragma once
// NemoChonk decode-latency policies and the opt-in forward profiler (HIP-free; exercised by tests/nemochonk_cpu_test.cpp).
//
// Dual-GPU warm decode used to be slower than Single (27.2 vs 30.6 tok/s) because every MoE layer with at least one
// GPU1-resident route paid a fixed GPU1 round trip (thread wake + H2D + 2 kernels + D2H + flag) that the static cost
// model priced at ~33 us, while the measured WDDM round trip is several times that. With few CPU-cold routes the CPU
// finishes long before GPU1 answers, so the round trip became the critical path of 28 layers per token.
//
// Decode (M < kPrefillPeerMinTokens) GPU1 routes are now handled by:
//   MOFU_NEMO_DECODE_PEER      cost (default) static cost model with an RTT floor; deterministic (Frozen-safe)
//                              0 | off | cpu  fold every host-backed GPU1 route into the CPU path (Single numerics)
//                              1 | on | peer  always offload once the layer has >= MOFU_NEMO_DECODE_PEER_MIN routes
//                              auto           cost model fed with the measured EWMA round trip (timing dependent)
//   MOFU_NEMO_DECODE_PEER_MIN  minimum GPU1 routes before a layer is offloaded (default 2; 1 = legacy)
//   MOFU_NEMO_PEER_RTT_US      round-trip floor used by the cost model (default 150 us; 0 = legacy static model)
// Without host backing GPU1 stays the only executor of its routes and is always offloaded.
#include "prefill_policy.hpp"
#include "verify_policy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <istream>
#include <string_view>
#include <utility>
#include <vector>

namespace nc {

enum class DecodePeer { Cost, Off, On, Auto };

struct DecodePeerPolicy {
    DecodePeer mode = DecodePeer::Cost;
    int min_routes = 2;
    double rtt_floor_us = 700.0;
};

constexpr bool parse_decode_peer(std::string_view s, DecodePeer& out) noexcept {
    if (s.empty() || s == "cost") { out = DecodePeer::Cost; return true; }
    if (s == "0" || s == "off" || s == "cpu") { out = DecodePeer::Off; return true; }
    if (s == "1" || s == "on" || s == "peer") { out = DecodePeer::On; return true; }
    if (s == "auto") { out = DecodePeer::Auto; return true; }
    out = DecodePeer::Cost;
    return false;
}

constexpr const char* decode_peer_name(DecodePeer p) noexcept {
    return p == DecodePeer::Off ? "0" : p == DecodePeer::On ? "1" : p == DecodePeer::Auto ? "auto" : "cost";
}

// How one decode-class token (M < kPrefillPeerMinTokens; evaluated per token) treats its GPU1 routes.
constexpr PeerRoute decode_peer_route(const DecodePeerPolicy& p, int peer_routes, bool host_backed) noexcept {
    if (peer_routes <= 0) return PeerRoute::Fold;
    if (!host_backed) return PeerRoute::Offload;
    if (p.mode == DecodePeer::Off || peer_routes < p.min_routes) return PeerRoute::Fold;
    if (p.mode == DecodePeer::On) return PeerRoute::Offload;
    return PeerRoute::CostModel;
}

// Round trip handed to HeterogeneousLayerCost::admit: never below the floor; the measured EWMA only where timing
// dependent scheduling is allowed (Auto, or non-Frozen placement).
constexpr double decode_peer_roundtrip(const DecodePeerPolicy& p, bool timing_allowed, double measured_us) noexcept {
    const double m = (timing_allowed || p.mode == DecodePeer::Auto) ? measured_us : 0.0;
    return m > p.rtt_floor_us ? m : p.rtt_floor_us;
}

// Parses a non-negative integer environment value (microseconds, counts). Returns def when unset or invalid.
inline long env_long(const char* key, long def, long lo, long hi) {
    const char* v = std::getenv(key);
    if (!v || !*v) return def;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end || n < lo || n > hi) {
        std::fprintf(stderr, "[mofu] %s=%s ignored (expects %ld..%ld), using %ld\n", key, v, lo, hi, def);
        return def;
    }
    return n;
}

inline DecodePeerPolicy decode_peer_policy_from_env() {
    DecodePeerPolicy p;
    if (const char* v = std::getenv("MOFU_NEMO_DECODE_PEER"); v && !parse_decode_peer(v, p.mode))
        std::fprintf(stderr, "[mofu] MOFU_NEMO_DECODE_PEER=%s not recognised (cost|0|1|auto), using cost\n", v);
    p.min_routes = int(env_long("MOFU_NEMO_DECODE_PEER_MIN", p.min_routes, 1, 10));
    p.rtt_floor_us = double(env_long("MOFU_NEMO_PEER_RTT_US", long(p.rtt_floor_us), 0, 100000));
    return p;
}

inline constexpr int kMtpLayer = 40;

using ExpertProfileRows = std::vector<std::pair<int, int>>;

// Accept the scheduler's text and binary formats, including profiles exported
// with a forty-first layer. Keep the same hottest-first order for both caches.
inline bool read_expert_profile(std::istream& in, int layers, int experts, ExpertProfileRows& rows) {
    ExpertProfileRows ranked;
    std::vector<bool> seen(size_t(layers + 1) * experts);
    auto append = [&](unsigned layer, unsigned expert) {
        if (layer > unsigned(layers) || expert >= unsigned(experts)) return false;
        const size_t id = size_t(layer) * experts + expert;
        if (seen[id]) return false;
        seen[id] = true;
        ranked.emplace_back(int(layer), int(expert));
        return true;
    };
    if (in.peek() == 'S') {
        char magic[4];
        uint32_t h[5];
        if (!in.read(magic, sizeof magic) || std::string_view(magic, 4) != "STRP" ||
            !in.read(reinterpret_cast<char*>(h), sizeof h) || h[0] != 1 ||
            (h[1] != unsigned(layers) && h[1] != unsigned(layers + 1)) ||
            h[2] != unsigned(experts) || h[4] > h[3] || h[3] > size_t(h[1]) * experts) return false;
        for (unsigned i = 0; i < h[4]; ++i) {
            uint16_t pair[2];
            if (!in.read(reinterpret_cast<char*>(pair), sizeof pair) ||
                pair[0] >= h[1] || !append(pair[0], pair[1])) return false;
        }
        if (in.peek() != EOF) return false;
    } else {
        unsigned layer, expert;
        while (in >> std::ws && !in.eof())
            if (!(in >> layer >> expert) || !append(layer, expert)) return false;
    }
    if (ranked.empty()) return false;
    rows = std::move(ranked);
    return true;
}

struct DraftExpertRanking {
    std::vector<int> experts;
    int profiled = 0;
};

// Profile rows are already in frequency order. Use the draft router's learned
// bias for unobserved experts, with expert ID as a deterministic tie-breaker.
inline DraftExpertRanking rank_draft_experts(const ExpertProfileRows& profile, std::span<const float> bias) {
    DraftExpertRanking result;
    result.experts.reserve(bias.size());
    std::vector<bool> seen(bias.size());
    for (const auto& [layer, expert] : profile) {
        if (layer != kMtpLayer || expert < 0 || size_t(expert) >= bias.size() || seen[expert]) continue;
        seen[expert] = true;
        result.experts.push_back(expert);
    }
    result.profiled = static_cast<int>(result.experts.size());
    for (int expert = 0; size_t(expert) < bias.size(); ++expert)
        if (!seen[expert]) result.experts.push_back(expert);
    auto finite_bias = [](float v) { return (std::bit_cast<uint32_t>(v) & 0x7f800000u) != 0x7f800000u; };
    std::stable_sort(result.experts.begin() + result.profiled, result.experts.end(), [&](int a, int b) {
        const bool a_finite = finite_bias(bias[a]), b_finite = finite_bias(bias[b]);
        if (a_finite != b_finite) return a_finite;
        return a_finite && bias[a] > bias[b];
    });
    return result;
}

constexpr int auto_draft_experts(int capacity, bool secondary) noexcept {
    return secondary ? std::min(256, capacity / 8) : 0;
}

enum class DenseStage { HcNorm, ProjQkv, SsmConvGdp, MqaAttn, SharedDenseFfn, LatentUp, RouterHandoff, Gpu0Moe,
                       IndexerScores, IndexerSelect, Count }; // The last two are parts of MqaAttn.

#if defined(__HIPCC__)
#define NC_GDP_HD __host__ __device__
#else
#define NC_GDP_HD
#endif
NC_GDP_HD inline float gdp_log_decay(float alpha, float bias, float a, float decay_min) {
    const float x = alpha + bias;
    const float softplus = x > 20.0f ? x : ::log1pf(::expf(x));
    const float g = softplus * a;
    return decay_min < 0.0f ? ::fminf(::fmaxf(g, decay_min), 0.0f) : g;
}
NC_GDP_HD inline float gdp_beta(float raw) {
    return 1.0f / (1.0f + ::expf(-raw));
}
#undef NC_GDP_HD

// ---- MOFU_NEMO_PROFILE=1/2: printed on session reset / destruction ----
struct LayerProfile {
    enum Lane { Cpu, Gpu0, Stream, Gpu1, LaneCount };
    double gpu0_ms = 0, gpu0_residual_ms = 0, gpu1_wait_ms = 0, cpu_ms = 0, reduce_ms = 0;
    double host_reduce_ms = 0;
    double gpu0_local_ms = 0, gpu1_peer_ms = 0, stream_ms = 0;
    double stream_pack_ms = 0, stream_dma_wait_ms = 0, stream_h2d_ms = 0, stream_gpu_ms = 0;
    std::uint64_t calls = 0, gpu0_hits = 0, gpu1_hits = 0, cpu_misses = 0;
    std::uint64_t gpu1_dispatches = 0, gpu1_skipped_to_cpu = 0;
    double rtt_us_sum = 0;
    std::uint64_t rtt_samples = 0;
    std::array<double, LaneCount> done_ms{};
    std::array<std::uint64_t, LaneCount> done_samples{}, critical{};

    void completions(const std::array<double, LaneCount>& elapsed) {
        int last = -1;
        for (int i = 0; i < int(elapsed.size()); ++i) {
            if (elapsed[i] < 0) continue;
            done_ms[i] += elapsed[i];
            ++done_samples[i];
            if (last < 0 || elapsed[i] > elapsed[last]) last = i;
        }
        if (last >= 0) ++critical[last];
    }
};

struct ClassProfile {
    std::vector<LayerProfile> layers;
    double lm_head_sync_ms = 0, embed_ms = 0, embed_host_ms = 0, total_ms = 0, dense_ms = 0;
    std::array<double, size_t(DenseStage::Count)> dense_stages{};
    bool detailed = false;
    std::uint64_t forwards = 0, tokens = 0;
};

struct MtpProfile {
    double total_ms = 0, eh_attn_shared_ms = 0, cpu_moe_ms = 0, post_moe_ms = 0, lm_head_ms = 0;
    double gpu0_moe_ms = 0, gpu1_wait_ms = 0;
    double verify_ms = 0, rollback_ms = 0, round_total_ms = 0;
    std::uint64_t calls = 0, accepted = 0, m2_rounds = 0, rollbacks = 0, committed_tokens = 0;
    std::uint64_t gpu0_routes = 0, gpu1_routes = 0, cpu_routes = 0;
};

// DFlash-2 rounds (MOFU_NEMO_PROFILE=1): drafts, their width, acceptance and the arm of each round.
struct Df2Profile {
    double flush_ms = 0, draft_ms = 0, verify_ms = 0, round_ms = 0;
    std::uint64_t flushed_rows = 0, drafts = 0, rounds = 0, skipped = 0, drafted = 0, accepted = 0, committed = 0;
    std::array<std::uint64_t, kVerifyMax + 1> width{}; // rounds by verified rows
    std::array<std::uint64_t, 3> arm{};               // rounds by arm: plain, MTP, DFlash-2
};

class NemoProfiler {
public:
    // One class per forward kind, and one per verification width: Verify is the two-row class (native MTP), Verify + M - 2 the
    // M-row one.
    enum Class { Decode = 0, Prefill = 1, Replay = 2, Verify = 3, kClasses = Verify + kVerifyMax - 1 };

    void init(int n_layers) {
        for (auto& c : cls_) c.layers.assign(std::size_t(n_layers), {});
    }
    static constexpr Class verify(int M) noexcept { return Class(Verify + std::clamp(M, 2, kVerifyMax) - 2); }
    static constexpr Class classify(ForwardKind kind, int M) noexcept {
        switch (kind) {
        case ForwardKind::Decode: return Decode;
        case ForwardKind::Verify: return verify(M);
        case ForwardKind::Prefill: return Prefill;
        case ForwardKind::Replay: break;
        }
        return Replay;
    }
    static constexpr const char* name(int c) noexcept {
        constexpr const char* names[kClasses] = {"decode", "prefill", "replay", "verify2", "verify3", "verify4",
                                                 "verify5", "verify6", "verify7", "verify8"};
        return c >= 0 && c < kClasses ? names[c] : "?";
    }
    ClassProfile& at(Class c) { return cls_[c]; }
    MtpProfile& mtp() { return mtp_; }
    Df2Profile& df2() { return df2_; }
    bool empty() const {
        for (const auto& c : cls_) if (c.forwards) return false;
        return mtp_.calls == 0 && df2_.drafts == 0 && df2_.rounds == 0;
    }
    static void clear(ClassProfile& c) {
        auto layers = std::move(c.layers);
        std::fill(layers.begin(), layers.end(), LayerProfile{});
        c = ClassProfile{};
        c.layers = std::move(layers);
    }
    void clear() {
        for (auto& c : cls_) clear(c);
        mtp_ = {};
        df2_ = {};
    }

    void add(Class cls, const ClassProfile& sample) {
        auto& c = cls_[cls];
        for (std::size_t i = 0; i < c.layers.size(); ++i) accumulate(c.layers[i], sample.layers[i]);
        c.lm_head_sync_ms += sample.lm_head_sync_ms;
        c.embed_ms += sample.embed_ms;
        c.embed_host_ms += sample.embed_host_ms;
        c.total_ms += sample.total_ms;
        c.dense_ms += sample.dense_ms;
        c.detailed |= sample.detailed;
        for (size_t i = 0; i < c.dense_stages.size(); ++i) c.dense_stages[i] += sample.dense_stages[i];
        c.forwards += sample.forwards;
        c.tokens += sample.tokens;
    }

    void print(std::FILE* f, const char* tag) const {
        const auto names = [](int c) { return name(c); };
        for (int ci = 0; ci < kClasses; ++ci) {
            const auto& c = cls_[ci];
            if (!c.forwards) continue;
            const double per = 1.0 / double(c.forwards);
            LayerProfile sum;
            for (const auto& lp : c.layers) accumulate(sum, lp);
            using enum LayerProfile::Lane;
            std::fprintf(f, "[mofu] nemochonk profile (%s) %s: forwards=%llu tokens=%llu total=%.3f ms/fwd "
                            "ms/tok=%.3f gpu1_rtt=%.1f us (%llu samples)\n",
                         tag, names(ci), count(c.forwards), count(c.tokens), c.total_ms * per,
                         average(c.total_ms, c.tokens), average(sum.rtt_us_sum, sum.rtt_samples), count(sum.rtt_samples));
            const auto& crit = sum.critical;
            if (c.detailed) {
                std::fprintf(f, "[mofu]   %s GPU0 ms/fwd:", names(ci));
                constexpr const char* labels[] = {"hc_norm_ms", "proj_qkv_ms", "ssm_conv_gdp_ms", "mqa_attn_ms",
                    "shared_dense_ffn_ms", "latent_up_ms", "router_handoff_ms", "gpu0_moe_ms",
                    "indexer_scores_ms", "indexer_select_ms"};
                static_assert(std::size(labels) == size_t(DenseStage::Count));
                for (size_t i = 0; i < c.dense_stages.size(); ++i)
                    std::fprintf(f, " %s=%.3f", labels[i], c.dense_stages[i] * per);
                std::fputc('\n', f);
            }
            if (ci == Prefill) {
                std::fprintf(f, "[mofu]   prefill ms/fwd: embed_ms=%.3f dense_non_moe_ms=%.3f gpu0_local_ms=%.3f "
                                "stage2_stream_ms=%.3f stream_host_pack_ms=%.3f stream_dma_wait_ms=%.3f "
                                "stream_h2d_ms=%.3f stream_gpu0_ms=%.3f gpu1_peer_ms=%.3f cpu_moe_ms=%.3f reduce_ms=%.3f "
                                "lm_head_sync_ms=%.3f embed_host_ms=%.3f host_reduce_ms=%.3f\n",
                             c.embed_ms * per, c.dense_ms * per, sum.gpu0_local_ms * per,
                             sum.stream_ms * per, sum.stream_pack_ms * per, sum.stream_dma_wait_ms * per,
                             sum.stream_h2d_ms * per, sum.stream_gpu_ms * per, sum.gpu1_peer_ms * per, sum.cpu_ms * per,
                             sum.reduce_ms * per, c.lm_head_sync_ms * per, c.embed_host_ms * per, sum.host_reduce_ms * per);
                std::fprintf(f, "[mofu]   prefill MoE: crit_cpu=%llu crit_gpu0_stream=%llu crit_gpu1=%llu "
                                "(crit_gpu0_local=%llu, crit_gpu0_staged=%llu) "
                                "hits/fwd gpu0=%.0f gpu1=%.0f cpu=%.0f\n",
                             count(crit[Cpu]), count(crit[Gpu0] + crit[Stream]), count(crit[Gpu1]),
                             count(crit[Gpu0]), count(crit[Stream]), double(sum.gpu0_hits) * per,
                             double(sum.gpu1_hits) * per, double(sum.cpu_misses) * per);
                std::fprintf(f, "[mofu]   prefill MoE completion offsets from layer handoff "
                                "(mean ms/active lane, -1 = no work):\n");
                for (std::size_t il = 0; il < c.layers.size(); ++il) {
                    const auto& l = c.layers[il];
                    if (!l.calls) continue;
                    auto done = [&](int i) {
                        return l.done_samples[i] ? average(l.done_ms[i], l.done_samples[i]) : -1.0;
                    };
                    std::fprintf(f, "[mofu]   blk.%zu calls=%llu gpu0_done_ms=%.3f stream_done_ms=%.3f "
                                    "cpu_done_ms=%.3f gpu1_done_ms=%.3f "
                                    "crit_cpu=%llu crit_gpu0_stream=%llu crit_gpu1=%llu "
                                    "(crit_gpu0_local=%llu, crit_gpu0_staged=%llu)\n",
                                 il, count(l.calls), done(Gpu0), done(Stream), done(Cpu), done(Gpu1),
                                 count(l.critical[Cpu]), count(l.critical[Gpu0] + l.critical[Stream]), count(l.critical[Gpu1]),
                                 count(l.critical[Gpu0]), count(l.critical[Stream]));
                }
                continue;
            }

            std::fprintf(f, "[mofu]   %s ms/fwd: embed_ms=%.3f non_moe_dense_ms=%.3f moe_gpu0_wait_ms=%.3f "
                            "moe_cpu_ms=%.3f moe_gpu1_wait_ms=%.3f lm_head_sync_ms=%.3f "
                            "crit_cpu=%llu crit_gpu1=%llu crit_gpu0=%llu\n",
                         names(ci), c.embed_ms * per, c.dense_ms * per, (sum.gpu0_ms + sum.gpu0_residual_ms) * per,
                         sum.cpu_ms * per, sum.gpu1_wait_ms * per, c.lm_head_sync_ms * per,
                         count(crit[Cpu]), count(crit[Gpu1]), count(crit[Gpu0]));
            std::fprintf(f, "[mofu]   layer  calls   gpu0_ms gpu1_wait_ms   cpu_ms reduce_ms  gpu0_hits gpu1_hits "
                            "cpu_misses gpu1_disp gpu1_to_cpu gpu1_rtt_us   (ms and routes per forward)\n");
            auto row = [&](const char* name, const LayerProfile& l) {
                std::fprintf(f, "[mofu]   %5s %6llu %9.4f %12.4f %8.4f %9.4f %10.2f %9.2f %10.2f %9.2f %11.2f %11.1f\n",
                             name, count(l.calls), l.gpu0_ms * per, l.gpu1_wait_ms * per, l.cpu_ms * per,
                             l.reduce_ms * per, double(l.gpu0_hits) * per, double(l.gpu1_hits) * per,
                             double(l.cpu_misses) * per, double(l.gpu1_dispatches) * per,
                             double(l.gpu1_skipped_to_cpu) * per, average(l.rtt_us_sum, l.rtt_samples));
            };
            for (std::size_t il = 0; il < c.layers.size(); ++il) {
                if (!c.layers[il].calls) continue;
                char name[32];
                std::snprintf(name, sizeof(name), "%zu", il);
                row(name, c.layers[il]);
            }
            row("sum", sum);
        }

        print_df2(f, tag);
        const auto& m = mtp_;
        if (!m.calls) return;
        std::fprintf(f, "[mofu] nemochonk profile (%s) mtp blk.40: mtp_calls=%llu mtp_accepted=%llu "
                        "mtp_accept_rate=%.2f%% (ms/draft) mtp_total_ms=%.3f mtp_eh_attn_shared_ms=%.3f "
                        "mtp_cpu_moe_ms=%.3f mtp_post_moe_ms=%.3f mtp_lm_head_ms=%.3f "
                        "mtp_gpu0_moe_ms=%.3f mtp_gpu1_wait_ms=%.3f routes/draft gpu0=%.2f gpu1=%.2f cpu=%.2f\n",
                     tag, count(m.calls), count(m.accepted), average(100.0 * double(m.accepted), m.calls),
                     average(m.total_ms, m.calls), average(m.eh_attn_shared_ms, m.calls),
                     average(m.cpu_moe_ms, m.calls), average(m.post_moe_ms, m.calls), average(m.lm_head_ms, m.calls),
                     average(m.gpu0_moe_ms, m.calls), average(m.gpu1_wait_ms, m.calls),
                     average(double(m.gpu0_routes), m.calls), average(double(m.gpu1_routes), m.calls),
                     average(double(m.cpu_routes), m.calls));
        if (!m.m2_rounds) return;
        std::fprintf(f, "[mofu]   M=2 rounds=%llu rejected=%llu committed_tokens=%llu "
                        "m2_verify_ms=%.3f m2_rollback_ms=%.3f m2_round_total_ms=%.3f (ms/round, rollback per reject) "
                        "ms/accepted_tok=%.3f (all committed tokens)",
                     count(m.m2_rounds), count(m.rollbacks), count(m.committed_tokens),
                     average(m.verify_ms, m.m2_rounds), average(m.rollback_ms, m.rollbacks),
                     average(m.round_total_ms, m.m2_rounds), average(m.round_total_ms, m.committed_tokens));
        if (cls_[Decode].tokens)
            std::fprintf(f, " vs M=1 ms/tok=%.3f", average(cls_[Decode].total_ms, cls_[Decode].tokens));
        std::fputc('\n', f);
    }

    void print_df2(std::FILE* f, const char* tag) const {
        const auto& d = df2_;
        if (!d.drafts && !d.rounds) return;
        std::fprintf(f, "[mofu] nemochonk profile (%s) dflash2: arms plain=%llu mtp=%llu df2=%llu drafts=%llu skipped=%llu "
                        "draft_ms=%.3f flush_ms/row=%.4f flushed_rows=%llu (ms/draft)\n",
                     tag, count(d.arm[0]), count(d.arm[1]), count(d.arm[2]), count(d.drafts), count(d.skipped),
                     average(d.draft_ms, d.drafts), average(d.flush_ms, d.flushed_rows), count(d.flushed_rows));
        if (!d.rounds) return;
        std::fprintf(f, "[mofu]   df2 rounds=%llu drafted=%llu accepted=%llu accept_rate=%.2f%% tok/round=%.3f "
                        "verify_ms=%.3f round_ms=%.3f ms/tok=%.3f widths",
                     count(d.rounds), count(d.drafted), count(d.accepted), average(100.0 * double(d.accepted), d.drafted),
                     average(double(d.committed), d.rounds), average(d.verify_ms, d.rounds), average(d.round_ms, d.rounds),
                     average(d.round_ms, d.committed));
        for (std::size_t m = 2; m < d.width.size(); ++m)
            if (d.width[m]) std::fprintf(f, " M%zu=%llu", m, count(d.width[m]));
        if (cls_[Decode].tokens)
            std::fprintf(f, " vs M=1 ms/tok=%.3f", average(cls_[Decode].total_ms, cls_[Decode].tokens));
        std::fputc('\n', f);
    }

private:
    static unsigned long long count(std::uint64_t n) { return static_cast<unsigned long long>(n); }
    static double average(double sum, std::uint64_t n) { return n ? sum / double(n) : 0.0; }

    static void accumulate(LayerProfile& dst, const LayerProfile& l) {
        dst.gpu0_ms += l.gpu0_ms;
        dst.gpu0_residual_ms += l.gpu0_residual_ms;
        dst.gpu1_wait_ms += l.gpu1_wait_ms;
        dst.cpu_ms += l.cpu_ms;
        dst.reduce_ms += l.reduce_ms;
        dst.host_reduce_ms += l.host_reduce_ms;
        dst.gpu0_local_ms += l.gpu0_local_ms;
        dst.gpu1_peer_ms += l.gpu1_peer_ms;
        dst.stream_ms += l.stream_ms;
        dst.stream_pack_ms += l.stream_pack_ms;
        dst.stream_dma_wait_ms += l.stream_dma_wait_ms;
        dst.stream_h2d_ms += l.stream_h2d_ms;
        dst.stream_gpu_ms += l.stream_gpu_ms;
        dst.gpu0_hits += l.gpu0_hits;
        dst.gpu1_hits += l.gpu1_hits;
        dst.cpu_misses += l.cpu_misses;
        dst.gpu1_dispatches += l.gpu1_dispatches;
        dst.gpu1_skipped_to_cpu += l.gpu1_skipped_to_cpu;
        dst.calls += l.calls;
        dst.rtt_us_sum += l.rtt_us_sum;
        dst.rtt_samples += l.rtt_samples;
        for (std::size_t i = 0; i < dst.critical.size(); ++i) {
            dst.critical[i] += l.critical[i];
            dst.done_ms[i] += l.done_ms[i];
            dst.done_samples[i] += l.done_samples[i];
        }
    }

    std::array<ClassProfile, kClasses> cls_;
    MtpProfile mtp_;
    Df2Profile df2_;
};

} // namespace nc
