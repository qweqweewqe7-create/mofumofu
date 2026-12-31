#pragma once
// Header-only memory arithmetic shared by the engine, the planner (src/traits_gemma.cpp) and the unit test.
// Every device buffer the engine allocates is listed in ScratchLayout, so estimate and allocation agree.
#include "config.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace g4moe {
using Bytes = std::uint64_t;
inline constexpr Bytes kMiB = 1ull << 20;
inline constexpr Bytes kGiB = 1ull << 30;
inline constexpr int kQ8_1Bytes = 48;       // g4::block_q8_1 (fp32 d, fp32 s, pad, 32 int8)
inline constexpr int kFdMaxSplits = 64;     // FlashDecode partial buffer splits
inline constexpr int kMoeTileRows = 64;     // grouped expert GEMM row tile
// Fixed runtime allowance: HIP module images, graph objects and allocator rounding.
inline constexpr Bytes kRuntimeMargin = 192 * kMiB;

constexpr Bytes align256(Bytes b) { return (b + 255) / 256 * 256; }

struct ScratchLayout {
    unsigned batch = 0;
    Bytes tokens = 0, pos = 0;
    Bytes x = 0, proj = 0, rin = 0, pre2 = 0, mlp = 0, moe = 0;
    Bytes q = 0, att = 0, k = 0, v = 0;
    Bytes q8a = 0, q8f = 0, q8p = 0, q8m = 0, g = 0, u = 0;
    Bytes rlog = 0, ids = 0, wts = 0, dact = 0, groups = 0;
    Bytes h = 0, a = 0, e = 0, perm = 0, tiles = 0, counts = 0;
    Bytes logits = 0, fd = 0, argmax = 0;
    Bytes total() const {
        return tokens + pos + x + proj + rin + pre2 + mlp + moe + q + att + k + v + q8a + q8f + q8p + q8m + g + u +
               rlog + ids + wts + dact + groups + h + a + e + perm + tiles + counts + logits + fd + argmax;
    }
};

inline unsigned max_tiles(const Config& c, unsigned batch) {
    return batch * unsigned(c.n_used) / kMoeTileRows + unsigned(c.n_expert);
}

inline ScratchLayout scratch_layout(const Config& c, unsigned batch) {
    ScratchLayout s;
    const Bytes B = std::max(batch, unsigned(kMaxDecodeRows)), E = Bytes(c.n_embd), F = Bytes(c.ff);
    const Bytes EF = Bytes(c.expert_ff), Q = Bytes(c.max_q_dim()), KV = Bytes(c.max_kv_dim());
    const Bytes U = Bytes(c.n_used), V = Bytes(c.n_vocab);
    s.batch = unsigned(B);
    s.tokens = s.pos = align256(B * 4);
    s.x = s.proj = s.rin = s.pre2 = s.mlp = s.moe = align256(B * E * 4);
    s.q = s.att = align256(B * Q * 4);
    s.k = s.v = align256(B * KV * 4);
    s.q8a = align256(B * (std::max({Q, E, F}) / kQK) * kQ8_1Bytes);
    s.q8f = s.q8p = align256(B * (E / kQK) * kQ8_1Bytes);
    s.q8m = align256(B * (F / kQK) * kQ8_1Bytes);
    s.g = s.u = align256(B * F * 4);
    s.rlog = align256(B * Bytes(c.n_expert) * 4);
    s.ids = s.wts = align256(B * U * 4);
    s.dact = align256(Bytes(kMaxDecodeRows) * U * (EF / kQK) * kQ8_1Bytes);
    s.groups = align256(sizeof(DecodeGroups));
    if (batch > unsigned(kMaxDecodeRows)) {
        s.h = align256(B * U * 2 * EF * 4);
        s.a = align256(B * U * (EF / kQK) * kQ8_1Bytes);
        s.e = align256(B * U * E * 4);
        s.perm = align256(B * U * 4);
        s.tiles = align256(Bytes(max_tiles(c, unsigned(B))) * 4 * 4);
        s.counts = align256(Bytes(c.n_expert + 8) * 4 * 2);
    }
    s.logits = align256(V * kMaxDecodeRows * sizeof(float));
    s.fd = align256(Bytes(kFdMaxSplits) * kMaxDecodeRows * Bytes(c.n_head) * Bytes(c.head_dim_glb + 2) * 4);
    s.argmax = align256(4096 * 8 + 64);
    return s;
}

inline Bytes scratch_bytes(const Config& c, unsigned batch) {
    // Twice the pos/token rows (pinned step args are host memory) plus the fixed runtime margin.
    return scratch_layout(c, batch).total() + kRuntimeMargin;
}

// The oldest retained token is first overwritten at t_min + ring_cap.
// max_written_pos is exclusive and includes rejected verification rows.
inline constexpr bool swa_prefix_intact(unsigned keep, unsigned max_written_pos, unsigned swa_window,
                                        unsigned ring_cap) {
    if (!keep || keep > max_written_pos || !swa_window || !ring_cap) return false;
    const unsigned t_min = keep > swa_window ? keep - swa_window : 0;
    return max_written_pos - t_min <= ring_cap;
}

// KV cache in the head-major Q8_0 layout of backends/gemma4 (34 bytes per 32 values). SWA layers keep a ring of
// window + batch tokens, global single-V layers store one buffer.
inline Bytes kv_layer_bytes(const Config& c, int il, unsigned context, unsigned batch) {
    const auto& l = c.layers[std::size_t(il)];
    const Bytes cap = l.swa ? std::min<Bytes>(context, Bytes(c.n_swa) + std::max(batch, unsigned(kMaxDecodeRows)))
                            : Bytes(context);
    const Bytes bufs = (l.swa || !l.k_eq_v) ? 2 : 1;
    return bufs * Bytes(l.n_head_kv) * cap * (Bytes(l.head_dim) + Bytes(l.head_dim) / 32 * 2);
}
inline Bytes kv_bytes(const Config& c, unsigned context, unsigned batch) {
    Bytes total = 0;
    for (int il = 0; il < c.n_layer; ++il) total += align256(kv_layer_bytes(c, il, context, batch));
    return total;
}

inline std::size_t experts_fitting(const Config& c, Bytes budget) {
    const std::size_t all = std::size_t(c.n_layer) * std::size_t(c.n_expert);
    if (budget >= c.all_experts()) return all; // Layers of different formats: less than `all` slots of the largest.
    return std::min<std::size_t>(all, std::size_t(budget / c.expert_bytes()));
}

struct MemoryPlan {
    Bytes dense = 0, kv = 0, scratch = 0, experts_vram = 0, experts_host = 0, total_vram = 0;
    std::size_t resident = 0, total = 0;
    // dense + KV + scratch fit, and at least n_layer experts are resident. The layer placement (loader.hpp) may leave
    // tail layers with 0 resident experts (CPU-only, handled by the engine); the floor only keeps tiny budgets from
    // planning an almost GPU-less run and matches src/planner.cpp.
    bool fits = false;
};

// Splits a net device budget (already minus OS/display/driver reserves) between dense weights, KV, scratch and
// as many experts as fit. max_resident caps the resident experts (simulated caps, tests).
inline MemoryPlan plan_memory(const Config& c, Bytes dense, Bytes device_budget, unsigned context,
                              unsigned batch, std::size_t max_resident = SIZE_MAX) {
    MemoryPlan p;
    p.total = std::size_t(c.n_layer) * std::size_t(c.n_expert);
    p.dense = dense;
    p.kv = kv_bytes(c, context, batch);
    p.scratch = scratch_bytes(c, batch);
    const Bytes fixed = p.dense + p.kv + p.scratch;
    const Bytes room = device_budget > fixed ? device_budget - fixed : 0;
    p.resident = std::min(experts_fitting(c, room), max_resident);
    p.experts_vram = p.resident == p.total ? Bytes(c.all_experts()) : Bytes(p.resident) * c.expert_bytes();
    p.experts_host = Bytes(p.total - p.resident) * c.expert_bytes();
    p.total_vram = fixed + p.experts_vram;
    p.fits = device_budget >= fixed && p.resident >= std::size_t(c.n_layer);
    return p;
}

// The geometry the planner assumes when it only has a size-only index (no tensor directory).
inline Config default_a4b_config() {
    Config c;
    c.layers.resize(std::size_t(c.n_layer));
    for (int il = 0; il < c.n_layer; ++il) {
        auto& l = c.layers[std::size_t(il)];
        l.swa = (il + 1) % 6 != 0;
        l.k_eq_v = !l.swa;
        l.n_head_kv = l.swa ? 8 : 2;
        l.head_dim = l.swa ? c.head_dim_swa : c.head_dim_glb;
        l.rope_base = l.swa ? c.rope_base_swa : c.rope_base_glb;
    }
    return c;
}

} // namespace g4moe
