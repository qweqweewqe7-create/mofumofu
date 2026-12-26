#pragma once
// NemoChonk GPU1 peer routing policy for multi-token prefill (HIP-free; exercised by tests/nemochonk_cpu_test.cpp).
//
// MOFU_NEMO_PREFILL_PEER selects what happens to GPU1-resident expert routes when M >= kPrefillPeerMinTokens:
//   0 | off | cpu  (default) fold them into the batched AVX-512 / AVX2 CPU gemm_nt path whenever the expert has
//                  mmap host backing. Dual prefill then schedules exactly like Single prefill (bit-identical logits)
//                  and avoids a full M x latent H2D + per-route D2H over the secondary PCIe link per MoE layer.
//   1 | on | peer  always dispatch them to GPU1 (forced split).
//   auto           the static HeterogeneousLayerCost model decides (pre-beta behaviour; deterministic).
// Decode (M < kPrefillPeerMinTokens) is unaffected and keeps cost-model GPU1 peer dispatch.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <cstdio>
#include <string_view>

namespace nc {

enum class PrefillPeer { Off, On, Auto };
inline constexpr int kPrefillPeerMinTokens = 4;
inline constexpr int kPrefillGpuMin = 2;
inline constexpr double kPrefillGpuShare = 0.78;
inline constexpr double kExactPrefillGpuShare = 0.88;

constexpr double default_prefill_gpu_share(bool exact) noexcept {
    return exact ? kExactPrefillGpuShare : kPrefillGpuShare;
}

struct PrefillStreamPolicy {
    int min_bucket;
    double share;
};

constexpr PrefillStreamPolicy prefill_stream_policy(int M, bool exact, int min_override = 0,
                                                   double share_override = -1.0) noexcept {
    PrefillStreamPolicy p{kPrefillGpuMin, default_prefill_gpu_share(exact)};
    // Packing and DMA are per expert, while CPU workers can process tiny buckets in parallel.
    if (!exact && share_override < 0.0 && M < 512) {
        p.min_bucket = M <= 128 ? 4 : 3;
        p.share = M <= 128 ? 0.35 : 0.55;
    }
    if (min_override > 0) p.min_bucket = min_override;
    if (share_override >= 0.0) p.share = share_override;
    return p;
}

constexpr bool parse_prefill_peer(std::string_view s, PrefillPeer & out) noexcept {
    if (s.empty() || s == "0" || s == "off" || s == "cpu") { out = PrefillPeer::Off; return true; }
    if (s == "1" || s == "on" || s == "peer") { out = PrefillPeer::On; return true; }
    if (s == "auto") { out = PrefillPeer::Auto; return true; }
    out = PrefillPeer::Off;
    return false;
}

constexpr const char * prefill_peer_name(PrefillPeer p) noexcept {
    return p == PrefillPeer::On ? "1" : p == PrefillPeer::Auto ? "auto" : "0";
}

// How one MoE layer treats its GPU1 routes.
enum class PeerRoute { CostModel, Offload, Fold };

// Without host backing GPU1 is the only executor of its routes, so they are always offloaded.
constexpr PeerRoute peer_route(PrefillPeer policy, int M, bool host_backed, int peer_routes) noexcept {
    if (peer_routes <= 0) return PeerRoute::Fold;
    if (!host_backed) return PeerRoute::Offload;
    if (M < kPrefillPeerMinTokens || policy == PrefillPeer::Auto) return PeerRoute::CostModel;
    return policy == PrefillPeer::On ? PeerRoute::Offload : PeerRoute::Fold;
}

// MOFU_NEMO_PEER_PRECISION selects the arithmetic of GPU1 peer routes in multi-token prefill (M >= 4):
//   q8  (default) Q8_32 parity with the CPU fold path: GPU1 consumes the CPU's own Q8_32 activation blocks and
//                 re-quantizes the hidden layer per 32-block, so MOFU_NEMO_PREFILL_PEER=1 reproduces the
//                 MOFU_NEMO_PREFILL_PEER=0 / Single-GPU numerics (only float reduction order differs).
//   f32           legacy FP32 activations (what GPU0 resident experts use). Every GPU1-resident route then differs
//                 numerically from Single/PEER=0 (where the same route runs on the CPU in Q8_32); this is the only
//                 arithmetic difference between the two prefill schedules and the expected cause of the Wave 1
//                 p512 PEER=1 score drift (11.6691 vs 13.5363). MOFU_NEMO_PEER_CHECK=1 measures it per layer.
// Decode (M < 4) always uses FP32 peer kernels (latency path; unchanged).
enum class PeerPrecision { Q8, F32 };

constexpr bool parse_peer_precision(std::string_view s, PeerPrecision & out) noexcept {
    if (s.empty() || s == "q8" || s == "Q8" || s == "cpu") { out = PeerPrecision::Q8; return true; }
    if (s == "f32" || s == "F32" || s == "fp32") { out = PeerPrecision::F32; return true; }
    out = PeerPrecision::Q8;
    return false;
}

constexpr const char * peer_precision_name(PeerPrecision p) noexcept {
    return p == PeerPrecision::F32 ? "f32" : "q8";
}

// Whether one offloaded layer runs its GPU1 routes with Q8_32 parity kernels.
constexpr bool peer_uses_q8(PeerPrecision p, int M) noexcept {
    return p == PeerPrecision::Q8 && M >= kPrefillPeerMinTokens;
}

// Byte sizes of the Q8_32 staging buffers for [tokens, dim] activations (40-byte nc::Q8Block32 blocks).
constexpr size_t q8_32_bytes(size_t tokens, size_t dim) noexcept { return tokens * (dim / 32) * 40; }

// Bytes for pinned copies of experts: what was planned, or what a cap on all pins leaves after the staging buffers. In whole records.
constexpr size_t pin_budget(size_t planned, size_t cap, size_t staging, size_t record) noexcept {
    if (cap) planned = std::min(planned, cap > staging ? cap - staging : 0);
    return record ? planned / record * record : 0;
}

// Which experts to pin first. where(id): -2 = none of the routed layers', -1 = RAM only, otherwise a GPU. Those in RAM come first,
// the most used ones in front. Those in VRAM follow, the least used ones in front, as they are the first to leave it.
template <class Where>
std::vector<int> pin_order(std::span<const int> ranking, Where&& where) {
    std::vector<int> order;
    order.reserve(ranking.size());
    for (const int id : ranking)
        if (where(id) == -1) order.push_back(id);
    for (size_t i = ranking.size(); i-- > 0;)
        if (where(ranking[i]) >= 0) order.push_back(ranking[i]);
    return order;
}

struct PrefillBucket {
    int count;
    int residency;
};

struct PrefillBucketPlan {
    std::vector<int> local, peer, streamed, cpu;
    int local_routes = 0, peer_routes = 0, streamed_routes = 0, cpu_routes = 0;
};

// With no device cost table, use fixed route fractions and stable bucket-order ties.
inline PrefillBucketPlan plan_buckets(std::span<const PrefillBucket> buckets, bool peer_enabled,
                                     bool cap_peer, int stream_min, double stream_share) {
    PrefillBucketPlan plan;
    std::vector<int> cold;
    for (size_t i = 0; i < buckets.size(); ++i) {
        const auto& b = buckets[i];
        if (b.residency == 0) {
            plan.local.push_back(static_cast<int>(i));
            plan.local_routes += b.count;
        } else if (b.residency == 1 && peer_enabled) {
            plan.peer.push_back(static_cast<int>(i));
            plan.peer_routes += b.count;
        } else {
            cold.push_back(static_cast<int>(i));
        }
    }
    auto heaviest = [&](int a, int b) { return buckets[a].count > buckets[b].count; };
    if (cap_peer && plan.peer.size() > 8) {
        std::stable_sort(plan.peer.begin(), plan.peer.end(), heaviest);
        const int cap = static_cast<int>(std::round(plan.peer_routes * 0.60));
        int kept = 0;
        size_t split = 0;
        while (split < plan.peer.size() && kept < cap) kept += buckets[plan.peer[split++]].count;
        cold.insert(cold.end(), plan.peer.begin() + split, plan.peer.end());
        plan.peer.resize(split);
        plan.peer_routes = kept;
    }
    std::stable_sort(cold.begin(), cold.end(), heaviest);
    int cold_routes = 0;
    for (int b : cold) cold_routes += buckets[b].count;
    const int target = static_cast<int>(std::round(cold_routes * stream_share));
    for (int b : cold) {
        const int count = buckets[b].count;
        if (plan.streamed_routes < target && count >= stream_min) {
            plan.streamed.push_back(b);
            plan.streamed_routes += count;
        } else {
            plan.cpu.push_back(b);
            plan.cpu_routes += count;
        }
    }
    return plan;
}

// original[j] is the token-major route index of compact partial j.
inline bool build_route_csr(int M, int K, std::span<const int> original,
                            std::span<int> route_to_compact, std::span<int32_t> csr) {
    if (M < 0 || K <= 0) return false;
    const size_t routes = size_t(M) * K;
    if (route_to_compact.size() < routes || csr.size() < size_t(M) + 1 + original.size()) return false;
    std::fill_n(route_to_compact.data(), routes, -1);
    for (size_t j = 0; j < original.size(); ++j) {
        const size_t r = static_cast<size_t>(original[j]);
        if (r >= routes || route_to_compact[r] >= 0) return false;
        route_to_compact[r] = static_cast<int>(j);
    }
    int written = 0;
    for (int t = 0; t < M; ++t) {
        csr[t] = written;
        for (int r = 0; r < K; ++r) {
            const int compact = route_to_compact[t * K + r];
            if (compact >= 0) csr[M + 1 + written++] = compact;
        }
    }
    csr[M] = written;
    return true;
}

} // namespace nc
