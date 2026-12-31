#pragma once
// How a prompt of NemoChonk moves the experts it needs, and how --autotune and --reproducible choose that at load
// (OpKind::MoeTransfer; HIP-free, tests/nemochonk_cpu_test.cpp).
//
// A prompt batch runs the experts in VRAM where they are, and streams the others through a staging ring: a chunk of
// experts is copied in while the GPU runs the one before. MXFP4 files may also leave some cold experts to the CPU, which
// rounds their activations to Q8_32. The schedules differ in the experts per chunk and in that split:
//   stage_full      every staging place a chunk has (12 unless VRAM was short): the default
//   stage_half      half of them: more chunks, and the first one starts sooner
//   stage_quarter   a quarter of them
//   gpu_stream_all  MXFP4: every cold expert streamed, none left to the CPU
//   cpu_split_wide  MXFP4: half the streamed share of the default left to the CPU, in Q8_32 (LowBit8)
// Block formats (IQ2_XXS, Q3_K, Q4_K, ...) run on the GPU only: they have no CPU split to choose. Their prompt sums each
// route's partial in router order once the layer is done, so the chunking leaves every bit as it was. An MXFP4 prompt adds
// each chunk to the sums as it lands: another chunking or split gives other bits, the same on every run with that choice.
// So an MXFP4 schedule is chosen only where placement holds still (--placement frozen) and --reproducible is not given; with
// the mover running the default itself moves, and nothing is promoted over it.
//
// The timings come from a fixed replay: the same routes for every schedule (most of them to experts resident on GPU 0, a
// few to a fixed set of cold ones), through the streamed path of a few real layers, timed from the first copy to the last
// sum. It ranks the chunk sizes as real prompts do, but not the CPU split: a real prompt touches hundreds of cold experts
// with a few routes each, which a replay inside the time budget cannot. On a 2.3K-token MXFP4 prompt (frozen, one RX 9070 XT)
// cpu_split_wide ran 16% slower while the replay put it 8% ahead. So the split schedules run only where
// MOFU_NEMO_MOE_TRANSFER names them; that explicit choice wins over measurements and the cache. MOFU_NEMO_PREFILL_GPU_SHARE
// and _GPU_MIN fix the split, which then is not chosen at all; the cache key names that split (split_key), as it changes
// what the replay streams.
#include <rdna4/autotuner.hpp>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <system_error>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nc {
inline constexpr const char* kTransferIds[] = {"stage_full", "stage_half", "stage_quarter", "gpu_stream_all", "cpu_split_wide"};

// What a session does with the policy of prefill_stream_policy (prefill_policy.hpp). The default changes nothing.
struct TransferPlan {
    int stage_divisor = 1;    // Of the staging places a chunk may take.
    double share_scale = 1.0; // Of the streamed share of cold routes.
    bool stream_all = false;  // Every cold bucket streamed, whatever its size.
    bool operator==(const TransferPlan&) const = default;
};
inline std::optional<TransferPlan> transfer_plan(std::string_view id) {
    if (id == "stage_full") return TransferPlan{};
    if (id == "stage_half") return TransferPlan{2};
    if (id == "stage_quarter") return TransferPlan{4};
    if (id == "gpu_stream_all") return TransferPlan{1, 1.0, true};
    if (id == "cpu_split_wide") return TransferPlan{1, 0.5, false};
    return {};
}
// Experts a chunk takes, of the `capacity` places the session found room for.
constexpr int stage_batch(int capacity, const TransferPlan& p) noexcept { return std::max(1, capacity / std::max(1, p.stage_divisor)); }
// The share of cold routes streamed and the smallest bucket that is, after the plan.
struct StreamSplit {
    int min_bucket;
    double share;
};
constexpr StreamSplit apply_transfer(StreamSplit policy, const TransferPlan& p) noexcept {
    if (p.stream_all) return {1, 1.0};
    const double share = policy.share * p.share_scale;
    return {policy.min_bucket, share < 0.0 ? 0.0 : share > 1.0 ? 1.0 : share};
}

// MOFU_NEMO_PREFILL_GPU_MIN and MOFU_NEMO_PREFILL_GPU_SHARE as a session reads them (getenv values, null if unset): 0 and -1
// where a value is unset or not valid, which is what prefill_stream_policy takes for "no override".
struct SplitOverride {
    int min_bucket = 0;
    double share = -1.0;
    bool operator==(const SplitOverride&) const = default;
};
inline SplitOverride split_override(const char* min_bucket, const char* share) {
    SplitOverride s;
    if (min_bucket && *min_bucket) {
        const int parsed = std::atoi(min_bucket);
        if (parsed >= 1) s.min_bucket = parsed;
    }
    if (share && *share) {
        char* end = nullptr;
        const double parsed = std::strtod(share, &end);
        if (end != share && *end == '\0' && parsed >= 0.0 && parsed <= 1.0) s.share = parsed;
    }
    return s;
}
// What a cache key adds for that split: nothing without one, so a default load keeps its choices, and another word for each
// other split, so a choice timed with one split is never taken for another ("-min3-share0.5").
inline std::string split_key(const SplitOverride& s) {
    std::string key;
    if (s.min_bucket > 0) key += "-min" + std::to_string(s.min_bucket);
    if (s.share >= 0.0) {
        char text[32];
        const auto [end, error] = std::to_chars(text, text + sizeof(text), s.share);
        key += "-share" + (error == std::errc{} ? std::string(text, end) : std::string("set"));
    }
    return key;
}

struct TransferSetup {
    bool block_experts = false; // GPU only.
    bool streaming = true;      // Prompts of 64 tokens or more stream cold experts (--batch, MOFU_NEMO_PREFILL_STREAM).
    bool cold = true;           // Some routed expert has no GPU slot.
    bool dynamic = false;       // The mover runs: placement other than frozen.
    bool exact = false;         // MOFU_NEMO_EXACT keeps its own schedule.
    bool reproducible = false;
    bool split_env = false;     // MOFU_NEMO_PREFILL_GPU_SHARE or MOFU_NEMO_PREFILL_GPU_MIN set.
    bool overridden = false;    // MOFU_NEMO_MOE_TRANSFER names a schedule: only what cannot run is refused.
};

// stage_full is always there and always the default.
inline std::vector<rdna4::KernelCandidate> transfer_candidates(const TransferSetup& s) {
    using rdna4::KernelCandidate;
    using rdna4::PrecisionClass;
    // Why a schedule other than the default is left out, whatever it is.
    std::string all;
    if (!s.streaming) all = "prompts do not stream experts (batch below 64 tokens, MOFU_NEMO_PREFILL_STREAM=0 or no staging memory)";
    else if (!s.cold) all = "every routed expert has a GPU slot: nothing to transfer";
    else if (s.exact) all = "MOFU_NEMO_EXACT keeps its own schedule";
    else if (!s.block_experts && s.reproducible)
        all = "--reproducible keeps the default MXFP4 schedule: another one adds the chunks to the sums in another order";
    else if (!s.block_experts && s.dynamic && !s.overridden)
        all = "MXFP4 with the mover running: the default schedule itself moves with placement, so none is promoted over it "
              "(--placement frozen to tune it)";
    std::string split;
    if (s.block_experts) split = "block-format experts run on the GPU only: no CPU split to choose";
    else if (s.split_env) split = "MOFU_NEMO_PREFILL_GPU_SHARE / MOFU_NEMO_PREFILL_GPU_MIN set the CPU split";
    else if (!s.overridden) split = "the replay does not price the CPU split of a real prompt: only with MOFU_NEMO_MOE_TRANSFER";
    std::vector<KernelCandidate> list;
    const auto add = [&](const char* id, const char* label, PrecisionClass p, const std::string& refused) {
        KernelCandidate c;
        c.id = id, c.label = label, c.precision = p, c.is_default = list.empty();
        if (!c.is_default && !refused.empty()) c.eligible = false, c.ineligible_reason = refused;
        list.push_back(std::move(c));
    };
    add(kTransferIds[0], "every staging place in one chunk", PrecisionClass::BitExact, {});
    add(kTransferIds[1], "half the staging places per chunk", PrecisionClass::BitExact, all);
    add(kTransferIds[2], "a quarter of the staging places per chunk", PrecisionClass::BitExact, all);
    add(kTransferIds[3], "every cold MXFP4 expert streamed to the GPU", PrecisionClass::BitExact, !all.empty() ? all : split);
    add(kTransferIds[4], "a wider CPU share of the cold MXFP4 experts, activations in Q8_32", PrecisionClass::LowBit8,
        !all.empty() ? all : split);
    return list;
}

// MOFU_NEMO_MOE_TRANSFER as getenv gives it: empty if unset, else one of kTransferIds.
inline std::string transfer_override(const char* value) {
    if (!value || !*value) return {};
    if (!transfer_plan(value))
        throw std::invalid_argument(std::string("MOFU_NEMO_MOE_TRANSFER expects stage_full, stage_half, stage_quarter, gpu_stream_all or "
                                                "cpu_split_wide, not '") + value + "'");
    return value;
}
// Before anything is loaded: --reproducible and a schedule that rounds activations to 8 bits cannot both hold.
inline void reject_low_bit_transfer(std::string_view id, bool reproducible) {
    const auto list = transfer_candidates({});
    const auto it = std::find_if(list.begin(), list.end(), [&](const auto& c) { return c.id == id; });
    if (reproducible && it != list.end() && it->precision != rdna4::PrecisionClass::BitExact)
        throw std::invalid_argument("--reproducible conflicts with explicit LowBit8 override '" + std::string(id) +
                                    "' (nemochonk moe_transfer, MOFU_NEMO_MOE_TRANSFER): unset the override or drop --reproducible");
}

// The fixed routes of one layer's replay, [M][K]: in each token K - cold_each experts resident on GPU 0 and cold_each of a
// fixed set of cold ones, distinct within the token, the same for every schedule. Empty if the layer has too few of either.
inline std::vector<std::int32_t> transfer_routes(std::span<const int> hot, std::span<const int> cold, int M, int K, int cold_each) {
    const int warm = K - cold_each;
    if (M <= 0 || warm < 0 || cold_each < 0 || int(hot.size()) < warm || int(cold.size()) < cold_each || (!cold_each && !warm)) return {};
    std::vector<std::int32_t> ids(std::size_t(M) * std::size_t(K));
    for (int t = 0; t < M; ++t) {
        for (int k = 0; k < warm; ++k) ids[std::size_t(t) * K + k] = hot[std::size_t(t * warm + k) % hot.size()];
        for (int k = 0; k < cold_each; ++k) ids[std::size_t(t) * K + warm + k] = cold[std::size_t(t * cold_each + k) % cold.size()];
    }
    return ids;
}
} // namespace nc
