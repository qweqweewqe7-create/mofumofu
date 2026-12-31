#pragma once
// What the prefill kernels of qwen4exp run in, and how --autotune and --reproducible choose it at load (HIP-free;
// tests/qwen4exp_cpu_test.cpp). Three groups of products choose apart: the dense products (int8 or FP16 WMMA), the
// mixers (FP8 or FP16 WMMA) and the routed and shared experts (FP8 or FP16 tiles). Decode has one kernel for each format.
#include <rdna4/autotuner.hpp>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qx {
// fast: kernels that give the same results bit for bit, only faster (MOFU_QWEN4_FAST_PREFILL=0 turns them off).
// fp8: the mixers in FP8 E4M3 (MOFU_QWEN4_FP8=0: everything in FP16, as before).
// dense8: the dense products (but those of the delta rule's gates, the router, keys, values and the indexer) in eight
// bits; int8: in INT8 with the int8 weights as they are (MOFU_QWEN4_INT8=0: in FP8, which rounds the weights again:
// faster, less exact). fp8_experts: the routed and shared experts in FP8, in tiles of 128 routes
// (MOFU_QWEN4_FP8_EXPERTS=0: FP16).
struct PrefillMode {
    bool fast = true;
    bool fp8 = true, dense8 = true, int8 = true, fp8_experts = true;
    bool eight() const { return fp8 || dense8 || fp8_experts; }
};

// From the switches as getenv gives them (null: unset). Only "0" turns a path off.
inline PrefillMode prefill_mode(const char* fast, const char* fp8, const char* int8, const char* fp8_experts) {
    const auto off = [](const char* v) { return v && std::string_view(v) == "0"; };
    PrefillMode m;
    m.fast = !off(fast);
    m.fp8 = m.dense8 = !off(fp8);
    m.int8 = m.dense8 && !off(int8);
    m.fp8_experts = m.fp8 && !off(fp8_experts);
    return m;
}

enum class PrefillGroup { Dense, Mixer, Experts };
inline const char* prefill_group_name(PrefillGroup g) { return g == PrefillGroup::Dense ? "dense" : g == PrefillGroup::Mixer ? "mixer" : "experts"; }

// The candidate an environment switch names for each group, empty where none is set. MOFU_QWEN4_FP8=0 names FP16 for all
// three groups and wins over the other two; any other value of it names the eight-bit kernel of each group that the
// other switches leave.
struct PrefillOverrides {
    std::string dense, mixer, experts;
    const char *dense_from = "", *mixer_from = "", *experts_from = ""; // The switch that set each one.
    const std::string& of(PrefillGroup g) const { return g == PrefillGroup::Dense ? dense : g == PrefillGroup::Mixer ? mixer : experts; }
    const char* source(PrefillGroup g) const { return g == PrefillGroup::Dense ? dense_from : g == PrefillGroup::Mixer ? mixer_from : experts_from; }
};

inline PrefillOverrides prefill_overrides(const char* fp8, const char* int8, const char* fp8_experts) {
    const auto set = [](const char* v) { return v && *v; };
    const auto zero = [](const char* v) { return std::string_view(v) == "0"; };
    PrefillOverrides o;
    if (set(fp8) && zero(fp8)) {
        o.dense = o.mixer = "fp16_wmma";
        o.experts = "fp16_experts";
        o.dense_from = o.mixer_from = o.experts_from = "MOFU_QWEN4_FP8";
        return o;
    }
    if (set(fp8)) {
        o.mixer = "fp8_wmma";
        o.dense = set(int8) && zero(int8) ? "fp8_wmma" : "int8_wmma";
        o.experts = set(fp8_experts) && zero(fp8_experts) ? "fp16_experts" : "fp8_experts";
        o.mixer_from = "MOFU_QWEN4_FP8";
        o.dense_from = set(int8) ? "MOFU_QWEN4_INT8" : "MOFU_QWEN4_FP8";
        o.experts_from = set(fp8_experts) ? "MOFU_QWEN4_FP8_EXPERTS" : "MOFU_QWEN4_FP8";
        return o;
    }
    if (set(int8)) o.dense = zero(int8) ? "fp8_wmma" : "int8_wmma", o.dense_from = "MOFU_QWEN4_INT8";
    if (set(fp8_experts)) o.experts = zero(fp8_experts) ? "fp16_experts" : "fp8_experts", o.experts_from = "MOFU_QWEN4_FP8_EXPERTS";
    return o;
}
inline PrefillOverrides prefill_overrides_from_env() {
    return prefill_overrides(std::getenv("MOFU_QWEN4_FP8"), std::getenv("MOFU_QWEN4_INT8"), std::getenv("MOFU_QWEN4_FP8_EXPERTS"));
}

inline bool low_bit_prefill(std::string_view id) { return id == "int8_wmma" || id == "fp8_wmma" || id == "fp8_experts"; }

// Before anything is loaded: --reproducible and a switch that asks for an eight-bit kernel cannot both hold.
inline void reject_low_bit_overrides(const PrefillOverrides& o, bool reproducible) {
    if (!reproducible) return;
    for (const auto g : {PrefillGroup::Dense, PrefillGroup::Mixer, PrefillGroup::Experts})
        if (low_bit_prefill(o.of(g)))
            throw std::invalid_argument("--reproducible conflicts with explicit LowBit8 override '" + o.of(g) + "' (qwen4exp prefill " +
                                        prefill_group_name(g) + ", " + o.source(g) + "): unset the override or drop --reproducible");
}

// The kernels of a group. mode: what the switches left (its default). why_not: empty if the eight-bit kernel can run, else why
// it cannot.
inline std::vector<rdna4::KernelCandidate> prefill_candidates(PrefillGroup g, const PrefillMode& mode, const std::string& why_not) {
    using rdna4::KernelCandidate;
    using rdna4::PrecisionClass;
    std::vector<KernelCandidate> list;
    const auto add = [&](const char* id, const char* label, PrecisionClass p, bool is_default, std::string refused = {}) {
        KernelCandidate c;
        c.id = id, c.label = label, c.precision = p, c.is_default = is_default;
        if (!refused.empty()) c.eligible = false, c.ineligible_reason = std::move(refused);
        list.push_back(std::move(c));
    };
    switch (g) {
    case PrefillGroup::Dense:
        add("int8_wmma", "INT8 WMMA with the int8 weights as they are, activations in blocks of 32", PrecisionClass::LowBit8,
            mode.dense8 && mode.int8, !why_not.empty() ? why_not : !mode.dense8 ? "MOFU_QWEN4_FP8=0" : !mode.int8 ? "MOFU_QWEN4_INT8=0" : "");
        // Rounds the int8 weights again: never taken on measurements alone, only where MOFU_QWEN4_INT8=0 asks for it.
        add("fp8_wmma", "FP8 E4M3 WMMA over the int8 weights rounded again", PrecisionClass::LowBit8, mode.dense8 && !mode.int8,
            !why_not.empty() ? why_not : !mode.dense8 ? "MOFU_QWEN4_FP8=0" : mode.int8 ? "less exact than int8_wmma; only with MOFU_QWEN4_INT8=0" : "");
        add("fp16_wmma", "FP16 WMMA", PrecisionClass::BitExact, !mode.dense8);
        break;
    case PrefillGroup::Mixer:
        add("fp8_wmma", "FP8 E4M3 WMMA, activations and the low-rank rows in 8 bits", PrecisionClass::LowBit8, mode.fp8,
            !why_not.empty() ? why_not : !mode.fp8 ? "MOFU_QWEN4_FP8=0" : "");
        add("fp16_wmma", "FP16 WMMA", PrecisionClass::BitExact, !mode.fp8);
        break;
    case PrefillGroup::Experts:
        add("fp8_experts", "FP8 E4M3 experts in tiles of 128 routes", PrecisionClass::LowBit8, mode.fp8_experts,
            !why_not.empty() ? why_not : !mode.fp8 ? "MOFU_QWEN4_FP8=0" : !mode.fp8_experts ? "MOFU_QWEN4_FP8_EXPERTS=0" : "");
        add("fp16_experts", "FP16 experts in tiles of 64 routes", PrecisionClass::BitExact, !mode.fp8_experts);
        break;
    }
    return list;
}

// The mode after the choice of a group. An empty id (nothing could run, or a measurement failed) keeps what was there.
inline void apply_prefill_choice(PrefillMode& m, PrefillGroup g, std::string_view id) {
    if (id.empty()) return;
    switch (g) {
    case PrefillGroup::Dense:
        m.dense8 = id != "fp16_wmma";
        m.int8 = id == "int8_wmma";
        break;
    case PrefillGroup::Mixer: m.fp8 = id == "fp8_wmma"; break;
    case PrefillGroup::Experts: m.fp8_experts = id == "fp8_experts"; break;
    }
}
// --reproducible: FP16 for every product of every layer, also those whose experts lie in host memory.
inline void bit_exact_prefill(PrefillMode& m) { m.fp8 = m.dense8 = m.int8 = m.fp8_experts = false; }
} // namespace qx
