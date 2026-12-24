#pragma once
// Generic dense decoder attention extensions that DenseDecoderDesc does not carry: sliding-window
// attention (mistral) and linear RoPE frequency scaling. HIP-free; `attn_window_start` is constexpr so
// HIP-Clang compiles it for device code (shared by backends/generic/kernels.hip and the CPU tests).

#include <rdna4/runtime/decoder_desc.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace gd {

// First key position a query at `pos` attends. sw <= 0 means full causal attention. Mirrors llama.cpp
// LLAMA_SWA_TYPE_STANDARD: key p0 is masked when pos - p0 >= sw, i.e. the window holds sw keys [pos-sw+1, pos].
constexpr std::int32_t attn_window_start(std::int32_t pos, std::int32_t sw) noexcept {
    return (sw > 0 && pos >= sw) ? pos - sw + 1 : 0;
}

struct DenseExt {
    std::int32_t sliding_window = 0; // 0 = full causal attention
    float rope_freq_scale = 1.0f;     // theta *= rope_freq_scale (1 / rope.scaling.factor)
    bool rope_scaling_unsupported = false; // yarn / longrope present: not applied
};

// num(key) -> std::optional<double>, str(key) -> std::string ("" when absent).
template <class Num, class Str>
DenseExt parse_dense_ext(std::string_view arch_name, rdna4::runtime::DenseArch arch, Num && num, Str && str) {
    DenseExt e;
    const std::string k = std::string(arch_name) + ".";
    // Only mistral GGUFs use SWA; llama.cpp ignores the key for llama / qwen2 / qwen3 (Qwen2 configs ship a
    // sliding_window with use_sliding_window = false), so honouring it there would break parity.
    if (arch == rdna4::runtime::DenseArch::Mistral) {
        if (const auto sw = num(k + "attention.sliding_window"); sw && *sw > 0)
            e.sliding_window = static_cast<std::int32_t>(*sw);
    }
    const std::string type = str(k + "rope.scaling.type");
    auto factor = num(k + "rope.scaling.factor");
    if (!factor) factor = num(k + "rope.scale_linear"); // legacy key
    if (type == "yarn" || type == "longrope") {
        e.rope_scaling_unsupported = true;
    } else if (type != "none" && factor && *factor > 0.0 && *factor != 1.0) {
        e.rope_freq_scale = static_cast<float>(1.0 / *factor);
    }
    return e;
}

} // namespace gd
