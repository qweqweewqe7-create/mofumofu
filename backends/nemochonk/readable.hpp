// GGUF files the engine reads. The planner refuses others before anything is loaded.
#pragma once
#include "../qwen4exp/readable.hpp"

#include <rdna4/plan.hpp>

#include <algorithm>
#include <map>
#include <string>
#include <string_view>

namespace nc {
struct ExpertFiles {
    bool blocks = false;     // Not all of them are MXFP4: one GPU runs them, as they are in the file.
    rdna4::Bytes record = 0; // Bytes of a slot in VRAM.
    rdna4::Bytes count = 0;  // Experts of all layers.
};
inline ExpertFiles expert_files(const rdna4::WeightIndex& w, unsigned experts) {
    ExpertFiles f;
    std::map<std::string_view, rdna4::Bytes> layers;
    for (const auto& t : w.tensors) {
        const std::string_view name = t.name;
        const auto at = std::max(name.find(".ffn_up_exps.weight") + 1, name.find(".ffn_down_exps.weight") + 1);
        if (!at || !experts) continue;
        f.blocks |= t.type != 39;
        layers[name.substr(0, at)] += (t.bytes / experts + 255) & ~rdna4::Bytes(255);
    }
    for (const auto& [layer, bytes] : layers) f.record = std::max(f.record, bytes);
    f.count = layers.size() * rdna4::Bytes(experts);
    return f;
}
// Matrices of the dense kernels: "attn_q" of "blk.3.attn_q.weight", empty for any other tensor.
inline std::string_view dense_matrix(std::string_view name) {
    if (!name.ends_with(".weight")) return {};
    name.remove_suffix(7);
    if (name.starts_with("blk.")) name.remove_prefix(std::min(name.size(), name.find('.', 4) + 1));
    for (const std::string_view known : {"output", "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "ffn_up", "ffn_down", "ffn_up_shexp",
                                         "ffn_down_shexp", "ffn_latent_up", "ffn_latent_down"})
        if (name == known) return known;
    return {};
}
// Such a matrix with rows of k values stays as it is in the file (DenseKind::Blocks). Q8_0 and BF16 become Q8, and so does
// ffn_latent_down, which shares a kernel with the router.
inline bool keeps_blocks(std::string_view name, std::uint32_t type, std::int64_t k) {
    const auto matrix = dense_matrix(name);
    return !matrix.empty() && matrix != "ffn_latent_down" && type != 8 && qx::reads_experts(type) && k > 0 && k <= 4096 && k % 256 == 0;
}
// VRAM of everything but the experts and token_embd, 0 if no matrix keeps its blocks.
inline rdna4::Bytes dense_vram(const rdna4::WeightIndex& w) {
    rdna4::Bytes sum = 0;
    bool blocks = false;
    for (const auto& t : w.tensors) {
        const std::string_view name = t.name;
        if (name == "token_embd.weight" || name.ends_with("_exps.weight") || t.dimensions.empty()) continue;
        rdna4::Bytes count = 1, bytes = t.bytes;
        for (const auto d : t.dimensions) count *= d;
        if (keeps_blocks(name, t.type, std::int64_t(t.dimensions[0]))) blocks = true;
        else if (!dense_matrix(name).empty()) bytes = count + count / 16 + 256; // Q8 and its scales.
        else bytes = count * (name.find(".ssm_") != name.npos || name.find(".indexer.") != name.npos ? 2 : 4);
        sum += (bytes + 255) & ~rdna4::Bytes(255);
    }
    return blocks ? sum : 0;
}
// Why the engine cannot run a file, empty if it can.
inline std::string unreadable(const rdna4::WeightIndex& w) {
    bool experts = false, streams = false;
    for (const auto& t : w.tensors) {
        const std::string_view name = t.name;
        const bool routed = name.ends_with("_exps.weight");
        experts |= routed;
        streams |= name == "blk.0.hc_attn_mix.weight";
        if (t.dimensions.empty()) continue;
        if (routed ? !qx::reads_experts(t.type) : !qx::reads_rows(t.type, std::int64_t(t.dimensions[0])))
            return "The engine cannot read the format of " + t.name + ".";
    }
    // Some converters name the tensors differently.
    if (experts && !streams) return "The file has no blk.0.hc_attn_mix.weight: its tensors are not named as the engine expects.";
    return {};
}
} // namespace nc
