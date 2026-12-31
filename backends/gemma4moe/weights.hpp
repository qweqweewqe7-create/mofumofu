#pragma once
// The 26B A4B geometry with the expert sizes of a file, for the planner. Without a tensor directory: Q4_0.
#include "budget.hpp"

#include <rdna4/plan.hpp>

#include <charconv>

namespace g4moe {
inline Config a4b_config(const rdna4::WeightIndex& w) {
    auto c = default_a4b_config();
    bool other = false;
    for (const auto& t : w.tensors) {
        if (t.dimensions.size() < 2 || !t.type || t.name.starts_with("v.") || t.name.starts_with("mm.")) continue;
        const bool up = t.name.ends_with(".ffn_gate_up_exps.weight"), down = t.name.ends_with(".ffn_down_exps.weight");
        if (!up && !down) continue;
        if (!t.name.starts_with("blk.")) continue;
        int layer = 0;
        const auto* end = t.name.data() + t.name.size();
        const auto [at, ec] = std::from_chars(t.name.data() + 4, end, layer);
        if (ec != std::errc{} || at == end || *at != '.' || layer < 0 || layer >= c.n_layer) continue;
        other |= t.type != kGgmlQ4_0;
        (up ? c.layers[std::size_t(layer)].gate_up_bytes : c.layers[std::size_t(layer)].down_bytes) = t.bytes / std::size_t(c.n_expert);
    }
    if (other) c.use_expert_bytes();
    return c;
}
} // namespace g4moe
