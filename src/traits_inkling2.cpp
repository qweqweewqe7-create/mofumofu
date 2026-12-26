#include <rdna4/plan.hpp>

#include "../backends/inkling2/config.hpp"
#include "../backends/muse_glimmer/kv_q8.hpp"

#include <algorithm>
#include <numeric>

namespace rdna4 {

bool detail::inkling2_kv_q8() { return kvq8::enabled("MOFU_INKLING_KV_Q8"); }

Bytes detail::inkling2_kv_cell(bool q8) {
    const inkling2::Inkling2Config c;
    return 2 * Bytes(kvq8::cache_bytes(q8, c.kv_heads, c.head_dim)); // 2,176 bytes in Q8_0, 4,096 in FP16.
}

ModelNeeds needs_inkling2(const WeightIndex& w) {
    const auto c = inkling2::parse_config(w);
    const auto sizes = inkling2::validate_manifest(w, c);
    ModelNeeds n;
    n.layers = c.layers;
    n.experts_per_layer = c.experts;
    n.active = c.active;
    n.mapped = sizes.embedding;
    n.experts = std::accumulate(sizes.per_expert.begin(), sizes.per_expert.end(), Bytes{}) * c.experts;
    n.dense = sizes.total - n.experts - n.mapped;
    n.per_expert = sizes.per_expert.front();
    n.max_expert = *std::ranges::max_element(sizes.per_expert);
    // Only the slots of full layers grow with the context. The rings of the others are part of the plan.
    unsigned full_slots = 0;
    for (unsigned i = 0; i < c.layers; ++i) full_slots += c.full(i) ? c.passes(i) : 0;
    n.kv_per_token = full_slots * detail::inkling2_kv_cell(detail::inkling2_kv_q8());
    // FP32 rows per prompt token: 21 of the hidden size (state, depth stack and its norms, message bank and messages,
    // Q/K/V inputs), the attention projections, and gate/up, activation and output of 8 experts.
    const Bytes attention = 3 * Bytes(c.heads) * c.head_dim + 2 * Bytes(c.kv_heads) * c.head_dim + Bytes(c.heads) * c.rel_dim;
    const Bytes experts = Bytes(c.active) * (3 * Bytes(c.expert_ff) + c.hidden);
    n.scratch_per_batch_token = (21 * Bytes(c.hidden) + attention + experts + c.experts) * sizeof(float);
    n.fixed_scratch = 192 * MiB; // Logits, device ends of the staging buffers, a state snapshot, arena padding.
    return n;
}

} // namespace rdna4
