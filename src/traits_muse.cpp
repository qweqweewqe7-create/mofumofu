#include <rdna4/plan.hpp>

#include "../backends/muse_glimmer/kv_q8.hpp"

namespace rdna4 {

ModelNeeds needs_muse(const WeightIndex& w) {
    ModelNeeds n;
    n.layers = w.model.layers ? w.model.layers : 52;
    n.dense = w.bytes;
    // 52 layers: 39 SWA (cap 2048) + 13 Global. K+V of 2 heads x 128 values per token and layer: 544 B with the
    // default Q8_0 cache, 1024 B in FP16 (MOFU_MUSE_KV_Q8=0).
    // Conservative per-token average for global layers + SWA floor handled in planner.
    n.kv_per_token = Bytes(n.layers) * 2u * kvq8::cache_bytes(kvq8::enabled("MOFU_MUSE_KV_Q8"), 2, 128);
    n.fixed_scratch = 32 * MiB;
    // Fused FFN prefill (default) drops the FP32 [M, ff] gate/up scratch: ~160 KiB per batch token.
    n.scratch_per_batch_token = 160 * 1024u;
    return n;
}

} // namespace rdna4
