#include <rdna4/plan.hpp>

#include "../backends/muse_glimmer/kv_q8.hpp"
#include "../backends/nemochonk/readable.hpp"

#include <cstdlib>

namespace rdna4 {

ModelNeeds needs_nemochonk(const WeightIndex& w) {
    ModelNeeds n;
    n.layers = w.model.layers ? w.model.layers : 40u;
    n.experts_per_layer = w.model.experts ? w.model.experts : 512u;
    n.active = w.model.active ? w.model.active : 10u;

    // Classify tensors: token_embd stays mmap'd on CPU (1.50 GiB as BF16), routed experts stay mmap'd with hot VRAM cache; all
    // other weights live on primary GPU (~11.08 GiB), matrices as BF16 or packed from it whatever the file has.
    for (const auto& t : w.tensors) {
        if (t.name == "token_embd.weight") {
            n.mapped += t.bytes;
        } else if (t.name.find("ffn_up_exps.weight") != std::string::npos ||
                   t.name.find("ffn_down_exps.weight") != std::string::npos) {
            n.experts += t.bytes;
            n.mapped += t.bytes;
        } else {
            Bytes count = 1;
            for (const auto d : t.dimensions) count *= d;
            n.dense += t.dimensions.empty() ? t.bytes : count * (t.type == 0 || t.dimensions.size() < 2 ? 4 : 2);
        }
    }
    if (!n.dense && w.bytes) {
        // Fallback estimate when WeightIndex only carries total bytes (unit tests)
        n.dense = Bytes(11340) * MiB;          // ~11.08 GiB GPU dense + output
        n.experts = Bytes(42456) * MiB;        // ~41.46 GiB MXFP4 routed experts
        n.mapped = n.experts + Bytes(1536) * MiB;
    }
    const auto files = nc::expert_files(w, n.experts_per_layer);
    n.per_expert = files.blocks ? files.record : Bytes(3342336); // MXFP4: 2 * (4096 * 24 * 17) = 3,342,336 B (3.1875 MiB)
    n.max_expert = n.per_expert;
    // 8 MQA layers * (K + V of 256 values + 128 * 2 B indexer K): 6,400 B/tok with the default Q8_0 K/V,
    // 10,240 B/tok in FP16 (MOFU_NEMO_KV_Q8=0 or MOFU_NEMO_EXACT=1).
    const char* exact = std::getenv("MOFU_NEMO_EXACT");
    const bool q8 = !(exact && std::atoi(exact) != 0) && kvq8::enabled("MOFU_NEMO_KV_Q8");
    n.kv_per_token = Bytes(8) * (2u * Bytes(kvq8::cache_bytes(q8, 1, 256)) + 128u * 2u);
    // 32 GDP recurrent states (~30 MiB) + activation scratch (~192 MiB) + per-token batch buffers (~340 KiB/tok).
    // Verification state (snapshots, extra head rows, MQA partials) is priced in plan_nemochonk() from batch/context/draft/exact.
    n.fixed_scratch = 224 * MiB;
    n.scratch_per_batch_token = 340 * 1024u;
    return n;
}

} // namespace rdna4
