#include <rdna4/plan.hpp>

#include <algorithm>

namespace rdna4 {
void detail::count_expert_tensor(ModelNeeds& n, const Tensor& t, unsigned experts_per_layer) {
    if (!experts_per_layer || t.dimensions.size() < 3 ||
        t.dimensions.back() != experts_per_layer || t.name.find("_exps.") == std::string::npos)
        return;
    n.experts += t.bytes;
    // Upper bound across layers. Used for a ring slot even with mixed-quant experts.
    n.max_expert = std::max(n.max_expert, t.bytes / experts_per_layer);
    constexpr std::array<unsigned, 8> ggml_types{42, 16, 17, 18, 21, 20, 12, 14};
    const auto it = std::find(ggml_types.begin(), ggml_types.end(), t.type);
    if (it != ggml_types.end()) n.expert_format_bytes[it - ggml_types.begin()] += t.bytes;
}

ModelNeeds needs_deepseek(const WeightIndex& w) {
    ModelNeeds n{};
    n.layers = w.model.layers;
    n.experts_per_layer = w.model.experts;
    n.active = w.model.active;
    for (const auto& t : w.tensors) {
        detail::count_expert_tensor(n, t, n.experts_per_layer);
        if (t.name == "per_layer_token_embd.weight") n.mapped += t.bytes;
    }
    n.dense = w.bytes - n.experts - n.mapped;
    if (const auto count = Bytes(n.layers) * n.experts_per_layer) n.per_expert = n.experts / count;
    // Packed 4-bit history of the four KV source layers (engine.cpp kv_and_scratch): layers 2, 8 and 14 keep one row
    // per two tokens, layer 20 one per token. A row is a 512-dim NVFP4 KV vector (codes + a byte per 16 dims) and a
    // 128-dim MXFP4 Indexer key (codes + a float per 32 dims). The sliding windows do not grow with the context.
    constexpr Bytes row = (512 / 2 + 512 / 16) + (128 / 2 + 128 / 32 * sizeof(float));
    n.kv_per_token = 3 * row / 2 + row;
    n.fixed_scratch = 384 * MiB;
    n.scratch_per_batch_token = 48 * 1024;
    return n;
}
} // namespace rdna4
