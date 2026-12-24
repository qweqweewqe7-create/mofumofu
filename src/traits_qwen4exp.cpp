#include <rdna4/plan.hpp>

#include <algorithm>
#include <map>

namespace rdna4 {
ModelNeeds needs_qwen4exp(const WeightIndex& w) {
    ModelNeeds n{};
    n.layers = w.model.layers - w.model.nextn; // Without the draft layer behind the others.
    n.experts_per_layer = w.model.experts;
    n.active = w.model.active;
    std::map<std::string_view, Bytes> layers;
    for (const auto& t : w.tensors) {
        const auto before = n.experts;
        detail::count_expert_tensor(n, t, n.experts_per_layer);
        if (n.experts != before) layers[std::string_view(t.name).substr(0, t.name.find('.', 4))] += n.experts - before;
        if (t.name == "per_layer_token_embd.weight") n.mapped = t.bytes;
    }
    n.dense = w.bytes - n.experts - n.mapped;
    if (const auto count = Bytes(layers.size()) * n.experts_per_layer) n.per_expert = n.experts / count;
    for (const auto& [layer, bytes] : layers) n.max_expert = std::max(n.max_expert, bytes / n.experts_per_layer);
    n.fixed_scratch = 256 * MiB; // Buffers of long prompts lie in borrowed expert slots.
    return n;
}
} // namespace rdna4
