#include <rdna4/plan.hpp>

#include <string_view>
#include <unordered_map>

namespace rdna4 {

runtime::DenseDecoderDesc dense_desc(const WeightIndex& w) {
    const auto num = [&](const std::string& key) -> std::optional<double> {
        const auto it = w.metadata.find(key);
        return it == w.metadata.end() ? std::nullopt : std::optional<double>(it->second);
    };
    std::unordered_map<std::string_view, const Tensor*> by_name;
    for (const auto& t : w.tensors) by_name.emplace(t.name, &t);
    const auto tensor = [&](const std::string& name) -> std::optional<runtime::DenseTensor> {
        const auto it = by_name.find(name);
        if (it == by_name.end() || it->second->dimensions.empty()) return std::nullopt;
        const auto& t = *it->second;
        return runtime::DenseTensor{static_cast<runtime::QType>(t.type), std::int64_t(t.dimensions[0]),
                                    t.dimensions.size() > 1 ? std::int64_t(t.dimensions[1]) : 1, t.bytes};
    };
    return runtime::parse_dense_decoder(w.model.architecture, num, tensor);
}

ModelNeeds needs_generic_dense(const WeightIndex& w) {
    ModelNeeds n;
    n.layers = w.model.layers;
    n.dense = w.bytes;
    try {
        const auto d = dense_desc(w);
        const auto single = runtime::DenseTPPlan::single(d).rank[0];
        n.kv_per_token = d.kv_bytes_per_token(d.n_head_kv);
        n.scratch_per_batch_token = runtime::dense_scratch_per_token(d, single);
        n.fixed_scratch = runtime::dense_fixed_scratch(d, single);
    } catch (const std::exception&) {
        // plan_generic_dense reports the descriptor error as non-runnable.
    }
    return n;
}

} // namespace rdna4
