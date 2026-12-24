#pragma once
// Gemma 4 26B A4B GGUF loader: tensor directory validation, memory estimates and expert placement.
// CPU only (no HIP), so the unit test and the planner can use the same arithmetic as the engine.
#include "budget.hpp"

#include <rdna4/runtime/elastic_kv.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace g4 { class GGUFFile; }

namespace g4moe {
struct TensorRef {
    std::uint64_t offset = 0; // absolute file offset
    std::size_t bytes = 0;    // 0 = absent (optional tensors only)
    std::uint32_t type = 0;
    std::array<std::int64_t, 4> ne{1, 1, 1, 1};
    explicit operator bool() const { return bytes != 0; }
};

struct LayerTensors {
    TensorRef attn_norm, wq, wk, wv, q_norm, k_norm, wo, post_attn_norm;
    TensorRef ffn_norm, ffn_gate, ffn_up, ffn_down, post_ffw_norm_1;
    TensorRef pre_ffw_norm_2, router, router_scale, gate_up_exps, down_exps, down_scale, post_ffw_norm_2;
    TensorRef post_ffw_norm, out_scale;
};

struct ModelFile {
    Config cfg;
    std::string path;
    TensorRef tok_embd, output_norm, rope_freqs;
    std::vector<LayerTensors> layers;
    Bytes tensor_bytes = 0, expert_bytes = 0;
    std::size_t q4_0_tensors = 0, f32_tensors = 0;

    // Opens the GGUF header (no tensor payloads), validates the 26B A4B shape and maps every tensor.
    bool open(const std::string& file, std::string& err);
    bool open(const g4::GGUFFile& f, std::string& err);
    Bytes dense_bytes() const { return tensor_bytes - expert_bytes; }
};

// Which routed experts live in VRAM. slot[layer][expert] is the VRAM slot or -1 (CPU expert).
struct ExpertPlacement {
    int layers = 0, experts = 0;
    std::vector<std::vector<std::int16_t>> slot;
    std::vector<int> resident;           // per layer (0 = every routed expert of that layer runs on the CPU)
    std::size_t resident_total = 0, cold_total = 0;
    int first_cold_layer = 0;            // first layer with a CPU expert; == layers when all are resident
    int full_layers = 0;                 // layers with every expert resident (anywhere, not only the prefix)
    bool all_resident() const { return cold_total == 0; }
    int hybrid_layers() const { return layers - full_layers; }
};

// Layer: pack whole layers (n_expert of n_expert) from layer 0 so layers [0, first_cold_layer) form one contiguous
//        GPU-only prefix (no host round trip, graph-capturable); the remainder goes to the next layer and every
//        later layer is CPU-only. Expected CPU expert work per token is the same as Uniform, host syncs drop from
//        n_layer to the number of tail layers.
// Uniform: the old even split (earlier layers take the remainder), kept for A/B comparison.
enum class PlacementPolicy : std::uint8_t { Layer, Uniform };
const char* placement_name(PlacementPolicy);
// MOFU_G4MOE_PLACEMENT=layer|uniform (default layer). Throws std::invalid_argument on any other value.
PlacementPolicy placement_from_environment();

// `ranking[layer]` optionally orders experts by preference (most used first); it picks the resident experts of
// partially resident layers in either policy. Without it the default order rotates the expert index per layer so
// CPU experts are not always the same indices. Slots always follow the expert index (slot == expert when full).
ExpertPlacement place_experts(const Config& c, std::size_t resident_total,
                              const std::vector<std::vector<int>>* ranking = nullptr,
                              PlacementPolicy policy = PlacementPolicy::Layer);
// Expert ids (layer * n_expert + expert) in placement order: for every count n, the first n entries are exactly the
// experts that place_experts(c, n, ranking, Layer) makes resident.
std::vector<int> expert_order(const Config& c, const std::vector<std::vector<int>>* ranking = nullptr);

// Elastic global KV (MOFU_G4MOE_ELASTIC_KV): the unused end of the global KV reservation holds the next experts in
// placement order. `pinned` is the static resident count at the full context, so total VRAM is unchanged.
// SWA rings do not depend on the context and stay outside the arena.
rdna4::runtime::ElasticKvPlan elastic_kv_plan(const Config& c, unsigned context, std::size_t pinned);

// Arena records are [gate_up | down] and descend with the placement order, so each arena layer is a contiguous slot
// array whose lowest slots leave first. Slots never change while an expert is resident.
struct ElasticExperts {
    std::vector<int> order;
    int first_layer = 0, end_layer = 0; // layers whose routed experts live in the arena
    ElasticExperts() = default;
    ElasticExperts(const Config& c, const rdna4::runtime::ElasticKvPlan& plan,
                   const std::vector<std::vector<int>>* ranking);
    bool contains(int layer) const { return layer >= first_layer && layer < end_layer; }
    std::size_t first_rank(const Config& c) const { return std::size_t(first_layer) * std::size_t(c.n_expert); }
    // Arena offset of slot 0 of an arena layer.
    Bytes layer_offset(const Config& c, const rdna4::runtime::ElasticKvPlan& plan, int layer) const;
    ExpertPlacement placement(const Config& c, const rdna4::runtime::ElasticKvPlan& plan, std::size_t resident,
                              const std::vector<std::vector<int>>* ranking) const;
};

// Device plan for an opened model (dense bytes from the tensor directory).
inline MemoryPlan plan_memory(const ModelFile& m, Bytes device_budget, unsigned context, unsigned batch,
                              std::size_t max_resident = SIZE_MAX) {
    return plan_memory(m.cfg, m.dense_bytes(), device_budget, context, batch, max_resident);
}

// Optional expert ranking file: text, one line per layer, expert indices most-used first.
bool read_expert_ranking(const std::string& path, const Config& c, std::vector<std::vector<int>>& out,
                         std::string& err);

} // namespace g4moe
