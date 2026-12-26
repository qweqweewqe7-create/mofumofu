#pragma once
// Header of the released Inkling-2-Mini file without the file: metadata, arrays and the tensor list.
#include "../backends/inkling2/config.hpp"
#include <rdna4/plan.hpp>

inline rdna4::WeightIndex inkling2_index() {
    using namespace rdna4;
    WeightIndex w;
    w.model = {"inkling2_loop", 24, 2304, 128, 8};
    w.files = {"Inkling-2-Mini.gguf"};
    const auto p = [](const char* key) { return std::string("inkling2_loop.") + key; };
    w.metadata = {{p("block_count"), 24}, {p("context_length"), 1048576}, {p("embedding_length"), 2304},
        {p("feed_forward_length"), 1152}, {p("attention.layer_norm_rms_epsilon"), 1e-6f}, {p("expert_count"), 128},
        {p("expert_used_count"), 8}, {p("attention.key_length"), 128}, {p("attention.value_length"), 128},
        {p("loop.count"), 3}, {p("loop.start"), 6}, {p("loop.end"), 18}, {p("loop.gate_rank"), 64},
        {p("vocab_size"), 201024}, {p("vocab_size_unpadded"), 200058}, {p("expert_feed_forward_length"), 1152},
        {p("attention.key_length_swa"), 128}, {p("attention.value_length_swa"), 128}, {p("rope.dimension_count"), 0},
        {p("attention.sliding_window"), 1024}, {p("shortconv.l_cache"), 4}, {p("expert_weights_scale"), 8},
        {p("activation.situ_beta"), 4}, {p("activation.situ_linear_beta"), 25}, {p("attn_res.block_size"), 6},
        {p("final_logit_softcapping"), 30}, {p("attention.relative_length"), 16}, {p("attention.relative_extent"), 1024},
        {p("attention.qk_clip"), 22.627416610717773f}, {p("attention.relative_clip"), 8},
        {p("attention.log_scale_floor"), 8192}, {p("attention.log_scale_alpha"), 0.1f}, {p("loop.varying"), 0}};
    w.arrays[p("attention.head_count")] = std::vector<double>(24, 24);
    w.arrays[p("attention.head_count_kv")] = std::vector<double>(24, 8);
    auto& swa = w.arrays[p("attention.sliding_window_pattern")];
    for (int i = 0; i < 24; ++i) swa.push_back(i % 6 != 5);
    for (auto& spec : inkling2::manifest({})) {
        Tensor t;
        t.name = spec.name;
        t.type = spec.type;
        t.dimensions = spec.dimensions;
        Bytes n = 1;
        for (const auto d : t.dimensions) n *= d;
        t.bytes = t.type == 0 ? n * 4 : t.type == 30 ? n * 2 : t.type == 8 ? n / 32 * 34 : n / 64 * 36;
        t.offset = w.bytes;
        w.bytes += t.bytes;
        w.tensors.push_back(std::move(t));
    }
    return w;
}
