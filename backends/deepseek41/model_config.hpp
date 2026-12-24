#pragma once

#include "gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

// Packed 4-bit cache rows. Both store dim / 2 bytes of E2M1 codes (even dim in the low nibble) followed by the group
// scales: compressed KV (NVFP4) one E4M3 byte per 16 dims, Indexer keys (MXFP4) one FP32 per 32 dims. code * scale
// reproduces the rounded FP32 value exactly. dim must be a multiple of 64 (rows stay 4-byte aligned).
#if defined(__HIP__) || defined(__CUDACC__)
#define DSV41_ROW_FN __attribute__((host)) __attribute__((device))
#else
#define DSV41_ROW_FN
#endif
DSV41_ROW_FN constexpr size_t ckv_row_bytes(size_t dim) { return dim / 2 + dim / 16; }
DSV41_ROW_FN constexpr size_t ik_row_bytes(size_t dim) { return dim / 2 + dim / 32 * sizeof(float); }
#undef DSV41_ROW_FN

struct EngramConfig {
    bool present = false;
    std::vector<uint32_t> layers;      // e.g. [1, 14]
    uint32_t ngram_size = 4;           // 2-, 3-, 4-gram => (ngram_size - 1) groups
    uint32_t heads_per_ngram = 8;      // => cols = 24
    uint32_t head_dim = 256;           // => total concat dim = 6144
    uint32_t compressed_vocab_size = 0;
    int32_t raw_pad_token_id = 2;
    int32_t compressed_pad_id = 2;

    std::vector<int32_t> token_map;    // [vocab_size]
    std::vector<int64_t> multipliers;  // [nl * ngram_size]
    std::vector<int64_t> primes;       // [nl * cols]
    std::vector<int64_t> head_offsets; // [nl * cols] global row offsets in per_layer_token_embd.weight

    uint32_t cols_per_layer() const { return (ngram_size > 1 ? ngram_size - 1 : 0) * heads_per_ngram; }
    int layer_index(uint32_t layer) const {
        for (size_t i = 0; i < layers.size(); ++i) {
            if (layers[i] == layer) return static_cast<int>(i);
        }
        return -1;
    }

    // Computes the cols_per_layer() global row IDs for token at position pos in compressed sequence `comp`.
    // Returns false if comp[pos] < 0 (image span: caller should zero-fill embedding).
    bool compute_row_ids(int engram_li, const int32_t* comp, size_t pos, int64_t* out_rows) const;
};

struct LayerTopology {
    uint32_t layer = 0;
    uint32_t compress_ratio = 0;   // 0 (local-only), 2 (L2..19), 1 (L20..39)
    int kv_src_layer = -1;         // -1, 2, 8, 14, or 20
    int kv_src_idx = -1;           // -1 or 0..3
    bool owns_kv_src = false;      // true for L2, 8, 14, 20
    bool has_comp_gate = false;    // true for L2, 8, 14 (ratio == 2)
    int ix_src_layer = -1;         // -1 or 2, 8, 14, 20, 24, 28, 32, 36
    bool owns_ix_src = false;
    bool is_cand_src = false;      // L20
    bool uses_cand = false;        // L24, 28, 32, 36
    int engram_idx = -1;           // 0 for L1, 1 for L14, -1 otherwise
};

struct DeepSeekV41Config {
    std::string arch;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t num_hidden_layers = 0;
    uint32_t num_attention_heads = 0;
    uint32_t head_dim = 0;
    uint32_t qk_rope_head_dim = 0;
    uint32_t q_lora_rank = 0;
    uint32_t o_lora_rank = 0;
    uint32_t o_groups = 0;

    uint32_t n_routed_experts = 0;
    uint32_t num_experts_per_tok = 0;
    uint32_t moe_intermediate_size = 0;
    float routed_scaling_factor = 1.5f;
    float swiglu_limit = 10.0f;

    uint32_t sliding_window = 128;
    uint32_t hc_mult = 4;
    uint32_t hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;
    float rms_norm_eps = 1e-20f;

    uint32_t index_n_heads = 32;
    uint32_t index_head_dim = 128;
    uint32_t index_topk = 512;
    int32_t candidate_source_layer_id = 20;
    uint32_t candidate_topk_blocks = 2048;
    uint32_t candidate_block_size = 8;

    uint32_t max_position_embeddings = 1048576;
    uint32_t rope_orig_ctx = 65536;
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float rope_factor = 16.0f;
    float rope_beta_fast = 32.0f;
    float rope_beta_slow = 1.0f;

    uint32_t bos_token_id = 0;
    uint32_t eos_token_id = 1;

    std::vector<uint32_t> compress_ratios;
    std::vector<uint32_t> kv_source_layer_ids;
    std::vector<uint32_t> index_source_layer_ids;
    std::vector<LayerTopology> topo;

    EngramConfig engram;

    bool parse_from_gguf(const GgufModel& model, std::string* err = nullptr);
    bool validate_tensors(const GgufModel& model, std::string* err = nullptr) const;
};

struct MemoryBreakdown {
    uint64_t dense_bytes = 0;
    uint64_t expert_bytes = 0;
    uint64_t engram_bytes = 0;
    uint64_t other_bytes = 0;
    uint64_t total_experts = 0;
    uint64_t avg_expert_bytes = 0;
};

MemoryBreakdown compute_memory_breakdown(const GgufModel& model, const DeepSeekV41Config& cfg);

} // namespace dsv41
