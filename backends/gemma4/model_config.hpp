#pragma once

#include <stdexcept>

#include "gguf.hpp"
#include "gemma4_engine.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace g4 {

struct LayerSpec {
    int32_t layer_idx  = 0;
    bool    is_swa     = true;
    bool    has_kv     = true;
    int32_t kv_source  = -1;  // -1 if own KV, else earlier layer index
    int32_t n_head_q   = 32;
    int32_t n_head_kv  = 16;
    int32_t head_dim   = 256;
    int32_t d_ff       = 21504;
    bool    k_eq_v     = false; // True when wv tensor is absent (Gemma 4 global layers)
    bool    has_out_scale = false;
    float   rope_freq_base = 10000.0f;
};

struct Gemma4Config {
    std::string arch = "gemma4";
    int32_t n_layer     = 60;
    int32_t n_embd      = 5376;
    int32_t n_vocab     = 262144;
    int32_t n_swa_win   = 1024;
    int32_t n_kv_shared = 0;
    int32_t n_layer_kv_from_start = 60;

    int32_t head_dim_global = 512;
    int32_t head_dim_swa    = 256;
    float   rms_eps         = 1e-6f;
    float   attn_scale      = 1.0f; // Gemma 4 uses 1.0f (no 1/sqrt(d) scaling)
    float   final_logit_softcap = 30.0f;
    float   rope_freq_base_global = 1000000.0f;
    float   rope_freq_base_swa    = 10000.0f;

    bool    tied_output = false;

    std::vector<LayerSpec> layers;

    bool parse_from_gguf(const GGUFFile & f, std::string & err) {
        arch = f.get_str("general.architecture", "gemma4");
        if (arch != "gemma4" && arch != "gemma4-assistant") {
            err = "Unsupported GGUF architecture (expected gemma4 or gemma4-assistant): " + arch;
            return false;
        }
        const std::string p = arch + ".";
        n_layer = f.get_i32(p + "block_count", 60);
        n_embd  = f.get_i32(p + "embedding_length", 5376);
        n_swa_win = f.get_i32(p + "attention.sliding_window", 1024);
        n_kv_shared = f.get_i32(p + "attention.shared_kv_layers", 0);
        n_layer_kv_from_start = n_layer - n_kv_shared;

        head_dim_global = f.get_i32(p + "attention.key_length", 512);
        head_dim_swa    = f.get_i32(p + "attention.key_length_swa", 256);
        rms_eps         = f.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
        final_logit_softcap = f.get_f32(p + "final_logit_softcapping", 0.0f);
        rope_freq_base_global = f.get_f32(p + "rope.freq_base", 1000000.0f);
        rope_freq_base_swa    = f.get_f32(p + "rope.freq_base_swa", 10000.0f);

        auto * tok = f.find_tensor("token_embd.weight");
        if (!tok) {
            err = "Missing token_embd.weight in GGUF";
            return false;
        }
        n_vocab = (int32_t)tok->ne[1];
        tied_output = (f.find_tensor("output.weight") == nullptr);

        auto swa_pat = f.get_bool_arr(p + "attention.sliding_window_pattern");
        auto n_head_arr = f.get_u32_arr(p + "attention.head_count");
        auto n_kv_arr   = f.get_u32_arr(p + "attention.head_count_kv");
        auto n_ff_arr   = f.get_u32_arr(p + "feed_forward_length");

        const int32_t def_n_head = f.get_i32(p + "attention.head_count", 32);
        const int32_t def_n_kv   = f.get_i32(p + "attention.head_count_kv", 16);
        const int32_t def_n_ff   = f.get_i32(p + "feed_forward_length", 21504);

        layers.resize((size_t)n_layer);
        for (int32_t i = 0; i < n_layer; ++i) {
            auto & ls = layers[(size_t)i];
            ls.layer_idx = i;
            ls.is_swa = ((size_t)i < swa_pat.size()) ? swa_pat[(size_t)i] : ((i + 1) % 6 != 0);
            ls.has_kv = (i < n_layer_kv_from_start);
            if (!ls.has_kv) {
                ls.kv_source = n_layer_kv_from_start - (ls.is_swa ? 2 : 1);
            }
            ls.n_head_q  = ((size_t)i < n_head_arr.size()) ? (int32_t)n_head_arr[(size_t)i] : def_n_head;
            ls.n_head_kv = ((size_t)i < n_kv_arr.size())   ? (int32_t)n_kv_arr[(size_t)i]   : (ls.is_swa ? def_n_kv : 4);
            ls.head_dim  = ls.is_swa ? head_dim_swa : head_dim_global;
            ls.d_ff      = ((size_t)i < n_ff_arr.size())   ? (int32_t)n_ff_arr[(size_t)i]   : def_n_ff;
            ls.rope_freq_base = ls.is_swa ? rope_freq_base_swa : rope_freq_base_global;

            const std::string pfx = "blk." + std::to_string(i) + ".";
            ls.k_eq_v = ls.has_kv && (f.find_tensor(pfx + "attn_v.weight") == nullptr);
            ls.has_out_scale = (f.find_tensor(pfx + "layer_output_scale.weight") != nullptr);
        }
        return true;
    }
};

// Gemma 4 MTP Assistant (draft) config (gemma4-assistant GGUF, e.g. 4 layers sharing target layers 58/59 KV)
struct Gemma4DraftConfig {
    int32_t n_layer         = 4;
    int32_t n_embd          = 1024;
    int32_t n_embd_backbone = 5376;
    int32_t n_vocab         = 262144;
    int32_t head_dim_global = 512;
    int32_t head_dim_swa    = 256;
    int32_t n_swa_win       = 1024;
    float   rms_eps         = 1e-6f;
    float   rope_freq_base_global = 1000000.0f;
    float   rope_freq_base_swa    = 10000.0f;

    std::vector<LayerSpec> layers;

    bool parse_from_gguf(const GGUFFile & f, const Gemma4Config & target_cfg, std::string & err) {
        const std::string arch = f.get_str("general.architecture", "gemma4-assistant");
        if (arch != "gemma4-assistant") {
            err = "Expected gemma4-assistant GGUF for draft model, got: " + arch;
            return false;
        }
        const std::string p = arch + ".";
        n_layer = f.get_i32(p + "nextn_predict_layers", f.get_i32(p + "block_count", 4));
        n_embd  = f.get_i32(p + "embedding_length", 1024);
        n_embd_backbone = f.get_i32(p + "embedding_length_out", target_cfg.n_embd);
        head_dim_global = f.get_i32(p + "attention.key_length", target_cfg.head_dim_global);
        head_dim_swa    = f.get_i32(p + "attention.key_length_swa", target_cfg.head_dim_swa);
        n_swa_win       = f.get_i32(p + "attention.sliding_window", target_cfg.n_swa_win);
        rms_eps         = f.get_f32(p + "attention.layer_norm_rms_epsilon", target_cfg.rms_eps);
        rope_freq_base_global = f.get_f32(p + "rope.freq_base", target_cfg.rope_freq_base_global);
        rope_freq_base_swa    = f.get_f32(p + "rope.freq_base_swa", target_cfg.rope_freq_base_swa);

        auto * tok = f.find_tensor("token_embd.weight");
        if (!tok) {
            err = "Missing token_embd.weight in draft GGUF";
            return false;
        }
        n_vocab = (int32_t)tok->ne[1];

        auto swa_pat    = f.get_bool_arr(p + "attention.sliding_window_pattern");
        auto n_head_arr = f.get_u32_arr(p + "attention.head_count");
        auto n_ff_arr   = f.get_u32_arr(p + "feed_forward_length");
        const int32_t def_head = f.get_i32(p + "attention.head_count", 16);
        const int32_t def_ff   = f.get_i32(p + "feed_forward_length", 4096);

        layers.resize((size_t)n_layer);
        for (int32_t i = 0; i < n_layer; ++i) {
            auto & ls = layers[(size_t)i];
            ls.layer_idx = i;
            ls.is_swa    = ((size_t)i < swa_pat.size()) ? swa_pat[(size_t)i] : (i < n_layer - 1);
            ls.has_kv    = false;
            // Matches llama-model.cpp:3458: SWA shares target layer (n_layer - 2), Global shares (n_layer - 1)
            ls.kv_source = ls.is_swa ? (target_cfg.n_layer - 2) : (target_cfg.n_layer - 1);
            const auto & tgt_kv_ls = target_cfg.layers[(size_t)ls.kv_source];
            ls.n_head_kv = tgt_kv_ls.n_head_kv;
            ls.n_head_q  = ((size_t)i < n_head_arr.size()) ? (int32_t)n_head_arr[(size_t)i] : def_head;
            ls.head_dim  = ls.is_swa ? head_dim_swa : head_dim_global;
            ls.d_ff      = ((size_t)i < n_ff_arr.size()) ? (int32_t)n_ff_arr[(size_t)i] : def_ff;
            ls.k_eq_v    = tgt_kv_ls.k_eq_v;
            ls.rope_freq_base = ls.is_swa ? rope_freq_base_swa : rope_freq_base_global;
            const std::string pfx = "blk." + std::to_string(i) + ".";
            ls.has_out_scale = (f.find_tensor(pfx + "layer_output_scale.weight") != nullptr);
        }
        return true;
    }
};

// Asymmetric TP2 shard descriptor for one GPU rank (rank 0 = RX 9060 XT, rank 1 = RX 9070 XT).
// Every shard boundary aligns cleanly with Q4_K / Q6_K 256-element super-blocks and whole KV heads!
struct TPShardPlan {
    int32_t n_ranks = 1; // 1 = single GPU, 2 = TP2

    struct RankSlice {
        // SWA attention (16 KV heads, 32 Q heads, head_dim=256)
        int32_t swa_kv_start = 0, swa_kv_count = 16;
        int32_t swa_q_start  = 0, swa_q_count  = 32;

        // Global attention (4 KV heads, 32 Q heads, head_dim=512)
        int32_t glb_kv_start = 0, glb_kv_count = 4;
        int32_t glb_q_start  = 0, glb_q_count  = 32;

        // FFN (d_ff = 21504 = 84 * 256)
        int32_t ff_start = 0, ff_count = 21504;

        // Output lm_head vocab split (vocab = 262144)
        int32_t vocab_start = 0, vocab_count = 262144;
    };

    RankSlice rank[2];

    static TPShardPlan make(const Gemma4Config & cfg, g4_parallel_mode_t mode,
                            const g4_tune_params_t * tune = nullptr) {
        TPShardPlan p;
        // Find representative SWA and Global head counts
        int32_t swa_q = 32, swa_kv = 16, glb_q = 32, glb_kv = 4, d_ff = 21504;
        for (const auto & l : cfg.layers) {
            d_ff = l.d_ff;
            if (l.is_swa) { swa_q = l.n_head_q; swa_kv = l.n_head_kv; }
            else          { glb_q = l.n_head_q; glb_kv = l.n_head_kv; }
        }

        if (mode == G4_PARALLEL_SINGLE) {
            p.n_ranks = 1;
            p.rank[0] = {0, swa_kv, 0, swa_q, 0, glb_kv, 0, glb_q, 0, d_ff, 0, cfg.n_vocab};
            return p;
        }

        p.n_ranks = 2;
        const auto head_split = [](int tuned, const char* key, int total, int fallback) {
            if (tuned != -1) return tuned;
            if (const char* value = std::getenv(key)) {
                const int n = std::atoi(value);
                if (n > 0 && n < total) return n;
            }
            return fallback;
        };
        // Rank 0 = RX 9060 XT (~1/3 compute/BW), Rank 1 = RX 9070 XT (~2/3 compute/BW)
        // SWA: 5/16 (31.25%) on 9060, 11/16 (68.75%) on 9070 (gqa_ratio = swa_q / swa_kv)
        const int32_t swa_gqa = std::max(1, swa_q / std::max(1, swa_kv));
        const int32_t swa_kv0 = head_split(tune ? tune->swa_kv0 : -1, "G4_SWA_KV0", swa_kv,
                                           std::max(1, (swa_kv * 5) / 16));
        const int32_t swa_kv1 = swa_kv - swa_kv0;

        // Global: 1/4 (25%) on 9060, 3/4 (75%) on 9070 (gives 9060 relief on D512!)
        const int32_t glb_gqa = std::max(1, glb_q / std::max(1, glb_kv));
        const int32_t glb_kv0 = head_split(tune ? tune->glb_kv0 : -1, "G4_GLB_KV0", glb_kv,
                                           std::max(1, glb_kv / 4));
        const int32_t glb_kv1 = glb_kv - glb_kv0;

        // FFN: 256-aligned split slightly under 1:2 -> 21504 => 6912 (27*256) + 14592 (57*256).
        // At 28 blocks (exact 1/3) the 9060 FFN stage was 0.5 ms/token slower than the 9070 and the 9070
        // waited at AR2; 27 balances it (12/05: decode M=1 -2%, M=3 -1.3%, prefill unchanged).
        const int32_t n_blocks_ff = d_ff / 256;
        if (tune) {
            const auto valid = [](int value, int limit) { return value == -1 || (value > 0 && value < limit); };
            if (!valid(tune->ff0_blocks, n_blocks_ff) || !valid(tune->vocab0, cfg.n_vocab) ||
                (tune->vocab0 != -1 && tune->vocab0 % 256) ||
                !valid(tune->swa_kv0, swa_kv) || !valid(tune->glb_kv0, glb_kv))
                throw std::invalid_argument("invalid g4_load_ex TP2 slice");
        }
        // G4_FF0_BLOCKS / G4_VOCAB0 override the 9060 share (256-col FFN blocks / vocab rows, 256-aligned)
        int32_t ff0_blocks  = std::max(1, (n_blocks_ff * 9) / 28);
        if (tune && tune->ff0_blocks != -1) {
            ff0_blocks = tune->ff0_blocks;
        } else if (const char * e = std::getenv("G4_FF0_BLOCKS")) {
            const int32_t v = std::atoi(e);
            if (v >= 1 && v < n_blocks_ff) ff0_blocks = v;
        }
        const int32_t ff0 = ff0_blocks * 256;
        const int32_t ff1 = d_ff - ff0;

        // Vocab: 256-aligned split balanced for LM head throughput (~29.3% on 9060, ~70.7% on 9070):
        //   262144 => 76800 + 185344 (balances 9060 vs 9070 LM head time on both M=1 and M=3)
        int32_t v0 = (((cfg.n_vocab * 300) / 1024) / 256) * 256;
        if (v0 < 256) v0 = ((cfg.n_vocab / 3) / 256) * 256;
        if (tune && tune->vocab0 != -1) {
            v0 = tune->vocab0;
        } else if (const char * e = std::getenv("G4_VOCAB0")) {
            const int32_t v = (std::atoi(e) / 256) * 256;
            if (v >= 256 && v < cfg.n_vocab) v0 = v;
        }
        const int32_t v1 = cfg.n_vocab - v0;

        p.rank[0] = {
            0, swa_kv0, 0, swa_kv0 * swa_gqa,
            0, glb_kv0, 0, glb_kv0 * glb_gqa,
            0, ff0,
            0, v0
        };
        p.rank[1] = {
            swa_kv0, swa_kv1, swa_kv0 * swa_gqa, swa_kv1 * swa_gqa,
            glb_kv0, glb_kv1, glb_kv0 * glb_gqa, glb_kv1 * glb_gqa,
            ff0, ff1,
            v0, v1
        };
        return p;
    }
};

struct VRAMBudget {
    double weights_gib[2]   = {0.0, 0.0};
    double kv_global_gib[2] = {0.0, 0.0};
    double kv_swa_gib[2]    = {0.0, 0.0};
    double scratch_gib[2]   = {0.0, 0.0};
    double total_gib(int r) const {
        return weights_gib[r] + kv_global_gib[r] + kv_swa_gib[r] + scratch_gib[r];
    }
};

inline VRAMBudget estimate_vram_budget(
    const Gemma4Config & cfg,
    const GGUFFile & f,
    const TPShardPlan & plan,
    int32_t max_ctx,
    g4_kv_mode_t kv_mode) {
    VRAMBudget b;
    constexpr double GIB = 1024.0 * 1024.0 * 1024.0;

    // Tally actual GGUF tensor bytes per rank
    auto add_replicated = [&](size_t bytes) {
        for (int r = 0; r < plan.n_ranks; ++r) b.weights_gib[r] += (double)bytes / GIB;
    };
    auto add_split = [&](size_t bytes, double frac0) {
        if (plan.n_ranks == 1) {
            b.weights_gib[0] += (double)bytes / GIB;
        } else {
            b.weights_gib[0] += (double)bytes * frac0 / GIB;
            b.weights_gib[1] += (double)bytes * (1.0 - frac0) / GIB;
        }
    };

    for (const auto & t : f.tensors()) {
        if (t.name == "token_embd.weight") {
            add_replicated(t.nbytes); // small lookup or replicated; lm_head sharded if untied
        } else if (t.name == "output.weight") {
            add_split(t.nbytes, (double)plan.rank[0].vocab_count / (double)cfg.n_vocab);
        } else if (t.name.find("ffn_gate.weight") != std::string::npos ||
                   t.name.find("ffn_up.weight")   != std::string::npos ||
                   t.name.find("ffn_down.weight") != std::string::npos) {
            const int32_t d_ff = cfg.layers.empty() ? 21504 : cfg.layers[0].d_ff;
            add_split(t.nbytes, (double)plan.rank[0].ff_count / (double)d_ff);
        } else if (t.name.find("attn_q.weight") != std::string::npos ||
                   t.name.find("attn_k.weight") != std::string::npos ||
                   t.name.find("attn_v.weight") != std::string::npos ||
                   t.name.find("attn_output.weight") != std::string::npos) {
            // Determine layer index to know SWA vs Global fraction
            int32_t il = 0;
            if (t.name.rfind("blk.", 0) == 0) il = std::atoi(t.name.c_str() + 4);
            const bool is_swa = (il >= 0 && il < (int32_t)cfg.layers.size()) ? cfg.layers[(size_t)il].is_swa : true;
            double frac0 = is_swa
                ? (double)plan.rank[0].swa_kv_count / (double)(plan.rank[0].swa_kv_count + (plan.n_ranks > 1 ? plan.rank[1].swa_kv_count : 0))
                : (double)plan.rank[0].glb_kv_count / (double)(plan.rank[0].glb_kv_count + (plan.n_ranks > 1 ? plan.rank[1].glb_kv_count : 0));
            add_split(t.nbytes, frac0);
        } else {
            add_replicated(t.nbytes);
        }
    }

    // KV Cache (Q8_0: 34 bytes per 32 elements)
    for (const auto & ls : cfg.layers) {
        if (!ls.has_kv) continue;
        for (int r = 0; r < plan.n_ranks; ++r) {
            if (ls.is_swa) {
                const int32_t n_kv = plan.rank[r].swa_kv_count;
                const size_t bytes_per_tok = 2 * ggml_row_bytes(GGMLType::Q8_0, (int64_t)n_kv * ls.head_dim);
                const size_t cap = (size_t)std::min(max_ctx, cfg.n_swa_win + 256);
                b.kv_swa_gib[r] += (double)(cap * bytes_per_tok) / GIB;
            } else {
                const int32_t n_kv = plan.rank[r].glb_kv_count;
                const int32_t n_bufs = (kv_mode == G4_KV_SINGLE_V && ls.k_eq_v) ? 1 : 2;
                const size_t bytes_per_tok = (size_t)n_bufs * ggml_row_bytes(GGMLType::Q8_0, (int64_t)n_kv * ls.head_dim);
                b.kv_global_gib[r] += (double)((size_t)max_ctx * bytes_per_tok) / GIB;
            }
        }
    }

    for (int r = 0; r < plan.n_ranks; ++r) {
        b.scratch_gib[r] = 0.45; // Activations, prefill buffers, AR staging
    }
    return b;
}

} // namespace g4
