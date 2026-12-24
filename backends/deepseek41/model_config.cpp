#include "model_config.hpp"

#include <algorithm>
#include <sstream>

namespace dsv41 {

bool EngramConfig::compute_row_ids(int engram_li, const int32_t* comp, size_t pos, int64_t* out_rows) const {
    if (engram_li < 0 || static_cast<size_t>(engram_li) >= layers.size()) return false;
    if (comp[pos] < 0) return false;

    const uint32_t ng = ngram_size;
    const uint32_t hpn = heads_per_ngram;
    const uint32_t cols = cols_per_layer();
    const int64_t* mult = multipliers.data() + static_cast<size_t>(engram_li) * ng;
    const int64_t* prm  = primes.data() + static_cast<size_t>(engram_li) * cols;
    const int64_t* off  = head_offsets.data() + static_cast<size_t>(engram_li) * cols;

    int64_t prod[8] = {};
    bool blocked = false;
    for (uint32_t s = 0; s < ng; ++s) {
        int64_t tok = compressed_pad_id;
        if (!blocked) {
            if (pos < s || comp[pos - s] < 0) {
                blocked = true;
            } else {
                tok = comp[pos - s];
            }
        }
        prod[s] = tok * mult[s];
    }

    int64_t rolling = prod[0];
    for (uint32_t n = 1; n < ng; ++n) {
        rolling ^= prod[n];
        for (uint32_t h = 0; h < hpn; ++h) {
            uint32_t c = (n - 1) * hpn + h;
            out_rows[c] = (rolling % prm[c]) + off[c];
        }
    }
    return true;
}

bool DeepSeekV41Config::parse_from_gguf(const GgufModel& model, std::string* err) {
    if (!model.get_str("general.architecture", arch)) {
        if (err) *err = "missing general.architecture in GGUF";
        return false;
    }
    if (arch != "deepseek41") {
        if (err) *err = "expected general.architecture='deepseek41', got '" + arch + "'";
        return false;
    }

    auto req_u32 = [&](const char* k, uint32_t& dst) -> bool {
        if (!model.get_u32(k, dst)) {
            if (err) *err = std::string("missing GGUF u32 key: ") + k;
            return false;
        }
        return true;
    };
    auto req_f32 = [&](const char* k, float& dst) -> bool {
        if (!model.get_f32(k, dst)) {
            if (err) *err = std::string("missing GGUF f32 key: ") + k;
            return false;
        }
        return true;
    };

    if (!req_u32("deepseek41.embedding_length", hidden_size) ||
        !req_u32("deepseek41.block_count", num_hidden_layers) ||
        !req_u32("deepseek41.attention.head_count", num_attention_heads) ||
        !req_u32("deepseek41.attention.key_length", head_dim) ||
        !req_u32("deepseek41.rope.dimension_count", qk_rope_head_dim) ||
        !req_u32("deepseek41.attention.q_lora_rank", q_lora_rank) ||
        !req_u32("deepseek41.attention.output_lora_rank", o_lora_rank) ||
        !req_u32("deepseek41.attention.output_group_count", o_groups) ||
        !req_u32("deepseek41.expert_count", n_routed_experts) ||
        !req_u32("deepseek41.expert_used_count", num_experts_per_tok) ||
        !req_u32("deepseek41.expert_feed_forward_length", moe_intermediate_size) ||
        !req_u32("deepseek41.attention.sliding_window", sliding_window) ||
        !req_u32("deepseek41.hyper_connection.count", hc_mult) ||
        !req_u32("deepseek41.hyper_connection.sinkhorn_iterations", hc_sinkhorn_iters) ||
        !req_f32("deepseek41.hyper_connection.epsilon", hc_eps) ||
        !req_f32("deepseek41.attention.layer_norm_rms_epsilon", rms_norm_eps) ||
        !req_u32("deepseek41.attention.indexer.head_count", index_n_heads) ||
        !req_u32("deepseek41.attention.indexer.key_length", index_head_dim) ||
        !req_u32("deepseek41.attention.indexer.top_k", index_topk) ||
        !req_u32("deepseek41.attention.indexer.candidate_top_k_blocks", candidate_topk_blocks) ||
        !req_u32("deepseek41.attention.indexer.candidate_block_size", candidate_block_size) ||
        !req_u32("deepseek41.context_length", max_position_embeddings) ||
        !req_u32("deepseek41.rope.scaling.original_context_length", rope_orig_ctx) ||
        !req_f32("deepseek41.rope.freq_base", rope_theta) ||
        !req_f32("deepseek41.attention.compress_rope_freq_base", compress_rope_theta) ||
        !req_f32("deepseek41.rope.scaling.factor", rope_factor) ||
        !req_f32("deepseek41.rope.scaling.yarn_beta_fast", rope_beta_fast) ||
        !req_f32("deepseek41.rope.scaling.yarn_beta_slow", rope_beta_slow)) {
        return false;
    }

    model.get_i32("deepseek41.attention.indexer.candidate_source_layer", candidate_source_layer_id);
    model.get_f32("deepseek41.expert_weights_scale", routed_scaling_factor);
    model.get_u32("tokenizer.ggml.bos_token_id", bos_token_id);
    model.get_u32("tokenizer.ggml.eos_token_id", eos_token_id);

    std::vector<float> clamp_arr;
    if (model.get_f32_array("deepseek41.swiglu_clamp_exp", clamp_arr) && !clamp_arr.empty()) {
        swiglu_limit = clamp_arr[0];
    }

    if (const auto* emb = model.find_tensor("token_embd.weight")) {
        vocab_size = static_cast<uint32_t>(emb->dims[1]);
    } else {
        if (err) *err = "missing token_embd.weight tensor";
        return false;
    }

    if (!model.get_u32_array("deepseek41.attention.compress_ratios", compress_ratios) ||
        compress_ratios.size() < num_hidden_layers) {
        if (err) *err = "missing or short deepseek41.attention.compress_ratios";
        return false;
    }
    if (!model.get_u32_array("deepseek41.attention.kv_source_layers", kv_source_layer_ids)) {
        if (err) *err = "missing deepseek41.attention.kv_source_layers";
        return false;
    }
    if (!model.get_u32_array("deepseek41.attention.indexer.source_layers", index_source_layer_ids)) {
        if (err) *err = "missing deepseek41.attention.indexer.source_layers";
        return false;
    }

    // Parse Engram (per-layer embedding) metadata if present.
    if (model.get_u32_array("deepseek41.ple.layers", engram.layers) && !engram.layers.empty()) {
        engram.present = true;
        model.get_u32("deepseek41.ple.ngram_size", engram.ngram_size);
        model.get_u32("deepseek41.ple.heads_per_ngram", engram.heads_per_ngram);
        model.get_u32("deepseek41.embedding_length_per_layer_input", engram.head_dim);
        model.get_u32("deepseek41.engram.compressed_vocab_size", engram.compressed_vocab_size);
        model.get_i32("deepseek41.engram.pad_token_id", engram.raw_pad_token_id);
        if (!model.get_i32_array("deepseek41.engram.token_map", engram.token_map) ||
            !model.get_i64_array("deepseek41.ple.layer_multipliers", engram.multipliers) ||
            !model.get_i64_array("deepseek41.ple.head_vocab_sizes", engram.primes) ||
            !model.get_i64_array("deepseek41.ple.head_offsets", engram.head_offsets)) {
            if (err) *err = "incomplete Engram metadata in GGUF";
            return false;
        }
        if (engram.raw_pad_token_id >= 0 &&
            static_cast<size_t>(engram.raw_pad_token_id) < engram.token_map.size()) {
            engram.compressed_pad_id = engram.token_map[static_cast<size_t>(engram.raw_pad_token_id)];
        }
        size_t nl = engram.layers.size();
        size_t cols = engram.cols_per_layer();
        if (engram.multipliers.size() != nl * engram.ngram_size ||
            engram.primes.size() != nl * cols ||
            engram.head_offsets.size() != nl * cols) {
            if (err) *err = "Engram array size mismatch in GGUF metadata";
            return false;
        }
    }

    // Build per-layer topology.
    topo.clear();
    topo.resize(num_hidden_layers);
    int cur_kv_src = -1;
    int cur_kv_idx = -1;
    int cur_ix_src = -1;
    for (uint32_t l = 0; l < num_hidden_layers; ++l) {
        LayerTopology& lt = topo[l];
        lt.layer = l;
        lt.compress_ratio = compress_ratios[l];
        lt.engram_idx = engram.present ? engram.layer_index(l) : -1;

        auto kv_it = std::find(kv_source_layer_ids.begin(), kv_source_layer_ids.end(), l);
        if (kv_it != kv_source_layer_ids.end()) {
            lt.owns_kv_src = true;
            cur_kv_src = static_cast<int>(l);
            cur_kv_idx = static_cast<int>(kv_it - kv_source_layer_ids.begin());
            lt.has_comp_gate = (lt.compress_ratio == 2);
        }
        if (lt.compress_ratio > 0) {
            lt.kv_src_layer = cur_kv_src;
            lt.kv_src_idx = cur_kv_idx;
        }

        if (std::find(index_source_layer_ids.begin(), index_source_layer_ids.end(), l) !=
            index_source_layer_ids.end()) {
            lt.owns_ix_src = true;
            cur_ix_src = static_cast<int>(l);
        }
        if (lt.compress_ratio > 0) {
            lt.ix_src_layer = cur_ix_src;
        }
        lt.is_cand_src = (static_cast<int32_t>(l) == candidate_source_layer_id);
        lt.uses_cand = (lt.owns_ix_src && static_cast<int32_t>(l) > candidate_source_layer_id);
    }

    return true;
}

bool DeepSeekV41Config::validate_tensors(const GgufModel& model, std::string* err) const {
    auto req = [&](const std::string& name, uint64_t ne0, uint64_t ne1 = 0, uint64_t ne2 = 0) -> bool {
        const auto* t = model.find_tensor(name);
        if (!t) {
            if (err) *err = "missing required tensor: " + name;
            return false;
        }
        if (t->dims[0] != ne0 || (ne1 && t->dims[1] != ne1) || (ne2 && t->dims[2] != ne2)) {
            if (err) {
                std::ostringstream os;
                os << "shape mismatch for " << name << ": got [" << t->dims[0] << ", "
                   << t->dims[1] << ", " << t->dims[2] << "], expected [" << ne0 << ", "
                   << ne1 << ", " << ne2 << "]";
                *err = os.str();
            }
            return false;
        }
        return true;
    };

    if (!req("token_embd.weight", hidden_size, vocab_size) ||
        !req("output_norm.weight", hidden_size) ||
        !req("output.weight", hidden_size, vocab_size)) {
        return false;
    }

    if (engram.present) {
        const auto* ple = model.find_tensor("per_layer_token_embd.weight");
        if (!ple) {
            if (err) *err = "missing per_layer_token_embd.weight for Engram";
            return false;
        }
        if (ple->dims[0] != engram.head_dim) {
            if (err) *err = "per_layer_token_embd.weight dim0 != engram.head_dim";
            return false;
        }
    }

    const uint64_t D = hidden_size;
    const uint64_t FF = moe_intermediate_size;
    const uint64_t hc_rows = (2 + hc_mult) * hc_mult; // 24
    const uint64_t hc_cols = hc_mult * D;             // 20480

    for (uint32_t l = 0; l < num_hidden_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const LayerTopology& lt = topo[l];

        if (!req(p + "attn_norm.weight", D) ||
            !req(p + "ffn_norm.weight", D) ||
            !req(p + "attn_q_a_norm.weight", q_lora_rank) ||
            !req(p + "attn_kv_a_norm.weight", head_dim) ||
            !req(p + "attn_sinks.weight", num_attention_heads) ||
            !req(p + "attn_q_a.weight", D, q_lora_rank) ||
            !req(p + "attn_q_b.weight", q_lora_rank, static_cast<uint64_t>(num_attention_heads) * head_dim) ||
            !req(p + "attn_kv.weight", D, head_dim) ||
            !req(p + "attn_output_a.weight",
                 (num_attention_heads / o_groups) * head_dim,
                 static_cast<uint64_t>(o_groups) * o_lora_rank) ||
            !req(p + "attn_output_b.weight", static_cast<uint64_t>(o_groups) * o_lora_rank, D) ||
            !req(p + "hc_attn_fn.weight", hc_cols, hc_rows) ||
            !req(p + "hc_attn_base.weight", hc_rows) ||
            !req(p + "hc_attn_scale.weight", 3) ||
            !req(p + "hc_ffn_fn.weight", hc_cols, hc_rows) ||
            !req(p + "hc_ffn_base.weight", hc_rows) ||
            !req(p + "hc_ffn_scale.weight", 3) ||
            !req(p + "ffn_gate_inp.weight", D, n_routed_experts) ||
            !req(p + "exp_probs_b.bias", n_routed_experts) ||
            !req(p + "ffn_gate_shexp.weight", D, FF) ||
            !req(p + "ffn_up_shexp.weight", D, FF) ||
            !req(p + "ffn_down_shexp.weight", FF, D) ||
            !req(p + "ffn_gate_exps.weight", D, FF, n_routed_experts) ||
            !req(p + "ffn_up_exps.weight", D, FF, n_routed_experts) ||
            !req(p + "ffn_down_exps.weight", FF, D, n_routed_experts)) {
            return false;
        }

        if (lt.owns_kv_src) {
            if (!req(p + "attn_compressor_kv.weight", D, head_dim) ||
                !req(p + "attn_compressor_norm.weight", head_dim) ||
                !req(p + "indexer.attn_k.weight", head_dim, index_head_dim) ||
                !req(p + "indexer.k_norm.weight", index_head_dim)) {
                return false;
            }
            if (lt.has_comp_gate && !req(p + "attn_compressor_gate.weight", D, head_dim)) {
                return false;
            }
        }
        if (lt.owns_ix_src) {
            if (!req(p + "indexer.attn_q_b.weight", q_lora_rank,
                     static_cast<uint64_t>(index_n_heads) * index_head_dim) ||
                !req(p + "indexer.proj.weight", D, index_n_heads)) {
                return false;
            }
        }
        if (lt.engram_idx >= 0) {
            const uint64_t eg_in = static_cast<uint64_t>(engram.cols_per_layer()) * engram.head_dim;
            if (!req(p + "engram_kv.weight", eg_in, static_cast<uint64_t>(hc_mult + 1) * D) ||
                !req(p + "engram_gate.weight", D, hc_mult)) {
                return false;
            }
        }
    }
    return true;
}

MemoryBreakdown compute_memory_breakdown(const GgufModel& model, const DeepSeekV41Config& cfg) {
    MemoryBreakdown mb {};
    for (const auto& [name, t] : model.tensors()) {
        if (name.find("_exps.weight") != std::string::npos) {
            mb.expert_bytes += t.nbytes;
        } else if (name == "per_layer_token_embd.weight") {
            mb.engram_bytes += t.nbytes;
        } else {
            mb.dense_bytes += t.nbytes;
        }
    }
    mb.total_experts = static_cast<uint64_t>(cfg.num_hidden_layers) * cfg.n_routed_experts;
    mb.avg_expert_bytes = mb.total_experts ? (mb.expert_bytes / mb.total_experts) : 0;
    return mb;
}

} // namespace dsv41
