#pragma once
// Gemma 4 26B A4B (gemma4 MoE) model geometry.
//
// Mathematical reference: llama.cpp src/models/gemma4.cpp + llm_graph_context::build_moe_ffn (4066b9d).
// Per layer il:
//   h      = rms(x) * attn_norm
//   q      = rope(rms_head(Wq h) * q_norm)                  (NEOX; SWA base 1e4, global base 1e6 + rope_freqs)
//   k      = rope(rms_head(Wk h) * k_norm)
//   v      = rms_head(Wv h)            (global layers without attn_v: v = rms_head(Wk h), "single V")
//   a      = attention(q, k, v), scale 1.0, SWA window 1024 on SWA layers
//   x1     = x + rms(Wo a) * post_attention_norm
//   mlp    = rms(Wd (gelu(Wg n1) * Wu n1)) * post_ffw_norm_1,      n1 = rms(x1) * ffn_norm
//   logits = Wr (rms(x1) / sqrt(n_embd) * ffn_gate_inp.scale)       (F32 router)
//   p      = softmax(logits); top-8; w = p_top / sum(p_top)
//   moe    = rms(sum_k w_k * down_scale[e_k] * Wd_e (gelu(Wg_e n2) * Wu_e n2)) * post_ffw_norm_2,  n2 = rms(x1) * pre_ffw_norm_2
//            (ffn_gate_up_exps rows [0, 704) = gate, [704, 1408) = up)
//   x      = (x1 + rms(mlp + moe) * post_ffw_norm) * layer_output_scale
// Output: logits = 30 * tanh((token_embd . rms(x) * output_norm) / 30)  (tied embeddings, scaled input sqrt(n_embd)).
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace g4 { class GGUFFile; }

namespace g4moe {

inline constexpr int kQK = 32;               // Q4_0 / Q8_0 / Q8_1 block size
inline constexpr std::size_t kQ4_0Bytes = 18; // fp16 d + 16 nibble bytes
inline constexpr std::size_t kQ8_0Bytes = 34; // fp16 d + 32 int8
inline constexpr std::uint32_t kGgmlQ4_0 = 2, kGgmlF32 = 0;
inline constexpr int kMaxDecodeRows = 4;
inline constexpr int kDecodeTopK = 8;
inline constexpr int kMaxDecodeRoutes = kMaxDecodeRows * kDecodeTopK;
inline constexpr int kPromptSlots = 48;
constexpr bool cache_eligible(std::size_t resident, bool enabled, bool layer_policy) {
    return enabled && layer_policy && resident >= 4 * kPromptSlots;
}
inline constexpr int kExpertFf = 704;

struct ExpertGroup {
    int slot;
    int count;
    int routes[kMaxDecodeRows]; // original (token * top_k + rank), in increasing order
};

struct DecodeGroups {
    int count;
    ExpertGroup experts[kMaxDecodeRoutes];
};

// Each resident slot appears once per token. Its first route owns the group, including routes at different ranks.
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline ExpertGroup expert_group(const int* slots, int route, int total) {
    const int slot = slots[route];
    ExpertGroup group{slot, 0, {}};
    if (slot < 0) return group;
    for (int i = 0; i < route; ++i)
        if (slots[i] == slot) return group;
    for (int i = route; i < total; ++i)
        if (slots[i] == slot) group.routes[group.count++] = i;
    return group;
}

constexpr std::size_t q4_0_row_bytes(std::size_t k) { return k / kQK * kQ4_0Bytes; }

struct LayerCfg {
    bool swa = true;
    bool k_eq_v = false;   // global layers without attn_v: V = weightless rms of the K projection
    int n_head_kv = 8;
    int head_dim = 256;
    float rope_base = 10000.0f;
    std::size_t gate_up_bytes = 0, down_bytes = 0; // Of an expert, 0: Q4_0.
};

struct Config {
    int n_layer = 30, n_embd = 2816, n_head = 16, n_vocab = 262144;
    int n_swa = 1024, n_expert = 128, n_used = kDecodeTopK, expert_ff = kExpertFf, ff = 2112;
    int head_dim_swa = 256, head_dim_glb = 512;
    float eps = 1e-6f, softcap = 30.0f, rope_base_glb = 1e6f, rope_base_swa = 1e4f;
    std::vector<LayerCfg> layers;
    // Only routed experts determine CPU eligibility and the layout of a cache slot.
    bool q4_experts = true;
    std::size_t record_bytes = 0, all_expert_bytes = 0; // Set by use_expert_bytes.

    // Parses and validates the GGUF metadata and tensor directory. Every tensor the backend reads must
    // exist with the expected type and shape; anything else is rejected with a message in err.
    bool parse(const g4::GGUFFile& f, std::string& err);

    int q_dim(int il) const { return n_head * layers[std::size_t(il)].head_dim; }
    int kv_dim(int il) const { return layers[std::size_t(il)].n_head_kv * layers[std::size_t(il)].head_dim; }
    int max_q_dim() const { return n_head * head_dim_glb; }
    int max_kv_dim() const {
        int m = 0;
        for (const auto& l : layers) m = l.n_head_kv * l.head_dim > m ? l.n_head_kv * l.head_dim : m;
        return m ? m : 2048;
    }
    std::size_t gate_up_bytes() const { return std::size_t(2 * expert_ff) * q4_0_row_bytes(std::size_t(n_embd)); }
    std::size_t down_bytes() const { return std::size_t(n_embd) * q4_0_row_bytes(std::size_t(expert_ff)); }
    std::size_t gate_up_bytes(int il) const { const auto n = layers[std::size_t(il)].gate_up_bytes; return n ? n : gate_up_bytes(); }
    std::size_t down_bytes(int il) const { const auto n = layers[std::size_t(il)].down_bytes; return n ? n : down_bytes(); }
    // Of a slot: any expert fits.
    std::size_t expert_bytes() const { return record_bytes ? record_bytes : gate_up_bytes() + down_bytes(); }
    std::size_t all_experts() const { return all_expert_bytes ? all_expert_bytes : std::size_t(n_layer) * std::size_t(n_expert) * expert_bytes(); }
    // For files with other formats, once the layers have their sizes.
    void use_expert_bytes() {
        q4_experts = false;
        record_bytes = all_expert_bytes = 0;
        std::size_t most = 0, all = 0;
        for (int il = 0; il < n_layer; ++il) {
            const auto n = gate_up_bytes(il) + down_bytes(il);
            most = n > most ? n : most;
            all += n * std::size_t(n_expert);
        }
        record_bytes = (most + 255) / 256 * 256;
        all_expert_bytes = all;
    }
};

// The shape the backend accepts (gemma-4-26B-A4B: 30 layers, hidden 2816, 128 experts, top-8).
inline bool is_a4b_shape(std::string_view arch, unsigned layers, unsigned hidden, unsigned experts, unsigned used) {
    return arch == "gemma4" && layers == 30 && hidden == 2816 && experts == 128 && used == 8;
}

} // namespace g4moe
