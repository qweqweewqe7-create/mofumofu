#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nc {

static constexpr int32_t QK_MXFP4 = 32;

#pragma pack(push, 1)
struct block_mxfp4 {
    uint8_t e;               // E8M0 shared exponent
    uint8_t qs[QK_MXFP4 / 2]; // 32 x 4-bit E2M1 nibbles (low = 0..15, high = 16..31)
};
#pragma pack(pop)
static_assert(sizeof(block_mxfp4) == 17, "block_mxfp4 must be 17 bytes");

// Exact GGML kvalues_mxfp4 (scaled by 2x; paired with e8m0_to_fp32_half)
inline constexpr int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

// Unsigned shifted LUT (+12) for fast maddubs/dpbusd on AVX2/AVX-VNNI/AVX-512
inline constexpr uint8_t kvalues_mxfp4_u12[16] = {
    12, 13, 14, 15, 16, 18, 20, 24,
    12, 11, 10,  9,  8,  6,  4,  0,
};

inline float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000u << x;
    } else {
        bits = static_cast<uint32_t>(x - 1u) << 23;
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// NemoChonk activation: relu(limit * tanh(x / limit))^2 with limit = 16.0f
inline float relu_clamp_sqr(float x, float limit = 16.0f) {
    if (x <= 0.0f) return 0.0f;
    const float y = limit * std::tanh(x / limit);
    return y * y;
}

struct NemoConfig {
    int32_t n_layers = 40;
    int32_t n_embd = 3072;
    int32_t n_vocab = 262144;
    int32_t n_stream = 3;

    // Attention (NoPE MQA + Sparse Lightning Indexer)
    int32_t n_head = 16;
    int32_t head_dim = 256;
    int32_t indexer_n_head = 4;
    int32_t indexer_head_dim = 128;
    int32_t indexer_top_k = 2048;

    // Gated Delta Product (GDP / SSM)
    int32_t ssm_conv_kernel = 4;
    int32_t ssm_n_group = 24;
    int32_t ssm_d_state = 128;
    int32_t ssm_d_inner = 1536; // 24 * 64
    int32_t ssm_householder = 3;
    float   ssm_decay_min = 0.0f;

    // MoE (Latent MXFP4 + BF16 shared)
    int32_t n_expert = 512;
    int32_t n_expert_used = 10;
    int32_t moe_latent_size = 768;
    float   expert_weights_scale = 3.16f;
    bool    expert_weights_norm = true;
    bool    router_bias_on_logits = false;

    // Norms & activation
    float rms_eps = 1e-5f;
    float ln_eps = 1e-6f;
    float relu_clamp = 16.0f;

    // Per-layer arrays (size = n_layers)
    std::vector<int32_t> head_count_kv; // 0 = GDP/SSM, 1 = MQA
    std::vector<int32_t> n_ff;          // >0 = dense FFN (12288)
    std::vector<int32_t> n_ff_exp;      // >0 = MoE (4096)

    int32_t ssm_v_dim() const { return ssm_d_inner / ssm_n_group; } // 64
    int32_t ssm_channels() const {
        return ssm_n_group * (ssm_d_state + ssm_householder * (ssm_d_state + ssm_v_dim())); // 16896
    }

    bool is_recr(int32_t il) const { return il >= 0 && il < n_layers && head_count_kv[il] == 0; }
    bool is_attn(int32_t il) const { return il >= 0 && il < n_layers && head_count_kv[il] > 0; }
    bool is_dense_ffn(int32_t il) const { return il >= 0 && il < n_layers && n_ff[il] > 0 && n_ff_exp[il] == 0; }
    bool is_moe(int32_t il) const { return il >= 0 && il < n_layers && n_ff_exp[il] > 0; }
    bool has_ffn(int32_t il) const { return is_dense_ffn(il) || is_moe(il); }

    int32_t n_recr_layers() const {
        int32_t c = 0;
        for (int32_t i = 0; i < n_layers; ++i) if (is_recr(i)) ++c;
        return c;
    }
    int32_t n_attn_layers() const {
        int32_t c = 0;
        for (int32_t i = 0; i < n_layers; ++i) if (is_attn(i)) ++c;
        return c;
    }
    int32_t n_moe_layers() const {
        int32_t c = 0;
        for (int32_t i = 0; i < n_layers; ++i) if (is_moe(i)) ++c;
        return c;
    }

    size_t expert_up_bytes(int32_t il) const {
        return static_cast<size_t>(n_ff_exp[il]) * (moe_latent_size / QK_MXFP4) * sizeof(block_mxfp4);
    }
    size_t expert_down_bytes(int32_t il) const {
        return static_cast<size_t>(moe_latent_size) * (n_ff_exp[il] / QK_MXFP4) * sizeof(block_mxfp4);
    }
    size_t expert_pair_bytes(int32_t il) const {
        return expert_up_bytes(il) + expert_down_bytes(il);
    }

    static NemoConfig default_nano_95b() {
        NemoConfig c;
        c.head_count_kv = {
            0,0,0,1, 0,0,0,1, 0,0,0,0, 1,0,0,0,
            0,1,0,0, 0,0,1,0, 0,0,0,1, 0,0,0,0,
            1,0,0,0, 1,0,0,0
        };
        c.n_ff = {
            12288,12288,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
            0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
            0,0,0,0, 0,0,12288,12288
        };
        c.n_ff_exp = {
            0,0,0,4096, 4096,4096,0,4096, 4096,4096,4096,0, 4096,4096,4096,4096,
            0,4096,4096,4096, 4096,0,4096,4096, 4096,4096,0,4096, 4096,4096,4096,0,
            4096,4096,4096,0, 4096,4096,0,0
        };
        return c;
    }
};

} // namespace nc
