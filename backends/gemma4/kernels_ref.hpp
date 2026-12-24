#pragma once

#include "ggml_quants.hpp"
#include "hip_common.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4 {

// Embedding lookup (supports vocab-sharded or full table; outputs 0 for out-of-range tokens so TP AllReduce sums cleanly)
void launch_embed_lookup(
    hipStream_t stream,
    GGMLType wtype,
    const void * weight,
    int32_t vocab_start,
    int32_t vocab_count,
    int32_t n_embd,
    const int32_t * tokens_dev,
    int32_t n_tokens,
    float scale,
    float * out);

// RMSNorm: out[r, c] = x[r, c] * rsqrt(mean(x[r]^2) + eps) * (w ? w[c] : 1.0f)
void launch_rms_norm(
    hipStream_t stream,
    const float * x,
    const float * w, // nullptr for Gemma 4 weightless V-norm
    float * out,
    int32_t n_rows,
    int32_t dim,
    float eps);

// NEOX RoPE (in-place or out-of-place) supporting optional proportional rope_freqs[head_dim/2]
void launch_rope_neox(
    hipStream_t stream,
    const float * src,
    float * dst,
    const int32_t * positions_dev,
    const float * rope_freqs, // nullptr for standard SWA RoPE
    int32_t n_tokens,
    int32_t n_heads,
    int32_t head_dim,
    float freq_base);

// Quantize FP32 [n_tokens, n_kv_heads, head_dim] into Head-Major SoA Q8_0 KV cache
void launch_store_kv_q8_0(
    hipStream_t stream,
    const float * src,
    int8_t * kv_qs,
    uint16_t * kv_d,
    const int32_t * positions_dev,
    int32_t n_tokens,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    bool is_swa_ring);

// Reference quantized linear projection: Y[M, N] = X[M, K] * W[N, K]^T
// Note: W is stored row-major as [N rows of K quantized elements], matching GGUF layout (ne[0]=K, ne[1]=N).
void launch_matmul_quant_ref(
    hipStream_t stream,
    GGMLType wtype,
    const void * W,
    const float * X,
    float * Y,
    int32_t M,
    int32_t N,
    int32_t K);

// Reference causal attention reading Q8_0 KV cache (scale = 1.0f for Gemma 4).
// Supports BOTH:
//   - two-buffer mode (single_v_k_eq_v == false): reads separate K_cache and V_cache
//   - single-buffer K=V mode (single_v_k_eq_v == true): reads ONLY V_cache, applies attn_k_norm + NEOX p-RoPE on the fly!
void launch_attention_q8_ref(
    hipStream_t stream,
    const float * Q,              // [M, n_head_q, head_dim] (already Q-normed + RoPE'd)
    const int8_t * K_qs,          // [n_head_kv, cap, head_dim] (unused if single_v_k_eq_v)
    const uint16_t * K_d,         // [n_head_kv, cap, head_dim/32]
    const int8_t * V_qs,          // [n_head_kv, cap, head_dim]
    const uint16_t * V_d,         // [n_head_kv, cap, head_dim/32]
    const float * k_norm_w,       // [head_dim], used only when single_v_k_eq_v == true
    const float * rope_freqs,     // [head_dim/2], used only when single_v_k_eq_v == true
    const int32_t * positions_dev,// [M]
    float * O,                    // [M, n_head_q, head_dim]
    int32_t M,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t cache_capacity,
    int32_t swa_window,           // 0 for global attention, >0 for SWA
    int32_t kv_max_pos,           // max valid written KV position (<0 means clamp to q_pos)
    float freq_base,
    bool single_v_k_eq_v);

// GeGLU: out[i] = gelu_tanh(gate[i]) * up[i]
void launch_geglu(hipStream_t stream, const float * gate, const float * up, float * out, int64_t n);

// Residual add + optional scalar layer_output_scale: out[i] = (a[i] + b[i]) * (scale_dev ? scale_dev[0] : 1.0f)
void launch_add_scale(hipStream_t stream, const float * a, const float * b, const float * scale_dev, float * out, int64_t n);

// Concat two [M, D] buffers along dim 1 into [M, 2*D] (for MTP pre-projection input [x, h_nextn])
void launch_concat_lastdim(hipStream_t stream, const float * a, const float * b, float * out, int32_t M, int32_t D);

// Final logit softcapping: x[i] = cap * tanh(x[i] / cap)
void launch_softcap(hipStream_t stream, float * x, int64_t n, float cap);

// Dual-GPU host-pinned spin-sync AllReduce (in-place sum across rank 0 and rank 1 with wall_clock64 timeout)
void launch_tp2_allreduce_f32(
    hipStream_t stream,
    TP2AllReduceRing & ring,
    int rank,
    int slot,
    int token,
    float * data,
    int64_t n_elems);

} // namespace g4
