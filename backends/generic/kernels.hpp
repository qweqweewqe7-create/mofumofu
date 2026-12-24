#pragma once
// Tiny glue kernels of the generic dense decoder: only what the shared g4 / mg / rdna4 kernels lack.
// All projections run on shared GEMV / WMMA kernels (see engine.hip).

#include "../gemma4/kernels_fast.hpp"
#include <rdna4/kernels/quant.hpp>
#include <rdna4/runtime/tp2_graph.hpp>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace gd {

using rdna4::kernels::QType;

// x[m] = dequant(rows + idx[m] * row_bytes) for Q4_0 / Q8_0 / Q4_K / Q5_K / Q6_K / F16 / F32 rows.
void launch_embed_rows(hipStream_t s, QType type, const void * rows, std::size_t row_bytes,
                       const int32_t * idx, float * x, int32_t M, int32_t dim);

// x += proj (proj may be null); y = RMSNorm(x) * w -> any of y_f32 / y_q8 (g4 block_q8_1) / y_f16.
void launch_add_rms_norm(hipStream_t s, float * x, const float * proj, const float * w,
                         float * y_f32, g4::block_q8_1 * y_q8, uint16_t * y_f16,
                         int32_t M, int32_t dim, float eps);

// y[m] = W x[m] for W [n, k] in Q4_0 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_XS rows, k a multiple of 64 (gemv.hip).
// stride: values between two rows of y, 0 for n.
void launch_gemv(hipStream_t s, QType type, const void * w, const g4::block_q8_1 * x, float * y,
                 int32_t m, int32_t n, int32_t k, int32_t stride = 0);

// Q/K/V epilogue, one block per (row, head): optional bias, optional QK-RMSNorm, standard (adjacent
// pairs) or NeoX (half split) RoPE over rope_dim with optional llama3 rope_freqs, Q in place, K / V
// stored FP16 into the head-major cache [n_kv, cap, head_dim] at row positions[m].
struct QkvArgs {
    float * q; const float * k; const float * v;          // [M, nq | nkv | nkv, head_dim]
    const float * q_bias, * k_bias, * v_bias;              // local slices or null
    const float * q_norm, * k_norm;                        // [head_dim] or null
    const float * rope_freqs;                              // [rope_dim / 2] or null
    const int32_t * positions;                             // [M] device
    uint16_t * k_cache, * v_cache;
    int32_t M, nq, nkv, head_dim, rope_dim, cap;
    bool neox;
    float eps, freq_base;
    float freq_scale = 1.0f;                               // linear RoPE scaling (1 / rope.scaling.factor)
};
void launch_qkv_rope_store(hipStream_t s, const QkvArgs & a);

// Causal GQA attention over the FP16 cache (head_dim 64 or 128). Local q head h maps to local KV head
// (q_head_start + h) / group - kv_head_start. Row m attends keys [attn_window_start(positions[m], window),
// positions[m]]; window <= 0 is full causal attention (mistral sliding window otherwise).
struct AttnArgs {
    const float * q;                                       // [M, nq, D]
    const uint16_t * k_cache, * v_cache;                   // [nkv, cap, D]
    const int32_t * positions;                             // [M] device
    int32_t M, nq, head_dim, cap, group, q_head_start, kv_head_start;
    float * out_f32; uint16_t * out_f16; g4::block_q8_1 * out_q8; // [M, nq * D]; f16 / q8 optional
    int32_t window = 0;                                    // sliding window (keys), 0 = off
};
// Decode (M = 1): split-K partials [n_splits, nq, D + 2] + merge (writes out_f32 and out_q8).
void launch_flash_decode(hipStream_t s, const AttnArgs & a, float * partial, int32_t n_splits);
// Prefill (any M): one pass per (row, head), writes out_f32 and out_f16.
void launch_flash_prefill(hipStream_t s, const AttnArgs & a);

// h = SiLU(gate) * up -> h_f32 and optional h_q8 / h_f16, [M, n].
void launch_swiglu(hipStream_t s, const float * gate, const float * up, float * h_f32,
                   g4::block_q8_1 * h_q8, uint16_t * h_f16, int32_t M, int32_t n);

// Argmax of one vocab shard into ONE packed SingleTransferDecodeOut (id + vocab_offset, nonfinite flag).
struct ArgmaxScratch {
    static constexpr int32_t kBlocks = 128;
    int32_t id[kBlocks];
    float val[kBlocks];
    int32_t bad[kBlocks];
};
void launch_argmax(hipStream_t s, const float * logits, int32_t n, int32_t vocab_offset,
                   ArgmaxScratch * scratch, rdna4::runtime::SingleTransferDecodeOut * out);

} // namespace gd
