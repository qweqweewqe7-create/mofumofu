#pragma once

#include "ggml_quants.hpp"
#include "hip_common.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4 {

// 16-byte aligned Q8_1 activation block (32 elements, FP32 d & s = d * sum(qs); qs is 16B aligned for uint4 loads)
struct alignas(16) block_q8_1 {
    float   d;
    float   s;
    int32_t pad[2];
    int8_t  qs[32];
};
static_assert(sizeof(block_q8_1) == 48, "block_q8_1 size mismatch");

// Quantize FP32 X[M, K] -> block_q8_1 Y[M, K/32]
void launch_quantize_q8_1(hipStream_t stream, const float * X, block_q8_1 * Y, int32_t M, int32_t K);

// Fused RMSNorm + Quantize Q8_1 (also optionally writes FP32 norm if fp32_out != nullptr)
void launch_rms_norm_q8_1(
    hipStream_t stream,
    const float * x,
    const float * w,
    block_q8_1 * q8_out,
    float * fp32_out,
    int32_t M,
    int32_t dim,
    float eps);

// Fused GeGLU + Quantize Q8_1: q8_out = quant(gelu_tanh(gate) * up)
void launch_geglu_q8_1(
    hipStream_t stream,
    const float * gate,
    const float * up,
    block_q8_1 * q8_out,
    int32_t M,
    int32_t dim);

// SoA Tiled Q8_0 activation writers for 2x-rate INT8 WMMA prefill (Q4_0 / Q8_0 weights):
// Layout inside q8_soa buffer (requires >= ((M+127)&~127)*K*9/8 + 256 bytes, K % 32 == 0):
//   qs: int8_t[M_tile/128][K/32][128][32]  (4096B per K-block, 100% coalesced)
//   d:  float[M_tile/128][K/32][128]       (placed at 256B-aligned offset after qs)
void launch_quantize_q8_soa_tiled(hipStream_t stream, const float * X, void * q8_soa, int32_t M, int32_t K);
void launch_rms_norm_q8_soa_tiled(
    hipStream_t stream, const float * x, const float * w,
    void * q8_soa, int32_t M, int32_t dim, float eps);
void launch_geglu_q8_soa_tiled(
    hipStream_t stream, const float * gate, const float * up,
    void * q8_soa, int32_t M, int32_t dim);

// Prefill FP16 activation writers (skip Q8_1 quant+dequant roundtrip for FP16 WMMA GEMM!)
// When tiled=true, writes contiguous [M/128, K/32, 128, 32] tiles (requires K % 32 == 0 and >= groups(M,128)*128*K elems).
void launch_fp32_to_f16(hipStream_t stream, const float * X, uint16_t * Y_f16, int64_t n_elems);
void launch_fp32_to_f16_tiled(hipStream_t stream, const float * X, uint16_t * Y_f16, int32_t M, int32_t K);
void launch_rms_norm_f16(
    hipStream_t stream, const float * x, const float * w,
    uint16_t * f16_out, float * fp32_out, int32_t M, int32_t dim, float eps, bool out_tiled = false);
void launch_geglu_f16(
    hipStream_t stream, const float * gate, const float * up,
    uint16_t * f16_out, int64_t n_elems);
void launch_geglu_f16_tiled(
    hipStream_t stream, const float * gate, const float * up,
    uint16_t * f16_out, int32_t M, int32_t dim);

// Prefill FP8 E4M3 activation writers (per-row amax/240 scale for gfx12 FP8 WMMA GEMM!)
void launch_fp32_to_fp8_rows(
    hipStream_t stream, const float * X, uint8_t * Y_fp8, float * Y_sc, int32_t M, int32_t dim);
void launch_rms_norm_fp8(
    hipStream_t stream, const float * x, const float * w,
    uint8_t * fp8_out, float * fp8_sc, int32_t M, int32_t dim, float eps);
void launch_geglu_fp8(
    hipStream_t stream, float * gate_inout, const float * up,
    uint8_t * fp8_out, float * fp8_sc, int32_t M, int32_t dim);

// Fused Q-RMSNorm + NEOX RoPE (1 wave32 per head, zero LDS, zero barriers!)
void launch_qnorm_rope_neox_fast(
    hipStream_t stream,
    float * q,                    // in-place [M, n_heads, head_dim]
    const float * q_norm_w,       // [head_dim]
    const float * rope_freqs,     // [head_dim/2] or nullptr
    const int32_t * positions_dev,// [M]
    int32_t M,
    int32_t n_heads,
    int32_t head_dim,
    float eps,
    float freq_base);

// Fused KV norm + RoPE + Q8_0 cache store (1 wave32 per KV head, zero LDS!)
// In single_v_k_eq_v mode: normalizes K_raw (weightless) and stores into V_cache only!
// In 2-buf mode: stores weightless-normed V_src into V_cache AND k_norm+RoPE'd K_src into K_cache!
void launch_kv_norm_rope_store_q8_fast(
    hipStream_t stream,
    const float * k_src,          // [M, n_kv_heads, head_dim]
    const float * v_src,          // [M, n_kv_heads, head_dim] (may alias k_src if k_eq_v)
    const float * k_norm_w,       // [head_dim]
    const float * rope_freqs,     // [head_dim/2] or nullptr
    const int32_t * positions_dev,// [M]
    int8_t * k_qs,                // [n_kv_heads, cap, head_dim] (nullptr if single_v_k_eq_v)
    uint16_t * k_d,               // [n_kv_heads, cap, head_dim/32]
    int8_t * v_qs,                // [n_kv_heads, cap, head_dim]
    uint16_t * v_d,               // [n_kv_heads, cap, head_dim/32]
    int32_t M,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    bool is_swa_ring,
    bool single_v_k_eq_v,
    float eps,
    float freq_base);

// Fused: proj_norm = RMSNorm(proj, post_w); x = (x + proj_norm) * (scale ? *scale : 1);
//        if (next_q8_out) next_q8_out = quant_q8_1(RMSNorm(x, next_pre_w))
// Decode: TP2 BF16 AllReduce of proj fused with post_norm_add_pre_norm (one block per row, M <= 16).
// G4_AR_FUSE=0 disables (callers then use launch_tp2_allreduce_fast + launch_post_norm_add_pre_norm_q8_1).
bool tp2_ar_post_norm_supported(int32_t M, int32_t dim);
void launch_tp2_ar_post_norm_q8_1(
    hipStream_t stream, TP2AllReduceRing & ring, int rank, int slot, int token,
    float * x, const float * proj, const float * post_w, const float * scale_dev,
    const float * next_pre_w, block_q8_1 * next_q8_out, float * next_fp32_out,
    int32_t M, int32_t dim, float eps);
// HIP-graph-safe variant of the fused AllReduce + post-norm (same kernel, same arithmetic): the ring token is
// *token_base_dev + call_offset (G4StepArgs::ar_token_base), the slot is token % kSlots, resolved on device.
void launch_tp2_ar_post_norm_q8_1_graph(
    hipStream_t stream, TP2AllReduceRing & ring, int rank, const int * token_base_dev, int call_offset,
    float * x, const float * proj, const float * post_w, const float * scale_dev,
    const float * next_pre_w, block_q8_1 * next_q8_out, float * next_fp32_out,
    int32_t M, int32_t dim, float eps);

void launch_post_norm_add_pre_norm_q8_1(
    hipStream_t stream,
    float * x,                    // in-place residual [M, dim]
    const float * proj,           // [M, dim]
    const float * post_w,         // [dim]
    const float * scale_dev,      // [1] or nullptr
    const float * next_pre_w,     // [dim] or nullptr (if nullptr, skips pre-norm)
    block_q8_1 * next_q8_out,     // [M, dim/32] or nullptr
    float * next_fp32_out,        // [M, dim] or nullptr
    int32_t M,
    int32_t dim,
    float eps,
    uint16_t * next_f16_out = nullptr,  // optional FP16 pre-norm output for prefill WMMA
    uint8_t * next_fp8_out = nullptr,   // optional FP8 E4M3 pre-norm output for FP8 WMMA
    float * next_fp8_sc = nullptr,      // [M] per-row FP8 E4M3 scales when next_fp8_out != nullptr
    bool f16_tiled = false,             // write next_f16_out in [M/128, dim/32, 128, 32] tiles
    bool q8_soa_tiled = false);         // write next_q8_out in SoA Tile128x32 Q8 layout for INT8 WMMA

// Fast multi-column (M = 1..4) gfx12 sdot4 GEMV: reads each weight block ONCE for all M tokens!
// Supports Q4_K, Q5_K, Q6_K, Q4_0, Q8_0. Returns false if wtype or M > 4 requires fallback.
bool launch_gemv_q8_1_fast(
    hipStream_t stream,
    GGMLType wtype,
    const void * W,
    const block_q8_1 * X_q8,
    float * Y,
    int32_t M,
    int32_t N,
    int32_t K);

// Fused 2-way or 3-way GEMV (same weight type & input X_q8, e.g. Q+K or Q+K+V) in ONE launch!
bool launch_gemv_multi_q8_1_fast(
    hipStream_t stream,
    GGMLType wtype,
    const void * W0, int32_t N0, float * Y0,
    const void * W1, int32_t N1, float * Y1,
    const void * W2, int32_t N2, float * Y2,
    const block_q8_1 * X_q8,
    int32_t M,
    int32_t K);

// Fused FFN Gate + Up GEMV + GeGLU + Q8_1 quantization in ONE launch (zero intermediate gate/up traffic!)
bool launch_gemv_gate_up_geglu_q8_1_fast(
    hipStream_t stream,
    GGMLType wtype,
    const void * W_gate,
    const void * W_up,
    const block_q8_1 * X_q8,
    block_q8_1 * q8_out,
    int32_t M,
    int32_t N,
    int32_t K);

// Phase 2 Fast Prefill (M > 4) gfx12 FP16 WMMA GEMM:
//   - Q8_1-X variant (supports Q4_K, Q6_K, Q4_0, Q8_0)
//   - FP16-X double-buffered + XOR-swizzled + 0x6400-magic variant (Q4_K, Q6_K)
bool launch_gemm_wmma_q8_1_fast(
    hipStream_t stream,
    GGMLType wtype,
    const void * W,
    const block_q8_1 * X_q8,
    float * Y,
    int32_t M,
    int32_t N,
    int32_t K);

bool launch_gemm_wmma_f16x_fast(
    hipStream_t stream,
    GGMLType wtype,
    const void * W,
    const uint16_t * X_f16,
    float * Y,
    int32_t M,
    int32_t N,
    int32_t K,
    bool x_tiled = false,
    bool swizzle = false);

// Fused 2-way or 3-way FP16-X WMMA GEMM (e.g. Q+K or Q+K+V sharing the same X_f16 and weight type).
bool launch_gemm_wmma_f16x_multi(
    hipStream_t stream,
    GGMLType wtype,
    const void * W0, int32_t N0, float * Y0,
    const void * W1, int32_t N1, float * Y1,
    const void * W2, int32_t N2, float * Y2,
    const uint16_t * X_f16,
    int32_t M,
    int32_t K,
    bool x_tiled = false,
    bool swizzle = false);

// Fused Gate + Up + GeGLU -> FP16 (row-major or Tile128x32) WMMA GEMM for Q4_0 / Q8_0 / Q4_K.
bool launch_gemm_wmma_f16x_geglu(
    hipStream_t stream,
    GGMLType wtype,
    const void * Wg,
    const void * Wu,
    const uint16_t * X_f16,
    uint16_t * H_f16_out,
    int32_t M,
    int32_t N,
    int32_t K,
    bool x_tiled = false,
    bool y_tiled = false,
    bool swizzle = false);

// Phase 2E Fast Prefill: 2x-rate INT8 WMMA GEMM for Q4_0 / Q8_0 over SoA Tile128x32 Q8 activations
// (128x128x64 Dense/Multi, 128x64x64 paired Gate+Up+GeGLU -> SoA Tile128x32 Q8).
bool launch_gemm_wmma_q32_i8_fast(
    hipStream_t stream,
    GGMLType wtype,
    const void * W,
    const void * X_q8_soa,
    float * Y,
    int32_t M,
    int32_t N,
    int32_t K,
    bool swizzle = true);

bool launch_gemm_wmma_q32_i8_multi(
    hipStream_t stream,
    GGMLType wtype,
    const void * W0, int32_t N0, float * Y0,
    const void * W1, int32_t N1, float * Y1,
    const void * W2, int32_t N2, float * Y2,
    const void * X_q8_soa,
    int32_t M,
    int32_t K,
    bool swizzle = true);

bool launch_gemm_wmma_q32_i8_geglu(
    hipStream_t stream,
    GGMLType wtype,
    const void * Wg,
    const void * Wu,
    const void * X_q8_soa,
    void * H_q8_soa_out,
    int32_t M,
    int32_t N,
    int32_t K,
    bool swizzle = true);

// Phase 2D Fast Prefill (M > 4) gfx12 FP8 E4M3 WMMA GEMM (2x WMMA rate, BK=64, per-row W/X scale):
bool launch_gemm_wmma_fp8x_fast(
    hipStream_t stream,
    GGMLType wtype,
    const void * W,
    const float * W_ps,
    const uint8_t * X_fp8,
    const float * X_sc,
    float * Y,
    int32_t M,
    int32_t N,
    int32_t K);

// Split-K FlashDecoding for Gemma 4 decode/verify (M = 1..4) over Q8_0 KV cache.
// Supports both 2-buffer (K+V) and 1-buffer V (k_eq_v + on-the-fly 25% NEOX p-RoPE).
// Reuses each KV cache read across all M tokens (up to 4) simultaneously!
// scratch_partial must hold at least [max_splits * M * n_head_q * (head_dim + 2)] floats.
// Returns true if O_q8 was written directly inside the merge epilogue (caller can skip launch_quantize_q8_1).
bool launch_flash_decode_q8_fast(
    hipStream_t stream,
    const float * Q,              // [M, n_head_q, head_dim]
    const int8_t * K_qs,          // [n_head_kv, cap, head_dim] (unused if single_v_k_eq_v)
    const uint16_t * K_d,         // [n_head_kv, cap, head_dim/32]
    const int8_t * V_qs,          // [n_head_kv, cap, head_dim]
    const uint16_t * V_d,         // [n_head_kv, cap, head_dim/32]
    const float * k_norm_w,       // [head_dim], used if single_v_k_eq_v
    const float * rope_freqs,     // [head_dim/2], used if single_v_k_eq_v
    const int32_t * positions_dev,// [M]
    float * scratch_partial,      // [n_splits, M, n_head_q, head_dim + 2]
    float * O,                    // [M, n_head_q, head_dim]
    int32_t M,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t cache_capacity,
    int32_t swa_window,
    int32_t kv_max_pos,           // max valid written KV pos (<0 means use q_pos)
    float freq_base,
    bool single_v_k_eq_v,
    int32_t max_splits,
    const int32_t * kv_max_pos_dev = nullptr, // optional device-side override for HIP Graph replay
    int32_t forced_splits = 0,                // if >0, overrides adaptive n_splits for HIP Graph capture
    block_q8_1 * O_q8 = nullptr,              // optional fused Q8_1 output
    const int32_t * verify_positions = nullptr); // host positions for per-row decode attention

// MTP verify HIP-graph safety (G4_VERIFY_GRAPH). True iff a verify launch of this layer shape at these host
// positions takes the v2 single-grid path AND every row already uses its depth-independent split count, so all
// host-side launch scalars (per-row splits, grid, direct-row merge mask) equal those of any later verify step
// that also satisfies this predicate. Positions and kv_max_pos are read from device memory in graph mode.
// Must be called with the target rank's device current (split capacity is per device).
bool flash_decode_verify_graph_stable(
    int32_t head_dim, int32_t n_head_q, int32_t n_head_kv, bool single_v_k_eq_v,
    int32_t swa_window, int32_t max_splits, const int32_t * positions, int32_t M);

// Phase 2B: gfx12 WMMA FlashAttention Prefill (M > 4) over Head-Major SoA Q8 KV cache.
// Uses INT8 WMMA (Q*K^T) + FP16 WMMA (P*V), supporting both D=256 SWA and D=512 Global (1-buf-V & 2-buf).
void launch_flash_prefill_q8_fast(
    hipStream_t stream,
    const float * Q,              // [M, n_head_q, head_dim]
    const int8_t * K_qs,          // [n_head_kv, cap, head_dim] (unused if single_v_k_eq_v)
    const uint16_t * K_d,         // [n_head_kv, cap, head_dim/32]
    const int8_t * V_qs,          // [n_head_kv, cap, head_dim]
    const uint16_t * V_d,         // [n_head_kv, cap, head_dim/32]
    const float * k_norm_w,       // [head_dim], used if single_v_k_eq_v
    const float * rope_freqs,     // [head_dim/2], used if single_v_k_eq_v
    const int32_t * positions_dev,// [M]
    float * O,                    // [M, n_head_q, head_dim]
    int32_t M,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t cache_capacity,
    int32_t swa_window,
    int32_t kv_max_pos,
    float freq_base,
    bool single_v_k_eq_v,
    const int32_t * reach_dev = nullptr, // [M] last position each row sees (head_dim 256); default: its own
    void * panel_scratch = nullptr,      // D=512 K=V without a window: idle memory for a packed key panel (28 MB, best
    size_t panel_bytes = 0);             // 56 MB). Twice as fast, same bits; MOFU_G4_D512_FAST=0 ignores it.

// Wire-compressed TP2 Spin AllReduce:
//   - n_elems <= 65536 (decode / MTP verify): BF16 wire (2 B/val, 50% less PCIe)
//   - n_elems >  65536 (prefill): Q8-28 wire (32 B / 28 vals = 1.14 B/val, symmetric bit-identical sum)
void launch_tp2_allreduce_fast(
    hipStream_t stream,
    TP2AllReduceRing & ring,
    int rank,
    int slot,
    int token,
    float * data,
    int64_t n_elems,
    int n_blocks = 0);

// HIP-Graph-safe BF16 Spin AllReduce: reads token_base from host-pinned mapped memory on device!
void launch_tp2_allreduce_bf16_graph(
    hipStream_t stream,
    TP2AllReduceRing & ring,
    int rank,
    const int * token_base_dev,
    int call_offset,
    float * data,
    int64_t n_elems);

// Zero-sync 1-thread GPU wall_clock64() timestamp recorder for per-stage profiling
void launch_gpu_stamp(hipStream_t stream, uint64_t * buf, int idx);

// Row-wise top-k (k <= 64, row length <= 64 * 4096): out_val/out_id [n_rows, k] sorted descending,
// ids = column + id_offset. Scratch: topk_scratch_elems(n_rows, n, k) floats + ints.
int32_t topk_scratch_elems(int32_t n_rows, int32_t n, int32_t k);
void launch_topk_rows(hipStream_t stream, const float * x, int32_t n_rows, int32_t n, int32_t row_stride,
                      int32_t k, int32_t id_offset, float * scratch_val, int32_t * scratch_id,
                      float * out_val, int32_t * out_id);

} // namespace g4
