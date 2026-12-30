#pragma once

#include "../gemma4/kernels_fast.hpp"
#include "kv_q8.hpp"
#include <rdna4/runtime/tp2_graph.hpp>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace mg {

// ---- Prefill FP8 E4M3 activations (MOFU_MUSE_FP8) ----
// Row-tiled block-scaled layout for the FP8 WMMA GEMMs: an [M, K] matrix is a grid of 128-row tiles; tile (mt, kb)
// sits at index mt * (K / B) + kb and holds E4M3 codes of rows [128 mt, 128 mt + 128) x K [B kb, B kb + B) plus one
// FP32 scale per row (value = code * sc[row], sc = block amax / 448). B = 256 for the GEMM inputs written by the
// norms and the attention (Fp8Tile256: 4 slices of 64 K, one 16-byte load per lane and K step), B = 64 for the FFN
// hidden state written by the gate/up kernel (Fp8Tile64). Rows past M inside the last tile are never read.
struct alignas(16) Fp8Tile256 {
    uint8_t q[4][128][64];
    float sc[128];
};
struct alignas(16) Fp8Tile64 {
    uint8_t q[128][64];
    float sc[128];
};
static_assert(sizeof(Fp8Tile256) == 33280 && sizeof(Fp8Tile64) == 8704, "FP8 tile layout");
inline size_t fp8_tiles256_bytes(size_t M, size_t K) { return (M + 127) / 128 * (K / 256) * sizeof(Fp8Tile256); }
inline size_t fp8_tiles64_bytes(size_t M, size_t K) { return (M + 127) / 128 * (K / 64) * sizeof(Fp8Tile64); }

// Lookup token_embd[tokens[m]] (Q4_K), apply weightless RMSNorm(eps), store into x_out[M, dim],
// and fuse layer-0 pre-attn RMSNorm(attn_norm_w, eps) -> q8_out (decode) or f16_out / fp8_out (prefill).
// fp8_out: rows m land in tile rows fp8_row0 + m (image cells start anywhere inside a chunk).
void launch_embd_rms_norm_q4k(
    hipStream_t stream,
    const void * tok_embd_q4k,
    const int32_t * tokens_dev,
    const float * attn0_norm_w,
    float * x_out,
    g4::block_q8_1 * q8_out,
    uint16_t * f16_out,
    int32_t M,
    int32_t dim,
    float eps,
    Fp8Tile256 * fp8_out = nullptr,
    int32_t fp8_row0 = 0);

// QK-Norm (eps=1e-5) + optional LLAMA_ROPE_TYPE_NORM (adjacent pairs 2i, 2i+1; SWA layers only, NoPE on global)
// + KV cache store into head-major [n_kv_heads, cap, head_dim]: FP16, or Q8_0 (kv_q8.hpp, cells = n_kv_heads * cap)
// when kv_q8. The attention launches below read the same format flag.
// Supports sharded Q (q_head_count <= 32) with full replicated K/V (n_kv_heads = 2).
void launch_qknorm_rope_kv_store(
    hipStream_t stream,
    float * Q,                     // in-place [M, q_head_count, head_dim]
    const float * K_in,            // [M, n_kv_heads, head_dim]
    const float * V_in,            // [M, n_kv_heads, head_dim]
    const float * q_norm_w,        // [head_dim]
    const float * k_norm_w,        // [head_dim]
    const int32_t * positions_dev, // [M]
    void * k_cache,                // [n_kv_heads, cap, head_dim]
    void * v_cache,                // [n_kv_heads, cap, head_dim]
    bool kv_q8,
    int32_t M,
    int32_t q_head_count,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_cap,
    bool is_swa_ring,
    bool use_rope,
    float eps,
    float freq_base);

// Max token rows of the decode-style verify path (multi-row FlashDecode / fused gate-up; the g4 GEMVs take <= 4 rows
// per launch and are chunked above that). 8 = the minimum slack of the SWA KV ring (MuseConfig::kv_cap), so a verify
// window never overwrites a ring slot its own first row still reads.
inline constexpr int32_t kMaxDecodeRows = 8;

// Per-row split counts for the multi-row FlashDecode (row m uses n[m] splits; rows run concurrently).
struct RowSplits {
    int32_t n[kMaxDecodeRows];
};

// Multi-row variant of launch_flash_decode_d128_gated_q8 for M <= kMaxDecodeRows consecutive tokens:
// row m reads Q/gate row m, position pos_dev[m], partial scratch slice m (stride partial_row_floats) and writes
// Q8_1 row m. Every row is computed by exactly the M=1 kernel arithmetic (bitwise identical to M separate
// decode steps with the same split counts).
void launch_flash_decode_d128_gated_q8_rows(
    hipStream_t stream,
    const float * Q,               // [M, q_head_count, 128]
    const float * gate,            // [M, q_head_count, 128]
    const void * k_cache,
    const void * v_cache,
    bool kv_q8,
    const int32_t * pos_dev,       // [M]
    float * scratch_partial,       // [M][partial_row_floats]
    size_t partial_row_floats,
    g4::block_q8_1 * out_q8,       // [M, (q_head_count * 128) / 32]
    int32_t M,
    const RowSplits & splits,
    int32_t q_head_start,
    int32_t q_head_count,
    int32_t total_q_heads,
    int32_t n_kv_heads,
    int32_t cache_cap,
    int32_t swa_window);

// Split-K wave32 FlashDecoding for D=128 over the FP16 / Q8_0 KV cache, fusing sigmoid(gate) * attn_out
// and Q8_1 quantization directly into the merge epilogue (zero extra memory pass!).
void launch_flash_decode_d128_gated_q8(
    hipStream_t stream,
    const float * Q,               // [1, q_head_count, 128]
    const float * gate,            // [1, q_head_count, 128]
    const void * k_cache,          // [n_kv_heads, cap, 128]
    const void * v_cache,          // [n_kv_heads, cap, 128]
    bool kv_q8,
    const int32_t * pos_dev,       // [1] current token position
    float * scratch_partial,       // [n_splits, q_head_count, 130]
    g4::block_q8_1 * out_q8,       // [1, (q_head_count * 128) / 32]
    int32_t q_head_start,
    int32_t q_head_count,
    int32_t total_q_heads,
    int32_t n_kv_heads,
    int32_t cache_cap,
    int32_t swa_window,
    int32_t n_splits);

// Prefill FlashAttention for D=128 over the FP16 / Q8_0 KV cache, fusing sigmoid(gate) * attn_out -> FP16, or with
// out_fp8 != nullptr -> FP8 tiles [M, q_head_count * 128] (one scale per row and head pair; q_head_start and
// q_head_count even) instead of out_f16.
void launch_flash_prefill_d128_gated_f16(
    hipStream_t stream,
    const float * Q,               // [M, q_head_count, 128]
    const float * gate,            // [M, q_head_count, 128]
    const void * k_cache,          // [n_kv_heads, cap, 128]
    const void * v_cache,          // [n_kv_heads, cap, 128]
    bool kv_q8,
    const int32_t * positions_dev, // [M]
    uint16_t * out_f16,            // [M, q_head_count * 128] FP16
    int32_t M,
    int32_t q_head_start,
    int32_t q_head_count,
    int32_t total_q_heads,
    int32_t n_kv_heads,
    int32_t cache_cap,
    int32_t swa_window,
    Fp8Tile256 * out_fp8 = nullptr);

// Fused post_norm(proj, post_w, post_eps=1e-8) -> x += normed -> optional next_pre_norm(x, next_w, pre_eps=1e-5)
// -> q8_out / f16_out / fp8_out (rows m -> tile rows fp8_row0 + m).
void launch_post_norm_add_pre_norm_mg(
    hipStream_t stream,
    float * x,
    const float * proj,
    const float * post_w,
    const float * next_pre_w,
    g4::block_q8_1 * next_q8_out,
    uint16_t * next_f16_out,
    int32_t M,
    int32_t dim,
    float post_eps,
    float pre_eps,
    Fp8Tile256 * next_fp8_out = nullptr,
    int32_t fp8_row0 = 0);

// Fused FFN gate + up Q4_K sdot4 GEMV + SiLU(gate) * up + Q8_1 quantization in ONE launch.
// M = 1..kMaxGateUpRows (16) token rows (X_q8 [M, K/32], q8_out [M, N/32]); every weight block is read ONCE for all
// rows, and each row's arithmetic is identical to the M=1 decode instantiation (M = 9..16 serves DFlash-2 blocks).
// Waves stream gate_up_rows_per_wave(M) output rows concurrently (MOFU_MUSE_GATEUP_RPW=1|2|4 overrides; bitwise
// identical for every value).
inline constexpr int32_t kMaxGateUpRows = 16;
int gate_up_rows_per_wave(int32_t M);
void launch_gemv_gate_up_swiglu_q8_1_q4k(
    hipStream_t stream,
    const void * W_gate_q4k,
    const void * W_up_q4k,
    const g4::block_q8_1 * X_q8,
    g4::block_q8_1 * q8_out,
    int32_t N,
    int32_t K,
    int32_t M = 1);

// ---- TP2 AllReduce (Muse-owned transports over the shared g4::TP2AllReduceRing host buffers) ----
// Signals live in a Muse-owned mapped host array [kSlots][2][kArSigPerRank]: [0, kArQ8MaxBlocks) for the wide
// Q8 prefill AllReduce (value token * 16 + slice + 1), [kArQ8MaxBlocks, +kArFusedMaxRows) for the fused BF16
// AllReduce rows (value token). The g4 kernels keep their own signal array, so all three transports can share
// one token sequence and one set of data slots.
inline constexpr int32_t kArQ8MaxBlocks = 64;
inline constexpr int32_t kArFusedMaxRows = 16;
inline constexpr int32_t kArSigPerRank = kArQ8MaxBlocks + kArFusedMaxRows;
// g4 picks the BF16 wire up to this many elements and Q8-32 above it; the Muse transports keep the same rule so
// every AllReduce result stays bitwise identical to the g4 path.
inline constexpr int64_t kArBf16MaxElems = 65536;

struct ArRing {
    float * buf[2] = {nullptr, nullptr}; // device-mapped ring data (rank r writes buf[r]), kSlots * slot_elems floats
    size_t slot_elems = 0;
    int * sig = nullptr;                 // device-mapped Muse signal array
    int * err = nullptr;                 // device-mapped [2] timeout words (shared with g4 ring: had_timeout() sees them)
    uint64_t timeout_ticks = 0;
    int32_t rank = 0;
};

// Wide Q8-32 prefill AllReduce: same wire numerics as g4 k_tp2_allreduce_q8 (FP16 scale per 32 values, RNE,
// clamp +-127, sum = own_deq + peer_deq), so results are bitwise identical, but laid out as 544-byte tiles
// (32 B scales + 512 B codes) moved with 16-byte loads/stores by up to 64 blocks with a 4-slice pipeline.
// Requires n_elems % 512 == 0 and n_elems > kArBf16MaxElems. Returns false if unsupported (caller falls back).
// duplex (MOFU_MUSE_AR_DUPLEX, default on): 4 transmit + 4 receive waves per block over 8 slices, so both PCIe
// directions run concurrently (same wire bytes and arithmetic: bitwise identical to duplex = false). Both ranks
// must use the same setting (the slice count is part of the signal protocol).
bool launch_tp2_allreduce_q8_wide(
    hipStream_t stream, const ArRing & ring, int slot, int token, float * data, int64_t n_elems, bool duplex = true,
    int max_blocks = kArQ8MaxBlocks);

// Fused TP2 BF16 AllReduce + post_norm(proj) + residual add + next_pre_norm -> Q8_1 / F16, one block per row
// (M <= kArFusedMaxRows, M * dim <= kArBf16MaxElems, dim % 256 == 0, dim <= 8192). Bitwise identical to
// g4 BF16 AllReduce followed by launch_post_norm_add_pre_norm_mg; proj is read but not written back.
// token_dev != nullptr: HIP-graph mode, token = *token_dev + call_offset (slot resolved on device);
// otherwise token = token_imm.
bool launch_tp2_ar_post_norm_mg(
    hipStream_t stream, const ArRing & ring,
    const int32_t * token_dev, int32_t call_offset, int32_t token_imm,
    float * x, const float * proj, const float * post_w, const float * next_pre_w,
    g4::block_q8_1 * next_q8_out, uint16_t * next_f16_out,
    int32_t M, int32_t dim, float post_eps, float pre_eps);

// Prefill SiLU(gate) * up -> FP16 (for WMMA ffn_down).
void launch_swiglu_f16(
    hipStream_t stream,
    const float * gate,
    const float * up,
    uint16_t * f16_out,
    int64_t n_elems);

// Device scratch for the two-stage argmax (per-block best id / value / nonfinite flag).
struct ArgmaxScratch {
    static constexpr int32_t kBlocks = 128;
    int32_t id[kBlocks];
    float   val[kBlocks];
    int32_t bad[kBlocks];
};

// Scale logits by logit_scale, apply tanh softcap (if > 0), and write the local argmax + nonfinite flag into
// ONE packed device SingleTransferDecodeOut (no memset node, no atomics; one 12-byte D2H per rank).
void launch_scale_softcap_argmax(
    hipStream_t stream,
    float * logits,
    int32_t n_vocab,
    int32_t vocab_offset,
    float logit_scale,
    float softcap,
    ArgmaxScratch * scratch,
    rdna4::runtime::SingleTransferDecodeOut * out);

// Batched M-row variant of launch_scale_softcap_argmax (2 launches total for all M rows, bitwise identical).
// scratch must hold at least M ArgmaxScratch entries; logits is [M, n_vocab]; out is [M].
void launch_scale_softcap_argmax_rows(
    hipStream_t stream,
    float * logits,
    int32_t n_vocab,
    int32_t vocab_offset,
    float logit_scale,
    float softcap,
    ArgmaxScratch * scratch,
    rdna4::runtime::SingleTransferDecodeOut * out,
    int32_t M);

// Prefill multi-segment Q4_K x FP16 WMMA GEMM: Y_s[M, N_s] = X[M, K] * W_s^T for up to 4 segments in ONE
// launch (e.g. Q | K | V | attn-gate). Bitwise identical to separate g4::launch_gemm_wmma_f16x_fast calls.
struct Q4KGemmSeg {
    const void * W = nullptr;
    float * Y = nullptr;
    int32_t N = 0;
};
struct Q4KGemmSegs {
    static constexpr int32_t kMax = 4;
    const void * W[kMax];
    float * Y[kMax];
    int32_t N[kMax];
    int32_t tile_end[kMax];
    int32_t n_segs;
};
bool launch_gemm_wmma_q4k_f16x_multi(
    hipStream_t stream,
    const Q4KGemmSeg * segs,
    int32_t n_segs,
    const uint16_t * X_f16,
    int32_t M,
    int32_t K);

// Prefill fused FFN: H_f16[M, N] = FP16(SiLU(X * W_gate^T) * (X * W_up^T)) in ONE WMMA launch.
// Bitwise identical to 2x WMMA GEMM + launch_swiglu_f16, without the two FP32 [M, N] round-trips.
bool launch_gemm_wmma_q4k_gate_up_swiglu_f16(
    hipStream_t stream,
    const void * W_gate_q4k,
    const void * W_up_q4k,
    const uint16_t * X_f16,
    uint16_t * H_f16,
    int32_t M,
    int32_t N,
    int32_t K);

// ---- Prefill FP8 E4M3 WMMA GEMMs over Q4_K weights (2x the FP16 WMMA rate) ----
// Weights are dequantized per Q4_K superblock row and re-encoded as E4M3 with one scale per row and superblock (B256
// kernels) or per row and 64-K pair (B64), so the FP32 partial sums are rescaled once per 256 / 64 K. X tile rows start
// at the first row of X (callers pass X + first_tile * (K / B)). Returns false for unsupported shapes.
// MULTI: Y_s[M, N_s] = X[M, K] * W_s^T for up to 4 segments sharing X (Q | K | V | attn-gate, or one segment).
bool launch_gemm_fp8_q4k_multi(
    hipStream_t stream,
    const Q4KGemmSeg * segs,
    int32_t n_segs,
    const Fp8Tile256 * X,
    int32_t M,
    int32_t K);

// Fused FFN: H[M, N] = FP8 tiles of SiLU(X * W_gate^T) * (X * W_up^T) (N % 64 == 0), no FP32 [M, N] scratch.
bool launch_gemm_fp8_q4k_gate_up_swiglu(
    hipStream_t stream,
    const void * W_gate_q4k,
    const void * W_up_q4k,
    const Fp8Tile256 * X,
    Fp8Tile64 * H,
    int32_t M,
    int32_t N,
    int32_t K);

// Y[M, N] = X[M, K] * W^T over 64-blocked FP8 X (ffn_down).
bool launch_gemm_fp8_q4k_b64(
    hipStream_t stream,
    const void * W_q4k,
    const Fp8Tile64 * X,
    float * Y,
    int32_t M,
    int32_t N,
    int32_t K);

// ---- DFlash-2 drafter kernels (Muse-owned; the drafter's numerics are not parity-critical: only the target's
// verify decides the emitted tokens) ----

// dst[m * dst_stride + i] = src[m * src_stride + i] for m < M, i < n (taps: one layer's x rows into the concat buffer).
void launch_dfl_copy_rows(hipStream_t stream, const float * src, size_t src_stride, float * dst, size_t dst_stride,
                          int32_t M, int32_t n);

// Raw Q4_K row dequantization (no norm): rows [M][dim / 256] blocks -> out [M][dim].
void launch_dfl_dequant_q4k_rows(hipStream_t stream, const void * rows_q4k, float * out, int32_t M, int32_t dim);

// Row RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w (w may be null) -> out_f32 / out_q8 / out_f16 (each optional).
void launch_dfl_rms_norm(hipStream_t stream, const float * x, const float * w, float * out_f32, g4::block_q8_1 * out_q8,
                         uint16_t * out_f16, int32_t M, int32_t n, float eps);

// Q8_1 / FP16 copies of FP32 rows [M][K] (K % 32 == 0).
void launch_dfl_quant_q8_1(hipStream_t stream, const float * x, g4::block_q8_1 * out, int32_t M, int32_t K);
void launch_dfl_to_f16(hipStream_t stream, const float * x, uint16_t * out, int64_t n);

// Multi-row Q4_K x Q8_1 GEMV, M = 1..16 rows in one weight pass: Y[m][n] = sum_k W[n][k] X[m][k] (K % 256 == 0).
// Waves stream 1 / 2 / 4 output rows sharing each activation load (by N; MOFU_MUSE_DFLASH_GEMV_RPW forces it).
struct Q4KGemvSeg {
    const void * W = nullptr;
    float * Y = nullptr;
    int32_t N = 0;
};
bool launch_verify_gemv_q4k(hipStream_t stream, const void * W, const g4::block_q8_1 * X, float * Y, int32_t M, int32_t N, int32_t K);
bool launch_verify_gemv_q4k_multi(hipStream_t stream, const Q4KGemvSeg * segs, int32_t n_segs, const g4::block_q8_1 * X, int32_t M, int32_t K);
bool launch_dfl_gemv_q4k(hipStream_t stream, const void * W, const g4::block_q8_1 * X, float * Y, int32_t M, int32_t N, int32_t K);
bool launch_dfl_gemv_q4k_multi(hipStream_t stream, const Q4KGemvSeg * segs, int32_t n_segs, const g4::block_q8_1 * X, int32_t M, int32_t K);

// Multi-row BF16 GEMV, M = 1..16: Y[m][n] = sum_k bf16(W[n][k]) X[m][k] (FP32 activations, K % 256 == 0).
bool launch_dfl_gemv_bf16(hipStream_t stream, const uint16_t * W, const float * X, float * Y, int32_t M, int32_t N, int32_t K);

// Dynamic grouped 2-tap conv over the block rows (see dflash.hpp conv_ref), optional residual:
//   v = (resid ? resid[b][c] : 0) + sum_tap (base[side][tap][c] + dyn[b][side][tap][c / group]) x[b - tap][c]
// -> out_f32 (may alias resid) and/or out_q8.
void launch_dfl_conv(hipStream_t stream, const float * x, const float * dyn, int32_t dyn_stride, const float * base, int32_t side,
                     const float * resid, float * out_f32, g4::block_q8_1 * out_q8, int32_t rows, int32_t H, int32_t group);

// Per-head RMSNorm(w, eps) + NEOX RoPE at position pos0 + m of in [M][heads][128] -> out [M][heads][128] FP32.
// args_dev != nullptr (HIP-graph mode): pos0 = args_dev[0] (dfl::StepArgs::s on the device) instead of the immediate.
void launch_dfl_head_norm_rope(hipStream_t stream, const float * in, const float * w, float * out, int32_t M, int32_t heads,
                               int32_t pos0, float base, float eps, const int32_t * args_dev = nullptr);

// Context rows -> ring: K = rope(rmsnorm(k_in) * k_norm) at pos0 + m, V = v_in, both FP16 into head-major
// [heads][slots][128] slot (pos0 + m) % slots.
void launch_dfl_ctx_kv_ring(hipStream_t stream, const float * k_in, const float * v_in, const float * k_norm,
                            uint16_t * ring_k, uint16_t * ring_v, int32_t M, int32_t heads, int32_t slots, int32_t pos0,
                            float base, float eps);

// Non-causal block attention: queries q [B][n_q][128] (normed + roped) at positions s + b over the ring keys
// p in [max(lo, s + b - window + 1), hi) and all B block keys (kb / vb [B][n_kv][128] FP32); scale 1/sqrt(128).
// Output Q8_1 [B][n_q * 128 / 32] (the wo GEMV's input). args_dev != nullptr (HIP-graph mode): (s, lo, hi) =
// args_dev[0..2] (dfl::StepArgs on the device) instead of the immediates.
void launch_dfl_attention(hipStream_t stream, const float * q, const uint16_t * ring_k, const uint16_t * ring_v,
                          const float * kb, const float * vb, g4::block_q8_1 * out_q8, int32_t B, int32_t n_q, int32_t n_kv,
                          int32_t slots, int32_t window, int32_t s, int32_t lo, int32_t hi, const int32_t * args_dev = nullptr);

// Partial top-k: logits [rows][n] -> for each row kTopBlocks chunks x 16 (value desc, index asc) candidates with
// global ids (id_offset + index); id -1 (value -3e38) pads. Host merges (dflash.hpp topk_merge). Single pass
// per block (dflash.hpp topk_chunk_ref is the procedure's CPU model).
void launch_dfl_topk_partial(hipStream_t stream, const float * logits, int32_t rows, int32_t n, int32_t id_offset,
                             float * out_val, int32_t * out_id);

// TP2 head hand-off on the GPU: signal = one system-scope store flag = token after everything earlier on the stream;
// wait = one lane spinning on the mapped flag until it equals token (timeout_ticks > 0: gives up, err_dev = token).
void launch_dfl_signal(hipStream_t stream, int * flag_dev, int token);
void launch_dfl_wait(hipStream_t stream, const int * flag_dev, int token, int * err_dev, uint64_t timeout_ticks);

} // namespace mg
