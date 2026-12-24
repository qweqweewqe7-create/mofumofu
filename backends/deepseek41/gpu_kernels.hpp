#pragma once

#include "gguf.hpp"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace dsv41 {

// Token-dependent inputs shared by the kernels in a captured pre-router graph.
struct alignas(64) DecodeState {
    int32_t pos;
    int32_t win_slot;
    int32_t win_start;
    int32_t n_win;
    int32_t n_sel;
    uint32_t pending_y2;
    uint32_t seq;
    const float* y2;
};
static_assert(sizeof(DecodeState) == 64 && alignof(DecodeState) == 64);
static_assert(offsetof(DecodeState, y2) == 32);

// dst[i] = src[i] for n floats (n % 4 == 0, 16-byte aligned) with a kernel instead of a DMA copy;
// either side may be mapped host memory. Used where a small copy must not queue behind DMA uploads.
void gpu_copy_f32(float* dst, const float* src, int n, hipStream_t stream);
void gpu_copy_f32_signal(float* dst, const float* src, int n, uint32_t* flag, uint32_t value,
                         hipStream_t stream, const DecodeState* state = nullptr);

// DSV41_WIN_STAGE_PROF=3 diagnostic probes (1 block, 1 thread). dst_ts / flag may be device pointers of
// coherent mapped host memory. gpu_win_probe_ts writes wall_clock64() to *dst_ts; gpu_win_probe_signal
// optionally writes wall_clock64() to *dst_ts (if non-null), then system-scope release-stores seq to *flag.
void gpu_win_probe_ts(uint64_t* dst_ts, hipStream_t stream);
void gpu_win_probe_signal(uint32_t* flag, uint32_t seq, uint64_t* dst_ts, hipStream_t stream);

// DSV41_WIN_PRIMARY_CHAIN / DSV41_WIN_OUTPUT_CHAIN gate (1 block, 1 wave; thread 0 polls): holds `stream` until
// the system-scope acquire load of *flag reaches `expected` (wrap-safe, flag - expected >= 0). After
// timeout_ticks of wall_clock64() it stores 1 to *timed_out_flag (system scope) and returns, so the stream never
// hangs. flag / timed_out_flag are device pointers of coherent mapped host memory.
void gpu_win_wait_host_u32(const uint32_t* flag, uint32_t expected, uint64_t timeout_ticks,
                           uint32_t* timed_out_flag, hipStream_t stream);

// dst[i] = ((src[i] + src[len + i]) + ...) over n rows of length len, in row order (the same result
// as accumulating the rows one after another). dst may be mapped host memory.
void gpu_sum_rows_f32(float* dst, const float* src, int n, int len, hipStream_t stream);

// Quantized / Dense GEMV: y[rows] = scale * (W[rows, cols] * x[cols]) (+ y if accumulate)
// Supported types: F32, BF16, Q8_0 (planar [qs|d]), Q6_K (planar [ql|qh|scales|d]), Q5_K.
void gpu_gemv(GgmlType type, const void* W, const float* x, float* y,
              int rows, int cols, float scale, bool accumulate, hipStream_t stream);

// Single-token projection. Uses shape-tuned FP32 reductions for Q6_K and Q5_K.
// Pass gfx1201 for the wider Q6_K launch schedule.
void gpu_decode_gemv(GgmlType type, const void* W, const float* x, float* y,
                     int rows, int cols, float scale, bool accumulate, bool gfx1201, hipStream_t stream);

// Windows DSV41_WIN_OUT_Q6 (decode output head only): Q6_K y = W x (scale 1, no accumulate) with a fixed
// schedule. variant 1 = k_gemv_q6_k_planar<2> (gpu_gemv's), 2 = k_gemv_q6_k_wpr8<2,2>, 3 = k_gemv_q6_k_wpr8<4,1>.
// Returns false (nothing launched) for other variants or, for 2 / 3, cols % 256 or a non-float4-aligned x.
// The caller checks that W is Q6_K.
bool gpu_gemv_q6_k_variant(int variant, const void* W, const float* x, float* y, int rows, int cols,
                           hipStream_t stream);

// Two GEMVs sharing x in one launch, then (last block) normalization epilogues:
//   ya = RMSNorm(Wa x) * wa_norm (in place);  yb = Wb x;  yb_out = MXFP8(RoPE_fwd(pos)(RMSNorm(yb) * wb_norm)).
// Same results as gpu_gemv x2 + gpu_rmsnorm x2 + gpu_rope_and_quant(quant 1).
// counter: device uint zeroed once (self-resetting). Returns false (nothing launched) if unsupported
// (Q8_0, or Q6_K with rows < 2048).
// With state, yb_out points to the ring base and the kernel selects the current slot.
bool gpu_gemv_dual_norm(GgmlType type_a, const void* Wa, int rows_a, float* ya, const float* wa_norm,
                        GgmlType type_b, const void* Wb, int rows_b, float* yb, const float* wb_norm,
                        float* yb_out, const float* freqs, int rope_dim, int pos,
                        const float* x, int cols, float eps, unsigned int* counter, hipStream_t stream,
                        bool fast_decode = false, const DecodeState* state = nullptr);

// Grouped wo_a GEMV: 8 groups, each group g multiplies W_g[o_lora, group_in] by x[g*group_in ..].
void gpu_gemv_grouped(GgmlType type, const void* W, const float* x, float* y,
                      int o_groups, int o_lora, int group_in, hipStream_t stream);

// The decode variant also tunes the grouped Q6_K output projection.
void gpu_decode_gemv_grouped(GgmlType type, const void* W, const float* x, float* y,
                             int groups, int group_rows, int cols, bool gfx1201, hipStream_t stream);

// mHC mix-split: computes pre[4], post[4], comb[16] (row-major [src_j][dst_k]) with Sinkhorn-Knopp.
// scratch_32 must be a device buffer of at least 32 floats.
void gpu_hc_mix_split(const float* h, const float* fn, const float* scale, const float* base,
                      float* scratch_32, float* out_pre, float* out_post, float* out_comb,
                      int hc_mult, int hidden, int sinkhorn_iters, float rms_eps, float hc_eps,
                      hipStream_t stream);

// Combines 4-stream h with pre[4] and applies RMSNorm with weight norm_w -> out_x[hidden].
void gpu_hc_pre_rmsnorm(const float* h, const float* pre, const float* norm_w, float* out_x,
                        int hc_mult, int hidden, float rms_eps, hipStream_t stream);

// Updates 4-stream h_out[k, e] = post[k]*y[e] + sum_j comb[j, k]*h_in[j, e] (h_out may alias h_in).
void gpu_hc_post_update(const float* h_in, const float* y, const float* post, const float* comb,
                        float* h_out, int hc_mult, int hidden, hipStream_t stream);

// Fused mHC step in one launch (requires gpu_hc_fused_supported(hc_mult, hidden)):
//   h = (y != nullptr) ? post_in[k] * (y + y2) + sum_j comb_in[j, k] * h_in[j]  (also written to h_out)
//                      : h_in                                                   (h_out unused)
//   mix-split of h (fn, scale, base) -> out_pre[4], out_post[4], out_comb[16] (Sinkhorn), and
//   out_x = RMSNorm(sum_k x_pre[k] * h[k]) * norm_w.
// y2 may be nullptr. post_in/comb_in may alias out_post/out_comb, and h_out may alias h_in.
// scratch: gpu_hc_fused_scratch_bytes(hidden) bytes, zero-filled once before first use (self-resetting).
bool gpu_hc_fused_supported(int hc_mult, int hidden);
size_t gpu_hc_fused_scratch_bytes(int hidden);
void gpu_hc_fused(const float* h_in, const float* y, const float* y2, const float* post_in,
                  const float* comb_in, float* h_out,
                  const float* fn, const float* scale, const float* base,
                  float* out_pre, float* out_post, float* out_comb,
                  const float* x_pre, const float* norm_w, float* out_x,
                  void* scratch, int hidden, int sinkhorn_iters, float rms_eps, float hc_eps,
                  hipStream_t stream, const DecodeState* state = nullptr);

// Row-batched gpu_hc_fused (one launch, blockIdx.y = row, same arithmetic per row). Per-row strides in
// floats: h (h_in / h_out), y (y / y2), pc (post / pre arrays), comb, x (out_x), scratch (partials).
// rows_per_block 2 or 4: the partials pass handles that many rows per block, loading each thread's fn
// slice once (bit-identical); anything else keeps one row per block.
struct HcFusedRows {
    size_t h = 0, y = 0, pc = 0, comb = 0, x = 0, scratch = 0;
};
void gpu_hc_fused_rows(int n, const HcFusedRows& rows, const float* h_in, const float* y, const float* y2,
                       const float* post_in, const float* comb_in, float* h_out,
                       const float* fn, const float* scale, const float* base,
                       float* out_pre, float* out_post, float* out_comb,
                       const float* x_pre, const float* norm_w, float* out_x,
                       void* scratch, int hidden, int sinkhorn_iters, float rms_eps, float hc_eps,
                       hipStream_t stream, int rows_per_block = 1);
// Row-batched gpu_hc_post_update (h rows hc_mult * hidden, post rows hc_mult, comb rows hc_mult^2).
void gpu_hc_post_update_rows(int n, const float* h_in, const float* y, const float* post, const float* comb,
                             float* h_out, int hc_mult, int hidden, size_t y_stride, hipStream_t stream);

// Standard RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i].
void gpu_rmsnorm(const float* x, const float* w, float* out, int dim, float eps, hipStream_t stream);
void gpu_rmsnorm_rows(int n, const float* x, size_t x_stride, const float* w, float* out, size_t out_stride,
                      int dim, float eps, hipStream_t stream);

// Interleaved RoPE on last `rope_dim` dims of `n_vecs` vectors of length `dim`,
// followed by optional micro-scale rounding: quant_mode = 0(none), 1(MXFP8), 2(NVFP4), 3(MXFP4).
void gpu_rope_and_quant(float* x, const float* freqs, int n_vecs, int dim, int rope_dim,
                        int pos, bool inverse, int quant_mode, hipStream_t stream);
// n_vecs vectors per row: row i (at x + i * row_stride) uses position pos + i * pos_step.
void gpu_rope_and_quant_rows(int n, float* x, size_t row_stride, const float* freqs, int dim, int rope_dim,
                             int pos, int pos_step, bool inverse, int quant_mode, hipStream_t stream,
                             int n_vecs = 1);

// n rows: row i of src (src + i * src_stride floats, position pos + i * pos_step) gets the forward RoPE and
// quant_mode 2 (NVFP4 compressed KV) or 3 (MXFP4 Indexer key) rounding of gpu_rope_and_quant and is stored as a
// packed 4-bit row at dst + i * dst_stride bytes (ckv_row_bytes / ik_row_bytes, model_config.hpp). src is unchanged.
void gpu_rope_quant_pack_rows(int n, const float* src, size_t src_stride, uint8_t* dst, size_t dst_stride,
                              const float* freqs, int dim, int rope_dim, int pos, int pos_step, int quant_mode,
                              hipStream_t stream);

// Compressor 2-slot elementwise softmax pool + RMSNorm (for ratio == 2 layers).
void gpu_compressor_pool_norm(const float* ck0, const float* ck1, const float* cg0, const float* cg1,
                              const float* norm_w, float* out_latent, int dim, float eps,
                              hipStream_t stream);
// Row-batched ratio-2 pool + RMSNorm, one launch for `groups` groups (bit-identical to the per-group loop):
// group g pools chunk-relative rows (t - 1, t) of key / gate (row stride dh), t = (first_group + g + 1) * 2 - 1
// - chunk_base, with prev_key / prev_gate as the even row when t == 0, into latent row g.
void gpu_compressor_pool_norm_rows(const float* key, const float* gate, const float* prev_key,
                                   const float* prev_gate, const float* norm, float* latent, int groups,
                                   int first_group, int chunk_base, int dh, float eps, hipStream_t stream);

// Engram per-stream RMSNorm dot + signed-sqrt sigmoid gate + residual add to h[hc_mult, hidden].
void gpu_engram_gate_add(float* h, const float* kv, const float* gate_w,
                         int hc_mult, int hidden, float rms_eps, hipStream_t stream);
// Row-batched: h rows hc_mult * hidden, kv rows (hc_mult + 1) * hidden.
void gpu_engram_gate_add_rows(int n, float* h, const float* kv, const float* gate_w,
                              int hc_mult, int hidden, float rms_eps, hipStream_t stream);

// Candidate blocks of Indexer rows: row r's list is blocks + r * stride, k_blk ascending block ids including the
// latest block (gpu_indexer_topk_rows with group = block_size). Rows with at most k_blk blocks ignore it. Other rows
// hold only the keys of their blocks, in list order (= ascending position). blocks == nullptr: every key.
struct IndexerCandidates {
    const int32_t* blocks = nullptr;
    size_t stride = 0;
    int k_blk = 0;
    int block_size = 1;
};

// Lightning Indexer scoring: score = sum_{h=0..n_heads-1} ReLU(<iq[h], ik[key]>) * iw[h] on packed MXFP4 keys.
// Row r (position pos0 + r) scores the n_r = (pos0 + r + 1) / ratio visible keys, or its candidates, into
// scores[r * score_stride + i]; positions (optional, same layout) receives the key positions. With `wmma` (head_dim
// 128, 16 or 32 heads) the q . k sums use RDNA4 WMMA (exact products, different FP32 summation order).
void gpu_indexer_score_rows(const float* iq, size_t iq_stride, const float* iw, size_t iw_stride,
                            const uint8_t* ik_cache, int rows, int pos0, int ratio, int n_heads, int head_dim,
                            const IndexerCandidates& cand, float* scores, size_t score_stride, int32_t* positions,
                            bool wmma, hipStream_t stream);
// Exact top-k of each scored row: n_r <= topk -> iota(n_r); otherwise the topk positions ordered by
// (score desc, position asc), matching the host selection. Rows with n_r <= topk do not read scores.
// With group > 1 a row holds n_r = ceil(((pos0 + r + 1) / ratio) / group) entries (block scores)
// and the selected blocks are written in ascending order. With `cand` the rows are candidate scores
// (gpu_indexer_score_rows) and out receives key positions. Returns false (nothing launched) when topk > 2048.
bool gpu_indexer_topk_rows(const float* scores, size_t score_stride, int rows, int pos0, int ratio, int topk,
                           int32_t* out, size_t out_stride, hipStream_t stream, int group = 1,
                           const IndexerCandidates& cand = {});
// Candidate blocks (host selection in compress_and_select, on the GPU): per row the max score of each block of
// bsz keys, the latest block pinned to +inf. Select the blocks with gpu_indexer_topk_rows(group = bsz).
void gpu_indexer_block_max_rows(const float* scores, size_t score_stride, int rows, int pos0, int ratio, int bsz,
                                float* out, size_t out_stride, hipStream_t stream);
// Fill identity indices [0, n) when n_comp <= topk.
void gpu_fill_iota(int32_t* out, int n, hipStream_t stream);

// Sparse + Window + Sink Attention (single-query decode, 64 heads, K = V, head_dim = 512).
// Window rows: win_ring[(win_start + i) % win_cap] for i = 0..n_win-1.
// Compressed rows: packed NVFP4 row topk_idx[j] of ckv_cache for j = 0..n_sel-1.
void gpu_sparse_window_attn(const float* q, const float* win_ring, int win_start, int n_win, int win_cap,
                            const uint8_t* ckv_cache, const int32_t* topk_idx, int n_sel,
                            const float* attn_sink, float* out_o,
                            int n_heads, int head_dim, hipStream_t stream);

// Same attention with the surrounding RoPE steps fused in (one launch for head_dim 512 / rope_dim 64):
//   forward RoPE(pos) of q's last rope_dim dims, attention, then inverse RoPE(pos) + MXFP8 rounding
//   of out_o. Equivalent to gpu_rope_and_quant(q, fwd, quant 0) -> gpu_sparse_window_attn ->
//   gpu_rope_and_quant(out_o, inverse, quant 1). q may be modified (unfused fallback only).
void gpu_sparse_window_attn_rope(float* q, const float* win_ring, int win_start, int n_win, int win_cap,
                                 const uint8_t* ckv_cache, const int32_t* topk_idx, int n_sel,
                                 const float* attn_sink, float* out_o, int n_heads, int head_dim,
                                 const float* freqs, int rope_dim, int pos,
                                 hipStream_t stream, const DecodeState* state = nullptr);

// MoE Router: sqrt(softplus(logits)), flat top-k by (s + bias), normalized * routed_scale.
void gpu_moe_router(const float* logits, const float* bias, int n_experts, int topk,
                    float routed_scale, int32_t* out_idx, float* out_w, hipStream_t stream);

// Router GEMV (logits = W x) + gpu_moe_router in one launch (same results). counter: device uint zeroed
// once. Returns false (nothing launched) if unsupported (F32 weights, n_experts <= 512 only).
bool gpu_gemv_router(GgmlType type, const void* W, const float* x, float* logits, int n_experts, int cols,
                     const float* bias, int topk, float routed_scale, int32_t* out_idx, float* out_w,
                     unsigned int* counter, hipStream_t stream, bool fast_decode = false);

// Fused gate/up GEMV + clamped SwiGLU. The Q5_K reduction order matches gpu_decode_gemv.
// Returns false (nothing launched) if unsupported (Q8_0, or Q5_K with 16-byte aligned x).
bool gpu_gemv_swiglu(GgmlType type, const void* W_gate, const void* W_up, const float* x, float* out,
                     int rows, int cols, float limit, hipStream_t stream, bool fast_decode = false);

// Clamped SwiGLU: out[i] = silu(min(g[i], limit)) * clamp(u[i], -limit, limit).
void gpu_clamped_swiglu(const float* g, const float* u, float* out, int n, float limit,
                        hipStream_t stream);

// Elementwise add: dst[i] += src[i].
void gpu_vec_add(float* dst, const float* src, int n, hipStream_t stream);

// Windows DSV41_WIN_PF_LANE_Y_BF16 (prefill lane output): dst[i] = BF16 bits of src[i], round to nearest even (NaN
// stays NaN), for n values. dst must not overlap src. 16-byte aligned src / 8-byte aligned dst take the vector path.
void gpu_pack_f32_to_bf16(const float* src, uint16_t* dst, size_t n, hipStream_t stream);

// Token-major GEMM. Grouped projections use group_rows > 0 and scale == 1.
void gpu_gemv_tokens(GgmlType type, const void* W, const float* x, float* y, int n, int rows, int cols,
                      int x_stride, int y_stride, int group_rows, float scale, hipStream_t stream);
void gpu_logits_argmax(const float* rows, int n, int cols, int32_t* out, hipStream_t stream);
void gpu_batch_window_copy(float* ring, float* undo, int layers, int capacity, int width, int base,
                           int count, int first, bool restore, hipStream_t stream);

void gpu_batch_embed(const float* x, float* h, float* pre, int n, int hidden, int hc,
                     int stride, hipStream_t stream);
void gpu_gather_expert_inputs(const float* x, float* gathered, int n, int width, int stride,
                               const int32_t* indices, hipStream_t stream);
void gpu_reduce_experts(float* y, const float* rows, const int32_t* ranks, const float* weights,
                         int n, int k, int width, bool add_shared, hipStream_t stream);

// Panels of compressed rows staged in LDS, with the same FP32 dot products as GEMV.
void gpu_prefill_project(GgmlType type, const void* weights, const float* x, float* y,
                         int tokens, int rows, int cols, int x_stride, int y_stride,
                         int group_rows, hipStream_t stream, float scale = 1.0f);
// RDNA4 WMMA projection (Q8_0 / Q6_K / Q5_K) for large prefill chunks: activations are split into
// `terms` BF16 parts (2 keeps ~16 significand bits) and accumulated in FP32. Not bitwise equal to
// gpu_prefill_project. Returns false (nothing launched) if the type or shape is unsupported.
bool gpu_wmma_supported(GgmlType type, int rows, int cols, int group_rows);
bool gpu_prefill_project_wmma(GgmlType type, const void* weights, const float* x, float* y,
                              int tokens, int rows, int cols, int x_stride, int y_stride,
                              int group_rows, int terms, hipStream_t stream, float scale = 1.0f,
                              bool single_term_wo_b = false);
// F32 router logits[t * rows + r] = sum_c weights[r * cols + c] * x[t * x_stride + c] for large prefill.
// mode 1: RDNA4 WMMA with x and W split on the fly into BF16 hi/lo, 3 products (xh*wh + xh*wl + xl*wh);
// mode 2: same with the 4th product xl*wl; mode 3: FP32 FMA tiled over 8 tokens x 32 rows with the
// float4 K order and warp reduction of gpu_prefill_project's F32 path. Returns false (nothing launched)
// for mode 0, rows % 32, cols % 32, x_stride % 4, or modes 1/2 on a non-gfx12 device.
bool gpu_prefill_router_wmma(const float* weights, const float* x, float* logits, int tokens, int rows, int cols,
                             int x_stride, int mode, hipStream_t stream);
// BF16 weights x F32 activations on RDNA4 WMMA: x split into BF16 hi/lo (2 products), FP32 accumulation.
// Returns false (nothing launched) for rows % 16, cols % 32, x_stride % 4 or a non-gfx12 device.
bool gpu_prefill_bf16_wmma(const uint16_t* weights, const float* x, float* y, int tokens, int rows, int cols,
                           int x_stride, int y_stride, hipStream_t stream);
void gpu_prefill_router(const float* logits, float* x, const float* bias, int tokens,
                        int experts, int active, int stride, int hidden, float scale, hipStream_t stream);
void gpu_prefill_window(const float* old_ring, const float* staged, float* dst,
                        int width, int window, int base, int count, bool commit, hipStream_t stream);
// wmma: RDNA4 WMMA kernel (BF16 hi/lo q and probabilities, FP32 accumulation; not bitwise equal).
void gpu_prefill_attention(float* q, const float* window, const uint8_t* ckv, const int32_t* topk,
                           const float* sinks, float* out, int tokens, int base, int prefix, int win,
                           int heads, int dim, int topk_stride, const int* selected, const int* host_selected,
                           const float* freqs, int rope_dim, bool fuse, bool wmma, hipStream_t stream);
// DSV41_WIN_PF_ATTN_KV16: BF16 (round-to-nearest-even) rows [row0, row0 + rows) of the gpu_prefill_window view
// (commit = false): row r < prefix is ring slot (base - prefix + r) % window, else staged row r - prefix.
// width % 4 == 0.
void gpu_prefill_window_bf16(const float* old_ring, const float* staged, uint16_t* dst, int width, int window,
                             int base, int prefix, int row0, int rows, hipStream_t stream);
// BF16 values of packed compressed-KV rows [row0, row0 + rows) into dst rows of the same index (dim % 16 == 0).
void gpu_ckv_unpack_bf16(const uint8_t* ckv, uint16_t* dst, int dim, int row0, int rows, hipStream_t stream);
// True when gpu_prefill_attention would run the RDNA4 WMMA kernel (wmma, dim 512, rope 64, heads % 16 == 0,
// no DSV41_ATTN_REF).
bool gpu_prefill_attention_kv16_supported(int heads, int dim, int rope_dim, bool wmma);
// The WMMA kernel of gpu_prefill_attention with BF16-staged window rows (and, with ckv16, BF16 compressed KV
// rows; else packed ckv). Bitwise equal to gpu_prefill_attention(wmma = true) on the same FP32 rows. Returns
// false (nothing launched) when gpu_prefill_attention_kv16_supported() is false.
bool gpu_prefill_attention_kv16(const float* q, const uint16_t* window16, const void* ckv, bool ckv16,
                                const int32_t* topk, const float* sinks, float* out, int tokens, int base,
                                int prefix, int win, int heads, int dim, int topk_stride, const int* selected,
                                const float* freqs, int rope_dim, hipStream_t stream);

} // namespace dsv41
