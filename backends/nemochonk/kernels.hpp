#pragma once

#include "config.hpp"
#include "verify_policy.hpp"
#include "zero_prune.hpp"
#include "../muse_glimmer/kv_q8.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <functional>

namespace nc {

struct ExpertRoute { int slot, token; float weight; };
inline constexpr int kDecodeExpertRoutes = 10;
struct ExpertBucketTile { int32_t slot, offset, count, pad; };
struct DecodeStepArgs { int32_t pos, ready_base; };

void launch_unpack_mxfp4_split_plane(
    hipStream_t stream,
    const uint8_t * src_raw,
    uint8_t * dst_split,
    int32_t n_experts,
    size_t pair_bytes,
    size_t up_bytes,
    size_t n_blk);

void launch_mxfp4_bucket_local(
    hipStream_t stream,
    const uint8_t * base, size_t stride, size_t up_bytes,
    const ExpertBucketTile * tiles, int32_t n_tiles,
    const int32_t * tok_ids, const float * wts,
    const float * x, float * h, float * y_accum,
    int32_t latent, int32_t ff, float clamp, const ExpertSlotDesc* slots = nullptr);

void launch_mxfp4_bucket_peer(
    hipStream_t stream,
    const uint8_t * base, size_t stride, size_t up_bytes,
    const ExpertBucketTile * tiles, int32_t n_tiles,
    const int32_t * tok_ids, const float * wts,
    const float * x, float * h, float * partial,
    int32_t latent, int32_t ff, float clamp, const ExpertSlotDesc* slots = nullptr);

void launch_bucket16(
    hipStream_t stream,
    const uint8_t* base, size_t stride, size_t up_bytes,
    const ExpertBucketTile* tiles, int32_t n_tiles,
    const int32_t* tok_ids, const float* wts,
    const float* x, float* h, float* partial,
    int32_t latent, int32_t ff, float clamp, bool use_fp16 = false,
    const ExpertSlotDesc* slots = nullptr);

void launch_bucket_reduce(hipStream_t stream, const float* partial, const int32_t* offsets,
                          const int32_t* indices, float* sum, int M, int L,
                          int first = 0, int count = 0x7fffffff);

void launch_mxfp4_expert_batched(hipStream_t stream, const uint8_t* slot, size_t up_bytes,
                                 const ExpertRoute* routes, int count, const float* x,
                                 float* h, float* y, int latent, int ff, float clamp);
void launch_mxfp4_local_grouped(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                                const ExpertRoute* routes, int count, const float* x, float* h,
                                float* y_accum, int latent, int ff, float clamp, const ExpertSlotDesc* slots = nullptr);
void launch_mxfp4_peer_grouped(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                                const ExpertRoute* routes, int count, const float* x, float* h,
                                unsigned* counters, float* partial, int latent, int ff, float clamp,
                                const ExpertSlotDesc* slots = nullptr);
void launch_mxfp4_decode_grouped(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                                 const ExpertRoute* host_routes, int count, const float* x, float* h,
                                 float* partial, int latent, int ff, float clamp, const ExpertSlotDesc* slots = nullptr);
// GPU 0 experts of a verification: group g is one resident slot and the routes first .. first + count - 1 (one a token)
// that use it. Each slot's weights are read once for all its tokens; route j gets hidden h[j * ff] and partial
// partial[j * latent] = weight * down(up(x[token])), bit for bit what launch_mxfp4_decode_grouped gives that route alone.
struct VerifyExpertGroups {
    struct Group { int32_t slot, first, count; };
    struct Route { int32_t token; float weight; };
    Group groups[kVerifyRoutesMax];
    Route routes[kVerifyRoutesMax];
    int32_t n_groups = 0, n_routes = 0;
};
void launch_mxfp4_verify_grouped(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                                 const VerifyExpertGroups& groups, const VerifyExpertGroups* groups_dev,
                                 const float* x, float* h, float* partial,
                                 int latent, int ff, float clamp, const ExpertSlotDesc* slots = nullptr);
// Q8_32-parity variant used by multi-token prefill: x_q8 is [tokens, latent/32] nc::Q8Block32 (40 B each),
// h_q8 is scratch for [count, ff/32] Q8Block32, partial is [count, latent] (weighted, unreduced).
void launch_mxfp4_peer_grouped_q8(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                                  const ExpertRoute* routes, int count, const void* x_q8, void* h_q8,
                                  float* partial, int latent, int ff, float clamp, const ExpertSlotDesc* slots = nullptr);


// ---- BF16 / F32 Linear Projections (Decode GEMV + RDNA4 WMMA BF16 Prefill GEMM) ----
void launch_bf16_linear(
    hipStream_t stream,
    const uint16_t * W,   // BF16 [N, K] row-major
    const float * X,      // FP32 [M, K]
    float * Y,            // FP32 [M, N] (or accumulated if add_to_y)
    int32_t M, int32_t N, int32_t K,
    bool add_to_y = false);

// Fused multi-matrix BF16 GEMV for M=1 decode (up to 6 projections sharing one X vector -> 1 launch!)
enum class DenseKind : uint32_t { BF16, Q8, Blocks }; // Blocks: dense_blocks.hpp

struct alignas(16) DenseView {
    const void* data = nullptr;
    const void* scale = nullptr;
    int32_t N = 0, K = 0;
    DenseKind kind = DenseKind::BF16;
    uint32_t format = 0; // Of Blocks.
};

struct alignas(16) Proj {
    DenseView w;
    float* y;
    uint32_t end4, pad;
};

struct Multi {
    Proj p[6];
    int32_t count, K;
    uint32_t pad[2];
};
static_assert(sizeof(DenseView) == 32 && sizeof(Proj) == 48 && sizeof(Multi) == 304);

void launch_pack_dense(hipStream_t, const uint16_t* src, DenseView dst,
                       int first_row, int rows, uint32_t* error);
void launch_dense(hipStream_t, DenseView, const float*, float*, int M, bool add = false);
void launch_dense_multi(hipStream_t, Multi, const float*, int M);
void launch_dense_q8_up_act(hipStream_t, DenseView, const float*, float*, int M, float clamp);

struct Bf16ProjDesc {
    const uint16_t * W;
    float * Y;
    int32_t N;
};
void launch_bf16_linear_multi(
    hipStream_t stream,
    const Bf16ProjDesc * descs, int32_t n_descs,
    const float * X, int32_t K);

// Zero-stall mapped host flag signal (replaces WDDM-draining hipStreamSynchronize!)
void launch_signal_flag(hipStream_t stream, volatile int32_t * d_flag, int32_t seq);

void launch_f32_linear(
    hipStream_t stream,
    const float * W,      // F32 [N, K]
    const float * X,      // F32 [M, K]
    float * Y,            // F32 [M, N]
    int32_t M, int32_t N, int32_t K);

// ---- Hyper-Connections (3 streams: layout [M, 3, dim]) ----
void launch_hc_init_streams(
    hipStream_t stream,
    const float * embd,   // [M, dim]
    float * streams,      // [M, 3, dim]
    int32_t M, int32_t dim, DecodeStepArgs* step = nullptr, DecodeStepArgs args = {});

inline constexpr int kHcDim = 3072;
// streams[t, to, d] = sum_{from=0..2} mix[to*3 + from] * streams[t, from, d] + write[to] * update[t, d]. No update: nothing to do.
struct HcWrite { const float *mix = nullptr, *write = nullptr, *update = nullptr; };
// out = sum_{s=0..2} read[s] * streams[t, s, d], then RMSNorm * norm if there is one. No out: nothing to do.
// copy16: the same values once more as FP16 at copy16 + t * copy_stride (the DFlash-2 drafter's taps); null: no copy.
struct HcRead {
    const float *read = nullptr, *norm = nullptr;
    float* out = nullptr;
    uint16_t* copy16 = nullptr;
    size_t copy_stride = 0;
};
// The write, then the reads of its result.
void launch_hc_step(hipStream_t stream, float* streams, const HcWrite& write, const HcRead& first, const HcRead& second,
                    int32_t M, float rms_eps);

// ---- Elementwise / Norms / Activations ----
void launch_rmsnorm_f32(
    hipStream_t stream,
    const float * x, const float * w, float * out,
    int32_t M, int32_t dim, float eps);

void launch_layernorm_f32(
    hipStream_t stream,
    const float * x, const float * w, const float * b, float * out,
    int32_t M, int32_t dim, float eps);

void launch_relu_clamp_sqr_inplace(
    hipStream_t stream,
    float * x, int32_t count, float limit);

void launch_vec_add_f32(
    hipStream_t stream,
    const float * a, const float * b, float * out, int32_t count);

// Compute-queue zero fill (avoids WDDM SDMA engine switch of hipMemsetAsync on M=1 decode!)
void launch_zero_f32(hipStream_t stream, float * dst, int32_t count);

// Deterministic M=1 local expert reduction + RMSNorm:
// out[d] = RMSNorm(host_sum[d] + sum_{j=0}^{n_local-1} local_parts[j * dim + d], norm_w, eps)
void launch_reduce_local_rmsnorm_f32(
    hipStream_t stream,
    const float * host_sum,
    const float * local_parts,
    int32_t n_local,
    const float * norm_w,
    float * out,
    int32_t dim,
    float eps);

// Verification rows: local partial of route (token t, rank r) is index[t * k + r] (-1 = not on GPU 0).
struct VerifyLocalMap { int8_t index[kVerifyRoutesMax]; };
// out[t] = RMSNorm(host_sum[t] + the row's local partials in rank order), each row exactly as
// launch_reduce_local_rmsnorm_f32 computes a one-token decode. M <= kVerifyMax, M * k <= kVerifyRoutesMax.
void launch_reduce_local_rmsnorm_rows(
    hipStream_t stream, const float * host_sum, const float * local_parts, const VerifyLocalMap & map, int32_t M,
    int32_t k, const float * norm_w, float * out, int32_t dim, float eps);

// Interleaved output [M, 2*dim] for NextN embedding and hidden inputs.
void launch_rmsnorm_pair_f32(hipStream_t stream, const float * x, const float * w,
                             const float * x2, const float * w2, float * out, int32_t M, int32_t dim, float eps);

// ---- GDP / SSM Kernels (r=3 Householder, h=24, d=128, v=64, k=4) ----
// When snaps is supplied, slot t (snaps + t * snap_stride) receives the state after row t for t + 1 < M, so a
// verification that keeps t + 1 rows can restore it.
// Depthwise 4-tap conv1d + SiLU over concatenated Q(3072), K(9216), V(4608) -> mixed[M, 16896], updates conv_state[3, 16896]
void launch_ssm_conv1d_silu(
    hipStream_t stream,
    const float * q_in,       // [M, 3072]
    const float * k_in,       // [M, 9216]
    const float * v_in,       // [M, 4608]
    const float * conv_w,     // [16896, 4] (ggml {4, 16896})
    float * conv_state,       // [3, 16896] in/out
    float * q_out,            // [M, 24, 128] (L2 normalized)
    float * k_out,            // [M, 3, 24, 128] (L2 normalized)
    float * v_out,            // [M, 3, 24, 64]
    int32_t M, float * snaps = nullptr, size_t snap_stride = 0,
    bool normalize = false);  // normalize: fused L2 norm of q and k, the M = 1 order; needs M <= kVerifyMax

// Compute g = clamp(softplus(alpha + dt_b) * ssm_a, decay_min, 0) and beta = sigmoid(beta_raw)
void launch_gdp_alpha_beta(
    hipStream_t stream,
    const float * alpha_raw,  // [M, 24]
    const float * dt_bias,    // [24]
    const float * ssm_a,      // [24]
    float * g_out,            // [M, 24]
    const float * beta_raw,   // [M, 72]
    float * beta_out,         // [M, 72]
    int32_t M, float decay_min);

// 100% VGPR-resident rectangular GDP recurrence: state S[24, 64, 128] (2x smaller & faster than square 128x128!)
void launch_gdp_recurrence(
    hipStream_t stream,
    const float * q,          // [M, 24, 128]
    const float * k,          // [M, 3, 24, 128]
    const float * v,          // [M, 3, 24, 64]
    const float * g,          // [M, 24]
    const float * beta,       // [M, 3, 24]
    float * state,            // [24, 64, 128] in/out
    float * out,              // [M, 1536]
    int32_t M, float * snaps = nullptr, size_t snap_stride = 0);

void launch_gdp_recurrence_fused(
    hipStream_t stream, const float* q, const float* k, const float* v,
    const float* alpha_raw, const float* beta_raw, const float* dt_bias, const float* ssm_a,
    float decay_min, float* state, float* out, int32_t M, float* snaps, size_t snap_stride);

// out = rms_norm_per_head_64(gdp_out * silu(gate), rms_eps) * ssm_norm
void launch_gdp_gate_rmsnorm(
    hipStream_t stream,
    const float * gdp_out,    // [M, 1536]
    const float * gate,       // [M, 1536]
    const float * ssm_norm,   // [1536]
    float * out,              // [M, 1536]
    int32_t M, float rms_eps);

// ---- Sparse-Indexer NoPE MQA (16 Q heads, 1 KV head, D=256, indexer 4 heads D=128 top_k=2048) ----
// q8_cells: 0 = FP16 K/V caches; > 0 = Q8_0 caches (kv_q8.hpp) of that many token cells (the session context).
// The indexer K cache is always FP16, so the sparse top-K routing does not depend on the K/V format.
void launch_mqa_kv_store(
    hipStream_t stream,
    const float * k_in,       // [M, 256]
    const float * v_in,       // [M, 256]
    void * k_cache,           // [ctx, 256]
    void * v_cache,           // [ctx, 256]
    int32_t q8_cells,
    int32_t pos, int32_t M, const DecodeStepArgs* step = nullptr);

void launch_indexer_k_store_f16(
    hipStream_t stream,
    const float * ik_raw,     // [M, 128]
    const float * norm_w,     // [128]
    const float * norm_b,     // [128]
    uint16_t * idx_k_cache,   // [ctx, 128] FP16
    int32_t pos, int32_t M, float ln_eps, const DecodeStepArgs* step = nullptr);

// Compute sparse top-K indices [M, top_k] when pos + M > top_k.
// select_scratch (nc::topk::kScratchBytes, zero-filled once at allocation; see topk_select.hpp)
// enables the multi-workgroup selector for long rows (kv_len > 8192, or context > 8192 under a
// graph step). nullptr or MOFU_NEMO_TOPK_MULTI=0 keeps the single-workgroup radix selector.
// Both selectors return the identical ascending index set.
void launch_indexer_topk(
    hipStream_t stream,
    const float * iq,         // [M, 4, 128]
    const float * iw,         // [M, 4] (pre-scaled or scaled inside by 1/sqrt(512))
    const uint16_t * idx_k,   // [ctx, 128] FP16
    int32_t * out_indices,    // [M, top_k]
    float * score_scratch,    // [M, max_kv]
    int32_t pos, int32_t M, int32_t top_k,
    const DecodeStepArgs* step = nullptr, int32_t context = 0,
    void * select_scratch = nullptr,
    const std::function<void()> & scored = {}); // called between the score and the selection launches

// NoPE MQA attention (D=256, 16 Q heads, 1 KV head, scale=1/16). If sparse_idx != nullptr, attends only to top_k keys.
// Optional partial_scratch ([kMqaMaxSplits * max(M,4) * 16 * 258] floats) enables Split-K FlashDecoding for M <= 4.
// step or per_row (M <= kVerifyMax, needs partial_scratch): each row takes the path a one-row decode at its
// position takes (dense below top_k, its own split count), so the rows match sequential decodes bit for bit.
void launch_mqa_attn_d256(
    hipStream_t stream,
    const float * q,          // [M, 16, 256]
    const void * k_cache,     // [ctx, 256]
    const void * v_cache,     // [ctx, 256]
    int32_t q8_cells,         // as in launch_mqa_kv_store
    const int32_t * sparse_idx, // nullptr or [M, top_k]
    float * out,              // [M, 16, 256]
    int32_t pos, int32_t M, int32_t top_k,
    float * partial_scratch = nullptr, const DecodeStepArgs* step = nullptr, bool per_row = false);

// ---- MoE Router (512 experts, sigmoid, +bias, top-10, norm + scale 3.16) ----
void launch_moe_router_top10(
    hipStream_t stream,
    const float * logits,     // [M, 512]
    const float * exp_bias,   // [512]
    int32_t * out_ids,        // [M, 10]
    float * out_weights,      // [M, 10]
    int32_t M, float weight_scale, bool bias_on_logits);

// For steps of one or two tokens: router logits and latent input in one launch, then routes, weights and latent input to mapped
// host memory with a flag behind them.
// done: optional zeroed device counter; with it, M >= 2 tokens publish from M blocks (see k_route_and_publish).
struct RouteToHost { int32_t* ids; float *weights, *latent; volatile int32_t* flag; unsigned* done = nullptr; };
void launch_router_latent(hipStream_t stream, const float* router, DenseView down, const float* x, float* logits, float* latent, int32_t M);
void launch_route_and_publish(hipStream_t stream, const float* logits, const float* bias, const float* latent, const RouteToHost& to,
                              int32_t M, int32_t L, float weight_scale, bool bias_on_logits, int32_t seq, const DecodeStepArgs* step);

// ---- Hot VRAM MXFP4 Expert Kernels (GPU 0 & GPU 1 peer) ----
void launch_mxfp4_expert_up_act(
    hipStream_t stream,
    const block_mxfp4 * w_up, // [4096, 768/32]
    const float * x,          // [768]
    float * h_out,            // [4096] (after relu_clamp_sqr)
    int32_t latent_dim, int32_t ff_dim, float relu_clamp);

void launch_mxfp4_expert_down_accum(
    hipStream_t stream,
    const block_mxfp4 * w_down, // [768, 4096/32]
    const float * h,            // [4096]
    float * y_accum,            // [768] (accumulates y += weight * W_down @ h)
    int32_t latent_dim, int32_t ff_dim, float weight);

// Persistent GPU1 M=1/M=2 decode doorbell block (coherent mapped host memory).
// Eliminates per-layer WDDM submit latency (708 us -> ~30-50 us RTT!).
struct alignas(64) PeerDoorbell {
    static constexpr int max_tokens = 2;
    static constexpr int max_routes = 20;

    int32_t cmd_seq;          // host release-stores >0 for work, -1 for clean exit
    int32_t n_routes;         // 1..20 GPU1 routes for this layer
    int32_t done_seq;         // GPU1 release-stores cmd_seq on completion, -1 on exit
    int32_t timed_out;        // GPU1 sets 1 on wall_clock64() safety timeout
    ExpertRoute routes[max_routes];   // [n_routes] slot, token, weight
    alignas(16) float x_in[max_tokens][768];
    alignas(16) float y_out[max_tokens][768];
};

// Launch persistent MXFP4 expert worker on the secondary GPU.
void launch_peer_persistent_mxfp4(
    hipStream_t stream,
    const uint8_t * base,
    size_t pair_bytes,
    size_t up_bytes,
    PeerDoorbell * d_db,
    float * h_scratch,        // [20, ff_dim] in GPU1 VRAM
    float * d_x_cache,        // [M, latent_dim] in GPU1 VRAM (input cache + output staging)
    ExpertRoute * d_r_cache,  // [20] in GPU1 VRAM (Block-0 PCIe leader cache)
    uint32_t * d_bar,         // [4] device barrier/broadcast counters (zeroed before launch)
    int32_t M, int32_t latent_dim,
    int32_t ff_dim,
    float relu_clamp,
    int32_t n_blocks,
    uint64_t timeout_ticks, const ExpertSlotDesc* slots = nullptr);

// ---- Greedy Argmax & Nonfinite Check ----
inline constexpr int32_t kArgmaxScratchPerRow = 129;
void launch_argmax_f32(
    hipStream_t stream,
    const float * logits, int32_t n_vocab,
    int32_t * out_id, float * out_val, int32_t * out_nonfinite, int32_t rows = 1);

} // namespace nc
