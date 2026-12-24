#pragma once
// Gemma 4 26B A4B MoE kernels (RDNA4 wave32). Dense attention / norm / Q4_0 GEMV kernels come from
// backends/gemma4 (g4::launch_*); this file adds the router, expert and combine stages.
#include "../gemma4/kernels_fast.hpp"
#include "config.hpp"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace g4moe::gpu {
using g4::block_q8_1;

struct Q4Projection {
    const void* weights;
    float* output;
    int rows;
};

// One Q4_0 GEMV grid for Q, K and optional V. Every weight block feeds all M rows.
void launch_qkv(hipStream_t s, Q4Projection q, Q4Projection k, Q4Projection v, const block_q8_1* x, int M, int E);

// Per token: x1 = x + rms(proj) * post_attn;  n = rms(x1);
//   q8f = Q8_1(n * ffn_norm), q8p = Q8_1(n * pre_ffw_norm_2), rin = n * router_scale (scale already / sqrt(E)),
//   pre2 (optional) = n * pre_ffw_norm_2 in FP32 for CPU experts. x is updated in place (x <- x1).
void launch_moe_prep(hipStream_t s, float* x, const float* proj, const float* post_attn, const float* ffn_norm,
                     const float* pre2_w, const float* router_scale, block_q8_1* q8f, block_q8_1* q8p, float* rin,
                     float* pre2, int M, int E, float eps);

// Router logits = rin . Wr^T (F32, [n_expert, E]) followed by softmax / top-k / renormalisation:
// ids[m][k] = expert, wts[m][k] = p_k / sum(p_top) * down_scale[e]. M <= 4 runs one fused launch (the last block
// finishing the GEMV does the top-k, using `counter` which it resets); larger M uses a tiled GEMV + top-k pass.
void launch_router_topk(hipStream_t s, const float* rin, const float* Wr, const float* down_scale, float* logits,
                        int* ids, float* wts, unsigned* counter, const int* table, DecodeGroups* groups,
                        int M, int E, int n_expert, int top_k);

// slot_blocks: Q4_0 blocks between consecutive slots. Densely packed slots use the size of one expert's projection,
// interleaved records (elastic KV arena) the size of the whole expert.
// Decode experts (M <= 4). gate_up: [slots][2*EF rows][E/32] Q4_0; table[e] = slot or -1 (CPU expert, skipped).
// act[m][k] = Q8_1(gelu(gate) * up) over EF; out[m][n] = sum_k wts[m][k] * Wd_e[n] . act[m][k].
void launch_expert_gate_up(hipStream_t s, const void* gate_up, const int* table, const int* ids,
                           const block_q8_1* x_q8, block_q8_1* act, int M, int E, int EF, int top_k,
                           std::size_t slot_blocks);
void launch_expert_down_sum(hipStream_t s, const void* down, const int* table, const int* ids, const float* wts,
                            const block_q8_1* act, float* out, int M, int E, int EF, int top_k,
                            std::size_t slot_blocks);
// M = 2..4. Resident groups share gate/up and down weights while keeping the original route ranks for accumulation.
void launch_grouped_experts(hipStream_t s, const void* gate_up, const void* down, const int* table, const int* ids,
                            const float* wts, const DecodeGroups* groups, const block_q8_1* x_q8, block_q8_1* act,
                            float* out, int M, int E, std::size_t gate_up_slot_blocks, std::size_t down_slot_blocks);

// Prefill experts (any M). route builds, per resident expert, the ordered list of (token, k) slots and 64-row
// tiles: perm[], tiles[i] = {expert, first row in perm, rows}, n_tiles[0] = tile count.
void launch_route_build(hipStream_t s, const int* ids, const int* table, int M, int n_expert, int top_k,
                        int* perm, int* tiles, int* n_tiles, int max_tiles);
// Grouped Q4_0 x Q8_1 WMMA GEMM over tiles: Y[slot][n] = row_scale[slot] * (W_e[n] . X[slot / x_div]).
void launch_moe_gemm(hipStream_t s, const void* W, const int* table, const int* tiles, const int* n_tiles,
                     int max_tiles, const int* perm, const block_q8_1* X, int x_div, float* Y,
                     const float* row_scale, int N, int K, std::size_t slot_blocks);
// act[slot] = Q8_1(gelu(H[slot][0:EF]) * H[slot][EF:2EF]) for resident slots.
void launch_moe_geglu(hipStream_t s, const float* H, const int* ids, const int* table, block_q8_1* act,
                      int slots, int EF);

// Per token: mlp_n = rms(mlp) * post1; moe = sum_k rows (+ extra); moe_n = rms(moe) * post2;
//   x = (x + rms(mlp_n + moe_n) * post) * out_scale[0]; y = rms(x) * next_w -> q8_out and/or f32_out.
// rows_per_token = 1 (decode sum) or top_k (prefill per-slot rows, CPU slots masked by ids/table).
void launch_combine(hipStream_t s, float* x, const float* mlp, const float* moe_rows, int rows_per_token,
                    const int* ids, const int* table, const float* extra, const float* post1, const float* post2,
                    const float* post, const float* out_scale, const float* next_w, block_q8_1* q8_out,
                    float* f32_out, int M, int E, float eps);

// Everything of a layer behind its attention for M <= 4 tokens, when all its experts are in VRAM: launch_moe_prep, the router, the
// shared FFN, the experts and launch_combine in one. Same results to the bit.
struct MoeStep {
    float* x;
    const float *proj, *post_attn, *ffn_norm, *pre2, *router_scale, *router, *down_scale;
    const void *gate, *up, *down, *exp_gate_up, *exp_down;
    const int* table;
    std::size_t gate_up_blocks, down_blocks; // Q4_0 blocks between slots.
    const float *post1, *post2, *post, *out_scale, *next;
    // Scratch.
    block_q8_1 *q8f, *q8p, *q8m, *act;
    float *rin, *logits, *wts, *mlp, *moe;
    int* ids;
    // Input of the next layer, either may be null.
    block_q8_1* q8_out;
    float* f32_out;
};
std::size_t moe_step_bytes(); // Of `parts`, zeroed once.
void launch_moe_step(hipStream_t s, const MoeStep& step, void* parts, int M, int F, float eps);

// Each row writes {first index of maximum, any non-finite logit} to out. Scratch and counters are per row.
struct CompactArgmax {
    float max_logit;
    unsigned count;
    int nonfinite;
    unsigned long long tail_lower, tail_upper;
};
void launch_argmax(hipStream_t s, const float* x, int M, int n, void* scratch, int* out,
                   CompactArgmax* compact = nullptr);

} // namespace g4moe::gpu
