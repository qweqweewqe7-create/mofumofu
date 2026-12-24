// Gemma 4 26B A4B MoE kernels for RDNA4 (gfx1200 / gfx1201, wave32).
#include "kernels.hpp"

#include "../gemma4/ggml_quants.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4moe::gpu {
namespace {
using g4::block_q4_0;

constexpr int kWave = 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, kWave);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, kWave));
    return v;
}
// 256-thread block sum (all threads get the result). smem: >= 8 floats.
__device__ __forceinline__ float block_sum256(float v, float* smem) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float t = lane < 8 ? smem[lane] : 0.0f;
    return warp_sum(t);
}

__device__ __forceinline__ float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f, kCoef = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * x * (1.0f + kCoef * x * x)));
}

// Same quantizer as backends/gemma4 (wave32_store_q8_1): d = amax / 127, round to nearest even.
// Dense: rounded as in the kernels built with -ffast-math.
template <bool Dense = false>
__device__ __forceinline__ void store_q8_1(float val, block_q8_1& out) {
    const int lane = threadIdx.x & 31;
    const float amax = warp_max(fabsf(val));
    const float d = Dense ? amax * (1.0f / 127.0f) : amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rn(Dense ? d != 0.0f ? val * 127.0f * __builtin_amdgcn_rcpf(amax) : 0.0f : val * id);
    q = max(-127, min(127, q));
    out.qs[lane] = (int8_t)q;
    const float sum_q = warp_sum((float)q);
    if (lane == 0) {
        out.d = d;
        out.s = d * sum_q;
    }
}

__device__ __forceinline__ uint4 load_u128(const void* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
__device__ __forceinline__ int sdot4(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

struct XBlock {
    float d, s;
    int32_t q[8];
};
__device__ __forceinline__ XBlock load_x(const block_q8_1& x) {
    XBlock r;
    r.d = x.d;
    r.s = x.s;
    const uint4 a = load_u128(x.qs), b = load_u128(x.qs + 16);
    r.q[0] = (int32_t)a.x; r.q[1] = (int32_t)a.y; r.q[2] = (int32_t)a.z; r.q[3] = (int32_t)a.w;
    r.q[4] = (int32_t)b.x; r.q[5] = (int32_t)b.y; r.q[6] = (int32_t)b.z; r.q[7] = (int32_t)b.w;
    return r;
}
struct Q4Block {
    float d;
    uint4 q;
};

__device__ __forceinline__ Q4Block load_w(const block_q4_0& w) {
    return {g4::fp16_to_fp32(w.d), load_u128(w.qs)};
}

__device__ __forceinline__ float q4_0_scaled_dot(const Q4Block& w, const XBlock& x) {
#pragma clang fp reassociate(off) contract(off)
    const uint4 v = w.q;
    const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
    int dot = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dot = sdot4((int)(w4[k] & 0x0F0F0F0Fu), x.q[k], dot);
        dot = sdot4((int)((w4[k] >> 4) & 0x0F0F0F0Fu), x.q[k + 4], dot);
    }
    return __builtin_fmaf(x.d, (float)dot, -8.0f * x.s);
}

// Routed experts round this product before accumulating. The dense GEMV uses an explicit outer FMA.
__device__ __forceinline__ float q4_0_dot(const Q4Block& w, const XBlock& x) {
#pragma clang fp reassociate(off) contract(off)
    return w.d * q4_0_scaled_dot(w, x);
}

template <int M>
__global__ __launch_bounds__(256) void k_qkv(Q4Projection q, Q4Projection k, Q4Projection v,
                                           const block_q8_1* __restrict__ x, int E) {
#pragma clang fp reassociate(off) contract(off)
    int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, nb = E / kQK;
    Q4Projection p = q;
    if (n >= q.rows) {
        n -= q.rows;
        p = k;
        if (n >= k.rows) {
            n -= k.rows;
            p = v;
        }
    }
    const auto* w = static_cast<const block_q4_0*>(p.weights) + (size_t)n * nb;
    float acc[M] = {};
    for (int ib = lane; ib < nb; ib += kWave) {
        const Q4Block wb = load_w(w[ib]);
#pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m] = __builtin_fmaf(wb.d, q4_0_scaled_dot(wb, load_x(x[(size_t)m * nb + ib])), acc[m]);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        // The dense Gemma GEMV uses the ascending shuffle tree.
#pragma unroll
        for (int o = 1; o < kWave; o <<= 1) acc[m] += __shfl_xor(acc[m], o, kWave);
        if (lane == 0) p.output[(size_t)m * p.rows + n] = acc[m];
    }
}

// ---------------------------------------------------------------------------------------------------------------
template <int NPT>
__global__ __launch_bounds__(256) void k_moe_prep(float* __restrict__ x, const float* __restrict__ proj,
                                                  const float* __restrict__ post_attn, const float* __restrict__ ffn_w,
                                                  const float* __restrict__ pre2_w, const float* __restrict__ rsc,
                                                  block_q8_1* __restrict__ q8f, block_q8_1* __restrict__ q8p,
                                                  float* __restrict__ rin, float* __restrict__ pre2, int E, float eps) {
    __shared__ float red[8];
    const int m = blockIdx.x, t = threadIdx.x, wid = t >> 5;
    const size_t row = (size_t)m * E;
    const int nb = E / 32;
    float pv[NPT], xv[NPT];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        pv[j] = proj[row + j * 256 + t];
        ss += pv[j] * pv[j];
    }
    const float inv = rsqrtf(block_sum256(ss, red) / (float)E + eps);
    float ss2 = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        xv[j] = x[row + i] + pv[j] * inv * post_attn[i];
        x[row + i] = xv[j];
        ss2 += xv[j] * xv[j];
    }
    const float inv2 = rsqrtf(block_sum256(ss2, red) / (float)E + eps);
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t, b = j * 8 + wid;
        const float n = xv[j] * inv2;
        store_q8_1(n * ffn_w[i], q8f[(size_t)m * nb + b]);
        const float p2 = n * pre2_w[i];
        store_q8_1(p2, q8p[(size_t)m * nb + b]);
        if (pre2) pre2[row + i] = p2;
        rin[row + i] = n * rsc[i];
    }
}

// One warp: softmax over n_expert (<= 128) logits, top-k (k <= 8) by probability (lower index wins ties),
// weights p_k / sum(p_top) * down_scale[e].
__device__ void warp_topk(const float* logits, const float* down_scale, int n_expert, int top_k, int* ids, float* wts) {
    const int lane = threadIdx.x & 31;
    float v[4];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        v[j] = e < n_expert ? __builtin_nontemporal_load(logits + e) : -INFINITY;
        mx = fmaxf(mx, v[j]);
    }
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = (lane + 32 * j) < n_expert ? expf(v[j] - mx) : -1.0f;
        sum += v[j] > 0.0f ? v[j] : 0.0f;
    }
    sum = warp_sum(sum);
    int sel_id[8];
    float sel_p[8];
    for (int k = 0; k < top_k; ++k) {
        float bv = -2.0f;
        int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = lane + 32 * j;
            if (v[j] > bv || (v[j] == bv && e < bi)) { bv = v[j]; bi = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, kWave);
            const int oi = __shfl_xor(bi, o, kWave);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sel_id[k] = bi;
        sel_p[k] = bv / sum;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (lane + 32 * j == bi) v[j] = -2.0f;
    }
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) wsum += sel_p[k];
    wsum = fmaxf(wsum, 6.103515625e-5f);
    for (int k = 0; k < top_k; ++k) {
        if (lane == k) {
            ids[k] = sel_id[k];
            wts[k] = (sel_p[k] / wsum) * down_scale[sel_id[k]];
        }
    }
}

template <int M>
__global__ __launch_bounds__(128) void k_router_decode(const float* __restrict__ rin, const float* __restrict__ Wr,
                                                       const float* __restrict__ down_scale, float* logits, int* ids,
                                                        float* wts, unsigned* counter, const int* table,
                                                        DecodeGroups* groups, int E, int n_expert, int top_k) {
    __shared__ bool last;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.x * (blockDim.x >> 5) + wid;
    if (e < n_expert) {
        const float* w = Wr + (size_t)e * E;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        for (int i = lane * 4; i < E; i += 128) {
            const float4 wv = *(const float4*)(w + i);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 xv = *(const float4*)(rin + (size_t)m * E + i);
                acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float r = warp_sum(acc[m]);
            if (lane == 0) logits[m * n_expert + e] = r;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (wid < M) warp_topk(logits + wid * n_expert, down_scale, n_expert, top_k, ids + wid * top_k, wts + wid * top_k);
    if constexpr (M > 1) {
        __shared__ int slots[M * kDecodeTopK];
        __syncthreads();
        if (wid == 0) {
            constexpr int total = M * kDecodeTopK;
            if (lane < total) slots[lane] = table[ids[lane]];
        }
        __syncthreads();
        if (wid == 0) {
            ExpertGroup group{};
            if (lane < M * kDecodeTopK) group = expert_group(slots, lane, M * kDecodeTopK);
            const unsigned leaders = static_cast<unsigned>(__ballot(group.count != 0));
            if (group.count) groups->experts[__popc(leaders & ((1u << lane) - 1u))] = group;
            if (lane == 0) groups->count = __popc(leaders);
        }
    }
    if (threadIdx.x == 0) *counter = 0u;
}

// Tiled router GEMV for prefill: 16 tokens x 128 experts per block.
__global__ __launch_bounds__(256) void k_router_tiled(const float* __restrict__ rin, const float* __restrict__ Wr,
                                                      float* __restrict__ logits, int M, int E, int n_expert) {
    __shared__ float xs[16][33];
    __shared__ float ws[128][33];
    const int t = threadIdx.x, m0 = blockIdx.x * 16;
    const int tm = t >> 4, te = t & 15;
    float acc[8] = {};
    for (int k0 = 0; k0 < E; k0 += 32) {
        for (int i = t; i < 16 * 32; i += 256) {
            const int r = i >> 5, c = i & 31;
            xs[r][c] = (m0 + r < M) ? rin[(size_t)(m0 + r) * E + k0 + c] : 0.0f;
        }
        for (int i = t; i < 128 * 32; i += 256) {
            const int r = i >> 5, c = i & 31;
            ws[r][c] = r < n_expert ? Wr[(size_t)r * E + k0 + c] : 0.0f;
        }
        __syncthreads();
#pragma unroll 4
        for (int c = 0; c < 32; ++c) {
            const float xv = xs[tm][c];
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += xv * ws[te + 16 * j][c];
        }
        __syncthreads();
    }
    if (m0 + tm < M)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (te + 16 * j < n_expert) logits[(size_t)(m0 + tm) * n_expert + te + 16 * j] = acc[j];
}

__global__ __launch_bounds__(256) void k_topk(const float* logits, const float* down_scale, int* ids, float* wts,
                                              int M, int n_expert, int top_k) {
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (m >= M) return;
    warp_topk(logits + (size_t)m * n_expert, down_scale, n_expert, top_k, ids + (size_t)m * top_k,
              wts + (size_t)m * top_k);
}

// ---------------------------------------------------------------------------------------------------------------
// Decode experts. Grid (EF/32, top_k, M); 8 warps x 4 rows of 32 gate and up rows -> one Q8_1 block.
__global__ __launch_bounds__(256) void k_expert_gate_up(const block_q4_0* __restrict__ gate_up,
                                                        const int* __restrict__ table, const int* __restrict__ ids,
                                                        const block_q8_1* __restrict__ x_q8,
                                                        block_q8_1* __restrict__ act, int E, int EF, int top_k,
                                                        size_t slot_blocks) {
    __shared__ float s_act[32];
    const int m = blockIdx.z, k = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = ids[m * top_k + k];
    const int slot = table[e];
    if (slot < 0) return;
    const int nb = E / 32, nb_ef = EF / 32;
    const block_q4_0* Wg = gate_up + (size_t)slot * slot_blocks;
    const block_q4_0* Wu = Wg + (size_t)EF * nb;
    const block_q8_1* X = x_q8 + (size_t)m * nb;
    const int row0 = blockIdx.x * 32 + wid * 4;
    float ag[4] = {}, au[4] = {};
    for (int ib = lane; ib < nb; ib += 32) {
        const XBlock xb = load_x(X[ib]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            ag[r] += q4_0_dot(load_w(Wg[(size_t)(row0 + r) * nb + ib]), xb);
            au[r] += q4_0_dot(load_w(Wu[(size_t)(row0 + r) * nb + ib]), xb);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float g = warp_sum(ag[r]), u = warp_sum(au[r]);
        if (lane == 0) s_act[wid * 4 + r] = gelu_tanh(g) * u;
    }
    __syncthreads();
    if (wid == 0) store_q8_1(s_act[lane], act[((size_t)m * top_k + k) * nb_ef + blockIdx.x]);
}

// Grid (E/8, M): one warp per output row, summing all resident routed experts of the token in one pass.
__global__ __launch_bounds__(256) void k_expert_down_sum(const block_q4_0* __restrict__ down,
                                                         const int* __restrict__ table, const int* __restrict__ ids,
                                                         const float* __restrict__ wts,
                                                         const block_q8_1* __restrict__ act, float* __restrict__ out,
                                                         int E, int EF, int top_k, size_t slot_blocks) {
    __shared__ int s_slot[8];
    __shared__ float s_w[8];
    const int m = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (int(threadIdx.x) < top_k) {
        s_slot[threadIdx.x] = table[ids[m * top_k + threadIdx.x]];
        s_w[threadIdx.x] = wts[m * top_k + threadIdx.x];
    }
    __syncthreads();
    const int n = blockIdx.x * 8 + wid;
    if (n >= E) return;
    const int nb = EF / 32, total = top_k * nb;
    float acc = 0.0f;
    for (int j = lane; j < total; j += 32) {
        const int k = j / nb, ib = j - k * nb;
        const int slot = s_slot[k];
        if (slot < 0) continue;
        const block_q4_0& w = down[(size_t)slot * slot_blocks + (size_t)n * nb + ib];
        acc += s_w[k] * q4_0_dot(load_w(w), load_x(act[((size_t)m * top_k + k) * nb + ib]));
    }
    acc = warp_sum(acc);
    if (lane == 0) out[(size_t)m * E + n] = acc;
}

// Each CTA emits one quantized activation block per routed token of the group.
template <int R>
__device__ __forceinline__ void grouped_gate_up(const block_q4_0* gate_up, const ExpertGroup& group,
                                               const block_q8_1* x_q8, block_q8_1* act, int E, size_t slot_blocks,
                                               float (*values)[32]) {
    constexpr int nb_ef = kExpertFf / kQK;
    constexpr int rows_per_pass = R <= 2 ? 4 : 2;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = E / kQK;
    // Four routes times four gate/up rows exceed the register budget. Two passes keep the lane order and fit.
#pragma clang loop unroll(disable)
    for (int first = 0; first < 4; first += rows_per_pass) {
        const int row0 = blockIdx.x * kQK + wid * 4 + first;
        const block_q4_0* Wg = gate_up + (size_t)group.slot * slot_blocks + (size_t)row0 * nb;
        const block_q4_0* Wu = Wg + (size_t)kExpertFf * nb;
        float ag[rows_per_pass][R] = {}, au[rows_per_pass][R] = {};
        for (int ib = lane; ib < nb; ib += kWave) {
            XBlock x[R];
#pragma unroll
            for (int m = 0; m < R; ++m) x[m] = load_x(x_q8[(size_t)(group.routes[m] / kDecodeTopK) * nb + ib]);
#pragma unroll
            for (int r = 0; r < rows_per_pass; ++r) {
                const Q4Block g = load_w(Wg[(size_t)r * nb + ib]), u = load_w(Wu[(size_t)r * nb + ib]);
#pragma unroll
                for (int m = 0; m < R; ++m) {
                    ag[r][m] += q4_0_dot(g, x[m]);
                    au[r][m] += q4_0_dot(u, x[m]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < rows_per_pass; ++r) {
#pragma unroll
            for (int m = 0; m < R; ++m) {
                const float g = warp_sum(ag[r][m]), u = warp_sum(au[r][m]);
                if (lane == 0) values[m][wid * 4 + first + r] = gelu_tanh(g) * u;
            }
        }
    }
    __syncthreads();
    if (wid < R) store_q8_1(values[wid][lane], act[group.routes[wid] * nb_ef + blockIdx.x]);
}

__global__ __launch_bounds__(256) void k_grouped_gate_up(const block_q4_0* __restrict__ gate_up,
                                                        const DecodeGroups* __restrict__ groups,
                                                        const block_q8_1* __restrict__ x_q8,
                                                        block_q8_1* __restrict__ act, int E, size_t slot_blocks) {
    __shared__ float values[kMaxDecodeRows][32];
    const int g = blockIdx.y;
    if (g >= groups->count) return;
    const ExpertGroup& group = groups->experts[g];
    switch (group.count) {
        case 1: grouped_gate_up<1>(gate_up, group, x_q8, act, E, slot_blocks, values); break;
        case 2: grouped_gate_up<2>(gate_up, group, x_q8, act, E, slot_blocks, values); break;
        case 3: grouped_gate_up<3>(gate_up, group, x_q8, act, E, slot_blocks, values); break;
        case 4: grouped_gate_up<4>(gate_up, group, x_q8, act, E, slot_blocks, values); break;
    }
}

constexpr int kDownWaves = 4;
template <int M>
__global__ __launch_bounds__(kDownWaves * kWave) void k_grouped_down_sum(
    const block_q4_0* __restrict__ down, const int* __restrict__ table, const int* __restrict__ ids,
    const float* __restrict__ wts, const DecodeGroups* __restrict__ groups,
    const block_q8_1* __restrict__ act, float* __restrict__ out, int E, size_t slot_blocks) {
    constexpr int nb = kExpertFf / kQK, routes = M * kDecodeTopK;
    __shared__ float dots[kDownWaves][routes][nb];
    __shared__ bool hot[routes];
    __shared__ float weight[routes];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * kDownWaves + wid; // hidden dimension is a multiple of kDownWaves
    if (threadIdx.x < routes) {
        hot[threadIdx.x] = table[ids[threadIdx.x]] >= 0;
        weight[threadIdx.x] = wts[threadIdx.x];
    }
    // Compute the raw block dots in expert order, with one weight load feeding all routes of that expert.
    const int count = groups->count;
    if (lane < nb) {
        for (int g = 0; g < count; ++g) {
            const ExpertGroup& group = groups->experts[g];
            const Q4Block w = load_w(down[(size_t)group.slot * slot_blocks + (size_t)n * nb + lane]);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                if (r >= group.count) break;
                const int route = group.routes[r];
                dots[wid][route][lane] = q4_0_dot(w, load_x(act[route * nb + lane]));
            }
        }
    }
    __syncthreads();
    // Replay the M=1 lane assignment, multiply/add order and shuffle tree, including holes for CPU experts.
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
#pragma unroll
        for (int j = lane; j < kDecodeTopK * nb; j += kWave) {
            const int route = m * kDecodeTopK + j / nb;
            if (hot[route]) acc += weight[route] * dots[wid][route][j % nb];
        }
        acc = warp_sum(acc);
        if (lane == 0) out[(size_t)m * E + n] = acc;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Prefill routing: deterministic per-expert slot lists (slot order) and 64-row tiles. One block of 1024 threads.
__global__ __launch_bounds__(1024) void k_route_build(const int* __restrict__ ids, const int* __restrict__ table,
                                                      int M, int n_expert, int top_k, int* __restrict__ perm,
                                                      int* __restrict__ tiles, int* __restrict__ n_tiles, int max_tiles) {
    __shared__ int cnt[256], off[257];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int total = M * top_k;
    const unsigned long long lt = (1ull << lane) - 1ull;
    for (int e = wid; e < n_expert; e += nw) {
        int c = 0;
        if (table[e] >= 0) {
            for (int base = 0; base < total; base += 32) {
                const int s = base + lane;
                const bool hit = s < total && ids[s] == e;
                c += __popcll(__ballot(hit));
            }
        }
        if (lane == 0) cnt[e] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0, nt = 0;
        for (int e = 0; e < n_expert; ++e) {
            off[e] = acc;
            for (int r = 0; r < cnt[e]; r += 64) {
                if (nt < max_tiles) {
                    tiles[nt * 4 + 0] = e;
                    tiles[nt * 4 + 1] = acc + r;
                    tiles[nt * 4 + 2] = min(64, cnt[e] - r);
                    tiles[nt * 4 + 3] = 0;
                }
                ++nt;
            }
            acc += cnt[e];
        }
        off[n_expert] = acc;
        *n_tiles = min(nt, max_tiles);
    }
    __syncthreads();
    for (int e = wid; e < n_expert; e += nw) {
        if (table[e] < 0) continue;
        int pos = off[e];
        for (int base = 0; base < total; base += 32) {
            const int s = base + lane;
            const bool hit = s < total && ids[s] == e;
            const unsigned long long mask = __ballot(hit);
            if (hit) perm[pos + __popcll(mask & lt)] = s;
            pos += __popcll(mask);
        }
    }
}

// Grouped Q4_0 x Q8_1 WMMA GEMM (64 x 64 tiles, 4 waves), adapted from backends/gemma4 k_gemm_wmma_q32 with a row
// gather (perm -> slot -> X row) and scatter (Y row = slot), so each output element has the same arithmetic.
using i32x2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using i32x8 = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ i32x8 wmma_iu8(i32x2 a, i32x2 b, i32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}
__device__ __forceinline__ i32x2 load_i8x8(const int8_t* p) {
    i32x2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

__global__ __launch_bounds__(128) void k_moe_gemm(const block_q4_0* __restrict__ W, const int* __restrict__ table,
                                                  const int* __restrict__ tiles, const int* __restrict__ n_tiles,
                                                  const int* __restrict__ perm, const block_q8_1* __restrict__ X,
                                                  int x_div, float* __restrict__ Y, const float* __restrict__ row_scale,
                                                  int N, int K, size_t slot_blocks) {
    __shared__ alignas(16) int8_t x_sh[64][72];
    __shared__ alignas(16) int8_t w_sh[64][72];
    __shared__ float x_d[2][64];
    __shared__ float w_d[2][64];
    __shared__ int s_slot[64];

    const int tile = blockIdx.y;
    if (tile >= *n_tiles) return;
    const int e = tiles[tile * 4 + 0], r0 = tiles[tile * 4 + 1], rows = tiles[tile * 4 + 2];
    const int n_blk = K >> 5;
    const block_q4_0* We = W + (size_t)table[e] * slot_blocks;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int lane_i = lane & 15, lane_h = lane >> 4, wm = wid >> 1, wn = wid & 1;
    const int n0 = blockIdx.x * 64;
    if (n0 >= N) return;
    if (tid < 64) s_slot[tid] = tid < rows ? perm[r0 + tid] : -1;
    __syncthreads();

    float acc[2][2][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int l = 0; l < 8; ++l) acc[mi][ni][l] = 0.0f;

    const int r_load = tid >> 1, s_load = tid & 1;
    const int slot_load = s_slot[r_load];
    const block_q8_1* x_row = slot_load >= 0 ? X + (size_t)(slot_load / x_div) * n_blk : nullptr;

    for (int ib = 0; ib < n_blk; ib += 2) {
        const bool has_s = ib + s_load < n_blk;
        if (x_row && has_s) {
            const block_q8_1& xb = x_row[ib + s_load];
            const uint4 x0 = load_u128(xb.qs), x1 = load_u128(xb.qs + 16);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 + 0], &x0, 16);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 + 16], &x1, 16);
            x_d[s_load][r_load] = xb.d;
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 + 0], &z, 16);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 + 16], &z, 16);
            x_d[s_load][r_load] = 0.0f;
        }
        const int gn = n0 + r_load;
        if (gn < N && has_s) {
            const block_q4_0& wb = We[(size_t)gn * n_blk + ib + s_load];
            const uint4 q = load_u128(wb.qs);
            const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // nibble - 8 per byte without borrows: (n | 0x80) - 8 keeps each byte in [0x78, 0x87] -> xor 0x80
                lo[j] = (((qw[j] & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                hi[j] = ((((qw[j] >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            }
            __builtin_memcpy(&w_sh[r_load][s_load * 32 + 0], lo, 16);
            __builtin_memcpy(&w_sh[r_load][s_load * 32 + 16], hi, 16);
            w_d[s_load][r_load] = g4::fp16_to_fp32(wb.d);
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            __builtin_memcpy(&w_sh[r_load][s_load * 32 + 0], &z, 16);
            __builtin_memcpy(&w_sh[r_load][s_load * 32 + 16], &z, 16);
            w_d[s_load][r_load] = 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const int k0 = sb * 32 + lane_h * 8, k1 = k0 + 16;
            i32x2 a0[2], a1[2], b0[2], b1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rm = wm * 32 + mi * 16 + lane_i;
                a0[mi] = load_i8x8(&x_sh[rm][k0]);
                a1[mi] = load_i8x8(&x_sh[rm][k1]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int rn = wn * 32 + ni * 16 + lane_i;
                b0[ni] = load_i8x8(&w_sh[rn][k0]);
                b1[ni] = load_i8x8(&w_sh[rn][k1]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const float wd = w_d[sb][wn * 32 + ni * 16 + lane_i];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    i32x8 idot = {0, 0, 0, 0, 0, 0, 0, 0};
                    idot = wmma_iu8(a0[mi], b0[ni], idot);
                    idot = wmma_iu8(a1[mi], b1[ni], idot);
                    const int mb = wm * 32 + mi * 16 + lane_h * 8;
#pragma unroll
                    for (int l = 0; l < 8; ++l) acc[mi][ni][l] += (float)idot[l] * (wd * x_d[sb][mb + l]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col = n0 + wn * 32 + ni * 16 + lane_i;
        if (col >= N) continue;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mb = wm * 32 + mi * 16 + lane_h * 8;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int slot = s_slot[mb + l];
                if (slot >= 0) Y[(size_t)slot * N + col] = acc[mi][ni][l] * (row_scale ? row_scale[slot] : 1.0f);
            }
        }
    }
}

__global__ __launch_bounds__(256) void k_moe_geglu(const float* __restrict__ H, const int* __restrict__ ids,
                                                   const int* __restrict__ table, block_q8_1* __restrict__ act, int EF) {
    const int slot = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int nb = EF / 32;
    if (b >= nb || table[ids[slot]] < 0) return;
    const float* h = H + (size_t)slot * 2 * EF;
    const int i = b * 32 + lane;
    store_q8_1(gelu_tanh(h[i]) * h[EF + i], act[(size_t)slot * nb + b]);
}

// ---------------------------------------------------------------------------------------------------------------
template <int NPT>
__global__ __launch_bounds__(256) void k_combine(float* __restrict__ x, const float* __restrict__ mlp,
                                                 const float* __restrict__ moe_rows, int rows_per_token,
                                                 const int* __restrict__ ids, const int* __restrict__ table,
                                                 const float* __restrict__ extra, const float* __restrict__ post1,
                                                 const float* __restrict__ post2, const float* __restrict__ post,
                                                 const float* __restrict__ out_scale, const float* __restrict__ next_w,
                                                 block_q8_1* __restrict__ q8_out, float* __restrict__ f32_out, int E,
                                                 float eps) {
    __shared__ float red[2][8];
    __shared__ bool hot[8];
    const int m = blockIdx.x, t = threadIdx.x, wid = t >> 5;
    const size_t row = (size_t)m * E;
    if (rows_per_token > 1) {
        if (t < 8) hot[t] = t < rows_per_token && table[ids[m * rows_per_token + t]] >= 0;
        __syncthreads();
    }
    float a[NPT], b[NPT];
    float ss_a = 0.0f, ss_b = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        a[j] = mlp[row + i];
        ss_a += a[j] * a[j];
        float v = 0.0f;
        if (rows_per_token == 1) {
            v = moe_rows[row + i];
        } else {
            for (int k = 0; k < rows_per_token; ++k)
                if (hot[k]) v += moe_rows[((size_t)m * rows_per_token + k) * E + i];
        }
        if (extra) v += extra[row + i];
        b[j] = v;
        ss_b += v * v;
    }
    // The two independent norms use the same reduction trees and share a CTA barrier.
    const int lane = t & 31;
    ss_a = warp_sum(ss_a);
    ss_b = warp_sum(ss_b);
    if (lane == 0) {
        red[0][wid] = ss_a;
        red[1][wid] = ss_b;
    }
    __syncthreads();
    const float inv_a = rsqrtf(warp_sum(lane < 8 ? red[0][lane] : 0.0f) / (float)E + eps);
    const float inv_b = rsqrtf(warp_sum(lane < 8 ? red[1][lane] : 0.0f) / (float)E + eps);
    float ss_f = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        a[j] = a[j] * inv_a * post1[i] + b[j] * inv_b * post2[i];
        ss_f += a[j] * a[j];
    }
    const float inv_f = rsqrtf(block_sum256(ss_f, red[0]) / (float)E + eps);
    const float sc = out_scale ? out_scale[0] : 1.0f;
    float ss_x = 0.0f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        const float v = (x[row + i] + a[j] * inv_f * post[i]) * sc;
        x[row + i] = v;
        a[j] = v;
        ss_x += v * v;
    }
    if (!next_w) return;
    const float inv_x = rsqrtf(block_sum256(ss_x, red[0]) / (float)E + eps);
    const int nb = E / 32;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + t;
        const float y = a[j] * inv_x * next_w[i];
        if (f32_out) f32_out[row + i] = y;
        if (q8_out) store_q8_1(y, q8_out[(size_t)m * nb + j * 8 + wid]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// All of a layer behind the attention in one launch, when every expert is in VRAM. Its parts are short, so between separate
// launches the memory idles for as long as some of them take. Here a part reads its weights while the ones before still run.
// Workgroups wait for others in here. That cannot lock up: they start in the order of their numbers and wait for lower ones only.
struct MoeParts {
    unsigned read, prep, router, routed, ffn, experts, out, ends; // Finished workgroups, zero between launches.
    int slot[kMaxDecodeRoutes];
    DecodeGroups groups;
};
__device__ __forceinline__ void done(unsigned* parts) {
    __syncthreads();
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) atomicAdd(parts, 1u);
}
__device__ __forceinline__ bool last(unsigned* parts, unsigned all, bool* shared) {
    __syncthreads();
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) *shared = atomicInc(parts, all - 1) == all - 1;
    __syncthreads();
    if (!*shared) return false;
    __threadfence();
    return true;
}
__device__ __forceinline__ void wait_for(unsigned* parts, unsigned all) {
    if (!threadIdx.x)
        while (__hip_atomic_load(parts, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < all) __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __threadfence();
}
// gelu(gate) * up, rounded as the dense kernels do it. Those are built with -ffast-math.
__device__ __forceinline__ float dense_geglu(float g, float u) {
#pragma clang fp reassociate(off) contract(off)
    const float x = g * 0.79788456080286535587989211986876f, product = g * 0.5f * u;
    return __builtin_fmaf(tanhf(__builtin_fmaf(g * g * 0.044715f, x, x)), product, product);
}
// The dense GEMV adds up in this order, the experts from the far lanes on.
__device__ __forceinline__ float dense_sum(float v) {
#pragma clang fp reassociate(off) contract(off)
#pragma unroll
    for (int o = 1; o < kWave; o <<= 1) v += __shfl_xor(v, o, kWave);
    return v;
}

// launch_moe_prep for one token. Reads all it needs at first, before the others keep the memory busy.
__device__ __forceinline__ void prep_step(const MoeStep& s, int m, float* red, unsigned* read, float eps) {
    constexpr int E = 2816, N = E / 256;
    const int t = threadIdx.x, wid = t >> 5, row = m * E;
    float p[N], x[N], w[4][N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int i = j * 256 + t;
        p[j] = s.proj[row + i], x[j] = s.x[row + i];
        w[0][j] = s.post_attn[i], w[1][j] = s.ffn_norm[i], w[2][j] = s.pre2[i], w[3][j] = s.router_scale[i];
    }
    done(read);
    float sum = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) sum += p[j] * p[j];
    const float inv = rsqrtf(block_sum256(sum, red) / (float)E + eps);
    sum = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        x[j] = x[j] + p[j] * inv * w[0][j];
        s.x[row + j * 256 + t] = x[j];
        sum += x[j] * x[j];
    }
    const float inv2 = rsqrtf(block_sum256(sum, red) / (float)E + eps);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float n = x[j] * inv2;
        s.rin[row + j * 256 + t] = n * w[3][j];
        store_q8_1(n * w[1][j], s.q8f[row / kQK + j * 8 + wid]);
        store_q8_1(n * w[2][j], s.q8p[row / kQK + j * 8 + wid]);
    }
}

// launch_combine for one token, once `outs` workgroups have written its inputs.
__device__ __forceinline__ void combine_step(const MoeStep& s, int m, int M, float (*red)[8], MoeParts* at, unsigned outs, float eps) {
    constexpr int E = 2816, N = E / 256;
    const int t = threadIdx.x, wid = t >> 5, lane = t & 31, row = m * E;
    float x[N], w[4][N];
    wait_for(&at->prep, M); // It writes x.
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int i = j * 256 + t;
        x[j] = s.x[row + i], w[0][j] = s.post1[i], w[1][j] = s.post2[i], w[2][j] = s.post[i], w[3][j] = s.next[i];
    }
    const float scale = s.out_scale ? s.out_scale[0] : 1.0f;
    wait_for(&at->out, outs);
    if (!t && atomicInc(&at->ends, M - 1) == M - 1u) // Nobody waits any more.
        at->read = at->prep = at->routed = at->ffn = at->experts = at->out = 0;
    float a[N], b[N], sum = 0, sum_b = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) a[j] = s.mlp[row + j * 256 + t], b[j] = s.moe[row + j * 256 + t];
#pragma unroll
    for (int j = 0; j < N; ++j) sum += a[j] * a[j], sum_b += b[j] * b[j];
    sum = warp_sum(sum), sum_b = warp_sum(sum_b);
    if (!lane) red[0][wid] = sum, red[1][wid] = sum_b;
    __syncthreads();
    const float inv_a = rsqrtf(warp_sum(lane < 8 ? red[0][lane] : 0.0f) / (float)E + eps);
    const float inv_b = rsqrtf(warp_sum(lane < 8 ? red[1][lane] : 0.0f) / (float)E + eps);
    sum = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        a[j] = a[j] * inv_a * w[0][j] + b[j] * inv_b * w[1][j];
        sum += a[j] * a[j];
    }
    const float inv = rsqrtf(block_sum256(sum, red[0]) / (float)E + eps);
    sum = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        x[j] = (x[j] + a[j] * inv * w[2][j]) * scale;
        s.x[row + j * 256 + t] = x[j];
        sum += x[j] * x[j];
    }
    const float inv_x = rsqrtf(block_sum256(sum, red[0]) / (float)E + eps);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float y = x[j] * inv_x * w[3][j];
        if (s.f32_out) s.f32_out[row + j * 256 + t] = y;
        if (s.q8_out) store_q8_1(y, s.q8_out[row / kQK + j * 8 + wid]);
    }
}

// warp_topk that leaves the k-th best with lane k: its share of the token and its number.
__device__ __forceinline__ float top_of_wave(const float* logits, const float* down_scale, int* id) {
    constexpr int Top = kDecodeTopK;
    const int lane = threadIdx.x & 31;
    float v[4], most = -INFINITY, sum = 0, mine = 0, all = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __builtin_nontemporal_load(logits + lane + 32 * j);
#pragma unroll
    for (int j = 0; j < 4; ++j) most = fmaxf(most, v[j]);
    most = warp_max(most);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = expf(v[j] - most);
        sum += v[j] > 0.0f ? v[j] : 0.0f;
    }
    sum = warp_sum(sum);
#pragma clang loop unroll(disable)
    for (int k = 0; k < Top; ++k) {
        float best = v[0];
        int which = lane;
#pragma unroll
        for (int j = 1; j < 4; ++j)
            if (v[j] > best) best = v[j], which = lane + 32 * j;
        const float top = warp_max(best);
        int first = best == top ? which : 1 << 30; // Of equals the lowest number.
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) first = min(first, __shfl_xor(first, o, kWave));
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (lane + 32 * j == first) v[j] = -2.0f;
        const float share = top / sum;
        all += share;
        if (lane == k) mine = share, *id = first & 127; // Broken logits must not lead out of the tables.
    }
    return lane < Top ? mine / fmaxf(all, 6.103515625e-5f) * down_scale[*id] : 0.0f;
}

// Router logits of four experts a workgroup, two waves for each. The products of a wave are added up in the order of k_router_decode.
template <int M>
__device__ __forceinline__ void route_logits(const MoeStep& s, MoeParts* at, int group, float (*parts)[22][32]) {
#pragma clang fp contract(fast)
    constexpr int E = 2816, Half = E / 256;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, e = group * 4 + (wid >> 1), from = (wid & 1) * Half;
    wait_for(&at->read, M);
    float4 w[Half];
#pragma unroll
    for (int t = 0; t < Half; ++t) w[t] = reinterpret_cast<const float4*>(s.router + size_t(e) * E)[(from + t) * 32 + lane];
    wait_for(&at->prep, M);
#pragma clang loop unroll(disable)
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int t = 0; t < Half; ++t) {
            const float4 v = reinterpret_cast<const float4*>(s.rin + m * E)[(from + t) * 32 + lane];
            parts[wid >> 1][from + t][lane] = w[t].x * v.x + w[t].y * v.y + w[t].z * v.z + w[t].w * v.w;
        }
        __syncthreads();
        if (!(wid & 1)) {
            float acc = 0;
#pragma unroll
            for (int t = 0; t < 2 * Half; ++t) acc += parts[wid >> 1][t][lane];
            acc = warp_sum(acc);
            if (!lane) s.logits[m * 128 + e] = acc;
        }
        __syncthreads();
    }
}

// Register limits: more would let fewer workgroups run at a time, less would spill.
__global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(120))) void k_moe_step(MoeStep s, MoeParts* at, int F, float eps) {
#pragma clang fp reassociate(off) contract(off)
    constexpr int E = 2816, NB = E / kQK, EF = kExpertFf, NBE = EF / kQK, Top = kDecodeTopK, Turns = (NB + 31) / 32;
    constexpr int kRouters = 32, kGate = EF / 32, kPair = 2;
    __shared__ union {
        float red[2][8];
        float act[32];
        float parts[4][E / 128][32];
    } lds;
    __shared__ bool flag[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nbf = F / kQK;
    int g = blockIdx.x;
    if (g == 0) {
        prep_step(s, 0, lds.red[0], &at->read, eps);
        return done(&at->prep);
    }
    g -= 1;
    if (g < kRouters) {
        route_logits<1>(s, at, g, lds.parts);
        if (!last(&at->router, kRouters, flag)) return;
        if (!wid) {
            int id;
            const float share = top_of_wave(s.logits, s.down_scale, &id);
            if (lane < Top) s.ids[lane] = id, s.wts[lane] = share, at->slot[lane] = s.table[id];
        }
        return done(&at->routed);
    }
    g -= kRouters;
    constexpr int kOut = E / 8;
    const int ffns = F / 32;
    if (g < ffns + Top * kGate) { // Gate and up of the shared FFN, then of the experts.
        const bool shared = g < ffns;
        const block_q4_0 *gate, *up;
        int row = g * 32 + wid * 4;
        block_q8_1* to = s.q8m + g;
        if (shared) {
            gate = static_cast<const block_q4_0*>(s.gate) + size_t(row) * NB;
            up = static_cast<const block_q4_0*>(s.up) + size_t(row) * NB;
            wait_for(&at->read, 1);
        } else {
            wait_for(&at->routed, 1);
            g -= ffns;
            row = g % kGate * 32 + wid * 4;
            to = s.act + g;
            gate = static_cast<const block_q4_0*>(s.exp_gate_up) + size_t(at->slot[g / kGate]) * s.gate_up_blocks + size_t(row) * NB;
            up = gate + size_t(EF) * NB;
        }
        Q4Block wg[4], wu[4];
        const auto read = [&](int i) {
#pragma unroll
            for (int r = 0; r < 4; ++r) wg[r] = load_w(gate[r * NB + i]), wu[r] = load_w(up[r * NB + i]);
        };
        read(lane);
        if (shared) wait_for(&at->prep, 1);
        const block_q8_1* from = shared ? s.q8f : s.q8p;
        float ag[4] = {}, au[4] = {};
#pragma unroll
        for (int t = 0; t < Turns; ++t) {
            const int i = t * kWave + lane;
            if (i >= NB) break;
            if (t) read(i);
            const XBlock x = load_x(from[i]);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float a = q4_0_scaled_dot(wg[r], x), b = q4_0_scaled_dot(wu[r], x);
                ag[r] = shared ? __builtin_fmaf(wg[r].d, a, ag[r]) : ag[r] + wg[r].d * a;
                au[r] = shared ? __builtin_fmaf(wu[r].d, b, au[r]) : au[r] + wu[r].d * b;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float a = shared ? dense_sum(ag[r]) : warp_sum(ag[r]), b = shared ? dense_sum(au[r]) : warp_sum(au[r]);
            if (!lane) lds.act[wid * 4 + r] = shared ? dense_geglu(a, b) : gelu_tanh(a) * b;
        }
        __syncthreads();
        if (!wid) {
            if (shared) store_q8_1<true>(lds.act[lane], *to);
            else store_q8_1(lds.act[lane], *to);
        }
        return done(shared ? &at->ffn : &at->experts);
    }
    g -= ffns + Top * kGate;
    if (g < kOut) { // The shared FFN again, while the last experts finish.
        const int row = g * 8 + wid;
        Q4Block w[3];
#pragma unroll
        for (int t = 0; t < 3; ++t) w[t] = load_w(static_cast<const block_q4_0*>(s.down)[size_t(row) * nbf + min(t * kWave + lane, nbf - 1)]);
        wait_for(&at->ffn, ffns);
        float acc = 0;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int i = t * kWave + lane;
            if (i < nbf) acc = __builtin_fmaf(w[t].d, q4_0_scaled_dot(w[t], load_x(s.q8m[i])), acc);
        }
        acc = dense_sum(acc);
        if (!lane) s.mlp[row] = acc;
        return done(&at->out);
    }
    g -= kOut;
    if (g < kOut / kPair) {
        const int row = (g * 8 + wid) * kPair;
        constexpr int kTurns = (Top * NBE + 31) / 32;
        wait_for(&at->routed, 1);
        Q4Block w[kTurns][kPair];
        float share[kTurns];
#pragma unroll
        for (int t = 0; t < kTurns; ++t) {
            const int j = min(t * kWave + lane, Top * NBE - 1), k = j / NBE;
            const auto* from = static_cast<const block_q4_0*>(s.exp_down) + size_t(at->slot[k]) * s.down_blocks + size_t(row) * NBE + j - k * NBE;
#pragma unroll
            for (int r = 0; r < kPair; ++r) w[t][r] = load_w(from[r * NBE]);
            share[t] = s.wts[k];
        }
        wait_for(&at->experts, Top * kGate);
        float acc[kPair] = {};
#pragma unroll
        for (int t = 0; t < kTurns; ++t) {
            const int j = t * kWave + lane;
            if (j >= Top * NBE) break;
            const XBlock x = load_x(s.act[j]);
#pragma unroll
            for (int r = 0; r < kPair; ++r) acc[r] = __builtin_fmaf(share[t], q4_0_dot(w[t][r], x), acc[r]);
        }
#pragma unroll
        for (int r = 0; r < kPair; ++r) {
            const float v = warp_sum(acc[r]);
            if (!lane) s.moe[row + r] = v;
        }
        return done(&at->out);
    }
    combine_step(s, 0, 1, lds.red, at, kOut + kOut / kPair, eps);
}

// The groups of launch_router_topk for M tokens, from their logits.
template <int M>
__device__ __forceinline__ void top_experts_rows(const MoeStep& s, MoeParts* at) {
    constexpr int Top = kDecodeTopK, Routes = M * Top;
    __shared__ int slots[Routes];
    const int t = threadIdx.x, wid = t >> 5, lane = t & 31;
    if (wid < M) {
        int id;
        const float share = top_of_wave(s.logits + wid * 128, s.down_scale, &id);
        if (lane < Top) {
            s.ids[wid * Top + lane] = id;
            s.wts[wid * Top + lane] = share;
            at->slot[wid * Top + lane] = slots[wid * Top + lane] = s.table[id];
        }
    }
    __syncthreads();
    if (!wid) {
        const int mine = lane < Routes ? slots[lane] : -1;
        unsigned same = 0; // Routes with the same expert, one bit each.
#pragma unroll
        for (int r = 0; r < Routes; ++r) same |= unsigned(__shfl(mine, r, kWave) == mine) << r;
        const bool leads = mine >= 0 && !(same & ((1u << lane) - 1u));
        const unsigned leaders = static_cast<unsigned>(__ballot(leads));
        if (leads) {
            ExpertGroup group{mine, int(__popc(same)), {}};
#pragma unroll
            for (int i = 0; i < M; ++i, same &= same - 1) group.routes[i] = same ? __ffs(same) - 1 : 0;
            at->groups.experts[__popc(leaders & ((1u << lane) - 1u))] = group;
        }
        if (!lane) at->groups.count = __popc(leaders);
    }
}

// Gate and up of one matrix pair for R of the tokens: 4 rows of each a wave, two passes when the registers would not do.
template <int R, bool Dense>
__device__ __forceinline__ void gate_up_rows(const block_q4_0* gate, const block_q4_0* up, const block_q8_1* const (&from)[R],
                                             float (*act)[32]) {
#pragma clang fp reassociate(off) contract(off)
    constexpr int NB = 2816 / kQK, Rows = R <= 2 ? 4 : 2;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma clang loop unroll(disable)
    for (int first = 0; first < 4; first += Rows) {
        float ag[Rows][R] = {}, au[Rows][R] = {};
#pragma clang loop unroll(disable)
        for (int i = lane; i < NB; i += kWave) {
            Q4Block wg[Rows], wu[Rows];
            XBlock x[R];
#pragma unroll
            for (int r = 0; r < Rows; ++r) wg[r] = load_w(gate[(first + r) * NB + i]), wu[r] = load_w(up[(first + r) * NB + i]);
#pragma unroll
            for (int m = 0; m < R; ++m) x[m] = load_x(from[m][i]);
#pragma unroll
            for (int r = 0; r < Rows; ++r)
#pragma unroll
                for (int m = 0; m < R; ++m) {
                    const float a = q4_0_scaled_dot(wg[r], x[m]), b = q4_0_scaled_dot(wu[r], x[m]);
                    ag[r][m] = Dense ? __builtin_fmaf(wg[r].d, a, ag[r][m]) : ag[r][m] + wg[r].d * a;
                    au[r][m] = Dense ? __builtin_fmaf(wu[r].d, b, au[r][m]) : au[r][m] + wu[r].d * b;
                }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r)
#pragma unroll
            for (int m = 0; m < R; ++m) {
                const float a = Dense ? dense_sum(ag[r][m]) : warp_sum(ag[r][m]), b = Dense ? dense_sum(au[r][m]) : warp_sum(au[r][m]);
                if (!lane) act[m][wid * 4 + first + r] = Dense ? dense_geglu(a, b) : gelu_tanh(a) * b;
            }
    }
    __syncthreads();
}
template <int R>
__device__ __forceinline__ void expert_rows(const MoeStep& s, const ExpertGroup& group, int part, float (*act)[32]) {
    constexpr int NB = 2816 / kQK;
    const block_q8_1* from[R];
#pragma unroll
    for (int m = 0; m < R; ++m) from[m] = s.q8p + group.routes[m] / kDecodeTopK * NB;
    const auto* gate = static_cast<const block_q4_0*>(s.exp_gate_up) + size_t(group.slot) * s.gate_up_blocks +
                       size_t(part * 32 + (threadIdx.x >> 5) * 4) * NB;
    gate_up_rows<R, false>(gate, gate + size_t(kExpertFf) * NB, from, act);
    const int wid = threadIdx.x >> 5;
    if (wid < R) store_q8_1(act[wid][threadIdx.x & 31], s.act[group.routes[wid] * (kExpertFf / kQK) + part]);
}

// k_moe_step for M tokens. An expert that several of them use is read once.
template <int M>
__global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(144))) void k_moe_rows(MoeStep s, MoeParts* at, int F, float eps) {
#pragma clang fp reassociate(off) contract(off)
    constexpr int E = 2816, NB = E / kQK, NBE = kExpertFf / kQK, Top = kDecodeTopK, Routes = M * Top, kRouters = 32, kOut = E / 8;
    __shared__ union {
        float red[2][8];
        float act[M][32];
        float parts[4][E / 128][32];
    } lds;
    __shared__ bool flag[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nbf = F / kQK, ffns = F / 32;
    int g = blockIdx.x;
    if (g < M) {
        prep_step(s, g, lds.red[0], &at->read, eps);
        return done(&at->prep);
    }
    g -= M;
    if (g < kRouters) {
        route_logits<M>(s, at, g, lds.parts);
        if (!last(&at->router, kRouters, flag)) return;
        top_experts_rows<M>(s, at);
        return done(&at->routed);
    }
    g -= kRouters;
    if (g < ffns) {
        const size_t row = size_t(g * 32 + wid * 4) * NB;
        wait_for(&at->prep, M);
        const block_q8_1* from[M];
#pragma unroll
        for (int m = 0; m < M; ++m) from[m] = s.q8f + m * NB;
        gate_up_rows<M, true>(static_cast<const block_q4_0*>(s.gate) + row, static_cast<const block_q4_0*>(s.up) + row, from, lds.act);
        if (wid < M) store_q8_1<true>(lds.act[wid][lane], s.q8m[wid * nbf + g]);
        return done(&at->ffn);
    }
    g -= ffns;
    if (g < Routes * NBE) {
        wait_for(&at->routed, 1);
        const int which = g / NBE, part = g % NBE;
        if (which < at->groups.count) {
            const ExpertGroup& group = at->groups.experts[which];
            switch (group.count) {
                case 1: expert_rows<1>(s, group, part, lds.act); break;
                case 2: expert_rows<2>(s, group, part, lds.act); break;
                case 3: if constexpr (M > 2) expert_rows<3>(s, group, part, lds.act); break;
                case 4: if constexpr (M > 3) expert_rows<4>(s, group, part, lds.act); break;
            }
        }
        return done(&at->experts);
    }
    g -= Routes * NBE;
    if (g < kOut) {
        const int row = g * 8 + wid;
        Q4Block w[3];
#pragma unroll
        for (int t = 0; t < 3; ++t) w[t] = load_w(static_cast<const block_q4_0*>(s.down)[size_t(row) * nbf + min(t * kWave + lane, nbf - 1)]);
        wait_for(&at->ffn, ffns);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float acc = 0;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int i = t * kWave + lane;
                if (i < nbf) acc = __builtin_fmaf(w[t].d, q4_0_scaled_dot(w[t], load_x(s.q8m[m * nbf + i])), acc);
            }
            acc = dense_sum(acc);
            if (!lane) s.mlp[m * E + row] = acc;
        }
        return done(&at->out);
    }
    g -= kOut;
    if (g < kOut) {
        const int row = g * 8 + wid;
        constexpr int kTurns = (Top * NBE + 31) / 32;
        wait_for(&at->routed, 1);
#pragma clang loop unroll(disable)
        for (int m = 0; m < M; ++m) { // What tokens share comes from the cache.
            Q4Block w[kTurns];
            float share[kTurns];
#pragma unroll
            for (int t = 0; t < kTurns; ++t) {
                const int j = min(t * kWave + lane, Top * NBE - 1), k = m * Top + j / NBE;
                w[t] = load_w(static_cast<const block_q4_0*>(s.exp_down)[size_t(at->slot[k]) * s.down_blocks + size_t(row) * NBE + j % NBE]);
                share[t] = s.wts[k];
            }
            if (!m) wait_for(&at->experts, Routes * NBE);
            float acc = 0;
#pragma unroll
            for (int t = 0; t < kTurns; ++t) {
                const int j = t * kWave + lane;
                if (j < Top * NBE) acc = __builtin_fmaf(share[t], q4_0_dot(w[t], load_x(s.act[m * Top * NBE + j])), acc);
            }
            acc = warp_sum(acc);
            if (!lane) s.moe[m * E + row] = acc;
        }
        return done(&at->out);
    }
    combine_step(s, g - kOut, M, lds.red, at, 2 * kOut, eps);
}


// ---------------------------------------------------------------------------------------------------------------
struct ArgmaxScratch {
    float v[256];
    int i[256];
    int bad[256];
    unsigned counter;
};

struct ArgmaxValue {
    float v;
    int i;
    int bad;
};
constexpr ArgmaxValue kEmptyArgmax{-INFINITY, 0x7FFFFFFF, 0};

__device__ __forceinline__ void merge_argmax(ArgmaxValue& a, ArgmaxValue b) {
    if (b.v > a.v || (b.v == a.v && b.i < a.i)) {
        a.v = b.v;
        a.i = b.i;
    }
    a.bad |= b.bad;
}

__device__ __forceinline__ ArgmaxValue warp_argmax(ArgmaxValue a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        merge_argmax(a, {__shfl_xor(a.v, o, kWave), __shfl_xor(a.i, o, kWave), __shfl_xor(a.bad, o, kWave)});
    return a;
}

// Only thread zero needs the result. One wave reduces the eight candidates from the CTA.
__device__ __forceinline__ ArgmaxValue block_argmax(ArgmaxValue a, ArgmaxValue* waves) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    a = warp_argmax(a);
    if (lane == 0) waves[wid] = a;
    __syncthreads();
    if (wid == 0) a = warp_argmax(lane < 8 ? waves[lane] : kEmptyArgmax);
    return a;
}

__global__ __launch_bounds__(256) void k_argmax(const float* __restrict__ x, int n, ArgmaxScratch* sc, int* out,
                                             CompactArgmax* compact) {
    __shared__ ArgmaxValue waves[8];
    __shared__ bool last;
    const int t = threadIdx.x;
    x += (size_t)blockIdx.y * n;
    sc += blockIdx.y;
    out += 2 * blockIdx.y;
    const int chunk = (n + gridDim.x - 1) / gridDim.x;
    const int lo = blockIdx.x * chunk, hi = min(n, lo + chunk);
    ArgmaxValue best = kEmptyArgmax;
    for (int k = lo + t; k < hi; k += 256) {
        const float v = x[k];
        merge_argmax(best, {v, k, !isfinite(v)});
    }
    best = block_argmax(best, waves);
    if (t == 0) {
        sc->v[blockIdx.x] = best.v;
        sc->i[blockIdx.x] = best.i;
        sc->bad[blockIdx.x] = best.bad;
        __threadfence();
        last = atomicAdd(&sc->counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    best = {__builtin_nontemporal_load(&sc->v[t]), __builtin_nontemporal_load(&sc->i[t]),
            __builtin_nontemporal_load(&sc->bad[t])}; // 256 blocks match the 256 threads.
    best = block_argmax(best, waves);
    if (t == 0) {
        out[0] = best.i;
        out[1] = best.bad;
        if (compact && blockIdx.y == 0) *compact = {best.v, 0, best.bad, 0, 0};
        sc->counter = 0u;
        __threadfence_system();
    }
}
} // namespace

// ---------------------------------------------------------------------------------------------------------------
void launch_qkv(hipStream_t s, Q4Projection q, Q4Projection k, Q4Projection v, const block_q8_1* x, int M, int E) {
    const dim3 grid((q.rows + k.rows + v.rows) / 8), block(256);
    switch (M) {
        case 1: k_qkv<1><<<grid, block, 0, s>>>(q, k, v, x, E); break;
        case 2: k_qkv<2><<<grid, block, 0, s>>>(q, k, v, x, E); break;
        case 3: k_qkv<3><<<grid, block, 0, s>>>(q, k, v, x, E); break;
        case 4: k_qkv<4><<<grid, block, 0, s>>>(q, k, v, x, E); break;
    }
}

void launch_moe_prep(hipStream_t s, float* x, const float* proj, const float* post_attn, const float* ffn_norm,
                     const float* pre2_w, const float* router_scale, block_q8_1* q8f, block_q8_1* q8p, float* rin,
                     float* pre2, int M, int E, float eps) {
    if (M <= 0) return;
    if (E != 11 * 256) return; // validated at load (hidden 2816)
    k_moe_prep<11><<<dim3(M), dim3(256), 0, s>>>(x, proj, post_attn, ffn_norm, pre2_w, router_scale, q8f, q8p, rin,
                                                 pre2, E, eps);
}

void launch_router_topk(hipStream_t s, const float* rin, const float* Wr, const float* down_scale, float* logits,
                        int* ids, float* wts, unsigned* counter, const int* table, DecodeGroups* groups,
                        int M, int E, int n_expert, int top_k) {
    if (M <= 0) return;
    // Four waves per CTA spread the small decode projection over twice as many CUs.
    const dim3 decode_grid((n_expert + 3) / 4), decode_block(128), block(256);
#define ROUTER_ROWS(rows) \
    k_router_decode<rows><<<decode_grid, decode_block, 0, s>>>(rin, Wr, down_scale, logits, ids, wts, counter, \
                                                             table, groups, E, n_expert, top_k)
    switch (M) {
        case 1: ROUTER_ROWS(1); return;
        case 2: ROUTER_ROWS(2); return;
        case 3: ROUTER_ROWS(3); return;
        case 4: ROUTER_ROWS(4); return;
        default: break;
    }
#undef ROUTER_ROWS
    k_router_tiled<<<dim3((M + 15) / 16), block, 0, s>>>(rin, Wr, logits, M, E, n_expert);
    k_topk<<<dim3((M + 7) / 8), block, 0, s>>>(logits, down_scale, ids, wts, M, n_expert, top_k);
}

void launch_expert_gate_up(hipStream_t s, const void* gate_up, const int* table, const int* ids,
                           const block_q8_1* x_q8, block_q8_1* act, int M, int E, int EF, int top_k,
                           std::size_t slot_blocks) {
    if (M <= 0) return;
    k_expert_gate_up<<<dim3(EF / 32, top_k, M), dim3(256), 0, s>>>((const block_q4_0*)gate_up, table, ids, x_q8, act,
                                                                    E, EF, top_k, slot_blocks);
}

void launch_expert_down_sum(hipStream_t s, const void* down, const int* table, const int* ids, const float* wts,
                            const block_q8_1* act, float* out, int M, int E, int EF, int top_k,
                            std::size_t slot_blocks) {
    if (M <= 0) return;
    k_expert_down_sum<<<dim3((E + 7) / 8, M), dim3(256), 0, s>>>((const block_q4_0*)down, table, ids, wts, act, out,
                                                                 E, EF, top_k, slot_blocks);
}

void launch_grouped_experts(hipStream_t s, const void* gate_up, const void* down, const int* table, const int* ids,
                            const float* wts, const DecodeGroups* groups, const block_q8_1* x_q8, block_q8_1* act,
                            float* out, int M, int E, std::size_t gate_up_slot_blocks, std::size_t down_slot_blocks) {
    k_grouped_gate_up<<<dim3(kExpertFf / kQK, M * kDecodeTopK), dim3(256), 0, s>>>(
        static_cast<const block_q4_0*>(gate_up), groups, x_q8, act, E, gate_up_slot_blocks);
    const dim3 grid(E / kDownWaves), block(kDownWaves * kWave);
    const auto* w = static_cast<const block_q4_0*>(down);
    switch (M) {
        case 2:
            k_grouped_down_sum<2><<<grid, block, 0, s>>>(w, table, ids, wts, groups, act, out, E, down_slot_blocks);
            break;
        case 3:
            k_grouped_down_sum<3><<<grid, block, 0, s>>>(w, table, ids, wts, groups, act, out, E, down_slot_blocks);
            break;
        case 4:
            k_grouped_down_sum<4><<<grid, block, 0, s>>>(w, table, ids, wts, groups, act, out, E, down_slot_blocks);
            break;
    }
}

void launch_route_build(hipStream_t s, const int* ids, const int* table, int M, int n_expert, int top_k,
                        int* perm, int* tiles, int* n_tiles, int max_tiles) {
    k_route_build<<<dim3(1), dim3(1024), 0, s>>>(ids, table, M, n_expert, top_k, perm, tiles, n_tiles, max_tiles);
}

void launch_moe_gemm(hipStream_t s, const void* W, const int* table, const int* tiles, const int* n_tiles,
                     int max_tiles, const int* perm, const block_q8_1* X, int x_div, float* Y,
                     const float* row_scale, int N, int K, std::size_t slot_blocks) {
    if (max_tiles <= 0) return;
    k_moe_gemm<<<dim3((N + 63) / 64, max_tiles), dim3(128), 0, s>>>((const block_q4_0*)W, table, tiles, n_tiles, perm,
                                                                    X, x_div, Y, row_scale, N, K, slot_blocks);
}

void launch_moe_geglu(hipStream_t s, const float* H, const int* ids, const int* table, block_q8_1* act,
                      int slots, int EF) {
    if (slots <= 0) return;
    k_moe_geglu<<<dim3((EF / 32 + 7) / 8, slots), dim3(256), 0, s>>>(H, ids, table, act, EF);
}

void launch_combine(hipStream_t s, float* x, const float* mlp, const float* moe_rows, int rows_per_token,
                    const int* ids, const int* table, const float* extra, const float* post1, const float* post2,
                    const float* post, const float* out_scale, const float* next_w, block_q8_1* q8_out,
                    float* f32_out, int M, int E, float eps) {
    if (M <= 0 || E != 11 * 256) return;
    k_combine<11><<<dim3(M), dim3(256), 0, s>>>(x, mlp, moe_rows, rows_per_token, ids, table, extra, post1, post2,
                                                post, out_scale, next_w, q8_out, f32_out, E, eps);
}

std::size_t moe_step_bytes() { return sizeof(MoeParts); }
void launch_moe_step(hipStream_t s, const MoeStep& step, void* parts, int M, int F, float eps) {
    constexpr int kE = 2816, kGate = kExpertFf / kQK;
    auto* at = static_cast<MoeParts*>(parts);
    const dim3 block(256), rows(2 * M + 32 + F / 32 + kE / 8 + M * kDecodeTopK * kGate + kE / 8);
    switch (M) {
        case 1: k_moe_step<<<dim3(2 + 32 + F / 32 + kE / 8 + kDecodeTopK * kGate + kE / 16), block, 0, s>>>(step, at, F, eps); break;
        case 2: k_moe_rows<2><<<rows, block, 0, s>>>(step, at, F, eps); break;
        case 3: k_moe_rows<3><<<rows, block, 0, s>>>(step, at, F, eps); break;
        case 4: k_moe_rows<4><<<rows, block, 0, s>>>(step, at, F, eps); break;
    }
}

void launch_argmax(hipStream_t s, const float* x, int M, int n, void* scratch, int* out, CompactArgmax* compact) {
    k_argmax<<<dim3(256, M), dim3(256), 0, s>>>(x, n, static_cast<ArgmaxScratch*>(scratch), out, compact);
}

} // namespace g4moe::gpu
