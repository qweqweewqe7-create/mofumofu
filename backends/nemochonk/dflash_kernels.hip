// Kernels of the NemoChonk DFlash-2 drafter (dflash_kernels.hpp). Compiled without -ffast-math: RoPE needs exact angles at
// long positions and the attention masks rely on -INFINITY.
#include "dflash_kernels.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>

namespace nc::df2 {
namespace {

__device__ __forceinline__ float wave_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}
// Sum over the 8 waves of a 256-thread workgroup, returned to every lane.
__device__ __forceinline__ float group_sum(float v, float* lds) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    v = wave_sum(v);
    __syncthreads();
    if (!lane) lds[wave] = v;
    __syncthreads();
    v = 0;
    for (int i = 0; i < 8; ++i) v += lds[i];
    return v;
}
// N values a lane, summed over the wave at one shuffle a value: lane i ends up with sum number i % N (N a power of two <= 32).
template <int N>
__device__ __forceinline__ float sum_each(float (&v)[N]) {
    const int lane = threadIdx.x & 31;
    int bit = 1, n = N;
    for (; n > 1; n /= 2, bit *= 2)
        for (int i = 0; i < n / 2; ++i) {
            const float even = v[2 * i], odd = v[2 * i + 1];
            const float keep = lane & bit ? odd : even, give = lane & bit ? even : odd;
            v[i] = keep + __shfl_xor(give, bit, 32);
        }
    for (; bit < 32; bit *= 2) v[0] += __shfl_xor(v[0], bit, 32);
    return v[0];
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }

// One wave turns its 32 values into an activation block.
__device__ __forceinline__ void store_act(float v, Act& out) {
    const int lane = threadIdx.x & 31;
    const float d = wave_max(fabsf(v)) / 127.0f;
    const int q = d > 0 ? max(-127, min(127, __float2int_rn(v / d))) : 0;
    out.qs[lane] = int8_t(q);
    const float sum = wave_sum(float(q));
    if (!lane) {
        out.d = d;
        out.s = d * sum;
    }
}

__device__ __forceinline__ void put(uint16_t* p, size_t i, float v) { reinterpret_cast<__half*>(p)[i] = __float2half(v); }
__device__ __forceinline__ float get(const uint16_t* p, size_t i) { return __half2float(reinterpret_cast<const __half*>(p)[i]); }

typedef _Float16 Half8v __attribute__((ext_vector_type(8)));
typedef float Float8v __attribute__((ext_vector_type(8)));

constexpr int groups(int n, int each) { return (n + each - 1) / each; }

void check(const char* what) {
    if (const auto e = hipGetLastError(); e != hipSuccess)
        throw std::runtime_error(std::string("NemoChonk DFlash-2 ") + what + ": " + hipGetErrorString(e));
}

// ---- Block input --------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_df2_embed_block(const uint16_t* __restrict__ anchor, const float* __restrict__ mask,
                                                       float* __restrict__ x, Df2StepArgs* step, Df2StepArgs args) {
    const int b = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (step && b == 0 && blockIdx.x == 0 && threadIdx.x == 0) *step = args;
    if (i >= kHidden) return;
    x[size_t(b) * kHidden + i] = b == 0 ? __uint_as_float(uint32_t(anchor[i]) << 16) : mask[i];
}

// ---- Q/K norms, RoPE, K/V store ------------------------------------------------------------------------------------------
// One wave a (row, head): four values a lane, 32 apart, so a lane holds both values of each NEOX pair (i, i + 64).
__global__ __launch_bounds__(256) void k_df2_store(Df2Norms norms, const float* __restrict__ y, int ystride, uint16_t* __restrict__ q,
                                                 uint16_t* __restrict__ kc, uint16_t* __restrict__ vc, int cap, int stride, int pos,
                                                 const Df2StepArgs* step, int own, int rope, int M, int heads, float eps) {
    const int id = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, all = heads + 2 * kKvHeads;
    const int m = id / all, h = id % all;
    if (m >= M) return;
    if (step) pos = step->pos;
    const int cell = own ? cap + m : (pos + m) % cap;
    const float* from = y + size_t(m) * ystride + size_t(h) * kHeadDim + lane;
    float value[4], sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) value[i] = from[32 * i], sum = fmaf(value[i], value[i], sum);
    if (h >= heads + kKvHeads) {
        const size_t at = (size_t(h - heads - kKvHeads) * (stride / 8) + cell / 8) * kHeadDim;
#pragma unroll
        for (int i = 0; i < 4; ++i) put(vc, (at + 32 * i + lane) * 8 + cell % 8, value[i]);
        return;
    }
    const float* w = h < heads ? norms.q : norms.k;
    const float scale = 1.0f / sqrtf(wave_sum(sum) / float(kHeadDim) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) value[i] *= scale * w[32 * i + lane];
    if (rope) {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const double angle = double(pos + m) * norms.freqs[32 * i + lane];
            const double r = angle - kTwoPi * floor(angle / kTwoPi);
            float s, c;
            sincosf(float(r), &s, &c);
            const float a = value[i], b = value[i + 2];
            value[i] = a * c - b * s;
            value[i + 2] = b * c + a * s;
        }
    }
    uint16_t* to = h < heads ? q + (size_t(m) * heads + h) * kHeadDim : kc + (size_t(h - heads) * stride + cell) * kHeadDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) put(to, 32 * i + lane, value[i]);
}

// ---- Block attention (3:1 GQA) -------------------------------------------------------------------------------------------
// Grid (parts, groups_per_kv, 8 kv heads), one wave each. The wave takes 16 queries of its kv head: query = group * 16 + line,
// row = query / 3, head = kv * 3 + query % 3. The last group of an odd block has queries past B * 3: they compute row 0's
// (all lanes stay in the WMMA) and the join never reads them. Tiles t < active hold ring cells t * 16 .., tile `active` the
// block itself (non-causal: every row sees all B own cells). Scores come out of the WMMA with a query a lane and eight cells
// in registers, which is how the product with the values takes them.
constexpr int kPartStride = kHeadDim + 2;
__global__ __launch_bounds__(32) void k_df2_attn_read(const uint16_t* __restrict__ keys, const uint16_t* __restrict__ values,
                                                    const uint16_t* __restrict__ q, float* __restrict__ part, int cap, int stride,
                                                    int B, int full, int window, const Df2StepArgs* __restrict__ step) {
    const int lane = threadIdx.x, line = lane & 15, half = lane >> 4, kv = blockIdx.z;
    const int pos = step->pos, lo = full ? step->full_lo : step->swa_lo;
    const int query = blockIdx.y * kAttnGroup + line;
    const int safe_q = query < B * kGqa ? query : 0;
    const int row = safe_q / kGqa;
    const auto* k = reinterpret_cast<const uint4*>(keys + size_t(kv) * stride * kHeadDim);
    const auto* v = reinterpret_cast<const uint4*>(values + size_t(kv) * stride * kHeadDim);
    const auto* own = reinterpret_cast<const uint4*>(q + (size_t(row) * kHeads + kv * kGqa + safe_q % kGqa) * kHeadDim) + half;
    Half8v mine[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) mine[i] = __builtin_bit_cast(Half8v, own[2 * i]);
    Float8v y[8];
#pragma unroll
    for (auto& f : y) f = Float8v(0.0f);
    float top = -INFINITY, total = 0;
    const int active = (min(pos, cap) + kAttnTile - 1) / kAttnTile; // ring tiles with context in them
    // Lowest key position a query of this row sees. SWA (HF Qwen3): keys t >= p + b - window + 1.
    const int least = full ? max(lo, 0) : max(max(lo, 0), pos + row - window + 1);
    const int first_tile = int(blockIdx.x) * kAttnTilesEach;
    const int last_tile = min(active, first_tile + kAttnTilesEach - 1);
    for (int t = first_tile; t <= last_tile; ++t) {
        const bool last = t == active;
        const int first = last ? cap : t * kAttnTile;
        uint4 cell[8], value[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) cell[i] = k[size_t(first + line) * 16 + 2 * i + half];
#pragma unroll
        for (int i = 0; i < 8; ++i) value[i] = v[size_t(first / 8 + half) * kHeadDim + i * 16 + line];
        Float8v s(0.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(Half8v, cell[i]), mine[i], s);
        float score[8], most = -INFINITY;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int c = first + half * 8 + l;
            bool seen;
            if (last) {
                seen = c < cap + B;
            } else {
                int back = (pos - 1 - c) % cap; // position pos - 1 - back is the newest one in cell c
                if (back < 0) back += cap;
                seen = pos - 1 - back >= least;
            }
            score[l] = seen ? s[l] * 0.08838834764831845f : -INFINITY;
            most = fmaxf(most, score[l]);
        }
        most = fmaxf(most, __shfl_xor(most, 16, 32));
        const float next = fmaxf(top, most);
        if (__ballot(next > top)) {
            const float shrink = top > -INFINITY ? __expf(top - next) : 0.0f;
            total *= shrink;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float f = __shfl(shrink, half * 8 + l, 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) y[i][l] *= f;
            }
            top = next;
        }
        Half8v p;
        float added = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float w = score[l] > -INFINITY ? __expf(score[l] - top) : 0.0f;
            p[l] = _Float16(w);
            added += w;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p, __builtin_bit_cast(Half8v, value[i]), y[i]);
        total += added + __shfl_xor(added, 16, 32);
    }
    // A part past the active tiles leaves (y = 0, top = -inf, total = 0): the join gives it weight 0.
    float* to = part + ((size_t(kv) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * kAttnPart;
#pragma unroll
    for (int l = 0; l < 8; ++l)
#pragma unroll
        for (int i = 0; i < 8; ++i) to[(half * 8 + l) * kPartStride + i * 16 + line] = y[i][l];
    if (!half) {
        to[line * kPartStride + kHeadDim] = top;
        to[line * kPartStride + kHeadDim + 1] = total;
    }
}
// One wave a (row, query head); reads only the valid queries 0 .. B * 3 - 1 of each kv head.
__global__ __launch_bounds__(256) void k_df2_attn_join(const float* __restrict__ part, Act* __restrict__ out, int parts, int groups_per_kv,
                                                     int B) {
    const int id = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int m = id / kHeads, h = id % kHeads;
    if (m >= B) return;
    const int query = m * kGqa + h % kGqa, kv = h / kGqa;
    const auto at = [&](int p) {
        return part + ((size_t(kv) * groups_per_kv + query / kAttnGroup) * parts + p) * kAttnPart + (query % kAttnGroup) * kPartStride;
    };
    float top = -INFINITY, y[4] = {}, total = 0;
    for (int p = 0; p < parts; ++p) top = fmaxf(top, at(p)[kHeadDim]);
    for (int p = 0; p < parts; ++p) {
        const float* from = at(p);
        const float t = from[kHeadDim];
        const float w = t > -INFINITY ? __expf(t - top) : 0.0f;
        total = fmaf(w, from[kHeadDim + 1], total);
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = fmaf(w, from[32 * i + lane], y[i]);
    }
    const float inv = total > 0 ? 1.0f / total : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) store_act(y[i] * inv, out[(size_t(m) * kHeads + h) * 4 + i]);
}

// ---- 4-tap dynamic causal convolution, norms, gate -------------------------------------------------------------------------
// Value i of row b after convolution `side`: sum over taps t <= b of (base[side][t][i] + dyn[b][side][t][i / 16]) * v[b - t][i].
__device__ __forceinline__ float convolved(const float* v, const float* dyn, const float* base, int side, int b, int i) {
    float sum = 0;
#pragma unroll
    for (int t = 0; t < kConvTaps; ++t)
        if (t <= b)
            sum = fmaf(base[(side * kConvTaps + t) * kHidden + i] +
                           dyn[(size_t(b) * 2 * kConvTaps + side * kConvTaps + t) * kConvGroups + i / kConvGroup],
                       v[size_t(b - t) * kHidden + i], sum);
    return sum;
}
__global__ __launch_bounds__(256) void k_df2_conv0(const float* __restrict__ n, const float* __restrict__ dyn, const float* __restrict__ base,
                                                 Act* __restrict__ out) {
    const int b = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    store_act(convolved(n, dyn, base, 0, b, i), out[(size_t(b) * kHidden + i) / 32]);
}
__global__ __launch_bounds__(256) void k_df2_next(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ dyn,
                                                const float* __restrict__ base, const float* __restrict__ w, float* __restrict__ n,
                                                Act* __restrict__ q, float eps) {
    __shared__ float lds[8];
    const int b = blockIdx.x;
    const size_t at = size_t(b) * kHidden;
    float sum = 0;
    for (int i = threadIdx.x; i < kHidden; i += 256) {
        float v = x[at + i];
        if (y) x[at + i] = v += convolved(y, dyn, base, 1, b, i);
        sum = fmaf(v, v, sum);
    }
    const float scale = 1.0f / sqrtf(group_sum(sum, lds) / float(kHidden) + eps);
    for (int i = threadIdx.x; i < kHidden; i += 256) {
        const float v = x[at + i] * scale * w[i];
        if (n) n[at + i] = v;
        store_act(v, q[(at + i) / 32]);
    }
}
__global__ __launch_bounds__(256) void k_df2_gate(const float* __restrict__ y, Act* __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float* row = y + size_t(blockIdx.y) * 2 * kFF;
    store_act(silu(row[i]) * row[kFF + i], out[(size_t(blockIdx.y) * kFF + i) / 32]);
}
__global__ __launch_bounds__(256) void k_df2_quantize_taps(const uint16_t* __restrict__ taps, Act* __restrict__ out) {
    const size_t at = size_t(blockIdx.y) * kTapWidth + blockIdx.x * 256 + threadIdx.x;
    store_act(get(taps, at), out[at / 32]);
}

// ---- Candidate selector --------------------------------------------------------------------------------------------------
// Orders by value, then by the smaller index. 0 never belongs to a real (value, index).
__device__ __forceinline__ uint64_t rank_key(float v, uint32_t index) {
    const uint32_t b = __float_as_uint(v);
    const uint32_t up = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return uint64_t(up) << 32 | (0xffffffffu - index);
}
__device__ __forceinline__ uint32_t key_index(uint64_t key) { return 0xffffffffu - uint32_t(key); }
// Largest key over the workgroup (256 threads), returned to every lane.
__device__ __forceinline__ uint64_t group_max64(uint64_t v, uint64_t* lds) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int o = 16; o; o >>= 1) {
        const uint64_t other = __shfl_xor(v, o, 32);
        v = other > v ? other : v;
    }
    __syncthreads();
    if (!lane) lds[wave] = v;
    __syncthreads();
    v = lds[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) v = lds[i] > v ? lds[i] : v;
    return v;
}

// Largest logit of each run of 256, one wave a run; NaN when any logit of the run is not finite (fmaxf would drop a NaN).
__global__ __launch_bounds__(256) void k_df2_runs(const float* __restrict__ logits, float* __restrict__ scratch, int stride, int n) {
    const int run = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (run * 256 >= n) return;
    const float* row = logits + size_t(blockIdx.y) * n;
    float most = -INFINITY;
    bool finite = true;
    for (int i = run * 256 + lane; i < min(n, run * 256 + 256); i += 32) {
        const float v = row[i];
        finite = finite && isfinite(v);
        most = fmaxf(most, v);
    }
    most = wave_max(most);
    const bool bad = __ballot(!finite) != 0;
    if (!lane) scratch[size_t(blockIdx.y) * stride + run] = bad ? __int_as_float(0x7fc00000) : most;
}
// The 32 best tokens of a row lie in the 32 runs with the largest maxima. Pass 1 picks those runs (four a thread), pass 2 the
// tokens among their 32 x 256 logits (one of each run a thread): 32 turns of a workgroup maximum over 64-bit keys each.
constexpr int kRunsEach = 4; // runs <= 1024: vocabularies up to 262144
__global__ __launch_bounds__(256) void k_df2_best32(const float* __restrict__ logits, float* __restrict__ scratch, int stride, int n) {
    __shared__ uint64_t lds[8];
    __shared__ int chosen[kSelTop];
    const int runs = (n + 255) / 256, tid = threadIdx.x;
    float* most = scratch + size_t(blockIdx.x) * stride;
    const float* row = logits + size_t(blockIdx.x) * n;
    uint64_t runs_key[kRunsEach];
    int bad = 0;
#pragma unroll
    for (int i = 0; i < kRunsEach; ++i) {
        const int at = i * 256 + tid;
        const float m = at < runs ? most[at] : 0.0f;
        bad |= isnan(m);
        runs_key[i] = at < runs ? rank_key(m, uint32_t(at)) : 0;
    }
    // The row's not-finite flag for the walk (a NaN run maximum marks a run with a NaN or infinite logit).
    bad = __syncthreads_or(bad);
    if (!tid) most[runs + 2 * kSelTop] = __int_as_float(bad ? 1 : 0);
    for (int turn = 0; turn < kSelTop; ++turn) {
        uint64_t best = 0;
#pragma unroll
        for (int i = 0; i < kRunsEach; ++i) best = runs_key[i] > best ? runs_key[i] : best;
        best = group_max64(best, lds);
#pragma unroll
        for (int i = 0; i < kRunsEach; ++i) runs_key[i] = runs_key[i] == best ? 0 : runs_key[i];
        if (!tid) chosen[turn] = best ? int(key_index(best)) : -1;
    }
    __syncthreads();
    uint64_t mine[kSelTop];
#pragma unroll
    for (int j = 0; j < kSelTop; ++j) {
        const int run = chosen[j], at = run * 256 + tid;
        mine[j] = run >= 0 && at < n ? rank_key(row[at], uint32_t(at)) : 0;
    }
    float* found = most + runs;
    for (int turn = 0; turn < kSelTop; ++turn) {
        uint64_t best = 0;
#pragma unroll
        for (int j = 0; j < kSelTop; ++j) best = mine[j] > best ? mine[j] : best;
        best = group_max64(best, lds);
#pragma unroll
        for (int j = 0; j < kSelTop; ++j) mine[j] = mine[j] == best ? 0 : mine[j];
        if (!tid) {
            const int token = best ? int(key_index(best)) : 0;
            found[turn] = __int_as_float(token);
            found[kSelTop + turn] = best ? row[token] : -INFINITY;
        }
    }
}
// One workgroup, a thread for each of the 256 selector dimensions; the rows go left to right because each follows the pick
// before it. Codebook rows come over PCIe from host memory: 33 rows of 272 B a draft row.
__global__ __launch_bounds__(256) void k_df2_walk32(const float* __restrict__ scratch, int stride, int runs, const float* __restrict__ gate,
                                                  Df2Codebooks cb, int selector, const Df2StepArgs* __restrict__ step, Pick* out, int rows) {
    __shared__ float lds[8][kSelTop];
    const int d = threadIdx.x, lane = d & 31, wave = d >> 5;
    const auto value = [&](const int8_t* q, const uint16_t* scales, int token) {
        return float(q[size_t(token) * kSelRank + d]) * get(scales, size_t(token) * (kSelRank / 32) + wave);
    };
    int before = step->anchor;
    for (int r = 0; r < rows; ++r) {
        const float* found = scratch + size_t(r) * stride + runs;
        bool bad = __float_as_int(found[2 * kSelTop]) != 0; // a logit of the row is not finite
        float score[kSelTop];
#pragma unroll
        for (int j = 0; j < kSelTop; ++j) score[j] = found[kSelTop + j];
        if (selector) {
            const float have = value(cb.pred_q, cb.pred_d, before) * gate[size_t(r) * kSelRank + d];
            float part[kSelTop];
#pragma unroll
            for (int j = 0; j < kSelTop; ++j) part[j] = have * value(cb.succ_q, cb.succ_d, __float_as_int(found[j]));
            const float mine = sum_each(part); // lane j: this wave's share of candidate j
            __syncthreads();
            lds[wave][lane] = mine;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < kSelTop; ++j)
#pragma unroll
                for (int w = 0; w < 8; ++w) score[j] += lds[w][j];
        }
        float top = -INFINITY, sum = 0;
        int best = 0;
#pragma unroll
        for (int j = 0; j < kSelTop; ++j) {
            bad = bad || !isfinite(score[j]);
            if (score[j] > top) top = score[j], best = j;
        }
#pragma unroll
        for (int j = 0; j < kSelTop; ++j) sum += __expf(score[j] - top);
        bad = bad || !isfinite(sum) || !(sum >= 1.0f);
        before = __float_as_int(found[best]);
        if (!d) out[r] = {before, bad ? 1 : 0, 1.0f / sum};
    }
}

} // namespace

void launch_df2_embed_block(hipStream_t s, const std::uint16_t* anchor_bf16, const float* mask_row, float* x, int B, Df2StepArgs* step,
                            Df2StepArgs args) {
    k_df2_embed_block<<<dim3(groups(kHidden, 256), B), dim3(256), 0, s>>>(anchor_bf16, mask_row, x, step, args);
    check("block input");
}

void launch_df2_store(hipStream_t s, const Df2Norms& norms, const float* y, int ystride, std::uint16_t* q, const Df2Cache& cache, int pos,
                      const Df2StepArgs* step, bool own, bool rope, int M, int heads, float eps) {
    if (M <= 0) return;
    if (own && M > kOwnCells) throw std::invalid_argument("NemoChonk DFlash-2 block exceeds its own cells");
    // Ring rows of one launch must hit distinct cells: more than cap rows would race on (pos + m) % cap (flush_rows()).
    if (!own && M > cache.cap) throw std::invalid_argument("NemoChonk DFlash-2 store has more rows than ring cells");
    if (!cache.cap || cache.cap % 16 || cache.stride != cache.cap + kOwnCells)
        throw std::invalid_argument("NemoChonk DFlash-2 cache shape");
    k_df2_store<<<dim3(groups(M * (heads + 2 * kKvHeads), 8)), dim3(256), 0, s>>>(norms, y, ystride, q, cache.k, cache.v, cache.cap,
                                                                                 cache.stride, pos, step, own, rope, M, heads, eps);
    check("keys and values");
}

void launch_df2_attn(hipStream_t s, const Df2Cache& cache, const std::uint16_t* q, float* scratch, Act* out, int B, int parts, bool full,
                     int window, const Df2StepArgs* step) {
    if (B < kBlockMin || B > kBlockMax || parts < attn_parts(std::uint32_t(cache.cap)) || !step)
        throw std::invalid_argument("NemoChonk DFlash-2 attention shape");
    const int gpk = attn_groups_per_kv(B);
    k_df2_attn_read<<<dim3(parts, gpk, kKvHeads), dim3(32), 0, s>>>(cache.k, cache.v, q, scratch, cache.cap, cache.stride, B,
                                                                     full ? 1 : 0, window, step);
    k_df2_attn_join<<<dim3(groups(B * kHeads, 8)), dim3(256), 0, s>>>(scratch, out, parts, gpk, B);
    check("attention");
}

void launch_df2_conv0(hipStream_t s, const float* n, const float* dyn, const float* base, Act* out, int B) {
    k_df2_conv0<<<dim3(kHidden / 256, B), dim3(256), 0, s>>>(n, dyn, base, out);
    check("convolution");
}

void launch_df2_next(hipStream_t s, float* x, const float* y, const float* dyn, const float* base, const float* w, float* n, Act* q, int B,
                     float eps) {
    k_df2_next<<<dim3(B), dim3(256), 0, s>>>(x, y, dyn, base, w, n, q, eps);
    check("norm");
}

void launch_df2_gate(hipStream_t s, const float* y, Act* out, int B) {
    k_df2_gate<<<dim3(kFF / 256, B), dim3(256), 0, s>>>(y, out);
    check("gate");
}

void launch_df2_quantize_taps(hipStream_t s, const std::uint16_t* taps, Act* out, int M) {
    if (M <= 0) return;
    k_df2_quantize_taps<<<dim3(kTapWidth / 256, M), dim3(256), 0, s>>>(taps, out);
    check("tap quantization");
}

void launch_df2_select(hipStream_t s, const float* logits, float* scratch, const float* gate, const Df2Codebooks& cb, bool selector,
                       const Df2StepArgs* step, Pick* out, int rows, int vocab) {
    const int runs = groups(vocab, 256);
    if (rows < 1 || runs > kRunsEach * 256 || runs < kSelTop || !step) throw std::invalid_argument("NemoChonk DFlash-2 selector shape");
    const int stride = int(choice_stride(std::size_t(vocab)));
    k_df2_runs<<<dim3(groups(runs, 8), rows), dim3(256), 0, s>>>(logits, scratch, stride, vocab);
    k_df2_best32<<<dim3(rows), dim3(256), 0, s>>>(logits, scratch, stride, vocab);
    k_df2_walk32<<<dim3(1), dim3(256), 0, s>>>(scratch, stride, runs, gate, cb, selector ? 1 : 0, step, out, rows);
    check("selector");
}

// ---- Loading (host) ---------------------------------------------------------------------------------------------------
namespace {

// Runs body(i) for i in 0 .. count - 1 on up to `threads` threads; the first exception wins.
void parallel_for(std::size_t count, unsigned threads, const std::function<void(std::size_t)>& body) {
    threads = std::max(1u, std::min<unsigned>(threads, unsigned(std::min<std::size_t>(count, 64))));
    std::atomic<std::size_t> next{0};
    std::exception_ptr error;
    std::atomic<bool> failed{false};
    const auto run = [&] {
        try {
            for (std::size_t i; !failed.load(std::memory_order_relaxed) && (i = next.fetch_add(1)) < count;) body(i);
        } catch (...) {
            if (!failed.exchange(true)) error = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    // Joins every started worker on any exit: a joinable std::thread destroyed by an unwinding exception would terminate.
    struct JoinAll {
        std::vector<std::thread>& pool;
        ~JoinAll() {
            for (auto& t : pool)
                if (t.joinable()) t.join();
        }
    } join_all{pool};
    try {
        pool.reserve(threads - 1);
        for (unsigned t = 1; t < threads; ++t) pool.emplace_back(run);
    } catch (...) {
        failed.store(true); // the started workers stop after their current item
        throw;
    }
    run();
    for (auto& t : pool) t.join();
    if (error) std::rethrow_exception(error);
}

struct MatrixJob {
    const std::uint16_t* src;
    std::size_t rows, k;
    rdna4::kernels::QType type;
    std::uint8_t* dst;
};

void to_f32(const std::uint16_t* src, std::size_t n, std::uint8_t* dst) {
    auto* out = reinterpret_cast<float*>(dst);
    for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
}

} // namespace

std::vector<std::uint8_t> build_df2_weights(const DflashWeights& w, const DflashConfig& c, const DflashLayout& L, DraftQuant quant,
                                            const std::uint16_t* output_bf16, const std::uint16_t* mask_bf16, unsigned threads) {
    if (!mask_bf16) throw std::invalid_argument("NemoChonk DFlash-2 needs the mask token's embedding row");
    if (L.head && !output_bf16) throw std::invalid_argument("NemoChonk DFlash-2 Q4_0 head needs the target's output.weight");
    std::vector<std::uint8_t> out(L.weight_bytes);
    std::uint8_t* base = out.data();
    const auto type = qtype(quant);
    const std::size_t E = kHidden, rb = rdna4::kernels::row_bytes(type, std::int64_t(E));
    std::vector<MatrixJob> jobs;
    const auto matrix = [&](const std::string& name, std::size_t rows, std::size_t k, rdna4::kernels::QType t, std::uint8_t* dst) {
        if (w.elements(name) != rows * k) throw std::invalid_argument("NemoChonk DFlash-2 weights: " + name + " has the wrong size");
        jobs.push_back({w.bf16(name), rows, k, t, dst});
    };
    matrix("fc.weight", E, kTapWidth, type, base + L.fc);
    for (int l = 0; l < kLayers; ++l) {
        const auto& y = L.layers[l];
        const std::string p = "layers." + std::to_string(l) + ".";
        matrix(p + "self_attn.q_proj.weight", kQRows, E, type, base + y.qkv);
        matrix(p + "self_attn.k_proj.weight", kKvRows / 2, E, type, base + y.qkv + kQRows * rb);
        matrix(p + "self_attn.v_proj.weight", kKvRows / 2, E, type, base + y.qkv + (kQRows + kKvRows / 2) * rb);
        matrix(p + "self_attn.o_proj.weight", E, kQRows, type, base + y.o);
        matrix(p + "mlp.gate_proj.weight", kFF, E, type, base + y.gate_up);
        matrix(p + "mlp.up_proj.weight", kFF, E, type, base + y.gate_up + std::size_t(kFF) * rb);
        matrix(p + "mlp.down_proj.weight", E, kFF, type, base + y.down);
        matrix(p + "attention_conv.kernel_projection.weight", kMix, E, type, base + y.attn_mix);
        matrix(p + "mlp_conv.kernel_projection.weight", kMix, E, type, base + y.mlp_mix);
    }
    matrix("candidate_selector.hidden_projection.weight", kSelRank, E, rdna4::kernels::QType::Q8_0, base + L.selector);
    if (L.head) jobs.push_back({output_bf16, L.vocab, E, rdna4::kernels::QType::Q4_0, base + L.head});

    // Chunks of 256 rows.
    struct Chunk { std::size_t job, first, rows; };
    std::vector<Chunk> chunks;
    for (std::size_t j = 0; j < jobs.size(); ++j)
        for (std::size_t r = 0; r < jobs[j].rows; r += 256) chunks.push_back({j, r, std::min<std::size_t>(256, jobs[j].rows - r)});
    parallel_for(chunks.size(), threads, [&](std::size_t i) {
        const auto& ch = chunks[i];
        const auto& job = jobs[ch.job];
        const std::size_t row_bytes = rdna4::kernels::row_bytes(job.type, std::int64_t(job.k));
        quantize_bf16_rows(job.type, job.src + ch.first * job.k, ch.rows, job.k, job.dst + ch.first * row_bytes);
    });

    const auto vector = [&](const std::string& name, std::size_t n, std::size_t at) {
        if (w.elements(name) != n) throw std::invalid_argument("NemoChonk DFlash-2 weights: " + name + " has the wrong size");
        to_f32(w.bf16(name), n, base + at);
    };
    for (int l = 0; l < kLayers; ++l) {
        const auto& y = L.layers[l];
        const std::string p = "layers." + std::to_string(l) + ".";
        vector(p + "input_layernorm.weight", E, y.in_norm);
        vector(p + "post_attention_layernorm.weight", E, y.post_norm);
        vector(p + "self_attn.q_norm.weight", kHeadDim, y.q_norm);
        vector(p + "self_attn.k_norm.weight", kHeadDim, y.k_norm);
        vector(p + "attention_conv.base_kernel", 2 * kConvTaps * E, y.attn_base);
        vector(p + "mlp_conv.base_kernel", 2 * kConvTaps * E, y.mlp_base);
    }
    vector("hidden_norm.weight", E, L.hidden_norm);
    vector("norm.weight", E, L.norm);
    auto* freqs = reinterpret_cast<double*>(base + L.freqs);
    for (int i = 0; i < kHeadDim / 2; ++i) freqs[i] = 1.0 / std::pow(c.rope_theta, double(2 * i) / double(kHeadDim));
    to_f32(mask_bf16, E, base + L.mask_row);
    return out;
}

void build_df2_codebooks(const DflashWeights& w, std::int8_t* pred_q, std::uint16_t* pred_d, std::int8_t* succ_q,
                         std::uint16_t* succ_d, std::size_t vocab, unsigned threads) {
    const std::uint16_t* pred = w.bf16("candidate_selector.predecessor_codebook");
    const std::uint16_t* succ = w.bf16("candidate_selector.successor_codebook");
    if (w.elements("candidate_selector.predecessor_codebook") != vocab * kSelRank ||
        w.elements("candidate_selector.successor_codebook") != vocab * kSelRank)
        throw std::invalid_argument("NemoChonk DFlash-2 codebooks do not match the vocabulary");
    constexpr std::size_t kRows = 4096;
    parallel_for((vocab + kRows - 1) / kRows * 2, threads, [&](std::size_t i) {
        const bool second = i & 1;
        const std::size_t first = (i / 2) * kRows, last = std::min(vocab, first + kRows);
        const std::uint16_t* src = second ? succ : pred;
        std::int8_t* q = second ? succ_q : pred_q;
        std::uint16_t* d = second ? succ_d : pred_d;
        float row[kSelRank];
        for (std::size_t r = first; r < last; ++r) {
            for (int j = 0; j < kSelRank; ++j) row[j] = bf16_to_f32(src[r * kSelRank + j]);
            quantize_codebook_row_q8(row, q + r * kSelRank, d + r * (kSelRank / 32));
        }
    });
}

} // namespace nc::df2
