// RDNA4 (gfx12) WMMA kernels for large prefill chunks.
//
// Dense projections: y[t][r] = scale * sum_c W[r][c] * x[t][c] for Q8_0, Q6_K and Q5_K weights.
// The quantized weight integers are exact in BF16. Activations are split into `Terms` BF16 parts
// (x = hi + lo [+ lo2]) so two terms keep ~16 significand bits. Each WMMA step covers 16 columns of
// one scale group; the group's FP32 partial sums are scaled per weight row and accumulated in FP32.
#include "gpu_kernels.hpp"
#include "hip_common.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace dsv41 {
namespace {

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));
using u16x8 = uint16_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t bf16_bits_rne(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Small integers (|q| <= 256) are exact in BF16: the top half of the FP32 bit pattern.
__device__ __forceinline__ uint16_t int_to_bf16_bits(int q) {
    return static_cast<uint16_t>(__float_as_uint(static_cast<float>(q)) >> 16);
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
    __half v;
    memcpy(&v, &h, 2);
    return __half2float(v);
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ bf16x8 as_bf16x8(u16x8 v) {
    bf16x8 r;
    memcpy(&r, &v, sizeof(r));
    return r;
}

template <GgmlType Type> struct WmmaFormat;
template <> struct WmmaFormat<GgmlType::Q8_0> { static constexpr int kGroup = 32; };
template <> struct WmmaFormat<GgmlType::Q6_K> { static constexpr int kGroup = 16; };
template <> struct WmmaFormat<GgmlType::Q5_K> { static constexpr int kGroup = 32; };

constexpr int kPad = 8;             // LDS row padding (bf16 elements)
constexpr int kWaveRows = 32;       // weight rows per wave (2 WMMA column tiles)
constexpr int kRowWaves = 4;
constexpr int kBlockRows = kRowWaves * kWaveRows;

// 8 consecutive quantized weights of row `row`, columns [k, k + 8) as BF16 bits.
template <GgmlType Type>
__device__ __forceinline__ u16x8 load_weights(const uint8_t* __restrict__ W, int rows, int cols, int row, int k) {
    u16x8 out;
    if constexpr (Type == GgmlType::Q8_0) {
        uint2 v = *reinterpret_cast<const uint2*>(W + static_cast<size_t>(row) * cols + k);
        const uint32_t w[2] = {v.x, v.y};
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = int_to_bf16_bits(static_cast<int8_t>(w[i / 4] >> (8 * (i % 4))));
    } else if constexpr (Type == GgmlType::Q6_K) {
        const int nb = cols / 256;
        const int b = k / 256, e = k % 256;
        const int n = e / 128, r = e % 128, j = r / 32, l = r % 32;
        const size_t bi = static_cast<size_t>(row) * nb + b;
        const uint2 lo = *reinterpret_cast<const uint2*>(W + bi * 128 + 64 * n + l + 32 * (j & 1));
        const uint2 hi = *reinterpret_cast<const uint2*>(W + static_cast<size_t>(rows) * nb * 128 + bi * 64 + 32 * n + l);
        const uint32_t ql[2] = {lo.x, lo.y}, qh[2] = {hi.x, hi.y};
        const int shift_l = (j >> 1) * 4, shift_h = 2 * j;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t a = (ql[i / 4] >> (8 * (i % 4) + shift_l)) & 15u;
            const uint32_t h = (qh[i / 4] >> (8 * (i % 4) + shift_h)) & 3u;
            out[i] = int_to_bf16_bits(static_cast<int>(a | (h << 4)) - 32);
        }
    } else {
        const int b = k / 256, e = k % 256;
        const int j = e / 64, high = (e % 64) / 32, l = e % 32;
        const uint8_t* block = W + (static_cast<size_t>(row) * (cols / 256) + b) * 176;
        const uint2 q = *reinterpret_cast<const uint2*>(block + 48 + 32 * j + l);
        const uint2 h = *reinterpret_cast<const uint2*>(block + 16 + l);
        const uint32_t qs[2] = {q.x, q.y}, qh[2] = {h.x, h.y};
        const int bit = 2 * j + high;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t nib = (qs[i / 4] >> (8 * (i % 4) + 4 * high)) & 15u;
            const uint32_t hb = (qh[i / 4] >> (8 * (i % 4) + bit)) & 1u;
            out[i] = int_to_bf16_bits(static_cast<int>(nib + 16 * hb));
        }
    }
    return out;
}

// Q6_K: the 8 weights of load_weights<Q6_K> from already loaded ql / qh words (same bit arithmetic).
__device__ __forceinline__ u16x8 q6_unpack8(uint2 lo, uint2 hi, int shift_l, int shift_h) {
    u16x8 out;
    const uint32_t ql[2] = {lo.x, lo.y}, qh[2] = {hi.x, hi.y};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t a = (ql[i / 4] >> (8 * (i % 4) + shift_l)) & 15u;
        const uint32_t h = (qh[i / 4] >> (8 * (i % 4) + shift_h)) & 3u;
        out[i] = int_to_bf16_bits(static_cast<int>(a | (h << 4)) - 32);
    }
    return out;
}

// Scale of the group starting at column k for row `row` (Q5_K also returns the min term).
template <GgmlType Type>
__device__ __forceinline__ float group_scale(const uint8_t* __restrict__ W, int rows, int cols, int row, int k,
                                             float& min_scale) {
    min_scale = 0.0f;
    if constexpr (Type == GgmlType::Q8_0) {
        const uint16_t* d = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(rows) * cols);
        return fp16_bits_to_f32(d[static_cast<size_t>(row) * (cols / 32) + k / 32]);
    } else if constexpr (Type == GgmlType::Q6_K) {
        const int nb = cols / 256;
        const size_t bi = static_cast<size_t>(row) * nb + k / 256;
        const int8_t sc = reinterpret_cast<const int8_t*>(W + static_cast<size_t>(rows) * nb * 192)[bi * 16 + (k % 256) / 16];
        const uint16_t d = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(rows) * nb * 208)[bi];
        return fp16_bits_to_f32(d) * static_cast<float>(sc);
    } else {
        const uint8_t* block = W + (static_cast<size_t>(row) * (cols / 256) + k / 256) * 176;
        uint16_t d, dmin;
        memcpy(&d, block, 2);
        memcpy(&dmin, block + 2, 2);
        int s, m;
        scale_min_k4((k % 256) / 32, block + 4, s, m);
        min_scale = fp16_bits_to_f32(dmin) * static_cast<float>(m);
        return fp16_bits_to_f32(d) * static_cast<float>(s);
    }
}

// Q6Fast (Q6_K, kChunk 64 or 128, DSV41_WIN_PF_Q6_UNPACK=1): a chunk lies in one 128-column half of one
// superblock, so the ql / qh words, the FP16 d and the scale row are loaded once per chunk and wave row
// tile (ql shared by j and j + 2, qh by all four j) instead of once per 16-column step. Same weights,
// scales and accumulation order as the default path (bit-identical).
template <GgmlType Type, int Terms, int kChunk, int kWaveTokens, int kTokenWaves, bool Q6Fast = false>
__global__ void __launch_bounds__(32 * kRowWaves * kTokenWaves)
k_wmma_project(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
               int n, int rows, int cols, int x_stride, int y_stride, int group_rows, float out_scale) {
    constexpr int kGroup = WmmaFormat<Type>::kGroup;
    constexpr int kSteps = kChunk / 16;
    constexpr int kBlockTokens = kTokenWaves * kWaveTokens;
    constexpr int kThreads = 32 * kRowWaves * kTokenWaves;
    constexpr int kTokenTiles = kWaveTokens / 16;
    static_assert(kChunk % kGroup == 0, "a chunk must hold whole scale groups");
    static_assert(kWaveTokens % 16 == 0, "tokens per wave must be whole WMMA tiles");
    static_assert((kBlockTokens * kChunk) % (4 * kThreads) == 0, "activation panel must split into float4 per thread");
    static_assert(Terms * kBlockTokens * (kChunk + kPad) * 2 <= 64 * 1024, "activation panel exceeds 64 KiB LDS");
    constexpr bool kQ6Fast = Q6Fast && Type == GgmlType::Q6_K && (kChunk == 64 || kChunk == 128);
    static_assert(!Q6Fast || kQ6Fast, "Q6Fast needs Q6_K with a 64- or 128-column chunk");
    __shared__ __align__(16) uint16_t xs[Terms][kBlockTokens][kChunk + kPad];
    __shared__ float xsum[Type == GgmlType::Q5_K ? kBlockTokens : 1][kChunk / 32];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int row0 = blockIdx.x * kBlockRows;
    const int tok0 = blockIdx.y * kBlockTokens;
    const int wave_row = row0 + (wave % kRowWaves) * kWaveRows;
    const int wave_tok = (wave / kRowWaves) * kWaveTokens;
    const float* xg = x + (group_rows ? static_cast<size_t>(row0 / group_rows) * cols : 0);

    f32x8 acc[2][kTokenTiles], tmp[2][kTokenTiles];
    #pragma unroll
    for (int a = 0; a < 2; ++a)
        #pragma unroll
        for (int b = 0; b < kTokenTiles; ++b) { acc[a][b] = f32x8{}; tmp[a][b] = f32x8{}; }

    const int lrow = lane & 15, khalf = (lane >> 4) * 8;
    bool row_ok[2];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) row_ok[nt] = wave_row + 16 * nt < rows;

    for (int c0 = 0; c0 < cols; c0 += kChunk) {
        // Stage this block's activation panel as BF16 terms.
        #pragma unroll
        for (int i = 0; i < kBlockTokens * kChunk / 4 / kThreads; ++i) {
            const int idx = tid + kThreads * i;
            const int t = idx / (kChunk / 4), c4 = idx % (kChunk / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok0 + t < n)
                v = *reinterpret_cast<const float4*>(xg + static_cast<size_t>(tok0 + t) * x_stride + c0 + 4 * c4);
            float r[4] = {v.x, v.y, v.z, v.w};
            uint16_t parts[Terms][4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float rest = r[e];
                #pragma unroll
                for (int p = 0; p < Terms; ++p) {
                    parts[p][e] = bf16_bits_rne(rest);
                    rest -= bf16_bits_to_f32(parts[p][e]);
                }
            }
            #pragma unroll
            for (int p = 0; p < Terms; ++p) {
                uint2 packed;
                packed.x = parts[p][0] | (static_cast<uint32_t>(parts[p][1]) << 16);
                packed.y = parts[p][2] | (static_cast<uint32_t>(parts[p][3]) << 16);
                *reinterpret_cast<uint2*>(&xs[p][t][4 * c4]) = packed;
            }
            if constexpr (Type == GgmlType::Q5_K) {
                float s = (r[0] + r[1]) + (r[2] + r[3]);
                s += __shfl_xor(s, 1, 32);
                s += __shfl_xor(s, 2, 32);
                s += __shfl_xor(s, 4, 32);
                if ((c4 & 7) == 0) xsum[t][c4 / 8] = s;
            }
        }
        __syncthreads();

        // Q6Fast: step s reads ql word (s & 1) | ((s >> 1) & 1) << 1 and qh word s & 1 (columns
        // l = 16 * (s & 1) + khalf of sub-block j = q6_j0 + s / 2; q6_j0 is 0 or 2, so j & 1 = (s / 2) & 1).
        [[maybe_unused]] uint2 q6_ql[2][4], q6_qh[2][2];
        [[maybe_unused]] float q6_d[2];
        [[maybe_unused]] const int8_t* q6_sc[2];
        [[maybe_unused]] int q6_j0 = 0;
        if constexpr (kQ6Fast) {
            const int nb = cols / 256;
            const int e0 = c0 % 256;
            const int half = e0 / 128;
            q6_j0 = (e0 % 128) / 32;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = row_ok[nt] ? wave_row + 16 * nt + lrow : 0;
                const size_t bi = static_cast<size_t>(row) * nb + c0 / 256;
                const uint8_t* qlp = W + bi * 128 + 64 * half + khalf;
                const uint8_t* qhp = W + static_cast<size_t>(rows) * nb * 128 + bi * 64 + 32 * half + khalf;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (q < kSteps) q6_ql[nt][q] = *reinterpret_cast<const uint2*>(qlp + 16 * (q & 1) + 32 * (q >> 1));
                }
                #pragma unroll
                for (int q = 0; q < 2; ++q) q6_qh[nt][q] = *reinterpret_cast<const uint2*>(qhp + 16 * q);
                q6_d[nt] = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(rows) * nb * 208)[bi]);
                q6_sc[nt] = reinterpret_cast<const int8_t*>(W + static_cast<size_t>(rows) * nb * 192) + bi * 16 + e0 / 16;
            }
        }

        #pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int k = c0 + 16 * s;
            bf16x8 bfrag[2];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                if constexpr (kQ6Fast) {
                    const int j = q6_j0 + s / 2;
                    bfrag[nt] = as_bf16x8(q6_unpack8(q6_ql[nt][(s & 1) | (((s >> 1) & 1) << 1)], q6_qh[nt][s & 1],
                                                     (j >> 1) * 4, 2 * j));
                } else {
                    const int row = row_ok[nt] ? wave_row + 16 * nt + lrow : 0;
                    bfrag[nt] = as_bf16x8(load_weights<Type>(W, rows, cols, row, k + khalf));
                }
            }
            #pragma unroll
            for (int mt = 0; mt < kTokenTiles; ++mt) {
                #pragma unroll
                for (int p = 0; p < Terms; ++p) {
                    const u16x8 a = *reinterpret_cast<const u16x8*>(&xs[p][wave_tok + 16 * mt + lrow][16 * s + khalf]);
                    const bf16x8 afrag = as_bf16x8(a);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        tmp[nt][mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(afrag, bfrag[nt], tmp[nt][mt]);
                }
            }
            if ((k + 16) % kGroup == 0) {
                [[maybe_unused]] const int group = k + 16 - kGroup;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    [[maybe_unused]] float min_scale = 0.0f;
                    float sc;
                    if constexpr (kQ6Fast) {
                        // Q6_K groups are 16 columns: group == k, scale index (k % 256) / 16 = e0 / 16 + s.
                        sc = q6_d[nt] * static_cast<float>(q6_sc[nt][s]);
                    } else {
                        const int row = row_ok[nt] ? wave_row + 16 * nt + lrow : 0;
                        sc = group_scale<Type>(W, rows, cols, row, group, min_scale);
                    }
                    #pragma unroll
                    for (int mt = 0; mt < kTokenTiles; ++mt) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float v = sc * tmp[nt][mt][i];
                            if constexpr (Type == GgmlType::Q5_K)
                                v -= min_scale * xsum[wave_tok + 16 * mt + (lane >> 4) * 8 + i][(group - c0) / 32];
                            acc[nt][mt][i] += v;
                            tmp[nt][mt][i] = 0.0f;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        if (!row_ok[nt]) continue;
        const int row = wave_row + 16 * nt + lrow;
        #pragma unroll
        for (int mt = 0; mt < kTokenTiles; ++mt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = tok0 + wave_tok + 16 * mt + (lane >> 4) * 8 + i;
                if (t < n) y[static_cast<size_t>(t) * y_stride + row] = acc[nt][mt][i] * out_scale;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// FP32 / BF16 weight projections on WMMA (DSV41_WIN_PF_ROUTER=1|2, DSV41_WIN_PF_IX_WMMA=1).
// A block covers 32 tokens x 64 weight rows with 4 waves (wave tile 16 tokens x 32 rows: 2 WMMA row tiles),
// staging 32-column K panels in LDS as BF16 parts. Same fragment layout as k_wmma_project.
constexpr int kSplitTokens = 32;
constexpr int kSplitRows = 64;
constexpr int kSplitChunk = 32;
constexpr int kSplitThreads = 128;
static_assert(kSplitTokens * kSplitChunk % (4 * kSplitThreads) == 0, "x panel must split into float4 per thread");
static_assert(kSplitRows * kSplitChunk % (4 * kSplitThreads) == 0, "weight panel must split into 4 per thread");

// v -> BF16 hi = RNE(v), lo = RNE(v - hi), 4 consecutive elements each.
__device__ __forceinline__ void store_split4(float4 v, uint16_t* hi, uint16_t* lo) {
    const float r[4] = {v.x, v.y, v.z, v.w};
    uint16_t h[4], l[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        h[e] = bf16_bits_rne(r[e]);
        l[e] = bf16_bits_rne(r[e] - bf16_bits_to_f32(h[e]));
    }
    uint2 ph, pl;
    ph.x = h[0] | (static_cast<uint32_t>(h[1]) << 16);
    ph.y = h[2] | (static_cast<uint32_t>(h[3]) << 16);
    pl.x = l[0] | (static_cast<uint32_t>(l[1]) << 16);
    pl.y = l[2] | (static_cast<uint32_t>(l[3]) << 16);
    *reinterpret_cast<uint2*>(hi) = ph;
    *reinterpret_cast<uint2*>(lo) = pl;
}

// y[t * y_stride + r] = sum_c W[r * cols + c] * x[t * x_stride + c], FP32 accumulation.
// WF32: FP32 weights split like x; Products 3 = xh*wh + xh*wl + xl*wh, 4 adds xl*wl.
// !WF32: native BF16 weights; Products 2 = xh*w + xl*w.
// Tail tokens / rows load as zero and are not stored. Needs cols % 32 == 0, x_stride % 4 == 0.
template <bool WF32, int Products>
__global__ void __launch_bounds__(kSplitThreads)
k_split_wmma(const void* __restrict__ Wv, const float* __restrict__ x, float* __restrict__ y,
             int n, int rows, int cols, int x_stride, int y_stride) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    static_assert(WF32 ? (Products == 3 || Products == 4) : Products == 2, "unsupported product count");
    constexpr int kWParts = WF32 ? 2 : 1;
    __shared__ __align__(16) uint16_t xs[2][kSplitTokens][kSplitChunk + kPad];
    __shared__ __align__(16) uint16_t ws[kWParts][kSplitRows][kSplitChunk + kPad];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int row0 = blockIdx.x * kSplitRows;
    const int tok0 = blockIdx.y * kSplitTokens;
    const int wave_tok = (wave & 1) * 16;
    const int wave_row = (wave >> 1) * 32;
    const int lrow = lane & 15, khalf = (lane >> 4) * 8;

    f32x8 acc[2] = {f32x8{}, f32x8{}};
    for (int c0 = 0; c0 < cols; c0 += kSplitChunk) {
        #pragma unroll
        for (int i = 0; i < kSplitTokens * kSplitChunk / 4 / kSplitThreads; ++i) {
            const int idx = tid + kSplitThreads * i;
            const int t = idx / (kSplitChunk / 4), c4 = idx % (kSplitChunk / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok0 + t < n)
                v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(tok0 + t) * x_stride + c0 + 4 * c4);
            store_split4(v, &xs[0][t][4 * c4], &xs[1][t][4 * c4]);
        }
        #pragma unroll
        for (int i = 0; i < kSplitRows * kSplitChunk / 4 / kSplitThreads; ++i) {
            const int idx = tid + kSplitThreads * i;
            const int r = idx / (kSplitChunk / 4), c4 = idx % (kSplitChunk / 4);
            const bool ok = row0 + r < rows;
            const size_t off = static_cast<size_t>(row0 + r) * cols + c0 + 4 * c4;
            if constexpr (WF32) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (ok) v = *reinterpret_cast<const float4*>(static_cast<const float*>(Wv) + off);
                store_split4(v, &ws[0][r][4 * c4], &ws[1 % kWParts][r][4 * c4]);
            } else {
                uint2 v = make_uint2(0u, 0u);
                if (ok) v = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(Wv) + off);
                *reinterpret_cast<uint2*>(&ws[0][r][4 * c4]) = v;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < kSplitChunk / 16; ++s) {
            const bf16x8 xh = as_bf16x8(*reinterpret_cast<const u16x8*>(&xs[0][wave_tok + lrow][16 * s + khalf]));
            const bf16x8 xl = as_bf16x8(*reinterpret_cast<const u16x8*>(&xs[1][wave_tok + lrow][16 * s + khalf]));
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int wr = wave_row + 16 * nt + lrow;
                const bf16x8 wh = as_bf16x8(*reinterpret_cast<const u16x8*>(&ws[0][wr][16 * s + khalf]));
                // Smaller products first, then the hi x hi term.
                if constexpr (WF32) {
                    const bf16x8 wl =
                        as_bf16x8(*reinterpret_cast<const u16x8*>(&ws[1 % kWParts][wr][16 * s + khalf]));
                    if constexpr (Products == 4)
                        acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xl, wl, acc[nt]);
                    acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xl, wh, acc[nt]);
                    acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xh, wl, acc[nt]);
                } else {
                    acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xl, wh, acc[nt]);
                }
                acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xh, wh, acc[nt]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int row = row0 + wave_row + 16 * nt + lrow;
        if (row >= rows) continue;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = tok0 + wave_tok + (lane >> 4) * 8 + i;
            if (t < n) y[static_cast<size_t>(t) * y_stride + row] = acc[nt][i];
        }
    }
#else
    (void)Wv;
    (void)x;
    (void)y;
    (void)n;
    (void)rows;
    (void)cols;
    (void)x_stride;
    (void)y_stride;
#endif
}

// FP32 router, DSV41_WIN_PF_ROUTER=3: a wave computes 8 weight rows x 8 tokens, reusing each x float4 for
// 8 rows and each weight float4 for 8 tokens. Every (row, token) sum keeps the F32 order of
// gpu_prefill_project (lane c, c + 32, ... float4 FMA chain, then the same shuffle-down reduction).
constexpr int kFmaTokens = 8;
constexpr int kFmaWaveRows = 8;
constexpr int kFmaWaves = 4;

__device__ __forceinline__ float fma_warp_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

__global__ void __launch_bounds__(32 * kFmaWaves)
k_router_f32_fma(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                 int n, int rows, int cols, int x_stride, int y_stride) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * kFmaWaves + wave) * kFmaWaveRows;
    const int tok0 = static_cast<int>(blockIdx.y) * kFmaTokens;
    const int nt = min(kFmaTokens, n - tok0);
    const int cols4 = cols / 4, stride4 = x_stride / 4;
    const float4* w4 = reinterpret_cast<const float4*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(x) + static_cast<size_t>(tok0) * stride4;
    float sum[kFmaWaveRows][kFmaTokens];
    #pragma unroll
    for (int r = 0; r < kFmaWaveRows; ++r)
        #pragma unroll
        for (int t = 0; t < kFmaTokens; ++t) sum[r][t] = 0.0f;

    for (int c = lane; c < cols4; c += 32) {
        float4 w[kFmaWaveRows];
        #pragma unroll
        for (int r = 0; r < kFmaWaveRows; ++r) {
            w[r] = row0 + r < rows ? w4[static_cast<size_t>(row0 + r) * cols4 + c] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        #pragma unroll
        for (int t = 0; t < kFmaTokens; ++t) {
            if (t >= nt) break;
            const float4 v = x4[static_cast<size_t>(t) * stride4 + c];
            #pragma unroll
            for (int r = 0; r < kFmaWaveRows; ++r)
                sum[r][t] = fmaf(w[r].x, v.x, fmaf(w[r].y, v.y, fmaf(w[r].z, v.z, fmaf(w[r].w, v.w, sum[r][t]))));
        }
    }
    #pragma unroll
    for (int r = 0; r < kFmaWaveRows; ++r) {
        #pragma unroll
        for (int t = 0; t < kFmaTokens; ++t) {
            if (t >= nt) break;
            const float v = fma_warp_sum(sum[r][t]);
            if (lane == 0 && row0 + r < rows) y[static_cast<size_t>(tok0 + t) * y_stride + row0 + r] = v;
        }
    }
}

// True when the current HIP device is gfx1200 / gfx1201 (cached per device).
bool wmma_gfx12_device() {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices];   // 0 unknown, 1 gfx12, -1 other
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    if (dev < 0 || dev >= kMaxDevices) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        bool gfx12 = false;
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            gfx12 = std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0;
        } else {
            (void)hipGetLastError();
        }
        v = gfx12 ? 1 : -1;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0;
}

// Shape-specific k_wmma_project A/B variants and the Q6_K unpack toggle (Windows, read once; 0 = the
// Phase-5A dispatch). Off Windows all stay 0.
struct WmmaVariants {
    int wob_q8 = 0, wob_q6 = 0, wqb_q8 = 0, wqb_q6 = 0, woa_q8 = 0, woa_q6 = 0;
    bool q6_unpack = false;
    // DSV41_WIN_PF_WOB_TERMS1 (Windows): override the caller's single-BF16-term wo_b setting.
    // 1 keeps the Terms=2 default block geometry, 2 uses <1, 64, 64, 1>; both reuse existing instantiations.
    int wob_terms1 = -1;
};

int wmma_env(const char* name, int hi, int fallback = 0, bool log_value = true) {
#ifdef _WIN32
    const char* env = std::getenv(name);
    if (!env || env[0] == '\0') return fallback;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v < 0 || v > hi) {
        std::fprintf(stderr, "[Engine] ignoring %s=%s (expected 0..%d), using %d\n", name, env, hi, fallback);
        return fallback;
    }
    if (log_value && v != fallback) std::fprintf(stderr, "[Engine] %s=%ld\n", name, v);
    return static_cast<int>(v);
#else
    (void)name;
    (void)hi;
    (void)log_value;
    return fallback;
#endif
}

const WmmaVariants& wmma_variants() {
    static const WmmaVariants variants = [] {
        WmmaVariants v;
        v.wob_q8 = wmma_env("DSV41_WIN_PF_WOB_Q8", 2);
        v.wob_q6 = wmma_env("DSV41_WIN_PF_WOB_Q6", 2);
        v.wqb_q8 = wmma_env("DSV41_WIN_PF_WQB_Q8", 2);
        v.wqb_q6 = wmma_env("DSV41_WIN_PF_WQB_Q6", 2);
        v.woa_q8 = wmma_env("DSV41_WIN_PF_WOA_Q8", 2);
        v.woa_q6 = wmma_env("DSV41_WIN_PF_WOA_Q6", 2);
#ifdef _WIN32
        v.q6_unpack = wmma_env("DSV41_WIN_PF_Q6_UNPACK", 1, 1) != 0;
        if (const char* mode = std::getenv("DSV41_WIN_PF_WOB_TERMS1"); mode && *mode)
            v.wob_terms1 = wmma_env("DSV41_WIN_PF_WOB_TERMS1", 2, 0, false);
        if (v.wob_terms1 > 0) {
            std::fprintf(stderr, "[Engine] DSV41_WIN_PF_WOB_TERMS1=%d: single-term BF16 WMMA for prefill wo_b "
                                 "(slight-lossy%s)\n", v.wob_terms1, v.wob_terms1 == 2 ? ", <1,64,64,1> blocks" : "");
        }
#else
        v.q6_unpack = false;
#endif
        return v;
    }();
    return variants;
}

} // namespace

bool gpu_wmma_supported(GgmlType type, int rows, int cols, int group_rows) {
    if (type != GgmlType::Q8_0 && type != GgmlType::Q6_K && type != GgmlType::Q5_K) return false;
    if (rows % 16 || cols % (type == GgmlType::Q8_0 ? 64 : 256)) return false;
    return group_rows == 0 || group_rows % kBlockRows == 0;
}

bool gpu_prefill_project_wmma(GgmlType type, const void* weights, const float* x, float* y,
                              int tokens, int rows, int cols, int x_stride, int y_stride,
                              int group_rows, int terms, hipStream_t stream, float scale, bool single_term_wo_b) {
    if (!gpu_wmma_supported(type, rows, cols, group_rows) || x_stride % 4 || terms < 1 || terms > 3) return false;
    const auto* w = static_cast<const uint8_t*>(weights);
    const WmmaVariants& var = wmma_variants();
    const int wob_terms1 = var.wob_terms1 < 0 ? int(single_term_wo_b) : var.wob_terms1;
    auto launch = [&]<GgmlType Type, int Terms, int Chunk, int WaveTokens, int TokenWaves>() {
        constexpr int block_tokens = WaveTokens * TokenWaves;
        const dim3 grid((rows + kBlockRows - 1) / kBlockRows, (tokens + block_tokens - 1) / block_tokens);
        if constexpr (Type == GgmlType::Q6_K && (Chunk == 64 || Chunk == 128) && (Terms == 1 || WaveTokens <= 32)) {
            if (var.q6_unpack) {
                hipLaunchKernelGGL((k_wmma_project<Type, Terms, Chunk, WaveTokens, TokenWaves, true>), grid,
                                   dim3(32 * kRowWaves * TokenWaves), 0, stream,
                                   w, x, y, tokens, rows, cols, x_stride, y_stride, group_rows, scale);
                return;
            }
        }
        hipLaunchKernelGGL((k_wmma_project<Type, Terms, Chunk, WaveTokens, TokenWaves>), grid,
                           dim3(32 * kRowWaves * TokenWaves), 0, stream,
                           w, x, y, tokens, rows, cols, x_stride, y_stride, group_rows, scale);
    };
    auto select = [&]<GgmlType Type>() {
        // Shape-specific A/B variants, <Terms, Chunk, WaveTokens, TokenWaves>; 0 falls through to the
        // Phase-5A dispatch below. wo_b: 5120 x 8192, wq_b: 32768 x 1280 (both ungrouped, 2 terms);
        // wo_a: 8192 x 4096 (exact BF16 input, 1 term; grouped input offset unchanged).
        const bool big = tokens >= 64;
        const bool wo_b = big && terms == 2 && group_rows == 0 && rows == 5120 && cols == 8192;
        const bool wq_b = big && terms == 2 && group_rows == 0 && rows == 32768 && cols == 1280;
        const bool wo_a = big && terms == 1 && rows == 8192 && cols == 4096;
        // In single-term mode, wo_b rounds its activations to one BF16 term.
        // =1 keeps the block geometry of the Terms=2 default below (Q8_0 <64,32,2>, Q6_K <64,64,2>), =2 uses
        // <64,64,1>. Every instantiation already exists (wo_a / the terms switch), so no new kernels are built.
        if constexpr (Type == GgmlType::Q8_0 || Type == GgmlType::Q6_K) {
            if (wo_b && wob_terms1) {
                if (wob_terms1 == 2) return launch.template operator()<Type, 1, 64, 64, 1>();
                if constexpr (Type == GgmlType::Q8_0) return launch.template operator()<Type, 1, 64, 32, 2>();
                else return launch.template operator()<Type, 1, 64, 64, 2>();
            }
        }
        if constexpr (Type == GgmlType::Q8_0) {
            if (wo_b && var.wob_q8 == 1) return launch.template operator()<Type, 2, 32, 64, 1>();
            if (wo_b && var.wob_q8 == 2) return launch.template operator()<Type, 2, 64, 32, 1>();
            if (wq_b && var.wqb_q8 == 1) return launch.template operator()<Type, 2, 32, 64, 1>();
            if (wq_b && var.wqb_q8 == 2) return launch.template operator()<Type, 2, 64, 32, 2>();
            if (wo_a && var.woa_q8 == 1) return launch.template operator()<Type, 1, 64, 64, 1>();
            if (wo_a && var.woa_q8 == 2) return launch.template operator()<Type, 1, 128, 32, 1>();
        }
        if constexpr (Type == GgmlType::Q6_K) {
            if (wo_b && var.wob_q6 == 1) return launch.template operator()<Type, 2, 64, 32, 2>();
            if (wo_b && var.wob_q6 == 2) return launch.template operator()<Type, 2, 32, 32, 2>();
            if (wq_b && var.wqb_q6 == 1) return launch.template operator()<Type, 2, 32, 32, 2>();
            if (wq_b && var.wqb_q6 == 2) return launch.template operator()<Type, 2, 64, 32, 1>();
            if (wo_a && var.woa_q6 == 1) return launch.template operator()<Type, 1, 64, 32, 2>();
            if (wo_a && var.woa_q6 == 2) return launch.template operator()<Type, 1, 64, 64, 1>();
        }
        if constexpr (Type == GgmlType::Q8_0) {
            if (terms == 1 && group_rows && tokens >= 64)
                return launch.template operator()<Type, 1, 64, 32, 2>();
        }
        if (terms == 2 && tokens >= 64) {
            // Keep the group accumulation order, varying the LDS panel and the tokens per
            // wave to balance register pressure and weight reuse for these projection shapes.
            if constexpr (Type == GgmlType::Q5_K) {
                if (cols >= 4096) return launch.template operator()<Type, 2, 32, 64, 1>();
                return launch.template operator()<Type, 2, 32, 64, 2>();
            }
            if constexpr (Type == GgmlType::Q6_K) {
                if (rows <= 1280) return launch.template operator()<Type, 2, 128, 32, 1>();
                if (cols <= 1280) return launch.template operator()<Type, 2, 32, 64, 2>();
            }
            if constexpr (Type == GgmlType::Q8_0) {
                if (cols >= 4096 && rows >= 5120) return launch.template operator()<Type, 2, 64, 32, 2>();
                return launch.template operator()<Type, 2, 32, 32, 2>();
            }
        }
        switch (terms) {
            case 1: return launch.template operator()<Type, 1, 64, 64, 2>();
            case 2: return launch.template operator()<Type, 2, 64, 64, 2>();
            default: return launch.template operator()<Type, 3, 64, 64, 2>();
        }
    };
    switch (type) {
        case GgmlType::Q8_0: select.template operator()<GgmlType::Q8_0>(); break;
        case GgmlType::Q6_K: select.template operator()<GgmlType::Q6_K>(); break;
        default: select.template operator()<GgmlType::Q5_K>(); break;
    }
    DSV41_HIP_CHECK(hipGetLastError());
    return true;
}

bool gpu_prefill_router_wmma(const float* weights, const float* x, float* logits, int tokens, int rows, int cols,
                             int x_stride, int mode, hipStream_t stream) {
    if (mode < 1 || mode > 3 || tokens <= 0 || rows <= 0 || cols <= 0) return false;
    if (rows % 32 || cols % 32 || x_stride % 4) return false;
    if (reinterpret_cast<uintptr_t>(weights) % 16 || reinterpret_cast<uintptr_t>(x) % 16) return false;
    if (mode == 3) {
        const dim3 grid(rows / (kFmaWaves * kFmaWaveRows), (tokens + kFmaTokens - 1) / kFmaTokens);
        hipLaunchKernelGGL(k_router_f32_fma, grid, dim3(32 * kFmaWaves), 0, stream,
                           weights, x, logits, tokens, rows, cols, x_stride, rows);
    } else {
        if (!wmma_gfx12_device()) return false;
        const dim3 grid((rows + kSplitRows - 1) / kSplitRows, (tokens + kSplitTokens - 1) / kSplitTokens);
        const void* w = weights;
        if (mode == 1) {
            hipLaunchKernelGGL((k_split_wmma<true, 3>), grid, dim3(kSplitThreads), 0, stream,
                               w, x, logits, tokens, rows, cols, x_stride, rows);
        } else {
            hipLaunchKernelGGL((k_split_wmma<true, 4>), grid, dim3(kSplitThreads), 0, stream,
                               w, x, logits, tokens, rows, cols, x_stride, rows);
        }
    }
    DSV41_HIP_CHECK(hipGetLastError());
    return true;
}

bool gpu_prefill_bf16_wmma(const uint16_t* weights, const float* x, float* y, int tokens, int rows, int cols,
                           int x_stride, int y_stride, hipStream_t stream) {
    if (tokens <= 0 || rows <= 0 || cols <= 0 || rows % 16 || cols % 32 || x_stride % 4) return false;
    if (reinterpret_cast<uintptr_t>(weights) % 8 || reinterpret_cast<uintptr_t>(x) % 16) return false;
    if (!wmma_gfx12_device()) return false;
    const dim3 grid((rows + kSplitRows - 1) / kSplitRows, (tokens + kSplitTokens - 1) / kSplitTokens);
    const void* w = weights;
    hipLaunchKernelGGL((k_split_wmma<false, 2>), grid, dim3(kSplitThreads), 0, stream,
                       w, x, y, tokens, rows, cols, x_stride, y_stride);
    DSV41_HIP_CHECK(hipGetLastError());
    return true;
}

} // namespace dsv41
