#include "kernels.hpp"
#include "decode_policy.hpp"
#include "topk_select.hpp"
#include "dense_blocks.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace nc {

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8  = float __attribute__((ext_vector_type(8)));
using u16x8  = uint16_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_dev(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float fp16_to_f32_dev(uint16_t h) {
    __half v;
    __builtin_memcpy(&v, &h, 2);
    return __half2float(v);
}

__device__ __forceinline__ uint16_t f32_to_fp16_dev(float f) {
    __half v = __float2half(f);
    uint16_t h;
    __builtin_memcpy(&h, &v, 2);
    return h;
}

__device__ __forceinline__ bf16x8 as_bf16x8(u16x8 v) {
    bf16x8 r;
    __builtin_memcpy(&r, &v, sizeof(r));
    return r;
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float e8m0_to_f32_half_dev(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float relu_clamp_sqr_dev(float x, float limit) {
    if (x <= 0.0f) return 0.0f;
    const float y = limit * tanhf(x * (1.0f / limit));
    return y * y;
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// 1. BF16 GEMV (Decode M=1..8) + RDNA4 WMMA BF16 GEMM (Prefill M>=16)
// ============================================================================

// Wave32 vectorized BF16 GEMV: 4 warps/block = 4 rows/block; each thread reads 8 BF16s (128-bit) per step.
template <bool ADD>
__global__ __launch_bounds__(128) void k_bf16_gemv(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int32_t M, int32_t N, int32_t K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int tok = blockIdx.y;
    if (row >= N || tok >= M) return;

    const uint16_t * w_row = W + static_cast<size_t>(row) * K;
    const float * x_row = X + static_cast<size_t>(tok) * K;

    float acc = 0.0f;
    // K is always a multiple of 256 (768, 1536, 3072, 4096, 12288)
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 w8 = *reinterpret_cast<const uint4 *>(w_row + k);
        const float4 x0 = *reinterpret_cast<const float4 *>(x_row + k);
        const float4 x1 = *reinterpret_cast<const float4 *>(x_row + k + 4);
        acc = fmaf(bf16_to_f32_dev(w8.x & 0xFFFFu), x0.x, acc);
        acc = fmaf(bf16_to_f32_dev(w8.x >> 16),     x0.y, acc);
        acc = fmaf(bf16_to_f32_dev(w8.y & 0xFFFFu), x0.z, acc);
        acc = fmaf(bf16_to_f32_dev(w8.y >> 16),     x0.w, acc);
        acc = fmaf(bf16_to_f32_dev(w8.z & 0xFFFFu), x1.x, acc);
        acc = fmaf(bf16_to_f32_dev(w8.z >> 16),     x1.y, acc);
        acc = fmaf(bf16_to_f32_dev(w8.w & 0xFFFFu), x1.z, acc);
        acc = fmaf(bf16_to_f32_dev(w8.w >> 16),     x1.w, acc);
    }
    acc = warp_sum32(acc);
    if (lane == 0) {
        float & dst = Y[static_cast<size_t>(tok) * N + row];
        if constexpr (ADD) dst += acc;
        else dst = acc;
    }
}

// Native RDNA4 WMMA BF16 GEMM for prefill (M > 8):
// Block computes 64 weight rows (N) x 64 tokens (M), K tile = 64.
// 4 waves (2 row waves x 2 token waves) = 128 threads; each wave does 2x2 = 4 WMMA 16x16x16 tiles.
template <bool ADD>
__global__ __launch_bounds__(128) void k_bf16_gemm_wmma(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int32_t M, int32_t N, int32_t K) {
    constexpr int kBM = 64, kBN = 64, kBK = 64, kPad = 8;
    __shared__ __align__(16) uint16_t sX[kBM][kBK + kPad];
    __shared__ __align__(16) uint16_t sW[kBN][kBK + kPad];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = (wave >> 1) * 32; // 0 or 32
    const int w_n = (wave & 1) * 32;  // 0 or 32
    const int tok0 = blockIdx.y * kBM;
    const int row0 = blockIdx.x * kBN;

    f32x8 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = f32x8{};

    const int lrow = lane & 15;
    const int khalf = (lane >> 4) * 8;

    for (int k0 = 0; k0 < K; k0 += kBK) {
        // Load sX [64, 64] as BF16 (64*64/4 = 1024 float4 loads -> 8 per thread)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 128;
            const int tm = idx >> 4;        // 0..63
            const int tk = (idx & 15) * 4;  // 0,4,..,60
            uint2 packed = make_uint2(0, 0);
            if (tok0 + tm < M && k0 + tk < K) {
                const float4 v = *reinterpret_cast<const float4 *>(X + static_cast<size_t>(tok0 + tm) * K + k0 + tk);
                packed.x = f32_to_bf16_dev(v.x) | (static_cast<uint32_t>(f32_to_bf16_dev(v.y)) << 16);
                packed.y = f32_to_bf16_dev(v.z) | (static_cast<uint32_t>(f32_to_bf16_dev(v.w)) << 16);
            }
            *reinterpret_cast<uint2 *>(&sX[tm][tk]) = packed;
        }
        // Load sW [64, 64] directly as BF16 (64*64/8 = 512 uint4 loads -> 4 per thread)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int rn = idx >> 3;        // 0..63
            const int rk = (idx & 7) * 8;   // 0,8,..,56
            uint4 w8 = make_uint4(0, 0, 0, 0);
            if (row0 + rn < N && k0 + rk < K) {
                w8 = *reinterpret_cast<const uint4 *>(W + static_cast<size_t>(row0 + rn) * K + k0 + rk);
            }
            *reinterpret_cast<uint4 *>(&sW[rn][rk]) = w8;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < kBK; ks += 16) {
            bf16x8 a[2], b[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                a[mt] = as_bf16x8(*reinterpret_cast<const u16x8 *>(&sX[w_m + mt * 16 + lrow][ks + khalf]));
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                b[nt] = as_bf16x8(*reinterpret_cast<const u16x8 *>(&sW[w_n + nt * 16 + lrow][ks + khalf]));
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[mt], b[nt], acc[mt][nt]);
                }
            }
        }
        __syncthreads();
    }

    // Store outputs: acc[mt][nt][i] corresponds to token (tok0 + w_m + mt*16 + (lane>>4)*8 + i), row (row0 + w_n + nt*16 + (lane&15))
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int rn = row0 + w_n + nt * 16 + lrow;
            if (rn >= N) continue;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tm = tok0 + w_m + mt * 16 + khalf + i;
                if (tm < M) {
                    float & dst = Y[static_cast<size_t>(tm) * N + rn];
                    if constexpr (ADD) dst += acc[mt][nt][i];
                    else dst = acc[mt][nt][i];
                }
            }
        }
    }
}

// 4-row-per-wave BF16 GEMV for M=1 decode: reads X ONCE into registers for 4 output rows!
template <bool ADD>
__global__ __launch_bounds__(128) void k_bf16_gemv_m1_4row(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int32_t N, int32_t K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 4;
    if (row0 >= N) return;

    const uint16_t * r0 = W + static_cast<size_t>(row0 + 0) * K;
    const uint16_t * r1 = W + static_cast<size_t>(row0 + 1) * K;
    const uint16_t * r2 = W + static_cast<size_t>(row0 + 2) * K;
    const uint16_t * r3 = W + static_cast<size_t>(row0 + 3) * K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = lane * 8; k < K; k += 256) {
        const float4 x0 = *reinterpret_cast<const float4 *>(X + k);
        const float4 x1 = *reinterpret_cast<const float4 *>(X + k + 4);
        auto dot8 = [&](const uint16_t * rp, float acc) -> float {
            const uint4 w8 = *reinterpret_cast<const uint4 *>(rp + k);
            acc = fmaf(bf16_to_f32_dev(w8.x & 0xFFFFu), x0.x, acc);
            acc = fmaf(bf16_to_f32_dev(w8.x >> 16),     x0.y, acc);
            acc = fmaf(bf16_to_f32_dev(w8.y & 0xFFFFu), x0.z, acc);
            acc = fmaf(bf16_to_f32_dev(w8.y >> 16),     x0.w, acc);
            acc = fmaf(bf16_to_f32_dev(w8.z & 0xFFFFu), x1.x, acc);
            acc = fmaf(bf16_to_f32_dev(w8.z >> 16),     x1.y, acc);
            acc = fmaf(bf16_to_f32_dev(w8.w & 0xFFFFu), x1.z, acc);
            acc = fmaf(bf16_to_f32_dev(w8.w >> 16),     x1.w, acc);
            return acc;
        };
        a0 = dot8(r0, a0);
        a1 = dot8(r1, a1);
        a2 = dot8(r2, a2);
        a3 = dot8(r3, a3);
    }
    a0 = warp_sum32(a0);
    a1 = warp_sum32(a1);
    a2 = warp_sum32(a2);
    a3 = warp_sum32(a3);
    if (lane == 0) {
        if constexpr (ADD) {
            Y[row0 + 0] += a0; Y[row0 + 1] += a1; Y[row0 + 2] += a2; Y[row0 + 3] += a3;
        } else {
            Y[row0 + 0] = a0;  Y[row0 + 1] = a1;  Y[row0 + 2] = a2;  Y[row0 + 3] = a3;
        }
    }
}

struct Multi6Args {
    const uint16_t * W[6];
    float * Y[6];
    int32_t off[7];
    int32_t n_descs;
};

__global__ __launch_bounds__(128) void k_bf16_gemv_multi(
    Multi6Args args, const float * __restrict__ X, int32_t K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gr0 = (blockIdx.x * 4 + warp) * 4;
    if (gr0 >= args.off[args.n_descs]) return;

    int d = 0;
    while (d + 1 < args.n_descs && gr0 >= args.off[d + 1]) ++d;
    const int row0 = gr0 - args.off[d];
    const uint16_t * W = args.W[d];
    float * Y = args.Y[d];

    const uint16_t * r0 = W + static_cast<size_t>(row0 + 0) * K;
    const uint16_t * r1 = W + static_cast<size_t>(row0 + 1) * K;
    const uint16_t * r2 = W + static_cast<size_t>(row0 + 2) * K;
    const uint16_t * r3 = W + static_cast<size_t>(row0 + 3) * K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = lane * 8; k < K; k += 256) {
        const float4 x0 = *reinterpret_cast<const float4 *>(X + k);
        const float4 x1 = *reinterpret_cast<const float4 *>(X + k + 4);
        auto dot8 = [&](const uint16_t * rp, float acc) -> float {
            const uint4 w8 = *reinterpret_cast<const uint4 *>(rp + k);
            acc = fmaf(bf16_to_f32_dev(w8.x & 0xFFFFu), x0.x, acc);
            acc = fmaf(bf16_to_f32_dev(w8.x >> 16),     x0.y, acc);
            acc = fmaf(bf16_to_f32_dev(w8.y & 0xFFFFu), x0.z, acc);
            acc = fmaf(bf16_to_f32_dev(w8.y >> 16),     x0.w, acc);
            acc = fmaf(bf16_to_f32_dev(w8.z & 0xFFFFu), x1.x, acc);
            acc = fmaf(bf16_to_f32_dev(w8.z >> 16),     x1.y, acc);
            acc = fmaf(bf16_to_f32_dev(w8.w & 0xFFFFu), x1.z, acc);
            acc = fmaf(bf16_to_f32_dev(w8.w >> 16),     x1.w, acc);
            return acc;
        };
        a0 = dot8(r0, a0);
        a1 = dot8(r1, a1);
        a2 = dot8(r2, a2);
        a3 = dot8(r3, a3);
    }
    a0 = warp_sum32(a0); a1 = warp_sum32(a1); a2 = warp_sum32(a2); a3 = warp_sum32(a3);
    if (lane == 0) {
        Y[row0 + 0] = a0; Y[row0 + 1] = a1; Y[row0 + 2] = a2; Y[row0 + 3] = a3;
    }
}

__global__ __launch_bounds__(32) void k_signal_flag(volatile int32_t * flag, int32_t seq) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        *flag = seq;
    }
}

void launch_signal_flag(hipStream_t stream, volatile int32_t * d_flag, int32_t seq) {
    k_signal_flag<<<1, 32, 0, stream>>>(d_flag, seq);
}

// Each wave packs one row-local group. Integer magnitudes also detect BF16
// subnormals when the device is compiled with fast-math.
__global__ __launch_bounds__(128) void k_pack_dense(
    const uint16_t* src, int8_t* data, uint16_t* scales, int K,
    int first_row, int rows, uint32_t* error) {
    const int lane = threadIdx.x & 31;
    const size_t group = size_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (group >= size_t(rows) * (K / 32)) return;
    const uint16_t bits = src[group * 32 + lane];
    unsigned magnitude = bits & 0x7fff;
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        magnitude = max(magnitude, __shfl_xor(magnitude, delta, 32));
    if (magnitude >= 0x7f80) {
        if (lane == 0) atomicOr(error, 1u);
        return;
    }
    const uint16_t half_bits = f32_to_fp16_dev(__fdiv_rn(bf16_to_f32_dev(magnitude), 127.f));
    if (half_bits >= 0x7c00) {
        if (lane == 0) atomicOr(error, 2u);
        return;
    }
    const size_t out = size_t(first_row) * (K / 32) + group;
    if (lane == 0) scales[out] = half_bits;
    int q = 0;
    // A finite group whose scale rounds to zero is represented by all zeros.
    if (half_bits) {
        q = __float2int_rn(__fdiv_rn(bf16_to_f32_dev(bits), fp16_to_f32_dev(half_bits)));
        q = max(-127, min(127, q));
    }
    data[out * 32 + lane] = static_cast<int8_t>(q);
}

void launch_pack_dense(hipStream_t stream, const uint16_t* src, DenseView dst,
                       int first_row, int rows, uint32_t* error) {
    if (rows <= 0) return;
    const size_t groups = size_t(rows) * (dst.K / 32);
    k_pack_dense<<<(groups + 3) / 4, 128, 0, stream>>>(
        src, const_cast<int8_t*>(static_cast<const int8_t*>(dst.data)),
        const_cast<uint16_t*>(static_cast<const uint16_t*>(dst.scale)),
        dst.K, first_row, rows, error);
}

__device__ __forceinline__ float dense_q8_lane(uint2 q, int k) {
    return static_cast<int8_t>((k < 4 ? q.x : q.y) >> (8 * (k & 3)));
}

template <bool Q8, int Tokens, bool Activate = false>
__device__ __forceinline__ void dense_gemv_4row(
    DenseView w, const float* x, float* y, int row0, bool add, float clamp = 0.f) {
    const int lane = threadIdx.x & 31;
    float acc[4][Tokens]{};
    for (int k = 8 * lane; k < w.K; k += 256) {
        float4 xa[Tokens], xb[Tokens];
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float* xt = x + size_t(t) * w.K + k;
            xa[t] = *reinterpret_cast<const float4*>(xt);
            xb[t] = *reinterpret_cast<const float4*>(xt + 4);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (row0 + r >= w.N) continue;
            const size_t index = size_t(row0 + r) * w.K + k;
            float weights[8];
            float scale = 1.f;
            if constexpr (Q8) {
                const uint2 q = reinterpret_cast<const uint2*>(w.data)[index / 8];
                scale = fp16_to_f32_dev(static_cast<const uint16_t*>(w.scale)[index / 32]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) weights[i] = dense_q8_lane(q, i);
            } else {
                const uint4 q = reinterpret_cast<const uint4*>(w.data)[index / 8];
                const uint32_t pairs[4] = {q.x, q.y, q.z, q.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    weights[i] = bf16_to_f32_dev(pairs[i / 2] >> (16 * (i & 1)));
            }
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float dot = Q8 ? 0.f : acc[r][t];
                dot = fmaf(weights[0], xa[t].x, dot);
                dot = fmaf(weights[1], xa[t].y, dot);
                dot = fmaf(weights[2], xa[t].z, dot);
                dot = fmaf(weights[3], xa[t].w, dot);
                dot = fmaf(weights[4], xb[t].x, dot);
                dot = fmaf(weights[5], xb[t].y, dot);
                dot = fmaf(weights[6], xb[t].z, dot);
                dot = fmaf(weights[7], xb[t].w, dot);
                acc[r][t] = Q8 ? fmaf(scale, dot, acc[r][t]) : dot;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float sum = warp_sum32(acc[r][t]);
            if (lane == 0 && row0 + r < w.N) {
                float& dest = y[size_t(t) * w.N + row0 + r];
                if constexpr (Activate) dest = relu_clamp_sqr_dev(sum, clamp);
                else dest = add ? dest + sum : sum;
            }
        }
    }
}

template<bool Activate = false>
__global__ __launch_bounds__(128) void k_dense_gemv_m1_4row(
    DenseView w, const float* x, float* y, bool add, float clamp) {
    const int row = 16 * blockIdx.x + 4 * (threadIdx.x >> 5);
    if (row >= w.N) return;
    dense_gemv_4row<true, 1, Activate>(w, x + size_t(blockIdx.y) * w.K,
                                     y + size_t(blockIdx.y) * w.N, row, add, clamp);
}

// Tokens rows share every weight load. dense_gemv_4row keeps one accumulator chain a token in the M = 1 order, so each row is
// bit for bit what k_dense_gemv_m1_4row gives it.
template<bool Q8, int Tokens, bool Activate = false>
__global__ __launch_bounds__(128) void k_dense_gemv_mN_4row(
    DenseView w, const float* x, float* y, bool add, float clamp) {
    const int row = 16 * blockIdx.x + 4 * (threadIdx.x >> 5);
    if (row < w.N) dense_gemv_4row<Q8, Tokens, Activate>(w, x, y, row, add, clamp);
}

static void require_rows(int M, const char* what) {
    if (M < 1 || M > kVerifyMax)
        throw std::invalid_argument(std::string("NemoChonk ") + what + ": " + std::to_string(M) + " rows (1.." +
                                    std::to_string(kVerifyMax) + ")");
}

// Explicit widths only: a width without its own instantiation must never fall back to the one-row kernel.
template<bool Q8, bool Activate>
static void launch_dense_rows(hipStream_t stream, DenseView w, const float* x, float* y, int M, bool add, float clamp) {
    const int blocks = (w.N + 15) / 16;
    switch (M) {
    case 2: k_dense_gemv_mN_4row<Q8, 2, Activate><<<blocks, 128, 0, stream>>>(w, x, y, add, clamp); return;
    case 3: k_dense_gemv_mN_4row<Q8, 3, Activate><<<blocks, 128, 0, stream>>>(w, x, y, add, clamp); return;
    case 4: k_dense_gemv_mN_4row<Q8, 4, Activate><<<blocks, 128, 0, stream>>>(w, x, y, add, clamp); return;
    case 5: k_dense_gemv_mN_4row<Q8, 5, Activate><<<blocks, 128, 0, stream>>>(w, x, y, add, clamp); return;
    case 6: k_dense_gemv_mN_4row<Q8, 6, Activate><<<blocks, 128, 0, stream>>>(w, x, y, add, clamp); return;
    case 7: k_dense_gemv_mN_4row<Q8, 7, Activate><<<blocks, 128, 0, stream>>>(w, x, y, add, clamp); return;
    case 8: k_dense_gemv_mN_4row<Q8, 8, Activate><<<blocks, 128, 0, stream>>>(w, x, y, add, clamp); return;
    default: break;
    }
    require_rows(M == 1 ? 0 : M, "dense rows"); // M == 1 has its own kernel.
}
static_assert(kVerifyMax == 8, "add instantiations to launch_dense_rows and launch_dense_multi");

template<int Tokens>
__global__ __launch_bounds__(128) void k_dense_gemv_multi(Multi multi, const float* x) {
    const uint32_t wave = 4 * blockIdx.x + (threadIdx.x >> 5);
    uint32_t begin = 0;
    for (int p = 0; p < multi.count; ++p) {
        const Proj& proj = multi.p[p];
        if (wave < proj.end4) {
            const int row = 4 * (wave - begin);
            if (proj.w.kind == DenseKind::Q8) dense_gemv_4row<true, Tokens>(proj.w, x, proj.y, row, false);
            else dense_gemv_4row<false, Tokens>(proj.w, x, proj.y, row, false);
            return;
        }
        begin = proj.end4;
    }
}

template <bool ADD>
__global__ __launch_bounds__(128) void k_dense_gemm_wmma(
    DenseView w,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int32_t M) {
    const int N = w.N, K = w.K;
    constexpr int kBM = 64, kBN = 64, kBK = 64;
    __shared__ __align__(16) uint16_t sX[kBM][kBK];
    __shared__ __align__(16) uint16_t sW[kBN][kBK];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = (wave >> 1) * 32; // 0 or 32
    const int w_n = (wave & 1) * 32;  // 0 or 32
    const int tok0 = blockIdx.y * kBM;
    const int row0 = blockIdx.x * kBN;

    f32x8 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = f32x8{};

    const int lrow = lane & 15;
    const int khalf = (lane >> 4) * 8;
    // XOR the 16-byte column group with the low row bits. Use the same mapping
    // for stores and WMMA loads to distribute the fragments across LDS banks.
    const int lds_khalf = khalf ^ ((lrow & 7) * 8);

    for (int k0 = 0; k0 < K; k0 += kBK) {
        // Load sX [64, 64] as BF16 (64*64/4 = 1024 float4 loads -> 8 per thread)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 128;
            const int tm = idx >> 4;        // 0..63
            const int tk = (idx & 15) * 4;  // 0,4,..,60
            uint2 packed = make_uint2(0, 0);
            if (tok0 + tm < M && k0 + tk < K) {
                const float4 v = *reinterpret_cast<const float4 *>(X + static_cast<size_t>(tok0 + tm) * K + k0 + tk);
                packed.x = f32_to_bf16_dev(v.x) | (static_cast<uint32_t>(f32_to_bf16_dev(v.y)) << 16);
                packed.y = f32_to_bf16_dev(v.z) | (static_cast<uint32_t>(f32_to_bf16_dev(v.w)) << 16);
            }
            *reinterpret_cast<uint2 *>(&sX[tm][tk ^ ((tm & 7) * 8)]) = packed;
        }
        // Decode four eight-byte weight vectors per thread directly into BF16 LDS.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int rn = idx >> 3;        // 0..63
            const int rk = (idx & 7) * 8;   // 0,8,..,56
            u16x8 decoded{};
            if (row0 + rn < N) {
                const size_t index = static_cast<size_t>(row0 + rn) * K + k0 + rk;
                const uint2 q = reinterpret_cast<const uint2*>(w.data)[index / 8];
                const float scale = fp16_to_f32_dev(static_cast<const uint16_t*>(w.scale)[index / 32]);
                #pragma unroll
                for (int k = 0; k < 8; ++k)
                    decoded[k] = f32_to_bf16_dev(dense_q8_lane(q, k) * scale);
            }
            *reinterpret_cast<u16x8*>(&sW[rn][rk ^ ((rn & 7) * 8)]) = decoded;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < kBK; ks += 16) {
            const int col = ks ^ lds_khalf;
            bf16x8 a[2], b[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                a[mt] = as_bf16x8(*reinterpret_cast<const u16x8 *>(&sX[w_m + mt * 16 + lrow][col]));
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                b[nt] = as_bf16x8(*reinterpret_cast<const u16x8 *>(&sW[w_n + nt * 16 + lrow][col]));
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[mt], b[nt], acc[mt][nt]);
                }
            }
        }
        __syncthreads();
    }

    // Store outputs: acc[mt][nt][i] corresponds to token (tok0 + w_m + mt*16 + (lane>>4)*8 + i), row (row0 + w_n + nt*16 + (lane&15))
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int rn = row0 + w_n + nt * 16 + lrow;
            if (rn >= N) continue;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tm = tok0 + w_m + mt * 16 + khalf + i;
                if (tm < M) {
                    float & dst = Y[static_cast<size_t>(tm) * N + rn];
                    if constexpr (ADD) dst += acc[mt][nt][i];
                    else dst = acc[mt][nt][i];
                }
            }
        }
    }
}

void launch_dense(hipStream_t stream, DenseView w, const float* x, float* y, int M, bool add) {
    if (w.kind == DenseKind::Blocks) return launch_dense_blocks(stream, w, x, y, M, add, 0.f);
    // Verification widths read every weight once. Q8 rows equal the M = 1 kernel's bit for bit.
    if (M >= 2 && M <= kVerifyMax && w.K % 8 == 0) {
        if (w.kind == DenseKind::Q8) launch_dense_rows<true, false>(stream, w, x, y, M, add, 0.f);
        else launch_dense_rows<false, false>(stream, w, x, y, M, add, 0.f);
    } else if (w.kind == DenseKind::BF16) {
        launch_bf16_linear(stream, static_cast<const uint16_t*>(w.data), x, y, M, w.N, w.K, add);
    } else if (M >= 16 && w.K % 64 == 0) {
        const dim3 grid((w.N + 63) / 64, (M + 63) / 64);
        if (add) k_dense_gemm_wmma<true><<<grid, 128, 0, stream>>>(w, x, y, M);
        else k_dense_gemm_wmma<false><<<grid, 128, 0, stream>>>(w, x, y, M);
    } else {
        k_dense_gemv_m1_4row<><<<dim3((w.N + 15) / 16, M), 128, 0, stream>>>(w, x, y, add, 0.f);
    }
}

void launch_dense_q8_up_act(hipStream_t stream, DenseView w, const float* x, float* y, int M, float clamp) {
    require_rows(M, "dense up+activation");
    if (w.kind != DenseKind::Q8) throw std::invalid_argument("NemoChonk dense up+activation needs Q8 weights");
    if (M == 1) k_dense_gemv_m1_4row<true><<<(w.N + 15) / 16, 128, 0, stream>>>(w, x, y, false, clamp);
    else launch_dense_rows<true, true>(stream, w, x, y, M, false, clamp);
}

void launch_dense_multi(hipStream_t stream, Multi multi, const float* x, int M) {
    require_rows(M, "fused projections");
    // Matrices in the blocks of the file have a kernel of their own, which takes the BF16 ones along.
    if (std::any_of(multi.p, multi.p + multi.count, [](const Proj& p) { return p.w.kind == DenseKind::Blocks; })) {
        Multi blocks = multi;
        blocks.count = 0;
        const int all = std::exchange(multi.count, 0);
        for (int i = 0; i < all; ++i) {
            Multi& to = multi.p[i].w.kind == DenseKind::Q8 ? multi : blocks;
            to.p[to.count++] = multi.p[i];
        }
        launch_dense_blocks_multi(stream, blocks, x, M);
    }
    if (multi.count <= 0) return;
    uint32_t end4 = 0;
    for (int i = 0; i < multi.count; ++i) {
        end4 += (multi.p[i].w.N + 3) / 4;
        multi.p[i].end4 = end4;
    }
    const int blocks = (end4 + 3) / 4;
    switch (M) {
    case 1: k_dense_gemv_multi<1><<<blocks, 128, 0, stream>>>(multi, x); return;
    case 2: k_dense_gemv_multi<2><<<blocks, 128, 0, stream>>>(multi, x); return;
    case 3: k_dense_gemv_multi<3><<<blocks, 128, 0, stream>>>(multi, x); return;
    case 4: k_dense_gemv_multi<4><<<blocks, 128, 0, stream>>>(multi, x); return;
    case 5: k_dense_gemv_multi<5><<<blocks, 128, 0, stream>>>(multi, x); return;
    case 6: k_dense_gemv_multi<6><<<blocks, 128, 0, stream>>>(multi, x); return;
    case 7: k_dense_gemv_multi<7><<<blocks, 128, 0, stream>>>(multi, x); return;
    case 8: k_dense_gemv_multi<8><<<blocks, 128, 0, stream>>>(multi, x); return;
    }
}

void launch_bf16_linear_multi(
    hipStream_t stream,
    const Bf16ProjDesc * descs, int32_t n_descs,
    const float * X, int32_t K) {
    Multi6Args args{};
    args.n_descs = n_descs;
    args.off[0] = 0;
    for (int i = 0; i < n_descs; ++i) {
        args.W[i] = descs[i].W;
        args.Y[i] = descs[i].Y;
        args.off[i + 1] = args.off[i] + descs[i].N;
    }
    const int32_t total = args.off[n_descs];
    k_bf16_gemv_multi<<<(total + 15) / 16, 128, 0, stream>>>(args, X, K);
}

void launch_bf16_linear(
    hipStream_t stream,
    const uint16_t * W, const float * X, float * Y,
    int32_t M, int32_t N, int32_t K, bool add_to_y) {
    if (M == 1 && (N & 3) == 0 && (K & 7) == 0) {
        dim3 grid((N + 15) / 16);
        if (add_to_y) k_bf16_gemv_m1_4row<true><<<grid, 128, 0, stream>>>(W, X, Y, N, K);
        else          k_bf16_gemv_m1_4row<false><<<grid, 128, 0, stream>>>(W, X, Y, N, K);
    } else if (M <= 8 || (K & 63) != 0) {
        dim3 grid((N + 3) / 4, M);
        if (add_to_y) k_bf16_gemv<true><<<grid, 128, 0, stream>>>(W, X, Y, M, N, K);
        else          k_bf16_gemv<false><<<grid, 128, 0, stream>>>(W, X, Y, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        if (add_to_y) k_bf16_gemm_wmma<true><<<grid, 128, 0, stream>>>(W, X, Y, M, N, K);
        else          k_bf16_gemm_wmma<false><<<grid, 128, 0, stream>>>(W, X, Y, M, N, K);
    }
}

__global__ __launch_bounds__(128) void k_f32_linear(
    const float * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int32_t M, int32_t N, int32_t K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int tok = blockIdx.y;
    if (row >= N || tok >= M) return;
    const float * w_row = W + static_cast<size_t>(row) * K;
    const float * x_row = X + static_cast<size_t>(tok) * K;
    float acc = 0.0f;
    for (int k = lane * 4; k < K; k += 128) {
        const float4 w4 = *reinterpret_cast<const float4 *>(w_row + k);
        const float4 x4 = *reinterpret_cast<const float4 *>(x_row + k);
        acc = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w4.z, x4.z, fmaf(w4.w, x4.w, acc))));
    }
    acc = warp_sum32(acc);
    if (lane == 0) Y[static_cast<size_t>(tok) * N + row] = acc;
}

void launch_f32_linear(
    hipStream_t stream,
    const float * W, const float * X, float * Y,
    int32_t M, int32_t N, int32_t K) {
    dim3 grid((N + 3) / 4, M);
    k_f32_linear<<<grid, 128, 0, stream>>>(W, X, Y, M, N, K);
}

// ============================================================================
// 2. Hyper-Connections (n_stream = 3)
// ============================================================================

__global__ __launch_bounds__(256) void k_hc_init_streams(
    const float * __restrict__ embd, float * __restrict__ streams, int32_t M, int32_t dim,
    DecodeStepArgs* step, DecodeStepArgs args) {
    const int tok = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (step && tok == 0 && d == 0) *step = args;
    if (tok >= M || d >= dim) return;
    const float v = embd[static_cast<size_t>(tok) * dim + d];
    float * base = streams + static_cast<size_t>(tok) * 3 * dim;
    base[0 * dim + d] = v;
    base[1 * dim + d] = v;
    base[2 * dim + d] = v;
}

void launch_hc_init_streams(hipStream_t stream, const float * embd, float * streams, int32_t M, int32_t dim,
                            DecodeStepArgs* step, DecodeStepArgs args) {
    dim3 grid((dim + 255) / 256, M);
    k_hc_init_streams<<<grid, 256, 0, stream>>>(embd, streams, M, dim, step, args);
}

// Total over the 256 threads of a block. smem: 8 floats nobody else uses.
__device__ __forceinline__ float block_sum256(float v, float* smem) {
    v = warp_sum32(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    return warp_sum32(lane < 8 ? smem[lane] : 0.0f);
}

// An update of the three streams and up to two normalized reads of the result, one block a token. The same few values are used
// throughout, so they stay in registers. width is kHcDim: dividing by a constant rounds differently.
__global__ __launch_bounds__(256) void k_hc_step(float* __restrict__ streams, HcWrite write, HcRead first, HcRead second,
                                                 float width, float rms_eps) {
    constexpr int kEach = kHcDim / 256;
    const size_t tok = blockIdx.x;
    float* s0 = streams + tok * 3 * kHcDim + threadIdx.x;
    float* s1 = s0 + kHcDim;
    float* s2 = s1 + kHcDim;
    float n0[kEach], n1[kEach], n2[kEach];
    #pragma unroll
    for (int i = 0; i < kEach; ++i) n0[i] = s0[256 * i], n1[i] = s1[256 * i], n2[i] = s2[256 * i];
    if (write.update) {
        const float* update = write.update + tok * kHcDim + threadIdx.x;
        float u[kEach], mix_w[9], write_w[3];
        #pragma unroll
        for (int i = 0; i < kEach; ++i) u[i] = update[256 * i];
        #pragma unroll
        for (int i = 0; i < 9; ++i) mix_w[i] = write.mix[i]; // {3, 3} -> [to * 3 + from]
        #pragma unroll
        for (int i = 0; i < 3; ++i) write_w[i] = write.write[i];
        #pragma unroll
        for (int i = 0; i < kEach; ++i) {
            const float a0 = n0[i], a1 = n1[i], a2 = n2[i];
            n0[i] = mix_w[0] * a0 + mix_w[1] * a1 + mix_w[2] * a2 + write_w[0] * u[i];
            n1[i] = mix_w[3] * a0 + mix_w[4] * a1 + mix_w[5] * a2 + write_w[1] * u[i];
            n2[i] = mix_w[6] * a0 + mix_w[7] * a1 + mix_w[8] * a2 + write_w[2] * u[i];
        }
        #pragma unroll
        for (int i = 0; i < kEach; ++i) s0[256 * i] = n0[i], s1[256 * i] = n1[i], s2[256 * i] = n2[i];
    }
    __shared__ float smem[2][8];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const HcRead& to = p ? second : first;
        if (!to.out) return;
        const float w0 = to.read[0], w1 = to.read[1], w2 = to.read[2];
        float v[kEach], norm[kEach], sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < kEach; ++i) {
            v[i] = fmaf(w0, n0[i], fmaf(w1, n1[i], w2 * n2[i]));
            sum_sq = fmaf(v[i], v[i], sum_sq);
        }
        float* out = to.out + tok * kHcDim + threadIdx.x;
        __half* copy = to.copy16 ? reinterpret_cast<__half*>(to.copy16) + tok * to.copy_stride + threadIdx.x : nullptr;
        if (!to.norm) {
            #pragma unroll
            for (int i = 0; i < kEach; ++i) out[256 * i] = v[i];
            if (copy) {
                #pragma unroll
                for (int i = 0; i < kEach; ++i) copy[256 * i] = __float2half(v[i]);
            }
            continue;
        }
        #pragma unroll
        for (int i = 0; i < kEach; ++i) norm[i] = to.norm[threadIdx.x + 256 * i];
        const float scale = rsqrtf(block_sum256(sum_sq, smem[p]) / width + rms_eps);
        if (copy) {
            // The drafter's tap: the very values the target reads, rounded to FP16.
            #pragma unroll
            for (int i = 0; i < kEach; ++i) {
                const float value = v[i] * scale * norm[i];
                out[256 * i] = value;
                copy[256 * i] = __float2half(value);
            }
            continue;
        }
        #pragma unroll
        for (int i = 0; i < kEach; ++i) out[256 * i] = v[i] * scale * norm[i];
    }
}

void launch_hc_step(hipStream_t stream, float* streams, const HcWrite& write, const HcRead& first, const HcRead& second,
                    int32_t M, float rms_eps) {
    k_hc_step<<<M, 256, 0, stream>>>(streams, write, first, second, static_cast<float>(kHcDim), rms_eps);
}

// ============================================================================
// 3. Norms & Activations
// ============================================================================

template <bool Paired>
__global__ __launch_bounds__(256) void k_rmsnorm_f32(
    const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
    int32_t dim, float eps, const float * __restrict__ x2, const float * __restrict__ w2) {
    const int tok = blockIdx.x;
    const int half = Paired ? blockIdx.y : 0;
    if (half) {
        x = x2;
        w = w2;
    }
    const float * src = x + static_cast<size_t>(tok) * dim;
    float * dst = out + (static_cast<size_t>(tok) * (Paired ? 2 : 1) + half) * dim;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 256) {
        const float v = src[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_sum32(sum_sq);
    __shared__ float smem[8];
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum_sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = threadIdx.x < 8 ? smem[threadIdx.x] : 0.0f;
        s = warp_sum32(s);
        if (threadIdx.x == 0) smem[0] = rsqrtf(s / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float scale = smem[0];
    for (int d = threadIdx.x; d < dim; d += 256) {
        dst[d] = src[d] * scale * w[d];
    }
}

void launch_rmsnorm_f32(hipStream_t stream, const float * x, const float * w, float * out, int32_t M, int32_t dim, float eps) {
    k_rmsnorm_f32<false><<<M, 256, 0, stream>>>(x, w, out, dim, eps, nullptr, nullptr);
}

void launch_rmsnorm_pair_f32(hipStream_t stream, const float * x, const float * w,
                             const float * x2, const float * w2, float * out, int32_t M, int32_t dim, float eps) {
    k_rmsnorm_f32<true><<<dim3(M, 2), 256, 0, stream>>>(x, w, out, dim, eps, x2, w2);
}

__global__ __launch_bounds__(256) void k_layernorm_f32(
    const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ b,
    float * __restrict__ out, int32_t M, int32_t dim, float eps) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const float * src = x + static_cast<size_t>(tok) * dim;
    float * dst = out + static_cast<size_t>(tok) * dim;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 256) sum += src[d];
    sum = warp_sum32(sum);
    // The variance has its own slots: no barrier separates reading the mean from storing the variances.
    __shared__ float smem[8], s_var[8];
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = threadIdx.x < 8 ? smem[threadIdx.x] : 0.0f;
        s = warp_sum32(s);
        if (threadIdx.x == 0) smem[0] = s / static_cast<float>(dim);
    }
    __syncthreads();
    const float mean = smem[0];
    float var = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 256) {
        const float diff = src[d] - mean;
        var = fmaf(diff, diff, var);
    }
    var = warp_sum32(var);
    if ((threadIdx.x & 31) == 0) s_var[threadIdx.x >> 5] = var;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = threadIdx.x < 8 ? s_var[threadIdx.x] : 0.0f;
        s = warp_sum32(s);
        if (threadIdx.x == 0) s_var[0] = rsqrtf(s / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_std = s_var[0];
    for (int d = threadIdx.x; d < dim; d += 256) {
        dst[d] = (src[d] - mean) * inv_std * w[d] + b[d];
    }
}

void launch_layernorm_f32(
    hipStream_t stream, const float * x, const float * w, const float * b, float * out,
    int32_t M, int32_t dim, float eps) {
    k_layernorm_f32<<<dim3(M), 256, 0, stream>>>(x, w, b, out, M, dim, eps);
}

__global__ __launch_bounds__(256) void k_relu_clamp_sqr(float * __restrict__ x, int32_t count, float limit) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) x[i] = relu_clamp_sqr_dev(x[i], limit);
}

void launch_relu_clamp_sqr_inplace(hipStream_t stream, float * x, int32_t count, float limit) {
    k_relu_clamp_sqr<<<(count + 255) / 256, 256, 0, stream>>>(x, count, limit);
}

__global__ __launch_bounds__(256) void k_vec_add(const float * a, const float * b, float * out, int32_t count) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) out[i] = a[i] + b[i];
}

void launch_vec_add_f32(hipStream_t stream, const float * a, const float * b, float * out, int32_t count) {
    k_vec_add<<<(count + 255) / 256, 256, 0, stream>>>(a, b, out, count);
}

__global__ __launch_bounds__(256) void k_zero_f32(float * __restrict__ dst, int32_t count) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) dst[i] = 0.0f;
}

void launch_zero_f32(hipStream_t stream, float * dst, int32_t count) {
    k_zero_f32<<<(count + 255) / 256, 256, 0, stream>>>(dst, count);
}

__global__ __launch_bounds__(256) void k_reduce_local_rmsnorm_f32(
    const float * __restrict__ host_sum,
    const float * __restrict__ local_parts,
    int32_t n_local,
    const float * __restrict__ norm_w,
    float * __restrict__ out,
    int32_t dim,
    float eps) {
    // dim = 768 -> 3 elements per thread. The host sum comes over PCIe: ask for all of it at once.
    constexpr int kMost = 4;
    const int count = (dim - static_cast<int>(threadIdx.x) + 255) / 256;
    float vals[kMost];
    #pragma unroll
    for (int i = 0; i < kMost; ++i) vals[i] = i < count ? host_sum[threadIdx.x + 256 * i] : 0.0f;
    for (int j = 0; j < n_local; ++j) {
        const float* part = local_parts + static_cast<size_t>(j) * dim + threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kMost; ++i)
            if (i < count) vals[i] += part[256 * i];
    }
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMost; ++i) sum_sq = fmaf(vals[i], vals[i], sum_sq);
    sum_sq = warp_sum32(sum_sq);
    __shared__ float smem[8];
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum_sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
        s = warp_sum32(s);
        if (threadIdx.x == 0) smem[0] = rsqrtf(s / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float scale = smem[0];
    int idx = 0;
    for (int d = threadIdx.x; d < dim; d += 256) {
        out[d] = vals[idx++] * scale * norm_w[d];
    }
}

void launch_reduce_local_rmsnorm_f32(
    hipStream_t stream,
    const float * host_sum,
    const float * local_parts,
    int32_t n_local,
    const float * norm_w,
    float * out,
    int32_t dim,
    float eps) {
    k_reduce_local_rmsnorm_f32<<<1, 256, 0, stream>>>(host_sum, local_parts, n_local, norm_w, out, dim, eps);
}

// k_reduce_local_rmsnorm_f32 for each of M rows (block = row): row t starts from its host sum and adds its GPU 0 partials
// in rank order, the order a one-token decode adds them in, then normalizes exactly as that kernel does.
__global__ __launch_bounds__(256) void k_reduce_local_rmsnorm_rows(
    const float * __restrict__ host_sum,
    const float * __restrict__ local_parts,
    VerifyLocalMap map, int32_t k,
    const float * __restrict__ norm_w,
    float * __restrict__ out,
    int32_t dim,
    float eps) {
    constexpr int kMost = 4;
    const int row = blockIdx.x;
    host_sum += static_cast<size_t>(row) * dim;
    out += static_cast<size_t>(row) * dim;
    const int count = (dim - static_cast<int>(threadIdx.x) + 255) / 256;
    float vals[kMost];
    #pragma unroll
    for (int i = 0; i < kMost; ++i) vals[i] = i < count ? host_sum[threadIdx.x + 256 * i] : 0.0f;
    for (int r = 0; r < k; ++r) {
        const int j = map.index[row * k + r];
        if (j < 0) continue;
        const float* part = local_parts + static_cast<size_t>(j) * dim + threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kMost; ++i)
            if (i < count) vals[i] += part[256 * i];
    }
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMost; ++i) sum_sq = fmaf(vals[i], vals[i], sum_sq);
    sum_sq = warp_sum32(sum_sq);
    __shared__ float smem[8];
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum_sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
        s = warp_sum32(s);
        if (threadIdx.x == 0) smem[0] = rsqrtf(s / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float scale = smem[0];
    int idx = 0;
    for (int d = threadIdx.x; d < dim; d += 256) {
        out[d] = vals[idx++] * scale * norm_w[d];
    }
}

void launch_reduce_local_rmsnorm_rows(
    hipStream_t stream, const float * host_sum, const float * local_parts, const VerifyLocalMap & map, int32_t M,
    int32_t k, const float * norm_w, float * out, int32_t dim, float eps) {
    require_rows(M, "reduce rows");
    if (M * k > kVerifyRoutesMax || dim > 4 * 256) throw std::invalid_argument("NemoChonk reduce rows shape");
    k_reduce_local_rmsnorm_rows<<<M, 256, 0, stream>>>(host_sum, local_parts, map, k, norm_w, out, dim, eps);
}

// ============================================================================
// 4. Gated Delta Product (GDP / SSM): Conv1D + L2Norm + VGPR Rectangular Recurrence
// ============================================================================

// Normalize: also what k_l2norm_128 does to q and k, whose vectors of 128 lie within a block.
template <bool Snapshot, bool Normalize>
__global__ __launch_bounds__(256) void k_ssm_conv1d_silu(
    const float * __restrict__ q_in,   // [M, 3072]
    const float * __restrict__ k_in,   // [M, 9216]
    const float * __restrict__ v_in,   // [M, 4608]
    const float * __restrict__ conv_w, // [16896, 4]
    float * __restrict__ conv_state,   // [3, 16896]
    float * __restrict__ q_out,        // [M, 3072]
    float * __restrict__ k_out,        // [M, 9216]
    float * __restrict__ v_out,        // [M, 4608]
    int32_t M, float * __restrict__ snaps, size_t snap_stride) {
    constexpr int kC = 16896;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= kC) return;

    float h0 = conv_state[0 * kC + c];
    float h1 = conv_state[1 * kC + c];
    float h2 = conv_state[2 * kC + c];
    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    for (int t = 0; t < M; ++t) {
        float cur;
        if (c < 3072) {
            cur = q_in[static_cast<size_t>(t) * 3072 + c];
        } else if (c < 12288) {
            cur = k_in[static_cast<size_t>(t) * 9216 + (c - 3072)];
        } else {
            cur = v_in[static_cast<size_t>(t) * 4608 + (c - 12288)];
        }
        const float conv_val = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * cur)));
        float y = silu_dev(conv_val);
        h0 = h1;
        h1 = h2;
        h2 = cur;

        // Slot t holds the state after row t, which a verification that keeps t + 1 rows restores.
        if constexpr (Snapshot) {
            if (t + 1 < M) {
                float* snap = snaps + size_t(t) * snap_stride;
                snap[c] = h0;
                snap[kC + c] = h1;
                snap[2 * kC + c] = h2;
            }
        }

        if constexpr (Normalize) {
            if (c < 12288) {
                __shared__ float smem[2][256];
                smem[t & 1][threadIdx.x] = y;
                __syncthreads();
                const float* p = smem[t & 1] + (threadIdx.x & 128) + (threadIdx.x & 31);
                const float v0 = p[0], v1 = p[32], v2 = p[64], v3 = p[96];
                const float ss = warp_sum32(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                y *= rsqrtf(ss + 1e-6f);
            }
        }
        if (c < 3072) {
            q_out[static_cast<size_t>(t) * 3072 + c] = y;
        } else if (c < 12288) {
            k_out[static_cast<size_t>(t) * 9216 + (c - 3072)] = y;
        } else {
            v_out[static_cast<size_t>(t) * 4608 + (c - 12288)] = y;
        }
    }
    conv_state[0 * kC + c] = h0;
    conv_state[1 * kC + c] = h1;
    conv_state[2 * kC + c] = h2;
}

// L2 norm over contiguous 128-element vectors: x / sqrt(sum(x^2) + 1e-6f)
__global__ __launch_bounds__(128) void k_l2norm_128(float * __restrict__ x, int32_t n_vecs) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vec = blockIdx.x * 4 + warp;
    if (vec >= n_vecs) return;
    float * p = x + static_cast<size_t>(vec) * 128;
    float v0 = p[lane + 0];
    float v1 = p[lane + 32];
    float v2 = p[lane + 64];
    float v3 = p[lane + 96];
    const float ss = warp_sum32(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv = rsqrtf(ss + 1e-6f);
    p[lane + 0]  = v0 * inv;
    p[lane + 32] = v1 * inv;
    p[lane + 64] = v2 * inv;
    p[lane + 96] = v3 * inv;
}

void launch_ssm_conv1d_silu(
    hipStream_t stream,
    const float * q_in, const float * k_in, const float * v_in,
    const float * conv_w, float * conv_state,
    float * q_out, float * k_out, float * v_out, int32_t M, float * snaps, size_t snap_stride, bool normalize) {
    constexpr int blocks = (16896 + 255) / 256;
    if (normalize) {
        require_rows(M, "conv1d rows");
        if (snaps)
            k_ssm_conv1d_silu<true, true><<<blocks, 256, 0, stream>>>(
                q_in, k_in, v_in, conv_w, conv_state, q_out, k_out, v_out, M, snaps, snap_stride);
        else
            k_ssm_conv1d_silu<false, true><<<blocks, 256, 0, stream>>>(
                q_in, k_in, v_in, conv_w, conv_state, q_out, k_out, v_out, M, nullptr, 0);
        return;
    }
    if (snaps)
        k_ssm_conv1d_silu<true, false><<<blocks, 256, 0, stream>>>(
            q_in, k_in, v_in, conv_w, conv_state, q_out, k_out, v_out, M, snaps, snap_stride);
    else
        k_ssm_conv1d_silu<false, false><<<blocks, 256, 0, stream>>>(
            q_in, k_in, v_in, conv_w, conv_state, q_out, k_out, v_out, M, nullptr, 0);
    // L2 normalize q [M*24, 128] and k [M*72, 128]
    const int32_t nq = M * 24;
    const int32_t nk = M * 72;
    k_l2norm_128<<<(nq + 3) / 4, 128, 0, stream>>>(q_out, nq);
    k_l2norm_128<<<(nk + 3) / 4, 128, 0, stream>>>(k_out, nk);
}

__global__ __launch_bounds__(128) void k_gdp_alpha_beta(
    const float * __restrict__ alpha_raw,
    const float * __restrict__ dt_bias,
    const float * __restrict__ ssm_a,
    float * __restrict__ g_out,
    const float * __restrict__ beta_raw,
    float * __restrict__ beta_out,
    int32_t M, float decay_min) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    if (threadIdx.x < 24) {
        const int h = threadIdx.x;
        g_out[static_cast<size_t>(tok) * 24 + h] =
            gdp_log_decay(alpha_raw[static_cast<size_t>(tok) * 24 + h], dt_bias[h], ssm_a[h], decay_min);
    }
    if (threadIdx.x < 72) {
        const int i = threadIdx.x;
        const float b = beta_raw[static_cast<size_t>(tok) * 72 + i];
        beta_out[static_cast<size_t>(tok) * 72 + i] = gdp_beta(b);
    }
}

void launch_gdp_alpha_beta(
    hipStream_t stream,
    const float * alpha_raw, const float * dt_bias, const float * ssm_a, float * g_out,
    const float * beta_raw, float * beta_out, int32_t M, float decay_min) {
    k_gdp_alpha_beta<<<dim3(M), 128, 0, stream>>>(alpha_raw, dt_bias, ssm_a, g_out, beta_raw, beta_out, M, decay_min);
}

// 100% VGPR-resident rectangular GDP recurrence:
// State S has shape [24 heads, 64 v-rows, 128 k-cols].
// 1 warp (32 lanes) owns 1 (head h, v-row j) -> 4 floats/lane of S[h, j, 0..127].
// 4 warps/block -> grid = (16, 24) = 384 blocks of 128 threads!
template <bool Snapshot, bool Fused = false>
__global__ __launch_bounds__(128) void k_gdp_recurrence(
    const float * __restrict__ q,    // [M, 24, 128]
    const float * __restrict__ k,    // [M, 3, 24, 128]
    const float * __restrict__ v,    // [M, 3, 24, 64]
    const float * __restrict__ g,    // [M, 24]
    const float * __restrict__ beta, // [M, 3, 24]
    float * __restrict__ state,      // [24, 64, 128]
    float * __restrict__ out,        // [M, 24, 64]
    int32_t M, float * __restrict__ snaps, size_t snap_stride,
    const float* dt_bias, const float* ssm_a, float decay_min) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp; // 0..63
    const int h = blockIdx.y;            // 0..23
    if (j >= 64 || h >= 24) return;

    float * s_row = state + (static_cast<size_t>(h) * 64 + j) * 128;
    float s0 = s_row[lane + 0];
    float s1 = s_row[lane + 32];
    float s2 = s_row[lane + 64];
    float s3 = s_row[lane + 96];

    // Exact ggml_gated_delta_net scale = 1 / sqrt(S_v) where S_v = d = 128
    constexpr float kScale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    for (int t = 0; t < M; ++t) {
        // The four coefficients are shared by all lanes of a state row.
        float coeff = 0.f;
        float decay;
        if constexpr (Fused) {
            if (lane == 0)
                coeff = expf(gdp_log_decay(g[size_t(t) * 24 + h], dt_bias[h], ssm_a[h], decay_min));
            else if (lane <= 3)
                coeff = gdp_beta(beta[(size_t(t) * 3 + lane - 1) * 24 + h]);
            decay = __shfl(coeff, 0, 32);
        } else {
            decay = expf(g[static_cast<size_t>(t) * 24 + h]);
        }
        s0 *= decay;
        s1 *= decay;
        s2 *= decay;
        s3 *= decay;

        // 3 Householder updates (r = 3)
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float * kr = k + ((static_cast<size_t>(t) * 3 + r) * 24 + h) * 128;
            const float k0 = kr[lane + 0];
            const float k1 = kr[lane + 32];
            const float k2 = kr[lane + 64];
            const float k3 = kr[lane + 96];
            const float dot = warp_sum32(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float vj = v[((static_cast<size_t>(t) * 3 + r) * 24 + h) * 64 + j];
            const float bv = Fused ? __shfl(coeff, r + 1, 32) : beta[(static_cast<size_t>(t) * 3 + r) * 24 + h];
            const float delta = (vj - dot) * bv;
            s0 = fmaf(delta, k0, s0);
            s1 = fmaf(delta, k1, s1);
            s2 = fmaf(delta, k2, s2);
            s3 = fmaf(delta, k3, s3);
        }

        // Read output on last step
        const float * qr = q + (static_cast<size_t>(t) * 24 + h) * 128;
        const float o = warp_sum32(fmaf(s0, qr[lane + 0],
                                   fmaf(s1, qr[lane + 32],
                                   fmaf(s2, qr[lane + 64], s3 * qr[lane + 96])))) * kScale;
        if (lane == 0) {
            out[(static_cast<size_t>(t) * 24 + h) * 64 + j] = o;
        }
        if constexpr (Snapshot) {
            if (t + 1 < M) {
                float * snap = snaps + size_t(t) * snap_stride + (static_cast<size_t>(h) * 64 + j) * 128;
                snap[lane + 0] = s0;
                snap[lane + 32] = s1;
                snap[lane + 64] = s2;
                snap[lane + 96] = s3;
            }
        }
    }

    s_row[lane + 0]  = s0;
    s_row[lane + 32] = s1;
    s_row[lane + 64] = s2;
    s_row[lane + 96] = s3;
}

void launch_gdp_recurrence(
    hipStream_t stream,
    const float * q, const float * k, const float * v,
    const float * g, const float * beta,
    float * state, float * out, int32_t M, float * snaps, size_t snap_stride) {
    dim3 grid(16, 24);
    if (snaps)
        k_gdp_recurrence<true><<<grid, 128, 0, stream>>>(q, k, v, g, beta, state, out, M, snaps, snap_stride,
                                                         nullptr, nullptr, 0.f);
    else
        k_gdp_recurrence<false><<<grid, 128, 0, stream>>>(q, k, v, g, beta, state, out, M, nullptr, 0,
                                                          nullptr, nullptr, 0.f);
}

void launch_gdp_recurrence_fused(
    hipStream_t stream, const float* q, const float* k, const float* v,
    const float* alpha_raw, const float* beta_raw, const float* dt_bias, const float* ssm_a,
    float decay_min, float* state, float* out, int32_t M, float* snaps, size_t snap_stride) {
    const dim3 grid(16, 24);
    if (snaps)
        k_gdp_recurrence<true, true><<<grid, 128, 0, stream>>>(
            q, k, v, alpha_raw, beta_raw, state, out, M, snaps, snap_stride, dt_bias, ssm_a, decay_min);
    else
        k_gdp_recurrence<false, true><<<grid, 128, 0, stream>>>(
            q, k, v, alpha_raw, beta_raw, state, out, M, nullptr, 0, dt_bias, ssm_a, decay_min);
}

// Per-head (64-dim) RMSNorm after gating: rms_norm(gdp_out * silu(gate), 1e-5) * ssm_norm
__global__ __launch_bounds__(128) void k_gdp_gate_rmsnorm(
    const float * __restrict__ gdp_out,
    const float * __restrict__ gate,
    const float * __restrict__ ssm_norm,
    float * __restrict__ out,
    int32_t M, float rms_eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.x * 4 + warp; // 0..23
    const int tok = blockIdx.y;
    if (head >= 24 || tok >= M) return;

    const size_t off = static_cast<size_t>(tok) * 1536 + head * 64;
    const float a0 = gdp_out[off + lane]      * silu_dev(gate[off + lane]);
    const float a1 = gdp_out[off + lane + 32] * silu_dev(gate[off + lane + 32]);
    const float ss = warp_sum32(a0 * a0 + a1 * a1);
    const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_eps);
    out[off + lane]      = a0 * inv * ssm_norm[head * 64 + lane];
    out[off + lane + 32] = a1 * inv * ssm_norm[head * 64 + lane + 32];
}

void launch_gdp_gate_rmsnorm(
    hipStream_t stream,
    const float * gdp_out, const float * gate, const float * ssm_norm,
    float * out, int32_t M, float rms_eps) {
    dim3 grid(6, M); // 6 * 4 = 24 heads
    k_gdp_gate_rmsnorm<<<grid, 128, 0, stream>>>(gdp_out, gate, ssm_norm, out, M, rms_eps);
}

// ============================================================================
// 5. Sparse-Indexer NoPE MQA (16 Q heads, 1 KV head, D=256, scale=1/16)
// ============================================================================

// Store one 256-value row; each wave owns one 32-value Q8 group. q8_cells = 0 selects FP16 (see kernels.hpp).
template <bool Q8>
__device__ __forceinline__ void mqa_store_value(void * cache, size_t cell, size_t q8_cells, int d, float x) {
    if constexpr (Q8) {
        const uint16_t scale = rdna4::kvq8::encode_scale(warp_max32(fabsf(x)));
        auto * bytes = static_cast<unsigned char *>(cache);
        reinterpret_cast<int8_t *>(bytes)[cell * 256 + d] =
            rdna4::kvq8::encode_value(x, rdna4::kvq8::inverse_scale(scale));
        if ((d & 31) == 0)
            reinterpret_cast<uint16_t *>(bytes + rdna4::kvq8::scale_offset(q8_cells, 256))[cell * 8 + (d >> 5)] = scale;
    } else {
        static_cast<uint16_t *>(cache)[cell * 256 + d] = f32_to_fp16_dev(x);
    }
}

// 8 values at d (a multiple of 8) of one cached row as packed FP16.
template <bool Q8>
__device__ __forceinline__ uint4 mqa_load8(const void * cache, size_t cell, size_t q8_cells, int d) {
    const auto * bytes = static_cast<const unsigned char *>(cache);
    if constexpr (Q8) {
        const uint2 codes = *reinterpret_cast<const uint2 *>(bytes + cell * 256 + d);
        const uint16_t scale =
            reinterpret_cast<const uint16_t *>(bytes + rdna4::kvq8::scale_offset(q8_cells, 256))[cell * 8 + (d >> 5)];
        return rdna4::kvq8::expand8_fp16(codes, scale);
    } else {
        return *reinterpret_cast<const uint4 *>(bytes + (cell * 256 + d) * 2);
    }
}

template <bool Q8>
__global__ __launch_bounds__(256) void k_mqa_kv_store(
    const float * __restrict__ k_in, const float * __restrict__ v_in,
    void * __restrict__ k_cache, void * __restrict__ v_cache, int32_t q8_cells,
    int32_t pos, int32_t M, const DecodeStepArgs* step) {
    if (step) pos = step->pos;
    const int tok = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    if (tok >= M) return;
    const size_t src = static_cast<size_t>(tok) * 256 + d;
    const size_t cell = static_cast<size_t>(pos + tok);
    mqa_store_value<Q8>(k_cache, cell, q8_cells, d, k_in[src]);
    mqa_store_value<Q8>(v_cache, cell, q8_cells, d, v_in[src]);
}

void launch_mqa_kv_store(
    hipStream_t stream,
    const float * k_in, const float * v_in,
    void * k_cache, void * v_cache, int32_t q8_cells, int32_t pos, int32_t M, const DecodeStepArgs* step) {
    if (q8_cells > 0)
        k_mqa_kv_store<true><<<dim3(M), 256, 0, stream>>>(k_in, v_in, k_cache, v_cache, q8_cells, pos, M, step);
    else
        k_mqa_kv_store<false><<<dim3(M), 256, 0, stream>>>(k_in, v_in, k_cache, v_cache, 0, pos, M, step);
}

__global__ __launch_bounds__(128) void k_indexer_k_store_f16(
    const float * __restrict__ ik_raw,
    const float * __restrict__ norm_w,
    const float * __restrict__ norm_b,
    uint16_t * __restrict__ idx_k_cache,
    int32_t pos, int32_t M, float ln_eps, const DecodeStepArgs* step) {
    if (step) pos = step->pos;
    const int tok = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    if (tok >= M) return;
    const float v = ik_raw[static_cast<size_t>(tok) * 128 + d];
    float sum = warp_sum32(v);
    // The variance has its own slots: no barrier separates reading the sums from storing the variances.
    __shared__ float smem[4], s_var[4];
    if ((d & 31) == 0) smem[d >> 5] = sum;
    __syncthreads();
    const float mean = (smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / 128.0f);
    const float diff = v - mean;
    float vs = warp_sum32(diff * diff);
    if ((d & 31) == 0) s_var[d >> 5] = vs;
    __syncthreads();
    const float inv_std = rsqrtf((s_var[0] + s_var[1] + s_var[2] + s_var[3]) * (1.0f / 128.0f) + ln_eps);
    const float normed = diff * inv_std * norm_w[d] + norm_b[d];
    idx_k_cache[static_cast<size_t>(pos + tok) * 128 + d] = f32_to_fp16_dev(normed);
}

void launch_indexer_k_store_f16(
    hipStream_t stream,
    const float * ik_raw, const float * norm_w, const float * norm_b,
    uint16_t * idx_k_cache, int32_t pos, int32_t M, float ln_eps, const DecodeStepArgs* step) {
    k_indexer_k_store_f16<<<dim3(M), 128, 0, stream>>>(ik_raw, norm_w, norm_b, idx_k_cache, pos, M, ln_eps, step);
}

using fp16x8 = _Float16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ f32x8 nc_wmma_f32_16x16x16_f16(fp16x8 a, fp16x8 b, f32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

// Compute Lightning Indexer scores for decode / small M (M < 16):
// Caches iq[tok, 4, 128] + iw[tok, 4] ONCE in LDS per block of 256 threads (8 warps),
// each warp scores 8 keys (64 keys/block) with vectorized uint2 FP16 loads!
__global__ __launch_bounds__(256) void k_indexer_scores_small(
    const float * __restrict__ iq,        // [M, 4, 128]
    const float * __restrict__ iw,        // [M, 4]
    const uint16_t * __restrict__ idx_k,  // [ctx, 128] FP16
    float * __restrict__ scores,          // [M, max_kv]
    int32_t pos, int32_t M, int32_t max_kv, const DecodeStepArgs* step) {
    if (step) {
        pos = step->pos;
        max_kv = pos + M;
    }
    if (blockIdx.x * 64 >= max_kv) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = blockIdx.y;
    if (tok >= M) return;

    constexpr float kWScale = 0.04419417382415922f; // 1.0f / sqrtf(4 * 128 = 512)
    __shared__ float sQ[4][128];
    __shared__ float sW[4];
    const float * qbase = iq + static_cast<size_t>(tok) * 512;
    sQ[tid >> 7][tid & 127] = qbase[tid];
    sQ[(tid + 256) >> 7][(tid + 256) & 127] = qbase[tid + 256];
    if (tid < 4) sW[tid] = iw[static_cast<size_t>(tok) * 4 + tid] * kWScale;
    __syncthreads();

    const int d0 = lane * 4;
    const float q00 = sQ[0][d0 + 0], q01 = sQ[0][d0 + 1], q02 = sQ[0][d0 + 2], q03 = sQ[0][d0 + 3];
    const float q10 = sQ[1][d0 + 0], q11 = sQ[1][d0 + 1], q12 = sQ[1][d0 + 2], q13 = sQ[1][d0 + 3];
    const float q20 = sQ[2][d0 + 0], q21 = sQ[2][d0 + 1], q22 = sQ[2][d0 + 2], q23 = sQ[2][d0 + 3];
    const float q30 = sQ[3][d0 + 0], q31 = sQ[3][d0 + 1], q32 = sQ[3][d0 + 2], q33 = sQ[3][d0 + 3];
    const float w0 = sW[0], w1 = sW[1], w2 = sW[2], w3 = sW[3];

    // A bounded graph grid strides over the live KV tiles using the captured LDS query.
    for (int tile = blockIdx.x * 64; tile < max_kv; tile += gridDim.x * 64) {
        const int ik_base = tile + warp * 8;
        const int causal_lim = pos + tok;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int ik = ik_base + step;
            if (ik >= max_kv) break;
            if (ik > causal_lim) {
                if (lane == 0) scores[static_cast<size_t>(tok) * max_kv + ik] = -1e30f;
                continue;
            }
            const uint2 k2 = *reinterpret_cast<const uint2 *>(idx_k + static_cast<size_t>(ik) * 128 + d0);
            const float k0 = fp16_to_f32_dev(k2.x & 0xFFFFu);
            const float k1 = fp16_to_f32_dev(k2.x >> 16);
            const float k2f = fp16_to_f32_dev(k2.y & 0xFFFFu);
            const float k3 = fp16_to_f32_dev(k2.y >> 16);

            const float d_0 = warp_sum32(fmaf(q00, k0, fmaf(q01, k1, fmaf(q02, k2f, q03 * k3))));
            const float d_1 = warp_sum32(fmaf(q10, k0, fmaf(q11, k1, fmaf(q12, k2f, q13 * k3))));
            const float d_2 = warp_sum32(fmaf(q20, k0, fmaf(q21, k1, fmaf(q22, k2f, q23 * k3))));
            const float d_3 = warp_sum32(fmaf(q30, k0, fmaf(q31, k1, fmaf(q32, k2f, q33 * k3))));
            if (lane == 0) {
                scores[static_cast<size_t>(tok) * max_kv + ik] =
                    fmaxf(d_0, 0.0f) * w0 + fmaxf(d_1, 0.0f) * w1 +
                    fmaxf(d_2, 0.0f) * w2 + fmaxf(d_3, 0.0f) * w3;
            }
        }
    }
}

// Compute Lightning Indexer scores for prefill (M >= 16) via RDNA4 WMMA FP16->FP32:
// Grid: ((max_kv + 15) / 16, (M + 15) / 16), Block: 128 (4 warps = 4 indexer heads sharing 16 K vectors!)
__global__ __launch_bounds__(128) void k_indexer_scores_wmma(
    const float * __restrict__ iq,        // [M, 4, 128]
    const float * __restrict__ iw,        // [M, 4]
    const uint16_t * __restrict__ idx_k,  // [ctx, 128] FP16
    float * __restrict__ scores,          // [M, max_kv]
    int32_t pos, int32_t M, int32_t max_kv) {
    const int k0 = blockIdx.x * 16;
    const int q0 = blockIdx.y * 16;
    if (k0 >= max_kv || q0 >= M) return;

    const int tid = threadIdx.x;
    const int h = tid >> 5;       // 0..3 (indexer head)
    const int lane = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int q_base = lane_h * 8;

    // Early skip for completely future (non-causal) tiles
    const int max_causal = pos + min(M - 1, q0 + 15);
    if (k0 > max_causal) {
        for (int idx = tid; idx < 256; idx += 128) {
            const int qr = q0 + (idx >> 4);
            const int kc = k0 + (idx & 15);
            if (qr < M && kc < max_kv) scores[static_cast<size_t>(qr) * max_kv + kc] = -1e30f;
        }
        return;
    }

    __shared__ __align__(16) uint16_t sK[16][136];
    __shared__ float sHead[4][16][16];

    // 128 threads load 16 x 128 FP16s = 256 uint4s (2 uint4s/thread)
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int idx = tid + rep * 128; // 0..255
        const int rk = idx >> 4;         // 0..15
        const int dk = (idx & 15) * 8;   // 0,8,...,120
        uint4 v = make_uint4(0, 0, 0, 0);
        if (k0 + rk < max_kv) {
            v = *reinterpret_cast<const uint4 *>(idx_k + static_cast<size_t>(k0 + rk) * 128 + dk);
        }
        *reinterpret_cast<uint4 *>(&sK[rk][dk]) = v;
    }
    __syncthreads();

    f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int qm = q0 + lane_i;
    const float * qrow = (qm < M) ? (iq + (static_cast<size_t>(qm) * 4 + h) * 128) : nullptr;

    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int dk = kt * 16 + lane_h * 8;
        fp16x8 qf{};
        if (qrow) {
            const float4 f0 = *reinterpret_cast<const float4 *>(qrow + dk);
            const float4 f1 = *reinterpret_cast<const float4 *>(qrow + dk + 4);
            qf[0] = static_cast<_Float16>(f0.x); qf[1] = static_cast<_Float16>(f0.y);
            qf[2] = static_cast<_Float16>(f0.z); qf[3] = static_cast<_Float16>(f0.w);
            qf[4] = static_cast<_Float16>(f1.x); qf[5] = static_cast<_Float16>(f1.y);
            qf[6] = static_cast<_Float16>(f1.z); qf[7] = static_cast<_Float16>(f1.w);
        }
        fp16x8 kf;
        __builtin_memcpy(&kf, &sK[lane_i][dk], 16);
        acc = nc_wmma_f32_16x16x16_f16(qf, kf, acc);
    }

    constexpr float kWScale = 0.04419417382415922f; // 1.0f / sqrtf(512)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = q0 + q_base + i;
        const float w = (qr < M) ? (iw[static_cast<size_t>(qr) * 4 + h] * kWScale) : 0.0f;
        sHead[h][q_base + i][lane_i] = fmaxf(acc[i], 0.0f) * w;
    }
    __syncthreads();

    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int idx = tid + rep * 128;
        const int lr = idx >> 4;
        const int lc = idx & 15;
        const int qr = q0 + lr;
        const int kc = k0 + lc;
        if (qr < M && kc < max_kv) {
            scores[static_cast<size_t>(qr) * max_kv + kc] = (kc > pos + qr)
                ? -1e30f
                : (sHead[0][lr][lc] + sHead[1][lr][lc] + sHead[2][lr][lc] + sHead[3][lr][lc]);
        }
    }
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exact, 100% deterministic top-K selector using 4-pass 256-bin radix selection + ballot prefix-sum compaction.
// Outputs dst[0..top_k-1] in strictly ascending index order (zero atomicAdd race, bit-exact across resets!).
__global__ __launch_bounds__(256) void k_indexer_select_topk(
    const float * __restrict__ scores, // [M, max_kv]
    int32_t * __restrict__ out_idx,    // [M, top_k]
    int32_t pos, int32_t M, int32_t max_kv, int32_t top_k, const DecodeStepArgs* step) {
    if (step) {
        pos = step->pos;
        max_kv = pos + M;
    }
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int kv_len = pos + tok + 1;
    const float * sc = scores + static_cast<size_t>(tok) * max_kv;
    int32_t * dst = out_idx + static_cast<size_t>(tok) * top_k;

    if (kv_len <= top_k) {
        for (int i = tid; i < top_k; i += 256) {
            dst[i] = (i < kv_len) ? i : -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ int32_t s_chosen, s_need;
    __shared__ int32_t s_weq[8], s_wkeep[8], s_out_pos, s_ties_rem;

    uint32_t prefix = 0u;
    int32_t need = top_k;

    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = tid; i < kv_len; i += 256) {
            const uint32_t k = float_to_sortable_u32(sc[i]);
            if ((k & mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t rem = need;
            int32_t chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = static_cast<int32_t>(s_hist[b]);
                if (c >= rem) { chosen = b; break; }
                rem -= c;
            }
            s_chosen = chosen;
            s_need = rem;
        }
        __syncthreads();
        prefix |= (static_cast<uint32_t>(s_chosen) << shift);
        need = s_need;
    }

    const uint32_t thresh_key = prefix;
    if (tid == 0) {
        s_out_pos = 0;
        s_ties_rem = need;
    }
    __syncthreads();

    const uint32_t lane_lt_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    for (int base = 0; base < kv_len; base += 256) {
        const int i = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (i < kv_len) {
            const uint32_t k = float_to_sortable_u32(sc[i]);
            is_gt = (k > thresh_key);
            is_eq = (k == thresh_key);
        }

        const uint32_t eq_mask = static_cast<uint32_t>(__ballot(is_eq));
        const int32_t eq_rank_in_warp = __popc(eq_mask & lane_lt_mask);
        if (lane == 0) s_weq[wid] = __popc(eq_mask);
        __syncthreads();

        int32_t eq_off = 0, tot_eq = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) eq_off += s_weq[w];
            tot_eq += s_weq[w];
        }
        const bool keep = is_gt || (is_eq && (eq_off + eq_rank_in_warp) < s_ties_rem);

        const uint32_t keep_mask = static_cast<uint32_t>(__ballot(keep));
        const int32_t keep_rank_in_warp = __popc(keep_mask & lane_lt_mask);
        if (lane == 0) s_wkeep[wid] = __popc(keep_mask);
        __syncthreads();

        int32_t keep_off = 0, tot_keep = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) keep_off += s_wkeep[w];
            tot_keep += s_wkeep[w];
        }
        if (keep) {
            const int32_t slot = s_out_pos + keep_off + keep_rank_in_warp;
            if (slot < top_k) dst[slot] = i;
        }
        __syncthreads();
        if (tid == 0) {
            s_out_pos += tot_keep;
            s_ties_rem = max(0, s_ties_rem - tot_eq);
        }
        __syncthreads();
    }
}

// ---- Multi-workgroup deterministic top-K (long rows). Algorithm and contract: topk_select.hpp ----
// Every early return below depends only on block-uniform values, so no barrier is skipped by part of a block.

__device__ __forceinline__ void topk_row_span(int32_t kv_len, int32_t nb, int32_t bx, int32_t & start, int32_t & end) {
    const int32_t per = (kv_len + nb - 1) / nb;
    const int32_t chunk = (per + topk::kBlockThreads - 1) / topk::kBlockThreads * topk::kBlockThreads;
    start = bx * chunk;
    end = min(kv_len, start + chunk);
}

// Level histogram: grid (nb, M). LDS histogram of the level's key bits over the keys still in the
// cutoff group, flushed with one global atomicAdd per non-zero bin (integer adds: order independent).
template <int LEVEL>
__global__ __launch_bounds__(256) void k_topk_hist(
    const float * __restrict__ scores,          // [M, max_kv]
    uint32_t * __restrict__ ghist,              // [kMaxRows, kBins], zero on entry
    const topk::RowState * __restrict__ state,  // [kMaxRows]
    int32_t pos, int32_t M, int32_t max_kv, int32_t top_k, const DecodeStepArgs* step) {
    constexpr int SHIFT = topk::kLevelShift[LEVEL];
    constexpr uint32_t NBINS = topk::kLevelBins[LEVEL];
    if (step) {
        pos = step->pos;
        max_kv = pos + M;
    }
    const int row = blockIdx.y;
    if (row >= M) return;
    const int32_t kv_len = pos + row + 1;
    if (kv_len <= top_k) return;
    uint32_t prefix = 0u, mask = 0u;
    if constexpr (LEVEL > 0) {
        const topk::RowState st = state[row];
        if (st.done) return;
        prefix = st.prefix;
        mask = st.mask;
    }
    const int tid = threadIdx.x;
    __shared__ uint32_t s_hist[NBINS];
    for (uint32_t b = tid; b < NBINS; b += 256) s_hist[b] = 0u;
    __syncthreads();

    int32_t start, end;
    topk_row_span(kv_len, gridDim.x, blockIdx.x, start, end);
    const float * sc = scores + static_cast<size_t>(row) * max_kv;
    for (int32_t i = start + tid; i < end; i += 256) {
        const uint32_t k = float_to_sortable_u32(sc[i]);
        if ((k & mask) == prefix) atomicAdd(&s_hist[(k >> SHIFT) & (NBINS - 1u)], 1u);
    }
    __syncthreads();
    uint32_t * gh = ghist + static_cast<size_t>(row) * topk::kBins;
    for (uint32_t b = tid; b < NBINS; b += 256) {
        const uint32_t c = s_hist[b];
        if (c) atomicAdd(&gh[b], c);
    }
}

// Level cutoff: grid (M), one block per row. Finds the bin holding the need-th largest key of the
// cutoff group, narrows the row state and clears the histogram row (scratch stays zero between uses).
template <int LEVEL>
__global__ __launch_bounds__(256) void k_topk_cutoff(
    uint32_t * __restrict__ ghist,
    topk::RowState * __restrict__ state,
    int32_t pos, int32_t M, int32_t top_k, const DecodeStepArgs* step) {
    constexpr int SHIFT = topk::kLevelShift[LEVEL];
    constexpr uint32_t NBINS = topk::kLevelBins[LEVEL];
    constexpr int PER = static_cast<int>(NBINS) / 256;
    if (step) pos = step->pos;
    const int row = blockIdx.x;
    if (row >= M) return;
    const int32_t kv_len = pos + row + 1;
    if (kv_len <= top_k) return;
    topk::RowState st{0u, 0u, top_k, 0};
    if constexpr (LEVEL > 0) {
        st = state[row];
        if (st.done) return;
    }
    const int tid = threadIdx.x;
    uint32_t * gh = ghist + static_cast<size_t>(row) * topk::kBins;
    const int base = tid * PER;
    uint32_t c[PER];
    uint32_t sum = 0u;
    #pragma unroll
    for (int j = 0; j < PER; ++j) {
        c[j] = gh[base + j];
        sum += c[j];
    }
    #pragma unroll
    for (int j = 0; j < PER; ++j) gh[base + j] = 0u;

    // Inclusive suffix scan over threads: s_scan[t] = sum of bins owned by threads >= t.
    __shared__ uint32_t s_scan[256];
    s_scan[tid] = sum;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const uint32_t v = (tid + off < 256) ? s_scan[tid + off] : 0u;
        __syncthreads();
        s_scan[tid] += v;
        __syncthreads();
    }
    const uint32_t need = static_cast<uint32_t>(st.need);
    const uint32_t above = s_scan[tid] - sum;   // keys in bins owned by higher threads
    // The group holds >= need keys and the suffix sums are monotonic, so exactly one thread owns the cutoff bin.
    if (above < need && above + sum >= need) {
        uint32_t rem = need - above;
        int chosen = 0;
        uint32_t chosen_count = 0u;
        bool found = false;
        #pragma unroll
        for (int j = PER - 1; j >= 0; --j) {   // static register indexing (no scratch spill)
            if (!found) {
                if (c[j] >= rem) { chosen = j; chosen_count = c[j]; found = true; }
                else rem -= c[j];
            }
        }
        topk::RowState out;
        out.prefix = st.prefix | (static_cast<uint32_t>(base + chosen) << SHIFT);
        out.mask = st.mask | ((NBINS - 1u) << SHIFT);
        out.need = static_cast<int32_t>(rem);
        out.done = (LEVEL == 2 || chosen_count == rem) ? 1 : 0;
        state[row] = out;
    }
}

// Per-chunk counts of keys above / inside the final cutoff group: grid (nb, M).
__global__ __launch_bounds__(256) void k_topk_count(
    const float * __restrict__ scores,
    const topk::RowState * __restrict__ state,
    topk::ChunkCount * __restrict__ counts,     // [kMaxRows, kMaxBlocks]
    int32_t pos, int32_t M, int32_t max_kv, int32_t top_k, const DecodeStepArgs* step) {
    if (step) {
        pos = step->pos;
        max_kv = pos + M;
    }
    const int row = blockIdx.y;
    if (row >= M) return;
    const int32_t kv_len = pos + row + 1;
    if (kv_len <= top_k) return;
    const topk::RowState st = state[row];
    const int tid = threadIdx.x;
    __shared__ int32_t s_gt, s_eq;
    if (tid == 0) { s_gt = 0; s_eq = 0; }
    __syncthreads();
    int32_t start, end;
    topk_row_span(kv_len, gridDim.x, blockIdx.x, start, end);
    const float * sc = scores + static_cast<size_t>(row) * max_kv;
    int32_t gt = 0, eq = 0;
    for (int32_t i = start + tid; i < end; i += 256) {
        const uint32_t k = float_to_sortable_u32(sc[i]) & st.mask;
        gt += (k > st.prefix);
        eq += (k == st.prefix);
    }
    if (gt) atomicAdd(&s_gt, gt);
    if (eq) atomicAdd(&s_eq, eq);
    __syncthreads();
    if (tid == 0) counts[static_cast<size_t>(row) * topk::kMaxBlocks + blockIdx.x] = topk::ChunkCount{s_gt, s_eq};
}

// Ordered emit: grid (nb, M). Chunk b writes at gt_before + min(eq_before, need) with the same
// ballot compaction as k_indexer_select_topk, so the row is ascending and ties keep the smallest indices.
__global__ __launch_bounds__(256) void k_topk_emit(
    const float * __restrict__ scores,
    const topk::RowState * __restrict__ state,
    const topk::ChunkCount * __restrict__ counts,
    int32_t * __restrict__ out_idx,             // [M, top_k]
    int32_t pos, int32_t M, int32_t max_kv, int32_t top_k, const DecodeStepArgs* step) {
    if (step) {
        pos = step->pos;
        max_kv = pos + M;
    }
    const int row = blockIdx.y;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int32_t kv_len = pos + row + 1;
    int32_t * dst = out_idx + static_cast<size_t>(row) * top_k;
    if (kv_len <= top_k) {
        for (int32_t i = blockIdx.x * 256 + tid; i < top_k; i += gridDim.x * 256) dst[i] = (i < kv_len) ? i : -1;
        return;
    }
    const topk::RowState st = state[row];
    const topk::ChunkCount * rc = counts + static_cast<size_t>(row) * topk::kMaxBlocks;
    const topk::ChunkCount mine = rc[blockIdx.x];
    __shared__ int32_t s_gt_base, s_eq_base;
    __shared__ int32_t s_weq[8], s_wkeep[8], s_out_pos, s_eq_seen;
    if (tid == 0) {
        int32_t g = 0, e = 0;
        for (unsigned b = 0; b < blockIdx.x; ++b) { g += rc[b].gt; e += rc[b].eq; }
        s_gt_base = g;
        s_eq_base = e;
    }
    __syncthreads();
    const int32_t eq_base = s_eq_base;
    if (mine.gt == 0 && (mine.eq == 0 || eq_base >= st.need)) return;   // nothing kept in this chunk
    if (tid == 0) {
        s_out_pos = s_gt_base + min(eq_base, st.need);
        s_eq_seen = eq_base;
    }
    __syncthreads();

    int32_t start, end;
    topk_row_span(kv_len, gridDim.x, blockIdx.x, start, end);
    const float * sc = scores + static_cast<size_t>(row) * max_kv;
    const uint32_t lane_lt_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    for (int32_t tile = start; tile < end; tile += 256) {
        const int32_t i = tile + tid;
        bool is_gt = false, is_eq = false;
        if (i < end) {
            const uint32_t k = float_to_sortable_u32(sc[i]) & st.mask;
            is_gt = (k > st.prefix);
            is_eq = (k == st.prefix);
        }
        const uint32_t eq_mask = static_cast<uint32_t>(__ballot(is_eq));
        const int32_t eq_rank_in_warp = __popc(eq_mask & lane_lt_mask);
        if (lane == 0) s_weq[wid] = __popc(eq_mask);
        __syncthreads();
        int32_t eq_off = 0, tot_eq = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) eq_off += s_weq[w];
            tot_eq += s_weq[w];
        }
        const bool keep = is_gt || (is_eq && (s_eq_seen + eq_off + eq_rank_in_warp) < st.need);
        const uint32_t keep_mask = static_cast<uint32_t>(__ballot(keep));
        const int32_t keep_rank_in_warp = __popc(keep_mask & lane_lt_mask);
        if (lane == 0) s_wkeep[wid] = __popc(keep_mask);
        __syncthreads();
        int32_t keep_off = 0, tot_keep = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) keep_off += s_wkeep[w];
            tot_keep += s_wkeep[w];
        }
        if (keep) {
            const int32_t slot = s_out_pos + keep_off + keep_rank_in_warp;
            if (slot < top_k) dst[slot] = i;
        }
        __syncthreads();
        if (tid == 0) {
            s_out_pos += tot_keep;
            s_eq_seen += tot_eq;
        }
        __syncthreads();
    }
}

static bool topk_multi_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("MOFU_NEMO_TOPK_MULTI");
        return !(v && v[0] == '0');
    }();
    return enabled;
}

void launch_indexer_topk(
    hipStream_t stream,
    const float * iq, const float * iw, const uint16_t * idx_k,
    int32_t * out_indices, float * score_scratch,
    int32_t pos, int32_t M, int32_t top_k, const DecodeStepArgs* step, int32_t context,
    void * select_scratch, const std::function<void()> & scored) {
    const int32_t max_kv = pos + M;
    if (M >= 16) {
        dim3 grid((max_kv + 15) / 16, (M + 15) / 16);
        k_indexer_scores_wmma<<<grid, 128, 0, stream>>>(iq, iw, idx_k, score_scratch, pos, M, max_kv);
    } else {
        const int tiles = step ? std::min(256, (context + 63) / 64) : (max_kv + 63) / 64;
        dim3 grid(tiles, M);
        k_indexer_scores_small<<<grid, 256, 0, stream>>>(iq, iw, idx_k, score_scratch, pos, M, max_kv, step);
    }
    if (scored) scored();
    // Graph steps replay with a device-side pos, so the path and grid depend only on the static context.
    const int32_t span = step ? context : max_kv;
    const bool multi = select_scratch && top_k > 0 && M <= topk::kMaxRows && (!step || M <= kVerifyMax) &&
                       span > topk::kMultiMinKv && topk_multi_enabled();
    if (!multi) {
        k_indexer_select_topk<<<dim3(M), 256, 0, stream>>>(score_scratch, out_indices, pos, M, max_kv, top_k, step);
        return;
    }
    auto * bytes = static_cast<unsigned char *>(select_scratch);
    auto * ghist = reinterpret_cast<uint32_t *>(bytes);
    auto * state = reinterpret_cast<topk::RowState *>(bytes + topk::kStateOffset);
    auto * counts = reinterpret_cast<topk::ChunkCount *>(bytes + topk::kCountOffset);
    const int nb = step ? topk::kMaxBlocks : topk::blocks_per_row(M);
    const dim3 rows_grid(nb, M);
    k_topk_hist<0><<<rows_grid, 256, 0, stream>>>(score_scratch, ghist, state, pos, M, max_kv, top_k, step);
    k_topk_cutoff<0><<<dim3(M), 256, 0, stream>>>(ghist, state, pos, M, top_k, step);
    k_topk_hist<1><<<rows_grid, 256, 0, stream>>>(score_scratch, ghist, state, pos, M, max_kv, top_k, step);
    k_topk_cutoff<1><<<dim3(M), 256, 0, stream>>>(ghist, state, pos, M, top_k, step);
    k_topk_hist<2><<<rows_grid, 256, 0, stream>>>(score_scratch, ghist, state, pos, M, max_kv, top_k, step);
    k_topk_cutoff<2><<<dim3(M), 256, 0, stream>>>(ghist, state, pos, M, top_k, step);
    k_topk_count<<<rows_grid, 256, 0, stream>>>(score_scratch, state, counts, pos, M, max_kv, top_k, step);
    k_topk_emit<<<rows_grid, 256, 0, stream>>>(score_scratch, state, counts, out_indices, pos, M, max_kv, top_k, step);
}

// NoPE MQA FlashAttention (D=256, 16 Q heads, 1 KV head, scale=1/16):
// 256 threads = 8 warps, each warp holds 2 Q heads -> ALL 16 Q heads in ONE block sharing 1 KV read!
// 8-token LDS tiling: 256 threads x uint4 (8 FP16s) = 8 x 256 FP16s in 1 coalesced load per K and 1 per V!
// Q8 = Q8_0 cache: the load reads 8 codes + the group scale and expands them to the same FP16 tile.
// Dynamic launches (graphs, and verification rows) choose each row's path on the device: a row of logical length
// pos + row + 1 attends sparsely only past top_k, and splits by its own key count exactly as a one-row launch does,
// so every row is bit for bit the decode of that position. Dynamic partials use the fixed stride kMqaMaxSplits.
template <bool SPLIT, bool Dynamic, bool Q8>
__global__ __launch_bounds__(256) void k_mqa_attn_d256_fast(
    const float * __restrict__ q,           // [M, 16, 256]
    const void * __restrict__ k_cache,      // [ctx, 256]
    const void * __restrict__ v_cache,      // [ctx, 256]
    int32_t q8_cells,
    const int32_t * __restrict__ sparse_idx,// nullptr or [M, top_k]
    float * __restrict__ out,               // [M, 16, 256] (SPLIT=false) or [M, n_splits, 16, 258] (SPLIT=true)
    int32_t pos, int32_t M, int32_t top_k, int32_t n_splits,
    const DecodeStepArgs* step, float* direct_out) {
    bool split = SPLIT;
    const int sp = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= M) return;
    int stride = n_splits;
    if constexpr (Dynamic) {
        if (step) pos = step->pos;
        const bool sparse = sparse_idx && pos + tok + 1 > top_k;
        if (!sparse) sparse_idx = nullptr;
        const int row_kv = sparse ? top_k : pos + tok + 1;
        split = row_kv >= 128;
        n_splits = row_kv >= 512 ? 32 : split ? 16 : 1;
        stride = kMqaMaxSplits;
        if (sp >= n_splits) return;
        if (!split) out = direct_out;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int h0 = wid;         // 0..7
    const int h1 = wid + 8;     // 8..15

    const int kv_len = sparse_idx ? top_k : (pos + tok + 1);
    const int per_split = split ? ((kv_len + n_splits - 1) / n_splits) : kv_len;
    const int s_begin = split ? (sp * per_split) : 0;
    const int s_end = split ? min(kv_len, s_begin + per_split) : kv_len;

    const int d0 = lane * 8; // contiguous 8 dims per lane (4 x uint2 in LDS!)
    if (split) {
        if (s_begin >= s_end) {
            float * p0 = out + ((static_cast<size_t>(tok) * stride + sp) * 16 + h0) * 258;
            float * p1 = out + ((static_cast<size_t>(tok) * stride + sp) * 16 + h1) * 258;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { p0[d0 + i] = 0.0f; p1[d0 + i] = 0.0f; }
            if (lane == 0) { p0[256] = -1e30f; p0[257] = 0.0f; p1[256] = -1e30f; p1[257] = 0.0f; }
            return;
        }
    }

    constexpr float kScale = 0.0625f; // 1.0f / sqrtf(256.0f)
    const float * qp0 = q + (static_cast<size_t>(tok) * 16 + h0) * 256 + d0;
    const float * qp1 = q + (static_cast<size_t>(tok) * 16 + h1) * 256 + d0;
    float q0v[8], q1v[8], o0v[8], o1v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q0v[i] = qp0[i] * kScale;
        q1v[i] = qp1[i] * kScale;
        o0v[i] = 0.0f;
        o1v[i] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    __shared__ __align__(16) uint16_t sK[8][256];
    __shared__ __align__(16) uint16_t sV[8][256];
    __shared__ int32_t sKp[8];

    const int32_t * sidx = sparse_idx ? (sparse_idx + static_cast<size_t>(tok) * top_k) : nullptr;
    const int ld_t = tid >> 5;        // 0..7 (8 tokens/tile)
    const int ld_d = (tid & 31) * 8;  // 0, 8, ..., 248

    for (int base = s_begin; base < s_end; base += 8) {
        const int cnt = min(8, s_end - base);
        if (tid < 8) {
            sKp[tid] = (tid < cnt) ? (sidx ? sidx[base + tid] : (base + tid)) : -1;
        }
        __syncthreads();

        const int kp = sKp[ld_t];
        if (kp >= 0) {
            *reinterpret_cast<uint4 *>(&sK[ld_t][ld_d]) = mqa_load8<Q8>(k_cache, static_cast<size_t>(kp), q8_cells, ld_d);
            *reinterpret_cast<uint4 *>(&sV[ld_t][ld_d]) = mqa_load8<Q8>(v_cache, static_cast<size_t>(kp), q8_cells, ld_d);
        }
        __syncthreads();

        for (int t = 0; t < cnt; ++t) {
            if (sKp[t] < 0) continue;
            const uint4 k4 = *reinterpret_cast<const uint4 *>(&sK[t][d0]);
            const float kv[8] = {
                fp16_to_f32_dev(k4.x & 0xFFFFu), fp16_to_f32_dev(k4.x >> 16),
                fp16_to_f32_dev(k4.y & 0xFFFFu), fp16_to_f32_dev(k4.y >> 16),
                fp16_to_f32_dev(k4.z & 0xFFFFu), fp16_to_f32_dev(k4.z >> 16),
                fp16_to_f32_dev(k4.w & 0xFFFFu), fp16_to_f32_dev(k4.w >> 16)
            };
            const uint4 v4 = *reinterpret_cast<const uint4 *>(&sV[t][d0]);
            const float vv[8] = {
                fp16_to_f32_dev(v4.x & 0xFFFFu), fp16_to_f32_dev(v4.x >> 16),
                fp16_to_f32_dev(v4.y & 0xFFFFu), fp16_to_f32_dev(v4.y >> 16),
                fp16_to_f32_dev(v4.z & 0xFFFFu), fp16_to_f32_dev(v4.z >> 16),
                fp16_to_f32_dev(v4.w & 0xFFFFu), fp16_to_f32_dev(v4.w >> 16)
            };

            float dot0 = 0.0f, dot1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot0 = fmaf(q0v[i], kv[i], dot0);
                dot1 = fmaf(q1v[i], kv[i], dot1);
            }
            const float sc0 = warp_sum32(dot0);
            const float sc1 = warp_sum32(dot1);

            const float m0_new = fmaxf(m0, sc0);
            const float a0 = __expf(m0 - m0_new);
            const float p0 = __expf(sc0 - m0_new);
            l0 = fmaf(l0, a0, p0);
            m0 = m0_new;

            const float m1_new = fmaxf(m1, sc1);
            const float a1 = __expf(m1 - m1_new);
            const float p1 = __expf(sc1 - m1_new);
            l1 = fmaf(l1, a1, p1);
            m1 = m1_new;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o0v[i] = fmaf(o0v[i], a0, p0 * vv[i]);
                o1v[i] = fmaf(o1v[i], a1, p1 * vv[i]);
            }
        }
        __syncthreads();
    }

    if (split) {
        float * p0 = out + ((static_cast<size_t>(tok) * stride + sp) * 16 + h0) * 258;
        float * p1 = out + ((static_cast<size_t>(tok) * stride + sp) * 16 + h1) * 258;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { p0[d0 + i] = o0v[i]; p1[d0 + i] = o1v[i]; }
        if (lane == 0) { p0[256] = m0; p0[257] = l0; p1[256] = m1; p1[257] = l1; }
    } else {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float * dst0 = out + (static_cast<size_t>(tok) * 16 + h0) * 256 + d0;
        float * dst1 = out + (static_cast<size_t>(tok) * 16 + h1) * 256 + d0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { dst0[i] = o0v[i] * inv0; dst1[i] = o1v[i] * inv1; }
    }
}

template<bool Dynamic = false>
__global__ __launch_bounds__(256) void k_mqa_attn_d256_merge(
    const float * __restrict__ partial, // [M, n_splits, 16, 258]
    float * __restrict__ out,           // [M, 16, 256]
    int32_t M, int32_t n_splits, const DecodeStepArgs* step, int32_t pos, int32_t sparse_top_k) {
    const int head = blockIdx.x; // 0..15
    const int tok = blockIdx.y;
    const int d = threadIdx.x;   // 0..255
    if (tok >= M || head >= 16) return;
    int stride = n_splits;
    if constexpr (Dynamic) {
        // The row's split count, as k_mqa_attn_d256_fast chose it; unsplit rows were written directly.
        if (step) pos = step->pos;
        const int logical = pos + tok + 1;
        const int row_kv = sparse_top_k && logical > sparse_top_k ? sparse_top_k : logical;
        if (row_kv < 128) return;
        n_splits = row_kv >= 512 ? 32 : 16;
        stride = kMqaMaxSplits;
    }

    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float * p = partial + ((static_cast<size_t>(tok) * stride + sp) * 16 + head) * 258;
        if (p[257] > 0.0f) m_max = fmaxf(m_max, p[256]);
    }
    float o = 0.0f, l = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float * p = partial + ((static_cast<size_t>(tok) * stride + sp) * 16 + head) * 258;
        const float ls = p[257];
        if (ls > 0.0f) {
            const float w = __expf(p[256] - m_max);
            o = fmaf(p[d], w, o);
            l = fmaf(ls, w, l);
        }
    }
    out[(static_cast<size_t>(tok) * 16 + head) * 256 + d] = (l > 0.0f) ? (o / l) : 0.0f;
}

template <bool Q8>
static void launch_mqa_attn_d256_fmt(
    hipStream_t stream,
    const float * q, const void * k_cache, const void * v_cache, int32_t q8_cells,
    const int32_t * sparse_idx, float * out,
    int32_t pos, int32_t M, int32_t top_k,
    float * partial_scratch, const DecodeStepArgs* step, bool per_row) {
    if (step || per_row) {
        // One launch shape across the split-K thresholds; each row picks its own path on the device.
        if (!partial_scratch) throw std::invalid_argument("NemoChonk MQA rows need the split-K scratch");
        require_rows(M, "MQA rows");
        k_mqa_attn_d256_fast<true, true, Q8><<<dim3(kMqaMaxSplits, M), 256, 0, stream>>>(
            q, k_cache, v_cache, q8_cells, sparse_idx, partial_scratch, pos, M, top_k, kMqaMaxSplits, step, out);
        k_mqa_attn_d256_merge<true><<<dim3(16, M), 256, 0, stream>>>(
            partial_scratch, out, M, kMqaMaxSplits, step, pos, sparse_idx ? top_k : 0);
        return;
    }
    const int32_t max_kv = sparse_idx ? top_k : (pos + M);
    if (partial_scratch && M <= 4 && max_kv >= 128) {
        const int32_t n_splits = (max_kv >= 512) ? 32 : 16;
        k_mqa_attn_d256_fast<true, false, Q8><<<dim3(n_splits, M), 256, 0, stream>>>(
            q, k_cache, v_cache, q8_cells, sparse_idx, partial_scratch, pos, M, top_k, n_splits, nullptr, nullptr);
        k_mqa_attn_d256_merge<><<<dim3(16, M), 256, 0, stream>>>(partial_scratch, out, M, n_splits, nullptr, pos, 0);
    } else {
        k_mqa_attn_d256_fast<false, false, Q8><<<dim3(1, M), 256, 0, stream>>>(
            q, k_cache, v_cache, q8_cells, sparse_idx, out, pos, M, top_k, 1, nullptr, nullptr);
    }
}

void launch_mqa_attn_d256(
    hipStream_t stream,
    const float * q, const void * k_cache, const void * v_cache, int32_t q8_cells,
    const int32_t * sparse_idx, float * out,
    int32_t pos, int32_t M, int32_t top_k,
    float * partial_scratch, const DecodeStepArgs* step, bool per_row) {
    if (q8_cells > 0)
        launch_mqa_attn_d256_fmt<true>(stream, q, k_cache, v_cache, q8_cells, sparse_idx, out, pos, M, top_k,
                                       partial_scratch, step, per_row);
    else
        launch_mqa_attn_d256_fmt<false>(stream, q, k_cache, v_cache, 0, sparse_idx, out, pos, M, top_k,
                                        partial_scratch, step, per_row);
}

// ============================================================================
// 6. MoE Router (512 experts, sigmoid, +bias, top-10, norm + scale 3.16)
// ============================================================================

// The ten best of 512 logits by probability (or logit) plus bias, lowest number first on a tie, in every thread's ids. 256 threads.
__device__ __forceinline__ void router_top10(const float* __restrict__ logits, const float* __restrict__ bias, bool bias_on_logits,
                                             float* __restrict__ s_probs, float (*s_best)[8], int (*s_id)[8], int (&ids)[10]) {
    const int tid = threadIdx.x, lane = tid & 31;
    const auto better = [](float s, int i, float& best, int& id) {
        if (s > best || (s == best && i < id)) best = s, id = i;
    };
    float sel[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float l = logits[tid + 256 * i];
        const float p = 1.0f / (1.0f + expf(-l));
        s_probs[tid + 256 * i] = p;
        sel[i] = (bias_on_logits ? l : p) + bias[tid + 256 * i];
    }
    for (int k = 0; k < 10; ++k) {
        float best = -1e30f;
        int id = 0;
        better(sel[0], tid, best, id);
        better(sel[1], tid + 256, best, id);
        #pragma unroll
        for (int d = 16; d; d >>= 1) better(__shfl_xor(best, d, 32), __shfl_xor(id, d, 32), best, id);
        if (lane == 0) s_best[k][tid >> 5] = best, s_id[k][tid >> 5] = id;
        __syncthreads();
        best = s_best[k][lane & 7], id = s_id[k][lane & 7];
        #pragma unroll
        for (int d = 4; d; d >>= 1) better(__shfl_xor(best, d, 32), __shfl_xor(id, d, 32), best, id);
        ids[k] = id;
        if (id == tid) sel[0] = -1e30f;
        if (id == tid + 256) sel[1] = -1e30f;
    }
}

// One thread: weights of the picked experts, scaled to a fixed sum.
__device__ __forceinline__ void router_store(const int (&ids)[10], const float* s_probs, float weight_scale, int32_t* out_ids, float* out_weights) {
    float wts[10], wsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) wts[k] = s_probs[ids[k]], wsum += wts[k];
    // Matches llama-graph.cpp:2590 clamp to F16 min normal (6.103515625e-5f)
    const float inv = weight_scale / fmaxf(wsum, 6.103515625e-5f);
    #pragma unroll
    for (int k = 0; k < 10; ++k) out_ids[k] = ids[k], out_weights[k] = wts[k] * inv;
}

__global__ __launch_bounds__(256) void k_moe_router_top10(
    const float * __restrict__ logits,
    const float * __restrict__ exp_bias,
    int32_t * __restrict__ out_ids,
    float * __restrict__ out_weights,
    float weight_scale, bool bias_on_logits) {
    const size_t tok = blockIdx.x;
    __shared__ float s_probs[512], s_best[10][8];
    __shared__ int s_id[10][8];
    int ids[10];
    router_top10(logits + tok * 512, exp_bias, bias_on_logits, s_probs, s_best, s_id, ids);
    if (threadIdx.x == 0) router_store(ids, s_probs, weight_scale, out_ids + tok * 10, out_weights + tok * 10);
}

void launch_moe_router_top10(
    hipStream_t stream,
    const float * logits, const float * exp_bias,
    int32_t * out_ids, float * out_weights,
    int32_t M, float weight_scale, bool bias_on_logits) {
    k_moe_router_top10<<<dim3(M), 256, 0, stream>>>(logits, exp_bias, out_ids, out_weights, weight_scale, bias_on_logits);
}

// Router logits and the latent input of the experts, both from one normalized read. One column of blocks a token.
__global__ __launch_bounds__(128) void k_router_latent(const float* __restrict__ router, DenseView down, const float* __restrict__ x,
                                                       float* __restrict__ logits, float* __restrict__ latent) {
    constexpr int kExperts = 512, kBlocks = kExperts / 4;
    const size_t tok = blockIdx.y;
    x += tok * down.K;
    if (blockIdx.x >= kBlocks) {
        const int row = 16 * (blockIdx.x - kBlocks) + 4 * (threadIdx.x >> 5);
        if (row >= down.N) return;
        latent += tok * down.N;
        if (down.kind == DenseKind::Q8) dense_gemv_4row<true, 1>(down, x, latent, row, false);
        else dense_gemv_4row<false, 1>(down, x, latent, row, false);
        return;
    }
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const float* w = router + size_t(row) * down.K;
    float acc = 0.0f;
    for (int k = lane * 4; k < down.K; k += 128) {
        const float4 w4 = *reinterpret_cast<const float4*>(w + k);
        const float4 x4 = *reinterpret_cast<const float4*>(x + k);
        acc = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w4.z, x4.z, fmaf(w4.w, x4.w, acc))));
    }
    acc = warp_sum32(acc);
    if (lane == 0) logits[tok * kExperts + row] = acc;
}

void launch_router_latent(hipStream_t stream, const float* router, DenseView down, const float* x, float* logits, float* latent, int32_t M) {
    k_router_latent<<<dim3(128 + (down.N + 15) / 16, M), 128, 0, stream>>>(router, down, x, logits, latent);
}

// The routes of the tokens, sent to the host with the latent input. The flag goes up once all of it is there.
// With to.done, block b publishes token b and the last block to finish raises the flag (and rearms the counter).
__global__ __launch_bounds__(256) void k_route_and_publish(const float* __restrict__ logits, const float* __restrict__ bias,
                                                           const float* __restrict__ latent, RouteToHost to, int32_t M, int32_t L,
                                                           float weight_scale, bool bias_on_logits, int32_t seq,
                                                           const DecodeStepArgs* step) {
    __shared__ float s_probs[512], s_best[10][8];
    __shared__ int s_id[10][8];
    __shared__ bool s_last;
    const int tid = threadIdx.x;
    const int first = to.done ? blockIdx.x : 0, last = to.done ? blockIdx.x + 1 : M;
    for (int i = first * L / 4 + tid; i < last * L / 4; i += 256)
        reinterpret_cast<float4*>(to.latent)[i] = reinterpret_cast<const float4*>(latent)[i];
    for (int tok = first; tok < last; ++tok) {
        int ids[10];
        router_top10(logits + tok * 512, bias, bias_on_logits, s_probs, s_best, s_id, ids);
        if (tid == 0) router_store(ids, s_probs, weight_scale, to.ids + tok * 10, to.weights + tok * 10);
        __syncthreads();
    }
    if (to.done) {
        if (tid == 0) {
            __threadfence_system();
            s_last = atomicAdd(to.done, 1u) == unsigned(M - 1);
        }
        __syncthreads();
        if (!s_last) return;
    }
    if (tid == 0) {
        if (to.done) {
            __threadfence_system();
            *to.done = 0u;
        }
        if (step) seq += step->ready_base;
        __threadfence_system();
        *to.flag = seq;
    }
}

void launch_route_and_publish(hipStream_t stream, const float* logits, const float* bias, const float* latent, const RouteToHost& to,
                              int32_t M, int32_t L, float weight_scale, bool bias_on_logits, int32_t seq, const DecodeStepArgs* step) {
    RouteToHost one = to;
    if (M < 2) one.done = nullptr;
    k_route_and_publish<<<one.done ? M : 1, 256, 0, stream>>>(logits, bias, latent, one, M, L, weight_scale, bias_on_logits,
                                                             seq, step);
}

// ============================================================================
// 7. Hot VRAM MXFP4 Expert Kernels (Up+Act, Down+Accum)
// ============================================================================

__constant__ float c_mxfp4_lut[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

// Pure register bit-math MXFP4 E2M1 nibble decode (zero constant-cache serialization!):
// nib & 7: 0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->8, 7->12; nib & 8 -> sign bit.
__device__ __forceinline__ float mxfp4_nib_to_f32(uint32_t nib) {
    const uint32_t n = nib & 7u;
    const uint32_t mag = (n < 2u) ? (n ? 0x3F800000u : 0u) : ((n + 254u) << 22);
    return __uint_as_float(mag | ((nib & 8u) << 28));
}

// Each warp computes 1 output row of W_up [ff_dim, latent_dim/32] @ x [latent_dim], then relu_clamp_sqr.
// Loads x[0..767] once into 3 KiB LDS shared by all 4 warps + 128-bit unaligned loads for MXFP4 qs[16].
__device__ __forceinline__ float expert_up_dot(const block_mxfp4* w_up, const float* sx,
                                               int row, int latent_dim, int lane) {
    const int nb = latent_dim / 32; // 24 for latent=768
    const block_mxfp4 * brow = w_up + static_cast<size_t>(row) * nb;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t e_byte = brow[b].e;
        uint4 q4;
        __builtin_memcpy(&q4, brow[b].qs, 16);
        const uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
        const float d = e8m0_to_f32_half_dev(e_byte);
        const float * xb = sx + b * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t u = w[g];
            const int j0 = g * 4;
            const float4 xlo = *reinterpret_cast<const float4 *>(xb + j0);
            const float4 xhi = *reinterpret_cast<const float4 *>(xb + j0 + 16);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  0) & 0xFu), xlo.x, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  4) & 0xFu), xhi.x, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  8) & 0xFu), xlo.y, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 12) & 0xFu), xhi.y, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 16) & 0xFu), xlo.z, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 20) & 0xFu), xhi.z, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 24) & 0xFu), xlo.w, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 28) & 0xFu), xhi.w, bsum);
        }
        acc = fmaf(d, bsum, acc);
    }
    return warp_sum32(acc);
}

__device__ __forceinline__ float expert_down_dot(const block_mxfp4* w_down, const float* h,
                                                 int row, int ff_dim, int lane) {
    const int nb = ff_dim / 32; // 128 for ff=4096
    const block_mxfp4 * brow = w_down + static_cast<size_t>(row) * nb;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t e_byte = brow[b].e;
        uint4 q4;
        __builtin_memcpy(&q4, brow[b].qs, 16);
        const uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
        const float d = e8m0_to_f32_half_dev(e_byte);
        const float * hb = h + b * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t u = w[g];
            const int j0 = g * 4;
            const float4 hlo = *reinterpret_cast<const float4 *>(hb + j0);
            const float4 hhi = *reinterpret_cast<const float4 *>(hb + j0 + 16);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  0) & 0xFu), hlo.x, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  4) & 0xFu), hhi.x, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  8) & 0xFu), hlo.y, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 12) & 0xFu), hhi.y, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 16) & 0xFu), hlo.z, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 20) & 0xFu), hhi.z, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 24) & 0xFu), hlo.w, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 28) & 0xFu), hhi.w, bsum);
        }
        acc = fmaf(d, bsum, acc);
    }
    return warp_sum32(acc);
}

__global__ __launch_bounds__(128) void k_mxfp4_expert_up_act(
    const block_mxfp4 * __restrict__ w_up,
    const float * __restrict__ x,
    float * __restrict__ h_out,
    int32_t latent_dim, int32_t ff_dim, float relu_clamp, const ExpertRoute* routes) {
    if (routes) {
        x += routes[blockIdx.y].token * latent_dim;
        h_out += blockIdx.y * ff_dim;
    }
    __shared__ float sx[768];
    for (int i = threadIdx.x; i < latent_dim; i += 128) sx[i] = x[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= ff_dim) return;

    float acc = expert_up_dot(w_up, sx, row, latent_dim, lane);
    if (lane == 0) h_out[row] = relu_clamp_sqr_dev(acc, relu_clamp);
}

void launch_mxfp4_expert_up_act(
    hipStream_t stream,
    const block_mxfp4 * w_up, const float * x, float * h_out,
    int32_t latent_dim, int32_t ff_dim, float relu_clamp) {
    k_mxfp4_expert_up_act<<<(ff_dim + 3) / 4, 128, 0, stream>>>(w_up, x, h_out, latent_dim, ff_dim, relu_clamp, nullptr);
}

// Each warp computes 1 output row of W_down [latent_dim, ff_dim/32] @ h [ff_dim] and accumulates weight * val into y_accum
__global__ __launch_bounds__(128) void k_mxfp4_expert_down_accum(
    const block_mxfp4 * __restrict__ w_down,
    const float * __restrict__ h,
    float * __restrict__ y_accum,
    int32_t latent_dim, int32_t ff_dim, float weight, const ExpertRoute* routes) {
    if (routes) {
        h += blockIdx.y * ff_dim;
        y_accum += routes[blockIdx.y].token * latent_dim;
        weight = routes[blockIdx.y].weight;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= latent_dim) return;

    float acc = expert_down_dot(w_down, h, row, ff_dim, lane);
    if (lane == 0) y_accum[row] += weight * acc;
}

void launch_mxfp4_expert_down_accum(
    hipStream_t stream,
    const block_mxfp4 * w_down, const float * h, float * y_accum,
    int32_t latent_dim, int32_t ff_dim, float weight) {
    k_mxfp4_expert_down_accum<<<(latent_dim + 3) / 4, 128, 0, stream>>>(w_down, h, y_accum, latent_dim, ff_dim, weight, nullptr);
}

void launch_mxfp4_expert_batched(hipStream_t stream, const uint8_t* slot, size_t up_bytes,
                                 const ExpertRoute* routes, int count, const float* x,
                                 float* h, float* y, int latent, int ff, float clamp) {
    // Top-k is unique per token. Buckets run in stream order, so each token
    // has a single writer per launch and accumulation needs no atomics.
    k_mxfp4_expert_up_act<<<dim3((ff+3)/4, count), 128, 0, stream>>>(
        reinterpret_cast<const block_mxfp4*>(slot), x, h, latent, ff, clamp, routes);
    k_mxfp4_expert_down_accum<<<dim3((latent+3)/4, count), 128, 0, stream>>>(
        reinterpret_cast<const block_mxfp4*>(slot + up_bytes), h, y, latent, ff, 0, routes);
}

// Split-plane MXFP4 VRAM cache layout (zero extra bytes, 16-byte aligned uint4 coalesced loads!):
// For a [N, K] matrix with nb = K / 32 blocks per row:
//   offset 0              : uint4   qs[N * nb]  (16 bytes per block, 128-bit aligned!)
//   offset N * nb * 16    : uint8_t e[N * nb]   (1 byte per block, contiguous per row!)
// Total size = N * nb * 17 bytes (exact match to packed block_mxfp4; multiple of 256 for N=4096/768).

// 8-lane sub-warp up-projection dot product (4 rows per Wave32 -> 100% lane utilization for nb=24!).
__device__ __forceinline__ float expert_up_dot_split(
    const uint8_t * __restrict__ up_plane, const float * __restrict__ sx,
    int row, int latent_dim, int ff_dim, int sub_lane) {
    const int nb = latent_dim >> 5; // 24 for latent=768
    const uint4 * __restrict__ qs_row = reinterpret_cast<const uint4 *>(up_plane) + static_cast<size_t>(row) * nb;
    const uint8_t * __restrict__ e_row = up_plane + static_cast<size_t>(ff_dim) * nb * 16u + static_cast<size_t>(row) * nb;
    float acc = 0.0f;
    for (int b = sub_lane; b < nb; b += 8) {
        const uint4 q4 = qs_row[b];
        const float d = e8m0_to_f32_half_dev(e_row[b]);
        const float * xb = sx + b * 32;
        const uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
        float bsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t u = w[g];
            const int j0 = g * 4;
            const float4 xlo = *reinterpret_cast<const float4 *>(xb + j0);
            const float4 xhi = *reinterpret_cast<const float4 *>(xb + j0 + 16);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  0) & 0xFu), xlo.x, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  4) & 0xFu), xhi.x, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  8) & 0xFu), xlo.y, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 12) & 0xFu), xhi.y, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 16) & 0xFu), xlo.z, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 20) & 0xFu), xhi.z, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 24) & 0xFu), xlo.w, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 28) & 0xFu), xhi.w, bsum);
        }
        acc = fmaf(d, bsum, acc);
    }
    acc += __shfl_xor(acc, 4, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 1, 32);
    return acc;
}

// Full-wave32 down-projection dot product (1 row per Wave32, 4 coalesced uint4 loads/lane for nb=128!).
__device__ __forceinline__ float expert_down_dot_split(
    const uint8_t * __restrict__ dn_plane, const float * __restrict__ h,
    int row, int latent_dim, int ff_dim, int lane) {
    const int nb = ff_dim >> 5; // 128 for ff=4096
    const uint4 * __restrict__ qs_row = reinterpret_cast<const uint4 *>(dn_plane) + static_cast<size_t>(row) * nb;
    const uint8_t * __restrict__ e_row = dn_plane + static_cast<size_t>(latent_dim) * nb * 16u + static_cast<size_t>(row) * nb;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint4 q4 = qs_row[b];
        const float d = e8m0_to_f32_half_dev(e_row[b]);
        const float * hb = h + b * 32;
        const uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
        float bsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t u = w[g];
            const int j0 = g * 4;
            const float4 hlo = *reinterpret_cast<const float4 *>(hb + j0);
            const float4 hhi = *reinterpret_cast<const float4 *>(hb + j0 + 16);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  0) & 0xFu), hlo.x, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  4) & 0xFu), hhi.x, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >>  8) & 0xFu), hlo.y, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 12) & 0xFu), hhi.y, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 16) & 0xFu), hlo.z, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 20) & 0xFu), hhi.z, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 24) & 0xFu), hlo.w, bsum);
            bsum = fmaf(mxfp4_nib_to_f32((u >> 28) & 0xFu), hhi.w, bsum);
        }
        acc = fmaf(d, bsum, acc);
    }
    return warp_sum32(acc);
}

__device__ __forceinline__ const ExpertLiveGroups& expert_live_groups(const uint8_t* base, ExpertSlotDesc slot) {
    return *reinterpret_cast<const ExpertLiveGroups*>(base + slot.mask_offset);
}

__device__ __forceinline__ int expert_up_row(const uint8_t* base, ExpertSlotDesc slot, int row) {
    if (slot.kind == ExpertSlotKind::Dense) return row;
    const auto& groups = expert_live_groups(base, slot);
    const int b = row / 32;
    const uint32_t bit = uint32_t{1} << (row % 32);
    const uint32_t mask = groups.live_mask[b];
    return (mask & bit) ? groups.group_nib_off[b] + __popc(mask & (bit - 1)) : -1;
}

__device__ __forceinline__ unsigned packed_nibble(const uint8_t* row, unsigned index) {
    return (row[index / 2] >> (4 * (index % 2))) & 15;
}

// Start each half at its own prefix; visit low/high pairs in the dense FMA order.
__device__ __forceinline__ float expert_down_dot_pruned(
    const uint8_t* plane, const ExpertLiveGroups& groups, const float* h, int n_live, int row, int lane) {
    const auto* exponents = plane + row * kZeroGroups;
    const auto* nibbles = plane + kZeroExpertBlocks + size_t(row) * ((n_live + 1) / 2);
    float acc = 0.f;
    for (int b = lane; b < kZeroGroups; b += 32) {
        const uint32_t mask = groups.live_mask[b];
        const uint32_t lo = mask & 0xffffu, hi = mask >> 16;
        unsigned low_index = groups.group_nib_off[b];
        unsigned high_index = low_index + __popc(lo);
        const float* hb = h + b * 32;
        float bsum = 0.f;
        for (uint32_t pairs = lo | hi; pairs; pairs &= pairs - 1) {
            const int j = __ffs(pairs) - 1;
            const uint32_t bit = uint32_t{1} << j;
            if (lo & bit) bsum = fmaf(mxfp4_nib_to_f32(packed_nibble(nibbles, low_index++)), hb[j], bsum);
            if (hi & bit) bsum = fmaf(mxfp4_nib_to_f32(packed_nibble(nibbles, high_index++)), hb[j + 16], bsum);
        }
        acc = fmaf(e8m0_to_f32_half_dev(exponents[b]), bsum, acc);
    }
    return warp_sum32(acc);
}

__device__ __forceinline__ float expert_down_dot_slot(
    const uint8_t* base, ExpertSlotDesc slot, const float* h, int row, int latent, int ff, int lane) {
    const auto* down = base + slot.down_offset;
    if (slot.kind == ExpertSlotKind::PrunedW1W2)
        return expert_down_dot_pruned(down, expert_live_groups(base, slot), h, slot.n_live, row, lane);
    return expert_down_dot_split(down, h, row, latent, ff, lane);
}

__device__ __forceinline__ float expert_up_act_slot(
    const uint8_t* base, ExpertSlotDesc slot, const float* x, int row, int latent, int lane, float clamp) {
    const int packed = expert_up_row(base, slot, row);
    return packed < 0 ? 0.f : relu_clamp_sqr_dev(
        expert_up_dot_split(base + slot.up_offset, x, packed, latent, slot.n_live, lane), clamp);
}

// Grouped MXFP4 experts (split-plane 128-bit coalesced): 16 rows/block (4 waves x 4 sub-warps) for up!
struct DecodeExpertRoutes {
    struct Entry { int slot; float weight; };
    Entry entries[kDecodeExpertRoutes];
    __device__ ExpertRoute operator[](int i) const { return {entries[i].slot, 0, entries[i].weight}; }
};

// The addressing argument is the original byte stride or a device descriptor table.
// Each specialization carries only its own addressing argument.
template<class Address, class Routes>
__global__ __launch_bounds__(128) void k_grouped_up(
    const uint8_t* __restrict__ base, Address address, Routes routes,
    const float* __restrict__ x, float* __restrict__ h, int latent, int ff, float clamp) {
    const int j = blockIdx.y;
    const ExpertRoute route = routes[j];
    const uint8_t* w_up = base;
    if constexpr (!std::is_pointer_v<Address>) w_up += static_cast<size_t>(route.slot) * address;
    const float* x_tok = x + static_cast<size_t>(route.token) * latent;
    __shared__ float sx[768];
    for (int i = threadIdx.x; i < latent; i += 128) sx[i] = x_tok[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_warp = lane >> 3;
    const int sub_lane = lane & 7;
    const int row = (blockIdx.x * 4 + warp) * 4 + sub_warp;
    if (row >= ff) return;
    if constexpr (std::is_pointer_v<Address>) {
        const float value = expert_up_act_slot(base, address[route.slot], sx, row, latent, sub_lane, clamp);
        if (sub_lane == 0) h[static_cast<size_t>(j) * ff + row] = value;
    } else {
        const float v = expert_up_dot_split(w_up, sx, row, latent, ff, sub_lane);
        if (sub_lane == 0) h[static_cast<size_t>(j) * ff + row] = relu_clamp_sqr_dev(v, clamp);
    }
}

template<bool Accumulate, class Address, class Routes>
__global__ __launch_bounds__(128) void k_grouped_down(
    const uint8_t* __restrict__ base, Address address, size_t up_bytes, Routes routes,
    const float* __restrict__ h, float* __restrict__ y, int latent, int ff) {
    const int j = blockIdx.y;
    const ExpertRoute route = routes[j];
    const float* hj = h + static_cast<size_t>(j) * ff;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= latent) return;
    float val;
    if constexpr (std::is_pointer_v<Address>) {
        val = expert_down_dot_slot(base, address[route.slot], hj, row, latent, ff, lane);
    } else {
        const uint8_t* w_down = base + static_cast<size_t>(route.slot) * address + up_bytes;
        val = expert_down_dot_split(w_down, hj, row, latent, ff, lane);
    }
    if (lane == 0) {
        const float weighted = route.weight * val;
        if constexpr (Accumulate) {
            atomicAdd(y + static_cast<size_t>(route.token) * latent + row, weighted);
        } else {
            y[static_cast<size_t>(j) * latent + row] = weighted;
        }
    }
}

template<bool Accumulate, class Address, class Routes>
static void launch_grouped(hipStream_t stream, const uint8_t* base, Address address, size_t up_bytes,
                           Routes routes, int count, const float* x, float* h, float* y,
                           int latent, int ff, float clamp) {
    k_grouped_up<<<dim3((ff + 15) / 16, count), 128, 0, stream>>>(
        base, address, routes, x, h, latent, ff, clamp);
    k_grouped_down<Accumulate><<<dim3((latent + 3) / 4, count), 128, 0, stream>>>(
        base, address, up_bytes, routes, h, y, latent, ff);
}

void launch_mxfp4_local_grouped(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                                const ExpertRoute* routes, int count, const float* x, float* h,
                                float* y_accum, int latent, int ff, float clamp, const ExpertSlotDesc* slots) {
    if (count <= 0) return;
    if (slots) launch_grouped<true>(stream, base, slots, up_bytes, routes, count, x, h, y_accum, latent, ff, clamp);
    else launch_grouped<true>(stream, base, stride, up_bytes, routes, count, x, h, y_accum, latent, ff, clamp);
}

void launch_mxfp4_peer_grouped(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                                const ExpertRoute* routes, int count, const float* x, float* h,
                                unsigned* /*counters*/, float* partial, int latent, int ff, float clamp,
                                const ExpertSlotDesc* slots) {
    if (count <= 0) return;
    if (slots) launch_grouped<false>(stream, base, slots, up_bytes, routes, count, x, h, partial, latent, ff, clamp);
    else launch_grouped<false>(stream, base, stride, up_bytes, routes, count, x, h, partial, latent, ff, clamp);
}

// k_grouped_up for one token, latent 768 and ff 4096 in dense slots, with the same result bit for bit: every row still sums
// its 24 blocks on 8 lanes (blocks s, s + 8, s + 16 of lane s, in that order, each a bsum chain of 32 FMAs and then
// acc = fmaf(d, bsum, acc)) and reduces with XOR 4, 2, 1. It runs at about 2.3x the speed (24.5 against 57.5 us for 8
// experts on an RX 9070 XT) because
//   * x sits in LDS permuted so that the 8 lanes of a row read 128 contiguous bytes; in its plain order they read 8 floats 128
//     bytes apart, all in one bank;
//   * the sizes are known, so all loads of a lane are issued before the math;
//   * a lane carries two rows, which share their reads of x.
constexpr int kUpLatent = 768, kUpFf = 4096, kUpRows = 2, kUpThreads = 256;
__global__ __launch_bounds__(kUpThreads) void k_decode_up_768x4096(
    const uint8_t* __restrict__ base, size_t stride, DecodeExpertRoutes routes, const float* __restrict__ x,
    float* __restrict__ h, float clamp) {
    constexpr int nb = kUpLatent / 32, groups = kUpThreads / 8, rows = groups * kUpRows;
    static_assert(kUpFf % rows == 0);
    const int j = blockIdx.y;
    const ExpertRoute route = routes[j];
    const uint8_t* w_up = base + static_cast<size_t>(route.slot) * stride;
    // Float4 q of block b goes to ((b / 8) * 8 + q) * 8 + b % 8: lane b % 8 reads it on its pass b / 8.
    __shared__ float4 sx4[kUpLatent / 4];
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(route.token) * kUpLatent);
    for (int f = threadIdx.x; f < kUpLatent / 4; f += kUpThreads) {
        const int b = f >> 3, q = f & 7;
        sx4[((b >> 3) * 8 + q) * 8 + (b & 7)] = x4[f];
    }
    __syncthreads();
    const int group = threadIdx.x >> 3, s = threadIdx.x & 7;
    const uint4* qs = reinterpret_cast<const uint4*>(w_up);
    const uint8_t* es = w_up + static_cast<size_t>(kUpFf) * nb * 16;
    int row[kUpRows];
    uint4 q4[kUpRows][3];
    uint8_t e[kUpRows][3];
    #pragma unroll
    for (int r = 0; r < kUpRows; ++r) {
        row[r] = blockIdx.x * rows + r * groups + group;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            q4[r][k] = qs[static_cast<size_t>(row[r]) * nb + s + 8 * k];
            e[r][k] = es[static_cast<size_t>(row[r]) * nb + s + 8 * k];
        }
    }
    float acc[kUpRows];
    #pragma unroll
    for (int r = 0; r < kUpRows; ++r) acc[r] = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float4 lo[4], hi[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) lo[g] = sx4[(k * 8 + g) * 8 + s], hi[g] = sx4[(k * 8 + 4 + g) * 8 + s];
        #pragma unroll
        for (int r = 0; r < kUpRows; ++r) {
            const uint32_t w[4] = {q4[r][k].x, q4[r][k].y, q4[r][k].z, q4[r][k].w};
            float bsum = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t u = w[g];
                bsum = fmaf(mxfp4_nib_to_f32((u >>  0) & 0xFu), lo[g].x, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >>  4) & 0xFu), hi[g].x, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >>  8) & 0xFu), lo[g].y, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >> 12) & 0xFu), hi[g].y, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >> 16) & 0xFu), lo[g].z, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >> 20) & 0xFu), hi[g].z, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >> 24) & 0xFu), lo[g].w, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >> 28) & 0xFu), hi[g].w, bsum);
            }
            acc[r] = fmaf(e8m0_to_f32_half_dev(e[r][k]), bsum, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < kUpRows; ++r) {
        float a = acc[r];
        a += __shfl_xor(a, 4, 32);
        a += __shfl_xor(a, 2, 32);
        a += __shfl_xor(a, 1, 32);
        if (s == 0) h[static_cast<size_t>(j) * kUpFf + row[r]] = relu_clamp_sqr_dev(a, clamp);
    }
}

void launch_mxfp4_decode_grouped(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                                 const ExpertRoute* host_routes, int count, const float* x, float* h,
                                 float* partial, int latent, int ff, float clamp, const ExpertSlotDesc* slots) {
    if (count <= 0) return;
    // Each CTA takes its route from the kernel arguments and avoids mapped PCIe reads.
    DecodeExpertRoutes routes{};
    for (int i = 0; i < count; ++i) routes.entries[i] = {host_routes[i].slot, host_routes[i].weight};
    if (slots) {
        launch_grouped<false>(stream, base, slots, up_bytes, routes, count, x, h, partial, latent, ff, clamp);
    } else if (latent == kUpLatent && ff == kUpFf) {
        k_decode_up_768x4096<<<dim3(kUpFf / (kUpThreads / 8 * kUpRows), count), kUpThreads, 0, stream>>>(
            base, stride, routes, x, h, clamp);
        k_grouped_down<false><<<dim3((latent + 3) / 4, count), 128, 0, stream>>>(
            base, stride, up_bytes, routes, h, partial, latent, ff);
    } else {
        launch_grouped<false>(stream, base, stride, up_bytes, routes, count, x, h, partial, latent, ff, clamp);
    }
}

// ---- Verification rows on GPU 0: each resident expert read once for all the tokens that route to it ----

struct VerifyRoutes {
    ExpertRoute entries[kVerifyRoutesMax];
    __device__ ExpertRoute operator[](int i) const { return entries[i]; }
};

// k_decode_up_768x4096 for the count tokens of one expert. The weights of a lane are loaded once; each token then runs the
// decode kernel's arithmetic unchanged (same LDS permutation, bsum chains, acc = fmaf(d, bsum, acc), XOR 4, 2, 1), so its
// hidden row is bit for bit the one a one-token decode computes.
// Passing groups via device-visible pointer (instead of 1.6 KB by-value struct) and staging one token in 3 KB LDS keeps
// register pressure low (0 VGPR spills) and occupancy identical to k_decode_up_768x4096.
__global__ __launch_bounds__(kUpThreads) void k_verify_up_768x4096(
    const uint8_t* __restrict__ base, size_t stride, const VerifyExpertGroups* __restrict__ groups,
    const float* __restrict__ x, float* __restrict__ h, float clamp) {
    constexpr int nb = kUpLatent / 32, n_groups = kUpThreads / 8, rows = n_groups * kUpRows;
    static_assert(kUpFf % rows == 0);
    const VerifyExpertGroups::Group group_desc = groups->groups[blockIdx.y];
    const int count = group_desc.count;
    const uint8_t* w_up = base + static_cast<size_t>(group_desc.slot) * stride;
    const int group = threadIdx.x >> 3, s = threadIdx.x & 7;
    const uint4* qs = reinterpret_cast<const uint4*>(w_up);
    const uint8_t* es = w_up + static_cast<size_t>(kUpFf) * nb * 16;
    int row[kUpRows];
    uint4 q4[kUpRows][3];
    float d[kUpRows][3];
    #pragma unroll
    for (int r = 0; r < kUpRows; ++r) {
        row[r] = blockIdx.x * rows + r * n_groups + group;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            q4[r][k] = qs[static_cast<size_t>(row[r]) * nb + s + 8 * k];
            d[r][k] = e8m0_to_f32_half_dev(es[static_cast<size_t>(row[r]) * nb + s + 8 * k]);
        }
    }
    __shared__ float4 sx4[kUpLatent / 4];
    #pragma unroll 1
    for (int t = 0; t < count; ++t) {
        if (t > 0) __syncthreads();
        const int j = group_desc.first + t;
        const float4* x4 = reinterpret_cast<const float4*>(
            x + static_cast<size_t>(groups->routes[j].token) * kUpLatent);
        for (int f = threadIdx.x; f < kUpLatent / 4; f += kUpThreads) {
            const int b = f >> 3, q = f & 7;
            sx4[((b >> 3) * 8 + q) * 8 + (b & 7)] = x4[f];
        }
        __syncthreads();
        float acc[kUpRows];
        #pragma unroll
        for (int r = 0; r < kUpRows; ++r) acc[r] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            float4 lo[4], hi[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) lo[g] = sx4[(k * 8 + g) * 8 + s], hi[g] = sx4[(k * 8 + 4 + g) * 8 + s];
            #pragma unroll
            for (int r = 0; r < kUpRows; ++r) {
                const uint32_t w[4] = {q4[r][k].x, q4[r][k].y, q4[r][k].z, q4[r][k].w};
                float bsum = 0.0f;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint32_t u = w[g];
                    // Stop LICM from unpacking all 192 nibbles to FP32 outside the token loop (prevents 169 VGPR spills).
                    asm volatile("" : "+v"(u));
                    bsum = fmaf(mxfp4_nib_to_f32((u >>  0) & 0xFu), lo[g].x, bsum);
                    bsum = fmaf(mxfp4_nib_to_f32((u >>  4) & 0xFu), hi[g].x, bsum);
                    bsum = fmaf(mxfp4_nib_to_f32((u >>  8) & 0xFu), lo[g].y, bsum);
                    bsum = fmaf(mxfp4_nib_to_f32((u >> 12) & 0xFu), hi[g].y, bsum);
                    bsum = fmaf(mxfp4_nib_to_f32((u >> 16) & 0xFu), lo[g].z, bsum);
                    bsum = fmaf(mxfp4_nib_to_f32((u >> 20) & 0xFu), hi[g].z, bsum);
                    bsum = fmaf(mxfp4_nib_to_f32((u >> 24) & 0xFu), lo[g].w, bsum);
                    bsum = fmaf(mxfp4_nib_to_f32((u >> 28) & 0xFu), hi[g].w, bsum);
                }
                acc[r] = fmaf(d[r][k], bsum, acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < kUpRows; ++r) {
            float a = acc[r];
            a += __shfl_xor(a, 4, 32);
            a += __shfl_xor(a, 2, 32);
            a += __shfl_xor(a, 1, 32);
            if (s == 0) h[static_cast<size_t>(j) * kUpFf + row[r]] = relu_clamp_sqr_dev(a, clamp);
        }
    }
}

// k_grouped_down<false> (dense slots) for the count tokens of one expert: a wave keeps its row's 4 blocks in registers and
// runs expert_down_dot_split's chain for each token, writing weight * value to the route's own partial.
constexpr int kDownLatent = 768, kDownFf = 4096;
__global__ __launch_bounds__(128) void k_verify_down_768x4096(
    const uint8_t* __restrict__ base, size_t stride, size_t up_bytes,
    const VerifyExpertGroups* __restrict__ groups,
    const float* __restrict__ h, float* __restrict__ partial) {
    constexpr int nb = kDownFf / 32, per_lane = nb / 32;
    const VerifyExpertGroups::Group group_desc = groups->groups[blockIdx.y];
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= kDownLatent) return;
    const uint8_t* dn_plane = base + static_cast<size_t>(group_desc.slot) * stride + up_bytes;
    const uint4* qs_row = reinterpret_cast<const uint4*>(dn_plane) + static_cast<size_t>(row) * nb;
    const uint8_t* e_row = dn_plane + static_cast<size_t>(kDownLatent) * nb * 16u + static_cast<size_t>(row) * nb;
    uint4 q4[per_lane];
    float d[per_lane];
    #pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        q4[i] = qs_row[lane + 32 * i];
        d[i] = e8m0_to_f32_half_dev(e_row[lane + 32 * i]);
    }
    #pragma unroll 1
    for (int t = 0; t < group_desc.count; ++t) {
        const int j = group_desc.first + t;
        const float* hj = h + static_cast<size_t>(j) * kDownFf;
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            const float* hb = hj + (lane + 32 * i) * 32;
            const uint32_t w[4] = {q4[i].x, q4[i].y, q4[i].z, q4[i].w};
            float bsum = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t u = w[g];
                // Stop LICM from unpacking all 128 nibbles to FP32 outside the token loop (prevents 256-VGPR spill).
                asm volatile("" : "+v"(u));
                const int j0 = g * 4;
                const float4 hlo = *reinterpret_cast<const float4 *>(hb + j0);
                const float4 hhi = *reinterpret_cast<const float4 *>(hb + j0 + 16);
                bsum = fmaf(mxfp4_nib_to_f32((u >>  0) & 0xFu), hlo.x, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >>  4) & 0xFu), hhi.x, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >>  8) & 0xFu), hlo.y, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >> 12) & 0xFu), hhi.y, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >> 16) & 0xFu), hlo.z, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >> 20) & 0xFu), hhi.z, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >> 24) & 0xFu), hlo.w, bsum);
                bsum = fmaf(mxfp4_nib_to_f32((u >> 28) & 0xFu), hhi.w, bsum);
            }
            acc = fmaf(d[i], bsum, acc);
        }
        const float val = warp_sum32(acc);
        if (lane == 0) partial[static_cast<size_t>(j) * kDownLatent + row] = groups->routes[j].weight * val;
    }
}

void launch_mxfp4_verify_grouped(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                                 const VerifyExpertGroups& groups, const VerifyExpertGroups* groups_dev,
                                 const float* x, float* h, float* partial,
                                 int latent, int ff, float clamp, const ExpertSlotDesc* slots) {
    if (groups.n_groups <= 0) return;
    if (groups.n_routes > kVerifyRoutesMax || groups.n_groups > groups.n_routes)
        throw std::invalid_argument("NemoChonk verification routes exceed kVerifyRoutesMax");
    if (slots || !groups_dev || latent != kUpLatent || ff != kUpFf) {
        // The per-route kernels a one-token decode runs for these slots.
        VerifyRoutes routes{};
        for (int g = 0; g < groups.n_groups; ++g)
            for (int t = 0; t < groups.groups[g].count; ++t) {
                const int j = groups.groups[g].first + t;
                routes.entries[j] = {groups.groups[g].slot, groups.routes[j].token, groups.routes[j].weight};
            }
        if (slots) launch_grouped<false>(stream, base, slots, up_bytes, routes, groups.n_routes, x, h, partial, latent, ff, clamp);
        else launch_grouped<false>(stream, base, stride, up_bytes, routes, groups.n_routes, x, h, partial, latent, ff, clamp);
        return;
    }
    k_verify_up_768x4096<<<dim3(kUpFf / (kUpThreads / 8 * kUpRows), groups.n_groups), kUpThreads, 0, stream>>>(
        base, stride, groups_dev, x, h, clamp);
    k_verify_down_768x4096<<<dim3(kDownLatent / 4, groups.n_groups), 128, 0, stream>>>(
        base, stride, up_bytes, groups_dev, h, partial);
}

// ---- GPU Split-Plane Unpack + 8-Token Register-Tiled Bucketed MXFP4 Prefill Kernels ----
// Repacks raw 17-byte block_mxfp4 structs into 16-byte-aligned split planes directly in GPU VRAM (~0.1 ms/chunk).
__global__ __launch_bounds__(256) void k_unpack_mxfp4_split_plane(
    const uint8_t * __restrict__ src_raw,
    uint8_t * __restrict__ dst_split,
    size_t pair_bytes,
    size_t up_bytes,
    size_t n_blk) {
    const int exp_idx = blockIdx.x >> 1;
    const int is_down = blockIdx.x & 1;
    const size_t blk = static_cast<size_t>(blockIdx.y) * 256u + threadIdx.x;
    if (blk >= n_blk) return;
    const size_t plane_off = static_cast<size_t>(exp_idx) * pair_bytes + (is_down ? up_bytes : 0u);
    const block_mxfp4 * src = reinterpret_cast<const block_mxfp4 *>(src_raw + plane_off) + blk;
    uint8_t * dst = dst_split + plane_off;
    uint4 q4;
    __builtin_memcpy(&q4, src->qs, 16);
    reinterpret_cast<uint4 *>(dst)[blk] = q4;
    dst[n_blk * 16u + blk] = src->e;
}

void launch_unpack_mxfp4_split_plane(
    hipStream_t stream,
    const uint8_t * src_raw,
    uint8_t * dst_split,
    int32_t n_experts,
    size_t pair_bytes,
    size_t up_bytes,
    size_t n_blk) {
    if (n_experts <= 0) return;
    dim3 grid(static_cast<uint32_t>(n_experts * 2), static_cast<uint32_t>((n_blk + 255u) / 256u));
    k_unpack_mxfp4_split_plane<<<grid, 256, 0, stream>>>(src_raw, dst_split, pair_bytes, up_bytes, n_blk);
}

// Restore eight original low/high byte pairs for the existing tiled dot products.
__device__ __forceinline__ uint64_t restore_mxfp4_pairs(
    const uint8_t* row, const ExpertLiveGroups& groups, int block, int first) {
    const uint32_t mask = groups.live_mask[block];
    const uint32_t lo = mask & 0xffffu, hi = mask >> 16;
    const uint32_t before = (uint32_t{1} << first) - 1;
    unsigned low_index = groups.group_nib_off[block] + __popc(lo & before);
    unsigned high_index = groups.group_nib_off[block] + __popc(lo) + __popc(hi & before);
    uint64_t packed = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t bit = uint32_t{1} << (first + i);
        if (lo & bit) packed |= uint64_t(packed_nibble(row, low_index++)) << (8 * i);
        if (hi & bit) packed |= uint64_t(packed_nibble(row, high_index++)) << (8 * i + 4);
    }
    return packed;
}

__device__ __forceinline__ uint4 restore_mxfp4_block(
    const uint8_t* row, const ExpertLiveGroups& groups, int block) {
    const uint64_t lo = restore_mxfp4_pairs(row, groups, block, 0);
    const uint64_t hi = restore_mxfp4_pairs(row, groups, block, 8);
    return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}

// 8-token tiled split-plane MXFP4 up-projection + relu_clamp_sqr:
// Loads each uint4 weight block ONCE and reuses decoded E2M1 nibbles across up to 8 tokens in LDS!
template<class Address>
__global__ __launch_bounds__(128) void k_mxfp4_bucket_up_act(
    const uint8_t * __restrict__ base,
    Address address,
    const ExpertBucketTile * __restrict__ tiles,
    const int32_t * __restrict__ tok_ids,
    const float * __restrict__ x,
    float * __restrict__ h_out,
    int32_t latent, int32_t ff, float clamp) {
    const ExpertBucketTile tile = tiles[blockIdx.y];
    const int nt = tile.count; // 1..8
    const int off = tile.offset;
    __shared__ float sx[8][768];
    const int lat4 = latent >> 2;
    const int total4 = nt * lat4;
    for (int i = threadIdx.x; i < total4; i += 128) {
        const int t = i / lat4;
        const int d4 = i - t * lat4;
        const int tok = tok_ids[off + t];
        reinterpret_cast<float4 *>(sx[t])[d4] =
            reinterpret_cast<const float4 *>(x + static_cast<size_t>(tok) * latent)[d4];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_warp = lane >> 3;
    const int sub_lane = lane & 7;
    const int row = (blockIdx.x * 4 + warp) * 4 + sub_warp;
    if (row >= ff) return;

    const int nb = latent >> 5;
    const uint8_t* up_plane;
    int packed_row = row, n_rows = ff;
    if constexpr (std::is_pointer_v<Address>) {
        const auto slot = address[tile.slot];
        packed_row = expert_up_row(base, slot, row);
        n_rows = slot.n_live;
        up_plane = base + slot.up_offset;
        if (packed_row < 0) {
            if (sub_lane == 0)
                for (int t = 0; t < nt; ++t) h_out[size_t(off + t) * ff + row] = 0.f;
            return;
        }
    } else {
        up_plane = base + static_cast<size_t>(tile.slot) * address;
    }
    const uint4 * __restrict__ qs_row = reinterpret_cast<const uint4 *>(up_plane) + static_cast<size_t>(packed_row) * nb;
    const uint8_t * __restrict__ e_row = up_plane + static_cast<size_t>(n_rows) * nb * 16u + static_cast<size_t>(packed_row) * nb;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;
    for (int b = sub_lane; b < nb; b += 8) {
        const uint4 q4 = qs_row[b];
        const float d = e8m0_to_f32_half_dev(e_row[b]);
        const uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
        float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
        float b4 = 0.f, b5 = 0.f, b6 = 0.f, b7 = 0.f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t u = w[g];
            const float w0 = mxfp4_nib_to_f32((u >>  0) & 0xFu);
            const float w1 = mxfp4_nib_to_f32((u >>  4) & 0xFu);
            const float w2 = mxfp4_nib_to_f32((u >>  8) & 0xFu);
            const float w3 = mxfp4_nib_to_f32((u >> 12) & 0xFu);
            const float w4 = mxfp4_nib_to_f32((u >> 16) & 0xFu);
            const float w5 = mxfp4_nib_to_f32((u >> 20) & 0xFu);
            const float w6 = mxfp4_nib_to_f32((u >> 24) & 0xFu);
            const float w7 = mxfp4_nib_to_f32((u >> 28) & 0xFu);
            const int col0 = b * 32 + g * 4;
            auto dot_tok = [&](int t, float s) -> float {
                const float4 xlo = *reinterpret_cast<const float4 *>(sx[t] + col0);
                const float4 xhi = *reinterpret_cast<const float4 *>(sx[t] + col0 + 16);
                s = fmaf(w0, xlo.x, s); s = fmaf(w1, xhi.x, s);
                s = fmaf(w2, xlo.y, s); s = fmaf(w3, xhi.y, s);
                s = fmaf(w4, xlo.z, s); s = fmaf(w5, xhi.z, s);
                s = fmaf(w6, xlo.w, s); s = fmaf(w7, xhi.w, s);
                return s;
            };
            b0 = dot_tok(0, b0);
            if (nt > 1) b1 = dot_tok(1, b1);
            if (nt > 2) b2 = dot_tok(2, b2);
            if (nt > 3) b3 = dot_tok(3, b3);
            if (nt > 4) b4 = dot_tok(4, b4);
            if (nt > 5) b5 = dot_tok(5, b5);
            if (nt > 6) b6 = dot_tok(6, b6);
            if (nt > 7) b7 = dot_tok(7, b7);
        }
        acc0 = fmaf(d, b0, acc0);
        if (nt > 1) acc1 = fmaf(d, b1, acc1);
        if (nt > 2) acc2 = fmaf(d, b2, acc2);
        if (nt > 3) acc3 = fmaf(d, b3, acc3);
        if (nt > 4) acc4 = fmaf(d, b4, acc4);
        if (nt > 5) acc5 = fmaf(d, b5, acc5);
        if (nt > 6) acc6 = fmaf(d, b6, acc6);
        if (nt > 7) acc7 = fmaf(d, b7, acc7);
    }
    auto store_tok = [&](int t, float v) {
        v += __shfl_xor(v, 4, 32);
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 1, 32);
        if (sub_lane == 0) {
            h_out[static_cast<size_t>(off + t) * ff + row] = relu_clamp_sqr_dev(v, clamp);
        }
    };
    store_tok(0, acc0);
    if (nt > 1) store_tok(1, acc1);
    if (nt > 2) store_tok(2, acc2);
    if (nt > 3) store_tok(3, acc3);
    if (nt > 4) store_tok(4, acc4);
    if (nt > 5) store_tok(5, acc5);
    if (nt > 6) store_tok(6, acc6);
    if (nt > 7) store_tok(7, acc7);
}

// 8-token tiled split-plane MXFP4 down-projection:
// Loads each uint4 weight block ONCE and reuses decoded E2M1 nibbles across up to 8 tokens!
template<bool Accumulate, class Address>
__global__ __launch_bounds__(128) void k_mxfp4_bucket_down(
    const uint8_t * __restrict__ base,
    Address address,
    size_t up_bytes,
    const ExpertBucketTile * __restrict__ tiles,
    const int32_t * __restrict__ tok_ids,
    const float * __restrict__ wts,
    const float * __restrict__ h,
    float * __restrict__ y,
    int32_t latent, int32_t ff) {
    const ExpertBucketTile tile = tiles[blockIdx.y];
    const int nt = tile.count; // 1..8
    const int off = tile.offset;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= latent) return;

    const int nb = ff >> 5;
    const uint8_t* dn_plane;
    const ExpertLiveGroups* groups = nullptr;
    const uint8_t* nibbles = nullptr;
    if constexpr (std::is_pointer_v<Address>) {
        const auto slot = address[tile.slot];
        dn_plane = base + slot.down_offset;
        if (slot.kind == ExpertSlotKind::PrunedW1W2) {
            groups = &expert_live_groups(base, slot);
            nibbles = dn_plane + kZeroExpertBlocks + size_t(row) * ((slot.n_live + 1) / 2);
        }
    } else {
        dn_plane = base + static_cast<size_t>(tile.slot) * address + up_bytes;
    }
    const uint4* __restrict__ qs_row = (std::is_pointer_v<Address> && groups) ? nullptr
        : reinterpret_cast<const uint4*>(dn_plane) + static_cast<size_t>(row) * nb;
    const uint8_t* __restrict__ e_row = (std::is_pointer_v<Address> && groups)
        ? dn_plane + static_cast<size_t>(row) * nb
        : dn_plane + static_cast<size_t>(latent) * nb * 16u + static_cast<size_t>(row) * nb;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint4 q4 = (std::is_pointer_v<Address> && groups)
            ? restore_mxfp4_block(nibbles, *groups, b) : qs_row[b];
        const float d = e8m0_to_f32_half_dev(e_row[b]);
        const uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
        float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
        float b4 = 0.f, b5 = 0.f, b6 = 0.f, b7 = 0.f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t u = w[g];
            const float w0 = mxfp4_nib_to_f32((u >>  0) & 0xFu);
            const float w1 = mxfp4_nib_to_f32((u >>  4) & 0xFu);
            const float w2 = mxfp4_nib_to_f32((u >>  8) & 0xFu);
            const float w3 = mxfp4_nib_to_f32((u >> 12) & 0xFu);
            const float w4 = mxfp4_nib_to_f32((u >> 16) & 0xFu);
            const float w5 = mxfp4_nib_to_f32((u >> 20) & 0xFu);
            const float w6 = mxfp4_nib_to_f32((u >> 24) & 0xFu);
            const float w7 = mxfp4_nib_to_f32((u >> 28) & 0xFu);
            const int col0 = b * 32 + g * 4;
            auto dot_h = [&](int t, float s) -> float {
                const float * ht = h + static_cast<size_t>(off + t) * ff + col0;
                const float4 hlo = *reinterpret_cast<const float4 *>(ht);
                const float4 hhi = *reinterpret_cast<const float4 *>(ht + 16);
                s = fmaf(w0, hlo.x, s); s = fmaf(w1, hhi.x, s);
                s = fmaf(w2, hlo.y, s); s = fmaf(w3, hhi.y, s);
                s = fmaf(w4, hlo.z, s); s = fmaf(w5, hhi.z, s);
                s = fmaf(w6, hlo.w, s); s = fmaf(w7, hhi.w, s);
                return s;
            };
            b0 = dot_h(0, b0);
            if (nt > 1) b1 = dot_h(1, b1);
            if (nt > 2) b2 = dot_h(2, b2);
            if (nt > 3) b3 = dot_h(3, b3);
            if (nt > 4) b4 = dot_h(4, b4);
            if (nt > 5) b5 = dot_h(5, b5);
            if (nt > 6) b6 = dot_h(6, b6);
            if (nt > 7) b7 = dot_h(7, b7);
        }
        acc0 = fmaf(d, b0, acc0);
        if (nt > 1) acc1 = fmaf(d, b1, acc1);
        if (nt > 2) acc2 = fmaf(d, b2, acc2);
        if (nt > 3) acc3 = fmaf(d, b3, acc3);
        if (nt > 4) acc4 = fmaf(d, b4, acc4);
        if (nt > 5) acc5 = fmaf(d, b5, acc5);
        if (nt > 6) acc6 = fmaf(d, b6, acc6);
        if (nt > 7) acc7 = fmaf(d, b7, acc7);
    }
    auto store_y = [&](int t, float v) {
        const float val = warp_sum32(v);
        if (lane == 0) {
            const float weighted = wts[off + t] * val;
            if constexpr (Accumulate) {
                atomicAdd(y + static_cast<size_t>(tok_ids[off + t]) * latent + row, weighted);
            } else {
                y[static_cast<size_t>(off + t) * latent + row] = weighted;
            }
        }
    };
    store_y(0, acc0);
    if (nt > 1) store_y(1, acc1);
    if (nt > 2) store_y(2, acc2);
    if (nt > 3) store_y(3, acc3);
    if (nt > 4) store_y(4, acc4);
    if (nt > 5) store_y(5, acc5);
    if (nt > 6) store_y(6, acc6);
    if (nt > 7) store_y(7, acc7);
}

template<bool Accumulate, class Address>
static void launch_scalar_buckets(
    hipStream_t stream,
    const uint8_t * base, Address address, size_t up_bytes,
    const ExpertBucketTile * tiles, int32_t n_tiles,
    const int32_t * tok_ids, const float * wts,
    const float * x, float * h, float * y_accum,
    int32_t latent, int32_t ff, float clamp) {
    k_mxfp4_bucket_up_act<<<dim3((ff + 15) / 16, n_tiles), 128, 0, stream>>>(
        base, address, tiles, tok_ids, x, h, latent, ff, clamp);
    k_mxfp4_bucket_down<Accumulate><<<dim3((latent + 3) / 4, n_tiles), 128, 0, stream>>>(
        base, address, up_bytes, tiles, tok_ids, wts, h, y_accum, latent, ff);
}

void launch_mxfp4_bucket_local(
    hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
    const ExpertBucketTile* tiles, int32_t n_tiles, const int32_t* tok_ids, const float* wts,
    const float* x, float* h, float* y_accum, int32_t latent, int32_t ff, float clamp,
    const ExpertSlotDesc* slots) {
    if (n_tiles <= 0) return;
    if (slots) launch_scalar_buckets<true>(stream, base, slots, up_bytes, tiles, n_tiles, tok_ids, wts,
                                          x, h, y_accum, latent, ff, clamp);
    else launch_scalar_buckets<true>(stream, base, stride, up_bytes, tiles, n_tiles, tok_ids, wts,
                                     x, h, y_accum, latent, ff, clamp);
}

void launch_mxfp4_bucket_peer(
    hipStream_t stream,
    const uint8_t * base, size_t stride, size_t up_bytes,
    const ExpertBucketTile * tiles, int32_t n_tiles,
    const int32_t * tok_ids, const float * wts,
    const float * x, float * h, float * partial,
    int32_t latent, int32_t ff, float clamp, const ExpertSlotDesc* slots) {
    if (n_tiles <= 0) return;
    if (slots) launch_scalar_buckets<false>(stream, base, slots, up_bytes, tiles, n_tiles, tok_ids, wts,
                                           x, h, partial, latent, ff, clamp);
    else launch_scalar_buckets<false>(stream, base, stride, up_bytes, tiles, n_tiles, tok_ids, wts,
                                      x, h, partial, latent, ff, clamp);
}

// e=0 and e=1 have FP32 subnormal scales. Encode their BF16 products
// as integers so fast-math cannot flush the scale before multiplication.
__device__ __forceinline__ uint16_t bucket_weight_bf16(unsigned code, uint8_t exponent, float scale) {
    constexpr int values[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    const int magnitude = values[code & 7];
    if (exponent < 2) {
        const int units = magnitude << (5 + exponent);
        int bits = units;
        if (units >= 512) bits = 0x180 + (units - 512) / 4;
        else if (units >= 256) bits = 0x100 + (units - 256) / 2;
        return bits | (magnitude && (code & 8) ? 0x8000 : 0);
    }
    const float value = (code & 8) ? -magnitude : magnitude;
    return f32_to_bf16_dev(magnitude ? value * scale : 0.f);
}

template<bool Down, bool Fp16, class Address>
__device__ __forceinline__ void mxfp4_bucket_wmma(
    const uint8_t* base, Address address, size_t up_bytes, const ExpertBucketTile* tiles,
    const int32_t* tokens, const float* weights, const float* input, float* output,
    int latent, int ff, float clamp) {
    const auto tile = tiles[blockIdx.y];
    const int N = Down ? latent : ff, K = Down ? ff : latent;
    const int lane = threadIdx.x & 31;
    const int u = lane & 15, half_k = (lane >> 4) * 8;
    const int n = 64 * blockIdx.x + 16 * (threadIdx.x >> 5) + u;
    const uint8_t* plane;
    int packed_row = n, n_rows = N;
    const ExpertLiveGroups* groups = nullptr;
    const uint8_t* nibbles = nullptr;
    if constexpr (std::is_pointer_v<Address>) {
        const auto slot = address[tile.slot];
        if constexpr (Down) {
            plane = base + slot.down_offset;
            if (slot.kind == ExpertSlotKind::PrunedW1W2) {
                groups = &expert_live_groups(base, slot);
                if (n < N) nibbles = plane + kZeroExpertBlocks + size_t(n) * ((slot.n_live + 1) / 2);
            }
        } else {
            plane = base + slot.up_offset;
            n_rows = slot.n_live;
            if (n < N) packed_row = expert_up_row(base, slot, n);
        }
    } else {
        plane = base + size_t(tile.slot) * address + (Down ? up_bytes : 0);
    }
    const int blocks = K / 32;
    const float* source = nullptr;
    if (u < tile.count) {
        const int row = Down ? tile.offset + u : tokens[tile.offset + u];
        source = input + size_t(row) * K;
    }
    f32x8 acc{};
    for (int b = 0; b < blocks; ++b) {
        u16x8 a0{}, a1{}, b0{}, b1{};
        uint64_t packed = 0;
        uint8_t exponent = 0;
        float scale = 0.f;
        if constexpr (std::is_pointer_v<Address>) {
            if (n < N && packed_row >= 0) {
                const size_t block = size_t(packed_row) * blocks + b;
                if (groups) {
                    packed = restore_mxfp4_pairs(nibbles, *groups, b, half_k);
                    exponent = plane[block];
                } else {
                    packed = *reinterpret_cast<const uint64_t*>(plane + 16 * block + half_k);
                    exponent = plane[size_t(16) * n_rows * blocks + block];
                }
                scale = e8m0_to_f32_half_dev(exponent);
            }
        } else {
            if (n < N) {
                const size_t block = size_t(n) * blocks + b;
                packed = *reinterpret_cast<const uint64_t*>(plane + 16 * block + half_k);
                exponent = plane[size_t(16) * N * blocks + block];
                scale = e8m0_to_f32_half_dev(exponent);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (source) {
                const int k = b * 32 + half_k + i;
                a0[i] = Fp16 ? f32_to_fp16_dev(source[k]) : f32_to_bf16_dev(source[k]);
                a1[i] = Fp16 ? f32_to_fp16_dev(source[k + 16]) : f32_to_bf16_dev(source[k + 16]);
            }
            const unsigned code = (packed >> (8 * i)) & 0xff;
            const uint16_t lo = bucket_weight_bf16(code & 15, exponent, scale);
            const uint16_t hi = bucket_weight_bf16(code >> 4, exponent, scale);
            // MXFP4 values are exact in BF16 for finite, representable scales.
            b0[i] = Fp16 ? f32_to_fp16_dev(bf16_to_f32_dev(lo)) : lo;
            b1[i] = Fp16 ? f32_to_fp16_dev(bf16_to_f32_dev(hi)) : hi;
        }
        if constexpr (Fp16) {
            acc = nc_wmma_f32_16x16x16_f16(__builtin_bit_cast(fp16x8, a0), __builtin_bit_cast(fp16x8, b0), acc);
            acc = nc_wmma_f32_16x16x16_f16(__builtin_bit_cast(fp16x8, a1), __builtin_bit_cast(fp16x8, b1), acc);
        } else {
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(as_bf16x8(a0), as_bf16x8(b0), acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(as_bf16x8(a1), as_bf16x8(b1), acc);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (half_k + i < tile.count && n < N) {
            const int route = tile.offset + half_k + i;
            if constexpr (std::is_pointer_v<Address> && !Down)
                output[size_t(route) * N + n] = packed_row < 0 ? 0.f : relu_clamp_sqr_dev(acc[i], clamp);
            else
                output[size_t(route) * N + n] = Down ? weights[route] * acc[i] : relu_clamp_sqr_dev(acc[i], clamp);
        }
    }
}

template<bool Fp16, class Address>
__global__ __launch_bounds__(128) void k_mxfp4_bucket_up_wmma(
    const uint8_t* base, Address address, size_t up_bytes, const ExpertBucketTile* tiles,
    const int32_t* tokens, const float* x, float* h, int latent, int ff, float clamp) {
    mxfp4_bucket_wmma<false, Fp16>(base, address, up_bytes, tiles, tokens, nullptr, x, h, latent, ff, clamp);
}

template<bool Fp16, class Address>
__global__ __launch_bounds__(128) void k_mxfp4_bucket_down_wmma(
    const uint8_t* base, Address address, size_t up_bytes, const ExpertBucketTile* tiles,
    const float* weights, const float* h, float* partial, int latent, int ff) {
    mxfp4_bucket_wmma<true, Fp16>(base, address, up_bytes, tiles, nullptr, weights, h, partial, latent, ff, 0.f);
}

template<bool Fp16, class Address>
static void launch_wmma_buckets(hipStream_t stream, const uint8_t* base, Address address, size_t up_bytes,
                                const ExpertBucketTile* tiles, int n_tiles, const int32_t* tok_ids,
                                const float* wts, const float* x, float* h, float* partial, int latent,
                                int ff, float clamp) {
    const dim3 up((ff + 63) / 64, n_tiles), down((latent + 63) / 64, n_tiles);
    k_mxfp4_bucket_up_wmma<Fp16><<<up, 128, 0, stream>>>(base, address, up_bytes, tiles, tok_ids, x, h, latent, ff, clamp);
    k_mxfp4_bucket_down_wmma<Fp16><<<down, 128, 0, stream>>>(base, address, up_bytes, tiles, wts, h, partial, latent, ff);
}

void launch_bucket16(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                     const ExpertBucketTile* tiles, int32_t n_tiles,
                     const int32_t* tok_ids, const float* wts, const float* x, float* h,
                     float* partial, int32_t latent, int32_t ff, float clamp, bool use_fp16,
                     const ExpertSlotDesc* slots) {
    if (n_tiles <= 0) return;
    if (use_fp16) {
        if (slots) launch_wmma_buckets<true>(stream, base, slots, up_bytes, tiles, n_tiles, tok_ids, wts, x, h, partial, latent, ff, clamp);
        else launch_wmma_buckets<true>(stream, base, stride, up_bytes, tiles, n_tiles, tok_ids, wts, x, h, partial, latent, ff, clamp);
    } else {
        if (slots) launch_wmma_buckets<false>(stream, base, slots, up_bytes, tiles, n_tiles, tok_ids, wts, x, h, partial, latent, ff, clamp);
        else launch_wmma_buckets<false>(stream, base, stride, up_bytes, tiles, n_tiles, tok_ids, wts, x, h, partial, latent, ff, clamp);
    }
}

__global__ void k_bucket_reduce(const float* partial, const int32_t* offsets, const int32_t* indices,
                                float* sum, int L, int first, int count) {
    const int token = blockIdx.y;
    const int d = 256 * blockIdx.x + threadIdx.x;
    if (d >= L || offsets[token] == offsets[token + 1]) return;
    float& dst = sum[size_t(token) * L + d];
    float acc = dst;
    for (int i = offsets[token]; i < offsets[token + 1]; ++i) {
        const int j = indices[i] - first;
        if (j >= 0 && j < count) acc = __fadd_rn(acc, partial[size_t(j) * L + d]);
    }
    dst = acc;
}

__global__ void k_bucket_reduce_vec4(const float4* partial, const int32_t* offsets, const int32_t* indices,
                                     float4* sum, int stride, int first, int count) {
    const int token = blockIdx.y;
    const int d = 256 * blockIdx.x + threadIdx.x;
    const int begin = offsets[token], end = offsets[token + 1];
    if (d >= stride || begin == end) return;
    float4& dst = sum[size_t(token) * stride + d];
    float4 acc = dst;
    for (int i = begin; i < end; ++i) {
        const int j = indices[i] - first;
        if (j >= 0 && j < count) {
            const float4 v = partial[size_t(j) * stride + d];
            acc.x = __fadd_rn(acc.x, v.x);
            acc.y = __fadd_rn(acc.y, v.y);
            acc.z = __fadd_rn(acc.z, v.z);
            acc.w = __fadd_rn(acc.w, v.w);
        }
    }
    dst = acc;
}

void launch_bucket_reduce(hipStream_t stream, const float* partial, const int32_t* offsets,
                          const int32_t* indices, float* sum, int M, int L, int first, int count) {
    if (M <= 0) return;
    if (L % 4 == 0 && ((reinterpret_cast<uintptr_t>(partial) | reinterpret_cast<uintptr_t>(sum)) & 15) == 0) {
        const int stride = L / 4;
        k_bucket_reduce_vec4<<<dim3((stride + 255) / 256, M), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(partial), offsets, indices, reinterpret_cast<float4*>(sum), stride, first, count);
    } else {
        k_bucket_reduce<<<dim3((L + 255) / 256, M), 256, 0, stream>>>(partial, offsets, indices, sum, L, first, count);
    }
}


// Q8_32-parity peer prefill (MOFU_NEMO_PEER_PRECISION=q8, the prefill default).
// Mirrors the CPU fold path (run_expert_mxfp4_batch_cpu) instead of the FP32 GPU0 path:
//   x  : the CPU's own Q8_32 blocks (uploaded verbatim, so activation quantization is bit-identical),
//   h  = relu_clamp_sqr(sum_b (e8m0_half(w_b) * x_b.d) * isum_b)   (exact int32 block dot products),
//   hq = quantize_q8_32(h)          (same absmax/127, round-half-away-from-zero, clamp +-127),
//   y  = weight * sum_b (e8m0_half(w_b) * hq_b.d) * isum_b.
// Only the float reduction order across blocks differs from the AVX2/AVX-512 CPU kernels (~1 ulp).
struct Q8BlockDev { float d; int32_t sum_q; int8_t qs[32]; };
static_assert(sizeof(Q8BlockDev) == 40, "Q8BlockDev must match nc::Q8Block32");

__constant__ int8_t c_mxfp4_i8[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

__device__ __forceinline__ int mxfp4_q8_isum_u4(uint4 q4, const int8_t* q) {
    const uint32_t w[4] = {q4.x, q4.y, q4.z, q4.w};
    int isum = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t u = w[g];
        const int j0 = g * 4;
        isum += int(c_mxfp4_i8[(u >>  0) & 0xFu]) * int(q[j0 + 0]);
        isum += int(c_mxfp4_i8[(u >>  4) & 0xFu]) * int(q[j0 + 16]);
        isum += int(c_mxfp4_i8[(u >>  8) & 0xFu]) * int(q[j0 + 1]);
        isum += int(c_mxfp4_i8[(u >> 12) & 0xFu]) * int(q[j0 + 17]);
        isum += int(c_mxfp4_i8[(u >> 16) & 0xFu]) * int(q[j0 + 2]);
        isum += int(c_mxfp4_i8[(u >> 20) & 0xFu]) * int(q[j0 + 18]);
        isum += int(c_mxfp4_i8[(u >> 24) & 0xFu]) * int(q[j0 + 3]);
        isum += int(c_mxfp4_i8[(u >> 28) & 0xFu]) * int(q[j0 + 19]);
    }
    return isum;
}

__device__ __forceinline__ int warp_isum32(int v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// One wave quantizes one 32-value block exactly like nc::quantize_f32_to_q8_32.
__device__ __forceinline__ void quantize_block_q8_wave(float v, int lane, Q8BlockDev& out) {
    const float amax = warp_max32(fabsf(v));
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int q = min(127, max(-127, int(roundf(v * id))));
    const int sum = warp_isum32(q);
    out.qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) { out.d = amax / 127.0f; out.sum_q = sum; }
}

// grid (ff/32, routes), 128 threads: 4 waves x 8 rows -> one 32-row hidden block per workgroup (split-plane coalesced!).
template<class Address>
__global__ __launch_bounds__(128) void k_grouped_up_q8(
    const uint8_t* __restrict__ base, Address address, const ExpertRoute* __restrict__ routes,
    const Q8BlockDev* __restrict__ xq, Q8BlockDev* __restrict__ hq, int latent, int ff, float clamp) {
    const int j = blockIdx.y;
    const ExpertRoute route = routes[j];
    const int nbx = latent / 32, nbh = ff / 32;
    const uint8_t* w_up;
    if constexpr (std::is_pointer_v<Address>) w_up = base + address[route.slot].up_offset;
    else w_up = base + static_cast<size_t>(route.slot) * address;
    const uint4* qs_base = reinterpret_cast<const uint4*>(w_up);
    const uint8_t* e_base = w_up + static_cast<size_t>(ff) * nbx * 16u;
    const Q8BlockDev* x_tok = xq + static_cast<size_t>(route.token) * nbx;
    __shared__ int8_t sq[768];
    __shared__ float sd[24];
    __shared__ float sh[32];
    for (int i = threadIdx.x; i < latent; i += 128) sq[i] = x_tok[i / 32].qs[i % 32];
    for (int i = threadIdx.x; i < nbx; i += 128) sd[i] = x_tok[i].d;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub_warp = lane >> 3, sub_lane = lane & 7;
    for (int k = 0; k < 2; ++k) {
        const int r = warp * 8 + k * 4 + sub_warp;
        const int grow = blockIdx.x * 32 + r;
        const uint4* qs_row = qs_base + static_cast<size_t>(grow) * nbx;
        const uint8_t* e_row = e_base + static_cast<size_t>(grow) * nbx;
        float acc = 0.0f;
        for (int b = sub_lane; b < nbx; b += 8)
            acc += (e8m0_to_f32_half_dev(e_row[b]) * sd[b]) * static_cast<float>(mxfp4_q8_isum_u4(qs_row[b], sq + b * 32));
        acc += __shfl_xor(acc, 4, 32);
        acc += __shfl_xor(acc, 2, 32);
        acc += __shfl_xor(acc, 1, 32);
        if (sub_lane == 0) sh[r] = relu_clamp_sqr_dev(acc, clamp);
    }
    __syncthreads();
    if (warp == 0) quantize_block_q8_wave(sh[lane], lane, hq[static_cast<size_t>(j) * nbh + blockIdx.x]);
}

// grid (latent/4, routes), 128 threads: one wave per output row (split-plane coalesced!).
template<class Address>
__global__ __launch_bounds__(128) void k_grouped_down_q8(
    const uint8_t* __restrict__ base, Address address, size_t up_bytes, const ExpertRoute* __restrict__ routes,
    const Q8BlockDev* __restrict__ hq, float* __restrict__ y, int latent, int ff) {
    const int j = blockIdx.y;
    const ExpertRoute route = routes[j];
    const int nbh = ff / 32;
    const uint8_t* w_down;
    if constexpr (std::is_pointer_v<Address>) w_down = base + address[route.slot].down_offset;
    else w_down = base + static_cast<size_t>(route.slot) * address + up_bytes;
    const uint4* qs_base = reinterpret_cast<const uint4*>(w_down);
    const uint8_t* e_base = w_down + static_cast<size_t>(latent) * nbh * 16u;
    const Q8BlockDev* hj = hq + static_cast<size_t>(j) * nbh;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= latent) return;
    const uint4* qs_row = qs_base + static_cast<size_t>(row) * nbh;
    const uint8_t* e_row = e_base + static_cast<size_t>(row) * nbh;
    float acc = 0.0f;
    for (int b = lane; b < nbh; b += 32)
        acc += (e8m0_to_f32_half_dev(e_row[b]) * hj[b].d) * static_cast<float>(mxfp4_q8_isum_u4(qs_row[b], hj[b].qs));
    acc = warp_sum32(acc);
    if (lane == 0) y[static_cast<size_t>(j) * latent + row] = acc * route.weight;
}

template<class Address>
static void launch_grouped_q8(hipStream_t stream, const uint8_t* base, Address address, size_t up_bytes,
                              const ExpertRoute* routes, int count, const void* x_q8, void* h_q8,
                              float* partial, int latent, int ff, float clamp) {
    k_grouped_up_q8<<<dim3(ff / 32, count), 128, 0, stream>>>(base, address, routes,
        static_cast<const Q8BlockDev*>(x_q8), static_cast<Q8BlockDev*>(h_q8), latent, ff, clamp);
    k_grouped_down_q8<<<dim3((latent + 3) / 4, count), 128, 0, stream>>>(base, address, up_bytes, routes,
        static_cast<const Q8BlockDev*>(h_q8), partial, latent, ff);
}

void launch_mxfp4_peer_grouped_q8(hipStream_t stream, const uint8_t* base, size_t stride, size_t up_bytes,
                                  const ExpertRoute* routes, int count, const void* x_q8, void* h_q8,
                                  float* partial, int latent, int ff, float clamp, const ExpertSlotDesc* slots) {
    if (count <= 0) return;
    if (slots) launch_grouped_q8(stream, base, slots, up_bytes, routes, count, x_q8, h_q8, partial, latent, ff, clamp);
    else launch_grouped_q8(stream, base, stride, up_bytes, routes, count, x_q8, h_q8, partial, latent, ff, clamp);
}

// ---- Persistent GPU1 (RX 9060 XT) M=1 Decode Doorbell Worker ----
__device__ __forceinline__ int32_t peer_sys_load_i32(const int32_t * p, int order) {
#if __has_builtin(__scoped_atomic_load_n)
    return __scoped_atomic_load_n(p, order, __MEMORY_SCOPE_SYSTEM);
#else
    return __hip_atomic_load(p, order, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ uint32_t peer_sys_load_u32(const uint32_t * p, int order) {
#if __has_builtin(__scoped_atomic_load_n)
    return __scoped_atomic_load_n(p, order, __MEMORY_SCOPE_SYSTEM);
#else
    return __hip_atomic_load(p, order, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void peer_sys_store_i32(int32_t * p, int32_t v) {
#if __has_builtin(__scoped_atomic_store_n)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
#else
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ uint32_t peer_dev_fetch_add(uint32_t * p, uint32_t v) {
#if __has_builtin(__scoped_atomic_fetch_add)
    return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
#else
    return __hip_atomic_fetch_add(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_DEVICE);
#endif
}

__device__ __forceinline__ uint32_t peer_dev_load(const uint32_t * p) {
#if __has_builtin(__scoped_atomic_load_n)
    return __scoped_atomic_load_n(p, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_DEVICE);
#endif
}

__device__ __forceinline__ void peer_dev_store(uint32_t * p, uint32_t v) {
#if __has_builtin(__scoped_atomic_store_n)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
#else
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_DEVICE);
#endif
}

// Persistent worker: Block-0-only PCIe leader + 128-bit coalesced PCIe I/O + device-scope broadcast.
// Eliminates 12x redundant PCIe polling and 48x scalar PCIe reads across blocks (~200 us -> ~10 us)!
template<class Address>
__global__ __launch_bounds__(256, 1) void k_peer_persistent_mxfp4(
    const uint8_t * __restrict__ base,
    Address address,
    size_t up_bytes,
    PeerDoorbell * __restrict__ db,
    float * __restrict__ h_scratch,
    float * __restrict__ d_x_cache,
    ExpertRoute * __restrict__ d_r_cache,
    uint32_t * __restrict__ d_bar,
    int32_t M, int32_t latent_dim,
    int32_t ff_dim,
    float relu_clamp,
    int32_t n_blocks,
    uint64_t timeout_ticks) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = bid * 8 + wid;
    const int total_warps = n_blocks * 8;

    __shared__ int32_t s_seq;
    __shared__ int32_t s_n_routes;
    __shared__ ExpertRoute s_routes[PeerDoorbell::max_routes];
    __shared__ __align__(16) float sX[PeerDoorbell::max_tokens * 768];

    int32_t last_seq = 0;
    uint32_t bar_epoch = 0;
    const int items4 = (M * latent_dim) >> 2;

    while (true) {
        if (bid == 0) {
            if (tid == 0) {
                const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
                int32_t seq = last_seq;
                while (seq == last_seq) {
                    seq = peer_sys_load_i32(&db->cmd_seq, __ATOMIC_RELAXED);
                    if (seq != last_seq) break;
                    if (static_cast<uint64_t>(wall_clock64()) - t0 >= timeout_ticks) {
                        peer_sys_store_i32(&db->timed_out, 1);
                        seq = -1;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
                if (seq > 0) {
                    (void)peer_sys_load_i32(&db->cmd_seq, __ATOMIC_ACQUIRE);
                    const int32_t nr = peer_sys_load_i32(&db->n_routes, __ATOMIC_RELAXED);
                    s_n_routes = nr;
                    d_bar[3] = static_cast<uint32_t>(nr);
                }
                s_seq = seq;
            }
            __syncthreads();
            const int32_t seq = s_seq;
            if (seq > 0) {
                const int r_words = s_n_routes * static_cast<int>(sizeof(ExpertRoute) / sizeof(uint32_t));
                const uint32_t * r_u32 = reinterpret_cast<const uint32_t *>(db->routes);
                uint32_t * sr_u32 = reinterpret_cast<uint32_t *>(s_routes);
                uint32_t * dr_u32 = reinterpret_cast<uint32_t *>(d_r_cache);
                if (tid < r_words) {
                    const uint32_t v = r_u32[tid];
                    sr_u32[tid] = v;
                    dr_u32[tid] = v;
                }
                for (int i = tid; i < items4; i += blockDim.x) {
                    const float4 v = reinterpret_cast<const float4*>(db->x_in)[i];
                    reinterpret_cast<float4*>(sX)[i] = v;
                    reinterpret_cast<float4*>(d_x_cache)[i] = v;
                }
                __syncthreads();
                if (tid == 0) {
                    __threadfence();
                    peer_dev_store(&d_bar[2], static_cast<uint32_t>(seq));
                }
            } else {
                if (tid == 0) {
                    __threadfence();
                    peer_dev_store(&d_bar[2], 0xFFFFFFFFu);
                }
            }
        } else {
            // Blocks 1..n_blocks-1: zero PCIe traffic! Spin purely on GPU1 L2 d_bar[2].
            if (tid == 0) {
                const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
                uint32_t cur = static_cast<uint32_t>(last_seq);
                while (cur == static_cast<uint32_t>(last_seq)) {
                    cur = peer_dev_load(&d_bar[2]);
                    if (cur != static_cast<uint32_t>(last_seq)) break;
                    if (static_cast<uint64_t>(wall_clock64()) - t0 >= timeout_ticks) {
                        cur = 0xFFFFFFFFu;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
                s_seq = (cur == 0xFFFFFFFFu) ? -1 : static_cast<int32_t>(cur);
                if (s_seq > 0) s_n_routes = static_cast<int32_t>(d_bar[3]);
            }
            __syncthreads();
            if (s_seq > 0) {
                const int r_words = s_n_routes * static_cast<int>(sizeof(ExpertRoute) / sizeof(uint32_t));
                const uint32_t * dr_u32 = reinterpret_cast<const uint32_t *>(d_r_cache);
                uint32_t * sr_u32 = reinterpret_cast<uint32_t *>(s_routes);
                if (tid < r_words) sr_u32[tid] = dr_u32[tid];
                for (int i = tid; i < items4; i += blockDim.x)
                    reinterpret_cast<float4*>(sX)[i] = reinterpret_cast<const float4*>(d_x_cache)[i];
                __syncthreads();
            }
        }

        const int32_t seq = s_seq;
        if (seq < 0) {
            ++bar_epoch;
            const uint32_t target = bar_epoch * static_cast<uint32_t>(n_blocks);
            if (tid == 0) {
                __threadfence();
                peer_dev_fetch_add(&d_bar[1], 1u);
                if (bid == 0) {
                    const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
                    while (peer_dev_load(&d_bar[1]) < target) {
                        if (static_cast<uint64_t>(wall_clock64()) - t0 >= timeout_ticks) break;
                        __builtin_amdgcn_s_sleep(1);
                    }
                    d_bar[0] = 0u;
                    d_bar[1] = 0u;
                    d_bar[2] = 0u;
                    d_bar[3] = 0u;
                    __threadfence_system();
                    peer_sys_store_i32(&db->done_seq, -1);
                }
            }
            return;
        }
        last_seq = seq;
        const int32_t n_routes = s_n_routes;

        // Phase 1: Up projection + relu_clamp_sqr (4 rows per Wave32 via 8-lane sub-warps, 128-bit coalesced!).
        const int sub_warp = lane >> 3;
        const int sub_lane = lane & 7;
        const int quads_per_route = ff_dim >> 2;
        const int total_up_quads = n_routes * quads_per_route;
        for (int idx = global_warp; idx < total_up_quads; idx += total_warps) {
            const int r_idx = idx / quads_per_route;
            const int row = (idx - r_idx * quads_per_route) * 4 + sub_warp;
            if constexpr (std::is_pointer_v<Address>) {
                const auto route = s_routes[r_idx];
                const float* x = sX + size_t(route.token) * latent_dim;
                const float value = expert_up_act_slot(base, address[route.slot], x, row, latent_dim, sub_lane, relu_clamp);
                if (sub_lane == 0) h_scratch[static_cast<size_t>(r_idx) * ff_dim + row] = value;
            } else {
                const uint8_t * w_up = base + static_cast<size_t>(s_routes[r_idx].slot) * address;
                const float v = expert_up_dot_split(w_up, sX + size_t(s_routes[r_idx].token) * latent_dim,
                                                    row, latent_dim, ff_dim, sub_lane);
                if (sub_lane == 0) h_scratch[static_cast<size_t>(r_idx) * ff_dim + row] = relu_clamp_sqr_dev(v, relu_clamp);
            }
        }

        // Device-scope grid barrier between Phase 1 (up) and Phase 2 (down).
        __syncthreads();
        ++bar_epoch;
        const uint32_t target = bar_epoch * static_cast<uint32_t>(n_blocks);
        if (tid == 0) {
            __threadfence();
            peer_dev_fetch_add(&d_bar[0], 1u);
            const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
            while (peer_dev_load(&d_bar[0]) < target) {
                if (static_cast<uint64_t>(wall_clock64()) - t0 >= timeout_ticks) {
                    peer_sys_store_i32(&db->timed_out, 1);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            __threadfence();
        }
        __syncthreads();

        // Phase 2: Down projection -> stage summed output in GPU1 L2 d_x_cache (zero scattered PCIe writes!).
        for (int out = global_warp; out < M * latent_dim; out += total_warps) {
            const int token = out / latent_dim;
            const int row = out % latent_dim;
            float sum = 0.0f;
            for (int j = 0; j < n_routes; ++j) {
                if (s_routes[j].token != token) continue;
                if constexpr (std::is_pointer_v<Address>) {
                    const float* hj = h_scratch + static_cast<size_t>(j) * ff_dim;
                    const float val = expert_down_dot_slot(base, address[s_routes[j].slot], hj, row, latent_dim, ff_dim, lane);
                    if (lane == 0) sum = fmaf(s_routes[j].weight, val, sum);
                } else {
                    const uint8_t* w_down = base + static_cast<size_t>(s_routes[j].slot) * address + up_bytes;
                    const float * hj = h_scratch + static_cast<size_t>(j) * ff_dim;
                    const float val = expert_down_dot_split(w_down, hj, row, latent_dim, ff_dim, lane);
                    if (lane == 0) sum = fmaf(s_routes[j].weight, val, sum);
                }
            }
            if (lane == 0) d_x_cache[out] = sum;
        }

        // Block 0 publishes the results after every block has written its outputs.
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            peer_dev_fetch_add(&d_bar[1], 1u);
        }
        if (bid == 0) {
            if (tid == 0) {
                const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
                while (peer_dev_load(&d_bar[1]) < target) {
                    if (static_cast<uint64_t>(wall_clock64()) - t0 >= timeout_ticks) {
                        peer_sys_store_i32(&db->timed_out, 1);
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
                __threadfence();
            }
            __syncthreads();
            for (int i = tid; i < items4; i += blockDim.x)
                reinterpret_cast<float4*>(db->y_out)[i] = reinterpret_cast<const float4*>(d_x_cache)[i];
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                peer_sys_store_i32(&db->done_seq, seq);
            }
        }
    }
}

void launch_peer_persistent_mxfp4(
    hipStream_t stream,
    const uint8_t * base,
    size_t pair_bytes,
    size_t up_bytes,
    PeerDoorbell * d_db,
    float * h_scratch,
    float * d_x_cache,
    ExpertRoute * d_r_cache,
    uint32_t * d_bar,
    int32_t M, int32_t latent_dim,
    int32_t ff_dim,
    float relu_clamp,
    int32_t n_blocks,
    uint64_t timeout_ticks, const ExpertSlotDesc* slots) {
    if (slots) {
        k_peer_persistent_mxfp4<<<dim3(n_blocks), 256, 0, stream>>>(
            base, slots, up_bytes, d_db, h_scratch, d_x_cache, d_r_cache, d_bar,
            M, latent_dim, ff_dim, relu_clamp, n_blocks, timeout_ticks);
    } else {
        k_peer_persistent_mxfp4<<<dim3(n_blocks), 256, 0, stream>>>(
            base, pair_bytes, up_bytes, d_db, h_scratch, d_x_cache, d_r_cache, d_bar,
            M, latent_dim, ff_dim, relu_clamp, n_blocks, timeout_ticks);
    }
}

// ============================================================================
// 8. Argmax + Nonfinite Check
// ============================================================================

__global__ __launch_bounds__(256) void k_argmax_stage1(
    const float * __restrict__ logits, int32_t n_vocab,
    int32_t * __restrict__ blk_id, float * __restrict__ blk_val, int32_t * __restrict__ nonfinite) {
    float best_v = -1e30f;
    int32_t best_i = -1;
    int nf = 0;
    const size_t row = blockIdx.y;
    logits += row * n_vocab;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n_vocab; i += gridDim.x * 256) {
        const float v = logits[i];
        if ((__float_as_uint(v) & 0x7f800000u) == 0x7f800000u) { nf = 1; continue; }
        if (v > best_v || (v == best_v && (best_i < 0 || i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }
    if (nf) atomicOr(nonfinite + row, 1);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = best_v; si[threadIdx.x >> 5] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0]; int32_t bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] >= 0 && (bi < 0 || si[w] < bi))) {
                bv = sv[w]; bi = si[w];
            }
        }
        const size_t index = row * gridDim.x + blockIdx.x;
        blk_id[index] = bi;
        blk_val[index] = bv;
    }
}

__global__ __launch_bounds__(128) void k_argmax_stage2(
    const int32_t * __restrict__ blk_id, const float * __restrict__ blk_val,
    int32_t * __restrict__ out_id, float * __restrict__ out_val) {
    const size_t row = blockIdx.x;
    const size_t index = row * (kArgmaxScratchPerRow - 1) + threadIdx.x;
    float v = blk_val[index];
    int32_t id = blk_id[index];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off, 32);
        const int32_t oi = __shfl_xor(id, off, 32);
        if (ov > v || (ov == v && oi >= 0 && (id < 0 || oi < id))) { v = ov; id = oi; }
    }
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = v; si[threadIdx.x >> 5] = id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0]; int32_t bi = si[0];
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] >= 0 && (bi < 0 || si[w] < bi))) { bv = sv[w]; bi = si[w]; }
        }
        out_id[row] = bi;
        out_val[row] = bv;
    }
}

void launch_argmax_f32(
    hipStream_t stream, const float * logits, int32_t n_vocab,
    int32_t * out_id, float * out_val, int32_t * out_nonfinite, int32_t rows) {
    constexpr int32_t kBlocks = kArgmaxScratchPerRow - 1;
    (void)hipMemsetAsync(out_nonfinite, 0, size_t(rows) * sizeof(int32_t), stream);
    k_argmax_stage1<<<dim3(kBlocks, rows), 256, 0, stream>>>(logits, n_vocab, out_id + rows, out_val + rows, out_nonfinite);
    k_argmax_stage2<<<rows, kBlocks, 0, stream>>>(out_id + rows, out_val + rows, out_id, out_val);
}

} // namespace nc
