// Shared RDNA 4 (gfx1200 / gfx1201) FITQ 1.0 linear algebra kernels (t2/t4/t5/t6 packed and plain8).
// Layout and decode constants from Morrowmake/fitq FORMAT.md v1.0.5 (Copyright 2026 Morrowmake, Apache-2.0).
#include <rdna4/fitq_kernels.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace rdna4::fitq::gpu {
namespace {

using Fit4 = unsigned __attribute__((ext_vector_type(4)));
using Fit2 = int __attribute__((ext_vector_type(2)));
using Fit8 = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float fp16_to_f32(std::uint16_t h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

template<int B>
__device__ __forceinline__ Fit4 fit_decode_shfl(const unsigned* p, int row, int shfl_base) {
    const unsigned cur = p[row];
    const unsigned prev = __shfl(cur, shfl_base | ((row + 15) & 15), 32);
    const Fit4 x = {(prev << 8) | (cur >> 24), (prev << 16) | (cur >> 16), (prev << 24) | (cur >> 8), cur};
    if constexpr (B == 2) {
        const Fit4 r1 = x * Fit4{0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
        return r1 + (r1 & 0x87878787u) * 0x11u;
    } else {
        const unsigned* f = p + 16;
        Fit4 fine;
        if constexpr (B == 4) {
            const unsigned u = f[row];
            fine = Fit4{u, u >> 2, u >> 4, u >> 6} & 0x03030303u;
        } else if constexpr (B == 5) {
            const unsigned* g = f + 3 * (row >> 1);
            const unsigned a = g[0], b = g[1], c = g[2];
            if (row & 1) {
                fine = Fit4{c, c >> 3, ((a >> 6) & 0x03030303u) | ((b >> 4) & 0x04040404u),
                            ((b >> 7) & 0x01010101u) | ((c >> 5) & 0x06060606u)};
            } else {
                fine = Fit4{a, a >> 3, b, b >> 3};
            }
            fine &= 0x07070707u;
        } else {
            const unsigned u = f[2 * row], v = f[2 * row + 1];
            fine = Fit4{u, u >> 4, v, v >> 4} & 0x0f0f0f0fu;
        }
        const Fit4 a = x * Fit4{0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
        const Fit4 b = x * Fit4{0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
        const Fit4 coarse = (a & 0x0f0f0f0fu) + ((a >> 4) & 0x0f0f0f0fu) + (b & 0x0f0f0f0fu);
        return coarse * (B == 4 ? 1u : 4u) + fine * (B == 4 ? 4u : B == 5 ? 7u : 3u);
    }
}

template<int B>
__device__ __forceinline__ Fit4 fit_decode(const unsigned* p, int row) {
    const unsigned prev = p[(row + 15) & 15], cur = p[row];
    const Fit4 x = {(prev << 8) | (cur >> 24), (prev << 16) | (cur >> 16), (prev << 24) | (cur >> 8), cur};
    if constexpr (B == 2) {
        const Fit4 r1 = x * Fit4{0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
        return r1 + (r1 & 0x87878787u) * 0x11u;
    } else {
        const unsigned* f = p + 16;
        Fit4 fine;
        if constexpr (B == 4) {
            const unsigned u = f[row];
            fine = Fit4{u, u >> 2, u >> 4, u >> 6} & 0x03030303u;
        } else if constexpr (B == 5) {
            const unsigned* g = f + 3 * (row >> 1);
            const unsigned a = g[0], b = g[1], c = g[2];
            if (row & 1) {
                fine = Fit4{c, c >> 3, ((a >> 6) & 0x03030303u) | ((b >> 4) & 0x04040404u),
                            ((b >> 7) & 0x01010101u) | ((c >> 5) & 0x06060606u)};
            } else {
                fine = Fit4{a, a >> 3, b, b >> 3};
            }
            fine &= 0x07070707u;
        } else {
            const unsigned u = f[2 * row], v = f[2 * row + 1];
            fine = Fit4{u, u >> 4, v, v >> 4} & 0x0f0f0f0fu;
        }
        const Fit4 a = x * Fit4{0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
        const Fit4 b = x * Fit4{0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
        const Fit4 coarse = (a & 0x0f0f0f0fu) + ((a >> 4) & 0x0f0f0f0fu) + (b & 0x0f0f0f0fu);
        return coarse * (B == 4 ? 1u : 4u) + fine * (B == 4 ? 4u : B == 5 ? 7u : 3u);
    }
}

__device__ __forceinline__ float fit_sign(const std::uint8_t* s, int i) {
    return (s[i >> 3] >> (i & 7)) & 1 ? -1.f : 1.f;
}

// Five low butterfly stages stay within wave32; higher stages use LDS and registers.
template<bool OUT, int BS, int T>
__global__ __launch_bounds__(T) void k_fit_had(const float* __restrict__ x, float* __restrict__ y,
                                               const std::uint8_t* __restrict__ s, int width) {
    constexpr int R = BS / T;
    __shared__ float v[BS];
    float reg[R];
    const int t = threadIdx.x;
    const std::size_t start = std::size_t(blockIdx.x) * BS;
    const int off = int(start % std::size_t(width));
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int l = j * T + t;
        float a = x[start + l] * (OUT ? 1.f : fit_sign(s, off + l));
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const float b = __shfl_xor(a, d, 32);
            a = (t & d) ? b - a : a + b;
        }
        reg[j] = a;
    }
    if constexpr (T > 32) {
#pragma unroll
        for (int j = 0; j < R; ++j) v[j * T + t] = reg[j];
        __syncthreads();
#pragma unroll
        for (int gap = 32; gap < T; gap *= 2) {
            for (int j = t; j < BS / 2; j += T) {
                const int k = j + (j & ~(gap - 1));
                const float a = v[k], b = v[k + gap];
                v[k] = a + b;
                v[k + gap] = a - b;
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < R; ++j) reg[j] = v[j * T + t];
    }
#pragma unroll
    for (int gap = 1; gap < R; gap *= 2) {
#pragma unroll
        for (int j = 0; j < R; ++j) {
            if (!(j & gap)) {
                const float a = reg[j], b = reg[j + gap];
                reg[j] = a + b;
                reg[j + gap] = a - b;
            }
        }
    }
    const float norm = rsqrtf(float(BS));
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int l = j * T + t;
        y[start + l] = reg[j] * norm * (OUT ? fit_sign(s, off + l) : 1.f);
    }
}

__global__ __launch_bounds__(256) void k_fit_quant(const float* __restrict__ x, std::int8_t* __restrict__ q,
                                                   float2* __restrict__ meta, int K) {
    __shared__ float peaks[8];
    __shared__ int sums[8];
    const int m = blockIdx.x, t = threadIdx.x, lane = t & 31;
    float peak = 1.e-8f;
    x += std::size_t(m) * K;
    q += std::size_t(m) * K;
    const auto* v = reinterpret_cast<const float4*>(x);
    for (int i = t; i < K / 4; i += 256) {
        const float4 z = v[i];
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w))));
    }
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    if (!lane) peaks[t >> 5] = peak;
    __syncthreads();
    peak = peaks[lane & 7];
    for (int d = 4; d; d /= 2) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    const float inv = 127.f / peak;
    int sum = 0;
    auto* q4 = reinterpret_cast<char4*>(q);
    for (int i = t; i < K / 4; i += 256) {
        const float4 z = v[i];
        const int a = __float2int_rn(z.x * inv), b = __float2int_rn(z.y * inv);
        const int c = __float2int_rn(z.z * inv), d = __float2int_rn(z.w * inv);
        q4[i] = make_char4(a, b, c, d);
        sum += a + b + c + d;
    }
    for (int d = 16; d; d /= 2) sum += __shfl_down(sum, d, 32);
    if (!lane) sums[t >> 5] = sum;
    __syncthreads();
    if (!t) {
        int total = 0;
        for (int j = 0; j < 8; ++j) total += sums[j];
        meta[m] = make_float2(peak / 127.f, float(total));
    }
}

struct ScaleInfo {
    const std::uint16_t* scales;
    float unit;
    float centre;
};

__device__ __forceinline__ float fit_result(int dot, float2 meta, ScaleInfo s, int n) {
    return (float(dot) - meta.y * s.centre) * (meta.x * s.unit * fp16_to_f32(s.scales[n]));
}

template<int B, int M>
__global__ __launch_bounds__(256) void k_fit_mv(const unsigned* __restrict__ p, const Fit4* __restrict__ x,
                                                const float2* __restrict__ meta, float* __restrict__ y,
                                                ScaleInfo s, int K, int N) {
    const int tid = threadIdx.x, row = tid & 15, lane = tid >> 4, n = blockIdx.x * 16 + row;
    const int tiles = K / 16;
    int acc[M] = {};
    __shared__ int partial[M][256];
#pragma unroll 2
    for (int k = lane; k < tiles; k += 16) {
        const Fit4 vals = fit_decode<B>(p + (std::size_t(blockIdx.x) * tiles + k) * (8 * B), row);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const Fit4 act = x[std::size_t(m) * tiles + k];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#ifdef __HIP_DEVICE_COMPILE__
                acc[m] = __builtin_amdgcn_sudot4(false, vals[i], true, act[i], acc[m], false);
#endif
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) partial[m][tid] = acc[m];
    __syncthreads();
    if (tid < 16) {
        for (int m = 0; m < M; ++m) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) sum += partial[m][j * 16 + tid];
            y[std::size_t(m) * N + n] = fit_result(sum, meta[m], s, n);
        }
    }
}

template<int M>
__global__ __launch_bounds__(128) void k_fit_plain8_mv(const Fit4* __restrict__ p, const Fit4* __restrict__ x,
                                                       const float2* __restrict__ meta, float* __restrict__ y,
                                                       ScaleInfo s, int K, int N) {
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5), t = threadIdx.x & 31;
    if (n >= N) return;
    const int tiles = K / 16;
    int acc[M] = {};
    for (int k = t; k < tiles; k += 32) {
        const Fit4 vals = p[std::size_t(n) * tiles + k];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const Fit4 act = x[std::size_t(m) * tiles + k];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#ifdef __HIP_DEVICE_COMPILE__
                acc[m] = __builtin_amdgcn_sudot4(false, vals[i], true, act[i], acc[m], false);
#endif
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int i = 16; i; i /= 2) acc[m] += __shfl_down(acc[m], i, 32);
        if (!t) y[std::size_t(m) * N + n] = fit_result(acc[m], meta[m], s, n);
    }
}

// Transpose int8 activations from [M, K/16] (Fit4) to [K/16, M] (Fit4) for WMMA half-wave reads.
__global__ __launch_bounds__(256) void k_fit_pack(const Fit4* __restrict__ src, Fit4* __restrict__ dst,
                                                  int tiles, int M) {
    __shared__ Fit4 sm[16][17];
    const int a = threadIdx.x & 15, b = threadIdx.x >> 4;
    const int k = blockIdx.x * 16, m = blockIdx.y * 16;
    if (m + b < M && k + a < tiles) sm[b][a] = src[std::size_t(m + b) * tiles + k + a];
    __syncthreads();
    if (m + a < M && k + b < tiles) dst[std::size_t(k + b) * M + m + a] = sm[a][b];
}

// Lightweight 1-wave TN=1 WMMA GEMM for small M (5..32, e.g. DFlash-2 draft B=8 and verify M=5..8):
// avoids half-wave shuffles (fast for tiny t2 decode) and maximizes CU grid parallelism.
template<int B, int TM>
__global__ __launch_bounds__(32) void k_fit_mm_small(const unsigned* __restrict__ p, const Fit2* __restrict__ x,
                                                     const float2* __restrict__ meta, float* __restrict__ y,
                                                     ScaleInfo s, int K, int N, int M) {
    const int i = threadIdx.x & 15, h = threadIdx.x >> 4;
    const int n = blockIdx.x * 16 + i, m0 = blockIdx.y * TM * 16;
    const int tiles = K / 16;
    Fit8 acc[TM] = {};
#pragma unroll 2
    for (int k = 0; k < tiles; ++k) {
        Fit2 act[TM];
#pragma unroll
        for (int j = 0; j < TM; ++j) {
            const int m = m0 + 16 * j + i;
            act[j] = x[(std::size_t(k) * M + (m < M ? m : 0)) * 2 + h];
        }
        Fit2 weight;
        if constexpr (B == 8) {
            weight = (n < N) ? reinterpret_cast<const Fit2*>(p)[std::size_t(n) * (K / 8) + k * 2 + h] : Fit2{0, 0};
        } else {
            const Fit4 a = fit_decode<B>(p + (std::size_t(blockIdx.x) * tiles + k) * (8 * B), i);
            weight = Fit2{int(a[2 * h]), int(a[2 * h + 1])};
        }
#pragma unroll
        for (int j = 0; j < TM; ++j) {
#ifdef __HIP_DEVICE_COMPILE__
            acc[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, weight, acc[j], false);
#endif
        }
    }
#pragma unroll
    for (int j = 0; j < TM; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int m = m0 + j * 16 + h * 8 + l;
            if (m < M && n < N) y[std::size_t(m) * N + n] = fit_result(acc[j][l], meta[m], s, n);
        }
    }
}

// High-throughput prefill WMMA GEMM with half-wave cooperative weight decode (TN = 2 per wave, zero LDS/barriers):
// h=0 decodes tile 0 and h=1 decodes tile 1 concurrently, exchanging halves via 2 wave shuffles.
// At TM = 8 (128 M rows x 32 N cols per wave), each wave executes 16 WMMAs per single fit_decode (2x ratio)!
template<int B, int TM, int WN>
__global__ __launch_bounds__(32 * WN) void k_fit_mm(const unsigned* __restrict__ p, const Fit2* __restrict__ x,
                                                    const float2* __restrict__ meta, float* __restrict__ y,
                                                    ScaleInfo s, int K, int N, int M) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = lane & 15, h = lane >> 4;
    const int total_n_tiles = (N + 15) / 16;
    const int n_tile0 = (blockIdx.x * WN + wave) * 2;
    if (n_tile0 >= total_n_tiles) return;
    const int n_tile = n_tile0 + h;
    const int n0 = n_tile0 * 16 + i;
    const int n1 = n0 + 16;
    const int m0 = blockIdx.y * TM * 16;
    const int tiles = K / 16;
    Fit8 acc0[TM] = {}, acc1[TM] = {};
    const bool has_tile = (n_tile < total_n_tiles);
    const unsigned* p_tile = has_tile ? (p + std::size_t(n_tile) * tiles * (8 * B)) : nullptr;
#pragma unroll 2
    for (int k = 0; k < tiles; ++k) {
        // Hoist activation loads BEFORE weight decode so global loads overlap with decode VALU!
        Fit2 act[TM];
#pragma unroll
        for (int j = 0; j < TM; ++j) {
            const int m = m0 + 16 * j + i;
            act[j] = x[(std::size_t(k) * M + (m < M ? m : 0)) * 2 + h];
        }
        Fit2 weight0, weight1;
        if constexpr (B == 8) {
            const auto* p2 = reinterpret_cast<const Fit2*>(p);
            weight0 = (n0 < N) ? p2[std::size_t(n0) * (K / 8) + k * 2 + h] : Fit2{0, 0};
            weight1 = (n1 < N) ? p2[std::size_t(n1) * (K / 8) + k * 2 + h] : Fit2{0, 0};
        } else {
            const Fit4 w = has_tile ? fit_decode_shfl<B>(p_tile + std::size_t(k) * (8 * B), i, h << 4)
                                    : Fit4{0u, 0u, 0u, 0u};
            const unsigned send0 = h ? w[0] : w[2];
            const unsigned send1 = h ? w[1] : w[3];
            const unsigned recv0 = __shfl_xor(send0, 16, 32);
            const unsigned recv1 = __shfl_xor(send1, 16, 32);
            weight0 = h ? Fit2{int(recv0), int(recv1)} : Fit2{int(w[0]), int(w[1])};
            weight1 = h ? Fit2{int(w[2]), int(w[3])} : Fit2{int(recv0), int(recv1)};
        }
#pragma unroll
        for (int j = 0; j < TM; ++j) {
#ifdef __HIP_DEVICE_COMPILE__
            acc0[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, weight0, acc0[j], false);
            acc1[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, weight1, acc1[j], false);
#endif
        }
    }
#pragma unroll
    for (int j = 0; j < TM; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int m = m0 + j * 16 + h * 8 + l;
            if (m < M) {
                if (n0 < N) y[std::size_t(m) * N + n0] = fit_result(acc0[j][l], meta[m], s, n0);
                if (n1 < N) y[std::size_t(m) * N + n1] = fit_result(acc1[j][l], meta[m], s, n1);
            }
        }
    }
}

__global__ __launch_bounds__(128) void k_interleave_128(float* __restrict__ x, int total_heads) {
    const int head = blockIdx.x;
    if (head >= total_heads) return;
    __shared__ float buf[128];
    const int t = threadIdx.x;
    float* p = x + std::size_t(head) * 128;
    buf[t] = p[t];
    __syncthreads();
    const int j = t >> 1;
    p[t] = (t & 1) ? buf[64 + j] : buf[j];
}

template<int B>
void launch_matmul(hipStream_t st, const MatrixDesc& W, const PreparedActivation& act, float* y) {
    const int M = act.rows, K = W.cols, N = W.rows;
    const auto* p = static_cast<const unsigned*>(W.data);
    const auto* q = reinterpret_cast<const Fit4*>(act.q);
    const ScaleInfo s{W.scales, W.unit, W.centre};
    auto mv = [&](auto size) {
        constexpr int m = decltype(size)::value;
        if constexpr (B == 8) k_fit_plain8_mv<m><<<(N + 3) / 4, 128, 0, st>>>(reinterpret_cast<const Fit4*>(p), q, act.meta, y, s, K, N);
        else k_fit_mv<B, m><<<N / 16, 256, 0, st>>>(p, q, act.meta, y, s, K, N);
    };
    if (M == 1) mv(std::integral_constant<int, 1>{});
    else if (M == 2) mv(std::integral_constant<int, 2>{});
    else if (M == 3) mv(std::integral_constant<int, 3>{});
    else if (M == 4) mv(std::integral_constant<int, 4>{});
    else {
        if (M <= 16) {
            k_fit_mm_small<B, 1><<<dim3((N + 15) / 16, 1), 32, 0, st>>>(
                p, static_cast<const Fit2*>(act.packed), act.meta, y, s, K, N, M);
        } else if (M <= 32) {
            k_fit_mm_small<B, 2><<<dim3((N + 15) / 16, 1), 32, 0, st>>>(
                p, static_cast<const Fit2*>(act.packed), act.meta, y, s, K, N, M);
        } else {
            auto mm = [&](auto rows, auto waves) {
                constexpr int TM = decltype(rows)::value;
                constexpr int WN = decltype(waves)::value;
                const int total_n_tiles = (N + 15) / 16;
                const int grid_x = (total_n_tiles + WN * 2 - 1) / (WN * 2);
                const int grid_y = (M + TM * 16 - 1) / (TM * 16);
                k_fit_mm<B, TM, WN><<<dim3(grid_x, grid_y), 32 * WN, 0, st>>>(
                    p, static_cast<const Fit2*>(act.packed), act.meta, y, s, K, N, M);
            };
            mm(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        }
    }
}

} // namespace

PreparedActivation prepare(hipStream_t stream, const float* x, int M, int K, int rot_in,
                           const std::uint8_t* in_signs, void* scratch, std::size_t scratch_size) {
    if (M <= 0 || K <= 0 || (K & 15)) throw std::invalid_argument("FITQ prepare: bad M or K");
    if (scratch_size < scratch_bytes(M, K)) throw std::invalid_argument("FITQ prepare: scratch buffer too small");
    const auto align256 = [](std::size_t n) { return (n + 255) & ~std::size_t(255); };
    auto* base = static_cast<std::uint8_t*>(scratch);
    const std::size_t rot_sz = align256(std::size_t(M) * std::size_t(K) * sizeof(float));
    const std::size_t q_sz = align256(std::size_t(M) * std::size_t(K));
    auto* tmp = reinterpret_cast<float*>(base);
    auto* q = reinterpret_cast<std::int8_t*>(base + rot_sz);
    auto* meta = reinterpret_cast<float2*>(base + rot_sz + q_sz);

    const float* quant_src = x;
    if (rot_in != 1) {
        if (!in_signs || (K % rot_in)) throw std::invalid_argument("FITQ prepare: bad rot_in or missing in_signs");
        const std::size_t blocks = std::size_t(M) * std::size_t(K) / std::size_t(rot_in);
        switch (rot_in) {
#define FIT_IN(S) case S: k_fit_had<false, S, (S <= 512 ? 64 : 512)><<<unsigned(blocks), (S <= 512 ? 64 : 512), 0, stream>>>(x, tmp, in_signs, K); break
            FIT_IN(256);
            FIT_IN(512);
            FIT_IN(4096);
            FIT_IN(8192);
#undef FIT_IN
            default: throw std::invalid_argument("FITQ prepare: unsupported rot_in " + std::to_string(rot_in));
        }
        quant_src = tmp;
    }
    k_fit_quant<<<M, 256, 0, stream>>>(quant_src, q, meta, K);
    if (M > 4) {
        const int tiles = K / 16;
        k_fit_pack<<<dim3((tiles + 15) / 16, (M + 15) / 16), 256, 0, stream>>>(
            reinterpret_cast<const Fit4*>(q), reinterpret_cast<Fit4*>(tmp), tiles, M);
    }
    return {M, K, rot_in, in_signs, q, tmp, meta};
}

void linear_prepared(hipStream_t stream, const MatrixDesc& W, const PreparedActivation& act, float* y) {
    if (W.cols != act.cols || W.rot_in != act.rot_in || (W.rot_in != 1 && W.in_signs != act.in_signs))
        throw std::invalid_argument("FITQ linear_prepared: activation does not match matrix input rotation");
    if (W.rows <= 0 || (W.bits != 8 && (W.rows & 15)))
        throw std::invalid_argument("FITQ linear_prepared: bad matrix rows");
    switch (W.bits) {
        case 2: launch_matmul<2>(stream, W, act, y); break;
        case 4: launch_matmul<4>(stream, W, act, y); break;
        case 5: launch_matmul<5>(stream, W, act, y); break;
        case 6: launch_matmul<6>(stream, W, act, y); break;
        case 8: launch_matmul<8>(stream, W, act, y); break;
        default: throw std::invalid_argument("FITQ linear_prepared: unsupported bits " + std::to_string(W.bits));
    }
    if (W.rot_out == 128) {
        if (!W.out_signs || (W.rows % 128)) throw std::invalid_argument("FITQ linear_prepared: bad rot_out=128");
        const std::size_t blocks = std::size_t(act.rows) * std::size_t(W.rows) / 128;
        k_fit_had<true, 128, 32><<<unsigned(blocks), 32, 0, stream>>>(y, y, W.out_signs, W.rows);
    } else if (W.rot_out != 1) {
        throw std::invalid_argument("FITQ linear_prepared: unsupported rot_out " + std::to_string(W.rot_out));
    }
}

void linear(hipStream_t stream, const MatrixDesc& W, const float* x, float* y, int M,
            void* scratch, std::size_t scratch_size) {
    const auto act = prepare(stream, x, M, W.cols, W.rot_in, W.in_signs, scratch, scratch_size);
    linear_prepared(stream, W, act, y);
}

void interleave_heads_128(hipStream_t stream, float* x, int M, int n_heads) {
    const int total = M * n_heads;
    if (total > 0) k_interleave_128<<<total, 128, 0, stream>>>(x, total);
}

} // namespace rdna4::fitq::gpu
