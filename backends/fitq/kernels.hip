// Shared RDNA 4 (gfx1200 / gfx1201) FITQ 1.0 linear algebra kernels (t2 to t6 packed, and plain8).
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

// Bits of a weight, the template parameter B: 2 (t2), 3 (t3), 4 (t4), 5 (t5), 6 (t6), 8 (plain8) and kT3p5 for 3.5.
constexpr int kT3p5 = 35;
// Words of a tile of 16 rows and 16 weights.
template<int B> constexpr int kTile = B == kT3p5 ? 28 : 8 * B;

// The low 32 bits of hi:lo >> shift, shift 0..31.
__device__ __forceinline__ unsigned align_bits(unsigned hi, unsigned lo, int shift) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_alignbit(hi, lo, shift);
#else
    return unsigned(((std::uint64_t(hi) << 32) | lo) >> (shift & 31));
#endif
}

// A tile is a ring of 64 steps of four weights, four steps a row. A step takes its weights from the last 32 bits (t3p5: 24)
// of the ring up to its own end. from_above(v, u) gives what row - 1 passes: v of its lane, or u() if every lane loads it.
template<int B, typename Above>
__device__ __forceinline__ Fit4 fit_windows(const unsigned* p, int row, Above&& from_above) {
    if constexpr (B == 3) { // Two rows share three words.
        const int odd = row & 1, at = 3 * (row >> 1) + odd;
        unsigned v[2];
        __builtin_memcpy(v, p + at, sizeof v);
        const unsigned u = from_above(v[odd], [&] { return p[at ? at - 1 : 23]; });
        return {align_bits(u, v[0], odd ? 4 : 20), align_bits(odd ? v[0] : u, v[odd], odd ? 24 : 8),
                align_bits(v[0], v[1], odd ? 12 : 28), align_bits(v[0], v[1], odd ? 0 : 16)};
    } else if constexpr (B == kT3p5) { // 24 bits a row.
        const auto own = [&](int r) {
            const int at = (3 * r + 2) >> 2;
            return align_bits(p[at ? at - 1 : 0], p[at], 8 * (r + 1) & 31);
        };
        const unsigned cur = own(row), prev = from_above(cur, [&] { return own((row + 15) & 15); });
        const unsigned hi = prev >> 8, lo = (prev << 24) | (cur & 0xffffffu);
        return Fit4{align_bits(hi, lo, 18), align_bits(hi, lo, 12), align_bits(hi, lo, 6), lo} & 0xffffffu;
    } else {
        const unsigned cur = p[row], prev = from_above(cur, [&] { return p[(row + 15) & 15]; });
        return {(prev << 8) | (cur >> 24), (prev << 16) | (cur >> 16), (prev << 24) | (cur >> 8), cur};
    }
}
template<int B>
__device__ __forceinline__ Fit4 fit_values(const unsigned* p, int row, Fit4 x) {
    if constexpr (B == 2 || B == 3) {
        const Fit4 r1 = x * Fit4{0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
        return r1 + (r1 & 0x87878787u) * 0x11u;
    } else {
        const unsigned* f = p + (B == kT3p5 ? 12 : 16);
        Fit4 fine;
        if constexpr (B == 4 || B == kT3p5) {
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
        Fit4 coarse = (a & 0x0f0f0f0fu) + ((a >> 4) & 0x0f0f0f0fu);
        if constexpr (B != kT3p5) coarse += (x * Fit4{0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u}) & 0x0f0f0f0fu;
        constexpr bool kFour = B == 4 || B == kT3p5;
        return coarse * (kFour ? 1u : 4u) + fine * (kFour ? 4u : B == 5 ? 7u : 3u);
    }
}

// Sixteen weights of a row. Lanes base .. base + 15 of a wave hold the rows of one tile.
template<int B>
__device__ __forceinline__ Fit4 fit_decode_shfl(const unsigned* p, int row, int base) {
    return fit_values<B>(p, row, fit_windows<B>(p, row, [&](unsigned v, auto&&) { return __shfl(v, base | ((row + 15) & 15), 32); }));
}
// The same without the other lanes.
template<int B>
__device__ __forceinline__ Fit4 fit_decode(const unsigned* p, int row) {
    return fit_values<B>(p, row, fit_windows<B>(p, row, [](unsigned, auto&& load) { return load(); }));
}

__device__ __forceinline__ float fit_sign(const std::uint8_t* s, int i) {
    return (s[i >> 3] >> (i & 7)) & 1 ? -1.f : 1.f;
}

// 128-point output Hadamard + sign flip in one wave32 (4 elements/lane: l = j * 32 + t).
// Bit-identical to k_fit_had<true, 128, 32>.
__device__ __forceinline__ void had128_out_wave(float reg[4], int t, const std::uint8_t* signs, int off) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = reg[j];
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const float b = __shfl_xor(a, d, 32);
            a = (t & d) ? b - a : a + b;
        }
        reg[j] = a;
    }
#pragma unroll
    for (int gap = 1; gap < 4; gap *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!(j & gap)) {
                const float a = reg[j], b = reg[j + gap];
                reg[j] = a + b;
                reg[j + gap] = a - b;
            }
        }
    }
    const float norm = rsqrtf(128.f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        reg[j] = reg[j] * norm * fit_sign(signs, off + j * 32 + t);
    }
}

struct MultiHadOutArgs {
    float* y[4];
    const std::uint8_t* signs[4];
    int N[4];
    int end_blk[4];
    int count;
};

// Batched 128-point output Hadamard across up to 4 matrices in one launch.
__global__ __launch_bounds__(32) void k_fit_had_out_multi(MultiHadOutArgs a) {
    const int bx = blockIdx.x;
    int seg = 0;
    while (seg + 1 < a.count && bx >= a.end_blk[seg]) ++seg;
    const int local_bx = bx - (seg ? a.end_blk[seg - 1] : 0);
    const std::size_t start = std::size_t(local_bx) * 128;
    const int off = int(start % std::size_t(a.N[seg]));
    const int t = threadIdx.x;
    float* y = a.y[seg] + start;
    float reg[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) reg[j] = y[j * 32 + t];
    had128_out_wave(reg, t, a.signs[seg], off);
#pragma unroll
    for (int j = 0; j < 4; ++j) y[j * 32 + t] = reg[j];
}

// Fused 128-point output Hadamard (gate + up) + SiLU(gate) * up -> y (for M > 8 prefill with rot_out == 128).
__global__ __launch_bounds__(32) void k_fit_had128_swiglu(float* __restrict__ y, const float* __restrict__ up,
                                                          const std::uint8_t* __restrict__ g_signs,
                                                          const std::uint8_t* __restrict__ u_signs, int width) {
    const int t = threadIdx.x;
    const std::size_t start = std::size_t(blockIdx.x) * 128;
    const int off = int(start % std::size_t(width));
    float rg[4], ru[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int l = j * 32 + t;
        rg[j] = y[start + l];
        ru[j] = up[start + l];
    }
    had128_out_wave(rg, t, g_signs, off);
    had128_out_wave(ru, t, u_signs, off);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = rg[j];
        y[start + j * 32 + t] = (g / (1.0f + __expf(-g))) * ru[j];
    }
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

// A row of Q8_1 blocks decoded, rotated as by k_fit_had<false, BS, T> and quantized as by k_fit_quant, one row per workgroup
// (rot_in == K). Every value goes through the operations of those kernels in the same order, so the bits are the same.
struct Q8_1Block {
    float d, s;
    std::int32_t pad[2];
    std::int8_t qs[32];
};
template<int BS, int T>
__global__ __launch_bounds__(T) void k_fit_prepare_q8_1(const Q8_1Block* __restrict__ x, const std::uint8_t* __restrict__ s,
                                                         std::int8_t* __restrict__ q, float2* __restrict__ meta) {
    constexpr int R = BS / T, W = T / 32;
    __shared__ float v[BS];
    __shared__ float peaks[W];
    __shared__ int sums[W];
    float reg[R];
    const int t = threadIdx.x, lane = t & 31, m = blockIdx.x;
    const Q8_1Block* row = x + std::size_t(m) * (BS / 32);
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int l = j * T + t;
        const Q8_1Block& b = row[l >> 5];
        const float decoded = b.d * static_cast<float>(b.qs[l & 31]);
        float a = decoded * fit_sign(s, l);
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const float c = __shfl_xor(a, d, 32);
            a = (t & d) ? c - a : a + c;
        }
        reg[j] = a;
    }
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
    float peak = 1.e-8f;
#pragma unroll
    for (int j = 0; j < R; ++j) {
        reg[j] = reg[j] * norm;
        peak = fmaxf(peak, fabsf(reg[j]));
    }
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    if (!lane) peaks[t >> 5] = peak;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < W; ++w) peak = fmaxf(peak, peaks[w]);
    int sum = 0;
    {
        // Each value times (127 / peak), as in k_fit_quant. Fast math would make it (value * 127) / peak, rounded otherwise.
#pragma clang fp reassociate(off)
        const float inv = 127.f / peak;
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int c = __float2int_rn(reg[j] * inv);
            q[std::size_t(m) * BS + j * T + t] = std::int8_t(c);
            sum += c;
        }
    }
    for (int d = 16; d; d /= 2) sum += __shfl_down(sum, d, 32);
    if (!lane) sums[t >> 5] = sum;
    __syncthreads();
    if (!t) {
        int total = 0;
        for (int w = 0; w < W; ++w) total += sums[w];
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

constexpr int mv_ksplit(int m) { return m <= 4 ? 32 : 16; }

template<int B, int M, int KSplit = mv_ksplit(M)>
__global__ __launch_bounds__(KSplit * 16) void k_fit_mv(const unsigned* __restrict__ p, const Fit4* __restrict__ x,
                                                        const float2* __restrict__ meta, float* __restrict__ y,
                                                        ScaleInfo s, int K, int N) {
    const int tid = threadIdx.x, row = tid & 15, lane = tid >> 4, n = blockIdx.x * 16 + row;
    const int tiles = K / 16;
    int acc[M] = {};
    __shared__ int partial[M][KSplit * 16];
    for (int k = lane; k < tiles; k += KSplit) {
        const Fit4 vals = fit_decode_shfl<B>(p + (std::size_t(blockIdx.x) * tiles + k) * kTile<B>, row, tid & 16);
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
    if constexpr (M == 1) {
        if (tid < 16) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[0][j * 16 + tid];
            y[n] = fit_result(sum, meta[0], s, n);
        }
    } else {
        const int m_red = tid >> 4;
        if (m_red < M) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[m_red][j * 16 + row];
            y[std::size_t(m_red) * N + n] = fit_result(sum, meta[m_red], s, n);
        }
    }
}

struct MultiMvArgs {
    const unsigned* p[4];
    ScaleInfo s[4];
    float* y[4];
    int N[4];
    int end_blk[4];
    int count;
};

template<int B, int M, int KSplit = mv_ksplit(M)>
__global__ __launch_bounds__(KSplit * 16) void k_fit_mv_multi(MultiMvArgs a, const Fit4* __restrict__ x,
                                                              const float2* __restrict__ meta, int K) {
    const int bx = blockIdx.x;
    int seg = 0;
    while (seg + 1 < a.count && bx >= a.end_blk[seg]) ++seg;
    const int local_bx = bx - (seg ? a.end_blk[seg - 1] : 0);
    const unsigned* p = a.p[seg];
    const ScaleInfo s = a.s[seg];
    float* y = a.y[seg];
    const int N = a.N[seg];
    const int tid = threadIdx.x, row = tid & 15, lane = tid >> 4, n = local_bx * 16 + row;
    const int tiles = K / 16;
    int acc[M] = {};
    __shared__ int partial[M][KSplit * 16];
    for (int k = lane; k < tiles; k += KSplit) {
        const Fit4 vals = fit_decode_shfl<B>(p + (std::size_t(local_bx) * tiles + k) * kTile<B>, row, tid & 16);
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
    if constexpr (M == 1) {
        if (tid < 16) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[0][j * 16 + tid];
            y[n] = fit_result(sum, meta[0], s, n);
        }
    } else {
        const int m_red = tid >> 4;
        if (m_red < M) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[m_red][j * 16 + row];
            y[std::size_t(m_red) * N + n] = fit_result(sum, meta[m_red], s, n);
        }
    }
}

constexpr int swiglu_mv_ksplit(int m) { return m <= 2 ? 32 : 16; }

template<int B, int M, int KSplit = swiglu_mv_ksplit(M)>
__global__ __launch_bounds__(KSplit * 16) void k_fit_mv_swiglu(const unsigned* __restrict__ p_gate,
                                                               const unsigned* __restrict__ p_up,
                                                               const Fit4* __restrict__ x,
                                                               const float2* __restrict__ meta,
                                                               float* __restrict__ y,
                                                               ScaleInfo s_gate, ScaleInfo s_up,
                                                               int K, int N) {
    const int tid = threadIdx.x, row = tid & 15, lane = tid >> 4, n = blockIdx.x * 16 + row;
    const int tiles = K / 16;
    const std::size_t base = std::size_t(blockIdx.x) * tiles;
    int acc_g[M] = {};
    int acc_u[M] = {};
    __shared__ int partial[M][KSplit * 16];
    for (int k = lane; k < tiles; k += KSplit) {
        const std::size_t off = (base + k) * kTile<B>;
        const Fit4 wg = fit_decode_shfl<B>(p_gate + off, row, tid & 16);
        const Fit4 wu = fit_decode_shfl<B>(p_up + off, row, tid & 16);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const Fit4 act = x[std::size_t(m) * tiles + k];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#ifdef __HIP_DEVICE_COMPILE__
                acc_g[m] = __builtin_amdgcn_sudot4(false, wg[i], true, act[i], acc_g[m], false);
                acc_u[m] = __builtin_amdgcn_sudot4(false, wu[i], true, act[i], acc_u[m], false);
#endif
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) partial[m][tid] = acc_g[m];
    __syncthreads();
    float g_val = 0.0f;
    if constexpr (M == 1) {
        if (tid < 16) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[0][j * 16 + tid];
            g_val = fit_result(sum, meta[0], s_gate, n);
        }
    } else {
        const int m_red = tid >> 4;
        if (m_red < M) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[m_red][j * 16 + row];
            g_val = fit_result(sum, meta[m_red], s_gate, n);
        }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < M; ++m) partial[m][tid] = acc_u[m];
    __syncthreads();
    if constexpr (M == 1) {
        if (tid < 16) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[0][j * 16 + tid];
            const float u_val = fit_result(sum, meta[0], s_up, n);
            y[n] = (g_val / (1.0f + __expf(-g_val))) * u_val;
        }
    } else {
        const int m_red = tid >> 4;
        if (m_red < M) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[m_red][j * 16 + row];
            const float u_val = fit_result(sum, meta[m_red], s_up, n);
            y[std::size_t(m_red) * N + n] = (g_val / (1.0f + __expf(-g_val))) * u_val;
        }
    }
}

// Paired gate + up matmul for M = 1..8 with rot_out == 128 (N / 16 blocks = 1248 blocks on Muse,
// eliminating the 156-block tail wave while sharing every activation load across gate and up).
// Followed immediately by k_fit_had128_swiglu while y_gate/y_up stay hot in Infinity Cache.
template<int B, int M, int KSplit = swiglu_mv_ksplit(M)>
__global__ __launch_bounds__(KSplit * 16) void k_fit_mv_pair(const unsigned* __restrict__ p_gate,
                                                             const unsigned* __restrict__ p_up,
                                                             const Fit4* __restrict__ x,
                                                             const float2* __restrict__ meta,
                                                             float* __restrict__ y_gate,
                                                             float* __restrict__ y_up,
                                                             ScaleInfo s_gate, ScaleInfo s_up,
                                                             int K, int N) {
    const int tid = threadIdx.x, row = tid & 15, lane = tid >> 4, n = blockIdx.x * 16 + row;
    const int tiles = K / 16;
    const std::size_t base = std::size_t(blockIdx.x) * tiles;
    int acc_g[M] = {};
    int acc_u[M] = {};
    __shared__ int partial[M][KSplit * 16];
    for (int k = lane; k < tiles; k += KSplit) {
        const std::size_t off = (base + k) * kTile<B>;
        const Fit4 wg = fit_decode_shfl<B>(p_gate + off, row, tid & 16);
        const Fit4 wu = fit_decode_shfl<B>(p_up + off, row, tid & 16);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const Fit4 act = x[std::size_t(m) * tiles + k];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#ifdef __HIP_DEVICE_COMPILE__
                acc_g[m] = __builtin_amdgcn_sudot4(false, wg[i], true, act[i], acc_g[m], false);
                acc_u[m] = __builtin_amdgcn_sudot4(false, wu[i], true, act[i], acc_u[m], false);
#endif
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) partial[m][tid] = acc_g[m];
    __syncthreads();
    if constexpr (M == 1) {
        if (tid < 16) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[0][j * 16 + tid];
            y_gate[n] = fit_result(sum, meta[0], s_gate, n);
        }
    } else {
        const int m_red = tid >> 4;
        if (m_red < M) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[m_red][j * 16 + row];
            y_gate[std::size_t(m_red) * N + n] = fit_result(sum, meta[m_red], s_gate, n);
        }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < M; ++m) partial[m][tid] = acc_u[m];
    __syncthreads();
    if constexpr (M == 1) {
        if (tid < 16) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[0][j * 16 + tid];
            y_up[n] = fit_result(sum, meta[0], s_up, n);
        }
    } else {
        const int m_red = tid >> 4;
        if (m_red < M) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < KSplit; ++j) sum += partial[m_red][j * 16 + row];
            y_up[std::size_t(m_red) * N + n] = fit_result(sum, meta[m_red], s_up, n);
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
#pragma unroll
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
            const Fit4 a = fit_decode<B>(p + (std::size_t(blockIdx.x) * tiles + k) * kTile<B>, i);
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
    const unsigned* p_tile = has_tile ? (p + std::size_t(n_tile) * tiles * kTile<B>) : nullptr;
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
            const Fit4 w = has_tile ? fit_decode_shfl<B>(p_tile + std::size_t(k) * kTile<B>, i, h << 4)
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

// 4-wave K-cooperative double-buffered prefill WMMA GEMM ((TM*64) M x 32 N per block, requires K % 128 == 0, B != 8):
// Double-buffering LDS (8 KiB total) cuts barriers from 2 to 1 per 8 K-tiles and overlaps next-tile decode with WMMA.
template<int B, int TM>
__global__ __launch_bounds__(128) void k_fit_mm_coop8(const unsigned* __restrict__ p, const Fit2* __restrict__ x,
                                                      const float2* __restrict__ meta, float* __restrict__ y,
                                                      ScaleInfo s, int K, int N, int M) {
    __shared__ int sm_w0_lo[2][8][32], sm_w0_hi[2][8][32];
    __shared__ int sm_w1_lo[2][8][32], sm_w1_hi[2][8][32];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = lane & 15, h = lane >> 4;
    const int total_n_tiles = (N + 15) / 16;
    const int n_tile0 = blockIdx.x * 2;
    if (n_tile0 >= total_n_tiles) return;
    const int n_tile = n_tile0 + h;
    const int n0 = n_tile0 * 16 + i;
    const int n1 = n0 + 16;
    const int m0 = blockIdx.y * (TM * 64) + wave * (TM * 16);
    const int tiles = K / 16;
    const bool has_tile = (n_tile < total_n_tiles);
    const unsigned* p_tile = has_tile ? (p + std::size_t(n_tile) * tiles * kTile<B>) : nullptr;

    auto decode_stage = [&](int buf, int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int ks = u * 4 + wave;
            const Fit4 w = has_tile ? fit_decode_shfl<B>(p_tile + std::size_t(k0 + ks) * kTile<B>, i, h << 4)
                                    : Fit4{0u, 0u, 0u, 0u};
            const unsigned send0 = h ? w[0] : w[2];
            const unsigned send1 = h ? w[1] : w[3];
            const unsigned recv0 = __shfl_xor(send0, 16, 32);
            const unsigned recv1 = __shfl_xor(send1, 16, 32);
            sm_w0_lo[buf][ks][lane] = h ? int(recv0) : int(w[0]);
            sm_w0_hi[buf][ks][lane] = h ? int(recv1) : int(w[1]);
            sm_w1_lo[buf][ks][lane] = h ? int(w[2]) : int(recv0);
            sm_w1_hi[buf][ks][lane] = h ? int(w[3]) : int(recv1);
        }
    };

    Fit8 acc0[TM] = {}, acc1[TM] = {};
    int buf = 0;
    decode_stage(0, 0);
    __syncthreads();
    for (int k0 = 0; k0 < tiles; k0 += 8) {
        if (k0 + 8 < tiles) decode_stage(buf ^ 1, k0 + 8);
        if (m0 < M) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k = k0 + ks;
                Fit2 act[TM];
#pragma unroll
                for (int j = 0; j < TM; ++j) {
                    const int m = m0 + 16 * j + i;
                    act[j] = x[(std::size_t(k) * M + (m < M ? m : 0)) * 2 + h];
                }
                const Fit2 w0{sm_w0_lo[buf][ks][lane], sm_w0_hi[buf][ks][lane]};
                const Fit2 w1{sm_w1_lo[buf][ks][lane], sm_w1_hi[buf][ks][lane]};
#pragma unroll
                for (int j = 0; j < TM; ++j) {
#ifdef __HIP_DEVICE_COMPILE__
                    acc0[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, w0, acc0[j], false);
                    acc1[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, w1, acc1[j], false);
#endif
                }
            }
        }
        buf ^= 1;
        __syncthreads();
    }
    if (m0 < M) {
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
}

// Fused gate+up+SwiGLU prefill WMMA GEMM (4-wave K-cooperative, 128 M x 32 N per block, requires K % 128 == 0, B != 8).
template<int B, int TM>
__global__ __launch_bounds__(128) void k_fit_mm_coop8_swiglu(const unsigned* __restrict__ p_gate,
                                                             const unsigned* __restrict__ p_up,
                                                             const Fit2* __restrict__ x,
                                                             const float2* __restrict__ meta,
                                                             float* __restrict__ y,
                                                             ScaleInfo s_gate, ScaleInfo s_up,
                                                             int K, int N, int M) {
    __shared__ int sm_g0_lo[8][32], sm_g0_hi[8][32], sm_g1_lo[8][32], sm_g1_hi[8][32];
    __shared__ int sm_u0_lo[8][32], sm_u0_hi[8][32], sm_u1_lo[8][32], sm_u1_hi[8][32];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = lane & 15, h = lane >> 4;
    const int total_n_tiles = (N + 15) / 16;
    const int n_tile0 = blockIdx.x * 2;
    if (n_tile0 >= total_n_tiles) return;
    const int n_tile = n_tile0 + h;
    const int n0 = n_tile0 * 16 + i;
    const int n1 = n0 + 16;
    const int m0 = blockIdx.y * (TM * 64) + wave * (TM * 16);
    const int tiles = K / 16;
    const bool has_tile = (n_tile < total_n_tiles);
    const unsigned* pg_tile = has_tile ? (p_gate + std::size_t(n_tile) * tiles * kTile<B>) : nullptr;
    const unsigned* pu_tile = has_tile ? (p_up + std::size_t(n_tile) * tiles * kTile<B>) : nullptr;

    Fit8 ag0[TM] = {}, ag1[TM] = {}, au0[TM] = {}, au1[TM] = {};
    for (int k0 = 0; k0 < tiles; k0 += 8) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int ks = u * 4 + wave;
            const std::size_t off = std::size_t(k0 + ks) * kTile<B>;
            const Fit4 wg = has_tile ? fit_decode_shfl<B>(pg_tile + off, i, h << 4) : Fit4{0u, 0u, 0u, 0u};
            const unsigned g_s0 = h ? wg[0] : wg[2], g_s1 = h ? wg[1] : wg[3];
            const unsigned g_r0 = __shfl_xor(g_s0, 16, 32), g_r1 = __shfl_xor(g_s1, 16, 32);
            sm_g0_lo[ks][lane] = h ? int(g_r0) : int(wg[0]);
            sm_g0_hi[ks][lane] = h ? int(g_r1) : int(wg[1]);
            sm_g1_lo[ks][lane] = h ? int(wg[2]) : int(g_r0);
            sm_g1_hi[ks][lane] = h ? int(wg[3]) : int(g_r1);

            const Fit4 wu = has_tile ? fit_decode_shfl<B>(pu_tile + off, i, h << 4) : Fit4{0u, 0u, 0u, 0u};
            const unsigned u_s0 = h ? wu[0] : wu[2], u_s1 = h ? wu[1] : wu[3];
            const unsigned u_r0 = __shfl_xor(u_s0, 16, 32), u_r1 = __shfl_xor(u_s1, 16, 32);
            sm_u0_lo[ks][lane] = h ? int(u_r0) : int(wu[0]);
            sm_u0_hi[ks][lane] = h ? int(u_r1) : int(wu[1]);
            sm_u1_lo[ks][lane] = h ? int(wu[2]) : int(u_r0);
            sm_u1_hi[ks][lane] = h ? int(wu[3]) : int(u_r1);
        }
        __syncthreads();
        if (m0 < M) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k = k0 + ks;
                Fit2 act[TM];
#pragma unroll
                for (int j = 0; j < TM; ++j) {
                    const int m = m0 + 16 * j + i;
                    act[j] = x[(std::size_t(k) * M + (m < M ? m : 0)) * 2 + h];
                }
                const Fit2 g0{sm_g0_lo[ks][lane], sm_g0_hi[ks][lane]};
                const Fit2 g1{sm_g1_lo[ks][lane], sm_g1_hi[ks][lane]};
                const Fit2 u0{sm_u0_lo[ks][lane], sm_u0_hi[ks][lane]};
                const Fit2 u1{sm_u1_lo[ks][lane], sm_u1_hi[ks][lane]};
#pragma unroll
                for (int j = 0; j < TM; ++j) {
#ifdef __HIP_DEVICE_COMPILE__
                    ag0[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, g0, ag0[j], false);
                    ag1[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, g1, ag1[j], false);
                    au0[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, u0, au0[j], false);
                    au1[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, u1, au1[j], false);
#endif
                }
            }
        }
        __syncthreads();
    }
    if (m0 < M) {
#pragma unroll
        for (int j = 0; j < TM; ++j) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int m = m0 + j * 16 + h * 8 + l;
                if (m < M) {
                    if (n0 < N) {
                        const float g = fit_result(ag0[j][l], meta[m], s_gate, n0);
                        const float u = fit_result(au0[j][l], meta[m], s_up, n0);
                        y[std::size_t(m) * N + n0] = (g / (1.0f + __expf(-g))) * u;
                    }
                    if (n1 < N) {
                        const float g = fit_result(ag1[j][l], meta[m], s_gate, n1);
                        const float u = fit_result(au1[j][l], meta[m], s_up, n1);
                        y[std::size_t(m) * N + n1] = (g / (1.0f + __expf(-g))) * u;
                    }
                }
            }
        }
    }
}

// Generic fused gate+up+SwiGLU WMMA GEMM for M = 9..127 (or K % 128 != 0), 1-wave 16*TM x 16.
template<int B, int TM>
__global__ __launch_bounds__(32) void k_fit_mm_small_swiglu(const unsigned* __restrict__ p_gate,
                                                            const unsigned* __restrict__ p_up,
                                                            const Fit2* __restrict__ x,
                                                            const float2* __restrict__ meta,
                                                            float* __restrict__ y,
                                                            ScaleInfo s_gate, ScaleInfo s_up,
                                                            int K, int N, int M) {
    const int i = threadIdx.x & 15, h = threadIdx.x >> 4;
    const int n = blockIdx.x * 16 + i, m0 = blockIdx.y * TM * 16;
    const int tiles = K / 16;
    Fit8 ag[TM] = {}, au[TM] = {};
#pragma unroll 2
    for (int k = 0; k < tiles; ++k) {
        Fit2 act[TM];
#pragma unroll
        for (int j = 0; j < TM; ++j) {
            const int m = m0 + 16 * j + i;
            act[j] = x[(std::size_t(k) * M + (m < M ? m : 0)) * 2 + h];
        }
        const std::size_t off = (std::size_t(blockIdx.x) * tiles + k) * kTile<B>;
        const Fit4 wg = fit_decode_shfl<B>(p_gate + off, i, h << 4);
        const Fit4 wu = fit_decode_shfl<B>(p_up + off, i, h << 4);
        const Fit2 g2{int(wg[2 * h]), int(wg[2 * h + 1])};
        const Fit2 u2{int(wu[2 * h]), int(wu[2 * h + 1])};
#pragma unroll
        for (int j = 0; j < TM; ++j) {
#ifdef __HIP_DEVICE_COMPILE__
            ag[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, g2, ag[j], false);
            au[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, act[j], false, u2, au[j], false);
#endif
        }
    }
#pragma unroll
    for (int j = 0; j < TM; ++j) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int m = m0 + j * 16 + h * 8 + l;
            if (m < M && n < N) {
                const float g = fit_result(ag[j][l], meta[m], s_gate, n);
                const float u = fit_result(au[j][l], meta[m], s_up, n);
                y[std::size_t(m) * N + n] = (g / (1.0f + __expf(-g))) * u;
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
        else k_fit_mv<B, m><<<N / 16, mv_ksplit(m) * 16, 0, st>>>(p, q, act.meta, y, s, K, N);
    };
    if (M == 1) mv(std::integral_constant<int, 1>{});
    else if (M == 2) mv(std::integral_constant<int, 2>{});
    else if (M == 3) mv(std::integral_constant<int, 3>{});
    else if (M == 4) mv(std::integral_constant<int, 4>{});
    else if (M == 5) mv(std::integral_constant<int, 5>{});
    else if (M == 6) mv(std::integral_constant<int, 6>{});
    else if (M == 7) mv(std::integral_constant<int, 7>{});
    else if (M == 8) mv(std::integral_constant<int, 8>{});
    else {
        if (M <= 16) {
            k_fit_mm_small<B, 1><<<dim3((N + 15) / 16, 1), 32, 0, st>>>(
                p, static_cast<const Fit2*>(act.packed), act.meta, y, s, K, N, M);
        } else if (M <= 32) {
            k_fit_mm_small<B, 2><<<dim3((N + 15) / 16, 1), 32, 0, st>>>(
                p, static_cast<const Fit2*>(act.packed), act.meta, y, s, K, N, M);
        } else {
            if constexpr (B != 8) {
                if (M >= 128 && (K % 128) == 0) {
                    const int total_n_tiles = (N + 15) / 16;
                    const int n_blocks = (total_n_tiles + 1) / 2;
                    if (M >= 192 && n_blocks > 144) {
                        k_fit_mm_coop8<B, 4><<<dim3(n_blocks, (M + 255) / 256), 128, 0, st>>>(
                            p, static_cast<const Fit2*>(act.packed), act.meta, y, s, K, N, M);
                    } else {
                        k_fit_mm_coop8<B, 2><<<dim3(n_blocks, (M + 127) / 128), 128, 0, st>>>(
                            p, static_cast<const Fit2*>(act.packed), act.meta, y, s, K, N, M);
                    }
                    return;
                }
            }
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

template<int B>
void launch_mv_multi(hipStream_t st, const MultiMvArgs& a, const PreparedActivation& act) {
    const int M = act.rows, K = act.cols;
    const auto* q = reinterpret_cast<const Fit4*>(act.q);
    const int grid = a.end_blk[a.count - 1];
    auto go = [&](auto size) {
        constexpr int m = decltype(size)::value;
        k_fit_mv_multi<B, m><<<grid, mv_ksplit(m) * 16, 0, st>>>(a, q, act.meta, K);
    };
    if (M == 1) go(std::integral_constant<int, 1>{});
    else if (M == 2) go(std::integral_constant<int, 2>{});
    else if (M == 3) go(std::integral_constant<int, 3>{});
    else if (M == 4) go(std::integral_constant<int, 4>{});
    else if (M == 5) go(std::integral_constant<int, 5>{});
    else if (M == 6) go(std::integral_constant<int, 6>{});
    else if (M == 7) go(std::integral_constant<int, 7>{});
    else go(std::integral_constant<int, 8>{});
}

template<int B>
void launch_swiglu_matmul(hipStream_t st, const MatrixDesc& gate, const MatrixDesc& up,
                          const PreparedActivation& act, float* y, float* up_tmp) {
    const int M = act.rows, K = gate.cols, N = gate.rows;
    const auto* pg = static_cast<const unsigned*>(gate.data);
    const auto* pu = static_cast<const unsigned*>(up.data);
    const ScaleInfo sg{gate.scales, gate.unit, gate.centre};
    const ScaleInfo su{up.scales, up.unit, up.centre};
    if (gate.rot_out == 128) {
        if (!up_tmp) throw std::invalid_argument("FITQ linear_swiglu_prepared: up_tmp required with rot_out=128");
        if (M <= 8) {
            const auto* q = reinterpret_cast<const Fit4*>(act.q);
            auto go = [&](auto size) {
                constexpr int m = decltype(size)::value;
                k_fit_mv_pair<B, m><<<N / 16, swiglu_mv_ksplit(m) * 16, 0, st>>>(
                    pg, pu, q, act.meta, y, up_tmp, sg, su, K, N);
            };
            if (M == 1) go(std::integral_constant<int, 1>{});
            else if (M == 2) go(std::integral_constant<int, 2>{});
            else if (M == 3) go(std::integral_constant<int, 3>{});
            else if (M == 4) go(std::integral_constant<int, 4>{});
            else if (M == 5) go(std::integral_constant<int, 5>{});
            else if (M == 6) go(std::integral_constant<int, 6>{});
            else if (M == 7) go(std::integral_constant<int, 7>{});
            else go(std::integral_constant<int, 8>{});
            const std::size_t blocks = std::size_t(M) * std::size_t(N) / 128;
            k_fit_had128_swiglu<<<unsigned(blocks), 32, 0, st>>>(y, up_tmp, gate.out_signs, up.out_signs, N);
        } else {
            launch_matmul<B>(st, gate, act, y);
            launch_matmul<B>(st, up, act, up_tmp);
            const std::size_t blocks = std::size_t(M) * std::size_t(N) / 128;
            k_fit_had128_swiglu<<<unsigned(blocks), 32, 0, st>>>(y, up_tmp, gate.out_signs, up.out_signs, N);
        }
        return;
    }
    if (M <= 8) {
        const auto* q = reinterpret_cast<const Fit4*>(act.q);
        auto go = [&](auto size) {
            constexpr int m = decltype(size)::value;
            k_fit_mv_swiglu<B, m><<<N / 16, swiglu_mv_ksplit(m) * 16, 0, st>>>(pg, pu, q, act.meta, y, sg, su, K, N);
        };
        if (M == 1) go(std::integral_constant<int, 1>{});
        else if (M == 2) go(std::integral_constant<int, 2>{});
        else if (M == 3) go(std::integral_constant<int, 3>{});
        else if (M == 4) go(std::integral_constant<int, 4>{});
        else if (M == 5) go(std::integral_constant<int, 5>{});
        else if (M == 6) go(std::integral_constant<int, 6>{});
        else if (M == 7) go(std::integral_constant<int, 7>{});
        else go(std::integral_constant<int, 8>{});
    } else if (M >= 128 && (K % 128) == 0) {
        const int total_n_tiles = (N + 15) / 16;
        const int n_blocks = (total_n_tiles + 1) / 2;
        k_fit_mm_coop8_swiglu<B, 2><<<dim3(n_blocks, (M + 127) / 128), 128, 0, st>>>(
            pg, pu, static_cast<const Fit2*>(act.packed), act.meta, y, sg, su, K, N, M);
    } else {
        const int grid_x = (N + 15) / 16;
        if (M <= 16) {
            k_fit_mm_small_swiglu<B, 1><<<dim3(grid_x, 1), 32, 0, st>>>(
                pg, pu, static_cast<const Fit2*>(act.packed), act.meta, y, sg, su, K, N, M);
        } else {
            k_fit_mm_small_swiglu<B, 2><<<dim3(grid_x, (M + 31) / 32), 32, 0, st>>>(
                pg, pu, static_cast<const Fit2*>(act.packed), act.meta, y, sg, su, K, N, M);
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
    if (M > 8) {
        const int tiles = K / 16;
        k_fit_pack<<<dim3((tiles + 15) / 16, (M + 15) / 16), 256, 0, stream>>>(
            reinterpret_cast<const Fit4*>(q), reinterpret_cast<Fit4*>(tmp), tiles, M);
    }
    return {M, K, rot_in, in_signs, q, M > 8 ? static_cast<const void*>(tmp) : nullptr, meta};
}

bool prepare_q8_1_fits(int M, int K, int rot_in) { return M >= 1 && M <= 8 && rot_in == K && (K == 4096 || K == 8192); }

PreparedActivation prepare_q8_1(hipStream_t stream, const void* x, int M, int K, int rot_in,
                                const std::uint8_t* in_signs, void* scratch, std::size_t scratch_size) {
    static_assert(sizeof(Q8_1Block) == 48);
    if (!prepare_q8_1_fits(M, K, rot_in) || !in_signs) throw std::invalid_argument("FITQ prepare_q8_1: unsupported shape");
    if (scratch_size < scratch_bytes(M, K)) throw std::invalid_argument("FITQ prepare_q8_1: scratch buffer too small");
    const auto align256 = [](std::size_t n) { return (n + 255) & ~std::size_t(255); };
    auto* base = static_cast<std::uint8_t*>(scratch);
    const std::size_t rot_sz = align256(std::size_t(M) * std::size_t(K) * sizeof(float));
    const std::size_t q_sz = align256(std::size_t(M) * std::size_t(K));
    auto* q = reinterpret_cast<std::int8_t*>(base + rot_sz);
    auto* meta = reinterpret_cast<float2*>(base + rot_sz + q_sz);
    const auto* blocks = static_cast<const Q8_1Block*>(x);
    if (K == 4096) k_fit_prepare_q8_1<4096, 512><<<M, 512, 0, stream>>>(blocks, in_signs, q, meta);
    else k_fit_prepare_q8_1<8192, 512><<<M, 512, 0, stream>>>(blocks, in_signs, q, meta);
    return {M, K, rot_in, in_signs, q, nullptr, meta};
}

void linear_prepared(hipStream_t stream, const MatrixDesc& W, const PreparedActivation& act, float* y) {
    if (W.cols != act.cols || W.rot_in != act.rot_in || (W.rot_in != 1 && W.in_signs != act.in_signs))
        throw std::invalid_argument("FITQ linear_prepared: activation does not match matrix input rotation");
    if (W.rows <= 0 || (W.bits != 8 && (W.rows & 15)))
        throw std::invalid_argument("FITQ linear_prepared: bad matrix rows");
    switch (W.bits) {
        case 2: launch_matmul<2>(stream, W, act, y); break;
        case 3: launch_matmul<3>(stream, W, act, y); break;
        case kT3p5: launch_matmul<kT3p5>(stream, W, act, y); break;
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

void linear_prepared_multi(hipStream_t stream, const OutputPart* parts, int count, const PreparedActivation& act) {
    if (count <= 0) return;
    if (count == 1 || count > 4 || act.rows > 8) {
        for (int i = 0; i < count; ++i) linear_prepared(stream, parts[i].w, act, parts[i].y);
        return;
    }
    const int bits = parts[0].w.bits;
    bool can_fuse = bits != 8;
    MultiMvArgs a{};
    MultiHadOutArgs ha{};
    a.count = count;
    int total_blks = 0, had_blks = 0;
    for (int i = 0; i < count; ++i) {
        const auto& W = parts[i].w;
        if (W.cols != act.cols || W.rot_in != act.rot_in || (W.rot_in != 1 && W.in_signs != act.in_signs))
            throw std::invalid_argument("FITQ linear_prepared_multi: activation mismatch");
        if (W.rows <= 0 || (W.bits != 8 && (W.rows & 15)))
            throw std::invalid_argument("FITQ linear_prepared_multi: bad matrix rows");
        if (W.bits != bits || (W.rot_out != 1 && W.rot_out != 128)) { can_fuse = false; break; }
        a.p[i] = static_cast<const unsigned*>(W.data);
        a.s[i] = {W.scales, W.unit, W.centre};
        a.y[i] = parts[i].y;
        a.N[i] = W.rows;
        total_blks += W.rows / 16;
        a.end_blk[i] = total_blks;
        if (W.rot_out == 128) {
            if (!W.out_signs || (W.rows % 128)) throw std::invalid_argument("FITQ linear_prepared_multi: bad rot_out=128");
            const int hi = ha.count++;
            ha.y[hi] = parts[i].y;
            ha.signs[hi] = W.out_signs;
            ha.N[hi] = W.rows;
            had_blks += act.rows * (W.rows / 128);
            ha.end_blk[hi] = had_blks;
        }
    }
    if (!can_fuse) {
        for (int i = 0; i < count; ++i) linear_prepared(stream, parts[i].w, act, parts[i].y);
        return;
    }
    switch (bits) {
        case 2: launch_mv_multi<2>(stream, a, act); break;
        case 3: launch_mv_multi<3>(stream, a, act); break;
        case kT3p5: launch_mv_multi<kT3p5>(stream, a, act); break;
        case 4: launch_mv_multi<4>(stream, a, act); break;
        case 5: launch_mv_multi<5>(stream, a, act); break;
        case 6: launch_mv_multi<6>(stream, a, act); break;
        default: throw std::invalid_argument("FITQ linear_prepared_multi: unsupported bits");
    }
    if (ha.count > 0) k_fit_had_out_multi<<<unsigned(had_blks), 32, 0, stream>>>(ha);
}

void linear_swiglu_prepared(hipStream_t stream, const MatrixDesc& gate, const MatrixDesc& up,
                            const PreparedActivation& act, float* y, float* up_tmp) {
    if (gate.cols != act.cols || up.cols != act.cols || gate.rows != up.rows ||
        gate.bits != up.bits || gate.rot_in != act.rot_in || up.rot_in != act.rot_in ||
        (gate.rot_in != 1 && (gate.in_signs != act.in_signs || up.in_signs != act.in_signs)) ||
        gate.rot_out != up.rot_out || (gate.rot_out != 1 && gate.rot_out != 128) ||
        gate.rows <= 0 || (gate.rows & 15) ||
        (gate.rot_out == 128 && (!gate.out_signs || !up.out_signs || (gate.rows % 128))))
        throw std::invalid_argument("FITQ linear_swiglu_prepared: incompatible gate/up matrices");
    switch (gate.bits) {
        case 2: launch_swiglu_matmul<2>(stream, gate, up, act, y, up_tmp); break;
        case 3: launch_swiglu_matmul<3>(stream, gate, up, act, y, up_tmp); break;
        case kT3p5: launch_swiglu_matmul<kT3p5>(stream, gate, up, act, y, up_tmp); break;
        case 4: launch_swiglu_matmul<4>(stream, gate, up, act, y, up_tmp); break;
        case 5: launch_swiglu_matmul<5>(stream, gate, up, act, y, up_tmp); break;
        case 6: launch_swiglu_matmul<6>(stream, gate, up, act, y, up_tmp); break;
        default: throw std::invalid_argument("FITQ linear_swiglu_prepared: unsupported bits " + std::to_string(gate.bits));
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
