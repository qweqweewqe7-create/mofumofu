// RDNA4 (gfx12) int8 WMMA kernels for routed experts streamed to the GPU during large prefill.
//
// The arithmetic follows the CPU AVX-512 path (cpu_experts_avx512.cpp): activations are quantized to
// Q8_K (same rounding as quantize_row_q8_k), each 16-value group of a 256-value superblock gives an exact
// integer dot product (one int8 WMMA step), the integer group scale is applied in int32, and every
// superblock is scaled once in FP32 by weight_d * x_d * factor. Only the FP32 accumulation order (and
// expf in SwiGLU) differ from the CPU, so results agree to rounding.
#include "gpu_wmma_experts.hpp"

#include <hip/hip_fp16.h>
#include <cstring>

namespace dsv41 {
namespace {

using v2i = int __attribute__((ext_vector_type(2)));
using v8i = int __attribute__((ext_vector_type(8)));

constexpr int kRowsPerWave = 16;
constexpr int kWaves = 4;
constexpr int kRowsPerBlock = kRowsPerWave * kWaves;
constexpr int kTileTokens = 16;
constexpr int kTiles = 4;                     // token tiles per pass (64 routes)
constexpr int kPassRoutes = kTiles * kTileTokens;
constexpr int kMaxBlocks = 32;                // superblocks per row (cols <= 8192)
constexpr int kARowBytes = 256 + 16;          // LDS row of one route's superblock (padded against bank conflicts)

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    __half v;
    memcpy(&v, &h, 2);
    return __half2float(v);
}

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ uint32_t ksigns(uint32_t idx7) {
    const uint32_t v = idx7 & 0x7Fu;
    return v | ((__popc(v) & 1u) << 7);
}

// Byte-wise a + b (mod 256 per byte, no carry between bytes).
__device__ __forceinline__ uint32_t add_bytes(uint32_t a, uint32_t b) {
    return ((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u);
}

// 0x01 in byte j where bit j of the 4-bit value s is set.
__device__ __forceinline__ uint32_t spread_bits4(uint32_t s) {
    return ((s & 0xFu) * 0x00204081u) & 0x01010101u;
}

// Applies a sign bit per byte (bit j negates byte j) to 8 magnitudes < 128: -v = (v ^ 0xFF) + 1 per byte.
__device__ __forceinline__ v2i signed_bytes(uint64_t mags, uint32_t signs) {
    uint32_t out[2];
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t one = spread_bits4(signs >> (4 * w));
        out[w] = add_bytes(static_cast<uint32_t>(mags >> (32 * w)) ^ (one * 0xFFu), one);
    }
    return v2i{static_cast<int>(out[0]), static_cast<int>(out[1])};
}

struct Tables {
    const uint64_t* iq2s;
    const uint64_t* iq2xxs;
    const uint64_t* iq2xs;
    const uint32_t* iq3xxs;
    const uint64_t* iq1s;
};

// Integer weights of values [16 g + 8 h, +8) of one 256-value superblock, the integer scale of
// group g, and (Q2_K) the integer min of group g.
template <GgmlType Type> struct IqBlock;

template <> struct IqBlock<GgmlType::IQ2_XXS> {
    static constexpr int kScaleGroups = 2;  // 16-value groups sharing one scale
    static constexpr int kBytes = 66;
    static constexpr float kFactor = 0.125f;
    __device__ static v2i decode(const uint8_t* blk, int g, int h, const Tables& t, int& scale, int& min) {
        const uint8_t* q = blk + 2 + 8 * (g >> 1);
        const int entry = (g & 1) * 2 + h;
        const uint32_t s = ld_u32(q + 4);
        scale = 2 * static_cast<int>(s >> 28) + 1;
        min = 0;
        return signed_bytes(t.iq2xxs[q[entry]], ksigns(s >> (7 * entry)));
    }
};

template <> struct IqBlock<GgmlType::IQ2_XS> {
    static constexpr int kScaleGroups = 1;  // 16-value groups sharing one scale
    static constexpr int kBytes = 74;
    static constexpr float kFactor = 0.125f;
    __device__ static v2i decode(const uint8_t* blk, int g, int h, const Tables& t, int& scale, int& min) {
        const uint32_t u = ld_u16(blk + 2 + 2 * (2 * g + h));
        const uint32_t sc = blk[66 + (g >> 1)];
        scale = 2 * static_cast<int>((g & 1) ? (sc >> 4) : (sc & 15u)) + 1;
        min = 0;
        return signed_bytes(t.iq2xs[u & 511u], ksigns(u >> 9));
    }
};

template <> struct IqBlock<GgmlType::IQ2_S> {
    static constexpr int kScaleGroups = 1;  // 16-value groups sharing one scale
    static constexpr int kBytes = 82;
    static constexpr float kFactor = 0.125f;
    __device__ static v2i decode(const uint8_t* blk, int g, int h, const Tables& t, int& scale, int& min) {
        const int entry = 2 * g + h, ib = g >> 1;
        const uint32_t idx = blk[2 + entry] | ((static_cast<uint32_t>(blk[66 + ib]) << (8 - 2 * (entry & 3))) & 0x300u);
        const uint32_t sc = blk[74 + ib];
        scale = 2 * static_cast<int>((g & 1) ? (sc >> 4) : (sc & 15u)) + 1;
        min = 0;
        return signed_bytes(t.iq2s[idx], blk[34 + entry]);
    }
};

template <> struct IqBlock<GgmlType::IQ3_XXS> {
    static constexpr int kScaleGroups = 2;  // 16-value groups sharing one scale
    static constexpr int kBytes = 98;
    static constexpr float kFactor = 0.25f;
    __device__ static v2i decode(const uint8_t* blk, int g, int h, const Tables& t, int& scale, int& min) {
        const int ib = g >> 1, e = (g & 1) * 16 + 8 * h; // offset inside the 32-value group
        const uint8_t* q = blk + 2 + 8 * ib + e / 4;
        const uint32_t s = ld_u32(blk + 66 + 4 * ib);
        scale = 2 * static_cast<int>(s >> 28) + 1;
        min = 0;
        const uint64_t mags = static_cast<uint64_t>(t.iq3xxs[q[0]]) | (static_cast<uint64_t>(t.iq3xxs[q[1]]) << 32);
        return signed_bytes(mags, ksigns(s >> (7 * (e / 8))));
    }
};

template <> struct IqBlock<GgmlType::IQ1_S> {
    static constexpr int kScaleGroups = 2;  // 16-value groups sharing one scale
    static constexpr int kBytes = 50;
    static constexpr float kFactor = 0.125f;
    // Value = 8 * grid + (delta sign ? -1 : +1): the CPU's 8 * (grid + 1) + (-9 | -7) in one integer.
    __device__ static v2i decode(const uint8_t* blk, int g, int h, const Tables& t, int& scale, int& min) {
        const int ib = g >> 1, i8 = (g & 1) * 2 + h;
        const uint32_t qh = ld_u16(blk + 34 + 2 * ib);
        const uint32_t idx = blk[2 + 4 * ib + i8] | (((qh >> (3 * i8)) & 7u) << 8);
        scale = 2 * static_cast<int>((qh >> 12) & 7u) + 1;
        min = 0;
        // Grid bytes are -1, 0 or 1: 8 * grid per byte is (byte << 3) & 0xF8, then + delta per byte.
        const uint32_t delta = (qh & 0x8000u) ? 0xFFFFFFFFu : 0x01010101u;
        const uint64_t grid = t.iq1s[idx];
        uint32_t out[2];
        #pragma unroll
        for (int w = 0; w < 2; ++w)
            out[w] = add_bytes((static_cast<uint32_t>(grid >> (32 * w)) << 3) & 0xF8F8F8F8u, delta);
        return v2i{static_cast<int>(out[0]), static_cast<int>(out[1])};
    }
};

template <> struct IqBlock<GgmlType::Q2_K> {
    static constexpr int kScaleGroups = 1;  // 16-value groups sharing one scale
    static constexpr int kBytes = 84;
    static constexpr float kFactor = 1.0f;
    __device__ static v2i decode(const uint8_t* blk, int g, int h, const Tables&, int& scale, int& min) {
        const int e = 16 * g + 8 * h, half = e >> 7, r = e & 127, shift = 2 * (r >> 5);
        const uint8_t* q = blk + 16 + 32 * half + (r & 31);
        const uint32_t lo = ld_u32(q), hi = ld_u32(q + 4);
        scale = blk[g] & 15;
        min = blk[g] >> 4;
        const uint32_t mask = 0x03030303u;
        return v2i{static_cast<int>((lo >> shift) & mask), static_cast<int>((hi >> shift) & mask)};
    }
};

template <GgmlType Type>
__device__ __forceinline__ float block_d(const uint8_t* blk) {
    if constexpr (Type == GgmlType::Q2_K) return fp16_to_f32(ld_u16(blk + 80));
    else return fp16_to_f32(ld_u16(blk));
}

__device__ __forceinline__ v8i wmma_i8(v2i a, v2i b, v8i c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// Q8_K quantization (one wave per 256-value superblock), identical to quantize_row_q8_k.
__global__ void __launch_bounds__(256)
k_quantize_q8k(const float* __restrict__ x, int x_stride, int rows, int cols, Q8Rows out) {
    const int lane = threadIdx.x & 31;
    const int blocks = cols / 256;
    const int item = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (item >= rows * blocks) return;
    const int r = item / blocks, b = item % blocks;
    const float* src = x + static_cast<size_t>(r) * x_stride + b * 256 + 8 * lane;
    const float4 v0 = *reinterpret_cast<const float4*>(src);
    const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
    const float v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    int8_t* qs = out.qs + static_cast<size_t>(r) * cols + b * 256 + 8 * lane;
    int sum = 0;
    uint32_t packed[2] = {0, 0};
    if (amax != 0.0f) {
        const float iscale = 127.0f / amax;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float f = fminf(fmaxf(v[i] * iscale, -127.0f), 127.0f);
            const int q = __float2int_rn(f);
            sum += q;
            packed[i / 4] |= (static_cast<uint32_t>(q) & 0xFFu) << (8 * (i % 4));
        }
    }
    *reinterpret_cast<uint2*>(qs) = make_uint2(packed[0], packed[1]);
    sum += __shfl_xor(sum, 1, 32);
    if ((lane & 1) == 0) out.bsums[static_cast<size_t>(r) * (cols / 16) + b * 16 + lane / 2] = static_cast<int16_t>(sum);
    if (lane == 0) out.d[static_cast<size_t>(r) * blocks + b] = amax != 0.0f ? amax / 127.0f : 0.0f;
}

// DSV41_WIN_PF_X_TRANSPORT: k_quantize_q8k's arithmetic (one wave per superblock, same expressions), writing the
// CPU BlockQ8K layout into packed rows (+ optionally the Q8Rows arrays) and, from the wave of block 0, the row's
// `tail` 32-bit words behind the blocks.
__global__ void __launch_bounds__(256)
k_quantize_q8k_packed(const float* __restrict__ x, int x_stride, int rows, int cols, int tail, Q8Rows soa,
                      uint8_t* __restrict__ packed, size_t row_bytes) {
    const int lane = threadIdx.x & 31;
    const int blocks = cols / 256;
    const int item = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (item >= rows * blocks) return;
    const int r = item / blocks, b = item % blocks;
    const float* xr = x + static_cast<size_t>(r) * x_stride;
    const float* src = xr + b * 256 + 8 * lane;
    const float4 v0 = *reinterpret_cast<const float4*>(src);
    const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
    const float v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    int sum = 0;
    uint32_t q8[2] = {0, 0};
    if (amax != 0.0f) {
        const float iscale = 127.0f / amax;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float f = fminf(fmaxf(v[i] * iscale, -127.0f), 127.0f);
            const int q = __float2int_rn(f);
            sum += q;
            q8[i / 4] |= (static_cast<uint32_t>(q) & 0xFFu) << (8 * (i % 4));
        }
    }
    const uint2 qv = make_uint2(q8[0], q8[1]);
    uint8_t* prow = packed + static_cast<size_t>(r) * row_bytes;
    uint8_t* blk = prow + static_cast<size_t>(b) * kQ8KPackedBlockBytes;
    *reinterpret_cast<uint2*>(blk + 8 * lane) = qv;
    if (soa.qs) *reinterpret_cast<uint2*>(soa.qs + static_cast<size_t>(r) * cols + b * 256 + 8 * lane) = qv;
    sum += __shfl_xor(sum, 1, 32);
    if ((lane & 1) == 0) {
        const int16_t s16 = static_cast<int16_t>(sum);
        // bsums[lane / 2] at byte 256 + 2 * (lane / 2) == 256 + lane.
        *reinterpret_cast<int16_t*>(blk + kQ8KPackedBsumsOffset + lane) = s16;
        if (soa.bsums) soa.bsums[static_cast<size_t>(r) * (cols / 16) + b * 16 + lane / 2] = s16;
    }
    const float d = amax != 0.0f ? amax / 127.0f : 0.0f;
    if (lane == 0) {
        *reinterpret_cast<float*>(blk + kQ8KPackedDOffset) = d;
        if (soa.d) soa.d[static_cast<size_t>(r) * blocks + b] = d;
    } else if (lane < 8) {
        // pad[7] of BlockQ8K (never read; zeroed so the host rows are deterministic).
        *reinterpret_cast<uint32_t*>(blk + kQ8KPackedDOffset + 4 * lane) = 0u;
    }
    if (b == 0) {
        const uint32_t* tail_src = reinterpret_cast<const uint32_t*>(xr + cols);
        uint32_t* tail_dst = reinterpret_cast<uint32_t*>(prow + static_cast<size_t>(blocks) * kQ8KPackedBlockBytes);
        for (int i = lane; i < tail; i += 32) tail_dst[i] = tail_src[i];
    }
}

// Packed BlockQ8K rows -> Q8Rows (one wave per superblock; plain copies, bit-exact).
__global__ void __launch_bounds__(256)
k_unpack_q8k_packed(const uint8_t* __restrict__ packed, size_t row_bytes, int rows, int cols, Q8Rows out) {
    const int lane = threadIdx.x & 31;
    const int blocks = cols / 256;
    const int item = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (item >= rows * blocks) return;
    const int r = item / blocks, b = item % blocks;
    const uint8_t* blk = packed + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * kQ8KPackedBlockBytes;
    *reinterpret_cast<uint2*>(out.qs + static_cast<size_t>(r) * cols + b * 256 + 8 * lane) =
        *reinterpret_cast<const uint2*>(blk + 8 * lane);
    if (lane < 16) {
        out.bsums[static_cast<size_t>(r) * (cols / 16) + b * 16 + lane] =
            *reinterpret_cast<const int16_t*>(blk + kQ8KPackedBsumsOffset + 2 * lane);
    }
    if (lane == 0) {
        out.d[static_cast<size_t>(r) * blocks + b] = __uint_as_float(*reinterpret_cast<const uint32_t*>(blk + kQ8KPackedDOffset));
    }
}

// A pass: each wave computes 16 weight rows of NM expert matrices (same input) x up to kPassRoutes routes.
// acc[mm][t][i] is the FP32 result for route (16 t + 8 (lane >> 4) + i) and weight row (lane & 15) of matrix
// mm. The Q8 activations of one superblock are staged in LDS (a_tile) and shared by the waves and matrices.
// x_row[] maps the pass routes to Q8 rows. Must be called by the whole block. KTiles (1, 2 or 4) bounds the
// token tiles of a pass (KTiles * 16 routes); each route's arithmetic is the same for every KTiles.
template <GgmlType Type, int NM, int KTiles>
__device__ __forceinline__ void expert_pass(const uint8_t* const (&w_row)[NM], int nb, const Q8Rows& x, int cols,
                                            const int* x_row, const float (*xd)[kMaxBlocks], int tiles,
                                            const Tables& tables, int8_t (*a_tile)[kARowBytes],
                                            float (&acc)[NM][KTiles][8]) {
    static_assert(KTiles == 1 || KTiles == 2 || KTiles == 4, "expert_pass: KTiles must be 1, 2 or 4");
    using B = IqBlock<Type>;
    const int lane = threadIdx.x & 31, half = lane >> 4, m = lane & 15;
    #pragma unroll
    for (int mm = 0; mm < NM; ++mm)
        #pragma unroll
        for (int t = 0; t < KTiles; ++t)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[mm][t][i] = 0.0f;
    const int routes = tiles * kTileTokens;

    for (int b = 0; b < nb; ++b) {
        __syncthreads();
        for (int i = threadIdx.x; i < routes * 16; i += blockDim.x) {
            const int r = i >> 4, c = i & 15;
            *reinterpret_cast<int4*>(&a_tile[r][16 * c]) =
                *reinterpret_cast<const int4*>(x.qs + static_cast<size_t>(x_row[r]) * cols + b * 256 + 16 * c);
        }
        __syncthreads();
        const uint8_t* blk[NM];
        #pragma unroll
        for (int mm = 0; mm < NM; ++mm) blk[mm] = w_row[mm] + static_cast<size_t>(b) * B::kBytes;
        int iacc[NM][KTiles][8];
        #pragma unroll
        for (int mm = 0; mm < NM; ++mm)
            #pragma unroll
            for (int t = 0; t < KTiles; ++t)
                #pragma unroll
                for (int i = 0; i < 8; ++i) iacc[mm][t][i] = 0;
        // Groups that share a scale chain their WMMAs through the accumulator (exact int32 sums).
        constexpr int S = B::kScaleGroups;
        #pragma unroll 2
        for (int g0 = 0; g0 < 16; g0 += S) {
            v2i wfrag[NM][S];
            int scale[NM];
            #pragma unroll
            for (int mm = 0; mm < NM; ++mm)
                #pragma unroll
                for (int k = 0; k < S; ++k) {
                    int min;
                    wfrag[mm][k] = B::decode(blk[mm], g0 + k, half, tables, scale[mm], min);
                }
            #pragma unroll
            for (int t = 0; t < KTiles; ++t) {
                if (t >= tiles) break;
                v2i afrag[S];
                #pragma unroll
                for (int k = 0; k < S; ++k)
                    afrag[k] = *reinterpret_cast<const v2i*>(&a_tile[t * kTileTokens + m][16 * (g0 + k) + 8 * half]);
                #pragma unroll
                for (int mm = 0; mm < NM; ++mm) {
                    v8i r = {};
                    #pragma unroll
                    for (int k = 0; k < S; ++k) r = wmma_i8(afrag[k], wfrag[mm][k], r);
                    // |r| < 2^23: 24-bit multiply.
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) iacc[mm][t][i] += __mul24(scale[mm], r[i]);
                }
            }
        }
        #pragma unroll
        for (int mm = 0; mm < NM; ++mm) {
            const float wd = block_d<Type>(blk[mm]);
            float wmin = 0.0f;
            uint32_t min_bytes[4] = {};
            if constexpr (Type == GgmlType::Q2_K) {
                wmin = fp16_to_f32(ld_u16(blk[mm] + 82));
                #pragma unroll
                for (int w = 0; w < 4; ++w) min_bytes[w] = (ld_u32(blk[mm] + 4 * w) >> 4) & 0x0F0F0F0Fu;
            }
            #pragma unroll
            for (int t = 0; t < KTiles; ++t) {
                if (t >= tiles) break;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int route = t * kTileTokens + 8 * half + i;
                    const float d = wd * xd[route][b] * B::kFactor;
                    acc[mm][t][i] += static_cast<float>(iacc[mm][t][i]) * d;
                    if constexpr (Type == GgmlType::Q2_K) {
                        const int16_t* bs = x.bsums + static_cast<size_t>(x_row[route]) * (cols / 16) + b * 16;
                        int msum = 0;
                        #pragma unroll
                        for (int g = 0; g < 16; ++g)
                            msum += static_cast<int>((min_bytes[g / 4] >> (8 * (g % 4))) & 0xFFu) *
                                    static_cast<int>(bs[g]);
                        acc[mm][t][i] -= (wmin * xd[route][b]) * static_cast<float>(msum);
                    }
                }
            }
        }
    }
}

// Stages the Q8 row indices and superblock scales of one pass in LDS.
template <int PassRoutes>
__device__ __forceinline__ void stage_pass(const Q8Rows& x, int nb, int count, const int32_t* rows,
                                           int (&x_row)[PassRoutes], float (&xd)[PassRoutes][kMaxBlocks]) {
    for (int i = threadIdx.x; i < PassRoutes; i += blockDim.x) x_row[i] = rows[i < count ? i : 0];
    __syncthreads();
    for (int i = threadIdx.x; i < PassRoutes * nb; i += blockDim.x) {
        const int r = i / nb, b = i % nb;
        xd[r][b] = x.d[static_cast<size_t>(x_row[r]) * nb + b];
    }
    __syncthreads();
}

// KTiles = token tiles per pass (4: the original 64-route pass; 1 / 2: small-m job classes with less LDS and
// fewer accumulator registers). job_idx (optional) maps blockIdx.y to the job index, nullptr = identity.
template <GgmlType Type, int KTiles>
__global__ void __launch_bounds__(128)
k_expert_gate_up(const WmmaExpertJob* __restrict__ jobs, const int32_t* __restrict__ job_idx,
                 const int32_t* __restrict__ route_rows, Q8Rows x,
                 int ff, int dim, float limit, float* __restrict__ h, Tables tables) {
    constexpr int kPass = KTiles * kTileTokens;
    static_assert(kPass <= kPassRoutes, "k_expert_gate_up: pass exceeds the 64-route layout");
    __shared__ int x_row[kPass];
    __shared__ float xd[kPass][kMaxBlocks];
    __shared__ __attribute__((aligned(16))) int8_t a_tile[kPass][kARowBytes];
    const WmmaExpertJob job = jobs[job_idx ? job_idx[blockIdx.y] : static_cast<int32_t>(blockIdx.y)];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = blockIdx.x * kRowsPerBlock + wave * kRowsPerWave + (lane & 15);
    const bool valid = row < ff;
    const int nb = dim / 256;
    const size_t row_bytes = static_cast<size_t>(nb) * IqBlock<Type>::kBytes;
    const uint8_t* const w[2] = {job.weights[0] + static_cast<size_t>(valid ? row : 0) * row_bytes,
                                 job.weights[1] + static_cast<size_t>(valid ? row : 0) * row_bytes};
    for (int first = 0; first < job.routes; first += kPass) {
        const int count = min(kPass, job.routes - first);
        stage_pass(x, nb, count, route_rows + job.route0 + first, x_row, xd);
        const int tiles = (count + kTileTokens - 1) / kTileTokens;
        float acc[2][KTiles][8];
        expert_pass<Type, 2, KTiles>(w, nb, x, dim, x_row, xd, tiles, tables, a_tile, acc);
        const auto& g = acc[0];
        const auto& u = acc[1];
        if (valid) {
            #pragma unroll
            for (int t = 0; t < KTiles; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = t * kTileTokens + 8 * (lane >> 4) + i;
                    if (r >= count) continue;
                    // Same expression as the CPU expert path.
                    const float gc = fminf(g[t][i], limit);
                    const float uc = fminf(fmaxf(u[t][i], -limit), limit);
                    const float sig = 1.0f / (1.0f + expf(-gc));
                    h[static_cast<size_t>(job.route0 + first + r) * ff + row] = (gc * sig) * uc;
                }
            }
        }
        __syncthreads();
    }
}

// Down projection of every job in order: out[token][row] += weight * (W_down h)[row]. Each output element
// belongs to one lane, so the jobs accumulate in a fixed order without atomics.
template <GgmlType Type>
__global__ void __launch_bounds__(128)
k_expert_down(const WmmaExpertJob* __restrict__ jobs, int n_jobs, const int32_t* __restrict__ route_tokens,
              const float* __restrict__ route_weights, Q8Rows hq, int dim, int ff, float* __restrict__ out,
              int out_stride, Tables tables) {
    __shared__ int x_row[kPassRoutes];
    __shared__ float xd[kPassRoutes][kMaxBlocks];
    __shared__ int token[kPassRoutes];
    __shared__ float weight[kPassRoutes];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = blockIdx.x * kRowsPerBlock + wave * kRowsPerWave + (lane & 15);
    const bool valid = row < dim;
    const int nb = ff / 256;
    const size_t row_bytes = static_cast<size_t>(nb) * IqBlock<Type>::kBytes;
    __shared__ int32_t identity[kPassRoutes];
    __shared__ __attribute__((aligned(16))) int8_t a_tile[kPassRoutes][kARowBytes];
    for (int j = 0; j < n_jobs; ++j) {
        const WmmaExpertJob job = jobs[j];
        const uint8_t* const w[1] = {job.weights[2] + static_cast<size_t>(valid ? row : 0) * row_bytes};
        for (int first = 0; first < job.routes; first += kPassRoutes) {
            const int count = min(kPassRoutes, job.routes - first);
            const int base = job.route0 + first;
            for (int i = threadIdx.x; i < kPassRoutes; i += blockDim.x) {
                identity[i] = base + i;
                token[i] = i < count ? route_tokens[base + i] : 0;
                weight[i] = i < count ? route_weights[base + i] : 0.0f;
            }
            __syncthreads();
            stage_pass(hq, nb, count, identity, x_row, xd);
            const int tiles = (count + kTileTokens - 1) / kTileTokens;
            float acc[1][kTiles][8];
            expert_pass<Type, 1, kTiles>(w, nb, hq, ff, x_row, xd, tiles, tables, a_tile, acc);
            const auto& y = acc[0];
            if (valid) {
                #pragma unroll
                for (int t = 0; t < kTiles; ++t) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = t * kTileTokens + 8 * (lane >> 4) + i;
                        if (r >= count) continue;
                        float* dst = out + static_cast<size_t>(token[r]) * out_stride + row;
                        *dst += weight[r] * y[t][i];
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Down projection per (row tile, job): y_routes[route][row] = (W_down h)[row] for the job's routes.
// KTiles / job_idx as in k_expert_gate_up.
template <GgmlType Type, int KTiles>
__global__ void __launch_bounds__(128)
k_expert_down_routes(const WmmaExpertJob* __restrict__ jobs, const int32_t* __restrict__ job_idx, Q8Rows hq,
                     int dim, int ff, float* __restrict__ y_routes, Tables tables) {
    constexpr int kPass = KTiles * kTileTokens;
    static_assert(kPass <= kPassRoutes, "k_expert_down_routes: pass exceeds the 64-route layout");
    __shared__ int x_row[kPass];
    __shared__ float xd[kPass][kMaxBlocks];
    __shared__ int32_t identity[kPass];
    __shared__ __attribute__((aligned(16))) int8_t a_tile[kPass][kARowBytes];
    const WmmaExpertJob job = jobs[job_idx ? job_idx[blockIdx.y] : static_cast<int32_t>(blockIdx.y)];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = blockIdx.x * kRowsPerBlock + wave * kRowsPerWave + (lane & 15);
    const bool valid = row < dim;
    const int nb = ff / 256;
    const size_t row_bytes = static_cast<size_t>(nb) * IqBlock<Type>::kBytes;
    const uint8_t* const w[1] = {job.weights[2] + static_cast<size_t>(valid ? row : 0) * row_bytes};
    for (int first = 0; first < job.routes; first += kPass) {
        const int count = min(kPass, job.routes - first);
        const int base = job.route0 + first;
        for (int i = threadIdx.x; i < kPass; i += blockDim.x) identity[i] = base + i;
        __syncthreads();
        stage_pass(hq, nb, count, identity, x_row, xd);
        const int tiles = (count + kTileTokens - 1) / kTileTokens;
        float acc[1][KTiles][8];
        expert_pass<Type, 1, KTiles>(w, nb, hq, ff, x_row, xd, tiles, tables, a_tile, acc);
        if (valid) {
            #pragma unroll
            for (int t = 0; t < KTiles; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = t * kTileTokens + 8 * (lane >> 4) + i;
                    if (r < count) y_routes[static_cast<size_t>(base + r) * dim + row] = acc[0][t][i];
                }
            }
        }
        __syncthreads();
    }
}

// Per token: out[token] += weight * y_routes[route] over its routes in job order (the order of k_expert_down).
__global__ void __launch_bounds__(256)
k_expert_reduce(const WmmaExpertJob* __restrict__ jobs, int n_jobs, const int32_t* __restrict__ route_tokens,
                const float* __restrict__ route_weights, const float* __restrict__ y_routes, int dim,
                float* __restrict__ out, int out_stride) {
    __shared__ int found[kWmmaReduceMaxJobs];
    __shared__ int list[kWmmaReduceMaxJobs];
    __shared__ int n_list;
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < n_jobs; j += blockDim.x) {
        const WmmaExpertJob job = jobs[j];
        const int32_t* rt = route_tokens + job.route0;
        int a = 0, b = job.routes;
        while (a < b) {
            const int mid = (a + b) >> 1;
            if (rt[mid] < t) a = mid + 1;
            else b = mid;
        }
        found[j] = a < job.routes && rt[a] == t ? job.route0 + a : -1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int n = 0;
        for (int j = 0; j < n_jobs; ++j) {
            if (found[j] >= 0) list[n++] = found[j];
        }
        n_list = n;
    }
    __syncthreads();
    const int n = n_list;
    if (!n) return;
    float* dst = out + static_cast<size_t>(t) * out_stride;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float o = dst[d];
        for (int i = 0; i < n; ++i) o += route_weights[list[i]] * y_routes[static_cast<size_t>(list[i]) * dim + d];
        dst[d] = o;
    }
}

// Same per-token reduction as k_expert_reduce from the host-built token table: the token's pass routes
// tok_idx[t * stride + s] ascend (job order), so the routes of this call, [route_begin, route_end), are one
// contiguous run of the list, added in the same order with the same expression (bit-identical).
__global__ void __launch_bounds__(256)
k_expert_reduce_direct(const int32_t* __restrict__ tok_cnt, const int32_t* __restrict__ tok_idx, int stride,
                       int route_begin, int route_end, const float* __restrict__ route_weights,
                       const float* __restrict__ y_routes, int dim, float* __restrict__ out, int out_stride) {
    const int t = blockIdx.x;
    const int cnt = min(tok_cnt[t], stride);
    const int32_t* idx = tok_idx + static_cast<size_t>(t) * stride;
    int lo = 0;
    while (lo < cnt && idx[lo] < route_begin) ++lo;
    int hi = lo;
    while (hi < cnt && idx[hi] < route_end) ++hi;
    if (lo == hi) return;
    float* dst = out + static_cast<size_t>(t) * out_stride;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float o = dst[d];
        for (int s = lo; s < hi; ++s) {
            const int r = idx[s] - route_begin;
            o += route_weights[r] * y_routes[static_cast<size_t>(r) * dim + d];
        }
        dst[d] = o;
    }
}

Tables tables_of(const GpuIqTables& t) {
    return {t.iq2s.as<uint64_t>(), t.iq2xxs.as<uint64_t>(), t.iq2xs.as<uint64_t>(), t.iq3xxs.as<uint32_t>(),
            t.iq1s.as<uint64_t>()};
}

template <typename Fn>
bool dispatch(GgmlType type, Fn&& fn) {
    switch (type) {
        case GgmlType::IQ2_XXS: fn.template operator()<GgmlType::IQ2_XXS>(); return true;
        case GgmlType::IQ2_XS: fn.template operator()<GgmlType::IQ2_XS>(); return true;
        case GgmlType::IQ2_S: fn.template operator()<GgmlType::IQ2_S>(); return true;
        case GgmlType::IQ3_XXS: fn.template operator()<GgmlType::IQ3_XXS>(); return true;
        case GgmlType::IQ1_S: fn.template operator()<GgmlType::IQ1_S>(); return true;
        case GgmlType::Q2_K: fn.template operator()<GgmlType::Q2_K>(); return true;
        default: return false;
    }
}

} // namespace

bool gpu_wmma_expert_supported(GgmlType type, int rows, int cols) {
    switch (type) {
        case GgmlType::IQ2_XXS: case GgmlType::IQ2_XS: case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS: case GgmlType::IQ1_S: case GgmlType::Q2_K:
            return rows > 0 && cols % 256 == 0 && cols / 256 <= kMaxBlocks;
        default:
            return false;
    }
}

void gpu_quantize_q8k(const float* x, int x_stride, int rows, int cols, Q8Rows out, hipStream_t stream) {
    if (rows <= 0) return;
    const int items = rows * (cols / 256);
    hipLaunchKernelGGL(k_quantize_q8k, dim3((items + 7) / 8), dim3(256), 0, stream, x, x_stride, rows, cols, out);
    DSV41_HIP_CHECK(hipGetLastError());
}

void gpu_quantize_q8k_packed(const float* x, int x_stride, int rows, int cols, int tail, Q8Rows soa, void* packed,
                             size_t row_bytes, hipStream_t stream) {
    const int items = rows * (cols / 256);
    if (rows <= 0 || items <= 0) return;
    hipLaunchKernelGGL(k_quantize_q8k_packed, dim3((items + 7) / 8), dim3(256), 0, stream, x, x_stride, rows, cols,
                       tail, soa, static_cast<uint8_t*>(packed), row_bytes);
    DSV41_HIP_CHECK(hipGetLastError());
}

void gpu_unpack_q8k_packed(const void* packed, size_t row_bytes, int rows, int cols, Q8Rows out, hipStream_t stream) {
    const int items = rows * (cols / 256);
    if (rows <= 0 || items <= 0) return;
    hipLaunchKernelGGL(k_unpack_q8k_packed, dim3((items + 7) / 8), dim3(256), 0, stream,
                       static_cast<const uint8_t*>(packed), row_bytes, rows, cols, out);
    DSV41_HIP_CHECK(hipGetLastError());
}

// Small-m classes are used only when they cover exactly the call's jobs.
static bool use_classes(const WmmaJobClasses* classes, int n_jobs) {
    return classes && classes->idx && classes->n[0] >= 0 && classes->n[1] >= 0 && classes->n[2] >= 0 &&
           classes->n[0] + classes->n[1] + classes->n[2] == n_jobs;
}

bool gpu_wmma_expert_gate_up(GgmlType type, const WmmaExpertJob* jobs, int n_jobs, const int32_t* route_rows,
                             Q8Rows x, int ff, int dim, float limit, float* h, const GpuIqTables& tables,
                             hipStream_t stream, const WmmaJobClasses* classes) {
    if (n_jobs <= 0) return true;
    const Tables t = tables_of(tables);
    const int grid_x = (ff + kRowsPerBlock - 1) / kRowsPerBlock;
    const bool by_class = use_classes(classes, n_jobs);
    return dispatch(type, [&]<GgmlType Type>() {
        if (!by_class) {
            hipLaunchKernelGGL((k_expert_gate_up<Type, kTiles>), dim3(grid_x, n_jobs), dim3(128), 0, stream,
                               jobs, static_cast<const int32_t*>(nullptr), route_rows, x, ff, dim, limit, h, t);
            DSV41_HIP_CHECK(hipGetLastError());
            return;
        }
        auto launch = [&]<int KT>(const int32_t* idx, int n) {
            if (n <= 0) return;
            hipLaunchKernelGGL((k_expert_gate_up<Type, KT>), dim3(grid_x, n), dim3(128), 0, stream,
                               jobs, idx, route_rows, x, ff, dim, limit, h, t);
            DSV41_HIP_CHECK(hipGetLastError());
        };
        const int32_t* idx = classes->idx;
        launch.template operator()<1>(idx, classes->n[0]);
        launch.template operator()<2>(idx + classes->n[0], classes->n[1]);
        launch.template operator()<kTiles>(idx + classes->n[0] + classes->n[1], classes->n[2]);
    });
}

bool gpu_wmma_expert_down(GgmlType type, const WmmaExpertJob* jobs, int n_jobs, const int32_t* route_tokens,
                          const float* route_weights, Q8Rows hq, int dim, int ff, float* out, int out_stride,
                          const GpuIqTables& tables, hipStream_t stream, float* y_routes, int tokens,
                          const WmmaJobClasses* classes, const WmmaDirectReduce* direct) {
    if (n_jobs <= 0) return true;
    const Tables t = tables_of(tables);
    if (y_routes && tokens > 0 && n_jobs <= kWmmaReduceMaxJobs) {
        const int grid_x = (dim + kRowsPerBlock - 1) / kRowsPerBlock;
        const bool by_class = use_classes(classes, n_jobs);
        const bool ok = dispatch(type, [&]<GgmlType Type>() {
            if (!by_class) {
                hipLaunchKernelGGL((k_expert_down_routes<Type, kTiles>), dim3(grid_x, n_jobs), dim3(128), 0, stream,
                                   jobs, static_cast<const int32_t*>(nullptr), hq, dim, ff, y_routes, t);
                DSV41_HIP_CHECK(hipGetLastError());
                return;
            }
            auto launch = [&]<int KT>(const int32_t* idx, int n) {
                if (n <= 0) return;
                hipLaunchKernelGGL((k_expert_down_routes<Type, KT>), dim3(grid_x, n), dim3(128), 0, stream,
                                   jobs, idx, hq, dim, ff, y_routes, t);
                DSV41_HIP_CHECK(hipGetLastError());
            };
            const int32_t* idx = classes->idx;
            launch.template operator()<1>(idx, classes->n[0]);
            launch.template operator()<2>(idx + classes->n[0], classes->n[1]);
            launch.template operator()<kTiles>(idx + classes->n[0] + classes->n[1], classes->n[2]);
        });
        if (!ok) return false;
        if (direct && direct->tok_cnt && direct->tok_idx && direct->stride > 0) {
            hipLaunchKernelGGL(k_expert_reduce_direct, dim3(tokens), dim3(256), 0, stream, direct->tok_cnt,
                               direct->tok_idx, direct->stride, direct->route_begin, direct->route_end,
                               route_weights, y_routes, dim, out, out_stride);
        } else {
            hipLaunchKernelGGL(k_expert_reduce, dim3(tokens), dim3(256), 0, stream, jobs, n_jobs, route_tokens,
                               route_weights, y_routes, dim, out, out_stride);
        }
        DSV41_HIP_CHECK(hipGetLastError());
        return true;
    }
    const dim3 grid((dim + kRowsPerBlock - 1) / kRowsPerBlock);
    return dispatch(type, [&]<GgmlType Type>() {
        hipLaunchKernelGGL((k_expert_down<Type>), grid, dim3(128), 0, stream,
                           jobs, n_jobs, route_tokens, route_weights, hq, dim, ff, out, out_stride, t);
        DSV41_HIP_CHECK(hipGetLastError());
    });
}

} // namespace dsv41
