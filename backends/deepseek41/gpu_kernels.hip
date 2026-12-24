#include <algorithm>
#include <cstdlib>
#include "gpu_kernels.hpp"
#include "hip_common.hpp"
#include "model_config.hpp"

#include <hip/hip_fp16.h>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <stdexcept>

namespace dsv41 {

namespace {

constexpr int kWaveSize = 32;

// Publish every wave's global writes before taking a device-wide ticket. The final
// workgroup acquires earlier publications and orders the reads of all its waves.
__device__ __forceinline__ bool last_workgroup(unsigned int* counter, int& is_last) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
#if __has_builtin(__scoped_atomic_fetch_add)
        const unsigned int ticket = __scoped_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
#else
        const unsigned int ticket = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#endif
        is_last = ticket == gridDim.x - 1;
    }
    __syncthreads();
    if (is_last) __threadfence();
    return is_last;
}

__device__ __forceinline__ void reset_workgroup_ticket(unsigned int* counter) {
#if __has_builtin(__scoped_atomic_store_n)
    __scoped_atomic_store_n(counter, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#else
    __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_down(v, 16, 32));
    v = fmaxf(v, __shfl_down(v, 8, 32));
    v = fmaxf(v, __shfl_down(v, 4, 32));
    v = fmaxf(v, __shfl_down(v, 2, 32));
    v = fmaxf(v, __shfl_down(v, 1, 32));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        tot = warp_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    // Back-to-back calls reuse smem: every thread must read the total before warp 0 overwrites it.
    const float result = smem[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float dev_fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, 2);
    return __half2float(hh);
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t dev_load_u16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t dev_load_u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ void dev_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

__device__ __forceinline__ float dev_e4m3_rn(float x) {
    if (isnan(x)) return x;
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabsf(x);
    if (ax >= 448.0f) return sign * 448.0f;
    if (ax == 0.0f) return 0.0f;
    if (ax < 0.015625f) {
        float q = rintf(ax * 512.0f);
        return sign * (q * (1.0f / 512.0f));
    }
    int e = 0;
    float m = frexpf(ax, &e);
    float q = rintf(m * 16.0f);
    if (q >= 16.0f) {
        q = 8.0f;
        ++e;
    }
    float val = ldexpf(q * (1.0f / 16.0f), e);
    if (val > 448.0f) val = 448.0f;
    return sign * val;
}

__device__ __forceinline__ float dev_e2m1_rn(float x) {
    const float levels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabsf(x);
    if (ax >= 6.0f) return sign * 6.0f;
    int best = 0;
    float best_d = fabsf(ax - levels[0]);
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        float d = fabsf(ax - levels[i]);
        if (d < best_d || (d == best_d && (i & 1) == 0)) {
            best_d = d;
            best = i;
        }
    }
    return sign * levels[best];
}

// ----------------------------------------------------------------------------
// Packed 4-bit compressed-KV / Indexer-key rows (layout: ckv_row_bytes / ik_row_bytes in model_config.hpp).
// Each row keeps the E2M1 code of every q = dev_e2m1_rn(..) and its group scale s, so code value * s is
// bitwise the FP32 value q * s that rope_and_quant_block stores for quant_mode 2 / 3: |q| has at most two
// significant bits and s is an E4M3 value (NVFP4) or the stored FP32 scale (MXFP4), so the product is the
// same correctly rounded FP32 multiply (signed zeros included).
// ----------------------------------------------------------------------------

// E2M1 code (sign << 3 | magnitude index) of a dev_e2m1_rn result.
__device__ __forceinline__ uint32_t dev_e2m1_code(float q) {
    const uint32_t sign = (__float_as_uint(q) >> 28) & 8u;
    const float a = fabsf(q);
    const uint32_t m = a < 2.5f ? static_cast<uint32_t>(a * 2.0f) : (a < 3.5f ? 5u : (a < 5.0f ? 6u : 7u));
    return sign | m;
}

// Value of the E2M1 code in the low 4 bits of c: {0, 0.5, 1, 1.5, 2, 3, 4, 6}, sign in bit 3.
__device__ __forceinline__ float dev_e2m1_value(uint32_t c) {
    const uint32_t m = c & 7u;
    uint32_t bits = m < 2u ? (m ? 0x3F000000u : 0u) : ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
    bits |= (c & 8u) << 28;
    return __uint_as_float(bits);
}

// E4M3 byte of a positive dev_e4m3_rn result (NVFP4 group scale, >= 2^-9).
__device__ __forceinline__ uint32_t dev_e4m3_code(float s) {
    if (s < 0.015625f) return static_cast<uint32_t>(s * 512.0f);
    const uint32_t u = __float_as_uint(s);
    return ((((u >> 23) & 255u) - 120u) << 3) | ((u >> 20) & 7u);
}

__device__ __forceinline__ float dev_e4m3_value(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    return e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : static_cast<float>(m) * (1.0f / 512.0f);
}

// Fast decode of whole groups, bitwise equal to dev_e2m1_value(code) * scale. Codes sit in the low nibble of each
// byte: one v_perm looks up 2 |q| = {0, 1, 2, 3, 4, 6, 8, 12} for four of them, v_cvt_f32_ubyte converts, and the
// product with scale / 2 is the same real number, rounded once. The sign is OR-ed in, so -0 is kept.
__device__ __forceinline__ uint32_t dev_e2m1_twice4(uint32_t codes) {
    return __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, codes & 0x07070707u);
}
__device__ __forceinline__ float dev_e2m1_scaled(uint32_t codes, uint32_t twice, int byte, float half_scale) {
    const float v = static_cast<float>((twice >> (8 * byte)) & 255u) * half_scale;
    return __uint_as_float(__float_as_uint(v) | ((codes << (28 - 8 * byte)) & 0x80000000u));
}
// Half the value of an E4M3 byte: its exponent and mantissa as FP32 bits, rebiased by 2^120 (subnormals included).
__device__ __forceinline__ float dev_e4m3_half(uint32_t b) {
    return __uint_as_float(b << 20) * 0x1p119f;
}
__device__ __forceinline__ void dev_e2m1_scale8(uint32_t c, float half_scale, float (&v)[8]) {
    const uint32_t even = c & 0x0F0F0F0Fu, odd = (c >> 4) & 0x0F0F0F0Fu;
    const uint32_t even2 = dev_e2m1_twice4(even), odd2 = dev_e2m1_twice4(odd);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        v[2 * e] = dev_e2m1_scaled(even, even2, e, half_scale);
        v[2 * e + 1] = dev_e2m1_scaled(odd, odd2, e, half_scale);
    }
}
__device__ __forceinline__ float4 dev_e2m1_scale4(uint32_t c, float half_scale) {
    uint32_t x = (c | (c << 8)) & 0x00FF00FFu;
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    const uint32_t x2 = dev_e2m1_twice4(x);
    return make_float4(dev_e2m1_scaled(x, x2, 0, half_scale), dev_e2m1_scaled(x, x2, 1, half_scale),
                       dev_e2m1_scaled(x, x2, 2, half_scale), dev_e2m1_scaled(x, x2, 3, half_scale));
}

// Dims [d, d + 4) (d % 4 == 0) of a packed NVFP4 compressed-KV row of `dim` values.
__device__ __forceinline__ float4 ckv_load4(const uint8_t* __restrict__ row, int dim, int d) {
    const uint32_t c = *reinterpret_cast<const uint16_t*>(row + (d >> 1));
    return dev_e2m1_scale4(c, dev_e4m3_half(row[(dim >> 1) + (d >> 4)]));
}

// Dims [d, d + 8) (d % 8 == 0) of a packed NVFP4 compressed-KV row.
__device__ __forceinline__ void ckv_load8(const uint8_t* __restrict__ row, int dim, int d, float (&v)[8]) {
    const uint32_t c = *reinterpret_cast<const uint32_t*>(row + (d >> 1));
    dev_e2m1_scale8(c, dev_e4m3_half(row[(dim >> 1) + (d >> 4)]), v);
}

// BF16 bits of ckv_load8. E2M1 (2 significant bits) x E4M3 (4 bits) fits BF16's 8, so nothing is rounded.
__device__ __forceinline__ void ckv_load8_bf16(const uint8_t* __restrict__ row, int dim, int d, uint16_t (&bits)[8]) {
    float v[8];
    ckv_load8(row, dim, d, v);
    #pragma unroll
    for (int e = 0; e < 8; ++e) bits[e] = static_cast<uint16_t>(__float_as_uint(v[e]) >> 16);
}

__device__ __forceinline__ float ckv_load1(const uint8_t* __restrict__ row, int dim, int d) {
    return dev_e2m1_value(static_cast<uint32_t>(row[d >> 1]) >> ((d & 1) * 4)) *
           dev_e4m3_value(row[(dim >> 1) + (d >> 4)]);
}

// Packed MXFP4 Indexer-key row of `dim` values: codes, then dim / 32 FP32 scales.
__device__ __forceinline__ float ik_load1(const uint8_t* __restrict__ row, int dim, int d) {
    return dev_e2m1_value(static_cast<uint32_t>(row[d >> 1]) >> ((d & 1) * 4)) *
           reinterpret_cast<const float*>(row + (dim >> 1))[d >> 5];
}

// Dims [d, d + 8) (d % 8 == 0) of a packed MXFP4 Indexer-key row.
__device__ __forceinline__ void ik_load8(const uint8_t* __restrict__ row, int dim, int d, float (&v)[8]) {
    const uint32_t c = *reinterpret_cast<const uint32_t*>(row + (d >> 1));
    dev_e2m1_scale8(c, 0.5f * reinterpret_cast<const float*>(row + (dim >> 1))[d >> 5], v);
}

// ============================================================================
// Vectorized RDNA4 (wave32) Dense & Quantized GEMV kernels
// ============================================================================

// F32 GEMV: float4 vectorized loads (16 B/lane = 512 B/warp/inst), 2 rows per warp, 4 warps/block.
__global__ void __launch_bounds__(128)
k_gemv_f32_vec(const float* __restrict__ W, const float* __restrict__ x,
               float* __restrict__ y, int rows, int cols, float scale, bool accum) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= rows) return;
    const bool has_r1 = (r0 + 1 < rows);
    const int cols4 = cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w0 = reinterpret_cast<const float4*>(W + static_cast<size_t>(r0) * cols);
    const float4* w1 = has_r1 ? reinterpret_cast<const float4*>(W + static_cast<size_t>(r0 + 1) * cols) : w0;

    float s0 = 0.0f, s1 = 0.0f;
    for (int c = lane; c < cols4; c += 32) {
        float4 xv = x4[c];
        float4 a0 = w0[c];
        s0 = fmaf(a0.x, xv.x, fmaf(a0.y, xv.y, fmaf(a0.z, xv.z, fmaf(a0.w, xv.w, s0))));
        if (has_r1) {
            float4 a1 = w1[c];
            s1 = fmaf(a1.x, xv.x, fmaf(a1.y, xv.y, fmaf(a1.z, xv.z, fmaf(a1.w, xv.w, s1))));
        }
    }
    s0 = warp_sum(s0);
    if (has_r1) s1 = warp_sum(s1);
    if (lane == 0) {
        float v0 = s0 * scale;
        y[r0] = accum ? (y[r0] + v0) : v0;
        if (has_r1) {
            float v1 = s1 * scale;
            y[r0 + 1] = accum ? (y[r0 + 1] + v1) : v1;
        }
    }
}

// BF16 GEMV: 4 BF16s (uint2 = 8B) per lane + float4 x, 2 rows per warp, 4 warps/block.
__global__ void __launch_bounds__(128)
k_gemv_bf16_vec(const uint16_t* __restrict__ W, const float* __restrict__ x,
                float* __restrict__ y, int rows, int cols, float scale, bool accum) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= rows) return;
    const bool has_r1 = (r0 + 1 < rows);
    const int cols4 = cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint2* w0 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(r0) * cols);
    const uint2* w1 = has_r1 ? reinterpret_cast<const uint2*>(W + static_cast<size_t>(r0 + 1) * cols) : w0;

    float s0 = 0.0f, s1 = 0.0f;
    for (int c = lane; c < cols4; c += 32) {
        float4 xv = x4[c];
        uint2 u0 = w0[c];
        s0 = fmaf(dev_bf16_to_f32(u0.x & 0xFFFFu), xv.x, s0);
        s0 = fmaf(dev_bf16_to_f32(u0.x >> 16),     xv.y, s0);
        s0 = fmaf(dev_bf16_to_f32(u0.y & 0xFFFFu), xv.z, s0);
        s0 = fmaf(dev_bf16_to_f32(u0.y >> 16),     xv.w, s0);
        if (has_r1) {
            uint2 u1 = w1[c];
            s1 = fmaf(dev_bf16_to_f32(u1.x & 0xFFFFu), xv.x, s1);
            s1 = fmaf(dev_bf16_to_f32(u1.x >> 16),     xv.y, s1);
            s1 = fmaf(dev_bf16_to_f32(u1.y & 0xFFFFu), xv.z, s1);
            s1 = fmaf(dev_bf16_to_f32(u1.y >> 16),     xv.w, s1);
        }
    }
    s0 = warp_sum(s0);
    if (has_r1) s1 = warp_sum(s1);
    if (lane == 0) {
        float v0 = s0 * scale;
        y[r0] = accum ? (y[r0] + v0) : v0;
        if (has_r1) {
            float v1 = s1 * scale;
            y[r0 + 1] = accum ? (y[r0 + 1] + v1) : v1;
        }
    }
}

// Helper to accumulate 4 packed int8s against float4 x
__device__ __forceinline__ float dot_i8x4_f4(uint32_t q, float4 xv) {
    float q0 = static_cast<float>(static_cast<int8_t>(q & 0xFFu));
    float q1 = static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFFu));
    float q2 = static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFFu));
    float q3 = static_cast<float>(static_cast<int8_t>(q >> 24));
    return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
}

// Gate/up pair for one output row per warp: row r0 of Wg and of Wu (same shape), loads issued together.
// Per-row arithmetic is identical to q8_0_planar_rows.
__device__ __forceinline__ void q8_0_planar_pair(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                 const float* __restrict__ xr, int rows, int cols, int r0,
                                                 int lane, float& sg, float& su) {
    typedef unsigned int v4u __attribute__((ext_vector_type(4)));
    const int nb = cols >> 5;
    const size_t total_qs_bytes = static_cast<size_t>(rows) * cols;
    const v4u* qg = reinterpret_cast<const v4u*>(Wg);
    const v4u* qu = reinterpret_cast<const v4u*>(Wu);
    const uint16_t* dg = reinterpret_cast<const uint16_t*>(Wg + total_qs_bytes);
    const uint16_t* du = reinterpret_cast<const uint16_t*>(Wu + total_qs_bytes);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const int cols16 = cols >> 4;
    const int blk_in_iter = lane >> 1;
    const int half_in_blk = lane & 1;
    sg = 0.0f;
    su = 0.0f;
    for (int b_base = 0; b_base < nb; b_base += 16) {
        const int b = b_base + blk_in_iter;
        if (b >= nb) break;
        const int u4_idx = (b << 1) + half_in_blk;
        const v4u q0 = __builtin_nontemporal_load(&qg[static_cast<size_t>(r0) * cols16 + u4_idx]);
        const v4u q1 = __builtin_nontemporal_load(&qu[static_cast<size_t>(r0) * cols16 + u4_idx]);
        const uint16_t d0 = dg[static_cast<size_t>(r0) * nb + b];
        const uint16_t d1 = du[static_cast<size_t>(r0) * nb + b];
        const int x4_base = u4_idx << 2;
        const float4 xv0 = x4[x4_base + 0];
        const float4 xv1 = x4[x4_base + 1];
        const float4 xv2 = x4[x4_base + 2];
        const float4 xv3 = x4[x4_base + 3];
        const float a0 = dot_i8x4_f4(q0.x, xv0) + dot_i8x4_f4(q0.y, xv1)
                       + dot_i8x4_f4(q0.z, xv2) + dot_i8x4_f4(q0.w, xv3);
        const float a1 = dot_i8x4_f4(q1.x, xv0) + dot_i8x4_f4(q1.y, xv1)
                       + dot_i8x4_f4(q1.z, xv2) + dot_i8x4_f4(q1.w, xv3);
        sg = fmaf(dev_fp16_to_f32(d0), a0, sg);
        su = fmaf(dev_fp16_to_f32(d1), a1, su);
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
}

// out[r] = silu(min(Wg x, limit)) * clamp(Wu x, -limit, limit), 8 warps x 1 row per block.
__global__ void __launch_bounds__(256)
k_gemv_q8_0_swiglu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, const float* __restrict__ x,
                   float* __restrict__ out, int rows, int cols, float limit) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    float g, u;
    q8_0_planar_pair(Wg, Wu, x, rows, cols, r, lane, g, u);
    if (lane == 0) {
        const float gc = fminf(g * 1.0f, limit);
        const float uc = fminf(fmaxf(u * 1.0f, -limit), limit);
        out[r] = (gc / (1.0f + expf(-gc))) * uc;
    }
}

// Fast decode Q8_0 gate/up + clamped SwiGLU: WPR warps per row, RowsPerBlock rows per block.
template <int WPR, int RowsPerBlock>
__global__ void __launch_bounds__(WPR * RowsPerBlock * 32)
k_gemv_q8_0_swiglu_wpr(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                       const float* __restrict__ x, float* __restrict__ out,
                       int rows, int cols, float limit) {
    typedef unsigned int v4u __attribute__((ext_vector_type(4)));
    __shared__ float smem_g[RowsPerBlock][WPR];
    __shared__ float smem_u[RowsPerBlock][WPR];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr = warp / WPR;
    const int w  = warp % WPR;
    const int r = blockIdx.x * RowsPerBlock + lr;

    float sg = 0.0f, su = 0.0f;
    if (r < rows) {
        const int nb = cols >> 5;
        const size_t total_qs = static_cast<size_t>(rows) * cols;
        const v4u* qg = reinterpret_cast<const v4u*>(Wg);
        const v4u* qu = reinterpret_cast<const v4u*>(Wu);
        const uint16_t* dg = reinterpret_cast<const uint16_t*>(Wg + total_qs);
        const uint16_t* du = reinterpret_cast<const uint16_t*>(Wu + total_qs);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int cols16 = cols >> 4;
        const int blk_in_iter = lane >> 1;
        const int half_in_blk = lane & 1;

        for (int b_base = w * 16; b_base < nb; b_base += WPR * 16) {
            const int b = b_base + blk_in_iter;
            if (b >= nb) break;
            const int u4_idx = (b << 1) + half_in_blk;
            const v4u q0 = __builtin_nontemporal_load(&qg[static_cast<size_t>(r) * cols16 + u4_idx]);
            const v4u q1 = __builtin_nontemporal_load(&qu[static_cast<size_t>(r) * cols16 + u4_idx]);
            const uint16_t d0 = dg[static_cast<size_t>(r) * nb + b];
            const uint16_t d1 = du[static_cast<size_t>(r) * nb + b];
            const int x4_base = u4_idx << 2;
            const float4 xv0 = x4[x4_base + 0];
            const float4 xv1 = x4[x4_base + 1];
            const float4 xv2 = x4[x4_base + 2];
            const float4 xv3 = x4[x4_base + 3];
            const float a0 = dot_i8x4_f4(q0.x, xv0) + dot_i8x4_f4(q0.y, xv1)
                           + dot_i8x4_f4(q0.z, xv2) + dot_i8x4_f4(q0.w, xv3);
            const float a1 = dot_i8x4_f4(q1.x, xv0) + dot_i8x4_f4(q1.y, xv1)
                           + dot_i8x4_f4(q1.z, xv2) + dot_i8x4_f4(q1.w, xv3);
            sg = fmaf(dev_fp16_to_f32(d0), a0, sg);
            su = fmaf(dev_fp16_to_f32(d1), a1, su);
        }
        sg = warp_sum(sg);
        su = warp_sum(su);
    }
    if (lane == 0) {
        smem_g[lr][w] = sg;
        smem_u[lr][w] = su;
    }
    __syncthreads();
    if (w == 0 && lane == 0 && r < rows) {
        float tg = 0.0f, tu = 0.0f;
        #pragma unroll
        for (int i = 0; i < WPR; ++i) {
            tg += smem_g[lr][i];
            tu += smem_u[lr][i];
        }
        const float gc = fminf(tg, limit);
        const float uc = fminf(fmaxf(tu, -limit), limit);
        out[r] = (gc / (1.0f + expf(-gc))) * uc;
    }
}

// Fast decode Q8_0 GEMV: WPR warps cooperate on each row (NT 16-byte qs loads, cached fp16 d).
template <int WPR, int RowsPerBlock>
__global__ void __launch_bounds__(WPR * RowsPerBlock * 32)
k_gemv_q8_0_wpr(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                int rows, int cols, float scale, bool accum, int group_rows) {
    typedef unsigned int v4u __attribute__((ext_vector_type(4)));
    __shared__ float smem[RowsPerBlock][WPR];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr = warp / WPR;
    const int w  = warp % WPR;
    const int row = blockIdx.x * RowsPerBlock + lr;

    float sum = 0.0f;
    if (row < rows) {
        const int nb = cols >> 5;
        const size_t total_qs = static_cast<size_t>(rows) * cols;
        const v4u* qs_all = reinterpret_cast<const v4u*>(W);
        const uint16_t* d_all = reinterpret_cast<const uint16_t*>(W + total_qs);
        const float* xr = group_rows ? (x + static_cast<size_t>(row / group_rows) * cols) : x;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const int cols16 = cols >> 4;
        const int blk_in_iter = lane >> 1;
        const int half_in_blk = lane & 1;

        for (int b_base = w * 16; b_base < nb; b_base += WPR * 16) {
            const int b = b_base + blk_in_iter;
            if (b >= nb) break;
            const int u4_idx = (b << 1) + half_in_blk;
            const v4u q = __builtin_nontemporal_load(&qs_all[static_cast<size_t>(row) * cols16 + u4_idx]);
            const uint16_t dv = d_all[static_cast<size_t>(row) * nb + b];
            const int x4_base = u4_idx << 2;
            const float4 xv0 = x4[x4_base + 0];
            const float4 xv1 = x4[x4_base + 1];
            const float4 xv2 = x4[x4_base + 2];
            const float4 xv3 = x4[x4_base + 3];
            const float acc = dot_i8x4_f4(q.x, xv0) + dot_i8x4_f4(q.y, xv1)
                            + dot_i8x4_f4(q.z, xv2) + dot_i8x4_f4(q.w, xv3);
            sum = fmaf(dev_fp16_to_f32(dv), acc, sum);
        }
        sum = warp_sum(sum);
    }
    if (lane == 0) smem[lr][w] = sum;
    __syncthreads();
    if (w == 0 && lane == 0 && row < rows) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < WPR; ++i) tot += smem[lr][i];
        const float v = tot * scale;
        y[row] = accum ? (y[row] + v) : v;
    }
}

// Planar Q8_0 GEMV: layout is [qs: int8[rows * cols] | d: fp16[rows * (cols/32)]].
// 100% 16-byte aligned uint4 loads (16 int8 weights per lane = 512 contiguous bytes per warp!).
// Two lanes share 1 Q8_0 block (lane&1 selects lower/upper 16 elems), so 32 lanes cover 16 blocks/iter.
template <int RPW>
__device__ __forceinline__ void q8_0_planar_rows(const uint8_t* __restrict__ W, const float* __restrict__ xr,
                                                 int rows, int cols, int r0, int lane, float (&sum)[RPW]) {
    // All RPW weight loads of an iteration are issued (non-temporal: weights are streamed once per
    // token) before the math, which keeps more bytes in flight per wave.
    typedef unsigned int v4u __attribute__((ext_vector_type(4)));
    const int nb = cols >> 5;
    const size_t total_qs_bytes = static_cast<size_t>(rows) * cols;
    const v4u* qs_all = reinterpret_cast<const v4u*>(W);
    const uint16_t* d_all = reinterpret_cast<const uint16_t*>(W + total_qs_bytes);
    const float4* x4 = reinterpret_cast<const float4*>(xr);

    const int cols16 = cols >> 4;
    const int blk_in_iter = lane >> 1;
    const int half_in_blk = lane & 1;

    #pragma unroll
    for (int k = 0; k < RPW; ++k) sum[k] = 0.0f;

    for (int b_base = 0; b_base < nb; b_base += 16) {
        const int b = b_base + blk_in_iter;
        if (b >= nb) break;
        const int u4_idx = (b << 1) + half_in_blk;
        v4u q[RPW];
        uint16_t dv[RPW];
        #pragma unroll
        for (int k = 0; k < RPW; ++k) {
            const int row = min(r0 + k, rows - 1);
            q[k] = __builtin_nontemporal_load(&qs_all[static_cast<size_t>(row) * cols16 + u4_idx]);
            dv[k] = d_all[static_cast<size_t>(row) * nb + b];
        }
        const int x4_base = u4_idx << 2;
        const float4 xv0 = x4[x4_base + 0];
        const float4 xv1 = x4[x4_base + 1];
        const float4 xv2 = x4[x4_base + 2];
        const float4 xv3 = x4[x4_base + 3];
        #pragma unroll
        for (int k = 0; k < RPW; ++k) {
            const float acc = dot_i8x4_f4(q[k].x, xv0) + dot_i8x4_f4(q[k].y, xv1)
                            + dot_i8x4_f4(q[k].z, xv2) + dot_i8x4_f4(q[k].w, xv3);
            sum[k] = fmaf(dev_fp16_to_f32(dv[k]), acc, sum[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < RPW; ++k) sum[k] = warp_sum(sum[k]);
}

// Planar Q8_0 GEMV: layout is [qs: int8[rows * cols] | d: fp16[rows * (cols/32)]].
// 100% 16-byte aligned uint4 loads (16 int8 weights per lane = 512 contiguous bytes per warp!).
// Two lanes share 1 Q8_0 block (lane&1 selects lower/upper 16 elems), so 32 lanes cover 16 blocks/iter.
// 8 warps per block, RPW rows per warp; ~1.2-1.4x on 7-45 MB matrices vs 4 warps x 4 rows.
// Planar Q8_0 GEMV with configurable warps/block for small-row or 1-row/warp decode shapes.
template <int RPW, int Warps = 8>
__global__ void __launch_bounds__(Warps * 32)
k_gemv_q8_0_planar(const uint8_t* __restrict__ W, const float* __restrict__ x,
                   float* __restrict__ y, int rows, int cols, float scale, bool accum,
                   int group_rows, int group_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * Warps + warp) * RPW;
    if (r0 >= rows) return;
    const float* xr = (group_rows > 0) ? (x + static_cast<size_t>(r0 / group_rows) * group_stride) : x;
    float sum[RPW];
    q8_0_planar_rows<RPW>(W, xr, rows, cols, r0, lane, sum);
    #pragma unroll
    for (int k = 0; k < RPW; ++k) {
        if (lane == 0 && r0 + k < rows) {
            float v = sum[k] * scale;
            y[r0 + k] = accum ? (y[r0 + k] + v) : v;
        }
    }
}

// Planar Q6_K rows: layout is [ql(128*NB) | qh(64*NB) | scales(16*NB) | d(2*NB)].
// 16 lanes per superblock (2 superblocks per warp): each lane processes 1 half x 4 consecutive l's
// using 100% 4-byte aligned uint32 loads for ql0, ql1, qh and 16-byte aligned float4 loads for x!
template <int RPW>
__device__ __forceinline__ void q6_k_planar_rows(const uint8_t* __restrict__ W, const float* __restrict__ xr,
                                                 int rows, int cols, int r0, int lane, float (&sum)[RPW]) {
    const int nb = cols >> 8;
    const size_t total_nb = static_cast<size_t>(rows) * nb;
    const uint32_t* ql_all = reinterpret_cast<const uint32_t*>(W);
    const uint32_t* qh_all = reinterpret_cast<const uint32_t*>(W + total_nb * 128);
    const int8_t*   sc_all = reinterpret_cast<const int8_t*>(W + total_nb * 192);
    const uint16_t* d_all  = reinterpret_cast<const uint16_t*>(W + total_nb * 208);

    const float4* x4 = reinterpret_cast<const float4*>(xr);

    const int blk_grp = lane >> 4;       // 0 or 1 (2 superblocks in parallel per warp)
    const int sub     = lane & 15;       // 0..15
    const int h       = sub >> 3;        // 0 or 1 (which 128-elem half)
    const int l4      = sub & 7;         // 0..7 -> l = 4*l4 in [0..28]
    const int is      = l4 >> 2;         // 0 (l=0..12) or 1 (l=16..28)

    #pragma unroll
    for (int k = 0; k < RPW; ++k) sum[k] = 0.0f;

    for (int b = blk_grp; b < nb; b += 2) {
        const int x4_h = (b << 6) + (h << 5) + l4; // float4 index for xh[4*l4]
        const float4 x0 = x4[x4_h + 0];
        const float4 x1 = x4[x4_h + 8];
        const float4 x2 = x4[x4_h + 16];
        const float4 x3 = x4[x4_h + 24];

        #pragma unroll
        for (int k = 0; k < RPW; ++k) {
            int row = r0 + k;
            if (row < rows) {
                const size_t bi = static_cast<size_t>(row) * nb + b;
                const uint32_t ql0 = ql_all[bi * 32 + h * 16 + l4];
                const uint32_t ql1 = ql_all[bi * 32 + h * 16 + 8 + l4];
                const uint32_t qhv = qh_all[bi * 16 + h * 8  + l4];
                const int8_t*  sc  = sc_all + bi * 16 + h * 8 + is;
                const float    d   = dev_fp16_to_f32(d_all[bi]);

                // Unpack 4 elements for each of the 4 quarters using bit masks
                const uint32_t m4 = 0x0F0F0F0Fu;
                const uint32_t m2 = 0x03030303u;
                const uint32_t u1 = ((ql0 & m4)        | ((qhv & m2) << 4));
                const uint32_t u2 = ((ql1 & m4)        | (((qhv >> 2) & m2) << 4));
                const uint32_t u3 = (((ql0 >> 4) & m4) | (((qhv >> 4) & m2) << 4));
                const uint32_t u4 = (((ql1 >> 4) & m4) | (((qhv >> 6) & m2) << 4));

                // each byte is 0..63; subtract 32 after extraction
                auto dot_u6_f4 = [](uint32_t u, float4 xv) -> float {
                    float a0 = static_cast<float>(static_cast<int>(u & 0xFFu) - 32);
                    float a1 = static_cast<float>(static_cast<int>((u >> 8) & 0xFFu) - 32);
                    float a2 = static_cast<float>(static_cast<int>((u >> 16) & 0xFFu) - 32);
                    float a3 = static_cast<float>(static_cast<int>(u >> 24) - 32);
                    return fmaf(a0, xv.x, fmaf(a1, xv.y, fmaf(a2, xv.z, a3 * xv.w)));
                };

                float t = fmaf(static_cast<float>(sc[0]), dot_u6_f4(u1, x0),
                          fmaf(static_cast<float>(sc[2]), dot_u6_f4(u2, x1),
                          fmaf(static_cast<float>(sc[4]), dot_u6_f4(u3, x2),
                               static_cast<float>(sc[6]) * dot_u6_f4(u4, x3))));
                sum[k] = fmaf(d, t, sum[k]);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < RPW; ++k) sum[k] = warp_sum(sum[k]);
}

// Standalone kernel keeps its own copy of the row loop: routing it through q6_k_planar_rows made the
// RPW=2 variant ~7% slower (wq_b / wo_a / wo_b shapes).
// Planar Q6_K GEMV: layout is [ql(128*NB) | qh(64*NB) | scales(16*NB) | d(2*NB)].
// 16 lanes per superblock (2 superblocks per warp): each lane processes 1 half x 4 consecutive l's
// using 100% 4-byte aligned uint32 loads for ql0, ql1, qh and 16-byte aligned float4 loads for x!
template <int RPW>
__global__ void __launch_bounds__(128)
k_gemv_q6_k_planar(const uint8_t* __restrict__ W, const float* __restrict__ x,
                   float* __restrict__ y, int rows, int cols, float scale, bool accum,
                   int group_rows, int group_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * RPW;
    if (r0 >= rows) return;

    const int nb = cols >> 8;
    const size_t total_nb = static_cast<size_t>(rows) * nb;
    const uint32_t* ql_all = reinterpret_cast<const uint32_t*>(W);
    const uint32_t* qh_all = reinterpret_cast<const uint32_t*>(W + total_nb * 128);
    const int8_t*   sc_all = reinterpret_cast<const int8_t*>(W + total_nb * 192);
    const uint16_t* d_all  = reinterpret_cast<const uint16_t*>(W + total_nb * 208);

    const float* xr = (group_rows > 0) ? (x + static_cast<size_t>(r0 / group_rows) * group_stride) : x;
    const float4* x4 = reinterpret_cast<const float4*>(xr);

    const int blk_grp = lane >> 4;       // 0 or 1 (2 superblocks in parallel per warp)
    const int sub     = lane & 15;       // 0..15
    const int h       = sub >> 3;        // 0 or 1 (which 128-elem half)
    const int l4      = sub & 7;         // 0..7 -> l = 4*l4 in [0..28]
    const int is      = l4 >> 2;         // 0 (l=0..12) or 1 (l=16..28)

    float sum[RPW];
    #pragma unroll
    for (int k = 0; k < RPW; ++k) sum[k] = 0.0f;

    for (int b = blk_grp; b < nb; b += 2) {
        const int x4_h = (b << 6) + (h << 5) + l4; // float4 index for xh[4*l4]
        const float4 x0 = x4[x4_h + 0];
        const float4 x1 = x4[x4_h + 8];
        const float4 x2 = x4[x4_h + 16];
        const float4 x3 = x4[x4_h + 24];

        #pragma unroll
        for (int k = 0; k < RPW; ++k) {
            int row = r0 + k;
            if (row < rows) {
                const size_t bi = static_cast<size_t>(row) * nb + b;
                const uint32_t ql0 = ql_all[bi * 32 + h * 16 + l4];
                const uint32_t ql1 = ql_all[bi * 32 + h * 16 + 8 + l4];
                const uint32_t qhv = qh_all[bi * 16 + h * 8  + l4];
                const int8_t*  sc  = sc_all + bi * 16 + h * 8 + is;
                const float    d   = dev_fp16_to_f32(d_all[bi]);

                // Unpack 4 elements for each of the 4 quarters using bit masks
                const uint32_t m4 = 0x0F0F0F0Fu;
                const uint32_t m2 = 0x03030303u;
                const uint32_t u1 = ((ql0 & m4)        | ((qhv & m2) << 4));
                const uint32_t u2 = ((ql1 & m4)        | (((qhv >> 2) & m2) << 4));
                const uint32_t u3 = (((ql0 >> 4) & m4) | (((qhv >> 4) & m2) << 4));
                const uint32_t u4 = (((ql1 >> 4) & m4) | (((qhv >> 6) & m2) << 4));

                // Subtract 32 from each byte: u_i is in [0..63], so (u_i - 32) fits in signed int8 [-32..31]!
                // Using byte-wise subtraction without borrow: (u ^ 0x20202020) works? No, u-32 != u^32.
                // Extract directly (each byte is 0..63):
                auto dot_u6_f4 = [](uint32_t u, float4 xv) -> float {
                    float a0 = static_cast<float>(static_cast<int>(u & 0xFFu) - 32);
                    float a1 = static_cast<float>(static_cast<int>((u >> 8) & 0xFFu) - 32);
                    float a2 = static_cast<float>(static_cast<int>((u >> 16) & 0xFFu) - 32);
                    float a3 = static_cast<float>(static_cast<int>(u >> 24) - 32);
                    return fmaf(a0, xv.x, fmaf(a1, xv.y, fmaf(a2, xv.z, a3 * xv.w)));
                };

                float t = fmaf(static_cast<float>(sc[0]), dot_u6_f4(u1, x0),
                          fmaf(static_cast<float>(sc[2]), dot_u6_f4(u2, x1),
                          fmaf(static_cast<float>(sc[4]), dot_u6_f4(u3, x2),
                               static_cast<float>(sc[6]) * dot_u6_f4(u4, x3))));
                sum[k] = fmaf(d, t, sum[k]);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < RPW; ++k) {
        float s = warp_sum(sum[k]);
        if (lane == 0 && r0 + k < rows) {
            float v = s * scale;
            y[r0 + k] = accum ? (y[r0 + k] + v) : v;
        }
    }
}

constexpr int kKQuantRowLanes = 8;
constexpr int kKQuantThreads = 128;
constexpr int kKQuantRows = kKQuantThreads / kKQuantRowLanes;

__device__ __forceinline__ float sum_kquant_row(float v) {
    v += __shfl_down(v, 4, kKQuantRowLanes);
    v += __shfl_down(v, 2, kKQuantRowLanes);
    v += __shfl_down(v, 1, kKQuantRowLanes);
    return v;
}

// Four neighboring weights per lane, with a subgroup dedicated to each row.
template <int Lanes, int Threads>
__global__ void __launch_bounds__(Threads)
k_gemv_q6_k_decode(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                     int rows, int cols, float scale, bool accum, int group_rows) {
    constexpr int rows_per_block = Threads / Lanes;
    const int row = blockIdx.x * rows_per_block + threadIdx.x / Lanes;
    const int sub = threadIdx.x % Lanes;
    if (row >= rows) return;
    const int lane = sub % 8;
    const int nb = cols / 256;
    const size_t blocks = static_cast<size_t>(rows) * nb;
    const auto* ql = reinterpret_cast<const uint32_t*>(W);
    const auto* qh = reinterpret_cast<const uint32_t*>(W + blocks * 128);
    const auto* sc = reinterpret_cast<const int8_t*>(W + blocks * 192);
    const auto* d = reinterpret_cast<const uint16_t*>(W + blocks * 208);
    const auto* xr = group_rows ? x + static_cast<size_t>(row / group_rows) * cols : x;
    const auto* x4 = reinterpret_cast<const float4*>(xr);

    float sum = 0.0f;
    // Eight lanes cover one block at a time. A full wave splits two blocks
    // and their halves to increase parallelism on the wider projections.
    for (int b = sub / 16; b < nb; b += Lanes == 8 ? 1 : 2) {
        const size_t bi = static_cast<size_t>(row) * nb + b;
        float dot = 0.0f;
        #pragma unroll
        for (int h = 0; h < (Lanes == 8 ? 2 : 1); ++h) {
            const int half = Lanes == 8 ? h : (sub / 8) % 2;
            const uint32_t lo0 = ql[bi * 32 + half * 16 + lane];
            const uint32_t lo1 = ql[bi * 32 + half * 16 + lane + 8];
            const uint32_t hi = qh[bi * 16 + half * 8 + lane];
            const auto* scales = sc + bi * 16 + half * 8 + lane / 4;
            const auto* xb = x4 + b * 64 + half * 32 + lane;
            const uint32_t low[] = {lo0, lo1, lo0 >> 4, lo1 >> 4};
            float partial[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t u6 = (low[q] & 0x0f0f0f0fu) | (((hi >> (2 * q)) & 0x03030303u) << 4);
                // Center each byte at zero without borrowing between bytes.
                const uint32_t qs = (u6 + 0x60606060u) ^ 0x80808080u;
                partial[q] = static_cast<float>(scales[2 * q]) * dot_i8x4_f4(qs, xb[8 * q]);
            }
            dot += (partial[0] + partial[1]) + (partial[2] + partial[3]);
        }
        sum = fmaf(dev_fp16_to_f32(d[bi]), dot, sum);
    }
    #pragma unroll
    for (int offset = Lanes / 2; offset > 0; offset /= 2) sum += __shfl_down(sum, offset, Lanes);
    if (sub == 0) y[row] = accum ? y[row] + sum * scale : sum * scale;
}

// Fast decode Q6_K GEMV: 8 lanes per 256-elem superblock (4 blocks/warp), 64-bit NT loads for ql/qh,
// cached uint64_t scale and fp16 d loads, and WPR warps cooperating per row via LDS.
__device__ __forceinline__ float q6_k_wpr8_warp_partial(const uint8_t* __restrict__ W, const float* __restrict__ xr,
                                                        int rows, int cols, int row, int w, int wpr, int lane) {
    typedef unsigned int v2u __attribute__((ext_vector_type(2)));
    const int nb = cols >> 8;
    const size_t total_nb = static_cast<size_t>(rows) * nb;
    const v2u*      ql2_all = reinterpret_cast<const v2u*>(W);
    const v2u*      qh2_all = reinterpret_cast<const v2u*>(W + total_nb * 128);
    const uint64_t* sc_all  = reinterpret_cast<const uint64_t*>(W + total_nb * 192);
    const uint16_t* d_all   = reinterpret_cast<const uint16_t*>(W + total_nb * 208);
    const float4*   x4      = reinterpret_cast<const float4*>(xr);

    const int blk_grp = lane >> 3;   // 0..3 (4 superblocks per warp)
    const int sub     = lane & 7;    // 0..7
    const int h       = sub >> 2;    // 0..1 (128-elem half)
    const int l8      = sub & 3;     // 0..3 (8 elems -> 2 uint32s)
    const int sc_sh   = (l8 >> 1) * 8;

    auto dot_u6 = [](uint32_t u6, float4 xv) -> float {
        const uint32_t qs = (u6 + 0x60606060u) ^ 0x80808080u;
        return dot_i8x4_f4(qs, xv);
    };

    float sum = 0.0f;
    for (int b = w * 4 + blk_grp; b < nb; b += wpr * 4) {
        const size_t bi = static_cast<size_t>(row) * nb + b;
        const v2u ql0 = __builtin_nontemporal_load(&ql2_all[bi * 16 + h * 8 + l8]);
        const v2u ql1 = __builtin_nontemporal_load(&ql2_all[bi * 16 + h * 8 + 4 + l8]);
        const v2u qhv = __builtin_nontemporal_load(&qh2_all[bi * 8 + h * 4 + l8]);
        const uint64_t scs = sc_all[bi * 2 + h] >> sc_sh;
        const uint16_t dv  = d_all[bi];

        const int x4_h = (b << 6) + (h << 5) + (l8 << 1);
        const float4 x0a = x4[x4_h + 0],  x0b = x4[x4_h + 1];
        const float4 x1a = x4[x4_h + 8],  x1b = x4[x4_h + 9];
        const float4 x2a = x4[x4_h + 16], x2b = x4[x4_h + 17];
        const float4 x3a = x4[x4_h + 24], x3b = x4[x4_h + 25];

        const float s0 = static_cast<float>(static_cast<int8_t>(scs & 0xFF));
        const float s2 = static_cast<float>(static_cast<int8_t>((scs >> 16) & 0xFF));
        const float s4 = static_cast<float>(static_cast<int8_t>((scs >> 32) & 0xFF));
        const float s6 = static_cast<float>(static_cast<int8_t>((scs >> 48) & 0xFF));
        const uint32_t m4 = 0x0F0F0F0Fu, m2 = 0x03030303u;
        const uint32_t u1a = (ql0.x & m4)        | ((qhv.x & m2) << 4);
        const uint32_t u2a = (ql1.x & m4)        | (((qhv.x >> 2) & m2) << 4);
        const uint32_t u3a = ((ql0.x >> 4) & m4) | (((qhv.x >> 4) & m2) << 4);
        const uint32_t u4a = ((ql1.x >> 4) & m4) | (((qhv.x >> 6) & m2) << 4);
        const uint32_t u1b = (ql0.y & m4)        | ((qhv.y & m2) << 4);
        const uint32_t u2b = (ql1.y & m4)        | (((qhv.y >> 2) & m2) << 4);
        const uint32_t u3b = ((ql0.y >> 4) & m4) | (((qhv.y >> 4) & m2) << 4);
        const uint32_t u4b = ((ql1.y >> 4) & m4) | (((qhv.y >> 6) & m2) << 4);

        const float t = fmaf(s0, dot_u6(u1a, x0a) + dot_u6(u1b, x0b),
                        fmaf(s2, dot_u6(u2a, x1a) + dot_u6(u2b, x1b),
                        fmaf(s4, dot_u6(u3a, x2a) + dot_u6(u3b, x2b),
                             s6 * (dot_u6(u4a, x3a) + dot_u6(u4b, x3b)))));
        sum = fmaf(dev_fp16_to_f32(dv), t, sum);
    }
    return warp_sum(sum);
}

template <int WPR, int RowsPerBlock>
__global__ void __launch_bounds__(WPR * RowsPerBlock * 32)
k_gemv_q6_k_wpr8(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                 int rows, int cols, float scale, bool accum, int group_rows) {
    __shared__ float smem[RowsPerBlock][WPR];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr = warp / WPR;
    const int w  = warp % WPR;
    const int row = blockIdx.x * RowsPerBlock + lr;

    float sum = 0.0f;
    if (row < rows) {
        const float* xr = group_rows ? (x + static_cast<size_t>(row / group_rows) * cols) : x;
        sum = q6_k_wpr8_warp_partial(W, xr, rows, cols, row, w, WPR, lane);
    }
    if (lane == 0) smem[lr][w] = sum;
    __syncthreads();
    if (w == 0 && lane == 0 && row < rows) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < WPR; ++i) tot += smem[lr][i];
        const float v = tot * scale;
        y[row] = accum ? (y[row] + v) : v;
    }
}

// One row per eight lanes, with aligned four-byte weight and float4 activation loads.
// Accumulate the scaled quant and minimum terms separately across each block.
template <bool Fused, bool NtLoads = false>
__global__ void __launch_bounds__(kKQuantThreads)
k_gemv_q5_k_dot8(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                 const float* __restrict__ x, float* __restrict__ y,
                 int rows, int cols, float scale, bool accum, float limit) {
    const int row = blockIdx.x * kKQuantRows + threadIdx.x / kKQuantRowLanes;
    const int lane = threadIdx.x % kKQuantRowLanes;
    if (row >= rows) return;
    const auto* x4 = reinterpret_cast<const float4*>(x);
    const int nb = cols / 256;
    const uint8_t* weights[] = {Wg, Wu};
    constexpr int projections = Fused ? 2 : 1;
    auto load_w32 = [](const uint8_t* p) -> uint32_t {
        if constexpr (NtLoads) return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p));
        return dev_load_u32(p);
    };
    float sum[projections] = {};
    for (int b = 0; b < nb; ++b) {
        const size_t offset = (static_cast<size_t>(row) * nb + b) * 176;
        uint32_t high[projections];
        float d[projections], dmin[projections], dot[projections] = {}, min_dot[projections] = {};
        #pragma unroll
        for (int p = 0; p < projections; ++p) {
            const auto* w = weights[p] + offset;
            const uint32_t dm = dev_load_u32(w);
            d[p] = dev_fp16_to_f32(dm & 0xffff);
            dmin[p] = dev_fp16_to_f32(dm >> 16);
            high[p] = load_w32(w + 16 + 4 * lane);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xlo = x4[b * 64 + 16 * j + lane];
            const float4 xhi = x4[b * 64 + 16 * j + lane + 8];
            const float sumlo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
            const float sumhi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
            #pragma unroll
            for (int p = 0; p < projections; ++p) {
                const auto* w = weights[p] + offset;
                const uint32_t lo = load_w32(w + 48 + 32 * j + 4 * lane);
                const uint32_t u0 = (lo & 0x0f0f0f0fu) | (((high[p] >> (2 * j)) & 0x01010101u) << 4);
                const uint32_t u1 = ((lo >> 4) & 0x0f0f0f0fu) | (((high[p] >> (2 * j + 1)) & 0x01010101u) << 4);
                uint8_t s0, s1, m0, m1;
                dev_get_scale_min_k4(2 * j, w + 4, s0, m0);
                dev_get_scale_min_k4(2 * j + 1, w + 4, s1, m1);
                dot[p] = fmaf(s1, dot_i8x4_f4(u1, xhi), fmaf(s0, dot_i8x4_f4(u0, xlo), dot[p]));
                min_dot[p] = fmaf(m1, sumhi, fmaf(m0, sumlo, min_dot[p]));
            }
        }
        #pragma unroll
        for (int p = 0; p < projections; ++p)
            sum[p] += fmaf(d[p], dot[p], -dmin[p] * min_dot[p]);
    }
    #pragma unroll
    for (int p = 0; p < projections; ++p) sum[p] = sum_kquant_row(sum[p]);
    if (lane == 0) {
        if constexpr (Fused) {
            const float g = fminf(sum[0], limit);
            const float u = fminf(fmaxf(sum[1], -limit), limit);
            y[row] = (g / (1.0f + expf(-g))) * u;
        } else {
            y[row] = accum ? y[row] + sum[0] * scale : sum[0] * scale;
        }
    }
}

// Q5_K GEMV: 2 rows/warp sharing x, 4 warps/block.
__global__ void __launch_bounds__(128)
k_gemv_q5_k_vec(const uint8_t* __restrict__ W, const float* __restrict__ x,
                float* __restrict__ y, int rows, int cols, float scale, bool accum,
                int group_rows, int group_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= rows) return;
    const bool has_r1 = (r0 + 1 < rows);

    const int nb = cols >> 8;
    const size_t row_bytes = static_cast<size_t>(nb) * 176;
    const uint8_t* w0 = W + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* w1 = has_r1 ? (w0 + row_bytes) : w0;
    const float* xr = (group_rows > 0) ? (x + static_cast<size_t>(r0 / group_rows) * group_stride) : x;

    float s0 = 0.0f, s1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = w0 + static_cast<size_t>(b) * 176;
        const uint8_t* b1 = w1 + static_cast<size_t>(b) * 176;
        const float* xb = xr + (b << 8);

        const float d0    = dev_fp16_to_f32(dev_load_u16(b0));
        const float dmin0 = dev_fp16_to_f32(dev_load_u16(b0 + 2));
        const uint8_t qhl0 = b0[16 + lane];

        const float d1    = has_r1 ? dev_fp16_to_f32(dev_load_u16(b1)) : 0.0f;
        const float dmin1 = has_r1 ? dev_fp16_to_f32(dev_load_u16(b1 + 2)) : 0.0f;
        const uint8_t qhl1 = has_r1 ? b1[16 + lane] : 0;

        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = xb[64 * j + lane];
            const float x1 = xb[64 * j + 32 + lane];
            {
                uint8_t sc, m;
                dev_get_scale_min_k4(is + 0, b0 + 4, sc, m);
                float dl1 = d0 * sc, ml1 = dmin0 * m;
                dev_get_scale_min_k4(is + 1, b0 + 4, sc, m);
                float dl2 = d0 * sc, ml2 = dmin0 * m;
                uint8_t qv = b0[48 + 32 * j + lane];
                float wt1 = dl1 * static_cast<float>((qv & 0x0F) + ((qhl0 & u1) ? 16 : 0)) - ml1;
                float wt2 = dl2 * static_cast<float>((qv >> 4)   + ((qhl0 & u2) ? 16 : 0)) - ml2;
                s0 = fmaf(wt1, x0, fmaf(wt2, x1, s0));
            }
            if (has_r1) {
                uint8_t sc, m;
                dev_get_scale_min_k4(is + 0, b1 + 4, sc, m);
                float dl1 = d1 * sc, ml1 = dmin1 * m;
                dev_get_scale_min_k4(is + 1, b1 + 4, sc, m);
                float dl2 = d1 * sc, ml2 = dmin1 * m;
                uint8_t qv = b1[48 + 32 * j + lane];
                float wt1 = dl1 * static_cast<float>((qv & 0x0F) + ((qhl1 & u1) ? 16 : 0)) - ml1;
                float wt2 = dl2 * static_cast<float>((qv >> 4)   + ((qhl1 & u2) ? 16 : 0)) - ml2;
                s1 = fmaf(wt1, x0, fmaf(wt2, x1, s1));
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    s0 = warp_sum(s0);
    if (has_r1) s1 = warp_sum(s1);
    if (lane == 0) {
        float v0 = s0 * scale;
        y[r0] = accum ? (y[r0] + v0) : v0;
        if (has_r1) {
            float v1 = s1 * scale;
            y[r0 + 1] = accum ? (y[r0 + 1] + v1) : v1;
        }
    }
}

// ============================================================================
// Multi-block mHC mix-split (parallel across all 24 rows + float4 loads!)
// ============================================================================

// Step 1: 25 blocks (block 0..23 compute dot(fn[m], h), block 24 computes sum(h^2)) -> mix_tmp[25]
__global__ void __launch_bounds__(256)
k_hc_mix_dots(const float* __restrict__ h, const float* __restrict__ fn,
              float* __restrict__ mix_tmp, int n_flat, int n_rows) {
    const int m = blockIdx.x;
    const int n4 = n_flat >> 2;
    const float4* h4 = reinterpret_cast<const float4*>(h);
    float acc = 0.0f;
    if (m < n_rows) {
        const float4* f4 = reinterpret_cast<const float4*>(fn + static_cast<size_t>(m) * n_flat);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 hv = h4[i];
            float4 fv = f4[i];
            acc = fmaf(hv.x, fv.x, fmaf(hv.y, fv.y, fmaf(hv.z, fv.z, fmaf(hv.w, fv.w, acc))));
        }
    } else {
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 hv = h4[i];
            acc = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, acc))));
        }
    }
    acc = block_sum_256(acc);
    if (threadIdx.x == 0) mix_tmp[m] = acc;
}

// Step 2: 1 thread performs Sinkhorn-Knopp in __shared__ memory (zero VRAM scratch spill!)
__global__ void __launch_bounds__(32)
k_hc_sinkhorn(const float* __restrict__ mix_tmp,
              const float* __restrict__ scale, const float* __restrict__ base,
              float* __restrict__ out_pre, float* __restrict__ out_post,
              float* __restrict__ out_comb,
              int hc_mult, int n_flat, int sinkhorn_iters,
              float rms_eps, float hc_eps) {
    if (threadIdx.x != 0) return;
    __shared__ float C[4][4];
    constexpr int H = 4;
    const int n_rows = (2 + H) * H;
    const float inv_rms = rsqrtf(mix_tmp[n_rows] / static_cast<float>(n_flat) + rms_eps);
    const float s0 = scale[0], s1 = scale[1], s2 = scale[2];

    #pragma unroll
    for (int s = 0; s < H; ++s) {
        float v_pre  = (mix_tmp[s] * inv_rms) * s0 + base[s];
        float v_post = (mix_tmp[H + s] * inv_rms) * s1 + base[H + s];
        out_pre[s]  = 1.0f / (1.0f + expf(-v_pre)) + hc_eps;
        out_post[s] = 2.0f / (1.0f + expf(-v_post));
    }
    #pragma unroll
    for (int j = 0; j < H; ++j) {
        float mx = -FLT_MAX;
        #pragma unroll
        for (int k = 0; k < H; ++k) {
            int idx = 2 * H + j * H + k;
            float v = (mix_tmp[idx] * inv_rms) * s2 + base[idx];
            C[j][k] = v;
            if (v > mx) mx = v;
        }
        float rs = 0.0f;
        #pragma unroll
        for (int k = 0; k < H; ++k) {
            float e = expf(C[j][k] - mx);
            C[j][k] = e;
            rs += e;
        }
        float inv_rs = 1.0f / rs;
        #pragma unroll
        for (int k = 0; k < H; ++k) C[j][k] = C[j][k] * inv_rs + hc_eps;
    }
    #pragma unroll
    for (int k = 0; k < H; ++k) {
        float cs = hc_eps + C[0][k] + C[1][k] + C[2][k] + C[3][k];
        float inv_cs = 1.0f / cs;
        #pragma unroll
        for (int j = 0; j < H; ++j) C[j][k] *= inv_cs;
    }
    for (int it = 1; it < sinkhorn_iters; ++it) {
        #pragma unroll
        for (int j = 0; j < H; ++j) {
            float rs = hc_eps + C[j][0] + C[j][1] + C[j][2] + C[j][3];
            float inv_rs = 1.0f / rs;
            #pragma unroll
            for (int k = 0; k < H; ++k) C[j][k] *= inv_rs;
        }
        #pragma unroll
        for (int k = 0; k < H; ++k) {
            float cs = hc_eps + C[0][k] + C[1][k] + C[2][k] + C[3][k];
            float inv_cs = 1.0f / cs;
            #pragma unroll
            for (int j = 0; j < H; ++j) C[j][k] *= inv_cs;
        }
    }
    #pragma unroll
    for (int j = 0; j < H; ++j) {
        #pragma unroll
        for (int k = 0; k < H; ++k) {
            out_comb[j * H + k] = C[j][k];
        }
    }
}

__global__ void __launch_bounds__(256)
k_hc_pre_rmsnorm(const float* __restrict__ h, const float* __restrict__ pre,
                 const float* __restrict__ norm_w, float* __restrict__ out_x,
                 int hc_mult, int hidden, float rms_eps) {
    float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
    float sq = 0.0f;
    for (int e = threadIdx.x; e < hidden; e += blockDim.x) {
        float v = p0 * h[e] + p1 * h[hidden + e] + p2 * h[2 * hidden + e] + p3 * h[3 * hidden + e];
        out_x[e] = v;
        sq += v * v;
    }
    sq = block_sum_256(sq);
    float inv_rms = rsqrtf(sq / static_cast<float>(hidden) + rms_eps);
    for (int e = threadIdx.x; e < hidden; e += blockDim.x) {
        out_x[e] = out_x[e] * inv_rms * norm_w[e];
    }
}

__global__ void __launch_bounds__(256)
k_hc_post_update(const float* h_in, const float* __restrict__ y,
                 const float* __restrict__ post, const float* __restrict__ comb,
                 float* h_out, int hc_mult, int hidden,
                 size_t h_stride = 0, size_t y_stride = 0, size_t pc_stride = 0, size_t comb_stride = 0) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= hidden) return;
    h_in += blockIdx.y * h_stride;
    h_out += blockIdx.y * h_stride;
    y += blockIdx.y * y_stride;
    post += blockIdx.y * pc_stride;
    comb += blockIdx.y * comb_stride;
    float h0 = h_in[e];
    float h1 = h_in[hidden + e];
    float h2 = h_in[2 * hidden + e];
    float h3 = h_in[3 * hidden + e];
    float ye = y[e];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float v = post[k] * ye
                + comb[0 * 4 + k] * h0
                + comb[1 * 4 + k] * h1
                + comb[2 * 4 + k] * h2
                + comb[3 * 4 + k] * h3;
        h_out[k * hidden + e] = v;
    }
}

// ============================================================================
// RMSNorm, Interleaved RoPE + Microscale Rounding, Compressor, Engram
// ============================================================================

__global__ void __launch_bounds__(256)
k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
          float* __restrict__ out, int dim, float eps, size_t x_stride = 0, size_t out_stride = 0) {
    x += blockIdx.y * x_stride;
    out += blockIdx.y * out_stride;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x[i];
        sq += v * v;
    }
    sq = block_sum_256(sq);
    float inv_rms = rsqrtf(sq / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

// One 256-thread block: interleaved RoPE on the last rope_dim dims of v[dim] + optional micro-scale rounding.
// With `packed` (quant_mode 2 / 3 only) the codes and scales of the rounded row are also written there in the
// packed NVFP4 / MXFP4 row layout (ckv_row_bytes / ik_row_bytes).
__device__ __forceinline__ void rope_and_quant_block(float* __restrict__ v, const float* __restrict__ freqs,
                                                     int dim, int rope_dim, int pos, bool inverse, int quant_mode,
                                                     uint8_t* __restrict__ packed = nullptr) {
    int r0 = dim - rope_dim;
    int half = rope_dim >> 1;
    if (threadIdx.x < half) {
        int i = threadIdx.x;
        float ang = static_cast<float>(pos) * freqs[i];
        float c = cosf(ang);
        float s = sinf(ang);
        float a = v[r0 + 2 * i];
        float b = v[r0 + 2 * i + 1];
        if (!inverse) {
            v[r0 + 2 * i]     = a * c - b * s;
            v[r0 + 2 * i + 1] = a * s + b * c;
        } else {
            v[r0 + 2 * i]     =  a * c + b * s;
            v[r0 + 2 * i + 1] = -a * s + b * c;
        }
    }
    __syncthreads();

    if (quant_mode == 1) {
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int n_groups = dim >> 5;
        for (int g = warp; g < n_groups; g += (blockDim.x >> 5)) {
            float val = v[(g << 5) + lane];
            float amax = warp_max(fabsf(val));
            amax = __shfl(amax, 0, 32);
            float s = exp2f(ceilf(log2f(fmaxf(amax, 1e-4f) / 448.0f)));
            float q = dev_e4m3_rn(fminf(fmaxf(val / s, -448.0f), 448.0f));
            v[(g << 5) + lane] = q * s;
        }
    } else if (quant_mode == 2) {
        int half_warp = threadIdx.x >> 4;
        int hlane = threadIdx.x & 15;
        int n_groups = dim >> 4;
        constexpr float kMinAmax = 6.0f / 512.0f;
        for (int g = half_warp; g < n_groups; g += (blockDim.x >> 4)) {
            float val = v[(g << 4) + hlane];
            float amax = fabsf(val);
            for (int off = 8; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, off, 16));
            }
            float s = dev_e4m3_rn(fmaxf(amax, kMinAmax) / 6.0f);
            float q = dev_e2m1_rn(fminf(fmaxf(val / s, -6.0f), 6.0f));
            v[(g << 4) + hlane] = q * s;
            if (packed) {
                const uint32_t c = dev_e2m1_code(q);
                const uint32_t odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(c), 1, 16));
                if (!(hlane & 1)) packed[((g << 4) + hlane) >> 1] = static_cast<uint8_t>(c | (odd << 4));
                if (hlane == 0) packed[(dim >> 1) + g] = static_cast<uint8_t>(dev_e4m3_code(s));
            }
        }
    } else if (quant_mode == 3) {
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int n_groups = dim >> 5;
        constexpr float kMinAmax = 6.0f * 1.17549435e-38f;
        for (int g = warp; g < n_groups; g += (blockDim.x >> 5)) {
            float val = v[(g << 5) + lane];
            float amax = warp_max(fabsf(val));
            amax = __shfl(amax, 0, 32);
            float s = exp2f(ceilf(log2f(fmaxf(amax, kMinAmax) / 6.0f)));
            float q = dev_e2m1_rn(fminf(fmaxf(val / s, -6.0f), 6.0f));
            v[(g << 5) + lane] = q * s;
            if (packed) {
                const uint32_t c = dev_e2m1_code(q);
                const uint32_t odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(c), 1, 32));
                if (!(lane & 1)) packed[((g << 5) + lane) >> 1] = static_cast<uint8_t>(c | (odd << 4));
                if (lane == 0) reinterpret_cast<float*>(packed + (dim >> 1))[g] = s;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_rope_and_quant(float* __restrict__ x, const float* __restrict__ freqs,
                 int dim, int rope_dim, int pos, bool inverse, int quant_mode,
                 size_t row_stride = 0, int pos_step = 0) {
    rope_and_quant_block(x + blockIdx.y * row_stride + static_cast<size_t>(blockIdx.x) * dim, freqs, dim, rope_dim,
                         pos + static_cast<int>(blockIdx.y) * pos_step, inverse, quant_mode);
}

// Row blockIdx.x of src (position pos + blockIdx.x * pos_step): forward RoPE + quant_mode 2 (NVFP4) or 3 (MXFP4)
// rounding with rope_and_quant_block's arithmetic on an LDS copy, stored as a packed row at dst + blockIdx.x *
// dst_stride. src is not modified. dim <= kPackMaxDim.
constexpr int kPackMaxDim = 512;
__global__ void __launch_bounds__(256)
k_rope_quant_pack(const float* __restrict__ src, size_t src_stride, uint8_t* __restrict__ dst, size_t dst_stride,
                  const float* __restrict__ freqs, int dim, int rope_dim, int pos, int pos_step, int quant_mode) {
    __shared__ float v[kPackMaxDim];
    const float* row = src + static_cast<size_t>(blockIdx.x) * src_stride;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) v[i] = row[i];
    __syncthreads();
    rope_and_quant_block(v, freqs, dim, rope_dim, pos + static_cast<int>(blockIdx.x) * pos_step, /*inverse=*/false,
                         quant_mode, dst + static_cast<size_t>(blockIdx.x) * dst_stride);
}

// One 256-thread block RMSNorm (same arithmetic as k_rmsnorm; out may alias x).
__device__ __forceinline__ void rmsnorm_block(const float* x, const float* __restrict__ w, float* out,
                                              int dim, float eps) {
    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x[i];
        sq += v * v;
    }
    sq = block_sum_256(sq);
    float inv_rms = rsqrtf(sq / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

// Two GEMVs (Q8_0 or Q6_K, same type) on the same x (A: rows_a, B: rows_b; 8 * RPW rows per block) in one
// launch; the last block to finish then applies
//   ya = RMSNorm(ya) * wa_norm                     (in place, e.g. q_a_norm)
//   yb_out = MXFP8(RoPE(RMSNorm(yb) * wb_norm))    (e.g. kv_a_norm -> RoPE -> window cache slot)
// with the same arithmetic as gpu_rmsnorm + gpu_rope_and_quant.
template <GgmlType kType>
__global__ void __launch_bounds__(256)
k_gemv_dual_norm(const uint8_t* __restrict__ Wa, int rows_a, float* ya, const float* __restrict__ wa_norm,
                      const uint8_t* __restrict__ Wb, int rows_b, float* yb, const float* __restrict__ wb_norm,
                      float* yb_out, const float* __restrict__ freqs, int rope_dim, int pos,
                      const float* __restrict__ x, int cols, float eps, unsigned int* __restrict__ counter,
                      const DecodeState* state) {
    // rows per warp as in gpu_gemv for these shapes: Q8_0 2, Q6_K (rows < 2048) 1
    constexpr int RPW = (kType == GgmlType::Q8_0) ? 2 : 1;
    __shared__ int is_last;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blocks_a = rows_a / (8 * RPW);
    const bool in_a = static_cast<int>(blockIdx.x) < blocks_a;
    const uint8_t* W = in_a ? Wa : Wb;
    const int rows = in_a ? rows_a : rows_b;
    float* y = in_a ? ya : yb;
    const int r0 = ((in_a ? blockIdx.x : blockIdx.x - blocks_a) * 8 + warp) * RPW;
    if (r0 < rows) {
        float sum[RPW];
        if constexpr (kType == GgmlType::Q8_0) q8_0_planar_rows<RPW>(W, x, rows, cols, r0, lane, sum);
        else q6_k_planar_rows<RPW>(W, x, rows, cols, r0, lane, sum);
        #pragma unroll
        for (int k = 0; k < RPW; ++k)
            if (lane == 0 && r0 + k < rows) y[r0 + k] = sum[k] * 1.0f;
    }
    if (!last_workgroup(counter, is_last)) return;
    float* yb_out_eff = state ? yb_out + static_cast<size_t>(state->win_slot) * rows_b : yb_out;
    const int pos_eff = state ? state->pos : pos;
    rmsnorm_block(ya, wa_norm, ya, rows_a, eps);
    __syncthreads();
    rmsnorm_block(yb, wb_norm, yb_out_eff, rows_b, eps);
    __syncthreads();
    rope_and_quant_block(yb_out_eff, freqs, rows_b, rope_dim, pos_eff, /*inverse=*/false, /*quant_mode=*/1);
    if (threadIdx.x == 0) reset_workgroup_ticket(counter);
}

// Fast decode dual-norm: 2 warps/row, 4 rows per 256-thread block (448 blocks = 7x64 CUs for 1280+512).
template <GgmlType kType>
__global__ void __launch_bounds__(256)
k_gemv_dual_norm_wpr2(const uint8_t* __restrict__ Wa, int rows_a, float* ya, const float* __restrict__ wa_norm,
                      const uint8_t* __restrict__ Wb, int rows_b, float* yb, const float* __restrict__ wb_norm,
                      float* yb_out, const float* __restrict__ freqs, int rope_dim, int pos,
                      const float* __restrict__ x, int cols, float eps, unsigned int* __restrict__ counter,
                      const DecodeState* state) {
    __shared__ int is_last;
    __shared__ float smem[4][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr = warp >> 1;
    const int w  = warp & 1;
    const int blocks_a = rows_a / 4;
    const bool in_a = static_cast<int>(blockIdx.x) < blocks_a;
    const uint8_t* W = in_a ? Wa : Wb;
    const int rows = in_a ? rows_a : rows_b;
    float* y = in_a ? ya : yb;
    const int row = (in_a ? blockIdx.x : blockIdx.x - blocks_a) * 4 + lr;

    float sum = 0.0f;
    if (row < rows) {
        if constexpr (kType == GgmlType::Q8_0) {
            typedef unsigned int v4u __attribute__((ext_vector_type(4)));
            const int nb = cols >> 5;
            const size_t total_qs = static_cast<size_t>(rows) * cols;
            const v4u* qs_all = reinterpret_cast<const v4u*>(W);
            const uint16_t* d_all = reinterpret_cast<const uint16_t*>(W + total_qs);
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const int cols16 = cols >> 4;
            const int blk_in_iter = lane >> 1;
            const int half_in_blk = lane & 1;
            for (int b_base = w * 16; b_base < nb; b_base += 32) {
                const int b = b_base + blk_in_iter;
                if (b >= nb) break;
                const int u4_idx = (b << 1) + half_in_blk;
                const v4u q = __builtin_nontemporal_load(&qs_all[static_cast<size_t>(row) * cols16 + u4_idx]);
                const uint16_t dv = d_all[static_cast<size_t>(row) * nb + b];
                const int x4_base = u4_idx << 2;
                const float4 xv0 = x4[x4_base + 0];
                const float4 xv1 = x4[x4_base + 1];
                const float4 xv2 = x4[x4_base + 2];
                const float4 xv3 = x4[x4_base + 3];
                const float acc = dot_i8x4_f4(q.x, xv0) + dot_i8x4_f4(q.y, xv1)
                                + dot_i8x4_f4(q.z, xv2) + dot_i8x4_f4(q.w, xv3);
                sum = fmaf(dev_fp16_to_f32(dv), acc, sum);
            }
            sum = warp_sum(sum);
        } else {
            sum = q6_k_wpr8_warp_partial(W, x, rows, cols, row, w, 2, lane);
        }
    }
    if (lane == 0) smem[lr][w] = sum;
    __syncthreads();
    if (w == 0 && lane == 0 && row < rows) y[row] = smem[lr][0] + smem[lr][1];

    if (!last_workgroup(counter, is_last)) return;
    float* yb_out_eff = state ? yb_out + static_cast<size_t>(state->win_slot) * rows_b : yb_out;
    const int pos_eff = state ? state->pos : pos;
    rmsnorm_block(ya, wa_norm, ya, rows_a, eps);
    __syncthreads();
    rmsnorm_block(yb, wb_norm, yb_out_eff, rows_b, eps);
    __syncthreads();
    rope_and_quant_block(yb_out_eff, freqs, rows_b, rope_dim, pos_eff, /*inverse=*/false, /*quant_mode=*/1);
    if (threadIdx.x == 0) reset_workgroup_ticket(counter);
}

// One 256-thread block pools one (even, odd) compressor pair and RMS-normalizes it. Shared by the
// single-group and row-batched kernels so both produce bit-identical latents.
__device__ __forceinline__ void compressor_pool_norm_block(const float* __restrict__ ck0,
                                                           const float* __restrict__ ck1,
                                                           const float* __restrict__ cg0,
                                                           const float* __restrict__ cg1,
                                                           const float* __restrict__ norm_w,
                                                           float* __restrict__ out_latent, int dim, float eps) {
    float sq = 0.0f;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) {
        float g0 = cg0[e], g1 = cg1[e];
        float m = fmaxf(g0, g1);
        float w0 = expf(g0 - m);
        float w1 = expf(g1 - m);
        float v = (ck0[e] * w0 + ck1[e] * w1) / (w0 + w1);
        out_latent[e] = v;
        sq += v * v;
    }
    sq = block_sum_256(sq);
    float inv_rms = rsqrtf(sq / static_cast<float>(dim) + eps);
    for (int e = threadIdx.x; e < dim; e += blockDim.x) {
        out_latent[e] = out_latent[e] * inv_rms * norm_w[e];
    }
}

__global__ void __launch_bounds__(256)
k_compressor_pool_norm(const float* __restrict__ ck0, const float* __restrict__ ck1,
                       const float* __restrict__ cg0, const float* __restrict__ cg1,
                       const float* __restrict__ norm_w, float* __restrict__ out_latent,
                       int dim, float eps) {
    compressor_pool_norm_block(ck0, ck1, cg0, cg1, norm_w, out_latent, dim, eps);
}

// Row-batched ratio-2 pooling: block g pools chunk-relative rows (t - 1, t), t = (first_group + g + 1) * 2 - 1
// - chunk_base, into latent row g; t == 0 takes the even row from prev_key / prev_gate (previous chunk).
__global__ void __launch_bounds__(256)
k_compressor_pool_norm_rows(const float* __restrict__ key, const float* __restrict__ gate,
                            const float* __restrict__ prev_key, const float* __restrict__ prev_gate,
                            const float* __restrict__ norm_w, float* __restrict__ latent,
                            int first_group, int chunk_base, int dim, float eps) {
    const int g = static_cast<int>(blockIdx.x);
    const int t = (first_group + g + 1) * 2 - 1 - chunk_base;
    const size_t d = static_cast<size_t>(dim);
    const float* ck1 = key + static_cast<size_t>(t) * d;
    const float* cg1 = gate + static_cast<size_t>(t) * d;
    const float* ck0 = t ? ck1 - d : prev_key;
    const float* cg0 = t ? cg1 - d : prev_gate;
    compressor_pool_norm_block(ck0, ck1, cg0, cg1, norm_w, latent + static_cast<size_t>(g) * d, dim, eps);
}

__global__ void __launch_bounds__(256)
k_engram_gate_add(float* __restrict__ h, const float* __restrict__ kv,
                  const float* __restrict__ gate_w, int hc_mult, int hidden, float eps,
                  size_t h_stride = 0, size_t kv_stride = 0) {
    h += blockIdx.y * h_stride;
    kv += blockIdx.y * kv_stride;
    const int k = blockIdx.x;
    float* hk = h + static_cast<size_t>(k) * hidden;
    const float* key = kv + static_cast<size_t>(k) * hidden;
    const float* val = kv + static_cast<size_t>(hc_mult) * hidden;
    const float* wk  = gate_w + static_cast<size_t>(k) * hidden;

    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int e = threadIdx.x; e < hidden; e += blockDim.x) {
        float hv = hk[e];
        float kv_ = key[e];
        sh += hv * hv;
        sk += kv_ * kv_;
        sd += hv * wk[e] * kv_;
    }
    sh = block_sum_256(sh);
    sk = block_sum_256(sk);
    sd = block_sum_256(sd);
    float rstd = rsqrtf(sh / static_cast<float>(hidden) + eps) *
                 rsqrtf(sk / static_cast<float>(hidden) + eps);
    float dot = sd * rstd * rsqrtf(static_cast<float>(hidden));
    float sq = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    float gate = 1.0f / (1.0f + expf(-sq));
    for (int e = threadIdx.x; e < hidden; e += blockDim.x) {
        hk[e] += gate * val[e];
    }
}

// ============================================================================
// Lightning Indexer & Sparse + Window + Sink Attention
// ============================================================================

// Scored entries of a row that sees n compressed keys: all n, or, with more than k_blk blocks and a candidate
// list, only the keys of its k_blk candidate blocks. The list is ascending and always holds the latest block, so
// only its last block can be partial and entries [0, count) are ascending valid key positions.
__device__ __forceinline__ int indexer_eval_count(int n, const int32_t* blocks, int k_blk, int bsz) {
    if (!blocks) return n;
    const int nb = (n + bsz - 1) / bsz;
    return nb <= k_blk ? n : n - (nb - k_blk) * bsz;
}

// Key position of scored entry i. n_eval == n means every key is scored (no candidate list for this row).
__device__ __forceinline__ int indexer_position(int i, int n, int n_eval, const int32_t* blocks, int bsz) {
    return n_eval == n ? i : blocks[i / bsz] * bsz + i % bsz;
}

// One 256-thread block: sum_h ReLU(<iq[h], ik>) * iw[h] for one packed key (any head count and dim).
__device__ __forceinline__ float indexer_score_block(const float* __restrict__ iq, const float* __restrict__ iw,
                                                     const uint8_t* __restrict__ ik, int n_heads, int head_dim) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float local_sum = 0.0f;
    for (int h = warp; h < n_heads; h += 8) {
        const float* iqh = iq + static_cast<size_t>(h) * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot += iqh[d] * ik_load1(ik, head_dim, d);
        }
        dot = warp_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            local_sum += dot * iw[h];
        }
    }
    return block_sum_256(local_sum);
}

// Reference scorer, one key per block: row blockIdx.y scores its entry blockIdx.x (indexer_position).
__global__ void __launch_bounds__(256)
k_indexer_score_rows(const float* __restrict__ iq, size_t iq_stride, const float* __restrict__ iw,
                     size_t iw_stride, const uint8_t* __restrict__ ik_cache, int pos0, int ratio, int n_heads,
                     int head_dim, const int32_t* __restrict__ blocks, size_t blocks_stride, int k_blk, int bsz,
                     float* __restrict__ scores, size_t score_stride, int32_t* __restrict__ positions) {
    const int r = blockIdx.y;
    const int i = blockIdx.x;
    const int n = (pos0 + r + 1) / ratio;
    const int32_t* cand = blocks ? blocks + r * blocks_stride : nullptr;
    const int n_eval = indexer_eval_count(n, cand, k_blk, bsz);
    if (i >= n_eval) return;
    const int pos = indexer_position(i, n, n_eval, cand, bsz);
    float total = indexer_score_block(iq + r * iq_stride, iw + r * iw_stride,
                                      ik_cache + static_cast<size_t>(pos) * ik_row_bytes(head_dim), n_heads, head_dim);
    if (threadIdx.x == 0) {
        scores[r * score_stride + i] = total;
        if (positions) positions[r * score_stride + i] = pos;
    }
}

// Same scores, bit for bit, for 32 heads of 128 dims: each block scores `tile` consecutive entries of row
// blockIdx.y, one key per wave at a time. The query row is read once per block into LDS and each lane keeps its
// four dims of every head in registers, so a key only costs its own 80 packed bytes.
// FP32 order of indexer_score_block: lane l sums dims l, l + 32, l + 64, l + 96; the lanes are added at distance
// 16, 8, 4, 2, 1; heads w, w + 8, w + 16, w + 24 are accumulated in that order; those 8 sums are added at distance
// 4, 2, 1. The lane sums of all heads are folded together: each distance halves the heads a lane holds, so 31
// shuffles leave the dot product of head l in lane l (every lane of a full pairwise sum gets the same value).
__global__ void __launch_bounds__(256)
k_indexer_score_tiles(const float* __restrict__ iq, size_t iq_stride, const float* __restrict__ iw,
                      size_t iw_stride, const uint8_t* __restrict__ ik_cache, int pos0, int ratio, int tile,
                      const int32_t* __restrict__ blocks, size_t blocks_stride, int k_blk, int bsz,
                      float* __restrict__ scores, size_t score_stride, int32_t* __restrict__ positions) {
    constexpr int kHeads = 32, kDim = 128, kParts = kDim / 32;
    __shared__ float s_q[kHeads * kDim];
    const int r = blockIdx.y;
    const int n = (pos0 + r + 1) / ratio;
    const int32_t* cand = blocks ? blocks + r * blocks_stride : nullptr;
    const int n_eval = indexer_eval_count(n, cand, k_blk, bsz);
    const int first = static_cast<int>(blockIdx.x) * tile;
    if (first >= n_eval) return;
    const int end = min(first + tile, n_eval);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;

    const float* q_row = iq + r * iq_stride;
    for (int i = threadIdx.x; i < kHeads * kDim; i += 256) s_q[i] = q_row[i];
    __syncthreads();
    float q[kHeads][kParts];
    #pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        #pragma unroll
        for (int s = 0; s < kParts; ++s) q[h][s] = s_q[h * kDim + 32 * s + lane];
    }
    const float w = iw[r * iw_stride + lane];

    for (int i = first + wave; i < end; i += 8) {
        const int pos = indexer_position(i, n, n_eval, cand, bsz);
        const uint8_t* key = ik_cache + static_cast<size_t>(pos) * ik_row_bytes(kDim);
        const float4 group = *reinterpret_cast<const float4*>(key + kDim / 2);  // the row's four FP32 scales
        const float ks[kParts] = {group.x, group.y, group.z, group.w};
        float k[kParts];
        #pragma unroll
        for (int s = 0; s < kParts; ++s)
            k[s] = dev_e2m1_value(static_cast<uint32_t>(key[16 * s + (lane >> 1)]) >> ((lane & 1) * 4)) * ks[s];

        float p[kHeads];
        #pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int s = 0; s < kParts; ++s) dot += q[h][s] * k[s];
            p[h] = dot;
        }
        #pragma unroll
        for (int half = kHeads / 2; half > 0; half >>= 1) {
            const bool upper = (lane & half) != 0;
            #pragma unroll
            for (int h = 0; h < half; ++h) {
                const float keep = upper ? p[h + half] : p[h];
                const float send = upper ? p[h] : p[h + half];
                p[h] = keep + __shfl_xor(send, half, 32);
            }
        }
        const float dot = p[0];  // head `lane`

        float acc = 0.0f;
        if (lane < 8 && dot > 0.0f) acc += dot * w;
        #pragma unroll
        for (int g = 1; g < kHeads / 8; ++g) {
            const float in = __shfl_up(acc, 8, 32);
            if ((lane >> 3) == g) {
                acc = in;
                if (dot > 0.0f) acc += dot * w;
            }
        }
        // Lanes 24..31 hold the sums of heads congruent to 0..7 mod 8.
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
        if (lane == 24) {
            scores[r * score_stride + i] = acc;
            if (positions) positions[r * score_stride + i] = pos;
        }
    }
}

constexpr int kIndexerCandChunk = 2048;  // entries per block of k_indexer_score_cand_wmma

// Shared helpers of the RDNA4 WMMA kernels below.
namespace attn_wmma {
using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));
using u16x8 = uint16_t __attribute__((ext_vector_type(8)));
constexpr int kD = 512, kRope = 64, kWaves = 4, kDims = kD / kWaves, kKeys = 16, kPad = 8;

__device__ __forceinline__ uint16_t bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ void split(const float (&v)[8], bf16x8& hi, bf16x8& lo) {
    u16x8 h, l;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = bf16_rne(v[i]);
        l[i] = bf16_rne(v[i] - __uint_as_float(static_cast<uint32_t>(h[i]) << 16));
    }
    memcpy(&hi, &h, sizeof(hi));
    memcpy(&lo, &l, sizeof(lo));
}

__device__ __forceinline__ f32x8 mma(bf16x8 a, bf16x8 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
} // namespace attn_wmma

// WMMA version of k_indexer_score_rows for head_dim 128 and 16 or 32 heads: one wave per query row (8 per
// block), 64-key tiles staged in LDS as BF16. q and the key rows are MXFP4 values (exact in BF16), so the
// products are exact and only the FP32 summation order differs from k_indexer_score_rows.
template <int kHeadTiles>
__global__ void __launch_bounds__(256)
k_indexer_score_rows_wmma(const float* __restrict__ iq, size_t iq_stride, const float* __restrict__ iw,
                          size_t iw_stride, const uint8_t* __restrict__ ik_cache, int rows, int pos0, int ratio,
                          float* __restrict__ scores, size_t score_stride) {
    using namespace attn_wmma;
    constexpr int kDim = 128, kTile = 64, kRowPad = 8;
    __shared__ __align__(16) uint16_t keys[kTile][kDim + kRowPad];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int r = blockIdx.x * 8 + wave;
    const int last = min(rows, blockIdx.x * 8 + 8) - 1;
    const int n_block = (pos0 + last + 1) / ratio;
    const int n = r < rows ? (pos0 + r + 1) / ratio : 0;
    // B operands: head 16 ht + col, dims 16 s + 8 half + [0, 8).
    bf16x8 qf[kHeadTiles][kDim / 16];
    float w[kHeadTiles];
    #pragma unroll
    for (int ht = 0; ht < kHeadTiles; ++ht) {
        const int h = 16 * ht + col;
        const float* qh = iq + static_cast<size_t>(r < rows ? r : 0) * iq_stride + static_cast<size_t>(h) * kDim;
        w[ht] = iw[static_cast<size_t>(r < rows ? r : 0) * iw_stride + h];
        #pragma unroll
        for (int s = 0; s < kDim / 16; ++s) {
            const float4 a = *reinterpret_cast<const float4*>(qh + 16 * s + 8 * half);
            const float4 b = *reinterpret_cast<const float4*>(qh + 16 * s + 8 * half + 4);
            const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            u16x8 bits;
            #pragma unroll
            for (int e = 0; e < 8; ++e) bits[e] = bf16_rne(v[e]);
            memcpy(&qf[ht][s], &bits, sizeof(bits));
        }
    }
    for (int k0 = 0; k0 < n_block; k0 += kTile) {
        __syncthreads();
        #pragma unroll
        for (int i = threadIdx.x; i < kTile * kDim / 8; i += 256) {
            const int key = i / (kDim / 8), c8 = i % (kDim / 8);
            u16x8 bits = u16x8{};
            if (k0 + key < n_block) {
                float v[8];
                ik_load8(ik_cache + static_cast<size_t>(k0 + key) * ik_row_bytes(kDim), kDim, 8 * c8, v);
                #pragma unroll
                for (int e = 0; e < 8; ++e) bits[e] = bf16_rne(v[e]);
            }
            *reinterpret_cast<u16x8*>(&keys[key][8 * c8]) = bits;
        }
        __syncthreads();
        #pragma unroll
        for (int sub = 0; sub < kTile / 16; ++sub) {
            const int kb = k0 + 16 * sub;
            if (kb >= n) break;
            f32x8 d[kHeadTiles];
            #pragma unroll
            for (int ht = 0; ht < kHeadTiles; ++ht) d[ht] = f32x8{};
            #pragma unroll
            for (int s = 0; s < kDim / 16; ++s) {
                const u16x8 a = *reinterpret_cast<const u16x8*>(&keys[16 * sub + col][16 * s + 8 * half]);
                bf16x8 af;
                memcpy(&af, &a, sizeof(af));
                #pragma unroll
                for (int ht = 0; ht < kHeadTiles; ++ht) d[ht] = mma(af, qf[ht][s], d[ht]);
            }
            // d[ht][i]: key kb + 8 half + i, head 16 ht + col.
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = 0.0f;
                #pragma unroll
                for (int ht = 0; ht < kHeadTiles; ++ht) v += d[ht][i] > 0.0f ? d[ht][i] * w[ht] : 0.0f;
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) v += __shfl_xor(v, off, 32);
                const int key = kb + 8 * half + i;
                if (col == 0 && key < n) scores[static_cast<size_t>(r) * score_stride + key] = v;
            }
        }
    }
}

// k_indexer_score_rows_wmma for rows with candidate blocks: only the entries of indexer_position are scored, with
// the same WMMA operands and summation order per key. The rows' keys differ, so a block serves one row (blockIdx.y)
// and entries [blockIdx.x * chunk, + chunk); each wave reads its 16-key tiles straight from the packed cache.
template <int kHeadTiles>
__global__ void __launch_bounds__(256)
k_indexer_score_cand_wmma(const float* __restrict__ iq, size_t iq_stride, const float* __restrict__ iw,
                          size_t iw_stride, const uint8_t* __restrict__ ik_cache, int pos0, int ratio,
                          const int32_t* __restrict__ blocks, size_t blocks_stride, int k_blk, int bsz,
                          float* __restrict__ scores, size_t score_stride) {
    using namespace attn_wmma;
    constexpr int kDim = 128;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int r = blockIdx.y;
    const int n = (pos0 + r + 1) / ratio;
    const int32_t* cand = blocks + r * blocks_stride;
    const int n_eval = indexer_eval_count(n, cand, k_blk, bsz);
    const int first = static_cast<int>(blockIdx.x) * kIndexerCandChunk;
    if (first >= n_eval) return;
    const int end = min(first + kIndexerCandChunk, n_eval);
    // B operands: head 16 ht + col, dims 16 s + 8 half + [0, 8).
    bf16x8 qf[kHeadTiles][kDim / 16];
    float w[kHeadTiles];
    #pragma unroll
    for (int ht = 0; ht < kHeadTiles; ++ht) {
        const int h = 16 * ht + col;
        const float* qh = iq + r * iq_stride + static_cast<size_t>(h) * kDim;
        w[ht] = iw[r * iw_stride + h];
        #pragma unroll
        for (int s = 0; s < kDim / 16; ++s) {
            const float4 a = *reinterpret_cast<const float4*>(qh + 16 * s + 8 * half);
            const float4 b = *reinterpret_cast<const float4*>(qh + 16 * s + 8 * half + 4);
            const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            u16x8 bits;
            #pragma unroll
            for (int e = 0; e < 8; ++e) bits[e] = bf16_rne(v[e]);
            memcpy(&qf[ht][s], &bits, sizeof(bits));
        }
    }
    for (int kb = first + 16 * wave; kb < end; kb += 128) {
        const uint8_t* key = nullptr;
        if (kb + col < end)
            key = ik_cache + static_cast<size_t>(indexer_position(kb + col, n, n_eval, cand, bsz)) * ik_row_bytes(kDim);
        f32x8 d[kHeadTiles];
        #pragma unroll
        for (int ht = 0; ht < kHeadTiles; ++ht) d[ht] = f32x8{};
        #pragma unroll
        for (int s = 0; s < kDim / 16; ++s) {
            u16x8 a = u16x8{};
            if (key) {
                float v[8];
                ik_load8(key, kDim, 16 * s + 8 * half, v);
                #pragma unroll
                for (int e = 0; e < 8; ++e) a[e] = bf16_rne(v[e]);
            }
            bf16x8 af;
            memcpy(&af, &a, sizeof(af));
            #pragma unroll
            for (int ht = 0; ht < kHeadTiles; ++ht) d[ht] = mma(af, qf[ht][s], d[ht]);
        }
        // d[ht][i]: entry kb + 8 half + i, head 16 ht + col.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = 0.0f;
            #pragma unroll
            for (int ht = 0; ht < kHeadTiles; ++ht) v += d[ht][i] > 0.0f ? d[ht][i] * w[ht] : 0.0f;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) v += __shfl_xor(v, off, 32);
            const int entry = kb + 8 * half + i;
            if (col == 0 && entry < end) scores[r * score_stride + entry] = v;
        }
    }
}

// Ordered key: larger score -> larger key (-0 and +0 compare equal, as on the host).
__device__ __forceinline__ uint32_t indexer_key(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Per row: n_comp <= topk -> iota(n_comp); otherwise the topk largest scores ordered by (score desc, position
// asc), the same result as the host nth_element + sort selection. With `blocks`, row entries are the candidate
// entries of indexer_position (ascending positions, so ties resolve the same way) and positions are written.
// Block selection (group > 1) writes the selected blocks in ascending order, as indexer_eval_count expects.
template <int kMaxK>
__global__ void __launch_bounds__(256)
k_indexer_topk_rows(const float* __restrict__ scores, size_t score_stride, int pos0, int ratio, int topk,
                    int32_t* __restrict__ out, size_t out_stride, int group,
                    const int32_t* __restrict__ blocks, size_t blocks_stride, int k_blk, int bsz) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t sel_key[kMaxK];
    __shared__ int32_t sel_pos[kMaxK];
    __shared__ uint32_t wave_count[8];
    __shared__ uint32_t s_prefix, s_need, s_count;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_all = ((pos0 + r + 1) / ratio + group - 1) / group;
    const int32_t* cand = blocks ? blocks + r * blocks_stride : nullptr;
    const int n = indexer_eval_count(n_all, cand, k_blk, bsz);
    int32_t* dst = out + r * out_stride;
    if (n <= topk) {
        for (int i = tid; i < n; i += 256) dst[i] = indexer_position(i, n_all, n, cand, bsz);
        return;
    }
    const float* row = scores + r * score_stride;
    // Radix select of the topk-th largest key, 8 bits per pass.
    uint32_t prefix = 0, mask = 0, need = static_cast<uint32_t>(topk);
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += 256) {
            const uint32_t key = indexer_key(row[i]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t above = 0;
            int b = 255;
            for (; b > 0 && above + hist[b] < need; --b) above += hist[b];
            s_prefix = prefix | (static_cast<uint32_t>(b) << shift);
            s_need = need - above;
        }
        __syncthreads();
        prefix = s_prefix;
        need = s_need;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix is the threshold key; keep every larger key and the `need` lowest positions equal to it.
    if (tid == 0) s_count = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 256) {
        const uint32_t key = indexer_key(row[i]);
        if (key > prefix) {
            const uint32_t slot = atomicAdd(&s_count, 1u);
            sel_key[slot] = key;
            sel_pos[slot] = i;
        }
    }
    __syncthreads();
    const uint32_t greater = s_count;
    const int lane = tid & 31, wave = tid >> 5;
    uint32_t taken = 0;
    for (int base = 0; base < n && taken < need; base += 256) {
        const int i = base + tid;
        const bool eq = i < n && indexer_key(row[i]) == prefix;
        const uint32_t bits = static_cast<uint32_t>(__ballot(eq));
        if (lane == 0) wave_count[wave] = __popc(bits);
        __syncthreads();
        uint32_t before = taken;
        for (int w = 0; w < wave; ++w) before += wave_count[w];
        before += __popc(bits & ((1u << lane) - 1u));
        if (eq && before < need) {
            sel_key[greater + before] = prefix;
            sel_pos[greater + before] = i;
        }
        for (int w = 0; w < 8; ++w) taken += wave_count[w];
        __syncthreads();
    }
    if (group > 1) {
        for (int i = tid; i < topk; i += 256) sel_key[i] = ~static_cast<uint32_t>(sel_pos[i]);
        __syncthreads();
    }
    // Bitonic sort (key desc, position asc); padding sorts last.
    for (int i = topk + tid; i < kMaxK; i += 256) {
        sel_key[i] = 0;
        sel_pos[i] = INT_MAX;
    }
    __syncthreads();
    for (int size = 2; size <= kMaxK; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < kMaxK / 2; i += 256) {
                const int a = 2 * i - (i & (stride - 1));
                const int b = a + stride;
                const bool desc = (a & size) == 0;
                const uint32_t ka = sel_key[a], kb = sel_key[b];
                const int32_t pa = sel_pos[a], pb = sel_pos[b];
                const bool b_first = kb > ka || (kb == ka && pb < pa);
                if (b_first == desc) {
                    sel_key[a] = kb;
                    sel_key[b] = ka;
                    sel_pos[a] = pb;
                    sel_pos[b] = pa;
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < topk; i += 256) dst[i] = indexer_position(sel_pos[i], n_all, n, cand, bsz);
}

// Per row: the max score of each block of `bsz` compressed keys; the latest block is pinned to +inf.
__global__ void __launch_bounds__(256)
k_indexer_block_max_rows(const float* __restrict__ scores, size_t score_stride, int pos0, int ratio, int bsz,
                         float* __restrict__ out, size_t out_stride) {
    const int r = blockIdx.x;
    const int n = (pos0 + r + 1) / ratio;
    const int nb = (n + bsz - 1) / bsz;
    const float* row = scores + r * score_stride;
    float* dst = out + r * out_stride;
    for (int b = threadIdx.x; b < nb; b += 256) {
        float mx = -INFINITY;
        const int end = min(n, (b + 1) * bsz);
        for (int j = b * bsz; j < end; ++j) mx = fmaxf(mx, row[j]);
        dst[b] = b == nb - 1 ? INFINITY : mx;
    }
}

__global__ void k_fill_iota(int32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i;
}

__global__ void __launch_bounds__(256)
k_sparse_window_attn(const float* __restrict__ q,
                     const float* __restrict__ win_ring, int win_start, int n_win, int win_cap,
                     const uint8_t* __restrict__ ckv_cache, const int32_t* __restrict__ topk_idx, int n_sel,
                     const float* __restrict__ attn_sink, float* __restrict__ out_o,
                     int head_dim) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const float* qh = q + static_cast<size_t>(h) * head_dim;
    const float q0 = qh[tid];
    const float q1 = qh[tid + 256];
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    float acc0 = 0.0f, acc1 = 0.0f;
    float m = -FLT_MAX;
    float Z = 0.0f;

    const int total = n_win + n_sel;
    for (int j = 0; j < total; ++j) {
        float k0, k1;
        if (j < n_win) {
            const float* krow = win_ring + static_cast<size_t>((win_start + j) % win_cap) * head_dim;
            k0 = krow[tid];
            k1 = krow[tid + 256];
        } else {
            const uint8_t* krow = ckv_cache + static_cast<size_t>(topk_idx[j - n_win]) * ckv_row_bytes(head_dim);
            k0 = ckv_load1(krow, head_dim, tid);
            k1 = ckv_load1(krow, head_dim, tid + 256);
        }
        float s = block_sum_256(q0 * k0 + q1 * k1) * inv_sqrt_d;

        float m_new = fmaxf(m, s);
        float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        float w = expf(s - m_new);
        acc0 = acc0 * alpha + w * k0;
        acc1 = acc1 * alpha + w * k1;
        Z = Z * alpha + w;
        m = m_new;
    }

    float sink = attn_sink[h];
    if (sink > m) {
        float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - sink);
        acc0 *= alpha;
        acc1 *= alpha;
        Z = Z * alpha + 1.0f;
    } else {
        Z += expf(sink - m);
    }

    float inv_Z = 1.0f / Z;
    float* oh = out_o + static_cast<size_t>(h) * head_dim;
    oh[tid]       = acc0 * inv_Z;
    oh[tid + 256] = acc1 * inv_Z;
}


// Warp-parallel sparse+window+sink attention for head_dim == 512 (one block per head).
// Each of the 8 warps takes keys j = warp, warp+8, ... and keeps its own online-softmax state
// (each lane holds 16 of the 512 dims as 4 float4); the 8 states are merged at the end.
// The key row is also the value row (shared-KV attention).
// kRope = true: forward RoPE of q is applied on load (last 64 dims) and the output gets inverse RoPE +
// MXFP8 rounding, with the same arithmetic as k_rope_and_quant (q is not modified in memory).
template <bool kRope, bool kPrefill = false>
__global__ void __launch_bounds__(256)
k_sparse_window_attn_w8(const float* __restrict__ q,
                        const float* __restrict__ win_ring, int win_start, int n_win, int win_cap,
                        const uint8_t* __restrict__ ckv_cache, const int32_t* __restrict__ topk_idx, int n_sel,
                        const float* __restrict__ attn_sink, float* __restrict__ out_o,
                        const float* __restrict__ freqs, int pos, int topk_stride = 0,
                        const int* selected = nullptr, const DecodeState* state = nullptr) {
    constexpr int D = 512;
    constexpr int kRopeDim = 64;
    __shared__ float4 s_acc[8][D / 4];
    __shared__ float s_m[8], s_z[8];
    const int h = blockIdx.x;
    if constexpr (kPrefill) {
        const int token = blockIdx.y;
        pos += token;
        n_win = min(win_cap, win_start + token + 1);
        win_ring += static_cast<size_t>(win_start + token + 1 - n_win) * D;
        win_start = 0;
        win_cap = n_win;
        topk_idx += static_cast<size_t>(token) * topk_stride;
        n_sel = selected[token];
        const size_t offset = static_cast<size_t>(token) * gridDim.x * D;
        q += offset;
        out_o += offset;
    } else if constexpr (kRope) {
        if (state) {
            pos = state->pos;
            win_start = state->win_start;
            n_win = state->n_win;
            n_sel = state->n_sel;
        }
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float4* q4 = reinterpret_cast<const float4*>(q + static_cast<size_t>(h) * D);
    float4 qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = q4[lane + 32 * i];
    if (kRope && lane >= 16) {
        // qv[3] holds dims 4 * (96 + lane) .. +3 = pairs (2 * (lane - 16), +1) of the rope tail
        const int i0 = 2 * (lane - 16);
        float a = qv[3].x, b = qv[3].y;
        float ang = static_cast<float>(pos) * freqs[i0];
        float c = cosf(ang), sn = sinf(ang);
        qv[3].x = a * c - b * sn;
        qv[3].y = a * sn + b * c;
        a = qv[3].z; b = qv[3].w;
        ang = static_cast<float>(pos) * freqs[i0 + 1];
        c = cosf(ang); sn = sinf(ang);
        qv[3].z = a * c - b * sn;
        qv[3].w = a * sn + b * c;
    }
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));

    float4 acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    float m = -FLT_MAX, Z = 0.0f;
    const int total = n_win + n_sel;
    for (int j = warp; j < total; j += 8) {
        float4 kv[4];
        if (j < n_win) {
            const float4* k4 = reinterpret_cast<const float4*>(
                win_ring + static_cast<size_t>((win_start + j) % win_cap) * D);
            #pragma unroll
            for (int i = 0; i < 4; ++i) kv[i] = k4[lane + 32 * i];
        } else {
            const uint8_t* krow = ckv_cache + static_cast<size_t>(topk_idx[j - n_win]) * ckv_row_bytes(D);
            #pragma unroll
            for (int i = 0; i < 4; ++i) kv[i] = ckv_load4(krow, D, 4 * (lane + 32 * i));
        }
        float part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            part += qv[i].x * kv[i].x + qv[i].y * kv[i].y + qv[i].z * kv[i].z + qv[i].w * kv[i].w;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) part += __shfl_xor(part, o, 32);
        const float sc = part * inv_sqrt_d;
        const float m_new = fmaxf(m, sc);
        const float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        const float w = expf(sc - m_new);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i].x = acc[i].x * alpha + w * kv[i].x;
            acc[i].y = acc[i].y * alpha + w * kv[i].y;
            acc[i].z = acc[i].z * alpha + w * kv[i].z;
            acc[i].w = acc[i].w * alpha + w * kv[i].w;
        }
        Z = Z * alpha + w;
        m = m_new;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_acc[warp][lane + 32 * i] = acc[i];
    if (lane == 0) { s_m[warp] = m; s_z[warp] = Z; }
    __syncthreads();

    const float sink = attn_sink[h];
    float M = sink;
    #pragma unroll
    for (int w = 0; w < 8; ++w) M = fmaxf(M, s_m[w]);
    float scale[8];
    float Zt = expf(sink - M);
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        scale[w] = (s_m[w] == -FLT_MAX) ? 0.0f : expf(s_m[w] - M);
        Zt += s_z[w] * scale[w];
    }
    const float inv_Z = 1.0f / Zt;
    // 256 threads x 2 floats = 512 outputs
    const float* sa = reinterpret_cast<const float*>(&s_acc[0][0]);
    float* oh = out_o + static_cast<size_t>(h) * D;
    if (!kRope) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int e = threadIdx.x + 256 * r;
            float o = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) o += sa[w * D + e] * scale[w];
            oh[e] = o * inv_Z;
        }
        return;
    }
    __shared__ float s_o[D];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int e = threadIdx.x + 256 * r;
        float o = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) o += sa[w * D + e] * scale[w];
        s_o[e] = o * inv_Z;
    }
    __syncthreads();
    if (threadIdx.x < kRopeDim / 2) {
        const int i = threadIdx.x;
        const int r0 = D - kRopeDim;
        const float ang = static_cast<float>(pos) * freqs[i];
        const float c = cosf(ang), sn = sinf(ang);
        const float a = s_o[r0 + 2 * i], b = s_o[r0 + 2 * i + 1];
        s_o[r0 + 2 * i]     =  a * c + b * sn;
        s_o[r0 + 2 * i + 1] = -a * sn + b * c;
    }
    __syncthreads();
    // MXFP8 (E4M3, power-of-two scale per 32 values), as k_rope_and_quant quant_mode 1
    #pragma unroll
    for (int g = warp; g < D / 32; g += 8) {
        const float val = s_o[(g << 5) + lane];
        float amax = warp_max(fabsf(val));
        amax = __shfl(amax, 0, 32);
        const float sc = exp2f(ceilf(log2f(fmaxf(amax, 1e-4f) / 448.0f)));
        const float qq = dev_e4m3_rn(fminf(fmaxf(val / sc, -448.0f), 448.0f));
        oh[(g << 5) + lane] = qq * sc;
    }
}

// RDNA4 WMMA sparse+window+sink attention for large prefill (head_dim 512, rope tail 64), with the
// semantics of k_sparse_window_attn_w8<true, true>: forward RoPE of q on load, inverse RoPE + MXFP8 of the
// output. One block per (16-head group, token); wave w owns dims [128 w, 128 w + 128).
// Per tile of 16 keys, every wave computes S^T = K Q^T over its dims (partial sums), the 4 partials are
// added in a fixed order, and all waves run the same online softmax. The key rows (MXFP8 / NVFP4 values,
// exact in BF16) are also the values: each wave keeps its slice of the tile transposed in LDS as the B
// operand of O += P V. q and P are split into BF16 hi + lo terms (~16 significand bits), FP32 accumulation.
// Compressed rows are read from the packed NVFP4 cache. WinKV16 / CompKV16 (DSV41_WIN_PF_ATTN_KV16): the window /
// compressed rows are pre-staged BF16 bits (bf16_rne of the FP32 values, gpu_prefill_window_bf16 /
// gpu_ckv_unpack_bf16), loaded as 16 B per 8 dims without conversion; the WMMA operands, LDS transpose and accumulation order are unchanged (bitwise equal).

template <bool WinKV16, bool CompKV16>
__global__ void __launch_bounds__(128)
k_prefill_attn_wmma(const float* __restrict__ q, const void* __restrict__ window, int prefix, int win,
                    const void* __restrict__ ckv, const int32_t* __restrict__ topk, int topk_stride,
                    const int* __restrict__ selected, const float* __restrict__ sinks, float* __restrict__ out,
                    const float* __restrict__ freqs, int pos0, int heads) {
    using namespace attn_wmma;
    __shared__ __align__(16) uint16_t vt[kWaves][kDims][kKeys + kPad];
    __shared__ float sp[kWaves][32][9];
    const int token = blockIdx.y, h0 = blockIdx.x * 16;
    const int pos = pos0 + token;
    const int n_win = min(win, prefix + token + 1);
    const size_t w0 = static_cast<size_t>(prefix + token + 1 - n_win) * kD;
    const float* wrows = WinKV16 ? nullptr : static_cast<const float*>(window) + w0;
    const uint16_t* wrows16 = WinKV16 ? static_cast<const uint16_t*>(window) + w0 : nullptr;
    const uint8_t* ckv4 = CompKV16 ? nullptr : static_cast<const uint8_t*>(ckv);
    const uint16_t* ckv16 = CompKV16 ? static_cast<const uint16_t*>(ckv) : nullptr;
    const int32_t* sel = topk + static_cast<size_t>(token) * topk_stride;
    const int total = n_win + selected[token];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int d0 = wave * kDims;

    // B operand of S^T: head h0 + col, dims d0 + 16 s + 8 half + [0, 8).
    bf16x8 qf[kDims / 16][2];
    {
        const float* qh = q + (static_cast<size_t>(token) * heads + h0 + col) * kD;
        #pragma unroll
        for (int s = 0; s < kDims / 16; ++s) {
            const int d = d0 + 16 * s + 8 * half;
            const float4 a = *reinterpret_cast<const float4*>(qh + d);
            const float4 b = *reinterpret_cast<const float4*>(qh + d + 4);
            float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            if (d >= kD - kRope) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float ang = static_cast<float>(pos) * freqs[(d - (kD - kRope)) / 2 + p];
                    const float c = cosf(ang), sn = sinf(ang);
                    const float x0 = v[2 * p], x1 = v[2 * p + 1];
                    v[2 * p] = x0 * c - x1 * sn;
                    v[2 * p + 1] = x0 * sn + x1 * c;
                }
            }
            split(v, qf[s][0], qf[s][1]);
        }
    }
    f32x8 o[kDims / 16];
    #pragma unroll
    for (int nt = 0; nt < kDims / 16; ++nt) o[nt] = f32x8{};
    float m = -FLT_MAX, l = 0.0f;  // softmax state of head h0 + col (lanes col and col + 16 agree)
    const float scale = rsqrtf(static_cast<float>(kD));

    for (int k0 = 0; k0 < total; k0 += kKeys) {
        const int j = k0 + col;
        const float* krow = nullptr;
        const uint16_t* krow16 = nullptr;
        const uint8_t* krow4 = nullptr;
        if (j < total) {
            if (j < n_win) {
                if constexpr (WinKV16) krow16 = wrows16 + static_cast<size_t>(j) * kD;
                else krow = wrows + static_cast<size_t>(j) * kD;
            } else {
                const size_t r = static_cast<size_t>(sel[j - n_win]);
                if constexpr (CompKV16) krow16 = ckv16 + r * kD;
                else krow4 = ckv4 + r * ckv_row_bytes(kD);
            }
        }
        f32x8 st = f32x8{};
        #pragma unroll
        for (int s = 0; s < kDims / 16; ++s) {
            const int dl = 16 * s + 8 * half;
            u16x8 bits;
            if ((WinKV16 || CompKV16) && krow16) {
                bits = *reinterpret_cast<const u16x8*>(krow16 + d0 + dl);
            } else if (krow) {
                const float4 a = *reinterpret_cast<const float4*>(krow + d0 + dl);
                const float4 b = *reinterpret_cast<const float4*>(krow + d0 + dl + 4);
                const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                #pragma unroll
                for (int e = 0; e < 8; ++e) bits[e] = bf16_rne(v[e]);
            } else if (krow4) {
                uint16_t v[8];
                ckv_load8_bf16(krow4, kD, d0 + dl, v);
                #pragma unroll
                for (int e = 0; e < 8; ++e) bits[e] = v[e];
            } else {
                bits = u16x8{};
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) vt[wave][dl + e][col] = bits[e];
            bf16x8 af;
            memcpy(&af, &bits, sizeof(af));
            st = mma(af, qf[s][0], st);
            st = mma(af, qf[s][1], st);
        }
        // st[i]: key k0 + 8 half + i, head h0 + col (this wave's dims).
        #pragma unroll
        for (int i = 0; i < 8; ++i) sp[wave][lane][i] = st[i];
        __syncthreads();
        float p[8], tmax = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sum = ((sp[0][lane][i] + sp[1][lane][i]) + sp[2][lane][i]) + sp[3][lane][i];
            p[i] = k0 + 8 * half + i < total ? sum * scale : -FLT_MAX;
            tmax = fmaxf(tmax, p[i]);
        }
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
        const float m_new = fmaxf(m, tmax);
        const float alpha = m == -FLT_MAX ? 0.0f : expf(m - m_new);
        float psum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = p[i] == -FLT_MAX ? 0.0f : expf(p[i] - m_new);
            psum += p[i];
        }
        psum += __shfl_xor(psum, 16, 32);
        l = l * alpha + psum;
        m = m_new;
        // o[nt][i] belongs to head h0 + 8 half + i.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = __shfl(alpha, 8 * half + i, 32);
            #pragma unroll
            for (int nt = 0; nt < kDims / 16; ++nt) o[nt][i] *= a;
        }
        bf16x8 ph, pl;
        split(p, ph, pl);
        #pragma unroll
        for (int nt = 0; nt < kDims / 16; ++nt) {
            const u16x8 vb = *reinterpret_cast<const u16x8*>(&vt[wave][16 * nt + col][8 * half]);
            bf16x8 bf;
            memcpy(&bf, &vb, sizeof(bf));
            o[nt] = mma(ph, bf, o[nt]);
            o[nt] = mma(pl, bf, o[nt]);
        }
        __syncthreads();
    }

    // Sink, as k_sparse_window_attn_w8: out = acc * fac / Z.
    const float sink = sinks[h0 + col];
    float fac = 1.0f, Z;
    if (sink > m) {
        fac = expf(m - sink);
        Z = l * fac + 1.0f;
    } else {
        Z = l + expf(sink - m);
    }
    const float norm = fac / Z;
    float rows[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) rows[i] = __shfl(norm, 8 * half + i, 32);
    float* oh = out + (static_cast<size_t>(token) * heads + h0 + 8 * half) * kD + d0 + col;
    #pragma unroll
    for (int g = 0; g < kDims / 32; ++g) {
        float v[2][8];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int nt = 2 * g + t, d = d0 + 16 * nt + col;
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[t][i] = o[nt][i] * rows[i];
            if (d >= kD - kRope) {
                // Inverse RoPE of the pair (d & ~1, d | 1); the partner is in lane ^ 1.
                const float ang = static_cast<float>(pos) * freqs[(d - (kD - kRope)) / 2];
                const float c = cosf(ang), sn = sinf(ang);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float other = __shfl_xor(v[t][i], 1, 32);
                    v[t][i] = (col & 1) ? -other * sn + v[t][i] * c : v[t][i] * c + other * sn;
                }
            }
        }
        // MXFP8 per head and 32 dims (two column tiles over the 16 lanes of this half).
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float amax = fmaxf(fabsf(v[0][i]), fabsf(v[1][i]));
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
            const float sc = exp2f(ceilf(log2f(fmaxf(amax, 1e-4f) / 448.0f)));
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const float qq = dev_e4m3_rn(fminf(fmaxf(v[t][i] / sc, -448.0f), 448.0f));
                oh[static_cast<size_t>(i) * kD + 16 * (2 * g + t)] = qq * sc;
            }
        }
    }
}

// One 1024-thread block: x = sum_k pre[k] * h[k], then RMSNorm * w (values kept in registers).
__global__ void __launch_bounds__(1024)
k_hc_pre_rmsnorm_1k(const float* __restrict__ h, const float* __restrict__ pre,
                    const float* __restrict__ norm_w, float* __restrict__ out_x,
                    int hidden, float rms_eps) {
    __shared__ float smem[32];
    const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
    constexpr int kPer = 8; // supports hidden <= 8192
    float v[kPer];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int e = threadIdx.x + 1024 * i;
        v[i] = 0.0f;
        if (e < hidden) {
            v[i] = p0 * h[e] + p1 * h[hidden + e] + p2 * h[2 * hidden + e] + p3 * h[3 * hidden + e];
            sq += v[i] * v[i];
        }
    }
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = smem[threadIdx.x];
        t = warp_sum(t);
        if (threadIdx.x == 0) smem[0] = t;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(smem[0] / static_cast<float>(hidden) + rms_eps);
    #pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int e = threadIdx.x + 1024 * i;
        if (e < hidden) out_x[e] = v[i] * inv_rms * norm_w[e];
    }
}

// ============================================================================
// Fused mHC step: [post update (+ y2)] -> mix dots -> Sinkhorn -> pre-combine RMSNorm
// ============================================================================

constexpr int kHcFuseCols = 64;   // hidden columns per block (16 float4 per stream)
constexpr int kHcFuseVals = 26;   // per-block partials: 24 fn dots, sum h^2, sum x^2
constexpr int kHcFuseMaxBlocks = 128;  // hidden <= 8192

// One block per 64 hidden columns. Each block forms h[4][64 cols] in LDS (applying the previous
// post update if y != nullptr and writing it to h_out), adds its share of the 24 fn dots, sum(h^2)
// and sum(x^2) to a partial slot, and the last block to finish (atomic ticket) reduces the partials
// in a fixed order, runs Sinkhorn (16 lanes, same arithmetic order as k_hc_sinkhorn) and rescales x.
// post_in/comb_in may alias out_post/out_comb: every block reads them before taking its ticket and
// only the last block writes them.
enum class HcPhase { Fused, Partials, Finish };

template <HcPhase Phase>
__global__ void __launch_bounds__(256)
k_hc_fused(const float* h_in, const float* __restrict__ y, const float* __restrict__ y2,
           const float* post_in, const float* comb_in, float* h_out,
           const float* __restrict__ fn, const float* __restrict__ scale, const float* __restrict__ base,
           float* out_pre, float* out_post, float* out_comb,
           const float* __restrict__ x_pre, const float* __restrict__ norm_w, float* __restrict__ out_x,
           float* __restrict__ partials, unsigned int* __restrict__ counter,
           int hidden, int sinkhorn_iters, float rms_eps, float hc_eps, HcFusedRows rows,
           const DecodeState* state) {
    constexpr int H = 4;
    if (blockIdx.y) {
        const size_t r = blockIdx.y;
        h_in += r * rows.h;
        if (y) y += r * rows.y;
        if (y2) y2 += r * rows.y;
        if (h_out) h_out += r * rows.h;
        post_in += r * rows.pc;
        out_post += r * rows.pc;
        out_pre += r * rows.pc;
        x_pre += r * rows.pc;
        comb_in += r * rows.comb;
        out_comb += r * rows.comb;
        out_x += r * rows.x;
        partials += r * rows.scratch;
        counter = reinterpret_cast<unsigned int*>(reinterpret_cast<float*>(counter) + r * rows.scratch);
    }
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int n_flat = H * hidden;
    if constexpr (Phase != HcPhase::Finish) {
        __shared__ float4 hs[H][kHcFuseCols / 4];
        __shared__ float red[8][8];
        __shared__ float4 y_sh[kHcFuseCols / 4];
        const int e0 = blockIdx.x * kHcFuseCols;

        // fn loads do not depend on h: issue them first. Thread (mg, k, c4) handles rows m = mg + 4 * i.
        const int c4_ = t & 15, k_ = (t >> 4) & 3, mg_ = t >> 6;
        float4 fv[6];
        {
            const size_t col = static_cast<size_t>(k_) * hidden + e0 + 4 * c4_;
        #pragma unroll
            for (int i = 0; i < 6; ++i)
                fv[i] = *reinterpret_cast<const float4*>(fn + static_cast<size_t>(mg_ + 4 * i) * n_flat + col);
        }

        // Load y + y2 once per 64-float column slice (avoids 4x redundant uncached PCIe reads when y2 is host-mapped).
        if (y != nullptr && t < 16) {
            const int e = e0 + 4 * t;
            float4 yv = *reinterpret_cast<const float4*>(y + e);
            const float* y2p = y2;
            if constexpr (Phase == HcPhase::Fused) {
                if (y2p && state) y2p = state->pending_y2 ? state->y2 : nullptr;
            }
            if (y2p != nullptr) {
                const float4 y2v = *reinterpret_cast<const float4*>(y2p + e);
                yv.x += y2v.x; yv.y += y2v.y; yv.z += y2v.z; yv.w += y2v.w;
            }
            y_sh[t] = yv;
        }
        if (y != nullptr) __syncthreads();

        // (1) h for this column slice -> LDS (+ h_out)
        if (t < H * 16) {
            const int k = t >> 4, c4 = t & 15;
            const int e = e0 + 4 * c4;
            float4 v;
            if (y != nullptr) {
                const float4 h0 = *reinterpret_cast<const float4*>(h_in + e);
                const float4 h1 = *reinterpret_cast<const float4*>(h_in + hidden + e);
                const float4 h2 = *reinterpret_cast<const float4*>(h_in + 2 * hidden + e);
                const float4 h3 = *reinterpret_cast<const float4*>(h_in + 3 * hidden + e);
                const float4 yv = y_sh[c4];
                const float pk = post_in[k];
                const float c0 = comb_in[0 * 4 + k], c1 = comb_in[1 * 4 + k];
                const float c2 = comb_in[2 * 4 + k], c3 = comb_in[3 * 4 + k];
                v.x = pk * yv.x + c0 * h0.x + c1 * h1.x + c2 * h2.x + c3 * h3.x;
                v.y = pk * yv.y + c0 * h0.y + c1 * h1.y + c2 * h2.y + c3 * h3.y;
                v.z = pk * yv.z + c0 * h0.z + c1 * h1.z + c2 * h2.z + c3 * h3.z;
                v.w = pk * yv.w + c0 * h0.w + c1 * h1.w + c2 * h2.w + c3 * h3.w;
            } else {
                v = *reinterpret_cast<const float4*>(h_in + static_cast<size_t>(k) * hidden + e);
            }
            hs[k][c4] = v;
        }
        __syncthreads();
        // Written after every thread has read h_in, so h_out may alias h_in (in-place update).
        if (y != nullptr && t < H * 16) {
            const int k = t >> 4, c4 = t & 15;
            *reinterpret_cast<float4*>(h_out + static_cast<size_t>(k) * hidden + e0 + 4 * c4) = hs[k][c4];
        }

        // (2) 24 fn dots
        {
            const float4 hv = hs[k_][c4_];
        #pragma unroll
            for (int i = 0; i < 6; ++i) {
                float d = hv.x * fv[i].x + hv.y * fv[i].y + hv.z * fv[i].z + hv.w * fv[i].w;
                d = warp_sum(d);
                if (lane == 0) red[warp][i] = d;
            }
        }
        // sum h^2 and sum x^2 (x = sum_k x_pre[k] h[k], written un-normalized) by warp 0, lanes 0..15
        if (warp == 0) {
            float sh = 0.0f, sx = 0.0f;
            if (lane < 16) {
                const float p0 = x_pre[0], p1 = x_pre[1], p2 = x_pre[2], p3 = x_pre[3];
                const float4 a = hs[0][lane], b = hs[1][lane], c = hs[2][lane], d = hs[3][lane];
                float4 xv;
                xv.x = p0 * a.x + p1 * b.x + p2 * c.x + p3 * d.x;
                xv.y = p0 * a.y + p1 * b.y + p2 * c.y + p3 * d.y;
                xv.z = p0 * a.z + p1 * b.z + p2 * c.z + p3 * d.z;
                xv.w = p0 * a.w + p1 * b.w + p2 * c.w + p3 * d.w;
                *reinterpret_cast<float4*>(out_x + e0 + 4 * lane) = xv;
                sx = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                sh = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
                   + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w
                   + c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w
                   + d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
            }
            sh = warp_sum(sh);
            sx = warp_sum(sx);
            if (lane == 0) { red[0][6] = sh; red[0][7] = sx; }
        }
        __syncthreads();
        if (t < kHcFuseVals) {
            float v;
            if (t < 24) {
                const int mg = t & 3, i = t >> 2;   // m = mg + 4 * i  ->  warps 2*mg, 2*mg+1
                v = red[2 * mg][i] + red[2 * mg + 1][i];
            } else {
                v = red[0][6 + (t - 24)];
            }
            partials[static_cast<size_t>(blockIdx.x) * 32 + t] = v;
        }

        if constexpr (Phase == HcPhase::Partials) return;
        __shared__ int is_last;
        if (!last_workgroup(counter, is_last)) return;
    }

    __shared__ float tot[32];
    __shared__ float red2[8][32];
    {
        const int v = t & 31, part = t >> 5;
        const int nb = hidden / kHcFuseCols;
        float pv[kHcFuseMaxBlocks / 8];
        #pragma unroll
        for (int i = 0; i < kHcFuseMaxBlocks / 8; ++i) {
            const int b = part + 8 * i;
            pv[i] = (v < kHcFuseVals && b < nb) ? partials[static_cast<size_t>(b) * 32 + v] : 0.0f;
        }
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < kHcFuseMaxBlocks / 8; ++i) s += pv[i];
        red2[part][v] = s;
    }
    __syncthreads();
    if (t < kHcFuseVals) {
        float s = red2[0][t];
        #pragma unroll
        for (int p = 1; p < 8; ++p) s += red2[p][t];
        tot[t] = s;
    }
    __syncthreads();

    if (warp != 0) {
        const float inv_rms_x = rsqrtf(tot[25] / static_cast<float>(hidden) + rms_eps);
        float4* x4 = reinterpret_cast<float4*>(out_x);
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        const int n4 = hidden >> 2;
        constexpr int kStride = 256 - 32;
        constexpr int kIter = (kHcFuseMaxBlocks * kHcFuseCols / 4 + kStride - 1) / kStride;
        float4 xv[kIter], wv[kIter];
        #pragma unroll
        for (int i = 0; i < kIter; ++i) {
            const int idx = (t - 32) + kStride * i;
            if (idx < n4) { xv[i] = x4[idx]; wv[i] = w4[idx]; }
        }
        #pragma unroll
        for (int i = 0; i < kIter; ++i) {
            const int idx = (t - 32) + kStride * i;
            if (idx < n4) {
                float4 o;
                o.x = xv[i].x * inv_rms_x * wv[i].x;
                o.y = xv[i].y * inv_rms_x * wv[i].y;
                o.z = xv[i].z * inv_rms_x * wv[i].z;
                o.w = xv[i].w * inv_rms_x * wv[i].w;
                x4[idx] = o;
            }
        }
    } else {
        const float inv_rms = rsqrtf(tot[24] / static_cast<float>(n_flat) + rms_eps);
        const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
        if (lane < H) {
            const float v_pre  = (tot[lane] * inv_rms) * s0 + base[lane];
            const float v_post = (tot[H + lane] * inv_rms) * s1 + base[H + lane];
            out_pre[lane]  = 1.0f / (1.0f + expf(-v_pre)) + hc_eps;
            out_post[lane] = 2.0f / (1.0f + expf(-v_post));
        }
        // Sinkhorn: lane l16 = j * 4 + k holds C[j][k]; sums use the same order as k_hc_sinkhorn.
        const int l16 = lane & 15;
        const int j = l16 >> 2, k = l16 & 3;
        float c = (tot[2 * H + l16] * inv_rms) * s2 + base[2 * H + l16];
        float mx = -FLT_MAX;
        #pragma unroll
        for (int kk = 0; kk < H; ++kk) {
            const float o = __shfl(c, j * H + kk, 32);
            if (o > mx) mx = o;
        }
        c = expf(c - mx);
        float rs = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < H; ++kk) rs += __shfl(c, j * H + kk, 32);
        float inv_rs = 1.0f / rs;
        c = c * inv_rs + hc_eps;
        float cs = hc_eps + __shfl(c, 0 * H + k, 32) + __shfl(c, 1 * H + k, 32)
                          + __shfl(c, 2 * H + k, 32) + __shfl(c, 3 * H + k, 32);
        float inv_cs = 1.0f / cs;
        c *= inv_cs;
        for (int it = 1; it < sinkhorn_iters; ++it) {
            rs = hc_eps + __shfl(c, j * H + 0, 32) + __shfl(c, j * H + 1, 32)
                        + __shfl(c, j * H + 2, 32) + __shfl(c, j * H + 3, 32);
            inv_rs = 1.0f / rs;
            c *= inv_rs;
            cs = hc_eps + __shfl(c, 0 * H + k, 32) + __shfl(c, 1 * H + k, 32)
                        + __shfl(c, 2 * H + k, 32) + __shfl(c, 3 * H + k, 32);
            inv_cs = 1.0f / cs;
            c *= inv_cs;
        }
        if (lane < 16) out_comb[lane] = c;
        if constexpr (Phase == HcPhase::Fused) {
            if (lane == 0) reset_workgroup_ticket(counter);
        }
    }
}

// Prefill mHC partials for RowsPerBlock consecutive tokens per block (blockIdx.y = token group): each
// thread loads its 24-float fn slice once and reuses it for every token. The per-token body is
// k_hc_fused<HcPhase::Partials> verbatim (same thread mapping, arithmetic and reduction order; h_out
// written after the LDS sync so it may alias h_in), so the partials are bit-identical.
template <int RowsPerBlock>
__global__ void __launch_bounds__(256)
k_hc_prefill_partials_rows(const float* h_in, const float* __restrict__ y, const float* __restrict__ y2,
                           const float* post_in, const float* comb_in, float* h_out,
                           const float* __restrict__ fn, const float* __restrict__ x_pre,
                           float* __restrict__ out_x, float* __restrict__ partials,
                           int n, int hidden, HcFusedRows rows) {
    constexpr int H = 4;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int n_flat = H * hidden;
    __shared__ float4 hs[H][kHcFuseCols / 4];
    __shared__ float red[8][8];
    __shared__ float4 y_sh[kHcFuseCols / 4];
    const int e0 = blockIdx.x * kHcFuseCols;

    // Thread (mg, k, c4) handles fn rows m = mg + 4 * i, as in k_hc_fused.
    const int c4_ = t & 15, k_ = (t >> 4) & 3, mg_ = t >> 6;
    float4 fv[6];
    {
        const size_t col = static_cast<size_t>(k_) * hidden + e0 + 4 * c4_;
    #pragma unroll
        for (int i = 0; i < 6; ++i)
            fv[i] = *reinterpret_cast<const float4*>(fn + static_cast<size_t>(mg_ + 4 * i) * n_flat + col);
    }

    #pragma unroll 1
    for (int r = 0; r < RowsPerBlock; ++r) {
        const int token = static_cast<int>(blockIdx.y) * RowsPerBlock + r;
        if (token >= n) break;   // uniform across the block
        // The previous token's LDS readers (h_out store, fn dots, partials) are done before hs / red /
        // y_sh are rewritten.
        if (r > 0) __syncthreads();
        const size_t tr = static_cast<size_t>(token);
        const float* const h_in_r = h_in + tr * rows.h;
        const float* const y_r = y ? y + tr * rows.y : nullptr;
        const float* const y2_r = y2 ? y2 + tr * rows.y : nullptr;
        float* const h_out_r = h_out ? h_out + tr * rows.h : nullptr;
        const float* const post_r = post_in + tr * rows.pc;
        const float* const comb_r = comb_in + tr * rows.comb;
        const float* const x_pre_r = x_pre + tr * rows.pc;
        float* const out_x_r = out_x + tr * rows.x;
        float* const partials_r = partials + tr * rows.scratch;

        if (y_r != nullptr && t < 16) {
            const int e = e0 + 4 * t;
            float4 yv = *reinterpret_cast<const float4*>(y_r + e);
            if (y2_r != nullptr) {
                const float4 y2v = *reinterpret_cast<const float4*>(y2_r + e);
                yv.x += y2v.x; yv.y += y2v.y; yv.z += y2v.z; yv.w += y2v.w;
            }
            y_sh[t] = yv;
        }
        if (y_r != nullptr) __syncthreads();

        // (1) h for this column slice -> LDS (+ h_out)
        if (t < H * 16) {
            const int k = t >> 4, c4 = t & 15;
            const int e = e0 + 4 * c4;
            float4 v;
            if (y_r != nullptr) {
                const float4 h0 = *reinterpret_cast<const float4*>(h_in_r + e);
                const float4 h1 = *reinterpret_cast<const float4*>(h_in_r + hidden + e);
                const float4 h2 = *reinterpret_cast<const float4*>(h_in_r + 2 * hidden + e);
                const float4 h3 = *reinterpret_cast<const float4*>(h_in_r + 3 * hidden + e);
                const float4 yv = y_sh[c4];
                const float pk = post_r[k];
                const float c0 = comb_r[0 * 4 + k], c1 = comb_r[1 * 4 + k];
                const float c2 = comb_r[2 * 4 + k], c3 = comb_r[3 * 4 + k];
                v.x = pk * yv.x + c0 * h0.x + c1 * h1.x + c2 * h2.x + c3 * h3.x;
                v.y = pk * yv.y + c0 * h0.y + c1 * h1.y + c2 * h2.y + c3 * h3.y;
                v.z = pk * yv.z + c0 * h0.z + c1 * h1.z + c2 * h2.z + c3 * h3.z;
                v.w = pk * yv.w + c0 * h0.w + c1 * h1.w + c2 * h2.w + c3 * h3.w;
            } else {
                v = *reinterpret_cast<const float4*>(h_in_r + static_cast<size_t>(k) * hidden + e);
            }
            hs[k][c4] = v;
        }
        __syncthreads();
        // Written after every thread has read h_in, so h_out may alias h_in (in-place update).
        if (y_r != nullptr && t < H * 16) {
            const int k = t >> 4, c4 = t & 15;
            *reinterpret_cast<float4*>(h_out_r + static_cast<size_t>(k) * hidden + e0 + 4 * c4) = hs[k][c4];
        }

        // (2) 24 fn dots
        {
            const float4 hv = hs[k_][c4_];
        #pragma unroll
            for (int i = 0; i < 6; ++i) {
                float d = hv.x * fv[i].x + hv.y * fv[i].y + hv.z * fv[i].z + hv.w * fv[i].w;
                d = warp_sum(d);
                if (lane == 0) red[warp][i] = d;
            }
        }
        // sum h^2 and sum x^2 (x = sum_k x_pre[k] h[k], written un-normalized) by warp 0, lanes 0..15
        if (warp == 0) {
            float sh = 0.0f, sx = 0.0f;
            if (lane < 16) {
                const float p0 = x_pre_r[0], p1 = x_pre_r[1], p2 = x_pre_r[2], p3 = x_pre_r[3];
                const float4 a = hs[0][lane], b = hs[1][lane], c = hs[2][lane], d = hs[3][lane];
                float4 xv;
                xv.x = p0 * a.x + p1 * b.x + p2 * c.x + p3 * d.x;
                xv.y = p0 * a.y + p1 * b.y + p2 * c.y + p3 * d.y;
                xv.z = p0 * a.z + p1 * b.z + p2 * c.z + p3 * d.z;
                xv.w = p0 * a.w + p1 * b.w + p2 * c.w + p3 * d.w;
                *reinterpret_cast<float4*>(out_x_r + e0 + 4 * lane) = xv;
                sx = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                sh = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
                   + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w
                   + c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w
                   + d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
            }
            sh = warp_sum(sh);
            sx = warp_sum(sx);
            if (lane == 0) { red[0][6] = sh; red[0][7] = sx; }
        }
        __syncthreads();
        if (t < kHcFuseVals) {
            float v;
            if (t < 24) {
                const int mg = t & 3, i = t >> 2;   // m = mg + 4 * i  ->  warps 2*mg, 2*mg+1
                v = red[2 * mg][i] + red[2 * mg + 1][i];
            } else {
                v = red[0][6 + (t - 24)];
            }
            partials_r[static_cast<size_t>(blockIdx.x) * 32 + t] = v;
        }
    }
}

// ============================================================================
// MoE Router, Clamped SwiGLU, Vector Add
// ============================================================================

// One 256-thread block (n_experts <= 512).
__device__ __forceinline__ void moe_router_block(const float* logits, const float* __restrict__ bias,
                                                 int n_experts, int topk, float routed_scale,
                                                 int32_t* __restrict__ out_idx, float* __restrict__ out_w) {
    __shared__ float s_unbiased[512];
    __shared__ float s_biased[512];
    __shared__ float w_val[8];
    __shared__ int   w_idx[8];
    __shared__ float wsum_s;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < n_experts; i += 256) {
        float l = logits[i];
        float sp = (l > 20.0f) ? l : log1pf(expf(l));
        float s = sqrtf(sp);
        s_unbiased[i] = s;
        s_biased[i]   = s + bias[i];
    }
    if (tid == 0) wsum_s = 0.0f;
    __syncthreads();

    // Parallel block-wide argmax for topk (6) rounds — zero private stack array, exact tie-break (smaller index wins)!
    for (int r = 0; r < topk; ++r) {
        float best_v = -FLT_MAX;
        int best_i = 0x7FFFFFFF;
        for (int i = tid; i < n_experts; i += 256) {
            float v = s_biased[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
        // Warp reduction
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off, 32);
            int   oi = __shfl_down(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            w_val[warp] = best_v;
            w_idx[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = w_val[0];
            int bi = w_idx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (w_val[w] > bv || (w_val[w] == bv && w_idx[w] < bi)) {
                    bv = w_val[w];
                    bi = w_idx[w];
                }
            }
            s_biased[bi] = -FLT_MAX;
            out_idx[r] = bi;
            float su = s_unbiased[bi];
            out_w[r] = su;
            wsum_s += su;
        }
        __syncthreads();
    }

    if (tid < topk) {
        out_w[tid] *= routed_scale / (wsum_s + 1e-20f);
    }
}

__global__ void __launch_bounds__(256)
k_moe_router(const float* __restrict__ logits, const float* __restrict__ bias,
             int n_experts, int topk, float routed_scale,
             int32_t* __restrict__ out_idx, float* __restrict__ out_w) {
    moe_router_block(logits, bias, n_experts, topk, routed_scale, out_idx, out_w);
}

// F32 router GEMV (one row per warp, same per-row arithmetic as k_gemv_f32_vec) + top-k router in
// the last block to finish (ticket counter, self-resetting).
__global__ void __launch_bounds__(256)
k_gemv_f32_router(const float* __restrict__ W, const float* __restrict__ x, float* logits,
                  int n_experts, int cols, const float* __restrict__ bias, int topk, float routed_scale,
                  int32_t* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ counter) {
    __shared__ int is_last;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r < n_experts) {
        const int cols4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w0 = reinterpret_cast<const float4*>(W + static_cast<size_t>(r) * cols);
        float s0 = 0.0f;
        for (int c = lane; c < cols4; c += 32) {
            float4 xv = x4[c];
            float4 a0 = w0[c];
            s0 = fmaf(a0.x, xv.x, fmaf(a0.y, xv.y, fmaf(a0.z, xv.z, fmaf(a0.w, xv.w, s0))));
        }
        s0 = warp_sum(s0);
        if (lane == 0) logits[r] = s0 * 1.0f;
    }
    if (!last_workgroup(counter, is_last)) return;
    moe_router_block(logits, bias, n_experts, topk, routed_scale, out_idx, out_w);
    if (threadIdx.x == 0) reset_workgroup_ticket(counter);
}

// Fast decode F32 router: 2 rows per 256-thread block (WPR=4, 192 blocks = 3x64 CUs) with NT float4 loads.
__global__ void __launch_bounds__(256)
k_gemv_f32_router_fast(const float* __restrict__ W, const float* __restrict__ x, float* logits,
                       int n_experts, int cols, const float* __restrict__ bias, int topk, float routed_scale,
                       int32_t* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ counter) {
    typedef float v4f __attribute__((ext_vector_type(4)));
    __shared__ int is_last;
    __shared__ float smem[2][4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr = warp >> 2;
    const int w  = warp & 3;
    const int r = blockIdx.x * 2 + lr;
    float s = 0.0f;
    if (r < n_experts) {
        const int cols4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const v4f* w4 = reinterpret_cast<const v4f*>(W + static_cast<size_t>(r) * cols);
        for (int c = w * 32 + lane; c < cols4; c += 128) {
            const float4 xv = x4[c];
            const v4f wv = __builtin_nontemporal_load(&w4[c]);
            s = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, s))));
        }
        s = warp_sum(s);
    }
    if (lane == 0) smem[lr][w] = s;
    __syncthreads();
    if (w == 0 && lane == 0 && r < n_experts) {
        logits[r] = (smem[lr][0] + smem[lr][1]) + (smem[lr][2] + smem[lr][3]);
    }
    if (!last_workgroup(counter, is_last)) return;
    moe_router_block(logits, bias, n_experts, topk, routed_scale, out_idx, out_w);
    if (threadIdx.x == 0) reset_workgroup_ticket(counter);
}

__global__ void k_clamped_swiglu(const float* __restrict__ g, const float* __restrict__ u,
                                 float* __restrict__ out, int n, float limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gc = fminf(g[i], limit);
    float uc = fminf(fmaxf(u[i], -limit), limit);
    out[i] = (gc / (1.0f + expf(-gc))) * uc;
}

__global__ void k_copy_f32x4(float4* __restrict__ dst, const float4* __restrict__ src, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) dst[i] = src[i];
}

__global__ void k_copy_f32x4_signal(float4* __restrict__ dst, const float4* __restrict__ src, int n4,
                                    uint32_t* __restrict__ flag, uint32_t value, const DecodeState* state) {
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (state) value = state->seq;
        __threadfence_system();
#if __has_builtin(__scoped_atomic_store_n)
        __scoped_atomic_store_n(flag, value, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
#else
        __hip_atomic_store(flag, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
    }
}

// DSV41_WIN_STAGE_PROF=3 probes: single-thread GPU hardware timestamp / coherent completion flag.
__global__ void k_win_probe_ts(uint64_t* __restrict__ dst_ts) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *dst_ts = static_cast<uint64_t>(wall_clock64());
        __threadfence_system();
    }
}

__global__ void k_win_probe_signal(uint32_t* __restrict__ flag, uint32_t seq, uint64_t* __restrict__ dst_ts) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (dst_ts) *dst_ts = static_cast<uint64_t>(wall_clock64());
        __threadfence_system();
#if __has_builtin(__scoped_atomic_store_n)
        __scoped_atomic_store_n(flag, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
#else
        __hip_atomic_store(flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
    }
}

// Host -> GPU gate (same coherent spin pattern as k_lane_receive): relaxed system-scope polls with s_sleep,
// one acquire load once the value is reached, a wall_clock64() timeout that flags the host and releases the
// stream instead of hanging it.
__device__ __forceinline__ uint32_t win_gate_load(const uint32_t* flag, int order) {
#if __has_builtin(__scoped_atomic_load_n)
    return __scoped_atomic_load_n(flag, order, __MEMORY_SCOPE_SYSTEM);
#else
    return __hip_atomic_load(flag, order, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__global__ void k_win_wait_host_u32(const uint32_t* __restrict__ flag, uint32_t expected, uint64_t timeout_ticks,
                                    uint32_t* __restrict__ timed_out_flag) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
    bool reached = false;
    while (true) {
        const uint32_t v = win_gate_load(flag, __ATOMIC_RELAXED);
        if (static_cast<int32_t>(v - expected) >= 0) {
            reached = true;
            break;
        }
        if (static_cast<uint64_t>(wall_clock64()) - t0 >= timeout_ticks) break;
        __builtin_amdgcn_s_sleep(1);
    }
    if (reached) {
        (void)win_gate_load(flag, __ATOMIC_ACQUIRE);
    } else {
#if __has_builtin(__scoped_atomic_store_n)
        __scoped_atomic_store_n(timed_out_flag, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
#else
        __hip_atomic_store(timed_out_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
    }
    __threadfence_system();
}

__global__ void k_sum_rows_f32(float* __restrict__ dst, const float* __restrict__ src, int n, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float acc = src[i];
    for (int r = 1; r < n; ++r) acc = acc + src[static_cast<size_t>(r) * len + i];
    dst[i] = acc;
}

__global__ void k_vec_add(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// Each wave keeps the original GEMV reduction order for each row and token.
template <GgmlType Type, int Tile, bool Full = false, int RowTile = 1>
__device__ __forceinline__
void gemv_token_row(const uint8_t* W, const float* x, float* y, int n, int rows, int cols,
                    int x_stride, int y_stride, int row, float scale) {
    const int lane = threadIdx.x & 31;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int stride4 = x_stride / 4;
    float sum[RowTile][Tile] = {};
    if constexpr (Type == GgmlType::Q8_0) {
        using Vec4 = unsigned int __attribute__((ext_vector_type(4)));
        const int nb = cols / 32;
        const auto* qs = reinterpret_cast<const Vec4*>(W);
        const auto* ds = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(rows) * cols);
        for (int b = lane / 2; b < nb; b += 16) {
            const int sub = 2 * b + (lane & 1);
            Vec4 q[RowTile];
            float d[RowTile];
            #pragma unroll
            for (int r = 0; r < RowTile; ++r) {
                const int src = RowTile == 1 ? row : min(row + r, rows - 1);
                q[r] = __builtin_nontemporal_load(qs + static_cast<size_t>(src) * (cols / 16) + sub);
                d[r] = dev_fp16_to_f32(ds[static_cast<size_t>(src) * nb + b]);
            }
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (!Full && t >= n) break;
                const float4* xt = x4 + t * stride4 + 4 * sub;
                const auto x0 = xt[0], x1 = xt[1], x2 = xt[2], x3 = xt[3];
                #pragma unroll
                for (int r = 0; r < RowTile; ++r) {
                    const float acc = dot_i8x4_f4(q[r].x, x0) + dot_i8x4_f4(q[r].y, x1)
                                    + dot_i8x4_f4(q[r].z, x2) + dot_i8x4_f4(q[r].w, x3);
                    sum[r][t] = fmaf(d[r], acc, sum[r][t]);
                }
            }
        }
    } else if constexpr (Type == GgmlType::Q6_K) {
        const int nb = cols / 256;
        const size_t total_nb = static_cast<size_t>(rows) * nb;
        const auto* ql = reinterpret_cast<const uint32_t*>(W);
        const auto* qh = reinterpret_cast<const uint32_t*>(W + total_nb * 128);
        const auto* sc = reinterpret_cast<const int8_t*>(W + total_nb * 192);
        const auto* ds = reinterpret_cast<const uint16_t*>(W + total_nb * 208);
        const int half = (lane & 15) / 8;
        const int l4 = lane & 7;
        auto dot = [](uint32_t u, float4 v) {
            const float a = static_cast<float>(static_cast<int>(u & 0xffu) - 32);
            const float b = static_cast<float>(static_cast<int>((u >> 8) & 0xffu) - 32);
            const float c = static_cast<float>(static_cast<int>((u >> 16) & 0xffu) - 32);
            const float d = static_cast<float>(static_cast<int>(u >> 24) - 32);
            return fmaf(a, v.x, fmaf(b, v.y, fmaf(c, v.z, d * v.w)));
        };
        for (int b = lane / 16; b < nb; b += 2) {
            uint32_t u[RowTile][4];
            float d[RowTile], sc4[RowTile][4];
            #pragma unroll
            for (int r = 0; r < RowTile; ++r) {
                const int src = RowTile == 1 ? row : min(row + r, rows - 1);
                const size_t bi = static_cast<size_t>(src) * nb + b;
                const uint32_t low0 = ql[bi * 32 + half * 16 + l4];
                const uint32_t low1 = ql[bi * 32 + half * 16 + 8 + l4];
                const uint32_t high = qh[bi * 16 + half * 8 + l4];
                const int8_t* scales = sc + bi * 16 + half * 8 + l4 / 4;
                d[r] = dev_fp16_to_f32(ds[bi]);
                constexpr uint32_t m4 = 0x0f0f0f0fu, m2 = 0x03030303u;
                u[r][0] = (low0 & m4) | ((high & m2) << 4);
                u[r][1] = (low1 & m4) | (((high >> 2) & m2) << 4);
                u[r][2] = ((low0 >> 4) & m4) | (((high >> 4) & m2) << 4);
                u[r][3] = ((low1 >> 4) & m4) | (((high >> 6) & m2) << 4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) sc4[r][i] = scales[2 * i];
            }
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (!Full && t >= n) break;
                const float4* xt = x4 + t * stride4 + b * 64 + half * 32 + l4;
                const auto x0 = xt[0], x1 = xt[8], x2 = xt[16], x3 = xt[24];
                #pragma unroll
                for (int r = 0; r < RowTile; ++r) {
                    const float v = fmaf(sc4[r][0], dot(u[r][0], x0), fmaf(sc4[r][1], dot(u[r][1], x1),
                                    fmaf(sc4[r][2], dot(u[r][2], x2), sc4[r][3] * dot(u[r][3], x3))));
                    sum[r][t] = fmaf(d[r], v, sum[r][t]);
                }
            }
        }
    } else if constexpr (Type == GgmlType::Q5_K) {
        for (int b = 0; b < cols / 256; ++b) {
            const uint8_t* block = W + (static_cast<size_t>(row) * (cols / 256) + b) * 176;
            const float d = dev_fp16_to_f32(dev_load_u16(block));
            const float dmin = dev_fp16_to_f32(dev_load_u16(block + 2));
            const uint8_t high = block[16 + lane];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t s, m;
                dev_get_scale_min_k4(2 * j, block + 4, s, m);
                const float ds0 = d * s, ms0 = dmin * m;
                dev_get_scale_min_k4(2 * j + 1, block + 4, s, m);
                const float ds1 = d * s, ms1 = dmin * m;
                const uint8_t low = block[48 + 32 * j + lane];
                const float w0 = ds0 * static_cast<float>((low & 15) + ((high & (1 << (2 * j))) ? 16 : 0)) - ms0;
                const float w1 = ds1 * static_cast<float>((low >> 4) + ((high & (2 << (2 * j))) ? 16 : 0)) - ms1;
                #pragma unroll
                for (int t = 0; t < Tile; ++t) {
                    if (!Full && t >= n) break;
                    const float* xt = x + static_cast<size_t>(t) * x_stride + b * 256 + 64 * j + lane;
                    sum[0][t] = fmaf(w0, xt[0], fmaf(w1, xt[32], sum[0][t]));
                }
            }
        }
    } else {
        const int cols4 = cols / 4;
        for (int c = lane; c < cols4; c += 32) {
            float4 w;
            const size_t i = static_cast<size_t>(row) * cols4 + c;
            if constexpr (Type == GgmlType::BF16) {
                const uint2 v = reinterpret_cast<const uint2*>(W)[i];
                w = make_float4(dev_bf16_to_f32(v.x & 0xffffu), dev_bf16_to_f32(v.x >> 16),
                                dev_bf16_to_f32(v.y & 0xffffu), dev_bf16_to_f32(v.y >> 16));
            } else {
                w = reinterpret_cast<const float4*>(W)[i];
            }
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (!Full && t >= n) break;
                const float4 v = x4[static_cast<size_t>(t) * stride4 + c];
                if constexpr (Type == GgmlType::BF16) {
                    sum[0][t] = fmaf(w.x, v.x, sum[0][t]);
                    sum[0][t] = fmaf(w.y, v.y, sum[0][t]);
                    sum[0][t] = fmaf(w.z, v.z, sum[0][t]);
                    sum[0][t] = fmaf(w.w, v.w, sum[0][t]);
                } else {
                    sum[0][t] = fmaf(w.x, v.x, fmaf(w.y, v.y, fmaf(w.z, v.z, fmaf(w.w, v.w, sum[0][t]))));
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RowTile; ++r) {
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (!Full && t >= n) break;
            const float v = warp_sum(sum[r][t]);
            if (lane == 0 && row + r < rows) y[static_cast<size_t>(t) * y_stride + row + r] = v * scale;
        }
    }
}

template <GgmlType Type, int Tile>
__global__ void __launch_bounds__(128)
k_gemv_tokens(const uint8_t* w, const float* x, float* y, int n, int rows, int cols,
              int x_stride, int y_stride, int group_rows, float scale) {
    const int r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= rows) return;
    gemv_token_row<Type, Tile>(w, x + (group_rows ? r / group_rows * cols : 0), y, n,
                                rows, cols, x_stride, y_stride, r, scale);
}

// A workgroup stages a small panel of compressed output rows in LDS once per chunk.
// Its waves reuse the panel for all tokens, keeping the decode reduction order.
template <GgmlType Type, int Tile, int RowTile>
__global__ void __launch_bounds__(256)
k_prefill_lds_project(const uint8_t* w, const float* x, float* y, int n, int rows, int cols,
                      int x_stride, int y_stride, int group_rows, int weight_bytes, float scale) {
    extern __shared__ __align__(16) uint8_t panel[];
    const int r = blockIdx.x * RowTile;
    const int tile_rows = min(RowTile, rows - r);
    auto copy_plane = [&](int dst, int offset, int bytes) {
        // The planes are packed identically to a single row in the decode kernels.
        for (int i = threadIdx.x; i < bytes / 2 * tile_rows; i += blockDim.x) {
            reinterpret_cast<uint16_t*>(panel + dst)[i] =
                reinterpret_cast<const uint16_t*>(w + offset + static_cast<size_t>(r) * bytes)[i];
        }
    };
    if constexpr (Type == GgmlType::Q8_0) {
        copy_plane(0, 0, cols);
        copy_plane(cols * tile_rows, rows * cols, cols / 16);
    } else if constexpr (Type == GgmlType::Q6_K) {
        const int nb = cols / 256;
        copy_plane(0, 0, nb * 128);
        copy_plane(nb * 128 * tile_rows, rows * nb * 128, nb * 64);
        copy_plane(nb * 192 * tile_rows, rows * nb * 192, nb * 16);
        copy_plane(nb * 208 * tile_rows, rows * nb * 208, nb * 2);
    } else {
        copy_plane(0, 0, weight_bytes);
    }
    __syncthreads();
    const int wave = threadIdx.x / 32;
    const int offset = group_rows ? r / group_rows * cols : 0;
    int t = wave * Tile;
    const int step = blockDim.x / 32 * Tile;
    for (; t + Tile <= n; t += step) {
        gemv_token_row<Type, Tile, true, RowTile>(panel, x + static_cast<size_t>(t) * x_stride + offset,
                                          y + static_cast<size_t>(t) * y_stride + r, Tile,
                                          tile_rows, cols, x_stride, y_stride, 0, scale);
    }
    if (t < n) {
        gemv_token_row<Type, Tile, false, RowTile>(panel, x + static_cast<size_t>(t) * x_stride + offset,
                                    y + static_cast<size_t>(t) * y_stride + r, n - t,
                                    tile_rows, cols, x_stride, y_stride, 0, scale);
    }
}

__global__ void __launch_bounds__(256)
k_prefill_router(const float* logits, float* x, const float* bias, int experts, int active, int stride,
                  int hidden, float scale) {
    const int t = blockIdx.x;
    auto* rx = x + static_cast<size_t>(t) * stride + hidden;
    moe_router_block(logits + static_cast<size_t>(t) * experts, bias, experts, active, scale,
                     reinterpret_cast<int32_t*>(rx), rx + 16);
}

__global__ void k_logits_argmax(const float* rows, int cols, int32_t* out) {
    const float* row = rows + static_cast<size_t>(blockIdx.x) * cols;
    const int tid = threadIdx.x;
    float best = -INFINITY;
    int32_t id = cols;
    for (int i = tid; i < cols; i += blockDim.x) {
        if (row[i] > best || (row[i] == best && i < id)) {
            best = row[i];
            id = i;
        }
    }
    __shared__ float values[256];
    __shared__ int32_t ids[256];
    values[tid] = best;
    ids[tid] = id;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (tid < stride) {
            const float other = values[tid + stride];
            const int32_t j = ids[tid + stride];
            if (other > values[tid] || (other == values[tid] && j < ids[tid])) {
                values[tid] = other;
                ids[tid] = j;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = ids[0] == cols ? 0 : ids[0];
}

__global__ void k_batch_window_copy(float* ring, float* undo, int capacity, int width, int base,
                                    int count, int first, bool restore) {
    const int layer = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x + first * width;
    if (i >= count * width) return;
    const int row = (base + i / width) % capacity;
    float& live = ring[(static_cast<size_t>(layer) * capacity + row) * width + i % width];
    float& snapshot = undo[static_cast<size_t>(layer) * count * width + i];
    if (restore) live = snapshot;
    else snapshot = live;
}

__global__ void k_batch_embed(const float* x, float* h, float* pre, int hidden, int hc, int stride) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden * hc) h[static_cast<size_t>(t) * hidden * hc + i] = x[t * stride + i % hidden];
    if (i < hc) pre[t * hc + i] = i == 0 ? 1.0f : 0.0f;
}

__global__ void k_gather_expert_inputs(const float* x, float* gathered, int width, int stride,
                                       const int32_t* indices) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = blockIdx.y;
    if (d < width) gathered[static_cast<size_t>(slot) * width + d] = x[indices[slot] * stride + d];
}

__global__ void k_reduce_experts(float* y, const float* rows, const int32_t* ranks, const float* weights,
                                 int k, int width, bool add_shared) {
    // The single-token IQ projection rounds the weighted row before adding it.
    #pragma clang fp contract(off)
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= width) return;
    const size_t i = static_cast<size_t>(t) * width + d;
    float v = add_shared ? y[i] : 0.0f;
    bool have_value = add_shared;
    for (int r = 0; r < k; ++r) {
        const int slot = ranks[t * k + r];
        if (slot < 0) continue;
        const float value = rows[static_cast<size_t>(slot) * width + d];
        const float weighted = weights[slot] * value;
        v = have_value ? v + weighted : weighted;
        have_value = true;
    }
    y[i] = v;
}

} // namespace

// ============================================================================
// Host Launch Wrappers
// ============================================================================

void gpu_gemv(GgmlType type, const void* W, const float* x, float* y,
              int rows, int cols, float scale, bool accumulate, hipStream_t stream) {
    dim3 block(128);
    switch (type) {
        case GgmlType::F32: {
            dim3 grid((rows + 7) / 8);
            hipLaunchKernelGGL(k_gemv_f32_vec, grid, block, 0, stream,
                               static_cast<const float*>(W), x, y, rows, cols, scale, accumulate);
            break;
        }
        case GgmlType::BF16: {
            dim3 grid((rows + 7) / 8);
            hipLaunchKernelGGL(k_gemv_bf16_vec, grid, block, 0, stream,
                               static_cast<const uint16_t*>(W), x, y, rows, cols, scale, accumulate);
            break;
        }
        case GgmlType::Q8_0:
            hipLaunchKernelGGL(k_gemv_q8_0_planar<2>, dim3((rows + 15) / 16), dim3(256), 0, stream,
                               static_cast<const uint8_t*>(W), x, y, rows, cols, scale, accumulate, 0, 0);
            break;
        case GgmlType::Q6_K:
            if (rows >= 2048) {
                hipLaunchKernelGGL(k_gemv_q6_k_planar<2>, dim3((rows + 7) / 8), block, 0, stream,
                                   static_cast<const uint8_t*>(W), x, y, rows, cols, scale, accumulate, 0, 0);
            } else {
                hipLaunchKernelGGL(k_gemv_q6_k_planar<1>, dim3((rows + 3) / 4), block, 0, stream,
                                   static_cast<const uint8_t*>(W), x, y, rows, cols, scale, accumulate, 0, 0);
            }
            break;
        case GgmlType::Q5_K: {
            dim3 grid((rows + 7) / 8);
            hipLaunchKernelGGL(k_gemv_q5_k_vec, grid, block, 0, stream,
                               static_cast<const uint8_t*>(W), x, y, rows, cols, scale, accumulate, 0, 0);
            break;
        }
        default:
            std::fprintf(stderr, "[gpu_gemv] unsupported GgmlType %s\n", ggml_type_name(type));
            std::abort();
    }
}

bool gpu_gemv_dual_norm(GgmlType type_a, const void* Wa, int rows_a, float* ya, const float* wa_norm,
                        GgmlType type_b, const void* Wb, int rows_b, float* yb, const float* wb_norm,
                        float* yb_out, const float* freqs, int rope_dim, int pos,
                        const float* x, int cols, float eps, unsigned int* counter, hipStream_t stream,
                        bool fast_decode, const DecodeState* state) {
    if (type_a != type_b || cols % 512 != 0 || rows_a % 16 != 0 || rows_b % 32 != 0 ||
        rope_dim > rows_b || rope_dim / 2 > 256 || counter == nullptr) {
        return false;
    }
    if (fast_decode && type_a == GgmlType::Q8_0) {
        const dim3 grid(rows_a / 4 + rows_b / 4);
        hipLaunchKernelGGL(k_gemv_dual_norm_wpr2<GgmlType::Q8_0>, grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(Wa), rows_a, ya, wa_norm,
                           static_cast<const uint8_t*>(Wb), rows_b, yb, wb_norm, yb_out, freqs, rope_dim, pos,
                           x, cols, eps, counter, state);
        return true;
    }
    if (fast_decode && type_a == GgmlType::Q6_K && rows_a < 2048 && rows_b < 2048) {
        const dim3 grid(rows_a / 4 + rows_b / 4);
        hipLaunchKernelGGL(k_gemv_dual_norm_wpr2<GgmlType::Q6_K>, grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(Wa), rows_a, ya, wa_norm,
                           static_cast<const uint8_t*>(Wb), rows_b, yb, wb_norm, yb_out, freqs, rope_dim, pos,
                           x, cols, eps, counter, state);
        return true;
    }
    if (type_a == GgmlType::Q8_0) {
        hipLaunchKernelGGL(k_gemv_dual_norm<GgmlType::Q8_0>, dim3(rows_a / 16 + rows_b / 16), dim3(256), 0, stream,
                           static_cast<const uint8_t*>(Wa), rows_a, ya, wa_norm,
                           static_cast<const uint8_t*>(Wb), rows_b, yb, wb_norm, yb_out, freqs, rope_dim, pos,
                           x, cols, eps, counter, state);
        return true;
    }
    if (type_a == GgmlType::Q6_K && rows_a < 2048 && rows_b < 2048) {   // gpu_gemv uses RPW 1 for these
        hipLaunchKernelGGL(k_gemv_dual_norm<GgmlType::Q6_K>, dim3(rows_a / 8 + rows_b / 8), dim3(256), 0, stream,
                           static_cast<const uint8_t*>(Wa), rows_a, ya, wa_norm,
                           static_cast<const uint8_t*>(Wb), rows_b, yb, wb_norm, yb_out, freqs, rope_dim, pos,
                           x, cols, eps, counter, state);
        return true;
    }
    return false;
}

void gpu_gemv_grouped(GgmlType type, const void* W, const float* x, float* y,
                      int o_groups, int o_lora, int group_in, hipStream_t stream) {
    int rows = o_groups * o_lora;
    dim3 block(128);
    switch (type) {
        case GgmlType::Q8_0:
            hipLaunchKernelGGL(k_gemv_q8_0_planar<2>, dim3((rows + 15) / 16), dim3(256), 0, stream,
                               static_cast<const uint8_t*>(W), x, y, rows, group_in, 1.0f, false, o_lora, group_in);
            break;
        case GgmlType::Q6_K:
            hipLaunchKernelGGL(k_gemv_q6_k_planar<2>, dim3((rows + 7) / 8), block, 0, stream,
                               static_cast<const uint8_t*>(W), x, y, rows, group_in, 1.0f, false, o_lora, group_in);
            break;
        case GgmlType::Q5_K:
            hipLaunchKernelGGL(k_gemv_q5_k_vec, dim3((rows + 7) / 8), block, 0, stream,
                               static_cast<const uint8_t*>(W), x, y, rows, group_in, 1.0f, false, o_lora, group_in);
            break;
        default:
            std::fprintf(stderr, "[gpu_gemv_grouped] unsupported GgmlType %s\n", ggml_type_name(type));
            std::abort();
    }
}

template <int Lanes, int Threads>
static void launch_q6_k_decode(const void* W, const float* x, float* y, int rows, int cols,
                               float scale, bool accumulate, int group_rows, hipStream_t stream) {
    constexpr int rows_per_block = Threads / Lanes;
    hipLaunchKernelGGL((k_gemv_q6_k_decode<Lanes, Threads>), dim3((rows + rows_per_block - 1) / rows_per_block),
                       dim3(Threads), 0, stream, static_cast<const uint8_t*>(W), x, y, rows, cols,
                       scale, accumulate, group_rows);
}

template <int WPR, int RowsPerBlock>
static void launch_q6_k_wpr8(const void* W, const float* x, float* y, int rows, int cols,
                             float scale, bool accumulate, int group_rows, hipStream_t stream) {
    hipLaunchKernelGGL((k_gemv_q6_k_wpr8<WPR, RowsPerBlock>), dim3((rows + RowsPerBlock - 1) / RowsPerBlock),
                       dim3(WPR * RowsPerBlock * 32), 0, stream, static_cast<const uint8_t*>(W), x, y, rows, cols,
                       scale, accumulate, group_rows);
}

template <int WPR, int RowsPerBlock>
static void launch_q8_0_wpr(const void* W, const float* x, float* y, int rows, int cols,
                            float scale, bool accumulate, int group_rows, hipStream_t stream) {
    hipLaunchKernelGGL((k_gemv_q8_0_wpr<WPR, RowsPerBlock>), dim3((rows + RowsPerBlock - 1) / RowsPerBlock),
                       dim3(WPR * RowsPerBlock * 32), 0, stream, static_cast<const uint8_t*>(W), x, y, rows, cols,
                       scale, accumulate, group_rows);
}

void gpu_decode_gemv(GgmlType type, const void* W, const float* x, float* y,
                     int rows, int cols, float scale, bool accumulate, bool gfx1201, hipStream_t stream) {
    if (type == GgmlType::Q6_K && cols % 256 == 0 && reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0) {
        if (gfx1201 && cols >= 4096 && rows >= 2048) {
            if (cols >= 8192) launch_q6_k_wpr8<8, 1>(W, x, y, rows, cols, scale, accumulate, 0, stream);
            else if (rows >= 65536) launch_q6_k_wpr8<2, 2>(W, x, y, rows, cols, scale, accumulate, 0, stream);
            else launch_q6_k_wpr8<4, 1>(W, x, y, rows, cols, scale, accumulate, 0, stream);
            return;
        }
        if (rows >= 16384 && cols >= 1024) {
            launch_q6_k_wpr8<2, 2>(W, x, y, rows, cols, scale, accumulate, 0, stream);
            return;
        }
    }
    if (type == GgmlType::Q8_0 && cols % 32 == 0 && reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0) {
        if (gfx1201 && cols >= 4096 && rows >= 2048) {
            launch_q8_0_wpr<4, 1>(W, x, y, rows, cols, scale, accumulate, 0, stream);
            return;
        }
        if (cols >= 2048 && rows < 2048) {
            launch_q8_0_wpr<2, 2>(W, x, y, rows, cols, scale, accumulate, 0, stream);
            return;
        }
        if (rows >= 2048) {
            hipLaunchKernelGGL((k_gemv_q8_0_planar<1, 4>), dim3((rows + 3) / 4), dim3(128), 0, stream,
                               static_cast<const uint8_t*>(W), x, y, rows, cols, scale, accumulate, 0, 0);
            return;
        }
    }
    if (type == GgmlType::Q5_K && rows >= 2048 && reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0) {
        hipLaunchKernelGGL((k_gemv_q5_k_dot8<false, false>), dim3((rows + kKQuantRows - 1) / kKQuantRows),
                           dim3(kKQuantThreads), 0, stream, static_cast<const uint8_t*>(W), nullptr, x, y,
                           rows, cols, scale, accumulate, 0.0f);
    } else {
        gpu_gemv(type, W, x, y, rows, cols, scale, accumulate, stream);
    }
}

bool gpu_gemv_q6_k_variant(int variant, const void* W, const float* x, float* y, int rows, int cols,
                           hipStream_t stream) {
    if (rows <= 0 || cols <= 0) return false;
    const bool wpr_ok = cols % 256 == 0 && reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0;
    switch (variant) {
        case 1:
            hipLaunchKernelGGL(k_gemv_q6_k_planar<2>, dim3((rows + 7) / 8), dim3(128), 0, stream,
                               static_cast<const uint8_t*>(W), x, y, rows, cols, 1.0f, false, 0, 0);
            return true;
        case 2:
            if (!wpr_ok) return false;
            launch_q6_k_wpr8<2, 2>(W, x, y, rows, cols, 1.0f, false, 0, stream);
            return true;
        case 3:
            if (!wpr_ok) return false;
            launch_q6_k_wpr8<4, 1>(W, x, y, rows, cols, 1.0f, false, 0, stream);
            return true;
        default:
            return false;
    }
}

void gpu_decode_gemv_grouped(GgmlType type, const void* W, const float* x, float* y,
                             int groups, int group_rows, int cols, bool gfx1201, hipStream_t stream) {
    const int rows = groups * group_rows;
    if (gfx1201 && type == GgmlType::Q6_K && cols >= 2048 && cols % 256 == 0 &&
        reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0) {
        launch_q6_k_wpr8<4, 1>(W, x, y, rows, cols, 1.0f, false, group_rows, stream);
    } else if (gfx1201 && type == GgmlType::Q8_0 && cols >= 2048 && cols % 32 == 0 &&
               reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0) {
        launch_q8_0_wpr<4, 1>(W, x, y, rows, cols, 1.0f, false, group_rows, stream);
    } else {
        gpu_gemv_grouped(type, W, x, y, groups, group_rows, cols, stream);
    }
}

void gpu_hc_mix_split(const float* h, const float* fn, const float* scale, const float* base,
                      float* scratch_32, float* out_pre, float* out_post, float* out_comb,
                      int hc_mult, int hidden, int sinkhorn_iters, float rms_eps, float hc_eps,
                      hipStream_t stream) {
    const int n_flat = hc_mult * hidden;
    const int n_rows = (2 + hc_mult) * hc_mult;
    hipLaunchKernelGGL(k_hc_mix_dots, dim3(n_rows + 1), dim3(256), 0, stream,
                       h, fn, scratch_32, n_flat, n_rows);
    hipLaunchKernelGGL(k_hc_sinkhorn, dim3(1), dim3(32), 0, stream,
                       scratch_32, scale, base, out_pre, out_post, out_comb,
                       hc_mult, n_flat, sinkhorn_iters, rms_eps, hc_eps);
}

void gpu_hc_pre_rmsnorm(const float* h, const float* pre, const float* norm_w, float* out_x,
                        int hc_mult, int hidden, float rms_eps, hipStream_t stream) {
    if (hc_mult == 4 && hidden <= 8192) {
        hipLaunchKernelGGL(k_hc_pre_rmsnorm_1k, dim3(1), dim3(1024), 0, stream,
                           h, pre, norm_w, out_x, hidden, rms_eps);
        return;
    }
    hipLaunchKernelGGL(k_hc_pre_rmsnorm, dim3(1), dim3(256), 0, stream,
                       h, pre, norm_w, out_x, hc_mult, hidden, rms_eps);
}

bool gpu_hc_fused_supported(int hc_mult, int hidden) {
    return hc_mult == 4 && hidden > 0 && (hidden % kHcFuseCols) == 0 &&
           hidden / kHcFuseCols <= kHcFuseMaxBlocks;
}

size_t gpu_hc_fused_scratch_bytes(int hidden) {
    return (static_cast<size_t>(hidden / kHcFuseCols) * 32 + 32) * sizeof(float);
}

void gpu_hc_fused(const float* h_in, const float* y, const float* y2, const float* post_in,
                  const float* comb_in, float* h_out,
                  const float* fn, const float* scale, const float* base,
                  float* out_pre, float* out_post, float* out_comb,
                  const float* x_pre, const float* norm_w, float* out_x,
                  void* scratch, int hidden, int sinkhorn_iters, float rms_eps, float hc_eps,
                  hipStream_t stream, const DecodeState* state) {
    const int nb = hidden / kHcFuseCols;
    float* partials = static_cast<float*>(scratch);
    auto* counter = reinterpret_cast<unsigned int*>(partials + static_cast<size_t>(nb) * 32);
    hipLaunchKernelGGL((k_hc_fused<HcPhase::Fused>), dim3(nb), dim3(256), 0, stream,
                       h_in, y, y2, post_in, comb_in, h_out, fn, scale, base,
                       out_pre, out_post, out_comb, x_pre, norm_w, out_x,
                       partials, counter, hidden, sinkhorn_iters, rms_eps, hc_eps, HcFusedRows{}, state);
}

void gpu_hc_fused_rows(int n, const HcFusedRows& rows, const float* h_in, const float* y, const float* y2,
                       const float* post_in, const float* comb_in, float* h_out,
                       const float* fn, const float* scale, const float* base,
                       float* out_pre, float* out_post, float* out_comb,
                       const float* x_pre, const float* norm_w, float* out_x,
                       void* scratch, int hidden, int sinkhorn_iters, float rms_eps, float hc_eps,
                       hipStream_t stream, int rows_per_block) {
    if (n <= 0) return;
    const int nb = hidden / kHcFuseCols;
    float* partials = static_cast<float*>(scratch);
    auto* counter = reinterpret_cast<unsigned int*>(partials + static_cast<size_t>(nb) * 32);
    // A stream boundary makes all cross-workgroup partials visible before reduction.
    if (rows_per_block == 2 || rows_per_block == 4) {
        const dim3 grid(nb, (n + rows_per_block - 1) / rows_per_block);
        if (rows_per_block == 2) {
            hipLaunchKernelGGL((k_hc_prefill_partials_rows<2>), grid, dim3(256), 0, stream,
                               h_in, y, y2, post_in, comb_in, h_out, fn, x_pre, out_x, partials, n, hidden, rows);
        } else {
            hipLaunchKernelGGL((k_hc_prefill_partials_rows<4>), grid, dim3(256), 0, stream,
                               h_in, y, y2, post_in, comb_in, h_out, fn, x_pre, out_x, partials, n, hidden, rows);
        }
    } else {
        hipLaunchKernelGGL((k_hc_fused<HcPhase::Partials>), dim3(nb, n), dim3(256), 0, stream,
                           h_in, y, y2, post_in, comb_in, h_out, fn, scale, base,
                           out_pre, out_post, out_comb, x_pre, norm_w, out_x,
                           partials, counter, hidden, sinkhorn_iters, rms_eps, hc_eps, rows, nullptr);
    }
    hipLaunchKernelGGL((k_hc_fused<HcPhase::Finish>), dim3(1, n), dim3(256), 0, stream,
                       h_in, y, y2, post_in, comb_in, h_out, fn, scale, base,
                       out_pre, out_post, out_comb, x_pre, norm_w, out_x,
                       partials, counter, hidden, sinkhorn_iters, rms_eps, hc_eps, rows, nullptr);
}

void gpu_hc_post_update(const float* h_in, const float* y, const float* post, const float* comb,
                        float* h_out, int hc_mult, int hidden, hipStream_t stream) {
    hipLaunchKernelGGL(k_hc_post_update, dim3((hidden + 255) / 256), dim3(256), 0, stream,
                       h_in, y, post, comb, h_out, hc_mult, hidden, 0, 0, 0, 0);
}

void gpu_hc_post_update_rows(int n, const float* h_in, const float* y, const float* post, const float* comb,
                             float* h_out, int hc_mult, int hidden, size_t y_stride, hipStream_t stream) {
    if (n <= 0) return;
    const size_t h_stride = static_cast<size_t>(hc_mult) * hidden;
    hipLaunchKernelGGL(k_hc_post_update, dim3((hidden + 255) / 256, n), dim3(256), 0, stream,
                       h_in, y, post, comb, h_out, hc_mult, hidden, h_stride, y_stride,
                       static_cast<size_t>(hc_mult), static_cast<size_t>(hc_mult) * hc_mult);
}

void gpu_rmsnorm(const float* x, const float* w, float* out, int dim, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(k_rmsnorm, dim3(1), dim3(256), 0, stream, x, w, out, dim, eps, 0, 0);
}

void gpu_rmsnorm_rows(int n, const float* x, size_t x_stride, const float* w, float* out, size_t out_stride,
                      int dim, float eps, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm, dim3(1, n), dim3(256), 0, stream, x, w, out, dim, eps, x_stride, out_stride);
}

void gpu_rope_and_quant(float* x, const float* freqs, int n_vecs, int dim, int rope_dim,
                        int pos, bool inverse, int quant_mode, hipStream_t stream) {
    hipLaunchKernelGGL(k_rope_and_quant, dim3(n_vecs), dim3(256), 0, stream,
                       x, freqs, dim, rope_dim, pos, inverse, quant_mode, 0, 0);
}

void gpu_rope_and_quant_rows(int n, float* x, size_t row_stride, const float* freqs, int dim, int rope_dim,
                             int pos, int pos_step, bool inverse, int quant_mode, hipStream_t stream,
                             int n_vecs) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_rope_and_quant, dim3(n_vecs, n), dim3(256), 0, stream,
                       x, freqs, dim, rope_dim, pos, inverse, quant_mode, row_stride, pos_step);
}

void gpu_rope_quant_pack_rows(int n, const float* src, size_t src_stride, uint8_t* dst, size_t dst_stride,
                              const float* freqs, int dim, int rope_dim, int pos, int pos_step, int quant_mode,
                              hipStream_t stream) {
    if (n <= 0) return;
    if (dim > kPackMaxDim || dim % 64 || (quant_mode != 2 && quant_mode != 3))
        throw std::runtime_error("packed KV rows: unsupported width or rounding mode");
    hipLaunchKernelGGL(k_rope_quant_pack, dim3(n), dim3(256), 0, stream, src, src_stride, dst, dst_stride, freqs,
                       dim, rope_dim, pos, pos_step, quant_mode);
}

void gpu_compressor_pool_norm(const float* ck0, const float* ck1, const float* cg0, const float* cg1,
                              const float* norm_w, float* out_latent, int dim, float eps,
                              hipStream_t stream) {
    hipLaunchKernelGGL(k_compressor_pool_norm, dim3(1), dim3(256), 0, stream,
                       ck0, ck1, cg0, cg1, norm_w, out_latent, dim, eps);
}

void gpu_compressor_pool_norm_rows(const float* key, const float* gate, const float* prev_key,
                                   const float* prev_gate, const float* norm, float* latent, int groups,
                                   int first_group, int chunk_base, int dh, float eps, hipStream_t stream) {
    if (groups <= 0) return;
    hipLaunchKernelGGL(k_compressor_pool_norm_rows, dim3(groups), dim3(256), 0, stream,
                       key, gate, prev_key, prev_gate, norm, latent, first_group, chunk_base, dh, eps);
}

void gpu_engram_gate_add(float* h, const float* kv, const float* gate_w,
                         int hc_mult, int hidden, float rms_eps, hipStream_t stream) {
    hipLaunchKernelGGL(k_engram_gate_add, dim3(hc_mult), dim3(256), 0, stream,
                       h, kv, gate_w, hc_mult, hidden, rms_eps, 0, 0);
}

void gpu_engram_gate_add_rows(int n, float* h, const float* kv, const float* gate_w,
                              int hc_mult, int hidden, float rms_eps, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_engram_gate_add, dim3(hc_mult, n), dim3(256), 0, stream,
                       h, kv, gate_w, hc_mult, hidden, rms_eps, static_cast<size_t>(hc_mult) * hidden,
                       static_cast<size_t>(hc_mult + 1) * hidden);
}

void gpu_indexer_score_rows(const float* iq, size_t iq_stride, const float* iw, size_t iw_stride,
                            const uint8_t* ik_cache, int rows, int pos0, int ratio, int n_heads, int head_dim,
                            const IndexerCandidates& cand, float* scores, size_t score_stride, int32_t* positions,
                            bool wmma, hipStream_t stream) {
    const int n_max = (pos0 + rows) / ratio;
    if (rows <= 0 || n_max <= 0) return;
    // Rows score every key up to k_blk blocks and at most k_blk blocks past that.
    const int n_eval = cand.blocks ? std::min(n_max, cand.k_blk * cand.block_size) : n_max;
    if (wmma && !positions && head_dim == 128 && (n_heads == 16 || n_heads == 32) && iq_stride % 4 == 0) {
        auto launch = [&]<int kHeadTiles>() {
            if (cand.blocks) {
                hipLaunchKernelGGL(k_indexer_score_cand_wmma<kHeadTiles>,
                                   dim3((n_eval + kIndexerCandChunk - 1) / kIndexerCandChunk, rows), dim3(256), 0,
                                   stream, iq, iq_stride, iw, iw_stride, ik_cache, pos0, ratio, cand.blocks,
                                   cand.stride, cand.k_blk, cand.block_size, scores, score_stride);
            } else {
                hipLaunchKernelGGL(k_indexer_score_rows_wmma<kHeadTiles>, dim3((rows + 7) / 8), dim3(256), 0, stream,
                                   iq, iq_stride, iw, iw_stride, ik_cache, rows, pos0, ratio, scores, score_stride);
            }
        };
        if (n_heads == 32) launch.template operator()<2>();
        else launch.template operator()<1>();
        DSV41_HIP_CHECK(hipGetLastError());
        return;
    }
    if (n_heads == 32 && head_dim == 128) {
        // Short rows keep enough blocks to fill the GPU; long ones share each query load over more keys.
        const int tile = n_eval <= 8192 ? 64 : 256;
        hipLaunchKernelGGL(k_indexer_score_tiles, dim3((n_eval + tile - 1) / tile, rows), dim3(256), 0, stream, iq,
                           iq_stride, iw, iw_stride, ik_cache, pos0, ratio, tile, cand.blocks, cand.stride,
                           cand.k_blk, cand.block_size, scores, score_stride, positions);
        return;
    }
    hipLaunchKernelGGL(k_indexer_score_rows, dim3(n_eval, rows), dim3(256), 0, stream, iq, iq_stride, iw,
                       iw_stride, ik_cache, pos0, ratio, n_heads, head_dim, cand.blocks, cand.stride, cand.k_blk,
                       cand.block_size, scores, score_stride, positions);
}

bool gpu_indexer_topk_rows(const float* scores, size_t score_stride, int rows, int pos0, int ratio, int topk,
                           int32_t* out, size_t out_stride, hipStream_t stream, int group,
                           const IndexerCandidates& cand) {
    if (topk <= 0 || topk > 2048 || group < 1 || (group > 1 && cand.blocks)) return false;
    if (rows <= 0) return true;
    if (topk <= 512) {
        hipLaunchKernelGGL(k_indexer_topk_rows<512>, dim3(rows), dim3(256), 0, stream, scores, score_stride, pos0,
                           ratio, topk, out, out_stride, group, cand.blocks, cand.stride, cand.k_blk,
                           cand.block_size);
    } else if (topk <= 1024) {
        hipLaunchKernelGGL(k_indexer_topk_rows<1024>, dim3(rows), dim3(256), 0, stream, scores, score_stride, pos0,
                           ratio, topk, out, out_stride, group, cand.blocks, cand.stride, cand.k_blk,
                           cand.block_size);
    } else {
        hipLaunchKernelGGL(k_indexer_topk_rows<2048>, dim3(rows), dim3(256), 0, stream, scores, score_stride, pos0,
                           ratio, topk, out, out_stride, group, cand.blocks, cand.stride, cand.k_blk,
                           cand.block_size);
    }
    return true;
}

void gpu_indexer_block_max_rows(const float* scores, size_t score_stride, int rows, int pos0, int ratio, int bsz,
                                float* out, size_t out_stride, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_indexer_block_max_rows, dim3(rows), dim3(256), 0, stream, scores, score_stride, pos0,
                       ratio, bsz, out, out_stride);
}

void gpu_fill_iota(int32_t* out, int n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_fill_iota, dim3((n + 255) / 256), dim3(256), 0, stream, out, n);
}

void gpu_sparse_window_attn(const float* q, const float* win_ring, int win_start, int n_win, int win_cap,
                            const uint8_t* ckv_cache, const int32_t* topk_idx, int n_sel,
                            const float* attn_sink, float* out_o,
                            int n_heads, int head_dim, hipStream_t stream) {
    static const bool force_ref = std::getenv("DSV41_ATTN_REF") != nullptr;
    if (head_dim == 512 && !force_ref) {
        hipLaunchKernelGGL(k_sparse_window_attn_w8<false>, dim3(n_heads), dim3(256), 0, stream,
                           q, win_ring, win_start, n_win, win_cap, ckv_cache, topk_idx, n_sel,
                           attn_sink, out_o, nullptr, 0, 0, nullptr);
        return;
    }
    hipLaunchKernelGGL(k_sparse_window_attn, dim3(n_heads), dim3(256), 0, stream,
                       q, win_ring, win_start, n_win, win_cap, ckv_cache, topk_idx, n_sel,
                       attn_sink, out_o, head_dim);
}

void gpu_sparse_window_attn_rope(float* q, const float* win_ring, int win_start, int n_win, int win_cap,
                                 const uint8_t* ckv_cache, const int32_t* topk_idx, int n_sel,
                                 const float* attn_sink, float* out_o, int n_heads, int head_dim,
                                 const float* freqs, int rope_dim, int pos,
                                 hipStream_t stream, const DecodeState* state) {
    static const bool force_ref = std::getenv("DSV41_ATTN_REF") != nullptr;
    if (head_dim == 512 && rope_dim == 64 && !force_ref) {
        hipLaunchKernelGGL(k_sparse_window_attn_w8<true>, dim3(n_heads), dim3(256), 0, stream,
                           q, win_ring, win_start, n_win, win_cap, ckv_cache, topk_idx, n_sel,
                           attn_sink, out_o, freqs, pos, 0, nullptr, state);
        return;
    }
    gpu_rope_and_quant(q, freqs, n_heads, head_dim, rope_dim, pos, /*inverse=*/false, /*quant=*/0, stream);
    gpu_sparse_window_attn(q, win_ring, win_start, n_win, win_cap, ckv_cache, topk_idx, n_sel,
                           attn_sink, out_o, n_heads, head_dim, stream);
    gpu_rope_and_quant(out_o, freqs, n_heads, head_dim, rope_dim, pos, /*inverse=*/true, /*quant=*/1, stream);
}

void gpu_moe_router(const float* logits, const float* bias, int n_experts, int topk,
                    float routed_scale, int32_t* out_idx, float* out_w, hipStream_t stream) {
    hipLaunchKernelGGL(k_moe_router, dim3(1), dim3(256), 0, stream,
                       logits, bias, n_experts, topk, routed_scale, out_idx, out_w);
}

bool gpu_gemv_router(GgmlType type, const void* W, const float* x, float* logits, int n_experts, int cols,
                     const float* bias, int topk, float routed_scale, int32_t* out_idx, float* out_w,
                     unsigned int* counter, hipStream_t stream, bool fast_decode) {
    if (type != GgmlType::F32 || n_experts > 512 || cols % 4 != 0 || counter == nullptr) return false;
    if (fast_decode && cols >= 1024) {
        hipLaunchKernelGGL(k_gemv_f32_router_fast, dim3((n_experts + 1) / 2), dim3(256), 0, stream,
                           static_cast<const float*>(W), x, logits, n_experts, cols, bias, topk, routed_scale,
                           out_idx, out_w, counter);
        return true;
    }
    hipLaunchKernelGGL(k_gemv_f32_router, dim3((n_experts + 7) / 8), dim3(256), 0, stream,
                       static_cast<const float*>(W), x, logits, n_experts, cols, bias, topk, routed_scale,
                       out_idx, out_w, counter);
    return true;
}

bool gpu_gemv_swiglu(GgmlType type, const void* W_gate, const void* W_up, const float* x, float* out,
                     int rows, int cols, float limit, hipStream_t stream, bool fast_decode) {
    if (type == GgmlType::Q5_K && cols % 256 == 0 && reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0) {
        hipLaunchKernelGGL((k_gemv_q5_k_dot8<true, false>), dim3((rows + kKQuantRows - 1) / kKQuantRows),
                           dim3(kKQuantThreads), 0, stream, static_cast<const uint8_t*>(W_gate),
                           static_cast<const uint8_t*>(W_up), x, out, rows, cols, 1.0f, false, limit);
        return true;
    }
    if (type != GgmlType::Q8_0 || cols % 32 != 0) return false;
    if (fast_decode && cols >= 1024) {
        hipLaunchKernelGGL((k_gemv_q8_0_swiglu_wpr<2, 4>), dim3((rows + 3) / 4), dim3(256), 0, stream,
                           static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x, out,
                           rows, cols, limit);
        return true;
    }
    hipLaunchKernelGGL(k_gemv_q8_0_swiglu, dim3((rows + 7) / 8), dim3(256), 0, stream,
                       static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x, out,
                       rows, cols, limit);
    return true;
}

void gpu_clamped_swiglu(const float* g, const float* u, float* out, int n, float limit,
                        hipStream_t stream) {
    hipLaunchKernelGGL(k_clamped_swiglu, dim3((n + 255) / 256), dim3(256), 0, stream,
                       g, u, out, n, limit);
}

void gpu_copy_f32(float* dst, const float* src, int n, hipStream_t stream) {
    const int n4 = n / 4;
    hipLaunchKernelGGL(k_copy_f32x4, dim3((n4 + 255) / 256), dim3(256), 0, stream,
                       reinterpret_cast<float4*>(dst), reinterpret_cast<const float4*>(src), n4);
}

void gpu_copy_f32_signal(float* dst, const float* src, int n, uint32_t* flag, uint32_t value,
                         hipStream_t stream, const DecodeState* state) {
    const int n4 = n / 4;
    hipLaunchKernelGGL(k_copy_f32x4_signal, dim3(1), dim3(256), 0, stream,
                       reinterpret_cast<float4*>(dst), reinterpret_cast<const float4*>(src), n4, flag, value, state);
}

void gpu_win_probe_ts(uint64_t* dst_ts, hipStream_t stream) {
    hipLaunchKernelGGL(k_win_probe_ts, dim3(1), dim3(1), 0, stream, dst_ts);
}

void gpu_win_probe_signal(uint32_t* flag, uint32_t seq, uint64_t* dst_ts, hipStream_t stream) {
    hipLaunchKernelGGL(k_win_probe_signal, dim3(1), dim3(1), 0, stream, flag, seq, dst_ts);
}

void gpu_win_wait_host_u32(const uint32_t* flag, uint32_t expected, uint64_t timeout_ticks,
                           uint32_t* timed_out_flag, hipStream_t stream) {
    hipLaunchKernelGGL(k_win_wait_host_u32, dim3(1), dim3(32), 0, stream, flag, expected,
                       static_cast<uint64_t>(timeout_ticks), timed_out_flag);
}

void gpu_sum_rows_f32(float* dst, const float* src, int n, int len, hipStream_t stream) {
    hipLaunchKernelGGL(k_sum_rows_f32, dim3((len + 255) / 256), dim3(256), 0, stream, dst, src, n, len);
}

void gpu_vec_add(float* dst, const float* src, int n, hipStream_t stream) {
    hipLaunchKernelGGL(k_vec_add, dim3((n + 255) / 256), dim3(256), 0, stream, dst, src, n);
}

namespace {

// FP32 -> BF16 bits, round to nearest even; NaN stays a (quiet) NaN instead of rounding into Inf.
__device__ __forceinline__ uint32_t bf16_rne_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

// Grid-stride: n4 groups of 4 values (float4 in, two packed uint32 out), then the n % 4 tail one by one.
__global__ void __launch_bounds__(256)
k_pack_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n4, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (size_t q = first; q < n4; q += stride) {
        const float4 v = reinterpret_cast<const float4*>(src)[q];
        uint2 o;
        o.x = bf16_rne_bits(v.x) | (bf16_rne_bits(v.y) << 16);
        o.y = bf16_rne_bits(v.z) | (bf16_rne_bits(v.w) << 16);
        reinterpret_cast<uint2*>(dst)[q] = o;
    }
    for (size_t i = n4 * 4 + first; i < n; i += stride) dst[i] = static_cast<uint16_t>(bf16_rne_bits(src[i]));
}

} // namespace

void gpu_pack_f32_to_bf16(const float* src, uint16_t* dst, size_t n, hipStream_t stream) {
    if (n == 0) return;
    // float4 / uint2 accesses need 16-byte src and 8-byte dst alignment; otherwise everything goes element-wise.
    const bool vec = (reinterpret_cast<uintptr_t>(src) % 16 == 0) && (reinterpret_cast<uintptr_t>(dst) % 8 == 0);
    const size_t n4 = vec ? n / 4 : 0;
    const size_t work = std::max<size_t>(n4, n - n4 * 4);
    const unsigned blocks = static_cast<unsigned>(std::min<size_t>((work + 255) / 256, 8192));
    hipLaunchKernelGGL(k_pack_f32_to_bf16, dim3(blocks), dim3(256), 0, stream, src, dst, n4, n);
    DSV41_HIP_CHECK(hipGetLastError());
}

template <GgmlType Type>
static void launch_gemv_tokens(const void* W, const float* x, float* y, int n, int rows, int cols,
                               int x_stride, int y_stride, int group_rows, float scale, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4), block(128);
    for (int t = 0; t < n; t += 8) {
        const int size = std::min(n - t, 8);
        const auto* xt = x + static_cast<size_t>(t) * x_stride;
        auto* yt = y + static_cast<size_t>(t) * y_stride;
        if (size > 4) {
            hipLaunchKernelGGL((k_gemv_tokens<Type, 8>), grid, block, 0, stream,
                               static_cast<const uint8_t*>(W), xt, yt, size, rows, cols,
                               x_stride, y_stride, group_rows, scale);
        } else {
            hipLaunchKernelGGL((k_gemv_tokens<Type, 4>), grid, block, 0, stream,
                               static_cast<const uint8_t*>(W), xt, yt, size, rows, cols,
                               x_stride, y_stride, group_rows, scale);
        }
    }
}

void gpu_gemv_tokens(GgmlType type, const void* W, const float* x, float* y, int n, int rows, int cols,
                      int x_stride, int y_stride, int group_rows, float scale, hipStream_t stream) {
    if (n > 1 && x_stride % 4 == 0 && type == GgmlType::Q8_0) {
        launch_gemv_tokens<GgmlType::Q8_0>(W, x, y, n, rows, cols, x_stride, y_stride, group_rows, scale, stream);
    } else if (n > 1 && x_stride % 4 == 0 && type == GgmlType::Q6_K) {
        launch_gemv_tokens<GgmlType::Q6_K>(W, x, y, n, rows, cols, x_stride, y_stride, group_rows, scale, stream);
    } else {
        for (int t = 0; t < n; ++t) {
            const auto* xt = x + static_cast<size_t>(t) * x_stride;
            auto* yt = y + static_cast<size_t>(t) * y_stride;
            if (group_rows) gpu_gemv_grouped(type, W, xt, yt, rows / group_rows, group_rows, cols, stream);
            else gpu_gemv(type, W, xt, yt, rows, cols, scale, false, stream);
        }
    }
}

void gpu_logits_argmax(const float* rows, int n, int cols, int32_t* out, hipStream_t stream) {
    hipLaunchKernelGGL(k_logits_argmax, dim3(n), dim3(256), 0, stream, rows, cols, out);
}

void gpu_batch_window_copy(float* ring, float* undo, int layers, int capacity, int width, int base,
                           int count, int first, bool restore, hipStream_t stream) {
    if (count > first) {
        hipLaunchKernelGGL(k_batch_window_copy, dim3(((count - first) * width + 255) / 256, layers),
                           dim3(256), 0, stream, ring, undo, capacity, width, base, count, first, restore);
    }
}

void gpu_batch_embed(const float* x, float* h, float* pre, int n, int hidden, int hc,
                     int stride, hipStream_t stream) {
    hipLaunchKernelGGL(k_batch_embed, dim3((hidden * hc + 255) / 256, n), dim3(256), 0, stream,
                       x, h, pre, hidden, hc, stride);
}

void gpu_gather_expert_inputs(const float* x, float* gathered, int n, int width, int stride,
                               const int32_t* indices, hipStream_t stream) {
    hipLaunchKernelGGL(k_gather_expert_inputs, dim3((width + 255) / 256, n), dim3(256), 0, stream,
                       x, gathered, width, stride, indices);
}

void gpu_reduce_experts(float* y, const float* rows, const int32_t* ranks, const float* weights,
                         int n, int k, int width, bool add_shared, hipStream_t stream) {
    hipLaunchKernelGGL(k_reduce_experts, dim3((width + 255) / 256, n), dim3(256), 0, stream,
                       y, rows, ranks, weights, k, width, add_shared);
}

namespace {

__global__ void k_prefill_window(const float* ring, const float* staged, float* dst, int w,
                                  int win, int base, int count, int written, bool commit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= written * w) return;
    const int r = i / w, col = i % w;
    if (commit) {
        // At most one writer per ring slot, even when the chunk spans several wraps.
        const int t = count - written + r;
        dst[((base + t) % win) * w + col] = staged[t * w + col];
    } else {
        const int prefix = written - count;
        dst[i] = r < prefix ? ring[((base - prefix + r) % win) * w + col] : staged[(r - prefix) * w + col];
    }
}

// BF16 (bf16_rne) rows [row0, row0 + rows) of the k_prefill_window view (commit = false): row r < prefix is
// ring slot (base - prefix + r) % win, else staged row r - prefix. 4 values per thread (w4 = width / 4).
__global__ void k_prefill_window_bf16(const float* __restrict__ ring, const float* __restrict__ staged,
                                      uint16_t* __restrict__ dst, int w4, int win, int base, int prefix,
                                      int row0, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * w4) return;
    const int r = row0 + i / w4, c = i % w4;
    const float4 v = r < prefix
        ? reinterpret_cast<const float4*>(ring)[static_cast<size_t>((base - prefix + r) % win) * w4 + c]
        : reinterpret_cast<const float4*>(staged)[static_cast<size_t>(r - prefix) * w4 + c];
    uint2 packed;
    packed.x = attn_wmma::bf16_rne(v.x) | (static_cast<uint32_t>(attn_wmma::bf16_rne(v.y)) << 16);
    packed.y = attn_wmma::bf16_rne(v.z) | (static_cast<uint32_t>(attn_wmma::bf16_rne(v.w)) << 16);
    reinterpret_cast<uint2*>(dst)[static_cast<size_t>(r) * w4 + c] = packed;
}

// BF16 bits of packed compressed-KV rows [row0, row0 + rows), 8 dims per thread (d8 = dim / 8).
__global__ void k_ckv_unpack_bf16(const uint8_t* __restrict__ ckv, uint16_t* __restrict__ dst, int d8, int row0,
                                  int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * d8) return;
    const int dim = d8 * 8, d = (i % d8) * 8;
    const size_t r = static_cast<size_t>(row0 + i / d8);
    uint16_t v[8];
    ckv_load8_bf16(ckv + r * ckv_row_bytes(dim), dim, d, v);
    uint4 bits;
    bits.x = v[0] | (static_cast<uint32_t>(v[1]) << 16);
    bits.y = v[2] | (static_cast<uint32_t>(v[3]) << 16);
    bits.z = v[4] | (static_cast<uint32_t>(v[5]) << 16);
    bits.w = v[6] | (static_cast<uint32_t>(v[7]) << 16);
    *reinterpret_cast<uint4*>(dst + r * dim + d) = bits;
}

} // namespace

void gpu_prefill_project(GgmlType type, const void* weights, const float* x, float* y,
                         int tokens, int rows, int cols, int x_stride, int y_stride,
                         int group_rows, hipStream_t stream, float scale) {
    const bool supported = type == GgmlType::Q8_0 || type == GgmlType::Q6_K || type == GgmlType::Q5_K ||
                           type == GgmlType::BF16 || type == GgmlType::F32;
    const size_t weight_bytes = supported ? (cols / ggml_type_block_elems(type)) * ggml_type_block_bytes(type) : 0;
    if (tokens >= 16 && cols % 16 == 0 && x_stride % 4 == 0 && supported && weight_bytes <= 32 * 1024) {
        auto launch = [&]<GgmlType Type, int RowTile>() {
            constexpr int token_tile = 8;
            hipLaunchKernelGGL((k_prefill_lds_project<Type, token_tile, RowTile>),
                               dim3((rows + RowTile - 1) / RowTile), dim3(256), weight_bytes * RowTile, stream,
                               static_cast<const uint8_t*>(weights), x, y, tokens, rows, cols, x_stride,
                               y_stride, group_rows, static_cast<int>(weight_bytes), scale);
        };
        const bool pair_rows = group_rows % 2 == 0 && weight_bytes * 2 <= 32 * 1024;
        switch (type) {
            case GgmlType::Q8_0:
                if (pair_rows) launch.template operator()<GgmlType::Q8_0, 2>();
                else launch.template operator()<GgmlType::Q8_0, 1>();
                return;
            case GgmlType::Q6_K:
                if (pair_rows) launch.template operator()<GgmlType::Q6_K, 2>();
                else launch.template operator()<GgmlType::Q6_K, 1>();
                return;
            case GgmlType::Q5_K: launch.template operator()<GgmlType::Q5_K, 1>(); return;
            case GgmlType::BF16: launch.template operator()<GgmlType::BF16, 1>(); return;
            case GgmlType::F32:  launch.template operator()<GgmlType::F32, 1>(); return;
            default: break;
        }
    }
    gpu_gemv_tokens(type, weights, x, y, tokens, rows, cols, x_stride, y_stride, group_rows, scale, stream);
}

void gpu_prefill_router(const float* logits, float* x, const float* bias, int tokens,
                        int experts, int active, int stride, int hidden, float scale, hipStream_t stream) {
    hipLaunchKernelGGL(k_prefill_router, dim3(tokens), dim3(256), 0, stream,
                       logits, x, bias, experts, active, stride, hidden, scale);
}

void gpu_prefill_window(const float* old_ring, const float* staged, float* dst,
                        int width, int window, int base, int count, bool commit, hipStream_t stream) {
    const int written = commit ? std::min(count, window) : std::min(base, window - 1) + count;
    hipLaunchKernelGGL(k_prefill_window, dim3((written * width + 255) / 256), dim3(256), 0, stream,
                       old_ring, staged, dst, width, window, base, count, written, commit);
}

void gpu_prefill_window_bf16(const float* old_ring, const float* staged, uint16_t* dst, int width, int window,
                             int base, int prefix, int row0, int rows, hipStream_t stream) {
    if (rows <= 0) return;
    const int w4 = width / 4;
    hipLaunchKernelGGL(k_prefill_window_bf16, dim3((rows * w4 + 255) / 256), dim3(256), 0, stream,
                       old_ring, staged, dst, w4, window, base, prefix, row0, rows);
    DSV41_HIP_CHECK(hipGetLastError());
}

void gpu_ckv_unpack_bf16(const uint8_t* ckv, uint16_t* dst, int dim, int row0, int rows, hipStream_t stream) {
    if (rows <= 0) return;
    const int d8 = dim / 8;
    hipLaunchKernelGGL(k_ckv_unpack_bf16, dim3((rows * d8 + 255) / 256), dim3(256), 0, stream, ckv, dst, d8, row0,
                       rows);
    DSV41_HIP_CHECK(hipGetLastError());
}

bool gpu_prefill_attention_kv16_supported(int heads, int dim, int rope_dim, bool wmma) {
    // Same condition as the k_prefill_attn_wmma branch of gpu_prefill_attention.
    static const bool force_ref = std::getenv("DSV41_ATTN_REF") != nullptr;
    return wmma && dim == 512 && rope_dim == 64 && heads % 16 == 0 && !force_ref;
}

bool gpu_prefill_attention_kv16(const float* q, const uint16_t* window16, const void* ckv, bool ckv16,
                                const int32_t* topk, const float* sinks, float* out, int tokens, int base,
                                int prefix, int win, int heads, int dim, int topk_stride, const int* selected,
                                const float* freqs, int rope_dim, hipStream_t stream) {
    if (!gpu_prefill_attention_kv16_supported(heads, dim, rope_dim, true)) return false;
    if (ckv16) {
        hipLaunchKernelGGL((k_prefill_attn_wmma<true, true>), dim3(heads / 16, tokens), dim3(128), 0, stream,
                           q, window16, prefix, win, ckv, topk, topk_stride, selected, sinks, out, freqs, base, heads);
    } else {
        hipLaunchKernelGGL((k_prefill_attn_wmma<true, false>), dim3(heads / 16, tokens), dim3(128), 0, stream,
                           q, window16, prefix, win, ckv, topk, topk_stride, selected, sinks, out, freqs, base, heads);
    }
    DSV41_HIP_CHECK(hipGetLastError());
    return true;
}

void gpu_prefill_attention(float* q, const float* window, const uint8_t* ckv, const int32_t* topk,
                           const float* sinks, float* out, int tokens, int base, int prefix, int win,
                           int heads, int dim, int topk_stride, const int* selected, const int* host_selected,
                           const float* freqs, int rope_dim, bool fuse, bool wmma, hipStream_t stream) {
    static const bool force_ref = std::getenv("DSV41_ATTN_REF") != nullptr;
    if (wmma && dim == 512 && rope_dim == 64 && heads % 16 == 0 && !force_ref) {
        hipLaunchKernelGGL((k_prefill_attn_wmma<false, false>), dim3(heads / 16, tokens), dim3(128), 0, stream,
                           q, static_cast<const void*>(window), prefix, win, static_cast<const void*>(ckv), topk,
                           topk_stride, selected, sinks, out, freqs, base, heads);
        DSV41_HIP_CHECK(hipGetLastError());
    } else if (dim != 512 || rope_dim != 64 || force_ref) {
        for (int t = 0; t < tokens; ++t) {
            const size_t offset = static_cast<size_t>(t) * heads * dim;
            const int n_win = std::min(prefix + t + 1, win);
            const auto* kv = window + static_cast<size_t>(prefix + t + 1 - n_win) * dim;
            gpu_sparse_window_attn_rope(q + offset, kv, 0, n_win, n_win, ckv,
                                         topk + t * topk_stride, host_selected[t], sinks, out + offset,
                                         heads, dim, freqs, rope_dim, base + t, stream);
        }
    } else if (fuse) {
        hipLaunchKernelGGL((k_sparse_window_attn_w8<true, true>), dim3(heads, tokens), dim3(256), 0, stream,
                           q, window, prefix, 0, win, ckv, topk, 0, sinks, out, freqs, base, topk_stride, selected);
    } else {
        for (int t = 0; t < tokens; ++t)
            gpu_rope_and_quant(q + static_cast<size_t>(t) * heads * dim, freqs, heads, dim, rope_dim,
                               base + t, false, 0, stream);
        hipLaunchKernelGGL((k_sparse_window_attn_w8<false, true>), dim3(heads, tokens), dim3(256), 0, stream,
                           q, window, prefix, 0, win, ckv, topk, 0, sinks, out, freqs, base, topk_stride, selected);
        for (int t = 0; t < tokens; ++t)
            gpu_rope_and_quant(out + static_cast<size_t>(t) * heads * dim, freqs, heads, dim, rope_dim,
                               base + t, true, 1, stream);
    }
}

} // namespace dsv41
