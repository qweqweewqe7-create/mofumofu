#include "kernels_blocks.hpp"
#include "kernels_fast.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>

namespace g4 {

namespace {

constexpr int kWaveSize = 32;

__device__ __forceinline__ float shfl_xor_f32_1(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return g4_u32_as_f32((uint32_t)__builtin_amdgcn_mov_dpp((int)g4_f32_as_u32(v), 0xB1, 0xF, 0xF, true));
#else
    return v;
#endif
}

__device__ __forceinline__ float shfl_xor_f32_2(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return g4_u32_as_f32((uint32_t)__builtin_amdgcn_mov_dpp((int)g4_f32_as_u32(v), 0x4E, 0xF, 0xF, true));
#else
    return v;
#endif
}

__device__ __forceinline__ float shfl_xor_f32_4(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return g4_u32_as_f32((uint32_t)__builtin_amdgcn_ds_swizzle((int)g4_f32_as_u32(v), 0x101F));
#else
    return v;
#endif
}

__device__ __forceinline__ float shfl_xor_f32_8(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return g4_u32_as_f32((uint32_t)__builtin_amdgcn_ds_swizzle((int)g4_f32_as_u32(v), 0x201F));
#else
    return v;
#endif
}

__device__ __forceinline__ float shfl_xor_f32_16(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int b = (int)g4_f32_as_u32(v);
    return g4_u32_as_f32((uint32_t)__builtin_amdgcn_permlanex16(b, b, 0x76543210, 0xFEDCBA98, false, false));
#else
    return v;
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += shfl_xor_f32_1(v);
    v += shfl_xor_f32_2(v);
    v += shfl_xor_f32_4(v);
    v += shfl_xor_f32_8(v);
    v += shfl_xor_f32_16(v);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, shfl_xor_f32_1(v));
    v = fmaxf(v, shfl_xor_f32_2(v));
    v = fmaxf(v, shfl_xor_f32_4(v));
    v = fmaxf(v, shfl_xor_f32_8(v));
    v = fmaxf(v, shfl_xor_f32_16(v));
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_max(float v) {
    v = fmaxf(v, shfl_xor_f32_1(v));
    v = fmaxf(v, shfl_xor_f32_2(v));
    v = fmaxf(v, shfl_xor_f32_4(v));
    v = fmaxf(v, shfl_xor_f32_8(v));
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
    v += shfl_xor_f32_1(v);
    v += shfl_xor_f32_2(v);
    v += shfl_xor_f32_4(v);
    v += shfl_xor_f32_8(v);
    return v;
}

__device__ __forceinline__ float fast_exp2f(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float block_reduce_sum(float v, float * smem) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float tot = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (threadIdx.x == 0) smem[0] = tot;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v, float * smem) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float mx = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) mx = warp_reduce_max(mx);
    if (threadIdx.x == 0) smem[0] = mx;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f;
    constexpr float kCoef        = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * x * (1.0f + kCoef * x * x)));
}

__device__ __forceinline__ uint16_t fp32_to_bf16_rne(float f) {
    uint32_t u = g4_f32_as_u32(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ int sdot4_i8(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return c;
#endif
}

using int32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
using halfx8_t  = __attribute__((ext_vector_type(8))) _Float16;
using floatx8_t = __attribute__((ext_vector_type(8))) float;

template <bool A_SIGNED, bool B_SIGNED>
__device__ __forceinline__ int32x8_t wmma_i32_16x16x16_iu8(int32x2_t a, int32x2_t b, int32x8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A_SIGNED, a, B_SIGNED, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ floatx8_t wmma_f32_16x16x16_f16(halfx8_t a, halfx8_t b, floatx8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ floatx8_t wmma_f32_16x16x16_fp8(int32x2_t a, int32x2_t b, floatx8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t cvt_pk_fp8_f32(float a, float b, uint32_t old, bool hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    return hi ? (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(a, b, (int)old, true)
              : (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(a, b, (int)old, false);
#else
    (void)a; (void)b; (void)hi;
    return old;
#endif
}

__device__ __forceinline__ int32x2_t load_i8x8_lds(const int8_t * p) {
    int32x2_t v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

__device__ __forceinline__ uint32_t load_u32_fast(const void * p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint4 load_u128_fast(const void * p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// ---- Quantize 32 floats held across one wave32 into one block_q8_1 ----
__device__ __forceinline__ void wave32_store_q8_1(float val, block_q8_1 & out) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(val);
    amax = warp_reduce_max(amax);
    amax = __shfl(amax, 0, 32);

    const float d  = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(val * id);
    q = max(-127, min(127, q));
    out.qs[lane] = (int8_t)q;

    float sum_q = warp_reduce_sum((float)q);
    if (lane == 0) {
        out.d = d;
        out.s = d * sum_q;
    }
}

__global__ void k_quantize_q8_1(const float * X, block_q8_1 * Y, int32_t M, int32_t K) {
    const int nb = K >> 5;
    const int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.y;
    if (m >= M || warp_global >= nb) return;

    const float val = X[(size_t)m * K + (warp_global << 5) + lane];
    wave32_store_q8_1(val, Y[(size_t)m * nb + warp_global]);
}

__global__ void k_rms_norm_q8_1(
    const float * x, const float * w, block_q8_1 * q8_out, float * fp32_out,
    int32_t M, int32_t dim, float eps) {
    __shared__ float smem[32];
    const int m = blockIdx.x;
    if (m >= M) return;

    const float * xr = x + (size_t)m * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / (float)dim + eps);

    const int nb = dim >> 5;
    const int n_warps = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    block_q8_1 * yr_q8 = q8_out + (size_t)m * nb;
    float * yr_fp32 = fp32_out ? (fp32_out + (size_t)m * dim) : nullptr;

    for (int b = wid; b < nb; b += n_warps) {
        const int idx = (b << 5) + lane;
        const float v = xr[idx] * inv_rms * (w ? w[idx] : 1.0f);
        if (yr_fp32) yr_fp32[idx] = v;
        wave32_store_q8_1(v, yr_q8[b]);
    }
}

__device__ __forceinline__ void wave32_store_q8_soa(float val, int8_t * qs_dst, float * d_dst) {
    const int lane = threadIdx.x & 31;
    float amax = warp_reduce_max(fabsf(val));
    amax = __shfl(amax, 0, 32);
    const float d  = amax * (1.0f / 127.0f);
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(val * id)));
    qs_dst[lane] = (int8_t)q;
    if (lane == 0) *d_dst = d;
}

inline void g4_q8_soa_ptrs(void * buf, int32_t M, int32_t K, int8_t *& qs, float *& d) {
    const size_t m_tile = ((size_t)M + 127ull) & ~127ull;
    const size_t qs_bytes = m_tile * (size_t)K;
    const size_t d_off = (qs_bytes + 255ull) & ~255ull;
    qs = (int8_t *)buf;
    d  = (float *)((uint8_t *)buf + d_off);
}

inline void g4_q8_soa_ptrs_const(const void * buf, int32_t M, int32_t K, const int8_t *& qs, const float *& d) {
    const size_t m_tile = ((size_t)M + 127ull) & ~127ull;
    const size_t qs_bytes = m_tile * (size_t)K;
    const size_t d_off = (qs_bytes + 255ull) & ~255ull;
    qs = (const int8_t *)buf;
    d  = (const float *)((const uint8_t *)buf + d_off);
}

__global__ __launch_bounds__(256) void k_quantize_q8_soa_tiled(
    const float * __restrict__ X, int8_t * __restrict__ qs_out, float * __restrict__ d_out,
    int32_t M, int32_t K) {
    const int nb = K >> 5;
    const int b  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.y;
    if (m >= M || b >= nb) return;
    const float val = X[(size_t)m * K + (b << 5) + lane];
    const size_t blk = (size_t)(m >> 7) * (size_t)nb + (size_t)b;
    const int r = m & 127;
    wave32_store_q8_soa(val, qs_out + (blk << 12) + ((size_t)r << 5), d_out + (blk << 7) + r);
}

__global__ __launch_bounds__(256) void k_rms_norm_q8_soa_tiled(
    const float * __restrict__ x, const float * __restrict__ w,
    int8_t * __restrict__ qs_out, float * __restrict__ d_out,
    int32_t M, int32_t dim, float eps) {
    __shared__ float smem[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const float * xr = x + (size_t)m * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / (float)dim + eps);
    const int nb = dim >> 5;
    const int n_warps = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t tile_blk = (size_t)(m >> 7) * (size_t)nb;
    const int r = m & 127;
    for (int b = wid; b < nb; b += n_warps) {
        const int idx = (b << 5) + lane;
        const float v = xr[idx] * inv_rms * (w ? w[idx] : 1.0f);
        const size_t blk = tile_blk + (size_t)b;
        wave32_store_q8_soa(v, qs_out + (blk << 12) + ((size_t)r << 5), d_out + (blk << 7) + r);
    }
}

__global__ __launch_bounds__(256) void k_geglu_q8_soa_tiled(
    const float * __restrict__ gate, const float * __restrict__ up,
    int8_t * __restrict__ qs_out, float * __restrict__ d_out,
    int32_t M, int32_t dim) {
    const int nb = dim >> 5;
    const int b  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.y;
    if (m >= M || b >= nb) return;
    const size_t idx = (size_t)m * dim + (b << 5) + lane;
    const float val = gelu_tanh_f32(gate[idx]) * up[idx];
    const size_t blk = (size_t)(m >> 7) * (size_t)nb + (size_t)b;
    const int r = m & 127;
    wave32_store_q8_soa(val, qs_out + (blk << 12) + ((size_t)r << 5), d_out + (blk << 7) + r);
}

__global__ void k_geglu_q8_1(const float * gate, const float * up, block_q8_1 * q8_out, int32_t M, int32_t dim) {
    const int nb = dim >> 5;
    const int b  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.y;
    if (m >= M || b >= nb) return;

    const size_t idx = (size_t)m * dim + (b << 5) + lane;
    const float val = gelu_tanh_f32(gate[idx]) * up[idx];
    wave32_store_q8_1(val, q8_out[(size_t)m * nb + b]);
}

__device__ __forceinline__ _Float16 clamp_f32_to_f16(float v) {
    return (_Float16)fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__global__ __launch_bounds__(256) void k_fp32_to_f16(
    const float * __restrict__ X, _Float16 * __restrict__ Y, int64_t n_elems) {
    const int64_t idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n4 = n_elems >> 2;
    if (idx4 < n4) {
        const float4 v = ((const float4 *)X)[idx4];
        _Float16 h[4] = {clamp_f32_to_f16(v.x), clamp_f32_to_f16(v.y),
                         clamp_f32_to_f16(v.z), clamp_f32_to_f16(v.w)};
        uint2 pk;
        __builtin_memcpy(&pk, h, 8);
        ((uint2 *)Y)[idx4] = pk;
    } else if (idx4 == n4) {
        for (int64_t i = n4 << 2; i < n_elems; ++i) Y[i] = clamp_f32_to_f16(X[i]);
    }
}

__global__ __launch_bounds__(256) void k_fp32_to_f16_tiled(
    const float * __restrict__ X, _Float16 * __restrict__ Y, int32_t M, int32_t K) {
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nb = K >> 5;
    const int b = blockIdx.x * 8 + wid;
    if (m >= M || b >= nb) return;
    const float v = X[(size_t)m * K + (b << 5) + lane];
    const size_t dst = (((size_t)(m >> 7) * (size_t)nb + (size_t)b) << 12) + ((size_t)(m & 127) << 5) + (size_t)lane;
    Y[dst] = clamp_f32_to_f16(v);
}

__global__ __launch_bounds__(256) void k_rms_norm_f16(
    const float * __restrict__ x, const float * __restrict__ w,
    _Float16 * __restrict__ f16_out, float * __restrict__ fp32_out,
    int32_t M, int32_t dim, float eps, bool out_tiled) {
    __shared__ float smem[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const float * xr = x + (size_t)m * dim;
    _Float16 * yh = f16_out + (size_t)m * dim;
    float * yf = fp32_out ? (fp32_out + (size_t)m * dim) : nullptr;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / (float)dim + eps);
    const size_t nb = (size_t)(dim >> 5);
    const size_t tile_base = out_tiled ? ((((size_t)(m >> 7) * nb) << 12) + ((size_t)(m & 127) << 5)) : 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i] * inv_rms * (w ? w[i] : 1.0f);
        if (yf) yf[i] = v;
        const _Float16 hv = clamp_f32_to_f16(v);
        if (out_tiled) f16_out[tile_base + (((size_t)(i >> 5)) << 12) + (size_t)(i & 31)] = hv;
        else yh[i] = hv;
    }
}

__global__ __launch_bounds__(256) void k_geglu_f16_tiled(
    const float * __restrict__ gate, const float * __restrict__ up,
    _Float16 * __restrict__ f16_out, int32_t M, int32_t dim) {
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nb = dim >> 5;
    const int b = blockIdx.x * 8 + wid;
    if (m >= M || b >= nb) return;
    const size_t src = (size_t)m * dim + (b << 5) + lane;
    const _Float16 hv = clamp_f32_to_f16(gelu_tanh_f32(gate[src]) * up[src]);
    const size_t dst = (((size_t)(m >> 7) * (size_t)nb + (size_t)b) << 12) + ((size_t)(m & 127) << 5) + (size_t)lane;
    f16_out[dst] = hv;
}

__global__ __launch_bounds__(256) void k_geglu_f16(
    const float * __restrict__ gate, const float * __restrict__ up,
    _Float16 * __restrict__ f16_out, int64_t n_elems) {
    const int64_t idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n4 = n_elems >> 2;
    if (idx4 < n4) {
        const float4 g = ((const float4 *)gate)[idx4];
        const float4 u = ((const float4 *)up)[idx4];
        _Float16 h[4] = {
            clamp_f32_to_f16(gelu_tanh_f32(g.x) * u.x),
            clamp_f32_to_f16(gelu_tanh_f32(g.y) * u.y),
            clamp_f32_to_f16(gelu_tanh_f32(g.z) * u.z),
            clamp_f32_to_f16(gelu_tanh_f32(g.w) * u.w)
        };
        uint2 pk;
        __builtin_memcpy(&pk, h, 8);
        ((uint2 *)f16_out)[idx4] = pk;
    } else if (idx4 == n4) {
        for (int64_t i = n4 << 2; i < n_elems; ++i) {
            f16_out[i] = clamp_f32_to_f16(gelu_tanh_f32(gate[i]) * up[i]);
        }
    }
}

__global__ __launch_bounds__(256) void k_fp32_to_fp8_rows(
    const float * __restrict__ X, uint8_t * __restrict__ Y_fp8, float * __restrict__ Y_sc,
    int32_t M, int32_t dim) {
    __shared__ float smem[32];
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;
    const float * xr = X + (size_t)m * dim;
    uint8_t * yo     = Y_fp8 + (size_t)m * dim;
    float amax = 0.0f;
    for (int i = tid * 4; i < dim; i += 256 * 4) {
        const float4 v = *(const float4 *)(xr + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    const float sc  = fmaxf(block_reduce_max(amax, smem) * (1.0f / 240.0f), 1e-12f);
    const float isc = 1.0f / sc;
    if (tid == 0) Y_sc[m] = sc;
    for (int i = tid * 4; i < dim; i += 256 * 4) {
        const float4 v = *(const float4 *)(xr + i);
        uint32_t u = 0;
        u = cvt_pk_fp8_f32(v.x * isc, v.y * isc, u, false);
        u = cvt_pk_fp8_f32(v.z * isc, v.w * isc, u, true);
        *(uint32_t *)(yo + i) = u;
    }
}

__global__ __launch_bounds__(256) void k_rms_norm_fp8(
    const float * __restrict__ x, const float * __restrict__ w,
    uint8_t * __restrict__ fp8_out, float * __restrict__ fp8_sc,
    int32_t M, int32_t dim, float eps) {
    __shared__ float smem[32];
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;
    const float * xr = x + (size_t)m * dim;
    uint8_t * yo     = fp8_out + (size_t)m * dim;
    float ss = 0.0f;
    for (int i = tid * 4; i < dim; i += 256 * 4) {
        const float4 v = *(const float4 *)(xr + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / (float)dim + eps);
    __syncthreads();
    float amax = 0.0f;
    for (int i = tid * 4; i < dim; i += 256 * 4) {
        const float4 v = *(const float4 *)(xr + i);
        const float4 ww = w ? *(const float4 *)(w + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x * ww.x), fabsf(v.y * ww.y)),
                                 fmaxf(fabsf(v.z * ww.z), fabsf(v.w * ww.w))));
    }
    const float sc  = fmaxf((block_reduce_max(amax, smem) * inv_rms) * (1.0f / 240.0f), 1e-12f);
    const float ksc = inv_rms / sc;
    if (tid == 0) fp8_sc[m] = sc;
    for (int i = tid * 4; i < dim; i += 256 * 4) {
        const float4 v  = *(const float4 *)(xr + i);
        const float4 ww = w ? *(const float4 *)(w + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        uint32_t u = 0;
        u = cvt_pk_fp8_f32(v.x * ww.x * ksc, v.y * ww.y * ksc, u, false);
        u = cvt_pk_fp8_f32(v.z * ww.z * ksc, v.w * ww.w * ksc, u, true);
        *(uint32_t *)(yo + i) = u;
    }
}

__global__ __launch_bounds__(256) void k_geglu_fp8(
    float * __restrict__ gate, const float * __restrict__ up,
    uint8_t * __restrict__ fp8_out, float * __restrict__ fp8_sc,
    int32_t M, int32_t dim) {
    __shared__ float smem[32];
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;
    float * gr       = gate + (size_t)m * dim;
    const float * ur = up   + (size_t)m * dim;
    uint8_t * yo     = fp8_out + (size_t)m * dim;
    float amax = 0.0f;
    for (int i = tid * 4; i < dim; i += 256 * 4) {
        const float4 g = *(const float4 *)(gr + i);
        const float4 u = *(const float4 *)(ur + i);
        float4 o;
        o.x = gelu_tanh_f32(g.x) * u.x;
        o.y = gelu_tanh_f32(g.y) * u.y;
        o.z = gelu_tanh_f32(g.z) * u.z;
        o.w = gelu_tanh_f32(g.w) * u.w;
        *(float4 *)(gr + i) = o;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))));
    }
    const float sc  = fmaxf(block_reduce_max(amax, smem) * (1.0f / 240.0f), 1e-12f);
    const float isc = 1.0f / sc;
    if (tid == 0) fp8_sc[m] = sc;
    for (int i = tid * 4; i < dim; i += 256 * 4) {
        const float4 o = *(const float4 *)(gr + i);
        uint32_t pk = 0;
        pk = cvt_pk_fp8_f32(o.x * isc, o.y * isc, pk, false);
        pk = cvt_pk_fp8_f32(o.z * isc, o.w * isc, pk, true);
        *(uint32_t *)(yo + i) = pk;
    }
}

// ============================================================================
// Fused Zero-Barrier Wave32 Small Ops (Q-Norm+RoPE, KV-Norm+RoPE+Store, PostNorm+Add+PreNorm)
// ============================================================================

template <int HEAD_DIM>
__global__ void k_qnorm_rope_neox_wave32(
    float * __restrict__ q,
    const float * __restrict__ q_norm_w,
    const float * __restrict__ rope_freqs,
    const int32_t * __restrict__ positions,
    int32_t M,
    int32_t n_heads,
    float eps,
    float freq_base) {
    constexpr int kElems = HEAD_DIM / 32;      // 8 for D256, 16 for D512
    constexpr int kHalfE = kElems / 2;         // 4 for D256, 8 for D512
    constexpr int kHalfD = HEAD_DIM / 2;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head_global = blockIdx.x * (blockDim.x >> 5) + wid;
    if (head_global >= M * n_heads) return;

    const int m = head_global / n_heads;
    float * qp = q + (size_t)head_global * HEAD_DIM;

    float v[kElems];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const float x = qp[i * 32 + lane];
        v[i] = x;
        ss += x * x;
    }
    ss = warp_reduce_sum(ss);
    const float inv_rms = rsqrtf(__shfl(ss, 0, 32) * (1.0f / (float)HEAD_DIM) + eps);

    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        v[i] = v[i] * inv_rms * q_norm_w[i * 32 + lane];
    }

    const float pos = (float)positions[m];
    const float theta_scale = powf(freq_base, -2.0f / (float)HEAD_DIM);
    #pragma unroll
    for (int i = 0; i < kHalfE; ++i) {
        const int j = i * 32 + lane;
        const float ff = rope_freqs ? rope_freqs[j] : 1.0f;
        float x0 = v[i];
        float x1 = v[i + kHalfE];
        if (ff > 0.0f && ff < 1e20f) {
            const float angle = (pos * powf(theta_scale, (float)j)) / ff;
            float s, c;
            __sincosf(angle, &s, &c);
            const float r0 = x0 * c - x1 * s;
            const float r1 = x0 * s + x1 * c;
            x0 = r0;
            x1 = r1;
        }
        qp[j]          = x0;
        qp[j + kHalfD] = x1;
    }
}

template <int HEAD_DIM>
__global__ void k_kv_norm_rope_store_q8_wave32(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    const float * __restrict__ k_norm_w,
    const float * __restrict__ rope_freqs,
    const int32_t * __restrict__ positions,
    int8_t * __restrict__ k_qs,
    uint16_t * __restrict__ k_d,
    int8_t * __restrict__ v_qs,
    uint16_t * __restrict__ v_d,
    int32_t M,
    int32_t n_kv_heads,
    int32_t cache_capacity,
    bool is_swa_ring,
    bool single_v_k_eq_v,
    float eps,
    float freq_base) {
    constexpr int kElems = HEAD_DIM / 32;
    constexpr int kHalfE = kElems / 2;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx_global = blockIdx.x * (blockDim.x >> 5) + wid;
    if (idx_global >= M * n_kv_heads) return;

    const int m   = idx_global / n_kv_heads;
    const int hkv = idx_global % n_kv_heads;
    const int32_t pos = positions[m];
    const int32_t slot_pos = is_swa_ring ? (pos % cache_capacity) : pos;
    if (slot_pos < 0 || slot_pos >= cache_capacity) return;

    const size_t tok_idx  = (size_t)hkv * cache_capacity + slot_pos;
    int8_t * vq_dst       = v_qs + tok_idx * HEAD_DIM;
    uint16_t * vd_dst     = v_d  + tok_idx * kElems;
    const float * vp      = v_src + (size_t)idx_global * HEAD_DIM;

    // 1. Weightless RMSNorm on V -> quantize each 32-elem contiguous block into Head-Major SoA V_cache
    float vv[kElems];
    float ss_v = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const float x = vp[i * 32 + lane];
        vv[i] = x;
        ss_v += x * x;
    }
    ss_v = warp_reduce_sum(ss_v);
    const float inv_v = rsqrtf(__shfl(ss_v, 0, 32) * (1.0f / (float)HEAD_DIM) + eps);

    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const float val = vv[i] * inv_v;
        float amax = warp_reduce_max(fabsf(val));
        amax = __shfl(amax, 0, 32);
        const float d  = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(val * id)));
        vq_dst[i * 32 + lane] = (int8_t)q;
        if (lane == 0) vd_dst[i] = fp32_to_fp16(d);
    }

    if (single_v_k_eq_v) return;

    // 2. 2-buffer mode: K RMSNorm + NEOX RoPE -> store Head-Major SoA K_cache
    int8_t * kq_dst   = k_qs + tok_idx * HEAD_DIM;
    uint16_t * kd_dst = k_d  + tok_idx * kElems;
    const float * kp  = k_src + (size_t)idx_global * HEAD_DIM;
    float kv[kElems];
    float ss_k = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const float x = kp[i * 32 + lane];
        kv[i] = x;
        ss_k += x * x;
    }
    ss_k = warp_reduce_sum(ss_k);
    const float inv_k = rsqrtf(__shfl(ss_k, 0, 32) * (1.0f / (float)HEAD_DIM) + eps);

    #pragma unroll
    for (int i = 0; i < kElems; ++i) kv[i] = kv[i] * inv_k * k_norm_w[i * 32 + lane];

    const float theta_scale = powf(freq_base, -2.0f / (float)HEAD_DIM);
    #pragma unroll
    for (int i = 0; i < kHalfE; ++i) {
        const int j = i * 32 + lane;
        const float ff = rope_freqs ? rope_freqs[j] : 1.0f;
        if (ff > 0.0f && ff < 1e20f) {
            const float angle = ((float)pos * powf(theta_scale, (float)j)) / ff;
            float s, c;
            __sincosf(angle, &s, &c);
            const float x0 = kv[i];
            const float x1 = kv[i + kHalfE];
            kv[i]          = x0 * c - x1 * s;
            kv[i + kHalfE] = x0 * s + x1 * c;
        }
    }

    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const float val = kv[i];
        float amax = warp_reduce_max(fabsf(val));
        amax = __shfl(amax, 0, 32);
        const float d  = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(val * id)));
        kq_dst[i * 32 + lane] = (int8_t)q;
        if (lane == 0) kd_dst[i] = fp32_to_fp16(d);
    }
}

__global__ void k_post_norm_add_pre_norm_q8_1(
    float * __restrict__ x,
    const float * __restrict__ proj,
    const float * __restrict__ post_w,
    const float * __restrict__ scale_dev,
    const float * __restrict__ next_pre_w,
    block_q8_1 * __restrict__ next_q8_out,
    float * __restrict__ next_fp32_out,
    int32_t M,
    int32_t dim,
    float eps) {
    // Optimized single-pass-load (5376 / 256 = 21 elems/thread in registers -> zero redundant global reads!)
    __shared__ float smem[32];
    const int m = blockIdx.x;
    if (m >= M) return;

    float * xr = x + (size_t)m * dim;
    const float * pr = proj + (size_t)m * dim;

    // Pass 1: load pr into registers (up to 24 elems/thread for dim <= 6144) and sum squares
    float p_reg[24];
    float ss_p = 0.0f;
    int cnt = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = pr[i];
        if (cnt < 24) p_reg[cnt] = v;
        cnt++;
        ss_p += v * v;
    }
    const float inv_p = rsqrtf(block_reduce_sum(ss_p, smem) / (float)dim + eps);
    const float layer_scale = scale_dev ? scale_dev[0] : 1.0f;

    // Pass 2: update residual x in-place using cached p_reg, accumulate ss_x
    float ss_x = 0.0f;
    int idx_r = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float pv = (idx_r < 24) ? p_reg[idx_r] : pr[i];
        idx_r++;
        const float nx = (xr[i] + pv * inv_p * post_w[i]) * layer_scale;
        xr[i] = nx;
        ss_x += nx * nx;
    }

    if (!next_q8_out && !next_fp32_out) return;

    const float inv_x = rsqrtf(block_reduce_sum(ss_x, smem) / (float)dim + eps);

    // Pass 3: contiguous wave32 Q8_1 quantization from L1-hot xr
    const int nb = dim >> 5;
    const int n_warps = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    block_q8_1 * yr_q8 = next_q8_out ? (next_q8_out + (size_t)m * nb) : nullptr;
    float * yr_fp32 = next_fp32_out ? (next_fp32_out + (size_t)m * dim) : nullptr;

    for (int b = wid; b < nb; b += n_warps) {
        const int idx = (b << 5) + lane;
        const float v = xr[idx] * inv_x * (next_pre_w ? next_pre_w[idx] : 1.0f);
        if (yr_fp32) yr_fp32[idx] = v;
        if (yr_q8) wave32_store_q8_1(v, yr_q8[b]);
    }
}

// ============================================================================
// Multi-Column (M = 1..4) sdot4 GEMV Kernels
// One wave32 computes ONE output row n for ALL M columns simultaneously,
// reading each weight block from VRAM ONCE!
// ============================================================================

// Fix the FP32 operation order across the M=1 decode and M=2/3 verify
// instantiations. A different projection rounding can change the next Q8 codes.
__device__ __forceinline__ float q4_k_accumulate(float acc, const block_q8_1& a, const block_q8_1& b,
                                                 float d0, float m0, float d1, float m1, int q0, int q1) {
#pragma clang fp reassociate(off) contract(off)
    const float right = __builtin_fmaf(d1 * b.d, (float)q1, -m1 * b.s);
    const float pair = __builtin_fmaf(d0 * a.d, (float)q0, right - m0 * a.s);
    return acc + pair;
}

template <int M_COLS>
__global__ void k_gemv_q4_K_sdot4(
    const block_q4_K * __restrict__ W,
    const block_q8_1 * __restrict__ X,
    float * __restrict__ Y,
    int32_t N,
    int32_t K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + wid;
    if (n >= N) return;

    const int nb_k = K >> 8;     // number of 256-elem Q4_K blocks per row
    const int nb_x = K >> 5;     // number of 32-elem Q8_1 blocks per row
    const block_q4_K * row_w = W + (size_t)n * nb_k;

    float acc[M_COLS];
    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) acc[m] = 0.0f;

    // Each lane handles one full Q4_K block at a time (stride 32 blocks across wave32)
    // Wait: for K=5376, nb_k=21 (<32), so instead assign 4 lanes per Q4_K block (1 lane per 64-elem chunk)!
    // 32 lanes = 8 Q4_K blocks processed in parallel -> full wave utilization even for K=2048..21504!
    const int blk_in_wave = lane >> 2;  // 0..7
    const int chunk       = lane & 3;   // 0..3 (each chunk = 64 elements = 32 bytes of qs)

    for (int ib = blk_in_wave; ib < nb_k; ib += 8) {
        const block_q4_K & b = row_w[ib];
        const float d    = fp16_to_fp32(b.d);
        const float dmin = fp16_to_fp32(b.dmin);

        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(chunk * 2 + 0, b.scales, sc0, m0);
        get_scale_min_k4(chunk * 2 + 1, b.scales, sc1, m1);

        const float d1  = d * (float)sc0;
        const float dm1 = dmin * (float)m0;
        const float d2  = d * (float)sc1;
        const float dm2 = dmin * (float)m1;

        // 2x 128-bit coalesced vector loads (32 bytes of Q4 nibbles, 16-byte aligned in block_q4_K!)
        const uint8_t * qp = b.qs + chunk * 32;
        const uint4 v0 = load_u128_fast(qp + 0);
        const uint4 v1 = load_u128_fast(qp + 16);
        const uint32_t w8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

        const int xb0 = ib * 8 + chunk * 2 + 0;
        const int xb1 = ib * 8 + chunk * 2 + 1;

        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const block_q8_1 & x0 = X[(size_t)m * nb_x + xb0];
            const block_q8_1 & x1 = X[(size_t)m * nb_x + xb1];
            const uint4 xv0a = load_u128_fast(x0.qs + 0);
            const uint4 xv0b = load_u128_fast(x0.qs + 16);
            const uint4 xv1a = load_u128_fast(x1.qs + 0);
            const uint4 xv1b = load_u128_fast(x1.qs + 16);
            const int32_t x0a[8] = {(int32_t)xv0a.x, (int32_t)xv0a.y, (int32_t)xv0a.z, (int32_t)xv0a.w,
                                    (int32_t)xv0b.x, (int32_t)xv0b.y, (int32_t)xv0b.z, (int32_t)xv0b.w};
            const int32_t x1a[8] = {(int32_t)xv1a.x, (int32_t)xv1a.y, (int32_t)xv1a.z, (int32_t)xv1a.w,
                                    (int32_t)xv1b.x, (int32_t)xv1b.y, (int32_t)xv1b.z, (int32_t)xv1b.w};

            int dot0 = 0, dot1 = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t w4 = w8[k];
                dot0 = sdot4_i8((int)(w4 & 0x0F0F0F0Fu),        x0a[k], dot0);
                dot1 = sdot4_i8((int)((w4 >> 4) & 0x0F0F0F0Fu), x1a[k], dot1);
            }
            acc[m] = q4_k_accumulate(acc[m], x0, x1, d1, dm1, d2, dm2, dot0, dot1);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = acc[m];
    }
}



template <int M_COLS>
__global__ void k_gemv_q6_K_sdot4(
    const block_q6_K * __restrict__ W,
    const block_q8_1 * __restrict__ X,
    float * __restrict__ Y,
    int32_t N,
    int32_t K) {
#pragma clang fp reassociate(off) contract(off)
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + wid;
    if (n >= N) return;

    const int nb_k = K >> 8;
    const int nb_x = K >> 5;
    const block_q6_K * row_w = W + (size_t)n * nb_k;

    float acc[M_COLS];
    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) acc[m] = 0.0f;

    // 4 lanes per Q6_K block (each lane handles 2x32 = 64 elements = half of one 128-elem half, low VGPRs!)
    const int blk_in_wave = lane >> 2;  // 0..7
    const int sub         = lane & 3;   // 0..3: half_id = sub >> 1, pair = sub & 1 (0 -> q1/q3, 1 -> q2/q4)
    const int half_id     = sub >> 1;
    const int pair        = sub & 1;

    for (int ib = blk_in_wave; ib < nb_k; ib += 8) {
        const block_q6_K & b = row_w[ib];
        const float d = fp16_to_fp32(b.d);
        const uint8_t * ql = b.ql + half_id * 64 + pair * 32;
        const uint8_t * qh = b.qh + half_id * 32;
        const int8_t  * sc = b.scales + half_id * 8;

        // Low VGPR streaming: load 32B ql + 32B qh via 128-bit vector loads!
        const uint4 l_v0 = load_u128_fast(ql + 0);
        const uint4 l_v1 = load_u128_fast(ql + 16);
        const uint4 h_v0 = load_u128_fast(qh + 0);
        const uint4 h_v1 = load_u128_fast(qh + 16);
        const uint32_t l_arr[8] = {l_v0.x, l_v0.y, l_v0.z, l_v0.w, l_v1.x, l_v1.y, l_v1.z, l_v1.w};
        const uint32_t h_arr[8] = {h_v0.x, h_v0.y, h_v0.z, h_v0.w, h_v1.x, h_v1.y, h_v1.z, h_v1.w};

        const int sh_lo = pair * 2;       // 0 for q1, 2 for q2
        const int sh_hi = 4 + pair * 2;   // 4 for q3, 6 for q4
        const int grp_lo = pair;          // 0 or 1
        const int grp_hi = 2 + pair;      // 2 or 3
        const int s_lo0 = (int)sc[grp_lo * 2 + 0], s_lo1 = (int)sc[grp_lo * 2 + 1];
        const int s_hi0 = (int)sc[grp_hi * 2 + 0], s_hi1 = (int)sc[grp_hi * 2 + 1];

        const int xb_base = ib * 8 + half_id * 4;
        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const block_q8_1 & x_lo = X[(size_t)m * nb_x + xb_base + grp_lo];
            const block_q8_1 & x_hi = X[(size_t)m * nb_x + xb_base + grp_hi];
            const uint4 xla = load_u128_fast(x_lo.qs + 0);
            const uint4 xlb = load_u128_fast(x_lo.qs + 16);
            const uint4 xha = load_u128_fast(x_hi.qs + 0);
            const uint4 xhb = load_u128_fast(x_hi.qs + 16);
            const int32_t xlp[8] = {(int32_t)xla.x, (int32_t)xla.y, (int32_t)xla.z, (int32_t)xla.w,
                                    (int32_t)xlb.x, (int32_t)xlb.y, (int32_t)xlb.z, (int32_t)xlb.w};
            const int32_t xhp[8] = {(int32_t)xha.x, (int32_t)xha.y, (int32_t)xha.z, (int32_t)xha.w,
                                    (int32_t)xhb.x, (int32_t)xhb.y, (int32_t)xhb.z, (int32_t)xhb.w};

            int d_lo0 = 0, s_xlo0 = 0, d_lo1 = 0, s_xlo1 = 0;
            int d_hi0 = 0, s_xhi0 = 0, d_hi1 = 0, s_xhi1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t q_lo_a = (l_arr[k]     & 0x0F0F0F0Fu) | (((h_arr[k]     >> sh_lo) & 0x03030303u) << 4);
                const uint32_t q_hi_a = ((l_arr[k]>>4)& 0x0F0F0F0Fu) | (((h_arr[k]     >> sh_hi) & 0x03030303u) << 4);
                const uint32_t q_lo_b = (l_arr[k+4]   & 0x0F0F0F0Fu) | (((h_arr[k+4]   >> sh_lo) & 0x03030303u) << 4);
                const uint32_t q_hi_b = ((l_arr[k+4]>>4)&0x0F0F0F0Fu)| (((h_arr[k+4]   >> sh_hi) & 0x03030303u) << 4);

                d_lo0  = sdot4_i8((int)q_lo_a, xlp[k],     d_lo0);
                s_xlo0 = sdot4_i8(0x20202020,  xlp[k],     s_xlo0);
                d_lo1  = sdot4_i8((int)q_lo_b, xlp[k + 4], d_lo1);
                s_xlo1 = sdot4_i8(0x20202020,  xlp[k + 4], s_xlo1);

                d_hi0  = sdot4_i8((int)q_hi_a, xhp[k],     d_hi0);
                s_xhi0 = sdot4_i8(0x20202020,  xhp[k],     s_xhi0);
                d_hi1  = sdot4_i8((int)q_hi_b, xhp[k + 4], d_hi1);
                s_xhi1 = sdot4_i8(0x20202020,  xhp[k + 4], s_xhi1);
            }
            const int lo = s_lo0 * (d_lo0 - s_xlo0) + s_lo1 * (d_lo1 - s_xlo1);
            const int hi = s_hi0 * (d_hi0 - s_xhi0) + s_hi1 * (d_hi1 - s_xhi1);
            acc[m] = __builtin_fmaf(d, __builtin_fmaf(x_lo.d, (float)lo, x_hi.d * (float)hi), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = acc[m];
    }
}



template <int M_COLS>
__global__ void k_gemv_q4_0_sdot4(
    const block_q4_0 * __restrict__ W,
    const block_q8_1 * __restrict__ X,
    float * __restrict__ Y,
    int32_t N,
    int32_t K) {
#pragma clang fp reassociate(off) contract(off)
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + wid;
    if (n >= N) return;

    const int nb = K >> 5;
    const block_q4_0 * row_w = W + (size_t)n * nb;

    float acc[M_COLS];
    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) acc[m] = 0.0f;

    for (int ib = lane; ib < nb; ib += 32) {
        const block_q4_0 & b = row_w[ib];
        const float d = fp16_to_fp32(b.d);
        const uint4 v = load_u128_fast(b.qs);
        const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const block_q8_1 & x = X[(size_t)m * nb + ib];
            const uint4 xa = load_u128_fast(x.qs + 0);
            const uint4 xb = load_u128_fast(x.qs + 16);
            const int32_t xp[8] = {(int32_t)xa.x, (int32_t)xa.y, (int32_t)xa.z, (int32_t)xa.w,
                                   (int32_t)xb.x, (int32_t)xb.y, (int32_t)xb.z, (int32_t)xb.w};
            int dot = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dot = sdot4_i8((int)(w4[k] & 0x0F0F0F0Fu),        xp[k],     dot);
                dot = sdot4_i8((int)((w4[k] >> 4) & 0x0F0F0F0Fu), xp[k + 4], dot);
            }
            acc[m] = __builtin_fmaf(d, __builtin_fmaf(x.d, (float)dot, -8.0f * x.s), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = acc[m];
    }
}



template <int M_COLS>
__global__ void k_gemv_q8_0_sdot4(
    const block_q8_0 * __restrict__ W,
    const block_q8_1 * __restrict__ X,
    float * __restrict__ Y,
    int32_t N,
    int32_t K) {
#pragma clang fp reassociate(off) contract(off)
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + wid;
    if (n >= N) return;

    const int nb = K >> 5;
    const block_q8_0 * row_w = W + (size_t)n * nb;

    float acc[M_COLS];
    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) acc[m] = 0.0f;

    for (int ib = lane; ib < nb; ib += 32) {
        const block_q8_0 & b = row_w[ib];
        const float d = fp16_to_fp32(b.d);
        const uint4 v0 = load_u128_fast(b.qs + 0);
        const uint4 v1 = load_u128_fast(b.qs + 16);
        const int32_t wv[8] = {(int32_t)v0.x, (int32_t)v0.y, (int32_t)v0.z, (int32_t)v0.w,
                               (int32_t)v1.x, (int32_t)v1.y, (int32_t)v1.z, (int32_t)v1.w};
        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const block_q8_1 & x = X[(size_t)m * nb + ib];
            const int32_t * xp = (const int32_t *)x.qs;
            int dot = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dot = sdot4_i8(wv[k], xp[k], dot);
            acc[m] = __builtin_fmaf(d * x.d, (float)dot, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = acc[m];
    }
}

// Fused 2-way or 3-way Q4_K GEMV (e.g. Q+K or Q+K+V) in ONE kernel launch!
// Because N0, N1 are multiples of 256 (hence multiples of 8 warps), every block is 100% uniform.
template <int M_COLS>
__global__ void k_gemv_multi_q4_K_sdot4(
    const block_q4_K * __restrict__ W0, int32_t N0, float * __restrict__ Y0,
    const block_q4_K * __restrict__ W1, int32_t N1, float * __restrict__ Y1,
    const block_q4_K * __restrict__ W2, int32_t N2, float * __restrict__ Y2,
    const block_q8_1 * __restrict__ X,
    int32_t K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x * (blockDim.x >> 5) + wid;
    const int N01  = N0 + N1;
    const int Ntot = N01 + N2;
    if (g >= Ntot) return;

    const int nb_k = K >> 8;
    const int nb_x = K >> 5;

    const block_q4_K * row_w;
    float * out_base;
    int32_t out_N, out_n;
    if (g < N0) {
        row_w = W0 + (size_t)g * nb_k;
        out_base = Y0; out_N = N0; out_n = g;
    } else if (g < N01) {
        out_n = g - N0;
        row_w = W1 + (size_t)out_n * nb_k;
        out_base = Y1; out_N = N1;
    } else {
        out_n = g - N01;
        row_w = W2 + (size_t)out_n * nb_k;
        out_base = Y2; out_N = N2;
    }

    float acc[M_COLS];
    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) acc[m] = 0.0f;

    const int blk_in_wave = lane >> 2;
    const int chunk       = lane & 3;

    for (int ib = blk_in_wave; ib < nb_k; ib += 8) {
        const block_q4_K & b = row_w[ib];
        const float d    = fp16_to_fp32(b.d);
        const float dmin = fp16_to_fp32(b.dmin);

        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(chunk * 2 + 0, b.scales, sc0, m0);
        get_scale_min_k4(chunk * 2 + 1, b.scales, sc1, m1);

        const float d1  = d * (float)sc0;
        const float dm1 = dmin * (float)m0;
        const float d2  = d * (float)sc1;
        const float dm2 = dmin * (float)m1;

        const uint8_t * qp = b.qs + chunk * 32;
        const uint4 v0 = load_u128_fast(qp + 0);
        const uint4 v1 = load_u128_fast(qp + 16);
        const uint32_t w8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

        const int xb0 = ib * 8 + chunk * 2 + 0;
        const int xb1 = ib * 8 + chunk * 2 + 1;

        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const block_q8_1 & x0 = X[(size_t)m * nb_x + xb0];
            const block_q8_1 & x1 = X[(size_t)m * nb_x + xb1];
            const uint4 xv0a = load_u128_fast(x0.qs + 0);
            const uint4 xv0b = load_u128_fast(x0.qs + 16);
            const uint4 xv1a = load_u128_fast(x1.qs + 0);
            const uint4 xv1b = load_u128_fast(x1.qs + 16);
            const int32_t x0a[8] = {(int32_t)xv0a.x, (int32_t)xv0a.y, (int32_t)xv0a.z, (int32_t)xv0a.w,
                                    (int32_t)xv0b.x, (int32_t)xv0b.y, (int32_t)xv0b.z, (int32_t)xv0b.w};
            const int32_t x1a[8] = {(int32_t)xv1a.x, (int32_t)xv1a.y, (int32_t)xv1a.z, (int32_t)xv1a.w,
                                    (int32_t)xv1b.x, (int32_t)xv1b.y, (int32_t)xv1b.z, (int32_t)xv1b.w};

            int dot0 = 0, dot1 = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t w4 = w8[k];
                dot0 = sdot4_i8((int)(w4 & 0x0F0F0F0Fu),        x0a[k], dot0);
                dot1 = sdot4_i8((int)((w4 >> 4) & 0x0F0F0F0Fu), x1a[k], dot1);
            }
            acc[m] = q4_k_accumulate(acc[m], x0, x1, d1, dm1, d2, dm2, dot0, dot1);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_COLS; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
        if (lane == 0) out_base[(size_t)m * out_N + out_n] = acc[m];
    }
}

// Fused FFN Gate + Up Q4_K GEMV + GeGLU + Q8_1 quantization!
// grid = (N / 32), block = 256 (8 warps); each warp computes 4 (gate, up) row pairs sequentially (outer r loop)
// so VGPR count stays low (~65-85 VGPR -> full WGP occupancy) while X_q8 stays 100% resident in L1 cache!
template <int M_COLS>
__global__ __launch_bounds__(256) void k_gemv_gate_up_geglu_q4_K(
    const block_q4_K * __restrict__ W_gate,
    const block_q4_K * __restrict__ W_up,
    const block_q8_1 * __restrict__ X,
    block_q8_1 * __restrict__ q8_out,
    int32_t N,
    int32_t K) {
    __shared__ float s_geglu[M_COLS][32];
    const int wid  = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int bidx = blockIdx.x;
    const int n0   = bidx * 32;
    if (n0 >= N) return;

    const int nb_k = K >> 8;
    const int nb_x = K >> 5;
    const int nb_n = N >> 5;

    const int blk_in_wave = lane >> 2;  // 0..7
    const int chunk       = lane & 3;   // 0..3
    const int row0        = n0 + wid * 4;

    #pragma nounroll
    for (int r = 0; r < 4; ++r) {
        const block_q4_K * rw_g = W_gate + (size_t)(row0 + r) * nb_k;
        const block_q4_K * rw_u = W_up   + (size_t)(row0 + r) * nb_k;

        float acc_g[M_COLS], acc_u[M_COLS];
        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (int ib = blk_in_wave; ib < nb_k; ib += 8) {
            const int xb0 = ib * 8 + chunk * 2 + 0;
            const int xb1 = ib * 8 + chunk * 2 + 1;

            // Gate block
            const block_q4_K & bg = rw_g[ib];
            const float dg    = fp16_to_fp32(bg.d);
            const float dming = fp16_to_fp32(bg.dmin);
            uint8_t sc0g, m0g, sc1g, m1g;
            get_scale_min_k4(chunk * 2 + 0, bg.scales, sc0g, m0g);
            get_scale_min_k4(chunk * 2 + 1, bg.scales, sc1g, m1g);
            const float dg1 = dg * (float)sc0g, dmg1 = dming * (float)m0g;
            const float dg2 = dg * (float)sc1g, dmg2 = dming * (float)m1g;
            const uint4 vg0 = load_u128_fast(bg.qs + chunk * 32 + 0);
            const uint4 vg1 = load_u128_fast(bg.qs + chunk * 32 + 16);
            const uint32_t wg8[8] = {vg0.x, vg0.y, vg0.z, vg0.w, vg1.x, vg1.y, vg1.z, vg1.w};

            // Up block
            const block_q4_K & bu = rw_u[ib];
            const float du    = fp16_to_fp32(bu.d);
            const float dminu = fp16_to_fp32(bu.dmin);
            uint8_t sc0u, m0u, sc1u, m1u;
            get_scale_min_k4(chunk * 2 + 0, bu.scales, sc0u, m0u);
            get_scale_min_k4(chunk * 2 + 1, bu.scales, sc1u, m1u);
            const float du1 = du * (float)sc0u, dmu1 = dminu * (float)m0u;
            const float du2 = du * (float)sc1u, dmu2 = dminu * (float)m1u;
            const uint4 vu0 = load_u128_fast(bu.qs + chunk * 32 + 0);
            const uint4 vu1 = load_u128_fast(bu.qs + chunk * 32 + 16);
            const uint32_t wu8[8] = {vu0.x, vu0.y, vu0.z, vu0.w, vu1.x, vu1.y, vu1.z, vu1.w};

            #pragma unroll
            for (int m = 0; m < M_COLS; ++m) {
                const block_q8_1 & x0 = X[(size_t)m * nb_x + xb0];
                const block_q8_1 & x1 = X[(size_t)m * nb_x + xb1];
                const uint4 a0 = load_u128_fast(x0.qs + 0);
                const uint4 b0 = load_u128_fast(x0.qs + 16);
                const uint4 a1 = load_u128_fast(x1.qs + 0);
                const uint4 b1 = load_u128_fast(x1.qs + 16);
                const int32_t x0a[8] = {(int32_t)a0.x, (int32_t)a0.y, (int32_t)a0.z, (int32_t)a0.w,
                                        (int32_t)b0.x, (int32_t)b0.y, (int32_t)b0.z, (int32_t)b0.w};
                const int32_t x1a[8] = {(int32_t)a1.x, (int32_t)a1.y, (int32_t)a1.z, (int32_t)a1.w,
                                        (int32_t)b1.x, (int32_t)b1.y, (int32_t)b1.z, (int32_t)b1.w};
                int dg_0 = 0, dg_1 = 0, du_0 = 0, du_1 = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t g4 = wg8[k];
                    const uint32_t u4 = wu8[k];
                    dg_0 = sdot4_i8((int)(g4 & 0x0F0F0F0Fu),        x0a[k], dg_0);
                    dg_1 = sdot4_i8((int)((g4 >> 4) & 0x0F0F0F0Fu), x1a[k], dg_1);
                    du_0 = sdot4_i8((int)(u4 & 0x0F0F0F0Fu),        x0a[k], du_0);
                    du_1 = sdot4_i8((int)((u4 >> 4) & 0x0F0F0F0Fu), x1a[k], du_1);
                }
                acc_g[m] = q4_k_accumulate(acc_g[m], x0, x1, dg1, dmg1, dg2, dmg2, dg_0, dg_1);
                acc_u[m] = q4_k_accumulate(acc_u[m], x0, x1, du1, dmu1, du2, dmu2, du_0, du_1);
            }
        }

        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const float g = warp_reduce_sum(acc_g[m]);
            const float u = warp_reduce_sum(acc_u[m]);
            if (lane == 0) s_geglu[m][wid * 4 + r] = gelu_tanh_f32(g) * u;
        }
    }
    __syncthreads();

    if (wid < M_COLS) {
        wave32_store_q8_1(s_geglu[wid][lane], q8_out[(size_t)wid * nb_n + bidx]);
    }
}

// Fused FFN Gate + Up Q4_0 GEMV + GeGLU + Q8_1 (used by Q4_0 MTP draft layers!)
template <int M_COLS>
__global__ __launch_bounds__(256) void k_gemv_gate_up_geglu_q4_0(
    const block_q4_0 * __restrict__ W_gate,
    const block_q4_0 * __restrict__ W_up,
    const block_q8_1 * __restrict__ X,
    block_q8_1 * __restrict__ q8_out,
    int32_t N,
    int32_t K) {
    __shared__ float s_geglu[M_COLS][32];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bidx = blockIdx.x;
    const int n0   = bidx * 32;
    if (n0 >= N) return;

    const int nb   = K >> 5;
    const int nb_n = N >> 5;
    const int row0 = n0 + wid * 4;

    float acc_g[4][M_COLS];
    float acc_u[4][M_COLS];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            acc_g[r][m] = 0.0f;
            acc_u[r][m] = 0.0f;
        }
    }

    auto dot_row = [&](const block_q4_0 & b, int32_t xp[M_COLS][8], float xd[M_COLS], float xs[M_COLS],
                       float out_acc[M_COLS]) __attribute__((always_inline)) {
#pragma clang fp reassociate(off) contract(off)
        const float d = fp16_to_fp32(b.d);
        const uint4 v = load_u128_fast(b.qs);
        const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            int dot = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dot = sdot4_i8((int)(w4[k] & 0x0F0F0F0Fu),        xp[m][k],     dot);
                dot = sdot4_i8((int)((w4[k] >> 4) & 0x0F0F0F0Fu), xp[m][k + 4], dot);
            }
            out_acc[m] = __builtin_fmaf(d, __builtin_fmaf(xd[m], (float)dot, -8.0f * xs[m]), out_acc[m]);
        }
    };

    for (int ib = lane; ib < nb; ib += 32) {
        int32_t xp[M_COLS][8];
        float xd[M_COLS], xs[M_COLS];
        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const block_q8_1 & x = X[(size_t)m * nb + ib];
            xd[m] = x.d; xs[m] = x.s;
            const uint4 a = load_u128_fast(x.qs + 0);
            const uint4 b = load_u128_fast(x.qs + 16);
            xp[m][0] = (int32_t)a.x; xp[m][1] = (int32_t)a.y; xp[m][2] = (int32_t)a.z; xp[m][3] = (int32_t)a.w;
            xp[m][4] = (int32_t)b.x; xp[m][5] = (int32_t)b.y; xp[m][6] = (int32_t)b.z; xp[m][7] = (int32_t)b.w;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            dot_row(W_gate[(size_t)(row0 + r) * nb + ib], xp, xd, xs, acc_g[r]);
            dot_row(W_up  [(size_t)(row0 + r) * nb + ib], xp, xd, xs, acc_u[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const float g = warp_reduce_sum(acc_g[r][m]);
            const float u = warp_reduce_sum(acc_u[r][m]);
            if (lane == 0) s_geglu[m][wid * 4 + r] = gelu_tanh_f32(g) * u;
        }
    }
    __syncthreads();

    if (wid < M_COLS) {
        wave32_store_q8_1(s_geglu[wid][lane], q8_out[(size_t)wid * nb_n + bidx]);
    }
}

// ============================================================================
// Head-Major SoA uint4/uint2 Coalesced GQA FlashDecoding (blockIdx = (hkv, split))
//   - Zero-divergence sudot4 (v_dot4_i32_iu8) Q*K dot across ALL 32 lanes!
//   - Base-2 online softmax with hardware v_exp_f32 & wave-uniform skip-rescale!
//   - Shared KV loads + single V-unpack across ALL M=1..4 verify tokens!
//   - Per-tile 128-thread parallel p-RoPE + Q8 pack for SINGLE_V (only 12.25 KiB LDS)!
// ============================================================================

constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ uint32_t pack_i8x4(int a, int b, int c, int d) {
    return ((uint32_t)(uint8_t)(int8_t)a)        |
           ((uint32_t)(uint8_t)(int8_t)b <<  8)  |
           ((uint32_t)(uint8_t)(int8_t)c << 16)  |
           ((uint32_t)(uint8_t)(int8_t)d << 24);
}

template <int kTile, bool SINGLE_V>
struct D512ShMem;

template <int kTile>
struct D512ShMem<kTile, true> {
    uint4    v_qs[kTile][32];             // 8192 B (kTile=16)
    uint16_t v_d[kTile][16];              //  512 B
    alignas(16) int8_t krot_qs[kTile][128]; // 2048 B (64 lo + 64 hi)
    float    krot_sc[kTile][8];           //  512 B
    float    freq[64];                    //  256 B
    float    dc[64];                      //  256 B
    float    ds[64];                      //  256 B
    float    kw_lo[64];                   //  256 B
    float    kw_hi[64];                   //  256 B
};

template <int kTile>
struct D512ShMem<kTile, false> {
    uint4    v_qs[kTile][32];             // 8192 B
    uint16_t v_d[kTile][16];              //  512 B
    uint4    k_qs[kTile][32];             // 8192 B
    uint16_t k_d[kTile][16];              //  512 B
};

template <int GQA, bool SINGLE_V, int M_TOK>
__global__ void k_flash_decode_soa_d512(
    const float * __restrict__ Q,
    const int8_t * __restrict__ K_qs,
    const uint16_t * __restrict__ K_d,
    const int8_t * __restrict__ V_qs,
    const uint16_t * __restrict__ V_d,
    const float * __restrict__ k_norm_w,
    const float * __restrict__ rope_freqs,
    const int32_t * __restrict__ positions,
    float * __restrict__ partial_out,
    float * __restrict__ final_O,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t cache_capacity,
    int32_t kv_max_pos,
    const int32_t * __restrict__ kv_max_pos_dev,
    float freq_base,
    int32_t n_splits) {
    constexpr int kTile = 16;
    __shared__ D512ShMem<kTile, SINGLE_V> sh;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int hkv   = blockIdx.x;
    const int split = blockIdx.y;
    const int hq    = hkv * GQA + wid;
    if (hkv >= n_head_kv || split >= n_splits) return;

    const int32_t eff_kv_max = kv_max_pos_dev ? *kv_max_pos_dev : kv_max_pos;
    int32_t q_pos_m[M_TOK];
    int32_t k_end = -1;
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        q_pos_m[m] = positions[m];
        const int32_t ke = (eff_kv_max >= 0 && eff_kv_max < q_pos_m[m]) ? eff_kv_max : q_pos_m[m];
        if (ke > k_end) k_end = ke;
    }
    const int32_t total_len = k_end + 1;
    const int32_t chunk_len = (total_len + n_splits - 1) / n_splits;
    const int32_t kp_beg    = split * chunk_len;
    const int32_t kp_end    = min(k_end, kp_beg + chunk_len - 1);

    // Precompute 64 p-RoPE frequency constants ONCE in LDS (0 VGPRs!)
    if constexpr (SINGLE_V) {
        if (tid < 64) {
            const float theta_scale = powf(freq_base, -2.0f / 512.0f);
            const float ff = rope_freqs ? rope_freqs[tid] : 1.0f;
            const float fr = (ff > 0.0f && ff < 1e20f) ? (powf(theta_scale, (float)tid) / ff) : 0.0f;
            float s1, c1;
            __sincosf(fr, &s1, &c1);
            sh.freq[tid]  = fr;
            sh.dc[tid]    = c1;
            sh.ds[tid]    = s1;
            sh.kw_lo[tid] = k_norm_w[tid];
            sh.kw_hi[tid] = k_norm_w[256 + tid];
        }
        __syncthreads();
    }

    const int d_base = lane * 16;
    const bool is_rot_lo = SINGLE_V && (lane < 4);
    const bool is_rot_hi = SINGLE_V && (lane >= 16 && lane < 20);
    const bool is_rot    = is_rot_lo || is_rot_hi;
    const int  rot_idx   = (lane < 4) ? lane : (lane - 12); // 0..3 or 4..7

    // Quantize each lane's 16 Q elements ONCE to int8 (uint4 = only 4 VGPRs/token!)
    // Pre-absorb k_norm_w on unrotated lanes AND kLog2E into q_sc for base-2 v_exp_f32!
    uint4 q_i8[M_TOK];
    float q_sc[M_TOK];
    float o_reg[M_TOK][16];
    float row_max[M_TOK];
    float row_sum[M_TOK];

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        const float * qp = Q + ((size_t)m * n_head_q + hq) * 512 + d_base;
        float qtmp[16];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float qv = qp[k];
            if constexpr (SINGLE_V) {
                if (!is_rot) qv *= k_norm_w[d_base + k];
            }
            qtmp[k] = qv;
            amax = fmaxf(amax, fabsf(qv));
            o_reg[m][k] = 0.0f;
        }
        const float sc  = amax * (1.0f / 127.0f);
        const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        q_sc[m] = sc * kLog2E;
        int qi[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int qv = __float2int_rn(qtmp[k] * isc);
            qi[k] = max(-127, min(127, qv));
        }
        q_i8[m].x = pack_i8x4(qi[ 0], qi[ 1], qi[ 2], qi[ 3]);
        q_i8[m].y = pack_i8x4(qi[ 4], qi[ 5], qi[ 6], qi[ 7]);
        q_i8[m].z = pack_i8x4(qi[ 8], qi[ 9], qi[10], qi[11]);
        q_i8[m].w = pack_i8x4(qi[12], qi[13], qi[14], qi[15]);
        row_max[m] = -1e30f;
        row_sum[m] = 0.0f;
    }

    const size_t head_tok_base = (size_t)hkv * cache_capacity;
    const uint4 * vq_head    = (const uint4 *)(V_qs + head_tok_base * 512);
    const uint16_t * vd_head = V_d + head_tok_base * 16;
    const uint4 * kq_head    = SINGLE_V ? nullptr : (const uint4 *)(K_qs + head_tok_base * 512);
    const uint16_t * kd_head = SINGLE_V ? nullptr : (K_d + head_tok_base * 16);

    for (int32_t kp0 = kp_beg; kp0 <= kp_end; kp0 += kTile) {
        const int32_t t_cnt = min(kTile, kp_end - kp0 + 1);

        // 1. Cooperative 128-bit coalesced load of 16 KV tokens ONCE for all GQA waves & M tokens!
        for (int t = wid; t < t_cnt; t += GQA) {
            const int32_t kp = kp0 + t;
            sh.v_qs[t][lane] = vq_head[(size_t)kp * 32 + lane];
            if (lane < 16) sh.v_d[t][lane] = vd_head[(size_t)kp * 16 + lane];
            if constexpr (!SINGLE_V) {
                sh.k_qs[t][lane] = kq_head[(size_t)kp * 32 + lane];
                if (lane < 16) sh.k_d[t][lane] = kd_head[(size_t)kp * 16 + lane];
            }
        }
        __syncthreads();

        // 2. For SINGLE_V, 128 threads (2x64) pre-rotate & Q8-pack 16 tokens in parallel (max 8 iters)!
        if constexpr (SINGLE_V) {
            if (tid < 128) {
                const int half_g = tid >> 6; // 0 -> t=0..7, 1 -> t=8..15
                const int j      = tid & 63;
                const int grp4   = j >> 4;   // 0..3
                const int t_beg  = half_g * 8;
                const int t_end  = min(t_cnt, t_beg + 8);
                if (t_beg < t_end) {
                    float c, s;
                    __sincosf((float)(kp0 + t_beg) * sh.freq[j], &s, &c);
                    const float dc  = sh.dc[j];
                    const float ds  = sh.ds[j];
                    const float kwl = sh.kw_lo[j];
                    const float kwh = sh.kw_hi[j];
                    const int b_lo  = j >> 5;
                    const int b_hi  = 8 + b_lo;
                    for (int t = t_beg; t < t_end; ++t) {
                        const int8_t * vb = (const int8_t *)sh.v_qs[t];
                        const float v_lo = (float)vb[j]       * fp16_to_fp32(sh.v_d[t][b_lo]) * kwl;
                        const float v_hi = (float)vb[256 + j] * fp16_to_fp32(sh.v_d[t][b_hi]) * kwh;
                        const float klo  = v_lo * c - v_hi * s;
                        const float khi  = v_lo * s + v_hi * c;

                        const float am_lo = halfwarp_reduce_max(fabsf(klo));
                        const float am_hi = halfwarp_reduce_max(fabsf(khi));

                        const float scl  = am_lo * (1.0f / 127.0f);
                        const float sch  = am_hi * (1.0f / 127.0f);
                        const float iscl = (scl > 0.0f) ? (1.0f / scl) : 0.0f;
                        const float isch = (sch > 0.0f) ? (1.0f / sch) : 0.0f;

                        sh.krot_qs[t][j]      = (int8_t)max(-127, min(127, __float2int_rn(klo * iscl)));
                        sh.krot_qs[t][64 + j] = (int8_t)max(-127, min(127, __float2int_rn(khi * isch)));
                        if ((j & 15) == 0) {
                            sh.krot_sc[t][grp4]     = scl;
                            sh.krot_sc[t][4 + grp4] = sch;
                        }
                        if (t + 1 < t_end) {
                            const float nc = c * dc - s * ds;
                            const float ns = s * dc + c * ds;
                            c = nc; s = ns;
                        }
                    }
                }
            }
            __syncthreads();
        }

        // 3. Zero-divergence sudot4 + single-unpack V accumulation!
        for (int t = 0; t < t_cnt; ++t) {
            const int32_t kp = kp0 + t;
            const uint4 v4   = sh.v_qs[t][lane];
            const float vsc  = fp16_to_fp32(sh.v_d[t][lane >> 1]);

            uint4 k4;
            float ksc;
            if constexpr (!SINGLE_V) {
                k4  = sh.k_qs[t][lane];
                ksc = fp16_to_fp32(sh.k_d[t][lane >> 1]);
            } else {
                if (is_rot) {
                    k4  = ((const uint4 *)sh.krot_qs[t])[rot_idx];
                    ksc = sh.krot_sc[t][rot_idx];
                } else {
                    k4  = v4;
                    ksc = vsc;
                }
            }

            float pv_sc[M_TOK];
            bool  any_pv = false;
            #pragma unroll
            for (int m = 0; m < M_TOK; ++m) {
                if (M_TOK > 1 && kp > q_pos_m[m]) {
                    pv_sc[m] = 0.0f;
                    continue;
                }
                int32_t idot = 0;
                idot = sdot4_i8((int)q_i8[m].x, (int)k4.x, idot);
                idot = sdot4_i8((int)q_i8[m].y, (int)k4.y, idot);
                idot = sdot4_i8((int)q_i8[m].z, (int)k4.z, idot);
                idot = sdot4_i8((int)q_i8[m].w, (int)k4.w, idot);
                // warp_reduce_sum uses __shfl_xor -> already broadcast to all 32 lanes!
                const float score = warp_reduce_sum((float)idot * (q_sc[m] * ksc));

                if (score > row_max[m]) {
                    const float alpha = fast_exp2f(row_max[m] - score);
                    row_sum[m] *= alpha;
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) o_reg[m][k] *= alpha;
                    row_max[m] = score;
                }
                const float diff = score - row_max[m];
                if (diff > -32.0f) {
                    const float pv = fast_exp2f(diff);
                    row_sum[m] += pv;
                    pv_sc[m] = pv * vsc;
                    any_pv = true;
                } else {
                    pv_sc[m] = 0.0f;
                }
            }

            if (any_pv) {
                const uint32_t vw[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t w = vw[g];
                    const float f0 = (float)(int8_t)( w        & 0xFFu);
                    const float f1 = (float)(int8_t)((w >>  8) & 0xFFu);
                    const float f2 = (float)(int8_t)((w >> 16) & 0xFFu);
                    const float f3 = (float)(int8_t)((w >> 24) & 0xFFu);
                    #pragma unroll
                    for (int m = 0; m < M_TOK; ++m) {
                        const float ps = pv_sc[m];
                        o_reg[m][g * 4 + 0] += ps * f0;
                        o_reg[m][g * 4 + 1] += ps * f1;
                        o_reg[m][g * 4 + 2] += ps * f2;
                        o_reg[m][g * 4 + 3] += ps * f3;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        if (n_splits == 1) {
            const float inv_sum = (row_sum[m] > 0.0f) ? (1.0f / row_sum[m]) : 0.0f;
            float * dst = final_O + ((size_t)m * n_head_q + hq) * 512 + d_base;
            #pragma unroll
            for (int k = 0; k < 16; ++k) dst[k] = o_reg[m][k] * inv_sum;
        } else {
            const int stride = 514;
            float * dst = partial_out + (((size_t)split * M_TOK + m) * n_head_q + hq) * stride;
            #pragma unroll
            for (int k = 0; k < 16; ++k) dst[d_base + k] = o_reg[m][k];
            if (lane == 0) {
                dst[512] = row_max[m];
                dst[513] = row_sum[m];
            }
        }
    }
}

template <int GQA, int M_TOK>
__global__ void k_flash_decode_soa_d256(
    const float * __restrict__ Q,
    const int8_t * __restrict__ K_qs,
    const uint16_t * __restrict__ K_d,
    const int8_t * __restrict__ V_qs,
    const uint16_t * __restrict__ V_d,
    const int32_t * __restrict__ positions,
    float * __restrict__ partial_out,
    float * __restrict__ final_O,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t cache_capacity,
    int32_t swa_window,
    int32_t kv_max_pos,
    const int32_t * __restrict__ kv_max_pos_dev,
    int32_t n_splits) {
    constexpr int kTile = 16;
    __shared__ uint2    v_qs_sh[kTile][32]; // 4096 B (8B/lane = 256B/token)
    __shared__ uint16_t v_d_sh[kTile][8];   //  256 B
    __shared__ uint2    k_qs_sh[kTile][32]; // 4096 B
    __shared__ uint16_t k_d_sh[kTile][8];   //  256 B

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int hkv   = blockIdx.x;
    const int split = blockIdx.y;
    const int hq    = hkv * GQA + wid;
    if (hkv >= n_head_kv || split >= n_splits) return;

    const int32_t eff_kv_max = kv_max_pos_dev ? *kv_max_pos_dev : kv_max_pos;
    int32_t q_pos_m[M_TOK], k_start_m[M_TOK];
    int32_t k_start_min = 0x7fffffff, k_end_max = -1;
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        q_pos_m[m]   = positions[m];
        k_start_m[m] = (swa_window > 0 && q_pos_m[m] >= swa_window) ? (q_pos_m[m] - swa_window + 1) : 0;
        const int32_t ke = (eff_kv_max >= 0 && eff_kv_max < q_pos_m[m]) ? eff_kv_max : q_pos_m[m];
        if (k_start_m[m] < k_start_min) k_start_min = k_start_m[m];
        if (ke > k_end_max) k_end_max = ke;
    }
    const int32_t total_len = k_end_max - k_start_min + 1;
    const int32_t chunk_len = (total_len + n_splits - 1) / n_splits;
    const int32_t kp_beg    = k_start_min + split * chunk_len;
    const int32_t kp_end    = min(k_end_max, kp_beg + chunk_len - 1);

    const int d_base = lane * 8;
    uint2 q_i8[M_TOK];
    float q_sc[M_TOK];
    float o_reg[M_TOK][8];
    float row_max[M_TOK], row_sum[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        const float * qp = Q + ((size_t)m * n_head_q + hq) * 256 + d_base;
        float qtmp[8];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            qtmp[k] = qp[k];
            amax = fmaxf(amax, fabsf(qtmp[k]));
            o_reg[m][k] = 0.0f;
        }
        const float sc  = amax * (1.0f / 127.0f);
        const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        q_sc[m] = sc * kLog2E;
        int qi[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) qi[k] = max(-127, min(127, __float2int_rn(qtmp[k] * isc)));
        q_i8[m].x = pack_i8x4(qi[0], qi[1], qi[2], qi[3]);
        q_i8[m].y = pack_i8x4(qi[4], qi[5], qi[6], qi[7]);
        row_max[m] = -1e30f;
        row_sum[m] = 0.0f;
    }

    const size_t head_tok_base = (size_t)hkv * cache_capacity;
    const uint2 * vq_head    = (const uint2 *)(V_qs + head_tok_base * 256);
    const uint16_t * vd_head = V_d + head_tok_base * 8;
    const uint2 * kq_head    = (const uint2 *)(K_qs + head_tok_base * 256);
    const uint16_t * kd_head = K_d + head_tok_base * 8;

    for (int32_t kp0 = kp_beg; kp0 <= kp_end; kp0 += kTile) {
        const int32_t t_cnt = min(kTile, kp_end - kp0 + 1);
        for (int t = wid; t < t_cnt; t += GQA) {
            const int32_t kp = kp0 + t;
            const int32_t slot = (swa_window > 0) ? (kp % cache_capacity) : kp;
            v_qs_sh[t][lane] = vq_head[(size_t)slot * 32 + lane];
            k_qs_sh[t][lane] = kq_head[(size_t)slot * 32 + lane];
            if (lane < 8) {
                v_d_sh[t][lane] = vd_head[(size_t)slot * 8 + lane];
                k_d_sh[t][lane] = kd_head[(size_t)slot * 8 + lane];
            }
        }
        __syncthreads();

        for (int t = 0; t < t_cnt; ++t) {
            const int32_t kp = kp0 + t;
            const uint2 k2  = k_qs_sh[t][lane];
            const float ksc = fp16_to_fp32(k_d_sh[t][lane >> 2]);
            const uint2 v2  = v_qs_sh[t][lane];
            const float vsc = fp16_to_fp32(v_d_sh[t][lane >> 2]);

            float pv_sc[M_TOK];
            bool  any_pv = false;
            #pragma unroll
            for (int m = 0; m < M_TOK; ++m) {
                if (M_TOK > 1 && (kp < k_start_m[m] || kp > q_pos_m[m])) {
                    pv_sc[m] = 0.0f;
                    continue;
                }
                int32_t idot = sdot4_i8((int)q_i8[m].x, (int)k2.x, 0);
                idot         = sdot4_i8((int)q_i8[m].y, (int)k2.y, idot);
                const float score = warp_reduce_sum((float)idot * (q_sc[m] * ksc));

                if (score > row_max[m]) {
                    const float alpha = fast_exp2f(row_max[m] - score);
                    row_sum[m] *= alpha;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) o_reg[m][k] *= alpha;
                    row_max[m] = score;
                }
                const float diff = score - row_max[m];
                if (diff > -32.0f) {
                    const float pv = fast_exp2f(diff);
                    row_sum[m] += pv;
                    pv_sc[m] = pv * vsc;
                    any_pv = true;
                } else {
                    pv_sc[m] = 0.0f;
                }
            }

            if (any_pv) {
                const uint32_t vw[2] = {v2.x, v2.y};
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const uint32_t w = vw[g];
                    const float f0 = (float)(int8_t)( w        & 0xFFu);
                    const float f1 = (float)(int8_t)((w >>  8) & 0xFFu);
                    const float f2 = (float)(int8_t)((w >> 16) & 0xFFu);
                    const float f3 = (float)(int8_t)((w >> 24) & 0xFFu);
                    #pragma unroll
                    for (int m = 0; m < M_TOK; ++m) {
                        const float ps = pv_sc[m];
                        o_reg[m][g * 4 + 0] += ps * f0;
                        o_reg[m][g * 4 + 1] += ps * f1;
                        o_reg[m][g * 4 + 2] += ps * f2;
                        o_reg[m][g * 4 + 3] += ps * f3;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        if (n_splits == 1) {
            const float inv_sum = (row_sum[m] > 0.0f) ? (1.0f / row_sum[m]) : 0.0f;
            float * dst = final_O + ((size_t)m * n_head_q + hq) * 256 + d_base;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dst[k] = o_reg[m][k] * inv_sum;
        } else {
            const int stride = 258;
            float * dst = partial_out + (((size_t)split * M_TOK + m) * n_head_q + hq) * stride;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dst[d_base + k] = o_reg[m][k];
            if (lane == 0) {
                dst[256] = row_max[m];
                dst[257] = row_sum[m];
            }
        }
    }
}

// ============================================================================
// Decode attention v2 (D=512): gfx12 WMMA over (GQA heads x M tokens) rows.
//   - One 16-token KV tile is loaded/dequantized ONCE per block and shared by all
//     GQA*M query rows (v1 re-unpacked V in every q-head wave -> issue-bound).
//   - S = Q K^T: iu8 WMMA on unrotated dims (k_norm_w folded into Q), f16 WMMA on
//     the 128 p-RoPE dims (K rebuilt in f16, no per-token re-quantization).
//   - O += P V: f16 WMMA, V dequant folded into P (P' = P * v_scale), V converted
//     int8 -> f16 exactly via the 0x6400 magic, read from a dim-major LDS copy.
//   - Register prefetch of the next tile overlaps global loads with compute.
// ============================================================================
constexpr float kFdPvScale    = 256.0f;   // V scale <= amax/127 <= sqrt(512)/127 after rmsnorm -> P' <= ~46
constexpr float kFdPvScaleInv = 1.0f / 256.0f;

__device__ __forceinline__ halfx8_t fd_i8x8_to_f16(uint32_t w0, uint32_t w1) {
    const uint32_t u0 = w0 ^ 0x80808080u;
    const uint32_t u1 = w1 ^ 0x80808080u;
    uint32_t h[4];
    h[0] = (u0 & 0xFFu)         | ((u0 & 0xFF00u) << 8)    | 0x64006400u;
    h[1] = ((u0 >> 16) & 0xFFu) | ((u0 >> 8) & 0xFF0000u)  | 0x64006400u;
    h[2] = (u1 & 0xFFu)         | ((u1 & 0xFF00u) << 8)    | 0x64006400u;
    h[3] = ((u1 >> 16) & 0xFFu) | ((u1 >> 8) & 0xFF0000u)  | 0x64006400u;
    halfx8_t v;
    __builtin_memcpy(&v, h, 16);
    const _Float16 b = (_Float16)1152.0f;
    const halfx8_t bias = {b, b, b, b, b, b, b, b};
    return v - bias;
}

__device__ __forceinline__ uint32_t fd_byte_col(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int k) {
    const int s = 8 * k;
    return ((a0 >> s) & 0xFFu) | (((a1 >> s) & 0xFFu) << 8) | (((a2 >> s) & 0xFFu) << 16) | (((a3 >> s) & 0xFFu) << 24);
}

// byte offset of (dim d, token 0) in the dim-major V tile (16 tokens per dim, +8 B pad per 16 dims)
__device__ __forceinline__ int fd_vdim_off(int d) { return d * 16 + (d >> 4) * 8; }

template <int HEAD_DIM, int NRT, bool SINGLE_V>
struct FdV2ShMem {
    static constexpr int kNB = HEAD_DIM / 32;
    static constexpr int kNW = HEAD_DIM / 64;
    alignas(16) int8_t   v_tok[16][HEAD_DIM + 16];
    alignas(16) int8_t   k_tok[SINGLE_V ? 1 : 16][HEAD_DIM + 16];
    alignas(16) int8_t   v_dim[HEAD_DIM * 16 + (HEAD_DIM / 16) * 8];
    float                v_sc[16][kNB + 1];
    float                k_sc[SINGLE_V ? 1 : 16][kNB + 1];
    alignas(16) _Float16 v_sc_t[kNB][16];        // [qb][token] * kFdPvScale
    alignas(16) _Float16 krot[SINGLE_V ? 16 : 1][136];
    float                s_part[kNW / NRT][NRT * 16][16];
    alignas(16) _Float16 p_sh[NRT * 16][24];
    alignas(16) float    alpha[NRT * 16];
    float                rsum[NRT * 16];
    float                q_sc[NRT * 16][kNB + 1];
};

// HEAD_DIM 512: global layers (optionally 1-buf V with p-RoPE K rebuild), 256 threads.
// HEAD_DIM 256: SWA layers (2-buf K/V, ring slots, per-row window start), 128 threads.
// IndependentRows: every row gets the splits of its own depth, as if it ran alone. With M_TOK > 1 the rows (row_splits.x of
// them) go M_TOK to a workgroup. They must agree on the splits and fill one 16-row tile, so each still adds up as if alone.
template <int HEAD_DIM, int GQA, bool SINGLE_V, int M_TOK, bool IndependentRows = false>
__global__ __launch_bounds__(HEAD_DIM / 2)
void k_flash_decode_wmma(
    const float * __restrict__ Q,
    const int8_t * __restrict__ K_qs,
    const uint16_t * __restrict__ K_d,
    const int8_t * __restrict__ V_qs,
    const uint16_t * __restrict__ V_d,
    const float * __restrict__ k_norm_w,
    const float * __restrict__ rope_freqs,
    const int32_t * __restrict__ positions,
    float * __restrict__ partial_out,
    float * __restrict__ final_O,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t cache_capacity,
    int32_t swa_window,
    int32_t kv_max_pos,
    const int32_t * __restrict__ kv_max_pos_dev,
    float freq_base,
    int32_t n_splits, int4 row_splits) {
    constexpr int D    = HEAD_DIM;
    constexpr int NT   = D / 2;            // threads per block
    constexpr int NW   = D / 64;           // waves; each owns 64 dims in the PV phase
    constexpr int NB   = D / 32;           // Q8 blocks per row
    constexpr int NCOL = D / 16;           // uint4 columns per token
    constexpr int R    = GQA * M_TOK;
    constexpr int NRT  = (R + 15) / 16;
    constexpr int WPR  = NW / NRT;         // S phase: waves per row tile
    constexpr int DPW  = D / WPR;          // S phase: dims per wave
    constexpr int NSB  = DPW / 16;
    constexpr int NQB  = DPW / 32;
    static_assert(NRT == 1 || NRT == 2, "R must be <= 32");
    static_assert(NW % NRT == 0, "");
    static_assert(!SINGLE_V || D == 512, "1-buf V (p-RoPE K rebuild) is D=512 only");
    static_assert(NCOL * 4 * (SINGLE_V ? 1 : 2) <= NT, "loader threads");
    __shared__ FdV2ShMem<D, NRT, SINGLE_V> sh;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int hkv    = blockIdx.x;
    const int split  = blockIdx.y;
    if (hkv >= n_head_kv || split >= n_splits) return;
    static_assert(!IndependentRows || M_TOK == 1 || NRT == 1);
    const int first_row = IndependentRows ? int(blockIdx.z) * M_TOK : 0;
    const int rows = !IndependentRows ? M_TOK : M_TOK > 1 ? row_splits.x : int(gridDim.z);
    int splits = n_splits;
    if constexpr (IndependentRows) {
        if constexpr (M_TOK == 1) {
            const int counts[]{row_splits.x, row_splits.y, row_splits.z, row_splits.w};
            splits = counts[first_row];
            if (splits == 1 && split != 0) return;
        }
        Q += (size_t)first_row * n_head_q * D;
        positions += first_row;
    }

    const int32_t eff_kv_max = kv_max_pos_dev ? *kv_max_pos_dev : kv_max_pos;
    int32_t kbeg_m[M_TOK], kend_m[M_TOK];
    int32_t k_start = 0x7fffffff, k_end = -1;
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        if (first_row + m >= rows) { // Nobody there.
            kbeg_m[m] = 0;
            kend_m[m] = -1;
            continue;
        }
        const int32_t qp = positions[m];
        const int32_t ke = (eff_kv_max >= 0 && eff_kv_max < qp) ? eff_kv_max : qp;
        const int32_t kb = (swa_window > 0 && qp >= swa_window) ? (qp - swa_window + 1) : 0;
        kbeg_m[m] = kb;
        kend_m[m] = ke;
        if (kb < k_start) k_start = kb;
        if (ke > k_end) k_end = ke;
    }
    const int32_t total_len = k_end - k_start + 1;
    const int32_t chunk_len = (total_len + splits - 1) / splits;
    const int32_t kp_beg    = k_start + split * chunk_len;
    const int32_t kp_end    = min(k_end, kp_beg + chunk_len - 1);

    // ---- per-thread p-RoPE constants (krot phase: thread -> pair j, 4 tokens) ----
    const int rj  = tid & 63;
    const int rtg = tid >> 6;
    float r_freq = 0.0f, r_dc = 1.0f, r_ds = 0.0f, r_kwl = 0.0f, r_kwh = 0.0f;
    if constexpr (SINGLE_V) {
        const float theta_scale = powf(freq_base, -2.0f / 512.0f);
        const float ff = rope_freqs ? rope_freqs[rj] : 1.0f;
        r_freq = (ff > 0.0f && ff < 1e20f) ? (powf(theta_scale, (float)rj) / ff) : 0.0f;
        sincosf(r_freq, &r_ds, &r_dc);
        r_kwl = k_norm_w[rj];
        r_kwh = k_norm_w[256 + rj];
    }

    // ---- init LDS row state ----
    for (int i = tid; i < NRT * 16 * 24; i += NT) (&sh.p_sh[0][0])[i] = (_Float16)0.0f;
    if (tid < NRT * 16) sh.alpha[tid] = 1.0f;

    // ---- Q -> A fragments (registers), S-phase decomposition ----
    const int rt_s  = wid / WPR;
    const int dg    = wid % WPR;
    const int d0s   = dg * DPW;
    const int row_a = rt_s * 16 + lane_i;
    const bool row_ok = row_a < R;
    uint32_t qa[NSB][4];
    {
        const int m_a = row_ok ? (row_a / GQA) : 0;
        const int g_a = row_ok ? (row_a % GQA) : 0;
        const float * qrow = Q + ((size_t)m_a * n_head_q + (size_t)hkv * GQA + g_a) * D;
        #pragma unroll
        for (int qbl = 0; qbl < NQB; ++qbl) {
            const int dq  = d0s + qbl * 32;
            const bool rot = SINGLE_V && (dq < 64 || (dq >= 256 && dq < 320));
            float qv[2][8];
            #pragma unroll
            for (int sbb = 0; sbb < 2; ++sbb) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int d = dq + sbb * 16 + lane_h * 8 + k;
                    float v = row_ok ? qrow[d] : 0.0f;
                    if constexpr (SINGLE_V) { if (!rot) v *= k_norm_w[d]; }
                    qv[sbb][k] = v;
                }
            }
            if (rot) {
                #pragma unroll
                for (int sbb = 0; sbb < 2; ++sbb) {
                    halfx8_t h;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) h[k] = (_Float16)(qv[sbb][k] * kLog2E);
                    __builtin_memcpy(qa[qbl * 2 + sbb], &h, 16);
                }
                if (lane_h == 0) sh.q_sc[row_a][(dq >> 5)] = 0.0f;
            } else {
                float amax = 0.0f;
                #pragma unroll
                for (int sbb = 0; sbb < 2; ++sbb)
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(qv[sbb][k]));
                amax = fmaxf(amax, shfl_xor_f32_16(amax));
                const float sc  = amax * (1.0f / 127.0f);
                const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                #pragma unroll
                for (int sbb = 0; sbb < 2; ++sbb) {
                    int qi[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) qi[k] = max(-127, min(127, __float2int_rn(qv[sbb][k] * isc)));
                    qa[qbl * 2 + sbb][0] = (uint32_t)pack_i8x4(qi[0], qi[1], qi[2], qi[3]);
                    qa[qbl * 2 + sbb][1] = (uint32_t)pack_i8x4(qi[4], qi[5], qi[6], qi[7]);
                    qa[qbl * 2 + sbb][2] = 0u;
                    qa[qbl * 2 + sbb][3] = 0u;
                }
                if (lane_h == 0) sh.q_sc[row_a][(dq >> 5)] = sc * kLog2E;
            }
        }
    }
    __syncthreads();
    float qsc_r[NQB][8];
    #pragma unroll
    for (int qbl = 0; qbl < NQB; ++qbl)
        #pragma unroll
        for (int l = 0; l < 8; ++l) qsc_r[qbl][l] = sh.q_sc[rt_s * 16 + lane_h * 8 + l][(d0s >> 5) + qbl];

    // ---- per-thread softmax row state (thread -> row tid>>4 (+16*pass), token tid&15) ----
    constexpr int ROWS_PER_PASS = NT / 16;
    constexpr int NPASS = (R + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    float rmax[NPASS], rsum[NPASS];
    #pragma unroll
    for (int p = 0; p < NPASS; ++p) { rmax[p] = -1e30f; rsum[p] = 0.0f; }

    floatx8_t o_acc[NRT][4];
    #pragma unroll
    for (int rt = 0; rt < NRT; ++rt)
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) o_acc[rt][ti] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const size_t head_tok_base = (size_t)hkv * cache_capacity;
    const uint4 * vq_head    = (const uint4 *)(V_qs + head_tok_base * D);
    const uint16_t * vd_head = V_d + head_tok_base * NB;
    const uint4 * kq_head    = SINGLE_V ? nullptr : (const uint4 *)(K_qs + head_tok_base * D);
    const uint16_t * kd_head = SINGLE_V ? nullptr : (K_d + head_tok_base * NB);
    const bool ring = swa_window > 0;

    // loader roles: tid < NCOL*4 -> V uint4 column (16 dims) x 4 tokens; next NCOL*4 -> K (2-buf only)
    constexpr int NLD = NCOL * 4;
    const bool ld_v  = tid < NLD;
    const bool ld_k  = !SINGLE_V && tid >= NLD && tid < 2 * NLD;
    const int  ld_c  = tid % NCOL;
    const int  ld_tq = (tid / NCOL) & 3;
    const int  sc_t  = tid / NB;
    const int  sc_b  = tid % NB;
    uint4    pf[4];
    uint16_t pf_vsc = 0, pf_ksc = 0;

    auto slot_of = [&](int32_t kp) __attribute__((always_inline)) -> size_t {
        return (size_t)(ring ? (kp % cache_capacity) : kp);
    };
    auto prefetch = [&](int32_t kpt) __attribute__((always_inline)) {
        const int32_t cnt = min(16, kp_end - kpt + 1);
        if (ld_v || ld_k) {
            const uint4 * src = ld_v ? vq_head : kq_head;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = ld_tq * 4 + i;
                pf[i] = (t < cnt) ? src[slot_of(kpt + t) * NCOL + ld_c] : make_uint4(0, 0, 0, 0);
            }
        }
        pf_vsc = (sc_t < cnt) ? vd_head[slot_of(kpt + sc_t) * NB + sc_b] : (uint16_t)0;
        if constexpr (!SINGLE_V) pf_ksc = (sc_t < cnt) ? kd_head[slot_of(kpt + sc_t) * NB + sc_b] : (uint16_t)0;
    };

    if (kp_beg <= kp_end) prefetch(kp_beg);

    for (int32_t kp0 = kp_beg; kp0 <= kp_end; kp0 += 16) {
        const int32_t t_cnt = min(16, kp_end - kp0 + 1);

        // A. registers -> LDS (token-major + dim-major V, token-major K, scales)
        if (ld_v) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) *(uint4 *)&sh.v_tok[ld_tq * 4 + i][ld_c * 16] = pf[i];
            const uint32_t w[4][4] = {
                {pf[0].x, pf[1].x, pf[2].x, pf[3].x}, {pf[0].y, pf[1].y, pf[2].y, pf[3].y},
                {pf[0].z, pf[1].z, pf[2].z, pf[3].z}, {pf[0].w, pf[1].w, pf[2].w, pf[3].w}};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int d = ld_c * 16 + j * 4 + k;
                    *(uint32_t *)&sh.v_dim[fd_vdim_off(d) + ld_tq * 4] = fd_byte_col(w[j][0], w[j][1], w[j][2], w[j][3], k);
                }
            }
        } else if constexpr (!SINGLE_V) {
            if (ld_k) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) *(uint4 *)&sh.k_tok[ld_tq * 4 + i][ld_c * 16] = pf[i];
            }
        }
        {
            const float f = fp16_to_fp32(pf_vsc);
            sh.v_sc[sc_t][sc_b]   = f;
            sh.v_sc_t[sc_b][sc_t] = (_Float16)(f * kFdPvScale);
            if constexpr (!SINGLE_V) sh.k_sc[sc_t][sc_b] = fp16_to_fp32(pf_ksc);
        }
        __syncthreads();

        if (kp0 + 16 <= kp_end) prefetch(kp0 + 16);

        // B. p-RoPE K for the 128 rotated dims, f16 (all 256 threads: pair rj, tokens rtg*4..+3)
        if constexpr (SINGLE_V) {
            float s, c;
            sincosf((float)(kp0 + rtg * 4) * r_freq, &s, &c);
            const int b_lo = rj >> 5;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = rtg * 4 + i;
                const float v_lo = (float)sh.v_tok[t][rj]       * sh.v_sc[t][b_lo]     * r_kwl;
                const float v_hi = (float)sh.v_tok[t][256 + rj] * sh.v_sc[t][8 + b_lo] * r_kwh;
                sh.krot[t][rj]      = (_Float16)(v_lo * c - v_hi * s);
                sh.krot[t][64 + rj] = (_Float16)(v_lo * s + v_hi * c);
                const float nc = c * r_dc - s * r_ds;
                const float ns = s * r_dc + c * r_ds;
                c = nc; s = ns;
            }
            __syncthreads();
        }

        // C. partial S over this wave's DPW dims for row tile rt_s
        {
            floatx8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int qbl = 0; qbl < NQB; ++qbl) {
                const int dq  = d0s + qbl * 32;
                const bool rot = SINGLE_V && (dq < 64 || (dq >= 256 && dq < 320));
                if (rot) {
                    const int koff = (dq < 64) ? dq : (64 + dq - 256);
                    #pragma unroll
                    for (int sbb = 0; sbb < 2; ++sbb) {
                        halfx8_t a, b;
                        __builtin_memcpy(&a, qa[qbl * 2 + sbb], 16);
                        __builtin_memcpy(&b, &sh.krot[lane_i][koff + sbb * 16 + lane_h * 8], 16);
                        s_acc = wmma_f32_16x16x16_f16(a, b, s_acc);
                    }
                } else {
                    int32x8_t idot = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (int sbb = 0; sbb < 2; ++sbb) {
                        int32x2_t a;
                        a[0] = (int)qa[qbl * 2 + sbb][0];
                        a[1] = (int)qa[qbl * 2 + sbb][1];
                        const int8_t * kb = SINGLE_V ? &sh.v_tok[lane_i][dq + sbb * 16 + lane_h * 8]
                                                     : &sh.k_tok[lane_i][dq + sbb * 16 + lane_h * 8];
                        idot = wmma_i32_16x16x16_iu8<true, true>(a, load_i8x8_lds(kb), idot);
                    }
                    const float ksc = SINGLE_V ? sh.v_sc[lane_i][dq >> 5] : sh.k_sc[lane_i][dq >> 5];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) s_acc[l] += (float)idot[l] * (qsc_r[qbl][l] * ksc);
                }
            }
            #pragma unroll
            for (int l = 0; l < 8; ++l) sh.s_part[dg][rt_s * 16 + lane_h * 8 + l][lane_i] = s_acc[l];
        }
        __syncthreads();

        // D. reduce partial S, online softmax per row (half-wave = one row of 16 tokens)
        #pragma unroll
        for (int p = 0; p < NPASS; ++p) {
            const int rr = p * ROWS_PER_PASS + (tid >> 4);
            const int c  = tid & 15;
            if (rr < R) {
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < WPR; ++w) s += sh.s_part[w][rr][c];
                const int m = rr / GQA;
                int32_t kb = kbeg_m[0], ke = kend_m[0];
                #pragma unroll
                for (int mm = 1; mm < M_TOK; ++mm) if (mm == m) { kb = kbeg_m[mm]; ke = kend_m[mm]; }
                const int32_t kp = kp0 + c;
                const bool valid = (c < t_cnt) && (kp >= kb) && (kp <= ke);
                s = valid ? s : -1e30f;
                const float tmax  = halfwarp_reduce_max(s);
                const float m_new = fmaxf(rmax[p], tmax);
                const float alpha = fast_exp2f(rmax[p] - m_new);
                const float pv    = valid ? fast_exp2f(s - m_new) : 0.0f;
                sh.p_sh[rr][c] = (_Float16)pv;
                rsum[p] = rsum[p] * alpha + halfwarp_reduce_sum(pv);
                rmax[p] = m_new;
                if (c == 0) sh.alpha[rr] = alpha;
            }
        }
        __syncthreads();

        // E. O = alpha*O + P' V  (this wave: dims wid*64 .. +63, all row tiles)
        {
            const int d0p = wid * 64;
            #pragma unroll
            for (int rt = 0; rt < NRT; ++rt) {
                float a8[8];
                bool need = false;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    a8[l] = sh.alpha[rt * 16 + lane_h * 8 + l];
                    need |= (a8[l] != 1.0f);
                }
                if (__any(need)) {
                    #pragma unroll
                    for (int ti = 0; ti < 4; ++ti)
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) o_acc[rt][ti][l] *= a8[l];
                }
            }
            halfx8_t pq[NRT][2];
            #pragma unroll
            for (int rt = 0; rt < NRT; ++rt) {
                halfx8_t p8;
                __builtin_memcpy(&p8, &sh.p_sh[rt * 16 + lane_i][lane_h * 8], 16);
                #pragma unroll
                for (int qbl = 0; qbl < 2; ++qbl) {
                    halfx8_t vs8;
                    __builtin_memcpy(&vs8, &sh.v_sc_t[(d0p >> 5) + qbl][lane_h * 8], 16);
                    pq[rt][qbl] = p8 * vs8;
                }
            }
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                const int d = d0p + ti * 16 + lane_i;
                uint2 raw;
                __builtin_memcpy(&raw, &sh.v_dim[fd_vdim_off(d) + lane_h * 8], 8);
                const halfx8_t vf = fd_i8x8_to_f16(raw.x, raw.y);
                #pragma unroll
                for (int rt = 0; rt < NRT; ++rt) o_acc[rt][ti] = wmma_f32_16x16x16_f16(pq[rt][ti >> 1], vf, o_acc[rt][ti]);
            }
        }
        __syncthreads();
    }

    // ---- epilogue ----
    constexpr int PSTR = D + 2;
    #pragma unroll
    for (int p = 0; p < NPASS; ++p) {
        const int rr = p * ROWS_PER_PASS + (tid >> 4);
        if (rr < R && (tid & 15) == 0) {
            sh.rsum[rr] = rsum[p];
            if (splits > 1) {
                const int m = first_row + rr / GQA, g = rr % GQA;
                if (m >= rows) continue;
                float * dst = partial_out + (((size_t)split * rows + m) * n_head_q + (size_t)hkv * GQA + g) * PSTR;
                dst[D]     = rmax[p];
                dst[D + 1] = rsum[p];
            }
        }
    }
    __syncthreads();
    const int d0p = wid * 64;
    #pragma unroll
    for (int rt = 0; rt < NRT; ++rt) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r = rt * 16 + lane_h * 8 + l;
            if (r >= R) continue;
            const int m = first_row + r / GQA, g = r % GQA;
            if (m >= rows) continue;
            const size_t hq = (size_t)hkv * GQA + g;
            if (splits == 1) {
                const float rs  = sh.rsum[r];
                const float inv = (rs > 0.0f) ? (kFdPvScaleInv / rs) : 0.0f;
                float * dst = final_O + ((size_t)m * n_head_q + hq) * D + d0p + lane_i;
                #pragma unroll
                for (int ti = 0; ti < 4; ++ti) dst[ti * 16] = o_acc[rt][ti][l] * inv;
            } else {
                float * dst = partial_out + (((size_t)split * rows + m) * n_head_q + hq) * PSTR + d0p + lane_i;
                #pragma unroll
                for (int ti = 0; ti < 4; ++ti) dst[ti * 16] = o_acc[rt][ti][l] * kFdPvScaleInv;
            }
        }
    }
}

// Split-K merge v2: per-split weights computed once per block, dims spread over grid.z chunks.
// Optionally quantizes O directly into Q8_1 (O_q8) per wave32 with zero extra barriers or round-trips!
// grid = (n_head_q, M, head_dim / 128), block = 128, n_splits <= 128.
__global__ __launch_bounds__(128) void k_flash_decode_merge_v2(
    const float * __restrict__ partial_in,
    float * __restrict__ O,
    block_q8_1 * __restrict__ O_q8,
    int32_t M,
    int32_t n_head_q,
    int32_t head_dim,
    int32_t n_splits, unsigned direct_rows) {
    const int hq  = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;
    if (direct_rows & (1u << m)) {
        if (O_q8) {
            const size_t i = ((size_t)m * n_head_q + hq) * head_dim + blockIdx.z * 128 + tid;
            wave32_store_q8_1(O[i], O_q8[i / 32]);
        }
        return;
    }
    __shared__ float w_sh[128];
    __shared__ float red[4];
    const int stride = head_dim + 2;
    const size_t split_stride = (size_t)M * n_head_q * stride;
    const float * base = partial_in + ((size_t)m * n_head_q + hq) * stride;

    float rm = -1e30f, rs = 0.0f;
    if (tid < n_splits) {
        rs = base[(size_t)tid * split_stride + head_dim + 1];
        rm = (rs > 0.0f) ? base[(size_t)tid * split_stride + head_dim] : -1e30f;
    }
    float mx = warp_reduce_max(rm);
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float w = (rs > 0.0f) ? exp2f(rm - gmax) : 0.0f;
    if (tid < 128) w_sh[tid] = w;
    float ws = warp_reduce_sum(w * rs);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = ws;
    __syncthreads();
    const float gsum = red[0] + red[1] + red[2] + red[3];
    const float inv  = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

    const int d = blockIdx.z * 128 + tid;
    if (d >= head_dim) return;
    float acc0 = 0.0f, acc1 = 0.0f;
    int s = 0;
    for (; s + 1 < n_splits; s += 2) {
        acc0 += w_sh[s]     * base[(size_t)s * split_stride + d];
        acc1 += w_sh[s + 1] * base[(size_t)(s + 1) * split_stride + d];
    }
    if (s < n_splits) acc0 += w_sh[s] * base[(size_t)s * split_stride + d];
    const float val = (acc0 + acc1) * inv;
    if (O_q8) {
        const size_t q8_idx = (((size_t)m * n_head_q + hq) * (head_dim >> 5)) + (size_t)blockIdx.z * 4 + (tid >> 5);
        wave32_store_q8_1(val, O_q8[q8_idx]);
    } else {
        O[((size_t)m * n_head_q + hq) * head_dim + d] = val;
    }
}

__global__ void k_flash_decode_merge(
    const float * __restrict__ partial_in,
    float * __restrict__ O,
    int32_t M,
    int32_t n_head_q,
    int32_t head_dim,
    int32_t n_splits) {
    const int hq = blockIdx.x;
    const int m  = blockIdx.y;
    if (hq >= n_head_q || m >= M) return;

    const int stride = head_dim + 2;
    // Find global max across splits (row_max is in base-2!)
    float gmax = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float * src = partial_in + (((size_t)s * M + m) * n_head_q + hq) * stride;
        if (src[head_dim + 1] > 0.0f) gmax = fmaxf(gmax, src[head_dim + 0]);
    }

    float gsum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float * src = partial_in + (((size_t)s * M + m) * n_head_q + hq) * stride;
        const float ss = src[head_dim + 1];
        if (ss > 0.0f) gsum += ss * exp2f(src[head_dim + 0] - gmax);
    }
    const float inv_gsum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

    float * out = O + ((size_t)m * n_head_q + hq) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float * src = partial_in + (((size_t)s * M + m) * n_head_q + hq) * stride;
            if (src[head_dim + 1] > 0.0f) {
                acc += src[d] * exp2f(src[head_dim + 0] - gmax);
            }
        }
        out[d] = acc * inv_gsum;
    }
}

// ============================================================================
// Phase 2B v2: High-Throughput GQA-Sharing gfx12 WMMA FlashAttention Prefill
//   - Q fragments kept in registers per wave (ZERO q_sh LDS traffic!)
//   - Register-prefetched KV tiles overlapped with WMMA compute
//   - 256-thread FP16 p-RoPE krot + FP16 WMMA on rotated dims (zero Q8 repack!)
//   - Bank-conflict-free dim-major v_dim + fd_i8x8_to_f16 (0x6400 magic) + v_sc folded into P
//   - Batched S+softmax across all G_Q heads (only 4 barriers/tile instead of 11!)
//   - Wave-uniform alpha==1.0f skip-rescale
// ============================================================================

template <int HEAD_DIM, bool SINGLE_V, int G_Q>
struct FlashPrefillShMem;

template <int HEAD_DIM, int G_Q>
struct FlashPrefillShMem<HEAD_DIM, true, G_Q> {
    static constexpr int kNW = HEAD_DIM / 64;
    static constexpr int kNB = HEAD_DIM / 32;
    alignas(16) int8_t   v_tok[16][HEAD_DIM + 16];
    alignas(16) int8_t   v_dim[HEAD_DIM * 16 + (HEAD_DIM / 16) * 8];
    float                v_sc[16][kNB + 1];
    alignas(16) _Float16 v_sc_t[kNB][16];
    union {
        alignas(16) _Float16 krot[16][136];
        alignas(16) _Float16 p_sh[G_Q][16][24];
    };
    float                s_part[G_Q][kNW][16][16];
    float                q_sc_tmp[G_Q][16][kNB];
    int32_t              q_pos[16];
    float                row_max[G_Q][16];
    float                row_sum[G_Q][16];
    float                alpha[G_Q][16];
};

template <int HEAD_DIM, int G_Q>
struct FlashPrefillShMem<HEAD_DIM, false, G_Q> {
    static constexpr int kNW = HEAD_DIM / 64;
    static constexpr int kNB = HEAD_DIM / 32;
    alignas(16) int8_t   v_tok[16][HEAD_DIM + 16];
    alignas(16) int8_t   k_tok[16][HEAD_DIM + 16];
    alignas(16) int8_t   v_dim[HEAD_DIM * 16 + (HEAD_DIM / 16) * 8];
    float                v_sc[16][kNB + 1];
    float                k_sc[16][kNB + 1];
    alignas(16) _Float16 v_sc_t[kNB][16];
    float                s_part[G_Q][kNW][16][16];
    alignas(16) _Float16 p_sh[G_Q][16][24];
    float                q_sc_tmp[G_Q][16][kNB];
    int32_t              q_pos[16];
    float                row_max[G_Q][16];
    float                row_sum[G_Q][16];
    float                alpha[G_Q][16];
};

// Four heads per block (global D512, K = V). o_acc alone takes 128 VGPRs, so the FP16 query fragments of the two
// p-RoPE waves live in LDS instead of registers (they would spill to scratch), and S + softmax run on two heads at a
// time so that s_part stays at two heads. krot must outlive the first pass, hence no union with p_sh.
template <int HEAD_DIM>
struct FlashPrefillShMem<HEAD_DIM, true, 4> {
    static constexpr int kNW = HEAD_DIM / 64;
    static constexpr int kNB = HEAD_DIM / 32;
    alignas(16) int8_t   v_tok[16][HEAD_DIM + 16];
    alignas(16) int8_t   v_dim[HEAD_DIM * 16 + (HEAD_DIM / 16) * 8];
    float                v_sc[16][kNB + 1];
    alignas(16) _Float16 v_sc_t[kNB][16];
    alignas(16) _Float16 krot[16][136];
    alignas(16) _Float16 p_sh[4][16][24];
    alignas(16) _Float16 q_rot[4][16][136];
    float                s_part[2][kNW][16][16];
    float                q_sc_tmp[4][16][kNB];
    int32_t              q_pos[16];
    float                row_max[4][16];
    float                row_sum[4][16];
    float                alpha[4][16];
};
static_assert(sizeof(FlashPrefillShMem<512, true, 4>) <= 64 * 1024, "prefill tile exceeds the 64 KiB LDS limit");

// RDNA 4 v_perm selects four bytes from (lo, hi). Transpose four Q8 tokens
// in pairs so adjacent output columns share the first two permutations.
__device__ __forceinline__ void prefill_transpose4(int8_t* tile, int d, int t,
                                                    uint32_t a, uint32_t b, uint32_t c, uint32_t e) {
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const unsigned mask = 0x05010400u + pair * 0x02020202u;
        const unsigned ab = __builtin_amdgcn_perm(b, a, mask);
        const unsigned ce = __builtin_amdgcn_perm(e, c, mask);
        const int col = d + pair * 2;
        *(uint32_t *)&tile[fd_vdim_off(col) + t] = __builtin_amdgcn_perm(ce, ab, 0x05040100u);
        *(uint32_t *)&tile[fd_vdim_off(col + 1) + t] = __builtin_amdgcn_perm(ce, ab, 0x07060302u);
    }
}

// Same signed byte -> half conversion as fd_i8x8_to_f16. Interleave the
// biased bytes with 0x64 to encode 1024 + (value + 128) exactly in FP16.
__device__ __forceinline__ halfx8_t prefill_unpack8(uint32_t w0, uint32_t w1) {
    const uint32_t u0 = w0 ^ 0x80808080u, u1 = w1 ^ 0x80808080u;
    uint32_t h[4];
    h[0] = __builtin_amdgcn_perm(0x64646464u, u0, 0x04010400u);
    h[1] = __builtin_amdgcn_perm(0x64646464u, u0, 0x04030402u);
    h[2] = __builtin_amdgcn_perm(0x64646464u, u1, 0x04010400u);
    h[3] = __builtin_amdgcn_perm(0x64646464u, u1, 0x04030402u);
    halfx8_t v;
    __builtin_memcpy(&v, h, 16);
    return v - (_Float16)1152.0f;
}

// SPAN: row m also sees the rows behind it up to position reach[m] (image tokens on SWA layers).
template <int HEAD_DIM, bool SINGLE_V, int G_Q, bool GLOBAL_Q8 = false, bool SPAN = false>
__global__ __launch_bounds__(HEAD_DIM / 2, (HEAD_DIM == 512 && G_Q >= 4) ? 1 : 2)
void k_flash_prefill_wmma(
    const float * __restrict__ Q,
    const int8_t * __restrict__ K_qs,
    const uint16_t * __restrict__ K_d,
    const int8_t * __restrict__ V_qs,
    const uint16_t * __restrict__ V_d,
    const float * __restrict__ k_norm_w,
    const float * __restrict__ rope_freqs,
    const int32_t * __restrict__ positions,
    float * __restrict__ O,
    int32_t M,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t cache_capacity,
    int32_t swa_window,
    int32_t kv_max_pos,
    float freq_base,
    const int32_t * __restrict__ reach) {
    constexpr int D    = HEAD_DIM;
    constexpr int NT   = D / 2;       // 256 for D=512, 128 for D=256
    constexpr int kNW  = D / 64;      // 8 for D=512, 4 for D=256
    constexpr int kNB  = D / 32;      // 16 for D=512, 8 for D=256
    constexpr int NCOL = D / 16;      // 32 for D=512, 16 for D=256
    constexpr bool Q_LDS = SINGLE_V && G_Q == 4;   // rotated query fragments in LDS (see FlashPrefillShMem)
    constexpr int G_S  = Q_LDS ? 2 : G_Q;          // heads per S + softmax pass
    __shared__ FlashPrefillShMem<D, SINGLE_V, G_Q> sh;
    __shared__ int32_t q_reach[SPAN ? 16 : 1];

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    int lane_i = lane & 15;
    int lane_h = lane >> 4;
    const int hq0    = blockIdx.x * G_Q;
    const int q0     = blockIdx.y * 16;
    if (hq0 >= n_head_q || q0 >= M) return;

    const int gqa = n_head_q / n_head_kv;
    const int hkv = hq0 / gqa;
    int d0 = wid * 64;
    const bool is_rot_wave = SINGLE_V && (wid == 0 || wid == 4);

    // 1. Load query positions & initialize softmax state
    if (tid < 16) {
        sh.q_pos[tid] = (q0 + tid < M) ? positions[q0 + tid] : -1;
        if constexpr (SPAN) q_reach[tid] = (q0 + tid < M) ? reach[q0 + tid] : -1;
        #pragma unroll
        for (int qh = 0; qh < G_Q; ++qh) {
            sh.row_max[qh][tid] = -1e30f;
            sh.row_sum[qh][tid] = 0.0f;
            sh.alpha[qh][tid]   = 1.0f;
        }
    }

    // Per-thread p-RoPE constants (all 256 threads: pair rj = tid & 63, 4 tokens rtg*4..+3)
    int rj  = tid & 63;
    int rtg = tid >> 6;
    float r_freq = 0.0f, r_dc = 1.0f, r_ds = 0.0f, r_dc16 = 1.0f, r_ds16 = 0.0f, r_kwl = 0.0f, r_kwh = 0.0f;
    if constexpr (SINGLE_V) {
        const float theta_scale = powf(freq_base, -2.0f / 512.0f);
        const float ff = rope_freqs ? rope_freqs[rj] : 1.0f;
        r_freq = (ff > 0.0f && ff < 1e20f) ? (powf(theta_scale, (float)rj) / ff) : 0.0f;
        sincosf(r_freq, &r_ds, &r_dc);
        sincosf(16.0f * r_freq, &r_ds16, &r_dc16);
        r_kwl = k_norm_w[rj];
        r_kwh = k_norm_w[256 + rj];
    }

    // 2. Load & pack Q[G_Q][16][d0..d0+63] directly into per-wave registers!
    //    Unrotated waves store int8x8 in qa[qh][sb][0..1]; rotated waves store halfx8 in qa[qh][sb][0..3]
    //    (or in sh.q_rot when Q_LDS).
    uint32_t qa[G_Q][4][Q_LDS ? 2 : 4];
    {
        const int gm = q0 + lane_i;
        #pragma unroll
        for (int qh = 0; qh < G_Q; ++qh) {
            const int hq = hq0 + qh;
            const bool row_ok = (gm < M && hq < n_head_q);
            const float * qrow = Q + ((size_t)gm * n_head_q + hq) * D;
            #pragma unroll
            for (int qbl = 0; qbl < 2; ++qbl) {
                const int dq = d0 + qbl * 32;
                float qv[2][8];
                #pragma unroll
                for (int sbb = 0; sbb < 2; ++sbb) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int d = dq + sbb * 16 + lane_h * 8 + k;
                        float v = row_ok ? qrow[d] : 0.0f;
                        if constexpr (SINGLE_V) { if (!is_rot_wave) v *= k_norm_w[d]; }
                        qv[sbb][k] = v;
                    }
                }
                if (is_rot_wave) {
                    #pragma unroll
                    for (int sbb = 0; sbb < 2; ++sbb) {
                        halfx8_t h;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) h[k] = (_Float16)(qv[sbb][k] * kLog2E);
                        if constexpr (Q_LDS) {
                            const int koff = ((wid == 0) ? 0 : 64) + (qbl * 2 + sbb) * 16 + lane_h * 8;
                            __builtin_memcpy(&sh.q_rot[qh][lane_i][koff], &h, 16);
                        } else {
                            __builtin_memcpy(qa[qh][qbl * 2 + sbb], &h, 16);
                        }
                    }
                    if (lane_h == 0) sh.q_sc_tmp[qh][lane_i][dq >> 5] = 0.0f;
                } else {
                    float amax = 0.0f;
                    #pragma unroll
                    for (int sbb = 0; sbb < 2; ++sbb)
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(qv[sbb][k]));
                    amax = fmaxf(amax, shfl_xor_f32_16(amax));
                    const float sc  = amax * (1.0f / 127.0f);
                    const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    #pragma unroll
                    for (int sbb = 0; sbb < 2; ++sbb) {
                        int qi[8];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) qi[k] = max(-127, min(127, __float2int_rn(qv[sbb][k] * isc)));
                        qa[qh][qbl * 2 + sbb][0] = pack_i8x4(qi[0], qi[1], qi[2], qi[3]);
                        qa[qh][qbl * 2 + sbb][1] = pack_i8x4(qi[4], qi[5], qi[6], qi[7]);
                        if constexpr (!Q_LDS) {
                            qa[qh][qbl * 2 + sbb][2] = 0u;
                            qa[qh][qbl * 2 + sbb][3] = 0u;
                        }
                    }
                    if (lane_h == 0) sh.q_sc_tmp[qh][lane_i][dq >> 5] = sc * kLog2E;
                }
            }
        }
    }
    __syncthreads();

    int32_t q_pos_min = 0x7fffffff, q_pos_max = -1, reach_max = -1;
    bool all_q_valid = true;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int32_t qp = sh.q_pos[i];
        if (qp >= 0) {
            if (qp < q_pos_min) q_pos_min = qp;
            if (qp > q_pos_max) q_pos_max = qp;
            if constexpr (SPAN) reach_max = max(reach_max, q_reach[i]);
        } else {
            all_q_valid = false;
        }
    }
    if (q_pos_max < 0) return;

    const int32_t k_start_blk = (swa_window > 0 && q_pos_min >= swa_window) ? (q_pos_min - swa_window + 1) : 0;
    const int32_t k_last      = SPAN ? reach_max : q_pos_max;
    const int32_t k_end_blk   = (kv_max_pos >= 0 && kv_max_pos < k_last) ? kv_max_pos : k_last;

    floatx8_t o_acc[G_Q][4];
    #pragma unroll
    for (int qh = 0; qh < G_Q; ++qh)
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti)
            o_acc[qh][ti] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const size_t head_tok_base = (size_t)hkv * cache_capacity;
    const uint4 * vq_head    = (const uint4 *)(V_qs + head_tok_base * D);
    const uint16_t * vd_head = V_d + head_tok_base * kNB;
    const uint4 * kq_head    = SINGLE_V ? nullptr : (const uint4 *)(K_qs + head_tok_base * D);
    const uint16_t * kd_head = SINGLE_V ? nullptr : (K_d + head_tok_base * kNB);
    const bool ring = !GLOBAL_Q8 && swa_window > 0;

    // Loader roles (identical to k_flash_decode_wmma): NLD = NCOL * 4 threads load V (4 toks/thr), next NLD load K (2-buf)
    constexpr int NLD = NCOL * 4;
    const bool ld_v  = tid < NLD;
    const bool ld_k  = !SINGLE_V && tid >= NLD && tid < 2 * NLD;
    int ld_c  = tid % NCOL;
    int ld_tq = (tid / NCOL) & 3;
    int sc_t  = tid / kNB;
    int sc_b  = tid % kNB;
    uint4    pf[4];
    uint16_t pf_vsc = 0, pf_ksc = 0;

    auto slot_of = [&](int32_t kp) __attribute__((always_inline)) -> size_t {
        return (size_t)(ring ? (kp % cache_capacity) : kp);
    };
    auto prefetch = [&](int32_t kpt) __attribute__((always_inline)) {
        const int32_t cnt = min(16, k_end_blk - kpt + 1);
        if (ld_v || ld_k) {
            const uint4 * src = ld_v ? vq_head : kq_head;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = ld_tq * 4 + i;
                pf[i] = (t < cnt) ? src[slot_of(kpt + t) * NCOL + ld_c] : make_uint4(0, 0, 0, 0);
            }
        }
        pf_vsc = (sc_t < cnt) ? vd_head[slot_of(kpt + sc_t) * kNB + sc_b] : (uint16_t)0;
        if constexpr (!SINGLE_V) pf_ksc = (sc_t < cnt) ? kd_head[slot_of(kpt + sc_t) * kNB + sc_b] : (uint16_t)0;
    };

    if (k_start_blk <= k_end_blk) prefetch(k_start_blk);

    constexpr int kHalfWaves = kNW * 2;
    int hw_id  = tid >> 4;
    int c_tok  = tid & 15;
    int q_base = lane_h * 8;
    // Q_LDS only: rederive the thread roles from an opaque tid (same values) at each phase of the tile loop. LICM
    // would otherwise keep dozens of LDS addresses live across the loop and push the kernel past 256 VGPRs.
    auto refresh_roles = [&]() __attribute__((always_inline)) {
        if constexpr (Q_LDS) {
            int t = tid;
            __asm__ volatile("" : "+v"(t));
            lane_i = t & 15;   lane_h = (t >> 4) & 1;       q_base = lane_h * 8;
            d0     = (t >> 5) * 64;
            rj     = t & 63;   rtg    = t >> 6;
            ld_c   = t % NCOL; ld_tq  = (t / NCOL) & 3;
            sc_t   = t / kNB;  sc_b   = t % kNB;
            hw_id  = t >> 4;   c_tok  = t & 15;
        }
    };
    float r_c = 1.0f, r_s = 0.0f;
    int tile_rot_idx = 0;

    for (int32_t kp0 = k_start_blk; kp0 <= k_end_blk; kp0 += 16) {
        const int32_t t_cnt = min(16, k_end_blk - kp0 + 1);
        refresh_roles();

        // 3a. Registers -> LDS (token-major + dim-major V, token-major K, pre-scaled v_sc_t)
        if (ld_v) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) *(uint4 *)&sh.v_tok[ld_tq * 4 + i][ld_c * 16] = pf[i];
            const uint32_t w[4][4] = {
                {pf[0].x, pf[1].x, pf[2].x, pf[3].x}, {pf[0].y, pf[1].y, pf[2].y, pf[3].y},
                {pf[0].z, pf[1].z, pf[2].z, pf[3].z}, {pf[0].w, pf[1].w, pf[2].w, pf[3].w}};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (GLOBAL_Q8) {
                    prefill_transpose4(sh.v_dim, ld_c * 16 + j * 4, ld_tq * 4, w[j][0], w[j][1], w[j][2], w[j][3]);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int d = ld_c * 16 + j * 4 + k;
                        *(uint32_t *)&sh.v_dim[fd_vdim_off(d) + ld_tq * 4] = fd_byte_col(w[j][0], w[j][1], w[j][2], w[j][3], k);
                    }
                }
            }
        } else if constexpr (!SINGLE_V) {
            if (ld_k) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) *(uint4 *)&sh.k_tok[ld_tq * 4 + i][ld_c * 16] = pf[i];
            }
        }
        {
            const float f = fp16_to_fp32(pf_vsc);
            sh.v_sc[sc_t][sc_b]   = f;
            sh.v_sc_t[sc_b][sc_t] = (_Float16)(f * kFdPvScale);
            if constexpr (!SINGLE_V) sh.k_sc[sc_t][sc_b] = fp16_to_fp32(pf_ksc);
        }
        __syncthreads();

        // Issue next tile prefetch while compute runs!
        if (kp0 + 16 <= k_end_blk) prefetch(kp0 + 16);

        // 3b. 256-thread parallel FP16 p-RoPE K for rotated dims (SINGLE_V only; 32-tile trig recurrence!)
        if constexpr (SINGLE_V) {
            if ((tile_rot_idx & 31) == 0) {
                sincosf((float)(kp0 + rtg * 4) * r_freq, &r_s, &r_c);
            }
            float c = r_c, s = r_s;
            const int b_lo = rj >> 5;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = rtg * 4 + i;
                const float v_lo = (float)sh.v_tok[t][rj]       * sh.v_sc[t][b_lo]     * r_kwl;
                const float v_hi = (float)sh.v_tok[t][256 + rj] * sh.v_sc[t][8 + b_lo] * r_kwh;
                sh.krot[t][rj]      = (_Float16)(v_lo * c - v_hi * s);
                sh.krot[t][64 + rj] = (_Float16)(v_lo * s + v_hi * c);
                if (i < 3) {
                    const float nc = c * r_dc - s * r_ds;
                    const float ns = s * r_dc + c * r_ds;
                    c = nc; s = ns;
                }
            }
            const float nrc = r_c * r_dc16 - r_s * r_ds16;
            const float nrs = r_s * r_dc16 + r_c * r_ds16;
            r_c = nrc; r_s = nrs;
            ++tile_rot_idx;
            __syncthreads();
        }

        // One pass over all heads, or two passes of two heads when Q_LDS (s_part is reused by the second pass).
        #pragma unroll
        for (int h0 = 0; h0 < G_Q; h0 += G_S) {
        refresh_roles();
        // 3c. Compute partial S for the G_S heads of this pass reusing K fragments in registers (ONE barrier per pass!)
        bool did_rot = false;
        if constexpr (SINGLE_V) {
            if (is_rot_wave) {
                did_rot = true;
                const int koff_base = (wid == 0) ? 0 : 64;
                halfx8_t b_f[4];
                #pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    __builtin_memcpy(&b_f[sb], &sh.krot[lane_i][koff_base + sb * 16 + lane_h * 8], 16);
                }
                #pragma unroll
                for (int qh = h0; qh < h0 + G_S; ++qh) {
                    floatx8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int sb = 0; sb < 4; ++sb) {
                        halfx8_t a_f;
                        if constexpr (Q_LDS) {
                            __builtin_memcpy(&a_f, &sh.q_rot[qh][lane_i][koff_base + sb * 16 + lane_h * 8], 16);
                        } else {
                            __builtin_memcpy(&a_f, qa[qh][sb], 16);
                        }
                        s_acc = wmma_f32_16x16x16_f16(a_f, b_f[sb], s_acc);
                    }
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) sh.s_part[qh - h0][wid][(q_base + l) ^ lane_h][lane_i] = s_acc[l];
                }
            }
        }
        if (!did_rot) {
            int32x2_t b_vec[4];
            float     ksc_b[2];
            #pragma unroll
            for (int qbl = 0; qbl < 2; ++qbl) {
                const int dq = d0 + qbl * 32;
                if constexpr (SINGLE_V) {
                    ksc_b[qbl] = sh.v_sc[lane_i][dq >> 5];
                    #pragma unroll
                    for (int sbb = 0; sbb < 2; ++sbb) {
                        b_vec[qbl * 2 + sbb] = load_i8x8_lds(&sh.v_tok[lane_i][dq + sbb * 16 + lane_h * 8]);
                    }
                } else {
                    ksc_b[qbl] = sh.k_sc[lane_i][dq >> 5];
                    #pragma unroll
                    for (int sbb = 0; sbb < 2; ++sbb) {
                        b_vec[qbl * 2 + sbb] = load_i8x8_lds(&sh.k_tok[lane_i][dq + sbb * 16 + lane_h * 8]);
                    }
                }
            }
            #pragma unroll
            for (int qh = h0; qh < h0 + G_S; ++qh) {
                float s_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int qbl = 0; qbl < 2; ++qbl) {
                    int32x8_t idot = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (int sbb = 0; sbb < 2; ++sbb) {
                        int32x2_t a_vec;
                        a_vec[0] = (int)qa[qh][qbl * 2 + sbb][0];
                        a_vec[1] = (int)qa[qh][qbl * 2 + sbb][1];
                        idot = wmma_i32_16x16x16_iu8<true, true>(a_vec, b_vec[qbl * 2 + sbb], idot);
                    }
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        s_acc[l] += (float)idot[l] * (sh.q_sc_tmp[qh][q_base + l][(d0 >> 5) + qbl] * ksc_b[qbl]);
                    }
                }
                #pragma unroll
                for (int l = 0; l < 8; ++l) sh.s_part[qh - h0][wid][(q_base + l) ^ lane_h][lane_i] = s_acc[l];
            }
        }
        __syncthreads();

        // 3d. Batched online softmax across the pass's (G_S * 16) rows in parallel (ONE barrier!)
        const bool full_valid = all_q_valid &&
                                (kp0 + 15 <= q_pos_min) &&
                                (swa_window == 0 || kp0 >= q_pos_max - swa_window + 1) &&
                                (kv_max_pos < 0 || kp0 + 15 <= kv_max_pos);
        if (full_valid) {
            for (int row = h0 * 16 + hw_id; row < (h0 + G_S) * 16; row += kHalfWaves) {
                const int qh = row >> 4;
                const int qr = row & 15;
                const int qr_s = qr ^ ((qr >> 3) & 1);
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < kNW; ++w) s += sh.s_part[qh - h0][w][qr_s][c_tok];

                const float tmax  = halfwarp_reduce_max(s);
                const float m_old = sh.row_max[qh][qr];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e29f) ? fast_exp2f(m_old - m_new) : 0.0f;
                const float pv    = ((s - m_new) > -32.0f) ? fast_exp2f(s - m_new) : 0.0f;
                sh.p_sh[qh][qr][c_tok] = (_Float16)pv;
                const float tsum  = halfwarp_reduce_sum(pv);
                if (c_tok == 0) {
                    sh.alpha[qh][qr]   = alpha;
                    sh.row_max[qh][qr] = m_new;
                    sh.row_sum[qh][qr] = sh.row_sum[qh][qr] * alpha + tsum;
                }
            }
        } else {
            for (int row = h0 * 16 + hw_id; row < (h0 + G_S) * 16; row += kHalfWaves) {
                const int qh = row >> 4;
                const int qr = row & 15;
                const int qr_s = qr ^ ((qr >> 3) & 1);
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < kNW; ++w) s += sh.s_part[qh - h0][w][qr_s][c_tok];

                const int32_t qp   = sh.q_pos[qr];
                const int32_t kp   = kp0 + c_tok;
                const int32_t k_lo = (swa_window > 0 && qp >= swa_window) ? (qp - swa_window + 1) : 0;
                const bool valid   = (qp >= 0) && (c_tok < t_cnt) && (kp >= k_lo) && (kp <= (SPAN ? q_reach[qr] : qp)) && (kv_max_pos < 0 || kp <= kv_max_pos);
                s = valid ? s : -1e30f;

                const float tmax  = halfwarp_reduce_max(s);
                const float m_old = sh.row_max[qh][qr];
                const float m_new = fmaxf(m_old, tmax);
                const float alpha = (m_old > -1e29f) ? fast_exp2f(m_old - m_new) : 0.0f;
                const float pv    = (valid && (s - m_new) > -32.0f) ? fast_exp2f(s - m_new) : 0.0f;
                sh.p_sh[qh][qr][c_tok] = (_Float16)pv;
                const float tsum  = halfwarp_reduce_sum(pv);
                if (c_tok == 0) {
                    sh.alpha[qh][qr]   = alpha;
                    sh.row_max[qh][qr] = m_new;
                    sh.row_sum[qh][qr] = sh.row_sum[qh][qr] * alpha + tsum;
                }
            }
        }
        __syncthreads();
        } // h0 pass

        refresh_roles();
        // 3e. O = alpha * O + P' * V via FP16 WMMA + fd_i8x8_to_f16 (0x6400 magic) + wave-uniform skip-rescale!
        #pragma unroll
        for (int qh = 0; qh < G_Q; ++qh) {
            float al_r[8];
            bool need = false;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                al_r[l] = sh.alpha[qh][q_base + l];
                need |= (al_r[l] != 1.0f);
            }
            if (__any(need)) {
                #pragma unroll
                for (int ti = 0; ti < 4; ++ti)
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) o_acc[qh][ti][l] *= al_r[l];
            }
        }

        #pragma unroll
        for (int qbl = 0; qbl < 2; ++qbl) {
            halfx8_t vs8;
            __builtin_memcpy(&vs8, &sh.v_sc_t[(d0 >> 5) + qbl][lane_h * 8], 16);
            halfx8_t vf0, vf1;
            {
                const int d_col0 = d0 + (qbl * 2 + 0) * 16 + lane_i;
                uint2 raw0;
                __builtin_memcpy(&raw0, &sh.v_dim[fd_vdim_off(d_col0) + lane_h * 8], 8);
                vf0 = GLOBAL_Q8 ? prefill_unpack8(raw0.x, raw0.y) : fd_i8x8_to_f16(raw0.x, raw0.y);
                const int d_col1 = d0 + (qbl * 2 + 1) * 16 + lane_i;
                uint2 raw1;
                __builtin_memcpy(&raw1, &sh.v_dim[fd_vdim_off(d_col1) + lane_h * 8], 8);
                vf1 = GLOBAL_Q8 ? prefill_unpack8(raw1.x, raw1.y) : fd_i8x8_to_f16(raw1.x, raw1.y);
            }
            #pragma unroll
            for (int qh = 0; qh < G_Q; ++qh) {
                halfx8_t p8;
                __builtin_memcpy(&p8, &sh.p_sh[qh][lane_i][lane_h * 8], 16);
                const uint4 bits = __builtin_bit_cast(uint4, p8);
                if (!__any((bits.x | bits.y | bits.z | bits.w) != 0u)) continue; // All 16 x 16 weights are zero in FP16.
                const halfx8_t pq = p8 * vs8;
                o_acc[qh][qbl * 2 + 0] = wmma_f32_16x16x16_f16(pq, vf0, o_acc[qh][qbl * 2 + 0]);
                o_acc[qh][qbl * 2 + 1] = wmma_f32_16x16x16_f16(pq, vf1, o_acc[qh][qbl * 2 + 1]);
            }
        }
        __syncthreads();
    }

    // 4. Final normalization & coalesced store for all G_Q heads (undo kFdPvScale)
    #pragma unroll
    for (int qh = 0; qh < G_Q; ++qh) {
        const int hq = hq0 + qh;
        if (hq >= n_head_q) continue;
        float inv_s[8];
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float rs = sh.row_sum[qh][q_base + l];
            inv_s[l] = (rs > 0.0f) ? (kFdPvScaleInv / rs) : 0.0f;
        }
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int d_col = d0 + ti * 16 + lane_i;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int gm = q0 + q_base + l;
                if (gm < M) O[((size_t)gm * n_head_q + hq) * D + d_col] = o_acc[qh][ti][l] * inv_s[l];
            }
        }
    }
}

// ============================================================================
// Global D512 prefill over a packed key panel (K = V, Q8_0, no window)
//   k_flash_prefill_wmma unpacks, transposes and rotates every key tile again in each block and moves partial scores
//   and weights between its eight waves through LDS. Here k_d512_panel_pack does the key work once per launch, into
//   a scratch panel of up to 16K keys that the kernel reads as ready WMMA fragments, and
//     - each wave scores its own 16 keys over all 512 dims, so S never leaves registers;
//     - both products are transposed (S^T = K Q^T, O^T = V^T P^T): a lane holds one query row, so the softmax
//       reductions and the rescale of O stay inside a lane pair and P is already a WMMA fragment;
//     - 128 keys share two barriers.
//   Between panels O holds the unnormalised sums and state the softmax maximum and sum of each row. Every FP32 / FP16
//   operation keeps the rounding order of k_flash_prefill_wmma<512, true, 2, true>, so the output is bit-identical.
// ============================================================================
constexpr int kPanelRot  = 0;       // [2 halves of 64 rotated dims][4 fragments][32 lanes][8] FP16
constexpr int kPanelK    = 4096;    // [6 groups of 64 dims][2 Q8 blocks][32 lanes][16] int8
constexpr int kPanelV    = 10240;   // [8 groups of 64 dims][4 fragments][32 lanes][8] FP16
constexpr int kPanelSc   = 26624;   // [16 Q8 blocks][16 keys] FP16, scale * kFdPvScale
constexpr int kPanelTile = 27136;   // bytes per 16 keys of one KV head
constexpr int kPanelMaxKeys = 16384;
constexpr int kPanelMinKeys = 2048;

// Keeps the rounding order under -ffast-math (same order as k_flash_prefill_wmma).
__device__ __forceinline__ float fixed_mul(float a, float b) {
    #pragma clang fp reassociate(off) contract(off)
    return a * b;
}
__device__ __forceinline__ float fixed_add(float a, float b) {
    #pragma clang fp reassociate(off) contract(off)
    return a + b;
}

// __syncthreads() also waits for global loads in flight; the panel is read-only, so ordering LDS is enough.
__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

struct PanelPackShMem {
    alignas(16) int8_t v_tok[16][512 + 16];
    float v_sc[16][17];
    alignas(16) _Float16 krot[16][136];
};

// One block packs 512 keys: the span over which k_flash_prefill_wmma steps its RoPE recurrence before it reseeds.
__global__ __launch_bounds__(256) void k_d512_panel_pack(
    const int8_t * __restrict__ V_qs, const uint16_t * __restrict__ V_d, const float * __restrict__ k_norm_w,
    const float * __restrict__ rope_freqs, uint8_t * __restrict__ panel,
    int32_t cache_capacity, int32_t key0, int32_t n_keys, int32_t panel_tiles, float freq_base) {
    __shared__ PanelPackShMem sh;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, lane_i = lane & 15, lane_h = lane >> 4;
    const int rj = tid & 63, rtg = tid >> 6;
    const float theta_scale = powf(freq_base, -2.0f / 512.0f);
    const float ff = rope_freqs ? rope_freqs[rj] : 1.0f;
    const float r_freq = (ff > 0.0f && ff < 1e20f) ? (powf(theta_scale, (float)rj) / ff) : 0.0f;
    float r_ds, r_dc, r_ds16, r_dc16;
    sincosf(r_freq, &r_ds, &r_dc);
    sincosf(16.0f * r_freq, &r_ds16, &r_dc16);
    const float r_kwl = k_norm_w[rj], r_kwh = k_norm_w[256 + rj];
    const size_t head0 = (size_t)blockIdx.y * cache_capacity;
    const int blk0 = key0 + (int)blockIdx.x * 512;
    float r_c = 1.0f, r_s = 0.0f;
    for (int tile = 0; tile < 32; ++tile) {
        const int kp0 = blk0 + tile * 16;
        if (kp0 >= key0 + n_keys) break;
        const int cnt = min(16, key0 + n_keys - kp0);
        for (int i = 0; i < 2; ++i) {
            const int t = (tid >> 5) + i * 8;
            *(uint4 *)&sh.v_tok[t][lane * 16] = t < cnt ? ((const uint4 *)(V_qs + (head0 + kp0 + t) * 512))[lane]
                                                       : make_uint4(0, 0, 0, 0);
        }
        {
            const int t = tid >> 4, b = tid & 15;
            sh.v_sc[t][b] = t < cnt ? fp16_to_fp32(V_d[(head0 + kp0 + t) * 16 + b]) : 0.0f;
        }
        __syncthreads();
        if (tile == 0) sincosf((float)(kp0 + rtg * 4) * r_freq, &r_s, &r_c);
        float c = r_c, s = r_s;
        const int b_lo = rj >> 5;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = rtg * 4 + i;
            const float v_lo = (float)sh.v_tok[t][rj]       * sh.v_sc[t][b_lo]     * r_kwl;
            const float v_hi = (float)sh.v_tok[t][256 + rj] * sh.v_sc[t][8 + b_lo] * r_kwh;
            sh.krot[t][rj]      = (_Float16)(v_lo * c - v_hi * s);
            sh.krot[t][64 + rj] = (_Float16)(v_lo * s + v_hi * c);
            if (i < 3) {
                const float nc = c * r_dc - s * r_ds;
                const float ns = s * r_dc + c * r_ds;
                c = nc; s = ns;
            }
        }
        const float nrc = r_c * r_dc16 - r_s * r_ds16;
        const float nrs = r_s * r_dc16 + r_c * r_ds16;
        r_c = nrc; r_s = nrs;
        __syncthreads();
        uint8_t * out = panel + ((size_t)blockIdx.y * panel_tiles + (kp0 - key0) / 16) * kPanelTile;
        uint4 rot;   // FP16 fragments of the rotated dims
        __builtin_memcpy(&rot, &sh.krot[lane_i][wid * 16 + lane_h * 8], 16);
        *(uint4 *)(out + kPanelRot + wid * 512 + lane * 16) = rot;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {   // int8 K fragments of the other 384 dims
            const int blk = wid + r * 8;
            if (blk >= 12) break;
            const int dq = (blk < 6 ? 2 + blk : 4 + blk) * 32;
            uint2 a, b;
            __builtin_memcpy(&a, &sh.v_tok[lane_i][dq + lane_h * 8], 8);
            __builtin_memcpy(&b, &sh.v_tok[lane_i][dq + 16 + lane_h * 8], 8);
            *(uint4 *)(out + kPanelK + blk * 512 + lane * 16) = make_uint4(a.x, a.y, b.x, b.y);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {   // V by dim: lane_i is the dim, eight keys per FP16 fragment
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int d = wid * 64 + r * 32 + f * 16 + lane_i;
                halfx8_t h;
                #pragma unroll
                for (int k = 0; k < 8; ++k) h[k] = (_Float16)(float)sh.v_tok[lane_h * 8 + k][d];
                *(uint4 *)(out + kPanelV + (wid * 4 + r * 2 + f) * 512 + lane * 16) = __builtin_bit_cast(uint4, h);
            }
        }
        ((_Float16 *)(out + kPanelSc))[(tid & 15) * 16 + (tid >> 4)] =
            (_Float16)(sh.v_sc[tid >> 4][tid & 15] * kFdPvScale);
        __syncthreads();
    }
}

struct PanelShMem {   // [2]: the two heads of the block
    alignas(16) uint8_t  q_rot[2][8][32][16];
    alignas(16) uint8_t  q_i8[2][12][32][16];
    alignas(16) _Float16 p[2][8][32][8];
    float q_sc[2][12][16];
    alignas(16) float tmax[2][16][8];
    alignas(16) float tsum[2][16][8];
};
static_assert(sizeof(PanelShMem) <= 32 * 1024, "four blocks per WGP fit only with at most 32 KiB of LDS each");

// One block: two heads of one KV head x 16 positions. The VGPR budget of eight waves per SIMD keeps four blocks per WGP.
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8))) void k_flash_prefill_d512_panel(
    const float * __restrict__ Q, const uint8_t * __restrict__ panel, const float * __restrict__ k_norm_w,
    const int32_t * __restrict__ positions, float * __restrict__ O, float * __restrict__ state,
    int32_t M, int32_t n_head_q, int32_t n_head_kv, int32_t kv_max_pos,
    int32_t key0, int32_t key1, int32_t panel_tiles) {
    __shared__ PanelShMem sh;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, lane_i = lane & 15, lane_h = lane >> 4;
    const int hq0 = blockIdx.x * 2, q0 = blockIdx.y * 16;
    const int hkv = hq0 / (n_head_q / n_head_kv);
    const bool first = key0 == 0;

    int32_t q_pos_min = 0x7fffffff, q_pos_max = -1;
    bool all_q_valid = true;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int32_t qp = q0 + i < M ? positions[q0 + i] : -1;
        if (qp >= 0) { q_pos_min = min(q_pos_min, qp); q_pos_max = max(q_pos_max, qp); } else all_q_valid = false;
    }
    int32_t k_end = min(q_pos_max, key1 - 1);
    if (kv_max_pos >= 0) k_end = min(k_end, kv_max_pos);
    if (q_pos_max < 0 || k_end < key0) return;

    const int gm = q0 + lane_i;
    const bool row_ok = gm < M;
    const int32_t qp = row_ok ? positions[gm] : -1;
    const int d0 = wid * 64;
    float   m_row[2], s_row[2];
    floatx8_t o_acc[2][4];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const size_t row = (size_t)gm * n_head_q + hq0 + c;
        const float * qrow = Q + row * 512;
        const bool rot = wid == 0 || wid == 4;
        #pragma unroll
        for (int qbl = 0; qbl < 2; ++qbl) {
            float qv[2][8];
            #pragma unroll
            for (int sbb = 0; sbb < 2; ++sbb)
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int d = d0 + qbl * 32 + sbb * 16 + lane_h * 8 + k;
                    float v = row_ok ? qrow[d] : 0.0f;
                    if (!rot) v *= k_norm_w[d];
                    qv[sbb][k] = v;
                }
            if (rot) {
                #pragma unroll
                for (int sbb = 0; sbb < 2; ++sbb) {
                    halfx8_t h;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) h[k] = (_Float16)(qv[sbb][k] * kLog2E);
                    __builtin_memcpy(sh.q_rot[c][wid + qbl * 2 + sbb][lane], &h, 16);
                }
            } else {
                const int blk = (wid < 4 ? wid - 1 : wid - 2) * 2 + qbl;
                float amax = 0.0f;
                #pragma unroll
                for (int sbb = 0; sbb < 2; ++sbb)
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(qv[sbb][k]));
                amax = fmaxf(amax, shfl_xor_f32_16(amax));
                const float sc  = amax * (1.0f / 127.0f);
                const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                uint32_t w[4];
                #pragma unroll
                for (int sbb = 0; sbb < 2; ++sbb) {
                    int qi[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) qi[k] = max(-127, min(127, __float2int_rn(qv[sbb][k] * isc)));
                    w[sbb * 2]     = pack_i8x4(qi[0], qi[1], qi[2], qi[3]);
                    w[sbb * 2 + 1] = pack_i8x4(qi[4], qi[5], qi[6], qi[7]);
                }
                *(uint4 *)sh.q_i8[c][blk][lane] = make_uint4(w[0], w[1], w[2], w[3]);
                if (lane_h == 0) sh.q_sc[c][blk][lane_i] = sc * kLog2E * kFdPvScaleInv;
            }
        }
        const bool resume = !first && row_ok;
        m_row[c] = resume ? state[row * 2] : -1e30f;
        s_row[c] = resume ? state[row * 2 + 1] : 0.0f;
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (resume) __builtin_memcpy(&o_acc[c][ti], O + row * 512 + d0 + ti * 16 + lane_h * 8, 32);
            else o_acc[c][ti] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const uint8_t * base = panel + (size_t)hkv * panel_tiles * kPanelTile;
    // Group w of 64 dims: FP16 fragments (w = 0, 4) or two int8 blocks and their scales. Four uint4 either way.
    uint4 kg[8][4];
    auto load_k = [&](const uint8_t * t, int w) __attribute__((always_inline)) {
        if (w == 0 || w == 4) {
            #pragma unroll
            for (int f = 0; f < 4; ++f) kg[w][f] = *(const uint4 *)(t + kPanelRot + (w + f) * 512 + lane * 16);
        } else {
            const int g = (w < 4 ? w - 1 : w - 2) * 2;
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                kg[w][f]     = *(const uint4 *)(t + kPanelK + (g + f) * 512 + lane * 16);
                kg[w][2 + f] = *(const uint4 *)(t + kPanelSc + (w * 2 + f) * 32 + lane_h * 16);
            }
        }
    };
    uint4 vg[8][4], vsc[8][2];
    auto load_v = [&](const uint8_t * t, int i) __attribute__((always_inline)) {
        #pragma unroll
        for (int f = 0; f < 4; ++f) vg[i][f] = *(const uint4 *)(t + i * kPanelTile + kPanelV + (wid * 4 + f) * 512 + lane * 16);
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            vsc[i][f] = *(const uint4 *)(t + i * kPanelTile + kPanelSc + (wid * 2 + f) * 32 + lane_h * 16);
        }
    };
    load_k(base + (size_t)wid * kPanelTile, 0);
    lds_barrier();

    for (int32_t kb = key0; kb <= k_end; kb += 128) {
        const uint8_t * tb = base + (size_t)((kb - key0) / 16) * kPanelTile;
        const uint8_t * tk = tb + wid * kPanelTile;
        const int32_t kt = kb + wid * 16;
        // 1. S = Q K^T for the wave's own 16 keys. lane_i is the query row, element l is key lane_h * 8 + l.
        floatx8_t S[2];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < 7) load_k(tk, w + 1);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                floatx8_t part = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (w == 0 || w == 4) {
                    #pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        halfx8_t q;
                        __builtin_memcpy(&q, sh.q_rot[c][w + f][lane], 16);
                        part = wmma_f32_16x16x16_f16(__builtin_bit_cast(halfx8_t, kg[w][f]), q, part);
                    }
                } else {
                    const int g = (w < 4 ? w - 1 : w - 2) * 2;
                    #pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        const uint4 q = *(const uint4 *)sh.q_i8[c][g + f][lane];
                        const float qs = sh.q_sc[c][g + f][lane_i];
                        const uint4 k = kg[w][f];
                        const halfx8_t ks = __builtin_bit_cast(halfx8_t, kg[w][2 + f]);
                        int32x8_t idot = {0, 0, 0, 0, 0, 0, 0, 0};
                        idot = wmma_i32_16x16x16_iu8<true, true>(int32x2_t{(int)k.x, (int)k.y}, int32x2_t{(int)q.x, (int)q.y}, idot);
                        idot = wmma_i32_16x16x16_iu8<true, true>(int32x2_t{(int)k.z, (int)k.w}, int32x2_t{(int)q.z, (int)q.w}, idot);
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            const float t = fixed_mul((float)idot[l], qs);
                            part[l] = f == 0 ? fixed_mul(t, (float)ks[l]) : __builtin_fmaf(t, (float)ks[l], part[l]);
                        }
                    }
                }
                if (w == 0) S[c] = part;
                else {
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) S[c][l] = fixed_add(S[c][l], part[l]);
                }
            }
        }
        const bool full = all_q_valid && kt + 15 <= q_pos_min && kt + 15 <= k_end;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            if (!full) {
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int32_t kp = kt + lane_h * 8 + l;
                    S[c][l] = (kp <= qp && kp <= k_end) ? S[c][l] : -1e30f;
                }
            }
            float mx = S[c][0];
            #pragma unroll
            for (int l = 1; l < 8; ++l) mx = fmaxf(mx, S[c][l]);
            mx = fmaxf(mx, shfl_xor_f32_16(mx));
            if (lane_h == 0) sh.tmax[c][lane_i][wid] = mx;
        }
        const int n_t = min(8, (k_end - kb) / 16 + 1);
        load_v(tb, 0);
        lds_barrier();

        // 2. Online softmax. al[c][t] rescales what precedes tile t; it is 1 unless tile t raises a row's maximum.
        float al[2][8];
        uint32_t rescale = 0;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            float tm[8];
            __builtin_memcpy(tm, sh.tmax[c][lane_i], 32);
            float top = tm[0];
            #pragma unroll
            for (int t = 1; t < 8; ++t) top = fmaxf(top, tm[t]);
            float m = m_row[c];
            if (__any(top > m || m <= -1e29f)) {
                rescale |= 1u << c;
                float own = m;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float mn = fmaxf(m, tm[t]);
                    const float e = fast_exp2f(m - mn);
                    al[c][t] = m > -1e29f ? e : 0.0f;
                    m = mn;
                    if (t == wid) own = mn;
                }
                m_row[c] = m;
                m = own;
            }
            halfx8_t p;
            float pv[8];
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float x = S[c][l] - m;
                const float e = fast_exp2f(x);
                pv[l] = x > -32.0f ? e : 0.0f;
                p[l] = (_Float16)pv[l];
            }
            __builtin_memcpy(sh.p[c][wid][lane], &p, 16);
            float sum = fixed_add(fixed_add(fixed_add(pv[0], pv[1]), fixed_add(pv[2], pv[3])),
                                  fixed_add(fixed_add(pv[4], pv[5]), fixed_add(pv[6], pv[7])));
            sum = fixed_add(sum, shfl_xor_f32_16(sum));
            if (lane_h == 0) sh.tsum[c][lane_i][wid] = sum;
        }
        lds_barrier();
        // Loads are unconditional (the panel is padded to 128 keys): a skipped load would keep old fragments live.
        const uint8_t * tn = kb + 128 <= k_end ? tk + 8 * kPanelTile : tk;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            float ts[8];
            __builtin_memcpy(ts, sh.tsum[c][lane_i], 32);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if ((rescale >> c) & 1) s_row[c] = __builtin_fmaf(s_row[c], al[c][t], ts[t]);
                else s_row[c] = fixed_add(s_row[c], ts[t]);
            }
        }

        // 3. O^T += V^T P^T, 64 dims per wave. lane_i is the query row, element l is dim lane_h * 8 + l.
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < 7) load_v(tb, t + 1);
            else load_k(tn, 0);
            if (t >= n_t) continue;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                if (((rescale >> c) & 1) && __any(al[c][t] != 1.0f)) {
                    #pragma unroll
                    for (int ti = 0; ti < 4; ++ti)
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) o_acc[c][ti][l] *= al[c][t];
                }
            }
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                const halfx8_t v0 = __builtin_bit_cast(halfx8_t, vg[t][f * 2]), v1 = __builtin_bit_cast(halfx8_t, vg[t][f * 2 + 1]);
                const halfx8_t vs = __builtin_bit_cast(halfx8_t, vsc[t][f]);
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    halfx8_t p;
                    __builtin_memcpy(&p, sh.p[c][t][lane], 16);
                    const halfx8_t pq = p * vs;
                    o_acc[c][f * 2]     = wmma_f32_16x16x16_f16(v0, pq, o_acc[c][f * 2]);
                    o_acc[c][f * 2 + 1] = wmma_f32_16x16x16_f16(v1, pq, o_acc[c][f * 2 + 1]);
                }
            }
        }
    }

    if (!row_ok) return;
    const bool done = q_pos_max < key1 || (kv_max_pos >= 0 && kv_max_pos < key1);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const size_t row = (size_t)gm * n_head_q + hq0 + c;
        const float inv = done ? (s_row[c] > 0.0f ? kFdPvScaleInv / s_row[c] : 0.0f) : 1.0f;
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            floatx8_t o = o_acc[c][ti];
            #pragma unroll
            for (int l = 0; l < 8; ++l) o[l] *= inv;
            __builtin_memcpy(O + row * 512 + d0 + ti * 16 + lane_h * 8, &o, 32);
        }
        if (!done && tid < 16) { state[row * 2] = m_row[c]; state[row * 2 + 1] = s_row[c]; }
    }
}

// ============================================================================
// Wire-Compressed TP2 Spin AllReduce (BF16 for decode, vectorized Q8-32 for prefill)
// ============================================================================

// Vectorized 16-byte (uint4 = 8 BF16s) coalesced PCIe Spin AllReduce for decode!
__global__ void k_tp2_allreduce_bf16(
    float * data,
    uint16_t * my_host_slot,
    const uint16_t * peer_host_slot,
    int * my_sig_base,
    const int * peer_sig_base,
    int * my_err_word,
    int token,
    uint64_t timeout_ticks,
    int64_t n_elems) {
    const int blk  = blockIdx.x;
    const int nblk = gridDim.x;
    const int64_t n_vec = n_elems >> 3; // groups of 8 floats -> 16B uint4 of BF16s
    const int64_t v_chunk = (n_vec + nblk - 1) / nblk;
    const int64_t v_beg   = (int64_t)blk * v_chunk;
    const int64_t v_end   = (v_beg + v_chunk < n_vec) ? (v_beg + v_chunk) : n_vec;

    uint4 * my_v4         = (uint4 *)my_host_slot;
    const uint4 * peer_v4 = (const uint4 *)peer_host_slot;

    for (int64_t vi = v_beg + threadIdx.x; vi < v_end; vi += blockDim.x) {
        const int64_t base = vi << 3;
        const float4 f0 = ((const float4 *)data)[vi * 2 + 0];
        const float4 f1 = ((const float4 *)data)[vi * 2 + 1];
        const uint16_t b0 = fp32_to_bf16_rne(f0.x), b1 = fp32_to_bf16_rne(f0.y);
        const uint16_t b2 = fp32_to_bf16_rne(f0.z), b3 = fp32_to_bf16_rne(f0.w);
        const uint16_t b4 = fp32_to_bf16_rne(f1.x), b5 = fp32_to_bf16_rne(f1.y);
        const uint16_t b6 = fp32_to_bf16_rne(f1.z), b7 = fp32_to_bf16_rne(f1.w);
        uint4 pack;
        pack.x = (uint32_t)b0 | ((uint32_t)b1 << 16);
        pack.y = (uint32_t)b2 | ((uint32_t)b3 << 16);
        pack.z = (uint32_t)b4 | ((uint32_t)b5 << 16);
        pack.w = (uint32_t)b6 | ((uint32_t)b7 << 16);
        my_v4[vi] = pack; // single 16-byte coalesced PCIe write!
        ((float4 *)data)[vi * 2 + 0] = make_float4(bf16_to_fp32(b0), bf16_to_fp32(b1), bf16_to_fp32(b2), bf16_to_fp32(b3));
        ((float4 *)data)[vi * 2 + 1] = make_float4(bf16_to_fp32(b4), bf16_to_fp32(b5), bf16_to_fp32(b6), bf16_to_fp32(b7));
        (void)base;
    }
    if (blk == nblk - 1) {
        for (int64_t i = (n_vec << 3) + threadIdx.x; i < n_elems; i += blockDim.x) {
            const uint16_t b = fp32_to_bf16_rne(data[i]);
            my_host_slot[i] = b;
            data[i] = bf16_to_fp32(b);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(&my_sig_base[blk], token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        uint64_t t0 = 0;
        uint32_t spin = 0;
        while (__hip_atomic_load(&peer_sig_base[blk], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != token) {
            __builtin_amdgcn_s_sleep(2);
            if (timeout_ticks != 0 && ((++spin) & 1023u) == 0u) {
                const uint64_t now = wall_clock64();
                if (t0 == 0) t0 = now;
                else if (now - t0 > timeout_ticks) {
                    __hip_atomic_store(my_err_word, token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    __threadfence_system();
                    break;
                }
            }
        }
    }
    __syncthreads();

    for (int64_t vi = v_beg + threadIdx.x; vi < v_end; vi += blockDim.x) {
        const uint4 p = peer_v4[vi]; // single 16-byte coalesced PCIe read!
        float4 d0 = ((float4 *)data)[vi * 2 + 0];
        float4 d1 = ((float4 *)data)[vi * 2 + 1];
        d0.x += bf16_to_fp32((uint16_t)(p.x & 0xFFFFu));
        d0.y += bf16_to_fp32((uint16_t)(p.x >> 16));
        d0.z += bf16_to_fp32((uint16_t)(p.y & 0xFFFFu));
        d0.w += bf16_to_fp32((uint16_t)(p.y >> 16));
        d1.x += bf16_to_fp32((uint16_t)(p.z & 0xFFFFu));
        d1.y += bf16_to_fp32((uint16_t)(p.z >> 16));
        d1.z += bf16_to_fp32((uint16_t)(p.w & 0xFFFFu));
        d1.w += bf16_to_fp32((uint16_t)(p.w >> 16));
        ((float4 *)data)[vi * 2 + 0] = d0;
        ((float4 *)data)[vi * 2 + 1] = d1;
    }
    if (blk == nblk - 1) {
        for (int64_t i = (n_vec << 3) + threadIdx.x; i < n_elems; i += blockDim.x) {
            data[i] += bf16_to_fp32(peer_host_slot[i]);
        }
    }
}

// HIP-Graph-safe BF16 Spin AllReduce: computes token & ring slot dynamically on device!
__global__ void k_tp2_allreduce_bf16_graph(
    float * data,
    float * my_ring_base,
    const float * peer_ring_base,
    size_t slot_elems,
    int * sig_base_all,
    int rank,
    int * my_err_word,
    const int * token_base_dev,
    int call_offset,
    uint64_t timeout_ticks,
    int64_t n_elems) {
    const int token = (*token_base_dev) + call_offset;
    const int slot  = token % TP2AllReduceRing::kSlots;
    const int peer  = 1 - rank;
    uint16_t * my_host_slot         = (uint16_t *)(my_ring_base + (size_t)slot * slot_elems);
    const uint16_t * peer_host_slot = (const uint16_t *)(peer_ring_base + (size_t)slot * slot_elems);
    int * my_sig_base               = sig_base_all + ((size_t)slot * 2 + rank) * TP2AllReduceRing::kMaxBlocks;
    const int * peer_sig_base       = sig_base_all + ((size_t)slot * 2 + peer) * TP2AllReduceRing::kMaxBlocks;

    const int blk  = blockIdx.x;
    const int nblk = gridDim.x;
    const int64_t n_vec   = n_elems >> 3;
    const int64_t v_chunk = (n_vec + nblk - 1) / nblk;
    const int64_t v_beg   = (int64_t)blk * v_chunk;
    const int64_t v_end   = (v_beg + v_chunk < n_vec) ? (v_beg + v_chunk) : n_vec;

    uint4 * my_v4         = (uint4 *)my_host_slot;
    const uint4 * peer_v4 = (const uint4 *)peer_host_slot;

    for (int64_t vi = v_beg + threadIdx.x; vi < v_end; vi += blockDim.x) {
        const float4 f0 = ((const float4 *)data)[vi * 2 + 0];
        const float4 f1 = ((const float4 *)data)[vi * 2 + 1];
        const uint16_t b0 = fp32_to_bf16_rne(f0.x), b1 = fp32_to_bf16_rne(f0.y);
        const uint16_t b2 = fp32_to_bf16_rne(f0.z), b3 = fp32_to_bf16_rne(f0.w);
        const uint16_t b4 = fp32_to_bf16_rne(f1.x), b5 = fp32_to_bf16_rne(f1.y);
        const uint16_t b6 = fp32_to_bf16_rne(f1.z), b7 = fp32_to_bf16_rne(f1.w);
        uint4 pack;
        pack.x = (uint32_t)b0 | ((uint32_t)b1 << 16);
        pack.y = (uint32_t)b2 | ((uint32_t)b3 << 16);
        pack.z = (uint32_t)b4 | ((uint32_t)b5 << 16);
        pack.w = (uint32_t)b6 | ((uint32_t)b7 << 16);
        my_v4[vi] = pack;
        ((float4 *)data)[vi * 2 + 0] = make_float4(bf16_to_fp32(b0), bf16_to_fp32(b1), bf16_to_fp32(b2), bf16_to_fp32(b3));
        ((float4 *)data)[vi * 2 + 1] = make_float4(bf16_to_fp32(b4), bf16_to_fp32(b5), bf16_to_fp32(b6), bf16_to_fp32(b7));
    }
    if (blk == nblk - 1) {
        for (int64_t i = (n_vec << 3) + threadIdx.x; i < n_elems; i += blockDim.x) {
            const uint16_t b = fp32_to_bf16_rne(data[i]);
            my_host_slot[i] = b;
            data[i] = bf16_to_fp32(b);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(&my_sig_base[blk], token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        uint64_t t0 = 0;
        uint32_t spin = 0;
        while (__hip_atomic_load(&peer_sig_base[blk], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != token) {
            __builtin_amdgcn_s_sleep(2);
            if (timeout_ticks != 0 && ((++spin) & 1023u) == 0u) {
                const uint64_t now = wall_clock64();
                if (t0 == 0) t0 = now;
                else if (now - t0 > timeout_ticks) {
                    __hip_atomic_store(my_err_word, token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    __threadfence_system();
                    break;
                }
            }
        }
    }
    __syncthreads();

    for (int64_t vi = v_beg + threadIdx.x; vi < v_end; vi += blockDim.x) {
        const uint4 p = peer_v4[vi];
        float4 d0 = ((float4 *)data)[vi * 2 + 0];
        float4 d1 = ((float4 *)data)[vi * 2 + 1];
        d0.x += bf16_to_fp32((uint16_t)(p.x & 0xFFFFu));
        d0.y += bf16_to_fp32((uint16_t)(p.x >> 16));
        d0.z += bf16_to_fp32((uint16_t)(p.y & 0xFFFFu));
        d0.w += bf16_to_fp32((uint16_t)(p.y >> 16));
        d1.x += bf16_to_fp32((uint16_t)(p.z & 0xFFFFu));
        d1.y += bf16_to_fp32((uint16_t)(p.z >> 16));
        d1.z += bf16_to_fp32((uint16_t)(p.w & 0xFFFFu));
        d1.w += bf16_to_fp32((uint16_t)(p.w >> 16));
        ((float4 *)data)[vi * 2 + 0] = d0;
        ((float4 *)data)[vi * 2 + 1] = d1;
    }
    if (blk == nblk - 1) {
        for (int64_t i = (n_vec << 3) + threadIdx.x; i < n_elems; i += blockDim.x) {
            data[i] += bf16_to_fp32(peer_host_slot[i]);
        }
    }
}

// Full-Duplex Pipelined, Zero-LDS, 128B-coalesced Q8-32 Spin AllReduce for prefill (1.0625 B/val with FP16 scales)!
// Splits each block's work into P=8 slices and pipelines: write(s) + signal -> wait(s-1) + read(s-1),
// so PCIe TX and RX run simultaneously across X870E PCIe 4.0 x4 full-duplex lanes!
__global__ void k_tp2_allreduce_q8(
    float * data,
    uint8_t * my_host_slot,
    const uint8_t * peer_host_slot,
    int * my_sig_base,
    const int * peer_sig_base,
    int * my_err_word,
    int token,
    uint64_t timeout_ticks,
    int64_t n_elems) {
    constexpr int kPipe = 2;
    const int64_t n_blk128   = n_elems >> 7; // n_elems / 128 (exact for n_embd=5376)
    const int64_t n_blk32    = n_blk128 << 2;
    const size_t  scales_bytes = (((size_t)n_blk32 * sizeof(uint16_t)) + 127ull) & ~127ull;

    uint16_t * my_sc          = (uint16_t *)my_host_slot;
    uint32_t * my_qs32        = (uint32_t *)(my_host_slot + scales_bytes);
    const uint16_t * peer_sc  = (const uint16_t *)peer_host_slot;
    const uint32_t * peer_qs32 = (const uint32_t *)(peer_host_slot + scales_bytes);

    float4 * data4 = (float4 *)data;

    const int tid  = threadIdx.x; // 0..255 (8 waves)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int sub  = lane >> 3;   // 0..3 (which Q8-32 block inside the 128 floats)
    const int blk  = blockIdx.x;
    const int nblk = gridDim.x;

    const int64_t chunk = (n_blk128 + nblk - 1) / nblk;
    const int64_t b_beg = (int64_t)blk * chunk;
    const int64_t b_end = (b_beg + chunk < n_blk128) ? (b_beg + chunk) : n_blk128;
    const int64_t blk_cnt = (b_end > b_beg) ? (b_end - b_beg) : 0;
    const int64_t slice_len = (blk_cnt + kPipe - 1) / kPipe;
    const int tok_base = token * 16;

    auto write_slice = [&](int s) __attribute__((always_inline)) {
        const int64_t sb = b_beg + (int64_t)s * slice_len;
        const int64_t se = (sb + slice_len < b_end) ? (sb + slice_len) : b_end;
        for (int64_t b = sb + wid; b < se; b += 8) {
            const float4 f = data4[b * 32 + lane];
            float am = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
            am = fmaxf(am, shfl_xor_f32_1(am));
            am = fmaxf(am, shfl_xor_f32_2(am));
            am = fmaxf(am, shfl_xor_f32_4(am));
            const uint16_t sc_h = fp32_to_fp16(am * (1.0f / 127.0f));
            const float sc      = fp16_to_fp32(sc_h);
            const float isc     = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const int q0 = max(-127, min(127, __float2int_rn(f.x * isc)));
            const int q1 = max(-127, min(127, __float2int_rn(f.y * isc)));
            const int q2 = max(-127, min(127, __float2int_rn(f.z * isc)));
            const int q3 = max(-127, min(127, __float2int_rn(f.w * isc)));
            my_qs32[b * 32 + lane] = pack_i8x4(q0, q1, q2, q3);
            if ((lane & 7) == 0) my_sc[b * 4 + sub] = sc_h;
            data4[b * 32 + lane] = make_float4((float)q0 * sc, (float)q1 * sc, (float)q2 * sc, (float)q3 * sc);
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            __hip_atomic_store(&my_sig_base[blk], tok_base + s + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    };

    auto wait_and_read_slice = [&](int s) __attribute__((always_inline)) {
        const int need = tok_base + s + 1;
        if (tid == 0) {
            uint64_t t0 = 0;
            uint32_t spin = 0;
            while (true) {
                const int v = __hip_atomic_load(&peer_sig_base[blk], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (v >= need && v <= tok_base + kPipe) break;
                __builtin_amdgcn_s_sleep(2);
                if (timeout_ticks != 0 && ((++spin) & 1023u) == 0u) {
                    const uint64_t now = wall_clock64();
                    if (t0 == 0) t0 = now;
                    else if (now - t0 > timeout_ticks) {
                        __hip_atomic_store(my_err_word, token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                        __threadfence_system();
                        break;
                    }
                }
            }
        }
        __syncthreads();
        const int64_t sb = b_beg + (int64_t)s * slice_len;
        const int64_t se = (sb + slice_len < b_end) ? (sb + slice_len) : b_end;
        for (int64_t b = sb + wid; b < se; b += 8) {
            const uint32_t p4 = peer_qs32[b * 32 + lane];
            const float psc   = fp16_to_fp32(peer_sc[b * 4 + sub]);
            float4 d = data4[b * 32 + lane];
            d.x += (float)(int8_t)( p4        & 0xFFu) * psc;
            d.y += (float)(int8_t)((p4 >>  8) & 0xFFu) * psc;
            d.z += (float)(int8_t)((p4 >> 16) & 0xFFu) * psc;
            d.w += (float)(int8_t)((p4 >> 24) & 0xFFu) * psc;
            data4[b * 32 + lane] = d;
        }
    };

    // Full-duplex pipeline: always publish slice s before consuming peer's slice s-1 (deadlock-free!)
    for (int s = 0; s < kPipe; ++s) {
        write_slice(s);
        if (s > 0) wait_and_read_slice(s - 1);
    }
    wait_and_read_slice(kPipe - 1);
}

} // namespace

void launch_quantize_q8_1(hipStream_t stream, const float * X, block_q8_1 * Y, int32_t M, int32_t K) {
    const int nb = K >> 5;
    if (M <= 0 || nb <= 0) return;
    constexpr int kWarps = 8;
    k_quantize_q8_1<<<dim3((nb + kWarps - 1) / kWarps, M), dim3(kWarps * 32), 0, stream>>>(X, Y, M, K);
}

void launch_rms_norm_q8_1(
    hipStream_t stream, const float * x, const float * w,
    block_q8_1 * q8_out, float * fp32_out, int32_t M, int32_t dim, float eps) {
    if (M <= 0) return;
    k_rms_norm_q8_1<<<dim3(M), dim3(256), 0, stream>>>(x, w, q8_out, fp32_out, M, dim, eps);
}

void launch_geglu_q8_1(hipStream_t stream, const float * gate, const float * up, block_q8_1 * q8_out, int32_t M, int32_t dim) {
    const int nb = dim >> 5;
    if (M <= 0 || nb <= 0) return;
    constexpr int kWarps = 8;
    k_geglu_q8_1<<<dim3((nb + kWarps - 1) / kWarps, M), dim3(kWarps * 32), 0, stream>>>(gate, up, q8_out, M, dim);
}

void launch_quantize_q8_soa_tiled(hipStream_t stream, const float * X, void * q8_soa, int32_t M, int32_t K) {
    const int nb = K >> 5;
    if (M <= 0 || nb <= 0) return;
    int8_t * qs = nullptr; float * d = nullptr;
    g4_q8_soa_ptrs(q8_soa, M, K, qs, d);
    k_quantize_q8_soa_tiled<<<dim3((nb + 7) / 8, M), dim3(256), 0, stream>>>(X, qs, d, M, K);
}

void launch_rms_norm_q8_soa_tiled(
    hipStream_t stream, const float * x, const float * w,
    void * q8_soa, int32_t M, int32_t dim, float eps) {
    if (M <= 0 || dim <= 0 || (dim & 31) != 0) return;
    int8_t * qs = nullptr; float * d = nullptr;
    g4_q8_soa_ptrs(q8_soa, M, dim, qs, d);
    k_rms_norm_q8_soa_tiled<<<dim3(M), dim3(256), 0, stream>>>(x, w, qs, d, M, dim, eps);
}

void launch_geglu_q8_soa_tiled(
    hipStream_t stream, const float * gate, const float * up,
    void * q8_soa, int32_t M, int32_t dim) {
    const int nb = dim >> 5;
    if (M <= 0 || nb <= 0) return;
    int8_t * qs = nullptr; float * d = nullptr;
    g4_q8_soa_ptrs(q8_soa, M, dim, qs, d);
    k_geglu_q8_soa_tiled<<<dim3((nb + 7) / 8, M), dim3(256), 0, stream>>>(gate, up, qs, d, M, dim);
}

void launch_fp32_to_f16(hipStream_t stream, const float * X, uint16_t * Y_f16, int64_t n_elems) {
    if (n_elems <= 0) return;
    const int64_t n4 = (n_elems + 3) >> 2;
    k_fp32_to_f16<<<dim3((uint32_t)((n4 + 255) / 256)), dim3(256), 0, stream>>>(X, (_Float16 *)Y_f16, n_elems);
}

void launch_fp32_to_f16_tiled(hipStream_t stream, const float * X, uint16_t * Y_f16, int32_t M, int32_t K) {
    if (M <= 0 || K <= 0 || (K & 31) != 0) return;
    const int nb = K >> 5;
    k_fp32_to_f16_tiled<<<dim3((nb + 7) / 8, M), dim3(256), 0, stream>>>(X, (_Float16 *)Y_f16, M, K);
}

void launch_rms_norm_f16(
    hipStream_t stream, const float * x, const float * w,
    uint16_t * f16_out, float * fp32_out, int32_t M, int32_t dim, float eps, bool out_tiled) {
    if (M <= 0) return;
    k_rms_norm_f16<<<dim3(M), dim3(256), 0, stream>>>(x, w, (_Float16 *)f16_out, fp32_out, M, dim, eps, out_tiled && (dim % 32 == 0));
}

void launch_geglu_f16(
    hipStream_t stream, const float * gate, const float * up,
    uint16_t * f16_out, int64_t n_elems) {
    if (n_elems <= 0) return;
    const int64_t n4 = (n_elems + 3) >> 2;
    k_geglu_f16<<<dim3((uint32_t)((n4 + 255) / 256)), dim3(256), 0, stream>>>(gate, up, (_Float16 *)f16_out, n_elems);
}

void launch_geglu_f16_tiled(
    hipStream_t stream, const float * gate, const float * up,
    uint16_t * f16_out, int32_t M, int32_t dim) {
    if (M <= 0 || dim <= 0 || (dim & 31) != 0) return;
    const int nb = dim >> 5;
    k_geglu_f16_tiled<<<dim3((nb + 7) / 8, M), dim3(256), 0, stream>>>(gate, up, (_Float16 *)f16_out, M, dim);
}

void launch_fp32_to_fp8_rows(
    hipStream_t stream, const float * X, uint8_t * Y_fp8, float * Y_sc, int32_t M, int32_t dim) {
    if (M <= 0 || dim <= 0) return;
    k_fp32_to_fp8_rows<<<dim3(M), dim3(256), 0, stream>>>(X, Y_fp8, Y_sc, M, dim);
}

void launch_rms_norm_fp8(
    hipStream_t stream, const float * x, const float * w,
    uint8_t * fp8_out, float * fp8_sc, int32_t M, int32_t dim, float eps) {
    if (M <= 0 || dim <= 0) return;
    k_rms_norm_fp8<<<dim3(M), dim3(256), 0, stream>>>(x, w, fp8_out, fp8_sc, M, dim, eps);
}

void launch_geglu_fp8(
    hipStream_t stream, float * gate_inout, const float * up,
    uint8_t * fp8_out, float * fp8_sc, int32_t M, int32_t dim) {
    if (M <= 0 || dim <= 0) return;
    k_geglu_fp8<<<dim3(M), dim3(256), 0, stream>>>(gate_inout, up, fp8_out, fp8_sc, M, dim);
}

void launch_qnorm_rope_neox_fast(
    hipStream_t stream, float * q, const float * q_norm_w, const float * rope_freqs,
    const int32_t * positions_dev, int32_t M, int32_t n_heads, int32_t head_dim,
    float eps, float freq_base) {
    const int total = M * n_heads;
    if (total <= 0) return;
    constexpr int kWarps = 4;
    const dim3 grid((total + kWarps - 1) / kWarps);
    const dim3 block(kWarps * 32);
    if (head_dim == 512) {
        k_qnorm_rope_neox_wave32<512><<<grid, block, 0, stream>>>(q, q_norm_w, rope_freqs, positions_dev, M, n_heads, eps, freq_base);
    } else if (head_dim == 256) {
        k_qnorm_rope_neox_wave32<256><<<grid, block, 0, stream>>>(q, q_norm_w, rope_freqs, positions_dev, M, n_heads, eps, freq_base);
    }
}

void launch_kv_norm_rope_store_q8_fast(
    hipStream_t stream, const float * k_src, const float * v_src,
    const float * k_norm_w, const float * rope_freqs, const int32_t * positions_dev,
    int8_t * k_qs, uint16_t * k_d, int8_t * v_qs, uint16_t * v_d, int32_t M, int32_t n_kv_heads,
    int32_t head_dim, int32_t cache_capacity, bool is_swa_ring, bool single_v_k_eq_v,
    float eps, float freq_base) {
    const int total = M * n_kv_heads;
    if (total <= 0) return;
    constexpr int kWarps = 4;
    const dim3 grid((total + kWarps - 1) / kWarps);
    const dim3 block(kWarps * 32);
    if (head_dim == 512) {
        k_kv_norm_rope_store_q8_wave32<512><<<grid, block, 0, stream>>>(
            k_src, v_src, k_norm_w, rope_freqs, positions_dev, k_qs, k_d, v_qs, v_d,
            M, n_kv_heads, cache_capacity, is_swa_ring, single_v_k_eq_v, eps, freq_base);
    } else if (head_dim == 256) {
        k_kv_norm_rope_store_q8_wave32<256><<<grid, block, 0, stream>>>(
            k_src, v_src, k_norm_w, rope_freqs, positions_dev, k_qs, k_d, v_qs, v_d,
            M, n_kv_heads, cache_capacity, is_swa_ring, single_v_k_eq_v, eps, freq_base);
    }
}

// v2: all inputs loaded up front into registers (NPT elements per thread, compile-time indices -> no
// scratch), two block reductions, Q8_1 quantization straight from registers: thread t holds elements
// t + 256*j, so for each j wave w holds the contiguous 32-element block j*8 + w.
template <int NPT>
__global__ __launch_bounds__(256) void k_post_norm_add_pre_norm_q8_1_v2(
    float * __restrict__ x,
    const float * __restrict__ proj,
    const float * __restrict__ post_w,
    const float * __restrict__ scale_dev,
    const float * __restrict__ next_pre_w,
    block_q8_1 * __restrict__ next_q8_out,
    float * __restrict__ next_fp32_out,
    _Float16 * __restrict__ next_f16_out,
    uint8_t * __restrict__ next_fp8_out,
    float * __restrict__ next_fp8_sc,
    int32_t dim,
    float eps,
    bool f16_tiled,
    int8_t * __restrict__ next_q8_qs,
    float * __restrict__ next_q8_d) {
    __shared__ float smem[32];
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    float * xr = x + (size_t)m * dim;
    const float * pr = proj + (size_t)m * dim;

    float pv[NPT], xv[NPT], pw[NPT], nw[NPT];
    #pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = tid + j * 256;
        const bool ok = i < dim;
        pv[j] = ok ? pr[i] : 0.0f;
        xv[j] = ok ? xr[i] : 0.0f;
        pw[j] = ok ? post_w[i] : 0.0f;
        nw[j] = (ok && next_pre_w) ? next_pre_w[i] : 1.0f;
    }
    const float layer_scale = scale_dev ? scale_dev[0] : 1.0f;

    float ss_p = 0.0f;
    #pragma unroll
    for (int j = 0; j < NPT; ++j) ss_p += pv[j] * pv[j];
    const float inv_p = rsqrtf(block_reduce_sum(ss_p, smem) / (float)dim + eps);

    float ss_x = 0.0f;
    #pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = tid + j * 256;
        const float nx = (xv[j] + pv[j] * inv_p * pw[j]) * layer_scale;
        xv[j] = nx;
        if (i < dim) xr[i] = nx;
        ss_x += nx * nx;
    }
    if (!next_q8_out && !next_q8_qs && !next_fp32_out && !next_f16_out && !next_fp8_out) return;
    __syncthreads(); // smem reuse by the second reduction
    const float inv_x = rsqrtf(block_reduce_sum(ss_x, smem) / (float)dim + eps);

    if (next_fp8_out) {
        uint8_t * y8 = next_fp8_out + (size_t)m * dim;
        float * yf   = next_fp32_out ? (next_fp32_out + (size_t)m * dim) : nullptr;
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < NPT; ++j) {
            const int i = tid + j * 256;
            const float v = (i < dim) ? (xv[j] * inv_x * nw[j]) : 0.0f;
            xv[j] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        __syncthreads();
        const float sc  = fmaxf(block_reduce_max(amax, smem) * (1.0f / 240.0f), 1e-12f);
        const float isc = 1.0f / sc;
        if (tid == 0 && next_fp8_sc) next_fp8_sc[m] = sc;
        #pragma unroll
        for (int j = 0; j < NPT; ++j) {
            const int i = tid + j * 256;
            if (i < dim) {
                if (yf) yf[i] = xv[j];
                y8[i] = (uint8_t)(cvt_pk_fp8_f32(xv[j] * isc, 0.0f, 0u, false) & 0xFFu);
            }
        }
        return;
    }

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int nb   = dim >> 5;
    block_q8_1 * yq = next_q8_out ? (next_q8_out + (size_t)m * nb) : nullptr;
    float * yf = next_fp32_out ? (next_fp32_out + (size_t)m * dim) : nullptr;
    _Float16 * yh = next_f16_out ? (next_f16_out + (size_t)m * dim) : nullptr;
    const size_t tile_base = (next_f16_out && f16_tiled)
        ? ((((size_t)(m >> 7) * (size_t)nb) << 12) + ((size_t)(m & 127) << 5) + (size_t)lane) : 0;
    const size_t q8_tile_blk = next_q8_qs ? ((size_t)(m >> 7) * (size_t)nb) : 0;
    const int q8_r = m & 127;
    #pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int b = j * 8 + wid;          // wave-uniform
        if (b >= nb) continue;
        const float v = xv[j] * inv_x * nw[j];
        if (yf) yf[tid + j * 256] = v;
        if (yh) {
            const _Float16 hv = clamp_f32_to_f16(v);
            if (f16_tiled) next_f16_out[tile_base + ((size_t)b << 12)] = hv;
            else yh[tid + j * 256] = hv;
        }
        if (next_q8_qs) {
            const size_t blk = q8_tile_blk + (size_t)b;
            wave32_store_q8_soa(v, next_q8_qs + (blk << 12) + ((size_t)q8_r << 5), next_q8_d + (blk << 7) + q8_r);
        } else if (yq) {
            wave32_store_q8_1(v, yq[b]);
        }
    }
}

// Fused TP2 BF16 AllReduce + post-norm/residual/pre-norm (decode, M <= kMaxBlocks rows, one block per
// row). Same numerics as k_tp2_allreduce_bf16 + v2 post-norm: each rank's partial is rounded to BF16,
// published to its host slot, and the sum is own_bf16 + peer_bf16. Saves one launch, one global
// write/read of proj, and the 1-block serialization of the separate AR kernel.
template <int NPT>
__global__ __launch_bounds__(256) void k_tp2_ar_post_norm_q8_1(
    float * __restrict__ x,
    const float * __restrict__ proj,
    const float * __restrict__ post_w,
    const float * __restrict__ scale_dev,
    const float * __restrict__ next_pre_w,
    block_q8_1 * __restrict__ next_q8_out,
    float * __restrict__ next_fp32_out,
    int32_t dim,
    float eps,
    uint16_t * my_host_slot,
    const uint16_t * peer_host_slot,
    int * my_sig_base,
    const int * peer_sig_base,
    int * my_err_word,
    int token,
    uint64_t timeout_ticks,
    // HIP-graph mode (token_base_dev != nullptr): token = *token_base_dev + call_offset and the ring slot /
    // signal rows are derived on device exactly like the host's next_token_and_slot(); arithmetic is unchanged.
    float * my_ring_base, const float * peer_ring_base, size_t slot_elems, int * sig_base_all, int rank,
    const int * token_base_dev, int call_offset) {
    if (token_base_dev) {
        token = *token_base_dev + call_offset;
        const int slot = token % TP2AllReduceRing::kSlots;
        my_host_slot   = (uint16_t *)(my_ring_base + (size_t)slot * slot_elems);
        peer_host_slot = (const uint16_t *)(peer_ring_base + (size_t)slot * slot_elems);
        my_sig_base    = sig_base_all + ((size_t)slot * 2 + rank) * TP2AllReduceRing::kMaxBlocks;
        peer_sig_base  = sig_base_all + ((size_t)slot * 2 + (1 - rank)) * TP2AllReduceRing::kMaxBlocks;
    }
    __shared__ float smem[32];
    __shared__ float s_sum[256 * NPT];
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    float * xr = x + (size_t)m * dim;
    const float * pr = proj + (size_t)m * dim;
    // 16-byte (8 x BF16) wire packets, as in k_tp2_allreduce_bf16: small PCIe transactions are slow
    uint4 * my_row         = (uint4 *)(my_host_slot + (size_t)m * dim);
    const uint4 * peer_row = (const uint4 *)(peer_host_slot + (size_t)m * dim);
    const int n_vec = dim >> 3;

    for (int vi = tid; vi < n_vec; vi += 256) {
        const float4 f0 = ((const float4 *)pr)[vi * 2 + 0];
        const float4 f1 = ((const float4 *)pr)[vi * 2 + 1];
        const uint16_t b0 = fp32_to_bf16_rne(f0.x), b1 = fp32_to_bf16_rne(f0.y);
        const uint16_t b2 = fp32_to_bf16_rne(f0.z), b3 = fp32_to_bf16_rne(f0.w);
        const uint16_t b4 = fp32_to_bf16_rne(f1.x), b5 = fp32_to_bf16_rne(f1.y);
        const uint16_t b6 = fp32_to_bf16_rne(f1.z), b7 = fp32_to_bf16_rne(f1.w);
        uint4 pack;
        pack.x = (uint32_t)b0 | ((uint32_t)b1 << 16);
        pack.y = (uint32_t)b2 | ((uint32_t)b3 << 16);
        pack.z = (uint32_t)b4 | ((uint32_t)b5 << 16);
        pack.w = (uint32_t)b6 | ((uint32_t)b7 << 16);
        my_row[vi] = pack;
        float * d = &s_sum[vi * 8];
        d[0] = bf16_to_fp32(b0); d[1] = bf16_to_fp32(b1); d[2] = bf16_to_fp32(b2); d[3] = bf16_to_fp32(b3);
        d[4] = bf16_to_fp32(b4); d[5] = bf16_to_fp32(b5); d[6] = bf16_to_fp32(b6); d[7] = bf16_to_fp32(b7);
    }
    // independent loads issued while the peer catches up
    float xv[NPT], pw[NPT], nw[NPT];
    #pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = tid + j * 256;
        const bool ok = i < dim;
        xv[j] = ok ? xr[i] : 0.0f;
        pw[j] = ok ? post_w[i] : 0.0f;
        nw[j] = (ok && next_pre_w) ? next_pre_w[i] : 1.0f;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(&my_sig_base[m], token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        uint64_t t0 = 0;
        uint32_t spin = 0;
        while (__hip_atomic_load(&peer_sig_base[m], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != token) {
            __builtin_amdgcn_s_sleep(2);
            if (timeout_ticks != 0 && ((++spin) & 1023u) == 0u) {
                const uint64_t now = wall_clock64();
                if (t0 == 0) t0 = now;
                else if (now - t0 > timeout_ticks) {
                    __hip_atomic_store(my_err_word, token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    __threadfence_system();
                    break;
                }
            }
        }
    }
    __syncthreads();
    for (int vi = tid; vi < n_vec; vi += 256) {
        const uint4 p = peer_row[vi];
        float * d = &s_sum[vi * 8];
        d[0] += bf16_to_fp32((uint16_t)(p.x & 0xFFFFu)); d[1] += bf16_to_fp32((uint16_t)(p.x >> 16));
        d[2] += bf16_to_fp32((uint16_t)(p.y & 0xFFFFu)); d[3] += bf16_to_fp32((uint16_t)(p.y >> 16));
        d[4] += bf16_to_fp32((uint16_t)(p.z & 0xFFFFu)); d[5] += bf16_to_fp32((uint16_t)(p.z >> 16));
        d[6] += bf16_to_fp32((uint16_t)(p.w & 0xFFFFu)); d[7] += bf16_to_fp32((uint16_t)(p.w >> 16));
    }
    __syncthreads();
    float pv[NPT];
    #pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = tid + j * 256;
        pv[j] = (i < dim) ? s_sum[i] : 0.0f;
    }

    const float layer_scale = scale_dev ? scale_dev[0] : 1.0f;
    float ss_p = 0.0f;
    #pragma unroll
    for (int j = 0; j < NPT; ++j) ss_p += pv[j] * pv[j];
    const float inv_p = rsqrtf(block_reduce_sum(ss_p, smem) / (float)dim + eps);

    float ss_x = 0.0f;
    #pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = tid + j * 256;
        const float nx = (xv[j] + pv[j] * inv_p * pw[j]) * layer_scale;
        xv[j] = nx;
        if (i < dim) xr[i] = nx;
        ss_x += nx * nx;
    }
    if (!next_q8_out && !next_fp32_out) return;
    __syncthreads();
    const float inv_x = rsqrtf(block_reduce_sum(ss_x, smem) / (float)dim + eps);

    const int wid = tid >> 5;
    const int nb  = dim >> 5;
    block_q8_1 * yq = next_q8_out ? (next_q8_out + (size_t)m * nb) : nullptr;
    float * yf = next_fp32_out ? (next_fp32_out + (size_t)m * dim) : nullptr;
    #pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int b = j * 8 + wid;
        if (b >= nb) continue;
        const float v = xv[j] * inv_x * nw[j];
        if (yf) yf[tid + j * 256] = v;
        if (yq) wave32_store_q8_1(v, yq[b]);
    }
}

bool tp2_ar_post_norm_supported(int32_t M, int32_t dim) {
    static const bool off = [] {
        const char * e = std::getenv("G4_AR_FUSE");
        return e && std::atoi(e) == 0;
    }();
    return !off && M >= 1 && M <= TP2AllReduceRing::kMaxBlocks && (dim % 32) == 0 &&
           dim >= 256 && dim <= 256 * 24;
}

void launch_tp2_ar_post_norm_q8_1(
    hipStream_t stream, TP2AllReduceRing & ring, int rank, int slot, int token,
    float * x, const float * proj, const float * post_w, const float * scale_dev,
    const float * next_pre_w, block_q8_1 * next_q8_out, float * next_fp32_out,
    int32_t M, int32_t dim, float eps) {
    const int peer = 1 - rank;
    int * my_sig      = ring.dev_sig + ((size_t)slot * 2 + rank) * TP2AllReduceRing::kMaxBlocks;
    const int * p_sig = ring.dev_sig + ((size_t)slot * 2 + peer) * TP2AllReduceRing::kMaxBlocks;
    uint16_t * my_slot = (uint16_t *)(ring.dev_buf[rank] + (size_t)slot * ring.slot_elems);
    const uint16_t * peer_slot = (const uint16_t *)(ring.dev_buf[peer] + (size_t)slot * ring.slot_elems);
    const int npt = (dim + 255) / 256;
    if (npt <= 4) {
        k_tp2_ar_post_norm_q8_1<4><<<dim3(M), dim3(256), 0, stream>>>(
            x, proj, post_w, scale_dev, next_pre_w, next_q8_out, next_fp32_out, dim, eps,
            my_slot, peer_slot, my_sig, p_sig, &ring.dev_err[rank], token, ring.timeout_ticks[rank],
            nullptr, nullptr, 0, nullptr, rank, nullptr, 0);
    } else if (npt <= 21) {
        k_tp2_ar_post_norm_q8_1<21><<<dim3(M), dim3(256), 0, stream>>>(
            x, proj, post_w, scale_dev, next_pre_w, next_q8_out, next_fp32_out, dim, eps,
            my_slot, peer_slot, my_sig, p_sig, &ring.dev_err[rank], token, ring.timeout_ticks[rank],
            nullptr, nullptr, 0, nullptr, rank, nullptr, 0);
    } else {
        k_tp2_ar_post_norm_q8_1<24><<<dim3(M), dim3(256), 0, stream>>>(
            x, proj, post_w, scale_dev, next_pre_w, next_q8_out, next_fp32_out, dim, eps,
            my_slot, peer_slot, my_sig, p_sig, &ring.dev_err[rank], token, ring.timeout_ticks[rank],
            nullptr, nullptr, 0, nullptr, rank, nullptr, 0);
    }
}

void launch_tp2_ar_post_norm_q8_1_graph(
    hipStream_t stream, TP2AllReduceRing & ring, int rank, const int * token_base_dev, int call_offset,
    float * x, const float * proj, const float * post_w, const float * scale_dev,
    const float * next_pre_w, block_q8_1 * next_q8_out, float * next_fp32_out,
    int32_t M, int32_t dim, float eps) {
    const int peer = 1 - rank;
    const int npt = (dim + 255) / 256;
#define AR_PN_GRAPH(N) k_tp2_ar_post_norm_q8_1<N><<<dim3(M), dim3(256), 0, stream>>>( \
        x, proj, post_w, scale_dev, next_pre_w, next_q8_out, next_fp32_out, dim, eps, \
        nullptr, nullptr, nullptr, nullptr, &ring.dev_err[rank], 0, ring.timeout_ticks[rank], \
        ring.dev_buf[rank], ring.dev_buf[peer], ring.slot_elems, ring.dev_sig, rank, token_base_dev, call_offset)
    if (npt <= 4)       { AR_PN_GRAPH(4); }
    else if (npt <= 21) { AR_PN_GRAPH(21); }
    else                { AR_PN_GRAPH(24); }
#undef AR_PN_GRAPH
}

void launch_post_norm_add_pre_norm_q8_1(
    hipStream_t stream, float * x, const float * proj, const float * post_w,
    const float * scale_dev, const float * next_pre_w, block_q8_1 * next_q8_out,
    float * next_fp32_out, int32_t M, int32_t dim, float eps, uint16_t * next_f16_out,
    uint8_t * next_fp8_out, float * next_fp8_sc, bool f16_tiled, bool q8_soa_tiled) {
    if (M <= 0) return;
    static const bool use_v1 = [] {
        const char * e = std::getenv("G4_POSTNORM_V1");
        return e && std::atoi(e) != 0;
    }();
    _Float16 * f16_ptr = (_Float16 *)next_f16_out;
    const bool tiled_ok = f16_tiled && (dim % 32 == 0);
    int8_t * q8_qs = nullptr;
    float *  q8_d  = nullptr;
    block_q8_1 * q8_arg = next_q8_out;
    if (q8_soa_tiled && next_q8_out && (dim % 32 == 0)) {
        g4_q8_soa_ptrs(next_q8_out, M, dim, q8_qs, q8_d);
        q8_arg = nullptr;
    }
    if ((!use_v1 || f16_ptr != nullptr || next_fp8_out != nullptr || q8_qs != nullptr) && (dim % 32) == 0 && dim <= 256 * 24) {
        const int npt = (dim + 255) / 256;
#define PN_V2(N) case N: k_post_norm_add_pre_norm_q8_1_v2<N><<<dim3(M), dim3(256), 0, stream>>>( \
            x, proj, post_w, scale_dev, next_pre_w, q8_arg, next_fp32_out, f16_ptr, next_fp8_out, next_fp8_sc, dim, eps, tiled_ok, q8_qs, q8_d); return;
        switch (npt) {
            PN_V2(4) PN_V2(8) PN_V2(16) PN_V2(21) PN_V2(24)
            default: break;
        }
#undef PN_V2
        if (npt < 4)       { k_post_norm_add_pre_norm_q8_1_v2<4><<<dim3(M), dim3(256), 0, stream>>>(x, proj, post_w, scale_dev, next_pre_w, q8_arg, next_fp32_out, f16_ptr, next_fp8_out, next_fp8_sc, dim, eps, tiled_ok, q8_qs, q8_d); return; }
        else if (npt < 8)  { k_post_norm_add_pre_norm_q8_1_v2<8><<<dim3(M), dim3(256), 0, stream>>>(x, proj, post_w, scale_dev, next_pre_w, q8_arg, next_fp32_out, f16_ptr, next_fp8_out, next_fp8_sc, dim, eps, tiled_ok, q8_qs, q8_d); return; }
        else if (npt < 16) { k_post_norm_add_pre_norm_q8_1_v2<16><<<dim3(M), dim3(256), 0, stream>>>(x, proj, post_w, scale_dev, next_pre_w, q8_arg, next_fp32_out, f16_ptr, next_fp8_out, next_fp8_sc, dim, eps, tiled_ok, q8_qs, q8_d); return; }
        else               { k_post_norm_add_pre_norm_q8_1_v2<24><<<dim3(M), dim3(256), 0, stream>>>(x, proj, post_w, scale_dev, next_pre_w, q8_arg, next_fp32_out, f16_ptr, next_fp8_out, next_fp8_sc, dim, eps, tiled_ok, q8_qs, q8_d); return; }
    }
    k_post_norm_add_pre_norm_q8_1<<<dim3(M), dim3(256), 0, stream>>>(
        x, proj, post_w, scale_dev, next_pre_w, next_q8_out, next_fp32_out, M, dim, eps);
}

__device__ __forceinline__ halfx8_t load_f16x8_lds(const _Float16 * p) {
    halfx8_t v;
    __builtin_memcpy(&v, p, 16);
    return v;
}

// ============================================================================
// Phase 2 Fast Prefill: Pure FP16 WMMA GEMM (BM=128, BN=128, BK=32, 8 waves=256t)
//   - Dequantizes Q4_K/Q6_K directly to FP16 in LDS ONCE per 32-elem sub-block,
//     then executes 16 BACK-TO-BACK v_wmma_f32_16x16x16_f16 per wave with ZERO
//     sub-block scaling epilogue!
//   - Stride [128][36] (_Float16 = 72B/row) -> 0 bank conflicts on ds_load_b128!
// ============================================================================

__global__ void k_gemm_wmma_q4_K(
    const block_q4_K * __restrict__ W,
    const block_q8_1 * __restrict__ X_q8,
    float * __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
    __shared__ alignas(16) _Float16 x_sh[128][36]; // 9,216 B
    __shared__ alignas(16) _Float16 w_sh[128][36]; // 9,216 B (18 KiB total -> 3 blks/WGP!)

    const int tid    = threadIdx.x; // 0..255
    const int wid    = tid >> 5;    // 0..7
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;    // 0..1 (64 rows each: 0..63, 64..127)
    const int wn     = wid & 3;     // 0..3 (32 cols each: 0..31, 32..63, 64..95, 96..127)

    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 128;
    if (n0 >= N || m0 >= M) return;

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_sb_k = K >> 8; // K / 256
    const int n_q8_k = K >> 5; // K / 32
    const int r_ld   = tid >> 1; // 0..127
    const int h_ld   = tid & 1;  // 0..1 (16 elems each)
    const int gm_ld  = m0 + r_ld;
    const int gn_ld  = n0 + r_ld;

    auto run_wmma_step = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k_off = kh * 16 + lane_h * 8;
            halfx8_t a_f[4], b_f[2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_f[mi] = load_f16x8_lds(&x_sh[wm * 64 + mi * 16 + lane_i][k_off]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) b_f[ni] = load_f16x8_lds(&w_sh[wn * 32 + ni * 16 + lane_i][k_off]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    acc[mi][ni] = wmma_f32_16x16x16_f16(a_f[mi], b_f[ni], acc[mi][ni]);
                }
            }
        }
    };

    for (int ib = 0; ib < n_sb_k; ++ib) {
        #pragma nounroll
        for (int p = 0; p < 4; ++p) {
            // Load 16 bytes of Q4_K qs ONCE for both low-nibble (s=0) and high-nibble (s=1) sub-blocks!
            uint4 qv = make_uint4(0, 0, 0, 0);
            float d0 = 0.0f, m_0 = 0.0f, d1 = 0.0f, m_1 = 0.0f;
            if (gn_ld < N) {
                const block_q4_K & wb = W[(size_t)gn_ld * n_sb_k + ib];
                qv = load_u128_fast(wb.qs + p * 32 + h_ld * 16);
                const float dw   = fp16_to_fp32(wb.d);
                const float dmin = fp16_to_fp32(wb.dmin);
                uint8_t sc0, mm0, sc1, mm1;
                get_scale_min_k4(p * 2 + 0, wb.scales, sc0, mm0);
                get_scale_min_k4(p * 2 + 1, wb.scales, sc1, mm1);
                d0 = dw * (float)sc0; m_0 = dmin * (float)mm0;
                d1 = dw * (float)sc1; m_1 = dmin * (float)mm1;
            }
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};

            // ---- Sub-block s = 0 (low nibbles, packed half2 -> 2x ds_store_b128!) ----
            {
                __half2 wpk[8];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t w = qw[g];
                    wpk[g * 2 + 0] = __floats2half2_rn(d0 * (float)( w        & 0xFu) - m_0,
                                                       d0 * (float)((w >>  8) & 0xFu) - m_0);
                    wpk[g * 2 + 1] = __floats2half2_rn(d0 * (float)((w >> 16) & 0xFu) - m_0,
                                                       d0 * (float)((w >> 24) & 0xFu) - m_0);
                }
                __builtin_memcpy(&w_sh[r_ld][h_ld * 16], wpk, 32);

                __half2 xpk[8];
                if (gm_ld < M) {
                    const block_q8_1 & xb = X_q8[(size_t)gm_ld * n_q8_k + ib * 8 + p * 2 + 0];
                    const float xsc = xb.d;
                    const uint4 xv = load_u128_fast(xb.qs + h_ld * 16);
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const uint32_t w = xw[g];
                        xpk[g * 2 + 0] = __floats2half2_rn((float)(int8_t)( w        & 0xFFu) * xsc,
                                                           (float)(int8_t)((w >>  8) & 0xFFu) * xsc);
                        xpk[g * 2 + 1] = __floats2half2_rn((float)(int8_t)((w >> 16) & 0xFFu) * xsc,
                                                           (float)(int8_t)((w >> 24) & 0xFFu) * xsc);
                    }
                } else {
                    const __half2 hz = __floats2half2_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) xpk[k] = hz;
                }
                __builtin_memcpy(&x_sh[r_ld][h_ld * 16], xpk, 32);
            }
            __syncthreads();
            run_wmma_step();
            __syncthreads();

            // ---- Sub-block s = 1 (high nibbles, ALREADY in registers!) ----
            {
                __half2 wpk[8];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t w = qw[g];
                    wpk[g * 2 + 0] = __floats2half2_rn(d1 * (float)((w >>  4) & 0xFu) - m_1,
                                                       d1 * (float)((w >> 12) & 0xFu) - m_1);
                    wpk[g * 2 + 1] = __floats2half2_rn(d1 * (float)((w >> 20) & 0xFu) - m_1,
                                                       d1 * (float)((w >> 28) & 0xFu) - m_1);
                }
                __builtin_memcpy(&w_sh[r_ld][h_ld * 16], wpk, 32);

                __half2 xpk[8];
                if (gm_ld < M) {
                    const block_q8_1 & xb = X_q8[(size_t)gm_ld * n_q8_k + ib * 8 + p * 2 + 1];
                    const float xsc = xb.d;
                    const uint4 xv = load_u128_fast(xb.qs + h_ld * 16);
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const uint32_t w = xw[g];
                        xpk[g * 2 + 0] = __floats2half2_rn((float)(int8_t)( w        & 0xFFu) * xsc,
                                                           (float)(int8_t)((w >>  8) & 0xFFu) * xsc);
                        xpk[g * 2 + 1] = __floats2half2_rn((float)(int8_t)((w >> 16) & 0xFFu) * xsc,
                                                           (float)(int8_t)((w >> 24) & 0xFFu) * xsc);
                    }
                } else {
                    const __half2 hz = __floats2half2_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) xpk[k] = hz;
                }
                __builtin_memcpy(&x_sh[r_ld][h_ld * 16], xpk, 32);
            }
            __syncthreads();
            run_wmma_step();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
        if (col_n >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row_m = mb + l;
                if (row_m < M) Y[(size_t)row_m * N + col_n] = acc[mi][ni][l];
            }
        }
    }
}

__global__ void k_gemm_wmma_q6_K(
    const block_q6_K * __restrict__ W,
    const block_q8_1 * __restrict__ X_q8,
    float * __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
    __shared__ alignas(16) _Float16 x_sh[128][36];
    __shared__ alignas(16) _Float16 w_sh[128][36];

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;
    const int wn     = wid & 3;

    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 128;
    if (n0 >= N || m0 >= M) return;

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_sb_k = K >> 8;
    const int n_q8_k = K >> 5;
    const int r_ld   = tid >> 1;
    const int h_ld   = tid & 1; // 0 -> l=0..15, 1 -> l=16..31
    const int gm_ld  = m0 + r_ld;
    const int gn_ld  = n0 + r_ld;

    for (int ib = 0; ib < n_sb_k; ++ib) {
        #pragma nounroll
        for (int s = 0; s < 8; ++s) {
            // s = 0..7 corresponds to 8 blocks of 32 elements in the 256-elem Q6_K super-block:
            // half_b = s >> 2 (0: 0..127, 1: 128..255)
            // q_quad = s & 3  (0: +0, 1: +32, 2: +64, 3: +96)
            const int half_b = s >> 2;
            const int q_quad = s & 3;
            __half2 wpk[8];
            if (gn_ld < N) {
                const block_q6_K & wb = W[(size_t)gn_ld * n_sb_k + ib];
                const uint8_t * ql = wb.ql + half_b * 64 + ((q_quad & 1) ? 32 : 0) + h_ld * 16;
                const uint8_t * qh = wb.qh + half_b * 32 + h_ld * 16;
                const float dsc = fp16_to_fp32(wb.d) * (float)wb.scales[half_b * 8 + q_quad * 2 + h_ld];
                const int qh_sh = q_quad * 2;
                const int ql_sh = (q_quad >= 2) ? 4 : 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int i0 = i * 2 + 0, i1 = i * 2 + 1;
                    const int q0 = (int)(((ql[i0] >> ql_sh) & 0xF) | (((qh[i0] >> qh_sh) & 3) << 4)) - 32;
                    const int q1 = (int)(((ql[i1] >> ql_sh) & 0xF) | (((qh[i1] >> qh_sh) & 3) << 4)) - 32;
                    wpk[i] = __floats2half2_rn((float)q0 * dsc, (float)q1 * dsc);
                }
            } else {
                const __half2 hz = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) wpk[i] = hz;
            }
            __builtin_memcpy(&w_sh[r_ld][h_ld * 16], wpk, 32);

            __half2 xpk[8];
            if (gm_ld < M) {
                const block_q8_1 & xb = X_q8[(size_t)gm_ld * n_q8_k + ib * 8 + s];
                const float xsc = xb.d;
                const uint4 xv = load_u128_fast(xb.qs + h_ld * 16);
                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t w = xw[g];
                    xpk[g * 2 + 0] = __floats2half2_rn((float)(int8_t)( w        & 0xFFu) * xsc,
                                                       (float)(int8_t)((w >>  8) & 0xFFu) * xsc);
                    xpk[g * 2 + 1] = __floats2half2_rn((float)(int8_t)((w >> 16) & 0xFFu) * xsc,
                                                       (float)(int8_t)((w >> 24) & 0xFFu) * xsc);
                }
            } else {
                const __half2 hz = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) xpk[i] = hz;
            }
            __builtin_memcpy(&x_sh[r_ld][h_ld * 16], xpk, 32);
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int k_off = kh * 16 + lane_h * 8;
                halfx8_t a_f[4], b_f[2];
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) a_f[mi] = load_f16x8_lds(&x_sh[wm * 64 + mi * 16 + lane_i][k_off]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) b_f[ni] = load_f16x8_lds(&w_sh[wn * 32 + ni * 16 + lane_i][k_off]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        acc[mi][ni] = wmma_f32_16x16x16_f16(a_f[mi], b_f[ni], acc[mi][ni]);
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
        if (col_n >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row_m = mb + l;
                if (row_m < M) Y[(size_t)row_m * N + col_n] = acc[mi][ni][l];
            }
        }
    }
}

template <bool IS_Q8_0>
__global__ void k_gemm_wmma_q32(
    const void * __restrict__ W_raw,
    const block_q8_1 * __restrict__ X_q8,
    float * __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
    __shared__ alignas(16) int8_t x_sh[64][72];
    __shared__ alignas(16) int8_t w_sh[64][72];
    __shared__ float x_d[2][64];
    __shared__ float w_d[2][64];

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 1;
    const int wn     = wid & 1;

    const int n0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;
    if (n0 >= N || m0 >= M) return;

    float acc[2][2][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc[mi][ni][l] = 0.0f;

    const int n_blk  = K >> 5;
    const int r_load = tid >> 1;
    const int s_load = tid & 1;

    for (int ib = 0; ib < n_blk; ib += 2) {
        const bool has_s = (ib + s_load < n_blk);
        const int gm = m0 + r_load;
        if (gm < M && has_s) {
            const block_q8_1 & xb = X_q8[(size_t)gm * n_blk + ib + s_load];
            const uint4 x0 = load_u128_fast(xb.qs +  0);
            const uint4 x1 = load_u128_fast(xb.qs + 16);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 +  0], &x0, 16);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 + 16], &x1, 16);
            x_d[s_load][r_load] = xb.d;
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 +  0], &z, 16);
            __builtin_memcpy(&x_sh[r_load][s_load * 32 + 16], &z, 16);
            x_d[s_load][r_load] = 0.0f;
        }

        const int gn = n0 + r_load;
        if (gn < N && has_s) {
            if constexpr (IS_Q8_0) {
                const block_q8_0 & wb = ((const block_q8_0 *)W_raw)[(size_t)gn * n_blk + ib + s_load];
                const uint4 w0 = load_u128_fast(wb.qs +  0);
                const uint4 w1 = load_u128_fast(wb.qs + 16);
                __builtin_memcpy(&w_sh[r_load][s_load * 32 +  0], &w0, 16);
                __builtin_memcpy(&w_sh[r_load][s_load * 32 + 16], &w1, 16);
                w_d[s_load][r_load] = fp16_to_fp32(wb.d);
            } else {
                const block_q4_0 & wb = ((const block_q4_0 *)W_raw)[(size_t)gn * n_blk + ib + s_load];
                int8_t lo_b[16], hi_b[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = wb.qs[j];
                    lo_b[j] = (int8_t)((b & 0x0Fu) - 8);
                    hi_b[j] = (int8_t)((b >> 4)    - 8);
                }
                __builtin_memcpy(&w_sh[r_load][s_load * 32 +  0], lo_b, 16);
                __builtin_memcpy(&w_sh[r_load][s_load * 32 + 16], hi_b, 16);
                w_d[s_load][r_load] = fp16_to_fp32(wb.d);
            }
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            __builtin_memcpy(&w_sh[r_load][s_load * 32 +  0], &z, 16);
            __builtin_memcpy(&w_sh[r_load][s_load * 32 + 16], &z, 16);
            w_d[s_load][r_load] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const int k0 = sb * 32 + lane_h * 8;
            const int k1 = k0 + 16;
            int32x2_t a0[2], a1[2], b0[2], b1[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rm = wm * 32 + mi * 16 + lane_i;
                a0[mi] = load_i8x8_lds(&x_sh[rm][k0]);
                a1[mi] = load_i8x8_lds(&x_sh[rm][k1]);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int rn = wn * 32 + ni * 16 + lane_i;
                b0[ni] = load_i8x8_lds(&w_sh[rn][k0]);
                b1[ni] = load_i8x8_lds(&w_sh[rn][k1]);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const float wd = w_d[sb][wn * 32 + ni * 16 + lane_i];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int32x8_t idot = {0, 0, 0, 0, 0, 0, 0, 0};
                    idot = wmma_i32_16x16x16_iu8<true, true>(a0[mi], b0[ni], idot);
                    idot = wmma_i32_16x16x16_iu8<true, true>(a1[mi], b1[ni], idot);
                    const int mb = wm * 32 + mi * 16 + lane_h * 8;
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        acc[mi][ni][l] += (float)idot[l] * (wd * x_d[sb][mb + l]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
        if (col_n >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mb = m0 + wm * 32 + mi * 16 + lane_h * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row_m = mb + l;
                if (row_m < M) Y[(size_t)row_m * N + col_n] = acc[mi][ni][l];
            }
        }
    }
}

bool launch_gemm_wmma_q8_1_fast(
    hipStream_t stream, GGMLType wtype, const void * W,
    const block_q8_1 * X_q8, float * Y, int32_t M, int32_t N, int32_t K) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
    const dim3 grid64((N + 63) / 64, (M + 63) / 64);
    const dim3 block128(128);
    switch (wtype) {
        case GGMLType::Q4_K:
            if ((K & 255) != 0) return false;
            k_gemm_wmma_q4_K<<<dim3((N + 127) / 128, (M + 127) / 128), dim3(256), 0, stream>>>(
                (const block_q4_K *)W, X_q8, Y, M, N, K);
            return true;
        case GGMLType::Q6_K:
            if ((K & 255) != 0) return false;
            k_gemm_wmma_q6_K<<<dim3((N + 127) / 128, (M + 127) / 128), dim3(256), 0, stream>>>(
                (const block_q6_K *)W, X_q8, Y, M, N, K);
            return true;
        case GGMLType::Q4_0:
            k_gemm_wmma_q32<false><<<grid64, block128, 0, stream>>>(W, X_q8, Y, M, N, K);
            return true;
        case GGMLType::Q8_0:
            k_gemm_wmma_q32<true><<<grid64, block128, 0, stream>>>(W, X_q8, Y, M, N, K);
            return true;
        default:
            if (!reads_blocks(wtype, K)) return false;
            launch_block_tiles(stream, wtype, W, X_q8, Y, M, N, K);
            return true;
    }
}

// ============================================================================
// Phase 2C Fast Prefill: Double-Buffered, XOR-Swizzled, 0x6400-Magic FP16-X WMMA GEMM
//   - Direct FP16 X input (ZERO X dequant VALU ops — pure uint4 copies!)
//   - 0x6400 packed-FP16 magic bit-hack for Q4_K / Q6_K (~5x fewer VALU ops!)
//   - 32 KiB double-buffered LDS (4 WGs/WGP!) with XOR swizzle (0 bank conflicts!)
//   - Global loads for next BK=32 tile issued BEFORE 16 WMMAs (100% latency hiding, 1 barrier/step!)
// ============================================================================

__device__ __forceinline__ halfx8_t q4k_lo_u8x8_to_f16(uint32_t w0, uint32_t w1, _Float16 d, _Float16 m) {
    uint32_t h[4];
    h[0] = (w0 & 0x000Fu)         | ((w0 & 0x0F00u) << 8)   | 0x64006400u;
    h[1] = ((w0 >> 16) & 0x000Fu) | ((w0 >> 8) & 0x0F0000u) | 0x64006400u;
    h[2] = (w1 & 0x000Fu)         | ((w1 & 0x0F00u) << 8)   | 0x64006400u;
    h[3] = ((w1 >> 16) & 0x000Fu) | ((w1 >> 8) & 0x0F0000u) | 0x64006400u;
    halfx8_t v;
    __builtin_memcpy(&v, h, 16);
    const _Float16 b = (_Float16)1024.0f;
    const halfx8_t bias = {b, b, b, b, b, b, b, b};
    const halfx8_t dv   = {d, d, d, d, d, d, d, d};
    const halfx8_t mv   = {m, m, m, m, m, m, m, m};
    return (v - bias) * dv - mv;
}

__device__ __forceinline__ halfx8_t q4k_hi_u8x8_to_f16(uint32_t w0, uint32_t w1, _Float16 d, _Float16 m) {
    uint32_t h[4];
    h[0] = ((w0 >> 4)  & 0x000Fu) | ((w0 << 4)  & 0x0F0000u) | 0x64006400u;
    h[1] = ((w0 >> 20) & 0x000Fu) | ((w0 >> 12) & 0x0F0000u) | 0x64006400u;
    h[2] = ((w1 >> 4)  & 0x000Fu) | ((w1 << 4)  & 0x0F0000u) | 0x64006400u;
    h[3] = ((w1 >> 20) & 0x000Fu) | ((w1 >> 12) & 0x0F0000u) | 0x64006400u;
    halfx8_t v;
    __builtin_memcpy(&v, h, 16);
    const _Float16 b = (_Float16)1024.0f;
    const halfx8_t bias = {b, b, b, b, b, b, b, b};
    const halfx8_t dv   = {d, d, d, d, d, d, d, d};
    const halfx8_t mv   = {m, m, m, m, m, m, m, m};
    return (v - bias) * dv - mv;
}

__device__ __forceinline__ halfx8_t q6k_u8x8_to_f16(
    uint32_t ql0, uint32_t ql1, uint32_t qh0, uint32_t qh1,
    int ql_sh, int qh_sh, _Float16 dsc) {
    const uint32_t q0 = ((ql0 >> ql_sh) & 0x0F0F0F0Fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4);
    const uint32_t q1 = ((ql1 >> ql_sh) & 0x0F0F0F0Fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4);
    uint32_t h[4];
    h[0] = (q0 & 0x003Fu)         | ((q0 & 0x3F00u) << 8)   | 0x64006400u;
    h[1] = ((q0 >> 16) & 0x003Fu) | ((q0 >> 8) & 0x3F0000u) | 0x64006400u;
    h[2] = (q1 & 0x003Fu)         | ((q1 & 0x3F00u) << 8)   | 0x64006400u;
    h[3] = ((q1 >> 16) & 0x003Fu) | ((q1 >> 8) & 0x3F0000u) | 0x64006400u;
    halfx8_t v;
    __builtin_memcpy(&v, h, 16);
    const _Float16 b = (_Float16)1056.0f;
    const halfx8_t bias = {b, b, b, b, b, b, b, b};
    const halfx8_t dv   = {dsc, dsc, dsc, dsc, dsc, dsc, dsc, dsc};
    return (v - bias) * dv;
}

struct G4F16xSegs {
    const void * W[3];
    float * Y[3];
    int32_t N[3];
    int32_t tile_end[3];
    int32_t n_segs;
};

__device__ __forceinline__ void swizzle_n8_tiles(bool swizzle, int & m_tile, int & n_tile) {
    if (swizzle) {
        constexpr uint64_t kGrp = 8;
        const uint64_t gx = gridDim.x, gy = gridDim.y;
        const uint64_t flat = (uint64_t)blockIdx.y * gx + (uint64_t)blockIdx.x;
        const uint64_t g_stride = kGrp * gy;
        const uint64_t g_id = flat / g_stride;
        const uint64_t rem = flat - g_id * g_stride;
        const uint64_t n0g = g_id * kGrp;
        const uint64_t gw = (gx - n0g < kGrp) ? (gx - n0g) : kGrp;
        const uint64_t mt = rem / gw;
        m_tile = (int)mt;
        n_tile = (int)(n0g + (rem - mt * gw));
    } else {
        n_tile = (int)blockIdx.x;
        m_tile = (int)blockIdx.y;
    }
}

__device__ __forceinline__ halfx8_t q4_0_u8x8_to_f16(uint32_t w0, uint32_t w1, _Float16 d, int shift) {
    const uint32_t a0 = w0 >> shift, a1 = w1 >> shift;
    uint32_t h[4];
    h[0] = (a0 & 0x000Fu)         | ((a0 & 0x0F00u) << 8)   | 0x64006400u;
    h[1] = ((a0 >> 16) & 0x000Fu) | ((a0 >> 8) & 0x0F0000u) | 0x64006400u;
    h[2] = (a1 & 0x000Fu)         | ((a1 & 0x0F00u) << 8)   | 0x64006400u;
    h[3] = ((a1 >> 16) & 0x000Fu) | ((a1 >> 8) & 0x0F0000u) | 0x64006400u;
    halfx8_t v;
    __builtin_memcpy(&v, h, 16);
    const _Float16 b = (_Float16)1032.0f;
    const halfx8_t bias = {b, b, b, b, b, b, b, b};
    const halfx8_t dv   = {d, d, d, d, d, d, d, d};
    return (v - bias) * dv;
}

__device__ __forceinline__ halfx8_t q8_0_i8x8_to_f16(uint32_t w0, uint32_t w1, _Float16 d) {
    const uint32_t u0 = w0 ^ 0x80808080u;
    const uint32_t u1 = w1 ^ 0x80808080u;
    uint32_t h[4];
    h[0] = (u0 & 0x00FFu)         | ((u0 & 0xFF00u) << 8)   | 0x64006400u;
    h[1] = ((u0 >> 16) & 0x00FFu) | ((u0 >> 8) & 0xFF0000u) | 0x64006400u;
    h[2] = (u1 & 0x00FFu)         | ((u1 & 0xFF00u) << 8)   | 0x64006400u;
    h[3] = ((u1 >> 16) & 0x00FFu) | ((u1 >> 8) & 0xFF0000u) | 0x64006400u;
    halfx8_t v;
    __builtin_memcpy(&v, h, 16);
    const _Float16 b = (_Float16)1152.0f;
    const halfx8_t bias = {b, b, b, b, b, b, b, b};
    const halfx8_t dv   = {d, d, d, d, d, d, d, d};
    return (v - bias) * dv;
}

// Double-buffered XOR-swizzled FP16-X WMMA GEMM for Q4_0 / Q8_0:
//   - Dense (BM=128, BN=128, BK=32), Multi (up to 3 projections sharing X), or Gate+Up+GeGLU (BN=64 paired -> FP16)
//   - 0x6400 FP16 magic unpack using native FP16 block scale (zero overflow risk)
//   - lds_barrier() local-only sync + Tile128x32 contiguous X/H + uint64_t N8-swizzle
template <bool IS_Q8_0, bool GATE_UP, bool MULTI>
__global__ __launch_bounds__(256) void k_gemm_wmma_q32_f16x(
    G4F16xSegs segs,
    const void * __restrict__ Wg_raw,
    const void * __restrict__ Wu_raw,
    float * __restrict__ Y_dense,
    _Float16 * __restrict__ H_out,
    const _Float16 * __restrict__ X_f16,
    int32_t M,
    int32_t N_arg,
    int32_t K,
    bool x_tiled,
    bool y_tiled,
    bool swizzle) {
    __shared__ alignas(16) _Float16 x_sh[2][128][32]; // 16 KiB
    __shared__ alignas(16) _Float16 w_sh[2][128][32]; // 16 KiB (32 KiB total -> 4 WGs/WGP!)

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;
    const int wn     = wid & 3;

    int m_tile = 0, n_tile = 0;
    swizzle_n8_tiles(swizzle, m_tile, n_tile);
    const int m0 = m_tile * 128;
    if (m0 >= M) return;

    const int n_blk = K >> 5;
    const int r_ld  = tid >> 1;
    const int h_ld  = tid & 1;

    int n0 = 0, N = N_arg;
    float * Y = Y_dense;
    const void * w_base = nullptr;
    if constexpr (GATE_UP) {
        n0 = n_tile * 64;
        if (n0 >= N) return;
        const int gn = n0 + (r_ld & 63);
        if (gn < N) {
            const void * src = (r_ld < 64) ? Wg_raw : Wu_raw;
            if constexpr (IS_Q8_0) w_base = ((const block_q8_0 *)src) + (size_t)gn * n_blk;
            else                   w_base = ((const block_q4_0 *)src) + (size_t)gn * n_blk;
        }
    } else if constexpr (MULTI) {
        int s = 0;
        while (s + 1 < segs.n_segs && n_tile >= segs.tile_end[s]) ++s;
        const int t0 = (s == 0) ? 0 : segs.tile_end[s - 1];
        n0 = (n_tile - t0) * 128;
        N  = segs.N[s];
        Y  = segs.Y[s];
        if (n0 >= N) return;
        const int gn = n0 + r_ld;
        if (gn < N) {
            if constexpr (IS_Q8_0) w_base = ((const block_q8_0 *)segs.W[s]) + (size_t)gn * n_blk;
            else                   w_base = ((const block_q4_0 *)segs.W[s]) + (size_t)gn * n_blk;
        }
    } else {
        n0 = n_tile * 128;
        if (n0 >= N) return;
        const int gn = n0 + r_ld;
        if (gn < N) {
            if constexpr (IS_Q8_0) w_base = ((const block_q8_0 *)Wg_raw) + (size_t)gn * n_blk;
            else                   w_base = ((const block_q4_0 *)Wg_raw) + (size_t)gn * n_blk;
        }
    }

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int gm_ld  = m0 + r_ld;
    const int c0_swz = ((h_ld * 2 + 0) ^ (r_ld & 3)) * 8;
    const int c1_swz = ((h_ld * 2 + 1) ^ (r_ld & 3)) * 8;
    const int r_swz  = lane_i & 3;
    const int b_row0 = GATE_UP ? (wn * 16 + lane_i) : (wn * 32 + lane_i);
    const int b_row1 = GATE_UP ? (64 + wn * 16 + lane_i) : (wn * 32 + 16 + lane_i);

    const _Float16 * x_row = nullptr;
    if (gm_ld < M) {
        if (x_tiled) x_row = X_f16 + (((size_t)m_tile * (size_t)n_blk) << 12) + ((size_t)r_ld << 5) + h_ld * 16;
        else         x_row = X_f16 + (size_t)gm_ld * K + h_ld * 16;
    }
    const size_t x_step = x_tiled ? 4096ull : 32ull;

    auto load_x_step = [&](int step, uint4 & x0, uint4 & x1) __attribute__((always_inline)) {
        if (x_row) {
            const _Float16 * xp = x_row + (size_t)step * x_step;
            x0 = *(const uint4 *)(xp + 0);
            x1 = *(const uint4 *)(xp + 8);
        } else {
            x0 = make_uint4(0, 0, 0, 0);
            x1 = make_uint4(0, 0, 0, 0);
        }
    };
    auto load_w_step = [&](int step, uint4 & qv, uint16_t & d_raw) __attribute__((always_inline)) {
        if (w_base) {
            if constexpr (IS_Q8_0) {
                const block_q8_0 & wb = ((const block_q8_0 *)w_base)[step];
                qv    = load_u128_fast(wb.qs + h_ld * 16);
                d_raw = wb.d;
            } else {
                const block_q4_0 & wb = ((const block_q4_0 *)w_base)[step];
                qv    = load_u128_fast(wb.qs);
                d_raw = wb.d;
            }
        } else {
            qv = make_uint4(0, 0, 0, 0);
            d_raw = 0;
        }
    };
    auto store_lds = [&](int buf, const uint4 & x0, const uint4 & x1, const uint4 & qv, uint16_t d_raw) __attribute__((always_inline)) {
        _Float16 d_h;
        __builtin_memcpy(&d_h, &d_raw, sizeof(d_h));
        halfx8_t w0, w1;
        if constexpr (IS_Q8_0) {
            w0 = q8_0_i8x8_to_f16(qv.x, qv.y, d_h);
            w1 = q8_0_i8x8_to_f16(qv.z, qv.w, d_h);
        } else {
            const int sh = h_ld * 4;
            w0 = q4_0_u8x8_to_f16(qv.x, qv.y, d_h, sh);
            w1 = q4_0_u8x8_to_f16(qv.z, qv.w, d_h, sh);
        }
        __builtin_memcpy(&w_sh[buf][r_ld][c0_swz], &w0, 16);
        __builtin_memcpy(&w_sh[buf][r_ld][c1_swz], &w1, 16);
        *(uint4 *)&x_sh[buf][r_ld][c0_swz] = x0;
        *(uint4 *)&x_sh[buf][r_ld][c1_swz] = x1;
    };
    auto run_wmma_step = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k_off = ((kh * 2 + lane_h) ^ r_swz) * 8;
            halfx8_t a_f[4], b_f[2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_f[mi] = load_f16x8_lds(&x_sh[buf][wm * 64 + mi * 16 + lane_i][k_off]);
            b_f[0] = load_f16x8_lds(&w_sh[buf][b_row0][k_off]);
            b_f[1] = load_f16x8_lds(&w_sh[buf][b_row1][k_off]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = wmma_f32_16x16x16_f16(a_f[mi], b_f[ni], acc[mi][ni]);
        }
    };

    // Prologue: step 0 -> buf 0
    {
        uint4 x0, x1, qv;
        uint16_t d_raw;
        load_x_step(0, x0, x1);
        load_w_step(0, qv, d_raw);
        store_lds(0, x0, x1, qv, d_raw);
    }
    lds_barrier();

    for (int step = 0; step < n_blk; ++step) {
        const int buf  = step & 1;
        const int nbuf = buf ^ 1;
        const int ns   = step + 1;
        uint4 x0, x1, qv;
        uint16_t d_raw = 0;
        if (ns < n_blk) {
            load_x_step(ns, x0, x1);
            load_w_step(ns, qv, d_raw);
        }
        run_wmma_step(buf);
        if (ns < n_blk) {
            store_lds(nbuf, x0, x1, qv, d_raw);
            lds_barrier();
        }
    }

    if constexpr (GATE_UP) {
        const int col_n = n0 + wn * 16 + lane_i;
        if (col_n >= N) return;
        const size_t tile_col = y_tiled
            ? ((((size_t)m_tile * (size_t)(N >> 5) + (size_t)(col_n >> 5)) << 12) + (size_t)(col_n & 31)) : 0;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r_in = wm * 64 + mi * 16 + lane_h * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row_m = m0 + r_in + l;
                if (row_m < M) {
                    const _Float16 hv = clamp_f32_to_f16(gelu_tanh_f32(acc[mi][0][l]) * acc[mi][1][l]);
                    if (y_tiled) H_out[tile_col + ((size_t)(r_in + l) << 5)] = hv;
                    else         H_out[(size_t)row_m * N + col_n] = hv;
                }
            }
        }
    } else {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
            if (col_n >= N) continue;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int row_m = mb + l;
                    if (row_m < M) Y[(size_t)row_m * N + col_n] = acc[mi][ni][l];
                }
            }
        }
    }
}

template <bool GATE_UP, bool MULTI>
__global__ __launch_bounds__(256) void k_gemm_wmma_q4_K_f16x(
    G4F16xSegs segs,
    const block_q4_K * __restrict__ Wg,
    const block_q4_K * __restrict__ Wu,
    float * __restrict__ Y_dense,
    _Float16 * __restrict__ H_out,
    const _Float16 * __restrict__ X_f16,
    int32_t M,
    int32_t N_arg,
    int32_t K,
    bool x_tiled,
    bool y_tiled,
    bool swizzle) {
    __shared__ alignas(16) _Float16 x_sh[2][128][32]; // 16 KiB
    __shared__ alignas(16) _Float16 w_sh[2][128][32]; // 16 KiB (32 KiB total -> 4 blks/WGP!)

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;
    const int wn     = wid & 3;

    int m_tile = 0, n_tile = 0;
    swizzle_n8_tiles(swizzle, m_tile, n_tile);
    const int m0 = m_tile * 128;
    if (m0 >= M) return;

    const int n_sb_k  = K >> 8;
    const int n_pairs = n_sb_k * 4;
    const int n_steps = K >> 5;
    const int r_ld    = tid >> 1;
    const int h_ld    = tid & 1;

    int n0 = 0, N = N_arg;
    float * Y = Y_dense;
    const block_q4_K * w_row = nullptr;
    if constexpr (GATE_UP) {
        n0 = n_tile * 64;
        if (n0 >= N) return;
        const int gn = n0 + (r_ld & 63);
        if (gn < N) w_row = ((r_ld < 64) ? Wg : Wu) + (size_t)gn * n_sb_k;
    } else if constexpr (MULTI) {
        int s = 0;
        while (s + 1 < segs.n_segs && n_tile >= segs.tile_end[s]) ++s;
        const int t0 = (s == 0) ? 0 : segs.tile_end[s - 1];
        n0 = (n_tile - t0) * 128;
        N  = segs.N[s];
        Y  = segs.Y[s];
        if (n0 >= N) return;
        const int gn = n0 + r_ld;
        if (gn < N) w_row = ((const block_q4_K *)segs.W[s]) + (size_t)gn * n_sb_k;
    } else {
        n0 = n_tile * 128;
        if (n0 >= N) return;
        const int gn = n0 + r_ld;
        if (gn < N) w_row = Wg + (size_t)gn * n_sb_k;
    }

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int gm_ld   = m0 + r_ld;
    const int c0_swz  = ((h_ld * 2 + 0) ^ (r_ld & 3)) * 8;
    const int c1_swz  = ((h_ld * 2 + 1) ^ (r_ld & 3)) * 8;
    const int r_swz   = lane_i & 3;
    const int b_row0  = GATE_UP ? (wn * 16 + lane_i) : (wn * 32 + lane_i);
    const int b_row1  = GATE_UP ? (64 + wn * 16 + lane_i) : (wn * 32 + 16 + lane_i);

    const _Float16 * x_row = nullptr;
    if (gm_ld < M) {
        if (x_tiled) x_row = X_f16 + (((size_t)m_tile * (size_t)n_steps) << 12) + ((size_t)r_ld << 5) + h_ld * 16;
        else         x_row = X_f16 + (size_t)gm_ld * K + h_ld * 16;
    }
    const size_t x_step = x_tiled ? 4096ull : 32ull;

    auto decode_q4k_pair_scales = [](const uint4 & hdr, int p,
                                     _Float16 & d0h, _Float16 & m0h, _Float16 & d1h, _Float16 & m1h) __attribute__((always_inline)) {
        const float dw   = fp16_to_fp32((uint16_t)(hdr.x & 0xFFFFu));
        const float dmin = fp16_to_fp32((uint16_t)(hdr.x >> 16));
        uint32_t sc0, mm0, sc1, mm1;
        if (p < 2) {
            const int sh0 = p * 16;
            const int sh1 = sh0 + 8;
            sc0 = (hdr.y >> sh0) & 63u;
            sc1 = (hdr.y >> sh1) & 63u;
            mm0 = (hdr.z >> sh0) & 63u;
            mm1 = (hdr.z >> sh1) & 63u;
        } else {
            const int sh0 = (p - 2) * 16;
            const int sh1 = sh0 + 8;
            sc0 = ((hdr.w >> sh0) & 0xFu)       | (((hdr.y >> (sh0 + 6)) & 3u) << 4);
            sc1 = ((hdr.w >> sh1) & 0xFu)       | (((hdr.y >> (sh1 + 6)) & 3u) << 4);
            mm0 = ((hdr.w >> (sh0 + 4)) & 0xFu) | (((hdr.z >> (sh0 + 6)) & 3u) << 4);
            mm1 = ((hdr.w >> (sh1 + 4)) & 0xFu) | (((hdr.z >> (sh1 + 6)) & 3u) << 4);
        }
        d0h = (_Float16)(dw * (float)sc0); m0h = (_Float16)(dmin * (float)mm0);
        d1h = (_Float16)(dw * (float)sc1); m1h = (_Float16)(dmin * (float)mm1);
    };
    auto load_x_step = [&](int k_step, uint4 & x0, uint4 & x1) __attribute__((always_inline)) {
        if (x_row) {
            const _Float16 * xp = x_row + (size_t)k_step * x_step;
            x0 = *(const uint4 *)(xp + 0);
            x1 = *(const uint4 *)(xp + 8);
        } else {
            x0 = make_uint4(0, 0, 0, 0);
            x1 = make_uint4(0, 0, 0, 0);
        }
    };
    auto run_wmma_step = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k_off = ((kh * 2 + lane_h) ^ r_swz) * 8;
            halfx8_t a_f[4], b_f[2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_f[mi] = load_f16x8_lds(&x_sh[buf][wm * 64 + mi * 16 + lane_i][k_off]);
            b_f[0] = load_f16x8_lds(&w_sh[buf][b_row0][k_off]);
            b_f[1] = load_f16x8_lds(&w_sh[buf][b_row1][k_off]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = wmma_f32_16x16x16_f16(a_f[mi], b_f[ni], acc[mi][ni]);
        }
    };

    // Prologue: load super-block 0 header + pair 0 (s=0) into buf 0 (1x uint4 header load per 256 weights!)
    uint4 hdr = w_row ? *(const uint4 *)&w_row[0] : make_uint4(0, 0, 0, 0);
    uint4 qv  = w_row ? load_u128_fast(w_row[0].qs + h_ld * 16) : make_uint4(0, 0, 0, 0);
    uint4 x0, x1;
    load_x_step(0, x0, x1);
    _Float16 d0h, m0h, d1h, m1h;
    decode_q4k_pair_scales(hdr, 0, d0h, m0h, d1h, m1h);
    {
        const halfx8_t w0 = q4k_lo_u8x8_to_f16(qv.x, qv.y, d0h, m0h);
        const halfx8_t w1 = q4k_lo_u8x8_to_f16(qv.z, qv.w, d0h, m0h);
        __builtin_memcpy(&w_sh[0][r_ld][c0_swz], &w0, 16);
        __builtin_memcpy(&w_sh[0][r_ld][c1_swz], &w1, 16);
        *(uint4 *)&x_sh[0][r_ld][c0_swz] = x0;
        *(uint4 *)&x_sh[0][r_ld][c1_swz] = x1;
    }
    lds_barrier();

    for (int p_idx = 0; p_idx < n_pairs; ++p_idx) {
        // Phase A: WMMA on buf 0 (s=0) while prefetching X(s=1), then fill buf 1
        uint4 x1a, x1b;
        load_x_step(p_idx * 2 + 1, x1a, x1b);
        run_wmma_step(0);
        {
            const halfx8_t w0 = q4k_hi_u8x8_to_f16(qv.x, qv.y, d1h, m1h);
            const halfx8_t w1 = q4k_hi_u8x8_to_f16(qv.z, qv.w, d1h, m1h);
            __builtin_memcpy(&w_sh[1][r_ld][c0_swz], &w0, 16);
            __builtin_memcpy(&w_sh[1][r_ld][c1_swz], &w1, 16);
            *(uint4 *)&x_sh[1][r_ld][c0_swz] = x1a;
            *(uint4 *)&x_sh[1][r_ld][c1_swz] = x1b;
        }
        lds_barrier();

        // Phase B: issue PURE global loads for next pair BEFORE WMMA (zero stall before WMMA!)
        const int np = p_idx + 1;
        uint4 qv_n = make_uint4(0, 0, 0, 0);
        uint4 hdr_n = hdr;
        uint4 x0a, x0b;
        if (np < n_pairs) {
            const int nib = np >> 2;
            const int np4 = np & 3;
            if (w_row) {
                if (np4 == 0) hdr_n = *(const uint4 *)&w_row[nib];
                qv_n = load_u128_fast(w_row[nib].qs + np4 * 32 + h_ld * 16);
            }
            load_x_step(np * 2, x0a, x0b);
        }
        run_wmma_step(1);
        if (np < n_pairs) {
            hdr = hdr_n;
            _Float16 d0_n, m0_n, d1_n, m1_n;
            decode_q4k_pair_scales(hdr, np & 3, d0_n, m0_n, d1_n, m1_n);
            const halfx8_t w0 = q4k_lo_u8x8_to_f16(qv_n.x, qv_n.y, d0_n, m0_n);
            const halfx8_t w1 = q4k_lo_u8x8_to_f16(qv_n.z, qv_n.w, d0_n, m0_n);
            __builtin_memcpy(&w_sh[0][r_ld][c0_swz], &w0, 16);
            __builtin_memcpy(&w_sh[0][r_ld][c1_swz], &w1, 16);
            *(uint4 *)&x_sh[0][r_ld][c0_swz] = x0a;
            *(uint4 *)&x_sh[0][r_ld][c1_swz] = x0b;
            qv = qv_n; d1h = d1_n; m1h = m1_n;
            lds_barrier();
        }
    }

    if constexpr (GATE_UP) {
        const int col_n = n0 + wn * 16 + lane_i;
        if (col_n >= N) return;
        const size_t tile_col = y_tiled
            ? ((((size_t)m_tile * (size_t)(N >> 5) + (size_t)(col_n >> 5)) << 12) + (size_t)(col_n & 31)) : 0;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r_in = wm * 64 + mi * 16 + lane_h * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row_m = m0 + r_in + l;
                if (row_m < M) {
                    const _Float16 hv = clamp_f32_to_f16(gelu_tanh_f32(acc[mi][0][l]) * acc[mi][1][l]);
                    if (y_tiled) H_out[tile_col + ((size_t)(r_in + l) << 5)] = hv;
                    else         H_out[(size_t)row_m * N + col_n] = hv;
                }
            }
        }
    } else {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
            if (col_n >= N) continue;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int row_m = mb + l;
                    if (row_m < M) Y[(size_t)row_m * N + col_n] = acc[mi][ni][l];
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void k_gemm_wmma_q6_K_f16x(
    const block_q6_K * __restrict__ W,
    const _Float16 * __restrict__ X_f16,
    float * __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    bool x_tiled,
    bool swizzle) {
    __shared__ alignas(16) _Float16 x_sh[2][128][32];
    __shared__ alignas(16) _Float16 w_sh[2][128][32];

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;
    const int wn     = wid & 3;

    int m_tile = 0, n_tile = 0;
    swizzle_n8_tiles(swizzle, m_tile, n_tile);
    const int n0 = n_tile * 128;
    const int m0 = m_tile * 128;
    if (n0 >= N || m0 >= M) return;

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_sb_k  = K >> 8;
    const int n_steps = n_sb_k * 8;
    const int r_ld    = tid >> 1;
    const int h_ld    = tid & 1;
    const int gm_ld   = m0 + r_ld;
    const int gn_ld   = n0 + r_ld;
    const int c0_swz  = ((h_ld * 2 + 0) ^ (r_ld & 3)) * 8;
    const int c1_swz  = ((h_ld * 2 + 1) ^ (r_ld & 3)) * 8;
    const int r_swz   = lane_i & 3;

    const _Float16 * x_row = nullptr;
    if (gm_ld < M) {
        if (x_tiled) x_row = X_f16 + (((size_t)m_tile * (size_t)n_steps) << 12) + ((size_t)r_ld << 5) + h_ld * 16;
        else         x_row = X_f16 + (size_t)gm_ld * K + h_ld * 16;
    }
    const size_t x_step = x_tiled ? 4096ull : 32ull;
    const block_q6_K * w_row = (gn_ld < N) ? (W + (size_t)gn_ld * n_sb_k) : nullptr;

    auto load_x_step = [&](int step, uint4 & x0, uint4 & x1) __attribute__((always_inline)) {
        if (x_row) {
            const _Float16 * xp = x_row + (size_t)step * x_step;
            x0 = *(const uint4 *)(xp + 0);
            x1 = *(const uint4 *)(xp + 8);
        } else {
            x0 = make_uint4(0, 0, 0, 0);
            x1 = make_uint4(0, 0, 0, 0);
        }
    };
    auto load_w_step = [&](int step, uint4 & ql4, uint4 & qh4, uint16_t & raw_d, int8_t & raw_sc,
                           int & ql_sh, int & qh_sh) __attribute__((always_inline)) {
        const int ib     = step >> 3;
        const int s      = step & 7;
        const int half_b = s >> 2;
        const int q_quad = s & 3;
        qh_sh = q_quad * 2;
        ql_sh = (q_quad >= 2) ? 4 : 0;
        if (w_row) {
            const block_q6_K & wb = w_row[ib];
            const uint8_t * ql = wb.ql + half_b * 64 + ((q_quad & 1) ? 32 : 0) + h_ld * 16;
            const uint8_t * qh = wb.qh + half_b * 32 + h_ld * 16;
            __builtin_memcpy(&ql4, ql, 16);
            __builtin_memcpy(&qh4, qh, 16);
            raw_d  = wb.d;
            raw_sc = wb.scales[half_b * 8 + q_quad * 2 + h_ld];
        } else {
            ql4 = make_uint4(0, 0, 0, 0);
            qh4 = make_uint4(0, 0, 0, 0);
            raw_d = 0; raw_sc = 0;
        }
    };
    auto run_wmma_step = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k_off = ((kh * 2 + lane_h) ^ r_swz) * 8;
            halfx8_t a_f[4], b_f[2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_f[mi] = load_f16x8_lds(&x_sh[buf][wm * 64 + mi * 16 + lane_i][k_off]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) b_f[ni] = load_f16x8_lds(&w_sh[buf][wn * 32 + ni * 16 + lane_i][k_off]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = wmma_f32_16x16x16_f16(a_f[mi], b_f[ni], acc[mi][ni]);
        }
    };

    // Prologue: load step 0 into buf 0
    {
        uint4 ql4, qh4, x0, x1;
        uint16_t raw_d = 0; int8_t raw_sc = 0;
        int ql_sh, qh_sh;
        load_w_step(0, ql4, qh4, raw_d, raw_sc, ql_sh, qh_sh);
        load_x_step(0, x0, x1);
        const _Float16 dsc_h = (_Float16)(fp16_to_fp32(raw_d) * (float)raw_sc);
        const halfx8_t w0 = q6k_u8x8_to_f16(ql4.x, ql4.y, qh4.x, qh4.y, ql_sh, qh_sh, dsc_h);
        const halfx8_t w1 = q6k_u8x8_to_f16(ql4.z, ql4.w, qh4.z, qh4.w, ql_sh, qh_sh, dsc_h);
        __builtin_memcpy(&w_sh[0][r_ld][c0_swz], &w0, 16);
        __builtin_memcpy(&w_sh[0][r_ld][c1_swz], &w1, 16);
        *(uint4 *)&x_sh[0][r_ld][c0_swz] = x0;
        *(uint4 *)&x_sh[0][r_ld][c1_swz] = x1;
    }
    lds_barrier();

    for (int step = 0; step < n_steps; ++step) {
        const int buf  = step & 1;
        const int nbuf = buf ^ 1;
        const int ns   = step + 1;
        uint4 ql4, qh4, x0, x1;
        uint16_t raw_d = 0; int8_t raw_sc = 0;
        int ql_sh = 0, qh_sh = 0;
        if (ns < n_steps) {
            load_w_step(ns, ql4, qh4, raw_d, raw_sc, ql_sh, qh_sh);
            load_x_step(ns, x0, x1);
        }
        run_wmma_step(buf);
        if (ns < n_steps) {
            const _Float16 dsc_h = (_Float16)(fp16_to_fp32(raw_d) * (float)raw_sc);
            const halfx8_t w0 = q6k_u8x8_to_f16(ql4.x, ql4.y, qh4.x, qh4.y, ql_sh, qh_sh, dsc_h);
            const halfx8_t w1 = q6k_u8x8_to_f16(ql4.z, ql4.w, qh4.z, qh4.w, ql_sh, qh_sh, dsc_h);
            __builtin_memcpy(&w_sh[nbuf][r_ld][c0_swz], &w0, 16);
            __builtin_memcpy(&w_sh[nbuf][r_ld][c1_swz], &w1, 16);
            *(uint4 *)&x_sh[nbuf][r_ld][c0_swz] = x0;
            *(uint4 *)&x_sh[nbuf][r_ld][c1_swz] = x1;
            lds_barrier();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
        if (col_n >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row_m = mb + l;
                if (row_m < M) Y[(size_t)row_m * N + col_n] = acc[mi][ni][l];
            }
        }
    }
}

bool launch_gemm_wmma_f16x_fast(
    hipStream_t stream, GGMLType wtype, const void * W,
    const uint16_t * X_f16, float * Y, int32_t M, int32_t N, int32_t K,
    bool x_tiled, bool swizzle) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    const dim3 block(256);
    const G4F16xSegs dummy{};
    switch (wtype) {
        case GGMLType::Q4_0:
            k_gemm_wmma_q32_f16x<false, false, false><<<grid, block, 0, stream>>>(
                dummy, W, nullptr, Y, nullptr, (const _Float16 *)X_f16, M, N, K, x_tiled, false, swizzle);
            return true;
        case GGMLType::Q8_0:
            k_gemm_wmma_q32_f16x<true, false, false><<<grid, block, 0, stream>>>(
                dummy, W, nullptr, Y, nullptr, (const _Float16 *)X_f16, M, N, K, x_tiled, false, swizzle);
            return true;
        case GGMLType::Q4_K:
            if ((K & 255) != 0) return false;
            k_gemm_wmma_q4_K_f16x<false, false><<<grid, block, 0, stream>>>(
                dummy, (const block_q4_K *)W, nullptr, Y, nullptr, (const _Float16 *)X_f16, M, N, K, x_tiled, false, swizzle);
            return true;
        case GGMLType::Q6_K:
            if ((K & 255) != 0) return false;
            k_gemm_wmma_q6_K_f16x<<<grid, block, 0, stream>>>(
                (const block_q6_K *)W, (const _Float16 *)X_f16, Y, M, N, K, x_tiled, swizzle);
            return true;
        default:
            if (x_tiled || swizzle || !reads_blocks(wtype, K)) return false;
            launch_block_tiles(stream, wtype, W, X_f16, Y, M, N, K);
            return true;
    }
}

bool launch_gemm_wmma_f16x_multi(
    hipStream_t stream, GGMLType wtype,
    const void * W0, int32_t N0, float * Y0,
    const void * W1, int32_t N1, float * Y1,
    const void * W2, int32_t N2, float * Y2,
    const uint16_t * X_f16, int32_t M, int32_t K,
    bool x_tiled, bool swizzle) {
    if (M <= 0 || K <= 0 || (K & 31) != 0) return false;
    if (wtype != GGMLType::Q4_0 && wtype != GGMLType::Q8_0 && wtype != GGMLType::Q4_K) return false;
    if (wtype == GGMLType::Q4_K && (K & 255) != 0) return false;
    G4F16xSegs segs{};
    int total_tiles = 0;
    auto add_seg = [&](const void * W, int32_t N, float * Y) {
        if (!W || N <= 0 || !Y) return;
        const int idx = segs.n_segs++;
        segs.W[idx] = W; segs.N[idx] = N; segs.Y[idx] = Y;
        total_tiles += (N + 127) / 128;
        segs.tile_end[idx] = total_tiles;
    };
    add_seg(W0, N0, Y0);
    add_seg(W1, N1, Y1);
    add_seg(W2, N2, Y2);
    if (segs.n_segs == 0 || total_tiles == 0) return false;
    const dim3 grid(total_tiles, (M + 127) / 128);
    const dim3 block(256);
    if (wtype == GGMLType::Q4_0) {
        k_gemm_wmma_q32_f16x<false, false, true><<<grid, block, 0, stream>>>(
            segs, nullptr, nullptr, nullptr, nullptr, (const _Float16 *)X_f16, M, 0, K, x_tiled, false, swizzle);
        return true;
    }
    if (wtype == GGMLType::Q8_0) {
        k_gemm_wmma_q32_f16x<true, false, true><<<grid, block, 0, stream>>>(
            segs, nullptr, nullptr, nullptr, nullptr, (const _Float16 *)X_f16, M, 0, K, x_tiled, false, swizzle);
        return true;
    }
    k_gemm_wmma_q4_K_f16x<false, true><<<grid, block, 0, stream>>>(
        segs, nullptr, nullptr, nullptr, nullptr, (const _Float16 *)X_f16, M, 0, K, x_tiled, false, swizzle);
    return true;
}

bool launch_gemm_wmma_f16x_geglu(
    hipStream_t stream, GGMLType wtype,
    const void * Wg, const void * Wu,
    const uint16_t * X_f16, uint16_t * H_f16_out,
    int32_t M, int32_t N, int32_t K,
    bool x_tiled, bool y_tiled, bool swizzle) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
    if (y_tiled && (N & 31) != 0) return false;
    const dim3 grid((N + 63) / 64, (M + 127) / 128);
    const dim3 block(256);
    const G4F16xSegs dummy{};
    switch (wtype) {
        case GGMLType::Q4_0:
            k_gemm_wmma_q32_f16x<false, true, false><<<grid, block, 0, stream>>>(
                dummy, Wg, Wu, nullptr, (_Float16 *)H_f16_out, (const _Float16 *)X_f16, M, N, K, x_tiled, y_tiled, swizzle);
            return true;
        case GGMLType::Q8_0:
            k_gemm_wmma_q32_f16x<true, true, false><<<grid, block, 0, stream>>>(
                dummy, Wg, Wu, nullptr, (_Float16 *)H_f16_out, (const _Float16 *)X_f16, M, N, K, x_tiled, y_tiled, swizzle);
            return true;
        case GGMLType::Q4_K:
            if ((K & 255) != 0) return false;
            k_gemm_wmma_q4_K_f16x<true, false><<<grid, block, 0, stream>>>(
                dummy, (const block_q4_K *)Wg, (const block_q4_K *)Wu, nullptr, (_Float16 *)H_f16_out,
                (const _Float16 *)X_f16, M, N, K, x_tiled, y_tiled, swizzle);
            return true;
        default:
            return false;
    }
}

// ============================================================================
// Phase 2E Fast Prefill: 2x-Rate INT8 WMMA GEMM for Q4_0 / Q8_0
//   - BM=128, BN=128 (Dense/Multi) or BN=64 paired (Gate+Up+GeGLU -> SoA Q8), BK=64
//   - Double-buffered XOR-swizzled LDS (0 bank conflicts on ds_store_b64 & ds_load_b64)
//   - SWAR 3-op nibble->int8 unpack (zero carry leak, zero float dequant!)
//   - SoA Tile128x32 Q8 activations (100% coalesced, zero L2/MALL set aliasing)
//   - 1 lds_barrier() per 64 K-elements (32 INT8 WMMAs/barrier, 2x FP16 WMMA rate!)
// ============================================================================

__device__ __forceinline__ uint32_t q4_0_lo_i8x4(uint32_t w) {
    return (w & 0x07070707u) | ((~w & 0x08080808u) * 0x1Fu);
}

__device__ __forceinline__ uint32_t q4_0_hi_i8x4(uint32_t w) {
    const uint32_t s = w >> 4;
    return (s & 0x07070707u) | ((~s & 0x08080808u) * 0x1Fu);
}

template <bool IS_Q8_0, bool GATE_UP, bool MULTI>
__global__ __launch_bounds__(256) void k_gemm_wmma_q32_i8(
    G4F16xSegs segs,
    const void * __restrict__ Wg_raw,
    const void * __restrict__ Wu_raw,
    float * __restrict__ Y_dense,
    int8_t * __restrict__ H_qs_out,
    float * __restrict__ H_d_out,
    const int8_t * __restrict__ X_qs,
    const float * __restrict__ X_d,
    int32_t M,
    int32_t N_arg,
    int32_t K,
    bool swizzle) {
    __shared__ union {
        struct {
            alignas(16) int8_t x_sh[2][128][64]; // 16 KiB
            alignas(16) int8_t w_sh[2][128][64]; // 16 KiB
        } g;
        alignas(16) float h_sh[128][64];         // 32 KiB (overlays g in GATE_UP epilogue)
    } smem;
    __shared__ float x_d_sh[2][2][128];          // 2 KiB
    __shared__ float w_d_sh[2][2][128];          // 2 KiB

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;
    const int wn     = wid & 3;

    int m_tile = 0, n_tile = 0;
    swizzle_n8_tiles(swizzle, m_tile, n_tile);
    const int m0 = m_tile * 128;
    if (m0 >= M) return;

    const int n_blk = K >> 5;
    const int r_ld  = tid >> 1; // 0..127
    const int sb_ld = tid & 1;  // 0..1 (two 32-elem blocks per BK=64 step)

    int n0 = 0, N = N_arg;
    float * Y = Y_dense;
    const void * w_base = nullptr;
    if constexpr (GATE_UP) {
        n0 = n_tile * 64;
        if (n0 >= N) return;
        const int gn = n0 + (r_ld & 63);
        if (gn < N) {
            const void * src = (r_ld < 64) ? Wg_raw : Wu_raw;
            if constexpr (IS_Q8_0) w_base = ((const block_q8_0 *)src) + (size_t)gn * n_blk;
            else                   w_base = ((const block_q4_0 *)src) + (size_t)gn * n_blk;
        }
    } else if constexpr (MULTI) {
        int s = 0;
        while (s + 1 < segs.n_segs && n_tile >= segs.tile_end[s]) ++s;
        const int t0 = (s == 0) ? 0 : segs.tile_end[s - 1];
        n0 = (n_tile - t0) * 128;
        N  = segs.N[s];
        Y  = segs.Y[s];
        if (n0 >= N) return;
        const int gn = n0 + r_ld;
        if (gn < N) {
            if constexpr (IS_Q8_0) w_base = ((const block_q8_0 *)segs.W[s]) + (size_t)gn * n_blk;
            else                   w_base = ((const block_q4_0 *)segs.W[s]) + (size_t)gn * n_blk;
        }
    } else {
        n0 = n_tile * 128;
        if (n0 >= N) return;
        const int gn = n0 + r_ld;
        if (gn < N) {
            if constexpr (IS_Q8_0) w_base = ((const block_q8_0 *)Wg_raw) + (size_t)gn * n_blk;
            else                   w_base = ((const block_q4_0 *)Wg_raw) + (size_t)gn * n_blk;
        }
    }

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int gm_ld = m0 + r_ld;
    const bool m_ok = (gm_ld < M);
    const size_t x_tile_blk = (size_t)m_tile * (size_t)n_blk;
    const int8_t * x_qs_base = X_qs + (x_tile_blk << 12) + ((size_t)r_ld << 5);
    const float *  x_d_base  = X_d  + (x_tile_blk << 7) + r_ld;

    // 8-byte XOR swizzle: 0 bank conflicts on both ds_store_b64 and ds_load_b64!
    const int swz_ld = (r_ld >> 1) & 7;
    const int c0_swz = ((sb_ld * 4 + 0) ^ swz_ld) * 8;
    const int c1_swz = ((sb_ld * 4 + 1) ^ swz_ld) * 8;
    const int c2_swz = ((sb_ld * 4 + 2) ^ swz_ld) * 8;
    const int c3_swz = ((sb_ld * 4 + 3) ^ swz_ld) * 8;

    const int swz_rd = lane_i >> 1;
    const int b_row0 = GATE_UP ? (wn * 16 + lane_i) : (wn * 32 + lane_i);
    const int b_row1 = GATE_UP ? (64 + wn * 16 + lane_i) : (wn * 32 + 16 + lane_i);

    auto load_step = [&](int ib, uint4 & x0, uint4 & x1, float & xd,
                         uint4 & w0, uint4 & w1, uint16_t & wd_raw) __attribute__((always_inline)) {
        const int kb = ib + sb_ld;
        if (kb < n_blk) {
            if (m_ok) {
                const int8_t * xp = x_qs_base + ((size_t)kb << 12);
                x0 = *(const uint4 *)(xp + 0);
                x1 = *(const uint4 *)(xp + 16);
                xd = x_d_base[(size_t)kb << 7];
            } else {
                x0 = make_uint4(0, 0, 0, 0);
                x1 = make_uint4(0, 0, 0, 0);
                xd = 0.0f;
            }
            if (w_base) {
                if constexpr (IS_Q8_0) {
                    const block_q8_0 & wb = ((const block_q8_0 *)w_base)[kb];
                    w0 = load_u128_fast(wb.qs + 0);
                    w1 = load_u128_fast(wb.qs + 16);
                    wd_raw = wb.d;
                } else {
                    const block_q4_0 & wb = ((const block_q4_0 *)w_base)[kb];
                    w0 = load_u128_fast(wb.qs);
                    w1 = make_uint4(0, 0, 0, 0);
                    wd_raw = wb.d;
                }
            } else {
                w0 = make_uint4(0, 0, 0, 0);
                w1 = make_uint4(0, 0, 0, 0);
                wd_raw = 0;
            }
        } else {
            x0 = make_uint4(0, 0, 0, 0); x1 = make_uint4(0, 0, 0, 0); xd = 0.0f;
            w0 = make_uint4(0, 0, 0, 0); w1 = make_uint4(0, 0, 0, 0); wd_raw = 0;
        }
    };

    auto store_lds = [&](int buf, const uint4 & x0, const uint4 & x1, float xd,
                         const uint4 & w0, const uint4 & w1, uint16_t wd_raw) __attribute__((always_inline)) {
        *(uint2 *)&smem.g.x_sh[buf][r_ld][c0_swz] = make_uint2(x0.x, x0.y);
        *(uint2 *)&smem.g.x_sh[buf][r_ld][c1_swz] = make_uint2(x0.z, x0.w);
        *(uint2 *)&smem.g.x_sh[buf][r_ld][c2_swz] = make_uint2(x1.x, x1.y);
        *(uint2 *)&smem.g.x_sh[buf][r_ld][c3_swz] = make_uint2(x1.z, x1.w);
        x_d_sh[buf][sb_ld][r_ld] = xd;
        w_d_sh[buf][sb_ld][r_ld] = fp16_to_fp32(wd_raw);

        if constexpr (IS_Q8_0) {
            *(uint2 *)&smem.g.w_sh[buf][r_ld][c0_swz] = make_uint2(w0.x, w0.y);
            *(uint2 *)&smem.g.w_sh[buf][r_ld][c1_swz] = make_uint2(w0.z, w0.w);
            *(uint2 *)&smem.g.w_sh[buf][r_ld][c2_swz] = make_uint2(w1.x, w1.y);
            *(uint2 *)&smem.g.w_sh[buf][r_ld][c3_swz] = make_uint2(w1.z, w1.w);
        } else {
            *(uint2 *)&smem.g.w_sh[buf][r_ld][c0_swz] = make_uint2(q4_0_lo_i8x4(w0.x), q4_0_lo_i8x4(w0.y));
            *(uint2 *)&smem.g.w_sh[buf][r_ld][c1_swz] = make_uint2(q4_0_lo_i8x4(w0.z), q4_0_lo_i8x4(w0.w));
            *(uint2 *)&smem.g.w_sh[buf][r_ld][c2_swz] = make_uint2(q4_0_hi_i8x4(w0.x), q4_0_hi_i8x4(w0.y));
            *(uint2 *)&smem.g.w_sh[buf][r_ld][c3_swz] = make_uint2(q4_0_hi_i8x4(w0.z), q4_0_hi_i8x4(w0.w));
        }
    };

    auto run_wmma_step = [&](int buf) __attribute__((always_inline)) {
        #pragma nounroll
        for (int sb = 0; sb < 2; ++sb) {
            const int k0 = ((sb * 4 + 0 + lane_h) ^ swz_rd) * 8;
            const int k1 = ((sb * 4 + 2 + lane_h) ^ swz_rd) * 8;
            int32x2_t b0[2], b1[2];
            b0[0] = load_i8x8_lds(&smem.g.w_sh[buf][b_row0][k0]);
            b1[0] = load_i8x8_lds(&smem.g.w_sh[buf][b_row0][k1]);
            b0[1] = load_i8x8_lds(&smem.g.w_sh[buf][b_row1][k0]);
            b1[1] = load_i8x8_lds(&smem.g.w_sh[buf][b_row1][k1]);
            const float wd0 = w_d_sh[buf][sb][b_row0];
            const float wd1 = w_d_sh[buf][sb][b_row1];

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int rm = wm * 64 + mi * 16 + lane_i;
                const int32x2_t a0 = load_i8x8_lds(&smem.g.x_sh[buf][rm][k0]);
                const int32x2_t a1 = load_i8x8_lds(&smem.g.x_sh[buf][rm][k1]);
                const int mb = wm * 64 + mi * 16 + lane_h * 8;

                int32x8_t id0 = {0, 0, 0, 0, 0, 0, 0, 0};
                int32x8_t id1 = {0, 0, 0, 0, 0, 0, 0, 0};
                id0 = wmma_i32_16x16x16_iu8<true, true>(a0, b0[0], id0);
                id1 = wmma_i32_16x16x16_iu8<true, true>(a0, b0[1], id1);
                id0 = wmma_i32_16x16x16_iu8<true, true>(a1, b1[0], id0);
                id1 = wmma_i32_16x16x16_iu8<true, true>(a1, b1[1], id1);

                float xd[8];
                #pragma unroll
                for (int l = 0; l < 8; ++l) xd[l] = x_d_sh[buf][sb][mb + l];

                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float s0 = wd0 * xd[l];
                    const float s1 = wd1 * xd[l];
                    acc[mi][0][l] += (float)id0[l] * s0;
                    acc[mi][1][l] += (float)id1[l] * s1;
                }
            }
        }
    };

    // Prologue: load blocks 0..1 -> buf 0
    {
        uint4 x0, x1, w0, w1;
        float xd; uint16_t wd_raw;
        load_step(0, x0, x1, xd, w0, w1, wd_raw);
        store_lds(0, x0, x1, xd, w0, w1, wd_raw);
    }
    lds_barrier();

    #pragma nounroll
    for (int ib = 0; ib < n_blk; ib += 2) {
        const int buf  = (ib >> 1) & 1;
        const int nbuf = buf ^ 1;
        const int nib  = ib + 2;
        uint4 x0, x1, w0, w1;
        float xd = 0.0f; uint16_t wd_raw = 0;
        if (nib < n_blk) load_step(nib, x0, x1, xd, w0, w1, wd_raw);
        run_wmma_step(buf);
        if (nib < n_blk) {
            store_lds(nbuf, x0, x1, xd, w0, w1, wd_raw);
            lds_barrier();
        }
    }

    if constexpr (GATE_UP) {
        // Reuse 32 KiB LDS as h_sh[128][64] so each wave32 quantizes 32-elem blocks directly to SoA Tiled Q8!
        lds_barrier();
        const int lc = wn * 16 + lane_i; // 0..63
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r_in = wm * 64 + mi * 16 + lane_h * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                smem.h_sh[r_in + l][lc] = gelu_tanh_f32(acc[mi][0][l]) * acc[mi][1][l];
            }
        }
        lds_barrier();
        const int n_blk_n = N >> 5;
        const int kb0 = n0 >> 5;
        const size_t tile_blk_n = (size_t)m_tile * (size_t)n_blk_n;
        #pragma unroll
        for (int ri = 0; ri < 16; ++ri) {
            const int r = wid * 16 + ri;
            if (m0 + r >= M) break;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int kb = kb0 + b;
                if (kb >= n_blk_n) continue;
                const float v = smem.h_sh[r][b * 32 + lane];
                const size_t blk = tile_blk_n + (size_t)kb;
                wave32_store_q8_soa(v, H_qs_out + (blk << 12) + ((size_t)r << 5), H_d_out + (blk << 7) + r);
            }
        }
    } else {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
            if (col_n >= N) continue;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int row_m = mb + l;
                    if (row_m < M) Y[(size_t)row_m * N + col_n] = acc[mi][ni][l];
                }
            }
        }
    }
}

bool launch_gemm_wmma_q32_i8_fast(
    hipStream_t stream, GGMLType wtype, const void * W,
    const void * X_q8_soa, float * Y, int32_t M, int32_t N, int32_t K, bool swizzle) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
    if (wtype != GGMLType::Q4_0 && wtype != GGMLType::Q8_0) return false;
    const int8_t * x_qs = nullptr; const float * x_d = nullptr;
    g4_q8_soa_ptrs_const(X_q8_soa, M, K, x_qs, x_d);
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    const dim3 block(256);
    const G4F16xSegs dummy{};
    if (wtype == GGMLType::Q4_0) {
        k_gemm_wmma_q32_i8<false, false, false><<<grid, block, 0, stream>>>(
            dummy, W, nullptr, Y, nullptr, nullptr, x_qs, x_d, M, N, K, swizzle);
    } else {
        k_gemm_wmma_q32_i8<true, false, false><<<grid, block, 0, stream>>>(
            dummy, W, nullptr, Y, nullptr, nullptr, x_qs, x_d, M, N, K, swizzle);
    }
    return true;
}

bool launch_gemm_wmma_q32_i8_multi(
    hipStream_t stream, GGMLType wtype,
    const void * W0, int32_t N0, float * Y0,
    const void * W1, int32_t N1, float * Y1,
    const void * W2, int32_t N2, float * Y2,
    const void * X_q8_soa, int32_t M, int32_t K, bool swizzle) {
    if (M <= 0 || K <= 0 || (K & 31) != 0) return false;
    if (wtype != GGMLType::Q4_0 && wtype != GGMLType::Q8_0) return false;
    G4F16xSegs segs{};
    int total_tiles = 0;
    auto add_seg = [&](const void * W, int32_t N, float * Y) {
        if (!W || N <= 0 || !Y) return;
        const int idx = segs.n_segs++;
        segs.W[idx] = W; segs.N[idx] = N; segs.Y[idx] = Y;
        total_tiles += (N + 127) / 128;
        segs.tile_end[idx] = total_tiles;
    };
    add_seg(W0, N0, Y0);
    add_seg(W1, N1, Y1);
    add_seg(W2, N2, Y2);
    if (segs.n_segs == 0 || total_tiles == 0) return false;
    const int8_t * x_qs = nullptr; const float * x_d = nullptr;
    g4_q8_soa_ptrs_const(X_q8_soa, M, K, x_qs, x_d);
    const dim3 grid(total_tiles, (M + 127) / 128);
    const dim3 block(256);
    if (wtype == GGMLType::Q4_0) {
        k_gemm_wmma_q32_i8<false, false, true><<<grid, block, 0, stream>>>(
            segs, nullptr, nullptr, nullptr, nullptr, nullptr, x_qs, x_d, M, 0, K, swizzle);
    } else {
        k_gemm_wmma_q32_i8<true, false, true><<<grid, block, 0, stream>>>(
            segs, nullptr, nullptr, nullptr, nullptr, nullptr, x_qs, x_d, M, 0, K, swizzle);
    }
    return true;
}

bool launch_gemm_wmma_q32_i8_geglu(
    hipStream_t stream, GGMLType wtype,
    const void * Wg, const void * Wu,
    const void * X_q8_soa, void * H_q8_soa_out,
    int32_t M, int32_t N, int32_t K, bool swizzle) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 || (N & 31) != 0) return false;
    if (wtype != GGMLType::Q4_0 && wtype != GGMLType::Q8_0) return false;
    const int8_t * x_qs = nullptr; const float * x_d = nullptr;
    g4_q8_soa_ptrs_const(X_q8_soa, M, K, x_qs, x_d);
    int8_t * h_qs = nullptr; float * h_d = nullptr;
    g4_q8_soa_ptrs(H_q8_soa_out, M, N, h_qs, h_d);
    const dim3 grid((N + 63) / 64, (M + 127) / 128);
    const dim3 block(256);
    const G4F16xSegs dummy{};
    if (wtype == GGMLType::Q4_0) {
        k_gemm_wmma_q32_i8<false, true, false><<<grid, block, 0, stream>>>(
            dummy, Wg, Wu, nullptr, h_qs, h_d, x_qs, x_d, M, N, K, swizzle);
    } else {
        k_gemm_wmma_q32_i8<true, true, false><<<grid, block, 0, stream>>>(
            dummy, Wg, Wu, nullptr, h_qs, h_d, x_qs, x_d, M, N, K, swizzle);
    }
    return true;
}

// ============================================================================
// Phase 2D Fast Prefill: Double-Buffered, XOR-Swizzled FP8-X WMMA GEMM
//   - RDNA 4 v_wmma_f32_16x16x16_fp8_fp8 (8 cycles = 2x FP16 rate, FP32 acc!)
//   - Native hardware v_cvt_pk_fp8_f32 for Q4_K/Q6_K -> FP8 E4M3 dequantization
//   - BM=128, BN=128, BK=64 in 32 KiB double-buffered LDS (4 WGs/WGP, HALF barriers!)
//   - Per-row W prescale & per-row X scale applied ONCE at epilogue (zero inner-loop overhead!)
// ============================================================================

__device__ __forceinline__ int32x2_t load_fp8x8_lds(const uint8_t * p) {
    int32x2_t v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

__device__ __forceinline__ uint32_t q4k_lo4_to_fp8(uint32_t w, float d, float m) {
    const float f0 = __fmaf_rn((float)( w        & 0xFu), d, -m);
    const float f1 = __fmaf_rn((float)((w >>  8) & 0xFu), d, -m);
    const float f2 = __fmaf_rn((float)((w >> 16) & 0xFu), d, -m);
    const float f3 = __fmaf_rn((float)((w >> 24) & 0xFu), d, -m);
    uint32_t u = 0;
    u = cvt_pk_fp8_f32(f0, f1, u, false);
    u = cvt_pk_fp8_f32(f2, f3, u, true);
    return u;
}

__device__ __forceinline__ uint32_t q4k_hi4_to_fp8(uint32_t w, float d, float m) {
    const float f0 = __fmaf_rn((float)((w >>  4) & 0xFu), d, -m);
    const float f1 = __fmaf_rn((float)((w >> 12) & 0xFu), d, -m);
    const float f2 = __fmaf_rn((float)((w >> 20) & 0xFu), d, -m);
    const float f3 = __fmaf_rn((float)((w >> 28) & 0xFu), d, -m);
    uint32_t u = 0;
    u = cvt_pk_fp8_f32(f0, f1, u, false);
    u = cvt_pk_fp8_f32(f2, f3, u, true);
    return u;
}

__device__ __forceinline__ uint32_t q6k_4_to_fp8(uint32_t ql_u, uint32_t qh_u, int ql_sh, int qh_sh, float dsc) {
    const uint32_t q = ((ql_u >> ql_sh) & 0x0F0F0F0Fu) | (((qh_u >> qh_sh) & 0x03030303u) << 4);
    const float f0 = (float)((int)( q        & 0x3Fu) - 32) * dsc;
    const float f1 = (float)((int)((q >>  8) & 0x3Fu) - 32) * dsc;
    const float f2 = (float)((int)((q >> 16) & 0x3Fu) - 32) * dsc;
    const float f3 = (float)((int)((q >> 24) & 0x3Fu) - 32) * dsc;
    uint32_t u = 0;
    u = cvt_pk_fp8_f32(f0, f1, u, false);
    u = cvt_pk_fp8_f32(f2, f3, u, true);
    return u;
}

__global__ __launch_bounds__(256) void k_gemm_wmma_q4_K_fp8x(
    const block_q4_K * __restrict__ W,
    const float * __restrict__ W_ps,
    const uint8_t * __restrict__ X_fp8,
    const float * __restrict__ X_sc,
    float * __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
    __shared__ alignas(16) uint8_t x_sh[2][128][64]; // 16 KiB
    __shared__ alignas(16) uint8_t w_sh[2][128][64]; // 16 KiB -> 32 KiB (4 WGs/WGP!)

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;
    const int wn     = wid & 3;

    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 128;
    if (n0 >= N || m0 >= M) return;

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_sb_k   = K >> 8;
    const int n_pairs  = n_sb_k * 4;
    const int r_ld     = tid >> 1;
    const int h_ld     = tid & 1;
    const int gm_ld    = m0 + r_ld;
    const int gn_ld    = n0 + r_ld;
    const int r_ld_swz = (r_ld >> 1) & 3;
    const int c_lo_off = (h_ld ^ r_ld_swz) * 16;
    const int c_hi_off = ((2 + h_ld) ^ r_ld_swz) * 16;
    const int r_rd_swz = (lane_i >> 1) & 3;

    const uint8_t * x_row    = (gm_ld < M) ? (X_fp8 + (size_t)gm_ld * K) : nullptr;
    const block_q4_K * w_row = (gn_ld < N) ? (W + (size_t)gn_ld * n_sb_k) : nullptr;
    const float w_ps         = (gn_ld < N && W_ps) ? W_ps[gn_ld] : 64.0f;

    auto decode_scales = [&](const uint4 & hdr, int p, float & d0, float & m0f, float & d1, float & m1f) __attribute__((always_inline)) {
        const float dw   = fp16_to_fp32((uint16_t)(hdr.x & 0xFFFFu)) * w_ps;
        const float dmin = fp16_to_fp32((uint16_t)(hdr.x >> 16)) * w_ps;
        uint32_t sc0, mm0, sc1, mm1;
        if (p < 2) {
            const int sh0 = p * 16, sh1 = sh0 + 8;
            sc0 = (hdr.y >> sh0) & 63u; sc1 = (hdr.y >> sh1) & 63u;
            mm0 = (hdr.z >> sh0) & 63u; mm1 = (hdr.z >> sh1) & 63u;
        } else {
            const int sh0 = (p - 2) * 16, sh1 = sh0 + 8;
            sc0 = ((hdr.w >> sh0) & 0xFu)       | (((hdr.y >> (sh0 + 6)) & 3u) << 4);
            sc1 = ((hdr.w >> sh1) & 0xFu)       | (((hdr.y >> (sh1 + 6)) & 3u) << 4);
            mm0 = ((hdr.w >> (sh0 + 4)) & 0xFu) | (((hdr.z >> (sh0 + 6)) & 3u) << 4);
            mm1 = ((hdr.w >> (sh1 + 4)) & 0xFu) | (((hdr.z >> (sh1 + 6)) & 3u) << 4);
        }
        d0 = dw * (float)sc0; m0f = dmin * (float)mm0;
        d1 = dw * (float)sc1; m1f = dmin * (float)mm1;
    };
    auto load_x_pair = [&](int p_idx, uint4 & xl, uint4 & xh) __attribute__((always_inline)) {
        if (x_row) {
            const uint8_t * xp = x_row + (size_t)p_idx * 64 + h_ld * 16;
            xl = *(const uint4 *)(xp + 0);
            xh = *(const uint4 *)(xp + 32);
        } else {
            xl = make_uint4(0, 0, 0, 0);
            xh = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_pair = [&](int buf, const uint4 & qv, const uint4 & xl, const uint4 & xh,
                          float d0, float m0f, float d1, float m1f) __attribute__((always_inline)) {
        uint4 wl, wh;
        wl.x = q4k_lo4_to_fp8(qv.x, d0, m0f); wl.y = q4k_lo4_to_fp8(qv.y, d0, m0f);
        wl.z = q4k_lo4_to_fp8(qv.z, d0, m0f); wl.w = q4k_lo4_to_fp8(qv.w, d0, m0f);
        wh.x = q4k_hi4_to_fp8(qv.x, d1, m1f); wh.y = q4k_hi4_to_fp8(qv.y, d1, m1f);
        wh.z = q4k_hi4_to_fp8(qv.z, d1, m1f); wh.w = q4k_hi4_to_fp8(qv.w, d1, m1f);
        *(uint4 *)&w_sh[buf][r_ld][c_lo_off] = wl;
        *(uint4 *)&w_sh[buf][r_ld][c_hi_off] = wh;
        *(uint4 *)&x_sh[buf][r_ld][c_lo_off] = xl;
        *(uint4 *)&x_sh[buf][r_ld][c_hi_off] = xh;
    };
    auto run_wmma = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            const int k_off = (kh ^ r_rd_swz) * 16 + lane_h * 8;
            int32x2_t a_f[4], b_f[2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_f[mi] = load_fp8x8_lds(&x_sh[buf][wm * 64 + mi * 16 + lane_i][k_off]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) b_f[ni] = load_fp8x8_lds(&w_sh[buf][wn * 32 + ni * 16 + lane_i][k_off]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = wmma_f32_16x16x16_fp8(a_f[mi], b_f[ni], acc[mi][ni]);
        }
    };

    uint4 hdr = w_row ? *(const uint4 *)&w_row[0] : make_uint4(0, 0, 0, 0);
    uint4 qv  = w_row ? load_u128_fast(w_row[0].qs + h_ld * 16) : make_uint4(0, 0, 0, 0);
    uint4 xl, xh;
    load_x_pair(0, xl, xh);
    float d0, m0f, d1, m1f;
    decode_scales(hdr, 0, d0, m0f, d1, m1f);
    store_pair(0, qv, xl, xh, d0, m0f, d1, m1f);
    __syncthreads();

    int buf = 0;
    for (int p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int np = p_idx + 1;
        uint4 nxl = make_uint4(0, 0, 0, 0), nxh = make_uint4(0, 0, 0, 0);
        uint4 nhdr = hdr, nqv = make_uint4(0, 0, 0, 0);
        if (np < n_pairs) {
            load_x_pair(np, nxl, nxh);
            const int nib = np >> 2, np_mod = np & 3;
            if (w_row) {
                if (np_mod == 0) nhdr = *(const uint4 *)&w_row[nib];
                nqv = load_u128_fast(w_row[nib].qs + np_mod * 32 + h_ld * 16);
            }
        }
        run_wmma(buf);
        if (np < n_pairs) {
            hdr = nhdr;
            decode_scales(hdr, np & 3, d0, m0f, d1, m1f);
            store_pair(buf ^ 1, nqv, nxl, nxh, d0, m0f, d1, m1f);
        }
        buf ^= 1;
        __syncthreads();
    }

    float inv_w[2];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
        inv_w[ni] = (col_n < N) ? (W_ps ? (1.0f / W_ps[col_n]) : (1.0f / 64.0f)) : 0.0f;
    }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
        float xsc[8];
        #pragma unroll
        for (int l = 0; l < 8; ++l) xsc[l] = (mb + l < M) ? X_sc[mb + l] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
            if (col_n >= N) continue;
            const float iw = inv_w[ni];
            #pragma unroll
            for (int l = 0; l < 8; ++l)
                if (mb + l < M) Y[(size_t)(mb + l) * N + col_n] = acc[mi][ni][l] * (xsc[l] * iw);
        }
    }
}

__global__ __launch_bounds__(256) void k_gemm_wmma_q6_K_fp8x(
    const block_q6_K * __restrict__ W,
    const float * __restrict__ W_ps,
    const uint8_t * __restrict__ X_fp8,
    const float * __restrict__ X_sc,
    float * __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
    __shared__ alignas(16) uint8_t x_sh[2][128][64]; // 16 KiB
    __shared__ alignas(16) uint8_t w_sh[2][128][64]; // 16 KiB -> 32 KiB (4 WGs/WGP!)

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;
    const int wn     = wid & 3;

    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 128;
    if (n0 >= N || m0 >= M) return;

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_sb_k   = K >> 8;
    const int n_pairs  = n_sb_k * 4;
    const int r_ld     = tid >> 1;
    const int h_ld     = tid & 1;
    const int gm_ld    = m0 + r_ld;
    const int gn_ld    = n0 + r_ld;
    const int r_ld_swz = (r_ld >> 1) & 3;
    const int c_lo_off = (h_ld ^ r_ld_swz) * 16;
    const int c_hi_off = ((2 + h_ld) ^ r_ld_swz) * 16;
    const int r_rd_swz = (lane_i >> 1) & 3;

    const uint8_t * x_row    = (gm_ld < M) ? (X_fp8 + (size_t)gm_ld * K) : nullptr;
    const block_q6_K * w_row = (gn_ld < N) ? (W + (size_t)gn_ld * n_sb_k) : nullptr;
    const float w_ps         = (gn_ld < N && W_ps) ? W_ps[gn_ld] : 64.0f;

    auto load_x_pair = [&](int p_idx, uint4 & xl, uint4 & xh) __attribute__((always_inline)) {
        if (x_row) {
            const uint8_t * xp = x_row + (size_t)p_idx * 64 + h_ld * 16;
            xl = *(const uint4 *)(xp + 0);
            xh = *(const uint4 *)(xp + 32);
        } else {
            xl = make_uint4(0, 0, 0, 0);
            xh = make_uint4(0, 0, 0, 0);
        }
    };
    auto load_w_pair = [&](int p_idx, uint4 & ql_a, uint4 & ql_b, uint4 & qh4,
                           uint16_t & raw_d, int8_t & sc0, int8_t & sc1,
                           int & ql_sh, int & qh_sh0) __attribute__((always_inline)) {
        const int ib     = p_idx >> 2;
        const int p      = p_idx & 3;
        const int half_b = p >> 1;
        const int q_pair = p & 1;
        ql_sh  = q_pair * 4;
        qh_sh0 = q_pair * 4;
        if (w_row) {
            const block_q6_K & wb = w_row[ib];
            __builtin_memcpy(&ql_a, wb.ql + half_b * 64 +  0 + h_ld * 16, 16);
            __builtin_memcpy(&ql_b, wb.ql + half_b * 64 + 32 + h_ld * 16, 16);
            __builtin_memcpy(&qh4,  wb.qh + half_b * 32      + h_ld * 16, 16);
            raw_d = wb.d;
            sc0   = wb.scales[half_b * 8 + q_pair * 4 + 0 + h_ld];
            sc1   = wb.scales[half_b * 8 + q_pair * 4 + 2 + h_ld];
        } else {
            ql_a = make_uint4(0, 0, 0, 0);
            ql_b = make_uint4(0, 0, 0, 0);
            qh4  = make_uint4(0, 0, 0, 0);
            raw_d = 0; sc0 = 0; sc1 = 0;
        }
    };
    auto store_pair = [&](int buf, const uint4 & ql_a, const uint4 & ql_b, const uint4 & qh4,
                          uint16_t raw_d, int8_t sc0, int8_t sc1, int ql_sh, int qh_sh0,
                          const uint4 & xl, const uint4 & xh) __attribute__((always_inline)) {
        const float d_ps = fp16_to_fp32(raw_d) * w_ps;
        const float dsc0 = d_ps * (float)sc0;
        const float dsc1 = d_ps * (float)sc1;
        const int qh_sh1 = qh_sh0 + 2;
        uint4 wl, wh;
        wl.x = q6k_4_to_fp8(ql_a.x, qh4.x, ql_sh, qh_sh0, dsc0);
        wl.y = q6k_4_to_fp8(ql_a.y, qh4.y, ql_sh, qh_sh0, dsc0);
        wl.z = q6k_4_to_fp8(ql_a.z, qh4.z, ql_sh, qh_sh0, dsc0);
        wl.w = q6k_4_to_fp8(ql_a.w, qh4.w, ql_sh, qh_sh0, dsc0);
        wh.x = q6k_4_to_fp8(ql_b.x, qh4.x, ql_sh, qh_sh1, dsc1);
        wh.y = q6k_4_to_fp8(ql_b.y, qh4.y, ql_sh, qh_sh1, dsc1);
        wh.z = q6k_4_to_fp8(ql_b.z, qh4.z, ql_sh, qh_sh1, dsc1);
        wh.w = q6k_4_to_fp8(ql_b.w, qh4.w, ql_sh, qh_sh1, dsc1);
        *(uint4 *)&w_sh[buf][r_ld][c_lo_off] = wl;
        *(uint4 *)&w_sh[buf][r_ld][c_hi_off] = wh;
        *(uint4 *)&x_sh[buf][r_ld][c_lo_off] = xl;
        *(uint4 *)&x_sh[buf][r_ld][c_hi_off] = xh;
    };
    auto run_wmma = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            const int k_off = (kh ^ r_rd_swz) * 16 + lane_h * 8;
            int32x2_t a_f[4], b_f[2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_f[mi] = load_fp8x8_lds(&x_sh[buf][wm * 64 + mi * 16 + lane_i][k_off]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) b_f[ni] = load_fp8x8_lds(&w_sh[buf][wn * 32 + ni * 16 + lane_i][k_off]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = wmma_f32_16x16x16_fp8(a_f[mi], b_f[ni], acc[mi][ni]);
        }
    };

    {
        uint4 ql_a, ql_b, qh4, xl, xh;
        uint16_t raw_d = 0; int8_t sc0 = 0, sc1 = 0; int ql_sh = 0, qh_sh0 = 0;
        load_w_pair(0, ql_a, ql_b, qh4, raw_d, sc0, sc1, ql_sh, qh_sh0);
        load_x_pair(0, xl, xh);
        store_pair(0, ql_a, ql_b, qh4, raw_d, sc0, sc1, ql_sh, qh_sh0, xl, xh);
    }
    __syncthreads();

    int buf = 0;
    for (int p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int np = p_idx + 1;
        uint4 ql_a = make_uint4(0, 0, 0, 0), ql_b = make_uint4(0, 0, 0, 0), qh4 = make_uint4(0, 0, 0, 0);
        uint4 xl = make_uint4(0, 0, 0, 0), xh = make_uint4(0, 0, 0, 0);
        uint16_t raw_d = 0; int8_t sc0 = 0, sc1 = 0; int ql_sh = 0, qh_sh0 = 0;
        if (np < n_pairs) {
            load_w_pair(np, ql_a, ql_b, qh4, raw_d, sc0, sc1, ql_sh, qh_sh0);
            load_x_pair(np, xl, xh);
        }
        run_wmma(buf);
        if (np < n_pairs) {
            store_pair(buf ^ 1, ql_a, ql_b, qh4, raw_d, sc0, sc1, ql_sh, qh_sh0, xl, xh);
        }
        buf ^= 1;
        __syncthreads();
    }

    float inv_w[2];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
        inv_w[ni] = (col_n < N) ? (W_ps ? (1.0f / W_ps[col_n]) : (1.0f / 64.0f)) : 0.0f;
    }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
        float xsc[8];
        #pragma unroll
        for (int l = 0; l < 8; ++l) xsc[l] = (mb + l < M) ? X_sc[mb + l] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
            if (col_n >= N) continue;
            const float iw = inv_w[ni];
            #pragma unroll
            for (int l = 0; l < 8; ++l)
                if (mb + l < M) Y[(size_t)(mb + l) * N + col_n] = acc[mi][ni][l] * (xsc[l] * iw);
        }
    }
}

bool launch_gemm_wmma_fp8x_fast(
    hipStream_t stream, GGMLType wtype, const void * W, const float * W_ps,
    const uint8_t * X_fp8, const float * X_sc, float * Y, int32_t M, int32_t N, int32_t K) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return false;
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    const dim3 block(256);
    switch (wtype) {
        case GGMLType::Q4_K:
            k_gemm_wmma_q4_K_fp8x<<<grid, block, 0, stream>>>((const block_q4_K *)W, W_ps, X_fp8, X_sc, Y, M, N, K);
            return true;
        case GGMLType::Q6_K:
            k_gemm_wmma_q6_K_fp8x<<<grid, block, 0, stream>>>((const block_q6_K *)W, W_ps, X_fp8, X_sc, Y, M, N, K);
            return true;
        default:
            return false;
    }
}

bool launch_gemv_q8_1_fast(
    hipStream_t stream, GGMLType wtype, const void * W,
    const block_q8_1 * X_q8, float * Y, int32_t M, int32_t N, int32_t K) {
    if (M <= 0 || M > 4 || N <= 0) return false;
    constexpr int kWarps = 8;
    const dim3 grid((N + kWarps - 1) / kWarps);
    const dim3 block(kWarps * 32);

#define DISPATCH_M(KERNEL, BTYPE) \
    switch (M) { \
        case 1: KERNEL<1><<<grid, block, 0, stream>>>((const BTYPE *)W, X_q8, Y, N, K); return true; \
        case 2: KERNEL<2><<<grid, block, 0, stream>>>((const BTYPE *)W, X_q8, Y, N, K); return true; \
        case 3: KERNEL<3><<<grid, block, 0, stream>>>((const BTYPE *)W, X_q8, Y, N, K); return true; \
        case 4: KERNEL<4><<<grid, block, 0, stream>>>((const BTYPE *)W, X_q8, Y, N, K); return true; \
        default: return false; \
    }

    switch (wtype) {
        case GGMLType::Q4_K: DISPATCH_M(k_gemv_q4_K_sdot4, block_q4_K);
        case GGMLType::Q6_K: DISPATCH_M(k_gemv_q6_K_sdot4, block_q6_K);
        case GGMLType::Q4_0: DISPATCH_M(k_gemv_q4_0_sdot4, block_q4_0);
        case GGMLType::Q8_0: DISPATCH_M(k_gemv_q8_0_sdot4, block_q8_0);
        default: break;
    }
#undef DISPATCH_M
    if (!reads_blocks(wtype, K)) return false;
    const BlockMatrix one{wtype, W, N, Y};
    launch_block_rows(stream, &one, 1, X_q8, M, K);
    return true;
}

bool launch_gemv_multi_q8_1_fast(
    hipStream_t stream, GGMLType wtype,
    const void * W0, int32_t N0, float * Y0,
    const void * W1, int32_t N1, float * Y1,
    const void * W2, int32_t N2, float * Y2,
    const block_q8_1 * X_q8, int32_t M, int32_t K) {
    if (M <= 0 || M > 4 || N0 <= 0 || N1 <= 0) return false;
    if (wtype != GGMLType::Q4_K) {
        if (native_blocks(wtype) || !reads_blocks(wtype, K)) return false;
        const BlockMatrix all[3] = {{wtype, W0, N0, Y0}, {wtype, W1, N1, Y1}, {wtype, W2, N2, Y2}};
        launch_block_rows(stream, all, W2 ? 3 : 2, X_q8, M, K);
        return true;
    }
    const int32_t Ntot = N0 + N1 + N2;
    constexpr int kWarps = 8;
    const dim3 grid((Ntot + kWarps - 1) / kWarps);
    const dim3 block(kWarps * 32);
    switch (M) {
        case 1: k_gemv_multi_q4_K_sdot4<1><<<grid, block, 0, stream>>>((const block_q4_K *)W0, N0, Y0, (const block_q4_K *)W1, N1, Y1, (const block_q4_K *)W2, N2, Y2, X_q8, K); return true;
        case 2: k_gemv_multi_q4_K_sdot4<2><<<grid, block, 0, stream>>>((const block_q4_K *)W0, N0, Y0, (const block_q4_K *)W1, N1, Y1, (const block_q4_K *)W2, N2, Y2, X_q8, K); return true;
        case 3: k_gemv_multi_q4_K_sdot4<3><<<grid, block, 0, stream>>>((const block_q4_K *)W0, N0, Y0, (const block_q4_K *)W1, N1, Y1, (const block_q4_K *)W2, N2, Y2, X_q8, K); return true;
        case 4: k_gemv_multi_q4_K_sdot4<4><<<grid, block, 0, stream>>>((const block_q4_K *)W0, N0, Y0, (const block_q4_K *)W1, N1, Y1, (const block_q4_K *)W2, N2, Y2, X_q8, K); return true;
        default: return false;
    }
}

bool launch_gemv_gate_up_geglu_q8_1_fast(
    hipStream_t stream, GGMLType wtype,
    const void * W_gate, const void * W_up,
    const block_q8_1 * X_q8, block_q8_1 * q8_out,
    int32_t M, int32_t N, int32_t K) {
    if (M <= 0 || M > 4 || N <= 0 || (N % 32) != 0) return false;
    const dim3 grid(N / 32);
    const dim3 block(256);
    if (wtype == GGMLType::Q4_K) {
        switch (M) {
            case 1: k_gemv_gate_up_geglu_q4_K<1><<<grid, block, 0, stream>>>((const block_q4_K *)W_gate, (const block_q4_K *)W_up, X_q8, q8_out, N, K); return true;
            case 2: k_gemv_gate_up_geglu_q4_K<2><<<grid, block, 0, stream>>>((const block_q4_K *)W_gate, (const block_q4_K *)W_up, X_q8, q8_out, N, K); return true;
            case 3: k_gemv_gate_up_geglu_q4_K<3><<<grid, block, 0, stream>>>((const block_q4_K *)W_gate, (const block_q4_K *)W_up, X_q8, q8_out, N, K); return true;
            case 4: k_gemv_gate_up_geglu_q4_K<4><<<grid, block, 0, stream>>>((const block_q4_K *)W_gate, (const block_q4_K *)W_up, X_q8, q8_out, N, K); return true;
            default: return false;
        }
    }
    if (wtype == GGMLType::Q4_0) {
        switch (M) {
            case 1: k_gemv_gate_up_geglu_q4_0<1><<<grid, block, 0, stream>>>((const block_q4_0 *)W_gate, (const block_q4_0 *)W_up, X_q8, q8_out, N, K); return true;
            case 2: k_gemv_gate_up_geglu_q4_0<2><<<grid, block, 0, stream>>>((const block_q4_0 *)W_gate, (const block_q4_0 *)W_up, X_q8, q8_out, N, K); return true;
            case 3: k_gemv_gate_up_geglu_q4_0<3><<<grid, block, 0, stream>>>((const block_q4_0 *)W_gate, (const block_q4_0 *)W_up, X_q8, q8_out, N, K); return true;
            case 4: k_gemv_gate_up_geglu_q4_0<4><<<grid, block, 0, stream>>>((const block_q4_0 *)W_gate, (const block_q4_0 *)W_up, X_q8, q8_out, N, K); return true;
            default: return false;
        }
    }
    if (!reads_blocks(wtype, K)) return false;
    launch_block_glu(stream, wtype, W_gate, wtype, W_up, X_q8, q8_out, M, N, K, false);
    return true;
}

// Decode attention kernel version: G4_FD_VER=1 -> v1 token-serial kernels, default 2 -> WMMA (D512).
// g_fd_version_override (>0) wins; used by tools/fd_bench to A/B in-process.
int g_fd_version_override = 0;
static int fd_decode_version() {
    if (g_fd_version_override > 0) return g_fd_version_override;
    static const int v = [] {
        const char * e = std::getenv("G4_FD_VER");
        return (e && std::atoi(e) > 0) ? std::atoi(e) : 2;
    }();
    return v;
}

// Blocks of `fn` resident at once on the current device (occupancy x WGPs), cached per thread.
static int fd_resident_capacity(const void * fn, int threads) {
    struct Ent { int dev; const void * fn; int cap; };
    thread_local Ent cache[16];
    thread_local int n_cache = 0;
    int dev = 0;
    (void)hipGetDevice(&dev);
    for (int i = 0; i < n_cache; ++i) {
        if (cache[i].dev == dev && cache[i].fn == fn) return cache[i].cap;
    }
    int per_mp = 0, mps = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_mp, fn, threads, 0) != hipSuccess || per_mp <= 0) per_mp = 1;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || mps <= 0) mps = 16;
    const int cap = per_mp * mps;
    if (n_cache < 16) cache[n_cache++] = Ent{dev, fn, cap};
    return cap;
}

struct FdArgs {
    const float * Q; const int8_t * K_qs; const uint16_t * K_d; const int8_t * V_qs; const uint16_t * V_d;
    const float * k_norm_w; const float * rope_freqs; const int32_t * positions; float * partial; float * O;
    block_q8_1 * O_q8;
    int32_t n_head_q, n_head_kv, cache_capacity, kv_max_pos; const int32_t * kv_max_pos_dev; float freq_base;
};

// v2 split policy: fill the device exactly once (resident blocks / kv heads); a second partial
// round of blocks costs a whole extra block time. Short contexts keep >= 32 tokens per split.
// forced_splits (graph capture) only means "length-independent": the cap is used as-is.
template <int D, int G, bool SV, int MT>
static bool launch_fd_v2(hipStream_t stream, const FdArgs & a, int32_t M, int32_t swa_window,
                         int32_t eff_len, int32_t max_splits, int32_t forced_splits) {
    const auto kern = k_flash_decode_wmma<D, G, SV, MT>;
    const int cap = fd_resident_capacity((const void *)kern, D / 2);
    int32_t n_splits = max(1, cap / a.n_head_kv);
    if (forced_splits <= 0) n_splits = min(n_splits, max(1, eff_len / 32));
    n_splits = max(1, min(n_splits, max_splits));
    kern<<<dim3(a.n_head_kv, n_splits), dim3(D / 2), 0, stream>>>(
        a.Q, a.K_qs, a.K_d, a.V_qs, a.V_d, a.k_norm_w, a.rope_freqs, a.positions, a.partial, a.O,
        a.n_head_q, a.n_head_kv, a.cache_capacity, swa_window, a.kv_max_pos, a.kv_max_pos_dev, a.freq_base, n_splits, {});
    if (n_splits > 1) {
        k_flash_decode_merge_v2<<<dim3(a.n_head_q, M, D / 128), dim3(128), 0, stream>>>(
            a.partial, a.O, a.O_q8, M, a.n_head_q, D, n_splits, 0);
        return (a.O_q8 != nullptr);
    }
    return false;
}

// Verify (MTP) split policy, shared by launch_fd_verify and flash_decode_verify_graph_stable so the
// graph-replay predicate can never drift from what eager launches compute.
template <int D, int G, bool SV>
static int fd_verify_cap(int32_t n_head_kv) {
    const auto decode = k_flash_decode_wmma<D, G, SV, 1>;
    return max(1, fd_resident_capacity((const void *)decode, D / 2) / n_head_kv);
}

static int fd_verify_row_splits(int cap, int32_t max_splits, int32_t swa_window, int32_t pos) {
    const int depth = swa_window > 0 ? min(pos + 1, swa_window) : pos + 1;
    return max(1, min(min(cap, max_splits), depth / 32));
}

template <int D, int G, bool SV>
static bool launch_fd_verify(hipStream_t stream, const FdArgs & a, int32_t M, int32_t swa_window,
                             int32_t max_splits, const int32_t* positions) {
    // Keep the M=1 WMMA and Split-K partition for each causal row, but submit
    // all rows in one grid. Longer rows can use splits that shorter rows omit.
    // Every row is clamped by its own device position; kv_max_pos(_dev) >= every row position, so the clamp
    // is inert. Graph capture passes kv_max_pos_dev (G4StepArgs) so no stale scalar is ever replayed.
    const auto kern = k_flash_decode_wmma<D, G, SV, 1, true>;
    const int cap = fd_verify_cap<D, G, SV>(a.n_head_kv);
    const auto splits_at = [&](int row) {
        if (row >= M) return 1;
        return fd_verify_row_splits(cap, max_splits, swa_window, positions[row]);
    };
    const int4 splits{splits_at(0), splits_at(1), splits_at(2), splits_at(3)};
    const int shared_splits = max(max(splits.x, splits.y), max(splits.z, splits.w));
    if constexpr (D == 512) { // A row fills only G of the 16 rows of a tile.
        constexpr int kShare = G >= 8 ? 2 : 4;
        bool alike = M > 1 && swa_window <= 0 && shared_splits > 1 && !a.kv_max_pos_dev; // Graphs replay at other depths.
        const auto chunk = [&](int row) { return (positions[row] + shared_splits) / shared_splits; };
        for (int row = 0; alike && row < M; ++row) alike = splits_at(row) == shared_splits && chunk(row) == chunk(0);
        if (alike) {
            k_flash_decode_wmma<D, G, SV, kShare, true><<<dim3(a.n_head_kv, shared_splits, (M + kShare - 1) / kShare), dim3(D / 2), 0, stream>>>(
                a.Q, a.K_qs, a.K_d, a.V_qs, a.V_d, a.k_norm_w, a.rope_freqs, a.positions, a.partial, a.O,
                a.n_head_q, a.n_head_kv, a.cache_capacity, swa_window, a.kv_max_pos, nullptr, a.freq_base,
                shared_splits, {M, 0, 0, 0});
            k_flash_decode_merge_v2<<<dim3(a.n_head_q, M, D / 128), dim3(128), 0, stream>>>(
                a.partial, a.O, a.O_q8, M, a.n_head_q, D, shared_splits, 0);
            return a.O_q8 != nullptr;
        }
    }
    kern<<<dim3(a.n_head_kv, shared_splits, M), dim3(D / 2), 0, stream>>>(
        a.Q, a.K_qs, a.K_d, a.V_qs, a.V_d, a.k_norm_w, a.rope_freqs, a.positions, a.partial, a.O,
        a.n_head_q, a.n_head_kv, a.cache_capacity, swa_window, a.kv_max_pos, a.kv_max_pos_dev, a.freq_base,
        shared_splits, splits);
    if (shared_splits == 1) return false;
    const unsigned direct_rows = (splits.x == 1) | ((splits.y == 1) << 1) |
                                 ((splits.z == 1) << 2) | ((splits.w == 1) << 3);
    k_flash_decode_merge_v2<<<dim3(a.n_head_q, M, D / 128), dim3(128), 0, stream>>>(
        a.partial, a.O, a.O_q8, M, a.n_head_q, D, shared_splits, direct_rows);
    return a.O_q8 != nullptr;
}

template <int D, int G, bool SV>
static bool launch_fd_v2_m(hipStream_t stream, const FdArgs & a, int32_t M, int32_t swa_window,
                           int32_t eff_len, int32_t max_splits, int32_t forced_splits,
                           const int32_t* verify_positions) {
    if (verify_positions) return launch_fd_verify<D, G, SV>(stream, a, M, swa_window, max_splits, verify_positions);
    switch (M) {
        case 1:  return launch_fd_v2<D, G, SV, 1>(stream, a, M, swa_window, eff_len, max_splits, forced_splits);
        case 2:  return launch_fd_v2<D, G, SV, 2>(stream, a, M, swa_window, eff_len, max_splits, forced_splits);
        case 3:  return launch_fd_v2<D, G, SV, 3>(stream, a, M, swa_window, eff_len, max_splits, forced_splits);
        default: return launch_fd_v2<D, G, SV, 4>(stream, a, M, swa_window, eff_len, max_splits, forced_splits);
    }
}

static bool fd_v2_supported(int32_t head_dim, int gq, bool single_v_k_eq_v) {
    return fd_decode_version() >= 2 &&
           ((head_dim == 512 && (gq == 8 || gq == 4)) ||
            (head_dim == 256 && (gq == 2 || gq == 1) && !single_v_k_eq_v && fd_decode_version() != 3));
}

bool flash_decode_verify_graph_stable(
    int32_t head_dim, int32_t n_head_q, int32_t n_head_kv, bool single_v_k_eq_v,
    int32_t swa_window, int32_t max_splits, const int32_t * positions, int32_t M) {
    if (M <= 0 || M > 4 || n_head_q <= 0 || n_head_kv <= 0 || !positions) return false;
    const int gq = n_head_q / n_head_kv;
    // The non-v2 verify fallback launches one M=1 decode per row with host-scalar kv_max_pos: never capture it.
    if (!fd_v2_supported(head_dim, gq, single_v_k_eq_v)) return false;
    int cap;
    if (head_dim == 512) {
        if (gq == 8) cap = single_v_k_eq_v ? fd_verify_cap<512, 8, true>(n_head_kv) : fd_verify_cap<512, 8, false>(n_head_kv);
        else         cap = single_v_k_eq_v ? fd_verify_cap<512, 4, true>(n_head_kv) : fd_verify_cap<512, 4, false>(n_head_kv);
    } else {
        cap = gq == 2 ? fd_verify_cap<256, 2, false>(n_head_kv) : fd_verify_cap<256, 1, false>(n_head_kv);
    }
    // Depth-independent limit: the split count every row converges to (window-bounded for SWA layers).
    const int limit = fd_verify_row_splits(cap, max_splits, swa_window, swa_window > 0 ? swa_window - 1 : 0x3fffffff);
    for (int32_t row = 0; row < M; ++row) {
        if (fd_verify_row_splits(cap, max_splits, swa_window, positions[row]) != limit) return false;
    }
    return true;
}

bool launch_flash_decode_q8_fast(
    hipStream_t stream, const float * Q,
    const int8_t * K_qs, const uint16_t * K_d,
    const int8_t * V_qs, const uint16_t * V_d,
    const float * k_norm_w, const float * rope_freqs,
    const int32_t * positions_dev, float * scratch_partial, float * O,
    int32_t M, int32_t n_head_q, int32_t n_head_kv, int32_t head_dim,
    int32_t cache_capacity, int32_t swa_window, int32_t kv_max_pos, float freq_base,
    bool single_v_k_eq_v, int32_t max_splits,
    const int32_t * kv_max_pos_dev, int32_t forced_splits, block_q8_1 * O_q8,
    const int32_t * verify_positions) {
    if (M <= 0 || M > 4 || n_head_q <= 0 || n_head_kv <= 0) return false;
    int32_t eff_len = (kv_max_pos >= 0) ? (kv_max_pos + 1) : cache_capacity;
    if (swa_window > 0 && eff_len > swa_window) eff_len = swa_window;

    const int  gq    = n_head_q / n_head_kv;
    const bool fd_v2 = fd_decode_version() >= 2;
    const bool v2_ok = fd_v2_supported(head_dim, gq, single_v_k_eq_v);
    if (v2_ok) {
        const FdArgs a{Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, scratch_partial, O, O_q8,
                       n_head_q, n_head_kv, cache_capacity, kv_max_pos, kv_max_pos_dev, freq_base};
        if (head_dim == 512) {
            if (gq == 8) {
                if (single_v_k_eq_v) return launch_fd_v2_m<512, 8, true >(stream, a, M, swa_window, eff_len, max_splits, forced_splits, verify_positions);
                else                 return launch_fd_v2_m<512, 8, false>(stream, a, M, swa_window, eff_len, max_splits, forced_splits, verify_positions);
            } else {
                if (single_v_k_eq_v) return launch_fd_v2_m<512, 4, true >(stream, a, M, swa_window, eff_len, max_splits, forced_splits, verify_positions);
                else                 return launch_fd_v2_m<512, 4, false>(stream, a, M, swa_window, eff_len, max_splits, forced_splits, verify_positions);
            }
        } else {
            if (gq == 2) return launch_fd_v2_m<256, 2, false>(stream, a, M, swa_window, eff_len, max_splits, forced_splits, verify_positions);
            else         return launch_fd_v2_m<256, 1, false>(stream, a, M, swa_window, eff_len, max_splits, forced_splits, verify_positions);
        }
    }
    if (verify_positions) {
        for (int32_t row = 0; row < M; ++row) {
            const auto offset = (size_t)row * n_head_q * head_dim;
            auto* q8 = O_q8 ? O_q8 + offset / 32 : nullptr;
            const bool wrote_q8 = launch_flash_decode_q8_fast(
                stream, Q + offset, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs,
                positions_dev + row, scratch_partial, O + offset, 1, n_head_q, n_head_kv, head_dim,
                cache_capacity, swa_window, verify_positions[row], freq_base, single_v_k_eq_v, max_splits,
                nullptr, 0, q8);
            if (q8 && !wrote_q8) launch_quantize_q8_1(stream, O + offset, q8, 1, n_head_q * head_dim);
        }
        return O_q8 != nullptr;
    }

    // Aggressive Split-K to saturate all 32 WGPs on 9070 XT & 16 WGPs on 9060 XT!
    int32_t n_splits = 1;
    if (forced_splits > 0) {
        n_splits = min(max_splits, forced_splits);
    } else if (swa_window > 0) {
        // SWA (window=1024, GQA=2): 16 splits gives 80 blocks on 9060, 176 blocks on 9070!
        if (eff_len >= 512)      n_splits = min(max_splits, 16);
        else if (eff_len >= 128) n_splits = min(max_splits, 8);
        else if (eff_len >= 32)  n_splits = min(max_splits, 4);
    } else {
        // Global D512 (GQA=8): 64 splits at 16K+ gives 64 blocks on 9060 (4/WGP), 192 on 9070 (6/WGP)!
        if (eff_len > 16384)     n_splits = min(max_splits, 64);
        else if (eff_len > 4096) n_splits = min(max_splits, 32);
        else if (eff_len > 1024) n_splits = min(max_splits, 16);
        else if (eff_len > 128)  n_splits = min(max_splits, 8);
    }

    const int gqa = n_head_q / n_head_kv;
    const dim3 grid(n_head_kv, n_splits);

#define LAUNCH_D512(G, SV) \
    switch (M) { \
        case 1: k_flash_decode_soa_d512<G, SV, 1><<<grid, dim3(G * 32), 0, stream>>>( \
            Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, scratch_partial, O, \
            n_head_q, n_head_kv, cache_capacity, kv_max_pos, kv_max_pos_dev, freq_base, n_splits); break; \
        case 2: k_flash_decode_soa_d512<G, SV, 2><<<grid, dim3(G * 32), 0, stream>>>( \
            Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, scratch_partial, O, \
            n_head_q, n_head_kv, cache_capacity, kv_max_pos, kv_max_pos_dev, freq_base, n_splits); break; \
        case 3: k_flash_decode_soa_d512<G, SV, 3><<<grid, dim3(G * 32), 0, stream>>>( \
            Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, scratch_partial, O, \
            n_head_q, n_head_kv, cache_capacity, kv_max_pos, kv_max_pos_dev, freq_base, n_splits); break; \
        case 4: k_flash_decode_soa_d512<G, SV, 4><<<grid, dim3(G * 32), 0, stream>>>( \
            Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, scratch_partial, O, \
            n_head_q, n_head_kv, cache_capacity, kv_max_pos, kv_max_pos_dev, freq_base, n_splits); break; \
    }

#define LAUNCH_D256(G) \
    switch (M) { \
        case 1: k_flash_decode_soa_d256<G, 1><<<grid, dim3(G * 32), 0, stream>>>( \
            Q, K_qs, K_d, V_qs, V_d, positions_dev, scratch_partial, O, \
            n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, kv_max_pos_dev, n_splits); break; \
        case 2: k_flash_decode_soa_d256<G, 2><<<grid, dim3(G * 32), 0, stream>>>( \
            Q, K_qs, K_d, V_qs, V_d, positions_dev, scratch_partial, O, \
            n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, kv_max_pos_dev, n_splits); break; \
        case 3: k_flash_decode_soa_d256<G, 3><<<grid, dim3(G * 32), 0, stream>>>( \
            Q, K_qs, K_d, V_qs, V_d, positions_dev, scratch_partial, O, \
            n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, kv_max_pos_dev, n_splits); break; \
        case 4: k_flash_decode_soa_d256<G, 4><<<grid, dim3(G * 32), 0, stream>>>( \
            Q, K_qs, K_d, V_qs, V_d, positions_dev, scratch_partial, O, \
            n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, kv_max_pos_dev, n_splits); break; \
    }


    if (head_dim == 512 && gqa == 8) {
        if (single_v_k_eq_v) { LAUNCH_D512(8, true) } else { LAUNCH_D512(8, false) }
    } else if (head_dim == 512 && gqa == 4) {
        if (single_v_k_eq_v) { LAUNCH_D512(4, true) } else { LAUNCH_D512(4, false) }
    } else if (head_dim == 256 && gqa == 2) {
        LAUNCH_D256(2)
    } else if (head_dim == 256 && gqa == 1) {
        LAUNCH_D256(1)
    }
#undef LAUNCH_D512
#undef LAUNCH_D256

    if (n_splits > 1) {
        if (fd_v2) {
            k_flash_decode_merge_v2<<<dim3(n_head_q, M, head_dim / 128), dim3(128), 0, stream>>>(
                scratch_partial, O, O_q8, M, n_head_q, head_dim, n_splits, 0);
            return (O_q8 != nullptr);
        } else {
            k_flash_decode_merge<<<dim3(n_head_q, M), dim3(256), 0, stream>>>(
                scratch_partial, O, M, n_head_q, head_dim, n_splits);
        }
    }
    return false;
}

// Global D512 (K = V, Q8_0) prefill: MOFU_G4_PREFILL_D512_H4=1 runs four query heads per block over one KV tile, so
// the cache is read and unpacked half as often as with two. Off by default: at the default 1,024-row chunk it is
// 3-7% slower than two heads (it only wins near 256 rows), and -ffast-math reassociates its sums differently, so the
// output differs in the last bits and greedy tokens can change. Without fast-math both variants are bit-identical.
static bool prefill_d512_h4_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("MOFU_G4_PREFILL_D512_H4");
        return v && v[0] == '1';
    }();
    return enabled;
}
// Four heads halve the block count. Below two blocks per WGP (32 WGPs) that would idle WGPs, so short chunks
// keep two heads per block.
constexpr int kPrefillH4MinBlocks = 64;

// MOFU_G4_D512_FAST=0 keeps global D512 prefill on k_flash_prefill_wmma. Both give the same bits.
static bool prefill_d512_panel_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("MOFU_G4_D512_FAST");
        return !v || v[0] != '0';
    }();
    return enabled;
}

static bool launch_flash_prefill_d512_panel(
    hipStream_t stream, const float * Q, const int8_t * V_qs, const uint16_t * V_d, const float * k_norm_w,
    const float * rope_freqs, const int32_t * positions_dev, float * O, int32_t M, int32_t n_head_q,
    int32_t n_head_kv, int32_t cache_capacity, int32_t kv_max_pos, float freq_base, void * scratch, size_t bytes) {
    const size_t state_bytes = (size_t)M * n_head_q * 2 * sizeof(float);
    int32_t keys = kPanelMaxKeys;
    while (keys >= kPanelMinKeys && (size_t)keys / 16 * n_head_kv * kPanelTile + state_bytes > bytes) keys /= 2;
    if (keys < kPanelMinKeys) return false;
    uint8_t * panel = (uint8_t *)scratch;
    const int32_t tiles = keys / 16;
    float * state = (float *)(panel + (size_t)tiles * n_head_kv * kPanelTile);
    for (int32_t key0 = 0; key0 <= kv_max_pos; key0 += keys) {
        const int32_t n = std::min(keys, kv_max_pos + 1 - key0);
        k_d512_panel_pack<<<dim3((n + 511) / 512, n_head_kv), dim3(256), 0, stream>>>(
            V_qs, V_d, k_norm_w, rope_freqs, panel, cache_capacity, key0, n, tiles, freq_base);
        k_flash_prefill_d512_panel<<<dim3(n_head_q / 2, (M + 15) / 16), dim3(256), 0, stream>>>(
            Q, panel, k_norm_w, positions_dev, O, state, M, n_head_q, n_head_kv, kv_max_pos, key0, key0 + keys, tiles);
    }
    return true;
}

void launch_flash_prefill_q8_fast(
    hipStream_t stream, const float * Q,
    const int8_t * K_qs, const uint16_t * K_d,
    const int8_t * V_qs, const uint16_t * V_d,
    const float * k_norm_w, const float * rope_freqs,
    const int32_t * positions_dev, float * O,
    int32_t M, int32_t n_head_q, int32_t n_head_kv, int32_t head_dim,
    int32_t cache_capacity, int32_t swa_window, int32_t kv_max_pos,
    float freq_base, bool single_v_k_eq_v, const int32_t * reach_dev, void * panel_scratch, size_t panel_bytes) {
    if (M <= 0 || n_head_q <= 0 || n_head_kv <= 0) return;
    const int gqa = n_head_q / n_head_kv;
    const int n_qblk = (M + 15) / 16;
    if (head_dim == 512) {
        if (single_v_k_eq_v) {
            if (panel_scratch && swa_window == 0 && gqa == 8 && kv_max_pos >= 0 && prefill_d512_panel_enabled() &&
                !prefill_d512_h4_enabled() &&
                launch_flash_prefill_d512_panel(stream, Q, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, O, M,
                                                n_head_q, n_head_kv, cache_capacity, kv_max_pos, freq_base,
                                                panel_scratch, panel_bytes)) return;
            // The gqa == 8 check keeps all four heads of a block on one KV head.
            if (swa_window == 0 && gqa == 8 && prefill_d512_h4_enabled() &&
                n_qblk * (n_head_q / 4) >= kPrefillH4MinBlocks) {
                k_flash_prefill_wmma<512, true, 4, true><<<dim3(n_head_q / 4, n_qblk), dim3(256), 0, stream>>>(
                    Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, O,
                    M, n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, freq_base, nullptr);
            } else if (swa_window == 0 && gqa == 8) {
                k_flash_prefill_wmma<512, true, 2, true><<<dim3(n_head_q / 2, n_qblk), dim3(256), 0, stream>>>(
                    Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, O,
                    M, n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, freq_base, nullptr);
            } else if ((gqa % 2) == 0) {
                k_flash_prefill_wmma<512, true, 2><<<dim3(n_head_q / 2, n_qblk), dim3(256), 0, stream>>>(
                    Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, O,
                    M, n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, freq_base, nullptr);
            } else {
                k_flash_prefill_wmma<512, true, 1><<<dim3(n_head_q, n_qblk), dim3(256), 0, stream>>>(
                    Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, O,
                    M, n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, freq_base, nullptr);
            }
        } else {
            if ((gqa % 2) == 0) {
                k_flash_prefill_wmma<512, false, 2><<<dim3(n_head_q / 2, n_qblk), dim3(256), 0, stream>>>(
                    Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, O,
                    M, n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, freq_base, nullptr);
            } else {
                k_flash_prefill_wmma<512, false, 1><<<dim3(n_head_q, n_qblk), dim3(256), 0, stream>>>(
                    Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, O,
                    M, n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, freq_base, nullptr);
            }
        }
    } else if (head_dim == 256) {
        const auto run = [&]<int G_Q, bool SPAN> {
            k_flash_prefill_wmma<256, false, G_Q, false, SPAN><<<dim3(n_head_q / G_Q, n_qblk), dim3(128), 0, stream>>>(
                Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, O,
                M, n_head_q, n_head_kv, cache_capacity, swa_window, kv_max_pos, freq_base, reach_dev);
        };
        const bool pairs = gqa % 2 == 0;
        if (reach_dev) pairs ? run.template operator()<2, true>() : run.template operator()<1, true>();
        else           pairs ? run.template operator()<2, false>() : run.template operator()<1, false>();
    }
}

void launch_tp2_allreduce_bf16_graph(
    hipStream_t stream, TP2AllReduceRing & ring, int rank,
    const int * token_base_dev, int call_offset,
    float * data, int64_t n_elems) {
    if (n_elems <= 0) return;
    const int peer = 1 - rank;
    const int nblk = (n_elems <= 16384) ? 1 : 4;
    k_tp2_allreduce_bf16_graph<<<dim3(nblk), dim3(256), 0, stream>>>(
        data, ring.dev_buf[rank], ring.dev_buf[peer], ring.slot_elems,
        ring.dev_sig, rank, &ring.dev_err[rank],
        token_base_dev, call_offset, ring.timeout_ticks[rank], n_elems);
}

void launch_tp2_allreduce_fast(
    hipStream_t stream, TP2AllReduceRing & ring, int rank, int slot, int token,
    float * data, int64_t n_elems, int n_blocks) {
    if (n_elems <= 0) return;
    const int peer = 1 - rank;
    int * my_sig       = ring.dev_sig + ((size_t)slot * 2 + rank) * TP2AllReduceRing::kMaxBlocks;
    const int * p_sig  = ring.dev_sig + ((size_t)slot * 2 + peer) * TP2AllReduceRing::kMaxBlocks;

    if (n_elems <= 65536) {
        // 1 block for small decode payloads (5376..16128 floats = 10..32 KB) -> 1 single atomic flag!
        const int nblk = (n_elems <= 16384) ? 1 : 4;
        uint16_t * my_slot = (uint16_t *)(ring.dev_buf[rank] + (size_t)slot * ring.slot_elems);
        const uint16_t * peer_slot = (const uint16_t *)(ring.dev_buf[peer] + (size_t)slot * ring.slot_elems);
        k_tp2_allreduce_bf16<<<dim3(nblk), dim3(256), 0, stream>>>(
            data, my_slot, peer_slot, my_sig, p_sig, &ring.dev_err[rank],
            token, ring.timeout_ticks[rank], n_elems);
    } else {
        const int nblk = (n_blocks > 0 && n_blocks <= TP2AllReduceRing::kMaxBlocks)
                       ? n_blocks : TP2AllReduceRing::kMaxBlocks;
        uint8_t * my_slot = (uint8_t *)(ring.dev_buf[rank] + (size_t)slot * ring.slot_elems);
        const uint8_t * peer_slot = (const uint8_t *)(ring.dev_buf[peer] + (size_t)slot * ring.slot_elems);
        k_tp2_allreduce_q8<<<dim3(nblk), dim3(256), 0, stream>>>(
            data, my_slot, peer_slot, my_sig, p_sig, &ring.dev_err[rank],
            token, ring.timeout_ticks[rank], n_elems);
    }
}

__global__ void k_gpu_stamp(uint64_t * buf, int idx) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        buf[idx] = wall_clock64();
    }
}

void launch_gpu_stamp(hipStream_t stream, uint64_t * buf, int idx) {
    k_gpu_stamp<<<dim3(1), dim3(1), 0, stream>>>(buf, idx);
}

// ============================================================================
// Row-wise top-k (k <= kTopkMaxK) for MTP draft logits: k rounds of block argmax.
//   Block b handles elements [b*4096, b*4096+4096) of a row (16 per thread in registers)
//   and writes its k best (value, id) to out[(row * n_blk + b) * k ..]. Ties -> lower id.
//   Stage 1 on logits (ids = position + id_offset), stage 2 on stage-1 output (ids given).
// ============================================================================
constexpr int kTopkPer   = 16;
constexpr int kTopkChunk = 256 * kTopkPer;

__device__ __forceinline__ bool topk_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ __launch_bounds__(256) void k_topk_block(
    const float * __restrict__ vals, const int32_t * __restrict__ ids, int32_t n, int32_t row_stride,
    int32_t k, int32_t id_offset, float * __restrict__ out_val, int32_t * __restrict__ out_id) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int row  = blockIdx.y;
    const int base = blockIdx.x * kTopkChunk;
    const float * rv = vals + (size_t)row * row_stride;
    const int32_t * ri = ids ? ids + (size_t)row * row_stride : nullptr;

    float v[kTopkPer];
    int   id[kTopkPer];
    #pragma unroll
    for (int j = 0; j < kTopkPer; ++j) {
        const int p = base + j * 256 + tid;
        const bool ok = p < n;
        v[j]  = ok ? rv[p] : -INFINITY;
        id[j] = ok ? (ri ? ri[p] : p + id_offset) : 0x7fffffff;
        if (ok && !(v[j] == v[j])) v[j] = -INFINITY; // NaN never wins
    }

    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    __shared__ int   s_slot[8];
    const size_t out_base = ((size_t)row * gridDim.x + blockIdx.x) * k;
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int   bi = 0x7fffffff, bs = -1;
        #pragma unroll
        for (int j = 0; j < kTopkPer; ++j) {
            if (topk_better(v[j], id[j], bv, bi)) { bv = v[j]; bi = id[j]; bs = j * 256 + tid; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int   oi = __shfl_xor(bi, off, 32);
            const int   os = __shfl_xor(bs, off, 32);
            if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; s_slot[wid] = bs; }
        __syncthreads();
        bv = s_v[0]; bi = s_i[0]; bs = s_slot[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (topk_better(s_v[w], s_i[w], bv, bi)) { bv = s_v[w]; bi = s_i[w]; bs = s_slot[w]; }
        }
        if (tid == 0) { out_val[out_base + r] = bv; out_id[out_base + r] = bi; }
        if (bs >= 0 && (bs & 255) == tid) {
            const int js = bs >> 8;
            #pragma unroll
            for (int j = 0; j < kTopkPer; ++j) if (j == js) { v[j] = -INFINITY; id[j] = 0x7fffffff; }
        }
        __syncthreads();
    }
}

int32_t topk_scratch_elems(int32_t n_rows, int32_t n, int32_t k) {
    const int32_t n_blk = (n + kTopkChunk - 1) / kTopkChunk;
    return n_rows * n_blk * k;
}

void launch_topk_rows(hipStream_t stream, const float * x, int32_t n_rows, int32_t n, int32_t row_stride,
                      int32_t k, int32_t id_offset, float * scratch_val, int32_t * scratch_id,
                      float * out_val, int32_t * out_id) {
    if (n_rows <= 0 || n <= 0 || k <= 0) return;
    const int32_t n_blk = (n + kTopkChunk - 1) / kTopkChunk;
    k_topk_block<<<dim3(n_blk, n_rows), dim3(256), 0, stream>>>(
        x, nullptr, n, row_stride, k, id_offset, scratch_val, scratch_id);
    // stage 2: n_blk * k candidates per row (<= 4096 for n_blk*k <= 4096) -> k
    k_topk_block<<<dim3(1, n_rows), dim3(256), 0, stream>>>(
        scratch_val, scratch_id, n_blk * k, n_blk * k, k, 0, out_val, out_id);
}

} // namespace g4

namespace rdna4::runtime {

__global__ __launch_bounds__(32) void k_stream_done(volatile std::uint32_t* flag, std::uint32_t seq) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        *flag = seq;
        __threadfence_system();
    }
}

__global__ __launch_bounds__(256) void k_copy_pinned(uint4* dst, const volatile uint4* src, std::uint64_t bytes) {
    const std::uint64_t n = bytes / 16;
    for (std::uint64_t i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += std::uint64_t(gridDim.x) * blockDim.x)
        dst[i] = const_cast<const uint4*>(src)[i];
    if (blockIdx.x == 0 && threadIdx.x < bytes - n * 16)
        reinterpret_cast<std::uint8_t*>(dst + n)[threadIdx.x] = reinterpret_cast<const volatile std::uint8_t*>(src + n)[threadIdx.x];
}

void launch_copy_pinned(hipStream_t stream, void* dst, const void* src, std::size_t bytes) {
    const std::size_t blocks = (bytes / 16 + 255) / 256;
    k_copy_pinned<<<int(blocks < 1 ? 1 : blocks > 64 ? 64 : blocks), 256, 0, stream>>>(
        static_cast<uint4*>(dst), static_cast<const uint4*>(src), bytes);
}

void launch_stream_done(hipStream_t stream, volatile std::uint32_t* flag, std::uint32_t seq) {
    k_stream_done<<<1, 32, 0, stream>>>(flag, seq);
}

} // namespace rdna4::runtime
