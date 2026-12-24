#include "gpu_iq_kernels.hpp"
#include "ggml_iq_tables.hpp"
#include "cpu_pool.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace dsv41 {

void GpuIqTables::init() {
    iq2s.alloc(sizeof(iq_tables::iq2s_grid));
    iq2xxs.alloc(sizeof(iq_tables::iq2xxs_grid));
    iq2xs.alloc(sizeof(iq_tables::iq2xs_grid));
    iq3xxs.alloc(sizeof(iq_tables::iq3xxs_grid));
    iq1s.alloc(sizeof(iq_tables::iq1s_grid));

    DSV41_HIP_CHECK(hipMemcpy(iq2s.data(),   iq_tables::iq2s_grid,   sizeof(iq_tables::iq2s_grid),   hipMemcpyHostToDevice));
    DSV41_HIP_CHECK(hipMemcpy(iq2xxs.data(), iq_tables::iq2xxs_grid, sizeof(iq_tables::iq2xxs_grid), hipMemcpyHostToDevice));
    DSV41_HIP_CHECK(hipMemcpy(iq2xs.data(),  iq_tables::iq2xs_grid,  sizeof(iq_tables::iq2xs_grid),  hipMemcpyHostToDevice));
    DSV41_HIP_CHECK(hipMemcpy(iq3xxs.data(), iq_tables::iq3xxs_grid, sizeof(iq_tables::iq3xxs_grid), hipMemcpyHostToDevice));
    DSV41_HIP_CHECK(hipMemcpy(iq1s.data(),   iq_tables::iq1s_grid,   sizeof(iq_tables::iq1s_grid),   hipMemcpyHostToDevice));
}

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

__device__ __forceinline__ float dev_fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, 2);
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t dev_u16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t dev_u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ uint8_t dev_ksigns8(uint8_t idx7) {
    uint8_t v = idx7 & 0x7Fu;
    return static_cast<uint8_t>(v | ((__popc(v) & 1u) << 7));
}

// Dot of 8 unsigned grid magnitudes (packed in uint64_t) with 8-bit sign mask against two float4s.
__device__ __forceinline__ float dot_grid8_signed(uint64_t gw, uint8_t signs, float4 x0, float4 x1) {
    float s = 0.0f;
    float m0 = static_cast<float>(static_cast<uint8_t>((gw >>  0) & 0xFFu));
    float m1 = static_cast<float>(static_cast<uint8_t>((gw >>  8) & 0xFFu));
    float m2 = static_cast<float>(static_cast<uint8_t>((gw >> 16) & 0xFFu));
    float m3 = static_cast<float>(static_cast<uint8_t>((gw >> 24) & 0xFFu));
    float m4 = static_cast<float>(static_cast<uint8_t>((gw >> 32) & 0xFFu));
    float m5 = static_cast<float>(static_cast<uint8_t>((gw >> 40) & 0xFFu));
    float m6 = static_cast<float>(static_cast<uint8_t>((gw >> 48) & 0xFFu));
    float m7 = static_cast<float>(static_cast<uint8_t>((gw >> 56) & 0xFFu));

    s = fmaf((signs & 0x01u) ? -m0 : m0, x0.x, s);
    s = fmaf((signs & 0x02u) ? -m1 : m1, x0.y, s);
    s = fmaf((signs & 0x04u) ? -m2 : m2, x0.z, s);
    s = fmaf((signs & 0x08u) ? -m3 : m3, x0.w, s);
    s = fmaf((signs & 0x10u) ? -m4 : m4, x1.x, s);
    s = fmaf((signs & 0x20u) ? -m5 : m5, x1.y, s);
    s = fmaf((signs & 0x40u) ? -m6 : m6, x1.z, s);
    s = fmaf((signs & 0x80u) ? -m7 : m7, x1.w, s);
    return s;
}

// Same arithmetic as k_clamped_swiglu: silu(min(g, limit)) * clamp(u, -limit, limit).
__device__ __forceinline__ float pair_swiglu(float g, float u, float limit) {
    const float gc = fminf(g, limit);
    const float uc = fminf(fmaxf(u, -limit), limit);
    return (gc / (1.0f + expf(-gc))) * uc;
}

// ============================================================================
// 1. IQ2_S GPU GEMV (2 rows/warp, 4 warps/block = 8 rows/block, 1 lane = 8 elems)
// ============================================================================
template <bool kPair, int Tile = 1>
__device__ __forceinline__ void
gemv_iq2_s(const uint8_t* __restrict__ W, const float* __restrict__ x,
             float* __restrict__ y, int rows, int cols, float scale, bool accum,
             const uint64_t* __restrict__ grid,
             const uint8_t* __restrict__ W2, float limit, int bx, int n = 1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // kPair: one output row per warp, w0 = gate row r0 (W), w1 = up row r0 (W2), y = clamped SwiGLU.
    const int r0 = kPair ? (bx * 4 + warp) : (bx * 4 + warp) * 2;
    if (r0 >= rows) return;
    const bool has_r1 = kPair ? true : (r0 + 1 < rows);

    const int nb = cols >> 8;
    const size_t row_bytes = static_cast<size_t>(nb) * 82;
    const uint8_t* w0 = W + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* w1 = kPair ? (W2 + static_cast<size_t>(r0) * row_bytes) : (has_r1 ? (w0 + row_bytes) : w0);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    const int ib = lane >> 2; // 0..7
    const int l  = lane & 3;  // 0..3
    const int lhalf = l >> 1; // 0 or 1

    float s0[Tile] = {}, s1[Tile] = {};
    for (int b = 0; b < nb; ++b) {
        {
            const uint8_t* blk = w0 + static_cast<size_t>(b) * 82;
            const float d = dev_fp16_to_f32(dev_u16(blk));
            const uint8_t scb = blk[74 + ib];
            const float dl = d * (0.5f + static_cast<float>(lhalf ? (scb >> 4) : (scb & 0x0F))) * 0.25f;
            const uint32_t gidx = static_cast<uint32_t>(blk[2 + lane]) |
                                  ((static_cast<uint32_t>(blk[66 + ib]) << (8 - 2 * l)) & 0x300u);
            const uint8_t signs = blk[34 + lane];
            const auto grid_values = grid[gidx];
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= n) break;
                const float4* xt = x4 + static_cast<size_t>(t) * (cols / 4);
                const float4 x0 = xt[(b << 6) + (lane << 1) + 0];
                const float4 x1 = xt[(b << 6) + (lane << 1) + 1];
                s0[t] = fmaf(dl, dot_grid8_signed(grid_values, signs, x0, x1), s0[t]);
            }
        }
        if (has_r1) {
            const uint8_t* blk = w1 + static_cast<size_t>(b) * 82;
            const float d = dev_fp16_to_f32(dev_u16(blk));
            const uint8_t scb = blk[74 + ib];
            const float dl = d * (0.5f + static_cast<float>(lhalf ? (scb >> 4) : (scb & 0x0F))) * 0.25f;
            const uint32_t gidx = static_cast<uint32_t>(blk[2 + lane]) |
                                  ((static_cast<uint32_t>(blk[66 + ib]) << (8 - 2 * l)) & 0x300u);
            const uint8_t signs = blk[34 + lane];
            const auto grid_values = grid[gidx];
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= n) break;
                const float4* xt = x4 + static_cast<size_t>(t) * (cols / 4);
                const float4 x0 = xt[(b << 6) + (lane << 1) + 0];
                const float4 x1 = xt[(b << 6) + (lane << 1) + 1];
                s1[t] = fmaf(dl, dot_grid8_signed(grid_values, signs, x0, x1), s1[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (t >= n) break;
        const float sum0 = warp_sum(s0[t]);
        const float sum1 = has_r1 ? warp_sum(s1[t]) : 0.0f;
        float* yt = y + static_cast<size_t>(t) * rows;
        if (lane == 0) {
            if constexpr (kPair) {
                yt[r0] = pair_swiglu(sum0 * scale, sum1 * scale, limit);
            } else {
                const float v0 = sum0 * scale;
                yt[r0] = accum ? (yt[r0] + v0) : v0;
                if (has_r1) {
                    const float v1 = sum1 * scale;
                    yt[r0 + 1] = accum ? (yt[r0 + 1] + v1) : v1;
                }
            }
        }
    }

}

// ============================================================================
// 2. IQ2_XXS GPU GEMV
// ============================================================================
template <bool kPair, int Tile = 1>
__device__ __forceinline__ void
gemv_iq2_xxs(const uint8_t* __restrict__ W, const float* __restrict__ x,
               float* __restrict__ y, int rows, int cols, float scale, bool accum,
               const uint64_t* __restrict__ grid,
             const uint8_t* __restrict__ W2, float limit, int bx, int n = 1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // kPair: one output row per warp, w0 = gate row r0 (W), w1 = up row r0 (W2), y = clamped SwiGLU.
    const int r0 = kPair ? (bx * 4 + warp) : (bx * 4 + warp) * 2;
    if (r0 >= rows) return;
    const bool has_r1 = kPair ? true : (r0 + 1 < rows);

    const int nb = cols >> 8;
    const size_t row_bytes = static_cast<size_t>(nb) * 66;
    const uint8_t* w0 = W + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* w1 = kPair ? (W2 + static_cast<size_t>(r0) * row_bytes) : (has_r1 ? (w0 + row_bytes) : w0);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    const int ib = lane >> 2;
    const int l  = lane & 3;

    float s0[Tile] = {}, s1[Tile] = {};
    for (int b = 0; b < nb; ++b) {
        {
            const uint8_t* blk = w0 + static_cast<size_t>(b) * 66;
            const float d = dev_fp16_to_f32(dev_u16(blk));
            const uint32_t aux0 = dev_u32(blk + 2 + 8 * ib);
            const uint32_t aux1 = dev_u32(blk + 2 + 8 * ib + 4);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            const uint8_t gidx = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xFFu);
            const uint8_t signs = dev_ksigns8(static_cast<uint8_t>((aux1 >> (7 * l)) & 0x7Fu));
            const auto grid_values = grid[gidx];
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= n) break;
                const float4* xt = x4 + static_cast<size_t>(t) * (cols / 4);
                const float4 x0 = xt[(b << 6) + (lane << 1) + 0];
                const float4 x1 = xt[(b << 6) + (lane << 1) + 1];
                s0[t] = fmaf(db, dot_grid8_signed(grid_values, signs, x0, x1), s0[t]);
            }
        }
        if (has_r1) {
            const uint8_t* blk = w1 + static_cast<size_t>(b) * 66;
            const float d = dev_fp16_to_f32(dev_u16(blk));
            const uint32_t aux0 = dev_u32(blk + 2 + 8 * ib);
            const uint32_t aux1 = dev_u32(blk + 2 + 8 * ib + 4);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            const uint8_t gidx = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xFFu);
            const uint8_t signs = dev_ksigns8(static_cast<uint8_t>((aux1 >> (7 * l)) & 0x7Fu));
            const auto grid_values = grid[gidx];
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= n) break;
                const float4* xt = x4 + static_cast<size_t>(t) * (cols / 4);
                const float4 x0 = xt[(b << 6) + (lane << 1) + 0];
                const float4 x1 = xt[(b << 6) + (lane << 1) + 1];
                s1[t] = fmaf(db, dot_grid8_signed(grid_values, signs, x0, x1), s1[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (t >= n) break;
        const float sum0 = warp_sum(s0[t]);
        const float sum1 = has_r1 ? warp_sum(s1[t]) : 0.0f;
        float* yt = y + static_cast<size_t>(t) * rows;
        if (lane == 0) {
            if constexpr (kPair) {
                yt[r0] = pair_swiglu(sum0 * scale, sum1 * scale, limit);
            } else {
                const float v0 = sum0 * scale;
                yt[r0] = accum ? (yt[r0] + v0) : v0;
                if (has_r1) {
                    const float v1 = sum1 * scale;
                    yt[r0 + 1] = accum ? (yt[r0 + 1] + v1) : v1;
                }
            }
        }
    }

}

// ============================================================================
// 3. IQ3_XXS GPU GEMV
// ============================================================================
template <bool kPair, int Tile = 1>
__device__ __forceinline__ void
gemv_iq3_xxs(const uint8_t* __restrict__ W, const float* __restrict__ x,
               float* __restrict__ y, int rows, int cols, float scale, bool accum,
               const uint32_t* __restrict__ grid,
             const uint8_t* __restrict__ W2, float limit, int bx, int n = 1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // kPair: one output row per warp, w0 = gate row r0 (W), w1 = up row r0 (W2), y = clamped SwiGLU.
    const int r0 = kPair ? (bx * 4 + warp) : (bx * 4 + warp) * 2;
    if (r0 >= rows) return;
    const bool has_r1 = kPair ? true : (r0 + 1 < rows);

    const int nb = cols >> 8;
    const size_t row_bytes = static_cast<size_t>(nb) * 98;
    const uint8_t* w0 = W + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* w1 = kPair ? (W2 + static_cast<size_t>(r0) * row_bytes) : (has_r1 ? (w0 + row_bytes) : w0);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    const int ib = lane >> 2;
    const int l  = lane & 3;

    float s0[Tile] = {}, s1[Tile] = {};
    for (int b = 0; b < nb; ++b) {
        {
            const uint8_t* blk = w0 + static_cast<size_t>(b) * 98;
            const float d = dev_fp16_to_f32(dev_u16(blk));
            const uint32_t aux = dev_u32(blk + 66 + 4 * ib);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint32_t g1 = grid[blk[2 + 2 * lane + 0]];
            const uint32_t g2 = grid[blk[2 + 2 * lane + 1]];
            const uint64_t gw = static_cast<uint64_t>(g1) | (static_cast<uint64_t>(g2) << 32);
            const uint8_t signs = dev_ksigns8(static_cast<uint8_t>((aux >> (7 * l)) & 0x7Fu));
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= n) break;
                const float4* xt = x4 + static_cast<size_t>(t) * (cols / 4);
                const float4 x0 = xt[(b << 6) + (lane << 1) + 0];
                const float4 x1 = xt[(b << 6) + (lane << 1) + 1];
                s0[t] = fmaf(db, dot_grid8_signed(gw, signs, x0, x1), s0[t]);
            }
        }
        if (has_r1) {
            const uint8_t* blk = w1 + static_cast<size_t>(b) * 98;
            const float d = dev_fp16_to_f32(dev_u16(blk));
            const uint32_t aux = dev_u32(blk + 66 + 4 * ib);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint32_t g1 = grid[blk[2 + 2 * lane + 0]];
            const uint32_t g2 = grid[blk[2 + 2 * lane + 1]];
            const uint64_t gw = static_cast<uint64_t>(g1) | (static_cast<uint64_t>(g2) << 32);
            const uint8_t signs = dev_ksigns8(static_cast<uint8_t>((aux >> (7 * l)) & 0x7Fu));
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= n) break;
                const float4* xt = x4 + static_cast<size_t>(t) * (cols / 4);
                const float4 x0 = xt[(b << 6) + (lane << 1) + 0];
                const float4 x1 = xt[(b << 6) + (lane << 1) + 1];
                s1[t] = fmaf(db, dot_grid8_signed(gw, signs, x0, x1), s1[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (t >= n) break;
        const float sum0 = warp_sum(s0[t]);
        const float sum1 = has_r1 ? warp_sum(s1[t]) : 0.0f;
        float* yt = y + static_cast<size_t>(t) * rows;
        if (lane == 0) {
            if constexpr (kPair) {
                yt[r0] = pair_swiglu(sum0 * scale, sum1 * scale, limit);
            } else {
                const float v0 = sum0 * scale;
                yt[r0] = accum ? (yt[r0] + v0) : v0;
                if (has_r1) {
                    const float v1 = sum1 * scale;
                    yt[r0 + 1] = accum ? (yt[r0 + 1] + v1) : v1;
                }
            }
        }
    }

}

// ============================================================================
// 4. IQ1_S GPU GEMV
// ============================================================================
template <bool kPair, int Tile = 1>
__device__ __forceinline__ void
gemv_iq1_s(const uint8_t* __restrict__ W, const float* __restrict__ x,
             float* __restrict__ y, int rows, int cols, float scale, bool accum,
             const uint64_t* __restrict__ grid,
             const uint8_t* __restrict__ W2, float limit, int bx, int n = 1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // kPair: one output row per warp, w0 = gate row r0 (W), w1 = up row r0 (W2), y = clamped SwiGLU.
    const int r0 = kPair ? (bx * 4 + warp) : (bx * 4 + warp) * 2;
    if (r0 >= rows) return;
    const bool has_r1 = kPair ? true : (r0 + 1 < rows);

    const int nb = cols >> 8;
    const size_t row_bytes = static_cast<size_t>(nb) * 50;
    const uint8_t* w0 = W + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* w1 = kPair ? (W2 + static_cast<size_t>(r0) * row_bytes) : (has_r1 ? (w0 + row_bytes) : w0);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    const int ib = lane >> 2;
    const int l  = lane & 3;

    auto dot_iq1_8 = [](uint64_t gw, float delta, float4 x0, float4 x1) -> float {
        float s = 0.0f;
        s = fmaf(static_cast<float>(static_cast<int8_t>((gw >>  0) & 0xFFu)) + delta, x0.x, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((gw >>  8) & 0xFFu)) + delta, x0.y, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((gw >> 16) & 0xFFu)) + delta, x0.z, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((gw >> 24) & 0xFFu)) + delta, x0.w, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((gw >> 32) & 0xFFu)) + delta, x1.x, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((gw >> 40) & 0xFFu)) + delta, x1.y, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((gw >> 48) & 0xFFu)) + delta, x1.z, s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((gw >> 56) & 0xFFu)) + delta, x1.w, s);
        return s;
    };

    float s0[Tile] = {}, s1[Tile] = {};
    for (int b = 0; b < nb; ++b) {
        {
            const uint8_t* blk = w0 + static_cast<size_t>(b) * 50;
            const float d = dev_fp16_to_f32(dev_u16(blk));
            const uint16_t h = dev_u16(blk + 34 + 2 * ib);
            const float dl = d * static_cast<float>(2 * ((h >> 12) & 7u) + 1);
            const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t gidx = static_cast<uint32_t>(blk[2 + lane]) |
                                  ((static_cast<uint32_t>((h >> (3 * l)) & 7u)) << 8);
            const auto grid_values = grid[gidx];
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= n) break;
                const float4* xt = x4 + static_cast<size_t>(t) * (cols / 4);
                const float4 x0 = xt[(b << 6) + (lane << 1) + 0];
                const float4 x1 = xt[(b << 6) + (lane << 1) + 1];
                s0[t] = fmaf(dl, dot_iq1_8(grid_values, delta, x0, x1), s0[t]);
            }
        }
        if (has_r1) {
            const uint8_t* blk = w1 + static_cast<size_t>(b) * 50;
            const float d = dev_fp16_to_f32(dev_u16(blk));
            const uint16_t h = dev_u16(blk + 34 + 2 * ib);
            const float dl = d * static_cast<float>(2 * ((h >> 12) & 7u) + 1);
            const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t gidx = static_cast<uint32_t>(blk[2 + lane]) |
                                  ((static_cast<uint32_t>((h >> (3 * l)) & 7u)) << 8);
            const auto grid_values = grid[gidx];
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= n) break;
                const float4* xt = x4 + static_cast<size_t>(t) * (cols / 4);
                const float4 x0 = xt[(b << 6) + (lane << 1) + 0];
                const float4 x1 = xt[(b << 6) + (lane << 1) + 1];
                s1[t] = fmaf(dl, dot_iq1_8(grid_values, delta, x0, x1), s1[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (t >= n) break;
        const float sum0 = warp_sum(s0[t]);
        const float sum1 = has_r1 ? warp_sum(s1[t]) : 0.0f;
        float* yt = y + static_cast<size_t>(t) * rows;
        if (lane == 0) {
            if constexpr (kPair) {
                yt[r0] = pair_swiglu(sum0 * scale, sum1 * scale, limit);
            } else {
                const float v0 = sum0 * scale;
                yt[r0] = accum ? (yt[r0] + v0) : v0;
                if (has_r1) {
                    const float v1 = sum1 * scale;
                    yt[r0 + 1] = accum ? (yt[r0 + 1] + v1) : v1;
                }
            }
        }
    }

}

// ============================================================================
// 5. IQ2_XS GPU GEMV
// ============================================================================
template <bool kPair, int Tile = 1>
__device__ __forceinline__ void
gemv_iq2_xs(const uint8_t* __restrict__ W, const float* __restrict__ x,
              float* __restrict__ y, int rows, int cols, float scale, bool accum,
              const uint64_t* __restrict__ grid,
             const uint8_t* __restrict__ W2, float limit, int bx, int n = 1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // kPair: one output row per warp, w0 = gate row r0 (W), w1 = up row r0 (W2), y = clamped SwiGLU.
    const int r0 = kPair ? (bx * 4 + warp) : (bx * 4 + warp) * 2;
    if (r0 >= rows) return;
    const bool has_r1 = kPair ? true : (r0 + 1 < rows);

    const int nb = cols >> 8;
    const size_t row_bytes = static_cast<size_t>(nb) * 74;
    const uint8_t* w0 = W + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* w1 = kPair ? (W2 + static_cast<size_t>(r0) * row_bytes) : (has_r1 ? (w0 + row_bytes) : w0);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    const int ib = lane >> 2;
    const int lhalf = (lane & 3) >> 1;

    float s0[Tile] = {}, s1[Tile] = {};
    for (int b = 0; b < nb; ++b) {
        {
            const uint8_t* blk = w0 + static_cast<size_t>(b) * 74;
            const float d = dev_fp16_to_f32(dev_u16(blk));
            const uint8_t scb = blk[66 + ib];
            const float dl = d * (0.5f + static_cast<float>(lhalf ? (scb >> 4) : (scb & 0x0F))) * 0.25f;
            const uint16_t v = dev_u16(blk + 2 + 2 * lane);
            const uint8_t signs = dev_ksigns8(static_cast<uint8_t>(v >> 9));
            const auto grid_values = grid[v & 511u];
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= n) break;
                const float4* xt = x4 + static_cast<size_t>(t) * (cols / 4);
                const float4 x0 = xt[(b << 6) + (lane << 1) + 0];
                const float4 x1 = xt[(b << 6) + (lane << 1) + 1];
                s0[t] = fmaf(dl, dot_grid8_signed(grid_values, signs, x0, x1), s0[t]);
            }
        }
        if (has_r1) {
            const uint8_t* blk = w1 + static_cast<size_t>(b) * 74;
            const float d = dev_fp16_to_f32(dev_u16(blk));
            const uint8_t scb = blk[66 + ib];
            const float dl = d * (0.5f + static_cast<float>(lhalf ? (scb >> 4) : (scb & 0x0F))) * 0.25f;
            const uint16_t v = dev_u16(blk + 2 + 2 * lane);
            const uint8_t signs = dev_ksigns8(static_cast<uint8_t>(v >> 9));
            const auto grid_values = grid[v & 511u];
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t >= n) break;
                const float4* xt = x4 + static_cast<size_t>(t) * (cols / 4);
                const float4 x0 = xt[(b << 6) + (lane << 1) + 0];
                const float4 x1 = xt[(b << 6) + (lane << 1) + 1];
                s1[t] = fmaf(dl, dot_grid8_signed(grid_values, signs, x0, x1), s1[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (t >= n) break;
        const float sum0 = warp_sum(s0[t]);
        const float sum1 = has_r1 ? warp_sum(s1[t]) : 0.0f;
        float* yt = y + static_cast<size_t>(t) * rows;
        if (lane == 0) {
            if constexpr (kPair) {
                yt[r0] = pair_swiglu(sum0 * scale, sum1 * scale, limit);
            } else {
                const float v0 = sum0 * scale;
                yt[r0] = accum ? (yt[r0] + v0) : v0;
                if (has_r1) {
                    const float v1 = sum1 * scale;
                    yt[r0 + 1] = accum ? (yt[r0 + 1] + v1) : v1;
                }
            }
        }
    }

}

// ============================================================================
// 6. Q2_K GPU GEMV
// ============================================================================
template <bool kPair, int Tile = 1>
__device__ __forceinline__ void
gemv_q2_k(const uint8_t* __restrict__ W, const float* __restrict__ x,
            float* __restrict__ y, int rows, int cols, float scale, bool accum,
             const void* /*grid*/,
             const uint8_t* __restrict__ W2, float limit, int bx, int n = 1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // kPair: one output row per warp, w0 = gate row r0 (W), w1 = up row r0 (W2), y = clamped SwiGLU.
    const int r0 = kPair ? (bx * 4 + warp) : (bx * 4 + warp) * 2;
    if (r0 >= rows) return;
    const bool has_r1 = kPair ? true : (r0 + 1 < rows);

    const int nb = cols >> 8;
    const size_t row_bytes = static_cast<size_t>(nb) * 84;
    const uint8_t* w0 = W + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* w1 = kPair ? (W2 + static_cast<size_t>(r0) * row_bytes) : (has_r1 ? (w0 + row_bytes) : w0);
    const int hi16 = lane >> 4; // 0 or 1

    float s0[Tile] = {}, s1[Tile] = {};
    for (int b = 0; b < nb; ++b) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            {
                const uint8_t* blk = w0 + static_cast<size_t>(b) * 84;
                const float d    = dev_fp16_to_f32(dev_u16(blk + 80));
                const float dmin = dev_fp16_to_f32(dev_u16(blk + 82));
                const uint8_t* sc = blk + 8 * half;
                const uint8_t qv = blk[16 + 32 * half + lane];
                uint8_t sc0 = sc[0 + hi16], sc1 = sc[2 + hi16], sc2 = sc[4 + hi16], sc3 = sc[6 + hi16];
                const float w0 = d * (sc0 & 15) * ((qv >> 0) & 3) - dmin * (sc0 >> 4);
                const float w1 = d * (sc1 & 15) * ((qv >> 2) & 3) - dmin * (sc1 >> 4);
                const float w2 = d * (sc2 & 15) * ((qv >> 4) & 3) - dmin * (sc2 >> 4);
                const float w3 = d * (sc3 & 15) * ((qv >> 6) & 3) - dmin * (sc3 >> 4);
                #pragma unroll
                for (int t = 0; t < Tile; ++t) {
                    if (t >= n) break;
                    const float* xn = x + static_cast<size_t>(t) * cols + (b << 8) + 128 * half;
                    float xv0 = xn[lane +  0];
                    float xv1 = xn[lane + 32];
                    float xv2 = xn[lane + 64];
                    float xv3 = xn[lane + 96];
                    s0[t] = fmaf(w0, xv0, s0[t]);
                    s0[t] = fmaf(w1, xv1, s0[t]);
                    s0[t] = fmaf(w2, xv2, s0[t]);
                    s0[t] = fmaf(w3, xv3, s0[t]);
                }
            }
            if (has_r1) {
                const uint8_t* blk = w1 + static_cast<size_t>(b) * 84;
                const float d    = dev_fp16_to_f32(dev_u16(blk + 80));
                const float dmin = dev_fp16_to_f32(dev_u16(blk + 82));
                const uint8_t* sc = blk + 8 * half;
                const uint8_t qv = blk[16 + 32 * half + lane];
                uint8_t sc0 = sc[0 + hi16], sc1 = sc[2 + hi16], sc2 = sc[4 + hi16], sc3 = sc[6 + hi16];
                const float w0 = d * (sc0 & 15) * ((qv >> 0) & 3) - dmin * (sc0 >> 4);
                const float w1 = d * (sc1 & 15) * ((qv >> 2) & 3) - dmin * (sc1 >> 4);
                const float w2 = d * (sc2 & 15) * ((qv >> 4) & 3) - dmin * (sc2 >> 4);
                const float w3 = d * (sc3 & 15) * ((qv >> 6) & 3) - dmin * (sc3 >> 4);
                #pragma unroll
                for (int t = 0; t < Tile; ++t) {
                    if (t >= n) break;
                    const float* xn = x + static_cast<size_t>(t) * cols + (b << 8) + 128 * half;
                    float xv0 = xn[lane +  0];
                    float xv1 = xn[lane + 32];
                    float xv2 = xn[lane + 64];
                    float xv3 = xn[lane + 96];
                    s1[t] = fmaf(w0, xv0, s1[t]);
                    s1[t] = fmaf(w1, xv1, s1[t]);
                    s1[t] = fmaf(w2, xv2, s1[t]);
                    s1[t] = fmaf(w3, xv3, s1[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (t >= n) break;
        const float sum0 = warp_sum(s0[t]);
        const float sum1 = has_r1 ? warp_sum(s1[t]) : 0.0f;
        float* yt = y + static_cast<size_t>(t) * rows;
        if (lane == 0) {
            if constexpr (kPair) {
                yt[r0] = pair_swiglu(sum0 * scale, sum1 * scale, limit);
            } else {
                const float v0 = sum0 * scale;
                yt[r0] = accum ? (yt[r0] + v0) : v0;
                if (has_r1) {
                    const float v1 = sum1 * scale;
                    yt[r0 + 1] = accum ? (yt[r0 + 1] + v1) : v1;
                }
            }
        }
    }

}

// Kernels: one matrix (blockIdx.x = row group), or up to kIqMaxBatch experts (blockIdx.y = expert)
// that share rows, cols and type; expert e reads x + e * x_stride and writes y + e * y_stride.
#define DSV41_IQ_KERNELS(NAME, GRID_T)                                                              \
    template <bool kPair>                                                                           \
    __global__ void __launch_bounds__(128)                                                          \
    k_gemv_##NAME(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, \
                  int rows, int cols, float scale, bool accum, const GRID_T* __restrict__ grid,     \
                  const uint8_t* __restrict__ W2, float limit) {                                   \
        gemv_##NAME<kPair>(W, x, y, rows, cols, scale, accum, grid, W2, limit, blockIdx.x);         \
    }                                                                                               \
    template <bool kPair>                                                                           \
    __global__ void __launch_bounds__(128)                                                          \
    k_gemv_##NAME##_batch(IqBatch b, const float* __restrict__ x, float* __restrict__ y,             \
                          int rows, int cols, const GRID_T* __restrict__ grid, float limit) {       \
        const int e = blockIdx.y;                                                                   \
        gemv_##NAME<kPair>(b.w[e], x + static_cast<size_t>(e) * b.x_stride,                         \
                           y + static_cast<size_t>(e) * b.y_stride, rows, cols, b.scale[e], false,   \
                           grid, b.w2[e], limit, blockIdx.x);                                       \
    }                                                                                               \
    template <bool kPair>                                                                           \
    __global__ void __launch_bounds__(128)                                                          \
    k_gemv_##NAME##_job(const IqFfnJob* job, size_t offset, const float* __restrict__ x,             \
                        float* __restrict__ y, int rows, int cols, const GRID_T* grid, float limit) { \
        const int e = blockIdx.y;                                                                   \
        const int n = job->count;                                                                   \
        if (e >= n) return;                                                                         \
        const uint8_t* w = job->expert[e];                                                          \
        /* Null entry: expert e runs in the other half of a split job (DSV41_WIN_POST_DMA_GRAPH). */ \
        if (w == nullptr) return;                                                                   \
        if constexpr (kPair) {                                                                      \
            gemv_##NAME<true>(w, x, y + static_cast<size_t>(e) * rows, rows, cols,                    \
                              1.0f, false, grid, w + offset, limit, blockIdx.x);                    \
        } else {                                                                                    \
            const bool accum = n == 1;                                                              \
            float* out = accum ? y : y + static_cast<size_t>(e + 1) * rows;                          \
            gemv_##NAME<false>(w + offset, x + static_cast<size_t>(e) * cols, out, rows, cols,         \
                               job->weight[e], accum, grid, nullptr, 0.0f, blockIdx.x);               \
        }                                                                                           \
    }

#define DSV41_IQ_TILE_KERNEL(NAME, GRID_T)                                                         \
    template <bool Pair>                                                                           \
    __global__ void __launch_bounds__(128)                                                         \
    k_gemv_##NAME##_tiles(const IqExpertTile* tiles, int mat, const float* x, float* y,               \
                          int rows, int cols, const GRID_T* grid, float limit) {                     \
        const IqExpertTile tile = tiles[blockIdx.y];                                                 \
        gemv_##NAME<Pair, kIqTokenTile>(tile.weights[mat], x + static_cast<size_t>(tile.offset) * cols, \
                    y + static_cast<size_t>(tile.offset) * rows, rows, cols, 1.0f, false,             \
                    grid, tile.weights[1], limit, blockIdx.x, tile.count);                          \
    }

DSV41_IQ_TILE_KERNEL(iq2_s, uint64_t)
DSV41_IQ_TILE_KERNEL(iq2_xxs, uint64_t)
DSV41_IQ_TILE_KERNEL(iq3_xxs, uint32_t)
DSV41_IQ_TILE_KERNEL(iq1_s, uint64_t)
DSV41_IQ_TILE_KERNEL(iq2_xs, uint64_t)
DSV41_IQ_TILE_KERNEL(q2_k, void)
#undef DSV41_IQ_TILE_KERNEL

DSV41_IQ_KERNELS(iq2_s, uint64_t)
DSV41_IQ_KERNELS(iq2_xxs, uint64_t)
DSV41_IQ_KERNELS(iq3_xxs, uint32_t)
DSV41_IQ_KERNELS(iq1_s, uint64_t)
DSV41_IQ_KERNELS(iq2_xs, uint64_t)
DSV41_IQ_KERNELS(q2_k, void)
#undef DSV41_IQ_KERNELS

__global__ void k_iq_job_fetch(const IqFfnJob* mapped_job, IqFfnJob* device_job) {
    const int i = threadIdx.x;
    if (i < kIqMaxBatch) {
        device_job->expert[i] = mapped_job->expert[i];
        device_job->weight[i] = mapped_job->weight[i];
    }
    if (i == 0) device_job->count = mapped_job->count;
}

__global__ void k_sum_rows_job_f32(float* __restrict__ dst, const float* __restrict__ src,
                                   const IqFfnJob* job, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    const int count = job->count;
    const int n = count >= 2 ? count + 1 : 1;
    float acc = src[i];
    for (int r = 1; r < n; ++r) acc = acc + src[static_cast<size_t>(r) * len + i];
    dst[i] = acc;
}

struct LaneJob {
    const uint8_t* expert[kIqMaxBatch];
    float weight[kIqMaxBatch];
    int count;
};

struct LaneSignals {
    alignas(64) unsigned ready;
    alignas(64) unsigned done;
};

struct LaneWork {
    LaneJob job;
    unsigned long long started;
    bool aborted;
};

constexpr unsigned kLaneAborted = ~0u;

__device__ __forceinline__ unsigned lane_flag_load(const unsigned* flag, int order) {
#if __has_builtin(__scoped_atomic_load_n)
    return __scoped_atomic_load_n(flag, order, __MEMORY_SCOPE_SYSTEM);
#else
    return __hip_atomic_load(flag, order, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void lane_flag_store(unsigned* flag, unsigned value) {
#if __has_builtin(__scoped_atomic_store_n)
    __scoped_atomic_store_n(flag, value, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
#else
    __hip_atomic_store(flag, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__global__ void k_lane_receive(LaneSignals* signals, const LaneJob* jobs, LaneWork* work,
                               unsigned layer, unsigned layers, unsigned long long wait_ticks,
                               const float4* mapped_x, float4* x, int x4_count) {
    __shared__ int count;
    if (threadIdx.x == 0) {
        if (layer == 0) {
            work->aborted = false;
            work->started = wall_clock64();
        }
        count = 0;
        work->job.count = 0;
        if (!work->aborted) {
            // The previous reduction has finished writing the coherent mapped output.
            if (layer != 0) {
                lane_flag_store(&signals->done, layer);
            }
            if (layer < layers) {
                const auto started = static_cast<unsigned long long>(wall_clock64());
                unsigned ready;
                do {
                    ready = lane_flag_load(&signals->ready, __ATOMIC_RELAXED);
                    if (ready > layer) break;
                    const auto now = static_cast<unsigned long long>(wall_clock64());
                    if (now - started >= wait_ticks || now - work->started >= 5 * wait_ticks) {
                        ready = kLaneAborted;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                } while (true);
                if (ready != kLaneAborted) {
                    ready = lane_flag_load(&signals->ready, __ATOMIC_ACQUIRE);
                }
                if (ready == kLaneAborted) {
                    work->aborted = true;
                    lane_flag_store(&signals->done, kLaneAborted);
                } else {
                    count = jobs[layer].count;
                    work->job.count = count;
                }
            }
        }
    }
    __syncthreads();
    if (count == 0) return;
    if (threadIdx.x < count) {
        work->job.expert[threadIdx.x] = jobs[layer].expert[threadIdx.x];
        work->job.weight[threadIdx.x] = jobs[layer].weight[threadIdx.x];
    }
    for (int i = threadIdx.x; i < x4_count; i += blockDim.x) x[i] = mapped_x[i];
}

#define DSV41_LANE_IQ(NAME, GRID_T)                                                                  \
    template <bool Pair>                                                                             \
    __global__ void __launch_bounds__(128)                                                           \
    k_lane_##NAME(const LaneWork* work, const float* x, float* y, int rows, int cols,                   \
                  int groups, size_t offset, const GRID_T* grid, float limit) {                       \
        const auto& job = work->job;                                                                  \
        for (int tile = blockIdx.x; tile < job.count * groups; tile += gridDim.x) {                   \
            const int expert = tile / groups;                                                        \
            const uint8_t* w = job.expert[expert];                                                    \
            gemv_##NAME<Pair>(Pair ? w : w + offset, Pair ? x : x + size_t(expert) * cols,             \
                              y + size_t(expert) * rows, rows, cols, Pair ? 1.0f : job.weight[expert], \
                              false, grid, Pair ? w + offset : nullptr, limit, tile % groups);       \
        }                                                                                            \
    }

DSV41_LANE_IQ(iq2_s, uint64_t)
DSV41_LANE_IQ(iq2_xxs, uint64_t)
DSV41_LANE_IQ(iq3_xxs, uint32_t)
DSV41_LANE_IQ(iq1_s, uint64_t)
DSV41_LANE_IQ(iq2_xs, uint64_t)
DSV41_LANE_IQ(q2_k, void)
#undef DSV41_LANE_IQ

template <bool Pair>
void launch_lane_iq(GgmlType type, const LaneWork* work, int max_experts, const float* x, float* y,
                    int rows, int cols, size_t offset, float limit, const GpuIqTables& tables,
                    hipStream_t stream) {
    const int groups = Pair ? (rows + 3) / 4 : (rows + 7) / 8;
    const dim3 grid(std::min(groups * max_experts, 256)), block(128);
    #define DSV41_LANE_LAUNCH(TYPE, NAME, TABLE) \
        case GgmlType::TYPE: \
            hipLaunchKernelGGL(k_lane_##NAME<Pair>, grid, block, 0, stream, \
                               work, x, y, rows, cols, groups, offset, TABLE, limit); \
            break
    switch (type) {
        DSV41_LANE_LAUNCH(IQ2_S, iq2_s, tables.iq2s.as<uint64_t>());
        DSV41_LANE_LAUNCH(IQ2_XXS, iq2_xxs, tables.iq2xxs.as<uint64_t>());
        DSV41_LANE_LAUNCH(IQ3_XXS, iq3_xxs, tables.iq3xxs.as<uint32_t>());
        DSV41_LANE_LAUNCH(IQ1_S, iq1_s, tables.iq1s.as<uint64_t>());
        DSV41_LANE_LAUNCH(IQ2_XS, iq2_xs, tables.iq2xs.as<uint64_t>());
        DSV41_LANE_LAUNCH(Q2_K, q2_k, static_cast<const void*>(nullptr));
        default: std::abort(); // Validated before graph capture.
    }
    #undef DSV41_LANE_LAUNCH
}

__global__ void k_lane_reduce(const LaneWork* work, float* dst, const float* y, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = work->job.count;
    if (count == 0 || i >= rows) return;
    float acc = y[i];
    for (int r = 1; r < count; ++r) acc += y[static_cast<size_t>(r) * rows + i];
    dst[i] = acc;
    __threadfence_system();
}

} // namespace

size_t IqLaneChain::device_bytes() { return sizeof(LaneWork); }

bool IqLaneChain::supports(GgmlType type) {
    switch (type) {
        case GgmlType::IQ2_S:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ1_S:
        case GgmlType::IQ2_XS:
        case GgmlType::Q2_K:
            return true;
        default:
            return false;
    }
}

void IqLaneChain::init(std::span<const IqLaneLayer> layers, int max_experts, int rows, int hidden, float limit,
                       const GpuIqTables& tables, const float* mapped_x, float* mapped_y,
                       float* x, float* act, float* y, unsigned wait_ms) {
    DSV41_HIP_CHECK(hipGetDevice(&device_));
    layer_count_ = static_cast<unsigned>(layers.size());
    mailbox_.alloc(sizeof(LaneSignals) + layers.size() * sizeof(LaneJob),
                   hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
    auto* signals = new (mailbox_.data()) LaneSignals{};
    auto* jobs = reinterpret_cast<LaneJob*>(signals + 1);
    for (size_t i = 0; i < layers.size(); ++i) new (&jobs[i]) LaneJob{};
    void* mapped_mailbox = nullptr;
    DSV41_HIP_CHECK(hipHostGetDevicePointer(&mapped_mailbox, signals, 0));
    auto* dev_signals = static_cast<LaneSignals*>(mapped_mailbox);
    auto* dev_jobs = reinterpret_cast<const LaneJob*>(dev_signals + 1);
    work_.alloc(sizeof(LaneWork));
    auto* work = work_.as<LaneWork>();
    int wall_clock_khz = 0;
    DSV41_HIP_CHECK(hipDeviceGetAttribute(&wall_clock_khz, hipDeviceAttributeWallClockRate, device_));
    if (wall_clock_khz <= 0) throw std::runtime_error("HIP device has no wall clock rate");
    const auto wait_ticks = static_cast<unsigned long long>(wall_clock_khz) * wait_ms;
    DSV41_HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    DSV41_HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
    const auto total = layer_count_;
    for (unsigned layer = 0; layer <= total; ++layer) {
        hipLaunchKernelGGL(k_lane_receive, dim3(1), dim3(256), 0, stream_, dev_signals, dev_jobs, work,
                           layer, total, wait_ticks, reinterpret_cast<const float4*>(mapped_x),
                           reinterpret_cast<float4*>(x), hidden / 4);
        if (layer == total) break;
        const auto& t = layers[layer];
        launch_lane_iq<true>(t.gate, work, max_experts, x, act, rows, hidden, t.up_offset, limit, tables, stream_);
        launch_lane_iq<false>(t.down, work, max_experts, act, y, hidden, rows, t.down_offset, 0.0f, tables, stream_);
        hipLaunchKernelGGL(k_lane_reduce, dim3((hidden + 255) / 256), dim3(256), 0, stream_, work, mapped_y, y, hidden);
    }
    hipGraph_t graph = nullptr;
    DSV41_HIP_CHECK(hipStreamEndCapture(stream_, &graph));
    const auto result = hipGraphInstantiate(&exec_, graph, nullptr, nullptr, 0);
    (void)hipGraphDestroy(graph);
    DSV41_HIP_CHECK(result);
}

IqLaneChain::~IqLaneChain() {
    cancel();
    HipDeviceGuard guard(device_, std::nothrow);
    if (!guard.ok()) return;
    if (stream_) (void)hipStreamSynchronize(stream_);
    if (exec_) (void)hipGraphExecDestroy(exec_);
    if (stream_) (void)hipStreamDestroy(stream_);
}

void IqLaneChain::begin() {
    auto* signals = mailbox_.as<LaneSignals>();
    std::atomic_ref(signals->ready).store(0, std::memory_order_relaxed);
    std::atomic_ref(signals->done).store(0, std::memory_order_relaxed);
    HipDeviceGuard guard(device_);
    DSV41_HIP_CHECK(hipGraphLaunch(exec_, stream_));
#ifdef _WIN32
    // WDDM batches submissions; querying the stream flushes the graph to the GPU so the
    // receive kernel is already polling the mailbox when the host rings the first doorbell.
    const hipError_t flushed = hipStreamQuery(stream_);
    if (flushed != hipErrorNotReady) DSV41_HIP_CHECK(flushed);
#endif
    active_ = true;
}

void IqLaneChain::submit(unsigned layer, const uint8_t* const* experts, const float* weights, int count) {
    auto* signals = mailbox_.as<LaneSignals>();
    auto& job = reinterpret_cast<LaneJob*>(signals + 1)[layer];
    for (int i = 0; i < count; ++i) {
        job.expert[i] = experts[i];
        job.weight[i] = weights[i];
    }
    job.count = count;
    std::atomic_ref(signals->ready).store(layer + 1, std::memory_order_release);
}

bool IqLaneChain::wait(unsigned layer) {
    const auto done = std::atomic_ref(mailbox_.as<LaneSignals>()->done);
    unsigned spins = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    for (;;) {
        const auto completed = done.load(std::memory_order_acquire);
        if (completed >= layer + 1) return completed != kLaneAborted;
        if (++spins % 256 == 0 && std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("HIP expert lane chain did not signal completion");
        }
        DSV41_CPU_PAUSE();
    }
}

bool IqLaneChain::finish() {
    const bool completed = wait(layer_count_ - 1);
    if (!completed) cancel();
    active_ = false;
    return completed;
}

void IqLaneChain::cancel() noexcept {
    if (!active_) return;
    std::atomic_ref(mailbox_.as<LaneSignals>()->ready).store(kLaneAborted, std::memory_order_release);
    HipDeviceGuard guard(device_, std::nothrow);
    if (guard.ok()) (void)hipStreamSynchronize(stream_);
    active_ = false;
}

template <bool kPair>
static bool launch_iq(GgmlType type, const uint8_t* Wb, const uint8_t* W2, const float* x, float* y,
                      int rows, int cols, float scale, bool accumulate, float limit,
                      const GpuIqTables& tables, hipStream_t stream) {
    dim3 grid(kPair ? (rows + 3) / 4 : (rows + 7) / 8);
    dim3 block(128);
    switch (type) {
        case GgmlType::IQ2_S:
            hipLaunchKernelGGL(k_gemv_iq2_s<kPair>, grid, block, 0, stream,
                               Wb, x, y, rows, cols, scale, accumulate, tables.iq2s.as<uint64_t>(), W2, limit);
            return true;
        case GgmlType::IQ2_XXS:
            hipLaunchKernelGGL(k_gemv_iq2_xxs<kPair>, grid, block, 0, stream,
                               Wb, x, y, rows, cols, scale, accumulate, tables.iq2xxs.as<uint64_t>(), W2, limit);
            return true;
        case GgmlType::IQ3_XXS:
            hipLaunchKernelGGL(k_gemv_iq3_xxs<kPair>, grid, block, 0, stream,
                               Wb, x, y, rows, cols, scale, accumulate, tables.iq3xxs.as<uint32_t>(), W2, limit);
            return true;
        case GgmlType::IQ1_S:
            hipLaunchKernelGGL(k_gemv_iq1_s<kPair>, grid, block, 0, stream,
                               Wb, x, y, rows, cols, scale, accumulate, tables.iq1s.as<uint64_t>(), W2, limit);
            return true;
        case GgmlType::IQ2_XS:
            hipLaunchKernelGGL(k_gemv_iq2_xs<kPair>, grid, block, 0, stream,
                               Wb, x, y, rows, cols, scale, accumulate, tables.iq2xs.as<uint64_t>(), W2, limit);
            return true;
        case GgmlType::Q2_K:
            hipLaunchKernelGGL(k_gemv_q2_k<kPair>, grid, block, 0, stream,
                               Wb, x, y, rows, cols, scale, accumulate, nullptr, W2, limit);
            return true;
        default:
            return false;
    }
}

template <bool kPair>
static bool launch_iq_batch(GgmlType type, const IqBatch& b, int n, const float* x, float* y,
                            int rows, int cols, float limit, const GpuIqTables& tables, hipStream_t stream) {
    if (n <= 0 || n > kIqMaxBatch) return false;
    dim3 grid(kPair ? (rows + 3) / 4 : (rows + 7) / 8, n);
    dim3 block(128);
    switch (type) {
        case GgmlType::IQ2_S:
            hipLaunchKernelGGL(k_gemv_iq2_s_batch<kPair>, grid, block, 0, stream,
                               b, x, y, rows, cols, tables.iq2s.as<uint64_t>(), limit);
            return true;
        case GgmlType::IQ2_XXS:
            hipLaunchKernelGGL(k_gemv_iq2_xxs_batch<kPair>, grid, block, 0, stream,
                               b, x, y, rows, cols, tables.iq2xxs.as<uint64_t>(), limit);
            return true;
        case GgmlType::IQ3_XXS:
            hipLaunchKernelGGL(k_gemv_iq3_xxs_batch<kPair>, grid, block, 0, stream,
                               b, x, y, rows, cols, tables.iq3xxs.as<uint32_t>(), limit);
            return true;
        case GgmlType::IQ1_S:
            hipLaunchKernelGGL(k_gemv_iq1_s_batch<kPair>, grid, block, 0, stream,
                               b, x, y, rows, cols, tables.iq1s.as<uint64_t>(), limit);
            return true;
        case GgmlType::IQ2_XS:
            hipLaunchKernelGGL(k_gemv_iq2_xs_batch<kPair>, grid, block, 0, stream,
                               b, x, y, rows, cols, tables.iq2xs.as<uint64_t>(), limit);
            return true;
        case GgmlType::Q2_K:
            hipLaunchKernelGGL(k_gemv_q2_k_batch<kPair>, grid, block, 0, stream,
                               b, x, y, rows, cols, static_cast<const void*>(nullptr), limit);
            return true;
        default:
            return false;
    }
}

bool gpu_gemv_iq_swiglu_batch(GgmlType type, const void* const* W_gate, const void* const* W_up, int n,
                              const float* x, float* out, int rows, int cols, float limit,
                              const GpuIqTables& tables, hipStream_t stream) {
    if (n <= 0 || n > kIqMaxBatch) return false;
    IqBatch b{};
    for (int e = 0; e < n; ++e) {
        b.w[e] = static_cast<const uint8_t*>(W_gate[e]);
        b.w2[e] = static_cast<const uint8_t*>(W_up[e]);
        b.scale[e] = 1.0f;
    }
    b.x_stride = 0;
    b.y_stride = rows;
    return launch_iq_batch<true>(type, b, n, x, out, rows, cols, limit, tables, stream);
}

bool gpu_gemv_iq_batch(GgmlType type, const void* const* W, const float* scale, int n, const float* x, float* y,
                       int rows, int cols, const GpuIqTables& tables, hipStream_t stream) {
    if (n <= 0 || n > kIqMaxBatch) return false;
    IqBatch b{};
    for (int e = 0; e < n; ++e) {
        b.w[e] = static_cast<const uint8_t*>(W[e]);
        b.scale[e] = scale[e];
    }
    b.x_stride = cols;
    b.y_stride = rows;
    return launch_iq_batch<false>(type, b, n, x, y, rows, cols, 0.0f, tables, stream);
}

template <bool kPair>
static bool launch_iq_job(GgmlType type, const IqFfnJob* job, size_t offset, int cap, const float* x, float* y,
                          int rows, int cols, float limit, const GpuIqTables& tables, hipStream_t stream) {
    if (cap <= 0 || cap > kIqMaxBatch) return false;
    const dim3 grid(kPair ? (rows + 3) / 4 : (rows + 7) / 8, cap), block(128);
    #define DSV41_JOB_LAUNCH(TYPE, NAME, TABLE) \
        case GgmlType::TYPE: \
            hipLaunchKernelGGL(k_gemv_##NAME##_job<kPair>, grid, block, 0, stream, \
                               job, offset, x, y, rows, cols, TABLE, limit); \
            return true
    switch (type) {
        DSV41_JOB_LAUNCH(IQ2_S, iq2_s, tables.iq2s.as<uint64_t>());
        DSV41_JOB_LAUNCH(IQ2_XXS, iq2_xxs, tables.iq2xxs.as<uint64_t>());
        DSV41_JOB_LAUNCH(IQ3_XXS, iq3_xxs, tables.iq3xxs.as<uint32_t>());
        DSV41_JOB_LAUNCH(IQ1_S, iq1_s, tables.iq1s.as<uint64_t>());
        DSV41_JOB_LAUNCH(IQ2_XS, iq2_xs, tables.iq2xs.as<uint64_t>());
        DSV41_JOB_LAUNCH(Q2_K, q2_k, static_cast<const void*>(nullptr));
        default: return false;
    }
    #undef DSV41_JOB_LAUNCH
}

void gpu_iq_job_fetch(const IqFfnJob* mapped_job, IqFfnJob* device_job, hipStream_t stream) {
    hipLaunchKernelGGL(k_iq_job_fetch, dim3(1), dim3(32), 0, stream, mapped_job, device_job);
}

bool gpu_gemv_iq_swiglu_job(GgmlType type, const IqFfnJob* job, size_t up_offset, int cap,
                            const float* x, float* out, int rows, int cols, float limit,
                            const GpuIqTables& tables, hipStream_t stream) {
    return launch_iq_job<true>(type, job, up_offset, cap, x, out, rows, cols, limit, tables, stream);
}

bool gpu_gemv_iq_down_job(GgmlType type, const IqFfnJob* job, size_t down_offset, int cap,
                          const float* x, float* rows_y, int rows, int cols,
                          const GpuIqTables& tables, hipStream_t stream) {
    return launch_iq_job<false>(type, job, down_offset, cap, x, rows_y, rows, cols, 0.0f, tables, stream);
}

void gpu_sum_rows_job_f32(float* dst, const float* src, const IqFfnJob* job, int len, hipStream_t stream) {
    hipLaunchKernelGGL(k_sum_rows_job_f32, dim3((len + 255) / 256), dim3(256), 0, stream, dst, src, job, len);
}

void gpu_gemv_iq(GgmlType type, const void* W, const float* x, float* y,
                 int rows, int cols, float scale, bool accumulate,
                 const GpuIqTables& tables, hipStream_t stream) {
    if (!launch_iq<false>(type, static_cast<const uint8_t*>(W), nullptr, x, y, rows, cols, scale, accumulate,
                          0.0f, tables, stream)) {
        std::fprintf(stderr, "[gpu_gemv_iq] unsupported type %s\n", ggml_type_name(type));
        std::abort();
    }
}

bool gpu_gemv_iq_swiglu(GgmlType type, const void* W_gate, const void* W_up, const float* x, float* out,
                        int rows, int cols, float limit, const GpuIqTables& tables, hipStream_t stream) {
    return launch_iq<true>(type, static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up), x, out,
                           rows, cols, 1.0f, false, limit, tables, stream);
}

template <bool Pair>
static void launch_iq_tiles(GgmlType type, const IqExpertTile* tiles, int n_tiles, int mat,
                            const float* x, float* y, int rows, int cols, float limit,
                            const GpuIqTables& tables, hipStream_t stream) {
    const dim3 grid(Pair ? (rows + 3) / 4 : (rows + 7) / 8, n_tiles);
    const dim3 block(128);
    #define DSV41_LAUNCH_TILE(TYPE, NAME, TABLE) \
        case GgmlType::TYPE: \
            hipLaunchKernelGGL(k_gemv_##NAME##_tiles<Pair>, grid, block, 0, stream, \
                               tiles, mat, x, y, rows, cols, TABLE, limit); \
            break
    switch (type) {
        DSV41_LAUNCH_TILE(IQ2_S, iq2_s, tables.iq2s.as<uint64_t>());
        DSV41_LAUNCH_TILE(IQ2_XXS, iq2_xxs, tables.iq2xxs.as<uint64_t>());
        DSV41_LAUNCH_TILE(IQ3_XXS, iq3_xxs, tables.iq3xxs.as<uint32_t>());
        DSV41_LAUNCH_TILE(IQ1_S, iq1_s, tables.iq1s.as<uint64_t>());
        DSV41_LAUNCH_TILE(IQ2_XS, iq2_xs, tables.iq2xs.as<uint64_t>());
        DSV41_LAUNCH_TILE(Q2_K, q2_k, static_cast<const void*>(nullptr));
        default: std::abort();
    }
    #undef DSV41_LAUNCH_TILE
}

void gpu_iq_expert_tiles(GgmlType type, const IqExpertTile* tiles, int n_tiles, IqProjection projection,
                          const float* x, float* y, int rows, int cols, float limit,
                          const GpuIqTables& tables, hipStream_t stream) {
    if (!n_tiles) return;
    if (projection == IqProjection::SwiGLU) {
        launch_iq_tiles<true>(type, tiles, n_tiles, 0, x, y, rows, cols, limit, tables, stream);
    } else {
        launch_iq_tiles<false>(type, tiles, n_tiles, static_cast<int>(projection), x, y,
                               rows, cols, limit, tables, stream);
    }
}

} // namespace dsv41
