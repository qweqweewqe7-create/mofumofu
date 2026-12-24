#include "kernels.hpp"
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace rdna4::vision {
namespace {
using half8 = __attribute__((ext_vector_type(8))) _Float16;
using float8 = __attribute__((ext_vector_type(8))) float;

// Wave32 layout: the lane's low four bits pick a row of a and b, its top bit one half of the 16 inner elements.
// The result holds b's row in the low bits and eight of a's rows: (lane >> 4) * 8 + element.
__device__ __forceinline__ float8 wmma(half8 a, half8 b, float8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}
__device__ __forceinline__ float swap_halves(float v) { // The value of lane ^ 16.
#if defined(__HIP_DEVICE_COMPILE__)
    const int b = __float_as_int(v);
    return __int_as_float((int)__builtin_amdgcn_permlanex16(b, b, 0x76543210, 0xFEDCBA98, false, false));
#else
    return v;
#endif
}
__device__ __forceinline__ float exp2_fast(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return x;
#endif
}
template <class T> __device__ __forceinline__ T load(const void* p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(T));
    return v;
}
__device__ __forceinline__ half8 as_half8(uint4 v) { return load<half8>(&v); }
__device__ __forceinline__ half8 narrow(float8 v) { return __builtin_convertvector(v, half8); }

template <Activation A> __device__ __forceinline__ float activate(float x) {
    if constexpr (A == Activation::GeluTanh)
        return 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x)));
    if constexpr (A == Activation::GeluErf) return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
    return x;
}

struct PatchAt { int x, y; };
__device__ __forceinline__ PatchAt patch_at(int n, const Patches& p) {
    int token = n / (p.merge * p.merge);
    const int in = n % (p.merge * p.merge);
    const int wy = token / (p.window * p.nx), height = min(p.window, p.ny - wy * p.window);
    token -= wy * p.window * p.nx;
    const int wx = token / (p.window * height), width = min(p.window, p.nx - wx * p.window);
    token -= wx * p.window * height;
    return {(wx * p.window + token % width) * p.merge + in % p.merge,
            (wy * p.window + token / width) * p.merge + in / p.merge};
}
__device__ __forceinline__ float patch_sum(const std::uint8_t* __restrict__ rgb, const float* __restrict__ weight,
                                           const Patches& p, PatchAt at, int e, float sum) {
    const int gx = p.nx * p.merge;
    const std::uint8_t* px = rgb + ((size_t)at.y * p.patch * gx + at.x) * p.patch * 3;
    const float* w = weight + (size_t)e * p.patch * p.patch * 3;
    for (int row = 0; row < p.patch; ++row)
        for (int col = 0; col < p.patch; ++col) {
            const std::uint8_t* c = px + ((size_t)row * gx * p.patch + col) * 3;
#pragma unroll
            for (int ch = 0; ch < 3; ++ch)
                sum += (c[ch] * p.scale[ch] + p.shift[ch]) * w[(ch * p.patch + row) * p.patch + col];
        }
    return sum;
}

__global__ void k_patch_embed(const std::uint8_t* __restrict__ rgb, const float* __restrict__ weight,
                              const float* __restrict__ bias, const float* __restrict__ positions,
                              float* __restrict__ x, Patches p, PositionGrid kind) {
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int n = (int)(index / p.width), e = (int)(index % p.width);
    if (n >= p.nx * p.ny * p.merge * p.merge) return;
    const auto at = patch_at(n, p);
    const int gx = p.nx * p.merge, gy = p.ny * p.merge;
    float sum = patch_sum(rgb, weight, p, at, e, bias ? bias[e] : 0);
    if (kind == PositionGrid::None) {
        x[index] = sum;
        return;
    }
    const int last = p.position_side - 1;
    float fy, fx;
    if (kind == PositionGrid::Corners) {
        fy = gy > 1 ? (float)at.y * last / (gy - 1) : 0;
        fx = gx > 1 ? (float)at.x * last / (gx - 1) : 0;
    } else {
        const int raster = at.y * gx + at.x;
        fy = fminf(fmaxf((raster / gy + 0.5f) * p.position_side / gx - 0.5f, 0), last);
        fx = fminf(fmaxf((raster % gy + 0.5f) * p.position_side / gy - 0.5f, 0), last);
    }
    const int y0 = min((int)fy, last), x0 = min((int)fx, last), y1 = min(y0 + 1, last), x1 = min(x0 + 1, last);
    const float wy = fy - y0, wx = fx - x0;
    const auto grid = [&](int gy_, int gx_) { return positions[((size_t)gy_ * p.position_side + gx_) * p.width + e]; };
    sum += (grid(y0, x0) * (1 - wx) + grid(y0, x1) * wx) * (1 - wy) + (grid(y1, x0) * (1 - wx) + grid(y1, x1) * wx) * wy;
    x[index] = sum;
}

__global__ void k_patch_embed_axes(const std::uint8_t* __restrict__ rgb, const float* __restrict__ weight,
                                   const float* __restrict__ columns, const float* __restrict__ lines,
                                   float* __restrict__ x, Patches p) {
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int n = (int)(index / p.width), e = (int)(index % p.width);
    if (n >= p.nx * p.ny * p.merge * p.merge) return;
    const auto at = patch_at(n, p);
    x[index] = patch_sum(rgb, weight, p, at, e, 0) + columns[(size_t)at.x * p.width + e] + lines[(size_t)at.y * p.width + e];
}

__device__ __forceinline__ float swap_eights(float v) { // The value of lane ^ 8.
#if defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
#else
    return v;
#endif
}
__device__ __forceinline__ float wave_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
#endif
    v += swap_eights(v);
    return v + swap_halves(v);
}

// One wave per row. Without a bias the mean stays, too.
template <class Out>
__global__ void k_layer_norm(const float* x, const float* __restrict__ weight, const float* __restrict__ bias, Out* h,
                             int rows, int width, float eps) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* in = x + (size_t)row * width;
    float sum = 0;
    for (int i = lane * 4; i < width; i += 128) {
        const auto v = load<float4>(in + i);
        sum += v.x + v.y + v.z + v.w;
    }
    const float mean = bias ? wave_sum(sum) / width : 0;
    float square = 0;
    for (int i = lane * 4; i < width; i += 128) {
        const auto v = load<float4>(in + i);
        const float a = v.x - mean, b = v.y - mean, c = v.z - mean, d = v.w - mean;
        square += a * a + b * b + c * c + d * d;
    }
    const float scale = 1.0f / sqrtf(wave_sum(square) / width + eps);
    Out* out = h + (size_t)row * width;
    for (int i = lane * 4; i < width; i += 128) {
        const auto v = load<float4>(in + i), w = load<float4>(weight + i);
        const auto b = bias ? load<float4>(bias + i) : make_float4(0, 0, 0, 0);
        const Out y[4] = {(Out)((v.x - mean) * scale * w.x + b.x), (Out)((v.y - mean) * scale * w.y + b.y),
                          (Out)((v.z - mean) * scale * w.z + b.z), (Out)((v.w - mean) * scale * w.w + b.w)};
        __builtin_memcpy(out + i, y, sizeof(y));
    }
}

__device__ __forceinline__ float square(float4 v) { return v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
__device__ __forceinline__ void store_scaled(_Float16* out, float4 v, float scale, float4 w) {
    const _Float16 y[4] = {(_Float16)(v.x * scale * w.x), (_Float16)(v.y * scale * w.y), (_Float16)(v.z * scale * w.z),
                           (_Float16)(v.w * scale * w.w)};
    __builtin_memcpy(out, y, sizeof(y));
}

// One wave per row. Without y only the norm of x is taken.
__global__ void k_residual_rms(const float* __restrict__ y, const float* __restrict__ after, float* __restrict__ x,
                               const float* __restrict__ before, _Float16* __restrict__ h, int rows, int width, float eps) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    float* at = x + (size_t)row * width;
    float sum = 0;
    if (y) {
        const float* in = y + (size_t)row * width;
        for (int i = lane * 4; i < width; i += 128) sum += square(load<float4>(in + i));
        const float scale = 1.0f / sqrtf(wave_sum(sum) / width + eps);
        sum = 0;
        for (int i = lane * 4; i < width; i += 128) {
            const auto v = load<float4>(in + i), w = load<float4>(after + i);
            auto r = load<float4>(at + i);
            r.x += v.x * scale * w.x;
            r.y += v.y * scale * w.y;
            r.z += v.z * scale * w.z;
            r.w += v.w * scale * w.w;
            __builtin_memcpy(at + i, &r, sizeof(r));
            sum += square(r);
        }
    } else {
        for (int i = lane * 4; i < width; i += 128) sum += square(load<float4>(at + i));
    }
    const float scale = 1.0f / sqrtf(wave_sum(sum) / width + eps);
    _Float16* out = h + (size_t)row * width;
    for (int i = lane * 4; i < width; i += 128) store_scaled(out + i, load<float4>(at + i), scale, load<float4>(before + i));
}

// One wave per token.
__global__ void k_pool_rms(const float* __restrict__ x, const float* __restrict__ shift, const float* __restrict__ scale,
                           _Float16* __restrict__ h, int tokens, int patches, int width, float eps) {
    const int token = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (token >= tokens) return;
    const float* in = x + (size_t)token * patches * width;
    const float gain = sqrtf((float)width) / patches;
    const auto pooled = [&](int i) __attribute__((always_inline)) {
        float4 v = make_float4(0, 0, 0, 0);
        for (int p = 0; p < patches; ++p) {
            const auto r = load<float4>(in + (size_t)p * width + i);
            v.x += r.x;
            v.y += r.y;
            v.z += r.z;
            v.w += r.w;
        }
        const auto b = load<float4>(shift + i), s = load<float4>(scale + i);
        return make_float4((v.x * gain - b.x) * s.x, (v.y * gain - b.y) * s.y, (v.z * gain - b.z) * s.z,
                           (v.w * gain - b.w) * s.w);
    };
    float sum = 0;
    for (int i = lane * 4; i < width; i += 128) sum += square(pooled(i));
    const float norm = 1.0f / sqrtf(wave_sum(sum) / width + eps);
    for (int i = lane * 4; i < width; i += 128)
        store_scaled(h + (size_t)token * width + i, pooled(i), norm, make_float4(1, 1, 1, 1));
}

// 128 x 128 outputs per block: each of the 8 waves owns 64 rows x 32 columns and reads both operands from LDS, where
// 32 inner elements are ready while the next 32 are being fetched.
template <Output O, Activation A>
__global__ void __launch_bounds__(256) k_gemm(const _Float16* __restrict__ x, int x_stride,
                                              const _Float16* __restrict__ w, const float* __restrict__ bias,
                                              void* __restrict__ y, int y_stride, int rows, int columns, int depth) {
    __shared__ uint4 x_sh[2][128][4], w_sh[2][128][4];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, i16 = lane & 15, half = lane >> 4;
    const int m0 = blockIdx.y * 128, n0 = blockIdx.x * 128;
    const int fetch_row = tid >> 1, fetch_at = (tid & 1) * 2;
    const _Float16* xp = m0 + fetch_row < rows ? x + (size_t)(m0 + fetch_row) * x_stride + fetch_at * 8 : nullptr;
    const _Float16* wp = n0 + fetch_row < columns ? w + (size_t)(n0 + fetch_row) * depth + fetch_at * 8 : nullptr;
    // Rotating the columns by the row spreads one wave's reads over the LDS banks.
    const int c0 = (fetch_at + 0) ^ (fetch_row & 3), c1 = (fetch_at + 1) ^ (fetch_row & 3), turn = i16 & 3;
    const int xm = (wave >> 2) * 64, wn = (wave & 3) * 32;

    float8 acc[2][4];
#pragma unroll
    for (auto& row : acc)
#pragma unroll
        for (auto& a : row) a = 0.0f;

    uint4 f[4];
    const auto fetch = [&](int k) __attribute__((always_inline)) {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        f[0] = xp ? load<uint4>(xp + k) : zero;
        f[1] = xp ? load<uint4>(xp + k + 8) : zero;
        f[2] = wp ? load<uint4>(wp + k) : zero;
        f[3] = wp ? load<uint4>(wp + k + 8) : zero;
    };
    const auto put = [&](int buffer) __attribute__((always_inline)) {
        x_sh[buffer][fetch_row][c0] = f[0];
        x_sh[buffer][fetch_row][c1] = f[1];
        w_sh[buffer][fetch_row][c0] = f[2];
        w_sh[buffer][fetch_row][c1] = f[3];
    };
    fetch(0);
    put(0);
    __syncthreads();
    for (int k = 0, buffer = 0; k < depth; k += 32, buffer ^= 1) {
        const bool more = k + 32 < depth;
        if (more) fetch(k + 32);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int c = (s * 2 + half) ^ turn;
            half8 b[4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) b[mi] = as_half8(x_sh[buffer][xm + mi * 16 + i16][c]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const half8 a = as_half8(w_sh[buffer][wn + ni * 16 + i16][c]);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) acc[ni][mi] = wmma(a, b[mi], acc[ni][mi]);
            }
        }
        if (more) {
            put(buffer ^ 1);
            __syncthreads();
        }
    }
    if constexpr (A == Activation::Geglu || A == Activation::Swiglu) {
        static_assert(O == Output::Half && kGateBlock == 16);
        const int n = (n0 + wn) / 2 + half * 8;
        if (n0 + wn >= columns) return;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int m = m0 + xm + mi * 16 + i16;
            if (m >= rows) continue;
            float8 v;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float gate = acc[0][mi][l], partner = acc[1][mi][l];
                v[l] = A == Activation::Geglu ? activate<Activation::GeluTanh>(gate) * partner
                                              : gate / (1.0f + expf(-gate)) * (partner * (1.0f / kSwigluScale));
            }
            const half8 out = narrow(v);
            __builtin_memcpy((_Float16*)y + (size_t)m * y_stride + n, &out, sizeof(out));
        }
        return;
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int n = n0 + wn + ni * 16 + half * 8;
        if (n >= columns) continue;
        const float8 shift = bias ? load<float8>(bias + n) : float8(0.0f);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int m = m0 + xm + mi * 16 + i16;
            if (m >= rows) continue;
            const size_t at = (size_t)m * y_stride + n;
            float8 v = acc[ni][mi] + shift;
            if constexpr (A != Activation::None)
#pragma unroll
                for (int l = 0; l < 8; ++l) v[l] = activate<A>(v[l]);
            if constexpr (O == Output::Half) {
                const half8 out = narrow(v);
                __builtin_memcpy((_Float16*)y + at, &out, sizeof(out));
            } else {
                if constexpr (O == Output::Add) v += load<float8>((const float*)y + at);
                __builtin_memcpy((float*)y + at, &v, sizeof(v));
            }
        }
    }
}

// One wave per 8 rows and head. Q and K: a lane rotates four pairs of one row. V: a lane gathers one column.
__global__ void k_split_heads(const _Float16* __restrict__ qkv, const float* __restrict__ lines,
                              const float* __restrict__ columns, _Float16* __restrict__ q, _Float16* __restrict__ k,
                              _Float16* __restrict__ v, Patches p, int rows, int capacity, int heads, int head) {
    const int item = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int n0 = item / heads * 8, h = item % heads, n = n0 + (lane & 7);
    if (n0 >= rows) return;
    const int width = heads * head, half = head / 2, quarter = head / 4;
    const int padded = (head + kHeadAlign - 1) / kHeadAlign * kHeadAlign;
    if (n < rows) {
        const auto at = patch_at(n, p);
        const _Float16* in = qkv + (size_t)n * width * 3 + h * head;
        const size_t to = ((size_t)h * capacity + n) * padded;
        const auto turn = [&](const _Float16* from, _Float16* out, int i, int count) __attribute__((always_inline)) {
            _Float16 lo[4], hi[4];
            __builtin_memcpy(lo, from + i, sizeof(lo));
            __builtin_memcpy(hi, from + i + half, sizeof(hi));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pair = min(i + j, half - 1);
                const auto cs = load<float2>(pair < quarter ? lines + ((size_t)at.y * quarter + pair) * 2
                                                             : columns + ((size_t)at.x * quarter + pair - quarter) * 2);
                const float a = lo[j], b = hi[j];
                lo[j] = (_Float16)(a * cs.x - b * cs.y);
                hi[j] = (_Float16)(b * cs.x + a * cs.y);
            }
            if (count == 4) {
                __builtin_memcpy(out + i, lo, sizeof(lo));
                __builtin_memcpy(out + i + half, hi, sizeof(hi));
            } else {
                for (int j = 0; j < count; ++j) {
                    out[i + j] = lo[j];
                    out[i + half + j] = hi[j];
                }
            }
        };
        for (int i = (lane >> 3) * 4; i < half; i += 16) {
            turn(in, q + to, i, min(4, half - i));
            turn(in + width, k + to, i, min(4, half - i));
        }
    }
    const _Float16* in = qkv + (size_t)n0 * width * 3 + 2 * width + h * head;
    for (int d = lane; d < head; d += 32) {
        _Float16 column[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) column[j] = n0 + j < rows ? in[(size_t)j * width * 3 + d] : (_Float16)0;
        __builtin_memcpy(v + ((size_t)h * padded + d) * capacity + n0, column, sizeof(column));
    }
}

// The same shape of work. Each row and head first needs its three mean squares.
__global__ void k_split_heads_rms(const _Float16* __restrict__ qkv, const float* __restrict__ q_scale,
                                  const float* __restrict__ k_scale, const float* __restrict__ rotary,
                                  _Float16* __restrict__ q, _Float16* __restrict__ k, _Float16* __restrict__ v, Patches p,
                                  int rows, int capacity, int heads, int head, float eps) {
    const int item = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int n0 = item / heads * 8, h = item % heads, n = n0 + (lane & 7);
    if (n0 >= rows) return;
    const int width = heads * head, half = head / 2, quarter = head / 4;
    const int padded = (head + kHeadAlign - 1) / kHeadAlign * kHeadAlign;
    const auto at = patch_at(n, p);
    const size_t to = ((size_t)h * capacity + n) * padded;
    const _Float16* in = qkv + (size_t)min(n, rows - 1) * width * 3 + h * head;
    // Four lanes share a row: pair i holds elements i and i + quarter of the head's first or second half.
    const auto split = [&](const _Float16* from, const float* scale, _Float16* out) __attribute__((always_inline)) {
        float sum = 0;
        for (int i = lane >> 3; i < half; i += 4) {
            const float a = from[i], b = from[i + half];
            sum += a * a + b * b;
        }
        sum += swap_eights(sum);
        sum += swap_halves(sum);
        const float norm = 1.0f / sqrtf(sum / head + eps);
        if (n >= rows) return;
        for (int i = lane >> 3; i < half; i += 4) {
            const int e = i < quarter ? i : i + quarter;
            const auto cs = load<float2>(rotary + ((size_t)(i < quarter ? at.x : at.y) * quarter + i % quarter) * 2);
            const float a = from[e] * norm * scale[e], b = from[e + quarter] * norm * scale[e + quarter];
            out[i] = (_Float16)(a * cs.x - b * cs.y);
            out[i + half] = (_Float16)(b * cs.x + a * cs.y);
        }
    };
    split(in, q_scale, q + to);
    split(in + width, k_scale, k + to);
    const _Float16* values = qkv + (size_t)n0 * width * 3 + 2 * width + h * head;
    float norm[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float sum = 0;
        if (n0 + j < rows)
            for (int d = lane; d < head; d += 32) {
                const float a = values[(size_t)j * width * 3 + d];
                sum += a * a;
            }
        norm[j] = 1.0f / sqrtf(wave_sum(sum) / head + eps);
    }
    for (int d = lane; d < head; d += 32) {
        _Float16 column[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            column[j] = n0 + j < rows ? (_Float16)(values[(size_t)j * width * 3 + d] * norm[j]) : (_Float16)0;
        __builtin_memcpy(v + ((size_t)h * padded + d) * capacity + n0, column, sizeof(column));
    }
}

// A block computes 256 query rows of one head (128 of a wide one, for want of registers), each of its 8 waves the same
// number of them, against all keys, 64 at a time from LDS. The
// softmax runs online: every query keeps the largest score seen (raised in steps of at least kRaise) and its sum.
template <int DT> inline constexpr int kQueryTiles = DT > 6 ? 1 : 2;
template <int DT>
__global__ void __launch_bounds__(256) k_attention(const _Float16* __restrict__ q, const _Float16* __restrict__ k,
                                                   const _Float16* __restrict__ v, _Float16* __restrict__ out, int rows,
                                                   int capacity, int heads, int head, float divisor) {
    constexpr int kPadded = DT * 16, kTile = 64, kQT = kQueryTiles<DT>, kVectors = kTile * kPadded / 8, kFetch = kVectors * 2 / 256;
    constexpr float kRaise = 4.0f, kLog2e = 1.44269504088896340736f;
    static_assert(kVectors * 2 % 256 == 0);
    __shared__ uint4 k_sh[2][kTile][DT * 2], v_sh[2][kPadded][kTile / 8];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, i16 = lane & 15, half = lane >> 4;
    const int h = blockIdx.y, m0 = (blockIdx.x * 8 + wave) * 16 * kQT + i16;
    const _Float16* kh = k + (size_t)h * capacity * kPadded;
    const _Float16* vh = v + (size_t)h * capacity * kPadded;
    const float scale = kLog2e / divisor;

    half8 query[kQT][DT];
    float8 result[kQT][DT];
    float top[kQT], sum[kQT];
#pragma unroll
    for (int r = 0; r < kQT; ++r) {
        top[r] = -1e30f;
        sum[r] = 0;
#pragma unroll
        for (int d = 0; d < DT; ++d) {
            query[r][d] = load<half8>(q + ((size_t)h * capacity + m0 + r * 16) * kPadded + d * 16 + half * 8);
            result[r][d] = 0.0f;
        }
    }
    uint4 next[kFetch];
    const auto fetch = [&](int n0) __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < kFetch; ++j) {
            const int i = tid + j * 256, c = i - kVectors;
            next[j] = load<uint4>(i < kVectors ? kh + (size_t)n0 * kPadded + i * 8
                                               : vh + (size_t)(c >> 3) * capacity + n0 + (c & 7) * 8);
        }
    };
    const auto put = [&](int buffer) __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < kFetch; ++j) {
            const int i = tid + j * 256, c = i - kVectors;
            if (i < kVectors) k_sh[buffer][0][i] = next[j];
            else v_sh[buffer][c >> 3][c & 7] = next[j];
        }
    };
    fetch(0);
    put(0);
    __syncthreads();
    for (int n0 = 0, buffer = 0; n0 < rows; n0 += kTile, buffer ^= 1) {
        const bool more = n0 + kTile < rows;
        if (more) fetch(n0 + kTile);
#pragma unroll
        for (int nt = 0; nt < kTile / 16; ++nt) {
            const int first = n0 + nt * 16 + half * 8;
            float8 score[kQT];
#pragma unroll
            for (int r = 0; r < kQT; ++r) score[r] = 0.0f;
#pragma unroll
            for (int d = 0; d < DT; ++d) {
                const half8 key = as_half8(k_sh[buffer][nt * 16 + i16][d * 2 + half]);
#pragma unroll
                for (int r = 0; r < kQT; ++r) score[r] = wmma(key, query[r][d], score[r]);
            }
            half8 weight[kQT];
#pragma unroll
            for (int r = 0; r < kQT; ++r) {
                float8 s = score[r] * scale;
                if (first + 8 > rows)
#pragma unroll
                    for (int l = 0; l < 8; ++l) if (first + l >= rows) s[l] = -1e30f;
                float peak = s[0];
#pragma unroll
                for (int l = 1; l < 8; ++l) peak = fmaxf(peak, s[l]);
                peak = fmaxf(peak, swap_halves(peak));
                if (peak > top[r] + kRaise) {
                    const float shrink = exp2_fast(fmaxf(top[r] - peak, -200.0f));
                    top[r] = peak;
                    sum[r] *= shrink;
#pragma unroll
                    for (int d = 0; d < DT; ++d) result[r][d] *= shrink;
                }
                float8 p;
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    p[l] = exp2_fast(fmaxf(s[l] - top[r], -200.0f));
                    sum[r] += p[l];
                }
                weight[r] = narrow(p);
            }
#pragma unroll
            for (int d = 0; d < DT; ++d) {
                const half8 value = as_half8(v_sh[buffer][d * 16 + i16][nt * 2 + half]);
#pragma unroll
                for (int r = 0; r < kQT; ++r) result[r][d] = wmma(value, weight[r], result[r][d]);
            }
        }
        if (more) {
            put(buffer ^ 1);
            __syncthreads();
        }
    }
#pragma unroll
    for (int r = 0; r < kQT; ++r) {
        const int m = m0 + r * 16;
        const float norm = 1.0f / (sum[r] + swap_halves(sum[r]));
        if (m >= rows) continue;
#pragma unroll
        for (int d = 0; d < DT; ++d) {
            const int column = d * 16 + half * 8;
            if (column >= head) continue;
            const half8 y = narrow(result[r][d] * norm);
            __builtin_memcpy(out + (size_t)m * heads * head + h * head + column, &y, sizeof(y));
        }
    }
}

void launched(const char* name) {
    if (const auto status = hipGetLastError(); status != hipSuccess)
        throw std::runtime_error(std::string("vision encoder: ") + name + ": " + hipGetErrorString(status));
}
dim3 waves(int count) { return dim3((count + 7) / 8); }
dim3 blocks(size_t items) { return dim3((unsigned)((items + 255) / 256)); }

template <Output O, Activation A>
void launch_gemm(hipStream_t stream, const _Float16* x, int x_stride, const _Float16* w, const float* bias, void* y,
                 int y_stride, int rows, int columns, int depth) {
    k_gemm<O, A><<<dim3((columns + 127) / 128, (rows + 127) / 128), dim3(256), 0, stream>>>(
        x, x_stride, w, bias, y, y_stride, rows, columns, depth);
}
} // namespace

void patch_embed(hipStream_t stream, const std::uint8_t* rgb, const float* weight, const float* bias,
                 const float* positions, float* x, const Patches& p, PositionGrid grid) {
    k_patch_embed<<<blocks((size_t)p.nx * p.ny * p.merge * p.merge * p.width), dim3(256), 0, stream>>>(
        rgb, weight, bias, positions, x, p, grid);
    launched("patch embedding");
}
void patch_embed_axes(hipStream_t stream, const std::uint8_t* rgb, const float* weight, const float* columns,
                      const float* lines, float* x, const Patches& p) {
    k_patch_embed_axes<<<blocks((size_t)p.nx * p.ny * p.merge * p.merge * p.width), dim3(256), 0, stream>>>(
        rgb, weight, columns, lines, x, p);
    launched("patch embedding");
}
void rms_norm(hipStream_t stream, const float* x, const float* weight, _Float16* h, int rows, int width, float eps) {
    k_residual_rms<<<waves(rows), dim3(256), 0, stream>>>(nullptr, nullptr, const_cast<float*>(x), weight, h, rows, width, eps);
    launched("norm");
}
void residual_rms(hipStream_t stream, const float* y, const float* after, float* x, const float* before, _Float16* h,
                  int rows, int width, float eps) {
    k_residual_rms<<<waves(rows), dim3(256), 0, stream>>>(y, after, x, before, h, rows, width, eps);
    launched("residual");
}
void pool_rms(hipStream_t stream, const float* x, const float* shift, const float* scale, _Float16* h, int tokens,
              int patches, int width, float eps) {
    k_pool_rms<<<waves(tokens), dim3(256), 0, stream>>>(x, shift, scale, h, tokens, patches, width, eps);
    launched("pooling");
}
void layer_norm(hipStream_t stream, const float* x, const float* weight, const float* bias, _Float16* h, int rows,
                int width, float eps) {
    k_layer_norm<<<waves(rows), dim3(256), 0, stream>>>(x, weight, bias, h, rows, width, eps);
    launched("layer norm");
}
void normalize(hipStream_t stream, float* x, const float* weight, const float* bias, int rows, int width, float eps) {
    k_layer_norm<<<waves(rows), dim3(256), 0, stream>>>(x, weight, bias, x, rows, width, eps);
    launched("norm");
}
void gemm(hipStream_t stream, const _Float16* x, int x_stride, const _Float16* w, const float* bias, void* y,
          int y_stride, int rows, int columns, int depth, Output output, Activation activation) {
    const auto run = [&]<Output O, Activation A> {
        if (output != O || activation != A) return false;
        launch_gemm<O, A>(stream, x, x_stride, w, bias, y, y_stride, rows, columns, depth);
        return true;
    };
    const bool known = run.template operator()<Output::Half, Activation::None>() ||
                       run.template operator()<Output::Half, Activation::GeluTanh>() ||
                       run.template operator()<Output::Half, Activation::GeluErf>() ||
                       run.template operator()<Output::Half, Activation::Geglu>() ||
                       run.template operator()<Output::Half, Activation::Swiglu>() ||
                       run.template operator()<Output::Add, Activation::None>() ||
                       run.template operator()<Output::Float, Activation::None>();
    if (!known || depth % kDepthAlign ||
        columns % (activation == Activation::Geglu || activation == Activation::Swiglu ? 2 * kGateBlock : 8))
        throw std::logic_error("vision encoder: unsupported product");
    launched("matrix product");
}
void split_heads(hipStream_t stream, const _Float16* qkv, const float* lines, const float* columns, _Float16* q,
                 _Float16* k, _Float16* v, const Patches& p, int rows, int row_capacity, int heads, int head) {
    k_split_heads<<<waves((rows + 7) / 8 * heads), dim3(256), 0, stream>>>(qkv, lines, columns, q, k, v, p, rows,
                                                                           row_capacity, heads, head);
    launched("head split");
}
void split_heads_rms(hipStream_t stream, const _Float16* qkv, const float* q_scale, const float* k_scale,
                     const float* rotary, _Float16* q, _Float16* k, _Float16* v, const Patches& p, int rows,
                     int row_capacity, int heads, int head, float eps) {
    if (head % 8) throw std::logic_error("vision encoder: unsupported head width");
    k_split_heads_rms<<<waves((rows + 7) / 8 * heads), dim3(256), 0, stream>>>(
        qkv, q_scale, k_scale, rotary, q, k, v, p, rows, row_capacity, heads, head, eps);
    launched("head split");
}
void attention(hipStream_t stream, const _Float16* q, const _Float16* k, const _Float16* v, _Float16* out, int first,
               int rows, int row_capacity, int heads, int head, float divisor) {
    const int padded = (head + kHeadAlign - 1) / kHeadAlign * kHeadAlign;
    q += (size_t)first * padded;
    k += (size_t)first * padded;
    v += first;
    out += (size_t)first * heads * head;
    const auto run = [&]<int DT> {
        const int block = 128 * kQueryTiles<DT>;
        k_attention<DT><<<dim3((rows + block - 1) / block, heads), dim3(256), 0, stream>>>(q, k, v, out, rows,
                                                                                           row_capacity, heads, head, divisor);
    };
    switch (padded / kHeadAlign) {
    case 5: run.template operator()<5>(); break;
    case 6: run.template operator()<6>(); break;
    case 8: run.template operator()<8>(); break;
    default: throw std::logic_error("vision encoder: unsupported head width");
    }
    launched("attention");
}
} // namespace rdna4::vision
