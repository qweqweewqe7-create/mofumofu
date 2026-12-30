// Many tokens at once: FP16 products with FP32 sums on the matrix units of RDNA 4.
#include "device.hpp"

#include <type_traits>

namespace rdna4::inkling2::gpu {
namespace {

using Half8 = __attribute__((ext_vector_type(8))) _Float16;
using Float8 = __attribute__((ext_vector_type(8))) float;

// 16 x 16 x 16: lane (h, i) holds columns 8h..8h+7 of row i of `a` and of `b` transposed, and rows 8h..8h+7 of column i of
// the result.
__device__ __forceinline__ Float8 wmma(Half8 a, Half8 b, Float8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a, (void)b;
    return c;
#endif
}
// Keeps the registers of a source from being written before every product that reads them has been issued. Reused at once,
// they now and then gave wrong results on gfx1201 (see the attention of backends/muse_glimmer/kernels.hip).
__device__ __forceinline__ void hold(const Half8& v) {
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : : "v"(v));
#else
    (void)v;
#endif
}
__device__ __forceinline__ Half8 splat(_Float16 v) { return {v, v, v, v, v, v, v, v}; }
__device__ __forceinline__ Half8 load8(const void* p) {
    Half8 v;
    __builtin_memcpy(&v, p, 16);
    return v;
}
__device__ __forceinline__ std::uint32_t perm(std::uint32_t high, std::uint32_t low, std::uint32_t select) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(high, low, select);
#else
    return high ^ low ^ select;
#endif
}

// Weights 32 * step + 16 * side + {0..15} of a row: read first, expanded to FP16 once they are needed.
template<Packed T> struct Weights;

template<> struct Weights<Packed::Nvfp4> {
    std::uint32_t codes[2], scale;
    static constexpr std::size_t row(int cols) { return std::size_t(cols) / 64 * 36; }
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const int group = (step & 1) * 2 + side;
        const auto* block = w + (step >> 1) * 36;
        const uint2 v = *reinterpret_cast<const uint2*>(block + 4 + 8 * group);
        codes[0] = v.x, codes[1] = v.y;
        scale = block[group];
    }
    // The upper bytes of FP16 0, 0.5, 1, 1.5, 2, 3, 4 and 6; the lower ones are zero.
    static __device__ __forceinline__ std::uint32_t bytes(std::uint32_t nibbles) {
        return perm(0x46444240u, 0x3e3c3800u, nibbles & 0x07070707u) | (nibbles & 0x08080808u) << 4;
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const {
        const std::uint32_t v[4] = {bytes(codes[0]), bytes(codes[1]), bytes(codes[0] >> 4), bytes(codes[1] >> 4)};
        std::uint32_t h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[2 * i] = perm(0u, v[i], 0x010c000cu);
            h[2 * i + 1] = perm(0u, v[i], 0x030c020cu);
        }
        const Half8 s = splat(static_cast<_Float16>(ik_half_scale(scale) * 2.f)); // Exact: 4 bits times 4 bits.
        a = load8(h) * s;
        b = load8(h + 4) * s;
    }
};

template<> struct Weights<Packed::Q8_0> {
    uint4 codes;
    std::uint16_t scale;
    static constexpr std::size_t row(int cols) { return std::size_t(cols) / 32 * 34; }
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* block = w + step * 34;
        __builtin_memcpy(&codes, block + 2 + 16 * side, 16);
        scale = *reinterpret_cast<const std::uint16_t*>(block);
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const {
        const std::uint32_t v[4] = {codes.x ^ 0x80808080u, codes.y ^ 0x80808080u, codes.z ^ 0x80808080u, codes.w ^ 0x80808080u};
        std::uint32_t h[8]; // 1024 + byte
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[2 * i] = perm(0x64646464u, v[i], 0x04010400u);
            h[2 * i + 1] = perm(0x64646464u, v[i], 0x04030402u);
        }
        _Float16 d;
        __builtin_memcpy(&d, &scale, 2);
        a = (load8(h) - splat(1152.f)) * splat(d);
        b = (load8(h + 4) - splat(1152.f)) * splat(d);
    }
};

template<> struct Weights<Packed::Bf16> {
    uint4 v[2];
    static constexpr std::size_t row(int cols) { return std::size_t(cols) * 2; }
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* p = reinterpret_cast<const uint4*>(w + step * 64 + side * 32);
        v[0] = p[0], v[1] = p[1];
    }
    static __device__ __forceinline__ Half8 half(uint4 q) {
        const std::uint32_t d[4] = {q.x, q.y, q.z, q.w};
        Half8 out;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[2 * i] = static_cast<_Float16>(bf16(d[i] & 0xffffu));
            out[2 * i + 1] = static_cast<_Float16>(bf16(d[i] >> 16));
        }
        return out;
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const { a = half(v[0]), b = half(v[1]); }
};

template<> struct Weights<Packed::F32> {
    float4 v[4];
    static constexpr std::size_t row(int cols) { return std::size_t(cols) * 4; }
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* p = reinterpret_cast<const float4*>(w + step * 128 + side * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = p[i];
    }
    static __device__ __forceinline__ Half8 half(float4 p, float4 q) {
        return {static_cast<_Float16>(p.x), static_cast<_Float16>(p.y), static_cast<_Float16>(p.z), static_cast<_Float16>(p.w),
                static_cast<_Float16>(q.x), static_cast<_Float16>(q.y), static_cast<_Float16>(q.z), static_cast<_Float16>(q.w)};
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const { a = half(v[0], v[1]), b = half(v[2], v[3]); }
};

// The activation of ik_situ() with the fast exponentials of the GPU.
__device__ __forceinline__ float situ(float g, float u) {
    const float q = __expf(-.5f * fmaxf(g, -80.f)), r = __expf(-.08f * fmaxf(u, -500.f));
    return 100.f * ((1.f - q) / (1.f + q)) * ((1.f - r) / (1.f + r)) / (1.f + q * q);
}

enum class Mode { Dense, ExpertUp, ExpertDown };
struct GemmArgs {
    GemmPart part[kGemmParts];
    int end[kGemmParts];
    int M, cols;
    ExpertArgs expert;
    const RouteTile* tiles;
    const std::int32_t *n_tiles, *perm;
    const _Float16* x;
    void* y;
};

// 64 rows of X times 128 rows of W. Every wave multiplies all rows of X with two strips of 16 rows of W: neighbours, or for
// ExpertUp the gate and the up projection of the same 16 outputs. Two halves of local memory take turns.
template<Packed T, Mode kMode> __global__ __launch_bounds__(128) void k_gemm(const GemmArgs a) {
    __shared__ __align__(16) _Float16 xs[2][kTileRows][32];
    __shared__ __align__(16) _Float16 ws[2][2 * kTileRows][32];
    __shared__ std::int32_t routes[kTileRows];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, li = lane & 15, lh = lane >> 4, row = t >> 1, side = t & 1;

    int rows, from, n0, cols, outputs;
    const std::uint8_t* w;
    const _Float16* x;
    void* y;
    float scale = 1.f;
    bool half = false;
    if constexpr (kMode == Mode::Dense) {
        int p = 0;
        while (int(blockIdx.x) >= a.end[p]) ++p;
        const auto& part = a.part[p];
        n0 = (blockIdx.x - (p ? a.end[p - 1] : 0)) * 128;
        from = blockIdx.y * kTileRows;
        rows = min(kTileRows, a.M - from);
        cols = a.cols, outputs = part.rows, w = part.w, x = part.x, y = part.y, half = part.half;
    } else {
        if (int(blockIdx.y) >= *a.n_tiles) return;
        const RouteTile tile = a.tiles[blockIdx.y];
        const ExpertRef ref = a.expert.refs[tile.expert];
        from = tile.first, rows = tile.count;
        x = a.x, y = a.y;
        if constexpr (kMode == Mode::ExpertUp) {
            n0 = blockIdx.x * 64, cols = kHidden, outputs = kFf, w = ref.gate_up;
            if (T == Packed::Nvfp4) scale = a.expert.gate_up_scale[tile.expert];
        } else {
            n0 = blockIdx.x * 128, cols = kFf, outputs = kHidden, w = ref.down;
            if (T == Packed::Nvfp4) scale = a.expert.down_scale[tile.expert];
        }
        if (!w) return;
        if (t < rows) routes[t] = a.perm[from + t];
        __syncthreads();
    }

    const _Float16* x_row = nullptr;
    if (row < rows) {
        const int r = kMode == Mode::Dense ? from + row : kMode == Mode::ExpertUp ? routes[row] / kActive : routes[row];
        x_row = x + std::size_t(r) * cols;
    }
    const std::uint8_t* w_row[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = kMode == Mode::ExpertUp ? n0 + row + i * kFf : n0 + row + i * 64;
        w_row[i] = kMode != Mode::Dense || r < outputs ? w + r * Weights<T>::row(cols) : nullptr;
    }
    const int steps = (cols + 31) / 32;
    const bool narrow = cols == 16 && side; // The only width that is not a multiple of 32.
    // Lanes read rows with a stride of 64 bytes. Swapping groups of eight columns by row spreads them over the banks.
    const int c0 = ((2 * side) ^ (row & 3)) * 8, c1 = ((2 * side + 1) ^ (row & 3)) * 8;

    uint4 x_next[2] = {};
    Weights<T> w_next[2] = {};
    const auto fetch = [&](int step) __attribute__((always_inline)) {
        if (narrow) return;
        if (x_row) {
            const auto* p = reinterpret_cast<const uint4*>(x_row + 32 * step + 16 * side);
            x_next[0] = p[0], x_next[1] = p[1];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) if (w_row[i]) w_next[i].load(w_row[i], step, side);
    };
    const auto put = [&](int buffer) __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(&xs[buffer][row][c0]) = x_next[0];
        *reinterpret_cast<uint4*>(&xs[buffer][row][c1]) = x_next[1];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            Half8 p, q;
            w_next[i].expand(p, q);
            __builtin_memcpy(&ws[buffer][i * 64 + row][c0], &p, 16);
            __builtin_memcpy(&ws[buffer][i * 64 + row][c1], &q, 16);
        }
    };
    const int strip[2] = {kMode == Mode::ExpertUp ? wave * 16 : wave * 32, kMode == Mode::ExpertUp ? 64 + wave * 16 : wave * 32 + 16};

    Float8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = Float8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fetch(0);
    put(0);
    __syncthreads();
    for (int step = 0; step < steps; ++step) {
        const int buffer = step & 1;
        const bool more = step + 1 < steps;
        if (more) fetch(step + 1);
        Half8 af[4][2], bf[2][2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int c = ((2 * k + lh) ^ (li & 3)) * 8;
#pragma unroll
            for (int i = 0; i < 2; ++i) bf[i][k] = load8(&ws[buffer][strip[i] + li][c]);
#pragma unroll
            for (int i = 0; i < 4; ++i) af[i][k] = load8(&xs[buffer][i * 16 + li][c]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (i * 16 < rows) {
#pragma unroll
                for (int k = 0; k < 2; ++k)
#pragma unroll
                    for (int n = 0; n < 2; ++n) acc[i][n] = wmma(af[i][k], bf[n][k], acc[i][n]);
            }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int i = 0; i < 2; ++i) hold(bf[i][k]);
#pragma unroll
            for (int i = 0; i < 4; ++i) hold(af[i][k]);
        }
        if (more) put(buffer ^ 1);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r = i * 16 + lh * 8 + l;
            if (r >= rows) continue;
            if constexpr (kMode == Mode::ExpertUp)
                static_cast<_Float16*>(y)[std::size_t(routes[r]) * kFf + n0 + strip[0] + li] =
                    static_cast<_Float16>(situ(acc[i][0][l] * scale, acc[i][1][l] * scale));
            else
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int c = n0 + strip[n] + li;
                    if (c >= outputs) continue;
                    if constexpr (kMode == Mode::ExpertDown) static_cast<float*>(y)[std::size_t(routes[r]) * kHidden + c] = acc[i][n][l] * scale;
                    else if (half) static_cast<_Float16*>(y)[std::size_t(from + r) * outputs + c] = static_cast<_Float16>(acc[i][n][l]);
                    else static_cast<float*>(y)[std::size_t(from + r) * outputs + c] = acc[i][n][l];
                }
        }
}

// ---- Router ----

// Logits as exact as FP32 products give them: each side is a sum of two FP16 numbers, and of the four products only that of
// the two small ones is left out. 64 tokens x 128 experts per workgroup on RDNA 4 WMMA.
__global__ __launch_bounds__(256) void k_router_batch(const float* __restrict__ w, const float* __restrict__ x,
                                                      float* __restrict__ logits, int M) {
    constexpr float kRouterLift = 64.f;
    __shared__ uint4 xs[2][64][4], ws[2][kExperts][4]; // [large, small part][row][eight columns]
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, line = lane & 15, half = lane >> 4;
    const int m0 = blockIdx.x * 64;
    const int in = (wave & 1) * 32, out = (wave >> 1) * 32; // Of the wave: 32 tokens, 32 experts.
    const auto put = [&](uint4 (*to)[4], uint4 (*rest)[4], const float* from, float lift, int row, int eighth) __attribute__((always_inline)) {
        Half8 a = splat(static_cast<_Float16>(0.f)), b = splat(static_cast<_Float16>(0.f));
        if (from) {
            const auto* p = reinterpret_cast<const float4*>(from);
            const float4 p0 = p[0], p1 = p[1];
            const float v[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float f = v[i] * lift, large = kvq8::fp16_decode(rounded(__builtin_bit_cast(std::uint16_t, static_cast<_Float16>(f))));
                a[i] = static_cast<_Float16>(large), b[i] = static_cast<_Float16>(f - large);
            }
        }
        to[row][eighth ^ (row & 3)] = __builtin_bit_cast(uint4, a);
        rest[row][eighth ^ (row & 3)] = __builtin_bit_cast(uint4, b);
    };
    Float8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i / 2][i % 2] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c0 = 0; c0 < kHidden; c0 += 32) {
        const int eighth = t & 3, row = t >> 2, at = c0 + eighth * 8;
        put(xs[0], xs[1], m0 + row < M ? x + std::size_t(m0 + row) * kHidden + at : nullptr, 1.f, row, eighth);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = row + i * 64;
            put(ws[0], ws[1], w + std::size_t(r) * kHidden + at, kRouterLift, r, eighth);
        }
        __syncthreads();
        Half8 a[2][2][2], b[2][2][2]; // [part][16 rows][16 columns]
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int part = i >> 2, tile = i >> 1 & 1, k = i & 1, c = (2 * k + half) ^ (line & 3);
            a[part][tile][k] = __builtin_bit_cast(Half8, xs[part][in + tile * 16 + line][c]);
            b[part][tile][k] = __builtin_bit_cast(Half8, ws[part][out + tile * 16 + line][c]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = i >> 2, n = i >> 1 & 1, k = i & 1;
            acc[m][n] = wmma(a[1][m][k], b[0][n][k], acc[m][n]);
            acc[m][n] = wmma(a[0][m][k], b[1][n][k], acc[m][n]);
            acc[m][n] = wmma(a[0][m][k], b[0][n][k], acc[m][n]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) hold(a[i >> 2][i >> 1 & 1][i & 1]), hold(b[i >> 2][i >> 1 & 1][i & 1]);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int m = m0 + in + (i >> 1) * 16 + half * 8 + l, n = out + (i & 1) * 16 + line;
            if (m < M) logits[std::size_t(m) * kExperts + n] = acc[i >> 1][i & 1][l] * (1.f / kRouterLift);
        }
}

__global__ __launch_bounds__(256) void k_topk_batch(const float* __restrict__ logits, const float* __restrict__ bias, float scale,
                                                    std::int32_t* __restrict__ ids, float* __restrict__ weights, int M) {
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (m < M) choose(logits + std::size_t(m) * kExperts, bias, scale, ids + m * kActive, weights + m * kActive, nullptr);
}

// One workgroup lists the routes of each expert in order, 1024 routes at a time. The place of a route follows the routes of
// its expert in the blocks before, in the waves before and in the lanes below.
__global__ __launch_bounds__(1024) void k_route_build(const std::int32_t* __restrict__ ids, int M, std::int32_t* __restrict__ perm,
                                                      RouteTile* __restrict__ tiles, std::int32_t* __restrict__ n_tiles,
                                                      std::int32_t* __restrict__ counts) {
    __shared__ int count[kExperts], offset[kExperts], in_block[kExperts];
    __shared__ int before[32][kExperts]; // Routes of each expert in the waves before, in this block.
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, total = M * kActive;
    const std::uint32_t below = (1u << lane) - 1u;
    // The route of this lane, and the lanes of the wave with the same expert.
    const auto route = [&](int base, int& e, std::uint32_t& same) __attribute__((always_inline)) {
        const int r = base + t;
        e = r < total ? ids[r] : -1;
        const bool valid = std::uint32_t(e) < std::uint32_t(kExperts); // Others never had a place.
        same = std::uint32_t(__ballot(valid));
#pragma unroll
        for (int b = 0; b < 7; ++b) {
            const bool bit = e >> b & 1;
            const std::uint32_t set = std::uint32_t(__ballot(bit));
            same &= bit ? set : ~set;
        }
        return valid;
    };
    if (t < kExperts) count[t] = 0;
    __syncthreads();
    for (int base = 0; base < total; base += 1024) {
        int e;
        std::uint32_t same;
        if (route(base, e, same) && !(same & below)) atomicAdd(&count[e], __popc(same));
    }
    __syncthreads();
    if (!t) {
        int sum = 0, used = 0;
        for (int e = 0; e < kExperts; ++e) {
            offset[e] = sum;
            for (int r = 0; r < count[e]; r += kTileRows) tiles[used++] = {e, sum + r, min(kTileRows, count[e] - r), 0};
            sum += count[e];
            if (counts) counts[e] = count[e];
        }
        *n_tiles = used;
    }
    __syncthreads();
    for (int base = 0; base < total; base += 1024) {
        for (int i = t; i < 32 * kExperts; i += 1024) before[i / kExperts][i % kExperts] = 0;
        __syncthreads();
        int e;
        std::uint32_t same;
        const bool valid = route(base, e, same);
        if (valid && !(same & below)) before[wave][e] = __popc(same);
        __syncthreads();
        if (t < kExperts) {
            int sum = 0;
            for (int w = 0; w < 32; ++w) {
                const int n = before[w][t];
                before[w][t] = sum;
                sum += n;
            }
            in_block[t] = sum;
        }
        __syncthreads();
        if (valid) perm[offset[e] + before[wave][e] + __popc(same & below)] = base + t;
        __syncthreads();
        if (t < kExperts) offset[t] += in_block[t];
    }
}

// ---- Controllers ----

struct ControlParts { ControlOut part[3]; };
__global__ __launch_bounds__(256) void k_control(const ControlParts a) {
    constexpr int P = kHidden / 256;
    __shared__ float shared[1][8];
    const auto& c = a.part[blockIdx.x];
    const std::size_t row = std::size_t(blockIdx.y) * kHidden + threadIdx.x;
    float u[P], sum[1] = {0.f};
#pragma unroll
    for (int i = 0; i < P; ++i) {
        const std::size_t at = row + 256 * i;
        const float v = c.mixed[at];
        u[i] = v - tanhf(c.forget[at]) * v + tanhf(c.gain[at]) * c.message[at];
        sum[0] += u[i] * u[i];
    }
    group_sum(sum, shared);
    const float scale = rsqrtf(sum[0] * (1.f / kHidden) + kEps);
#pragma unroll
    for (int i = 0; i < P; ++i) {
        const float v = u[i] * scale * c.norm[threadIdx.x + 256 * i];
        if (c.out) c.out[row + 256 * i] = v;
        if (c.out16) c.out16[row + 256 * i] = static_cast<_Float16>(v);
    }
}

__global__ void k_to_half(const float* __restrict__ src, _Float16* __restrict__ dst, std::size_t n) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x)
        dst[i] = static_cast<_Float16>(src[i]);
}

// ---- Attention ----

template<bool Q8> struct CacheTile { // Eight values of one row, FP16 or codes with their scale.
    uint4 v;
    std::uint16_t scale;
    __device__ __forceinline__ void load(const void* cache, std::size_t cell, std::size_t cells, int d) {
        const auto* bytes = static_cast<const std::uint8_t*>(cache);
        if constexpr (Q8) {
            const uint2 q = *reinterpret_cast<const uint2*>(bytes + cell * kHeadDim + d);
            v = make_uint4(q.x, q.y, 0, 0);
            scale = reinterpret_cast<const std::uint16_t*>(bytes + kvq8::scale_offset(cells, kHeadDim))[cell * 4 + (d >> 5)];
        } else v = *reinterpret_cast<const uint4*>(bytes + (cell * kHeadDim + d) * 2);
    }
    __device__ __forceinline__ uint4 half() const {
        if constexpr (Q8) return kvq8::expand8_fp16(make_uint2(v.x, v.y), scale);
        else return v;
    }
};

__device__ __forceinline__ float half_wave_max(float v) {
#pragma unroll
    for (int o = 8; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}

// Grid (KV heads, 32 tokens). Waves 0..5 are the three query heads for 16 tokens each; all eight read keys and values, 16
// cells at a time. Tiles start at multiples of 16 positions, so that a token's result does not depend on its batch.
template<bool Q8> __global__ __launch_bounds__(256) void k_attention_batch(const AttentionArgs a, const float* __restrict__ bias,
                                                                           _Float16* __restrict__ out, int M) {
    __shared__ __align__(16) std::uint16_t ks[2][16][136];
    // Value d of cell c is at [d % 8][d / 8 * 24 + c]: 16 lanes then read different banks.
    __shared__ __align__(16) std::uint16_t vs[2][8][392];
    __shared__ __align__(16) std::uint16_t ps[6][16][24];
    const int kv = blockIdx.x, t = threadIdx.x, lane = t & 31, wave = t >> 5, li = lane & 15, lh = lane >> 4;
    const int m0 = blockIdx.y * 32 + (wave < 6 ? wave / 3 : 0) * 16, h = kv * 3 + wave % 3;
    const bool active = wave < 6 && m0 < M;
    const int low = a.position + int(blockIdx.y) * 32, high = a.position + min(M, int(blockIdx.y) * 32 + 32) - 1;
    const auto first_seen = [&](int p) __attribute__((always_inline)) { return a.window && p >= a.window ? p - a.window + 1 : 0; };
    const int start = first_seen(low) & ~15, all_from = first_seen(high);

    Half8 qf[8] = {};
    if (active && m0 + li < M) {
        const float* q = a.q + (std::size_t(m0 + li) * kHeads + h) * kHeadDim + lh * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 p = *reinterpret_cast<const float4*>(q + 16 * k), r = *reinterpret_cast<const float4*>(q + 16 * k + 4);
            const float v[8] = {p.x, p.y, p.z, p.w, r.x, r.y, r.z, r.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) qf[k][i] = static_cast<_Float16>(v[i] * kKeyScale);
        }
    }
    int pos[8], from[8];
    float top[8];
    const float* rel[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m0 + lh * 8 + i;
        const bool used = active && m < M;
        pos[i] = used ? a.position + m : -1;
        from[i] = first_seen(pos[i]);
        top[i] = used ? a.sinks[m * kHeads + h] : 0.f; // The sink, a cell whose value is zero.
        rel[i] = bias + (std::size_t(used ? m : 0) * kHeads + h) * kRelExtent;
    }
    Float8 acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = Float8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const std::size_t cells = std::size_t(kKvHeads) * a.cells;
    const int cell = t >> 4, d = (t & 15) * 8;
    CacheTile<Q8> k_next{}, v_next{};
    float b_next[8], b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) b_next[i] = 0.f;
    const auto fetch = [&](int tile) __attribute__((always_inline)) {
        const std::size_t at = std::size_t(kv) * a.cells + min(tile + cell, high) % a.cells;
        k_next.load(a.k_cache, at, cells, d);
        v_next.load(a.v_cache, at, cells, d);
        const bool near = low - tile - 15 < kRelExtent;
        if (near) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int distance = pos[i] - tile - li;
                b_next[i] = distance >= 0 && distance < kRelExtent ? rel[i][distance] : 0.f;
            }
        }
    };
    const auto put = [&](int side, int tile) __attribute__((always_inline)) {
        uint4 k = k_next.half(), v = v_next.half();
        if (tile + cell > high) k = v = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&ks[side][cell][d]) = k;
        std::uint16_t values[8];
        __builtin_memcpy(values, &v, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) vs[side][i][d * 3 + cell] = values[i];
#pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = b_next[i];
    };
    // Sums of the 8 rows of a half wave: this lane has the one of row `mine`.
    const int mine = (lane >> 3 & 1) | (lane >> 1 & 2) | (lane << 1 & 4);
    float total = 1.f;
    int side = 0;
    fetch(start);
    put(0, start);
    __syncthreads();
    for (int tile = start; tile <= high; tile += 16) {
        const bool more = tile + 16 <= high;
        if (more) fetch(tile + 16);
        if (active) {
            Float8 scores = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            Half8 kf[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) kf[k] = load8(&ks[side][li][16 * k + lh * 8]);
#pragma unroll
            for (int k = 0; k < 8; ++k) scores = wmma(qf[k], kf[k], scores);
#pragma unroll
            for (int k = 0; k < 8; ++k) hold(kf[k]);
            const bool open = tile >= all_from && tile + 15 <= low && m0 + 16 <= M;
            const int at = tile + li;
            float s[8], p[8];
            bool rises = false;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s[i] = scores[i] + b[i];
                if (!open && (at > pos[i] || at < from[i])) s[i] = -1e30f;
                rises |= s[i] > top[i];
            }
            // Without a new maximum the factor of the older sums is exactly 1.
            float keep_mine = 1.f;
            if (__ballot(rises)) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float best = fmaxf(top[i], half_wave_max(s[i])), keep = __expf(top[i] - best);
                    top[i] = best;
                    if (i == mine) keep_mine = keep;
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k][i] *= keep;
                }
            }
            Half8 ph;
            bool any = false;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                p[i] = s[i] > -1e29f ? __expf(s[i] - top[i]) : 0.f;
                ph[i] = static_cast<_Float16>(p[i]);
                any |= ph[i] != static_cast<_Float16>(0.f);
            }
            // Sums over the lanes 8, 4, 2 and 1 apart for all rows at once: each step gives half of the rows away.
#pragma unroll
            for (int n = 4, bit = 8; n; n >>= 1, bit >>= 1)
#pragma unroll
                for (int i = 0; i < n; ++i) {
                    const float even = p[2 * i], odd = p[2 * i + 1];
                    p[i] = (lane & bit ? odd : even) + __shfl_xor(lane & bit ? even : odd, bit, 32);
                }
            total = fmaf(total, keep_mine, p[0] + __shfl_xor(p[0], 1, 32));
            if (__ballot(any)) { // Weights that are all zero in FP16 add nothing.
                std::uint16_t bits[8];
                __builtin_memcpy(bits, &ph, 16);
#pragma unroll
                for (int i = 0; i < 8; ++i) ps[wave][lh * 8 + i][li] = bits[i];
                __atomic_signal_fence(__ATOMIC_SEQ_CST); // Only this wave uses its part of ps.
                const Half8 pf = load8(&ps[wave][li][lh * 8]);
                Half8 vf[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) vf[k] = load8(&vs[side][li & 7][(k * 2 + (li >> 3)) * 24 + lh * 8]);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = wmma(pf, vf[k], acc[k]);
                hold(pf);
#pragma unroll
                for (int k = 0; k < 8; ++k) hold(vf[k]);
            }
        }
        if (more) {
            side ^= 1; // Every wave is done with this side since the last barrier.
            put(side, tile + 16);
            __syncthreads();
        }
    }
    if (!active) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float inverse = 1.f / __shfl(total, lh * 16 + ((i & 1) << 3 | (i & 2) << 1 | (i & 4) >> 1), 32);
        const int m = m0 + lh * 8 + i;
        if (m >= M) continue;
        const std::size_t row = (std::size_t(m) * kHeads + h) * kHeadDim;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = 16 * k + li;
            out[row + c] = static_cast<_Float16>(acc[k][i] * inverse * sigmoid(a.gate[row + c]));
        }
    }
}

template<Mode kMode> void launch_experts(hipStream_t s, const ExpertArgs& e, const RouteTile* tiles, const std::int32_t* n_tiles,
                                         const std::int32_t* perm, const _Float16* x, void* y, int M) {
    GemmArgs a{};
    a.expert = e;
    a.tiles = tiles;
    a.n_tiles = n_tiles;
    a.perm = perm;
    a.x = x;
    a.y = y;
    const dim3 grid(18, max_route_tiles(M));
    if (e.nvfp4) k_gemm<Packed::Nvfp4, kMode><<<grid, 128, 0, s>>>(a);
    else k_gemm<Packed::Q8_0, kMode><<<grid, 128, 0, s>>>(a);
}

} // namespace

void launch_gemm(hipStream_t s, Packed type, const GemmPart* parts, int count, int M, int cols) {
    GemmArgs a{};
    int tiles = 0;
    for (int i = 0; i < count; ++i) {
        a.part[i] = parts[i];
        a.end[i] = tiles += (parts[i].rows + 127) / 128;
    }
    a.M = M;
    a.cols = cols;
    const dim3 grid(tiles, (M + kTileRows - 1) / kTileRows);
    switch (type) {
    case Packed::Nvfp4: k_gemm<Packed::Nvfp4, Mode::Dense><<<grid, 128, 0, s>>>(a); break;
    case Packed::Q8_0: k_gemm<Packed::Q8_0, Mode::Dense><<<grid, 128, 0, s>>>(a); break;
    case Packed::Bf16: k_gemm<Packed::Bf16, Mode::Dense><<<grid, 128, 0, s>>>(a); break;
    case Packed::F32: k_gemm<Packed::F32, Mode::Dense><<<grid, 128, 0, s>>>(a); break;
    }
}
void launch_router_batch(hipStream_t s, const float* w, const float* x, float* logits, int M) {
    k_router_batch<<<(M + 63) / 64, 256, 0, s>>>(w, x, logits, M);
}
void launch_topk_batch(hipStream_t s, const float* logits, const float* bias, float scale, std::int32_t* ids, float* weights, int M) {
    k_topk_batch<<<(M + 7) / 8, 256, 0, s>>>(logits, bias, scale, ids, weights, M);
}
void launch_route_build(hipStream_t s, const std::int32_t* ids, int M, std::int32_t* perm, RouteTile* tiles,
                        std::int32_t* n_tiles, std::int32_t* counts) {
    k_route_build<<<1, 1024, 0, s>>>(ids, M, perm, tiles, n_tiles, counts);
}
void launch_expert_batch_up(hipStream_t s, const ExpertArgs& a, const RouteTile* tiles, const std::int32_t* n_tiles,
                            const std::int32_t* perm, const _Float16* x, _Float16* hidden, int M) {
    launch_experts<Mode::ExpertUp>(s, a, tiles, n_tiles, perm, x, hidden, M);
}
void launch_expert_batch_down(hipStream_t s, const ExpertArgs& a, const RouteTile* tiles, const std::int32_t* n_tiles,
                              const std::int32_t* perm, const _Float16* hidden, float* out, int M) {
    launch_experts<Mode::ExpertDown>(s, a, tiles, n_tiles, perm, hidden, out, M);
}
void launch_control(hipStream_t s, const ControlOut (&parts)[3], int count, int M) {
    ControlParts a{};
    for (int i = 0; i < count; ++i) a.part[i] = parts[i];
    k_control<<<dim3(count, M), 256, 0, s>>>(a);
}
void launch_to_half(hipStream_t s, const float* src, _Float16* dst, std::size_t n) {
    k_to_half<<<int(std::min<std::size_t>(512, (n + 255) / 256)), 256, 0, s>>>(src, dst, n);
}
void launch_attention_batch(hipStream_t s, const AttentionArgs& a, const float* bias, _Float16* out, int M) {
    const dim3 grid(kKvHeads, (M + 31) / 32);
    if (a.q8) k_attention_batch<true><<<grid, 256, 0, s>>>(a, bias, out, M);
    else k_attention_batch<false><<<grid, 256, 0, s>>>(a, bias, out, M);
}

} // namespace rdna4::inkling2::gpu
