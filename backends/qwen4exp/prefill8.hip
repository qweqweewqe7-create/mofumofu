// Products for long inputs at twice the FP16 rate: FP8 E4M3 on the matrix units of RDNA 4 (v_wmma_f32_16x16x16_fp8_fp8).
//
// Activations become rows of E4M3 codes with one scale for 256 values of a row (amax / 448). A workgroup expands 128 rows of
// weights 64 columns at a time into E4M3, with one scale for 256 columns of a row that the block headers bound, so nothing
// changes in VRAM. The four stages of 256 columns sum up unscaled; their sum is scaled once. Eight waves of 64 x 32 (or
// 32 x 32) outputs. Lanes store 16-byte pieces of a 64-byte row of local memory at piece ^ ((row >> 1) & 3).
#include "prefill.hpp"

#include "device.hpp"
#include "formats.hpp"

#include <stdexcept>

namespace qx {
namespace {
using rdna4::kernels::slices::bits;
using rdna4::kernels::slices::each_byte;

constexpr float kFp8Max = 448.f;      // The largest finite E4M3 value. Larger ones saturate to it.
constexpr float kFp8MinAmax = 1e-30f; // Below it a block counts as zero: kFp8Max / amax stays finite.
__device__ __forceinline__ float fp8_inv_scale(float a) { return a > kFp8MinAmax ? kFp8Max / a : 0.f; }
__device__ __forceinline__ float fp8_scale(float a) { return a > kFp8MinAmax ? a / kFp8Max : 0.f; }
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int low = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return uint32_t(__builtin_amdgcn_cvt_pk_fp8_f32(c, d, low, true));
#else
    (void)a, (void)b, (void)c, (void)d;
    return 0;
#endif
}
// Four bytes u as E4M3 codes of u * ds + off.
__device__ __forceinline__ uint32_t fp8_of_bytes(uint32_t u, float ds, float off) {
    return fp8x4(float(u & 255) * ds + off, float(u >> 8 & 255) * ds + off, float(u >> 16 & 255) * ds + off, float(u >> 24) * ds + off);
}
__device__ __forceinline__ uint4 fp8_of_bytes(const uint4& u, float ds, float off) {
    return make_uint4(fp8_of_bytes(u.x, ds, off), fp8_of_bytes(u.y, ds, off), fp8_of_bytes(u.z, ds, off), fp8_of_bytes(u.w, ds, off));
}
template <class F>
__device__ __forceinline__ uint4 map4(const uint4& v, F f) { return make_uint4(f(v.x), f(v.y), f(v.z), f(v.w)); }
__device__ __forceinline__ uint4 load16(const uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, reinterpret_cast<const uint16_t*>(p), 16); // GGUF blocks are 2-byte aligned.
    return v;
}
__device__ __forceinline__ float half_bits(uint32_t h) { return __half2float(__builtin_bit_cast(__half, uint16_t(h))); }

using Fp8Pair = __attribute__((__vector_size__(2 * sizeof(int)))) int;
__device__ __forceinline__ Float8v wmma8(Fp8Pair a, Fp8Pair b, const Float8v& c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a, (void)b;
    return c;
#endif
}
__device__ __forceinline__ Fp8Pair load_fp8(const uint8_t* p) {
    Fp8Pair v;
    __builtin_memcpy(&v, p, 8);
    return v;
}
// All local memory writes before it are visible after it. Unlike __syncthreads() it does not wait for loads from VRAM.
__device__ __forceinline__ void meet() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

// ---- Weights ----
// A source gives, for a row and a block of 256 columns, a head (what the block shares, read at its start, with amax bounding
// its values) and for stage p (columns 64p .. 64p + 63) and lane `side` the codes of columns 16 side + {0..15} ("lo") and
// 32 + 16 side + {0..15} ("hi"), which convert() turns into E4M3 times inv.

// int8 rows with an FP16 scale for 32 values (Mat8), columns from .. from + K of rows `width` apart.
struct Int8Source {
    const int8_t* q;
    const uint16_t* d;
    int width, from;
    struct Head {
        uint4 d; // The eight scales of the block
    };
    struct Codes {
        uint4 q[2];
    };
    __device__ Head head(int row, int block) const {
        return {*reinterpret_cast<const uint4*>(d + size_t(row) * (width / 32) + from / 32 + block * 8)};
    }
    static __device__ float amax(const Head& h) {
        const uint32_t w[4] = {h.d.x, h.d.y, h.d.z, h.d.w};
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(half_bits(w[i / 2] >> 16 * (i & 1))));
        return a * 128.f;
    }
    __device__ Codes codes(int row, int block, int p, int side) const {
        const auto* at = reinterpret_cast<const uint4*>(q + size_t(row) * width + from + block * 256 + 64 * p) + side;
        return {{at[0], at[2]}};
    }
    static __device__ void convert(const Head& h, const Codes& c, int p, int, float inv, uint4& lo, uint4& hi) {
        const uint32_t w = p == 0 ? h.d.x : p == 1 ? h.d.y : p == 2 ? h.d.z : h.d.w;
        const float d0 = half_bits(w) * inv, d1 = half_bits(w >> 16) * inv;
        // Signed bytes as unsigned ones less 128: one conversion and one multiply-add a value, rounded once.
        lo = fp8_of_bytes(map4(c.q[0], [](uint32_t v) { return v ^ 0x80808080u; }), d0, -128.f * d0);
        hi = fp8_of_bytes(map4(c.q[1], [](uint32_t v) { return v ^ 0x80808080u; }), d1, -128.f * d1);
    }
};

// GGUF blocks of 256 values, rows `row_bytes` apart.
template <bool Fifth>
struct K45Blocks { // Q4_K, Q5_K
    static constexpr int kBytes = Fifth ? 176 : 144;
    struct Head {
        uint4 h;
    };
    struct Codes {
        uint4 q, top;
    };
    static __device__ Head head(const uint8_t* b) { return {*reinterpret_cast<const uint4*>(b)}; }
    // Scale and minimum of sub-block j, times d and dmin.
    static __device__ void scales(const uint4& h, int j, float& d, float& m) {
        const int k = 8 * (j & 3);
        const uint32_t sc = j < 4 ? bits(h.y, k, 6) : bits(h.w, k, 4) | bits(h.y, k + 6, 2) << 4;
        const uint32_t mn = j < 4 ? bits(h.z, k, 6) : bits(h.w, k + 4, 4) | bits(h.z, k + 6, 2) << 4;
        d = half_bits(h.x) * float(sc), m = half_bits(h.x >> 16) * float(mn);
    }
    static __device__ float amax(const Head& h) {
        constexpr float top = Fifth ? 31.f : 15.f;
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float d, m;
            scales(h.h, j, d, m);
            a = fmaxf(a, fmaxf(fabsf(m), fabsf(top * d - m)));
        }
        return a;
    }
    static __device__ Codes codes(const uint8_t* b, int p, int side) {
        Codes c;
        c.q = *reinterpret_cast<const uint4*>(b + (Fifth ? 48 : 16) + 32 * p + 16 * side);
        if constexpr (Fifth) c.top = *reinterpret_cast<const uint4*>(b + 16 + 16 * side);
        return c;
    }
    static __device__ void convert(const Head& h, const Codes& c, int p, int, float inv, uint4& lo, uint4& hi) {
        uint4 a = map4(c.q, [](uint32_t v) { return v & each_byte(15); }), b = map4(c.q, [](uint32_t v) { return v >> 4 & each_byte(15); });
        if constexpr (Fifth) {
            const int j = 2 * p;
            const uint4 f0 = map4(c.top, [j](uint32_t v) { return (v >> j & each_byte(1)) << 4; });
            const uint4 f1 = map4(c.top, [j](uint32_t v) { return (v >> (j + 1) & each_byte(1)) << 4; });
            a = make_uint4(a.x | f0.x, a.y | f0.y, a.z | f0.z, a.w | f0.w);
            b = make_uint4(b.x | f1.x, b.y | f1.y, b.z | f1.z, b.w | f1.w);
        }
        float d0, m0, d1, m1;
        scales(h.h, 2 * p, d0, m0);
        scales(h.h, 2 * p + 1, d1, m1);
        lo = fp8_of_bytes(a, d0 * inv, -m0 * inv);
        hi = fp8_of_bytes(b, d1 * inv, -m1 * inv);
    }
};
struct Q6Blocks { // Q6_K
    static constexpr int kBytes = 210;
    struct Head {
        uint4 sc;
        float d;
    };
    struct Codes {
        uint4 low, high, top;
    };
    static __device__ Head head(const uint8_t* b) { return {load16(b + 192), half_bits(*reinterpret_cast<const uint16_t*>(b + 208))}; }
    static __device__ float scale(const Head& h, int i) {
        const uint32_t w = (i >> 2) == 0 ? h.sc.x : (i >> 2) == 1 ? h.sc.y : (i >> 2) == 2 ? h.sc.z : h.sc.w;
        return h.d * float(int8_t(w >> 8 * (i & 3)));
    }
    static __device__ float amax(const Head& h) {
        const uint32_t s[4] = {h.sc.x, h.sc.y, h.sc.z, h.sc.w};
        int most = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) most = max(most, abs(int(int8_t(s[i >> 2] >> 8 * (i & 3)))));
        return fabsf(h.d) * float(32 * most);
    }
    static __device__ Codes codes(const uint8_t* b, int p, int side) {
        const int half = p >> 1;
        return {load16(b + 64 * half + 16 * side), load16(b + 64 * half + 32 + 16 * side), load16(b + 128 + 32 * half + 16 * side)};
    }
    static __device__ void convert(const Head& h, const Codes& c, int p, int side, float inv, uint4& lo, uint4& hi) {
        const int run = 4 * (p & 1);
        const auto nibble = [run](uint32_t v) { return v >> run & each_byte(15); };
        const uint4 a = map4(c.low, nibble), b = map4(c.high, nibble);
        const uint4 ta = map4(c.top, [run](uint32_t v) { return (v >> run & each_byte(3)) << 4; });
        const uint4 tb = map4(c.top, [run](uint32_t v) { return (v >> (run + 2) & each_byte(3)) << 4; });
        const float s0 = scale(h, 4 * p + side) * inv, s1 = scale(h, 4 * p + 2 + side) * inv;
        lo = fp8_of_bytes(make_uint4(a.x | ta.x, a.y | ta.y, a.z | ta.z, a.w | ta.w), s0, -32.f * s0);
        hi = fp8_of_bytes(make_uint4(b.x | tb.x, b.y | tb.y, b.z | tb.z, b.w | tb.w), s1, -32.f * s1);
    }
};
template <class F>
struct BlockSource {
    const uint8_t* w;
    size_t row_bytes;
    using Head = typename F::Head;
    using Codes = typename F::Codes;
    __device__ Head head(int row, int block) const { return F::head(w + size_t(row) * row_bytes + size_t(block) * F::kBytes); }
    static __device__ float amax(const Head& h) { return F::amax(h); }
    __device__ Codes codes(int row, int block, int p, int side) const { return F::codes(w + size_t(row) * row_bytes + size_t(block) * F::kBytes, p, side); }
    static __device__ void convert(const Head& h, const Codes& c, int p, int side, float inv, uint4& lo, uint4& hi) { F::convert(h, c, p, side, inv, lo, hi); }
};
template <class Format> struct Fp8Blocks;
template <> struct Fp8Blocks<rdna4::kernels::slices::K45<false>> { using T = K45Blocks<false>; };
template <> struct Fp8Blocks<rdna4::kernels::slices::K45<true>> { using T = K45Blocks<true>; };
template <> struct Fp8Blocks<rdna4::kernels::slices::Q6_K> { using T = Q6Blocks; };
template <class Format>
concept HasFp8 = requires { typename Fp8Blocks<Format>::T; };

// ---- The product ----
// Sums of rows (MT of them, 64 or 128) of X with 128 rows of W. rows: X rows that exist. x_row(m): codes of row m (null: none),
// x_scale(m, block). Pair: rows 0-63 of the tile come from w, 64-127 from w2 (gate and up). w_row(r): the row of the source
// for tile row r, or -1.
template <int MT>
struct Acc {
    static constexpr int kIn = MT / 32; // Tiles of 16 rows a wave
    Float8v v[kIn][2];
};
// Local memory of a product. The epilogue may use it again after a meet().
template <int MT>
struct Smem8 {
    union {
        struct {
            __align__(16) uint8_t xs[2][MT][64], ws[2][128][64];
        };
        float spare[(2 * MT + 256) * 64 / 4];
    };
    float x_sc[2][MT], w_sc[2][128];
};
template <int MT, bool Pair, class Src, class XRow, class XScale, class WRow>
__device__ __forceinline__ Acc<MT> gemm8(Smem8<MT>& sm, const Src& w, const Src& w2, const WRow& w_row, const XRow& x_row, const XScale& x_scale, int rows,
                                         int blocks) {
    constexpr int kIn = MT / 32, kXThreads = 256 / MT; // threads a row of X: 2 or 4
    auto& xs = sm.xs;
    auto& ws = sm.ws;
    auto& x_sc = sm.x_sc;
    auto& w_sc = sm.w_sc;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, li = lane & 15, lh = lane >> 4, wm = wave >> 2, wn = wave & 3;
    const int row = t >> 1, side = t & 1;
    const int xr = t / kXThreads, xpart = t % kXThreads; // X: row and 16-byte piece (of 2 or 4)

    const int r = w_row(row);
    const Src& src = Pair && row >= 64 ? w2 : w;
    const bool w_ok = r >= 0;
    const uint8_t* x_codes = xr < rows ? x_row(xr) : nullptr;

    const int swz_w = (row >> 1) & 3, c_lo = (side ^ swz_w) * 16, c_hi = ((2 + side) ^ swz_w) * 16;
    const int swz_x = (xr >> 1) & 3, rd = (li >> 1) & 3;
    const int b0 = Pair ? wn * 16 + li : wn * 32 + li, b1 = Pair ? 64 + wn * 16 + li : wn * 32 + 16 + li;

    typename Src::Head head{};
    typename Src::Codes codes{};
    uint4 xv0 = {}, xv1 = {}; // Separate variables: arrays of them ended up in scratch memory.
    float inv = 0.f;
    const auto fetch = [&](int block, int stage) __attribute__((always_inline)) {
        if (x_codes) {
            xv0 = *reinterpret_cast<const uint4*>(x_codes + block * 256 + stage * 64 + 16 * xpart);
            if constexpr (kXThreads == 2) xv1 = *reinterpret_cast<const uint4*>(x_codes + block * 256 + stage * 64 + 32 + 16 * xpart);
        }
        if (w_ok) codes = src.codes(r, block, stage, side);
    };
    const auto begin = [&](int block, int sb) __attribute__((always_inline)) {
        const float amax = Src::amax(head);
        inv = fp8_inv_scale(amax);
        if (!side) w_sc[sb][row] = w_ok ? fp8_scale(amax) : 0.f;
        if (!xpart && xr < MT) x_sc[sb][xr] = x_codes ? x_scale(xr, block) : 0.f;
    };
    const auto put = [&](int buffer, int stage) __attribute__((always_inline)) {
        uint4 lo = {}, hi = {};
        if (w_ok) Src::convert(head, codes, stage, side, inv, lo, hi);
        *reinterpret_cast<uint4*>(&ws[buffer][row][c_lo]) = lo;
        *reinterpret_cast<uint4*>(&ws[buffer][row][c_hi]) = hi;
        *reinterpret_cast<uint4*>(&xs[buffer][xr][(xpart ^ swz_x) * 16]) = xv0;
        if constexpr (kXThreads == 2) *reinterpret_cast<uint4*>(&xs[buffer][xr][((2 + xpart) ^ swz_x) * 16]) = xv1;
    };

    Acc<MT> acc;
#pragma unroll
    for (int i = 0; i < kIn; ++i) acc.v[i][0] = acc.v[i][1] = Float8v(0.0f);
    const bool busy = wm * (MT / 2) < rows; // Waves without rows only help to load.
    if (w_ok) head = src.head(r, 0);
    begin(0, 0);
    fetch(0, 0);
    put(0, 0);
    meet();
#pragma nounroll
    for (int block = 0; block < blocks; ++block) {
        const int sb = block & 1;
        Float8v sum[kIn][2];
#pragma unroll
        for (int i = 0; i < kIn; ++i) sum[i][0] = sum[i][1] = Float8v(0.0f);
#pragma nounroll
        for (int stage = 0; stage < 4; ++stage) {
            const int buffer = stage & 1, next_block = stage == 3 ? block + 1 : block, next_stage = (stage + 1) & 3;
            const bool more = next_block < blocks;
            if (more) {
                if (!next_stage && w_ok) head = src.head(r, next_block);
                fetch(next_block, next_stage);
            }
            if (busy)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c = ((k ^ rd) * 16) + lh * 8;
                    Fp8Pair af[kIn];
                    const Fp8Pair bf[2] = {load_fp8(&ws[buffer][b0][c]), load_fp8(&ws[buffer][b1][c])};
#pragma unroll
                    for (int i = 0; i < kIn; ++i) af[i] = load_fp8(&xs[buffer][wm * (MT / 2) + i * 16 + li][c]);
#pragma unroll
                    for (int i = 0; i < kIn; ++i)
#pragma unroll
                        for (int n = 0; n < 2; ++n) sum[i][n] = wmma8(af[i], bf[n], sum[i][n]);
                }
            if (more) {
                if (!next_stage) begin(next_block, sb ^ 1);
                put(buffer ^ 1, next_stage);
                meet();
            }
        }
        const float s0 = w_sc[sb][b0], s1 = w_sc[sb][b1];
#pragma unroll
        for (int i = 0; i < kIn; ++i)
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float x = x_sc[sb][wm * (MT / 2) + i * 16 + lh * 8 + l];
                acc.v[i][0][l] += sum[i][0][l] * (s0 * x);
                acc.v[i][1][l] += sum[i][1][l] * (s1 * x);
            }
    }
    return acc;
}
// Calls f(m, column, value) for the sums of a lane: tile rows m, tile columns 0-127 (Pair: f(m, column of 64, gate, up)).
template <int MT, class F>
__device__ __forceinline__ void each8(const Acc<MT>& acc, F&& f) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, wm = wave >> 2, wn = wave & 3;
#pragma unroll
    for (int i = 0; i < Acc<MT>::kIn; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int m = wm * (MT / 2) + i * 16 + (lane >> 4) * 8 + l;
#pragma unroll
            for (int n = 0; n < 2; ++n) f(m, wn * 32 + n * 16 + (lane & 15), acc.v[i][n][l]);
        }
}
template <int MT, class F>
__device__ __forceinline__ void each8_pair(const Acc<MT>& acc, F&& f) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, wm = wave >> 2, wn = wave & 3;
#pragma unroll
    for (int i = 0; i < Acc<MT>::kIn; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) f(wm * (MT / 2) + i * 16 + (lane >> 4) * 8 + l, wn * 16 + (lane & 15), acc.v[i][0][l], acc.v[i][1][l]);
}
// Groups of 8 tiles along N run over all of M, so a group's weights stay in the L2 cache.
__device__ __forceinline__ void grouped_tile(int& m_tile, int& n_tile) {
    constexpr unsigned kGroup = 8;
    const unsigned gx = gridDim.x, gy = gridDim.y, flat = blockIdx.y * gx + blockIdx.x, group = flat / (kGroup * gy);
    const unsigned rest = flat - group * kGroup * gy, first = group * kGroup, width = gx - first < kGroup ? gx - first : kGroup;
    m_tile = int(rest / width), n_tile = int(first + rest % width);
}

// y [m][stride] = w . x[m] in FP32. Part z of the grid: columns z K .. z K + K of the rows of w and x, its own y.
__global__ __launch_bounds__(256) void k_dense8(Int8Source w, int n, Fp8Rows x, float* __restrict__ y, int stride, int M, int K) {
    __shared__ Smem8<128> sm;
    int m_tile, n_tile;
    grouped_tile(m_tile, n_tile);
    w.from = blockIdx.z * K;
    y += size_t(blockIdx.z) * M * stride;
    const int m0 = m_tile * 128, n0 = n_tile * 128, rows = min(128, M - m0), from = blockIdx.z * K;
    const auto acc = gemm8<128, false>(
        sm, w, w, [&](int r) { return n0 + r < n ? n0 + r : -1; }, [&](int m) { return x.q + size_t(m0 + m) * x.stride + from; },
        [&](int m, int b) { return x.scale[size_t(m0 + m) * (x.k / 256) + from / 256 + b]; }, rows, K / 256);
    each8(acc, [&](int m, int c, float v) {
        if (m < rows && n0 + c < n) y[size_t(m0 + m) * stride + n0 + c] = v;
    });
}

// ---- Mixers ----
// launch_wide_mix_in, and n also as FP8 rows [M][4 E]. A lane has eight neighbouring values, a wave 256: one FP8 block.
__global__ __launch_bounds__(256) void k_wide_mix_in8(float* __restrict__ x, const float* __restrict__ b, const float* __restrict__ gamma, Mat8 inject,
                                                    float* __restrict__ spread, float* __restrict__ next_spread, uint16_t* __restrict__ n, Fp8Rows n8, int E,
                                                    float eps) {
    __shared__ float lds[8];
    const int m = blockIdx.x / kStreams, c = blockIdx.x % kStreams, lane = threadIdx.x & 31;
    const size_t at = (size_t(m) * kStreams + c) * E;
    float w = 0, sum = 0, to[kStreams] = {};
    if (b) {
        for (int p = 0; p < kStreams; ++p) w += spread[(size_t(m) * kStreams + p) * kStreams + c];
        w = 2.0f * sigmoid(0.25f * w);
    }
    constexpr int kMost = 4; // E up to 8192
    float v[kMost][8];
#pragma unroll
    for (int j = 0; j < kMost; ++j) {
        const int i = (j * 256 + int(threadIdx.x)) * 8;
        if (i >= E) break;
        float4 a[2];
        __builtin_memcpy(a, x + at + i, 32);
        float* f = reinterpret_cast<float*>(a);
        if (b) {
            float4 bb[2];
            __builtin_memcpy(bb, b + size_t(m) * E + i, 32);
            const float* g = reinterpret_cast<const float*>(bb);
#pragma unroll
            for (int k = 0; k < 8; ++k) f[k] = fmaf(w, g[k], f[k]);
            __builtin_memcpy(x + at + i, a, 32);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) v[j][k] = f[k], sum = fmaf(f[k], f[k], sum);
    }
    const float scale = 1.0f / sqrtf(group_sum(sum, lds) / float(E) + eps);
#pragma unroll
    for (int j = 0; j < kMost; ++j) {
        const int i = (j * 256 + int(threadIdx.x)) * 8;
        if (i >= E) break;
        float4 gg[2];
        __builtin_memcpy(gg, gamma + c * E + i, 32);
        const float* g = reinterpret_cast<const float*>(gg);
        float amax = 0;
        __half h[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[j][k] = v[j][k] * scale * g[k];
            h[k] = __float2half(v[j][k]);
            amax = fmaxf(amax, fabsf(v[j][k]));
        }
        __builtin_memcpy(n + at + i, h, 16);
        amax = wave_max(amax);
        const float inv = fp8_inv_scale(amax);
        const float* f = v[j];
        *reinterpret_cast<uint2*>(n8.q + size_t(m) * n8.stride + c * E + i) =
            make_uint2(fp8x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv), fp8x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
        if (!lane) n8.scale[size_t(m) * (n8.k / 256) + (c * E + i) / 256] = fp8_scale(amax);
        if (inject.q)
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const size_t place = size_t(r) * kStreams * E + c * E + i;
                uint2 q;
                __builtin_memcpy(&q, inject.q + place, 8);
                const float d = get(inject.d, place / 32);
                float dot = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) dot = fmaf(f[k], float(int8_t((k < 4 ? q.x : q.y) >> 8 * (k & 3))), dot);
                to[r] = fmaf(dot, d, to[r]);
            }
    }
    if (!inject.q) return;
    for (int r = 0; r < kStreams; ++r) {
        const float total = group_sum(to[r], lds);
        if (!threadIdx.x) next_spread[size_t(blockIdx.x) * kStreams + r] = total;
    }
}
// silu(sum of the four parts of low / 4) as FP8 rows of 256: a wave a row.
__global__ __launch_bounds__(256) void k_wide_low8(const float* __restrict__ low, Fp8Rows to, int M) {
    const int lane = threadIdx.x & 31, m = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (m >= M) return;
    const size_t part = size_t(M) * 256, at = size_t(m) * 256 + lane * 8;
    float v[8], amax = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = silu(0.25f * (low[at + k] + low[part + at + k] + low[2 * part + at + k] + low[3 * part + at + k]));
        amax = fmaxf(amax, fabsf(v[k]));
    }
    amax = wave_max(amax);
    const float inv = fp8_inv_scale(amax);
    *reinterpret_cast<uint2*>(to.q + size_t(m) * to.stride + lane * 8) =
        make_uint2(fp8x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), fp8x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv));
    if (!lane) to.scale[m] = fp8_scale(amax);
}
// h = mean over the streams of n * sigmoid(up . low), low in FP8 (256 values). Column c of the tile: stream (c >> 4) & 3 of
// output first + (c >> 6) 16 + (c & 15), so a wave has two streams of 16 outputs, and the wave next to it the other two.
__global__ __launch_bounds__(256) void k_mix_out8(Mat8 up, Fp8Rows low, const uint16_t* __restrict__ n, uint16_t* __restrict__ h, int M, int E) {
    __shared__ Smem8<128> sm;
    const int first = blockIdx.x * 32, m0 = blockIdx.y * 128, rows = min(128, M - m0);
    const auto row_of = [&](int c) { return (c >> 4 & 3) * E + first + (c >> 6) * 16 + (c & 15); };
    const Int8Source w{up.q, up.d, 256, 0};
    const auto acc = gemm8<128, false>(
        sm, w, w, row_of, [&](int m) { return low.q + size_t(m0 + m) * low.stride; }, [&](int m, int) { return low.scale[m0 + m]; }, rows, 1);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, wm = wave >> 2, wn = wave & 3, i = first + (wn >> 1) * 16 + (lane & 15);
    float part[4][8];
#pragma unroll
    for (int f = 0; f < 4; ++f)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int m = wm * 64 + f * 16 + (lane >> 4) * 8 + l;
            float p = 0;
            if (m < rows)
#pragma unroll
                for (int k = 0; k < 2; ++k) p = fmaf(get(n, (size_t(m0 + m) * kStreams + (wn & 1) * 2 + k) * E + i), sigmoid(acc.v[f][k][l]), p);
            part[f][l] = p;
        }
    meet();
    float* other = sm.spare + ((wm * 2 + (wn >> 1)) * 64) * 16; // [64 rows][16]
    if (wn & 1)
#pragma unroll
        for (int f = 0; f < 4; ++f)
#pragma unroll
            for (int l = 0; l < 8; ++l) other[(f * 16 + (lane >> 4) * 8 + l) * 16 + (lane & 15)] = part[f][l];
    meet();
    if (!(wn & 1))
#pragma unroll
        for (int f = 0; f < 4; ++f)
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int m = wm * 64 + f * 16 + (lane >> 4) * 8 + l;
                if (m < rows) put(h, size_t(m0 + m) * E + i, 0.25f * (part[f][l] + other[(f * 16 + (lane >> 4) * 8 + l) * 16 + (lane & 15)]));
            }
}

// ---- Experts ----
// Tiles of MT routes of one expert. Up: 64 gate and the same 64 up rows, act = silu(gate) * up in FP16; X: h8, the row of a
// route's token. Down: rows = down . act8, act8 the FP8 rows of act.
template <class Format, int MT>
__global__ __launch_bounds__(256) void k_up8(Experts e, const Tile* __restrict__ tiles, const int* __restrict__ order, Fp8Rows h8, uint16_t* __restrict__ act,
                                           int E) {
    __shared__ Smem8<MT> sm;
    using F = typename Fp8Blocks<Format>::T;
    const Tile tile = tiles[blockIdx.y];
    const int first = blockIdx.x * 64;
    const auto token = [&](int m) { return order[tile.first + m] / (e.top + 1); };
    const auto x_row = [&](int m) { return h8.q + size_t(token(m)) * h8.stride; };
    const auto x_scale = [&](int m, int b) { return h8.scale[size_t(token(m)) * (E / 256) + b]; };
    const auto w_row = [&](int r) { return first + (r & 63); };
    Acc<MT> acc;
    if (!tile.record) {
        acc = gemm8<MT, true>(sm, Int8Source{e.shared_gate.q, e.shared_gate.d, E, 0}, Int8Source{e.shared_up.q, e.shared_up.d, E, 0}, w_row, x_row, x_scale,
                              tile.count, E / 256);
    } else {
        const auto* record = reinterpret_cast<const uint8_t*>(tile.record);
        const size_t row = size_t(E / 256) * F::kBytes;
        acc = gemm8<MT, true>(sm, BlockSource<F>{record, row}, BlockSource<F>{record + e.up_at, row}, w_row, x_row, x_scale, tile.count, E / 256);
    }
    each8_pair(acc, [&](int m, int c, float g, float u) {
        if (m < tile.count) put(act, size_t(order[tile.first + m]) * e.ff + first + c, silu(g) * u);
    });
}
template <class Format, int MT>
__global__ __launch_bounds__(256) void k_down8(Experts e, const Tile* __restrict__ tiles, const int* __restrict__ order, Fp8Rows act8, uint16_t* __restrict__ rows,
                                             int E) {
    __shared__ Smem8<MT> sm;
    using F = typename Fp8Blocks<Format>::T;
    const Tile tile = tiles[blockIdx.y];
    const int first = blockIdx.x * 128;
    const auto x_row = [&](int m) { return act8.q + size_t(order[tile.first + m]) * act8.stride; };
    const auto x_scale = [&](int m, int b) { return act8.scale[size_t(order[tile.first + m]) * (e.ff / 256) + b]; };
    const auto w_row = [&](int r) { return first + r; };
    Acc<MT> acc;
    if (!tile.record) {
        const Int8Source w{e.shared_down.q, e.shared_down.d, e.ff, 0};
        acc = gemm8<MT, false>(sm, w, w, w_row, x_row, x_scale, tile.count, e.ff / 256);
    } else {
        const BlockSource<F> w{reinterpret_cast<const uint8_t*>(tile.record) + e.down_at, size_t(e.ff / 256) * F::kBytes};
        acc = gemm8<MT, false>(sm, w, w, w_row, x_row, x_scale, tile.count, e.ff / 256);
    }
    each8(acc, [&](int m, int c, float v) {
        if (m < tile.count) put(rows, size_t(order[tile.first + m]) * E + first + c, v);
    });
}

// act8 rows of the routes in tiles: a wave for 256 values of a route.
__global__ __launch_bounds__(256) void k_fp8_routes(const Tile* __restrict__ tiles, const int* __restrict__ order, const uint16_t* __restrict__ act, Fp8Rows to) {
    const Tile tile = tiles[blockIdx.x];
    const int lane = threadIdx.x & 31, blocks = to.k / 256;
    for (int p = int(threadIdx.x >> 5); p < tile.count * blocks; p += 8) {
        const size_t r = size_t(order[tile.first + p / blocks]);
        const int c = (p % blocks) * 256 + lane * 8;
        Half8v hv;
        __builtin_memcpy(&hv, act + r * to.k + c, 16);
        float v[8], amax = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = float(hv[i]), amax = fmaxf(amax, fabsf(v[i]));
        amax = wave_max(amax);
        const float inv = fp8_inv_scale(amax);
        *reinterpret_cast<uint2*>(to.q + r * to.stride + c) = make_uint2(fp8x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), fp8x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv));
        if (!lane) to.scale[r * blocks + c / 256] = fp8_scale(amax);
    }
}

// ---- INT8 ----
// v_wmma_i32_16x16x16_iu8 also runs at twice the FP16 rate. The int8 matrices go in as they are; X comes as int8 rows with
// one scale for 32 values. Each 32 columns end with a conversion and a multiply-add of every sum: exact weights, but more
// work on the vector units than FP8.
typedef int Int8v __attribute__((ext_vector_type(8)));
__device__ __forceinline__ Int8v wmma_i8(Fp8Pair a, Fp8Pair b, const Int8v& c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void)a, (void)b;
    return c;
#endif
}
__global__ __launch_bounds__(256) void k_dense_i8(Mat8 w, int n, Int8Rows8 x, float* __restrict__ y, int stride, int M, int K) {
    __shared__ __align__(16) uint8_t xs[2][128][64], ws[2][128][64];
    __shared__ float x_d[2][2][128], w_d[2][2][128];
    int m_tile, n_tile;
    grouped_tile(m_tile, n_tile);
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, li = lane & 15, lh = lane >> 4, wm = wave >> 2, wn = wave & 3;
    const int row = t >> 1, side = t & 1, m0 = m_tile * 128, n0 = n_tile * 128, rows = min(128, M - m0), steps = K / 64;
    const bool w_ok = n0 + row < n, x_ok = row < rows;
    const int8_t* wq = w_ok ? (w.q + size_t(n0 + row) * K) : nullptr;
    const uint16_t* wdp = w_ok ? (w.d + size_t(n0 + row) * (K / 32)) : nullptr;
    const int8_t* xq = x_ok ? (x.q + size_t(m0 + row) * x.stride) : nullptr;
    const float* xdp = x_ok ? (x.scale + size_t(m0 + row) * (x.k / 32)) : nullptr;
    const int swz = (row >> 1) & 3, rd = (li >> 1) & 3;
    const int b0 = wn * 32 + li, b1 = wn * 32 + 16 + li;
    uint4 wv0 = {}, wv1 = {}, xv0 = {}, xv1 = {};
    float wdv = 0.f, xdv = 0.f;
    // Thread `side` loads 32-column block `side` of the stage: 2 x 16 bytes of w and x, and their scales.
    const auto fetch = [&](int step) __attribute__((always_inline)) {
        if (w_ok) {
            const auto* p = reinterpret_cast<const uint4*>(wq + step * 64 + side * 32);
            wv0 = p[0], wv1 = p[1];
            wdv = half_bits(wdp[step * 2 + side]);
        }
        if (x_ok) {
            const auto* p = reinterpret_cast<const uint4*>(xq + step * 64 + side * 32);
            xv0 = p[0], xv1 = p[1];
            xdv = xdp[step * 2 + side];
        }
    };
    // Block `side` is columns 32 side .. 32 side + 31: pieces 2 side and 2 side + 1.
    const auto put = [&](int buffer) __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(&ws[buffer][row][((2 * side) ^ swz) * 16]) = wv0;
        *reinterpret_cast<uint4*>(&ws[buffer][row][((2 * side + 1) ^ swz) * 16]) = wv1;
        *reinterpret_cast<uint4*>(&xs[buffer][row][((2 * side) ^ swz) * 16]) = xv0;
        *reinterpret_cast<uint4*>(&xs[buffer][row][((2 * side + 1) ^ swz) * 16]) = xv1;
        w_d[buffer][side][row] = w_ok ? wdv : 0.f;
        x_d[buffer][side][row] = x_ok ? xdv : 0.f;
    };
    Float8v acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = Float8v(0.0f);
    const bool busy = wm * 64 < rows;
    fetch(0);
    put(0);
    meet();
#pragma nounroll
    for (int step = 0; step < steps; ++step) {
        const int buffer = step & 1;
        const bool more = step + 1 < steps;
        if (more) fetch(step + 1);
        if (busy)
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                Int8v sum[4][2];
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[i][0] = sum[i][1] = Int8v(0);
#pragma unroll
                for (int k = 2 * blk; k < 2 * blk + 2; ++k) {
                    const int c = ((k ^ rd) * 16) + lh * 8;
                    Fp8Pair af[4];
                    const Fp8Pair bf[2] = {load_fp8(&ws[buffer][b0][c]), load_fp8(&ws[buffer][b1][c])};
#pragma unroll
                    for (int i = 0; i < 4; ++i) af[i] = load_fp8(&xs[buffer][wm * 64 + i * 16 + li][c]);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int nn = 0; nn < 2; ++nn) sum[i][nn] = wmma_i8(af[i], bf[nn], sum[i][nn]);
                }
                const float s0 = w_d[buffer][blk][b0], s1 = w_d[buffer][blk][b1];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const float xd = x_d[buffer][blk][wm * 64 + i * 16 + lh * 8 + l];
                        acc[i][0][l] = fmaf(float(sum[i][0][l]), xd * s0, acc[i][0][l]);
                        acc[i][1][l] = fmaf(float(sum[i][1][l]), xd * s1, acc[i][1][l]);
                    }
            }
        if (more) {
            put(buffer ^ 1);
            meet();
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int m = wm * 64 + i * 16 + lh * 8 + l;
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const int c = n0 + wn * 32 + nn * 16 + li;
                if (m < rows && c < n) y[size_t(m0 + m) * stride + c] = acc[i][nn][l];
            }
        }
}
// FP16 rows as int8 rows with a scale for 32: a wave for 256 values, eight a lane; four lanes share a scale.
__global__ __launch_bounds__(256) void k_i8_rows(const uint16_t* __restrict__ x, int x_stride, Int8Rows8 out, int M) {
    const int lane = threadIdx.x & 31, blocks = out.k / 256;
    const size_t id = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5), r = id / blocks, kb = id % blocks;
    if (r >= size_t(M)) return;
    const int c = int(kb) * 256 + lane * 8;
    Half8v h;
    __builtin_memcpy(&h, x + r * x_stride + c, 16);
    float v[8], amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = float(h[i]), amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    const float d = amax / 127.f, inv = d > 0 ? 1.f / d : 0.f;
    uint32_t q[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i / 4] |= uint32_t(uint8_t(int8_t(__float2int_rn(v[i] * inv)))) << 8 * (i % 4);
    *reinterpret_cast<uint2*>(out.q + r * out.stride + c) = make_uint2(q[0], q[1]);
    if (!(lane & 3)) out.scale[r * (out.k / 32) + c / 32] = d;
}

// FP16 rows as FP8 rows: a wave for 256 values of a row, eight a lane.
__global__ __launch_bounds__(256) void k_fp8_rows(const uint16_t* __restrict__ x, int x_stride, Fp8Rows out, int M) {
    const int lane = threadIdx.x & 31, blocks = out.k / 256;
    const size_t id = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5), r = id / blocks, kb = id % blocks;
    if (r >= size_t(M)) return;
    const int c = int(kb) * 256 + lane * 8;
    Half8v h;
    __builtin_memcpy(&h, x + r * x_stride + c, 16);
    float v[8], amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = float(h[i]), amax = fmaxf(amax, fabsf(v[i]));
    amax = wave_max(amax);
    const float inv = fp8_inv_scale(amax);
    *reinterpret_cast<uint2*>(out.q + r * out.stride + c) = make_uint2(fp8x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), fp8x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv));
    if (!lane) out.scale[r * blocks + kb] = fp8_scale(amax);
}
} // namespace

void launch_fp8_rows(hipStream_t s, const uint16_t* x, int x_stride, const Fp8Rows& out, int M) {
    if (M <= 0 || out.k <= 0 || out.k % 256 || out.stride < out.k || out.stride % 16 || x_stride < out.k) throw std::invalid_argument("FP8 rows");
    k_fp8_rows<<<dim3(unsigned((size_t(M) * (out.k / 256) + 7) / 8)), dim3(256), 0, s>>>(x, x_stride, out, M);
    ok("FP8 rows");
}
void launch_i8_rows(hipStream_t s, const uint16_t* x, int x_stride, const Int8Rows8& out, int M) {
    if (M <= 0 || out.k <= 0 || out.k % 256 || out.stride < out.k || out.stride % 16 || x_stride < out.k) throw std::invalid_argument("int8 rows");
    k_i8_rows<<<dim3(unsigned((size_t(M) * (out.k / 256) + 7) / 8)), dim3(256), 0, s>>>(x, x_stride, out, M);
    ok("int8 rows");
}
void launch_gemm_i8(hipStream_t s, Mat8 w, const Int8Rows8& x, float* y, int stride, int M, int K) {
    if (M <= 0 || w.rows <= 0 || stride < w.rows || K <= 0 || K % 64 || w.columns || x.k < K || x.k % 32 || x.stride < x.k || x.stride % 16)
        throw std::invalid_argument("int8 matrix");
    k_dense_i8<<<dim3(groups(w.rows, 128), groups(M, 128)), dim3(256), 0, s>>>(w, w.rows, x, y, stride, M, K);
    ok("int8 matrix product");
}
void launch_wide_mix_in8(hipStream_t s, float* x, const float* b, const float* gamma, Mat8 inject, float* spread, float* next_spread, uint16_t* n,
                         const Fp8Rows& n8, int M, int E, float eps) {
    if (E % 256 || E > 8192 || n8.k != kStreams * E) throw std::invalid_argument("FP8 mixer");
    k_wide_mix_in8<<<dim3(M * kStreams), dim3(256), 0, s>>>(x, b, gamma, inject, spread, next_spread, n, n8, E, eps);
    ok("mixer");
}
void launch_wide_mix8(hipStream_t s, Mat8 down, Mat8 up, const Fp8Rows& n8, float* low, const Fp8Rows& low8, uint16_t* n, uint16_t* h, int M, int E) {
    if (down.rows != 256 || up.columns || low8.k != 256) throw std::invalid_argument("FP8 mixer");
    k_dense8<<<dim3(groups(down.rows, 128), groups(M, 128), kStreams), dim3(256), 0, s>>>(Int8Source{down.q, down.d, kStreams * E, 0}, down.rows, n8, low,
                                                                                          down.rows, M, E);
    k_wide_low8<<<dim3(groups(M, 8)), dim3(256), 0, s>>>(low, low8, M);
    k_mix_out8<<<dim3(E / 32, groups(M, 128)), dim3(256), 0, s>>>(up, low8, n, h, M, E);
    ok("FP8 mixer");
}
void launch_fp8_routes(hipStream_t s, const Tile* tiles, int count, const int* order, const uint16_t* act, const Fp8Rows& to) {
    if (to.k % 256) throw std::invalid_argument("FP8 rows");
    if (count) k_fp8_routes<<<dim3(count), dim3(256), 0, s>>>(tiles, order, act, to);
    ok("FP8 rows");
}
bool fp8_experts(const Experts& e) {
    bool fits = e.ff % 256 == 0;
    with_format(e.gate_up, [&]<class F>(F) { fits = fits && HasFp8<F>; });
    with_format(e.down, [&]<class F>(F) { fits = fits && HasFp8<F>; });
    return fits;
}
void launch_experts_up8(hipStream_t s, const Experts& e, const Tile* tiles, int count, int tile_rows, const int* order, const Fp8Rows& h8, uint16_t* act, int E) {
    with_format(e.gate_up, [&]<class F>(F) {
        if constexpr (HasFp8<F>) {
            if (tile_rows == 128) k_up8<F, 128><<<dim3(e.ff / 64, count), dim3(256), 0, s>>>(e, tiles, order, h8, act, E);
            else k_up8<F, 64><<<dim3(e.ff / 64, count), dim3(256), 0, s>>>(e, tiles, order, h8, act, E);
        } else throw std::invalid_argument("FP8 experts");
    });
    ok("FP8 experts");
}
void launch_experts_down8(hipStream_t s, const Experts& e, const Tile* tiles, int count, int tile_rows, const int* order, const Fp8Rows& act8, uint16_t* rows,
                          int E) {
    with_format(e.down, [&]<class F>(F) {
        if constexpr (HasFp8<F>) {
            if (tile_rows == 128) k_down8<F, 128><<<dim3(E / 128, count), dim3(256), 0, s>>>(e, tiles, order, act8, rows, E);
            else k_down8<F, 64><<<dim3(E / 128, count), dim3(256), 0, s>>>(e, tiles, order, act8, rows, E);
        } else throw std::invalid_argument("FP8 experts");
    });
    ok("FP8 experts");
}
void launch_gemm8(hipStream_t s, Mat8 w, const Fp8Rows& x, float* y, int stride, int M, int K, int parts) {
    if (M <= 0 || w.rows <= 0 || stride < w.rows || K <= 0 || parts <= 0 || K % 256 || w.columns || x.k <= 0 || K > x.k / parts || x.k % 256 || x.stride < x.k || x.stride % 16)
        throw std::invalid_argument("FP8 matrix");
    k_dense8<<<dim3(groups(w.rows, 128), groups(M, 128), parts), dim3(256), 0, s>>>(Int8Source{w.q, w.d, K * parts, 0}, w.rows, x, y, stride, M, K);
    ok("FP8 matrix product");
}
} // namespace qx
