// Many tokens at once: FP16 products with FP32 sums on the matrix units of RDNA 4.
#include "device.hpp"

#include <algorithm>
#include <type_traits>

namespace q35::gpu {
namespace {
using slices::bits;
using slices::each_byte;

// All local memory writes before it are visible after it. Unlike __syncthreads() it does not wait for loads from VRAM.
__device__ __forceinline__ void meet() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

// ---- Weights ----

// Weights 32 * step + 16 * side + {0..15} of a row: loaded first, expanded to FP16 once they are needed. Steps go up from 0,
// which lets a format keep what the next ones share. Weights of quantized formats come out kLift times larger: their
// smallest ones would lose bits in FP16.
constexpr float kLift = 64.f;
__device__ __forceinline__ uint4 load16(const std::uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, reinterpret_cast<const std::uint16_t*>(p), 16);
    return v;
}
__device__ __forceinline__ void to_words(const uint4& v, std::uint32_t (&w)[4]) { w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w; }

template<QType T> struct SliceOf;
template<> struct SliceOf<QType::Q4_1> { using type = slices::Q4_1; };
template<> struct SliceOf<QType::Q5_0> { using type = slices::Q5_0; };
template<> struct SliceOf<QType::Q5_1> { using type = slices::Q5_1; };
template<> struct SliceOf<QType::Q2_K> { using type = slices::Q2_K; };
template<> struct SliceOf<QType::Q3_K> { using type = slices::Q3_K; };
template<> struct SliceOf<QType::IQ2_XXS> { using type = slices::IQ2_XXS; };
template<> struct SliceOf<QType::IQ2_XS> { using type = slices::IQ2_XS; };
template<> struct SliceOf<QType::IQ3_XXS> { using type = slices::IQ3_XXS; };
template<> struct SliceOf<QType::IQ1_S> { using type = slices::IQ1_S; };
template<> struct SliceOf<QType::IQ4_NL> { using type = slices::IQ4_NL; };
template<> struct SliceOf<QType::IQ3_S> { using type = slices::IQ3_S; };
template<> struct SliceOf<QType::IQ2_S> { using type = slices::IQ2_S; };
template<> struct SliceOf<QType::IQ1_M> { using type = slices::IQ1_M; };
template<> struct SliceOf<QType::MXFP4> { using type = slices::MXFP4; };
template<> struct SliceOf<QType::Q2_0> { using type = slices::Q2_0; };

// Any format of slices.hpp. A slice lasts for two or four steps.
template<QType T> struct Weights {
    using F = typename SliceOf<T>::type;
    static constexpr float kScale = kLift;
    static constexpr int kCodes = [] { if constexpr (slices::Coded<F>) return F::kCodes; else return 0; }();
    static constexpr bool kSpread = std::is_base_of_v<slices::Planes, F>; // Its parts are 16 weights of four neighbouring blocks.
    slices::Slice<F::kParts> s;
    int part, word;
    const std::uint32_t* codes;
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        part = kSpread ? step & 3 : F::kParts == 4 ? (step & 1) * 2 + side : step & 1;
        word = F::kParts == 4 ? 0 : 4 * side;
        if (step & (kSpread ? 3 : 1)) return;
        const int slice = kSpread ? (step >> 2) * 2 + side : step >> 1;
        if constexpr (kCodes > 0) F::read(w, slice, s, codes);
        else F::read(w, slice, s);
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const {
        std::uint32_t v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = s.q[part][word + i];
        const Half8 scale = splat(static_cast<_Float16>(s.scale[part] * kScale));
        a = widen_signed(v[0], v[1]) * scale;
        b = widen_signed(v[2], v[3]) * scale;
        if constexpr (F::kOffset) {
            const Half8 offset = splat(static_cast<_Float16>(s.offset[part] * kScale));
            a += offset, b += offset;
        }
    }
};

template<> struct Weights<QType::Q8_0> {
    static constexpr float kScale = kLift;
    uint4 codes;
    float d;
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* block = w + step * 34;
        codes = load16(block + 2 + 16 * side);
        d = slices::half_at(block);
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const {
        const Half8 s = splat(static_cast<_Float16>(d * kScale));
        a = widen_signed(codes.x, codes.y) * s;
        b = widen_signed(codes.z, codes.w) * s;
    }
};

template<> struct Weights<QType::Q4_0> {
    static constexpr float kScale = kLift;
    uint4 codes;
    float d;
    int shift;
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* block = w + step * 18;
        codes = load16(block + 2);
        d = slices::half_at(block);
        shift = 4 * side;
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const {
        std::uint32_t v[4];
        to_words(codes, v);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = v[i] >> shift & each_byte(15);
        const Half8 s = splat(static_cast<_Float16>(d * kScale));
        a = (widen(v[0], v[1]) - splat(1032.f)) * s;
        b = (widen(v[2], v[3]) - splat(1032.f)) * s;
    }
};

template<bool Fifth> struct WeightsK45 {
    static constexpr float kScale = kLift;
    uint4 codes, top, head;
    int at;
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* b = w + (step >> 3) * (Fifth ? 176 : 144);
        at = step & 7;
        if (!at) {
            head = *reinterpret_cast<const uint4*>(b);
            if constexpr (Fifth) top = *reinterpret_cast<const uint4*>(b + 16 + 16 * side);
        }
        if (!(at & 1)) codes = *reinterpret_cast<const uint4*>(b + (Fifth ? 48 : 16) + 16 * at + 16 * side); // Low nibbles, then high ones.
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const {
        std::uint32_t v[4], fifth[4];
        to_words(codes, v);
        to_words(top, fifth);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = v[i] >> 4 * (at & 1) & each_byte(15);
            if constexpr (Fifth) v[i] |= (fifth[i] >> at & each_byte(1)) << 4;
        }
        const int k = 8 * (at & 3); // See slices::K45.
        const std::uint32_t scale = at < 4 ? bits(head.y, k, 6) : bits(head.w, k, 4) | bits(head.y, k + 6, 2) << 4;
        const std::uint32_t least = at < 4 ? bits(head.z, k, 6) : bits(head.w, k + 4, 4) | bits(head.z, k + 6, 2) << 4;
        const float d = kvq8::fp16_decode(std::uint16_t(head.x)), dmin = kvq8::fp16_decode(std::uint16_t(head.x >> 16));
        const Half8 s = splat(static_cast<_Float16>(d * float(scale) * kScale)), o = splat(static_cast<_Float16>(-dmin * float(least) * kScale));
        a = (widen(v[0], v[1]) - splat(1024.f)) * s + o;
        b = (widen(v[2], v[3]) - splat(1024.f)) * s + o;
    }
};
template<> struct Weights<QType::Q4_K> : WeightsK45<false> {};
template<> struct Weights<QType::Q5_K> : WeightsK45<true> {};

template<> struct Weights<QType::Q6_K> {
    static constexpr float kScale = kLift;
    uint4 low[2], high, scales;
    float d;
    int at, column;
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* b = w + (step >> 3) * 210;
        at = step & 7, column = side;
        if (!at) {
            scales = load16(b + 192);
            d = slices::half_at(b + 208);
        }
        if (!(at & 3)) {
            const int half = at >> 2;
            low[0] = load16(b + 64 * half + 16 * side);
            low[1] = load16(b + 64 * half + 32 + 16 * side);
            high = load16(b + 128 + 32 * half + 16 * side);
        }
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const {
        std::uint32_t v[4], h[4], s[4];
        to_words(at & 1 ? low[1] : low[0], v);
        to_words(high, h);
        to_words(scales, s);
        const int run = at & 3;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] >> 4 * (run >> 1) & each_byte(15)) | (h[i] >> 2 * run & each_byte(3)) << 4;
        const int index = at * 2 + column;
        const std::uint32_t word = index < 8 ? (index < 4 ? s[0] : s[1]) : (index < 12 ? s[2] : s[3]);
        const Half8 scale = splat(static_cast<_Float16>(d * float(std::int8_t(word >> 8 * (index & 3))) * kScale));
        a = (widen(v[0], v[1]) - splat(1056.f)) * scale;
        b = (widen(v[2], v[3]) - splat(1056.f)) * scale;
    }
};

template<> struct Weights<QType::IQ4_XS> {
    static constexpr float kScale = kLift;
    uint4 codes;
    uint2 head;
    int at, shift;
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* b = w + (step >> 3) * 136;
        at = step & 7, shift = 4 * side;
        if (!at) head = *reinterpret_cast<const uint2*>(b);
        codes = load16(b + 8 + 16 * at);
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const {
        std::uint32_t v[4];
        to_words(codes, v);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = slices::IQ4_XS::values(v[i] >> shift & each_byte(15));
        const int scale = int(bits(head.y, 4 * at, 4) | bits(head.x, 16 + 2 * at, 2) << 4) - 32;
        const Half8 s = splat(static_cast<_Float16>(kvq8::fp16_decode(std::uint16_t(head.x)) * float(scale) * kScale));
        a = widen_signed(v[0], v[1]) * s;
        b = widen_signed(v[2], v[3]) * s;
    }
};

template<> struct Weights<QType::F16> {
    static constexpr float kScale = 1.f;
    uint4 v[2];
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* p = reinterpret_cast<const uint4*>(w + step * 64 + side * 32);
        v[0] = p[0], v[1] = p[1];
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const { a = __builtin_bit_cast(Half8, v[0]), b = __builtin_bit_cast(Half8, v[1]); }
};
template<> struct Weights<QType::BF16> {
    static constexpr float kScale = 1.f;
    uint4 v[2];
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* p = reinterpret_cast<const uint4*>(w + step * 64 + side * 32);
        v[0] = p[0], v[1] = p[1];
    }
    static __device__ __forceinline__ Half8 half(const uint4& q) {
        std::uint32_t d[4];
        to_words(q, d);
        Half8 out;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[2 * i] = static_cast<_Float16>(__uint_as_float(d[i] << 16));
            out[2 * i + 1] = static_cast<_Float16>(__uint_as_float(d[i] & 0xffff0000u));
        }
        return out;
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const { a = half(v[0]), b = half(v[1]); }
};
template<> struct Weights<QType::F32> {
    static constexpr float kScale = 1.f;
    float4 v[4];
    __device__ __forceinline__ void load(const std::uint8_t* w, int step, int side) {
        const auto* p = reinterpret_cast<const float4*>(w + step * 128 + side * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = p[i];
    }
    static __device__ __forceinline__ Half8 half(const float4& p, const float4& q) {
        return {static_cast<_Float16>(p.x), static_cast<_Float16>(p.y), static_cast<_Float16>(p.z), static_cast<_Float16>(p.w),
                static_cast<_Float16>(q.x), static_cast<_Float16>(q.y), static_cast<_Float16>(q.z), static_cast<_Float16>(q.w)};
    }
    __device__ __forceinline__ void expand(Half8& a, Half8& b) const { a = half(v[0], v[1]), b = half(v[2], v[3]); }
};

// ---- Matrix products ----

enum class Mode { Dense, GateUp, ExpertUp, ExpertDown };
struct GemmArgs {
    GemmPart part[kGemmParts]; // GateUp: the gate, then the up projection. They share the first y.
    int end[kGemmParts];
    int M, cols;
    bool x_tiled, y_tiled, swizzle;
    float scale;
    const _Float16* x;
    std::size_t row; // Bytes of a row of weights.
    ExpertBatch expert;
    _Float16* y; // Of the experts.
};

// 64 rows of X times 128 rows of W. Every wave multiplies all rows of X with two strips of 16 rows of W: neighbours, or the
// gate and the up projection of the same 16 outputs. Two halves of local memory take turns. Workgroups with the same rows of
// W come one after the other, so most of them find the weights in the cache.
template<QType T, Mode kMode> __global__ __launch_bounds__(128) void k_gemm(const GemmArgs a) {
    constexpr bool kPair = kMode == Mode::GateUp || kMode == Mode::ExpertUp, kExpert = kMode == Mode::ExpertUp || kMode == Mode::ExpertDown;
    __shared__ __align__(16) _Float16 xs[2][kTileRows][32];
    __shared__ __align__(16) _Float16 ws[2][2 * kTileRows][32];
    __shared__ std::int32_t routes[kExpert ? kTileRows : 1];
    constexpr int kCodebook = [] { if constexpr (requires { Weights<T>::kCodes; }) return Weights<T>::kCodes ? Weights<T>::kCodes : 1; else return 1; }();
    __shared__ std::uint32_t codes[kCodebook];
    if constexpr (kCodebook > 1) reinterpret_cast<slices::Codes<typename Weights<T>::F>*>(codes)->load();
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, li = lane & 15, lh = lane >> 4, row = t >> 1, side = t & 1;

    int rows, from = 0, m_tile = 0, n0, outputs, stride = 0;
    const std::uint8_t *w, *up = nullptr;
    void* y = a.y;
    bool half = true;
    if constexpr (!kExpert) {
        int n_tile = 0;
        if (a.swizzle) {
            // Group 8 N-tiles across M-tiles so weights stay hot in L2 while X tiles reuse across 8 N-tiles.
            constexpr std::uint64_t kGrp = 8;
            const std::uint64_t gx = gridDim.x, gy = gridDim.y;
            const std::uint64_t flat = std::uint64_t(blockIdx.y) * gx + std::uint64_t(blockIdx.x);
            const std::uint64_t g_stride = kGrp * gy;
            const std::uint64_t g_id = flat / g_stride;
            const std::uint64_t rem = flat - g_id * g_stride;
            const std::uint64_t n0g = g_id * kGrp;
            const std::uint64_t gw = gx - n0g < kGrp ? gx - n0g : kGrp;
            const std::uint64_t mt = rem / gw;
            m_tile = int(mt);
            n_tile = int(n0g + (rem - mt * gw));
        } else {
            m_tile = int(blockIdx.x);
            n_tile = int(blockIdx.y);
        }
        int p = 0;
        if constexpr (kPair) n0 = n_tile * 64, up = a.part[1].m.w;
        else {
            while (n_tile >= a.end[p]) ++p;
            n0 = (n_tile - (p ? a.end[p - 1] : 0)) * 128;
        }
        const auto& part = a.part[p];
        from = m_tile * kTileRows;
        rows = min(kTileRows, a.M - from);
        outputs = part.m.rows, w = part.m.w, y = part.y, half = part.half, stride = part.stride;
    } else {
        const auto& e = a.expert;
        if (int(blockIdx.y) >= *e.n_tiles) return;
        const RouteTile tile = e.tiles[blockIdx.y];
        const std::uint64_t entry = e.table[tile.expert];
        if (entry & kOutside) return;
        const auto* record = reinterpret_cast<const std::uint8_t*>(entry);
        rows = tile.count;
        if constexpr (kPair) n0 = blockIdx.x * 64, outputs = e.experts.ff, w = record, up = record + e.experts.up_at;
        else n0 = blockIdx.x * 128, outputs = e.E, w = record + e.experts.down_at;
        if (t < rows) routes[t] = e.perm[tile.first + t];
        __syncthreads();
    }

    const int steps = a.cols / 32;
    const _Float16* x_row = nullptr;
    const std::size_t x_step = (!kExpert && a.x_tiled) ? std::size_t(kTileRows * 32) : std::size_t(32);
    if (row < rows) {
        if constexpr (!kExpert) {
            if (a.x_tiled)
                x_row = a.x + (std::size_t(m_tile) * std::size_t(steps)) * std::size_t(kTileRows * 32) + std::size_t(row) * 32;
            else
                x_row = a.x + std::size_t(from + row) * std::size_t(a.cols);
        } else {
            const int r = kPair ? routes[row] / a.expert.experts.top : routes[row];
            x_row = a.x + std::size_t(r) * std::size_t(a.cols);
        }
    }
    const std::uint8_t* w_row[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = kPair ? n0 + row : n0 + row + i * 64;
        w_row[i] = r < outputs ? (kPair && i ? up : w) + std::size_t(r) * a.row : nullptr;
    }
    // Lanes read rows with a stride of 64 bytes. Swapping groups of eight columns by row spreads them over the banks.
    const int c0 = ((2 * side) ^ (row & 3)) * 8, c1 = ((2 * side + 1) ^ (row & 3)) * 8;

    uint4 x_next[2] = {};
    Weights<T> w_next[2] = {};
    if constexpr (kCodebook > 1)
        for (auto& next : w_next) next.codes = codes;
    const auto fetch = [&](int step) __attribute__((always_inline)) {
        if (x_row) {
            const auto* p = reinterpret_cast<const uint4*>(x_row + std::size_t(step) * x_step + 16 * side);
            x_next[0] = p[0], x_next[1] = p[1];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (w_row[i]) w_next[i].load(w_row[i], step, side);
    };
    const auto put = [&](int buffer) __attribute__((always_inline)) {
        *reinterpret_cast<uint4*>(&xs[buffer][row][c0]) = x_next[0];
        *reinterpret_cast<uint4*>(&xs[buffer][row][c1]) = x_next[1];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            Half8 p, q;
            w_next[i].expand(p, q);
            store8(&ws[buffer][i * 64 + row][c0], p);
            store8(&ws[buffer][i * 64 + row][c1], q);
        }
    };
    const int strip[2] = {kPair ? wave * 16 : wave * 32, kPair ? 64 + wave * 16 : wave * 32 + 16};

    Float8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = zero8();
    fetch(0);
    put(0);
    meet();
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
        meet();
    }

    constexpr float kDown = 1.f / Weights<T>::kScale;
    const float scale = kPair ? kDown : kMode == Mode::ExpertDown ? kDown / kHiddenScale : kDown * a.scale;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r = i * 16 + lh * 8 + l;
            if (r >= rows) continue;
            if constexpr (kPair) {
                const int c = n0 + strip[0] + li;
                if (c >= outputs) continue;
                const _Float16 val = static_cast<_Float16>(silu(acc[i][0][l] * scale) * (acc[i][1][l] * scale * kHiddenScale));
                if constexpr (!kExpert) {
                    if (a.y_tiled) {
                        const std::size_t idx = (std::size_t(m_tile) * std::size_t(outputs >> 5) + std::size_t(c >> 5)) * std::size_t(kTileRows * 32)
                                              + std::size_t(r) * 32 + std::size_t(c & 31);
                        static_cast<_Float16*>(y)[idx] = val;
                    } else {
                        static_cast<_Float16*>(y)[std::size_t(from + r) * stride + c] = val;
                    }
                } else {
                    static_cast<_Float16*>(y)[std::size_t(routes[r]) * outputs + c] = val;
                }
            } else
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int c = n0 + strip[n] + li;
                    if (c >= outputs) continue;
                    const float v = acc[i][n][l] * scale;
                    if constexpr (kExpert) static_cast<_Float16*>(y)[std::size_t(routes[r]) * outputs + c] = static_cast<_Float16>(v);
                    else if (half) static_cast<_Float16*>(y)[std::size_t(from + r) * stride + c] = static_cast<_Float16>(v);
                    else static_cast<float*>(y)[std::size_t(from + r) * stride + c] = v;
                }
        }
}

template<Mode kMode> void launch_products(hipStream_t s, QType type, const dim3& grid, const GemmArgs& a) {
    switch (type) {
    case QType::Q4_0: k_gemm<QType::Q4_0, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::Q8_0: k_gemm<QType::Q8_0, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::Q4_K: k_gemm<QType::Q4_K, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::Q5_K: k_gemm<QType::Q5_K, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::Q6_K: k_gemm<QType::Q6_K, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::IQ4_XS: k_gemm<QType::IQ4_XS, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::F16: k_gemm<QType::F16, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::BF16: k_gemm<QType::BF16, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::F32: k_gemm<QType::F32, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::Q4_1: k_gemm<QType::Q4_1, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::Q5_0: k_gemm<QType::Q5_0, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::Q5_1: k_gemm<QType::Q5_1, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::Q2_K: k_gemm<QType::Q2_K, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::Q3_K: k_gemm<QType::Q3_K, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::IQ2_XXS: k_gemm<QType::IQ2_XXS, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::IQ2_XS: k_gemm<QType::IQ2_XS, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::IQ3_XXS: k_gemm<QType::IQ3_XXS, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::IQ1_S: k_gemm<QType::IQ1_S, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::IQ4_NL: k_gemm<QType::IQ4_NL, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::IQ3_S: k_gemm<QType::IQ3_S, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::IQ2_S: k_gemm<QType::IQ2_S, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::IQ1_M: k_gemm<QType::IQ1_M, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::MXFP4: k_gemm<QType::MXFP4, kMode><<<grid, 128, 0, s>>>(a); break;
    case QType::Q2_0: k_gemm<QType::Q2_0, kMode><<<grid, 128, 0, s>>>(a); break;
    default: throw std::invalid_argument("qwen35: weight format");
    }
    launched("matrix products");
}

// ---- Matrix products in FP8 E4M3 ----
//
// v_wmma_f32_16x16x16_fp8_fp8 runs at twice the FP16 rate. X comes as tiles of 128 rows x 256 columns with one scale per row
// (amax / 448); a workgroup expands the weights of 128 rows (or 64 gate and 64 up rows) 64 columns at a time into E4M3, with
// one scale per row and 256 columns that the block headers bound. So nothing changes in VRAM and nothing is scaled at load
// time. The four stages of 256 columns sum up unscaled; their sum is scaled once. FP8 keeps three bits of mantissa wherever
// a value is in range, so a coarse scale costs little.
// Eight waves of 64 x 32 outputs. Lanes store 16-byte chunks of a 64-byte row of local memory at chunk ^ ((row >> 1) & 3).
constexpr float kFp8Max = 448.f;      // The largest finite E4M3 value. Larger ones saturate to it.
constexpr float kFp8MinAmax = 1e-30f; // Below it a block counts as zero: kFp8Max / amax stays finite.
__device__ __forceinline__ float fp8_inv_scale(float a) { return a > kFp8MinAmax ? kFp8Max / a : 0.f; }
__device__ __forceinline__ float fp8_scale(float a) { return a > kFp8MinAmax ? a / kFp8Max : 0.f; }
__device__ __forceinline__ std::uint32_t fp8x4(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int low = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return std::uint32_t(__builtin_amdgcn_cvt_pk_fp8_f32(c, d, low, true));
#else
    (void)a, (void)b, (void)c, (void)d;
    return 0;
#endif
}
// Four bytes u as E4M3 codes of u * ds + off.
__device__ __forceinline__ std::uint32_t fp8_of_bytes(std::uint32_t u, float ds, float off) {
    return fp8x4(float(u & 255) * ds + off, float(u >> 8 & 255) * ds + off, float(u >> 16 & 255) * ds + off, float(u >> 24) * ds + off);
}
__device__ __forceinline__ uint4 fp8_of_bytes(const uint4& u, float ds, float off) {
    return make_uint4(fp8_of_bytes(u.x, ds, off), fp8_of_bytes(u.y, ds, off), fp8_of_bytes(u.z, ds, off), fp8_of_bytes(u.w, ds, off));
}
template<class F> __device__ __forceinline__ uint4 map4(const uint4& v, F f) { return make_uint4(f(v.x), f(v.y), f(v.z), f(v.w)); }

using Fp8Pair = __attribute__((__vector_size__(2 * sizeof(int)))) int;
__device__ __forceinline__ Float8 wmma8(Fp8Pair a, Fp8Pair b, const Float8& c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a, (void)b;
    return c;
#endif
}
__device__ __forceinline__ Fp8Pair load_fp8(const std::uint8_t* p) {
    Fp8Pair v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

struct Fp8Tile {
    std::uint8_t q[4][128][64]; // [64 columns][row][column]
    float sc[128];
};
static_assert(sizeof(Fp8Tile) == kFp8TileBytes, "FP8 tiles");

// X of M rows (FP16, plain or in tiles of 64 x 32) as FP8 tiles. A wave for 256 columns of a row, eight values a lane.
__global__ __launch_bounds__(256) void k_fp8_rows(const _Float16* __restrict__ x, Fp8Tile* __restrict__ out, int M, int cols, bool x_tiled) {
    const int lane = threadIdx.x & 31, blocks = cols / 256;
    const std::size_t id = std::size_t(blockIdx.x) * 8u + std::size_t(threadIdx.x >> 5);
    const std::size_t r = id / std::size_t(blocks), kb = id % std::size_t(blocks);
    if (r >= std::size_t(M)) return;
    const int c = int(kb) * 256 + lane * 8;
    const std::size_t at = x_tiled ? ((r >> 6) * std::size_t(cols >> 5) + std::size_t(c >> 5)) * std::size_t(kTileRows * 32)
                                         + (r & 63u) * 32u + std::size_t(c & 31)
                                   : r * std::size_t(cols) + std::size_t(c);
    const Half8 h = load8(x + at);
    float v[8], amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = float(h[i]), amax = fmaxf(amax, fabsf(v[i]));
    amax = wave_max(amax);
    const float inv = fp8_inv_scale(amax);
    Fp8Tile& t = out[(r >> 7) * std::size_t(blocks) + kb];
    *reinterpret_cast<uint2*>(&t.q[lane >> 3][r & 127u][(lane & 7) * 8]) =
        make_uint2(fp8x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), fp8x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv));
    if (!lane) t.sc[r & 127u] = fp8_scale(amax);
}

// Weights of a format, 256 a block. Head: what a block shares, read at its start; amax bounds its values. Codes: what stage
// p (columns 64p..64p+63) needs of lane `side`: columns 16 side + {0..15} ("low") and 32 + 16 side + {0..15} ("high").
template<QType T> struct W8;

template<bool Fifth> struct W8K45 {
    static constexpr int kBytes = Fifth ? 176 : 144;
    struct Head { uint4 h; };
    struct Codes { uint4 q, top; };
    static __device__ __forceinline__ Head head(const std::uint8_t* b) { return {*reinterpret_cast<const uint4*>(b)}; }
    // Scale and minimum of sub-block j, times d and dmin.
    static __device__ __forceinline__ void scales(const uint4& h, int j, float& d, float& m) {
        const int k = 8 * (j & 3);
        const std::uint32_t sc = j < 4 ? bits(h.y, k, 6) : bits(h.w, k, 4) | bits(h.y, k + 6, 2) << 4;
        const std::uint32_t mn = j < 4 ? bits(h.z, k, 6) : bits(h.w, k + 4, 4) | bits(h.z, k + 6, 2) << 4;
        d = kvq8::fp16_decode(std::uint16_t(h.x)) * float(sc), m = kvq8::fp16_decode(std::uint16_t(h.x >> 16)) * float(mn);
    }
    static __device__ __forceinline__ float amax(const Head& h) {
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
    static __device__ __forceinline__ Codes codes(const std::uint8_t* b, int p, int side) {
        Codes c;
        c.q = *reinterpret_cast<const uint4*>(b + (Fifth ? 48 : 16) + 32 * p + 16 * side);
        if constexpr (Fifth) c.top = *reinterpret_cast<const uint4*>(b + 16 + 16 * side);
        return c;
    }
    static __device__ __forceinline__ void convert(const Head& h, const Codes& c, int p, int, float inv, uint4& lo, uint4& hi) {
        uint4 a = map4(c.q, [](std::uint32_t v) { return v & each_byte(15); }), b = map4(c.q, [](std::uint32_t v) { return v >> 4 & each_byte(15); });
        if constexpr (Fifth) {
            const int j = 2 * p;
            const uint4 f0 = map4(c.top, [j](std::uint32_t v) { return (v >> j & each_byte(1)) << 4; });
            const uint4 f1 = map4(c.top, [j](std::uint32_t v) { return (v >> (j + 1) & each_byte(1)) << 4; });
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
template<> struct W8<QType::Q4_K> : W8K45<false> {};
template<> struct W8<QType::Q5_K> : W8K45<true> {};

template<> struct W8<QType::Q6_K> {
    static constexpr int kBytes = 210;
    struct Head { uint4 sc; float d; };
    struct Codes { uint4 low, high, top; };
    static __device__ __forceinline__ Head head(const std::uint8_t* b) { return {load16(b + 192), slices::half_at(b + 208)}; }
    static __device__ __forceinline__ float amax(const Head& h) {
        std::uint32_t s[4];
        to_words(h.sc, s);
        int most = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) most = max(most, abs(int(std::int8_t(s[i >> 2] >> 8 * (i & 3)))));
        return fabsf(h.d) * float(32 * most);
    }
    static __device__ __forceinline__ Codes codes(const std::uint8_t* b, int p, int side) {
        const int half = p >> 1;
        return {load16(b + 64 * half + 16 * side), load16(b + 64 * half + 32 + 16 * side), load16(b + 128 + 32 * half + 16 * side)};
    }
    static __device__ __forceinline__ float scale(const Head& h, int i) {
        std::uint32_t s[4];
        to_words(h.sc, s);
        return h.d * float(std::int8_t(s[i >> 2] >> 8 * (i & 3)));
    }
    static __device__ __forceinline__ void convert(const Head& h, const Codes& c, int p, int side, float inv, uint4& lo, uint4& hi) {
        const int run = 4 * (p & 1);
        const auto nibble = [run](std::uint32_t v) { return v >> run & each_byte(15); };
        const uint4 a = map4(c.low, nibble), b = map4(c.high, nibble);
        const uint4 ta = map4(c.top, [run](std::uint32_t v) { return (v >> run & each_byte(3)) << 4; });
        const uint4 tb = map4(c.top, [run](std::uint32_t v) { return (v >> (run + 2) & each_byte(3)) << 4; });
        const float s0 = scale(h, 4 * p + side) * inv, s1 = scale(h, 4 * p + 2 + side) * inv;
        lo = fp8_of_bytes(make_uint4(a.x | ta.x, a.y | ta.y, a.z | ta.z, a.w | ta.w), s0, -32.f * s0);
        hi = fp8_of_bytes(make_uint4(b.x | tb.x, b.y | tb.y, b.z | tb.z, b.w | tb.w), s1, -32.f * s1);
    }
};

// Blocks of 32: FP16 scale, then the codes. Stage p is blocks 2p and 2p + 1.
template<int kBlock, bool Eight> struct W8Q32 {
    static constexpr int kBytes = 8 * kBlock;
    struct Head { float most; };
    struct Codes { uint4 q[2]; float d[2]; };
    static __device__ __forceinline__ Head head(const std::uint8_t* b) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) a = fmaxf(a, fabsf(slices::half_at(b + j * kBlock)));
        return {a * (Eight ? 128.f : 8.f)};
    }
    static __device__ __forceinline__ float amax(const Head& h) { return h.most; }
    static __device__ __forceinline__ Codes codes(const std::uint8_t* b, int p, int side) {
        Codes c;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto* block = b + (2 * p + i) * kBlock;
            c.q[i] = load16(block + 2 + (Eight ? 16 * side : 0));
            c.d[i] = slices::half_at(block);
        }
        return c;
    }
    static __device__ __forceinline__ void convert(const Head&, const Codes& c, int, int side, float inv, uint4& lo, uint4& hi) {
        uint4* out[2] = {&lo, &hi};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float ds = c.d[i] * inv;
            const int shift = 4 * side;
            *out[i] = Eight ? fp8_of_bytes(map4(c.q[i], [](std::uint32_t v) { return v ^ 0x80808080u; }), ds, -128.f * ds)
                            : fp8_of_bytes(map4(c.q[i], [shift](std::uint32_t v) { return v >> shift & each_byte(15); }), ds, -8.f * ds);
        }
    }
};
template<> struct W8<QType::Q8_0> : W8Q32<34, true> {};
template<> struct W8<QType::Q4_0> : W8Q32<18, false> {};

template<> struct W8<QType::IQ4_XS> {
    static constexpr int kBytes = 136;
    struct Head { uint2 h; };
    struct Codes { uint4 q[2]; };
    static __device__ __forceinline__ Head head(const std::uint8_t* b) { return {*reinterpret_cast<const uint2*>(b)}; }
    static __device__ __forceinline__ float scale(const uint2& h, int j) {
        return kvq8::fp16_decode(std::uint16_t(h.x)) * float(int(bits(h.y, 4 * j, 4) | bits(h.x, 16 + 2 * j, 2) << 4) - 32);
    }
    static __device__ __forceinline__ float amax(const Head& h) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) a = fmaxf(a, fabsf(scale(h.h, j)));
        return a * 127.f;
    }
    static __device__ __forceinline__ Codes codes(const std::uint8_t* b, int p, int) { return {{load16(b + 8 + 32 * p), load16(b + 24 + 32 * p)}}; }
    static __device__ __forceinline__ void convert(const Head& h, const Codes& c, int p, int side, float inv, uint4& lo, uint4& hi) {
        const float s0 = scale(h.h, 2 * p) * inv, s1 = scale(h.h, 2 * p + 1) * inv;
        const int shift = 4 * side;
        const auto value = [shift](std::uint32_t v) { return slices::IQ4_XS::values(v >> shift & each_byte(15)) ^ 0x80808080u; };
        lo = fp8_of_bytes(map4(c.q[0], value), s0, -128.f * s0);
        hi = fp8_of_bytes(map4(c.q[1], value), s1, -128.f * s1);
    }
};

constexpr bool fp8_format(QType t) {
    return t == QType::Q4_K || t == QType::Q5_K || t == QType::Q6_K || t == QType::Q8_0 || t == QType::Q4_0 || t == QType::IQ4_XS;
}

// Dense: 128 rows of X times 128 rows of W, the parts of a launch side by side. kPair: times 64 rows of the gate and the same
// 64 of the up projection, y = silu(gate) * up * kHiddenScale. Tiles run in groups of 8 along N over all of M.
template<QType T, bool kPair> __global__ __launch_bounds__(256) void k_gemm8(const GemmArgs a, const Fp8Tile* __restrict__ xt) {
    using F = W8<T>;
    __shared__ __align__(16) std::uint8_t xs[2][128][64], ws[2][128][64];
    __shared__ float x_sc[2][128], w_sc[2][128];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, li = lane & 15, lh = lane >> 4, wm = wave >> 2, wn = wave & 3;
    const int row = t >> 1, side = t & 1;

    int m_tile, n_tile;
    {
        constexpr std::uint64_t kGroup = 8;
        const std::uint64_t gx = gridDim.x, gy = gridDim.y, flat = std::uint64_t(blockIdx.y) * gx + blockIdx.x, group = flat / (kGroup * gy);
        const std::uint64_t rest = flat - group * kGroup * gy, first = group * kGroup, width = gx - first < kGroup ? gx - first : kGroup;
        m_tile = int(rest / width), n_tile = int(first + rest % width);
    }
    int p = 0;
    if constexpr (!kPair)
        while (n_tile >= a.end[p]) ++p;
    const auto& part = a.part[p];
    const int n0 = kPair ? n_tile * 64 : (n_tile - (p ? a.end[p - 1] : 0)) * 128, outputs = part.m.rows, from = m_tile * 128;
    const int rows = min(128, a.M - from), blocks = a.cols / 256;
    const int r = kPair ? n0 + (row & 63) : n0 + row;
    const std::uint8_t* w_row = r < outputs ? (kPair && row >= 64 ? a.part[1].m.w : part.m.w) + std::size_t(r) * a.row : nullptr;
    const Fp8Tile* x_tiles = xt + std::size_t(m_tile) * std::size_t(blocks);
    const bool x_ok = row < rows;

    const int swz = (row >> 1) & 3, c_lo = (side ^ swz) * 16, c_hi = ((2 + side) ^ swz) * 16, rd = (li >> 1) & 3;
    const int b0 = kPair ? wn * 16 + li : wn * 32 + li, b1 = kPair ? 64 + wn * 16 + li : wn * 32 + 16 + li;

    typename F::Head head{};
    typename F::Codes codes{};
    uint4 x_lo = {}, x_hi = {};
    float inv = 0.f;
    const auto fetch = [&](int block, int stage) __attribute__((always_inline)) {
        if (x_ok) {
            const Fp8Tile& tile = x_tiles[block];
            x_lo = *reinterpret_cast<const uint4*>(&tile.q[stage][row][16 * side]);
            x_hi = *reinterpret_cast<const uint4*>(&tile.q[stage][row][32 + 16 * side]);
        }
        if (w_row) codes = F::codes(w_row + std::size_t(block) * F::kBytes, stage, side);
    };
    // At the start of a block: its scales, into buffer `sb`.
    const auto begin = [&](int block, int sb) __attribute__((always_inline)) {
        if (w_row) head = F::head(w_row + std::size_t(block) * F::kBytes);
        const float amax = F::amax(head);
        inv = fp8_inv_scale(amax);
        if (!side) {
            w_sc[sb][row] = fp8_scale(amax);
            x_sc[sb][row] = x_ok ? x_tiles[block].sc[row] : 0.f;
        }
    };
    const auto put = [&](int buffer, int stage) __attribute__((always_inline)) {
        uint4 lo = {}, hi = {};
        if (w_row) F::convert(head, codes, stage, side, inv, lo, hi);
        *reinterpret_cast<uint4*>(&ws[buffer][row][c_lo]) = lo;
        *reinterpret_cast<uint4*>(&ws[buffer][row][c_hi]) = hi;
        *reinterpret_cast<uint4*>(&xs[buffer][row][c_lo]) = x_lo;
        *reinterpret_cast<uint4*>(&xs[buffer][row][c_hi]) = x_hi;
    };

    Float8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = zero8();
    const bool busy = wm * 64 < rows; // Waves without rows only help to load.
    begin(0, 0);
    fetch(0, 0);
    put(0, 0);
    meet();
#pragma nounroll
    for (int block = 0; block < blocks; ++block) {
        const int sb = block & 1;
        Float8 sum[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i][0] = sum[i][1] = zero8();
#pragma nounroll
        for (int stage = 0; stage < 4; ++stage) {
            const int buffer = stage & 1, next_block = stage == 3 ? block + 1 : block, next_stage = (stage + 1) & 3;
            const bool more = next_block < blocks;
            if (more) {
                if (!next_stage && w_row) head = F::head(w_row + std::size_t(next_block) * F::kBytes);
                fetch(next_block, next_stage);
            }
            if (busy)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c = ((k ^ rd) * 16) + lh * 8;
                    Fp8Pair af[4];
                    const Fp8Pair bf[2] = {load_fp8(&ws[buffer][b0][c]), load_fp8(&ws[buffer][b1][c])};
#pragma unroll
                    for (int i = 0; i < 4; ++i) af[i] = load_fp8(&xs[buffer][wm * 64 + i * 16 + li][c]);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int n = 0; n < 2; ++n) sum[i][n] = wmma8(af[i], bf[n], sum[i][n]);
                }
            if (more) {
                if (!next_stage) {
                    const float amax = F::amax(head);
                    inv = fp8_inv_scale(amax);
                    if (!side) {
                        w_sc[sb ^ 1][row] = fp8_scale(amax);
                        x_sc[sb ^ 1][row] = x_ok ? x_tiles[next_block].sc[row] : 0.f;
                    }
                }
                put(buffer ^ 1, next_stage);
                meet();
            }
        }
        const float s0 = w_sc[sb][b0], s1 = w_sc[sb][b1];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float x = x_sc[sb][wm * 64 + i * 16 + lh * 8 + l];
                acc[i][0][l] += sum[i][0][l] * (s0 * x);
                acc[i][1][l] += sum[i][1][l] * (s1 * x);
            }
    }

    void* y = part.y;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int m = wm * 64 + i * 16 + lh * 8 + l;
            if (m >= rows) continue;
            if constexpr (kPair) {
                const int c = n0 + wn * 16 + li;
                if (c >= outputs) continue;
                const _Float16 val = static_cast<_Float16>(silu(acc[i][0][l]) * (acc[i][1][l] * kHiddenScale));
                if (a.y_tiled) {
                    const int mt = (from + m) >> 6, mr = (from + m) & 63;
                    static_cast<_Float16*>(y)[(std::size_t(mt) * std::size_t(outputs >> 5) + std::size_t(c >> 5)) * std::size_t(kTileRows * 32)
                                              + std::size_t(mr) * 32 + std::size_t(c & 31)] = val;
                } else static_cast<_Float16*>(y)[std::size_t(from + m) * part.stride + c] = val;
            } else
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int c = n0 + wn * 32 + n * 16 + li;
                    if (c >= outputs) continue;
                    const float v = acc[i][n][l] * a.scale;
                    if (part.half) static_cast<_Float16*>(y)[std::size_t(from + m) * part.stride + c] = static_cast<_Float16>(v);
                    else static_cast<float*>(y)[std::size_t(from + m) * part.stride + c] = v;
                }
        }
}

template<bool kPair> void launch_fp8(hipStream_t s, QType type, const dim3& grid, const GemmArgs& a, const Fp8Tile* x) {
    switch (type) {
    case QType::Q4_0: k_gemm8<QType::Q4_0, kPair><<<grid, 256, 0, s>>>(a, x); break;
    case QType::Q8_0: k_gemm8<QType::Q8_0, kPair><<<grid, 256, 0, s>>>(a, x); break;
    case QType::Q4_K: k_gemm8<QType::Q4_K, kPair><<<grid, 256, 0, s>>>(a, x); break;
    case QType::Q5_K: k_gemm8<QType::Q5_K, kPair><<<grid, 256, 0, s>>>(a, x); break;
    case QType::Q6_K: k_gemm8<QType::Q6_K, kPair><<<grid, 256, 0, s>>>(a, x); break;
    case QType::IQ4_XS: k_gemm8<QType::IQ4_XS, kPair><<<grid, 256, 0, s>>>(a, x); break;
    default: throw std::invalid_argument("qwen35: FP8 weight format");
    }
    launched("matrix products");
}
// X in FP8 if the products may use it: null if not.
const Fp8Tile* fp8_input(hipStream_t s, const Fp8Room& room, const _Float16* x, int M, int cols, bool x_tiled) {
    if (!room.data || (reinterpret_cast<std::uintptr_t>(room.data) & 15u) != 0 || M <= 16 || cols % 256 || fp8_bytes(M, cols) > room.bytes) return nullptr;
    auto* out = reinterpret_cast<Fp8Tile*>(room.data);
    k_fp8_rows<<<int((std::size_t(M) * std::size_t(cols / 256) + 7u) / 8u), 256, 0, s>>>(x, out, M, cols, x_tiled);
    launched("FP8 input");
    return out;
}

// y = silu(gate) * up * kHiddenScale from [M][gate rows, up rows]
__global__ __launch_bounds__(256) void k_join(const float* __restrict__ both, _Float16* __restrict__ y, int M, int rows) {
    const std::size_t i = std::size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= std::size_t(M) * rows) return;
    const float* p = both + i / rows * 2 * rows + i % rows;
    y[i] = static_cast<_Float16>(silu(p[0]) * p[rows] * kHiddenScale);
}

__global__ __launch_bounds__(256) void k_add_norm(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ gamma,
                                                  _Float16* __restrict__ n, float* __restrict__ n32, int E, float eps, bool n_tiled) {
    __shared__ float shared[8];
    const std::size_t row = std::size_t(blockIdx.x) * E;
    float sum = 0.f;
    if (y)
        for (int i = threadIdx.x; i < E; i += 256) x[row + i] += y[row + i];
    if (!gamma) return;
    for (int i = threadIdx.x; i < E; i += 256) sum += x[row + i] * x[row + i];
    const float scale = rsqrtf(group_sum(sum, shared) / float(E) + eps);
    const std::size_t tile_base = n_tiled ? (std::size_t(blockIdx.x >> 6) * std::size_t(E >> 5) * std::size_t(kTileRows * 32)
                                           + std::size_t(blockIdx.x & 63) * 32) : 0;
    for (int i = threadIdx.x; i < E; i += 256) {
        const float v = x[row + i] * scale * gamma[i];
        if (n) {
            if (n_tiled) n[tile_base + std::size_t(i >> 5) * std::size_t(kTileRows * 32) + std::size_t(i & 31)] = static_cast<_Float16>(v);
            else n[row + i] = static_cast<_Float16>(v);
        }
        if (n32) n32[row + i] = v;
    }
}

// ---- Linear attention ----

// Tokens go through the recurrent update in blocks of kBlock. Inside a block the state S before it is enough: with unit keys
// k, values v and the products g(j, t) of the decays behind token j up to t,
//   d_t = learn_t (v_t - g(-1, t) S k_t - sum_{j < t} g(j, t) d_j (k_j . k_t))
//   y_t = g(-1, t) S q_t + sum_{j <= t} g(j, t) d_j (k_j . q_t)
//   S  <- g(-1, last) S + sum_j g(j, last) d_j k_j^T
// so all large products are matrix products.
constexpr int kBlock = 16;
struct Convolved {
    _Float16* rows;    // [padded][queries, keys]
    _Float16* columns; // [padded / kBlock][keys, values][kBlock]
    float2* gates;     // [padded][heads] learning rate and decay
    float* raw;        // [M][heads][kState]
};
// Tokens that only fill up the last block change nothing.
__global__ __launch_bounds__(256) void k_delta_gates(const Delta d, const float* __restrict__ ab, float2* __restrict__ to, int M, int padded) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = i / d.heads, head = i % d.heads;
    if (t >= padded) return;
    float2 g = make_float2(0.f, 1.f);
    if (t < M) {
        const float* row = ab + std::size_t(t) * 2 * d.heads;
        g = make_float2(sigmoid(row[head]), __expf(d.rate[head] * softplus(row[d.heads + head] + d.shift[head])));
    }
    to[i] = g;
}
// Convolved channels of a token, keys and queries scaled to length one: one workgroup for two groups of 128 channels.
__global__ __launch_bounds__(256) void k_convolve(const Delta d, const float* __restrict__ qkvz, const Convolved out, int M, int position) {
    __shared__ float squares[8];
    const int t = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, ch = blockIdx.x * 256 + threadIdx.x;
    const int inputs = d.channels(), width = inputs + d.heads * kState, key_channels = d.key_heads * kState;
    float v = 0.f;
    if (t < M) {
        const float4 c = reinterpret_cast<const float4*>(d.conv)[ch];
        const float taps[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
        for (int j = 0; j < kTaps; ++j) {
            const int from = t - (kTaps - 1) + j;
            if (position + from < 0) continue;
            v = fmaf(taps[j], from >= 0 ? qkvz[std::size_t(from) * width + ch] : d.history[std::size_t((position + from) & (kHistory - 1)) * inputs + ch], v);
        }
        v = silu(v);
    }
    if (ch < 2 * key_channels) {
        const float part = wave_sum(v * v);
        if (!lane) squares[wave] = part;
        __syncthreads();
        const float* q = squares + (wave & 4);
        v *= rsqrtf(q[0] + q[1] + q[2] + q[3] + d.eps);
        out.rows[std::size_t(t) * 2 * key_channels + ch] = static_cast<_Float16>(v);
    }
    if (ch >= key_channels)
        out.columns[(std::size_t(t / kBlock) * (inputs - key_channels) + ch - key_channels) * kBlock + t % kBlock] = static_cast<_Float16>(v);
}
// One workgroup a head, a wave for 16 rows of the state. A lane holds eight columns of each 16 of its row.
__global__ __launch_bounds__(256) void k_delta_batch(const Delta d, const Convolved in, int M) {
    constexpr int kSteps = kState / 16;
    const int lane = threadIdx.x & 31, line = lane & 15, half = lane >> 4, head = blockIdx.x, key = head % d.key_heads;
    const int row = (threadIdx.x >> 5) * 16 + line, key_channels = d.key_heads * kState, others = d.channels() - key_channels;
    auto* state = reinterpret_cast<uint4*>(d.state + (std::size_t(head) * kState + row) * kState + half * 8);
    Float8 s[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        const uint4 v[2] = {state[i * 4], state[i * 4 + 1]};
        __builtin_memcpy(&s[i], v, 32);
    }
    for (int first = 0; first < M; first += kBlock) {
        const auto* tokens = reinterpret_cast<const uint4*>(in.rows + std::size_t(first + line) * 2 * key_channels) + half;
        const auto* columns = reinterpret_cast<const uint4*>(in.columns + std::size_t(first / kBlock) * others * kBlock);
        uint4 k[kSteps], q[kSteps], back[kSteps], value[2];
#pragma unroll
        for (int i = 0; i < kSteps; ++i) k[i] = tokens[(key_channels + key * kState) / 8 + i * 2];
#pragma unroll
        for (int i = 0; i < kSteps; ++i) q[i] = tokens[key * kState / 8 + i * 2];
#pragma unroll
        for (int i = 0; i < kSteps; ++i) back[i] = columns[(key * kState + i * 16 + line) * 2 + half];
#pragma unroll
        for (int i = 0; i < 2; ++i) value[i] = columns[(key_channels + head * kState + row) * 2 + i];
        float learn[kBlock], keep[kBlock];
#pragma unroll
        for (int t = 0; t < kBlock; ++t) {
            const float2 g = in.gates[std::size_t(first + t) * d.heads + head];
            learn[t] = g.x, keep[t] = g.y;
        }
        // Column t of a product with 16 tokens is in lane t, or in the lanes of a row after the turn.
        Float8 kk = zero8(), kq = zero8(), sk = zero8(), sq = zero8();
#pragma unroll
        for (int i = 0; i < kSteps; ++i) {
            const Half8 ki = __builtin_bit_cast(Half8, k[i]), qi = __builtin_bit_cast(Half8, q[i]), si = __builtin_convertvector(s[i], Half8);
            kk = wmma(ki, ki, kk);
            kq = wmma(ki, qi, kq);
            sk = wmma(ki, si, sk);
            sq = wmma(qi, si, sq);
            hold(ki), hold(qi), hold(si);
        }
        float e[kBlock], y[kBlock], v[kBlock], decay = 1.f;
        {
            const auto both = __builtin_bit_cast(Half8, value[0]), rest = __builtin_bit_cast(Half8, value[1]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = both[i], v[i + 8] = rest[i];
                const float a = sk[i], b = sq[i], other_a = __shfl_xor(a, 16, 32), other_b = __shfl_xor(b, 16, 32);
                e[i] = half ? other_a : a, e[i + 8] = half ? a : other_a;
                y[i] = half ? other_b : b, y[i + 8] = half ? b : other_b;
            }
        }
#pragma unroll
        for (int t = 0; t < kBlock; ++t) {
            decay *= keep[t];
            e[t] = v[t] - decay * e[t];
            y[t] *= decay;
        }
        float after = 1.f, tail[kBlock]; // Decay behind token j up to the end, for the state.
#pragma unroll
        for (int t = kBlock - 1; t >= 0; --t) {
            tail[t] = after;
            after *= keep[t];
        }
#pragma unroll
        for (int j = 0; j < kBlock; ++j) {
            e[j] *= learn[j];
            float g = 1.f;
#pragma unroll
            for (int t = j; t < kBlock; ++t) {
                if (t > j) {
                    g *= keep[t];
                    e[t] = fmaf(-e[j], g * __shfl(kk[j % 8], j / 8 * 16 + t, 32), e[t]);
                }
                y[t] = fmaf(e[j], g * __shfl(kq[j % 8], j / 8 * 16 + t, 32), y[t]);
            }
        }
        Half8 change;
#pragma unroll
        for (int i = 0; i < 8; ++i) change[i] = static_cast<_Float16>(half ? e[i + 8] * tail[i + 8] : e[i] * tail[i]);
#pragma unroll
        for (int i = 0; i < kSteps; ++i) {
            const Half8 b = __builtin_bit_cast(Half8, back[i]);
            s[i] = wmma(b, change, s[i] * decay);
            hold(b);
        }
        hold(change);
        if (!half)
#pragma unroll
            for (int t = 0; t < kBlock; ++t)
                if (first + t < M) in.raw[(std::size_t(first + t) * d.heads + head) * kState + row] = y[t];
    }
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        uint4 v[2];
        __builtin_memcpy(v, &s[i], 32);
        state[i * 4] = v[0], state[i * 4 + 1] = v[1];
    }
}
// One wave a head and token: norm and output gate.
__global__ __launch_bounds__(256) void k_delta_out(const Delta d, const float* __restrict__ raw, const float* __restrict__ qkvz, _Float16* __restrict__ out,
                                                   int M, bool out_tiled) {
    const int lane = threadIdx.x & 31, id = blockIdx.x * 8 + (threadIdx.x >> 5), inputs = d.channels(), width = inputs + d.heads * kState;
    if (id >= M * d.heads) return;
    const int m = id / d.heads, h = id % d.heads;
    const float* g = qkvz + std::size_t(m) * width + inputs + h * kState + lane;
    float v[4], sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = raw[std::size_t(id) * kState + i * 32 + lane] * kStateScale;
        sum = fmaf(v[i], v[i], sum);
    }
    const float scale = rsqrtf(wave_sum(sum) * (1.f / kState) + d.eps);
    const std::size_t k_steps = std::size_t(d.heads) * (kState / 32);
    const std::size_t tile_base = out_tiled ? ((std::size_t(m >> 6) * k_steps + std::size_t(h) * (kState / 32)) * std::size_t(kTileRows * 32)
                                             + std::size_t(m & 63) * 32 + lane) : 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const _Float16 val = static_cast<_Float16>(v[i] * scale * d.norm[i * 32 + lane] * silu(g[i * 32]));
        if (out_tiled) out[tile_base + std::size_t(i) * std::size_t(kTileRows * 32)] = val;
        else out[std::size_t(id) * kState + i * 32 + lane] = val;
    }
}
// Leaves the last rows of a batch in the ring.
__global__ __launch_bounds__(256) void k_history(const Delta d, const float* __restrict__ qkvz, int M, int position) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = max(0, M - kHistory) + blockIdx.y, inputs = d.channels();
    if (i < inputs && t < M) d.history[std::size_t((position + t) & (kHistory - 1)) * inputs + i] = qkvz[std::size_t(t) * (inputs + d.heads * kState) + i];
}

// ---- Full attention ----

// Grid (16 tokens, H heads of one KV head). Every step takes 128 cells. A wave first scores 16 of them, then, once the waves
// have agreed on the maximum of each row, sums up 32 dimensions of the values of all 128. Steps start at multiples of 128
// positions, so that a token's result does not depend on its batch.
template<bool Q8, int H> __global__ __launch_bounds__(256) void k_attention_batch(const Attention a, _Float16* __restrict__ out, int M, bool out_tiled) {
    __shared__ uint4 qs[H][16][32], ps[H][8][32];
    __shared__ float most[H][16][8];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, line = lane & 15, half = lane >> 4;
    const int m0 = blockIdx.x * 16, h0 = blockIdx.y * H, kv = h0 / (a.heads / a.cache.kv_heads);
    const int m = m0 + line, mine = m < M ? a.position + m : -1, last = a.position + min(M, m0 + 16) - 1;
    const std::size_t base = std::size_t(kv) * a.cache.cells;

    Float8 y[H][2];
    float top[H], total[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        y[h][0] = y[h][1] = zero8();
        top[h] = -1e30f, total[h] = 0.f;
        // Lane (half, line) of chunk c has query `line` and the dimensions from 16 * c + 8 * half on.
        const auto* q = reinterpret_cast<const uint4*>(a.q + (std::size_t(m) * a.heads + h0 + h) * kHeadDim);
#pragma unroll
        for (int i = 0; i < 2; ++i) qs[h][wave * 2 + i][lane] = m < M ? q[(wave * 2 + i) * 2 + half] : make_uint4(0, 0, 0, 0);
    }
    KeyPart k[16];
    const auto fetch = [&](int first) __attribute__((always_inline)) {
#pragma unroll
        for (int c = 0; c < 16; ++c) load_key<Q8>(a.cache, base + first + wave * 16 + line, c, half, k[c]);
    };
    fetch(0);
    meet();
    for (int first = 0; first <= last; first += kCellTile) {
        const int cell = first + wave * 16;
        Float8 score[H];
#pragma unroll
        for (int h = 0; h < H; ++h) score[h] = zero8();
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const Half8 key = key_values<Q8>(k[c]);
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const Half8 query = load8(&qs[h][c][lane]);
                score[h] = wmma(key, query, score[h]);
                hold(query);
            }
            hold(key);
        }
        const bool open = cell + 15 <= a.position + m0 && m0 + 16 <= M;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            score[h] *= kKeyScale;
            if (!open)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (cell + half * 8 + i > mine) score[h][i] = -1e30f;
            float best = score[h][0];
#pragma unroll
            for (int i = 1; i < 8; ++i) best = fmaxf(best, score[h][i]);
            best = fmaxf(best, __shfl_xor(best, 16, 32));
            if (!half) most[h][line][wave] = best;
        }
        // The values of all cells, 32 dimensions a wave.
        uint4 v[8][2];
        Half8 scales[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::size_t row = base + first + i * 16 + half * 8;
            v[i][0] = load_value<Q8>(a.cache, row, wave * 32 + line);
            v[i][1] = load_value<Q8>(a.cache, row, wave * 32 + 16 + line);
            scales[i] = value_scales<Q8>(a.cache, row, wave);
        }
        meet();
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float best = top[h];
#pragma unroll
            for (int i = 0; i < 8; ++i) best = fmaxf(best, most[h][line][i]);
            if (__ballot(best > top[h])) {
                const float keep = __expf(top[h] - best);
                y[h][0] *= keep, y[h][1] *= keep, total[h] *= keep;
                top[h] = best;
            }
            Half8 p;
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = score[h][i] > -1e29f ? __expf(score[h][i] - best) : 0.f;
                p[i] = static_cast<_Float16>(e);
                sum += e;
            }
            total[h] += sum + __shfl_xor(sum, 16, 32);
            store8(&ps[h][wave][lane], p);
        }
        meet();
        if (first + kCellTile <= last) fetch(first + kCellTile);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (first + i * 16 > last) break;
            const Half8 value[2] = {value_values<Q8>(v[i][0], scales[i]), value_values<Q8>(v[i][1], scales[i])};
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const Half8 p = load8(&ps[h][i][lane]);
                y[h][0] = wmma(value[0], p, y[h][0]);
                y[h][1] = wmma(value[1], p, y[h][1]);
                hold(p);
            }
            hold(value[0]), hold(value[1]);
        }
    }
    meet();
#pragma unroll
    for (int h = 0; h < H; ++h)
        if (!half) most[h][line][wave] = total[h];
    meet();
    if (m >= M) return;
#pragma unroll
    for (int h = 0; h < H; ++h) {
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += most[h][line][i];
        const float inverse = 1.f / sum;
        const std::size_t head = std::size_t(m) * a.heads + h0 + h;
        const std::size_t k_steps = std::size_t(a.heads) * (kHeadDim / 32);
        const std::size_t tile_head = out_tiled ? ((std::size_t(m >> 6) * k_steps + std::size_t(h0 + h) * (kHeadDim / 32) + std::size_t(wave))
                                                 * std::size_t(kTileRows * 32) + std::size_t(m & 63) * 32) : 0;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int at = wave * 32 + c * 16 + half * 8;
            const auto* g = reinterpret_cast<const float4*>(a.qg + (head * 2 + 1) * kHeadDim + at);
            const float4 g0 = g[0], g1 = g[1];
            const float gate[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            Half8 o;
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = static_cast<_Float16>(y[h][c][i] * inverse * sigmoid(gate[i]));
            if (out_tiled) store8(out + tile_head + c * 16 + half * 8, o);
            else store8(out + head * kHeadDim + at, o);
        }
    }
}

// ---- Router and experts ----

// Logits as exact as FP32 products give them: each side is a sum of two FP16 numbers, and of the four products only that of
// the two small ones is left out. 64 tokens x 128 rows of the router per workgroup.
constexpr int kRouterRows = 128;
__global__ __launch_bounds__(256) void k_router_batch(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ logits, int M, int E, int rows) {
    __shared__ uint4 xs[2][kTileRows][4], ws[2][kRouterRows][4]; // [large, small part][row][eight columns]
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, line = lane & 15, half = lane >> 4;
    const int m0 = blockIdx.x * kTileRows, n0 = blockIdx.y * kRouterRows;
    const int in = (wave & 1) * 32, out = (wave >> 1) * 32; // Of the wave: 32 tokens, 32 rows of the router.
    const auto put = [&](uint4 (*to)[4], uint4 (*rest)[4], const float* from, float lift, int row, int eighth) __attribute__((always_inline)) {
        Half8 a = splat(0.f), b = splat(0.f);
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
    for (int i = 0; i < 4; ++i) acc[i / 2][i % 2] = zero8();
    for (int c0 = 0; c0 < E; c0 += 32) {
        const int eighth = t & 3, row = t >> 2, at = c0 + eighth * 8;
        put(xs[0], xs[1], m0 + row < M ? x + std::size_t(m0 + row) * E + at : nullptr, 1.f, row, eighth);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = row + i * 64;
            put(ws[0], ws[1], n0 + r < rows ? w + std::size_t(n0 + r) * E + at : nullptr, kLift, r, eighth);
        }
        __syncthreads();
        Half8 a[2][2][2], b[2][2][2]; // [part][16 rows][16 columns]
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int part = i >> 2, tile = i >> 1 & 1, k = i & 1, c = (2 * k + half) ^ (line & 3);
            a[part][tile][k] = __builtin_bit_cast(Half8, xs[part][in + tile * 16 + line][c]);
            b[part][tile][k] = __builtin_bit_cast(Half8, ws[part][out + tile * 16 + line][c]);
        }
        if (n0 + out < rows)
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
            const int m = m0 + in + (i >> 1) * 16 + half * 8 + l, n = n0 + out + (i & 1) * 16 + line;
            if (m < M && n < rows) logits[std::size_t(m) * rows + n] = acc[i >> 1][i & 1][l] * (1.f / kLift);
        }
}
__global__ __launch_bounds__(256) void k_topk_batch(const float* __restrict__ logits, std::int32_t* __restrict__ ids, float* __restrict__ weights, int M,
                                                    int experts, int top) {
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= M) return;
    const float* row = logits + std::size_t(m) * (experts + 1);
    int id;
    float weight;
    choose(row, experts, top, id, weight);
    if (lane < top) ids[m * top + lane] = id, weights[m * (top + 1) + lane] = weight;
    else if (lane == top) weights[m * (top + 1) + top] = sigmoid(row[experts]);
}

// One workgroup lists the routes of each expert, in any order: what a row gives does not depend on its tile.
__global__ __launch_bounds__(1024) void k_route_build(const std::int32_t* __restrict__ ids, int total, int experts, std::int32_t* __restrict__ perm,
                                                      RouteTile* __restrict__ tiles, std::int32_t* __restrict__ n_tiles, std::int32_t* __restrict__ counts) {
    __shared__ int count[kMaxExperts], offset[kMaxExperts];
    const int t = threadIdx.x;
    if (t < kMaxExperts) count[t] = 0;
    __syncthreads();
    for (int r = t; r < total; r += 1024) atomicAdd(&count[ids[r]], 1);
    __syncthreads();
    if (!t) {
        int sum = 0, used = 0;
        for (int e = 0; e < experts; ++e) {
            offset[e] = sum;
            for (int r = 0; r < count[e]; r += kTileRows) tiles[used++] = {e, sum + r, min(kTileRows, count[e] - r), 0};
            sum += count[e];
        }
        *n_tiles = used;
    }
    if (counts && t < experts) {
        counts[t] = count[t];
        __threadfence_system(); // For the host.
    }
    __syncthreads();
    for (int r = t; r < total; r += 1024) perm[atomicAdd(&offset[ids[r]], 1)] = r;
}

__global__ __launch_bounds__(256) void k_expert_sum(const _Float16* __restrict__ rows, const _Float16* __restrict__ shared, const float* __restrict__ weights,
                                                    float* __restrict__ y, int E, int top) {
    const std::size_t m = blockIdx.x;
    float w[kMaxTop + 1];
#pragma unroll
    for (int k = 0; k <= kMaxTop; ++k) w[k] = k <= top ? weights[m * (top + 1) + k] : 0.f;
    for (int i = threadIdx.x * 4; i < E; i += 1024) {
        float sum[4] = {};
        for (int k = 0; k <= top; ++k) {
            const uint2 v = *reinterpret_cast<const uint2*>((k < top ? rows + (m * top + k) * E : shared + m * E) + i);
            const auto h = __builtin_bit_cast(__attribute__((ext_vector_type(4))) _Float16, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) sum[j] = fmaf(w[k], float(h[j]), sum[j]);
        }
        *reinterpret_cast<float4*>(y + m * E + i) = make_float4(sum[0], sum[1], sum[2], sum[3]);
    }
}

GemmArgs expert_args(const ExpertBatch& b, const _Float16* x, _Float16* y, QType type, int cols) {
    GemmArgs a{};
    a.expert = b;
    a.x = x;
    a.y = y;
    a.cols = cols;
    a.row = rdna4::kernels::row_bytes(type, cols);
    return a;
}
} // namespace

bool fp8_runs(const Fp8Room& room, QType type, int M, int cols) {
    return fp8_format(type) && room.data && (reinterpret_cast<std::uintptr_t>(room.data) & 15u) == 0 && M > 16 && cols % 256 == 0 &&
           fp8_bytes(M, cols) <= room.bytes;
}
void launch_add_norm(hipStream_t s, float* x, const float* y, const float* gamma, _Float16* n, float* n32, int M, int E, float eps,
                     bool n_tiled) {
    k_add_norm<<<M, 256, 0, s>>>(x, y, gamma, n, n32, E, eps, n_tiled && (E % 32 == 0));
    launched("norm");
}
void launch_gemm(hipStream_t s, const GemmPart* parts, int count, const _Float16* x, int M, int cols, float scale,
                 bool x_tiled, bool swizzle, Fp8Room fp8) {
    const Fp8Tile* x8 = nullptr;
    bool tried = false;
    for (int first = 0, next; first < count; first = next) { // Parts of one format share a launch.
        GemmArgs a{};
        int all = 0;
        for (next = first; next < count && parts[next].m.type == parts[first].m.type; ++next) {
            auto& part = a.part[next - first] = parts[next];
            if (!part.stride) part.stride = part.m.rows;
            a.end[next - first] = all += groups(part.m.rows, 128);
        }
        a.M = M, a.cols = cols, a.x_tiled = x_tiled && (cols % 32 == 0), a.swizzle = swizzle, a.scale = scale, a.x = x;
        const QType type = parts[first].m.type;
        a.row = rdna4::kernels::row_bytes(type, cols);
        if (fp8_format(type) && !tried) x8 = fp8_input(s, fp8, x, M, cols, a.x_tiled), tried = true;
        if (fp8_format(type) && x8) {
            launch_fp8<false>(s, type, dim3(all, groups(M, 128)), a, x8);
            continue;
        }
        const dim3 g = swizzle ? dim3(all, groups(M, kTileRows)) : dim3(groups(M, kTileRows), all);
        launch_products<Mode::Dense>(s, type, g, a);
    }
}
void launch_swiglu_batch(hipStream_t s, const Matrix& gate, const Matrix& up, const _Float16* x, _Float16* y, float* scratch, int M, int cols,
                         bool x_tiled, bool y_tiled, bool swizzle, Fp8Room fp8) {
    if (gate.type != up.type) {
        const GemmPart parts[2] = {{gate, scratch, 2 * gate.rows}, {up, scratch + gate.rows, 2 * gate.rows}};
        launch_gemm(s, parts, 2, x, M, cols, 1.f, x_tiled, swizzle, fp8);
        k_join<<<int((std::size_t(M) * gate.rows + 255) / 256), 256, 0, s>>>(scratch, y, M, gate.rows);
        launched("feed-forward block");
        return;
    }
    GemmArgs a{};
    a.part[0] = {gate, y, gate.rows, true};
    a.part[1] = {up};
    a.M = M, a.cols = cols, a.x_tiled = x_tiled && (cols % 32 == 0), a.y_tiled = y_tiled && (gate.rows % 32 == 0), a.swizzle = swizzle, a.x = x;
    a.row = rdna4::kernels::row_bytes(gate.type, cols);
    if (fp8_format(gate.type))
        if (const Fp8Tile* x8 = fp8_input(s, fp8, x, M, cols, a.x_tiled)) {
            launch_fp8<true>(s, gate.type, dim3(groups(gate.rows, 64), groups(M, 128)), a, x8);
            return;
        }
    const int mt = groups(M, kTileRows), nt = groups(gate.rows, 64);
    const dim3 g = swizzle ? dim3(nt, mt) : dim3(mt, nt);
    launch_products<Mode::GateUp>(s, gate.type, g, a);
}

std::size_t delta_scratch(int heads, int key_heads, int M) {
    const std::size_t padded = std::size_t(groups(M, kBlock)) * kBlock, keys = std::size_t(key_heads) * kState, values = std::size_t(heads) * kState;
    return padded * ((2 * keys + keys + values) * sizeof(_Float16) + heads * sizeof(float2) + values * sizeof(float));
}
void launch_delta_batch(hipStream_t s, const Delta& d, const float* qkvz, const float* ab, void* scratch, _Float16* out, int M, int position,
                        bool out_tiled) {
    const int padded = groups(M, kBlock) * kBlock, keys = d.key_heads * kState, values = d.heads * kState, inputs = d.channels();
    Convolved c;
    c.raw = static_cast<float*>(scratch);
    c.gates = reinterpret_cast<float2*>(c.raw + std::size_t(padded) * values);
    c.rows = reinterpret_cast<_Float16*>(c.gates + std::size_t(padded) * d.heads);
    c.columns = c.rows + std::size_t(padded) * 2 * keys;
    k_delta_gates<<<groups(padded * d.heads, 256), 256, 0, s>>>(d, ab, c.gates, M, padded);
    k_convolve<<<dim3(inputs / 256, padded), 256, 0, s>>>(d, qkvz, c, M, position);
    k_delta_batch<<<d.heads, 256, 0, s>>>(d, c, M);
    k_delta_out<<<groups(M * d.heads, 8), 256, 0, s>>>(d, c.raw, qkvz, out, M, out_tiled);
    k_history<<<dim3(inputs / 256, std::min(M, kHistory)), 256, 0, s>>>(d, qkvz, M, position);
    launched("linear attention");
}
void launch_attention_batch(hipStream_t s, const Attention& a, _Float16* out, int M, bool out_tiled) {
    const int share = a.heads / a.cache.kv_heads, H = share % 4 == 0 ? 4 : share % 2 == 0 ? 2 : 1;
    const dim3 grid(groups(M, 16), a.heads / H);
    const auto run = [&]<int N>(std::integral_constant<int, N>) {
        if (a.cache.q8) k_attention_batch<true, N><<<grid, 256, 0, s>>>(a, out, M, out_tiled);
        else k_attention_batch<false, N><<<grid, 256, 0, s>>>(a, out, M, out_tiled);
    };
    if (H == 4) run(std::integral_constant<int, 4>{});
    else if (H == 2) run(std::integral_constant<int, 2>{});
    else run(std::integral_constant<int, 1>{});
    launched("attention");
}
void launch_router_batch(hipStream_t s, const float* w, const float* x, float* logits, int M, int E, int rows) {
    k_router_batch<<<dim3(groups(M, kTileRows), groups(rows, kRouterRows)), 256, 0, s>>>(w, x, logits, M, E, rows);
    launched("router");
}
void launch_topk_batch(hipStream_t s, const float* logits, std::int32_t* ids, float* weights, int M, int experts, int top) {
    k_topk_batch<<<groups(M, 8), 256, 0, s>>>(logits, ids, weights, M, experts, top);
    launched("router");
}
void launch_route_build(hipStream_t s, const std::int32_t* ids, int routes, int experts, std::int32_t* perm, RouteTile* tiles, std::int32_t* n_tiles,
                        std::int32_t* counts) {
    k_route_build<<<1, 1024, 0, s>>>(ids, routes, experts, perm, tiles, n_tiles, counts);
    launched("router");
}
void launch_expert_batch_up(hipStream_t s, const ExpertBatch& b, const _Float16* x, _Float16* hidden) {
    const auto& e = b.experts;
    if (e.gate_type != e.up_type) throw std::invalid_argument("qwen35: gate and up projection of the experts differ in format");
    launch_products<Mode::ExpertUp>(s, e.gate_type, dim3(groups(e.ff, 64), b.max_tiles), expert_args(b, x, hidden, e.gate_type, b.E));
}
void launch_expert_batch_down(hipStream_t s, const ExpertBatch& b, const _Float16* hidden, _Float16* rows) {
    const auto& e = b.experts;
    launch_products<Mode::ExpertDown>(s, e.down_type, dim3(groups(b.E, 128), b.max_tiles), expert_args(b, hidden, rows, e.down_type, e.ff));
}
void launch_expert_sum(hipStream_t s, const _Float16* rows, const _Float16* shared, const float* weights, float* y, int M, int E, int top) {
    k_expert_sum<<<M, 256, 0, s>>>(rows, shared, weights, y, E, top);
    launched("experts");
}

} // namespace q35::gpu
