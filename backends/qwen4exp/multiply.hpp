#pragma once
// Products of FP16 rows with rows of weights in any format, on the matrix units. Included by the kernel files only.
#include "formats.hpp"
#include "prefill.hpp"

namespace qx {
namespace {
// 64 weights of a row as FP16 values, eight at a time. run(slice, r) is the place of the r-th 16 of them in the row.
constexpr int kEighths = kSlice / 8;
struct Straight {
    __device__ static int run(int slice, int r) { return slice * kSlice + r * 16; }
};
template <typename Format>
struct BlockRows {
    const uint8_t* w;
    size_t row_bytes;
    const Codes<Format>* codes;
    __device__ void skip(int) {}
    __device__ static int run(int slice, int r) {
        constexpr int each = 4 / Format::kParts;
        return Format::block(slice, r / each) * 32 + Format::word(slice, r / each) * 4 + r % each * 16;
    }
    __device__ __forceinline__ void operator()(int row, int slice, Half8v (&to)[kEighths]) const {
        constexpr int count = kSlice / Format::kParts;
        Slice<Format::kParts> s;
        if constexpr (Coded<Format>) read_slice<Format>(w + size_t(row) * row_bytes, slice, s, *codes);
        else Format::read(w + size_t(row) * row_bytes, slice, s);
#pragma unroll
        for (int p = 0; p < Format::kParts; ++p) {
            int8_t q[count];
            __builtin_memcpy(q, s.q[p], count);
            const _Float16 d = _Float16(s.scale[p]), least = _Float16(Format::kOffset ? s.offset[p] : 0.0f);
#pragma unroll
            for (int i = 0; i < count; ++i) to[(p * count + i) / 8][i % 8] = _Float16(q[i]);
#pragma unroll
            for (int i = 0; i < count / 8; ++i) {
                auto& v = to[p * count / 8 + i];
                v = Format::kOffset ? v * d + least : v * d;
            }
        }
    }
};

// Products of kTileRows rows of x with 128 rows of w. Each of the eight waves holds InTiles x OutTiles tiles of 16 x 16 sums.
template <int InTiles, int OutTiles>
struct Sums {
    static constexpr int kWaves = kTileRows / 16 / InTiles; // Waves with the same rows of w.
    static_assert(InTiles * OutTiles == 4);
    Float8v v[InTiles][OutTiles];
    __device__ static int first_in() { return int(threadIdx.x >> 5) % kWaves * InTiles * 16; }
    __device__ static int first_out() { return int(threadIdx.x >> 5) / kWaves * OutTiles * 16; }
};
constexpr int kColumns = 128;
// Rows of 64 FP16 values in the LDS. Neighbouring rows start in different banks, so the 16 rows of a tile load at once.
template <int Rows>
struct Shared {
    uint4 v[Rows][kEighths];
    __device__ __forceinline__ void put(int row, int eighth, const uint4& x) { v[row][eighth ^ (row & (kEighths - 1))] = x; }
    __device__ __forceinline__ Half8v get(int row, int eighth) const { return __builtin_bit_cast(Half8v, v[row][eighth ^ (row & (kEighths - 1))]); }
};
using Inputs = Shared<kTileRows>;
using Columns = Shared<kColumns>;
// 16 values of a row of the input, as FP16.
__device__ __forceinline__ void load_run(const uint16_t* from, uint4* to) { __builtin_memcpy(to, reinterpret_cast<const uint4*>(from), 32); }
__device__ __forceinline__ void load_run(const float* from, uint4* to) {
    float v[16];
    __builtin_memcpy(v, reinterpret_cast<const float4*>(from), 64);
    _Float16 h[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) h[i] = _Float16(v[i]);
    __builtin_memcpy(to, h, 32);
}
// A row of activation blocks.
struct ActRow {
    const Act* x;
    int at = 0; // A multiple of 16.
    __device__ __forceinline__ ActRow operator+(int more) const { return {x, at + more}; }
};
__device__ __forceinline__ void load_run(const ActRow& from, uint4* to) {
    const Act& a = from.x[from.at / 32];
    int8_t q[16];
    __builtin_memcpy(q, reinterpret_cast<const uint4*>(a.qs) + (from.at / 16 & 1), 16);
    _Float16 h[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) h[i] = _Float16(a.d * float(q[i]));
    __builtin_memcpy(to, h, 32);
}
template <int InTiles = 2, typename Weights, typename Input, typename RowOf>
__device__ __forceinline__ Sums<InTiles, 4 / InTiles> multiply(const Weights& weights, const Input& input, const RowOf& row_of, int k, int rows, int columns, Inputs& x, Columns& w) {
    const int t = threadIdx.x, lane = t & 31, line = lane & 15, part = lane >> 4;
    constexpr int OutTiles = 4 / InTiles;
    Sums<InTiles, OutTiles> sum;
    const int m0 = sum.first_in(), n0 = sum.first_out();
    for (auto& a : sum.v)
        for (auto& b : a) b = Float8v(0.0f);
    for (int slice = 0; slice < k / kSlice; ++slice) {
        if (t < kColumns) {
            Half8v v[kEighths] = {};
            if (t < columns) weights(row_of(t), slice, v);
#pragma unroll
            for (int i = 0; i < kEighths; ++i) w.put(t, i, __builtin_bit_cast(uint4, v[i]));
        } else {
            const int m = (t - kColumns) >> 1, half = t & 1;
            uint4 v[4] = {};
            if (m < rows)
                for (int r = 0; r < 2; ++r) load_run(input(m) + Weights::run(slice, 2 * half + r), v + 2 * r);
#pragma unroll
            for (int i = 0; i < 4; ++i) x.put(m, 4 * half + i, v[i]);
        }
        __syncthreads();
        Half8v a[4][InTiles], b[4][OutTiles];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            for (int i = 0; i < InTiles; ++i) a[s][i] = x.get(m0 + i * 16 + line, s * 2 + part);
            for (int j = 0; j < OutTiles; ++j) b[s][j] = w.get(n0 + j * 16 + line, s * 2 + part);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s)
            for (int i = 0; i < InTiles; ++i)
                for (int j = 0; j < OutTiles; ++j) sum.v[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[s][i], b[s][j], sum.v[i][j]);
        __syncthreads();
    }
    return sum;
}
// Calls f(m, n, value) for every sum this lane holds.
template <typename F>
__device__ __forceinline__ void each_sum(const Sums<2, 2>& sum, F&& f) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            for (int l = 0; l < 8; ++l)
                f(sum.first_in() + i * 16 + (lane >> 4) * 8 + l, sum.first_out() + j * 16 + (lane & 15), sum.v[i][j][l]);
}
} // namespace
} // namespace qx
