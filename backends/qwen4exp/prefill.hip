#include "prefill.hpp"

#include "device.hpp"
#include "formats.hpp"


#include <stdexcept>
#include <string>

namespace qx {
namespace {
using namespace rdna4::kernels::slices;

// 64 weights of a row as FP16 values, eight at a time. run(slice, r) is the place of the r-th 16 of them in the row.
constexpr int kEighths = kSlice / 8;
struct Straight {
    __device__ static int run(int slice, int r) { return slice * kSlice + r * 16; }
};
struct Int8Rows : Straight {
    Mat8 w;
    int k, width; // Values used of a row, values between rows
    __device__ void skip(int values) { w.q += values, w.d += values / 32; }
    __device__ __forceinline__ void operator()(int row, int slice, Half8v (&to)[kEighths]) const {
        int8_t q[64];
        __builtin_memcpy(q, reinterpret_cast<const uint4*>(w.q + size_t(row) * width) + 4 * slice, 64);
        _Float16 d[2];
        __builtin_memcpy(d, reinterpret_cast<const uint32_t*>(w.d + size_t(row) * (width / 32)) + slice, 4);
#pragma unroll
        for (int i = 0; i < 64; ++i) to[i / 8][i % 8] = _Float16(q[i]);
#pragma unroll
        for (int i = 0; i < kEighths; ++i) to[i] *= d[i / 4];
    }
};
struct Int8Columns : Straight { // Mat8::columns
    Mat8 w;
    int k;
    __device__ __forceinline__ void operator()(int row, int slice, Half8v (&to)[kEighths]) const {
        int8_t q[64];
        __builtin_memcpy(q, reinterpret_cast<const uint4*>(w.q + size_t(row) * k) + 4 * slice, 64);
        Half8v d[kEighths];
        __builtin_memcpy(d, reinterpret_cast<const uint4*>(w.d + size_t(row / 32) * k) + 8 * slice, 128);
#pragma unroll
        for (int i = 0; i < 64; ++i) to[i / 8][i % 8] = _Float16(q[i]);
#pragma unroll
        for (int i = 0; i < kEighths; ++i) to[i] *= d[i];
    }
};
struct HalfRows : Straight {
    const uint16_t* w;
    int k;
    __device__ void skip(int values) { w += values; }
    __device__ __forceinline__ void operator()(int row, int slice, Half8v (&to)[kEighths]) const {
        __builtin_memcpy(to, reinterpret_cast<const uint4*>(w + size_t(row) * k) + 8 * slice, 128);
    }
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
                for (int r = 0; r < 2; ++r) __builtin_memcpy(v + 2 * r, reinterpret_cast<const uint4*>(input(m) + Weights::run(slice, 2 * half + r)), 32);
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

template <typename Weights>
__global__ __launch_bounds__(256) void k_gemm(Weights weights, int n, const uint16_t* __restrict__ x, float* __restrict__ y, int stride, int M, int k, int width, bool turned) {
    __shared__ Inputs xs;
    __shared__ Columns ws;
    // Workgroups that share the larger operand run together, so it is read from the L2 cache. A product with few rows on both
    // sides goes in parts of its width: part z has its own sums.
    const int from = blockIdx.z * k;
    weights.skip(from);
    y += size_t(blockIdx.z) * M * n;
    const int m0 = (turned ? blockIdx.y : blockIdx.x) * kTileRows, n0 = (turned ? blockIdx.x : blockIdx.y) * kColumns, columns = min(kColumns, n - n0);
    const auto sum = multiply(weights, [&](int m) { return x + size_t(m0 + m) * width + from; }, [&](int c) { return n0 + c; }, k, min(kTileRows, M - m0),
                              columns, xs, ws);
    each_sum(sum, [&](int m, int c, float v) {
        if (m0 + m < M && c < columns) y[size_t(m0 + m) * stride + n0 + c] = v;
    });
}

// spread [M][4 parts][4]: products of a stream of n with its part of the four inject rows. Their sums say how much of a block
// goes into each stream.
__global__ __launch_bounds__(256) void k_wide_mix_in(float* __restrict__ x, const float* __restrict__ b, const float* __restrict__ gamma, Mat8 inject,
                                                   float* __restrict__ spread, float* __restrict__ next_spread, uint16_t* __restrict__ n, int E, float eps) {
    __shared__ float lds[8];
    const int m = blockIdx.x / kStreams, c = blockIdx.x % kStreams;
    const size_t at = (size_t(m) * kStreams + c) * E;
    float sum = 0, w = 0, to[kStreams] = {};
    if (b) {
        for (int p = 0; p < kStreams; ++p) w += spread[(size_t(m) * kStreams + p) * kStreams + c];
        w = 2.0f * sigmoid(0.25f * w);
    }
    for (int i = threadIdx.x; i < E; i += 256) {
        float v = x[at + i];
        if (b) x[at + i] = v = fmaf(w, b[size_t(m) * E + i], v);
        sum = fmaf(v, v, sum);
    }
    const float scale = 1.0f / sqrtf(group_sum(sum, lds) / float(E) + eps);
    for (int i = threadIdx.x; i < E; i += 256) {
        const float v = x[at + i] * scale * gamma[c * E + i];
        put(n, at + i, v);
        if (inject.q)
            for (int r = 0; r < kStreams; ++r) {
                const size_t place = size_t(r) * kStreams * E + c * E + i;
                to[r] = fmaf(v * float(inject.q[place]), get(inject.d, place / 32), to[r]);
            }
    }
    if (!inject.q) return;
    for (int r = 0; r < kStreams; ++r) {
        const float v = group_sum(to[r], lds);
        if (!threadIdx.x) next_spread[size_t(blockIdx.x) * kStreams + r] = v;
    }
}
__global__ void k_wide_low(const float* __restrict__ low, int low_rank, uint16_t* __restrict__ to, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t part = size_t(M) * low_rank;
    if (i < part) put(to, i, silu(0.25f * (low[i] + low[part + i] + low[2 * part + i] + low[3 * part + i])));
}
// h = mean over the streams of n * sigmoid(up . low). A wave has 16 outputs of all four streams.
template <typename Rows>
__global__ __launch_bounds__(256) void k_wide_mix_out(Rows up, const uint16_t* __restrict__ low, const uint16_t* __restrict__ n, uint16_t* __restrict__ h,
                                                    int M, int low_rank, int E) {
    __shared__ Inputs xs;
    __shared__ Columns ws;
    const int m0 = blockIdx.y * kTileRows, first = blockIdx.x * 32, rows = min(kTileRows, M - m0);
    const auto row_of = [&](int c) { return (c >> 4 & 3) * E + first + (c >> 6) * 16 + (c & 15); };
    const auto sum = multiply<1>(up, [&](int m) { return low + size_t(m0 + m) * low_rank; }, row_of, low_rank, rows, kColumns, xs, ws);
    const int lane = threadIdx.x & 31, i = first + sum.first_out() / 4 + (lane & 15);
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int m = sum.first_in() + (lane >> 4) * 8 + l;
        if (m >= rows) continue;
        float mean = 0;
        for (int c = 0; c < kStreams; ++c) mean = fmaf(get(n, (size_t(m0 + m) * kStreams + c) * E + i), sigmoid(sum.v[0][c][l]), mean);
        put(h, size_t(m0 + m) * E + i, 0.25f * mean);
    }
}

// Tokens go through the recurrent update in blocks of kBlock. Inside a block the state S before it is enough: with unit keys
// k, values v and the products g(j, t) of the decays behind token j up to t,
//   d_t = learn_t (v_t - g(-1, t) S k_t - sum_{j < t} g(j, t) d_j (k_j . k_t))
//   y_t = g(-1, t) S q_t + sum_{j <= t} g(j, t) d_j (k_j . q_t)
//   S  <- g(-1, last) S + sum_j g(j, last) d_j k_j^T
// so all large products are matrix products.
constexpr int kBlock = 16;
struct Convolved {
    __half* rows;    // [M][queries, keys]
    __half* columns; // [M / kBlock][keys, values][kBlock]
    float2* gates;   // [M][heads] learning rate and decay
};
// Tokens that only fill up the last block change nothing.
__global__ void k_wide_gates(Linear l, const float* __restrict__ gates, float2* __restrict__ to, int M, int padded, int heads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = i / heads, head = i % heads;
    if (t >= padded) return;
    float2 g = make_float2(0, 1);
    if (t < M) {
        const float a = gates[size_t(t) * 2 * heads + heads + head] + l.shift[head];
        g = make_float2(sigmoid(gates[size_t(t) * 2 * heads + head]), expf((a > 0 ? a + log1pf(expf(-a)) : log1pf(expf(a))) * l.rate[head]));
    }
    to[i] = g;
}
// Convolved channels of a token, keys and queries scaled to length one: one workgroup for two groups of 128 channels.
// Tokens that only fill up the last block are zero.
__global__ __launch_bounds__(256) void k_wide_convolve(Linear l, const Step* __restrict__ step, const float* __restrict__ qkvz, Convolved out,
                                                     int M, int width, int inputs, int key_channels, float eps) {
    __shared__ float squares[8];
    const int t = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, ch = blockIdx.x * 256 + threadIdx.x, pos = step->pos;
    float v = 0;
    if (t < M) {
        float taps[4];
        __builtin_memcpy(taps, reinterpret_cast<const float4*>(l.conv) + ch, sizeof(taps));
        for (int j = 0; j < 4; ++j) {
            const int from = t - 3 + j;
            if (pos + from >= 0) v = fmaf(taps[j], from >= 0 ? qkvz[size_t(from) * width + ch] : l.ring_in[size_t((pos + from) & (kRing - 1)) * inputs + ch], v);
        }
        v = silu(v);
    }
    if (ch < 2 * key_channels) {
        const float part = wave_sum(v * v);
        if (!lane) squares[wave] = part;
        __syncthreads();
        const float* q = squares + (wave & 4);
        v *= 1.0f / sqrtf(q[0] + q[1] + q[2] + q[3] + eps);
        out.rows[size_t(t) * 2 * key_channels + ch] = __float2half(v);
    }
    if (ch >= key_channels) out.columns[(size_t(t / kBlock) * (inputs - key_channels) + ch - key_channels) * kBlock + t % kBlock] = __float2half(v);
}
// The same for a block of kBlock tokens a workgroup: the inputs are read once, and a channel's kBlock values of the columns
// leave in one 32-byte store instead of kBlock stores 32 bytes apart. Same values bit for bit.
__global__ __launch_bounds__(256) void k_wide_convolve_block(Linear l, const Step* __restrict__ step, const float* __restrict__ qkvz, Convolved out,
                                                           int M, int width, int inputs, int key_channels, float eps) {
    __shared__ float squares[kBlock][8];
    const int first = blockIdx.y * kBlock, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, ch = blockIdx.x * 256 + threadIdx.x, pos = step->pos;
    float taps[4];
    __builtin_memcpy(taps, reinterpret_cast<const float4*>(l.conv) + ch, sizeof(taps));
    float in[kBlock + 3]; // Token first - 3 + i
#pragma unroll
    for (int i = 0; i < kBlock + 3; ++i) {
        const int from = first - 3 + i;
        in[i] = from >= M || pos + from < 0 ? 0.0f : from >= 0 ? qkvz[size_t(from) * width + ch] : l.ring_in[size_t((pos + from) & (kRing - 1)) * inputs + ch];
    }
    float v[kBlock];
#pragma unroll
    for (int t = 0; t < kBlock; ++t) {
        float sum = 0;
        if (first + t < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (pos + first + t - 3 + j >= 0) sum = fmaf(taps[j], in[t + j], sum);
            sum = silu(sum);
        }
        v[t] = sum;
    }
    if (ch < 2 * key_channels) {
#pragma unroll
        for (int t = 0; t < kBlock; ++t) {
            const float part = wave_sum(v[t] * v[t]);
            if (!lane) squares[t][wave] = part;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < kBlock; ++t) {
            const float* q = squares[t] + (wave & 4);
            v[t] *= 1.0f / sqrtf(q[0] + q[1] + q[2] + q[3] + eps);
            out.rows[size_t(first + t) * 2 * key_channels + ch] = __float2half(v[t]);
        }
    }
    if (ch >= key_channels) {
        __half h[kBlock];
#pragma unroll
        for (int t = 0; t < kBlock; ++t) h[t] = __float2half(v[t]);
        uint4 both[2];
        __builtin_memcpy(both, h, sizeof(both));
        auto* to = reinterpret_cast<uint4*>(out.columns + (size_t(first / kBlock) * (inputs - key_channels) + ch - key_channels) * kBlock);
        to[0] = both[0], to[1] = both[1];
    }
}
__device__ __forceinline__ Float8v dot16(const Half8v& a, const Half8v& b, const Float8v& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
// A wave for 16 rows of the state of a head. A lane holds eight columns of each 16 of its row. The rows do not depend on each
// other, so the waves of a head need not share a workgroup.
__device__ __forceinline__ void state_rows(const Linear& l, const Convolved& in, float* __restrict__ out, int M, int heads, int key_heads, int inputs,
                                           int head, int wave) {
    constexpr int kSteps = kState / 16;
    const int lane = threadIdx.x & 31, line = lane & 15, half = lane >> 4, key = head % key_heads;
    const int row = wave * 16 + line, key_channels = key_heads * kState;
    auto* state = reinterpret_cast<uint4*>(l.state + (size_t(head) * kState + row) * kState + half * 8);
    Float8v s[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        uint4 v[2] = {state[i * 4], state[i * 4 + 1]};
        __builtin_memcpy(&s[i], v, 32);
    }
    for (int first = 0; first < M; first += kBlock) {
        const auto* tokens = reinterpret_cast<const uint4*>(in.rows + size_t(first + line) * 2 * key_channels) + half;
        const auto* columns = in.columns + size_t(first / kBlock) * (inputs - key_channels) * kBlock;
        uint4 k[kSteps], q[kSteps], back[kSteps], value[2];
#pragma unroll
        for (int i = 0; i < kSteps; ++i) k[i] = tokens[(key_channels + key * kState) / 8 + i * 2];
#pragma unroll
        for (int i = 0; i < kSteps; ++i) q[i] = tokens[key * kState / 8 + i * 2];
#pragma unroll
        for (int i = 0; i < kSteps; ++i) back[i] = reinterpret_cast<const uint4*>(columns)[(key * kState + i * 16 + line) * 2 + half];
#pragma unroll
        for (int i = 0; i < 2; ++i) value[i] = reinterpret_cast<const uint4*>(columns)[(key_channels + head * kState + row) * 2 + i];
        float learn[kBlock], keep[kBlock];
#pragma unroll
        for (int t = 0; t < kBlock; ++t) {
            const float2 g = in.gates[size_t(first + t) * heads + head];
            learn[t] = g.x, keep[t] = g.y;
        }
        // Column t of a product with 16 tokens is in lane t, or in the lanes of a row after the turn.
        Float8v kk(0.0f), kq(0.0f), sk(0.0f), sq(0.0f);
#pragma unroll
        for (int i = 0; i < kSteps; ++i) {
            const Half8v ki = __builtin_bit_cast(Half8v, k[i]), qi = __builtin_bit_cast(Half8v, q[i]), si = __builtin_convertvector(s[i], Half8v);
            kk = dot16(ki, ki, kk);
            kq = dot16(ki, qi, kq);
            sk = dot16(ki, si, sk);
            sq = dot16(qi, si, sq);
        }
        float d[kBlock], y[kBlock], v[kBlock], decay = 1;
        {
            const auto both = __builtin_bit_cast(Half8v, value[0]), rest = __builtin_bit_cast(Half8v, value[1]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = both[i], v[i + 8] = rest[i];
                const float a = sk[i], b = sq[i], other_a = __shfl_xor(a, 16, 32), other_b = __shfl_xor(b, 16, 32);
                d[i] = half ? other_a : a, d[i + 8] = half ? a : other_a;
                y[i] = half ? other_b : b, y[i + 8] = half ? b : other_b;
            }
        }
#pragma unroll
        for (int t = 0; t < kBlock; ++t) {
            decay *= keep[t];
            d[t] = v[t] - decay * d[t];
            y[t] *= decay;
        }
        float after = 1; // Decay behind token j up to the end, for the state.
        float tail[kBlock];
#pragma unroll
        for (int t = kBlock - 1; t >= 0; --t) {
            tail[t] = after;
            after *= keep[t];
        }
#pragma unroll
        for (int j = 0; j < kBlock; ++j) {
            d[j] *= learn[j];
            float g = 1;
#pragma unroll
            for (int t = j; t < kBlock; ++t) {
                if (t > j) {
                    g *= keep[t];
                    d[t] = fmaf(-d[j], g * __shfl(kk[j % 8], j / 8 * 16 + t, 32), d[t]);
                }
                y[t] = fmaf(d[j], g * __shfl(kq[j % 8], j / 8 * 16 + t, 32), y[t]);
            }
        }
        Half8v change;
#pragma unroll
        for (int i = 0; i < 8; ++i) change[i] = _Float16(half ? d[i + 8] * tail[i + 8] : d[i] * tail[i]);
#pragma unroll
        for (int i = 0; i < kSteps; ++i) s[i] = dot16(__builtin_bit_cast(Half8v, back[i]), change, s[i] * decay);
        if (!half)
#pragma unroll
            for (int t = 0; t < kBlock; ++t)
                if (first + t < M) out[(size_t(first + t) * heads + head) * kState + row] = y[t];
    }
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        uint4 v[2];
        __builtin_memcpy(v, &s[i], 32);
        state[i * 4] = v[0], state[i * 4 + 1] = v[1];
    }
}
// One workgroup a head.
__global__ __launch_bounds__(256) void k_wide_state(Linear l, Convolved in, float* __restrict__ out, int M, int heads, int key_heads, int inputs) {
    state_rows(l, in, out, M, heads, key_heads, inputs, blockIdx.x, threadIdx.x >> 5);
}

// Orders the local memory of a wave between its lanes.
__device__ __forceinline__ void wave_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
// state_rows with the same arithmetic in the same order, but the coefficients of the solve, g(j, t) (k_j . k_t) and
// g(j, t) (k_j . q_t), come from all lanes at once through the local memory instead of one by one through scalar registers:
// that chain of lane reads and scalar products was most of the time. Waves waves a workgroup, kState / 16 / Waves workgroups
// a head. (Keeping the keys in local memory or loading the next block early ran out of registers and was slower.)
template <int Waves>
__global__ __launch_bounds__(Waves * 32) void k_wide_state_split(Linear l, Convolved in, float* __restrict__ out, int M, int heads, int key_heads, int inputs) {
    constexpr int kSteps = kState / 16;
    __shared__ float shared_tri[Waves][2][kBlock][kBlock]; // [wave][kk, kq][j][t]
    const int lane = threadIdx.x & 31, line = lane & 15, half = lane >> 4, wave = threadIdx.x >> 5, head = blockIdx.x, key = head % key_heads;
    const int row = (blockIdx.y * Waves + wave) * 16 + line, key_channels = key_heads * kState;
    float (*tri)[kBlock][kBlock] = shared_tri[wave];
    auto* state = reinterpret_cast<uint4*>(l.state + (size_t(head) * kState + row) * kState + half * 8);
    Float8v s[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        uint4 v[2] = {state[i * 4], state[i * 4 + 1]};
        __builtin_memcpy(&s[i], v, 32);
    }
    for (int first = 0; first < M; first += kBlock) {
        const auto* tokens = reinterpret_cast<const uint4*>(in.rows + size_t(first + line) * 2 * key_channels) + half;
        const auto* columns = in.columns + size_t(first / kBlock) * (inputs - key_channels) * kBlock;
        uint4 k[kSteps], q[kSteps], back[kSteps], value[2];
#pragma unroll
        for (int i = 0; i < kSteps; ++i) k[i] = tokens[(key_channels + key * kState) / 8 + i * 2];
#pragma unroll
        for (int i = 0; i < kSteps; ++i) q[i] = tokens[key * kState / 8 + i * 2];
#pragma unroll
        for (int i = 0; i < kSteps; ++i) back[i] = reinterpret_cast<const uint4*>(columns)[(key * kState + i * 16 + line) * 2 + half];
#pragma unroll
        for (int i = 0; i < 2; ++i) value[i] = reinterpret_cast<const uint4*>(columns)[(key_channels + head * kState + row) * 2 + i];
        float learn[kBlock], keep[kBlock];
#pragma unroll
        for (int t = 0; t < kBlock; ++t) {
            const float2 g = in.gates[size_t(first + t) * heads + head];
            learn[t] = g.x, keep[t] = g.y;
        }
        Float8v kk(0.0f), kq(0.0f), sk(0.0f), sq(0.0f);
#pragma unroll
        for (int i = 0; i < kSteps; ++i) {
            const Half8v ki = __builtin_bit_cast(Half8v, k[i]), qi = __builtin_bit_cast(Half8v, q[i]), si = __builtin_convertvector(s[i], Half8v);
            kk = dot16(ki, ki, kk);
            kq = dot16(ki, qi, kq);
            sk = dot16(ki, si, sk);
            sq = dot16(qi, si, sq);
        }
        // Lane (t, half) has the products of tokens j = 8 half + i with token t. g(j, t): decays behind j up to t, multiplied
        // in the order the plain kernel does.
        wave_lds_sync();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = half * 8 + i;
            float g = 1;
#pragma unroll
            for (int u = 0; u < kBlock; ++u)
                if (u > j && u <= line) g *= keep[u];
            tri[0][j][line] = g * kk[i];
            tri[1][j][line] = g * kq[i];
        }
        wave_lds_sync();
        float d[kBlock], y[kBlock], v[kBlock], decay = 1;
        {
            const auto both = __builtin_bit_cast(Half8v, value[0]), rest = __builtin_bit_cast(Half8v, value[1]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = both[i], v[i + 8] = rest[i];
                const float a = sk[i], b = sq[i], other_a = __shfl_xor(a, 16, 32), other_b = __shfl_xor(b, 16, 32);
                d[i] = half ? other_a : a, d[i + 8] = half ? a : other_a;
                y[i] = half ? other_b : b, y[i + 8] = half ? b : other_b;
            }
        }
#pragma unroll
        for (int t = 0; t < kBlock; ++t) {
            decay *= keep[t];
            d[t] = v[t] - decay * d[t];
            y[t] *= decay;
        }
        float after = 1;
        float tail[kBlock];
#pragma unroll
        for (int t = kBlock - 1; t >= 0; --t) {
            tail[t] = after;
            after *= keep[t];
        }
#pragma unroll
        for (int j = 0; j < kBlock; ++j) {
            d[j] *= learn[j];
            float a[kBlock], b[kBlock];
            __builtin_memcpy(a, tri[0][j], sizeof(a));
            __builtin_memcpy(b, tri[1][j], sizeof(b));
#pragma unroll
            for (int t = j; t < kBlock; ++t) {
                if (t > j) d[t] = fmaf(-d[j], a[t], d[t]);
                y[t] = fmaf(d[j], b[t], y[t]);
            }
        }
        Half8v change;
#pragma unroll
        for (int i = 0; i < 8; ++i) change[i] = _Float16(half ? d[i + 8] * tail[i + 8] : d[i] * tail[i]);
#pragma unroll
        for (int i = 0; i < kSteps; ++i) s[i] = dot16(__builtin_bit_cast(Half8v, back[i]), change, s[i] * decay);
        if (!half)
#pragma unroll
            for (int t = 0; t < kBlock; ++t)
                if (first + t < M) out[(size_t(first + t) * heads + head) * kState + row] = y[t];
    }
#pragma unroll
    for (int i = 0; i < kSteps; ++i) {
        uint4 v[2];
        __builtin_memcpy(v, &s[i], 32);
        state[i * 4] = v[0], state[i * 4 + 1] = v[1];
    }
}
// One wave a head and token: norm and output gate. The products with the queries carry 1 / sqrt(kState).
__global__ __launch_bounds__(256) void k_wide_state_out(const float* __restrict__ norm, const float* __restrict__ raw, const float* __restrict__ gate,
                                                      uint16_t* __restrict__ out, int count, int heads, int width, int inputs, float eps) {
    const int lane = threadIdx.x & 31, id = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (id >= count) return;
    const auto* g = gate + size_t(id / heads) * width + inputs + id % heads * kState + lane;
    float v[4], sum = 0;
    for (int i = 0; i < 4; ++i) {
        v[i] = raw[size_t(id) * kState + i * 32 + lane] * (1.0f / 11.313708498984761f);
        sum = fmaf(v[i], v[i], sum);
    }
    const float scale = 1.0f / sqrtf(wave_sum(sum) / kState + eps);
    for (int i = 0; i < 4; ++i) put(out, size_t(id) * kState + i * 32 + lane, v[i] * scale * norm[i * 32 + lane] * sigmoid(g[i * 32]));
}
// Leaves the last kRing rows of a batch in a ring.
__global__ void k_wide_ring(const Step* __restrict__ step, const float* __restrict__ from, float* __restrict__ ring, int M, int stride, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = max(0, M - kRing) + blockIdx.y;
    if (i < width && t < M) ring[size_t((step->pos + t) & (kRing - 1)) * width + i] = from[size_t(t) * stride + i];
}

__global__ __launch_bounds__(256) void k_wide_ngram_a(const float* __restrict__ x, const float* __restrict__ key, const float* __restrict__ value,
                                                    const float* __restrict__ norm_key, const float* __restrict__ norm_query,
                                                    const float* __restrict__ norm_conv, float* __restrict__ gate_out, float* __restrict__ rows, int E, float eps) {
    __shared__ float lds[8];
    const int m = blockIdx.x / kStreams, c = blockIdx.x % kStreams;
    const size_t at = (size_t(m) * kStreams + c) * E;
    const auto *k = key + at, *h = x + at, *v = value + size_t(m) * E;
    float kk = 0, hh = 0, kh = 0, vv = 0;
    for (int i = threadIdx.x; i < E; i += 256) {
        kk = fmaf(k[i], k[i], kk);
        hh = fmaf(h[i], h[i], hh);
        vv = fmaf(v[i], v[i], vv);
        kh = fmaf(k[i] * norm_key[c * E + i], h[i] * norm_query[c * E + i], kh);
    }
    kk = group_sum(kk, lds) / E + eps;
    hh = group_sum(hh, lds) / E + eps;
    vv = group_sum(vv, lds) / E;
    const float s = group_sum(kh, lds) / sqrtf(kk * hh * E), gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s));
    const float scale = gate / sqrtf(vv * gate * gate + eps);
    if (!threadIdx.x) gate_out[blockIdx.x] = gate;
    for (int i = threadIdx.x; i < E; i += 256) rows[at + i] = v[i] * scale * norm_conv[c * E + i];
}
__global__ void k_wide_ngram_b(const Step* __restrict__ step, float* __restrict__ x, const float* __restrict__ value, const float* __restrict__ gate,
                               const float* __restrict__ rows, const float* __restrict__ ring, const float* __restrict__ conv, int M, int E) {
    const int width = kStreams * E, ch = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, pos = step->pos;
    if (ch >= width) return;
    float v = 0;
    for (int j = 0; j < 4; ++j) {
        const int from = t - 3 * (3 - j);
        if (pos + from >= 0) v = fmaf(conv[ch * 4 + j], from >= 0 ? rows[size_t(from) * width + ch] : ring[size_t((pos + from) & (kRing - 1)) * width + ch], v);
    }
    x[size_t(t) * width + ch] += value[size_t(t) * E + ch % E] * gate[t * kStreams + ch / E] + silu(v);
    (void)M;
}

__global__ void k_image_rows(const float* __restrict__ rows, float* __restrict__ x, int streams, int E) {
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = rows[size_t(blockIdx.x) * E + i];
        for (int c = 0; c < streams; ++c) x[(size_t(blockIdx.x) * streams + c) * E + i] = v;
    }
}
__global__ void k_to16(const float* __restrict__ x, uint16_t* __restrict__ y, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) put(y, i, x[i]);
}
__global__ __launch_bounds__(256) void k_norm16(const float* __restrict__ x, const float* __restrict__ w, uint16_t* __restrict__ y, int k, float eps) {
    __shared__ float lds[8];
    const auto* from = x + size_t(blockIdx.x) * k;
    float sum = 0;
    for (int i = threadIdx.x; i < k; i += 256) sum = fmaf(from[i], from[i], sum);
    const float scale = 1.0f / sqrtf(group_sum(sum, lds) / float(k) + eps);
    for (int i = threadIdx.x; i < k; i += 256) put(y, size_t(blockIdx.x) * k + i, from[i] * scale * w[i]);
}

template <int Top>
__global__ __launch_bounds__(256) void k_wide_routes(const float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ weights, int experts) {
    __shared__ float best[8];
    __shared__ int where[8];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, m = blockIdx.x;
    const auto* row = logits + size_t(m) * (experts + 1);
    float mine[4], value[Top], total = 0;
    for (int t = 0; t < 4; ++t) mine[t] = t * 256 + int(threadIdx.x) < experts ? row[t * 256 + threadIdx.x] : -INFINITY;
    for (int k = 0; k < Top; ++k) {
        float v = -INFINITY;
        int t = 0;
        for (int i = 0; i < 4; ++i)
            if (mine[i] > v) v = mine[i], t = i;
        const float top = wave_max(v);
        const unsigned holds = unsigned(__ballot(v == top));
        const int first = holds ? __ffs(holds) - 1 : 0;
        if (!lane) best[wave] = top;
        if (lane == first) where[wave] = t * 256 + threadIdx.x;
        __syncthreads();
        float all = best[0];
        int e = where[0];
        for (int i = 1; i < 8; ++i)
            if (best[i] > all) all = best[i], e = where[i];
        value[k] = all;
        if ((e & 255) == int(threadIdx.x)) mine[e >> 8] = -INFINITY;
        if (!threadIdx.x) ids[size_t(m) * Top + k] = e;
        __syncthreads();
    }
    const float top = value[0];
    for (int k = 0; k < Top; ++k) total += value[k] = expf(value[k] - top);
    if (threadIdx.x) return;
    for (int k = 0; k < Top; ++k) weights[size_t(m) * (Top + 1) + k] = value[k] / total;
    weights[size_t(m) * (Top + 1) + Top] = sigmoid(row[experts]);
}

// 64 gate rows and the 64 up rows of the same outputs: a wave has 16 of each side by side.
template <typename Weights>
struct GateUp {
    Weights gate, up;
    int first;
    __device__ static int run(int slice, int r) { return Weights::run(slice, r); }
    __device__ __forceinline__ void operator()(int c, int slice, Half8v (&to)[kEighths]) const {
        (c & 16 ? up : gate)(first + (c >> 5) * 16 + (c & 15), slice, to);
    }
};
template <typename Format>
__global__ __launch_bounds__(256) void k_wide_up(Experts e, const Tile* __restrict__ tiles, const int* __restrict__ order, const uint16_t* __restrict__ h,
                                               uint16_t* __restrict__ act, int E) {
    __shared__ Inputs xs;
    __shared__ Columns ws;
    __shared__ Codes<Format> codes;
    codes.load();
    const Tile tile = tiles[blockIdx.y];
    const int first = blockIdx.x * 64;
    const auto input = [&](int m) { return h + size_t(order[tile.first + m] / (e.top + 1)) * E; };
    const auto same = [](int c) { return c; };
    Sums<2, 2> sum;
    if (!tile.record) {
        sum = multiply(GateUp<Int8Rows>{{{}, e.shared_gate, E, E}, {{}, e.shared_up, E, E}, first}, input, same, E, tile.count, kColumns, xs, ws);
    } else {
        const auto* record = reinterpret_cast<const uint8_t*>(tile.record);
        const size_t row = size_t(E / 256) * kSuper<Format>;
        sum = multiply(GateUp<BlockRows<Format>>{{record, row, &codes}, {record + e.up_at, row, &codes}, first}, input, same, E, tile.count, kColumns, xs, ws);
    }
    const int lane = threadIdx.x & 31, n = first + sum.first_out() / 2 + (lane & 15);
#pragma unroll
    for (int i = 0; i < 2; ++i)
        for (int l = 0; l < 8; ++l) {
            const int m = sum.first_in() + i * 16 + (lane >> 4) * 8 + l;
            if (m < tile.count) put(act, size_t(order[tile.first + m]) * e.ff + n, silu(sum.v[i][0][l]) * sum.v[i][1][l]);
        }
}
template <typename Format>
__global__ __launch_bounds__(256) void k_wide_down(Experts e, const Tile* __restrict__ tiles, const int* __restrict__ order, const uint16_t* __restrict__ act,
                                                 uint16_t* __restrict__ rows, int E) {
    __shared__ Inputs xs;
    __shared__ Columns ws;
    __shared__ Codes<Format> codes;
    codes.load();
    const Tile tile = tiles[blockIdx.y];
    const int first = blockIdx.x * kColumns;
    const auto input = [&](int m) { return act + size_t(order[tile.first + m]) * e.ff; };
    const auto row_of = [&](int c) { return first + c; };
    const auto sum = !tile.record
                         ? multiply(Int8Rows{{}, e.shared_down, e.ff, e.ff}, input, row_of, e.ff, tile.count, kColumns, xs, ws)
                         : multiply(BlockRows<Format>{reinterpret_cast<const uint8_t*>(tile.record) + e.down_at, size_t(e.ff) * kSuper<Format> / 256, &codes},
                                    input, row_of, e.ff, tile.count, kColumns, xs, ws);
    each_sum(sum, [&](int m, int c, float v) {
        if (m < tile.count) put(rows, size_t(order[tile.first + m]) * E + first + c, v);
    });
}
// The same for eight neighbouring values a thread: 16-byte loads. The same sums in the same order.
__global__ __launch_bounds__(256) void k_wide_sum8(const uint16_t* __restrict__ rows, const float* __restrict__ weights, float* __restrict__ out, int E,
                                                 int routes, size_t total) {
    const size_t at = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8u;
    if (at >= total) return;
    const size_t m = at / size_t(E), col = at % size_t(E);
    float sum[8] = {};
    for (int k = 0; k < routes; ++k) {
        const float w = weights[m * size_t(routes) + size_t(k)];
        Half8v v;
        __builtin_memcpy(&v, rows + (m * size_t(routes) + size_t(k)) * size_t(E) + col, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] = fmaf(w, float(v[i]), sum[i]);
    }
    __builtin_memcpy(out + at, sum, 32);
}
__global__ void k_wide_sum(const uint16_t* __restrict__ rows, const float* __restrict__ weights, float* __restrict__ out, int E, int routes, size_t total) {
    const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= total) return;
    const size_t m = at / size_t(E), col = at % size_t(E);
    float sum = 0;
    for (int k = 0; k < routes; ++k) sum = fmaf(weights[m * size_t(routes) + size_t(k)], get(rows, (m * size_t(routes) + size_t(k)) * size_t(E) + col), sum);
    out[at] = sum;
}
} // namespace

template <typename Weights>
void product(hipStream_t s, Weights w, int rows, std::size_t weight_bytes, const uint16_t* x, float* y, int stride, int M, int K) {
    if (K % kSlice) throw std::invalid_argument("matrix width");
    const int m = groups(M, kTileRows), n = groups(rows, kColumns);
    const bool turned = std::size_t(M) * K * 2 > weight_bytes;
    k_gemm<<<turned ? dim3(n, m) : dim3(m, n), dim3(256), 0, s>>>(w, rows, x, y, stride, M, K, K, turned);
    ok("matrix product");
}
void launch_gemm(hipStream_t s, Mat8 w, const uint16_t* x, float* y, int M, int K) {
    product(s, Int8Rows{{}, w, K, K}, w.rows, std::size_t(w.rows) * K, x, y, w.rows, M, K);
}
void launch_gemm16(hipStream_t s, const uint16_t* w, int rows, const uint16_t* x, float* y, int M, int K) {
    product(s, HalfRows{{}, w, K}, rows, std::size_t(rows) * K * 2, x, y, rows, M, K);
}
void launch_gemm(hipStream_t s, std::uint32_t type, const void* w, int rows, const uint16_t* x, float* y, int stride, int M, int K) {
    ExpertFormat f;
    if (!expert_format(type, f)) throw std::invalid_argument("matrix format");
    with_format(f, [&]<class F>(F) {
        if constexpr (Coded<F>) throw std::invalid_argument("matrix format");
        else {
            const std::size_t bytes = std::size_t(K) * kSuper<F> / 256;
            product(s, BlockRows<F>{static_cast<const uint8_t*>(w), bytes, nullptr}, rows, rows * bytes, x, y, stride, M, K);
        }
    });
}
void launch_wide_mix_in(hipStream_t s, float* x, const float* b, const float* gamma, Mat8 inject, float* spread, float* next_spread, uint16_t* n, int M,
                        int E, float eps) {
    k_wide_mix_in<<<dim3(M * kStreams), dim3(256), 0, s>>>(x, b, gamma, inject, spread, next_spread, n, E, eps);
    ok("mixer");
}
void launch_wide_mix(hipStream_t s, Mat8 down, Mat8 up, const uint16_t* n, float* low, uint16_t* low16, uint16_t* h, int M, int E) {
    k_gemm<<<dim3(groups(down.rows, kColumns), groups(M, kTileRows), kStreams), dim3(256), 0, s>>>(Int8Rows{{}, down, E, kStreams * E}, down.rows, n, low, down.rows, M, E, kStreams * E, true);
    k_wide_low<<<dim3(groups(M * down.rows, 256)), dim3(256), 0, s>>>(low, down.rows, low16, M);
    const dim3 grid(groups(E, 32), groups(M, kTileRows)), block(256);
    if (up.columns) k_wide_mix_out<<<grid, block, 0, s>>>(Int8Columns{{}, up, down.rows}, low16, n, h, M, down.rows, E);
    else k_wide_mix_out<<<grid, block, 0, s>>>(Int8Rows{{}, up, down.rows, down.rows}, low16, n, h, M, down.rows, E);
    ok("mixer");
}
void launch_wide_linear(hipStream_t s, const Linear& l, const Step* step, const float* qkvz, const float* gates, float* convolved, uint16_t* out, int M,
                        int heads, int key_heads, float eps, bool fast) {
    const int inputs = (2 * key_heads + heads) * kState, width = inputs + heads * kState;
    const int key_channels = key_heads * kState, padded = groups(M, kBlock) * kBlock;
    auto* raw = convolved;
    auto* halves = reinterpret_cast<__half*>(raw + size_t(M) * heads * kState);
    const Convolved c{halves, halves + size_t(padded) * 2 * key_channels, reinterpret_cast<float2*>(halves + size_t(padded) * (key_channels + inputs))};
    k_wide_gates<<<dim3(groups(padded * heads, 256)), dim3(256), 0, s>>>(l, gates, c.gates, M, padded, heads);
    if (fast) {
        k_wide_convolve_block<<<dim3(inputs / 256, padded / kBlock), dim3(256), 0, s>>>(l, step, qkvz, c, M, width, inputs, key_channels, eps);
        k_wide_state_split<4><<<dim3(heads, kState / 16 / 4), dim3(4 * 32), 0, s>>>(l, c, raw, M, heads, key_heads, inputs);
    } else {
        k_wide_convolve<<<dim3(inputs / 256, padded), dim3(256), 0, s>>>(l, step, qkvz, c, M, width, inputs, key_channels, eps);
        k_wide_state<<<dim3(heads), dim3(256), 0, s>>>(l, c, raw, M, heads, key_heads, inputs);
    }
    k_wide_state_out<<<dim3(groups(M * heads, 8)), dim3(256), 0, s>>>(l.norm, raw, qkvz, out, M * heads, heads, width, inputs, eps);
    k_wide_ring<<<dim3(inputs / 256, min(M, kRing)), dim3(256), 0, s>>>(step, qkvz, l.ring_in, M, width, inputs);
    k_wide_ring<<<dim3(1, min(M, kRing)), dim3(2 * heads), 0, s>>>(step, gates, l.ring_gate, M, 2 * heads, 2 * heads);
    ok("linear attention");
}
void launch_wide_ngram(hipStream_t s, const Step* step, float* x, const float* key, const float* value, const float* norm_key, const float* norm_query,
                       const float* norm_conv, const float* conv, float* rows, float* ring, int M, int E, float eps) {
    auto* gate = rows + size_t(M) * kStreams * E;
    k_wide_ngram_a<<<dim3(M * kStreams), dim3(256), 0, s>>>(x, key, value, norm_key, norm_query, norm_conv, gate, rows, E, eps);
    k_wide_ngram_b<<<dim3(groups(kStreams * E, 256), M), dim3(256), 0, s>>>(step, x, value, gate, rows, ring, conv, M, E);
    k_wide_ring<<<dim3(kStreams * E / 256, min(M, kRing)), dim3(256), 0, s>>>(step, rows, ring, M, kStreams * E, kStreams * E);
    ok("n-gram");
}
void launch_image_rows(hipStream_t s, const float* rows, float* x, int streams, int first, int count, int E) {
    k_image_rows<<<dim3(count), dim3(256), 0, s>>>(rows, x + size_t(first) * streams * E, streams, E);
    ok("image rows");
}
void launch_to16(hipStream_t s, const float* x, uint16_t* y, std::size_t count) {
    k_to16<<<dim3(uint32_t((count + 255) / 256)), dim3(256), 0, s>>>(x, y, count);
    ok("conversion");
}
void launch_norm16(hipStream_t s, const float* x, const float* w, uint16_t* y, int M, int K, float eps) {
    k_norm16<<<dim3(M), dim3(256), 0, s>>>(x, w, y, K, eps);
    ok("norm");
}
void launch_wide_routes(hipStream_t s, const float* logits, int* ids, float* weights, int M, int experts, int top) {
    if (experts > 1024 || (top != 8 && top != 10)) throw std::invalid_argument("router shape");
    if (top == 8) k_wide_routes<8><<<dim3(M), dim3(256), 0, s>>>(logits, ids, weights, experts);
    else k_wide_routes<10><<<dim3(M), dim3(256), 0, s>>>(logits, ids, weights, experts);
    ok("router");
}
void launch_wide_experts_up(hipStream_t s, const Experts& e, const Tile* tiles, int count, const int* order, const uint16_t* h, uint16_t* act, int E) {
    with_format(e.gate_up, [&]<class F>(F) { k_wide_up<F><<<dim3(e.ff / 64, count), dim3(256), 0, s>>>(e, tiles, order, h, act, E); });
    ok("experts");
}
void launch_wide_experts_down(hipStream_t s, const Experts& e, const Tile* tiles, int count, const int* order, const uint16_t* act, uint16_t* rows, int E) {
    with_format(e.down, [&]<class F>(F) { k_wide_down<F><<<dim3(E / kColumns, count), dim3(256), 0, s>>>(e, tiles, order, act, rows, E); });
    ok("experts");
}
void launch_wide_sum(hipStream_t s, const uint16_t* rows, const float* weights, float* out, int M, int E, int routes, bool fast) {
    const size_t total = size_t(M) * size_t(E);
    if (!total) return;
    if (fast && E % 8 == 0) k_wide_sum8<<<dim3(uint32_t((total / 8u + 255u) / 256u)), dim3(256), 0, s>>>(rows, weights, out, E, routes, total);
    else k_wide_sum<<<dim3(uint32_t((total + 255u) / 256u)), dim3(256), 0, s>>>(rows, weights, out, E, routes, total);
    ok("experts");
}
} // namespace qx
