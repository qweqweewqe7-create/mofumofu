// One token at a time. Matrix-vector products take the activations in FP32 as they are, so the only rounding beyond that
// of FP32 is in the attention scores and in the cache format.
#include "device.hpp"

#include <algorithm>

namespace q35::gpu {
namespace {

// ---- Weight formats ----

template<QType T> struct Plain { // Not quantized.
    __device__ static __forceinline__ float4 four(const std::uint8_t* w, int at) {
        if constexpr (T == QType::F32) return reinterpret_cast<const float4*>(w)[at / 4];
        else {
            const uint2 v = reinterpret_cast<const uint2*>(w)[at / 4];
            const std::uint32_t h[4] = {v.x & 0xffffu, v.x >> 16, v.y & 0xffffu, v.y >> 16};
            float f[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) f[i] = T == QType::F16 ? kvq8::fp16_decode(std::uint16_t(h[i])) : __uint_as_float(h[i] << 16);
            return make_float4(f[0], f[1], f[2], f[3]);
        }
    }
};
template<class F> constexpr bool kPlain = false;
template<QType T> constexpr bool kPlain<Plain<T>> = true;

// Bytes of 256 weights.
template<class F> constexpr int kSuper = slices::kSuper<F>;
template<> inline constexpr int kSuper<Plain<QType::F16>> = 512;
template<> inline constexpr int kSuper<Plain<QType::BF16>> = 512;
template<> inline constexpr int kSuper<Plain<QType::F32>> = 1024;
template<class F> constexpr std::size_t bytes_of(int cols) { return std::size_t(cols) * kSuper<F> / 256; }

// Kernels with Wide read every format, the others only those of the usual files: they stay smaller and faster.
constexpr int kCodebook = 1024;
template<bool Wide, class Run> __device__ __forceinline__ void with_format(QType t, const Run& run) {
    if constexpr (Wide) {
        switch (t) {
        case QType::Q4_1: return run(slices::Q4_1{});
        case QType::Q5_0: return run(slices::Q5_0{});
        case QType::Q5_1: return run(slices::Q5_1{});
        case QType::Q2_K: return run(slices::Q2_K{});
        case QType::Q3_K: return run(slices::Q3_K{});
        case QType::IQ2_XXS: return run(slices::IQ2_XXS{});
        case QType::IQ2_XS: return run(slices::IQ2_XS{});
        case QType::IQ3_XXS: return run(slices::IQ3_XXS{});
        case QType::IQ1_S: return run(slices::IQ1_S{});
        case QType::IQ4_NL: return run(slices::IQ4_NL{});
        case QType::IQ3_S: return run(slices::IQ3_S{});
        case QType::IQ2_S: return run(slices::IQ2_S{});
        case QType::IQ1_M: return run(slices::IQ1_M{});
        case QType::MXFP4: return run(slices::MXFP4{});
        case QType::Q2_0: return run(slices::Q2_0{});
        default: break;
        }
    }
    switch (t) {
    case QType::Q4_0: run(slices::Q4_0{}); break;
    case QType::Q8_0: run(slices::Q8_0{}); break;
    case QType::Q4_K: run(slices::K45<false>{}); break;
    case QType::Q5_K: run(slices::K45<true>{}); break;
    case QType::Q6_K: run(slices::Q6_K{}); break;
    case QType::IQ4_XS: run(slices::IQ4_XS{}); break;
    case QType::F16: run(Plain<QType::F16>{}); break;
    case QType::BF16: run(Plain<QType::BF16>{}); break;
    case QType::F32: run(Plain<QType::F32>{}); break;
    default: break;
    }
}

// Copies the codebook of a format to `codes`, in local memory. All threads of a workgroup call it.
template<class F> __device__ __forceinline__ void open_codes(std::uint32_t* codes) {
    if constexpr (slices::Coded<F>) {
        static_assert(F::kCodes <= kCodebook);
        __syncthreads(); // The one before may still be in use.
        reinterpret_cast<slices::Codes<F>*>(codes)->load();
    }
}
template<class F> __device__ __forceinline__ void read_slice(const std::uint8_t* row, int slice, slices::Slice<F::kParts>& s, const std::uint32_t* codes) {
    if constexpr (slices::Coded<F>) F::read(row, slice, s, codes);
    else F::read(row, slice, s);
}

// Code i of a part. Formats with an offset have unsigned codes.
template<class F> __device__ __forceinline__ float code(const std::uint32_t* words, int i) {
    const std::uint32_t word = words[i / 4];
    return F::kOffset ? float(word >> (i % 4 * 8) & 255u) : float(std::int8_t(word >> (i % 4 * 8)));
}

// The 64 activations that meet a slice, in the order of its parts.
template<class F> struct Input {
    static constexpr int kEach = kSlice / F::kParts;
    float v[F::kParts][kEach], sum[F::kParts];
    __device__ __forceinline__ void load(const float* x, int slice) {
#pragma unroll
        for (int p = 0; p < F::kParts; ++p) {
            const auto* from = reinterpret_cast<const float4*>(x + F::block(slice, p) * 32 + F::word(slice, p) * 4);
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < kEach / 4; ++i) {
                const float4 f = from[i];
                v[p][4 * i] = f.x, v[p][4 * i + 1] = f.y, v[p][4 * i + 2] = f.z, v[p][4 * i + 3] = f.w;
                s += f.x + f.y + f.z + f.w;
            }
            sum[p] = s;
        }
    }
};
template<class F> __device__ __forceinline__ float dot(const slices::Slice<F::kParts>& w, const Input<F>& x) {
    float total = 0.f;
#pragma unroll
    for (int p = 0; p < F::kParts; ++p) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < Input<F>::kEach; ++i) s = fmaf(code<F>(w.q[p], i), x.v[p][i], s);
        total = fmaf(s, w.scale[p], total);
        if constexpr (F::kOffset) total = fmaf(x.sum[p], w.offset[p], total);
    }
    return total;
}

// Products of N rows with x. A row is spread over `Lanes` lanes, so a wave has 32 / Lanes sets of rows. Lane i of a set ends
// up with product i % N.
template<class F, int Lanes, int N> __device__ __forceinline__ float products(const std::uint8_t* const (&rows)[N], const float* x, int cols, const std::uint32_t* codes) {
    const int all = cols / kSlice;
    float sum[N] = {};
    for (int s = threadIdx.x & (Lanes - 1); s < all; s += Lanes) {
        if constexpr (kPlain<F>) {
#pragma unroll
            for (int i = 0; i < kSlice; i += 4) {
                const float4 v = *reinterpret_cast<const float4*>(x + s * kSlice + i);
#pragma unroll
                for (int r = 0; r < N; ++r) {
                    const float4 w = F::four(rows[r], s * kSlice + i);
                    sum[r] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
                }
            }
        } else {
            slices::Slice<F::kParts> w[N];
#pragma unroll
            for (int r = 0; r < N; ++r) read_slice<F>(rows[r], s, w[r], codes);
            Input<F> in;
            in.load(x, s);
#pragma unroll
            for (int r = 0; r < N; ++r) sum[r] += dot<F>(w[r], in);
        }
    }
    return sum_each<Lanes>(sum);
}

constexpr int kRows = 2; // Of a set. Twice as many take up to 30% longer.
constexpr int lanes_for(int cols) { return cols > 16 * kSlice ? 32 : cols > 8 * kSlice ? 16 : 8; }
constexpr int group_rows(int lanes) { return 8 * kRows * 32 / lanes; }

// Part `group` of y = W x, for a workgroup of eight waves.
template<int Lanes, bool Wide> __device__ __forceinline__ void gemv(const Matrix& m, int group, const float* x, int cols, float* y, std::uint32_t* codes) {
    const int lane = threadIdx.x & 31, r = lane & (Lanes - 1);
    const int first = ((group * 8 + int(threadIdx.x >> 5)) * (32 / Lanes) + lane / Lanes) * kRows;
    with_format<Wide>(m.type, [&]<class F>(F) __attribute__((always_inline)) {
        open_codes<F>(codes);
        const std::uint8_t* rows[kRows];
#pragma unroll
        for (int i = 0; i < kRows; ++i) rows[i] = m.w + std::size_t(min(first + i, m.rows - 1)) * bytes_of<F>(cols);
        const float v = products<F, Lanes>(rows, x, cols, codes);
        if (r < kRows && first + r < m.rows) y[first + r] = v;
    });
}
// Part `group` of y = silu(gate x) * (up x).
template<bool Wide> __device__ __forceinline__ void swiglu(const Matrix& gate, const Matrix& up, int group, const float* x, int cols, float* y, std::uint32_t* codes) {
    const int lane = threadIdx.x & 31, first = (group * 8 + int(threadIdx.x >> 5)) * kRows;
    float g = 0.f, u = 0.f;
    if (gate.type == up.type && cols < 4096) { // Both at once. For long rows it is faster to take turns.
        with_format<Wide>(gate.type, [&]<class F>(F) __attribute__((always_inline)) {
            open_codes<F>(codes);
            const std::uint8_t* rows[2 * kRows];
#pragma unroll
            for (int i = 0; i < 2 * kRows; ++i) rows[i] = (i < kRows ? gate.w : up.w) + std::size_t(min(first + i % kRows, gate.rows - 1)) * bytes_of<F>(cols);
            g = products<F, 32>(rows, x, cols, codes);
            u = __shfl_xor(g, kRows, 32);
        });
    } else {
#pragma clang loop unroll(disable)
        for (int side = 0; side < 2; ++side) {
            const Matrix& m = side ? up : gate;
            with_format<Wide>(m.type, [&]<class F>(F) __attribute__((always_inline)) {
                open_codes<F>(codes);
                const std::uint8_t* rows[kRows];
#pragma unroll
                for (int i = 0; i < kRows; ++i) rows[i] = m.w + std::size_t(min(first + i, m.rows - 1)) * bytes_of<F>(cols);
                const float v = products<F, 32>(rows, x, cols, codes);
                if (side) u = v;
                else g = v;
            });
        }
    }
    if (lane < kRows && first + lane < gate.rows) y[first + lane] = silu(g) * u;
}

// ---- Kernels ----

template<class F> __device__ __forceinline__ void read_row(const std::uint8_t* row, float* x, int E, std::uint32_t* codes) {
    open_codes<F>(codes);
    if constexpr (kPlain<F>) {
        for (int i = threadIdx.x * 4; i < E; i += 1024) *reinterpret_cast<float4*>(x + i) = F::four(row, i);
    } else
        for (int s = threadIdx.x; s < E / kSlice; s += 256) {
            slices::Slice<F::kParts> w;
            read_slice<F>(row, s, w, codes);
#pragma unroll
            for (int p = 0; p < F::kParts; ++p) {
                float* to = x + F::block(s, p) * 32 + F::word(s, p) * 4;
#pragma unroll
                for (int i = 0; i < kSlice / F::kParts; ++i) to[i] = code<F>(w.q[p], i) * w.scale[p] + (F::kOffset ? w.offset[p] : 0.f);
            }
        }
}
template<bool Wide> __global__ __launch_bounds__(256) void k_embed(const Matrix table, const std::int32_t* __restrict__ tokens, float* __restrict__ x, int E) {
    __shared__ std::uint32_t codes[Wide ? kCodebook : 1];
    with_format<Wide>(table.type, [&]<class F>(F) __attribute__((always_inline)) {
        read_row<F>(table.w + std::size_t(tokens[blockIdx.x]) * bytes_of<F>(E), x + std::size_t(blockIdx.x) * E, E, codes);
    });
}

template<bool Wide> __global__ __launch_bounds__(256) void k_begin(const Begin b, const Tail t, int E) {
    __shared__ std::uint32_t codes[Wide ? kCodebook : 1];
    __shared__ float shared[8];
    if (int(threadIdx.x) < b.counter_count) b.counters[threadIdx.x] = 0;
    if (b.table.w) with_format<Wide>(b.table.type, [&]<class F>(F) __attribute__((always_inline)) { read_row<F>(b.table.w + std::size_t(b.token) * bytes_of<F>(E), t.x, E, codes); });
    else for (int i = threadIdx.x * 4; i < E; i += 1024) *reinterpret_cast<float4*>(t.x + i) = *reinterpret_cast<const float4*>(b.row + i);
    __threadfence();
    __syncthreads();
    if (t.gamma) add_norm(t, E, shared, [](int) { return 0.f; });
}

struct GemvArgs {
    GemvPart part[kGemvParts];
    int end[kGemvParts];
    const float* x;
    int cols;
    Tail tail;
};
template<bool Wide> __global__ __launch_bounds__(256) void k_gemv(const GemvArgs a) {
    __shared__ std::uint32_t codes[Wide ? kCodebook : 1];
    __shared__ float shared[8];
    __shared__ bool last;
    int p = 0;
    while (int(blockIdx.x) >= a.end[p]) ++p;
    const auto& part = a.part[p];
    gemv<32, Wide>(part.m, blockIdx.x - (p ? a.end[p - 1] : 0), a.x, a.cols, part.y, codes);
    if (!a.tail.x || !ends_last(a.tail.counter, gridDim.x, last)) return;
    __syncthreads();
    const volatile float* y = a.part[0].y;
    add_norm(a.tail, a.part[0].m.rows, shared, [&](int i) { return y[i]; });
}

template<bool Wide> __global__ __launch_bounds__(256) void k_swiglu(const Matrix gate, const Matrix up, const float* __restrict__ x, float* __restrict__ y, int cols) {
    __shared__ std::uint32_t codes[Wide ? kCodebook : 1];
    swiglu<Wide>(gate, up, blockIdx.x, x, cols, y, codes);
}

// One workgroup a value head. Lane j of a half of the workgroup holds 64 columns of row j of the state, so a product with a
// key takes one broadcast a column and one sum over the two halves.
__global__ __launch_bounds__(256) void k_delta(const Delta d, const float* __restrict__ qkvz, const float* __restrict__ ab, float* __restrict__ out,
                                               int position) {
    enum { Key, Value, Query };
    __shared__ float in[3][kState], squares[3][4], half_k[2 * kState], half_q[2 * kState], sums[4];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, head = blockIdx.x, key = head % d.key_heads, channels = d.channels();
    const int first[3] = {(d.key_heads + key) * kState, (2 * d.key_heads + head) * kState, key * kState};
    for (int i = wave; i < 12; i += 8) {
        const int part = i / 4, at = (i & 3) * 32 + lane, ch = first[part] + at;
        const float4 taps = reinterpret_cast<const float4*>(d.conv)[ch]; // The oldest input first.
        const float conv[3] = {taps.z, taps.y, taps.x};
        const float now = qkvz[ch];
        float v = taps.w * now;
#pragma unroll
        for (int lag = 1; lag < kTaps; ++lag)
            if (position >= lag) v = fmaf(conv[lag - 1], d.history[std::size_t((position - lag) & (kHistory - 1)) * channels + ch], v);
        // The first of the value heads that share queries and keys keeps those.
        if (part == Value || head < d.key_heads) d.history[std::size_t(position & (kHistory - 1)) * channels + ch] = now;
        v = silu(v);
        in[part][at] = v;
        v = wave_sum(v * v);
        if (!lane) squares[part][i & 3] = v;
    }
    const int row = threadIdx.x & (kState - 1), half = threadIdx.x / kState;
    float s[64];
    auto* state = reinterpret_cast<float4*>(d.state + std::size_t(head) * kState * kState + row * kState + half * 64);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const float4 v = state[c];
        s[4 * c] = v.x, s[4 * c + 1] = v.y, s[4 * c + 2] = v.z, s[4 * c + 3] = v.w;
    }
    __syncthreads();
    const float learn = sigmoid(ab[head]), keep = __expf(d.rate[head] * softplus(ab[d.heads + head] + d.shift[head]));
    const auto unit = [&](int part, float (&v)[2]) __attribute__((always_inline)) {
        const float* q = squares[part];
        const float scale = rsqrtf(q[0] + q[1] + q[2] + q[3] + d.eps);
        v[0] = in[part][half * 64 + lane] * scale;
        v[1] = in[part][half * 64 + 32 + lane] * scale;
    };
    const auto times = [&](const float (&v)[2]) __attribute__((always_inline)) {
        float sum = 0.f;
#pragma unroll
        for (int c = 0; c < 64; ++c) sum = fmaf(s[c], __shfl(v[c / 32], c & 31, 32), sum);
        return sum;
    };
    float v[2];
    unit(Key, v);
    half_k[threadIdx.x] = times(v);
    __syncthreads();
    const float delta = learn * (in[Value][row] - keep * (half_k[row] + half_k[row + kState]));
#pragma unroll
    for (int c = 0; c < 64; ++c) s[c] = fmaf(s[c], keep, delta * __shfl(v[c / 32], c & 31, 32));
#pragma unroll
    for (int c = 0; c < 16; ++c) state[c] = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
    unit(Query, v);
    half_q[threadIdx.x] = times(v);
    __syncthreads();
    const float o = (half_q[row] + half_q[row + kState]) * kStateScale, square = wave_sum(o * o);
    if (!lane && !half) sums[wave] = square;
    __syncthreads();
    if (half) return;
    const float scale = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) * (1.f / kState) + d.eps);
    const int at = head * kState + row;
    out[at] = o * scale * d.norm[row] * silu(qkvz[channels + at]);
}

// One wave a vector: queries, then keys with their values.
template<bool Q8> __global__ __launch_bounds__(256) void k_store(const Store a, int M) {
    const int lane = threadIdx.x & 31, id = blockIdx.x * 8 + (threadIdx.x >> 5), each = a.heads + a.cache.kv_heads;
    const int m = id / each, h = id % each;
    if (m >= M) return;
    const bool query = h < a.heads;
    const int position = a.position + m, kv = h - a.heads;
    const float* from = query ? a.qg + (std::size_t(m) * a.heads + h) * 2 * kHeadDim : a.k + (std::size_t(m) * a.cache.kv_heads + kv) * kHeadDim;
    const float* gamma = query ? a.q_norm : a.k_norm;
    float x[8], sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] = from[i * 32 + lane];
        sum += x[i] * x[i];
    }
    const float scale = rsqrtf(wave_sum(sum) * (1.f / kHeadDim) + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= scale * gamma[i * 32 + lane];
    { // Channel j turns with j + 32.
        const float2 c = reinterpret_cast<const float2*>(a.rope.coarse)[position / Rope::kFine * 32 + lane];
        const float2 f = reinterpret_cast<const float2*>(a.rope.fine)[position % Rope::kFine * 32 + lane];
        const float cosine = c.x * f.x - c.y * f.y, sine = c.y * f.x + c.x * f.y, p = x[0], q = x[1];
        x[0] = p * cosine - q * sine;
        x[1] = p * sine + q * cosine;
    }
    if (query) {
        auto* to = a.q + (std::size_t(m) * a.heads + h) * kHeadDim + lane;
#pragma unroll
        for (int i = 0; i < 8; ++i) to[i * 32] = static_cast<_Float16>(x[i]);
        return;
    }
    const float* value = a.v + (std::size_t(m) * a.cache.kv_heads + kv) * kHeadDim + lane;
    const int beside = position % 8;
    const std::size_t row = std::size_t(kv) * a.cache.cells + position, first = row - beside;
    if constexpr (Q8) {
        const std::size_t scales = std::size_t(a.cache.kv_heads) * a.cache.cells * kHeadDim;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = value[i * 32];
            const std::uint16_t dk = rounded(kvq8::encode_scale(wave_max(fabsf(x[i])))), dv = rounded(kvq8::encode_scale(wave_max(fabsf(v))));
            reinterpret_cast<std::int8_t*>(a.cache.k)[row * kHeadDim + i * 32 + lane] = kvq8::encode_value(x[i], kvq8::inverse_scale(dk));
            reinterpret_cast<std::int8_t*>(a.cache.v)[first * kHeadDim + (i * 32 + lane) * 8 + beside] = kvq8::encode_value(v, kvq8::inverse_scale(dv));
            if (lane) continue;
            reinterpret_cast<std::uint16_t*>(a.cache.k + scales)[row * 8 + i] = dk;
            reinterpret_cast<std::uint16_t*>(a.cache.v + scales)[first * 8 + i * 8 + beside] = dv;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            reinterpret_cast<_Float16*>(a.cache.k)[row * kHeadDim + i * 32 + lane] = static_cast<_Float16>(x[i]);
            reinterpret_cast<_Float16*>(a.cache.v)[first * kHeadDim + (i * 32 + lane) * 8 + beside] = static_cast<_Float16>(value[i * 32]);
        }
    }
}

// Grid (parts / 8, KV heads). A wave goes through its share of the cells, 16 at a time, for all queries of a KV head at once:
// they are the rows of the matrix products. The last workgroup of a KV head joins the parts.
template<bool Q8> __global__ __launch_bounds__(256) void k_attention(const Attention a, float* __restrict__ partial, std::uint32_t* __restrict__ counters,
                                                                    float* __restrict__ out) {
    __shared__ uint4 qs[16][32];
    __shared__ bool last;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, line = lane & 15, half = lane >> 4;
    const int kv = blockIdx.y, share = a.heads / a.cache.kv_heads, parts = gridDim.x * 8, part = blockIdx.x * 8 + wave;
    const int tiles = a.position / 16 + 1, from = tiles * part / parts, to = tiles * (part + 1) / parts;
    { // Two chunks of 16 dimensions a wave.
        const auto* q = reinterpret_cast<const uint4*>(a.q + std::size_t(kv * share + line) * kHeadDim);
#pragma unroll
        for (int i = 0; i < 2; ++i) qs[wave * 2 + i][lane] = line < share ? q[(wave * 2 + i) * 2 + half] : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    // Lane (half, line) has query `line`, and of each chunk the dimensions from 8 * half on.
    Float8 y[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) y[c] = zero8();
    float top = -1e30f, total = 0.f;
    const std::size_t base = std::size_t(kv) * a.cache.cells;
    for (int tile = from; tile < to; ++tile) {
        Float8 score = zero8();
        {
            KeyPart k[16];
#pragma unroll
            for (int c = 0; c < 16; ++c) load_key<Q8>(a.cache, base + tile * 16 + line, c, half, k[c]);
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const Half8 key = key_values<Q8>(k[c]), query = load8(&qs[c][lane]);
                score = wmma(key, query, score);
                hold(key), hold(query);
            }
        }
        float s[8], best = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = tile * 16 + half * 8 + i <= a.position ? score[i] * kKeyScale : -1e30f;
            best = fmaxf(best, s[i]);
        }
        best = fmaxf(top, fmaxf(best, __shfl_xor(best, 16, 32)));
        if (__ballot(best > top)) {
            const float keep = __expf(top - best);
            total *= keep;
#pragma unroll
            for (int c = 0; c < 16; ++c) y[c] *= keep;
            top = best;
        }
        Half8 p;
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e = s[i] > -1e29f ? __expf(s[i] - top) : 0.f;
            p[i] = static_cast<_Float16>(e);
            sum += e;
        }
        total += sum + __shfl_xor(sum, 16, 32);
        const std::size_t first = base + tile * 16 + half * 8;
        uint4 v[16];
        Half8 scales[8];
#pragma unroll
        for (int c = 0; c < 16; ++c) v[c] = load_value<Q8>(a.cache, first, c * 16 + line);
#pragma unroll
        for (int g = 0; g < 8; ++g) scales[g] = value_scales<Q8>(a.cache, first, g);
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const Half8 value = value_values<Q8>(v[c], scales[c / 2]);
            y[c] = wmma(value, p, y[c]);
            hold(value);
        }
        hold(p);
    }
    const auto place = [&](int s, int h) __attribute__((always_inline)) { return partial + ((std::size_t(kv) * parts + s) * share + h) * kPartial; };
    if (line < share) {
        float* mine = place(part, line);
#pragma unroll
        for (int c = 0; c < 16; ++c) *reinterpret_cast<Float8*>(mine + c * 16 + half * 8) = y[c];
        if (!half) mine[kHeadDim] = top, mine[kHeadDim + 1] = total;
    }
    if (!ends_last(&counters[kv], gridDim.x, last)) return;
    __syncthreads();
    // A wave a head, eight dimensions a lane.
    for (int h = wave; h < share; h += 8) {
        constexpr int kAtOnce = 8;
        float most = -1e30f, sum = 0.f, o[8] = {};
        for (int s = lane; s < parts; s += 32) most = fmaxf(most, place(s, h)[kHeadDim]);
        most = wave_max(most);
        for (int s = 0; s < parts; s += kAtOnce) {
            float ends[kAtOnce][2], v[kAtOnce][8];
#pragma unroll
            for (int i = 0; i < kAtOnce; ++i) {
                const float* p = place(s + i, h);
                const float2 e = *reinterpret_cast<const float2*>(p + kHeadDim);
                ends[i][0] = e.x, ends[i][1] = e.y;
                __builtin_memcpy(v[i], reinterpret_cast<const float4*>(p + lane * 8), 32);
            }
#pragma unroll
            for (int i = 0; i < kAtOnce; ++i) {
                const float w = __expf(ends[i][0] - most);
                sum = fmaf(w, ends[i][1], sum);
#pragma unroll
                for (int c = 0; c < 8; ++c) o[c] = fmaf(w, v[i][c], o[c]);
            }
        }
        const float inverse = 1.f / sum;
        const std::size_t head = kv * share + h;
        const float* gate = a.qg + (head * 2 + 1) * kHeadDim + lane * 8;
#pragma unroll
        for (int c = 0; c < 8; ++c) out[head * kHeadDim + lane * 8 + c] = o[c] * inverse * sigmoid(gate[c]);
    }
}

// ---- Router and experts ----

// A wave computes one logit. The last workgroup picks the experts and finds their weights.
__global__ __launch_bounds__(256) void k_route(const Router r, const float* __restrict__ x, int E) {
    __shared__ int ids[32];
    __shared__ bool last;
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row <= r.experts) {
        const float* w = r.w + std::size_t(row) * E;
        float sum = 0.f;
        for (int from = 0; from < E; from += 1024) {
            float4 v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = from + 128 * i < E ? *reinterpret_cast<const float4*>(w + from + 128 * i + 4 * lane) : make_float4(0, 0, 0, 0);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (from + 128 * i >= E) break;
                const float4 in = *reinterpret_cast<const float4*>(x + from + 128 * i + 4 * lane);
                sum += v[i].x * in.x + v[i].y * in.y + v[i].z * in.z + v[i].w * in.w;
            }
        }
        sum = wave_sum(sum);
        if (!lane) r.logits[row] = sum;
    }
    if (!ends_last(r.counter, gridDim.x, last)) return;
    __syncthreads();
    if (threadIdx.x < 32) {
        int id;
        float weight;
        choose(r.logits, r.experts, r.top, id, weight);
        if (lane < r.top) r.weights[lane] = weight;
        else if (lane == r.top) r.weights[lane] = sigmoid(r.logits[r.experts]);
        ids[lane] = id;
    }
    __syncthreads();
    std::uint32_t absent = 0;
    if (threadIdx.x < 32) {
        Pick pick{};
        if (lane < r.top) {
            const auto index = std::uint32_t(r.layer) * r.experts + ids[lane];
            const std::uint64_t entry = r.table[index];
            if (entry & kOutside) {
                for (std::uint32_t n; (n = atomicAdd(r.taken, 1u)) < std::uint32_t(r.spare_count);) {
                    const Spare s = r.spares[n];
                    if (s.layer == r.layer) continue;
                    r.table[s.index] = s.home;
                    r.table[index] = s.slot;
                    r.taken_by[n] = std::int32_t(index);
                    pick.fill = reinterpret_cast<std::uint8_t*>(s.slot);
                    break;
                }
            }
            pick.read = reinterpret_cast<const std::uint8_t*>(entry & ~kOutside);
            r.picks[lane] = pick;
            if (r.log) r.log->ids[lane] = ids[lane];
        }
        absent = std::uint32_t(__ballot(lane < r.top && !pick.read));
    }
    if (!r.log) return;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x) return;
    r.log->absent = absent;
    __threadfence_system();
    *reinterpret_cast<volatile std::uint32_t*>(&r.log->sequence) = r.sequence;
}

__device__ __forceinline__ const std::uint8_t* source(const Pick& p, const std::uint64_t* answers, int k) {
    return p.read ? p.read : reinterpret_cast<const std::uint8_t*>(answers[k]);
}
// Bytes [at, at + bytes) of a record, on the way into its slot.
__device__ __forceinline__ void copy_in(const Pick& p, const std::uint64_t* answers, int k, std::size_t at, std::size_t bytes) {
    const auto* from = reinterpret_cast<const uint4*>(source(p, answers, k) + at);
    auto* to = reinterpret_cast<uint4*>(p.fill + at);
    const int n = int(bytes / 16);
    for (int i = threadIdx.x; i < n; i += 256) to[i] = from[i];
}

template<bool Wide> __global__ __launch_bounds__(256) void k_experts_up(const Experts e, const Pick* __restrict__ picks, const std::uint64_t* __restrict__ answers,
                                                    const float* __restrict__ x, float* __restrict__ hidden, int E, int each) {
    constexpr int kEach = 8 * kRows;
    __shared__ std::uint32_t codes[Wide ? kCodebook : 1];
    const int k = min(int(blockIdx.x) / each, e.top), group = blockIdx.x - k * each;
    Matrix gate = e.shared_gate, up = e.shared_up;
    if (k < e.top) {
        const Pick pick = picks[k];
        if (pick.fill) {
            const auto gate_row = rdna4::kernels::row_bytes(e.gate_type, E), up_row = rdna4::kernels::row_bytes(e.up_type, E);
            copy_in(pick, answers, k, group * kEach * gate_row, kEach * gate_row);
            copy_in(pick, answers, k, e.up_at + group * kEach * up_row, kEach * up_row);
            __threadfence();
            __syncthreads();
        }
        const auto* record = pick.fill ? pick.fill : source(pick, answers, k);
        gate = {record, e.ff, e.gate_type};
        up = {record + e.up_at, e.ff, e.up_type};
    }
    swiglu<Wide>(gate, up, group, x, E, hidden + std::size_t(k) * e.widest(), codes);
}

template<int Lanes, bool Wide>
__global__ __launch_bounds__(256) void k_experts_down(const Experts e, const Pick* __restrict__ picks, const std::uint64_t* __restrict__ answers,
                                                      const float* __restrict__ hidden, float* __restrict__ rows, const float* __restrict__ weights, int E,
                                                      const Tail tail) {
    constexpr int kEach = group_rows(Lanes);
    __shared__ std::uint32_t codes[Wide ? kCodebook : 1];
    __shared__ float shared[8];
    __shared__ bool last;
    const int k = blockIdx.y, group = blockIdx.x;
    Matrix down = e.shared_down;
    if (k < e.top) {
        const Pick pick = picks[k];
        if (pick.fill) {
            const auto row = rdna4::kernels::row_bytes(e.down_type, e.ff);
            copy_in(pick, answers, k, e.down_at + group * kEach * row, kEach * row);
            __threadfence();
            __syncthreads();
        }
        down = {(pick.fill ? pick.fill : source(pick, answers, k)) + e.down_at, E, e.down_type};
    }
    gemv<Lanes, Wide>(down, group, hidden + std::size_t(k) * e.widest(), k < e.top ? e.ff : e.shared_ff, rows + std::size_t(k) * E, codes);
    if (!ends_last(tail.counter, gridDim.x * gridDim.y, last)) return;
    __syncthreads();
    const volatile float* all = rows;
    add_norm(tail, E, shared, [&](int i) __attribute__((always_inline)) {
        float sum = 0.f;
        for (int n = 0; n <= e.top; ++n) sum = fmaf(weights[n], all[std::size_t(n) * E + i], sum);
        return sum;
    });
}

// ---- The choice of a token ----

template<class Get> __device__ __forceinline__ Best group_best(Get get, int count, Best* shared) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    float value = kLowest;
    int id = 0x7fffffff, bad = 0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const Best b = get(i);
        bad |= int(b.bad) | int((__float_as_uint(b.logit) & 0x7f800000u) == 0x7f800000u);
        better(value, id, b.logit, b.id);
    }
    const auto reduce = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float v = __shfl_xor(value, o, 32);
            const int i = __shfl_xor(id, o, 32);
            bad |= __shfl_xor(bad, o, 32);
            better(value, id, v, i);
        }
    };
    reduce();
    if (!lane) shared[wave] = {id, value, std::uint32_t(bad)};
    __syncthreads();
    value = lane < 8 ? shared[lane].logit : kLowest;
    id = lane < 8 ? shared[lane].id : 0x7fffffff;
    bad = lane < 8 ? int(shared[lane].bad) : 0;
    reduce();
    return {id, value, std::uint32_t(bad)};
}
__global__ __launch_bounds__(256) void k_argmax_parts(const float* __restrict__ logits, int n, Best* __restrict__ out) {
    __shared__ __align__(16) char room[8 * sizeof(Best)];
    const int length = (n + kBestParts - 1) / kBestParts, from = blockIdx.x * length;
    const Best b = group_best([&](int i) __attribute__((always_inline)) { return Best{from + i, logits[from + i], 0}; },
                              max(0, min(length, n - from)), reinterpret_cast<Best*>(room));
    if (!threadIdx.x) out[blockIdx.x] = b;
}
__global__ __launch_bounds__(256) void k_argmax(const Best* __restrict__ parts, Best* __restrict__ out) {
    __shared__ __align__(16) char room[8 * sizeof(Best)];
    const Best b = group_best([&](int i) __attribute__((always_inline)) { return parts[i]; }, kBestParts, reinterpret_cast<Best*>(room));
    if (!threadIdx.x) *out = b;
}
__global__ __launch_bounds__(256) void k_candidates(const float* __restrict__ logits, int n, const Best* __restrict__ best, float gap,
                                                    std::uint32_t* __restrict__ counter, std::int32_t* __restrict__ out, int capacity) {
    const float limit = best->logit - gap;
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n + lane; i += gridDim.x * blockDim.x) {
        const float v = i < n ? logits[i] : kLowest;
        const std::uint32_t hits = std::uint32_t(__ballot(v >= limit));
        if (!hits) continue;
        std::uint32_t at = 0;
        if (!lane) at = atomicAdd(counter, std::uint32_t(__popc(hits)));
        at = std::uint32_t(__shfl(int(at), 0, 32)) + std::uint32_t(__popc(hits & ((1u << lane) - 1u)));
        if ((hits >> lane & 1) && at < std::uint32_t(capacity)) {
            out[2 * at] = i;
            out[2 * at + 1] = int(__float_as_uint(v));
        }
    }
}

} // namespace

void launch_begin(hipStream_t s, const Begin& b, const Tail& t, int E) {
    if (b.table.w && slices_only(b.table.type)) k_begin<true><<<1, 256, 0, s>>>(b, t, E);
    else k_begin<false><<<1, 256, 0, s>>>(b, t, E);
    launched("embedding");
}
void launch_embed(hipStream_t s, const Matrix& table, const std::int32_t* tokens, float* x, int M, int E) {
    if (slices_only(table.type)) k_embed<true><<<M, 256, 0, s>>>(table, tokens, x, E);
    else k_embed<false><<<M, 256, 0, s>>>(table, tokens, x, E);
    launched("embedding");
}
void launch_gemv(hipStream_t s, const GemvPart* parts, int count, const float* x, int cols, const Tail& tail) {
    GemvArgs a{};
    int all = 0;
    bool wide = false;
    for (int i = 0; i < count; ++i) {
        a.part[i] = parts[i];
        a.end[i] = all += groups(parts[i].m.rows, group_rows(32));
        wide |= slices_only(parts[i].m.type);
    }
    a.x = x;
    a.cols = cols;
    a.tail = tail;
    if (wide) k_gemv<true><<<all, 256, 0, s>>>(a);
    else k_gemv<false><<<all, 256, 0, s>>>(a);
    launched("matrix product");
}
void launch_swiglu(hipStream_t s, const Matrix& gate, const Matrix& up, const float* x, float* y, int cols) {
    const int all = groups(gate.rows, group_rows(32));
    if (slices_only(gate.type) || slices_only(up.type)) k_swiglu<true><<<all, 256, 0, s>>>(gate, up, x, y, cols);
    else k_swiglu<false><<<all, 256, 0, s>>>(gate, up, x, y, cols);
    launched("feed-forward block");
}
void launch_delta(hipStream_t s, const Delta& d, const float* qkvz, const float* ab, float* out, int position) {
    k_delta<<<d.heads, 256, 0, s>>>(d, qkvz, ab, out, position);
    launched("linear attention");
}
void launch_store(hipStream_t s, const Store& a, int M) {
    const int all = groups(M * (a.heads + a.cache.kv_heads), 8);
    if (a.cache.q8) k_store<true><<<all, 256, 0, s>>>(a, M);
    else k_store<false><<<all, 256, 0, s>>>(a, M);
    launched("attention cache");
}
void launch_attention(hipStream_t s, const Attention& a, float* partial, std::uint32_t* counters, float* out) {
    const int parts = std::min(kMaxParts, a.position / 32 + 1);
    const dim3 grid(groups(parts, 8), a.cache.kv_heads);
    if (a.cache.q8) k_attention<true><<<grid, 256, 0, s>>>(a, partial, counters, out);
    else k_attention<false><<<grid, 256, 0, s>>>(a, partial, counters, out);
    launched("attention");
}
void launch_route(hipStream_t s, const Router& r, const float* x, int E) {
    k_route<<<groups(r.experts + 1, 8), 256, 0, s>>>(r, x, E);
    launched("router");
}
void launch_experts_up(hipStream_t s, const Experts& e, const Pick* picks, const std::uint64_t* answers, const float* x, float* hidden, int E) {
    const int each = groups(e.ff, group_rows(32));
    const int all = each * e.top + groups(e.shared_ff, group_rows(32));
    if (slices_only(e.gate_type) || slices_only(e.up_type) || slices_only(e.shared_gate.type) || slices_only(e.shared_up.type))
        k_experts_up<true><<<all, 256, 0, s>>>(e, picks, answers, x, hidden, E, each);
    else k_experts_up<false><<<all, 256, 0, s>>>(e, picks, answers, x, hidden, E, each);
    launched("experts");
}
void launch_experts_down(hipStream_t s, const Experts& e, const Pick* picks, const std::uint64_t* answers, const float* hidden, float* rows,
                         const float* weights, int E, const Tail& tail) {
    // Spread the rows of both widths over as many lanes as the wider one needs.
    const int lanes = lanes_for(e.widest());
    const dim3 grid(groups(E, group_rows(lanes)), e.top + 1);
    const auto run = [&]<bool Wide>() {
        if (lanes == 32) k_experts_down<32, Wide><<<grid, 256, 0, s>>>(e, picks, answers, hidden, rows, weights, E, tail);
        else if (lanes == 16) k_experts_down<16, Wide><<<grid, 256, 0, s>>>(e, picks, answers, hidden, rows, weights, E, tail);
        else k_experts_down<8, Wide><<<grid, 256, 0, s>>>(e, picks, answers, hidden, rows, weights, E, tail);
    };
    if (slices_only(e.down_type) || slices_only(e.shared_down.type)) run.operator()<true>();
    else run.operator()<false>();
    launched("experts");
}
void launch_argmax(hipStream_t s, const float* logits, int n, Best* scratch, Best* out) {
    k_argmax_parts<<<kBestParts, 256, 0, s>>>(logits, n, scratch);
    k_argmax<<<1, 256, 0, s>>>(scratch, out);
    launched("token choice");
}
void launch_candidates(hipStream_t s, const float* logits, int n, const Best* best, float gap, std::uint32_t* counter, std::int32_t* out, int capacity) {
    k_candidates<<<128, 256, 0, s>>>(logits, n, best, gap, counter, out, capacity);
    launched("token choice");
}

} // namespace q35::gpu
