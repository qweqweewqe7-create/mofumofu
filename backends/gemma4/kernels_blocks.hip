#include "kernels_blocks.hpp"

#include "../qwen4exp/multiply.hpp"
#include "../qwen4exp/readable.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace g4 {
namespace {
using namespace qx;

constexpr int kLanes = 8, kRows = 256 / kLanes; // Lanes a row, rows a workgroup.
constexpr int kMostCodes = 1024;

struct Part {
    const uint8_t* w;
    float* y;
    int n;
    unsigned end; // Workgroups up to the last of this matrix.
    ExpertFormat format;
};
struct Parts {
    Part p[4];
};

// sum[m] += this lane's share of row `row` of w times row m of x.
template <int M>
__device__ __forceinline__ void add_row(const Part& part, int row, const Act* x, int K, uint32_t* codes, float (&sum)[M]) {
    with_format(part.format, [&]<class Format>(Format) __attribute__((always_inline)) {
        auto& book = reinterpret_cast<Codes<Format>&>(*codes);
        if constexpr (Coded<Format>) static_assert(Format::kCodes <= kMostCodes);
        book.load();
        if (row >= part.n) return;
        const auto* from = part.w + size_t(row) * (size_t(K) * kSuper<Format> / 256);
        for (int slice = threadIdx.x % kLanes; slice < K / kSlice; slice += kLanes) {
            Slice<Format::kParts> s;
            read_slice<Format>(from, slice, s, book);
            for (int m = 0; m < M; ++m) sum[m] += slice_dot<Format>(s, slice, x + size_t(m) * (K / 32));
        }
    });
    for (int m = 0; m < M; ++m)
        for (int d = 1; d < kLanes; d *= 2) sum[m] += __shfl_xor(sum[m], d, 32);
}

template <int M>
__global__ __launch_bounds__(256) void k_block_rows(Parts parts, const Act* __restrict__ x, int K) {
    __shared__ uint32_t codes[kMostCodes];
    int p = 0;
    unsigned begin = 0;
    while (blockIdx.x >= parts.p[p].end) begin = parts.p[p++].end;
    const Part part = parts.p[p];
    const int row = int(blockIdx.x - begin) * kRows + threadIdx.x / kLanes;
    float sum[M] = {};
    add_row<M>(part, row, x, K, codes, sum);
    if (threadIdx.x % kLanes || row >= part.n) return;
    for (int m = 0; m < M; ++m) part.y[size_t(m) * part.n + row] = sum[m];
}

template <int M>
__global__ __launch_bounds__(256) void k_block_glu(Part gate, Part up, const Act* __restrict__ x, Act* __restrict__ out, int K, bool silu_gate) {
    __shared__ uint32_t codes[kMostCodes];
    __shared__ float h[M][kRows];
    static_assert(kRows == 32);
    const int at = threadIdx.x / kLanes, row = blockIdx.x * kRows + at;
    float g[M] = {}, u[M] = {};
    add_row<M>(gate, row, x, K, codes, g);
    __syncthreads(); // The codebook of the other matrix may take the place of this one.
    add_row<M>(up, row, x, K, codes, u);
    if (threadIdx.x % kLanes == 0)
        for (int m = 0; m < M; ++m) {
            const float v = g[m];
            const float f = silu_gate ? silu(v) : 0.5f * v * (1.0f + tanhf(0.7978845608f * v * (1.0f + 0.044715f * v * v)));
            h[m][at] = f * u[m];
        }
    __syncthreads();
    if (const int m = threadIdx.x >> 5; m < M) store_act(h[m][threadIdx.x & 31], out[size_t(m) * (gate.n / 32) + blockIdx.x]);
}

__device__ __forceinline__ const uint16_t* input_row(const uint16_t* x, size_t m, int K) { return x + m * K; }
__device__ __forceinline__ ActRow input_row(const Act* x, size_t m, int K) { return {x + m * (K / 32)}; }

template <typename Format, typename Input>
__global__ __launch_bounds__(256) void k_block_tiles(const uint8_t* __restrict__ w, const Input* __restrict__ x, float* __restrict__ y, int M, int N, int K) {
    __shared__ Inputs xs;
    __shared__ Columns ws;
    __shared__ Codes<Format> codes;
    codes.load();
    const int m0 = blockIdx.y * kTileRows, first = blockIdx.x * kColumns, rows = min(kTileRows, M - m0), columns = min(kColumns, N - first);
    const auto sum = multiply(BlockRows<Format>{w, size_t(K) * kSuper<Format> / 256, &codes}, [&](int m) { return input_row(x, size_t(m0) + m, K); },
                              [&](int c) { return first + c; }, K, rows, columns, xs, ws);
    each_sum(sum, [&](int m, int c, float v) {
        if (m < rows && c < columns) y[size_t(m0 + m) * N + first + c] = v;
    });
}

template <typename Format>
__global__ __launch_bounds__(64) void k_block_embed(const uint8_t* __restrict__ table, int first, int count, int K, const int* __restrict__ tokens,
                                                    float scale, float* __restrict__ out) {
    __shared__ Codes<Format> codes;
    codes.load();
    const int token = tokens[blockIdx.x] - first;
    auto* to = out + size_t(blockIdx.x) * K;
    if (token < 0 || token >= count) { // On the other GPU.
        for (int i = threadIdx.x; i < K; i += 64) to[i] = 0;
        return;
    }
    const auto* row = table + size_t(token) * (size_t(K) * kSuper<Format> / 256);
    for (int i = threadIdx.x; i < K / kSlice; i += 64) {
        Slice<Format::kParts> s;
        read_slice<Format>(row, i, s, codes);
        for (int p = 0; p < Format::kParts; ++p) {
            const int at = Format::block(i, p) * 32 + Format::word(i, p) * 4;
            for (int k = 0; k < kSlice / Format::kParts; ++k) {
                float v = s.scale[p] * float(int8_t(s.q[p][k / 4] >> k % 4 * 8));
                if constexpr (Format::kOffset) v += s.offset[p];
                to[at + k] = v * scale;
            }
        }
    }
}

// ---- Tiles on the FP8 matrix units ----
// v_wmma_f32_16x16x16_fp8_fp8 runs at twice the FP16 rate. x comes as E4M3 codes with one scale for 128 values of a row
// (k_e4m3_rows, once per call rather than once per tile). A workgroup multiplies 128 rows of x with 128 rows of w, 128 values
// of a row at a time: two slices, which threads t and t ^ 1 read and expand to FP32 as BlockRows does for FP16, then encode
// as E4M3 with the larger amax of the two (one scale for the 128 values of a row of w, swapped between the two lanes). Each
// stage of 128 lies in one group of x for every format: a slice covers 64 values in one group, and the two of a stage the
// same one. Eight waves of 64 x 32 sums; one rescale a stage. A 16-byte piece c of a 128-byte row of the LDS lies at
// c ^ ((row >> 1) & 7), so the 16 rows of a fragment load without bank conflicts.
constexpr float kE4m3Max = 448.f;      // The largest finite E4M3 value; cvt_pk_fp8 saturates larger ones to it.
constexpr float kE4m3MinAmax = 1e-30f; // Below it a group counts as zero: kE4m3Max / amax stays finite, nothing is NaN (non-finite inputs propagate per IEEE-754).
constexpr int kE4m3Group = 128;        // Values of a row of x with one scale.
constexpr int kTiles8 = 128;           // Rows of x and of w a workgroup takes.
__device__ __forceinline__ float e4m3_inv(float amax) { return amax > kE4m3MinAmax ? kE4m3Max / amax : 0.f; }
__device__ __forceinline__ float e4m3_unit(float amax) { return amax > kE4m3MinAmax ? amax / kE4m3Max : 0.f; }
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int low = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return uint32_t(__builtin_amdgcn_cvt_pk_fp8_f32(c, d, low, true));
#else
    (void)a, (void)b, (void)c, (void)d;
    return 0;
#endif
}
using E4m3Pair = __attribute__((__vector_size__(2 * sizeof(int)))) int;
__device__ __forceinline__ Float8v wmma_e4m3(E4m3Pair a, E4m3Pair b, const Float8v& c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a, (void)b;
    return c;
#endif
}
__device__ __forceinline__ E4m3Pair load_e4m3(const uint8_t* p) {
    E4m3Pair v;
    __builtin_memcpy(&v, p, 8);
    return v;
}
__device__ __forceinline__ int e4m3_piece(int row, int c) { return (c ^ ((row >> 1) & 7)) * 16; }

struct E4m3Rows {
    uint8_t* q;   // [M][K] codes
    float* scale; // [M][groups]: value = code * scale
};
size_t e4m3_codes_bytes(int M, int K) { return (size_t(M) * size_t(K) + 255) / 256 * 256; }
int e4m3_groups(int K) { return (K + kE4m3Group - 1) / kE4m3Group; }
E4m3Rows e4m3_rows(void* scratch, int M, int K) {
    auto* p = static_cast<uint8_t*>(scratch);
    return {p, reinterpret_cast<float*>(p + e4m3_codes_bytes(M, K))};
}

// A wave a group: four values a lane. The last group of a row of 64 more than a multiple of 128 has zeros after them.
__global__ __launch_bounds__(256) void k_e4m3_rows(const uint16_t* __restrict__ x, E4m3Rows out, int M, int K, int G) {
    const int lane = threadIdx.x & 31;
    const size_t id = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (id >= size_t(M) * size_t(G)) return;
    const size_t r = id / size_t(G);
    const int g = int(id % size_t(G)), c = g * kE4m3Group + lane * 4;
    float v[4] = {}, amax = 0.f;
    if (c < K) {
        _Float16 h[4];
        __builtin_memcpy(h, reinterpret_cast<const uint2*>(x + r * size_t(K) + size_t(c)), 8);
        for (int i = 0; i < 4; ++i) v[i] = float(h[i]), amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = wave_max(amax);
    const float inv = e4m3_inv(amax);
    if (c < K) *reinterpret_cast<uint32_t*>(out.q + r * size_t(K) + size_t(c)) = e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    if (!lane) out.scale[r * size_t(G) + size_t(g)] = e4m3_unit(amax);
}

template <typename Format>
__global__ __launch_bounds__(256) void k_block_tiles8(const uint8_t* __restrict__ w, const uint8_t* __restrict__ xq, const float* __restrict__ xsc,
                                                      float* __restrict__ y, int M, int N, int K) {
    __shared__ Codes<Format> codes;
    __shared__ alignas(16) uint8_t xs[kTiles8][128];
    __shared__ alignas(16) uint8_t ws[kTiles8][128];
    __shared__ float x_unit[kTiles8], w_unit[kTiles8];
    codes.load();
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, li = lane & 15, lh = lane >> 4, wm = wave >> 2, wn = wave & 3;
    const int m0 = blockIdx.y * kTiles8, n0 = blockIdx.x * kTiles8, rows = min(kTiles8, M - m0), cols = min(kTiles8, N - n0);
    const int slices = K / kSlice, stages = (slices + 1) / 2, G = (K + kE4m3Group - 1) / kE4m3Group;
    const size_t row_bytes = size_t(K) * kSuper<Format> / 256;
    // Thread t loads row t >> 1 of both tiles, slice 2 stage + (t & 1) of it.
    const int at = t >> 1, side = t & 1;
    const uint8_t* w_row = at < cols ? w + size_t(n0 + at) * row_bytes : nullptr;
    const uint8_t* x_row = at < rows ? xq + size_t(m0 + at) * size_t(K) : nullptr;
    constexpr int count = kSlice / Format::kParts;
    Float8v acc[4][2];
    for (auto& a : acc)
        for (auto& b : a) b = Float8v(0.f);
    for (int stage = 0; stage < stages; ++stage) {
        const int slice = 2 * stage + side;
        const bool live = slice < slices;
        {
            float v[kSlice];
            float amax = 0.f;
            if (w_row && live) {
                Slice<Format::kParts> s;
                read_slice<Format>(w_row, slice, s, codes);
#pragma unroll
                for (int p = 0; p < Format::kParts; ++p) {
                    // q + 128 as an unsigned byte: one conversion a value.
                    const float d = s.scale[p], least = (Format::kOffset ? s.offset[p] : 0.f) - 128.f * d;
#pragma unroll
                    for (int i = 0; i < count; ++i) {
                        const uint32_t u = (s.q[p][i / 4] ^ 0x80808080u) >> (i % 4 * 8) & 255u;
                        v[p * count + i] = fmaf(float(u), d, least);
                        amax = fmaxf(amax, fabsf(v[p * count + i]));
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < kSlice; ++i) v[i] = 0.f;
            }
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32)); // The other slice of the row.
            const float inv = e4m3_inv(amax);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 q;
                q.x = e4m3x4(v[16 * c + 0] * inv, v[16 * c + 1] * inv, v[16 * c + 2] * inv, v[16 * c + 3] * inv);
                q.y = e4m3x4(v[16 * c + 4] * inv, v[16 * c + 5] * inv, v[16 * c + 6] * inv, v[16 * c + 7] * inv);
                q.z = e4m3x4(v[16 * c + 8] * inv, v[16 * c + 9] * inv, v[16 * c + 10] * inv, v[16 * c + 11] * inv);
                q.w = e4m3x4(v[16 * c + 12] * inv, v[16 * c + 13] * inv, v[16 * c + 14] * inv, v[16 * c + 15] * inv);
                *reinterpret_cast<uint4*>(&ws[at][e4m3_piece(at, 4 * side + c)]) = q;
            }
            if (!side) w_unit[at] = e4m3_unit(amax);
        }
        {
            uint4 q[4] = {};
            if (x_row && live)
#pragma unroll
                for (int r = 0; r < 4; ++r) q[r] = *reinterpret_cast<const uint4*>(x_row + BlockRows<Format>::run(slice, r));
#pragma unroll
            for (int r = 0; r < 4; ++r) *reinterpret_cast<uint4*>(&xs[at][e4m3_piece(at, 4 * side + r)]) = q[r];
            if (!side) x_unit[at] = x_row ? xsc[size_t(m0 + at) * size_t(G) + size_t(stage)] : 0.f;
        }
        __syncthreads();
        Float8v part[4][2];
        for (auto& a : part)
            for (auto& b : a) b = Float8v(0.f);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            E4m3Pair a[4], b[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = wm * 64 + i * 16 + li;
                a[i] = load_e4m3(&xs[row][e4m3_piece(row, k) + lh * 8]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = wn * 32 + j * 16 + li;
                b[j] = load_e4m3(&ws[col][e4m3_piece(col, k) + lh * 8]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) part[i][j] = wmma_e4m3(a[i], b[j], part[i][j]);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float wu = w_unit[wn * 32 + j * 16 + li];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int l = 0; l < 8; ++l) acc[i][j][l] = fmaf(part[i][j][l], wu * x_unit[wm * 64 + i * 16 + lh * 8 + l], acc[i][j][l]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int m = wm * 64 + i * 16 + lh * 8 + l, c = wn * 32 + j * 16 + li;
                if (m < rows && c < cols) y[size_t(m0 + m) * size_t(N) + size_t(n0 + c)] = acc[i][j][l];
            }
}

ExpertFormat format_of(GGMLType type, int K) {
    ExpertFormat f;
    if (!reads_blocks(type, K) || !expert_format(uint32_t(type), f))
        throw std::invalid_argument("no kernel for rows of " + std::to_string(K) + " " + ggml_type_name(type) + " weights");
    return f;
}
void check(const char* what) {
    if (const auto e = hipGetLastError(); e != hipSuccess) throw std::runtime_error(std::string("blocks ") + what + ": " + hipGetErrorString(e));
}
// run<M>() for the M of a step.
template <class Run>
void with_rows(int M, Run&& run) {
    if (M < 1 || M > kBlockRows) throw std::invalid_argument("blocks: rows of a step");
    [&]<int... N>(std::integer_sequence<int, N...>) { ((M == N + 1 ? run.template operator()<N + 1>() : void()), ...); }(std::make_integer_sequence<int, kBlockRows>{});
}
template <typename Input>
void tiles(hipStream_t s, GGMLType type, const void* w, const Input* x, float* y, int M, int N, int K) {
    const dim3 grid(groups(N, kColumns), groups(M, kTileRows));
    with_format(format_of(type, K), [&]<class Format>(Format) { k_block_tiles<Format, Input><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(w), x, y, M, N, K); });
    check("tiles");
}
} // namespace

bool reads_blocks(GGMLType type, int32_t K) {
    return K > 0 && K % kSlice == 0 && qx::reads_experts(uint32_t(type)) && rdna4::kernels::row_size(uint32_t(type), K);
}
void launch_block_rows(hipStream_t s, const BlockMatrix* w, int count, const block_q8_1* x, int32_t M, int32_t K) {
    if (count < 1 || count > 4) throw std::invalid_argument("blocks: matrices of a step");
    Parts parts{};
    unsigned end = 0;
    for (int i = 0; i < count; ++i) {
        end += unsigned(groups(w[i].N, kRows));
        parts.p[i] = {static_cast<const uint8_t*>(w[i].w), w[i].y, w[i].N, end, format_of(w[i].type, K)};
    }
    with_rows(M, [&]<int Rows>() { k_block_rows<Rows><<<end, 256, 0, s>>>(parts, x, K); });
    check("rows");
}
void launch_block_glu(hipStream_t s, GGMLType gate_type, const void* gate, GGMLType up_type, const void* up, const block_q8_1* x, block_q8_1* out,
                      int32_t M, int32_t N, int32_t K, bool silu_gate) {
    if (N % kRows) throw std::invalid_argument("blocks: width of the activations");
    const Part g{static_cast<const uint8_t*>(gate), nullptr, N, 0, format_of(gate_type, K)}, u{static_cast<const uint8_t*>(up), nullptr, N, 0, format_of(up_type, K)};
    with_rows(M, [&]<int Rows>() { k_block_glu<Rows><<<N / kRows, 256, 0, s>>>(g, u, x, out, K, silu_gate); });
    check("activations");
}
void launch_block_tiles(hipStream_t s, GGMLType type, const void* w, const uint16_t* x, float* y, int32_t M, int32_t N, int32_t K) { tiles(s, type, w, x, y, M, N, K); }
void launch_block_tiles(hipStream_t s, GGMLType type, const void* w, const block_q8_1* x, float* y, int32_t M, int32_t N, int32_t K) { tiles(s, type, w, x, y, M, N, K); }
bool reads_blocks_fp8(GGMLType type, int32_t K) { return reads_blocks(type, K); }
size_t block_tiles_fp8_bytes(int32_t M, int32_t K) {
    if (M <= 0 || K <= 0) return 0;
    return e4m3_codes_bytes(M, K) + size_t(M) * size_t(e4m3_groups(K)) * sizeof(float);
}
void launch_block_tiles_fp8(hipStream_t s, GGMLType type, const void* w, const uint16_t* x, float* y, int32_t M, int32_t N, int32_t K, void* scratch) {
    if (M <= 0 || N <= 0) throw std::invalid_argument("blocks FP8: rows of the product");
    if (!scratch || reinterpret_cast<std::uintptr_t>(scratch) % 256) throw std::invalid_argument("blocks FP8: scratch of block_tiles_fp8_bytes(M, K), 256-byte aligned");
    const ExpertFormat f = format_of(type, K);
    const int G = e4m3_groups(K);
    const E4m3Rows rows = e4m3_rows(scratch, M, K);
    k_e4m3_rows<<<unsigned((size_t(M) * size_t(G) + 7) / 8), 256, 0, s>>>(x, rows, M, K, G);
    const dim3 grid(groups(N, kTiles8), groups(M, kTiles8));
    with_format(f, [&]<class Format>(Format) { k_block_tiles8<Format><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(w), rows.q, rows.scale, y, M, N, K); });
    check("FP8 tiles");
}
void launch_block_embed(hipStream_t s, GGMLType type, const void* w, int32_t first, int32_t count, int32_t K, const int32_t* tokens, int32_t M, float scale, float* out) {
    with_format(format_of(type, K), [&]<class Format>(Format) { k_block_embed<Format><<<M, 64, 0, s>>>(static_cast<const uint8_t*>(w), first, count, K, tokens, scale, out); });
    check("embedding");
}
} // namespace g4
