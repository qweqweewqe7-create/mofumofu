#include "block_experts.hpp"

#include "../qwen4exp/multiply.hpp"

#include <stdexcept>
#include <string>

namespace g4moe::gpu {
namespace {
using namespace qx;
using rdna4::runtime::fetch, rdna4::runtime::find_expert;

constexpr int kE = 2816, kTop = kDecodeTopK, kLanes = 8, kRows = 256 / kLanes; // Lanes a row, rows a workgroup.
constexpr int kMostRoutes = kMaxDecodeRoutes;
static_assert(kRows == kQK && kMostRoutes <= 32);

struct Record {
    const uint8_t *gate_up, *down, *from; // from: copy the record from there first.
    int count, pad;
    int routes[kMaxDecodeRows];
};
struct Routes {
    Record records[kMostRoutes]; // The different experts of the step.
    int count, pad[3];
    int record[kMostRoutes]; // Of a route.
};
template <typename Format> constexpr size_t row_of(int k) { return size_t(k) * kSuper<Format> / 256; }

__global__ __launch_bounds__(32) void k_block_find(BlockExperts e, const int* __restrict__ ids, Routes* __restrict__ out, int n) {
    const int lane = threadIdx.x, id = lane < n ? ids[lane] : -1;
    unsigned same = 0; // Routes with the same expert, one bit each.
#pragma unroll
    for (int r = 0; r < kMostRoutes; ++r) same |= unsigned(__shfl(id, r, 32) == id) << r;
    const bool leads = id >= 0 && !(same & ((1u << lane) - 1u));
    const unsigned leaders = unsigned(__ballot(leads));
    if (e.cached) {
        if (!lane && !e.layer) *e.cache.taken = 0;
        __threadfence();
        __syncthreads();
        if (lane < n) e.log[e.layer * kMaxDecodeRoutes + lane] = id;
    }
    if (lane < n) out->record[lane] = __popc(leaders & ((1u << (__ffs(same) - 1)) - 1u));
    if (!lane) out->count = __popc(leaders);
    if (!leads) return;
    Record r{};
    if (e.cached) {
        const uint8_t *record = nullptr, *from = nullptr;
        find_expert(e.cache, e.layer, id, record, from);
        r.gate_up = record, r.down = record + e.down_at, r.from = from;
    } else {
        const size_t slot = e.table[id];
        r.gate_up = e.gate_up + slot * e.gate_up_stride, r.down = e.down + slot * e.down_stride;
    }
    r.count = __popc(same);
    for (int i = 0; i < kMaxDecodeRows; ++i, same &= same - 1) r.routes[i] = same ? __ffs(same) - 1 : 0;
    out->records[__popc(leaders & ((1u << lane) - 1u))] = r;
}

__device__ __forceinline__ float row_sum(float v) {
#pragma unroll
    for (int d = 1; d < kLanes; d *= 2) v += __shfl_xor(v, d, 32);
    return v;
}

// 32 activations of all routes of an expert.
template <typename Format>
__global__ __launch_bounds__(256) void k_block_up(const Routes* __restrict__ routes, const Act* __restrict__ x, Act* __restrict__ act) {
    __shared__ Codes<Format> codes;
    __shared__ float h[kRows];
    if (int(blockIdx.y) >= routes->count) return;
    const Record& r = routes->records[blockIdx.y];
    constexpr size_t row = row_of<Format>(kE), up = kExpertFf * row;
    const int part = blockIdx.x, at = threadIdx.x / kLanes;
    fetch(r.gate_up, r.from, part * kRows * row, int(kRows * row));
    fetch(r.gate_up, r.from, part * kRows * row + up, int(kRows * row));
    codes.load();
    __syncthreads();
    const uint8_t* w = r.gate_up + (part * kRows + at) * row;
    for (int i = 0; i < r.count; ++i) {
        const Act* in = x + r.routes[i] / kTop * (kE / kQK);
        float g = 0, u = 0;
        for (int slice = threadIdx.x % kLanes; slice < kE / kSlice; slice += kLanes) {
            Slice<Format::kParts> s;
            read_slice<Format>(w, slice, s, codes);
            g += slice_dot<Format>(s, slice, in);
            read_slice<Format>(w + up, slice, s, codes);
            u += slice_dot<Format>(s, slice, in);
        }
        g = row_sum(g), u = row_sum(u);
        if (threadIdx.x % kLanes == 0) h[at] = 0.5f * g * (1.0f + tanhf(0.7978845608f * g * (1.0f + 0.044715f * g * g))) * u;
        __syncthreads();
        if (threadIdx.x < 32) store_act(h[threadIdx.x], act[r.routes[i] * (kExpertFf / kQK) + part]);
        __syncthreads();
    }
}

// 32 outputs of all tokens.
template <typename Format>
__global__ __launch_bounds__(256) void k_block_down(const Routes* __restrict__ routes, const float* __restrict__ wts, const Act* __restrict__ act,
                                                  float* __restrict__ moe, int M) {
    __shared__ Codes<Format> codes;
    constexpr size_t row = row_of<Format>(kExpertFf);
    constexpr int slices = kExpertFf / kSlice;
    const int out = blockIdx.x * kRows + threadIdx.x / kLanes;
    for (int i = 0; i < routes->count; ++i) {
        const Record& r = routes->records[i];
        if (r.from) fetch(r.down, r.from + (r.down - r.gate_up), blockIdx.x * kRows * row, int(kRows * row));
    }
    codes.load();
    __syncthreads();
    for (int m = 0; m < M; ++m) {
        float sum = 0;
        for (int j = threadIdx.x % kLanes; j < kTop * slices; j += kLanes) {
            const int route = m * kTop + j / slices, slice = j % slices;
            Slice<Format::kParts> s;
            read_slice<Format>(routes->records[routes->record[route]].down + out * row, slice, s, codes);
            sum += wts[route] * slice_dot<Format>(s, slice, act + route * (kExpertFf / kQK));
        }
        sum = row_sum(sum);
        if (threadIdx.x % kLanes == 0) moe[m * kE + out] = sum;
    }
}

template <typename Format>
__global__ __launch_bounds__(256) void k_block_tiles(const uint8_t* __restrict__ W, const int* __restrict__ table, const int* __restrict__ tiles,
                                                   const int* __restrict__ n_tiles, const int* __restrict__ perm, const Act* __restrict__ X, int x_div,
                                                   float* __restrict__ Y, const float* __restrict__ row_scale, int N, int K, size_t stride,
                                                   const uint64_t* __restrict__ where, size_t part) {
    __shared__ Inputs xs;
    __shared__ Columns ws;
    __shared__ Codes<Format> codes;
    __shared__ int rows_of[kTileRows];
    if (int(blockIdx.y) >= *n_tiles) return;
    const int* tile = tiles + blockIdx.y * 4;
    const int e = tile[0], rows = tile[2], first = blockIdx.x * kColumns, columns = min(kColumns, N - first);
    if (where && !where[e]) return;
    const uint8_t* w = where ? reinterpret_cast<const uint8_t*>(where[e]) + part : W + size_t(table[e]) * stride;
    if (threadIdx.x < kTileRows) rows_of[threadIdx.x] = int(threadIdx.x) < rows ? perm[tile[1] + threadIdx.x] : 0;
    codes.load();
    __syncthreads();
    const auto sum = multiply(BlockRows<Format>{w, row_of<Format>(K), &codes}, [&](int m) { return ActRow{X + size_t(rows_of[m] / x_div) * (K / kQK)}; },
                              [&](int c) { return first + c; }, K, rows, columns, xs, ws);
    each_sum(sum, [&](int m, int c, float v) {
        if (m < rows && c < columns) Y[size_t(rows_of[m]) * N + first + c] = v * (row_scale ? row_scale[rows_of[m]] : 1.0f);
    });
}
static_assert(kTileRows == 64); // As the tiles of launch_route_build.

ExpertFormat format_of(uint32_t type) {
    ExpertFormat f;
    if (!expert_format(type, f)) throw std::invalid_argument("Gemma 26B A4B: no expert kernel for GGML type " + std::to_string(type));
    return f;
}
void check(const char* what) {
    if (const auto e = hipGetLastError(); e != hipSuccess) throw std::runtime_error(std::string("Gemma 26B A4B ") + what + ": " + hipGetErrorString(e));
}
} // namespace

std::size_t block_routes_bytes() { return sizeof(Routes); }

void launch_block_experts(hipStream_t s, const BlockExperts& e, const int* ids, const float* wts, const block_q8_1* x, void* scratch,
                          block_q8_1* act, float* moe, int M) {
    if (M < 1 || M > kMaxDecodeRows) throw std::invalid_argument("Gemma 26B A4B: rows of a step");
    auto* routes = static_cast<Routes*>(scratch);
    k_block_find<<<1, 32, 0, s>>>(e, ids, routes, M * kTop);
    with_format(format_of(e.gate_up_type), [&]<class F>(F) { k_block_up<F><<<dim3(kExpertFf / kRows, M * kTop), 256, 0, s>>>(routes, x, act); });
    with_format(format_of(e.down_type), [&]<class F>(F) { k_block_down<F><<<kE / kRows, 256, 0, s>>>(routes, wts, act, moe, M); });
    check("experts");
}

void launch_block_moe_gemm(hipStream_t s, std::uint32_t type, const void* W, const int* table, const int* tiles, const int* n_tiles, int max_tiles,
                           const int* perm, const block_q8_1* X, int x_div, float* Y, const float* row_scale, int N, int K, std::size_t stride,
                           const std::uint64_t* where, std::size_t part) {
    if (max_tiles <= 0) return;
    const dim3 grid(groups(N, kColumns), max_tiles);
    with_format(format_of(type), [&]<class F>(F) {
        k_block_tiles<F><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(W), table, tiles, n_tiles, perm, X, x_div, Y, row_scale, N, K, stride, where, part);
    });
    check("expert tiles");
}
} // namespace g4moe::gpu
