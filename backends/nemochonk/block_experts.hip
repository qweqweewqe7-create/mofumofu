#include "block_experts.hpp"

#include "../qwen4exp/multiply.hpp"

#include <stdexcept>
#include <string>

namespace nc {
namespace {
using namespace qx;
static_assert(kBlockTile == kTileRows);

__device__ __forceinline__ float activation(float x, float clamp) {
    if (x <= 0) return 0;
    const float y = clamp * tanhf(x / clamp);
    return y * y;
}
template <typename Format> constexpr size_t row_bytes(int k) { return size_t(k / 256) * kSuper<Format>; }

// Lane i handles route i, so there are never more routes than lanes.
__global__ __launch_bounds__(128) void k_block_resolve(BlockTable t, const int32_t* __restrict__ ids, const float* __restrict__ weights, int n, int each,
                                                      BlockStep* __restrict__ out) {
    static_assert(kVerifyRoutesMax <= 128);
    __shared__ int id[kVerifyRoutesMax], lead[kVerifyRoutesMax]; // lead: the first route of the same expert.
    __shared__ uint64_t at[kVerifyRoutesMax];
    const int i = threadIdx.x;
    if (i < n) {
        const int e = ids[i];
        id[i] = e;
        at[i] = t.records[e];
        t.host_ids[i] = e;
    }
    __syncthreads();
    if (i < n) {
        int first = 0;
        while (id[first] != id[i]) ++first;
        lead[i] = first;
    }
    __syncthreads();
    if (i < n) {
        const int l = lead[i];
        int group = 0, before = 0, count = 0, place = 0, cold = 0, groups = 0;
        for (int j = 0; j < n; ++j) {
            const int k = lead[j];
            groups += k == j;
            group += k == j && j < i;
            cold += k == j && j < i && (at[j] & 1);
            before += k < l || (k == l && j < i);
            place += k < l;
            count += k == l;
        }
        out->routes[before] = {i / each, weights[i], i, 0};
        if (l == i) {
            const uint64_t record = at[i] & ~uint64_t(1);
            const bool copy = (at[i] & 1) && cold < t.n_places;
            out->groups[group] = {copy ? reinterpret_cast<uint64_t>(t.places) + cold * t.stride : record, copy ? record : 0, place, count};
        }
        if (i >= groups) out->groups[i] = {0, 0, 0, 0};
    }
    __syncthreads();
    if (!i && t.flag) {
        __threadfence_system();
        *t.flag = t.seq + (t.step ? t.step->ready_base : 0);
    }
}

constexpr int kCopies = 64; // Workgroups a record.
__global__ __launch_bounds__(256) void k_block_copy(const BlockGroup* __restrict__ groups, size_t bytes) {
    const BlockGroup g = groups[blockIdx.y];
    if (!g.count || !g.from) return;
    const auto* from = reinterpret_cast<const uint4*>(g.from);
    auto* to = reinterpret_cast<uint4*>(g.record);
    const size_t all = bytes / 16, each = (all + kCopies - 1) / kCopies, end = min(all, (blockIdx.x + 1) * each);
    for (size_t i = blockIdx.x * each + threadIdx.x; i < end; i += 256) to[i] = from[i];
}

// Four lanes a row, 64 rows a workgroup: two activation blocks of each route.
template <typename Format>
__global__ __launch_bounds__(256) void k_block_up(const BlockGroup* __restrict__ groups, const BlockRoute* __restrict__ routes,
                                                const Act* __restrict__ x, Act* __restrict__ h, int latent, int ff, float clamp) {
    __shared__ float out[kVerifyMax][64];
    __shared__ Codes<Format> codes;
    const BlockGroup g = groups[blockIdx.y];
    if (!g.count) return;
    codes.load();
    const int lane = threadIdx.x & 3, r = threadIdx.x >> 2;
    const auto* w = reinterpret_cast<const uint8_t*>(g.record) + (blockIdx.x * 64 + r) * row_bytes<Format>(latent);
    exactly<kVerifyMax>(g.count, [&]<int N> {
        const Act* in[N];
        float v[N] = {};
        for (int m = 0; m < N; ++m) in[m] = x + size_t(routes[g.first + m].token) * (latent / 32);
        for (int slice = lane; slice < latent / kSlice; slice += 4) {
            Slice<Format::kParts> s;
            read_slice<Format>(w, slice, s, codes);
            for (int m = 0; m < N; ++m) v[m] += slice_dot<Format>(s, slice, in[m]);
        }
        for (int m = 0; m < N; ++m) {
            for (int d = 1; d < 4; d *= 2) v[m] += __shfl_xor(v[m], d, 32);
            if (!lane) out[m][r] = activation(v[m], clamp);
        }
    });
    __syncthreads();
    const int wave = threadIdx.x >> 5, half = wave & 1;
    for (int m = wave >> 1; m < g.count; m += 4)
        store_act(out[m][half * 32 + (threadIdx.x & 31)], h[size_t(g.first + m) * (ff / 32) + blockIdx.x * 2 + half]);
}
// Eight lanes a row, 32 rows a workgroup.
template <typename Format>
__global__ __launch_bounds__(256) void k_block_down(const BlockGroup* __restrict__ groups, const BlockRoute* __restrict__ routes, size_t at,
                                                  const Act* __restrict__ h, float* __restrict__ partial, int latent, int ff) {
    __shared__ Codes<Format> codes;
    const BlockGroup g = groups[blockIdx.y];
    if (!g.count) return;
    codes.load();
    const int lane = threadIdx.x & 7, row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const auto* w = reinterpret_cast<const uint8_t*>(g.record) + at + row * row_bytes<Format>(ff);
    exactly<kVerifyMax>(g.count, [&]<int N> {
        float v[N] = {};
        for (int slice = lane; slice < ff / kSlice; slice += 8) {
            Slice<Format::kParts> s;
            read_slice<Format>(w, slice, s, codes);
            for (int m = 0; m < N; ++m) v[m] += slice_dot<Format>(s, slice, h + size_t(g.first + m) * (ff / 32));
        }
        for (int m = 0; m < N; ++m) {
            for (int d = 1; d < 8; d *= 2) v[m] += __shfl_xor(v[m], d, 32);
            if (!lane) partial[size_t(routes[g.first + m].partial) * latent + row] = routes[g.first + m].weight * v[m];
        }
    });
}

template <typename Format>
__global__ __launch_bounds__(256) void k_block_tile_up(const uint8_t* __restrict__ base, size_t stride, const ExpertBucketTile* __restrict__ tiles,
                                                     const int32_t* __restrict__ tokens, const uint16_t* __restrict__ x, uint16_t* __restrict__ h,
                                                     int latent, int ff, float clamp) {
    __shared__ Inputs xs;
    __shared__ Columns ws;
    __shared__ Codes<Format> codes;
    codes.load();
    const auto tile = tiles[blockIdx.y];
    const int first = blockIdx.x * kColumns;
    const auto sum = multiply(BlockRows<Format>{base + tile.slot * stride, row_bytes<Format>(latent), &codes},
                              [&](int m) { return x + size_t(tokens[tile.offset + m]) * latent; }, [&](int c) { return first + c; },
                              latent, tile.count, kColumns, xs, ws);
    each_sum(sum, [&](int m, int c, float v) {
        if (m < tile.count) put(h, size_t(tile.offset + m) * ff + first + c, activation(v, clamp));
    });
}
template <typename Format>
__global__ __launch_bounds__(256) void k_block_tile_down(const uint8_t* __restrict__ base, size_t stride, const ExpertBucketTile* __restrict__ tiles,
                                                       const float* __restrict__ weights, const uint16_t* __restrict__ h, float* __restrict__ partial,
                                                       int latent, int ff) {
    __shared__ Inputs xs;
    __shared__ Columns ws;
    __shared__ Codes<Format> codes;
    codes.load();
    const auto tile = tiles[blockIdx.y];
    const int first = blockIdx.x * kColumns;
    const auto sum = multiply(BlockRows<Format>{base + tile.slot * stride, row_bytes<Format>(ff), &codes},
                              [&](int m) { return h + size_t(tile.offset + m) * ff; }, [&](int c) { return first + c; },
                              ff, tile.count, kColumns, xs, ws);
    each_sum(sum, [&](int m, int c, float v) {
        if (m < tile.count) partial[size_t(tile.offset + m) * latent + first + c] = weights[tile.offset + m] * v;
    });
}

void check(const char* what) {
    if (const auto e = hipGetLastError(); e != hipSuccess) throw std::runtime_error(std::string("nemochonk ") + what + ": " + hipGetErrorString(e));
}
void check_shape(int latent, int ff) {
    if (latent % 256 || ff % 256 || latent % kColumns || ff % kColumns) throw std::invalid_argument("nemochonk: expert dimensions");
}
} // namespace

void launch_block_resolve(hipStream_t s, const BlockTable& t, const std::int32_t* ids, const float* weights, int n, int each, BlockStep* out) {
    if (n < 1 || n > kVerifyRoutesMax) throw std::invalid_argument("nemochonk: expert routes");
    k_block_resolve<<<1, 128, 0, s>>>(t, ids, weights, n, each, out);
    check("expert routes");
}
void launch_block_copy(hipStream_t s, const BlockGroup* groups, int count, std::size_t bytes) {
    if (bytes % 16) throw std::invalid_argument("nemochonk: expert record size");
    k_block_copy<<<dim3(kCopies, count), 256, 0, s>>>(groups, bytes);
    check("expert copies");
}
void launch_block_step(hipStream_t s, const BlockRecord& r, const BlockGroup* groups, int count, const BlockRoute* routes,
                       const g4::block_q8_1* x, g4::block_q8_1* h, float* partial, int latent, int ff, float clamp) {
    check_shape(latent, ff);
    with_format(r.up, [&]<class F>(F) { k_block_up<F><<<dim3(ff / 64, count), 256, 0, s>>>(groups, routes, x, h, latent, ff, clamp); });
    with_format(r.down, [&]<class F>(F) { k_block_down<F><<<dim3(latent / 32, count), 256, 0, s>>>(groups, routes, r.down_at, h, partial, latent, ff); });
    check("experts");
}
void launch_block_tiles(hipStream_t s, const BlockRecord& r, const std::uint8_t* base, std::size_t stride, const ExpertBucketTile* tiles, int count,
                        const std::int32_t* tokens, const float* weights, const std::uint16_t* x, std::uint16_t* h, float* partial,
                        int latent, int ff, float clamp) {
    check_shape(latent, ff);
    with_format(r.up, [&]<class F>(F) {
        k_block_tile_up<F><<<dim3(ff / kColumns, count), 256, 0, s>>>(base, stride, tiles, tokens, x, h, latent, ff, clamp);
    });
    with_format(r.down, [&]<class F>(F) {
        k_block_tile_down<F><<<dim3(latent / kColumns, count), 256, 0, s>>>(base + r.down_at, stride, tiles, weights, h, partial, latent, ff);
    });
    check("expert tiles");
}
} // namespace nc
