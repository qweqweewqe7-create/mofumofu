#include "block_draft.hpp"
#include "device.hpp"

namespace qx {
namespace {
template <typename T>
__global__ void k_tap(const float* __restrict__ x, T* __restrict__ rows, int stride, int E) {
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        float sum = 0;
        for (int c = 0; c < kStreams; ++c) sum += x[(size_t(blockIdx.x) * kStreams + c) * E + i];
        sum *= 1.0f / kStreams;
        if constexpr (sizeof(T) == 2) put(rows, size_t(blockIdx.x) * stride + i, sum);
        else rows[size_t(blockIdx.x) * stride + i] = sum;
    }
}

// One wave a head: four values a lane, 32 apart, so a lane holds both values of a rotated pair.
__global__ __launch_bounds__(256) void k_block_store(BlockNorms norms, const float* __restrict__ y, int stride, uint16_t* __restrict__ q, uint16_t* __restrict__ k,
                                                   uint16_t* __restrict__ v, int pos, int own, int M, int heads, int kv_heads, float eps) {
    const int id = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, all = heads + 2 * kv_heads;
    const int m = id / all, h = id % all;
    if (m >= M) return;
    const int cell = own ? kTapCells + m : (pos + m) % kTapCells;
    const auto* from = y + size_t(m) * stride + h * kBlockHead + lane;
    float value[4], sum = 0;
    for (int i = 0; i < 4; ++i) value[i] = from[32 * i], sum = fmaf(value[i], value[i], sum);
    if (h >= heads + kv_heads) {
        const auto at = (size_t(h - heads - kv_heads) * (kBlockCells / 8) + cell / 8) * kBlockHead;
        for (int i = 0; i < 4; ++i) put(v, (at + 32 * i + lane) * 8 + cell % 8, value[i]);
        return;
    }
    const float* w = h < heads ? norms.q : norms.k;
    const float scale = 1.0f / sqrtf(wave_sum(sum) / kBlockHead + eps);
    for (int i = 0; i < 4; ++i) value[i] *= scale * w[32 * i + lane];
    for (int i = 0; i < 2; ++i) {
        float s, c;
        sincosf(float(pos + m) * norms.freqs[32 * i + lane], &s, &c);
        const float a = value[i], b = value[i + 2];
        value[i] = a * c - b * s;
        value[i + 2] = b * c + a * s;
    }
    auto* to = h < heads ? q + (size_t(m) * heads + h) * kBlockHead : k + (size_t(h - heads) * kBlockCells + cell) * kBlockHead;
    for (int i = 0; i < 4; ++i) put(to, 32 * i + lane, value[i]);
}

constexpr int kTile = 16, kTilesEach = 16, kGroup = 16, kPart = kGroup * (kBlockHead + 2);
// One wave reads up to 16 tiles of 16 cells for the 16 query heads of four rows. Scores come out of the WMMA with a query
// a lane and eight cells in registers, which is how the product with the values takes them.
__global__ __launch_bounds__(32) void k_block_read(const uint16_t* __restrict__ keys, const uint16_t* __restrict__ values, const uint16_t* __restrict__ q,
                                                 float* __restrict__ part, int pos, int lo, int window, int tiles, int heads, int kv_heads) {
    const int lane = threadIdx.x, line = lane & 15, half = lane >> 4, kv = blockIdx.z, per = heads / kv_heads;
    const int query = blockIdx.y * kGroup + line, row = query / per;
    const auto* k = reinterpret_cast<const uint4*>(keys + size_t(kv) * kBlockCells * kBlockHead);
    const auto* v = reinterpret_cast<const uint4*>(values + size_t(kv) * kBlockCells * kBlockHead);
    const auto* own = reinterpret_cast<const uint4*>(q + (size_t(row) * heads + kv * per + query % per) * kBlockHead) + half;
    Half8v mine[8];
    for (int i = 0; i < 8; ++i) mine[i] = __builtin_bit_cast(Half8v, own[2 * i]);
    Float8v y[8];
    for (auto& f : y) f = Float8v(0.0f);
    float top = -INFINITY, total = 0;
    const int least = max(lo, pos + row - window + 1);
    for (int t = blockIdx.x * kTilesEach; t <= min(tiles, int(blockIdx.x + 1) * kTilesEach - 1); ++t) {
        const bool last = t == tiles; // The block itself comes after the ring.
        const int first = last ? kTapCells : t * kTile;
        uint4 cell[8], value[8];
        for (int i = 0; i < 8; ++i) cell[i] = k[size_t(first + line) * 16 + 2 * i + half];
        for (int i = 0; i < 8; ++i) value[i] = v[size_t(first / 8 + half) * kBlockHead + i * 16 + line];
        Float8v s(0.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(Half8v, cell[i]), mine[i], s);
        float score[8], most = -INFINITY;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int c = first + half * 8 + l;
            const bool seen = last ? c < kTapCells + kBlockRows : pos - 1 - ((pos - 1 - c) & (kTapCells - 1)) >= least;
            score[l] = seen ? s[l] * 0.08838834764831845f : -INFINITY;
            most = fmaxf(most, score[l]);
        }
        most = fmaxf(most, __shfl_xor(most, 16, 32));
        const float next = fmaxf(top, most);
        if (__ballot(next > top)) {
            const float shrink = top > -INFINITY ? __expf(top - next) : 0.0f;
            total *= shrink;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float f = __shfl(shrink, half * 8 + l, 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) y[i][l] *= f;
            }
            top = next;
        }
        Half8v p;
        float added = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float w = score[l] > -INFINITY ? __expf(score[l] - top) : 0.0f;
            p[l] = _Float16(w);
            added += w;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p, __builtin_bit_cast(Half8v, value[i]), y[i]);
        total += added + __shfl_xor(added, 16, 32);
    }
    auto* to = part + ((size_t(kv) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * kPart;
#pragma unroll
    for (int l = 0; l < 8; ++l)
        for (int i = 0; i < 8; ++i) to[(half * 8 + l) * (kBlockHead + 2) + i * 16 + line] = y[i][l];
    if (!half) {
        to[line * (kBlockHead + 2) + kBlockHead] = top;
        to[line * (kBlockHead + 2) + kBlockHead + 1] = total;
    }
}
// One wave a query head.
__global__ __launch_bounds__(256) void k_block_join(const float* __restrict__ part, Act* __restrict__ out, int parts, int heads, int kv_heads) {
    const int id = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, per = heads / kv_heads;
    const int m = id / heads, h = id % heads, query = m * per + h % per, groups = kBlockRows * per / kGroup;
    if (m >= kBlockRows) return;
    const auto at = [&](int p) {
        return part + ((size_t(h / per) * groups + query / kGroup) * parts + p) * kPart + query % kGroup * (kBlockHead + 2);
    };
    float top = -INFINITY, y[4] = {}, total = 0;
    for (int p = 0; p < parts; ++p) top = fmaxf(top, at(p)[kBlockHead]);
    for (int p = 0; p < parts; ++p) {
        const auto* from = at(p);
        const float w = __expf(from[kBlockHead] - top);
        total = fmaf(w, from[kBlockHead + 1], total);
        for (int i = 0; i < 4; ++i) y[i] = fmaf(w, from[32 * i + lane], y[i]);
    }
    for (int i = 0; i < 4; ++i) store_act(y[i] / total, out[(size_t(m) * heads + h) * 4 + i]);
}

// Value i of row b after convolution `side`.
__device__ __forceinline__ float convolved(const float* v, const float* dyn, const float* base, int side, int b, int i, const BlockShape& c) {
    const int groups = c.E / c.group;
    float sum = 0;
    for (int t = 0; t < 2 && t <= b; ++t)
        sum = fmaf(base[(side * 2 + t) * c.E + i] + dyn[(size_t(b) * 4 + side * 2 + t) * groups + i / c.group], v[size_t(b - t) * c.E + i], sum);
    return sum;
}
__global__ __launch_bounds__(256) void k_block_conv(const float* __restrict__ n, const float* __restrict__ dyn, const float* __restrict__ base, Act* __restrict__ out,
                                                  BlockShape c) {
    const int b = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if ((i & ~31) >= c.E) return;
    store_act(convolved(n, dyn, base, 0, b, i, c), out[(size_t(b) * c.E + i) / 32]);
}
__global__ __launch_bounds__(256) void k_block_next(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ dyn, const float* __restrict__ base,
                                                  const float* __restrict__ w, float* __restrict__ n, Act* __restrict__ q, BlockShape c) {
    __shared__ float lds[8];
    const int b = blockIdx.x;
    const size_t at = size_t(b) * c.E;
    float sum = 0;
    for (int i = threadIdx.x; i < c.E; i += 256) {
        float v = x[at + i];
        if (y) x[at + i] = v += convolved(y, dyn, base, 1, b, i, c);
        sum = fmaf(v, v, sum);
    }
    const float scale = 1.0f / sqrtf(group_sum(sum, lds) / float(c.E) + c.eps);
    for (int i = threadIdx.x; i < c.E; i += 256) {
        const float v = x[at + i] * scale * w[i];
        if (n) n[at + i] = v;
        store_act(v, q[(at + i) / 32]);
    }
}
__global__ __launch_bounds__(256) void k_block_gate(const float* __restrict__ y, Act* __restrict__ out, int ff) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if ((i & ~31) >= ff) return;
    const auto* row = y + size_t(blockIdx.y) * 2 * ff;
    store_act(silu(row[i]) * row[ff + i], out[(size_t(blockIdx.y) * ff + i) / 32]);
}

// Largest value of each run of 256 logits, one wave a run.
__global__ __launch_bounds__(256) void k_block_runs(const float* __restrict__ logits, float* __restrict__ scratch, int stride, int n) {
    const int run = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (run * 256 >= n) return;
    float most = -INFINITY;
    for (int i = run * 256 + lane; i < min(n, run * 256 + 256); i += 32) most = fmaxf(most, logits[size_t(blockIdx.y) * n + i]);
    most = wave_max(most);
    if (!lane) scratch[size_t(blockIdx.y) * stride + run] = most;
}
// Orders by value, then by the smaller index.
__device__ __forceinline__ uint64_t rank_of(float v, int index) {
    const int b = __float_as_int(v);
    const uint32_t up = b < 0 ? ~uint32_t(b) : uint32_t(b) | 0x80000000u;
    return uint64_t(up) << 32 | (0xffffffffu - uint32_t(index));
}
// The 16 largest of the values the lanes of a workgroup hold, best first, for every lane.
template <int N>
__device__ __forceinline__ void best16(uint64_t (&mine)[N], uint64_t (&best)[kChoices], uint64_t* lds) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int turn = 0; turn < kChoices; ++turn) {
        uint64_t most = 0;
        for (const auto v : mine) most = max(most, v);
        for (int o = 16; o; o >>= 1) most = max(most, __shfl_xor(most, o, 32));
        __syncthreads();
        if (!lane) lds[wave] = most;
        __syncthreads();
        for (int i = 0; i < 8; ++i) most = max(most, lds[i]);
        best[turn] = most;
        for (auto& v : mine) v = v == most ? 0 : v;
    }
}
// The 16 best tokens of a row lie in the 16 runs with the largest values.
__global__ __launch_bounds__(256) void k_block_best(const float* __restrict__ logits, float* __restrict__ scratch, int stride, int n) {
    __shared__ uint64_t lds[8];
    const int runs = (n + 255) / 256, tid = threadIdx.x;
    auto* most = scratch + size_t(blockIdx.x) * stride;
    uint64_t mine[kChoices], best[kChoices];
    for (int i = 0; i < kChoices; ++i) {
        const int at = i * 256 + tid;
        mine[i] = at < runs ? rank_of(most[at], at) : 0;
    }
    best16(mine, best, lds);
    for (int i = 0; i < kChoices; ++i) {
        const int at = int(0xffffffffu - uint32_t(best[i])) * 256 + tid;
        mine[i] = at < n ? rank_of(logits[size_t(blockIdx.x) * n + at], at) : 0;
    }
    best16(mine, best, lds);
    if (tid >= kChoices) return;
    const int token = int(0xffffffffu - uint32_t(best[tid]));
    most[runs + tid] = __int_as_float(token);
    most[runs + kChoices + tid] = logits[size_t(blockIdx.x) * n + token];
}
// A lane has one of the 256 dimensions.
__global__ __launch_bounds__(256) void k_block_walk(const float* __restrict__ scratch, int stride, int runs, const float* __restrict__ gate, Mat8 previous, Mat8 next,
                                                  int anchor, Pick* __restrict__ out, int rows) {
    __shared__ float lds[8][kChoices];
    const int d = threadIdx.x, lane = d & 31, wave = d >> 5;
    const auto value = [&](const Mat8& w, int row) { return float(w.q[size_t(row) * kSelectorRank + d]) * get(w.d, size_t(row) * (kSelectorRank / 32) + wave); };
    int before = anchor;
    for (int r = 0; r < rows; ++r) {
        const auto* found = scratch + size_t(r) * stride + runs;
        const float have = value(previous, before) * gate[size_t(r) * kSelectorRank + d];
        float part[kChoices];
        for (int j = 0; j < kChoices; ++j) part[j] = have * value(next, __float_as_int(found[j]));
        const float mine = sum_each(part);
        __syncthreads();
        if (lane < kChoices) lds[wave][lane] = mine;
        __syncthreads();
        float score[kChoices], top = -INFINITY, sum = 0;
        int best = 0;
        for (int j = 0; j < kChoices; ++j) {
            score[j] = found[kChoices + j];
            for (int w = 0; w < 8; ++w) score[j] += lds[w][j];
            if (score[j] > top) top = score[j], best = j;
        }
        for (const float s : score) sum += __expf(s - top);
        before = __float_as_int(found[best]);
        if (!d) out[r] = {before, !(sum >= 1.0f), 1.0f / sum};
    }
}
} // namespace

void launch_tap(hipStream_t s, const float* x, float* rows, std::uint16_t* rows16, int stride, int M, int E) {
    if (rows16) k_tap<<<dim3(M), dim3(256), 0, s>>>(x, rows16, stride, E);
    else k_tap<<<dim3(M), dim3(256), 0, s>>>(x, rows, stride, E);
    ok("drafter input");
}
void launch_block_store(hipStream_t s, const BlockNorms& norms, const float* y, int stride, std::uint16_t* q, const BlockCache& cache, int layer, int pos, bool own,
                        int M, int heads, int kv_heads, float eps) {
    const std::size_t at = std::size_t(layer) * kv_heads * kBlockCells * kBlockHead;
    k_block_store<<<dim3(groups(M * (heads + 2 * kv_heads), 8)), dim3(256), 0, s>>>(norms, y, stride, q, cache.k + at, cache.v + at, pos, own, M, heads, kv_heads, eps);
    ok("drafter keys");
}
std::size_t block_scratch(int heads, int kv_heads) {
    const int parts = kTapCells / kTile / kTilesEach + 1;
    return std::size_t(kv_heads) * (kBlockRows * (heads / kv_heads) / kGroup) * parts * kPart;
}
void launch_block_attn(hipStream_t s, const BlockCache& cache, int layer, const std::uint16_t* q, float* scratch, Act* out, int pos, int lo, int window, int heads,
                       int kv_heads) {
    const std::size_t at = std::size_t(layer) * kv_heads * kBlockCells * kBlockHead;
    const int tiles = groups(min(pos, kTapCells), kTile), parts = tiles / kTilesEach + 1;
    k_block_read<<<dim3(parts, kBlockRows * (heads / kv_heads) / kGroup, kv_heads), dim3(32), 0, s>>>(cache.k + at, cache.v + at, q, scratch, pos, lo, window, tiles,
                                                                                                heads, kv_heads);
    k_block_join<<<dim3(groups(kBlockRows * heads, 8)), dim3(256), 0, s>>>(scratch, out, parts, heads, kv_heads);
    ok("drafter attention");
}
void launch_block_conv(hipStream_t s, const float* n, const float* dyn, const float* base, Act* out, const BlockShape& c) {
    k_block_conv<<<dim3(groups(c.E, 256), kBlockRows), dim3(256), 0, s>>>(n, dyn, base, out, c);
    ok("drafter convolution");
}
void launch_block_next(hipStream_t s, float* x, const float* y, const float* dyn, const float* base, const float* w, float* n, Act* q, const BlockShape& c) {
    k_block_next<<<dim3(kBlockRows), dim3(256), 0, s>>>(x, y, dyn, base, w, n, q, c);
    ok("drafter norm");
}
void launch_block_gate(hipStream_t s, const float* y, Act* out, int M, int ff) {
    k_block_gate<<<dim3(groups(ff, 256), M), dim3(256), 0, s>>>(y, out, ff);
    ok("drafter gate");
}
void launch_block_choose(hipStream_t s, const float* logits, float* scratch, const float* gate, Mat8 previous, Mat8 next, int anchor, Pick* out, int rows, int n) {
    const int runs = groups(n, 256), stride = int(block_choice_scratch(n));
    k_block_runs<<<dim3(groups(runs, 8), rows), dim3(256), 0, s>>>(logits, scratch, stride, n);
    k_block_best<<<dim3(rows), dim3(256), 0, s>>>(logits, scratch, stride, n);
    k_block_walk<<<dim3(1), dim3(256), 0, s>>>(scratch, stride, runs, gate, previous, next, anchor, out, rows);
    ok("drafter choice");
}
} // namespace qx
