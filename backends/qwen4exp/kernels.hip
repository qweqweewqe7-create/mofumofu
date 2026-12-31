#include "kernels.hpp"

#include "device.hpp"
#include "formats.hpp"
#include "../muse_glimmer/kv_q8.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace qx {
namespace {
using namespace rdna4::kernels::slices;

struct Block8 {
    int q[8];
    float d;
};
struct Bytes32 {
    int v[8];
};
__device__ __forceinline__ Block8 weights_at(const Mat8& w, int row, int block, int k) {
    Block8 b;
    __builtin_memcpy(b.q, reinterpret_cast<const uint4*>(w.q + size_t(row) * k) + 2 * block, 32);
    b.d = __half2float(reinterpret_cast<const __half*>(w.d)[size_t(row) * (k / 32) + block]);
    return b;
}
__device__ __forceinline__ Block8 input_at(const Act& a) {
    Block8 b;
    __builtin_memcpy(b.q, reinterpret_cast<const uint4*>(a.qs), 32);
    b.d = a.d;
    return b;
}
__device__ __forceinline__ float dot(const Block8& a, const Block8& b) {
    int s = 0;
    for (int i = 0; i < 8; ++i) s = dot4(a.q[i], b.q[i], s);
    return a.d * b.d * float(s);
}

__constant__ int8_t kNl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

template <bool Super>
__global__ void k_embed(const uint8_t* table, const int* tokens, float* x, int streams, int E) {
    const auto* row = table + size_t(tokens[blockIdx.x]) * (Super ? E / 256 * 136 : E / 32 * 18);
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        int nibble;
        float d;
        if constexpr (Super) {
            const auto* b = row + i / 256 * 136;
            const int part = i % 256 / 32;
            nibble = b[8 + part * 16 + i % 16] >> (i % 32 / 16 * 4) & 15;
            const int high = *reinterpret_cast<const uint16_t*>(b + 2) >> 2 * part & 3, low = b[4 + part / 2] >> part % 2 * 4 & 15;
            d = __half2float(*reinterpret_cast<const __half*>(b)) * float((high << 4 | low) - 32);
        } else {
            const auto* b = row + i / 32 * 18;
            nibble = b[2 + i % 16] >> (i % 32 / 16 * 4) & 15;
            d = __half2float(*reinterpret_cast<const __half*>(b));
        }
        for (int c = 0; c < streams; ++c) x[(size_t(blockIdx.x) * streams + c) * E + i] = d * float(kNl[nibble]);
    }
}
// The formats of the experts. E is a multiple of 256.
template <typename Format>
__global__ void k_embed_slices(const uint8_t* table, const int* tokens, float* x, int streams, int E) {
    __shared__ Codes<Format> codes;
    codes.load();
    const auto* row = table + size_t(tokens[blockIdx.x]) * (E / 256 * kSuper<Format>);
    auto* to = x + size_t(blockIdx.x) * streams * E;
    for (int i = threadIdx.x; i < E / kSlice; i += blockDim.x) {
        Slice<Format::kParts> s;
        read_slice<Format>(row, i, s, codes);
        for (int p = 0; p < Format::kParts; ++p) {
            const int first = Format::block(i, p) * 32 + Format::word(i, p) * 4;
            for (int k = 0; k < kSlice / Format::kParts; ++k) {
                float v = s.scale[p] * float(int8_t(s.q[p][k / 4] >> k % 4 * 8));
                if constexpr (Format::kOffset) v += s.offset[p];
                for (int c = 0; c < streams; ++c) to[size_t(c) * E + first + k] = v;
            }
        }
    }
}
template <bool Brain>
__global__ void k_embed_half(const uint16_t* table, const int* tokens, float* x, int streams, int E) {
    const auto* row = table + size_t(tokens[blockIdx.x]) * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = Brain ? __builtin_bit_cast(float, uint32_t(row[i]) << 16) : __half2float(__builtin_bit_cast(__half, row[i]));
        for (int c = 0; c < streams; ++c) x[(size_t(blockIdx.x) * streams + c) * E + i] = v;
    }
}

// One workgroup a stream.
template <bool Add, int Turns>
__device__ __forceinline__ void mix_in(int group, float* __restrict__ x, const float* __restrict__ b, const float* __restrict__ low, int low_rank,
                                       const float* __restrict__ gamma, float* __restrict__ n, Act* __restrict__ q, int E, float eps, float* lds) {
    const int m = group / kStreams, c = group % kStreams;
    const size_t at = (size_t(m) * kStreams + c) * E;
    float v[Turns], g[Turns], sum = 0;
#pragma unroll
    for (int t = 0; t < Turns; ++t) g[t] = gamma[c * E + t * 256 + threadIdx.x];
    if constexpr (Add) {
        const float w = 2.0f * sigmoid(0.25f * low[m * (low_rank + kStreams) + low_rank + c]);
        for (int t = 0; t < Turns; ++t) {
            const int i = t * 256 + threadIdx.x;
            v[t] = fmaf(w, b[size_t(m) * E + i], x[at + i]);
            x[at + i] = v[t];
        }
    } else {
        for (int t = 0; t < Turns; ++t) v[t] = x[at + t * 256 + threadIdx.x];
    }
    for (int t = 0; t < Turns; ++t) sum = fmaf(v[t], v[t], sum);
    const float scale = 1.0f / sqrtf(group_sum(sum, lds) / float(E) + eps);
    for (int t = 0; t < Turns; ++t) {
        const int i = t * 256 + threadIdx.x;
        const float y = v[t] * scale * g[t];
        n[at + i] = y;
        store_act(y, q[(at + i) / 32]);
    }
}
template <bool Add, int Turns>
__global__ __launch_bounds__(256) void k_mix_in(float* x, const float* b, const float* low, int low_rank, const float* gamma, float* n, Act* q, int E,
                                              float eps) {
    __shared__ float lds[8];
    mix_in<Add, Turns>(blockIdx.x, x, b, low, low_rank, gamma, n, q, E, eps, lds);
}

// A workgroup makes 32 outputs of every token. Eight lanes share the dot products of one output, one stream after the other.
template <int Blocks, bool Columns>
struct MixRead { // What a lane needs of the matrix.
    static constexpr int kTurns = (Blocks + 7) / 8, kSets = Columns ? kStreams : 1;
    Bytes32 q[kStreams][kTurns];
    float d[kSets][kTurns];
    __device__ __forceinline__ MixRead(int group, const Mat8& up, int E) {
        const int first = group * 32, i = first + threadIdx.x / 8;
#pragma unroll
        for (int c = 0; c < kStreams; ++c)
#pragma unroll
            for (int t = 0; t < kTurns; ++t) {
                q[c][t] = {};
                if (const int b = (threadIdx.x & 7) + 8 * t; b < Blocks)
                    __builtin_memcpy(&q[c][t], reinterpret_cast<const uint4*>(up.q + (size_t(c) * E + i) * Blocks * 32) + 2 * b, 32);
                if constexpr (Columns)
                    if (const int k = threadIdx.x + 256 * t; k < Blocks * 32) d[c][t] = get(up.d, size_t(c * E + first) / 32 * Blocks * 32 + k);
            }
    }
};
template <int M, int Blocks, bool Columns>
__device__ __forceinline__ void mix_out(int group, const float* __restrict__ low, Mat8 up, const float* __restrict__ n, float* __restrict__ mixed,
                                        Act* __restrict__ q, int E, const MixRead<Blocks, Columns>& read, __half (*in)[Columns ? kStreams : 1][Blocks * 32],
                                        float (*out)[32]) {
    // The inputs stay in FP16: rounding them to int8 would be the largest error of the whole layer.
    constexpr int K = Blocks * 32, kSets = Columns ? kStreams : 1;
    constexpr float kLift = 64.0f; // Keeps products with small scales in the range of FP16.
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, first = group * 32;
    for (int m = 0; m < M; ++m) {
        const auto* l = low + size_t(m) * (K + kStreams);
#pragma unroll
        for (int t = 0; t < read.kTurns; ++t) {
            const int k = threadIdx.x + 256 * t;
            if (k >= K) break;
            const float v = kLift * silu(0.25f * l[k]);
#pragma unroll
            for (int c = 0; c < kSets; ++c) in[m][c][k] = __float2half(Columns ? v * read.d[c][t] : v);
        }
    }
    __syncthreads();
    const int o = threadIdx.x / 8, i = first + o;
    for (int m = 0; m < M; ++m) {
        float sum = 0;
#pragma unroll
        for (int c = 0; c < kStreams; ++c) {
            float gate = 0;
            const size_t row = size_t(c) * E + i;
#pragma unroll
            for (int t = 0; t < read.kTurns; ++t) {
                // A lane without a block has zeros here. A branch would send the matrix to the scratch memory.
                const int b = min((lane & 7) + 8 * t, Blocks - 1);
                int8_t w[32];
                __builtin_memcpy(w, &read.q[c][t], sizeof(w));
                float part = 0;
#pragma unroll
                for (int k = 0; k < 32; k += 2) {
                    __half2 v;
                    __builtin_memcpy(&v, &in[m][Columns ? c : 0][b * 32 + k], sizeof(v));
                    part = dot2(__builtin_bit_cast(__half2, Pair16{_Float16(w[k]), _Float16(w[k + 1])}), v, part);
                }
                gate += Columns ? part : part * get(up.d, row * Blocks + b);
            }
            for (int s = 4; s; s >>= 1) gate += __shfl_xor(gate, s, 32);
            sum = fmaf(n[(size_t(m) * kStreams + c) * E + i], sigmoid(gate / kLift), sum);
        }
        if (!(lane & 7)) out[m][o] = 0.25f * sum;
    }
    __syncthreads();
    if (wave < M) {
        const float v = out[wave][lane];
        const size_t at = size_t(wave) * E + first;
        mixed[at + lane] = v;
        store_act(v, q[at / 32]);
    }
}

// Each wave takes Rows rows. A lane loads an activation block once for all of them.
template <int M, int Rows>
__device__ __forceinline__ void rows8(int wave, Part8 a, Part8 b, Part8 c, const Act* __restrict__ x, int k) {
    const int lane = threadIdx.x & 31;
    int first = wave * Rows;
    Part8 p = a;
    const auto padded = [](int rows) { return (rows + Rows - 1) / Rows * Rows; };
    if (first >= padded(a.w.rows)) {
        first -= padded(a.w.rows);
        p = b;
        if (first >= padded(b.w.rows)) {
            first -= padded(b.w.rows);
            p = c;
        }
    }
    if (first >= p.w.rows) return;
    float sum[M][Rows] = {};
    for (int blk = lane; blk < k / 32; blk += 32) {
        Block8 in[M];
        for (int m = 0; m < M; ++m) in[m] = input_at(x[size_t(m) * (k / 32) + blk]);
        for (int r = 0; r < Rows; ++r) {
            const auto w = weights_at(p.w, min(first + r, p.w.rows - 1), blk, k);
            for (int m = 0; m < M; ++m) sum[m][r] += dot(w, in[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v = sum_each(sum[m]);
        if (lane < Rows && first + lane < p.w.rows) p.y[size_t(m) * p.w.rows + first + lane] = v;
    }
}

template <int M, int Rows>
__global__ void k_gemv8(Part8 a, Part8 b, Part8 c, const Act* __restrict__ x, int k) {
    rows8<M, Rows>((blockIdx.x * blockDim.x + threadIdx.x) / 32, a, b, c, x, k);
}


// Waits for a number in mapped host memory. A driver reset comes after two seconds, so this gives up before.
template <int Pause>
__device__ __forceinline__ void await(const unsigned* word, unsigned number, unsigned* failed) {
    const uint64_t start = wall_clock64();
    while (__hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != number) {
        if (__hip_atomic_load(failed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) break;
        if (wall_clock64() - start > 150000000ull) { // 1.5 s at 100 MHz
            __hip_atomic_store(failed, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            break;
        }
        __builtin_amdgcn_s_sleep(Pause);
    }
}
// Waits until the host has read the listed experts.
__device__ __forceinline__ void ask(Faults* f, int layer, int count) {
    const unsigned number = f->asked + 1;
    f->layer = layer;
    f->count = count;
    __hip_atomic_store(&f->asked, number, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    await<8>(&f->answered, number, &f->failed);
}
// All writes of the group to host memory come before what thread 0 writes next.
__device__ __forceinline__ void group_release() {
    __threadfence_system();
    __syncthreads();
}
// Finds room in host memory. The list is as old as the step: somebody may have moved since.
__device__ __forceinline__ uint64_t host_place(const Spares& s, uint64_t* table, int layer, int& moved_to) {
    for (unsigned n; (n = atomicAdd(&s.host_head->taken, 1u)) < s.host_head->count;) {
        const Spare place = s.host_list[n];
        if (place.index != ~0u) {
            if (place.layer == layer || table[place.index] != place.home) continue;
            table[place.index] = kAbsent;
        }
        moved_to = int(n);
        return place.slot;
    }
    return 0;
}

// run(number of tokens, first one) for all tokens. The registers do not hold the inputs of more than two of them.
template <int M, class F>
__device__ __forceinline__ void two_by_two(F&& run) {
#pragma clang loop unroll(disable)
    for (int from = 0; from + 1 < M; from += 2) run(std::integral_constant<int, 2>{}, from);
    if constexpr (M & 1) run(std::integral_constant<int, 1>{}, M - 1);
}

// run(u, o, value of v[u] in lane o) for all lanes of the wave
template <int N, class T, class F>
__device__ __forceinline__ void for_each_lane(const T (&v)[N], int turns, F&& run) {
#pragma unroll
    for (int u = 0; u < N; ++u) {
        if (u >= turns) break;
        const int bits = __builtin_bit_cast(int, v[u]);
#pragma clang loop unroll(disable)
        for (int o = 0; o < 32; ++o) run(u, o, __builtin_bit_cast(T, __builtin_amdgcn_readlane(bits, o)));
    }
}

// Eight router rows a workgroup, the shared expert's gate behind the last one. The workgroup that finishes last picks
// the experts and lists each of them once with the tokens it serves. The softmax over all experts cancels out once the
// picked weights are scaled to a sum of one.
template <int M, int Top, int Turns, class F> // Turns: E / 256. ready(): returns once h and q are there.
__device__ __forceinline__ void route(int group, int all_groups, F&& ready, const Router& router, const float* __restrict__ h, const Act* __restrict__ q, int E) {
    const auto* w = router.w;
    auto* __restrict__ logits = router.logits;
    const Routes& r = router.routes;
    auto* __restrict__ table = router.table;
    const Spares& spares = router.spares;
    auto* faults = router.faults;
    const int layer = router.layer, experts = router.experts;
    __shared__ float best[M][8 * Top], value[M][Top], power[M][Top];
    __shared__ int where[M][8 * Top], ids[M * Top], starts[64], last, found, asked, away, picked[64], count[64], route[64][M];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, row = group * 8 + wave, rows = experts + 1;
    const auto* wr = reinterpret_cast<const uint4*>(w + size_t(min(row, rows - 1)) * E);
    uint4 read[Turns];
#pragma unroll
    for (int t = 0; t < Turns; ++t) read[t] = wr[t * 32 + lane];
    ready();
    if (row < rows) {
        two_by_two<M>([&](auto pair, int from) {
            constexpr int N = decltype(pair)::value;
            float sum[N] = {};
#pragma unroll
            for (int t = 0; t < Turns; ++t) {
                const int i = t * 32 + lane;
                __half v[8];
                __builtin_memcpy(v, &read[t], sizeof(v));
                for (int m = 0; m < N; ++m) {
                    float x[8];
                    __builtin_memcpy(x, reinterpret_cast<const float4*>(h + size_t(from + m) * E) + 2 * i, sizeof(x));
                    for (int c = 0; c < 8; ++c) sum[m] = fmaf(__half2float(v[c]), x[c], sum[m]);
                }
            }
            for (int m = 0; m < N; ++m) {
                const float v = wave_sum(sum[m]);
                if (!lane) logits[size_t(from + m) * rows + row] = v;
            }
        });
    }
    __syncthreads();
    __threadfence();
    if (!threadIdx.x) last = atomicInc(&router.meeting->routed, all_groups - 1) == all_groups - 1;
    __syncthreads();
    if (!last) return;
    if (!threadIdx.x) router.meeting->in = router.meeting->down = router.meeting->out = 0; // Nobody waits any more.
    __threadfence();
    const volatile float* seen = logits;
    // One workgroup is at work here and the GPU waits for it, so what counts is how many instructions follow each other.
    // Nothing goes to VRAM before all is decided, since every barrier would wait for that.
    const int self = threadIdx.x;
    // The best Top of all values of a wave in order. The lower lane wins a tie, then the lower index.
    const auto best_of = [&]<int N>(float (&v)[N], auto&& take) {
#pragma unroll
        for (int k = 0; k < Top; ++k) {
            float mine = v[0];
            int t = 0;
#pragma unroll
            for (int i = 1; i < N; ++i)
                if (v[i] > mine) mine = v[i], t = i;
            const float top = wave_max(mine);
            if (lane == __ffs(unsigned(__ballot(mine == top))) - 1) {
                take(k, t, top);
#pragma unroll
                for (int i = 0; i < N; ++i)
                    if (i == t) v[i] = -INFINITY;
            }
        }
    };
    constexpr int kValues = Turns == 8 ? 1 : 2; // experts / 256
    for (int m = 0; m < M; ++m) {
        float v[kValues];
#pragma unroll
        for (int t = 0; t < kValues; ++t) v[t] = seen[size_t(m) * rows + t * 256 + self];
        best_of(v, [&](int k, int t, float top) { best[m][wave * Top + k] = top, where[m][wave * Top + k] = t * 256 + self; });
    }
    __syncthreads();
    if (wave < M) {
        float v[3];
#pragma unroll
        for (int t = 0; t < 3; ++t) v[t] = lane * 3 + t < 8 * Top ? best[wave][lane * 3 + t] : -INFINITY;
        best_of(v, [&](int k, int t, float top) { value[wave][k] = top, ids[wave * Top + k] = where[wave][lane * 3 + t]; });
    }
    __syncthreads();
    if (self < M * Top) power[self / Top][self % Top] = expf(value[self / Top][self % Top] - value[self / Top][0]);
    // A job for the first route to each expert, with the later ones.
    const int n = M * Top;
    if constexpr (M == 1) {
        if (self < Top) picked[self] = self, count[self] = 1, route[self][0] = self;
        if (!self) found = Top, asked = away = 0;
    } else if (self < 64) {
        const int all[2] = {lane < n ? ids[lane] : -1, 32 + lane < n ? ids[32 + lane] : -1}, id = self < n ? ids[self] : -1;
        int mine = 0, first = self < n;
        for_each_lane(all, 2, [&](int u, int o, int x) {
            const int i = u * 32 + o;
            if (i >= n || x != id) return;
            if (i < self) first = 0;
            else route[self][mine++] = i + i / Top;
        });
        starts[self] = first ? mine : 0;
    }
    __syncthreads();
    if (M > 1 && self < 64) {
        const int all[2] = {starts[lane], starts[32 + lane]};
        int job = 0, jobs = 0;
        for_each_lane(all, 2, [&](int u, int o, int x) { jobs += x > 0, job += x > 0 && u * 32 + o < self; });
        if (starts[self]) picked[job] = self, count[job] = starts[self];
        if (!self) found = jobs, asked = away = 0;
    }
    __syncthreads();
    if (const int i = threadIdx.x; i < M * Top) r.ids[i] = ids[i];
    if (const int i = threadIdx.x, m = i / (Top + 1), k = i % (Top + 1); m < M) {
        if (k < Top) {
            float total = 0;
#pragma unroll
            for (int o = 0; o < Top; ++o) total += power[m][o];
            r.weights[i] = power[m][k] / total;
        } else r.weights[i] = sigmoid(seen[size_t(m) * rows + experts]);
    }
    // From here on a thread has one job.
    const int j = threadIdx.x, from_route = j < found ? picked[j] : 0, expert = ids[from_route];
    const size_t index = j < found ? size_t(layer) * experts + expert : 0;
    uint64_t record = j < found ? table[index] : 0, from = 0, to = 0;
    const bool absent = faults && record == kAbsent;
    if (faults) {
        int place = 0;
        if (absent) {
            place = atomicAdd(&asked, 1);
            faults->expert[place] = expert;
        }
        __syncthreads();
        if (!threadIdx.x && asked) ask(faults, layer, asked);
        __syncthreads();
        if (absent) record = faults->address[place] | 1;
    }
    const Letter& letter = router.letter;
    const auto fill = [&](Job& job) __attribute__((always_inline)) {
        job.expert = expert;
        job.count = count[j];
#pragma clang loop unroll(disable)
        for (int i = 0; i < count[j]; ++i) job.route[i] = route[from_route][i];
        job.record = record;
        job.from = from;
        job.to = to;
    };
    const bool sent = record & kAway;
    if (letter.call && j < M * Top) {
        if (sent) {
            record -= kAway;
            fill(letter.jobs[j]);
            atomicAdd(&away, 1);
        } else letter.jobs[j].count = 0;
    }
    if (j < found && !sent) {
        if (record & 1) {
            record -= 1;
            for (unsigned n; (n = atomicAdd(&spares.head->taken, 1u)) < spares.head->count;) {
                const Spare spare = spares.list[n];
                if (spare.layer == layer) continue;
                uint64_t home = spare.home;
                if (faults && home == kAbsent) { // No copy of it was made in advance.
                    to = absent ? host_place(spares, table, layer, spares.moved_to[n]) : record;
                    home = to | 1;
                }
                from = record;
                record = spare.slot;
                table[spare.index] = home;
                table[index] = record;
                spares.taken_by[n] = int(index);
                break;
            }
        }
        fill(r.jobs[j]);
    } else if (j < found) {
        r.jobs[j].count = -count[j];
#pragma clang loop unroll(disable)
        for (int i = 0; i < count[j]; ++i) r.jobs[j].route[i] = route[from_route][i];
    } else if (j < M * Top) r.jobs[j].count = 0;
    if (letter.call) {
        __syncthreads();
        if (away) {
            const auto* from = reinterpret_cast<const uint4*>(q);
            auto* to = reinterpret_cast<uint4*>(letter.x);
            for (size_t i = self; i < size_t(M) * (E / 32) * sizeof(Act) / 16; i += 256) to[i] = from[i];
            if (!self) letter.jobs[M * Top].count = 0;
        }
        group_release();
        if (!self) {
            router.meeting->away = unsigned(away);
            letter.call->count = unsigned(away);
            __hip_atomic_store(&letter.call->number, letter.number, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    if (threadIdx.x) return;
    auto& shared = r.jobs[M * Top]; // The shared expert serves every token.
    shared.expert = -1;
    shared.count = M;
    for (int m = 0; m < M; ++m) shared.route[m] = m * (Top + 1) + Top;
}

// All of a mixer in one launch, for two reasons: a launch costs as much as some of these parts, and the matrices can be read
// from VRAM while the part before still runs. The first groups do `in`, the next ones `down`, the rest `out`. Groups wait for
// others in here. That cannot lock up: groups start in the order of their numbers, and they only wait for lower ones.
// Top: the mixer in front of the experts has the router behind it, or 0.
__device__ __forceinline__ void done(unsigned* parts) {
    __syncthreads();
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) atomicAdd(parts, 1u);
}
__device__ __forceinline__ void wait_for(unsigned* parts, unsigned all) {
    if (!threadIdx.x)
        while (__hip_atomic_load(parts, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < all) __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __threadfence();
}
template <int M, bool Add, int Blocks, bool Columns, int Top>
__global__ __launch_bounds__(256) void k_mix(Mix w, float* x, const float* b, const float* spread, float* low, float* n, Act* nq, float* mixed, Act* q,
                                           Meeting* at, int E, float eps, Router router) {
    __shared__ float lds[8];
    __shared__ __half in[M][Columns ? kStreams : 1][Blocks * 32];
    __shared__ float out[M][32];
    const int group = blockIdx.x, ins = M * kStreams, downs = (w.down.rows + 7) / 8;
    if (group < ins) {
        mix_in<Add, Blocks>(group, x, b, spread, Blocks * 32, w.gamma, n, nq, E, eps, lds);
        done(&at->in);
        return;
    }
    if (group < ins + downs) {
        const int row = (group - ins) * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
        Block8 read[Blocks];
#pragma unroll
        for (int t = 0; t < Blocks; ++t) read[t] = weights_at(w.down, min(row, w.down.rows - 1), t * 32 + lane, Blocks * 1024);
        wait_for(&at->in, ins);
        two_by_two<M>([&](auto pair, int from) {
            constexpr int N = decltype(pair)::value;
            float sum[N][1] = {};
#pragma unroll
            for (int t = 0; t < Blocks; ++t)
                for (int m = 0; m < N; ++m) sum[m][0] += dot(read[t], input_at(nq[(from + m) * Blocks * 32 + t * 32 + lane]));
            for (int m = 0; m < N; ++m) {
                const float v = sum_each(sum[m]);
                if (!lane && row < w.down.rows) low[size_t(from + m) * w.down.rows + row] = v;
            }
        });
        done(&at->down);
        return;
    }
    const int mine = group - ins - downs, outs = E / 32;
    if constexpr (Top > 0)
        if (mine >= outs) return route<M, Top, Blocks>(mine - outs, gridDim.x - ins - downs - outs, [&] { wait_for(&at->out, outs); }, router, mixed, q, E);
    if (mine >= outs / 2) wait_for(&at->in, ins); // Less traffic beside the first part.
    const MixRead<Blocks, Columns> read(mine, w.up, E);
    wait_for(&at->down, downs);
    mix_out<M, Blocks, Columns>(mine, low, w.up, n, mixed, q, E, read, in, out);
    if constexpr (Top > 0) done(&at->out); // The router resets it all.
    else {
        __syncthreads();
        if (!threadIdx.x && atomicInc(&at->out, outs - 1) == outs - 1) at->in = at->down = 0; // The last one, so nobody waits.
    }
}

// One workgroup a value head. First all convolved inputs go to the LDS, a wave for 32 channels of one token. Then the
// tokens update the state in order: lane j of a half of the workgroup holds 64 columns of row j, so a product with a key
// takes one broadcast a column and one sum over the two halves. Last come the output norms.
__global__ __launch_bounds__(256) void k_linear(Linear l, const Step* __restrict__ step, const float* __restrict__ qkvz,
                                              const float* __restrict__ gates, Act* __restrict__ out, int M, int heads,
                                              int key_heads, float eps) {
    enum { Key, Value, Query };
    __shared__ float in[2 * kMaxRows][3][kState]; // Values of a finished token make room for its output.
    __shared__ float squares[2 * kMaxRows][3][4];
    __shared__ float half_k[2][2 * kState], half_q[2 * kState];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, head = blockIdx.x, key = head % key_heads;
    const int inputs = 2 * key_heads * kState + heads * kState, width = inputs + heads * kState;
    const int first[3] = {(key_heads + key) * kState, (2 * key_heads + head) * kState, key * kState};
    const int pos = step->pos, replay = step->replay, total = replay + M;
    // Tokens before pos come from the ring.
    const auto input = [&](int t) { return t >= replay ? qkvz + size_t(t - replay) * width : l.ring_in + size_t((pos + t - replay) & (kRing - 1)) * inputs; };
    for (int i = wave; i < total * 12; i += 8) {
        const int t = i / 12, part = i / 4 % 3, at = (i & 3) * 32 + lane, ch = first[part] + at;
        if (part == Query && t < replay) continue;
        float taps[4], v = 0;
        __builtin_memcpy(taps, reinterpret_cast<const float4*>(l.conv) + ch, sizeof(taps));
        for (int j = 0; j < 4; ++j)
            if (pos + t - replay - 3 + j >= 0) v = fmaf(taps[j], input(t - 3 + j)[ch], v);
        v = silu(v);
        in[t][part][at] = v;
        v = wave_sum(v * v);
        if (!lane) squares[t][part][i & 3] = v;
    }
    const int row = threadIdx.x & (kState - 1), half = threadIdx.x / kState;
    float s[64];
    auto* state = reinterpret_cast<float4*>(l.state + size_t(head) * kState * kState + row * kState + half * 64);
#pragma unroll
    for (int c = 0; c < 16; ++c) __builtin_memcpy(s + 4 * c, state + c, 16);
    const auto store = [&] {
#pragma unroll
        for (int c = 0; c < 16; ++c) __builtin_memcpy(state + c, s + 4 * c, 16);
    };
    __syncthreads();
    for (int t = 0; t < total; ++t) {
        const float* g = t >= replay ? gates + size_t(t - replay) * 2 * heads : l.ring_gate + size_t((pos + t - replay) & (kRing - 1)) * 2 * heads;
        const float a = g[heads + head] + l.shift[head];
        const float learn = sigmoid(g[head]), keep = expf((a > 0 ? a + log1pf(expf(-a)) : log1pf(expf(a))) * l.rate[head]);
        const auto unit = [&](int part, float (&v)[2]) {
            const float* q = squares[t][part];
            const float scale = 1.0f / sqrtf(q[0] + q[1] + q[2] + q[3] + eps);
            v[0] = in[t][part][half * 64 + lane] * scale;
            v[1] = in[t][part][half * 64 + 32 + lane] * scale;
        };
        const auto times = [&](const float (&v)[2]) {
            float d = 0;
#pragma unroll
            for (int c = 0; c < 64; ++c) d = fmaf(s[c], __shfl(v[c / 32], c & 31, 32), d);
            return d;
        };
        float v[2];
        unit(Key, v);
        half_k[t & 1][threadIdx.x] = times(v);
        __syncthreads();
        const float d = (in[t][Value][row] - keep * (half_k[t & 1][row] + half_k[t & 1][row + kState])) * learn;
#pragma unroll
        for (int c = 0; c < 64; ++c) s[c] = fmaf(s[c], keep, d * __shfl(v[c / 32], c & 31, 32));
        if (t < replay) {
            if (t == replay - 1 && !step->commit) store(); // The replayed tokens are certain, this step's are not.
            continue;
        }
        unit(Query, v);
        half_q[threadIdx.x] = times(v);
        __syncthreads();
        if (!half) in[t][Key][row] = (half_q[row] + half_q[row + kState]) * (1.0f / 11.313708498984761f);
    }
    if (step->commit) store();
    __syncthreads();
    for (int i = wave; i < M * 4; i += 8) {
        const float v = in[replay + i / 4][Key][(i & 3) * 32 + lane], sum = wave_sum(v * v);
        if (!lane) squares[replay + i / 4][Key][i & 3] = sum;
    }
    __syncthreads();
    for (int i = wave; i < M * 4; i += 8) {
        const int m = i / 4, at = (i & 3) * 32 + lane;
        const float* q = squares[replay + m][Key];
        const float scale = 1.0f / sqrtf((q[0] + q[1] + q[2] + q[3]) / kState + eps);
        store_act(in[replay + m][Key][at] * scale * l.norm[at] * sigmoid(qkvz[size_t(m) * width + inputs + head * kState + at]),
                  out[(size_t(m) * heads + head) * 4 + (i & 3)]);
    }
    // Keep the raw inputs. Key heads also store their query and key channels.
    for (int t = 0; t < M; ++t) {
        auto* ring = l.ring_in + size_t((pos + t) & (kRing - 1)) * inputs;
        const auto* from = qkvz + size_t(t) * width;
        if (!half) ring[first[Value] + row] = from[first[Value] + row];
        if (head < key_heads) ring[first[half ? Key : Query] + row] = from[first[half ? Key : Query] + row];
        if (!threadIdx.x) {
            auto* rg = l.ring_gate + size_t((pos + t) & (kRing - 1)) * 2 * heads;
            rg[head] = gates[size_t(t) * 2 * heads + head];
            rg[heads + head] = gates[size_t(t) * 2 * heads + heads + head];
        }
    }
}

__global__ __launch_bounds__(256) void k_ngram_a(const Step* __restrict__ step, const float* __restrict__ x, const float* __restrict__ key,
                                               const float* __restrict__ value, const float* __restrict__ norm_key,
                                               const float* __restrict__ norm_query, const float* __restrict__ norm_conv,
                                               float* __restrict__ gated, float* __restrict__ ring, int E, float eps) {
    __shared__ float lds[8];
    const int m = blockIdx.x / kStreams, c = blockIdx.x % kStreams;
    const auto *k = key + (size_t(m) * kStreams + c) * E, *h = x + (size_t(m) * kStreams + c) * E, *v = value + size_t(m) * E;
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
    for (int i = threadIdx.x; i < E; i += 256) {
        gated[(size_t(m) * kStreams + c) * E + i] = v[i] * gate;
        ring[(size_t((step->pos + m) & (kRing - 1)) * kStreams + c) * E + i] = v[i] * scale * norm_conv[c * E + i];
    }
}
__global__ void k_ngram_b(const Step* __restrict__ step, float* __restrict__ x, const float* __restrict__ gated,
                          const float* __restrict__ ring, const float* __restrict__ conv, int width, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int ch = i % width, pos = step->pos + i / width;
    float v = 0;
    for (int j = 0; j < 4; ++j) {
        const int from = pos - 3 * (3 - j);
        if (from >= 0) v = fmaf(conv[ch * 4 + j], ring[size_t(from & (kRing - 1)) * width + ch], v);
    }
    x[i] += gated[i] + silu(v);
}

// Rotates the first 64 values: value i pairs with i + 32. A lane holds both.
__device__ __forceinline__ void rotate(float& a, float& b, const int* rope, const float* freqs) {
    const int i = threadIdx.x & 31;
    const float angle = float(rope[i % 3]) * freqs[i], c = cosf(angle), s = sinf(angle), x = a;
    a = x * c - b * s;
    b = x * s + b * c;
}
// One wave a vector: queries, then keys with their values, then index keys.
__global__ __launch_bounds__(256) void k_attn_store(Attention a, const Step* __restrict__ step, const int (*rope_of)[3], const float* __restrict__ qg,
                                                  const float* __restrict__ k, const float* __restrict__ v,
                                                  const float* __restrict__ index_k, float* __restrict__ index_q,
                                                  uint16_t* __restrict__ q, int M, int heads, float eps) {
    const int lane = threadIdx.x & 31, id = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int each = heads + kKvHeads + 1 + (index_q ? kIndexHeads : 0);
    const int m = id / each, h = id % each;
    if (m >= M) return;
    const int cell = step->pos + m;
    if (h < heads + kKvHeads) {
        const bool query = h < heads;
        const auto* from = query ? qg + (size_t(m) * heads + h) * 2 * kHeadDim : k + (size_t(m) * kKvHeads + h - heads) * kHeadDim;
        const auto* gamma = query ? a.q_norm : a.k_norm;
        float x[8], sum = 0;
        for (int i = 0; i < 8; ++i) {
            x[i] = from[i * 32 + lane];
            sum = fmaf(x[i], x[i], sum);
        }
        const float scale = 1.0f / sqrtf(wave_sum(sum) / kHeadDim + eps);
        for (int i = 0; i < 8; ++i) x[i] *= scale * gamma[i * 32 + lane];
        rotate(x[0], x[1], rope_of[m], a.freqs);
        if (query) {
            for (int i = 0; i < 8; ++i) reinterpret_cast<__half*>(q)[(size_t(m) * heads + h) * kHeadDim + i * 32 + lane] = __float2half(x[i]);
        } else {
            if (a.q8) {
                const size_t row = size_t(h - heads) * a.cells + cell, first = row - cell % kPool;
                const size_t scales = rdna4::kvq8::scale_offset(size_t(kKvHeads) * a.cells, kHeadDim) / sizeof(uint16_t);
                const auto* value = v + (size_t(m) * kKvHeads + h - heads) * kHeadDim + lane;
                for (int i = 0; i < 8; ++i) {
                    const uint16_t dk = rdna4::kvq8::encode_scale(wave_max(fabsf(x[i]))), dv = rdna4::kvq8::encode_scale(wave_max(fabsf(value[i * 32])));
                    reinterpret_cast<int8_t*>(a.k)[row * kHeadDim + i * 32 + lane] = rdna4::kvq8::encode_value(x[i], rdna4::kvq8::inverse_scale(dk));
                    reinterpret_cast<int8_t*>(a.v)[first * kHeadDim + (i * 32 + lane) * kPool + cell % kPool] =
                        rdna4::kvq8::encode_value(value[i * 32], rdna4::kvq8::inverse_scale(dv));
                    if (lane) continue;
                    a.k[scales + row * 8 + i] = dk;
                    a.v[scales + first * 8 + i * kPool + cell % kPool] = dv;
                }
                return;
            }
            const size_t at = (size_t(h - heads) * a.cells + cell) * kHeadDim + lane;
            const auto* value = v + (size_t(m) * kKvHeads + h - heads) * kHeadDim + lane;
            auto* pool = reinterpret_cast<__half*>(a.v) + (size_t(h - heads) * a.cells + cell / kPool * kPool) * kHeadDim + cell % kPool;
            for (int i = 0; i < 8; ++i) {
                reinterpret_cast<__half*>(a.k)[at + i * 32] = __float2half(x[i]);
                pool[(i * 32 + lane) * kPool] = __float2half(value[i * 32]);
            }
        }
        return;
    }
    float x[4] = {}, sum = 0;
    if (h > heads + kKvHeads) {
        auto* query = index_q + (size_t(m) * kIndexHeads + h - heads - kKvHeads - 1) * kIndexDim + lane;
        for (int i = 0; i < 4; ++i) {
            x[i] = query[i * 32];
            sum = fmaf(x[i], x[i], sum);
        }
        const float scale = 1.0f / sqrtf(wave_sum(sum) / kIndexDim + eps);
        for (int i = 0; i < 4; ++i) x[i] *= scale * a.index_q_norm[i * 32 + lane];
        rotate(x[0], x[1], rope_of[m], a.freqs);
        for (int i = 0; i < 4; ++i) query[i * 32] = x[i];
        return;
    }
    if (m >= M - kRing)
        for (int i = 0; i < 4; ++i) a.raw[size_t(cell & (kRing - 1)) * kIndexDim + i * 32 + lane] = index_k[size_t(m) * kIndexDim + i * 32 + lane];
    if (cell % kPool != kPool - 1) return;
    for (int i = 0; i < 4; ++i) {
        for (int c = cell - 3; c <= cell; ++c) // Rows of this step are not in the cache yet.
            x[i] += (c < step->pos ? a.raw + size_t(c & (kRing - 1)) * kIndexDim : index_k + size_t(c - step->pos) * kIndexDim)[i * 32 + lane];
        x[i] *= 0.25f;
        sum = fmaf(x[i], x[i], sum);
    }
    const float scale = 1.0f / sqrtf(wave_sum(sum) / kIndexDim + eps);
    for (int i = 0; i < 4; ++i) x[i] *= scale * a.index_k_norm[i * 32 + lane];
    rotate(x[0], x[1], rope_of[m - 3], a.freqs); // A pool stands at its first cell.
    for (int i = 0; i < 4; ++i) a.pooled[size_t(cell / kPool) * kIndexDim + i * 32 + lane] = x[i];
}

// Scores of the finished pools: the positive parts of the products with the index queries, added up over the heads. A
// wave does eight pools at a time.
__global__ __launch_bounds__(256) void k_pool_score(Attention a, const Step* __restrict__ step, const float* __restrict__ index_q,
                                                  float* __restrict__ score, int stride) {
    const int lane = threadIdx.x & 31, m = blockIdx.y, pools = (step->pos + m + 1) / kPool;
    float4 q[kIndexHeads];
    for (int h = 0; h < kIndexHeads; ++h) q[h] = reinterpret_cast<const float4*>(index_q + (size_t(m) * kIndexHeads + h) * kIndexDim)[lane];
    for (int first = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 8; first < pools; first += gridDim.x * 64) {
        float v[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 k = reinterpret_cast<const float4*>(a.pooled + size_t(min(first + i, pools - 1)) * kIndexDim)[lane];
            for (int h = 0; h < kIndexHeads; ++h) v[i * 4 + h] = q[h].x * k.x + q[h].y * k.y + q[h].z * k.z + q[h].w * k.w;
        }
        float sum = fmaxf(sum_each(v), 0.0f);
        for (int o = 1; o < 4; o *= 2) sum += __shfl_xor(sum, o, 32);
        if (!(lane & 3) && first + lane / 4 < pools) score[size_t(m) * stride + first + lane / 4] = sum;
    }
}
// The same for many tokens. A workgroup reads its pools once for eight of them, and the workgroups of the other tokens that
// need the same pools run beside it, so that most reads end in the cache. Products and sums run in the order of k_pool_score,
// so every score is the same bit by bit.
constexpr int kScoreRows = 8, kScorePools = 256; // Of a workgroup.
__global__ __launch_bounds__(256) void k_pool_score_tiled(Attention a, const Step* __restrict__ step, const float* __restrict__ index_q,
                                                        float* __restrict__ score, int stride, int M) {
    constexpr int kTile = 32;
    __shared__ float4 keys[kTile][32];
    const int lane = threadIdx.x & 31, m = blockIdx.x * kScoreRows + (threadIdx.x >> 5), begin = blockIdx.y * kScorePools;
    const int most = (step->pos + min(int(blockIdx.x + 1) * kScoreRows, M)) / kPool, end = min(begin + kScorePools, most);
    if (begin >= most || most <= kPicked) return; // Short rows take every pool.
    const int pools = m < M ? (step->pos + m + 1) / kPool : 0;
    float4 q[kIndexHeads];
    for (int h = 0; h < kIndexHeads; ++h) q[h] = reinterpret_cast<const float4*>(index_q + (size_t(min(m, M - 1)) * kIndexHeads + h) * kIndexDim)[lane];
    for (int tile = begin; tile < end; tile += kTile) {
        const auto* from = reinterpret_cast<const float4*>(a.pooled + size_t(tile) * kIndexDim);
#pragma unroll
        for (int i = threadIdx.x; i < kTile * 32; i += 256)
            if (tile + i / 32 < end) keys[i / 32][i % 32] = from[i];
        __syncthreads();
        for (int first = 0; first < kTile; first += 8) {
            float v[32];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 k = keys[first + i][lane];
                for (int h = 0; h < kIndexHeads; ++h) v[i * 4 + h] = q[h].x * k.x + q[h].y * k.y + q[h].z * k.z + q[h].w * k.w;
            }
            float sum = fmaxf(sum_each(v), 0.0f);
            for (int o = 1; o < 4; o *= 2) sum += __shfl_xor(sum, o, 32);
            const int p = tile + first + lane / 4;
            if (!(lane & 3) && p < pools) score[size_t(m) * stride + p] = sum;
        }
        __syncthreads();
    }
}
// Lists the kPicked best of n pools in ascending order, or all if there are no more. The limit is found byte by byte: a histogram
// of the next byte of all scores that still match the bytes before. key(i): score of the i-th pool as bits, id(i): its number.
// Returns the length of the list to every thread of the workgroup.
struct PickSpace {
    unsigned bins[256], limit, need, above[8], equal[8];
};
template <class Key, class Id>
__device__ __forceinline__ int pick_pools(PickSpace& lds, int n, const Key& key, const Id& id, int* __restrict__ out) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const bool all = n <= kPicked;
    if (!threadIdx.x) lds.limit = 0, lds.need = kPicked;
    if (!all)
        for (int shift = 24; shift >= 0; shift -= 8) {
            lds.bins[threadIdx.x] = 0;
            __syncthreads();
            const unsigned high = lds.limit;
            for (int p = threadIdx.x; p < n; p += 256) {
                const unsigned v = key(p);
                if (shift == 24 || (v ^ high) >> (shift + 8) == 0) atomicAdd(&lds.bins[v >> shift & 255], 1u);
            }
            __syncthreads();
            if (!threadIdx.x) {
                unsigned left = lds.need;
                int b = 255;
                for (; b > 0 && lds.bins[b] < left; --b) left -= lds.bins[b];
                lds.limit = high | unsigned(b) << shift;
                lds.need = left; // Still wanted out of this byte value.
            }
            __syncthreads();
        }
    const unsigned at = lds.limit, quota = lds.need;
    int listed = 0, matched = 0;
    if (all) __syncthreads();
    for (int first = 0; first < n; first += 256) {
        const int p = first + threadIdx.x;
        const bool valid = p < n;
        const unsigned v = valid && !all ? key(p) : 0;
        lds.equal[wave] = unsigned(__ballot(valid && !all && v == at));
        __syncthreads();
        int before = matched;
        for (int i = 0; i < 8; ++i) {
            if (i < wave) before += __popc(lds.equal[i]);
            matched += __popc(lds.equal[i]);
        }
        before += __popc(lds.equal[wave] & ((1u << lane) - 1));
        const bool take = valid && (all || v > at || (v == at && before < int(quota)));
        lds.above[wave] = unsigned(__ballot(take));
        __syncthreads();
        int to = listed;
        for (int i = 0; i < 8; ++i) {
            if (i < wave) to += __popc(lds.above[i]);
            listed += __popc(lds.above[i]);
        }
        if (take) out[to + __popc(lds.above[wave] & ((1u << lane) - 1))] = id(p);
        __syncthreads();
    }
    return listed;
}
// The unfinished pool, then -1.
__device__ __forceinline__ void end_list(int* __restrict__ out, int listed, int last, int pools) {
    if (threadIdx.x) return;
    if ((last + 1) % kPool) out[listed++] = pools;
    for (; listed < kListed; ++listed) out[listed] = -1;
}
// One workgroup a token.
__global__ __launch_bounds__(256) void k_pool_pick(const Step* __restrict__ step, const float* __restrict__ score, int* __restrict__ list,
                                                 int stride) {
    __shared__ PickSpace lds;
    const int m = blockIdx.x, last = step->pos + m, pools = (last + 1) / kPool;
    const auto* key = reinterpret_cast<const unsigned*>(score + size_t(m) * stride); // Scores are not negative.
    auto* out = list + size_t(m) * kListed;
    end_list(out, pick_pools(lds, pools, [&](int p) { return key[p]; }, [](int p) { return p; }, out), last, pools);
}

// Long rows: a histogram of the upper bits first. Only pools from the bin with the last wanted one on can be in the list, seldom
// more than a thousand, so the exact choice among them runs in the LDS. The list is the same as above.
constexpr int kCoarse = 4096, kCoarseShift = 19, kFew = 2048; // Bins, bits below them, most candidates.
struct Found {
    unsigned key;
    int pool;
};
// Counts scores [begin, end), begin a multiple of 1024.
__device__ __forceinline__ void count_coarse(unsigned* bins, const unsigned* __restrict__ key, int begin, int end) {
    for (int i = threadIdx.x; i < kCoarse; i += 256) bins[i] = 0;
    __syncthreads();
    for (int first = begin; first < end; first += 1024) {
        const int p = first + threadIdx.x * 4;
        if (p >= end) continue; // The row has room behind its last score, see launch_pools.
        const uint4 v = *reinterpret_cast<const uint4*>(key + p);
        atomicAdd(&bins[v.x >> kCoarseShift & (kCoarse - 1)], 1u);
        if (p + 1 < end) atomicAdd(&bins[v.y >> kCoarseShift & (kCoarse - 1)], 1u);
        if (p + 2 < end) atomicAdd(&bins[v.z >> kCoarseShift & (kCoarse - 1)], 1u);
        if (p + 3 < end) atomicAdd(&bins[v.w >> kCoarseShift & (kCoarse - 1)], 1u);
    }
    __syncthreads();
}
// The bin with the last wanted score, and how many scores are in it and those above. sums: [257]
__device__ __forceinline__ int coarse_limit(const unsigned* bins, unsigned* sums, unsigned* found) {
    constexpr int kEach = kCoarse / 256;
    const int t = threadIdx.x;
    unsigned c[kEach], sum = 0;
#pragma unroll
    for (int i = 0; i < kEach; ++i) sum += c[i] = bins[t * kEach + i];
    sums[t] = sum;
    __syncthreads();
    for (int o = 1; o < 256; o *= 2) {
        const unsigned v = t + o < 256 ? sums[t + o] : 0;
        __syncthreads();
        sums[t] += v;
        __syncthreads();
    }
    unsigned above = sums[t] - sum;
    if (above < unsigned(kPicked) && above + sum >= unsigned(kPicked)) { // One thread.
        int b = kEach - 1;
        for (bool on = true; on && b >= 0;) {
            above += c[b];
            if (above >= unsigned(kPicked)) on = false;
            else --b;
        }
        found[0] = t * kEach + b;
        found[1] = above;
    }
    __syncthreads();
    return int(found[0]);
}
// Appends the scores [begin, end) from a bin on, in order, by put(place, found). Returns their number.
template <class Put>
__device__ __forceinline__ int gather(unsigned* masks, const unsigned* __restrict__ key, int begin, int end, unsigned from, const Put& put) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    int count = 0;
    for (int first = begin; first < end; first += 1024) {
        unsigned v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = first + i * 256 + int(threadIdx.x) < end ? key[first + i * 256 + threadIdx.x] : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) masks[i * 8 + wave] = unsigned(__ballot(first + i * 256 + int(threadIdx.x) < end && v[i] >> kCoarseShift >= from));
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned mine = masks[i * 8 + wave];
            int to = count;
            for (int w = 0; w < 8; ++w) {
                const int n = __popc(masks[i * 8 + w]);
                if (w < wave) to += n;
                count += n;
            }
            if (mine >> lane & 1) put(to + __popc(mine & ((1u << lane) - 1)), Found{v[i], first + i * 256 + int(threadIdx.x)});
        }
        __syncthreads();
    }
    return count;
}
// One workgroup a token.
__global__ __launch_bounds__(256) void k_pool_pick_long(const Step* __restrict__ step, const float* __restrict__ score, int* __restrict__ list,
                                                      int stride) {
    __shared__ union {
        unsigned bins[kCoarse];
        Found few[kFew];
    } big;
    __shared__ PickSpace lds;
    __shared__ unsigned found[2];
    const int m = blockIdx.x, last = step->pos + m, pools = (last + 1) / kPool;
    const auto* key = reinterpret_cast<const unsigned*>(score + size_t(m) * stride);
    auto* out = list + size_t(m) * kListed;
    int listed;
    unsigned count = kFew + 1, from = 0;
    if (pools > kPicked) {
        count_coarse(big.bins, key, 0, pools);
        from = coarse_limit(big.bins, lds.bins, found);
        count = found[1];
    }
    if (count > unsigned(kFew)) listed = pick_pools(lds, pools, [&](int p) { return key[p]; }, [](int p) { return p; }, out);
    else {
        gather(lds.bins, key, 0, pools, from, [&](int to, Found f) { big.few[to] = f; });
        listed = pick_pools(lds, int(count), [&](int i) { return big.few[i].key; }, [&](int i) { return big.few[i].pool; }, out);
    }
    end_list(out, listed, last, pools);
}
// The same for a few tokens, with many workgroups for each. Space of a token: bins, zero between calls, then the number of
// candidates of each part, then the candidates, those of a part from the place of its first pool on.
constexpr int kParts = 64;
__device__ __forceinline__ int part_pools(int pools) { return max(1024, (pools + kParts * 1024 - 1) / (kParts * 1024) * 1024); }
struct TokenSpace {
    unsigned* bins;
    int* counts;
    Found* found;
};
constexpr size_t token_space(int stride) { return kCoarse * sizeof(unsigned) + kParts * 2 * sizeof(int) + size_t(stride) * sizeof(Found); }
__device__ __forceinline__ TokenSpace token_at(void* space, int m, int stride) {
    auto* at = static_cast<unsigned char*>(space) + size_t(m) * token_space(stride);
    auto* counts = reinterpret_cast<int*>(at + kCoarse * sizeof(unsigned));
    return {reinterpret_cast<unsigned*>(at), counts, reinterpret_cast<Found*>(counts + kParts * 2)};
}
__global__ __launch_bounds__(256) void k_pool_parts_count(const Step* __restrict__ step, const float* __restrict__ score, void* __restrict__ space, int stride) {
    __shared__ unsigned bins[kCoarse];
    const int m = blockIdx.y, pools = (step->pos + m + 1) / kPool, each = part_pools(pools), begin = blockIdx.x * each;
    if (begin >= pools || pools <= kPicked) return;
    count_coarse(bins, reinterpret_cast<const unsigned*>(score + size_t(m) * stride), begin, min(pools, begin + each));
    auto* to = token_at(space, m, stride).bins;
    for (int i = threadIdx.x; i < kCoarse; i += 256)
        if (bins[i]) atomicAdd(&to[i], bins[i]);
}
__global__ __launch_bounds__(256) void k_pool_parts_gather(const Step* __restrict__ step, const float* __restrict__ score, void* __restrict__ space, int stride) {
    __shared__ unsigned sums[256], found[2];
    const int m = blockIdx.y, pools = (step->pos + m + 1) / kPool, each = part_pools(pools), begin = blockIdx.x * each;
    if (begin >= pools || pools <= kPicked) return;
    const auto at = token_at(space, m, stride);
    const auto from = unsigned(coarse_limit(at.bins, sums, found));
    int count = kFew + 1;
    if (found[1] <= unsigned(kFew))
        count = gather(sums, reinterpret_cast<const unsigned*>(score + size_t(m) * stride), begin, min(pools, begin + each), from,
                       [&](int to, Found f) { at.found[begin + to] = f; });
    if (!threadIdx.x) at.counts[blockIdx.x] = count;
}
__global__ __launch_bounds__(256) void k_pool_parts_pick(const Step* __restrict__ step, const float* __restrict__ score, void* __restrict__ space,
                                                       int* __restrict__ list, int stride) {
    __shared__ Found few[kFew];
    __shared__ PickSpace lds;
    __shared__ int ends[kParts + 1];
    const int m = blockIdx.x, last = step->pos + m, pools = (last + 1) / kPool, each = part_pools(pools), parts = (pools + each - 1) / each;
    const auto at = token_at(space, m, stride);
    const auto* key = reinterpret_cast<const unsigned*>(score + size_t(m) * stride);
    auto* out = list + size_t(m) * kListed;
    int count = 0;
    if (pools > kPicked) {
        for (int i = threadIdx.x; i < kCoarse; i += 256) at.bins[i] = 0;
        if (threadIdx.x < kParts) ends[threadIdx.x + 1] = int(threadIdx.x) < parts ? at.counts[threadIdx.x] : 0;
        __syncthreads();
        if (!threadIdx.x) {
            ends[0] = 0;
            for (int i = 0; i < kParts; ++i) ends[i + 1] += ends[i];
        }
        __syncthreads();
        count = ends[kParts];
    }
    int listed;
    if (count > kFew || pools <= kPicked) listed = pick_pools(lds, pools, [&](int p) { return key[p]; }, [](int p) { return p; }, out);
    else {
        for (int i = threadIdx.x; i < count; i += 256) {
            int part = 0;
            for (int o = kParts / 2; o; o /= 2)
                if (ends[part + o] <= i) part += o;
            few[i] = at.found[part * each + i - ends[part]];
        }
        __syncthreads();
        listed = pick_pools(lds, count, [&](int i) { return few[i].key; }, [&](int i) { return few[i].pool; }, out);
    }
    end_list(out, listed, last, pools);
}

constexpr int kCells = kChunkPools * kPool;
static_assert(kCells == 32);
// Eight FP16 values, dimensions 8 * lane .. 8 * lane + 7 of a cell.
struct Half8 {
    __half2 v[4];
};
__device__ __forceinline__ Half8 cell_at(const uint16_t* cells, size_t cell) {
    Half8 h;
    __builtin_memcpy(&h, reinterpret_cast<const uint4*>(cells + cell * kHeadDim) + (threadIdx.x & 31), sizeof(h));
    return h;
}
// Eight packed FP16 values from Q8_0. Neighbours have the scale scale(i).
template <class F>
__device__ __forceinline__ uint4 widen8(uint2 codes, F&& scale) {
    int8_t q[8];
    __builtin_memcpy(q, &codes, sizeof(q));
    uint16_t h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = rdna4::kvq8::decode_value(q[i], scale(i));
    uint4 out;
    __builtin_memcpy(&out, h, sizeof(out));
    return out;
}
// Keeps values in registers up to this point. When the compiler writes to source registers of a WMMA right behind it, gfx1201
// now and then returns wrong products (see the prefill attention of muse_glimmer).
template <int N>
__device__ __forceinline__ void hold(const uint4 (&v)[N]) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const Half8v h = __builtin_bit_cast(Half8v, v[i]);
        __asm__ volatile("" : : "v"(h));
    }
#endif
}
// One wave goes through `each` chunks of a key/value head for all queries that share it. Scores come out of the WMMA with
// a query a lane and eight cells in registers, which is how the product with the values takes them. The wave leaves the
// weighted value sum, the largest score and the sum of weights relative to it: [M][kv][wave][queries][256 + 2].
template <int Queries, bool Q8>
__global__ __launch_bounds__(32) void k_attn_read(Attention a, const Step* __restrict__ step, const uint16_t* __restrict__ q,
                                                const int* __restrict__ list, float* __restrict__ part, int chunks, int each, int parts) {
    __shared__ uint4 shared[16][32]; // Queries, 16 bytes a place. Rows start in different banks.
    const int lane = threadIdx.x, line = lane & 15, half = lane >> 4;
    const int m = blockIdx.z, kv = blockIdx.y, last = step->pos + m;
    using Load = std::conditional_t<Q8, uint2, uint4>; // Eight values.
    const size_t base = size_t(kv) * a.cells;
    const auto* keys = reinterpret_cast<const Load*>(a.k) + base * 32;
    const auto* values = reinterpret_cast<const Load*>(a.v) + base * 32;
    const size_t scales = rdna4::kvq8::scale_offset(size_t(kKvHeads) * a.cells, kHeadDim);
    const auto* key_scales = reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(a.k) + scales) + base;
    const auto* value_scales = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(a.v) + scales) + base * 2;
    const auto* own = reinterpret_cast<const uint4*>(q + (size_t(m) * kKvHeads + kv) * Queries * kHeadDim);
#pragma unroll
    for (int i = 0; i < 16; ++i) shared[line][(i * 2 + half) ^ (line & 7)] = line < Queries ? own[line * 32 + i * 2 + half] : make_uint4(0, 0, 0, 0);
    __syncthreads();
    Float8v y[8][2];
    for (auto& g : y)
        for (auto& v : g) v = Float8v(0.0f);
    float top = -INFINITY, total = 0;
    const auto pool_at = [&](int i) { return list ? list[size_t(m) * kListed + i] : i; };
    for (int c = blockIdx.x * each; c < min(chunks, int(blockIdx.x + 1) * each); ++c) {
        float s[2][8];
        int pool[2][2]; // The two pools this lane's eight cells of a tile belong to.
        float most = -INFINITY;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int row_pool = pool_at(c * kChunkPools + t * 4 + line / kPool);
            const size_t row = size_t(max(0, min(row_pool * kPool + line % kPool, last)));
            const auto* k = keys + row * 32 + half;
            uint4 cell[16];
            if constexpr (Q8) {
                uint2 codes[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) codes[i] = k[i * 2];
                uint16_t d[8];
                __builtin_memcpy(d, key_scales + row, sizeof(d));
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float scale = rdna4::kvq8::fp16_decode(d[i / 2]);
                    cell[i] = widen8(codes[i], [&](int) { return scale; });
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) cell[i] = k[i * 2];
            }
            Float8v sum(0.0f);
#pragma unroll
            for (int i = 0; i < 16; ++i)
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(Half8v, cell[i]),
                                                                      __builtin_bit_cast(Half8v, shared[line][(i * 2 + half) ^ (line & 7)]), sum);
            if constexpr (Q8) hold(cell);
            for (int i = 0; i < 2; ++i) pool[t][i] = pool_at(c * kChunkPools + t * 4 + half * 2 + i);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int p = pool[t][l / kPool];
                s[t][l] = p >= 0 && p * kPool + l % kPool <= last ? sum[l] * 0.0625f : -INFINITY;
                most = fmaxf(most, s[t][l]);
            }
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
                for (int g = 0; g < 16; ++g) y[g / 2][g % 2][l] *= f;
            }
            top = next;
        }
        float added = 0;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            Half8v p;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float v = s[t][l] > -INFINITY ? __expf(s[t][l] - top) : 0.0f;
                p[l] = _Float16(v);
                added += v;
            }
            // Values of a pool lie together for each dimension. A load brings two dimensions of four cells.
            uint4 v[8][2];
            if constexpr (Q8) {
                uint2 codes[8][2], d[8][2];
#pragma unroll
                for (int g = 0; g < 8; ++g)
                    for (int i = 0; i < 2; ++i) {
                        const size_t from = size_t(max(pool[t][i], 0));
                        codes[g][i] = values[from * (kPool * kHeadDim / 8) + g * 16 + line];
                        d[g][i] = value_scales[from * 8 + g];
                    }
#pragma unroll
                for (int g = 0; g < 8; ++g)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        uint16_t s[4];
                        __builtin_memcpy(s, &d[g][i], sizeof(s));
                        const float scale[4] = {rdna4::kvq8::fp16_decode(s[0]), rdna4::kvq8::fp16_decode(s[1]), rdna4::kvq8::fp16_decode(s[2]), rdna4::kvq8::fp16_decode(s[3])};
                        v[g][i] = widen8(codes[g][i], [&](int n) { return scale[n % kPool]; });
                    }
            } else {
#pragma unroll
                for (int g = 0; g < 8; ++g)
                    for (int i = 0; i < 2; ++i) v[g][i] = values[size_t(max(pool[t][i], 0)) * (kPool * kHeadDim / 8) + g * 16 + line];
            }
            uint4 turned[16];
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                turned[g * 2] = make_uint4(v[g][0].x, v[g][0].y, v[g][1].x, v[g][1].y);
                turned[g * 2 + 1] = make_uint4(v[g][0].z, v[g][0].w, v[g][1].z, v[g][1].w);
            }
#pragma unroll
            for (int g = 0; g < 16; ++g)
                y[g / 2][g % 2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p, __builtin_bit_cast(Half8v, turned[g]), y[g / 2][g % 2]);
            if constexpr (Q8) hold(turned);
        }
        total += added + __shfl_xor(added, 16, 32);
    }
    auto* to = part + ((size_t(m) * kKvHeads + kv) * parts + blockIdx.x) * Queries * (kHeadDim + 2);
#pragma unroll
    for (int l = 0; l < 8; ++l)
        if (half * 8 + l < Queries)
            for (int g = 0; g < 8; ++g)
                *reinterpret_cast<float2*>(to + (half * 8 + l) * (kHeadDim + 2) + g * 32 + line * 2) = make_float2(y[g][0][l], y[g][1][l]);
    if (lane < Queries) *reinterpret_cast<float2*>(to + lane * (kHeadDim + 2) + kHeadDim) = make_float2(top, total);
}
// One wave a query head: joins the chunks and applies the gate.
template <int Queries>
__global__ __launch_bounds__(256) void k_attn_join(const float* __restrict__ part, const float* __restrict__ qg, Act* __restrict__ out, __half* __restrict__ out16,
                                                 int M, int chunks) {
    __shared__ float lds[8 * kHeadDim];
    const int lane = threadIdx.x & 31, id = blockIdx.x * 8 + (threadIdx.x >> 5), heads = Queries * kKvHeads;
    const int m = id / heads, h = id % heads;
    if (m >= M) { // The other waves of the workgroup still wait at the barrier.
        __syncthreads();
        return;
    }
    const auto at = [&](int c) { return part + (((size_t(m) * kKvHeads + h / Queries) * chunks + c) * Queries + h % Queries) * (kHeadDim + 2); };
    float top = -INFINITY;
    for (int c = lane; c < chunks; c += 32) top = fmaxf(top, at(c)[kHeadDim]);
    top = wave_max(top);
    float y[8] = {}, total = 0;
    for (int c = 0; c < chunks; ++c) {
        const auto* p = at(c);
        const float w = __expf(p[kHeadDim] - top);
        float v[8];
        __builtin_memcpy(v, reinterpret_cast<const float4*>(p + lane * 8), sizeof(v));
        total = fmaf(w, p[kHeadDim + 1], total);
        for (int i = 0; i < 8; ++i) y[i] = fmaf(w, v[i], y[i]);
    }
    // A wave has 8 neighbouring values a lane, a block needs one a lane: four lanes hold a block, handed out over the LDS.
    const int at_lds = (threadIdx.x >> 5) * kHeadDim;
    for (int i = 0; i < 8; ++i) lds[at_lds + lane * 8 + i] = y[i] / total;
    __syncthreads();
    const auto* gate = qg + ((size_t(m) * heads + h) * 2 + 1) * kHeadDim + lane;
    for (int i = 0; i < 8; ++i) {
        const float value = lds[at_lds + i * 32 + lane] * sigmoid(gate[i * 32]);
        if (out16) out16[(size_t(m) * heads + h) * kHeadDim + i * 32 + lane] = __float2half(value);
        else store_act(value, out[(size_t(m) * heads + h) * 8 + i]);
    }
}


constexpr int kDownParts = 16; // Workgroups that copy the down matrix of an expert.
// Copies part of an expert to its slot, and what was there to host memory if somebody wants it.
__device__ __forceinline__ void copy_in(const Job& job, size_t at, size_t bytes) {
    auto* slot = reinterpret_cast<uint4*>(job.record + at);
    const auto* from = reinterpret_cast<const uint4*>(job.from + at);
    auto* to = job.to ? reinterpret_cast<uint4*>(job.to + at) : nullptr;
    for (size_t i = threadIdx.x; i < bytes / 16; i += 256) {
        const uint4 v = from[i];
        if (to) to[i] = slot[i];
        slot[i] = v;
    }
}
// A workgroup makes 32 activations silu(gate) * up of one expert for each token it serves. A wave has four of them.
// Weights in host memory that have a slot go there first. Workgroups behind the activations do that for the down matrix.
template <typename Format, int M>
__global__ __launch_bounds__(256) void k_experts_up(Experts e, Routes r, const Act* __restrict__ x, Act* __restrict__ act, int E) {
    __shared__ float out[M][32];
    __shared__ Codes<Format> codes;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, part = blockIdx.x, first = part * 32 + wave * 4;
    const Job& job = r.jobs[blockIdx.y];
    const int expert = job.expert;
    if (part >= e.ff / 32) {
        const size_t each = (e.down_bytes + kDownParts * 16 - 1) / (kDownParts * 16) * 16, at = (part - e.ff / 32) * each;
        if (job.count > 0 && expert >= 0 && job.from && at < e.down_bytes) copy_in(job, e.down_at + at, min(each, e.down_bytes - at));
        return;
    }
    if (job.count > 0 && expert >= 0) {
        if (job.from) {
            const size_t rows = size_t(E / 256) * kSuper<Format> * 32, at = part * rows;
            copy_in(job, at, rows);
            copy_in(job, e.up_at + at, rows);
            __syncthreads();
        }
        codes.load();
    }
    exactly<M>(job.count, [&]<int N> {
        const Act* in[N];
        for (int m = 0; m < N; ++m) in[m] = x + size_t(job.route[m] / (e.top + 1)) * (E / 32);
        float v[N][8] = {};
        if (expert < 0) {
            for (int b = lane; b < E / 32; b += 32) {
                Block8 xb[N];
                for (int m = 0; m < N; ++m) xb[m] = input_at(in[m][b]);
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const auto w = weights_at(n < 4 ? e.shared_gate : e.shared_up, first + (n & 3), b, E);
                    for (int m = 0; m < N; ++m) v[m][n] += dot(w, xb[m]);
                }
            }
        } else {
            const auto* record = reinterpret_cast<const uint8_t*>(job.record);
            const size_t row = size_t(E / 256) * kSuper<Format>;
            // Eight slices left over for 32 lanes: a lane takes one of them in two of the eight rows.
            const bool spread = E / kSlice % 32 == 8;
            if (spread) {
                const int s = E / kSlice - 8 + (lane & 7), pair = lane >> 3;
                float left[N][2] = {};
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int n = pair * 2 + i;
                    Slice<Format::kParts> w;
                    read_slice<Format>(record + (n < 4 ? 0 : e.up_at) + size_t(first + (n & 3)) * row, s, w, codes);
                    for (int m = 0; m < N; ++m) left[m][i] = slice_dot<Format>(w, s, in[m]);
                }
#pragma unroll
                for (int n = 0; n < 8; ++n)
                    for (int m = 0; m < N; ++m) v[m][n] = n >> 1 == pair ? left[m][n & 1] : 0.0f;
            }
            for (int s = lane; s < E / kSlice - (spread ? 8 : 0); s += 32)
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    Slice<Format::kParts> w;
                    read_slice<Format>(record + (n < 4 ? 0 : e.up_at) + size_t(first + (n & 3)) * row, s, w, codes);
                    for (int m = 0; m < N; ++m) v[m][n] += slice_dot<Format>(w, s, in[m]);
                }
        }
#pragma unroll
        for (int m = 0; m < N; ++m) {
            sum_each(v[m]); // Lanes 0-3 have the gates, 4-7 the up values.
            const float up = __shfl_xor(v[m][0], 4, 32);
            if (lane < 4) out[m][wave * 4 + lane] = silu(v[m][0]) * up;
        }
    });
    __syncthreads();
    if (wave < job.count) store_act(out[wave][lane], act[size_t(job.route[wave]) * (e.ff / 32) + part]);
}

// Eight lanes make one output of every token. Each row of weights is read once, whatever the number of tokens. The
// weighted sum runs in the order of the ranks, so a token's result does not depend on the others in the step. A second GPU
// answers with the outputs of its routes before the sum, so it changes no result either.
template <typename Format, int M>
__global__ __launch_bounds__(256) void k_experts_down(Experts e, Routes r, const Act* __restrict__ act, float* __restrict__ out, int E, Letter letter,
                                                    const unsigned* away, unsigned* parts) {
    __shared__ __align__(16) float each[M * kMaxTop][32];
    const int lane = threadIdx.x & 7, o = threadIdx.x / 8, n = blockIdx.x * 32 + o, jobs = e.top + 1;
    const size_t row = size_t(e.ff) * kSuper<Format> / 256;
    __shared__ Codes<Format> codes;
    codes.load();
    for (int j = 0; j <= M * e.top; ++j) {
        const Job& job = r.jobs[j];
        exactly<M>(job.count, [&]<int N> {
            const Act* in[N];
            for (int m = 0; m < N; ++m) in[m] = act + size_t(job.route[m]) * (e.ff / 32);
            float v[N] = {};
            if (job.expert < 0) {
                for (int b = lane; b < e.ff / 32; b += 8) {
                    const auto w = weights_at(e.shared_down, n, b, e.ff);
                    for (int m = 0; m < N; ++m) v[m] += dot(w, input_at(in[m][b]));
                }
            } else {
                const auto* from = reinterpret_cast<const uint8_t*>(job.record) + e.down_at + size_t(n) * row;
                for (int s = lane; s < e.ff / kSlice; s += 8) {
                    Slice<Format::kParts> w;
                    read_slice<Format>(from, s, w, codes);
                    for (int m = 0; m < N; ++m) v[m] += slice_dot<Format>(w, s, in[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < N; ++m) {
                for (int i = 4; i; i >>= 1) v[m] += __shfl_xor(v[m], i, 32);
                if (!lane) each[job.route[m]][o] = v[m];
            }
        });
    }
    // Four outputs a thread of every route that goes to or comes from the other GPU.
    const auto exchange = [&](int sign, auto&& move) {
        int q = 0;
        for (int j = 0; j < M * e.top; ++j) {
            const Job& job = r.jobs[j];
#pragma clang loop unroll(disable)
            for (int i = 0; i < job.count * sign; ++i, ++q)
                if (const int part = threadIdx.x - q % 32 * 8; part >= 0 && part < 8)
                    move(reinterpret_cast<float4*>(letter.y + size_t(job.route[i]) * E + blockIdx.x * 32) + part, reinterpret_cast<float4*>(each[job.route[i]]) + part);
        }
    };
    if (away && *away) {
        if (!threadIdx.x) await<1>(&letter.call->answered, letter.number, letter.failed);
        __syncthreads();
        exchange(-1, [](const float4* there, float4* here) { *here = *there; });
    }
    __syncthreads();
    if (!parts) {
        if (lane >= M) return;
        float sum = 0;
        for (int k = 0; k < jobs; ++k) sum = fmaf(r.weights[lane * jobs + k], each[lane * jobs + k][o], sum);
        out[size_t(lane) * E + n] = sum;
        return;
    }
    exchange(1, [](float4* there, const float4* here) { *there = *here; });
    group_release();
    if (!threadIdx.x && atomicInc(parts, gridDim.x - 1) == gridDim.x - 1)
        __hip_atomic_store(&letter.call->answered, letter.number, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// All reads of a group are on their way before the first one is back.
template <int Turns>
__global__ __launch_bounds__(256) void k_receive(Letter letter, uint4* __restrict__ to, int bytes, int jobs) {
    __shared__ unsigned count;
    const int self = threadIdx.x;
    if (!self) {
        await<1>(&letter.call->number, letter.number, letter.failed);
        count = letter.call->count;
    }
    __syncthreads();
    if (!count) {
        if (self < jobs) reinterpret_cast<Job*>(to)[self].count = 0;
        return;
    }
    const auto* __restrict__ from = reinterpret_cast<const uint4*>(letter.jobs);
    uint4 read[Turns];
#pragma unroll
    for (int t = 0; t < Turns; ++t) read[t] = from[min(t * 256 + self, bytes / 16 - 1)];
#pragma unroll
    for (int t = 0; t < Turns; ++t)
        if (t * 256 + self < bytes / 16) to[t * 256 + self] = read[t];
}

// Each workgroup folds its best logit into one 64-bit maximum: the logit as an ordered integer, then the smaller index.
// scratch: [M]{best, counter, not finite, sum of exp(logit)}, zero between calls. The workgroup that finishes last reports and clears it.
struct Best {
    unsigned long long key;
    unsigned done, broken;
    float mass, unused[3];
};
__global__ __launch_bounds__(256) void k_pick(const float* __restrict__ x, Best* __restrict__ scratch, Pick* __restrict__ out, int* __restrict__ next,
                                            float* __restrict__ best_logit, Candidates* __restrict__ candidates, int n) {
    __shared__ unsigned long long key[8];
    __shared__ float lds[8];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, m = blockIdx.y;
    const auto* row = x + size_t(m) * n;
    float top = -INFINITY, mass = 0;
    int at = 0;
    bool finite = true;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float v = row[i];
        finite = finite && isfinite(v);
        mass += __expf(v);
        if (v > top) top = v, at = i;
    }
    mass = group_sum(mass, lds);
    const int bits = __float_as_int(top);
    unsigned long long mine = (unsigned long long)(unsigned(bits < 0 ? ~bits : bits | int(0x80000000))) << 32 | unsigned(~at);
    for (int o = 16; o; o >>= 1) {
        const auto other = __shfl_xor(mine, o, 32);
        mine = other > mine ? other : mine;
    }
    if (!lane) key[wave] = mine;
    auto& best = scratch[m];
    if (__ballot(!finite) && !lane) atomicOr(&best.broken, 1u);
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < 8; ++i) mine = key[i] > mine ? key[i] : mine;
    atomicMax(&best.key, mine);
    atomicAdd(&best.mass, mass);
    __threadfence();
    if (atomicInc(&best.done, gridDim.x - 1) != gridDim.x - 1) return;
    const auto won = atomicExch(&best.key, 0ull);
    const unsigned order = unsigned(won >> 32);
    const float logit = __int_as_float(int(order & 0x80000000u ? order & 0x7fffffffu : ~order));
    const int token = int(~unsigned(won));
    out[m] = {token, int(atomicExch(&best.broken, 0u)), __expf(logit) / atomicExch(&best.mass, 0.0f)};
    if (next) next[m] = token;
    if (best_logit) best_logit[m] = logit;
    if (candidates && !m) candidates->count = 0, candidates->tail = 0;
}
__global__ __launch_bounds__(256) void k_candidates(const float* __restrict__ x, const float* __restrict__ best, float gap, float inverse_temperature,
                                                  Candidates* __restrict__ out, int n) {
    __shared__ float lds[8];
    const int lane = threadIdx.x & 31;
    const float top = *best, cut = nextafterf(top - gap, -INFINITY);
    float tail = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i - int(threadIdx.x) < n; i += gridDim.x * 256) {
        const float v = i < n ? x[i] : -INFINITY;
        const unsigned taken = unsigned(__ballot(v >= cut));
        if (v < cut) tail += __expf((v - top) * inverse_temperature);
        if (!taken) continue;
        const int leader = __ffs(taken) - 1;
        const unsigned first = __shfl(lane == leader ? atomicAdd(&out->count, unsigned(__popc(taken))) : 0u, leader, 32);
        const unsigned at = first + __popc(taken & ((1u << lane) - 1));
        if (v >= cut && at < Candidates::kMost) out->entries[at] = {i, v};
    }
    tail = group_sum(tail, lds);
    if (threadIdx.x) return;
    atomicAdd(&out->tail, tail);
    if (!blockIdx.x) out->cut = cut;
}

__global__ void k_draft_join(const float* __restrict__ token, const float* __restrict__ hidden, float* __restrict__ x, int E, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] = hidden[i] + token[i / (kStreams * E) * E + i % E];
}

__global__ void k_patch(uint64_t* table, const Patch* list, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) table[list[i].index] = list[i].address;
}

[[noreturn]] void no_kernel(const char* what) { throw std::invalid_argument(std::string("qwen4exp has no ") + what + " kernel for this shape"); }

template <int Rows, int M = 1>
void gemv8(hipStream_t s, const Part8& a, const Part8& b, const Part8& c, const Act* x, int m, int k) {
    if constexpr (M < kMaxRows)
        if (m != M) return gemv8<Rows, M + 1>(s, a, b, c, x, m, k);
    const int waves = groups(a.w.rows, Rows) + groups(b.w.rows, Rows) + groups(c.w.rows, Rows);
    k_gemv8<M, Rows><<<dim3(groups(waves, 8)), dim3(256), 0, s>>>(a, b, c, x, k);
}
template <int R = 1, class F>
void with_rows(int M, F&& run) {
    if (M == R) return run(std::integral_constant<int, R>{});
    if constexpr (R < kMaxRows) return with_rows<R + 1>(M, run);
    else no_kernel("expert");
}
} // namespace

void launch_embed(hipStream_t s, const void* table, std::uint32_t type, const int* tokens, float* x, int streams, int M, int E) {
    const auto* t = static_cast<const uint8_t*>(table);
    const auto* half = static_cast<const uint16_t*>(table);
    if (ExpertFormat f; type == 23) k_embed<true><<<dim3(M), dim3(256), 0, s>>>(t, tokens, x, streams, E);
    else if (type == 20) k_embed<false><<<dim3(M), dim3(256), 0, s>>>(t, tokens, x, streams, E);
    else if (type == 30) k_embed_half<true><<<dim3(M), dim3(256), 0, s>>>(half, tokens, x, streams, E);
    else if (type == 1) k_embed_half<false><<<dim3(M), dim3(256), 0, s>>>(half, tokens, x, streams, E);
    else if (E % 256 == 0 && expert_format(type, f))
        with_format(f, [&]<class Format>(Format) { k_embed_slices<Format><<<dim3(M), dim3(64), 0, s>>>(t, tokens, x, streams, E); });
    else no_kernel("embedding");
    ok("embed");
}
void launch_mix_in(hipStream_t s, float* x, const float* b, const float* low, int low_rank, const float* gamma, float* n, Act* q,
                   int M, int E, float eps) {
    const dim3 grid(M * kStreams), block(256);
    if (E == 2048 && b) k_mix_in<true, 8><<<grid, block, 0, s>>>(x, b, low, low_rank, gamma, n, q, E, eps);
    else if (E == 2048) k_mix_in<false, 8><<<grid, block, 0, s>>>(x, b, low, low_rank, gamma, n, q, E, eps);
    else if (E == 2560 && b) k_mix_in<true, 10><<<grid, block, 0, s>>>(x, b, low, low_rank, gamma, n, q, E, eps);
    else if (E == 2560) k_mix_in<false, 10><<<grid, block, 0, s>>>(x, b, low, low_rank, gamma, n, q, E, eps);
    else no_kernel("mixer");
    ok("mixer input");
}
void launch_mix(hipStream_t s, const Mix& w, float* x, const float* b, const float* spread, float* low, float* n, Act* nq, float* mixed, Act* q,
                Meeting* meeting, int M, int E, float eps, const Router* router) {
    if (E != 2048 && E != 2560) no_kernel("mixer");
    if (router && !(router->top == 8 && E == 2048 && router->experts == 256) && !(router->top == 10 && E == 2560 && router->experts == 512)) no_kernel("router");
    with_rows(M, [&]<int R>(std::integral_constant<int, R>) {
        const auto run = [&]<bool Add, bool Columns>() {
            const dim3 grid(M * kStreams + groups(w.down.rows, 8) + E / 32 + (router ? groups(router->experts + 1, 8) : 0)), block(256);
            const auto go = [&]<int Blocks, int Top>() {
                k_mix<R, Add, Blocks, Columns, Top><<<grid, block, 0, s>>>(w, x, b, spread, low, n, nq, mixed, q, meeting, E, eps, router ? *router : Router{});
            };
            if constexpr (Add)
                if (router) return E == 2048 ? go.template operator()<8, 8>() : go.template operator()<10, 10>();
            E == 2048 ? go.template operator()<8, 0>() : go.template operator()<10, 0>();
        };
        if (b) w.up.columns ? run.template operator()<true, true>() : run.template operator()<true, false>();
        else if (router) no_kernel("router");
        else w.up.columns ? run.template operator()<false, true>() : run.template operator()<false, false>();
    });
    ok("mixer");
}
void launch_gemv8(hipStream_t s, Part8 a, Part8 b, Part8 c, const Act* x, int M, int K) {
    if (M < 1 || M > kMaxRows || K % 32) no_kernel("matrix");
    if (K > 4096) gemv8<1>(s, a, b, c, x, M, K);
    else gemv8<4>(s, a, b, c, x, M, K);
    ok("matrix");
}
void launch_linear(hipStream_t s, const Linear& l, const Step* step, const float* qkvz, const float* gates, Act* out, int M,
                   int heads, int key_heads, float eps) {
    k_linear<<<dim3(heads), dim3(256), 0, s>>>(l, step, qkvz, gates, out, M, heads, key_heads, eps);
    ok("linear attention");
}
void launch_ngram_a(hipStream_t s, const Step* step, const float* x, const float* key, const float* value, const float* norm_key,
                    const float* norm_query, const float* norm_conv, float* gated, float* ring, int M, int E, float eps) {
    k_ngram_a<<<dim3(M * kStreams), dim3(256), 0, s>>>(step, x, key, value, norm_key, norm_query, norm_conv, gated, ring, E, eps);
    ok("n-gram");
}
void launch_ngram_b(hipStream_t s, const Step* step, float* x, const float* gated, const float* ring, const float* conv, int M, int E) {
    const int total = M * kStreams * E;
    k_ngram_b<<<dim3(groups(total, 256)), dim3(256), 0, s>>>(step, x, gated, ring, conv, kStreams * E, total);
    ok("n-gram convolution");
}
void launch_attn_store(hipStream_t s, const Attention& a, const Step* step, const int (*rope)[3], const float* qg, const float* k, const float* v,
                       const float* index_k, float* index_q, uint16_t* q, int M, int heads, float eps) {
    const int each = heads + kKvHeads + 1 + (index_q ? kIndexHeads : 0);
    k_attn_store<<<dim3(groups(M * each, 8)), dim3(256), 0, s>>>(a, step, rope, qg, k, v, index_k, index_q, q, M, heads, eps);
    ok("attention input");
}
std::size_t attn_scratch(int M, int heads, int chunks) { return std::size_t(M) * heads * chunks * (kHeadDim + 2); }
int pool_stride(int cells) { return (cells / kPool + 4) / 4 * 4; }
std::size_t pool_space(int M, int cells) { return M * token_space(pool_stride(cells)); }
void launch_pools(hipStream_t s, const Attention& a, const Step* step, const float* index_q, float* score, int* list, int M, int cells,
                  void* space, const std::function<void()>& scored) {
    // MOFU_QWEN4_POOLS: 0 for the plain kernels, 1 without the parallel choice. The lists are the same.
    static const int level = [] {
        const char* v = std::getenv("MOFU_QWEN4_POOLS");
        return v && *v ? std::atoi(v) : 2;
    }();
    const int stride = pool_stride(a.cells), pools = cells / kPool;
    if (level && M >= kScoreRows) k_pool_score_tiled<<<dim3(groups(M, kScoreRows), groups(pools, kScorePools)), dim3(256), 0, s>>>(a, step, index_q, score, stride, M);
    else k_pool_score<<<dim3(min(64, groups(pools, 64)), M), dim3(256), 0, s>>>(a, step, index_q, score, stride);
    if (scored) scored();
    if (level > 1 && M <= kMaxRows && space && pools > 8192) {
        k_pool_parts_count<<<dim3(kParts, M), dim3(256), 0, s>>>(step, score, space, stride);
        k_pool_parts_gather<<<dim3(kParts, M), dim3(256), 0, s>>>(step, score, space, stride);
        k_pool_parts_pick<<<dim3(M), dim3(256), 0, s>>>(step, score, space, list, stride);
    } else if (level > 1 && pools > 2048) k_pool_pick_long<<<dim3(M), dim3(256), 0, s>>>(step, score, list, stride);
    else k_pool_pick<<<dim3(M), dim3(256), 0, s>>>(step, score, list, stride);
    ok("pools");
}
void launch_attn(hipStream_t s, const Attention& a, const Step* step, const uint16_t* q, const int* list, const float* qg, float* scratch, Act* out,
                 std::uint16_t* out16, int M, int heads, int chunks, int each) {
    // How the chunks are shared out must not depend on the number of tokens, or results would.
    const int parts = groups(chunks, each);
    const dim3 grid(parts, kKvHeads, M), join(groups(M * heads, 8));
    if (heads == 16) {
        if (a.q8) k_attn_read<8, true><<<grid, dim3(32), 0, s>>>(a, step, q, list, scratch, chunks, each, parts);
        else k_attn_read<8, false><<<grid, dim3(32), 0, s>>>(a, step, q, list, scratch, chunks, each, parts);
        k_attn_join<8><<<join, dim3(256), 0, s>>>(scratch, qg, out, reinterpret_cast<__half*>(out16), M, parts);
    } else if (heads == 24) {
        if (a.q8) k_attn_read<12, true><<<grid, dim3(32), 0, s>>>(a, step, q, list, scratch, chunks, each, parts);
        else k_attn_read<12, false><<<grid, dim3(32), 0, s>>>(a, step, q, list, scratch, chunks, each, parts);
        k_attn_join<12><<<join, dim3(256), 0, s>>>(scratch, qg, out, reinterpret_cast<__half*>(out16), M, parts);
    } else no_kernel("attention");
    ok("attention");
}
void launch_experts_up(hipStream_t s, const Experts& e, const Routes& r, const Act* x, Act* act, int M, int E) {
    with_format(e.gate_up, [&]<class F>(F) {
        with_rows(M, [&]<int R>(std::integral_constant<int, R>) {
            k_experts_up<F, R><<<dim3(e.ff / 32 + kDownParts, M * e.top + 1), dim3(256), 0, s>>>(e, r, x, act, E);
        });
    });
    ok("experts");
}
void launch_experts_down(hipStream_t s, const Experts& e, const Routes& r, const Act* act, float* out, int M, int E, const Letter& letter, const unsigned* away) {
    with_format(e.down, [&]<class F>(F) {
        with_rows(M, [&]<int R>(std::integral_constant<int, R>) {
            k_experts_down<F, R><<<dim3(E / 32), dim3(256), 0, s>>>(e, r, act, out, E, letter, away, nullptr);
        });
    });
    ok("experts");
}
void launch_receive(hipStream_t s, const Letter& letter, void* to, int M, int top, int E) {
    const int bytes = int(Letter::bytes(M, top, E)), turns = groups(bytes, 4096);
    const auto run = [&]<int T>(auto&& self) {
        if (turns == T) k_receive<T><<<dim3(1), dim3(256), 0, s>>>(letter, static_cast<uint4*>(to), bytes, M * top + 1);
        else if constexpr (T < 8) self.template operator()<T + 1>(self);
        else no_kernel("letter");
    };
    run.template operator()<1>(run);
    ok("letter");
}
void launch_away(hipStream_t s, const Experts& e, const Routes& r, const Act* x, Act* act, const Letter& letter, unsigned* parts, int M, int E) {
    with_rows(M, [&]<int R>(std::integral_constant<int, R>) {
        with_format(e.gate_up, [&]<class F>(F) { k_experts_up<F, R><<<dim3(e.ff / 32, M * e.top), dim3(256), 0, s>>>(e, r, x, act, E); });
        with_format(e.down, [&]<class F>(F) { k_experts_down<F, R><<<dim3(E / 32), dim3(256), 0, s>>>(e, r, act, letter.y, E, letter, nullptr, parts); });
    });
    ok("experts of the second GPU");
}
void launch_candidates(hipStream_t s, const float* logits, const float* best, float gap, float inverse_temperature, Candidates* out, int n) {
    k_candidates<<<dim3(64), dim3(256), 0, s>>>(logits, best, gap, inverse_temperature, out, n);
    ok("candidates");
}
void launch_draft_join(hipStream_t s, const float* token, const float* hidden, float* x, int M, int E) {
    const int total = M * kStreams * E;
    k_draft_join<<<dim3(groups(total, 256)), dim3(256), 0, s>>>(token, hidden, x, E, total);
    ok("draft input");
}
void launch_patch(hipStream_t s, std::uint64_t* table, const Patch* list, int n) {
    k_patch<<<dim3(groups(n, 32)), dim3(32), 0, s>>>(table, list, n);
    ok("expert table");
}
void launch_pick(hipStream_t s, const float* logits, void* scratch, Pick* out, int* next, float* best, Candidates* candidates, int M, int n) {
    static_assert(sizeof(Best) == kPickScratch);
    k_pick<<<dim3(64, M), dim3(256), 0, s>>>(logits, static_cast<Best*>(scratch), out, next, best, candidates, n);
    ok("pick");
}
} // namespace qx
