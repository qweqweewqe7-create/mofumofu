#include "device.hpp"

namespace rdna4::inkling2::gpu {
namespace {

// ---- State ----

// With Control (one token) the grid has kRank / 8 layers, which all mix the state and then compute eight rows each of the
// first controller matrix. k_apply_control does the rest.
template<bool Control>
__global__ __launch_bounds__(256) void k_state(const StateArgs a, int M) {
    constexpr int P = kHidden / 256;
    __shared__ float shared[7][8];
    __shared__ __align__(16) float wide[Control ? 2 * kHidden : 1];
    const int j = blockIdx.x, m = blockIdx.y, t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const std::size_t row = std::size_t(m) * kHidden;
    const bool first = blockIdx.z == 0, store = first && j == 0;

    float x[P];
#pragma unroll
    for (int i = 0; i < P; ++i) x[i] = a.base ? a.base[row + t + 256 * i] : 0.f;
    if (a.routes || a.z) {
        float z[P];
        if (a.routes) {
            MOFU_IK_EXACT
#pragma unroll
            for (int i = 0; i < P; ++i) z[i] = 0.f;
            for (int k = 0; k < kActive; ++k) {
                const float* y = (a.cold >> k & 1 ? a.routes_host : a.routes) + std::size_t(k) * kHidden;
                const float w = a.route_w[k];
#pragma unroll
                for (int i = 0; i < P; ++i) z[i] = ik_fma(w, y[t + 256 * i], z[i]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < P; ++i) z[i] = a.z[row + t + 256 * i];
        }
        float sum[P];
#pragma unroll
        for (int i = 0; i < P; ++i) sum[i] = z[i] + z[i] * a.conv[(t + 256 * i) * kTaps + kTaps - 1];
#pragma unroll
        for (int lag = 1; lag < kTaps; ++lag) {
            const float* past = lagged(a.z, a.history, kHidden, a.position, m, lag);
            if (past) {
#pragma unroll
                for (int i = 0; i < P; ++i) sum[i] += past[t + 256 * i] * a.conv[(t + 256 * i) * kTaps + kTaps - 1 - lag];
            }
        }
#pragma unroll
        for (int i = 0; i < P; ++i) x[i] += sum[i] * kStaticScale;
        if (store && M == 1) {
#pragma unroll
            for (int i = 0; i < P; ++i) a.history[std::size_t(a.position & (kHistory - 1)) * kHidden + t + 256 * i] = z[i];
        }
    }
    if (store && a.x_out) {
#pragma unroll
        for (int i = 0; i < P; ++i) a.x_out[row + t + 256 * i] = x[i];
    }
    if (!a.norm_out && !a.outputs) return;

    float square[1] = {0.f};
#pragma unroll
    for (int i = 0; i < P; ++i) square[0] += x[i] * x[i];
    group_sum(square, shared);
    const float inverse = rsqrtf(square[0] * (1.f / kHidden) + kEps);
#pragma unroll
    for (int i = 0; i < P; ++i) x[i] *= inverse;
    if (store && a.norm_out) {
#pragma unroll
        for (int i = 0; i < P; ++i) a.norm_out[row + t + 256 * i] = x[i];
    }
    if (!a.outputs) return;

    // Softmax over the depth stack, and over the bank for the message. Bank entries take places 5 and 6.
    const float* query = a.query[j];
    const float* message = a.message[j];
    const int blocks = a.depth.count;
    float state[4][P], bank[2][P], q[P], p[7];
#pragma unroll
    for (int i = 0; i < P; ++i) q[i] = query[t + 256 * i] * kDepthScale;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        p[s] = 0.f;
        const float* from = a.depth.blocks[s];
        if (s < blocks) {
#pragma unroll
            for (int i = 0; i < P; ++i) {
                state[s][i] = from[row + t + 256 * i];
                p[s] += state[s][i] * q[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < P; ++i) state[s][i] = 0.f;
        }
    }
    p[4] = p[5] = p[6] = 0.f;
#pragma unroll
    for (int i = 0; i < P; ++i) p[4] += x[i] * q[i];
    if (a.bank) {
#pragma unroll
        for (int i = 0; i < P; ++i) {
            const float w = message[t + 256 * i] * kDepthScale;
            bank[0][i] = a.bank[row + t + 256 * i];
            bank[1][i] = a.bank_out[row + t + 256 * i];
            p[5] += bank[0][i] * w;
            p[6] += bank[1][i] * w;
        }
    }
    group_sum(p, shared);
    float top = p[4], total = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) top = s < blocks ? fmaxf(top, p[s]) : top;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        p[s] = s < blocks || s == 4 ? __expf(p[s] - top) : 0.f;
        total += p[s];
    }
    total = 1.f / total;
    float u[P];
#pragma unroll
    for (int i = 0; i < P; ++i) {
        u[i] = p[4] * x[i];
#pragma unroll
        for (int s = 0; s < 4; ++s) u[i] += p[s] * state[s][i];
        u[i] *= total;
    }

    if (a.bank) {
        const float most = fmaxf(p[5], p[6]), e0 = __expf(p[5] - most), e1 = __expf(p[6] - most), both = 1.f / (e0 + e1);
        float msg[P], squares[2] = {0.f, 0.f};
#pragma unroll
        for (int i = 0; i < P; ++i) {
            msg[i] = (e0 * bank[0][i] + e1 * bank[1][i]) * both;
            squares[0] += u[i] * u[i];
            squares[1] += msg[i] * msg[i];
        }
        group_sum(squares, shared);
        const float iu = rsqrtf(squares[0] * (1.f / kHidden) + kEps), im = rsqrtf(squares[1] * (1.f / kHidden) + kEps);
        if constexpr (!Control) {
#pragma unroll
            for (int i = 0; i < P; ++i) {
                const int c = t + 256 * i;
                a.mixed[j][row + c] = u[i];
                a.messages[j][row + c] = msg[i];
                a.joined[j][2 * row + c] = static_cast<_Float16>(u[i] * iu);
                a.joined[j][2 * row + kHidden + c] = static_cast<_Float16>(msg[i] * im);
            }
        } else {
#pragma unroll
            for (int i = 0; i < P; ++i) {
                wide[t + 256 * i] = u[i] * iu;
                wide[kHidden + t + 256 * i] = msg[i] * im;
            }
            __syncthreads();
            const int r = blockIdx.z * 8 + wave;
            const float* w = a.control.down[j] + std::size_t(r) * 2 * kHidden + lane * 4;
            float sum = 0.f;
#pragma unroll
            for (int c = 0; c < 2 * kHidden; c += 128 * 12) {
                float4 v[12];
#pragma unroll
                for (int i = 0; i < 12; ++i) v[i] = *reinterpret_cast<const float4*>(w + c + 128 * i);
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    const float4 in = *reinterpret_cast<const float4*>(&wide[c + 128 * i + lane * 4]);
                    sum += v[i].x * in.x + v[i].y * in.y + v[i].z * in.z + v[i].w * in.w;
                }
            }
            sum = wave_sum(sum);
            if (!lane) a.control_scratch[j].rank[r] = sum;
            if (first) {
#pragma unroll
                for (int i = 0; i < P; ++i) {
                    a.control_scratch[j].mixed[t + 256 * i] = u[i];
                    a.control_scratch[j].message[t + 256 * i] = msg[i];
                }
            }
        }
        return;
    }
    float last[1] = {0.f};
#pragma unroll
    for (int i = 0; i < P; ++i) last[0] += u[i] * u[i];
    group_sum(last, shared);
    const float scale = rsqrtf(last[0] * (1.f / kHidden) + kEps);
#pragma unroll
    for (int i = 0; i < P; ++i) {
        const int c = t + 256 * i;
        const float v = u[i] * scale * a.norm[j][c];
        if (a.out[j]) a.out[j][row + c] = v;
        if (a.out16[j]) a.out16[j][row + c] = static_cast<_Float16>(v);
    }
}

// Grid (outputs, 9): 256 channels each, the last one to finish normalizes the output.
__global__ __launch_bounds__(256) void k_apply_control(const StateArgs a) {
    constexpr int P = kHidden / 256, kAtOnce = 8;
    __shared__ float tanhs[2][256], shared[1][8];
    __shared__ bool last;
    const int j = blockIdx.x, part = blockIdx.y, t = threadIdx.x, lane = t & 31, wave = t >> 5;
    auto& scratch = a.control_scratch[j];
    const float r0 = scratch.rank[2 * lane], r1 = scratch.rank[2 * lane + 1];
    for (int r = 0; r < 32; r += kAtOnce) {
        const std::size_t from = std::size_t(part * 256 + wave * 32 + r) * kRank;
        const auto* f = reinterpret_cast<const float2*>(a.control.forget[j] + from) + lane;
        const auto* g = reinterpret_cast<const float2*>(a.control.gain[j] + from) + lane;
        float2 fv[kAtOnce], gv[kAtOnce];
#pragma unroll
        for (int i = 0; i < kAtOnce; ++i) {
            fv[i] = f[i * kRank / 2];
            gv[i] = g[i * kRank / 2];
        }
        float fs = 0.f, gs = 0.f; // Lane i keeps the sums of row i.
#pragma unroll
        for (int i = 0; i < kAtOnce; ++i) {
            const float v = wave_sum(fv[i].x * r0 + fv[i].y * r1), w = wave_sum(gv[i].x * r0 + gv[i].y * r1);
            if (lane == i) fs = v, gs = w;
        }
        if (lane < kAtOnce) {
            tanhs[0][wave * 32 + r + lane] = tanhf(fs);
            tanhs[1][wave * 32 + r + lane] = tanhf(gs);
        }
    }
    __syncthreads();
    const float u = scratch.mixed[part * 256 + t];
    scratch.out[part * 256 + t] = u - tanhs[0][t] * u + tanhs[1][t] * scratch.message[part * 256 + t];
    __threadfence();
    __syncthreads();
    if (!t) last = atomicAdd(scratch.counter, 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (!t) *scratch.counter = 0;
    float v[P], sum[1] = {0.f};
#pragma unroll
    for (int i = 0; i < P; ++i) {
        v[i] = scratch.out[t + 256 * i];
        sum[0] += v[i] * v[i];
    }
    group_sum(sum, shared);
    const float scale = rsqrtf(sum[0] * (1.f / kHidden) + kEps);
#pragma unroll
    for (int i = 0; i < P; ++i) a.out[j][t + 256 * i] = v[i] * scale * a.norm[j][t + 256 * i];
}

__global__ __launch_bounds__(256) void k_reduce_routes(const float* __restrict__ routes, const float* __restrict__ weights,
                                                       float* __restrict__ z) {
    MOFU_IK_EXACT
    const int m = blockIdx.x, t = threadIdx.x;
    float sum[kHidden / 256] = {};
    for (int k = 0; k < kActive; ++k) {
        const float* y = routes + (std::size_t(m) * kActive + k) * kHidden + t;
        const float w = weights[m * kActive + k];
#pragma unroll
        for (int i = 0; i < kHidden / 256; ++i) sum[i] = ik_fma(w, y[256 * i], sum[i]);
    }
#pragma unroll
    for (int i = 0; i < kHidden / 256; ++i) z[std::size_t(m) * kHidden + t + 256 * i] = sum[i];
}

struct HistoryCopies { HistoryCopy c[4]; };
__global__ void k_save_history(const HistoryCopies a, int M, int position) {
    const auto& c = a.c[blockIdx.x];
    const int m = M - 1 - int(blockIdx.y);
    if (m < 0) return;
    for (int i = threadIdx.x; i < c.channels; i += blockDim.x)
        c.ring[std::size_t((position + m) & (kHistory - 1)) * c.channels + i] = c.src[std::size_t(m) * c.channels + i];
}

// ---- Keys, values and queries ----

template<bool Q8> __device__ __forceinline__ void store_cache(void* cache, std::size_t cell, std::size_t cells, int lane, const float (&v)[4]) {
    if constexpr (Q8) {
        float most = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int o = 4; o; o >>= 1) most = fmaxf(most, __shfl_xor(most, o, 32));
        const std::uint16_t scale = rounded(kvq8::encode_scale(most));
        const float inverse = kvq8::inverse_scale(scale);
        std::uint32_t word = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) word |= std::uint32_t(std::uint8_t(kvq8::encode_value(v[i], inverse))) << (8 * i);
        auto* bytes = static_cast<std::uint8_t*>(cache);
        reinterpret_cast<std::uint32_t*>(bytes + cell * kHeadDim)[lane] = word;
        if (!(lane & 7)) reinterpret_cast<std::uint16_t*>(bytes + kvq8::scale_offset(cells, kHeadDim))[cell * 4 + (lane >> 3)] = scale;
    } else {
        auto* out = static_cast<std::uint16_t*>(cache) + cell * kHeadDim + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = kvq8::fp16_encode(v[i]);
    }
}

// Wave 0 the key, 1 the value, 2..4 the queries and 5..7 the relative vectors of the heads that share them.
template<bool Q8> __global__ __launch_bounds__(256) void k_kv(const KvArgs a, int M) {
    const int head = blockIdx.x, m = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5, d = lane * 4;
    const int position = a.position + m;
    if (wave < 2) {
        const float* raw = wave ? a.v : a.k;
        const float* conv = (wave ? a.v_conv : a.k_conv) + (head * kHeadDim + d) * kTaps;
        const float* taps = wave ? a.v_taps : a.k_taps;
        float* ring = wave ? a.v_history : a.k_history;
        if (taps) taps += (m * kKvHeads + head) * kTaps;
        float z[4], sum[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] = z[i] = raw[std::size_t(m) * kKv + head * kHeadDim + d + i];
#pragma unroll
        for (int lag = 0; lag < kTaps; ++lag) {
            const float* past = lag ? lagged(raw, ring, kKv, a.position, m, lag) : raw + std::size_t(m) * kKv;
            if (!past) continue;
            const float dynamic = taps ? taps[lag] : 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[i] += past[head * kHeadDim + d + i] * (conv[i * kTaps + kTaps - 1 - lag] + dynamic);
        }
        const float scale = taps ? kDynamicScale : kStaticScale;
        float square = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum[i] *= scale;
            square += sum[i] * sum[i];
        }
        square = wave_sum(square);
        const float norm = wave ? rsqrtf(square * (1.f / kHeadDim) + a.eps) : a.limit / fmaxf(sqrtf(square), a.limit);
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] *= norm;
        const std::size_t cells = std::size_t(kKvHeads) * a.cells;
        store_cache<Q8>(wave ? a.v_cache : a.k_cache, std::size_t(head) * a.cells + position % a.cells, cells, lane, sum);
        if (M == 1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) ring[std::size_t(position & (kHistory - 1)) * kKv + head * kHeadDim + d + i] = z[i];
        }
        return;
    }
    const float tau = a.tau_alpha > 0.f ? 1.f + a.tau_alpha * logf(fmaxf(1.f, (float(position) + 1.f) / a.tau_floor)) : 1.f;
    const int h = head * (kHeads / kKvHeads) + (wave - 2) % 3;
    if (wave < 5) {
        float* q = a.q + std::size_t(m) * kQ + h * kHeadDim + d;
        const float* clip = a.q_clip + h * kHeadDim + d;
        float v[4], square = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = q[i] * clip[i];
            square += v[i] * v[i];
        }
        const float scale = a.limit / fmaxf(sqrtf(wave_sum(square)), a.limit) * tau;
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = v[i] * scale;
    } else {
        const bool used = lane < kRelDim;
        float* r = a.rel + std::size_t(m) * kRel + h * kRelDim + (used ? lane : 0);
        const float v = used ? *r * a.rel_clip[h * kRelDim + lane] : 0.f;
        const float scale = a.rel_limit / fmaxf(sqrtf(wave_sum(v * v)), a.rel_limit) * tau;
        if (used) *r = v * scale;
    }
}

// ---- Decode attention ----

template<bool Q8> struct CacheRow { // Four values per lane of one 128-wide row.
    std::uint32_t a, b;
    __device__ __forceinline__ void load(const void* cache, std::size_t cell, std::size_t cells, int lane) {
        const auto* bytes = static_cast<const std::uint8_t*>(cache);
        if constexpr (Q8) {
            a = reinterpret_cast<const std::uint32_t*>(bytes + cell * kHeadDim)[lane];
            b = reinterpret_cast<const std::uint16_t*>(bytes + kvq8::scale_offset(cells, kHeadDim))[cell * 4 + (lane >> 3)];
        } else {
            const uint2 v = reinterpret_cast<const uint2*>(bytes + cell * kHeadDim * 2)[lane];
            a = v.x, b = v.y;
        }
    }
    __device__ __forceinline__ void values(float (&v)[4]) const {
        if constexpr (Q8) {
            const float scale = kvq8::fp16_decode(std::uint16_t(b));
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = kvq8::fp16_decode(rounded(kvq8::decode_value(std::int8_t(a >> (8 * i)), scale)));
        } else {
            v[0] = kvq8::fp16_decode(std::uint16_t(a)), v[1] = kvq8::fp16_decode(std::uint16_t(a >> 16));
            v[2] = kvq8::fp16_decode(std::uint16_t(b)), v[3] = kvq8::fp16_decode(std::uint16_t(b >> 16));
        }
    }
};

// Grid (KV heads, parts), one wave per query head. The last part to finish merges those of its three heads.
template<bool Q8>
__global__ __launch_bounds__(96) void k_attention(const AttentionArgs a, float* __restrict__ partial,
                                                  std::uint32_t* __restrict__ counters, float* __restrict__ out) {
    constexpr int kTile = 8;
    __shared__ bool last;
    const int kv = blockIdx.x, part = blockIdx.y, parts = gridDim.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int h = kv * 3 + wave, d = lane * 4, pos = a.position;
    const int first = a.window && pos >= a.window ? pos - a.window + 1 : 0;
    const int length = (pos - first + 1 + parts - 1) / parts;
    const int begin = first + part * length, end = min(pos + 1, begin + length);
    float q[4], o[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = a.q[h * kHeadDim + d + i] * kKeyScale;
    const float rel = lane < kRelDim ? a.rel[h * kRelDim + lane] : 0.f;
    // The sink: an entry of its own whose value is zero.
    float top = part ? -1e30f : a.sinks[h], total = part ? 0.f : 1.f;
    const std::size_t cells = std::size_t(kKvHeads) * a.cells;
    for (int from = begin; from < end; from += kTile) {
        CacheRow<Q8> keys[kTile], values[kTile];
        float bias[kTile];
        const int slot0 = from % a.cells;
#pragma unroll
        for (int i = 0; i < kTile; ++i) { // Cells past the end read the last one and are masked below.
            const int at = min(i, end - 1 - from);
            int slot = slot0 + at;
            slot -= slot >= a.cells ? a.cells : 0;
            const std::size_t cell = std::size_t(kv) * a.cells + slot;
            keys[i].load(a.k_cache, cell, cells, lane);
            values[i].load(a.v_cache, cell, cells, lane);
            const int distance = pos - from - at;
            bias[i] = lane < kRelDim && distance < kRelExtent ? a.rel_bias[distance * kRelDim + (lane & 15)] : 0.f;
        }
        float score[kTile], best = top;
#pragma unroll
        for (int i = 0; i < kTile; ++i) {
            float k[4];
            keys[i].values(k);
            score[i] = wave_sum(q[0] * k[0] + q[1] * k[1] + q[2] * k[2] + q[3] * k[3] + rel * bias[i]);
            if (from + i >= end) score[i] = -1e30f;
            best = fmaxf(best, score[i]);
        }
        const float keep = __expf(top - best);
        top = best;
        total *= keep;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= keep;
#pragma unroll
        for (int i = 0; i < kTile; ++i) {
            const float p = score[i] > -1e29f ? __expf(score[i] - best) : 0.f;
            float v[4];
            values[i].values(v);
            total += p;
#pragma unroll
            for (int c = 0; c < 4; ++c) o[c] += p * v[c];
        }
    }
    if (parts > 1) {
        float* mine = partial + (std::size_t(part) * kHeads + h) * 130;
#pragma unroll
        for (int i = 0; i < 4; ++i) mine[d + i] = o[i];
        if (!lane) mine[128] = top, mine[129] = total;
        __threadfence();
        __syncthreads();
        if (!threadIdx.x) last = atomicAdd(&counters[kv], 1u) == std::uint32_t(parts - 1);
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (!threadIdx.x) counters[kv] = 0;
        // Many loads at once, because each one takes long and the parts are few.
        constexpr int kAtOnce = 16;
        const auto at = [&](int s) __attribute__((always_inline)) { return partial + (std::size_t(min(s, parts - 1)) * kHeads + h) * 130; };
        top = -1e30f;
        for (int s = 0; s < parts; s += kAtOnce) {
            float v[kAtOnce];
#pragma unroll
            for (int i = 0; i < kAtOnce; ++i) v[i] = at(s + i)[128];
#pragma unroll
            for (int i = 0; i < kAtOnce; ++i) top = fmaxf(top, v[i]);
        }
        total = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = 0.f;
        for (int s = 0; s < parts; s += kAtOnce) {
            float ends[kAtOnce][2], v[kAtOnce][4];
#pragma unroll
            for (int i = 0; i < kAtOnce; ++i) {
                const float* p = at(s + i);
                ends[i][0] = p[128], ends[i][1] = p[129];
#pragma unroll
                for (int c = 0; c < 4; ++c) v[i][c] = p[d + c];
            }
#pragma unroll
            for (int i = 0; i < kAtOnce; ++i) {
                const float w = s + i < parts ? __expf(ends[i][0] - top) : 0.f;
                total += ends[i][1] * w;
#pragma unroll
                for (int c = 0; c < 4; ++c) o[c] += v[i][c] * w;
            }
        }
    }
    const float inverse = 1.f / total;
#pragma unroll
    for (int i = 0; i < 4; ++i) out[h * kHeadDim + d + i] = o[i] * inverse * sigmoid(a.gate[h * kHeadDim + d + i]);
}

// ---- Matrix-vector products ----

// Q8_0 row times x: Steps * 128 columns, x in lane order.
template<int Steps> __device__ __forceinline__ float dot_q8(const std::uint8_t* row, const float (&x)[Steps][4]) {
    MOFU_IK_EXACT
    const int lane = threadIdx.x & 31, block = lane >> 3, word = lane & 7;
    std::uint32_t codes[Steps];
    std::uint16_t scales[Steps];
#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        const auto* b = row + i * 136 + block * 34;
        scales[i] = *reinterpret_cast<const std::uint16_t*>(b);
        __builtin_memcpy(&codes[i], b + 2 + 4 * word, 4);
    }
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        float sum = float(std::int8_t(codes[i])) * x[i][0];
#pragma unroll
        for (int k = 1; k < 4; ++k) sum = ik_fma(float(std::int8_t(codes[i] >> (8 * k))), x[i][k], sum);
        acc = ik_fma(sum, kvq8::fp16_decode(scales[i]), acc);
    }
    return wave_sum(acc);
}

__device__ __forceinline__ std::uint32_t halves(std::uint32_t nibbles) { // Four magnitudes of kFp4Values, doubled.
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, nibbles & 0x07070707u);
#else
    return nibbles;
#endif
}
__device__ __forceinline__ float signed_byte(std::uint32_t magnitudes, std::uint32_t nibbles, int k) {
    const float v = float(magnitudes >> (8 * k) & 255u);
    return __uint_as_float(__float_as_uint(v) ^ (nibbles << (28 - 8 * k) & 0x80000000u));
}

// NVFP4 row times x: Blocks / 4 steps of 256 columns, the last one maybe half full.
template<int Blocks, int Steps> __device__ __forceinline__ float dot_nvfp4(const std::uint8_t* row, const float (&x)[Steps][8]) {
    MOFU_IK_EXACT
    static_assert(Steps == (Blocks + 3) / 4);
    const int lane = threadIdx.x & 31, block = lane >> 3, word = lane & 7;
    std::uint32_t codes[Steps], scales[Steps];
#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        const bool present = 4 * i + block < Blocks;
        const auto* b = row + i * 144 + (present ? block : 0) * 36;
        codes[i] = *reinterpret_cast<const std::uint32_t*>(b + 4 + 4 * word);
        scales[i] = b[word >> 1];
        if (!present) codes[i] = 0;
    }
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        const std::uint32_t lo = halves(codes[i]), high = codes[i] >> 4, hi = halves(high);
        float sum = signed_byte(lo, codes[i], 0) * x[i][0];
#pragma unroll
        for (int k = 1; k < 4; ++k) sum = ik_fma(signed_byte(lo, codes[i], k), x[i][k], sum);
#pragma unroll
        for (int k = 0; k < 4; ++k) sum = ik_fma(signed_byte(hi, high, k), x[i][4 + k], sum);
        acc = ik_fma(sum, ik_half_scale(scales[i]), acc);
    }
    return wave_sum(acc);
}

template<int Steps> __device__ __forceinline__ void lanes_q8(const float* x, float (&out)[Steps][4]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(x + 128 * i + 4 * lane);
        out[i][0] = v.x, out[i][1] = v.y, out[i][2] = v.z, out[i][3] = v.w;
    }
}
template<int Blocks, int Steps> __device__ __forceinline__ void lanes_nvfp4(const float* x, float (&out)[Steps][8]) {
    const int lane = threadIdx.x & 31, block = lane >> 3, word = lane & 7;
#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        const bool present = 4 * i + block < Blocks;
        const float* from = x + (4 * i + (present ? block : 0)) * 64 + 16 * (word >> 1) + 4 * (word & 1);
        const float4 a = *reinterpret_cast<const float4*>(from), b = *reinterpret_cast<const float4*>(from + 8);
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) out[i][k] = present ? v[k] : 0.f;
    }
}

constexpr int kGemvWaves = 4;
// Rows per wave, one after the other. The attention output alone has too few rows for all compute units otherwise.
constexpr int gemv_rows(int cols) { return cols == kQ ? 8 : 16; }
struct GemvArgs { GemvPart part[kGemvParts]; int end[kGemvParts]; int count; };

template<int Cols> __global__ __launch_bounds__(kGemvWaves * 32) void k_gemv(const GemvArgs a) {
    constexpr int Steps = Cols / 128, kGemvRows = gemv_rows(Cols);
    int p = 0;
    while (int(blockIdx.x) >= a.end[p]) ++p;
    const auto& part = a.part[p];
    const int lane = threadIdx.x & 31, tile = blockIdx.x - (p ? a.end[p - 1] : 0);
    const int from = (tile * kGemvWaves + int(threadIdx.x >> 5)) * kGemvRows, to = min(part.rows, from + kGemvRows);
    if (from >= to) return;
    const std::uint8_t* w = part.w;
    float* y = part.y;
    float x[Steps][4];
    lanes_q8(part.x, x);
    if (part.type == kWeightQ8) {
        for (int r = from; r < to; ++r) {
            const float v = dot_q8(w + std::size_t(r) * (Cols / 32 * 34), x);
            if (!lane) y[r] = v;
        }
    } else {
        for (int r = from; r < to; ++r) {
            const auto* row = reinterpret_cast<const uint2*>(w + std::size_t(r) * Cols * 2);
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < Steps; ++i) {
                const uint2 v = row[32 * i + lane];
                sum += bf16(v.x & 0xffffu) * x[i][0] + bf16(v.x >> 16) * x[i][1] + bf16(v.y & 0xffffu) * x[i][2] + bf16(v.y >> 16) * x[i][3];
            }
            sum = wave_sum(sum);
            if (!lane) y[r] = sum;
        }
    }
}

__global__ __launch_bounds__(kGemvWaves * 32) void k_head(const std::uint8_t* __restrict__ w, const float* __restrict__ in,
                                                          float* __restrict__ logits, int rows, float cap) {
    constexpr int kRows = gemv_rows(kHidden);
    const int lane = threadIdx.x & 31;
    const int from = (blockIdx.x * kGemvWaves + int(threadIdx.x >> 5)) * kRows, to = min(rows, from + kRows);
    if (from >= to) return;
    float x[kHidden / 128][4];
    lanes_q8(in, x);
    float mine = 0.f;
    for (int r = from; r < to; ++r) {
        const float y = dot_q8(w + std::size_t(r) * (kHidden / 32 * 34), x);
        if (lane == r - from) mine = y;
    }
    if (from + lane < to) logits[from + lane] = tanhf(mine * (1.f / cap)) * cap;
}

template<class Get> __device__ __forceinline__ Best group_best(Get get, int count, Best* shared) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    float value = -3e38f;
    int id = 0x7fffffff;
    int bad = 0;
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
    value = lane < 8 ? shared[lane].logit : -3e38f;
    id = lane < 8 ? shared[lane].id : 0x7fffffff;
    bad = lane < 8 ? int(shared[lane].bad) : 0;
    reduce();
    return {id, value, std::uint32_t(bad)};
}
constexpr int kBestParts = 256;
__global__ __launch_bounds__(256) void k_argmax_parts(const float* __restrict__ logits, int rows, Best* __restrict__ out) {
    __shared__ __align__(16) char room[8 * sizeof(Best)];
    const int length = (rows + kBestParts - 1) / kBestParts, from = blockIdx.x * length;
    const Best b = group_best([&](int i) __attribute__((always_inline)) { return Best{from + i, logits[from + i], 0}; },
                              max(0, min(length, rows - from)), reinterpret_cast<Best*>(room));
    if (!threadIdx.x) out[blockIdx.x] = b;
}
__global__ __launch_bounds__(256) void k_argmax(const Best* __restrict__ parts, Best* __restrict__ out) {
    __shared__ __align__(16) char room[8 * sizeof(Best)];
    const Best b = group_best([&](int i) __attribute__((always_inline)) { return parts[i]; }, kBestParts, reinterpret_cast<Best*>(room));
    if (!threadIdx.x) *out = b;
}

__global__ __launch_bounds__(256) void k_candidates(const float* __restrict__ logits, int rows, const Best* __restrict__ best,
                                                    float gap, std::uint32_t* __restrict__ counter, std::int32_t* __restrict__ out,
                                                    int capacity) {
    const float limit = best->logit - gap;
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows + lane; i += gridDim.x * blockDim.x) {
        const float v = i < rows ? logits[i] : -3e38f;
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

// ---- Router ----

__global__ __launch_bounds__(128) void k_route(const float* __restrict__ w, const float* __restrict__ bias,
                                               const float* __restrict__ x, float* __restrict__ logits,
                                               std::uint32_t* __restrict__ counter, std::int32_t* __restrict__ ids,
                                               float* __restrict__ weights, float scale, RouteHost* host, std::uint32_t sequence) {
    __shared__ bool last;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, e = blockIdx.x * 4 + wave;
    const float* row = w + std::size_t(e) * kHidden + lane * 4;
    float4 v[kHidden / 128];
#pragma unroll
    for (int i = 0; i < kHidden / 128; ++i) v[i] = *reinterpret_cast<const float4*>(row + 128 * i);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < kHidden / 128; ++i) {
        const float4 in = *reinterpret_cast<const float4*>(x + 128 * i + lane * 4);
        sum += v[i].x * in.x + v[i].y * in.y + v[i].z * in.z + v[i].w * in.w;
    }
    sum = wave_sum(sum);
    if (!lane) logits[e] = sum;
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (!wave) choose(logits, bias, scale, ids, weights, host ? host->ids : nullptr);
    if (host) for (int i = threadIdx.x; i < kHidden; i += 128) host->x[i] = x[i];
    __syncthreads();
    if (!threadIdx.x) {
        *counter = 0;
        if (host) {
            __threadfence_system();
            *reinterpret_cast<volatile std::uint32_t*>(&host->sequence) = sequence;
        }
    }
}

// ---- Experts, bit for bit as in experts_cpu.cpp ----

constexpr int kExpertWaves = 8, kPairs = 8, kDownRows = 16; // Work of one wave.

template<bool Nvfp4> __global__ __launch_bounds__(kExpertWaves * 32) void k_expert_up(const ExpertArgs a, const float* __restrict__ in,
                                                                                      float* __restrict__ hidden) {
    MOFU_IK_EXACT
    const int k = blockIdx.y, lane = threadIdx.x & 31, from = (blockIdx.x * kExpertWaves + int(threadIdx.x >> 5)) * kPairs;
    const int e = a.ids[k];
    const std::uint8_t* w = a.refs[e].gate_up;
    if (!w) return;
    constexpr int Steps = Nvfp4 ? 9 : 18, Words = Nvfp4 ? 8 : 4;
    constexpr std::size_t kRow = Nvfp4 ? kHidden / 64 * 36 : kHidden / 32 * 34;
    float x[Steps][Words];
    if constexpr (Nvfp4) lanes_nvfp4<kHidden / 64>(in, x);
    else lanes_q8(in, x);
    const float side = Nvfp4 ? a.gate_up_scale[e] : 1.f;
    float gate = 0.f, up = 0.f;
#pragma clang loop unroll(disable)
    for (int r = 0; r < 2 * kPairs; ++r) {
        const int row = r < kPairs ? from + r : kFf + from + r - kPairs;
        float y;
        if constexpr (Nvfp4) y = dot_nvfp4<kHidden / 64>(w + row * kRow, x);
        else y = dot_q8(w + row * kRow, x);
        y = y * side;
        if (lane == r) gate = y;
        if (lane + kPairs == r) up = y;
    }
    if (lane < kPairs) hidden[k * kFf + from + lane] = ik_situ(gate, up);
}

template<bool Nvfp4> __global__ __launch_bounds__(kExpertWaves * 32) void k_expert_down(const ExpertArgs a, const float* __restrict__ hidden,
                                                                                        float* __restrict__ out) {
    MOFU_IK_EXACT
    const int k = blockIdx.y, lane = threadIdx.x & 31, from = (blockIdx.x * kExpertWaves + int(threadIdx.x >> 5)) * kDownRows;
    const int e = a.ids[k];
    const std::uint8_t* w = a.refs[e].down;
    if (!w) return;
    constexpr int Steps = Nvfp4 ? 5 : 9, Words = Nvfp4 ? 8 : 4;
    constexpr std::size_t kRow = Nvfp4 ? kFf / 64 * 36 : kFf / 32 * 34;
    float x[Steps][Words];
    if constexpr (Nvfp4) lanes_nvfp4<kFf / 64>(hidden + k * kFf, x);
    else lanes_q8(hidden + k * kFf, x);
    const float side = Nvfp4 ? a.down_scale[e] : 1.f;
    float mine = 0.f;
#pragma clang loop unroll(disable)
    for (int r = 0; r < kDownRows; ++r) {
        float y;
        if constexpr (Nvfp4) y = dot_nvfp4<kFf / 64>(w + (from + r) * kRow, x);
        else y = dot_q8(w + (from + r) * kRow, x);
        if (lane == r) mine = y;
    }
    if (lane < kDownRows) out[k * kHidden + from + lane] = mine * side;
}

__global__ void k_fill(float* dst, std::size_t n) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x) dst[i] = 0.f;
}

} // namespace

void launch_state(hipStream_t s, const StateArgs& a, int M) {
    const dim3 grid(std::max(1, a.outputs), M);
    if (a.bank && a.outputs && !a.joined[0]) {
        k_state<true><<<dim3(a.outputs, 1, kRank / 8), 256, 0, s>>>(a, M);
        k_apply_control<<<dim3(a.outputs, kHidden / 256), 256, 0, s>>>(a);
    } else k_state<false><<<grid, 256, 0, s>>>(a, M);
}
void launch_reduce_routes(hipStream_t s, const float* routes, const float* weights, float* z, int M) {
    k_reduce_routes<<<M, 256, 0, s>>>(routes, weights, z);
}
void launch_save_history(hipStream_t s, const HistoryCopy (&copies)[4], int count, int M, int position) {
    HistoryCopies a{};
    for (int i = 0; i < count; ++i) a.c[i] = copies[i];
    k_save_history<<<dim3(count, std::min(M, kHistory)), 256, 0, s>>>(a, M, position);
}
void launch_gemv(hipStream_t s, const GemvPart* parts, int count, int cols) {
    GemvArgs a{};
    int tiles = 0;
    const int per = kGemvWaves * gemv_rows(cols);
    for (int i = 0; i < count; ++i) {
        a.part[i] = parts[i];
        a.end[i] = tiles += (parts[i].rows + per - 1) / per;
    }
    a.count = count;
    if (cols == kHidden) k_gemv<kHidden><<<tiles, kGemvWaves * 32, 0, s>>>(a);
    else k_gemv<kQ><<<tiles, kGemvWaves * 32, 0, s>>>(a);
}
void launch_head(hipStream_t s, const std::uint8_t* w, const float* x, float* logits, int rows, float cap) {
    constexpr int per = kGemvWaves * gemv_rows(kHidden);
    k_head<<<(rows + per - 1) / per, kGemvWaves * 32, 0, s>>>(w, x, logits, rows, cap);
}
void launch_argmax(hipStream_t s, const float* logits, int rows, Best* scratch, Best* out) {
    k_argmax_parts<<<kBestParts, 256, 0, s>>>(logits, rows, scratch);
    k_argmax<<<1, 256, 0, s>>>(scratch, out);
}
void launch_candidates(hipStream_t s, const float* logits, int rows, const Best* best, float gap, std::uint32_t* counter,
                       std::int32_t* out, int capacity) {
    k_candidates<<<128, 256, 0, s>>>(logits, rows, best, gap, counter, out, capacity);
}
void launch_kv(hipStream_t s, const KvArgs& a, int M) {
    const dim3 grid(kKvHeads, M);
    if (a.q8) k_kv<true><<<grid, 256, 0, s>>>(a, M);
    else k_kv<false><<<grid, 256, 0, s>>>(a, M);
}
void launch_attention(hipStream_t s, const AttentionArgs& a, float* partial, std::uint32_t* counters, float* out) {
    const int seen = a.window ? std::min(a.window, a.position + 1) : a.position + 1;
    constexpr int split = 32;
    const dim3 grid(kKvHeads, std::max(1, std::min(kMaxSplits, (seen + split - 1) / split)));
    if (a.q8) k_attention<true><<<grid, 96, 0, s>>>(a, partial, counters, out);
    else k_attention<false><<<grid, 96, 0, s>>>(a, partial, counters, out);
}
void launch_route(hipStream_t s, const float* w, const float* bias, const float* x, float* logits, std::uint32_t* counter,
                  std::int32_t* ids, float* weights, float scale, RouteHost* host, std::uint32_t sequence) {
    k_route<<<kExperts / 4, 128, 0, s>>>(w, bias, x, logits, counter, ids, weights, scale, host, sequence);
}
void launch_expert_up(hipStream_t s, const ExpertArgs& a, const float* x, float* hidden) {
    const dim3 grid(kFf / (kExpertWaves * kPairs), kActive);
    if (a.nvfp4) k_expert_up<true><<<grid, kExpertWaves * 32, 0, s>>>(a, x, hidden);
    else k_expert_up<false><<<grid, kExpertWaves * 32, 0, s>>>(a, x, hidden);
}
void launch_expert_down(hipStream_t s, const ExpertArgs& a, const float* hidden, float* out) {
    const dim3 grid(kHidden / (kExpertWaves * kDownRows), kActive);
    if (a.nvfp4) k_expert_down<true><<<grid, kExpertWaves * 32, 0, s>>>(a, hidden, out);
    else k_expert_down<false><<<grid, kExpertWaves * 32, 0, s>>>(a, hidden, out);
}
void launch_fill(hipStream_t s, float* dst, std::size_t floats) {
    k_fill<<<int(std::min<std::size_t>(1024, (floats + 255) / 256)), 256, 0, s>>>(dst, floats);
}

} // namespace rdna4::inkling2::gpu
