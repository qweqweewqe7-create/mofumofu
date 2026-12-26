#pragma once
// Helpers shared by the kernel files. Device code only.
#include "../muse_glimmer/kv_q8.hpp"
#include "kernels.hpp"

#include <hip/hip_fp16.h>
#include <rdna4/kernels/slices.hpp>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace q35::gpu {
namespace {
namespace slices = rdna4::kernels::slices;
namespace kvq8 = rdna4::kvq8;
using slices::kSlice;

constexpr float kStateScale = 0.08838834764831845f, kKeyScale = 1.f / 16; // 1 / sqrt(128), 1 / sqrt(256)
constexpr float kLowest = -3e38f;

using Half8 = __attribute__((ext_vector_type(8))) _Float16;
using Float8 = __attribute__((ext_vector_type(8))) float;

// 16 x 16 x 16: lane (h, i) holds columns 8h..8h+7 of row i of `a` and of `b` transposed, and rows 8h..8h+7 of column i of
// the result.
__device__ __forceinline__ Float8 wmma(const Half8& a, const Half8& b, const Float8& c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a, (void)b;
    return c;
#endif
}
// Keeps the registers of a source from being written before every product that reads them has been issued. Reused at once,
// they now and then gave wrong results on gfx1201 (see the attention of backends/muse_glimmer/kernels.hip).
__device__ __forceinline__ void hold(const Half8& v) {
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : : "v"(v));
#else
    (void)v;
#endif
}
__device__ __forceinline__ Half8 splat(_Float16 v) { return {v, v, v, v, v, v, v, v}; }
__device__ __forceinline__ Float8 zero8() { return {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; }
__device__ __forceinline__ Half8 load8(const void* p) { return __builtin_bit_cast(Half8, *static_cast<const uint4*>(p)); }
__device__ __forceinline__ void store8(void* p, const Half8& v) { *static_cast<uint4*>(p) = __builtin_bit_cast(uint4, v); }
__device__ __forceinline__ std::uint32_t perm(std::uint32_t high, std::uint32_t low, std::uint32_t select) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(high, low, select);
#else
    return high ^ low ^ select;
#endif
}
// The bytes of two words plus 1024 as FP16. That is exact, and so is taking a bias off again.
__device__ __forceinline__ Half8 widen(std::uint32_t a, std::uint32_t b) {
    return __builtin_bit_cast(Half8, make_uint4(perm(0x64646464u, a, 0x04010400u), perm(0x64646464u, a, 0x04030402u),
                                                perm(0x64646464u, b, 0x04010400u), perm(0x64646464u, b, 0x04030402u)));
}
__device__ __forceinline__ Half8 widen_signed(std::uint32_t a, std::uint32_t b) { return widen(a ^ 0x80808080u, b ^ 0x80808080u) - splat(1152.f); }

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}
// Sum over a workgroup of 256 threads, for every thread.
__device__ __forceinline__ float group_sum(float v, float (&shared)[8]) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    v = wave_sum(v);
    __syncthreads();
    if (!lane) shared[wave] = v;
    __syncthreads();
    return wave_sum(lane < 8 ? shared[lane] : 0.f);
}
// Sums N values of a lane over blocks of `Lanes` lanes at the cost of one shuffle a value. Lane i ends up with sum i % N.
template<int Lanes = 32, int N> __device__ __forceinline__ float sum_each(float (&v)[N]) {
    static_assert(N <= Lanes);
    const int lane = threadIdx.x & 31;
    int bit = 1;
#pragma unroll
    for (int n = N; n > 1; n /= 2) {
#pragma unroll
        for (int i = 0; i < n / 2; ++i) {
            const float even = v[2 * i], odd = v[2 * i + 1];
            const float keep = lane & bit ? odd : even, give = lane & bit ? even : odd;
            v[i] = keep + __shfl_xor(give, bit, 32);
        }
        bit *= 2;
    }
#pragma unroll
    for (; bit < Lanes; bit *= 2) v[0] += __shfl_xor(v[0], bit, 32);
    return v[0];
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float softplus(float x) { return fmaxf(x, 0.f) + log1pf(__expf(-fabsf(x))); }

// -ffast-math drops a conversion to FP16 and back. The cache formats need the rounding, so this hides one from the other.
__device__ __forceinline__ std::uint16_t rounded(std::uint16_t half) {
    std::uint32_t v = half;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+v"(v));
#endif
    return std::uint16_t(v);
}

// Counts the workgroups of a launch. True for all threads of the one that ends last, which sees what the others wrote.
__device__ __forceinline__ bool ends_last(std::uint32_t* counter, std::uint32_t groups, bool& shared) {
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) shared = atomicAdd(counter, 1u) == groups - 1;
    __syncthreads();
    if (!shared) return false;
    __threadfence();
    if (!threadIdx.x) *counter = 0;
    return true;
}
// The work of a Tail for E values and 256 threads. add(i): what comes on top of x[i].
template<class Add> __device__ __forceinline__ void add_norm(const Tail& t, int E, float (&shared)[8], const Add& add) {
    constexpr int kMost = 32;
    float v[kMost], sum = 0.f;
    const int turns = min(E / 256, kMost);
    for (int i = 0; i < turns; ++i) {
        const int at = i * 256 + threadIdx.x;
        const float s = t.x[at] + add(at);
        t.x[at] = s;
        v[i] = s;
        sum += s * s;
    }
    if (!t.gamma) return;
    const float scale = rsqrtf(group_sum(sum, shared) / float(E) + t.eps);
    for (int i = 0; i < turns; ++i) t.n[i * 256 + threadIdx.x] = v[i] * scale * t.gamma[i * 256 + threadIdx.x];
}

// Smallest ID among the largest values.
__device__ __forceinline__ void better(float& value, int& id, float v, int i) {
    if (v > value || (v == value && i < id)) value = v, id = i;
}
// One wave picks the `top` largest of up to 256 logits, equal ones by ID. Lane k gets the k-th and its weight. The softmax
// over all experts cancels out in the weights: the picked ones have at least 1 / 256 of it, so the bound of route() is never met.
__device__ __forceinline__ void choose(const float* logits, int experts, int top, int& mine, float& weight) {
    constexpr int kTurns = kMaxExperts / 32;
    const int lane = threadIdx.x & 31;
    float v[kTurns], chosen[kMaxTop], sum = 0.f, first = 0.f;
#pragma unroll
    for (int i = 0; i < kTurns; ++i) v[i] = lane + 32 * i < experts ? logits[lane + 32 * i] : kLowest;
    mine = 0;
#pragma unroll
    for (int k = 0; k < kMaxTop; ++k) {
        float best = kLowest;
        int id = 1 << 30;
#pragma unroll
        for (int i = 0; i < kTurns; ++i) better(best, id, v[i], lane + 32 * i);
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float other = __shfl_xor(best, o, 32);
            const int e = __shfl_xor(id, o, 32);
            better(best, id, other, e);
        }
#pragma unroll
        for (int i = 0; i < kTurns; ++i)
            if (lane + 32 * i == id) v[i] = kLowest;
        if (!k) first = best;
        chosen[k] = k < top ? __expf(best - first) : 0.f;
        sum += chosen[k];
        if (lane == k) mine = id;
    }
    weight = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxTop; ++k)
        if (lane == k) weight = chosen[k] / sum;
}

inline void launched(const char* what) {
    if (const auto e = hipGetLastError(); e != hipSuccess) throw std::runtime_error(std::string("qwen35 ") + what + ": " + hipGetErrorString(e));
}
constexpr int groups(int n, int each) { return (n + each - 1) / each; }

// ---- Attention cache ----

// Eight values of a key: dimensions 16 * chunk + 8 * half + {0..7}, as FP16 or as two words of codes.
struct KeyPart {
    uint4 v;
    std::uint16_t scale;
};
template<bool Q8> __device__ __forceinline__ void load_key(const Cache& c, std::size_t row, int chunk, int half, KeyPart& p) {
    const auto at = row * kHeadDim + chunk * 16 + half * 8;
    if constexpr (Q8) {
        const uint2 q = *reinterpret_cast<const uint2*>(c.k + at);
        p.v = make_uint4(q.x, q.y, 0, 0);
        p.scale = reinterpret_cast<const std::uint16_t*>(c.k + std::size_t(c.kv_heads) * c.cells * kHeadDim)[row * 8 + chunk / 2];
    } else p.v = *reinterpret_cast<const uint4*>(c.k + at * 2);
}
template<bool Q8> __device__ __forceinline__ Half8 key_values(const KeyPart& p) {
    if constexpr (Q8) return widen_signed(p.v.x, p.v.y) * splat(__builtin_bit_cast(_Float16, p.scale));
    else return __builtin_bit_cast(Half8, p.v);
}
// One dimension of the eight cells from first_row on.
template<bool Q8> __device__ __forceinline__ uint4 load_value(const Cache& c, std::size_t first_row, int dim) {
    const auto at = first_row * kHeadDim + dim * 8;
    if constexpr (Q8) {
        const uint2 q = *reinterpret_cast<const uint2*>(c.v + at);
        return make_uint4(q.x, q.y, 0, 0);
    } else return *reinterpret_cast<const uint4*>(c.v + at * 2);
}
// Their scales for a group of 32 dimensions.
template<bool Q8> __device__ __forceinline__ Half8 value_scales(const Cache& c, std::size_t first_row, int group) {
    if constexpr (Q8) return load8(c.v + std::size_t(c.kv_heads) * c.cells * kHeadDim + (first_row * 8 + group * 8) * 2);
    else return splat(1.f);
}
template<bool Q8> __device__ __forceinline__ Half8 value_values(const uint4& v, const Half8& scales) {
    if constexpr (Q8) return widen_signed(v.x, v.y) * scales;
    else return __builtin_bit_cast(Half8, v);
}
} // namespace
} // namespace q35::gpu
