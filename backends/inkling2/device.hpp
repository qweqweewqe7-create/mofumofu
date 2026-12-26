#pragma once
// Helpers shared by the kernel files. Device code only.
#include "../muse_glimmer/kv_q8.hpp"
#include "exact.hpp"
#include "kernels.hpp"

namespace rdna4::inkling2::gpu {
namespace {

constexpr float kDepthScale = 1.f / 48.f, kKeyScale = 0.08838834764831845f; // 1 / sqrt(2304), 1 / sqrt(128)
constexpr float kEps = 1e-6f, kStaticScale = 0.4472135954999579f, kDynamicScale = 1.f / 3.f;

__device__ __forceinline__ float wave_sum(float v) {
    MOFU_IK_EXACT
#pragma unroll
    for (int o = 16; o; o >>= 1) v = v + __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float bf16(std::uint32_t half) { return __uint_as_float(half << 16); }

// -ffast-math drops a conversion to FP16 and back. The cache formats need the rounding, so this hides one from the other.
__device__ __forceinline__ std::uint16_t rounded(std::uint16_t half) {
    std::uint32_t v = half;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+v"(v));
#endif
    return std::uint16_t(v);
}

// Smallest ID among the largest values.
__device__ __forceinline__ void better(float& value, int& id, float v, int i) {
    if (v > value || (v == value && i < id)) value = v, id = i;
}

// Sums over a workgroup of 256 threads; every thread gets them.
template<int N> __device__ __forceinline__ void group_sum(float (&v)[N], float (*shared)[8]) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
#pragma unroll
    for (int n = 0; n < N; ++n) {
        v[n] = wave_sum(v[n]);
        if (!lane) shared[n][wave] = v[n];
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < N; ++n) v[n] = wave_sum(lane < 8 ? shared[n][lane] : 0.f);
    __syncthreads();
}

// Row `lag` tokens before token m of a batch that starts at `position`: from the batch or from the ring.
// Null in front of the sequence, where the input is zero.
__device__ __forceinline__ const float* lagged(const float* rows, const float* ring, int channels, int position, int m, int lag) {
    if (m >= lag) return rows ? rows + std::size_t(m - lag) * channels : nullptr;
    const int at = position + m - lag;
    return at < 0 ? nullptr : ring + std::size_t(at & (kHistory - 1)) * channels;
}

// The eight largest sigmoid(logit) + bias, equal ones by ID. One wave.
__device__ __forceinline__ void choose(const float* logits, const float* bias, float scale, std::int32_t* ids, float* weights,
                                       std::int32_t* host) {
    const int lane = threadIdx.x & 31;
    float p[4], score[4], chosen[kActive], sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = sigmoid(logits[lane + 32 * i]);
        score[i] = p[i] + bias[lane + 32 * i];
    }
    int mine = 0;
#pragma unroll
    for (int k = 0; k < kActive; ++k) {
        float best = -3e38f;
        int id = 1 << 30;
#pragma unroll
        for (int i = 0; i < 4; ++i) better(best, id, score[i], lane + 32 * i);
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float v = __shfl_xor(best, o, 32);
            const int e = __shfl_xor(id, o, 32);
            better(best, id, v, e);
        }
        float q = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (lane + 32 * i == id) q = p[i], score[i] = -3e38f;
        chosen[k] = wave_sum(q);
        sum += chosen[k];
        if (lane == k) mine = id;
    }
    sum += 1e-20f;
    float weight = 0.f;
#pragma unroll
    for (int k = 0; k < kActive; ++k)
        if (lane == k) weight = chosen[k] / sum * scale;
    if (lane < kActive) {
        ids[lane] = mine;
        weights[lane] = weight;
        if (host) host[lane] = mine;
    }
}

} // namespace
} // namespace rdna4::inkling2::gpu
