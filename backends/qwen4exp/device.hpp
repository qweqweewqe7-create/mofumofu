#pragma once
// Small functions every kernel file uses. Included by the kernel files only.
#include "kernels.hpp"

#include <stdexcept>
#include <string>

namespace qx {
namespace {
__device__ __forceinline__ float wave_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}
// Sum over the 8 waves of a workgroup, returned to every lane.
__device__ __forceinline__ float group_sum(float v, float* lds) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    v = wave_sum(v);
    __syncthreads();
    if (!lane) lds[wave] = v;
    __syncthreads();
    v = 0;
    for (int i = 0; i < 8; ++i) v += lds[i];
    return v;
}
// Sums 2^Steps values of a lane over its wave at the cost of one shuffle a value: lane i ends up with sum number
// i % 2^Steps.
template <int N>
__device__ __forceinline__ float sum_each(float (&v)[N]) {
    const int lane = threadIdx.x & 31;
    int bit = 1, n = N;
    for (; n > 1; n /= 2, bit *= 2)
        for (int i = 0; i < n / 2; ++i) {
            // Values first: a choice between two array elements is a choice of address, which compiles to a compare and
            // a select for every element of the array.
            const float even = v[2 * i], odd = v[2 * i + 1];
            const float keep = lane & bit ? odd : even, give = lane & bit ? even : odd;
            v[i] = keep + __shfl_xor(give, bit, 32);
        }
    for (; bit < 32; bit *= 2) v[0] += __shfl_xor(v[0], bit, 32);
    return v[0];
}
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ int dot4(int a, int b, int sum) { return __builtin_amdgcn_sudot4(true, a, true, b, sum, false); }

// One wave turns its 32 values into an activation block.
__device__ __forceinline__ void store_act(float v, Act& out) {
    const int lane = threadIdx.x & 31;
    const float d = wave_max(fabsf(v)) / 127.0f;
    const int q = d > 0 ? max(-127, min(127, __float2int_rn(v / d))) : 0;
    out.qs[lane] = int8_t(q);
    const float sum = wave_sum(float(q));
    if (!lane) {
        out.d = d;
        out.s = d * sum;
    }
}

__device__ __forceinline__ void put(uint16_t* p, size_t i, float v) { reinterpret_cast<__half*>(p)[i] = __float2half(v); }
__device__ __forceinline__ float get(const uint16_t* p, size_t i) { return __half2float(reinterpret_cast<const __half*>(p)[i]); }

typedef _Float16 Half8v __attribute__((ext_vector_type(8)));
typedef float Float8v __attribute__((ext_vector_type(8)));

struct Pair16 {
    _Float16 a, b;
};
__device__ __forceinline__ float dot2(__half2 a, __half2 b, float sum) {
    typedef _Float16 V __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(V, a), __builtin_bit_cast(V, b), sum, false);
}

inline void ok(const char* what) {
    if (const auto e = hipGetLastError(); e != hipSuccess) throw std::runtime_error(std::string("qwen4exp ") + what + ": " + hipGetErrorString(e));
}
constexpr int groups(int n, int each) { return (n + each - 1) / each; }
} // namespace
} // namespace qx
