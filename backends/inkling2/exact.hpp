#pragma once
// Arithmetic of a routed expert in decode, the same on the GPU and on the CPU: every step is an FP32 fused multiply-add,
// multiplication or addition in a fixed order, so both return the same bits. An expert may then move between VRAM and RAM
// at any time without changing the output.
//
// Dot product of a row, 32 lanes wide:
//   NVFP4  block b (64 weights), code word d (0..7): lane 8 * (b % 4) + d, step b / 4. The word holds the weights
//          16 * (d / 2) + 4 * (d % 2) + {0..3} in its low nibbles and those 8 further in the high ones.
//   Q8_0   block b (32 weights), code word d (0..7): lane 8 * (b % 4) + d, step b / 4, weights 4 * d + {0..3}.
//   In one step a lane sums weight * x over its word, first the low and then the high nibbles, and adds the sum times the
//   scale of the group. The lanes are then added as a tree over the distances 16, 8, 4, 2, 1.
// NVFP4 weights count in halves here (0, 1, 2, 3, 4, 6, 8, 12), so their scale is halved.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIP__)
#include <hip/hip_runtime.h>
#define MOFU_IK_FN __host__ __device__ __forceinline__
#else
#define MOFU_IK_FN inline
#endif
// -ffast-math may not touch these functions.
#if defined(__clang__)
#define MOFU_IK_EXACT _Pragma("clang fp reassociate(off) contract(off) reciprocal(off)")
#else
#define MOFU_IK_EXACT
#endif

namespace rdna4::inkling2 {

inline constexpr int kLanes = 32;

MOFU_IK_FN float ik_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}
MOFU_IK_FN std::uint32_t ik_bits(float v) { return std::bit_cast<std::uint32_t>(v); }
MOFU_IK_FN float ik_float(std::uint32_t u) { return std::bit_cast<float>(u); }

namespace exact {
inline constexpr float kExp[6] = {1.9875691500e-4f, 1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f,
                                  5.0000001201e-1f};
inline constexpr float kTanh[5] = {-5.70498872745e-3f, 2.06390887954e-2f, -5.37397155531e-2f, 1.33314422036e-1f,
                                   -3.33332819422e-1f};
inline constexpr float kLog2e = 1.44269504088896341f, kLn2Hi = -0.693359375f, kLn2Lo = 2.12194440e-4f;
inline constexpr float kTanhPoly = 0.625f, kExpLimit = 80.f;
} // namespace exact

// e^x for |x| <= 80, otherwise clamped.
MOFU_IK_FN float ik_exp(float x) {
    MOFU_IK_EXACT
    x = x < -80.f ? -80.f : x > 80.f ? 80.f : x;
    const float scaled = x * 1.44269504088896341f;
#if defined(__HIP_DEVICE_COMPILE__)
    const float n = __builtin_rintf(scaled);
#else
    const float n = std::nearbyint(scaled);
#endif
    float r = ik_fma(n, -0.693359375f, x);
    r = ik_fma(n, 2.12194440e-4f, r);
    float p = 1.9875691500e-4f;
    p = ik_fma(p, r, 1.3981999507e-3f);
    p = ik_fma(p, r, 8.3334519073e-3f);
    p = ik_fma(p, r, 4.1665795894e-2f);
    p = ik_fma(p, r, 1.6666665459e-1f);
    p = ik_fma(p, r, 5.0000001201e-1f);
    const float square = r * r;
    p = ik_fma(p, square, r);
    p = p + 1.f;
    return p * ik_float(static_cast<std::uint32_t>(static_cast<int>(n) + 127) << 23);
}

// 1 / x for positive normal x: Newton steps from an integer estimate. The division instructions of GPUs and CPUs differ.
MOFU_IK_FN float ik_reciprocal(float x) {
    MOFU_IK_EXACT
    float r = ik_float(0x7ef311c7u - ik_bits(x));
    for (int i = 0; i < 4; ++i) {
        const float e = ik_fma(-x, r, 1.f);
        r = ik_fma(r, e, r);
    }
    return r;
}

MOFU_IK_FN float ik_tanh(float x) {
    MOFU_IK_EXACT
    const std::uint32_t sign = ik_bits(x) & 0x80000000u;
    const float a = ik_float(ik_bits(x) & 0x7fffffffu);
    const float square = a * a;
    float p = -5.70498872745e-3f;
    p = ik_fma(p, square, 2.06390887954e-2f);
    p = ik_fma(p, square, -5.37397155531e-2f);
    p = ik_fma(p, square, 1.33314422036e-1f);
    p = ik_fma(p, square, -3.33332819422e-1f);
    const float cube = square * a;
    const float near_zero = ik_fma(p, cube, a);
    const float twice = a + a;
    const float d = ik_exp(twice) + 1.f;
    const float far_out = ik_fma(-2.f, ik_reciprocal(d), 1.f);
    return ik_float(ik_bits(a < 0.625f ? near_zero : far_out) | sign);
}

// 4 tanh(gate / 4) sigmoid(gate) * 25 tanh(up / 25)
MOFU_IK_FN float ik_situ(float gate, float up) {
    MOFU_IK_EXACT
    const float d = ik_exp(-gate) + 1.f;
    const float sigmoid = ik_reciprocal(d);
    const float quarter = gate * 0.25f;
    const float g = ik_tanh(quarter) * 4.f;
    const float gated = g * sigmoid;
    const float small = up * 0.04f;
    const float u = ik_tanh(small) * 25.f;
    return gated * u;
}

// Half the scale of a group of 16 NVFP4 weights, see nvfp4_scale().
MOFU_IK_FN float ik_half_scale(std::uint32_t b) {
    MOFU_IK_EXACT
    const std::uint32_t low = b & 127u;
    const float normal = ik_float((low << 20) + (119u << 23));
    const float tiny = static_cast<float>(low) * (1.f / 1024.f);
    return b == 127u ? 0.f : low < 8u ? tiny : normal;
}

} // namespace rdna4::inkling2
