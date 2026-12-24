#pragma once

// Q8_0 KV cache format shared by the Muse-Glimmer and NemoChonk backends: storage layout, the
// quantize / dequantize arithmetic used by the kernels, and host row helpers for the CPU tests.
//
// A cache holds `cells` rows (token slots, already multiplied by the KV head count) of `dim` values:
//   [cells][dim]      int8 codes   (offset 0; 16-byte rows for every dim used here)
//   [cells][dim / 32] FP16 scales  (directly after the codes)
//   scale = fp16(max|x| / 127), code = clamp(rint(x / scale), -127, 127), x' = fp16(code * scale)
// = 34 bytes per 32 values instead of 64 in FP16. Only the storage changes: the attention kernels expand each
// loaded tile to FP16 in LDS, so scoring and value accumulation are the same code for both formats.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIP__)
#include <hip/hip_runtime.h>
#define MOFU_KVQ8_FN __host__ __device__ inline
#else
#define MOFU_KVQ8_FN inline
#endif

namespace rdna4::kvq8 {

inline constexpr int kGroup = 32;

// Bytes of one K or V cache.
inline constexpr std::size_t cache_bytes(bool q8, std::size_t cells, std::size_t dim) {
    return q8 ? cells * (dim + dim / kGroup * sizeof(std::uint16_t)) : cells * dim * sizeof(std::uint16_t);
}

// Byte offset of the scale plane inside a Q8 cache.
MOFU_KVQ8_FN constexpr std::size_t scale_offset(std::size_t cells, std::size_t dim) { return cells * dim; }

// Format switch: unset / empty -> Q8, 0 -> FP16.
inline bool enabled(const char * env_name) {
    const char * e = std::getenv(env_name);
    return !e || !*e || std::atoi(e) != 0;
}

MOFU_KVQ8_FN float fp16_decode(std::uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    _Float16 v;
    __builtin_memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
#else
    const int exp = (h >> 10) & 0x1F, mant = h & 0x3FF;
    if (exp == 31) { // inf / NaN: built from bits, the host pass of the .hip files uses -ffast-math
        const std::uint32_t bits = (h & 0x8000u) << 16 | 0x7F800000u | static_cast<std::uint32_t>(mant) << 13;
        float special;
        std::memcpy(&special, &bits, sizeof(special));
        return special;
    }
    const float a = exp == 0 ? std::ldexp(static_cast<float>(mant), -24)
                             : std::ldexp(static_cast<float>(1024 + mant), exp - 25);
    return (h & 0x8000u) ? -a : a;
#endif
}

MOFU_KVQ8_FN std::uint16_t fp16_encode(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    const _Float16 v = static_cast<_Float16>(f);
    std::uint16_t h;
    __builtin_memcpy(&h, &v, sizeof(h));
    return h;
#else
    const std::uint16_t sign = std::signbit(f) ? 0x8000u : 0u;
    const float a = std::fabs(f);
    if (std::isnan(f)) return static_cast<std::uint16_t>(sign | 0x7E00u);
    if (a >= 65520.0f) return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (a < 0x1p-14f) return static_cast<std::uint16_t>(sign | static_cast<int>(std::nearbyint(std::ldexp(a, 24))));
    const int e = std::ilogb(a); // the implicit bit (1024) of the mantissa carries into the exponent field
    const int m = static_cast<int>(std::nearbyint(std::ldexp(a, 10 - e)));
    return static_cast<std::uint16_t>(sign | (((e + 14) << 10) + m));
#endif
}

// Stored scale of a group from its max |x|.
MOFU_KVQ8_FN std::uint16_t encode_scale(float amax) { return fp16_encode(amax * (1.0f / 127.0f)); }

// Reciprocal of the scale as stored, so the codes compensate its FP16 rounding.
MOFU_KVQ8_FN float inverse_scale(std::uint16_t scale) {
    const float s = fp16_decode(scale);
    return s > 0.0f ? 1.0f / s : 0.0f;
}

MOFU_KVQ8_FN std::int8_t encode_value(float x, float inv) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int q = static_cast<int>(__builtin_rintf(x * inv));
#else
    const int q = static_cast<int>(std::nearbyint(x * inv));
#endif
    return static_cast<std::int8_t>(q < -127 ? -127 : q > 127 ? 127 : q);
}

MOFU_KVQ8_FN std::uint16_t decode_value(std::int8_t code, float scale) {
    return fp16_encode(static_cast<float>(code) * scale);
}

#if defined(__HIP__)
// 8 adjacent codes of one group -> 8 packed FP16 values (one 128-bit LDS store).
__device__ __forceinline__ uint4 expand8_fp16(uint2 codes, std::uint16_t scale) {
    std::int8_t q[8];
    __builtin_memcpy(q, &codes, sizeof(q));
    const float s = fp16_decode(scale);
    std::uint16_t h[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = decode_value(q[i], s);
    uint4 out;
    __builtin_memcpy(&out, h, sizeof(out));
    return out;
}
#endif

// Host reference of one row store / load (dim a multiple of 32).
inline void store_row(void * cache, std::size_t cells, std::size_t dim, std::size_t cell, const float * x) {
    auto * bytes = static_cast<unsigned char *>(cache);
    for (std::size_t g = 0; g < dim / kGroup; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < kGroup; ++i) amax = std::fmax(amax, std::fabs(x[g * kGroup + i]));
        const std::uint16_t scale = encode_scale(amax);
        const float inv = inverse_scale(scale);
        for (int i = 0; i < kGroup; ++i) {
            const std::int8_t q = encode_value(x[g * kGroup + i], inv);
            std::memcpy(bytes + cell * dim + g * kGroup + i, &q, 1);
        }
        std::memcpy(bytes + scale_offset(cells, dim) + (cell * (dim / kGroup) + g) * 2, &scale, 2);
    }
}

inline void load_row(const void * cache, std::size_t cells, std::size_t dim, std::size_t cell, float * out) {
    const auto * bytes = static_cast<const unsigned char *>(cache);
    for (std::size_t d = 0; d < dim; ++d) {
        std::int8_t q;
        std::uint16_t scale;
        std::memcpy(&q, bytes + cell * dim + d, 1);
        std::memcpy(&scale, bytes + scale_offset(cells, dim) + (cell * (dim / kGroup) + d / kGroup) * 2, 2);
        out[d] = fp16_decode(decode_value(q, fp16_decode(scale)));
    }
}

} // namespace rdna4::kvq8
