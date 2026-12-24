#pragma once

#include "mxfp4_cpu.hpp"
#include <immintrin.h>

namespace nc::simd {
namespace {

inline __m256i mxfp4_indices(const block_mxfp4& block) {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.qs));
    const __m128i mask = _mm_set1_epi8(0x0f);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), _mm_and_si128(packed, mask));
}

inline __m256i load_q8(const Q8Block32& b) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.qs));
}

// Horizontal sums with one token per 32-bit output lane.
inline __m128i sum_tokens(__m256i t0, __m256i t1, __m256i t2, __m256i t3) {
    const __m256i pairs01 = _mm256_hadd_epi32(t0, t1);
    const __m256i pairs23 = _mm256_hadd_epi32(t2, t3);
    const __m256i sums = _mm256_hadd_epi32(pairs01, pairs23);
    return _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
}

template<int NT>
inline __m128 scale_dot(__m128i sums, float weight_scale, const Q8Block32* const* x, int b) {
    static_assert(NT == 2 || NT == 4);
    // Each 64-bit load fetches the activation's FP32 scale and integer sum.
    static_assert(offsetof(Q8Block32, sum_q) == sizeof(float));
    const auto load = [b](const Q8Block32* q) {
        return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + b));
    };
    const __m128 a = _mm_castsi128_ps(_mm_unpacklo_epi64(load(x[0]), load(x[1])));
    __m128 c = _mm_setzero_ps();
    if constexpr (NT == 4) c = _mm_castsi128_ps(_mm_unpacklo_epi64(load(x[2]), load(x[3])));
    const __m128 d = _mm_shuffle_ps(a, c, _MM_SHUFFLE(2, 0, 2, 0));
    const __m128i sum_q = _mm_castps_si128(_mm_shuffle_ps(a, c, _MM_SHUFFLE(3, 1, 3, 1)));
    const __m128i bias = _mm_mullo_epi32(sum_q, _mm_set1_epi32(12));
    return _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(weight_scale), d), _mm_cvtepi32_ps(_mm_sub_epi32(sums, bias)));
}

} // namespace
} // namespace nc::simd
