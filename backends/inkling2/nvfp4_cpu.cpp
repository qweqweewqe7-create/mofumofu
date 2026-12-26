#include "nvfp4.hpp"

#include <rdna4/cpu.hpp>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#define MOFU_INKLING_X64 1
#include <immintrin.h>
#endif
// AVX2 without FMA, so that a compiler cannot fuse the multiply and the add and change the rounding.
#if defined(__clang__) || defined(__GNUC__)
#define MOFU_AVX2 __attribute__((target("avx2")))
#else
#define MOFU_AVX2
#endif

namespace rdna4::inkling2 {
namespace {
float add_lanes(const float* l) {
    const float a = l[0] + l[4], b = l[1] + l[5], c = l[2] + l[6], d = l[3] + l[7];
    return (a + c) + (b + d);
}
} // namespace

bool avx2_available() {
#ifdef MOFU_INKLING_X64
    static const bool available = detect_cpu().avx2;
    return available;
#else
    return false;
#endif
}

void nvfp4_unpack_scalar(const std::uint8_t* src, float* dst, std::size_t cols) {
    for (; cols; cols -= kNvBlock, src += sizeof(NvFp4Block)) {
        for (std::size_t group = 0; group < 4; ++group, dst += kNvGroup) {
            const float scale = nvfp4_scale(src[group]);
            const auto* codes = src + 4 + 8 * group;
            for (std::size_t j = 0; j < 8; ++j) {
                dst[j] = kFp4Values[codes[j] & 15] * scale;
                dst[j + 8] = kFp4Values[codes[j] >> 4] * scale;
            }
        }
    }
}

float dot_scalar(const float* a, const float* b, std::size_t n) {
    float lanes[8]{};
    for (std::size_t i = 0; i < n; i += 8)
        for (std::size_t k = 0; k < 8; ++k) {
            const float product = a[i + k] * b[i + k];
            lanes[k] += product;
        }
    return add_lanes(lanes);
}

#ifdef MOFU_INKLING_X64
MOFU_AVX2 void nvfp4_unpack_avx2(const std::uint8_t* src, float* dst, std::size_t cols) {
    const __m256 magnitudes = _mm256_setr_ps(0, .5f, 1, 1.5f, 2, 3, 4, 6);
    const __m256i sign = _mm256_set1_epi32(8);
    for (; cols; cols -= kNvBlock, src += sizeof(NvFp4Block)) {
        for (std::size_t group = 0; group < 4; ++group, dst += kNvGroup) {
            const __m256 scale = _mm256_set1_ps(nvfp4_scale(src[group]));
            const __m256i codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 4 + 8 * group)));
            for (int half = 0; half < 2; ++half) {
                // permutevar8x32 reads the low three bits of each lane, the magnitude; bit 3 moves to the sign position.
                const __m256i nibble = half ? _mm256_srli_epi32(codes, 4) : codes;
                const __m256 negative = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(nibble, sign), 28));
                const __m256 value = _mm256_or_ps(_mm256_permutevar8x32_ps(magnitudes, nibble), negative);
                _mm256_storeu_ps(dst + 8 * half, _mm256_mul_ps(value, scale));
            }
        }
    }
}

MOFU_AVX2 float dot_avx2(const float* a, const float* b, std::size_t n) {
    __m256 sum = _mm256_setzero_ps();
    for (std::size_t i = 0; i < n; i += 8)
        sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    float lanes[8];
    _mm256_storeu_ps(lanes, sum);
    return add_lanes(lanes);
}
#else
void nvfp4_unpack_avx2(const std::uint8_t* src, float* dst, std::size_t cols) { nvfp4_unpack_scalar(src, dst, cols); }
float dot_avx2(const float* a, const float* b, std::size_t n) { return dot_scalar(a, b, n); }
#endif

void nvfp4_unpack(const std::uint8_t* src, float* dst, std::size_t cols) {
    (avx2_available() ? nvfp4_unpack_avx2 : nvfp4_unpack_scalar)(src, dst, cols);
}
float dot(const float* a, const float* b, std::size_t n) { return (avx2_available() ? dot_avx2 : dot_scalar)(a, b, n); }

void nvfp4_gemv(const std::uint8_t* w, std::size_t rows, std::size_t cols, const float* x, float* y, float side_scale, bool scalar) {
    const bool simd = !scalar && avx2_available();
    std::vector<float> row(cols);
    for (std::size_t r = 0; r < rows; ++r, w += nvfp4_row_bytes(cols)) {
        (simd ? nvfp4_unpack_avx2 : nvfp4_unpack_scalar)(w, row.data(), cols);
        y[r] = (simd ? dot_avx2 : dot_scalar)(row.data(), x, cols) * side_scale;
    }
}

} // namespace rdna4::inkling2
