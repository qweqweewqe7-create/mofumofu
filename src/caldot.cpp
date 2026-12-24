// dot_i8.cpp - exact signed int8 dot product with runtime ISA dispatch.
#include "calibration.hpp"
#include <stdexcept>

#if defined(__clang__) && defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
#define RDNA4_DOT_SIMD 1
#include <immintrin.h>
#include <rdna4/cpu.hpp>
#endif

namespace rdna4 {
namespace {

using DotFn = int (*)(const signed char*, const signed char*, int) noexcept;
struct Impl { DotFn fn; const char* name; };

// Baseline path: no vector ISA assumptions. Exact for n <= 4096 (|sum| <= 2^26).
int dot_scalar(const signed char* a, const signed char* b, int n) noexcept {
    int s = 0;
    for (int i = 0; i < n; ++i) s += int(a[i]) * int(b[i]);
    return s;
}

#ifdef RDNA4_DOT_SIMD
// AVX2: sign-extend 16 x int8 -> int16, madd pairs into 8 x int32.
__attribute__((target("avx2")))
int dot_avx2(const signed char* a, const signed char* b, int n) noexcept {
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        const __m256i vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    int r = _mm_cvtsi128_si32(s);
    for (; i < n; ++i) r += int(a[i]) * int(b[i]);  // scalar tail
    return r;
}

// AVX-512F+BW: sign-extend 32 x int8 -> int16, madd pairs into 16 x int32.
__attribute__((target("avx512f,avx512bw")))
int dot_avx512(const signed char* a, const signed char* b, int n) noexcept {
    __m512i acc = _mm512_setzero_si512();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512i va = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)));
        const __m512i vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(va, vb));
    }
    int r = _mm512_reduce_add_epi32(acc);
    for (; i < n; ++i) r += int(a[i]) * int(b[i]);  // scalar tail
    return r;
}
#endif

// Runtime feature guard; detect_cpu() is expected to account for OS (XCR0) state support.
Impl select_impl() noexcept {
#ifdef RDNA4_DOT_SIMD
    try {
        const auto caps = rdna4::detect_cpu();
        if (caps.avx512f && caps.avx512bw) return {dot_avx512, "avx512bw"};
        if (caps.avx2) return {dot_avx2, "avx2"};
    } catch (...) {
        // Detection failure: fall through to the scalar baseline.
    }
#endif
    return {dot_scalar, "scalar"};
}

// Thread-safe one-time selection into a static const function pointer.
const Impl& impl() noexcept {
    static const Impl selected = select_impl();
    return selected;
}

}  // namespace

// Non-throwing API: invalid input (null pointers, n <= 0, n > 4096) yields 0.
int dot_i8(const signed char* a, const signed char* b, int n) noexcept {
    if (!a || !b || n <= 0 || n > 4096) return 0;
    return impl().fn(a, b, n);
}

const char* dot_isa() noexcept { return impl().name; }

// Checked variant: throws std::runtime_error on invalid input.
int dot_i8_checked(const signed char* a, const signed char* b, int n) {
    if (n < 0 || n > 4096) throw std::runtime_error("dot_i8: n out of range [0, 4096]");
    if (n > 0 && (!a || !b)) throw std::runtime_error("dot_i8: null input pointer");
    return dot_i8(a, b, n);
}

}  // namespace rdna4
