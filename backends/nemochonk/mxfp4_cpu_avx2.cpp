// Compiled with -mavx2 -mfma only (safe on Intel Core Ultra 7 270K Plus & Zen 2/3/4/5)
#include "mxfp4_cpu_simd.hpp"

#include <cstdlib>

namespace nc {
namespace {

static inline int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline float dot_row_avx2(const block_mxfp4 * row, const Q8Block32 * x_q8, int32_t nb) {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kvalues_mxfp4_u12));
    const __m256i lut = _mm256_broadcastsi128_si256(lut128);
    const __m256i ones16 = _mm256_set1_epi16(1);

    float acc = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const __m256i uw = _mm256_shuffle_epi8(lut, simd::mxfp4_indices(row[b]));
        const __m256i xq = simd::load_q8(x_q8[b]);
        const __m256i p16 = _mm256_maddubs_epi16(uw, xq); // unsigned * signed -> 16 x int16
        const __m256i p32 = _mm256_madd_epi16(p16, ones16);
        const int32_t isum = hsum_epi32(p32) - 12 * x_q8[b].sum_q;
        acc += (e8m0_to_fp32_half(row[b].e) * x_q8[b].d) * static_cast<float>(isum);
    }
    return acc;
}

static void gemv_avx2(const block_mxfp4 * W, const Q8Block32 * x_q8, float * y, int32_t rows, int32_t cols) {
    const int32_t nb = cols / QK_MXFP4;
    for (int32_t r = 0; r < rows; ++r) {
        y[r] = dot_row_avx2(W + static_cast<size_t>(r) * nb, x_q8, nb);
    }
}

static void gemv_add_avx2(const block_mxfp4 * W, const Q8Block32 * x_q8, float * y, int32_t rows, int32_t cols, float scale) {
    const int32_t nb = cols / QK_MXFP4;
    for (int32_t r = 0; r < rows; ++r) {
        y[r] += scale * dot_row_avx2(W + static_cast<size_t>(r) * nb, x_q8, nb);
    }
}

inline __m256i dot_q8(__m256i uw, const Q8Block32& x) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(uw, simd::load_q8(x)), _mm256_set1_epi16(1));
}

template<int NT>
void gemm_group_avx2(const block_mxfp4* W, const Q8Block32* const* x, float* const* y, int32_t rows, int32_t nb) {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4_u12));
    const __m256i lut = _mm256_broadcastsi128_si256(lut128);
    for (int32_t r = 0; r < rows; ++r) {
        const block_mxfp4* row = W + static_cast<size_t>(r) * nb;
        __m128 acc = _mm_setzero_ps();
        for (int32_t b = 0; b < nb; ++b) {
            const __m256i uw = _mm256_shuffle_epi8(lut, simd::mxfp4_indices(row[b]));
            const __m256i p0 = dot_q8(uw, x[0][b]);
            const __m256i p1 = dot_q8(uw, x[1][b]);
            __m256i p2 = _mm256_setzero_si256(), p3 = _mm256_setzero_si256();
            if constexpr (NT == 4) {
                p2 = dot_q8(uw, x[2][b]);
                p3 = dot_q8(uw, x[3][b]);
            }
            const __m128i sums = simd::sum_tokens(p0, p1, p2, p3);
            const __m128 dot = simd::scale_dot<NT>(sums, e8m0_to_fp32_half(row[b].e), x, b);
            acc = _mm_add_ps(acc, dot);
        }
        float result[4];
        _mm_storeu_ps(result, acc);
        for (int t = 0; t < NT; ++t) y[t][r] = result[t];
    }
}

static void gemm_nt_avx2(const block_mxfp4* W, const Q8Block32* const* x, float* const* y,
                         int32_t nt, int32_t rows, int32_t cols) {
    const int32_t nb = cols / QK_MXFP4;
    int32_t t = 0;
    for (; t + 4 <= nt; t += 4) gemm_group_avx2<4>(W, x + t, y + t, rows, nb);
    if (t + 2 <= nt) {
        gemm_group_avx2<2>(W, x + t, y + t, rows, nb);
        t += 2;
    }
    if (t < nt) gemv_avx2(W, x[t], y[t], rows, cols);
}

// The weights of a block are decoded once for all NT tokens. Each token keeps dot_row_avx2's expression and block order.
template<int NT>
void gemv_rows_avx2(const block_mxfp4* W, const Q8Block32* const* x, float* const* y, int32_t rows, int32_t cols) {
    const int32_t nb = cols / QK_MXFP4;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4_u12));
    const __m256i lut = _mm256_broadcastsi128_si256(lut128);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int32_t r = 0; r < rows; ++r) {
        const block_mxfp4* row = W + static_cast<size_t>(r) * nb;
        float acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        for (int32_t b = 0; b < nb; ++b) {
            const __m256i uw = _mm256_shuffle_epi8(lut, simd::mxfp4_indices(row[b]));
            const float scale = e8m0_to_fp32_half(row[b].e);
            for (int t = 0; t < NT; ++t) {
                const Q8Block32& q = x[t][b];
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(uw, simd::load_q8(q)), ones16);
                const int32_t isum = hsum_epi32(p32) - 12 * q.sum_q;
                acc[t] += (scale * q.d) * static_cast<float>(isum);
            }
        }
        for (int t = 0; t < NT; ++t) y[t][r] = acc[t];
    }
}

static void gemvn_avx2(const block_mxfp4* W, const Q8Block32* const* x, float* const* y,
                       int32_t nt, int32_t rows, int32_t cols) {
    switch (nt) {
    case 1: return gemv_rows_avx2<1>(W, x, y, rows, cols);
    case 2: return gemv_rows_avx2<2>(W, x, y, rows, cols);
    case 3: return gemv_rows_avx2<3>(W, x, y, rows, cols);
    case 4: return gemv_rows_avx2<4>(W, x, y, rows, cols);
    case 5: return gemv_rows_avx2<5>(W, x, y, rows, cols);
    case 6: return gemv_rows_avx2<6>(W, x, y, rows, cols);
    case 7: return gemv_rows_avx2<7>(W, x, y, rows, cols);
    case 8: return gemv_rows_avx2<8>(W, x, y, rows, cols);
    default: std::abort(); // Callers bound nt by kGemvnMax.
    }
}
static_assert(kGemvnMax == 8);

} // namespace

const Mxfp4CpuOps & mxfp4_ops_avx2() {
    static const Mxfp4CpuOps ops{CpuMxfp4Isa::Avx2, "avx2", &gemv_avx2, &gemv_add_avx2, &gemm_nt_avx2, nullptr,
                                 &gemvn_avx2};
    return ops;
}

} // namespace nc
