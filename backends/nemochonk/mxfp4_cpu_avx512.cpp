// Compiled with -mavx512f -mavx512bw -mavx512vl -mavx512vnni only
#include "mxfp4_cpu_simd.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace nc {
namespace {

static inline __m512i sum_token_pairs(__m512i t0, __m512i t1, __m512i t2, __m512i t3) {
    // Transpose within each 128-bit lane, then sum across the two lanes
    // belonging to each MXFP4 block. Blocks retain independent scales.
    const __m512i lo01 = _mm512_unpacklo_epi32(t0, t1);
    const __m512i hi01 = _mm512_unpackhi_epi32(t0, t1);
    const __m512i lo23 = _mm512_unpacklo_epi32(t2, t3);
    const __m512i hi23 = _mm512_unpackhi_epi32(t2, t3);
    const __m512i lo = _mm512_add_epi32(_mm512_unpacklo_epi64(lo01, lo23), _mm512_unpackhi_epi64(lo01, lo23));
    const __m512i hi = _mm512_add_epi32(_mm512_unpacklo_epi64(hi01, hi23), _mm512_unpackhi_epi64(hi01, hi23));
    const __m512i sums = _mm512_add_epi32(lo, hi);
    return _mm512_add_epi32(sums, _mm512_shuffle_i32x4(sums, sums, _MM_SHUFFLE(2, 3, 0, 1)));
}

template<int NT>
static inline void dot_4rows_avx512(
    const block_mxfp4* r0, const block_mxfp4* r1, const block_mxfp4* r2, const block_mxfp4* r3,
    const Q8Block32* const* x, int32_t nb, __m512i lut512, __m256i lut256, __m128 (&acc)[NT]) {
    for (auto& v : acc) v = _mm_setzero_ps();
    auto scales = [&](int b) {
        return _mm_set_ps(e8m0_to_fp32_half(r3[b].e), e8m0_to_fp32_half(r2[b].e),
                          e8m0_to_fp32_half(r1[b].e), e8m0_to_fp32_half(r0[b].e));
    };
    auto add = [](__m128 sum, __m128i dot, __m128 w, const Q8Block32& q) {
        const auto corrected = _mm_sub_epi32(dot, _mm_set1_epi32(12 * q.sum_q));
        return _mm_fmadd_ps(_mm_mul_ps(w, _mm_set1_ps(q.d)), _mm_cvtepi32_ps(corrected), sum);
    };
    int32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r2 + b + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r3 + b + 4), _MM_HINT_T0);
        }
        auto unpack = [&](const block_mxfp4* row) {
            const auto idx = _mm512_inserti64x4(_mm512_castsi256_si512(simd::mxfp4_indices(row[b])),
                                                simd::mxfp4_indices(row[b + 1]), 1);
            return _mm512_shuffle_epi8(lut512, idx);
        };
        const auto w0 = unpack(r0), w1 = unpack(r1), w2 = unpack(r2), w3 = unpack(r3);
        const auto scale0 = scales(b), scale1 = scales(b + 1);
        for (int t = 0; t < NT; ++t) {
            const auto* q = x[t] + b;
            const auto xq = _mm512_inserti64x4(_mm512_castsi256_si512(simd::load_q8(q[0])),
                                               simd::load_q8(q[1]), 1);
            auto dp = [&](const __m512i w) { return _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xq); };
            const auto sums = sum_token_pairs(dp(w0), dp(w1), dp(w2), dp(w3));
            acc[t] = add(acc[t], _mm512_castsi512_si128(sums), scale0, q[0]);
            acc[t] = add(acc[t], _mm512_extracti32x4_epi32(sums, 2), scale1, q[1]);
        }
    }
    if (b < nb) {
        auto unpack = [&](const block_mxfp4* row) {
            return _mm256_shuffle_epi8(lut256, simd::mxfp4_indices(row[b]));
        };
        const auto w0 = unpack(r0), w1 = unpack(r1), w2 = unpack(r2), w3 = unpack(r3);
        const auto scale = scales(b);
        for (int t = 0; t < NT; ++t) {
            const auto& q = x[t][b];
            const auto xq = simd::load_q8(q);
            auto dp = [&](const __m256i w) { return _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, xq); };
            acc[t] = add(acc[t], simd::sum_tokens(dp(w0), dp(w1), dp(w2), dp(w3)), scale, q);
        }
    }
}

static inline float dot_row_avx512(const block_mxfp4 * row, const Q8Block32 * x_q8, int32_t nb) {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kvalues_mxfp4_u12));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);

    float acc = 0.0f;
    int32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        const __m256i idx0 = simd::mxfp4_indices(row[b]);
        const __m256i idx1 = simd::mxfp4_indices(row[b + 1]);
        const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(idx0), idx1, 1);
        const __m512i uw = _mm512_shuffle_epi8(lut512, idx);

        const __m256i x0 = simd::load_q8(x_q8[b]);
        const __m256i x1 = simd::load_q8(x_q8[b + 1]);
        const __m512i xq = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);

        const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), uw, xq);
        const __m256i lo = _mm512_castsi512_si256(prod);
        const __m256i hi = _mm512_extracti64x4_epi64(prod, 1);

        auto hsum256 = [](__m256i v) -> int32_t {
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(s);
        };
        const int32_t s0 = hsum256(lo) - 12 * x_q8[b].sum_q;
        const int32_t s1 = hsum256(hi) - 12 * x_q8[b + 1].sum_q;
        acc += (e8m0_to_fp32_half(row[b].e) * x_q8[b].d) * static_cast<float>(s0)
             + (e8m0_to_fp32_half(row[b + 1].e) * x_q8[b + 1].d) * static_cast<float>(s1);
    }
    for (; b < nb; ++b) {
        const __m256i idx0 = simd::mxfp4_indices(row[b]);
        const __m256i uw = _mm256_shuffle_epi8(lut256, idx0);
        const __m256i xq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x_q8[b].qs));
        const __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), uw, xq);
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        const int32_t s0 = _mm_cvtsi128_si32(s) - 12 * x_q8[b].sum_q;
        acc += (e8m0_to_fp32_half(row[b].e) * x_q8[b].d) * static_cast<float>(s0);
    }
    return acc;
}

template<int NT>
static void gemv_rows_avx512(const block_mxfp4* W, const Q8Block32* const* x,
                             float* const* y, int32_t rows, int32_t cols) {
    const int32_t nb = cols / QK_MXFP4;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4_u12));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    int32_t r = 0;
    for (; r + 3 < rows; r += 4) {
        const auto* row = W + static_cast<size_t>(r) * nb;
        __m128 acc[NT];
        dot_4rows_avx512(row, row + nb, row + 2 * nb, row + 3 * nb, x, nb, lut512, lut256, acc);
        for (int t = 0; t < NT; ++t) _mm_storeu_ps(y[t] + r, acc[t]);
    }
    // Decode tiles have whole groups of four rows. Keep the single-row
    // accumulation order for callers with a short tail.
    for (; r < rows; ++r) {
        const auto* row = W + static_cast<size_t>(r) * nb;
        for (int t = 0; t < NT; ++t) y[t][r] = dot_row_avx512(row, x[t], nb);
    }
}

static void gemv_avx512(const block_mxfp4* W, const Q8Block32* x, float* y, int32_t rows, int32_t cols) {
    gemv_rows_avx512<1>(W, &x, &y, rows, cols);
}

static void gemv_add_avx512(const block_mxfp4 * W, const Q8Block32 * x_q8, float * y, int32_t rows, int32_t cols, float scale) {
    const int32_t nb = cols / QK_MXFP4;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kvalues_mxfp4_u12));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m128 vscale = _mm_set1_ps(scale);
    int32_t r = 0;
    for (; r + 3 < rows; r += 4) {
        const block_mxfp4 * r0 = W + static_cast<size_t>(r + 0) * nb;
        const block_mxfp4 * r1 = W + static_cast<size_t>(r + 1) * nb;
        const block_mxfp4 * r2 = W + static_cast<size_t>(r + 2) * nb;
        const block_mxfp4 * r3 = W + static_cast<size_t>(r + 3) * nb;
        const __m128 prev = _mm_loadu_ps(y + r);
        __m128 acc[1];
        dot_4rows_avx512(r0, r1, r2, r3, &x_q8, nb, lut512, lut256, acc);
        _mm_storeu_ps(y + r, _mm_fmadd_ps(vscale, acc[0], prev));
    }
    for (; r < rows; ++r) {
        y[r] += scale * dot_row_avx512(W + static_cast<size_t>(r) * nb, x_q8, nb);
    }
}

inline __m512i dot_q8_pair(__m512i uw, const Q8Block32* x) {
    const __m512i q = _mm512_inserti64x4(_mm512_castsi256_si512(simd::load_q8(x[0])), simd::load_q8(x[1]), 1);
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), uw, q);
}

template<int NT>
void gemm_group_avx512(const block_mxfp4* W, const Q8Block32* const* x, float* const* y, int32_t rows, int32_t nb) {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4_u12));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    for (int32_t r = 0; r < rows; ++r) {
        const block_mxfp4* row = W + static_cast<size_t>(r) * nb;
        __m128 acc = _mm_setzero_ps();
        int32_t b = 0;
        for (; b + 1 < nb; b += 2) {
            if (b + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(row + b + 4), _MM_HINT_T0);
            const __m256i idx0 = simd::mxfp4_indices(row[b]);
            const __m256i idx1 = simd::mxfp4_indices(row[b + 1]);
            const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(idx0), idx1, 1);
            const __m512i uw = _mm512_shuffle_epi8(lut512, idx);
            const __m512i p0 = dot_q8_pair(uw, x[0] + b);
            const __m512i p1 = dot_q8_pair(uw, x[1] + b);
            __m512i p2 = _mm512_setzero_si512(), p3 = _mm512_setzero_si512();
            if constexpr (NT == 4) {
                p2 = dot_q8_pair(uw, x[2] + b);
                p3 = dot_q8_pair(uw, x[3] + b);
            }
            const __m512i sums = sum_token_pairs(p0, p1, p2, p3);
            const __m128 dot0 = simd::scale_dot<NT>(_mm512_castsi512_si128(sums), e8m0_to_fp32_half(row[b].e), x, b);
            const __m128 dot1 = simd::scale_dot<NT>(_mm512_extracti32x4_epi32(sums, 2), e8m0_to_fp32_half(row[b + 1].e), x, b + 1);
            acc = _mm_add_ps(acc, dot0);
            acc = _mm_add_ps(acc, dot1);
        }
        if (b < nb) {
            const __m256i uw = _mm256_shuffle_epi8(lut256, simd::mxfp4_indices(row[b]));
            const auto dot = [uw, b](const Q8Block32* q) {
                return _mm256_dpbusd_epi32(_mm256_setzero_si256(), uw, simd::load_q8(q[b]));
            };
            __m256i p2 = _mm256_setzero_si256(), p3 = _mm256_setzero_si256();
            if constexpr (NT == 4) {
                p2 = dot(x[2]);
                p3 = dot(x[3]);
            }
            const __m128i sums = simd::sum_tokens(dot(x[0]), dot(x[1]), p2, p3);
            const __m128 tail = simd::scale_dot<NT>(sums, e8m0_to_fp32_half(row[b].e), x, b);
            acc = _mm_add_ps(acc, tail);
        }
        float result[4];
        _mm_storeu_ps(result, acc);
        for (int t = 0; t < NT; ++t) y[t][r] = result[t];
    }
}

// Wide-batch AVX-512 GEMM for nt > 4 (prefill): unpacks each MXFP4 weight row ONCE into L1 cache
// and reuses the unpacked uint8 weights + E8M0 scales across all nt tokens in 4-token VNNI groups!
// Bit-identical per-token accumulation to gemm_group_avx512.
static void gemm_wide_avx512(const block_mxfp4* W, const Q8Block32* const* x, float* const* y,
                             int32_t nt, int32_t rows, int32_t nb) {
    constexpr int32_t kMaxNb = 256; // covers up (nb=24) and down (nb=128) in <= 8 KiB L1
    alignas(64) uint8_t uw_buf[kMaxNb * 32];
    alignas(64) float wsc_buf[kMaxNb];
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4_u12));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);

    for (int32_t r = 0; r < rows; ++r) {
        const block_mxfp4* row = W + static_cast<size_t>(r) * nb;
        int32_t b = 0;
        for (; b + 1 < nb; b += 2) {
            if (b + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(row + b + 4), _MM_HINT_T0);
            const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(simd::mxfp4_indices(row[b])),
                                                   simd::mxfp4_indices(row[b + 1]), 1);
            _mm512_store_si512(uw_buf + b * 32, _mm512_shuffle_epi8(lut512, idx));
            wsc_buf[b] = e8m0_to_fp32_half(row[b].e);
            wsc_buf[b + 1] = e8m0_to_fp32_half(row[b + 1].e);
        }
        if (b < nb) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(uw_buf + b * 32),
                               _mm256_shuffle_epi8(lut256, simd::mxfp4_indices(row[b])));
            wsc_buf[b] = e8m0_to_fp32_half(row[b].e);
        }

        int32_t t = 0;
        for (; t + 4 <= nt; t += 4) {
            const Q8Block32* const* xt = x + t;
            __m128 acc = _mm_setzero_ps();
            int32_t kb = 0;
            for (; kb + 1 < nb; kb += 2) {
                const __m512i uw = _mm512_load_si512(uw_buf + kb * 32);
                const __m512i p0 = dot_q8_pair(uw, xt[0] + kb);
                const __m512i p1 = dot_q8_pair(uw, xt[1] + kb);
                const __m512i p2 = dot_q8_pair(uw, xt[2] + kb);
                const __m512i p3 = dot_q8_pair(uw, xt[3] + kb);
                const __m512i sums = sum_token_pairs(p0, p1, p2, p3);
                acc = _mm_add_ps(acc, simd::scale_dot<4>(_mm512_castsi512_si128(sums), wsc_buf[kb], xt, kb));
                acc = _mm_add_ps(acc, simd::scale_dot<4>(_mm512_extracti32x4_epi32(sums, 2), wsc_buf[kb + 1], xt, kb + 1));
            }
            if (kb < nb) {
                const __m256i uw = _mm256_load_si256(reinterpret_cast<const __m256i*>(uw_buf + kb * 32));
                const auto dot = [uw, kb](const Q8Block32* q) {
                    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), uw, simd::load_q8(q[kb]));
                };
                const __m128i sums = simd::sum_tokens(dot(xt[0]), dot(xt[1]), dot(xt[2]), dot(xt[3]));
                acc = _mm_add_ps(acc, simd::scale_dot<4>(sums, wsc_buf[kb], xt, kb));
            }
            float res[4];
            _mm_storeu_ps(res, acc);
            y[t + 0][r] = res[0]; y[t + 1][r] = res[1]; y[t + 2][r] = res[2]; y[t + 3][r] = res[3];
        }
        if (t + 2 <= nt) {
            const Q8Block32* const* xt = x + t;
            __m128 acc = _mm_setzero_ps();
            int32_t kb = 0;
            for (; kb + 1 < nb; kb += 2) {
                const __m512i uw = _mm512_load_si512(uw_buf + kb * 32);
                const __m512i sums = sum_token_pairs(dot_q8_pair(uw, xt[0] + kb), dot_q8_pair(uw, xt[1] + kb),
                                                     _mm512_setzero_si512(), _mm512_setzero_si512());
                acc = _mm_add_ps(acc, simd::scale_dot<2>(_mm512_castsi512_si128(sums), wsc_buf[kb], xt, kb));
                acc = _mm_add_ps(acc, simd::scale_dot<2>(_mm512_extracti32x4_epi32(sums, 2), wsc_buf[kb + 1], xt, kb + 1));
            }
            if (kb < nb) {
                const __m256i uw = _mm256_load_si256(reinterpret_cast<const __m256i*>(uw_buf + kb * 32));
                const __m128i sums = simd::sum_tokens(
                    _mm256_dpbusd_epi32(_mm256_setzero_si256(), uw, simd::load_q8(xt[0][kb])),
                    _mm256_dpbusd_epi32(_mm256_setzero_si256(), uw, simd::load_q8(xt[1][kb])),
                    _mm256_setzero_si256(), _mm256_setzero_si256());
                acc = _mm_add_ps(acc, simd::scale_dot<2>(sums, wsc_buf[kb], xt, kb));
            }
            float res[4];
            _mm_storeu_ps(res, acc);
            y[t + 0][r] = res[0]; y[t + 1][r] = res[1];
            t += 2;
        }
        if (t < nt) {
            const Q8Block32* xt = x[t];
            float acc = 0.0f;
            int32_t kb = 0;
            auto hsum256 = [](__m256i v) -> int32_t {
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
                return _mm_cvtsi128_si32(s);
            };
            for (; kb + 1 < nb; kb += 2) {
                const __m512i uw = _mm512_load_si512(uw_buf + kb * 32);
                const __m512i prod = dot_q8_pair(uw, xt + kb);
                const int32_t s0 = hsum256(_mm512_castsi512_si256(prod)) - 12 * xt[kb].sum_q;
                const int32_t s1 = hsum256(_mm512_extracti64x4_epi64(prod, 1)) - 12 * xt[kb + 1].sum_q;
                acc += (wsc_buf[kb] * xt[kb].d) * static_cast<float>(s0)
                     + (wsc_buf[kb + 1] * xt[kb + 1].d) * static_cast<float>(s1);
            }
            if (kb < nb) {
                const __m256i uw = _mm256_load_si256(reinterpret_cast<const __m256i*>(uw_buf + kb * 32));
                const __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), uw, simd::load_q8(xt[kb]));
                const int32_t s0 = hsum256(prod) - 12 * xt[kb].sum_q;
                acc += (wsc_buf[kb] * xt[kb].d) * static_cast<float>(s0);
            }
            y[t][r] = acc;
        }
    }
}

static void gemm_nt_avx512(const block_mxfp4* W, const Q8Block32* const* x, float* const* y,
                           int32_t nt, int32_t rows, int32_t cols) {
    const int32_t nb = cols / QK_MXFP4;
    if (nt > 4 && nb <= 256) {
        gemm_wide_avx512(W, x, y, nt, rows, nb);
        return;
    }
    int32_t t = 0;
    for (; t + 4 <= nt; t += 4) gemm_group_avx512<4>(W, x + t, y + t, rows, nb);
    if (t + 2 <= nt) {
        gemm_group_avx512<2>(W, x + t, y + t, rows, nb);
        t += 2;
    }
    if (t < nt) gemv_avx512(W, x[t], y[t], rows, cols);
}

// dot_4rows_avx512 decodes a weight block pair once for all NT tokens and keeps one accumulator chain per token in gemv's order.
static void gemvn_avx512(const block_mxfp4* W, const Q8Block32* const* x, float* const* y,
                         int32_t nt, int32_t rows, int32_t cols) {
    switch (nt) {
    case 1: return gemv_rows_avx512<1>(W, x, y, rows, cols);
    case 2: return gemv_rows_avx512<2>(W, x, y, rows, cols);
    case 3: return gemv_rows_avx512<3>(W, x, y, rows, cols);
    case 4: return gemv_rows_avx512<4>(W, x, y, rows, cols);
    case 5: return gemv_rows_avx512<5>(W, x, y, rows, cols);
    case 6: return gemv_rows_avx512<6>(W, x, y, rows, cols);
    case 7: return gemv_rows_avx512<7>(W, x, y, rows, cols);
    case 8: return gemv_rows_avx512<8>(W, x, y, rows, cols);
    default: std::abort(); // Callers bound nt by kGemvnMax.
    }
}
static_assert(kGemvnMax == 8);

} // namespace

const Mxfp4CpuOps & mxfp4_ops_avx512() {
    static const Mxfp4CpuOps ops{CpuMxfp4Isa::Avx512Vnni, "avx512-vnni", &gemv_avx512, &gemv_add_avx512,
                                 &gemm_nt_avx512, &gemv_rows_avx512<2>, &gemvn_avx512};
    return ops;
}

void copy_mxfp4_avx512(void* dst, const void* src, size_t bytes) {
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    const size_t prefix = std::min(bytes, (64 - (reinterpret_cast<uintptr_t>(d) & 63)) & size_t(63));
    if (prefix) std::memcpy(d, s, prefix);
    size_t i = prefix;
    for (; bytes - i >= 64; i += 64)
        _mm512_stream_si512(reinterpret_cast<__m512i*>(d + i), _mm512_loadu_si512(s + i));
    if (i < bytes) std::memcpy(d + i, s + i, bytes - i);
    _mm_sfence();
}

void sum_mxfp4_routes_avx512(float* dst, const float* initial, const float* const* sources,
                            int count, int cols) {
    int d = 0;
    for (; d + 16 <= cols; d += 16) {
        __m512 sum = initial ? _mm512_loadu_ps(initial + d) : _mm512_setzero_ps();
        for (int r = 0; r < count; ++r) sum = _mm512_add_ps(sum, _mm512_loadu_ps(sources[r] + d));
        _mm512_storeu_ps(dst + d, sum);
    }
    for (; d < cols; ++d) {
        float sum = initial ? initial[d] : 0.f;
        for (int r = 0; r < count; ++r) sum += sources[r][d];
        dst[d] = sum;
    }
}

} // namespace nc
