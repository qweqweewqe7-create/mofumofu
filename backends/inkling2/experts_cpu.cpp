#include "experts_cpu.hpp"

#include "../muse_glimmer/kv_q8.hpp"
#include "exact.hpp"

#include <rdna4/cpu.hpp>
#include <algorithm>

#if defined(_M_X64) || defined(__x86_64__)
#define MOFU_INKLING_X64 1
#include <immintrin.h>
#endif
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__) || defined(__GNUC__)
#define MOFU_AVX2 __attribute__((target("avx2,fma,f16c")))
#define MOFU_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")))
#else
#define MOFU_AVX2
#define MOFU_AVX512
#endif

namespace rdna4::inkling2 {
namespace {
constexpr std::int8_t kHalves[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

float tree(float* l) {
    for (int d = 16; d; d /= 2)
        for (int i = 0; i < d; ++i) l[i] = l[i] + l[i + d];
    return l[0];
}

void gemv_scalar(const ExpertMatrix& m, std::size_t first, std::size_t last, const float* lanes, float* y) {
    const auto block_cols = m.nvfp4 ? 64u : 32u, block_bytes = m.nvfp4 ? 36u : 34u, words = m.nvfp4 ? 8u : 4u;
    const auto blocks = m.cols / block_cols;
    for (auto r = first; r < last; ++r) {
        const auto* row = m.data + r * m.row_bytes();
        float acc[kLanes]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* block = row + b * block_bytes;
            const auto* x = lanes + b / 4 * words * kLanes;
            for (unsigned d = 0; d < 8; ++d) {
                const auto lane = b % 4 * 8 + d;
                float sum = 0, scale;
                if (m.nvfp4) {
                    const auto* codes = block + 4 + 4 * d;
                    for (unsigned k = 0; k < 8; ++k) {
                        const float w = kHalves[k < 4 ? codes[k] & 15 : codes[k - 4] >> 4], v = x[k * kLanes + lane];
                        sum = k ? ik_fma(w, v, sum) : w * v;
                    }
                    scale = ik_half_scale(block[d / 2]);
                } else {
                    for (unsigned k = 0; k < 4; ++k) {
                        const float w = static_cast<std::int8_t>(block[2 + 4 * d + k]), v = x[k * kLanes + lane];
                        sum = k ? ik_fma(w, v, sum) : w * v;
                    }
                    std::uint16_t half;
                    std::memcpy(&half, block, 2);
                    scale = kvq8::fp16_decode(half);
                }
                acc[lane] = ik_fma(sum, scale, acc[lane]);
            }
        }
        y[r] = tree(acc) * m.side_scale;
    }
}

#ifdef MOFU_INKLING_X64
MOFU_AVX2 float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
}

// Byte k of every 32-bit lane as a float.
#define MOFU_BYTE256(v, k) _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(v, 24 - 8 * (k)), 24))
#define MOFU_BYTE512(v, k) _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(v, 24 - 8 * (k)), 24))

MOFU_AVX2 void gemv_avx2(const ExpertMatrix& m, std::size_t first, std::size_t last, const float* lanes, float* y) {
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kHalves)));
    const __m256i nibble = _mm256_set1_epi8(15), pairs = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    for (auto r = first; r < last; ++r) {
        const auto* block = m.data + r * m.row_bytes();
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        if (m.nvfp4) for (std::size_t b = 0; b < m.cols / 64; ++b, block += 36) {
            const float* x = lanes + b / 4 * 256 + b % 4 * 8;
            const __m256i codes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 4));
            const __m256i lo = _mm256_shuffle_epi8(table, _mm256_and_si256(codes, nibble));
            const __m256i hi = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(codes, 4), nibble));
            __m256 s = _mm256_mul_ps(MOFU_BYTE256(lo, 0), _mm256_loadu_ps(x));
            s = _mm256_fmadd_ps(MOFU_BYTE256(lo, 1), _mm256_loadu_ps(x + 32), s);
            s = _mm256_fmadd_ps(MOFU_BYTE256(lo, 2), _mm256_loadu_ps(x + 64), s);
            s = _mm256_fmadd_ps(MOFU_BYTE256(lo, 3), _mm256_loadu_ps(x + 96), s);
            s = _mm256_fmadd_ps(MOFU_BYTE256(hi, 0), _mm256_loadu_ps(x + 128), s);
            s = _mm256_fmadd_ps(MOFU_BYTE256(hi, 1), _mm256_loadu_ps(x + 160), s);
            s = _mm256_fmadd_ps(MOFU_BYTE256(hi, 2), _mm256_loadu_ps(x + 192), s);
            s = _mm256_fmadd_ps(MOFU_BYTE256(hi, 3), _mm256_loadu_ps(x + 224), s);
            const __m128 scales = _mm_setr_ps(ik_half_scale(block[0]), ik_half_scale(block[1]), ik_half_scale(block[2]), ik_half_scale(block[3]));
            const __m256 scale = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(scales), pairs);
            acc[b % 4] = _mm256_fmadd_ps(s, scale, acc[b % 4]);
        }
        else for (std::size_t b = 0; b < m.cols / 32; ++b, block += 34) {
            const float* x = lanes + b / 4 * 128 + b % 4 * 8;
            const __m256i codes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 2));
            __m256 s = _mm256_mul_ps(MOFU_BYTE256(codes, 0), _mm256_loadu_ps(x));
            s = _mm256_fmadd_ps(MOFU_BYTE256(codes, 1), _mm256_loadu_ps(x + 32), s);
            s = _mm256_fmadd_ps(MOFU_BYTE256(codes, 2), _mm256_loadu_ps(x + 64), s);
            s = _mm256_fmadd_ps(MOFU_BYTE256(codes, 3), _mm256_loadu_ps(x + 96), s);
            std::uint16_t half;
            std::memcpy(&half, block, 2);
            acc[b % 4] = _mm256_fmadd_ps(s, _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(half))), acc[b % 4]);
        }
        const __m256 low = _mm256_add_ps(acc[0], acc[2]), high = _mm256_add_ps(acc[1], acc[3]);
        y[r] = tree8(_mm256_add_ps(low, high)) * m.side_scale;
    }
}

// The scalar functions, but with fused multiply-add as an instruction.
MOFU_AVX2 std::size_t situ_avx2(const float* gate, const float* up, float* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) out[i] = ik_situ(gate[i], up[i]);
    return n;
}

MOFU_AVX512 __m512i load_words(const std::uint8_t* a, const std::uint8_t* b) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a))),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)), 1);
}
MOFU_AVX512 __m512 half_scales(const std::uint8_t* block) { // Of four blocks.
    std::uint32_t words[4];
    for (int b = 0; b < 4; ++b) std::memcpy(&words[b], block + 36 * b, 4);
    const __m512i raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(words)));
    const __m512i low = _mm512_and_si512(raw, _mm512_set1_epi32(127));
    const __m512 normal = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(low, 20), _mm512_set1_epi32(119 << 23)));
    const __m512 tiny = _mm512_mul_ps(_mm512_cvtepi32_ps(low), _mm512_set1_ps(1.f / 1024.f));
    const __m512 v = _mm512_mask_blend_ps(_mm512_cmplt_epi32_mask(low, _mm512_set1_epi32(8)), normal, tiny);
    return _mm512_maskz_mov_ps(_mm512_cmpneq_epi32_mask(raw, _mm512_set1_epi32(127)), v);
}

MOFU_AVX512 __m512 word_sum8(__m512i codes, __m512i table, const float* x) {
    const __m512i nibble = _mm512_set1_epi8(15);
    const __m512i lo = _mm512_shuffle_epi8(table, _mm512_and_si512(codes, nibble));
    const __m512i hi = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(codes, 4), nibble));
    __m512 s = _mm512_mul_ps(MOFU_BYTE512(lo, 0), _mm512_loadu_ps(x));
    s = _mm512_fmadd_ps(MOFU_BYTE512(lo, 1), _mm512_loadu_ps(x + 32), s);
    s = _mm512_fmadd_ps(MOFU_BYTE512(lo, 2), _mm512_loadu_ps(x + 64), s);
    s = _mm512_fmadd_ps(MOFU_BYTE512(lo, 3), _mm512_loadu_ps(x + 96), s);
    s = _mm512_fmadd_ps(MOFU_BYTE512(hi, 0), _mm512_loadu_ps(x + 128), s);
    s = _mm512_fmadd_ps(MOFU_BYTE512(hi, 1), _mm512_loadu_ps(x + 160), s);
    s = _mm512_fmadd_ps(MOFU_BYTE512(hi, 2), _mm512_loadu_ps(x + 192), s);
    return _mm512_fmadd_ps(MOFU_BYTE512(hi, 3), _mm512_loadu_ps(x + 224), s);
}
MOFU_AVX512 __m512 word_sum4(__m512i codes, const float* x) {
    __m512 s = _mm512_mul_ps(MOFU_BYTE512(codes, 0), _mm512_loadu_ps(x));
    s = _mm512_fmadd_ps(MOFU_BYTE512(codes, 1), _mm512_loadu_ps(x + 32), s);
    s = _mm512_fmadd_ps(MOFU_BYTE512(codes, 2), _mm512_loadu_ps(x + 64), s);
    return _mm512_fmadd_ps(MOFU_BYTE512(codes, 3), _mm512_loadu_ps(x + 96), s);
}

MOFU_AVX512 void gemv_avx512(const ExpertMatrix& m, std::size_t first, std::size_t last, const float* lanes, float* y) {
    const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kHalves)));
    const __m512i front = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i back = _mm512_add_epi32(front, _mm512_set1_epi32(8));
    const std::size_t step_bytes = m.nvfp4 ? 144 : 136, step_floats = m.nvfp4 ? 256 : 128;
    const auto steps = m.cols / step_floats, tail = m.cols % step_floats * m.row_bytes() / m.cols;
    for (auto r = first; r < last; ++r) {
        const auto* src = m.data + r * m.row_bytes();
        const float* x = lanes;
        __m512 a = _mm512_setzero_ps(), b = _mm512_setzero_ps();
        alignas(64) std::uint8_t last_step[160]{};
        for (std::size_t i = 0; i < steps + (tail != 0); ++i, src += step_bytes, x += step_floats) {
            if (i == steps) { // A step with fewer blocks: the missing ones are zero.
                std::memcpy(last_step, src, tail);
                src = last_step;
            }
            if (m.nvfp4) {
                const __m512 scales = half_scales(src);
                const __m512 p = word_sum8(load_words(src + 4, src + 40), table, x);
                const __m512 q = word_sum8(load_words(src + 76, src + 112), table, x + 16);
                a = _mm512_fmadd_ps(p, _mm512_permutexvar_ps(front, scales), a);
                b = _mm512_fmadd_ps(q, _mm512_permutexvar_ps(back, scales), b);
            } else {
                std::uint16_t half[8]{};
                for (int k = 0; k < 4; ++k) std::memcpy(&half[k], src + 34 * k, 2);
                const __m512 scales = _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(half))));
                const __m512 p = word_sum4(load_words(src + 2, src + 36), x), q = word_sum4(load_words(src + 70, src + 104), x + 16);
                a = _mm512_fmadd_ps(p, _mm512_permutexvar_ps(_mm512_srli_epi32(front, 2), scales), a);
                b = _mm512_fmadd_ps(q, _mm512_permutexvar_ps(_mm512_srli_epi32(back, 2), scales), b);
            }
        }
        const __m512 v = _mm512_add_ps(a, b);
        y[r] = tree8(_mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1))) * m.side_scale;
    }
}

MOFU_AVX512 __m512 exp512(__m512 x) {
    using namespace exact;
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-kExpLimit)), _mm512_set1_ps(kExpLimit));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(kLog2e)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fmadd_ps(n, _mm512_set1_ps(kLn2Hi), x);
    r = _mm512_fmadd_ps(n, _mm512_set1_ps(kLn2Lo), r);
    __m512 p = _mm512_set1_ps(kExp[0]);
    for (int i = 1; i < 6; ++i) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(kExp[i]));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
    p = _mm512_add_ps(p, _mm512_set1_ps(1));
    const __m512i power = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(power));
}
MOFU_AVX512 __m512 reciprocal512(__m512 x) {
    __m512 r = _mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(0x7ef311c7), _mm512_castps_si512(x)));
    for (int i = 0; i < 4; ++i) r = _mm512_fmadd_ps(r, _mm512_fnmadd_ps(x, r, _mm512_set1_ps(1)), r);
    return r;
}
MOFU_AVX512 __m512 tanh512(__m512 x) {
    using namespace exact;
    const __m512i bits = _mm512_castps_si512(x), sign = _mm512_and_si512(bits, _mm512_set1_epi32(INT32_MIN));
    const __m512 a = _mm512_castsi512_ps(_mm512_xor_si512(bits, sign)), square = _mm512_mul_ps(a, a);
    __m512 p = _mm512_set1_ps(kTanh[0]);
    for (int i = 1; i < 5; ++i) p = _mm512_fmadd_ps(p, square, _mm512_set1_ps(kTanh[i]));
    const __m512 near_zero = _mm512_fmadd_ps(p, _mm512_mul_ps(square, a), a);
    const __m512 d = _mm512_add_ps(exp512(_mm512_add_ps(a, a)), _mm512_set1_ps(1));
    const __m512 far_out = _mm512_fmadd_ps(_mm512_set1_ps(-2), reciprocal512(d), _mm512_set1_ps(1));
    const __m512 v = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(a, _mm512_set1_ps(kTanhPoly), _CMP_LT_OQ), far_out, near_zero);
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(v), sign));
}
MOFU_AVX512 std::size_t situ_avx512(const float* gate, const float* up, float* out, std::size_t n) {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 g = _mm512_loadu_ps(gate + i), u = _mm512_loadu_ps(up + i);
        const __m512 minus = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(g), _mm512_set1_epi32(INT32_MIN)));
        const __m512 sigmoid = reciprocal512(_mm512_add_ps(exp512(minus), _mm512_set1_ps(1)));
        const __m512 a = _mm512_mul_ps(_mm512_mul_ps(tanh512(_mm512_mul_ps(g, _mm512_set1_ps(.25f))), _mm512_set1_ps(4)), sigmoid);
        const __m512 b = _mm512_mul_ps(tanh512(_mm512_mul_ps(u, _mm512_set1_ps(.04f))), _mm512_set1_ps(25));
        _mm512_storeu_ps(out + i, _mm512_mul_ps(a, b));
    }
    return i;
}
#endif
} // namespace

ExpertIsa best_expert_isa() {
#ifdef MOFU_INKLING_X64
    static const auto isa = [] {
        const auto c = detect_cpu();
        if (!c.avx2 || !c.fma) return ExpertIsa::Scalar;
        return c.avx512f && c.avx512bw && c.avx512vl && c.avx512dq ? ExpertIsa::Avx512 : ExpertIsa::Avx2;
    }();
    return isa;
#else
    return ExpertIsa::Scalar;
#endif
}

const char* name(ExpertIsa isa) { return isa == ExpertIsa::Avx512 ? "AVX-512" : isa == ExpertIsa::Avx2 ? "AVX2" : "scalar"; }

void to_lanes(bool nvfp4, const float* x, std::size_t cols, float* lanes) {
    std::fill_n(lanes, lane_floats(nvfp4, cols), 0.f);
    const std::size_t block = nvfp4 ? 64 : 32, words = nvfp4 ? 8 : 4;
    for (std::size_t b = 0; b < cols / block; ++b)
        for (std::size_t d = 0; d < 8; ++d)
            for (std::size_t k = 0; k < words; ++k) {
                const auto from = nvfp4 ? 16 * (d / 2) + 4 * (d % 2) + (k < 4 ? k : k + 4) : 4 * d + k;
                lanes[(b / 4 * words + k) * kLanes + b % 4 * 8 + d] = x[b * block + from];
            }
}

void lane_gemv(ExpertIsa isa, const ExpertMatrix& m, std::size_t first, std::size_t last, const float* lanes, float* y) {
#ifdef MOFU_INKLING_X64
    if (isa == ExpertIsa::Avx512) return gemv_avx512(m, first, last, lanes, y);
    if (isa == ExpertIsa::Avx2) return gemv_avx2(m, first, last, lanes, y);
#else
    (void)isa;
#endif
    gemv_scalar(m, first, last, lanes, y);
}

void lane_situ(ExpertIsa isa, const float* gate, const float* up, float* out, std::size_t n) {
    std::size_t i = 0;
#ifdef MOFU_INKLING_X64
    if (isa == ExpertIsa::Avx512) i = situ_avx512(gate, up, out, n);
    if (isa == ExpertIsa::Avx2) i = situ_avx2(gate, up, out, n);
#else
    (void)isa;
#endif
    for (; i < n; ++i) out[i] = ik_situ(gate[i], up[i]);
}

} // namespace rdna4::inkling2
