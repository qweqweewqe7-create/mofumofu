#include "cpu_experts_avx512.hpp"
#include "cpu_experts_isa.hpp"
#include "ggml_iq_tables.hpp"
#include "platform.hpp"
#include "quant_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <vector>

#if defined(DSV41_BUILD_AVX512) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define DSV41_HAS_AVX512_IMPL 1
#else
#define DSV41_HAS_AVX512_IMPL 0
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define __restrict__ __restrict
#define DSV41_ALWAYS_INLINE __forceinline
#define DSV41_NOINLINE __declspec(noinline)
#else
#define DSV41_ALWAYS_INLINE inline __attribute__((always_inline))
#define DSV41_NOINLINE __attribute__((noinline))
#endif

// IQ3_XXS grid lookup: one 16-lane ZMM gather (lane i = iq3xxs_grid[q[i]]) instead of 16 scalar
// loads + 12 PINSRD + 3 lane inserts. Bitwise identical either way; build with
// -DDSV41_IQ3XXS_ZMM_GATHER=0 to get the scalar-insert path back for A/B timing.
#ifndef DSV41_IQ3XXS_ZMM_GATHER
#define DSV41_IQ3XXS_ZMM_GATHER 1
#endif

namespace dsv41 {

namespace {

inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t load_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t load_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// Built at compile time: this translation unit is compiled for AVX-512, and a runtime static constructor
// here would run (possibly vectorized with AVX-512) at load on every CPU, before any ISA check.
struct alignas(64) Iq1sPlus1Table {
    uint64_t t[2048];
    constexpr Iq1sPlus1Table() : t{} {
        for (int i = 0; i < 2048; ++i) {
            uint64_t w = iq_tables::iq1s_grid[i];
            uint64_t out = 0;
            for (int j = 0; j < 8; ++j) {
                int8_t v = static_cast<int8_t>((w >> (8 * j)) & 0xFFu);
                uint8_t u = static_cast<uint8_t>(v + 1);
                out |= static_cast<uint64_t>(u) << (8 * j);
            }
            t[i] = out;
        }
    }
};
constexpr Iq1sPlus1Table kIq1sPlus1 {};

// Cold path for types without an AVX-512 kernel (or builds without one). Kept out of line so the
// 20 KiB dequant buffer (and its __chkstk probe on Windows) never lands in vec_dot_q8k_avx512's frame.
DSV41_NOINLINE float vec_dot_q8k_fallback(GgmlType type, const void* row_src, const BlockQ8K* x_q8,
                                          size_t n_elems) {
    float x_tmp[5120];
    const size_t nblk = n_elems / 256;
    for (size_t b = 0; b < nblk; ++b) {
        const float d = x_q8[b].d;
        for (int i = 0; i < 256; ++i) x_tmp[b * 256 + i] = d * static_cast<float>(x_q8[b].qs[i]);
    }
    return vec_dot_ref(type, row_src, x_tmp, n_elems);
}

// The AVX-512 table's quantizer (bytes identical to the AVX2 and scalar ones; the public quantize_row_q8_k
// dispatches to the selected table, see cpu_experts_scalar_q8k.cpp).
void quant_q8k_avx512(const float* src, BlockQ8K* dst, size_t n_elems) {
    const size_t nb = n_elems / 256;
#if DSV41_HAS_AVX512_IMPL
    const __m512 v_sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 v_min127 = _mm512_set1_ps(-127.0f);
    const __m512 v_max127 = _mm512_set1_ps(127.0f);
    for (size_t b = 0; b < nb; ++b) {
        const float* x = src + b * 256;
        __m512 vmax0 = _mm512_setzero_ps();
        __m512 vmax1 = _mm512_setzero_ps();
        for (int i = 0; i < 256; i += 32) {
            __m512 a0 = _mm512_and_ps(_mm512_loadu_ps(x + i), v_sign_mask);
            __m512 a1 = _mm512_and_ps(_mm512_loadu_ps(x + i + 16), v_sign_mask);
            vmax0 = _mm512_max_ps(vmax0, a0);
            vmax1 = _mm512_max_ps(vmax1, a1);
        }
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
        BlockQ8K& blk = dst[b];
        if (amax == 0.0f) {
            blk.d = 0.0f;
            std::memset(blk.qs, 0, sizeof(blk.qs));
            std::memset(blk.bsums, 0, sizeof(blk.bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        blk.d = amax / 127.0f;
        const __m512 vscale = _mm512_set1_ps(iscale);
        for (int g = 0; g < 16; ++g) {
            __m512 vf = _mm512_mul_ps(_mm512_loadu_ps(x + g * 16), vscale);
            vf = _mm512_min_ps(_mm512_max_ps(vf, v_min127), v_max127);
            __m512i vi = _mm512_cvtps_epi32(vf);
            blk.bsums[g] = static_cast<int16_t>(_mm512_reduce_add_epi32(vi));
            __m128i v8 = _mm512_cvtepi32_epi8(vi);
            _mm_store_si128(reinterpret_cast<__m128i*>(blk.qs + g * 16), v8);
        }
    }
#else
    for (size_t b = 0; b < nb; ++b) {
        const float* x = src + b * 256;
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(x[i]));
        BlockQ8K& blk = dst[b];
        if (amax == 0.0f) {
            blk.d = 0.0f;
            std::memset(blk.qs, 0, sizeof(blk.qs));
            std::memset(blk.bsums, 0, sizeof(blk.bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        blk.d = amax / 127.0f;
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int j = 0; j < 16; ++j) {
                float f = x[g * 16 + j] * iscale;  // same clamp rule as the SIMD path (NaN -> -127)
                f = f > -127.0f ? f : -127.0f;
                f = f < 127.0f ? f : 127.0f;
                const int v = static_cast<int>(std::lrintf(f));
                blk.qs[g * 16 + j] = static_cast<int8_t>(v);
                s += v;
            }
            blk.bsums[g] = static_cast<int16_t>(s);
        }
    }
#endif
}

} // namespace

#if DSV41_HAS_AVX512_IMPL

namespace {

static inline float fast_fp16_to_f32(uint16_t h) {
#if defined(__F16C__) || defined(_MSC_VER)
    return _cvtsh_ss(h);
#else
    return fp16_to_f32(h);
#endif
}

// Load 8 u64 table entries directly into vector registers (zero microcoded VPGATHER stall, zero GPR->XMM crossing!).
static inline __m512i load8_u64_tbl(const uint64_t* tbl,
                                    uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
                                    uint32_t i4, uint32_t i5, uint32_t i6, uint32_t i7) {
    __m128i a0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tbl + i0));
    __m128i a1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tbl + i1));
    __m128i a2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tbl + i2));
    __m128i a3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tbl + i3));
    __m128i a4 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tbl + i4));
    __m128i a5 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tbl + i5));
    __m128i a6 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tbl + i6));
    __m128i a7 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tbl + i7));

    __m128i v01 = _mm_unpacklo_epi64(a0, a1);
    __m128i v23 = _mm_unpacklo_epi64(a2, a3);
    __m128i v45 = _mm_unpacklo_epi64(a4, a5);
    __m128i v67 = _mm_unpacklo_epi64(a6, a7);

    __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(v01), v23, 1);
    __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(v45), v67, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

// Load 16 u32 table entries into one vector, lane i = tbl[q[i]] (for IQ3_XXS).
static inline __m512i load16_u32_tbl(const uint32_t* tbl, const uint8_t* q) {
#if DSV41_IQ3XXS_ZMM_GATHER
    // vpmovzxbd: lane i = q[i] (0..255, always inside the 256-entry grid); scale 4 = sizeof(uint32_t).
    const __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q)));
    return _mm512_i32gather_epi32(idx, tbl, 4);
#else
    // _mm_set_epi32 takes lanes high-to-low, so v0 lanes 0..3 = tbl[q[0..3]]; v1/v2/v3 fill lanes 4..15.
    __m128i v0 = _mm_set_epi32(static_cast<int>(tbl[q[3]]),  static_cast<int>(tbl[q[2]]),
                               static_cast<int>(tbl[q[1]]),  static_cast<int>(tbl[q[0]]));
    __m128i v1 = _mm_set_epi32(static_cast<int>(tbl[q[7]]),  static_cast<int>(tbl[q[6]]),
                               static_cast<int>(tbl[q[5]]),  static_cast<int>(tbl[q[4]]));
    __m128i v2 = _mm_set_epi32(static_cast<int>(tbl[q[11]]), static_cast<int>(tbl[q[10]]),
                               static_cast<int>(tbl[q[9]]),  static_cast<int>(tbl[q[8]]));
    __m128i v3 = _mm_set_epi32(static_cast<int>(tbl[q[15]]), static_cast<int>(tbl[q[14]]),
                               static_cast<int>(tbl[q[13]]), static_cast<int>(tbl[q[12]]));
    __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
    __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(v2), v3, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
#endif
}

static inline __m512i broadcast_4x4_i32(int32_t s0, int32_t s1, int32_t s2, int32_t s3) {
    __m128i v = _mm_set_epi32(s3, s2, s1, s0);
    const __m512i idx = _mm512_set_epi32(3,3,3,3, 2,2,2,2, 1,1,1,1, 0,0,0,0);
    return _mm512_permutexvar_epi32(idx, _mm512_castsi128_si512(v));
}

static inline __mmask64 simd_ksigns8_x8(__m128i v7) {
    __m128i pop = _mm_popcnt_epi8(v7);
    __m128i par = _mm_and_si128(_mm_slli_epi16(pop, 7), _mm_set1_epi8(static_cast<char>(0x80)));
    __m128i s8  = _mm_or_si128(v7, par);
    return static_cast<__mmask64>(_mm_cvtsi128_si64(s8));
}

static inline __mmask64 simd_ksigns8_from_2u32(uint32_t s0, uint32_t s1) {
    const __m256i v = _mm256_set_epi32(
        static_cast<int>(s1), static_cast<int>(s1), static_cast<int>(s1), static_cast<int>(s1),
        static_cast<int>(s0), static_cast<int>(s0), static_cast<int>(s0), static_cast<int>(s0));
    const __m256i sh = _mm256_set_epi32(21, 14, 7, 0, 21, 14, 7, 0);
    const __m256i fields = _mm256_and_si256(_mm256_srlv_epi32(v, sh), _mm256_set1_epi32(0x7F));
    const __m128i bytes8 = _mm256_cvtepi32_epi8(fields);
    return simd_ksigns8_x8(bytes8);
}

// ============================================================================
// Block kernels: each handles one 256-value superblock of one row and adds its contribution to a
// float vector accumulator (facc, reduced once per row) plus an optional scalar term (extra).
// Rows are processed NR at a time (dot_rows) so several weight streams are in flight per thread.
// ============================================================================
constexpr int kPrefetchAhead = 1024; // bytes ahead within each row (prefetches never fault)

// BlockFn is a template constant (not a runtime pointer) so every block call is direct and the
// always-inline block kernel is expanded into the superblock loop: no vzeroupper + call per block.
template <int NR, int NT, int BS, auto BlockFn>
static DSV41_ALWAYS_INLINE void dot_rows(const uint8_t* const* __restrict__ pr, const BlockQ8K* const* __restrict__ x,
                                         size_t nb, float* __restrict__ out) {
    __m512 facc[NR][NT] = {};
    float extra[NR][NT] = {};
    for (size_t b = 0; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const uint8_t* blk = pr[r] + b * BS;
            _mm_prefetch(reinterpret_cast<const char*>(blk + kPrefetchAhead), _MM_HINT_T0);
            BlockFn(blk, x, b, facc[r], extra[r], NT, nullptr, nullptr, nullptr);
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NT; ++t)
            out[r * NT + t] = _mm512_reduce_add_ps(facc[r][t]) + extra[r][t];
}

struct SignedQuarter {
    __m512i magnitudes;
    __m512i scales;
    __mmask64 signs;
};

static inline void accumulate_wide_signed(const SignedQuarter (&q)[4], const BlockQ8K* x, int n, float weight_d, float factor, __m512* facc) {
    const __m512i zero = _mm512_setzero_si512();
    for (int t = 0; t < n; ++t) {
        const auto& xb = x[t];
        __m512i sum = zero;
        for (int k = 0; k < 4; ++k) {
            const __m512i input = _mm512_load_si512(xb.qs + 64 * k);
            const __m512i signed_input = _mm512_mask_sub_epi8(input, q[k].signs, zero, input);
            const __m512i dot = _mm512_dpbusd_epi32(zero, q[k].magnitudes, signed_input);
            sum = _mm512_add_epi32(sum, _mm512_mullo_epi32(dot, q[k].scales));
        }
        const float d = weight_d * xb.d * factor;
        facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(d), facc[t]);
    }
}

// 1. IQ2_S (82 B / 256 vals)
template <int NT>
static DSV41_ALWAYS_INLINE void blk_iq2_s(const uint8_t* __restrict__ blk, const BlockQ8K* const* x,
                             size_t b, __m512* facc, float* extra, int n,
                             const BlockQ8K* packed, __m512i* wide_acc, int32_t* wide_delta) {
    const __m512i zero = _mm512_setzero_si512();
    const float weight_d = fast_fp16_to_f32(load_u16(blk));
    const uint8_t* qs     = blk + 2;
    const uint8_t* signs  = blk + 34;
    const uint8_t* qh     = blk + 66;
    const uint8_t* scales = blk + 74;
    __m512i sb_acc[NT ? NT : 1] = {};
    SignedQuarter decoded[NT ? 1 : 4];
    for (int k = 0; k < 4; ++k) {
        const int ib0 = 2 * k;
        const int ib1 = 2 * k + 1;
        const uint32_t h0 = qh[ib0];
        const uint32_t h1 = qh[ib1];
        const uint8_t* q0 = qs + 4 * ib0;
        const uint8_t* q1 = qs + 4 * ib1;
        const __m512i mag64 = load8_u64_tbl(iq_tables::iq2s_grid,
            q0[0] | ((h0 << 8) & 0x300u), q0[1] | ((h0 << 6) & 0x300u),
            q0[2] | ((h0 << 4) & 0x300u), q0[3] | ((h0 << 2) & 0x300u),
            q1[0] | ((h1 << 8) & 0x300u), q1[1] | ((h1 << 6) & 0x300u),
            q1[2] | ((h1 << 4) & 0x300u), q1[3] | ((h1 << 2) & 0x300u));
        const __mmask64 smask = static_cast<__mmask64>(load_u64(signs + 8 * k));
        const uint8_t sc0 = scales[ib0];
        const uint8_t sc1 = scales[ib1];
        const __m512i vsc = broadcast_4x4_i32(
            2 * (sc0 & 0x0F) + 1, 2 * (sc0 >> 4) + 1,
            2 * (sc1 & 0x0F) + 1, 2 * (sc1 >> 4) + 1);
        if constexpr (!NT) {
            decoded[k] = {mag64, vsc, smask};
            continue;
        }
        for (int t = 0; t < NT; ++t) {
            const __m512i qx64 = _mm512_load_si512(x[t][b].qs + 64 * k);
            const __m512i sqx = _mm512_mask_sub_epi8(qx64, smask, zero, qx64);
            const __m512i dots = _mm512_dpbusd_epi32(zero, mag64, sqx);
            sb_acc[t] = _mm512_add_epi32(sb_acc[t], _mm512_mullo_epi32(dots, vsc));
        }
    }
    if constexpr (!NT) {
        accumulate_wide_signed(decoded, packed, n, weight_d, 0.125f, facc);
        return;
    }
    for (int t = 0; t < NT; ++t) {
        const float d = weight_d * x[t][b].d * 0.125f;
        facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sb_acc[t]), _mm512_set1_ps(d), facc[t]);
    }
}

// 2. IQ2_XXS (66 B / 256 vals)
template <int NT>
static DSV41_ALWAYS_INLINE void blk_iq2_xxs(const uint8_t* __restrict__ blk, const BlockQ8K* const* x,
                             size_t b, __m512* facc, float* extra, int n,
                             const BlockQ8K* packed, __m512i* wide_acc, int32_t* wide_delta) {
    const __m512i zero = _mm512_setzero_si512();
    const float weight_d = fast_fp16_to_f32(load_u16(blk));
    const uint8_t* qs = blk + 2;
    __m512i sb_acc[NT ? NT : 1] = {};
    SignedQuarter decoded[NT ? 1 : 4];
    for (int k = 0; k < 4; ++k) {
        const uint8_t* q = qs + 16 * k;
        const uint32_t s0 = load_u32(q + 4);
        const uint32_t s1 = load_u32(q + 12);
        const __m512i mag64 = load8_u64_tbl(iq_tables::iq2xxs_grid,
            q[0], q[1], q[2], q[3], q[8], q[9], q[10], q[11]);
        const __mmask64 smask = simd_ksigns8_from_2u32(s0, s1);
        const int32_t sc0 = 2 * static_cast<int32_t>(s0 >> 28) + 1;
        const int32_t sc1 = 2 * static_cast<int32_t>(s1 >> 28) + 1;
        const __m512i vsc = broadcast_4x4_i32(sc0, sc0, sc1, sc1);
        if constexpr (!NT) {
            decoded[k] = {mag64, vsc, smask};
            continue;
        }
        for (int t = 0; t < NT; ++t) {
            const __m512i qx64 = _mm512_load_si512(x[t][b].qs + 64 * k);
            const __m512i sqx = _mm512_mask_sub_epi8(qx64, smask, zero, qx64);
            const __m512i dots = _mm512_dpbusd_epi32(zero, mag64, sqx);
            sb_acc[t] = _mm512_add_epi32(sb_acc[t], _mm512_mullo_epi32(dots, vsc));
        }
    }
    if constexpr (!NT) {
        accumulate_wide_signed(decoded, packed, n, weight_d, 0.125f, facc);
        return;
    }
    for (int t = 0; t < NT; ++t) {
        const float d = weight_d * x[t][b].d * 0.125f;
        facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sb_acc[t]), _mm512_set1_ps(d), facc[t]);
    }
}

// 3. IQ3_XXS (98 B / 256 vals)
template <int NT>
static DSV41_ALWAYS_INLINE void blk_iq3_xxs(const uint8_t* __restrict__ blk, const BlockQ8K* const* x,
                             size_t b, __m512* facc, float* extra, int n,
                             const BlockQ8K* packed, __m512i* wide_acc, int32_t* wide_delta) {
    const __m512i zero = _mm512_setzero_si512();
    const float weight_d = fast_fp16_to_f32(load_u16(blk));
    const uint8_t* qs  = blk + 2;
    const uint8_t* aux = blk + 66;
    __m512i sb_acc[NT ? NT : 1] = {};
    SignedQuarter decoded[NT ? 1 : 4];
    for (int k = 0; k < 4; ++k) {
        const uint8_t* q = qs + 16 * k;
        const uint32_t s0 = load_u32(aux + 8 * k + 0);
        const uint32_t s1 = load_u32(aux + 8 * k + 4);
        const __m512i mag64 = load16_u32_tbl(iq_tables::iq3xxs_grid, q);
        const __mmask64 smask = simd_ksigns8_from_2u32(s0, s1);
        const int32_t sc0 = 2 * static_cast<int32_t>(s0 >> 28) + 1;
        const int32_t sc1 = 2 * static_cast<int32_t>(s1 >> 28) + 1;
        const __m512i vsc = broadcast_4x4_i32(sc0, sc0, sc1, sc1);
        if constexpr (!NT) {
            decoded[k] = {mag64, vsc, smask};
            continue;
        }
        for (int t = 0; t < NT; ++t) {
            const __m512i qx64 = _mm512_load_si512(x[t][b].qs + 64 * k);
            const __m512i sqx = _mm512_mask_sub_epi8(qx64, smask, zero, qx64);
            const __m512i dots = _mm512_dpbusd_epi32(zero, mag64, sqx);
            sb_acc[t] = _mm512_add_epi32(sb_acc[t], _mm512_mullo_epi32(dots, vsc));
        }
    }
    if constexpr (!NT) {
        accumulate_wide_signed(decoded, packed, n, weight_d, 0.25f, facc);
        return;
    }
    for (int t = 0; t < NT; ++t) {
        const float d = weight_d * x[t][b].d * 0.25f;
        facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sb_acc[t]), _mm512_set1_ps(d), facc[t]);
    }
}

// 4. IQ1_S (50 B / 256 vals): grid+1 table makes values unsigned; the -7/-9 delta goes through bsums.
template <int NT>
static DSV41_ALWAYS_INLINE void blk_iq1_s(const uint8_t* __restrict__ blk, const BlockQ8K* const* x,
                             size_t b, __m512* facc, float* extra, int n,
                             const BlockQ8K* packed, __m512i* wide_acc, int32_t* wide_delta) {
    const __m512i zero = _mm512_setzero_si512();
    const float weight_d = fast_fp16_to_f32(load_u16(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 34;
    // dot_rows always passes n == NT, so the token loops get a compile-time trip count there.
    const int nt = NT ? NT : n;
    __m512i local_acc[NT ? NT : 1] = {};
    __m512i* sb_acc = NT ? local_acc : wide_acc;
    if constexpr (!NT) std::fill_n(sb_acc, n, zero);
    int32_t local_delta[NT ? NT : 1] = {};
    int32_t* delta_acc = NT ? local_delta : wide_delta;
    if constexpr (!NT) std::fill_n(delta_acc, n, 0);
    for (int k = 0; k < 4; ++k) {
        const int ib0 = 2 * k;
        const int ib1 = 2 * k + 1;
        const uint16_t h0 = load_u16(qh + 2 * ib0);
        const uint16_t h1 = load_u16(qh + 2 * ib1);
        const uint8_t* q0 = qs + 4 * ib0;
        const uint8_t* q1 = qs + 4 * ib1;
        const __m512i u64 = load8_u64_tbl(kIq1sPlus1.t,
            q0[0] | ((static_cast<uint32_t>((h0 >> 0) & 7u)) << 8),
            q0[1] | ((static_cast<uint32_t>((h0 >> 3) & 7u)) << 8),
            q0[2] | ((static_cast<uint32_t>((h0 >> 6) & 7u)) << 8),
            q0[3] | ((static_cast<uint32_t>((h0 >> 9) & 7u)) << 8),
            q1[0] | ((static_cast<uint32_t>((h1 >> 0) & 7u)) << 8),
            q1[1] | ((static_cast<uint32_t>((h1 >> 3) & 7u)) << 8),
            q1[2] | ((static_cast<uint32_t>((h1 >> 6) & 7u)) << 8),
            q1[3] | ((static_cast<uint32_t>((h1 >> 9) & 7u)) << 8));
        const int32_t sc0 = 2 * static_cast<int32_t>((h0 >> 12) & 7u) + 1;
        const int32_t sc1 = 2 * static_cast<int32_t>((h1 >> 12) & 7u) + 1;
        const __m512i vsc = broadcast_4x4_i32(sc0, sc0, sc1, sc1);
        const int32_t adj0 = (h0 & 0x8000u) ? -9 : -7;
        const int32_t adj1 = (h1 & 0x8000u) ? -9 : -7;
        for (int t = 0; t < nt; ++t) {
            const __m512i qx64 = _mm512_load_si512((NT ? x[t][b] : packed[t]).qs + 64 * k);
            const __m512i dots = _mm512_dpbusd_epi32(zero, u64, qx64);
            sb_acc[t] = _mm512_add_epi32(sb_acc[t], _mm512_mullo_epi32(dots, vsc));
            const int16_t* bs = (NT ? x[t][b] : packed[t]).bsums;
            const int32_t bsum0 = static_cast<int32_t>(bs[2 * ib0]) + static_cast<int32_t>(bs[2 * ib0 + 1]);
            const int32_t bsum1 = static_cast<int32_t>(bs[2 * ib1]) + static_cast<int32_t>(bs[2 * ib1 + 1]);
            delta_acc[t] += sc0 * adj0 * bsum0 + sc1 * adj1 * bsum1;
        }
    }
    for (int t = 0; t < nt; ++t) {
        const float d = weight_d * (NT ? x[t][b] : packed[t]).d * 0.125f;
        facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sb_acc[t]), _mm512_set1_ps(8.0f * d), facc[t]);
        extra[t] += d * static_cast<float>(delta_acc[t]);
    }
}

// 5. IQ2_XS (74 B / 256 vals)
template <int NT>
static DSV41_ALWAYS_INLINE void blk_iq2_xs(const uint8_t* __restrict__ blk, const BlockQ8K* const* x,
                             size_t b, __m512* facc, float* extra, int n,
                             const BlockQ8K* packed, __m512i* wide_acc, int32_t* wide_delta) {
    const __m512i zero = _mm512_setzero_si512();
    const float weight_d = fast_fp16_to_f32(load_u16(blk));
    const uint8_t* qs     = blk + 2;
    const uint8_t* scales = blk + 66;
    __m512i sb_acc[NT ? NT : 1] = {};
    SignedQuarter decoded[NT ? 1 : 4];
    for (int k = 0; k < 4; ++k) {
        const int ib0 = 2 * k;
        const int ib1 = 2 * k + 1;
        const uint8_t* q = qs + 16 * k;
        const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
        const __m256i v32 = _mm256_cvtepu16_epi32(v16);
        const __m128i s7_bytes = _mm256_cvtepi32_epi8(_mm256_srli_epi32(v32, 9));
        const __mmask64 smask = simd_ksigns8_x8(s7_bytes);
        uint16_t u[8];
        std::memcpy(u, q, 16);
        const __m512i mag64 = load8_u64_tbl(iq_tables::iq2xs_grid,
            u[0] & 511u, u[1] & 511u, u[2] & 511u, u[3] & 511u,
            u[4] & 511u, u[5] & 511u, u[6] & 511u, u[7] & 511u);
        const uint8_t sc0 = scales[ib0];
        const uint8_t sc1 = scales[ib1];
        const __m512i vsc = broadcast_4x4_i32(
            2 * (sc0 & 0x0F) + 1, 2 * (sc0 >> 4) + 1,
            2 * (sc1 & 0x0F) + 1, 2 * (sc1 >> 4) + 1);
        if constexpr (!NT) {
            decoded[k] = {mag64, vsc, smask};
            continue;
        }
        for (int t = 0; t < NT; ++t) {
            const __m512i qx64 = _mm512_load_si512(x[t][b].qs + 64 * k);
            const __m512i sqx = _mm512_mask_sub_epi8(qx64, smask, zero, qx64);
            const __m512i dots = _mm512_dpbusd_epi32(zero, mag64, sqx);
            sb_acc[t] = _mm512_add_epi32(sb_acc[t], _mm512_mullo_epi32(dots, vsc));
        }
    }
    if constexpr (!NT) {
        accumulate_wide_signed(decoded, packed, n, weight_d, 0.125f, facc);
        return;
    }
    for (int t = 0; t < NT; ++t) {
        const float d = weight_d * x[t][b].d * 0.125f;
        facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sb_acc[t]), _mm512_set1_ps(d), facc[t]);
    }
}

// 6. Q2_K (84 B / 256 vals)
template <int NT>
static DSV41_ALWAYS_INLINE void blk_q2_k(const uint8_t* __restrict__ blk, const BlockQ8K* const* x,
                             size_t b, __m512* facc, float* extra, int n,
                             const BlockQ8K* packed, __m512i* wide_acc, int32_t* wide_delta) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i m3   = _mm512_set1_epi8(3);
    const uint8_t* scales = blk;
    const uint8_t* qs     = blk + 16;
    const float weight_d = fast_fp16_to_f32(load_u16(blk + 80));
    const float weight_dmin = fast_fp16_to_f32(load_u16(blk + 82));
    // dot_rows always passes n == NT, so the token loops get a compile-time trip count there.
    const int nt = NT ? NT : n;
    __m512i local_acc[NT ? NT : 1] = {};
    __m512i* sb_acc = NT ? local_acc : wide_acc;
    if constexpr (!NT) std::fill_n(sb_acc, n, zero);
    for (int half = 0; half < 2; ++half) {
        __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * half));
        __m512i q_lo = _mm512_inserti64x4(_mm512_castsi256_si512(q256), _mm256_srli_epi16(q256, 2), 1);
        __m512i q_hi = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_srli_epi16(q256, 4)),
                                          _mm256_srli_epi16(q256, 6), 1);
        q_lo = _mm512_and_si512(q_lo, m3);
        q_hi = _mm512_and_si512(q_hi, m3);
        const uint8_t* sc = scales + 8 * half;
        const __m512i vsc0 = broadcast_4x4_i32(sc[0] & 15, sc[1] & 15, sc[2] & 15, sc[3] & 15);
        const __m512i vsc1 = broadcast_4x4_i32(sc[4] & 15, sc[5] & 15, sc[6] & 15, sc[7] & 15);
        for (int t = 0; t < nt; ++t) {
            const int8_t* qx = (NT ? x[t][b] : packed[t]).qs;
            const __m512i d0 = _mm512_dpbusd_epi32(zero, q_lo, _mm512_load_si512(qx + 128 * half));
            const __m512i d1 = _mm512_dpbusd_epi32(zero, q_hi, _mm512_load_si512(qx + 128 * half + 64));
            sb_acc[t] = _mm512_add_epi32(sb_acc[t], _mm512_mullo_epi32(d0, vsc0));
            sb_acc[t] = _mm512_add_epi32(sb_acc[t], _mm512_mullo_epi32(d1, vsc1));
        }
    }
    for (int t = 0; t < nt; ++t) {
        const float d = weight_d * (NT ? x[t][b] : packed[t]).d;
        const float dmin = weight_dmin * (NT ? x[t][b] : packed[t]).d;
        const int16_t* bs = (NT ? x[t][b] : packed[t]).bsums;
        int32_t min_sum = 0;
        for (int i = 0; i < 16; ++i) min_sum += static_cast<int32_t>(scales[i] >> 4) * bs[i];
        facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sb_acc[t]), _mm512_set1_ps(d), facc[t]);
        extra[t] -= dmin * static_cast<float>(min_sum);
    }
}

template <int NR, int NT = 1>
static inline bool dot_rows_dispatch(GgmlType type, const uint8_t* const* pr, const BlockQ8K* const* x, size_t nb,
                                     float* out) {
    switch (type) {
        case GgmlType::IQ2_S:   dot_rows<NR, NT, 82, blk_iq2_s<NT>>(pr, x, nb, out);   return true;
        case GgmlType::IQ2_XXS: dot_rows<NR, NT, 66, blk_iq2_xxs<NT>>(pr, x, nb, out); return true;
        case GgmlType::IQ3_XXS: dot_rows<NR, NT, 98, blk_iq3_xxs<NT>>(pr, x, nb, out); return true;
        case GgmlType::IQ1_S:   dot_rows<NR, NT, 50, blk_iq1_s<NT>>(pr, x, nb, out);   return true;
        case GgmlType::IQ2_XS:  dot_rows<NR, NT, 74, blk_iq2_xs<NT>>(pr, x, nb, out);  return true;
        case GgmlType::Q2_K:    dot_rows<NR, NT, 84, blk_q2_k<NT>>(pr, x, nb, out);    return true;
        default: return false;
    }
}

// Contiguous rows, one token: each row runs exactly the dot_rows<1, 1> sequence that
// vec_dot_q8k_avx512 runs, so every out[r] is bitwise equal to the per-row call.
template <int BS, auto BlockFn>
static void gemv_rows(const uint8_t* w, size_t row_bytes, const BlockQ8K* x, float* out, int n_rows,
                      size_t nb) {
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t* pr[1] = {w + static_cast<size_t>(r) * row_bytes};
        dot_rows<1, 1, BS, BlockFn>(pr, &x, nb, out + r);
    }
}

template <int BlockBytes, auto BlockFn>
static void dot_wide(const uint8_t* weights, size_t stride, int rows, const BlockQ8K* packed,
                     int n, size_t blocks, float* out) {
    __m512 sums[kPrefillDotRows * kMaxPrefillChunk];
    __m512i block_sums[kMaxPrefillChunk];
    int32_t delta[kMaxPrefillChunk];
    float extra[kPrefillDotRows * kMaxPrefillChunk];
    std::fill_n(sums, rows * n, _mm512_setzero_ps());
    std::fill_n(extra, rows * n, 0.0f);
    // All rows of the panel reuse the same contiguous activation blocks in the inner cache.
    for (size_t b = 0; b < blocks; ++b) {
        for (int r = 0; r < rows; ++r) {
            const uint8_t* block = weights + r * stride + b * BlockBytes;
            _mm_prefetch(reinterpret_cast<const char*>(block + kPrefetchAhead), _MM_HINT_T0);
            BlockFn(block, nullptr, b, sums + r * n, extra + r * n, n, packed + b * n, block_sums, delta);
        }
    }
    for (int i = 0; i < rows * n; ++i) out[i] = _mm512_reduce_add_ps(sums[i]) + extra[i];
}

} // namespace

#endif // DSV41_HAS_AVX512_IMPL

float vec_dot_q8k_avx512(GgmlType type, const void* row_src, const BlockQ8K* x_q8, size_t n_elems) {
#if DSV41_HAS_AVX512_IMPL
    {
        const uint8_t* pr[1] = {static_cast<const uint8_t*>(row_src)};
        float out = 0.0f;
        if (dot_rows_dispatch<1>(type, pr, &x_q8, n_elems / 256, &out)) return out;
    }
#endif
    return vec_dot_q8k_fallback(type, row_src, x_q8, n_elems);
}

void vec_gemv_q8k_rows_avx512(GgmlType type, const uint8_t* w_rows, size_t row_bytes, const BlockQ8K* x_q8,
                              float* out, int n_rows, size_t n_elems) {
#if DSV41_HAS_AVX512_IMPL
    const size_t nb = n_elems / 256;
    switch (type) {
        case GgmlType::IQ2_S:   return gemv_rows<82, blk_iq2_s<1>>(w_rows, row_bytes, x_q8, out, n_rows, nb);
        case GgmlType::IQ2_XXS: return gemv_rows<66, blk_iq2_xxs<1>>(w_rows, row_bytes, x_q8, out, n_rows, nb);
        case GgmlType::IQ3_XXS: return gemv_rows<98, blk_iq3_xxs<1>>(w_rows, row_bytes, x_q8, out, n_rows, nb);
        case GgmlType::IQ1_S:   return gemv_rows<50, blk_iq1_s<1>>(w_rows, row_bytes, x_q8, out, n_rows, nb);
        case GgmlType::IQ2_XS:  return gemv_rows<74, blk_iq2_xs<1>>(w_rows, row_bytes, x_q8, out, n_rows, nb);
        case GgmlType::Q2_K:    return gemv_rows<84, blk_q2_k<1>>(w_rows, row_bytes, x_q8, out, n_rows, nb);
        default: break;
    }
#endif
    for (int r = 0; r < n_rows; ++r)
        out[r] = vec_dot_q8k_fallback(type, w_rows + static_cast<size_t>(r) * row_bytes, x_q8, n_elems);
}

void vec_dot2_q8k_avx512(GgmlType type, const uint8_t* row0, const uint8_t* row1,
                         const BlockQ8K* x_q8, size_t n_elems, float out2[2]) {
#if DSV41_HAS_AVX512_IMPL
    const uint8_t* pr[2] = {row0, row1};
    if (dot_rows_dispatch<2>(type, pr, &x_q8, n_elems / 256, out2)) return;
#endif
    out2[0] = vec_dot_q8k_avx512(type, row0, x_q8, n_elems);
    out2[1] = vec_dot_q8k_avx512(type, row1, x_q8, n_elems);
}

void vec_dot_multi_q8k_avx512(GgmlType type, const uint8_t* row, const BlockQ8K* const* inputs,
                              int n, size_t n_elems, float* out) {
#ifdef DSV41_BUILD_AVX512
    const size_t nb = n_elems / 256;
    if (n % 2) {
        *out++ = vec_dot_q8k_avx512(type, row, *inputs++, n_elems);
        --n;
    }
    for (; n >= 4; n -= 4, inputs += 4, out += 4) {
        if (!dot_rows_dispatch<1, 4>(type, &row, inputs, nb, out)) {
            for (int i = 0; i < 4; ++i) out[i] = vec_dot_q8k_avx512(type, row, inputs[i], n_elems);
        }
    }
    if (n == 0 || dot_rows_dispatch<1, 2>(type, &row, inputs, nb, out)) return;
#endif
    for (int i = 0; i < n; ++i) out[i] = vec_dot_q8k_avx512(type, row, inputs[i], n_elems);
}

void vec_dot_prefill_q8k_avx512(GgmlType type, const uint8_t* weights, size_t stride, int rows,
                                const BlockQ8K* packed, int n, size_t n_elems, float* out) {
#if DSV41_HAS_AVX512_IMPL
    const size_t blocks = n_elems / 256;
    switch (type) {
        case GgmlType::IQ2_S:   return dot_wide<82, blk_iq2_s<0>>(weights, stride, rows, packed, n, blocks, out);
        case GgmlType::IQ2_XXS: return dot_wide<66, blk_iq2_xxs<0>>(weights, stride, rows, packed, n, blocks, out);
        case GgmlType::IQ3_XXS: return dot_wide<98, blk_iq3_xxs<0>>(weights, stride, rows, packed, n, blocks, out);
        case GgmlType::IQ1_S:   return dot_wide<50, blk_iq1_s<0>>(weights, stride, rows, packed, n, blocks, out);
        case GgmlType::IQ2_XS:  return dot_wide<74, blk_iq2_xs<0>>(weights, stride, rows, packed, n, blocks, out);
        case GgmlType::Q2_K:    return dot_wide<84, blk_q2_k<0>>(weights, stride, rows, packed, n, blocks, out);
        default: break;
    }
#endif
    std::vector<BlockQ8K> input(n_elems / 256);
    for (int t = 0; t < n; ++t) {
        for (size_t b = 0; b < input.size(); ++b) input[b] = packed[b * n + t];
        for (int r = 0; r < rows; ++r)
            out[r * n + t] = vec_dot_q8k_avx512(type, weights + r * stride, input.data(), n_elems);
    }
}

void vec_dot4_q8k_avx512(GgmlType type, const uint8_t* rows_base, size_t row_bytes,
                         const BlockQ8K* x_q8, size_t n_elems, float out4[4]) {
    out4[0] = vec_dot_q8k_avx512(type, rows_base + 0 * row_bytes, x_q8, n_elems);
    out4[1] = vec_dot_q8k_avx512(type, rows_base + 1 * row_bytes, x_q8, n_elems);
    out4[2] = vec_dot_q8k_avx512(type, rows_base + 2 * row_bytes, x_q8, n_elems);
    out4[3] = vec_dot_q8k_avx512(type, rows_base + 3 * row_bytes, x_q8, n_elems);
}

namespace {
bool supports_six_avx512(GgmlType type) {
    switch (type) {
        case GgmlType::IQ2_XXS: case GgmlType::IQ2_XS: case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS: case GgmlType::IQ1_S:  case GgmlType::Q2_K: return true;
        default: return false;
    }
}
#if DSV41_HAS_AVX512_IMPL
constexpr CpuExpertKernels kAvx512{"avx512-vbmi-vnni", CpuExpertIsa::Avx512, quant_q8k_avx512,
                                   vec_gemv_q8k_rows_avx512, vec_dot_multi_q8k_avx512, vec_dot_prefill_q8k_avx512,
                                   supports_six_avx512};
#endif
} // namespace

const CpuExpertKernels* cpu_expert_kernels_avx512() {
#if DSV41_HAS_AVX512_IMPL
    return &kAvx512;
#else
    return nullptr;
#endif
}

} // namespace dsv41
