// CPU expert kernels for 256-bit vectors. This file is compiled for AVX2 and, through cpu_experts_avxvnni.cpp, for
// AVX2 + AVX-VNNI; its code may run only after cpu_expert_isa_supported() allowed that ISA, so nothing here has a
// runtime initializer.
//
// All six formats store 256 weights that come down to
//     weight = gain * scale * magnitude * sign  +  offset_gain * offset
// with one scale and offset per 16 weights. A row brings each part of 32 weights into that form once and multiplies it
// with every token. The offsets meet the sums of 16 values that the activation block carries.
#include "cpu_experts_isa.hpp"
#include "ggml_iq_tables.hpp"

#if defined(__AVX2__)
#include <immintrin.h>

#include <cstring>
#include <utility>

namespace dsv41 {
namespace {

using V = __m256i;
constexpr int kParts = 8; // 32 weights each
constexpr int kTokens = 8; // Tokens a pass serves.
constexpr int kAhead = 1024; // Prefetch distance in bytes.

template <typename T>
T get(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
float half(const uint8_t* p) { return _cvtsh_ss(get<uint16_t>(p)); }

float total(__m256 v) {
    alignas(32) float f[8];
    _mm256_store_ps(f, v);
    return ((f[0] + f[4]) + (f[1] + f[5])) + ((f[2] + f[6]) + (f[3] + f[7]));
}

V add_products(V sum, V a, V b) { // sum + pairs of int16 products
#if defined(__AVXVNNI__)
    return _mm256_dpwssd_avx_epi32(sum, a, b);
#else
    return _mm256_add_epi32(sum, _mm256_madd_epi16(a, b));
#endif
}

// Unrolled, the parts of a single token run in parallel; with several tokens they would not fit the registers.
template <bool Unrolled, typename Body>
__attribute__((always_inline)) inline void each_part(Body body) {
    if constexpr (Unrolled) {
        [&]<int... P>(std::integer_sequence<int, P...>) __attribute__((always_inline)) { (body(P), ...); }
        (std::make_integer_sequence<int, kParts>{});
    } else {
        for (int p = 0; p < kParts; ++p) body(p);
    }
}

// Formats hand their parts to a visitor: visit(part, magnitude, sign, scale) with uint8 magnitudes, int8 signs that go
// onto the activation (zero drops it) and int16 scales. They return what applies to the whole superblock.
struct Whole {
    float gain, offset_gain{};
    V offset{}; // int16, one per 16 weights
};

// Four table entries of eight weights each.
template <typename At>
V eights(const uint64_t* table, At at) {
    return _mm256_setr_epi64x(int64_t(table[at(0)]), int64_t(table[at(1)]), int64_t(table[at(2)]), int64_t(table[at(3)]));
}

// Seven sign bits describe eight weights: the number of negative ones is even. Entry i holds the eight signs as bytes.
struct SignTable {
    uint64_t v[128]{};
    constexpr SignTable() {
        for (unsigned i = 0; i < 128; ++i) {
            unsigned odd = 0;
            for (unsigned k = 0; k < 8; ++k) {
                const unsigned negative = k < 7 ? i >> k & 1 : odd;
                odd ^= negative;
                v[i] |= uint64_t(negative ? 0xFF : 1) << 8 * k;
            }
        }
    }
};
constexpr SignTable kSigns;
V signs_7x4(uint32_t w) { // Four 7-bit fields from bit 0
    return eights(kSigns.v, [w](int i) { return w >> 7 * i & 127; });
}
V signs_32(uint32_t w) { // One bit a weight
    const V bit = _mm256_set1_epi64x(int64_t(0x8040201008040201u));
    const V own_byte = _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303);
    const V negative = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(int(w)), own_byte), bit), bit);
    return _mm256_or_si256(negative, _mm256_set1_epi8(1));
}

V scale_pair(int first, int second) { // For weights 0-15 and 16-31
    return _mm256_set_m128i(_mm_set1_epi16(short(second)), _mm_set1_epi16(short(first)));
}
V scale_nibbles(uint8_t v) { return scale_pair((v & 15) * 2 + 1, (v >> 4) * 2 + 1); }

// Part: four grid bytes, then a word with four 7-bit sign fields and a 4-bit scale.
struct Iq2Xxs {
    static constexpr int kBytes = 66;
    static constexpr bool kOffset = false;
    template <bool Unrolled, typename Visit>
    __attribute__((always_inline)) static Whole expand(const uint8_t* b, Visit visit) {
        each_part<Unrolled>([&](int p) __attribute__((always_inline)) {
            const auto* at = b + 2 + 8 * p;
            const auto w = get<uint32_t>(at + 4);
            visit(p, eights(iq_tables::iq2xxs_grid, [at](int i) { return at[i]; }),
                  signs_7x4(w), _mm256_set1_epi16(short((w >> 28) * 2 + 1)));
        });
        return {half(b) * 0.125f};
    }
};

// Part: four words of a 9-bit grid index and a 7-bit sign field. Eight bytes with two scales follow the parts.
struct Iq2Xs {
    static constexpr int kBytes = 74;
    static constexpr bool kOffset = false;
    template <bool Unrolled, typename Visit>
    __attribute__((always_inline)) static Whole expand(const uint8_t* b, Visit visit) {
        each_part<Unrolled>([&](int p) __attribute__((always_inline)) {
            const auto w = get<uint64_t>(b + 2 + 8 * p);
            visit(p, eights(iq_tables::iq2xs_grid, [w](int i) { return w >> 16 * i & 511; }),
                  eights(kSigns.v, [w](int i) { return w >> (16 * i + 9) & 127; }), scale_nibbles(b[66 + p]));
        });
        return {half(b) * 0.125f};
    }
};

// 32 grid bytes, 32 sign bytes, eight bytes with the grid indices' high bits, eight with two scales.
struct Iq2S {
    static constexpr int kBytes = 82;
    static constexpr bool kOffset = false;
    template <bool Unrolled, typename Visit>
    __attribute__((always_inline)) static Whole expand(const uint8_t* b, Visit visit) {
        each_part<Unrolled>([&](int p) __attribute__((always_inline)) {
            const auto* at = b + 2 + 4 * p;
            const unsigned high = b[66 + p];
            visit(p, eights(iq_tables::iq2s_grid, [=](int i) { return at[i] | (high >> 2 * i & 3) << 8; }),
                  signs_32(get<uint32_t>(at + 32)), scale_nibbles(b[74 + p]));
        });
        return {half(b) * 0.125f};
    }
};

// 64 grid bytes, each for four weights, then a word a part as in IQ2_XXS.
struct Iq3Xxs {
    static constexpr int kBytes = 98;
    static constexpr bool kOffset = false;
    template <bool Unrolled, typename Visit>
    __attribute__((always_inline)) static Whole expand(const uint8_t* b, Visit visit) {
        each_part<Unrolled>([&](int p) __attribute__((always_inline)) {
            const V index = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 2 + 8 * p)));
            const auto w = get<uint32_t>(b + 66 + 4 * p);
            visit(p, _mm256_i32gather_epi32(reinterpret_cast<const int*>(iq_tables::iq3xxs_grid), index, 4),
                  signs_7x4(w), _mm256_set1_epi16(short((w >> 28) * 2 + 1)));
        });
        return {half(b) * 0.25f};
    }
};

// 32 grid bytes, then a 16-bit word a part: four 3-bit high index parts, a 3-bit scale, and whether every weight is an
// eighth smaller or larger. Grid values are -1, 0 and 1.
struct Iq1S {
    static constexpr int kBytes = 50;
    static constexpr bool kOffset = true;
    template <bool Unrolled, typename Visit>
    __attribute__((always_inline)) static Whole expand(const uint8_t* b, Visit visit) {
        each_part<Unrolled>([&](int p) __attribute__((always_inline)) {
            const auto* at = b + 2 + 4 * p;
            const unsigned w = get<uint16_t>(b + 34 + 2 * p);
            const V grid = eights(iq_tables::iq1s_grid, [=](int i) { return at[i] | (w >> 3 * i & 7) << 8; });
            visit(p, _mm256_abs_epi8(grid), grid, _mm256_set1_epi16(short((w >> 12 & 7) * 2 + 1)));
        });
        const V w = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 34)));
        const V scale = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w, 11), _mm256_set1_epi32(14)), _mm256_set1_epi32(1));
        const V both = _mm256_or_si256(scale, _mm256_slli_epi32(scale, 16)); // A part is two runs of 16 weights.
        const V sign = _mm256_or_si256(_mm256_srai_epi32(_mm256_slli_epi32(w, 16), 31), _mm256_set1_epi16(1));
        return {half(b), half(b) * 0.125f, _mm256_sign_epi16(both, sign)};
    }
};

// Sixteen bytes of a 4-bit scale and a 4-bit minimum, 64 bytes of 2-bit weights, their FP16 scales. In 32 bytes, bits
// 2i and 2i + 1 are weights 32 i to 32 i + 31.
struct Q2K {
    static constexpr int kBytes = 84;
    static constexpr bool kOffset = true;
    template <bool Unrolled, typename Visit>
    __attribute__((always_inline)) static Whole expand(const uint8_t* b, Visit visit) {
        each_part<Unrolled>([&](int p) __attribute__((always_inline)) {
            const V packed = _mm256_loadu_si256(reinterpret_cast<const V*>(b + 16 + 32 * (p / 4)));
            visit(p, _mm256_and_si256(_mm256_srl_epi16(packed, _mm_cvtsi32_si128(2 * (p % 4))), _mm256_set1_epi8(3)),
                  _mm256_set1_epi8(1), scale_pair(b[2 * p] & 15, b[2 * p + 1] & 15));
        });
        const V entries = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b)));
        return {half(b + 80), -half(b + 82), _mm256_srli_epi16(entries, 4)};
    }
};

template <typename Format, int N>
void row_times(const uint8_t* row, size_t blocks, const BlockQ8K* const* x, size_t stride, float* out) {
    __m256 sum[N];
    for (auto& s : sum) s = _mm256_setzero_ps();
    for (size_t b = 0; b < blocks; ++b, row += Format::kBytes) {
        _mm_prefetch(reinterpret_cast<const char*>(row) + kAhead, _MM_HINT_T0);
        V dot[N];
        for (auto& d : dot) d = _mm256_setzero_si256();
        const Whole whole = Format::template expand<N == 1>(row, [&](int p, V magnitude, V sign, V scale) __attribute__((always_inline)) {
            for (int t = 0; t < N; ++t) {
                const V q = _mm256_load_si256(reinterpret_cast<const V*>(x[t][b * stride].qs) + p);
                dot[t] = add_products(dot[t], _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(q, sign)), scale);
            }
        });
        for (int t = 0; t < N; ++t) {
            const auto& in = x[t][b * stride];
            sum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot[t]), _mm256_set1_ps(whole.gain * in.d), sum[t]);
            if constexpr (Format::kOffset) {
                const V sums = _mm256_madd_epi16(whole.offset, _mm256_load_si256(reinterpret_cast<const V*>(in.bsums)));
                sum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), _mm256_set1_ps(whole.offset_gain * in.d), sum[t]);
            }
        }
    }
    for (int t = 0; t < N; ++t) out[t] = total(sum[t]);
}

template <typename Format, int N = kTokens>
void row_times_any(const uint8_t* row, size_t blocks, const BlockQ8K* const* x, size_t stride, int n, float* out) {
    for (; n >= N; n -= N, x += N, out += N) row_times<Format, N>(row, blocks, x, stride, out);
    if constexpr (N > 1) {
        if (n) row_times_any<Format, N - 1>(row, blocks, x, stride, n, out);
    }
}

// Calls f with the format's type; false for a type without a kernel.
template <typename F>
bool with_format(GgmlType type, F&& f) {
    switch (type) {
    case GgmlType::IQ2_XXS: f(Iq2Xxs{}); return true;
    case GgmlType::IQ2_XS: f(Iq2Xs{}); return true;
    case GgmlType::IQ2_S: f(Iq2S{}); return true;
    case GgmlType::IQ3_XXS: f(Iq3Xxs{}); return true;
    case GgmlType::IQ1_S: f(Iq1S{}); return true;
    case GgmlType::Q2_K: f(Q2K{}); return true;
    default: return false;
    }
}

// out[r * n + t] = row r x token t.
void rows_times(GgmlType type, const uint8_t* w, size_t row_bytes, int rows, const BlockQ8K* const* x, size_t stride, int n,
                size_t n_elems, float* out) {
    const bool done = with_format(type, [&]<typename Format>(Format) {
        for (int r = 0; r < rows; ++r) row_times_any<Format>(w + r * row_bytes, n_elems / 256, x, stride, n, out + size_t(r) * n);
    });
    if (done) return;
    for (int r = 0; r < rows; ++r)
        for (int t = 0; t < n; ++t) out[size_t(r) * n + t] = q8k_reference_dot(type, w + r * row_bytes, x[t], stride, n_elems);
}

void gemv_rows(GgmlType type, const uint8_t* w, size_t row_bytes, const BlockQ8K* x, float* out, int rows, size_t n_elems) {
    rows_times(type, w, row_bytes, rows, &x, 1, 1, n_elems, out);
}
void dot_multi(GgmlType type, const uint8_t* row, const BlockQ8K* const* x, int n, size_t n_elems, float* out) {
    rows_times(type, row, 0, 1, x, 1, n, n_elems, out);
}
void dot_prefill(GgmlType type, const uint8_t* w, size_t row_bytes, int rows, const BlockQ8K* packed, int n, size_t n_elems,
                 float* out) {
    const BlockQ8K* x[kMaxPrefillChunk];
    for (int t = 0; t < n; ++t) x[t] = packed + t;
    rows_times(type, w, row_bytes, rows, x, size_t(n), n, n_elems, out);
}

// The same bytes as the scalar reference: scale by 127 / largest magnitude, clamp, round to nearest even.
void quantize(const float* x, BlockQ8K* out, size_t n_elems) {
    const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (const auto* end = x + n_elems / 256 * 256; x < end; x += 256, ++out) {
        __m256 top = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) top = _mm256_max_ps(top, _mm256_and_ps(_mm256_loadu_ps(x + i), magnitude));
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, top);
        float largest = 0.0f;
        for (const float v : lanes) largest = v > largest ? v : largest;
        if (largest == 0.0f) {
            std::memset(out->qs, 0, sizeof(out->qs));
            std::memset(out->bsums, 0, sizeof(out->bsums));
            out->d = 0.0f;
            continue;
        }
        out->d = largest / 127.0f;
        const __m256 scale = _mm256_set1_ps(127.0f / largest), limit = _mm256_set1_ps(127.0f), least = _mm256_set1_ps(-127.0f);
        for (int g = 0; g < 16; ++g) {
            const auto eight = [&](int i) {
                const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + 16 * g + i), scale);
                return _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(v, least), limit));
            };
            const V a = eight(0), b = eight(8);
            const __m128i low = _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
            const __m128i high = _mm_packs_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
            _mm_store_si128(reinterpret_cast<__m128i*>(out->qs + 16 * g), _mm_packs_epi16(low, high));
            alignas(16) int32_t sum[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(sum), _mm_madd_epi16(_mm_add_epi16(low, high), _mm_set1_epi16(1)));
            out->bsums[g] = int16_t(sum[0] + sum[1] + sum[2] + sum[3]);
        }
    }
}

bool supports(GgmlType type) {
    return with_format(type, [](auto) {});
}

#if defined(__AVXVNNI__)
constexpr CpuExpertKernels kKernels{"avx-vnni", CpuExpertIsa::AvxVnni, quantize, gemv_rows, dot_multi, dot_prefill, supports};
#else
constexpr CpuExpertKernels kKernels{"avx2", CpuExpertIsa::Avx2, quantize, gemv_rows, dot_multi, dot_prefill, supports};
#endif

} // namespace

#if defined(__AVXVNNI__)
const CpuExpertKernels* cpu_expert_kernels_avxvnni() { return &kKernels; }
#else
const CpuExpertKernels* cpu_expert_kernels_avx2() { return &kKernels; }
#endif

} // namespace dsv41
#else
#error "cpu_experts_avx2.cpp needs AVX2, FMA and F16C"
#endif
