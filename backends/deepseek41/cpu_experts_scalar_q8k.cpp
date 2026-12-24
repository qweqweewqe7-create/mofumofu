// Baseline translation unit (no ISA flags): CPU feature detection, kernel table selection, and the scalar
// Q8_K reference kernels. The reference follows ggml-cpu's `_generic` dot products (MIT, ggml-cpu/quants.c)
// for the six DeepSeek V4.1 expert formats, on dsv41::BlockQ8K (qs @0, bsums @256, d @288).
#include "cpu_experts_isa.hpp"
#include "ggml_iq_tables.hpp"
#include "quant_types.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define DSV41_CPUID_MSVC 1
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <cpuid.h>
#define DSV41_CPUID_GNU 1
#endif

namespace dsv41 {

namespace {

// ---------------------------------------------------------------------------------------------------------
// CPU features (CPUID + OSXSAVE + XGETBV). Mirrors rdna4::decode_cpu and adds the bits the ISA translation
// units are compiled for (F16C, BMI2, AVX-512 BITALG/VPOPCNTDQ).
struct Regs { uint32_t a = 0, b = 0, c = 0, d = 0; };

Regs cpuid(uint32_t leaf, uint32_t sub) {
    Regs r;
#if defined(DSV41_CPUID_MSVC)
    int v[4] = {};
    __cpuidex(v, static_cast<int>(leaf), static_cast<int>(sub));
    r = {static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]), static_cast<uint32_t>(v[2]),
         static_cast<uint32_t>(v[3])};
#elif defined(DSV41_CPUID_GNU)
    __cpuid_count(leaf, sub, r.a, r.b, r.c, r.d);
#else
    (void)leaf;
    (void)sub;
#endif
    return r;
}

uint64_t xgetbv0() {
#if defined(DSV41_CPUID_MSVC)
    return _xgetbv(0);
#elif defined(DSV41_CPUID_GNU)
    uint32_t lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    return 0;
#endif
}

constexpr bool bit(uint32_t v, int n) { return ((v >> n) & 1u) != 0; }

struct IsaSupport {
    bool avx2 = false, avxvnni = false, avx512 = false;
};

IsaSupport detect() {
    IsaSupport s;
#if defined(DSV41_CPUID_MSVC) || defined(DSV41_CPUID_GNU)
    const uint32_t max_leaf = cpuid(0, 0).a;
    if (max_leaf < 7) return s;
    const Regs l1 = cpuid(1, 0);
    if (!bit(l1.c, 27)) return s;  // OSXSAVE: XCR0 is not readable / not trustworthy without it
    const uint64_t xcr0 = xgetbv0();
    constexpr uint64_t kYmm = 0x6, kZmm = 0xE6;
    const bool os_ymm = (xcr0 & kYmm) == kYmm;
    const bool os_zmm = (xcr0 & kZmm) == kZmm;
    const Regs l7 = cpuid(7, 0);
    const uint32_t l71a = l7.a >= 1 ? cpuid(7, 1).a : 0;
    const bool avx = os_ymm && bit(l1.c, 28);
    const bool fma = bit(l1.c, 12), f16c = bit(l1.c, 29);
    const bool avx2 = bit(l7.b, 5), bmi2 = bit(l7.b, 8);
    s.avx2 = avx && avx2 && fma && f16c && bmi2;
    s.avxvnni = s.avx2 && bit(l71a, 4);
    // cpu_experts_avx512.cpp: -mavx512f/bw/dq/vl/vbmi/vnni/vpopcntdq/bitalg -mf16c.
    s.avx512 = s.avx2 && os_zmm && bit(l7.b, 16) && bit(l7.b, 17) && bit(l7.b, 30) && bit(l7.b, 31) &&
               bit(l7.c, 1) && bit(l7.c, 11) && bit(l7.c, 12) && bit(l7.c, 14);
#endif
    return s;
}

const IsaSupport& support() {
    static const IsaSupport s = detect();
    return s;
}

// ---------------------------------------------------------------------------------------------------------
// Scalar Q8_K reference.
inline uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// ksigns_iq2xs[i]: the 7 index bits plus an even-parity bit 7.
inline uint8_t ksigns(uint32_t i) {
    uint32_t p = i ^ (i >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return static_cast<uint8_t>((i & 127u) | ((p & 1u) << 7));
}
inline int grid_u8(uint64_t g, int j) { return static_cast<int>((g >> (8 * j)) & 0xFFu); }
inline int grid_i8(uint64_t g, int j) { return static_cast<int8_t>((g >> (8 * j)) & 0xFFu); }

void quant_scalar(const float* src, BlockQ8K* dst, size_t n_elems) {
    const size_t nb = n_elems / 256;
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
                // Same as the SIMD forms: one multiply, then maxps(f, -127) / minps(f, 127) (NaN -> -127, +-inf ->
                // +-127; iscale overflows to inf for a subnormal amax), then round to nearest even.
                float f = x[g * 16 + j] * iscale;
                f = f > -127.0f ? f : -127.0f;
                f = f < 127.0f ? f : 127.0f;
                const int v = static_cast<int>(std::nearbyint(f));
                blk.qs[g * 16 + j] = static_cast<int8_t>(v);
                s += v;
            }
            blk.bsums[g] = static_cast<int16_t>(s);
        }
    }
}

int32_t sb_iq2_xxs(const uint8_t* blk, const BlockQ8K& y) {
    const uint8_t* q2 = blk + 2;
    const int8_t* q8 = y.qs;
    int32_t bsum = 0;
    for (int ib = 0; ib < 8; ++ib, q2 += 8) {
        const uint32_t a0 = rd32(q2), a1 = rd32(q2 + 4);
        const int32_t ls = 2 * static_cast<int32_t>(a1 >> 28) + 1;
        int32_t sumi = 0;
        for (int l = 0; l < 4; ++l, q8 += 8) {
            const uint64_t g = iq_tables::iq2xxs_grid[(a0 >> (8 * l)) & 255u];
            const uint8_t s = ksigns((a1 >> (7 * l)) & 127u);
            for (int j = 0; j < 8; ++j) sumi += grid_u8(g, j) * q8[j] * ((s >> j) & 1 ? -1 : 1);
        }
        bsum += sumi * ls;
    }
    return bsum;
}

int32_t sb_iq2_xs(const uint8_t* blk, const BlockQ8K& y) {
    const uint8_t* q2 = blk + 2;
    const uint8_t* sc = blk + 66;
    const int8_t* q8 = y.qs;
    int32_t bsum = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const int32_t ls[2] = {2 * (sc[ib] & 0xF) + 1, 2 * (sc[ib] >> 4) + 1};
        for (int h = 0; h < 2; ++h) {
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l, q8 += 8) {
                const uint16_t v = rd16(q2 + 2 * (4 * ib + 2 * h + l));
                const uint64_t g = iq_tables::iq2xs_grid[v & 511u];
                const uint8_t s = ksigns(v >> 9);
                for (int j = 0; j < 8; ++j) sumi += grid_u8(g, j) * q8[j] * ((s >> j) & 1 ? -1 : 1);
            }
            bsum += sumi * ls[h];
        }
    }
    return bsum;
}

int32_t sb_iq2_s(const uint8_t* blk, const BlockQ8K& y) {
    const uint8_t* qs = blk + 2;
    const uint8_t* signs = blk + 34;
    const uint8_t* qh = blk + 66;
    const uint8_t* scales = blk + 74;
    const int8_t* q8 = y.qs;
    int32_t bsum = 0;
    for (int ib = 0; ib < 8; ++ib, qs += 4, signs += 4) {
        const int32_t ls[2] = {1 + 2 * (scales[ib] & 0xF), 1 + 2 * (scales[ib] >> 4)};
        int32_t sumi[2] = {0, 0};
        for (int l = 0; l < 4; ++l, q8 += 8) {
            const uint32_t idx = qs[l] | ((static_cast<uint32_t>(qh[ib]) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = iq_tables::iq2s_grid[idx];
            for (int j = 0; j < 8; ++j) sumi[l >> 1] += q8[j] * grid_u8(g, j) * ((signs[l] >> j) & 1 ? -1 : 1);
        }
        bsum += ls[0] * sumi[0] + ls[1] * sumi[1];
    }
    return bsum;
}

int32_t sb_iq3_xxs(const uint8_t* blk, const BlockQ8K& y) {
    const uint8_t* q3 = blk + 2;
    const uint8_t* gas = blk + 2 + 64;
    const int8_t* q8 = y.qs;
    int32_t bsum = 0;
    for (int ib = 0; ib < 8; ++ib, q3 += 8, gas += 4) {
        const uint32_t aux = rd32(gas);
        const int32_t ls = 2 * static_cast<int32_t>(aux >> 28) + 1;
        int32_t sumi = 0;
        for (int l = 0; l < 4; ++l, q8 += 8) {
            const uint32_t g1 = iq_tables::iq3xxs_grid[q3[2 * l]], g2 = iq_tables::iq3xxs_grid[q3[2 * l + 1]];
            const uint8_t s = ksigns((aux >> (7 * l)) & 127u);
            for (int j = 0; j < 4; ++j) {
                sumi += static_cast<int>((g1 >> (8 * j)) & 0xFFu) * q8[j] * ((s >> j) & 1 ? -1 : 1);
                sumi += static_cast<int>((g2 >> (8 * j)) & 0xFFu) * q8[j + 4] * ((s >> (j + 4)) & 1 ? -1 : 1);
            }
        }
        bsum += sumi * ls;
    }
    return bsum;
}

void sb_iq1_s(const uint8_t* blk, const BlockQ8K& y, int32_t out[2]) {
    const uint8_t* qs = blk + 2;
    const uint8_t* qh8 = blk + 34;
    const int8_t* q8 = y.qs;
    int32_t sumi = 0, sumi1 = 0;
    for (int ib = 0; ib < 8; ++ib, qs += 4) {
        const uint16_t qh = rd16(qh8 + 2 * ib);
        const int32_t ls = 2 * ((qh >> 12) & 7) + 1;
        const int32_t delta = (qh & 0x8000) ? -1 : 1;
        int32_t lsum = 0;
        for (int l = 0; l < 4; ++l, q8 += 8) {
            const uint64_t g = iq_tables::iq1s_grid[qs[l] | (((qh >> (3 * l)) & 7u) << 8)];
            for (int j = 0; j < 8; ++j) lsum += q8[j] * grid_i8(g, j);
        }
        sumi += ls * lsum;
        sumi1 += ls * delta * (static_cast<int32_t>(y.bsums[2 * ib]) + y.bsums[2 * ib + 1]);
    }
    out[0] = sumi;
    out[1] = sumi1;
}

void sb_q2_k(const uint8_t* blk, const BlockQ8K& y, int32_t out[2]) {
    const uint8_t* sc = blk;
    const uint8_t* q2 = blk + 16;
    const int8_t* q8 = y.qs;
    int32_t summs = 0;
    for (int j = 0; j < 16; ++j) summs += y.bsums[j] * (sc[j] >> 4);
    int32_t isum = 0;
    int is = 0;
    for (int k = 0; k < 2; ++k, q2 += 32) {
        for (int shift = 0; shift < 8; shift += 2) {
            for (int half = 0; half < 2; ++half, q8 += 16) {
                const int32_t d = sc[is++] & 0xF;
                int32_t isuml = 0;
                for (int l = 0; l < 16; ++l) isuml += q8[l] * ((q2[16 * half + l] >> shift) & 3);
                isum += d * isuml;
            }
        }
    }
    out[0] = isum;
    out[1] = summs;
}

inline float h2f(const uint8_t* p) { return fp16_to_f32(rd16(p)); }

// One superblock's float contribution (see q8k_superblock_ints for the formulas).
template <GgmlType T>
inline float sb_value(const uint8_t* blk, const BlockQ8K& y) {
    if constexpr (T == GgmlType::IQ2_XXS) return h2f(blk) * y.d * 0.125f * static_cast<float>(sb_iq2_xxs(blk, y));
    else if constexpr (T == GgmlType::IQ2_XS) return h2f(blk) * y.d * 0.125f * static_cast<float>(sb_iq2_xs(blk, y));
    else if constexpr (T == GgmlType::IQ2_S) return h2f(blk) * y.d * 0.125f * static_cast<float>(sb_iq2_s(blk, y));
    else if constexpr (T == GgmlType::IQ3_XXS) return h2f(blk) * y.d * 0.25f * static_cast<float>(sb_iq3_xxs(blk, y));
    else if constexpr (T == GgmlType::IQ1_S) {
        int32_t s[2];
        sb_iq1_s(blk, y, s);
        return h2f(blk) * y.d * (static_cast<float>(s[0]) + 0.125f * static_cast<float>(s[1]));
    } else {
        int32_t s[2];
        sb_q2_k(blk, y, s);
        return h2f(blk + 80) * y.d * static_cast<float>(s[0]) - h2f(blk + 82) * y.d * static_cast<float>(s[1]);
    }
}

template <GgmlType T, int BS>
float row_dot(const uint8_t* row, const BlockQ8K* x, size_t stride, size_t nb) {
    float acc = 0.0f;
    for (size_t b = 0; b < nb; ++b) acc += sb_value<T>(row + b * BS, x[b * stride]);
    return acc;
}

} // namespace

float q8k_reference_dot(GgmlType type, const uint8_t* row, const BlockQ8K* x, size_t stride, size_t n_elems) {
    const size_t nb = n_elems / 256;
    switch (type) {
        case GgmlType::IQ2_XXS: return row_dot<GgmlType::IQ2_XXS, 66>(row, x, stride, nb);
        case GgmlType::IQ2_XS:  return row_dot<GgmlType::IQ2_XS, 74>(row, x, stride, nb);
        case GgmlType::IQ2_S:   return row_dot<GgmlType::IQ2_S, 82>(row, x, stride, nb);
        case GgmlType::IQ3_XXS: return row_dot<GgmlType::IQ3_XXS, 98>(row, x, stride, nb);
        case GgmlType::IQ1_S:   return row_dot<GgmlType::IQ1_S, 50>(row, x, stride, nb);
        case GgmlType::Q2_K:    return row_dot<GgmlType::Q2_K, 84>(row, x, stride, nb);
        default: break;
    }
    // Other formats: dequantize the activation and use the FP32 reference dot.
    std::vector<float> xf(n_elems);
    for (size_t b = 0; b < n_elems / 256; ++b)
        for (int i = 0; i < 256; ++i) xf[b * 256 + i] = x[b * stride].d * static_cast<float>(x[b * stride].qs[i]);
    return vec_dot_ref(type, row, xf.data(), n_elems);
}

namespace {

bool supports_six(GgmlType type) {
    switch (type) {
        case GgmlType::IQ2_XXS: case GgmlType::IQ2_XS: case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS: case GgmlType::IQ1_S:  case GgmlType::Q2_K: return true;
        default: return false;
    }
}

void gemv_scalar(GgmlType type, const uint8_t* w, size_t row_bytes, const BlockQ8K* x, float* out, int n_rows,
                 size_t n_elems) {
    for (int r = 0; r < n_rows; ++r) out[r] = q8k_reference_dot(type, w + static_cast<size_t>(r) * row_bytes, x, 1, n_elems);
}

void multi_scalar(GgmlType type, const uint8_t* row, const BlockQ8K* const* inputs, int n, size_t n_elems, float* out) {
    for (int t = 0; t < n; ++t) out[t] = q8k_reference_dot(type, row, inputs[t], 1, n_elems);
}

void prefill_scalar(GgmlType type, const uint8_t* weights, size_t stride, int rows, const BlockQ8K* packed, int n,
                    size_t n_elems, float* out) {
    for (int r = 0; r < rows; ++r)
        for (int t = 0; t < n; ++t)
            out[r * n + t] = q8k_reference_dot(type, weights + static_cast<size_t>(r) * stride, packed + t,
                                         static_cast<size_t>(n), n_elems);
}

const CpuExpertKernels kScalar{"scalar-q8k", CpuExpertIsa::Scalar, quant_scalar, gemv_scalar, multi_scalar,
                               prefill_scalar, supports_six};

bool ieq(std::string_view a, std::string_view b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
               return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
           });
}

} // namespace

const CpuExpertKernels& cpu_expert_kernels_scalar() { return kScalar; }

const CpuExpertKernels* cpu_expert_kernels(CpuExpertIsa isa) {
    switch (isa) {
        case CpuExpertIsa::Scalar:  return &kScalar;
        case CpuExpertIsa::Avx2:    return cpu_expert_kernels_avx2();
        case CpuExpertIsa::AvxVnni: return cpu_expert_kernels_avxvnni();
        case CpuExpertIsa::Avx512:  return cpu_expert_kernels_avx512();
        default: return nullptr;
    }
}

bool cpu_expert_isa_supported(CpuExpertIsa isa) {
    const auto& s = support();
    switch (isa) {
        case CpuExpertIsa::Auto:
        case CpuExpertIsa::Scalar:  return true;
        case CpuExpertIsa::Avx2:    return s.avx2 && cpu_expert_kernels_avx2();
        case CpuExpertIsa::AvxVnni: return s.avxvnni && cpu_expert_kernels_avxvnni();
        case CpuExpertIsa::Avx512:  return s.avx512 && cpu_expert_kernels_avx512();
    }
    return false;
}

CpuExpertIsa cpu_expert_isa_best() {
    for (CpuExpertIsa isa : {CpuExpertIsa::Avx512, CpuExpertIsa::AvxVnni, CpuExpertIsa::Avx2})
        if (cpu_expert_isa_supported(isa)) return isa;
    return CpuExpertIsa::Scalar;
}

const char* cpu_expert_isa_name(CpuExpertIsa isa) {
    switch (isa) {
        case CpuExpertIsa::Auto:    return "auto";
        case CpuExpertIsa::Scalar:  return "scalar";
        case CpuExpertIsa::Avx2:    return "avx2";
        case CpuExpertIsa::AvxVnni: return "avxvnni";
        case CpuExpertIsa::Avx512:  return "avx512";
    }
    return "?";
}

bool parse_cpu_expert_isa(std::string_view text, CpuExpertIsa& out) {
    if (ieq(text, "auto")) out = CpuExpertIsa::Auto;
    else if (ieq(text, "scalar")) out = CpuExpertIsa::Scalar;
    else if (ieq(text, "avx2")) out = CpuExpertIsa::Avx2;
    else if (ieq(text, "avxvnni") || ieq(text, "avx-vnni")) out = CpuExpertIsa::AvxVnni;
    else if (ieq(text, "avx512") || ieq(text, "avx-512")) out = CpuExpertIsa::Avx512;
    else return false;
    return true;
}

const CpuExpertKernels& select_cpu_expert_kernels(CpuExpertIsa requested, std::string* note) {
    std::string msg;
    if (const char* env = std::getenv("MOFU_CPU_ISA"); env && *env) {
        CpuExpertIsa forced{};
        if (parse_cpu_expert_isa(env, forced)) {
            if (forced != requested) msg = std::string("MOFU_CPU_ISA=") + env + " overrides " + cpu_expert_isa_name(requested);
            requested = forced;
        } else {
            msg = std::string("ignoring invalid MOFU_CPU_ISA=") + env;
        }
    }
    CpuExpertIsa isa = requested == CpuExpertIsa::Auto ? cpu_expert_isa_best() : requested;
    if (!cpu_expert_isa_supported(isa)) {
        // Never above the request: AVX-512 -> AVX-VNNI -> AVX2 -> scalar.
        static constexpr CpuExpertIsa order[] = {CpuExpertIsa::Avx512, CpuExpertIsa::AvxVnni, CpuExpertIsa::Avx2,
                                                 CpuExpertIsa::Scalar};
        const CpuExpertIsa wanted = isa;
        bool below = false;
        for (CpuExpertIsa c : order) {
            if (c == wanted) below = true;
            if (below && cpu_expert_isa_supported(c)) { isa = c; break; }
        }
        if (!msg.empty()) msg += "; ";
        msg += std::string(cpu_expert_isa_name(wanted)) + " not supported by this CPU/OS, using " + cpu_expert_isa_name(isa);
    }
    if (note) *note = msg;
    const CpuExpertKernels* k = cpu_expert_kernels(isa);
    return k ? *k : kScalar;
}

bool avx512_experts_available() { return cpu_expert_isa_supported(CpuExpertIsa::Avx512); }

void quantize_row_q8_k(const float* src, BlockQ8K* dst, size_t n_elems) {
    // Every table quantizes to the same bytes; use the fastest one this CPU runs.
    static const CpuExpertKernels* const k = cpu_expert_kernels(cpu_expert_isa_best());
    k->quant_q8k(src, dst, n_elems);
}

bool q8k_superblock_ints(GgmlType type, const uint8_t* block, const BlockQ8K& x, int32_t out[2]) {
    out[0] = out[1] = 0;
    switch (type) {
        case GgmlType::IQ2_XXS: out[0] = sb_iq2_xxs(block, x); return true;
        case GgmlType::IQ2_XS:  out[0] = sb_iq2_xs(block, x); return true;
        case GgmlType::IQ2_S:   out[0] = sb_iq2_s(block, x); return true;
        case GgmlType::IQ3_XXS: out[0] = sb_iq3_xxs(block, x); return true;
        case GgmlType::IQ1_S:   sb_iq1_s(block, x, out); return true;
        case GgmlType::Q2_K:    sb_q2_k(block, x, out); return true;
        default: return false;
    }
}

} // namespace dsv41
