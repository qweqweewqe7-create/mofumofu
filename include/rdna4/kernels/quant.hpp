// GGUF block layouts, FP16 conversion and a reference dequantizer. Host only: no HIP dependency.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace rdna4::kernels {

// GGML type ids (ggml.h). Only the formats the shared kernels understand are listed.
enum class QType : std::uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8,
    Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_XS = 23, BF16 = 30,
    // Read as slices only (slices.hpp). decode_row in gguf_rows.hpp decodes them on the CPU, dequantize_row below does not.
    Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q2_K = 10, Q3_K = 11, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21,
    IQ2_S = 22, IQ1_M = 29, MXFP4 = 39, Q2_0 = 42,
};
constexpr bool slices_only(QType t) noexcept {
    switch (t) {
    case QType::F32: case QType::F16: case QType::BF16: case QType::Q4_0: case QType::Q8_0:
    case QType::Q4_K: case QType::Q5_K: case QType::Q6_K: case QType::IQ4_XS: return false;
    default: return true;
    }
}

inline constexpr int kQK8 = 32;    // Q4_0 / Q8_0 block
inline constexpr int kQKK = 256;   // K-quant / IQ4_XS super-block

struct BlockQ4_0 { std::uint16_t d; std::uint8_t qs[16]; };
struct BlockQ8_0 { std::uint16_t d; std::int8_t qs[32]; };
struct BlockQ4_K { std::uint16_t d, dmin; std::uint8_t scales[12]; std::uint8_t qs[128]; };
struct BlockQ5_K { std::uint16_t d, dmin; std::uint8_t scales[12]; std::uint8_t qh[32]; std::uint8_t qs[128]; };
struct BlockQ6_K { std::uint8_t ql[128]; std::uint8_t qh[64]; std::int8_t scales[16]; std::uint16_t d; };
struct BlockIQ4_XS { std::uint16_t d; std::uint16_t scales_h; std::uint8_t scales_l[4]; std::uint8_t qs[128]; };

static_assert(sizeof(BlockQ4_0) == 18);
static_assert(sizeof(BlockQ8_0) == 34);
static_assert(sizeof(BlockQ4_K) == 144 && offsetof(BlockQ4_K, scales) == 4 && offsetof(BlockQ4_K, qs) == 16);
static_assert(sizeof(BlockQ5_K) == 176 && offsetof(BlockQ5_K, qh) == 16 && offsetof(BlockQ5_K, qs) == 48);
static_assert(sizeof(BlockQ6_K) == 210 && offsetof(BlockQ6_K, qh) == 128 && offsetof(BlockQ6_K, scales) == 192 &&
              offsetof(BlockQ6_K, d) == 208);
static_assert(sizeof(BlockIQ4_XS) == 136 && offsetof(BlockIQ4_XS, scales_l) == 4 && offsetof(BlockIQ4_XS, qs) == 8);

constexpr int block_elems(QType t) noexcept {
    switch (t) {
    case QType::F32: case QType::F16: case QType::BF16: return 1;
    case QType::Q4_0: case QType::Q8_0: return kQK8;
    case QType::Q4_K: case QType::Q5_K: case QType::Q6_K: case QType::IQ4_XS: return kQKK;
    case QType::Q4_1: return 32;
    case QType::Q5_0: return 32;
    case QType::Q5_1: return 32;
    case QType::Q2_K: return 256;
    case QType::Q3_K: return 256;
    case QType::IQ2_XXS: return 256;
    case QType::IQ2_XS: return 256;
    case QType::IQ3_XXS: return 256;
    case QType::IQ1_S: return 256;
    case QType::IQ4_NL: return 32;
    case QType::IQ3_S: return 256;
    case QType::IQ2_S: return 256;
    case QType::IQ1_M: return 256;
    case QType::MXFP4: return 32;
    case QType::Q2_0: return 64;
    }
    return 0;
}
constexpr std::size_t block_bytes(QType t) noexcept {
    switch (t) {
    case QType::F32: return 4;
    case QType::F16: case QType::BF16: return 2;
    case QType::Q4_0: return sizeof(BlockQ4_0);
    case QType::Q8_0: return sizeof(BlockQ8_0);
    case QType::Q4_K: return sizeof(BlockQ4_K);
    case QType::Q5_K: return sizeof(BlockQ5_K);
    case QType::Q6_K: return sizeof(BlockQ6_K);
    case QType::IQ4_XS: return sizeof(BlockIQ4_XS);
    case QType::Q4_1: return 20;
    case QType::Q5_0: return 22;
    case QType::Q5_1: return 24;
    case QType::Q2_K: return 84;
    case QType::Q3_K: return 110;
    case QType::IQ2_XXS: return 66;
    case QType::IQ2_XS: return 74;
    case QType::IQ3_XXS: return 98;
    case QType::IQ1_S: return 50;
    case QType::IQ4_NL: return 18;
    case QType::IQ3_S: return 110;
    case QType::IQ2_S: return 82;
    case QType::IQ1_M: return 56;
    case QType::MXFP4: return 17;
    case QType::Q2_0: return 18;
    }
    return 0;
}
// Bytes of one row of k elements; 0 when k is not a whole number of blocks.
constexpr std::size_t row_bytes(QType t, std::int64_t k) noexcept {
    const int be = block_elems(t);
    if (be <= 0 || k <= 0 || k % be != 0) return 0;
    return static_cast<std::size_t>(k / be) * block_bytes(t);
}
constexpr const char* qtype_name(QType t) noexcept {
    switch (t) {
    case QType::F32: return "F32";
    case QType::F16: return "F16";
    case QType::Q4_0: return "Q4_0";
    case QType::Q8_0: return "Q8_0";
    case QType::Q4_K: return "Q4_K";
    case QType::Q5_K: return "Q5_K";
    case QType::Q6_K: return "Q6_K";
    case QType::IQ4_XS: return "IQ4_XS";
    case QType::BF16: return "BF16";
    case QType::Q4_1: return "Q4_1";
    case QType::Q5_0: return "Q5_0";
    case QType::Q5_1: return "Q5_1";
    case QType::Q2_K: return "Q2_K";
    case QType::Q3_K: return "Q3_K";
    case QType::IQ2_XXS: return "IQ2_XXS";
    case QType::IQ2_XS: return "IQ2_XS";
    case QType::IQ3_XXS: return "IQ3_XXS";
    case QType::IQ1_S: return "IQ1_S";
    case QType::IQ4_NL: return "IQ4_NL";
    case QType::IQ3_S: return "IQ3_S";
    case QType::IQ2_S: return "IQ2_S";
    case QType::IQ1_M: return "IQ1_M";
    case QType::MXFP4: return "MXFP4";
    case QType::Q2_0: return "Q2_0";
    }
    return "?";
}

// ---- FP16 (IEEE binary16) ----------------------------------------------------------------------
inline float fp16_to_fp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t man = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {   // subnormal: normalize
            int e = -1;
            do { ++e; man <<= 1; } while ((man & 0x400u) == 0);
            bits = sign | (static_cast<std::uint32_t>(127 - 15 - e) << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}
// Round-to-nearest-even, overflow to Inf, NaN kept quiet (the conversion the GPU's v_cvt_f16_f32 does).
inline std::uint16_t fp32_to_fp16(float f) noexcept {
    std::uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t ax = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return static_cast<std::uint16_t>(sign | 0x7C00u | (ax > 0x7F800000u ? 0x200u : 0u));
    if (ax >= 0x477FF000u) return static_cast<std::uint16_t>(sign | 0x7C00u);   // rounds to >= 65520 -> Inf
    if (ax < 0x38800000u) {   // |f| < 2^-14: subnormal (or rounds up to the smallest normal, 0x400)
        // |f| * 2^24 is exact (power-of-two scale); nearbyint rounds half to even in the default mode.
        const float s = std::fabs(f) * 16777216.0f;
        return static_cast<std::uint16_t>(sign | static_cast<std::uint32_t>(std::nearbyint(s)));
    }
    std::uint32_t h = ((ax >> 13) - (112u << 10));
    const std::uint32_t rem = ax & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<std::uint16_t>(sign | h);
}

// ---- CPU dequantization (test oracle; GGML reference semantics) ------------------------------------
inline void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<std::uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
inline constexpr std::int8_t kIq4nlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                 1,    13,   25,  38,  53,  69,  89,  113};

// Dequantize one row of k elements of type t into y (double precision outputs for the oracle).
inline bool dequantize_row(QType t, const void* src, double* y, std::int64_t k) noexcept {
    if (row_bytes(t, k) == 0) return false;
    const auto* p = static_cast<const std::uint8_t*>(src);
    switch (t) {
    case QType::F32:
        for (std::int64_t i = 0; i < k; ++i) {
            float f;
            std::memcpy(&f, p + 4 * i, sizeof f);
            y[i] = f;
        }
        return true;
    case QType::F16:
        for (std::int64_t i = 0; i < k; ++i) y[i] = fp16_to_fp32(std::uint16_t(p[2 * i] | p[2 * i + 1] << 8));
        return true;
    case QType::Q4_0:
        for (std::int64_t b = 0; b < k / 32; ++b) {
            const auto& blk = reinterpret_cast<const BlockQ4_0*>(p)[b];
            const double d = fp16_to_fp32(blk.d);
            for (int j = 0; j < 16; ++j) {
                y[b * 32 + j] = d * ((blk.qs[j] & 0xF) - 8);
                y[b * 32 + j + 16] = d * ((blk.qs[j] >> 4) - 8);
            }
        }
        return true;
    case QType::Q8_0:
        for (std::int64_t b = 0; b < k / 32; ++b) {
            const auto& blk = reinterpret_cast<const BlockQ8_0*>(p)[b];
            const double d = fp16_to_fp32(blk.d);
            for (int j = 0; j < 32; ++j) y[b * 32 + j] = d * blk.qs[j];
        }
        return true;
    case QType::Q4_K:
        for (std::int64_t b = 0; b < k / 256; ++b) {
            const auto& blk = reinterpret_cast<const BlockQ4_K*>(p)[b];
            const double d = fp16_to_fp32(blk.d), dmin = fp16_to_fp32(blk.dmin);
            double* yb = y + b * 256;
            const std::uint8_t* q = blk.qs;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                std::uint8_t sc, m;
                get_scale_min_k4(is + 0, blk.scales, sc, m);
                const double d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4(is + 1, blk.scales, sc, m);
                const double d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; ++l) *yb++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) *yb++ = d2 * (q[l] >> 4) - m2;
                q += 32;
                is += 2;
            }
        }
        return true;
    case QType::Q5_K:
        for (std::int64_t b = 0; b < k / 256; ++b) {
            const auto& blk = reinterpret_cast<const BlockQ5_K*>(p)[b];
            const double d = fp16_to_fp32(blk.d), dmin = fp16_to_fp32(blk.dmin);
            double* yb = y + b * 256;
            const std::uint8_t* ql = blk.qs;
            int is = 0;
            std::uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                std::uint8_t sc, m;
                get_scale_min_k4(is + 0, blk.scales, sc, m);
                const double d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4(is + 1, blk.scales, sc, m);
                const double d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; ++l) *yb++ = d1 * ((ql[l] & 0xF) + (blk.qh[l] & u1 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *yb++ = d2 * ((ql[l] >> 4) + (blk.qh[l] & u2 ? 16 : 0)) - m2;
                ql += 32;
                is += 2;
                u1 = static_cast<std::uint8_t>(u1 << 2);
                u2 = static_cast<std::uint8_t>(u2 << 2);
            }
        }
        return true;
    case QType::Q6_K: // In each half of 128, runs of 32 take the low and high nibbles of two byte rows in turn.
        for (std::int64_t at = 0; at < k; ++at) {
            const auto& blk = reinterpret_cast<const BlockQ6_K*>(p)[at / 256];
            const int half = at / 128 % 2, run = at / 32 % 4, i = at % 32;
            const int low = blk.ql[half * 64 + run % 2 * 32 + i] >> run / 2 * 4 & 15, high = blk.qh[half * 32 + i] >> run * 2 & 3;
            y[at] = double(fp16_to_fp32(blk.d)) * blk.scales[at / 16 % 16] * (high * 16 + low - 32);
        }
        return true;
    case QType::IQ4_XS:
        for (std::int64_t b = 0; b < k / 256; ++b) {
            const auto& blk = reinterpret_cast<const BlockIQ4_XS*>(p)[b];
            const double d = fp16_to_fp32(blk.d);
            double* yb = y + b * 256;
            const std::uint8_t* qs = blk.qs;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk.scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((blk.scales_h >> 2 * ib) & 3) << 4);
                const double dl = d * (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    yb[j] = dl * kIq4nlValues[qs[j] & 0xF];
                    yb[j + 16] = dl * kIq4nlValues[qs[j] >> 4];
                }
                yb += 32;
                qs += 16;
            }
        }
        return true;
    case QType::BF16:
        for (std::int64_t i = 0; i < k; ++i) {
            const std::uint32_t bits = std::uint32_t(p[2 * i] | p[2 * i + 1] << 8) << 16;
            float f;
            std::memcpy(&f, &bits, sizeof f);
            y[i] = f;
        }
        return true;
    default:
        return false;
    }
}

}  // namespace rdna4::kernels
