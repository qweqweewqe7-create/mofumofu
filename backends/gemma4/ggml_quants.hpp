#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__) || defined(__HIP__)
#  include <hip/hip_fp16.h>
#  define G4_HD __host__ __device__ inline __attribute__((always_inline))
#else
#  define G4_HD inline
#endif

namespace g4 {

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    IQ1_M   = 29,
    BF16    = 30,
    MXFP4   = 39,
    Q2_0    = 42,
};

inline const char * ggml_type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32:  return "F32";
        case GGMLType::F16:  return "F16";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q4_1: return "Q4_1";
        case GGMLType::Q5_0: return "Q5_0";
        case GGMLType::Q5_1: return "Q5_1";
        case GGMLType::Q8_0: return "Q8_0";
        case GGMLType::Q4_K: return "Q4_K";
        case GGMLType::Q5_K: return "Q5_K";
        case GGMLType::Q6_K: return "Q6_K";
        case GGMLType::Q2_K: return "Q2_K";
        case GGMLType::Q3_K: return "Q3_K";
        case GGMLType::IQ2_XXS: return "IQ2_XXS";
        case GGMLType::IQ2_XS: return "IQ2_XS";
        case GGMLType::IQ3_XXS: return "IQ3_XXS";
        case GGMLType::IQ1_S: return "IQ1_S";
        case GGMLType::IQ4_NL: return "IQ4_NL";
        case GGMLType::IQ3_S: return "IQ3_S";
        case GGMLType::IQ2_S: return "IQ2_S";
        case GGMLType::IQ4_XS: return "IQ4_XS";
        case GGMLType::IQ1_M: return "IQ1_M";
        case GGMLType::BF16: return "BF16";
        case GGMLType::MXFP4: return "MXFP4";
        case GGMLType::Q2_0: return "Q2_0";
        default:             return "UNKNOWN";
    }
}

G4_HD uint32_t ggml_block_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:
        case GGMLType::F16:
        case GGMLType::BF16: return 1;
        case GGMLType::Q4_0:
        case GGMLType::Q4_1:
        case GGMLType::Q5_0:
        case GGMLType::Q5_1:
        case GGMLType::IQ4_NL:
        case GGMLType::MXFP4:
        case GGMLType::Q8_0: return 32;
        case GGMLType::Q2_0: return 64;
        case GGMLType::Q2_K:
        case GGMLType::Q3_K:
        case GGMLType::IQ2_XXS:
        case GGMLType::IQ2_XS:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ1_S:
        case GGMLType::IQ3_S:
        case GGMLType::IQ2_S:
        case GGMLType::IQ4_XS:
        case GGMLType::IQ1_M:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K: return 256;
        default:             return 0;
    }
}

G4_HD uint32_t ggml_type_bytes(GGMLType t) {
    switch (t) {
        case GGMLType::F32:  return 4;
        case GGMLType::F16:  return 2;
        case GGMLType::BF16: return 2;
        case GGMLType::Q4_0: return 18;  // 2 + 16
        case GGMLType::Q4_1: return 20;  // 2 + 2 + 16
        case GGMLType::Q5_0: return 22;  // 2 + 4 + 16
        case GGMLType::Q5_1: return 24;  // 2 + 2 + 4 + 16
        case GGMLType::Q8_0: return 34;  // 2 + 32
        case GGMLType::Q4_K: return 144; // 2 + 2 + 12 + 128
        case GGMLType::Q5_K: return 176; // 2 + 2 + 12 + 32 + 128
        case GGMLType::Q6_K: return 210; // 128 + 64 + 16 + 2
        case GGMLType::Q2_K: return 84;
        case GGMLType::Q3_K: return 110;
        case GGMLType::IQ2_XXS: return 66;
        case GGMLType::IQ2_XS: return 74;
        case GGMLType::IQ3_XXS: return 98;
        case GGMLType::IQ1_S: return 50;
        case GGMLType::IQ4_NL: return 18;
        case GGMLType::IQ3_S: return 110;
        case GGMLType::IQ2_S: return 82;
        case GGMLType::IQ4_XS: return 136;
        case GGMLType::IQ1_M: return 56;
        case GGMLType::MXFP4: return 17;
        case GGMLType::Q2_0: return 18;
        default:             return 0;
    }
}

inline size_t ggml_row_bytes(GGMLType t, int64_t ne0) {
    const uint32_t bs = ggml_block_size(t);
    const uint32_t tb = ggml_type_bytes(t);
    return (bs > 0) ? (size_t(ne0 / bs) * size_t(tb)) : 0;
}

G4_HD float g4_u32_as_f32(uint32_t bits) {
    union { uint32_t u; float f; } cvt;
    cvt.u = bits;
    return cvt.f;
}

G4_HD uint32_t g4_f32_as_u32(float f) {
    union { uint32_t u; float f; } cvt;
    cvt.f = f;
    return cvt.u;
}

// Exact IEEE-754 FP16 <-> FP32 conversion (1-cycle hardware v_cvt_f32_f16 on HIP device!)
G4_HD float fp16_to_fp32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    __half hv;
    __builtin_memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
#else
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                e--;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return g4_u32_as_f32(bits);
#endif
}

G4_HD uint16_t fp32_to_fp16(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    __half hv = __float2half(f);
    uint16_t out;
    __builtin_memcpy(&out, &hv, sizeof(out));
    return out;
#else
    const uint32_t bits = g4_f32_as_u32(f);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    const uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | ((uint32_t)exp << 10));
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
#endif
}

G4_HD float bf16_to_fp32(uint16_t b) {
    return g4_u32_as_f32((uint32_t)b << 16);
}

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 size mismatch");

struct block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 size mismatch");

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size mismatch");

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K size mismatch");

struct block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size mismatch");
#pragma pack(pop)

G4_HD void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// Reference single-block dequantizers (exact match to ggml-quants.c)
G4_HD void dequant_block_q4_0(const block_q4_0 & b, float * out) {
    const float d = fp16_to_fp32(b.d);
    for (int j = 0; j < 16; ++j) {
        const int x0 = (b.qs[j] & 0x0F) - 8;
        const int x1 = (b.qs[j] >> 4) - 8;
        out[j]      = (float)x0 * d;
        out[j + 16] = (float)x1 * d;
    }
}

G4_HD void dequant_block_q8_0(const block_q8_0 & b, float * out) {
    const float d = fp16_to_fp32(b.d);
    for (int j = 0; j < 32; ++j) {
        out[j] = (float)b.qs[j] * d;
    }
}

G4_HD void dequant_block_q4_K(const block_q4_K & b, float * out) {
    const float d    = fp16_to_fp32(b.d);
    const float dmin = fp16_to_fp32(b.dmin);
    const uint8_t * q = b.qs;
    int is = 0;
    float * y = out;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, b.scales, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        get_scale_min_k4(is + 1, b.scales, sc, m);
        const float d2 = d * (float)sc;
        const float m2 = dmin * (float)m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)  - m2;
        q += 32;
        is += 2;
    }
}

G4_HD void dequant_block_q5_K(const block_q5_K & b, float * out) {
    const float d    = fp16_to_fp32(b.d);
    const float dmin = fp16_to_fp32(b.dmin);
    const uint8_t * ql = b.qs;
    const uint8_t * qh = b.qh;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    float * y = out;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, b.scales, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        get_scale_min_k4(is + 1, b.scales, sc, m);
        const float d2 = d * (float)sc;
        const float m2 = dmin * (float)m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

G4_HD void dequant_block_q6_K(const block_q6_K & b, float * out) {
    const float d = fp16_to_fp32(b.d);
    const uint8_t * ql = b.ql;
    const uint8_t * qh = b.qh;
    const int8_t  * sc = b.scales;
    float * y = out;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l +  0] = d * (float)sc[is + 0] * (float)q1;
            y[l + 32] = d * (float)sc[is + 2] * (float)q2;
            y[l + 64] = d * (float)sc[is + 4] * (float)q3;
            y[l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
        y  += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// Quantize 32 floats into one block_q8_0 (matches ggml quantize_row_q8_0)
G4_HD void quant_block_q8_0(const float * x, block_q8_0 & out) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float v = fabsf(x[j]);
        if (v > amax) amax = v;
    }
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    out.d = fp32_to_fp16(d);
    for (int j = 0; j < 32; ++j) {
        int32_t v = (int32_t)lroundf(x[j] * id);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        out.qs[j] = (int8_t)v;
    }
}

// Dequantize one full row of `ne0` elements of type `t` into FP32 `out[ne0]`.
G4_HD bool dequant_row(GGMLType t, const void * src, int64_t ne0, float * out) {
    switch (t) {
        case GGMLType::F32: {
            const float * p = (const float *)src;
            for (int64_t i = 0; i < ne0; ++i) out[i] = p[i];
            return true;
        }
        case GGMLType::F16: {
            const uint16_t * p = (const uint16_t *)src;
            for (int64_t i = 0; i < ne0; ++i) out[i] = fp16_to_fp32(p[i]);
            return true;
        }
        case GGMLType::BF16: {
            const uint16_t * p = (const uint16_t *)src;
            for (int64_t i = 0; i < ne0; ++i) out[i] = bf16_to_fp32(p[i]);
            return true;
        }
        case GGMLType::Q4_0: {
            const block_q4_0 * b = (const block_q4_0 *)src;
            for (int64_t i = 0; i < ne0 / 32; ++i) dequant_block_q4_0(b[i], out + i * 32);
            return true;
        }
        case GGMLType::Q8_0: {
            const block_q8_0 * b = (const block_q8_0 *)src;
            for (int64_t i = 0; i < ne0 / 32; ++i) dequant_block_q8_0(b[i], out + i * 32);
            return true;
        }
        case GGMLType::Q4_K: {
            const block_q4_K * b = (const block_q4_K *)src;
            for (int64_t i = 0; i < ne0 / 256; ++i) dequant_block_q4_K(b[i], out + i * 256);
            return true;
        }
        case GGMLType::Q5_K: {
            const block_q5_K * b = (const block_q5_K *)src;
            for (int64_t i = 0; i < ne0 / 256; ++i) dequant_block_q5_K(b[i], out + i * 256);
            return true;
        }
        case GGMLType::Q6_K: {
            const block_q6_K * b = (const block_q6_K *)src;
            for (int64_t i = 0; i < ne0 / 256; ++i) dequant_block_q6_K(b[i], out + i * 256);
            return true;
        }
        default:
            return false;
    }
}

} // namespace g4
