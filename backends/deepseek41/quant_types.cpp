#include "quant_types.hpp"
#include "ggml_iq_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace dsv41 {

namespace {

inline uint16_t read_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t read_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float bits_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t f32_to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

} // namespace

float fp16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal fp16
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return bits_to_f32(bits);
}

uint16_t f32_to_fp16(float f) {
    uint32_t x = f32_to_bits(f);
    uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 255) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        mant |= 0x00800000u;
        int shift = 14 - new_exp;
        uint32_t half = 1u << (shift - 1);
        uint32_t rounded = (mant + half - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        rounded = 0;
        ++new_exp;
        if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (rounded >> 13));
}

float bf16_to_f32(uint16_t b) {
    return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_to_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

bool dequant_row_ref(GgmlType type, const void* src, float* dst, size_t n_elems) {
    const auto* p = static_cast<const uint8_t*>(src);

    switch (type) {
        case GgmlType::F32:
            std::memcpy(dst, p, n_elems * sizeof(float));
            return true;

        case GgmlType::F16:
            for (size_t i = 0; i < n_elems; ++i) dst[i] = fp16_to_f32(read_u16(p + 2 * i));
            return true;

        case GgmlType::BF16:
            for (size_t i = 0; i < n_elems; ++i) dst[i] = bf16_to_f32(read_u16(p + 2 * i));
            return true;

        case GgmlType::Q8_0: {
            if (n_elems % 32 != 0) return false;
            const size_t nb = n_elems / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = p + b * 34;
                const float d = fp16_to_f32(read_u16(blk));
                const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float* out = dst + b * 32;
                for (int i = 0; i < 32; ++i) out[i] = d * static_cast<float>(qs[i]);
            }
            return true;
        }

        case GgmlType::Q6_K: {
            if (n_elems % 256 != 0) return false;
            const size_t nb = n_elems / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = p + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = fp16_to_f32(read_u16(blk + 208));
                float* y = dst + b * 256;

                for (int h = 0; h < 2; ++h) {
                    const uint8_t* ql_b = ql + 64 * h;
                    const uint8_t* qh_b = qh + 32 * h;
                    const int8_t*  sc_b = sc + 8 * h;
                    float* y_b = y + 128 * h;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>(((ql_b[l]      & 0x0F) | (((qh_b[l] >> 0) & 3) << 4)) - 32);
                        const int8_t q2 = static_cast<int8_t>(((ql_b[l + 32] & 0x0F) | (((qh_b[l] >> 2) & 3) << 4)) - 32);
                        const int8_t q3 = static_cast<int8_t>(((ql_b[l]      >> 4)   | (((qh_b[l] >> 4) & 3) << 4)) - 32);
                        const int8_t q4 = static_cast<int8_t>(((ql_b[l + 32] >> 4)   | (((qh_b[l] >> 6) & 3) << 4)) - 32);
                        y_b[l +  0] = d * sc_b[is + 0] * q1;
                        y_b[l + 32] = d * sc_b[is + 2] * q2;
                        y_b[l + 64] = d * sc_b[is + 4] * q3;
                        y_b[l + 96] = d * sc_b[is + 6] * q4;
                    }
                }
            }
            return true;
        }

        case GgmlType::Q5_K: {
            if (n_elems % 256 != 0) return false;
            const size_t nb = n_elems / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = p + b * 176;
                const float d    = fp16_to_f32(read_u16(blk));
                const float dmin = fp16_to_f32(read_u16(blk + 2));
                const uint8_t* scales = blk + 4;
                const uint8_t* qh     = blk + 16;
                const uint8_t* qs     = blk + 48;
                float* y = dst + b * 256;

                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc, m1 = dmin * m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc, m2 = dmin * m;

                    const uint8_t* qj = qs + 32 * j;
                    for (int l = 0; l < 32; ++l) {
                        y[64 * j + l]      = d1 * ((qj[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        y[64 * j + 32 + l] = d2 * ((qj[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
                    }
                    is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return true;
        }

        case GgmlType::Q2_K: {
            if (n_elems % 256 != 0) return false;
            const size_t nb = n_elems / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = p + b * 84;
                const uint8_t* scales = blk;
                const uint8_t* qs     = blk + 16;
                const float d    = fp16_to_f32(read_u16(blk + 80));
                const float dmin = fp16_to_f32(read_u16(blk + 82));
                float* y = dst + b * 256;

                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* q = qs + 32 * n;
                    float* yn = y + 128 * n;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * (sc & 0x0F);
                        float ml = dmin * (sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            yn[32 * j + l] = dl * static_cast<int8_t>((q[l] >> shift) & 3) - ml;
                        }
                        sc = scales[is++];
                        dl = d * (sc & 0x0F);
                        ml = dmin * (sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            yn[32 * j + 16 + l] = dl * static_cast<int8_t>((q[l + 16] >> shift) & 3) - ml;
                        }
                        shift += 2;
                    }
                }
            }
            return true;
        }

        case GgmlType::IQ2_XXS: {
            if (n_elems % 256 != 0) return false;
            const size_t nb = n_elems / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = p + b * 66;
                const float d = fp16_to_f32(read_u16(blk));
                const uint8_t* qs = blk + 2;
                float* y = dst + b * 256;

                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t aux0 = read_u32(qs + 8 * ib);
                    const uint32_t aux1 = read_u32(qs + 8 * ib + 4);
                    const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t gidx = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xFFu);
                        const uint64_t grid_word = iq_tables::iq2xxs_grid[gidx];
                        const uint8_t signs = ksigns8(static_cast<uint8_t>((aux1 >> (7 * l)) & 0x7Fu));
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t mag = static_cast<uint8_t>((grid_word >> (8 * j)) & 0xFFu);
                            y[32 * ib + 8 * l + j] = db * static_cast<float>(mag) * ((signs & (1u << j)) ? -1.0f : 1.0f);
                        }
                    }
                }
            }
            return true;
        }

        case GgmlType::IQ2_XS: {
            if (n_elems % 256 != 0) return false;
            const size_t nb = n_elems / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = p + b * 74;
                const float d = fp16_to_f32(read_u16(blk));
                const uint8_t* qs = blk + 2;
                const uint8_t* scales = blk + 66;
                float* y = dst + b * 256;

                for (int ib = 0; ib < 8; ++ib) {
                    const float db[2] = {
                        d * (0.5f + static_cast<float>(scales[ib] & 0x0F)) * 0.25f,
                        d * (0.5f + static_cast<float>(scales[ib] >> 4))   * 0.25f,
                    };
                    for (int l = 0; l < 4; ++l) {
                        const uint16_t v = read_u16(qs + 2 * (4 * ib + l));
                        const uint64_t grid_word = iq_tables::iq2xs_grid[v & 511u];
                        const uint8_t signs = ksigns8(static_cast<uint8_t>(v >> 9));
                        const float dl = db[l / 2];
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t mag = static_cast<uint8_t>((grid_word >> (8 * j)) & 0xFFu);
                            y[32 * ib + 8 * l + j] = dl * static_cast<float>(mag) * ((signs & (1u << j)) ? -1.0f : 1.0f);
                        }
                    }
                }
            }
            return true;
        }

        case GgmlType::IQ2_S: {
            if (n_elems % 256 != 0) return false;
            const size_t nb = n_elems / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = p + b * 82;
                const float d = fp16_to_f32(read_u16(blk));
                const uint8_t* qs = blk + 2;
                const uint8_t* signs_base = blk + 34;
                const uint8_t* qh = blk + 66;
                const uint8_t* scales = blk + 74;
                float* y = dst + b * 256;

                for (int ib = 0; ib < 8; ++ib) {
                    const float db[2] = {
                        d * (0.5f + static_cast<float>(scales[ib] & 0x0F)) * 0.25f,
                        d * (0.5f + static_cast<float>(scales[ib] >> 4))   * 0.25f,
                    };
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gidx = static_cast<uint32_t>(qs[4 * ib + l]) |
                                              ((static_cast<uint32_t>(qh[ib]) << (8 - 2 * l)) & 0x300u);
                        const uint64_t grid_word = iq_tables::iq2s_grid[gidx];
                        const uint8_t signs = signs_base[4 * ib + l];
                        const float dl = db[l / 2];
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t mag = static_cast<uint8_t>((grid_word >> (8 * j)) & 0xFFu);
                            y[32 * ib + 8 * l + j] = dl * static_cast<float>(mag) * ((signs & (1u << j)) ? -1.0f : 1.0f);
                        }
                    }
                }
            }
            return true;
        }

        case GgmlType::IQ3_XXS: {
            if (n_elems % 256 != 0) return false;
            const size_t nb = n_elems / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = p + b * 98;
                const float d = fp16_to_f32(read_u16(blk));
                const uint8_t* qs = blk + 2;
                const uint8_t* aux_base = blk + 66;
                float* y = dst + b * 256;

                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t aux = read_u32(aux_base + 4 * ib);
                    const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = iq_tables::iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
                        const uint32_t g2 = iq_tables::iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                        const uint8_t signs = ksigns8(static_cast<uint8_t>((aux >> (7 * l)) & 0x7Fu));
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t m1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                            const uint8_t m2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
                            y[32 * ib + 8 * l + j]     = db * static_cast<float>(m1) * ((signs & (1u << j))       ? -1.0f : 1.0f);
                            y[32 * ib + 8 * l + j + 4] = db * static_cast<float>(m2) * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                    }
                }
            }
            return true;
        }

        case GgmlType::IQ1_S: {
            if (n_elems % 256 != 0) return false;
            const size_t nb = n_elems / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = p + b * 50;
                const float d = fp16_to_f32(read_u16(blk));
                const uint8_t* qs = blk + 2;
                const uint8_t* qh = blk + 34;
                float* y = dst + b * 256;

                for (int ib = 0; ib < 8; ++ib) {
                    const uint16_t h = read_u16(qh + 2 * ib);
                    const float dl = d * static_cast<float>(2 * ((h >> 12) & 7u) + 1);
                    const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gidx = static_cast<uint32_t>(qs[4 * ib + l]) |
                                              ((static_cast<uint32_t>((h >> (3 * l)) & 7u)) << 8);
                        const uint64_t grid_word = iq_tables::iq1s_grid[gidx];
                        for (int j = 0; j < 8; ++j) {
                            const int8_t gv = static_cast<int8_t>((grid_word >> (8 * j)) & 0xFFu);
                            y[32 * ib + 8 * l + j] = dl * (static_cast<float>(gv) + delta);
                        }
                    }
                }
            }
            return true;
        }

        default:
            return false;
    }
}

float vec_dot_ref(GgmlType type, const void* row_src, const float* x, size_t n_elems) {
    float buf[256];
    const size_t blk_e = ggml_type_block_elems(type);
    const size_t blk_b = ggml_type_block_bytes(type);
    const auto* p = static_cast<const uint8_t*>(row_src);
    double acc = 0.0;
    if (blk_e <= 1) {
        size_t pos = 0;
        while (pos < n_elems) {
            size_t chunk = std::min<size_t>(256, n_elems - pos);
            dequant_row_ref(type, p + pos * blk_b, buf, chunk);
            for (size_t i = 0; i < chunk; ++i) acc += static_cast<double>(buf[i]) * static_cast<double>(x[pos + i]);
            pos += chunk;
        }
        return static_cast<float>(acc);
    }
    const size_t nb = n_elems / blk_e;
    for (size_t b = 0; b < nb; ++b) {
        dequant_row_ref(type, p + b * blk_b, buf, blk_e);
        const float* xb = x + b * blk_e;
        for (size_t i = 0; i < blk_e; ++i) acc += static_cast<double>(buf[i]) * static_cast<double>(xb[i]);
    }
    return static_cast<float>(acc);
}

// IEEE E4M3FN round-to-nearest-even (max finite = 448.0, bias = 7, no inf).
float round_e4m3_rn(float x) {
    if (std::isnan(x)) return x;
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return sign * 448.0f;
    if (ax == 0.0f) return 0.0f;

    // Subnormal range for E4M3: exp == 0 -> value = m * 2^-9, m in [0..7]
    if (ax < 0.015625f) { // < 2^-6
        float scaled = ax * 512.0f; // / 2^-9
        float q = std::nearbyint(scaled); // round to nearest even (default FE_TONEAREST)
        return sign * (q * (1.0f / 512.0f));
    }
    int e = 0;
    float m = std::frexp(ax, &e); // ax = m * 2^e, m in [0.5, 1)
    // mantissa has 3 bits => scale m*2 in [1, 2) by 8 => [8, 16)
    float q = std::nearbyint(m * 16.0f);
    if (q >= 16.0f) {
        q = 8.0f;
        ++e;
    }
    float val = std::ldexp(q / 16.0f, e);
    if (val > 448.0f) val = 448.0f;
    return sign * val;
}

// IEEE E2M1 (FP4) round-to-nearest-even: {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
float round_e2m1_rn(float x) {
    static constexpr float kLevels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = std::fabs(x);
    if (ax >= 6.0f) return sign * 6.0f;
    int best = 0;
    float best_d = std::fabs(ax - kLevels[0]);
    for (int i = 1; i < 8; ++i) {
        float d = std::fabs(ax - kLevels[i]);
        // Ties to even index (even LSB of E2M1 encoding: 0, 2, 4, 6 -> 0, 1.0, 2.0, 4.0)
        if (d < best_d || (d == best_d && (i & 1) == 0)) {
            best_d = d;
            best = i;
        }
    }
    return sign * kLevels[best];
}

void quant_round_mxfp8(float* x, size_t n) {
    for (size_t base = 0; base < n; base += 32) {
        size_t len = std::min<size_t>(32, n - base);
        float amax = 0.0f;
        for (size_t i = 0; i < len; ++i) amax = std::max(amax, std::fabs(x[base + i]));
        float s = std::exp2(std::ceil(std::log2(std::max(amax, 1e-4f) / 448.0f)));
        float inv_s = 1.0f / s;
        for (size_t i = 0; i < len; ++i) {
            float v = std::clamp(x[base + i] * inv_s, -448.0f, 448.0f);
            x[base + i] = round_e4m3_rn(v) * s;
        }
    }
}

void quant_round_nvfp4(float* x, size_t n) {
    constexpr float kMinAmax = 6.0f / 512.0f; // 6 * 2^-9
    for (size_t base = 0; base < n; base += 16) {
        size_t len = std::min<size_t>(16, n - base);
        float amax = 0.0f;
        for (size_t i = 0; i < len; ++i) amax = std::max(amax, std::fabs(x[base + i]));
        float s = round_e4m3_rn(std::max(amax, kMinAmax) / 6.0f);
        float inv_s = 1.0f / s;
        for (size_t i = 0; i < len; ++i) {
            float v = std::clamp(x[base + i] * inv_s, -6.0f, 6.0f);
            x[base + i] = round_e2m1_rn(v) * s;
        }
    }
}

void quant_round_mxfp4(float* x, size_t n) {
    constexpr float kMinAmax = 6.0f * 1.17549435e-38f; // 6 * 2^-126
    for (size_t base = 0; base < n; base += 32) {
        size_t len = std::min<size_t>(32, n - base);
        float amax = 0.0f;
        for (size_t i = 0; i < len; ++i) amax = std::max(amax, std::fabs(x[base + i]));
        float s = std::exp2(std::ceil(std::log2(std::max(amax, kMinAmax) / 6.0f)));
        float inv_s = 1.0f / s;
        for (size_t i = 0; i < len; ++i) {
            float v = std::clamp(x[base + i] * inv_s, -6.0f, 6.0f);
            x[base + i] = round_e2m1_rn(v) * s;
        }
    }
}

} // namespace dsv41
