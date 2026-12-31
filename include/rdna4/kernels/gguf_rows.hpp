// Rows of any GGUF weight format, decoded on the CPU. Host only.
//
// quant.hpp lists the formats that the shared GPU kernels read, and engines take that list as what they support. This
// one is wider: for tables a CPU looks up and for matrices that an engine converts when it loads them.
#pragma once

#include "iq_tables.hpp"
#include "quant.hpp"

#include <algorithm>

namespace rdna4::kernels {

struct RowFormat {
    const char* name;
    int weights, bytes; // Of one block. No weights: decode_row cannot read the type.
};
constexpr RowFormat row_format(std::uint32_t ggml_type) noexcept {
    switch (ggml_type) {
    case 0: return {"F32", 1, 4};
    case 1: return {"F16", 1, 2};
    case 2: return {"Q4_0", 32, 18};
    case 3: return {"Q4_1", 32, 20};
    case 6: return {"Q5_0", 32, 22};
    case 7: return {"Q5_1", 32, 24};
    case 8: return {"Q8_0", 32, 34};
    case 10: return {"Q2_K", 256, 84};
    case 11: return {"Q3_K", 256, 110};
    case 12: return {"Q4_K", 256, 144};
    case 13: return {"Q5_K", 256, 176};
    case 14: return {"Q6_K", 256, 210};
    case 16: return {"IQ2_XXS", 256, 66};
    case 17: return {"IQ2_XS", 256, 74};
    case 18: return {"IQ3_XXS", 256, 98};
    case 19: return {"IQ1_S", 256, 50};
    case 20: return {"IQ4_NL", 32, 18};
    case 21: return {"IQ3_S", 256, 110};
    case 22: return {"IQ2_S", 256, 82};
    case 23: return {"IQ4_XS", 256, 136};
    case 29: return {"IQ1_M", 256, 56};
    case 30: return {"BF16", 1, 2};
    case 39: return {"MXFP4", 32, 17};
    case 42: return {"Q2_0", 64, 18};
    default: return {"?", 0, 0};
    }
}
// Bytes of a row of k weights. 0: unknown format, or not a whole number of blocks.
constexpr std::size_t row_size(std::uint32_t type, std::int64_t k) noexcept {
    const auto f = row_format(type);
    return f.weights && k > 0 && k % f.weights == 0 ? std::size_t(k / f.weights) * std::size_t(f.bytes) : 0;
}

namespace detail {
inline float half_at(const std::uint8_t* p) noexcept { return fp16_to_fp32(std::uint16_t(p[0] | p[1] << 8)); }

// Blocks of 32 with 16 bytes of nibbles at `at`, weights 0-15 in the low ones. open(block)(code, i) is weight i.
template <typename Open>
void nibble_row(const std::uint8_t* b, std::int64_t k, int bytes, int at, float* y, Open open) noexcept {
    for (; k > 0; k -= 32, b += bytes, y += 32) {
        const auto value = open(b);
        for (int i = 0; i < 16; ++i) {
            y[i] = value(b[at + i] & 15, i);
            y[i + 16] = value(b[at + i] >> 4, i + 16);
        }
    }
}
// Superblocks of 256 with two bits a weight at `at`: byte c of a half's 32 has weights c, c + 32, c + 64 and c + 96.
inline int two_bits(const std::uint8_t* b, int i) noexcept { return b[i / 128 * 32 + i % 32] >> i % 128 / 32 * 2 & 3; }

// Codebook formats: 32 groups of eight weights a superblock.
inline std::uint32_t word_at(const std::uint8_t* p, int bytes) noexcept {
    std::uint32_t v = 0;
    for (int i = 0; i < bytes; ++i) v |= std::uint32_t(p[i]) << 8 * i;
    return v;
}
// Seven stored signs. The eighth makes their number even.
inline std::uint32_t eight_signs(std::uint32_t seven) noexcept {
    std::uint32_t odd = seven;
    for (int s : {4, 2, 1}) odd ^= odd >> s;
    return seven | (odd & 1) << 7;
}
inline void three_values(std::uint32_t code, std::uint32_t signs, float scale, float* y) noexcept {
    constexpr float values[] = {8, 25, 43};
    for (int i = 0; i < 8; ++i) {
        const float v = values[code >> (i % 4 * 8 + i / 4 * 4) & 15];
        y[i] = scale * (signs >> i & 1 ? -v : v);
    }
}
inline void four_bytes(std::uint32_t code, std::uint32_t signs, float scale, float* y) noexcept {
    for (int i = 0; i < 4; ++i) {
        const float v = float(code >> 8 * i & 255);
        y[i] = scale * (signs >> i & 1 ? -v : v);
    }
}
inline void ternary(std::uint32_t index, bool minus, float scale, float* y) noexcept {
    const auto code = slices::kIq1Codes[index / 2] >> index % 2 * 16;
    for (int i = 0; i < 8; ++i) y[i] = scale * (float(int(code >> 2 * i & 3) - 1) + (minus ? -0.125f : 0.125f));
}
} // namespace detail

// One row of k weights. False: row_size is 0.
inline bool decode_row(std::uint32_t type, const void* row, float* y, std::int64_t k) noexcept {
    using namespace detail;
    if (!row_size(type, k)) return false;
    const auto* b = static_cast<const std::uint8_t*>(row);
    // The fifth bits of Q5_0 and Q5_1, one a weight.
    const auto fifth = [](const std::uint8_t* bits, int i) { return (bits[i / 8] >> i % 8 & 1) << 4; };
    switch (type) {
    case 3: // Scale, minimum, nibbles.
        nibble_row(b, k, 20, 4, y, [](const auto* p) { return [d = half_at(p), m = half_at(p + 2)](int q, int) { return d * float(q) + m; }; });
        return true;
    case 6: // Scale, fifth bits, nibbles. 16 stands for 0.
        nibble_row(b, k, 22, 6, y, [&](const auto* p) { return [&, p, d = half_at(p)](int q, int i) { return d * float((q | fifth(p + 2, i)) - 16); }; });
        return true;
    case 7: // Scale, minimum, fifth bits, nibbles.
        nibble_row(b, k, 24, 8, y, [&](const auto* p) {
            return [&, p, d = half_at(p), m = half_at(p + 2)](int q, int i) { return d * float(q | fifth(p + 4, i)) + m; };
        });
        return true;
    case 20: // Scale, indices.
        nibble_row(b, k, 18, 2, y, [](const auto* p) { return [d = half_at(p)](int q, int) { return d * float(kIq4nlValues[q]); }; });
        return true;
    case 39: { // A power of two in one byte, then 4-bit floats: sign, two exponent bits, one mantissa bit.
        constexpr float values[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
        nibble_row(b, k, 17, 1, y, [&](const auto* p) { return [&, d = std::ldexp(1.0f, p[0] - 127)](int q, int) { return d * values[q]; }; });
        return true;
    }
    case 42: // 64 weights: scale, two bits a weight. 1 stands for 0.
        for (; k > 0; k -= 64, b += 18, y += 64) {
            const float d = half_at(b);
            for (int i = 0; i < 64; ++i) y[i] = d * float((b[2 + i / 4] >> i % 4 * 2 & 3) - 1);
        }
        return true;
    case 10: // 16 x (scale, minimum) in four bits each, two bits a weight, FP16 scale and minimum scale.
        for (; k > 0; k -= 256, b += 84, y += 256) {
            const float d = half_at(b + 80), least = half_at(b + 82);
            for (int i = 0; i < 256; ++i) y[i] = d * float(b[i / 16] & 15) * float(two_bits(b + 16, i)) - least * float(b[i / 16] >> 4);
        }
        return true;
    case 11: // Third bits, two bits a weight, 16 x 6 scale bits: four low ones in nibbles, two high ones behind. FP16 scale.
        for (; k > 0; k -= 256, b += 110, y += 256) {
            const float d = half_at(b + 108);
            float scale[16];
            for (int s = 0; s < 16; ++s) {
                const int low = b[96 + s % 8] >> s / 8 * 4 & 15, high = b[104 + s % 4] >> s / 4 * 2 & 3;
                scale[s] = d * float((high << 4 | low) - 32);
            }
            for (int i = 0; i < 256; ++i) y[i] = scale[i / 16] * float(two_bits(b + 32, i) + (b[i % 32] >> i / 32 & 1) * 4 - 4);
        }
        return true;
    case 16: // FP16 scale; for 32 weights four indices, then 4 x 7 signs and four scale bits.
        for (; k > 0; k -= 256, b += 66, y += 256)
            for (int g = 0; g < 32; ++g) {
                const auto* p = b + 2 + g / 4 * 8;
                const auto tail = word_at(p + 4, 4);
                three_values(slices::kIq2xxsCodes[p[g % 4]], eight_signs(tail >> g % 4 * 7 & 127), half_at(b) * (0.5f + float(tail >> 28)) * 0.25f, y + g * 8);
            }
        return true;
    case 17: // FP16 scale, 32 x (nine index bits, seven signs), 16 x 4 scale bits.
        for (; k > 0; k -= 256, b += 74, y += 256)
            for (int g = 0; g < 32; ++g) {
                const auto v = word_at(b + 2 + 2 * g, 2);
                three_values(slices::kIq2xsCodes[v & 511], eight_signs(v >> 9), half_at(b) * (0.5f + float(b[66 + g / 4] >> g / 2 % 2 * 4 & 15)) * 0.25f, y + g * 8);
            }
        return true;
    case 22: // FP16 scale, 32 index bytes, 32 sign bytes, 32 x 2 high index bits, 16 x 4 scale bits.
        for (; k > 0; k -= 256, b += 82, y += 256)
            for (int g = 0; g < 32; ++g)
                three_values(slices::kIq2sCodes[b[2 + g] | (b[66 + g / 4] >> g % 4 * 2 & 3) << 8], b[34 + g],
                             half_at(b) * (0.5f + float(b[74 + g / 4] >> g / 2 % 2 * 4 & 15)) * 0.25f, y + g * 8);
        return true;
    case 18: // FP16 scale, 64 indices of four weights, 8 x (4 x 7 signs, four scale bits).
        for (; k > 0; k -= 256, b += 98, y += 256)
            for (int g = 0; g < 32; ++g) {
                const auto tail = word_at(b + 66 + g / 4 * 4, 4), signs = eight_signs(tail >> g % 4 * 7 & 127);
                const float scale = half_at(b) * (0.5f + float(tail >> 28)) * 0.5f;
                for (int h = 0; h < 2; ++h) four_bytes(slices::kIq3xxsCodes[b[2 + 2 * g + h]], signs >> 4 * h, scale, y + g * 8 + h * 4);
            }
        return true;
    case 21: // FP16 scale, 64 indices of four weights, their ninth bits, 32 sign bytes, 8 x 4 scale bits.
        for (; k > 0; k -= 256, b += 110, y += 256)
            for (int g = 0; g < 64; ++g)
                four_bytes(slices::kIq3sCodes[b[2 + g] | (b[66 + g / 8] >> g % 8 & 1) << 8], b[74 + g / 2] >> g % 2 * 4,
                           half_at(b) * float(1 + 2 * (b[106 + g / 16] >> g / 8 % 2 * 4 & 15)), y + g * 4);
        return true;
    case 19: // FP16 scale, 32 index bytes, 8 x (4 x 3 high index bits, three scale bits, sign of the shift).
        for (; k > 0; k -= 256, b += 50, y += 256)
            for (int g = 0; g < 32; ++g) {
                const auto high = word_at(b + 34 + g / 4 * 2, 2);
                ternary(b[2 + g] | (high >> g % 4 * 3 & 7) << 8, high >> 15, half_at(b) * float(2 * (high >> 12 & 7) + 1), y + g * 8);
            }
        return true;
    case 29: // 32 index bytes, 32 x (three high index bits, sign of the shift), 4 x (4 x 3 scale bits, four bits of the FP16 scale).
        for (; k > 0; k -= 256, b += 56, y += 256) {
            std::uint32_t half = 0;
            for (int i = 0; i < 4; ++i) half |= std::uint32_t(b[49 + 2 * i] >> 4) << 4 * i;
            const float d = fp16_to_fp32(std::uint16_t(half));
            for (int g = 0; g < 32; ++g) {
                const auto high = std::uint32_t(b[32 + g / 2] >> g % 2 * 4 & 15), scale = word_at(b + 48 + g / 8 * 2, 2) >> g / 2 % 4 * 3 & 7;
                ternary(b[g] | (high & 7) << 8, high >> 3, d * float(2 * scale + 1), y + g * 8);
            }
        }
        return true;
    default: {
        const auto t = QType(type);
        const std::int64_t step = std::max(block_elems(t), 32);
        double wide[256];
        for (std::int64_t i = 0; i < k; i += step) {
            const auto n = std::min(step, k - i);
            if (!dequantize_row(t, b + row_bytes(t, i), wide, n)) return false;
            std::copy(wide, wide + n, y + i);
        }
        return true;
    }
    }
}

// Rows of any type in double precision, exact where dequantize_row is.
inline bool read_row(QType type, const void* src, double* y, std::int64_t k) {
    if (dequantize_row(type, src, y, k)) return true;
    constexpr std::int64_t kEach = 256;
    float v[kEach];
    for (std::int64_t i = 0; i < k; i += kEach) {
        const auto n = std::min(kEach, k - i);
        if (!decode_row(std::uint32_t(type), static_cast<const std::uint8_t*>(src) + row_bytes(type, i), v, n)) return false;
        std::copy(v, v + n, y + i);
    }
    return true;
}
} // namespace rdna4::kernels
