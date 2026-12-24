#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace q8ref {
inline constexpr int kBlock = 32;
inline constexpr std::size_t kBlockBytes = 2 + kBlock;  // FP16 스케일 + int8 32개

// 독립 IEEE 754 binary16 디코더 (리틀 엔디언 비트 → double, 정확 변환)
inline double fp16_bits_to_double(std::uint16_t h) {
    const int sign = (h >> 15) & 0x1;
    const int exp = (h >> 10) & 0x1F;
    const int man = h & 0x3FF;
    if (exp == 0x1F) throw std::domain_error("q8_reference: nonfinite FP16 scale");
    const double v = (exp == 0) ? std::ldexp(static_cast<double>(man), -24)
                                : std::ldexp(static_cast<double>(1024 + man), exp - 25);
    return sign ? -v : v;
}
}  // namespace q8ref

inline void q8_reference(const unsigned char* w, const float* x, float* y, int rows, int cols) {
    using namespace q8ref;
    if (!w || !x || !y) throw std::invalid_argument("q8_reference: null pointer");
    if (rows <= 0 || cols <= 0 || cols % kBlock != 0)
        throw std::invalid_argument("q8_reference: invalid dimensions");
    const std::size_t nb = static_cast<std::size_t>(cols) / kBlock;
    const std::size_t row_bytes = nb * kBlockBytes;
    if (static_cast<std::size_t>(rows) > std::numeric_limits<std::size_t>::max() / row_bytes)
        throw std::length_error("q8_reference: size overflow");
    for (int c = 0; c < cols; ++c)
        if (!std::isfinite(x[c])) throw std::domain_error("q8_reference: nonfinite input");
    for (int r = 0; r < rows; ++r) {
        const unsigned char* row = w + static_cast<std::size_t>(r) * row_bytes;
        double acc = 0.0;
        for (std::size_t b = 0; b < nb; ++b) {
            const unsigned char* blk = row + b * kBlockBytes;
            const auto h = static_cast<std::uint16_t>(blk[0] | (blk[1] << 8));
            const double d = fp16_bits_to_double(h);
            double s = 0.0;
            for (int i = 0; i < kBlock; ++i) {
                int q = blk[2 + i];
                if (q > 127) q -= 256;  // 부호 있는 int8
                s += static_cast<double>(q) * static_cast<double>(x[b * kBlock + i]);
            }
            acc += d * s;
        }
        if (!std::isfinite(acc) || std::fabs(acc) > std::numeric_limits<float>::max())
            throw std::overflow_error("q8_reference: nonfinite output");
        y[r] = static_cast<float>(acc);
    }
}
