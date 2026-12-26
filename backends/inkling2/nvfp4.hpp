#pragma once
// GGML type 40. A block holds 64 weights in 36 bytes: four unsigned E4M3 scales, then 4 x 8 bytes of FP4 codes.
// Byte j of group s has weight 16s + j in its low nibble and 16s + j + 8 in the high one.
// This is not MXFP4 (type 39), which has one power-of-two scale per 32 weights.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace rdna4::inkling2 {

struct NvFp4Block {
    std::uint8_t scale[4];
    std::uint8_t codes[32];
};
static_assert(sizeof(NvFp4Block) == 36 && alignof(NvFp4Block) == 1);
inline constexpr std::size_t kNvBlock = 64, kNvGroup = 16;

constexpr std::size_t nvfp4_row_bytes(std::size_t cols) { return cols / kNvBlock * sizeof(NvFp4Block); }

// Sign in bit 3.
inline constexpr std::array<float, 16> kFp4Values{0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};

// Raw scale, to be multiplied with kFp4Values. GGML pairs half of it with doubled integer values; the products agree.
// Like GGML, it reads the NaN code 0x7F as zero and ignores bit 7 of every other byte.
constexpr float nvfp4_scale(std::uint8_t b) {
    if (b == 0 || b == 0x7f) return 0;
    const int exponent = (b >> 3) & 15, mantissa = b & 7;
    if (!exponent) return static_cast<float>(mantissa) / 512.f;
    const float value = 1.f + static_cast<float>(mantissa) / 8.f;
    return exponent >= 7 ? value * static_cast<float>(1 << (exponent - 7)) : value / static_cast<float>(1 << (7 - exponent));
}

// Kernels cut a row in tiles of 256 columns. The 1152 columns of a down projection leave one of 128.
inline constexpr std::size_t kNvTile = 256;
constexpr std::size_t nvfp4_tile_cols(std::size_t cols, std::size_t first) { return std::min(kNvTile, cols - first); }

// Expand `cols` weights, a multiple of 64. Neither pointer needs alignment.
void nvfp4_unpack_scalar(const std::uint8_t* src, float* dst, std::size_t cols);
void nvfp4_unpack_avx2(const std::uint8_t* src, float* dst, std::size_t cols); // Only where avx2_available().
void nvfp4_unpack(const std::uint8_t* src, float* dst, std::size_t cols);

// FP32 dot product with a fixed order: column c adds to lane c % 8, without fused multiply-add, then the lanes are
// added pairwise. Both versions return the same bits. n is a multiple of 8.
float dot_scalar(const float* a, const float* b, std::size_t n);
float dot_avx2(const float* a, const float* b, std::size_t n);
float dot(const float* a, const float* b, std::size_t n);

// y = side_scale * W x for one expert matrix. side_scale is the entry of the .scale tensor for the expert's own ID.
void nvfp4_gemv(const std::uint8_t* w, std::size_t rows, std::size_t cols, const float* x, float* y, float side_scale,
                bool scalar = false);

bool avx2_available();

} // namespace rdna4::inkling2
