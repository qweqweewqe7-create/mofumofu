#pragma once
// Shared RDNA 4 (gfx1200 / gfx1201) FITQ 1.0 linear algebra kernels (t2, t3, t3p5, t4, t5, t6 packed and plain8).
//
// Layout and decode constants follow Morrowmake/fitq FORMAT.md v1.0.5 (Copyright 2026 Morrowmake, Apache-2.0).
// Every launch takes an explicit HIP stream and explicit caller-owned scratch memory (no hidden allocations).
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace rdna4::fitq::gpu {

// MatrixDesc::bits for a code of `step` bits per four weights, 0: no kernel.
constexpr int code_bits(unsigned step) { return step == 14 ? 35 : step % 4 || step < 8 || step > 24 ? 0 : int(step / 4); }

struct MatrixDesc {
    const void* data{};                // Packed 16x16 tiles (u32 streams) or row-major u8 for plain8 (bits == 8).
    const std::uint16_t* scales{};     // [N] FP16 per-row scales (s_row / scale).
    const std::uint8_t* in_signs{};    // [K/8] bit-packed input signs (unused when rot_in == 1).
    const std::uint8_t* out_signs{};   // [N/8] bit-packed output signs (unused when rot_out == 1).
    int rows{};                        // N (multiple of 16; multiple of 128 when rot_out == 128).
    int cols{};                        // K (multiple of 16; multiple of rot_in).
    int bits{};                        // 2 (t2), 3 (t3), 4 (t4), 5 (t5), 6 (t6), 8 (plain8), or 35 for t3p5.
    int rot_in{1};                     // 1, 256, 512, 4096, or 8192.
    int rot_out{1};                    // 1 or 128.
    float unit{1.0f};                  // Code unit (1.0f for plain8).
    float centre{128.0f};              // Code centre (128.0f for plain8).
};

// Rotated and int8-quantized activations that can be reused across matrices sharing (rot_in, in_signs),
// such as Q/K/V/gate or FFN gate/up.
struct PreparedActivation {
    int rows{};                        // M (tokens)
    int cols{};                        // K
    int rot_in{1};
    const std::uint8_t* in_signs{};
    const std::int8_t* q{};            // [M, K] signed int8 (for M <= 8 GEMV)
    const void* packed{};              // [K/16, M, 16] packed int8 (for M >= 9 WMMA, aliasing float rotation buffer; null when M <= 8)
    const float2* meta{};              // [M] {scale = peak/127, sum_q}
};

// Minimum scratch bytes for fitq_prepare() with M tokens of width K (256-byte aligned regions).
inline constexpr std::size_t scratch_bytes(int M, int K) {
    const auto align256 = [](std::size_t n) { return (n + 255) & ~std::size_t(255); };
    const std::size_t rot_buf = align256(std::size_t(M) * std::size_t(K) * sizeof(float));
    const std::size_t q_buf = align256(std::size_t(M) * std::size_t(K));
    const std::size_t meta_buf = align256(std::size_t(M) * sizeof(float2));
    return rot_buf + q_buf + meta_buf;
}

// Prepares activations x [M, K] FP32 into caller-owned scratch (at least scratch_bytes(M, K) bytes).
// When rot_in == 1, input rotation and sign flips are skipped (plain8 / unrotated).
PreparedActivation prepare(hipStream_t stream, const float* x, int M, int K, int rot_in,
                           const std::uint8_t* in_signs, void* scratch, std::size_t scratch_size);

// prepare() for activations stored as Q8_1 blocks of 32 values (48 bytes: FP32 d, FP32 d * sum, 8 unused bytes, 32 int8
// codes; the attention output of Muse decode and verify). Only where prepare_q8_1_fits(): one workgroup then decodes, rotates
// and quantizes a row, with the same bits as prepare() on the decoded FP32 rows.
bool prepare_q8_1_fits(int M, int K, int rot_in);
PreparedActivation prepare_q8_1(hipStream_t stream, const void* x, int M, int K, int rot_in,
                                const std::uint8_t* in_signs, void* scratch, std::size_t scratch_size);

// Multiplies matrix W [N, K] by already-prepared activations -> y [M, N] FP32, then applies output Hadamard + signs
// if W.rot_out == 128. Requires act.cols == W.cols, act.rot_in == W.rot_in, act.in_signs == W.in_signs.
void linear_prepared(hipStream_t stream, const MatrixDesc& W, const PreparedActivation& act, float* y);

struct OutputPart {
    MatrixDesc w;
    float* y{};
};

// Multiplies up to 4 matrices sharing (cols, bits, rot_in, in_signs) against one PreparedActivation.
// Fuses matmuls into a single kernel launch for M <= 8 (packed codes), and batches rot_out == 128 Hadamards.
void linear_prepared_multi(hipStream_t stream, const OutputPart* parts, int count, const PreparedActivation& act);

// Fused SwiGLU: y[M, N] = SiLU(gate * x) * (up * x) in a single pass over prepared activations, supporting both
// rot_out == 1 and rot_out == 128. Requires matching rows, cols, bits, rot_in, in_signs, rot_out (packed codes).
// When rot_out == 128, up_tmp must point to caller-owned [M, N] FP32 scratch; unused otherwise.
void linear_swiglu_prepared(hipStream_t stream, const MatrixDesc& gate, const MatrixDesc& up,
                            const PreparedActivation& act, float* y, float* up_tmp = nullptr);

// Convenience: prepare(x) + linear_prepared(W, act, y).
void linear(hipStream_t stream, const MatrixDesc& W, const float* x, float* y, int M,
            void* scratch, std::size_t scratch_size);

// Interleaves each 128-wide head in-place from HF rotate_half layout to NORM RoPE pair layout:
// dst[2j] = src[j], dst[2j + 1] = src[64 + j] for j = 0..63.
void interleave_heads_128(hipStream_t stream, float* x, int M, int n_heads);

} // namespace rdna4::fitq::gpu
