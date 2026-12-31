#pragma once
// Matrices in the GGUF formats that kernels_fast has no kernels for. Its launch_* functions send them here, so an engine that calls
// those reads such files too.
#include "kernels_fast.hpp"

namespace g4 {
inline constexpr int kBlockRows = 8; // Most rows of a step.
// Formats with kernels of their own in kernels_fast, which are the faster ones.
constexpr bool native_blocks(GGMLType t) { return t == GGMLType::Q4_0 || t == GGMLType::Q8_0 || t == GGMLType::Q4_K || t == GGMLType::Q6_K; }
// K weights a row, of a type that the kernels below read.
bool reads_blocks(GGMLType type, int32_t K);
struct BlockMatrix {
    GGMLType type;
    const void * w;
    int32_t N;
    float * y;
};
// y [M][N] = x [M][K] * w for up to four matrices, 1 <= M <= kBlockRows. A row gets the same bits whatever M is.
void launch_block_rows(hipStream_t stream, const BlockMatrix * w, int count, const block_q8_1 * x, int32_t M, int32_t K);
// out [M][N / 32] = f(gate) * up as activation blocks. f: GELU (tanh) or SiLU.
void launch_block_glu(hipStream_t stream, GGMLType gate_type, const void * gate, GGMLType up_type, const void * up, const block_q8_1 * x,
                      block_q8_1 * out, int32_t M, int32_t N, int32_t K, bool silu);
// Any number of rows, on the matrix units. x: FP16 rows, or activation blocks.
void launch_block_tiles(hipStream_t stream, GGMLType type, const void * w, const uint16_t * x, float * y, int32_t M, int32_t N, int32_t K);
void launch_block_tiles(hipStream_t stream, GGMLType type, const void * w, const block_q8_1 * x, float * y, int32_t M, int32_t N, int32_t K);
// The same on the FP8 matrix units at twice the FP16 rate (PrecisionClass::LowBit8: not the bits of the FP16 tiles). x is
// rounded to FP8 E4M3 with one scale for 128 values of a row, w to E4M3 with one scale for 128 values of a row, sums in FP32,
// a few percent off. Any M, N and the K of reads_blocks. scratch: block_tiles_fp8_bytes(M, K) bytes, 256-byte aligned, for
// the FP8 copy of x; the call overwrites it, so calls on other streams need their own.
bool reads_blocks_fp8(GGMLType type, int32_t K);
size_t block_tiles_fp8_bytes(int32_t M, int32_t K);
void launch_block_tiles_fp8(hipStream_t stream, GGMLType type, const void * w, const uint16_t * x, float * y, int32_t M, int32_t N, int32_t K,
                            void * scratch);
// Rows of a table, as launch_embed_lookup.
void launch_block_embed(hipStream_t stream, GGMLType type, const void * w, int32_t first, int32_t count, int32_t K, const int32_t * tokens,
                        int32_t M, float scale, float * out);
} // namespace g4
