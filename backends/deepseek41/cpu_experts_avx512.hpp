#pragma once

#include "gguf.hpp"

#include <cstddef>
#include <cstdint>

namespace dsv41 {

inline constexpr int kMaxPrefillChunk = 512;
inline constexpr int kPrefillDotRows = 4;

// Quantized F32 -> Q8_K superblock (256 elements, 64-byte aligned for AVX-512).
// qs[i] is clamped to [-127, +127] so int8 negation never overflows (-128).
struct alignas(64) BlockQ8K {
    int8_t  qs[256];
    int16_t bsums[16]; // sum of each 16-element group
    float   d;
    float   pad[7];    // pad struct size to 320 bytes (multiple of 64B)
};

static_assert(sizeof(BlockQ8K) == 320, "BlockQ8K must be 64B aligned");

// Quantizes n_elems (multiple of 256) of F32 into n_elems/256 BlockQ8K superblocks. Safe on every CPU:
// dispatches to the best supported table (all tables give identical bytes; cpu_experts_isa.hpp).
void quantize_row_q8_k(const float* src, BlockQ8K* dst, size_t n_elems);

// Returns true if this binary was compiled with AVX-512 VBMI/VNNI support AND the host CPU and OS support it
// (CPUID + XGETBV; defined in the baseline cpu_experts_scalar_q8k.cpp).
bool avx512_experts_available();

// The functions below are compiled for AVX-512 and must only run where avx512_experts_available().
// Computes dot product of one quantized row against pre-quantized BlockQ8K activation vector.
// Supported types: IQ2_S, IQ2_XXS, IQ3_XXS, IQ1_S, IQ2_XS, Q2_K.
float vec_dot_q8k_avx512(GgmlType type, const void* row_src, const BlockQ8K* x_q8, size_t n_elems);

// Single-token GEMV over n_rows contiguous rows (row r at w_rows + r * row_bytes): one call and one
// type dispatch per tile. out[r] is bitwise equal to vec_dot_q8k_avx512(type, row r, x_q8, n_elems).
void vec_gemv_q8k_rows_avx512(GgmlType type, const uint8_t* w_rows, size_t row_bytes, const BlockQ8K* x_q8,
                              float* out, int n_rows, size_t n_elems);

// Computes two rows (any two rows of the same type) against the same activation; the two weight
// streams are interleaved per superblock so more loads are in flight per thread.
void vec_dot2_q8k_avx512(GgmlType type, const uint8_t* row0, const uint8_t* row1,
                         const BlockQ8K* x_q8, size_t n_elems, float out2[2]);

// Unpacks each weight superblock once per four or two Q8_K inputs.
void vec_dot_multi_q8k_avx512(GgmlType type, const uint8_t* row, const BlockQ8K* const* inputs,
                              int n, size_t n_elems, float* out);

// Applies each unpacked block to all tokens. The input is block-major [n_elems/256, n]
// and the result is [rows, n]. The caller bounds rows by kPrefillDotRows.
void vec_dot_prefill_q8k_avx512(GgmlType type, const uint8_t* weights, size_t stride, int rows,
                                const BlockQ8K* packed, int n, size_t n_elems, float* out);

// Computes 4 consecutive rows at once (reusing x_q8 in L1D + software prefetch).
void vec_dot4_q8k_avx512(GgmlType type, const uint8_t* rows_base, size_t row_bytes,
                         const BlockQ8K* x_q8, size_t n_elems, float out4[4]);

} // namespace dsv41
