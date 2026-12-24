#pragma once

#include "gguf.hpp"

#include <cstddef>
#include <cstdint>

namespace dsv41 {

// IEEE 754 binary16 / bfloat16 conversion helpers (bit-exact, portable).
float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);
float bf16_to_f32(uint16_t b);
uint16_t f32_to_bf16(float f);

// Even-parity 8-bit sign byte expansion for 7-bit IQ sign indices.
inline uint8_t ksigns8(uint8_t idx7) {
    uint8_t v = idx7 & 0x7Fu;
    uint8_t p = v;
    p ^= p >> 4;
    p ^= p >> 2;
    p ^= p >> 1;
    return static_cast<uint8_t>(v | ((p & 1u) << 7));
}

// Reference row dequantization into F32 for all GGUF types used by DeepSeek-V4.1-Flash:
// F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q2_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ1_S.
bool dequant_row_ref(GgmlType type, const void* src, float* dst, size_t n_elems);

// Reference quantized dot product (dequant + F32 accumulate; oracle for SIMD/HIP kernels).
float vec_dot_ref(GgmlType type, const void* row_src, const float* x, size_t n_elems);

// Attention / KV cache micro-scaling rounding modes used by DeepSeek-V4.1-Flash:
//   quant = 1: MXFP8 (E4M3 + UE8M0 per 32)
//   quant = 2: NVFP4 (E2M1 + E4M3  per 16)
//   quant = 3: MXFP4 (E2M1 + UE8M0 per 32)
float round_e4m3_rn(float x);
float round_e2m1_rn(float x);
void quant_round_mxfp8(float* x, size_t n);
void quant_round_nvfp4(float* x, size_t n);
void quant_round_mxfp4(float* x, size_t n);

} // namespace dsv41
