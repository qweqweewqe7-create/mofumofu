#pragma once

#include "config.hpp"
#include <cstddef>
#include <cstdint>

namespace nc {

// Per-32-element quantized activation block for fast MXFP4 x Q8 dot products
struct Q8Block32 {
    float d;          // absmax / 127.0f
    int32_t sum_q;    // sum_{i=0..31} qs[i] (for unsigned +12 LUT bias correction)
    int8_t qs[32];
};

enum class CpuMxfp4Isa : int {
    Scalar = 0,
    Avx2 = 1,
    AvxVnni = 2,
    Avx512Vnni = 3,
};

struct Mxfp4CpuOps {
    CpuMxfp4Isa isa = CpuMxfp4Isa::Scalar;
    const char * name = "scalar";
    // Compute y[r] = dot(W[r], x_q8) for r in [0, rows), where W has `cols` elements per row (cols % 32 == 0).
    void (*gemv)(const block_mxfp4 * W, const Q8Block32 * x_q8, float * y, int32_t rows, int32_t cols) = nullptr;
    // Compute y[r] += scale * dot(W[r], x_q8) for r in [0, rows).
    void (*gemv_add)(const block_mxfp4 * W, const Q8Block32 * x_q8, float * y, int32_t rows, int32_t cols, float scale) = nullptr;
    // Optional batch operation. Each x_ptrs[t] has cols / 32 blocks and each y_ptrs[t] has rows floats.
    void (*gemm_nt)(const block_mxfp4* W, const Q8Block32* const* x_ptrs, float* const* y_ptrs,
                    int32_t nt, int32_t rows, int32_t cols) = nullptr;
    // Two decode rows, sharing decoded weights and retaining gemv's accumulation order.
    void (*gemv2)(const block_mxfp4* W, const Q8Block32* const* x, float* const* y,
                  int32_t rows, int32_t cols) = nullptr;
    // 1 <= nt <= kGemvnMax verification rows sharing one weight decode. Row t of y is bit for bit what gemv gives for x[t]:
    // every token keeps gemv's own accumulation order, tail rows included.
    void (*gemvn)(const block_mxfp4* W, const Q8Block32* const* x, float* const* y,
                  int32_t nt, int32_t rows, int32_t cols) = nullptr;
};

inline constexpr int kGemvnMax = 8;

void quantize_f32_to_q8_32(const float * src, Q8Block32 * dst, int32_t n);

// Exact FP32 reference (dequantize MXFP4 to float + FP32 dot) for unit tests
void gemv_mxfp4_f32_ref(const block_mxfp4 * W, const float * x, float * y, int32_t rows, int32_t cols);

// ISA tables (each compiled in its own TU with only its required flags)
const Mxfp4CpuOps & mxfp4_ops_scalar();
const Mxfp4CpuOps & mxfp4_ops_avx2();
const Mxfp4CpuOps & mxfp4_ops_avx512();
// Caller must have selected the AVX-512 ISA. Completes NT stores before returning.
void copy_mxfp4_avx512(void* dst, const void* src, size_t bytes);
// Sources already follow router order. Each destination lane is written once.
void sum_mxfp4_routes_avx512(float* dst, const float* initial, const float* const* sources,
                            int count, int cols);

// Runtime CPUID + OSXSAVE + XGETBV detection (never executes unsupported instructions)
CpuMxfp4Isa detect_mxfp4_cpu_isa();
const Mxfp4CpuOps & select_mxfp4_cpu_ops(CpuMxfp4Isa max_isa = CpuMxfp4Isa::Avx512Vnni);

// Run one complete NemoChonk routed expert on CPU:
//   h[0..ff-1] = relu_clamp_sqr(W_up @ x_q8, 16.0f)
//   out[0..latent-1] += weight * (W_down @ q8(h))
void run_expert_mxfp4_cpu(
    const Mxfp4CpuOps & ops,
    const block_mxfp4 * w_up,
    const block_mxfp4 * w_down,
    const Q8Block32 * x_q8,
    float * h_scratch,        // [ff]
    Q8Block32 * h_q8_scratch, // [ff / 32]
    float * out_accum,        // [latent]
    int32_t latent_dim,
    int32_t ff_dim,
    float weight,
    float relu_clamp = 16.0f);

// One expert bucket. tile[32], hidden[count,ff/32], partial[count,latent] are
// caller-owned. Separate route results allow deterministic, race-free reduction.
void run_expert_mxfp4_batch_cpu(
    const Mxfp4CpuOps& ops, const block_mxfp4* up, const block_mxfp4* down,
    const Q8Block32* x, float* tile, Q8Block32* hidden, float* partial,
    const int* tokens, const float* weights, int count, int latent, int ff, float clamp);

} // namespace nc
