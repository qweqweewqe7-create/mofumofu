#pragma once

#include "gpu_iq_kernels.hpp"

#include <cstdint>

namespace dsv41 {

// Q8_K activation rows on the device: row r has cols int8 values, cols / 256 scales and cols / 16 sums.
struct Q8Rows {
    int8_t* qs = nullptr;
    float* d = nullptr;
    int16_t* bsums = nullptr;
};

// One routed expert of a streamed group: device [gate | up | down] weights and its packed routes
// [route0, route0 + routes).
struct WmmaExpertJob {
    const uint8_t* weights[3];
    int route0;
    int routes;
};

// Small-m job classes (Windows DSV41_WIN_PF_EXP_MCLASS): the jobs of one call launched in three groups with
// 1, 2 or 4 token tiles of 16 routes per pass (class 0: routes <= 16, 1: 17..32, 2: more). idx (device,
// n[0] + n[1] + n[2] == n_jobs entries) lists job indices relative to `jobs`: class 0 first, then 1, then 2.
// Every job still writes its own route0 rows, and each route's arithmetic does not depend on the tile count,
// so the results are bit-identical to the single 4-tile launch.
struct WmmaJobClasses {
    const int32_t* idx = nullptr;
    int n[3] = {0, 0, 0};
};
inline constexpr int kWmmaJobClasses = 3;
constexpr int wmma_job_class(int routes) { return routes <= 16 ? 0 : (routes <= 32 ? 1 : 2); }

// Direct token-route reduce (Windows DSV41_WIN_PF_EXP_DIRECT_REDUCE) of the two-kernel down path: out row t
// has tok_cnt[t] (<= stride) route indices tok_idx[t * stride + s] of the whole pass, ascending (= job order).
// One call adds those in [route_begin, route_end), relative to route_begin, in that order: the same FP32
// additions as the binary-search reduce, without the per-token search over the jobs.
struct WmmaDirectReduce {
    const int32_t* tok_cnt = nullptr;
    const int32_t* tok_idx = nullptr;
    int stride = 0;
    int route_begin = 0;
    int route_end = 0;
};

// Expert formats with int8 WMMA kernels (all routed-expert types of the model).
bool gpu_wmma_expert_supported(GgmlType type, int rows, int cols);

// Same quantization as quantize_row_q8_k (cols % 256 == 0, x 16-byte aligned rows).
void gpu_quantize_q8k(const float* x, int x_stride, int rows, int cols, Q8Rows out, hipStream_t stream);

// Windows DSV41_WIN_PF_X_TRANSPORT (prefill): packed Q8_K rows in the CPU BlockQ8K layout of
// cpu_experts_avx512.hpp (qs[256] at 0, bsums[16] at 256, d at 288, 28 pad bytes; 320 bytes per 256 values;
// engine_prefill.cpp static_asserts the match), so the host hands them to the CPU experts as they are and the
// expert lane unpacks them into its Q8Rows. A packed row is cols / 256 blocks followed by `tail` 32-bit words
// copied verbatim from x[cols, cols + tail) (the route tail); row_bytes % 64 == 0 and
// row_bytes >= cols / 256 * kQ8KPackedBlockBytes + 4 * tail.
inline constexpr int kQ8KPackedBlockBytes = 320;
inline constexpr int kQ8KPackedBsumsOffset = 256;
inline constexpr int kQ8KPackedDOffset = 288;
// Same arithmetic as gpu_quantize_q8k (bitwise equal rows). soa (optional; any null member skips that array)
// receives the same rows in the Q8Rows layout.
void gpu_quantize_q8k_packed(const float* x, int x_stride, int rows, int cols, int tail, Q8Rows soa, void* packed,
                             size_t row_bytes, hipStream_t stream);
// Packed rows -> Q8Rows (bit-exact copy of qs, bsums and d; the tail is not read).
void gpu_unpack_q8k_packed(const void* packed, size_t row_bytes, int rows, int cols, Q8Rows out, hipStream_t stream);

// h[route][ff] = clamped SwiGLU(gate . x, up . x) for every job (grid.y = job). x rows are Q8_K rows of
// width dim, route r reads row route_rows[r]. Returns false (nothing launched) for unsupported types.
// classes (optional, idx != nullptr): small-m launches per job class, same results.
bool gpu_wmma_expert_gate_up(GgmlType type, const WmmaExpertJob* jobs, int n_jobs, const int32_t* route_rows,
                             Q8Rows x, int ff, int dim, float limit, float* h, const GpuIqTables& tables,
                             hipStream_t stream, const WmmaJobClasses* classes = nullptr);

// out[route_tokens[r] * out_stride + i] += route_weights[r] * (down . hq[r])[i], jobs in order (each
// output element is owned by one lane, so the accumulation order is fixed). hq rows are indexed by route.
// With y_routes (routes * dim floats) and tokens > 0 (out rows [0, tokens), every job's route_tokens ascend):
// one block per (row tile, job) writes the unweighted route outputs, then one block per token adds its routes
// in job order. Same per-element operations and order as the single kernel, with full occupancy.
// classes / direct (optional, two-kernel path only; ignored by the single kernel): small-m route-output
// launches and the direct token-route reduce, both bit-identical.
bool gpu_wmma_expert_down(GgmlType type, const WmmaExpertJob* jobs, int n_jobs, const int32_t* route_tokens,
                          const float* route_weights, Q8Rows hq, int dim, int ff, float* out, int out_stride,
                          const GpuIqTables& tables, hipStream_t stream, float* y_routes = nullptr, int tokens = 0,
                          const WmmaJobClasses* classes = nullptr, const WmmaDirectReduce* direct = nullptr);
// Jobs per call of the two-kernel down path.
inline constexpr int kWmmaReduceMaxJobs = 512;

} // namespace dsv41
