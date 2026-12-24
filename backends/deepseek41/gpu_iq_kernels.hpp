#pragma once

#include "gguf.hpp"
#include "hip_common.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <span>

namespace dsv41 {

struct GpuIqTables {
    HipBuffer iq2s;    // uint64_t[1024]
    HipBuffer iq2xxs;  // uint64_t[256]
    HipBuffer iq2xs;   // uint64_t[512]
    HipBuffer iq3xxs;  // uint32_t[256]
    HipBuffer iq1s;    // uint64_t[2048]

    void init();
};

// RDNA4 wave32 GEMV for all 6 MoE routed-expert quant types:
// IQ2_S, IQ2_XXS, IQ3_XXS, IQ1_S, IQ2_XS, Q2_K.
// Computes y[rows] = scale * (W[rows, cols] * x[cols]) (+ y if accumulate).
void gpu_gemv_iq(GgmlType type, const void* W, const float* x, float* y,
                 int rows, int cols, float scale, bool accumulate,
                 const GpuIqTables& tables, hipStream_t stream);

// Fused expert gate/up: out[r] = silu(min(Wg x, limit)) * clamp(Wu x, -limit, limit) in one launch
// (gate and up of the same type and shape). Same results as 2x gpu_gemv_iq + gpu_clamped_swiglu.
// Returns false (nothing launched) for unsupported types.
bool gpu_gemv_iq_swiglu(GgmlType type, const void* W_gate, const void* W_up, const float* x, float* out,
                        int rows, int cols, float limit, const GpuIqTables& tables, hipStream_t stream);

// Batched experts of one layer (same type and shape), one launch each, blockIdx.y = expert:
inline constexpr int kIqMaxBatch = 16;
struct IqBatch {
    const uint8_t* w[kIqMaxBatch];
    const uint8_t* w2[kIqMaxBatch];
    float scale[kIqMaxBatch];
    int x_stride;
    int y_stride;
};

// One coherent mapped job is published by the decode thread per layer and fetched to VRAM.
struct alignas(64) IqFfnJob {
    const uint8_t* expert[kIqMaxBatch];
    float weight[kIqMaxBatch];
    int32_t count;
};
static_assert(sizeof(IqFfnJob) == 256);

void gpu_iq_job_fetch(const IqFfnJob* mapped_job, IqFfnJob* device_job, hipStream_t stream);
// Capture with a fixed cap. The job's count may vary from zero to cap on each replay. A null expert[e]
// (e < count) is skipped by the SwiGLU and down job kernels: its act / y rows are left untouched.
bool gpu_gemv_iq_swiglu_job(GgmlType type, const IqFfnJob* job, size_t up_offset, int cap,
                            const float* x, float* out, int rows, int cols, float limit,
                            const GpuIqTables& tables, hipStream_t stream);
// A single routed expert accumulates into rows_y[0] (shared). Multiple experts write rows 1..count.
bool gpu_gemv_iq_down_job(GgmlType type, const IqFfnJob* job, size_t down_offset, int cap,
                          const float* x, float* rows_y, int rows, int cols,
                          const GpuIqTables& tables, hipStream_t stream);
void gpu_sum_rows_job_f32(float* dst, const float* src, const IqFfnJob* job, int len, hipStream_t stream);

// out[e * rows + r] = gate/up SwiGLU of expert e on the shared x (as gpu_gemv_iq_swiglu).
// Returns false (nothing launched) for unsupported types or n outside [1, kIqMaxBatch].
bool gpu_gemv_iq_swiglu_batch(GgmlType type, const void* const* W_gate, const void* const* W_up, int n,
                              const float* x, float* out, int rows, int cols, float limit,
                              const GpuIqTables& tables, hipStream_t stream);

// y[e * rows + r] = scale[e] * (W_e x_e)[r] with x_e = x + e * cols (as gpu_gemv_iq, no accumulate).
bool gpu_gemv_iq_batch(GgmlType type, const void* const* W, const float* scale, int n, const float* x, float* y,
                       int rows, int cols, const GpuIqTables& tables, hipStream_t stream);

struct IqLaneLayer {
    GgmlType gate, down;
    size_t up_offset, down_offset;
};

// The owner keeps x, y and the device scratch live until the chain has drained.
class IqLaneChain {
public:
    IqLaneChain() = default;
    ~IqLaneChain();
    IqLaneChain(const IqLaneChain&) = delete;
    IqLaneChain& operator=(const IqLaneChain&) = delete;

    static bool supports(GgmlType type);
    static size_t device_bytes();
    void init(std::span<const IqLaneLayer> layers, int max_experts, int rows, int hidden, float limit,
              const GpuIqTables& tables, const float* mapped_x, float* mapped_y,
              float* x, float* act, float* y, unsigned wait_ms = 25);
    void begin();
    void submit(unsigned layer, const uint8_t* const* experts, const float* weights, int count);
    bool wait(unsigned layer);
    bool finish();
    void cancel() noexcept;
    bool active() const { return active_; }

private:
    HipPinnedBuffer mailbox_;
    HipBuffer work_;
    hipStream_t stream_ = nullptr;
    hipGraphExec_t exec_ = nullptr;
    unsigned layer_count_ = 0;
    int device_ = -1;
    bool active_ = false;
};

inline constexpr int kIqTokenTile = 4;
struct IqExpertTile {
    const uint8_t* weights[3];
    int offset;
    int count;
};

enum class IqProjection { Gate, Up, Down, SwiGLU };
// Each device tile names one expert and up to kIqTokenTile consecutive packed token rows.
void gpu_iq_expert_tiles(GgmlType type, const IqExpertTile* tiles, int n_tiles, IqProjection projection,
                          const float* x, float* y, int rows, int cols, float limit,
                          const GpuIqTables& tables, hipStream_t stream);

} // namespace dsv41
