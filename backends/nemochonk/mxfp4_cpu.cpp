#include "mxfp4_cpu.hpp"

#include <algorithm>

namespace nc {
namespace {

void project_tile(const Mxfp4CpuOps& ops, const block_mxfp4* w, const Q8Block32* const* x,
                  float* const* y, int nt, int cols) {
    if (ops.gemm_nt) {
        ops.gemm_nt(w, x, y, nt, QK_MXFP4, cols);
    } else {
        for (int t = 0; t < nt; ++t) ops.gemv(w, x[t], y[t], QK_MXFP4, cols);
    }
}

} // namespace

void run_expert_mxfp4_batch_cpu(
    const Mxfp4CpuOps& ops, const block_mxfp4* up, const block_mxfp4* down,
    const Q8Block32* x, float* tile, Q8Block32* hidden, float* partial,
    const int* tokens, const float* weights, int count, int latent, int ff, float clamp) {
    // Keep a 32-row weight tile hot across the entire bucket and pass up to 32 tokens
    // per call to gemm_nt so AVX-512 unpacks each MXFP4 weight row ONCE across all tokens
    // (bit-identical per-token accumulation to the 4-token path).
    constexpr int rows = QK_MXFP4;
    constexpr int kMaxBatch = 32;
    const int nx = latent / rows, nh = ff / rows;
    float extra_tiles[kMaxBatch - 1][rows];
    float* up_out[kMaxBatch];
    up_out[0] = tile;
    for (int t = 1; t < kMaxBatch; ++t) up_out[t] = extra_tiles[t - 1];
    const Q8Block32* x_ptrs[kMaxBatch];
    float* y_ptrs[kMaxBatch];
    for (int r = 0; r < ff; r += rows) {
        for (int j = 0; j < count; j += kMaxBatch) {
            const int nt = std::min(kMaxBatch, count - j);
            for (int t = 0; t < nt; ++t) x_ptrs[t] = x + tokens[j + t] * nx;
            project_tile(ops, up + r * nx, x_ptrs, up_out, nt, latent);
            for (int t = 0; t < nt; ++t) {
                float* h = up_out[t];
                for (int i = 0; i < rows; ++i) h[i] = relu_clamp_sqr(h[i], clamp);
                quantize_f32_to_q8_32(h, hidden + (j + t) * nh + r / rows, rows);
            }
        }
    }
    for (int r = 0; r < latent; r += rows) {
        for (int j = 0; j < count; j += kMaxBatch) {
            const int nt = std::min(kMaxBatch, count - j);
            for (int t = 0; t < nt; ++t) {
                x_ptrs[t] = hidden + (j + t) * nh;
                y_ptrs[t] = partial + (j + t) * latent + r;
            }
            project_tile(ops, down + r * nh, x_ptrs, y_ptrs, nt, ff);
            for (int t = 0; t < nt; ++t) {
                for (int i = 0; i < rows; ++i) y_ptrs[t][i] *= weights[j + t];
            }
        }
    }
}

} // namespace nc
