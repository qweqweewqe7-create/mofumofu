#pragma once
// GPU kernels of the vision encoders. Activations and weights meet in FP16 WMMA products accumulated in FP32; the
// residual stream stays FP32. Matrices are row-major with row strides given in elements.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace rdna4::vision {
// Geglu multiplies: weight rows alternate between kGateBlock gates and as many partners, y holds half the columns.
enum class Activation : int { None, GeluTanh, GeluErf, Geglu };
enum class Output : int { Half, Add, Float }; // Store FP16, add to an FP32 matrix, store FP32.

inline constexpr int kDepthAlign = 32;   // The inner dimension of gemm(), zero-padded.
inline constexpr int kHeadAlign = 16;    // Head width inside attention(), zero-padded.
inline constexpr int kGateBlock = 16;
inline constexpr int kQueryBlock = 256;  // Rows of the split Q, K and V are allocated in multiples of this.

struct Patches {
    int nx{}, ny{};       // Token grid; patches follow in merge x merge groups, token by token.
    int merge{};
    int patch{};          // Pixels per side.
    int width{};          // Row width of the encoder.
    int position_side{};
    float scale[3]{}, shift[3]{}; // pixel * scale + shift
};
// x[n] = patch pixels * weight + bias + the learned position grid, interpolated with aligned corners.
void patch_embed(hipStream_t, const std::uint8_t* rgb, const float* weight, const float* bias, const float* positions,
                 float* x, const Patches&);
// The same with one learned position per column and one per line, and no bias.
void patch_embed_axes(hipStream_t, const std::uint8_t* rgb, const float* weight, const float* columns, const float* lines,
                      float* x, const Patches&);
// h = (x - mean) / sqrt(variance + eps) * weight + bias, per row.
void layer_norm(hipStream_t, const float* x, const float* weight, const float* bias, _Float16* h, int rows, int width,
                float eps);
// rms(v) = v / sqrt(mean(v^2) + eps), per row. h = rms(x) * weight.
void rms_norm(hipStream_t, const float* x, const float* weight, _Float16* h, int rows, int width, float eps);
// x += rms(y) * after, then h = rms(x) * before.
void residual_rms(hipStream_t, const float* y, const float* after, float* x, const float* before, _Float16* h, int rows,
                  int width, float eps);
// h[t] = rms((mean of x over the token's patches * sqrt(width) - shift) * scale).
void pool_rms(hipStream_t, const float* x, const float* shift, const float* scale, _Float16* h, int tokens, int patches,
              int width, float eps);
// y[m][n] = act(sum_k x[m][k] * w[n][k] + bias[n]); depth is a multiple of kDepthAlign, columns of 8.
void gemm(hipStream_t, const _Float16* x, int x_stride, const _Float16* w, const float* bias, void* y, int y_stride,
          int rows, int columns, int depth, Output, Activation);
// Splits qkv rows into heads: q, k [head][n][padded head width] with 2D rotary positions, v [head][d][n].
// rotary holds cos, sin for [position][head / 4]; the first half of the pairs turns by the row, the second by the column.
void split_heads(hipStream_t, const _Float16* qkv, const float* rotary, _Float16* q, _Float16* k, _Float16* v, int nx,
                 int rows, int row_capacity, int heads, int head);
// For Gemma: Q and K are RMS-normalized per head and scaled, V only normalized; the first half of a head turns by the
// column, the second by the row. Elements of q and k are stored in the order of their rotary pairs.
void split_heads_rms(hipStream_t, const _Float16* qkv, const float* q_scale, const float* k_scale, const float* rotary,
                     _Float16* q, _Float16* k, _Float16* v, int nx, int merge, int rows, int row_capacity, int heads,
                     int head, float eps);
// Full attention over all rows, softmax(q . k / divisor); out[n][heads * head].
void attention(hipStream_t, const _Float16* q, const _Float16* k, const _Float16* v, _Float16* out, int rows,
               int row_capacity, int heads, int head, float divisor);
} // namespace rdna4::vision
