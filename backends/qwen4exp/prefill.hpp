#pragma once
// Kernels for long inputs. Activations are FP16 rows and matrices run on the WMMA units.
#include "kernels.hpp"

namespace qx {
// y[m][row] = w . x[m] in FP32, for FP16 rows x of width K.
void launch_gemm(hipStream_t, Mat8 w, const uint16_t* x, float* y, int M, int K);
// The same with FP16 weights.
// The same for rows as they are in the file, with `stride` values between the rows of y.
void launch_gemm(hipStream_t, std::uint32_t ggml_type, const void* w, int rows, const uint16_t* x, float* y, int stride, int M, int K);
void launch_gemm16(hipStream_t, const uint16_t* w, int rows, const uint16_t* x, float* y, int M, int K);

// Mixer. In: x += b * spread unless b is null, n = rms(x) * gamma for each stream. The four inject rows (unless empty) give the
// spread of the block that follows, [M][4][4]; it may not lie where the old one is.
void launch_wide_mix_in(hipStream_t, float* x, const float* b, const float* gamma, Mat8 inject, float* spread, float* next_spread, uint16_t* n,
                        int M, int E, float eps);
// h = mean over the streams of n * sigmoid(up . silu(down . n / 4)). Scratch: low [4][M][down.rows], low16
// [M][down.rows].
void launch_wide_mix(hipStream_t, Mat8 down, Mat8 up, const uint16_t* n, float* low, uint16_t* low16, uint16_t* h, int M, int E);

// Linear attention over M tokens that stay. convolved: [M rounded up to 16][channels + 128 heads] scratch.
void launch_wide_linear(hipStream_t, const Linear&, const Step*, const float* qkvz, const float* gates, float* convolved, uint16_t* out,
                        int M, int heads, int key_heads, float eps);
// n-gram layer. key, value: products of the embeddings. rows: [M][4][E + 1] scratch.
void launch_wide_ngram(hipStream_t, const Step*, float* x, const float* key, const float* value, const float* norm_key,
                       const float* norm_query, const float* norm_conv, const float* conv, float* rows, float* ring, int M, int E, float eps);
// The four streams of rows first .. first + count become the embeddings in host memory.
void launch_image_rows(hipStream_t, const float* rows, float* x, int streams, int first, int count, int E);
void launch_to16(hipStream_t, const float* x, uint16_t* y, std::size_t count);
// rms norm of rows, times w, in FP16.
void launch_norm16(hipStream_t, const float* x, const float* w, uint16_t* y, int M, int K, float eps);

// Picks the experts of each row of logits [M][experts + 1]. ids [M][top], weights [M][top + 1].
void launch_wide_routes(hipStream_t, const float* logits, int* ids, float* weights, int M, int experts, int top);
// Rows of one expert that share its weights: rows order[first .. first + count) of the routes.
struct Tile {
    std::uint64_t record; // Device address of the expert, 0: the shared one.
    int first, count;
};
inline constexpr int kTileRows = 64;
// act[route] = silu(gate) * up in FP16, from the token's row of h.
void launch_wide_experts_up(hipStream_t, const Experts&, const Tile* tiles, int count, const int* order, const uint16_t* h, uint16_t* act, int E);
// rows[route] = down . act[route] in FP16, then out[m] = sum of the weighted rows of its routes.
void launch_wide_experts_down(hipStream_t, const Experts&, const Tile* tiles, int count, const int* order, const uint16_t* act, uint16_t* rows, int E);
void launch_wide_sum(hipStream_t, const uint16_t* rows, const float* weights, float* out, int M, int E, int routes);
} // namespace qx
