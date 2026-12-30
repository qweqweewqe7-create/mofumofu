#pragma once
// Kernels for long inputs. Activations are FP16 rows and matrices run on the WMMA units.
#include "kernels.hpp"

namespace qx {
// Kernels the batches use. fast: kernels that give the same results bit for bit, only faster (MOFU_QWEN4_FAST_PREFILL=0
// turns them off).
// fp8: products in eight bits at twice the FP16 rate (MOFU_QWEN4_FP8=0: all in FP16, as before). The mixers in FP8 E4M3,
// the dense products (but those of the delta rule's gates, the router, keys, values and the indexer) in INT8 with the int8
// weights as they are (int8; MOFU_QWEN4_INT8=0: in FP8, which rounds the weights again: faster, less exact). fp8_experts:
// the routed and shared experts in FP8, in tiles of 128 routes (MOFU_QWEN4_FP8_EXPERTS=0: FP16).
struct PrefillMode {
    bool fast = true;
    bool fp8 = true, int8 = true, fp8_experts = true;
    bool eight() const { return fp8 || int8 || fp8_experts; }
};
PrefillMode prefill_mode_from_env(); // Read once per engine load.

// Rows in FP8 E4M3 for the products at twice the FP16 rate: q [rows][stride] codes, scale [rows][k / 256], value = code *
// scale. stride: a multiple of 16.
struct Fp8Rows {
    std::uint8_t* q = nullptr;
    float* scale = nullptr;
    int stride = 0, k = 0;
};
// out = the first out.k values of each of the M rows of x, x_stride values apart.
void launch_fp8_rows(hipStream_t, const uint16_t* x, int x_stride, const Fp8Rows& out, int M);
// y [M][stride] = w . x in FP32, as launch_gemm. parts > 1: part z of the rows of w and x (K values each) has its own y, z M
// stride values later.
void launch_gemm8(hipStream_t, Mat8 w, const Fp8Rows& x, float* y, int stride, int M, int K, int parts = 1);

// The mixer with FP8 products: launch_wide_mix_in also writes n8 [M][4 E]; launch_wide_mix from n8, low8 [M][256] scratch.
void launch_wide_mix_in8(hipStream_t, float* x, const float* b, const float* gamma, Mat8 inject, float* spread, float* next_spread, uint16_t* n,
                         const Fp8Rows& n8, int M, int E, float eps);
void launch_wide_mix8(hipStream_t, Mat8 down, Mat8 up, const Fp8Rows& n8, float* low, const Fp8Rows& low8, uint16_t* n, uint16_t* h, int M, int E);
// The same with int8 rows, a scale for 32 values: scale [rows][k / 32].
struct Int8Rows8 {
    std::int8_t* q = nullptr;
    float* scale = nullptr;
    int stride = 0, k = 0;
};
void launch_i8_rows(hipStream_t, const uint16_t* x, int x_stride, const Int8Rows8& out, int M);
void launch_gemm_i8(hipStream_t, Mat8 w, const Int8Rows8& x, float* y, int stride, int M, int K);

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
                        int M, int heads, int key_heads, float eps, bool fast = true);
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
// Experts with FP8 products, for the formats that have them (fp8_experts). Tiles of tile_rows (64 or 128) routes; h8: FP8
// rows of h; act8: FP8 rows of act [routes][ff].
bool fp8_experts(const Experts&);
// act8 rows [route][to.k] of the routes in tiles, from act [routes][to.k].
void launch_fp8_routes(hipStream_t, const Tile* tiles, int count, const int* order, const uint16_t* act, const Fp8Rows& to);
void launch_experts_up8(hipStream_t, const Experts&, const Tile* tiles, int count, int tile_rows, const int* order, const Fp8Rows& h8, uint16_t* act, int E);
void launch_experts_down8(hipStream_t, const Experts&, const Tile* tiles, int count, int tile_rows, const int* order, const Fp8Rows& act8, uint16_t* rows, int E);
// act[route] = silu(gate) * up in FP16, from the token's row of h.
void launch_wide_experts_up(hipStream_t, const Experts&, const Tile* tiles, int count, const int* order, const uint16_t* h, uint16_t* act, int E);
// rows[route] = down . act[route] in FP16, then out[m] = sum of the weighted rows of its routes.
void launch_wide_experts_down(hipStream_t, const Experts&, const Tile* tiles, int count, const int* order, const uint16_t* act, uint16_t* rows, int E);
void launch_wide_sum(hipStream_t, const uint16_t* rows, const float* weights, float* out, int M, int E, int routes, bool fast = true);
} // namespace qx
