#pragma once
// Kernels of a DFlash-2 drafter: a small transformer that fills in a whole block of tokens at once. Its layers read the
// target's residuals ("taps") as keys and values of the last 2048 positions, and the block's own rows without a mask.
//
//   n = rms(x) * w;  dyn = proj . n;  x += conv1(attn(conv0(n)));  the same again around a gated feed-forward layer
//   conv_s(v)[b][c] = sum_t (base[s][t][c] + dyn[b][s][t][c / group]) * v[b - t][c],  t = 0, 1, inside the block
//
// Reference: llama.cpp src/models/dflash.cpp.
#include "kernels.hpp"

namespace qx {
inline constexpr int kBlockRows = 8;       // Rows of a block: the last token, then masks.
inline constexpr int kBlockHead = 128;     // Values of an attention head.
inline constexpr int kTapCells = 2048;     // Positions a block can see, a ring.
inline constexpr int kBlockCells = kTapCells + 16; // The block's own keys and values lie behind the ring.
inline constexpr int kChoices = 16;        // Candidates of a row.
inline constexpr int kSelectorRank = 256;

struct BlockShape {
    int E, heads, kv_heads, ff, group;
    float eps;
};
// Mean of the residual streams of M rows, x [M][streams][E]. rows [M][stride] as floats or, if rows16 is not null, FP16.
void launch_tap(hipStream_t, const float* x, float* rows, std::uint16_t* rows16, int stride, int M, int E);

// Cache of all layers. k: [layers][kv][cells][128], v: [layers][kv][cells / 8][128][8]
struct BlockCache {
    std::uint16_t *k, *v;
};
// y [M][stride]: heads query heads (may be 0), then the key and the value heads. Norms and rotates queries and keys of the
// positions from pos on. Keys and values go to a layer of the cache: ring cells, or the block's own ones if `own`.
struct BlockNorms {
    const float *q, *k, *freqs;
};
void launch_block_store(hipStream_t, const BlockNorms&, const float* y, int stride, std::uint16_t* q, const BlockCache&, int layer, int pos, bool own,
                        int M, int heads, int kv_heads, float eps);
// Attention of the block at `pos` over ring positions lo .. pos - 1 and itself. scratch: block_scratch(kv_heads) floats.
std::size_t block_scratch(int heads, int kv_heads);
void launch_block_attn(hipStream_t, const BlockCache&, int layer, const std::uint16_t* q, float* scratch, Act* out, int pos, int lo, int window, int heads,
                       int kv_heads);

// out = conv0(n)
void launch_block_conv(hipStream_t, const float* n, const float* dyn, const float* base, Act* out, const BlockShape&);
// x += conv1(y) unless y is null; n = rms(x) * w
void launch_block_next(hipStream_t, float* x, const float* y, const float* dyn, const float* base, const float* w, float* n, Act* q, const BlockShape&);
// out = silu(gate) * up,  y [M][gate, up]
void launch_block_gate(hipStream_t, const float* y, Act* out, int M, int ff);

// Picks a token for each of `rows` rows from left to right. A candidate's score is its logit plus next[candidate] .
// (previous[token before] * gate[row]); both codebooks have int8 rows of 256 values and may be in host memory. The first
// row follows `anchor`. best: block_choice_scratch(n) floats a row. out: mapped.
constexpr std::size_t block_choice_scratch(int n) { return std::size_t((n + 255) / 256) + 2 * kChoices; }
void launch_block_choose(hipStream_t, const float* logits, float* scratch, const float* gate, Mat8 previous, Mat8 next, int anchor, Pick* out, int rows, int n);
} // namespace qx
