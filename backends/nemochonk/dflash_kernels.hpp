#pragma once
// HIP kernels of the NemoChonk DFlash-2 drafter. The contract, shapes and device layout are in dflash_policy.hpp.
//
// A draft is one eager launch (k_df2_embed_block: the round's step values and the block's input rows) and then a fixed
// sequence that a HIP graph can replay: every kernel after it reads the position, the window bounds and the anchor from the
// device Df2StepArgs. The context flush (committed target rows into the drafter's K/V) runs eagerly with explicit positions.
#include "dflash_policy.hpp"
#include "dflash_safetensors.hpp"
#include "../gemma4/kernels_fast.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <vector>

namespace nc::df2 {

using Act = g4::block_q8_1; // 32 activations: scale, scale * sum, int8

// Values of a draft round that a replayed graph reads on the device.
struct Df2StepArgs {
    std::int32_t pos;     // position of block row 0 (the anchor); context = positions < pos
    std::int32_t swa_lo;  // positions below this are not in the SWA rings (after a rewind)
    std::int32_t full_lo; // ... nor in the layer-4 ring
    std::int32_t anchor;  // token of block row 0
};
static_assert(sizeof(Df2StepArgs) == 16);

// One row's pick: the token, whether its scores were not finite, and the selector's confidence 1 / sum exp(s - s_max).
struct Pick {
    std::int32_t token;
    std::int32_t broken;
    float prob;
};
static_assert(sizeof(Pick) == 12);

// K/V of one layer. k [kv][stride][128], v [kv][stride / 8][128][8] (FP16). Context cells 0 .. cap - 1 are a ring (cell =
// position % cap), the block's own rows lie in cells cap .. cap + 15.
struct Df2Cache {
    std::uint16_t* k = nullptr;
    std::uint16_t* v = nullptr;
    int cap = 0, stride = 0;
};
struct Df2Norms {
    const float *q = nullptr, *k = nullptr; // [128]
    const double* freqs = nullptr;          // [64] NEOX inverse frequencies
};

// x[0] = bf16 row of the anchor (host-mapped), x[b >= 1] = the mask token's row (device F32). Writes *step = args first.
void launch_df2_embed_block(hipStream_t, const std::uint16_t* anchor_bf16, const float* mask_row, float* x, int B,
                            Df2StepArgs* step, Df2StepArgs args);

// Per-head RMSNorm of the query (heads > 0) and key heads of y [M][ystride] = [q heads..., k heads (8), v heads (8)], NEOX RoPE
// at positions pos + m unless !rope, FP16 queries to q [M][heads][128] and keys/values to the cache: ring cells (pos + m) % cap,
// or the own cells cap + m if own. pos comes from step->pos when step is not null.
void launch_df2_store(hipStream_t, const Df2Norms&, const float* y, int ystride, std::uint16_t* q, const Df2Cache&, int pos,
                      const Df2StepArgs* step, bool own, bool rope, int M, int heads, float eps);

// Block attention of B rows (24 query heads, 8 kv heads) over the layer's ring and the own block, into Act rows [B][3072 / 32].
// full: layer 4 (keys from step->full_lo on), else a sliding window of `window` with keys from step->swa_lo on. parts: the
// fixed grid (attn_parts(cap)); parts past the active tiles exit after writing an empty partial. scratch: dflash_layout().
void launch_df2_attn(hipStream_t, const Df2Cache&, const std::uint16_t* q, float* scratch, Act* out, int B, int parts, bool full,
                     int window, const Df2StepArgs* step);

// out = conv_0(n) as Act rows; n [B][3072], dyn [B][1536], base [2][4][3072].
void launch_df2_conv0(hipStream_t, const float* n, const float* dyn, const float* base, Act* out, int B);
// x += conv_1(y) unless y is null; then n = rms(x) * w (n may be null) and q = Act of it.
void launch_df2_next(hipStream_t, float* x, const float* y, const float* dyn, const float* base, const float* w, float* n, Act* q,
                     int B, float eps);
// out = silu(gate) * up as Act rows, y [B][gate 12288, up 12288].
void launch_df2_gate(hipStream_t, const float* y, Act* out, int B);

// FP16 tap staging rows [M][15360] -> Act [M][480].
void launch_df2_quantize_taps(hipStream_t, const std::uint16_t* taps, Act* out, int M);

// Candidate selection over `rows` logit rows [rows][vocab]: top-32 of each row, then left to right score = logit +
// succ[c] . (pred[prev] * gate[row]) (selector) or the logit alone, prev = step->anchor then the pick. Codebooks: int8 q
// [vocab][256] and FP16 scales [vocab][8], host-mapped. scratch: choice_stride(vocab) floats a row. out: host-mapped.
struct Df2Codebooks {
    const std::int8_t *pred_q = nullptr, *succ_q = nullptr;
    const std::uint16_t *pred_d = nullptr, *succ_d = nullptr;
};
void launch_df2_select(hipStream_t, const float* logits, float* scratch, const float* gate, const Df2Codebooks&, bool selector,
                       const Df2StepArgs* step, Pick* out, int rows, int vocab);

// ---- Loading (host) ---------------------------------------------------------------------------------------------------
// The weight part of `L` (offsets fc .. head, L.weight_bytes bytes) built from the BF16 file on `threads` threads: matrices in
// `quant` (q/k/v rows joined, gate/up rows joined), the selector gate Q8_0, norms and conv bases F32, the RoPE frequencies, the
// mask token's embedding row (mask_bf16, the target's token_embd row) and, if L has one, a Q4_0 copy of the target head
// (output_bf16 [vocab][3072]). Host code here builds without -ffast-math, as the CPU references in dflash_policy.hpp expect.
std::vector<std::uint8_t> build_df2_weights(const DflashWeights& w, const DflashConfig& c, const DflashLayout& L, DraftQuant quant,
                                            const std::uint16_t* output_bf16, const std::uint16_t* mask_bf16, unsigned threads);
// Both codebooks as int8 rows [vocab][256] and FP16 scales [vocab][8] (quantize_codebook_row_q8).
void build_df2_codebooks(const DflashWeights& w, std::int8_t* pred_q, std::uint16_t* pred_d, std::int8_t* succ_q,
                         std::uint16_t* succ_d, std::size_t vocab, unsigned threads);

} // namespace nc::df2
