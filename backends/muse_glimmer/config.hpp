#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mg {

struct MuseConfig {
    int32_t n_layers = 52;
    int32_t n_embd = 6656;
    int32_t n_ff = 19968;
    int32_t n_head = 32;
    int32_t n_head_kv = 2;
    int32_t head_dim = 128;
    int32_t n_vocab = 202048;
    int32_t swa_window = 2048;
    float   rms_eps = 1e-5f;
    float   post_norm_eps = 1e-8f;
    float   rope_freq_base = 500000.0f;
    float   logit_scale = 0.1961161345243454f;
    float   final_logit_softcap = 20.0f;
    std::vector<uint8_t> is_swa;   // 1 = SWA (with NORM RoPE), 0 = Global (NoPE)

    bool is_swa_layer(int32_t il) const {
        return il >= 0 && il < static_cast<int32_t>(is_swa.size()) && is_swa[il] != 0;
    }
    bool uses_rope(int32_t il) const { return is_swa_layer(il); }
    // Cache slots of a layer. A chunk is stored before its rows attend, so an SWA ring needs `chunk` slots on top of the
    // window, or the chunk overwrites keys its first rows still read. At least 8: the verify rows of a draft step.
    int32_t kv_cap(int32_t il, int32_t max_ctx, int32_t chunk) const {
        return is_swa_layer(il) ? std::min(max_ctx, swa_window + std::max(chunk, 8)) : max_ctx;
    }
    int32_t n_swa_layers() const {
        int32_t c = 0;
        for (uint8_t v : is_swa) c += (v != 0);
        return c;
    }
    int32_t n_global_layers() const { return n_layers - n_swa_layers(); }
};

struct MuseRankShard {
    int32_t q_head_start = 0;
    int32_t q_head_count = 32;
    int32_t ff_start = 0;
    int32_t ff_count = 19968;
    int32_t vocab_start = 0;
    int32_t vocab_count = 202048;
};

struct MuseTPPlan {
    int32_t n_ranks = 1;
    MuseRankShard rank[2];

    static MuseTPPlan make_single(const MuseConfig & cfg) {
        MuseTPPlan p{};
        p.n_ranks = 1;
        p.rank[0] = {0, cfg.n_head, 0, cfg.n_ff, 0, cfg.n_vocab};
        return p;
    }

    // Replicated attention work (K/V projection, QK-norm/RoPE of the 2 KV heads, KV store, per-split
    // softmax bookkeeping) expressed in Q-head equivalents per head of the model: both ranks pay it in full,
    // so the small rank must take FEWER heads than ratio_small. Fitted to the PROFILE=1 balance of
    // 9060 XT + 9070 XT (balanced r0 attention share 27.6-29.8 % at ratio_small 0.333 -> R ~ 0.16 * n_head).
    static constexpr double kAttnReplicatedHeads = 0.16;

    // Q-head share of rank 0 that equalises (R + h0) / s0 = (R + H - h0) / s1 with s0 / s1 = ratio / (1 - ratio):
    //   h0 = ratio * H - (1 - 2 * ratio) * R  (ratio 0.5 -> H / 2; ratio 1/3 -> 8.96 of 32).
    static double balanced_q_heads0(const MuseConfig & cfg, double ratio_small) {
        const double H = cfg.n_head;
        return ratio_small * H - (1.0 - 2.0 * ratio_small) * kAttnReplicatedHeads * H;
    }

    // q_heads0 must be even: wo is column-sharded along q_dim and every shard boundary must sit on a 256-element
    // Q4_K superblock (2 heads x 128). 9 heads (1152 columns = 4.5 superblocks) cannot be expressed.
    static bool valid_q_heads0(const MuseConfig & cfg, int32_t q0) {
        return q0 >= 2 && q0 <= cfg.n_head - 2 && ((q0 * cfg.head_dim) % 256) == 0;
    }
    static bool valid_ff0(const MuseConfig & cfg, int32_t ff0) {
        return ff0 >= 256 && ff0 <= cfg.n_ff - 256 && (ff0 % 256) == 0;
    }

    // Asymmetric or symmetric TP2 split. Attention (q heads), FFN (ff rows) and LM head (vocab rows) are
    // balanced independently: K/V are replicated on both ranks, so attention needs a smaller r0 share than
    // the FFN, whose work is purely proportional to ff_count.
    // All Q-projection and FFN dimensions stay exact multiples of 256 (Q4_K superblock size).
    // rank 0 = small/secondary GPU (e.g., RX 9060 XT), rank 1 = large/primary GPU (e.g., RX 9070 XT).
    // ratio_small = bw_small / (bw_small + bw_large), default ~0.333 for 9060 XT + 9070 XT.
    // q_heads0 / ff0 > 0 override the derived split (must satisfy valid_q_heads0 / valid_ff0; else ignored).
    static MuseTPPlan make_tp2(const MuseConfig & cfg, double ratio_small = 1.0 / 3.0,
                               int32_t q_heads0 = 0, int32_t ff0_override = 0) {
        MuseTPPlan p{};
        p.n_ranks = 2;
        if (ratio_small < 0.15) ratio_small = 0.15;
        if (ratio_small > 0.55) ratio_small = 0.55;

        // Q heads in pairs (2 * 128 = 256 dims = one Q4_K superblock of wo columns).
        // ratio 0.333, 32 heads: balanced 8.96 -> 4 pairs = 8 heads (1024) on small, 24 heads (3072) on large.
        int32_t q_pairs = cfg.n_head / 2;
        int32_t q0_pairs = static_cast<int32_t>(balanced_q_heads0(cfg, ratio_small) / 2.0 + 0.5);
        if (q0_pairs < 1) q0_pairs = 1;
        if (q0_pairs > q_pairs - 1) q0_pairs = q_pairs - 1;
        int32_t q0 = q0_pairs * 2;
        if (q_heads0 > 0 && valid_q_heads0(cfg, q_heads0)) q0 = q_heads0;
        int32_t q1 = cfg.n_head - q0;

        // FFN: n_ff / 256 blocks (78 blocks for 19968). Default 25/53 (6400 = 32.05 %) for 9060/9070:
        // measured balance is 31.6 % on decode and ~35 % on prefill; decode wins the tie (6656 would add
        // ~+0.5 ms/token of r0 FFN time to save ~3 ms per 512-token prefill chunk). A/B with MOFU_MUSE_FF0.
        int32_t ff_blocks = cfg.n_ff / 256;
        int32_t ff0_blocks = static_cast<int32_t>(ff_blocks * ratio_small * 0.96 + 0.5);
        if (ff0_blocks < 1) ff0_blocks = 1;
        if (ff0_blocks > ff_blocks - 1) ff0_blocks = ff_blocks - 1;
        int32_t ff0 = ff0_blocks * 256;
        if (ff0_override > 0 && valid_ff0(cfg, ff0_override)) ff0 = ff0_override;
        int32_t ff1 = cfg.n_ff - ff0;

        // Vocab: round to 256 rows.
        int32_t v0 = static_cast<int32_t>((cfg.n_vocab * ratio_small * 0.95) / 256.0 + 0.5) * 256;
        if (v0 < 256) v0 = 256;
        if (v0 > cfg.n_vocab - 256) v0 = cfg.n_vocab - 256;
        int32_t v1 = cfg.n_vocab - v0;

        p.rank[0] = {0, q0, 0, ff0, 0, v0};
        p.rank[1] = {q0, q1, ff0, ff1, v0, v1};
        return p;
    }
};

} // namespace mg
