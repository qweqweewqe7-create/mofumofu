#pragma once
// DFlash-2 block drafter for Muse-Glimmer-1.5-30B: the CPU half (no HIP types, so the CPU test builds it).
//
// Drafter (GGUF general.architecture = dflash, 5 layers of hidden 6656, Q4_K + BF16 + F32):
//   context   taps = Muse residual stream x after layers target_layers[k] - 1 (GGUF target_layers name the INPUT of
//             a layer, so [2, 14, 26, 38, 50] are the outputs of 0-based layers 1, 13, 25, 37, 49), concatenated in
//             list order -> fc (33280 -> 6656) -> RMSNorm(enc.output_norm) -> per layer K = rope(k_norm(wk x)),
//             V = wv x -> FP16 ring slot pos % kRingSlots. Only COMMITTED rows enter the ring, so a rejected draft
//             leaves nothing to roll back.
//   block     B rows at positions s .. s + B - 1 (s = position of the anchor, the pending target prediction):
//             embd[anchor], embd[mask] x (B - 1) (raw token_embd rows, no embedding norm) and per layer
//               xn = rms(h, attn_norm); dyn = attn_conv_proj xn; xc = conv(xn, dyn, side 0)
//               q, k, v = wq / wk / wv xc; q, k: per-head RMSNorm + NEOX RoPE (rotate_half, base 500000)
//               non-causal attention over the ring (sliding window 2048 per query) + all B block keys
//               h += conv(wo attn, dyn, side 1)
//               xn = rms(h, ffn_norm); dyn = ffn_conv_proj xn; xc = conv(xn, dyn, side 0)
//               h += conv(down(silu(gate xc) * up xc), dyn, side 1)
//             fn = rms(h, output_norm); logits = Muse output.weight fn (raw: the drafter GGUF has no logit scale /
//             softcap, so the selector sees the plain head products, as llama.cpp's DFlash2 graph does)
//   selector  rows 1 .. B - 1: top-16 logits, score_j = logit_j + succ[c_j] . (pred[prev] * (selector_hidden fn)),
//             greedy left-to-right walk starting at prev = anchor; prob = 1 / sum_j exp(score_j - score_max)
//
// Dynamic conv (conv_kernel_size 2, conv_group_size 16, groups = 6656 / 16 = 416, conv_proj rows = 2 * 2 * 416 = 1664):
//   dyn[b] = [side][tap][group], base = [side][tap][channel] (GGUF ne = {6656, 2, 2})
//   conv(x, side)[b][c] = sum_{tap < 2, b - tap >= 0} (base[side][tap][c] + dyn[b][side][tap][c / 16]) * x[b - tap][c]
// i.e. causal along the block's own rows (row 0 sees only itself), no context rows.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mg::dfl {

inline constexpr int kMaxBlock = 16;      // block rows the kernels support (GGUF block_size)
inline constexpr int kVerifyRowsMax = 8;  // verify window rows; covered by the minimum slack of Muse's SWA KV ring (kv_cap)
inline constexpr int kRingSlots = 2048;   // drafter context K/V slots per layer (>= window - 1 + 1)
inline constexpr int kTopK = 16;          // selector candidates per row (selector_top_k)
inline constexpr int kTopBlocks = 64;     // GPU partial top-k blocks per row and rank (host merges)
inline constexpr int kDefaultBlock = 8;   // MOFU_MUSE_DFLASH_BLOCK default: anchor + 7 masks = one 8-row verify
inline constexpr double kDefaultConf = 0.5;

// Metadata accessor (GGUF in the engine, a map in the CPU test). Missing keys return nullopt / empty.
struct MetaSource {
    std::function<std::optional<std::int64_t>(const std::string &)> i64;
    std::function<std::optional<double>(const std::string &)> f64;
    std::function<std::optional<bool>(const std::string &)> boolean;
    std::function<std::vector<std::int64_t>(const std::string &)> i64_arr;
    std::function<std::string(const std::string &)> str;
};

// The target the drafter must fit (Muse-Glimmer's MuseConfig values).
struct TargetShape {
    int n_layers = 52;
    int n_embd = 6656;
    std::int64_t n_vocab = 202048;
};

struct DflashConfig {
    int n_layers = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, value_dim = 0;
    bool causal = false;
    int window = 0;
    float rope_base = 0.0f, eps = 0.0f;
    int block_size = 0, conv_kernel = 0, conv_group = 0, selector_rank = 0, selector_top_k = 0;
    std::vector<int> target_layers;   // as stored in the GGUF: the input of layer t (= output of layer t - 1)
    std::int32_t mask_token = -1;

    int groups() const { return conv_group > 0 ? n_embd / conv_group : 0; }
    int conv_proj_rows() const { return 2 * conv_kernel * groups(); }
    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }
    int n_taps() const { return static_cast<int>(target_layers.size()); }
    int fc_in() const { return n_taps() * n_embd; }

    // 0-based Muse layer whose output is tap k.
    int tap_after_layer(int k) const { return target_layers.at(static_cast<size_t>(k)) - 1; }
    // Per Muse layer: the tap index its output feeds, or -1.
    std::vector<int> tap_slots(int target_layers_n) const {
        std::vector<int> s(static_cast<size_t>(std::max(target_layers_n, 0)), -1);
        for (int k = 0; k < n_taps(); ++k) {
            const int il = tap_after_layer(k);
            if (il >= 0 && il < target_layers_n) s[static_cast<size_t>(il)] = k;
        }
        return s;
    }

    static DflashConfig parse(const MetaSource & m) {
        auto need_i = [&](const char * key) -> std::int64_t {
            const auto v = m.i64(key);
            if (!v) throw std::invalid_argument(std::string("DFlash-2: missing GGUF key ") + key);
            return *v;
        };
        auto need_f = [&](const char * key) -> double {
            const auto v = m.f64(key);
            if (!v) throw std::invalid_argument(std::string("DFlash-2: missing GGUF key ") + key);
            return *v;
        };
        const std::string arch = m.str("general.architecture");
        if (arch != "dflash")
            throw std::invalid_argument("DFlash-2: general.architecture is '" + arch + "', expected 'dflash'");
        DflashConfig c;
        c.n_layers = static_cast<int>(need_i("dflash.block_count"));
        c.n_embd = static_cast<int>(need_i("dflash.embedding_length"));
        c.n_ff = static_cast<int>(need_i("dflash.feed_forward_length"));
        c.n_head = static_cast<int>(need_i("dflash.attention.head_count"));
        c.n_head_kv = static_cast<int>(need_i("dflash.attention.head_count_kv"));
        c.head_dim = static_cast<int>(m.i64("dflash.attention.key_length").value_or(c.n_head > 0 ? c.n_embd / c.n_head : 0));
        c.value_dim = static_cast<int>(m.i64("dflash.attention.value_length").value_or(c.head_dim));
        c.causal = m.boolean("dflash.attention.causal").value_or(false);
        c.window = static_cast<int>(m.i64("dflash.attention.sliding_window").value_or(0));
        c.rope_base = static_cast<float>(m.f64("dflash.rope.freq_base").value_or(10000.0));
        c.eps = static_cast<float>(need_f("dflash.attention.layer_norm_rms_epsilon"));
        c.block_size = static_cast<int>(need_i("dflash.block_size"));
        c.conv_kernel = static_cast<int>(need_i("dflash.conv_kernel_size"));
        c.conv_group = static_cast<int>(need_i("dflash.conv_group_size"));
        c.selector_rank = static_cast<int>(need_i("dflash.selector_rank"));
        c.selector_top_k = static_cast<int>(need_i("dflash.selector_top_k"));
        for (const auto v : m.i64_arr("dflash.target_layers")) c.target_layers.push_back(static_cast<int>(v));
        c.mask_token = static_cast<std::int32_t>(m.i64("tokenizer.ggml.mask_token_id").value_or(-1));
        // A per-layer pattern that is not all-SWA would need a dense drafter cache: reject it explicitly.
        if (const auto pat = m.i64_arr("dflash.attention.sliding_window_pattern"); !pat.empty())
            for (const auto v : pat)
                if (v == 0) throw std::invalid_argument("DFlash-2: only an all-sliding-window drafter is supported");
        return c;
    }

    // Throws std::invalid_argument with the first mismatch against what the Muse kernels implement.
    void validate(const TargetShape & t) const {
        auto fail = [](const std::string & what) { throw std::invalid_argument("DFlash-2: " + what); };
        if (n_layers < 1 || n_layers > 16) fail("block_count must be 1..16");
        if (n_embd != t.n_embd) fail("embedding_length " + std::to_string(n_embd) + " != target " + std::to_string(t.n_embd));
        if (head_dim != 128 || value_dim != 128) fail("key/value length must be 128");
        if (n_head < 1 || n_head_kv < 1 || n_head % n_head_kv != 0) fail("head_count must be a multiple of head_count_kv");
        if ((q_dim() % 256) != 0 || (kv_dim() % 256) != 0) fail("q/kv dims must be multiples of 256 (Q4_K rows)");
        if (n_ff <= 0 || (n_ff % 256) != 0) fail("feed_forward_length must be a positive multiple of 256");
        if ((n_embd % 256) != 0) fail("embedding_length must be a multiple of 256");
        if (causal) fail("a causal drafter block is not supported (attention.causal must be false)");
        if (window < 1 || window > kRingSlots) fail("sliding_window must be 1.." + std::to_string(kRingSlots));
        if (!(eps > 0.0f) || !(rope_base > 0.0f)) fail("rms epsilon and rope base must be positive");
        if (block_size < 2 || block_size > kMaxBlock) fail("block_size must be 2.." + std::to_string(kMaxBlock));
        if (conv_kernel != 2) fail("conv_kernel_size must be 2");
        if (conv_group < 1 || n_embd % conv_group != 0 || (n_embd / conv_group) < 1) fail("conv_group_size must divide the hidden size");
        if (selector_rank != 256) fail("selector_rank must be 256");
        if (selector_top_k != kTopK) fail("selector_top_k must be " + std::to_string(kTopK));
        if (target_layers.empty() || target_layers.size() > 8) fail("target_layers must hold 1..8 layers");
        for (size_t i = 0; i < target_layers.size(); ++i) {
            const int v = target_layers[i];
            if (v < 1 || v > t.n_layers - 1)
                fail("target layer " + std::to_string(v) + " is not a layer input inside the target's " +
                     std::to_string(t.n_layers) + " layers");
            if (i && v <= target_layers[i - 1]) fail("target_layers must ascend");
        }
        if (mask_token < 0 || mask_token >= t.n_vocab) fail("tokenizer.ggml.mask_token_id is missing or outside the target vocabulary");
        if ((static_cast<std::int64_t>(fc_in()) % 256) != 0) fail("fc input width must be a multiple of 256");
    }
};

// Session switches (environment). Malformed values throw std::invalid_argument.
struct DflashOptions {
    int block = kDefaultBlock;   // MOFU_MUSE_DFLASH_BLOCK: block rows (anchor + block - 1 masks), 2..min(16, GGUF block_size)
    double conf = kDefaultConf;  // MOFU_MUSE_DFLASH_CONF: window keeps drafts while the running product of probs >= conf (0 = all)
    bool selector = true;        // MOFU_MUSE_DFLASH_SELECTOR=0: plain head argmax instead of the selector walk
    bool graph = true;           // MOFU_MUSE_DFLASH_GRAPH=0: eager drafter body instead of one HIP graph per session
    bool head_spin = false;      // MOFU_MUSE_DFLASH_HEAD_SPIN=1: opt-in GPU spin hand-off (default 0 = host event wait)
    int max_drafts() const { return std::min(block - 1, kVerifyRowsMax - 1); }

    static DflashOptions from_env(const DflashConfig & c) {
        DflashOptions o;
        o.block = std::min(kDefaultBlock, c.block_size);
        if (const char * e = std::getenv("MOFU_MUSE_DFLASH_BLOCK"); e && *e) {
            char * end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (!end || *end || v < 2 || v > std::min(kMaxBlock, c.block_size))
                throw std::invalid_argument("MOFU_MUSE_DFLASH_BLOCK expects 2.." + std::to_string(std::min(kMaxBlock, c.block_size)));
            o.block = static_cast<int>(v);
        }
        if (const char * e = std::getenv("MOFU_MUSE_DFLASH_CONF"); e && *e) {
            char * end = nullptr;
            const double v = std::strtod(e, &end);
            if (!end || *end || !(v >= 0.0 && v <= 1.0)) throw std::invalid_argument("MOFU_MUSE_DFLASH_CONF expects 0..1");
            o.conf = v;
        }
        auto flag = [](const char * key, bool & out) {
            if (const char * e = std::getenv(key); e && *e) {
                if ((e[0] != '0' && e[0] != '1') || e[1]) throw std::invalid_argument(std::string(key) + " expects 0 or 1");
                out = e[0] == '1';
            }
        };
        if (const char * e = std::getenv("MOFU_MUSE_DFLASH_SELECTOR"); e && *e) o.selector = std::atoi(e) != 0;
        flag("MOFU_MUSE_DFLASH_GRAPH", o.graph);
        flag("MOFU_MUSE_DFLASH_HEAD_SPIN", o.head_spin);
        return o;
    }
};

// ---- reference math (the GPU kernels implement exactly these formulas) ----

inline float bf16_to_f32(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    static_assert(sizeof(f) == sizeof(u));
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// out[b][c] = resid[b][c] (if given) + sum_tap (base[side][tap][c] + dyn[b][side][tap][c / group]) * x[b - tap][c]
inline void conv_ref(const float * x, const float * dyn, int dyn_stride, const float * base, int side, const float * resid,
                     float * out, int rows, int H, int group, int kernel = 2) {
    const int groups = H / group;
    for (int b = 0; b < rows; ++b)
        for (int c = 0; c < H; ++c) {
            float acc = 0.0f;
            for (int tap = 0; tap < kernel; ++tap) {
                if (b - tap < 0) continue;
                const float w = base[static_cast<size_t>(side) * kernel * H + static_cast<size_t>(tap) * H + c] +
                                dyn[static_cast<size_t>(b) * dyn_stride + static_cast<size_t>(side) * kernel * groups +
                                    static_cast<size_t>(tap) * groups + c / group];
                acc = std::fma(w, x[static_cast<size_t>(b - tap) * H + c], acc);
            }
            out[static_cast<size_t>(b) * H + c] = resid ? resid[static_cast<size_t>(b) * H + c] + acc : acc;
        }
}

// In-place NEOX (rotate_half) RoPE of one 128-dim head at `pos`.
inline void rope_neox_ref(float * v, std::int64_t pos, float base, int dim = 128) {
    const int half = dim / 2;
    for (int i = 0; i < half; ++i) {
        const double inv = std::pow(static_cast<double>(base), -2.0 * i / dim);
        const double ang = static_cast<double>(pos) * inv;
        const float c = static_cast<float>(std::cos(ang)), s = static_cast<float>(std::sin(ang));
        const float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

inline void rms_norm_ref(const float * x, const float * w, float * out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

// ---- context ring bookkeeping (host shadow of what the drafter's K/V ring holds) ----
//
// Rows are written to slot pos % slots in commit order. The ring holds valid rows for [lo, hi); a later commit
// that rewinds (pos0 < hi) simply overwrites, a gap (pos0 > hi) restarts the valid range. The block at anchor s
// reads the window keys [max(lo, s - (window - 1)), min(hi, s)).
class ContextRing {
public:
    explicit ContextRing(int slots = kRingSlots, int window = 2048) : slots_(slots), window_(window) {
        if (slots < 1 || window < 1 || window > slots) throw std::invalid_argument("DFlash-2 ring: window must fit the slots");
    }
    void reset() { lo_ = hi_ = 0; }
    bool rewind(std::int64_t keep) {
        if (keep < 0 || keep > hi_) return false;
        if (keep == hi_) return true;
        if (keep < lo_) return false;
        // Every slot in [max(0, keep - (window_ - 1)), keep) must still be untouched by writes up to hi_.
        const std::int64_t need_lo = std::max<std::int64_t>(0, keep - (window_ - 1));
        if (need_lo < lo_ || hi_ > need_lo + slots_) return false;
        hi_ = keep;
        return true;
    }
    void commit(std::int64_t pos0, std::int64_t n) {
        if (n <= 0) return;
        if (pos0 < 0) throw std::logic_error("DFlash-2 ring: negative position");
        if (n > slots_) throw std::logic_error("DFlash-2 ring: one write holds more rows than the ring");
        if (pos0 > hi_ || pos0 < lo_ || hi_ == lo_) lo_ = pos0;   // gap or rewind below the valid range: restart
        hi_ = pos0 + n;
        lo_ = std::max(lo_, hi_ - slots_);
    }
    struct View { std::int64_t lo = 0, hi = 0; std::int64_t size() const { return hi > lo ? hi - lo : 0; } };
    View view(std::int64_t s) const {
        View v;
        v.lo = std::max<std::int64_t>({lo_, s - (window_ - 1), 0});
        v.hi = std::min(hi_, s);
        if (v.hi < v.lo) v.hi = v.lo;
        return v;
    }
    // Every row the block at anchor s would read is present.
    bool complete(std::int64_t s) const {
        const auto v = view(s);
        return v.lo == std::max<std::int64_t>(0, s - (window_ - 1)) && v.hi == s;
    }
    int slot(std::int64_t pos) const { return static_cast<int>(pos % slots_); }
    std::int64_t lo() const { return lo_; }
    std::int64_t hi() const { return hi_; }
    int slots() const { return slots_; }
    int window() const { return window_; }
    // First position of a prompt ending at `end` that a draft anchored at `end` or later can still read.
    static std::int64_t needed_from(std::int64_t end, int window) { return std::max<std::int64_t>(0, end - (window - 1)); }

private:
    int slots_, window_;
    std::int64_t lo_ = 0, hi_ = 0;
};

// Per-round scalars of the drafter body. The HIP graph of the body is captured once per session; every round
// uploads this struct (behind the block's embedding rows, one H2D) and the RoPE / attention kernels read it on the
// device. Layout is shared with the kernels (int32 s, lo, hi at offsets 0, 4, 8).
struct StepArgs {
    std::int32_t s = 0;    // anchor position (block row b sits at s + b)
    std::int32_t lo = 0;   // ring view [lo, hi): committed context rows the block reads
    std::int32_t hi = 0;
    std::int32_t pad = 0;
};
static_assert(sizeof(StepArgs) == 16, "StepArgs is uploaded as 16 bytes");

// Args of the block anchored at s over `ring`; throws std::logic_error if the view does not fit the int32 kernels
// or the ring slots (the kernels index slot = p % slots for p in [lo, hi)).
inline StepArgs make_step_args(const ContextRing & ring, std::int64_t s) {
    if (s < 0 || s > 0x7fffffff - kMaxBlock) throw std::logic_error("DFlash-2: anchor position outside the int32 range");
    const auto v = ring.view(s);
    if (v.lo < 0 || v.hi < v.lo || v.hi > s || v.size() > ring.slots())
        throw std::logic_error("DFlash-2: ring view outside the anchor's window");
    StepArgs a;
    a.s = static_cast<std::int32_t>(s);
    a.lo = static_cast<std::int32_t>(v.lo);
    a.hi = static_cast<std::int32_t>(v.hi);
    return a;
}

// QFN DFlash2 window rule: rows = 1 + the drafts whose running product of probabilities stays >= conf.
inline int choose_rows(std::span<const float> probs, int n_drafts, double conf) {
    const int cap = std::max(1, n_drafts + 1);
    if (n_drafts < 0 || static_cast<int>(probs.size()) < n_drafts) throw std::invalid_argument("DFlash-2 window: too few probabilities");
    if (!(conf > 0.0)) return cap;
    int T = 1;
    double chain = 1.0;
    while (T < cap && (chain *= static_cast<double>(probs[static_cast<size_t>(T - 1)])) >= conf) ++T;
    return T;
}

// Verify outcome of one window [token, d_1 .. d_k]: preds[m] is the target's greedy pick after row m.
struct RoundResult {
    unsigned accepted = 0;   // drafts accepted
    std::int32_t next = 0;   // the new pending prediction
    unsigned commit_rows() const { return accepted + 1; }   // rows [pos, pos + accepted] become committed
};
inline RoundResult accept_prefix(std::span<const std::int32_t> drafts, std::span<const std::int32_t> preds) {
    if (preds.size() < drafts.size() + 1) throw std::invalid_argument("DFlash-2 verify: too few predictions");
    RoundResult r;
    while (r.accepted < drafts.size() && preds[r.accepted] == drafts[r.accepted]) ++r.accepted;
    r.next = preds[r.accepted];
    return r;
}

// ---- selector (host walk over the GPU's top-k candidates) ----

// Finite "no candidate" value: the engine's host code is compiled with -ffast-math (finite-math-only), so no
// infinity / isfinite logic is used anywhere in this header.
inline constexpr float kNoCand = -3.0e38f;

struct Cand {
    float val = kNoCand;
    std::int32_t id = -1;
};
inline bool cand_better(const Cand & a, const Cand & b) { return a.val > b.val || (a.val == b.val && a.id < b.id); }

// Top-k of `in` (any order), ordered by (value desc, id asc). Pads (id < 0) and values at or below kNoCand
// (the GPU's empty slots) are skipped; short results are padded with id -1.
inline int topk_merge(std::span<const Cand> in, int k, Cand * out) {
    std::vector<Cand> v;
    v.reserve(in.size());
    for (const auto & c : in)
        if (c.id >= 0 && c.val > kNoCand) v.push_back(c);
    const int n = std::min<int>(k, static_cast<int>(v.size()));
    std::partial_sort(v.begin(), v.begin() + n, v.end(), cand_better);
    for (int i = 0; i < n; ++i) out[i] = v[static_cast<size_t>(i)];
    for (int i = n; i < k; ++i) out[i] = Cand{};
    return n;
}

// CPU model of k_dfl_topk_partial for one block chunk vals[0, cs) (chunk-local indices; values <= kNoCand are
// empty). Phase A: wave w of `waves` owns [w * sub, min((w + 1) * sub, cs)), sub = ceil(cs / waves); lane l caches
// the best of its strided elements; per round a wave-wide argmax by (value desc, index asc) picks the winner, the
// owner lane retires it and rescans only its own elements. Phase B: one wave merges the waves' 16-lists the same
// way (lane l holds list slots l, l + 32, ...). Writes k (<= 16) candidates (id -1 / kNoCand pads); returns how many
// are real. The result must equal topk_merge over the chunk (the CPU test checks it), which is what the previous
// "16 block-argmax rounds" kernel produced.
inline int topk_chunk_ref(const float * vals_in, int cs, int k, Cand * out, int waves = 8, int lanes = 32) {
    constexpr std::int32_t kNone = 0x7fffffff;
    if (k < 1 || k > kTopK || waves < 1 || lanes < 1 || cs < 0) throw std::invalid_argument("topk_chunk_ref: bad shape");
    std::vector<float> vals(vals_in, vals_in + cs);
    for (auto & v : vals) v = std::max(v, kNoCand);
    std::vector<Cand> lists(static_cast<size_t>(waves) * kTopK);
    const int sub = (cs + waves - 1) / waves;
    for (int w = 0; w < waves; ++w) {
        const int a = std::min(w * sub, cs), b = std::min(a + sub, cs);
        std::vector<Cand> best(static_cast<size_t>(lanes));
        auto rescan = [&](int l) {
            Cand c{kNoCand, kNone};
            for (int i = a + l; i < b; i += lanes)
                if (vals[static_cast<size_t>(i)] > kNoCand && cand_better(Cand{vals[static_cast<size_t>(i)], i}, c))
                    c = Cand{vals[static_cast<size_t>(i)], i};
            best[static_cast<size_t>(l)] = c;
        };
        for (int l = 0; l < lanes; ++l) rescan(l);
        Cand * dst = lists.data() + static_cast<size_t>(w) * kTopK;
        for (int r = 0; r < kTopK; ++r) dst[r] = Cand{kNoCand, -1};
        for (int r = 0; r < kTopK; ++r) {
            Cand win{kNoCand, kNone};
            for (int l = 0; l < lanes; ++l)
                if (cand_better(best[static_cast<size_t>(l)], win)) win = best[static_cast<size_t>(l)];
            if (!(win.val > kNoCand)) break;
            dst[r] = win;
            for (int l = 0; l < lanes; ++l)
                if (best[static_cast<size_t>(l)].id == win.id) {
                    vals[static_cast<size_t>(win.id)] = kNoCand;
                    rescan(l);
                }
        }
    }
    const int n_list = waves * kTopK;
    std::vector<char> used(static_cast<size_t>(n_list), 0);
    int made = 0;
    for (int r = 0; r < k; ++r) out[r] = Cand{};
    for (int r = 0; r < k; ++r) {
        int bj = -1;
        Cand win{kNoCand, kNone};
        for (int j = 0; j < n_list; ++j) {
            const Cand & c = lists[static_cast<size_t>(j)];
            if (!used[static_cast<size_t>(j)] && c.val > kNoCand && cand_better(c, win)) { win = c; bj = j; }
        }
        if (bj < 0) break;
        used[static_cast<size_t>(bj)] = 1;
        out[r] = win;
        ++made;
    }
    return made;
}

// rows = drafted positions (block rows 1 .. rows); cands [rows][k]; gate [rows][rank] (selector_hidden fn).
// pred / succ return a token's bf16 row of `rank` values. Writes drafts and probabilities; returns how many
// rows produced a draft (a row without candidates stops the walk).
using RowFn = std::function<const std::uint16_t *(std::int32_t)>;
inline int selector_walk(std::int32_t anchor, int rows, int k, int rank, const Cand * cands, const float * gate,
                         const RowFn & pred, const RowFn & succ, bool use_selector, std::int32_t * out_tok, float * out_prob) {
    std::int32_t prev = anchor;
    std::vector<float> cond(static_cast<size_t>(rank)), score(static_cast<size_t>(k));
    for (int i = 0; i < rows; ++i) {
        const Cand * c = cands + static_cast<size_t>(i) * k;
        int n = 0;
        while (n < k && c[n].id >= 0) ++n;
        if (n == 0) return i;
        if (use_selector) {
            const std::uint16_t * p = pred(prev);
            const float * g = gate + static_cast<size_t>(i) * rank;
            for (int r = 0; r < rank; ++r) cond[static_cast<size_t>(r)] = bf16_to_f32(p[r]) * g[r];
        }
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            if (use_selector) {
                const std::uint16_t * sr = succ(c[j].id);
                for (int r = 0; r < rank; ++r) acc = std::fma(bf16_to_f32(sr[r]), cond[static_cast<size_t>(r)], acc);
            }
            score[static_cast<size_t>(j)] = c[j].val + acc;
        }
        int best = 0;
        for (int j = 1; j < n; ++j)
            if (score[static_cast<size_t>(j)] > score[static_cast<size_t>(best)]) best = j;   // first maximum
        double z = 0.0;
        for (int j = 0; j < n; ++j) z += std::exp(static_cast<double>(score[static_cast<size_t>(j)] - score[static_cast<size_t>(best)]));
        out_tok[i] = c[best].id;
        out_prob[i] = static_cast<float>(1.0 / z);
        prev = c[best].id;
    }
    return rows;
}

} // namespace mg::dfl
