#pragma once
// DenseDecoderDesc: architecture descriptor of a standard dense GGUF decoder (llama / qwen2 / qwen3 /
// mistral), parsed from GGUF metadata + tensor directory, plus the TP2 shard plan and byte accounting the
// planner and backends/generic share. Pure C++20, HIP-free: CPU tests exercise everything here.
//
// The parser is source-agnostic: `num(key)` returns std::optional<double> for a scalar metadata key and
// `tensor(name)` returns std::optional<DenseTensor>; adapters exist for rdna4::WeightIndex (planner) and
// g4::GGUFFile (backends/generic/desc_gguf.hpp).

#include <rdna4/kernels/quant.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4::runtime {

using rdna4::kernels::QType;

enum class DenseArch : std::uint8_t { Llama, Qwen2, Qwen3, Mistral };

constexpr std::optional<DenseArch> dense_arch(std::string_view a) noexcept {
    if (a == "llama") return DenseArch::Llama;
    if (a == "qwen2") return DenseArch::Qwen2;
    if (a == "qwen3") return DenseArch::Qwen3;
    if (a == "mistral") return DenseArch::Mistral;
    return std::nullopt;
}
// Projection matrices: every type the shared GEMV paths (g4 sdot4 / rdna4 gemv_q8_1) execute.
constexpr bool dense_matrix_type(QType t) noexcept {
    return t == QType::Q4_0 || t == QType::Q8_0 || t == QType::Q4_K || t == QType::Q5_K || t == QType::Q6_K || t == QType::IQ4_XS ||
           (rdna4::kernels::slices_only(t) && rdna4::kernels::block_elems(t) > 0);
}
constexpr bool dense_embd_type(QType t) noexcept { return dense_matrix_type(t) || t == QType::F16 || t == QType::F32; }

struct DenseTensor {
    QType type{QType::F32};
    std::int64_t ne0{}, ne1{1};
    std::uint64_t bytes{};
};

struct DenseDecoderDesc {
    DenseArch arch{};
    std::int32_t n_layers{}, n_embd{}, n_ff{}, n_head{}, n_head_kv{}, head_dim{}, n_vocab{}, n_ctx_train{};
    float rms_eps{1e-5f}, rope_freq_base{10000.0f};
    std::int32_t rope_dim{};
    bool rope_neox{}, has_qkv_bias{}, has_qk_norm{}, tied_output{}, has_rope_freqs{};
    QType embd_type{}, output_type{};
    struct Layer { QType q, k, v, o, gate, up, down; };
    std::vector<Layer> layers;
    // Whole-model bytes by sharding class (replicated = norms, QK-norm, rope_freqs).
    std::uint64_t embd_bytes{}, output_bytes{}, replicated_bytes{}, q_bytes{}, kv_bytes{}, ffn_bytes{};

    constexpr std::int32_t q_dim() const noexcept { return n_head * head_dim; }
    constexpr std::int32_t kv_dim() const noexcept { return n_head_kv * head_dim; }
    constexpr std::int32_t group() const noexcept { return n_head / n_head_kv; }
    // FP16 K + V per token over all layers, for `kv_heads` resident KV heads.
    constexpr std::uint64_t kv_bytes_per_token(std::int32_t kv_heads) const noexcept {
        return 2ull * std::uint64_t(n_layers) * std::uint64_t(kv_heads) * std::uint64_t(head_dim) * 2ull;
    }
    // Largest column-slice granularity of the given matrices (o: q columns, down: ffn columns).
    int col_align(bool ffn) const noexcept {
        int a = 32;
        for (const auto & l : layers) a = std::max(a, rdna4::kernels::block_elems(ffn ? l.down : l.o));
        return a;
    }
};

// RoPE lane mapping shared by the GPU kernel and the CPU reference: lane t (< rope_dim) rotates with
// `partner` at frequency index i; `first` lanes take x*cos - partner*sin, the others x*cos + partner*sin.
// Standard (llama / mistral) pairs adjacent lanes (2i, 2i+1); NeoX (qwen2 / qwen3) pairs (i, i + rope_dim/2).
struct RopeLane {
    int i, partner;
    bool first;
};
constexpr RopeLane rope_lane(int t, int rope_dim, bool neox) noexcept {
    const int half = rope_dim / 2;
    if (neox) return t < half ? RopeLane{t, t + half, true} : RopeLane{t - half, t - half, false};
    return {t >> 1, t ^ 1, (t & 1) == 0};
}

namespace detail {
[[noreturn]] inline void desc_fail(const std::string & m) { throw std::invalid_argument("generic-dense: " + m); }
}

template <class Num, class Tensor>
DenseDecoderDesc parse_dense_decoder(std::string_view arch_name, Num && num, Tensor && tensor) {
    using detail::desc_fail;
    const auto arch = dense_arch(arch_name);
    if (!arch) desc_fail("unsupported architecture " + std::string(arch_name));
    DenseDecoderDesc d;
    d.arch = *arch;
    const std::string k = std::string(arch_name) + ".";
    const auto i32 = [&](const std::string & key, std::int64_t def) {
        const auto v = num(k + key);
        return static_cast<std::int32_t>(v ? static_cast<std::int64_t>(*v) : def);
    };
    const auto must = [&](const std::string & name) {
        auto t = tensor(name);
        if (!t) desc_fail("missing tensor " + name);
        return *t;
    };
    d.n_layers = i32("block_count", 0);
    d.n_embd = i32("embedding_length", 0);
    d.n_ff = i32("feed_forward_length", 0);
    d.n_head = i32("attention.head_count", 0);
    d.n_head_kv = i32("attention.head_count_kv", d.n_head);
    if (d.n_layers <= 0 || d.n_embd <= 0 || d.n_ff <= 0 || d.n_head <= 0 || d.n_head_kv <= 0)
        desc_fail("missing or invalid block/embedding/ffn/head metadata");
    d.head_dim = i32("attention.key_length", d.n_embd / d.n_head);
    if (i32("attention.value_length", d.head_dim) != d.head_dim) desc_fail("key_length != value_length");
    if (d.head_dim != 64 && d.head_dim != 128) desc_fail("head_dim must be 64 or 128");
    if (d.n_head % d.n_head_kv) desc_fail("head_count not a multiple of head_count_kv");
    if (d.n_embd % 256 || d.n_ff % 32) desc_fail("embedding_length % 256 or feed_forward_length % 32 != 0");
    d.n_ctx_train = i32("context_length", 4096);
    const bool qwen = d.arch == DenseArch::Qwen2 || d.arch == DenseArch::Qwen3;
    d.rms_eps = static_cast<float>(num(k + "attention.layer_norm_rms_epsilon").value_or(qwen ? 1e-6 : 1e-5));
    d.rope_freq_base = static_cast<float>(num(k + "rope.freq_base").value_or(qwen ? 1000000.0 : 10000.0));
    d.rope_dim = i32("rope.dimension_count", d.head_dim);
    if (d.rope_dim <= 0 || d.rope_dim > d.head_dim || d.rope_dim % 2) desc_fail("invalid rope.dimension_count");
    d.rope_neox = qwen;

    const auto embd = must("token_embd.weight");
    if (!dense_embd_type(embd.type) || embd.ne0 != d.n_embd) desc_fail("unsupported token_embd.weight");
    d.n_vocab = static_cast<std::int32_t>(embd.ne1);
    d.embd_type = embd.type;
    d.embd_bytes = embd.bytes;
    const auto out = tensor("output.weight");
    d.tied_output = !out;
    const auto & o = out ? *out : embd;
    if (!dense_matrix_type(o.type) || o.ne0 != d.n_embd || o.ne1 != d.n_vocab)
        desc_fail("output/tied embedding must be a Q4_0/Q8_0/Q4_K/Q5_K/Q6_K [n_embd, n_vocab] matrix");
    d.output_type = o.type;
    d.output_bytes = out ? out->bytes : 0;
    d.replicated_bytes = must("output_norm.weight").bytes;
    if (const auto rf = tensor("rope_freqs.weight")) {
        if (rf->type != QType::F32 || rf->ne0 != d.rope_dim / 2) desc_fail("rope_freqs.weight must be F32 [rope_dim/2]");
        d.has_rope_freqs = true;
        d.replicated_bytes += rf->bytes;
    }
    d.has_qkv_bias = d.arch == DenseArch::Qwen2 && tensor("blk.0.attn_q.bias").has_value();
    d.has_qk_norm = d.arch == DenseArch::Qwen3 && tensor("blk.0.attn_q_norm.weight").has_value();

    const std::int64_t q = d.q_dim(), kv = d.kv_dim();
    d.layers.resize(static_cast<std::size_t>(d.n_layers));
    for (std::int32_t il = 0; il < d.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const auto mat = [&](const char * n, std::int64_t ne0, std::int64_t ne1, std::uint64_t & acc) {
            const auto t = must(p + n);
            if (!dense_matrix_type(t.type) || t.ne0 != ne0 || t.ne1 != ne1)
                desc_fail(p + n + ": unsupported type or shape");
            acc += t.bytes;
            return t.type;
        };
        const auto vec = [&](const std::string & n, std::int64_t ne0, std::uint64_t & acc) {
            const auto t = must(p + n);
            if (t.type != QType::F32 || t.ne0 != ne0) desc_fail(p + n + ": expected F32 vector");
            acc += t.bytes;
        };
        auto & L = d.layers[static_cast<std::size_t>(il)];
        L.q = mat("attn_q.weight", d.n_embd, q, d.q_bytes);
        L.k = mat("attn_k.weight", d.n_embd, kv, d.kv_bytes);
        L.v = mat("attn_v.weight", d.n_embd, kv, d.kv_bytes);
        L.o = mat("attn_output.weight", q, d.n_embd, d.q_bytes);
        L.gate = mat("ffn_gate.weight", d.n_embd, d.n_ff, d.ffn_bytes);
        L.up = mat("ffn_up.weight", d.n_embd, d.n_ff, d.ffn_bytes);
        L.down = mat("ffn_down.weight", d.n_ff, d.n_embd, d.ffn_bytes);
        vec("attn_norm.weight", d.n_embd, d.replicated_bytes);
        vec("ffn_norm.weight", d.n_embd, d.replicated_bytes);
        if (d.has_qkv_bias) {
            vec("attn_q.bias", q, d.q_bytes);
            vec("attn_k.bias", kv, d.kv_bytes);
            vec("attn_v.bias", kv, d.kv_bytes);
        }
        if (d.has_qk_norm) {
            vec("attn_q_norm.weight", d.head_dim, d.replicated_bytes);
            vec("attn_k_norm.weight", d.head_dim, d.replicated_bytes);
        }
    }
    return d;
}

// ---------------------------------------------------------------------------------------------
// TP2 shard plan. rank 0 = small/secondary GPU, rank 1 = large/primary GPU (Muse convention).
// KV heads are split when n_head_kv >= 2 and the Q slice stays column-aligned for attn_output;
// otherwise K/V are replicated and Q heads split at the column granularity. FFN splits at the
// ffn_down column granularity; vocab at 256 rows.
// ---------------------------------------------------------------------------------------------
struct DenseShard {
    std::int32_t q_head_start{}, q_head_count{}, kv_head_start{}, kv_head_count{};
    std::int32_t ff_start{}, ff_count{}, vocab_start{}, vocab_count{};
};

struct DenseTPPlan {
    std::int32_t n_ranks{1};
    bool kv_split{};
    DenseShard rank[2]{};

    static DenseTPPlan single(const DenseDecoderDesc & d) {
        DenseTPPlan p;
        p.rank[0] = {0, d.n_head, 0, d.n_head_kv, 0, d.n_ff, 0, d.n_vocab};
        return p;
    }

    static std::optional<DenseTPPlan> tp2(const DenseDecoderDesc & d, double ratio_small) {
        ratio_small = std::clamp(ratio_small, 0.15, 0.55);
        const auto split = [](std::int32_t total, std::int32_t unit, double frac) -> std::int32_t {
            const std::int32_t units = total / unit;
            if (units < 2 || total % unit) return -1;
            return std::clamp(static_cast<std::int32_t>(units * frac + 0.5), 1, units - 1) * unit;
        };
        DenseTPPlan p;
        p.n_ranks = 2;
        const std::int32_t qa = d.col_align(false);
        std::int32_t q0 = -1, kv0 = 0, kv0n = d.n_head_kv;
        if (d.n_head_kv >= 2 && (d.group() * d.head_dim) % qa == 0) {
            kv0n = split(d.n_head_kv, 1, ratio_small);
            q0 = kv0n * d.group();
            p.kv_split = true;
        } else {
            const std::int32_t unit = std::max<std::int32_t>(1, qa / d.head_dim);
            if (unit * d.head_dim % qa == 0) q0 = split(d.n_head, unit, ratio_small);
        }
        const std::int32_t ff0 = split(d.n_ff, d.col_align(true), ratio_small * 0.96);
        const std::int32_t v0 = split(d.n_vocab - d.n_vocab % 256, 256, ratio_small * 0.95);
        if (q0 <= 0 || ff0 <= 0 || v0 <= 0) return std::nullopt;
        const std::int32_t kv1s = p.kv_split ? kv0n : kv0, kv1n = p.kv_split ? d.n_head_kv - kv0n : d.n_head_kv;
        p.rank[0] = {0, q0, kv0, kv0n, 0, ff0, 0, v0};
        p.rank[1] = {q0, d.n_head - q0, kv1s, kv1n, ff0, d.n_ff - ff0, v0, d.n_vocab - v0};
        return p;
    }
};

// Device bytes one rank holds: replicated + sharded weights (+ token_embd when resident on GPU). The
// tied output shard is a vocab slice of token_embd. 256 B carve alignment slack per tensor.
inline std::uint64_t dense_rank_weight_bytes(const DenseDecoderDesc & d, const DenseShard & s, bool embd_on_gpu) {
    const auto frac = [](std::uint64_t bytes, std::int32_t part, std::int32_t whole) {
        return whole > 0 ? static_cast<std::uint64_t>(static_cast<long double>(bytes) * part / whole) : 0u;
    };
    const std::uint64_t out = d.tied_output ? d.embd_bytes : d.output_bytes;
    return d.replicated_bytes + frac(d.q_bytes, s.q_head_count, d.n_head) +
           frac(d.kv_bytes, s.kv_head_count, d.n_head_kv) + frac(d.ffn_bytes, s.ff_count, d.n_ff) +
           frac(out, s.vocab_count, d.n_vocab) + (embd_on_gpu ? d.embd_bytes : 0u) +
           (std::uint64_t(d.n_layers) * 16u + 8u) * 256u;
}

// Per-rank activation scratch per prefill token: FP32 x / residual / q / k / v / gate / up plus the
// FP32 + Q8_1 + FP16 + rdna4-Q8_1 views (~8.7 B/elem) of the norm, attention and FFN activations.
inline std::uint64_t dense_scratch_per_token(const DenseDecoderDesc & d, const DenseShard & s) {
    const std::uint64_t dim = std::uint64_t(d.n_embd), q = std::uint64_t(s.q_head_count) * d.head_dim,
                        kv = std::uint64_t(s.kv_head_count) * d.head_dim, ff = std::uint64_t(s.ff_count);
    return 4u * (3u * dim + 2u * q + 2u * kv + 3u * ff) + 5u * (dim + q + ff) + 64u;
}
// Fixed per-rank scratch: logits shard, split-K partials, step blobs, argmax.
inline std::uint64_t dense_fixed_scratch(const DenseDecoderDesc & d, const DenseShard & s) {
    return 64ull * 1024 * 1024 + std::uint64_t(s.vocab_count) * 4u +
           16ull * std::uint64_t(s.q_head_count) * (std::uint64_t(d.head_dim) + 2u) * 4u;
}

} // namespace rdna4::runtime
