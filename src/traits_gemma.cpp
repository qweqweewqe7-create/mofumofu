#include <rdna4/plan.hpp>

#include "../backends/gemma4moe/budget.hpp"

#include <algorithm>
#include <charconv>

namespace rdna4 {
namespace {
constexpr unsigned layers = 60;
constexpr unsigned hidden = 5376;
constexpr unsigned vocab = 262144;
constexpr unsigned ff_blocks = 84;

struct Layer {
    unsigned head_dim;
    bool owns_kv, has_v;
};

unsigned layer_number(std::string_view name) {
    unsigned layer = layers;
    if (name.starts_with("blk.")) {
        auto [end, error] = std::from_chars(name.data() + 4, name.data() + name.size(), layer);
        if (error != std::errc{} || end == name.data() + name.size() || *end != '.') return layers;
    }
    return layer;
}

std::array<Layer, layers> gemma_layers(const WeightIndex& w) {
    std::array<Layer, layers> result{};
    for (unsigned i = 0; i < layers; ++i) {
        const bool swa = (i + 1) % 6 != 0;
        result[i] = {swa ? 256u : 512u, w.tensors.empty(), swa};
    }
    for (const auto& t : w.tensors) {
        auto i = layer_number(t.name);
        if (i >= layers) continue;
        if (t.name.ends_with(".attn_q_norm.weight") && !t.dimensions.empty() &&
            (t.dimensions[0] == 256 || t.dimensions[0] == 512)) {
            result[i].head_dim = static_cast<unsigned>(t.dimensions[0]);
        }
        if (t.name.ends_with(".attn_k.weight")) result[i].owns_kv = true;
        if (t.name.ends_with(".attn_v.weight")) result[i].has_v = true;
    }
    return result;
}

Bytes share(Bytes bytes, unsigned numerator, unsigned denominator) {
    return bytes / denominator * numerator + bytes % denominator * numerator / denominator;
}
}

bool detail::gemma_a4b(const ModelSpec& m) {
    return m.architecture == "gemma4" && m.layers == 30 && m.hidden == 2816 &&
           m.experts == 128 && m.active == 8;
}

ModelNeeds needs_gemma(const WeightIndex& w) {
    ModelNeeds n{};
    n.layers = w.model.layers;
    n.experts_per_layer = w.model.experts;
    n.active = w.model.active;
    n.dense = w.bytes;
    if (detail::gemma_a4b(w.model)) {
        const auto cfg = g4moe::default_a4b_config();
        for (const auto& t : w.tensors) detail::count_expert_tensor(n, t, n.experts_per_layer);
        // Size-only indexes (no tensor directory) assume the Q4_0 expert geometry of the GGUF release.
        if (!n.experts && w.tensors.empty())
            n.experts = std::min<Bytes>(w.bytes, Bytes(cfg.n_layer) * Bytes(cfg.n_expert) * cfg.expert_bytes());
        n.dense -= n.experts;
        n.per_expert = n.experts / (Bytes(n.layers) * n.experts_per_layer);
        n.max_expert = std::max<Bytes>(n.max_expert, n.per_expert);
        // Global single-V layers grow with the context; SWA rings are bounded by window + batch.
        for (const auto& l : cfg.layers)
            if (!l.swa) n.kv_per_token += Bytes(l.n_head_kv) * Bytes(l.head_dim) * 34 / 32;
        n.fixed_scratch = g4moe::scratch_bytes(cfg, 0);
        n.scratch_per_batch_token = g4moe::scratch_bytes(cfg, 1025) - g4moe::scratch_bytes(cfg, 1024);
        return n;
    }
    for (const auto& l : gemma_layers(w))
        if (l.owns_kv && l.head_dim == 512) n.kv_per_token += 4 * 512 * 34 / 32 * (l.has_v ? 2 : 1);
    GemmaPlan single;
    single.max_batch = 64;
    n.fixed_scratch = detail::gemma_scratch(single, 0);
    single.max_batch = 65;
    n.scratch_per_batch_token = detail::gemma_scratch(single, 0) - n.fixed_scratch;
    n.fixed_scratch -= n.scratch_per_batch_token * 64;
    return n;
}

std::array<Bytes, 2> detail::gemma_weights(const WeightIndex& w, const GemmaPlan& p) {
    if (p.mode == GemmaPlan::Single) return {w.bytes, 0};
    auto geometry = gemma_layers(w);
    std::array<Bytes, 2> bytes{};
    Bytes indexed{};
    for (const auto& t : w.tensors) {
        indexed += t.bytes;
        unsigned num = 0, den = 1;
        if (t.name == "token_embd.weight" || t.name == "output.weight") {
            num = p.vocab0; den = vocab;
        } else if (t.name.ends_with(".ffn_gate.weight") || t.name.ends_with(".ffn_up.weight") ||
                   t.name.ends_with(".ffn_down.weight")) {
            num = p.ff0_blocks; den = ff_blocks;
        } else if (t.name.ends_with(".attn_q.weight") || t.name.ends_with(".attn_k.weight") ||
                   t.name.ends_with(".attn_v.weight") || t.name.ends_with(".attn_output.weight")) {
            auto i = layer_number(t.name);
            const bool swa = i < layers && geometry[i].head_dim == 256;
            num = swa ? p.swa_kv0 : p.glb_kv0;
            den = swa ? 16 : 4;
        }
        const Bytes small = den == 1 ? t.bytes : share(t.bytes, num, den);
        bytes[0] += small;
        bytes[1] += den == 1 ? t.bytes : t.bytes - small;
    }
    // Size-only indexes still have enough information for a conservative FFN split.
    if (indexed < w.bytes) {
        const auto small = share(w.bytes - indexed, p.ff0_blocks, ff_blocks);
        bytes[0] += small;
        bytes[1] += w.bytes - indexed - small;
    }
    return bytes;
}

std::array<Bytes, 2> detail::gemma_kv(const WeightIndex& w, const GemmaPlan& p) {
    std::array<Bytes, 2> bytes{};
    for (const auto& l : gemma_layers(w)) {
        if (!l.owns_kv) continue;
        const bool swa = l.head_dim == 256;
        const unsigned heads = swa ? 16 : 4;
        const unsigned small = swa ? p.swa_kv0 : p.glb_kv0;
        const Bytes cap = swa ? std::min(p.max_ctx, 1024u + p.max_batch) : p.max_ctx;
        const Bytes per_head = cap * l.head_dim * 34 / 32 * (swa || l.has_v ? 2 : 1);
        if (p.mode == GemmaPlan::Single) bytes[0] += per_head * heads;
        else {
            bytes[0] += per_head * small;
            bytes[1] += per_head * (heads - small);
        }
    }
    return bytes;
}

Bytes detail::gemma_scratch(const GemmaPlan& p, unsigned rank) {
    const bool single = p.mode == GemmaPlan::Single;
    const auto local = [rank](unsigned total, unsigned first) { return rank ? total - first : first; };
    const Bytes ff = 256 * (single ? ff_blocks : local(ff_blocks, p.ff0_blocks));
    const Bytes rows = single ? vocab : local(vocab, p.vocab0);
    const Bytes q = single ? 32 * 512u : std::max(local(16, p.swa_kv0) * 2 * 256u,
                                                 local(4, p.glb_kv0) * 8 * 512u);
    const Bytes kv = single ? 16 * 256u : std::max(local(16, p.swa_kv0) * 256u,
                                                  local(4, p.glb_kv0) * 512u);
    const Bytes act = std::max({Bytes(hidden), q, ff});
    const Bytes per_token = 4 * (4 * hidden + 2 * q + 2 * kv + 2 * ff + 2) +
                            36 * (act / 32) + 2 * act + 4 * ((act + 255) / 256);
    return 64 * MiB + per_token * p.max_batch +
           4 * rows * std::clamp(p.max_batch, 4u, 64u);
}
} // namespace rdna4
