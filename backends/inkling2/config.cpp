#include "config.hpp"

#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace rdna4::inkling2 {
namespace {
[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument("Inkling-2-Mini: " + what); }

std::string text(double v) {
    auto s = std::to_string(v);
    s.erase(s.find_last_not_of('0') + 1);
    if (s.ends_with('.')) s.pop_back();
    return s;
}

struct Metadata {
    const WeightIndex& w;
    std::string prefix = w.model.architecture + ".";

    double number(const std::string& key) const {
        const auto it = w.metadata.find(prefix + key);
        if (it == w.metadata.end()) refuse("missing metadata " + key);
        return it->second;
    }
    void exact(const std::string& key, double expected) const {
        if (const auto v = number(key); v != expected) refuse(key + " is " + text(v) + ", expected " + text(expected));
    }
    void read(const std::string& key, float& out) const {
        const auto v = number(key);
        if (!std::isfinite(v) || !(v > 0) || v > std::numeric_limits<float>::max())
            refuse(key + " must be finite and positive");
        out = static_cast<float>(v);
    }
    template<class Expected> void array(const std::string& key, std::size_t size, Expected expected) const {
        const auto it = w.arrays.find(prefix + key);
        if (it == w.arrays.end()) refuse("missing metadata array " + key);
        if (it->second.size() != size)
            refuse(key + " has " + std::to_string(it->second.size()) + " entries, expected " + std::to_string(size));
        for (std::size_t i = 0; i < size; ++i)
            if (it->second[i] != double(expected(static_cast<std::uint32_t>(i)))) refuse(key + " differs at layer " + std::to_string(i));
    }
};

Bytes tensor_bytes(const TensorSpec& t) {
    Bytes n = 1;
    for (const auto d : t.dimensions) n *= d;
    switch (t.type) {
    case kF32: return n * 4;
    case kBF16: return n * 2;
    case kQ8_0: return n / 32 * 34;
    default: return n / 64 * 36; // NVFP4
    }
}
} // namespace

Inkling2Config parse_config(const WeightIndex& w) {
    Inkling2Config c;
    const auto& m = w.model;
    if (m.architecture != "inkling2_loop" || m.layers != c.layers || m.hidden != c.hidden || m.experts != c.experts ||
        m.active != c.active || m.nextn)
        refuse("not the supported model shape (24 layers, hidden size 2304, 8 of 128 experts, no MTP layer)");
    const Metadata meta{w};
    const std::pair<const char*, std::uint32_t> shape[] = {
        {"feed_forward_length", c.expert_ff}, {"expert_feed_forward_length", c.expert_ff},
        {"attention.key_length", c.head_dim}, {"attention.value_length", c.head_dim},
        {"attention.key_length_swa", c.head_dim}, {"attention.value_length_swa", c.head_dim},
        {"loop.count", c.loop_count}, {"loop.start", c.loop_start}, {"loop.end", c.loop_end},
        {"loop.gate_rank", c.gate_rank}, {"loop.varying", 0}, {"vocab_size", c.padded_vocab},
        {"vocab_size_unpadded", c.vocab_size}, {"rope.dimension_count", 0}, {"attention.sliding_window", c.window},
        {"shortconv.l_cache", c.conv_taps}, {"attn_res.block_size", c.block_size},
        {"attention.relative_length", c.rel_dim}, {"attention.relative_extent", c.rel_extent},
    };
    for (const auto& [key, value] : shape) meta.exact(key, value);
    meta.array("attention.head_count", c.layers, [&](std::uint32_t) { return c.heads; });
    meta.array("attention.head_count_kv", c.layers, [&](std::uint32_t) { return c.kv_heads; });
    meta.array("attention.sliding_window_pattern", c.layers, [&](std::uint32_t i) { return !c.full(i); });
    const auto context = meta.number("context_length"), floor = meta.number("attention.log_scale_floor");
    for (const auto v : {context, floor})
        if (!(v >= 1) || v > double(INT32_MAX) || v != std::floor(v)) refuse("invalid context_length or log_scale_floor");
    c.context_length = static_cast<std::uint32_t>(context);
    c.log_scale_floor = static_cast<std::uint32_t>(floor);
    meta.read("attention.layer_norm_rms_epsilon", c.rms_eps);
    meta.read("attention.log_scale_alpha", c.log_scale_alpha);
    meta.read("attention.qk_clip", c.qk_clip);
    meta.read("attention.relative_clip", c.rel_clip);
    meta.read("expert_weights_scale", c.expert_scale);
    meta.read("activation.situ_beta", c.situ_beta);
    meta.read("activation.situ_linear_beta", c.situ_linear_beta);
    meta.read("final_logit_softcapping", c.logit_cap);
    return c;
}

std::vector<TensorSpec> manifest(const Inkling2Config& c) {
    std::vector<TensorSpec> out;
    const Bytes n = c.hidden, q = Bytes(c.heads) * c.head_dim, kv = Bytes(c.kv_heads) * c.head_dim;
    const auto global = [&](const char* name, std::uint32_t type, std::vector<Bytes> dims) {
        out.push_back({name, type, std::move(dims), -1});
    };
    global("token_embd.weight", kQ8_0, {n, c.padded_vocab});
    global("token_embd_norm.weight", kF32, {n});
    global("output.weight", kQ8_0, {n, c.padded_vocab});
    global("output_norm.weight", kF32, {n});
    global("output_res_query.weight", kF32, {n});
    for (std::uint32_t i = 0; i < c.layers; ++i) {
        const auto add = [&](const std::string& name, std::uint32_t type, std::vector<Bytes> dims) {
            out.push_back({"blk." + std::to_string(i) + "." + name, type, std::move(dims), std::int32_t(i)});
        };
        add("attn_q.weight", kQ8_0, {n, q});
        add("attn_k.weight", kQ8_0, {n, kv});
        add("attn_v.weight", kQ8_0, {n, kv});
        add("attn_gate.weight", kQ8_0, {n, q});
        add("attn_output.weight", kQ8_0, {q, n});
        add("attn_rel.weight", kQ8_0, {n, Bytes(c.rel_dim) * c.heads});
        add("attn_rel_bias.weight", kF32, {c.rel_dim, c.rel_extent});
        add("attn_rel_clip.weight", kF32, {c.rel_dim, c.heads});
        add("attn_q_clip.weight", kF32, {c.head_dim, c.heads});
        add("attn_sink_proj.weight", kBF16, {n, c.heads});
        add("attn_k_conv.weight", kF32, {c.conv_taps, kv});
        add("attn_v_conv.weight", kF32, {c.conv_taps, kv});
        add("attn_post_conv.weight", kF32, {c.conv_taps, n});
        add("ffn_post_conv.weight", kF32, {c.conv_taps, n});
        if (c.full(i)) {
            for (const auto* name : {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"}) add(name, kF32, {n});
            for (const auto* name : {"attn_k_conv_proj.weight", "attn_v_conv_proj.weight"})
                add(name, kBF16, {n, Bytes(c.conv_taps) * c.kv_heads});
        } else add("attn_norm.weight", kF32, {n});
        if (i) add("attn_res_query.weight", kF32, c.full(i) ? std::vector<Bytes>{n, 3} : std::vector<Bytes>{n});
        add("ffn_res_query.weight", kF32, {n});
        add("ffn_norm.weight", kF32, {n});
        add("ffn_gate_inp.weight", kF32, {n, c.experts});
        add("exp_probs_b.bias", kF32, {c.experts});
        const bool nvfp4 = i < kNvfp4Layers;
        add("ffn_gate_up_exps.weight", nvfp4 ? kNVFP4 : kQ8_0, {n, 2 * Bytes(c.expert_ff), c.experts});
        add("ffn_down_exps.weight", nvfp4 ? kNVFP4 : kQ8_0, {c.expert_ff, n, c.experts});
        if (nvfp4) {
            add("ffn_gate_up_exps.scale", kF32, {c.experts});
            add("ffn_down_exps.scale", kF32, {c.experts});
        }
        if (!c.looped(i)) continue;
        add("loop_msg_query.weight", kF32, {n, 4});
        for (const auto* ctrl : {"q", "k", "v", "ffn"}) {
            const auto name = "loop_" + std::string(ctrl) + "_ctrl_";
            add(name + "down.weight", kF32, {2 * n, c.gate_rank});
            add(name + "forget.weight", kF32, {c.gate_rank, n});
            add(name + "gain.weight", kF32, {c.gate_rank, n});
        }
    }
    return out;
}

Inkling2Weights validate_manifest(const WeightIndex& w, const Inkling2Config& c) {
    std::map<std::string_view, const Tensor*> found;
    for (const auto& t : w.tensors)
        if (!found.emplace(t.name, &t).second) refuse("duplicate tensor " + t.name);
    Inkling2Weights sizes;
    const auto specs = manifest(c);
    for (const auto& spec : specs) {
        const auto it = found.find(spec.name);
        if (it == found.end()) refuse("missing tensor " + spec.name);
        const auto& t = *it->second;
        if (t.type != spec.type)
            refuse(spec.name + " has GGML type " + std::to_string(t.type) + ", this backend reads type " + std::to_string(spec.type) + " there");
        if (t.dimensions != spec.dimensions) refuse("unexpected shape of " + spec.name);
        if (t.bytes != tensor_bytes(spec)) refuse("unexpected size of " + spec.name);
        found.erase(it);
        sizes.total += t.bytes;
        if (spec.layer >= 0) {
            const auto layer = std::size_t(spec.layer);
            if (spec.name.ends_with("_exps.weight")) sizes.per_expert[layer] += t.bytes / c.experts;
            else sizes.fixed[layer] += t.bytes;
        } else if (spec.name == "token_embd.weight") sizes.embedding = t.bytes;
        else if (spec.name == "token_embd_norm.weight") sizes.input_norm = t.bytes;
        else sizes.head += t.bytes;
    }
    if (!found.empty()) refuse("unknown tensor " + std::string(found.begin()->first));
    if (w.bytes != sizes.total) refuse("tensor sizes do not add up to the model size");
    return sizes;
}

} // namespace rdna4::inkling2
