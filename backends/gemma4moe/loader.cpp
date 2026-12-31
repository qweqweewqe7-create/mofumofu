#include "loader.hpp"

#include "../gemma4/gguf.hpp"
#include "../qwen4exp/readable.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace g4moe {
namespace {
using g4::GGMLType;

std::string shape_text(const std::array<std::int64_t, 4>& ne) {
    std::string s = "[";
    for (int i = 0; i < 4; ++i) {
        if (i && ne[std::size_t(i)] == 1) break;
        s += (i ? "," : "") + std::to_string(ne[std::size_t(i)]);
    }
    return s + "]";
}

constexpr std::uint32_t kMatrix = ~0u; // Any format that the kernels read.

struct Mapper {
    const g4::GGUFFile& f;
    std::string& err;
    Bytes total = 0;
    std::size_t q4 = 0, f32 = 0, other = 0;
    std::unordered_set<std::string> mapped;

    // Maps a tensor that must exist with the given type and shape (trailing dims default to 1).
    bool need(const std::string& name, std::uint32_t type, std::initializer_list<std::int64_t> shape, TensorRef& out,
              bool optional = false) {
        const auto* t = f.find_tensor(name);
        if (!t) {
            if (optional) return true;
            err = "Gemma 26B A4B GGUF is missing " + name;
            return false;
        }
        std::array<std::int64_t, 4> want{1, 1, 1, 1};
        std::size_t i = 0;
        for (auto d : shape) want[i++] = d;
        std::array<std::int64_t, 4> have{t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
        if (have != want) {
            err = name + " has shape " + shape_text(have) + ", expected " + shape_text(want);
            return false;
        }
        const auto have_type = std::uint32_t(t->type);
        if (type == kMatrix ? !qx::reads_experts(have_type) : have_type != type) {
            err = name + " has GGML type " + std::to_string(have_type) +
                  (type == kMatrix ? ", which the kernels do not read" : ", expected " + std::to_string(type));
            return false;
        }
        out.offset = t->abs_offset;
        out.bytes = t->nbytes;
        out.type = have_type;
        out.ne = want;
        total += t->nbytes;
        mapped.insert(name);
        ++(have_type == kGgmlQ4_0 ? q4 : have_type == kGgmlF32 ? f32 : other);
        return true;
    }
};

std::vector<std::uint32_t> u32_array(const g4::GGUFFile& f, const std::string& key, int n, std::uint32_t scalar_default) {
    auto v = f.get_u32_arr(key);
    if (v.empty() && f.has_kv(key)) v.assign(std::size_t(n), f.get_u32(key, scalar_default));
    return v;
}
} // namespace

bool Config::parse(const g4::GGUFFile& f, std::string& err) {
    const auto arch = f.get_str("general.architecture");
    if (arch != "gemma4") {
        err = "expected general.architecture gemma4, got '" + arch + "'";
        return false;
    }
    const std::string p = "gemma4.";
    n_layer = f.get_i32(p + "block_count");
    n_embd = f.get_i32(p + "embedding_length");
    n_expert = f.get_i32(p + "expert_count");
    n_used = f.get_i32(p + "expert_used_count");
    if (!is_a4b_shape(arch, unsigned(n_layer), unsigned(n_embd), unsigned(n_expert), unsigned(n_used))) {
        err = "not the Gemma 4 26B A4B shape (layers " + std::to_string(n_layer) + ", hidden " +
              std::to_string(n_embd) + ", experts " + std::to_string(n_expert) + ", top-" + std::to_string(n_used) +
              "; expected 30 / 2816 / 128 / 8)";
        return false;
    }
    expert_ff = f.get_i32(p + "expert_feed_forward_length");
    ff = f.get_i32(p + "feed_forward_length");
    head_dim_glb = f.get_i32(p + "attention.key_length");
    head_dim_swa = f.get_i32(p + "attention.key_length_swa");
    n_swa = f.get_i32(p + "attention.sliding_window");
    eps = f.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    softcap = f.get_f32(p + "final_logit_softcapping", 0.0f);
    rope_base_glb = f.get_f32(p + "rope.freq_base", 1e6f);
    rope_base_swa = f.get_f32(p + "rope.freq_base_swa", 1e4f);
    const auto heads = u32_array(f, p + "attention.head_count", n_layer, 0);
    const auto kv = u32_array(f, p + "attention.head_count_kv", n_layer, 0);
    const auto pattern = f.get_bool_arr(p + "attention.sliding_window_pattern");
    const auto value_glb = f.get_i32(p + "attention.value_length", head_dim_glb);
    const auto value_swa = f.get_i32(p + "attention.value_length_swa", head_dim_swa);
    if (expert_ff != 704 || ff != 2112 || head_dim_glb != 512 || head_dim_swa != 256 || value_glb != 512 ||
        value_swa != 256 || n_swa != 1024 || !(eps > 0.0f && eps < 1e-3f)) {
        err = "unsupported Gemma 26B A4B hyperparameters (expert ff " + std::to_string(expert_ff) + ", ff " +
              std::to_string(ff) + ", head dims " + std::to_string(head_dim_glb) + "/" + std::to_string(head_dim_swa) +
              ", window " + std::to_string(n_swa) + ")";
        return false;
    }
    if (f.get_i32(p + "attention.shared_kv_layers", 0) != 0 || f.get_i32(p + "embedding_length_per_layer_input", 0) != 0) {
        err = "shared-KV layers and per-layer inputs are not part of the 26B A4B model";
        return false;
    }
    if (pattern.size() != std::size_t(n_layer) || kv.size() != std::size_t(n_layer)) {
        err = "missing per-layer sliding_window_pattern or head_count_kv arrays";
        return false;
    }
    n_head = heads.empty() ? 0 : int(heads[0]);
    if (n_head != 16 || std::any_of(heads.begin(), heads.end(), [&](auto h) { return int(h) != n_head; })) {
        err = "expected 16 query heads on every layer";
        return false;
    }
    layers.assign(std::size_t(n_layer), {});
    for (int il = 0; il < n_layer; ++il) {
        auto& l = layers[std::size_t(il)];
        l.swa = pattern[std::size_t(il)];
        l.n_head_kv = int(kv[std::size_t(il)]);
        l.head_dim = l.swa ? head_dim_swa : head_dim_glb;
        l.rope_base = l.swa ? rope_base_swa : rope_base_glb;
        const std::string b = "blk." + std::to_string(il) + ".";
        l.k_eq_v = f.find_tensor(b + "attn_v.weight") == nullptr;
        if (l.n_head_kv <= 0 || n_head % l.n_head_kv || (l.swa && l.k_eq_v)) {
            err = "layer " + std::to_string(il) + ": unsupported KV head count or missing attn_v on an SWA layer";
            return false;
        }
    }
    const auto* tok = f.find_tensor("token_embd.weight");
    n_vocab = tok ? int(tok->ne[1]) : 0;
    if (n_vocab <= 0) {
        err = "missing token_embd.weight";
        return false;
    }
    return true;
}

bool ModelFile::open(const g4::GGUFFile& f, std::string& err) {
    if (!cfg.parse(f, err)) return false;
    if (f.find_tensor("output.weight")) {
        err = "an untied output.weight is not supported (Gemma 26B A4B ties the embedding)";
        return false;
    }
    Mapper m{f, err};
    const std::int64_t E = cfg.n_embd, V = cfg.n_vocab, X = cfg.n_expert, F = cfg.ff, EF = cfg.expert_ff;
    if (!m.need("token_embd.weight", kMatrix, {E, V}, tok_embd) ||
        !m.need("output_norm.weight", kGgmlF32, {E}, output_norm) ||
        !m.need("rope_freqs.weight", kGgmlF32, {cfg.head_dim_glb / 2}, rope_freqs))
        return false;
    layers.assign(std::size_t(cfg.n_layer), {});
    for (int il = 0; il < cfg.n_layer; ++il) {
        const auto& l = cfg.layers[std::size_t(il)];
        auto& t = layers[std::size_t(il)];
        const std::string b = "blk." + std::to_string(il) + ".";
        const std::int64_t Q = cfg.q_dim(il), KV = cfg.kv_dim(il), D = l.head_dim;
        if (!m.need(b + "attn_norm.weight", kGgmlF32, {E}, t.attn_norm) ||
            !m.need(b + "attn_q.weight", kMatrix, {E, Q}, t.wq) ||
            !m.need(b + "attn_k.weight", kMatrix, {E, KV}, t.wk) ||
            !m.need(b + "attn_v.weight", kMatrix, {E, KV}, t.wv, true) ||
            !m.need(b + "attn_q_norm.weight", kGgmlF32, {D}, t.q_norm) ||
            !m.need(b + "attn_k_norm.weight", kGgmlF32, {D}, t.k_norm) ||
            !m.need(b + "attn_output.weight", kMatrix, {Q, E}, t.wo) ||
            !m.need(b + "post_attention_norm.weight", kGgmlF32, {E}, t.post_attn_norm) ||
            !m.need(b + "ffn_norm.weight", kGgmlF32, {E}, t.ffn_norm) ||
            !m.need(b + "ffn_gate.weight", kMatrix, {E, F}, t.ffn_gate) ||
            !m.need(b + "ffn_up.weight", kMatrix, {E, F}, t.ffn_up) ||
            !m.need(b + "ffn_down.weight", kMatrix, {F, E}, t.ffn_down) ||
            !m.need(b + "post_ffw_norm_1.weight", kGgmlF32, {E}, t.post_ffw_norm_1) ||
            !m.need(b + "pre_ffw_norm_2.weight", kGgmlF32, {E}, t.pre_ffw_norm_2) ||
            !m.need(b + "ffn_gate_inp.weight", kGgmlF32, {E, X}, t.router) ||
            !m.need(b + "ffn_gate_inp.scale", kGgmlF32, {E}, t.router_scale) ||
            !m.need(b + "post_ffw_norm_2.weight", kGgmlF32, {E}, t.post_ffw_norm_2) ||
            !m.need(b + "post_ffw_norm.weight", kGgmlF32, {E}, t.post_ffw_norm) ||
            !m.need(b + "layer_output_scale.weight", kGgmlF32, {1}, t.out_scale) ||
            !m.need(b + "ffn_down_exps.scale", kGgmlF32, {X}, t.down_scale))
            return false;
        const Bytes experts_before = m.total;
        if (!m.need(b + "ffn_gate_up_exps.weight", kMatrix, {E, 2 * EF, X}, t.gate_up_exps) ||
            !m.need(b + "ffn_down_exps.weight", kMatrix, {EF, E, X}, t.down_exps))
            return false;
        expert_bytes += m.total - experts_before;
        cfg.layers[std::size_t(il)].gate_up_bytes = t.gate_up_exps.bytes / std::size_t(X);
        cfg.layers[std::size_t(il)].down_bytes = t.down_exps.bytes / std::size_t(X);
        if (bool(t.wv) == l.k_eq_v) {
            err = b + "attn_v presence disagrees with the layer configuration";
            return false;
        }
    }
    if (std::any_of(layers.begin(), layers.end(), [](const auto& t) {
            return t.gate_up_exps.type != kGgmlQ4_0 || t.down_exps.type != kGgmlQ4_0;
        })) cfg.use_expert_bytes();
    tensor_bytes = m.total;
    q4_0_tensors = m.q4;
    f32_tensors = m.f32;
    for (const auto& t : f.tensors()) {
        if (!m.mapped.count(t.name)) {
            // An unmapped tensor means a different variant (e.g. MTP heads); refuse instead of ignoring it.
            err = "unexpected tensor " + t.name + " in the Gemma 26B A4B GGUF";
            return false;
        }
    }
    return true;
}

bool ModelFile::open(const std::string& file, std::string& err) {
    g4::GGUFFile f;
    if (!f.open(file, err)) return false;
    if (!open(f, err)) return false;
    path = file;
    std::error_code ec;
    const auto size = std::filesystem::file_size(std::filesystem::path(file), ec);
    if (ec) {
        err = "cannot stat " + file;
        return false;
    }
    for (const auto& t : f.tensors()) {
        if (t.abs_offset + t.nbytes > size) {
            err = "tensor " + t.name + " extends past the end of the file (truncated download?)";
            return false;
        }
    }
    return true;
}

const char* placement_name(PlacementPolicy p) { return p == PlacementPolicy::Uniform ? "uniform" : "layer"; }

PlacementPolicy placement_from_environment() {
    const char* v = std::getenv("MOFU_G4MOE_PLACEMENT");
    if (!v || !*v || std::strcmp(v, "layer") == 0) return PlacementPolicy::Layer;
    if (std::strcmp(v, "uniform") == 0) return PlacementPolicy::Uniform;
    throw std::invalid_argument(std::string("MOFU_G4MOE_PLACEMENT must be layer or uniform, got '") + v + "'");
}

namespace {
// Preference order of one layer: ranked experts first, then the rotated default order.
std::vector<int> layer_order(const Config& c, const std::vector<std::vector<int>>* ranking, int il) {
    std::vector<int> order;
    if (ranking && std::size_t(il) < ranking->size()) {
        for (int e : (*ranking)[std::size_t(il)])
            if (e >= 0 && e < c.n_expert && std::find(order.begin(), order.end(), e) == order.end())
                order.push_back(e);
    }
    for (int i = 0; i < c.n_expert; ++i) {
        const int e = (i + il * 37) % c.n_expert;
        if (std::find(order.begin(), order.end(), e) == order.end()) order.push_back(e);
    }
    return order;
}
} // namespace

ExpertPlacement place_experts(const Config& c, std::size_t resident_total,
                              const std::vector<std::vector<int>>* ranking, PlacementPolicy policy) {
    ExpertPlacement p;
    p.layers = c.n_layer;
    p.experts = c.n_expert;
    const std::size_t all = std::size_t(c.n_layer) * std::size_t(c.n_expert);
    resident_total = std::min(resident_total, all);
    p.slot.assign(std::size_t(c.n_layer), std::vector<std::int16_t>(std::size_t(c.n_expert), -1));
    p.resident.assign(std::size_t(c.n_layer), 0);
    const std::size_t base = resident_total / std::size_t(c.n_layer), extra = resident_total % std::size_t(c.n_layer);
    const std::size_t full = resident_total / std::size_t(c.n_expert), rem = resident_total % std::size_t(c.n_expert);
    p.first_cold_layer = c.n_layer;
    for (int il = 0; il < c.n_layer; ++il) {
        const std::size_t l = std::size_t(il);
        const int count = policy == PlacementPolicy::Uniform ? int(base + (l < extra ? 1 : 0))
                          : l < full                         ? c.n_expert
                          : l == full                        ? int(rem)
                                                             : 0;
        std::vector<int> order;
        if (count > 0 && count < c.n_expert) {
            order = layer_order(c, ranking, il);
        } else if (count == c.n_expert) {
            order.resize(std::size_t(c.n_expert));
            std::iota(order.begin(), order.end(), 0);
        }
        // Slots follow the expert index so the resident case keeps the GGUF layout (slot == expert).
        std::vector<int> chosen(order.begin(), order.begin() + count);
        std::sort(chosen.begin(), chosen.end());
        for (std::size_t s = 0; s < chosen.size(); ++s) p.slot[l][std::size_t(chosen[s])] = std::int16_t(s);
        p.resident[l] = count;
        p.resident_total += std::size_t(count);
        if (count == c.n_expert) ++p.full_layers;
        else if (p.first_cold_layer == c.n_layer) p.first_cold_layer = il;
    }
    p.cold_total = all - p.resident_total;
    return p;
}

std::vector<int> expert_order(const Config& c, const std::vector<std::vector<int>>* ranking) {
    std::vector<int> ids;
    ids.reserve(std::size_t(c.n_layer) * std::size_t(c.n_expert));
    for (int il = 0; il < c.n_layer; ++il)
        for (int e : layer_order(c, ranking, il)) ids.push_back(il * c.n_expert + e);
    return ids;
}

rdna4::runtime::ElasticKvPlan elastic_kv_plan(const Config& c, unsigned context, std::size_t pinned) {
    rdna4::runtime::ElasticKvSpec s;
    for (const auto& l : c.layers) {
        if (l.swa) continue;
        // Q8_0 KV: int8 values and one FP16 scale per 32 values, for V and (unless K = V) K.
        for (int b = 0; b < (l.k_eq_v ? 1 : 2); ++b) {
            s.arrays.push_back({unsigned(l.n_head_kv), Bytes(l.head_dim)});
            s.arrays.push_back({unsigned(l.n_head_kv), Bytes(l.head_dim) / 32 * 2});
        }
    }
    s.max_cap = context;
    s.expert_bytes = c.expert_bytes();
    s.experts = std::size_t(c.n_layer) * std::size_t(c.n_expert);
    s.pinned = pinned;
    return rdna4::runtime::ElasticKvPlan(std::move(s));
}

ElasticExperts::ElasticExperts(const Config& c, const rdna4::runtime::ElasticKvPlan& plan,
                               const std::vector<std::vector<int>>* ranking)
    : order(expert_order(c, ranking)) {
    const std::size_t n = std::size_t(c.n_expert);
    first_layer = int(plan.spec().pinned / n);
    end_layer = int((plan.peak() + n - 1) / n);
}

Bytes ElasticExperts::layer_offset(const Config& c, const rdna4::runtime::ElasticKvPlan& plan, int layer) const {
    return plan.record_offset(std::min(plan.peak(), std::size_t(layer + 1) * std::size_t(c.n_expert)) - 1);
}

ExpertPlacement ElasticExperts::placement(const Config& c, const rdna4::runtime::ElasticKvPlan& plan,
                                          std::size_t resident, const std::vector<std::vector<int>>* ranking) const {
    auto p = place_experts(c, resident, ranking, PlacementPolicy::Layer);
    const std::size_t n = std::size_t(c.n_expert);
    for (int il = first_layer; il < end_layer; ++il) {
        const std::size_t begin = std::size_t(il) * n, end = std::min(plan.peak(), begin + n);
        for (std::size_t rank = begin; rank < std::min(end, resident); ++rank)
            p.slot[std::size_t(il)][std::size_t(order[rank]) % n] = std::int16_t(end - 1 - rank);
    }
    return p;
}

bool read_expert_ranking(const std::string& path, const Config& c, std::vector<std::vector<int>>& out,
                         std::string& err) {
    std::ifstream in{std::filesystem::path(path)};
    if (!in) {
        err = "cannot read expert ranking " + path;
        return false;
    }
    out.clear();
    std::string line;
    while (std::getline(in, line) && int(out.size()) < c.n_layer) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        std::vector<int> layer;
        int e;
        while (s >> e) {
            if (e < 0 || e >= c.n_expert) {
                err = "expert index out of range in " + path;
                return false;
            }
            layer.push_back(e);
        }
        out.push_back(std::move(layer));
    }
    return true;
}

} // namespace g4moe
