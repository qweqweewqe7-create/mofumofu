#include "config.hpp"

#include "../muse_glimmer/kv_q8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace q35 {
namespace {
using rdna4::Tensor;
using rdna4::WeightIndex;

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error("qwen35: " + why); }

struct Keys {
    const WeightIndex& index;
    std::string prefix;

    std::optional<double> number(const std::string& key) const {
        const auto it = index.metadata.find(prefix + key);
        return it == index.metadata.end() ? std::nullopt : std::optional(it->second);
    }
    const std::vector<double>* list(const std::string& key) const {
        const auto it = index.arrays.find(prefix + key);
        return it == index.arrays.end() ? nullptr : &it->second;
    }
    int whole(const std::string& key, double value, int least) const {
        if (!(value >= least) || value > 1 << 30 || value != std::floor(value))
            fail("metadata " + prefix + key + " is out of range");
        return int(value);
    }
    int integer(const std::string& key) const {
        const auto value = number(key);
        if (!value) fail("missing metadata " + prefix + key);
        return whole(key, *value, 1);
    }
    int integer_or(const std::string& key, int fallback) const {
        const auto value = number(key);
        return value ? whole(key, *value, 0) : fallback;
    }
    float real(const std::string& key) const {
        const auto value = number(key);
        if (!value) fail("missing metadata " + prefix + key);
        if (!std::isfinite(*value) || *value <= 0) fail("metadata " + prefix + key + " is out of range");
        return float(*value);
    }
    // llama.cpp does not read these for this architecture. A file that sets one expects something else.
    void neutral(const std::string& key) const {
        const auto value = number(key);
        if (value && *value != 0 && *value != 1) fail("metadata " + prefix + key + " is not supported");
    }
};

class Tensors {
public:
    explicit Tensors(const WeightIndex& index) : index_(index) {
        for (const auto& t : index.tensors)
            if (!by_name_.emplace(t.name, &t).second) fail("duplicate tensor " + t.name);
    }
    const Tensor* find(const std::string& name) const {
        const auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : it->second;
    }
    View matrix(const std::string& name, int cols, int rows, int slabs = 1) {
        const auto* t = find(name);
        if (!t) fail("missing tensor " + name);
        std::vector<Bytes> want{Bytes(cols), Bytes(rows), Bytes(slabs)};
        auto have = t->dimensions;
        while (want.size() > 1 && want.back() == 1) want.pop_back();
        while (have.size() > 1 && have.back() == 1) have.pop_back();
        if (have != want) fail("tensor " + name + " is " + shape(have) + ", expected " + shape(want));
        if (!supported_type(t->type)) fail("tensor " + name + " has the unsupported GGML type " + std::to_string(t->type));
        const View view{t, cols, rows, 0, rows};
        if (!view.row_bytes()) fail("rows of " + name + " are not whole quantization blocks");
        if (t->bytes != Bytes(view.row_bytes()) * Bytes(rows) * Bytes(slabs)) fail("tensor " + name + " has a wrong byte count");
        used_.insert(t);
        return view;
    }
    // Norms, biases and the convolution are never quantized.
    View plain(const std::string& name, int cols, int rows = 1) {
        const auto view = matrix(name, cols, rows);
        if (view.type() != QType::F32 && view.type() != QType::F16 && view.type() != QType::BF16) fail("tensor " + name + " has to be F32, F16 or BF16");
        return view;
    }
    void finish() const {
        for (const auto& t : index_.tensors)
            if (!used_.contains(&t)) fail("unexpected tensor " + t.name);
    }
private:
    static std::string shape(const std::vector<Bytes>& dims) {
        std::string out;
        for (const auto d : dims) out += (out.empty() ? "[" : ", ") + std::to_string(d);
        return out + "]";
    }
    const WeightIndex& index_;
    std::unordered_map<std::string_view, const Tensor*> by_name_;
    std::unordered_set<const Tensor*> used_;
};

Config read_config(const WeightIndex& w) {
    Config c;
    const auto& arch = w.model.architecture;
    if (arch != "qwen35" && arch != "qwen35moe") fail("architecture '" + arch + "' is another model");
    c.moe = arch == "qwen35moe";
    const Keys keys{w, arch + "."};
    c.blocks = keys.integer("block_count");
    c.nextn = keys.integer_or("nextn_predict_layers", 0);
    if (c.nextn >= c.blocks) fail("nextn_predict_layers leaves no layers");
    c.layers = c.blocks - c.nextn;
    c.E = keys.integer("embedding_length");
    c.context = keys.integer("context_length");
    c.heads = keys.integer("attention.head_count");
    c.kv_heads = keys.integer("attention.head_count_kv");
    c.head_dim = keys.integer("attention.key_length");
    if (keys.integer("attention.value_length") != c.head_dim) fail("key and value lengths differ");
    if (c.heads % c.kv_heads || c.head_dim % 32) fail("unsupported attention heads");
    c.eps = keys.real("attention.layer_norm_rms_epsilon");
    c.conv = keys.integer("ssm.conv_kernel");
    c.state_dim = keys.integer("ssm.state_size");
    c.key_heads = keys.integer("ssm.group_count");
    c.value_heads = keys.integer("ssm.time_step_rank");
    c.inner = keys.integer("ssm.inner_size");
    if (c.conv != 4 || c.state_dim != 128 || Bytes(c.inner) != Bytes(c.value_heads) * 128 || c.value_heads % c.key_heads)
        fail("unsupported linear attention shape");
    c.rope_base = keys.real("rope.freq_base");
    c.rope_dims = keys.integer("rope.dimension_count");
    const auto* sections = keys.list("rope.dimension_sections");
    if (!sections || sections->size() != 4) fail("metadata " + keys.prefix + "rope.dimension_sections needs four entries");
    Bytes covered = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        c.rope_sections[i] = keys.whole("rope.dimension_sections", (*sections)[i], 0);
        covered += Bytes(c.rope_sections[i]);
    }
    if (c.rope_dims % 2 || c.rope_dims > c.head_dim || covered != Bytes(c.rope_dims / 2)) fail("unsupported rotary sections");
    for (const auto* key : {"rope.scaling.factor", "rope.scale_linear", "attention.scale", "expert_weights_scale"}) keys.neutral(key);

    c.ff = keys.integer_or("feed_forward_length", 0);
    if (c.moe) {
        c.experts = keys.integer("expert_count");
        c.top = keys.integer("expert_used_count");
        if (c.top > c.experts) fail("more experts are used than there are");
        if (const auto* each = keys.list("expert_feed_forward_length")) {
            if (each->empty() || std::ranges::any_of(*each, [&](double v) { return v != each->front(); }))
                fail("expert widths that differ between layers are not supported");
            c.expert_ff = keys.whole("expert_feed_forward_length", each->front(), 1);
        } else c.expert_ff = keys.integer_or("expert_feed_forward_length", 0);
        if (!c.expert_ff) c.expert_ff = c.ff / c.top;
        c.shared_ff = keys.integer_or("expert_shared_feed_forward_length", 0);
        if (!c.shared_ff) c.shared_ff = c.ff;
        if (!c.expert_ff || !c.shared_ff) fail("missing expert feed-forward lengths");
    } else {
        if (!c.ff) fail("missing metadata " + keys.prefix + "feed_forward_length");
        if (keys.integer_or("expert_count", 0)) fail("a dense model cannot have experts");
    }

    const int interval = keys.integer_or("full_attention_interval", 4);
    const auto* listed = keys.list("attention.recurrent_layers");
    if (listed && listed->size() < std::size_t(c.blocks)) fail("attention.recurrent_layers is too short");
    if (!listed && !interval) fail("full_attention_interval is zero");
    for (int i = 0; i < c.blocks; ++i)
        c.recurrent.push_back(listed ? (*listed)[std::size_t(i)] != 0 : i < c.layers && (i + 1) % interval != 0);
    for (int i = c.layers; i < c.blocks; ++i)
        if (c.recurrent[std::size_t(i)]) fail("draft blocks with linear attention are not supported");
    return c;
}

Block read_block(Tensors& tensors, const Config& c, int i) {
    const auto at = "blk." + std::to_string(i) + ".";
    Block b;
    b.recurrent = c.recurrent[std::size_t(i)] != 0;
    b.mixer_norm = tensors.plain(at + "attn_norm.weight", c.E);
    b.ffn_norm = tensors.plain(at + "post_attention_norm.weight", c.E);
    // Some files store matrices with the same input as one.
    if (b.recurrent) {
        if (tensors.find(at + "attn_qkv_gate.weight")) {
            const auto all = tensors.matrix(at + "attn_qkv_gate.weight", c.E, c.channels() + c.inner);
            b.qkv = all.part(0, c.channels());
            b.gate = all.part(c.channels(), c.inner);
        } else {
            b.qkv = tensors.matrix(at + "attn_qkv.weight", c.E, c.channels());
            b.gate = tensors.matrix(at + "attn_gate.weight", c.E, c.inner);
        }
        if (tensors.find(at + "ssm_beta_alpha.weight")) {
            const auto both = tensors.matrix(at + "ssm_beta_alpha.weight", c.E, 2 * c.value_heads);
            b.beta = both.part(0, c.value_heads);
            b.alpha = both.part(c.value_heads, c.value_heads);
        } else {
            b.beta = tensors.matrix(at + "ssm_beta.weight", c.E, c.value_heads);
            b.alpha = tensors.matrix(at + "ssm_alpha.weight", c.E, c.value_heads);
        }
        b.conv = tensors.plain(at + "ssm_conv1d.weight", c.conv, c.channels());
        b.dt = tensors.plain(at + "ssm_dt.bias", c.value_heads);
        b.decay = tensors.plain(at + "ssm_a", c.value_heads);
        b.state_norm = tensors.plain(at + "ssm_norm.weight", c.state_dim);
        b.out = tensors.matrix(at + "ssm_out.weight", c.inner, c.E);
    } else {
        const int q = 2 * c.heads * c.head_dim, kv = c.kv_heads * c.head_dim;
        if (tensors.find(at + "attn_qkv.weight")) {
            const auto all = tensors.matrix(at + "attn_qkv.weight", c.E, q + 2 * kv);
            b.q = all.part(0, q);
            b.k = all.part(q, kv);
            b.v = all.part(q + kv, kv);
        } else {
            b.q = tensors.matrix(at + "attn_q.weight", c.E, q);
            b.k = tensors.matrix(at + "attn_k.weight", c.E, kv);
            b.v = tensors.matrix(at + "attn_v.weight", c.E, kv);
        }
        b.q_norm = tensors.plain(at + "attn_q_norm.weight", c.head_dim);
        b.k_norm = tensors.plain(at + "attn_k_norm.weight", c.head_dim);
        b.out = tensors.matrix(at + "attn_output.weight", c.heads * c.head_dim, c.E);
    }
    if (c.moe) {
        b.router = tensors.matrix(at + "ffn_gate_inp.weight", c.E, c.experts);
        if (tensors.find(at + "ffn_gate_up_exps.weight")) {
            const auto both = tensors.matrix(at + "ffn_gate_up_exps.weight", c.E, 2 * c.expert_ff, c.experts);
            b.expert_gate = both.part(0, c.expert_ff);
            b.expert_up = both.part(c.expert_ff, c.expert_ff);
        } else {
            b.expert_gate = tensors.matrix(at + "ffn_gate_exps.weight", c.E, c.expert_ff, c.experts);
            b.expert_up = tensors.matrix(at + "ffn_up_exps.weight", c.E, c.expert_ff, c.experts);
        }
        b.expert_down = tensors.matrix(at + "ffn_down_exps.weight", c.expert_ff, c.E, c.experts);
        b.shared_router = tensors.matrix(at + "ffn_gate_inp_shexp.weight", c.E, 1);
        b.shared_gate = tensors.matrix(at + "ffn_gate_shexp.weight", c.E, c.shared_ff);
        b.shared_up = tensors.matrix(at + "ffn_up_shexp.weight", c.E, c.shared_ff);
        b.shared_down = tensors.matrix(at + "ffn_down_shexp.weight", c.shared_ff, c.E);
        b.expert_bytes = b.expert_gate.tensor->bytes + b.expert_down.tensor->bytes +
                         (b.expert_up.tensor == b.expert_gate.tensor ? 0 : b.expert_up.tensor->bytes);
    } else {
        b.ffn_gate = tensors.matrix(at + "ffn_gate.weight", c.E, c.ff);
        b.ffn_up = tensors.matrix(at + "ffn_up.weight", c.E, c.ff);
        b.ffn_down = tensors.matrix(at + "ffn_down.weight", c.ff, c.E);
    }
    if (i >= c.layers) {
        const auto next = at + "nextn.";
        b.eh_proj = tensors.matrix(next + "eh_proj.weight", 2 * c.E, c.E);
        b.embed_norm = tensors.plain(next + "enorm.weight", c.E);
        b.hidden_norm = tensors.plain(next + "hnorm.weight", c.E);
        if (tensors.find(next + "embed_tokens.weight")) b.embed = tensors.matrix(next + "embed_tokens.weight", c.E, c.vocab);
        if (tensors.find(next + "shared_head_norm.weight")) b.head_norm = tensors.plain(next + "shared_head_norm.weight", c.E);
        if (tensors.find(next + "shared_head_head.weight")) b.head = tensors.matrix(next + "shared_head_head.weight", c.E, c.vocab);
    }
    return b;
}
} // namespace

int Config::full_layers() const {
    return int(std::count(recurrent.begin(), recurrent.begin() + layers, std::uint8_t{0}));
}
Bytes Config::state_bytes_per_layer() const {
    return sizeof(float) * (Bytes(value_heads) * Bytes(state_dim) * Bytes(state_dim) + Bytes(conv - 1) * Bytes(channels()));
}
Bytes Config::kv_bytes_per_token(bool q8) const {
    return 2 * Bytes(rdna4::kvq8::cache_bytes(q8, std::size_t(kv_heads), std::size_t(head_dim)));
}
Bytes Manifest::expert_bytes() const {
    Bytes sum = 0;
    for (std::size_t i = 0; i < std::size_t(config.layers); ++i) sum += blocks[i].expert_bytes;
    return sum;
}
Bytes Manifest::draft_bytes() const {
    Bytes sum = 0;
    for (std::size_t i = std::size_t(config.layers); i < blocks.size(); ++i) sum += blocks[i].bytes;
    return sum;
}

Record expert_record(const Block& b, const Config& c) {
    const auto round = [](Bytes n) { return (n + 63) / 64 * 64; };
    Record r;
    r.up_at = round(b.expert_gate.row_bytes() * Bytes(c.expert_ff));
    r.down_at = r.up_at + round(b.expert_up.row_bytes() * Bytes(c.expert_ff));
    r.bytes = r.down_at + round(b.expert_down.row_bytes() * Bytes(c.E));
    return r;
}

Work lay_out_work(const Manifest& m, int chunk, Bytes stage) {
    const auto& c = m.config;
    constexpr Bytes one = 4, half = 2; // Bytes of an FP32 and an FP16 value.
    const Bytes S = Bytes(chunk), M = Bytes(mixer_batch(c.moe, chunk)), E = Bytes(c.E), D = Bytes(c.head_dim);
    const Bytes heads = Bytes(c.heads) * D, kv = Bytes(c.kv_heads) * D, gdn = Bytes(c.value_heads), top = Bytes(c.top);
    const Bytes in = std::max(Bytes(c.channels() + c.inner), 2 * heads + 2 * kv), mixed = std::max(Bytes(c.inner), heads);
    const Bytes widest = Bytes(std::max(c.expert_ff, c.shared_ff));
    Work w;
    const auto put = [&](Work::Buffer b, Bytes bytes) {
        w.at[b] = w.total;
        w.size[b] = bytes;
        w.total += (bytes + 255) / 256 * 256;
    };
    put(Work::Counters, 256 * one);
    put(Work::OneNorm, E * one);
    put(Work::OneIn, in * one);
    put(Work::OneGates, 2 * gdn * one);
    put(Work::OneMixed, mixed * one);
    put(Work::OneQuery, heads * half);
    put(Work::Partial, Bytes(kAttentionParts) * Bytes(c.heads) * (D + 8) * one);
    put(Work::OneHidden, (c.moe ? (top + 1) * widest : Bytes(c.ff)) * one);
    put(Work::OneRows, c.moe ? (top + 1) * E * one : 0);
    put(Work::OneOut, E * one);
    put(Work::RouteLogits, c.moe ? Bytes(c.experts + 1) * one : 0);
    put(Work::Picks, top * 16);
    put(Work::RouteWeights, (top + 1) * one);
    put(Work::Logits, Bytes(c.vocab) * one);
    put(Work::BestParts, 256 * 12);
    put(Work::Best, 16);
    put(Work::Found, 16);
    put(Work::X, S * E * one);
    put(Work::Wide, S * E * one);
    const Bytes s_tiles = ((S + 63) / 64) * 64;
    const Bytes m_tiles = ((M + 63) / 64) * 64;
    put(Work::Norm, s_tiles * E * half);
    put(Work::In, M * in * one);
    put(Work::Gates, M * 2 * gdn * one);
    put(Work::Mixed, m_tiles * mixed * half);
    // Of a GDN: convolved queries, keys (twice) and values, its decays, and its outputs in FP32.
    const Bytes padded = (M + 15) / 16 * 16;
    put(Work::Update, std::max(padded * ((3 * Bytes(c.key_heads) * Bytes(c.state_dim) + Bytes(c.inner)) * half + 2 * gdn * one + Bytes(c.inner) * one), M * heads * half));
    put(Work::Out, M * E * one);
    bool differ = false;
    for (std::size_t i = 0; i < std::size_t(c.layers); ++i) {
        const auto& b = m.blocks[i];
        differ |= c.moe ? b.shared_gate.type() != b.shared_up.type() : b.ffn_gate.type() != b.ffn_up.type();
    }
    put(Work::Hidden, (c.moe ? S * top * Bytes(c.expert_ff) : s_tiles * Bytes(c.ff)) * half);
    put(Work::Both, differ ? S * 2 * Bytes(c.moe ? c.shared_ff : c.ff) * one : 0);
    if (c.moe) {
        put(Work::BatchLogits, S * Bytes(c.experts + 1) * one);
        put(Work::Ids, S * top * one);
        put(Work::BatchWeights, S * (top + 1) * one);
        put(Work::Perm, S * top * one);
        put(Work::Tiles, (S * top / 64 + Bytes(c.experts)) * 16);
        put(Work::TileCount, one);
        put(Work::Rows, S * top * E * half);
        put(Work::SharedHidden, s_tiles * Bytes(c.shared_ff) * half);
        put(Work::Shared, S * E * half);
    }
    // The widest input of a product, for all rows of a chunk.
    const int fp8_cols = std::max({c.E, c.moe ? c.shared_ff : c.ff, c.inner, c.heads * c.head_dim});
    put(Work::Fp8, fp8_prefill() ? fp8_bytes(chunk, fp8_cols) : 0);
    put(Work::Stage, stage);
    return w;
}
Bytes scratch_bytes(const Manifest& m, int chunk, Bytes stage) {
    constexpr Bytes mib = 1 << 20;
    return (lay_out_work(m, chunk, stage).total + 8 * mib + mib - 1) / mib * mib;
}

bool fp8_prefill() { // Read at every load.
    const char* v = std::getenv("MOFU_QWEN35_FP8");
    return !(v && *v && std::strtol(v, nullptr, 10) == 0);
}

bool supported_type(std::uint32_t type) { return rdna4::kernels::block_elems(static_cast<QType>(type)) > 0; }

Manifest read_manifest(const WeightIndex& w) {
    Manifest m;
    auto& c = m.config = read_config(w);
    Tensors tensors(w);
    if (tensors.find("d2t")) fail("this file is a drafter with a reduced vocabulary, not a model to run by itself");
    const auto* embed = tensors.find("token_embd.weight");
    if (!embed || embed->dimensions.size() != 2 || !embed->dimensions[1] || embed->dimensions[1] > 1 << 24)
        fail("missing or malformed token_embd.weight");
    c.vocab = int(embed->dimensions[1]);
    c.tied = !tensors.find("output.weight");
    m.embed = tensors.matrix("token_embd.weight", c.E, c.vocab);
    m.head = c.tied ? m.embed : tensors.matrix("output.weight", c.E, c.vocab);
    m.norm = tensors.plain("output_norm.weight", c.E);
    const auto prefix = [](int i) { return "blk." + std::to_string(i) + "."; };
    // A target-only file may still count the draft blocks it dropped.
    c.draft = c.nextn && std::ranges::any_of(w.tensors, [&](const Tensor& t) { return t.name.starts_with(prefix(c.layers)); });
    for (int i = 0; i < (c.draft ? c.blocks : c.layers); ++i) {
        auto& block = m.blocks.emplace_back(read_block(tensors, c, i));
        for (const auto& t : w.tensors)
            if (t.name.starts_with(prefix(i))) block.bytes += t.bytes;
    }
    tensors.finish();
    return m;
}
} // namespace q35
