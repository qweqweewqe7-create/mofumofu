#include "fitq_model.hpp"

#include <rdna4/plan.hpp>

#include <charconv>
#include <cmath>
#include <set>
#include <stdexcept>

namespace mg {
namespace {
using rdna4::Bytes;
using rdna4::fitq::File;
using rdna4::fitq::Kind;
using rdna4::fitq::Tensor;
namespace json = rdna4::json;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("Muse FITQ: " + what); }
void check(bool ok, const std::string& what) { if (!ok) fail(what); }
Bytes align256(Bytes n) { return (n + 255) & ~Bytes(255); }

const json::Value* path(const json::Value* v, std::initializer_list<std::string_view> keys) {
    for (const auto key : keys) v = json::member(v, key);
    return v;
}
double number(const json::Value* config, std::string_view key) {
    const auto* n = json::member(config, key) ? json::member(config, key)->get_if<json::Number>() : nullptr;
    double out{};
    if (n) {
        const auto* end = n->spelling.data() + n->spelling.size();
        const auto [p, ec] = std::from_chars(n->spelling.data(), end, out);
        if (ec == std::errc{} && p == end && std::isfinite(out)) return out;
    }
    fail("the configuration has no number " + std::string(key));
}
int integer(const json::Value* config, std::string_view key) {
    const double v = number(config, key);
    check(v == std::floor(v) && std::fabs(v) <= 0x7fffffff, std::string(key) + " is not an integer");
    return int(v);
}
const json::Array& array(const json::Value* config, std::string_view key) {
    const auto* a = json::member(config, key) ? json::member(config, key)->get_if<json::Array>() : nullptr;
    if (!a) fail("the configuration has no list " + std::string(key));
    return *a;
}
bool names(const json::Value& v, std::string_view text) {
    const auto* s = v.get_if<std::string>();
    return s && *s == text;
}

// Looks tensors up by name and remembers them, so that done() finds records nobody asked for.
class Map {
public:
    explicit Map(const File& f) : file_(f) {}
    const Tensor& matrix(const std::string& name, Bytes rows, Bytes cols) {
        const auto& t = get(name);
        check(t.matrix(), name + " is stored as " + std::string(kind_name(t.kind)) + ", expected a matrix");
        check(t.shape == std::vector<Bytes>{rows, cols}, name + " has the wrong shape");
        check(t.rot_in <= 4096 && t.rot_out <= 128, name + " has a rotation block above the 4096/128 of FITQ 1.0 engines");
        return t;
    }
    const Tensor& exact(const std::string& name, std::vector<Bytes> shape) {
        const auto& t = get(name);
        check(t.kind == Kind::Exact && t.dtype == "BF16", name + " is not exact BF16");
        check(t.shape == shape, name + " has the wrong shape");
        return t;
    }
    // Matrices that multiply the same activation share its rotation.
    static void same_input(const Tensor& a, const Tensor& b) {
        check(a.rot_in == b.rot_in && a.sign_in == b.sign_in, a.name + " and " + b.name + " do not share their input rotation");
    }
    void done() const {
        for (const auto& t : file_.tensors())
            check(t.kind == Kind::Signs || used_.contains(t.name), "unexpected tensor " + t.name);
    }

private:
    const Tensor& get(const std::string& name) {
        used_.insert(name);
        return file_.at(name);
    }
    const File& file_;
    std::set<std::string, std::less<>> used_;
};

Bytes sign_bytes(Bytes n) { return 4 * ((n + 31) / 32); }

// rows or cols below the matrix's own: a shard.
void add_matrix(FitqBytes& b, const Tensor& t, Bytes rows, Bytes cols) {
    const Bytes data = align256(t.data.bytes / t.rows() * rows / t.cols() * cols);
    (t.kind == Kind::Plain8 ? b.plain8 : b.streams) += data;
    b.scales += align256(2 * rows);
    if (t.out_signs) b.out_signs += align256(sign_bytes(rows));
}
void add_matrix(FitqBytes& b, const Tensor& t) { add_matrix(b, t, t.rows(), t.cols()); }

void add_exact(FitqBytes& b, const Tensor& t) { b.exact += align256(2 * t.data.bytes); } // BF16 -> FP32

std::string target_layer(const File& f, int il) { return f.name_of("layers") + std::to_string(il) + "."; }

std::string final_norm(const File& f) {
    // meta.names has no key for it: "<prefix>layers." and "<prefix>norm.weight".
    const auto& layers = f.name_of("layers");
    check(layers.ends_with("layers."), "meta.names.layers does not end in layers.");
    return layers.substr(0, layers.size() - 7) + "norm.weight";
}
} // namespace

MuseConfig fitq_config(const File& f) {
    const auto* model = json::member(&f.meta(), "model");
    const auto* type = json::string_member(model, "model_type");
    check(type && *type == "muse_glimmer", "the checkpoint is not a muse_glimmer model");
    const auto* partial = json::member(&f.meta(), "partial");
    check(!partial || std::holds_alternative<std::nullptr_t>(partial->data), "the checkpoint holds only some layers");
    const auto* text = path(model, {"config", "text_config"});
    check(text, "the header has no text configuration");

    MuseConfig c;
    const auto expect = [&](std::string_view key, int32_t supported) {
        const int v = integer(text, key);
        check(v == supported, std::string(key) + " is " + std::to_string(v) + ", the engine supports " + std::to_string(supported));
    };
    expect("num_hidden_layers", c.n_layers);
    expect("hidden_size", c.n_embd);
    expect("intermediate_size", c.n_ff);
    expect("num_attention_heads", c.n_head);
    expect("num_key_value_heads", c.n_head_kv);
    expect("head_dim", c.head_dim);
    expect("vocab_size", c.n_vocab);
    expect("sliding_window", c.swa_window);
    c.rms_eps = float(number(text, "rms_norm_eps"));
    c.post_norm_eps = float(number(text, "post_norm_eps"));
    c.rope_freq_base = float(number(json::member(text, "rope_parameters"), "rope_theta"));
    c.logit_scale = float(number(text, "output_multiplier"));
    c.final_logit_softcap = float(number(text, "final_logit_softcapping"));
    check(std::fabs(number(text, "qk_scale_factor") - 3.87) < 1e-9, "qk_scale_factor is not 3.87");
    const auto& kinds = array(text, "layer_types");
    check(kinds.size() == std::size_t(c.n_layers), "layer_types does not match the layer count");
    for (const auto& kind : kinds) {
        check(names(kind, "sliding_attention") || names(kind, "full_attention"), "unknown layer type");
        c.is_swa.push_back(names(kind, "sliding_attention"));
    }
    check(c.n_global_layers() == c.n_layers / 4, "unexpected number of full attention layers");

    Map map(f);
    const Bytes H = Bytes(c.n_embd), Q = Bytes(c.n_head * c.head_dim), KV = Bytes(c.n_head_kv * c.head_dim), FF = Bytes(c.n_ff);
    map.exact(f.name_of("embedding"), {Bytes(c.n_vocab), H});
    map.exact(final_norm(f), {H});
    const auto& head = map.matrix(f.name_of("head"), Bytes(c.n_vocab), H);
    check(head.rot_out == 1, "the output head has an output rotation");
    for (int il = 0; il < c.n_layers; ++il) {
        const auto p = target_layer(f, il);
        for (const auto* norm : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"})
            map.exact(p + norm + ".weight", {H});
        const auto& q = map.matrix(p + "self_attn.q_proj.weight", Q, H);
        Map::same_input(q, map.matrix(p + "self_attn.k_proj.weight", KV, H));
        Map::same_input(q, map.matrix(p + "self_attn.v_proj.weight", KV, H));
        Map::same_input(q, map.matrix(p + "self_attn.gate_proj.weight", Q, H));
        map.matrix(p + "self_attn.o_proj.weight", H, Q);
        const auto& gate = map.matrix(p + "mlp.gate_proj.weight", FF, H);
        Map::same_input(gate, map.matrix(p + "mlp.up_proj.weight", FF, H));
        map.matrix(p + "mlp.down_proj.weight", H, FF);
    }
    map.done();
    return c;
}

FitqBytes fitq_target_bytes(const File& f, const MuseConfig& c, const MuseRankShard& shard) {
    const Bytes q = Bytes(shard.q_head_count) * Bytes(c.head_dim), ff = Bytes(shard.ff_count), vocab = Bytes(shard.vocab_count);
    const bool whole = shard.q_head_count == c.n_head && shard.ff_count == c.n_ff && shard.vocab_count == c.n_vocab;
    const auto block = [&](const Tensor& t, bool columns, Bytes start, Bytes count) {
        const Bytes step = std::max<Bytes>(16, columns ? t.rot_in : t.rot_out);
        if (!count || start % step || count % step)
            throw std::invalid_argument("Muse FITQ: a shard of " + t.name + " cuts a rotation block of " + std::to_string(step));
    };
    FitqBytes b;
    b.host = f.at(f.name_of("embedding")).data.bytes;
    b.constants = 2 * align256(4 * Bytes(c.head_dim)); // Q and K norms
    add_exact(b, f.at(final_norm(f)));
    const auto& head = f.at(f.name_of("head"));
    block(head, false, Bytes(shard.vocab_start), vocab);
    add_matrix(b, head, vocab, head.cols());
    Bytes unused_down_signs = 0;
    for (int il = 0; il < c.n_layers; ++il) {
        const auto p = target_layer(f, il);
        for (const auto* norm : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"})
            add_exact(b, f.at(p + norm + ".weight"));
        for (const auto* name : {"self_attn.q_proj.weight", "self_attn.gate_proj.weight"}) {
            const auto& t = f.at(p + name);
            block(t, false, Bytes(shard.q_head_start) * Bytes(c.head_dim), q);
            add_matrix(b, t, q, t.cols());
        }
        for (const auto* name : {"self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight"})
            add_matrix(b, f.at(p + name));
        for (const auto* name : {"mlp.gate_proj.weight", "mlp.up_proj.weight"}) {
            const auto& t = f.at(p + name);
            block(t, false, Bytes(shard.ff_start), ff);
            add_matrix(b, t, ff, t.cols());
        }
        const auto& down = f.at(p + "mlp.down_proj.weight");
        block(down, true, Bytes(shard.ff_start), ff);
        add_matrix(b, down, down.rows(), ff);
        if (!whole && !down.sign_in.empty())
            unused_down_signs += align256(sign_bytes(down.cols())) - align256(sign_bytes(ff));
    }
    for (const auto& t : f.tensors()) if (t.kind == Kind::Signs) b.in_signs += align256(t.data.bytes);
    b.in_signs -= unused_down_signs;
    return b;
}

dfl::DflashConfig fitq_drafter_config(const File& f) {
    const auto* drafter = json::member(&f.meta(), "drafter");
    check(drafter, "the file is not a drafter");
    const auto* config = path(drafter, {"source", "config"});
    check(config && json::member(config, "architectures"), "the drafter has no configuration");
    const auto& archs = array(config, "architectures");
    check(archs.size() == 1 && names(archs[0], "DFlash2DraftModel"), "the drafter is not a DFlash-2 model");
    const auto* flash = json::member(config, "dflash_config");
    dfl::DflashConfig c;
    c.n_layers = integer(config, "num_hidden_layers");
    c.n_embd = integer(config, "hidden_size");
    c.n_ff = integer(config, "intermediate_size");
    c.n_head = integer(config, "num_attention_heads");
    c.n_head_kv = integer(config, "num_key_value_heads");
    c.head_dim = c.value_dim = integer(config, "head_dim");
    const auto* causal = json::member(config, "is_causal") ? json::member(config, "is_causal")->get_if<bool>() : nullptr;
    c.causal = !causal || *causal;
    c.window = integer(config, "sliding_window");
    c.rope_base = float(number(json::member(config, "rope_parameters"), "rope_theta"));
    c.eps = float(number(config, "rms_norm_eps"));
    c.block_size = integer(flash, "block_size");
    c.conv_kernel = integer(flash, "conv_kernel_size");
    c.conv_group = integer(flash, "conv_group_size");
    c.selector_rank = integer(flash, "selector_rank");
    c.selector_top_k = integer(flash, "selector_top_k");
    c.mask_token = integer(flash, "mask_token_id");
    for (const auto& id : array(flash, "target_layer_ids")) {
        const json::Value entry(json::Object{{"id", id}});
        c.target_layers.push_back(integer(&entry, "id") + 1);
    }
    for (const auto& kind : array(config, "layer_types"))
        check(names(kind, "sliding_attention"), "only an all-sliding-window drafter is supported");
    dfl::TargetShape target;
    check(integer(config, "vocab_size") == target.n_vocab && integer(config, "num_target_layers") == target.n_layers,
          "the drafter belongs to a target with another shape");
    try {
        c.validate(target);
    } catch (const std::invalid_argument& e) {
        fail(e.what());
    }

    Map map(f);
    const Bytes H = Bytes(c.n_embd), Q = Bytes(c.q_dim()), KV = Bytes(c.kv_dim()), FF = Bytes(c.n_ff), R = Bytes(c.selector_rank);
    const auto matrix = [&](const std::string& name, Bytes rows, Bytes cols) {
        check(map.matrix(name, rows, cols).rot_out == 1, name + " has an output rotation");
    };
    const auto plain = [&](const std::string& name, Bytes rows, Bytes cols) {
        const auto& t = map.matrix(name, rows, cols);
        check(t.kind == Kind::Plain8 && t.rot_in == 1 && t.rot_out == 1, name + " is not unrotated plain8");
    };
    matrix("fc.weight", H, Bytes(c.fc_in()));
    map.exact("hidden_norm.weight", {H});
    map.exact("norm.weight", {H});
    plain("candidate_selector.hidden_projection.weight", R, H);
    plain("candidate_selector.predecessor_codebook", Bytes(target.n_vocab), R);
    plain("candidate_selector.successor_codebook", Bytes(target.n_vocab), R);
    for (int il = 0; il < c.n_layers; ++il) {
        const auto p = f.name_of("layers") + std::to_string(il) + ".";
        for (const auto* conv : {"attention_conv", "mlp_conv"}) {
            map.exact(p + conv + ".base_kernel", {2, Bytes(c.conv_kernel), H});
            plain(p + conv + ".kernel_projection.weight", Bytes(c.conv_proj_rows()), H);
        }
        map.exact(p + "input_layernorm.weight", {H});
        map.exact(p + "post_attention_layernorm.weight", {H});
        map.exact(p + "self_attn.q_norm.weight", {Bytes(c.head_dim)});
        map.exact(p + "self_attn.k_norm.weight", {Bytes(c.head_dim)});
        matrix(p + "self_attn.q_proj.weight", Q, H);
        matrix(p + "self_attn.k_proj.weight", KV, H);
        matrix(p + "self_attn.v_proj.weight", KV, H);
        matrix(p + "self_attn.o_proj.weight", H, Q);
        matrix(p + "mlp.gate_proj.weight", FF, H);
        matrix(p + "mlp.up_proj.weight", FF, H);
        matrix(p + "mlp.down_proj.weight", H, FF);
    }
    map.done();
    return c;
}

FitqBytes fitq_drafter_bytes(const File& f, const dfl::DflashConfig&) {
    FitqBytes b;
    for (const auto& t : f.tensors()) {
        if (t.name.ends_with("_codebook")) b.host += t.bytes(); // Read by the selector walk on the CPU.
        else if (t.kind == Kind::Signs) b.in_signs += align256(t.data.bytes);
        else if (t.kind == Kind::Exact) add_exact(b, t);
        else add_matrix(b, t);
    }
    return b;
}

void fitq_check_pair(const File& target, const File& drafter) {
    const auto* wanted = path(&drafter.meta(), {"drafter", "target"});
    const auto* model = json::member(&target.meta(), "model");
    for (const auto* key : {"model_type", "config_sha256"}) {
        const auto *a = json::string_member(wanted, key), *b = json::string_member(model, key);
        check(a && b && *a == *b, std::string("the drafter was made for another target model (") + key + " differs)");
    }
    // Only drafters pinned to one quantized file carry this.
    if (json::member(wanted, "weights_sha256")) {
        const auto* pinned = json::string_member(wanted, "weights_sha256");
        check(pinned && *pinned == target.weights_sha256(), "the drafter was made for another quantization of the target");
    }
}

std::string fitq_unreadable(const File& f) {
    for (const auto& t : f.tensors()) {
        if (!t.code) continue;
        const auto code = t.code->name;
        if (code != "t2" && code != "t4" && code != "t5" && code != "t6")
            return "The engine cannot read the FITQ code " + std::string(code) + " of " + t.name + ". It reads t2, t4, t5 and t6.";
    }
    return {};
}

rdna4::WeightIndex fitq_index(const std::filesystem::path& requested) {
    auto file = std::make_shared<const File>(File::open(requested));
    rdna4::WeightIndex w;
    if (json::member(&file->meta(), "drafter")) {
        const auto c = fitq_drafter_config(*file);
        w.model = {"dflash", std::uint32_t(c.n_layers), std::uint32_t(c.n_embd)};
    } else {
        const auto* type = json::string_member(json::member(&file->meta(), "model"), "model_type");
        // Named so that no backend for GGUF files of the same model takes it.
        if (!type || *type != "muse_glimmer") w.model.architecture = "fitq:" + (type ? *type : std::string("unknown"));
        else {
            const auto c = fitq_config(*file);
            w.model = {"muse-glimmer", std::uint32_t(c.n_layers), std::uint32_t(c.n_embd)};
            const auto* text = path(&file->meta(), {"model", "config", "text_config"});
            // The keys of the GGUF, where the rest of the runtime looks them up.
            w.metadata = {{"muse-glimmer.block_count", c.n_layers}, {"muse-glimmer.embedding_length", c.n_embd},
                          {"muse-glimmer.feed_forward_length", c.n_ff}, {"muse-glimmer.attention.head_count", c.n_head},
                          {"muse-glimmer.attention.head_count_kv", c.n_head_kv},
                          {"muse-glimmer.context_length", number(text, "max_position_embeddings")}};
        }
    }
    for (const auto& t : file->tensors()) {
        // GGUF lists the fastest dimension first. FITQ kinds have no GGUF type number.
        w.tensors.push_back({t.name, t.dtype == "BF16" ? 30u : rdna4::fitq_tensor_type, 0,
                             {t.shape.rbegin(), t.shape.rend()}, t.data.offset, t.bytes()});
        w.bytes += t.bytes();
    }
    w.files = {file->path()};
    w.file_bytes = file->size();
    w.fitq = std::move(file);
    return w;
}
} // namespace mg

namespace rdna4 {
MuseDrafterCost muse_drafter_cost(const std::filesystem::path& path, const WeightIndex& target) {
    const auto w = inspect(path);
    if (w.model.architecture != "dflash")
        throw std::invalid_argument("the drafter of Muse-Glimmer has to be a DFlash-2 model (*.fitq or GGUF)");
    if (w.model.hidden != target.model.hidden) throw std::invalid_argument("the drafter does not fit the hidden size of the target");
    MuseDrafterCost cost;
    cost.layers = w.model.layers;
    if (w.fitq) {
        if (target.fitq) mg::fitq_check_pair(*target.fitq, *w.fitq);
        if (auto why = mg::fitq_unreadable(*w.fitq); !why.empty()) throw std::invalid_argument("drafter: " + why);
        const auto bytes = mg::fitq_drafter_bytes(*w.fitq, mg::fitq_drafter_config(*w.fitq));
        cost.fitq = true;
        cost.gpu = bytes.gpu();
        cost.host = bytes.host;
        return cost;
    }
    // As the engine uploads it: 256-byte aligned, the two selector tables stay in host memory.
    for (const auto& t : w.tensors)
        if (t.name == "selector_predecessor.weight" || t.name == "selector_successor.weight") cost.host += t.bytes;
        else cost.gpu += mg::align256(t.bytes);
    return cost;
}
} // namespace rdna4
