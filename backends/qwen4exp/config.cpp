#include "config.hpp"

#include "../gemma4/gguf.hpp"

#include <algorithm>
#include <stdexcept>

namespace qx {
namespace {
std::vector<std::uint64_t> integers(const g4::GGUFFile& f, const std::string& key) {
    const auto* v = f.get_kv(key);
    if (!v) throw std::runtime_error("missing metadata " + key);
    if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&v->data)) return *u;
    if (const auto* i = std::get_if<std::vector<std::int64_t>>(&v->data)) return {i->begin(), i->end()};
    throw std::runtime_error("metadata " + key + " is not a list of integers");
}
} // namespace

Weights::Weights(const rdna4::WeightIndex& index) : files(index.files), tensors_(index.tensors) {
    for (const auto& t : tensors_) by_name_.emplace(t.name, &t);
    g4::GGUFFile f;
    std::string err;
    if (!f.open(files.at(0).string(), err)) throw std::runtime_error(err);
    const std::string arch = "qwen4exp.";
    const auto number = [&](const char* key) {
        if (!f.has_kv(arch + key)) throw std::runtime_error("missing metadata " + arch + key);
        return int(f.get_u32(arch + key));
    };
    auto& c = config;
    const int blocks = number("block_count");
    c.draft = f.has_kv(arch + "nextn_predict_layers") && number("nextn_predict_layers") == 1;
    c.layers = blocks - c.draft;
    c.E = number("embedding_length");
    c.vocab = int(at("output.weight").dimensions.at(1));
    c.heads = number("attention.head_count");
    c.linear_heads = number("ssm.time_step_rank");
    c.linear_keys = number("ssm.group_count");
    c.inner = number("ssm.inner_size");
    c.low_rank = number("hyper_connection.low_rank");
    c.experts = number("expert_count");
    c.top = number("expert_used_count");
    c.ff = number("expert_feed_forward_length");
    c.eps = f.get_f32(arch + "attention.layer_norm_rms_epsilon", c.eps);
    c.rope_base = f.get_f32(arch + "rope.freq_base", c.rope_base);
    const bool fits = (c.E == 2048 || c.E == 2560) && number("hyper_connection.count") == 4 && c.inner == c.linear_heads * 128 &&
                      number("ssm.state_size") == 128 && number("ssm.conv_kernel") == 4 && c.linear_heads % c.linear_keys == 0 &&
                      number("attention.head_count_kv") == 2 && number("attention.key_length") == 256 &&
                      number("attention.value_length") == 256 && number("rope.dimension_count") == 64 &&
                      number("attention.indexer.head_count") == 4 && number("attention.indexer.key_length") == 128 &&
                      number("attention.indexer.top_k") == 2048 && number("expert_shared_feed_forward_length") == c.ff;
    if (!fits) throw std::runtime_error("this qwen4exp shape is not supported");
    const auto sections = integers(f, arch + "rope.dimension_sections");
    if (sections.size() < 3 || sections[0] != 11 || sections[1] != 11 || sections[2] != 10)
        throw std::runtime_error("unexpected rotary sections");
    const int full = f.has_kv(arch + "full_attention_interval") ? number("full_attention_interval") : 4;
    const auto listed = f.get_bool_arr(arch + "attention.recurrent_layers");
    for (int l = 0; l < c.layers; ++l) c.linear.push_back(std::size_t(l) < listed.size() ? bool(listed[l]) : (l + 1) % full != 0);

    if (f.has_kv(arch + "ple.layers")) {
        const auto at_layers = integers(f, arch + "ple.layers");
        if (at_layers.size() != 1 || at_layers[0] >= std::uint64_t(c.layers) || !c.linear[at_layers[0]] ||
            number("ple.ngram_size") != 3 || number("ple.conv_kernel") != 4)
            throw std::runtime_error("unexpected n-gram layer");
        c.ngram_layer = int(at_layers[0]);
        c.ngram = 3;
        c.ngram_heads = number("ple.heads_per_ngram");
        c.ngram_dim = number("embedding_length_per_layer_input");
        c.eos = number("ple.eos_token_id");
        c.image_token = f.has_kv(arch + "ple.image_token_id") ? number("ple.image_token_id") : int(c.eos);
        c.hash_multipliers = integers(f, arch + "ple.layer_multipliers");
        c.hash_offsets = integers(f, arch + "ple.head_offsets");
        c.hash_sizes = integers(f, arch + "ple.head_vocab_sizes");
        const auto rows = std::size_t((c.ngram - 1) * c.ngram_heads);
        if (c.hash_multipliers.size() < 3 || c.hash_offsets.size() < rows || c.hash_sizes.size() < rows || int(rows) * c.ngram_dim != c.E)
            throw std::runtime_error("unexpected n-gram hash");
    }
}
const rdna4::Tensor* Weights::find(const std::string& name) const {
    const auto i = by_name_.find(name);
    return i == by_name_.end() ? nullptr : i->second;
}
const rdna4::Tensor& Weights::at(const std::string& name) const {
    if (const auto* t = find(name)) return *t;
    throw std::runtime_error("missing tensor " + name);
}
} // namespace qx
