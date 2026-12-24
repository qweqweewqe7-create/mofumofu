#pragma once
// Shape of a qwen4exp model and where its tensors are.
//
// A layer works on four residual streams of E values. Two mixers a layer turn the streams into one input for a block and
// spread the block's output over the streams again:
//   n = rms(x_c) * gamma_c;  low = down . n / 4;  gate = up . silu(low);  h = mean_c(n * sigmoid(gate))
//   x_c += block(h) * 2 sigmoid(inject_c . n / 4)
// Blocks: linear attention (a gated delta rule with a 4-tap convolution in front) or, every fourth layer, sparse attention
// over pools of four cells; then routed experts plus a shared one. One layer adds hashed n-gram embeddings.
// The final mixer is the output norm. Reference: llama.cpp src/models/qwen4exp.cpp.
#include <rdna4/engine.hpp>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qx {
struct Config {
    int layers = 0, E = 0, vocab = 0;    // Without the draft layer.
    int heads = 0;                       // Sparse attention queries.
    int linear_heads = 0, linear_keys = 0, inner = 0;
    int low_rank = 0, experts = 0, top = 0, ff = 0;
    int ngram_layer = -1, ngram = 0, ngram_heads = 0, ngram_dim = 0;
    std::int64_t eos = 0, image_token = 0;
    std::vector<std::uint64_t> hash_multipliers, hash_offsets, hash_sizes;
    float eps = 1e-6f, rope_base = 1e7f;
    std::vector<std::uint8_t> linear;    // Per layer.
    bool draft = false;                  // The file has the draft layer (index `layers`).

    int channels() const { return 2 * linear_keys * 128 + inner; }
};

struct Weights {
    explicit Weights(const rdna4::WeightIndex&);
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;
    const rdna4::Tensor* find(const std::string& name) const;
    const rdna4::Tensor& at(const std::string& name) const; // Throws when missing.
    const rdna4::Tensor& layer(int l, const char* name) const { return at("blk." + std::to_string(l) + "." + name); }

    Config config;
    std::vector<std::filesystem::path> files;

private:
    std::vector<rdna4::Tensor> tensors_;
    std::unordered_map<std::string, const rdna4::Tensor*> by_name_;
};
} // namespace qx
