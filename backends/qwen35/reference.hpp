#pragma once
// Scalar FP32 forward pass of qwen35 and qwen35moe, the oracle for the GPU kernels. Slow by design: weights stay in the
// mapped file, and every row is dequantized where it is used.
#include "config.hpp"

#include <functional>
#include <memory>
#include <span>
#include <string_view>

namespace q35 {
// Coordinates of a cell for the interleaved rotary embedding. Text has t = h = w, and nothing on the fourth axis.
struct Position {
    std::int64_t t{}, h{}, w{}, extra{};
    static Position text(std::int64_t p) { return {p, p, p, 0}; }
};

float softplus(float x);
float sigmoid(float x);
float silu(float x);
// y = x / sqrt(mean(x^2) + eps) * gamma. x and y may be the same.
void rms_norm(std::span<const float> x, const float* gamma, float eps, float* y);
// x / sqrt(sum(x^2) + eps)
void l2_norm(std::span<float> x, float eps);
// Turns the channel pairs (j, j + rope_dims / 2) of one head; channels from rope_dims on stay.
void rotate(std::span<float> head, const Config&, const Position&);
// One token of one value head. state[value][key]: S = decay S + beta (v - decay S k) k^T, out = S q / sqrt(dim).
void delta_step(std::span<float> state, std::span<const float> q, std::span<const float> k, std::span<const float> v,
                float decay, float beta, float* out);
struct Routing {
    std::vector<int> experts;   // Most probable first; of equal ones, the lower index.
    std::vector<float> weights; // Their softmax probabilities, rescaled to a sum of one.
};
Routing route(std::span<const float> logits, int top);

struct ReferenceOptions {
    unsigned threads = 1;
    bool kv_q8 = false; // Pass keys and values through the Q8_0 cache format.
    bool half = false;  // Round both sides of the matrix products to FP16, as kernels for many tokens do. Shows how much
                        // of a difference is due to that.
};

class Reference {
public:
    // Everything a sequence carries. Copy it to take a checkpoint.
    struct State {
        struct Layer {
            std::vector<float> delta, history; // GDN: [head][value][key], and the last conv - 1 raw QKV rows, oldest first.
            std::vector<float> keys, values;   // Full attention: [cell][kv head][dim], keys already rotated.
        };
        std::vector<Layer> layers; // The draft block has its own at the end.
        std::int64_t tokens{};
        std::vector<float> hidden; // Normed output of the last token, the input of draft().
    };
    // Called with [token][value] rows. Layer -1: not in a layer.
    using Trace = std::function<void(std::string_view name, int layer, std::span<const float> rows)>;

    explicit Reference(rdna4::WeightIndex index, ReferenceOptions options = {});
    ~Reference();
    Reference(const Reference&) = delete;
    Reference& operator=(const Reference&) = delete;

    const Manifest& manifest() const;
    State& state();
    void reset();
    // Appends the tokens. Returns the logits of the last one, or of all with every_row.
    std::vector<float> forward(std::span<const std::int32_t> ids, bool every_row = false,
                               std::span<const Position> positions = {});
    // NextN block: logits for the token after `token`, which state().hidden predicted. Appends to the draft block's own
    // cache and replaces state().hidden with the block's output.
    std::vector<float> draft(std::int32_t token, const Position& position);
    Trace trace;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace q35
