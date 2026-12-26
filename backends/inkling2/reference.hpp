#pragma once
// FP32 reference of every Inkling-2-Mini operation, written for clarity and not for speed: the oracle for kernels.
// It follows the llama.cpp graph (src/models/inkling2.cpp, inkling2-loop.cpp at 4066b9d4) and the conventions of its CPU
// operators: norms sum in FP64, everything else rounds to FP32 after each step. Matrices are expanded to FP32 and
// multiplied with unquantized activations; dot() fixes the order of the sums, so results do not depend on the CPU.
#include "config.hpp"
#include "nvfp4.hpp"
#include "schedule.hpp"

#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4::inkling2 {

using Row = std::vector<float>;
using In = std::span<const float>;
using Out = std::span<float>;

// ---- One operation each. Outputs may not overlap inputs. ----

void rms_norm(In x, In weight, float eps, Out y); // weight * x / sqrt(mean(x^2) + eps). No weight: 1.
// Scales x down to an L2 norm of at most limit, after multiplying with the optional per-channel scale.
void clip_l2(In x, In scale, float limit, Out y);
// 1 + alpha * ln(max(1, (position + 1) / floor)): Q and R of the full layers.
float position_tau(std::uint32_t position, std::uint32_t floor, float alpha);
float situ(float gate, float up, float beta, float linear_beta);
float soft_cap(float logit, float cap);

// Attention over depth: the columns are rms(blocks) from last to first, then rms(x). Per query, softmax(columns . query /
// sqrt(n)) weights those same columns. queries holds one or more rows of n, out as many.
void depth_mix(std::span<const Row> blocks, In x, In queries, Out out);

// A rank-64 controller: a = down [rms(u); rms(m)], out = u - tanh(forget a) * u + tanh(gain a) * m.
// down is [rank][2n], forget and gain are [n][rank].
void control(In u, In m, In down, In forget, In gain, Out out);

// Causal convolution with a residual over the last `taps` inputs of every channel. weight is [channel][taps], the oldest
// input first. dynamic, if any, is [head][taps] with the newest input first and belongs to channels of that head.
// history is [taps - 1][channel], oldest first, zero for a new sequence, and gets the raw input z.
void short_conv(In z, In weight, In dynamic, std::uint32_t taps, Out history, Out out);

struct AttentionHead {
    In query, relative;     // Clipped, and scaled with tau in full layers.
    float sink{};           // Logit of an extra entry whose value is zero.
    std::uint32_t position{}, first{}; // Sees cells first..position.
    std::uint32_t extent{}; // Cells this far back or further have no relative bias.
    In rel_bias;            // [extent][relative.size()], by distance.
};
// key and value return the row of a cell. Only the product of query and key is divided by sqrt(head size).
void attend(const AttentionHead& head, const std::function<In(std::uint32_t)>& key,
            const std::function<In(std::uint32_t)>& value, Out out);

struct Route { std::uint32_t expert{}; float weight{}; };
// Picks by sigmoid(logit) + bias, equal scores by the smaller ID. The weights are the sigmoids without bias, divided by
// their sum + 1e-20 and multiplied with scale.
std::vector<Route> route_experts(In logits, In bias, std::uint32_t active, float scale);

// ---- Matrices as stored in the GGUF. ----

struct Matrix {
    std::uint32_t type{};
    std::size_t cols{}, rows{}, count{1}; // count: stacked experts.
    const std::uint8_t* data{};
    std::size_t row_bytes() const;
    Matrix slice(std::size_t index) const; // One expert.
};
void decode_row(const Matrix& m, std::size_t row, float* out);
Row decode(const Matrix& m); // All rows.
void multiply(const Matrix& m, In x, Out y, float side_scale = 1); // The first y.size() rows.

// Gate/up + down pair of one expert: down(situ(gate, up)). The first half of the fused rows is the gate.
void run_expert(const Matrix& gate_up, const Matrix& down, float gate_up_scale, float down_scale, In x, float beta,
                float linear_beta, Out y);

// ---- The whole model, one token at a time. ----

enum class KvFormat { F32, F16, Q8_0 }; // Q8_0 as in muse_glimmer/kv_q8.hpp, the default of the GPU cache.
using Weights = std::map<std::string, Matrix, std::less<>>;

class Reference {
public:
    Reference(Inkling2Config config, Weights weights, KvFormat kv = KvFormat::Q8_0);
    void reset();
    // Appends a token. logits has vocab_size entries, or none when they are not needed.
    void forward(std::int32_t token, Out logits);
    std::uint32_t position() const { return position_; }
    // Called with each named intermediate row, to compare kernels layer by layer.
    std::function<void(std::string_view name, const Visit&, In)> trace;
    // Calls its second argument with 0 .. count - 1, in any order and on any thread. Without it everything runs on the
    // caller's thread; the results are the same.
    std::function<void(std::size_t count, const std::function<void(std::size_t)>&)> parallel;

private:
    struct Layer; // Small tensors in FP32 and views of the large ones.
    struct Slot {
        Row k_history, v_history, attn_history, ffn_history;
        std::vector<Row> keys, values; // By position.
    };
    void visit(const Visit& v, Row& cur, std::vector<Row>& blocks, In messages);
    void store(Slot& slot, Row key, Row value) const;
    void each(std::size_t count, const std::function<void(std::size_t)>& f) const;
    void project(const Matrix& m, In x, Out y, float side_scale = 1) const; // multiply(), in parts.
    const Matrix& at(const std::string& name) const;
    void note(std::string_view name, const Visit& v, In row) const { if (trace) trace(name, v, row); }

    Inkling2Config c_;
    Weights weights_;
    KvFormat kv_;
    std::vector<std::shared_ptr<const Layer>> layers_;
    Row input_norm_, output_norm_, output_query_;
    std::vector<Slot> slots_;
    std::uint32_t position_ = 0;
};

} // namespace rdna4::inkling2
