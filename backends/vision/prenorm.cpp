// The encoders whose layers read normalized inputs and add to an unscaled residual, with 2x2 patches per token:
// Qwen     LayerNorm, biases, GELU layers, a two-layer merger.
// Muse     the same with a norm in front, attention inside windows except in every fourth layer, a three-layer projector.
// Pixtral  RMS norms, no biases, gated SiLU layers, a linear merger before a two-layer projector.
#include "encoder.hpp"
#include <chrono>
#include <cmath>

namespace rdna4::vision {
namespace {
struct Norm { std::size_t weight{}, bias{Matrix::none}; };
struct Layer { Norm before_attention, before_ffn; Matrix qkv, attention_out, up, down; Unit unit; };
struct Step { Matrix matrix; Activation activation{}; Unit unit; }; // Of the projector.

struct Sizes {
    std::size_t patches, split, ffn, slot, embed;

    Sizes(const VisionConfig& c, std::uint32_t max_tokens) {
        const std::size_t width = c.width, side = c.patch, merged = width * c.merge * c.merge, projector = c.projector;
        const std::size_t ffn_depth = round_up(int(c.ffn), kDepthAlign), gated = c.family == VisionFamily::Pixtral ? 2 : 1;
        patches = patch_count(c, max_tokens);
        split = split_size(c, max_tokens);
        ffn = std::max(kFfnRows * ffn_depth, max_tokens * projector);
        // FP16 matrices of a layer and of the projector's steps, with room for the vectors beside them.
        slot = 2 * std::max({width * width * 4 + width * c.ffn * gated + width * ffn_depth, merged * projector,
                             projector * projector, projector * c.output, std::size_t(c.output) * c.output}) + (1 << 20);
        embed = 4 * width * (side * side * 3 + std::size_t(c.position_side) * c.position_side) + (1 << 20);
    }
};

class PreNormEncoder final : public EncoderBase {
public:
    PreNormEncoder(VisionConfig config, int device, std::uint32_t max_tokens)
        : EncoderBase(std::move(config), device, max_tokens) {
        const DeviceScope scope(device_);
        const auto start = std::chrono::steady_clock::now();
        place();
        const Sizes sizes(config_, max_tokens_);
        if (slot_bytes_ > sizes.slot || embed_unit_.bytes > sizes.embed)
            throw std::logic_error("vision encoder: a weight buffer is too small");
        weights_.load();
        if (config_.row_breaks) row_break_ = floats(weights_.host(break_unit_.begin), 0);
        const auto width = std::size_t(config_.width);
        ffn_size_ = sizes.ffn;
        allocate_io();
        x_.device(sizes.patches * width);
        h_.device(sizes.patches * width);
        qkv_.device(sizes.patches * width * 3);
        q_.device(sizes.split);
        k_.device(sizes.split);
        v_.device(sizes.split);
        ffn_.device(ffn_size_);
        units_.open(sizes.slot);
        embed_.device(sizes.embed);
        const int positions = int(sizes.patches / 2); // The longest strip is two patches high.
        make_rotary(lines_, positions, 10000.0);
        if (pixtral()) make_rotary(columns_, positions, 10000.0, std::pow(10000.0, -2.0 / config_.head()));
        // The head split never writes the padding.
        for (auto* p : {q_.get(), k_.get(), v_.get()}) check(hipMemsetAsync(p, 0, sizes.split * 2, stream_), "clear buffers");
        weights_.upload(stream_, embed_unit_, embed_);
        check(hipStreamSynchronize(stream_), "initialize");
        report(prenorm_vram(config_, max_tokens_),
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }

private:
    bool muse() const { return config_.family == VisionFamily::Muse; }
    bool pixtral() const { return config_.family == VisionFamily::Pixtral; }

    void run(const VisionImage& image) override {
        const auto p = patches(image);
        const int tokens = p.nx * p.ny, rows = tokens * 4;
        const int width = p.width, heads = int(config_.heads), head = int(config_.head());
        const int capacity = split_rows(config_, max_tokens_);
        // Rows of different widths share this buffer; the products read their padding as zeros.
        check(hipMemsetAsync(ffn_, 0, ffn_size_ * 2, stream_), "clear buffers");
        const auto* embed = embed_.get();
        patch_embed(stream_, rgb_, floats(embed, patch_weight_), optional(embed, patch_bias_), optional(embed, positions_),
                    x_, p, muse() ? PositionGrid::Transposed : pixtral() ? PositionGrid::None : PositionGrid::Corners);
        if (first_norm_.weight != Matrix::none)
            normalize(stream_, x_, floats(embed, first_norm_.weight), optional(embed, first_norm_.bias), rows, width, config_.eps);
        const auto activation = muse() ? Activation::GeluErf : pixtral() ? Activation::Swiglu : Activation::GeluTanh;
        const float divisor = std::sqrt(float(head));
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const auto& layer = layers_[l];
            const auto* slot = units_.next(weights_, stream_, layer.unit, l + 1 < layers_.size() ? &layers_[l + 1].unit : &steps_[0].unit);
            norm(slot, layer.before_attention, rows);
            product(slot, layer.qkv, h_, width, qkv_, width * 3, rows, Output::Half, Activation::None);
            split_heads(stream_, qkv_, lines_, pixtral() ? columns_ : lines_, q_, k_, v_, p, rows, capacity, heads, head);
            const auto attend = [&](int first, int count) {
                attention(stream_, q_, k_, v_, h_, first, count, capacity, heads, head, divisor);
            };
            if (config_.window && (l + 1) % 4 && l + 1 < layers_.size()) {
                for (int y = 0, first = 0; y < p.ny; y += p.window)
                    for (int x = 0; x < p.nx; x += p.window) {
                        const int count = std::min(p.window, p.ny - y) * std::min(p.window, p.nx - x) * 4;
                        attend(first, count);
                        first += count;
                    }
            } else {
                attend(0, rows);
            }
            product(slot, layer.attention_out, h_, width, x_, width, rows, Output::Add, Activation::None);
            norm(slot, layer.before_ffn, rows);
            const int stride = layer.down.depth;
            for (int row = 0; row < rows; row += kFfnRows) {
                const int count = std::min(kFfnRows, rows - row);
                const auto at = std::size_t(row) * width;
                product(slot, layer.up, h_ + at, width, ffn_, stride, count, Output::Half, activation);
                product(slot, layer.down, ffn_, stride, x_ + at, width, count, Output::Add, Activation::None);
            }
        }
        // The projector starts from the four patches of a token side by side.
        const _Float16* from = h_;
        for (std::size_t s = 0; s < steps_.size(); ++s) {
            const auto& [matrix, act, unit] = steps_[s];
            const bool last = s + 1 == steps_.size();
            const auto* slot = units_.next(weights_, stream_, unit, last ? nullptr : &steps_[s + 1].unit);
            if (!s) norm(slot, last_norm_, rows);
            auto* to = last ? nullptr : s % 2 ? h_.get() : ffn_.get();
            product(slot, matrix, from, matrix.depth, last ? static_cast<void*>(rows_.get()) : to, matrix.columns, tokens,
                    last ? Output::Float : Output::Half, act);
            from = to;
        }
    }
    static const float* optional(const std::byte* base, std::size_t offset) {
        return offset == Matrix::none ? nullptr : floats(base, offset);
    }
    void norm(const std::byte* slot, const Norm& n, int rows) {
        if (n.bias == Matrix::none) rms_norm(stream_, x_, floats(slot, n.weight), h_, rows, int(config_.width), config_.eps);
        else layer_norm(stream_, x_, floats(slot, n.weight), floats(slot, n.bias), h_, rows, int(config_.width), config_.eps);
    }

    void place() {
        const int width = int(config_.width), ffn = int(config_.ffn), merged = width * 4;
        const bool bias = !pixtral();
        const auto norm = [&](const std::string& name) {
            Norm n;
            n.weight = weights_.vector(name + ".weight", width);
            if (bias) n.bias = weights_.vector(name + ".bias", width);
            return n;
        };
        embed_unit_ = weights_.unit([&] {
            patch_weight_ = weights_.vector("v.patch_embd.weight", std::size_t(config_.patch) * config_.patch * 3 * width);
            // A still image fills both frames of the temporal patch, so the two kernels act as their sum.
            if (!pixtral()) weights_.add_to_last("v.patch_embd.weight.1");
            if (config_.family == VisionFamily::Qwen) patch_bias_ = weights_.vector("v.patch_embd.bias", width);
            else first_norm_ = norm("v.pre_ln");
            if (!pixtral())
                positions_ = weights_.vector("v.position_embd.weight",
                                             std::size_t(config_.position_side) * config_.position_side * width);
        });
        const auto pairs = config_.family == VisionFamily::Qwen ? std::vector<int>{} : pair_order();
        for (std::uint32_t l = 0; l < config_.layers; ++l) {
            const auto name = "v.blk." + std::to_string(l) + ".";
            Layer layer;
            layer.unit = weights_.unit([&] {
                layer.before_attention = norm(name + "ln1");
                layer.qkv = config_.family == VisionFamily::Qwen
                    ? weights_.matrix(name + "attn_qkv", width * 3, width, bias)
                    : weights_.stack({{name + "attn_q", pairs}, {name + "attn_k", pairs}, {name + "attn_v"}}, width, width, width, bias);
                layer.attention_out = weights_.matrix(name + "attn_out", width, width, bias);
                layer.before_ffn = norm(name + "ln2");
                layer.up = pixtral() ? weights_.stack({{name + "ffn_gate"}, {name + "ffn_up"}}, ffn, width, kGateBlock)
                                     : weights_.matrix(name + "ffn_up", ffn, width, bias);
                layer.down = weights_.matrix({name + "ffn_down", {}, pixtral() ? kSwigluScale : 1}, width, ffn, bias);
            });
            slot_bytes_ = std::max(slot_bytes_, layer.unit.bytes);
            layers_.push_back(layer);
        }
        const auto step = [&](const std::string& name, int columns, int depth, Activation activation,
                              const std::string& norm_name = {}, const std::vector<int>& inputs = {}) {
            Step s;
            s.activation = activation;
            s.unit = weights_.unit([&] {
                if (!norm_name.empty()) last_norm_ = norm(norm_name);
                s.matrix = weights_.matrix(name, columns, depth, config_.family == VisionFamily::Qwen, inputs);
            });
            slot_bytes_ = std::max(slot_bytes_, s.unit.bytes);
            steps_.push_back(s);
        };
        const int projector = int(config_.projector), output = int(config_.output);
        if (muse()) {
            step("mm.0", projector, merged, Activation::GeluErf, "v.post_ln", patch_order());
            step("mm.1", projector, projector, Activation::GeluErf);
            step("mm.2", output, projector, Activation::None);
        } else if (pixtral()) {
            step("mm.patch_merger", projector, merged, Activation::None, "mm.input_norm", patch_order());
            step("mm.1", output, projector, Activation::GeluErf);
            step("mm.2", output, output, Activation::None);
            break_unit_ = weights_.unit([&] { weights_.vector("v.token_embd.img_break", output); });
        } else {
            step("mm.0", projector, merged, Activation::GeluErf, "v.post_ln");
            step("mm.2", output, projector, Activation::None);
        }
    }
    // These files keep the two elements of a rotary pair next to each other; split_heads() wants them half a head apart
    // and the pairs that turn by the line first. Muse stores those that turn by the column first.
    std::vector<int> pair_order() const {
        const int head = int(config_.head()), half = head / 2;
        std::vector<int> order(config_.width);
        for (int i = 0; i < int(config_.width); ++i) {
            const int pair = (i % head / 2 + (muse() ? half / 2 : 0)) % half;
            order[i] = i / head * head + i % 2 * half + pair;
        }
        return order;
    }
    // The first projector matrix takes a token as [element][patch], the encoder has [patch][element].
    std::vector<int> patch_order() const {
        const int width = int(config_.width);
        std::vector<int> order(std::size_t(width) * 4);
        for (int i = 0; i < width * 4; ++i) order[i] = i % 4 * width + i / 4;
        return order;
    }

    std::vector<Layer> layers_;
    std::vector<Step> steps_;
    Norm first_norm_{Matrix::none}, last_norm_;
    Unit embed_unit_, break_unit_;
    std::size_t patch_weight_{}, patch_bias_{Matrix::none}, positions_{Matrix::none}, slot_bytes_{}, ffn_size_{};
    Memory<std::byte> embed_;
    Memory<_Float16> h_, qkv_, q_, k_, v_, ffn_;
    Memory<float> x_, lines_, columns_;
};
} // namespace

Bytes prenorm_vram(const VisionConfig& c, std::uint32_t max_tokens) {
    const Sizes s(c, max_tokens);
    return pixel_bytes(c, max_tokens) + s.patches * c.width * (4 + 2 + 6) + s.split * 6 + s.ffn * 2 +
           std::size_t(max_tokens) * c.output * 4 + s.slot * 2 + s.embed;
}
std::unique_ptr<VisionEncoder> prenorm_encoder(VisionConfig config, int device, std::uint32_t max_tokens) {
    return std::make_unique<PreNormEncoder>(std::move(config), device, max_tokens);
}
} // namespace rdna4::vision
