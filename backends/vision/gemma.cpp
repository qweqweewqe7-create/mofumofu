// The Gemma 4 encoder: RMS norms before and after every step, gated feed-forward layers without biases, a learned
// position per axis, and tokens that average 3x3 patches.
#include "encoder.hpp"
#include <chrono>

namespace rdna4::vision {
namespace {
struct Layer {
    // In the vector unit, which stays on the GPU: every residual step also needs the next step's norm.
    std::size_t before_attention{}, after_attention{}, before_ffn{}, after_ffn{}, q_norm{}, k_norm{};
    Matrix qkv, attention_out, gate_up, down;
    Unit unit;
};

struct Sizes {
    std::size_t patches, split, ffn, slot, vectors, side;

    Sizes(const VisionConfig& c, std::uint32_t max_tokens) {
        const std::size_t width = c.width, ffn_depth = round_up(int(c.ffn), kDepthAlign);
        patches = patch_count(c, max_tokens);
        split = split_size(c, max_tokens);
        ffn = kFfnRows * ffn_depth;
        slot = 2 * std::max(width * (width * 4 + c.ffn * 2 + ffn_depth), width * c.output) + 4096;
        vectors = 4 * (width * (std::size_t(c.patch) * c.patch * 3 + c.layers * 4 + 2) + c.layers * 2 * c.head()) +
                  256 * (c.layers * 6 + 3);
        side = std::size_t(max_tokens) * c.merge; // Patches along the longest strip.
    }
};

class GemmaEncoder final : public EncoderBase {
public:
    GemmaEncoder(VisionConfig config, int device, std::uint32_t max_tokens)
        : EncoderBase(std::move(config), device, max_tokens) {
        const DeviceScope scope(device_);
        const auto start = std::chrono::steady_clock::now();
        const Sizes sizes(config_, max_tokens_);
        place(sizes.side);
        if (slot_bytes_ > sizes.slot || vector_unit_.bytes > sizes.vectors)
            throw std::logic_error("vision encoder: a weight buffer is too small");
        weights_.load();
        const auto width = std::size_t(config_.width);
        allocate_io();
        x_.device(sizes.patches * width);
        h_.device(sizes.patches * width);
        qkv_.device(sizes.patches * width * 3);
        q_.device(sizes.split);
        k_.device(sizes.split);
        v_.device(sizes.split);
        ffn_.device(sizes.ffn);
        units_.open(sizes.slot);
        vectors_.device(sizes.vectors);
        positions_.device((sizes.side + config_.merge) * width);
        make_rotary(rotary_, int(sizes.side), 100.0);
        // The head split and the gated product never write the padding.
        for (auto* p : {q_.get(), k_.get(), v_.get()}) check(hipMemsetAsync(p, 0, sizes.split * 2, stream_), "clear buffers");
        check(hipMemsetAsync(ffn_, 0, sizes.ffn * 2, stream_), "clear buffers");
        weights_.upload(stream_, vector_unit_, vectors_);
        check(hipStreamSynchronize(stream_), "initialize");
        report(gemma_vram(config_, max_tokens_),
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }

private:
    void run(const VisionImage& image) override {
        auto p = patches(image);
        for (int c = 0; c < 3; ++c) { // The model takes pixels from -1 to 1.
            p.scale[c] *= 2;
            p.shift[c] = p.shift[c] * 2 - 1;
        }
        const int tokens = int(image.tokens()), rows = tokens * p.merge * p.merge;
        const int width = p.width, heads = int(config_.heads), head = int(config_.head());
        const int capacity = round_up(int(patch_count(config_, max_tokens_)), kQueryBlock);
        const auto columns = std::size_t(p.nx) * p.merge, lines = std::size_t(p.ny) * p.merge, line = std::size_t(width) * 4;
        weights_.upload(stream_, column_unit_.begin, columns * line, positions_);
        weights_.upload(stream_, line_unit_.begin, lines * line, positions_ + columns * width);
        patch_embed_axes(stream_, rgb_, vector(patch_weight_), positions_, positions_ + columns * width, x_, p);
        rms_norm(stream_, x_, vector(layers_.front().before_attention), h_, rows, width, config_.eps);
        // The split heads are done with this buffer before the products of the layer need it.
        auto* step = reinterpret_cast<float*>(qkv_.get());
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const auto& layer = layers_[l];
            const auto* slot = units_.next(weights_, stream_, layer.unit, l + 1 < layers_.size() ? &layers_[l + 1].unit : &projection_unit_);
            product(slot, layer.qkv, h_, width, qkv_, width * 3, rows, Output::Half, Activation::None);
            split_heads_rms(stream_, qkv_, vector(layer.q_norm), vector(layer.k_norm), rotary_, q_, k_, v_, p.nx, p.merge,
                            rows, capacity, heads, head, config_.eps);
            attention(stream_, q_, k_, v_, h_, rows, capacity, heads, head, 1.0f);
            product(slot, layer.attention_out, h_, width, step, width, rows, Output::Float, Activation::None);
            residual_rms(stream_, step, vector(layer.after_attention), x_, vector(layer.before_ffn), h_, rows, width, config_.eps);
            const int stride = layer.down.depth;
            for (int row = 0; row < rows; row += kFfnRows) {
                const int count = std::min(kFfnRows, rows - row);
                const auto at = std::size_t(row) * width;
                product(slot, layer.gate_up, h_ + at, width, ffn_, stride, count, Output::Half, Activation::Geglu);
                product(slot, layer.down, ffn_, stride, step + at, width, count, Output::Float, Activation::None);
            }
            // The last layer's norm belongs to no step; the pooling below normalizes on its own.
            const auto& next = layers_[std::min(l + 1, layers_.size() - 1)];
            residual_rms(stream_, step, vector(layer.after_ffn), x_, vector(next.before_attention), h_, rows, width, config_.eps);
        }
        pool_rms(stream_, x_, vector(pool_shift_), vector(pool_scale_), h_, tokens, p.merge * p.merge, width, config_.eps);
        product(units_.next(weights_, stream_, projection_unit_, nullptr), projection_, h_, width, rows_, int(config_.output), tokens, Output::Float, Activation::None);
    }
    const float* vector(std::size_t offset) const { return floats(vectors_, offset); }

    void place(std::size_t side) {
        const int width = int(config_.width), head = int(config_.head());
        layers_.resize(config_.layers);
        const auto name = [](std::size_t l, const char* what) { return "v.blk." + std::to_string(l) + "." + what; };
        vector_unit_ = weights_.unit([&] {
            patch_weight_ = weights_.vector("v.patch_embd.weight", std::size_t(config_.patch) * config_.patch * 3 * width);
            pool_shift_ = weights_.vector("v.std_bias", width);
            pool_scale_ = weights_.vector("v.std_scale", width);
            for (std::size_t l = 0; l < layers_.size(); ++l) {
                auto& layer = layers_[l];
                layer.before_attention = weights_.vector(name(l, "ln1.weight"), width);
                layer.after_attention = weights_.vector(name(l, "attn_post_norm.weight"), width);
                layer.before_ffn = weights_.vector(name(l, "ln2.weight"), width);
                layer.after_ffn = weights_.vector(name(l, "ffn_post_norm.weight"), width);
                layer.q_norm = weights_.vector(name(l, "attn_q_norm.weight"), head);
                layer.k_norm = weights_.vector(name(l, "attn_k_norm.weight"), head);
            }
        });
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            auto& layer = layers_[l];
            layer.unit = weights_.unit([&] {
                layer.qkv = weights_.stack({name(l, "attn_q"), name(l, "attn_k"), name(l, "attn_v")}, width, width, width);
                layer.attention_out = weights_.matrix(name(l, "attn_out"), width, width, false);
                layer.gate_up = weights_.stack({name(l, "ffn_gate"), name(l, "ffn_up")}, int(config_.ffn), width, kGateBlock);
                layer.down = weights_.matrix(name(l, "ffn_down"), width, int(config_.ffn), false);
            });
            slot_bytes_ = std::max(slot_bytes_, layer.unit.bytes);
        }
        projection_unit_ = weights_.unit(
            [&] { projection_ = weights_.matrix("mm.input_projection", int(config_.output), width, false); });
        slot_bytes_ = std::max(slot_bytes_, projection_unit_.bytes);
        // Two tables, one per axis. An image uses the first rows of each.
        const auto table = std::size_t(config_.position_side) * width;
        if (side > config_.position_side) throw std::logic_error("vision encoder: the position table is too short");
        column_unit_ = weights_.unit([&] { weights_.vector("v.position_embd.weight", side * width, 0, table * 2); });
        line_unit_ = weights_.unit([&] { weights_.vector("v.position_embd.weight", side * width, table, table * 2); });
    }

    std::vector<Layer> layers_;
    Matrix projection_;
    Unit vector_unit_, projection_unit_, column_unit_, line_unit_;
    std::size_t patch_weight_{}, pool_shift_{}, pool_scale_{}, slot_bytes_{};
    Memory<std::byte> vectors_;
    Memory<_Float16> h_, qkv_, q_, k_, v_, ffn_;
    Memory<float> x_, rotary_, positions_;
};
} // namespace

Bytes gemma_vram(const VisionConfig& c, std::uint32_t max_tokens) {
    const Sizes s(c, max_tokens);
    return pixel_bytes(c, max_tokens) + s.patches * c.width * (4 + 2 + 6) + s.split * 6 + s.ffn * 2 +
           std::size_t(max_tokens) * c.output * 4 + s.slot * 2 + s.vectors + (s.side + c.merge) * c.width * 4 +
           s.side * c.head() * 2;
}
std::unique_ptr<VisionEncoder> gemma_encoder(VisionConfig config, int device, std::uint32_t max_tokens) {
    return std::make_unique<GemmaEncoder>(std::move(config), device, max_tokens);
}
} // namespace rdna4::vision
