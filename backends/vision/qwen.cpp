// The Qwen encoder: pre-norm layers with LayerNorm, biased matrices and a two-layer merger over 2x2 patches.
#include "encoder.hpp"
#include <chrono>
#include <cmath>

namespace rdna4::vision {
namespace {
struct Norm { std::size_t weight{}, bias{}; };
struct Layer { Norm before_attention, before_ffn; Matrix qkv, attention_out, up, down; Unit unit; };

struct Sizes {
    std::size_t patches, split, ffn, slot, embed;

    Sizes(const VisionConfig& c, std::uint32_t max_tokens) {
        const std::size_t width = c.width, side = c.patch, merged = width * c.merge * c.merge;
        const std::size_t ffn_depth = round_up(int(c.ffn), kDepthAlign);
        patches = patch_count(c, max_tokens);
        split = split_size(c, max_tokens);
        ffn = std::max(kFfnRows * ffn_depth, max_tokens * merged);
        // FP16 matrices of a layer and of the merger's two steps, with room for the vectors beside them.
        slot = 2 * std::max({width * width * 4 + width * c.ffn + width * ffn_depth, merged * merged, merged * c.output}) + (1 << 20);
        embed = 4 * width * (side * side * 3 + std::size_t(c.position_side) * c.position_side) + (1 << 20);
    }
};

class QwenEncoder final : public EncoderBase {
public:
    QwenEncoder(VisionConfig config, int device, std::uint32_t max_tokens)
        : EncoderBase(std::move(config), device, max_tokens) {
        const DeviceScope scope(device_);
        const auto start = std::chrono::steady_clock::now();
        place();
        const Sizes sizes(config_, max_tokens_);
        if (slot_bytes_ > sizes.slot || embed_unit_.bytes > sizes.embed)
            throw std::logic_error("vision encoder: a weight buffer is too small");
        weights_.load();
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
        make_rotary(rotary_, int(sizes.patches / 2), 10000.0); // The longest strip is two patches high.
        // The head split never writes the padding.
        for (auto* p : {q_.get(), k_.get(), v_.get()}) check(hipMemsetAsync(p, 0, sizes.split * 2, stream_), "clear buffers");
        weights_.upload(stream_, embed_unit_, embed_);
        check(hipStreamSynchronize(stream_), "initialize");
        report(qwen_vram(config_, max_tokens_),
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }

private:
    void run(const VisionImage& image) override {
        const auto p = patches(image);
        const int tokens = int(image.tokens()), rows = tokens * 4;
        const int width = p.width, heads = int(config_.heads), head = int(config_.head());
        const int capacity = round_up(int(patch_count(config_, max_tokens_)), kQueryBlock);
        // Rows of different widths share this buffer; the products read their padding as zeros.
        check(hipMemsetAsync(ffn_, 0, ffn_size_ * 2, stream_), "clear buffers");
        const auto* embed = embed_.get();
        patch_embed(stream_, rgb_, floats(embed, patch_weight_), floats(embed, patch_bias_), floats(embed, positions_), x_, p);
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const auto& layer = layers_[l];
            const auto* slot = units_.next(weights_, stream_, layer.unit, l + 1 < layers_.size() ? &layers_[l + 1].unit : &merge_in_unit_);
            norm(slot, layer.before_attention, rows);
            product(slot, layer.qkv, h_, width, qkv_, width * 3, rows, Output::Half, Activation::None);
            split_heads(stream_, qkv_, rotary_, q_, k_, v_, p.nx, rows, capacity, heads, head);
            attention(stream_, q_, k_, v_, h_, rows, capacity, heads, head, std::sqrt(float(head)));
            product(slot, layer.attention_out, h_, width, x_, width, rows, Output::Add, Activation::None);
            norm(slot, layer.before_ffn, rows);
            const int stride = layer.down.depth;
            for (int row = 0; row < rows; row += kFfnRows) {
                const int count = std::min(kFfnRows, rows - row);
                const auto at = std::size_t(row) * width;
                product(slot, layer.up, h_ + at, width, ffn_, stride, count, Output::Half, Activation::GeluTanh);
                product(slot, layer.down, ffn_, stride, x_ + at, width, count, Output::Add, Activation::None);
            }
        }
        // Merger: the four patches of a token side by side, then two layers.
        const auto* slot = units_.next(weights_, stream_, merge_in_unit_, &merge_out_unit_);
        norm(slot, last_norm_, rows);
        product(slot, merge_in_, h_, width * 4, ffn_, width * 4, tokens, Output::Half, Activation::GeluErf);
        slot = units_.next(weights_, stream_, merge_out_unit_, nullptr);
        product(slot, merge_out_, ffn_, width * 4, rows_, int(config_.output), tokens, Output::Float, Activation::None);
    }
    void norm(const std::byte* slot, const Norm& n, int rows) {
        layer_norm(stream_, x_, floats(slot, n.weight), floats(slot, n.bias), h_, rows, int(config_.width), config_.eps);
    }

    void place() {
        const int width = int(config_.width);
        const auto norm = [&](const std::string& name) {
            Norm n;
            n.weight = weights_.vector(name + ".weight", width);
            n.bias = weights_.vector(name + ".bias", width);
            return n;
        };
        embed_unit_ = weights_.unit([&] {
            patch_weight_ = weights_.vector("v.patch_embd.weight", std::size_t(config_.patch) * config_.patch * 3 * width);
            // A still image fills both frames of the temporal patch, so the two kernels act as their sum.
            weights_.add_to_last("v.patch_embd.weight.1");
            patch_bias_ = weights_.vector("v.patch_embd.bias", width);
            positions_ = weights_.vector("v.position_embd.weight",
                                         std::size_t(config_.position_side) * config_.position_side * width);
        });
        for (std::uint32_t l = 0; l < config_.layers; ++l) {
            const auto name = "v.blk." + std::to_string(l) + ".";
            Layer layer;
            layer.unit = weights_.unit([&] {
                layer.before_attention = norm(name + "ln1");
                layer.qkv = weights_.matrix(name + "attn_qkv", width * 3, width, true);
                layer.attention_out = weights_.matrix(name + "attn_out", width, width, true);
                layer.before_ffn = norm(name + "ln2");
                layer.up = weights_.matrix(name + "ffn_up", int(config_.ffn), width, true);
                layer.down = weights_.matrix(name + "ffn_down", width, int(config_.ffn), true);
            });
            slot_bytes_ = std::max(slot_bytes_, layer.unit.bytes);
            layers_.push_back(layer);
        }
        merge_in_unit_ = weights_.unit([&] {
            last_norm_ = norm("v.post_ln");
            merge_in_ = weights_.matrix("mm.0", width * 4, width * 4, true);
        });
        merge_out_unit_ = weights_.unit([&] { merge_out_ = weights_.matrix("mm.2", int(config_.output), width * 4, true); });
        slot_bytes_ = std::max({slot_bytes_, merge_in_unit_.bytes, merge_out_unit_.bytes});
    }

    std::vector<Layer> layers_;
    Norm last_norm_;
    Matrix merge_in_, merge_out_;
    Unit embed_unit_, merge_in_unit_, merge_out_unit_;
    std::size_t patch_weight_{}, patch_bias_{}, positions_{}, slot_bytes_{}, ffn_size_{};
    Memory<std::byte> embed_;
    Memory<_Float16> h_, qkv_, q_, k_, v_, ffn_;
    Memory<float> x_, rotary_;
};
} // namespace

Bytes qwen_vram(const VisionConfig& c, std::uint32_t max_tokens) {
    const Sizes s(c, max_tokens);
    return pixel_bytes(c, max_tokens) + s.patches * c.width * (4 + 2 + 6) + s.split * 6 + s.ffn * 2 +
           std::size_t(max_tokens) * c.output * 4 + s.slot * 2 + s.embed;
}
std::unique_ptr<VisionEncoder> qwen_encoder(VisionConfig config, int device, std::uint32_t max_tokens) {
    return std::make_unique<QwenEncoder>(std::move(config), device, max_tokens);
}
} // namespace rdna4::vision
