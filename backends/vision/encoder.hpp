#pragma once
// What the encoder families share: one stream on one GPU, pixels in, embeddings out.
#include "kernels.hpp"
#include "weights.hpp"
#include <memory>
#include <span>

namespace rdna4::vision {
class EncoderBase : public VisionEncoder {
public:
    ~EncoderBase() override;
    const VisionConfig& config() const override { return config_; }
    std::uint32_t max_tokens() const override { return max_tokens_; }
    void encode(const VisionImage& image, std::span<float> rows) override;

protected:
    EncoderBase(VisionConfig config, int device, std::uint32_t max_tokens);
    // Enqueues the work from rgb_ to rows_.
    virtual void run(const VisionImage& image) = 0;

    // Call with the device selected, before and after the family's own allocations.
    void allocate_io();
    void report(Bytes vram, double seconds) const;
    Patches patches(const VisionImage& image) const;
    static const float* floats(const std::byte* base, std::size_t offset) {
        return reinterpret_cast<const float*>(base + offset);
    }
    void product(const std::byte* base, const Matrix& m, const _Float16* x, int x_stride, void* y, int y_stride, int rows,
                 Output output, Activation activation) {
        gemm(stream_, x, x_stride, reinterpret_cast<const _Float16*>(base + m.weight),
             m.bias == Matrix::none ? nullptr : floats(base, m.bias), y, y_stride, rows, m.columns, m.depth, output,
             activation);
    }
    // cos, sin for [position][head / 4], frequencies falling from 1 towards 1 / base.
    void make_rotary(Memory<float>& table, int positions, double base) const;

    VisionConfig config_;
    int device_{};
    std::uint32_t max_tokens_{};
    hipStream_t stream_{};
    WeightStore weights_;
    UnitStream units_;
    Memory<std::uint8_t> rgb_host_, rgb_;
    Memory<float> rows_, rows_host_;
};

std::unique_ptr<VisionEncoder> qwen_encoder(VisionConfig, int device, std::uint32_t max_tokens);
Bytes qwen_vram(const VisionConfig&, std::uint32_t max_tokens);
std::unique_ptr<VisionEncoder> gemma_encoder(VisionConfig, int device, std::uint32_t max_tokens);
Bytes gemma_vram(const VisionConfig&, std::uint32_t max_tokens);

inline constexpr int kFfnRows = 2048; // Patches per step through the feed-forward layers.
inline std::size_t patch_count(const VisionConfig& c, std::uint32_t tokens) { return std::size_t(tokens) * c.merge * c.merge; }
inline std::size_t pixel_bytes(const VisionConfig& c, std::uint32_t tokens) {
    return patch_count(c, tokens) * c.patch * c.patch * 3;
}
// Elements of the split Q, K or V.
inline std::size_t split_size(const VisionConfig& c, std::uint32_t tokens) {
    return std::size_t(c.heads) * round_up(int(c.head()), kHeadAlign) * round_up(int(patch_count(c, tokens)), kQueryBlock);
}
} // namespace rdna4::vision
