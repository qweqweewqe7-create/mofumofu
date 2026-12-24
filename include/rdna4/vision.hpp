#pragma once
// Image input: the encoder file (mmproj GGUF), image preparation on the CPU, and the GPU encoder.
#include <rdna4/hardware.hpp>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace rdna4 {
enum class VisionFamily : std::uint8_t { Qwen, Gemma, Muse, Pixtral };

// What a mmproj file says about its encoder and how the language model expects its images.
struct VisionConfig {
    VisionFamily family{};
    std::filesystem::path file;
    std::uint32_t width{}, ffn{}, heads{}, layers{};
    std::uint32_t patch{}, merge{};    // Pixels per patch side, patches per token side.
    std::uint32_t output{};            // Width of the language model's embeddings.
    std::uint32_t position_side{};     // Learned positions per axis: a square grid (Qwen, Muse) or two tables (Gemma).
    std::uint32_t projector{};         // Width behind the first step of the projector (all but Gemma).
    std::uint32_t window{};            // Tokens per side of the attention windows most layers keep to; 0: none.
    std::uint32_t longest_edge{};      // Pixels, for models that only shrink images longer than this; 0: no such rule.
    bool row_breaks{};                 // One more token between the rows of an image.
    float eps{};
    float mean[3]{}, std[3]{};
    std::uint32_t min_tokens{}, max_tokens{};
    // One image in a prompt is begin + pad repeated once per token + end; pad is a special token.
    std::string begin, pad, end;

    std::uint32_t head() const { return width / heads; }
};
// Throws std::runtime_error for a file that is not a supported encoder.
VisionConfig read_vision_config(const std::filesystem::path& mmproj);

// Resized pixels, ready for the encoder.
struct VisionImage {
    std::uint32_t patches_x{}, patches_y{};
    std::uint32_t nx{}, ny{};          // Token grid.
    std::vector<std::uint8_t> rgb;     // Rows of patches_x * patch pixels.
    std::uint64_t key{};               // Hash of the pixels and the grid.
    std::uint32_t breaks{};            // Tokens between the rows.
    std::size_t tokens() const { return std::size_t(nx) * ny + breaks; }
};
// Decodes JPEG, PNG, WebP, BMP or GIF bytes (EXIF orientation applied, transparency over white) and resizes to at most
// max_tokens. Throws std::invalid_argument for data that is not a usable image.
VisionImage prepare_image(const VisionConfig&, std::span<const std::byte> file, std::uint32_t max_tokens);
VisionImage prepare_pixels(const VisionConfig&, std::span<const std::uint8_t> rgb, std::uint32_t width,
                           std::uint32_t height, std::uint32_t max_tokens);

struct PromptImage {
    std::size_t begin{};               // Index of the image's first pad token in the prompt.
    VisionImage image;
};

// One thread at a time.
class VisionEncoder {
public:
    using Rows = std::shared_ptr<const std::vector<float>>;
    virtual ~VisionEncoder() = default;
    virtual const VisionConfig& config() const = 0;
    virtual std::uint32_t max_tokens() const = 0;
    // Writes image.tokens() rows of config().output floats, line by line.
    virtual void encode(const VisionImage&, std::span<float> rows) = 0;
    // The same rows, kept for a while: a chat sends its earlier images again with every turn.
    Rows rows(const VisionImage&);
private:
    struct Kept { std::uint64_t key{}; std::uint32_t nx{}, ny{}; Rows rows; };
    std::vector<Kept> kept_; // Most recently used last.
};
// VRAM the encoder takes while it is open.
Bytes vision_vram_bytes(const VisionConfig&, std::uint32_t max_tokens);
// Keeps the weights in host memory and uploads them layer by layer, so VRAM holds the working buffers only.
std::unique_ptr<VisionEncoder> open_vision_encoder(VisionConfig, int device, std::uint32_t max_tokens);
} // namespace rdna4
