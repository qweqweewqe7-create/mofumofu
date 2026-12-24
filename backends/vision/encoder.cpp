#include "encoder.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace rdna4 {
namespace vision {
EncoderBase::EncoderBase(VisionConfig config, int device, std::uint32_t max_tokens)
    : config_(std::move(config)), device_(device),
      max_tokens_(std::clamp(max_tokens, config_.min_tokens, config_.max_tokens)),
      weights_(read_vision_file(config_.file)) {
    const DeviceScope scope(device_);
    hipDeviceProp_t properties{};
    check(hipGetDeviceProperties(&properties, device_), "device properties");
    if (!std::string_view(properties.gcnArchName).starts_with("gfx120"))
        throw std::runtime_error("the vision encoder needs an RDNA4 GPU");
    check(hipStreamCreate(&stream_), "create stream");
}

EncoderBase::~EncoderBase() {
    int previous = 0;
    (void)hipGetDevice(&previous);
    (void)hipSetDevice(device_);
    if (stream_) {
        (void)hipStreamSynchronize(stream_);
        (void)hipStreamDestroy(stream_);
    }
    (void)hipSetDevice(previous);
}

void EncoderBase::allocate_io() {
    rgb_host_.host(pixel_bytes(config_, max_tokens_));
    rgb_.device(pixel_bytes(config_, max_tokens_));
    rows_host_.host(std::size_t(max_tokens_) * config_.output);
    rows_.device(std::size_t(max_tokens_) * config_.output);
}

void EncoderBase::report(Bytes vram, double seconds) const {
    hipDeviceProp_t properties{};
    check(hipGetDeviceProperties(&properties, device_), "device properties");
    std::fprintf(stderr, "[mofu] vision: %s on %s, up to %u tokens per image, %.0f MiB in host memory, %.0f MiB VRAM, %.1f s\n",
                 config_.file.filename().string().c_str(), properties.name, max_tokens_, double(weights_.bytes()) / 1048576,
                 double(vram) / 1048576, seconds);
}

Patches EncoderBase::patches(const VisionImage& image) const {
    Patches p;
    p.nx = int(image.nx);
    p.ny = int(image.ny);
    p.merge = int(config_.merge);
    p.patch = int(config_.patch);
    p.width = int(config_.width);
    p.position_side = int(config_.position_side);
    if (config_.window) p.window = int(config_.window);
    for (int c = 0; c < 3; ++c) {
        p.scale[c] = 1.0f / (255.0f * config_.std[c]);
        p.shift[c] = -config_.mean[c] / config_.std[c];
    }
    return p;
}

void EncoderBase::make_rotary(Memory<float>& out, int positions, double base, double scale) const {
    const int quarter = int(config_.head()) / 4;
    std::vector<float> table(std::size_t(positions) * quarter * 2);
    for (int at = 0; at < positions; ++at)
        for (int i = 0; i < quarter; ++i) {
            const double angle = at * scale * std::pow(base, -double(i) / quarter);
            table[(std::size_t(at) * quarter + i) * 2] = float(std::cos(angle));
            table[(std::size_t(at) * quarter + i) * 2 + 1] = float(std::sin(angle));
        }
    out.device(table.size());
    check(hipMemcpy(out, table.data(), table.size() * 4, hipMemcpyHostToDevice), "upload positions");
}

void EncoderBase::encode(const VisionImage& image, std::span<float> rows) {
    const std::uint32_t cells = image.nx * image.ny, breaks = config_.row_breaks && image.ny ? image.ny - 1 : 0;
    const auto bytes = pixel_bytes(config_, cells);
    if (!cells || image.breaks != breaks || image.tokens() > max_tokens_ || image.rgb.size() != bytes ||
        rows.size() != image.tokens() * config_.output)
        throw std::invalid_argument("vision encoder: unexpected image size");
    const DeviceScope scope(device_);
    std::memcpy(rgb_host_, image.rgb.data(), bytes);
    check(hipMemcpyAsync(rgb_, rgb_host_, bytes, hipMemcpyHostToDevice, stream_), "upload pixels");
    run(image);
    const std::size_t width = config_.output;
    check(hipMemcpyAsync(rows_host_, rows_, cells * width * 4, hipMemcpyDeviceToHost, stream_), "read rows");
    check(hipStreamSynchronize(stream_), "encode");
    // The encoder's tokens follow window by window, the rows line by line with their breaks.
    const std::uint32_t side = config_.window ? config_.window : std::max(image.nx, image.ny), line = image.nx + (breaks ? 1 : 0);
    const float* from = rows_host_;
    for (std::uint32_t wy = 0; wy < image.ny; wy += side)
        for (std::uint32_t wx = 0; wx < image.nx; wx += side)
            for (auto y = wy; y < std::min(wy + side, image.ny); ++y) {
                const auto count = std::min(side, image.nx - wx) * width;
                std::memcpy(rows.data() + (std::size_t(y) * line + wx) * width, from, count * 4);
                from += count;
            }
    for (std::uint32_t y = 0; y < breaks; ++y)
        std::memcpy(rows.data() + (std::size_t(y) * line + image.nx) * width, row_break_, width * 4);
    if (!std::ranges::all_of(rows, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("vision encoder: nonfinite image embeddings");
}
} // namespace vision

Bytes vision_vram_bytes(const VisionConfig& config, std::uint32_t max_tokens) {
    const auto tokens = std::clamp(max_tokens, config.min_tokens, config.max_tokens);
    return config.family == VisionFamily::Gemma ? vision::gemma_vram(config, tokens) : vision::prenorm_vram(config, tokens);
}

std::unique_ptr<VisionEncoder> open_vision_encoder(VisionConfig config, int device, std::uint32_t max_tokens) {
    const auto open = config.family == VisionFamily::Gemma ? vision::gemma_encoder : vision::prenorm_encoder;
    return open(std::move(config), device, max_tokens);
}
} // namespace rdna4
