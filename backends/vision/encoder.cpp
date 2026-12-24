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
    for (int c = 0; c < 3; ++c) {
        p.scale[c] = 1.0f / (255.0f * config_.std[c]);
        p.shift[c] = -config_.mean[c] / config_.std[c];
    }
    return p;
}

void EncoderBase::make_rotary(Memory<float>& out, int positions, double base) const {
    const int quarter = int(config_.head()) / 4;
    std::vector<float> table(std::size_t(positions) * quarter * 2);
    for (int at = 0; at < positions; ++at)
        for (int i = 0; i < quarter; ++i) {
            const double angle = at * std::pow(base, -double(i) / quarter);
            table[(std::size_t(at) * quarter + i) * 2] = float(std::cos(angle));
            table[(std::size_t(at) * quarter + i) * 2 + 1] = float(std::sin(angle));
        }
    out.device(table.size());
    check(hipMemcpy(out, table.data(), table.size() * 4, hipMemcpyHostToDevice), "upload positions");
}

void EncoderBase::encode(const VisionImage& image, std::span<float> rows) {
    const auto bytes = pixel_bytes(config_, std::uint32_t(image.tokens()));
    if (!image.tokens() || image.tokens() > max_tokens_ || image.rgb.size() != bytes ||
        rows.size() != image.tokens() * config_.output)
        throw std::invalid_argument("vision encoder: unexpected image size");
    const DeviceScope scope(device_);
    std::memcpy(rgb_host_, image.rgb.data(), bytes);
    check(hipMemcpyAsync(rgb_, rgb_host_, bytes, hipMemcpyHostToDevice, stream_), "upload pixels");
    run(image);
    check(hipMemcpyAsync(rows_host_, rows_, rows.size_bytes(), hipMemcpyDeviceToHost, stream_), "read rows");
    check(hipStreamSynchronize(stream_), "encode");
    std::memcpy(rows.data(), rows_host_, rows.size_bytes());
    if (!std::ranges::all_of(rows, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("vision encoder: nonfinite image embeddings");
}
} // namespace vision

Bytes vision_vram_bytes(const VisionConfig& config, std::uint32_t max_tokens) {
    const auto tokens = std::clamp(max_tokens, config.min_tokens, config.max_tokens);
    return config.family == VisionFamily::Gemma ? vision::gemma_vram(config, tokens) : vision::qwen_vram(config, tokens);
}

std::unique_ptr<VisionEncoder> open_vision_encoder(VisionConfig config, int device, std::uint32_t max_tokens) {
    const auto open = config.family == VisionFamily::Gemma ? vision::gemma_encoder : vision::qwen_encoder;
    return open(std::move(config), device, max_tokens);
}
} // namespace rdna4
