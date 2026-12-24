// Image input without a GPU: the encoder file's header, decoding, sizes and resampling.
#include <rdna4/runtime/image_batch.hpp>
#include <rdna4/vision.hpp>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace rdna4;
namespace fs = std::filesystem;

#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

namespace {
template <class E> std::string thrown(const std::function<void()>& call) {
    try { call(); } catch (const E& e) { return e.what(); }
    return {};
}

struct Gguf {
    std::string fields, tensors;
    std::uint64_t field_count = 0, tensor_count = 0, data = 0;

    template <class T> static std::string raw(T value) { return {reinterpret_cast<const char*>(&value), sizeof(value)}; }
    static std::string text(std::string_view s) { return raw<std::uint64_t>(s.size()) + std::string(s); }
    void key(std::string_view name, std::uint32_t type, const std::string& value) {
        fields += text(name) + raw(type) + value;
        ++field_count;
    }
    void tensor(std::string_view name, std::vector<std::uint64_t> shape, std::uint32_t type = 0) {
        tensors += text(name) + raw(std::uint32_t(shape.size()));
        std::uint64_t bytes = type == 0 ? 4 : 2;
        for (const auto n : shape) { tensors += raw(n); bytes *= n; }
        tensors += raw(type) + raw(data);
        data += (bytes + 31) / 32 * 32;
        ++tensor_count;
    }
    void write(const fs::path& path, std::uint64_t missing = 0) const {
        std::ofstream out(path, std::ios::binary);
        auto head = std::string("GGUF") + raw(3u) + raw(tensor_count) + raw(field_count) + fields + tensors;
        head.resize((head.size() + 31) / 32 * 32);
        out << head << std::string(data - missing, '\0');
        REQUIRE(out.good());
    }
};

Gguf encoder_file(std::string_view projector = "qwen3vl_merger", std::uint32_t tensor_type = 0,
                  std::uint64_t positions = 3072) {
    Gguf g;
    const auto number = [&](std::string_view key, std::uint32_t v) { g.key(key, 4, Gguf::raw(v)); };
    const auto channels = [&](std::string_view key) {
        g.key(key, 9, Gguf::raw(6u) + Gguf::raw<std::uint64_t>(3) + Gguf::raw(0.5f) + Gguf::raw(0.5f) + Gguf::raw(0.5f));
    };
    g.key("general.architecture", 8, Gguf::text("clip"));
    g.key("clip.projector_type", 8, Gguf::text(projector));
    number("clip.vision.embedding_length", 8);
    number("clip.vision.feed_forward_length", 32);
    number("clip.vision.attention.head_count", 2);
    number("clip.vision.block_count", 3);
    number("clip.vision.patch_size", 16);
    number("clip.vision.projection_dim", 64);
    number("clip.vision.spatial_merge_size", 2);
    g.key("clip.vision.attention.layer_norm_epsilon", 6, Gguf::raw(1e-6f));
    channels("clip.vision.image_mean");
    channels("clip.vision.image_std");
    if (projector == "gemma4v") g.tensor("v.position_embd.weight", {8, positions, 2}, tensor_type);
    else g.tensor("v.position_embd.weight", {8, 16}, tensor_type);
    return g;
}

// Gemma: 3x3 patches per token, two position tables, and images that have to fit a batch.
void gemma_tests(const fs::path& path) {
    encoder_file("gemma4v").write(path);
    const auto c = read_vision_config(path);
    REQUIRE(c.family == VisionFamily::Gemma && c.merge == 3 && c.position_side == 3072 && c.pad == "<|image|>");
    const auto grid = [&](std::uint32_t w, std::uint32_t h, std::uint32_t limit) {
        const auto image = prepare_pixels(c, std::vector<std::uint8_t>(std::size_t(w) * h * 3, 9), w, h, limit);
        REQUIRE(image.patches_x == image.nx * 3 && image.rgb.size() == image.tokens() * 48 * 48 * 3);
        return std::pair(image.nx, image.ny);
    };
    using Grid = std::pair<std::uint32_t, std::uint32_t>;
    REQUIRE(grid(960, 672, 4096) == Grid(20, 14));
    REQUIRE(grid(3000, 3000, 4096) == Grid(32, 32));
    const auto tiny = grid(10, 10, 4096);
    REQUIRE(tiny.first * tiny.second >= 70 && tiny.first == tiny.second);
    encoder_file("gemma4v", 0, 3071).write(path);
    REQUIRE(thrown<std::runtime_error>([&] { (void)read_vision_config(path); }).find("too short") != std::string::npos);
}

void batch_tests() {
    using namespace runtime;
    const float row = 0;
    const std::vector<ImageInput> images{{10, 10, 10, 1, &row}, {150, 20, 5, 2, &row}};
    REQUIRE(image_batch({}, 0, 500, 128) == 128 && image_batch({}, 0, 5, 128) == 5);
    REQUIRE(image_batch(images, 0, 500, 128) == 128);  // The first image lies inside.
    REQUIRE(image_batch(images, 128, 372, 128) == 128); // So does the second...
    REQUIRE(image_batch(images, 120, 380, 128) == 30);
    REQUIRE(image_batch(images, 0, 500, 64) == 10);    // ...an image that does not fit starts the next batch...
    REQUIRE(image_batch(images, 0, 500, 160) == 150);
    REQUIRE(image_batch(images, 10, 490, 100) == 100); // ...and may fill it.
    REQUIRE(image_batch(images, 300, 1, 128) == 1);
    REQUIRE(!thrown<std::invalid_argument>([&] { (void)image_batch(images, 10, 490, 99); }).empty());
    REQUIRE(!thrown<std::invalid_argument>([&] { (void)image_batch(images, 0, 20, 128); }).empty());
    check_images(images, 300, 100);
    REQUIRE(!thrown<std::invalid_argument>([&] { check_images(images, 300, 99); }).empty());
    REQUIRE(!thrown<std::invalid_argument>([&] { check_images(images, 250, 100); }).empty());
    std::vector<std::size_t> at;
    for_images(images, 110, 128, [&](const ImageInput& i, std::size_t first) { at = {i.begin, first}; });
    REQUIRE(at == std::vector<std::size_t>{150, 40});
}

VisionConfig header_tests() {
    const auto path = fs::temp_directory_path() / "mofu-vision-test.gguf";
    struct Remove { fs::path p; ~Remove() { std::error_code e; fs::remove(p, e); } } remove{path};
    encoder_file().write(path);
    const auto config = read_vision_config(path);
    REQUIRE(config.width == 8 && config.ffn == 32 && config.heads == 2 && config.layers == 3 && config.head() == 4);
    REQUIRE(config.patch == 16 && config.merge == 2 && config.output == 64 && config.position_side == 4);
    REQUIRE(config.pad == "<|image_pad|>" && config.std[2] == 0.5f && config.projector == config.width * 4);
    encoder_file("other").write(path);
    REQUIRE(thrown<std::runtime_error>([&] { (void)read_vision_config(path); }).find("other") != std::string::npos);
    encoder_file("qwen3vl_merger", 8).write(path);
    REQUIRE(thrown<std::runtime_error>([&] { (void)read_vision_config(path); }).find("quantized") != std::string::npos);
    encoder_file().write(path, 64);
    REQUIRE(thrown<std::runtime_error>([&] { (void)read_vision_config(path); }).find("truncated") != std::string::npos);
    gemma_tests(path);
    batch_tests();
    return config;
}

using Rgb = std::vector<std::uint8_t>;

void size_tests(const VisionConfig& c) {
    const auto grid = [&](std::uint32_t w, std::uint32_t h, std::uint32_t limit = 2048) {
        const auto image = prepare_pixels(c, Rgb(std::size_t(w) * h * 3, 200), w, h, limit);
        REQUIRE(image.patches_x == image.nx * 2 && image.patches_y == image.ny * 2);
        REQUIRE(image.rgb.size() == image.tokens() * 32 * 32 * 3);
        for (const auto v : image.rgb) REQUIRE(v == 200); // The filter weights add up to one.
        return std::pair(image.nx, image.ny);
    };
    using Grid = std::pair<std::uint32_t, std::uint32_t>;
    REQUIRE(grid(640, 488) == Grid(20, 15));
    REQUIRE(grid(1024, 1024) == Grid(32, 32));
    REQUIRE(grid(1600, 1280) == Grid(50, 40));
    REQUIRE(grid(1600, 1280, 1000) == Grid(35, 28)); // Large images shrink to the limit...
    REQUIRE(grid(1, 1) == Grid(3, 3));               // ...tiny ones grow to the least size...
    REQUIRE(grid(20000, 8) == Grid(625, 1));         // ...and strips keep one token of height.
    REQUIRE(grid(8, 20000, 100) == Grid(1, 100));
    REQUIRE(!thrown<std::invalid_argument>([&] { (void)prepare_pixels(c, Rgb(5), 1, 1, 100); }).empty());

    // The key follows the pixels and the shape.
    Rgb pixels(256 * 128 * 3, 10);
    const auto wide = prepare_pixels(c, pixels, 256, 128, 2048), tall = prepare_pixels(c, pixels, 128, 256, 2048);
    REQUIRE(wide.key == prepare_pixels(c, pixels, 256, 128, 2048).key && wide.key != tall.key);
    pixels.back() ^= 1;
    REQUIRE(wide.key != prepare_pixels(c, pixels, 256, 128, 2048).key);
}

// The other families' size rules. A flat image stays flat: their filters add up to one, too.
void family_size_tests() {
    using Grid = std::pair<std::uint32_t, std::uint32_t>;
    VisionConfig c;
    c.patch = 14;
    c.merge = 2;
    c.min_tokens = 1;
    c.max_tokens = 4096;
    const auto grid = [&](std::uint32_t w, std::uint32_t h, std::uint32_t limit = 2048) {
        const auto image = prepare_pixels(c, Rgb(std::size_t(w) * h * 3, 200), w, h, limit);
        REQUIRE(image.tokens() <= limit && image.breaks == (c.row_breaks ? image.ny - 1 : 0));
        REQUIRE(image.tokens() == std::size_t(image.nx) * image.ny + image.breaks);
        REQUIRE(image.rgb.size() == std::size_t(image.nx) * image.ny * 28 * 28 * 3);
        for (const auto v : image.rgb) REQUIRE(v == 200);
        return Grid(image.nx, image.ny);
    };
    c.family = VisionFamily::Muse;
    REQUIRE(grid(560, 420) == Grid(20, 15));
    REQUIRE(grid(640, 488) == Grid(22, 17));   // 22.9 x 17.4: of the four roundings the closest to its proportions.
    REQUIRE(grid(2800, 2240, 2000) == Grid(50, 40));
    REQUIRE(grid(5, 5) == Grid(1, 1));
    REQUIRE(grid(20000, 8, 100) == Grid(100, 1));
    REQUIRE(grid(8, 20000, 100) == Grid(1, 100));
    c.family = VisionFamily::Pixtral;
    c.longest_edge = 1540;
    c.row_breaks = true;
    REQUIRE(grid(560, 420) == Grid(20, 15));
    REQUIRE(grid(561, 1) == Grid(21, 1));      // Sides round up...
    REQUIRE(grid(3080, 1540) == Grid(55, 28)); // ...after the longest one shrank to its limit.
    REQUIRE(grid(8, 20000) == Grid(1, 55));
    const auto [nx, ny] = grid(1540, 1540, 1000);
    REQUIRE(nx == ny && nx >= 29);
    REQUIRE(grid(1540, 1540, 1) == Grid(1, 1));
}

// A horizontal ramp keeps its slope when it is halved.
void resample_tests(const VisionConfig& c) {
    Rgb ramp(256 * 256 * 3);
    for (std::size_t y = 0; y < 256; ++y)
        for (std::size_t x = 0; x < 256; ++x)
            for (std::size_t k = 0; k < 3; ++k) ramp[(y * 256 + x) * 3 + k] = std::uint8_t(x);
    const auto same = prepare_pixels(c, ramp, 256, 256, 2048);
    REQUIRE(same.nx == 8 && same.rgb == ramp); // No resampling at the native size.
    const auto half = prepare_pixels(c, ramp, 256, 256, 16);
    REQUIRE(half.nx == 4 && half.ny == 4);
    for (std::size_t x = 3; x < 125; ++x) {
        const int got = half.rgb[(60 * 128 + x) * 3], exact = int(2 * x) + 1; // Center 2x + 0.5, rounded half up.
        REQUIRE(got == exact || got == exact - 1);
    }
}

// Uncompressed 24-bit (or 32-bit with alpha) BMP, bottom row first.
std::vector<std::byte> bmp(std::uint32_t w, std::uint32_t h, const std::function<std::uint32_t(std::uint32_t, std::uint32_t)>& rgba) {
    const std::uint32_t stride = w * 4;
    std::string out = "BM";
    const auto u32 = [&](std::uint32_t v) { out += Gguf::raw(v); };
    const auto u16 = [&](std::uint16_t v) { out += Gguf::raw(v); };
    u32(14 + 108 + stride * h); u32(0); u32(14 + 108);
    u32(108); u32(w); u32(h); u16(1); u16(32); u32(3); u32(stride * h); u32(0); u32(0); u32(0); u32(0);
    u32(0xFF); u32(0xFF00); u32(0xFF0000); u32(0xFF000000);
    out.resize(14 + 108);
    for (std::uint32_t y = h; y-- > 0;)
        for (std::uint32_t x = 0; x < w; ++x) u32(rgba(x, y));
    std::vector<std::byte> bytes(out.size());
    std::memcpy(bytes.data(), out.data(), out.size());
    return bytes;
}

void decode_tests(const VisionConfig& c) {
    // 128 x 96: red left half, transparent right half (white after blending), green top row.
    const auto image = prepare_image(c, bmp(128, 96, [](auto x, auto y) {
        return y == 0 ? 0xFF00FF00u : x < 64 ? 0xFF0000FFu : 0x000000FFu;
    }), 2048);
    REQUIRE(image.nx == 4 && image.ny == 3);
    const auto at = [&](std::size_t x, std::size_t y) {
        const auto* p = &image.rgb[(y * 128 + x) * 3];
        return unsigned(p[0]) << 16 | unsigned(p[1]) << 8 | p[2];
    };
    REQUIRE(at(5, 0) == 0x00FF00 && at(5, 50) == 0xFF0000 && at(100, 50) == 0xFFFFFF);
    for (const auto size : {0u, 4u, 60u}) {
        std::vector<std::byte> junk(size, std::byte{0x41});
        REQUIRE(!thrown<std::invalid_argument>([&] { (void)prepare_image(c, junk, 2048); }).empty());
    }
    auto huge = bmp(4, 4, [](auto, auto) { return 0u; });
    const std::uint32_t side = 30000;
    std::memcpy(huge.data() + 18, &side, 4);
    std::memcpy(huge.data() + 22, &side, 4);
    REQUIRE(thrown<std::invalid_argument>([&] { (void)prepare_image(c, huge, 2048); }).find("megapixels") != std::string::npos);
#ifdef _WIN32
    // The first picture as WebP, read by the codec Windows brings; machines without it refuse the format.
    constexpr std::uint8_t webp[] = {
        0x52, 0x49, 0x46, 0x46, 0x32, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4C,
        0x26, 0x00, 0x00, 0x00, 0x2F, 0x7F, 0xC0, 0x17, 0x10, 0x17, 0x20, 0x10, 0x48, 0xDA, 0x1F, 0x7A,
        0x8D, 0xF9, 0x8F, 0xF9, 0x0F, 0x6C, 0x81, 0x40, 0xD2, 0x66, 0x25, 0x5F, 0xF2, 0x45, 0xC7, 0x0B,
        0x9C, 0x88, 0xFE, 0x4F, 0x40, 0xE6, 0xD5, 0xE8, 0xFF, 0x0E};
    std::vector<std::byte> file(sizeof(webp));
    std::memcpy(file.data(), webp, sizeof(webp));
    VisionImage same;
    const auto error = thrown<std::invalid_argument>([&] { same = prepare_image(c, file, 2048); });
    if (error.empty()) REQUIRE(same.nx == image.nx && same.ny == image.ny && same.rgb == image.rgb);
    else REQUIRE(error.find("unsupported") != std::string::npos);
    std::printf("WebP codec: %s\n", error.empty() ? "present" : "missing");
#endif
}

struct Counting final : VisionEncoder {
    VisionConfig c;
    unsigned calls = 0;
    explicit Counting(VisionConfig config) : c(std::move(config)) {}
    const VisionConfig& config() const override { return c; }
    std::uint32_t max_tokens() const override { return 2048; }
    void encode(const VisionImage& image, std::span<float> rows) override {
        ++calls;
        REQUIRE(rows.size() == image.tokens() * c.output);
        std::ranges::fill(rows, float(image.key % 1000));
    }
};

void reuse_tests(const VisionConfig& c) {
    Counting encoder(c);
    std::vector<VisionImage> images;
    for (std::uint8_t i = 0; i < 3; ++i) images.push_back(prepare_pixels(c, Rgb(256 * 256 * 3, i), 256, 256, 2048));
    const auto first = encoder.rows(images[0]);
    REQUIRE(encoder.rows(images[1])->front() == float(images[1].key % 1000) && encoder.calls == 2);
    REQUIRE(encoder.rows(images[0]) == first && encoder.calls == 2);
    // 300 images of 1 MiB push old ones out of the 256 MiB budget; rows in use stay valid.
    encoder.c.output = 4096;
    for (int i = 0; i < 300; ++i) {
        images[2].key = 1000 + i;
        (void)encoder.rows(images[2]);
    }
    REQUIRE(first->front() == float(images[0].key % 1000));
    const auto before = encoder.calls;
    (void)encoder.rows(images[0]);
    REQUIRE(encoder.calls == before + 1);
}
} // namespace

int main() try {
    const auto config = header_tests();
    family_size_tests();
    size_tests(config);
    resample_tests(config);
    decode_tests(config);
    reuse_tests(config);
    std::cout << "vision tests passed\n";
} catch (const std::exception& e) {
    std::cerr << "vision test failed: " << e.what() << '\n';
    return 1;
}
