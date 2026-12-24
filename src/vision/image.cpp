#include <rdna4/vision.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#endif
#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_MAX_DIMENSIONS 32768
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "third_party/stb_image.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace rdna4 {
namespace {
constexpr std::uint64_t max_pixels = 64'000'000; // Decoded size guard against tiny files with huge dimensions.

struct Pixels {
    std::uint32_t width{}, height{};
    std::vector<std::uint8_t> rgb;
};

// Work split over a few threads; every row is independent.
template <class F> void parallel_rows(std::uint32_t rows, F&& body) {
    const auto workers = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
    if (rows < 64 || workers == 1) return body(0u, rows);
    std::vector<std::jthread> threads;
    for (unsigned i = 0; i < workers; ++i)
        threads.emplace_back([&, i] { body(rows * i / workers, rows * (i + 1) / workers); });
}

// EXIF orientation (1-8) of a JPEG file, 1 when absent. Cameras store the sensor's rows and note the rotation here.
int exif_orientation(std::span<const std::uint8_t> file) {
    if (file.size() < 4 || file[0] != 0xFF || file[1] != 0xD8) return 1;
    for (std::size_t at = 2; at + 4 <= file.size() && file[at] == 0xFF;) {
        const auto marker = file[at + 1];
        if (marker == 0xDA || marker == 0xD9) break;
        const std::size_t length = file[at + 2] << 8 | file[at + 3];
        if (length < 2 || at + 2 + length > file.size()) break;
        const auto body = file.subspan(at + 4, length - 2);
        at += 2 + length;
        if (marker != 0xE1 || body.size() < 14 || std::memcmp(body.data(), "Exif\0\0", 6)) continue;
        const auto tiff = body.subspan(6);
        const bool little = tiff[0] == 'I';
        const auto read = [&](std::size_t p, unsigned bytes) {
            std::uint32_t value = 0;
            for (unsigned i = 0; i < bytes; ++i)
                value |= std::uint32_t(tiff[p + i]) << 8 * (little ? i : bytes - 1 - i);
            return value;
        };
        const std::size_t directory = read(4, 4);
        if (directory > tiff.size() || tiff.size() - directory < 2) return 1;
        const auto entries = read(directory, 2);
        for (std::size_t i = 0; i < entries; ++i) {
            const auto entry = directory + 2 + i * 12;
            if (entry + 12 > tiff.size()) break;
            if (read(entry, 2) != 0x0112) continue;
            const auto value = read(entry + 8, 2);
            return value >= 1 && value <= 8 ? int(value) : 1;
        }
        return 1;
    }
    return 1;
}

Pixels oriented(Pixels in, int orientation) {
    if (orientation == 1) return in;
    const bool swapped = orientation >= 5;
    Pixels out{swapped ? in.height : in.width, swapped ? in.width : in.height, {}};
    out.rgb.resize(in.rgb.size());
    const auto w = in.width, h = in.height;
    for (std::uint32_t y = 0; y < out.height; ++y)
        for (std::uint32_t x = 0; x < out.width; ++x) {
            std::uint32_t sx = swapped ? y : x, sy = swapped ? x : y;
            if (orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8) sx = w - 1 - sx;
            if (orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7) sy = h - 1 - sy;
            std::memcpy(&out.rgb[(std::size_t(y) * out.width + x) * 3], &in.rgb[(std::size_t(sy) * w + sx) * 3], 3);
        }
    return out;
}

Pixels decode(std::span<const std::byte> file) {
    const auto* bytes = reinterpret_cast<const stbi_uc*>(file.data());
    if (file.empty() || file.size() > INT32_MAX) throw std::invalid_argument("the image is empty or too large");
    int width = 0, height = 0, channels = 0;
    if (!stbi_info_from_memory(bytes, int(file.size()), &width, &height, &channels))
        throw std::invalid_argument("unsupported image data; send a JPEG, PNG, BMP or GIF");
    if (std::uint64_t(width) * std::uint64_t(height) > max_pixels)
        throw std::invalid_argument("the image has more than 64 megapixels");
    const bool alpha = channels == 2 || channels == 4;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> data(
        stbi_load_from_memory(bytes, int(file.size()), &width, &height, &channels, alpha ? 4 : 3), stbi_image_free);
    if (!data) throw std::invalid_argument("the image data is damaged");
    Pixels out{std::uint32_t(width), std::uint32_t(height), {}};
    const auto count = std::size_t(width) * std::size_t(height);
    if (!alpha) {
        out.rgb.assign(data.get(), data.get() + count * 3);
    } else {
        out.rgb.resize(count * 3);
        for (std::size_t i = 0; i < count; ++i) {
            const auto* px = data.get() + i * 4;
            for (int c = 0; c < 3; ++c)
                out.rgb[i * 3 + c] = std::uint8_t((px[c] * px[3] + 255 * (255 - px[3]) + 127) / 255);
        }
    }
    return oriented(std::move(out), exif_orientation({bytes, file.size()}));
}

// Separable antialiased bicubic (a = -0.5) in 22-bit fixed point: the arithmetic of Pillow's Image.resize, which the
// models' own processors use.
struct Filter {
    unsigned taps{};
    std::vector<std::uint32_t> first, count;
    std::vector<std::int32_t> weight;

    Filter(std::uint32_t in, std::uint32_t out) : first(out), count(out) {
        const double scale = double(in) / out, stretch = std::max(scale, 1.0), support = 2.0 * stretch;
        taps = unsigned(std::ceil(support)) * 2 + 1;
        weight.resize(std::size_t(out) * taps);
        std::vector<double> w(taps);
        for (std::uint32_t i = 0; i < out; ++i) {
            const double center = (i + 0.5) * scale;
            const int lo = std::max(0, int(center - support + 0.5));
            const int hi = std::min(int(in), int(center + support + 0.5));
            double sum = 0;
            for (int x = lo; x < hi; ++x) sum += w[x - lo] = cubic((x - center + 0.5) / stretch);
            first[i] = std::uint32_t(lo);
            count[i] = std::uint32_t(hi - lo);
            for (int x = 0; x < hi - lo; ++x) {
                const double v = sum != 0 ? w[x] / sum : w[x];
                weight[std::size_t(i) * taps + x] = std::int32_t(v * (1 << 22) + (v < 0 ? -0.5 : 0.5));
            }
        }
    }
    static double cubic(double x) {
        constexpr double a = -0.5;
        x = std::fabs(x);
        if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
        if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
        return 0;
    }
};
std::uint8_t clip8(std::int32_t v) { return std::uint8_t(std::clamp(v >> 22, 0, 255)); }

std::vector<std::uint8_t> resize(const std::uint8_t* in, std::uint32_t w, std::uint32_t h, std::uint32_t out_w,
                                 std::uint32_t out_h) {
    std::vector<std::uint8_t> wide(std::size_t(out_w) * h * 3), out(std::size_t(out_w) * out_h * 3);
    if (w == out_w) {
        std::memcpy(wide.data(), in, wide.size());
    } else {
        const Filter f(w, out_w);
        parallel_rows(h, [&](std::uint32_t y0, std::uint32_t y1) {
            for (auto y = y0; y < y1; ++y)
                for (std::uint32_t x = 0; x < out_w; ++x) {
                    const auto* src = in + (std::size_t(y) * w + f.first[x]) * 3;
                    const auto* k = &f.weight[std::size_t(x) * f.taps];
                    std::int32_t s[3] = {1 << 21, 1 << 21, 1 << 21};
                    for (std::uint32_t t = 0; t < f.count[x]; ++t)
                        for (int c = 0; c < 3; ++c) s[c] += src[t * 3 + c] * k[t];
                    for (int c = 0; c < 3; ++c) wide[(std::size_t(y) * out_w + x) * 3 + c] = clip8(s[c]);
                }
        });
    }
    if (h == out_h) return wide;
    const Filter f(h, out_h);
    const std::size_t stride = std::size_t(out_w) * 3;
    parallel_rows(out_h, [&](std::uint32_t y0, std::uint32_t y1) {
        std::vector<std::int32_t> sum(stride);
        for (auto y = y0; y < y1; ++y) {
            std::ranges::fill(sum, 1 << 21);
            for (std::uint32_t t = 0; t < f.count[y]; ++t) {
                const auto* src = &wide[(f.first[y] + t) * stride];
                const auto k = f.weight[std::size_t(y) * f.taps + t];
                for (std::size_t i = 0; i < stride; ++i) sum[i] += src[i] * k;
            }
            for (std::size_t i = 0; i < stride; ++i) out[y * stride + i] = clip8(sum[i]);
        }
    });
    return out;
}

// The size rule of the Qwen processors: keep the aspect ratio, round each side to whole tokens and keep the area
// between the limits.
std::pair<std::uint32_t, std::uint32_t> target_size(double w, double h, double side, double min_tokens,
                                                    double max_tokens) {
    double tw = std::max(1.0, std::nearbyint(w / side)), th = std::max(1.0, std::nearbyint(h / side));
    if (tw * th > max_tokens) {
        const double shrink = std::sqrt(w * h / (max_tokens * side * side));
        tw = std::max(1.0, std::floor(w / shrink / side));
        th = std::max(1.0, std::floor(h / shrink / side));
        // A very long strip has one side pinned at a single token.
        if (tw * th > max_tokens) (tw > th ? tw : th) = max_tokens;
    } else if (tw * th < min_tokens) {
        const double grow = std::sqrt(min_tokens * side * side / (w * h));
        tw = std::ceil(w * grow / side);
        th = std::ceil(h * grow / side);
        if (tw * th > max_tokens) (tw > th ? tw : th) = max_tokens;
    }
    return {std::uint32_t(tw), std::uint32_t(th)};
}
} // namespace

VisionImage prepare_pixels(const VisionConfig& c, std::span<const std::uint8_t> rgb, std::uint32_t width,
                           std::uint32_t height, std::uint32_t max_tokens) {
    if (!width || !height || rgb.size() != std::size_t(width) * height * 3)
        throw std::invalid_argument("the image has no pixels");
    const auto side = c.patch * c.merge;
    const auto limit = std::clamp(max_tokens, c.min_tokens, c.max_tokens);
    VisionImage out;
    std::tie(out.nx, out.ny) = target_size(width, height, side, c.min_tokens, limit);
    out.patches_x = out.nx * c.merge;
    out.patches_y = out.ny * c.merge;
    out.rgb = resize(rgb.data(), width, height, out.nx * side, out.ny * side);
    std::uint64_t key = 0xcbf29ce484222325ull;
    const auto mix = [&key](std::uint64_t v) { key = (key ^ v) * 0x100000001b3ull; key ^= key >> 32; };
    mix(out.nx);
    mix(out.ny);
    std::size_t i = 0;
    for (; i + 8 <= out.rgb.size(); i += 8) {
        std::uint64_t word;
        std::memcpy(&word, &out.rgb[i], 8);
        mix(word);
    }
    for (; i < out.rgb.size(); ++i) mix(out.rgb[i]);
    out.key = key;
    return out;
}

VisionImage prepare_image(const VisionConfig& c, std::span<const std::byte> file, std::uint32_t max_tokens) {
    const auto pixels = decode(file);
    return prepare_pixels(c, pixels.rgb, pixels.width, pixels.height, max_tokens);
}
} // namespace rdna4
