#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace rdna4 {
struct SystemImage {
    std::uint32_t width{}, height{};
    std::vector<std::uint8_t> rgba; // Empty when the picture exceeds the pixel limit.
};
// Empty when no installed codec reads the file.
std::optional<SystemImage> decode_with_system(std::span<const std::byte> file, std::uint64_t max_pixels);
} // namespace rdna4
