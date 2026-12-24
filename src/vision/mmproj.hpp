#pragma once
#include <rdna4/vision.hpp>
#include <map>
#include <string>
#include <vector>

namespace rdna4 {
struct VisionTensor {
    std::vector<std::uint64_t> shape;  // GGUF order: the fastest dimension first.
    std::uint32_t type{};              // ggml type: 0 F32, 1 F16, 30 BF16.
    std::uint64_t offset{}, elements{}, bytes{};
};
struct VisionFile {
    VisionConfig config;
    std::map<std::string, VisionTensor, std::less<>> tensors;
    const VisionTensor& at(std::string_view name) const;
};
VisionFile read_vision_file(const std::filesystem::path& mmproj);
} // namespace rdna4
