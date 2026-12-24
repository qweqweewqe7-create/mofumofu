#pragma once
// Batches for language models whose image tokens attend to each other in both directions (Gemma): an image has to be
// read in one batch, and its rows see up to its last cell.
#include <rdna4/engine.hpp>
#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace rdna4::runtime {
// Batches of this many rows or fewer run the decode kernels, which only look back.
inline constexpr std::size_t image_min_rows = 5;

inline void check_images(std::span<const ImageInput> images, std::size_t context, std::size_t batch) {
    std::size_t end = 0;
    for (const auto& image : images) {
        if (image.tokens() < image_min_rows || image.tokens() > batch)
            throw std::invalid_argument("an image must fit one prompt batch");
        if (image.begin < end || image.begin >= context || image.tokens() >= context - image.begin)
            throw std::invalid_argument("an image lies outside the sequence");
        end = image.begin + image.tokens();
    }
}

// Rows of the batch that starts at pos: as many of the `left` cells as fit without ending inside an image.
inline std::size_t image_batch(std::span<const ImageInput> images, std::size_t pos, std::size_t left, std::size_t batch) {
    const auto end = pos + std::min(left, batch);
    for (const auto& image : images) {
        if (end <= image.begin || end >= image.begin + image.tokens()) continue;
        if (image.begin <= pos || pos + left < image.begin + image.tokens())
            throw std::invalid_argument("a prompt part cannot begin or end in an image");
        return image.begin - pos;
    }
    return end - pos;
}

// Calls use(image, first row in the batch) for every image in the batch [pos, pos + rows).
template <class Use>
void for_images(std::span<const ImageInput> images, std::size_t pos, std::size_t rows, Use&& use) {
    for (const auto& image : images) {
        if (image.begin + image.tokens() <= pos || image.begin >= pos + rows) continue;
        if (!image.rows) throw std::invalid_argument("image embeddings are missing");
        use(image, image.begin - pos);
    }
}
} // namespace rdna4::runtime
