// GGML types the engine reads, by what a tensor is for. The planner refuses other files before anything is loaded.
#pragma once

#include <rdna4/kernels/gguf_rows.hpp>

#include <cstdint>

namespace qx {
// Kernels exist for each of them: expert_format() maps the same types.
constexpr bool reads_experts(std::uint32_t type) {
    return type == 2 || type == 3 || (type >= 6 && type <= 8) || (type >= 10 && type <= 14) || (type >= 16 && type <= 23) || type == 29 || type == 39 || type == 42;
}
// The GPU looks tokens up in pinned RAM.
constexpr bool reads_embedding(std::uint32_t type) { return type == 1 || type == 30 || reads_experts(type); }
// What gd::launch_gemv multiplies with.
constexpr bool reads_head(std::uint32_t type) { return reads_experts(type); }
// Decoded on the CPU: n-gram rows as they are needed, dense matrices once.
constexpr bool reads_rows(std::uint32_t type, std::int64_t k) { return rdna4::kernels::row_size(type, k) != 0; }
} // namespace qx
