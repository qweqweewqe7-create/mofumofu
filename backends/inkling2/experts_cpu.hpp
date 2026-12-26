#pragma once
// Routed experts on the CPU with the arithmetic of exact.hpp: the bits of the decode kernels, whatever the instruction set.
#include <cstddef>
#include <cstdint>

namespace rdna4::inkling2 {

enum class ExpertIsa { Scalar, Avx2, Avx512 };
ExpertIsa best_expert_isa();
const char* name(ExpertIsa);

struct ExpertMatrix {
    const std::uint8_t* data{}; // Row 0, as in the GGUF.
    bool nvfp4{};               // Otherwise Q8_0.
    std::size_t cols{};         // A multiple of 64.
    float side_scale{1};        // The .scale entry of the expert's own ID; 1 for Q8_0.
    std::size_t row_bytes() const { return nvfp4 ? cols / 64 * 36 : cols / 32 * 34; }
};

// The input in lane order: per step 8 (NVFP4) or 4 (Q8_0) groups of 32 lanes. Steps past the last column are zero.
constexpr std::size_t lane_floats(bool nvfp4, std::size_t cols) {
    return nvfp4 ? (cols + 255) / 256 * 256 : (cols + 127) / 128 * 128;
}
void to_lanes(bool nvfp4, const float* x, std::size_t cols, float* lanes);

// y[r] = side_scale * dot(row r, x) for r in [first, last).
void lane_gemv(ExpertIsa isa, const ExpertMatrix& m, std::size_t first, std::size_t last, const float* lanes, float* y);
void lane_situ(ExpertIsa isa, const float* gate, const float* up, float* out, std::size_t n);

} // namespace rdna4::inkling2
