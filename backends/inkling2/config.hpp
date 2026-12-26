#pragma once
// Inkling-2-Mini (GGUF architecture inkling2_loop): hyperparameters and the tensor manifest. Host only.
#include <rdna4/engine.hpp>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace rdna4::inkling2 {

enum GgmlType : std::uint32_t { kF32 = 0, kQ8_0 = 8, kBF16 = 30, kNVFP4 = 40 };

// The defaults are the released model. Only tests with synthetic weights use other shapes.
struct Inkling2Config {
    std::uint32_t layers = 24, hidden = 2304;
    std::uint32_t heads = 24, kv_heads = 8, head_dim = 128;
    std::uint32_t experts = 128, active = 8, expert_ff = 1152;
    // Token IDs are [0, vocab_size). The embedding and output matrices have padded_vocab rows; the rows past vocab_size
    // are never a token, so a head computes vocab_size rows and leaves the rest out.
    std::uint32_t vocab_size = 200058, padded_vocab = 201024;
    std::uint32_t loop_start = 6, loop_end = 18, loop_count = 3, gate_rank = 64;
    std::uint32_t block_size = 6;  // Layers per block of the depth residuals.
    std::uint32_t window = 1024;   // Cells a sliding-window layer sees, its own included.
    std::uint32_t conv_taps = 4;
    std::uint32_t rel_dim = 16, rel_extent = 1024;
    std::uint32_t full_period = 6; // Layers period-1, 2*period-1, ... see the whole context.
    std::uint32_t context_length = 1048576;
    std::uint32_t log_scale_floor = 8192;
    float rms_eps = 1e-6f, log_scale_alpha = 0.1f;
    float qk_clip = 22.627416610717773f, rel_clip = 8.0f;
    float expert_scale = 8.0f, situ_beta = 4.0f, situ_linear_beta = 25.0f;
    float logit_cap = 30.0f;

    constexpr bool full(std::uint32_t physical) const { return physical % full_period == full_period - 1; }
    constexpr bool looped(std::uint32_t physical) const { return physical >= loop_start && physical < loop_end; }
    constexpr std::uint32_t core_layers() const { return loop_end - loop_start; }
    constexpr std::uint32_t passes(std::uint32_t physical) const { return looped(physical) ? loop_count : 1; }
    constexpr std::uint32_t slots() const { return layers + (loop_count - 1) * core_layers(); }
    constexpr std::uint32_t padded_rows() const { return padded_vocab - vocab_size; }
};

// Reads and checks the metadata. Kernels are written for this shape, so another one is refused (std::invalid_argument).
Inkling2Config parse_config(const WeightIndex& index);

struct TensorSpec {
    std::string name;
    std::uint32_t type{};
    std::vector<Bytes> dimensions;
    std::int32_t layer = -1; // Physical layer, -1 for the global tensors.
};
// Layers 0..19 hold NVFP4 experts with a scale per expert, layers 20..23 Q8_0 experts without one.
inline constexpr std::uint32_t kNvfp4Layers = 20;
std::vector<TensorSpec> manifest(const Inkling2Config& config);

// Sizes by where the bytes live at run time.
struct Inkling2Weights {
    Bytes embedding{};                  // Looked up in host RAM, one row per token.
    Bytes head{};                       // Output matrix, norm and depth query.
    Bytes input_norm{};
    std::array<Bytes, 24> fixed{};      // Everything of a layer except its expert matrices, side scales included.
    std::array<Bytes, 24> per_expert{}; // One gate/up + down pair.
    Bytes total{};
};
// Compares every tensor with the manifest: names, types, shapes, sizes. Throws std::invalid_argument on the first difference.
Inkling2Weights validate_manifest(const WeightIndex& index, const Inkling2Config& config);

} // namespace rdna4::inkling2
