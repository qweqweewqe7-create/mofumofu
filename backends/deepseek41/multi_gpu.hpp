#pragma once

#include "model_config.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace dsv41 {

enum class GpuTransfer { Auto, Host, Peer };
// Two-GPU layouts. Expert: GPU 0 runs every dense layer and the head, GPU 1 only holds routed
// experts (an expert lane next to the CPU). Split: each GPU runs a contiguous range of layers.
enum class DualMode { Auto, Expert, Split };
inline constexpr std::array<int, 4> kSupportedSplits{20, 24, 26, 28};
inline constexpr size_t kBoundaryBufferBytes = 96 * 1024;
inline constexpr size_t kMiB = 1024 * 1024;
// Default reserve of the second GPU (typically the display card) in dual mode.
inline constexpr size_t kSecondGpuReserveMb = 3072;

struct GpuOptions {
    int gpu_id = 0;
    size_t vram_reserve_mb = 1024;
    std::vector<int> gpu_ids;
    std::vector<size_t> gpu_reserve_mb;
    int split_layer = 0; // auto
    bool split_requested = false; // --split-layer given (selects split mode unless --dual-mode says otherwise)
    DualMode dual_mode = DualMode::Auto;
    GpuTransfer gpu_transfer = GpuTransfer::Host;

    bool validate_gpu_options(std::string* err) const;
    size_t reserve_bytes(size_t stage) const;
    // Expert for two GPUs unless --split-layer or --dual-mode split was given; Auto for one GPU.
    DualMode resolved_dual_mode() const;
};

class GpuCli {
public:
    static bool handles(std::string_view option);
    bool parse(std::string_view option, std::string_view value, GpuOptions& opts, std::string* err);

private:
    bool legacy_device_ = false;
    bool device_list_ = false;
};

struct SplitPlan {
    int kv_source = -1;
    int kv_ratio = 0;
    bool topk = false;
    bool candidates = false;
};

SplitPlan plan_split(const DeepSeekV41Config& cfg, int split);

struct BoundaryPlan {
    enum Field { Hidden, Pre, Ckv, Ik, Topk, Candidates, Count };
    struct Slice {
        size_t offset = 0;
        size_t bytes = 0;
    };

    std::array<Slice, Count> slices{};
    int kv_row = -1;
    int topk_count = 0;
    int candidate_count = 0;
    size_t bytes = 0;
};

BoundaryPlan plan_boundary(const DeepSeekV41Config& cfg, const SplitPlan& split, int pos,
                           int topk_count, int candidate_count);

} // namespace dsv41
