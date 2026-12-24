#pragma once
// Shared v0.4 runtime contracts for mofu_engine:
//   - Load-time kernel capability selection (KernelKey / AccuracyClass)
//   - Unified 5-tier MoE & WDDM residency (Tier / ExpertLocation / ExpertOps)
//   - Unified HIP Graph & Persistent TP2 execution segments (SegmentKind / GraphKey / StepArgs)
//
// Pure C++20 header (HIP-free) so planners, backends, descriptors, and CPU tests share one ABI.

#include <rdna4/kernels/quant.hpp>
#include <cstddef>
#include <cstdint>

namespace rdna4::runtime {

enum class Arch : std::uint8_t { Unknown = 0, Gfx1200, Gfx1201 };

enum class OpKind : std::uint8_t {
    Gemv = 0,
    Gemm,
    FusedQkv,
    FusedGateUp,
    GroupedExpert,
    Attention,
    AllReduce,
};

enum class ActivationType : std::uint8_t { Fp32 = 0, Fp16, Bf16, Q8_1, Q8_K, Fp8 };

enum class AccuracyClass : std::uint8_t {
    Exact = 0,  // Bitwise/reference-exact kernel path
    Fast,       // Verified fast path (KGroup mode 30, HC_Q8, FP8 WMMA)
};

enum class CaptureSafety : std::uint8_t {
    GraphSafe = 0,    // Safe to capture inside hipStreamBeginCapture
    HostSyncRequired, // Requires host/CPU synchronization boundary
};

struct KernelKey {
    Arch arch{Arch::Gfx1201};
    OpKind op{OpKind::Gemv};
    kernels::QType weight{kernels::QType::Q4_K};
    ActivationType activation{ActivationType::Q8_1};
    std::uint16_t batch_bucket{1};
    AccuracyClass accuracy{AccuracyClass::Fast};
};

// 5-tier heterogeneous expert residency (VRAM -> Peer VRAM -> WDDM Pinned -> Pageable -> mmap).
enum class Tier : std::uint8_t {
    LocalVram = 0,
    PeerVram,
    PinnedHost,
    PageableHost,
    MappedFile,
};

struct ExpertLocation {
    Tier tier{Tier::MappedFile};
    std::uint8_t device{0};
    std::uint16_t flags{0};
    std::uint32_t slot{0};
    std::uint32_t generation{0};
    std::uint64_t bytes{0};
};

// Model-agnostic expert layout & dispatch contract.
struct ExpertLayout {
    std::uint32_t layers{0};
    std::uint32_t experts_per_layer{0};
    std::uint32_t active_per_token{0};
    std::uint64_t bytes_per_expert{0};
};

// Execution segment kinds compiled once at model load time.
enum class SegmentKind : std::uint8_t {
    StaticGpuGraph = 0,
    DynamicExperts,
    Collective,
};

struct GraphKey {
    std::uint16_t batch_bucket{1};
    std::uint16_t swa_splits{1};
    std::uint16_t global_splits{1};
    std::uint16_t verify_width{1};
    std::uint8_t rank{0};
    std::uint8_t output_mode{0};
    std::uint32_t layout_generation{0};

    constexpr bool operator==(const GraphKey&) const noexcept = default;
};

// Fixed-address device/mapped arguments updated per step without recapturing HIP Graphs.
struct StepArgs {
    std::int32_t token{0};
    std::int32_t position{0};
    std::int32_t kv_max_pos{0};
    std::int32_t signal_epoch{0};
    std::int32_t ring_slot{0};
    std::int32_t reserved{0};
};

// Layer critical-path latency estimator for heterogeneous GPU0 / GPU1 / CPU / DMA scheduling.
struct LayerCostModel {
    double gpu0_us{0.0};
    double gpu1_us{0.0};
    double cpu_us{0.0};
    double dma_us{0.0};
    double join_us{0.0};

    constexpr double critical_path_us() const noexcept {
        double m = gpu0_us > gpu1_us ? gpu0_us : gpu1_us;
        if (cpu_us > m) m = cpu_us;
        if (dma_us > m) m = dma_us;
        return m + join_us;
    }
};

} // namespace rdna4::runtime
