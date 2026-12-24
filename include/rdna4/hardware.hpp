#pragma once
#include <rdna4/cpu.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace rdna4 {
using Bytes = std::uint64_t;
inline constexpr Bytes MiB = 1ull << 20;

enum class CpuIsa : std::uint8_t { Scalar, Avx2, AvxVnni, Avx512 };

struct CoreInfo {
    std::uint16_t group{};
    std::uint8_t efficiency_class{};
    std::uint8_t l3_domain{255}; // 255 means the OS did not report an assignable L3.
    bool smt_sibling{};          // First logical processor of a physical core is false.
    std::uint32_t logical{};    // Group-local processor number.
    std::uint32_t physical{};   // Physical-core index in the OS topology records.
};

struct CpuTopology {
    unsigned logical{}, physical{}, p_cores{}, e_cores{}, l3_domains{};
    std::vector<CoreInfo> cores;
};

struct GpuInfo {
    int hip_ordinal{-1};
    std::string name, arch, pci_bus;
    Bytes vram_total{}, vram_free{}, wddm_budget{}, wddm_usage{};
    Bytes wddm_shared_budget{}, wddm_shared_usage{};
    bool drives_display{};

    // Query failures are distinguishable from a real zero budget.
    bool wddm_known{}, wddm_shared_known{}, display_known{};
    std::uint64_t driver_version{}; // DXGI user-mode driver version, zero if unavailable.
};

struct HardwareProfile {
    CpuCaps cpu;
    unsigned threads{};
    Bytes total_ram{}, available_ram{};
    CpuTopology topo;
    Bytes available_commit{}, commit_limit{}, installed_ram{};
    std::vector<GpuInfo> gpus;
};

// Net local VRAM for new allocations, with process-local WDDM accounting where available.
constexpr Bytes gpu_budget(const GpuInfo& gpu, Bytes reserve) noexcept {
    auto free = gpu.vram_free < gpu.vram_total ? gpu.vram_free : gpu.vram_total;
    if (gpu.wddm_known) {
        const auto wddm_free = gpu.wddm_budget > gpu.wddm_usage ? gpu.wddm_budget - gpu.wddm_usage : 0;
        if (wddm_free < free) free = wddm_free;
    }
    return free > reserve ? free - reserve : 0;
}

// Safe Windows WDDM GPU-pinned host memory ceiling (hipHostMalloc + hipHostRegister).
// On 32-64 GiB Windows systems WDDM caps non-local shared GPU memory at ~50% of RAM and
// contiguous registration can fail or stall the OS well before 100% of that limit; keeping
// pinned host allocations within this budget leaves cold weights in pageable RAM / mmap +
// small reusable bounce rings.
constexpr Bytes wddm_pin_budget(const HardwareProfile& h, const GpuInfo& gpu, Bytes host_cap = 0) noexcept {
    constexpr Bytes GiB = 1024 * MiB;
    const Bytes effective_total = host_cap && host_cap < h.total_ram ? host_cap : h.total_ram;
    const Bytes effective_avail = host_cap && host_cap < h.available_ram ? host_cap : h.available_ram;
    if (!effective_total || !effective_avail) return 0;
    Bytes shared_free = effective_total / 2;
    if (gpu.wddm_shared_known) {
        const Bytes nl = gpu.wddm_shared_budget > gpu.wddm_shared_usage
            ? gpu.wddm_shared_budget - gpu.wddm_shared_usage : 0;
        if (nl < shared_free) shared_free = nl;
    }
    if (effective_total <= 36 * GiB) {
        const Bytes pct_nl = shared_free / 2;                      // <=50% of WDDM non-local (~6-8 GiB on 32 GiB)
        const Bytes pct_av = (effective_avail * 30) / 100;         // <=30% of available RAM
        const Bytes raw = pct_nl < pct_av ? pct_nl : pct_av;
        const Bytes margin = 1536 * MiB;
        return raw > margin ? raw - margin : 0;
    }
    if (effective_total <= 72 * GiB) {
        const Bytes pct_nl = (shared_free * 60) / 100;             // <=60% of WDDM non-local (~16-18 GiB on 64 GiB)
        const Bytes pct_av = (effective_avail * 35) / 100;         // <=35% of available RAM
        const Bytes raw = pct_nl < pct_av ? pct_nl : pct_av;
        const Bytes margin = 2 * GiB;
        return raw > margin ? raw - margin : 0;
    }
    // >72 GiB systems: respect DXGI non-local headroom (minus 4 GiB) when known,
    // otherwise leave 6 GiB host headroom so large arenas remain unthrottled.
    if (gpu.wddm_shared_known) {
        const Bytes nl = gpu.wddm_shared_budget > gpu.wddm_shared_usage
            ? gpu.wddm_shared_budget - gpu.wddm_shared_usage : 0;
        const Bytes margin = 4 * GiB;
        return nl > margin ? nl - margin : 0;
    }
    const Bytes margin = 6 * GiB;
    return effective_avail > margin ? effective_avail - margin : 0;
}

struct CpuRate {
    CpuIsa isa{};
    unsigned threads{};
    // Q2_0, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_NL, Q4_K, Q6_K.
    // Zero denotes an unsupported or unmeasured format.
    std::array<float, 8> expert_gbs{};
};

struct GpuRate {
    std::string pci_bus;
    double h2d_gbs{}, d2h_gbs{}, gemv_q4k_gbs{}, gemv_q8_gbs{};
    double copy_gbs{}, gemv_f16_gbs{};
};

struct CalibrationProfile {
    double ram_gbs{};
    std::vector<CpuRate> cpu;
    std::vector<GpuRate> gpu;
    bool quick{};
};

HardwareProfile hardware();
#ifdef _WIN32
// Host-only query for CPU builds and verification. Device discovery is in hardware().
HardwareProfile hardware_windows_host();
namespace detail {
CpuTopology parse_windows_topology(std::span<const std::byte> cores, std::span<const std::byte> caches);
}
#endif
} // namespace rdna4
