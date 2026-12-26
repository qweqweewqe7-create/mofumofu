#pragma once

#include <rdna4/engine.hpp>
#include <rdna4/plan.hpp>
#include <cstdint>
#include <memory>
#include <vector>
#include <rdna4/runtime/expert_scheduler.hpp>

namespace rdna4 {

struct NemoChonkOptions {
    InferenceOptions inference;
    int32_t gpu_primary = 0;
    int32_t gpu_secondary = -1; // optional second GPU for hot MXFP4 expert tier
    Bytes vram_reserve_primary = 512 * MiB;
    Bytes vram_reserve_secondary = 3072 * MiB;
    Bytes expert_cache_primary = 0;   // 0 = auto-fill remaining budget
    Bytes expert_cache_secondary = 0; // 0 = auto-fill remaining budget
    Bytes expert_pin = 0;             // pinned RAM for copies of experts, 0 = none
    runtime::HeterogeneousLayerCost expert_cost; // seed estimates, override from calibration
    uint32_t max_batch = 1024;
    uint32_t cpu_threads = 16;
    std::vector<uint32_t> cpu_set; // physical-first CCD-interleaved (group<<16)|logical CPUs
};

std::unique_ptr<ModelBackend> nemochonk_backend(NemoChonkOptions options);

} // namespace rdna4
