#pragma once
#include "config.hpp"
#include <rdna4/plan.hpp>

#include <memory>

namespace rdna4 {

struct Inkling2Options {
    InferenceOptions inference;
    Inkling2Plan plan;
    CpuPlan cpu; // For experts that run on the CPU.
};

// The backend options of a runnable plan. Throws std::invalid_argument when the plan belongs to another model.
Inkling2Options inkling2_options(InferenceOptions, const PlacementPlan&);

// Builds without the Inkling kernels define this in backend.cpp, where it throws std::runtime_error with that reason.
// The HIP backend defines MOFU_INKLING2_HIP for the rdna4 library and takes its place.
std::unique_ptr<ModelBackend> inkling2_backend(Inkling2Options options);

} // namespace rdna4
