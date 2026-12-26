#include "backend.hpp"

#include <stdexcept>

namespace rdna4 {

Inkling2Options inkling2_options(InferenceOptions inference, const PlacementPlan& placement) {
    const auto* plan = std::get_if<Inkling2Plan>(&placement.backend);
    if (!plan || !placement.runnable || plan->ranks.empty()) throw std::invalid_argument("no runnable placement plan for Inkling-2-Mini");
    inference.primary = plan->ranks.front().gpu;
    inference.secondary = plan->ranks.size() > 1 ? plan->ranks[1].gpu : -1;
    inference.context = plan->max_ctx;
    inference.batch = plan->max_batch;
    return {inference, *plan, placement.cpu};
}

#ifndef MOFU_INKLING2_HIP
std::unique_ptr<ModelBackend> inkling2_backend(Inkling2Options) {
    throw std::runtime_error("this build has no GPU kernels for Inkling-2-Mini (RDNA4_HIP=OFF); --plan-only shows its placement");
}
#endif

} // namespace rdna4
