#pragma once

#include <rdna4/engine.hpp>
#include <rdna4/plan.hpp>
#include <memory>

namespace rdna4 {

struct MuseGlimmerOptions {
    InferenceOptions inference;
    int32_t dev_small = -1;
    int32_t dev_large = 0;
    bool tp2 = false;
    double ratio_small = 1.0 / 3.0;
    Bytes vram_reserve_large = 256 * MiB;
    Bytes vram_reserve_small = 3072 * MiB;
    uint32_t max_batch = 512; // single-GPU 512 needs MOFU_MUSE_FUSED_FFN (default on); unfused caps at 256
};

std::unique_ptr<ModelBackend> muse_glimmer_backend(MuseGlimmerOptions options);
std::unique_ptr<ModelBackend> muse_fitq_backend(MuseGlimmerOptions options);

} // namespace rdna4
