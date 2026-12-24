#pragma once

#include <rdna4/engine.hpp>
#include <rdna4/plan.hpp>
#include <memory>

namespace rdna4 {

// Generic dense decoder (llama / qwen2 / qwen3 / mistral GGUF). rank 0 = dev_small, rank 1 = dev_large in TP2.
struct GenericDenseOptions {
    InferenceOptions inference;
    int dev_small = -1, dev_large = 0;
    bool tp2 = false, host_embd = false;
    double ratio_small = 1.0 / 3.0;
    Bytes vram_reserve_large = 256 * MiB, vram_reserve_small = 3072 * MiB;
    unsigned max_batch = 512;
};

std::unique_ptr<ModelBackend> generic_dense_backend(GenericDenseOptions options);

} // namespace rdna4
