#pragma once
#include <rdna4/engine.hpp>

namespace qx {
struct BackendOptions {
    rdna4::InferenceOptions inference;
    rdna4::Bytes vram_reserve = 1024 * rdna4::MiB;
    rdna4::Bytes second_reserve = 3072 * rdna4::MiB; // VRAM to leave free on inference.secondary.
    rdna4::Bytes expert_ram = 0;   // Pinned host memory for experts, 0: all of them.
    rdna4::Bytes expert_loose = 0; // Ordinary memory for those without room there and in VRAM.
    bool kv_q8 = false; // Keys and values in Q8_0 instead of FP16.
    bool draft = true; // Propose tokens with the draft layer if the file has one.
    std::filesystem::path drafter; // DFlash-2 drafter (GGUF) to use instead.
};
std::unique_ptr<rdna4::ModelBackend> make_backend(BackendOptions);
} // namespace qx
