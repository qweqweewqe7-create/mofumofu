#pragma once

#include <rdna4/engine.hpp>
#include <rdna4/plan.hpp>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <span>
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

// Multi-row verification of a NemoChonk-95B session; dynamic_cast its Session to reach it. Every row runs with decode numerics:
// under the same expert placement, row r is bit for bit what the r-th of the matching sequential decodes gives. The rows of a
// verification reach the expert mover only once committed.
class NemoChonkVerify {
public:
    virtual ~NemoChonkVerify() = default;
    // Widest verification, anchor included: MOFU_NEMO_VERIFY_MAX at load (1..8), else min(8, block) with a DFlash-2 drafter,
    // else 2 with the native MTP draft, else 1.
    virtual unsigned verify_capacity() const = 0;
    // Runs rows = [anchor, drafts...] (2 <= rows <= verify_capacity()) at the session position without committing them:
    // preds[r] is row r's argmax and logits (rows * vocab floats, or empty) the scores. commit_verified must follow; a throw
    // leaves the session needing reset().
    virtual void verify_rows(std::span<const std::int32_t> rows, std::span<std::int32_t> preds, std::span<float> logits) = 0;
    // Commits the first keep rows (1 <= keep <= rows) of the pending verification, restoring the state after row keep - 1.
    virtual void commit_verified(unsigned keep) = 0;
    // Runs tokens that follow the committed ones with the same numerics and commits them, without touching placement, the move
    // budget or timing: rebuilds the state past an older checkpoint as the original decodes left it.
    virtual void replay(std::span<const std::int32_t> tokens) = 0;
    // Whether an external DFlash-2 drafter is loaded (--draft with its folder).
    virtual bool has_dflash() const { return false; }
    // One DFlash-2 draft from the committed context, anchor = the next input at the session position: tokens[i] is the
    // drafter's pick for position + 1 + i and probs[i] its selector confidence (0 when its scores were not finite). Fills
    // min(tokens.size(), block - 1) entries; commits nothing.
    virtual void draft_block(std::int32_t anchor, std::span<std::int32_t> tokens, std::span<float> probs) {
        (void)anchor; (void)tokens; (void)probs;
        throw std::logic_error("NemoChonk session has no DFlash-2 drafter");
    }
};

} // namespace rdna4
