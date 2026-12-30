#pragma once
// Muse-Glimmer FITQ checkpoints and FITQ DFlash-2 drafters: configuration, tensor map and memory ledger. CPU only.
//
// Conventions the engine has to follow, on top of the FITQ format itself:
//   - Packed matrices keep the HF row order. Q and K rows of a head are in rotate_half order: after the output rotation,
//     interleave dst[2j] = src[j], dst[2j + 1] = src[64 + j] for the NORM RoPE kernels, or rotate halves instead. V and
//     the attention gate are not permuted.
//   - The four norms of a layer are stored minus 1: weight = 1 + BF16 value. The final norm is stored as
//     is. The GGUF release is no bit reference for either: it comes from slightly different base weights.
//   - Q and K norms have no tensor: constant 3.87 (qk_scale_factor) and 1, shared by the layers.
//   - The embedding is exact BF16 and stays in host memory, as do the selector codebooks of the drafter.
#include <rdna4/engine.hpp>
#include <rdna4/fitq_format.hpp>

#include <algorithm>

#include "config.hpp"
#include "dflash.hpp"

namespace mg {

// VRAM and host bytes by class. Every device part is counted aligned to 256 bytes, norms and other exact vectors as FP32,
// each input sign vector once.
struct FitqBytes {
    rdna4::Bytes streams = 0, plain8 = 0, scales = 0, exact = 0, out_signs = 0, in_signs = 0, constants = 0;
    rdna4::Bytes host = 0;
    rdna4::Bytes gpu() const { return streams + plain8 + scales + exact + out_signs + in_signs + constants; }
};

// The session of a FITQ target runs prefill chunks of at most this many rows inside fixed slabs, so its scratch does not
// depend on the context: target graph, shared activation buffers, spare and, with a drafter, its ring and buffers.
inline constexpr unsigned kFitqMaxBatch = 256;
inline constexpr rdna4::Bytes kFitqTargetSlab = 128 * rdna4::MiB, kFitqActivationSlab = 64 * rdna4::MiB,
                              kFitqSpareSlab = 64 * rdna4::MiB, kFitqDraftSlab = 128 * rdna4::MiB;
inline constexpr rdna4::Bytes fitq_scratch_bytes(bool drafter) {
    return kFitqTargetSlab + kFitqActivationSlab + kFitqSpareSlab + (drafter ? kFitqDraftSlab : 0);
}

// Reads the configuration in the header and checks every tensor the graph needs. Throws std::runtime_error.
MuseConfig fitq_config(const rdna4::fitq::File&);
// Weights of one rank. A partial shard takes Q, gate, FFN and head rows and FFN down columns. O projection, K, V, norms
// and input signs are replicated: the input rotation of O spans all heads. Throws std::invalid_argument when the shard
// cuts a rotation block.
FitqBytes fitq_target_bytes(const rdna4::fitq::File&, const MuseConfig&, const MuseRankShard&);

// The configuration in the terms of the GGUF drafter (target_layers name layer inputs, one above the HF tap IDs).
dfl::DflashConfig fitq_drafter_config(const rdna4::fitq::File&);
FitqBytes fitq_drafter_bytes(const rdna4::fitq::File&, const dfl::DflashConfig&);
// Throws std::runtime_error when the drafter was made for another model.
void fitq_check_pair(const rdna4::fitq::File& target, const rdna4::fitq::File& drafter);

// Why the kernels cannot run a file, or empty. They read the codes t2, t4, t5 and t6.
std::string fitq_unreadable(const rdna4::fitq::File&);

// What inspect() returns for a FITQ file.
rdna4::WeightIndex fitq_index(const std::filesystem::path&);

} // namespace mg
