#pragma once
// Routed experts in the blocks of the GGUF file, for files whose experts are not all MXFP4. GPU 0 runs every one of them: from
// its slot, or from a place it was copied to for one layer.
#include "../gemma4/kernels_fast.hpp"
#include "../qwen4exp/kernels.hpp"
#include "kernels.hpp"

namespace nc {
// The experts of a layer: records [up | down].
struct BlockRecord {
    qx::ExpertFormat up{}, down{};
    std::size_t up_bytes = 0, down_at = 0, down_bytes = 0;
    std::size_t bytes() const { return (down_at + down_bytes + 255) & ~std::size_t(255); }
};
// Routes first .. first + count - 1 use the expert at `record`, at most one a token. from: pinned RAM it is copied from first.
// Groups without routes are skipped, copies without a `from` too.
struct BlockGroup {
    std::uint64_t record, from;
    std::int32_t first, count;
};
struct BlockRoute {
    std::int32_t token;
    float weight;
    std::int32_t partial, unused; // The partial it writes.
};
// One layer of a step of up to kVerifyMax tokens.
struct BlockStep {
    BlockGroup groups[kVerifyRoutesMax];
    BlockRoute routes[kVerifyRoutesMax];
};
// What the GPU needs to write the BlockStep of a layer itself.
struct BlockTable {
    const std::uint64_t* records; // [experts] Where they are. Bit 0: in pinned RAM. Mapped memory.
    std::uint8_t* places;         // Room for copies of `n_places` experts, `stride` bytes each. Others are read where they are.
    std::size_t stride;
    std::int32_t n_places;
    std::int32_t* host_ids;       // [routes] Copy of the ids for the host. Mapped memory.
    volatile std::int32_t* flag;  // Set to seq (from step->ready_base on, with a step) once that is written. May be null.
    std::int32_t seq;
    const DecodeStepArgs* step;
};
// ids, weights [n], `each` a token. Route i writes partial i. There are up to n groups, the rest has no routes.
void launch_block_resolve(hipStream_t, const BlockTable&, const std::int32_t* ids, const float* weights, int n, int each, BlockStep* out);
void launch_block_copy(hipStream_t, const BlockGroup* groups, int count, std::size_t bytes);
// x [tokens][latent / 32], h [routes][ff / 32], partial [routes][latent] = weight * down(act(up(x))). The partial of a route does
// not depend on the other routes.
void launch_block_step(hipStream_t, const BlockRecord&, const BlockGroup* groups, int count, const BlockRoute* routes,
                       const g4::block_q8_1* x, g4::block_q8_1* h, float* partial, int latent, int ff, float clamp);
// The same for tiles of up to kBlockTile routes of one slot, with FP16 rows x [tokens][latent] and h [routes][ff].
inline constexpr int kBlockTile = 64;
void launch_block_tiles(hipStream_t, const BlockRecord&, const std::uint8_t* base, std::size_t stride, const ExpertBucketTile* tiles, int count,
                        const std::int32_t* tokens, const float* weights, const std::uint16_t* x, std::uint16_t* h, float* partial,
                        int latent, int ff, float clamp);
} // namespace nc
