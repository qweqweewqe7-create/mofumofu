#pragma once
// Routed experts of files that are not Q4_0 throughout, in any format of kernels_blocks. Q4_0 files have the faster kernels of kernels.hpp.
#include "kernels.hpp"

namespace g4moe::gpu {
// Experts of a layer. A record is [gate and up | down], the parts of one in the same slot.
struct BlockExperts {
    std::uint32_t gate_up_type, down_type; // GGML types.
    // All in VRAM: slot s of either part is `stride` bytes behind the one before.
    const std::uint8_t *gate_up, *down;
    std::size_t gate_up_stride, down_stride;
    const int* table; // [expert] -> slot
    // Or with a cache: records with the second part at down_at.
    bool cached;
    rdna4::runtime::ExpertCacheView cache;
    std::size_t down_at;
    std::int32_t* log; // As in CachedMoeStep.
    int layer;
};
std::size_t block_routes_bytes(); // Of `routes`, scratch of a step.
// M <= kMaxDecodeRows. moe [M][E] = sum_k wts[m][k] * down(gelu(gate x_m) * up x_m) of the experts ids[m][k]. A token gets the
// same bits whatever M is.
void launch_block_experts(hipStream_t s, const BlockExperts& e, const int* ids, const float* wts, const block_q8_1* x, void* routes,
                          block_q8_1* act, float* moe, int M);
// launch_moe_gemm with sizes in bytes.
void launch_block_moe_gemm(hipStream_t s, std::uint32_t type, const void* W, const int* table, const int* tiles, const int* n_tiles, int max_tiles,
                           const int* perm, const block_q8_1* X, int x_div, float* Y, const float* row_scale, int N, int K, std::size_t stride,
                           const std::uint64_t* where = nullptr, std::size_t part = 0);
} // namespace g4moe::gpu
