#pragma once
// Dense matrices in the blocks of the GGUF file: DenseKind::Blocks, with the qx::ExpertFormat in DenseView::format. They take the
// VRAM and the memory bandwidth of the file, where BF16 and Q8 matrices would take more.
#include "kernels.hpp"

#include <cstdint>

namespace nc {
inline constexpr int kDenseBlocksMaxK = 4096;
// The format of such a matrix (DenseView::format). keeps_blocks() says which ones there are.
std::uint32_t dense_block_format(std::uint32_t ggml_type);
// y [M][N] = x [M][K] * w, plus y with `add`. clamp > 0: through the clamped, squared ReLU. Up to kVerifyMax rows each get the bits
// that they get alone.
void launch_dense_blocks(hipStream_t, DenseView w, const float* x, float* y, int M, bool add, float clamp);
// All of them with the same x, for M <= kVerifyMax: Blocks and BF16.
void launch_dense_blocks_multi(hipStream_t, Multi, const float* x, int M);
} // namespace nc
