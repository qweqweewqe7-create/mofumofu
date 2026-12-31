// Quantized matrix x a few activation columns for the formats and widths the g4 kernels do not cover.
//
//   y[m][r] = sum_k W[r][k] * x[m][k]
//
// A row is cut into slices of 64 weights and shared by eight lanes, so a wave works on four rows. A lane expands one
// slice to int8 once and multiplies it with every column (rdna4/kernels/slices.hpp).
#include "kernels.hpp"
#include "../gemma4/kernels_blocks.hpp"

#include <rdna4/kernels/slices.hpp>

#include <stdexcept>
#include <string>

namespace gd {
namespace {

using namespace rdna4::kernels::slices;
constexpr int kMaxColumns = 8;

template <typename Format, int M>
__global__ void k_gemv(const uint8_t* __restrict__ w, size_t row_bytes, const g4::block_q8_1* __restrict__ x,
                       float* __restrict__ y, int n, int k, int stride) {
    using S = Slice<Format::kParts>;
    const int lane = threadIdx.x & 7;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    const auto* weights = w + size_t(min(row, n - 1)) * row_bytes; // Spare lanes repeat the last row.
    float sum[M] = {};
    for (int slice = lane; slice < k / kSlice; slice += 8) {
        S s;
        Format::read(weights, slice, s);
        for (int m = 0; m < M; ++m) {
            const auto* column = x + size_t(m) * (k / 32);
            for (int p = 0; p < Format::kParts; ++p) {
                const auto& in = column[Format::block(slice, p)];
                const auto* q = reinterpret_cast<const int*>(in.qs) + Format::word(slice, p);
                int dot = 0;
                for (int i = 0; i < S::kWords; ++i) dot = __builtin_amdgcn_sudot4(true, int(s.q[p][i]), true, q[i], dot, false);
                sum[m] = fmaf(s.scale[p] * in.d, float(dot), sum[m]);
                if constexpr (Format::kOffset) sum[m] = fmaf(s.offset[p], in.s, sum[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int d = 1; d < 8; d *= 2) sum[m] += __shfl_xor(sum[m], d, 32);
        if (lane == m && row < n) y[size_t(m) * stride + row] = sum[m];
    }
}

template <typename Format, int M = 1>
void launch(hipStream_t stream, const void* w, size_t row_bytes, const g4::block_q8_1* x, float* y, int m, int n, int k, int stride) {
    if constexpr (M < kMaxColumns) {
        if (m != M) return launch<Format, M + 1>(stream, w, row_bytes, x, y, m, n, k, stride);
    }
    k_gemv<Format, M><<<dim3((n + 31) / 32), dim3(256), 0, stream>>>(static_cast<const uint8_t*>(w), row_bytes, x, y, n, k, stride);
}

} // namespace

void launch_gemv(hipStream_t stream, QType type, const void* w, const g4::block_q8_1* x, float* y, int32_t m, int32_t n,
                 int32_t k, int32_t stride) {
    if (!stride) stride = n;
    const auto row_bytes = rdna4::kernels::row_bytes(type, k);
    if (!row_bytes || k % kSlice || m < 1 || n < 1)
        throw std::invalid_argument("matrix of " + std::to_string(n) + " x " + std::to_string(k) + " " +
                                    rdna4::kernels::qtype_name(type) + " has no kernel");
    // Keep the original six specializations. Both the target and draft heads use
    // this entry point; split wide verifies without touching output padding.
    if (rdna4::kernels::slices_only(type)) {
        if (stride < n) throw std::invalid_argument("gemv: output stride smaller than row");
        for (int32_t first = 0; first < m;) {
            const int count = stride == n ? min(m - first, g4::kBlockRows) : 1;
            const g4::BlockMatrix part{static_cast<g4::GGMLType>(type), w, n, y + size_t(first) * stride};
            g4::launch_block_rows(stream, &part, 1, x + size_t(first) * (k / 32), count, k);
            first += count;
        }
        return;
    }
    for (int32_t c; m; m -= c, x += size_t(c) * (k / 32), y += size_t(c) * stride) {
        c = min(m, kMaxColumns);
        switch (type) {
        case QType::Q4_0: launch<Q4_0>(stream, w, row_bytes, x, y, c, n, k, stride); break;
        case QType::Q8_0: launch<Q8_0>(stream, w, row_bytes, x, y, c, n, k, stride); break;
        case QType::Q4_K: launch<K45<false>>(stream, w, row_bytes, x, y, c, n, k, stride); break;
        case QType::Q5_K: launch<K45<true>>(stream, w, row_bytes, x, y, c, n, k, stride); break;
        case QType::Q6_K: launch<Q6_K>(stream, w, row_bytes, x, y, c, n, k, stride); break;
        case QType::IQ4_XS: launch<IQ4_XS>(stream, w, row_bytes, x, y, c, n, k, stride); break;
        default: throw std::invalid_argument(std::string("no kernel for ") + rdna4::kernels::qtype_name(type) + " matrices");
        }
    }
    if (const auto e = hipGetLastError(); e != hipSuccess) throw std::runtime_error(std::string("gemv: ") + hipGetErrorString(e));
}

} // namespace gd
