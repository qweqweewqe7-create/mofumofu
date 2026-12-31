#include "dense_blocks.hpp"

#include "../qwen4exp/multiply.hpp"

#include <stdexcept>
#include <string>

namespace nc {
namespace {
using namespace qx;

__device__ __forceinline__ float activation(float x, float clamp) {
    if (x <= 0) return 0;
    const float y = clamp * tanhf(x / clamp);
    return y * y;
}
__device__ __forceinline__ float bf16_at(const uint16_t* p, int i) { return __builtin_bit_cast(float, uint32_t(p[i]) << 16); }

constexpr int kLanes = 8, kRows = 256 / kLanes; // Lanes a row, rows a workgroup.
constexpr int kMostCodes = 1024;

// Every workgroup turns x into activation blocks for itself: that is less work than one more launch, and it reads them from the LDS.
template <int M>
__global__ __launch_bounds__(256) void k_dense_blocks(Multi multi, const float* __restrict__ x, bool add, float clamp) {
    __shared__ Act in[M][kDenseBlocksMaxK / 32];
    __shared__ uint32_t codes[kMostCodes];
    int p = 0, begin = 0;
    while (blockIdx.x >= multi.p[p].end4) begin = multi.p[p++].end4;
    const DenseView w = multi.p[p].w;
    float* y = multi.p[p].y;
    const int K = w.K, lane = threadIdx.x % kLanes, row = (blockIdx.x - begin) * kRows + threadIdx.x / kLanes;
    float v[M] = {};
    if (w.kind == DenseKind::BF16) {
        if (row >= w.N) return;
        const auto* from = static_cast<const uint16_t*>(w.data) + size_t(row) * K;
        for (int k = lane * 8; k < K; k += 8 * kLanes)
            for (int m = 0; m < M; ++m)
                for (int i = 0; i < 8; ++i) v[m] = fmaf(bf16_at(from, k + i), x[size_t(m) * K + k + i], v[m]);
    } else {
        for (int m = 0; m < M; ++m)
            for (int b = threadIdx.x >> 5; b < K / 32; b += 8) store_act(x[size_t(m) * K + b * 32 + (threadIdx.x & 31)], in[m][b]);
        with_format(ExpertFormat(w.format), [&]<class Format>(Format) {
            auto& book = reinterpret_cast<Codes<Format>&>(codes);
            if constexpr (Coded<Format>) static_assert(Format::kCodes <= kMostCodes);
            book.load();
            __syncthreads();
            if (row >= w.N) return;
            const auto* from = static_cast<const uint8_t*>(w.data) + size_t(row) * (K / 256) * kSuper<Format>;
            for (int slice = lane; slice < K / kSlice; slice += kLanes) {
                Slice<Format::kParts> s;
                read_slice<Format>(from, slice, s, book);
                for (int m = 0; m < M; ++m) v[m] += slice_dot<Format>(s, slice, in[m]);
            }
        });
        if (row >= w.N) return;
    }
    for (int m = 0; m < M; ++m) {
        for (int d = 1; d < kLanes; d *= 2) v[m] += __shfl_xor(v[m], d, 32);
        if (lane) continue;
        float& to = y[size_t(m) * w.N + row];
        to = clamp > 0 ? activation(v[m], clamp) : add ? to + v[m] : v[m];
    }
}

template <typename Format, bool Add>
__global__ __launch_bounds__(256) void k_dense_block_tiles(DenseView w, const float* __restrict__ x, float* __restrict__ y, int M, float clamp) {
    __shared__ Inputs xs;
    __shared__ Columns ws;
    __shared__ Codes<Format> codes;
    codes.load();
    const int m0 = blockIdx.y * kTileRows, first = blockIdx.x * kColumns, rows = min(kTileRows, M - m0), columns = min(kColumns, w.N - first);
    const auto sum = multiply(BlockRows<Format>{static_cast<const uint8_t*>(w.data), size_t(w.K / 256) * kSuper<Format>, &codes},
                              [&](int m) { return x + size_t(m0 + m) * w.K; }, [&](int c) { return first + c; }, w.K, rows, columns, xs, ws);
    each_sum(sum, [&](int m, int c, float v) {
        if (m >= rows || c >= columns) return;
        float& to = y[size_t(m0 + m) * w.N + first + c];
        to = Add ? to + v : clamp > 0 ? activation(v, clamp) : v;
    });
}

void check(const char* what) {
    if (const auto e = hipGetLastError(); e != hipSuccess) throw std::runtime_error(std::string("nemochonk ") + what + ": " + hipGetErrorString(e));
}
void check_view(const DenseView& w) {
    if (w.kind == DenseKind::Q8 || w.K > kDenseBlocksMaxK || w.K % (w.kind == DenseKind::BF16 ? 64 : 256))
        throw std::invalid_argument("nemochonk: dense blocks");
}
void launch_rows(hipStream_t s, Multi multi, const float* x, int M, bool add, float clamp) {
    unsigned groups = 0;
    for (int p = 0; p < multi.count; ++p) {
        check_view(multi.p[p].w);
        multi.p[p].end4 = groups += unsigned(multi.p[p].w.N + kRows - 1) / kRows;
    }
    const auto run = [&]<int... N>(std::integer_sequence<int, N...>) {
        ((M == N + 1 ? k_dense_blocks<N + 1><<<groups, 256, 0, s>>>(multi, x, add, clamp) : void()), ...);
    };
    if (M < 1 || M > kVerifyMax) throw std::invalid_argument("nemochonk: dense rows");
    run(std::make_integer_sequence<int, kVerifyMax>{});
    check("dense rows");
}
} // namespace

std::uint32_t dense_block_format(std::uint32_t type) {
    ExpertFormat f;
    if (!expert_format(type, f)) throw std::invalid_argument("nemochonk: dense format");
    return std::uint32_t(f);
}
void launch_dense_blocks(hipStream_t s, DenseView w, const float* x, float* y, int M, bool add, float clamp) {
    if (M <= kVerifyMax) {
        Multi one{};
        one.count = 1, one.K = w.K;
        one.p[0] = {w, y, 0, 0};
        return launch_rows(s, one, x, M, add, clamp);
    }
    check_view(w);
    const dim3 grid(groups(w.N, kColumns), groups(M, kTileRows));
    with_format(ExpertFormat(w.format), [&]<class Format>(Format) {
        if (add) k_dense_block_tiles<Format, true><<<grid, 256, 0, s>>>(w, x, y, M, 0.0f);
        else k_dense_block_tiles<Format, false><<<grid, 256, 0, s>>>(w, x, y, M, clamp);
    });
    check("dense tiles");
}
void launch_dense_blocks_multi(hipStream_t s, Multi multi, const float* x, int M) { launch_rows(s, multi, x, M, false, 0.0f); }
} // namespace nc
