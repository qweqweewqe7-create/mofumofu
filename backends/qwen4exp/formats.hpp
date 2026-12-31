#pragma once
// Weight formats of the experts. Included by the kernel files only.
#include "device.hpp"

#include <rdna4/kernels/slices.hpp>

namespace qx {
template <class F>
__host__ __device__ __forceinline__ void with_format(ExpertFormat f, F&& run) {
    using namespace rdna4::kernels::slices;
    switch (f) {
    case ExpertFormat::Q4_0: return run(Q4_0{});
    case ExpertFormat::Q8_0: return run(Q8_0{});
    case ExpertFormat::Q2_K: return run(Q2_K{});
    case ExpertFormat::Q3_K: return run(Q3_K{});
    case ExpertFormat::Q4_K: return run(K45<false>{});
    case ExpertFormat::Q5_K: return run(K45<true>{});
    case ExpertFormat::Q6_K: return run(Q6_K{});
    case ExpertFormat::IQ4_XS: return run(IQ4_XS{});
    case ExpertFormat::IQ4_NL: return run(IQ4_NL{});
    case ExpertFormat::Q2_0: return run(Q2_0{});
    case ExpertFormat::IQ1_S: return run(IQ1_S{});
    case ExpertFormat::IQ1_M: return run(IQ1_M{});
    case ExpertFormat::IQ2_XXS: return run(IQ2_XXS{});
    case ExpertFormat::IQ2_XS: return run(IQ2_XS{});
    case ExpertFormat::IQ2_S: return run(IQ2_S{});
    case ExpertFormat::IQ3_XXS: return run(IQ3_XXS{});
    case ExpertFormat::IQ3_S: return run(IQ3_S{});
    case ExpertFormat::MXFP4: return run(MXFP4{});
    case ExpertFormat::Q4_1: return run(Q4_1{});
    case ExpertFormat::Q5_0: return run(Q5_0{});
    case ExpertFormat::Q5_1: return run(Q5_1{});
    }
}

namespace {
using namespace rdna4::kernels::slices;
template <typename Format>
__device__ __forceinline__ float slice_dot(const Slice<Format::kParts>& s, int slice, const Act* x) {
    float sum = 0;
    for (int p = 0; p < Format::kParts; ++p) {
        const auto& in = x[Format::block(slice, p)];
        const auto* q = reinterpret_cast<const int*>(in.qs) + Format::word(slice, p);
        int v = 0;
        for (int i = 0; i < Slice<Format::kParts>::kWords; ++i) v = dot4(int(s.q[p][i]), q[i], v);
        sum = fmaf(s.scale[p] * in.d, float(v), sum);
        if constexpr (Format::kOffset && Format::kParts == 2) sum = fmaf(s.offset[p], in.s, sum);
        else if constexpr (Format::kOffset) { // Half a block, whose sum is not stored.
            int ones = 0;
            for (int i = 0; i < Slice<Format::kParts>::kWords; ++i) ones = dot4(int(each_byte(1)), q[i], ones);
            sum = fmaf(s.offset[p] * in.d, float(ones), sum);
        }
    }
    return sum;
}
// Calls run<count>() for a count from 1 to Max, so its loops have a fixed length.
template <int Max, int N = 1, class F>
__device__ __forceinline__ void exactly(int count, F&& run) {
    if (count == N) run.template operator()<N>();
    else if constexpr (N < Max) exactly<Max, N + 1>(count, run);
}
} // namespace
} // namespace qx
