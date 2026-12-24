#pragma once
// Weight formats of the experts. Included by the kernel files only.
#include "kernels.hpp"

#include <rdna4/kernels/slices.hpp>

namespace qx {
// Bytes of 256 weights. Rows of the 32 and 64 wide formats may hold any multiple of 64.
template <typename Format> constexpr int kSuper = 0;
template <> inline constexpr int kSuper<rdna4::kernels::slices::Q4_0> = 144;
template <> inline constexpr int kSuper<rdna4::kernels::slices::Q8_0> = 272;
template <> inline constexpr int kSuper<rdna4::kernels::slices::K45<false>> = 144;
template <> inline constexpr int kSuper<rdna4::kernels::slices::K45<true>> = 176;
template <> inline constexpr int kSuper<rdna4::kernels::slices::Q6_K> = 210;
template <> inline constexpr int kSuper<rdna4::kernels::slices::IQ4_XS> = 136;
template <> inline constexpr int kSuper<rdna4::kernels::slices::IQ4_NL> = 144;
template <> inline constexpr int kSuper<rdna4::kernels::slices::Q2_0> = 72;
template <> inline constexpr int kSuper<rdna4::kernels::slices::IQ2_S> = 82;
template <> inline constexpr int kSuper<rdna4::kernels::slices::IQ3_XXS> = 98;
template <> inline constexpr int kSuper<rdna4::kernels::slices::IQ3_S> = 110;

template <class F>
void with_format(ExpertFormat f, F&& run) {
    using namespace rdna4::kernels::slices;
    switch (f) {
    case ExpertFormat::Q4_0: return run(Q4_0{});
    case ExpertFormat::Q8_0: return run(Q8_0{});
    case ExpertFormat::Q4_K: return run(K45<false>{});
    case ExpertFormat::Q5_K: return run(K45<true>{});
    case ExpertFormat::Q6_K: return run(Q6_K{});
    case ExpertFormat::IQ4_XS: return run(IQ4_XS{});
    case ExpertFormat::IQ4_NL: return run(IQ4_NL{});
    case ExpertFormat::Q2_0: return run(Q2_0{});
    case ExpertFormat::IQ2_S: return run(IQ2_S{});
    case ExpertFormat::IQ3_XXS: return run(IQ3_XXS{});
    case ExpertFormat::IQ3_S: return run(IQ3_S{});
    }
}
} // namespace qx
