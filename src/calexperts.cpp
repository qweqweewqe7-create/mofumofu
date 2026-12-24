// Rates of the CPU expert kernels.
#include "calibration.hpp"
#include "calpool.hpp"

#include "../backends/deepseek41/cpu_experts_isa.hpp"

#include <cmath>
#include <cstdint>

namespace rdna4 {
CalibrationProfile benchmark_cpu_v3(unsigned max_threads, bool quick) {
    using namespace calibration;
    const auto base = benchmark_cpu(max_threads, quick);
    CalibrationProfile result{};
    result.quick = quick;
    result.ram_gbs = base.ram_gbs;
    const auto& kernels = dsv41::select_cpu_expert_kernels(dsv41::CpuExpertIsa::Auto);
    CpuRate rate{};
    rate.isa = kernels.isa == dsv41::CpuExpertIsa::Avx512  ? CpuIsa::Avx512
               : kernels.isa == dsv41::CpuExpertIsa::AvxVnni ? CpuIsa::AvxVnni
               : kernels.isa == dsv41::CpuExpertIsa::Avx2    ? CpuIsa::Avx2
                                                             : CpuIsa::Scalar;
    rate.threads = base.threads;
    if (quick) {
        result.cpu.push_back(rate);
        return result;
    }
    Pool pool;
    pool.start(rate.threads);

    // One expert: gate and up take the hidden vector, down the activations. A block has 256 values.
    constexpr std::size_t kHidden = 2560, kFf = 768, kBlock = 256;
    struct Format {
        std::size_t index; // In CpuRate::expert_gbs.
        dsv41::GgmlType type;
        std::size_t block_bytes;
    };
    constexpr Format formats[] = {{1, dsv41::GgmlType::IQ2_XXS, 66}, {2, dsv41::GgmlType::IQ2_XS, 74}, {3, dsv41::GgmlType::IQ3_XXS, 98}};
    std::vector<float> input(kHidden);
    for (std::size_t i = 0; i < kHidden; ++i) input[i] = float(int(i * 37 % 251) - 125) / 512.0f;
    std::vector<dsv41::BlockQ8K> x(kHidden / kBlock);
    kernels.quant_q8k(input.data(), x.data(), kHidden);
    for (const auto& f : formats) {
        if (!kernels.supports(f.type)) continue;
        const std::size_t wide = kHidden / kBlock * f.block_bytes, narrow = kFf / kBlock * f.block_bytes;
        const std::size_t bytes = 2 * kFf * wide + kHidden * narrow;
        const std::size_t experts = std::max<std::size_t>(rate.threads, 64 * MiB / bytes);
        std::vector<std::uint8_t> weights(experts * bytes);
        std::uint32_t state = 0x2545f491u;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            const auto at = i % f.block_bytes; // Each block starts with its FP16 scale: 2^-9.
            weights[i] = at == 0 ? 0 : at == 1 ? 0x18 : std::uint8_t(state >> 24);
        }
        std::vector<float> output(experts * kHidden);
        const Job run = [&](unsigned worker) {
            std::vector<float> gate(kFf), up(kFf);
            std::vector<dsv41::BlockQ8K> middle(kFf / kBlock);
            for (std::size_t e = worker; e < experts; e += rate.threads) {
                const auto* w = weights.data() + e * bytes;
                kernels.gemv_rows(f.type, w, wide, x.data(), gate.data(), int(kFf), kHidden);
                kernels.gemv_rows(f.type, w + kFf * wide, wide, x.data(), up.data(), int(kFf), kHidden);
                for (std::size_t i = 0; i < kFf; ++i) gate[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
                kernels.quant_q8k(gate.data(), middle.data(), kFf);
                kernels.gemv_rows(f.type, w + 2 * kFf * wide, narrow, middle.data(), output.data() + e * kHidden, int(kHidden), kFf);
            }
        };
        const double seconds = median_seconds(pool, run);
        if (!std::all_of(output.begin(), output.end(), [](float v) { return std::isfinite(v); }) ||
            std::all_of(output.begin(), output.end(), [](float v) { return v == 0; }))
            throw std::runtime_error("the CPU expert probe produced invalid output");
        rate.expert_gbs[f.index] = float(double(weights.size()) / seconds / 1e9);
    }
    result.cpu.push_back(rate);
    return result;
}
} // namespace rdna4
