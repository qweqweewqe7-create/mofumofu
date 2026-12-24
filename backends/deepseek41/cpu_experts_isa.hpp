#pragma once
// CPU expert kernel tables, one per ISA. Every table computes the same Q8_K integer arithmetic:
//   - quant_q8k: bytes identical on every ISA (same multiply, same round-to-nearest-even, same clamp);
//   - per 256-value superblock the integer sums are identical;
//   - only the order of the float additions differs (relative L2 <= 1e-6 against each other).
// A table's functions may run only when cpu_expert_isa_supported(table.isa) is true: each lives in a
// translation unit compiled for its ISA. select_cpu_expert_kernels() never returns a table the CPU cannot run.
#include "cpu_experts_avx512.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace dsv41 {

// Auto = best supported (AVX-512 > AVX-VNNI > AVX2 > Scalar).
enum class CpuExpertIsa : uint8_t { Auto, Scalar, Avx2, AvxVnni, Avx512 };

struct CpuExpertKernels {
    const char* name;
    CpuExpertIsa isa;
    // n_elems % 256 == 0. dst holds n_elems / 256 superblocks.
    void (*quant_q8k)(const float* src, BlockQ8K* dst, size_t n_elems);
    // Single token: out[r] = row r (w_rows + r * row_bytes) . x, r < n_rows.
    void (*gemv_rows)(GgmlType type, const uint8_t* w_rows, size_t row_bytes, const BlockQ8K* x, float* out,
                      int n_rows, size_t n_elems);
    // One row, n tokens (n <= kMaxPrefillChunk): out[t] = row . inputs[t].
    void (*dot_multi)(GgmlType type, const uint8_t* row, const BlockQ8K* const* inputs, int n, size_t n_elems,
                      float* out);
    // rows <= kPrefillDotRows rows (stride bytes apart) against n tokens (n <= kMaxPrefillChunk) packed
    // block-major (packed[b * n + t]); out[r * n + t].
    void (*dot_prefill)(GgmlType type, const uint8_t* weights, size_t stride, int rows, const BlockQ8K* packed, int n,
                        size_t n_elems, float* out);
    // The six expert formats: IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ2_S, Q2_K.
    bool (*supports)(GgmlType type);
};

// Per-ISA tables. nullptr when the build has no such table. Calling into a table requires
// cpu_expert_isa_supported(table->isa).
const CpuExpertKernels& cpu_expert_kernels_scalar();
const CpuExpertKernels* cpu_expert_kernels_avx2();
const CpuExpertKernels* cpu_expert_kernels_avxvnni();
const CpuExpertKernels* cpu_expert_kernels_avx512();
const CpuExpertKernels* cpu_expert_kernels(CpuExpertIsa isa);

// CPUID + OSXSAVE + XGETBV(XCR0) check of every feature the ISA's translation unit is compiled for.
// Scalar is always true; Auto is true.
bool cpu_expert_isa_supported(CpuExpertIsa isa);
CpuExpertIsa cpu_expert_isa_best();
const char* cpu_expert_isa_name(CpuExpertIsa isa);
// "auto", "scalar", "avx2", "avxvnni" (also "avx-vnni"), "avx512" (also "avx-512"), case-insensitive.
bool parse_cpu_expert_isa(std::string_view text, CpuExpertIsa& out);

// Resolves the table once (CpuExperts::init): MOFU_CPU_ISA, when set, overrides `requested`. A request the
// CPU cannot run falls back to the best supported ISA below it (never above), and `note` says so.
const CpuExpertKernels& select_cpu_expert_kernels(CpuExpertIsa requested, std::string* note = nullptr);

// Test hook (scalar reference): exact integer sums of one weight superblock against one Q8_K superblock.
// out[0] / out[1] are the format's integer terms; the superblock's float contribution is
//   IQ2_XXS, IQ2_XS, IQ2_S: d_w * d_x * 0.125 * out[0]
//   IQ3_XXS:                d_w * d_x * 0.25  * out[0]
//   IQ1_S:                  d_w * d_x * (out[0] + 0.125 * out[1])
//   Q2_K:                   d_w * d_x * out[0] - dmin_w * d_x * out[1]
// Returns false for an unsupported type.
bool q8k_superblock_ints(GgmlType type, const uint8_t* block, const BlockQ8K& x, int32_t out[2]);

// Scalar reference row dot (baseline code, callable from every table): superblock b of the activation is
// x[b * stride]. Types outside the six run the FP32 reference dot on the dequantized activation.
float q8k_reference_dot(GgmlType type, const uint8_t* row, const BlockQ8K* x, size_t stride, size_t n_elems);

} // namespace dsv41
