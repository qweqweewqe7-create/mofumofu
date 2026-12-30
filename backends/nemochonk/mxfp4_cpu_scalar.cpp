#include "mxfp4_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace nc {

void quantize_f32_to_q8_32(const float * src, Q8Block32 * dst, int32_t n) {
    const int32_t nb = n / QK_MXFP4;
    for (int32_t b = 0; b < nb; ++b) {
        const float * x = src + b * QK_MXFP4;
        float amax = 0.0f;
        for (int i = 0; i < QK_MXFP4; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        dst[b].d = d;
        int32_t sum = 0;
        for (int i = 0; i < QK_MXFP4; ++i) {
            const int32_t q = std::clamp(static_cast<int32_t>(std::lround(x[i] * id)), -127, 127);
            dst[b].qs[i] = static_cast<int8_t>(q);
            sum += q;
        }
        dst[b].sum_q = sum;
    }
}

void gemv_mxfp4_f32_ref(const block_mxfp4 * W, const float * x, float * y, int32_t rows, int32_t cols) {
    const int32_t nb = cols / QK_MXFP4;
    for (int32_t r = 0; r < rows; ++r) {
        const block_mxfp4 * row = W + static_cast<size_t>(r) * nb;
        double acc = 0.0;
        for (int32_t b = 0; b < nb; ++b) {
            const float d = e8m0_to_fp32_half(row[b].e);
            const float * xb = x + b * QK_MXFP4;
            float bsum = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = row[b].qs[j];
                bsum += static_cast<float>(kvalues_mxfp4[byte & 0x0Fu]) * xb[j];
                bsum += static_cast<float>(kvalues_mxfp4[byte >> 4]) * xb[j + 16];
            }
            acc += static_cast<double>(bsum * d);
        }
        y[r] = static_cast<float>(acc);
    }
}

namespace {

static float dot_row_scalar(const block_mxfp4 * row, const Q8Block32 * x_q8, int32_t nb) {
    float acc = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const float d = e8m0_to_fp32_half(row[b].e) * x_q8[b].d;
        int32_t isum = 0;
        const uint8_t * qs = row[b].qs;
        const int8_t * xq = x_q8[b].qs;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            isum += static_cast<int32_t>(kvalues_mxfp4[byte & 0x0Fu]) * static_cast<int32_t>(xq[j]);
            isum += static_cast<int32_t>(kvalues_mxfp4[byte >> 4]) * static_cast<int32_t>(xq[j + 16]);
        }
        acc += d * static_cast<float>(isum);
    }
    return acc;
}

static void gemv_scalar(const block_mxfp4 * W, const Q8Block32 * x_q8, float * y, int32_t rows, int32_t cols) {
    const int32_t nb = cols / QK_MXFP4;
    for (int32_t r = 0; r < rows; ++r) {
        y[r] = dot_row_scalar(W + static_cast<size_t>(r) * nb, x_q8, nb);
    }
}

static void gemv_add_scalar(const block_mxfp4 * W, const Q8Block32 * x_q8, float * y, int32_t rows, int32_t cols, float scale) {
    const int32_t nb = cols / QK_MXFP4;
    for (int32_t r = 0; r < rows; ++r) {
        y[r] += scale * dot_row_scalar(W + static_cast<size_t>(r) * nb, x_q8, nb);
    }
}

static void gemm_nt_scalar(const block_mxfp4* W, const Q8Block32* const* x, float* const* y,
                           int32_t nt, int32_t rows, int32_t cols) {
    for (int32_t t = 0; t < nt; ++t) gemv_scalar(W, x[t], y[t], rows, cols);
}

// The nibbles of a block are decoded once for all tokens. Each token keeps dot_row_scalar's integer sum and expression.
static void gemvn_scalar(const block_mxfp4* W, const Q8Block32* const* x, float* const* y,
                         int32_t nt, int32_t rows, int32_t cols) {
    if (nt < 1 || nt > kGemvnMax) std::abort();
    const int32_t nb = cols / QK_MXFP4;
    for (int32_t r = 0; r < rows; ++r) {
        const block_mxfp4* row = W + static_cast<size_t>(r) * nb;
        float acc[kGemvnMax] = {};
        for (int32_t b = 0; b < nb; ++b) {
            int32_t w[QK_MXFP4];
            for (int j = 0; j < 16; ++j) {
                w[j] = kvalues_mxfp4[row[b].qs[j] & 0x0Fu];
                w[j + 16] = kvalues_mxfp4[row[b].qs[j] >> 4];
            }
            const float scale = e8m0_to_fp32_half(row[b].e);
            for (int32_t t = 0; t < nt; ++t) {
                const Q8Block32& q = x[t][b];
                int32_t isum = 0;
                for (int j = 0; j < 16; ++j) {
                    isum += w[j] * static_cast<int32_t>(q.qs[j]);
                    isum += w[j + 16] * static_cast<int32_t>(q.qs[j + 16]);
                }
                const float d = scale * q.d;
                acc[t] += d * static_cast<float>(isum);
            }
        }
        for (int32_t t = 0; t < nt; ++t) y[t][r] = acc[t];
    }
}

#if defined(__x86_64__) || defined(_M_X64)
static void cpuid_ex(int leaf, int subleaf, int out[4]) {
#ifdef _MSC_VER
    __cpuidex(out, leaf, subleaf);
#else
    __cpuid_count(leaf, subleaf, out[0], out[1], out[2], out[3]);
#endif
}

static uint64_t xgetbv0() {
#ifdef _MSC_VER
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}
#endif

} // namespace

const Mxfp4CpuOps & mxfp4_ops_scalar() {
    static const Mxfp4CpuOps ops{CpuMxfp4Isa::Scalar, "scalar", &gemv_scalar, &gemv_add_scalar, &gemm_nt_scalar, nullptr,
                                 &gemvn_scalar};
    return ops;
}

CpuMxfp4Isa detect_mxfp4_cpu_isa() {
#if defined(__x86_64__) || defined(_M_X64)
    int info[4]{};
    cpuid_ex(0, 0, info);
    const int max_leaf = info[0];
    if (max_leaf < 7) return CpuMxfp4Isa::Scalar;

    int l1[4]{};
    cpuid_ex(1, 0, l1);
    const bool osxsave = (l1[2] & (1 << 27)) != 0;
    const bool avx = (l1[2] & (1 << 28)) != 0;
    const bool fma = (l1[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) return CpuMxfp4Isa::Scalar;

    const uint64_t xcr0 = xgetbv0();
    const bool ymm_ok = (xcr0 & 0x6ull) == 0x6ull;
    const bool zmm_ok = (xcr0 & 0xE6ull) == 0xE6ull;
    if (!ymm_ok) return CpuMxfp4Isa::Scalar;

    int l7_0[4]{};
    cpuid_ex(7, 0, l7_0);
    const bool avx2 = (l7_0[1] & (1 << 5)) != 0;
    if (!avx2) return CpuMxfp4Isa::Scalar;

    const bool avx512f    = (l7_0[1] & (1 << 16)) != 0;
    const bool avx512bw   = (l7_0[1] & (1 << 30)) != 0;
    const bool avx512vl   = (l7_0[1] & (1u << 31)) != 0;
    const bool avx512vnni = (l7_0[2] & (1 << 11)) != 0;
    if (zmm_ok && avx512f && avx512bw && avx512vl && avx512vnni) {
        return CpuMxfp4Isa::Avx512Vnni;
    }

    int l7_1[4]{};
    cpuid_ex(7, 1, l7_1);
    const bool avx_vnni = (l7_1[0] & (1 << 4)) != 0;
    if (avx_vnni) {
        return CpuMxfp4Isa::AvxVnni;
    }
    return CpuMxfp4Isa::Avx2;
#else
    return CpuMxfp4Isa::Scalar;
#endif
}

const Mxfp4CpuOps & select_mxfp4_cpu_ops(CpuMxfp4Isa max_isa) {
    CpuMxfp4Isa hw = detect_mxfp4_cpu_isa();
    if (const char * force = std::getenv("MOFU_NC_CPU_ISA")) {
        if (std::strcmp(force, "scalar") == 0) hw = CpuMxfp4Isa::Scalar;
        else if (std::strcmp(force, "avx2") == 0 && static_cast<int>(hw) >= static_cast<int>(CpuMxfp4Isa::Avx2))
            hw = CpuMxfp4Isa::Avx2;
    }
    const int eff = std::min(static_cast<int>(hw), static_cast<int>(max_isa));
    if (eff >= static_cast<int>(CpuMxfp4Isa::Avx512Vnni)) return mxfp4_ops_avx512();
    if (eff >= static_cast<int>(CpuMxfp4Isa::Avx2)) return mxfp4_ops_avx2();
    return mxfp4_ops_scalar();
}

void run_expert_mxfp4_cpu(
    const Mxfp4CpuOps & ops,
    const block_mxfp4 * w_up,
    const block_mxfp4 * w_down,
    const Q8Block32 * x_q8,
    float * h_scratch,
    Q8Block32 * h_q8_scratch,
    float * out_accum,
    int32_t latent_dim,
    int32_t ff_dim,
    float weight,
    float relu_clamp) {
    ops.gemv(w_up, x_q8, h_scratch, ff_dim, latent_dim);
    for (int32_t i = 0; i < ff_dim; ++i) {
        h_scratch[i] = relu_clamp_sqr(h_scratch[i], relu_clamp);
    }
    quantize_f32_to_q8_32(h_scratch, h_q8_scratch, ff_dim);
    ops.gemv_add(w_down, h_q8_scratch, out_accum, latent_dim, ff_dim, weight);
}

} // namespace nc
