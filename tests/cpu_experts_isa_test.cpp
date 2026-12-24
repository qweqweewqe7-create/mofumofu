// CPU expert kernel tables (backends/deepseek41/cpu_experts_isa.hpp): every table this CPU can run is checked
// against the scalar Q8_K reference for the six DeepSeek V4.1 expert formats.
//   1. quant_q8k: identical bytes (qs, bsums, d) on random, scaled, tie-heavy and all-zero rows.
//   2. Superblock integer sums: one superblock with unit scales (d_w = d_x = dmin = 1) makes every kernel's
//      float result an exact function of the integer sums, so it must equal the scalar ints exactly.
//   3. Whole rows: gemv_rows, dot_multi (n = 1..9) and dot_prefill (packed, n up to 40) within relative L2
//      1e-6 of an exact (double) reference built from the scalar integer sums.
// Exit code 0 = pass. Tables the CPU cannot run are reported as skipped.
#include "../backends/deepseek41/cpu_experts_isa.hpp"
#include "../backends/deepseek41/quant_types.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace dsv41;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL %s\n", what.c_str());
    }
}

struct Fmt {
    GgmlType type;
    const char* name;
    int bytes;
    // Offsets of the FP16 scale(s) in a superblock.
    int d_off;
    int dmin_off;  // -1 = none
    double k;      // float factor on out[0] (IQ1_S / Q2_K handled in exact_sb)
};

const Fmt kFmts[] = {
    {GgmlType::IQ2_XXS, "IQ2_XXS", 66, 0, -1, 0.125},
    {GgmlType::IQ2_XS, "IQ2_XS", 74, 0, -1, 0.125},
    {GgmlType::IQ3_XXS, "IQ3_XXS", 98, 0, -1, 0.25},
    {GgmlType::IQ2_S, "IQ2_S", 82, 0, -1, 0.125},
    {GgmlType::IQ1_S, "IQ1_S", 50, 0, -1, 1.0},
    {GgmlType::Q2_K, "Q2_K", 84, 80, 82, 1.0},
};

void put_h(uint8_t* p, float v) {
    const uint16_t h = f32_to_fp16(v);
    std::memcpy(p, &h, 2);
}
float get_h(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return fp16_to_f32(h);
}

// Random superblock with sane FP16 scales.
void random_block(const Fmt& f, uint8_t* b, std::mt19937& rng, bool unit) {
    for (int i = 0; i < f.bytes; ++i) b[i] = static_cast<uint8_t>(rng());
    std::uniform_real_distribution<float> sc(0.002f, 0.05f);
    put_h(b + f.d_off, unit ? 1.0f : sc(rng));
    if (f.dmin_off >= 0) put_h(b + f.dmin_off, unit ? 1.0f : sc(rng));
}

// Exact value of one superblock (double), from the scalar integer sums.
double exact_sb(const Fmt& f, const uint8_t* b, const BlockQ8K& x) {
    int32_t s[2];
    if (!q8k_superblock_ints(f.type, b, x, s)) return NAN;
    const double dw = get_h(b + f.d_off), dx = x.d;
    if (f.type == GgmlType::IQ1_S) return dw * dx * (double(s[0]) + 0.125 * double(s[1]));
    if (f.type == GgmlType::Q2_K) return dw * dx * double(s[0]) - double(get_h(b + f.dmin_off)) * dx * double(s[1]);
    return dw * dx * f.k * double(s[0]);
}

double exact_row(const Fmt& f, const uint8_t* row, const BlockQ8K* x, size_t stride, size_t nb) {
    double acc = 0.0;
    for (size_t b = 0; b < nb; ++b) acc += exact_sb(f, row + b * f.bytes, x[b * stride]);
    return acc;
}

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::vector<float> random_floats(size_t n, std::mt19937& rng, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

void test_quant(const CpuExpertKernels& k, std::mt19937& rng) {
    const CpuExpertKernels& ref = cpu_expert_kernels_scalar();
    std::vector<std::vector<float>> rows;
    rows.push_back(random_floats(4096, rng, 1.0f));
    rows.push_back(random_floats(4096, rng, 1e-3f));
    rows.push_back(random_floats(1536, rng, 300.0f));
    rows.push_back(std::vector<float>(512, 0.0f));
    {
        // Values that land on x.5 after scaling (amax 127 -> iscale 1): round-to-nearest-even ties.
        std::vector<float> t(1024);
        for (size_t i = 0; i < t.size(); ++i) t[i] = float(int(i % 255) - 127) + ((i & 1) ? 0.5f : -0.5f);
        for (size_t b = 0; b < t.size(); b += 256) t[b] = 127.0f;
        rows.push_back(t);
    }
    {
        // One zero superblock between non-zero ones, plus subnormal-scale values.
        std::vector<float> t = random_floats(768, rng, 1.0f);
        for (int i = 256; i < 512; ++i) t[i] = 0.0f;
        for (int i = 512; i < 768; ++i) t[i] *= 1e-38f;
        rows.push_back(t);
    }
    for (size_t r = 0; r < rows.size(); ++r) {
        const size_t nb = rows[r].size() / 256;
        std::vector<BlockQ8K> a(nb), b(nb);
        std::memset(a.data(), 0, nb * sizeof(BlockQ8K));
        std::memset(b.data(), 0, nb * sizeof(BlockQ8K));
        ref.quant_q8k(rows[r].data(), a.data(), rows[r].size());
        k.quant_q8k(rows[r].data(), b.data(), rows[r].size());
        bool same = true;
        for (size_t i = 0; i < nb; ++i) {
            same = same && std::memcmp(a[i].qs, b[i].qs, sizeof a[i].qs) == 0 &&
                   std::memcmp(a[i].bsums, b[i].bsums, sizeof a[i].bsums) == 0 &&
                   std::memcmp(&a[i].d, &b[i].d, sizeof a[i].d) == 0;
        }
        check(same, std::string(k.name) + " quant_q8k bytes, row set " + std::to_string(r));
    }
}

void test_superblock_ints(const CpuExpertKernels& k, const Fmt& f, std::mt19937& rng) {
    const CpuExpertKernels& ref = cpu_expert_kernels_scalar();
    int bad = 0;
    for (int it = 0; it < 200; ++it) {
        std::vector<uint8_t> w(f.bytes);
        random_block(f, w.data(), rng, true);
        auto xf = random_floats(256, rng, 1.0f);
        std::vector<BlockQ8K> x(1);
        ref.quant_q8k(xf.data(), x.data(), 256);
        x[0].d = 1.0f;  // unit activation scale: the float result is an exact function of the integer sums
        int32_t s[2];
        q8k_superblock_ints(f.type, w.data(), x[0], s);
        double want;
        if (f.type == GgmlType::IQ1_S) want = double(s[0]) + 0.125 * double(s[1]);
        else if (f.type == GgmlType::Q2_K) want = double(s[0]) - double(s[1]);
        else want = f.k * double(s[0]);
        float got = 0.0f;
        k.gemv_rows(f.type, w.data(), f.bytes, x.data(), &got, 1, 256);
        const BlockQ8K* in[1] = {x.data()};
        float got_multi = 0.0f;
        k.dot_multi(f.type, w.data(), in, 1, 256, &got_multi);
        float got_pf = 0.0f;
        k.dot_prefill(f.type, w.data(), f.bytes, 1, x.data(), 1, 256, &got_pf);
        if (double(got) != want || double(got_multi) != want || double(got_pf) != want) {
            if (bad++ < 3)
                std::printf("  %s %s sb %d: want %.4f got gemv %.4f multi %.4f prefill %.4f\n", k.name, f.name, it,
                            want, got, got_multi, got_pf);
        }
    }
    check(bad == 0, std::string(k.name) + " " + f.name + " superblock integer sums");
}

double test_rows(const CpuExpertKernels& k, const Fmt& f, std::mt19937& rng) {
    const CpuExpertKernels& ref = cpu_expert_kernels_scalar();
    double worst = 0.0;
    for (size_t n_elems : {size_t(4096), size_t(2048), size_t(256)}) {
        const size_t nb = n_elems / 256;
        const int rows = 24;
        std::vector<uint8_t> w(rows * nb * f.bytes);
        for (int r = 0; r < rows; ++r)
            for (size_t b = 0; b < nb; ++b) random_block(f, w.data() + (r * nb + b) * f.bytes, rng, false);
        const size_t row_bytes = nb * f.bytes;

        // gemv_rows, one token.
        auto xf = random_floats(n_elems, rng, 1.0f);
        std::vector<BlockQ8K> x(nb);
        ref.quant_q8k(xf.data(), x.data(), n_elems);
        std::vector<float> got(rows);
        std::vector<double> want(rows);
        k.gemv_rows(f.type, w.data(), row_bytes, x.data(), got.data(), rows, n_elems);
        for (int r = 0; r < rows; ++r) want[r] = exact_row(f, w.data() + r * row_bytes, x.data(), 1, nb);
        double e = rel_l2(got, want);
        worst = std::max(worst, e);
        check(e <= 1e-6, std::string(k.name) + " " + f.name + " gemv_rows rel L2 " + std::to_string(e));

        // dot_multi, n tokens against one row.
        const int max_n = 9;
        std::vector<std::vector<BlockQ8K>> toks(max_n, std::vector<BlockQ8K>(nb));
        for (int t = 0; t < max_n; ++t) {
            auto tf = random_floats(n_elems, rng, 0.5f + t);
            ref.quant_q8k(tf.data(), toks[t].data(), n_elems);
        }
        const BlockQ8K* in[max_n];
        for (int t = 0; t < max_n; ++t) in[t] = toks[t].data();
        for (int n = 1; n <= max_n; ++n) {
            std::vector<float> g(n * rows);
            std::vector<double> wv(n * rows);
            for (int r = 0; r < rows; ++r) {
                k.dot_multi(f.type, w.data() + r * row_bytes, in, n, n_elems, g.data() + r * n);
                for (int t = 0; t < n; ++t) wv[r * n + t] = exact_row(f, w.data() + r * row_bytes, in[t], 1, nb);
            }
            e = rel_l2(g, wv);
            worst = std::max(worst, e);
            check(e <= 1e-6, std::string(k.name) + " " + f.name + " dot_multi n=" + std::to_string(n) + " rel L2 " +
                                 std::to_string(e));
        }

        // dot_prefill: packed block-major [nb, n], rows <= kPrefillDotRows.
        for (int n : {5, 16, 40}) {
            std::vector<BlockQ8K> packed(nb * n);
            std::vector<std::vector<BlockQ8K>> pt(n, std::vector<BlockQ8K>(nb));
            for (int t = 0; t < n; ++t) {
                auto tf = random_floats(n_elems, rng, 1.0f + 0.1f * t);
                ref.quant_q8k(tf.data(), pt[t].data(), n_elems);
                for (size_t b = 0; b < nb; ++b) packed[b * n + t] = pt[t][b];
            }
            const int pr = kPrefillDotRows;
            std::vector<float> g(pr * n);
            std::vector<double> wv(pr * n);
            k.dot_prefill(f.type, w.data(), row_bytes, pr, packed.data(), n, n_elems, g.data());
            for (int r = 0; r < pr; ++r)
                for (int t = 0; t < n; ++t)
                    wv[r * n + t] = exact_row(f, w.data() + r * row_bytes, packed.data() + t, size_t(n), nb);
            e = rel_l2(g, wv);
            worst = std::max(worst, e);
            check(e <= 1e-6, std::string(k.name) + " " + f.name + " dot_prefill n=" + std::to_string(n) +
                                 " rel L2 " + std::to_string(e));
        }
    }
    return worst;
}

// --bench: single-thread throughput per format and table for one, four and eight tokens (weight bytes / s over 96 MiB,
// so it streams from DRAM like the expert path). Not part of the CTest pass/fail.
void bench(const CpuExpertKernels& k, int tokens) {
    std::mt19937 rng(7);
    const size_t n_elems = 4096, nb = n_elems / 256;
    auto xf = random_floats(n_elems, rng, 1.0f);
    std::vector<BlockQ8K> x(nb);
    cpu_expert_kernels_scalar().quant_q8k(xf.data(), x.data(), n_elems);
    std::vector<const BlockQ8K*> inputs(tokens, x.data());
    std::printf("[%s] x%d", k.name, tokens);
    for (const Fmt& f : kFmts) {
        const size_t row_bytes = nb * f.bytes;
        const int rows = int((96u << 20) / row_bytes) / 32 * 32;
        std::vector<uint8_t> w(size_t(rows) * row_bytes);
        for (int r = 0; r < rows; ++r)
            for (size_t b = 0; b < nb; ++b) random_block(f, w.data() + (r * nb + b) * f.bytes, rng, false);
        std::vector<float> out(32);
        double best = 0.0;
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            if (tokens > 1)
                for (int r = 0; r < rows; ++r)
                    k.dot_multi(f.type, w.data() + size_t(r) * row_bytes, inputs.data(), tokens, n_elems, out.data());
            else for (int r = 0; r < rows; r += 32)
                k.gemv_rows(f.type, w.data() + size_t(r) * row_bytes, row_bytes, x.data(), out.data(), 32, n_elems);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = std::max(best, double(w.size()) / s / 1e9);
        }
        std::printf(" %s %.2f", f.name, best);
    }
    std::printf(" GB/s (1 thread)\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        for (CpuExpertIsa isa : {CpuExpertIsa::Scalar, CpuExpertIsa::Avx2, CpuExpertIsa::AvxVnni, CpuExpertIsa::Avx512})
            if (const CpuExpertKernels* k = cpu_expert_kernels(isa); k && cpu_expert_isa_supported(isa))
                for (int tokens : {1, 4, 8}) bench(*k, tokens);
        return 0;
    }
    const CpuExpertIsa isas[] = {CpuExpertIsa::Scalar, CpuExpertIsa::Avx2, CpuExpertIsa::AvxVnni,
                                 CpuExpertIsa::Avx512};
    std::printf("best ISA on this CPU: %s\n", cpu_expert_isa_name(cpu_expert_isa_best()));
    int tested = 0;
    for (CpuExpertIsa isa : isas) {
        const CpuExpertKernels* k = cpu_expert_kernels(isa);
        if (!k) {
            std::printf("[%s] not built\n", cpu_expert_isa_name(isa));
            continue;
        }
        if (!cpu_expert_isa_supported(isa)) {
            std::printf("[%s] skipped (CPU/OS lacks it)\n", k->name);
            continue;
        }
        ++tested;
        const int before = g_fail;
        std::mt19937 rng(1234);
        test_quant(*k, rng);
        double worst = 0.0;
        for (const Fmt& f : kFmts) {
            check(k->supports(f.type), std::string(k->name) + " supports " + f.name);
            test_superblock_ints(*k, f, rng);
            worst = std::max(worst, test_rows(*k, f, rng));
        }
        std::printf("[%s] %s (worst rel L2 vs exact %.3g)\n", k->name, g_fail == before ? "ok" : "FAILED", worst);
    }
    // Selection never returns a table the CPU cannot run, and MOFU_CPU_ISA-style requests fall back downward.
    for (CpuExpertIsa isa : isas) {
        const CpuExpertKernels& sel = select_cpu_expert_kernels(isa);
        check(cpu_expert_isa_supported(sel.isa), std::string("selected table runnable for ") + cpu_expert_isa_name(isa));
        check(static_cast<int>(sel.isa) <= static_cast<int>(isa) || isa == CpuExpertIsa::Auto,
              std::string("selection not above request for ") + cpu_expert_isa_name(isa));
    }
    CpuExpertIsa parsed{};
    check(parse_cpu_expert_isa("AVX-512", parsed) && parsed == CpuExpertIsa::Avx512, "parse AVX-512");
    check(parse_cpu_expert_isa("avxvnni", parsed) && parsed == CpuExpertIsa::AvxVnni, "parse avxvnni");
    check(!parse_cpu_expert_isa("sse2", parsed), "reject sse2");
    std::printf("%d tables tested, %d failures\n", tested, g_fail);
    return g_fail == 0 && tested >= 1 ? 0 : 1;
}
