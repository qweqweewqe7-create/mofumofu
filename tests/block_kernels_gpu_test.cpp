// The products that every engine shares for the less usual GGUF formats, and the experts of the Gemma 26B engine, against the CPU decoder
// on the first visible GPU.
#include "../backends/gemma4/kernels_blocks.hpp"
#include "../backends/gemma4moe/block_experts.hpp"
#include "../backends/qwen4exp/readable.hpp"
#include "block_rows.hpp"

#include <algorithm>
#include <cstdio>

namespace {
using g4::GGMLType;
struct Stream {
    hipStream_t s{};
    Stream() { check(hipStreamCreate(&s), "stream"); }
    ~Stream() { (void)hipStreamDestroy(s); }
    void wait() { check(hipStreamSynchronize(s), "wait"); }
};
float gelu(double x) { return float(0.5 * x * (1 + std::tanh(0.7978845608 * x * (1 + 0.044715 * x * x)))); }
float silu(double x) { return float(x / (1 + std::exp(-x))); }

// Products on the FP8 matrix units (launch_block_tiles_fp8) against the CPU decoder: E4M3 keeps three bits of mantissa for x and
// for w, which puts a product of random rows about 3% off; a few formats with offsets land below that.
constexpr double kFp8Off = 0.05;

// Edges of the FP8 tiles: a row count and width that fill no tile, an odd number of 64-wide slices where a format allows it, a
// row of zeros, a row of tiny values, and a matrix of zero blocks. Nothing may become infinite or not a number.
bool fp8_edges(std::uint32_t type, std::mt19937& rng) {
    constexpr int kM = 5, kN = 33;
    const int K = row_size(type, 576) ? 576 : 768; // 9 slices, or 12 of a superblock format.
    const auto t = GGMLType(type);
    HostArray<std::uint8_t> bytes(row_size(type, K) * kN), zeros(row_size(type, K) * kN), scratch(g4::block_tiles_fp8_bytes(kM, K));
    const Matrix w(type, bytes.p, kN, K, rng, 0.02f);
    std::memset(zeros.p, 0, row_size(type, K) * kN);
    HostArray<float> x(std::size_t(kM) * K), y(kM * kN), y0(kM * kN);
    HostArray<std::uint16_t> x16(std::size_t(kM) * K);
    std::normal_distribution<float> normal(0.3f, 1);
    for (int m = 0; m < kM; ++m)
        for (int k = 0; k < K; ++k) x.p[std::size_t(m) * K + k] = m == 0 ? 0.f : m == 1 ? 1e-4f * normal(rng) : normal(rng);
    Stream s;
    g4::launch_fp32_to_f16(s.s, x.p, x16.p, std::int64_t(kM) * K);
    s.wait();
    for (int i = 0; i < kM * K; ++i) x.p[i] = fp16_to_fp32(x16.p[i]); // The oracle multiplies what the GPU reads.
    g4::launch_block_tiles_fp8(s.s, t, bytes.p, x16.p, y.p, kM, kN, K, scratch.p);
    g4::launch_block_tiles_fp8(s.s, t, zeros.p, x16.p, y0.p, kM, kN, K, scratch.p);
    s.wait();
    bool ok = std::all_of(y.p, y.p + kM * kN, [](float v) { return std::isfinite(v); }) && std::all_of(y0.p, y0.p + kM * kN, [](float v) { return v == 0.f; });
    double off = 0;
    for (int m = 0; m < kM; ++m) {
        const auto want = w.times(x.p + std::size_t(m) * K, kN, K);
        if (m == 0) ok &= std::all_of(y.p, y.p + kN, [](float v) { return v == 0.f; });
        else off = std::max(off, apart(want.data(), y.p + m * kN, kN));
    }
    ok &= off < 2 * kFp8Off; // Rows of 33 sums are a noisier measure than the whole matrix.
    std::printf("%s FP8 edges %-8s K=%d: %.2f%% off at most a row, zeros %s\n", ok ? "ok  " : "FAIL", row_format(type).name, K, 100 * off, ok ? "kept" : "broken");
    return ok;
}

bool shared(std::uint32_t type, std::mt19937& rng) {
    constexpr int kN = 192, kK = 1536, kM = 77, kSteps = g4::kBlockRows;
    const auto t = GGMLType(type);
    HostArray<std::uint8_t> bytes(row_size(type, kK) * kN), usual(row_size(12, kK) * kN);
    const Matrix w(type, bytes.p, kN, kK, rng, 0.02f), other(12, usual.p, kN, kK, rng, 0.02f);
    HostArray<float> x(std::size_t(kM) * kK), one(kSteps * kN), both(kSteps * kN), rows(kSteps * kN), many(kM * kN), blocks(kM * kN), eights(kM * kN);
    HostArray<std::uint8_t> scratch(g4::block_tiles_fp8_bytes(kM, kK));
    HostArray<g4::block_q8_1> x8(std::size_t(kM) * kK / 32), glu(kSteps * kN / 32), glu_one(kSteps * kN / 32);
    HostArray<std::uint16_t> x16(std::size_t(kM) * kK);
    std::normal_distribution<float> normal(0.3f, 1); // Off zero, so that the offsets of a format count.
    for (int i = 0; i < kM * kK; ++i) x.p[i] = normal(rng);
    Stream s;
    g4::launch_quantize_q8_1(s.s, x.p, x8.p, kM, kK);
    g4::launch_fp32_to_f16(s.s, x.p, x16.p, std::int64_t(kM) * kK);
    for (int m = 0; m < kSteps; ++m) {
        const g4::BlockMatrix a{t, bytes.p, kN, one.p + m * kN};
        g4::launch_block_rows(s.s, &a, 1, x8.p + m * kK / 32, 1, kK);
    }
    g4::launch_block_tiles(s.s, t, bytes.p, x16.p, many.p, kM, kN, kK);
    g4::launch_block_tiles(s.s, t, bytes.p, x8.p, blocks.p, kM, kN, kK);
    g4::launch_block_tiles_fp8(s.s, t, bytes.p, x16.p, eights.p, kM, kN, kK, scratch.p);
    s.wait();
    int differ = 0;
    for (int m = 1; m <= kSteps; ++m) {
        const g4::BlockMatrix a[] = {{GGMLType::Q4_K, usual.p, kN, both.p}, {t, bytes.p, kN, rows.p}};
        g4::launch_block_rows(s.s, a, 2, x8.p, m, kK);
        s.wait();
        differ += std::memcmp(rows.p, one.p, std::size_t(m) * kN * sizeof(float)) != 0;
    }
    double act = 0;
    std::vector<float> want(kM * kN), wide(kSteps * kN);
    for (int m = 0; m < kM; ++m) {
        const auto y = w.times(x.p + std::size_t(m) * kK, kN, kK);
        std::copy(y.begin(), y.end(), want.begin() + m * kN);
        if (m >= kSteps) continue;
        const auto u = other.times(x.p + std::size_t(m) * kK, kN, kK);
        std::copy(u.begin(), u.end(), wide.begin() + m * kN);
    }
    for (const bool sigmoid : {false, true}) {
        g4::launch_block_glu(s.s, t, bytes.p, GGMLType::Q4_K, usual.p, x8.p, glu.p, kSteps, kN, kK, sigmoid);
        for (int m = 0; m < kSteps; ++m)
            g4::launch_block_glu(s.s, t, bytes.p, GGMLType::Q4_K, usual.p, x8.p + m * kK / 32, glu_one.p + m * kN / 32, 1, kN, kK, sigmoid);
        s.wait();
        std::vector<float> a(kSteps * kN), b(kSteps * kN);
        for (int i = 0; i < kSteps * kN; ++i) {
            const auto& block = glu.p[i / 32];
            a[std::size_t(i)] = (sigmoid ? silu(want[std::size_t(i)]) : gelu(want[std::size_t(i)])) * wide[std::size_t(i)], b[std::size_t(i)] = block.d * float(block.qs[i % 32]);
            differ += block.qs[i % 32] != glu_one.p[i / 32].qs[i % 32] || block.d != glu_one.p[i / 32].d;
        }
        act = std::max(act, apart(a.data(), b.data(), a.size()));
    }
    // Rows of the table, one of them on the other GPU.
    const std::int32_t picks[] = {5, 191, 3, 40};
    HostArray<std::int32_t> tokens(4);
    std::copy_n(picks, 4, tokens.p);
    HostArray<float> table(4 * kK);
    g4::launch_block_embed(s.s, t, bytes.p, 4, kN, kK, tokens.p, 4, 3.0f, table.p); // Row 0 is token 4.
    s.wait();
    for (int i = 0; i < 4 * kK; ++i) {
        const int row = picks[i / kK] - 4;
        const float v = row < 0 ? 0 : 3.0f * w.v[std::size_t(row) * kK + std::size_t(i % kK)];
        differ += std::abs(table.p[i] - v) > 1e-6f * std::abs(v);
    }
    const double step = apart(want.data(), one.p, kSteps * kN), prompt = apart(want.data(), many.p, want.size()), quantized = apart(want.data(), blocks.p, want.size());
    const double fp8 = apart(want.data(), eights.p, want.size());
    const bool finite = std::all_of(eights.p, eights.p + kM * kN, [](float v) { return std::isfinite(v); });
    const bool ok = !differ && step < 0.02 && prompt < 0.02 && quantized < 0.02 && act < 0.03 && finite && fp8 < kFp8Off;
    std::printf("%s shared %-8s off by %.2f%% in a step, %.2f%% / %.2f%% / FP8 %.2f%% in a prompt, %.2f%% activated, %d differ\n", ok ? "ok  " : "FAIL",
                row_format(type).name, 100 * step, 100 * prompt, 100 * quantized, 100 * fp8, 100 * act, differ);
    return ok;
}

bool gemma_experts(std::uint32_t up, std::uint32_t down, std::mt19937& rng) {
    using namespace g4moe;
    constexpr int kE = 2816, kF = kExpertFf, kTop = kDecodeTopK, kSlots = 3, kIds = 20, kM = kMaxDecodeRows, kWide = 70;
    const std::size_t up_bytes = row_size(up, kE) * 2 * kF, down_bytes = row_size(down, kF) * kE;
    HostArray<std::uint8_t> ups(up_bytes * kSlots), downs(down_bytes * kSlots);
    std::vector<Matrix> w_up, w_down;
    for (int s = 0; s < kSlots; ++s) w_up.emplace_back(up, ups.p + s * up_bytes, 2 * kF, kE, rng, 0.02f), w_down.emplace_back(down, downs.p + s * down_bytes, kE, kF, rng, 0.02f);
    HostArray<int> table(kIds), ids(kWide * kTop), perm(kWide * kTop), tiles(4 * 64), count(1);
    HostArray<float> wts(kWide * kTop), x(std::size_t(kWide) * kE), moe(kM * kE), one(kM * kE), h(std::size_t(kWide) * kTop * 2 * kF), rows(std::size_t(kWide) * kTop * kE);
    HostArray<g4::block_q8_1> x8(std::size_t(kWide) * kE / 32), act(std::size_t(kWide) * kTop * kF / 32);
    HostArray<std::uint8_t> scratch(gpu::block_routes_bytes());
    for (int e = 0; e < kIds; ++e) table.p[e] = e % kSlots;
    std::vector<int> all(kIds);
    for (int e = 0; e < kIds; ++e) all[std::size_t(e)] = e;
    std::normal_distribution<float> normal(0.3f, 1);
    for (int i = 0; i < kWide * kE; ++i) x.p[i] = normal(rng);
    for (int m = 0; m < kWide; ++m) {
        std::shuffle(all.begin(), all.end(), rng);
        for (int k = 0; k < kTop; ++k) ids.p[m * kTop + k] = all[std::size_t(k)], wts.p[m * kTop + k] = 0.05f + 0.02f * float(k);
    }
    int at = 0;
    count.p[0] = 0;
    for (int e = 0; e < kIds; ++e) { // As launch_route_build.
        const int first = at;
        for (int r = 0; r < kWide * kTop; ++r) if (ids.p[r] == e) perm.p[at++] = r;
        for (int from = first; from < at; from += 64) {
            const int tile[] = {e, from, std::min(64, at - from), 0};
            std::copy_n(tile, 4, tiles.p + 4 * count.p[0]++);
        }
    }
    Stream s;
    g4::launch_quantize_q8_1(s.s, x.p, x8.p, kWide, kE);
    const gpu::BlockExperts e{up, down, ups.p, downs.p, up_bytes, down_bytes, table.p, false, {}, 0, nullptr, 0};
    gpu::launch_block_experts(s.s, e, ids.p, wts.p, x8.p, scratch.p, act.p, moe.p, kM);
    for (int m = 0; m < kM; ++m) gpu::launch_block_experts(s.s, e, ids.p + m * kTop, wts.p + m * kTop, x8.p + m * kE / 32, scratch.p, act.p, one.p + m * kE, 1);
    gpu::launch_block_moe_gemm(s.s, up, ups.p, table.p, tiles.p, count.p, 64, perm.p, x8.p, kTop, h.p, nullptr, 2 * kF, kE, up_bytes);
    gpu::launch_moe_geglu(s.s, h.p, ids.p, table.p, act.p, kWide * kTop, kF);
    gpu::launch_block_moe_gemm(s.s, down, downs.p, table.p, tiles.p, count.p, 64, perm.p, act.p, 1, rows.p, wts.p, kE, kF, down_bytes);
    s.wait();
    int differ = 0;
    for (int m = 0; m < kM; ++m) differ += std::memcmp(moe.p + m * kE, one.p + m * kE, kE * sizeof(float)) != 0;
    double step = 0, prompt = 0;
    for (const int m : {0, 3, 69}) {
        std::vector<float> out[kSlots], sum(kE), got(kE);
        for (int slot = 0; slot < kSlots; ++slot) {
            auto v = w_up[std::size_t(slot)].times(x.p + std::size_t(m) * kE, 2 * kF, kE);
            for (int i = 0; i < kF; ++i) v[std::size_t(i)] = gelu(v[std::size_t(i)]) * v[std::size_t(kF + i)];
            out[slot] = w_down[std::size_t(slot)].times(v.data(), kE, kF);
        }
        for (int k = 0; k < kTop; ++k)
            for (std::size_t i = 0; i < kE; ++i) {
                sum[i] += wts.p[m * kTop + k] * out[table.p[ids.p[m * kTop + k]]][i];
                got[i] += rows.p[std::size_t(m * kTop + k) * kE + i];
            }
        if (m < kM) step = std::max(step, apart(sum.data(), moe.p + m * kE, kE));
        prompt = std::max(prompt, apart(sum.data(), got.data(), kE));
    }
    const bool ok = !differ && step < 0.03 && prompt < 0.03;
    std::printf("%s experts %-7s %-7s off by %.2f%% in a step, %.2f%% in a prompt, %d tokens differ alone\n", ok ? "ok  " : "FAIL", row_format(up).name, row_format(down).name,
                100 * step, 100 * prompt, differ);
    return ok;
}
} // namespace

int main() try {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) {
        std::fprintf(stderr, "no GPU: skipped\n");
        return 77;
    }
    std::mt19937 rng(20261231);
    bool ok = true;
    for (std::uint32_t type = 0; type < 64; ++type)
        if (qx::reads_experts(type)) ok &= shared(type, rng) & fp8_edges(type, rng);
    // Rows of 704 weights are no whole superblocks: files have another type there.
    for (std::uint32_t type = 0; type < 64; ++type)
        if (qx::reads_experts(type)) ok &= row_size(type, 704) ? gemma_experts(type, type, rng) : gemma_experts(type, 20, rng);
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
