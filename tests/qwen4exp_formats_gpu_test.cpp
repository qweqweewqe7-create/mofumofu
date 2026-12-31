// Token embeddings and experts of the Qwen4 engine against the CPU decoder, for each weight format, on the first visible GPU.
#include "../backends/qwen4exp/kernels.hpp"
#include "../backends/qwen4exp/prefill.hpp"
#include "../backends/qwen4exp/readable.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rdna4::kernels;

namespace {
void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
template <typename T>
struct HostArray { // Read by the GPU in place, as the engine's table is.
    T* p{};
    explicit HostArray(std::size_t n) { check(hipHostMalloc(reinterpret_cast<void**>(&p), n * sizeof(T), 0), "allocate"); }
    ~HostArray() { (void)hipHostFree(p); }
};

// Random bytes are valid blocks once the FP16 scales are ordinary numbers.
void fill(std::uint32_t type, std::uint8_t* w, std::size_t bytes, std::mt19937& rng, float most = 0.01f) {
    std::uniform_real_distribution<float> small(-most, most);
    const auto half = [&](std::uint8_t* at) {
        const auto v = fp32_to_fp16(small(rng));
        std::memcpy(at, &v, 2);
    };
    for (std::size_t i = 0; i < bytes; ++i) w[i] = std::uint8_t(rng());
    const auto block = std::size_t(row_format(type).bytes);
    for (std::size_t i = 0; i < bytes; i += block) {
        if (type == 30) {
            const float v = small(rng);
            std::memcpy(w + i, reinterpret_cast<const char*>(&v) + 2, 2);
            continue;
        }
        if (type == 29) { // The scale is spread over the top bits of four words.
            const auto v = fp32_to_fp16(small(rng));
            for (int n = 0; n < 4; ++n) w[i + 49 + 2 * std::size_t(n)] = std::uint8_t((w[i + 49 + 2 * std::size_t(n)] & 15) | (v >> 4 * n & 15) << 4);
            continue;
        }
        if (type == 39) { // The scale is a power of two.
            w[i] = std::uint8_t(127 + std::lround(std::log2(most / 2)));
            continue;
        }
        half(w + i + (type == 14 ? 208 : type == 10 ? 80 : type == 11 ? 108 : 0));
        if (type == 3 || type == 7 || type == 12 || type == 13) half(w + i + 2);
        if (type == 10) half(w + i + 82);
    }
}

bool embeds(std::uint32_t type, int E, int streams, std::mt19937& rng) {
    constexpr int kVocab = 37, kRows = 9;
    const auto row = row_size(type, E);
    HostArray<std::uint8_t> table(row * kVocab);
    HostArray<int> tokens(kRows);
    HostArray<float> x(std::size_t(kRows) * streams * E + 1);
    fill(type, table.p, row * kVocab, rng);
    for (int m = 0; m < kRows; ++m) tokens.p[m] = m == 0 ? kVocab - 1 : int(rng() % kVocab);
    x.p[std::size_t(kRows) * streams * E] = 7;
    hipStream_t stream;
    check(hipStreamCreate(&stream), "stream");
    qx::launch_embed(stream, table.p, type, tokens.p, x.p, streams, kRows, E);
    check(hipStreamSynchronize(stream), "wait");
    check(hipStreamDestroy(stream), "stream");
    std::vector<float> want(static_cast<std::size_t>(E));
    double worst = 0, top = 0;
    for (int m = 0; m < kRows; ++m) {
        decode_row(type, table.p + row * std::size_t(tokens.p[m]), want.data(), E);
        for (int c = 0; c < streams; ++c)
            for (int i = 0; i < E; ++i) {
                worst = std::max(worst, std::fabs(double(x.p[(std::size_t(m) * streams + c) * E + i]) - want[std::size_t(i)]));
                top = std::max(top, std::fabs(double(want[std::size_t(i)])));
            }
    }
    const bool ok = worst <= 1e-6 * top && top > 0 && x.p[std::size_t(kRows) * streams * E] == 7;
    std::printf("%s %-6s E %d x%d  error %.1e of %.1e\n", ok ? "ok  " : "FAIL", row_format(type).name, E, streams, worst, top);
    return ok;
}

std::vector<float> product(std::uint32_t type, const std::uint8_t* w, int rows, const float* x, int K) {
    std::vector<float> row(static_cast<std::size_t>(K)), y;
    for (int r = 0; r < rows; ++r) {
        decode_row(type, w + row_size(type, K) * std::size_t(r), row.data(), K);
        double sum = 0;
        for (int i = 0; i < K; ++i) sum += double(row[std::size_t(i)]) * x[i];
        y.push_back(float(sum));
    }
    return y;
}
// Weights of about 0.02, as in a model: the products of a prompt have to fit into FP16.
void fill_expert(std::uint32_t type, std::uint8_t* w, int rows, int K, std::mt19937& rng) {
    const auto bytes = row_size(type, K) * std::size_t(rows);
    fill(type, w, bytes, rng);
    std::vector<float> v(static_cast<std::size_t>(K));
    double sum = 0;
    for (int r = 0; r < rows; ++r) {
        decode_row(type, w + row_size(type, K) * std::size_t(r), v.data(), K);
        for (const float x : v) sum += double(x) * x;
    }
    fill(type, w, bytes, rng, float(0.01 * 0.02 / std::sqrt(sum / rows / K)));
}
double apart(const std::vector<float>& want, const float* got) {
    double off = 0, all = 0;
    for (std::size_t i = 0; i < want.size(); ++i) off += std::pow(double(got[i]) - want[i], 2), all += std::pow(double(want[i]), 2);
    return all > 0 && off < all * 1e6 ? std::sqrt(off / all) : 1e3; // Also for infinite values and those that are not a number.
}

// down . (silu(gate . x) * (up . x)) for a few tokens that all take the same expert, on the path of single steps (int8
// activations) and on that of prompts (FP16).
bool experts(std::uint32_t type, int E, std::mt19937& rng) {
    constexpr int kFf = 512, kTop = 8, kRoutes = kTop + 1, kTokens = 2;
    const std::size_t in = row_size(type, E), out = row_size(type, kFf), up_at = (in * kFf + 255) / 256 * 256, down_at = 2 * up_at, bytes = down_at + out * std::size_t(E);
    HostArray<std::uint8_t> record(bytes);
    fill_expert(type, record.p, kFf, E, rng), fill_expert(type, record.p + up_at, kFf, E, rng), fill_expert(type, record.p + down_at, E, kFf, rng);
    std::vector<float> x(std::size_t(kTokens) * E);
    std::normal_distribution<float> normal(0.3f, 1); // Off zero, so that the offsets of a format count.
    for (auto& v : x) v = normal(rng);

    qx::Experts e{};
    e.up_at = up_at, e.down_at = down_at, e.down_bytes = out * std::size_t(E), e.ff = kFf, e.top = kTop;
    if (!qx::expert_format(type, e.gate_up)) return false;
    e.down = e.gate_up;
    const auto address = reinterpret_cast<std::uint64_t>(record.p);
    HostArray<qx::Act> x8(std::size_t(kTokens) * E / 32), act8(std::size_t(kTokens) * kRoutes * kFf / 32);
    HostArray<std::uint16_t> x16(x.size()), act16(std::size_t(kTokens) * kRoutes * kFf), rows16(std::size_t(kTokens) * kRoutes * E);
    HostArray<float> y(x.size()), weights(std::size_t(kTokens) * kRoutes);
    HostArray<qx::Job> jobs(std::size_t(kTokens) * kTop + 1);
    HostArray<qx::Tile> tile(1);
    HostArray<int> order(std::size_t(kTokens) * kRoutes);
    for (std::size_t i = 0; i < x.size(); ++i) x16.p[i] = fp32_to_fp16(x[i]);
    std::memset(static_cast<void*>(jobs.p), 0, (std::size_t(kTokens) * kTop + 1) * sizeof(qx::Job));
    for (int j = 0; j < kRoutes; ++j) { // A job a rank, for both tokens.
        jobs.p[j].record = address, jobs.p[j].expert = 0, jobs.p[j].count = kTokens;
        for (int m = 0; m < kTokens; ++m) jobs.p[j].route[m] = m * kRoutes + j;
    }
    for (int i = 0; i < kTokens * kRoutes; ++i) weights.p[i] = 1.0f / kRoutes, order.p[i] = i;
    tile.p[0] = {address, 0, kTokens * kRoutes};
    qx::Routes routes{};
    routes.weights = weights.p, routes.jobs = jobs.p;
    hipStream_t s;
    check(hipStreamCreate(&s), "stream");
    HostArray<float> x32(x.size());
    std::copy(x.begin(), x.end(), x32.p);
    g4::launch_quantize_q8_1(s, x32.p, x8.p, kTokens, E);
    qx::launch_experts_up(s, e, routes, x8.p, act8.p, kTokens, E);
    qx::launch_experts_down(s, e, routes, act8.p, y.p, kTokens, E);
    qx::launch_wide_experts_up(s, e, tile.p, 1, order.p, x16.p, act16.p, E);
    qx::launch_wide_experts_down(s, e, tile.p, 1, order.p, act16.p, rows16.p, E);
    check(hipStreamSynchronize(s), "wait");
    check(hipStreamDestroy(s), "stream");
    double step = 0, prompt = 0;
    for (int m = 0; m < kTokens; ++m) {
        const auto* at = x.data() + std::size_t(m) * E;
        auto act = product(type, record.p, kFf, at, E);
        const auto up = product(type, record.p + up_at, kFf, at, E);
        for (std::size_t i = 0; i < act.size(); ++i) act[i] = act[i] / (1 + std::exp(-act[i])) * up[i];
        const auto want = product(type, record.p + down_at, E, act.data(), kFf);
        step = std::max(step, apart(want, y.p + std::size_t(m) * E));
        std::vector<float> wide(static_cast<std::size_t>(E));
        for (int k = 0; k < kRoutes; ++k) {
            for (int i = 0; i < E; ++i) wide[std::size_t(i)] = fp16_to_fp32(rows16.p[(std::size_t(m) * kRoutes + k) * E + i]);
            prompt = std::max(prompt, apart(want, wide.data()));
        }
    }
    const bool ok = step < 0.02 && prompt < 0.02;
    std::printf("%s %-7s experts E %d  off by %.2f%% in a step, %.2f%% in a prompt\n", ok ? "ok  " : "FAIL", row_format(type).name, E, 100 * step, 100 * prompt);
    return ok;
}
} // namespace

int main() try {
    std::mt19937 rng(20261231);
    bool ok = true;
    for (std::uint32_t type = 0; type < 64; ++type)
        for (const int E : {2048, 2560}) {
            if (qx::reads_embedding(type))
                for (const int streams : {1, 4}) ok &= embeds(type, E, streams, rng);
            if (qx::reads_experts(type)) ok &= experts(type, E, rng);
        }
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
