// backends/generic/gemv.hip against the reference dequantizer, on the first visible GPU.
//   generic_gemv_gpu_test [N K]   also prints the time of one launch
#include "../backends/generic/kernels.hpp"
#include "../backends/qwen4exp/readable.hpp"
#include "block_rows.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rdna4::kernels;

namespace {

template <typename T>
struct Device {
    T* p{};
    explicit Device(std::size_t n) { check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "allocate"); }
    ~Device() { (void)hipFree(p); }
};

// Random bytes are valid blocks once the FP16 scales are ordinary numbers.
std::vector<std::uint8_t> random_matrix(QType type, int n, int k, std::mt19937& rng) {
    std::vector<std::uint8_t> w(row_bytes(type, k) * n);
    if (slices_only(type)) {
        fill(std::uint32_t(type), w.data(), w.size(), rng, 0.01f);
        return w;
    }
    for (auto& b : w) b = std::uint8_t(rng());
    const auto scale = [&](std::uint8_t* at) {
        const auto v = fp32_to_fp16(std::uniform_real_distribution<float>(-0.01f, 0.01f)(rng));
        std::memcpy(at, &v, 2);
    };
    for (auto* b = w.data(); b < w.data() + w.size(); b += block_bytes(type)) {
        scale(b + (type == QType::Q6_K ? 208 : 0));
        if (type == QType::Q4_K || type == QType::Q5_K) scale(b + 2);
    }
    return w;
}

bool test(QType type, int m, int n, int k, std::mt19937& rng, hipStream_t stream) {
    const auto w = random_matrix(type, n, k, rng);
    std::vector<float> x(std::size_t(m) * k), y(std::size_t(m) * n + 1, 7.0f);
    for (auto& v : x) v = std::normal_distribution<float>()(rng);
    for (std::size_t i = 0; i < 32; ++i) x[i] = 0; // One empty block.
    Device<std::uint8_t> dw(w.size());
    Device<float> dx(x.size()), dy(y.size());
    Device<g4::block_q8_1> dq(x.size() / 32);
    check(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice), "copy");
    check(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice), "copy");
    check(hipMemcpy(dy.p, y.data(), y.size() * 4, hipMemcpyHostToDevice), "copy");
    g4::launch_quantize_q8_1(stream, dx.p, dq.p, m, k);
    gd::launch_gemv(stream, type, dw.p, dq.p, dy.p, m, n, k);
    std::vector<g4::block_q8_1> q(x.size() / 32);
    check(hipStreamSynchronize(stream), "wait");
    check(hipMemcpy(y.data(), dy.p, y.size() * 4, hipMemcpyDeviceToHost), "copy");
    check(hipMemcpy(q.data(), dq.p, q.size() * sizeof(q[0]), hipMemcpyDeviceToHost), "copy");

    double error = 0, size = 0;
    std::vector<double> row(k);
    for (int r = 0; r < n; r += n > 2000 ? 37 : 1) {
        if (!read_row(type, w.data() + row_bytes(type, k) * r, row.data(), k)) throw std::logic_error("dequantize");
        for (int c = 0; c < m; ++c) {
            double want = 0;
            for (int i = 0; i < k; ++i) {
                const auto& b = q[std::size_t(c) * (k / 32) + i / 32];
                want += row[i] * b.d * b.qs[i % 32];
            }
            const double d = want - y[std::size_t(c) * n + r];
            error += d * d;
            size += want * want;
        }
    }
    error = std::sqrt(error / size);
    if (slices_only(type) && m == 3) {
        // A padded output must neither move the next row nor overwrite the padding.
        std::vector<float> padded(std::size_t(m) * (n + 1), 7.0f);
        Device<float> dp(padded.size());
        check(hipMemcpy(dp.p, padded.data(), padded.size() * sizeof(float), hipMemcpyHostToDevice), "copy padded");
        gd::launch_gemv(stream, type, dw.p, dq.p, dp.p, m, n, k, n + 1);
        check(hipStreamSynchronize(stream), "wait padded");
        check(hipMemcpy(padded.data(), dp.p, padded.size() * sizeof(float), hipMemcpyDeviceToHost), "read padded");
        for (int c = 0; c < m; ++c) {
            const auto at = std::size_t(c) * (n + 1);
            if (padded[at + n] != 7.0f || std::memcmp(&padded[at], &y[std::size_t(c) * n], n * sizeof(float)))
                throw std::logic_error(std::string("stride or decode parity: ") + qtype_name(type));
        }
    }
    constexpr int kRuns = 40;
    double best = 1e9;
    for (int lap = 0; lap < 5; ++lap) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < kRuns; ++i) gd::launch_gemv(stream, type, dw.p, dq.p, dy.p, m, n, k);
        check(hipStreamSynchronize(stream), "wait");
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / kRuns);
    }
    const bool ok = error < 2e-6 && y.back() == 7.0f; // The value after the output stays.
    std::printf("%s %-6s %2d x %5d x %5d  error %.1e  %7.1f us\n", ok ? "ok  " : "FAIL", qtype_name(type), m, n, k, error, best);
    return ok;
}

} // namespace

int main(int argc, char** argv) try {
    const int n = argc > 2 ? std::atoi(argv[1]) : 1000, k = argc > 2 ? std::atoi(argv[2]) : 2560;
    hipStream_t stream{};
    check(hipStreamCreate(&stream), "stream");
    std::mt19937 rng(5);
    bool ok = true;
    for (const auto type : {QType::Q4_0, QType::Q8_0, QType::Q4_K, QType::Q5_K, QType::Q6_K, QType::IQ4_XS})
        for (const int m : {1, 3, 8, 13}) ok &= test(type, m, n, k, rng, stream);
    for (std::uint32_t id = 0; id < 64; ++id)
        if (qx::reads_head(id) && slices_only(QType(id)))
            for (const int m : {1, 3, 8, 13}) ok &= test(QType(id), m, n, k, rng, stream);
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
