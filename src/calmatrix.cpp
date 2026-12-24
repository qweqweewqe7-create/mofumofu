// Rates of the kernel that multiplies quantized matrices, on made-up weights and on those of a file.
#include "calibration.hpp"

#include "../backends/generic/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

namespace rdna4 {
namespace {
using kernels::QType;

void ok(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("matrix probe: ") + hipGetErrorString(e));
}
struct Memory {
    void* p = nullptr;
    explicit Memory(std::size_t bytes) { ok(hipMalloc(&p, bytes)); }
    ~Memory() { (void)hipFree(p); }
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
};
struct Result {
    double microseconds, relative_error; // error: largest one of a row, relative to the sum of the magnitudes of its terms
};

Result multiply(QType type, const std::uint8_t* weights, int rows, int cols) {
    const auto row = kernels::row_bytes(type, cols);
    if (rows < 1 || !row || cols % 64) throw std::invalid_argument("matrix probe: unsupported shape");
    // Every block of 32 has a 127, so rounding to int8 keeps the values as they are.
    std::vector<float> x(static_cast<std::size_t>(cols)), y(static_cast<std::size_t>(rows));
    std::mt19937 random(1);
    for (int i = 0; i < cols; ++i) x[std::size_t(i)] = i % 32 ? float(int(random() % 255) - 127) / 128.0f : 127.0f / 128.0f;
    Memory w(row * std::size_t(rows)), dx(x.size() * sizeof(float)), q(x.size() / 32 * sizeof(g4::block_q8_1)), dy(y.size() * sizeof(float));
    ok(hipMemcpy(w.p, weights, row * std::size_t(rows), hipMemcpyHostToDevice));
    ok(hipMemcpy(dx.p, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    hipStream_t stream = nullptr;
    ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    struct Close {
        hipStream_t s;
        ~Close() { (void)hipStreamDestroy(s); }
    } close{stream};
    const auto* in = static_cast<const g4::block_q8_1*>(q.p);
    g4::launch_quantize_q8_1(stream, static_cast<const float*>(dx.p), static_cast<g4::block_q8_1*>(q.p), 1, cols);
    const auto run = [&](int times) {
        for (int i = 0; i < times; ++i) gd::launch_gemv(stream, type, w.p, in, static_cast<float*>(dy.p), 1, rows, cols);
        ok(hipGetLastError());
        ok(hipStreamSynchronize(stream));
    };
    run(1);
    ok(hipMemcpy(y.data(), dy.p, y.size() * sizeof(float), hipMemcpyDeviceToHost));
    std::vector<double> decoded(x.size());
    double worst = 0;
    for (int r = 0; r < rows; r += std::max(1, rows / 64)) {
        kernels::dequantize_row(type, weights + std::size_t(r) * row, decoded.data(), cols);
        double sum = 0, magnitude = 1e-6;
        for (std::size_t i = 0; i < x.size(); ++i) {
            sum += decoded[i] * x[i];
            magnitude += std::fabs(decoded[i] * x[i]);
        }
        const double error = std::fabs(y[std::size_t(r)] - sum) / magnitude;
        if (!(error <= 1e-5)) throw std::runtime_error("matrix probe: wrong result in row " + std::to_string(r));
        worst = std::max(worst, error);
    }
    const int repeats = row * std::size_t(rows) > 64 * MiB ? 8 : 32;
    run(repeats);
    std::vector<double> times;
    for (int i = 0; i < 11; ++i) {
        const auto start = std::chrono::steady_clock::now();
        run(repeats);
        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats);
    }
    std::nth_element(times.begin(), times.begin() + 5, times.end());
    return {times[5], worst};
}
} // namespace

double matrix_rate(bool q8) {
    const auto type = q8 ? QType::Q8_0 : QType::Q4_K;
    // Larger than the caches of the GPU, as the weights of a model are.
    constexpr int cols = 2560;
    const int rows = q8 ? 49152 : 98304;
    std::vector<std::uint8_t> w(kernels::row_bytes(type, cols) * std::size_t(rows));
    std::mt19937 random(2);
    for (std::size_t i = 0; i + 4 <= w.size(); i += 4) {
        const auto v = std::uint32_t(random());
        std::memcpy(&w[i], &v, 4);
    }
    const auto scale = kernels::fp32_to_fp16(0.004f);
    for (std::size_t b = 0; b < w.size(); b += kernels::block_bytes(type)) {
        std::memcpy(&w[b], &scale, 2);
        if (!q8) std::memcpy(&w[b + 2], &scale, 2);
    }
    return double(w.size()) / multiply(type, w.data(), rows, cols).microseconds / 1e3;
}
void weight_probe(const unsigned char* weights, int rows, int cols, bool q8) {
    const auto type = q8 ? QType::Q8_0 : QType::Q4_K;
    const auto r = multiply(type, weights, rows, cols);
    std::cout << (q8 ? "Q8_0" : "Q4_K") << " rows=" << rows << " cols=" << cols << " rel_error=" << r.relative_error << " median_us=" << r.microseconds
              << " GB/s=" << double(kernels::row_bytes(type, cols)) * rows / r.microseconds / 1e3 << '\n';
}
} // namespace rdna4
