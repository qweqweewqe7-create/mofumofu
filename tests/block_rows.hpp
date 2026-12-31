#pragma once
// Random matrices in every GGUF format, and their products on the CPU: for the tests of kernels that read blocks.
#include <hip/hip_runtime.h>
#include <rdna4/kernels/gguf_rows.hpp>

#include <cmath>
#include <cstdint>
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
struct HostArray {
    T* p{};
    explicit HostArray(std::size_t n) { check(hipHostMalloc(reinterpret_cast<void**>(&p), n * sizeof(T), 0), "allocate"); }
    ~HostArray() { (void)hipHostFree(p); }
    HostArray(const HostArray&) = delete;
};
// Random blocks whose scales give weights of about `size`.
void fill(std::uint32_t type, std::uint8_t* w, std::size_t bytes, std::mt19937& rng, float most) {
    std::uniform_real_distribution<float> small(-most, most);
    const auto half = [&](std::uint8_t* at) {
        const auto v = fp32_to_fp16(small(rng));
        std::memcpy(at, &v, 2);
    };
    for (std::size_t i = 0; i < bytes; ++i) w[i] = std::uint8_t(rng());
    const auto block = std::size_t(row_format(type).bytes);
    for (std::size_t i = 0; i < bytes; i += block) {
        if (type == 39) w[i] = std::uint8_t(127 + std::lround(std::log2(most / 2)));
        else if (type == 29) {
            const auto v = fp32_to_fp16(small(rng));
            for (int n = 0; n < 4; ++n) w[i + 49 + 2 * std::size_t(n)] = std::uint8_t((w[i + 49 + 2 * std::size_t(n)] & 15) | (v >> 4 * n & 15) << 4);
        } else {
            half(w + i + (type == 14 ? 208 : type == 10 ? 80 : type == 11 ? 108 : 0));
            if (type == 3 || type == 7 || type == 12 || type == 13) half(w + i + 2);
            if (type == 10) half(w + i + 82);
        }
    }
}
struct Matrix {
    std::vector<float> v;
    Matrix(std::uint32_t type, std::uint8_t* w, int rows, int k, std::mt19937& rng, float size) : v(std::size_t(rows) * k) {
        const auto row = row_size(type, k);
        const auto decode = [&] {
            double sum = 0;
            for (int r = 0; r < rows; ++r) decode_row(type, w + row * std::size_t(r), v.data() + std::size_t(r) * k, k);
            for (const float x : v) sum += double(x) * x;
            return std::sqrt(sum / double(v.size()));
        };
        fill(type, w, row * std::size_t(rows), rng, 0.01f);
        const double now = decode();
        fill(type, w, row * std::size_t(rows), rng, float(0.01 * size / now));
        decode();
    }
    std::vector<float> times(const float* x, int rows, int k) const {
        std::vector<float> y(static_cast<std::size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            double sum = 0;
            for (int i = 0; i < k; ++i) sum += double(v[std::size_t(r) * k + i]) * x[i];
            y[std::size_t(r)] = float(sum);
        }
        return y;
    }
};
double apart(const float* want, const float* got, std::size_t n) {
    double off = 0, all = 0;
    for (std::size_t i = 0; i < n; ++i) off += std::pow(double(got[i]) - want[i], 2), all += std::pow(double(want[i]), 2);
    return all > 0 && off < all * 1e6 ? std::sqrt(off / all) : 1e3; // Also for infinite values and those that are not a number.
}
} // namespace
