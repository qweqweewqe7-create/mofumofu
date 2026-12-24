// Build explicitly with cmake --build build-hip --target muse_verify_gpu_test.
// Compare sampled verification against the original two-pass target GEMV.
#include "../backends/muse_glimmer/kernels.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(hipError_t result) {
    if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

template<class T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) { check(hipMalloc(&data, count * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (data) (void)hipFree(data); }
};

void fill(std::vector<g4::block_q4_K>& weights, std::vector<g4::block_q8_1>& input, std::mt19937& rng) {
    for (auto& w : weights) {
        w.d = 0x1900 + rng() % 2048;
        w.dmin = 0x2000 + rng() % 2048;
        for (auto& q : w.qs) q = uint8_t(rng());
        for (auto& q : w.scales) q = uint8_t(rng());
    }
    for (auto& x : input) {
        x.d = 0.00001f * (rng() % 3000 + 1);
        int sum = 0;
        for (auto& q : x.qs) {
            q = int8_t(int(rng() % 255) - 127);
            sum += q;
        }
        x.s = x.d * sum;
    }
}

// Compare M=8 gate/up scheduling with eight single-row launches, including
// SiLU and the Q8_1 output quantizer. These are Muse's two TP2 FFN widths.
size_t compare_gate(int n, std::mt19937& rng) {
    constexpr int k = 6656;
    const size_t blocks = size_t(n) * k / 256;
    std::vector<g4::block_q4_K> weights(2 * blocks);
    std::vector<g4::block_q8_1> input(8 * k / 32);
    fill(weights, input, rng);
    Buffer<g4::block_q4_K> w(weights.size());
    Buffer<g4::block_q8_1> x(input.size());
    check(hipMemcpy(w.data, weights.data(), weights.size() * sizeof(weights[0]), hipMemcpyHostToDevice));
    check(hipMemcpy(x.data, input.data(), input.size() * sizeof(input[0]), hipMemcpyHostToDevice));
    const int stride = n / 32;
    Buffer<g4::block_q8_1> ref(8 * stride), fused(8 * stride);
    const size_t bytes = 8 * stride * sizeof(g4::block_q8_1);
    check(hipMemset(ref.data, 0, bytes));
    check(hipMemset(fused.data, 0xff, bytes));
    for (int i = 0; i < 8; ++i)
        mg::launch_gemv_gate_up_swiglu_q8_1_q4k(nullptr, w.data, w.data + blocks,
            x.data + i * (k / 32), ref.data + i * stride, n, k);
    mg::launch_gemv_gate_up_swiglu_q8_1_q4k(nullptr, w.data, w.data + blocks, x.data, fused.data, n, k, 8);
    std::vector<uint8_t> a(bytes), b(bytes);
    check(hipMemcpy(a.data(), ref.data, bytes, hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(), fused.data, bytes, hipMemcpyDeviceToHost));
    if (a != b) throw std::runtime_error("gate/up output mismatch");
    return bytes;
}

size_t compare(int n, int k, std::mt19937& rng) {
    std::vector<g4::block_q4_K> weights(size_t(n) * k / 256);
    std::vector<g4::block_q8_1> input(8 * k / 32);
    fill(weights, input, rng);
    Buffer<g4::block_q4_K> w(weights.size());
    Buffer<g4::block_q8_1> x(input.size());
    Buffer<float> ref(8 * n), wide(8 * n);
    check(hipMemcpy(w.data, weights.data(), weights.size() * sizeof(weights[0]), hipMemcpyHostToDevice));
    check(hipMemcpy(x.data, input.data(), input.size() * sizeof(input[0]), hipMemcpyHostToDevice));
    size_t count = 0;
    for (int m = 5; m <= 8; ++m) {
        const size_t bytes = size_t(m) * n * sizeof(float);
        check(hipMemset(ref.data, 0, bytes));
        check(hipMemset(wide.data, 0xff, bytes));
        for (int i : {0, 4}) {
            if (!g4::launch_gemv_q8_1_fast(nullptr, g4::GGMLType::Q4_K, w.data, x.data + i * (k / 32),
                                           ref.data + i * n, std::min(4, m - i), n, k))
                throw std::runtime_error("target GEMV unavailable");
        }
        if (!mg::launch_verify_gemv_q4k(nullptr, w.data, x.data, wide.data, m, n, k))
            throw std::runtime_error("wide GEMV unavailable");
        std::vector<uint32_t> a(m * n), b(m * n);
        check(hipMemcpy(a.data(), ref.data, bytes, hipMemcpyDeviceToHost));
        check(hipMemcpy(b.data(), wide.data, bytes, hipMemcpyDeviceToHost));
        if (a != b) {
            const auto j = std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin();
            std::fprintf(stderr, "M=%d N=%d K=%d index=%td ref=%08x wide=%08x\n", m,n,k,j,a[j],b[j]);
            throw std::runtime_error("bit mismatch");
        }
        count += a.size();
    }
    return count;
}
}

int main() try {
    int devices = 0;
    check(hipGetDeviceCount(&devices));
    if (!devices) throw std::runtime_error("no HIP devices");
    for (int device = 0; device < devices; ++device) {
        check(hipSetDevice(device));
        std::mt19937 rng(852);
        size_t count = 0;
        // Tail, replicated KV, split Q, output projections, FFN down, LM head.
        constexpr int shapes[][2] = {{513,2048}, {256,6656}, {1024,6656}, {3072,6656},
            {6656,1024}, {6656,3072}, {6656,6400}, {6656,13568}, {64000,6656}, {138048,6656}};
        for (auto [n,k] : shapes) count += compare(n, k, rng);
        size_t gate_bytes = compare_gate(6400, rng);
        gate_bytes += compare_gate(13568, rng);
        std::printf("GPU %d: %zu GEMV results and %zu gate/up bytes matched bit for bit\n", device, count, gate_bytes);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
