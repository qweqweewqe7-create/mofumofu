#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "calibration.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace rdna4 {
namespace {

void ck(hipError_t e, const char* what) {
    if (e != hipSuccess)
        throw std::runtime_error(std::string("HIP error in ") + what + ": " + hipGetErrorString(e));
}
#define CK(x) ck((x), #x)

// RAII wrappers; destructors never throw.
struct Stream {
    hipStream_t s{};
    Stream() { CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking)); }
    ~Stream() { (void)hipStreamSynchronize(s); (void)hipStreamDestroy(s); }
    Stream(const Stream&) = delete; Stream& operator=(const Stream&) = delete;
};
template <bool Host> struct Buf {
    void* p{};
    explicit Buf(size_t bytes) {
        if constexpr (Host) CK(hipHostMalloc(&p, bytes, hipHostMallocDefault));
        else CK(hipMalloc(&p, bytes));
    }
    ~Buf() { if (p) { if constexpr (Host) (void)hipHostFree(p); else (void)hipFree(p); } }
    Buf(const Buf&) = delete; Buf& operator=(const Buf&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
};

// Deterministic integer hash shared by host and device.
__host__ __device__ inline uint32_t mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}
// Values exactly representable in FP16, so device conversion is lossless.
__host__ __device__ inline float wval(uint32_t i) {
    return float(int(mix(i * 2654435761U + 1U) & 2047U) - 1024) * (1.0f / 1024.0f);
}
__host__ __device__ inline float xval(uint32_t j) {
    return float(int(mix(j ^ 0xA5A5A5A5U) & 255U) - 128) * (1.0f / 128.0f);
}

__global__ void fill_u32(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        p[i] = mix(uint32_t(i) ^ seed);
}
__global__ void verify_u32(const uint32_t* p, size_t n, uint32_t seed, unsigned long long* bad) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        if (p[i] != mix(uint32_t(i) ^ seed)) atomicAdd(bad, 1ULL);
}
__global__ void fill_half(__half* w, size_t n, bool isx) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        w[i] = __float2half(isx ? xval(uint32_t(i)) : wval(uint32_t(i)));
}

// One wave32 per row, 16-byte vector loads, FP32 accumulation, shuffle reduction.
__global__ __launch_bounds__(256) void gemv_f16(const __half* __restrict__ W, const __half* __restrict__ x,
                                                float* __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;  // uniform per wave
    const uint4* wr = reinterpret_cast<const uint4*>(W + size_t(row) * cols);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float acc = 0.0f;
    for (int k = lane; k < cols / 8; k += 32) {
        const uint4 a = wr[k], b = xv[k];
        const __half2* ha = reinterpret_cast<const __half2*>(&a);
        const __half2* hb = reinterpret_cast<const __half2*>(&b);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 fa = __half22float2(ha[q]), fb = __half22float2(hb[q]);
            acc = __builtin_fmaf(fa.x, fb.x, acc);
            acc = __builtin_fmaf(fa.y, fb.y, acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) y[row] = acc;
}

template <class F> double median_ms(hipStream_t s, F&& op) {
    // Include DMA completion even when the driver uses a separate copy engine.
    using Clock = std::chrono::steady_clock;
    constexpr int repeats = 8;
    for (int i = 0; i < 3; ++i) op();
    CK(hipStreamSynchronize(s));
    std::vector<double> t;
    for (int i = 0; i < 9; ++i) {
        const auto start = Clock::now();
        for (int j=0; j<repeats; ++j) op();
        CK(hipStreamSynchronize(s));
        const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count()/repeats;
        if (!(ms>0)) throw std::runtime_error("non-positive elapsed time");
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}
double gbs(double bytes, double ms) { return bytes / (ms * 1e6); }
constexpr int GRID = 1024, BLK = 256;

}  // namespace

GpuResult benchmark_gpu(bool quick) {
    int dev = 0, ws = 0;
    CK(hipGetDevice(&dev));  // query current device only
    CK(hipDeviceGetAttribute(&ws, hipDeviceAttributeWarpSize, dev));
    if (ws != 32) throw std::runtime_error("wave32 required");
    Stream st;
    const hipStream_t s = st.s;
    GpuResult r;

    {  // Pinned H2D / D2H, 32 MiB each way (host 64 MiB, device 32 MiB).
        const size_t bytes = (quick ? 8 : 32) * MiB, n = bytes / 4;
        Buf<true> src(bytes), dst(bytes);
        Buf<false> d(bytes);
        for (size_t i = 0; i < n; ++i) src.as<uint32_t>()[i] = mix(uint32_t(i) ^ 0x1234567U);
        std::memset(dst.p, 0, bytes);
        r.h2d_gbs = gbs(double(bytes), median_ms(s, [&] { CK(hipMemcpyAsync(d.p, src.p, bytes, hipMemcpyHostToDevice, s)); }));
        r.d2h_gbs = gbs(double(bytes), median_ms(s, [&] { CK(hipMemcpyAsync(dst.p, d.p, bytes, hipMemcpyDeviceToHost, s)); }));
        CK(hipStreamSynchronize(s));
        if (std::memcmp(src.p, dst.p, bytes) != 0) throw std::runtime_error("H2D/D2H roundtrip mismatch");
    }
    {  // D2D copy, 128 MiB (device 256 MiB), counted as read + write.
        const size_t bytes = (quick ? 32 : 128) * MiB, n = bytes / 4;
        const uint32_t seed = 0x9E3779B9U;
        Buf<false> a(bytes), b(bytes), bad(sizeof(unsigned long long));
        fill_u32<<<GRID, BLK, 0, s>>>(a.as<uint32_t>(), n, seed);
        CK(hipGetLastError());
        CK(hipMemsetAsync(b.p, 0, bytes, s));
        r.copy_gbs = gbs(2.0 * double(bytes), median_ms(s, [&] { CK(hipMemcpyAsync(b.p, a.p, bytes, hipMemcpyDeviceToDevice, s)); }));
        CK(hipMemsetAsync(bad.p, 0, sizeof(unsigned long long), s));
        verify_u32<<<GRID, BLK, 0, s>>>(b.as<uint32_t>(), n, seed, bad.as<unsigned long long>());
        CK(hipGetLastError());
        unsigned long long nbad = 1;
        CK(hipMemcpyAsync(&nbad, bad.p, sizeof(nbad), hipMemcpyDeviceToHost, s));
        CK(hipStreamSynchronize(s));
        if (nbad != 0) throw std::runtime_error("D2D copy mismatch");
    }
    if (!quick) {  // FP16 GEMV 16384x4096 (device ~128 MiB), weight-bandwidth metric.
        constexpr int rows = 16384, cols = 4096, rpb = BLK / 32;
        const size_t wn = size_t(rows) * cols, wbytes = wn * sizeof(__half);
        Buf<false> W(wbytes), x(cols * sizeof(__half)), y(rows * sizeof(float));
        fill_half<<<GRID, BLK, 0, s>>>(W.as<__half>(), wn, false);
        CK(hipGetLastError());
        fill_half<<<GRID, BLK, 0, s>>>(x.as<__half>(), cols, true);
        CK(hipGetLastError());
        CK(hipMemsetAsync(y.p, 0xFF, rows * sizeof(float), s));  // NaN poison
        const double ms = median_ms(s, [&] {
            gemv_f16<<<rows / rpb, BLK, 0, s>>>(W.as<__half>(), x.as<__half>(), y.as<float>(), rows, cols);
            CK(hipGetLastError());
        });
        r.gemv_gbs = gbs(double(wbytes), ms);
        std::vector<float> hy(rows);
        CK(hipMemcpyAsync(hy.data(), y.p, rows * sizeof(float), hipMemcpyDeviceToHost, s));
        CK(hipStreamSynchronize(s));
        auto check = [&](int row) {
            double ref = 0.0, mag = 0.0;
            for (int j = 0; j < cols; ++j) {
                const double t = double(wval(uint32_t(size_t(row) * cols + j))) * double(xval(uint32_t(j)));
                ref += t; mag += std::fabs(t);
            }
            const double got = hy[row];
            if (!std::isfinite(got) || std::fabs(got - ref) > 2e-5 * mag + 1e-6)
                throw std::runtime_error("GEMV mismatch at row " + std::to_string(row));
        };
        for (int row = 0; row < rows; row += 251) check(row);
        check(rows - 1);
    }
    return r;
}

GpuRate benchmark_gpu_v3(std::string pci_bus, bool quick) {
    const auto base = benchmark_gpu(quick);
    if (quick) return {std::move(pci_bus), base.h2d_gbs, base.d2h_gbs, 0, 0, base.copy_gbs, 0};
    return {std::move(pci_bus), base.h2d_gbs, base.d2h_gbs, matrix_rate(false), matrix_rate(true), base.copy_gbs, base.gemv_gbs};
}
}  // namespace rdna4
