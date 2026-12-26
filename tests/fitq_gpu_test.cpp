// GPU unit tests for shared RDNA 4 FITQ 1.0 linear kernels (t2/t4/t5/t6 + plain8 + interleave_heads_128)
// against the exact CPU reference rdna4::fitq::linear_a8. Skips cleanly with exit code 77 if no GPU.
#include <rdna4/fitq_format.hpp>
#include <rdna4/fitq_kernels.hpp>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace rdna4::fitq;
using namespace rdna4::fitq::gpu;

namespace {
void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

std::uint16_t f32_to_fp16(float f) {
    const _Float16 h = static_cast<_Float16>(f);
    std::uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

struct DevBuf {
    void* p{};
    explicit DevBuf(std::size_t n) { if (n) check(hipMalloc(&p, n), "hipMalloc"); }
    DevBuf(const void* src, std::size_t n) : DevBuf(n) {
        if (n) check(hipMemcpy(p, src, n, hipMemcpyHostToDevice), "hipMemcpy H2D");
    }
    ~DevBuf() { if (p) (void)hipFree(p); }
    DevBuf(const DevBuf&) = delete;
};

void test_case(const char* label, const char* code_name, int N, int K, int rot_in, int rot_out,
               const std::vector<int>& Ms, std::mt19937& rng) {
    Matrix mat;
    mat.info.name = label;
    mat.info.shape = {std::uint64_t(N), std::uint64_t(K)};
    mat.info.rot_in = unsigned(rot_in);
    mat.info.rot_out = unsigned(rot_out);
    const bool plain8 = std::string_view(code_name) == "plain8";
    int bits = 8;
    float unit = 1.0f, centre = 128.0f;
    if (plain8) {
        mat.info.kind = Kind::Plain8;
        mat.data.resize(std::size_t(N) * std::size_t(K));
        for (auto& b : mat.data) b = std::uint8_t(rng() & 255u);
    } else {
        mat.info.kind = Kind::Packed;
        mat.info.code = find_code(code_name);
        if (!mat.info.code) throw std::runtime_error(std::string("unknown code ") + code_name);
        bits = int(mat.info.code->kS / 4); // t2=2, t4=4, t5=5, t6=6
        unit = (bits == 2) ? 0.0188f : (bits == 4) ? 0.1202f : (bits == 5) ? 0.0330f : 0.0155f;
        centre = mat.info.code->centre();
        mat.info.unit = unit;
        const std::size_t tiles = std::size_t(N / 16) * std::size_t(K / 16);
        mat.data.resize(tiles * std::size_t(8 * bits) * 4);
        for (auto& b : mat.data) b = std::uint8_t(rng() & 255u);
    }
    mat.scale.resize(std::size_t(N) * 2);
    std::uniform_real_distribution<float> sdist(0.01f, 0.25f);
    for (int i = 0; i < N; ++i) {
        const auto h = f32_to_fp16(sdist(rng));
        std::memcpy(mat.scale.data() + 2 * i, &h, 2);
    }
    if (rot_in > 1) {
        mat.in_signs.resize(std::size_t(K) / 8);
        for (auto& b : mat.in_signs) b = std::uint8_t(rng() & 255u);
    }
    if (rot_out > 1) {
        mat.out_signs.resize(std::size_t(N) / 8);
        for (auto& b : mat.out_signs) b = std::uint8_t(rng() & 255u);
    }

    DevBuf d_data(mat.data.data(), mat.data.size());
    DevBuf d_scale(mat.scale.data(), mat.scale.size());
    DevBuf d_si(mat.in_signs.data(), mat.in_signs.size());
    DevBuf d_so(mat.out_signs.data(), mat.out_signs.size());
    MatrixDesc W;
    W.data = d_data.p;
    W.scales = static_cast<const std::uint16_t*>(d_scale.p);
    W.in_signs = static_cast<const std::uint8_t*>(d_si.p);
    W.out_signs = static_cast<const std::uint8_t*>(d_so.p);
    W.rows = N;
    W.cols = K;
    W.bits = bits;
    W.rot_in = rot_in;
    W.rot_out = rot_out;
    W.unit = unit;
    W.centre = centre;

    std::normal_distribution<float> xdist(0.f, 1.f);
    int max_m = 0;
    for (int m : Ms) if (m > max_m) max_m = m;
    const std::size_t sbytes = scratch_bytes(max_m, K);
    DevBuf d_scratch(sbytes);
    DevBuf d_x(std::size_t(max_m) * std::size_t(K) * sizeof(float));
    DevBuf d_y(std::size_t(max_m) * std::size_t(N) * sizeof(float));

    for (int M : Ms) {
        std::vector<float> hx(std::size_t(M) * std::size_t(K));
        for (float& v : hx) v = xdist(rng);
        check(hipMemcpy(d_x.p, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "copy x");
        linear(nullptr, W, static_cast<const float*>(d_x.p), static_cast<float*>(d_y.p), M, d_scratch.p, sbytes);
        check(hipDeviceSynchronize(), "sync");
        std::vector<float> hy(std::size_t(M) * std::size_t(N));
        check(hipMemcpy(hy.data(), d_y.p, hy.size() * sizeof(float), hipMemcpyDeviceToHost), "copy y");

        // Compare rows 0 and M-1 against CPU linear_a8 reference (fast even for large K).
        double max_abs = 0.0, max_rel = 0.0;
        for (int m : (M == 1 ? std::vector<int>{0} : std::vector<int>{0, M - 1})) {
            const auto ref = linear_a8(mat, std::span<const float>(hx.data() + std::size_t(m) * K, std::size_t(K)));
            for (int n = 0; n < N; ++n) {
                const double a = hy[std::size_t(m) * N + n], b = ref[std::size_t(n)];
                const double d = std::fabs(a - b);
                max_abs = std::max(max_abs, d);
                max_rel = std::max(max_rel, d / std::max(1.0, std::fabs(b)));
            }
        }
        // Tolerate 1-ULP quantization flips at tie boundaries from GPU rsqrtf / fast-math.
        if (!(max_rel < 5e-2)) {
            throw std::runtime_error(std::string(label) + " M=" + std::to_string(M) +
                                     " mismatch: max_abs=" + std::to_string(max_abs) +
                                     " max_rel=" + std::to_string(max_rel));
        }
    }
    std::cout << "  PASS " << label << " (" << code_name << " " << N << "x" << K
              << " ri=" << rot_in << " ro=" << rot_out << ")\n";
}

void test_interleave() {
    constexpr int M = 3, H = 4;
    std::vector<float> in(M * H * 128), ref(M * H * 128), out(M * H * 128);
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = float(i) * 0.25f;
    for (int mh = 0; mh < M * H; ++mh)
        for (int j = 0; j < 64; ++j) {
            ref[mh * 128 + 2 * j] = in[mh * 128 + j];
            ref[mh * 128 + 2 * j + 1] = in[mh * 128 + 64 + j];
        }
    DevBuf d(in.data(), in.size() * sizeof(float));
    interleave_heads_128(nullptr, static_cast<float*>(d.p), M, H);
    check(hipDeviceSynchronize(), "sync interleave");
    check(hipMemcpy(out.data(), d.p, out.size() * sizeof(float), hipMemcpyDeviceToHost), "copy interleave");
    if (out != ref) throw std::runtime_error("interleave_heads_128 mismatch");
    std::cout << "  PASS interleave_heads_128\n";
}
} // namespace

int main() try {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
        std::cout << "no GPU, skipped\n";
        return 77;
    }
    check(hipSetDevice(count > 1 ? 1 : 0), "hipSetDevice");
    std::mt19937 rng(20261227);
    test_case("t2_drafter_small", "t2", 256, 512, 512, 1, {1, 2, 4, 5, 17, 33, 128, 256}, rng);
    test_case("t2_drafter_fc_33280", "t2", 128, 33280, 512, 1, {1, 8}, rng);
    test_case("t2_drafter_down_9984", "t2", 128, 9984, 256, 1, {1, 8}, rng);
    test_case("t4_muse_q_ro128", "t4", 256, 6656, 512, 128, {1, 2, 4, 5, 17, 64, 128, 256}, rng);
    test_case("t4_muse_head_ro1", "t4", 272, 6656, 512, 1, {1, 4, 5, 17, 130}, rng); // 272 = 17*16 (not multiple of 128!)
    test_case("t4_muse_down_19968", "t4", 256, 19968, 512, 128, {1, 8}, rng);
    test_case("t5_muse_o_ri4096", "t5", 256, 4096, 4096, 128, {1, 4, 17}, rng);
    test_case("t6_packed", "t6", 256, 512, 256, 128, {1, 5}, rng);
    test_case("plain8_unrotated", "plain8", 256, 6656, 1, 1, {1, 2, 4, 5, 17}, rng);
    test_interleave();
    std::cout << "fitq_gpu_test: all passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "fitq_gpu_test FAILED: " << e.what() << "\n";
    return 1;
}
