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
        bits = code_bits(mat.info.code->kS);
        unit = (bits == 2 || bits == 3) ? 0.0188f : (bits == 4 || bits == 35) ? 0.1202f : (bits == 5) ? 0.0330f : 0.0155f;
        centre = mat.info.code->centre();
        mat.info.unit = unit;
        const std::size_t tiles = std::size_t(N / 16) * std::size_t(K / 16);
        mat.data.resize(tiles * mat.info.code->words() * 4);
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

        // Compare sampled rows across all M-waves (0, 1/4, 1/2, 3/4, M-1) against CPU linear_a8 reference.
        double max_abs = 0.0, max_l2_rel = 0.0;
        std::vector<int> check_rows;
        for (int r : {0, M / 4, M / 2, (3 * M) / 4, M - 1}) {
            if (r >= 0 && r < M && (check_rows.empty() || check_rows.back() != r)) check_rows.push_back(r);
        }
        for (int m : check_rows) {
            const auto ref = linear_a8(mat, std::span<const float>(hx.data() + std::size_t(m) * K, std::size_t(K)));
            double err2 = 0.0, ref2 = 0.0;
            for (int n = 0; n < N; ++n) {
                const double a = hy[std::size_t(m) * N + n], b = ref[std::size_t(n)];
                const double d = std::fabs(a - b);
                max_abs = std::max(max_abs, d);
                err2 += d * d;
                ref2 += b * b;
            }
            const double l2_rel = std::sqrt(err2 / std::max(1.0, ref2));
            max_l2_rel = std::max(max_l2_rel, l2_rel);
        }
        // Tolerate 1-ULP quantization tie flips from GPU fast-math rsqrtf/div; L2 relative error catches real mismatches.
        if (!(max_l2_rel < 2e-3)) {
            throw std::runtime_error(std::string(label) + " M=" + std::to_string(M) +
                                     " mismatch: max_abs=" + std::to_string(max_abs) +
                                     " max_l2_rel=" + std::to_string(max_l2_rel));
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

void test_fused_multi_and_swiglu(std::mt19937& rng) {
    // Compare fused linear_prepared_multi and linear_swiglu_prepared directly against sequential linear_prepared + SwiGLU.
    auto make_mat = [&](const char* code_name, int N, int K, int rot_in, int rot_out,
                        const std::vector<std::uint8_t>& shared_in_signs,
                        std::unique_ptr<DevBuf>& d_data, std::unique_ptr<DevBuf>& d_scale,
                        std::unique_ptr<DevBuf>& d_si, std::unique_ptr<DevBuf>& d_so) -> MatrixDesc {
        const auto* code = find_code(code_name);
        const int bits = code_bits(code->kS);
        const float unit = (bits == 2 || bits == 3) ? 0.0188f : (bits == 4 || bits == 35) ? 0.1202f : (bits == 5) ? 0.0330f : 0.0155f;
        const std::size_t tiles = std::size_t(N / 16) * std::size_t(K / 16);
        std::vector<std::uint8_t> data(tiles * code->words() * 4);
        for (auto& b : data) b = std::uint8_t(rng() & 255u);
        std::vector<std::uint8_t> scale(std::size_t(N) * 2);
        std::uniform_real_distribution<float> sdist(0.01f, 0.25f);
        for (int i = 0; i < N; ++i) {
            const auto h = f32_to_fp16(sdist(rng));
            std::memcpy(scale.data() + 2 * i, &h, 2);
        }
        std::vector<std::uint8_t> so;
        if (rot_out > 1) {
            so.resize(std::size_t(N) / 8);
            for (auto& b : so) b = std::uint8_t(rng() & 255u);
        }
        d_data = std::make_unique<DevBuf>(data.data(), data.size());
        d_scale = std::make_unique<DevBuf>(scale.data(), scale.size());
        if (!d_si && !shared_in_signs.empty()) d_si = std::make_unique<DevBuf>(shared_in_signs.data(), shared_in_signs.size());
        if (!so.empty()) d_so = std::make_unique<DevBuf>(so.data(), so.size());
        MatrixDesc W;
        W.data = d_data->p;
        W.scales = static_cast<const std::uint16_t*>(d_scale->p);
        W.in_signs = d_si ? static_cast<const std::uint8_t*>(d_si->p) : nullptr;
        W.out_signs = d_so ? static_cast<const std::uint8_t*>(d_so->p) : nullptr;
        W.rows = N; W.cols = K; W.bits = bits; W.rot_in = rot_in; W.rot_out = rot_out;
        W.unit = unit; W.centre = code->centre();
        return W;
    };

    std::normal_distribution<float> xdist(0.f, 1.f);
    for (const auto& [rot_out, code] : {std::pair{1, "t2"}, {128, "t4"}, {1, "t3"}, {128, "t3"}, {128, "t3p5"}}) {
        const int K = 512, N0 = 256, N1 = 384;
        std::vector<std::uint8_t> si(K / 8);
        for (auto& b : si) b = std::uint8_t(rng() & 255u);
        std::unique_ptr<DevBuf> d0, s0, dsi, o0, d1, s1, o1, d2, s2, o2;
        MatrixDesc W0 = make_mat(code, N0, K, 512, rot_out, si, d0, s0, dsi, o0);
        MatrixDesc W1 = make_mat(code, N1, K, 512, rot_out, si, d1, s1, dsi, o1);
        MatrixDesc W2 = make_mat(code, N0, K, 512, rot_out, si, d2, s2, dsi, o2);

        const int max_m = 256;
        const std::size_t sbytes = scratch_bytes(max_m, K);
        DevBuf d_scratch(sbytes), d_x(std::size_t(max_m) * K * sizeof(float));
        DevBuf dy0(std::size_t(max_m) * N0 * sizeof(float)), dy1(std::size_t(max_m) * N1 * sizeof(float));
        DevBuf dr0(std::size_t(max_m) * N0 * sizeof(float)), dr1(std::size_t(max_m) * N1 * sizeof(float));
        DevBuf dup(std::size_t(max_m) * N0 * sizeof(float));

        for (int M : {1, 2, 4, 5, 8, 17, 128, 256}) {
            std::vector<float> hx(std::size_t(M) * K);
            for (float& v : hx) v = xdist(rng);
            check(hipMemcpy(d_x.p, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "copy x");
            const auto act = prepare(nullptr, static_cast<const float*>(d_x.p), M, K, 512, W0.in_signs, d_scratch.p, sbytes);

            // 1. Multi-output vs separate linear_prepared
            linear_prepared(nullptr, W0, act, static_cast<float*>(dr0.p));
            linear_prepared(nullptr, W1, act, static_cast<float*>(dr1.p));
            const OutputPart parts[2] = {{W0, static_cast<float*>(dy0.p)}, {W1, static_cast<float*>(dy1.p)}};
            linear_prepared_multi(nullptr, parts, 2, act);
            check(hipDeviceSynchronize(), "sync multi");
            std::vector<float> h0(std::size_t(M) * N0), r0(std::size_t(M) * N0);
            std::vector<float> h1(std::size_t(M) * N1), r1(std::size_t(M) * N1);
            check(hipMemcpy(h0.data(), dy0.p, h0.size() * sizeof(float), hipMemcpyDeviceToHost), "copy y0");
            check(hipMemcpy(r0.data(), dr0.p, r0.size() * sizeof(float), hipMemcpyDeviceToHost), "copy r0");
            check(hipMemcpy(h1.data(), dy1.p, h1.size() * sizeof(float), hipMemcpyDeviceToHost), "copy y1");
            check(hipMemcpy(r1.data(), dr1.p, r1.size() * sizeof(float), hipMemcpyDeviceToHost), "copy r1");
            if (h0 != r0 || h1 != r1)
                throw std::runtime_error("linear_prepared_multi mismatch at M=" + std::to_string(M) + " ro=" + std::to_string(rot_out));

            // 2. Fused SwiGLU vs separate gate + up + host SwiGLU
            linear_prepared(nullptr, W2, act, static_cast<float*>(dup.p));
            linear_swiglu_prepared(nullptr, W0, W2, act, static_cast<float*>(dy0.p), static_cast<float*>(dr1.p));
            check(hipDeviceSynchronize(), "sync swiglu");
            std::vector<float> hsw(std::size_t(M) * N0), hup(std::size_t(M) * N0);
            check(hipMemcpy(hsw.data(), dy0.p, hsw.size() * sizeof(float), hipMemcpyDeviceToHost), "copy sw");
            check(hipMemcpy(hup.data(), dup.p, hup.size() * sizeof(float), hipMemcpyDeviceToHost), "copy up");
            double max_diff = 0.0;
            for (std::size_t i = 0; i < hsw.size(); ++i) {
                const float g = r0[i], u = hup[i];
                const float ref = (g / (1.0f + std::exp(-g))) * u;
                max_diff = std::max(max_diff, double(std::fabs(hsw[i] - ref)));
            }
            if (!(max_diff < 1e-4))
                throw std::runtime_error("linear_swiglu_prepared mismatch at M=" + std::to_string(M) +
                                         " ro=" + std::to_string(rot_out) + " max_diff=" + std::to_string(max_diff));
        }
        std::cout << "  PASS fused multi & swiglu (" << code << " ro=" << rot_out << ")\n";
    }
}

// The attention output in Q8_1 blocks: decoding, rotation and quantization in one launch give the same codes and scales as
// prepare() on the decoded rows.
void test_prepare_q8_1(std::mt19937& rng) {
    struct Block { float d, s; std::int32_t pad[2]; std::int8_t qs[32]; };
    static_assert(sizeof(Block) == 48);
    std::uniform_real_distribution<float> scale(-0.05f, 0.05f);
    for (const int K : {4096, 8192}) {
        std::vector<std::uint8_t> signs(K / 8);
        for (auto& b : signs) b = std::uint8_t(rng() & 255u);
        DevBuf d_signs(signs.data(), signs.size());
        const auto* in_signs = static_cast<const std::uint8_t*>(d_signs.p);
        // A rounding that differs by one ulp moves a code only now and then: M = 8 runs 32 times.
        std::vector<int> sizes{1, 2, 3, 4, 5, 6, 7};
        sizes.insert(sizes.end(), 32, 8);
        for (const int M : sizes) {
            std::vector<Block> blocks(std::size_t(M) * K / 32);
            std::vector<float> decoded(std::size_t(M) * K);
            for (std::size_t b = 0; b < blocks.size(); ++b) {
                blocks[b] = {scale(rng), 0.f, {0, 0}, {}};
                for (int i = 0; i < 32; ++i) {
                    blocks[b].qs[i] = std::int8_t(int(rng() % 255) - 127);
                    decoded[b * 32 + std::size_t(i)] = blocks[b].d * float(blocks[b].qs[i]);
                }
            }
            const std::size_t bytes = scratch_bytes(M, K);
            DevBuf d_blocks(blocks.data(), blocks.size() * sizeof(Block)), d_x(decoded.data(), decoded.size() * sizeof(float));
            DevBuf s0(bytes), s1(bytes);
            const auto want = prepare(nullptr, static_cast<const float*>(d_x.p), M, K, K, in_signs, s0.p, bytes);
            if (!prepare_q8_1_fits(M, K, K)) throw std::runtime_error("prepare_q8_1 does not fit");
            const auto got = prepare_q8_1(nullptr, d_blocks.p, M, K, K, in_signs, s1.p, bytes);
            check(hipDeviceSynchronize(), "sync prepare_q8_1");
            std::vector<std::int8_t> qa(std::size_t(M) * K), qb(qa.size());
            std::vector<float2> ma(static_cast<std::size_t>(M)), mb(ma.size());
            check(hipMemcpy(qa.data(), want.q, qa.size(), hipMemcpyDeviceToHost), "copy q");
            check(hipMemcpy(qb.data(), got.q, qb.size(), hipMemcpyDeviceToHost), "copy q");
            check(hipMemcpy(ma.data(), want.meta, ma.size() * sizeof(float2), hipMemcpyDeviceToHost), "copy meta");
            check(hipMemcpy(mb.data(), got.meta, mb.size() * sizeof(float2), hipMemcpyDeviceToHost), "copy meta");
            if (qa != qb || std::memcmp(ma.data(), mb.data(), ma.size() * sizeof(float2)) || got.packed)
                throw std::runtime_error("prepare_q8_1 differs from prepare at M=" + std::to_string(M) + " K=" + std::to_string(K));
        }
    }
    if (prepare_q8_1_fits(9, 4096, 4096) || prepare_q8_1_fits(1, 4096, 512)) throw std::runtime_error("prepare_q8_1_fits too wide");
    std::cout << "  PASS prepare_q8_1 (K 4096, 8192; M 1..8, M 8 32 times)\n";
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
    test_case("t2_drafter_small", "t2", 256, 512, 512, 1, {1, 2, 4, 5, 6, 7, 8, 9, 17, 33, 127, 128, 129, 256}, rng);
    test_case("t2_drafter_fc_33280", "t2", 128, 33280, 512, 1, {1, 8}, rng);
    test_case("t2_drafter_down_9984", "t2", 128, 9984, 256, 1, {1, 8}, rng);
    test_case("t3_muse_q", "t3", 256, 6656, 512, 128, {1, 2, 3, 4, 5, 8, 9, 17, 64, 128, 256}, rng);
    test_case("t3_coop8_wide", "t3", 4688, 512, 512, 1, {192, 193, 257}, rng);
    test_case("t3_muse_head", "t3", 272, 6656, 512, 1, {1, 4, 5, 17, 130}, rng);
    test_case("t3_muse_down", "t3", 256, 19968, 512, 128, {1, 8}, rng);
    test_case("t3p5_muse_o", "t3p5", 256, 4096, 4096, 128, {1, 2, 4, 5, 8, 9, 17, 33, 128, 256}, rng);
    test_case("t4_muse_q_ro128", "t4", 256, 6656, 512, 128, {1, 2, 4, 5, 17, 64, 128, 256}, rng);
    test_case("t4_muse_q_ro128_fused", "t4", 4096, 512, 512, 128, {1, 2, 4, 5, 8, 129, 256}, rng);
    test_case("t4_muse_coop8_wide", "t4", 4688, 512, 512, 1, {192, 193, 256, 257}, rng); // Exercises coop8<4,4,2> + N%64==16 tail!
    test_case("t4_muse_head_ro1", "t4", 272, 6656, 512, 1, {1, 4, 5, 17, 130}, rng); // 272 = 17*16 (not multiple of 128!)
    test_case("t4_muse_down_19968", "t4", 256, 19968, 512, 128, {1, 8}, rng);
    test_case("t5_muse_o_ri4096", "t5", 256, 4096, 4096, 128, {1, 4, 17, 128, 256}, rng);
    test_case("t6_packed", "t6", 256, 512, 256, 128, {1, 5, 128, 256}, rng);
    test_case("plain8_unrotated", "plain8", 256, 6656, 1, 1, {1, 2, 4, 5, 8, 9, 17}, rng);
    test_interleave();
    test_fused_multi_and_swiglu(rng);
    test_prepare_q8_1(rng);
    std::cout << "fitq_gpu_test: all passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "fitq_gpu_test FAILED: " << e.what() << "\n";
    return 1;
}
