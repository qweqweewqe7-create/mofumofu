// Qwen3.5 hybrids on the GPU: kernels against the CPU, then a dense and a routed model against the FP32 reference.
// Exit code 77 (skipped) without a GPU or without any of the models.
//
//   MOFU_QWEN35_DENSE_GGUF, MOFU_QWEN35_MOE_GGUF   the models, if they are not in D:/llm-models
//   MOFU_QWEN35_TEST_GPU      HIP ordinal of the first GPU (default 1, or 0 with a single GPU)
//   MOFU_QWEN35_TEST_DUAL     0 leaves the second GPU out
//   MOFU_QWEN35_TEST_KERNELS  1: only the kernels
//   MOFU_QWEN35_TEST_VERBOSE  1: every row that is compared
#include "../backends/muse_glimmer/kv_q8.hpp"
#include "../backends/qwen35/kernels.hpp"
#include "../backends/qwen35/reference.hpp"

#include <rdna4/hardware.hpp>
#include <rdna4/kernels/gguf_rows.hpp>
#include <rdna4/plan.hpp>
#include <rdna4/runtime/host_objects.hpp>
#include <rdna4/tokenizer.hpp>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#ifndef _WIN32
// POSIX stand-in for the MSVC CRT call; overwrite like _putenv_s.
static int _putenv_s(const char* name, const char* value) { return setenv(name, value, 1); }
#endif

namespace rdna4 { std::unique_ptr<ModelBackend> qwen35_backend(const InferenceOptions&, const Qwen35Plan&); }

using namespace rdna4;
using namespace q35::gpu;
using rdna4::runtime::check;
using rdna4::runtime::Pinned;
using rdna4::kernels::QType;
namespace fs = std::filesystem;

// A model under D:/llm-models; on Linux also where a dual boot mounts drive D, if D:/ has none.
[[maybe_unused]] static fs::path usual_model(const char* relative) {
    fs::path path = fs::path("D:/llm-models") / relative;
#ifndef _WIN32
    std::error_code ec;
    if (!fs::exists(path, ec)) path = fs::path("/mnt/d/llm-models") / relative;
#endif
    return path;
}

#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

namespace {
using Row = std::vector<float>;
using In = std::span<const float>;
std::mt19937 rng(20261226);
Row random_row(std::size_t n, float sigma = 1) {
    Row out(n);
    std::normal_distribution<float> d(0, sigma);
    for (float& v : out) v = d(rng);
    return out;
}
int setting(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v && *v ? std::atoi(v) : fallback;
}

template<class T> struct Buffer {
    T* data = nullptr;
    std::size_t count;
    explicit Buffer(std::size_t n) : count(n) {
        check(hipMalloc(&data, n * sizeof(T)), "allocate");
        check(hipMemset(data, 0, n * sizeof(T)), "clear");
    }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) { check(hipMemcpy(data, v.data(), count * sizeof(T), hipMemcpyHostToDevice), "copy"); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { (void)hipFree(data); }
    std::vector<T> read() const {
        std::vector<T> out(count);
        check(hipMemcpy(out.data(), data, count * sizeof(T), hipMemcpyDeviceToHost), "copy");
        return out;
    }
};
std::vector<_Float16> half(const Row& v) { return {v.begin(), v.end()}; }

template<class A, class B> double difference(const A& a, const B& b) { // Relative, in the L2 norm.
    REQUIRE(a.size() == b.size());
    double sum = 0, all = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        sum += d * d, all += double(b[i]) * double(b[i]);
    }
    return std::sqrt(sum / std::max(all, 1e-300));
}
void expect(const std::string& what, double error, double limit) {
    if (!(error < limit)) throw std::runtime_error(what + ": relative error " + std::to_string(error) + ", limit " + std::to_string(limit));
}

constexpr QType kTypes[] = {QType::Q4_0, QType::Q8_0, QType::Q4_K, QType::Q5_K, QType::Q6_K, QType::IQ4_XS, QType::F16, QType::BF16, QType::F32,
                            QType::Q4_1, QType::Q5_0, QType::Q5_1, QType::Q2_K, QType::Q3_K, QType::IQ2_XXS, QType::IQ2_XS, QType::IQ3_XXS, QType::IQ1_S,
                            QType::IQ4_NL, QType::IQ3_S, QType::IQ2_S, QType::IQ1_M, QType::MXFP4, QType::Q2_0};
struct Weights { // Random codes with scales of a usual size, and what they mean.
    QType type;
    int rows, cols;
    std::vector<std::uint8_t> bytes;
    Row values;
    Weights(QType t, int r, int c, float sigma = .02f) : type(t), rows(r), cols(c), bytes(rdna4::kernels::row_bytes(t, c) * std::size_t(r)), values(std::size_t(r) * std::size_t(c)) {
        const auto random_half = [&](std::uint8_t* to, float around) {
            const std::uint16_t h = kvq8::fp16_encode(around * (.5f + float(rng() % 1000) / 1000));
            std::memcpy(to, &h, 2);
        };
        for (auto& b : bytes) b = std::uint8_t(rng());
        const auto each = [&](std::size_t block, auto&& f) { for (std::size_t i = 0; i < bytes.size(); i += block) f(&bytes[i]); };
        // Of the formats that only slices.hpp reads: where the FP16 scales of a block are, and how much larger the weights get.
        const auto scaled = [&](float by, std::initializer_list<int> at) {
            each(rdna4::kernels::block_bytes(t), [&](std::uint8_t* b) { for (const int i : at) random_half(b + i, sigma / by); });
        };
        switch (t) {
        case QType::Q4_1: scaled(8, {0, 2}); break;
        case QType::Q5_0: scaled(9, {0}); break;
        case QType::Q5_1: scaled(16, {0, 2}); break;
        case QType::Q2_K: scaled(12, {80, 82}); break;
        case QType::Q3_K: scaled(40, {108}); break;
        case QType::IQ2_XXS: case QType::IQ2_XS: case QType::IQ2_S: case QType::IQ3_XXS: scaled(50, {0}); break;
        case QType::IQ3_S: scaled(200, {0}); break;
        case QType::IQ1_S: scaled(6, {0}); break;
        case QType::IQ4_NL: scaled(60, {0}); break;
        case QType::Q2_0: scaled(1, {0}); break;
        case QType::MXFP4: each(17, [](std::uint8_t* b) { b[0] = 120; }); break;
        case QType::IQ1_M: // The scale is spread over the top bits of four words.
            each(56, [&](std::uint8_t* b) {
                std::uint8_t h[2];
                random_half(h, sigma / 6);
                for (int i = 0; i < 4; ++i) b[49 + 2 * i] = std::uint8_t((b[49 + 2 * i] & 15) | (h[i / 2] >> 4 * (i % 2) & 15) << 4);
            });
            break;
        case QType::Q4_0: each(18, [&](std::uint8_t* b) { random_half(b, sigma / 4); }); break;
        case QType::Q8_0: each(34, [&](std::uint8_t* b) { random_half(b, sigma / 64); }); break;
        case QType::Q4_K: each(144, [&](std::uint8_t* b) { random_half(b, sigma / 200), random_half(b + 2, sigma / 30); }); break;
        case QType::Q5_K: each(176, [&](std::uint8_t* b) { random_half(b, sigma / 400), random_half(b + 2, sigma / 30); }); break;
        case QType::Q6_K: each(210, [&](std::uint8_t* b) { random_half(b + 208, sigma / 1200); }); break;
        case QType::IQ4_XS: each(136, [&](std::uint8_t* b) { random_half(b, sigma / 1000); }); break;
        default: {
            const auto v = random_row(values.size(), sigma);
            for (std::size_t i = 0; i < v.size(); ++i) {
                if (t == QType::F32) std::memcpy(&bytes[4 * i], &v[i], 4);
                else if (t == QType::BF16) std::memcpy(&bytes[2 * i], reinterpret_cast<const char*>(&v[i]) + 2, 2);
                else {
                    const auto h = kvq8::fp16_encode(v[i]);
                    std::memcpy(&bytes[2 * i], &h, 2);
                }
            }
        }
        }
        std::vector<double> wide(std::size_t(c), 0);
        for (int i = 0; i < r; ++i) {
            REQUIRE(rdna4::kernels::read_row(t, bytes.data() + rdna4::kernels::row_bytes(t, c) * std::size_t(i), wide.data(), c));
            for (int j = 0; j < c; ++j) values[std::size_t(i) * std::size_t(c) + std::size_t(j)] = float(wide[std::size_t(j)]);
        }
    }
    Row times(In x) const {
        Row y(std::size_t(rows), 0);
        for (int r = 0; r < rows; ++r) {
            double sum = 0;
            for (int j = 0; j < cols; ++j) sum += double(values[std::size_t(r) * std::size_t(cols) + std::size_t(j)]) * x[std::size_t(j)];
            y[std::size_t(r)] = float(sum);
        }
        return y;
    }
};
std::string name(QType t) { return rdna4::kernels::qtype_name(t); }
In row_of(const Row& v, std::size_t width, std::size_t r) { return In(v).subspan(r * width, width); }

void matrix_tests() {
    for (const auto type : kTypes) for (const int cols : {512, 1024, 4096}) {
        const Weights a(type, 200, cols), b(type, 96, cols);
        const Buffer<std::uint8_t> a_gpu(a.bytes), b_gpu(b.bytes);
        constexpr int M = 71;
        const auto x = random_row(std::size_t(M) * std::size_t(cols));
        const auto first = Row(x.begin(), x.begin() + cols);
        const Buffer<float> one(first);
        const Buffer<_Float16> many(half(x));
        const Matrix ma{a_gpu.data, a.rows, type}, mb{b_gpu.data, b.rows, type};
        {
            Buffer<float> ya(200), yb(96);
            const GemvPart parts[] = {{ma, ya.data}, {mb, yb.data}};
            launch_gemv(nullptr, parts, 2, one.data, cols);
            expect("one row, " + name(type), std::max(difference(ya.read(), a.times(first)), difference(yb.read(), b.times(first))), 2e-6);
        }
        Buffer<float> ya(M * 200), yb(M * 100);
        Buffer<_Float16> yh(M * 96);
        const GemmPart parts[] = {{ma, ya.data}, {mb, yb.data, 100}, {mb, yh.data, 0, true}};
        launch_gemm(nullptr, parts, 3, many.data, M, cols, 2);
        const auto ga = ya.read(), gb = yb.read();
        const auto gh = yh.read();
        for (std::size_t m = 0; m < M; m += 7) {
            auto ea = a.times(row_of(x, std::size_t(cols), m)), eb = b.times(row_of(x, std::size_t(cols), m));
            for (auto* e : {&ea, &eb}) for (float& v : *e) v *= 2;
            expect("batch, " + name(type), difference(row_of(ga, 200, m), ea), 1e-3);
            expect("batch, " + name(type), difference(row_of(gb, 100, m).first(96), eb), 1e-3);
            expect("batch, " + name(type), difference(std::span(gh).subspan(m * 96, 96), eb), 1.5e-3);
        }
        // The same with FP8 E4M3 inputs, where the format has them: a few percent off. M = 71 and 200 or 96 rows leave
        // tiles of 128 half empty.
        {
            Buffer<std::uint8_t> room(std::size_t(q35::fp8_bytes(M, cols)));
            Buffer<float> y8a(M * 200), y8b(M * 100);
            Buffer<_Float16> y8h(M * 96);
            const GemmPart p8[] = {{ma, y8a.data}, {mb, y8b.data, 100}, {mb, y8h.data, 0, true}};
            launch_gemm(nullptr, p8, 3, many.data, M, cols, 2, false, true, {room.data, room.count});
            const auto a8 = y8a.read(), b8 = y8b.read();
            const auto h8 = y8h.read();
            for (std::size_t m = 0; m < M; m += 5) {
                auto ea = a.times(row_of(x, std::size_t(cols), m)), eb = b.times(row_of(x, std::size_t(cols), m));
                for (auto* e : {&ea, &eb}) for (float& v : *e) v *= 2;
                expect("FP8 batch, " + name(type), difference(row_of(a8, 200, m), ea), 6e-2);
                expect("FP8 batch, " + name(type), difference(row_of(b8, 100, m).first(96), eb), 6e-2);
                expect("FP8 batch, " + name(type), difference(std::span(h8).subspan(m * 96, 96), eb), 6e-2);
            }
            // SwiGLU in one launch, and in two of the same format.
            const Weights up(type, 200, cols, .1f);
            const Buffer<std::uint8_t> up_gpu(up.bytes);
            const Matrix mu{up_gpu.data, up.rows, type};
            Buffer<_Float16> s8(M * 200);
            launch_swiglu_batch(nullptr, ma, mu, many.data, s8.data, nullptr, M, cols, false, false, true, {room.data, room.count});
            const auto got = s8.read();
            for (std::size_t m = 0; m < M; m += 5) {
                auto g = a.times(row_of(x, std::size_t(cols), m));
                const auto u = up.times(row_of(x, std::size_t(cols), m));
                for (std::size_t i = 0; i < g.size(); ++i) g[i] = q35::silu(g[i]) * u[i] * kHiddenScale;
                expect("FP8 SwiGLU of a batch, " + name(type), difference(std::span(got).subspan(m * 200, 200), g), 1e-1);
            }
        }
        // SwiGLU, with both matrices in one format or not.
        for (const auto other : {type, QType::Q6_K}) {
            const Weights up(other, 200, cols, .1f);
            const Buffer<std::uint8_t> up_gpu(up.bytes);
            const Matrix mu{up_gpu.data, up.rows, other};
            const auto exact = [&](In in) {
                auto g = a.times(in);
                const auto u = up.times(in);
                for (std::size_t i = 0; i < g.size(); ++i) g[i] = q35::silu(g[i]) * u[i];
                return g;
            };
            Buffer<float> y(200), scratch(std::size_t(M) * 400);
            Buffer<_Float16> ys(M * 200);
            launch_swiglu(nullptr, ma, mu, one.data, y.data, cols);
            expect("SwiGLU, " + name(type), difference(y.read(), exact(first)), 3e-6);
            launch_swiglu_batch(nullptr, ma, mu, many.data, ys.data, scratch.data, M, cols);
            const auto got = ys.read();
            for (std::size_t m = 0; m < M; m += 14) {
                auto e = exact(row_of(x, std::size_t(cols), m));
                for (float& v : e) v *= kHiddenScale;
                expect("SwiGLU of a batch, " + name(type), difference(std::span(got).subspan(m * 200, 200), e), 2e-3);
            }
        }
        // Rows of a table, and the tail of a product.
        if (cols < 1024) continue;
        const std::vector<std::int32_t> ids{3, 199, 0};
        const Buffer<std::int32_t> ids_gpu(ids);
        Buffer<float> rows(std::size_t(3) * std::size_t(cols)), n(static_cast<std::size_t>(cols));
        launch_embed(nullptr, ma, ids_gpu.data, rows.data, 3, cols);
        const auto got = rows.read();
        for (std::size_t i = 0; i < 3; ++i) REQUIRE(difference(row_of(got, std::size_t(cols), i), row_of(a.values, std::size_t(cols), std::size_t(ids[i]))) < 1e-6);
        const auto gamma = random_row(std::size_t(cols));
        const Buffer<float> gamma_gpu(gamma);
        Buffer<std::uint32_t> counters(std::vector<std::uint32_t>(64, 5));
        Buffer<float> x1(static_cast<std::size_t>(cols));
        launch_begin(nullptr, {ma, 199, nullptr, counters.data, 64}, {x1.data, gamma_gpu.data, n.data, nullptr, 1e-6f}, cols);
        Row expected(static_cast<std::size_t>(cols));
        q35::rms_norm(row_of(a.values, std::size_t(cols), 199), gamma.data(), 1e-6f, expected.data());
        REQUIRE(difference(n.read(), expected) < 2e-6 && counters.read() == std::vector<std::uint32_t>(64, 0));
        if (cols != 1024) continue;
        const Weights square(type, cols, cols);
        const Buffer<std::uint8_t> square_gpu(square.bytes);
        Buffer<float> y(static_cast<std::size_t>(cols));
        const GemvPart part{{square_gpu.data, cols, type}, y.data};
        launch_gemv(nullptr, &part, 1, one.data, cols, {x1.data, gamma_gpu.data, n.data, counters.data, 1e-6f});
        auto sum = square.times(first);
        for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += a.values[199 * std::size_t(cols) + i];
        REQUIRE(difference(x1.read(), sum) < 2e-6);
        q35::rms_norm(sum, gamma.data(), 1e-6f, expected.data());
        REQUIRE(difference(n.read(), expected) < 3e-6 && counters.read()[0] == 0);
    }
}

// Tiled [M/64, K/32, 64, 32] activations + N8-swizzled GEMM match row-major bit-for-bit, even with NaN canaries in tail rows.
void tiled_prefill_tests() {
    // FF=768 gives 12 GateUp N-tiles (8 + 4), exercising the N8 swizzle group boundary and partial last group, and satisfies Q6_K's 256-elem block.
    constexpr int E = 256, FF = 768;
    const Weights gate(QType::Q4_K, FF, E), up(QType::Q4_K, FF, E), up_alt(QType::Q6_K, FF, E), down(QType::Q6_K, E, FF);
    const Buffer<std::uint8_t> g_gpu(gate.bytes), u_gpu(up.bytes), u_alt_gpu(up_alt.bytes), d_gpu(down.bytes);
    const Matrix mg{g_gpu.data, FF, gate.type}, mu{u_gpu.data, FF, up.type}, mu_alt{u_alt_gpu.data, FF, up_alt.type}, md{d_gpu.data, E, down.type};
    const Buffer<float> gamma(random_row(E));
    auto check_finite_exact = [](const std::vector<float>& a, const std::vector<float>& b) {
        REQUIRE(a.size() == b.size());
        for (const float v : a) REQUIRE(std::isfinite(v));
        REQUIRE(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    };
    auto check_tail_canary = [](const std::vector<_Float16>& buf, int M, int cols) {
        if (M % kTileRows == 0) return;
        const std::size_t last_tile = std::size_t(M / kTileRows), k_steps = std::size_t(cols / 32);
        for (std::size_t ks = 0; ks < k_steps; ++ks) {
            const std::size_t tile_off = (last_tile * k_steps + ks) * std::size_t(kTileRows * 32);
            for (int r = M % kTileRows; r < kTileRows; ++r) {
                for (int c = 0; c < 32; ++c) {
                    std::uint16_t raw = 0;
                    std::memcpy(&raw, &buf[tile_off + std::size_t(r) * 32 + std::size_t(c)], 2);
                    REQUIRE(raw == 0x7e7eu);
                }
            }
        }
    };
    for (const int M : {1, 63, 64, 65, 130}) {
        const std::size_t m_tiles = std::size_t((M + kTileRows - 1) / kTileRows) * kTileRows;
        const auto x_host = random_row(std::size_t(M) * E);
        Buffer<float> x_a(x_host), x_b(x_host);
        Buffer<_Float16> n_a(m_tiles * E), n_b(m_tiles * E);
        Buffer<_Float16> h_a(m_tiles * FF), h_b(m_tiles * FF);
        check(hipMemset(n_b.data, 0x7e, n_b.count * sizeof(_Float16)), "canary n");
        check(hipMemset(h_b.data, 0x7e, h_b.count * sizeof(_Float16)), "canary h");
        Buffer<float> y_a(std::size_t(M) * E), y_b(std::size_t(M) * E);

        // 1. Reference vs Tiled + N8 swizzle (same Gate/Up format -> fused tiled hidden)
        launch_add_norm(nullptr, x_a.data, nullptr, gamma.data, n_a.data, nullptr, M, E, 1e-6f, false);
        launch_swiglu_batch(nullptr, mg, mu, n_a.data, h_a.data, nullptr, M, E, false, false, false);
        const GemmPart pa{md, y_a.data};
        launch_gemm(nullptr, &pa, 1, h_a.data, M, FF, 1 / kHiddenScale, false, false);

        launch_add_norm(nullptr, x_b.data, nullptr, gamma.data, n_b.data, nullptr, M, E, 1e-6f, true);
        launch_swiglu_batch(nullptr, mg, mu, n_b.data, h_b.data, nullptr, M, E, true, true, true);
        const GemmPart pb{md, y_b.data};
        launch_gemm(nullptr, &pb, 1, h_b.data, M, FF, 1 / kHiddenScale, true, true);

        check_finite_exact(y_a.read(), y_b.read());
        check_tail_canary(n_b.read(), M, E);
        check_tail_canary(h_b.read(), M, FF);

        // 2. Mismatched Gate/Up formats (k_join fallback to row-major hidden) with tiled Norm input
        Buffer<float> both_a(std::size_t(M) * 2 * FF), both_b(std::size_t(M) * 2 * FF);
        Buffer<_Float16> hm_a(std::size_t(M) * FF), hm_b(std::size_t(M) * FF);
        Buffer<float> ym_a(std::size_t(M) * E), ym_b(std::size_t(M) * E);
        launch_swiglu_batch(nullptr, mg, mu_alt, n_a.data, hm_a.data, both_a.data, M, E, false, false, false);
        const GemmPart pma{md, ym_a.data};
        launch_gemm(nullptr, &pma, 1, hm_a.data, M, FF, 1 / kHiddenScale, false, false);
        launch_swiglu_batch(nullptr, mg, mu_alt, n_b.data, hm_b.data, both_b.data, M, E, true, false, true);
        const GemmPart pmb{md, ym_b.data};
        launch_gemm(nullptr, &pmb, 1, hm_b.data, M, FF, 1 / kHiddenScale, false, true);
        check_finite_exact(ym_a.read(), ym_b.read());
    }

    // 3. Delta output tiled vs row-major bit-exactness across tail M
    constexpr int kHeads = 8, kKeys = 4, C = (2 * kKeys + kHeads) * kState, W = C + kHeads * kState, D = kHeads * kState;
    const Weights wo(QType::Q4_K, E, D);
    const Buffer<std::uint8_t> wo_gpu(wo.bytes);
    const Matrix mwo{wo_gpu.data, E, wo.type};
    const Buffer<float> conv_g(random_row(C * kTaps, .5f)), shift_g(random_row(kHeads)), rate_g(random_row(kHeads, .05f)), norm_g(random_row(kState));
    for (const int M : {1, 63, 64, 65}) {
        const std::size_t m_tiles = std::size_t((M + kTileRows - 1) / kTileRows) * kTileRows;
        const Buffer<float> raw_g(random_row(std::size_t(M) * W)), ab_g(random_row(std::size_t(M) * 2 * kHeads));
        Buffer<float> st_a(std::size_t(kHeads) * kState * kState), st_b(std::size_t(kHeads) * kState * kState);
        Buffer<float> hi_a(kHistory * C), hi_b(kHistory * C);
        Buffer<std::uint8_t> sc(delta_scratch(kHeads, kKeys, M));
        Buffer<_Float16> mix_a(m_tiles * D), mix_b(m_tiles * D);
        check(hipMemset(mix_b.data, 0x7e, mix_b.count * sizeof(_Float16)), "canary mix");
        Buffer<float> ya(std::size_t(M) * E), yb(std::size_t(M) * E);
        const Delta da{conv_g.data, shift_g.data, rate_g.data, norm_g.data, st_a.data, hi_a.data, kHeads, kKeys, 1e-6f};
        const Delta db{conv_g.data, shift_g.data, rate_g.data, norm_g.data, st_b.data, hi_b.data, kHeads, kKeys, 1e-6f};
        launch_delta_batch(nullptr, da, raw_g.data, ab_g.data, sc.data, mix_a.data, M, 0, false);
        const GemmPart pa{mwo, ya.data};
        launch_gemm(nullptr, &pa, 1, mix_a.data, M, D, 1.f, false, false);
        launch_delta_batch(nullptr, db, raw_g.data, ab_g.data, sc.data, mix_b.data, M, 0, true);
        const GemmPart pb{mwo, yb.data};
        launch_gemm(nullptr, &pb, 1, mix_b.data, M, D, 1.f, true, true);
        check_finite_exact(ya.read(), yb.read());
        check_tail_canary(mix_b.read(), M, D);
    }

    // 4. Full attention output tiled vs row-major bit-exactness across tail M
    constexpr int kAHeads = 4, kAKv = 2, kAD = kAHeads * kHeadDim, kCap = 256;
    const Weights awo(QType::Q4_K, E, kAD);
    const Buffer<std::uint8_t> awo_gpu(awo.bytes);
    const Matrix mawo{awo_gpu.data, E, awo.type};
    Row turns(std::size_t(2 + Rope::kFine) * 64);
    for (int n = 0; n < 2 + Rope::kFine; ++n) for (int j = 0; j < 32; ++j) {
        const double angle = double(n < 2 ? n * Rope::kFine : n - 2) * std::pow(1e7, -2.0 * j / kRopeDims);
        turns[std::size_t(n * 32 + j) * 2] = float(std::cos(angle)), turns[std::size_t(n * 32 + j) * 2 + 1] = float(std::sin(angle));
    }
    const Buffer<float> turns_g(turns), qn_g(random_row(kHeadDim, 2)), kn_g(random_row(kHeadDim, 2));
    for (const int M : {1, 63, 64, 65}) {
        const std::size_t m_tiles = std::size_t((M + kTileRows - 1) / kTileRows) * kTileRows;
        const Buffer<float> qg_g(random_row(std::size_t(M) * kAHeads * 2 * kHeadDim));
        const Buffer<float> k_g(random_row(std::size_t(M) * kAKv * kHeadDim)), v_g(random_row(std::size_t(M) * kAKv * kHeadDim));
        Buffer<_Float16> q_g(std::size_t(M) * kAHeads * kHeadDim);
        const auto cbytes = kvq8::cache_bytes(true, std::size_t(kAKv) * kCap, kHeadDim);
        Buffer<std::uint8_t> kc(cbytes), vc(cbytes);
        const Cache cache{kc.data, vc.data, kCap, kAKv, true};
        const Rope rope{turns_g.data, turns_g.data + std::size_t(2) * 64};
        launch_store(nullptr, {cache, rope, qn_g.data, kn_g.data, qg_g.data, k_g.data, v_g.data, q_g.data, kAHeads, 0, 1e-6f}, M);
        Buffer<_Float16> mix_a(m_tiles * kAD), mix_b(m_tiles * kAD);
        check(hipMemset(mix_b.data, 0x7e, mix_b.count * sizeof(_Float16)), "canary attn");
        Buffer<float> ya(std::size_t(M) * E), yb(std::size_t(M) * E);
        launch_attention_batch(nullptr, {cache, q_g.data, qg_g.data, kAHeads, 0}, mix_a.data, M, false);
        const GemmPart pa{mawo, ya.data};
        launch_gemm(nullptr, &pa, 1, mix_a.data, M, kAD, 1.f, false, false);
        launch_attention_batch(nullptr, {cache, q_g.data, qg_g.data, kAHeads, 0}, mix_b.data, M, true);
        const GemmPart pb{mawo, yb.data};
        launch_gemm(nullptr, &pb, 1, mix_b.data, M, kAD, 1.f, true, true);
        check_finite_exact(ya.read(), yb.read());
        check_tail_canary(mix_b.read(), M, kAD);
    }
}

// The recurrent layer token by token and in batches, against delta_step().
void delta_tests() {
    constexpr int kHeads = 8, kKeys = 4, kTokens = 61, C = (2 * kKeys + kHeads) * kState, W = C + kHeads * kState;
    constexpr float eps = 1e-6f;
    const auto raw = random_row(std::size_t(kTokens) * W, 1.5f), ab = random_row(std::size_t(kTokens) * 2 * kHeads, 2);
    const auto conv = random_row(C * kTaps, .5f), shift = random_row(kHeads), norm = random_row(kState);
    auto rate = random_row(kHeads);
    for (float& v : rate) v = -std::abs(v) * .1f;
    std::vector<Row> exact;
    Row state(std::size_t(kHeads) * kState * kState);
    for (int t = 0; t < kTokens; ++t) {
        Row in(C), out(std::size_t(kHeads) * kState);
        for (int c = 0; c < C; ++c) {
            float v = 0;
            for (int tap = 0; tap < kTaps; ++tap)
                if (const int from = t - (kTaps - 1) + tap; from >= 0) v += conv[std::size_t(c * kTaps + tap)] * raw[std::size_t(from) * W + std::size_t(c)];
            in[std::size_t(c)] = q35::silu(v);
        }
        const auto part = [&](int first) { return std::span(in).subspan(std::size_t(first) * kState, kState); };
        for (int h = 0; h < 2 * kKeys; ++h) q35::l2_norm(part(h), eps);
        for (int h = 0; h < kHeads; ++h) {
            const float* g = &ab[std::size_t(t) * 2 * kHeads];
            Row y(kState);
            q35::delta_step(std::span(state).subspan(std::size_t(h) * kState * kState, kState * kState), part(h % kKeys), part(kKeys + h % kKeys), part(2 * kKeys + h),
                            std::exp(rate[std::size_t(h)] * q35::softplus(g[kHeads + h] + shift[std::size_t(h)])), q35::sigmoid(g[h]), y.data());
            q35::rms_norm(y, norm.data(), eps, y.data());
            for (int i = 0; i < kState; ++i) out[std::size_t(h * kState + i)] = y[std::size_t(i)] * q35::silu(raw[std::size_t(t) * W + std::size_t(C + h * kState + i)]);
        }
        exact.push_back(out);
    }
    const Buffer<float> raw_gpu(raw), ab_gpu(ab), conv_gpu(conv), shift_gpu(shift), rate_gpu(rate), norm_gpu(norm);
    double worst = 0;
    for (const int batch : {1, 2, 5, 16, 17, 61}) {
        Buffer<float> state_gpu(state.size()), history(kHistory * C), one(std::size_t(kHeads) * kState);
        Buffer<_Float16> out(std::size_t(batch) * kHeads * kState);
        Buffer<std::uint8_t> scratch(delta_scratch(kHeads, kKeys, batch));
        const Delta d{conv_gpu.data, shift_gpu.data, rate_gpu.data, norm_gpu.data, state_gpu.data, history.data, kHeads, kKeys, eps};
        for (int t = 0; t < kTokens;) {
            // Batches take turns with single tokens.
            const int M = batch > 1 && t % 3 == 2 ? 1 : std::min(batch, kTokens - t);
            const float *x = raw_gpu.data + std::size_t(t) * W, *g = ab_gpu.data + std::size_t(t) * 2 * kHeads;
            if (M == 1) {
                launch_delta(nullptr, d, x, g, one.data, t);
                expect("linear attention, token " + std::to_string(t), difference(one.read(), exact[std::size_t(t)]), batch == 1 ? 2e-5 : 3e-3);
            } else {
                launch_delta_batch(nullptr, d, x, g, scratch.data, out.data, M, t);
                const auto got = out.read();
                for (int m = 0; m < M; ++m) {
                    const auto error = difference(std::span(got).subspan(std::size_t(m) * kHeads * kState, std::size_t(kHeads) * kState), exact[std::size_t(t + m)]);
                    worst = std::max(worst, error);
                    expect("linear attention, batch of " + std::to_string(batch) + ", token " + std::to_string(t + m), error, 4e-3);
                }
            }
            t += M;
        }
        expect("linear attention, state", difference(state_gpu.read(), state), batch == 1 ? 1e-5 : 2e-3);
    }
    std::cout << "linear attention of batches: relative error up to " << worst << std::endl;
}

// Keys and values through both caches, and both attention kernels.
void attention_tests() {
    constexpr int kLast = 1500, D = kHeadDim;
    constexpr float eps = 1e-6f;
    q35::Config c;
    c.rope_base = 1e7f, c.rope_dims = kRopeDims, c.rope_sections = {11, 11, 10, 0}, c.head_dim = D;
    constexpr int kCoarse = 4;
    Row turns(std::size_t(kCoarse + Rope::kFine) * 64);
    for (int n = 0; n < kCoarse + Rope::kFine; ++n) for (int j = 0; j < 32; ++j) {
        const double angle = double(n < kCoarse ? n * Rope::kFine : n - kCoarse) * std::pow(1e7, -2.0 * j / kRopeDims);
        turns[std::size_t(n * 32 + j) * 2] = float(std::cos(angle)), turns[std::size_t(n * 32 + j) * 2 + 1] = float(std::sin(angle));
    }
    const Buffer<float> turns_gpu(turns);
    const auto q_norm = random_row(D, 2), k_norm = random_row(D, 2);
    const Buffer<float> q_norm_gpu(q_norm), k_norm_gpu(k_norm);
    double worst = 0;
    for (const auto [heads, kv_heads] : {std::pair{4, 2}, {8, 2}, {8, 1}}) for (const bool q8 : {false, true}) {
        const auto k = random_row(std::size_t(kLast) * std::size_t(kv_heads) * D), v = random_row(k.size());
        const auto qg = random_row(std::size_t(kLast) * std::size_t(heads) * 2 * D);
        const auto turned = [&](In x, const Row& gamma, int position) {
            Row y(D);
            q35::rms_norm(x, gamma.data(), eps, y.data());
            q35::rotate(y, c, q35::Position::text(position));
            return y;
        };
        Row keys(k.size()), values(k.size());
        for (int t = 0; t < kLast; ++t) for (int h = 0; h < kv_heads; ++h) {
            const auto at = std::size_t(t * kv_heads + h) * D;
            Row rows[2] = {turned(In(k).subspan(at, D), k_norm, t), Row(v.begin() + std::ptrdiff_t(at), v.begin() + std::ptrdiff_t(at + D))};
            for (int side = 0; side < 2; ++side) {
                float* to = (side ? values : keys).data() + at;
                if (q8) {
                    std::uint8_t one[512];
                    kvq8::store_row(one, 1, D, 0, rows[side].data());
                    kvq8::load_row(one, 1, D, 0, to);
                } else for (int i = 0; i < D; ++i) to[i] = float(_Float16(rows[side][std::size_t(i)]));
            }
        }
        constexpr int cells = (kLast + kCellTile - 1) / kCellTile * kCellTile;
        const auto bytes = kvq8::cache_bytes(q8, std::size_t(kv_heads) * cells, D);
        Buffer<std::uint8_t> k_cache(bytes), v_cache(bytes);
        const Cache cache{k_cache.data, v_cache.data, cells, kv_heads, q8};
        const Buffer<float> k_gpu(k), v_gpu(v), qg_gpu(qg);
        Buffer<_Float16> q(std::size_t(kLast) * std::size_t(heads) * D);
        // Rows go in one at a time, then in batches.
        for (int t = 0; t < kLast;) {
            const int M = t < 9 ? 1 : std::min(300, kLast - t);
            launch_store(nullptr, {cache, {turns_gpu.data, turns_gpu.data + kCoarse * 64}, q_norm_gpu.data, k_norm_gpu.data, qg_gpu.data + std::size_t(t) * std::size_t(heads) * 2 * D,
                                   k_gpu.data + std::size_t(t) * std::size_t(kv_heads) * D, v_gpu.data + std::size_t(t) * std::size_t(kv_heads) * D,
                                   q.data + std::size_t(t) * std::size_t(heads) * D, heads, t, eps}, M);
            t += M;
        }
        Buffer<float> partial(std::size_t(kMaxParts) * std::size_t(heads) * kPartial), out(std::size_t(heads) * D);
        Buffer<std::uint32_t> counters(8);
        const auto exact = [&](int t) {
            Row y(std::size_t(heads) * D);
            for (int h = 0; h < heads; ++h) {
                const auto at = std::size_t(t * heads + h) * 2 * D;
                auto query = turned(In(qg).subspan(at, D), q_norm, t);
                for (float& f : query) f = float(_Float16(f));
                const auto from = std::size_t(h / (heads / kv_heads)) * D;
                std::vector<double> s(std::size_t(t) + 1), sum(D);
                double top = -1e300, total = 0;
                for (int p = 0; p <= t; ++p) {
                    const float* key = &keys[std::size_t(p) * std::size_t(kv_heads) * D + from];
                    for (int i = 0; i < D; ++i) s[std::size_t(p)] += double(query[std::size_t(i)]) * key[i];
                    top = std::max(top, s[std::size_t(p)] /= 16);
                }
                for (int p = 0; p <= t; ++p) {
                    const double w = std::exp(s[std::size_t(p)] - top);
                    total += w;
                    for (int i = 0; i < D; ++i) sum[std::size_t(i)] += w * values[std::size_t(p) * std::size_t(kv_heads) * D + from + std::size_t(i)];
                }
                for (int i = 0; i < D; ++i) y[std::size_t(h * D + i)] = float(sum[std::size_t(i)] / total) * q35::sigmoid(qg[at + D + std::size_t(i)]);
            }
            return y;
        };
        for (const int t : {0, 1, 15, 16, 127, 128, 500, 1499}) {
            launch_attention(nullptr, {cache, q.data + std::size_t(t) * std::size_t(heads) * D, qg_gpu.data + std::size_t(t) * std::size_t(heads) * 2 * D, heads, t}, partial.data,
                             counters.data, out.data);
            expect("attention at " + std::to_string(t), difference(out.read(), exact(t)), 3e-4);
        }
        for (const auto [t, M] : {std::pair{0, 1}, {0, 40}, {100, 200}, {1000, 33}, {1483, 17}}) {
            Buffer<_Float16> many(std::size_t(M) * std::size_t(heads) * D);
            launch_attention_batch(nullptr, {cache, q.data + std::size_t(t) * std::size_t(heads) * D, qg_gpu.data + std::size_t(t) * std::size_t(heads) * 2 * D, heads, t}, many.data, M);
            const auto got = many.read();
            for (int m = 0; m < M; m += m + 9 < M ? 9 : 1) {
                const auto error = difference(std::span(got).subspan(std::size_t(m * heads) * D, std::size_t(heads) * D), exact(t + m));
                worst = std::max(worst, error);
                expect("attention of a batch at " + std::to_string(t + m), error, 2e-3);
            }
        }
    }
    std::cout << "attention of batches: relative error up to " << worst << std::endl;
}

// Routes and experts, wherever the weights are.
void expert_tests() {
    constexpr int E = 1024, kExperts = 200, kTop = 8, kFf = 512, kReal = 12; // Only the first few experts have weights.
    for (const auto type : {QType::Q4_K, QType::IQ4_XS, QType::IQ3_S, QType::Q2_K}) {
        const auto down_type = type == QType::Q4_K ? QType::Q5_K : type == QType::IQ4_XS ? QType::Q8_0 : type == QType::Q2_K ? QType::IQ4_NL : type;
        std::vector<Weights> gate, up, down;
        for (int e = 0; e <= kReal; ++e) gate.emplace_back(type, kFf, E), up.emplace_back(type, kFf, E, .1f), down.emplace_back(down_type, E, kFf);
        Experts x;
        x.up_at = gate[0].bytes.size(), x.down_at = 2 * x.up_at;
        const auto record = x.down_at + down[0].bytes.size();
        x.gate_type = x.up_type = type, x.down_type = down_type;
        const Buffer<std::uint8_t> sg(gate[kReal].bytes), su(up[kReal].bytes), sd(down[kReal].bytes);
        x.shared_gate = {sg.data, kFf, type}, x.shared_up = {su.data, kFf, type}, x.shared_down = {sd.data, E, down_type};
        x.ff = x.shared_ff = kFf, x.top = kTop;
        // Experts 0 to 5 are in VRAM, 6 to 9 in pinned memory, 10 and 11 nowhere.
        Buffer<std::uint8_t> vram(record * 6);
        Pinned<std::uint8_t> ram;
        ram.allocate(record * 6);
        const auto place = [&](std::uint8_t* to, int e) {
            std::ranges::copy(gate[std::size_t(e)].bytes, to), std::ranges::copy(up[std::size_t(e)].bytes, to + x.up_at), std::ranges::copy(down[std::size_t(e)].bytes, to + x.down_at);
        };
        std::vector<std::uint8_t> blob(record * 6);
        for (int e = 0; e < 6; ++e) place(&blob[record * std::size_t(e)], e), place(ram.get() + record * std::size_t(e), 6 + e);
        check(hipMemcpy(vram.data, blob.data(), blob.size(), hipMemcpyHostToDevice), "copy");
        std::vector<std::uint64_t> table(2 * kExperts, kOutside);
        for (int e = 0; e < 6; ++e) table[std::size_t(kExperts + e)] = reinterpret_cast<std::uint64_t>(vram.data + record * std::size_t(e));
        for (int e = 6; e < 10; ++e) table[std::size_t(kExperts + e)] = reinterpret_cast<std::uint64_t>(ram.device() + record * std::size_t(e - 6)) | kOutside;
        const Buffer<std::uint64_t> table_gpu(table);
        Pinned<std::uint64_t> answers;
        answers.allocate(kTop);

        const auto router = random_row(std::size_t(kExperts + 1) * E, .02f);
        const Buffer<float> router_gpu(router);
        const auto expert = [&](int e, In in) {
            auto h = gate[std::size_t(e)].times(in);
            const auto u = up[std::size_t(e)].times(in);
            for (std::size_t i = 0; i < h.size(); ++i) h[i] = q35::silu(h[i]) * u[i];
            return down[std::size_t(e)].times(h);
        };
        // Inputs that prefer the experts with weights.
        constexpr int M = 77;
        auto xs = random_row(std::size_t(M) * E);
        const auto logits_of = [&](In in) {
            Row l(kExperts + 1);
            for (int e = 0; e <= kExperts; ++e) {
                double sum = 0;
                for (int i = 0; i < E; ++i) sum += double(router[std::size_t(e) * E + std::size_t(i)]) * in[std::size_t(i)];
                l[std::size_t(e)] = float(sum);
            }
            return l;
        };
        for (int m = 0; m < M; ++m) for (int e = 0; e < kReal; ++e) if (rng() % 4)
            for (int i = 0; i < E; ++i) xs[std::size_t(m) * E + std::size_t(i)] += 8 * router[std::size_t(e) * E + std::size_t(i)];
        Buffer<float> logits(kExperts + 1), weights(kTop + 1), hidden(std::size_t(kTop + 1) * kFf), rows(std::size_t(kTop + 1) * E), n(E);
        Buffer<std::uint32_t> counters(4);
        Buffer<Pick> picks(kTop);
        Pinned<RouteLog> log;
        log.allocate(1);
        Pinned<Spare> spares;
        spares.allocate(4);
        Pinned<std::int32_t> taken_by;
        taken_by.allocate(4);
        for (int i = 0; i < 4; ++i) taken_by[std::size_t(i)] = -1;
        // One slot of this layer, which it may not take, and one of another.
        spares[0] = {table[kExperts], kOutside, std::uint32_t(kExperts), 1};
        Buffer<std::uint8_t> slot(record);
        spares[1] = {reinterpret_cast<std::uint64_t>(slot.data), kOutside, 7, 0};
        for (int m = 0; m < 5; ++m) {
            const auto in = row_of(xs, E, std::size_t(m));
            const Buffer<float> in_gpu(Row(in.begin(), in.end()));
            const auto l = logits_of(in);
            const auto want = q35::route(In(l).first(kExperts), kTop);
            Router r;
            r.w = router_gpu.data, r.logits = logits.data, r.counter = counters.data, r.picks = picks.data, r.weights = weights.data;
            r.table = table_gpu.data, r.taken = counters.data + 1, r.spares = spares.device(), r.taken_by = taken_by.device(), r.spare_count = 2;
            r.log = log.device(), r.sequence = std::uint32_t(m) + 1, r.layer = 1, r.experts = kExperts, r.top = kTop;
            const auto before = table_gpu.read();
            launch_route(nullptr, r, in_gpu.data, E);
            check(hipStreamSynchronize(nullptr), "route");
            REQUIRE(difference(logits.read(), l) < 2e-6 && log[0].sequence == std::uint32_t(m) + 1);
            const auto w = weights.read();
            REQUIRE(difference(std::span(w).first(kTop), want.weights) < 2e-6 && std::abs(w[kTop] - q35::sigmoid(l[kExperts])) < 1e-6f);
            for (int k = 0; k < kTop; ++k) {
                const int e = want.experts[std::size_t(k)];
                REQUIRE(log[0].ids[k] == e);
                const bool nowhere = before[std::size_t(kExperts + e)] == kOutside;
                REQUIRE((log[0].absent >> k & 1) == unsigned(nowhere));
                if (nowhere) answers[std::size_t(k)] = reinterpret_cast<std::uint64_t>(ram.device() + record * std::size_t(e >= 6 && e < kReal ? e - 6 : 0));
            }
            Buffer<float> sum(E);
            launch_experts_up(nullptr, x, picks.data, answers.device(), in_gpu.data, hidden.data, E);
            launch_experts_down(nullptr, x, picks.data, answers.device(), hidden.data, rows.data, weights.data, E, {sum.data, nullptr, nullptr, counters.data, 1e-6f});
            Row exact(E);
            const auto add = [&](int e, float by) { const auto y = expert(e, in); for (std::size_t i = 0; i < E; ++i) exact[i] += by * y[i]; };
            for (int k = 0; k < kTop; ++k) {
                const int e = want.experts[std::size_t(k)];
                add(e < kReal ? e : 6, want.weights[std::size_t(k)]);
            }
            add(kReal, w[kTop]);
            expect("experts of a token", difference(sum.read(), exact), 5e-6);
        }
        // The slot went to the first expert that was not in VRAM, and holds its record now.
        REQUIRE(taken_by[0] == -1 && taken_by[1] >= kExperts + 6);
        const auto after = table_gpu.read();
        REQUIRE(after[7] == kOutside && after[std::size_t(taken_by[1])] == spares[1].slot);
        const int e = std::min(taken_by[1] - kExperts, kReal);
        std::vector<std::uint8_t> copy(record);
        place(copy.data(), e < kReal ? e : 6);
        REQUIRE(slot.read() == copy);

        // Many tokens. Experts outside of VRAM are left out.
        const Buffer<_Float16> xs_gpu(half(xs));
        const Buffer<float> xs32(xs);
        Buffer<float> many_logits(std::size_t(M) * (kExperts + 1)), many_weights(std::size_t(M) * (kTop + 1)), y(std::size_t(M) * E);
        Buffer<std::int32_t> ids(M * kTop), perm(M * kTop), n_tiles(1), counts(kExperts);
        Buffer<RouteTile> tiles(static_cast<std::size_t>(max_route_tiles(M, kTop, kExperts)));
        Buffer<_Float16> hidden16(std::size_t(M) * kTop * kFf), rows16(std::size_t(M) * kTop * E), shared_hidden(std::size_t(M) * kFf), shared(std::size_t(M) * E);
        launch_router_batch(nullptr, router_gpu.data, xs32.data, many_logits.data, M, E, kExperts + 1);
        launch_topk_batch(nullptr, many_logits.data, ids.data, many_weights.data, M, kExperts, kTop);
        launch_route_build(nullptr, ids.data, M * kTop, kExperts, perm.data, tiles.data, n_tiles.data, counts.data);
        const Buffer<std::uint64_t> here(std::vector<std::uint64_t>(table.begin() + kExperts, table.end()));
        const ExpertBatch b{x, here.data, tiles.data, n_tiles.data, perm.data, max_route_tiles(M, kTop, kExperts), E};
        launch_expert_batch_up(nullptr, b, xs_gpu.data, hidden16.data);
        launch_expert_batch_down(nullptr, b, hidden16.data, rows16.data);
        launch_swiglu_batch(nullptr, x.shared_gate, x.shared_up, xs_gpu.data, shared_hidden.data, nullptr, M, E);
        const GemmPart part{x.shared_down, shared.data, 0, true};
        launch_gemm(nullptr, &part, 1, shared_hidden.data, M, kFf, 1 / kHiddenScale);
        launch_expert_sum(nullptr, rows16.data, shared.data, many_weights.data, y.data, M, E, kTop);
        const auto got = y.read(), got_weights = many_weights.read();
        const auto got_ids = ids.read(), got_counts = counts.read();
        for (int i = 0; i < kExperts; ++i) REQUIRE(got_counts[std::size_t(i)] == std::ranges::count(got_ids, i));
        for (int m = 0; m < M; m += 4) {
            const auto in = row_of(xs, E, std::size_t(m));
            const auto l = logits_of(in);
            const auto want = q35::route(In(l).first(kExperts), kTop);
            expect("weights of a batch", difference(row_of(got_weights, kTop + 1, std::size_t(m)).first(kTop), want.weights), 1e-5);
            Row exact(E);
            const auto add = [&](int e, float by) { const auto one = expert(e, in); for (std::size_t i = 0; i < E; ++i) exact[i] += by * one[i]; };
            for (int k = 0; k < kTop; ++k) {
                REQUIRE(got_ids[std::size_t(m * kTop + k)] == want.experts[std::size_t(k)]);
                if (want.experts[std::size_t(k)] < 6) add(want.experts[std::size_t(k)], want.weights[std::size_t(k)]);
            }
            add(kReal, q35::sigmoid(l[kExperts]));
            expect("experts of a batch", difference(row_of(got, E, std::size_t(m)), exact), 2e-3);
        }
    }
}

// ---- Models ----

struct Score { double most = 0, cosine = 0; bool same = false; };
Score compare(In a, In b) {
    double ab = 0, aa = 0, bb = 0;
    Score s;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ab += double(a[i]) * b[i], aa += double(a[i]) * a[i], bb += double(b[i]) * b[i];
        s.most = std::max(s.most, std::abs(double(a[i]) - b[i]));
    }
    s.cosine = ab / std::sqrt(aa * bb);
    s.same = std::ranges::max_element(a) - a.begin() == std::ranges::max_element(b) - b.begin();
    return s;
}
struct Total {
    double most = 0, cosine = 1;
    double apart = 0; // Sum of 1 - cosine.
    int same = 0, count = 0;
    double mean() const { return apart / count; }
    void add(const Score& s) {
        if (setting("MOFU_QWEN35_TEST_VERBOSE", 0)) std::cout << "  row " << count << ": " << s.most << ", cosine " << s.cosine << (s.same ? "" : ", another top-1") << '\n';
        most = std::max(most, s.most), cosine = std::min(cosine, s.cosine), apart += 1 - s.cosine, same += s.same, ++count;
    }
    void print(const std::string& what) const {
        std::cout << what << ": " << count << " rows, max abs difference " << most << ", cosine " << cosine << " or higher, mean " << 1 - mean() << ", top-1 " << same << "/" << count << std::endl;
    }
};

struct Loaded {
    std::unique_ptr<ModelBackend> backend;
    std::unique_ptr<Session> session;
};
Qwen35Plan plan_for(const WeightIndex& w, int primary, int secondary, unsigned context) {
    UserRequest u;
    u.primary = primary;
    u.secondary = secondary;
    u.context = context;
    const auto plan = make_plan(hardware(), nullptr, w, u);
    if (!plan.runnable) throw std::runtime_error(plan.rationale.empty() ? "the model does not fit" : plan.rationale.back());
    return std::get<Qwen35Plan>(plan.backend);
}
Loaded load(const WeightIndex& w, const Qwen35Plan& plan) {
    InferenceOptions o;
    o.threads = 16;
    Loaded out;
    out.backend = qwen35_backend(o, plan);
    out.backend->load(w, {});
    out.session = out.backend->create_session(plan.context);
    return out;
}

void model_tests(const fs::path& path, int primary, int secondary) {
    const auto w = inspect(path);
    const auto tokenizer = Tokenizer::load(path);
    std::string text = "<|im_start|>user\nThe quick brown fox jumps over the lazy dog. Prime numbers: 2, 3, 5, 7, 11, 13. ";
    while (tokenizer.encode(text, false).size() < 1400)
        text += "In 1969 the crew of Apollo " + std::to_string(rng() % 1000) + " wrote: x = " + std::to_string(rng() % 100000) + "; 한국어 문장도 있다. ";
    const auto ids = tokenizer.encode(text, false);
    const std::span all(ids);
    const bool moe = w.model.architecture == "qwen35moe";
    std::cout << "\n" << path.filename().string() << std::endl;

    const bool full = setting("MOFU_QWEN35_TEST_FULL", 0) != 0;
    Loaded one;
    std::size_t vocab = 0;
    // Products in FP16 against the bounds of the control, then once more with the FP8 inputs of the default.
    struct Mode { bool q8, fp8; };
    const std::vector<Mode> modes = full ? std::vector<Mode>{{false, false}, {true, false}, {true, true}} : std::vector<Mode>{{true, false}, {true, true}};
    for (const auto [q8, fp8] : modes) {
        const std::string cache = std::string(q8 ? "Q8_0 cache, " : "FP16 cache, ") + (fp8 ? "FP8 products, " : "");
        one = {};
        _putenv_s("MOFU_QWEN35_KV_Q8", q8 ? "1" : "0");
        _putenv_s("MOFU_QWEN35_FP8", fp8 ? "1" : "0");
        one = load(w, plan_for(w, primary, -1, 4096));
        auto& s = *one.session;
        vocab = one.backend->vocab();
        const std::size_t long_prompt = full ? (moe ? 130 : 257) : 65, stepped = full ? 40 : 12;
        const auto exact = q35::Reference(w, {16, q8}).forward(all.first(long_prompt), true);
        Row got(vocab);
        // Batches use FP16, whose rounding errors grow through the layers, far more for some tokens than for others. So does
        // the control: the reference with its matrix products in FP16, on the same rows.
        const auto rounded = q35::Reference(w, {16, q8, true}).forward(all.first(long_prompt), true);
        struct { Total gpu, control; } steps, prompts, after;
        const auto look = [&](auto& t, std::size_t i) {
            t.gpu.add(compare(got, row_of(exact, vocab, i)));
            t.control.add(compare(row_of(rounded, vocab, i), row_of(exact, vocab, i)));
        };
        const auto print = [&](const auto& t, const char* what) { t.gpu.print(cache + what), t.control.print("  the control on these rows"); };
        for (std::size_t i = 0; i < stepped; ++i) s.decode(ids[i], got), look(steps, i);
        print(steps, "decode");
        for (const std::size_t n : {2, 5, 17, 18, 33, 64, 65, 100, 128, 129, 130, 200, 256, 257}) {
            if (n > long_prompt) continue;
            s.reset();
            s.prefill(all.first(n), got);
            look(prompts, n - 1);
        }
        print(prompts, "prefill");
        // Prompts in pieces of 1, 17, 128 and 256 tokens, then single tokens behind them.
        for (const std::size_t piece : {1, 17, 128, 256}) {
            if (piece >= long_prompt - 8) continue;
            s.reset();
            const auto end = std::min<std::size_t>(piece == 1 ? (full ? 24 : 12) : long_prompt - 8, long_prompt - 8);
            for (std::size_t at = 0; at < end; at += piece) s.prefill(all.subspan(at, std::min(piece, end - at)), got);
            look(after, end - 1);
            for (std::size_t i = end; i < end + 8; ++i) s.decode(ids[i], got), look(after, i);
        }
        print(after, "prefill in pieces, then decode");
        REQUIRE(steps.gpu.mean() < steps.control.mean() + 1e-5 && steps.gpu.same == steps.gpu.count);
        for (const auto* t : {&prompts, &after})
            if (!fp8) REQUIRE(std::sqrt(t->gpu.mean()) < 4 * std::sqrt(t->control.mean()) + .003 && t->gpu.same + 2 >= t->control.same);
            // E4M3 keeps three bits of mantissa: about ten times the error of FP16 (9B: cosine 0.9977 or higher, mean 0.9991).
            else REQUIRE(t->gpu.cosine > (moe ? .98 : .99) && t->gpu.mean() < (moe ? 1e-2 : 2.5e-3) && t->gpu.same + 2 >= t->control.same);
    }
    auto& s = *one.session;

    // A prompt over several chunks of attention tiles, whole and by the token.
    Row whole(vocab), parts(vocab), again(vocab);
    s.reset();
    s.prefill(all.first(1300), whole);
    s.reset();
    REQUIRE(s.prefill_context(all.first(601)));
    s.save_prefix_checkpoint();
    s.prefill(all.subspan(600, 700), parts);
    Total pieces;
    pieces.add(compare(whole, parts));
    s.reset();
    s.prefill(all.first(1290), parts);
    for (std::size_t i = 1290; i < 1300; ++i) s.decode(ids[i], parts);
    pieces.add(compare(whole, parts));
    pieces.print("1300 tokens at once, in two pieces and with ten single ones");
    // A router may choose another expert for a tiny difference, as the control above does.
    REQUIRE(moe ? pieces.cosine > .85 : pieces.cosine > .99 && pieces.same == 2);

    // Going back to a checkpoint gives the same bits again.
    s.reset();
    REQUIRE(s.prefill_context(all.first(301)));
    s.save_prefix_checkpoint();
    s.prefill(all.subspan(300, 500), whole);
    s.prefill(all.subspan(800, 300), parts);
    REQUIRE(s.rewind_prefix(799) == 300 && s.committed_tokens().size() == 300);
    s.prefill(all.subspan(300, 500), again);
    REQUIRE(!std::memcmp(whole.data(), again.data(), vocab * 4));
    s.save_prefix_checkpoint();
    s.decode(ids[800], whole);
    s.decode(ids[801], parts);
    REQUIRE(s.rewind_prefix(802) == 802 && s.rewind_prefix(801) == 800);
    s.decode(ids[800], again);
    REQUIRE(!std::memcmp(whole.data(), again.data(), vocab * 4));
    s.decode(ids[801], again);
    REQUIRE(!std::memcmp(parts.data(), again.data(), vocab * 4));
    REQUIRE(s.rewind_prefix(200) == 0);
    std::cout << "rewound prefixes give the same bits" << std::endl;

    // Greedy text, which the second run repeats bit for bit, wherever the experts are, and so do two GPUs.
    const auto generate = [&](Session& session, std::vector<Row>& rows) {
        std::vector<std::int32_t> chosen;
        session.reset();
        Row logits(vocab);
        session.prefill(all.first(300), logits);
        for (int i = 0; i < 24; ++i) {
            rows.push_back(logits);
            chosen.push_back(std::int32_t(std::ranges::max_element(logits) - logits.begin()));
            session.decode(chosen.back(), logits);
        }
        return chosen;
    };
    std::vector<Row> rows, second;
    const auto chosen = generate(s, rows);
    s.reset();
    s.prefill(all.first(300), again);
    REQUIRE(again == rows[0]);
    for (std::size_t i = 0; i + 1 < chosen.size(); ++i) REQUIRE(s.decode_greedy(chosen[i]) == chosen[i + 1]);
    const auto same_bits = [&](const char* what, Qwen35Plan plan) {
        plan.prefill_chunk = plan.checkpoint_interval = 512, plan.checkpoint_slots = 4;
        one = load(w, plan);
        second.clear();
        const auto other = generate(*one.session, second);
        Total t;
        for (std::size_t i = 0; i < rows.size(); ++i) t.add(compare(second[i], rows[i]));
        t.print(what);
        REQUIRE(other == chosen && t.most == 0);
        // Snapshots that a long prompt leaves on its way.
        auto& session = *one.session;
        session.reset();
        session.prefill(all.first(1300), whole);
        for (const std::size_t back : {1024, 512}) {
            REQUIRE(session.rewind_prefix(back + 200) == back);
            session.prefill(all.subspan(back, 1300 - back), again);
            REQUIRE(!std::memcmp(whole.data(), again.data(), vocab * 4));
        }
    };
    one = {}; // A plan counts the free memory.
    if (moe) { // Little room for experts, and less RAM than they need.
        auto plan = plan_for(w, primary, -1, 4096);
        plan.ranks[0].expert_bytes = Bytes(4) << 30;
        plan.host_pinned_bytes = Bytes(8) << 30;
        same_bits("experts read from the file, and the usual placement", plan);
    } else {
        auto plan = plan_for(w, primary, -1, 4096);
        plan.host_layers = 5, plan.host_embedding = true;
        plan.ranks[0].first_layer += 5, plan.ranks[0].layers -= 5;
        same_bits("five layers in RAM, and all in VRAM", plan);
    }
    one = {};
    if (secondary < 0 || !setting("MOFU_QWEN35_TEST_DUAL", 1)) {
        std::cout << "one GPU only" << std::endl;
        return;
    }
    same_bits("two GPUs and one", plan_for(w, primary, secondary, 4096));
}
} // namespace

int main() try {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || !count) {
        std::cout << "no GPU, skipped\n";
        return 77;
    }
    const int primary = setting("MOFU_QWEN35_TEST_GPU", count > 1 ? 1 : 0);
    check(hipSetDevice(primary), "select the GPU");
    matrix_tests();
    delta_tests();
    attention_tests();
    expert_tests();
    tiled_prefill_tests();
    std::cout << "kernels agree with the CPU" << std::endl;
    if (setting("MOFU_QWEN35_TEST_KERNELS", 0)) return 0;
    int models = 0;
    for (const auto& [variable, usual] : {std::pair{"MOFU_QWEN35_DENSE_GGUF", "Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"},
                                          std::pair{"MOFU_QWEN35_MOE_GGUF", "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf"}}) {
        const char* named = std::getenv(variable);
        const fs::path path = named && *named ? fs::path(named) : usual_model(usual);
        std::error_code ec;
        if (!fs::is_regular_file(path, ec)) {
            std::cout << "no file " << path.string() << ", skipped" << std::endl;
            continue;
        }
        model_tests(path, primary, count > 1 ? 1 - primary : -1);
        ++models;
    }
    if (!models) return 77;
    std::cout << "qwen35 gpu tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "qwen35 gpu test: " << e.what() << '\n';
    return 1;
}
