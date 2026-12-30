// Inkling-2-Mini on the GPU: kernels against the CPU, then the released model against the FP32 reference.
// Exit code 77 (skipped) without a GPU or the model file.
//
//   MOFU_INKLING_GGUF         the model, if it is not in D:/llm-models
//   MOFU_INKLING_TEST_GPU     HIP ordinal of the first GPU (default 1, or 0 with a single GPU)
//   MOFU_INKLING_TEST_TOKENS  prompt length against the reference (default 17; every token costs it about 0.3 s)
//   MOFU_INKLING_TEST_DUAL    0 leaves the second GPU out
#include "../backends/inkling2/backend.hpp"
#include "../backends/inkling2/experts_cpu.hpp"
#include "../backends/inkling2/host.hpp"
#include "../backends/inkling2/kernels.hpp"
#include "../backends/inkling2/reference.hpp"
#include "../backends/muse_glimmer/kv_q8.hpp"

#include <rdna4/hardware.hpp>
#include <rdna4/tokenizer.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#ifndef _WIN32
// POSIX stand-in for the MSVC CRT call; overwrite like _putenv_s.
static int _putenv_s(const char* name, const char* value) { return setenv(name, value, 1); }
#endif

using namespace rdna4;
using namespace rdna4::inkling2;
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
    explicit Buffer(std::size_t n) : count(n) { check(hipMalloc(&data, n * sizeof(T)), "allocate"); }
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

// Random weights with every kind of scale: zero, subnormal, normal and the NaN code.
std::vector<std::uint8_t> random_matrix(bool nvfp4, std::size_t rows, std::size_t cols) {
    std::vector<std::uint8_t> out(rows * (nvfp4 ? cols / 64 * 36 : cols / 32 * 34));
    for (auto& b : out) b = std::uint8_t(rng());
    if (nvfp4) for (std::size_t i = 0; i < out.size(); i += 36) for (int s = 0; s < 4; ++s) out[i + s] = rng() % 16 ? 24 + rng() % 24 : std::uint8_t(rng() % 2 ? rng() % 9 : 127);
    else for (std::size_t i = 0; i < out.size(); i += 34) {
        const std::uint16_t scale = 0x1000 + rng() % 0x600;
        std::memcpy(&out[i], &scale, 2);
    }
    return out;
}
struct Error { double most = 0, relative = 0; };
template<class A, class B> Error difference(const A& a, const B& b) {
    REQUIRE(a.size() == b.size());
    double sum = 0, all = 0, most = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        sum += d * d, all += double(b[i]) * b[i], most = std::max(most, std::abs(d));
    }
    return {most, std::sqrt(sum / all)};
}

void expert_tests() {
    using namespace gpu;
    constexpr int E = 3; // Experts in the test; the IDs below stay under it.
    for (const bool nvfp4 : {true, false}) {
        const auto up = random_matrix(nvfp4, E * 2 * kFf, kHidden), down = random_matrix(nvfp4, E * kHidden, kFf);
        const std::size_t up_bytes = up.size() / E, down_bytes = down.size() / E;
        const Buffer<std::uint8_t> up_gpu(up), down_gpu(down);
        const auto x = random_row(kHidden);
        const Buffer<float> x_gpu(x);
        Row up_scale(kExperts, 1), down_scale(kExperts, 1);
        if (nvfp4) for (int e = 0; e < kExperts; ++e) up_scale[e] = .5f + .37f * float(e), down_scale[e] = 1.5f - .21f * float(e);
        const Buffer<float> up_scale_gpu(up_scale), down_scale_gpu(down_scale);
        std::vector<ExpertRef> refs(kExperts);
        for (int e = 0; e < E; ++e) refs[e] = {up_gpu.data + e * up_bytes, down_gpu.data + e * down_bytes};
        const Buffer<ExpertRef> refs_gpu(refs);
        const std::vector<std::int32_t> ids{2, 0, 1, 1, 0, 2, 2, 0};
        const Buffer<std::int32_t> ids_gpu(ids);
        Buffer<float> hidden(kActive * kFf), out(kActive * kHidden);
        const ExpertArgs a{refs_gpu.data, ids_gpu.data, up_scale_gpu.data, down_scale_gpu.data, nvfp4};
        launch_expert_up(nullptr, a, x_gpu.data, hidden.data);
        launch_expert_down(nullptr, a, hidden.data, out.data);
        const auto h = hidden.read(), y = out.read();
        for (int k = 0; k < kActive; ++k) {
            const int e = ids[k];
            Row exact(kHidden);
            const auto type = nvfp4 ? kNVFP4 : kQ8_0;
            run_expert({type, kHidden, 2 * kFf, 1, up.data() + e * up_bytes}, {type, kFf, kHidden, 1, down.data() + e * down_bytes},
                       up_scale[e], down_scale[e], x, 4, 25, exact);
            const auto error = difference(std::span(y).subspan(k * kHidden, kHidden), exact);
            REQUIRE(error.relative < 2e-6);
            for (const auto isa : {ExpertIsa::Scalar, ExpertIsa::Avx2, ExpertIsa::Avx512}) {
                if (isa > best_expert_isa()) continue;
                Row lanes(lane_floats(nvfp4, kHidden)), wide(2 * kFf), mine(kFf), result(kHidden);
                to_lanes(nvfp4, x.data(), kHidden, lanes.data());
                lane_gemv(isa, {up.data() + e * up_bytes, nvfp4, kHidden, up_scale[e]}, 0, 2 * kFf, lanes.data(), wide.data());
                lane_situ(isa, wide.data(), wide.data() + kFf, mine.data(), kFf);
                REQUIRE(!std::memcmp(mine.data(), h.data() + k * kFf, kFf * 4));
                to_lanes(nvfp4, mine.data(), kFf, lanes.data());
                lane_gemv(isa, {down.data() + e * down_bytes, nvfp4, kFf, down_scale[e]}, 0, kHidden, lanes.data(), result.data());
                REQUIRE(!std::memcmp(result.data(), y.data() + k * kHidden, kHidden * 4));
            }
        }

        // The same experts for many tokens, in FP16 on the matrix units.
        constexpr int M = 77;
        const auto rows = random_row(std::size_t(M) * kHidden);
        const Buffer<_Float16> rows_gpu(half(rows));
        std::vector<std::int32_t> many(M * kActive);
        for (auto& e : many) e = rng() % 8 ? 0 : 1 + rng() % 4; // One long group, and experts without weights.
        const Buffer<std::int32_t> many_gpu(many);
        Buffer<std::int32_t> perm(many.size()), n_tiles(1), counts(kExperts);
        Buffer<RouteTile> tiles(max_route_tiles(M));
        Buffer<_Float16> hidden16(many.size() * kFf);
        Buffer<float> wide(many.size() * kHidden);
        check(hipMemset(wide.data, 0, wide.count * 4), "clear");
        launch_route_build(nullptr, many_gpu.data, M, perm.data, tiles.data, n_tiles.data, counts.data);
        launch_expert_batch_up(nullptr, a, tiles.data, n_tiles.data, perm.data, rows_gpu.data, hidden16.data, M);
        launch_expert_batch_down(nullptr, a, tiles.data, n_tiles.data, perm.data, hidden16.data, wide.data, M);
        const auto got = wide.read();
        const auto n = counts.read();
        for (int e = 0; e < kExperts; ++e) REQUIRE(n[e] == std::ranges::count(many, e));
        for (std::size_t r = 0; r < many.size(); r += 5) {
            const int e = many[r];
            const auto row = std::span(got).subspan(r * kHidden, kHidden);
            if (e >= E) {
                REQUIRE(std::ranges::all_of(row, [](float v) { return v == 0; }));
                continue;
            }
            Row exact(kHidden);
            const auto type = nvfp4 ? kNVFP4 : kQ8_0;
            run_expert({type, kHidden, 2 * kFf, 1, up.data() + e * up_bytes}, {type, kFf, kHidden, 1, down.data() + e * down_bytes},
                       up_scale[e], down_scale[e], In(rows).subspan(r / kActive * kHidden, kHidden), 4, 25, exact);
            REQUIRE(difference(row, exact).relative < 1e-3);
        }
    }
}

// The routes of a batch by expert: the same lists as a stable sort on the CPU, for every size of a prefill chunk.
void route_tests() {
    using namespace gpu;
    std::mt19937 draw(20261229); // Its own: the prompts of the model tests stay the same.
    for (const int M : {1, 3, 77, 128, 1000, 2048, 4096}) {
        std::vector<std::int32_t> ids(std::size_t(M) * kActive);
        for (int m = 0; m < M; ++m) { // Eight different experts per token, some of them much more often than others.
            std::vector<int> all(kExperts);
            for (int e = 0; e < kExperts; ++e) all[std::size_t(e)] = e;
            for (int k = 0; k < kActive; ++k) {
                const int pick = draw() % 2 ? k + int(draw() % 12) : k + int(draw() % std::uint32_t(kExperts - k));
                std::swap(all[std::size_t(k)], all[std::size_t(pick)]);
                ids[std::size_t(m) * kActive + std::size_t(k)] = all[std::size_t(k)];
            }
        }
        std::vector<std::int32_t> perm, counts(kExperts);
        std::vector<RouteTile> tiles;
        for (int e = 0; e < kExperts; ++e) {
            const int first = int(perm.size());
            for (std::size_t r = 0; r < ids.size(); ++r) if (ids[r] == e) perm.push_back(std::int32_t(r));
            counts[std::size_t(e)] = int(perm.size()) - first;
            for (int r = 0; r < counts[std::size_t(e)]; r += kTileRows) tiles.push_back({e, first + r, std::min(kTileRows, counts[std::size_t(e)] - r), 0});
        }
        const Buffer<std::int32_t> ids_gpu(ids);
        Buffer<std::int32_t> perm_gpu(ids.size()), n_tiles(1), counts_gpu(kExperts);
        Buffer<RouteTile> tiles_gpu(max_route_tiles(M));
        launch_route_build(nullptr, ids_gpu.data, M, perm_gpu.data, tiles_gpu.data, n_tiles.data, counts_gpu.data);
        REQUIRE(perm_gpu.read() == perm);
        REQUIRE(counts_gpu.read() == counts);
        REQUIRE(n_tiles.read()[0] == int(tiles.size()));
        const auto got = tiles_gpu.read();
        REQUIRE(!std::memcmp(got.data(), tiles.data(), tiles.size() * sizeof(RouteTile)));
    }
}

void matrix_tests() {
    using namespace gpu;
    // Every weight format and width, decode and prefill.
    struct Case { GgmlType type; Packed packed; int rows, cols; };
    for (const auto& c : {Case{kQ8_0, Packed::Q8_0, 384, 2304}, {kQ8_0, Packed::Q8_0, 200, 3072}, {kNVFP4, Packed::Nvfp4, 130, 1152},
                          {kBF16, Packed::Bf16, 24, 2304}, {kF32, Packed::F32, 64, 4608}, {kF32, Packed::F32, 300, 64}, {kF32, Packed::F32, 1024, 16}}) {
        std::vector<std::uint8_t> w;
        if (c.type == kNVFP4 || c.type == kQ8_0) w = random_matrix(c.type == kNVFP4, c.rows, c.cols);
        else {
            const auto v = random_row(std::size_t(c.rows) * c.cols, .1f);
            w.resize(v.size() * (c.type == kF32 ? 4 : 2));
            if (c.type == kF32) std::memcpy(w.data(), v.data(), w.size());
            else for (std::size_t i = 0; i < v.size(); ++i) std::memcpy(&w[2 * i], reinterpret_cast<const char*>(&v[i]) + 2, 2);
        }
        const Matrix m{c.type, std::size_t(c.cols), std::size_t(c.rows), 1, w.data()};
        constexpr int M = 71;
        const auto x = random_row(std::size_t(M) * c.cols);
        const Buffer<std::uint8_t> w_gpu(w);
        const Buffer<_Float16> x_gpu(half(x));
        Buffer<float> y(std::size_t(M) * c.rows);
        const GemmPart part{w_gpu.data, x_gpu.data, y.data, c.rows};
        launch_gemm(nullptr, c.packed, &part, 1, M, c.cols);
        const auto got = y.read();
        Row exact(c.rows);
        for (int r = 0; r < M; ++r) {
            multiply(m, In(x).subspan(std::size_t(r) * c.cols, c.cols), exact);
            REQUIRE(difference(std::span(got).subspan(std::size_t(r) * c.rows, c.rows), exact).relative < 1e-3);
        }
        if (c.cols < 2304 || c.cols > 3072 || c.type == kF32) continue;
        const Buffer<float> one(Row(x.begin(), x.begin() + c.cols));
        Buffer<float> z(c.rows);
        const GemvPart v{w_gpu.data, one.data, z.data, c.rows, c.type == kBF16 ? kWeightBf16 : kWeightQ8};
        launch_gemv(nullptr, &v, 1, c.cols);
        multiply(m, In(x).first(c.cols), exact);
        REQUIRE(difference(z.read(), exact).relative < 2e-6);
    }
}

// Convolution, clipping and storage of keys and values, over a ring that wraps.
void cache_tests() {
    using namespace gpu;
    constexpr int kCells = 11, kTokens = 14;
    const auto k = random_row(kTokens * kKv, 5), v = random_row(kTokens * kKv), taps = random_row(kTokens * kKvHeads * kTaps, .2f);
    const auto conv = random_row(kKv * kTaps, .2f), q = random_row(kTokens * kQ, 3), rel = random_row(kTokens * kRel, 3);
    const auto q_clip = random_row(kQ), rel_clip = random_row(kRel);
    const Buffer<float> k_gpu(k), v_gpu(v), taps_gpu(taps), conv_gpu(conv), q_clip_gpu(q_clip), rel_clip_gpu(rel_clip);
    for (const bool q8 : {true, false}) for (const bool full : {true, false}) for (const int batch : {1, 5}) {
        const auto bytes = kvq8::cache_bytes(q8, kKvHeads * kCells, kHeadDim);
        Buffer<float> q_gpu(q), rel_gpu(rel), past_k(kHistory * kKv), past_v(kHistory * kKv);
        Buffer<std::uint8_t> keys(bytes), values(bytes);
        for (int at = 0; at < kTokens; at += batch) {
            const int M = std::min(batch, kTokens - at);
            KvArgs a;
            a.q = q_gpu.data + at * kQ, a.rel = rel_gpu.data + at * kRel, a.k = k_gpu.data + at * kKv, a.v = v_gpu.data + at * kKv;
            if (full) a.k_taps = a.v_taps = taps_gpu.data + at * kKvHeads * kTaps;
            a.k_conv = a.v_conv = conv_gpu.data;
            a.k_history = past_k.data, a.v_history = past_v.data;
            a.q_clip = q_clip_gpu.data, a.rel_clip = rel_clip_gpu.data;
            a.k_cache = keys.data, a.v_cache = values.data;
            a.q8 = q8, a.cells = kCells, a.position = at;
            a.eps = 1e-6f, a.limit = 22.627416610717773f, a.rel_limit = 8;
            if (full) a.tau_alpha = .1f, a.tau_floor = 4;
            launch_kv(nullptr, a, M);
            const HistoryCopy copies[4] = {{a.k, past_k.data, kKv}, {a.v, past_v.data, kKv}};
            launch_save_history(nullptr, copies, 2, M, at);
        }
        const auto got_k = keys.read(), got_v = values.read();
        const auto got_q = q_gpu.read(), got_rel = rel_gpu.read();
        Row history[2] = {Row(3 * kKv), Row(3 * kKv)};
        std::size_t other = 0;
        for (int t = 0; t < kTokens; ++t) for (int kind = 0; kind < 2; ++kind) {
            Row out(kKv);
            short_conv(In(kind ? v : k).subspan(t * kKv, kKv), conv, full ? In(taps).subspan(t * kKvHeads * kTaps, kKvHeads * kTaps) : In{}, kTaps, history[kind], out);
            if (t < kTokens - kCells) continue;
            for (int h = 0; h < kKvHeads; ++h) {
                Row x(kHeadDim), stored(kHeadDim), expected(kHeadDim);
                if (kind) rms_norm(In(out).subspan(h * kHeadDim, kHeadDim), {}, 1e-6f, x);
                else clip_l2(In(out).subspan(h * kHeadDim, kHeadDim), {}, 22.627416610717773f, x);
                const auto cell = std::size_t(h * kCells + t % kCells);
                if (q8) {
                    std::vector<std::uint8_t> one(kvq8::cache_bytes(true, 1, kHeadDim));
                    kvq8::store_row(one.data(), 1, kHeadDim, 0, x.data());
                    kvq8::load_row(one.data(), 1, kHeadDim, 0, expected.data());
                    kvq8::load_row((kind ? got_v : got_k).data(), kKvHeads * kCells, kHeadDim, cell, stored.data());
                } else for (int i = 0; i < kHeadDim; ++i) {
                    std::uint16_t half;
                    std::memcpy(&half, (kind ? got_v : got_k).data() + (cell * kHeadDim + i) * 2, 2);
                    stored[i] = kvq8::fp16_decode(half), expected[i] = kvq8::fp16_decode(kvq8::fp16_encode(x[i]));
                }
                for (int i = 0; i < kHeadDim; ++i) other += stored[i] != expected[i];
                REQUIRE(difference(stored, expected).relative < 5e-3);
            }
        }
        REQUIRE(other < kCells * 2 * kKv / 100); // Rounding may fall to the other side for a few.
        for (int t = 0; t < kTokens; ++t) {
            const float tau = full ? position_tau(t, 4, .1f) : 1;
            Row x(kHeadDim), r(kRelDim);
            for (int h = 0; h < kHeads; ++h) {
                clip_l2(In(q).subspan((t * kHeads + h) * kHeadDim, kHeadDim), In(q_clip).subspan(h * kHeadDim, kHeadDim), 22.627416610717773f, x);
                clip_l2(In(rel).subspan((t * kHeads + h) * kRelDim, kRelDim), In(rel_clip).subspan(h * kRelDim, kRelDim), 8, r);
                for (float& f : x) f *= tau;
                for (float& f : r) f *= tau;
                REQUIRE(difference(In(got_q).subspan((t * kHeads + h) * kHeadDim, kHeadDim), x).relative < 1e-6);
                REQUIRE(difference(In(got_rel).subspan((t * kHeads + h) * kRelDim, kRelDim), r).relative < 1e-6);
            }
        }
    }
}

// Both attention kernels against attend(), over the end of the sliding window, wrapped rings and long contexts.
void attention_tests() {
    using namespace gpu;
    constexpr int kLast = 2600;
    const auto keys = random_row(std::size_t(kLast) * kKv, 1), vals = random_row(std::size_t(kLast) * kKv);
    const auto rel_bias = random_row(kRelExtent * kRelDim, .5f);
    const Buffer<float> rel_bias_gpu(rel_bias);
    double worst = 0;
    for (const bool q8 : {false, true}) {
        Row stored[2] = {Row(keys.size()), Row(keys.size())};
        for (int kind = 0; kind < 2; ++kind) for (std::size_t r = 0; r < std::size_t(kLast) * kKvHeads; ++r) {
            const float* x = (kind ? vals : keys).data() + r * kHeadDim;
            float* y = stored[kind].data() + r * kHeadDim;
            if (q8) {
                std::uint8_t one[512];
                kvq8::store_row(one, 1, kHeadDim, 0, x);
                kvq8::load_row(one, 1, kHeadDim, 0, y);
            } else for (int i = 0; i < kHeadDim; ++i) y[i] = kvq8::fp16_decode(kvq8::fp16_encode(x[i]));
        }
        struct Case { int position, M; bool full; };
        for (const auto& c : {Case{0, 1, false}, Case{0, 40, false}, Case{30, 3, true}, Case{1022, 1, false}, Case{1023, 1, false},
                              Case{1024, 1, false}, Case{1025, 1, false}, Case{1023, 1, true}, Case{1024, 1, true}, Case{1025, 1, true},
                              Case{900, 256, false}, Case{900, 256, true}, Case{1015, 20, false}, Case{2300, 200, false},
                              Case{2300, 200, true}, Case{2599, 1, true}, Case{2599, 1, false}}) {
            const int cells = c.full ? kLast + 7 : 1024 + 256 + 8;
            const auto bytes = kvq8::cache_bytes(q8, kKvHeads * cells, kHeadDim);
            std::vector<std::uint8_t> blob[2] = {std::vector<std::uint8_t>(bytes), std::vector<std::uint8_t>(bytes)};
            // The ring as it is when the batch is attended: all its rows are in, over the oldest ones.
            for (int t = std::max(0, c.position + c.M - cells); t < c.position + c.M; ++t) for (int h = 0; h < kKvHeads; ++h) for (int kind = 0; kind < 2; ++kind) {
                const float* x = (kind ? vals : keys).data() + (std::size_t(t) * kKvHeads + h) * kHeadDim;
                const auto cell = std::size_t(h) * cells + t % cells;
                if (q8) kvq8::store_row(blob[kind].data(), std::size_t(kKvHeads) * cells, kHeadDim, cell, x);
                else for (int i = 0; i < kHeadDim; ++i) {
                    const std::uint16_t half = kvq8::fp16_encode(x[i]);
                    std::memcpy(blob[kind].data() + (cell * kHeadDim + i) * 2, &half, 2);
                }
            }
            const Buffer<std::uint8_t> k_gpu(blob[0]), v_gpu(blob[1]);
            const auto q = random_row(std::size_t(c.M) * kQ, 1), rel = random_row(std::size_t(c.M) * kRel, .5f);
            const auto sinks = random_row(std::size_t(c.M) * kHeads, 3), gate = random_row(std::size_t(c.M) * kQ);
            const Buffer<float> q_gpu(q), rel_gpu(rel), sinks_gpu(sinks), gate_gpu(gate);
            AttentionArgs a;
            a.q = q_gpu.data, a.rel = rel_gpu.data, a.sinks = sinks_gpu.data, a.gate = gate_gpu.data, a.rel_bias = rel_bias_gpu.data;
            a.k_cache = k_gpu.data, a.v_cache = v_gpu.data, a.q8 = q8, a.cells = cells, a.position = c.position;
            a.window = c.full ? 0 : 1024;
            Buffer<_Float16> out16(std::size_t(c.M) * kQ), rel16(half(rel));
            Buffer<float> bias(std::size_t(c.M) * kHeads * kRelExtent), out(kQ), partial(std::size_t(kMaxSplits) * kHeads * 130);
            const GemmPart part{reinterpret_cast<const std::uint8_t*>(rel_bias_gpu.data), rel16.data, bias.data, kRelExtent};
            launch_gemm(nullptr, Packed::F32, &part, 1, c.M * kHeads, kRelDim);
            launch_attention_batch(nullptr, a, bias.data, out16.data, c.M);
            const auto batch = out16.read();
            Row single;
            if (c.M == 1) {
                Buffer<std::uint32_t> counters(8);
                check(hipMemset(counters.data, 0, 32), "clear");
                launch_attention(nullptr, a, partial.data, counters.data, out.data);
                single = out.read();
            }
            for (int m = 0; m < c.M; m += m + 14 < c.M ? 13 : 1) {
                const auto position = std::uint32_t(c.position + m);
                const auto first = c.full || position < 1024 ? 0u : position - 1023;
                REQUIRE(first == first_visible({}, c.full ? 5 : 0, position));
                Row exact(kQ);
                for (int h = 0; h < kHeads; ++h) {
                    const auto at = std::size_t(m) * kHeads + h;
                    const auto row = [&](int kind) { return [&, kind](std::uint32_t cell) { return In(stored[kind]).subspan((std::size_t(cell) * kKvHeads + h / 3) * kHeadDim, kHeadDim); }; };
                    attend({In(q).subspan(at * kHeadDim, kHeadDim), In(rel).subspan(at * kRelDim, kRelDim), sinks[at], position, first, kRelExtent, rel_bias},
                           row(0), row(1), Out(exact).subspan(std::size_t(h) * kHeadDim, kHeadDim));
                }
                for (int i = 0; i < kQ; ++i) exact[i] /= 1 + std::exp(-gate[std::size_t(m) * kQ + i]);
                const auto many = difference(std::span(batch).subspan(std::size_t(m) * kQ, kQ), exact).relative;
                worst = std::max(worst, many);
                if (many > 3e-3) throw std::runtime_error("batch attention at " + std::to_string(position) + (c.full ? " full" : " window") + ": " + std::to_string(many));
                if (c.M > 1) continue;
                const auto alone = difference(single, exact).relative;
                if (alone > 1e-5) throw std::runtime_error("attention at " + std::to_string(position) + (c.full ? " full" : " window") + ": " + std::to_string(alone));
            }
        }
    }
    std::cout << "attention of batches: relative error up to " << worst << std::endl;
}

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
    double most = 0, cosine = 1, apart = 0;
    double mean() const { return count ? apart / count : 0; } // Of 1 - cosine.
    int same = 0, count = 0;
    void add(const Score& s) {
        if (std::getenv("MOFU_INKLING_TEST_VERBOSE")) std::cout << "  row " << count << ": " << s.most << ", cosine " << s.cosine << (s.same ? "" : ", another top-1") << '\n';
        most = std::max(most, s.most), cosine = std::min(cosine, s.cosine), same += s.same, apart += 1 - s.cosine, ++count;
    }
    void print(const char* what) const {
        std::cout << what << ": " << count << " rows, max abs difference " << most << ", lowest cosine " << cosine << ", mean " << 1 - mean() << ", top-1 " << same << "/" << count << std::endl;
    }
};

struct Loaded {
    std::unique_ptr<ModelBackend> backend;
    std::unique_ptr<Session> session;
};
Loaded load(const WeightIndex& w, int primary, int secondary, unsigned context) {
    UserRequest u;
    u.primary = primary;
    u.secondary = secondary;
    u.context = context;
    const auto plan = make_plan(hardware(), nullptr, w, u);
    if (!plan.runnable) throw std::runtime_error(plan.rationale.empty() ? "the model does not fit" : plan.rationale.front());
    InferenceOptions o;
    o.threads = plan.cpu.threads;
    Loaded out;
    out.backend = inkling2_backend(inkling2_options(o, plan));
    out.backend->load(w, plan);
    out.session = out.backend->create_session(context);
    return out;
}

void model_tests(const fs::path& path, int primary, int secondary) {
    const auto w = inspect(path);
    const auto vocab = std::size_t(200058);
    const auto tokenizer = Tokenizer::load(path);
    std::string text = "<|message_user|><|content_text|>The quick brown fox jumps over the lazy dog. Prime numbers: 2, 3, 5, 7, 11, 13. ";
    const auto wanted = std::size_t(std::max(17, setting("MOFU_INKLING_TEST_TOKENS", 17)));
    while (tokenizer.encode(text, false).size() < std::max<std::size_t>(wanted, 1100) + 8)
        text += "In 1969 the crew of Apollo " + std::to_string(rng() % 1000) + " wrote: x = " + std::to_string(rng() % 100000) + "; 한국어 문장도 있다. ";
    auto ids = tokenizer.encode(text, false);

    MappedFile file(path);
    Weights weights;
    for (const auto& t : w.tensors) {
        Matrix m;
        m.type = t.type;
        m.cols = std::size_t(t.dimensions[0]);
        m.rows = t.dimensions.size() > 1 ? std::size_t(t.dimensions[1]) : 1;
        m.count = t.dimensions.size() > 2 ? std::size_t(t.dimensions[2]) : 1;
        m.data = file.at(t.offset, t.bytes);
        weights[t.name] = m;
    }

    // Token by token against the reference, and prompts of several lengths. The three passes and the routers amplify the
    // smallest rounding difference, so a fixed limit would say little for long prompts. The control is the reference itself
    // with the weights of its first norm moved by one unit in the last place: the GPU may not be much further away.
    Weights nudged_weights = weights;
    Row nudged_norm = decode(weights.at("token_embd_norm.weight"));
    for (float& v : nudged_norm) v = std::nextafter(v, rng() % 2 ? 1e9f : -1e9f);
    nudged_weights["token_embd_norm.weight"] = {kF32, nudged_norm.size(), 1, 1, reinterpret_cast<const std::uint8_t*>(nudged_norm.data())};
    Loaded one;
    for (const bool q8 : {false, true}) {
        const std::string name = q8 ? "Q8_0 cache: " : "FP16 cache: ";
        one = {};
        _putenv_s("MOFU_INKLING_KV_Q8", q8 ? "1" : "0");
        one = load(w, primary, -1, 4096);
        auto& s = *one.session;
        Workers workers(16, {});
        const auto format = q8 ? KvFormat::Q8_0 : KvFormat::F16;
        Reference reference({}, weights, format), nudged({}, nudged_weights, format);
        reference.parallel = nudged.parallel = [&](std::size_t n, const std::function<void(std::size_t)>& f) { workers.run(n, f); };
        std::vector<Row> exact;
        Total steps, prompts, control;
        Row got(vocab);
        s.reset();
        for (std::size_t i = 0; i < wanted; ++i) {
            // Every row at first, then around the end of the sliding window and every 16th one.
            const bool look = i < 24 || (i >= 1016 && i < 1040) || i % 16 == 0 || i + 1 == wanted;
            Row row(look ? vocab : 0);
            reference.forward(ids[i], row);
            s.decode(ids[i], got);
            Row other(row.size());
            nudged.forward(ids[i], other);
            if (look) steps.add(compare(got, row)), control.add(compare(other, row));
            exact.push_back(std::move(row));
        }
        steps.print((name + "decode and reference").c_str());
        control.print((name + "nudged reference and reference").c_str());
        for (std::size_t n : {2ull, 5ull, 17ull, 257ull, 1024ull, 1025ull, 1040ull, (unsigned long long)wanted}) {
            if (n > wanted || exact[n - 1].empty()) continue;
            s.reset();
            s.prefill(std::span(ids).first(n), got);
            prompts.add(compare(got, exact[n - 1]));
        }
        prompts.print((name + "prefill and reference").c_str());
        if (!q8 && wanted <= 24) REQUIRE(steps.most < .01 && steps.same == steps.count);
        REQUIRE(steps.mean() < 2 * control.mean() + 1e-3 && prompts.mean() < 3 * control.mean() + 2e-3);
        REQUIRE(steps.same + steps.count / 10 >= control.same);
    }
    auto& s = *one.session;

    // Prefill in pieces, decode over the end of the sliding window, and rewinding.
    Row whole(vocab), parts(vocab), again(vocab);
    s.reset();
    s.prefill(std::span(ids).first(1040), whole);
    s.reset();
    REQUIRE(s.prefill_context(std::span(ids).first(601)));
    s.save_prefix_checkpoint();
    s.prefill(std::span(ids).subspan(600, 440), parts);
    Total pieces, wrap;
    pieces.add(compare(whole, parts));
    pieces.print("prefill in one piece and in two");
    REQUIRE(pieces.most == 0 || pieces.cosine > .9999);
    // Batches and single tokens round differently, so rows differ like those of the nudged reference above.
    s.reset();
    s.prefill(std::span(ids).first(1020), parts);
    std::vector<Row> stepped;
    for (int i = 1020; i < 1040; ++i) s.decode(ids[i], parts), stepped.push_back(parts);
    for (int n = 1022; n <= 1040; n += 3) {
        s.reset();
        s.prefill(std::span(ids).first(n), whole);
        wrap.add(compare(whole, stepped[n - 1021]));
    }
    wrap.print("prefill and decode over the end of the window");
    REQUIRE(wrap.mean() < .1);

    s.reset();
    REQUIRE(s.prefill_context(std::span(ids).first(301)));
    s.save_prefix_checkpoint();
    s.prefill(std::span(ids).subspan(300, 500), whole);
    s.prefill(std::span(ids).subspan(800, 300), parts);
    REQUIRE(s.rewind_prefix(799) == 300 && s.committed_tokens().size() == 300);
    s.prefill(std::span(ids).subspan(300, 500), again);
    REQUIRE(!std::memcmp(whole.data(), again.data(), vocab * 4));
    s.decode(ids[800], whole);
    s.decode(ids[801], parts);
    REQUIRE(s.rewind_prefix(800) == 800);
    s.decode(ids[800], again);
    REQUIRE(!std::memcmp(whole.data(), again.data(), vocab * 4));
    REQUIRE(s.rewind_prefix(200) == 0);

    // Greedy text, which the second run repeats and two GPUs share bit for bit.
    std::vector<std::int32_t> chosen[2];
    std::vector<Row> rows[2];
    const auto generate = [&](Session& session, int which, int count) {
        session.reset();
        Row logits(vocab);
        session.prefill(std::span(ids).first(300), logits);
        for (int i = 0; i < count; ++i) {
            rows[which].push_back(logits);
            chosen[which].push_back(std::int32_t(std::ranges::max_element(logits) - logits.begin()));
            session.decode(chosen[which].back(), logits);
        }
    };
    generate(s, 0, 24);
    s.reset();
    s.prefill(std::span(ids).first(300), again);
    for (std::size_t i = 0; i + 1 < chosen[0].size(); ++i) REQUIRE(s.decode_greedy(chosen[0][i]) == chosen[0][i + 1]);
    if (secondary < 0 || !setting("MOFU_INKLING_TEST_DUAL", 1)) {
        std::cout << "one GPU only" << std::endl;
        return;
    }
    one = {};
    auto two = load(w, primary, secondary, 4096);
    generate(*two.session, 1, 24);
    Total dual;
    for (std::size_t i = 0; i < rows[0].size(); ++i) dual.add(compare(rows[0][i], rows[1][i]));
    dual.print("one and two GPUs");
    REQUIRE(chosen[0] == chosen[1] && dual.most == 0);
}
} // namespace

int main() try {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || !count) {
        std::cout << "no GPU, skipped\n";
        return 77;
    }
    const int primary = setting("MOFU_INKLING_TEST_GPU", count > 1 ? 1 : 0);
    check(hipSetDevice(primary), "select the GPU");
    expert_tests();
    route_tests();
    matrix_tests();
    cache_tests();
    attention_tests();
    std::cout << "kernels agree with the CPU" << std::endl;
    const char* named = std::getenv("MOFU_INKLING_GGUF");
    const fs::path path = named && *named ? fs::path(named) : usual_model("Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf");
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) {
        std::cout << "no model file, the rest is skipped\n";
        return 77;
    }
    model_tests(path, primary, count > 1 ? 1 - primary : -1);
    std::cout << "inkling2 gpu tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "inkling2 gpu test: " << e.what() << '\n';
    return 1;
}
