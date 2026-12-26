// Host parts of Inkling-2-Mini: GGUF reading, manifest, NVFP4, schedule and the FP32 reference. The expected values come
// from formulas written out here in FP64, not from the code under test.
#include "../backends/inkling2/experts_cpu.hpp"
#include "../backends/inkling2/reference.hpp"
#include "inkling2_index.hpp"
#include <rdna4/tokenizer.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

using namespace rdna4;
using namespace rdna4::inkling2;
namespace fs = std::filesystem;

#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

namespace {
std::mt19937 rng(20261226);
float normal(float sigma = 1) { return std::normal_distribution<float>(0, sigma)(rng); }
Row random_row(std::size_t n, float sigma = 1) {
    Row out(n);
    for (float& v : out) v = normal(sigma);
    return out;
}
bool same_bits(In a, In b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size_bytes()); }
bool near(double a, double b, double abs = 1e-5, double rel = 1e-4) { return std::abs(a - b) <= abs + rel * std::abs(b); }
template<class F> std::string error_of(F&& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return {};
}

// GGML's way to write the format: integer values twice the weight and half the scale.
double ggml_scale(unsigned b) {
    if (b == 0 || b == 0x7f) return 0;
    const int e = (b >> 3) & 15, m = b & 7;
    return 0.5 * (e ? std::ldexp(1 + m / 8.0, e - 7) : std::ldexp(m, -9));
}
double ggml_value(unsigned code) {
    static constexpr int doubled[] = {0, 1, 2, 3, 4, 6, 8, 12};
    return code & 8 ? -doubled[code & 7] : doubled[code & 7];
}

void nvfp4_tests() {
    REQUIRE(nvfp4_scale(0) == 0 && nvfp4_scale(127) == 0 && nvfp4_scale(1) == 0x1p-9f && nvfp4_scale(7) == 7 * 0x1p-9f);
    REQUIRE(nvfp4_scale(8) == 0x1p-6f && nvfp4_scale(56) == 1 && nvfp4_scale(57) == 1.125f && nvfp4_scale(126) == 448);
    for (unsigned b = 0; b < 256; ++b) REQUIRE(nvfp4_scale(std::uint8_t(b)) == 2 * ggml_scale(b));

    // Every packed byte under every scale, at every place of a block.
    std::vector<std::uint8_t> raw(1 + 256 * sizeof(NvFp4Block));
    Row scalar(256 * kNvBlock), simd(scalar.size());
    for (unsigned scale = 0; scale < 256; ++scale) {
        auto* blocks = raw.data() + 1; // Unaligned, as in a file.
        for (unsigned i = 0; i < 256; ++i) {
            auto* block = blocks + i * sizeof(NvFp4Block);
            for (unsigned s = 0; s < 4; ++s) block[s] = std::uint8_t(scale + s);
            for (unsigned j = 0; j < 32; ++j) block[4 + j] = std::uint8_t(i + j);
        }
        nvfp4_unpack_scalar(blocks, scalar.data(), scalar.size());
        for (unsigned i = 0; i < 256; ++i)
            for (unsigned s = 0; s < 4; ++s)
                for (unsigned j = 0; j < 8; ++j) {
                    const unsigned byte = (i + 8 * s + j) & 255;
                    const double d = ggml_scale((scale + s) & 255);
                    REQUIRE(scalar[i * 64 + 16 * s + j] == ggml_value(byte & 15) * d);
                    REQUIRE(scalar[i * 64 + 16 * s + j + 8] == ggml_value(byte >> 4) * d);
                }
        if (avx2_available()) {
            nvfp4_unpack_avx2(blocks, simd.data(), simd.size());
            REQUIRE(same_bits(scalar, simd));
        }
    }

    // A down projection row: 18 blocks, cut in four tiles of 256 columns and one of 128.
    constexpr std::size_t cols = 1152, rows = 5;
    REQUIRE(nvfp4_row_bytes(cols) == 648 && nvfp4_row_bytes(2304) == 1296);
    std::vector<std::uint8_t> matrix(rows * nvfp4_row_bytes(cols));
    for (auto& b : matrix) b = std::uint8_t(rng());
    Row whole(cols), tiled(cols);
    nvfp4_unpack(matrix.data(), whole.data(), cols);
    std::vector<std::size_t> widths;
    for (std::size_t first = 0; first < cols; first += widths.back()) {
        widths.push_back(nvfp4_tile_cols(cols, first));
        nvfp4_unpack(matrix.data() + nvfp4_row_bytes(first), tiled.data() + first, widths.back());
    }
    REQUIRE(widths == std::vector<std::size_t>{256, 256, 256, 256, 128} && same_bits(whole, tiled));

    const auto x = random_row(cols);
    Row plain(rows), scaled(rows), by_scalar(rows);
    nvfp4_gemv(matrix.data(), rows, cols, x.data(), plain.data(), 1);
    nvfp4_gemv(matrix.data(), rows, cols, x.data(), scaled.data(), 0.37f);
    nvfp4_gemv(matrix.data(), rows, cols, x.data(), by_scalar.data(), 0.37f, true);
    REQUIRE(same_bits(scaled, by_scalar));
    for (std::size_t r = 0; r < rows; ++r) {
        nvfp4_unpack_scalar(matrix.data() + r * nvfp4_row_bytes(cols), whole.data(), cols);
        double sum = 0, magnitude = 0;
        for (std::size_t c = 0; c < cols; ++c) sum += double(whole[c]) * x[c], magnitude += std::abs(double(whole[c]) * x[c]);
        REQUIRE(std::abs(plain[r] - sum) <= 1e-6 * magnitude && scaled[r] == plain[r] * 0.37f);
    }
    for (std::size_t n : {8u, 64u, 128u, 2304u}) {
        const auto a = random_row(n), b = random_row(n);
        if (avx2_available()) REQUIRE(std::bit_cast<std::uint32_t>(dot_scalar(a.data(), b.data(), n)) ==
                                      std::bit_cast<std::uint32_t>(dot_avx2(a.data(), b.data(), n)));
    }
}

void schedule_tests() {
    std::vector<int> slots, layers;
    const auto range = [](std::vector<int>& to, int first, int last) { for (int i = first; i <= last; ++i) to.push_back(i); };
    range(slots, 0, 17), range(slots, 24, 35), range(slots, 36, 47), range(slots, 18, 23);
    range(layers, 0, 17), range(layers, 6, 17), range(layers, 6, 17), range(layers, 18, 23);
    std::set<int> unique;
    unsigned restarts = 0, full = 0;
    for (std::size_t i = 0; i < kVisits; ++i) {
        const auto& v = kSchedule[i];
        REQUIRE(v.slot == slots[i] && v.physical == layers[i] && v.pass == (i < 18 || i >= 42 ? 0 : i < 30 ? 1 : 2));
        unique.insert(v.slot);
        restarts += restarts_core({}, v);
        full += Inkling2Config{}.full(v.physical);
    }
    REQUIRE(unique.size() == 48 && restarts == 2 && full == 8);
    REQUIRE(first_visible({}, 0, 1022) == 0 && first_visible({}, 0, 1023) == 0 && first_visible({}, 0, 1024) == 1);
    REQUIRE(first_visible({}, 23, 500000) == 0 && first_visible({}, 22, 500000) == 498977);
}

void scalar_tests() {
    for (const double g : {-60., -4., -.5, 0., .5, 4., 60.})
        for (const double u : {-400., -25., 0., 1., 25., 400.}) {
            const double expected = 4 * std::tanh(g / 4) / (1 + std::exp(-g)) * 25 * std::tanh(u / 25);
            REQUIRE(near(situ(float(g), float(u), 4, 25), expected));
        }
    REQUIRE(near(situ(100, 1000, 4, 25), 100)); // Both factors saturate.
    REQUIRE(soft_cap(0, 30) == 0 && near(soft_cap(30, 30), 30 * std::tanh(1.)) && near(soft_cap(1e6f, 30), 30));
    // The log scale starts with the 8193rd token.
    REQUIRE(position_tau(0, 8192, .1f) == 1 && position_tau(8191, 8192, .1f) == 1 && position_tau(8192, 8192, .1f) > 1);
    REQUIRE(near(position_tau(8192, 8192, .1f), 1 + .1 * std::log(8193. / 8192), 1e-7, 0));
    REQUIRE(near(position_tau(1048575, 8192, .1f), 1 + .1 * std::log(128.)));

    const Row x{3, 4, 0, 0, 0, 0, 0, 0};
    Row y(8);
    clip_l2(x, {}, 10, y);
    REQUIRE(near(y[0], 3) && near(y[1], 4)); // Short enough.
    clip_l2(x, {}, 1, y);
    REQUIRE(near(y[0], .6) && near(y[1], .8));
    clip_l2(x, Row{2, 0, 1, 1, 1, 1, 1, 1}, 3, y); // The scale counts before the norm.
    REQUIRE(near(y[0], 3) && y[1] == 0);
    rms_norm(x, Row(8, 2.f), 1e-6f, y);
    REQUIRE(near(y[0], 2 * 3 / std::sqrt(25. / 8 + 1e-6)));
    rms_norm(Row(8), {}, 1e-6f, y);
    REQUIRE(same_bits(y, Row(8)));
}

void conv_tests() {
    constexpr std::size_t channels = 6, taps = 4, heads = 2, steps = 9;
    const auto weight = random_row(channels * taps);
    // An impulse shows the taps from the newest to the oldest, on top of the residual.
    Row history(channels * (taps - 1)), out(channels);
    for (std::size_t t = 0; t < 6; ++t) {
        short_conv(Row(channels, t ? 0.f : 1.f), weight, {}, taps, history, out);
        for (std::size_t c = 0; c < channels; ++c)
            REQUIRE(near(out[c], ((t ? 0 : 1) + (t < taps ? weight[c * taps + taps - 1 - t] : 0)) / std::sqrt(5.)));
    }
    REQUIRE(same_bits(history, Row(history.size())));
    // Random input with input-dependent taps against the written-out sum.
    std::vector<Row> z, dynamic;
    for (std::size_t t = 0; t < steps; ++t) {
        z.push_back(random_row(channels));
        dynamic.push_back(random_row(heads * taps));
        short_conv(z[t], weight, dynamic[t], taps, history, out);
        for (std::size_t c = 0; c < channels; ++c) {
            double sum = z[t][c];
            for (std::size_t lag = 0; lag < taps && lag <= t; ++lag)
                sum += (double(weight[c * taps + 3 - lag]) + dynamic[t][c / 3 * taps + lag]) * z[t - lag][c];
            REQUIRE(near(out[c], sum / 3)); // sqrt(9)
        }
    }
    for (std::size_t back = 1; back < taps; ++back)
        REQUIRE(same_bits(In(history).subspan((taps - 1 - back) * channels, channels), z[steps - back]));
}

void attention_tests() {
    constexpr std::size_t d = 32, r = 8;
    constexpr std::uint32_t extent = 4, cells = 7;
    std::vector<Row> keys, values;
    for (std::uint32_t i = 0; i < cells; ++i) keys.push_back(random_row(d)), values.push_back(random_row(d));
    const auto key = [&](std::uint32_t i) { return In(keys[i]); };
    const auto value = [&](std::uint32_t i) { return In(values[i]); };
    const auto q = random_row(d), rel = random_row(r), bias = random_row(extent * r);
    Row out(d);
    for (const float sink : {-3.f, 0.f, 5.f}) {
        attend({q, rel, sink, cells - 1, 1, extent, bias}, key, value, out);
        double total = std::exp(double(sink));
        std::vector<double> p(cells);
        for (std::uint32_t i = 1; i < cells; ++i) {
            double score = 0, relative = 0;
            for (std::size_t k = 0; k < d; ++k) score += double(q[k]) * keys[i][k];
            const auto distance = cells - 1 - i;
            for (std::size_t k = 0; distance < extent && k < r; ++k) relative += double(rel[k]) * bias[distance * r + k];
            total += p[i] = std::exp(score / std::sqrt(double(d)) + relative); // Neither bias nor sink is scaled.
        }
        for (std::size_t k = 0; k < d; ++k) {
            double expected = 0;
            for (std::uint32_t i = 1; i < cells; ++i) expected += p[i] / total * values[i][k];
            REQUIRE(near(out[k], expected));
        }
    }
    // The sink takes its share and adds nothing; a large one takes everything, without an overflow.
    const Row none(d), no_rel(r);
    attend({none, no_rel, 0, 0, 0, extent, bias}, key, value, out);
    for (std::size_t k = 0; k < d; ++k) REQUIRE(near(out[k], values[0][k] / 2.));
    attend({q, rel, 500, cells - 1, 0, extent, bias}, key, value, out);
    REQUIRE(std::ranges::all_of(out, [](float v) { return std::abs(v) < 1e-30f; }));
    attend({q, rel, -500, 0, 0, extent, bias}, key, value, out);
    REQUIRE(same_bits(out, values[0]));
}

// The mix written out in FP64. States: the blocks from last to first, then x.
std::vector<double> mixed(const std::vector<Row>& blocks, const Row& x, In query) {
    std::vector<Row> states(blocks.rbegin(), blocks.rend());
    states.push_back(x);
    std::vector<std::vector<double>> z;
    std::vector<double> p;
    double total = 0;
    for (const auto& s : states) {
        double mean = 0, score = 0;
        for (const float v : s) mean += double(v) * v / double(s.size());
        auto& n = z.emplace_back();
        for (const float v : s) n.push_back(v / std::sqrt(mean + 1e-6));
        for (std::size_t i = 0; i < n.size(); ++i) score += n[i] * query[i];
        total += p.emplace_back(std::exp(score / std::sqrt(double(n.size()))));
    }
    std::vector<double> out(x.size());
    for (std::size_t s = 0; s < z.size(); ++s)
        for (std::size_t i = 0; i < out.size(); ++i) out[i] += p[s] / total * z[s][i];
    return out;
}

void depth_tests() {
    constexpr std::size_t n = 64;
    for (std::size_t count : {0u, 1u, 3u}) {
        std::vector<Row> blocks;
        for (std::size_t i = 0; i < count; ++i) blocks.push_back(random_row(n, float(i + 1)));
        const auto x = random_row(n), queries = random_row(3 * n);
        Row out(3 * n);
        depth_mix(blocks, x, queries, out);
        for (std::size_t q = 0; q < 3; ++q) {
            const auto expected = mixed(blocks, x, In(queries).subspan(q * n, n));
            for (std::size_t i = 0; i < n; ++i) REQUIRE(near(out[q * n + i], expected[i]));
        }
    }
    constexpr std::size_t rank = 8;
    const auto u = random_row(n), m = random_row(n, 3), down = random_row(rank * 2 * n, .1f);
    const auto forget = random_row(n * rank, .2f), gain = random_row(n * rank, .2f);
    Row out(n);
    control(u, m, down, forget, gain, out);
    double mu = 0, mm = 0;
    for (std::size_t i = 0; i < n; ++i) mu += double(u[i]) * u[i] / n, mm += double(m[i]) * m[i] / n;
    double a[rank]{};
    for (std::size_t r = 0; r < rank; ++r)
        for (std::size_t i = 0; i < n; ++i)
            a[r] += down[r * 2 * n + i] * u[i] / std::sqrt(mu + 1e-6) + down[r * 2 * n + n + i] * m[i] / std::sqrt(mm + 1e-6);
    for (std::size_t i = 0; i < n; ++i) {
        double f = 0, g = 0;
        for (std::size_t r = 0; r < rank; ++r) f += forget[i * rank + r] * a[r], g += gain[i * rank + r] * a[r];
        REQUIRE(near(out[i], u[i] - std::tanh(f) * u[i] + std::tanh(g) * m[i]));
    }
}

void router_tests() {
    // The bias decides who is picked but not how much it weighs. Equal scores: smaller ID first.
    Row logits(16, -2), bias(16);
    logits[3] = 1;
    bias[9] = 5;
    const auto routes = route_experts(logits, bias, 4, 8);
    const double low = 1 / (1 + std::exp(2.)), high = 1 / (1 + std::exp(-1.)), sum = 3 * low + high;
    REQUIRE(routes[0].expert == 9 && routes[1].expert == 3 && routes[2].expert == 0 && routes[3].expert == 1);
    REQUIRE(near(routes[0].weight, 8 * low / sum) && near(routes[1].weight, 8 * high / sum));
    // A tiny sum still normalizes: llama.cpp adds 1e-20 here and does not clamp at 2^-14 as for other models.
    double total = 0;
    for (const auto& r : route_experts(Row(16, -30), Row(16), 8, 8)) total += r.weight;
    REQUIRE(near(total, 8));
}

struct Synthetic { // Random weights for any shape the manifest can describe.
    std::map<std::string, std::vector<std::uint8_t>> storage;
    Weights weights;
    explicit Synthetic(const Inkling2Config& c) {
        for (const auto& t : manifest(c)) {
            Matrix m;
            m.type = t.type;
            m.cols = std::size_t(t.dimensions[0]);
            m.rows = t.dimensions.size() > 1 ? std::size_t(t.dimensions[1]) : 1;
            m.count = t.dimensions.size() > 2 ? std::size_t(t.dimensions[2]) : 1;
            auto& bytes = storage[t.name];
            bytes.resize(m.row_bytes() * m.rows * m.count);
            const float sigma = t.name.find("norm") != t.name.npos || t.name.ends_with(".scale") ? 0.f : .3f;
            if (t.type == kF32) {
                auto values = random_row(bytes.size() / 4, sigma);
                if (!sigma) for (float& v : values) v = 1 + .2f * normal();
                std::memcpy(bytes.data(), values.data(), bytes.size());
            } else if (t.type == kBF16) {
                for (std::size_t i = 0; i < bytes.size(); i += 2) {
                    const auto half = std::uint16_t(std::bit_cast<std::uint32_t>(normal(.1f)) >> 16);
                    std::memcpy(bytes.data() + i, &half, 2);
                }
            } else {
                for (auto& b : bytes) b = std::uint8_t(rng());
                const std::uint16_t scale = 0x1800; // 2^-9 in FP16
                if (t.type == kQ8_0) for (std::size_t i = 0; i < bytes.size(); i += 34) std::memcpy(bytes.data() + i, &scale, 2);
                else for (std::size_t i = 0; i < bytes.size(); i += 36) std::memset(bytes.data() + i, 0x20 + int(rng() % 8), 4);
            }
            m.data = bytes.data();
            weights[t.name] = m;
        }
    }
    void zero(std::string_view part) {
        for (auto& [name, bytes] : storage) if (name.find(part) != name.npos) std::ranges::fill(bytes, std::uint8_t{0});
    }
};

Inkling2Config small_config() {
    Inkling2Config c;
    c.hidden = c.expert_ff = 64;
    c.heads = 6;
    c.kv_heads = 2;
    c.head_dim = 32;
    c.experts = 16;
    c.vocab_size = 40;
    c.padded_vocab = 48;
    c.gate_rank = 8;
    c.window = c.rel_extent = 4;
    c.rel_dim = 8;
    return c;
}

void model_tests() {
    const auto c = small_config();
    Synthetic s(c);
    struct Step { Visit visit; std::map<std::string, Row, std::less<>> rows; };
    std::vector<Step> steps;
    const auto record = [&](Reference& model) {
        model.trace = [&](std::string_view name, const Visit& v, In row) {
            if (steps.empty() || !(steps.back().visit == v)) steps.push_back({v, {}});
            steps.back().rows[std::string(name)] = Row(row.begin(), row.end());
        };
    };
    Row logits(c.vocab_size);
    Reference model(c, s.weights, KvFormat::F32);
    record(model);
    model.forward(7, logits);
    REQUIRE(steps.size() == 48);
    for (std::size_t i = 0; i < 48; ++i) REQUIRE(steps[i].visit == kSchedule[i]);

    // The messages of a pass come from the pass before it: its state at layer 12, where the second core block starts, and
    // its output. The first core block starts from the prelude, which every pass repeats, so the bank leaves it out.
    for (const std::size_t pass : {1u, 2u})
        for (std::size_t layer = 6; layer < 18; ++layer) {
            const auto at = [&](std::size_t p, std::size_t l) -> const Step& { return steps[6 + 12 * p + l - 6]; };
            const auto& got = at(pass, layer).rows.at("messages");
            const auto query = decode(s.weights.at("blk." + std::to_string(layer) + ".loop_msg_query.weight"));
            for (std::size_t j = 0; j < 4; ++j) {
                const auto expected = mixed({at(pass - 1, 11).rows.at("out")}, at(pass - 1, 17).rows.at("out"),
                                            In(query).subspan(j * c.hidden, c.hidden));
                for (std::size_t i = 0; i < c.hidden; ++i) REQUIRE(near(got[j * c.hidden + i], expected[i]));
            }
        }
    REQUIRE(!steps[17].rows.contains("messages") && !steps[42].rows.contains("messages"));
    REQUIRE(!same_bits(steps[17].rows.at("out"), steps[29].rows.at("out")));

    // reset() clears every history; the same tokens give the same bits.
    std::vector<Row> first, again;
    const auto run = [&](Reference& m, std::vector<Row>& out) {
        m.reset();
        out.clear();
        for (const int token : {7, 3, 3, 39, 0, 12, 5, 21}) m.forward(token, out.emplace_back(c.vocab_size));
        REQUIRE(m.position() == 8);
    };
    run(model, first);
    run(model, again);
    REQUIRE(same_bits(first[0], logits));
    for (std::size_t i = 0; i < first.size(); ++i) {
        REQUIRE(same_bits(first[i], again[i]));
        REQUIRE(std::ranges::all_of(first[i], [](float v) { return std::isfinite(v) && std::abs(v) <= 30; }));
    }
    REQUIRE(!same_bits(first[1], first[2])); // The same token, another history.

    // Narrower caches change the values a little. In a random model a near tie then picks another expert, which changes
    // everything after it, so here the bias alone chooses the experts. Weights and attention still see the difference.
    {
        Synthetic fixed = s;
        for (auto& [name, m] : fixed.weights) m.data = fixed.storage.at(name).data();
        for (auto& [name, bytes] : fixed.storage)
            if (name.find("exp_probs_b") != name.npos)
                for (std::uint32_t e = 0; e < c.experts; ++e) {
                    const float bias = 10.f * float(e * 5 % c.experts);
                    std::memcpy(bytes.data() + e * sizeof(bias), &bias, sizeof(bias));
                }
        Reference wide(c, fixed.weights, KvFormat::F32);
        std::vector<Row> exact, rows;
        run(wide, exact);
        double error[2]{}, once[2]{};
        // The first attention of the first token: nothing before it can differ.
        const auto first_attention = [&](Reference& m) {
            Row got;
            m.trace = [&](std::string_view name, const Visit& v, In row) {
                if (name == "attn" && !v.slot) got.assign(row.begin(), row.end());
            };
            m.reset();
            m.forward(7, logits);
            m.trace = {};
            return got;
        };
        const auto distance = [](In a, In b) {
            double sum = 0, all = 0;
            for (std::size_t i = 0; i < a.size(); ++i) sum += std::pow(a[i] - b[i], 2), all += std::pow(b[i], 2);
            return std::sqrt(sum / all);
        };
        const auto reference = first_attention(wide);
        for (const auto format : {KvFormat::F16, KvFormat::Q8_0}) {
            Reference packed(c, fixed.weights, format);
            run(packed, rows);
            double sum = 0, all = 0;
            for (std::size_t t = 0; t < rows.size(); ++t)
                for (std::size_t i = 0; i < c.vocab_size; ++i)
                    sum += std::pow(rows[t][i] - exact[t][i], 2), all += std::pow(exact[t][i], 2);
            error[format == KvFormat::Q8_0] = std::sqrt(sum / all);
            once[format == KvFormat::Q8_0] = distance(first_attention(packed), reference);
        }
        REQUIRE(once[0] > 0 && once[0] < .001 && once[1] > once[0] && once[1] < .02);
        REQUIRE(error[0] > 0 && error[0] < .05 && error[1] > error[0] && error[1] < .5);
    }

    // Padded output rows are never read; the token limit is the unpadded vocabulary.
    auto& head = s.storage["output.weight"];
    std::fill(head.begin() + std::ptrdiff_t(c.vocab_size * s.weights["output.weight"].row_bytes()), head.end(), std::uint8_t{0x7f});
    run(model, again);
    REQUIRE(same_bits(first.back(), again.back()));
    REQUIRE(!error_of([&] { model.forward(40, logits); }).empty() && !error_of([&] { Row padded(48); model.forward(1, padded); }).empty());

    // With closed controllers and no history the three passes are the same: the state before the loop is really restored.
    s.zero("_ctrl_forget");
    s.zero("_ctrl_gain");
    steps.clear();
    Reference closed(c, s.weights, KvFormat::F32);
    record(closed);
    closed.forward(7, logits);
    for (std::size_t i = 6; i < 18; ++i) {
        REQUIRE(same_bits(steps[i].rows.at("out"), steps[i + 12].rows.at("out")));
        REQUIRE(same_bits(steps[i].rows.at("out"), steps[i + 24].rows.at("out")));
    }
}

void expert_tests() {
    // The first half of the fused rows is the gate. The side scales apply before the activation and after the down matrix.
    constexpr std::size_t n = 64, ff = 64;
    const auto gate_up = random_row(2 * ff * n, .2f), down = random_row(n * ff, .2f), x = random_row(n);
    const auto view = [](const Row& m, std::size_t rows) {
        return Matrix{kF32, n, rows, 1, reinterpret_cast<const std::uint8_t*>(m.data())};
    };
    Row out(n);
    run_expert(view(gate_up, 2 * ff), view(down, n), 1.5f, .25f, x, 4, 25, out);
    std::vector<double> hidden(ff);
    for (std::size_t r = 0; r < ff; ++r) {
        double g = 0, u = 0;
        for (std::size_t c = 0; c < n; ++c) g += double(gate_up[r * n + c]) * x[c], u += double(gate_up[(ff + r) * n + c]) * x[c];
        g *= 1.5, u *= 1.5;
        hidden[r] = 4 * std::tanh(g / 4) / (1 + std::exp(-g)) * 25 * std::tanh(u / 25);
    }
    for (std::size_t r = 0; r < n; ++r) {
        double sum = 0;
        for (std::size_t c = 0; c < ff; ++c) sum += down[r * ff + c] * hidden[c];
        REQUIRE(near(out[r], sum * .25));
    }
}

template<class T> void put(std::ofstream& f, T v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
void put_string(std::ofstream& f, std::string_view s) {
    put<std::uint64_t>(f, s.size());
    f.write(s.data(), std::streamsize(s.size()));
}

void reader_tests() {
    const auto path = fs::temp_directory_path() /
        ("mofu-inkling-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    struct Remove { fs::path p; ~Remove() { std::error_code e; fs::remove(p, e); } } remove{path};
    struct Array { std::string key; std::uint32_t type; std::vector<int> values; };
    const auto write = [&](const std::vector<Array>& arrays, Bytes cols = 1152, std::size_t payload = 2 * 648) {
        std::ofstream f(path, std::ios::binary);
        f.write("GGUF", 4);
        put(f, 3u);
        put<std::uint64_t>(f, 1);
        put<std::uint64_t>(f, 1 + arrays.size());
        put_string(f, "general.architecture"), put(f, 8u), put_string(f, "fixture");
        for (const auto& a : arrays) {
            put_string(f, a.key), put(f, 9u), put(f, a.type), put<std::uint64_t>(f, a.values.size());
            for (const int v : a.values) {
                if (a.type == 7) put(f, std::uint8_t(v));
                else if (a.type == 6) put(f, float(v) / 2);
                else if (a.type == 8) put_string(f, "x");
                else put(f, v);
            }
        }
        put_string(f, "w"), put(f, 2u), put<std::uint64_t>(f, cols), put<std::uint64_t>(f, 2), put(f, 40u), put<std::uint64_t>(f, 0);
        while (f.tellp() % 32) f.put(0);
        f << std::string(payload, '\0');
    };
    write({{"fixture.attention.head_count_kv", 5, {0, 1, -1}}, {"fixture.attention.sliding_window_pattern", 7, {1, 0}},
           {"fixture.swiglu_clamp_exp", 6, {20, 5}}, {"fixture.other", 5, {1, 2}}, {"tokenizer.scores", 8, {0, 0}}});
    const auto w = inspect(path);
    REQUIRE(w.tensors[0].bytes == 2 * 648 && w.tensors[0].type == 40 && w.arrays.size() == 3);
    REQUIRE(w.arrays.at("fixture.attention.head_count_kv") == std::vector<double>{0, 1, -1});
    REQUIRE(w.arrays.at("fixture.attention.sliding_window_pattern") == std::vector<double>{1, 0});
    REQUIRE(w.arrays.at("fixture.swiglu_clamp_exp") == std::vector<double>{10, 2.5});
    write({{"fixture.attention.head_count", 5, std::vector<int>(4096, 1)}});
    REQUIRE(inspect(path).arrays.at("fixture.attention.head_count").size() == 4096);
    write({{"fixture.attention.head_count", 5, std::vector<int>(4097, 1)}});
    REQUIRE(error_of([&] { inspect(path); }).find("more than 4096") != std::string::npos);
    write({{"fixture.attention.head_count", 8, {0}}});
    REQUIRE(error_of([&] { inspect(path); }).find("expected numbers") != std::string::npos);
    write({{"fixture.attention.sliding_window_pattern", 7, {2}}});
    REQUIRE(error_of([&] { inspect(path); }).find("boolean") != std::string::npos);
    write({{"fixture.attention.head_count", 5, {1}}, {"fixture.attention.head_count", 5, {1}}});
    REQUIRE(error_of([&] { inspect(path); }).find("duplicate") != std::string::npos);
    write({}, 1152 - 32);
    REQUIRE(error_of([&] { inspect(path); }).find("block size") != std::string::npos);
    write({}, 1152, 648);
    REQUIRE(error_of([&] { inspect(path); }).find("invalid range") != std::string::npos);
}

void check_sizes(const WeightIndex& w) {
    std::map<std::uint32_t, Bytes> by_type;
    for (const auto& t : w.tensors) by_type[t.type] += t.bytes;
    REQUIRE(w.tensors.size() == 744 && w.bytes == 17617780736);
    REQUIRE(by_type == std::map<std::uint32_t, Bytes>{{0, 147544064}, {8, 6000224256}, {30, 3833856}, {40, 11466178560}});
    REQUIRE(identify(w.model) == "inkling-2-mini" && max_context(w) == 1048576);
    const auto c = parse_config(w);
    REQUIRE(c.vocab_size == 200058 && c.padded_vocab == 201024 && c.padded_rows() == 966 && c.slots() == 48);
    REQUIRE(c.context_length == 1048576 && c.rms_eps == 1e-6f && c.qk_clip == 22.627416610717773f && c.log_scale_alpha == .1f);
    const auto sizes = validate_manifest(w, c);
    REQUIRE(sizes.total == w.bytes && sizes.embedding == 492106752 && sizes.per_expert[0] == 4478976 &&
            sizes.per_expert[19] == 4478976 && sizes.per_expert[20] == 8460288 && sizes.per_expert[23] == 8460288);
    const auto n = needs_inkling2(w);
    REQUIRE(n.dense == 1327827968 && n.experts == 15797846016 && n.mapped == 492106752);
    REQUIRE(n.per_expert == 4478976 && n.max_expert == 8460288 && n.layers == 24);
}

void manifest_tests() {
    const auto w = inkling2_index();
    check_sizes(w);
    const auto refused = [&](auto&& change, std::string_view why) {
        auto copy = inkling2_index();
        change(copy);
        REQUIRE(error_of([&] { needs_inkling2(copy); }).find(why) != std::string::npos);
    };
    const auto tensor = [](WeightIndex& i, std::string_view name) {
        return std::ranges::find(i.tensors, name, &Tensor::name);
    };
    refused([&](auto& i) { i.tensors.erase(tensor(i, "blk.7.ffn_down_exps.scale")); }, "missing tensor blk.7.ffn_down_exps.scale");
    refused([&](auto& i) { tensor(i, "blk.3.ffn_gate_up_exps.weight")->type = 39; }, "GGML type 39");
    refused([&](auto& i) { tensor(i, "blk.5.attn_q.weight")->dimensions = {3072, 2304}; }, "unexpected shape");
    refused([&](auto& i) { tensor(i, "blk.5.attn_q.weight")->name = "blk.4.attn_q.weight"; }, "duplicate tensor");
    refused([&](auto& i) { i.tensors.push_back({"v.patch_embd.weight", 0, 0, {4}, 0, 16}); }, "unknown tensor v.patch");
    refused([&](auto& i) { i.arrays.clear(); }, "missing metadata array");
    refused([&](auto& i) { i.arrays["inkling2_loop.attention.sliding_window_pattern"][5] = 1; }, "differs at layer 5");
    refused([&](auto& i) { i.arrays["inkling2_loop.attention.head_count"].push_back(24); }, "25 entries");
    refused([&](auto& i) { i.metadata["inkling2_loop.loop.count"] = 4; }, "loop.count is 4");
    refused([&](auto& i) { i.metadata.erase("inkling2_loop.vocab_size_unpadded"); }, "missing metadata vocab_size_unpadded");
    refused([&](auto& i) { i.metadata["inkling2_loop.activation.situ_beta"] = NAN; }, "finite and positive");
    auto other = w.model;
    other.nextn = 1;
    REQUIRE(identify(other) == "unknown");
}

// Header, tokenizer and a few rows of the released file, where it is installed.
bool real_file_tests() {
    const char* named = std::getenv("MOFU_INKLING_GGUF");
    const fs::path path = named && *named ? named : "D:/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf";
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return false;
    const auto w = inspect(path);
    check_sizes(w);
    const auto expected = inkling2_index();
    for (const auto& [key, value] : expected.metadata) REQUIRE(w.metadata.at(key) == value);
    REQUIRE(w.arrays == expected.arrays);

    const auto tokenizer = Tokenizer::load(path);
    REQUIRE(tokenizer.vocab_size() == 200058);
    REQUIRE(std::ranges::equal(tokenizer.eog_ids(), std::vector<std::int32_t>{200006}));
    const std::pair<const char*, std::int32_t> specials[] = {
        {"<|endoftext|>", 199999}, {"<|message_user|>", 200000}, {"<|message_model|>", 200001}, {"<|message_system|>", 200002},
        {"<|message_tool|>", 200003}, {"<|content_text|>", 200004}, {"<|content_model_end_sampling|>", 200006},
        {"<|content_thinking|>", 200008}, {"<|end_message|>", 200010}, {"<|content_xml|>", 200024},
        {"<|content_invoke_tool_json|>", 200049}};
    for (const auto& [text, id] : specials)
        REQUIRE(tokenizer.encode(text, false) == std::vector<std::int32_t>{id} && tokenizer.is_control(id));

    std::ifstream file(path, std::ios::binary);
    for (const auto* name : {"blk.0.ffn_down_exps.weight", "blk.19.ffn_gate_up_exps.weight"}) {
        const auto& t = *std::ranges::find(w.tensors, name, &Tensor::name);
        const auto cols = std::size_t(t.dimensions[0]);
        std::vector<std::uint8_t> raw(nvfp4_row_bytes(cols));
        file.seekg(std::streamoff(t.offset + t.bytes - raw.size())); // The last row of the last expert.
        file.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
        REQUIRE(file.good());
        Row a(cols), b(cols);
        nvfp4_unpack_scalar(raw.data(), a.data(), cols);
        nvfp4_unpack(raw.data(), b.data(), cols);
        REQUIRE(same_bits(a, b) && std::ranges::any_of(a, [](float v) { return v != 0; }));
        for (std::size_t i = 0; i < raw.size(); i += 36)
            for (int s = 0; s < 4; ++s) REQUIRE(raw[i + s] < 127); // Real scales have no sign and no NaN.
    }
    return true;
}
} // namespace

namespace {
// The experts of the CPU while the model runs: the reference up to rounding, and the same bits with every instruction set.
void lane_tests() {
    const auto before = rng; // The tests after this one keep their numbers.
    for (const bool nvfp4 : {true, false}) for (const std::size_t cols : {std::size_t(2304), std::size_t(1152)}) {
        constexpr std::size_t kRows = 24;
        ExpertMatrix m{nullptr, nvfp4, cols, nvfp4 ? .37f : 1.f};
        std::vector<std::uint8_t> data(kRows * m.row_bytes());
        for (auto& b : data) b = std::uint8_t(rng());
        if (nvfp4) {
            for (std::size_t i = 0; i < data.size(); i += 36) for (int s = 0; s < 4; ++s) data[i + s] = rng() % 16 ? 24 + rng() % 24 : std::uint8_t(rng() % 2 ? rng() % 9 : 127);
        } else for (std::size_t i = 0; i < data.size(); i += 34) {
            const std::uint16_t scale = 0x1000 + rng() % 0x600;
            std::memcpy(&data[i], &scale, 2);
        }
        m.data = data.data();
        const auto x = random_row(cols);
        Row lanes(lane_floats(nvfp4, cols)), exact(kRows), scalar(kRows), out(kRows), curve(kRows / 2), other(kRows / 2);
        to_lanes(nvfp4, x.data(), cols, lanes.data());
        multiply({nvfp4 ? kNVFP4 : kQ8_0, cols, kRows, 1, data.data()}, x, exact, m.side_scale);
        lane_gemv(ExpertIsa::Scalar, m, 0, kRows, lanes.data(), scalar.data());
        lane_situ(ExpertIsa::Scalar, scalar.data(), scalar.data() + kRows / 2, curve.data(), curve.size());
        double size = 0;
        for (const float v : exact) size = std::max(size, double(std::abs(v)));
        for (std::size_t r = 0; r < kRows; ++r) REQUIRE(near(scalar[r], exact[r], 1e-5 * size));
        for (std::size_t i = 0; i < curve.size(); ++i) REQUIRE(near(curve[i], situ(scalar[i], scalar[kRows / 2 + i], 4, 25)));
        for (const auto isa : {ExpertIsa::Avx2, ExpertIsa::Avx512}) {
            if (isa > best_expert_isa()) continue;
            lane_gemv(isa, m, 0, 7, lanes.data(), out.data());
            lane_gemv(isa, m, 7, kRows, lanes.data(), out.data());
            REQUIRE(same_bits(out, scalar));
            lane_situ(isa, out.data(), out.data() + kRows / 2, other.data(), other.size());
            REQUIRE(same_bits(other, curve));
        }
    }
    rng = before;
}
} // namespace

int main() try {
    nvfp4_tests();
    schedule_tests();
    scalar_tests();
    conv_tests();
    attention_tests();
    depth_tests();
    router_tests();
    expert_tests();
    lane_tests();
    model_tests();
    reader_tests();
    manifest_tests();
    const bool real = real_file_tests();
    std::cout << "inkling2 cpu tests passed; avx2 " << (avx2_available() ? "compared" : "unavailable") << ", released file "
              << (real ? "checked" : "not found, skipped") << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "inkling2 cpu test: " << e.what() << '\n';
    return 1;
}
