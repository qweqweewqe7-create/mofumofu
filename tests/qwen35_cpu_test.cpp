// Host parts of backends/qwen35: the scalar reference against a second, naive implementation, manifests, placement and
// prompts. No GPU.
//   qwen35_cpu_test                  everything that needs no model file
//   qwen35_cpu_test --file GGUF      header, plans, tokenizer and template of a real file
//   qwen35_cpu_test --answer GGUF    short greedy answers of the reference
#include "../backends/muse_glimmer/kv_q8.hpp"
#include "../backends/qwen35/reference.hpp"
#include <rdna4/json_grammar.hpp>
#include <rdna4/plan.hpp>
#include <rdna4/server.hpp>
#include <rdna4/tokenizer.hpp>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

using namespace rdna4;
namespace fs = std::filesystem;

namespace {
#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

constexpr Bytes GiB = 1024 * MiB;
enum : std::uint32_t { F32 = 0, F16 = 1, NVFP4 = 40, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_0 = 8, IQ4_XS = 23 };

bool near(double a, double b, double relative = 1e-4, double absolute = 1e-5) {
    return std::isfinite(a) && std::fabs(a - b) <= absolute + relative * std::fabs(b);
}
bool near(std::span<const float> a, std::span<const float> b, double relative = 1e-4, double absolute = 1e-5) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!near(a[i], b[i], relative, absolute)) return false;
    return true;
}
template<class F> std::string error_of(F action) {
    try { action(); } catch (const std::exception& e) { return e.what(); }
    return {};
}
bool has(std::string_view text, std::string_view part) { return text.find(part) != text.npos; }

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value) setenv(key, value, 1); else unsetenv(key);
#endif
}

// ---- Model indexes -------------------------------------------------------------------------------------------------

struct Shape {
    const char* arch;
    int blocks, nextn, E, heads, kv, key_heads, value_heads, ff, experts, top, vocab = 248320;
    bool tied = false;
    int D = 256, rope_dims = 64;
    std::vector<double> sections{11, 11, 10, 0};
    bool moe() const { return experts > 0; }
};
// The types of a tensor kind in block order: so many blocks of one, then of the next.
using Types = std::map<std::string, std::vector<std::pair<std::uint32_t, int>>>;

struct Builder {
    WeightIndex w;
    Types types;
    std::ofstream* data{};
    std::mt19937 random{7};
    Bytes end{};

    void tensor(const std::string& kind, const std::string& name, std::vector<Bytes> dims) {
        std::uint32_t type = F32;
        if (auto it = types.find(kind); it != types.end()) {
            auto& runs = it->second;
            type = runs.front().first;
            if (--runs.front().second == 0) runs.erase(runs.begin());
            if (runs.empty()) types.erase(it);
        }
        Bytes rows = 1;
        for (std::size_t i = 1; i < dims.size(); ++i) rows *= dims[i];
        const auto known = kernels::row_bytes(static_cast<kernels::QType>(type), std::int64_t(dims[0]));
        const Bytes bytes = rows * (known ? known : dims[0]);
        if (data) {
            REQUIRE(type == F32);
            std::normal_distribution<float> normal(0, kind.ends_with("norm.weight") || kind == "ssm_norm.weight" ? 0.1f : 1 / std::sqrt(float(dims[0])));
            for (Bytes i = 0; i < rows * dims[0]; ++i) {
                float value = normal(random);
                if (kind.ends_with("norm.weight")) value += 1;
                if (kind == "ssm_a") value = -std::fabs(value) - 0.01f;
                if (kind == "ssm_conv1d.weight") value *= 1.5f;
                data->write(reinterpret_cast<const char*>(&value), 4);
            }
        }
        w.tensors.push_back({name, type, 0, std::move(dims), end, bytes});
        end += bytes;
        w.bytes += bytes;
    }
};

WeightIndex model(const Shape& s, Types types = {}, std::ofstream* data = nullptr) {
    Builder b;
    b.types = std::move(types);
    b.data = data;
    auto& w = b.w;
    const std::string arch = s.arch;
    w.model = {arch, unsigned(s.blocks), unsigned(s.E), unsigned(s.experts), unsigned(s.top), unsigned(s.nextn)};
    const auto key = [&](const char* name, double value) { w.metadata[arch + "." + name] = value; };
    key("block_count", s.blocks), key("embedding_length", s.E), key("context_length", 262144);
    key("attention.head_count", s.heads), key("attention.head_count_kv", s.kv);
    key("attention.key_length", s.D), key("attention.value_length", s.D);
    key("attention.layer_norm_rms_epsilon", 1e-6), key("rope.freq_base", 1e7), key("rope.dimension_count", s.rope_dims);
    key("ssm.conv_kernel", 4), key("ssm.state_size", 128), key("ssm.group_count", s.key_heads);
    key("ssm.time_step_rank", s.value_heads), key("ssm.inner_size", s.value_heads * 128), key("full_attention_interval", 4);
    if (s.nextn) key("nextn_predict_layers", s.nextn);
    if (s.moe()) {
        key("expert_count", s.experts), key("expert_used_count", s.top);
        key("expert_feed_forward_length", s.ff), key("expert_shared_feed_forward_length", s.ff);
    } else key("feed_forward_length", s.ff);
    w.arrays[arch + ".rope.dimension_sections"] = s.sections;

    const auto E = Bytes(s.E), V = Bytes(s.vocab), F = Bytes(s.ff), N = Bytes(s.experts), I = Bytes(s.value_heads) * 128;
    const auto C = 2 * Bytes(s.key_heads) * 128 + I, Q = Bytes(s.heads) * Bytes(s.D), K = Bytes(s.kv) * Bytes(s.D);
    b.tensor("token_embd.weight", "token_embd.weight", {E, V});
    b.tensor("output_norm.weight", "output_norm.weight", {E});
    if (!s.tied) b.tensor("output.weight", "output.weight", {E, V});
    for (int i = 0; i < s.blocks; ++i) {
        const auto add = [&](const char* kind, std::vector<Bytes> dims) {
            b.tensor(kind, "blk." + std::to_string(i) + "." + kind, std::move(dims));
        };
        add("attn_norm.weight", {E});
        add("post_attention_norm.weight", {E});
        if (i < s.blocks - s.nextn && (i + 1) % 4) {
            add("attn_qkv.weight", {E, C});
            add("attn_gate.weight", {E, I});
            add("ssm_beta.weight", {E, Bytes(s.value_heads)});
            add("ssm_alpha.weight", {E, Bytes(s.value_heads)});
            add("ssm_conv1d.weight", {4, C});
            add("ssm_dt.bias", {Bytes(s.value_heads)});
            add("ssm_a", {Bytes(s.value_heads)});
            add("ssm_norm.weight", {128});
            add("ssm_out.weight", {I, E});
        } else {
            add("attn_q.weight", {E, 2 * Q});
            add("attn_k.weight", {E, K});
            add("attn_v.weight", {E, K});
            add("attn_q_norm.weight", {Bytes(s.D)});
            add("attn_k_norm.weight", {Bytes(s.D)});
            add("attn_output.weight", {Q, E});
        }
        if (s.moe()) {
            add("ffn_gate_inp.weight", {E, N});
            add("ffn_gate_exps.weight", {E, F, N});
            add("ffn_up_exps.weight", {E, F, N});
            add("ffn_down_exps.weight", {F, E, N});
            add("ffn_gate_inp_shexp.weight", {E});
            add("ffn_gate_shexp.weight", {E, F});
            add("ffn_up_shexp.weight", {E, F});
            add("ffn_down_shexp.weight", {F, E});
        } else {
            add("ffn_gate.weight", {E, F});
            add("ffn_up.weight", {E, F});
            add("ffn_down.weight", {F, E});
        }
        if (i >= s.blocks - s.nextn) {
            add("nextn.eh_proj.weight", {2 * E, E});
            add("nextn.enorm.weight", {E});
            add("nextn.hnorm.weight", {E});
            add("nextn.shared_head_norm.weight", {E});
        }
    }
    return w;
}

const Shape shape_38_4b{"qwen35", 33, 1, 2560, 16, 4, 16, 32, 9216, 0, 0, 248320, true};
const Shape shape_4b{"qwen35", 32, 0, 2560, 16, 4, 16, 32, 9216, 0, 0, 248320, true};
const Shape shape_9b{"qwen35", 32, 0, 4096, 16, 4, 16, 32, 12288, 0, 0};
const Shape shape_27b{"qwen35", 64, 0, 5120, 24, 4, 16, 48, 17408, 0, 0};
const Shape shape_35b{"qwen35moe", 40, 0, 2048, 16, 2, 16, 32, 512, 256, 8};
const Shape shape_122b{"qwen35moe", 48, 0, 3072, 32, 2, 16, 64, 1024, 256, 8};

// The tensor types of the published Q4_K_M files.
Types dense_types(int gdn, int full, int q6_values, int q6_down, std::uint32_t embedding) {
    const int all = gdn + full;
    return {{"token_embd.weight", {{embedding, 1}}}, {"output.weight", {{Q6_K, 1}}}, {"attn_gate.weight", {{Q4_K, gdn}}},
            {"attn_qkv.weight", {{Q5_K, gdn}}}, {"ssm_alpha.weight", {{Q8_0, gdn}}}, {"ssm_beta.weight", {{Q8_0, gdn}}},
            {"ssm_out.weight", {{Q5_K, gdn}}}, {"attn_q.weight", {{Q4_K, full}}}, {"attn_k.weight", {{Q4_K, full}}},
            {"attn_v.weight", {{Q6_K, q6_values}, {Q4_K, full - q6_values}}}, {"attn_output.weight", {{Q4_K, full}}},
            {"ffn_gate.weight", {{Q4_K, all}}}, {"ffn_up.weight", {{Q4_K, all}}},
            {"ffn_down.weight", {{Q6_K, q6_down}, {Q4_K, all - q6_down}}}};
}
Types moe_types(int gdn, int full) {
    Types t{{"token_embd.weight", {{Q8_0, 1}}}, {"output.weight", {{Q6_K, 1}}}, {"ffn_down_exps.weight", {{Q5_K, gdn + full}}},
            {"ffn_gate_exps.weight", {{Q4_K, gdn + full}}}, {"ffn_up_exps.weight", {{Q4_K, gdn + full}}}};
    for (const auto* kind : {"attn_gate.weight", "attn_qkv.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_out.weight"}) t[kind] = {{Q8_0, gdn}};
    for (const auto* kind : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"}) t[kind] = {{Q8_0, full}};
    for (const auto* kind : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) t[kind] = {{Q8_0, gdn + full}};
    return t;
}
WeightIndex index_38_4b() {
    auto t = dense_types(24, 9, 5, 17, Q6_K);
    t["attn_qkv.weight"] = {{Q6_K, 12}, {Q4_K, 12}};
    t["nextn.eh_proj.weight"] = {{Q4_K, 1}};
    for (const auto* kind : {"ssm_alpha.weight", "ssm_beta.weight", "ssm_out.weight"}) t[kind] = {{Q4_K, 24}};
    return model(shape_38_4b, t);
}
WeightIndex index_4b() { return model(shape_4b, dense_types(24, 8, 5, 16, Q6_K)); }
WeightIndex index_9b() { return model(shape_9b, dense_types(24, 8, 5, 16, Q4_K)); }
WeightIndex index_27b() { return model(shape_27b, dense_types(48, 16, 10, 32, Q4_K)); }
WeightIndex index_35b() { return model(shape_35b, moe_types(30, 10)); }
WeightIndex index_122b() { return model(shape_122b, moe_types(36, 12)); }

// ---- Functions -----------------------------------------------------------------------------------------------------

void function_tests() {
    REQUIRE(q35::softplus(100) == 100 && q35::softplus(-1000) == 0 && near(q35::softplus(0), std::log(2.0)));
    REQUIRE(q35::softplus(-20) > 0 && near(q35::softplus(-20), std::exp(-20.0), 1e-4, 0));
    REQUIRE(q35::sigmoid(-1000) == 0 && q35::sigmoid(1000) == 1 && q35::silu(-1000) == 0);

    std::vector<float> zero(128), one(128, 1.0f), ramp(128);
    std::iota(ramp.begin(), ramp.end(), 1.0f);
    q35::l2_norm(zero, 1e-6f);
    REQUIRE(zero == std::vector<float>(128)); // No division by zero.
    auto unit = ramp;
    q35::l2_norm(unit, 1e-6f);
    REQUIRE(near(std::inner_product(unit.begin(), unit.end(), unit.begin(), 0.0), 1.0));
    std::vector<float> tiny(128, 1e-5f);
    q35::l2_norm(tiny, 1e-6f); // The epsilon is added to the sum, not to the mean.
    REQUIRE(near(tiny[0], 1e-5 / std::sqrt(128e-10 + 1e-6)));
    std::vector<float> normed(128);
    q35::rms_norm(ramp, one.data(), 1e-6f, normed.data());
    REQUIRE(near(normed[127], 128 / std::sqrt(129 * 257 / 6.0)));

    const auto routing = q35::route(std::vector<float>{0, 2, 1, 2, -5}, 3);
    REQUIRE(routing.experts == std::vector<int>{1, 3, 2}); // Of equal ones the lower index.
    REQUIRE(near(std::accumulate(routing.weights.begin(), routing.weights.end(), 0.0), 1.0));
    REQUIRE(near(routing.weights[2] / routing.weights[0], std::exp(-1.0)));
}

void rotary_tests() {
    q35::Config c;
    c.rope_dims = 64, c.rope_base = 1e7f, c.rope_sections = {11, 11, 10, 0};
    std::vector<float> x(256);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(i % 7) - 3;
    auto y = x;
    q35::rotate(y, c, q35::Position::text(0));
    REQUIRE(y == x);
    const auto expect = [&](const q35::Position& p, const std::function<std::int64_t(int)>& axis) {
        y = x;
        q35::rotate(y, c, p);
        for (int j = 0; j < c.rope_dims / 2; ++j) {
            const double angle = double(axis(j)) * std::pow(1e7, -j * 2.0 / c.rope_dims);
            const auto a = std::size_t(j), b = std::size_t(j + c.rope_dims / 2);
            REQUIRE(near(y[a], x[a] * std::cos(angle) - x[b] * std::sin(angle)));
            REQUIRE(near(y[b], x[a] * std::sin(angle) + x[b] * std::cos(angle)));
        }
        for (auto i = std::size_t(c.rope_dims); i < x.size(); ++i) REQUIRE(y[i] == x[i]); // 192 of 256 channels stay.
    };
    for (const std::int64_t p : {1, 7, 262143}) expect(q35::Position::text(p), [&](int) { return p; });
    // An image cell: time, row, column by turns.
    expect({5, 9, 13, 99}, [](int j) { return j % 3 == 0 ? 5 : j % 3 == 1 ? 9 : 13; });
    c.rope_dims = 16, c.rope_sections = {2, 2, 2, 2};
    expect({5, 9, 13, 99}, [](int j) { return j >= 6 ? 99 : j % 3 == 0 ? 5 : j % 3 == 1 ? 9 : 13; });
}

void delta_tests() {
    constexpr std::size_t d = 128;
    std::vector<float> state(d * d), k(d), v(d), v2(d), out(d);
    k[3] = 1;
    for (std::size_t i = 0; i < d; ++i) v[i] = float(i) - 60, v2[i] = float(i * i % 31);
    const float root = std::sqrt(float(d));
    q35::delta_step(state, k, k, v, 1, 1, out.data());
    for (std::size_t i = 0; i < d; ++i) REQUIRE(near(out[i], v[i] / root));
    q35::delta_step(state, k, k, v2, 0.5f, 1, out.data()); // Full strength replaces what a key held.
    for (std::size_t i = 0; i < d; ++i) REQUIRE(near(out[i], v2[i] / root));
    q35::delta_step(state, k, k, v, 0.5f, 0, out.data());  // Without strength it only fades.
    for (std::size_t i = 0; i < d; ++i) REQUIRE(near(out[i], v2[i] / root / 2));
    std::vector<float> other(d);
    other[4] = 1;
    q35::delta_step(state, other, other, v, 1, 0.25f, out.data());
    for (std::size_t i = 0; i < d; ++i) REQUIRE(near(out[i], v[i] / root / 4) && near(state[i * d + 3], v2[i] / 2));
}

// ---- The whole pass against a naive one ----------------------------------------------------------------------------

// Written from the equations, in double precision, one token at a time and with S[key][value].
struct Oracle {
    using Vec = std::vector<double>;
    const Shape& s;
    std::map<std::string, Vec> t;
    std::map<int, std::vector<Vec>> rows, keys, values; // By block: raw QKV rows, keys and values of all tokens.
    std::map<int, Vec> memory;
    Vec hidden;

    Oracle(const Shape& shape, const WeightIndex& w) : s(shape) {
        std::ifstream in(w.files.at(0), std::ios::binary);
        for (const auto& x : w.tensors) {
            std::vector<float> raw(x.bytes / 4);
            in.seekg(std::streamoff(x.offset));
            in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(x.bytes));
            REQUIRE(in.good());
            t[x.name].assign(raw.begin(), raw.end());
        }
    }
    static double sig(double x) { return 1 / (1 + std::exp(-x)); }
    static double silu(double x) { return x / (1 + std::exp(-x)); }
    static Vec mul(const Vec& m, const Vec& x, std::size_t skip = 0, std::size_t count = 0) {
        const auto n = count ? count : m.size() / x.size();
        Vec y(n);
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t i = 0; i < x.size(); ++i) y[r] += m[(skip + r) * x.size() + i] * x[i];
        return y;
    }
    static Vec rms(const Vec& x, const Vec& gamma) {
        double sum = 0;
        for (const double v : x) sum += v * v;
        Vec y(x);
        for (std::size_t i = 0; i < x.size(); ++i) y[i] *= gamma[i] / std::sqrt(sum / double(x.size()) + 1e-6);
        return y;
    }
    static Vec slice(const Vec& x, std::size_t from, std::size_t n) { return Vec(x.begin() + std::ptrdiff_t(from), x.begin() + std::ptrdiff_t(from + n)); }
    static double dot(const Vec& a, const Vec& b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.0); }
    Vec swiglu(const Vec& x, const std::string& gate, const std::string& up, const std::string& down, std::size_t slab = 0) const {
        const auto F = std::size_t(s.ff);
        auto g = mul(t.at(gate), x, slab * F, F);
        const auto u = mul(t.at(up), x, slab * F, F);
        for (std::size_t i = 0; i < F; ++i) g[i] = silu(g[i]) * u[i];
        return mul(t.at(down), g, slab * x.size(), x.size());
    }
    void turn(Vec& x, const std::array<double, 4>& p) const {
        const auto half = std::size_t(s.rope_dims / 2);
        std::vector<int> axis(half, 3);
        for (std::size_t a = 0; a < 3; ++a) // The n-th channel of axis a sits at 3n + a.
            for (std::size_t n = 0; n < std::size_t(s.sections[a]) && 3 * n + a < half; ++n) axis[3 * n + a] = int(a);
        for (std::size_t j = 0; j < half; ++j) {
            const double angle = p[std::size_t(axis[j])] / std::pow(1e7, double(j) / double(half)), a = x[j], b = x[j + half];
            x[j] = a * std::cos(angle) - b * std::sin(angle);
            x[j + half] = a * std::sin(angle) + b * std::cos(angle);
        }
    }
    Vec linear(int l, const std::string& at, const Vec& x) {
        const std::size_t G = std::size_t(s.key_heads), R = std::size_t(s.value_heads), d = 128;
        auto& past = rows[l];
        past.push_back(mul(t.at(at + "attn_qkv.weight"), x));
        Vec mixed(past.back().size());
        const auto& kernel = t.at(at + "ssm_conv1d.weight");
        for (std::size_t c = 0; c < mixed.size(); ++c) {
            for (std::size_t back = 0; back < std::min<std::size_t>(4, past.size()); ++back)
                mixed[c] += past[past.size() - 1 - back][c] * kernel[4 * c + 3 - back];
            mixed[c] = silu(mixed[c]);
        }
        const auto beta = mul(t.at(at + "ssm_beta.weight"), x), alpha = mul(t.at(at + "ssm_alpha.weight"), x);
        const auto z = mul(t.at(at + "attn_gate.weight"), x);
        auto& S = memory[l];
        S.resize(R * d * d);
        Vec out;
        for (std::size_t h = 0; h < R; ++h) {
            auto q = slice(mixed, h % G * d, d), k = slice(mixed, (G + h % G) * d, d);
            const auto v = slice(mixed, (2 * G + h) * d, d);
            for (auto* x2 : {&q, &k}) {
                const double length = std::sqrt(dot(*x2, *x2) + 1e-6);
                for (auto& value : *x2) value /= length;
            }
            const double decay = std::exp(t.at(at + "ssm_a")[h] * std::log(1 + std::exp(alpha[h] + t.at(at + "ssm_dt.bias")[h])));
            double* const M = S.data() + h * d * d; // [key][value]
            Vec read(d), o(d);
            for (std::size_t i = 0; i < d; ++i)
                for (std::size_t j = 0; j < d; ++j) read[j] += k[i] * (M[i * d + j] *= decay);
            for (std::size_t i = 0; i < d; ++i)
                for (std::size_t j = 0; j < d; ++j) o[j] += q[i] * (M[i * d + j] += k[i] * sig(beta[h]) * (v[j] - read[j]));
            for (auto& value : o) value /= std::sqrt(double(d));
            o = rms(o, t.at(at + "ssm_norm.weight"));
            for (std::size_t j = 0; j < d; ++j) out.push_back(o[j] * silu(z[h * d + j]));
        }
        return mul(t.at(at + "ssm_out.weight"), out);
    }
    Vec full(int l, const std::string& at, const Vec& x, const std::array<double, 4>& p) {
        const auto D = std::size_t(s.D), H = std::size_t(s.heads), K = std::size_t(s.kv);
        const auto qg = mul(t.at(at + "attn_q.weight"), x), k = mul(t.at(at + "attn_k.weight"), x);
        Vec turned;
        for (std::size_t h = 0; h < K; ++h) {
            auto part = rms(slice(k, h * D, D), t.at(at + "attn_k_norm.weight"));
            turn(part, p);
            turned.insert(turned.end(), part.begin(), part.end());
        }
        keys[l].push_back(turned);
        values[l].push_back(mul(t.at(at + "attn_v.weight"), x));
        Vec out;
        for (std::size_t h = 0; h < H; ++h) {
            auto q = rms(slice(qg, 2 * h * D, D), t.at(at + "attn_q_norm.weight"));
            turn(q, p);
            Vec sum(D);
            double total = 0;
            for (std::size_t c = 0; c < keys[l].size(); ++c) {
                const auto from = h * K / H * D;
                const double weight = std::exp(dot(q, slice(keys[l][c], from, D)) / std::sqrt(double(D)));
                total += weight;
                for (std::size_t i = 0; i < D; ++i) sum[i] += weight * values[l][c][from + i];
            }
            for (std::size_t i = 0; i < D; ++i) out.push_back(sum[i] / total * sig(qg[(2 * h + 1) * D + i]));
        }
        return mul(t.at(at + "attn_output.weight"), out);
    }
    Vec feed(const std::string& at, const Vec& x) const {
        if (!s.moe()) return swiglu(x, at + "ffn_gate.weight", at + "ffn_up.weight", at + "ffn_down.weight");
        auto p = mul(t.at(at + "ffn_gate_inp.weight"), x);
        for (auto& v : p) v = std::exp(v); // Any common factor drops out below.
        std::set<std::size_t> chosen;
        while (chosen.size() < std::size_t(s.top)) {
            std::size_t best = p.size();
            for (std::size_t e = 0; e < p.size(); ++e)
                if (!chosen.contains(e) && (best == p.size() || p[e] > p[best])) best = e;
            chosen.insert(best);
        }
        double total = 0;
        for (const auto e : chosen) total += p[e];
        auto out = swiglu(x, at + "ffn_gate_shexp.weight", at + "ffn_up_shexp.weight", at + "ffn_down_shexp.weight");
        const double gate = sig(dot(t.at(at + "ffn_gate_inp_shexp.weight"), x));
        for (auto& v : out) v *= gate;
        for (const auto e : chosen) {
            const auto part = swiglu(x, at + "ffn_gate_exps.weight", at + "ffn_up_exps.weight", at + "ffn_down_exps.weight", e);
            for (std::size_t i = 0; i < out.size(); ++i) out[i] += p[e] / total * part[i];
        }
        return out;
    }
    void block(int l, Vec& x, const std::array<double, 4>& p) {
        const auto at = "blk." + std::to_string(l) + ".";
        const auto input = rms(x, t.at(at + "attn_norm.weight"));
        const auto mixed = t.contains(at + "ssm_a") ? linear(l, at, input) : full(l, at, input, p);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += mixed[i];
        const auto fed = feed(at, rms(x, t.at(at + "post_attention_norm.weight")));
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += fed[i];
    }
    std::vector<float> head() const {
        const auto y = mul(t.at(s.tied ? "token_embd.weight" : "output.weight"), hidden);
        return {y.begin(), y.end()};
    }
    std::vector<float> step(int id, const std::array<double, 4>& p) {
        auto x = slice(t.at("token_embd.weight"), std::size_t(id * s.E), std::size_t(s.E));
        for (int l = 0; l < s.blocks - s.nextn; ++l) block(l, x, p);
        hidden = rms(x, t.at("output_norm.weight"));
        return head();
    }
    std::vector<float> draft(int id, const std::array<double, 4>& p) {
        const int l = s.blocks - 1;
        const auto at = "blk." + std::to_string(l) + ".nextn.";
        auto pair = rms(slice(t.at("token_embd.weight"), std::size_t(id * s.E), std::size_t(s.E)), t.at(at + "enorm.weight"));
        const auto from = rms(hidden, t.at(at + "hnorm.weight"));
        pair.insert(pair.end(), from.begin(), from.end());
        auto x = mul(t.at(at + "eh_proj.weight"), pair);
        block(l, x, p);
        hidden = rms(x, t.at(at + "shared_head_norm.weight"));
        return head();
    }
};

struct TempDir {
    fs::path path = fs::temp_directory_path() / ("qwen35-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempDir() { fs::create_directory(path); }
    ~TempDir() { std::error_code ignored; fs::remove_all(path, ignored); }
};

// Joins matrices with the same input, row after row, and slab by slab for experts.
void fuse(WeightIndex& w, const std::string& a, const std::string& b, const std::string& joined, const fs::path& file, int slabs = 1) {
    const auto find = [&](const std::string& name) { return std::ranges::find(w.tensors, name, &Tensor::name); };
    const auto one = *find(a), two = *find(b);
    std::fstream io(file, std::ios::binary | std::ios::in | std::ios::out);
    const auto read = [&](const Tensor& t) {
        std::vector<char> data(t.bytes);
        io.seekg(std::streamoff(t.offset));
        io.read(data.data(), std::streamsize(data.size()));
        return data;
    };
    const auto first = read(one), second = read(two);
    io.seekp(0, std::ios::end);
    Tensor t{joined, one.type, 0, one.dimensions, Bytes(io.tellp()), one.bytes + two.bytes};
    t.dimensions[1] += two.dimensions[1];
    for (std::size_t s = 0; s < std::size_t(slabs); ++s)
        for (const auto* part : {&first, &second}) {
            const auto size = part->size() / std::size_t(slabs);
            io.write(part->data() + s * size, std::streamsize(size));
        }
    REQUIRE(io.good());
    w.tensors.erase(find(a));
    w.tensors.erase(find(b));
    w.tensors.push_back(t);
}

void pass_tests(const Shape& s) {
    const TempDir dir;
    const auto file = dir.path / "tiny.bin";
    WeightIndex w;
    {
        std::ofstream data(file, std::ios::binary);
        w = model(s, {}, &data);
        REQUIRE(data.good());
    }
    w.files = {file};
    const std::vector<std::int32_t> ids{3, 1, 4, 1, 5, 9, 2, 6};
    const auto V = std::size_t(s.vocab);

    q35::Reference whole(w);
    std::map<std::string, int> seen;
    whole.trace = [&](std::string_view name, int, std::span<const float> rows) {
        ++seen[std::string(name)];
        for (const float v : rows) REQUIRE(std::isfinite(v));
    };
    const auto rows = whole.forward(ids, true);
    whole.trace = {};
    REQUIRE(seen["layer_out"] == s.blocks - s.nextn && seen["delta_state"] == 3 && seen["attention_pregate"] == 1);
    REQUIRE(seen["routes"] == (s.moe() ? s.blocks - s.nextn : 0) && seen["logits"] == 1);
    Oracle oracle(s, w);
    for (std::size_t t = 0; t < ids.size(); ++t) {
        const double p = double(t);
        REQUIRE(near(std::span(rows).subspan(t * V, V), oracle.step(ids[t], {p, p, p, 0}), 1e-3, 1e-4));
    }
    if (s.nextn) {
        REQUIRE(near(whole.draft(7, q35::Position::text(8)), oracle.draft(7, {8, 8, 8, 0}), 1e-3, 1e-4));
        REQUIRE(near(whole.draft(8, q35::Position::text(9)), oracle.draft(8, {9, 9, 9, 0}), 1e-3, 1e-4));
    } else REQUIRE(has(error_of([&] { whole.draft(7, {}); }), "no draft block"));

    // However the tokens arrive and however many threads work: the same bits, also behind a checkpoint.
    const std::span<const float> last(rows.data() + 7 * V, V);
    q35::Reference parts(w, {3, false});
    parts.forward(std::span(ids).first(1));
    parts.forward(std::span(ids).subspan(1, 4));
    const auto checkpoint = parts.state();
    REQUIRE(std::ranges::equal(parts.forward(std::span(ids).subspan(5)), last));
    parts.forward(std::vector<std::int32_t>{0, 0, 0});
    parts.state() = checkpoint;
    REQUIRE(parts.state().tokens == 5 && std::ranges::equal(parts.forward(std::span(ids).subspan(5)), last));
    parts.reset();
    REQUIRE(std::ranges::equal(parts.forward(ids), last));

    // Positions of an image: rows and columns of a grid at one time.
    std::vector<q35::Position> grid;
    for (std::int64_t i = 0; i < 8; ++i) grid.push_back(i < 2 ? q35::Position::text(i) : q35::Position{2, 2 + i / 3, 2 + i % 3, 0});
    q35::Reference image(w);
    const auto seen_image = image.forward(ids, true, grid);
    Oracle again(s, w);
    for (std::size_t t = 0; t < ids.size(); ++t)
        REQUIRE(near(std::span(seen_image).subspan(t * V, V), again.step(ids[t], {double(grid[t].t), double(grid[t].h), double(grid[t].w), 0}), 1e-3, 1e-4));
    REQUIRE(!near(std::span(seen_image).last(V), last));

    // Q8_0 keys and values change the result, but little.
    q35::Reference q8(w, {1, true});
    const auto rounded = q8.forward(ids);
    REQUIRE(!std::ranges::equal(rounded, last) && near(rounded, last, 0.02, 0.05));

    // Files that join matrices are the same model.
    auto joined = w;
    fuse(joined, "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.attn_qkv_gate.weight", file);
    fuse(joined, "blk.1.ssm_beta.weight", "blk.1.ssm_alpha.weight", "blk.1.ssm_beta_alpha.weight", file);
    fuse(joined, "blk.3.attn_q.weight", "blk.3.attn_k.weight", "joined", file);
    fuse(joined, "joined", "blk.3.attn_v.weight", "blk.3.attn_qkv.weight", file);
    if (s.moe()) fuse(joined, "blk.2.ffn_gate_exps.weight", "blk.2.ffn_up_exps.weight", "blk.2.ffn_gate_up_exps.weight", file, s.experts);
    REQUIRE(std::ranges::equal(q35::Reference(joined).forward(ids), last));
    REQUIRE(q35::read_manifest(joined).expert_bytes() == q35::read_manifest(w).expert_bytes());

    REQUIRE(!error_of([&] { whole.forward({}); }).empty());
    REQUIRE(!error_of([&] { whole.forward(std::vector<std::int32_t>{s.vocab}); }).empty());
}

// ---- Manifests -----------------------------------------------------------------------------------------------------

void manifest_tests() {
    // Tensor bytes, routed bytes and cache sizes of the published files.
    const auto check = [](const WeightIndex& w, Bytes bytes, Bytes routed, double state_mib, Bytes kv, int gdn, int full) {
        const auto m = q35::read_manifest(w);
        const auto& c = m.config;
        REQUIRE(w.bytes == bytes && m.expert_bytes() == routed);
        REQUIRE(c.recurrent_layers() == gdn && c.full_layers() == full);
        REQUIRE(double(Bytes(gdn) * c.state_bytes_per_layer()) / double(MiB) == state_mib);
        REQUIRE(Bytes(full) * c.kv_bytes_per_token(true) == kv && Bytes(full) * c.kv_bytes_per_token(false) == kv * 32 / 17);
        REQUIRE(needs_qwen35(w).kv_per_token == kv && needs_qwen35(w).experts == routed);
        REQUIRE(needs_qwen35(w).dense == bytes - routed - m.draft_bytes());
        return m;
    };
    auto m = check(index_38_4b(), 2772477952, 0, 50.25, 17408, 24, 8);
    REQUIRE(m.config.draft && m.config.tied && m.config.layers == 32 && m.blocks.size() == 33 && m.draft_bytes() > 0);
    REQUIRE(m.head.tensor == m.embed.tensor && m.blocks[32].head_norm && !m.blocks[32].head);
    check(index_4b(), 2729969664, 0, 50.25, 17408, 24, 8);
    check(index_9b(), 5669554176, 0, 50.25, 17408, 24, 8);
    check(index_27b(), 16729819136, 0, 149.625, 34816, 48, 16);
    m = check(index_35b(), 22005033472, 19461570560, 62.8125, 10880, 30, 10);
    REQUIRE(m.config.moe && !m.config.tied && needs_qwen35(index_35b()).max_expert == 1900544);
    check(index_122b(), 76525965312, 70061654016, 149.0625, 13056, 36, 12);

    REQUIRE(identify(index_4b().model) == "qwen35" && identify(index_38_4b().model) == "qwen35");
    REQUIRE(identify(index_122b().model) == "qwen35moe" && qwen35_family("qwen35moe") && !qwen35_family("qwen4-35b-a3b"));
    REQUIRE(identify({"qwen35", 32, 4096, 256, 8}) == "unknown" && identify({"qwen35moe", 40, 2048}) == "unknown");
    REQUIRE(has(qwen35_unavailable(index_9b().model), "qwen35") && has(qwen35_unavailable(index_9b().model), "--plan-only"));

    // Each defect is named.
    const auto broken = [](const std::function<void(WeightIndex&)>& change, const Shape& s = shape_9b) {
        auto w = model(s);
        change(w);
        return error_of([&] { q35::read_manifest(w); });
    };
    const auto at = [](WeightIndex& w, const std::string& name) -> Tensor& { return *std::ranges::find(w.tensors, name, &Tensor::name); };
    REQUIRE(broken([](WeightIndex&) {}).empty() && broken([](WeightIndex&) {}, shape_35b).empty());
    REQUIRE(has(broken([&](WeightIndex& w) { at(w, "blk.5.ssm_a").name = "blk.5.ssm_b"; }), "missing tensor blk.5.ssm_a"));
    REQUIRE(has(broken([&](WeightIndex& w) { at(w, "blk.7.attn_k.weight").dimensions[1] = 512; }), "blk.7.attn_k.weight is [4096, 512], expected [4096, 1024]"));
    REQUIRE(has(broken([&](WeightIndex& w) { at(w, "blk.0.ffn_up.weight").type = NVFP4; }), "blk.0.ffn_up.weight has the unsupported GGML type 40"));
    REQUIRE(has(broken([&](WeightIndex& w) { at(w, "blk.0.ffn_up.weight").bytes -= 4; }), "wrong byte count"));
    REQUIRE(has(broken([&](WeightIndex& w) { at(w, "blk.0.ssm_conv1d.weight").type = Q8_0; }), "blk.0.ssm_conv1d.weight"));
    REQUIRE(has(broken([](WeightIndex& w) { w.tensors.push_back({"blk.0.attn_qkv.bias", 0, 0, {8192}, 0, 32768}); }), "unexpected tensor blk.0.attn_qkv.bias"));
    REQUIRE(has(broken([](WeightIndex& w) { w.tensors.push_back(w.tensors.back()); }), "duplicate"));
    REQUIRE(has(broken([](WeightIndex& w) { w.tensors.push_back({"d2t", 26, 0, {8}, 0, 32}); }), "drafter"));
    REQUIRE(has(broken([](WeightIndex& w) { w.metadata.erase("qwen35.ssm.group_count"); }), "missing metadata qwen35.ssm.group_count"));
    REQUIRE(has(broken([](WeightIndex& w) { w.metadata["qwen35.full_attention_interval"] = 0; }), "full_attention_interval"));
    REQUIRE(has(broken([](WeightIndex& w) { w.metadata["qwen35.rope.scaling.factor"] = 4; }), "rope.scaling.factor"));
    REQUIRE(has(broken([](WeightIndex& w) { w.metadata["qwen35.ssm.inner_size"] = 4000; }), "linear attention"));
    REQUIRE(has(broken([](WeightIndex& w) { w.metadata["qwen35.attention.head_count"] = 1e12; }), "out of range"));
    REQUIRE(has(broken([](WeightIndex& w) { w.arrays.clear(); }), "rope.dimension_sections"));
    REQUIRE(broken([](WeightIndex& w) { w.metadata["qwen35moe.feed_forward_length"] = 0; }, shape_35b).empty()); // Has no dense blocks.
    REQUIRE(has(broken([](WeightIndex& w) { w.metadata["qwen35moe.expert_used_count"] = 257; }, shape_35b), "experts"));
    // The list of layer kinds counts, not the interval.
    std::vector<double> kinds(32);
    for (std::size_t i = 0; i < 32; ++i) kinds[i] = i % 4 != 3;
    REQUIRE(broken([&](WeightIndex& w) { w.arrays["qwen35.attention.recurrent_layers"] = kinds; w.metadata["qwen35.full_attention_interval"] = 7; }).empty());
    kinds[0] = 0;
    REQUIRE(has(broken([&](WeightIndex& w) { w.arrays["qwen35.attention.recurrent_layers"] = kinds; }), "blk.0.attn_qkv.weight is [4096, 8192], expected"));
    // A file may keep the count of a draft block it dropped.
    auto target = index_38_4b();
    std::erase_if(target.tensors, [](const Tensor& t) { return t.name.starts_with("blk.32."); });
    m = q35::read_manifest(target);
    REQUIRE(!m.config.draft && m.config.layers == 32 && m.blocks.size() == 32 && !m.draft_bytes());
}

// ---- Placement -----------------------------------------------------------------------------------------------------

GpuInfo gpu(int id, bool fast, unsigned vram_gib = 16) {
    GpuInfo g{};
    g.hip_ordinal = id;
    g.arch = fast ? "gfx1201" : "gfx1200";
    g.name = fast ? "AMD Radeon RX 9070 XT" : "AMD Radeon RX 9060 XT";
    g.vram_total = vram_gib * GiB;
    g.vram_free = g.vram_total - 300 * MiB;
    g.wddm_known = g.display_known = true;
    g.wddm_budget = g.vram_total - 400 * MiB;
    return g;
}
HardwareProfile pc(unsigned ram, std::vector<GpuInfo> gpus) {
    HardwareProfile h{};
    h.total_ram = ram * GiB;
    h.available_ram = h.available_commit = h.total_ram - 6 * GiB;
    h.commit_limit = h.total_ram;
    h.threads = h.topo.physical = h.topo.logical = 16;
    h.cpu.avx2 = h.cpu.fma = true;
    h.gpus = std::move(gpus);
    for (auto& g : h.gpus) g.wddm_shared_known = true, g.wddm_shared_budget = h.total_ram / 2;
    return h;
}

// What holds for every plan that claims to run.
const Qwen35Plan& sound(const PlacementPlan& p, const HardwareProfile& h, unsigned layers) {
    REQUIRE(p.runnable && !p.shortfall);
    const auto& q = std::get<Qwen35Plan>(p.backend);
    REQUIRE(q.ranks.size() == p.budget.gpu_ids.size() && p.budget.gpu_available.size() == q.ranks.size());
    unsigned next = q.host_layers;
    Bytes resident = 0;
    for (std::size_t g = 0; g < q.ranks.size(); ++g) {
        const auto& r = q.ranks[g];
        REQUIRE(r.gpu == p.budget.gpu_ids[g] && r.first_layer == next && r.layers > 0);
        REQUIRE(p.budget.gpu_weights[g] + p.budget.gpu_kv[g] + p.budget.gpu_scratch[g] <= p.budget.gpu_available[g]);
        REQUIRE(r.scratch_bytes <= 512 * MiB);
        next += r.layers;
        resident += r.expert_bytes;
    }
    REQUIRE(next == layers && q.layers == layers);
    REQUIRE(resident <= q.expert_bytes && q.host_pinned_bytes <= q.host_arena_bytes);
    REQUIRE(resident + q.host_arena_bytes + q.file_expert_bytes >= q.expert_bytes); // Every expert has a place.
    REQUIRE(p.budget.host_weights + q.checkpoint_bytes + p.budget.host_reserve <= h.available_ram);
    REQUIRE(q.checkpoint_bytes == q.checkpoint_slots * q.state_bytes);
    // The JSON of --plan-only.
    const auto parsed = json::parse(plan_json(q));
    REQUIRE(json::member(&parsed, "ranks")->get_if<json::Array>()->size() == q.ranks.size());
    REQUIRE(*json::string_member(&parsed, "mode") == (q.ranks.size() == 2 ? "dual" : "single"));
    return q;
}

void plan_tests() {
    const auto single = [](unsigned ram) { return pc(ram, {gpu(0, true)}); };
    const auto dual = [](unsigned ram) { return pc(ram, {gpu(0, true), gpu(1, false)}); };
    UserRequest u;
    u.context = 32768;
    auto full = u;
    full.context = 262144;

    for (const unsigned ram : {32u, 64u, 192u}) {
        const auto h = single(ram);
        // The small ones fit one card with their whole context.
        for (const auto& w : {index_4b(), index_38_4b(), index_9b()})
            for (const auto& request : {u, full}) {
                const auto p = make_plan(h, nullptr, w, request);
                const auto& q = sound(p, h, 32);
                REQUIRE(!q.moe && !q.host_layers && !q.host_embedding && q.kv_q8 && q.prefill_chunk >= 512);
                REQUIRE(q.ranks[0].kv_bytes == Bytes(17408) * request.context && q.state_bytes == 52690944 && !q.host_arena_bytes);
                REQUIRE(q.checkpoint_slots >= 8 && q.checkpoint_interval == 4096);
            }
        // 27B leaves a few layers to the CPU, and more of them with a longer context.
        const auto near27 = make_plan(h, nullptr, index_27b(), u), far27 = make_plan(h, nullptr, index_27b(), full);
        const auto& q = sound(near27, h, 64);
        REQUIRE(q.host_embedding && q.host_layers > 0 && q.host_layers < 16);
        REQUIRE(sound(far27, h, 64).host_layers > q.host_layers);

        const auto routed = make_plan(h, nullptr, index_35b(), u);
        const auto& e = sound(routed, h, 40);
        REQUIRE(e.moe && e.host_embedding && !e.host_layers && !e.file_expert_bytes && e.prefill_chunk == 4096);
        REQUIRE(e.ranks[0].expert_bytes > 10 * GiB && e.ranks[0].expert_bytes < e.expert_bytes && e.ranks[0].expert_bytes % 1900544 == 0);
        REQUIRE(ram == 32 ? e.host_pinned_bytes < 15 * GiB : e.host_pinned_bytes == e.expert_bytes);
        REQUIRE(e.ranks[0].kv_bytes == Bytes(10880) * 32768);
        const auto large = make_plan(h, nullptr, index_122b(), u);
        const auto& f = sound(large, h, 48);
        REQUIRE((f.file_expert_bytes > 0) == (ram < 192) && f.host_pinned_bytes <= Bytes(ram) * GiB / 2);
        REQUIRE(ram < 192 || f.host_arena_bytes == f.expert_bytes);

        const auto h2 = dual(ram);
        // One card is faster while it holds everything.
        const auto small = make_plan(h2, nullptr, index_9b(), full);
        REQUIRE(sound(small, h2, 32).ranks.size() == 1 && small.budget.gpu_ids == std::vector<int>{0});
        auto both = u;
        both.secondary = 1;
        const auto asked = make_plan(h2, nullptr, index_9b(), both);
        REQUIRE(sound(asked, h2, 32).ranks.size() == 2);
        for (const auto& request : {u, full}) {
            const auto p27 = make_plan(h2, nullptr, index_27b(), request);
            const auto& d = sound(p27, h2, 64);
            REQUIRE(d.ranks.size() == 2 && !d.host_layers && d.ranks[0].layers >= d.ranks[1].layers);
            const auto p35 = make_plan(h2, nullptr, index_35b(), request);
            const auto& r = sound(p35, h2, 40);
            REQUIRE(r.ranks.size() == 2 && r.ranks[0].expert_bytes + r.ranks[1].expert_bytes == r.expert_bytes);
            REQUIRE(!r.host_arena_bytes && !p35.budget.host_mapped);
        }
        const auto p122 = make_plan(h2, nullptr, index_122b(), u);
        const auto& s = sound(p122, h2, 48);
        REQUIRE(s.ranks.size() == 2 && s.ranks[0].expert_bytes > 8 * GiB && s.ranks[1].expert_bytes > 8 * GiB);
        both.secondary = -1;
        const auto alone = make_plan(h2, nullptr, index_35b(), both);
        REQUIRE(sound(alone, h2, 40).ranks.size() == 1);
    }

    // The format of the cache.
    const auto h = single(64);
    for (const auto& [value, bytes] : {std::pair{"0", 32768}, std::pair{"1", 17408}}) {
        set_env("MOFU_QWEN35_KV_Q8", value);
        const auto p = make_plan(h, nullptr, index_9b(), u);
        const auto& q = sound(p, h, 32);
        REQUIRE(q.kv_q8 == (bytes == 17408) && q.ranks[0].kv_bytes == Bytes(bytes) * 32768 && p.needs.kv_per_token == Bytes(bytes));
    }
    set_env("MOFU_QWEN35_KV_Q8", nullptr);
    REQUIRE(kvq8::cache_bytes(true, 4, 256) * 2 * 8 == 17408);

    // The longest context is the file's, up to 1M.
    for (const auto& [length, longest] : {std::pair{32768.0, 32768u}, std::pair{262144.0, 262144u}, std::pair{1048576.0, 1048576u}, std::pair{4e6, 1048576u}}) {
        auto w = index_9b();
        w.metadata["qwen35.context_length"] = length;
        REQUIRE(max_context(w) == longest);
        auto request = u;
        request.context = longest;
        const auto p = make_plan(dual(64), nullptr, w, request); // 17 GiB of keys and values at 1M: two cards.
        REQUIRE(sound(p, dual(64), 32).context == longest && std::get<Qwen35Plan>(p.backend).ranks.size() == (longest > 262144 ? 2u : 1u));
        ++request.context;
        REQUIRE(has(error_of([&] { make_plan(h, nullptr, w, request); }), "supports up to " + std::to_string(longest)));
    }

    // Snapshots of the recurrent state cover the context, within a share of the RAM.
    const auto slots = [&](unsigned ram, const WeightIndex& w) { const auto p = make_plan(single(ram), nullptr, w, full); return std::get<Qwen35Plan>(p.backend).checkpoint_slots; };
    REQUIRE(slots(192, index_9b()) == 64 && slots(64, index_9b()) == 64 && slots(32, index_9b()) == 20);

    // What does not work says why.
    auto w = index_35b();
    std::ranges::find(w.tensors, "blk.3.ffn_up_exps.weight", &Tensor::name)->type = NVFP4;
    auto p = make_plan(h, nullptr, w, u);
    REQUIRE(!p.runnable && p.shortfall && has(p.rationale.back(), "blk.3.ffn_up_exps.weight"));
    REQUIRE(!make_plan(pc(64, {}), nullptr, index_9b(), u).runnable);
    auto drafted = u;
    drafted.draft_path = "drafter.gguf";
    REQUIRE(has(error_of([&] { make_plan(h, nullptr, index_9b(), drafted); }), "--draft"));
    auto busy = single(32);
    busy.available_ram = busy.available_commit = 5 * GiB;
    REQUIRE(!make_plan(busy, nullptr, index_35b(), u).runnable);
    REQUIRE(!make_plan(pc(32, {gpu(0, false, 8)}), nullptr, index_9b(), full).runnable ||
            std::get<Qwen35Plan>(make_plan(pc(32, {gpu(0, false, 8)}), nullptr, index_9b(), full).backend).host_layers > 0);
    // Another program's memory counts.
    auto shared = single(64);
    shared.gpus[0].wddm_shared_usage = 26 * GiB;
    p = make_plan(shared, nullptr, index_35b(), u);
    const auto& q = sound(p, shared, 40);
    REQUIRE(q.host_pinned_bytes <= 5 * GiB && q.host_arena_bytes > q.host_pinned_bytes && !q.file_expert_bytes);
}

// ---- Prompts and replies -------------------------------------------------------------------------------------------

struct Golden { const char *messages, *tools, *prompt; };
const Golden goldens[] = {
#include "qwen35_chat_goldens.inc"
};
constexpr std::string_view opened = "<|im_start|>assistant\n<think>\n", closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
// The parts of the two templates that decide how a prompt is built.
constexpr std::string_view marks = "<|im_start|> ns.last_query_index <function= <tool_response> ";
const std::string quiet = std::string(marks) + "{%- if enable_thinking is defined and enable_thinking is true %}";
const std::string thoughtful = std::string(marks) + "{%- if enable_thinking is defined and enable_thinking is false %}";

std::vector<ChatMessage> conversation(const char* text) {
    std::vector<ChatMessage> out;
    const auto list = json::parse(text);
    for (const auto& item : *list.get_if<json::Array>()) {
        auto& m = out.emplace_back();
        m.role = *json::string_member(&item, "role");
        m.content = *json::string_member(&item, "content");
        if (const auto* reasoning = json::string_member(&item, "reasoning_content")) m.reasoning = *reasoning;
        if (const auto* calls = json::member(&item, "tool_calls"))
            for (const auto& call : *calls->get_if<json::Array>()) {
                const auto* function = json::member(&call, "function");
                m.calls.push_back({"", *json::string_member(function, "name"), json::serialize(*json::member(function, "arguments"))});
            }
    }
    return out;
}

void template_tests(std::string_view jinja, std::string_view family, bool thinks) {
    for (const auto& g : goldens) {
        const auto messages = conversation(g.messages);
        const auto tools = json::parse(g.tools);
        const auto& list = *tools.get_if<json::Array>();
        std::size_t begin = 0;
        REQUIRE(format_chat(messages, jinja, family, false, list) == g.prompt);
        REQUIRE(format_chat(messages, jinja, family, true, list, &begin) == g.prompt + std::string(thinks ? opened : closed));
        REQUIRE(begin == std::string_view(g.prompt).size());
        REQUIRE(format_chat(messages, jinja, family, true, list, nullptr, std::nullopt, "on") == g.prompt + std::string(opened));
        REQUIRE(format_chat(messages, jinja, family, true, list, nullptr, std::nullopt, "off") == g.prompt + std::string(closed));
    }
    REQUIRE(reply_style(jinja, family) == ReplyStyle::QwenXml);
    // What the template refuses.
    const auto refused = [&](std::vector<ChatMessage> m) { return error_of([&] { format_chat(m, jinja, family); }); };
    REQUIRE(has(refused({{"user", "a"}, {"system", "b"}}), "system messages"));
    REQUIRE(has(refused({{"system", "b"}}), "user message") && has(refused({{"user", "a"}, {"critic", "b"}}), "roles"));
}

void reply_tests() {
    const auto tools = json::parse(R"([{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":
        {"s":{"type":"string"},"n":{"type":["integer","null"]},"b":{"type":"boolean"},"l":{"type":"array"}}}}}])");
    const auto& list = *tools.get_if<json::Array>();
    struct Reply { std::string text, thought; std::vector<ToolCall> calls; };
    // A reply to a prompt that opened a thought starts inside of it. Cut the stream everywhere.
    const auto parse = [&](std::string_view input, bool open) {
        Reply first;
        for (std::size_t width = input.size(); width; --width) {
            Reply r;
            ReplyParser parser(ReplyStyle::QwenXml, list, {[&](std::string_view s) { r.text += s; }, [&](std::string_view s) { r.thought += s; },
                                                           [&](ToolCall c) { r.calls.push_back(std::move(c)); }});
            if (open) parser.push("<think>");
            for (std::size_t i = 0; i < input.size(); i += width) parser.push(input.substr(i, width));
            parser.finish();
            if (width == input.size()) first = r;
            REQUIRE(r.text == first.text && r.thought == first.thought && r.calls.size() == first.calls.size());
        }
        return first;
    };
    auto r = parse("I should <b>add</b>.\n</think>\n\n4", true);
    REQUIRE(r.thought == "I should <b>add</b>." && r.text == "4" && r.calls.empty());
    r = parse("4", false);
    REQUIRE(r.text == "4" && r.thought.empty());
    r = parse("cut off", true);
    REQUIRE(r.text.empty() && r.thought == "cut off");
    // Arguments come back in the spelling the template shows them in. A call inside a thought is a thought.
    r = parse("maybe <tool_call>\n</think>\n\nLet me see.\n\n<tool_call>\n<function=f>\n<parameter=s>\nTrue\n</parameter>\n<parameter=n>\nNone\n"
              "</parameter>\n<parameter=b>\nFalse\n</parameter>\n<parameter=l>\n[1, \"x\"]\n</parameter>\n</function>\n</tool_call>", true);
    REQUIRE(r.thought == "maybe <tool_call>" && r.text == "Let me see." && r.calls.size() == 1);
    REQUIRE(r.calls[0].name == "f" && r.calls[0].arguments == R"({"s":"True","n":null,"b":false,"l":[1,"x"]})");

    // Structured output: behind a closed thought the grammar rules from the first byte, behind an open one from its end.
    const auto start = [](std::string_view header) { return json_reply_envelope(ReplyStyle::QwenXml, header).reasoning; };
    REQUIRE(start(closed) == ReasoningStart::Final && start(opened) == ReasoningStart::Open);
    JsonDecodeState plain(compile_json_object(), json_reply_envelope(ReplyStyle::QwenXml, closed));
    REQUIRE(!plain.advance("so {") && plain.advance("{\"a\": 1}") && plain.can_finish());
    JsonDecodeState thinking(compile_json_object(), json_reply_envelope(ReplyStyle::QwenXml, opened));
    ReplyChunks chunks;
    REQUIRE(thinking.advance("hm {\n</think>\n\n{\"a\": 1}", &chunks) && thinking.can_finish());
    REQUIRE(has(chunks.reasoning, "hm {") && chunks.content == "{\"a\": 1}");

    REQUIRE(has(error_of([] { format_chat(std::vector<ChatMessage>{{"user", "a"}}, "<|im_start|>", "qwen35"); }), "--no-chat-template"));
    // Other ChatML models are written as before.
    REQUIRE(format_chat(std::vector<ChatMessage>{{"user", " a"}}, "<|im_start|>", "qwen3") == "<|im_start|>user\n a<|im_end|>\n<|im_start|>assistant\n");
}

// ---- Real files ----------------------------------------------------------------------------------------------------

std::string tensor_types(const WeightIndex& w) {
    std::map<std::uint32_t, int> count;
    for (const auto& t : w.tensors) ++count[t.type];
    std::string out;
    for (const auto& [type, n] : count) out += std::string(out.empty() ? "" : ", ") + std::to_string(n) + " " + kernels::qtype_name(static_cast<kernels::QType>(type));
    return out;
}

// The server around the tokenizer of the file: what a request turns into.
void request_tests(const Tokenizer& tokenizer, bool thinks) {
    const OpenAiApi api(tokenizer, "qwen35", 8192);
    const auto prompt = [&](const std::string& fields) {
        const auto made = api.prepare({"POST", "/v1/chat/completions", "", R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":8)" + fields + "}"});
        if (const auto* error = std::get_if<HttpResponse>(&made)) throw std::runtime_error(error->body);
        return std::get<CompletionRequest>(made);
    };
    const auto ends = [&](const CompletionRequest& r, std::string_view tail) { return tokenizer.decode(r.generation.prompt_tokens).ends_with(tail); };
    auto r = prompt("");
    REQUIRE(ends(r, thinks ? opened : closed) && r.thought == (thinks ? "<think>" : "") && r.generation.reply_header > 0);
    r = prompt(R"(,"chat_template_kwargs":{"enable_thinking":true})");
    REQUIRE(ends(r, opened) && r.thought == "<think>");
    r = prompt(R"(,"chat_template_kwargs":{"enable_thinking":false},"response_format":{"type":"json_object"})");
    REQUIRE(ends(r, closed) && r.thought.empty() && r.generation.json_grammar && r.generation.json_reply.reasoning == ReasoningStart::Final);
    r = prompt(R"(,"chat_template_kwargs":{"enable_thinking":true},"response_format":{"type":"json_object"})");
    REQUIRE(r.generation.json_reply.reasoning == ReasoningStart::Open && r.generation.visible_tokens.size() >= 2);
    // A demanded call closes the thought first.
    r = prompt(R"(,"chat_template_kwargs":{"enable_thinking":true},"tool_choice":"required","tools":[{"type":"function","function":{"name":"f"}}])");
    REQUIRE(ends(r, std::string(closed) + "<tool_call>\n<function=f>\n") && r.thought.empty());
    REQUIRE(!error_of([&] { prompt(R"(,"chat_template_kwargs":{"enable_thinking":1})"); }).empty());
}

void file_tests(const fs::path& path) {
    const auto w = inspect(path);
    const auto m = q35::read_manifest(w);
    const auto& c = m.config;
    const auto family = identify(w.model);
    REQUIRE(family == (c.moe ? "qwen35moe" : "qwen35") && max_context(w) == unsigned(c.context));
    REQUIRE(c.rope_sections == (std::array<int, 4>{11, 11, 10, 0}));
    std::cout << family << ": " << c.layers << " layers (" << c.recurrent_layers() << " GDN, " << c.full_layers() << " full), E " << c.E
              << ", vocabulary " << c.vocab << ", context " << c.context << ", " << w.tensors.size() << " tensors, " << w.bytes << " bytes, "
              << m.expert_bytes() << " of them routed\n  types: " << tensor_types(w) << '\n';

    const auto tokenizer = Tokenizer::load(path);
    REQUIRE(tokenizer.vocab_size() == std::size_t(c.vocab));
    REQUIRE(tokenizer.decode_token(tokenizer.eos_id()) == "<|im_end|>");
    REQUIRE(std::ranges::find(tokenizer.eog_ids(), tokenizer.eos_id()) != tokenizer.eog_ids().end());
    for (const auto* marker : {"<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>"}) REQUIRE(tokenizer.encode(marker, false).size() == 1);
    // The templates differ in their default.
    const bool thinks = has(tokenizer.chat_template(), "enable_thinking is false");
    template_tests(tokenizer.chat_template(), tokenizer.architecture(), thinks);
    request_tests(tokenizer, thinks);
    std::cout << "  template: thinks " << (thinks ? "unless told not to" : "only if told to") << '\n';

    for (const bool two : {false, true})
        for (const unsigned ram : {32u, 64u, 192u}) {
            const auto h = two ? pc(ram, {gpu(0, true), gpu(1, false)}) : pc(ram, {gpu(0, true)});
            UserRequest u;
            u.context = 32768;
            const auto p = make_plan(h, nullptr, w, u);
            const auto& q = sound(p, h, unsigned(c.layers));
            std::cout << "  " << (two ? "16+16" : "16") << " GB, " << ram << " GB RAM, 32K: ";
            for (const auto& r : q.ranks)
                std::cout << "GPU " << r.gpu << " layers " << r.first_layer << ".." << r.first_layer + r.layers - 1 << ", dense " << r.dense_bytes / MiB
                          << ", experts " << r.expert_bytes / MiB << ", KV " << r.kv_bytes / MiB << ", state " << r.state_bytes / MiB
                          << ", buffers " << r.scratch_bytes / MiB << "; ";
            std::cout << "RAM pinned " << q.host_pinned_bytes / MiB << ", arena " << q.host_arena_bytes / MiB << ", in file " << q.file_expert_bytes / MiB
                      << ", " << q.checkpoint_slots << " snapshots (MiB)\n";
        }
}

void answer_tests(const fs::path& path) {
    const auto tokenizer = Tokenizer::load(path);
    q35::Reference model(inspect(path), {2, false});
    for (const auto& [question, expected] : {std::pair{"What is 2 + 2? Answer with the number only.", "4"},
                                             std::pair{"17 * 23 = ? Answer with the number only.", "391"}}) {
        const auto start = std::chrono::steady_clock::now();
        model.reset();
        const auto prompt = format_chat(std::vector<ChatMessage>{{"user", question}}, tokenizer.chat_template(), tokenizer.architecture(),
                                        true, {}, nullptr, std::nullopt, "off");
        auto ids = tokenizer.encode_prompt(prompt);
        std::cout << question << " (" << ids.size() << " tokens)\n  ids:";
        std::string text;
        bool stopped = false;
        for (int n = 0; n < 16 && !stopped; ++n) {
            const auto logits = model.forward(ids);
            for (const float v : logits) REQUIRE(std::isfinite(v));
            const auto next = std::int32_t(std::ranges::max_element(logits) - logits.begin());
            std::cout << ' ' << next << " (" << logits[std::size_t(next)] << ')' << std::flush;
            stopped = next == tokenizer.eos_id();
            if (!stopped) text += tokenizer.decode_token(next);
            ids = {next};
        }
        std::cout << "\n  answer: " << text << (stopped ? " <|im_end|>" : " ...") << "  " <<
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
        REQUIRE(text == expected && stopped);
    }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc == 3 && mode == "--file") file_tests(argv[2]);
    else if (argc == 3 && mode == "--answer") answer_tests(argv[2]);
    else if (argc == 1) {
        function_tests();
        rotary_tests();
        delta_tests();
        pass_tests({"qwen35", 4, 0, 24, 4, 2, 2, 4, 40, 0, 0, 32, false, 32, 16, {3, 3, 2, 0}});
        pass_tests({"qwen35", 5, 1, 24, 4, 1, 1, 2, 40, 0, 0, 32, true, 32, 16, {3, 3, 2, 0}});
        pass_tests({"qwen35moe", 5, 1, 24, 4, 2, 2, 4, 20, 8, 3, 32, false, 32, 16, {3, 3, 2, 0}});
        manifest_tests();
        plan_tests();
        template_tests(quiet, "qwen35", false);
        template_tests(thoughtful, "qwen35moe", true);
        reply_tests();
    } else {
        std::cerr << "usage: qwen35_cpu_test [--file GGUF | --answer GGUF]\n";
        return 2;
    }
    std::cout << "qwen35 tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "qwen35 test: " << e.what() << '\n';
    return 1;
}
