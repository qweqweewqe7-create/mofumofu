// CPU-only tests of the generic dense decoder: DenseDecoderDesc parsing (synthetic GGUF headers for
// Llama-3-8B, Qwen2.5-14B, Qwen3-32B, Mistral-7B, Llama-3.2-1B), identify(), make_plan() on single-16GB and
// dual 9070 XT + 9060 XT, RoPE / QK-norm reference math and TP2 sharding invariants.
#include "../backends/generic/desc_gguf.hpp"
#include <rdna4/plan.hpp>
#include <rdna4/runtime/decoder_desc.hpp>
#include <rdna4/runtime/tp2_graph.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace rdna4;
using runtime::DenseArch;
using runtime::DenseDecoderDesc;
using runtime::DenseTPPlan;
using runtime::QType;

namespace {
int g_failed = 0, g_checks = 0;
#define CHECK(expr) do { ++g_checks; if (!(expr)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); ++g_failed; } } while (0)

// ---------------------------------------------------------------------------------------------------------
// Model specs -> synthetic GGUF headers and in-memory WeightIndex.
struct Spec {
    std::string arch;
    std::uint32_t layers, embd, ff, heads, kv_heads, head_dim, vocab;
    float eps, base;
    bool bias = false, qk_norm = false, tied = false, rope_freqs = false, key_length = false;
    std::uint32_t t_attn = 12, t_v = 12, t_ffn = 12, t_down = 12, t_embd = 12, t_out = 14;
    std::map<std::string, double> extra{}; // additional numeric "<arch>.<key>" metadata
};

Spec llama3_8b() { Spec s{"llama", 32, 4096, 14336, 32, 8, 128, 128256, 1e-5f, 500000.0f}; s.rope_freqs = true; s.t_v = s.t_down = 14; return s; }
Spec qwen25_14b() { Spec s{"qwen2", 48, 5120, 13824, 40, 8, 128, 152064, 1e-6f, 1000000.0f}; s.bias = true; s.t_v = s.t_down = 14; return s; }
Spec qwen3_32b() { Spec s{"qwen3", 64, 5120, 25600, 64, 8, 128, 151936, 1e-6f, 1000000.0f}; s.qk_norm = true; s.key_length = true; s.t_v = s.t_down = 14; return s; }
Spec mistral_7b() { Spec s{"mistral", 32, 4096, 14336, 32, 8, 128, 32768, 1e-5f, 1000000.0f}; s.t_attn = s.t_v = 13; s.t_ffn = s.t_down = 2; s.t_embd = s.t_out = 8; return s; }
Spec llama32_1b() { Spec s{"llama", 16, 2048, 8192, 32, 8, 64, 128256, 1e-5f, 500000.0f}; s.tied = true; s.rope_freqs = true; s.t_embd = 8; return s; }

std::uint64_t payload(std::uint32_t type, std::uint64_t elems) {
    switch (type) {
    case 0: return elems * 4;
    case 1: return elems * 2;
    case 2: return elems / 32 * 18;
    case 8: return elems / 32 * 34;
    case 12: return elems / 256 * 144;
    case 13: return elems / 256 * 176;
    case 14: return elems / 256 * 210;
    }
    throw std::runtime_error("bad type");
}

struct TensorRec { std::string name; std::uint32_t type; std::vector<std::uint64_t> ne; };

std::vector<TensorRec> tensors(const Spec & s) {
    std::vector<TensorRec> t;
    const std::uint64_t q = std::uint64_t(s.heads) * s.head_dim, kv = std::uint64_t(s.kv_heads) * s.head_dim;
    t.push_back({"token_embd.weight", s.t_embd, {s.embd, s.vocab}});
    if (!s.tied) t.push_back({"output.weight", s.t_out, {s.embd, s.vocab}});
    t.push_back({"output_norm.weight", 0, {s.embd}});
    if (s.rope_freqs) t.push_back({"rope_freqs.weight", 0, {s.head_dim / 2}});
    for (std::uint32_t i = 0; i < s.layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        t.push_back({b + "attn_norm.weight", 0, {s.embd}});
        t.push_back({b + "attn_q.weight", s.t_attn, {s.embd, q}});
        t.push_back({b + "attn_k.weight", s.t_attn, {s.embd, kv}});
        t.push_back({b + "attn_v.weight", s.t_v, {s.embd, kv}});
        t.push_back({b + "attn_output.weight", s.t_attn, {q, s.embd}});
        if (s.bias) {
            t.push_back({b + "attn_q.bias", 0, {q}});
            t.push_back({b + "attn_k.bias", 0, {kv}});
            t.push_back({b + "attn_v.bias", 0, {kv}});
        }
        if (s.qk_norm) {
            t.push_back({b + "attn_q_norm.weight", 0, {s.head_dim}});
            t.push_back({b + "attn_k_norm.weight", 0, {s.head_dim}});
        }
        t.push_back({b + "ffn_norm.weight", 0, {s.embd}});
        t.push_back({b + "ffn_gate.weight", s.t_ffn, {s.embd, s.ff}});
        t.push_back({b + "ffn_up.weight", s.t_ffn, {s.embd, s.ff}});
        t.push_back({b + "ffn_down.weight", s.t_down, {s.ff, s.embd}});
    }
    return t;
}

std::map<std::string, double> metadata(const Spec & s) {
    const std::string k = s.arch + ".";
    std::map<std::string, double> m{
        {k + "block_count", s.layers}, {k + "embedding_length", s.embd}, {k + "feed_forward_length", s.ff},
        {k + "attention.head_count", s.heads}, {k + "attention.head_count_kv", s.kv_heads},
        {k + "context_length", 32768}, {k + "attention.layer_norm_rms_epsilon", s.eps},
        {k + "rope.freq_base", s.base}, {k + "rope.dimension_count", s.head_dim}};
    if (s.key_length) m[k + "attention.key_length"] = m[k + "attention.value_length"] = s.head_dim;
    for (const auto & [key, v] : s.extra) m[k + key] = v;
    return m;
}

WeightIndex index_of(const Spec & s) {
    WeightIndex w;
    w.model = {s.arch, s.layers, s.embd, 0, 0, 0};
    w.metadata = metadata(s);
    for (const auto & t : tensors(s)) {
        std::uint64_t n = 1;
        for (auto d : t.ne) n *= d;
        w.tensors.push_back({t.name, t.type, 0, t.ne, 0, payload(t.type, n)});
        w.bytes += w.tensors.back().bytes;
    }
    w.files.push_back("synthetic.gguf");
    return w;
}

// Minimal GGUF v3 writer. with_data writes zero payloads so rdna4::inspect() accepts the file.
fs::path write_gguf(const fs::path & path, const Spec & s, bool with_data) {
    std::string kv, ti;
    std::uint64_t n_kv = 0, n_t = 0, off = 0;
    const auto put = [](std::string & d, auto v) { d.append(reinterpret_cast<const char *>(&v), sizeof v); };
    const auto str = [&](std::string & d, const std::string & v) { put(d, std::uint64_t(v.size())); d += v; };
    str(kv, "general.architecture"); put(kv, std::uint32_t(8)); str(kv, s.arch); ++n_kv;
    for (const auto & [key, v] : metadata(s)) {
        str(kv, key);
        const bool f = key.find("epsilon") != std::string::npos || key.find("freq_base") != std::string::npos ||
                       key.find("factor") != std::string::npos;
        put(kv, std::uint32_t(f ? 6 : 4));
        if (f) put(kv, float(v)); else put(kv, std::uint32_t(v));
        ++n_kv;
    }
    for (const auto & t : tensors(s)) {
        str(ti, t.name);
        put(ti, std::uint32_t(t.ne.size()));
        std::uint64_t n = 1;
        for (auto d : t.ne) { put(ti, d); n *= d; }
        put(ti, t.type);
        put(ti, off);
        off += (payload(t.type, n) + 31) / 32 * 32;
        ++n_t;
    }
    std::string h = "GGUF";
    put(h, std::uint32_t(3)); put(h, n_t); put(h, n_kv);
    h += kv + ti;
    std::ofstream out(path, std::ios::binary);
    out << h;
    if (with_data) out << std::string((32 - h.size() % 32) % 32 + off, '\0');
    if (!out) throw std::runtime_error("write failed");
    return path;
}

void check_desc(const DenseDecoderDesc & d, const Spec & s, DenseArch arch) {
    CHECK(d.arch == arch);
    CHECK(d.n_layers == int(s.layers) && d.n_embd == int(s.embd) && d.n_ff == int(s.ff));
    CHECK(d.n_head == int(s.heads) && d.n_head_kv == int(s.kv_heads) && d.head_dim == int(s.head_dim));
    CHECK(d.n_vocab == int(s.vocab) && d.rope_dim == int(s.head_dim));
    CHECK(std::fabs(d.rms_eps - s.eps) < 1e-12f && d.rope_freq_base == s.base);
    CHECK(d.rope_neox == (arch == DenseArch::Qwen2 || arch == DenseArch::Qwen3));
    CHECK(d.has_qkv_bias == s.bias && d.has_qk_norm == s.qk_norm && d.tied_output == s.tied);
    CHECK(d.has_rope_freqs == s.rope_freqs);
    CHECK(d.embd_type == QType(s.t_embd) && d.output_type == QType(s.tied ? s.t_embd : s.t_out));
    CHECK(d.layers.size() == s.layers && d.layers[0].q == QType(s.t_attn) && d.layers.back().v == QType(s.t_v));
    CHECK(d.layers.back().down == QType(s.t_down) && d.layers.back().gate == QType(s.t_ffn));
    CHECK(d.q_dim() == int(s.heads * s.head_dim) && d.kv_dim() == int(s.kv_heads * s.head_dim));
    // Byte classes partition every tensor exactly.
    const auto w = index_of(s);
    CHECK(d.embd_bytes + d.output_bytes + d.replicated_bytes + d.q_bytes + d.kv_bytes + d.ffn_bytes == w.bytes);
}

void test_desc(const fs::path & dir) {
    const std::pair<Spec, DenseArch> cases[] = {{llama3_8b(), DenseArch::Llama}, {qwen25_14b(), DenseArch::Qwen2},
                                                {qwen3_32b(), DenseArch::Qwen3}, {mistral_7b(), DenseArch::Mistral},
                                                {llama32_1b(), DenseArch::Llama}};
    for (const auto & [s, arch] : cases) {
        // Synthetic GGUF header through the backend's g4::GGUFFile adapter ...
        g4::GGUFFile f;
        std::string err;
        const auto path = write_gguf(dir / (s.arch + std::to_string(s.layers) + ".gguf"), s, false);
        CHECK(f.open(path.string(), err));
        const auto d = gd::dense_desc(f);
        check_desc(d, s, arch);
        // ... and the planner's WeightIndex adapter agree.
        const auto d2 = dense_desc(index_of(s));
        check_desc(d2, s, arch);
        CHECK(d2.q_bytes == d.q_bytes && d2.ffn_bytes == d.ffn_bytes && d2.embd_bytes == d.embd_bytes);
    }
    // Specific architecture traits.
    CHECK(dense_desc(index_of(qwen3_32b())).q_dim() == 8192); // head_dim from key_length, q_dim != n_embd
    CHECK(dense_desc(index_of(llama32_1b())).head_dim == 64);

    // Full rdna4::inspect() path on a tiny real file: float metadata survives into WeightIndex.
    Spec tiny{"qwen2", 2, 256, 512, 4, 2, 64, 512, 1e-6f, 1000000.0f};
    tiny.bias = true;
    tiny.t_out = 12;
    const auto w = inspect(write_gguf(dir / "tiny.gguf", tiny, true));
    CHECK(identify(w.model) == "generic-dense");
    CHECK(w.metadata.count("qwen2.attention.layer_norm_rms_epsilon") == 1);
    const auto d = dense_desc(w);
    check_desc(d, tiny, DenseArch::Qwen2);

    // Rejections: unsupported weight type, head_dim, arch.
    auto bad = index_of(llama3_8b());
    for (auto & t : bad.tensors) if (t.name == "blk.5.ffn_up.weight") t.type = 3; // Q4_1
    bool threw = false;
    try { (void)dense_desc(bad); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw);
    auto bad_hd = index_of(qwen3_32b());
    bad_hd.metadata["qwen3.attention.key_length"] = bad_hd.metadata["qwen3.attention.value_length"] = 96;
    threw = false;
    try { (void)dense_desc(bad_hd); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw);
    CHECK(!runtime::dense_arch("gemma4") && !runtime::dense_arch("qwen4exp"));
}

void test_identify() {
    for (const char * a : {"llama", "qwen2", "qwen3", "mistral"})
        CHECK(identify({a, 32, 4096, 0, 0, 0}) == "generic-dense");
    CHECK(identify({"llama", 32, 4096, 8, 2, 0}) == "unknown"); // Mixtral-style MoE stays out
    CHECK(identify({"gemma4", 60, 5376, 0, 0, 0}) == "gemma4-31b");
    CHECK(identify({"gemma4", 30, 2816, 128, 8, 0}) == "gemma4-26b-a4b");
    CHECK(identify({"deepseek41", 40, 5120, 384, 6, 0}) == "deepseek-v4.1-flash");
    CHECK(identify({"qwen4exp", 48, 2560, 512, 10, 0}) == "qwen3.8-flash-next");
    CHECK(identify({"muse-glimmer", 52, 6656, 0, 0, 0}) == "muse-glimmer-30b");
    CHECK(identify({"nemochonk", 40, 3072, 512, 10, 0}) == "nemochonk-nano-95b");
    CHECK(identify({"glm5-next", 46, 4096, 288, 8, 0}) == "glm-5.3-flash");
    CHECK(identify({"qwen4exp", 41, 2048, 256, 8, 1}) == "qwen4-35b-a3b");
    CHECK(identify({"gemma4", 61, 5376, 0, 0, 0}) == "unknown");
    CHECK(identify({"qwen35", 32, 2560, 0, 0, 0}) == "unknown"); // Linear attention layers: not a standard decoder
    const auto text = unsupported_model({"qwen35", 32, 2560, 0, 0, 0});
    CHECK(text.starts_with("unsupported model: architecture 'qwen35', 32 layers, hidden size 2560\n"));
    for (const auto* a : {"llama", "qwen2", "qwen3", "mistral"}) CHECK(text.find(a, text.find('\n')) != std::string::npos);
    CHECK(unsupported_model({"llama", 32, 4096, 8, 2, 0}).find("4096, 8 experts\n") != std::string::npos);
}

// ---------------------------------------------------------------------------------------------------------
HardwareProfile single_9070(bool display = false) {
    HardwareProfile h;
    h.threads = 16;
    h.total_ram = 64ull << 30;
    h.available_ram = 50ull << 30;
    GpuInfo g;
    g.hip_ordinal = 0;
    g.name = "AMD Radeon RX 9070 XT";
    g.arch = "gfx1201";
    g.vram_total = 16304 * MiB;
    g.vram_free = 16150 * MiB;
    g.wddm_known = g.display_known = true;
    g.wddm_budget = 15800 * MiB;
    g.wddm_usage = 64 * MiB;
    g.drives_display = display;
    h.gpus.push_back(g);
    return h;
}

HardwareProfile dual_9070_9060() {
    auto h = single_9070();
    h.gpus[0].hip_ordinal = 1;
    GpuInfo g0 = h.gpus[0];
    g0.hip_ordinal = 0;
    g0.name = "AMD Radeon RX 9060 XT";
    g0.arch = "gfx1200";
    g0.vram_free = 15800 * MiB;
    g0.wddm_budget = 15419 * MiB;
    g0.wddm_usage = 900 * MiB;
    g0.drives_display = true;
    h.gpus.insert(h.gpus.begin(), g0);
    return h;
}

PlacementPlan plan_for(const HardwareProfile & h, const Spec & s, unsigned ctx) {
    UserRequest u;
    u.context = ctx;
    return make_plan(h, nullptr, index_of(s), u);
}

void fits_budget(const PlacementPlan & p) {
    const auto & b = p.budget;
    for (std::size_t i = 0; i < b.gpu_ids.size(); ++i)
        CHECK(b.gpu_weights[i] + b.gpu_kv[i] + b.gpu_scratch[i] <= b.gpu_available[i]);
}

// Qwen2.5-14B at Q8_0 attention / gate / up / embeddings + Q6_K ffn_down ~= 14.87 GB: device token_embd only fits short contexts.
Spec qwen25_14b_q8mix() {
    auto s = qwen25_14b();
    s.t_attn = s.t_v = s.t_embd = s.t_out = s.t_ffn = 8;
    s.t_down = 14;
    return s;
}

void test_planner() {
    { // Llama-3-8B Q4_K_M on a headless 16 GB RX 9070 XT: everything resident.
        const auto p = plan_for(single_9070(), llama3_8b(), 8192);
        CHECK(p.family == "generic-dense" && p.runnable && !p.shortfall);
        const auto & g = std::get<GenericDensePlan>(p.backend);
        CHECK(!g.tp2 && !g.host_embd && g.dev_large == 0 && g.dev_small == -1 && g.max_batch == 512);
        CHECK(p.needs.kv_per_token == 2ull * 32 * 8 * 128 * 2);
        fits_budget(p);
    }
    { // 14.8 GB model on single 16 GB: token_embd moves to host RAM when weights + KV + scratch are tight.
        const auto s = qwen25_14b_q8mix();
        const auto w = index_of(s);
        std::printf("planner: qwen2.5-14b q8/q6 mix = %.2f GB\n", double(w.bytes) / 1e9);
        CHECK(w.bytes > 14.6e9 && w.bytes < 15.0e9);
        const auto shortctx = plan_for(single_9070(), s, 1024);
        CHECK(shortctx.runnable && !std::get<GenericDensePlan>(shortctx.backend).host_embd);
        const auto p = plan_for(single_9070(), s, 8192);
        const auto & g = std::get<GenericDensePlan>(p.backend);
        CHECK(p.runnable && g.host_embd && !g.tp2 && g.max_batch == 512);
        CHECK(p.host_weights == dense_desc(w).embd_bytes && p.budget.host_weights == p.host_weights);
        fits_budget(p);
        const auto toolong = plan_for(single_9070(), s, 32768);
        CHECK(!toolong.runnable && toolong.shortfall > 0);
    }
    { // Llama-3.2-1B (tied, head_dim 64) on a display GPU: the output matrix doubles as token_embd.
        const auto p = plan_for(single_9070(true), llama32_1b(), 32768);
        const auto & g = std::get<GenericDensePlan>(p.backend);
        CHECK(p.runnable && !g.host_embd && !g.tp2);
    }
    { // Qwen3-32B Q4_K_M (~19.8 GB) on 9070 XT + 9060 XT: asymmetric TP2, 9060 XT is rank 0 (small).
        const auto p = plan_for(dual_9070_9060(), qwen3_32b(), 8192);
        CHECK(p.runnable && !p.shortfall);
        const auto & g = std::get<GenericDensePlan>(p.backend);
        CHECK(g.tp2 && g.host_embd && g.dev_small == 0 && g.dev_large == 1);
        CHECK(std::fabs(g.ratio_small - 1.0 / 3.0) < 1e-9);
        CHECK(p.budget.gpu_ids.size() == 2 && p.budget.gpu_weights[0] < p.budget.gpu_weights[1]);
        CHECK(p.budget.gpu_kv[0] < p.budget.gpu_kv[1]); // KV heads split 3 / 5
        fits_budget(p);
    }
    { // Llama-3-8B on dual: TP2, kv heads split.
        const auto p = plan_for(dual_9070_9060(), llama3_8b(), 4096);
        CHECK(p.runnable && std::get<GenericDensePlan>(p.backend).tp2);
    }
    { // Llama-3-70B Q4_K (~40 GB) exceeds both GPUs: clean shortfall, not runnable.
        Spec s{"llama", 80, 8192, 28672, 64, 8, 128, 128256, 1e-5f, 500000.0f};
        const auto p = plan_for(dual_9070_9060(), s, 4096);
        CHECK(!p.runnable && p.shortfall > 0 && p.family == "generic-dense");
    }
    { // Forced single GPU on a dual box.
        UserRequest u;
        u.context = 4096;
        u.secondary = -1;
        const auto p = make_plan(dual_9070_9060(), nullptr, index_of(llama3_8b()), u);
        CHECK(p.runnable && !std::get<GenericDensePlan>(p.backend).tp2);
    }
}

// ---------------------------------------------------------------------------------------------------------
// CPU reference math (mirrors backends/generic/kernels.hip k_qkv_rope_store).
std::vector<float> rope(const std::vector<float> & x, int pos, int rope_dim, bool neox, float base,
                        const float * freqs = nullptr) {
    std::vector<float> y = x;
    for (int t = 0; t < rope_dim; ++t) {
        const auto r = runtime::rope_lane(t, rope_dim, neox);
        float th = float(pos) * std::pow(base, -2.0f * float(r.i) / float(rope_dim));
        if (freqs) th /= freqs[r.i];
        const float c = std::cos(th), s = std::sin(th);
        y[t] = r.first ? x[t] * c - x[r.partner] * s : x[t] * c + x[r.partner] * s;
    }
    return y;
}

std::vector<float> rms_norm(const std::vector<float> & x, const std::vector<float> & w, float eps) {
    double ss = 0;
    for (float v : x) ss += double(v) * v;
    const float inv = 1.0f / std::sqrt(float(ss / x.size()) + eps);
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * w[i];
    return y;
}

float norm2(const std::vector<float> & x) {
    double s = 0;
    for (float v : x) s += double(v) * v;
    return float(std::sqrt(s));
}

void test_math() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    for (int D : {64, 128}) {
        std::vector<float> x(D);
        for (auto & v : x) v = nd(rng);
        // Every lane pairs with exactly one partner, symmetric, same frequency index.
        for (bool neox : {false, true})
            for (int t = 0; t < D; ++t) {
                const auto a = runtime::rope_lane(t, D, neox), b = runtime::rope_lane(a.partner, D, neox);
                CHECK(b.partner == t && b.i == a.i && b.first != a.first && a.i < D / 2);
            }
        // Position 0 is the identity; rotations preserve the norm.
        for (bool neox : {false, true}) {
            const auto y0 = rope(x, 0, D, neox, 10000.0f);
            CHECK(norm2(y0) == norm2(x) && y0 == x);
            const auto y = rope(x, 1234, D, neox, 500000.0f);
            CHECK(std::fabs(norm2(y) - norm2(x)) < 1e-4f * norm2(x));
        }
        // Standard vs NeoX: identical up to the interleave permutation P (P[2i] = i, P[2i+1] = i + D/2).
        std::vector<float> xp(D);
        for (int i = 0; i < D / 2; ++i) { xp[2 * i] = x[i]; xp[2 * i + 1] = x[i + D / 2]; }
        const auto yn = rope(x, 777, D, true, 1e6f), ys = rope(xp, 777, D, false, 1e6f);
        float diff = 0;
        for (int i = 0; i < D / 2; ++i) diff = std::max({diff, std::fabs(ys[2 * i] - yn[i]), std::fabs(ys[2 * i + 1] - yn[i + D / 2])});
        CHECK(diff < 1e-5f);
        CHECK(rope(x, 777, D, true, 1e6f) != rope(x, 777, D, false, 1e6f));
        // Llama-3 rope_freqs factor f scales the angle by 1/f: factor 2 at pos 2p == factor 1 at pos p.
        std::vector<float> f2(D / 2, 2.0f), f1(D / 2, 1.0f);
        const auto a = rope(x, 200, D, false, 500000.0f, f2.data()), b = rope(x, 100, D, false, 500000.0f, f1.data());
        float d2 = 0;
        for (int i = 0; i < D; ++i) d2 = std::max(d2, std::fabs(a[i] - b[i]));
        CHECK(d2 < 1e-4f);
        // Partial rotary (rope_dim < head_dim) leaves the tail untouched.
        const auto part = rope(x, 99, D / 2, true, 1e4f);
        CHECK(std::equal(part.begin() + D / 2, part.end(), x.begin() + D / 2));
        // QK-RMSNorm: unit weights -> RMS 1, then weights scale elementwise; RoPE after keeps the RMS.
        std::vector<float> ones(D, 1.0f), w(D);
        for (auto & v : w) v = 0.5f + std::fabs(nd(rng));
        const auto n1 = rms_norm(x, ones, 1e-6f);
        CHECK(std::fabs(norm2(n1) / std::sqrt(float(D)) - 1.0f) < 1e-4f);
        const auto nw = rms_norm(x, w, 1e-6f);
        for (int i = 0; i < D; ++i) CHECK(std::fabs(nw[i] - n1[i] * w[i]) < 1e-5f);
        CHECK(std::fabs(norm2(rope(n1, 4096, D, true, 1e6f)) - norm2(n1)) < 1e-4f);
    }
}

// TP2 shard invariants on every reference model + exact partial-sum reconstruction on a tiny layer.
void test_tp2() {
    for (const auto & s : {llama3_8b(), qwen25_14b(), qwen3_32b(), mistral_7b(), llama32_1b()}) {
        const auto d = dense_desc(index_of(s));
        for (double ratio : {0.2, 1.0 / 3.0, 0.5}) {
            const auto tp = DenseTPPlan::tp2(d, ratio);
            CHECK(tp.has_value());
            if (!tp) continue;
            const auto & a = tp->rank[0], & b = tp->rank[1];
            CHECK(a.q_head_start == 0 && b.q_head_start == a.q_head_count && a.q_head_count + b.q_head_count == d.n_head);
            CHECK(a.ff_start == 0 && b.ff_start == a.ff_count && a.ff_count + b.ff_count == d.n_ff);
            CHECK(a.vocab_start == 0 && b.vocab_start == a.vocab_count && a.vocab_count + b.vocab_count == d.n_vocab);
            CHECK(a.q_head_count > 0 && b.q_head_count > 0 && a.ff_count > 0 && b.vocab_count > 0);
            CHECK(a.q_head_count * d.head_dim % d.col_align(false) == 0 && a.ff_count % d.col_align(true) == 0);
            CHECK(a.vocab_count % 256 == 0);
            for (const auto * r : {&a, &b}) { // every local q head's KV head is resident on that rank
                const int first = r->q_head_start / d.group(), last = (r->q_head_start + r->q_head_count - 1) / d.group();
                CHECK(first >= r->kv_head_start && last < r->kv_head_start + r->kv_head_count);
            }
            if (tp->kv_split) CHECK(a.kv_head_count + b.kv_head_count == d.n_head_kv && b.kv_head_start == a.kv_head_count);
            else CHECK(a.kv_head_count == d.n_head_kv && b.kv_head_count == d.n_head_kv);
            // Small GPU gets the smaller share at ratio < 0.5; sharded bytes add up.
            const auto wa = runtime::dense_rank_weight_bytes(d, a, false), wb = runtime::dense_rank_weight_bytes(d, b, false);
            const auto ws = runtime::dense_rank_weight_bytes(d, DenseTPPlan::single(d).rank[0], false);
            const auto rep = d.replicated_bytes + (d.n_layers * 16ull + 8) * 256 + (tp->kv_split ? 0 : d.kv_bytes);
            CHECK(wa + wb >= ws + rep - 4 && wa + wb <= ws + rep + 4);
            if (ratio < 0.4) CHECK(wa < wb);
        }
        CHECK(DenseTPPlan::tp2(d, 1.0 / 3.0)->kv_split == (d.group() * d.head_dim % d.col_align(false) == 0));
    }
    CHECK(DenseTPPlan::tp2(dense_desc(index_of(llama3_8b())), 1.0 / 3.0)->rank[0].kv_head_count == 3);
    CHECK(!DenseTPPlan::tp2(dense_desc(index_of(qwen25_14b())), 1.0 / 3.0)->kv_split); // group 5 * 128 % 256 != 0

    // Column-split o_proj / ffn_down + AllReduce sum == unsharded result (row-split q / gate / up feed them).
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> ud(-1, 1);
    const int dim = 32, ff = 48, split = 16;
    std::vector<float> x(dim), wg(ff * dim), wu(ff * dim), wd(dim * ff);
    for (auto * v : {&x, &wg, &wu, &wd}) for (auto & e : *v) e = ud(rng);
    const auto ffn = [&](int f0, int f1) {
        std::vector<float> y(dim, 0.0f);
        for (int j = f0; j < f1; ++j) {
            float g = 0, u = 0;
            for (int k = 0; k < dim; ++k) { g += wg[j * dim + k] * x[k]; u += wu[j * dim + k] * x[k]; }
            const float h = g / (1.0f + std::exp(-g)) * u;
            for (int i = 0; i < dim; ++i) y[i] += wd[i * ff + j] * h;
        }
        return y;
    };
    const auto full = ffn(0, ff), r0 = ffn(0, split), r1 = ffn(split, ff);
    for (int i = 0; i < dim; ++i) CHECK(std::fabs(full[i] - (r0[i] + r1[i])) < 1e-4f);
    // Vocab-sharded argmax merge picks the global winner.
    runtime::SingleTransferDecodeOut s0{17, 3.5f, 0}, s1{90001, 4.25f, 0};
    CHECK(runtime::merge_argmax(s0, s1).argmax_id == 90001);
}

// ---------------------------------------------------------------------------------------------------------
// Sliding-window attention (mistral) and linear RoPE scaling: backends/generic/dense_ext.hpp.

// Reference softmax attention of one query over keys [j0, j1) (scores and values are scalars per key).
float attend(const std::vector<float> & score, const std::vector<float> & val, int j0, int j1) {
    float mx = -INFINITY;
    for (int j = j0; j < j1; ++j) mx = std::max(mx, score[j]);
    double l = 0, a = 0;
    for (int j = j0; j < j1; ++j) { const double p = std::exp(double(score[j] - mx)); l += p; a += p * val[j]; }
    return l > 0 ? float(a / l) : 0.0f;
}

// Mirrors k_attn's split-K partition + online-softmax merge over [kv_start, kv_len).
float attend_splits(const std::vector<float> & score, const std::vector<float> & val, int pos, int sw, int n_splits,
                    std::vector<int> * hits) {
    const int kv_len = pos + 1, kv_start = gd::attn_window_start(pos, sw);
    const int chunk = (kv_len - kv_start + n_splits - 1) / n_splits;
    double M = -INFINITY;
    std::vector<double> pm(n_splits, -INFINITY), pl(n_splits, 0), pa(n_splits, 0);
    for (int s = 0; s < n_splits; ++s) {
        const int j0 = kv_start + s * chunk, j1 = std::min(kv_len, j0 + chunk);
        for (int j = j0; j < j1; ++j) {
            if (hits) ++(*hits)[j];
            const double mn = std::max(pm[s], double(score[j]));
            const double corr = std::exp(pm[s] - mn), p = std::exp(double(score[j]) - mn);
            pl[s] = pl[s] * corr + p;
            pa[s] = pa[s] * corr + p * val[j];
            pm[s] = mn;
        }
        M = std::max(M, pm[s]);
    }
    double L = 0, A = 0;
    for (int s = 0; s < n_splits; ++s) {
        const double f = pm[s] == -INFINITY ? 0.0 : std::exp(pm[s] - M);
        L += pl[s] * f;
        A += pa[s] * f;
    }
    return L > 0 ? float(A / L) : 0.0f;
}

void test_swa() {
    using gd::attn_window_start;
    // Window start: full causal when sw <= 0 or pos < sw; otherwise exactly sw keys [pos - sw + 1, pos].
    static_assert(attn_window_start(0, 0) == 0 && attn_window_start(100000, 0) == 0);
    static_assert(attn_window_start(4095, 4096) == 0 && attn_window_start(4096, 4096) == 1);
    static_assert(attn_window_start(10000, 4096) == 10000 - 4095);
    static_assert(attn_window_start(7, -1) == 0 && attn_window_start(1, 1) == 1);
    for (int sw : {1, 2, 7, 64, 4096})
        for (int pos : {0, 1, sw - 1, sw, sw + 1, 3 * sw + 5}) {
            if (pos < 0) continue;
            const int start = attn_window_start(pos, sw);
            CHECK(start >= 0 && start <= pos);
            CHECK(pos - start + 1 == std::min(pos + 1, sw)); // llama.cpp: key p0 masked iff pos - p0 >= sw
            if (start > 0) CHECK(pos - (start - 1) >= sw);
        }

    // Split-K partition over the window: every attended key exactly once, nothing outside it, and the merged
    // result equals single-pass attention over the window for every split count the decoder uses.
    std::mt19937 rng(23);
    std::normal_distribution<float> nd;
    const int n = 9000;
    std::vector<float> score(n), val(n);
    for (int j = 0; j < n; ++j) { score[j] = 3.0f * nd(rng); val[j] = nd(rng); }
    for (int sw : {0, 1, 5, 256, 4096})
        for (int pos : {0, 3, 255, 256, 1023, 4095, 4096, 4097, 8999})
            for (int splits : {1, 4, 8, 16}) {
                std::vector<int> hits(n, 0);
                const float got = attend_splits(score, val, pos, sw, splits, &hits);
                const int start = attn_window_start(pos, sw);
                bool exact = true;
                for (int j = 0; j < n; ++j) exact &= hits[j] == (j >= start && j <= pos ? 1 : 0);
                CHECK(exact);
                const float ref = attend(score, val, start, pos + 1);
                CHECK(std::fabs(got - ref) < 1e-5f * (1.0f + std::fabs(ref)));
            }
    // SWA really changes the output once pos >= window (keys outside the window are dropped).
    CHECK(std::fabs(attend(score, val, attn_window_start(8999, 64), 9000) - attend(score, val, 0, 9000)) > 1e-6f);

    // Metadata: mistral honours attention.sliding_window; llama / qwen2 ignore it (llama.cpp parity).
    using runtime::DenseArch;
    const auto ext = [](const std::string & arch, DenseArch a, std::map<std::string, double> num,
                        std::map<std::string, std::string> str = {}) {
        return gd::parse_dense_ext(arch, a,
            [&](const std::string & k) -> std::optional<double> { auto it = num.find(k); return it == num.end() ? std::nullopt : std::optional<double>(it->second); },
            [&](const std::string & k) { auto it = str.find(k); return it == str.end() ? std::string() : it->second; });
    };
    CHECK(ext("mistral", DenseArch::Mistral, {{"mistral.attention.sliding_window", 4096}}).sliding_window == 4096);
    CHECK(ext("mistral", DenseArch::Mistral, {}).sliding_window == 0);
    CHECK(ext("mistral", DenseArch::Mistral, {{"mistral.attention.sliding_window", 0}}).sliding_window == 0);
    CHECK(ext("qwen2", DenseArch::Qwen2, {{"qwen2.attention.sliding_window", 32768}}).sliding_window == 0);
    CHECK(ext("llama", DenseArch::Llama, {{"llama.attention.sliding_window", 4096}}).sliding_window == 0);
    // Linear RoPE scaling: freq_scale = 1 / factor (new and legacy keys); yarn / longrope flagged, not applied.
    CHECK(ext("llama", DenseArch::Llama, {}).rope_freq_scale == 1.0f);
    CHECK(ext("llama", DenseArch::Llama, {{"llama.rope.scaling.factor", 4.0}}, {{"llama.rope.scaling.type", "linear"}}).rope_freq_scale == 0.25f);
    CHECK(ext("llama", DenseArch::Llama, {{"llama.rope.scale_linear", 2.0}}).rope_freq_scale == 0.5f);
    const auto yarn = ext("qwen2", DenseArch::Qwen2, {{"qwen2.rope.scaling.factor", 4.0}}, {{"qwen2.rope.scaling.type", "yarn"}});
    CHECK(yarn.rope_scaling_unsupported && yarn.rope_freq_scale == 1.0f);
    CHECK(ext("llama", DenseArch::Llama, {{"llama.rope.scaling.factor", 8.0}}, {{"llama.rope.scaling.type", "none"}}).rope_freq_scale == 1.0f);

    // Linear scale s at position p rotates exactly like position s * p (kernel: theta *= freq_scale).
    std::vector<float> x(128);
    for (auto & v : x) v = nd(rng);
    const auto scaled = [&](int pos, float fs) {
        std::vector<float> y = x;
        for (int t = 0; t < 128; ++t) {
            const auto r = runtime::rope_lane(t, 128, false);
            const float th = float(pos) * std::pow(10000.0f, -2.0f * float(r.i) / 128.0f) * fs;
            y[t] = r.first ? x[t] * std::cos(th) - x[r.partner] * std::sin(th) : x[t] * std::cos(th) + x[r.partner] * std::sin(th);
        }
        return y;
    };
    const auto a = scaled(400, 0.25f), b = rope(x, 100, 128, false, 10000.0f);
    float d = 0;
    for (int i = 0; i < 128; ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    CHECK(d < 1e-4f);
}

// The g4::GGUFFile adapter: a Mistral GGUF with sliding_window + rope factor round-trips through dense_ext().
void test_ext_gguf(const fs::path & dir) {
    auto s = mistral_7b();
    s.extra = {{"attention.sliding_window", 4096}, {"rope.scaling.factor", 2.0}};
    g4::GGUFFile f;
    std::string err;
    CHECK(f.open(write_gguf(dir / "mistral_swa.gguf", s, false).string(), err));
    const auto d = gd::dense_desc(f);
    check_desc(d, s, runtime::DenseArch::Mistral);
    const auto e = gd::dense_ext(f, d.arch);
    CHECK(e.sliding_window == 4096 && e.rope_freq_scale == 0.5f && !e.rope_scaling_unsupported);
    // Same keys on a qwen2 file: SWA ignored.
    auto q = qwen25_14b();
    q.layers = 2;
    q.extra = {{"attention.sliding_window", 131072}};
    g4::GGUFFile fq;
    CHECK(fq.open(write_gguf(dir / "qwen_swa.gguf", q, false).string(), err));
    CHECK(gd::dense_ext(fq, gd::dense_desc(fq).arch).sliding_window == 0);
}

} // namespace

int main() {
    const auto dir = fs::temp_directory_path() / ("generic-decoder-test-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    try {
        test_desc(dir);
        test_identify();
        test_planner();
        test_math();
        test_tp2();
        test_swa();
        test_ext_gguf(dir);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        ++g_failed;
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("generic_decoder_cpu: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
