// Gemma 4 26B A4B MoE backend: CPU-only checks (no HIP runtime, no GPU work).
//  1. GGUF header parsing: a synthetic header with the real 26B A4B directory parses; shape, type, missing and
//     unexpected tensors are rejected. The real GGUF header is parsed too when RDNA4_G4MOE_TEST_MODEL exists.
//  2. VRAM partition math: single 16 GB fully resident, display-shared hybrid, simulated 11 GiB cap, too small.
//     Expert placement: layer-complete (default; GPU-only prefix + hybrid tail) vs the old uniform split.
//  3. CPU Q4_0 x Q8_0: scalar / AVX2 / AVX-VNNI / AVX-512 tables are bit-identical (each where the CPU and OS
//     support it), match an exact integer/double reference, and the expert FFN is thread-count independent.
//  4. Elastic global KV: tier sizing, eviction order, in-place stride expansion, restoration, prefix invariants.
//  5. Multi-token resident groups and the Q4_0 x Q8_1 lane arithmetic used for decode.
#include "../backends/gemma4moe/loader.hpp"
#include "../backends/gemma4moe/cpu_q4_0.hpp"
#include "../backends/gemma4/gguf.hpp"
#include <rdna4/prefix_cache.hpp>
#include <rdna4/runtime/elastic_kv.hpp>
#include <rdna4/runtime/expert_residency.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace g4moe;
namespace fs = std::filesystem;

#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

namespace {
// ---------------------------------------------------------------------------------------------------------------
// Minimal GGUF v3 writer (header + tensor directory; payloads are never read by the parser).
struct Writer {
    std::string kv, ti;
    std::uint64_t n_kv = 0, n_t = 0, offset = 0;
    template <class T> static void put(std::string& s, T v) { s.append(reinterpret_cast<const char*>(&v), sizeof v); }
    static void str(std::string& s, const std::string& v) { put<std::uint64_t>(s, v.size()); s += v; }
    void key(const std::string& k, std::uint32_t type) { str(kv, k); put(kv, type); ++n_kv; }
    void s(const std::string& k, const std::string& v) { key(k, 8); str(kv, v); }
    void u32(const std::string& k, std::uint32_t v) { key(k, 4); put(kv, v); }
    void f32(const std::string& k, float v) { key(k, 6); put(kv, v); }
    void u32s(const std::string& k, const std::vector<std::uint32_t>& v) {
        key(k, 9); put<std::uint32_t>(kv, 4); put<std::uint64_t>(kv, v.size());
        for (auto x : v) put(kv, x);
    }
    void bools(const std::string& k, const std::vector<bool>& v) {
        key(k, 9); put<std::uint32_t>(kv, 7); put<std::uint64_t>(kv, v.size());
        for (bool x : v) put<std::uint8_t>(kv, x ? 1 : 0);
    }
    void tensor(const std::string& name, std::uint32_t type, std::vector<std::uint64_t> ne) {
        str(ti, name);
        put<std::uint32_t>(ti, std::uint32_t(ne.size()));
        std::uint64_t elems = 1;
        for (auto d : ne) put(ti, d), elems *= d;
        put(ti, type);
        put(ti, offset);
        const std::uint64_t bytes = type == kGgmlQ4_0 ? elems / 32 * 18 : elems * 4;
        offset += (bytes + 31) / 32 * 32;
        ++n_t;
    }
    void save(const fs::path& p) const {
        std::string h = "GGUF";
        put<std::uint32_t>(h, 3);
        put(h, n_t);
        put(h, n_kv);
        std::ofstream out(p, std::ios::binary);
        out << h << kv << ti;
        REQUIRE(bool(out));
    }
};

struct Variant {
    std::uint32_t experts = 128;
    bool drop_down_scale = false, f32_attn_q = false, extra_tensor = false;
};

fs::path write_a4b(const fs::path& dir, const std::string& name, const Variant& v = {}) {
    Writer w;
    w.s("general.architecture", "gemma4");
    w.u32("gemma4.block_count", 30);
    w.u32("gemma4.embedding_length", 2816);
    w.u32("gemma4.feed_forward_length", 2112);
    w.u32("gemma4.attention.head_count", 16);
    std::vector<std::uint32_t> kv;
    std::vector<bool> swa;
    for (int i = 0; i < 30; ++i) {
        swa.push_back((i + 1) % 6 != 0);
        kv.push_back(swa.back() ? 8 : 2);
    }
    w.u32s("gemma4.attention.head_count_kv", kv);
    w.bools("gemma4.attention.sliding_window_pattern", swa);
    w.f32("gemma4.rope.freq_base", 1e6f);
    w.f32("gemma4.rope.freq_base_swa", 1e4f);
    w.f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    w.u32("gemma4.expert_count", v.experts);
    w.u32("gemma4.expert_used_count", 8);
    w.u32("gemma4.attention.key_length", 512);
    w.u32("gemma4.attention.value_length", 512);
    w.u32("gemma4.attention.key_length_swa", 256);
    w.u32("gemma4.attention.value_length_swa", 256);
    w.f32("gemma4.final_logit_softcapping", 30.0f);
    w.u32("gemma4.attention.sliding_window", 1024);
    w.u32("gemma4.expert_feed_forward_length", 704);
    const std::uint32_t Q4 = kGgmlQ4_0, F = kGgmlF32;
    w.tensor("output_norm.weight", F, {2816});
    w.tensor("rope_freqs.weight", F, {256});
    w.tensor("token_embd.weight", Q4, {2816, 262144});
    for (int i = 0; i < 30; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        const std::uint64_t hd = swa[std::size_t(i)] ? 256 : 512, q = 16 * hd, k = kv[std::size_t(i)] * hd;
        w.tensor(b + "attn_k.weight", Q4, {2816, k});
        w.tensor(b + "attn_k_norm.weight", F, {hd});
        w.tensor(b + "attn_norm.weight", F, {2816});
        w.tensor(b + "attn_output.weight", Q4, {q, 2816});
        w.tensor(b + "attn_q.weight", v.f32_attn_q && i == 3 ? F : Q4, {2816, q});
        w.tensor(b + "attn_q_norm.weight", F, {hd});
        if (swa[std::size_t(i)]) w.tensor(b + "attn_v.weight", Q4, {2816, k});
        w.tensor(b + "ffn_down.weight", Q4, {2112, 2816});
        if (!(v.drop_down_scale && i == 7)) w.tensor(b + "ffn_down_exps.scale", F, {v.experts});
        w.tensor(b + "ffn_down_exps.weight", Q4, {704, 2816, v.experts});
        w.tensor(b + "ffn_gate.weight", Q4, {2816, 2112});
        w.tensor(b + "ffn_gate_inp.scale", F, {2816});
        w.tensor(b + "ffn_gate_inp.weight", F, {2816, v.experts});
        w.tensor(b + "ffn_gate_up_exps.weight", Q4, {2816, 1408, v.experts});
        w.tensor(b + "ffn_norm.weight", F, {2816});
        w.tensor(b + "ffn_up.weight", Q4, {2816, 2112});
        w.tensor(b + "layer_output_scale.weight", F, {1});
        w.tensor(b + "post_attention_norm.weight", F, {2816});
        w.tensor(b + "post_ffw_norm.weight", F, {2816});
        w.tensor(b + "post_ffw_norm_1.weight", F, {2816});
        w.tensor(b + "post_ffw_norm_2.weight", F, {2816});
        w.tensor(b + "pre_ffw_norm_2.weight", F, {2816});
    }
    if (v.extra_tensor) w.tensor("blk.0.nextn.eh_proj.weight", Q4, {2816, 2816});
    const auto path = dir / name;
    w.save(path);
    return path;
}

bool parses(const fs::path& p, ModelFile& m, std::string& err) {
    g4::GGUFFile f;
    if (!f.open(p.string(), err)) return false;
    return m.open(f, err);
}

void check_model_shape(const ModelFile& m) {
    const auto& c = m.cfg;
    REQUIRE(c.n_layer == 30 && c.n_embd == 2816 && c.n_head == 16 && c.n_vocab == 262144);
    REQUIRE(c.n_expert == 128 && c.n_used == 8 && c.expert_ff == 704 && c.ff == 2112 && c.n_swa == 1024);
    REQUIRE(std::fabs(c.softcap - 30.0f) < 1e-6f && c.rope_base_glb == 1e6f && c.rope_base_swa == 1e4f);
    int global = 0;
    for (int i = 0; i < 30; ++i) {
        const auto& l = c.layers[std::size_t(i)];
        REQUIRE(l.swa == ((i + 1) % 6 != 0));
        REQUIRE(l.swa ? (l.n_head_kv == 8 && l.head_dim == 256 && !l.k_eq_v)
                      : (l.n_head_kv == 2 && l.head_dim == 512 && l.k_eq_v));
        global += !l.swa;
    }
    REQUIRE(global == 5);
    REQUIRE(m.q4_0_tensors == 266 && m.f32_tensors == 392);
    REQUIRE(c.expert_bytes() == 2230272u + 1115136u);
    REQUIRE(m.expert_bytes == Bytes(30) * 128 * c.expert_bytes());
}

void test_gguf(const fs::path& dir) {
    ModelFile m;
    std::string err;
    REQUIRE(parses(write_a4b(dir, "a4b.gguf"), m, err));
    check_model_shape(m);
    // Sum of the 266 Q4_0 and 392 F32 tensor payloads (13.26 GiB, 14.23 GB).
    constexpr Bytes a4b_tensor_bytes = 14233222264ull;
    REQUIRE(m.tensor_bytes == a4b_tensor_bytes);
    const struct { Variant v; const char* expect; } bad[] = {
        {{64, false, false, false}, "26B A4B shape"},
        {{128, true, false, false}, "missing blk.7.ffn_down_exps.scale"},
        {{128, false, true, false}, "which the kernels do not read"},
        {{128, false, false, true}, "unexpected tensor"},
    };
    int i = 0;
    for (const auto& b : bad) {
        ModelFile x;
        std::string e;
        REQUIRE(!parses(write_a4b(dir, "bad" + std::to_string(i++) + ".gguf", b.v), x, e));
        if (e.find(b.expect) == std::string::npos) throw std::runtime_error("unexpected rejection message: " + e);
    }
    std::cout << "gguf: synthetic 26B A4B header parses (266 Q4_0 + 392 F32), 4 malformed variants rejected\n";
#ifdef G4MOE_TEST_MODEL
    const fs::path real = G4MOE_TEST_MODEL;
    std::error_code ec;
    if (fs::is_regular_file(real, ec)) {
        ModelFile r;
        REQUIRE(r.open(real.string(), err));
        check_model_shape(r);
        REQUIRE(r.tensor_bytes == a4b_tensor_bytes);
        std::printf("gguf: real header %s: %.2f GiB tensors, %.2f GiB experts, %.2f GiB dense\n",
                    real.filename().string().c_str(), double(r.tensor_bytes) / double(kGiB),
                    double(r.expert_bytes) / double(kGiB), double(r.dense_bytes()) / double(kGiB));
    } else {
        std::cout << "gguf: real model not present, skipped\n";
    }
#endif
}

// ---------------------------------------------------------------------------------------------------------------
void test_swa_prefix() {
    constexpr unsigned window = 1024, cap = 1028;
    REQUIRE(!swa_prefix_intact(0, 0, window, cap));
    REQUIRE(!swa_prefix_intact(8, 7, window, cap));
    REQUIRE(swa_prefix_intact(1, cap, window, cap));
    REQUIRE(!swa_prefix_intact(1, cap + 1, window, cap));
    REQUIRE(swa_prefix_intact(window, cap, window, cap));
    REQUIRE(!swa_prefix_intact(window, cap + 1, window, cap));
    REQUIRE(swa_prefix_intact(131072, 131072, window, cap));
    REQUIRE(swa_prefix_intact(131072, 131072 + 3, window, cap));
    REQUIRE(swa_prefix_intact(131072, 131072 + 4, window, cap));
    REQUIRE(!swa_prefix_intact(131072, 131072 + 5, window, cap));
    REQUIRE(swa_prefix_intact(131072 - 1, 131072 + 3, window, cap));
    REQUIRE(!swa_prefix_intact(131072 - 2, 131072 + 3, window, cap));
    REQUIRE(!swa_prefix_intact(4096, 131072, window, cap));
    REQUIRE(swa_prefix_intact(31, 32, window, 32)); // Context caps the ring below the window.
    REQUIRE(swa_prefix_intact(UINT32_MAX, UINT32_MAX, window, cap));

    // Compare the helper with actual slot ownership for every short prefix through multiple ring wraps.
    for (unsigned ring_cap = 1; ring_cap <= 12; ++ring_cap) {
        std::vector<unsigned> slots(ring_cap);
        for (unsigned written = 1; written <= 3 * ring_cap; ++written) {
            slots[(written - 1) % ring_cap] = written - 1;
            for (unsigned keep = 1; keep <= written; ++keep) {
                for (unsigned swa = 1; swa <= 12; ++swa) {
                    bool intact = true;
                    for (unsigned t = keep > swa ? keep - swa : 0; t < keep; ++t)
                        intact &= slots[t % ring_cap] == t;
                    REQUIRE(swa_prefix_intact(keep, written, swa, ring_cap) == intact);
                }
            }
        }
    }
}

void test_partition() {
    const auto c = default_a4b_config();
    const Bytes dense = Bytes(1.27 * double(kGiB));
    // RX 9070 XT headless: WDDM budget ~15.6 GB minus 256 MiB driver margin.
    auto full = plan_memory(c, dense, 15100 * kMiB, 4096, 1024);
    REQUIRE(full.fits && full.resident == full.total && full.total == 3840 && full.experts_host == 0);
    REQUIRE(full.total_vram <= 15100 * kMiB);
    auto p = place_experts(c, full.resident);
    REQUIRE(p.all_resident());
    constexpr Bytes draft = 226 * kMiB; // Round the reported 225.4 MiB up.
    const Bytes model_dense = 14233222264ull - Bytes(c.n_layer) * c.n_expert * c.expert_bytes();
    const auto with_draft = plan_memory(c, model_dense, 15100 * kMiB - draft, 4096, 1024);
    REQUIRE(with_draft.fits && with_draft.resident == 3840 && with_draft.total_vram + draft <= 15100 * kMiB);
    REQUIRE(scratch_layout(c, 1).logits >= Bytes(c.n_vocab) * kMaxDecodeRows * sizeof(float));
    REQUIRE(scratch_layout(c, 1).groups >= sizeof(DecodeGroups));
    REQUIRE(kv_bytes(c, 4096, 1) == kv_bytes(c, 4096, kMaxDecodeRows));
    for (int l = 0; l < 30; ++l)
        for (int e = 0; e < 128; ++e) REQUIRE(p.slot[std::size_t(l)][std::size_t(e)] == e); // slot == expert (GGUF layout)
    // RX 9060 XT driving displays: 3 GiB display reserve, DWM 8 GB observed -> ~7.3 GiB net.
    for (Bytes budget : {12 * kGiB, 11 * kGiB, Bytes(7.3 * double(kGiB))}) {
        auto h = plan_memory(c, dense, budget, 8192, 512);
        REQUIRE(h.fits && h.resident < h.total && h.total_vram <= budget);
        REQUIRE(h.resident == std::size_t((budget - h.dense - h.kv - h.scratch) / c.expert_bytes()));
        REQUIRE(h.experts_host == Bytes(h.total - h.resident) * c.expert_bytes());
        auto q = place_experts(c, h.resident, nullptr, PlacementPolicy::Uniform);
        int lo = 128, hi = 0;
        for (int l = 0; l < 30; ++l) {
            lo = std::min(lo, q.resident[std::size_t(l)]);
            hi = std::max(hi, q.resident[std::size_t(l)]);
            int count = 0, next = 0;
            for (int e = 0; e < 128; ++e) {
                const int s = q.slot[std::size_t(l)][std::size_t(e)];
                if (s >= 0) { REQUIRE(s == next); ++next; ++count; }
            }
            REQUIRE(count == q.resident[std::size_t(l)]);
        }
        REQUIRE(hi - lo <= 1 && q.resident_total == h.resident && q.cold_total == 3840 - h.resident);
        std::printf("partition: budget %.2f GiB ctx 8192 -> %zu/3840 experts resident (%d-%d per layer), %.2f GiB host\n",
                    double(budget) / double(kGiB), h.resident, lo, hi, double(h.experts_host) / double(kGiB));
    }
    // Simulated cap below one expert per layer.
    REQUIRE(!plan_memory(c, dense, dense + 256 * kMiB, 4096, 512).fits);
    // Ranking: the listed experts are resident first.
    std::vector<std::vector<int>> ranking(30, std::vector<int>{5, 9, 77});
    auto r = place_experts(c, 90, &ranking, PlacementPolicy::Uniform);
    for (int l = 0; l < 30; ++l)
        REQUIRE(r.slot[std::size_t(l)][5] >= 0 && r.slot[std::size_t(l)][9] >= 0 && r.slot[std::size_t(l)][77] >= 0);
    // KV: SWA rings stay bounded, global single-V grows with the context.
    const Bytes kv4 = kv_bytes(c, 4096, 512), kv64 = kv_bytes(c, 65536, 512);
    const Bytes glb_per_token = 5ull * 2 * 512 * 34 / 32;
    REQUIRE(kv64 - kv4 == glb_per_token * (65536 - 4096));
    REQUIRE(kv_bytes(c, 1536, 512) == kv_bytes(c, 1536, 4096)); // SWA ring capped by the context
    std::printf("partition: 16 GB resident %.2f GiB total (KV %.0f MiB @4K, scratch %.0f MiB @1024)\n",
                double(full.total_vram) / double(kGiB), double(full.kv) / double(kMiB), double(full.scratch) / double(kMiB));
}

// Every expert of every layer is either on one unique GPU slot (slots 0..resident-1 in expert order) or on the CPU.
void check_placement(const Config& c, const ExpertPlacement& p, std::size_t resident_total) {
    REQUIRE(p.layers == c.n_layer && p.experts == c.n_expert);
    REQUIRE(p.slot.size() == std::size_t(c.n_layer) && p.resident.size() == std::size_t(c.n_layer));
    std::size_t sum = 0;
    int full = 0, first_cold = c.n_layer;
    for (int l = 0; l < c.n_layer; ++l) {
        const auto& row = p.slot[std::size_t(l)];
        REQUIRE(row.size() == std::size_t(c.n_expert));
        std::vector<int> used(std::size_t(c.n_expert), 0);
        int next = 0, gpu = 0, cpu = 0;
        for (int e = 0; e < c.n_expert; ++e) {
            const int s = row[std::size_t(e)];
            REQUIRE(s >= -1 && s < c.n_expert);
            if (s < 0) { ++cpu; continue; }
            REQUIRE(s == next && !used[std::size_t(s)]); // unique, dense, follows the expert index
            used[std::size_t(s)] = 1;
            ++next;
            ++gpu;
        }
        REQUIRE(gpu == p.resident[std::size_t(l)] && gpu + cpu == c.n_expert);
        sum += std::size_t(gpu);
        if (gpu == c.n_expert) ++full;
        else if (first_cold == c.n_layer) first_cold = l;
    }
    REQUIRE(sum == resident_total && p.resident_total == resident_total);
    REQUIRE(p.cold_total == std::size_t(c.n_layer) * std::size_t(c.n_expert) - resident_total);
    REQUIRE(p.full_layers == full && p.first_cold_layer == first_cold && p.hybrid_layers() == c.n_layer - full);
}

void test_placement() {
    const auto c = default_a4b_config();
    struct Case { std::size_t resident; int full, partial; const char* what; };
    // full = GPU-only prefix length, partial = resident experts on layer `full` (then CPU-only to the end).
    for (const Case k : {Case{3840, 30, 0, "all resident"}, Case{3802, 29, 90, "display RX 9070 XT"},
                         Case{3678, 28, 94, "256K context"}, Case{3111, 24, 39, "12 GiB cap"},
                         Case{3072, 24, 0, "exact layer multiple"}, Case{30, 0, 30, "planner minimum"}}) {
        const auto p = place_experts(c, k.resident); // default policy = layer
        check_placement(c, p, k.resident);
        REQUIRE(p.full_layers == k.full);
        REQUIRE(p.first_cold_layer == (k.resident == 3840 ? 30 : k.full));
        for (int l = 0; l < 30; ++l) {
            const int want = l < k.full ? 128 : l == k.full ? k.partial : 0;
            REQUIRE(p.resident[std::size_t(l)] == want);
            if (want == 128)
                for (int e = 0; e < 128; ++e) REQUIRE(p.slot[std::size_t(l)][std::size_t(e)] == e); // GGUF layout
        }
        int cpu_only = 0;
        for (int r : p.resident) cpu_only += r == 0;
        std::printf("placement layer: %-20s %4zu/3840 -> gpu_full_layers=%d hybrid_layers=%d (cpu_only=%d) "
                    "first_cold_layer=%d\n",
                    k.what, k.resident, p.full_layers, p.hybrid_layers(), cpu_only, p.first_cold_layer);
        // Uniform keeps the old even split: every layer differs by at most one, earlier layers take the remainder.
        const auto u = place_experts(c, k.resident, nullptr, PlacementPolicy::Uniform);
        check_placement(c, u, k.resident);
        for (int l = 0; l < 30; ++l)
            REQUIRE(u.resident[std::size_t(l)] == int(k.resident / 30 + (std::size_t(l) < k.resident % 30 ? 1 : 0)));
        if (k.resident < 3840) REQUIRE(u.first_cold_layer == 0 && u.full_layers == 0);
    }
    // Exact expectations from the problem statement.
    {
        const auto d = place_experts(c, 3802);
        REQUIRE(d.full_layers == 29 && d.first_cold_layer == 29 && d.hybrid_layers() == 1 && d.resident[29] == 90);
        const auto q = place_experts(c, 3678);
        REQUIRE(q.full_layers == 28 && q.first_cold_layer == 28 && q.hybrid_layers() == 2);
        REQUIRE(q.resident[28] == 94 && q.resident[29] == 0);
        const auto t = place_experts(c, 3111);
        REQUIRE(t.full_layers == 24 && t.first_cold_layer == 24 && t.hybrid_layers() == 6 && t.resident[24] == 39);
        for (int l = 25; l < 30; ++l) REQUIRE(t.resident[std::size_t(l)] == 0);
        for (int l = 25; l < 30; ++l)
            for (int e = 0; e < 128; ++e) REQUIRE(t.slot[std::size_t(l)][std::size_t(e)] == -1);
    }
    // Ranking in layer mode: full layers ignore it (slot == expert), the partial layer takes the ranked experts first.
    {
        std::vector<std::vector<int>> ranking(30, std::vector<int>{127, 5, 9, 77, 5, -3, 200});
        const auto r = place_experts(c, 128 * 3 + 4, &ranking);
        check_placement(c, r, 128 * 3 + 4);
        REQUIRE(r.full_layers == 3 && r.first_cold_layer == 3 && r.resident[3] == 4);
        for (int e : {5, 9, 77, 127}) REQUIRE(r.slot[3][std::size_t(e)] >= 0);
        REQUIRE(r.slot[3][5] == 0 && r.slot[3][9] == 1 && r.slot[3][77] == 2 && r.slot[3][127] == 3);
        for (int l = 4; l < 30; ++l) REQUIRE(r.resident[std::size_t(l)] == 0);
        // Same ranking under uniform still makes the listed experts resident on every layer.
        const auto u = place_experts(c, 90, &ranking, PlacementPolicy::Uniform);
        check_placement(c, u, 90);
        for (int l = 0; l < 30; ++l)
            REQUIRE(u.slot[std::size_t(l)][127] >= 0 && u.slot[std::size_t(l)][5] >= 0 && u.slot[std::size_t(l)][9] >= 0);
    }
    // MOFU_G4MOE_PLACEMENT: unset / layer -> Layer, uniform -> Uniform, anything else is rejected.
    const auto set_env = [](const char* v) {
#ifdef _WIN32
        _putenv_s("MOFU_G4MOE_PLACEMENT", v);
#else
        if (*v) setenv("MOFU_G4MOE_PLACEMENT", v, 1); else unsetenv("MOFU_G4MOE_PLACEMENT");
#endif
    };
    set_env("");
    REQUIRE(placement_from_environment() == PlacementPolicy::Layer);
    set_env("layer");
    REQUIRE(placement_from_environment() == PlacementPolicy::Layer);
    set_env("uniform");
    REQUIRE(placement_from_environment() == PlacementPolicy::Uniform);
    set_env("even");
    bool threw = false;
    try { (void)placement_from_environment(); } catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);
    set_env("");
    // Over-asking clamps to the model; names round-trip.
    REQUIRE(place_experts(c, 99999).all_resident());
    REQUIRE(std::string(placement_name(PlacementPolicy::Layer)) == "layer");
    REQUIRE(std::string(placement_name(PlacementPolicy::Uniform)) == "uniform");
    std::cout << "placement: layer-complete prefix + hybrid tail, uniform A/B split, unique slot mapping\n";
}

// ---------------------------------------------------------------------------------------------------------------
using rdna4::runtime::ElasticKvArray;
using rdna4::runtime::ElasticKvPlan;
using rdna4::runtime::ElasticKvSpec;
using rdna4::runtime::ElasticKvTracker;

template <class E, class F> bool throws(F&& f) {
    try { f(); } catch (const E&) { return true; }
    return false;
}

// Structural invariants of one plan: tiers, monotonic residency, disjoint KV / record regions, exact byte budget.
void check_elastic_plan(const Config& c, const ElasticKvPlan& p, unsigned context, std::size_t pinned) {
    const Bytes record = c.expert_bytes();
    const auto& tiers = p.tiers();
    REQUIRE(record % 256 == 0 && record % kQ4_0Bytes == 0 && c.gate_up_bytes() % kQ4_0Bytes == 0);
    REQUIRE(p.max_cap() == context && tiers.back() == context && p.resident_at(context) == pinned);
    REQUIRE(p.peak() >= pinned && p.peak() <= 3840 && p.enabled() == (p.peak() > pinned));
    for (std::size_t i = 0; i < tiers.size(); ++i) {
        REQUIRE(i == 0 || tiers[i] > tiers[i - 1]);
        const std::size_t resident = p.resident_at(tiers[i]);
        REQUIRE(i == 0 || resident <= p.resident_at(tiers[i - 1]));
        // The initial tier is the largest one that costs no expert.
        REQUIRE((resident == p.peak()) == (tiers[i] <= p.initial_cap()));
        // KV of this tier ends below the lowest surviving record.
        if (resident) REQUIRE(p.kv_bytes(tiers[i]) <= p.record_offset(resident - 1));
    }
    for (std::size_t r = pinned / 128 * 128; r + 1 < p.peak(); ++r)
        REQUIRE(p.record_offset(r) == p.record_offset(r + 1) + record && p.record_offset(r) % 256 == 0);
    if (pinned) REQUIRE(p.record_offset(pinned - 1) == p.kv_bytes(context));
    const std::size_t first = pinned / 128 * 128;
    REQUIRE(p.arena_bytes(first) == p.kv_bytes(context) + (pinned - first) * record);
    if (pinned > first) REQUIRE(p.record_offset(first) + record == p.arena_bytes(first));
    // The arena holds exactly the static global KV reservation.
    Bytes global = 0;
    for (int l = 0; l < c.n_layer; ++l)
        if (!c.layers[std::size_t(l)].swa) global += align256(kv_layer_bytes(c, l, context, 1024));
    REQUIRE(p.kv_bytes(context) == global);
}

void test_elastic_tiers() {
    const auto c = default_a4b_config();
    const Bytes dense = 14233222264ull - Bytes(c.n_layer) * c.n_expert * c.expert_bytes();
    struct Budget { const char* what; Bytes bytes; };
    // 16 GB headless: the measured static split of the 256K run (3,631 experts).
    const Bytes headless = dense + kv_bytes(c, 262144, 1024) + scratch_bytes(c, 1024) + 3631 * c.expert_bytes();
    for (const Budget b : {Budget{"16 GB headless", headless}, Budget{"14.2 GiB display", Bytes(14.2 * double(kGiB))},
                           Budget{"12 GiB desktop", 12 * kGiB}}) {
        for (unsigned context : {4096u, 32768u, 131072u, 262144u}) {
            const auto mem = plan_memory(c, dense, b.bytes, context, 1024);
            REQUIRE(mem.fits);
            const auto p = elastic_kv_plan(c, context, mem.resident);
            check_elastic_plan(c, p, context, mem.resident);
            // Nothing to lend when every expert already fits, or when one tier covers the context.
            if (mem.resident == mem.total || context <= 32768)
                REQUIRE(!p.enabled() && p.initial_cap() == context && p.peak() == mem.resident);
            else
                REQUIRE(p.enabled() && p.initial_cap() < context);
            std::printf("elastic: %-16s ctx %6u -> static %zu, elastic %zu/3840 up to %u tokens (%zu tiers)\n", b.what,
                        context, mem.resident, p.peak(), p.initial_cap(), p.tiers().size());
        }
    }
    const auto full = elastic_kv_plan(c, 262144, 3631);
    REQUIRE(full.peak() == 3840 && full.initial_cap() == 131072);
    REQUIRE(plan_memory(c, dense, headless, 131072, 1024).resident == 3840); // --ctx 131072 stays a no-op
    // More cold experts than the smallest tier can lend room for: start there, with every byte lent.
    const auto tight = elastic_kv_plan(c, 262144, 2900);
    REQUIRE(tight.enabled() && tight.initial_cap() == 32768 && tight.peak() < 3840);
    REQUIRE(tight.record_offset(tight.peak() - 1) - tight.kv_bytes(32768) < c.expert_bytes());

    // Tier list: a remainder below half a step joins the last tier.
    REQUIRE(elastic_kv_plan(c, 40000, 3000).tiers() == std::vector<unsigned>{40000});
    REQUIRE(elastic_kv_plan(c, 65536 + 100, 3000).tiers() == (std::vector<unsigned>{32768, 65636}));
    REQUIRE(full.tier_for(0) == 32768 && full.tier_for(131072) == 131072 && full.tier_for(131073) == 163840);
    REQUIRE(throws<std::out_of_range>([&] { (void)full.tier_for(262145); }));
    REQUIRE(throws<std::invalid_argument>([] { ElasticKvPlan p{ElasticKvSpec{}}; }));
    REQUIRE(throws<std::invalid_argument>([&] { (void)elastic_kv_plan(c, 262144, 3841); }));
}

// Runs the copies on a byte arena. Every copy must be a valid non-overlapping memcpy.
void run_copies(std::vector<std::uint8_t>& arena, const std::vector<rdna4::runtime::ElasticKvCopy>& copies) {
    for (const auto& m : copies) {
        REQUIRE(m.bytes && m.src + m.bytes <= m.dst && m.dst + m.bytes <= arena.size());
        std::memcpy(arena.data() + m.dst, arena.data() + m.src, std::size_t(m.bytes));
    }
}

std::uint8_t kv_byte(std::size_t array, unsigned head, unsigned row, std::uint64_t b) {
    std::uint64_t h = (array + 1) * 0x9E3779B97F4A7C15ull ^ (head + 1) * 0xC2B2AE3D27D4EB4Full ^
                      (row + 1) * 0x165667B19E3779F9ull ^ (b + 1) * 0x27D4EB2F165667C5ull;
    return std::uint8_t((h ^ (h >> 29) ^ (h >> 47)) & 0xff);
}
void write_rows(const ElasticKvPlan& p, std::vector<std::uint8_t>& arena, unsigned cap, unsigned row0, unsigned row1) {
    for (std::size_t i = 0; i < p.spec().arrays.size(); ++i) {
        const auto& a = p.spec().arrays[i];
        for (unsigned h = 0; h < a.heads; ++h)
            for (unsigned r = row0; r < row1; ++r)
                for (std::uint64_t b = 0; b < a.row_bytes; ++b)
                    arena[std::size_t(p.array_offset(i, cap) + (std::uint64_t(h) * cap + r) * a.row_bytes + b)] =
                        kv_byte(i, h, r, b);
    }
}
bool rows_intact(const ElasticKvPlan& p, const std::vector<std::uint8_t>& arena, unsigned cap, unsigned rows) {
    for (std::size_t i = 0; i < p.spec().arrays.size(); ++i) {
        const auto& a = p.spec().arrays[i];
        for (unsigned h = 0; h < a.heads; ++h)
            for (unsigned r = 0; r < rows; ++r)
                for (std::uint64_t b = 0; b < a.row_bytes; ++b)
                    if (arena[std::size_t(p.array_offset(i, cap) + (std::uint64_t(h) * cap + r) * a.row_bytes + b)] !=
                        kv_byte(i, h, r, b))
                        return false;
    }
    return true;
}

void test_elastic_repack() {
    // Same shape as the model (5 layers, 2 heads, value and scale arrays) at a reduced token count, plus a layout
    // with separate K and V and uneven capacities that need alignment padding.
    std::vector<ElasticKvArray> model;
    for (int l = 0; l < 5; ++l) model.insert(model.end(), {{2, 64}, {2, 4}});
    const std::vector<ElasticKvArray> split{{3, 17}, {3, 2}, {3, 17}, {3, 2}, {1, 5}};
    std::size_t cases = 0;
    for (const auto& arrays : {model, split}) {
        for (unsigned max_cap : {512u, 500u, 419u}) {
            ElasticKvSpec s;
            s.arrays = arrays;
            s.max_cap = max_cap;
            s.step = 64;
            s.expert_bytes = 1024;
            s.experts = 64;
            const ElasticKvPlan p(s);
            const auto& tiers = p.tiers();
            for (std::size_t a = 0; a < tiers.size(); ++a) {
                for (std::size_t b = a; b < tiers.size(); ++b) {
                    for (unsigned live : {0u, 1u, 33u, tiers[a] - 1, tiers[a]}) {
                        std::vector<std::uint8_t> arena(std::size_t(p.arena_bytes(0)), 0xEE);
                        write_rows(p, arena, tiers[a], 0, live);
                        const auto copies = p.repack(tiers[a], tiers[b], live);
                        run_copies(arena, copies);
                        REQUIRE(rows_intact(p, arena, tiers[b], live));
                        std::uint64_t bytes = 0, all = 0, tail = p.kv_bytes(tiers[b]);
                        for (const auto& m : copies) {
                            bytes += m.bytes;
                            REQUIRE(m.dst + m.bytes <= tail); // stays inside the new KV region
                        }
                        for (const auto& x : arrays) all += std::uint64_t(x.heads) * live * x.row_bytes;
                        // Everything moves except head 0 of the first array.
                        REQUIRE(bytes == (a == b ? 0 : all - live * arrays[0].row_bytes));
                        ++cases;
                    }
                }
            }
            REQUIRE(throws<std::invalid_argument>([&] { (void)p.repack(tiers[1], tiers[0], 0); }));
            REQUIRE(throws<std::invalid_argument>([&] { (void)p.repack(tiers[0], tiers[1], tiers[0] + 1); }));
        }
    }
    // Real geometry: the same order properties by arithmetic, and a small number of copies per growth.
    const auto c = default_a4b_config();
    std::size_t most = 0;
    for (unsigned context : {65536u + 16385u, 200000u, 262144u}) {
        const auto p = elastic_kv_plan(c, context, 3000);
        for (std::size_t a = 0; a + 1 < p.tiers().size(); ++a) {
            for (std::size_t b = a + 1; b < p.tiers().size(); ++b) {
                const auto copies = p.repack(p.tiers()[a], p.tiers()[b], p.tiers()[a]);
                std::uint64_t unread = p.kv_bytes(p.tiers()[a]); // sources are consumed top-down
                for (const auto& m : copies) {
                    REQUIRE(m.src + m.bytes <= m.dst && m.src + m.bytes <= unread);
                    unread = m.src; // everything still to be read lies below, and dst > src
                }
                most = std::max(most, copies.size());
            }
        }
    }
    REQUIRE(most <= 128);
    std::printf("elastic: in-place KV expansion keeps every live row in %zu layouts (at most %zu copies per growth)\n",
                cases, most);
}

// Host model of the engine: expert records and KV share one arena, eviction only updates the table.
void test_elastic_lifecycle() {
    // Placement: nested order, stable slots, every resident expert at its own record.
    const auto c = default_a4b_config();
    std::vector<std::vector<int>> ranking(30, std::vector<int>{127, 5, 9, 77, 5, -3, 200});
    for (const auto* rank : {static_cast<const std::vector<std::vector<int>>*>(nullptr), &std::as_const(ranking)}) {
        const auto order = expert_order(c, rank);
        REQUIRE(order.size() == 3840);
        for (std::size_t n : {std::size_t(0), std::size_t(1), std::size_t(3111), std::size_t(3631), std::size_t(3840)}) {
            const auto p = place_experts(c, n, rank);
            for (std::size_t r = 0; r < order.size(); ++r)
                REQUIRE((p.slot[std::size_t(order[r] / 128)][std::size_t(order[r] % 128)] >= 0) == (r < n));
        }
        for (std::size_t pinned : {std::size_t(3631), std::size_t(3584), std::size_t(3500), std::size_t(2900)}) {
            const auto plan = elastic_kv_plan(c, 262144, pinned);
            const ElasticExperts x(c, plan, rank);
            REQUIRE(x.first_rank(c) <= pinned && pinned - x.first_rank(c) < 128);
            REQUIRE(std::size_t(x.end_layer) * 128 >= plan.peak() && std::size_t(x.end_layer - 1) * 128 < plan.peak());
            const auto initial = x.placement(c, plan, plan.peak(), rank);
            for (unsigned cap : plan.tiers()) {
                const std::size_t resident = plan.resident_at(cap);
                const auto now = x.placement(c, plan, resident, rank);
                const auto reference = place_experts(c, resident, rank);
                REQUIRE(now.resident == reference.resident && now.first_cold_layer == reference.first_cold_layer);
                REQUIRE(now.resident_total == resident);
                for (std::size_t r = 0; r < order.size(); ++r) {
                    const int layer = order[r] / 128, e = order[r] % 128;
                    const int slot = now.slot[std::size_t(layer)][std::size_t(e)];
                    REQUIRE((slot >= 0) == (r < resident));
                    if (slot < 0) continue;
                    REQUIRE(slot == initial.slot[std::size_t(layer)][std::size_t(e)]); // never moves
                    if (x.contains(layer))
                        REQUIRE(x.layer_offset(c, plan, layer) + Bytes(slot) * c.expert_bytes() == plan.record_offset(r));
                    else
                        REQUIRE(slot == e); // layers below the arena are full and keep the GGUF layout
                }
            }
        }
    }

    // Tracker on the measured 256K split: 128K -> 160K -> ... -> 256K -> reset.
    {
        ElasticKvTracker t(elastic_kv_plan(c, 262144, 3631));
        REQUIRE(t.cap() == 131072 && t.resident() == 3840 && !t.pending_reset());
        REQUIRE(!t.grow_to(4096) && !t.grow_to(131072));
        std::size_t next = 3840; // evictions continue exactly where the previous one stopped, highest rank first
        for (unsigned needed : {131073u, 163841u, 200000u, 262144u}) {
            const unsigned before = t.cap();
            const auto m = t.grow_to(needed);
            REQUIRE(m && m->from_cap == before && m->to_cap == t.cap() && t.cap() >= needed);
            REQUIRE(m->from_resident == next && m->to_resident == t.resident() && t.resident() < next);
            const auto evicted = m->evicted();
            REQUIRE(evicted.size() == m->from_resident - m->to_resident);
            for (std::size_t r : evicted) {
                REQUIRE(r == --next);
                REQUIRE(t.plan().record_offset(r) < t.plan().kv_bytes(t.cap())); // only experts in the way
            }
            REQUIRE(!t.grow_to(needed));
        }
        REQUIRE(t.cap() == 262144 && t.resident() == 3631 && next == 3631);
        REQUIRE(throws<std::out_of_range>([&] { (void)t.grow_to(262145); }) && t.cap() == 262144);
        const auto back = t.pending_reset();
        REQUIRE(back && back->to_cap == 131072 && back->from_resident == 3631 && back->to_resident == 3840);
        REQUIRE(back->evicted().empty() && t.cap() == 262144); // pending until the caller confirms the upload
        t.reset();
        REQUIRE(t.cap() == 131072 && t.resident() == 3840 && !t.pending_reset());
        // A long prompt may skip tiers.
        const auto jump = t.grow_to(262144);
        REQUIRE(jump && jump->to_cap == 262144 && jump->evicted().size() == 209);
    }

    // Byte-level replay on a small arena, twice, with step-by-step growth and restoration from the host mirror.
    ElasticKvSpec s;
    for (int l = 0; l < 5; ++l) s.arrays.insert(s.arrays.end(), {{2, 64}, {2, 4}});
    s.max_cap = 512;
    s.step = 64;
    s.expert_bytes = 4096;
    s.experts = 96;
    s.pinned = 40;
    ElasticKvTracker t{ElasticKvPlan(s)};
    const auto& p = t.plan();
    REQUIRE(p.enabled() && p.initial_cap() < s.max_cap);
    const auto record_byte = [&](std::size_t rank, std::size_t b) { return std::uint8_t(rank * 131 + b * 7 + (b >> 8)); };
    std::vector<std::uint8_t> arena(std::size_t(p.arena_bytes(0)));
    std::vector<std::uint8_t> mirror((p.peak() - s.pinned) * s.expert_bytes); // lowest arena address first
    for (std::size_t r = 0; r < p.peak(); ++r)
        for (std::size_t b = 0; b < s.expert_bytes; ++b) {
            if (r < s.pinned) arena[std::size_t(p.record_offset(r)) + b] = record_byte(r, b);
            else mirror[(p.peak() - 1 - r) * s.expert_bytes + b] = record_byte(r, b);
        }
    const auto upload = [&](std::size_t count) {
        std::memcpy(arena.data() + p.record_offset(p.peak() - 1), mirror.data(), count * s.expert_bytes);
    };
    const auto residents_intact = [&] {
        for (std::size_t r = 0; r < t.resident(); ++r)
            for (std::size_t b = 0; b < s.expert_bytes; ++b)
                if (arena[std::size_t(p.record_offset(r)) + b] != record_byte(r, b)) return false;
        return true;
    };
    upload(p.peak() - s.pinned);
    for (int pass = 0; pass < 2; ++pass) {
        REQUIRE(t.cap() == p.initial_cap() && residents_intact());
        for (unsigned pos = 0; pos < s.max_cap;) {
            const unsigned n = std::min(37u, s.max_cap - pos);
            if (const auto m = t.grow_to(pos + n)) run_copies(arena, p.repack(m->from_cap, m->to_cap, pos));
            write_rows(p, arena, t.cap(), pos, pos + n);
            pos += n;
            REQUIRE(rows_intact(p, arena, t.cap(), pos) && residents_intact());
        }
        REQUIRE(t.cap() == s.max_cap && t.resident() == s.pinned);
        const auto back = t.pending_reset();
        REQUIRE(back);
        upload(back->to_resident - back->from_resident);
        t.reset();
    }
    REQUIRE(residents_intact());
    std::cout << "elastic: eviction order, stable slots and reset restoration verified on a byte arena\n";
}

void test_elastic_prefix() {
    const auto c = default_a4b_config();
    const auto p = elastic_kv_plan(c, 262144, 3631);
    constexpr unsigned batch = 1024, ring = 1024 + batch;
    // SWA rings have the same size at every tier, so growth has nothing to do there.
    for (unsigned cap : p.tiers()) {
        REQUIRE(cap >= ring);
        for (int l = 0; l < c.n_layer; ++l)
            if (c.layers[std::size_t(l)].swa) REQUIRE(kv_layer_bytes(c, l, cap, batch) == kv_layer_bytes(c, l, 262144, batch));
    }
    REQUIRE(p.spec().arrays.size() == 10); // five global K = V layers, values and scales
    // Growth keeps absolute positions, so the ledger's rewind decision is the same before and after it, and a session
    // can rewind below the old capacity without shrinking.
    ElasticKvTracker t(p);
    rdna4::PrefixLedger ledger;
    std::vector<std::int32_t> ids(131072, 7);
    ledger.begin_write(ids.size());
    REQUIRE(!t.grow_to(ids.size()));
    ledger.commit(ids);
    const bool near_before = ledger.can_rewind(131071, 1024, ring), far_before = ledger.can_rewind(4096, 1024, ring);
    REQUIRE(near_before && !far_before);
    ledger.begin_write(4); // speculative verify rows cross the tier, three of them are rejected
    REQUIRE(t.grow_to(ids.size() + 4) && t.cap() == 163840);
    ledger.commit_one(7);
    REQUIRE(ledger.max_written() == 131076 && ledger.max_written() <= t.cap());
    REQUIRE(ledger.can_rewind(131072, 1024, ring) == near_before && ledger.can_rewind(4096, 1024, ring) == far_before);
    ledger.truncate(131071);
    REQUIRE(!t.grow_to(ledger.size() + 1) && t.cap() == 163840 && t.pending_reset());
    std::cout << "elastic: SWA rings and prefix rewinds are independent of the KV tier\n";
}

// ---------------------------------------------------------------------------------------------------------------
std::vector<std::uint8_t> random_q4_0(std::mt19937& rng, int rows, int nb) {
    std::vector<std::uint8_t> w(std::size_t(rows) * std::size_t(nb) * 18);
    std::uniform_real_distribution<float> scale(1e-4f, 0.05f);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::size_t b = 0; b < w.size() / 18; ++b) {
        const std::uint16_t d = cpu::fp32_to_fp16(scale(rng) * (byte(rng) & 1 ? 1.0f : -1.0f));
        std::memcpy(&w[b * 18], &d, 2);
        for (int j = 0; j < 16; ++j) w[b * 18 + 2 + std::size_t(j)] = std::uint8_t(byte(rng));
    }
    return w;
}

using Lanes = std::array<float, 32>;

struct DecodeActivation {
    float d, s;
    std::array<int, kQK> q;
};

DecodeActivation random_decode_activation(std::mt19937& rng) {
    DecodeActivation x{};
    x.d = std::uniform_real_distribution<float>(0.001f, 0.07f)(rng);
    std::uniform_int_distribution<int> byte(-127, 127);
    int sum = 0;
    for (auto& q : x.q) {
        q = byte(rng);
        sum += q;
    }
    x.s = x.d * float(sum);
    return x;
}

struct DecodeWeight {
    float d;
    std::array<int, kQK> q;
};

DecodeWeight decode_weight(const std::uint8_t* packed) {
    std::uint16_t d;
    std::memcpy(&d, packed, sizeof(d));
    DecodeWeight w{cpu::fp16_to_fp32(d), {}};
    for (int i = 0; i < 16; ++i) {
        w.q[i] = packed[2 + i] & 15;
        w.q[16 + i] = packed[2 + i] >> 4;
    }
    return w;
}

float decode_dot(const DecodeWeight& w, const DecodeActivation& x) {
    int dot = 0;
    for (int i = 0; i < kQK; ++i) dot += w.q[i] * x.q[i];
    return w.d * std::fma(x.d, float(dot), -8.0f * x.s);
}

float reduce_lanes(Lanes lanes) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const auto prev = lanes;
        for (int lane = 0; lane < 32; ++lane) lanes[lane] += prev[lane ^ offset];
    }
    return lanes[0];
}

void require_same_float(float a, float b) {
    REQUIRE(std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b));
}

void test_grouped_decode() {
    constexpr int gate_nb = 2816 / kQK, down_nb = kExpertFf / kQK;
    std::mt19937 rng(711);
    const auto gate_up = random_q4_0(rng, 2 * kMaxDecodeRoutes, gate_nb);
    const auto down = random_q4_0(rng, kMaxDecodeRoutes, down_nb);
    std::array<std::array<DecodeActivation, gate_nb>, kMaxDecodeRows> x;
    std::array<std::array<DecodeActivation, down_nb>, kMaxDecodeRoutes> act;
    std::array<float, kMaxDecodeRoutes> weight;
    for (auto& row : x) for (auto& block : row) block = random_decode_activation(rng);
    for (auto& row : act) for (auto& block : row) block = random_decode_activation(rng);
    for (auto& w : weight) w = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);

    for (int M = 2; M <= kMaxDecodeRows; ++M) {
        const int total = M * kDecodeTopK;
        for (int layout = 0; layout < 5; ++layout) {
            std::array<int, kMaxDecodeRoutes> slots{};
            std::array<int, kMaxDecodeRoutes> frequency{}, seen{};
            for (int route = 0; route < total; ++route) {
                const int m = route / kDecodeTopK, rank = route % kDecodeTopK;
                int slot = route; // No overlap.
                if (layout == 1) slot = (rank + m) % kDecodeTopK; // Every expert repeats, with rotated ranks.
                if (layout == 2) slot = (rank + 3 * m) % 14; // Mixed group sizes.
                if (layout == 3) {
                    slot = (rank + 3 * m) % 14;
                    if (slot % 3 == 0) slot = -1;
                }
                if (layout == 4) slot = -1; // All CPU, no GPU weight reads.
                slots[route] = slot;
                if (slot >= 0) ++frequency[slot];
            }

            std::array<std::array<Lanes, 2>, kMaxDecodeRoutes> grouped_gate{};
            std::array<std::array<float, down_nb>, kMaxDecodeRoutes> grouped_down{};
            int groups = 0, gate_loads = 0, down_loads = 0;
            for (int leader = 0; leader < total; ++leader) {
                const auto group = expert_group(slots.data(), leader, total);
                if (!group.count) continue;
                ++groups;
                REQUIRE(group.slot == slots[leader] && group.routes[0] == leader);
                REQUIRE(group.count == frequency[group.slot] && group.count <= M);
                for (int i = 0; i < group.count; ++i) {
                    const int route = group.routes[i];
                    REQUIRE(route < total && slots[route] == group.slot && ++seen[route] == 1);
                    REQUIRE(i == 0 || route / kDecodeTopK > group.routes[i - 1] / kDecodeTopK);
                }
                for (int p = 0; p < 2; ++p) {
                    for (int ib = 0; ib < gate_nb; ++ib) {
                        const auto w = decode_weight(gate_up.data() + ((2 * group.slot + p) * gate_nb + ib) * kQ4_0Bytes);
                        ++gate_loads;
                        for (int i = 0; i < group.count; ++i) {
                            const int route = group.routes[i];
                            grouped_gate[route][p][ib % 32] += decode_dot(w, x[route / kDecodeTopK][ib]);
                        }
                    }
                }
                for (int ib = 0; ib < down_nb; ++ib) {
                    const auto w = decode_weight(down.data() + (group.slot * down_nb + ib) * kQ4_0Bytes);
                    ++down_loads;
                    for (int i = 0; i < group.count; ++i) {
                        const int route = group.routes[i];
                        grouped_down[route][ib] = decode_dot(w, act[route][ib]);
                    }
                }
            }
            REQUIRE(groups == std::count_if(frequency.begin(), frequency.end(), [](int n) { return n != 0; }));
            REQUIRE(gate_loads == groups * 2 * gate_nb && down_loads == groups * down_nb);
            if (layout == 1) REQUIRE(groups == kDecodeTopK && down_loads * M == total * down_nb);
            if (layout == 4) REQUIRE(groups == 0 && gate_loads == 0 && down_loads == 0);
            for (int route = 0; route < total; ++route) {
                const int slot = slots[route];
                REQUIRE(seen[route] == (slot >= 0 ? 1 : 0));
                if (slot < 0) continue;
                for (int p = 0; p < 2; ++p) {
                    Lanes expected{};
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int ib = lane; ib < gate_nb; ib += 32) {
                            const auto w = decode_weight(gate_up.data() + ((2 * slot + p) * gate_nb + ib) * kQ4_0Bytes);
                            expected[lane] += decode_dot(w, x[route / kDecodeTopK][ib]);
                        }
                    }
                    const auto& actual = grouped_gate[route][p];
                    for (int lane = 0; lane < 32; ++lane) require_same_float(actual[lane], expected[lane]);
                    require_same_float(reduce_lanes(actual), reduce_lanes(expected));
                }
            }
            for (int m = 0; m < M; ++m) {
                Lanes expected{}, actual{};
                for (int lane = 0; lane < 32; ++lane) {
                    for (int j = lane; j < kDecodeTopK * down_nb; j += 32) {
                        const int route = m * kDecodeTopK + j / down_nb, ib = j % down_nb, slot = slots[route];
                        if (slot < 0) continue;
                        const auto w = decode_weight(down.data() + (slot * down_nb + ib) * kQ4_0Bytes);
                        expected[lane] = std::fma(weight[route], decode_dot(w, act[route][ib]), expected[lane]);
                        actual[lane] = std::fma(weight[route], grouped_down[route][ib], actual[lane]);
                    }
                    require_same_float(actual[lane], expected[lane]);
                }
                require_same_float(reduce_lanes(actual), reduce_lanes(expected));
            }
        }
    }
    std::cout << "decode: M=2..4 route grouping, shared Q4_0 x Q8_1 dots and lane sums match per-token reference\n";
}

double reference_dot(const std::uint8_t* w, const cpu::Q8Row& x) {
    double acc = 0;
    for (int b = 0; b < x.nb(); ++b) {
        const std::uint8_t* wb = w + std::size_t(b) * 18;
        std::uint16_t d;
        std::memcpy(&d, wb, 2);
        long long s = 0;
        for (int j = 0; j < 16; ++j)
            s += (long long)((wb[2 + j] & 15) - 8) * x.blocks[std::size_t(b)].qs[j] +
                 (long long)((wb[2 + j] >> 4) - 8) * x.blocks[std::size_t(b)].qs[j + 16];
        acc += double(cpu::fp16_to_fp32(d)) * double(cpu::fp16_to_fp32(x.blocks[std::size_t(b)].d)) * double(s);
    }
    return acc;
}

void test_cpu() {
    using cpu::Isa;
    REQUIRE(cpu::fp16_to_fp32(cpu::fp32_to_fp16(1.0f)) == 1.0f && cpu::fp32_to_fp16(1.0f) == 0x3C00);
    REQUIRE(cpu::fp32_to_fp16(65504.0f) == 0x7BFF && cpu::fp32_to_fp16(-2.0f) == 0xC000);
    REQUIRE(cpu::fp32_to_fp16(1.0f + 1.0f / 4096.0f) == 0x3C00);      // ties to even
    REQUIRE(cpu::fp16_to_fp32(0x0001) == std::ldexp(1.0f, -24));      // smallest subnormal
    std::vector<Isa> isas;
    for (auto isa : {Isa::Scalar, Isa::Avx2, Isa::AvxVnni, Isa::Avx512}) {
        if (cpu::isa_supported(isa)) isas.push_back(isa);
        std::printf("cpu: %-8s %s\n", cpu::isa_name(isa), cpu::isa_supported(isa) ? "runs" : "not supported here (skipped)");
    }
    REQUIRE(isas.front() == Isa::Scalar && cpu::best_isa() == isas.back());
    std::mt19937 rng(1234);
    std::normal_distribution<float> act(0.0f, 1.0f);
    for (int K : {2816, 704, 64, 96}) {
        const int nb = K / 32, rows = 67;
        const auto w = random_q4_0(rng, rows, nb);
        std::vector<float> xf(static_cast<std::size_t>(K));
        for (auto& v : xf) v = act(rng) * (rng() % 7 == 0 ? 20.0f : 1.0f);
        cpu::Q8Row x;
        x.quantize(xf.data(), K);
        // Quantization: |x - d q| <= d / 2 (+ fp16 rounding of d)
        for (int b = 0; b < nb; ++b) {
            const float d = cpu::fp16_to_fp32(x.blocks[std::size_t(b)].d);
            for (int j = 0; j < 32; ++j)
                REQUIRE(std::fabs(xf[std::size_t(b * 32 + j)] - d * x.blocks[std::size_t(b)].qs[j]) <= 0.502f * d + 1e-3f * d * 127);
        }
        std::vector<float> ys(static_cast<std::size_t>(rows));
        cpu::matvec(Isa::Scalar, w.data(), nb, 0, rows, x, ys.data());
        for (int r = 0; r < rows; ++r) {
            const double ref = reference_dot(w.data() + std::size_t(r) * std::size_t(nb) * 18, x);
            REQUIRE(std::fabs(double(ys[std::size_t(r)]) - ref) <= 1e-5 * (std::fabs(ref) + 1.0));
        }
        for (auto isa : isas) {
            std::vector<float> y(static_cast<std::size_t>(rows));
            cpu::matvec(isa, w.data(), nb, 0, rows, x, y.data());
            REQUIRE(std::memcmp(y.data(), ys.data(), y.size() * 4) == 0);
        }
    }
    // Grouped prefill: two interleaved experts, full 16-token groups, partial
    // groups on both sides of the SIMD threshold, and non-multiple-of-8 block counts.
    {
        constexpr int E = 288, F = 160, N = 74;
        auto gu0 = random_q4_0(rng, F * 2, E / 32), gu1 = random_q4_0(rng, F * 2, E / 32);
        auto dn0 = random_q4_0(rng, E, F / 32), dn1 = random_q4_0(rng, E, F / 32);
        std::vector<cpu::Q8Row> input(N), scratch;
        std::vector<float> ref(N * E), actual(N * E), h;
        std::vector<cpu::ExpertJob> jobs;
        for (int i = 0; i < N; ++i) {
            float values[E];
            for (float& v : values) v = act(rng);
            input[i].quantize(values, E);
            const bool second = i < 72 && (i & 1);
            std::vector<cpu::ExpertJob> one{{
                (second ? gu1 : gu0).data(), (second ? dn1 : dn0).data(),
                &input[i], float(i - 30) / N, ref.data() + i * E}};
            cpu::run_experts(Isa::Scalar, nullptr, one, E, F, h, scratch);
            jobs.push_back(one.front());
            jobs.back().out = actual.data() + i * E;
        }
        cpu::ThreadPool pool(4);
        for (auto isa : isas) {
            std::fill(actual.begin(), actual.end(), -777.0f);
            cpu::run_experts(isa, &pool, jobs, E, F, h, scratch);
            REQUIRE(std::memcmp(actual.data(), ref.data(), ref.size() * sizeof(float)) == 0);
        }
    }
    // Expert FFN on the real geometry (2816 -> 1408 -> GeGLU -> 704 -> 2816), random weights; identical across ISAs and
    // thread counts.
    const int E = 2816, EF = 704;
    const auto gu = random_q4_0(rng, 2 * EF, E / 32), dn = random_q4_0(rng, E, EF / 32);
    std::vector<float> xf(E);
    for (auto& v : xf) v = act(rng);
    cpu::Q8Row x;
    x.quantize(xf.data(), E);
    std::vector<float> base;
    for (auto isa : isas) {
        for (unsigned threads : {1u, 5u}) {
            cpu::ThreadPool pool(threads);
            std::vector<float> out(E), h;
            std::vector<cpu::Q8Row> a;
            std::vector<cpu::ExpertJob> jobs{{gu.data(), dn.data(), &x, 0.37f, out.data()}};
            cpu::run_experts(isa, &pool, jobs, E, EF, h, a);
            if (base.empty()) base = out;
            REQUIRE(std::memcmp(base.data(), out.data(), out.size() * 4) == 0);
        }
    }
    // Same expert in double precision from the quantized activations (GeGLU on fp32 gate/up).
    {
        std::vector<float> g(2 * EF);
        cpu::matvec(cpu::Isa::Scalar, gu.data(), E / 32, 0, 2 * EF, x, g.data());
        std::vector<float> a(EF);
        for (int i = 0; i < EF; ++i) a[std::size_t(i)] = cpu::gelu_tanh(g[std::size_t(i)]) * g[std::size_t(EF + i)];
        cpu::Q8Row aq;
        aq.quantize(a.data(), EF);
        double err = 0, ref2 = 0;
        for (int r = 0; r < E; ++r) {
            const double ref = 0.37 * reference_dot(dn.data() + std::size_t(r) * (EF / 32) * 18, aq);
            err += (ref - base[std::size_t(r)]) * (ref - base[std::size_t(r)]);
            ref2 += ref * ref;
        }
        REQUIRE(std::sqrt(err / ref2) < 1e-6);
    }
#ifdef G4MOE_TEST_MODEL
    // Real weights: layer-0 expert 0 gate/up rows from the GGUF, all ISAs bit-identical.
    std::error_code ec;
    if (fs::is_regular_file(G4MOE_TEST_MODEL, ec)) {
        ModelFile m;
        std::string err;
        REQUIRE(m.open(G4MOE_TEST_MODEL, err));
        std::vector<std::uint8_t> w(m.cfg.gate_up_bytes());
        std::ifstream in(G4MOE_TEST_MODEL, std::ios::binary);
        in.seekg(std::streamoff(m.layers[0].gate_up_exps.offset));
        in.read(reinterpret_cast<char*>(w.data()), std::streamsize(w.size()));
        REQUIRE(bool(in));
        std::vector<float> ys(1408), y(1408);
        cpu::matvec(Isa::Scalar, w.data(), 88, 0, 1408, x, ys.data());
        for (auto isa : isas) {
            cpu::matvec(isa, w.data(), 88, 0, 1408, x, y.data());
            REQUIRE(std::memcmp(y.data(), ys.data(), y.size() * 4) == 0);
        }
        for (int r = 0; r < 1408; r += 97)
            REQUIRE(std::fabs(double(ys[std::size_t(r)]) - reference_dot(w.data() + std::size_t(r) * 88 * 18, x)) <=
                    1e-5 * (std::fabs(double(ys[std::size_t(r)])) + 1.0));
        std::cout << "cpu: real layer-0 expert-0 gate/up rows bit-identical across ISAs\n";
    }
#endif
    std::cout << "cpu: Q4_0 x Q8_0 tables bit-identical to scalar (" << isas.size()
              << " ISAs), exact vs integer reference, expert FFN thread-count independent\n";
}
// Tokens with a random but skewed choice of experts, against the rules of the GPU: it may only take slots on offer, and an
// expert that loses its slot has to be in RAM.
void test_expert_residency() {
    using rdna4::runtime::ExpertResidency;
    constexpr int kAll = 300, kSlots = 200, kSpares = 16, kRecords = kAll - kSlots + 2 * kSpares;
    ExpertResidency r(kAll, kSlots, kRecords);
    bool refused = false;
    try { ExpertResidency(kAll, kSlots, kAll - kSlots - 1); } catch (const std::invalid_argument&) { refused = true; }
    REQUIRE(refused);
    for (int e = 0; e < kSlots; ++e) r.put(e, e);
    for (int e = kSlots; e < kAll; ++e) r.store(e, e - kSlots);
    const auto check = [&] {
        for (int e = 0; e < kAll; ++e) {
            REQUIRE(r.slot(e) >= 0 || r.record(e) >= 0);
            REQUIRE(r.slot(e) < 0 || r.holder(r.slot(e)) == e);
        }
    };
    check();
    std::mt19937 random(7);
    int early = 0, late = 0;
    for (int token = 0; token < 4000; ++token) {
        const auto cold = r.coldest(2 * kSpares);
        REQUIRE(cold.size() == 2 * kSpares && std::ranges::is_sorted(cold, {}, [&](int s) { return r.use(r.holder(s)); }));
        const auto copies = r.copies(cold, 8);
        for (const auto& c : copies) {
            REQUIRE(r.holder(c.slot) == c.expert && r.record(c.expert) < 0 && c.record >= 0 && c.record < kRecords);
            r.store(c.expert, c.record);
        }
        check();
        std::vector<int> offers;
        for (const int s : cold) if (int(offers.size()) < kSpares && r.record(r.holder(s)) >= 0) offers.push_back(s);
        REQUIRE(token < 8 || int(offers.size()) == kSpares);
        r.next_token();
        std::size_t next = 0;
        for (int k = 0; k < 6; ++k) { // Mostly experts 180 to 280, half of which had no slot at first.
            const int e = random() % 10 ? 180 + int(random() % 100) : int(random() % kAll);
            r.used(e);
            if (r.slot(e) >= 0) continue;
            ++(token < 200 ? early : late);
            if (next < offers.size()) r.put(e, offers[next++]);
        }
        check();
    }
    REQUIRE(late * 200 < early * 3800 / 2); // Misses per token fall.
    const auto wanted = r.wanted(10);
    REQUIRE(wanted.size() == 10 && std::ranges::is_sorted(wanted, std::greater{}, [&](int e) { return r.use(e); }));
    const int slot = r.coldest(1).front(), gone = r.holder(slot);
    if (r.record(gone) < 0) r.store(gone, r.copies({slot}, 1).front().record);
    REQUIRE(ExpertResidency::spares_for(3000, 2000, 1010) == 64 && ExpertResidency::spares_for(3000, 2000, 1128) == 128);
    REQUIRE(ExpertResidency::spares_for(3000, 2000, 3000) == ExpertResidency::kMostSpares);
    r.vacate(slot);
    REQUIRE(r.slot(gone) < 0 && r.record(gone) >= 0 && r.holder(slot) < 0);
    std::cout << "cache: experts always have a place, only offered slots move, misses fall\n";
}
} // namespace

int main() try {
    const auto dir = fs::temp_directory_path() / ("g4moe-test-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    struct Cleanup { fs::path d; ~Cleanup() { std::error_code ec; fs::remove_all(d, ec); } } cleanup{dir};
    test_gguf(dir);
    test_swa_prefix();
    test_partition();
    test_placement();
    test_expert_residency();
    test_elastic_tiers();
    test_elastic_repack();
    test_elastic_lifecycle();
    test_elastic_prefix();
    test_cpu();
    test_grouped_decode();
    std::cout << "gemma4moe_cpu: all checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return 1;
}
