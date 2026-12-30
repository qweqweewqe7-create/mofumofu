#include <rdna4/context_choice.hpp>
#include <rdna4/plan.hpp>
#include <rdna4/speculative.hpp>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace rdna4;
namespace {
constexpr Bytes GiB = 1024 * MiB;
#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

GpuInfo gpu(int id, bool fast, bool display) {
    GpuInfo g{};
    g.hip_ordinal = id;
    g.arch = fast ? "gfx1201" : "gfx1200";
    g.pci_bus = fast ? "0000:03:00.0" : "0000:09:00.0";
    g.vram_total = 16 * GiB;
    g.vram_free = 15700 * MiB;
    g.wddm_known = g.display_known = true;
    g.drives_display = display;
    g.wddm_budget = 15600 * MiB;
    g.wddm_usage = 100 * MiB;
    return g;
}

HardwareProfile host(unsigned ram, unsigned physical, unsigned ccds, unsigned p_cores) {
    HardwareProfile h{};
    h.total_ram = ram * GiB;
    h.available_ram = h.available_commit = h.total_ram - 5 * GiB;
    h.commit_limit = h.total_ram;
    h.cpu.avx2 = h.cpu.fma = true;
    h.topo.physical = h.topo.logical = h.threads = physical;
    h.topo.l3_domains = ccds;
    h.topo.p_cores = p_cores;
    h.topo.e_cores = physical - p_cores;
    for (unsigned i = 0; i < physical; ++i)
        h.topo.cores.push_back({0, static_cast<std::uint8_t>(i < p_cores),
            static_cast<std::uint8_t>(i * ccds / physical), false, i, i});
    return h;
}

void enable_avx512(CpuCaps& c) {
    c.avx512f = c.avx512bw = c.avx512vl = c.avx512dq = c.avx512vnni = c.vbmi = true;
}

WeightIndex gemma() {
    WeightIndex w{};
    w.model = {"gemma4", 60, 5376};
    w.bytes = 17824 * MiB;
    return w;
}

WeightIndex generic_dense() {
    WeightIndex w;
    w.model = {"llama", 1, 1024};
    w.metadata = {{"llama.block_count",1}, {"llama.embedding_length",1024},
                  {"llama.feed_forward_length",4096}, {"llama.attention.head_count",8},
                  {"llama.attention.head_count_kv",4}, {"llama.context_length",8192},
                  {"llama.attention.layer_norm_rms_epsilon",1e-5}, {"llama.rope.dimension_count",128}};
    const auto tensor = [&](std::string name, Bytes cols, Bytes rows = 0) {
        const auto bytes = rows ? cols * rows / 256 * 144 : cols * 4;
        std::vector<Bytes> dims{cols};
        if (rows) dims.push_back(rows);
        w.tensors.push_back({std::move(name), rows ? 12u : 0u, 0, std::move(dims), 0, bytes});
        w.bytes += bytes;
    };
    tensor("token_embd.weight",1024,4096);
    tensor("output_norm.weight",1024);
    tensor("blk.0.attn_norm.weight",1024);
    tensor("blk.0.attn_q.weight",1024,1024);
    tensor("blk.0.attn_k.weight",1024,512);
    tensor("blk.0.attn_v.weight",1024,512);
    tensor("blk.0.attn_output.weight",1024,1024);
    tensor("blk.0.ffn_norm.weight",1024);
    tensor("blk.0.ffn_gate.weight",1024,4096);
    tensor("blk.0.ffn_up.weight",1024,4096);
    tensor("blk.0.ffn_down.weight",4096,1024);
    return w;
}

WeightIndex deepseek() {
    WeightIndex w{};
    w.model = {"deepseek41", 40, 5120, 384, 6};
    for (unsigned i = 0; i < 40; ++i)
        w.tensors.push_back({"blk." + std::to_string(i) + ".ffn_gate_exps.weight", 16, 0,
                             {5120, 2048, 384}, 0, 384 * 10 * MiB});
    w.tensors.push_back({"per_layer_token_embd.weight", 1, 0, {256, 500000000}, 0, 128 * GiB});
    w.bytes = 5 * GiB + 40 * 384 * 10 * MiB + 128 * GiB;
    return w;
}

void fits(const PlacementPlan& p) {
    REQUIRE(!p.shortfall);
    for (std::size_t i = 0; i < p.budget.gpu_ids.size(); ++i)
        REQUIRE(p.budget.gpu_weights[i] + p.budget.gpu_kv[i] + p.budget.gpu_scratch[i] <=
                p.budget.gpu_available[i]);
}

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value) setenv(key, value, 1); else unsetenv(key);
#endif
}

// Size-only indexes with the shipped file sizes (Gemma 4 26B A4B Q4_0 experts, Muse-Glimmer 30B Q4_K_XL).
WeightIndex qwen4(std::uint32_t expert_type = 12) {
    WeightIndex w{};
    w.model = {"qwen4exp", 41, 2048, 256, 8, 1};
    for (unsigned i = 0; i < 41; ++i)
        for (auto name : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
            w.tensors.push_back({"blk." + std::to_string(i) + "." + name, expert_type, 0, {2048, 512, 256}, 0, 166 * MiB});
    w.tensors.push_back({"token_embd.weight", 20, 0, {2048, 248320}, 0, 300 * MiB});
    w.tensors.push_back({"per_layer_token_embd.weight", 1, 0, {256, 24000000}, 0, 11 * GiB});
    w.tensors.push_back({"output.weight", 12, 0, {2048, 248320}, 0, 2300 * MiB});
    for (const auto& t : w.tensors) w.bytes += t.bytes;
    return w;
}
// Qwen3.8-Flash-Next with IQ3_S experts, 45 GiB of them.
WeightIndex flash_next() {
    WeightIndex w{};
    w.model = {"qwen4exp", 48, 2560, 512, 10};
    for (unsigned i = 0; i < 48; ++i)
        for (auto name : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
            w.tensors.push_back({"blk." + std::to_string(i) + "." + name, 21, 0, {2560, 640, 512}, 0, 320 * MiB});
    w.tensors.push_back({"token_embd.weight", 23, 0, {2560, 248320}, 0, 340 * MiB});
    w.tensors.push_back({"per_layer_token_embd.weight", 20, 0, {256, 200000000}, 0, 28 * GiB});
    w.tensors.push_back({"output.weight", 14, 0, {2560, 248320}, 0, 2600 * MiB});
    for (const auto& t : w.tensors) w.bytes += t.bytes;
    return w;
}
WeightIndex a4b_release() {
    WeightIndex w{};
    w.model = {"gemma4", 30, 2816, 128, 8};
    w.bytes = 14233222264ull;
    return w;
}

WeightIndex muse_release() {
    WeightIndex w{};
    w.model = {"muse-glimmer", 52, 6656};
    w.bytes = 15684000000ull;
    return w;
}

WeightIndex nemochonk() {
    WeightIndex w{};
    w.model = {"nemochonk", 40, 3072, 512, 10};
    w.bytes = 55 * GiB;
    return w;
}

// compat.md layout: RX 9070 XT is HIP 0, RX 9060 XT is HIP 1. `used` is VRAM held by other processes.
HardwareProfile compat_pair(bool display0, unsigned used0_mib, bool display1, unsigned used1_mib) {
    auto h = host(192, 16, 2, 16);
    enable_avx512(h.cpu);
    h.gpus = {gpu(0, true, display0), gpu(1, false, display1)};
    h.gpus[0].name = "AMD Radeon RX 9070 XT";
    h.gpus[1].name = "AMD Radeon RX 9060 XT";
    if (used0_mib) h.gpus[0].vram_free = 16 * GiB - Bytes(used0_mib) * MiB;
    if (used1_mib) h.gpus[1].vram_free = 16 * GiB - Bytes(used1_mib) * MiB;
    return h;
}

bool fell_back_to(const PlacementPlan& p, int gpu) {
    return p.runnable && p.budget.gpu_ids == std::vector<int>{gpu} && !p.rationale.empty() &&
           p.rationale.front().find("fell back to single GPU " + std::to_string(gpu)) != std::string::npos;
}

bool mentions_fallback(const PlacementPlan& p) {
    return std::any_of(p.rationale.begin(), p.rationale.end(),
                       [](const auto& s) { return s.find("fell back") != std::string::npos; });
}
}

// Other programs have VRAM that HIP and the DXGI budget call free.
void test_other_programs() {
    UserRequest u;
    u.context = 8192;
    u.primary = 0, u.secondary = -1;
    auto h = host(64, 8, 1, 8);
    h.gpus = {gpu(0, true, false)};
    h.gpus[0].wddm_budget = 15800 * MiB, h.gpus[0].wddm_usage = 0, h.gpus[0].vram_free = 16150 * MiB;
    const auto alone = make_plan(h, nullptr, a4b_release(), u);
    const auto& all = std::get<GemmaMoePlan>(alone.backend);
    REQUIRE(alone.runnable && !all.hybrid && !all.cache && !all.expert_host_bytes);
    h.gpus[0].vram_others_known = true;
    REQUIRE(!std::get<GemmaMoePlan>(make_plan(h, nullptr, a4b_release(), u).backend).hybrid);
    REQUIRE(unused_vram(h.gpus[0]) == 16150 * MiB);

    h.gpus[0].vram_others = 2 * GiB;
    REQUIRE(unused_vram(h.gpus[0]) == 14 * GiB);
    // What is left has 5% for Windows. Engines that go by the free VRAM of HIP get a larger reserve.
    REQUIRE(gpu_budget(h.gpus[0], 256 * MiB) == 14 * GiB - 16 * GiB / 20);
    const auto shared = make_plan(h, nullptr, a4b_release(), u);
    const auto& some = std::get<GemmaMoePlan>(shared.backend);
    REQUIRE(shared.runnable && some.hybrid && some.cache && some.resident_experts > 3000 && some.resident_experts < 3700);
    REQUIRE(shared.budget.gpu_reserve[0] == 2 * GiB && shared.budget.host_pinned > some.expert_host_bytes);
    // An engine that measures again must not leave them their VRAM twice, or it refuses what was planned.
    for (const Bytes others : {Bytes(0), 1 * GiB, 5 * GiB}) {
        auto g = h.gpus[0];
        g.vram_others = others;
        const auto planned = gpu_budget(g, 768 * MiB), again = planned_budget(g, 768 * MiB + others);
        REQUIRE(again >= planned && again <= planned + 64 * MiB);
    }
    REQUIRE(some.expert_host_bytes > (some.total_experts - some.resident_experts) * (3 * MiB));
    // Copies in RAM are up to three times what is missing in VRAM, as long as a quarter of the RAM stays free, but never too few.
    const auto host_bytes = [&](Bytes available) {
        auto g = h;
        g.gpus[0].vram_others = 5 * GiB, g.total_ram = 32 * GiB, g.available_ram = available;
        const auto p = make_plan(g, nullptr, a4b_release(), u);
        REQUIRE(p.runnable && std::get<GemmaMoePlan>(p.backend).cache);
        return std::get<GemmaMoePlan>(p.backend).expert_host_bytes;
    };
    const Bytes every = some.total_experts * 3345408;
    REQUIRE(host_bytes(24 * GiB) <= every && host_bytes(24 * GiB) > 11 * GiB && host_bytes(18 * GiB) < 10 * GiB && host_bytes(18 * GiB) > 9 * GiB);
    REQUIRE(host_bytes(14 * GiB) <= 6 * GiB && host_bytes(12 * GiB) > 4 * GiB && host_bytes(12 * GiB) == host_bytes(11 * GiB));

    // Too little RAM to pin: the cold experts run on the CPU.
    auto small = h;
    small.gpus[0].wddm_shared_known = true;
    small.gpus[0].wddm_shared_budget = 2 * GiB;
    const auto on_cpu = make_plan(small, nullptr, a4b_release(), u);
    REQUIRE(on_cpu.runnable && !std::get<GemmaMoePlan>(on_cpu.backend).cache);

    // A model that does not fit beside them is still loaded, with a warning.
    h.gpus[0].vram_others = 14 * GiB;
    const auto crowded = make_plan(h, nullptr, a4b_release(), u);
    REQUIRE(crowded.runnable && !std::get<GemmaMoePlan>(crowded.backend).hybrid);
    REQUIRE(crowded.rationale.front().find("Other programs use up to 14336 MiB") != std::string::npos);
    std::cout << "planner: VRAM of other programs is left to them\n";
}

int main() try {
    test_other_programs();
    UserRequest u;
    u.context = 8192;
    auto display = host(32, 16, 1, 16);
    enable_avx512(display.cpu);
    display.gpus = {gpu(7, true, true)};
    auto other = gpu(6, false, false);
    other.arch = "gfx1100";
    display.gpus.push_back(other);
    auto p = make_plan(display, nullptr, gemma(), u);
    REQUIRE(p.budget.gpu_ids == std::vector<int>{7});
    // Live DXGI budget/usage already cover the desktop: 1 GiB compositing headroom, not the 3 GiB floor.
    REQUIRE(p.budget.gpu_available[0] == (15500 - 1024 - 256) * MiB);
    REQUIRE(p.shortfall == p.budget.gpu_weights[0] + p.budget.gpu_kv[0] +
            p.budget.gpu_scratch[0] - p.budget.gpu_available[0]);
    REQUIRE(!p.runnable && p.host_weights == 0);
    REQUIRE(std::any_of(p.rationale.begin(), p.rationale.end(), [](const auto& s) {
        return s.find("26B A4B") != std::string::npos && s.find("TP2") != std::string::npos;
    }));
    auto a4b = gemma();
    a4b.model = {"gemma4", 30, 2816, 128, 8};
    REQUIRE(make_plan(display, nullptr, a4b, u).family == "gemma4-26b-a4b");
    auto with_draft = u;
    with_draft.draft_path = "mtp.gguf";
    with_draft.draft_bytes = 128 * MiB;
    const auto target_only = make_plan(display, nullptr, a4b, u);
    const auto draft_plan = make_plan(display, nullptr, a4b, with_draft);
    REQUIRE(std::get<GemmaMoePlan>(draft_plan.backend).vram_budget + 160 * MiB ==
            std::get<GemmaMoePlan>(target_only.backend).vram_budget);
    REQUIRE(draft_plan.budget.gpu_scratch[0] == target_only.budget.gpu_scratch[0] + 32 * MiB);
    p = make_plan(display, nullptr, deepseek(), u);
    fits(p);
    auto ds = std::get<DeepSeekPlan>(p.backend);
    REQUIRE(ds.gpu_ids == std::vector<int>{7} && ds.reserve_mb[0] == 1536 && ds.ram_tier_bytes == 0);
    REQUIRE(p.needs.dense == 5 * GiB && p.needs.mapped == 128 * GiB);
    REQUIRE(p.cpu.isa == CpuIsa::Avx512 && p.cpu.threads == 12 && p.runnable);
    p = make_plan(display, nullptr, flash_next(), u);
    fits(p);
    REQUIRE(p.runnable && p.budget.host_mapped == 28 * GiB && p.budget.host_weights <= 28 * GiB);
    std::cout << "9070 XT display / 32 GB / AVX-512: single Gemma shortfall, DeepSeek mmap, QFN partly in its file\n";

    auto hybrid = host(64, 20, 1, 8);
    hybrid.cpu.avx_vnni = true;
    hybrid.gpus = {gpu(2, true, false)};
    p = make_plan(hybrid, nullptr, deepseek(), u);
    fits(p);
    ds = std::get<DeepSeekPlan>(p.backend);
    REQUIRE(ds.reserve_mb == std::vector<std::size_t>{1536} && ds.ram_tier_bytes > 0 &&
            ds.ram_tier_bytes <= 8 * GiB && !ds.ram_tier_lock);
    auto capped = u;
    capped.host_limit = 2 * GiB;
    REQUIRE(std::get<DeepSeekPlan>(make_plan(hybrid, nullptr, deepseek(), capped).backend).ram_tier_bytes == 2 * GiB);
    auto constrained = hybrid;
    constrained.available_commit = 36 * GiB;
    REQUIRE(std::get<DeepSeekPlan>(make_plan(constrained, nullptr, deepseek(), u).backend).ram_tier_bytes == GiB);
    constrained.available_commit = hybrid.available_commit;
    constrained.gpus[0].wddm_shared_known = true;
    constrained.gpus[0].wddm_shared_budget = 4 * GiB;
    constrained.gpus[0].wddm_shared_usage = 2 * GiB;
    REQUIRE(std::get<DeepSeekPlan>(make_plan(constrained, nullptr, deepseek(), u).backend).ram_tier_bytes == 0);
    REQUIRE(p.cpu.isa == CpuIsa::AvxVnni && p.cpu.threads == 8);
    REQUIRE(p.cpu.cpu_set == std::vector<std::uint32_t>{0, 1, 2, 3, 4, 5, 6, 7});
    REQUIRE(!make_plan(hybrid, nullptr, gemma(), u).runnable);
    p = make_plan(hybrid, nullptr, flash_next(), u);
    fits(p);
    REQUIRE(p.cpu.isa == CpuIsa::AvxVnni && p.cpu.threads == 8);
    std::cout << "9070 XT headless / 64 GB / 270K Plus: AVX-VNNI, 8 P-cores, bounded pageable RAM tier\n";

    auto small = host(32, 12, 1, 12);
    small.gpus = {gpu(0, false, false)};
    p = make_plan(small, nullptr, deepseek(), u);
    fits(p);
    REQUIRE(p.cpu.isa == CpuIsa::Avx2 && p.runnable);
    REQUIRE(!make_plan(small, nullptr, gemma(), u).runnable);
    auto single_ccd = host(32, 8, 1, 8);
    single_ccd.threads = single_ccd.topo.logical = 16;
    single_ccd.gpus = small.gpus;
    REQUIRE(make_plan(single_ccd, nullptr, deepseek(), u).cpu.threads == 12);
    const auto qwen = [&](const HardwareProfile& pc) {
        p = make_plan(pc, nullptr, flash_next(), u);
        fits(p);
        return std::get<Qwen4ExpPlan>(p.backend);
    };
    const auto tight = qwen(small);
#ifdef _WIN32
    // Without a WDDM figure, Windows lets the GPU map half of the RAM: the rest of the experts go to ordinary RAM.
    REQUIRE(p.runnable && tight.gpu == 0 && tight.prefill_chunk == 4096 && tight.host_pinned_bytes <= 15 * GiB);
    REQUIRE(tight.host_pinned_bytes < tight.host_arena_bytes && p.budget.host_weights <= small.available_ram - p.budget.host_reserve);
#else
    // Linux pins up to 15/16 of the RAM, so the free RAM less the reserve is the limit and nothing is left for ordinary RAM.
    REQUIRE(p.runnable && tight.gpu == 0 && tight.prefill_chunk == 4096 && tight.host_pinned_bytes > 15 * GiB);
    REQUIRE(tight.host_pinned_bytes == tight.host_arena_bytes && p.budget.host_weights <= small.available_ram - p.budget.host_reserve);
#endif
    u.gpu_limit = 6 * GiB;
    REQUIRE(qwen(small).expert_cache_bytes < tight.expert_cache_bytes);
    u.gpu_limit.reset();
    auto large = host(192, 16, 2, 16);
    large.gpus = {gpu(1, true, false)};
    u.max_batch = 2048;
    const auto resident = qwen(large);
    REQUIRE(p.runnable && resident.gpu == 1 && resident.prefill_chunk == 2048 && p.cpu.threads == 8);
    REQUIRE(resident.host_pinned_bytes == 45 * GiB && resident.host_arena_bytes == 45 * GiB && resident.expert_cache_bytes >= 9 * GiB);
    u.host_limit = 64 * GiB;
    const auto partial = qwen(large);
#ifdef _WIN32
    REQUIRE(partial.host_pinned_bytes < resident.host_pinned_bytes && partial.host_arena_bytes > partial.host_pinned_bytes);
    REQUIRE(partial.host_arena_bytes + partial.expert_cache_bytes >= 45 * GiB);
    // Windows allows more than half of the RAM: then the pinned memory takes it.
    large.gpus[0].wddm_shared_known = true;
    large.gpus[0].wddm_shared_budget = 152 * GiB;
    REQUIRE(qwen(large).host_pinned_bytes >= partial.host_pinned_bytes + 10 * GiB);
#else
    // Linux maps 15/16 of the RAM: 64 GB pin all 45 GiB of experts.
    REQUIRE(partial.host_pinned_bytes == resident.host_pinned_bytes && partial.host_arena_bytes == partial.host_pinned_bytes);
#endif
    u.host_limit.reset();
    u.max_batch = 0;
    std::cout << "9060 XT / 32 GB / AVX2: QFN experts spread over VRAM, pinned and ordinary RAM\n";

    auto dual = host(192, 16, 2, 16);
    enable_avx512(dual.cpu);
    dual.gpus = {gpu(0, false, true), gpu(1, true, false)};
    CalibrationProfile cal;
    cal.gpu = {{dual.gpus[0].pci_bus, 0, 0, 320}, {dual.gpus[1].pci_bus, 0, 0, 640}};
    p = make_plan(dual, &cal, gemma(), u);
    fits(p);
    const auto g = std::get<GemmaPlan>(p.backend);
    REQUIRE(g.mode == GemmaPlan::Tp2 && g.dev_small == 0 && g.dev_large == 1);
    REQUIRE(g.ff0_blocks == 27 && g.vocab0 == 76800 && g.swa_kv0 == 5 && g.glb_kv0 == 1);
    REQUIRE(g.max_batch == 2048);
    u.images = true;
    REQUIRE(std::get<GemmaPlan>(make_plan(dual, &cal, gemma(), u).backend).max_batch == 1024);
    u.images = false;
    REQUIRE(std::get<MusePlan>(make_plan(dual, &cal, muse_release(), u).backend).max_batch == 1024);
    // Both step down where too little VRAM is left.
    for (const auto& index : {gemma(), muse_release()}) {
        auto less = u;
        less.context = 32768;
        unsigned last = 4096;
        bool smaller = false;
        for (Bytes limit = 16 * GiB; limit >= 8 * GiB; limit -= 32 * MiB) {
            less.gpu_limit = limit;
            const auto at = make_plan(dual, &cal, index, less);
            const auto* m = std::get_if<MusePlan>(&at.backend);
            const unsigned batch = m ? m->max_batch : std::get<GemmaPlan>(at.backend).max_batch;
            REQUIRE(batch <= last);
            if (at.runnable) fits(at), smaller |= batch < last && last != 4096;
            last = batch;
        }
        REQUIRE(smaller);
    }
    u.fitq = true;
    const auto fitq = std::get<GemmaPlan>(make_plan(dual, &cal, gemma(), u).backend);
    REQUIRE(fitq.max_batch == 1024 && fitq.ff0_blocks == 42 && fitq.vocab0 == 131072 && fitq.swa_kv0 == 8 && fitq.glb_kv0 == 2);
    u.fitq = false;
    p = make_plan(dual, &cal, deepseek(), u);
    fits(p);
    ds = std::get<DeepSeekPlan>(p.backend);
    REQUIRE(ds.gpu_ids == std::vector<int>{1, 0} && ds.reserve_mb == std::vector<std::size_t>{1536, 3072});
    REQUIRE(ds.lane_chain && ds.dual_mode == 1 && ds.ram_tier_bytes > 0 && p.cpu.threads == 14);
    REQUIRE(p.cpu.cpu_set[0] == 0 && p.cpu.cpu_set[1] == 8);
    u.dwm_bytes[0] = 4000 * MiB;
    ds = std::get<DeepSeekPlan>(make_plan(dual, &cal, deepseek(), u).backend);
    REQUIRE(ds.reserve_mb[1] == 4512);
    u.dwm_bytes.clear();
    cal.gpu[0].gemv_q4k_gbs = 500;
    const auto general = std::get<GemmaPlan>(make_plan(dual, &cal, gemma(), u).backend);
    REQUIRE(general.ff0_blocks == 35 && general.vocab0 == 101120 &&
            general.swa_kv0 == 7 && general.glb_kv0 == 2);
    dual.gpus[0].name = "AMD Radeon RX 9060 XT";
    dual.gpus[1].name = "AMD Radeon RX 9070 XT";
    const auto tuned_pair = std::get<GemmaPlan>(make_plan(dual, &cal, gemma(), u).backend);
    REQUIRE(tuned_pair.ff0_blocks == 27 && tuned_pair.vocab0 == 76800 &&
            tuned_pair.swa_kv0 == 5 && tuned_pair.glb_kv0 == 1);
    std::swap(cal.gpu[0].gemv_q4k_gbs, cal.gpu[1].gemv_q4k_gbs);
    p = make_plan(dual, &cal, deepseek(), u);
    REQUIRE(std::get<DeepSeekPlan>(p.backend).gpu_ids == std::vector<int>{0, 1});
    std::swap(cal.gpu[0].gemv_q4k_gbs, cal.gpu[1].gemv_q4k_gbs);
    CpuRate peak{CpuIsa::Avx2, 14}, near{CpuIsa::Avx2, 10}, slow{CpuIsa::Avx512, 12};
    peak.expert_gbs[1] = 100; near.expert_gbs[1] = 96; slow.expert_gbs[1] = 80;
    cal.cpu = {peak, near, slow};
    p = make_plan(dual, &cal, deepseek(), u);
    REQUIRE(p.cpu.isa == CpuIsa::Avx2 && p.cpu.threads == 14);
    u.threads = 12;
    u.primary = 0;
    u.secondary = 1;
    u.max_batch = 1024;
    u.placement = Placement::Frozen;
    p = make_plan(dual, &cal, deepseek(), u);
    ds = std::get<DeepSeekPlan>(p.backend);
    REQUIRE(p.cpu.threads == 12 && ds.prefill_capacity == 1024);
    REQUIRE(ds.gpu_ids == std::vector<int>{0, 1} && !ds.vram_dynamic);
    u.threads.reset();
    u.primary.reset();
    u.secondary.reset();
    u.max_batch = 0;
    u.placement.reset();
    REQUIRE(recommended_gpu_order(dual, &cal) == std::vector<int>{1, 0});
    u.secondary = 1;
    auto gp = std::get<GemmaPlan>(make_plan(dual, &cal, gemma(), u).backend);
    REQUIRE(gp.dev_large == 0 && gp.dev_small == 1);
    REQUIRE(std::get<DeepSeekPlan>(make_plan(dual, &cal, deepseek(), u).backend).gpu_ids ==
            std::vector<int>{0, 1});
    WeightIndex muse, nemo;
    muse.model = {"muse-glimmer", 52, 6656};
    muse.bytes = 17 * GiB;
    nemo.model = {"nemochonk", 40, 3072, 512, 10};
    nemo.bytes = 55 * GiB;
    const auto mp = std::get<MusePlan>(make_plan(dual, &cal, muse, u).backend);
    REQUIRE(mp.dev_large == 0 && mp.dev_small == 1);
    REQUIRE(std::get<NemoChonkPlan>(make_plan(dual, &cal, nemo, u).backend).gpu_ids ==
            std::vector<int>{0, 1});
    u.secondary = -1;
    u.primary = 0;
    REQUIRE(std::get<GemmaPlan>(make_plan(dual, &cal, gemma(), u).backend).dev_large == 0);
    REQUIRE(std::get<GemmaMoePlan>(make_plan(dual, &cal, a4b, u).backend).gpu == 0);
    REQUIRE(std::get<Qwen4ExpPlan>(make_plan(dual, &cal, flash_next(), u).backend).gpu == 0);
    u.primary.reset();
    u.secondary.reset();
    {
        auto rates = cal;
        rates.gpu[0].gemv_q4k_gbs = 374;
        rates.gpu[1].gemv_q4k_gbs = 626;
        auto sweep = u;
        sweep.model_hash = "0123456789abcdef";
        const auto generic = generic_dense();
        const auto ratio = [&] {
            const auto split = std::get<MusePlan>(make_plan(dual, &rates, muse, sweep).backend);
            REQUIRE(split.tp2 && split.dev_small == 0 && split.dev_large == 1);
            const auto dense = std::get<GenericDensePlan>(make_plan(dual, &rates, generic, sweep).backend);
            REQUIRE(dense.tp2 && dense.dev_small == 0 && dense.dev_large == 1 && dense.host_embd);
            REQUIRE(dense.ratio_small == split.ratio_small);
            return split.ratio_small;
        };
        REQUIRE(ratio() == 1.0 / 3.0);
        const ModelSplitRecord verified[]{ {sweep.model_hash, dual.gpus[0].pci_bus, dual.gpus[1].pci_bus, 0.35} };
        sweep.verified_splits = verified;
        REQUIRE(ratio() == 0.35);
        sweep.model_hash = "1111111111111111";
        REQUIRE(ratio() == 1.0 / 3.0);
        sweep.model_hash = verified[0].model_hash;
        sweep.muse_ratio_small = 0.374;
        REQUIRE(ratio() == 0.374);
    }
    p = make_plan(dual, &cal, flash_next(), u);
    fits(p);
    REQUIRE(std::get<Qwen4ExpPlan>(p.backend).gpu == 1 && p.runnable);
    std::cout << "9070 + 9060 XT / 192 GB / 2 CCD: tuned TP2, 14T / 1536+3072, measured rank ordering, QFN on one GPU\n";

    // Automatic single-GPU fallback (compat.md missed_single cases 9, 14, 15, 16).
    {
        UserRequest r;
        r.context = 4096;
        // Case 9: display 9070 XT + 9060 XT with 14 GiB used by another app -> DeepSeek on GPU 0.
        const auto c9 = compat_pair(true, 0, false, 14336);
        p = make_plan(c9, nullptr, deepseek(), r);
        REQUIRE(fell_back_to(p, 0));
        fits(p);
        REQUIRE(std::get<DeepSeekPlan>(p.backend).gpu_ids == std::vector<int>{0} &&
                std::get<DeepSeekPlan>(p.backend).dual_mode == 0);
        // Case 14: headless 9070 XT + 14 GiB used 9060 XT -> Muse and DeepSeek on GPU 0.
        const auto c14 = compat_pair(false, 0, false, 14336);
        p = make_plan(c14, nullptr, muse_release(), r);
        REQUIRE(fell_back_to(p, 0));
        fits(p);
        REQUIRE(!std::get<MusePlan>(p.backend).tp2 && std::get<MusePlan>(p.backend).dev_large == 0);
        p = make_plan(c14, nullptr, deepseek(), r);
        REQUIRE(fell_back_to(p, 0));
        fits(p);
        // Case 15: 14 GiB used 9070 XT + display 9060 XT -> G26 / QFN / DeepSeek / NemoChonk on GPU 1.
        const auto c15 = compat_pair(false, 14336, true, 0);
        p = make_plan(c15, nullptr, a4b_release(), r);
        REQUIRE(fell_back_to(p, 1) && std::get<GemmaMoePlan>(p.backend).gpu == 1);
        fits(p);
        p = make_plan(c15, nullptr, flash_next(), r);
        REQUIRE(fell_back_to(p, 1) && std::get<Qwen4ExpPlan>(p.backend).gpu == 1);
        fits(p);
        p = make_plan(c15, nullptr, deepseek(), r);
        REQUIRE(fell_back_to(p, 1) && std::get<DeepSeekPlan>(p.backend).gpu_ids == std::vector<int>{1});
        fits(p);
        p = make_plan(c15, nullptr, nemochonk(), r);
        REQUIRE(fell_back_to(p, 1) && std::get<NemoChonkPlan>(p.backend).gpu_ids == std::vector<int>{1});
        fits(p);
        // Case 16: headless 9070 XT + display 9060 XT with 10 GiB used -> Muse TP2 small rank misses, GPU 0.
        const auto c16 = compat_pair(false, 0, true, 10240);
        auto tp2 = r;
        tp2.secondary = 1;
        REQUIRE(!make_plan(c16, nullptr, muse_release(), tp2).runnable);
        p = make_plan(c16, nullptr, muse_release(), r);
        REQUIRE(fell_back_to(p, 0) && !std::get<MusePlan>(p.backend).tp2);
        fits(p);
        // A plan that fits as selected keeps its layout and gets no fallback note.
        p = make_plan(compat_pair(false, 0, true, 0), nullptr, muse_release(), r);
        REQUIRE(p.runnable && std::get<MusePlan>(p.backend).tp2 && !mentions_fallback(p));

        // Explicit choices are never overridden.
        auto forced = r;
        forced.primary = 0;
        p = make_plan(c15, nullptr, deepseek(), forced);
        REQUIRE(!p.runnable && p.budget.gpu_ids.front() == 0 && !mentions_fallback(p));
        forced = r;
        forced.secondary = -1;
        p = make_plan(c15, nullptr, nemochonk(), forced);
        REQUIRE(!p.runnable && p.budget.gpu_ids == std::vector<int>{0} && !mentions_fallback(p));
        forced = r;
        forced.secondary = 1;
        p = make_plan(c14, nullptr, muse_release(), forced);
        REQUIRE(!p.runnable && std::get<MusePlan>(p.backend).tp2 && !mentions_fallback(p));
        forced = r;
        forced.primary = 0;
        forced.secondary = 1;
        p = make_plan(c9, nullptr, deepseek(), forced);
        REQUIRE(!p.runnable && p.budget.gpu_ids == (std::vector<int>{0, 1}) && !mentions_fallback(p));
        // An explicit TP2 split ratio keeps Muse on two GPUs even when that does not fit.
        forced = r;
        forced.muse_ratio_small = 0.35;
        p = make_plan(c14, nullptr, muse_release(), forced);
        REQUIRE(!p.runnable && std::get<MusePlan>(p.backend).tp2 && !mentions_fallback(p));
        // Nothing fits anywhere: the original plan and its shortfall are returned unchanged.
        const auto busy = compat_pair(false, 14336, false, 14336);
        p = make_plan(busy, nullptr, deepseek(), r);
        REQUIRE(!p.runnable && p.shortfall > 0 && !mentions_fallback(p));
    }
    std::cout << "compat cases 9/14/15/16: automatic single-GPU fallback, explicit choices kept\n";

    // Single RX 9070 XT 16 GiB driving the monitor (WDDM budget 15600 MiB, usage 100 MiB).
    {
        auto desk = host(64, 16, 1, 16);
        enable_avx512(desk.cpu);
        desk.gpus = {gpu(0, true, true)};
        desk.gpus[0].name = "AMD Radeon RX 9070 XT";
        UserRequest r;
        r.context = 4096;
        p = make_plan(desk, nullptr, a4b_release(), r);
        fits(p);
        const auto moe = std::get<GemmaMoePlan>(p.backend);
        std::cout << "display 9070 XT: G26 A4B 4K resident " << moe.resident_experts << "/" << moe.total_experts
                  << ", host " << moe.expert_host_bytes / MiB << " MiB, budget "
                  << p.budget.gpu_available[0] / MiB << " MiB\n";
        REQUIRE(p.runnable && p.budget.gpu_available[0] == (15500 - 1024 - 256) * MiB);
        REQUIRE(moe.expert_host_bytes <= (3 * 256 + 409) * MiB);
        REQUIRE(std::any_of(p.rationale.begin(), p.rationale.end(), [](const auto& s) {
            return s.find("live DXGI") != std::string::npos && s.find("1024 MiB") != std::string::npos;
        }));
        auto with_mtp = r;
        with_mtp.draft_path = "mtp.gguf";
        with_mtp.draft_bytes = 226 * MiB;
        REQUIRE(make_plan(desk, nullptr, a4b_release(), with_mtp).runnable);
        p = make_plan(desk, nullptr, muse_release(), r);
        std::cout << "display 9070 XT: Muse 30B 4K runnable=" << p.runnable << " shortfall "
                  << (p.shortfall + MiB - 1) / MiB << " MiB, batch " << std::get<MusePlan>(p.backend).max_batch << "\n";
        // 15500 MiB net leaves Muse ~190 MiB short with the 1 GiB headroom; a 768 MiB override fits it.
        set_env("MOFU_DISPLAY_RESERVE_MIB", "768");
        p = make_plan(desk, nullptr, muse_release(), r);
        fits(p);
        REQUIRE(p.runnable && !std::get<MusePlan>(p.backend).tp2);
        set_env("MOFU_DISPLAY_RESERVE_MIB", nullptr);
        // A typical 9070 XT desktop budget (DXGI 15800 MiB, 64 MiB used) fits Muse at 4K.
        auto roomy = desk;
        roomy.gpus[0].wddm_budget = 15800 * MiB;
        roomy.gpus[0].wddm_usage = 64 * MiB;
        roomy.gpus[0].vram_free = 16150 * MiB;
        p = make_plan(roomy, nullptr, muse_release(), r);
        fits(p);
        REQUIRE(p.runnable && !std::get<MusePlan>(p.backend).tp2);

        // DXGI unavailable: keep the conservative 3 GiB floor.
        auto blind = desk;
        blind.gpus[0].wddm_known = false;
        blind.gpus[0].wddm_budget = 0;
        p = make_plan(blind, nullptr, a4b_release(), r);
        REQUIRE(p.budget.gpu_available[0] == (15700 - 3072 - 256) * MiB);
        REQUIRE(std::any_of(p.rationale.begin(), p.rationale.end(), [](const auto& s) {
            return s.find("3 GiB display reserve floor") != std::string::npos;
        }));
        // Measured DWM above the floor: DWM + 512 MiB.
        auto dwm = r;
        dwm.dwm_bytes[0] = 1500 * MiB;
        REQUIRE(make_plan(desk, nullptr, a4b_release(), dwm).budget.gpu_available[0] == (15500 - 2012 - 256) * MiB);
        // MOFU_DISPLAY_RESERVE_MIB overrides the policy, clamped to 256..8192 MiB.
        set_env("MOFU_DISPLAY_RESERVE_MIB", "2048");
        REQUIRE(make_plan(desk, nullptr, a4b_release(), r).budget.gpu_available[0] == (15500 - 2048 - 256) * MiB);
        REQUIRE(make_plan(blind, nullptr, a4b_release(), r).budget.gpu_available[0] == (15700 - 2048 - 256) * MiB);
        set_env("MOFU_DISPLAY_RESERVE_MIB", "16");
        REQUIRE(make_plan(desk, nullptr, a4b_release(), r).budget.gpu_available[0] == (15500 - 256 - 256) * MiB);
        set_env("MOFU_DISPLAY_RESERVE_MIB", "99999");
        REQUIRE(make_plan(desk, nullptr, a4b_release(), r).budget.gpu_available[0] == (15500 - 8192 - 256) * MiB);
        set_env("MOFU_DISPLAY_RESERVE_MIB", "lots");
        REQUIRE(make_plan(desk, nullptr, a4b_release(), r).budget.gpu_available[0] == (15500 - 1024 - 256) * MiB);
        set_env("MOFU_DISPLAY_RESERVE_MIB", nullptr);
        // Headless GPUs never take a display reserve.
        auto headless = desk;
        headless.gpus[0].drives_display = false;
        REQUIRE(make_plan(headless, nullptr, a4b_release(), r).budget.gpu_available[0] == (15500 - 256) * MiB);
    }

    // 256K context: accepted, and KV byte math stays 64-bit.
    {
        UserRequest r;
        r.context = 262144;
        auto big = host(192, 16, 2, 16);
        enable_avx512(big.cpu);
        big.gpus = {gpu(0, true, false)};
        p = make_plan(big, nullptr, a4b_release(), r);
        REQUIRE(std::get<GemmaMoePlan>(p.backend).max_ctx == 262144 && p.budget.gpu_kv[0] > 0);
        r.context = 65536;
        const auto kv64 = make_plan(big, nullptr, a4b_release(), r).budget.gpu_kv[0];
        r.context = 262144;
        REQUIRE(p.budget.gpu_kv[0] > kv64);
        p = make_plan(big, nullptr, muse_release(), r);
        REQUIRE(p.budget.gpu_kv[0] == (Bytes(39) * (2048 + std::get<MusePlan>(p.backend).max_batch) +
                                      Bytes(13) * 262144) * 544);
        p = make_plan(big, nullptr, nemochonk(), r);
        REQUIRE(p.budget.gpu_kv[0] == Bytes(6400) * 262144 && std::get<NemoChonkPlan>(p.backend).max_ctx == 262144);
        p = make_plan(big, nullptr, flash_next(), r);
        REQUIRE(std::get<Qwen4ExpPlan>(p.backend).context == 262144 && p.budget.gpu_kv[0] == p.needs.kv_per_token * 262144);
        p = make_plan(big, nullptr, deepseek(), r);
        REQUIRE(std::get<DeepSeekPlan>(p.backend).max_context == 262144 &&
                p.budget.gpu_kv[0] == p.needs.kv_per_token * 262144);
        p = make_plan(big, nullptr, generic_dense(), r);
        REQUIRE(std::get<GenericDensePlan>(p.backend).max_ctx == 262144 &&
                p.budget.gpu_kv[0] == p.needs.kv_per_token * 262144);
        p = make_plan(big, nullptr, gemma(), r);
        REQUIRE(std::get<GemmaPlan>(p.backend).max_ctx == 262144 && !p.runnable && p.shortfall > 0);
        r.context = 262145;
        bool rejected = false;
        try { make_plan(big, nullptr, a4b_release(), r); } catch (const std::invalid_argument&) { rejected = true; }
        REQUIRE(rejected);
    }

    // 512K and 1M: only for the audited backends, as far as the GGUF goes, with 64-bit byte math.
    {
        auto big = host(192, 16, 2, 16);
        enable_avx512(big.cpu);
        big.gpus = {gpu(0, true, false)};
        const auto with_context = [](WeightIndex w, std::uint64_t n) {
            w.metadata[w.model.architecture + ".context_length"] = n;
            return w;
        };
        const auto rejection = [&](const WeightIndex& w, unsigned n) -> std::string {
            UserRequest r;
            r.context = n;
            try { make_plan(big, nullptr, w, r); } catch (const std::invalid_argument& e) { return e.what(); }
            return {};
        };
        for (const auto& w : {qwen4(), muse_release(), nemochonk()}) {
            REQUIRE(max_context(w) == 262144 && max_context(with_context(w, 262144)) == 262144); // Unknown is not 1M.
            REQUIRE(max_context(with_context(w, 524288)) == 524288 && max_context(with_context(w, 1ull << 40)) == 1048576);
            REQUIRE(!rejection(w, 262145).empty() && !rejection(with_context(w, 524288), 524289).empty());
            REQUIRE(rejection(with_context(w, 1048576), 1048576).empty() && !rejection(with_context(w, 1048576), 1048577).empty());
        }
        // 256K models and backends that were not checked beyond that.
        for (const auto& w : {gemma(), a4b_release(), flash_next(), deepseek(), generic_dense()}) {
            REQUIRE(max_context(with_context(w, 262144)) == 262144);
            const auto text = rejection(with_context(w, 262144), 262145);
            REQUIRE(text.find("--ctx 262145 is too long") == 0 && text.find("supports up to 262144 tokens") != std::string::npos);
        }
        REQUIRE(max_context(with_context(deepseek(), 1048576)) == 262144 && max_context(with_context(gemma(), 1048576)) == 262144);

        UserRequest r;
        for (const unsigned n : {524288u, 1048576u}) {
            r.context = n;
            p = make_plan(big, nullptr, with_context(muse_release(), 1048576), r);
            REQUIRE(p.budget.gpu_kv[0] == (Bytes(39) * (2048 + std::get<MusePlan>(p.backend).max_batch) + Bytes(13) * n) * 544);
            p = make_plan(big, nullptr, with_context(nemochonk(), 1048576), r);
            REQUIRE(p.budget.gpu_kv[0] == Bytes(6400) * n && std::get<NemoChonkPlan>(p.backend).max_ctx == n);
            // Q8_0 keys and values: 10 layers and the draft layer, two heads of 272 + 272 bytes and 128 of pooled index keys.
            p = make_plan(big, nullptr, with_context(qwen4(), 1048576), r);
            REQUIRE(std::get<Qwen4ExpPlan>(p.backend).kv_q8 && std::get<Qwen4ExpPlan>(p.backend).context == n);
            REQUIRE(p.needs.kv_per_token == 11 * (2 * 2 * 272 + 128) && p.budget.gpu_kv[0] == p.needs.kv_per_token * n);
        }
        // The Muse drafter lives on the large GPU. At 512K the small one takes over weights to make room for it.
        auto two = big;
        two.gpus = {gpu(0, true, false), gpu(1, false, false)};
        two.gpus[0].arch = "gfx1201", two.gpus[1].arch = "gfx1200";
        const auto share = [&](unsigned n, bool draft) {
            UserRequest q;
            q.context = n;
            if (draft) q.draft_path = "drafter.gguf", q.draft_bytes = 1883987232;
            const auto plan = make_plan(two, nullptr, with_context(muse_release(), 1048576), q);
            REQUIRE(plan.runnable);
            return std::get<MusePlan>(plan.backend).ratio_small;
        };
        REQUIRE(share(262144, true) == share(262144, false) && share(524288, false) == share(262144, false));
        REQUIRE(share(524288, true) > share(524288, false) && share(524288, true) <= 0.45);

        r.context = 262144; // FP16 up to here.
        p = make_plan(big, nullptr, with_context(qwen4(), 1048576), r);
        REQUIRE(!std::get<Qwen4ExpPlan>(p.backend).kv_q8 && p.needs.kv_per_token == 11 * (2 * 2 * 512 + 128));
        set_env("MOFU_QWEN4_KV_Q8", "1");
        REQUIRE(std::get<Qwen4ExpPlan>(make_plan(big, nullptr, qwen4(), r).backend).kv_q8);
        set_env("MOFU_QWEN4_KV_Q8", nullptr);
    }

    // Gemma 26B reads prompts in batches of 2048 as long as that leaves every expert in VRAM.
    {
        auto one = host(64, 8, 2, 8);
        one.gpus = {gpu(0, true, false)};
        const auto batch = [&](UserRequest r) {
            const auto q = make_plan(one, nullptr, a4b_release(), r);
            return std::get<GemmaMoePlan>(q.backend);
        };
        UserRequest r;
        r.context = 32768;
        auto g = batch(r);
        REQUIRE(g.max_batch == 2048 && g.resident_experts == g.total_experts);
        for (unsigned n = 1024; n <= 262144; n *= 2) { // Never at the price of an expert.
            r.context = n;
            g = batch(r);
            auto less = r;
            less.max_batch = 1024;
            REQUIRE(g.resident_experts >= batch(less).resident_experts);
            REQUIRE(g.max_batch <= 1024 || g.resident_experts == g.total_experts);
        }
        r.context = 262144;
        REQUIRE(batch(r).max_batch <= 1024);
        r.context = 32768;
        r.max_batch = 512; // A given batch stays.
        REQUIRE(batch(r).max_batch == 512);
        r.max_batch = 0;
        r.images = true;
        REQUIRE(batch(r).max_batch <= 1024);
        r.images = false;
        one.gpus[0].vram_free = 13 * GiB; // Too little room for all experts.
        g = batch(r);
        REQUIRE(g.max_batch <= 1024 && g.resident_experts < g.total_experts);
    }
    std::cout << "single display 9070 XT: DXGI-aware 1 GiB display headroom; 256K context planning\n";

    // WDDM pinned memory budget on 32 GiB and 64 GiB Windows systems:
    // keep GPU-pinned host memory well below WDDM's ~50% non-local cap!
    {
        auto h64 = host(64, 16, 2, 16);
        h64.gpus = {gpu(0, true, false)};
        h64.gpus[0].wddm_shared_known = true;
        h64.gpus[0].wddm_shared_budget = 31 * GiB;
        h64.gpus[0].wddm_shared_usage = 1 * GiB;
        const Bytes pin64 = wddm_pin_budget(h64, h64.gpus[0]);
        REQUIRE(pin64 >= 12 * GiB && pin64 <= 18 * GiB);

        auto h32 = host(32, 8, 1, 8);
        h32.gpus = {gpu(0, true, false)};
        h32.gpus[0].wddm_shared_known = true;
        h32.gpus[0].wddm_shared_budget = 15 * GiB;
        h32.gpus[0].wddm_shared_usage = 1 * GiB;
        const Bytes pin32 = wddm_pin_budget(h32, h32.gpus[0]);
        REQUIRE(pin32 >= 4 * GiB && pin32 <= 8 * GiB);

        // NemoChonk pins copies of experts within that budget and what the RAM has left, and none on 32 GB.
        const auto nemo_pins = [](const HardwareProfile& h, UserRequest r = {}) {
            const auto plan = make_plan(h, nullptr, nemochonk(), r);
            const auto pins = std::get<NemoChonkPlan>(plan.backend).expert_pin_bytes;
            REQUIRE(plan.runnable && plan.budget.host_pinned == pins);
            REQUIRE(!pins || pins + plan.budget.host_reserve <= std::min(h.available_ram, h.available_commit));
            return pins;
        };
        REQUIRE(nemo_pins(h32) == 0);
        REQUIRE(nemo_pins(h64) > 8 * GiB && nemo_pins(h64) <= pin64);
        auto busy = h64;
        busy.available_ram = 10 * GiB;
        REQUIRE(nemo_pins(busy) <= 2 * GiB);
        busy = h64;
        busy.available_commit = 9 * GiB;
        REQUIRE(nemo_pins(busy) <= 1 * GiB);
        busy.available_commit = 6 * GiB;
        REQUIRE(nemo_pins(busy) == 0);
        busy = h64;
        busy.gpus[0].wddm_shared_usage = 30 * GiB;
        REQUIRE(nemo_pins(busy) == 0);
        auto h192 = host(192, 16, 2, 16);
        h192.gpus = {gpu(0, true, false)};
        h192.gpus[0].wddm_shared_known = true;
        h192.gpus[0].wddm_shared_budget = 96 * GiB;
        REQUIRE(nemo_pins(h192) == Bytes(42456) * MiB); // All of them.
        UserRequest limited;
        limited.host_limit = 32 * GiB;
        REQUIRE(nemo_pins(h192, limited) == 0);
        limited.host_limit = 64 * GiB;
        REQUIRE(nemo_pins(h192, limited) > 8 * GiB && nemo_pins(h192, limited) <= 18 * GiB);

        // Qwen4 35B keeps all experts pinned where that leaves room, and spreads them over all memories elsewhere.
        const auto d64 = make_plan(h64, nullptr, qwen4(), {});
        REQUIRE(d64.runnable);
        REQUIRE(d64.budget.host_pinned > 20 * GiB && d64.budget.host_pinned <= 26 * GiB);
        const auto inside = [](const PlacementPlan& plan, Bytes experts) { // Whether every expert has a place in memory.
            const auto& q = std::get<Qwen4ExpPlan>(plan.backend);
            return plan.runnable && q.host_pinned_bytes < experts && q.host_pinned_bytes <= q.host_arena_bytes &&
                   q.host_arena_bytes + q.expert_cache_bytes >= experts;
        };
        constexpr Bytes small = 41 * 3 * 166 * MiB, large = 48 * 3 * 320 * MiB;
        const auto d32 = make_plan(h32, nullptr, qwen4(), {});
        REQUIRE(inside(d32, small) && d32.budget.host_pinned <= 13 * GiB && d32.budget.host_weights <= 28 * GiB);
        REQUIRE(!make_plan(h64, nullptr, qwen4(10), {}).runnable); // No kernel for these experts.
        {   // A limit for pinned RAM moves experts to ordinary RAM, and drops none.
            UserRequest r;
            r.pin_limit = 4 * GiB;
            const auto p = make_plan(h64, nullptr, qwen4(), r);
            REQUIRE(inside(p, small) && std::get<Qwen4ExpPlan>(p.backend).host_pinned_bytes == 4 * GiB);
            REQUIRE(nemo_pins(h192, r) == 4 * GiB);
            r.pin_limit = 100 * GiB;
            REQUIRE(std::get<Qwen4ExpPlan>(make_plan(h64, nullptr, qwen4(), r).backend).host_pinned_bytes ==
                    std::get<Qwen4ExpPlan>(d64.backend).host_pinned_bytes);
        }
        // Files that the engines cannot read are refused by name, not after loading (#7).
        const auto refused = [&](WeightIndex w, std::uint32_t good, std::uint32_t bad, std::string name) {
            auto one = host(192, 16, 2, 170);
            one.gpus = {gpu(0, true, false)};
            w.tensors.push_back({"output_norm.weight", 0, 0, {4096}, 0, 16384});
            w.tensors.push_back({name, good, 0, {4096, 256}, 0, MiB});
            const auto said = [&](const PlacementPlan& p) {
                return std::ranges::any_of(p.rationale, [&](const std::string& s) { return s.find("cannot read the format of " + name) != s.npos; });
            };
            const bool before = said(make_plan(one, nullptr, w, {}));
            w.tensors.back().type = bad;
            const auto p = make_plan(one, nullptr, w, {});
            return !before && !p.runnable && p.shortfall && said(p);
        };
        REQUIRE(refused(nemochonk(), 30, 12, "output.weight") && refused(nemochonk(), 39, 12, "blk.3.ffn_up_exps.weight"));
        REQUIRE(refused(muse_release(), 12, 19, "blk.0.ffn_up.weight"));
        h64.gpus[0].wddm_shared_usage = 14 * GiB; // Another program holds shared memory.
        REQUIRE(inside(make_plan(h64, nullptr, qwen4(), {}), small));

        // A second GPU takes experts only on request, and only where the first one has too little room.
        auto h2 = host(192, 16, 2, 170);
        h2.gpus = {gpu(0, false, true), gpu(1, true, false)};
        const auto second = [&](const WeightIndex& w, std::optional<int> id) {
            UserRequest r;
            r.secondary = id;
            const auto plan = make_plan(h2, nullptr, w, r);
            REQUIRE(plan.runnable);
            const auto& q = std::get<Qwen4ExpPlan>(plan.backend);
            REQUIRE(q.gpu == 1 && (q.second_gpu < 0 || plan.budget.gpu_weights.size() == 2));
            return q.second_gpu;
        };
        REQUIRE(second(flash_next(), {}) == -1);
        REQUIRE(second(flash_next(), -1) == -1);
        REQUIRE(second(flash_next(), 0) == 0);

        auto h128 = host(128, 16, 2, 16);
        h128.gpus = {gpu(0, true, false)};
        h128.gpus[0].wddm_shared_known = true;
        h128.gpus[0].wddm_shared_budget = 63 * GiB;
        const auto d128 = make_plan(h128, nullptr, flash_next(), {});
        REQUIRE(d128.runnable && d128.budget.host_pinned > 45 * GiB);
        h64.gpus[0].wddm_shared_usage = 1 * GiB;
        const auto f64 = make_plan(h64, nullptr, flash_next(), {});
        REQUIRE(inside(f64, large) && f64.budget.host_pinned <= 30 * GiB && f64.budget.host_weights <= 56 * GiB);
        const auto f32 = make_plan(h32, nullptr, flash_next(), {}); // Some stay in the file.
        REQUIRE(f32.runnable && !inside(f32, large) && f32.budget.host_weights <= 28 * GiB);
        UserRequest with_draft;
        with_draft.draft_path = "drafter.gguf";
        with_draft.draft_bytes = 340 * MiB;
        const auto drafted = make_plan(h128, nullptr, flash_next(), with_draft);
        REQUIRE(std::get<Qwen4ExpPlan>(drafted.backend).expert_cache_bytes + 340 * MiB <= std::get<Qwen4ExpPlan>(d128.backend).expert_cache_bytes);
        with_draft.draft_path = "drafter.pack";
        bool rejected = false;
        try { make_plan(h128, nullptr, flash_next(), with_draft); } catch (const std::invalid_argument&) { rejected = true; }
        REQUIRE(rejected);
    }

    { // The context to offer without --ctx.
        const auto fake = [](Bytes weights, Bytes kv_per_1k, bool cache, unsigned crowded = ~0u) {
            return [=](unsigned context) {
                PlacementPlan p;
                const auto kv = kv_per_1k * (context / 1024);
                p.budget.gpu_kv = {kv};
                p.budget.gpu_weights = {cache ? std::min(weights, 14 * GiB - std::min(kv, 14 * GiB)) : weights};
                p.runnable = cache ? kv < 12 * GiB : weights + kv <= 14 * GiB;
                p.crowds_others = context >= crowded;
                return p;
            };
        };
        const auto standard = [](const ContextChoices& c) { return c.fit.at(c.standard).context / 1024; };
        const auto dense = context_choices(1048576, fake(10 * GiB, 8 * MiB, false)); // 512K would fill the card exactly.
        REQUIRE(dense.fit.size() == 6 && dense.fit.front().context == 16384 && dense.fit.back().context == 524288);
        REQUIRE(standard(dense) == 128 && dense.fit[3].kv == GiB && dense.fit[3].lost == 0);
        const auto moe = context_choices(262144, fake(20 * GiB, 24 * MiB, true));
        REQUIRE(standard(moe) == 64 && moe.fit.size() == 5 && moe.fit.back().lost > 0.4);
        // 32K is worth more than the experts it displaces, but nothing that does not fit is offered.
        REQUIRE(standard(context_choices(262144, fake(20 * GiB, 100 * MiB, true))) == 32);
        REQUIRE(standard(context_choices(262144, fake(13824 * MiB, 24 * MiB, false))) == 16);
        const auto tight = context_choices(262144, fake(14 * GiB - 200 * MiB, 24 * MiB, false));
        REQUIRE(tight.fit.size() == 2 && standard(tight) == 8 && tight.fit.front().context == 4096);
        REQUIRE(context_choices(262144, fake(15 * GiB, 24 * MiB, false)).fit.empty());
        // The model's own limit comes last, whatever it is.
        const auto odd = context_choices(40960, fake(GiB, MiB, false));
        REQUIRE(odd.fit.size() == 3 && odd.fit.back().context == 40960 && standard(odd) == 40);
        const auto tiny = context_choices(2048, fake(GiB, MiB, false));
        REQUIRE(tiny.fit.size() == 1 && tiny.fit.front().context == 2048);
        // Other programs keep their VRAM unless the model needs it in any case.
        REQUIRE(standard(context_choices(262144, fake(GiB, MiB, false, 65536))) == 32);
        REQUIRE(standard(context_choices(262144, fake(GiB, MiB, false, 1))) == 128);

        REQUIRE(parse_context("65536") == 65536 && parse_context("64K") == 65536 && parse_context("1m") == 1048576);
        REQUIRE(context_text(65536) == "64K" && context_text(1048576) == "1M" && context_text(5000) == "5000");
        const auto fails = [](auto&& f) {
            try { f(); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        for (const auto* bad : {"", "K", "-1", "64 K", "64KB", "1.5K", "4194304K", "99999999999999999999"})
            REQUIRE(fails([&] { (void)parse_context(bad); }));
        REQUIRE(context_answer(moe, "") == 65536 && context_answer(moe, " 1 ") == 16384 && context_answer(moe, "5") == 262144);
        REQUIRE(context_answer(moe, "100k") == 102400 && context_answer(moe, "50000") == 50000);
        for (const auto* bad : {"0", "6", "64", "1M", "yes"}) REQUIRE(fails([&] { (void)context_answer(moe, bad); }));
        const auto question = context_question(dense, 20);
        REQUIRE(question.find("4)  128K   1.00 GiB of VRAM  <- default\n") != question.npos);
        const auto slower = context_question(moe, 20); // Only what costs more than the default says so.
        REQUIRE(slower.find("3)   64K   1.50 GiB of VRAM  <- default\n") != slower.npos);
        REQUIRE(slower.find("4)  128K   3.00 GiB of VRAM, may be slower: ") != slower.npos);
        REQUIRE(question.find("up to 1M, but that does not fit here") != question.npos);

        auto h = host(64, 8, 1, 8);
        h.gpus = {gpu(0, true, false)};
        const auto real = context_choices(262144, [&](unsigned context) {
            UserRequest r;
            r.context = context;
            return make_plan(h, nullptr, qwen4(), r);
        });
        REQUIRE(real.fit.size() >= 4 && standard(real) >= 32 && standard(real) <= 128);

        // Non-binding --vram-limit and WDDM-budget exceedance notes (#7 follow-up).
        {
            auto h_note = host(64, 8, 1, 8);
            h_note.gpus = {gpu(0, true, false)};
            h_note.gpus[0].wddm_known = true;
            h_note.gpus[0].wddm_budget = 14 * GiB;
            h_note.gpus[0].wddm_usage = 0;
            h_note.gpus[0].vram_others_known = true;
            h_note.gpus[0].vram_others = 2 * GiB;
            UserRequest r;
            r.gpu_limit = 24 * GiB;
            const auto pn = make_plan(h_note, nullptr, qwen4(), r);
            REQUIRE(pn.runnable);
            const auto has_msg = [&](const char* sub) {
                return std::any_of(pn.rationale.begin(), pn.rationale.end(),
                                   [&](const std::string& s) { return s.find(sub) != std::string::npos; });
            };
            REQUIRE(has_msg("did not bind"));
            REQUIRE(has_msg("exceeds Windows WDDM budget"));
        }
    }

    const std::int32_t draft[]{4, 5}, none[]{7, 5}, one[]{4, 7}, both[]{4, 5};
    REQUIRE(detail::accepted_prefix(draft, none) == 0);
    REQUIRE(detail::accepted_prefix(draft, one) == 1);
    REQUIRE(detail::accepted_prefix(draft, both) == 2);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "planner test: " << e.what() << '\n';
    return 1;
}
