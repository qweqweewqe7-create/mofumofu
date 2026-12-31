#include <rdna4/plan.hpp>

#include "../backends/gemma4moe/weights.hpp"
#include <rdna4/runtime/expert_residency.hpp>
#include "../backends/inkling2/config.hpp"
#include "../backends/muse_glimmer/fitq_model.hpp"
#include "../backends/muse_glimmer/kv_q8.hpp"
#include "../backends/nemochonk/dflash_policy.hpp"
#include "../backends/nemochonk/readable.hpp"
#include "../backends/nemochonk/verify_policy.hpp"
#include "../backends/qwen35/config.hpp"
#include "../backends/qwen4exp/readable.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <string>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace rdna4 {
namespace {
constexpr Bytes GiB = 1024 * MiB;
constexpr Bytes driver_margin = 256 * MiB;

Bytes remaining(Bytes capacity, Bytes used) { return capacity > used ? capacity - used : 0; }

// RAM a GPU may map when the OS does not say. Windows without a WDDM figure: half of it. Linux counts pinned
// host memory (hipHostMalloc and hipHostRegister alike, not GTT) against the KFD system limit of 15/16 of
// the RAM or more; the host reserve below the plans still applies.
Bytes default_mappable(Bytes ram) {
#ifdef _WIN32
    return ram / 2;
#else
    return ram - ram / 16;
#endif
}

bool supports(const CpuCaps& c, CpuIsa isa) {
    switch (isa) {
        case CpuIsa::Avx512:
            return c.avx2 && c.fma && c.avx512f && c.avx512bw && c.avx512dq &&
                   c.avx512vl && c.avx512vnni && c.vbmi;
        case CpuIsa::AvxVnni: return c.avx2 && c.avx_vnni;
        case CpuIsa::Avx2: return c.avx2;
        case CpuIsa::Scalar: return true;
    }
    return false;
}

double cpu_rate(const CpuRate& r, const ModelNeeds& n) {
    const bool known_formats = std::any_of(n.expert_format_bytes.begin(), n.expert_format_bytes.end(),
                                           [](Bytes b) { return b != 0; });
    double bytes = 0, time = 0;
    for (std::size_t i = 0; i < r.expert_gbs.size(); ++i) {
        const double weight = known_formats ? double(n.expert_format_bytes[i]) : 1.0;
        const double rate = r.expert_gbs[i];
        if (!weight) continue;
        if (!std::isfinite(rate) || rate <= 0) {
            if (known_formats) return 0;
            continue;
        }
        bytes += weight;
        time += weight / rate;
    }
    return time > 0 ? bytes / time : 0;
}

CpuPlan choose_cpu(const HardwareProfile& hw, const CalibrationProfile* cal, const ModelNeeds& needs,
                   const UserRequest& u, bool qwen4exp, bool nemochonk = false) {
    CpuPlan p;
    const auto& topo = hw.topo;
    unsigned cap = topo.l3_domains > 1 ? 14 : 12;
    if (nemochonk && topo.physical)
        cap = topo.l3_domains > 1 && topo.physical > 2 ? topo.physical - 2 : topo.physical;
    if (qwen4exp)
        cap = topo.physical ? std::min(8u, topo.physical) : 8u;
    if (topo.e_cores && topo.p_cores) cap = qwen4exp ? std::min(cap, topo.p_cores) : topo.p_cores;
    const unsigned logical = hw.threads ? hw.threads : topo.logical ? topo.logical : topo.physical;
    if (logical) cap = std::min(cap, logical);
    if (u.max_threads) cap = std::min(cap, u.max_threads);
    p.threads = u.threads.value_or(std::max(1u, cap));
    for (auto isa : {CpuIsa::Avx512, CpuIsa::AvxVnni, CpuIsa::Avx2, CpuIsa::Scalar}) {
        if (supports(hw.cpu, isa)) { p.isa = isa; break; }
    }
    if (cal) {
        const CpuRate* best = nullptr;
        double peak = 0;
        for (const auto& r : cal->cpu) {
            if (!r.threads || r.threads > p.threads || !supports(hw.cpu, r.isa)) continue;
            const double rate = cpu_rate(r, needs);
            if (rate > peak) { best = &r; peak = rate; }
        }
        if (best) p.isa = best->isa;
    }
    if (topo.cores.empty()) return p;
    const auto fastest = std::max_element(topo.cores.begin(), topo.cores.end(),
        [](const auto& a, const auto& b) { return a.efficiency_class < b.efficiency_class; })->efficiency_class;
    std::map<unsigned, std::vector<std::uint32_t>> domains;
    for (const auto& c : topo.cores) {
        if (c.smt_sibling || (topo.e_cores && c.efficiency_class != fastest)) continue;
        domains[c.l3_domain].push_back((std::uint32_t(c.group) << 16) | c.logical);
    }
    for (std::size_t offset = 0; p.cpu_set.size() < p.threads; ++offset) {
        const auto before = p.cpu_set.size();
        for (const auto& [domain, ids] : domains)
            if (offset < ids.size() && p.cpu_set.size() < p.threads) p.cpu_set.push_back(ids[offset]);
        if (p.cpu_set.size() == before) break;
    }
    if (p.cpu_set.size() != p.threads) p.cpu_set.clear();
    return p;
}

double gemv(const CalibrationProfile* c, const GpuInfo& g) {
    if (!c || g.pci_bus.empty()) return 0;
    for (const auto& r : c->gpu)
        if (r.pci_bus == g.pci_bus && std::isfinite(r.gemv_q4k_gbs) &&
            r.gemv_q4k_gbs > 0 && r.gemv_q4k_gbs <= 1e6) return r.gemv_q4k_gbs;
    return 0;
}

std::vector<const GpuInfo*> rank_gpus(const HardwareProfile& h, const CalibrationProfile* c) {
    std::vector<const GpuInfo*> devices;
    for (const auto& g : h.gpus) {
        const auto arch = std::string_view(g.arch).substr(0, g.arch.find(':'));
        if (g.hip_ordinal >= 0 && (arch == "gfx1200" || arch == "gfx1201")) devices.push_back(&g);
    }
    // Avoid comparing a measurement on one device with a guessed rate on another.
    const bool measured = std::all_of(devices.begin(), devices.end(), [&](auto* g) { return gemv(c, *g) > 0; });
    std::stable_sort(devices.begin(), devices.end(), [&](const auto* a, const auto* b) {
        if (measured && gemv(c, *a) != gemv(c, *b)) return gemv(c, *a) > gemv(c, *b);
        const bool large_a = a->arch.starts_with("gfx1201"), large_b = b->arch.starts_with("gfx1201");
        if (large_a != large_b) return large_a;
        return gpu_budget(*a, 0) > gpu_budget(*b, 0);
    });
    return devices;
}

std::vector<const GpuInfo*> select_gpus(const HardwareProfile& h, const CalibrationProfile* c,
                                       const UserRequest& u) {
    auto devices = rank_gpus(h, c);
    const auto move_first = [&](int id, std::size_t first) {
        auto pos = std::find_if(devices.begin(), devices.end(), [id](auto* g) { return g->hip_ordinal == id; });
        if (pos == devices.end()) throw std::invalid_argument("requested ordinal is not a visible RDNA4 GPU");
        std::rotate(devices.begin() + first, pos, pos + 1);
    };
    if (u.primary) move_first(*u.primary, 0);
    if (u.secondary && *u.secondary >= 0 && devices.size() < 2)
        throw std::invalid_argument("a secondary GPU requires two visible RDNA4 devices");
    if (u.secondary && *u.secondary >= 0) {
        if (!u.primary && devices.front()->hip_ordinal == *u.secondary)
            std::swap(devices[0], devices[1]);
        move_first(*u.secondary, 1);
    }
    devices.resize(std::min(devices.size(), u.secondary == -1 ? std::size_t{1} : std::size_t{2}));
    return devices;
}

// MOFU_DISPLAY_RESERVE_MIB: exact display-GPU reserve in MiB, clamped to 256..8192. Unset, empty or
// non-numeric values keep the automatic policy below.
std::optional<Bytes> display_reserve_override() {
    const auto* env = std::getenv("MOFU_DISPLAY_RESERVE_MIB");
    if (!env || !*env) return std::nullopt;
    char* end = nullptr;
    const auto mib = std::strtoull(env, &end, 10);
    if (end == env || *end) return std::nullopt;
    return std::clamp<Bytes>(mib, 256, 8192) * MiB;
}

// If the VRAM use of other programs is unknown, a display GPU keeps 1 GiB for the desktop (or measured DWM + 512 MiB),
// and 3 GiB if there is no DXGI budget either.
bool display_budget_live(const GpuInfo& gpu) { return gpu.wddm_known && gpu.wddm_budget > 0; }

Bytes display_reserve(const GpuInfo& gpu, const UserRequest& u) {
    if (!gpu.drives_display) return 0;
    if (const auto forced = display_reserve_override()) return *forced;
    const auto dwm = u.dwm_bytes.find(gpu.hip_ordinal);
    // gpu_budget() leaves out what the desktop and other programs use now. This is for what they open later.
    if (gpu.vram_others_known) return GiB;
    const Bytes observed = dwm == u.dwm_bytes.end() ? 0 : std::min(dwm->second, gpu.vram_total);
    const Bytes floor = display_budget_live(gpu) ? GiB : 3 * GiB;
    return std::max(floor, observed + 512 * MiB);
}

void add_gpu(PlacementBudget& b, const GpuInfo& gpu, const UserRequest& u, Bytes reserve) {
    reserve = std::max(reserve, display_reserve(gpu, u));
    reserve = (reserve + MiB - 1) / MiB * MiB;
    b.gpu_ids.push_back(gpu.hip_ordinal);
    const auto net = gpu_budget(gpu, reserve + driver_margin);
    const auto available = std::min(net, u.gpu_limit.value_or(net));
    b.gpu_available.push_back(available);
    // The engines take what HIP calls free, which includes the memory of other programs, less this.
    if (gpu.vram_others_known) reserve += gpu.vram_others;
    if (u.gpu_limit && available < net) reserve = std::max(reserve, remaining(gpu.vram_free, available));
    b.gpu_reserve.push_back((reserve + MiB - 1) / MiB * MiB);
    b.gpu_weights.push_back(0);
    b.gpu_kv.push_back(0);
    b.gpu_scratch.push_back(0);
}

// RAM for more copies of experts than an engine needs. A quarter of all RAM, and at least 8 GiB, stay free for other programs.
Bytes ram_for_copies(const HardwareProfile& h, const UserRequest& u) {
    const auto available = h.commit_limit ? std::min(h.available_ram, h.available_commit) : h.available_ram;
    return remaining(std::min(available, u.host_limit.value_or(available)), std::max(8 * GiB, h.total_ram / 4));
}

// A file that its engine cannot read. Without this it fails only after minutes of loading.
void refuse_file(PlacementPlan& out, std::string why) {
    out.rationale.push_back(std::move(why));
    out.shortfall = std::max<Bytes>(out.shortfall, 1);
    out.runnable = false;
}

// A file with a matrix in a format that `reads` does not take.
bool refuse_formats(PlacementPlan& out, const WeightIndex& w, bool (*reads)(std::uint32_t)) {
    for (const auto& t : w.tensors) {
        if (t.dimensions.size() < 2 || !t.type || reads(t.type)) continue;
        refuse_file(out, "The engine cannot read the format of " + t.name + ".");
        return true;
    }
    return false;
}

std::filesystem::path expert_profile(const WeightIndex& w) {
    if (w.files.empty()) return {};
    auto root = std::filesystem::absolute(w.files.front()).parent_path();
    for (const auto& dir : {root, root.parent_path()}) {
        const auto file = dir / "expert-profile.bin";
        std::error_code ec;
        if (std::filesystem::is_regular_file(file, ec)) return file;
    }
    return {};
}

// Gemma 26B A4B: one GPU. Dense weights, KV and scratch must fit; routed experts fill the remaining VRAM and the
// rest (display card, long context, --vram-limit) stays in pinned RAM and moves in when used. Without the RAM for that
// it runs on the CPU.
void plan_gemma_moe(PlacementPlan& out, const WeightIndex& w, const UserRequest& u, const HardwareProfile& h,
                    const std::vector<const GpuInfo*>& devices) {
    auto& n = out.needs;
    const auto cfg = g4moe::a4b_config(w);
    GemmaMoePlan p;
    p.record_bytes = cfg.expert_bytes();
    p.max_ctx = u.context;
    unsigned requested = std::min(u.max_batch ? u.max_batch : 1024u, u.context);
    p.max_batch = requested;
    p.total_experts = std::size_t(cfg.n_layer) * std::size_t(cfg.n_expert);
    const Bytes draft_scratch = u.draft_path.empty() ? 0 : 32 * MiB;
    const Bytes draft_weights = u.draft_path.empty() ? 0 : u.draft_bytes;
    p.draft_vram_bytes = draft_weights + draft_scratch;
    if (devices.empty()) {
        out.shortfall = n.dense + g4moe::kv_bytes(cfg, u.context, p.max_batch) + g4moe::scratch_bytes(cfg, p.max_batch)
                        + draft_weights + draft_scratch;
        out.backend = p;
        return;
    }
    if (u.secondary && *u.secondary >= 0)
        throw std::invalid_argument("Gemma 26B A4B runs on one GPU; use --secondary -1");
    const auto* gpu = devices.front();
    add_gpu(out.budget, *gpu, u, 0);
    p.gpu = gpu->hip_ordinal;
    p.vram_budget = remaining(out.budget.gpu_available[0], p.draft_vram_bytes);
    // Batches of 2048 read prompts about 10% faster, but their buffers must not push experts out of VRAM. Images keep 1024:
    // the batch decides how the rows around them are cut.
    if (!u.max_batch && !u.images && u.context >= 2048 &&
        g4moe::plan_memory(cfg, n.dense, p.vram_budget, u.context, 2048).resident == p.total_experts) {
        requested = 2048;
        out.rationale.emplace_back("Prefill batch 2048: all experts fit in VRAM beside its buffers.");
    }
    // Experts are interchangeable with prefill scratch: step the batch down only when dense + KV do not fit.
    g4moe::MemoryPlan mem{};
    for (unsigned batch : {requested, 512u, 256u, 128u}) {
        if (batch > requested) continue;
        p.max_batch = batch;
        mem = g4moe::plan_memory(cfg, n.dense, p.vram_budget, u.context, batch);
        if (mem.fits) break;
    }
    if (p.max_batch < requested)
        out.rationale.emplace_back("Prefill batch reduced to " + std::to_string(p.max_batch) + " to fit dense weights and KV.");
    p.resident_experts = mem.resident;
    p.hybrid = mem.resident < mem.total;
    p.expert_vram_bytes = mem.experts_vram;
    p.expert_host_bytes = mem.experts_host;
    auto& b = out.budget;
    b.gpu_weights[0] = n.dense + mem.experts_vram + draft_weights;
    b.gpu_kv[0] = mem.kv;
    b.gpu_scratch[0] = mem.scratch + draft_scratch;
    b.host_reserve = std::max(4 * GiB, h.total_ram / 8);
    const auto ram = std::min(h.total_ram, u.host_limit.value_or(h.total_ram));
    const auto shared = gpu->wddm_shared_known && h.total_ram
                            ? Bytes(double(remaining(gpu->wddm_shared_budget, gpu->wddm_shared_usage)) * double(ram) / double(h.total_ram))
                            : default_mappable(ram);
    b.host_weights = mem.experts_host;
    b.host_pinned = Bytes(p.max_batch) * Bytes(cfg.n_embd) * 4 * 3 + Bytes(cfg.n_vocab) * 4;
    const auto available = h.commit_limit ? std::min(h.available_ram, h.available_commit) : h.available_ram;
    const auto host_room = remaining(std::min(available, u.host_limit.value_or(available)), b.host_reserve);
    if (p.hybrid) {
        auto records = Bytes(runtime::ExpertResidency::records_for(int(mem.total), int(mem.resident))) * cfg.expert_bytes();
        const auto mappable = remaining(shared, 1536 * MiB);
        const char* mode = std::getenv("MOFU_G4MOE_PLACEMENT");
        const char* cache = std::getenv("MOFU_G4MOE_CACHE");
        const bool eligible = g4moe::cache_eligible(mem.resident, !cache || std::string_view(cache) != "0",
                                                   !mode || !*mode || std::string_view(mode) == "layer");
        p.cache = eligible && records + b.host_pinned <= std::min(host_room, mappable);
        const auto room = remaining(std::min(ram_for_copies(h, u), mappable), b.host_pinned) / cfg.expert_bytes();
        const auto most = runtime::ExpertResidency::most_records_for(int(mem.total), int(mem.resident));
        records = std::max(records, std::min<Bytes>(room, most) * cfg.expert_bytes());
        if (p.cache) p.expert_host_bytes = mem.experts_host = b.host_weights = records, b.host_pinned += records;
    }
    out.shortfall = mem.fits ? 0 : remaining(mem.dense + mem.kv + mem.scratch + Bytes(cfg.n_layer) * cfg.expert_bytes(),
                                             p.vram_budget);
    out.shortfall += remaining(p.draft_vram_bytes, b.gpu_available[0]);
    if (mem.experts_host > host_room) out.shortfall += mem.experts_host - host_room;
    out.gpu_weights = b.gpu_weights[0];
    out.host_weights = mem.experts_host;
    const bool no_route = !cfg.q4_experts && p.hybrid && !p.cache;
    if (no_route) {
        if (!out.shortfall) out.shortfall = mem.experts_host;
        out.rationale.emplace_back("The CPU only has kernels for Q4_0 experts. Other experts need layer placement, an enabled cache, "
                                   "at least " + std::to_string(4 * g4moe::kPromptSlots) + " resident slots and enough pinned RAM.");
    }
    out.runnable = !out.shortfall;
    if (!p.hybrid)
        out.rationale.emplace_back("Gemma 26B A4B fits one GPU: all " + std::to_string(mem.total) +
                                   " routed experts are VRAM-resident; decode replays a HIP graph.");
    else if (p.cache)
        out.rationale.emplace_back("Gemma 26B A4B: " + std::to_string(mem.resident) + " of " + std::to_string(mem.total) +
                                   " routed experts in VRAM, those used most. The others are in pinned RAM (" +
                                   std::to_string((mem.experts_host + MiB - 1) / MiB) + " MiB) and move in when a token needs them.");
    else if (!no_route)
        out.rationale.emplace_back("Gemma 26B A4B hybrid: " + std::to_string(mem.resident) + " of " +
                                   std::to_string(mem.total) + " routed experts in VRAM, " +
                                   std::to_string((mem.experts_host + MiB - 1) / MiB) +
                                   " MiB of cold experts run on the CPU (Q4_0 x Q8_0).");
    if (!mem.fits)
        out.rationale.emplace_back("Gemma 26B A4B dense weights, KV and scratch exceed the GPU budget; reduce --ctx.");
    out.backend = p;
}

void plan_gemma(PlacementPlan& out, const WeightIndex& w, const UserRequest& u,
                const CalibrationProfile* c, const HardwareProfile& h, std::vector<const GpuInfo*> devices) {
    if (detail::gemma_a4b(w.model)) {
        if (refuse_formats(out, w, qx::reads_experts)) return;
        plan_gemma_moe(out, w, u, h, devices);
        return;
    }
    if (refuse_formats(out, w, qx::reads_embedding)) return;
    GemmaPlan p;
    p.max_ctx = u.context;
    p.draft_path = u.draft_path;
    p.draft_topk = u.draft_topk;
    if (u.max_batch && u.max_batch < 3 && !u.draft_path.empty())
        throw std::invalid_argument("Gemma MTP requires --batch of at least 3");
    // Two GPUs overlap the halves of a batch with their exchange, which pays off more the larger the batch is.
    // The batch does not change the logits of text, but it does with images.
    const unsigned automatic = devices.size() == 2 && !u.fitq && !u.images ? 2048 : 1024;
    const auto requested = std::min(u.max_batch ? u.max_batch : automatic, u.context);
    p.max_batch = u.draft_path.empty() ? requested : std::max(3u, requested);
    if (devices.empty()) {
        out.shortfall = w.bytes + u.draft_bytes +
                        detail::gemma_kv(w, p)[0] + detail::gemma_scratch(p, 0);
        out.backend = p;
        return;
    }
    const auto speed = [&](const GpuInfo* gpu) { return gemv(c, *gpu); };
    if (devices.size() == 2) {
        p.mode = GemmaPlan::Tp2;
        std::swap(devices[0], devices[1]); // The TP2 backend stores the secondary rank first.
        p.dev_small = devices[0]->hip_ordinal;
        const double small = speed(devices[0]), large = speed(devices[1]);
        const bool measured = small > 0 && large > 0;
        const double r = measured ? small / (small + large) :
            (devices[0]->arch.starts_with("gfx1200") && devices[1]->arch.starts_with("gfx1201") ? 1.0 / 3 : 0.5);
        const bool tested_pair = devices[0]->name.find("RX 9060 XT") != std::string::npos &&
                                 devices[1]->name.find("RX 9070 XT") != std::string::npos;
        if (u.fitq) {
            p.swa_kv0 = 8; p.glb_kv0 = 2; p.ff0_blocks = 42; p.vocab0 = 131072;
            out.rationale.emplace_back("FITQ TP2 uses equal, rotation-aligned attention, FFN and vocabulary partitions.");
        } else if (tested_pair || std::abs(r - 0.333) <= 0.02) {
            p.ff0_blocks = 27; p.vocab0 = 76800; p.swa_kv0 = 5; p.glb_kv0 = 1;
            out.rationale.emplace_back("TP2 retains the tuned FFN 27/57, vocab 76800/185344, SWA 5/11, global 1/3 split.");
        } else {
            p.ff0_blocks = std::clamp(int(std::lround(84 * r * .96)), 1, 83);
            p.vocab0 = 256 * std::clamp(int(std::lround(1024 * r * .88)), 1, 1023);
            p.swa_kv0 = std::clamp(int(std::lround(16 * r)), 1, 15);
            p.glb_kv0 = std::clamp(int(std::lround(4 * r)), 1, 3);
            out.rationale.emplace_back("TP2 uses small-rank GEMV bandwidth share " + std::to_string(r) + ".");
        }
        if (!measured && !u.fitq)
            out.rationale.emplace_back("No matching GEMV pair in the cache; using the architecture-based split.");
        if (u.gemma_ff0_blocks != -1) p.ff0_blocks = u.gemma_ff0_blocks;
        if (u.gemma_vocab0 != -1) p.vocab0 = u.gemma_vocab0;
        if (u.gemma_swa_kv0 != -1) p.swa_kv0 = u.gemma_swa_kv0;
        if (u.gemma_glb_kv0 != -1) p.glb_kv0 = u.gemma_glb_kv0;
    }
    p.dev_large = devices.back()->hip_ordinal;
    for (auto* gpu : devices) add_gpu(out.budget, *gpu, u, 0);

    const auto weights = detail::gemma_weights(w, p);
    for (std::size_t i = 0; i < devices.size(); ++i)
        out.budget.gpu_weights[i] = weights[i] + (u.draft_bytes + devices.size() - 1) / devices.size();
    const auto price = [&] {
        const auto kv = detail::gemma_kv(w, p);
        Bytes deficit = 0;
        for (std::size_t i = 0; i < devices.size(); ++i) {
            out.budget.gpu_kv[i] = kv[i];
            out.budget.gpu_scratch[i] = detail::gemma_scratch(p, static_cast<unsigned>(i));
            deficit += remaining(out.budget.gpu_weights[i] + kv[i] + out.budget.gpu_scratch[i],
                                 out.budget.gpu_available[i]);
        }
        return deficit;
    };
    out.shortfall = price();
    // An explicit maximum is a cap. An automatic prefill may step down without changing weights or context.
    for (unsigned batch : {1024, 512, 256}) {
        if (!out.shortfall || batch >= p.max_batch) continue;
        p.max_batch = batch;
        out.shortfall = price();
    }
    if (p.max_batch < requested)
        out.rationale.emplace_back("Estimated with prefill batch " + std::to_string(p.max_batch) +
                                   " after checking larger batches at the requested context.");
    out.budget.host_pinned = Bytes{4} * 262144 * std::clamp(p.max_batch, 4u, 64u);
    if (p.mode == GemmaPlan::Tp2)
        out.budget.host_pinned += Bytes{2} * 8 * 5376 * p.max_batch * sizeof(float);
    if (out.shortfall && devices.size() == 1)
        out.rationale.emplace_back("Gemma 31B exceeds one GPU by " + std::to_string((out.shortfall + MiB - 1) / MiB) +
            " MiB with KV and scratch. Use dual-GPU TP2, or the Gemma 26B A4B MoE model on one GPU.");
    else if (out.shortfall)
        out.rationale.emplace_back("TP2 exceeds a rank's net allocation budget; reduce context or free VRAM on that GPU.");
    if (u.fitq) out.rationale.emplace_back(p.mode == GemmaPlan::Tp2 ?
        "FITQ budget uses the GGUF estimate; the engine validates the FITQ sidecar at load." :
        "FITQ requires two RDNA4 GPUs.");
    out.gpu_weights = w.bytes + u.draft_bytes;
    out.runnable = !out.shortfall && (!u.fitq || p.mode == GemmaPlan::Tp2);
    out.backend = std::move(p);
}

void plan_deepseek(PlacementPlan& out, const WeightIndex& w, const HardwareProfile& h,
                   const UserRequest& u, const std::vector<const GpuInfo*>& devices) {
    auto& n = out.needs;
    DeepSeekPlan p;
    p.max_context = u.context;
    const unsigned def_prefill = 4096u;
    p.prefill_capacity = std::min(u.context, u.max_batch ? u.max_batch : def_prefill);
    p.expert_profile = expert_profile(w);
    p.placement_publish = u.placement.value_or(u.reproducible ? Placement::Epoch : Placement::Async);
    p.vram_dynamic = p.placement_publish != Placement::Frozen;
    p.dual_mode = devices.size() == 2 ? 1 : 0;
    p.lane_chain = p.dual_mode && p.placement_publish != Placement::Epoch;
    p.warm = true;
    auto& b = out.budget;
    b.host_reserve = std::max(32 * GiB, h.total_ram / 6) + (n.mapped ? GiB : 0) + 2 * GiB;
    const auto kv = n.kv_per_token * u.context;
    const auto scratch_for = [&](unsigned batch) -> Bytes {
        return n.fixed_scratch + n.scratch_per_batch_token * batch;
    };
    for (std::size_t i = 0; i < devices.size(); ++i) add_gpu(b, *devices[i], u, (i ? 3072 : 1536) * MiB);
    Bytes scratch = scratch_for(p.prefill_capacity);
    if (!devices.empty() && !u.max_batch) {
        for (unsigned cand : {2048u, 1024u, 512u}) {
            if (n.dense + kv + scratch <= b.gpu_available[0] || cand >= p.prefill_capacity) continue;
            p.prefill_capacity = cand;
            scratch = scratch_for(p.prefill_capacity);
        }
    }
    p.gpu_ids = b.gpu_ids;
    for (auto bytes : b.gpu_reserve) p.reserve_mb.push_back(bytes / MiB);
    Bytes cold = n.experts;
    out.shortfall = n.dense + kv + scratch;
    if (!devices.empty()) {
        b.gpu_kv[0] = kv;
        b.gpu_scratch[0] = scratch;
        const auto total = out.shortfall;
        out.shortfall = remaining(total, b.gpu_available[0]);
        b.gpu_weights[0] = n.dense;
        if (!out.shortfall) {
            for (std::size_t i = 0; i < devices.size(); ++i) {
                const auto usable = i ? remaining(b.gpu_available[i], 256 * MiB) : b.gpu_available[0] - total;
                if (i) {
                    b.gpu_scratch[i] = 256 * MiB;
                    out.shortfall += remaining(b.gpu_scratch[i], b.gpu_available[i]);
                }
                const auto bytes = n.per_expert ? std::min(cold, usable) / n.per_expert * n.per_expert : 0;
                b.gpu_weights[i] += bytes;
                cold -= bytes;
            }
        }
    }
    const auto available = h.commit_limit ? std::min(h.available_ram, h.available_commit) : h.available_ram;
    const auto host = remaining(available, b.host_reserve);
    const auto ram_class = h.installed_ram ? h.installed_ram : h.total_ram;
    auto tier_limit = std::min(host, u.host_limit.value_or(host));
    if (ram_class <= 36 * GiB || devices.empty()) tier_limit = 0;
    else if (ram_class <= 72 * GiB) {
        // Keep the tier pageable and bounded by both physical/commit headroom and
        // the smallest WDDM shared-memory allowance among the active lanes.
        tier_limit = std::min(tier_limit, 8 * GiB);
        for (const auto* gpu : devices)
            tier_limit = std::min(tier_limit, wddm_pin_budget(h, *gpu));
    }
    p.ram_tier_bytes = std::min(cold, tier_limit);
    p.ram_tier_lock = *p.ram_tier_bytes && ram_class > 72 * GiB ? 1 : 0;
    b.host_weights = *p.ram_tier_bytes;
    b.host_mapped = n.mapped + cold - b.host_weights;
    out.gpu_weights = std::accumulate(b.gpu_weights.begin(), b.gpu_weights.end(), Bytes{});
    out.host_weights = cold + n.mapped; // Includes mmap-backed weights, not all resident in RAM.
    out.runnable = !out.shortfall;
    out.rationale.emplace_back(p.dual_mode ? "Stage 0 owns dense layers; stage 1 adds a VRAM expert lane." :
                                             "Stage 0 owns dense layers and the fitting hot expert tier.");
    if (!*p.ram_tier_bytes) out.rationale.emplace_back("Cold experts use mmap and the OS file cache (RAM tier disabled).");
    if (p.expert_profile.empty()) out.rationale.emplace_back("No expert-profile.bin beside the shards or in their parent.");
    if (out.shortfall) out.rationale.emplace_back("DeepSeek dense weights, KV and scratch require more VRAM on stage 0 or its expert lane.");
    out.backend = std::move(p);
}

void plan_qwen4exp(PlacementPlan& out, const WeightIndex& w, const HardwareProfile& h, const UserRequest& u,
                   const std::vector<const GpuInfo*>& devices) {
    if (!u.draft_path.empty() && u.draft_path.extension() != ".gguf")
        throw std::invalid_argument("the drafter of Qwen3.8 Flash Next has to be a GGUF file");
    auto& n = out.needs;
    auto& b = out.budget;
    const auto refuse = [&](std::string why) { refuse_file(out, std::move(why)); };
    Bytes embedding = 0;
    for (const auto& t : w.tensors) {
        const bool experts = t.name.ends_with("_exps.weight");
        const bool readable = experts                            ? qx::reads_experts(t.type) && !t.name.ends_with("gate_up_exps.weight")
                              : t.name == "token_embd.weight"    ? qx::reads_embedding(t.type)
                              : t.name == "output.weight"        ? qx::reads_head(t.type)
                              : t.dimensions.empty()             ? true
                                                                 : qx::reads_rows(t.type, std::int64_t(t.dimensions[0]));
        if (!readable) return refuse("The engine cannot read the format of " + t.name + ".");
        if (t.name == "token_embd.weight") embedding = t.bytes;
        if (t.name.ends_with("ffn_up_exps.weight")) {
            const auto gate = std::ranges::find(w.tensors, t.name.substr(0, t.name.size() - 18) + "ffn_gate_exps.weight", &Tensor::name);
            if (gate != w.tensors.end() && gate->type != t.type) return refuse("The engine needs " + t.name + " in the format of " + gate->name + ".");
        }
    }
    if (!n.mapped)
        return refuse("The file has no n-gram table (per_layer_token_embd.weight). Some releases ship it apart: it has to be the second shard, named like the first one.");
    if (devices.empty()) return refuse("An RDNA 4 GPU is needed.");
    const auto& gpu = *devices.front();
    const Bytes experts = n.experts;
    // With a limit, plans for a PC that has this much RAM and as much of it in use as here.
    const auto ram = std::min(h.total_ram, u.host_limit.value_or(h.total_ram));
    const auto free = h.commit_limit ? std::min(h.available_ram, h.available_commit) : h.available_ram;
    const auto available = remaining(free, h.total_ram - ram);
    const Bytes reserve = std::max(4 * GiB, ram / 16), fixed = embedding + 512 * MiB;
    // What Windows lets the GPU map: about 80% of the RAM on current versions, half of it on others. Linux: see default_mappable.
    const auto shared = gpu.wddm_shared_known && h.total_ram
                            ? Bytes(double(remaining(gpu.wddm_shared_budget, gpu.wddm_shared_usage)) * double(ram) / double(h.total_ram)) : default_mappable(ram);
    const auto host = remaining(available, reserve + fixed);
    const auto pinned = std::min({experts, host, remaining(shared, 1536 * MiB + fixed), u.pin_limit.value_or(experts)});
    if (pinned < std::min(experts, 2 * GiB)) return refuse("At least 2 GiB of RAM have to be free for experts.");

    Qwen4ExpPlan p;
    p.context = u.context;
    add_gpu(b, gpu, u, 1024 * MiB);
    p.gpu = gpu.hip_ordinal;
    p.vram_reserve_bytes = b.gpu_reserve[0];
    p.prefill_chunk = std::max(64u, std::min(u.max_batch ? u.max_batch : 4096u, 4096u) / 64 * 64);
    // FP16 up to 256K. At 512K that would take 12 of the 16 GB, Q8_0 takes about half.
    p.kv_q8 = u.context > base_context;
    if (const auto* forced = std::getenv("MOFU_QWEN4_KV_Q8"); forced && *forced) p.kv_q8 = std::string_view(forced) != "0";
    // Keys, values and the pooled index keys, for every fourth layer and the draft layer.
    n.kv_per_token = Bytes(n.layers / 4 + (w.model.nextn && u.draft_path.empty() ? 1 : 0)) *
                     (2 * Bytes(kvq8::cache_bytes(p.kv_q8, 2, 256)) + 128);
    // Pool scores of 256 rows of a prompt. Those of 256K cells are part of the fixed buffers.
    if (u.context > base_context) n.fixed_scratch += Bytes(256) * (u.context - base_context);
    n.dense -= embedding;
    if (!u.draft_path.empty()) n.dense += u.draft_bytes + 64 * MiB; // The rest are its keys and values.
    b.gpu_kv[0] = n.kv_per_token * u.context;
    b.gpu_scratch[0] = n.fixed_scratch;
    b.gpu_weights[0] = n.dense;
    const auto required = n.dense + b.gpu_kv[0] + b.gpu_scratch[0], room = b.gpu_available[0];
    out.shortfall = remaining(required + 1024 * MiB, room);
    p.expert_cache_bytes = std::min(experts, remaining(room, required));
    b.gpu_weights[0] += p.expert_cache_bytes;
    p.host_pinned_bytes = p.host_arena_bytes = pinned;
    // Otherwise each expert is in one place. Some GiB more spare the GPU from copying them there and back.
    if (pinned < experts) p.host_arena_bytes = std::min({host, experts, pinned + remaining(experts + 5 * GiB, pinned + p.expert_cache_bytes)});
    const auto absent = remaining(experts, p.expert_cache_bytes + p.host_arena_bytes);
    b.host_reserve = reserve;
    b.host_pinned = pinned + fixed;
    b.host_weights = p.host_arena_bytes + fixed;
    b.host_mapped = n.mapped;
    out.gpu_weights = b.gpu_weights[0];
    out.host_weights = b.host_weights + n.mapped;
    out.runnable = !out.shortfall;
    out.rationale.emplace_back(pinned == experts ? "One GPU runs every step. All experts stay in pinned RAM, and the ones in use also in VRAM."
                                                 : "One GPU runs every step. The experts are spread over VRAM, pinned RAM and ordinary RAM, the most used ones in VRAM.");
    if (absent) out.rationale.emplace_back("About " + std::to_string((absent + GiB / 2) / GiB) + " GiB of experts have no room in memory. Steps that need one read it from the model file.");
    if (p.kv_q8) out.rationale.emplace_back("Keys and values are stored in Q8_0, which halves the memory of a long context.");
    out.rationale.emplace_back("Prompts run in batches of up to " + std::to_string(p.prefill_chunk) + " tokens in borrowed expert slots.");
    if (out.shortfall) out.rationale.emplace_back("The dense weights, the context and 1 GiB of experts exceed the VRAM of this GPU.");
    // A second GPU is there for the experts the first one would have to read from RAM again and again. Asking it takes about as
    // long as reading a single one, so it slows down a model that nearly fits.
    if (!u.secondary && devices.size() == 2 && p.expert_cache_bytes < experts / 2 && pinned == experts)
        out.rationale.emplace_back("--secondary " + std::to_string(devices[1]->hip_ordinal) + " puts more experts on the second GPU, for faster text.");
    if (u.secondary && *u.secondary >= 0 && devices.size() == 2) {
        if (p.expert_cache_bytes >= experts / 2) out.rationale.emplace_back("The second GPU stays unused: the first one has room for most experts, so it is faster alone.");
        else if (pinned < experts) out.rationale.emplace_back("The second GPU stays unused: that needs room for all experts in pinned RAM.");
        else {
            const auto& second = *devices[1];
            add_gpu(b, second, u, 3072 * MiB);
            const Bytes scratch = 64 * MiB;
            p.second_expert_bytes = std::min(experts / 2, remaining(b.gpu_available[1], scratch));
            if (p.second_expert_bytes >= GiB) {
                p.second_gpu = second.hip_ordinal;
                p.second_reserve_bytes = b.gpu_reserve[1];
                b.gpu_scratch[1] = scratch;
                b.gpu_weights[1] = p.second_expert_bytes;
                out.gpu_weights += p.second_expert_bytes;
                out.rationale.emplace_back("The second GPU computes the next most used experts while text is written. Prompts run on the first one alone.");
            } else out.rationale.emplace_back("The second GPU stays unused: it has less than 1 GiB of VRAM to spare.");
        }
    }
    out.backend = std::move(p);
}

double dense_split_ratio(const UserRequest& u, const CalibrationProfile* c,
                         const GpuInfo& small, const GpuInfo& large) {
    if (u.muse_ratio_small) return *u.muse_ratio_small;
    for (const auto& split : u.verified_splits)
        if (!u.model_hash.empty() && split.model_hash == u.model_hash &&
            split.small_pci_bus == small.pci_bus && split.large_pci_bus == large.pci_bus &&
            valid_split_ratio(split.ratio_small))
            return split.ratio_small;
    if (small.arch.starts_with("gfx1200") && large.arch.starts_with("gfx1201")) return 1.0 / 3.0;
    const auto a = gemv(c, small), b = gemv(c, large);
    return a > 0 && b > 0 ? std::clamp(a / (a + b), 0.2, 0.5) : 0.5;
}

// Qwen3.5 hybrids (backends/qwen35). One GPU if it holds everything, else contiguous layers on two. Where that is still too
// little, a dense model leaves its first layers in RAM, and a routed one its less used experts. The GPU reads them there.
void plan_qwen35(PlacementPlan& out, const WeightIndex& w, const HardwareProfile& h, const UserRequest& u,
                 const CalibrationProfile* cal, std::vector<const GpuInfo*> devices) {
    const auto refuse = [&](std::string why) {
        out.rationale.push_back(std::move(why));
        out.shortfall = std::max<Bytes>(out.shortfall, 1);
        out.runnable = false;
    };
    if (!u.draft_path.empty()) throw std::invalid_argument("Qwen3.5 takes no --draft file");
    q35::Manifest m;
    try {
        m = q35::read_manifest(w);
    } catch (const std::runtime_error& e) {
        return refuse(e.what());
    }
    const auto& c = m.config;
    const auto& n = out.needs;
    const auto layers = std::size_t(c.layers);
    Qwen35Plan p;
    p.moe = c.moe;
    p.context = u.context;
    p.layers = unsigned(c.layers);
    p.full_layers = unsigned(c.full_layers());
    p.kv_q8 = kvq8::enabled("MOFU_QWEN35_KV_Q8");
    p.expert_bytes = n.experts;
    p.state_bytes = Bytes(c.recurrent_layers()) * c.state_bytes_per_layer();
    if (devices.empty()) {
        out.backend = std::move(p);
        return refuse("An RDNA 4 GPU is needed.");
    }

    // What the RAM offers. With a limit, plans for a PC that has this much RAM and as much of it in use as here.
    const auto ram = std::min(h.total_ram, u.host_limit.value_or(h.total_ram));
    const auto free = h.commit_limit ? std::min(h.available_ram, h.available_commit) : h.available_ram;
    const Bytes reserve = std::max(4 * GiB, ram / 16);
    const auto host = remaining(remaining(free, h.total_ram - ram), reserve);

    // Buffers stay below 512 MiB a GPU; a wide model gets smaller prompt batches instead.
    const auto scratch_for = [&](unsigned batch, Bytes stage = 0) { return q35::scratch_bytes(m, int(batch), stage); };
    const Bytes largest_stage = c.moe ? q35::kExpertStage : 0;
    std::vector<unsigned> batches{std::min(u.max_batch ? u.max_batch : c.moe ? 4096u : 1024u, u.context)};
    while (batches.back() > 64 && scratch_for(batches.back(), largest_stage) > 512 * MiB) batches.back() /= 2;
    for (const unsigned smaller : {2048u, 1024u, 512u, 256u, 128u})
        if (smaller < batches.back()) batches.push_back(smaller);

    // Sums over the layers before each one.
    const auto kv_layer = c.kv_bytes_per_token(p.kv_q8) * u.context, state_layer = c.state_bytes_per_layer();
    std::vector<Bytes> dense(layers + 1), kv(layers + 1), state(layers + 1), experts(layers + 1);
    for (std::size_t i = 0; i < layers; ++i) {
        const auto& block = m.blocks[i];
        dense[i + 1] = dense[i] + block.bytes - block.expert_bytes;
        experts[i + 1] = experts[i] + block.expert_bytes;
        kv[i + 1] = kv[i] + (block.recurrent ? 0 : kv_layer);
        state[i + 1] = state[i] + (block.recurrent ? state_layer : 0);
    }
    const Bytes embedding = m.embed.tensor->bytes, head = m.head.tensor->bytes + m.norm.tensor->bytes;

    PlacementBudget all;
    for (const auto* gpu : devices) add_gpu(all, *gpu, u, 512 * MiB);
    struct Layout {
        std::vector<Qwen35Plan::Rank> ranks;
        std::size_t host_layers{};
        bool host_embedding{};
        unsigned batch{};
        Bytes shortfall{}, resident{}; // Missing for what has to be in VRAM; experts there.
    };
    // Layers [host_layers, cut) on the first GPU and the rest on the second, or all of them on the only one.
    const auto lay_out = [&](std::size_t gpus, std::size_t host_layers, std::size_t cut, bool host_embedding, unsigned batch) {
        Layout l{{}, host_layers, host_embedding, batch, 0, 0};
        for (std::size_t g = 0; g < gpus; ++g) {
            const auto from = g ? cut : host_layers, to = g + 1 < gpus ? cut : layers;
            Qwen35Plan::Rank r;
            r.gpu = all.gpu_ids[g];
            r.first_layer = unsigned(from);
            r.layers = unsigned(to - from);
            r.dense_bytes = dense[to] - dense[from];
            if (g + 1 == gpus) r.dense_bytes += head;
            // A tied table on the GPU with the head serves both.
            if (!g && !host_embedding && !(c.tied && gpus == 1)) r.dense_bytes += embedding;
            r.kv_bytes = kv[to] - kv[from];
            r.state_bytes = state[to] - (g ? state[from] : 0); // Small, and written in every step: in VRAM for all layers.
            // In a prompt, layers in RAM take turns in one buffer.
            Bytes stage = 0;
            if (!g) for (std::size_t i = 0; i < host_layers; ++i) stage = std::max(stage, dense[i + 1] - dense[i] + 64 * 1024);
            r.scratch_bytes = scratch_for(batch, stage);
            r.vram_reserve_bytes = all.gpu_reserve[g];
            const auto bank = experts[to] - experts[from];
            auto required = r.dense_bytes + r.kv_bytes + r.state_bytes + r.scratch_bytes;
            if (bank > remaining(all.gpu_available[g], required)) { // Experts from RAM go through a buffer as well.
                required -= r.scratch_bytes;
                r.scratch_bytes = scratch_for(batch, q35::kExpertStage);
                required += r.scratch_bytes;
            }
            r.expert_bytes = std::min(bank, remaining(all.gpu_available[g], required));
            // Slots all have the size of the largest expert.
            if (r.expert_bytes < bank) r.expert_bytes = r.expert_bytes / n.max_expert * n.max_expert;
            l.shortfall += remaining(required + std::min(bank, GiB), all.gpu_available[g]);
            l.resident += r.expert_bytes;
            l.ranks.push_back(r);
        }
        return l;
    };
    const auto complete = [&](const Layout& l) { return !l.shortfall && l.resident == n.experts; };
    // Token embeddings are read one row a token, so RAM does as well for them. A tied table is needed by the head anyway.
    const auto best = [&](std::size_t gpus) {
        std::optional<Layout> chosen;
        std::size_t target = layers;
        if (gpus == 2) target = std::size_t(std::lround(double(layers) * (1 - dense_split_ratio(u, cal, *devices[1], *devices[0]))));
        const auto distance = [&](const Layout& l) { return std::abs(std::ptrdiff_t(l.ranks.front().layers) - std::ptrdiff_t(target)); };
        const auto better = [&](const Layout& a, const Layout& b) {
            if (a.shortfall != b.shortfall) return a.shortfall < b.shortfall;
            if (a.resident != b.resident) return a.resident > b.resident;
            return distance(a) < distance(b);
        };
        for (const unsigned batch : batches)
            for (const bool host_embedding : {false, true}) {
                if (host_embedding && c.tied && gpus == 1) continue;
                std::optional<Layout> round;
                for (std::size_t cut = gpus == 2 ? 1 : layers; cut < layers + (gpus == 1); ++cut)
                    if (auto l = lay_out(gpus, 0, cut, host_embedding, batch); !round || better(l, *round)) round = std::move(l);
                if (round && complete(*round)) return *round;
                // Smaller batches are worth it to hold everything, not for a few more experts.
                if (round && (!chosen || (chosen->shortfall ? better(*round, *chosen) : batch == batches.front() && better(*round, *chosen))))
                    chosen = std::move(round);
            }
        return *chosen;
    };

    auto layout = best(1);
    const bool alone = complete(layout);
    if (devices.size() == 2 && layers > 1 && (u.secondary || !alone)) layout = best(2);
    const bool dual = layout.ranks.size() == 2;
    if (!dual && layout.shortfall && !c.moe) {
        // As few of them as possible: each token reads them over PCIe.
        const unsigned batch = std::min(batches.front(), 256u);
        for (std::size_t first = 1; layout.shortfall && first < layers; ++first)
            if (auto l = lay_out(1, first, layers, true, batch); !l.shortfall) layout = std::move(l);
    }

    p.host_layers = unsigned(layout.host_layers);
    p.host_embedding = layout.host_embedding;
    p.prefill_chunk = layout.batch;
    p.ranks = layout.ranks;
    out.shortfall = layout.shortfall;
    auto& b = out.budget;
    b = all;
    for (std::size_t g = devices.size(); g > p.ranks.size(); --g)
        for (auto* list : {&b.gpu_available, &b.gpu_weights, &b.gpu_kv, &b.gpu_scratch, &b.gpu_reserve}) list->pop_back();
    b.gpu_ids.resize(p.ranks.size());
    for (std::size_t g = 0; g < p.ranks.size(); ++g) {
        const auto& r = p.ranks[g];
        b.gpu_weights[g] = r.dense_bytes + r.expert_bytes;
        b.gpu_kv[g] = r.kv_bytes + r.state_bytes;
        b.gpu_scratch[g] = r.scratch_bytes;
        out.gpu_weights += b.gpu_weights[g];
    }

    // Host side: staging buffers, the embeddings, layers without room in VRAM with their caches.
    b.host_reserve = reserve;
    const Bytes staging = 128 * MiB, offloaded = (p.host_embedding ? embedding : 0) + dense[layout.host_layers];
    const Bytes fixed = staging + offloaded + kv[layout.host_layers];
    b.host_pinned = staging + dense[layout.host_layers] + kv[layout.host_layers];
    if (fixed > host) {
        out.shortfall += fixed - host;
        out.rationale.emplace_back("The part of the model outside of VRAM needs " + std::to_string((fixed - host + MiB - 1) / MiB) + " MiB more free RAM.");
    }
    if (const auto cold = remaining(n.experts, layout.resident)) {
        // Windows limits what a GPU may map: about 80% of the RAM on current versions, half of it on others.
        Bytes shared = default_mappable(ram);
        for (std::size_t g = 0; g < p.ranks.size(); ++g)
            if (const auto& gpu = *devices[g]; gpu.wddm_shared_known && h.total_ram) {
                const auto mappable = Bytes(double(remaining(gpu.wddm_shared_budget, gpu.wddm_shared_usage)) * double(ram) / double(h.total_ram));
                shared = g ? std::min(shared, mappable) : mappable;
            }
        const auto room = remaining(host, fixed);
        p.host_pinned_bytes = p.host_arena_bytes = std::min({n.experts, room, remaining(shared, 1536 * MiB + staging), u.pin_limit.value_or(n.experts)});
        // Otherwise each expert is in one place. Some GiB more spare the GPU from copying them there and back.
        if (p.host_pinned_bytes < n.experts)
            p.host_arena_bytes = std::min({room, n.experts, p.host_pinned_bytes +
                remaining(n.experts + 5 * GiB, p.host_pinned_bytes + layout.resident)});
        p.file_expert_bytes = remaining(cold, p.host_arena_bytes);
        if (p.host_pinned_bytes < std::min(cold, 2 * GiB)) refuse("At least 2 GiB of RAM have to be free for experts.");
        b.host_pinned += p.host_pinned_bytes;
    }
    // Snapshots of the recurrent state, which cannot be rolled back: one every 4096 tokens, the oldest replaced first.
    p.checkpoint_interval = 4096;
    const auto snapshots = ram <= 36 * GiB ? (p.state_bytes > 100 * MiB ? 2 : 1) * GiB : ram <= 72 * GiB ? 4 * GiB : 16 * GiB;
    if (p.state_bytes)
        p.checkpoint_slots = unsigned(std::min({Bytes(u.context + p.checkpoint_interval - 1) / p.checkpoint_interval,
            snapshots / p.state_bytes, remaining(host, fixed + p.host_arena_bytes) / p.state_bytes}));
    p.checkpoint_bytes = p.checkpoint_slots * p.state_bytes;
    b.host_weights = offloaded + p.host_arena_bytes;
    b.host_mapped = p.file_expert_bytes;
    out.host_weights = b.host_weights + b.host_mapped;
    out.runnable = !out.shortfall;

    const auto count = [](std::size_t i) { return std::to_string(i); };
    const auto gib = [](Bytes bytes) { return std::to_string((bytes + GiB / 2) / GiB) + " GiB"; };
    if (dual)
        out.rationale.emplace_back("Two GPUs share the layers: " + count(p.ranks[0].layers) + " run on GPU " + count(std::size_t(p.ranks[0].gpu)) +
            ", then " + count(p.ranks[1].layers) + " and the output head on GPU " + count(std::size_t(p.ranks[1].gpu)) + ".");
    else out.rationale.emplace_back("One GPU runs every layer.");
    if (!dual && devices.size() == 2 && alone) out.rationale.emplace_back("The second GPU stays unused: the model fits the first one, which is faster alone.");
    if (p.host_layers) out.rationale.emplace_back("The first " + count(p.host_layers) + " layers have no room in VRAM. The GPU reads them and their caches from RAM, which is much slower.");
    if (p.host_embedding) out.rationale.emplace_back("Token embeddings stay in RAM.");
    if (n.experts && layout.resident == n.experts) out.rationale.emplace_back("All experts are in VRAM.");
    else if (n.experts) out.rationale.emplace_back("About " + gib(layout.resident) + " of " + gib(n.experts) + " of experts are in VRAM, the most used ones. " +
        gib(p.host_pinned_bytes) + " are in pinned RAM, " + gib(p.host_arena_bytes - p.host_pinned_bytes) + " in ordinary RAM.");
    if (p.file_expert_bytes) out.rationale.emplace_back("About " + gib(p.file_expert_bytes) + " of experts have no room in memory. Steps that need one read it from the model file.");
    out.rationale.emplace_back(p.kv_q8 ? "Keys and values are stored in Q8_0." : "Keys and values are stored in FP16.");
    if (c.nextn) out.rationale.emplace_back("The draft layer of this file is not loaded.");
    if (layout.shortfall) out.rationale.emplace_back("Weights, context and buffers exceed the VRAM by " + std::to_string((layout.shortfall + MiB - 1) / MiB) + " MiB; reduce --ctx.");
    out.backend = std::move(p);
}

constexpr Bytes muse_draft_session = 384 * MiB; // Ring, taps and block buffers beside a GGUF target.

Bytes muse_draft_weights(const UserRequest& u) {
    return u.muse_drafter ? u.muse_drafter->gpu : u.draft_path.empty() ? 0 : u.draft_bytes;
}

// FITQ target. One GPU holds everything. Two GPUs share Q, gate, FFN and head rows at rotation block boundaries and each
// keep the rest, with the drafter on the large one.
void plan_muse_fitq(PlacementPlan& out, const WeightIndex& w, const UserRequest& u,
                    const CalibrationProfile* c, std::vector<const GpuInfo*> devices) {
    if (auto why = mg::fitq_unreadable(*w.fitq); !why.empty()) return refuse_file(out, std::move(why));
    const auto cfg = mg::fitq_config(*w.fitq);
    const bool draft = u.muse_drafter || !u.draft_path.empty();
    const Bytes kv_row = out.needs.kv_per_token / unsigned(cfg.n_layers);
    const auto kv_for = [&](unsigned context, unsigned batch) {
        return kv_row * (Bytes(cfg.n_swa_layers()) * std::min(context, unsigned(cfg.swa_window) + std::max(batch, 8u)) +
                         Bytes(cfg.n_global_layers()) * context);
    };
    MusePlan p;
    p.fitq = true;
    p.max_ctx = u.context;
    p.max_batch = std::min({u.max_batch ? u.max_batch : mg::kFitqMaxBatch, mg::kFitqMaxBatch, u.context});
    p.draft_vram_bytes = muse_draft_weights(u);
    if (u.max_batch > mg::kFitqMaxBatch)
        out.rationale.emplace_back("A FITQ target reads prompts in chunks of at most " + std::to_string(mg::kFitqMaxBatch) + " tokens.");
    if (devices.empty()) {
        const auto weights = mg::fitq_target_bytes(*w.fitq, cfg, mg::MuseTPPlan::make_single(cfg).rank[0]).gpu();
        out.shortfall = weights + p.draft_vram_bytes + mg::fitq_scratch_bytes(draft) + kv_for(u.context, p.max_batch);
        out.backend = p;
        return;
    }
    auto& b = out.budget;
    p.tp2 = devices.size() == 2;
    if (p.tp2) {
        std::swap(devices[0], devices[1]); // The small rank comes first.
        p.dev_small = devices[0]->hip_ordinal;
        p.ratio_small = dense_split_ratio(u, c, *devices[0], *devices[1]);
    }
    p.dev_large = devices.back()->hip_ordinal;
    for (const auto* gpu : devices) add_gpu(b, *gpu, u, 0);
    p.vram_reserve_large = b.gpu_reserve.back() + driver_margin;
    p.vram_reserve_small = p.tp2 ? b.gpu_reserve.front() + driver_margin : 0;
    const auto place = [&] {
        auto shards = mg::MuseTPPlan::make_single(cfg);
        if (p.tp2) {
            // FFN down has input rotation blocks of 512 columns.
            const int ff0 = mg::MuseTPPlan::make_tp2(cfg, p.ratio_small).rank[0].ff_count;
            shards = mg::MuseTPPlan::make_tp2(cfg, p.ratio_small, 0, (ff0 + 256) / 512 * 512);
        }
        for (std::size_t i = 0; i < devices.size(); ++i) {
            const bool large = i + 1 == devices.size();
            const auto bytes = mg::fitq_target_bytes(*w.fitq, cfg, shards.rank[i]);
            b.host_weights = bytes.host + (u.muse_drafter ? u.muse_drafter->host : 0);
            b.gpu_weights[i] = bytes.gpu() + (large ? p.draft_vram_bytes : 0);
            b.gpu_scratch[i] = mg::fitq_scratch_bytes(draft && large);
        }
    };
    const auto shortfall_at = [&](unsigned context, unsigned batch) {
        Bytes deficit = 0;
        for (std::size_t i = 0; i < devices.size(); ++i)
            deficit += remaining(b.gpu_weights[i] + b.gpu_scratch[i] + kv_for(context, batch), b.gpu_available[i]);
        return deficit;
    };
    place();
    if (p.tp2 && !u.muse_ratio_small && shortfall_at(u.context, p.max_batch)) {
        // The small GPU takes more of the model when the drafter or a long context fills the other one.
        const double usual = p.ratio_small;
        while (shortfall_at(u.context, p.max_batch) && p.ratio_small < 0.5) {
            p.ratio_small = std::min(0.5, p.ratio_small + 0.01);
            place();
        }
        if (shortfall_at(u.context, p.max_batch)) p.ratio_small = usual, place();
    }
    for (unsigned batch : {128u, 64u})
        if (batch < p.max_batch && shortfall_at(u.context, p.max_batch)) p.max_batch = batch;
    out.shortfall = shortfall_at(u.context, p.max_batch);
    std::fill(b.gpu_kv.begin(), b.gpu_kv.end(), kv_for(u.context, p.max_batch));
    for (unsigned low = 0, high = max_context(w) / 256; low < high;) {
        const auto mid = (low + high + 1) / 2;
        if (shortfall_at(mid * 256, p.max_batch)) high = mid - 1;
        else low = mid, p.fit_ctx = mid * 256;
    }
    out.rationale.emplace_back(p.tp2 ?
        "Muse-Glimmer FITQ on two GPUs shards Q, gate, FFN and head rows at rotation block boundaries. Each GPU keeps K, V, the O projection and a KV cache." :
        "Muse-Glimmer FITQ keeps all 52 layers, the head and the KV cache on one GPU. The BF16 embedding stays in host RAM.");
    if (p.tp2)
        out.rationale.push_back(std::string("Not runnable yet: ") + muse_fitq_plan_only + ".");
    if (draft)
        out.rationale.emplace_back("The DFlash-2 drafter takes " + std::to_string(p.draft_vram_bytes / MiB) +
                                   " MiB of GPU " + std::to_string(p.dev_large) + ", its buffers are part of the scratch.");
    if (out.shortfall)
        out.rationale.emplace_back("Muse-Glimmer FITQ exceeds the net VRAM budget by " + std::to_string((out.shortfall + MiB - 1) / MiB) +
            " MiB. " + (p.fit_ctx ? "Up to " + std::to_string(p.fit_ctx) + " tokens of context fit here." :
                                    "No context fits here: free VRAM or use a smaller drafter."));
    out.gpu_weights = std::accumulate(b.gpu_weights.begin(), b.gpu_weights.end(), Bytes{});
    out.host_weights = b.host_weights;
    out.runnable = !out.shortfall;
    out.backend = std::move(p);
}

void plan_muse(PlacementPlan& out, const WeightIndex& w, const UserRequest& u,
               const CalibrationProfile* c, std::vector<const GpuInfo*> devices) {
    if (w.fitq) return plan_muse_fitq(out, w, u, c, std::move(devices));
    if (refuse_formats(out, w, qx::reads_experts)) return;
    Bytes embd_bytes = 0; // token_embd.weight, of whatever format, at its size in the file. All of it stays in host RAM.
    for (const auto& t : w.tensors)
        if (t.name == "token_embd.weight") embd_bytes = std::min(w.bytes, t.bytes);
    MusePlan p;
    p.max_ctx = u.context;
    p.draft_vram_bytes = muse_draft_weights(u);
    const Bytes draft_session = u.muse_drafter || !u.draft_path.empty() ? muse_draft_session : 0;
    // Fused gate/up/SwiGLU prefill (~160 KiB/token scratch) lets single-GPU prefill run 512-token chunks.
    // Two GPUs overlap the halves of a batch with their exchange, and halves of 512 tokens hide more of it.
    const unsigned requested = std::min(u.max_batch ? u.max_batch : devices.size() == 2 ? 1024u : 512u, u.context);
    p.max_batch = requested;
    const unsigned n_layers = w.model.layers ? w.model.layers : 52u;
    const unsigned n_global = n_layers / 4u;
    const unsigned n_swa = n_layers - n_global;
    // SWA rings hold the 2048-token window plus one prefill chunk (MuseConfig::kv_cap).
    const auto kv_for = [&](unsigned batch) -> Bytes {
        return (Bytes(n_swa) * std::min(u.context, 2048u + std::max(batch, 8u)) + Bytes(n_global) * u.context) *
               (out.needs.kv_per_token / n_layers);
    };
    const auto scratch_for = [&](unsigned batch) -> Bytes {
        return out.needs.fixed_scratch + out.needs.scratch_per_batch_token * batch;
    };
    if (devices.empty()) {
        out.shortfall = w.bytes + p.draft_vram_bytes + draft_session + kv_for(p.max_batch) + scratch_for(p.max_batch);
        out.backend = p;
        return;
    }
    if (devices.size() == 2) {
        p.tp2 = true;
        std::swap(devices[0], devices[1]); // The TP2 backend stores the secondary rank first.
        p.dev_small = devices[0]->hip_ordinal;
        p.dev_large = devices[1]->hip_ordinal;
        p.ratio_small = dense_split_ratio(u, c, *devices[0], *devices[1]);
        out.rationale.emplace_back("Muse-Glimmer TP2 shards Q/gate/wo, FFN, and vocab at 256-element boundaries.");
    } else {
        p.tp2 = false;
        p.dev_small = -1;
        p.dev_large = devices[0]->hip_ordinal;
        out.rationale.emplace_back("Muse-Glimmer single-GPU mode keeps all 52 layers and the KV cache resident on one RDNA4 GPU.");
    }
    for (auto* gpu : devices) add_gpu(out.budget, *gpu, u, 0);
    // token_embd.weight stays in host RAM.
    const Bytes gpu_model_bytes = remaining(w.bytes, embd_bytes);
    if (p.tp2) {
        p.vram_reserve_small = out.budget.gpu_reserve[0] + driver_margin;
        p.vram_reserve_large = out.budget.gpu_reserve[1] + driver_margin;
        const Bytes replicated = std::min(gpu_model_bytes, Bytes(160) * MiB);
        const Bytes sharded = remaining(gpu_model_bytes, replicated);
        const auto share = [&] {
            const Bytes small_sh = static_cast<Bytes>(double(sharded) * p.ratio_small);
            out.budget.gpu_weights[0] = replicated + small_sh;
            out.budget.gpu_weights[1] = replicated + (sharded - small_sh) + p.draft_vram_bytes;
        };
        // The drafter with its buffers lives on the large GPU. Beside the cache of a long context there is no room for it
        // there, while the small GPU still has some: hand over more of the model.
        const Bytes drafter = p.draft_vram_bytes + draft_session;
        const auto fits = [&] {
            const Bytes buffers = kv_for(p.max_batch) + scratch_for(p.max_batch);
            const Bytes ff_small = static_cast<Bytes>(double(sharded) * p.ratio_small * 0.96); // As the backend cuts the FFN.
            return replicated + (sharded - ff_small) + drafter + buffers <= out.budget.gpu_available[1] &&
                   out.budget.gpu_weights[0] + buffers <= out.budget.gpu_available[0];
        };
        share();
        if (drafter && !u.muse_ratio_small && !fits()) {
            const double usual = p.ratio_small;
            while (!fits() && p.ratio_small < 0.5) {
                p.ratio_small = std::min(0.5, p.ratio_small + 0.01);
                share();
            }
            if (fits()) out.rationale.emplace_back("The smaller GPU takes more of the model than usual, to make room for the drafter on the other one.");
            else p.ratio_small = usual, share();
        }
    } else {
        p.vram_reserve_large = out.budget.gpu_reserve[0] + driver_margin;
        p.vram_reserve_small = 0;
        out.budget.gpu_weights[0] = gpu_model_bytes + p.draft_vram_bytes;
    }
    // The selector tables of a GGUF drafter stay in host RAM beside the embeddings.
    out.budget.host_weights = embd_bytes + (u.muse_drafter ? u.muse_drafter->host : 0);
    const auto price = [&] {
        Bytes deficit = 0;
        const Bytes kv = kv_for(p.max_batch);
        for (std::size_t i = 0; i < devices.size(); ++i) {
            out.budget.gpu_kv[i] = kv;
            out.budget.gpu_scratch[i] = scratch_for(p.max_batch) + (i + 1 == devices.size() ? draft_session : 0);
            deficit += remaining(out.budget.gpu_weights[i] + kv + out.budget.gpu_scratch[i],
                                 out.budget.gpu_available[i]);
        }
        return deficit;
    };
    out.shortfall = price();
    for (unsigned batch : {512u, 256u, 128u, 64u}) {
        if (!out.shortfall || batch >= p.max_batch) continue;
        p.max_batch = batch;
        out.shortfall = price();
    }
    if (out.shortfall && devices.size() == 1)
        out.rationale.emplace_back("Muse-Glimmer 30B exceeds one GPU's net VRAM budget by " +
            std::to_string((out.shortfall + MiB - 1) / MiB) +
            " MiB (display-shared GPU, large context or drafter). Use a headless 16GB GPU, dual-GPU TP2 or the FITQ checkpoint.");
    else if (out.shortfall)
        out.rationale.emplace_back("Muse-Glimmer TP2 exceeds a rank's net VRAM budget; reduce context or free VRAM.");
    if (u.muse_drafter && u.muse_drafter->fitq) out.rationale.push_back(std::string("Not runnable yet: ") + muse_fitq_plan_only + ".");
    // As budgeted: the embeddings and selector tables in host RAM, the replicated part of TP2 on both GPUs.
    out.gpu_weights = std::accumulate(out.budget.gpu_weights.begin(), out.budget.gpu_weights.end(), Bytes{});
    out.host_weights = out.budget.host_weights;
    out.runnable = !out.shortfall;
    out.backend = std::move(p);
}

// Standard dense decoders (llama / qwen2 / qwen3 / mistral). Single GPU keeps everything resident and moves
// token_embd to host RAM (one staged row per token) only when weights + KV + scratch do not fit; TP2 always
// stages token_embd from host and shards Q/KV heads, FFN columns and vocab rows by the small GPU's share.
void plan_generic_dense(PlacementPlan& out, const WeightIndex& w, const UserRequest& u,
                        const CalibrationProfile* c, std::vector<const GpuInfo*> devices) {
    GenericDensePlan p;
    p.max_ctx = u.context;
    p.max_batch = std::min(u.max_batch ? u.max_batch : 512u, u.context);
    runtime::DenseDecoderDesc d;
    try {
        d = dense_desc(w);
    } catch (const std::exception& e) {
        out.rationale.emplace_back(e.what());
        out.shortfall = w.bytes;
        out.backend = p;
        return;
    }
    if (devices.empty()) {
        out.shortfall = w.bytes + d.kv_bytes_per_token(d.n_head_kv) * u.context;
        out.backend = p;
        return;
    }
    std::optional<runtime::DenseTPPlan> tp;
    if (devices.size() == 2) {
        std::swap(devices[0], devices[1]); // The TP2 backend stores the secondary rank first.
        p.ratio_small = dense_split_ratio(u, c, *devices[0], *devices[1]);
        tp = runtime::DenseTPPlan::tp2(d, p.ratio_small);
        if (!tp) {
            out.rationale.emplace_back("Generic dense TP2 needs aligned head/FFN/vocab shards; using the primary GPU only.");
            devices.erase(devices.begin());
            p.ratio_small = 1.0;
        }
    }
    p.tp2 = tp.has_value();
    p.dev_large = devices.back()->hip_ordinal;
    p.dev_small = p.tp2 ? devices.front()->hip_ordinal : -1;
    for (auto* gpu : devices) add_gpu(out.budget, *gpu, u, 0);
    auto& b = out.budget;
    const auto tpp = tp.value_or(runtime::DenseTPPlan::single(d));
    // Single + tied: token lookup reads the resident output matrix, so token_embd costs nothing extra.
    const bool shared_embd = !p.tp2 && d.tied_output;
    const auto price = [&](unsigned batch, bool host_embd) {
        Bytes deficit = 0;
        for (std::size_t i = 0; i < devices.size(); ++i) {
            const auto& sh = tpp.rank[i];
            b.gpu_weights[i] = runtime::dense_rank_weight_bytes(d, sh, !host_embd && !shared_embd);
            b.gpu_kv[i] = d.kv_bytes_per_token(sh.kv_head_count) * u.context;
            b.gpu_scratch[i] = runtime::dense_fixed_scratch(d, sh) + runtime::dense_scratch_per_token(d, sh) * batch;
            deficit += remaining(b.gpu_weights[i] + b.gpu_kv[i] + b.gpu_scratch[i], b.gpu_available[i]);
        }
        return deficit;
    };
    const unsigned requested = p.max_batch;
    std::vector<std::pair<unsigned, bool>> tries; // (batch, host_embd), most preferred first
    for (unsigned batch : {requested, 256u, 128u, 64u}) {
        if (batch > requested || (!tries.empty() && batch == tries.back().first)) continue;
        if (!p.tp2 && !shared_embd) tries.emplace_back(batch, false);
        tries.emplace_back(batch, !shared_embd);
    }
    for (auto [batch, host] : tries) {
        p.max_batch = batch;
        p.host_embd = host;
        out.shortfall = price(batch, host);
        if (!out.shortfall) break;
    }
    if (p.tp2) {
        p.vram_reserve_small = b.gpu_reserve[0] + driver_margin;
        p.vram_reserve_large = b.gpu_reserve[1] + driver_margin;
        out.rationale.emplace_back(std::string("Generic dense TP2 shards ") + (tpp.kv_split ? "Q/KV heads" : "Q heads (replicated KV)") +
                                   ", FFN columns and vocab rows by the small GPU's bandwidth share.");
    } else {
        p.vram_reserve_large = b.gpu_reserve[0] + driver_margin;
        out.rationale.emplace_back("Generic dense single-GPU mode keeps every layer and the FP16 KV cache resident.");
    }
    if (p.host_embd)
        out.rationale.emplace_back("token_embd.weight stays in host RAM (one row staged per token) to fit VRAM.");
    if (out.shortfall)
        out.rationale.emplace_back("Generic dense weights + KV + scratch exceed VRAM by " +
                                   std::to_string((out.shortfall + MiB - 1) / MiB) + " MiB; reduce context or add a GPU.");
    b.host_weights = p.host_embd ? d.embd_bytes : 0;
    out.gpu_weights = std::accumulate(b.gpu_weights.begin(), b.gpu_weights.end(), Bytes{});
    out.host_weights = b.host_weights;
    out.runnable = !out.shortfall;
    out.backend = std::move(p);
}

void plan_nemochonk(PlacementPlan& out, const WeightIndex& w, const HardwareProfile& h,
                    const UserRequest& u, const std::vector<const GpuInfo*>& devices) {
    if (auto why = nc::unreadable(w); !why.empty()) return refuse_file(out, std::move(why));
    auto& n = out.needs;
    auto& b = out.budget;
    NemoChonkPlan p;
    const auto files = nc::expert_files(w, n.experts_per_layer);
    if (files.blocks && u.max_batch && u.max_batch < 64)
        throw std::invalid_argument("NemoChonk with experts that are not MXFP4 needs --batch of at least 64");
    p.max_ctx = u.context;
    const unsigned requested = std::min(u.max_batch ? u.max_batch : 2048u, u.context);
    p.max_batch = requested;
    const Bytes kv = n.kv_per_token * u.context;
    const auto* exact_env = std::getenv("MOFU_NEMO_EXACT");
    const auto* dense_env = std::getenv("MOFU_NEMO_DENSE");
    const bool exact = exact_env && *exact_env && std::atoi(exact_env) != 0;
    const bool bf16_dense = exact || (dense_env && std::string_view(dense_env) == "bf16");
    const bool mtp = !u.draft_path.empty();
    const bool dflash = !u.nemo_dflash_path.empty();
    const bool dual_gpu = devices.size() > 1 && !files.blocks;
    if (dflash && (exact || dual_gpu))
        throw std::invalid_argument("NemoChonk DFlash-2 currently requires single-GPU non-exact mode");
    const auto df2 = dflash ? nc::df2::DflashOptions::from_env() : nc::df2::DflashOptions{};
    const int verify_req = nc::verify_capacity_request();
    constexpr size_t kRecurrentLayers = 32, kConvChannels = 16896, kGdpFloats = 24 * 64 * 128, kVocab = 262144;
    constexpr size_t kArgmaxPerRow = 129, kMqaRow = size_t(nc::kMqaMaxSplits) * 16 * 258 * sizeof(float);
    constexpr size_t kMqaLayers = 8, kEmbd = 3072; // n.kv_per_token covers the 8 MQA layers (traits_nemochonk.cpp)
    const size_t recurrent_b = nc::recurrent_state_bytes(kRecurrentLayers, kConvChannels, kGdpFloats);
    const auto scratch_for = [&](unsigned batch) -> Bytes {
        const int cap = nc::verify_capacity(verify_req, mtp, dflash, df2.block, exact, batch, u.context, dual_gpu);
        const Bytes verify_b = Bytes(nc::verify_reserve_bytes(cap, exact, batch, recurrent_b, kVocab, kArgmaxPerRow, kMqaRow));
        // The DFlash-2 drafter: weights, caches and scratch, the very bytes the backend allocates.
        const Bytes dflash_b = dflash ? Bytes(nc::df2::dflash_vram_bytes(df2.quant, df2.head, df2.block, df2.full_cap(u.context),
                                                                         std::max(1u, std::min(batch, u.context)), kVocab)) : 0;
        // The native MTP draft (alone or beside DFlash-2): its MQA KV layer and hidden / activation rows, as the backend reserves.
        const Bytes mtp_b = mtp ? Bytes(nc::mtp_session_bytes(Bytes(n.kv_per_token / kMqaLayers) * u.context,
                                                              std::max(1u, std::min(batch, u.context)), kEmbd)) : 0;
        const Bytes route_bytes = files.blocks ? remaining(Bytes(batch) * n.active, 1024) * 768 * sizeof(float) : 0;
        return n.fixed_scratch + verify_b + dflash_b + mtp_b + route_bytes + n.scratch_per_batch_token * batch +
               Bytes(std::min(batch, 256u)) * u.context * sizeof(float);
    };
    Bytes scratch = scratch_for(p.max_batch);
    // Default Q8 split-plane dense packing compresses BF16 projections (~55% of BF16 n.dense),
    // freeing ~3.5 GiB on primary GPU for additional hot MXFP4 expert slots. The MTP draft's blk.40 comes from its own file.
    // Matrices that keep the blocks of the file take what they take there.
    const Bytes kept = bf16_dense || (dense_env && std::string_view(dense_env) == "q8") ? 0 : nc::dense_vram(w);
    const Bytes dense_vram = (kept ? kept : bf16_dense ? n.dense : (n.dense * 56 / 100)) + (mtp ? Bytes(nc::mtp_dense_bytes(bf16_dense)) : 0);
    Bytes min_required = dense_vram + kv + scratch;
    if (devices.empty()) {
        out.shortfall = min_required;
        out.backend = p;
        return;
    }
    add_gpu(b, *devices[0], u, 256 * MiB);
    p.vram_reserve_primary = b.gpu_reserve[0] + driver_margin;
    if (dual_gpu) {
        add_gpu(b, *devices[1], u, 3072 * MiB);
        p.vram_reserve_secondary = b.gpu_reserve[1] + driver_margin;
    }
    p.gpu_ids = b.gpu_ids;

    // Step prefill batch down automatically if primary VRAM is tight at long context.
    for (unsigned cand : {1024u, 512u, 256u}) {
        if (min_required <= b.gpu_available[0] || cand >= p.max_batch) continue;
        p.max_batch = cand;
        scratch = scratch_for(p.max_batch);
        min_required = dense_vram + kv + scratch;
    }

    b.gpu_kv[0] = kv;
    b.gpu_scratch[0] = scratch;
    b.gpu_weights[0] = dense_vram;
    out.shortfall = remaining(min_required, b.gpu_available[0]);
    const Bytes slots = files.blocks ? files.count * n.per_expert : n.experts; // Every slot has the size of the largest expert.
    Bytes cold = slots;
    if (!out.shortfall) {
        const Bytes free0 = b.gpu_available[0] - min_required;
        p.expert_cache_primary = n.per_expert ? (std::min(cold, free0) / n.per_expert * n.per_expert) : 0;
        b.gpu_weights[0] += p.expert_cache_primary;
        cold -= p.expert_cache_primary;

        if (dual_gpu) {
            b.gpu_scratch[1] = std::min(b.gpu_available[1], 128 * MiB);
            const Bytes free1 = remaining(b.gpu_available[1], b.gpu_scratch[1]);
            p.expert_cache_secondary = n.per_expert ? (std::min(cold, free1) / n.per_expert * n.per_expert) : 0;
            b.gpu_weights[1] = p.expert_cache_secondary;
            cold -= p.expert_cache_secondary;
        }
    }
    if (files.blocks) cold = Bytes(double(cold) / double(slots) * double(n.experts)); // As in the file.
    b.host_mapped = n.mapped;
    // Long inputs stream cold experts, straight from pinned RAM if there is enough. The file cache keeps the rest, so small PCs pin
    // nothing and others leave a reserve.
    const auto ram = std::min(h.total_ram, u.host_limit.value_or(h.total_ram));
    if (!out.shortfall && ram > 36 * GiB) {
        const auto free = h.commit_limit ? std::min(h.available_ram, h.available_commit) : h.available_ram;
        b.host_reserve = std::max(8 * GiB, ram / 8);
        p.expert_pin_bytes = std::min(slots, remaining(remaining(free, h.total_ram - ram), b.host_reserve));
        for (const auto* gpu : devices) p.expert_pin_bytes = std::min(p.expert_pin_bytes, wddm_pin_budget(h, *gpu, ram));
        if (u.pin_limit) p.expert_pin_bytes = std::min(p.expert_pin_bytes, *u.pin_limit);
        b.host_pinned = p.expert_pin_bytes;
        if (p.expert_pin_bytes)
            out.rationale.emplace_back("Up to " + std::to_string(p.expert_pin_bytes / MiB) + " MiB of experts are also pinned in RAM for long inputs.");
    }
    // Every expert outside VRAM is in RAM once, as a pinned copy or in the file cache.
    {
        const auto free = remaining(std::min(h.available_ram, u.host_limit ? remaining(h.available_ram, h.total_ram - ram) : h.available_ram), 4 * GiB);
        const auto absent = remaining(cold + 3 * GiB, free);
        if (!out.shortfall && absent >= GiB)
            out.rationale.emplace_back("About " + std::to_string((absent + GiB / 2) / GiB) + " GiB of experts have no room in memory. Steps that need one read it from the model file.");
    }
    out.gpu_weights = std::accumulate(b.gpu_weights.begin(), b.gpu_weights.end(), Bytes{});
    out.host_weights = cold + (n.mapped > n.experts ? n.mapped - n.experts : 0);
    out.runnable = !out.shortfall;
    out.rationale.emplace_back("NemoChonk keeps token_embd + cold experts mmap'd on host and fills spare GPU VRAM with hot experts.");
    if (files.blocks)
        out.rationale.emplace_back("These experts are not MXFP4: the GPU runs all of them and reads the cold ones from RAM." +
                                   std::string(devices.size() > 1 ? " They run on one GPU, so the second one stays idle." : ""));
    if (dual_gpu)
        out.rationale.emplace_back("Dual-GPU mode adds a secondary VRAM MXFP4 expert tier overlapped with primary GPU SSM/Attention.");
    if (out.shortfall)
        out.rationale.emplace_back("NemoChonk dense weights, KV and scratch exceed primary GPU VRAM.");
    out.backend = std::move(p);
}

// Inkling-2-Mini: a layer split, not a tensor split. The core (layers 6..17) runs three times per token, so its experts get
// VRAM first. What is left becomes a cache for the experts in use of the layers that run once.
void plan_inkling2(PlacementPlan& out, const WeightIndex& w, const HardwareProfile& h, const UserRequest& u,
                   const std::vector<const GpuInfo*>& devices) {
    if (!u.draft_path.empty()) throw std::invalid_argument("Inkling-2-Mini has no draft model");
    constexpr unsigned verify_rows = 8;           // Extra ring cells, for tokens that a draft may take back.
    constexpr Bytes least_experts = 512 * MiB;    // Below this nearly every expert would run on the CPU.
    constexpr Bytes staging = 2 * 64 * MiB;
    const auto cfg = inkling2::parse_config(w);
    const auto sizes = inkling2::validate_manifest(w, cfg);
    const auto& n = out.needs;
    auto& b = out.budget;
    Inkling2Plan p;
    p.max_ctx = u.context;
    p.kv_q8 = detail::inkling2_kv_q8();
    p.vocab = cfg.vocab_size;
    p.padded_vocab = cfg.padded_vocab;
    p.staging_bytes = staging;
    const auto layer_experts = [&](unsigned layer) { return sizes.per_expert[layer] * cfg.experts; };
    const bool dual = devices.size() == 2;
    if (dual) p.ranks = {{.first_layer = 0, .last_layer = cfg.loop_end},
                         {.first_layer = cfg.loop_end, .last_layer = cfg.layers, .output = true}};
    else p.ranks = {{.first_layer = 0, .last_layer = cfg.layers, .output = true}};

    // Everything but the experts, for one prefill batch.
    const auto price = [&](unsigned batch) {
        const auto cell = detail::inkling2_kv_cell(p.kv_q8);
        const Bytes conv = Bytes(cfg.conv_taps - 1) * 2 * (Bytes(cfg.kv_heads) * cfg.head_dim + cfg.hidden) * sizeof(float);
        p.max_batch = batch;
        p.ring_cells = std::min(u.context, cfg.window + batch + verify_rows);
        for (auto& r : p.ranks) {
            r.fixed_bytes = (r.first_layer ? 0 : sizes.input_norm) + (r.output ? sizes.head : 0);
            r.kv_bytes = r.conv_bytes = 0;
            for (auto i = r.first_layer; i < r.last_layer; ++i) {
                r.fixed_bytes += sizes.fixed[i];
                r.kv_bytes += cell * cfg.passes(i) * (cfg.full(i) ? u.context : p.ring_cells);
                r.conv_bytes += conv * cfg.passes(i);
            }
            r.scratch_bytes = n.fixed_scratch + n.scratch_per_batch_token * batch;
            // The state and up to three saved depth blocks cross from one GPU to the other.
            if (dual) r.scratch_bytes += Bytes(4) * cfg.hidden * sizeof(float) * batch;
        }
    };
    const auto base = [](const Inkling2Plan::Rank& r) { return r.fixed_bytes + r.kv_bytes + r.conv_bytes + r.scratch_bytes; };
    const auto core = [&](const Inkling2Plan::Rank& r) {
        Bytes bytes = 0;
        for (auto i = r.first_layer; i < r.last_layer; ++i) bytes += cfg.looped(i) ? layer_experts(i) : 0;
        return bytes;
    };
    const unsigned requested = std::min({u.max_batch ? u.max_batch : 256u, 1024u, u.context});
    if (devices.empty()) {
        price(requested);
        out.shortfall = base(p.ranks.front()) + least_experts;
        out.backend = std::move(p);
        return;
    }
    for (std::size_t i = 0; i < devices.size(); ++i) {
        add_gpu(b, *devices[i], u, devices[i]->drives_display ? 768 * MiB : 256 * MiB);
        // Display GPUs stay under 13/16 of total VRAM so WDDM compositing never pages; headless compute GPUs
        // follow the live DXGI WDDM budget (with 512 MiB headroom above).
        if (devices[i]->drives_display)
            b.gpu_available[i] = std::min(b.gpu_available[i], devices[i]->vram_total / 16 * 13);
        p.ranks[i].gpu = devices[i]->hip_ordinal;
        p.ranks[i].vram_reserve = b.gpu_reserve[i] + driver_margin;
    }
    // A smaller batch is better than core experts outside VRAM.
    std::vector<unsigned> batches{requested};
    for (unsigned smaller : {128u, 64u}) if (smaller < requested) batches.push_back(smaller);
    const auto fits = [&](unsigned batch, bool whole_core) {
        price(batch);
        for (std::size_t i = 0; i < p.ranks.size(); ++i)
            if (base(p.ranks[i]) + std::max(whole_core ? core(p.ranks[i]) : 0, least_experts) > b.gpu_available[i]) return false;
        return true;
    };
    const bool placed = std::ranges::any_of(batches, [&](unsigned batch) { return fits(batch, true); }) ||
                        std::ranges::any_of(batches, [&](unsigned batch) { return fits(batch, false); });
    if (p.max_batch < requested)
        out.rationale.emplace_back("Prefill batch reduced to " + std::to_string(p.max_batch) + " to leave room for experts.");

    bool core_resident = true;
    for (std::size_t i = 0; i < p.ranks.size(); ++i) {
        auto& r = p.ranks[i];
        out.shortfall += remaining(base(r) + least_experts, b.gpu_available[i]);
        Bytes room = remaining(b.gpu_available[i], base(r));
        const auto pin = [&](unsigned layer) {
            if (layer_experts(layer) > room) return false;
            room -= layer_experts(layer);
            r.pinned_bytes += layer_experts(layer);
            r.pinned_layers |= 1u << layer;
            return true;
        };
        std::vector<unsigned> waiting;
        for (auto l = r.first_layer; l < r.last_layer; ++l) if (cfg.looped(l) && !pin(l)) waiting.push_back(l);
        if (!waiting.empty()) core_resident = false; // The rest of the core gets the cache for itself.
        else {
            Bytes outer = 0;
            for (auto l = r.first_layer; l < r.last_layer; ++l) outer += cfg.looped(l) ? 0 : layer_experts(l);
            for (auto l = r.first_layer; l < r.last_layer; ++l)
                if (!cfg.looped(l) && !(outer <= b.gpu_available[i] - base(r) - core(r) && pin(l))) waiting.push_back(l);
        }
        unsigned small = 0, large = 0; // Experts that compete for the slots, by size.
        for (const auto l : waiting) {
            r.cached_layers |= 1u << l;
            (sizes.per_expert[l] == n.per_expert ? small : large) += cfg.experts;
        }
        // Every layer runs once per token: both sizes keep the same share of their experts.
        if (const Bytes all = small * n.per_expert + large * n.max_expert) {
            const auto take = [&](unsigned& slots, unsigned experts, Bytes size) {
                const auto more = unsigned(std::min<Bytes>(experts - slots, room / size));
                slots += more;
                room -= more * size;
            };
            r.q8_slots = unsigned(std::min<Bytes>(large, std::min(room, all) * large / all));
            if (r.q8_slots < cfg.active) r.q8_slots = 0;
            room -= r.q8_slots * n.max_expert;
            take(r.nvfp4_slots, small, n.per_expert);
            take(r.q8_slots, large, n.max_expert);
            r.cache_bytes = r.nvfp4_slots * n.per_expert + r.q8_slots * n.max_expert;
        }
        for (auto l = r.first_layer; l < r.last_layer; ++l) p.host_expert_bytes += r.pinned_layers >> l & 1 ? 0 : layer_experts(l);
        b.gpu_weights[i] = r.fixed_bytes + r.pinned_bytes + r.cache_bytes;
        b.gpu_kv[i] = r.kv_bytes + r.conv_bytes;
        b.gpu_scratch[i] = r.scratch_bytes;
    }
    if (!placed) {
        // Longest context with this batch: what the full layers of each GPU have room for.
        Bytes cells = u.context;
        for (std::size_t i = 0; i < p.ranks.size(); ++i) {
            const auto& r = p.ranks[i];
            Bytes per_cell = 0;
            for (auto l = r.first_layer; l < r.last_layer; ++l) per_cell += cfg.full(l) ? cfg.passes(l) * detail::inkling2_kv_cell(p.kv_q8) : 0;
            cells = std::min(cells, remaining(b.gpu_available[i], base(r) - per_cell * u.context + least_experts) / per_cell);
        }
        out.rationale.emplace_back("The fixed weights, the context and 512 MiB of experts exceed the VRAM budget. " +
                                   (cells >= 1024 ? "--ctx " + std::to_string(cells / 1024 * 1024) + " would fit." : std::string("No context fits.")));
    }

    b.host_reserve = 12 * GiB;
    // One GPU gets the experts outside VRAM from pinned RAM, if there is enough and each size has some slots.
    if (!dual && p.ranks[0].cached_layers && (p.ranks[0].pinned_layers | p.ranks[0].cached_layers) == (1u << cfg.layers) - 1) {
        const auto& r = p.ranks[0];
        Bytes records = 0, more = 0;
        int most[2] = {}, least[2] = {};
        bool slots = true;
        for (const bool nvfp4 : {true, false}) {
            int experts = 0;
            for (unsigned l = 0; l < cfg.layers; ++l)
                if (r.cached_layers >> l & 1 && (sizes.per_expert[l] == n.per_expert) == nvfp4) experts += int(cfg.experts);
            if (!experts) continue;
            const int held = int(nvfp4 ? r.nvfp4_slots : r.q8_slots);
            slots &= held >= 64;
            const auto bytes = nvfp4 ? n.per_expert : n.max_expert;
            most[!nvfp4] = runtime::ExpertResidency::most_records_for(experts, held, 24), least[!nvfp4] = runtime::ExpertResidency::records_for(experts, held, 24);
            records += Bytes(least[!nvfp4]) * bytes;
            more += Bytes(most[!nvfp4] - least[!nvfp4]) * bytes;
        }
        const auto ram = std::min(h.total_ram, u.host_limit.value_or(h.total_ram));
        const auto shared = devices[0]->wddm_shared_known && h.total_ram
                                ? Bytes(double(remaining(devices[0]->wddm_shared_budget, devices[0]->wddm_shared_usage)) * double(ram) / double(h.total_ram))
                                : default_mappable(ram);
        const auto free = std::min(h.available_ram, u.host_limit.value_or(h.available_ram));
        const auto ram_room = remaining(free, 4 * GiB + sizes.embedding);
        const auto unlimited = remaining(shared, 1536 * MiB);
        // --pin-limit counts the staging buffers too: all of this RAM is pinned.
        const auto mappable = std::min(unlimited, u.pin_limit.value_or(unlimited));
        p.gpu_cache = slots && records + staging <= std::min(mappable, ram_room);
        if (!p.gpu_cache && mappable < unlimited && slots && records + staging <= std::min(unlimited, ram_room))
            out.rationale.emplace_back("--pin-limit is below the " + std::to_string((records + staging + MiB - 1) / MiB) +
                                       " MiB of pinned RAM that the expert cache needs: experts outside VRAM run on the CPU.");
        if (p.gpu_cache) {
            // The same share of what is missing for both sizes.
            const auto copies = remaining(std::min(ram_for_copies(h, u), remaining(free, b.host_reserve)), staging + sizes.embedding);
            const auto room = std::min(remaining(mappable, staging), copies);
            const double share = more ? std::min(1.0, double(remaining(room, records)) / double(more)) : 0;
            p.nvfp4_records = unsigned(least[0] + int(share * (most[0] - least[0])));
            p.q8_records = unsigned(least[1] + int(share * (most[1] - least[1])));
            p.host_expert_bytes = p.nvfp4_records * n.per_expert + p.q8_records * n.max_expert;
            if (const auto wanted = std::min({records + more, remaining(unlimited, staging), copies}); room < wanted)
                out.rationale.emplace_back("--pin-limit keeps " + std::to_string(p.host_expert_bytes / MiB) + " MiB of experts in pinned RAM instead of " +
                                           std::to_string(wanted / MiB) + " MiB: experts that leave VRAM are copied back more often.");
        }
    }

    // The model file stays mapped. RAM has to hold the pages in use: the embedding and every expert that is not in VRAM.
    b.host_weights = sizes.embedding + p.host_expert_bytes;
    b.host_pinned = staging + (p.gpu_cache ? p.host_expert_bytes : 0);
    b.host_mapped = w.bytes;
    const auto free_ram = std::min(h.available_ram, u.host_limit.value_or(h.available_ram));
    if (const auto missing = remaining(b.host_weights + staging + b.host_reserve, free_ram)) {
        out.shortfall += missing;
        out.rationale.emplace_back("RAM is short by " + std::to_string((missing + MiB - 1) / MiB) +
                                   " MiB: experts outside VRAM have to stay in memory, with 12 GiB left for everything else.");
    }
    // Mapped pages need no commit, the staging buffers and the process itself do.
    if (h.commit_limit && h.available_commit < staging + 4 * GiB) {
        out.shortfall += staging + 4 * GiB - h.available_commit;
        out.rationale.emplace_back("Less than 4 GiB of commit is left; enlarge the page file or close programs.");
    }
    for (const auto* gpu : devices)
        if (wddm_pin_budget(h, *gpu, u.host_limit.value_or(0)) < staging) {
            out.shortfall += staging;
            out.rationale.emplace_back("Windows has no room for 128 MiB of pinned staging memory.");
            break;
        }

    out.gpu_weights = std::accumulate(b.gpu_weights.begin(), b.gpu_weights.end(), Bytes{});
    out.host_weights = b.host_weights;
    out.runnable = !out.shortfall;
    out.rationale.emplace_back(core_resident ? "All experts of the core (layers 6-17, three passes per token) stay in VRAM."
                                             : "The core (layers 6-17) does not fit in VRAM as a whole; its other experts share the cache.");
    for (const auto& r : p.ranks)
        if (r.cached_layers && core_resident)
            out.rationale.emplace_back("GPU " + std::to_string(r.gpu) + ": " + std::to_string(r.nvfp4_slots) + " NVFP4 and " +
                                       std::to_string(r.q8_slots) + " Q8_0 cache slots follow the experts in use of the other layers.");
    if (p.gpu_cache) out.rationale.emplace_back("Experts outside VRAM are in pinned RAM (" + std::to_string(p.host_expert_bytes / MiB) + " MiB) and move in when a token needs them.");
    else if (p.ranks[0].cached_layers) out.rationale.emplace_back("Experts outside VRAM run on the CPU.");
    if (dual) out.rationale.emplace_back("Layers 0-17 run on the first GPU, layers 18-23 and the output matrix on the second.");
    out.rationale.emplace_back(p.kv_q8 ? "Keys and values are stored in Q8_0, about half the size of FP16 (MOFU_INKLING_KV_Q8=0)."
                                       : "Keys and values are stored in FP16.");
    out.backend = std::move(p);
}

// Explicit TP2 split knobs mean the user asked for a two-GPU layout; automatic fallback must not drop it.
bool forces_split(std::string_view family, const UserRequest& u) {
    if (family == "muse-glimmer-30b" || family == "generic-dense") return u.muse_ratio_small.has_value();
    if (family == "gemma4-31b")
        return u.fitq || u.gemma_ff0_blocks != -1 || u.gemma_vocab0 != -1 ||
               u.gemma_swa_kv0 != -1 || u.gemma_glb_kv0 != -1;
    return false;
}

// One placement attempt on a fixed device list. `proto` carries the family, needs and CPU plan.
PlacementPlan plan_for_devices(const PlacementPlan& proto, const HardwareProfile& h, const CalibrationProfile* c,
                               const WeightIndex& w, const UserRequest& u,
                               const std::vector<const GpuInfo*>& devices) {
    PlacementPlan out;
    out.family = proto.family;
    out.needs = proto.needs;
    out.cpu = proto.cpu;
    out.rationale = proto.rationale;
    if (devices.empty()) out.rationale.emplace_back("No visible RDNA4 gfx1200/gfx1201 GPU.");
    else {
        out.rationale.emplace_back("GPU budgets use the lesser of HIP free VRAM and WDDM budget minus usage, "
                                   "less 256 MiB driver headroom and the per-GPU reserves.");
        for (const auto* g : devices)
            if (g->vram_others_known && g->vram_others >= 256 * MiB)
                out.rationale.emplace_back("GPU " + std::to_string(g->hip_ordinal) + ": other programs use " +
                                           std::to_string(g->vram_others / MiB) + " MiB of VRAM, which is left to them.");
        const auto forced = display_reserve_override();
        for (const auto* g : devices) {
            if (!g->drives_display) continue;
            const auto gpu_id = "Display GPU " + std::to_string(g->hip_ordinal);
            const auto reserve = std::to_string(display_reserve(*g, u) / MiB) + " MiB";
            if (forced)
                out.rationale.emplace_back(gpu_id + ": MOFU_DISPLAY_RESERVE_MIB reserves " + reserve + ".");
            else if (g->vram_others_known)
                out.rationale.emplace_back(gpu_id + ": reserving " + reserve + " for windows that open later.");
            else if (display_budget_live(*g))
                out.rationale.emplace_back(gpu_id + ": live DXGI WDDM budget/usage already cover the desktop; reserving " +
                                           reserve + " compositing headroom (1 GiB floor, or DWM + 512 MiB).");
            else
                out.rationale.emplace_back(gpu_id + ": DXGI WDDM budget unavailable; applying the 3 GiB display "
                                           "reserve floor (" + reserve + ").");
        }
    }
    if (out.family.starts_with("gemma4-")) plan_gemma(out, w, u, c, h, devices);
    else if (out.family.starts_with("deepseek")) plan_deepseek(out, w, h, u, devices);
    else if (qwen35_family(out.family)) plan_qwen35(out, w, h, u, c, devices);
    else if (out.family == "muse-glimmer-30b") plan_muse(out, w, u, c, devices);
    else if (out.family == "nemochonk-nano-95b") plan_nemochonk(out, w, h, u, devices);
    else if (out.family == "generic-dense") plan_generic_dense(out, w, u, c, devices);
    else if (out.family == "inkling-2-mini") plan_inkling2(out, w, h, u, devices);
    else plan_qwen4exp(out, w, h, u, devices);
    return out;
}
}

std::vector<int> recommended_gpu_order(const HardwareProfile& h, const CalibrationProfile* c) {
    std::vector<int> order;
    for (const auto* gpu : rank_gpus(h, c)) order.push_back(gpu->hip_ordinal);
    return order;
}

namespace {
PlacementPlan choose_plan(const HardwareProfile& h, const CalibrationProfile* c, const WeightIndex& w,
                          const UserRequest& u) {
    if (u.muse_ratio_small && !valid_split_ratio(*u.muse_ratio_small))
        throw std::invalid_argument("dense split ratio must be in [0.20, 0.50]");
    if (u.context > max_context(w)) throw std::invalid_argument(context_too_long(w, u.context));
    if (!u.context || u.max_batch > 4096 ||
        (u.threads && (!*u.threads || *u.threads > 128)) || u.prompt_tokens > u.context || u.draft_topk < 1 ||
        u.draft_topk > 64 || (u.primary && *u.primary < 0) || (u.secondary && *u.secondary < -1) ||
        (u.primary && u.secondary && *u.primary == *u.secondary))
        throw std::invalid_argument("invalid planner context, device selection or draft top-k");
    PlacementPlan out;
    out.family = detail::gemma_a4b(w.model) ? "gemma4-26b-a4b" : identify(w.model);
    if (out.family == "gemma4-31b" || out.family == "gemma4-26b-a4b") out.needs = needs_gemma(w);
    else if (out.family == "deepseek-v4.1-flash") out.needs = needs_deepseek(w);
    else if (qwen4exp_family(out.family)) out.needs = needs_qwen4exp(w);
    else if (qwen35_family(out.family)) out.needs = needs_qwen35(w);
    else if (out.family == "muse-glimmer-30b") out.needs = needs_muse(w);
    else if (out.family == "nemochonk-nano-95b") out.needs = needs_nemochonk(w);
    else if (out.family == "generic-dense") out.needs = needs_generic_dense(w);
    else if (out.family == "inkling-2-mini") {
        try {
            out.needs = needs_inkling2(w);
        } catch (const std::invalid_argument& e) { // Another quantization, for example.
            out.rationale.emplace_back(e.what());
            out.shortfall = w.bytes;
            out.backend = Inkling2Plan{};
            return out;
        }
    }
    else {
        out.rationale.emplace_back("The model shape does not have an RDNA4 planner.");
        return out;
    }
    out.cpu = choose_cpu(h, c, out.needs, u, qwen4exp_family(out.family) || out.family == "qwen35moe",
                         out.family == "nemochonk-nano-95b");
    const auto devices = select_gpus(h, c, u);
    // One card is what the Muse FITQ files are made for: a second one joins when the first is too small or on request.
    if (w.fitq && devices.size() == 2 && !u.secondary && !forces_split(out.family, u)) {
        auto single = plan_for_devices(out, h, c, w, u, {devices.front()});
        if (single.runnable) return single;
    }
    // The NemoChonk DFlash-2 drafter runs on one GPU: without an explicit second one, only the first is used.
    if (out.family == "nemochonk-nano-95b" && !u.nemo_dflash_path.empty() && devices.size() == 2 && !u.secondary) {
        auto single = plan_for_devices(out, h, c, w, u, {devices.front()});
        single.rationale.emplace_back("The DFlash-2 drafter runs on a single GPU; the second one stays unused.");
        return single;
    }
    auto first = plan_for_devices(out, h, c, w, u, devices);
    // Automatic selection only: an explicit --primary / --secondary, or a forced TP2 split, is never replaced.
    if (first.runnable || u.primary || u.secondary || devices.empty() || forces_split(out.family, u))
        return first;
    // A single GPU the first attempt already priced on its own is not retried.
    const int tried = first.budget.gpu_ids.size() == 1 ? first.budget.gpu_ids.front() : -1;
    std::optional<PlacementPlan> best;
    const GpuInfo* best_gpu = nullptr;
    const auto resident = [](const PlacementPlan& p) {
        return std::accumulate(p.budget.gpu_weights.begin(), p.budget.gpu_weights.end(), Bytes{});
    };
    // rank_gpus() orders by measured GEMV bandwidth, then gfx1201 over gfx1200, then net budget. The first
    // runnable GPU wins; a later GPU of the same speed class wins only with more VRAM-resident weights.
    for (const auto* gpu : rank_gpus(h, c)) {
        if (gpu->hip_ordinal == tried) continue;
        if (best_gpu && (gpu->arch.substr(0, 7) != best_gpu->arch.substr(0, 7) || gemv(c, *gpu) != gemv(c, *best_gpu)))
            continue;
        auto single = plan_for_devices(out, h, c, w, u, {gpu});
        if (!single.runnable || (best && resident(single) <= resident(*best))) continue;
        best = std::move(single);
        best_gpu = gpu;
    }
    if (!best) return first;
    best->rationale.insert(best->rationale.begin(),
        "Automatic placement fell back to single GPU " + std::to_string(best_gpu->hip_ordinal) +
        " because the initial selection did not fit" +
        (first.shortfall ? " (short by " + std::to_string((first.shortfall + MiB - 1) / MiB) + " MiB)." : std::string(".")));
    return std::move(*best);
}
void append_budget_notes(PlacementPlan& plan, const HardwareProfile& h, const UserRequest& u) {
    if (!plan.runnable) return;
    const auto& b = plan.budget;
    for (std::size_t i = 0; i < b.gpu_ids.size(); ++i) {
        const auto it = std::find_if(h.gpus.begin(), h.gpus.end(),
                                     [&](const GpuInfo& g) { return g.hip_ordinal == b.gpu_ids[i]; });
        if (it == h.gpus.end()) continue;
        const auto& gpu = *it;
        if (u.gpu_limit && i < b.gpu_available.size() && *u.gpu_limit > b.gpu_available[i]) {
            plan.rationale.push_back("GPU " + std::to_string(gpu.hip_ordinal) + ": --vram-limit " +
                std::to_string(*u.gpu_limit / MiB) + " MiB exceeds the free VRAM budget (" +
                std::to_string(b.gpu_available[i] / MiB) + " MiB) and did not bind.");
        }
        if (gpu.wddm_known && gpu.wddm_budget > 0 && i < b.gpu_weights.size() &&
            i < b.gpu_kv.size() && i < b.gpu_scratch.size()) {
            const Bytes planned = b.gpu_weights[i] + b.gpu_kv[i] + b.gpu_scratch[i];
            const Bytes existing = (gpu.vram_others_known ? gpu.vram_others : 0) + gpu.wddm_usage;
            const Bytes total = planned + existing;
            if (total > gpu.wddm_budget) {
                plan.rationale.push_back("GPU " + std::to_string(gpu.hip_ordinal) + ": planned VRAM (" +
                    std::to_string((total + MiB - 1) / MiB) + " MiB including existing use) exceeds Windows WDDM budget (" +
                    std::to_string(gpu.wddm_budget / MiB) + " MiB); Windows may page to RAM.");
            }
        }
    }
}
} // namespace

PlacementPlan make_plan(const HardwareProfile& h, const CalibrationProfile* c, const WeightIndex& w,
                        const UserRequest& u) {
    const auto describe = [&](PlacementPlan& p) {
        p.autotune = u.autotune;
        p.tensor_types = tensor_type_inventory(w);
        p.tensor_signature = tensor_type_signature(p.tensor_types);
    };
    const auto finish = [&](PlacementPlan& p) {
        append_budget_notes(p, h, u);
        describe(p);
    };
    auto plan = choose_plan(h, c, w, u);
    Bytes others = 0;
    for (const auto& gpu : h.gpus)
        if (gpu.vram_others_known) others = std::max(others, gpu.vram_others);
    if (plan.runnable || others < 512 * MiB) {
        finish(plan);
        return plan;
    }
    // Other programs have so much VRAM that the model does not fit beside them. Windows can still move theirs to RAM.
    auto alone = h;
    for (auto& gpu : alone.gpus) gpu.vram_others_known = false;
    auto crowded = choose_plan(alone, c, w, u);
    if (!crowded.runnable) {
        describe(plan);
        return plan;
    }
    crowded.crowds_others = true;
    crowded.rationale.insert(crowded.rationale.begin(), "Other programs use up to " + std::to_string(others / MiB) +
        " MiB of VRAM on one GPU, and the model does not fit beside them. It is loaded anyway and may be slow until they are closed.");
    finish(crowded);
    return crowded;
}
} // namespace rdna4
