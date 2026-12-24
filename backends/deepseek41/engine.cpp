#include "engine.hpp"
#include "gpu_kernels.hpp"
#include "platform.hpp"
#include "quant_types.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <map>
#include <future>
#include <memory>
#include <numeric>
#include <optional>
#include <system_error>
#include <thread>
#include <atomic>
#include <mutex>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace dsv41 {

namespace {

constexpr int kRouteTail = 32;  // floats behind x in d_x_/h_stage_x_: idx[16] then w[16]
constexpr unsigned kCoherentMapped = hipHostMallocMapped | hipHostMallocCoherent;

bool pre_router_graph_enabled() {
    const char* env = std::getenv("DSV41_PRE_ROUTER_GRAPH");
#ifdef _WIN32
    return (!env || std::strcmp(env, "0") != 0) && !std::getenv("DSV41_ATTN_REF");
#else
    return env && std::strcmp(env, "1") == 0 && !std::getenv("DSV41_ATTN_REF");
#endif
}

struct PostRouterOptions {
    bool ffn;
    bool y2;
    bool disabled = false;  // DSV41_POST_ROUTER_GRAPH=0 explicitly
};

PostRouterOptions post_router_options() {
    const char* env = std::getenv("DSV41_POST_ROUTER_GRAPH");
#ifdef _WIN32
    // Controlled A/B on Windows WDDM: direct coherent y2 read eliminates the post-sync
    // gpu_copy_f32 launch on the serial critical path (-0.6 ms avg / -0.85 ms p50), while
    // static cap-sized FFN graphs add overhead on sparse layers unless explicitly requested.
    if (!env) return {false, true};
#else
    if (!env) return {false, false};
#endif
    const bool both = std::strcmp(env, "1") == 0;
    return {both || std::strcmp(env, "ffn") == 0, both || std::strcmp(env, "y2") == 0, std::strcmp(env, "0") == 0};
}

struct VramBudgetError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

constexpr size_t kAllocationMargin = 64 * kMiB;
// Dual-GPU expert caches leave this much headroom above the reserve, so small allocations by
// other processes on a display GPU do not evict the whole cache.
constexpr size_t kEvictionHysteresis = 256 * kMiB;
// amdgpu updates its VRAM usage counter ~135 ms after a 10 GiB free; wait well past that.
constexpr int kEvictionPolls = 400;
constexpr auto kEvictionPollInterval = std::chrono::milliseconds(5);
constexpr double kGiB = 1024.0 * kMiB;
constexpr int kLoadThreads = 8; // parallel positional reads keep NVMe queue depth up

inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

#ifdef _WIN32
// DSV41_WIN_VRAM_TRACE=1 (read once): [VramTrace] lines at init milestones and around evictions.
bool win_vram_trace_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("DSV41_WIN_VRAM_TRACE");
        return env && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

// Non-negative integer environment value, or `fallback` when unset or malformed.
int win_env_int(const char* name, int fallback) {
    const char* env = std::getenv(name);
    if (!env || env[0] == '\0') return fallback;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v < 0 || v > std::numeric_limits<int>::max()) {
        std::fprintf(stderr, "[Engine] ignoring %s=%s (expected a non-negative integer)\n", name, env);
        return fallback;
    }
    return static_cast<int>(v);
}

// Finite environment value in [0, hi] (hi_open: [0, hi)), or the fallback when unset.
float win_env_unit_float(const char* name, float hi, bool hi_open, float fallback = 0.0f) {
    const char* env = std::getenv(name);
    if (!env || env[0] == '\0') return fallback;
    char* end = nullptr;
    const float v = std::strtof(env, &end);
    if (end == env || *end != '\0' || !std::isfinite(v) || v < 0.0f || (hi_open ? v >= hi : v > hi)) {
        std::fprintf(stderr, "[Engine] ignoring %s=%s (expected 0 <= value %s %g)\n", name, env, hi_open ? "<" : "<=",
                     static_cast<double>(hi));
        return 0.0f;
    }
    return v;
}

// Flushes queued work on `stream` to WDDM without waiting (hipStreamQuery submits the pending batch).
void win_kick_stream(hipStream_t stream) {
    const hipError_t e = hipStreamQuery(stream);
    if (e != hipSuccess && e != hipErrorNotReady) DSV41_HIP_CHECK(e);
}

// Index of the environment value in `names`, or `fallback` (with a note) when set to anything else.
template <size_t N>
int win_env_choice(const char* name, const char* const (&names)[N], int fallback) {
    const char* env = std::getenv(name);
    if (!env || env[0] == '\0') return fallback;
    for (size_t i = 0; i < N; ++i) {
        if (std::strcmp(env, names[i]) == 0) return static_cast<int>(i);
    }
    std::fprintf(stderr, "[Engine] ignoring %s=%s (expected", name, env);
    for (size_t i = 0; i < N; ++i) std::fprintf(stderr, "%s%s", i ? "|" : " ", names[i]);
    std::fprintf(stderr, "), using %s\n", names[fallback]);
    return fallback;
}

// RAM reserves shared by the Tier-2.5 CPU expert pool and the background expert warm-up.
constexpr uint64_t kGiBBytes = 1ull << 30;

uint64_t sat_sub_u64(uint64_t a, uint64_t b) {
    return a > b ? a - b : uint64_t{0};
}

uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

struct WinRamReserve {
    uint64_t physical_reserve = 0;   // max(32 GiB, total / 6) of available physical memory kept free
    uint64_t commit_reserve = 0;     // 16 GiB of commit headroom kept free
    uint64_t future_cache = 0;       // Engram row cache budget (grows lazily after init)
    uint64_t transient = 0;          // 2 GiB for transient allocations
};

WinRamReserve win_ram_reserve(const MEMORYSTATUSEX& ms, uint64_t engram_cache_bytes) {
    WinRamReserve r;
    r.physical_reserve = std::max<uint64_t>(32 * kGiBBytes, ms.ullTotalPhys / 6);
    r.commit_reserve = 16 * kGiBBytes;
    r.future_cache = engram_cache_bytes;
    r.transient = 2 * kGiBBytes;
    return r;
}

// Available physical memory above physical_reserve + future_cache + transient.
uint64_t win_physical_budget(const MEMORYSTATUSEX& ms, const WinRamReserve& r) {
    return sat_sub_u64(ms.ullAvailPhys, sat_add_u64(sat_add_u64(r.physical_reserve, r.future_cache), r.transient));
}

// Available commit above commit_reserve + future_cache + transient.
uint64_t win_commit_budget(const MEMORYSTATUSEX& ms, const WinRamReserve& r) {
    return sat_sub_u64(ms.ullAvailPageFile, sat_add_u64(sat_add_u64(r.commit_reserve, r.future_cache), r.transient));
}

// True when the base reserves are already breached (checked after each slab read / ~1 GiB of warm-up).
bool win_reserve_breached(const MEMORYSTATUSEX& ms, const WinRamReserve& r) {
    return ms.ullAvailPhys < r.physical_reserve || ms.ullAvailPageFile < r.commit_reserve;
}

bool win_memory_status(MEMORYSTATUSEX& ms) {
    ms = {};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) != 0;
}
#endif

void compute_rope_freqs_host(std::vector<float>& out, int rope_dim, float base,
                             int orig_ctx, float factor, float beta_fast, float beta_slow) {
    const int half = rope_dim / 2;
    out.resize(static_cast<size_t>(half));
    constexpr double kTwoPi = 6.283185307179586476925286766559;

    for (int i = 0; i < half; ++i) {
        double freq = std::pow(static_cast<double>(base), -2.0 * i / static_cast<double>(rope_dim));
        if (orig_ctx > 0 && factor > 1.0f) {
            auto corr = [&](double rot) {
                return (static_cast<double>(rope_dim) * std::log(static_cast<double>(orig_ctx) / (kTwoPi * rot))) /
                       (2.0 * std::log(static_cast<double>(base)));
            };
            double low  = std::max(std::floor(corr(beta_fast)), 0.0);
            double high = std::min(std::ceil(corr(beta_slow)), static_cast<double>(rope_dim - 1));
            double ramp = std::clamp((static_cast<double>(i) - low) / std::max(high - low, 1e-3), 0.0, 1.0);
            double smooth = 1.0 - ramp;
            freq = (freq / static_cast<double>(factor)) * (1.0 - smooth) + freq * smooth;
        }
        out[static_cast<size_t>(i)] = static_cast<float>(freq);
    }
}

} // namespace

Dsv41Engine::~Dsv41Engine() {
    shutdown();
}

void Dsv41Engine::shutdown() noexcept {
    ready_ = false;
    // Before the stages: a running Engram batch writes into GPU 0's pinned h_stage_eg_ buffers.
    stop_engram_worker();
    warm_stop_.store(true);
    if (warm_thread_.joinable()) warm_thread_.join();
    if (route_trace_) std::fclose(route_trace_);
    route_trace_ = nullptr;
    if (pregate_trace_) std::fclose(pregate_trace_);
    pregate_trace_ = nullptr;
    if (owns_peer_access_) {
        HipDeviceGuard guard(stages_[1]->info.device_id, std::nothrow);
        stages_[1]->drain();
        if (guard.ok()) (void)hipDeviceDisablePeerAccess(stages_[0]->info.device_id);
    }
    owns_peer_access_ = use_peer_ = false;
    for (auto& stage : stages_) {
        if (stage && stage->stager_) stage->stager_->stop();
    }
    // Unpublish the combined CPU pool first; the GpuStage destructors then join the PrefillStreamer workers
    // (CPU memcpy from Tier-2.5 / mmap into the pinned ring) and release Tier-2; only then are the Tier-2.5
    // slabs freed. Tier-2.5 is plain private memory: VirtualFree only, never hipHostUnregister.
    if (cpu_experts_) cpu_experts_->set_pinned_pool(nullptr, 0, 0);
    for (auto& stage : stages_) stage.reset();
#ifdef _WIN32
    cpu_exp_host_.clear();
    for (const auto& slab : cpu_exp_slabs_) os::free_large_pages(slab);
    cpu_exp_slabs_.clear();
    cpu_exp_bytes_ = 0;
    cpu_exp_count_ = 0;
#endif
    for (void* h : pf_host_regs_) (void)hipHostUnregister(h);
    pf_host_regs_.clear();
    boundary_host_.reset();
    cpu_experts_.reset();
    stage_count_ = 0;
}

Dsv41Engine::GpuStage::~GpuStage() {
    if (stager_) stager_->stop();
    drain();
    HipDeviceGuard guard(info.device_id, std::nothrow);
    stager_.reset();
    if (!guard.ok()) return;
    destroy_post_router_graphs();
    destroy_pre_router_graphs();
    for (auto& u : uploads_) {
        if (u.done) (void)hipEventDestroy(u.done);
        if (u.start) (void)hipEventDestroy(u.start);
    }
    streamer_.reset();
    if (prefill_warm_done_) (void)hipEventDestroy(prefill_warm_done_);
    if (ev_aux_start_) (void)hipEventDestroy(ev_aux_start_);
    if (ev_aux_done_) (void)hipEventDestroy(ev_aux_done_);
    if (stream_aux_) (void)hipStreamDestroy(stream_aux_);
    for (int s = 0; s < 2; ++s) {
        for (auto ev : {lane_ev_in_[s], lane_ev_done_[s], lane_ev_out_[s]}) {
            if (ev) (void)hipEventDestroy(ev);
        }
    }
    if (lane_in_) (void)hipStreamDestroy(lane_in_);
    if (lane_out_) (void)hipStreamDestroy(lane_out_);
    for (auto ev : pf_x_ready_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    pf_x_ready_.clear();
    for (auto ev : pf_x_batch_done_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    pf_x_batch_done_.clear();
    if (pf_x_done_) (void)hipEventDestroy(pf_x_done_);
    // pf_x_copy_ may alias pf_stream_ (destroyed below); destroy it only when it was created for the pipe.
    if (pf_x_copy_ && pf_x_copy_owned_) (void)hipStreamDestroy(pf_x_copy_);
    pf_x_copy_ = nullptr;
    if (upload_gate_) (void)hipEventDestroy(upload_gate_);
    if (upload_stream_) (void)hipStreamDestroy(upload_stream_);
    for (auto& ps : pf_slots_) {
        if (ps.done) (void)hipEventDestroy(ps.done);
    }
    if (pf_ready_) (void)hipEventDestroy(pf_ready_);
    for (auto ev : prof_post_done_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    prof_post_done_.clear();
#ifdef _WIN32
    if (win_probe_host_) (void)hipHostFree(win_probe_host_);
    win_probe_host_ = nullptr;
    win_probe_dev_ = nullptr;
#endif
    // Chain gate state (drain() above released any queued gate and synchronized stream_).
    win_chain_host_ = nullptr;
    win_chain_dev_ = nullptr;
    win_chain_buf_.reset();
    for (int i = 0; i < kMaxOffloadSlots; ++i) {
        if (off_gu_done_[i]) (void)hipEventDestroy(off_gu_done_[i]);
        if (off_dn_done_[i]) (void)hipEventDestroy(off_dn_done_[i]);
    }
    if (pf_stream_) (void)hipStreamDestroy(pf_stream_);
    // Include the streamer's private copy stream after its worker has stopped.
    if (!zc_slabs_.empty()) (void)hipDeviceSynchronize();
    for (const auto& slab : zc_slabs_) {
        (void)hipHostUnregister(slab.ptr);
        os::free_large_pages(slab);
    }
    zc_slabs_.clear();
    if (lane_upload_done_) (void)hipEventDestroy(lane_upload_done_);
    if (ev_sync_) (void)hipEventDestroy(ev_sync_);
    if (stream_) (void)hipStreamDestroy(stream_);
}

void Dsv41Engine::GpuStage::drain() noexcept {
    if (lane_chain_) lane_chain_->cancel();
    // DSV41_WIN_PRIMARY_CHAIN / OUTPUT_CHAIN: open any GPU gate still queued on stream_ so the syncs below never
    // wait for its timeout (a value already released is stored again; no effect).
    if (win_chain_host_) std::atomic_ref(win_chain_host_->y2_seq).store(win_chain_seq_, std::memory_order_release);
    HipDeviceGuard guard(info.device_id, std::nothrow);
    if (!guard.ok()) return;
    if (stream_) (void)hipStreamSynchronize(stream_);
    if (stream_aux_) (void)hipStreamSynchronize(stream_aux_);
    if (lane_in_) (void)hipStreamSynchronize(lane_in_);
    if (lane_out_) (void)hipStreamSynchronize(lane_out_);
    if (pf_x_copy_ && pf_x_copy_owned_) (void)hipStreamSynchronize(pf_x_copy_);  // else pf_stream_, below
    if (upload_stream_) (void)hipStreamSynchronize(upload_stream_);
    if (pf_stream_) (void)hipStreamSynchronize(pf_stream_);
}

void Dsv41Engine::GpuStage::destroy_pre_router_graphs() noexcept {
    for (const auto& graph : pre_router_graphs_) {
        if (graph.exec) (void)hipGraphExecDestroy(graph.exec);
    }
    pre_router_graphs_.clear();
    pre_router_graph_ready_ = false;
}

void Dsv41Engine::GpuStage::destroy_post_router_graphs() noexcept {
    for (const auto& graph : post_router_graphs_) {
        if (graph.exec) (void)hipGraphExecDestroy(graph.exec);
    }
    post_router_graphs_.clear();
    for (const auto& buckets : post_router_bucket_graphs_) {
        for (const auto& graph : buckets) {
            if (graph.exec) (void)hipGraphExecDestroy(graph.exec);
        }
    }
    post_router_bucket_graphs_.clear();
    for (const auto& split : post_split_graphs_) {
        if (split.res) (void)hipGraphExecDestroy(split.res);
        if (split.off) (void)hipGraphExecDestroy(split.off);
    }
    post_split_graphs_.clear();
    post_router_graph_ready_ = false;
    ffn_job_host_dev_ = nullptr;
    h_ffn_job_.reset();
    d_ffn_job_.reset();
}

size_t Dsv41Engine::GpuStage::available_vram() {
    size_t free_b = 0, total_b = 0;
    DSV41_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
#ifdef _WIN32
    if (engine_.stage_count_ == 2 || engine_.large_prefill_enabled()) {
        return win_budget_.available(free_b, fixed_bytes + expert_bytes_, info.device_id);
    }
#elif defined(__linux__)
    if (engine_.stage_count_ == 2) return linux_budget_.available(free_b);
#endif
    return free_b;
}

void Dsv41Engine::GpuStage::vram_trace(const char* phase) noexcept {
#ifdef _WIN32
    if (!win_vram_trace_enabled()) return;
    HipDeviceGuard guard(info.device_id, std::nothrow);
    if (!guard.ok()) return;
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
        (void)hipGetLastError();
        return;
    }
    const WinVramSnapshot s = win_budget_.snapshot(free_b, fixed_bytes + expert_bytes_, info.device_id);
    const auto mib = [](uint64_t b) { return static_cast<double>(b) / kMiB; };
    std::fprintf(stderr, "[VramTrace] GPU %d %s: hip_free=%.0f dxgi_budget=%.0f dxgi_usage=%.0f dxgi_avail=%.0f "
                         "eff=%.0f reserve=%.0f slots=%zu%s\n",
                 info.device_id, phase, mib(s.hip_free), mib(s.dxgi_budget), mib(s.dxgi_usage), mib(s.dxgi_avail),
                 mib(s.effective_avail), mib(reserve_bytes), num_vram_experts_, s.dxgi_valid ? "" : " (no DXGI)");
#else
    (void)phase;
#endif
}

void Dsv41Engine::GpuStage::require_vram(size_t allocation) {
    const size_t available = available_vram();
    if (available < allocation || available - allocation < reserve_bytes) {
        throw VramBudgetError("GPU " + std::to_string(info.device_id) + ": need " +
                              std::to_string((allocation + kMiB - 1) / kMiB) +
                              " MiB for fixed allocations after reserving " +
                              std::to_string(reserve_bytes / kMiB) + " MiB, available " +
                              std::to_string(available / kMiB) + " MiB before reserve");
    }
}

void Dsv41Engine::GpuStage::evict_experts() {
    if (stager_) stager_->stop();
    drain();
    paced_.slot = -1;
    stager_.reset();
    for (auto& u : uploads_) u.slot = -1;
    dyn_ = false;
    engine_.dyn_clear_pending(tier);
    num_vram_experts_ = 0;
    prefill_slots_.clear();
    prefill_lease_ = false;
    std::fill(vram_exp_ptr_.begin(), vram_exp_ptr_.end(), nullptr);
    expert_chunks_.clear();
    static_chunk_experts_.clear();
    expert_bytes_ = 0;
}

size_t Dsv41Engine::GpuStage::release_expert_memory(size_t bytes) {
    size_t live_chunks = 0;
    for (const auto& c : expert_chunks_) live_chunks += c.data() != nullptr;
    if (!dyn_) {
        if (static_chunk_experts_.empty() || live_chunks <= 1) {
            const size_t freed = expert_bytes_;
            evict_experts();
            return freed;
        }
        drain();
        size_t freed = 0;
        for (int c = static_cast<int>(expert_chunks_.size()) - 1; c >= 0 && freed < bytes; --c) {
            auto& chunk = expert_chunks_[static_cast<size_t>(c)];
            if (!chunk.data()) continue;
            for (const size_t gi : static_chunk_experts_[static_cast<size_t>(c)]) {
                if (vram_exp_ptr_[gi]) {
                    vram_exp_ptr_[gi] = nullptr;
                    if (num_vram_experts_ > 0) --num_vram_experts_;
                }
            }
            static_chunk_experts_[static_cast<size_t>(c)].clear();
            freed += chunk.bytes();
            expert_bytes_ -= chunk.bytes();
            chunk.reset();
        }
        if (expert_bytes_ == 0 && prefill_slots_.empty()) evict_experts();
        return freed;
    }
    if (live_chunks == 0 || (live_chunks == 1 && prefill_slots_.empty())) {
        const size_t freed = expert_bytes_;
        evict_experts();
        return freed;
    }
    // Readers and uploads of the released slots must be finished; publish the completed uploads.
    drain();
    dyn_publish_uploads();
    const size_t E = engine_.cfg_.n_routed_experts;
    lane_abandon_upload(); // a partly uploaded expert may sit in a released chunk; request it again later
    size_t freed = 0;
    for (int c = static_cast<int>(expert_chunks_.size()) - 1; c >= 0 && freed < bytes; --c) {
        auto& chunk = expert_chunks_[static_cast<size_t>(c)];
        if (!chunk.data()) continue;
        for (uint32_t l = 0; l < engine_.cfg_.num_hidden_layers; ++l) {
            for (int s = dyn_slots_.begin(l); s < dyn_slots_.end(l); ++s) {
                if (dyn_slot_chunk_[static_cast<size_t>(s)] != c) continue;
                const int32_t owner = dyn_slots_.owner(s);
                if (owner >= 0) vram_exp_ptr_[static_cast<size_t>(l) * E + static_cast<size_t>(owner)] = nullptr;
                if (owner != ExpertSlots::kDead) --num_vram_experts_; // counts slots, filled or not
                dyn_slots_.set_owner(s, ExpertSlots::kDead);
                dyn_slot_ptr_[static_cast<size_t>(s)] = nullptr;
            }
        }
        freed += chunk.bytes();
        expert_bytes_ -= chunk.bytes();
        chunk.reset();
    }
    if (expert_bytes_ == 0 && prefill_slots_.empty()) evict_experts();
    return freed;
}

void Dsv41Engine::check_vram_reserve(GpuStage& stage, size_t headroom) {
    const size_t reserve = stage.reserve_bytes + headroom;
    size_t available = stage.available_vram();
    if (available >= reserve) return;
    // After load, eviction would change which arithmetic path a frozen expert takes.
    if (ready_ && !opts_.vram_dynamic && stage.num_vram_experts_ != 0) {
        throw VramBudgetError("GPU " + std::to_string(stage.info.device_id) +
                              ": VRAM budget fell below reserve with frozen expert placement");
    }
    stage.vram_trace("before_eviction");
    // Every exit below (return or throw) logs the state after the eviction attempt.
    struct TraceAfter {
        GpuStage& stage;
        ~TraceAfter() { stage.vram_trace("after_eviction"); }
    } trace_after{stage};
    while (stage.num_vram_experts_ != 0) {
        const size_t target = stage.reserve_bytes + std::max(headroom, stage.expert_chunks_.size() > 1 ? kEvictionHysteresis : 0);
        const size_t freed = stage.release_expert_memory(target - available);
        std::fprintf(stderr, "[Engine] GPU %d: VRAM headroom %.0f MiB below reserve %.0f MiB, "
                     "released %.0f MiB of experts (%zu slots left)\n",
                     stage.info.device_id, static_cast<double>(available) / kMiB,
                     static_cast<double>(reserve) / kMiB, static_cast<double>(freed) / kMiB,
                     stage.num_vram_experts_);
        // The driver can report freed bytes through HIP before the platform's residency counter
        // catches up. Wait only after eviction, before submitting more work on this device.
        for (int attempt = 0; attempt < kEvictionPolls; ++attempt) {
            if (stage.available_vram() >= reserve) return;
            std::this_thread::sleep_for(kEvictionPollInterval);
        }
        available = stage.available_vram();
        if (available >= reserve) return;
    }
    if (stage.lane) {
        // The lane holds no dense state: keep decoding with GPU 0 and the CPU.
        if (!stage.reserve_warned_) {
            std::fprintf(stderr, "[Engine] GPU %d: expert lane empty, VRAM headroom %.0f MiB still below reserve\n",
                         stage.info.device_id, static_cast<double>(available) / kMiB);
        }
        stage.reserve_warned_ = true;
        return;
    }
    throw VramBudgetError("GPU " + std::to_string(stage.info.device_id) +
                          ": fixed allocations exceed the VRAM budget after reserve");
}

void Dsv41Engine::GpuStage::spin_sync_stream() {
    DSV41_HIP_CHECK(hipEventRecord(ev_sync_, stream_));
#ifdef _WIN32
    const hipError_t flushed = hipStreamQuery(stream_);
    if (flushed == hipSuccess) return;
    if (flushed != hipErrorNotReady) DSV41_HIP_CHECK(flushed);
#endif
    while (true) {
        hipError_t e = hipEventQuery(ev_sync_);
        if (e == hipSuccess) break;
        if (e != hipErrorNotReady) DSV41_HIP_CHECK(e);
        DSV41_CPU_PAUSE();
    }
}

void Dsv41Engine::GpuStage::wait_host_flag(uint32_t seq) {
    wait_host_flag_query();
    wait_host_flag_spin(seq);
}

void Dsv41Engine::GpuStage::wait_host_flag_query() {
#ifdef _WIN32
    const hipError_t flushed = hipStreamQuery(stream_);
    if (flushed != hipSuccess && flushed != hipErrorNotReady) DSV41_HIP_CHECK(flushed);
#endif
}

void Dsv41Engine::GpuStage::wait_host_flag_spin(uint32_t seq) {
    const auto flag = std::atomic_ref(*h_sync_flag_.as<uint32_t>());
    unsigned spins = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (flag.load(std::memory_order_acquire) < seq) {
        if (++spins % 1024 == 0 && std::chrono::steady_clock::now() >= deadline) {
            (void)hipStreamSynchronize(stream_);
            throw std::runtime_error("HIP decode host sync flag timed out");
        }
        DSV41_CPU_PAUSE();
    }
}

bool Dsv41Engine::init(const std::string& model_path, const EngineOptions& opts, std::string* err) {
    shutdown();
    opts_ = opts;
    if (!opts_.validate_gpu_options(err)) return false;
    if (const char* f = unsupported_contract_option(opts_)) {
        if (err) *err = std::string("EngineOptions::") + f + " is not implemented yet (keep the default)";
        return false;
    }
    // Offload copies straight from the mapping. It runs some CPU misses on GPU 0, so single-token decode
    // no longer matches the batch/prefill paths bit for bit (KLD ~0.015, greedy output with and without
    // speculative decoding can part after ~100 tokens); --strict keeps the bit-exact behavior.
    if (!opts_.mmap_experts || opts_.strict_decode) opts_.offload_now = 0;
#ifdef _WIN32
    // Windows WDDM hangs whole-file hipHostRegister past ~20-24 GiB when two GPUs are visible.
    // --prefetch needs whole-file registration (keep disabled); --offload-now uses a bounded
    // single-GPU Tier-2 pinned pool (hipHostRegisterMapped, default 12 GiB) for zero-copy offload.
    if (opts_.prefetch > 0) {
        if (err) *err = "--prefetch whole-file hipHostRegister is unsupported on Windows WDDM";
        return false;
    }
#endif
    if (opts_.max_context <= 0 || opts_.max_context == std::numeric_limits<int>::max() ||
        opts_.cpu_threads <= 0 || opts_.dyn_max_swaps < -1 || opts_.dyn_lane_swaps < 0 || opts_.lane_upload_kib == 0 ||
        !(opts_.dyn_decay > 0.0f && opts_.dyn_decay <= 1.0f)) {
        if (err) *err = "invalid context size, CPU thread count, or promotion settings";
        return false;
    }
    engram_row_cache_.clear();
    warm_stop_.store(false);
    try {
        ready_ = init_impl(model_path, err);
        if (ready_) {
            take_placement_snapshot();
            return true;
        }
    } catch (const std::exception& e) {
        if (err) *err = e.what();
    }
    shutdown();
    return false;
}

bool Dsv41Engine::init_impl(const std::string& model_path, std::string* err) {
    const double t0 = now_sec();
    stage_count_ = opts_.gpu_ids.size() == 2 ? 2 : 1;
    expert_mode_ = opts_.resolved_dual_mode() == DualMode::Expert;
    compute_stages_ = expert_mode_ ? 1 : stage_count_;
    for (int i = 0; i < stage_count_; ++i) {
        const int id = opts_.gpu_ids.empty() ? opts_.gpu_id : opts_.gpu_ids[i];
        auto info = init_hip_device(id, err);
        if (info.device_id < 0) return false;
        stages_[i] = std::make_unique<GpuStage>(*this, std::move(info), opts_.reserve_bytes(i));
        auto& stage = *stages_[i];
        stage.tier = i;
        stage.lane = expert_mode_ && i == 1;
        HipDeviceGuard guard(id);
        DSV41_HIP_CHECK(hipStreamCreateWithFlags(&stage.stream_, stage_count_ == 2 ? hipStreamNonBlocking : hipStreamDefault));
        DSV41_HIP_CHECK(hipEventCreateWithFlags(&stage.ev_sync_, hipEventDisableTiming));
#ifdef _WIN32
        // The trace reads DXGI on single-GPU decode too; available_vram() still uses it only in the modes above.
        if (stage_count_ == 2 || large_prefill_enabled() || win_vram_trace_enabled()) {
            stage.win_budget_.init(stage.info.luid, stage.info.node_mask);
        }
#elif defined(__linux__)
        if (stage_count_ == 2) stage.linux_budget_.init(stage.info.pci_address);
#endif
        const auto& gpu = stage.info;
        std::fprintf(stderr, "[Engine] GPU %d: %s (%s, CUs=%d, wave=%d, PCI=%s, free=%.2f/%.2f GiB, reserve=%zu MiB)%s\n",
                     id, gpu.name.c_str(), gpu.gcn_arch.c_str(), gpu.multiprocessor_count, gpu.warp_size,
                     gpu.pci_address.c_str(), static_cast<double>(gpu.free_vram) / kGiB,
                     static_cast<double>(gpu.total_vram) / kGiB, stage.reserve_bytes / kMiB,
                     stage.lane ? " expert lane" : "");
        stage.vram_trace("initial");
    }

    if (opts_.batch_capacity < 1 || opts_.batch_capacity > kMaxTokenBatch) {
        if (err) *err = "batch capacity is out of range";
        return false;
    }
    if (opts_.prefill_capacity < 0 || opts_.prefill_capacity > kMaxPrefillLogical ||
        opts_.prefill_tile < 1 || opts_.prefill_tile > kMaxPrefillChunk ||
        opts_.prefill_wmma < 0 || opts_.prefill_wmma > 2) {
        if (err) *err = "prefill capacity is out of range";
        return false;
    }
    if (large_prefill_enabled() && opts_.prefill_stream && (opts_.mmap_experts || !opts_.lazy_experts) &&
        (opts_.stream_group < 1 || opts_.stream_host_slots < 2 || opts_.stream_device_slots < 2 ||
         !std::isfinite(opts_.stream_gbps) || opts_.stream_gbps <= 0 ||
         !std::isfinite(opts_.stream_cpu_expert_us) || opts_.stream_cpu_expert_us < 0 ||
         !std::isfinite(opts_.stream_cpu_route_us) || opts_.stream_cpu_route_us < 0)) {
        if (err) *err = "invalid prefill streaming parameters";
        return false;
    }
    if (!gguf_.open(model_path, {}, err) || !cfg_.parse_from_gguf(gguf_, err) ||
        !cfg_.validate_tensors(gguf_, err)) return false;
    if (opts_.experts_per_tok < 0 || static_cast<uint32_t>(opts_.experts_per_tok) > cfg_.num_experts_per_tok) {
        if (err) *err = "requested experts per token exceed the model limit";
        return false;
    }
    // Engram row cache limit (before the Tier-2.5 budget, which reserves RAM for it). Linux: 262144 rows.
    engram_cache_max_rows_ = cfg_.engram.present ? size_t{262144} : size_t{0};
#ifdef _WIN32
    engram_cache_budget_bytes_ = 0;
    if (cfg_.engram.present) {
        // DSV41_ENGRAM_CACHE_MIB: unset = 1024 MiB with >= 120 GiB RAM, else 256 MiB (also when the
        // memory query fails); 0 disables the cache. Rows are budgeted at head_dim floats + 128 B
        // (key, vector object, map node, allocator overhead: an estimate, not a hard process limit).
        MEMORYSTATUSEX ms{};
        const bool have_mem = win_memory_status(ms);
        uint64_t cache_mib = (have_mem && ms.ullTotalPhys >= 120 * kGiBBytes) ? 1024 : 256;
        if (const char* env = std::getenv("DSV41_ENGRAM_CACHE_MIB"); env && env[0] != '\0') {
            char* end = nullptr;
            const double v = std::strtod(env, &end);
            // Upper bound keeps v * 2^20 well inside uint64_t / size_t (1 TiB of rows).
            if (end == env || *end != '\0' || !std::isfinite(v) || v < 0.0 || v > 1048576.0) {
                std::fprintf(stderr, "[Engine] ignoring DSV41_ENGRAM_CACHE_MIB=%s (expected 0..1048576 MiB), "
                                     "using %llu MiB\n", env, static_cast<unsigned long long>(cache_mib));
            } else {
                cache_mib = static_cast<uint64_t>(v);
            }
        }
        const size_t payload = static_cast<size_t>(cfg_.engram.head_dim) * sizeof(float);
        const size_t estimated_row_bytes = payload + 128;
        engram_cache_budget_bytes_ = static_cast<size_t>(cache_mib << 20);
        engram_cache_max_rows_ = engram_cache_budget_bytes_ / estimated_row_bytes;
        std::fprintf(stderr, "[Engine] Engram cache: %llu MiB, hd=%u, estimated_row=%zu B, max_rows=%zu%s\n",
                     static_cast<unsigned long long>(cache_mib), static_cast<unsigned>(cfg_.engram.head_dim),
                     estimated_row_bytes, engram_cache_max_rows_, engram_cache_max_rows_ ? "" : " (disabled)");
    }
#endif
#ifdef _WIN32
    // Phase-8 DSV41_EXP_PRUNE_* overrides the Windows launch preset's tail-skip settings.
    // TAU sets the ratio only when --tail-skip left it 0; MAX_DROP sets max_skip only when it still has the default
    // (an explicit --tail-skip-max equal to the default cannot be told apart and is overridden); MASS_CAP caps the
    // skipped weight share; FINAL_CPU_ONLY (prefill) prunes only routes still on the CPU after streaming.
    {
        const bool balanced = opts_.win_balanced_preset;
        const float tau = win_env_unit_float("DSV41_EXP_PRUNE_TAU", 1.0f, true, balanced ? 0.10f : 0.0f);
        const int max_drop = win_env_int("DSV41_EXP_PRUNE_MAX_DROP", balanced ? 1 : 0);
        const float mass_cap = win_env_unit_float("DSV41_EXP_PRUNE_MASS_CAP", 1.0f, false, balanced ? 0.10f : 0.0f);
        const bool final_cpu_only = win_env_int("DSV41_EXP_PRUNE_FINAL_CPU_ONLY", balanced ? 1 : 0) != 0;
        if (tau > 0.0f && opts_.tail_skip.ratio == 0.0f) opts_.tail_skip.ratio = tau;
        if (max_drop > 0 && opts_.tail_skip.max_skip == TailSkipPolicy{}.max_skip) opts_.tail_skip.max_skip = max_drop;
        if (mass_cap > 0.0f) opts_.tail_skip.mass_cap = mass_cap;
        win_prune_final_cpu_only_ = final_cpu_only;
        // Phase-9 DSV41_EXP_PRUNE_LAYER_SPEC (default empty = off): per-layer ratio / mass_cap, seeded from the ratio /
        // mass_cap above for unlisted layers (tail_skip.hpp parse_tail_skip_layer_spec). Malformed specs are ignored.
        if (const char* spec = std::getenv("DSV41_EXP_PRUNE_LAYER_SPEC"); spec && spec[0] != '\0') {
            if (parse_tail_skip_layer_spec(spec, opts_.tail_skip)) {
                const auto& ts = opts_.tail_skip;
                const int layers = static_cast<int>(std::min<uint32_t>(cfg_.num_hidden_layers, TailSkipPolicy::kMaxLayers));
                int active = 0;
                float lo = 1.0f, hi = 0.0f;
                for (int l = 0; l < layers; ++l) {
                    const float r = ts.layer_ratio[static_cast<size_t>(l)];
                    active += r > 0.0f ? 1 : 0;
                    lo = std::min(lo, r);
                    hi = std::max(hi, r);
                }
                std::fprintf(stderr, "[Engine] DSV41_EXP_PRUNE_LAYER_SPEC=%s: %d/%d layers prune (ratio %.3f..%.3f), "
                                     "max_skip=%d\n", spec, active, layers, layers ? lo : 0.0f, hi, ts.max_skip);
                if (cfg_.num_hidden_layers > static_cast<uint32_t>(TailSkipPolicy::kMaxLayers)) {
                    std::fprintf(stderr, "[Engine] DSV41_EXP_PRUNE_LAYER_SPEC: layers >= %d use the global ratio %.3f\n",
                                 TailSkipPolicy::kMaxLayers, ts.ratio);
                }
            } else {
                std::fprintf(stderr, "[Engine] ignoring malformed DSV41_EXP_PRUNE_LAYER_SPEC=%s "
                                     "(expected A[-B]:tau[/cap], *:tau[/cap] or only:A[-B]:tau[/cap], comma-separated, "
                                     "0 <= tau < 1, 0 <= cap <= 1)\n", spec);
            }
        }
        if (tau > 0.0f || max_drop > 0 || mass_cap > 0.0f || final_cpu_only) {
            std::fprintf(stderr, "[Engine] DSV41_EXP_PRUNE_*: tail skip ratio=%.3f max_skip=%d mass_cap=%.3f "
                                 "final_cpu_only=%d%s\n", opts_.tail_skip.ratio, opts_.tail_skip.max_skip,
                         opts_.tail_skip.mass_cap, final_cpu_only ? 1 : 0,
                         opts_.tail_skip.enabled() ? "" : " (inactive: ratio 0)");
        }
    }
#endif
    if (!(opts_.tail_skip.ratio >= 0.0f && opts_.tail_skip.ratio < 1.0f) ||
        (opts_.tail_skip.ratio > 0.0f && opts_.tail_skip.max_skip < 1)) {
        if (err) *err = "tail skip needs 0 <= ratio < 1 and at least one skip per layer";
        return false;
    }
    if (opts_.tail_skip.enabled()) {
        std::fprintf(stderr, "[Engine] tail skip: CPU experts below %.3f of the routed weight, up to %d per layer%s%s\n",
                     opts_.tail_skip.ratio, opts_.tail_skip.max_skip,
                     opts_.tail_skip.renormalize ? ", renormalized" : "",
                     opts_.tail_skip.has_layer_spec ? " (per-layer ratio / mass_cap override this)" : "");
    }
    if (!load_expert_layout(err) || !load_dense_weights(err)) return false;
    for (int i = 0; i < stage_count_; ++i) stages_[i]->vram_trace("after_dense");

    std::array<size_t, 2> budget{};
    std::array<int, 2> slot_limit{opts_.max_vram_experts, opts_.max_vram_experts};
    std::array<size_t, 2> capacity{};
    for (int i = 0; i < stage_count_; ++i) {
        auto& stage = *stages_[i];
        HipDeviceGuard guard(stage.info.device_id);
        const size_t prefill_bytes = stage.prefill_scratch(false);
        const size_t lane_headroom = prefill_bytes && stage.lane ? kPrefillLaneHeadroom : 0;
        if (stage.lane) {
            stage.require_vram(stage.lane_scratch(false) + prefill_bytes + kAllocationMargin + lane_headroom);
            stage.fixed_bytes += stage.lane_scratch(true);
        } else {
            if (stage_count_ == 2 || prefill_bytes) {
                const size_t remaining = stage.kv_and_scratch(stage.first_layer, stage.end_layer, false);
                stage.require_vram(remaining + prefill_bytes + kAllocationMargin);
            }
            stage.build_rope_freqs();
            stage.fixed_bytes += stage.kv_and_scratch(stage.first_layer, stage.end_layer, true);
        }
        stage.fixed_bytes += stage.prefill_scratch(true);
        if (prefill_bytes) {
            std::fprintf(stderr, "[Engine] GPU %d: prefill workspace %.1f MiB\n",
                         stage.info.device_id, static_cast<double>(prefill_bytes) / kMiB);
        }
        stage.gpu_iq_tables_.init();
        if (stage.lane && opts_.lane_chain && opts_.fuse_kernels) {
            std::vector<IqLaneLayer> chain_layers;
            for (const auto& le : exp_layout_) {
                if (le.gate_type != le.up_type || !IqLaneChain::supports(le.gate_type) ||
                    !IqLaneChain::supports(le.down_type)) break;
                chain_layers.push_back({le.gate_type, le.down_type, le.gate_bytes, le.gate_bytes + le.up_bytes});
            }
            if (chain_layers.size() == exp_layout_.size()) {
                stage.lane_chain_ = std::make_unique<IqLaneChain>();
                const int k = opts_.experts_per_tok ? opts_.experts_per_tok : cfg_.num_experts_per_tok;
                try {
#ifdef _WIN32
                    constexpr unsigned kLaneWaitMs = 50; // absorb occasional cold Engram NTFS reads while staying well under WDDM TDR
#else
                    constexpr unsigned kLaneWaitMs = 25;
#endif
                    stage.lane_chain_->init(chain_layers, k, cfg_.moe_intermediate_size, cfg_.hidden_size,
                                             cfg_.swiglu_limit, stage.gpu_iq_tables_, stage.lane_x_dev_,
                                             stage.lane_y_dev_, stage.d_x_.as<float>(), stage.d_sh_act_.as<float>(),
                                             stage.d_y_.as<float>(), kLaneWaitMs);
                    DSV41_HIP_CHECK(hipEventCreateWithFlags(&stage.lane_upload_done_, hipEventDisableTiming));
                    std::fprintf(stderr, "[Engine] GPU %d: pre-enqueued decode expert lane\n", stage.info.device_id);
                } catch (const HipError& e) {
                    // Mapped coherent mailboxes, wall clocks, and graph capture vary by driver (WDDM).
                    std::fprintf(stderr, "[Engine] GPU %d: lane chain unavailable (%s), using legacy expert lane\n",
                                 stage.info.device_id, e.what());
                    stage.lane_chain_.reset();
                    (void)hipGetLastError();
                }
            } else {
                std::fprintf(stderr, "[Engine] GPU %d: using legacy expert lane for this quantization layout\n",
                             stage.info.device_id);
            }
        }
        const size_t available = stage.available_vram();
        // Dual-GPU caches keep a band above the reserve for other processes on a display GPU; in
        // expert mode GPU 0 drives no display and its cache can release memory in rounds.
        size_t margin = prefill_bytes ? kAllocationMargin : 0;
        if (stage_count_ == 2) margin = kAllocationMargin + (expert_mode_ && i == 0 ? 0 : kEvictionHysteresis);
        const size_t after_reserve = available > stage.reserve_bytes ? available - stage.reserve_bytes : 0;
        if (stage_count_ == 2) check_vram_reserve(stage);
        budget[i] = after_reserve > margin ? after_reserve - margin : 0;
        // Estimate the stage's slot capacity using the same layer sizes as the allocator.
        size_t bytes_per_round = 0;
        for (int l = stage.first_layer; l < stage.end_layer; ++l) {
            const auto& e = exp_layout_[l];
            bytes_per_round += align_up(e.gate_bytes + e.up_bytes + e.down_bytes, 256);
        }
        capacity[i] = std::min<size_t>(cfg_.n_routed_experts, budget[i] / bytes_per_round) *
                      (stage.end_layer - stage.first_layer);
    }
    if (stage_count_ == 2) {
        if (!expert_mode_) init_transfer();
        const size_t total = capacity[0] + capacity[1];
        if (opts_.max_vram_experts > 0 && total > static_cast<size_t>(opts_.max_vram_experts)) {
            slot_limit[0] = static_cast<int>(opts_.max_vram_experts * capacity[0] / total);
            slot_limit[1] = opts_.max_vram_experts - slot_limit[0];
        }
    }

    for (int i = 0; i < stage_count_; ++i) {
        auto& stage = *stages_[i];
        HipDeviceGuard guard(stage.info.device_id);
        const GpuStage* exclude = stage.lane ? stages_[0].get() : nullptr;
        if (!stage.load_vram_hot_experts(budget[i], slot_limit[i], exclude, err)) return false;
        stage.vram_trace("after_hot_cache");
        if (stage_count_ == 2) check_vram_reserve(stage);
    }
#ifdef _WIN32
    // Multi-CCD Windows hosts (e.g. dual-CCD 16C EPYC/Ryzen X3D) have ~1.5x+ memory bandwidth and 2x
    // AVX-512 compute over the single-CCD 8C default (230, 58 us). Auto-tune untouched prefill cost
    // defaults so the GPU streamer and CPU experts stay balanced without manual --stream-cpu-us.
    if (detail::win32_l3_domain_count() > 1 && opts_.stream_cpu_expert_us == 230.0 &&
        opts_.stream_cpu_route_us == 58.0) {
        opts_.stream_cpu_expert_us = 150.0;
        opts_.stream_cpu_route_us = 30.0;
        std::fprintf(stderr, "[Engine] Windows multi-CCD prefill CPU cost: %.1f us/expert, %.1f us/route\n",
                     opts_.stream_cpu_expert_us, opts_.stream_cpu_route_us);
    }
#endif
    if (opts_.vram_dynamic) {
        dyn_score_.assign(static_cast<size_t>(cfg_.num_hidden_layers) * cfg_.n_routed_experts, 0.0f);
        dyn_pending_.assign(dyn_score_.size(), 0);
        dyn_inc_ = 1.0f;
    }

    const auto init_cpu_experts = [&] {
        CpuExpertsOptions ce_opts{};
        ce_opts.num_threads = opts_.cpu_threads;
        ce_opts.mmap_experts = opts_.mmap_experts;
        ce_opts.lazy_load = opts_.lazy_experts;
        ce_opts.lazy_cache_mb = opts_.lazy_cache_mb;
        ce_opts.isa = opts_.cpu_isa;
        ce_opts.cpu_set = opts_.cpu_set;
        ce_opts.pin = opts_.pool_pin;
        ce_opts.spin_us = opts_.pool_spin_us;
        cpu_experts_ = std::make_unique<CpuExperts>();
        return cpu_experts_->init(gguf_, cfg_, ce_opts, err);
    };
#ifdef _WIN32
    // An open GGUF mapping serializes NTFS unbuffered reads. Open the views after Tier-2 / Tier-2.5 loading.
    const bool defer_cpu_experts = opts_.mmap_experts;
#else
    constexpr bool defer_cpu_experts = false;
#endif
    if (!defer_cpu_experts && !init_cpu_experts()) return false;
    for (int i = 0; i < stage_count_; ++i) {
        auto& stage = *stages_[i];
        HipDeviceGuard guard(stage.info.device_id);
        // GPU 0 holds the hottest experts in expert mode and uploads over its own fast link.
        // Auto: 12 requests per token for one GPU and for GPU 0 in expert mode. Most promotions
        // happen while a prompt's hot set is still forming; a higher cap converges much faster.
        int cap = opts_.dyn_max_swaps >= 0 ? opts_.dyn_max_swaps : (stage_count_ == 2 && !expert_mode_ ? 4 : 12);
        if (stage.lane) {
            cap = opts_.dyn_lane_swaps;
        } else if (stage_count_ == 2 && !expert_mode_) {
            cap = i == 0 ? std::max(0, cap - 1) : std::min(1, cap);
            if (stage.info.gcn_arch.starts_with("gfx1200")) cap = std::min(1, cap);
        }
        // The split back stage uploads on its own stream while the front stage computes. The
        // expert lane paces its uploads on its compute stream between lane work (lane_pump).
        // Allocate stager pinned buffers before registering the large expert mapping so KFD
        // does not stall allocating pinned memory after 150+ GiB of hipHostRegister.
        // Stagers wait for their first request, which can only arrive after engine init completes.
        stage.start_stager(cap, i == 1 && !stage.lane);
    }
    if (opts_.prefetch > 0 || opts_.offload_now > 0) {
        if (!opts_.mmap_experts) {
            if (err) *err = "--prefetch needs mmap experts";
            return false;
        }
#ifndef _WIN32
        // DMA source for the prefetch and offload copies: the routed expert tensors of every layer,
        // registered in place (read-only file view), one range per shard.
        const double t_reg = now_sec();
        std::map<uint32_t, std::pair<uint64_t, uint64_t>> range;
        for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& le = exp_layout_[l];
            for (const auto* t : {le.gate_t, le.up_t, le.down_t}) {
                auto it = range.find(t->shard_idx);
                if (it == range.end()) range[t->shard_idx] = {t->file_offset, t->file_offset + t->nbytes};
                else {
                    it->second.first = std::min(it->second.first, t->file_offset);
                    it->second.second = std::max(it->second.second, t->file_offset + t->nbytes);
                }
            }
        }
        size_t reg_bytes = 0;
        for (const auto& [shard, r] : range) {
            const auto& file = gguf_.shards()[shard].file;
            auto* base = const_cast<uint8_t*>(file.mapped_data());
            const uint64_t b = r.first & ~uint64_t(4095);
            const uint64_t e = std::min<uint64_t>((r.second + 4095) & ~uint64_t(4095), file.size());
            const hipError_t re = hipHostRegister(base + b, e - b,
                                                  hipHostRegisterPortable | hipHostRegisterReadOnly);
            if (re != hipSuccess) {
                if (opts_.prefetch > 0) {
                    if (err) *err = std::string("hipHostRegister for --prefetch failed: ") + hipGetErrorString(re);
                    return false;
                }
                // Offload is an optimization: decode without it rather than fail.
                std::fprintf(stderr, "[Engine] offload off: hipHostRegister of the expert mapping failed (%s)\n",
                             hipGetErrorString(re));
                for (void* p : pf_host_regs_) (void)hipHostUnregister(p);
                pf_host_regs_.clear();
                reg_bytes = 0;
                opts_.offload_now = 0;
                for (int i = 0; i < stage_count_; ++i) stages_[i]->off_n_ = 0;
                break;
            }
            pf_host_regs_.push_back(base + b);
            reg_bytes += e - b;
        }
        if (reg_bytes) {
            std::fprintf(stderr, "[Engine] registered %.1f GiB of expert mapping for DMA in %.1f s\n",
                         static_cast<double>(reg_bytes) / kGiB, now_sec() - t_reg);
            // Large prefill streams from the registered mapping without the pinned ring.
            for (int i = 0; i < stage_count_; ++i) {
                if (opts_.stream_direct && stages_[i]->streamer_) stages_[i]->streamer_->set_direct(true);
            }
        }
#else
        // Windows WDDM: build a single-GPU Tier-2 pinned hot-expert pool on stage 0 (RX 9070 XT)
        // in <=8 GiB slabs using hipHostRegisterMapped (not Portable so dual-GPU WDDM never hangs).
        if (opts_.offload_now > 0 && compute_stages_ == 1 && !stages_[0]->lane) {
            auto& st0 = *stages_[0];
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            const bool have_mem = GlobalMemoryStatusEx(&ms) != 0;
            // Windows WDDM caps GPU-pinned non-local system memory (~50% of RAM, and contiguous
            // registration fails earlier on 32-64 GiB hosts). Scale target + slab size to RAM tier
            // so 32-64 GiB systems stay well below the WDDM cliff while 128+ GiB keep full 64 GiB.
            double target_gib = 6.0;
            size_t slab_limit = 1ull << 30; // 1 GiB slabs on <=36 GiB RAM
            if (have_mem && ms.ullTotalPhys >= 120ull * kGiB) {
                target_gib = 64.0;
                slab_limit = 8ull << 30;
            } else if (have_mem && ms.ullTotalPhys >= 56ull * kGiB) {
                target_gib = 16.0;
                slab_limit = 2ull << 30; // 2 GiB slabs on 64 GiB RAM
            }
            if (const char* env_g = std::getenv("DSV41_WIN_OFFLOAD_GIB")) {
                const double v = std::atof(env_g);
                if (v >= 0.0) target_gib = v;
            }
            size_t max_bytes = 64ull * kGiB;
            if (have_mem) {
                const size_t avail_cap = (ms.ullTotalPhys <= 72ull * kGiB)
                    ? static_cast<size_t>((ms.ullAvailPhys * 35ull) / 100ull)
                    : static_cast<size_t>(ms.ullAvailPhys / 2ull);
                max_bytes = std::min<size_t>(max_bytes, avail_cap);
            }
            const size_t budget_b = std::min<size_t>(
                static_cast<size_t>(target_gib * static_cast<double>(kGiB)), max_bytes);
            if (budget_b >= 256 * kMiB) {
                const double t_zc = now_sec();
                const uint32_t L = cfg_.num_hidden_layers;
                const uint32_t E = cfg_.n_routed_experts;
                std::vector<uint32_t> counts(static_cast<size_t>(L) * E, 1);
                if (!opts_.expert_profile_path.empty()) {
                    FileHandle pf;
                    if (pf.open_readonly(opts_.expert_profile_path, nullptr) &&
                        pf.size() >= counts.size() * sizeof(uint32_t)) {
                        (void)pf.pread_all(0, counts.data(), counts.size() * sizeof(uint32_t), nullptr);
                    }
                }
                struct ZcCand {
                    uint32_t l, e;
                    size_t bytes;
                    uint32_t cnt;
                };
                std::vector<ZcCand> cands;
                cands.reserve(static_cast<size_t>(L) * E);
                double rem_cnt = 0.0;
                for (uint32_t l = 0; l < L; ++l) {
                    const size_t eb = exp_layout_[l].gate_bytes + exp_layout_[l].up_bytes + exp_layout_[l].down_bytes;
                    for (uint32_t e = 0; e < E; ++e) {
                        const size_t gi = static_cast<size_t>(l) * E + e;
                        if (resident_anywhere(gi)) continue;
                        rem_cnt += counts[gi];
                        cands.push_back({l, e, eb, counts[gi]});
                    }
                }
                std::stable_sort(cands.begin(), cands.end(), [](const ZcCand& a, const ZcCand& b) {
                    return a.cnt > b.cnt;
                });

                const char* lp_env = std::getenv("DSV41_WIN_OFFLOAD_LARGE_PAGES");
                const char* io_env = std::getenv("DSV41_WIN_OFFLOAD_UNBUFFERED");
                bool prefer_large = !lp_env || std::strcmp(lp_env, "0") != 0;
                bool use_unbuffered = !io_env || std::strcmp(io_env, "0") != 0;
                st0.zc_exp_dev_.assign(static_cast<size_t>(L) * E, nullptr);
                st0.zc_exp_host_.assign(static_cast<size_t>(L) * E, nullptr);
                size_t pinned_experts = 0;
                size_t pinned_bytes = 0;
                size_t large_page_bytes = 0;
                size_t unbuffered_bytes = 0;
                double cov_cnt = 0.0;
                HipDeviceGuard guard(st0.info.device_id);
                const auto map_slab = [](const os::LargePageAlloc& mem, void*& dev) {
                    dev = nullptr;
                    const hipError_t registered = hipHostRegister(mem.ptr, mem.allocated_bytes, hipHostRegisterMapped);
                    if (registered != hipSuccess) return registered;
                    const hipError_t mapped = hipHostGetDevicePointer(&dev, mem.ptr, 0);
                    if (mapped == hipSuccess && dev) return hipSuccess;
                    (void)hipHostUnregister(mem.ptr);
                    return mapped == hipSuccess ? hipErrorInvalidValue : mapped;
                };
                for (size_t next = 0; next < cands.size();) {
                    const size_t max_slab_bytes = std::min(budget_b - pinned_bytes, slab_limit);
                    const size_t payload_limit = max_slab_bytes & ~size_t{4095};
                    const size_t begin = next;
                    std::vector<size_t> offsets;
                    size_t slab_bytes = 0;
                    for (; next < cands.size(); ++next) {
                        const size_t off = static_cast<size_t>(align_up(slab_bytes, 256));
                        if (off + cands[next].bytes > payload_limit) break;
                        offsets.push_back(off);
                        slab_bytes = off + cands[next].bytes;
                    }
                    if (offsets.empty()) break;
                    st0.zc_slabs_.reserve(st0.zc_slabs_.size() + 1);
                    struct SlabMemory {
                        os::LargePageAlloc alloc;
                        ~SlabMemory() { os::free_large_pages(alloc); }
                    } memory{os::alloc_large_pages_or_4k(slab_bytes, max_slab_bytes, prefer_large)};
                    auto& alloc = memory.alloc;
                    if (!alloc.ptr) break;
                    auto* slab = static_cast<uint8_t*>(alloc.ptr);

                    std::vector<size_t> read_order(offsets.size());
                    std::iota(read_order.begin(), read_order.end(), begin);
                    std::sort(read_order.begin(), read_order.end(), [&](size_t a, size_t b) {
                        return cands[a].l != cands[b].l ? cands[a].l < cands[b].l : cands[a].e < cands[b].e;
                    });
                    std::vector<GgufModel::ReadJob> jobs;
                    jobs.reserve(offsets.size() * 3);
                    for (const size_t i : read_order) {
                        const auto& c = cands[i];
                        const auto& le = exp_layout_[c.l];
                        uint8_t* dst = slab + offsets[i - begin];
                        jobs.push_back({le.gate_t, static_cast<uint64_t>(c.e) * le.gate_bytes, dst, le.gate_bytes});
                        jobs.push_back({le.up_t, static_cast<uint64_t>(c.e) * le.up_bytes, dst + le.gate_bytes, le.up_bytes});
                        jobs.push_back({le.down_t, static_cast<uint64_t>(c.e) * le.down_bytes,
                                        dst + le.gate_bytes + le.up_bytes, le.down_bytes});
                    }
                    bool used_unbuffered = false;
                    if (!gguf_.read_slices_parallel(jobs, kLoadThreads, err, use_unbuffered, &used_unbuffered)) return false;
                    use_unbuffered = used_unbuffered;

                    void* dev_base = nullptr;
                    hipError_t re = map_slab(alloc, dev_base);
                    if (re != hipSuccess && alloc.is_large_page) {
                        prefer_large = false;
                        std::fprintf(stderr, "[Engine] GPU %d: Tier-2 large-page HIP mapping failed (%s); using 4 KiB pages\n",
                                     st0.info.device_id, hipGetErrorString(re));
                        (void)hipGetLastError();
                        const auto small = os::alloc_large_pages_or_4k(slab_bytes, max_slab_bytes, false);
                        if (!small.ptr) break;
                        std::memcpy(small.ptr, alloc.ptr, slab_bytes);
                        os::free_large_pages(alloc);
                        alloc = small;
                        slab = static_cast<uint8_t*>(alloc.ptr);
                        re = map_slab(alloc, dev_base);
                    }
                    if (re != hipSuccess) {
                        (void)hipGetLastError();
                        if (slab_limit > (256ull << 20)) {
                            slab_limit /= 2;
                            next = begin; // retry same hot experts in a smaller WDDM-friendly slab
                            std::fprintf(stderr, "[Engine] GPU %d: Tier-2 slab (%.2f GiB) rejected by WDDM (%s); "
                                                 "retrying with %.2f GiB slab\n",
                                         st0.info.device_id, static_cast<double>(alloc.allocated_bytes) / kGiB,
                                         hipGetErrorString(re), static_cast<double>(slab_limit) / kGiB);
                            continue;
                        }
                        std::fprintf(stderr, "[Engine] GPU %d: Tier-2 slab %zu HIP mapping (%.2f GiB) stopped (%s), "
                                             "keeping %.2f GiB\n",
                                     st0.info.device_id, st0.zc_slabs_.size(), static_cast<double>(alloc.allocated_bytes) / kGiB,
                                     hipGetErrorString(re),
                                     static_cast<double>(pinned_bytes) / kGiB);
                        break;
                    }
                    st0.zc_slabs_.push_back(alloc);
                    pinned_bytes += alloc.allocated_bytes;
                    if (alloc.is_large_page) large_page_bytes += alloc.allocated_bytes;
                    if (used_unbuffered) unbuffered_bytes += alloc.allocated_bytes;
                    alloc = {}; // The GPU stage now owns the registered allocation.

                    auto* dev_u8 = static_cast<const uint8_t*>(dev_base);
                    for (size_t i = 0; i < offsets.size(); ++i) {
                        const auto& c = cands[begin + i];
                        const size_t gi = static_cast<size_t>(c.l) * E + c.e;
                        st0.zc_exp_dev_[gi] = dev_u8 + offsets[i];
                        st0.zc_exp_host_[gi] = slab + offsets[i];
                        cov_cnt += c.cnt;
                    }
                    pinned_experts += offsets.size();
                }
                if (pinned_experts > 0) {
                    const char* io = unbuffered_bytes == pinned_bytes ? "unbuf" : (unbuffered_bytes ? "mixed" : "buf");
                    std::fprintf(stderr, "[Engine] GPU %d: pinned %zu hot Tier-2 experts (%.2f GiB in %zu slabs, "
                                         "lp=%.2fGiB, io=%s, est_miss_cov=%.1f%%, mode=%s, keep=%d, rule=%s) in %.1f s\n",
                                 st0.info.device_id, pinned_experts, static_cast<double>(pinned_bytes) / kGiB,
                                 st0.zc_slabs_.size(), static_cast<double>(large_page_bytes) / kGiB, io,
                                 rem_cnt > 0.0 ? (100.0 * cov_cnt / rem_cnt) : 0.0,
                                 st0.win_offload_dma_ ? "dma" : "zc", st0.win_offload_keep_,
                                 GpuStage::win_offload_rule_name(st0.win_offload_rule_), now_sec() - t_zc);
                } else {
                    st0.zc_exp_dev_.clear();
                    st0.zc_exp_host_.clear();
                    opts_.offload_now = 0;
                    st0.off_n_ = 0;
                }
            } else {
                opts_.offload_now = 0;
                st0.off_n_ = 0;
            }
        }
#endif
    }
#ifdef _WIN32
    if (defer_cpu_experts) {
        init_win_cpu_expert_pool();

        if (!init_cpu_experts()) return false;

        // Combined CPU-readable pool (Tier-2 + Tier-2.5) when Tier-2.5 was built, else Tier-2 alone.
        const auto& pool = cpu_exp_host_.empty() ? stages_[0]->zc_exp_host_ : cpu_exp_host_;
        if (!pool.empty()) {
            cpu_experts_->set_pinned_pool(pool.data(), cfg_.num_hidden_layers, cfg_.n_routed_experts);
        }

        // Expert coverage at init, each expert counted once: VRAM > Tier-2 pinned > Tier-2.5 CPU RAM > mmap.
        const size_t total = static_cast<size_t>(cfg_.num_hidden_layers) * cfg_.n_routed_experts;
        const auto& zc = stages_[0]->zc_exp_host_;
        size_t vram_count = 0, pinned_count = 0, cpu_ram_count = 0, mmap_count = 0;
        for (size_t gi = 0; gi < total; ++gi) {
            if (resident_anywhere(gi)) ++vram_count;
            else if (gi < zc.size() && zc[gi]) ++pinned_count;
            else if (gi < cpu_exp_host_.size() && cpu_exp_host_[gi]) ++cpu_ram_count;
            else ++mmap_count;
        }
        assert(vram_count + pinned_count + cpu_ram_count + mmap_count == total);
        std::fprintf(stderr, "[Engine] Expert coverage: VRAM=%zu, pinned=%zu, cpu_ram=%zu, mmap=%zu (total %zu%s)\n",
                     vram_count, pinned_count, cpu_ram_count, mmap_count, total,
                     vram_count + pinned_count + cpu_ram_count + mmap_count == total ? "" : ", MISMATCH");
    }
#endif
    for (int i = 0; i < stage_count_; ++i) {
        auto& stage = *stages_[i];
        HipDeviceGuard guard(stage.info.device_id);
        stage.vram_trace("after_tier2");
        // Check VRAM reserve after hipHostRegister too, since DMA registration uses GPU page tables.
        if (stage_count_ == 2) {
            const bool frozen_prefill_lane = !opts_.vram_dynamic && stage.lane && large_prefill_enabled();
            check_vram_reserve(stage, frozen_prefill_lane ? kPrefillLaneHeadroom : 0);
        }
        const size_t available = stage.available_vram();
        std::fprintf(stderr, "[Engine] GPU %d ready (budget headroom=%.2f GiB, slots=%zu)\n",
                     stage.info.device_id, static_cast<double>(available) / kGiB, stage.num_vram_experts_);
    }
    if (expert_mode_) {
        std::fprintf(stderr, "[Engine] dual expert mode: GPU %d dense + %zu expert slots, GPU %d expert lane %zu slots, "
                     "%zu disjoint slots total\n", stages_[0]->info.device_id, stages_[0]->num_vram_experts_,
                     stages_[1]->info.device_id, stages_[1]->num_vram_experts_,
                     stages_[0]->num_vram_experts_ + stages_[1]->num_vram_experts_);
    }

#ifdef _WIN32
    // Decode A/B toggles and the stage profiler, read once. Every default keeps the existing behavior.
    {
        win_stage_prof_ = std::min(win_env_int("DSV41_WIN_STAGE_PROF", 0), 3);
        win_prof_ = {};
        static constexpr const char* kKickNames[] = {"baseline", "early", "lane", "all"};
        static constexpr const char* kPostGraphNames[] = {"off", "no_off", "merged", "bucket"};
        const int kick = win_env_choice("DSV41_WIN_POST_KICK", kKickNames, 0);
        const int post_graph = win_env_choice("DSV41_WIN_POST_GRAPH", kPostGraphNames, 2);
        // Phase-6A decode toggles (default off = 7dddb06 behavior).
        static constexpr const char* kDmaOverlapNames[] = {"0", "1", "2"};
        static constexpr const char* kOutQ6Names[] = {"default", "planar2", "wpr2", "wpr4"};
        const int dma_overlap = win_env_choice("DSV41_WIN_POST_DMA_OVERLAP", kDmaOverlapNames, 0);
        const int out_q6 = win_env_choice("DSV41_WIN_OUT_Q6", kOutQ6Names, 0);
        const char* out_clock_env = std::getenv("DSV41_WIN_OUT_CLOCK");
        const bool out_clock = out_clock_env && out_clock_env[0] != '\0' && std::strcmp(out_clock_env, "0") != 0;
        // Phase-7 decode toggles: primary/output chain and no-lane-promo are verified Windows defaults;
        // set to 0 to disable. ZC_GRAPH / POST_DMA_GRAPH / DYN_DEMOTE remain opt-in (default 0).
        const bool primary_chain = win_env_int("DSV41_WIN_PRIMARY_CHAIN", 1) != 0;
        const bool output_chain = win_env_int("DSV41_WIN_OUTPUT_CHAIN", 1) != 0;
        const bool zc_graph = win_env_int("DSV41_WIN_ZC_GRAPH", 0) != 0;
        const bool post_dma_graph = win_env_int("DSV41_WIN_POST_DMA_GRAPH", 0) != 0;
        const bool dyn_no_lane_promo = win_env_int("DSV41_WIN_DYN_NO_LANE_PROMO", 1) != 0;
        const bool dyn_demote = win_env_int("DSV41_WIN_DYN_DEMOTE", 0) != 0;
        // Phase-8 decode toggles (verified bit-exact Windows defaults; set to 0 to disable):
        // extend primary chain to layers without CPU experts (direct lane + none).
        const bool chain_lane_env = win_env_int("DSV41_WIN_PRIMARY_CHAIN_LANE", 1) != 0;
        const bool chain_none_env = win_env_int("DSV41_WIN_PRIMARY_CHAIN_NONE", 1) != 0;
        // DSV41_WIN_ENGRAM_QD: overlapped Engram row reads in flight per lookup (default 16, 0 = serial reads).
        {
            const char* qd_env = std::getenv("DSV41_WIN_ENGRAM_QD");
            win_engram_qd_ = std::min(win_env_int("DSV41_WIN_ENGRAM_QD", 16), 32);
            if (qd_env && qd_env[0] != '\0') std::fprintf(stderr, "[Engine] DSV41_WIN_ENGRAM_QD=%d\n", win_engram_qd_);
        }
        for (int i = 0; i < compute_stages_; ++i) {
            auto& stage = *stages_[i];
            stage.win_post_kick_ = static_cast<GpuStage::WinPostKick>(kick);
            stage.win_post_graph_ = static_cast<GpuStage::WinPostGraph>(post_graph);
            stage.win_post_dma_overlap_ = dma_overlap;
            stage.win_out_q6_ = out_q6;
            stage.win_out_clock_ = out_clock;
            stage.win_primary_chain_ = primary_chain;
            stage.win_output_chain_ = output_chain;
            stage.win_primary_chain_lane_ = primary_chain && chain_lane_env && expert_mode_ && i == 0;
            stage.win_primary_chain_none_ = primary_chain && chain_none_env;
            stage.win_zc_graph_ = zc_graph;
            stage.win_post_dma_graph_ = post_dma_graph;
            // Lane promotion / demotion policy: GPU 0 of expert mode only (the lane is stages_[1]).
            stage.win_dyn_no_lane_promo_ = dyn_no_lane_promo && expert_mode_ && i == 0;
            stage.win_dyn_demote_ = dyn_demote && expert_mode_ && i == 0 && stage_count_ == 2 && stages_[1] &&
                                    stages_[1]->dyn_;
            if (win_stage_prof_ >= 2) {
                HipDeviceGuard guard(stage.info.device_id);
                stage.prof_post_done_.assign(cfg_.num_hidden_layers, nullptr);
                for (auto& ev : stage.prof_post_done_)
                    DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
            }
            if (win_stage_prof_ >= 3 && !stage.win_probe_host_) {
                // Same coherent mapped host allocation as h_sync_flag_ (kCoherentMapped + device alias).
                HipDeviceGuard guard(stage.info.device_id);
                const size_t n_slots = cfg_.num_hidden_layers;
                void* host = nullptr;
                DSV41_HIP_CHECK(hipHostMalloc(&host, n_slots * sizeof(WinGpuProbeSlot), kCoherentMapped));
                stage.win_probe_host_ = static_cast<WinGpuProbeSlot*>(host);
                for (size_t s = 0; s < n_slots; ++s) std::construct_at(stage.win_probe_host_ + s);
                void* dev = nullptr;
                DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, host, 0));
                stage.win_probe_dev_ = static_cast<WinGpuProbeSlot*>(dev);
                stage.win_probe_seq_ = 0;
                stage.win_probe_note_.assign(n_slots, {});
            }
        }
        if (win_stage_prof_ >= 3) {
            int wall_clock_khz = 0;
            (void)hipDeviceGetAttribute(&wall_clock_khz, hipDeviceAttributeWallClockRate, stages_[0]->info.device_id);
            (void)hipGetLastError();
            win_wall_clock_khz_raw_ = wall_clock_khz;
            win_wall_clock_khz_ = wall_clock_khz > 0 ? static_cast<double>(wall_clock_khz) : 100000.0;
        }
        if (win_stage_prof_ > 0) {
            std::fprintf(stderr, "[Engine] DSV41_WIN_STAGE_PROF=%d: decode host phase profiler on%s\n", win_stage_prof_,
                         win_stage_prof_ >= 3 ? " (+ GPU post-work overlap probe, coherent flag + wall_clock64 probes)"
                         : win_stage_prof_ >= 2 ? " (+ GPU post-work overlap probe)" : "");
        }
        if (kick != 0) std::fprintf(stderr, "[Engine] DSV41_WIN_POST_KICK=%s\n", kKickNames[kick]);
        if (dma_overlap != 0) {
            std::fprintf(stderr, "[Engine] DSV41_WIN_POST_DMA_OVERLAP=%d: Tier-2 DMA on pf_stream_ overlaps the shared "
                                 "expert%s (merge queue modes, offload layers run eagerly)\n", dma_overlap,
                         dma_overlap == 2 ? " + VRAM experts" : "");
        }
        if (out_q6 != 0) std::fprintf(stderr, "[Engine] DSV41_WIN_OUT_Q6=%s (decode output head, Q6_K)\n", kOutQ6Names[out_q6]);
        if (out_clock) std::fprintf(stderr, "[Engine] DSV41_WIN_OUT_CLOCK=1: wall_clock64 probes around the output head\n");
        if (primary_chain || output_chain) {
            // One-line diagnostic only: the chain gate is a spin kernel, not hipStreamWaitValue32.
            int can_wait = 0;
            (void)hipDeviceGetAttribute(&can_wait, hipDeviceAttributeCanUseStreamWaitValue, stages_[0]->info.device_id);
            (void)hipGetLastError();
            std::fprintf(stderr, "[Engine] DSV41_WIN_PRIMARY_CHAIN=%d DSV41_WIN_OUTPUT_CHAIN=%d: coherent GPU gate "
                                 "(500 ms timeout); GPU %d CanUseStreamWaitValue=%d\n", primary_chain ? 1 : 0,
                         output_chain ? 1 : 0, stages_[0]->info.device_id, can_wait);
        }
        if (chain_lane_env || chain_none_env) {
            std::fprintf(stderr, "[Engine] DSV41_WIN_PRIMARY_CHAIN_LANE=%d DSV41_WIN_PRIMARY_CHAIN_NONE=%d: primary chain on "
                                 "layers without CPU experts%s\n", chain_lane_env ? 1 : 0, chain_none_env ? 1 : 0,
                         !primary_chain ? " (no effect: DSV41_WIN_PRIMARY_CHAIN=0)"
                         : (chain_lane_env && !expert_mode_) ? " (LANE has no effect: needs expert mode)" : "");
        }
        if (zc_graph) std::fprintf(stderr, "[Engine] DSV41_WIN_ZC_GRAPH=1: zero-copy offload layers may take the post-router graph\n");
        if (post_dma_graph) {
            std::fprintf(stderr, "[Engine] DSV41_WIN_POST_DMA_GRAPH=1: split res/off post-router graphs on DMA offload "
                                 "layers with resident GPU experts (H2D on pf_stream_)\n");
        }
        if (dyn_no_lane_promo && expert_mode_) {
            std::fprintf(stderr, "[Engine] DSV41_WIN_DYN_NO_LANE_PROMO=1: lane hits are not promoted into GPU 0\n");
        }
        if (dyn_demote) {
            std::fprintf(stderr, "[Engine] DSV41_WIN_DYN_DEMOTE=1: GPU 0 promotion victims go to empty lane slots%s\n",
                         stages_[0]->win_dyn_demote_ ? "" : " (no effect: needs expert mode with a dynamic lane)");
        }
        if (post_graph != 0) {
            std::fprintf(stderr, "[Engine] DSV41_WIN_POST_GRAPH=%s: post-router FFN graphs on layers with 2+ GPU "
                                 "experts%s%s\n", kPostGraphNames[post_graph],
                         post_graph >= 2 ? " (incl. same-stream merged DMA layers)" : " without offload",
                         post_graph == 3 ? ", cap 2/4/full buckets" : "");
        }
    }
#endif

    if (cfg_.engram.present) start_engram_worker();
    reset();
    // Skip redundant background warm-up when hipHostRegister already faulted and pinned the mapping.
    if (pf_host_regs_.empty()) start_expert_warmup();
    if (const char* tp = std::getenv("DSV41_ROUTE_TRACE")) {
        // Header: "DSRT", L, E, k (int32), then L x uint64 bytes per expert; then per token L*k int32 ids.
        route_trace_ = std::fopen(tp, "wb");
        if (route_trace_) {
            const int32_t hdr[4] = {0x54525344, static_cast<int32_t>(cfg_.num_hidden_layers),
                                    static_cast<int32_t>(cfg_.n_routed_experts),
                                    static_cast<int32_t>(opts_.experts_per_tok > 0 ? opts_.experts_per_tok
                                                                                   : cfg_.num_experts_per_tok)};
            std::fwrite(hdr, sizeof(hdr), 1, route_trace_);
            for (const auto& le : exp_layout_) {
                const uint64_t b = le.gate_bytes + le.up_bytes + le.down_bytes;
                std::fwrite(&b, sizeof(b), 1, route_trace_);
            }
        }
    }
    if (const char* tp = std::getenv("DSV41_PREGATE_TRACE")) {
        // Decode-only trace for next-layer router prediction (docs/HW_SQUEEZE_DESIGN.md P0-1).
        // Header: "DSPG", L, E, k, P, lookahead (int32), then L x uint64 bytes per expert.
        // Record per decoded layer l (int32): l, k actual ids, k actual status, then for d = 1..lookahead:
        // P ids predicted for layer l + d from this layer's router input, P status at prediction time
        // (-1 ids when l + d is past the stage). Status: 0 CPU, 1 GPU 0, 2 GPU 1, 3 CPU but tail-skipped.
        pregate_trace_ = std::fopen(tp, "wb");
        if (pregate_trace_) {
            const int32_t hdr[6] = {0x47505344, static_cast<int32_t>(cfg_.num_hidden_layers),
                                    static_cast<int32_t>(cfg_.n_routed_experts),
                                    static_cast<int32_t>(opts_.experts_per_tok > 0 ? opts_.experts_per_tok
                                                                                   : cfg_.num_experts_per_tok),
                                    kPregateTop, kPregateAhead};
            std::fwrite(hdr, sizeof(hdr), 1, pregate_trace_);
            for (const auto& le : exp_layout_) {
                const uint64_t b = le.gate_bytes + le.up_bytes + le.down_bytes;
                std::fwrite(&b, sizeof(b), 1, pregate_trace_);
            }
        }
    }
    std::fprintf(stderr, "[Engine] ready in %.2f s\n", now_sec() - t0);
    return true;
}

bool Dsv41Engine::load_dense_weights(std::string* err) {
    // Keep token_embd.weight in CPU RAM (0.65 GiB) and upload all other dense tensors into one GPU slab.
    const auto* emb = gguf_.find_tensor("token_embd.weight");
    if (!emb) {
        if (err) *err = "missing token_embd.weight";
        return false;
    }
    embed_type_ = emb->type;
    embed_row_bytes_ = (static_cast<size_t>(emb->dims[0]) / ggml_type_block_elems(emb->type)) *
                       ggml_type_block_bytes(emb->type);
    embed_ram_.resize(static_cast<size_t>(emb->nbytes));
    if (!gguf_.read_tensor(*emb, embed_ram_.data(), err)) return false;

    if (cfg_.engram.present) {
        ple_tensor_ = gguf_.find_tensor("per_layer_token_embd.weight");
        if (!ple_tensor_) {
            if (err) *err = "missing per_layer_token_embd.weight";
            return false;
        }
        ple_row_bytes_ = (static_cast<size_t>(ple_tensor_->dims[0]) / ggml_type_block_elems(ple_tensor_->type)) *
                         ggml_type_block_bytes(ple_tensor_->type);
    }

    struct PendingUpload {
        const GgufTensorInfo* info;
        GpuTensorView* view;
        int layer;
        size_t slab_offset = 0;
    };
    std::vector<PendingUpload> all_uploads;
    const int layer_count = static_cast<int>(cfg_.num_hidden_layers);
    int owner_layer = layer_count; // Output head belongs to the final stage.

    auto add = [&](const std::string& name, GpuTensorView& view, bool required = true) -> bool {
        const auto* t = gguf_.find_tensor(name);
        if (!t) {
            if (!required) return true;
            if (err) *err = "missing GPU dense tensor: " + name;
            return false;
        }
        view.type = t->type;
        view.nbytes = t->nbytes;
        for (int i = 0; i < 4; ++i) view.dims[i] = t->dims[i];
        all_uploads.push_back({t, &view, owner_layer});
        return true;
    };

    if (!add("output_norm.weight", output_norm_) ||
        !add("output.weight", output_head_)) {
        return false;
    }

    layers_.assign(cfg_.num_hidden_layers, {});
    for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        owner_layer = static_cast<int>(l);
        LayerGpuWeights& lw = layers_[l];
        const LayerTopology& lt = cfg_.topo[l];
        if (!add(p + "attn_norm.weight", lw.attn_norm) ||
            !add(p + "ffn_norm.weight", lw.ffn_norm) ||
            !add(p + "attn_q_a_norm.weight", lw.q_a_norm) ||
            !add(p + "attn_kv_a_norm.weight", lw.kv_a_norm) ||
            !add(p + "attn_sinks.weight", lw.attn_sinks) ||
            !add(p + "attn_q_a.weight", lw.wq_a) ||
            !add(p + "attn_q_b.weight", lw.wq_b) ||
            !add(p + "attn_kv.weight", lw.wkv) ||
            !add(p + "attn_output_a.weight", lw.wo_a) ||
            !add(p + "attn_output_b.weight", lw.wo_b) ||
            !add(p + "hc_attn_fn.weight", lw.hc_attn_fn) ||
            !add(p + "hc_attn_base.weight", lw.hc_attn_base) ||
            !add(p + "hc_attn_scale.weight", lw.hc_attn_scale) ||
            !add(p + "hc_ffn_fn.weight", lw.hc_ffn_fn) ||
            !add(p + "hc_ffn_base.weight", lw.hc_ffn_base) ||
            !add(p + "hc_ffn_scale.weight", lw.hc_ffn_scale) ||
            !add(p + "ffn_gate_inp.weight", lw.gate_inp) ||
            !add(p + "exp_probs_b.bias", lw.exp_bias) ||
            !add(p + "ffn_gate_shexp.weight", lw.sh_gate) ||
            !add(p + "ffn_up_shexp.weight", lw.sh_up) ||
            !add(p + "ffn_down_shexp.weight", lw.sh_down)) {
            return false;
        }
        if (lt.owns_kv_src) {
            if (!add(p + "attn_compressor_kv.weight", lw.comp_kv) ||
                !add(p + "attn_compressor_norm.weight", lw.comp_norm) ||
                !add(p + "indexer.attn_k.weight", lw.ix_k) ||
                !add(p + "indexer.k_norm.weight", lw.ix_k_norm)) {
                return false;
            }
            if (lt.has_comp_gate && !add(p + "attn_compressor_gate.weight", lw.comp_gate)) {
                return false;
            }
        }
        if (lt.owns_ix_src) {
            if (!add(p + "indexer.attn_q_b.weight", lw.ix_q_b) ||
                !add(p + "indexer.proj.weight", lw.ix_proj)) {
                return false;
            }
        }
        if (lt.engram_idx >= 0) {
            if (!add(p + "engram_kv.weight", lw.engram_kv) ||
                !add(p + "engram_gate.weight", lw.engram_gate)) {
                return false;
            }
        }
    }

    auto owns = [&](const PendingUpload& upload, int first, int end) {
        return upload.layer >= first && (upload.layer < end || end == layer_count);
    };
    auto dense_bytes = [&](int first, int end) {
        size_t bytes = 0;
        for (const auto& u : all_uploads) {
            if (owns(u, first, end)) bytes = align_up(bytes, 256) + u.info->nbytes;
        }
        return bytes;
    };

    int selected_split = layer_count;
    if (stage_count_ == 2 && !expert_mode_) {
        if (layer_count <= kSupportedSplits.back()) {
            if (err) *err = "model has too few layers for the supported GPU splits";
            return false;
        }
        std::array<size_t, 2> available{};
        for (int i = 0; i < 2; ++i) {
            HipDeviceGuard guard(stages_[i]->info.device_id);
            available[i] = stages_[i]->available_vram();
        }
        selected_split = 0;
        // Prefer the fastest measured split when it fits both devices' fixed allocations.
        constexpr std::array<int, 4> split_order{28, 26, 24, 20};
        for (const int candidate : split_order) {
            if (opts_.split_layer != 0 && candidate != opts_.split_layer) continue;
            bool fits = true;
            for (int i = 0; i < 2; ++i) {
                const int first = i == 0 ? 0 : candidate;
                const int end = i == 0 ? candidate : layer_count;
                auto& stage = *stages_[i];
                const size_t fixed = align_up(dense_bytes(first, end), kMiB) +
                                     stage.kv_and_scratch(first, end, false) + kAllocationMargin;
                if (available[i] < fixed || available[i] - fixed < stage.reserve_bytes) {
                    std::fprintf(stderr,
                                 "[Engine] split %d, GPU %d: need %.2f GiB for fixed allocations, reserve %.2f GiB, available %.2f GiB\n",
                                 candidate, stage.info.device_id, static_cast<double>(fixed) / kGiB,
                                 static_cast<double>(stage.reserve_bytes) / kGiB, static_cast<double>(available[i]) / kGiB);
                    fits = false;
                }
            }
            if (fits) {
                selected_split = candidate;
                break;
            }
        }
        if (selected_split == 0) {
            if (err) *err = "no requested split fits the GPUs' VRAM budgets after reserve";
            return false;
        }
        split_ = plan_split(cfg_, selected_split);
        std::fprintf(stderr, "[Engine] split layer %d (%s)\n", selected_split, opts_.split_layer ? "manual" : "auto");
    }

    for (int i = 0; i < stage_count_; ++i) {
        auto& stage = *stages_[i];
        stage.first_layer = i == 0 || stage.lane ? 0 : selected_split;
        stage.end_layer = i == 0 || stage.lane ? selected_split : layer_count;
        if (stage.lane) continue; // experts only; its range covers every layer
        HipDeviceGuard guard(stage.info.device_id);
        std::vector<PendingUpload> uploads;
        size_t total_slab = 0;
        for (auto u : all_uploads) {
            if (!owns(u, stage.first_layer, stage.end_layer)) continue;
            u.slab_offset = align_up(total_slab, 256);
            total_slab = u.slab_offset + u.info->nbytes;
            uploads.push_back(u);
        }
        const size_t fixed = align_up(total_slab, kMiB);
        if (stage_count_ == 2 || large_prefill_enabled()) {
            stage.require_vram(fixed + stage.kv_and_scratch(stage.first_layer, stage.end_layer, false) +
                               stage.prefill_scratch(false) + kAllocationMargin);
        }
        stage.fixed_bytes = fixed;
        double t0 = now_sec();
        stage.dense_slab_.alloc(total_slab);
        auto* base_dev = static_cast<uint8_t*>(stage.dense_slab_.data());

        // Read every dense tensor into one host image of the slab with parallel large reads,
        // repack Q8_0 / Q6_K in place (multi-threaded), then upload the slab in one copy.
        std::unique_ptr<uint8_t[]> host(new uint8_t[static_cast<size_t>(total_slab)]);
        std::vector<GgufModel::ReadJob> jobs;
        jobs.reserve(uploads.size());
        for (auto& u : uploads) {
            u.view->ptr = base_dev + u.slab_offset;
            jobs.push_back({u.info, 0, host.get() + u.slab_offset, static_cast<size_t>(u.info->nbytes)});
        }
        if (!gguf_.read_slices_parallel(jobs, kLoadThreads, err)) return false;
        const double t_read = now_sec() - t0;

        std::atomic<size_t> next_u{0};
        auto repack_worker = [&]() {
            std::vector<uint8_t> repacked;
            while (true) {
                const size_t i = next_u.fetch_add(1);
                if (i >= uploads.size()) break;
                const auto& u = uploads[i];
                const size_t nb_bytes = static_cast<size_t>(u.info->nbytes);
                uint8_t* src = host.get() + u.slab_offset;
                if (u.info->type == GgmlType::Q8_0) {
                    // [d(2B), qs(32B)] * nblocks -> planar [qs(32*nblocks) | d(2*nblocks)] (same size, 16B aligned qs)
                    const size_t nblocks = nb_bytes / 34;
                    repacked.resize(nb_bytes);
                    uint8_t* qs_dst = repacked.data();
                    uint8_t* d_dst  = repacked.data() + nblocks * 32;
                    for (size_t b = 0; b < nblocks; ++b) {
                        const uint8_t* blk = src + b * 34;
                        std::memcpy(d_dst  + b * 2,  blk,      2);
                        std::memcpy(qs_dst + b * 32, blk + 2, 32);
                    }
                    std::memcpy(src, repacked.data(), nb_bytes);
                } else if (u.info->type == GgmlType::Q6_K) {
                    // [ql(128), qh(64), scales(16), d(2)] * nblocks -> planar [ql | qh | scales | d]
                    const size_t nblocks = nb_bytes / 210;
                    repacked.resize(nb_bytes);
                    uint8_t* ql_dst = repacked.data();
                    uint8_t* qh_dst = ql_dst + nblocks * 128;
                    uint8_t* sc_dst = qh_dst + nblocks * 64;
                    uint8_t* d_dst  = sc_dst + nblocks * 16;
                    for (size_t b = 0; b < nblocks; ++b) {
                        const uint8_t* blk = src + b * 210;
                        std::memcpy(ql_dst + b * 128, blk,       128);
                        std::memcpy(qh_dst + b * 64,  blk + 128,  64);
                        std::memcpy(sc_dst + b * 16,  blk + 192,  16);
                        std::memcpy(d_dst  + b * 2,   blk + 208,   2);
                    }
                    std::memcpy(src, repacked.data(), nb_bytes);
                }
            }
        };
        {
            std::vector<std::thread> th;
            for (int t = 1; t < kLoadThreads; ++t) th.emplace_back(repack_worker);
            repack_worker();
            for (auto& t : th) t.join();
        }
        DSV41_HIP_CHECK(hipMemcpy(base_dev, host.get(), static_cast<size_t>(total_slab), hipMemcpyHostToDevice));
        std::fprintf(stderr, "[Engine] dense read %.2f s + repack/upload %.2f s\n", t_read, now_sec() - t0 - t_read);
        std::fprintf(stderr, "[Engine] GPU %d: uploaded %zu dense tensors (%.2f GiB) in %.2f s\n",
                     stage.info.device_id, uploads.size(),
                     static_cast<double>(total_slab) / (1024.0 * 1024.0 * 1024.0),
                     now_sec() - t0);
    }
    return true;
}

bool Dsv41Engine::load_expert_layout(std::string* err) {
    const uint32_t L = cfg_.num_hidden_layers;
    const size_t D = cfg_.hidden_size;
    const size_t FF = cfg_.moe_intermediate_size;

    exp_layout_.resize(L);

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& le = exp_layout_[l];
        le.gate_t = gguf_.find_tensor(p + "ffn_gate_exps.weight");
        le.up_t   = gguf_.find_tensor(p + "ffn_up_exps.weight");
        le.down_t = gguf_.find_tensor(p + "ffn_down_exps.weight");
        if (!le.gate_t || !le.up_t || !le.down_t) {
            if (err) *err = "missing routed expert tensors at layer " + std::to_string(l);
            return false;
        }
        le.gate_type = le.gate_t->type;
        le.up_type   = le.up_t->type;
        le.down_type = le.down_t->type;
        le.gate_bytes = (D  / ggml_type_block_elems(le.gate_type)) * ggml_type_block_bytes(le.gate_type) * FF;
        le.up_bytes   = (D  / ggml_type_block_elems(le.up_type))   * ggml_type_block_bytes(le.up_type)   * FF;
        le.down_bytes = (FF / ggml_type_block_elems(le.down_type)) * ggml_type_block_bytes(le.down_type) * D;
    }

    return true;
}

bool Dsv41Engine::GpuStage::load_vram_hot_experts(size_t budget_b, int slot_limit, const GpuStage* exclude,
                                                  std::string* err) {
    const auto& cfg_ = engine_.cfg_;
    const auto& opts_ = engine_.opts_;
    const auto& exp_layout_ = engine_.exp_layout_;
    const uint32_t L = cfg_.num_hidden_layers;
    const uint32_t E = cfg_.n_routed_experts;
    const uint32_t first = first_layer;
    const uint32_t end = end_layer;
    const bool dual = engine_.stage_count_ == 2;
    vram_exp_ptr_.assign(static_cast<size_t>(L) * E, nullptr);
    const size_t overlay_capacity = prefill_borrows_enabled() ? prefill_.storage.bytes() : 0;
    if (slot_limit == 0 || (budget_b == 0 && overlay_capacity == 0)) return true;
    auto excluded = [&](uint32_t l, uint32_t e) {
        return exclude && exclude->vram_exp_ptr_[static_cast<size_t>(l) * E + e] != nullptr;
    };

    // Load optional frequency profile (40 x 384 uint32); if absent, fall back to uniform priority.
    std::vector<uint32_t> counts(static_cast<size_t>(L) * E, 1);
    bool have_profile = false;
    if (!opts_.expert_profile_path.empty()) {
        FileHandle pf;
        if (pf.open_readonly(opts_.expert_profile_path, nullptr) &&
            pf.size() >= counts.size() * sizeof(uint32_t)) {
            if (pf.pread_all(0, counts.data(), counts.size() * sizeof(uint32_t), nullptr)) {
                have_profile = true;
            }
        }
    }

    struct Cand {
        uint32_t l, e;
        size_t bytes;
        double score; // hits per byte (knapsack optimal)
        uint32_t cnt;
        int round = 0; // slot index within the layer (dynamic cache)
        bool overlay = false;
    };
    double total_cnt = 0.0;
    for (uint32_t l = first; l < end; ++l) {
        for (uint32_t e = 0; e < E; ++e) total_cnt += counts[static_cast<size_t>(l) * E + e];
    }

    std::vector<Cand> chosen;
    double hit_cnt = 0.0;
    std::vector<int> dyn_slots;
    if (opts_.vram_dynamic) {
        // Same number of slots for every layer (plus leftovers), initially filled with each layer's
        // most-used experts that the excluded cache does not hold; slots are only reused within a layer.
        std::vector<size_t> eb(L, 0);
        std::vector<int> cap(L, 0);
        for (uint32_t l = first; l < end; ++l) {
            eb[l] = static_cast<size_t>(align_up(exp_layout_[l].gate_bytes + exp_layout_[l].up_bytes +
                                                 exp_layout_[l].down_bytes, 256));
            cap[l] = static_cast<int>(E);
            for (uint32_t e = 0; e < E; ++e) cap[l] -= excluded(l, e);
        }
        // Phase-9 DSV41_WIN_SLOT_VALUE_ALLOC=1 (Windows, default 0; needs the expert profile): slots per layer by
        // profile hits per byte of the layer's next unplaced expert (skipping experts the excluded tier holds) after
        // a floor of DSV41_WIN_SLOT_VALUE_FLOOR (default 1) slots per layer, instead of a uniform base. Same budget,
        // cap and slot_limit bounds; the chunk layout below handles any per-layer slot counts.
        bool value_alloc = false;
        int value_floor = 1;
        std::vector<std::vector<uint32_t>> layer_value;
#ifdef _WIN32
        const char* value_alloc_env = std::getenv("DSV41_WIN_SLOT_VALUE_ALLOC");
        if (win_env_int("DSV41_WIN_SLOT_VALUE_ALLOC", 1) != 0) {
            if (have_profile) {
                value_alloc = true;
                value_floor = std::clamp(win_env_int("DSV41_WIN_SLOT_VALUE_FLOOR", 4), 1, static_cast<int>(E));
                layer_value.resize(L);
                for (uint32_t l = first; l < end; ++l) {
                    const auto ids = rank_layer_experts(counts.data() + static_cast<size_t>(l) * E, E);
                    auto& v = layer_value[l];
                    v.reserve(ids.size());
                    for (const uint32_t e : ids) {
                        if (!excluded(l, e)) v.push_back(counts[static_cast<size_t>(l) * E + e]);
                    }
                }
            } else if (value_alloc_env && value_alloc_env[0] != '\0') {
                std::fprintf(stderr, "[Engine] GPU %d: DSV41_WIN_SLOT_VALUE_ALLOC=1 needs an expert profile, using the "
                                     "uniform slot plan\n", info.device_id);
            }
        }
#endif
        if (value_alloc) {
            dyn_slots = plan_layer_slots_by_value(eb, static_cast<int>(first), static_cast<int>(end), budget_b,
                                                  slot_limit, cap, layer_value, value_floor);
            const auto uniform = plan_layer_slots(eb, static_cast<int>(first), static_cast<int>(end), budget_b,
                                                  slot_limit, cap, slot_limit < 0 || dual);
            const auto plan_stats = [&](const std::vector<int>& s, size_t& n, size_t& bytes, double& hits) {
                n = 0;
                bytes = 0;
                hits = 0.0;
                for (uint32_t l = first; l < end; ++l) {
                    n += static_cast<size_t>(s[l]);
                    bytes += static_cast<size_t>(s[l]) * eb[l];
                    for (int j = 0; j < s[l] && static_cast<size_t>(j) < layer_value[l].size(); ++j)
                        hits += layer_value[l][static_cast<size_t>(j)];
                }
            };
            size_t n_val = 0, n_uni = 0, b_val = 0, b_uni = 0;
            double h_val = 0.0, h_uni = 0.0;
            plan_stats(dyn_slots, n_val, b_val, h_val);
            plan_stats(uniform, n_uni, b_uni, h_uni);
            int lo = std::numeric_limits<int>::max(), hi = 0;
            for (uint32_t l = first; l < end; ++l) {
                lo = std::min(lo, dyn_slots[l]);
                hi = std::max(hi, dyn_slots[l]);
            }
            const auto pct = [&](double h) { return total_cnt > 0.0 ? 100.0 * h / total_cnt : 0.0; };
            std::fprintf(stderr, "[Engine] GPU %d: DSV41_WIN_SLOT_VALUE_ALLOC=1: %zu slots %.2f GiB est_hit=%.1f%% "
                                 "(uniform plan %zu slots %.2f GiB est_hit=%.1f%%), %d..%d slots/layer, floor %d, "
                                 "budget %.2f GiB\n",
                         info.device_id, n_val, static_cast<double>(b_val) / kGiB, pct(h_val), n_uni,
                         static_cast<double>(b_uni) / kGiB, pct(h_uni), lo == std::numeric_limits<int>::max() ? 0 : lo,
                         hi, value_floor, static_cast<double>(budget_b) / kGiB);
        } else {
            dyn_slots = plan_layer_slots(eb, static_cast<int>(first), static_cast<int>(end), budget_b, slot_limit, cap,
                                         slot_limit < 0 || dual);
        }
        const auto resident_slots = dyn_slots;
        if (overlay_capacity) {
            const auto full = value_alloc
                                  ? plan_layer_slots_by_value(eb, static_cast<int>(first), static_cast<int>(end),
                                                              budget_b + overlay_capacity, slot_limit, cap,
                                                              layer_value, value_floor)
                                  : plan_layer_slots(eb, static_cast<int>(first), static_cast<int>(end),
                                                     budget_b + overlay_capacity, slot_limit, cap,
                                                     slot_limit < 0 || dual);
            size_t left = overlay_capacity;
            const int max_slots = *std::max_element(full.begin(), full.end());
            for (int r = 0; r < max_slots; ++r) {
                for (uint32_t l = first; l < end; ++l) {
                    if (dyn_slots[l] == r && r < full[l] && eb[l] <= left) {
                        ++dyn_slots[l];
                        left -= eb[l];
                    }
                }
            }
        }
        for (uint32_t l = first; l < end; ++l) {
            const auto ids = rank_layer_experts(counts.data() + static_cast<size_t>(l) * E, E);
            int s = 0;
            for (size_t j = 0; j < ids.size() && s < dyn_slots[l]; ++j) {
                if (excluded(l, ids[j])) continue;
                const uint32_t c = counts[static_cast<size_t>(l) * E + ids[j]];
                chosen.push_back({l, ids[j], exp_layout_[l].gate_bytes + exp_layout_[l].up_bytes +
                                             exp_layout_[l].down_bytes, 0.0, c, s, s >= resident_slots[l]});
                if (s < resident_slots[l]) hit_cnt += c;
                ++s;
            }
        }
    } else {
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(L) * E);
        for (uint32_t l = first; l < end; ++l) {
            size_t eb = exp_layout_[l].gate_bytes + exp_layout_[l].up_bytes + exp_layout_[l].down_bytes;
            for (uint32_t e = 0; e < E; ++e) {
                if (excluded(l, e)) continue;
                uint32_t c = counts[static_cast<size_t>(l) * E + e];
                cands.push_back({l, e, eb, static_cast<double>(c) / static_cast<double>(eb), c});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.score > b.score;
        });
        size_t used_b = 0;
        for (const auto& c : cands) {
            if (slot_limit > 0 && static_cast<int>(chosen.size()) >= slot_limit) break;
            size_t aligned_off = static_cast<size_t>(align_up(used_b, 256));
            if (aligned_off + c.bytes > budget_b) continue;
            used_b = aligned_off + c.bytes;
            hit_cnt += c.cnt;
            chosen.push_back(c);
        }
    }
    if (chosen.empty()) return true;

    // Layout. One slab: experts by (layer, expert), so each layer's slots are consecutive.
    // With dynamic expert tiers or a prefill lease, each chunk holds one round across layers.
    // Static dual/large-prefill caches also split into ~256 MiB score-ordered chunks so VRAM
    // pressure releases only the coldest tail instead of dropping the whole cache.
    const bool static_chunked = !opts_.vram_dynamic && (dual || engine_.large_prefill_enabled());
    if (static_chunked) {
        constexpr size_t kStaticChunkBytes = 256 * kMiB;
        size_t chunk_acc = 0;
        int chunk_id = 0;
        for (auto& c : chosen) {
            const size_t aligned_c = static_cast<size_t>(align_up(c.bytes, 256));
            if (chunk_acc > 0 && chunk_acc + aligned_c > kStaticChunkBytes) {
                ++chunk_id;
                chunk_acc = 0;
            }
            c.round = chunk_id;
            chunk_acc += aligned_c;
        }
    }
    const bool chunked = (opts_.vram_dynamic && (engine_.expert_mode_ || overlay_capacity != 0)) || static_chunked;
    // Dynamic rounds can be split into groups of chunk_layers layers (Windows DSV41_WIN_CACHE_CHUNK_LAYERS),
    // so a partial eviction releases ~1/n of a round instead of overshooting the reserve by a whole round.
    // Default: one chunk per round (Windows: 8 layers; DSV41_WIN_CACHE_CHUNK_LAYERS=0 = whole rounds). Chunk key = round * groups + layer group; Cand::round is left unchanged
    // (it also orders the slots of each layer below).
    const int stage_layers = static_cast<int>(end - first);
    int chunk_layers = std::max(stage_layers, 1);
#ifdef _WIN32
    if (chunked && !static_chunked) {
        const int default_chunk_layers = std::min(8, stage_layers);
        const int v = win_env_int("DSV41_WIN_CACHE_CHUNK_LAYERS", default_chunk_layers);
        if (v > 0) chunk_layers = std::min(v, stage_layers);
    }
#endif
    const int layer_groups = (stage_layers + chunk_layers - 1) / chunk_layers;
    const auto chunk_key = [&](const Cand& c) {
        if (static_chunked || layer_groups == 1) return c.round;
        return c.round * layer_groups + static_cast<int>(c.l - first) / chunk_layers;
    };
    std::sort(chosen.begin(), chosen.end(), [&](const Cand& a, const Cand& b) {
        if (a.overlay != b.overlay) return !a.overlay;
        if (chunked && !a.overlay && chunk_key(a) != chunk_key(b)) return chunk_key(a) < chunk_key(b);
        return (a.l != b.l) ? (a.l < b.l) : (a.e < b.e);
    });
    std::vector<size_t> chunk_bytes;
    std::vector<int> chunk_of(chosen.size());
    std::vector<size_t> host_off(chosen.size());
    size_t used_b = 0; // host image size; chunk c starts at align_up of the previous chunk's end
    std::vector<size_t> chunk_base;
    size_t resident_count = static_cast<size_t>(std::find_if(chosen.begin(), chosen.end(),
        [](const Cand& c) { return c.overlay; }) - chosen.begin());
    // Chunk ids are the sorted keys renumbered densely (identical to the keys when they have no gaps,
    // as for whole rounds; a short last round can skip layer groups).
    int prev_key = std::numeric_limits<int>::min();
    int next_chunk = -1;
    for (size_t i = 0; i < resident_count; ++i) {
        int c = 0;
        if (chunked) {
            const int key = chunk_key(chosen[i]);
            if (key != prev_key) {
                prev_key = key;
                ++next_chunk;
            }
            c = next_chunk;
        }
        if (static_cast<size_t>(c) >= chunk_bytes.size()) {
            used_b = static_cast<size_t>(align_up(used_b, 256));
            chunk_base.push_back(used_b);
            chunk_bytes.push_back(0);
        }
        auto& cb = chunk_bytes[static_cast<size_t>(c)];
        cb = static_cast<size_t>(align_up(cb, 256));
        chunk_of[i] = c;
        host_off[i] = chunk_base[static_cast<size_t>(c)] + cb;
        cb += chosen[i].bytes;
        used_b = chunk_base[static_cast<size_t>(c)] + cb;
    }

    size_t resident_bytes = used_b;
    size_t overlay_bytes = 0;
    for (size_t i = resident_count; i < chosen.size(); ++i) {
        overlay_bytes = align_up(overlay_bytes, 256);
        host_off[i] = overlay_bytes;
        chunk_of[i] = -1;
        overlay_bytes += chosen[i].bytes;
    }
    double t0 = now_sec();
    // Windows dual/large-prefill chunked caches check the budget before each chunk and keep the chunks
    // that fit: WDDM can tighten the DXGI budget while the chunks are allocated, and trimming afterwards
    // with hipFree leaves the memory stranded in the HIP runtime's free-block cache instead of WDDM.
    bool budget_per_chunk = false;
#ifdef _WIN32
    budget_per_chunk = chunked && (dual || engine_.large_prefill_enabled());
#endif
    const size_t lane_headroom = engine_.large_prefill_enabled() && lane ? kPrefillLaneHeadroom : 0;
    if (!budget_per_chunk && (dual || engine_.large_prefill_enabled())) {
        const size_t free = available_vram();
        const size_t minimum = reserve_bytes + lane_headroom;
        if (free < resident_bytes || free - resident_bytes < minimum) {
            std::fprintf(stderr, "[Engine] GPU %d: VRAM budget decreased before cache allocation, using CPU experts\n",
                         info.device_id);
            return true;
        }
    }
    // Leave 512 MiB (2x hysteresis) on the display-GPU expert lane (1792 MiB total when large prefill
    // reserves extra lane headroom) so the WDDM ~1.25 GiB display-GPU DXGI budget step + desktop jitter
    // during hipMemcpy + 64 GiB Tier-2 hipHostRegister never triggers PAL-cache eviction cascades.
    const size_t min_keep = reserve_bytes + lane_headroom +
                            (lane ? (lane_headroom ? 7 * kEvictionHysteresis : 2 * kEvictionHysteresis) : 0);
    const size_t orig_chunks = chunk_bytes.size();
    size_t kept_chunks = 0;
    expert_chunks_.clear();
    expert_chunks_.resize(orig_chunks);
    expert_bytes_ = 0; // kept current so the no-DXGI fallback in available_vram() sees the chunks so far
    try {
        for (size_t c = 0; c < orig_chunks; ++c) {
            if (budget_per_chunk) {
                const size_t avail = available_vram();
                if (avail < chunk_bytes[c] || avail - chunk_bytes[c] < min_keep) break;
            }
            expert_chunks_[c].alloc(chunk_bytes[c]);
            expert_bytes_ += expert_chunks_[c].bytes();
            ++kept_chunks;
        }
    } catch (const HipError& e) {
        if (!dual || e.code != hipErrorOutOfMemory) throw;
        expert_chunks_.clear();
        expert_bytes_ = 0;
        std::fprintf(stderr, "[Engine] GPU %d: expert allocation failed, using CPU experts\n", info.device_id);
        return true;
    }
    if (kept_chunks < orig_chunks) {
        expert_chunks_.resize(kept_chunks);
        chunk_bytes.resize(kept_chunks);
        chunk_base.resize(kept_chunks);
        // Resident entries are ordered by chunk, so the dropped chunks' entries form the resident tail.
        const size_t kept_resident = static_cast<size_t>(
            std::partition_point(chunk_of.begin(), chunk_of.begin() + static_cast<std::ptrdiff_t>(resident_count),
                                 [&](int c) { return c < static_cast<int>(kept_chunks); }) - chunk_of.begin());
        for (size_t i = kept_resident; i < resident_count; ++i) {
            if (opts_.vram_dynamic) --dyn_slots[chosen[i].l];
            hit_cnt -= chosen[i].cnt;
        }
        const auto first_drop = static_cast<std::ptrdiff_t>(kept_resident);
        const auto end_drop = static_cast<std::ptrdiff_t>(resident_count);
        chosen.erase(chosen.begin() + first_drop, chosen.begin() + end_drop);
        chunk_of.erase(chunk_of.begin() + first_drop, chunk_of.begin() + end_drop);
        host_off.erase(host_off.begin() + first_drop, host_off.begin() + end_drop);
        resident_count = kept_resident;
        resident_bytes = kept_chunks > 0 ? chunk_base.back() + chunk_bytes.back() : 0;
        std::fprintf(stderr, "[Engine] GPU %d: capped expert cache at %zu/%zu chunks (%zu resident slots) to preserve VRAM reserve\n",
                     info.device_id, kept_chunks, orig_chunks, resident_count);
        if (chosen.empty()) return true;
    }
    vram_trace("after_hot_alloc");

    if (resident_count > 0) {
        std::unique_ptr<uint8_t[]> host(new uint8_t[resident_bytes]);
        std::vector<GgufModel::ReadJob> jobs;
        jobs.reserve(resident_count * 3);
        std::vector<size_t> read_order(resident_count);
        std::iota(read_order.begin(), read_order.end(), size_t{0});
        // Read in (layer, expert) order for sequential disk access.
        std::sort(read_order.begin(), read_order.end(), [&](size_t a, size_t b) {
            return chosen[a].l != chosen[b].l ? chosen[a].l < chosen[b].l : chosen[a].e < chosen[b].e;
        });
        for (const size_t i : read_order) {
            const auto& c = chosen[i];
            const auto& le = exp_layout_[c.l];
            uint8_t* dst = host.get() + host_off[i];
            jobs.push_back({le.gate_t, static_cast<uint64_t>(c.e) * le.gate_bytes, dst, le.gate_bytes});
            jobs.push_back({le.up_t, static_cast<uint64_t>(c.e) * le.up_bytes, dst + le.gate_bytes, le.up_bytes});
            jobs.push_back({le.down_t, static_cast<uint64_t>(c.e) * le.down_bytes,
                            dst + le.gate_bytes + le.up_bytes, le.down_bytes});
        }
        if (!engine_.gguf_.read_slices_parallel(jobs, kLoadThreads, err)) return false;
        for (size_t c = 0; c < chunk_bytes.size(); ++c) {
            DSV41_HIP_CHECK(hipMemcpy(expert_chunks_[c].data(), host.get() + chunk_base[c], chunk_bytes[c],
                                      hipMemcpyHostToDevice));
        }
    }
    static_chunk_experts_.clear();
    if (static_chunked) static_chunk_experts_.resize(chunk_bytes.size());
    for (size_t i = 0; i < resident_count; ++i) {
        const int chunk = chunk_of[i];
        const size_t gi = static_cast<size_t>(chosen[i].l) * E + chosen[i].e;
        vram_exp_ptr_[gi] = expert_chunks_[chunk].as<uint8_t>() + (host_off[i] - chunk_base[chunk]);
        if (static_chunked) static_chunk_experts_[static_cast<size_t>(chunk)].push_back(gi);
    }
    num_vram_experts_ = chosen.size();
    if (opts_.vram_dynamic) {
        // Slot r of layer l holds that layer's r-th chosen expert.
        dyn_ = true;
        dyn_slots_.assign(dyn_slots);
        dyn_slot_ptr_.assign(static_cast<size_t>(dyn_slots_.size()), nullptr);
        dyn_slot_chunk_.assign(static_cast<size_t>(dyn_slots_.size()), 0);
        std::vector<int> next(L, 0);
        // Keep the tier's existing victim order, followed by the workspace slots.
        std::vector<size_t> by_layer(chosen.size());
        std::iota(by_layer.begin(), by_layer.end(), size_t{0});
        std::stable_sort(by_layer.begin(), by_layer.end(), [&](size_t a, size_t b) {
            const auto& x = chosen[a];
            const auto& y = chosen[b];
            if (x.l != y.l) return x.l < y.l;
            if (x.overlay != y.overlay) return !x.overlay;
            return engine_.expert_mode_ ? x.round < y.round : x.e < y.e;
        });
        for (const size_t i : by_layer) {
            const auto& c = chosen[i];
            const int slot = dyn_slots_.begin(c.l) + next[c.l]++;
            dyn_slot_chunk_[slot] = chunk_of[i];
            if (c.overlay) {
                // These slots start empty so GPU 1 can cache their experts for the first prefill.
                dyn_slot_ptr_[slot] = prefill_.storage.as<uint8_t>() + host_off[i];
                prefill_slots_.emplace_back(c.l, slot);
            } else {
                dyn_slots_.set_owner(slot, static_cast<int32_t>(c.e));
                dyn_slot_ptr_[slot] = vram_exp_ptr_[static_cast<size_t>(c.l) * E + c.e];
            }
        }
    }
    std::fprintf(stderr, "[Engine] GPU %d: cached %zu hot experts in VRAM (%.2f GiB in %zu chunk%s, profile=%s, est_hit=%.1f%%) in %.2f s\n",
                 info.device_id, resident_count,
                 static_cast<double>(expert_bytes_) / (1024.0 * 1024.0 * 1024.0), expert_chunks_.size(),
                 expert_chunks_.size() == 1 ? "" : "s",
                 have_profile ? "yes" : "uniform",
                 total_cnt > 0.0 ? (100.0 * hit_cnt / total_cnt) : 0.0,
                 now_sec() - t0);
    if (chunked && !static_chunked && layer_groups > 1) {
        std::fprintf(stderr, "[Engine] GPU %d: expert chunks split rounds into %d groups of up to %d layers\n",
                     info.device_id, layer_groups, chunk_layers);
    }
    if (!prefill_slots_.empty()) {
        std::fprintf(stderr, "[Engine] GPU %d: %zu expert slots share %.1f MiB of prefill workspace\n",
                     info.device_id, prefill_slots_.size(), static_cast<double>(overlay_bytes) / kMiB);
    }
    return true;
}

void Dsv41Engine::GpuStage::start_stager(int requests_per_token, bool defer_upload) {
    const auto& opts = engine_.opts_;
    dyn_max_requests_ = requests_per_token;
    defer_upload_ = defer_upload;
    dyn_ = dyn_ && requests_per_token > 0 && (opts.mmap_experts || !opts.lazy_experts);
    if (!dyn_) return;

    size_t max_bytes = 0;
    for (int l = first_layer; l < end_layer; ++l) {
        const auto& layout = engine_.exp_layout_[l];
        max_bytes = std::max(max_bytes, layout.gate_bytes + layout.up_bytes + layout.down_bytes);
    }
    if (defer_upload_) {
        DSV41_HIP_CHECK(hipStreamCreateWithFlags(&upload_stream_, hipStreamNonBlocking));
        DSV41_HIP_CHECK(hipEventCreateWithFlags(&upload_gate_, hipEventDisableTiming));
        // One record per staging buffer: a ready buffer always has a free upload record once the
        // completed uploads are published.
        uploads_.resize(static_cast<size_t>(requests_per_token));
        for (auto& u : uploads_) {
            DSV41_HIP_CHECK(hipEventCreate(&u.start));
            DSV41_HIP_CHECK(hipEventCreate(&u.done));
        }
    }

    stager_ = std::make_unique<ExpertStager>();
    stager_->init(info.device_id, max_bytes, requests_per_token,
                  [this](uint32_t l, uint32_t e, uint8_t* dst, size_t* n) -> const uint8_t* {
        // Tier-2 holds the expert in the same layout and never moves it: no need to read it twice.
        const size_t gi = static_cast<size_t>(l) * engine_.cfg_.n_routed_experts + e;
        if (const uint8_t* host = gi < zc_exp_host_.size() ? zc_exp_host_[gi] : nullptr; host) {
            const auto& layout = engine_.exp_layout_[l];
            *n = layout.gate_bytes + layout.up_bytes + layout.down_bytes;
            return host;
        }
        *n = stage_expert(l, e, dst);
        return *n ? dst : nullptr;
    });
#ifdef _WIN32
    // Decode commits at most this many staged H2D uploads per eligible layer (0 = all ready ones).
    if (!defer_upload_ && !lane) {
        win_promo_max_jobs_ = win_env_int("DSV41_WIN_PROMOTION_MAX_JOBS", 0);
        win_promo_slack_ = win_env_int("DSV41_WIN_PROMO_SLACK", 1) != 0;
        win_promo_min_cpu_ = std::max(1, win_env_int("DSV41_WIN_PROMO_MIN_CPU", win_promo_slack_ ? 2 : 1));
        std::fprintf(stderr, "[Engine] GPU %d: promo slack=%d (mid-stage staged H2D commits on n_cpu>=%d layers "
                             "+ stage end)\n", info.device_id, win_promo_slack_ ? 1 : 0, win_promo_min_cpu_);
    }
#endif
    std::fprintf(stderr, "[Engine] GPU %d: dynamic VRAM experts, %zu slots, up to %d requests/token%s",
                 info.device_id, num_vram_experts_, dyn_max_requests_, defer_upload_ ? ", separate upload stream" : "");
    if (win_promo_max_jobs_ > 0) std::fprintf(stderr, ", %d staged uploads/commit", win_promo_max_jobs_);
    std::fprintf(stderr, "\n");
}

size_t Dsv41Engine::GpuStage::stage_expert(uint32_t layer, uint32_t expert, uint8_t* dst) const {
    const uint8_t* src[3];
    size_t bytes[3];
    if (!engine_.cpu_experts_->expert_host_ptrs(layer, expert, src, bytes)) return 0;
    std::memcpy(dst, src[0], bytes[0]);
    std::memcpy(dst + bytes[0], src[1], bytes[1]);
    std::memcpy(dst + bytes[0] + bytes[1], src[2], bytes[2]);
    return bytes[0] + bytes[1] + bytes[2];
}

void Dsv41Engine::dyn_begin_token() {
    for (int i = 0; i < stage_count_; ++i) stages_[i]->dyn_tok_requests_ = 0;
    if (dyn_score_.empty()) return;
    ++epoch_token_;
    if (epoch_mode()) ++epoch_stats_.tokens;
    dyn_inc_ /= opts_.dyn_decay;
    if (dyn_inc_ > 1e30f) {
        for (float& v : dyn_score_) v /= dyn_inc_;
        dyn_inc_ = 1.0f;
    }
}

void Dsv41Engine::dyn_note_use(uint32_t l, const int32_t* idx, int k) {
    float* sc = dyn_score_.data() + static_cast<size_t>(l) * cfg_.n_routed_experts;
    for (int r = 0; r < k; ++r) sc[idx[r]] += dyn_inc_;
}

void Dsv41Engine::dyn_clear_pending(int tier) {
    for (auto& p : dyn_pending_) {
        if (p == tier + 1) p = 0;
    }
}

bool Dsv41Engine::resident_anywhere(size_t gi) const {
    for (int i = 0; i < stage_count_; ++i) {
        const auto& ptrs = stages_[i]->vram_exp_ptr_;
        if (gi < ptrs.size() && ptrs[gi]) return true;
    }
    return false;
}

void Dsv41Engine::drop_from_other_tiers(size_t gi, const GpuStage* keep) {
    const uint32_t l = static_cast<uint32_t>(gi / cfg_.n_routed_experts);
    const int32_t e = static_cast<int32_t>(gi % cfg_.n_routed_experts);
    for (int i = 0; i < stage_count_; ++i) {
        auto& stage = *stages_[i];
        if (&stage == keep || !stage.vram_exp_ptr_[gi]) continue;
        // Work already queued on that device may still read the slot; later uploads into it are
        // ordered behind that work on the same device.
        stage.vram_exp_ptr_[gi] = nullptr;
        for (int s = stage.dyn_slots_.begin(l); s < stage.dyn_slots_.end(l); ++s) {
            if (stage.dyn_slots_.owner(s) == e) stage.dyn_slots_.set_owner(s, ExpertSlots::kEmpty);
        }
    }
}

void Dsv41Engine::dyn_demote_to_lane(uint32_t l, int32_t expert) {
    if (!expert_mode_ || stage_count_ < 2 || expert < 0 || dyn_score_.empty()) return;
    GpuStage* lane = stages_[1].get();
    if (!lane || !lane->dyn_ || !lane->stager_ || lane->dyn_tok_requests_ >= lane->dyn_max_requests_) return;
    const size_t gi = static_cast<size_t>(l) * cfg_.n_routed_experts + static_cast<size_t>(expert);
    if (dyn_pending_[gi] || resident_anywhere(gi)) return;
    bool has_empty = false;
    for (int s = lane->dyn_slots_.begin(l); s < lane->dyn_slots_.end(l) && !has_empty; ++s) {
        has_empty = lane->dyn_slots_.owner(s) == ExpertSlots::kEmpty;
    }
    if (!has_empty) return;
    // Same request path as dyn_request: lane_pump uploads it into the layer's weakest (empty) slot later.
    const size_t queue = static_cast<size_t>(lane->dyn_max_requests_) * (epoch_mode() ? opts_.placement_lag + 1 : 1);
    if (lane->stager_->request(l, static_cast<uint32_t>(expert), queue, epoch_token_)) {
        dyn_pending_[gi] = static_cast<uint8_t>(lane->tier + 1);
        ++lane->dyn_tok_requests_;
    }
}

bool Dsv41Engine::GpuStage::has_free_upload() const {
    for (const auto& u : uploads_) {
        if (u.slot < 0) return true;
    }
    return false;
}

int Dsv41Engine::GpuStage::dyn_publish_uploads() {
    const size_t E = engine_.cfg_.n_routed_experts;
    int published = 0;
    const bool epoch = engine_.epoch_mode();
    for (auto& u : uploads_) {
        if (u.slot < 0) continue;
        if (epoch) {
            // TokenEpoch: every call site is a fixed point of the token, so publish whatever is in flight there.
            engine_.epoch_wait_event(u.done);
        } else {
            const hipError_t status = hipEventQuery(u.done);
            if (status == hipErrorNotReady) continue;
            DSV41_HIP_CHECK(status);
        }
        float upload_ms = 0.0f;
        DSV41_HIP_CHECK(hipEventElapsedTime(&upload_ms, u.start, u.done));
        vram_upload_ms_ += upload_ms;
        engine_.drop_from_other_tiers(u.expert, this);
        vram_exp_ptr_[u.expert] = dyn_slot_ptr_[static_cast<size_t>(u.slot)];
        dyn_slots_.set_owner(u.slot, static_cast<int32_t>(u.expert % E));
        engine_.dyn_pending_[u.expert] = 0;
        u.slot = -1;
        ++published;
    }
    return published;
}

int Dsv41Engine::GpuStage::dyn_commit_ready(int max_jobs, bool demote) {
    const size_t E = engine_.cfg_.n_routed_experts;
    const auto& score = engine_.dyn_score_;
    auto& pending = engine_.dyn_pending_;
    int swaps = 0;
    int committed = 0; // H2D uploads issued by this call
    ExpertStager::Ready r;
    // A buffer left in the stager's ready queue keeps its staging buffer (state "ready", never reused
    // by the worker) and its pending mark, so dyn_request does not ask again; a later call commits it.
    while ((max_jobs <= 0 || committed < max_jobs) &&
           (!defer_upload_ || has_free_upload() || dyn_publish_uploads() > 0)) {
        if (!dyn_pop(r)) break;
        const size_t row = static_cast<size_t>(r.layer) * E;
        const size_t gi = row + r.exp_id;
        pending[gi] = 0;
        if (r.buf < 0) continue; // Host read failed.

        const auto [victim, vscore] = dyn_slots_.weakest(r.layer, score.data() + row);
        const auto stream = defer_upload_ ? upload_stream_ : stream_;
        // An expert lane hit may move up into GPU 0; it leaves the lane once mapped here.
        if (victim >= 0 && !vram_exp_ptr_[gi] && score[gi] > engine_.opts_.dyn_margin * vscore) {
            const int owner = dyn_slots_.owner(victim);
            if (owner >= 0) vram_exp_ptr_[row + owner] = nullptr;
            dyn_slots_.set_owner(victim, ExpertSlots::kEmpty);
            uint8_t* dst = dyn_slot_ptr_[static_cast<size_t>(victim)];

            Upload* upload = nullptr;
            if (defer_upload_) {
                // The old owner is unmapped above; work already queued on stream_ may still read
                // it, so the upload waits for that work. The slot is published once complete.
                for (auto& u : uploads_) {
                    if (u.slot < 0) { upload = &u; break; }
                }
                DSV41_HIP_CHECK(hipEventRecord(upload_gate_, stream_));
                DSV41_HIP_CHECK(hipStreamWaitEvent(stream, upload_gate_, 0));
                DSV41_HIP_CHECK(hipEventRecord(upload->start, stream));
            }
            const hipError_t copy = hipMemcpyAsync(dst, r.host, r.nbytes, hipMemcpyHostToDevice, stream);
            ++committed;
            // DSV41_WIN_DYN_DEMOTE: the evicted owner (now unmapped here) may move to an empty lane slot.
            if (demote && copy == hipSuccess && owner >= 0) engine_.dyn_demote_to_lane(r.layer, owner);
            if (copy != hipSuccess) {
                std::fprintf(stderr, "[Engine] GPU %d: expert upload failed: %s\n", info.device_id,
                             hipGetErrorString(copy));
                (void)hipGetLastError();
            } else if (upload) {
                DSV41_HIP_CHECK(hipEventRecord(upload->done, stream));
                upload->slot = victim;
                upload->expert = gi;
                dyn_slots_.set_owner(victim, ExpertSlots::kBusy);
                pending[gi] = static_cast<uint8_t>(tier + 1);
            } else {
                // Readers of the new mapping run in the same stream as this upload.
                engine_.drop_from_other_tiers(gi, this);
                dyn_slots_.set_owner(victim, static_cast<int32_t>(r.exp_id));
                vram_exp_ptr_[gi] = dst;
                ++swaps;
            }
        }
        stager_->release(r.buf, stream);
    }
    return swaps;
}

void Dsv41Engine::dyn_request(uint32_t l, const int32_t* idx, int n, GpuStage* const* tiers, int n_tiers,
                              int tokens) {
    const size_t row = static_cast<size_t>(l) * cfg_.n_routed_experts;
    float weakest[2] = {};
    bool usable[2] = {};
    bool scanned = false;
    for (int i = 0; i < n; ++i) {
        bool any = false;
        for (int t = 0; t < n_tiers; ++t) {
            usable[t] = tiers[t]->dyn_ && tiers[t]->dyn_tok_requests_ < tiers[t]->dyn_max_requests_;
            any |= usable[t];
        }
        if (!any) break;
        const size_t gi = row + idx[i];
        bool resident = false;
        for (int t = 0; t < n_tiers; ++t) resident |= tiers[t]->vram_exp_ptr_[gi] != nullptr;
        if (dyn_pending_[gi] || resident) continue;
        if (!scanned) {
            for (int t = 0; t < n_tiers; ++t) {
                weakest[t] = tiers[t]->dyn_ ? tiers[t]->dyn_slots_.weakest(l, dyn_score_.data() + row).second
                                            : std::numeric_limits<float>::infinity();
            }
            scanned = true;
        }
        for (int t = 0; t < n_tiers; ++t) usable[t] = usable[t] && weakest[t] < std::numeric_limits<float>::infinity();
        const int t = choose_promotion_tier(dyn_score_[gi], opts_.dyn_margin, weakest, usable, n_tiers);
        // TokenEpoch keeps requests until token r + lag, so the queue holds lag + 1 tokens of requests.
        const size_t queue = static_cast<size_t>(tiers[t >= 0 ? t : 0]->dyn_max_requests_) * tokens *
                             (epoch_mode() ? static_cast<size_t>(opts_.placement_lag + 1) : 1);
        if (t >= 0 && tiers[t]->stager_->request(l, static_cast<uint32_t>(idx[i]), queue, epoch_token_)) {
            dyn_pending_[gi] = static_cast<uint8_t>(tiers[t]->tier + 1);
            ++tiers[t]->dyn_tok_requests_;
        }
    }
}

#ifdef _WIN32
// Tier-2.5: hottest experts that are neither VRAM-resident nor in Tier-2, read into ordinary private 4 KiB
// pages (no hipHostRegister, no device pointer, no VirtualLock). Same per-expert layout as Tier-2
// ([gate|up|down] at a 256-byte aligned slab offset). Runs after Tier-2 and init_cpu_experts(); the caller
// publishes cpu_exp_host_ once with set_pinned_pool(). Any failure keeps the slabs completed so far, and the
// rest of the experts stay on the mmap path.
void Dsv41Engine::init_win_cpu_expert_pool() {
    if (!opts_.mmap_experts || stage_count_ <= 0 || !stages_[0]) return;
    if (!cpu_exp_host_.empty() || !cpu_exp_slabs_.empty()) return;  // never rebuild a published pool
    // Generic offload (off_n_ > 0 without Tier-2) copies expert_host_ptrs() sources straight to the GPU;
    // keep that configuration unchanged and private RAM out of direct H2D.
    for (int i = 0; i < stage_count_; ++i) {
        if (!stages_[i]) continue;
        const auto& st = *stages_[i];
        if (st.off_n_ > 0 && st.zc_exp_dev_.empty()) {
            std::fprintf(stderr, "[Engine] Tier-2.5 CPU: skipped (GPU %d uses the generic direct-H2D offload path)\n",
                         st.info.device_id);
            return;
        }
    }

    // Budget: EngineOptions::ram_tier_bytes (unset = auto, 0 = off). DSV41_WIN_CPU_RAM_GIB, when set, overrides it:
    // auto = as much as the safe budget allows, 0 = off, N = at most N GiB.
    uint64_t requested_bytes = std::numeric_limits<uint64_t>::max();
    const char* env = std::getenv("DSV41_WIN_CPU_RAM_GIB");
    const bool env_set = env && env[0] != '\0';
    bool auto_mode = env_set ? std::strcmp(env, "auto") == 0 : !opts_.ram_tier_bytes.has_value();
    if (!env_set && opts_.ram_tier_bytes) {
        if (*opts_.ram_tier_bytes == 0) {
            std::fprintf(stderr, "[Engine] Tier-2.5 CPU: disabled (ram_tier_bytes=0)\n");
            return;
        }
        requested_bytes = *opts_.ram_tier_bytes;
    } else if (!auto_mode) {
        char* end = nullptr;
        const double v = std::strtod(env, &end);
        if (end == env || *end != '\0' || !std::isfinite(v) || v < 0.0) {
            std::fprintf(stderr, "[Engine] Tier-2.5 CPU: disabled (invalid DSV41_WIN_CPU_RAM_GIB=%s, expected auto "
                                 "or a non-negative number of GiB)\n", env);
            return;
        }
        if (v == 0.0) {
            std::fprintf(stderr, "[Engine] Tier-2.5 CPU: disabled (DSV41_WIN_CPU_RAM_GIB=0)\n");
            return;
        }
        const double bytes = v * static_cast<double>(kGiBBytes);
        requested_bytes = bytes >= 18446744073709551616.0 ? std::numeric_limits<uint64_t>::max()
                                                          : static_cast<uint64_t>(bytes);
    }

    MEMORYSTATUSEX ms{};
    if (!win_memory_status(ms)) {
        std::fprintf(stderr, "[Engine] Tier-2.5 CPU: skipped (GlobalMemoryStatusEx failed)\n");
        return;
    }
    const WinRamReserve rsv = win_ram_reserve(ms, engram_cache_budget_bytes_);

    const double t0 = now_sec();
    const uint32_t L = cfg_.num_hidden_layers;
    const uint32_t E = cfg_.n_routed_experts;
    const size_t total = static_cast<size_t>(L) * E;
    uint64_t allocated_bytes = 0;
    uint64_t unbuffered_bytes = 0;
    size_t added = 0;
    try {
        // Combined table: Tier-2 host pointers first, Tier-2.5 entries added below.
        cpu_exp_host_.assign(total, nullptr);
        const auto& zc = stages_[0]->zc_exp_host_;
        if (zc.size() == total) std::copy(zc.begin(), zc.end(), cpu_exp_host_.begin());

        std::vector<uint32_t> counts(total, 1);
        if (!opts_.expert_profile_path.empty()) {
            FileHandle pf;
            if (pf.open_readonly(opts_.expert_profile_path, nullptr) &&
                pf.size() >= counts.size() * sizeof(uint32_t)) {
                (void)pf.pread_all(0, counts.data(), counts.size() * sizeof(uint32_t), nullptr);
            }
        }
        struct CpuCand {
            uint32_t l, e;
            size_t bytes;
            uint32_t cnt;
        };
        std::vector<CpuCand> cands;
        cands.reserve(total);
        uint64_t remaining_packed_bytes = 0;
        for (uint32_t l = 0; l < L; ++l) {
            const size_t eb = exp_layout_[l].gate_bytes + exp_layout_[l].up_bytes + exp_layout_[l].down_bytes;
            for (uint32_t e = 0; e < E; ++e) {
                const size_t gi = static_cast<size_t>(l) * E + e;
                if (resident_anywhere(gi)) continue;
                if (cpu_exp_host_[gi]) continue;
                cands.push_back({l, e, eb, counts[gi]});
                remaining_packed_bytes = sat_add_u64(remaining_packed_bytes, align_up(eb, 256));
            }
        }
        // Same order as Tier-2: count descending, ties keep layer / expert order.
        std::stable_sort(cands.begin(), cands.end(), [](const CpuCand& a, const CpuCand& b) {
            return a.cnt > b.cnt;
        });

        const uint64_t physical_budget = win_physical_budget(ms, rsv);
        const uint64_t commit_budget = win_commit_budget(ms, rsv);
        const uint64_t budget = std::min({remaining_packed_bytes, requested_bytes, physical_budget, commit_budget});
        char mode[64];
        if (auto_mode) std::snprintf(mode, sizeof(mode), "auto");
        else std::snprintf(mode, sizeof(mode), "max %.2f GiB", static_cast<double>(requested_bytes) / kGiB);
        std::fprintf(stderr, "[Engine] Tier-2.5 budget: %s, avail=%.1f GiB, commit=%.1f GiB, reserve=%.1f GiB "
                             "(commit %.1f, engram %.2f, transient %.1f), remaining=%.2f GiB -> %.2f GiB\n",
                     mode, static_cast<double>(ms.ullAvailPhys) / kGiB, static_cast<double>(ms.ullAvailPageFile) / kGiB,
                     static_cast<double>(rsv.physical_reserve) / kGiB, static_cast<double>(rsv.commit_reserve) / kGiB,
                     static_cast<double>(rsv.future_cache) / kGiB, static_cast<double>(rsv.transient) / kGiB,
                     static_cast<double>(remaining_packed_bytes) / kGiB, static_cast<double>(budget) / kGiB);

        constexpr uint64_t kSlabMax = 8ull << 30;
        for (size_t next = 0; next < cands.size();) {
            // Current safe budget (already-allocated slabs are part of the current availability, so they are
            // subtracted from the initial budget only).
            MEMORYSTATUSEX now{};
            if (!win_memory_status(now)) {
                std::fprintf(stderr, "[Engine] Tier-2.5 CPU: GlobalMemoryStatusEx failed, stopping\n");
                break;
            }
            const uint64_t cap = std::min({sat_sub_u64(budget, allocated_bytes), win_physical_budget(now, rsv),
                                           win_commit_budget(now, rsv), kSlabMax});
            const size_t max_slab_bytes = static_cast<size_t>(cap);
            const size_t payload_limit = max_slab_bytes & ~size_t{4095};
            const size_t begin = next;
            std::vector<size_t> offsets;
            size_t slab_bytes = 0;
            for (; next < cands.size(); ++next) {
                const size_t off = static_cast<size_t>(align_up(slab_bytes, 256));
                if (off + cands[next].bytes > payload_limit) break;
                offsets.push_back(off);
                slab_bytes = off + cands[next].bytes;
            }
            if (offsets.empty()) break;  // the next expert does not fit the remaining budget: done
            cpu_exp_slabs_.reserve(cpu_exp_slabs_.size() + 1);  // ownership transfer below cannot throw
            struct SlabMemory {
                os::LargePageAlloc alloc;
                ~SlabMemory() { os::free_large_pages(alloc); }
            } memory{os::alloc_large_pages_or_4k(slab_bytes, max_slab_bytes,
                                                 opts_.ram_tier_lock == RamTierLock::LargePages ||
                                                     opts_.ram_tier_lock == RamTierLock::Auto)};
            auto& alloc = memory.alloc;
            if (!alloc.ptr) {
                std::fprintf(stderr, "[Engine] Tier-2.5 CPU: slab %zu allocation (%.2f GiB) failed, keeping %.2f GiB\n",
                             cpu_exp_slabs_.size(), static_cast<double>(slab_bytes) / kGiB,
                             static_cast<double>(allocated_bytes) / kGiB);
                break;
            }
            auto* slab = static_cast<uint8_t*>(alloc.ptr);

            std::vector<size_t> read_order(offsets.size());
            std::iota(read_order.begin(), read_order.end(), begin);
            std::sort(read_order.begin(), read_order.end(), [&](size_t a, size_t b) {
                return cands[a].l != cands[b].l ? cands[a].l < cands[b].l : cands[a].e < cands[b].e;
            });
            std::vector<GgufModel::ReadJob> jobs;
            jobs.reserve(offsets.size() * 3);
            for (const size_t i : read_order) {
                const auto& c = cands[i];
                const auto& le = exp_layout_[c.l];
                uint8_t* dst = slab + offsets[i - begin];
                jobs.push_back({le.gate_t, static_cast<uint64_t>(c.e) * le.gate_bytes, dst, le.gate_bytes});
                jobs.push_back({le.up_t, static_cast<uint64_t>(c.e) * le.up_bytes, dst + le.gate_bytes, le.up_bytes});
                jobs.push_back({le.down_t, static_cast<uint64_t>(c.e) * le.down_bytes,
                                dst + le.gate_bytes + le.up_bytes, le.down_bytes});
            }
            // used_unbuffered == false is a valid result (buffered fallback inside read_slices_parallel).
            bool used_unbuffered = false;
            std::string local_err;
            const bool ok = gguf_.read_slices_parallel(jobs, kLoadThreads, &local_err, true, &used_unbuffered);
            if (!ok) {
                std::fprintf(stderr, "[Engine] Tier-2.5 CPU: slab %zu read failed (%s), discarding it and keeping "
                                     "%.2f GiB\n", cpu_exp_slabs_.size(), local_err.c_str(),
                             static_cast<double>(allocated_bytes) / kGiB);
                break;
            }
            MEMORYSTATUSEX after{};
            if (!win_memory_status(after) || win_reserve_breached(after, rsv)) {
                std::fprintf(stderr, "[Engine] Tier-2.5 CPU: slab %zu (%.2f GiB) breaches the RAM reserve "
                                     "(avail=%.1f GiB, commit=%.1f GiB), discarding it and keeping %.2f GiB\n",
                             cpu_exp_slabs_.size(), static_cast<double>(alloc.allocated_bytes) / kGiB,
                             static_cast<double>(after.ullAvailPhys) / kGiB,
                             static_cast<double>(after.ullAvailPageFile) / kGiB,
                             static_cast<double>(allocated_bytes) / kGiB);
                break;
            }
            // Every read of this slab succeeded: transfer ownership, then add its experts to the table.
            cpu_exp_slabs_.push_back(alloc);
            allocated_bytes += alloc.allocated_bytes;
            if (used_unbuffered) unbuffered_bytes += alloc.allocated_bytes;
            alloc = {};
            for (size_t i = 0; i < offsets.size(); ++i) {
                const auto& c = cands[begin + i];
                cpu_exp_host_[static_cast<size_t>(c.l) * E + c.e] = slab + offsets[i];
            }
            added += offsets.size();
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[Engine] Tier-2.5 CPU: build stopped (%s)\n", e.what());
        if (cpu_exp_host_.size() != total) {
            // The table itself is incomplete: drop Tier-2.5 entirely (nothing is published yet).
            cpu_exp_host_.clear();
            for (const auto& slab : cpu_exp_slabs_) os::free_large_pages(slab);
            cpu_exp_slabs_.clear();
            allocated_bytes = unbuffered_bytes = 0;
            added = 0;
        }
    }
    cpu_exp_bytes_ = static_cast<size_t>(allocated_bytes);
    cpu_exp_count_ = added;
    if (added == 0) {
        // No Tier-2.5 expert: the caller publishes Tier-2 alone, exactly as before.
        cpu_exp_host_.clear();
        std::fprintf(stderr, "[Engine] Tier-2.5 CPU: 0 experts\n");
        return;
    }
    const char* io = unbuffered_bytes == allocated_bytes ? "unbuf" : (unbuffered_bytes ? "mixed" : "buf");
    size_t large_slabs = 0;
    for (const auto& slab : cpu_exp_slabs_) large_slabs += slab.page_bytes > 4096;
    std::fprintf(stderr, "[Engine] Tier-2.5 CPU: %zu experts, %.2f GiB, %zu slabs, pages=%s, io=%s, %.1f s\n",
                 cpu_exp_count_, static_cast<double>(cpu_exp_bytes_) / kGiB, cpu_exp_slabs_.size(),
                 large_slabs == cpu_exp_slabs_.size() ? "large" : (large_slabs ? "mixed" : "4K"), io, now_sec() - t0);
    lock_win_cpu_expert_pool(large_slabs);
}

// EngineOptions::ram_tier_lock for the Tier-2.5 slabs (large pages are never paged out and need nothing here).
//   MinWs: raise the hard minimum working set by the 4K slab bytes, so the working-set manager keeps them.
//   Lock:  MinWs, then VirtualLock every 4K slab.
//   Auto:  large pages when the privilege allows (at allocation), else MinWs.
// A failure is logged and leaves the slabs as ordinary pageable memory (the Off behavior).
void Dsv41Engine::lock_win_cpu_expert_pool(size_t large_slabs) {
    const RamTierLock mode = opts_.ram_tier_lock;
    if (mode == RamTierLock::Off || cpu_exp_slabs_.empty()) return;
    uint64_t small_bytes = 0;
    for (const auto& slab : cpu_exp_slabs_) {
        if (slab.page_bytes <= 4096) small_bytes += slab.allocated_bytes;
    }
    const char* name = mode == RamTierLock::MinWs ? "minws" : mode == RamTierLock::Lock ? "lock"
                     : mode == RamTierLock::LargePages ? "large-pages" : "auto";
    if (small_bytes == 0) {
        std::fprintf(stderr, "[Engine] Tier-2.5 lock=%s: all %zu slabs use large pages (not pageable)\n", name, large_slabs);
        return;
    }
    if (mode == RamTierLock::LargePages) {
        std::fprintf(stderr, "[Engine] Tier-2.5 lock=large-pages: %.2f GiB in 4K slabs (SeLockMemoryPrivilege missing?), "
                             "left pageable\n", static_cast<double>(small_bytes) / kGiB);
        return;
    }
    HANDLE proc = GetCurrentProcess();
    SIZE_T cur_min = 0, cur_max = 0;
    DWORD flags = 0;
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessWorkingSetSizeEx(proc, &cur_min, &cur_max, &flags) ||
        !K32GetProcessMemoryInfo(proc, &pmc, sizeof(pmc))) {
        std::fprintf(stderr, "[Engine] Tier-2.5 lock=%s: working-set query failed (%lu), left pageable\n", name,
                     GetLastError());
        return;
    }
    // The slabs are already resident (just read), so they are part of WorkingSetSize; 2 GiB covers the
    // pages VirtualLock and the decode path add on top.
    const uint64_t want_min = static_cast<uint64_t>(pmc.WorkingSetSize) + 2ull * kGiBBytes;
    const uint64_t want_max = std::max<uint64_t>(cur_max, want_min + 2ull * kGiBBytes);
    if (!SetProcessWorkingSetSizeEx(proc, static_cast<SIZE_T>(want_min), static_cast<SIZE_T>(want_max),
                                    QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
        std::fprintf(stderr, "[Engine] Tier-2.5 lock=%s: SetProcessWorkingSetSizeEx(min %.1f GiB) failed (%lu), "
                             "left pageable\n", name, static_cast<double>(want_min) / kGiB, GetLastError());
        return;
    }
    size_t locked = 0;
    if (mode == RamTierLock::Lock) {
        for (const auto& slab : cpu_exp_slabs_) {
            if (slab.page_bytes > 4096) continue;
            if (VirtualLock(slab.ptr, slab.allocated_bytes)) ++locked;
            else std::fprintf(stderr, "[Engine] Tier-2.5 lock: VirtualLock of a %.2f GiB slab failed (%lu)\n",
                              static_cast<double>(slab.allocated_bytes) / kGiB, GetLastError());
        }
    }
    std::fprintf(stderr, "[Engine] Tier-2.5 lock=%s: hard minimum working set %.1f GiB (%.2f GiB of 4K slabs)%s\n",
                 name, static_cast<double>(want_min) / kGiB, static_cast<double>(small_bytes) / kGiB,
                 mode == RamTierLock::Lock ? (", " + std::to_string(locked) + " slabs VirtualLocked").c_str() : "");
}
#endif

void Dsv41Engine::start_expert_warmup() {
    if (!opts_.mmap_experts || !opts_.warm_experts) return;
    const uint32_t L = cfg_.num_hidden_layers;
    const uint32_t E = cfg_.n_routed_experts;

    std::vector<uint32_t> counts(static_cast<size_t>(L) * E, 1);
    if (!opts_.expert_profile_path.empty()) {
        FileHandle pf;
        if (pf.open_readonly(opts_.expert_profile_path, nullptr) &&
            pf.size() >= counts.size() * sizeof(uint32_t)) {
            (void)pf.pread_all(0, counts.data(), counts.size() * sizeof(uint32_t), nullptr);
        }
    }
    // RAM-side experts only, hottest first (ties: layer order, which is also the order they are needed).
    std::vector<uint32_t> order;
    order.reserve(counts.size());
    for (uint32_t i = 0; i < L * E; ++i) {
        if (resident_anywhere(i)) continue;
#ifdef _WIN32
        if (i < cpu_exp_host_.size() && cpu_exp_host_[i]) continue;  // Tier-2 / Tier-2.5 RAM copy
#endif
        // Tier-2 alone (Tier-2.5 disabled or not built).
        if (stage_count_ > 0) {
            const auto& zc = stages_[0]->zc_exp_host_;
            if (i < zc.size() && zc[i]) continue;
        }
        order.push_back(i);
    }
    if (order.empty()) {
        std::fprintf(stderr, "[Engine] expert warm-up skipped: 0 remaining\n");
        return;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](uint32_t a, uint32_t b) { return counts[a] > counts[b]; });

#ifdef _WIN32
    // I/O budget = the remaining mmap experts, bounded by the same RAM reserve as Tier-2.5; PTE touches
    // keep their own smaller cap so the working set does not grow into a trim storm.
    MEMORYSTATUSEX ms{};
    if (!win_memory_status(ms)) {
        std::fprintf(stderr, "[Engine] expert warm-up skipped: GlobalMemoryStatusEx failed\n");
        return;
    }
    const WinRamReserve rsv = win_ram_reserve(ms, engram_cache_budget_bytes_);
    uint64_t remaining_expert_bytes = 0;
    for (const uint32_t i : order) {
        const auto& le = exp_layout_[i / E];
        remaining_expert_bytes += le.gate_bytes + le.up_bytes + le.down_bytes;
    }
    const uint64_t warm_budget = win_physical_budget(ms, rsv);
    const uint64_t io_cap = std::min(remaining_expert_bytes, warm_budget);
    if (io_cap == 0) {
        std::fprintf(stderr, "[Engine] expert warm-up skipped: no RAM budget (avail=%.1f GiB, reserve=%.1f GiB + "
                             "engram %.2f GiB + transient %.1f GiB)\n", static_cast<double>(ms.ullAvailPhys) / kGiB,
                     static_cast<double>(rsv.physical_reserve) / kGiB, static_cast<double>(rsv.future_cache) / kGiB,
                     static_cast<double>(rsv.transient) / kGiB);
        return;
    }
    const uint64_t pte_cap = std::min({io_cap, uint64_t{64} << 30, static_cast<uint64_t>(ms.ullTotalPhys / 3)});
    std::fprintf(stderr, "[Engine] expert warm-up: %zu experts, %.2f GiB remaining, io_cap=%.2f GiB, pte_cap=%.2f GiB\n",
                 order.size(), static_cast<double>(remaining_expert_bytes) / kGiB, static_cast<double>(io_cap) / kGiB,
                 static_cast<double>(pte_cap) / kGiB);
#endif

    warm_thread_ = std::thread([this, order = std::move(order), E
#ifdef _WIN32
                                , io_cap, pte_cap, rsv
#endif
                                ]() {
        // A few synchronous readers: each read waits for its own I/O, so warm-up keeps a bounded
        // queue (kWarmThreads x 16 MiB) and demand faults from decode are never stuck far behind it.
#ifdef _WIN32
        constexpr int kWarmThreads = 2;
        constexpr uint64_t kRecheckBytes = 1ull << 30;  // memory status re-check interval per worker
#else
        constexpr int kWarmThreads = 4;
#endif
        constexpr size_t kScratch = 16ull << 20;
        const double t0 = now_sec();
        std::atomic<size_t> next{0};
        std::atomic<uint64_t> bytes{0};
#ifdef _WIN32
        // Whole experts are reserved against io_cap (CAS) before their G/U/D are warmed, so concurrent
        // workers never overshoot it; `bytes` counts the slices that were actually warmed.
        std::atomic<uint64_t> reserved{0};
        std::atomic<bool> budget_stop{false};
        std::atomic<bool> reserve_hit{false};
#endif
        auto worker = [&]() {
#ifdef _WIN32
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            uint64_t since_check = 0;
#endif
            std::unique_ptr<uint8_t[]> scratch(new uint8_t[kScratch]);
            while (!warm_stop_.load(std::memory_order_relaxed)) {
#ifdef _WIN32
                if (budget_stop.load(std::memory_order_relaxed)) break;
#endif
                const size_t j = next.fetch_add(1, std::memory_order_relaxed);
                if (j >= order.size()) break;
                const GgufTensorInfo* t[3];
                uint64_t off[3];
                size_t n[3];
                if (!cpu_experts_->expert_slices(order[j] / E, order[j] % E, t, off, n)) break;
#ifdef _WIN32
                const uint64_t need = static_cast<uint64_t>(n[0]) + n[1] + n[2];
                uint64_t start = reserved.load(std::memory_order_relaxed);
                bool fits = true;
                do {
                    // reserved never exceeds io_cap, so io_cap - start cannot wrap.
                    if (need > io_cap - start) {
                        fits = false;
                        break;
                    }
                } while (!reserved.compare_exchange_weak(start, start + need, std::memory_order_relaxed));
                if (!fits) {
                    budget_stop.store(true, std::memory_order_relaxed);
                    break;
                }
                uint64_t at = start;
                for (int k = 0; k < 3; ++k) {
                    const size_t touch_flag = at < pte_cap ? kScratch : 0;
                    if (gguf_.warm_tensor_slice(*t[k], off[k], n[k], scratch.get(), touch_flag)) {
                        bytes.fetch_add(n[k], std::memory_order_relaxed);
                    }
                    at += n[k];
                }
                since_check += need;
                if (since_check >= kRecheckBytes) {
                    since_check = 0;
                    MEMORYSTATUSEX now{};
                    if (!win_memory_status(now) || win_reserve_breached(now, rsv)) {
                        reserve_hit.store(true, std::memory_order_relaxed);
                        budget_stop.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
#else
                for (int k = 0; k < 3; ++k) {
                    bytes.fetch_add(n[k], std::memory_order_relaxed);
                    (void)gguf_.warm_tensor_slice(*t[k], off[k], n[k], scratch.get(), kScratch);
                }
#endif
            }
        };
        std::vector<std::thread> th;
        for (int i = 1; i < kWarmThreads; ++i) th.emplace_back(worker);
        worker();
        for (auto& x : th) x.join();
        if (!warm_stop_.load()) {
#ifdef _WIN32
            std::fprintf(stderr, "[Engine] expert warm-up done: %.1f GiB warmed, %.1f GiB reserved (io_cap %.1f GiB)%s "
                                 "in %.1f s\n", static_cast<double>(bytes.load()) / kGiB,
                         static_cast<double>(reserved.load()) / kGiB, static_cast<double>(io_cap) / kGiB,
                         reserve_hit.load() ? ", stopped at the RAM reserve" : "", now_sec() - t0);
#else
            std::fprintf(stderr, "[Engine] expert warm-up done: %.1f GiB in %.1f s\n",
                         static_cast<double>(bytes.load()) / (1024.0 * 1024.0 * 1024.0), now_sec() - t0);
#endif
        }
    });
}

void Dsv41Engine::GpuStage::build_rope_freqs() {
    const auto& cfg_ = engine_.cfg_;
    std::vector<float> fw, fc;
    compute_rope_freqs_host(fw, static_cast<int>(cfg_.qk_rope_head_dim), cfg_.rope_theta,
                            0, 1.0f, 0.0f, 0.0f);
    compute_rope_freqs_host(fc, static_cast<int>(cfg_.qk_rope_head_dim), cfg_.compress_rope_theta,
                            static_cast<int>(cfg_.rope_orig_ctx), cfg_.rope_factor,
                            cfg_.rope_beta_fast, cfg_.rope_beta_slow);
    d_freqs_win_.alloc(fw.size() * sizeof(float));
    d_freqs_comp_.alloc(fc.size() * sizeof(float));
    DSV41_HIP_CHECK(hipMemcpy(d_freqs_win_.data(), fw.data(), fw.size() * sizeof(float), hipMemcpyHostToDevice));
    DSV41_HIP_CHECK(hipMemcpy(d_freqs_comp_.data(), fc.data(), fc.size() * sizeof(float), hipMemcpyHostToDevice));
}

size_t Dsv41Engine::GpuStage::kv_and_scratch(int first, int end, bool allocate) {
    const auto& cfg_ = engine_.cfg_;
    const auto& opts_ = engine_.opts_;
    const bool final_stage = end == static_cast<int>(cfg_.num_hidden_layers);
    const bool dual = engine_.stage_count_ == 2;
    size_t bytes = 0;
    auto alloc = [&](HipBuffer& buffer, size_t size, bool zero = false) {
        bytes += align_up(size, 64 * 1024);
        if (allocate) {
            if (zero) buffer.alloc_zero(size);
            else buffer.alloc(size);
        }
    };
    const size_t D = cfg_.hidden_size;
    const size_t H = cfg_.hc_mult;
    const size_t Nh = cfg_.num_attention_heads;
    const size_t dh = cfg_.head_dim;
    const size_t FF = cfg_.moe_intermediate_size;
    const size_t max_ctx = static_cast<size_t>(opts_.max_context);

    alloc(d_win_kv_, static_cast<size_t>(end - first) * cfg_.sliding_window * dh * sizeof(float), true);

    const size_t n_kv_src = cfg_.kv_source_layer_ids.size();
    // The vectors stay indexed by model source, including the receive-side prefix cache.
    d_ckv_.resize(n_kv_src);
    d_ik_.resize(n_kv_src);
    d_comp_pair_ck_.resize(n_kv_src);
    d_comp_pair_cg_.resize(n_kv_src);
    std::vector<bool> needed(n_kv_src, false);
    for (int l = first; l < end; ++l) {
        const int source = cfg_.topo[l].kv_src_idx;
        if (source >= 0) needed[source] = true;
    }
    size_t history = 0;
    for (size_t i = 0; i < n_kv_src; ++i) {
        if (!needed[i]) continue;
        const int owner = static_cast<int>(cfg_.kv_source_layer_ids[i]);
        const size_t ratio = cfg_.topo[owner].compress_ratio;
        const size_t capacity = (max_ctx + ratio - 1) / ratio + 2;
        alloc(d_ckv_[i], capacity * ckv_row_bytes(dh), true);
        alloc(d_ik_[i], capacity * ik_row_bytes(cfg_.index_head_dim), true);
        history += capacity * (ckv_row_bytes(dh) + ik_row_bytes(cfg_.index_head_dim));
        if (owner >= first && owner < end && ratio == 2) {
            alloc(d_comp_pair_ck_[i], 2 * dh * sizeof(float), true);
            alloc(d_comp_pair_cg_[i], 2 * dh * sizeof(float), true);
        }
    }
    if (allocate && history) {
        std::fprintf(stderr, "[Engine] GPU %d: compressed KV + Indexer keys: %.1f MiB (packed 4-bit, ctx=%zu)\n", info.device_id,
                     static_cast<double>(history) / (1024.0 * 1024.0), max_ctx);
    }
    if (dual && !engine_.expert_mode_) alloc(boundary_, kBoundaryBufferBytes);
    // Both RoPE tables and the five IQ tables each fit in one allocation page.
    bytes += 7 * 64 * 1024;

    // Activation scratch on GPU
    alloc(d_h_a_, H * D * sizeof(float));
    alloc(d_h_b_, H * D * sizeof(float));
    alloc(d_hc_mix_tmp_, 32 * sizeof(float));
    if (gpu_hc_fused_supported(H, D)) alloc(d_hc_fuse_, gpu_hc_fused_scratch_bytes(D), true);
    alloc(d_tickets_, 16 * sizeof(unsigned int), true);
    alloc(d_pre_cur_, H * sizeof(float));
    alloc(d_pre_next_, H * sizeof(float));
    alloc(d_post_, H * sizeof(float));
    alloc(d_comb_, H * H * sizeof(float));
    alloc(d_x_, (D + kRouteTail) * sizeof(float));   // [x | idx[16] | w[16]]: one D2H for the FFN
    alloc(d_q_r_, cfg_.q_lora_rank * sizeof(float));
    alloc(d_q_, Nh * dh * sizeof(float));
    alloc(d_kv_tmp_, dh * sizeof(float));
    alloc(d_latent_, dh * sizeof(float));
    alloc(d_iq_, static_cast<size_t>(cfg_.index_n_heads) * cfg_.index_head_dim * sizeof(float));
    alloc(d_iw_, cfg_.index_n_heads * sizeof(float));
    // Scores of every compressed key, then (candidate source layer) the block maxima.
    alloc(d_ix_scores_, (max_ctx + max_ctx / std::max<size_t>(cfg_.candidate_block_size, 1) + 1) * sizeof(float));
    alloc(d_ix_pos_, max_ctx * sizeof(int32_t));
    alloc(d_topk_idx_, cfg_.index_topk * sizeof(int32_t));
    alloc(d_cand_blocks_, cfg_.candidate_topk_blocks * sizeof(int32_t));
    alloc(d_attn_o_, Nh * dh * sizeof(float));
    alloc(d_oa_, static_cast<size_t>(cfg_.o_groups) * cfg_.o_lora_rank * sizeof(float));
    alloc(d_y_, D * sizeof(float));
    alloc(d_y_routed_, D * sizeof(float));
    alloc(d_router_logits_, cfg_.n_routed_experts * sizeof(float));
    alloc(d_pregate_logits_, 2 * cfg_.n_routed_experts * sizeof(float));
    alloc(d_router_idx_, cfg_.num_experts_per_tok * sizeof(int32_t));
    alloc(d_router_w_, cfg_.num_experts_per_tok * sizeof(float));
    alloc(d_sh_g_, FF * sizeof(float));
    alloc(d_sh_u_, FF * sizeof(float));
    alloc(d_sh_act_, FF * sizeof(float));
    // Batched decode experts: row 0 holds the shared expert, rows 1..k the routed VRAM experts.
    alloc(d_exp_act_, kIqMaxBatch * FF * sizeof(float));
    alloc(d_exp_y_, (kIqMaxBatch + 1) * D * sizeof(float));
    if (first == 0 && cfg_.engram.present) {
        size_t eg_in = static_cast<size_t>(cfg_.engram.cols_per_layer()) * cfg_.engram.head_dim;
        alloc(d_eg_in_, eg_in * sizeof(float));
        alloc(d_eg_kv_, (H + 1) * D * sizeof(float));
        if (allocate) {
            h_stage_eg_[0].alloc(eg_in * sizeof(float));
            h_stage_eg_[1].alloc(eg_in * sizeof(float));
        }
    }
    if (final_stage) {
        alloc(d_logits_, cfg_.vocab_size * sizeof(float));
        alloc(d_argmax_, sizeof(int32_t));
    }

    if (allocate) {
        // In expert mode GPU 1 also reads x from this buffer.
        // On Windows WDDM, coherent mapped x/y + host completion flag avoid 40x/tok hipMemcpyAsync
        // and hipEventRecord/Query round-trips on the router handoff.
#ifdef _WIN32
        const unsigned xy_flags = hipHostMallocPortable | kCoherentMapped;
        h_stage_x_.alloc((D + kRouteTail) * sizeof(float), xy_flags);
        h_stage_y_.alloc(D * sizeof(float), xy_flags);
        stage_y_coherent_mapped_ = (xy_flags & kCoherentMapped) == kCoherentMapped;
        h_sync_flag_.alloc(64, xy_flags);
        std::memset(h_sync_flag_.data(), 0, 64);
        sync_seq_ = 0;
        {
            void* dev = nullptr;
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, h_stage_x_.data(), 0));
            x_host_dev_ = static_cast<float*>(dev);
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, h_stage_y_.data(), 0));
            y_host_dev_ = static_cast<const float*>(dev);
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, h_sync_flag_.data(), 0));
            sync_flag_dev_ = static_cast<uint32_t*>(dev);
        }
#else
        const bool mapped = engine_.expert_mode_ || opts_.prefetch > 0;
        const bool host_signal = tier == 0 && first == 0 && !opts_.strict_decode && opts_.fuse_kernels &&
                                 d_hc_fuse_.data() && dh == 512 && cfg_.qk_rope_head_dim == 64 &&
                                 pre_router_graph_enabled();
        constexpr unsigned coherent_mapped = hipHostMallocMapped | hipHostMallocCoherent;
        const unsigned x_flags = mapped ? hipHostMallocPortable | hipHostMallocMapped : hipHostMallocDefault;
        h_stage_x_.alloc((D + kRouteTail) * sizeof(float), x_flags | (host_signal ? coherent_mapped : 0u));
        h_stage_y_.alloc(D * sizeof(float),
                         opts_.prefetch > 0 ? hipHostMallocPortable | hipHostMallocMapped : hipHostMallocDefault);
        if (host_signal) {
            h_sync_flag_.alloc(64, coherent_mapped);
            std::memset(h_sync_flag_.data(), 0, 64);
            sync_seq_ = 0;
            void* dev = nullptr;
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, h_stage_x_.data(), 0));
            x_host_dev_ = static_cast<float*>(dev);
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, h_sync_flag_.data(), 0));
            sync_flag_dev_ = static_cast<uint32_t*>(dev);
        }
#endif
        h_stage_ridx_.alloc(cfg_.num_experts_per_tok * sizeof(int32_t));
        h_stage_rw_.alloc(cfg_.num_experts_per_tok * sizeof(float));
        h_ix_scores_.alloc(max_ctx * sizeof(float));
        h_ix_pos_.alloc(max_ctx * sizeof(int32_t));
        h_topk_.alloc(cfg_.index_topk * sizeof(int32_t));
        h_cand_blocks_.alloc(cfg_.candidate_topk_blocks * sizeof(int32_t));
    }
    return bytes + batch_scratch(allocate) + prefetch_scratch(allocate);
}

size_t Dsv41Engine::GpuStage::lane_scratch(bool allocate) {
    const size_t D = engine_.cfg_.hidden_size;
    const size_t FF = engine_.cfg_.moe_intermediate_size;
    size_t bytes = 5 * 64 * 1024; // IQ tables
    auto alloc = [&](HipBuffer& buffer, size_t size) {
        bytes += align_up(size, 64 * 1024);
        if (allocate) buffer.alloc(size);
    };
    alloc(d_x_, D * sizeof(float));
    alloc(d_y_, kIqMaxBatch * D * sizeof(float));      // per-expert outputs of a batch
    alloc(d_sh_g_, FF * sizeof(float));
    alloc(d_sh_u_, FF * sizeof(float));
    alloc(d_sh_act_, kIqMaxBatch * FF * sizeof(float)); // per-expert SwiGLU activations
    if (engine_.opts_.lane_chain) bytes += align_up(IqLaneChain::device_bytes(), 64 * 1024);
    if (allocate) {
        const unsigned y_flags = hipHostMallocPortable | hipHostMallocMapped |
                                 (engine_.opts_.lane_chain ? hipHostMallocCoherent : 0u);
        h_lane_y_.alloc(D * sizeof(float), y_flags);
        lane_y_coherent_mapped_ = (y_flags & kCoherentMapped) == kCoherentMapped;
        void* x_dev = nullptr;
        void* y_dev = nullptr;
        DSV41_HIP_CHECK(hipHostGetDevicePointer(&x_dev, engine_.stages_[0]->h_stage_x_.data(), 0));
        DSV41_HIP_CHECK(hipHostGetDevicePointer(&y_dev, h_lane_y_.data(), 0));
        lane_x_dev_ = static_cast<const float*>(x_dev);
        lane_y_dev_ = static_cast<float*>(y_dev);
    }
    return bytes + batch_scratch(allocate);
}

void Dsv41Engine::GpuStage::lane_launch(uint32_t l, const int32_t* idx, const float* w, int n) {
    const auto& cfg = engine_.cfg_;
    const auto& le = engine_.exp_layout_[l];
    const int D = static_cast<int>(cfg.hidden_size);
    const int FF = static_cast<int>(cfg.moe_intermediate_size);
    HipDeviceGuard guard(info.device_id);
    gpu_copy_f32(d_x_.as<float>(), lane_x_dev_, D, stream_);
    const void* w_gate[kIqMaxBatch];
    const void* w_up[kIqMaxBatch];
    const void* w_down[kIqMaxBatch];
    for (int i = 0; i < n && n <= kIqMaxBatch; ++i) {
        const uint8_t* ep = vram_exp_ptr_[static_cast<size_t>(l) * cfg.n_routed_experts + static_cast<size_t>(idx[i])];
        w_gate[i] = ep;
        w_up[i] = ep + le.gate_bytes;
        w_down[i] = ep + le.gate_bytes + le.up_bytes;
    }
    // All experts of the layer in three launches; the row sum keeps the order of sequential accumulation.
    if (engine_.opts_.fuse_kernels && le.gate_type == le.up_type &&
        gpu_gemv_iq_swiglu_batch(le.gate_type, w_gate, w_up, n, d_x_.as<float>(), d_sh_act_.as<float>(), FF, D,
                                 cfg.swiglu_limit, gpu_iq_tables_, stream_) &&
        gpu_gemv_iq_batch(le.down_type, w_down, w, n, d_sh_act_.as<float>(), d_y_.as<float>(), D, FF,
                          gpu_iq_tables_, stream_)) {
        gpu_sum_rows_f32(lane_y_dev_, d_y_.as<float>(), n, D, stream_);
        DSV41_HIP_CHECK(hipEventRecord(ev_sync_, stream_));
        return;
    }
    for (int i = 0; i < n; ++i) {
        const uint8_t* ep = vram_exp_ptr_[static_cast<size_t>(l) * cfg.n_routed_experts + static_cast<size_t>(idx[i])];
        if (!(engine_.opts_.fuse_kernels && le.gate_type == le.up_type &&
              gpu_gemv_iq_swiglu(le.gate_type, ep, ep + le.gate_bytes, d_x_.as<float>(), d_sh_act_.as<float>(),
                                 FF, D, cfg.swiglu_limit, gpu_iq_tables_, stream_))) {
            gpu_gemv_iq(le.gate_type, ep, d_x_.as<float>(), d_sh_g_.as<float>(), FF, D, 1.0f, false,
                        gpu_iq_tables_, stream_);
            gpu_gemv_iq(le.up_type, ep + le.gate_bytes, d_x_.as<float>(), d_sh_u_.as<float>(), FF, D, 1.0f, false,
                        gpu_iq_tables_, stream_);
            gpu_clamped_swiglu(d_sh_g_.as<float>(), d_sh_u_.as<float>(), d_sh_act_.as<float>(), FF,
                               cfg.swiglu_limit, stream_);
        }
        gpu_gemv_iq(le.down_type, ep + le.gate_bytes + le.up_bytes, d_sh_act_.as<float>(), d_y_.as<float>(),
                    D, FF, w[i], /*accumulate=*/i > 0, gpu_iq_tables_, stream_);
    }
    gpu_copy_f32(lane_y_dev_, d_y_.as<float>(), D, stream_);
    DSV41_HIP_CHECK(hipEventRecord(ev_sync_, stream_));
}

void Dsv41Engine::GpuStage::lane_wait() {
    while (true) {
        const hipError_t e = hipEventQuery(ev_sync_);
        if (e == hipSuccess) break;
        if (e != hipErrorNotReady) DSV41_HIP_CHECK(e);
        DSV41_CPU_PAUSE();
    }
}

void Dsv41Engine::GpuStage::lane_submit(unsigned layer, const int32_t* idx, const float* w, int n) {
    const size_t row = static_cast<size_t>(layer) * engine_.cfg_.n_routed_experts;
    const uint8_t* experts[kIqMaxBatch];
    for (int i = 0; i < n; ++i) experts[i] = vram_exp_ptr_[row + static_cast<size_t>(idx[i])];
    lane_chain_->submit(layer, experts, w, n);
}

int Dsv41Engine::GpuStage::lane_publish_upload() {
    if (paced_.slot < 0 || paced_.sent != paced_.staged.nbytes) return 0;
    if (engine_.epoch_mode()) {
        // TokenEpoch: a chained upload finished in token T is published at the first call of token T + 1.
        if (paced_done_epoch_ >= static_cast<uint64_t>(engine_.epoch_token_)) return 0;
        engine_.epoch_wait_event(lane_upload_done_);
    } else {
        const hipError_t status = hipEventQuery(lane_upload_done_);
        if (status == hipErrorNotReady) return 0;
        DSV41_HIP_CHECK(status);
    }
    vram_exp_ptr_[paced_.expert] = dyn_slot_ptr_[paced_.slot];
    dyn_slots_.set_owner(paced_.slot, static_cast<int32_t>(paced_.expert % engine_.cfg_.n_routed_experts));
    engine_.dyn_pending_[paced_.expert] = 0;
    stager_->release(paced_.staged.buf, stream_);
    paced_.slot = -1;
    return 1;
}

int Dsv41Engine::GpuStage::lane_pump(bool chained) {
    // Without dynamic slots there is no stager (callers check dyn_; dyn_ is false whenever stager_ is gone).
    if (!dyn_ || !stager_) return 0;
    const size_t E = engine_.cfg_.n_routed_experts;
    const auto& score = engine_.dyn_score_;
    auto& pending = engine_.dyn_pending_;
    // The device switch (hipGetDevice + two hipSetDevice) is paid only before the first HIP call of
    // this pump: the event query of a finished chained upload, a buffer release (event record), or
    // the next piece's copy. Idle pumps (nothing staged, nothing in flight) make no HIP calls.
    std::optional<HipDeviceGuard> guard;
    const auto on_device = [&] {
        if (!guard) guard.emplace(info.device_id);
    };
    if (paced_.slot >= 0 && paced_.sent == paced_.staged.nbytes) {
        on_device();
        return lane_publish_upload();
    }
    while (paced_.slot < 0) {
        ExpertStager::Ready r;
        if (!dyn_pop(r)) return 0;
        const size_t row = static_cast<size_t>(r.layer) * E;
        const size_t gi = row + r.exp_id;
        pending[gi] = 0;
        if (r.buf < 0) continue; // Host read failed.
        const auto [victim, vscore] = dyn_slots_.weakest(r.layer, score.data() + row);
        if (victim < 0 || engine_.resident_anywhere(gi) || !(score[gi] > engine_.opts_.dyn_margin * vscore)) {
            on_device();
            stager_->release(r.buf, stream_);
            continue;
        }
        // Lane work already queued on stream_ may still read the old owner; the pieces follow it.
        const int owner = dyn_slots_.owner(victim);
        if (owner >= 0) vram_exp_ptr_[row + owner] = nullptr;
        dyn_slots_.set_owner(victim, ExpertSlots::kBusy);
        pending[gi] = static_cast<uint8_t>(tier + 1);
        paced_ = {victim, gi, r, 0};
    }
    on_device();
    const size_t piece = std::min(paced_.staged.nbytes - paced_.sent, engine_.opts_.lane_upload_kib * 1024);
    uint8_t* dst = dyn_slot_ptr_[static_cast<size_t>(paced_.slot)];
    DSV41_HIP_CHECK(hipMemcpyAsync(dst + paced_.sent, paced_.staged.host + paced_.sent, piece,
                                   hipMemcpyHostToDevice, stream_));
    paced_.sent += piece;
    if (paced_.sent < paced_.staged.nbytes) return 0;
    if (chained) {
        // The chain runs on a separate stream. Publish this slot only after its copy completes.
        DSV41_HIP_CHECK(hipEventRecord(lane_upload_done_, stream_));
        paced_done_epoch_ = static_cast<uint64_t>(engine_.epoch_token_);
        return 0;
    }
    // Readers of the new mapping are queued on stream_ after the last piece.
    vram_exp_ptr_[paced_.expert] = dst;
    dyn_slots_.set_owner(paced_.slot, static_cast<int32_t>(paced_.expert % E));
    pending[paced_.expert] = 0;
    stager_->release(paced_.staged.buf, stream_);
    paced_.slot = -1;
    return 1;
}

void Dsv41Engine::GpuStage::lane_abandon_upload() {
    if (paced_.slot < 0) return;
    engine_.dyn_pending_[paced_.expert] = 0;
    if (stager_) stager_->release(paced_.staged.buf, stream_);
    if (dyn_slots_.owner(paced_.slot) == ExpertSlots::kBusy) dyn_slots_.set_owner(paced_.slot, ExpertSlots::kEmpty);
    paced_.slot = -1;
}

bool Dsv41Engine::GpuStage::dyn_pop(ExpertStager::Ready& r) {
    if (!engine_.epoch_mode()) return stager_->pop_ready(r);
    double ms = 0.0;
    uint64_t waits = 0;
    const bool ok = stager_->pop_ready_upto(engine_.epoch_cutoff(), r, &ms, &waits);
    if (waits) engine_.epoch_note_wait(ms, waits);
    return ok;
}

void Dsv41Engine::epoch_note_wait(double ms, uint64_t waits) {
    epoch_stats_.waits += waits;
    epoch_stats_.stall_ms += ms;
    epoch_stats_.max_stall_ms = std::max(epoch_stats_.max_stall_ms, ms);
}

void Dsv41Engine::epoch_wait_event(hipEvent_t ev) {
    const hipError_t status = hipEventQuery(ev);
    if (status != hipErrorNotReady) {
        DSV41_HIP_CHECK(status);
        return;
    }
    const double t0 = now_sec();
    DSV41_HIP_CHECK(hipEventSynchronize(ev));
    epoch_note_wait((now_sec() - t0) * 1000.0, 1);
}

void Dsv41Engine::take_placement_snapshot() {
    const bool epoch = opts_.placement_publish == PlacementPublish::TokenEpoch;
    for (int i = 0; i < stage_count_; ++i) {
        if (stages_[i] && stages_[i]->stager_) stages_[i]->stager_->set_epoch(epoch && !dyn_score_.empty());
    }
    placement_snapshot_ = {};
    if (dyn_score_.empty()) {
        if (epoch) std::fprintf(stderr, "[Engine] placement publish: token-epoch has no effect (no dynamic VRAM experts)\n");
        return;
    }
    placement_snapshot_.valid = true;
    placement_snapshot_.score = dyn_score_;
    placement_snapshot_.inc = dyn_inc_;
    placement_snapshot_.token = epoch_token_;
    size_t slots = 0;
    for (int i = 0; i < stage_count_ && i < 2; ++i) {
        const auto& st = *stages_[i];
        if (!st.dyn_) continue;
        auto& owners = placement_snapshot_.owners[static_cast<size_t>(i)];
        owners.resize(static_cast<size_t>(st.dyn_slots_.size()));
        for (int sl = 0; sl < st.dyn_slots_.size(); ++sl) owners[static_cast<size_t>(sl)] = st.dyn_slots_.owner(sl);
        slots += owners.size();
    }
    std::fprintf(stderr, "[Engine] placement publish: %s%s; init placement snapshot: %zu dynamic slots, %zu scores\n",
                 epoch ? "token-epoch, lag " : "async", epoch ? std::to_string(opts_.placement_lag).c_str() : "", slots,
                 dyn_score_.size());
}

void Dsv41Engine::GpuStage::dyn_quiesce() {
    if (!dyn_) return;
    HipDeviceGuard guard(info.device_id);
    if (stream_) DSV41_HIP_CHECK(hipStreamSynchronize(stream_));
    if (upload_stream_) DSV41_HIP_CHECK(hipStreamSynchronize(upload_stream_));
    // Every upload has finished: publish them (they hold busy slots), then drop the partial lane upload and
    // every staged or queued request.
    (void)dyn_publish_uploads();
    if (paced_.slot >= 0 && paced_.sent == paced_.staged.nbytes) {
        vram_exp_ptr_[paced_.expert] = dyn_slot_ptr_[static_cast<size_t>(paced_.slot)];
        dyn_slots_.set_owner(paced_.slot, static_cast<int32_t>(paced_.expert % engine_.cfg_.n_routed_experts));
        engine_.dyn_pending_[paced_.expert] = 0;
        stager_->release(paced_.staged.buf, stream_);
        paced_.slot = -1;
    }
    lane_abandon_upload();
    if (stager_) stager_->discard_pending();
    dyn_tok_requests_ = 0;
}

size_t Dsv41Engine::GpuStage::dyn_restore(const std::vector<int32_t>& owners, size_t max_bytes) {
    if (!dyn_ || owners.size() != static_cast<size_t>(dyn_slots_.size())) return 0;
    HipDeviceGuard guard(info.device_id);
    const uint32_t L = engine_.cfg_.num_hidden_layers;
    const size_t E = engine_.cfg_.n_routed_experts;
    // Two pinned staging buffers: the host copy of the next expert overlaps the H2D copy of the previous one.
    HipPinnedBuffer staging[2];
    hipEvent_t done[2] = {};
    for (int b = 0; b < 2; ++b) {
        staging[b].alloc(max_bytes);
        DSV41_HIP_CHECK(hipEventCreateWithFlags(&done[b], hipEventDisableTiming));
    }
    size_t written = 0;
    for (uint32_t l = 0; l < L; ++l) {
        for (int sl = dyn_slots_.begin(l); sl < dyn_slots_.end(l); ++sl) {
            const int32_t want = owners[static_cast<size_t>(sl)];
            const int32_t cur = dyn_slots_.owner(sl);
            // Released memory (kDead) and leased slots stay as they are.
            if (want == cur || want < ExpertSlots::kEmpty || cur == ExpertSlots::kDead || cur == ExpertSlots::kBorrowed)
                continue;
            if (want == ExpertSlots::kEmpty) continue;  // emptied in the unmap pass
            const size_t gi = static_cast<size_t>(l) * E + static_cast<size_t>(want);
            const int b = static_cast<int>(written & 1);
            DSV41_HIP_CHECK(hipEventSynchronize(done[b]));  // the copy that last used this buffer
            auto* host = static_cast<uint8_t*>(staging[b].data());
            const size_t n = stage_expert(l, static_cast<uint32_t>(want), host);
            if (n == 0) continue;  // host copy unavailable: the slot stays empty
            uint8_t* dst = dyn_slot_ptr_[static_cast<size_t>(sl)];
            DSV41_HIP_CHECK(hipMemcpyAsync(dst, host, n, hipMemcpyHostToDevice, stream_));
            DSV41_HIP_CHECK(hipEventRecord(done[b], stream_));
            vram_exp_ptr_[gi] = dst;
            dyn_slots_.set_owner(sl, want);
            ++written;
        }
    }
    DSV41_HIP_CHECK(hipStreamSynchronize(stream_));
    for (hipEvent_t e : done) DSV41_HIP_CHECK(hipEventDestroy(e));
    return written;
}

int Dsv41Engine::rewind(int keep) {
    if (keep <= 0 || keep > pos_) return 0;
    if (keep < pos_) {
        if (pos_ > static_cast<int>(cfg_.sliding_window)) return 0;
        // The first half of an open pair is gone once the next pair has begun: go on at a pair's start.
        keep &= ~1;
        if (!keep) return 0;
    }
    return step_to(keep) ? keep : 0;
}

bool Dsv41Engine::step_to(int keep) {
    if (cfg_.engram.present) {
        engram_drain();
        if (comp_history_.size() < static_cast<size_t>(keep)) return false;
        comp_history_.resize(static_cast<size_t>(keep));
    }
    pos_ = keep;
    for (auto& stage : stages_) {
        if (stage) stage->cur_n_cand_ = 0;
    }
    return true;
}

template <class F> void Dsv41Engine::each_window_buffer(F&& body) const {
    for (int i = 0; i < stage_count_; ++i) {
        const auto& stage = *stages_[i];
        if (stage.d_win_kv_.data()) body(stage, stage.d_win_kv_);
        for (const auto* pairs : {&stage.d_comp_pair_ck_, &stage.d_comp_pair_cg_})
            for (const auto& pair : *pairs)
                if (pair.data()) body(stage, pair);
    }
}

size_t Dsv41Engine::window_bytes() const {
    size_t bytes = 0;
    each_window_buffer([&](const GpuStage&, const HipBuffer& buffer) { bytes += buffer.bytes(); });
    return bytes;
}

void Dsv41Engine::save_window(std::span<std::byte> out) {
    each_window_buffer([&](const GpuStage& stage, const HipBuffer& buffer) {
        HipDeviceGuard guard(stage.info.device_id);
        DSV41_HIP_CHECK(hipStreamSynchronize(stage.stream_));
        DSV41_HIP_CHECK(hipMemcpy(out.data(), buffer.data(), buffer.bytes(), hipMemcpyDeviceToHost));
        out = out.subspan(buffer.bytes());
    });
}

bool Dsv41Engine::restore_window(std::span<const std::byte> saved, int pos) {
    if (pos <= 0 || pos > pos_ || saved.size() != window_bytes() || !step_to(pos)) return false;
    each_window_buffer([&](const GpuStage& stage, const HipBuffer& buffer) {
        HipDeviceGuard guard(stage.info.device_id);
        DSV41_HIP_CHECK(hipStreamSynchronize(stage.stream_));
        DSV41_HIP_CHECK(hipMemcpy(buffer.data(), saved.data(), buffer.bytes(),
                                  hipMemcpyHostToDevice));
        saved = saved.subspan(buffer.bytes());
    });
    return true;
}

void Dsv41Engine::reset(ResetScope scope) {
    pos_ = 0;
    comp_history_.clear();
    for (auto& stage : stages_) {
        if (stage) stage->cur_n_cand_ = 0;
    }
    if (scope == ResetScope::Kv || !placement_snapshot_.valid || dyn_score_.empty()) return;
    const double t0 = now_sec();
    for (int i = 0; i < stage_count_; ++i) stages_[i]->dyn_quiesce();
    std::fill(dyn_pending_.begin(), dyn_pending_.end(), uint8_t{0});
    size_t restored = 0;
    if (scope == ResetScope::Full) {
        const size_t E = cfg_.n_routed_experts;
        // Unmap every slot that differs from the snapshot first, so an expert that moved between slots or
        // between GPUs is never mapped twice.
        for (int i = 0; i < stage_count_ && i < 2; ++i) {
            auto& st = *stages_[i];
            const auto& owners = placement_snapshot_.owners[static_cast<size_t>(i)];
            if (!st.dyn_ || owners.size() != static_cast<size_t>(st.dyn_slots_.size())) continue;
            for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
                for (int sl = st.dyn_slots_.begin(l); sl < st.dyn_slots_.end(l); ++sl) {
                    const int32_t want = owners[static_cast<size_t>(sl)];
                    const int32_t cur = st.dyn_slots_.owner(sl);
                    if (want == cur || cur == ExpertSlots::kDead || cur == ExpertSlots::kBorrowed) continue;
                    if (cur >= 0) {
                        uint8_t*& map = st.vram_exp_ptr_[static_cast<size_t>(l) * E + static_cast<size_t>(cur)];
                        if (map == st.dyn_slot_ptr_[static_cast<size_t>(sl)]) map = nullptr;
                    }
                    st.dyn_slots_.set_owner(sl, ExpertSlots::kEmpty);
                }
            }
        }
        size_t max_bytes = 0;
        for (const auto& le : exp_layout_) max_bytes = std::max(max_bytes, le.gate_bytes + le.up_bytes + le.down_bytes);
        // The two GPUs restore concurrently (separate slots, mappings and links).
        std::future<size_t> second;
        if (stage_count_ > 1 && stages_[1]->dyn_)
            second = std::async(std::launch::async, [&] {
                return stages_[1]->dyn_restore(placement_snapshot_.owners[1], max_bytes);
            });
        restored += stages_[0]->dyn_restore(placement_snapshot_.owners[0], max_bytes);
        if (second.valid()) restored += second.get();
    }
    dyn_score_ = placement_snapshot_.score;
    dyn_inc_ = placement_snapshot_.inc;
    epoch_token_ = placement_snapshot_.token;
    const double ms = (now_sec() - t0) * 1000.0;
    epoch_stats_.restored_slots += restored;
    epoch_stats_.restore_ms += ms;
    std::fprintf(stderr, "[Engine] reset(%s): %zu slots restored in %.1f ms\n",
                 scope == ResetScope::Full ? "full" : "kv+scores", restored, ms);
}

void Dsv41Engine::reset_win_stage_prof() {
#ifdef _WIN32
    win_prof_ = {};
#endif
}

void Dsv41Engine::print_win_stage_prof() const {
#ifdef _WIN32
    if (win_stage_prof_ <= 0) return;
    const auto& w = win_prof_;
    if (w.tokens == 0) {
        std::printf("  [WinStageProf] no measured decode tokens\n");
        return;
    }
    const double n = static_cast<double>(w.tokens);
    double explicit_ms = 0.0;
    for (const double v : w.ms) explicit_ms += v;
    const double other = (w.total_ms - explicit_ms) / n;
    std::printf("  [WinStageProf] level=%d tokens=%llu total=%.3f ms/tok explicit=%.3f other=%.3f ms/tok (%s)\n",
                win_stage_prof_, static_cast<unsigned long long>(w.tokens), w.total_ms / n, explicit_ms / n, other,
                std::fabs(other) <= 0.10 ? "|other|<=0.10 ok" : "|other|>0.10 CHECK");
    constexpr int kPerLine = 7;
    for (int b = 0; b < WinStageProfile::BucketCount; ++b) {
        if (b % kPerLine == 0) std::printf("  [WinStageProf] ms/tok:");
        std::printf(" %s=%.3f", WinStageProfile::kBucketNames[b], w.ms[b] / n);
        if (b % kPerLine == kPerLine - 1 || b + 1 == WinStageProfile::BucketCount) std::printf("\n");
    }
    const auto per = [&](uint64_t v) { return static_cast<double>(v) / n; };
    std::printf("  [WinStageProf] layers/tok: full_graph=%.2f tail_graph=%.2f eager=%.2f post_graph=%.2f "
                "compress_sync=%.2f dma_merged=%.2f dma_separate=%.2f\n",
                per(w.full_graph), per(w.tail_graph), per(w.eager), per(w.post_graph), per(w.compress_sync),
                per(w.dma_merged), per(w.dma_separate));
    std::printf("  [WinStageProf] y2/tok: direct_cpu=%.2f direct_lane=%.2f fallback=%.2f none=%.2f | "
                "promo/tok: h2d=%.2f d2d=%.2f | post_query/tok=%.2f ready=%.2f (%.1f%%)\n",
                per(w.y2_direct_cpu), per(w.y2_direct_lane), per(w.y2_fallback), per(w.y2_none),
                per(w.promo_h2d), per(w.promo_d2d), per(w.post_query_count), per(w.post_query_ready),
                w.post_query_count ? 100.0 * w.post_query_ready / w.post_query_count : 0.0);
    const auto avg_us = [](double ms, uint64_t cnt) { return cnt ? 1000.0 * ms / cnt : 0.0; };
    std::printf("  [WinStageProf] wait_flag us/layer (layers/tok): prev_full=%.1f (%.2f) prev_tail=%.1f (%.2f) "
                "prev_eager=%.1f (%.2f) first=%.1f (%.2f)\n",
                avg_us(w.wait_part_ms[WinStageProfile::PrevFull], w.wait_part_n[WinStageProfile::PrevFull]),
                per(w.wait_part_n[WinStageProfile::PrevFull]),
                avg_us(w.wait_part_ms[WinStageProfile::PrevTail], w.wait_part_n[WinStageProfile::PrevTail]),
                per(w.wait_part_n[WinStageProfile::PrevTail]),
                avg_us(w.wait_part_ms[WinStageProfile::PrevEager], w.wait_part_n[WinStageProfile::PrevEager]),
                per(w.wait_part_n[WinStageProfile::PrevEager]),
                avg_us(w.wait_first_ms, w.wait_first_n), per(w.wait_first_n));
    std::printf("  [WinStageProf] wait_flag us/layer (layers/tok): prev_had_offload=%.1f (%.2f) prev_no_offload=%.1f (%.2f) "
                "prev_had_cpu=%.1f (%.2f) prev_no_cpu=%.1f (%.2f)\n",
                avg_us(w.wait_off_ms[0], w.wait_off_n[0]), per(w.wait_off_n[0]),
                avg_us(w.wait_off_ms[1], w.wait_off_n[1]), per(w.wait_off_n[1]),
                avg_us(w.wait_cpu_ms[0], w.wait_cpu_n[0]), per(w.wait_cpu_n[0]),
                avg_us(w.wait_cpu_ms[1], w.wait_cpu_n[1]), per(w.wait_cpu_n[1]));
    if (win_stage_prof_ >= 2) {
        const uint64_t not_done = w.post_done_checks - w.post_done_at_cpu_exit;
        std::printf("  [WinStageProf] overlap probe: post_done_at_cpu_exit=%llu/%llu (%.1f%%) "
                    "cpu_run_us done=%.1f not_done=%.1f\n",
                    static_cast<unsigned long long>(w.post_done_at_cpu_exit),
                    static_cast<unsigned long long>(w.post_done_checks),
                    w.post_done_checks ? 100.0 * w.post_done_at_cpu_exit / w.post_done_checks : 0.0,
                    w.post_done_at_cpu_exit ? w.cpu_run_done_us / w.post_done_at_cpu_exit : 0.0,
                    not_done ? w.cpu_run_notdone_us / not_done : 0.0);
    }
    if (win_stage_prof_ >= 3) {
        const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
        std::printf("  [WinStageProf] coherent probe (n_cpu>0): flag_yes_ev_yes=%llu flag_yes_ev_no=%llu "
                    "flag_no_ev_yes=%llu flag_no_ev_no=%llu | after_lane=%llu/%llu before_next_pre=%llu/%llu\n",
                    ull(w.flag_ev[1][1]), ull(w.flag_ev[1][0]), ull(w.flag_ev[0][1]), ull(w.flag_ev[0][0]),
                    ull(w.flag_after_lane_yes), ull(w.flag_after_lane_n),
                    ull(w.flag_before_pre_yes), ull(w.flag_before_pre_n));
        // wall_clock64 ticks -> us: ticks / kHz * 1000.
        const double khz = win_wall_clock_khz_ > 0.0 ? win_wall_clock_khz_ : 100000.0;
        const auto tick_us = [&](double t, uint64_t cnt) { return cnt ? t / khz * 1000.0 / cnt : 0.0; };
        const double ptok = w.gpu_probe_tokens ? static_cast<double>(w.gpu_probe_tokens) : 1.0;
        std::printf("  [WinStageProf] gpu hw time (wall_clock_khz=%.0f queried=%d): pre_L0=%.1f us pre_full=%.1f us "
                    "pre_tail=%.1f us | post_no_off=%.1f us post_had_off=%.1f us | gpu_pre_sum=%.3f ms/tok "
                    "gpu_post_sum=%.3f ms/tok\n",
                    khz, win_wall_clock_khz_raw_,
                    tick_us(w.gpu_pre_ticks[WinStageProfile::GpuPreL0], w.gpu_pre_n[WinStageProfile::GpuPreL0]),
                    tick_us(w.gpu_pre_ticks[WinStageProfile::GpuPreFull], w.gpu_pre_n[WinStageProfile::GpuPreFull]),
                    tick_us(w.gpu_pre_ticks[WinStageProfile::GpuPreTail], w.gpu_pre_n[WinStageProfile::GpuPreTail]),
                    tick_us(w.gpu_post_ticks[1], w.gpu_post_n[1]), tick_us(w.gpu_post_ticks[0], w.gpu_post_n[0]),
                    w.gpu_pre_sum_ticks / khz / ptok, w.gpu_post_sum_ticks / khz / ptok);
        std::printf("  [WinStageProf] gpu hw samples: pre_L0=%llu pre_full=%llu pre_tail=%llu post_no_off=%llu "
                    "post_had_off=%llu probe_tokens=%llu\n",
                    ull(w.gpu_pre_n[WinStageProfile::GpuPreL0]), ull(w.gpu_pre_n[WinStageProfile::GpuPreFull]),
                    ull(w.gpu_pre_n[WinStageProfile::GpuPreTail]), ull(w.gpu_post_n[1]), ull(w.gpu_post_n[0]),
                    ull(w.gpu_probe_tokens));
        const auto plain_us = [](double us, uint64_t cnt) { return cnt ? us / static_cast<double>(cnt) : 0.0; };
        std::printf("  [WinStageProf] boundary (us/layer): eager_gpu=%.1f inter_all=%.1f inter_done=%.1f | "
                    "wait_flag|prev_done=%.1f (n=%llu) wait_flag|prev_notdone=%.1f (n=%llu)\n",
                    tick_us(w.gpu_eager_sum_ticks, w.gpu_eager_count),
                    tick_us(w.gpu_inter_sum_ticks, w.gpu_inter_count),
                    tick_us(w.gpu_inter_done_sum_ticks, w.gpu_inter_done_count),
                    plain_us(w.wait_flag_prev_done_us, w.wait_flag_prev_done_n), ull(w.wait_flag_prev_done_n),
                    plain_us(w.wait_flag_prev_notdone_us, w.wait_flag_prev_notdone_n),
                    ull(w.wait_flag_prev_notdone_n));
    }
    std::fflush(stdout);
#endif
}

bool Dsv41Engine::lookup_engram_rows(int engram_li, size_t pos, float* dst_6144, std::string* err,
                                     EngramCache* pending) {
    const uint32_t cols = cfg_.engram.cols_per_layer();
    const uint32_t hd = cfg_.engram.head_dim;
    int64_t row_ids[64] = {};
    if (!cfg_.engram.compute_row_ids(engram_li, comp_history_.data(), pos, row_ids)) {
        std::memset(dst_6144, 0, static_cast<size_t>(cols) * hd * sizeof(float));
        return true;
    }

#ifdef _WIN32
    // DSV41_WIN_ENGRAM_QD > 0: collect the uncached rows first and read them in one overlapped batch
    // (the serial loop below issues one synchronous ReadFile per row). Each distinct row is read once and
    // dequantized with the same routine from the same bytes, and the cache inserts follow the serial
    // loop's column order and size check, so the output and the cache contents are bit-identical.
    if (win_engram_qd_ > 0 && cols <= 64 && ple_row_bytes_ <= 512) {
        int miss_col[64];
        int n_miss = 0;
        for (uint32_t c = 0; c < cols; ++c) {
            const int64_t rid = row_ids[c];
            float* dst = dst_6144 + static_cast<size_t>(c) * hd;
            if (auto it = engram_row_cache_.find(rid); it != engram_row_cache_.end()) {
                std::memcpy(dst, it->second.data(), hd * sizeof(float));
                continue;
            }
            if (pending) {
                if (auto it = pending->find(rid); it != pending->end()) {
                    std::memcpy(dst, it->second.data(), hd * sizeof(float));
                    continue;
                }
            }
            miss_col[n_miss++] = static_cast<int>(c);
        }
        if (n_miss == 0) return true;
        if (n_miss >= 2) {
            // Distinct missed rows in first-seen column order; src_of[i] = distinct index of miss i.
            int64_t uniq_rid[64];
            int uniq_col[64];
            int src_of[64];
            int n_uniq = 0;
            for (int i = 0; i < n_miss; ++i) {
                const int64_t rid = row_ids[miss_col[i]];
                int u = 0;
                while (u < n_uniq && uniq_rid[u] != rid) ++u;
                if (u == n_uniq) {
                    uniq_rid[n_uniq] = rid;
                    uniq_col[n_uniq++] = miss_col[i];
                }
                src_of[i] = u;
            }
            std::vector<uint8_t> raw(static_cast<size_t>(n_uniq) * ple_row_bytes_);
            uint64_t offsets[64];
            void* dsts[64];
            for (int u = 0; u < n_uniq; ++u) {
                offsets[u] = static_cast<uint64_t>(uniq_rid[u]) * ple_row_bytes_;
                dsts[u] = raw.data() + static_cast<size_t>(u) * ple_row_bytes_;
            }
            if (!gguf_.read_tensor_slices_overlapped(*ple_tensor_, offsets, dsts, ple_row_bytes_,
                                                     static_cast<size_t>(n_uniq), win_engram_qd_, err)) {
                return false;
            }
            for (int u = 0; u < n_uniq; ++u) {
                float* dst = dst_6144 + static_cast<size_t>(uniq_col[u]) * hd;
                if (!dequant_row_ref(ple_tensor_->type, dsts[u], dst, hd)) {
                    if (err) *err = "failed to dequantize Engram row";
                    return false;
                }
            }
            for (int i = 0; i < n_miss; ++i) {
                const int c = miss_col[i];
                const int u = src_of[i];
                float* dst = dst_6144 + static_cast<size_t>(c) * hd;
                if (c != uniq_col[u]) {
                    // A repeated row: the serial loop finds the first copy in the cache (same floats) or,
                    // with a full cache, reads and dequantizes it again (same floats).
                    std::memcpy(dst, dst_6144 + static_cast<size_t>(uniq_col[u]) * hd, hd * sizeof(float));
                    continue;
                }
                const size_t used = engram_row_cache_.size();
                if (used < engram_cache_max_rows_ &&
                    (!pending || pending->size() < engram_cache_max_rows_ - used)) { // as in the serial loop
                    auto& cache = pending ? *pending : engram_row_cache_;
                    cache.emplace(uniq_rid[u], std::vector<float>(dst, dst + hd));
                }
            }
            return true;
        }
        // A single miss: the serial loop below re-checks the cached columns (hits) and reads that row.
    }
#endif
    uint8_t raw_buf[512];
    for (uint32_t c = 0; c < cols; ++c) {
        int64_t rid = row_ids[c];
        float* dst = dst_6144 + static_cast<size_t>(c) * hd;
        auto it = engram_row_cache_.find(rid);
        if (it != engram_row_cache_.end()) {
            std::memcpy(dst, it->second.data(), hd * sizeof(float));
            continue;
        }
        if (pending) {
            auto cached = pending->find(rid);
            if (cached != pending->end()) {
                std::memcpy(dst, cached->second.data(), hd * sizeof(float));
                continue;
            }
        }
        if (!gguf_.read_tensor_slice(*ple_tensor_, static_cast<uint64_t>(rid) * ple_row_bytes_,
                                     raw_buf, ple_row_bytes_, err)) {
            return false;
        }
        if (!dequant_row_ref(ple_tensor_->type, raw_buf, dst, hd)) {
            if (err) *err = "failed to dequantize Engram row";
            return false;
        }
        const size_t used = engram_row_cache_.size();
        if (used < engram_cache_max_rows_ &&
            (!pending || pending->size() < engram_cache_max_rows_ - used)) { // main + pending stay under the cap
            auto& cache = pending ? *pending : engram_row_cache_;
            cache.emplace(rid, std::vector<float>(dst, dst + hd));
        }
    }
    return true;
}

bool Dsv41Engine::lookup_engram_batch(int engram_li, size_t base, int n, float* dst, size_t dst_stride,
                                      int threads, std::string* err, EngramCache* pending) {
    const uint32_t cols = cfg_.engram.cols_per_layer();
    const uint32_t hd = cfg_.engram.head_dim;
    if (n <= 0) return true;
    if (cols > 64) return false;
    // Rows per (token, column): >= 0 index into `fresh`, -1 cached/pending, -2 no row (zeros).
    std::vector<int64_t> ids(static_cast<size_t>(n) * cols);
    std::vector<uint8_t> valid(static_cast<size_t>(n));
    for (int t = 0; t < n; ++t) {
        valid[static_cast<size_t>(t)] = cfg_.engram.compute_row_ids(engram_li, comp_history_.data(), base + t,
                                                                    ids.data() + static_cast<size_t>(t) * cols);
    }
    auto lookup = [&](int64_t rid) -> const std::vector<float>* {
        if (auto it = engram_row_cache_.find(rid); it != engram_row_cache_.end()) return &it->second;
        if (pending) {
            if (auto it = pending->find(rid); it != pending->end()) return &it->second;
        }
        return nullptr;
    };
    std::unordered_map<int64_t, size_t> fresh_index;
    std::vector<int64_t> fresh;
    for (int t = 0; t < n; ++t) {
        if (!valid[static_cast<size_t>(t)]) continue;
        for (uint32_t c = 0; c < cols; ++c) {
            const int64_t rid = ids[static_cast<size_t>(t) * cols + c];
            if (!lookup(rid) && fresh_index.emplace(rid, 0).second) fresh.push_back(rid);
        }
    }
    // Sort by row id (file offset ascending) to improve NVMe/page-cache locality during cold prefill reads.
    std::sort(fresh.begin(), fresh.end());
    for (size_t i = 0; i < fresh.size(); ++i) fresh_index[fresh[i]] = i;

    std::vector<float> rows(fresh.size() * hd);
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
#ifdef _WIN32
    // Synchronous Win32 handles serialize ReadFile across threads via the kernel file-object lock (QD=1).
    // Route cold batch Engram lookups through the per-shard FILE_FLAG_OVERLAPPED clone in 64-row chunks
    // so multiple workers and overlapped slots keep true NVMe queue depth without changing any row bytes.
    if (win_engram_qd_ > 0 && ple_row_bytes_ <= 512 && !fresh.empty()) {
        constexpr size_t kChunk = 64;
        const int batch_qd = std::clamp(win_engram_qd_, 1, 32);
        auto ov_worker = [&] {
            std::vector<uint8_t> raw(kChunk * ple_row_bytes_);
            uint64_t offsets[kChunk];
            void* dsts[kChunk];
            std::string e;
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t i0 = next.fetch_add(kChunk);
                if (i0 >= fresh.size()) break;
                const size_t cnt = std::min(kChunk, fresh.size() - i0);
                for (size_t k = 0; k < cnt; ++k) {
                    offsets[k] = static_cast<uint64_t>(fresh[i0 + k]) * ple_row_bytes_;
                    dsts[k] = raw.data() + k * ple_row_bytes_;
                }
                bool ok = gguf_.read_tensor_slices_overlapped(*ple_tensor_, offsets, dsts, ple_row_bytes_, cnt,
                                                              batch_qd, &e);
                for (size_t k = 0; ok && k < cnt; ++k) {
                    if (!dequant_row_ref(ple_tensor_->type, dsts[k], rows.data() + (i0 + k) * hd, hd)) {
                        e = "failed to dequantize Engram row";
                        ok = false;
                    }
                }
                if (!ok) {
                    failed.store(true);
                    std::lock_guard<std::mutex> lock(err_mu);
                    if (err && err->empty()) *err = e.empty() ? "Engram overlapped batch read failed" : e;
                }
            }
        };
        const int max_io = std::max(threads, 32);
        const int workers = std::clamp(static_cast<int>(fresh.size() / 256), 0, max_io - 1);
        {
            std::vector<std::jthread> pool;
            for (int i = 0; i < workers; ++i) pool.emplace_back(ov_worker);
            ov_worker();
        }
        if (failed.load()) return false;
    } else
#endif
    {
        auto worker = [&] {
            uint8_t raw[512];
            std::string e;
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t i = next.fetch_add(1);
                if (i >= fresh.size()) break;
                const bool ok = ple_row_bytes_ <= sizeof(raw) &&
                                gguf_.read_tensor_slice(*ple_tensor_, static_cast<uint64_t>(fresh[i]) * ple_row_bytes_,
                                                        raw, ple_row_bytes_, &e) &&
                                (dequant_row_ref(ple_tensor_->type, raw, rows.data() + i * hd, hd) ||
                                 (e = "failed to dequantize Engram row", false));
                if (!ok) {
                    failed.store(true);
                    std::lock_guard<std::mutex> lock(err_mu);
                    if (err && err->empty()) *err = e.empty() ? "Engram row too large" : e;
                }
            }
        };
        // Blocking pread workers mostly sleep on NVMe I/O: allow higher queue depth on large cold batches
        // without spawning extra threads for small single-token decode lookups.
        const int max_io = std::max(threads, 48);
        const int workers = std::clamp(static_cast<int>(fresh.size() / 128), 0, max_io - 1);
        {
            std::vector<std::jthread> pool;
            for (int i = 0; i < workers; ++i) pool.emplace_back(worker);
            worker();
        }
        if (failed.load()) return false;
    }

    // In token order, as lookup_engram_rows: fresh rows enter the cache while it has room.
    for (int t = 0; t < n; ++t) {
        float* out = dst + static_cast<size_t>(t) * dst_stride;
        if (!valid[static_cast<size_t>(t)]) {
            std::memset(out, 0, static_cast<size_t>(cols) * hd * sizeof(float));
            continue;
        }
        for (uint32_t c = 0; c < cols; ++c) {
            const int64_t rid = ids[static_cast<size_t>(t) * cols + c];
            float* d = out + static_cast<size_t>(c) * hd;
            if (const auto* cached = lookup(rid)) {
                std::memcpy(d, cached->data(), hd * sizeof(float));
                continue;
            }
            const float* src = rows.data() + fresh_index[rid] * hd;
            std::memcpy(d, src, hd * sizeof(float));
            const size_t used = engram_row_cache_.size();
            if (used < engram_cache_max_rows_ &&
                (!pending || pending->size() < engram_cache_max_rows_ - used)) {
                auto& cache = pending ? *pending : engram_row_cache_;
                cache.emplace(rid, std::vector<float>(src, src + hd));
            }
        }
    }
    return true;
}

void Dsv41Engine::start_engram_worker() {
    if (engram_thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lock(engram_mu_);
        engram_stop_ = false;
        engram_jobs_ = engram_done_ = 0;
    }
    pending_engram_rows_.clear();
    try {
        engram_thread_ = std::thread([this] { engram_worker_loop(); });
    } catch (const std::system_error& e) {
        // Decode then looks the rows up inline on the caller thread.
        std::fprintf(stderr, "[Engine] Engram worker thread unavailable (%s), using inline lookups\n", e.what());
    }
}

void Dsv41Engine::stop_engram_worker() noexcept {
    if (!engram_thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lock(engram_mu_);
        engram_stop_ = true;
    }
    engram_job_cv_.notify_all();
    engram_thread_.join();  // the worker finishes a posted batch before it exits
    engram_stop_ = false;
    engram_jobs_ = engram_done_ = 0;
    pending_engram_rows_.clear();
}

void Dsv41Engine::engram_worker_loop() {
    std::unique_lock<std::mutex> lock(engram_mu_);
    while (true) {
        engram_job_cv_.wait(lock, [this] { return engram_stop_ || engram_done_ < engram_jobs_; });
        if (engram_done_ >= engram_jobs_) return;  // stop requested and nothing left to do
        // Jobs run in order (L1, then L14 at once, without waiting for the caller to reach layer 1).
        const int job = engram_done_;
        const size_t pos = engram_pos_;
        float* dst = engram_dst_[static_cast<size_t>(job)];
        const bool skip = job > 0 && !engram_ok_[static_cast<size_t>(job - 1)];
        lock.unlock();
        bool ok = false;
        std::string e;
        if (skip) {
            e = "Engram lookup skipped after an earlier Engram failure";
        } else {
            try {
                // Reads engram_row_cache_ only; new rows go to pending_engram_rows_ (merged by the caller).
                ok = lookup_engram_rows(job, pos, dst, &e, &pending_engram_rows_);
            } catch (const std::exception& ex) {
                e = ex.what();
            } catch (...) {
                e = "Engram lookup failed";
            }
            if (!ok && e.empty()) e = "Engram lookup failed";
        }
        lock.lock();
        engram_ok_[static_cast<size_t>(job)] = ok;
        engram_err_[static_cast<size_t>(job)] = std::move(e);
        ++engram_done_;
        engram_done_cv_.notify_all();
    }
}

bool Dsv41Engine::engram_submit(size_t pos, float* const* dst, int n_jobs) {
    if (!engram_thread_.joinable() || n_jobs <= 0) return false;
    n_jobs = std::min(n_jobs, static_cast<int>(engram_dst_.size()));
    engram_drain();  // the previous token's batch (normally already drained by its stage)
    {
        std::lock_guard<std::mutex> lock(engram_mu_);
        engram_pos_ = pos;
        for (int j = 0; j < n_jobs; ++j) {
            engram_dst_[static_cast<size_t>(j)] = dst[j];
            engram_ok_[static_cast<size_t>(j)] = false;
            engram_err_[static_cast<size_t>(j)].clear();
        }
        engram_done_ = 0;
        engram_jobs_ = n_jobs;
    }
    engram_job_cv_.notify_one();
    return true;
}

bool Dsv41Engine::engram_wait(int job, std::string* err) {
    std::unique_lock<std::mutex> lock(engram_mu_);
    if (job < 0 || job >= engram_jobs_) {
        if (err) *err = "Engram job was not submitted";
        return false;
    }
    engram_done_cv_.wait(lock, [&] { return engram_done_ > job; });
    const bool ok = engram_ok_[static_cast<size_t>(job)];
    if (!ok && err) *err = engram_err_[static_cast<size_t>(job)];
    const bool idle = engram_done_ >= engram_jobs_;
    lock.unlock();
    // The worker touches pending_engram_rows_ / reads engram_row_cache_ only while a batch runs.
    if (idle) engram_merge_pending();
    return ok;
}

void Dsv41Engine::engram_drain() noexcept {
    {
        std::unique_lock<std::mutex> lock(engram_mu_);
        engram_done_cv_.wait(lock, [this] { return engram_done_ >= engram_jobs_; });
    }
    engram_merge_pending();
}

void Dsv41Engine::engram_merge_pending() noexcept {
    // Same cap as the serial lookups (engram_cache_max_rows_); rows past it are dropped, as there.
    try {
        while (!pending_engram_rows_.empty() && engram_row_cache_.size() < engram_cache_max_rows_)
            engram_row_cache_.insert(pending_engram_rows_.extract(pending_engram_rows_.begin()));
    } catch (...) {
    }
    pending_engram_rows_.clear();
}

void Dsv41Engine::init_transfer() {
    auto& source = *stages_[0];
    auto& dest = *stages_[1];
    const int src_id = source.info.device_id;
    const int dst_id = dest.info.device_id;
    int max_packet_pos = 0;
    if (split_.candidates) {
        const auto ratio = cfg_.topo[cfg_.candidate_source_layer_id].compress_ratio;
        max_packet_pos = static_cast<int>(cfg_.candidate_block_size * cfg_.candidate_topk_blocks * ratio);
    }
    if (split_.kv_ratio > 0) {
        max_packet_pos += split_.kv_ratio - 1 - max_packet_pos % split_.kv_ratio;
    }
    if (plan_boundary(cfg_, split_, max_packet_pos, cfg_.index_topk,
                      cfg_.candidate_topk_blocks).bytes > kBoundaryBufferBytes) {
        throw std::runtime_error("model boundary packet exceeds 96 KiB");
    }

    std::string peer_error;
    if (opts_.gpu_transfer != GpuTransfer::Host) {
        int accessible = 0;
        auto status = hipDeviceCanAccessPeer(&accessible, dst_id, src_id);
        if (status != hipSuccess) peer_error = hipGetErrorString(status);
        else if (!accessible) peer_error = "HIP reports no peer access";
#ifdef _WIN32
        else if (opts_.gpu_transfer == GpuTransfer::Auto) peer_error = "Windows auto mode uses host staging";
#endif
        if (peer_error.empty()) {
            std::vector<uint8_t> pattern(kBoundaryBufferBytes);
            for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>(i ^ (i >> 8));
            {
                HipDeviceGuard guard(src_id);
                DSV41_HIP_CHECK(hipMemcpy(source.boundary_.data(), pattern.data(), pattern.size(), hipMemcpyHostToDevice));
            }
            HipDeviceGuard guard(dst_id);
            status = hipDeviceEnablePeerAccess(src_id, 0);
            owns_peer_access_ = status == hipSuccess;
            if (status == hipErrorPeerAccessAlreadyEnabled) {
                (void)hipGetLastError();
                status = hipSuccess;
            }
            if (status == hipSuccess) {
                status = hipMemcpyPeerAsync(dest.boundary_.data(), dst_id, source.boundary_.data(), src_id,
                                            kBoundaryBufferBytes, dest.stream_);
            }
            if (status == hipSuccess) status = hipStreamSynchronize(dest.stream_);
            if (status == hipSuccess) {
                std::vector<uint8_t> readback(kBoundaryBufferBytes);
                status = hipMemcpy(readback.data(), dest.boundary_.data(), readback.size(), hipMemcpyDeviceToHost);
                use_peer_ = status == hipSuccess && readback == pattern;
            }
            if (!use_peer_) {
                peer_error = status != hipSuccess ? hipGetErrorString(status) : "peer copy verification failed";
                if (owns_peer_access_) (void)hipDeviceDisablePeerAccess(src_id);
                owns_peer_access_ = false;
            }
        }
        if (!use_peer_) (void)hipGetLastError();
        if (!use_peer_ && opts_.gpu_transfer == GpuTransfer::Peer) {
            throw std::runtime_error("p2p transfer unavailable: " + peer_error);
        }
    }

    if (!use_peer_) {
        HipDeviceGuard guard(src_id);
        boundary_host_.alloc(kBoundaryBufferBytes, hipHostMallocPortable);
    }
    if (!peer_error.empty()) std::fprintf(stderr, "[Engine] p2p skipped: %s\n", peer_error.c_str());
    std::fprintf(stderr, "[Engine] GPU %d -> GPU %d: %s boundary transfer\n",
                 src_id, dst_id, use_peer_ ? "p2p" : "host");
}

void Dsv41Engine::transfer_boundary(const StageOutput& output, StepProfile& prof) {
    const auto plan = plan_boundary(cfg_, split_, pos_, output.topk_count, output.candidate_count);
    auto& source = *stages_[0];
    auto& dest = *stages_[1];
    const int src_id = source.info.device_id;
    const int dst_id = dest.info.device_id;
    auto move_fields = [&](GpuStage& stage, void* hidden, void* pre, bool pack) {
        std::array<void*, BoundaryPlan::Count> fields{hidden, pre};
        if (plan.kv_row >= 0) {
            const size_t row = static_cast<size_t>(plan.kv_row);
            fields[BoundaryPlan::Ckv] = stage.d_ckv_[split_.kv_source].as<uint8_t>() + row * ckv_row_bytes(cfg_.head_dim);
            fields[BoundaryPlan::Ik] = stage.d_ik_[split_.kv_source].as<uint8_t>() + row * ik_row_bytes(cfg_.index_head_dim);
        }
        fields[BoundaryPlan::Topk] = stage.d_topk_idx_.data();
        fields[BoundaryPlan::Candidates] = stage.d_cand_blocks_.data();
        for (size_t i = 0; i < fields.size(); ++i) {
            const auto [offset, bytes] = plan.slices[i];
            if (bytes == 0) continue;
            void* slot = stage.boundary_.as<uint8_t>() + offset;
            DSV41_HIP_CHECK(hipMemcpyAsync(pack ? slot : fields[i], pack ? fields[i] : slot, bytes,
                                           hipMemcpyDeviceToDevice, stage.stream_));
        }
    };

    const double started = now_sec();
    {
        HipDeviceGuard guard(src_id);
        move_fields(source, output.hidden, output.pre, true);
        if (!use_peer_) {
            DSV41_HIP_CHECK(hipMemcpyAsync(boundary_host_.data(), source.boundary_.data(), plan.bytes,
                                           hipMemcpyDeviceToHost, source.stream_));
        }
        source.spin_sync_stream();
    }
    {
        HipDeviceGuard guard(dst_id);
        if (use_peer_) {
            DSV41_HIP_CHECK(hipMemcpyPeerAsync(dest.boundary_.data(), dst_id, source.boundary_.data(), src_id,
                                               plan.bytes, dest.stream_));
        } else {
            DSV41_HIP_CHECK(hipMemcpyAsync(dest.boundary_.data(), boundary_host_.data(), plan.bytes,
                                           hipMemcpyHostToDevice, dest.stream_));
        }
        move_fields(dest, dest.d_h_a_.data(), dest.d_pre_cur_.data(), false);
        dest.cur_n_cand_ = plan.candidate_count;
        dest.spin_sync_stream();
    }
    prof.boundary_ms = (now_sec() - started) * 1000.0;
    prof.boundary_bytes = plan.bytes;
}

bool Dsv41Engine::forward_token(int32_t token_id, float* out_logits_host, bool compute_logits,
                                StepProfile* prof, std::string* err) {
    return advance_token(token_id, out_logits_host, compute_logits, prof, err, nullptr);
}

bool Dsv41Engine::advance_token(int32_t token_id, float* out_logits_host, bool compute_logits,
                                StepProfile* prof, std::string* err, int32_t* out_argmax) {
    if (!ready_) {
        if (err) *err = "engine is not initialized";
        return false;
    }
    if (pos_ >= opts_.max_context) {
        if (err) *err = "sequence position exceeded max_context";
        return false;
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= cfg_.vocab_size) {
        if (err) *err = "token_id out of range: " + std::to_string(token_id);
        return false;
    }

    StepProfile step{};
    StageOutput output{};
    const double started = now_sec();
    const EpochStats epoch0 = epoch_stats_;
#ifdef _WIN32
    const bool win_prof = win_stage_prof_ > 0;
    if (win_prof) win_prof_.lap_t = started;
#endif
    try {
        dyn_begin_token();
        if (stage_count_ == 2) {
            auto& front = *stages_[0];
            auto& back = *stages_[1];
#ifdef _WIN32
            // On WDDM, hipMemGetInfo + DXGI QueryVideoMemoryInfo on both GPUs every single token
            // adds measurable per-token driver latency; check every 16 tokens (~0.6 s) instead.
            const bool check_reserve = (pos_ & 15) == 0;
#else
            const bool check_reserve = true;
#endif
            if (check_reserve) {
                HipDeviceGuard guard(front.info.device_id);
                check_vram_reserve(front);
            }
            if (check_reserve || (back.dyn_ && !back.lane)) {
                HipDeviceGuard guard(back.info.device_id);
                if (check_reserve) check_vram_reserve(back);
                // Split mode: the back stage uploads while the front stage computes. The expert
                // lane publishes and uploads per layer instead.
                if (back.dyn_ && !back.lane) {
                    step.stages[1].vram_swaps += back.dyn_publish_uploads();
                    back.dyn_commit_ready();
                }
            }
        }
#ifdef _WIN32
        if (win_prof) win_prof_.lap(WinStageProfile::TokenSetup);
#endif
        for (int i = 0; i < compute_stages_; ++i) {
            auto& stage = *stages_[i];
            auto& stats = step.stages[i];
            {
                HipDeviceGuard guard(stage.info.device_id);
                const double stage_started = now_sec();
                if (stage.dyn_ && i == 1) stats.vram_swaps += stage.dyn_publish_uploads();
                const bool head = i + 1 == compute_stages_ && compute_logits;
                if (!stage.run_stage(token_id, head ? out_logits_host : nullptr, head ? out_argmax : nullptr,
                                     output, step, stats, err)) {
                    for (auto& s : stages_) if (s) s->drain();
                    reset();
                    return false;
                }
                // Keep the preceding FFN compute tail out of the transfer timing.
                if (i + 1 < compute_stages_) stage.spin_sync_stream();
                stats.wall_ms = (now_sec() - stage_started) * 1000.0;
                stats.vram_slots = stage.num_vram_experts_;
                stats.vram_upload_ms = stage.vram_upload_ms_;
                stage.vram_upload_ms_ = 0.0;
            }
            step.vram_exp_hits += stats.vram_exp_hits;
            step.cpu_exp_evals += stats.cpu_exp_evals;
            step.vram_swaps += stats.vram_swaps;
            if (i + 1 < compute_stages_) transfer_boundary(output, step);
        }
        if (expert_mode_) {
            auto& lane = *stages_[1];
            auto& stats = step.stages[1];
            stats.wall_ms = step.lane_wait_ms;
            stats.vram_slots = lane.num_vram_experts_;
            stats.vram_upload_ms = lane.vram_upload_ms_;
            lane.vram_upload_ms_ = 0.0;
            step.vram_exp_hits += stats.vram_exp_hits;
            step.vram_swaps += stats.vram_swaps;
        }
    } catch (const VramBudgetError& e) {
        if (err) *err = e.what();
        shutdown();
        reset();
        return false;
    } catch (const HipError& e) {
        if (err) *err = e.what();
        shutdown();
        reset();
        return false;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        for (auto& stage : stages_) if (stage) stage->drain();
        reset();
        return false;
    }
    ++pos_;
    step.unique_cpu_experts = step.cpu_exp_evals;
    step.total_ms = (now_sec() - started) * 1000.0;
#ifdef _WIN32
    if (win_prof) {
        ++win_prof_.tokens;
        win_prof_.total_ms += step.total_ms;
    }
#endif
    step.gpu_other_ms = std::max(0.0, step.total_ms - step.engram_io_ms - step.cpu_experts_ms);
    step.epoch_stall_ms = epoch_stats_.stall_ms - epoch0.stall_ms;
    step.epoch_waits = static_cast<int>(epoch_stats_.waits - epoch0.waits);
    if (prof) *prof = step;
    return true;
}

void Dsv41Engine::GpuStage::compress_and_select(int l, int p, QueryState query,
                                                 const CompressorRows& comp) {
    const auto& cfg_ = engine_.cfg_;
    const auto& lw = engine_.layers_[l];
    const auto& lt = cfg_.topo[l];
    const int D = static_cast<int>(cfg_.hidden_size);
    const int dh = static_cast<int>(cfg_.head_dim);
    const int rd = static_cast<int>(cfg_.qk_rope_head_dim);
    // 2F. Compressor (kv_source layers: 2, 8, 14, 20)
    if (lt.owns_kv_src && !comp.cache_prepared) {
        const int ks = lt.kv_src_idx;
        const int ratio = static_cast<int>(lt.compress_ratio);
        bool group_ready = false;
        int g = 0;

        if (ratio == 1) {
            if (!comp.key)
                gpu_gemv(lw.comp_kv.type, lw.comp_kv.ptr, query.x, d_kv_tmp_.as<float>(),
                         dh, D, 1.0f, false, stream_);
            gpu_rmsnorm(comp.key ? comp.key : d_kv_tmp_.as<float>(), static_cast<const float*>(lw.comp_norm.ptr),
                        d_latent_.as<float>(), dh, cfg_.rms_norm_eps, stream_);
            group_ready = true;
            g = p;
        } else {
            const float* even_key = comp.even_key;
            const float* even_gate = comp.even_gate;
            const float* key = comp.key;
            const float* gate = comp.gate;
            if (!key) {
                float* ck = d_comp_pair_ck_[ks].as<float>();
                float* cg = d_comp_pair_cg_[ks].as<float>();
                const int slot = p % 2;
                gpu_gemv(lw.comp_kv.type, lw.comp_kv.ptr, query.x, ck + slot * dh,
                         dh, D, 1.0f, false, stream_);
                gpu_gemv(lw.comp_gate.type, lw.comp_gate.ptr, query.x, cg + slot * dh,
                         dh, D, 1.0f, false, stream_);
                even_key = ck;
                even_gate = cg;
                key = ck + slot * dh;
                gate = cg + slot * dh;
            }
            if ((p + 1) % 2 == 0) {
                gpu_compressor_pool_norm(even_key, key, even_gate, gate,
                                         static_cast<const float*>(lw.comp_norm.ptr),
                                         d_latent_.as<float>(), dh, cfg_.rms_norm_eps, stream_);
                group_ready = true;
                g = p / 2;
            }
        }

        if (group_ready) {
            const int g_pos = g * ratio;
            // (1) Indexer key from PRE-RoPE latent[g] -> k_norm -> RoPE(g*R) -> packed MXFP4. The FP32 key only
            // needs a scratch row: d_iq_ is written after this step (below), on the same stream.
            const int kd = static_cast<int>(cfg_.index_head_dim);
            float* key_f32 = d_iq_.as<float>();
            gpu_gemv(lw.ix_k.type, lw.ix_k.ptr, d_latent_.as<float>(), key_f32, kd, dh, 1.0f, false, stream_);
            gpu_rmsnorm(key_f32, static_cast<const float*>(lw.ix_k_norm.ptr), key_f32, kd, cfg_.rms_norm_eps, stream_);
            gpu_rope_quant_pack_rows(1, key_f32, 0, d_ik_[ks].as<uint8_t>() + static_cast<size_t>(g) * ik_row_bytes(kd),
                                     0, d_freqs_comp_.as<float>(), kd, rd, g_pos, 0, /*quant=*/3, stream_);

            // (2) Compressed KV: latent[g] -> RoPE(g*R) -> packed NVFP4
            gpu_rope_quant_pack_rows(1, d_latent_.as<float>(), 0,
                                     d_ckv_[ks].as<uint8_t>() + static_cast<size_t>(g) * ckv_row_bytes(dh), 0,
                                     d_freqs_comp_.as<float>(), dh, rd, g_pos, 0, /*quant=*/2, stream_);
        }
    }

    // 2G. Lightning Indexer (ix_src layers: 2, 8, 14, 20, 24, 28, 32, 36)
    if (lt.compress_ratio == 0) {
        query.selected = 0;
    } else if (lt.owns_ix_src) {
        const int ratio = static_cast<int>(lt.compress_ratio);
        const int n_comp = (p + 1) / ratio;
        const int topk = static_cast<int>(cfg_.index_topk);
        const int bsz = static_cast<int>(cfg_.candidate_block_size);
        const int n_blocks = (n_comp + bsz - 1) / bsz;
        const bool need_cand = lt.is_cand_src && (n_blocks > static_cast<int>(cfg_.candidate_topk_blocks));

        if (lt.is_cand_src && !need_cand) query.candidates = 0;
        if (n_comp == 0) {
            query.selected = 0;
        } else if (n_comp <= topk && !need_cand) {
            query.selected = n_comp;
            gpu_fill_iota(query.topk, n_comp, stream_);
        } else {
            // Prefill supplies the projection rows in batch. Decode produces them on demand.
            float* iq = query.index_q ? query.index_q : d_iq_.as<float>();
            const float* iw = query.index_w;
            if (!query.index_q) {
                gpu_gemv(lw.ix_q_b.type, lw.ix_q_b.ptr, query.q_low, iq,
                         static_cast<int>(cfg_.index_n_heads * cfg_.index_head_dim),
                         static_cast<int>(cfg_.q_lora_rank), 1.0f, false, stream_);
            }
            gpu_rope_and_quant(iq, d_freqs_comp_.as<float>(),
                               static_cast<int>(cfg_.index_n_heads),
                               static_cast<int>(cfg_.index_head_dim), rd, p,
                               /*inverse=*/false, /*quant=*/3, stream_);
            if (!iw) {
                const float iw_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.index_head_dim) *
                                                        static_cast<float>(cfg_.index_n_heads));
                gpu_gemv(lw.ix_proj.type, lw.ix_proj.ptr, query.x, d_iw_.as<float>(),
                         static_cast<int>(cfg_.index_n_heads), D, iw_scale, false, stream_);
                iw = d_iw_.as<float>();
            }

            const bool use_cand = lt.uses_cand && (n_blocks > static_cast<int>(cfg_.candidate_topk_blocks));
            const int k_blk = static_cast<int>(cfg_.candidate_topk_blocks);
            const int heads = static_cast<int>(cfg_.index_n_heads), kd = static_cast<int>(cfg_.index_head_dim);
            const uint8_t* keys = d_ik_[lt.kv_src_idx].as<uint8_t>();
            float* scores = d_ix_scores_.as<float>();
            // Later Indexer layers score only the keys of the candidate blocks (ascending, latest block included).
            const IndexerCandidates cand =
                use_cand ? IndexerCandidates{query.blocks, 0, k_blk, bsz} : IndexerCandidates{};
            const int n_eval = use_cand ? n_comp - (n_blocks - k_blk) * bsz : n_comp;
            const bool cand_fits = k_blk <= 2048 && (k_blk - 1) * bsz >= topk;
            // On the GPU the candidate source layer scores every key and picks the blocks from their maxima. Same
            // picks as the host path below.
            if (query.gpu_topk && topk <= 1024 && ((!need_cand && !use_cand) || cand_fits)) {
                gpu_indexer_score_rows(iq, 0, iw, 0, keys, 1, p, ratio, heads, kd, cand, scores, 0, nullptr,
                                       /*wmma=*/false, stream_);
                if (need_cand) {
                    gpu_indexer_block_max_rows(scores, 0, 1, p, ratio, bsz, scores + n_comp, 0, stream_);
                    gpu_indexer_topk_rows(scores + n_comp, 0, 1, p, ratio, k_blk, query.blocks, k_blk, stream_, bsz);
                    query.candidates = k_blk;
                }
                gpu_indexer_topk_rows(scores, 0, 1, p, ratio, topk, query.topk, topk, stream_, 1, cand);
                query.selected = topk;
                return;
            }
            gpu_indexer_score_rows(iq, 0, iw, 0, keys, 1, p, ratio, heads, kd, cand, scores, 0, d_ix_pos_.as<int32_t>(),
                                   /*wmma=*/false, stream_);

            DSV41_HIP_CHECK(hipMemcpyAsync(h_ix_scores_.data(), d_ix_scores_.data(),
                                           static_cast<size_t>(n_eval) * sizeof(float),
                                           hipMemcpyDeviceToHost, stream_));
            DSV41_HIP_CHECK(hipMemcpyAsync(h_ix_pos_.data(), d_ix_pos_.data(),
                                           static_cast<size_t>(n_eval) * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, stream_));
            spin_sync_stream();
            ++host_topk_syncs_;  // read by the decode stage profiler (DSV41_WIN_STAGE_PROF)

            if (need_cand) {
                std::vector<std::pair<float, int32_t>> bmax(static_cast<size_t>(n_blocks));
                for (int b = 0; b < n_blocks; ++b) {
                    float mx = -std::numeric_limits<float>::infinity();
                    int end = std::min(n_comp, (b + 1) * bsz);
                    for (int j = b * bsz; j < end; ++j) mx = std::max(mx, h_ix_scores_.as<float>()[static_cast<size_t>(j)]);
                    if (b == n_blocks - 1) mx = std::numeric_limits<float>::infinity(); // latest block pinned
                    bmax[static_cast<size_t>(b)] = {mx, b};
                }
                auto cmp_blk = [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                };
                std::nth_element(bmax.begin(), bmax.begin() + k_blk, bmax.end(), cmp_blk);
                // Candidate lists are ascending (IndexerCandidates).
                std::sort(bmax.begin(), bmax.begin() + k_blk,
                          [](const auto& a, const auto& b) { return a.second < b.second; });
                query.candidates = k_blk;
                for (int i = 0; i < k_blk; ++i) h_cand_blocks_.as<int32_t>()[static_cast<size_t>(i)] = bmax[static_cast<size_t>(i)].second;
                DSV41_HIP_CHECK(hipMemcpyAsync(query.blocks, h_cand_blocks_.data(),
                                               static_cast<size_t>(k_blk) * sizeof(int32_t),
                                               hipMemcpyHostToDevice, stream_));
            }

            std::vector<std::pair<float, int32_t>> items;
            items.reserve(static_cast<size_t>(n_eval));
            for (int i = 0; i < n_eval; ++i) {
                int32_t pos_i = h_ix_pos_.as<int32_t>()[static_cast<size_t>(i)];
                if (pos_i < n_comp) items.emplace_back(h_ix_scores_.as<float>()[static_cast<size_t>(i)], pos_i);
            }
            int k_sel = std::min(topk, static_cast<int>(items.size()));
            auto cmp = [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            };
            std::nth_element(items.begin(), items.begin() + k_sel, items.end(), cmp);
            std::sort(items.begin(), items.begin() + k_sel, cmp);
            query.selected = k_sel;
            for (int i = 0; i < k_sel; ++i) h_topk_.as<int32_t>()[static_cast<size_t>(i)] = items[static_cast<size_t>(i)].second;
            DSV41_HIP_CHECK(hipMemcpyAsync(query.topk, h_topk_.data(),
                                           static_cast<size_t>(k_sel) * sizeof(int32_t),
                                           hipMemcpyHostToDevice, stream_));
        }
    }

}

// DSV41_PREGATE_TRACE: apply the routers of layers l + 1 .. l + kPregateAhead to this layer's router input
// (d_x_, still x_ffn here) and record their top-kPregateTop next to this layer's actual routing. Trace mode
// only: synchronous copies, never on the normal decode path.
void Dsv41Engine::GpuStage::write_pregate_record(int l, const int32_t* all_idx, int active_k, const bool* skip,
                                                 const GpuStage* lane) {
    const auto& cfg_ = engine_.cfg_;
    const int D = static_cast<int>(cfg_.hidden_size);
    const int E = static_cast<int>(cfg_.n_routed_experts);
    auto status = [&](int layer, int32_t e) -> int32_t {
        const size_t gi = static_cast<size_t>(layer) * E + static_cast<size_t>(e);
        if (vram_exp_ptr_[gi]) return 1;
        if (lane && lane->vram_exp_ptr_[gi]) return 2;
        return 0;
    };
    std::vector<int32_t> rec;
    rec.reserve(1 + 2 * static_cast<size_t>(active_k) + 2 * kPregateAhead * kPregateTop);
    rec.push_back(l);
    for (int r = 0; r < active_k; ++r) rec.push_back(all_idx[r]);
    for (int r = 0; r < active_k; ++r) {
        const int32_t st = status(l, all_idx[r]);
        rec.push_back(st == 0 && skip[r] ? 3 : st);
    }
    std::vector<float> logits(static_cast<size_t>(E)), bias(static_cast<size_t>(E));
    std::vector<int32_t> order(static_cast<size_t>(E));
    std::vector<float> score(static_cast<size_t>(E));
    for (int d = 1; d <= kPregateAhead; ++d) {
        const int ln = l + d;
        if (ln >= end_layer) {
            for (int i = 0; i < 2 * kPregateTop; ++i) rec.push_back(-1);
            continue;
        }
        const auto& nw = engine_.layers_[ln];
        float* out = d_pregate_logits_.as<float>() + static_cast<size_t>(d - 1) * E;
        gpu_gemv(nw.gate_inp.type, nw.gate_inp.ptr, d_x_.as<float>(), out, E, D, 1.0f, false, stream_);
        DSV41_HIP_CHECK(hipStreamSynchronize(stream_));
        DSV41_HIP_CHECK(hipMemcpy(logits.data(), out, E * sizeof(float), hipMemcpyDeviceToHost));
        DSV41_HIP_CHECK(hipMemcpy(bias.data(), nw.exp_bias.ptr, E * sizeof(float), hipMemcpyDeviceToHost));
        for (int i = 0; i < E; ++i) {
            const float x = logits[static_cast<size_t>(i)];
            const float sp = x > 20.0f ? x : std::log1p(std::exp(x));
            score[static_cast<size_t>(i)] = std::sqrt(sp) + bias[static_cast<size_t>(i)];
            order[static_cast<size_t>(i)] = i;
        }
        std::partial_sort(order.begin(), order.begin() + kPregateTop, order.end(), [&](int32_t a, int32_t b) {
            const float sa = score[static_cast<size_t>(a)], sb = score[static_cast<size_t>(b)];
            return sa > sb || (sa == sb && a < b);
        });
        for (int i = 0; i < kPregateTop; ++i) rec.push_back(order[static_cast<size_t>(i)]);
        for (int i = 0; i < kPregateTop; ++i) rec.push_back(status(ln, order[static_cast<size_t>(i)]));
    }
    std::fwrite(rec.data(), sizeof(int32_t), rec.size(), engine_.pregate_trace_);
}

// ---- Decode pre-gating prefetch (EngineOptions::prefetch, docs/HW_SQUEEZE_DESIGN.md lever A) ----
//
// Copies overlapping GPU kernels slow them down a lot on gfx1201 (small kernels stall ~30 us each), so
// the copies run only while GPU 0 waits for the CPU experts: at layer l (after its GPU experts) the router
// of layer l + D is applied to layer l's router input; at layer l + 1, just before its CPU experts, up to
// min(prefetch, CPU experts of that layer) predicted experts are copied, gated behind GPU 0's expert work.
// A slot is used only once its copy has completed; it never makes GPU 0 wait.

size_t Dsv41Engine::GpuStage::prefetch_scratch(bool allocate) {
    const auto& opts = engine_.opts_;
    if (lane || (opts.prefetch <= 0 && opts.offload_now <= 0)) return 0;
    const int dist = std::clamp(opts.prefetch_ahead, 2, 3);
    size_t slot_bytes = 0;
    for (int l = first_layer; l < end_layer; ++l) {
        const auto& le = engine_.exp_layout_[l];
        slot_bytes = std::max(slot_bytes, align_up(le.gate_bytes + le.up_bytes + le.down_bytes, 256));
    }
    size_t off_bytes = 0;
    if (opts.offload_now > 0) {
#ifdef _WIN32
        bool use_dma = true;
        if (const char* env_m = std::getenv("DSV41_WIN_OFFLOAD_MODE")) {
            use_dma = (std::strcmp(env_m, "dma") == 0);
        }
        // DSV41_WIN_OFFLOAD_KEEP: minimum CPU-kept experts per layer (default 3 on single-CCD hosts where
        // same_merge DMA of a 3rd offload costs more than CPU saves; default 4 on multi-CCD hosts whose
        // ~74+ GB/s CPU outpaces PCIe DMA offload on the 4th miss).
        const int default_keep = detail::win32_l3_domain_count() > 1 ? 4 : 3;
        int keep = std::max(opts.offload_keep, default_keep);
        if (const char* env_k = std::getenv("DSV41_WIN_OFFLOAD_KEEP")) {
            keep = std::max(opts.offload_keep, std::atoi(env_k));
        }
        static constexpr struct {
            const char* name;
            WinOffloadRule rule;
        } kOffloadRules[] = {{"win", WinOffloadRule::Win}, {"balanced", WinOffloadRule::Balanced},
                             {"balanced_gpu", WinOffloadRule::BalancedGpu}, {"linux", WinOffloadRule::Linux}};
        WinOffloadRule rule = WinOffloadRule::Win;
        if (const char* env_r = std::getenv("DSV41_WIN_OFFLOAD_RULE")) {
            bool known = false;
            for (const auto& r : kOffloadRules) {
                if (std::strcmp(env_r, r.name) == 0) {
                    rule = r.rule;
                    known = true;
                }
            }
            if (!known && allocate) {
                std::fprintf(stderr, "[Engine] ignoring DSV41_WIN_OFFLOAD_RULE=%s (win, balanced, balanced_gpu, "
                                     "linux), using win\n", env_r);
            }
        }
        const char* rule_name = win_offload_rule_name(rule);
        static constexpr struct {
            const char* name;
            WinDmaQueue mode;
        } kDmaQueues[] = {{"dual", WinDmaQueue::Dual}, {"dual_no_pf_query", WinDmaQueue::DualNoPfQuery},
                          {"same", WinDmaQueue::Same}, {"dual_merge", WinDmaQueue::DualMerge},
                          {"same_merge", WinDmaQueue::SameMerge}};
        WinDmaQueue queue = WinDmaQueue::SameMerge;
        const char* queue_name = kDmaQueues[4].name;
        if (const char* env_q = std::getenv("DSV41_WIN_DMA_QUEUE")) {
            bool known = false;
            for (const auto& q : kDmaQueues) {
                if (std::strcmp(env_q, q.name) == 0) {
                    queue = q.mode;
                    queue_name = q.name;
                    known = true;
                }
            }
            if (!known && allocate) {
                std::fprintf(stderr, "[Engine] ignoring DSV41_WIN_DMA_QUEUE=%s (dual, dual_no_pf_query, same, "
                                     "dual_merge, same_merge), using same_merge\n", env_q);
            }
        }
        const int n = std::min(opts.offload_now, 4);
        if (use_dma) off_bytes = align_up(static_cast<size_t>(n) * slot_bytes, 64 * 1024);
        if (allocate) {
            off_n_ = n;
            win_offload_dma_ = use_dma;
            win_offload_keep_ = keep;
            win_offload_rule_ = rule;
            if (use_dma) {
                win_dma_queue_ = queue;
                off_slot_bytes_ = slot_bytes;
                d_off_slots_.alloc(static_cast<size_t>(n) * slot_bytes);
                DSV41_HIP_CHECK(hipEventCreateWithFlags(&off_gu_done_[0], hipEventDisableTiming));
                if (!pf_stream_) DSV41_HIP_CHECK(hipStreamCreateWithFlags(&pf_stream_, hipStreamNonBlocking));
                std::fprintf(stderr, "[Engine] GPU %d: Tier-2 DMA offload up to %d CPU-miss experts/layer "
                                     "(keep %d, rule=%s, queue=%s), %.1f MiB\n",
                             info.device_id, off_n_, win_offload_keep_, rule_name, queue_name,
                             static_cast<double>(n * slot_bytes) / (1024.0 * 1024.0));
            } else {
                std::fprintf(stderr, "[Engine] GPU %d: batched zero-copy offload up to %d CPU-miss experts/layer "
                                     "(keep %d, rule=%s)\n",
                             info.device_id, off_n_, win_offload_keep_, rule_name);
            }
        }
#else
        const int n = std::min(opts.offload_now, 8);
        off_bytes = align_up(static_cast<size_t>(n) * slot_bytes, 64 * 1024);
        if (allocate) {
            off_n_ = n;
            off_slot_bytes_ = slot_bytes;
            d_off_slots_.alloc(static_cast<size_t>(n) * slot_bytes);
            for (int j = 0; j < n; ++j) {
                DSV41_HIP_CHECK(hipEventCreateWithFlags(&off_gu_done_[j], hipEventDisableTiming));
                DSV41_HIP_CHECK(hipEventCreateWithFlags(&off_dn_done_[j], hipEventDisableTiming));
            }
            if (!pf_stream_) DSV41_HIP_CHECK(hipStreamCreateWithFlags(&pf_stream_, hipStreamNonBlocking));
            std::fprintf(stderr, "[Engine] GPU %d: offload up to %d CPU-miss experts per layer (keep %d on CPU), "
                         "%.1f MiB\n", info.device_id, n, opts.offload_keep,
                         static_cast<double>(n * slot_bytes) / (1024.0 * 1024.0));
        }
#endif
    }
    if (opts.prefetch <= 0) return off_bytes;
    // Target t is written at layer t - dist + 1 and read at t: dist groups are live at once.
    const int groups = dist;
    const int per_group = opts.prefetch;
    const size_t n_slots = static_cast<size_t>(groups) * per_group;
    size_t bytes = align_up(n_slots * slot_bytes, 64 * 1024) + 2 * 64 * 1024 + off_bytes;
    if (!allocate) return bytes;
    pf_groups_ = groups;
    pf_group_slots_ = per_group;
    pf_dist_ = dist;
    d_pf_slots_.alloc(n_slots * slot_bytes);
    d_pf_idx_.alloc(2 * kPfTop * sizeof(int32_t));
    d_pf_w_.alloc(kPfTop * sizeof(float));
    h_pf_idx_.alloc(2 * kPfTop * sizeof(int32_t), hipHostMallocPortable | hipHostMallocMapped);
    void* dev = nullptr;
    DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, h_pf_idx_.data(), 0));
    pf_idx_host_dev_ = static_cast<int32_t*>(dev);
    DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, h_stage_x_.data(), 0));
    x_host_dev_ = static_cast<float*>(dev);
    DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, h_stage_y_.data(), 0));
    y_host_dev_ = static_cast<const float*>(dev);
    pf_slots_.assign(n_slots, PrefetchSlot{});
    pf_slot_ptr_.resize(n_slots);
    for (size_t i = 0; i < n_slots; ++i) {
        pf_slot_ptr_[i] = d_pf_slots_.as<uint8_t>() + i * slot_bytes;
        DSV41_HIP_CHECK(hipEventCreateWithFlags(&pf_slots_[i].done, hipEventDisableTiming));
    }
    if (!pf_stream_) DSV41_HIP_CHECK(hipStreamCreateWithFlags(&pf_stream_, hipStreamNonBlocking));
    DSV41_HIP_CHECK(hipEventCreateWithFlags(&pf_ready_, hipEventDisableTiming));
    std::fprintf(stderr, "[Engine] GPU %d: prefetch up to %d experts per layer, predicted %d layers ahead, "
                 "%zu slots (%.1f MiB)\n", info.device_id, opts.prefetch, dist, n_slots,
                 static_cast<double>(n_slots * slot_bytes) / (1024.0 * 1024.0));
    return bytes;
}

// Enqueue on stream_ right after layer l's GPU experts: router of layer l + dist on layer l's router input,
// top-kPfTop ids into the host buffer half of layer l's parity. pf_ready_ also gates the copies.
void Dsv41Engine::GpuStage::pf_predict(int l) {
    const auto& cfg_ = engine_.cfg_;
    const int D = static_cast<int>(cfg_.hidden_size);
    const int E = static_cast<int>(cfg_.n_routed_experts);
    const int t = l + pf_dist_;
    if (t < end_layer) {
        const auto& nw = engine_.layers_[t];
        const int half = (l & 1) * kPfTop;
        float* logits = d_pregate_logits_.as<float>();
        gpu_gemv(nw.gate_inp.type, nw.gate_inp.ptr, d_x_.as<float>(), logits, E, D, 1.0f, false, stream_);
        gpu_moe_router(logits, static_cast<const float*>(nw.exp_bias.ptr), E, kPfTop, 1.0f,
                       d_pf_idx_.as<int32_t>() + half, d_pf_w_.as<float>(), stream_);
        gpu_copy_f32(reinterpret_cast<float*>(pf_idx_host_dev_ + half),
                     reinterpret_cast<const float*>(d_pf_idx_.as<int32_t>() + half), kPfTop, stream_);
    }
    // Recorded on every layer: the copies submitted in this layer start after its GPU experts.
    DSV41_HIP_CHECK(hipEventRecord(pf_ready_, stream_));
}

int Dsv41Engine::GpuStage::pf_find(int l, int32_t e) const {
    if (pf_groups_ == 0) return -1;
    const int g = l % pf_groups_;
    for (int j = 0; j < pf_group_slots_; ++j) {
        const int s = g * pf_group_slots_ + j;
        if (pf_slots_[static_cast<size_t>(s)].layer == l && pf_slots_[static_cast<size_t>(s)].expert == e) return s;
    }
    return -1;
}

// Layer l, host, before the CPU experts: copy up to `budget` experts of the prediction made at layer l - 1
// for target layer l - 1 + dist (complete since the router sync of layer l).
void Dsv41Engine::GpuStage::pf_issue(int l, int budget, const GpuStage* lane_stage, StepProfile& prof) {
    const int t = l - 1 + pf_dist_;
    if (l <= first_layer || t >= end_layer) return;
    if (budget <= 0) { ++prof.pf_unready; return; }
    const double t0 = now_sec();
    const size_t E = engine_.cfg_.n_routed_experts;
    const int32_t* pred = h_pf_idx_.as<int32_t>() + ((l - 1) & 1) * kPfTop;
    const size_t row = static_cast<size_t>(t) * E;
    int32_t want[kPfTop];
    int n_want = 0;
    for (int i = 0; i < kPfTop && n_want < budget; ++i) {
        const int32_t e = pred[i];
        if (e < 0 || static_cast<size_t>(e) >= E) continue;
        const size_t gi = row + static_cast<size_t>(e);
        if (vram_exp_ptr_[gi] || (lane_stage && lane_stage->vram_exp_ptr_[gi])) continue;
        want[n_want++] = e;
    }
    const int g = t % pf_groups_;
    bool gated = false;
    for (int w = 0; w < n_want; ++w) {
        if (pf_find(t, want[w]) >= 0) continue;   // already there (or on its way)
        // Free slot: one holding another layer first, then one of this layer not wanted now.
        int pick = -1;
        for (int pass = 0; pass < 2 && pick < 0; ++pass) {
            for (int j = 0; j < pf_group_slots_ && pick < 0; ++j) {
                const int s = g * pf_group_slots_ + j;
                const auto& ps = pf_slots_[static_cast<size_t>(s)];
                if (pass == 0 && ps.layer != t) pick = s;
                if (pass == 1) {
                    bool wanted = false;
                    for (int v = 0; v < n_want; ++v) wanted |= ps.expert == want[v];
                    if (!wanted) pick = s;
                }
            }
        }
        if (pick < 0) break;
        const uint8_t* src[3];
        size_t n[3];
        if (!engine_.cpu_experts_->expert_host_ptrs(static_cast<uint32_t>(t), static_cast<uint32_t>(want[w]),
                                                    src, n)) {
            break;
        }
        if (!gated) {
            DSV41_HIP_CHECK(hipStreamWaitEvent(pf_stream_, pf_ready_, 0));
            gated = true;
        }
        auto& ps = pf_slots_[static_cast<size_t>(pick)];
        uint8_t* dst = pf_slot_ptr_[static_cast<size_t>(pick)];
        size_t o = 0;
        for (int p3 = 0; p3 < 3; ++p3) {
            DSV41_HIP_CHECK(hipMemcpyAsync(dst + o, src[p3], n[p3], hipMemcpyHostToDevice, pf_stream_));
            o += n[p3];
        }
        DSV41_HIP_CHECK(hipEventRecord(ps.done, pf_stream_));
        ps.layer = t;
        ps.expert = want[w];
        ++prof.pf_issued;
    }
    prof.pf_host_ms += (now_sec() - t0) * 1000.0;
}

template <bool Profile>
bool Dsv41Engine::GpuStage::run_stage_impl(int32_t token_id, float* out_logits_host, int32_t* out_argmax,
                                           StageOutput& output,
                                           StepProfile& prof, StageProfile& stats, std::string* err) {
    const auto& cfg_ = engine_.cfg_;
    const auto& opts_ = engine_.opts_;
    const auto& layers_ = engine_.layers_;
    const auto& exp_layout_ = engine_.exp_layout_;
    const bool first_stage = first_layer == 0;
    const bool final_stage = end_layer == static_cast<int>(cfg_.num_hidden_layers);

    // DSV41_WIN_STAGE_PROF: lap(b) charges the host time since the previous lap to bucket b. With
    // Profile = false it is an empty inline call, and every other profiler statement below sits behind
    // `if constexpr (Profile)`.
    [[maybe_unused]] WinStageProfile& wp = engine_.win_prof_;
    const auto lap = [&]([[maybe_unused]] WinStageProfile::Bucket b) {
        if constexpr (Profile) wp.lap(b);
    };
    [[maybe_unused]] uint64_t prof_syncs0 = 0;
    [[maybe_unused]] bool prof_probe = false;     // level 2 GPU overlap probe
    [[maybe_unused]] int prof_prev_part = -1;     // WinStageProfile::PrevPart of the previous layer
    [[maybe_unused]] bool prof_prev_off = false, prof_prev_cpu = false;
    // Level 3 (coherent flag + wall_clock64 probes): only on the final stage, whose end-of-token
    // spin_sync_stream() makes every probe write visible before the slots are read back.
    [[maybe_unused]] bool prof_probe3 = false;
    [[maybe_unused]] uint32_t prof_prev_pseq = 0;  // probe seq of the previous layer when it had CPU experts
    [[maybe_unused]] uint32_t prof_prev_pseq_any = 0;  // probe seq of the previous layer (any layer)
    if constexpr (Profile) {
        wp.mark();  // the caller's bookkeeping between stages stays in `other`
        prof_syncs0 = host_topk_syncs_;
        prof_probe = engine_.win_stage_prof_ >= 2 && !prof_post_done_.empty();
#ifdef _WIN32
        prof_probe3 = prof_probe && engine_.win_stage_prof_ >= 3 && win_probe_host_ && win_probe_dev_ &&
                      final_stage && win_probe_note_.size() >= static_cast<size_t>(end_layer);
#endif
    }

    const int active_k = (opts_.experts_per_tok > 0) ? opts_.experts_per_tok
                                                     : static_cast<int>(cfg_.num_experts_per_tok);

    const int p = engine_.pos_;
    const int D = static_cast<int>(cfg_.hidden_size);
    const int H = static_cast<int>(cfg_.hc_mult);
    const int Nh = static_cast<int>(cfg_.num_attention_heads);
    const int dh = static_cast<int>(cfg_.head_dim);
    const int rd = static_cast<int>(cfg_.qk_rope_head_dim);
    const int FF = static_cast<int>(cfg_.moe_intermediate_size);

    // Record the compressed token for Engram and queue the L1 and L14 row lookups on the persistent Engram
    // worker: L1 first, L14 right after it (before this thread reaches layer 1). Layer 1 / 14 wait for them.
    int eg_jobs = 0;
    if (first_stage && cfg_.engram.present) {
        int32_t ctok = (static_cast<size_t>(token_id) < cfg_.engram.token_map.size())
                           ? cfg_.engram.token_map[static_cast<size_t>(token_id)]
                           : 0;
        engine_.engram_drain();  // the worker reads comp_history_ (idle here; defensive)
        engine_.comp_history_.push_back(ctok);
        float* const eg_dst[2] = {h_stage_eg_[0].as<float>(), h_stage_eg_[1].as<float>()};
        const int n = std::min<int>(2, static_cast<int>(cfg_.engram.layers.size()));
        if (n > 0 && engine_.engram_submit(static_cast<size_t>(p), eg_dst, n)) eg_jobs = n;
    }
    // Every exit (success, error return or exception) waits for the batch and merges its rows, so the
    // worker never runs past this token (comp_history_, h_stage_eg_ and the row cache stay consistent).
    struct EngramDrain {
        Dsv41Engine& engine;
        bool active;
        ~EngramDrain() {
            if (active) engine.engram_drain();
        }
    } eg_drain{engine_, eg_jobs > 0};

    struct HcState {
        float* h_cur;
        float* h_nxt;
        float* pre_cur;
        float* pre_nxt;
        bool pending_post = false;
        const float* y2_src = nullptr;

        void consume_post() {
            if (pending_post) {
                std::swap(h_cur, h_nxt);
                std::swap(pre_cur, pre_nxt);
            }
            pending_post = false;
            y2_src = nullptr;
        }
    } hc{d_h_a_.as<float>(), d_h_b_.as<float>(), d_pre_cur_.as<float>(), d_pre_next_.as<float>()};

    // Only the front stage embeds the token. The back stage reads the transferred activation.
    const float init_pre[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (first_stage) {
        float* emb_f32 = h_stage_x_.as<float>();
        dequant_row_ref(engine_.embed_type_, engine_.embed_ram_.data() +
                        static_cast<size_t>(token_id) * engine_.embed_row_bytes_, emb_f32, D);
        if (x_host_dev_) {
            gpu_batch_embed(x_host_dev_, hc.h_cur, hc.pre_cur, 1, D, H, D, stream_);
        } else {
            for (int stream = 0; stream < H; ++stream) {
                DSV41_HIP_CHECK(hipMemcpyAsync(hc.h_cur + static_cast<size_t>(stream) * D, emb_f32,
                                               static_cast<size_t>(D) * sizeof(float),
                                               hipMemcpyHostToDevice, stream_));
            }
            DSV41_HIP_CHECK(hipMemcpyAsync(hc.pre_cur, init_pre, sizeof(init_pre), hipMemcpyHostToDevice, stream_));
        }
    }

    int cur_n_sel = first_stage ? 0 : output.topk_count;
    GpuStage* lane = engine_.expert_mode_ ? engine_.stages_[1].get() : nullptr;
    GpuStage* tiers[2] = {this, lane};
    const int n_tiers = lane ? 2 : 1;
    StageProfile* lane_stats = lane ? &prof.stages[1] : nullptr;
    auto* chain = lane ? lane->lane_chain_.get() : nullptr;

    // 2. Transformer layers 0 .. 39
    double gpu_bkt[8] = {}; // 0:engram_gpu, 1:mhc, 2:qkv, 3:comp_ix, 4:attn+invrope, 5:out_proj, 6:router+d2h, 7:ffn_post+head
    struct KernelEvents {
        hipEvent_t events[8]{};
        ~KernelEvents() {
            for (auto e : events) if (e) (void)hipEventDestroy(e);
        }
    } events;
    auto& pe = events.events;
    const bool do_prof_gpu = opts_.verbose && (p == 28 || p == 16);
    if (do_prof_gpu) {
        for (auto& e : pe) DSV41_HIP_CHECK(hipEventCreate(&e));
    }
    auto mark = [&](int idx) { if (do_prof_gpu) DSV41_HIP_CHECK(hipEventRecord(pe[idx], stream_)); };
    auto accum_e = [&](int bkt, int a, int b) {
        if (!do_prof_gpu) return;
        float ms = 0.0f;
        DSV41_HIP_CHECK(hipEventSynchronize(pe[b]));
        DSV41_HIP_CHECK(hipEventElapsedTime(&ms, pe[a], pe[b]));
        gpu_bkt[bkt] += ms;
    };

    // The dedicated decode kernels can use a different reduction order from chunked execution.
    const bool fast_decode = !opts_.strict_decode &&
                             (opts_.fast_decode || (opts_.batch_capacity == 1 && opts_.prefill_capacity <= 1));
    const bool gfx1201 = info.gcn_arch.starts_with("gfx1201");
    const auto project = [&](const GpuTensorView& w, const float* x, float* y, int rows, int cols,
                             hipStream_t stream) {
        if (fast_decode) gpu_decode_gemv(w.type, w.ptr, x, y, rows, cols, 1.0f, false, gfx1201, stream);
        else gpu_gemv(w.type, w.ptr, x, y, rows, cols, 1.0f, false, stream);
    };
    const auto launch_shared_swiglu = [&](const LayerGpuWeights& lw, hipStream_t stream) {
        if (!(opts_.fuse_kernels && lw.sh_gate.type == lw.sh_up.type &&
              (fast_decode || lw.sh_gate.type != GgmlType::Q5_K) &&
              gpu_gemv_swiglu(lw.sh_gate.type, lw.sh_gate.ptr, lw.sh_up.ptr, d_x_.as<float>(),
                              d_sh_act_.as<float>(), FF, D, cfg_.swiglu_limit, stream, fast_decode))) {
            project(lw.sh_gate, d_x_.as<float>(), d_sh_g_.as<float>(), FF, D, stream);
            project(lw.sh_up, d_x_.as<float>(), d_sh_u_.as<float>(), FF, D, stream);
            gpu_clamped_swiglu(d_sh_g_.as<float>(), d_sh_u_.as<float>(), d_sh_act_.as<float>(),
                               FF, cfg_.swiglu_limit, stream);
        }
    };

    // The FFN post update of layer l-1 is deferred and fused into layer l's attention mHC step
    // (gpu_hc_fused) unless Engram has to modify h in between.
    const bool hc_fuse = opts_.fuse_kernels && d_hc_fuse_.data() != nullptr;
    auto flush_post = [&](HcState& h, hipStream_t stream) {
        if (!h.pending_post) return;
        if (h.y2_src) gpu_vec_add(d_y_.as<float>(), h.y2_src, D, stream);
        gpu_hc_post_update(h.h_cur, d_y_.as<float>(), d_post_.as<float>(), d_comb_.as<float>(),
                            h.h_nxt, H, D, stream);
        h.consume_post();
    };
    // mHC step on h_cur (+ pending post update): mix-split -> (pre_nxt, d_post_, d_comb_),
    // x = RMSNorm(pre_cur-combined h) * norm_w.
    auto hc_step = [&](HcState& h, const GpuTensorView& fn, const GpuTensorView& sc, const GpuTensorView& bs,
                       const GpuTensorView& norm_w, hipStream_t stream, const DecodeState* state = nullptr) {
        if (hc_fuse) {
            const float* h_in = h.h_cur;
            const bool post = h.pending_post;
            // A non-null capture argument enables the runtime y2 pointer for Full graphs with a post.
            const float* y2 = post ? (state ? d_y_routed_.as<float>() : h.y2_src) : nullptr;
            h.consume_post();
            gpu_hc_fused(h_in, post ? d_y_.as<float>() : nullptr, y2,
                          d_post_.as<float>(), d_comb_.as<float>(), post ? h.h_cur : nullptr,
                         static_cast<const float*>(fn.ptr), static_cast<const float*>(sc.ptr),
                         static_cast<const float*>(bs.ptr),
                          h.pre_nxt, d_post_.as<float>(), d_comb_.as<float>(),
                          h.pre_cur, static_cast<const float*>(norm_w.ptr), d_x_.as<float>(),
                         d_hc_fuse_.data(), D, static_cast<int>(cfg_.hc_sinkhorn_iters),
                          cfg_.rms_norm_eps, cfg_.hc_eps, stream, state);
            return;
        }
        flush_post(h, stream);
        gpu_hc_mix_split(h.h_cur, static_cast<const float*>(fn.ptr), static_cast<const float*>(sc.ptr),
                         static_cast<const float*>(bs.ptr), d_hc_mix_tmp_.as<float>(),
                          h.pre_nxt, d_post_.as<float>(), d_comb_.as<float>(),
                          H, D, static_cast<int>(cfg_.hc_sinkhorn_iters), cfg_.rms_norm_eps, cfg_.hc_eps, stream);
        gpu_hc_pre_rmsnorm(h.h_cur, h.pre_cur, static_cast<const float*>(norm_w.ptr),
                            d_x_.as<float>(), H, D, cfg_.rms_norm_eps, stream);
    };

    const int win_cap = static_cast<int>(cfg_.sliding_window);
    const int win_slot = p % win_cap;
    const int n_win = std::min(p + 1, win_cap);
    const int win_start = p + 1 > win_cap ? (p + 1) % win_cap : 0;
    auto window_ring = [&](int l) {
        return d_win_kv_.as<float>() + static_cast<size_t>(l - first_layer) * win_cap * dh;
    };
    auto layer_freqs = [&](const LayerTopology& lt) {
        return lt.compress_ratio == 0 ? d_freqs_win_.as<float>() : d_freqs_comp_.as<float>();
    };
    auto launch_head = [&](const LayerGpuWeights& lw, HcState& h, float* win_ring_l, const float* freqs,
                           hipStream_t stream, const DecodeState* state) {
        // 2B/2C. (Deferred FFN post update of layer l-1 +) attention mHC mix-split -> (a_pre -> pre_nxt,
        // a_post, a_comb); attention input x uses the LAGGED pre_cur.
        lap(WinStageProfile::PreEager);
        hc_step(h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, lw.attn_norm, stream, state);
        lap(WinStageProfile::HcLaunch);
        mark(2);

        // 2D/2E. Query: wq_a -> q_a_norm -> wq_b (-> forward RoPE, fused into attention);
        // sliding window KV: wkv -> kv_a_norm -> forward RoPE -> MXFP8 -> win_ring[l][p % 128].
        float* kv_out = state ? win_ring_l : win_ring_l + static_cast<size_t>(win_slot) * dh;
        const bool qkv_fused = opts_.fuse_kernels &&
            gpu_gemv_dual_norm(lw.wq_a.type, lw.wq_a.ptr, static_cast<int>(cfg_.q_lora_rank), d_q_r_.as<float>(),
                               static_cast<const float*>(lw.q_a_norm.ptr),
                               lw.wkv.type, lw.wkv.ptr, dh, d_kv_tmp_.as<float>(),
                                static_cast<const float*>(lw.kv_a_norm.ptr), kv_out, freqs, rd, p,
                                d_x_.as<float>(), D, cfg_.rms_norm_eps, d_tickets_.as<unsigned int>(), stream,
                                fast_decode, state);
        if (!qkv_fused) {
            if (state) return false;
            gpu_gemv(lw.wq_a.type, lw.wq_a.ptr, d_x_.as<float>(), d_q_r_.as<float>(),
                      static_cast<int>(cfg_.q_lora_rank), D, 1.0f, false, stream);
            gpu_rmsnorm(d_q_r_.as<float>(), static_cast<const float*>(lw.q_a_norm.ptr),
                         d_q_r_.as<float>(), static_cast<int>(cfg_.q_lora_rank), cfg_.rms_norm_eps, stream);
        }
        project(lw.wq_b, d_q_r_.as<float>(), d_q_.as<float>(), Nh * dh, static_cast<int>(cfg_.q_lora_rank), stream);
        if (!opts_.fuse_kernels)   // fused into the attention kernel otherwise
            gpu_rope_and_quant(d_q_.as<float>(), freqs, Nh, dh, rd, p, /*inverse=*/false, /*quant=*/0, stream);
        if (!qkv_fused) {
            gpu_gemv(lw.wkv.type, lw.wkv.ptr, d_x_.as<float>(), d_kv_tmp_.as<float>(), dh, D, 1.0f, false, stream);
            gpu_rmsnorm(d_kv_tmp_.as<float>(), static_cast<const float*>(lw.kv_a_norm.ptr),
                         kv_out, dh, cfg_.rms_norm_eps, stream);
            gpu_rope_and_quant(kv_out, freqs, 1, dh, rd, p, /*inverse=*/false, /*quant=*/1, stream);
        }
        mark(3);
        return true;
    };

    auto launch_tail = [&](const LayerGpuWeights& lw, const LayerTopology& lt, HcState& h, const float* win_ring_l,
                           const float* freqs, int n_sel, hipStream_t stream, const DecodeState* state) {
        // 2H. Sparse + Window + Sink Attention
        mark(4);
        const uint8_t* ckv_ptr = (lt.kv_src_idx >= 0) ? d_ckv_[lt.kv_src_idx].as<uint8_t>() : nullptr;
        // 2I. Inverse RoPE + MXFP8 rounding -> Grouped wo_a -> wo_b
        if (opts_.fuse_kernels) {
            // q forward RoPE + attention + output inverse RoPE + MXFP8 in one launch
            gpu_sparse_window_attn_rope(d_q_.as<float>(), win_ring_l, win_start, n_win, win_cap,
                                         ckv_ptr, d_topk_idx_.as<int32_t>(), n_sel,
                                        static_cast<const float*>(lw.attn_sinks.ptr),
                                         d_attn_o_.as<float>(), Nh, dh, freqs, rd, p, stream, state);
        } else {
            gpu_sparse_window_attn(d_q_.as<float>(), win_ring_l, win_start, n_win, win_cap,
                                    ckv_ptr, d_topk_idx_.as<int32_t>(), n_sel,
                                   static_cast<const float*>(lw.attn_sinks.ptr),
                                    d_attn_o_.as<float>(), Nh, dh, stream);
            gpu_rope_and_quant(d_attn_o_.as<float>(), freqs, Nh, dh, rd, p, /*inverse=*/true, /*quant=*/1, stream);
        }
        mark(5);
        const int o_groups = static_cast<int>(cfg_.o_groups);
        const int o_rank = static_cast<int>(cfg_.o_lora_rank);
        const int o_cols = (Nh / o_groups) * dh;
        gpu_decode_gemv_grouped(lw.wo_a.type, lw.wo_a.ptr, d_attn_o_.as<float>(), d_oa_.as<float>(),
                                 o_groups, o_rank, o_cols, fast_decode && gfx1201, stream);
        project(lw.wo_b, d_oa_.as<float>(), d_y_.as<float>(), D, o_groups * o_rank, stream);
        mark(6);

        // 2J-2L. Attention mHC post update (h_cur -> h_nxt, swap; pre_cur = a_pre) fused with the
        // FFN mHC mix-split (f_pre -> pre_nxt, f_post, f_comb) and the FFN input (uses a_pre).
        h.pending_post = true;
        lap(WinStageProfile::PreEager);
        hc_step(h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, lw.ffn_norm, stream);
        lap(WinStageProfile::HcLaunch);

        // 2M. MoE Router on GPU -> copy x_ffn + (idx, w) to host
        // Fused: router GEMV + top-k in one launch writing idx/w right behind x -> a single D2H copy.
        int32_t* d_tail_idx = reinterpret_cast<int32_t*>(d_x_.as<float>() + D);
        float* d_tail_w = d_x_.as<float>() + D + kRouteTail / 2;
        return opts_.fuse_kernels && active_k <= kRouteTail / 2 &&
            gpu_gemv_router(lw.gate_inp.type, lw.gate_inp.ptr, d_x_.as<float>(), d_router_logits_.as<float>(),
                            static_cast<int>(cfg_.n_routed_experts), D,
                            static_cast<const float*>(lw.exp_bias.ptr), active_k, cfg_.routed_scaling_factor,
                            d_tail_idx, d_tail_w, d_tickets_.as<unsigned int>() + 1, stream, fast_decode);
    };

    struct CaptureStream {
        hipStream_t stream = nullptr;
        ~CaptureStream() { if (stream) (void)hipStreamDestroy(stream); }
    } capture;
    if (!do_prof_gpu && !pre_router_graph_attempted_ && tier == 0 && first_stage && !opts_.strict_decode &&
        hc_fuse && x_host_dev_ && sync_flag_dev_ && dh == 512 && rd == 64 && pre_router_graph_enabled()) {
        pre_router_graph_attempted_ = true;
        try {
            h_decode_state_.alloc(sizeof(DecodeState), hipHostMallocMapped | hipHostMallocCoherent);
            std::construct_at(h_decode_state_.as<DecodeState>());
            void* dev = nullptr;
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, h_decode_state_.data(), 0));
            d_decode_state_ = static_cast<const DecodeState*>(dev);
            DSV41_HIP_CHECK(hipStreamCreateWithFlags(&capture.stream, hipStreamNonBlocking));
            pre_router_graphs_.resize(static_cast<size_t>(end_layer - first_layer));
            (void)hipGetLastError(); // Check launch errors from this capture attempt.

            // Follow the same h/pre swaps as eager decode. L0 starts without a post, and
            // Engram at L1/L14 flushes the previous post before the attention head.
            HcState captured_hc = hc;
            int n_tail = 0;
            for (int l = first_layer; l < end_layer; ++l) {
                const auto& lt = cfg_.topo[l];
                const auto& lw = layers_[l];
                auto& entry = pre_router_graphs_[l - first_layer];
                const bool tail = lt.owns_kv_src || lt.owns_ix_src;
                entry.part = tail ? PreRouterPart::Tail : PreRouterPart::Full;
                n_tail += tail;
                if (lt.engram_idx >= 0) captured_hc.consume_post();
                if (tail) captured_hc.consume_post();  // The eager head, including L14, consumes any remaining post.

                float* ring = window_ring(l);
                const float* freqs = layer_freqs(lt);
                DSV41_HIP_CHECK(hipStreamBeginCapture(capture.stream, hipStreamCaptureModeThreadLocal));
                const bool head_ok = tail || launch_head(lw, captured_hc, ring, freqs, capture.stream, d_decode_state_);
                const bool router_ok = head_ok &&
                    launch_tail(lw, lt, captured_hc, ring, freqs, 0, capture.stream, d_decode_state_);
                if (router_ok) {
                    gpu_copy_f32_signal(x_host_dev_, d_x_.as<float>(), D + kRouteTail, sync_flag_dev_,
                                         0, capture.stream, d_decode_state_);
                }
                hipGraph_t graph = nullptr;
                hipError_t status = hipStreamEndCapture(capture.stream, &graph);
                if (status == hipSuccess) status = hipGetLastError();
                if (status == hipSuccess) {
                    status = router_ok ? hipGraphInstantiate(&entry.exec, graph, nullptr, nullptr, 0)
                                       : hipErrorNotSupported;
                }
                if (graph) (void)hipGraphDestroy(graph);
                DSV41_HIP_CHECK(status);
                captured_hc.pending_post = true; // The MoE produces the next layer's deferred FFN post.
            }
            pre_router_graph_ready_ = true;
            std::fprintf(stderr, "[Engine] GPU %d: pre-router HIP graphs ready (%d Full, %d Tail)\n",
                         info.device_id, end_layer - first_layer - n_tail, n_tail);
        } catch (const HipError& e) {
            destroy_pre_router_graphs();
            d_decode_state_ = nullptr;
            h_decode_state_.reset();
            (void)hipGetLastError();
            std::fprintf(stderr, "[Engine] GPU %d: pre-router HIP graphs unavailable (%s)\n",
                         info.device_id, e.what());
        }
    }

    const bool use_graphs = pre_router_graph_ready_ && !do_prof_gpu;
    const auto post_options = post_router_options();
    // DSV41_WIN_POST_GRAPH (Windows, default off; always Off elsewhere): build the FFN graphs with DMA offload
    // too and keep the direct y2 read unless DSV41_POST_ROUTER_GRAPH=0. Off keeps the existing policy.
    const bool win_post_graph = win_post_graph_ != WinPostGraph::Off;
    const bool want_ffn_graphs = post_options.ffn || win_post_graph;
    const bool want_y2 = post_options.y2 || (win_post_graph && !post_options.disabled);
    const bool y2_eligible = this == engine_.stages_[0].get() && use_graphs && !opts_.strict_decode &&
                             fast_decode && opts_.fuse_kernels;
    const bool post_eligible = y2_eligible && (!win_offload_dma_ || win_post_graph) &&
                               (off_n_ == 0 || !zc_exp_dev_.empty());
    const bool stage_y2_coherent = y_host_dev_ && stage_y_coherent_mapped_;
    const bool lane_y2_coherent = lane && lane->lane_y_coherent_mapped_;
    const bool use_direct_y2 = y2_eligible && want_y2 && (stage_y2_coherent || lane_y2_coherent);
    if (post_eligible && want_ffn_graphs && !post_router_graph_attempted_ && active_k > 0 &&
        active_k <= kIqMaxBatch) {
        post_router_graph_attempted_ = true;
        try {
            // DSV41_WIN_POST_DMA_GRAPH (Windows DMA offload only): a second job (the off half) behind the first.
            const bool split_graphs = win_post_dma_graph_ && win_offload_dma_ && off_n_ > 0;
            const size_t n_jobs = split_graphs ? 2 : 1;
            h_ffn_job_.alloc(n_jobs * sizeof(IqFfnJob), kCoherentMapped);
            for (size_t j = 0; j < n_jobs; ++j) std::construct_at(h_ffn_job_.as<IqFfnJob>() + j);
            void* dev = nullptr;
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, h_ffn_job_.data(), 0));
            ffn_job_host_dev_ = static_cast<const IqFfnJob*>(dev);
            d_ffn_job_.alloc(n_jobs * sizeof(IqFfnJob));
            auto* job = d_ffn_job_.as<IqFfnJob>();
            if (!capture.stream) DSV41_HIP_CHECK(hipStreamCreateWithFlags(&capture.stream, hipStreamNonBlocking));
            post_router_graphs_.resize(static_cast<size_t>(end_layer - first_layer));
            // DSV41_WIN_POST_GRAPH=bucket: also cap-2 / cap-4 graphs below the full cap (other modes: none).
            const bool bucket_graphs = win_post_graph_ == WinPostGraph::Bucket;
            if (bucket_graphs) post_router_bucket_graphs_.resize(static_cast<size_t>(end_layer - first_layer));
            (void)hipGetLastError();
            int n_ready = 0, n_bucket = 0;
            // One FFN graph with grid.y = cap (the job count is read on the device; extra CTAs exit early).
            const auto capture_ffn = [&](int l, int cap, PostRouterGraph& entry) {
                const auto& le = exp_layout_[l];
                const auto& lw = layers_[l];
                float* rows = d_exp_y_.as<float>();
                DSV41_HIP_CHECK(hipStreamBeginCapture(capture.stream, hipStreamCaptureModeThreadLocal));
                gpu_iq_job_fetch(ffn_job_host_dev_, job, capture.stream);
                launch_shared_swiglu(lw, capture.stream);
                project(lw.sh_down, d_sh_act_.as<float>(), rows, D, FF, capture.stream);
                const bool supported =
                    gpu_gemv_iq_swiglu_job(le.gate_type, job, le.gate_bytes, cap, d_x_.as<float>(),
                        d_exp_act_.as<float>(), FF, D, cfg_.swiglu_limit, gpu_iq_tables_, capture.stream) &&
                    gpu_gemv_iq_down_job(le.down_type, job, le.gate_bytes + le.up_bytes, cap,
                        d_exp_act_.as<float>(), rows, D, FF, gpu_iq_tables_, capture.stream);
                if (supported) gpu_sum_rows_job_f32(d_y_.as<float>(), rows, job, D, capture.stream);

                hipGraph_t graph = nullptr;
                hipError_t status = hipStreamEndCapture(capture.stream, &graph);
                if (status == hipSuccess) status = hipGetLastError();
                if (status == hipSuccess && supported) {
                    status = hipGraphInstantiate(&entry.exec, graph, nullptr, nullptr, 0);
                }
                if (graph) (void)hipGraphDestroy(graph);
                DSV41_HIP_CHECK(status);
                if (supported) entry.cap = cap;
                return supported;
            };
            // DSV41_WIN_POST_DMA_GRAPH: res = job fetch + shared expert (row 0) + the job's non-null experts (resident
            // ones); off = second job fetch + its non-null experts (offloaded ones) + the single sum over count + 1
            // rows. Both jobs carry the full count, so every expert keeps its row of the merged graph.
            if (split_graphs) post_split_graphs_.resize(static_cast<size_t>(end_layer - first_layer));
            int n_split = 0;
            const auto capture_split = [&](int l, PostSplitGraph& entry) {
                const auto& le = exp_layout_[l];
                const auto& lw = layers_[l];
                float* rows = d_exp_y_.as<float>();
                const int cap = active_k;
                for (int part = 0; part < 2; ++part) {
                    IqFfnJob* part_job = job + part;
                    DSV41_HIP_CHECK(hipStreamBeginCapture(capture.stream, hipStreamCaptureModeThreadLocal));
                    gpu_iq_job_fetch(ffn_job_host_dev_ + part, part_job, capture.stream);
                    if (part == 0) {
                        launch_shared_swiglu(lw, capture.stream);
                        project(lw.sh_down, d_sh_act_.as<float>(), rows, D, FF, capture.stream);
                    }
                    const bool supported =
                        gpu_gemv_iq_swiglu_job(le.gate_type, part_job, le.gate_bytes, cap, d_x_.as<float>(),
                            d_exp_act_.as<float>(), FF, D, cfg_.swiglu_limit, gpu_iq_tables_, capture.stream) &&
                        gpu_gemv_iq_down_job(le.down_type, part_job, le.gate_bytes + le.up_bytes, cap,
                            d_exp_act_.as<float>(), rows, D, FF, gpu_iq_tables_, capture.stream);
                    if (supported && part == 1) gpu_sum_rows_job_f32(d_y_.as<float>(), rows, part_job, D, capture.stream);
                    hipGraph_t graph = nullptr;
                    hipError_t status = hipStreamEndCapture(capture.stream, &graph);
                    if (status == hipSuccess) status = hipGetLastError();
                    hipGraphExec_t& exec = part == 0 ? entry.res : entry.off;
                    if (status == hipSuccess && supported) status = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                    if (graph) (void)hipGraphDestroy(graph);
                    DSV41_HIP_CHECK(status);
                    if (!supported) break;
                }
                if (entry.res && entry.off) return true;
                if (entry.res) (void)hipGraphExecDestroy(entry.res);
                if (entry.off) (void)hipGraphExecDestroy(entry.off);
                entry = {};
                return false;
            };
            for (int l = first_layer; l < end_layer; ++l) {
                const auto& le = exp_layout_[l];
                if (le.gate_type != le.up_type) continue;
                if (!capture_ffn(l, active_k, post_router_graphs_[l - first_layer])) continue;
                ++n_ready;
                if (split_graphs && capture_split(l, post_split_graphs_[l - first_layer])) ++n_split;
                if (!bucket_graphs) continue;
                const int cap_full = std::min(active_k, kIqMaxBatch);
                auto& buckets = post_router_bucket_graphs_[l - first_layer];
                for (int b = 0; b < kPostGraphBuckets; ++b) {
                    const int cap = kPostGraphBucketCaps[b];
                    if (cap < cap_full && capture_ffn(l, cap, buckets[static_cast<size_t>(b)])) ++n_bucket;
                }
            }
            post_router_graph_ready_ = n_ready > 0;
            if (post_router_graph_ready_) {
                std::fprintf(stderr, "[Engine] GPU %d: post-router HIP graphs ready (%d/%d layers, y2_direct=%s)\n",
                             info.device_id, n_ready, end_layer - first_layer, use_direct_y2 ? "yes" : "no");
                if (bucket_graphs) {
                    std::fprintf(stderr, "[Engine] GPU %d: post-router bucket graphs: %d (caps 2/4 below %d)\n",
                                 info.device_id, n_bucket, std::min(active_k, kIqMaxBatch));
                }
                if (split_graphs) {
                    std::fprintf(stderr, "[Engine] GPU %d: DSV41_WIN_POST_DMA_GRAPH split res/off graphs: %d layers\n",
                                 info.device_id, n_split);
                }
            } else {
                destroy_post_router_graphs();
            }
        } catch (const HipError& e) {
            destroy_post_router_graphs();
            (void)hipGetLastError();
            std::fprintf(stderr, "[Engine] GPU %d: post-router HIP graphs unavailable (%s)\n",
                         info.device_id, e.what());
        }
    }
    const bool use_post_graphs = post_eligible && want_ffn_graphs && post_router_graph_ready_;

    // DSV41_WIN_PRIMARY_CHAIN / DSV41_WIN_OUTPUT_CHAIN (Windows, default off; both false elsewhere). Needs the
    // direct coherent y2 (h_stage_y_ read in place through y_host_dev_), the coherent router flag and graphs.
    // The STAGE_PROF level 2/3 probes (event / flag behind the post-router work) would cover the gate: off there.
    const bool chain_wanted = (win_primary_chain_ || win_output_chain_) && use_direct_y2 && stage_y2_coherent &&
                              x_host_dev_ && sync_flag_dev_ && !opts_.strict_decode && !prof_probe;
    if (chain_wanted && !win_chain_host_) {
        try {
            win_chain_buf_.alloc(sizeof(WinChainState), kCoherentMapped);
            win_chain_host_ = std::construct_at(win_chain_buf_.as<WinChainState>());
            void* dev = nullptr;
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, win_chain_buf_.data(), 0));
            win_chain_dev_ = static_cast<WinChainState*>(dev);
            win_chain_seq_ = 0;
            int khz = 0;
            (void)hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, info.device_id);
            (void)hipGetLastError();
            // 500 ms: far above any CPU expert pass, far below the 2 s WDDM TDR.
            win_chain_timeout_ticks_ = static_cast<uint64_t>(khz > 0 ? khz : 100000) * 500u;
            std::fprintf(stderr, "[Engine] GPU %d: decode chain gate ready (primary=%d, output=%d, %d kHz wall clock)\n",
                         info.device_id, win_primary_chain_ ? 1 : 0, win_output_chain_ ? 1 : 0, khz);
        } catch (const HipError& e) {
            win_chain_host_ = nullptr;
            win_chain_dev_ = nullptr;
            win_chain_buf_.reset();
            win_primary_chain_ = win_output_chain_ = false;
            (void)hipGetLastError();
            std::fprintf(stderr, "[Engine] GPU %d: decode chain gate unavailable (%s)\n", info.device_id, e.what());
        }
    }
    const bool chain_ready = chain_wanted && win_chain_host_ != nullptr;
    // A gate queued on stream_ is always opened: by the release after the layer's y2 is final, or by this guard on
    // any early return / exception (the GPU then never waits for the timeout).
    struct WinChainGate {
        uint32_t* flag = nullptr;
        uint32_t value = 0;
        void release() noexcept {
            if (!flag) return;
            std::atomic_ref(*flag).store(value, std::memory_order_release);
            flag = nullptr;
        }
        ~WinChainGate() { release(); }
    } chain_gate;
    bool pre_chained_next = false;    // layer l + 1's state is written and its Full graph queued behind the gate
    uint32_t pre_chained_seq = 0;     // its router flag value (sync_seq_ already advanced)
    bool out_chained = false;         // the final post flush + output head are queued behind the gate

    lap(WinStageProfile::EmbedSetup);
    if (chain) chain->begin();
    lap(WinStageProfile::LaneBegin);
    for (int l = first_layer; l < end_layer; ++l) {
        const LayerTopology& lt = cfg_.topo[l];
        const LayerGpuWeights& lw = layers_[l];
        const float* freqs = layer_freqs(lt);
        float* ring = window_ring(l);
        const PreRouterGraph* graph = use_graphs ? &pre_router_graphs_[l - first_layer] : nullptr;
        // DSV41_WIN_PRIMARY_CHAIN: layer l - 1 already wrote this layer's DecodeState, queued its Full graph behind
        // the GPU gate and released the gate (only Full, non-Engram layers; no probes run when chaining).
        const bool pre_chained = pre_chained_next;
        pre_chained_next = false;
        mark(0);
#ifdef _WIN32
        if constexpr (Profile) {
            if (prof_probe3) {
                auto& note = win_probe_note_[static_cast<size_t>(l)];
                note = {};
                // Before this layer's pre-router work is enqueued: has the previous layer's post-router
                // completion flag landed in host memory yet? (before_next_pre counts layers with CPU
                // experts only; the boundary split below uses every previous layer of this stage.)
                if (l > first_layer && prof_prev_pseq_any != 0) {
                    const auto f = std::atomic_ref(win_probe_host_[static_cast<size_t>(l - 1)].seq);
                    const bool prev_post_done_before_pre = f.load(std::memory_order_acquire) >= prof_prev_pseq_any;
                    note.prev_done = prev_post_done_before_pre ? 1 : 0;
                    if (prof_prev_pseq != 0) {
                        wp.flag_before_pre_yes += prev_post_done_before_pre;
                        ++wp.flag_before_pre_n;
                    }
                }
                prof_prev_pseq = 0;
                prof_prev_pseq_any = 0;
                // Start of layer l on stream_, ahead of Engram, the Tail eager head and the pre-router graph.
                gpu_win_probe_ts(&win_probe_dev_[static_cast<size_t>(l)].t_layer_begin, stream_);
                note.layer_begin = true;
            }
        }
#endif

        // 2A. Engram (layers 1 and 14, BEFORE attention mHC)
        if (lt.engram_idx >= 0) {
            flush_post(hc, stream_);
            lap(WinStageProfile::HcLaunch);
            double te0 = now_sec();
            const int ei = lt.engram_idx;
            const size_t eg_in = static_cast<size_t>(cfg_.engram.cols_per_layer()) * cfg_.engram.head_dim;
            if (ei < eg_jobs) {
                if (!engine_.engram_wait(ei, err)) return false;
            } else {
                // Not queued (back stage of a layer split, or no worker): look up inline once the worker is idle.
                engine_.engram_drain();
                if (!engine_.lookup_engram_rows(ei, static_cast<size_t>(p), h_stage_eg_[ei].as<float>(), err)) {
                    return false;
                }
            }
            prof.engram_io_ms += (now_sec() - te0) * 1000.0;
            lap(WinStageProfile::EgIo);

            DSV41_HIP_CHECK(hipMemcpyAsync(d_eg_in_.data(), h_stage_eg_[ei].data(),
                                           eg_in * sizeof(float), hipMemcpyHostToDevice, stream_));
            project(lw.engram_kv, d_eg_in_.as<float>(), d_eg_kv_.as<float>(),
                    (H + 1) * D, static_cast<int>(eg_in), stream_);
            gpu_engram_gate_add(hc.h_cur, d_eg_kv_.as<float>(), static_cast<const float*>(lw.engram_gate.ptr),
                                H, D, cfg_.rms_norm_eps, stream_);
            lap(WinStageProfile::EgEnqueue);
        }
        mark(1);

        if (!graph || graph->part == PreRouterPart::Tail) {
            launch_head(lw, hc, ring, freqs, stream_, nullptr);
            compress_and_select(l, p, {d_x_.as<float>(), d_q_r_.as<float>(), d_topk_idx_.as<int32_t>(),
                                        d_cand_blocks_.as<int32_t>(), cur_n_sel, cur_n_cand_, nullptr, nullptr,
                                        opts_.prefill_gpu_topk}, {});
        } else if (lt.compress_ratio == 0) {
            cur_n_sel = 0; // The local-only layers have no indexer work.
        }

        const bool router_fused = graph || launch_tail(lw, lt, hc, ring, freqs, cur_n_sel, stream_, nullptr);
        lap(WinStageProfile::PreEager);
        if constexpr (Profile) {
            if (!graph) ++wp.eager;
            else if (graph->part == PreRouterPart::Full) ++wp.full_graph;
            else ++wp.tail_graph;
        }
        bool waited_flag = false;
        if (router_fused && x_host_dev_ && sync_flag_dev_ && !do_prof_gpu) {
            const uint32_t seq = pre_chained ? pre_chained_seq : ++sync_seq_;
            if (pre_chained) {
                // Already queued on stream_ and flushed to WDDM with layer l - 1's post-router work.
            } else if (graph) {
                *h_decode_state_.as<DecodeState>() = {p, win_slot, win_start, n_win, cur_n_sel,
                                                     hc.y2_src != nullptr, seq, hc.y2_src};
                std::atomic_thread_fence(std::memory_order_release);
#ifdef _WIN32
                if constexpr (Profile) {
                    // Level 3: GPU timestamps around the pre-router graph (same caller thread and stream_).
                    if (prof_probe3) gpu_win_probe_ts(&win_probe_dev_[static_cast<size_t>(l)].t_pre_begin, stream_);
                }
#endif
                DSV41_HIP_CHECK(hipGraphLaunch(graph->exec, stream_));
#ifdef _WIN32
                if constexpr (Profile) {
                    if (prof_probe3) {
                        gpu_win_probe_ts(&win_probe_dev_[static_cast<size_t>(l)].t_pre_end, stream_);
                        win_probe_note_[static_cast<size_t>(l)].pre = static_cast<int8_t>(
                            l == 0 ? WinStageProfile::GpuPreL0
                                   : graph->part == PreRouterPart::Full ? WinStageProfile::GpuPreFull
                                                                        : WinStageProfile::GpuPreTail);
                    }
                }
#endif
            } else {
                gpu_copy_f32_signal(x_host_dev_, d_x_.as<float>(), D + kRouteTail, sync_flag_dev_, seq, stream_);
            }
            if constexpr (Profile) {
                wp.lap(WinStageProfile::PreLaunch);
                if (!pre_chained) wait_host_flag_query();
                wp.lap(WinStageProfile::PreQuery);
                wait_host_flag_spin(seq);
                const double w = wp.lap(WinStageProfile::WaitFlag);
                if (prof_prev_part < 0) {
                    wp.wait_first_ms += w;
                    ++wp.wait_first_n;
                } else {
                    wp.wait_part_ms[prof_prev_part] += w;
                    ++wp.wait_part_n[prof_prev_part];
                    wp.wait_off_ms[prof_prev_off ? 0 : 1] += w;
                    ++wp.wait_off_n[prof_prev_off ? 0 : 1];
                    wp.wait_cpu_ms[prof_prev_cpu ? 0 : 1] += w;
                    ++wp.wait_cpu_n[prof_prev_cpu ? 0 : 1];
                }
#ifdef _WIN32
                if (prof_probe3) {
                    const int8_t prev_done = win_probe_note_[static_cast<size_t>(l)].prev_done;
                    if (prev_done == 1) {
                        wp.wait_flag_prev_done_us += w * 1000.0;
                        ++wp.wait_flag_prev_done_n;
                    } else if (prev_done == 0) {
                        wp.wait_flag_prev_notdone_us += w * 1000.0;
                        ++wp.wait_flag_prev_notdone_n;
                    }
                }
#endif
            } else if (pre_chained) {
                wait_host_flag_spin(seq);
            } else {
                wait_host_flag(seq);
            }
            if (pre_chained) {
                // The gate ran out of time (500 ms) and let the graph read an unfinished y2: fail the token.
                const auto timed_out = std::atomic_ref(win_chain_host_->timed_out);
                if (timed_out.load(std::memory_order_acquire) != 0) {
                    timed_out.store(0, std::memory_order_relaxed);
                    if (err) *err = "Primary GPU pre-router chain timed out";
                    return false;
                }
            }
            if (graph) {
                hc.consume_post();      // Full's attention head consumes any deferred FFN post.
                hc.pending_post = true; // Both graph parts consume the attention post in hc_ffn.
                hc.consume_post();
            }
            waited_flag = true;
        } else if (router_fused && x_host_dev_) {
            gpu_copy_f32(x_host_dev_, d_x_.as<float>(), D + kRouteTail, stream_);
        } else if (router_fused) {
            DSV41_HIP_CHECK(hipMemcpyAsync(h_stage_x_.data(), d_x_.data(),
                                           static_cast<size_t>(D + kRouteTail) * sizeof(float),
                                           hipMemcpyDeviceToHost, stream_));
        } else {
            gpu_gemv(lw.gate_inp.type, lw.gate_inp.ptr, d_x_.as<float>(), d_router_logits_.as<float>(),
                     static_cast<int>(cfg_.n_routed_experts), D, 1.0f, false, stream_);
            gpu_moe_router(d_router_logits_.as<float>(), static_cast<const float*>(lw.exp_bias.ptr),
                           static_cast<int>(cfg_.n_routed_experts), active_k,
                           cfg_.routed_scaling_factor,
                           d_router_idx_.as<int32_t>(), d_router_w_.as<float>(), stream_);

            DSV41_HIP_CHECK(hipMemcpyAsync(h_stage_x_.data(), d_x_.data(),
                                           static_cast<size_t>(D) * sizeof(float), hipMemcpyDeviceToHost, stream_));
            DSV41_HIP_CHECK(hipMemcpyAsync(h_stage_ridx_.data(), d_router_idx_.data(),
                                           static_cast<size_t>(active_k) * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
            DSV41_HIP_CHECK(hipMemcpyAsync(h_stage_rw_.data(), d_router_w_.data(),
                                           static_cast<size_t>(active_k) * sizeof(float), hipMemcpyDeviceToHost, stream_));
        }
        mark(7);
        if (!waited_flag) spin_sync_stream();
        if (do_prof_gpu) {
            accum_e(0, 0, 1); accum_e(1, 1, 2); accum_e(2, 2, 3);
            accum_e(3, 3, 4); accum_e(4, 4, 5); accum_e(5, 5, 6); accum_e(6, 6, 7);
        }
        if constexpr (Profile) {
            if (!waited_flag) wp.lap(WinStageProfile::FallbackSync);
        }

        // Partition routed experts into GPU 0 VRAM hits, expert lane (GPU 1) hits, and CPU evaluations.
        if (lane && lane->lane_upload_done_) lane_stats->vram_swaps += lane->lane_publish_upload();
        const int32_t* all_idx = router_fused ? reinterpret_cast<const int32_t*>(h_stage_x_.as<float>() + D)
                                              : h_stage_ridx_.as<int32_t>();
        if (engine_.route_trace_) std::fwrite(all_idx, sizeof(int32_t), static_cast<size_t>(active_k), engine_.route_trace_);
        if (!engine_.dyn_score_.empty()) engine_.dyn_note_use(l, all_idx, active_k);
        const float*   all_w   = router_fused ? h_stage_x_.as<float>() + D + kRouteTail / 2
                                              : h_stage_rw_.as<float>();
        const size_t row = static_cast<size_t>(l) * cfg_.n_routed_experts;
        // Prefetch slots holding routed experts that no GPU caches (pre-gating prefetch).
        int pf_s[16];
        for (int r = 0; r < active_k; ++r) {
            const size_t gi = row + static_cast<size_t>(all_idx[r]);
            pf_s[r] = pf_groups_ && !vram_exp_ptr_[gi] && !(lane && lane->vram_exp_ptr_[gi]) ? pf_find(l, all_idx[r]) : -1;
            if (pf_s[r] >= 0) {
                // Use a slot only once its copy is done: GPU 0 never waits for a prefetch.
                const hipError_t st = hipEventQuery(pf_slots_[static_cast<size_t>(pf_s[r])].done);
                if (st == hipErrorNotReady) { pf_s[r] = -1; ++prof.pf_late; }
                else DSV41_HIP_CHECK(st);
            }
        }
        // Optional tail skip: drop low-weight CPU experts. Promotion requests keep the full routing.
        bool skip[16] = {};
        float skip_w[16];
        int n_skip = 0;
        if (opts_.tail_skip.enabled()) {
            bool on_cpu[16];
            for (int r = 0; r < active_k; ++r) {
                const size_t gi = row + static_cast<size_t>(all_idx[r]);
                on_cpu[r] = !vram_exp_ptr_[gi] && !(lane && lane->vram_exp_ptr_[gi]) && pf_s[r] < 0;
                skip_w[r] = all_w[r];
            }
            n_skip = apply_tail_skip(opts_.tail_skip.for_layer(l), skip_w, on_cpu, active_k, skip);
            if (n_skip) all_w = skip_w;
        }
        int32_t cpu_idx[16];
        float   cpu_w[16];
        int cpu_r[16];
        int n_cpu = 0;
        int32_t req_idx[16];
        int n_req = 0;
        int gpu_r[16];
        const uint8_t* gpu_ptr[16];
        int n_gpu = 0;
        int n_pf = 0;
        int32_t lane_idx[16];
        float   lane_w[16];
        int n_lane = 0;
        for (int r = 0; r < active_k; ++r) {
            const size_t gi = row + static_cast<size_t>(all_idx[r]);
            if (vram_exp_ptr_[gi]) {
                gpu_ptr[n_gpu] = vram_exp_ptr_[gi];
                gpu_r[n_gpu++] = r;
            } else if (lane && lane->vram_exp_ptr_[gi]) {
                lane_idx[n_lane] = all_idx[r];
                lane_w[n_lane++] = all_w[r];
            } else if (pf_s[r] >= 0) {
                gpu_ptr[n_gpu] = pf_slot_ptr_[static_cast<size_t>(pf_s[r])];
                gpu_r[n_gpu++] = r;
                ++n_pf;
                req_idx[n_req++] = all_idx[r];   // still a promotion candidate
            } else {
                req_idx[n_req++] = all_idx[r];
                if (skip[r]) continue;
                cpu_r[n_cpu] = r;
                cpu_idx[n_cpu] = all_idx[r];
                cpu_w[n_cpu++] = all_w[r];
            }
        }
        int off_r[16];
        int n_off = 0;
        // CPU-miss offload: half of this layer's CPU experts (rounded down, at most offload_now, leaving
        // offload_keep) are copied by DMA from the registered mapping to GPU 0 slots during the CPU window
        // and run there after GPU 0's VRAM experts. Copies start right away: gating them behind GPU 0's
        // kernels starts them too late. One expert per layer stays whole on the CPU (an FF split of it
        // and keeping none were both slower).
        int32_t off_id[16];
        const uint8_t* off_zc_ptr[16] = {};
        const uint8_t* off_host_ptr[16] = {};
        const bool zc_offload = !zc_exp_dev_.empty();
        if (off_n_ > 0 && n_cpu > opts_.offload_keep) {
            if (zc_offload) {
                const int min_keep = std::max(opts_.offload_keep, win_offload_keep_);
                int target = 0;
                switch (win_offload_rule_) {
                case WinOffloadRule::Linux:
                    target = (n_gpu <= 1) ? ((n_cpu + 1) / 2) : (n_cpu / 2);
                    break;
                case WinOffloadRule::Balanced:
                case WinOffloadRule::BalancedGpu:
                    // n_cpu == 5 offloads one expert (the Win rule's two overflow the GPU window).
                    if (n_cpu > min_keep && off_n_ > 0) {
                        target = std::min({(n_cpu <= 3) ? 0 : ((n_cpu <= 5) ? 1 : 2), off_n_,
                                           std::max(0, n_cpu - min_keep)});
                    }
                    // n_gpu counts GPU 0's VRAM + prefetched experts only (lane experts excluded).
                    if (win_offload_rule_ == WinOffloadRule::BalancedGpu && n_cpu == 4 && n_gpu >= 2) target = 0;
                    break;
                default:
                    target = (n_cpu <= min_keep) ? 0 : ((n_cpu <= 4) ? 1 : std::min(2, n_cpu - min_keep));
                    break;
                }
                const int want = std::min({off_n_, std::max(0, n_cpu - min_keep), target});
                int keep_n = 0;
                for (int j = 0; j < n_cpu; ++j) {
                    const size_t gi = row + static_cast<size_t>(cpu_idx[j]);
                    const uint8_t* dp = zc_exp_dev_[gi];
                    const uint8_t* hp = zc_exp_host_[gi];
                    if (n_off < want && dp && hp) {
                        off_r[n_off] = cpu_r[j];
                        off_id[n_off] = cpu_idx[j];
                        off_zc_ptr[n_off] = dp;
                        off_host_ptr[n_off] = hp;
                        ++n_off;
                    } else {
                        cpu_r[keep_n] = cpu_r[j];
                        cpu_idx[keep_n] = cpu_idx[j];
                        cpu_w[keep_n] = cpu_w[j];
                        ++keep_n;
                    }
                }
                n_cpu = keep_n;
                prof.off_experts += n_off;
            } else {
                // Round up when GPU 0 has <= 1 resident expert (light GPU FFN window), otherwise round down.
                // Offload the highest-weight misses first so FP32 GPU execution and D2D promotion cover them.
                const int target = (n_gpu <= 1) ? ((n_cpu + 1) / 2) : (n_cpu / 2);
                n_off = std::min({off_n_, n_cpu - opts_.offload_keep, target});
                for (int j = 0; j < n_off; ++j) {
                    off_r[j] = cpu_r[j];
                    off_id[j] = cpu_idx[j];
                }
                for (int j = n_off; j < n_cpu; ++j) {
                    cpu_r[j - n_off] = cpu_r[j];
                    cpu_idx[j - n_off] = cpu_idx[j];
                    cpu_w[j - n_off] = cpu_w[j];
                }
                n_cpu -= n_off;
                prof.off_experts += n_off;
            }
        }
        // DSV41_WIN_POST_DMA_OVERLAP (Windows, default 0): merge-mode DMA offload layers copy on pf_stream_ (as
        // the dual modes do) and run eagerly, so the shared expert (mode 1) and the VRAM experts (mode 2) overlap
        // the H2D. d_off_slots_ reuse: the next layer's copies are issued after its router sync, which follows
        // every reader of the slots (expert kernels, D2D promotions) on stream_.
        const bool dma_overlap = n_off > 0 && zc_offload && win_offload_dma_ && win_post_dma_overlap_ > 0 &&
                                 win_dma_merge();
        // DSV41_WIN_POST_DMA_GRAPH (Windows, default off): merge-mode DMA offload layers with resident GPU experts run
        // the res graph (shared + resident experts) while the Tier-2 H2D runs on pf_stream_, then wait for its event
        // and run the off graph (offloaded experts + the single sum). Same rows and sum as the merged graph.
        const PostSplitGraph* post_split = nullptr;
        if (win_post_dma_graph_ && n_off > 0 && n_gpu > 0 && zc_offload && win_offload_dma_ && win_dma_merge() &&
            use_post_graphs && waited_flag && opts_.fuse_kernels && n_gpu + n_off <= std::min(active_k, kIqMaxBatch) &&
            static_cast<size_t>(l - first_layer) < post_split_graphs_.size() &&
            exp_layout_[l].gate_type == exp_layout_[l].up_type) {
            const auto& split = post_split_graphs_[l - first_layer];
            if (split.res && split.off) post_split = &split;
        }
        auto issue_offload = [&] {
            if (zc_offload && win_offload_dma_) {
                const auto& le_off = exp_layout_[l];
                const size_t exp_bytes = le_off.gate_bytes + le_off.up_bytes + le_off.down_bytes;
                // same / same_merge: the copies go on stream_ itself, ahead of this layer's expert kernels;
                // stream order covers their readers, so no event, wait, or pf_stream_ flush.
                const bool same = win_dma_same_stream() && !dma_overlap && !post_split;
                const hipStream_t copy_stream = same ? stream_ : pf_stream_;
                for (int j = 0; j < n_off; ++j) {
                    uint8_t* dst = d_off_slots_.as<uint8_t>() + static_cast<size_t>(j) * off_slot_bytes_;
                    DSV41_HIP_CHECK(hipMemcpyAsync(dst, off_host_ptr[j], exp_bytes, hipMemcpyHostToDevice, copy_stream));
                }
                if (same) return;
                DSV41_HIP_CHECK(hipEventRecord(off_gu_done_[0], pf_stream_));
                if (win_dma_queue_ != WinDmaQueue::DualNoPfQuery) {
                    const hipError_t pf_q = hipStreamQuery(pf_stream_);
                    if (pf_q != hipSuccess && pf_q != hipErrorNotReady) DSV41_HIP_CHECK(pf_q);
                }
                return;
            }
            for (int j = 0; j < n_off; ++j) {
                const uint8_t* src[3];
                size_t nb[3];
                if (!engine_.cpu_experts_->expert_host_ptrs(static_cast<uint32_t>(l), static_cast<uint32_t>(off_id[j]), src, nb)) {
                    std::fprintf(stderr, "[Engine] offload: no host pointer for layer %d expert %d\n", l, off_id[j]);
                    std::abort();
                }
                uint8_t* dst = d_off_slots_.as<uint8_t>() + static_cast<size_t>(j) * off_slot_bytes_;
                // Pipeline gate+up and down copies per expert so GPU 0 runs SwiGLU while down copies
                // and overlaps expert j's compute with expert j+1's PCIe H2D transfer.
                DSV41_HIP_CHECK(hipMemcpyAsync(dst, src[0], nb[0], hipMemcpyHostToDevice, pf_stream_));
                DSV41_HIP_CHECK(hipMemcpyAsync(dst + nb[0], src[1], nb[1], hipMemcpyHostToDevice, pf_stream_));
                DSV41_HIP_CHECK(hipEventRecord(off_gu_done_[j], pf_stream_));
                DSV41_HIP_CHECK(hipMemcpyAsync(dst + nb[0] + nb[1], src[2], nb[2], hipMemcpyHostToDevice, pf_stream_));
                DSV41_HIP_CHECK(hipEventRecord(off_dn_done_[j], pf_stream_));
            }
        };
        lap(WinStageProfile::RouteHost);
#ifdef _WIN32
        if constexpr (Profile) {
            // Level 3: post-router GPU work starts here on stream_ (ahead of same-stream DMA H2D and the
            // shared expert); the host cost of this launch is charged to dma_enq.
            if (prof_probe3) {
                gpu_win_probe_ts(&win_probe_dev_[static_cast<size_t>(l)].t_post_begin, stream_);
                auto& note = win_probe_note_[static_cast<size_t>(l)];
                note.post = true;
                note.had_off = n_off > 0;
            }
        }
#endif
        if (n_off > 0 && (!zc_offload || win_offload_dma_)) issue_offload();
        lap(WinStageProfile::DmaEnq);
        stats.vram_exp_hits += n_gpu - n_pf;
        stats.cpu_exp_evals += n_cpu + n_off;
        prof.tail_skipped += n_skip;
        prof.pf_hits += n_pf;
        if (engine_.pregate_trace_) write_pregate_record(l, all_idx, active_k, skip, lane);
        lap(WinStageProfile::RouteHost);

        // 2N. Expert lane first (its x copy, kernels and y copy run while GPU 0 and the CPU work),
        // then GPU Shared Expert + GPU 0 VRAM experts (async), then CPU experts.
        const bool chained = chain && chain->active();
        if (chained) lane->lane_submit(static_cast<unsigned>(l), lane_idx, lane_w, n_lane);
        if (n_lane > 0) {
            if (!chained) lane->lane_launch(static_cast<uint32_t>(l), lane_idx, lane_w, n_lane);
            lane_stats->vram_exp_hits += n_lane;
            ++prof.lane_layers;
        }
        // One upload piece per layer, behind this layer's lane work: while a whole expert uploads
        // over a second GPU's chipset x4 link, the lane's 20 KB x/y transfers stall for hundreds of us.
        if (lane && lane->dyn_ && (!chained || n_lane == 0)) lane_stats->vram_swaps += lane->lane_pump(chained);
        lap(WinStageProfile::LaneSubmit);
        const auto& le = exp_layout_[l];
        // In Windows batched zero-copy mode, merge offloaded zero-copy experts with VRAM experts so
        // they launch together in one batched SwiGLU/down pass (overlapping VRAM + PCIe across CUs).
        int n_launch = n_gpu;
        const bool zc_merged = (n_off > 0 && zc_offload && !win_offload_dma_);
        if (zc_merged) {
            for (int j = 0; j < n_off; ++j) {
                gpu_ptr[n_launch] = off_zc_ptr[j];
                gpu_r[n_launch++] = off_r[j];
            }
        }
        // Windows DMA offload (DSV41_WIN_DMA_QUEUE). dma_wait: the copies run on pf_stream_ and stream_
        // waits for off_gu_done_[0] before reading the slots. Merge modes add the DMA slots to the VRAM
        // batch (same pattern as zc_merged) when the whole set fits one batched launch: shared expert,
        // [wait], one SwiGLU/down/sum pass, then the D2D promotions below. Otherwise separate launches.
        const bool dma_offload = n_off > 0 && zc_offload && win_offload_dma_;
        const bool dma_wait = dma_offload && (!win_dma_same_stream() || dma_overlap || post_split);
        const bool dma_merged = dma_offload && win_dma_merge() && n_gpu + n_off >= 2 &&
                                n_gpu + n_off <= kIqMaxBatch && opts_.fuse_kernels && le.gate_type == le.up_type;
        if (dma_merged) {
            for (int j = 0; j < n_off; ++j) {
                gpu_ptr[n_launch] = d_off_slots_.as<uint8_t>() + static_cast<size_t>(j) * off_slot_bytes_;
                gpu_r[n_launch++] = off_r[j];
            }
        }
        const PostRouterGraph* post_graph =
            use_post_graphs && waited_flag ? &post_router_graphs_[l - first_layer] : nullptr;
        if (post_graph && win_post_graph_ == WinPostGraph::Bucket && n_launch >= 2 &&
            static_cast<size_t>(l - first_layer) < post_router_bucket_graphs_.size()) {
            // Smallest captured cap that holds n_launch (2 -> cap 2, 3..4 -> cap 4, else the full graph).
            for (const auto& bucket : post_router_bucket_graphs_[l - first_layer]) {
                if (bucket.exec && n_launch <= bucket.cap) {
                    post_graph = &bucket;
                    break;
                }
            }
        }
        bool take_post_graph = post_graph && post_graph->exec && n_launch <= post_graph->cap;
        if (win_post_graph) {
            // DSV41_WIN_POST_GRAPH: only layers with 2+ GPU experts (sparse layers stay on the cheaper eager
            // path). no_off: no offloaded experts on the layer. merged / bucket: also same-stream merged DMA
            // layers, whose H2D copies into d_off_slots_ are already queued on stream_ ahead of this launch and
            // whose slot pointers are in gpu_ptr (dma_merged above). Their D2D promotions still run below; the
            // DMA kernel block skips them since dma_merged marks them as done (no second run).
            const bool merged_dma = win_post_graph_merged_dma() && dma_offload && dma_merged &&
                                    win_dma_same_stream();
            // DSV41_WIN_ZC_GRAPH (Windows, default off): batched zero-copy layers too; their Tier-2 mapped device
            // pointers are in gpu_ptr (zc_merged above), read by the job kernels like the eager batch reads them.
            take_post_graph = take_post_graph && n_launch >= 2 &&
                              (n_off == 0 || merged_dma || (win_zc_graph_ && zc_merged));
        }
        // DSV41_WIN_POST_DMA_OVERLAP: the graph cannot wait between the shared and the routed experts.
        if (dma_overlap) take_post_graph = false;
        if (post_split && dma_merged && n_launch == n_gpu + n_off) {
            // Both jobs: count = n_launch, the other half's entries null (skipped by the job kernels), so expert j
            // writes act slot j and row j + 1 exactly as in the merged graph. The router flag orders these writes
            // after the preceding layer's job fetches.
            auto* jobs = h_ffn_job_.as<IqFfnJob>();
            IqFfnJob& res_job = jobs[0];
            IqFfnJob& off_job = jobs[1];
            for (int j = 0; j < n_launch; ++j) {
                const bool resident = j < n_gpu;
                const float w = all_w[gpu_r[j]];
                res_job.expert[j] = resident ? gpu_ptr[j] : nullptr;
                res_job.weight[j] = resident ? w : 0.0f;
                off_job.expert[j] = resident ? nullptr : gpu_ptr[j];
                off_job.weight[j] = resident ? 0.0f : w;
            }
            res_job.count = n_launch;
            off_job.count = n_launch;
            std::atomic_thread_fence(std::memory_order_release);
            // WDDM: both launches on the decode caller thread and stages_[0]->stream_.
            DSV41_HIP_CHECK(hipGraphLaunch(post_split->res, stream_));
#ifdef _WIN32
            win_kick_stream(stream_);
#endif
            DSV41_HIP_CHECK(hipStreamWaitEvent(stream_, off_gu_done_[0], 0));
            DSV41_HIP_CHECK(hipGraphLaunch(post_split->off, stream_));
            if constexpr (Profile) ++wp.post_graph;
        } else if (take_post_graph) {
            // The router flag orders this write after the preceding layer's job fetch.
            auto& job = *h_ffn_job_.as<IqFfnJob>();
            for (int j = 0; j < n_launch; ++j) {
                job.expert[j] = gpu_ptr[j];
                job.weight[j] = all_w[gpu_r[j]];
            }
            job.count = n_launch;
            std::atomic_thread_fence(std::memory_order_release);
            // Dual-queue DMA copies: the graph reads the slots only after the copy event (the WIN_POST_GRAPH
            // merged path takes same-stream layers only, where stream order already covers them).
            if (dma_merged && dma_wait) DSV41_HIP_CHECK(hipStreamWaitEvent(stream_, off_gu_done_[0], 0));
            // WDDM: launch on the decode caller thread and stages_[0]->stream_.
            DSV41_HIP_CHECK(hipGraphLaunch(post_graph->exec, stream_));
            if constexpr (Profile) ++wp.post_graph;
        } else {
            launch_shared_swiglu(lw, stream_);
            // Two or more experts: three launches for all of them. Row 0 holds the shared output.
            bool batched = false;
            if (n_launch >= 2 && n_launch <= kIqMaxBatch && opts_.fuse_kernels && le.gate_type == le.up_type) {
                const void* w_gate[kIqMaxBatch];
                const void* w_up[kIqMaxBatch];
                const void* w_down[kIqMaxBatch];
                float w_exp[kIqMaxBatch];
                for (int j = 0; j < n_launch; ++j) {
                    const uint8_t* ep = gpu_ptr[j];
                    w_gate[j] = ep;
                    w_up[j] = ep + le.gate_bytes;
                    w_down[j] = ep + le.gate_bytes + le.up_bytes;
                    w_exp[j] = all_w[gpu_r[j]];
                }
                float* rows = d_exp_y_.as<float>();
                project(lw.sh_down, d_sh_act_.as<float>(), rows, D, FF, stream_);
                // DSV41_WIN_POST_DMA_OVERLAP=2: the VRAM experts (gpu_ptr[0, n_gpu)) run before the wait, the DMA
                // experts (gpu_ptr[n_gpu, n_launch)) after it, each into the same act / row slots as the single
                // batch (per-expert kernels), so the sum below is unchanged.
                const bool overlap_split = dma_overlap && dma_merged && win_post_dma_overlap_ == 2 && n_gpu > 0 &&
                                           n_launch == n_gpu + n_off;
                if (overlap_split) {
                    float* act = d_exp_act_.as<float>();
                    const size_t act_off = static_cast<size_t>(n_gpu) * FF;
                    bool ok = gpu_gemv_iq_swiglu_batch(le.gate_type, w_gate, w_up, n_gpu, d_x_.as<float>(), act, FF, D,
                                                       cfg_.swiglu_limit, gpu_iq_tables_, stream_) &&
                              gpu_gemv_iq_batch(le.down_type, w_down, w_exp, n_gpu, act, rows + D, D, FF,
                                                gpu_iq_tables_, stream_);
                    DSV41_HIP_CHECK(hipStreamWaitEvent(stream_, off_gu_done_[0], 0));
                    ok = ok &&
                         gpu_gemv_iq_swiglu_batch(le.gate_type, w_gate + n_gpu, w_up + n_gpu, n_off, d_x_.as<float>(),
                                                  act + act_off, FF, D, cfg_.swiglu_limit, gpu_iq_tables_, stream_) &&
                         gpu_gemv_iq_batch(le.down_type, w_down + n_gpu, w_exp + n_gpu, n_off, act + act_off,
                                           rows + static_cast<size_t>(1 + n_gpu) * D, D, FF, gpu_iq_tables_, stream_);
                    batched = ok;
                } else {
                    // dma_merged always takes this branch (same conditions); the shared expert above runs
                    // before the wait, every reader of the DMA slots (batch or per-expert fallback) after it.
                    if (dma_merged && dma_wait) DSV41_HIP_CHECK(hipStreamWaitEvent(stream_, off_gu_done_[0], 0));
                    batched = gpu_gemv_iq_swiglu_batch(le.gate_type, w_gate, w_up, n_launch, d_x_.as<float>(),
                                                       d_exp_act_.as<float>(), FF, D, cfg_.swiglu_limit,
                                                       gpu_iq_tables_, stream_) &&
                              gpu_gemv_iq_batch(le.down_type, w_down, w_exp, n_launch, d_exp_act_.as<float>(), rows + D,
                                                D, FF, gpu_iq_tables_, stream_);
                }
                if (batched) gpu_sum_rows_f32(d_y_.as<float>(), rows, n_launch + 1, D, stream_);
                else DSV41_HIP_CHECK(hipMemcpyAsync(d_y_.data(), rows, static_cast<size_t>(D) * sizeof(float),
                                                    hipMemcpyDeviceToDevice, stream_));
            } else {
                project(lw.sh_down, d_sh_act_.as<float>(), d_y_.as<float>(), D, FF, stream_);
            }
            for (int j = 0; j < n_launch && !batched; ++j) {
                const int r = gpu_r[j];
                const uint8_t* ep = gpu_ptr[j];
                if (!(opts_.fuse_kernels && le.gate_type == le.up_type &&
                      gpu_gemv_iq_swiglu(le.gate_type, ep, ep + le.gate_bytes, d_x_.as<float>(),
                                         d_sh_act_.as<float>(), FF, D, cfg_.swiglu_limit, gpu_iq_tables_,
                                         stream_))) {
                    gpu_gemv_iq(le.gate_type, ep, d_x_.as<float>(), d_sh_g_.as<float>(),
                                FF, D, 1.0f, false, gpu_iq_tables_, stream_);
                    gpu_gemv_iq(le.up_type, ep + le.gate_bytes, d_x_.as<float>(), d_sh_u_.as<float>(),
                                FF, D, 1.0f, false, gpu_iq_tables_, stream_);
                    gpu_clamped_swiglu(d_sh_g_.as<float>(), d_sh_u_.as<float>(), d_sh_act_.as<float>(),
                                       FF, cfg_.swiglu_limit, stream_);
                }
                gpu_gemv_iq(le.down_type, ep + le.gate_bytes + le.up_bytes,
                            d_sh_act_.as<float>(), d_y_.as<float>(),
                            D, FF, all_w[r], /*accumulate=*/true, gpu_iq_tables_, stream_);
            }
        }

        if (dma_offload) {
            if constexpr (Profile) ++(dma_merged ? wp.dma_merged : wp.dma_separate);
            if (dma_wait && !dma_merged) DSV41_HIP_CHECK(hipStreamWaitEvent(stream_, off_gu_done_[0], 0));
            // Merged: the DMA experts already ran in the VRAM batch or in the post-router graph (both
            // above); only the D2D promotions below remain.
            bool off_batched = dma_merged;
            if (!off_batched && n_off >= 2 && n_off <= kIqMaxBatch && opts_.fuse_kernels && le.gate_type == le.up_type) {
                const void* w_gate[kIqMaxBatch];
                const void* w_up[kIqMaxBatch];
                const void* w_down[kIqMaxBatch];
                float w_exp[kIqMaxBatch];
                for (int j = 0; j < n_off; ++j) {
                    const uint8_t* ep = d_off_slots_.as<uint8_t>() + static_cast<size_t>(j) * off_slot_bytes_;
                    w_gate[j] = ep;
                    w_up[j] = ep + le.gate_bytes;
                    w_down[j] = ep + le.gate_bytes + le.up_bytes;
                    w_exp[j] = all_w[off_r[j]];
                }
                float* rows = d_exp_y_.as<float>();
                off_batched = gpu_gemv_iq_swiglu_batch(le.gate_type, w_gate, w_up, n_off, d_x_.as<float>(),
                                                       d_exp_act_.as<float>(), FF, D, cfg_.swiglu_limit,
                                                       gpu_iq_tables_, stream_) &&
                              gpu_gemv_iq_batch(le.down_type, w_down, w_exp, n_off, d_exp_act_.as<float>(),
                                                rows, D, FF, gpu_iq_tables_, stream_);
                if (off_batched) {
                    float* sum_row = rows + static_cast<size_t>(n_off) * D;
                    gpu_sum_rows_f32(sum_row, rows, n_off, D, stream_);
                    gpu_vec_add(d_y_.as<float>(), sum_row, D, stream_);
                }
            }
            for (int j = 0; j < n_off && !off_batched; ++j) {
                const uint8_t* ep = d_off_slots_.as<uint8_t>() + static_cast<size_t>(j) * off_slot_bytes_;
                if (!(opts_.fuse_kernels && le.gate_type == le.up_type &&
                      gpu_gemv_iq_swiglu(le.gate_type, ep, ep + le.gate_bytes, d_x_.as<float>(),
                                         d_sh_act_.as<float>(), FF, D, cfg_.swiglu_limit, gpu_iq_tables_,
                                         stream_))) {
                    gpu_gemv_iq(le.gate_type, ep, d_x_.as<float>(), d_sh_g_.as<float>(),
                                FF, D, 1.0f, false, gpu_iq_tables_, stream_);
                    gpu_gemv_iq(le.up_type, ep + le.gate_bytes, d_x_.as<float>(), d_sh_u_.as<float>(),
                                FF, D, 1.0f, false, gpu_iq_tables_, stream_);
                    gpu_clamped_swiglu(d_sh_g_.as<float>(), d_sh_u_.as<float>(), d_sh_act_.as<float>(),
                                       FF, cfg_.swiglu_limit, stream_);
                }
                gpu_gemv_iq(le.down_type, ep + le.gate_bytes + le.up_bytes,
                            d_sh_act_.as<float>(), d_y_.as<float>(),
                            D, FF, all_w[off_r[j]], /*accumulate=*/true, gpu_iq_tables_, stream_);
            }
            // The D2D promotions of the DMA slots follow below, after every post-router expert kernel
            // (they read the slots and write only this layer's victim VRAM slots, which nothing after
            // them in this layer reads).
        } else if (n_off > 0 && !zc_offload) {
            const size_t exp_bytes = le.gate_bytes + le.up_bytes + le.down_bytes;
            for (int j = 0; j < n_off; ++j) {
                const uint8_t* ep = d_off_slots_.as<uint8_t>() + static_cast<size_t>(j) * off_slot_bytes_;
                DSV41_HIP_CHECK(hipStreamWaitEvent(stream_, off_gu_done_[j], 0));
                if (!(opts_.fuse_kernels && le.gate_type == le.up_type &&
                      gpu_gemv_iq_swiglu(le.gate_type, ep, ep + le.gate_bytes, d_x_.as<float>(),
                                         d_sh_act_.as<float>(), FF, D, cfg_.swiglu_limit, gpu_iq_tables_,
                                         stream_))) {
                    gpu_gemv_iq(le.gate_type, ep, d_x_.as<float>(), d_sh_g_.as<float>(),
                                FF, D, 1.0f, false, gpu_iq_tables_, stream_);
                    gpu_gemv_iq(le.up_type, ep + le.gate_bytes, d_x_.as<float>(), d_sh_u_.as<float>(),
                                FF, D, 1.0f, false, gpu_iq_tables_, stream_);
                    gpu_clamped_swiglu(d_sh_g_.as<float>(), d_sh_u_.as<float>(), d_sh_act_.as<float>(),
                                       FF, cfg_.swiglu_limit, stream_);
                }
                DSV41_HIP_CHECK(hipStreamWaitEvent(stream_, off_dn_done_[j], 0));
                gpu_gemv_iq(le.down_type, ep + le.gate_bytes + le.up_bytes,
                            d_sh_act_.as<float>(), d_y_.as<float>(),
                            D, FF, all_w[off_r[j]], /*accumulate=*/true, gpu_iq_tables_, stream_);
                // Reuse the just-copied offload slot via VRAM D2D (~16 us) when this expert qualifies
                // for dynamic promotion, avoiding a redundant ~250 us PCIe H2D copy on stream_.
                if (dyn_ && !defer_upload_ && !engine_.dyn_score_.empty() &&
                    dyn_tok_requests_ < dyn_max_requests_) {
                    const size_t gi = row + static_cast<size_t>(off_id[j]);
                    if (!vram_exp_ptr_[gi] && !engine_.dyn_pending_[gi]) {
                        const auto [victim, vscore] = dyn_slots_.weakest(l, engine_.dyn_score_.data() + row);
                        if (victim >= 0 && engine_.dyn_score_[gi] > opts_.dyn_margin * vscore) {
                            const int owner = dyn_slots_.owner(victim);
                            if (owner >= 0) vram_exp_ptr_[row + static_cast<size_t>(owner)] = nullptr;
                            uint8_t* dst = dyn_slot_ptr_[static_cast<size_t>(victim)];
                            if (hipMemcpyAsync(dst, ep, exp_bytes, hipMemcpyDeviceToDevice, stream_) == hipSuccess) {
                                engine_.drop_from_other_tiers(gi, this);
                                dyn_slots_.set_owner(victim, off_id[j]);
                                vram_exp_ptr_[gi] = dst;
                                ++dyn_tok_requests_;
                                ++stats.vram_swaps;
                                if (win_dyn_demote_ && owner >= 0) engine_.dyn_demote_to_lane(l, owner);
                            } else {
                                if (owner >= 0) vram_exp_ptr_[row + static_cast<size_t>(owner)] = dst;
                                (void)hipGetLastError();
                            }
                        }
                    }
                }
            }
        }

        lap(WinStageProfile::PostEnq);
#ifdef _WIN32
        // DSV41_WIN_POST_KICK: submit the post-router expert kernels to WDDM now, ahead of the promotion
        // bookkeeping below (Early/Lane: layers with CPU experts; All: every layer).
        if (win_post_kick_ == WinPostKick::All || (win_post_kick_ != WinPostKick::Baseline && n_cpu > 0)) {
            win_kick_stream(stream_);
        }
        lap(WinStageProfile::PostQuery);
#endif

        // DMA offload: promote qualifying offloaded experts from their just-copied slot via VRAM D2D,
        // whether they ran in the merged batch, the post-router graph, or the separate DMA launches.
        if (dma_offload && dyn_ && !defer_upload_ && !engine_.dyn_score_.empty()) {
            const size_t exp_bytes = le.gate_bytes + le.up_bytes + le.down_bytes;
            for (int j = 0; j < n_off && dyn_tok_requests_ < dyn_max_requests_; ++j) {
                const uint8_t* ep = d_off_slots_.as<uint8_t>() + static_cast<size_t>(j) * off_slot_bytes_;
                const size_t gi = row + static_cast<size_t>(off_id[j]);
                if (vram_exp_ptr_[gi] || engine_.dyn_pending_[gi]) continue;
                const auto [victim, vscore] = dyn_slots_.weakest(l, engine_.dyn_score_.data() + row);
                if (victim < 0 || !(engine_.dyn_score_[gi] > opts_.dyn_margin * vscore)) continue;
                const int owner = dyn_slots_.owner(victim);
                if (owner >= 0) vram_exp_ptr_[row + static_cast<size_t>(owner)] = nullptr;
                uint8_t* dst = dyn_slot_ptr_[static_cast<size_t>(victim)];
                if (hipMemcpyAsync(dst, ep, exp_bytes, hipMemcpyDeviceToDevice, stream_) == hipSuccess) {
                    engine_.drop_from_other_tiers(gi, this);
                    dyn_slots_.set_owner(victim, off_id[j]);
                    vram_exp_ptr_[gi] = dst;
                    ++dyn_tok_requests_;
                    ++stats.vram_swaps;
                    if constexpr (Profile) ++wp.promo_d2d;
                    if (win_dyn_demote_ && owner >= 0) engine_.dyn_demote_to_lane(l, owner);
                } else {
                    if (owner >= 0) vram_exp_ptr_[row + static_cast<size_t>(owner)] = dst;
                    (void)hipGetLastError();
                }
            }
        }
        lap(WinStageProfile::PromoD2d);

        // Next layers' router predictions: the GPU is mostly idle while the CPU experts run.
        if (pf_groups_) pf_predict(l);
        lap(WinStageProfile::PostEnq);

        // Hide host-staged uploads behind CPU work on layers without offload, or commit at stage end.
        // win_promo_max_jobs_ > 0 (Windows) bounds both, the stage end included; the rest carry over.
        // win_promo_min_cpu_ (Windows: 2 with DSV41_WIN_PROMO_SLACK, default on; else 1) gates the mid-stage commit.
        if (dyn_ && !defer_upload_ && ((n_off == 0 && n_cpu >= win_promo_min_cpu_) || l + 1 == end_layer)) {
            const int committed = dyn_commit_ready(win_promo_max_jobs_, win_dyn_demote_);
            stats.vram_swaps += committed;
            if constexpr (Profile) wp.promo_h2d += static_cast<uint64_t>(committed);
        }
        if (!engine_.dyn_score_.empty()) {
            if (n_req > 0) engine_.dyn_request(l, req_idx, n_req, tiers, n_tiers);
            // DSV41_WIN_DYN_NO_LANE_PROMO (Windows, default off): lane hits stay in the lane.
            if (n_lane > 0 && !win_dyn_no_lane_promo_) engine_.dyn_request(l, lane_idx, n_lane, tiers, 1);
        }
        lap(WinStageProfile::PromoEnq);

        // Prefetch copies for a later layer run while GPU 0 waits for the CPU experts below.
        if (pf_groups_) pf_issue(l, std::min(opts_.prefetch, n_cpu), lane, prof);
        lap(WinStageProfile::DmaEnq);

        // DSV41_WIN_STAGE_PROF=3: t_post_end + coherent completion flag behind all post-router work and
        // promotions queued on stream_ (every layer; the flag is only checked on layers with CPU experts).
        [[maybe_unused]] uint32_t prof_pseq = 0;
#ifdef _WIN32
        if constexpr (Profile) {
            if (prof_probe3) {
                prof_pseq = ++win_probe_seq_;
                auto& slot = win_probe_dev_[static_cast<size_t>(l)];
                gpu_win_probe_signal(&slot.seq, prof_pseq, &slot.t_post_end, stream_);
            }
        }
#endif

        // DSV41_WIN_PRIMARY_CHAIN / DSV41_WIN_OUTPUT_CHAIN (Windows, default off). With CPU experts and the direct
        // coherent y2, this layer's y2 is h_stage_y_ read in place (y_host_dev_; lane_reduce adds the lane rows into
        // it), so the next GPU work is known now. Queue it behind a GPU gate before the CPU experts run; the
        // flush below submits post(l) + gate + that work to WDDM at once, and the host opens the gate with one
        // release store once h_stage_y_ is final. The gate also keeps the next pre-router graph from overwriting
        // h_stage_x_ (CPU / lane input) before the CPU experts and the lane are done.
        // Phase-8 (Windows, default off): DSV41_WIN_PRIMARY_CHAIN_LANE also chains layers without CPU experts whose y2
        // is the lane's coherent h_lane_y_ (lane_y_host_dev_), gated until the lane wait; DSV41_WIN_PRIMARY_CHAIN_NONE
        // also chains layers without CPU or lane experts: no y2 and no host producer, so no gate. OUTPUT_CHAIN stays
        // on layers with CPU experts.
        bool gate_armed = false;
        [[maybe_unused]] bool chain_kicked = false;  // stream_ already flushed after a zero-CPU chained launch
        const float* chain_y2 = nullptr;             // y2 the queued work reads (checked before the gate opens)
        if (chain_ready && waited_flag) {
            const bool last = l + 1 == end_layer;
            const PreRouterGraph* next = (win_primary_chain_ && !last && use_graphs)
                                             ? &pre_router_graphs_[l + 1 - first_layer] : nullptr;
            // Full graphs only: Tail runs an eager head (+ compress_and_select) and Engram layers flush the post
            // and add rows before the graph, all host-driven at the top of the layer.
            const bool next_full = next && next->exec && next->part == PreRouterPart::Full &&
                                   cfg_.topo[l + 1].engram_idx < 0 && !pf_groups_;
            const bool cpu_path = n_cpu > 0;
            bool lane_path = false;
            bool none_path = false;
#ifdef _WIN32
            if (!cpu_path && next_full) {
                if (n_lane > 0) {
                    // The y2 below is then direct (use_direct_y2 and waited_flag hold, the lane is coherent) and equal
                    // to lane_y_host_dev_; resolve it now, before the graph that reads it is queued. run_stage runs
                    // under stages_[0]'s HipDeviceGuard, so this is GPU 0's view (same call as the y2 code below).
                    if (win_primary_chain_lane_ && lane_y2_coherent && lane) {
                        if (!lane_y_host_dev_) {
                            void* dev = nullptr;
                            const hipError_t st =
                                hipHostGetDevicePointer(&dev, const_cast<float*>(lane->h_lane_y_.as<float>()), 0);
                            if (st == hipSuccess && dev) lane_y_host_dev_ = static_cast<const float*>(dev);
                            else (void)hipGetLastError();  // fall back to the unchained path
                        }
                        lane_path = lane_y_host_dev_ != nullptr;
                    }
                } else {
                    none_path = win_primary_chain_none_;
                }
            }
#endif
            const bool chain_next = next_full && (cpu_path || lane_path || none_path);
            // Pageable caller buffers are copied only after the gate opens (a D2H copy into them can block the
            // host until the stream reaches it).
            const bool chain_out = cpu_path && last && win_output_chain_ && final_stage &&
                                   (out_logits_host || out_argmax) && !win_out_clock_;
            if (chain_next || chain_out) {
                // CPU: h_stage_y_ (+ lane rows) read in place; lane: h_lane_y_; none: no y2.
                chain_y2 = cpu_path ? y_host_dev_ : (lane_path ? lane_y_host_dev_ : nullptr);
                const bool need_gate = cpu_path || lane_path;
                if (chain_next) {
                    // Layer l's pre-router graph finished reading DecodeState (its router flag was waited above),
                    // post-router work never reads it, and the gate (or, without one, stream order behind the router
                    // flag wait) orders these writes before the next graph. Same fields as the top of the loop writes
                    // for a Full layer: n_sel as set there (0 for local-only layers, else unchanged), pending_y2 =
                    // (y2 != nullptr) with this layer's direct y2. The kernels read state->y2 whenever pending_y2 != 0,
                    // so a layer without y2 must write 0 here (as the top of the loop does for y2_src == nullptr).
                    const int next_n_sel = cfg_.topo[l + 1].compress_ratio == 0 ? 0 : cur_n_sel;
                    pre_chained_seq = ++sync_seq_;
                    *h_decode_state_.as<DecodeState>() = {p, win_slot, win_start, n_win, next_n_sel,
                                                         chain_y2 != nullptr ? 1u : 0u, pre_chained_seq, chain_y2};
                    std::atomic_thread_fence(std::memory_order_release);
                }
                if (need_gate) {
                    const uint32_t gate_seq = ++win_chain_seq_;
                    gpu_win_wait_host_u32(&win_chain_dev_->y2_seq, gate_seq, win_chain_timeout_ticks_,
                                          &win_chain_dev_->timed_out, stream_);
                    chain_gate.flag = &win_chain_host_->y2_seq;
                    chain_gate.value = gate_seq;
                    gate_armed = true;
                }
                if (chain_next) {
                    // WDDM: launch on the decode caller thread and stages_[0]->stream_.
                    DSV41_HIP_CHECK(hipGraphLaunch(next->exec, stream_));
                    pre_chained_next = true;
#ifdef _WIN32
                    // No CPU query follows on a zero-CPU layer, and the next layer's chained path skips its own
                    // query: submit post(l) [+ gate] + the graph to WDDM now (before the lane wait).
                    if (!cpu_path) {
                        win_kick_stream(stream_);
                        chain_kicked = true;
                    }
#endif
                } else {
                    // The end-of-stage flush_post + output RMSNorm + head GEMV (+ argmax kernel) of the normal path,
                    // on the HcState this layer leaves behind (pending post, y2 = y_host_dev_).
                    HcState out_hc = hc;
                    out_hc.pending_post = true;
                    out_hc.y2_src = y_host_dev_;
                    flush_post(out_hc, stream_);
                    gpu_hc_pre_rmsnorm(out_hc.h_cur, out_hc.pre_cur, static_cast<const float*>(engine_.output_norm_.ptr),
                                       d_x_.as<float>(), H, D, cfg_.rms_norm_eps, stream_);
                    const auto& head = engine_.output_head_;
                    if (!(win_out_q6_ > 0 && head.type == GgmlType::Q6_K &&
                          gpu_gemv_q6_k_variant(win_out_q6_, head.ptr, d_x_.as<float>(), d_logits_.as<float>(),
                                                static_cast<int>(cfg_.vocab_size), D, stream_))) {
                        project(head, d_x_.as<float>(), d_logits_.as<float>(), static_cast<int>(cfg_.vocab_size), D,
                                stream_);
                    }
                    if (out_argmax) {
                        gpu_logits_argmax(d_logits_.as<float>(), 1, static_cast<int>(cfg_.vocab_size),
                                          d_argmax_.as<int32_t>(), stream_);
                    }
                    out_chained = true;
                }
                lap(WinStageProfile::PreLaunch);
            }
        }

        // Concurrently compute remaining CPU routed experts while the GPUs run theirs.
        if (n_cpu > 0) {
            // DSV41_WIN_STAGE_PROF>=2: marks all GPU work queued so far, polled once the CPU experts return.
            if constexpr (Profile) {
                if (prof_probe) DSV41_HIP_CHECK(hipEventRecord(prof_post_done_[static_cast<size_t>(l)], stream_));
            }
#ifdef _WIN32
            // Flush shared FFN + resident GPU experts to WDDM before CPU experts run so they overlap.
            const hipError_t flushed = hipStreamQuery(stream_);
            if constexpr (Profile) {
                ++wp.post_query_count;
                wp.post_query_ready += flushed == hipSuccess;
            }
            if (flushed != hipSuccess && flushed != hipErrorNotReady) DSV41_HIP_CHECK(flushed);
#endif
            lap(WinStageProfile::PostQuery);
            double tc0 = now_sec();
            if (!engine_.cpu_experts_->eval_routed_experts(l, h_stage_x_.as<float>(),
                                                  cpu_idx, cpu_w, n_cpu,
                                                  h_stage_y_.as<float>(), err)) {
                chain_gate.release();  // never leave a queued chain gate waiting for its timeout
                return false;
            }
            prof.cpu_experts_ms += (now_sec() - tc0) * 1000.0;
            if constexpr (Profile) {
                const double cpu_ms = wp.lap(WinStageProfile::CpuRun);
                if (prof_probe) {
                    // Level 3: read the coherent flag FIRST, before the event query can touch the driver.
                    [[maybe_unused]] bool flag_done = false;
#ifdef _WIN32
                    if (prof_probe3) {
                        const auto f = std::atomic_ref(win_probe_host_[static_cast<size_t>(l)].seq);
                        flag_done = f.load(std::memory_order_acquire) >= prof_pseq;
                    }
#endif
                    // Non-blocking: did the post-router GPU work finish while the CPU experts ran?
                    const hipError_t done = hipEventQuery(prof_post_done_[static_cast<size_t>(l)]);
                    if (done != hipSuccess && done != hipErrorNotReady) DSV41_HIP_CHECK(done);
                    if (prof_probe3) ++wp.flag_ev[flag_done ? 1 : 0][done == hipSuccess ? 1 : 0];
                    ++wp.post_done_checks;
                    if (done == hipSuccess) {
                        ++wp.post_done_at_cpu_exit;
                        wp.cpu_run_done_us += cpu_ms * 1000.0;
                    } else {
                        wp.cpu_run_notdone_us += cpu_ms * 1000.0;
                    }
                    wp.lap(WinStageProfile::PostQuery);
                }
            }
        }
        const float* routed_host = n_cpu > 0 ? h_stage_y_.as<float>() : nullptr;
        if (n_lane > 0) {
#ifdef _WIN32
            // DSV41_WIN_POST_KICK=lane|all: no CPU query on this layer, so flush stream_ before the lane wait.
            // (Skipped when a PRIMARY_CHAIN_LANE launch on this layer already flushed stream_.)
            if (n_cpu == 0 && !chain_kicked &&
                (win_post_kick_ == WinPostKick::Lane || win_post_kick_ == WinPostKick::All)) {
                win_kick_stream(stream_);
            }
#endif
            const double tw0 = now_sec();
            if (!chained) {
                lane->lane_wait();
            } else if (!chain->wait(static_cast<unsigned>(l))) {
                ++prof.lane_chain_timeouts;
                chain->cancel();
                lane->lane_launch(static_cast<uint32_t>(l), lane_idx, lane_w, n_lane);
                lane->lane_wait();
            }
            prof.lane_wait_ms += (now_sec() - tw0) * 1000.0;
            lap(WinStageProfile::LaneWait);
#ifdef _WIN32
            if constexpr (Profile) {
                // Level 3: post-router completion flag after the lane wait (layers with CPU experts).
                if (prof_probe3 && n_cpu > 0) {
                    const auto f = std::atomic_ref(win_probe_host_[static_cast<size_t>(l)].seq);
                    wp.flag_after_lane_yes += f.load(std::memory_order_acquire) >= prof_pseq;
                    ++wp.flag_after_lane_n;
                }
            }
#endif
            const float* y_lane = lane->h_lane_y_.as<float>();
            if (routed_host) {
                float* y = h_stage_y_.as<float>();
                for (int d = 0; d < D; ++d) y[d] += y_lane[d];
            } else {
                routed_host = y_lane;
            }
            lap(WinStageProfile::LaneReduce);
        }
        const float* y2_src = nullptr;
        if (routed_host) {
            const bool from_lane = routed_host != h_stage_y_.as<float>();
            const bool direct = use_direct_y2 && waited_flag && (from_lane ? lane_y2_coherent : stage_y2_coherent);
            const float* mapped = y_host_dev_;
            if (from_lane && (mapped || direct)) {
                if (!lane_y_host_dev_) {
                    void* dev = nullptr;
                    DSV41_HIP_CHECK(hipHostGetDevicePointer(&dev, const_cast<float*>(routed_host), 0));
                    lane_y_host_dev_ = static_cast<const float*>(dev);
                }
                mapped = lane_y_host_dev_;
            }
            if (direct) {
                // Full, Tail and Engram consume y2 before the next router flag allows either
                // producer to reuse its buffer. The final post flush is covered by stage sync.
                std::atomic_thread_fence(std::memory_order_release);
                y2_src = mapped;
            } else {
                y2_src = d_y_routed_.as<float>();
                if (mapped) {
                    gpu_copy_f32(d_y_routed_.as<float>(), mapped, D, stream_);
                } else {
                    DSV41_HIP_CHECK(hipMemcpyAsync(d_y_routed_.data(), routed_host,
                                                   static_cast<size_t>(D) * sizeof(float),
                                                   hipMemcpyHostToDevice, stream_));
                }
            }
        }
        if (gate_armed || pre_chained_next) {
            // The y2 producer is final (CPU experts + lane_reduce in h_stage_y_, or the lane wait for h_lane_y_): open
            // the gate (DecodeState and y2 writes happen before this release store; the gate's system-scope acquire
            // load orders the GPU reads after it). The chain conditions make y2_src == chain_y2 (y_host_dev_,
            // lane_y_host_dev_, or nullptr on an ungated PRIMARY_CHAIN_NONE layer); check it anyway.
            const bool y2_matches = y2_src == chain_y2;
            chain_gate.release();  // no-op without an armed gate
            if (!y2_matches) {
                if (err) *err = "Primary GPU chain: unexpected y2 source";
                return false;
            }
        }
        if constexpr (Profile) {
            if (!routed_host) ++wp.y2_none;
            else if (y2_src == d_y_routed_.as<float>()) ++wp.y2_fallback;
            else if (routed_host == h_stage_y_.as<float>()) ++wp.y2_direct_cpu;
            else ++wp.y2_direct_lane;
        }
        lap(WinStageProfile::Y2Prepare);
        if (chained && n_lane > 0 && lane->dyn_) {
            lane_stats->vram_swaps += lane->lane_pump(chain->active());
        }
        lap(WinStageProfile::LaneFinish);

        // 2O. FFN mHC post update (y + routed y): deferred into the next layer's mHC step.
        hc.pending_post = true;
        hc.y2_src = y2_src;
        if constexpr (Profile) {
            prof_prev_part = !graph ? WinStageProfile::PrevEager
                           : graph->part == PreRouterPart::Full ? WinStageProfile::PrevFull : WinStageProfile::PrevTail;
            prof_prev_off = n_off > 0;
            prof_prev_cpu = n_cpu > 0;
            prof_prev_pseq = n_cpu > 0 ? prof_pseq : 0;
            prof_prev_pseq_any = prof_pseq;
        }
    }

    if (chain && chain->active() && !chain->finish()) ++prof.lane_chain_timeouts;
    lap(WinStageProfile::LaneFinish);
    // The pending FFN post update, including the CPU routed sum, belongs to this device.
    // Flush even with logits disabled or fusion disabled before handing state to the next stage.
    // DSV41_WIN_OUTPUT_CHAIN: the flush (and the head below) is already queued behind the final layer's gate;
    // only advance the host HcState the same way (h / pre swap).
    if (out_chained) hc.consume_post();
    else if (!final_stage || out_logits_host || out_argmax) flush_post(hc, stream_);
    output = {hc.h_cur, hc.pre_cur, cur_n_sel, cur_n_cand_};
    // DSV41_WIN_OUT_CLOCK=1 (Windows, final stage only): timestamps [0] before the RMSNorm, [1] before the head
    // GEMV, [2] after it; copied to the pinned host buffer ahead of the final sync.
    uint64_t* out_clock = nullptr;
    if (win_out_clock_ && final_stage && (out_logits_host || out_argmax)) {
        if (!win_out_clock_dev_.data()) {
            win_out_clock_dev_.alloc(3 * sizeof(uint64_t));
            win_out_clock_host_.alloc(3 * sizeof(uint64_t));
        }
        out_clock = win_out_clock_dev_.as<uint64_t>();
    }
    if ((out_logits_host || out_argmax) && !out_chained) {
        if (out_clock) gpu_win_probe_ts(out_clock, stream_);
        gpu_hc_pre_rmsnorm(hc.h_cur, hc.pre_cur, static_cast<const float*>(engine_.output_norm_.ptr),
                           d_x_.as<float>(), H, D, cfg_.rms_norm_eps, stream_);
        if (out_clock) gpu_win_probe_ts(out_clock + 1, stream_);
        // DSV41_WIN_OUT_Q6 (Windows, default 0 = the dispatch below): fixed Q6_K head schedule.
        const auto& head = engine_.output_head_;
        if (!(win_out_q6_ > 0 && head.type == GgmlType::Q6_K &&
              gpu_gemv_q6_k_variant(win_out_q6_, head.ptr, d_x_.as<float>(), d_logits_.as<float>(),
                                    static_cast<int>(cfg_.vocab_size), D, stream_))) {
            project(head, d_x_.as<float>(), d_logits_.as<float>(), static_cast<int>(cfg_.vocab_size), D, stream_);
        }
        if (out_clock) {
            gpu_win_probe_ts(out_clock + 2, stream_);
            DSV41_HIP_CHECK(hipMemcpyAsync(win_out_clock_host_.data(), out_clock, 3 * sizeof(uint64_t),
                                           hipMemcpyDeviceToHost, stream_));
        }
    }
    lap(WinStageProfile::OutputHead);
    if (out_logits_host || out_argmax) {
        if (out_logits_host) {
            DSV41_HIP_CHECK(hipMemcpyAsync(out_logits_host, d_logits_.data(),
                                           static_cast<size_t>(cfg_.vocab_size) * sizeof(float),
                                           hipMemcpyDeviceToHost, stream_));
        }
        if (out_argmax) {
            // DSV41_WIN_OUTPUT_CHAIN queued the argmax kernel behind the gate already; only the copy is left.
            if (!out_chained) {
                gpu_logits_argmax(d_logits_.as<float>(), 1, static_cast<int>(cfg_.vocab_size),
                                  d_argmax_.as<int32_t>(), stream_);
            }
            DSV41_HIP_CHECK(hipMemcpyAsync(out_argmax, d_argmax_.data(), sizeof(int32_t),
                                           hipMemcpyDeviceToHost, stream_));
        }
    }
    lap(WinStageProfile::LogitsCopy);
    if (final_stage) spin_sync_stream();
    lap(WinStageProfile::EndSync);
    if (out_chained) {
        // The gate was opened after the final layer's CPU experts; a timeout let the head read an unfinished y2.
        const auto timed_out = std::atomic_ref(win_chain_host_->timed_out);
        if (timed_out.load(std::memory_order_acquire) != 0) {
            timed_out.store(0, std::memory_order_relaxed);
            if (err) *err = "Primary GPU output head chain timed out";
            return false;
        }
    }
    if (out_clock) {
        // The final sync above covers the probes and their D2H copy.
        static double khz = 0.0;
        if (khz <= 0.0) {
            int raw = 0;
            (void)hipDeviceGetAttribute(&raw, hipDeviceAttributeWallClockRate, info.device_id);
            (void)hipGetLastError();
            khz = raw > 0 ? static_cast<double>(raw) : 100000.0;
        }
        const auto* ts = win_out_clock_host_.as<uint64_t>();
        if (ts[0] != 0 && ts[1] >= ts[0] && ts[2] >= ts[1]) {
            win_out_clock_us_[0] += static_cast<double>(ts[1] - ts[0]) / khz * 1000.0;
            win_out_clock_us_[1] += static_cast<double>(ts[2] - ts[1]) / khz * 1000.0;
            if (++win_out_clock_n_ == 64) {
                static constexpr const char* kVariant[] = {"default", "planar2", "wpr2", "wpr4"};
                std::fprintf(stderr, "[WinOutClock] %d tokens: rmsnorm %.1f us, output_gemv %.1f us (DSV41_WIN_OUT_Q6=%s, %s)\n",
                             win_out_clock_n_, win_out_clock_us_[0] / win_out_clock_n_,
                             win_out_clock_us_[1] / win_out_clock_n_, kVariant[std::clamp(win_out_q6_, 0, 3)],
                             ggml_type_name(engine_.output_head_.type));
                win_out_clock_us_[0] = win_out_clock_us_[1] = 0.0;
                win_out_clock_n_ = 0;
            }
        }
    }
    if constexpr (Profile) wp.compress_sync += host_topk_syncs_ - prof_syncs0;
#ifdef _WIN32
    if constexpr (Profile) {
        // Level 3: every kernel of the token has finished (final-stage spin_sync_stream above), so all probe
        // timestamps are in host memory. Accumulate wall_clock64 ticks, then clear the slots' timestamps so
        // a layer not probed on the next token cannot reuse a stale sample. Charged to `other`.
        if (prof_probe3) {
            double pre_sum = 0.0, post_sum = 0.0;
            const auto ticks = [](uint64_t& begin, uint64_t& end) -> double {
                const uint64_t b = std::atomic_ref(begin).load(std::memory_order_acquire);
                const uint64_t e = std::atomic_ref(end).load(std::memory_order_acquire);
                return (b != 0 && e >= b) ? static_cast<double>(e - b) : -1.0;
            };
            const auto load_ts = [](uint64_t& v) { return std::atomic_ref(v).load(std::memory_order_acquire); };
            uint64_t prev_post_end = 0;  // t_post_end[l - 1], read before the previous slot was cleared
            for (int l = first_layer; l < end_layer; ++l) {
                auto& slot = win_probe_host_[static_cast<size_t>(l)];
                const auto& note = win_probe_note_[static_cast<size_t>(l)];
                const uint64_t layer_begin = note.layer_begin ? load_ts(slot.t_layer_begin) : 0;
                if (layer_begin != 0) {
                    if (note.pre >= 0) {
                        const uint64_t pb = load_ts(slot.t_pre_begin);
                        if (pb >= layer_begin) {
                            wp.gpu_eager_sum_ticks += static_cast<double>(pb - layer_begin);
                            ++wp.gpu_eager_count;
                        }
                    }
                    if (l > first_layer && prev_post_end != 0 && layer_begin >= prev_post_end) {
                        const double t = static_cast<double>(layer_begin - prev_post_end);
                        wp.gpu_inter_sum_ticks += t;
                        ++wp.gpu_inter_count;
                        if (note.prev_done == 1) {
                            wp.gpu_inter_done_sum_ticks += t;
                            ++wp.gpu_inter_done_count;
                        }
                    }
                }
                prev_post_end = load_ts(slot.t_post_end);  // 0 when not issued (slots are cleared per token)
                slot.t_layer_begin = 0;
                if (note.pre >= 0) {
                    const double t = ticks(slot.t_pre_begin, slot.t_pre_end);
                    if (t >= 0.0) {
                        wp.gpu_pre_ticks[note.pre] += t;
                        ++wp.gpu_pre_n[note.pre];
                        pre_sum += t;
                    }
                }
                if (note.post) {
                    const double t = ticks(slot.t_post_begin, slot.t_post_end);
                    if (t >= 0.0) {
                        wp.gpu_post_ticks[note.had_off ? 0 : 1] += t;
                        ++wp.gpu_post_n[note.had_off ? 0 : 1];
                        post_sum += t;
                    }
                }
                slot.t_pre_begin = slot.t_pre_end = slot.t_post_begin = slot.t_post_end = 0;
            }
            wp.gpu_pre_sum_ticks += pre_sum;
            wp.gpu_post_sum_ticks += post_sum;
            ++wp.gpu_probe_tokens;
            wp.mark();
        }
    }
#endif
    if (do_prof_gpu) {
        std::fprintf(stderr,
                     "[GPU %d Breakdown pos=%d] engram_gpu=%.2f mhc_a=%.2f qkv=%.2f comp_ix=%.2f attn+invrope=%.2f wo=%.2f mhc_f+router=%.2f sum=%.2f ms\n",
                     info.device_id, p, gpu_bkt[0], gpu_bkt[1], gpu_bkt[2], gpu_bkt[3], gpu_bkt[4], gpu_bkt[5], gpu_bkt[6],
                     gpu_bkt[0]+gpu_bkt[1]+gpu_bkt[2]+gpu_bkt[3]+gpu_bkt[4]+gpu_bkt[5]+gpu_bkt[6]);
    }
    return true;
}

bool Dsv41Engine::GpuStage::run_stage(int32_t token_id, float* out_logits_host, int32_t* out_argmax,
                                      StageOutput& output,
                                      StepProfile& prof, StageProfile& stats, std::string* err) {
#ifdef _WIN32
    if (engine_.win_stage_prof_ > 0)
        return run_stage_impl<true>(token_id, out_logits_host, out_argmax, output, prof, stats, err);
#endif
    return run_stage_impl<false>(token_id, out_logits_host, out_argmax, output, prof, stats, err);
}

} // namespace dsv41
