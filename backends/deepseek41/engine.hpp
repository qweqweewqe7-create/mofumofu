#pragma once

#include "cpu_experts.hpp"
#include "expert_stager.hpp"
#include "expert_tiers.hpp"
#include "gguf.hpp"
#include "gpu_iq_kernels.hpp"
#include "gpu_wmma_experts.hpp"
#include "hip_common.hpp"
#include "multi_gpu.hpp"
#include "prefill_streamer.hpp"
#include "platform.hpp"
#include "tail_skip.hpp"

#include <cstdint>
#include <cstdio>
#include <array>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

class PrefillTimings;
struct DecodeState;
inline constexpr int kMaxPrefillLogical = 4096;
// Large-prefill Indexer score buffer per tile token (rows are sub-batched to fit it).
inline constexpr size_t kIndexerScoreFloats = 4096;

// Tier-2.5 RAM residency protection (Off = current behavior: private 4K pages, no lock).
enum class RamTierLock : uint8_t { Off, MinWs, Lock, LargePages, Auto };
// When dynamic expert promotions become visible to decode. Async = current behavior (publish when the
// upload event completes, wall-clock dependent). TokenEpoch = a promotion requested at token r is
// committed and published only at fixed points of token r + placement_lag (or later), waiting for the
// staging worker and the upload events when they are late; the same token history then gives the same
// placement on every run.
enum class PlacementPublish : uint8_t { Async, TokenEpoch };
// Dsv41Engine::reset scope. Kv = sequence only (placement is a cache). KvAndScores also restores the
// promotion scores taken at init and drops pending promotions. Full also restores the init-time expert
// placement (slots that differ are uploaded again from host memory).
enum class ResetScope : uint8_t { Kv, KvAndScores, Full };

struct EngineOptions : GpuOptions {
    int batch_capacity = 8;          // 1 disables batch scratch; up to kMaxTokenBatch
    // Large prefill: tokens per logical chunk (routed experts run once per chunk, up to
    // kMaxPrefillLogical) and per dense / attention tile inside it (up to kMaxPrefillChunk).
    int prefill_capacity = 0;
    int prefill_tile = 512;
    // Large-prefill dense projections: 0 = FP32 LDS panels (bitwise equal to decode GEMV),
    // 1 = WMMA with BF16 activations, 2 = WMMA with BF16 hi/lo activations (~16 significand bits).
    int prefill_wmma = 2;
    // Large prefill: exact Indexer top-k on the GPU (false = host selection per token).
    bool prefill_gpu_topk = true;
    // Large prefill: stream CPU-tier experts with many routes through a small pinned ring to GPU 0 and
    // run them there (int8 WMMA, CPU Q8_K arithmetic) while the CPU evaluates the rest. The split per
    // layer balances the estimated CPU time (stream_cpu_expert_us + stream_cpu_route_us per route,
    // 12 threads) against the streaming time at stream_gbps.
    bool prefill_stream = true;
    int stream_min_routes = 2;           // experts with fewer routes stay on the CPU
#ifdef _WIN32
    // Windows 4K warm prefill sweep: 22 GB/s, 230 + 58 us/route beat 28 GB/s, 150 + 38 us/route
    // (6,319 -> 6,148 ms with the 1214 profile, 6,662 -> 6,604 ms with the old profile).
    double stream_gbps = 22.0;
    double stream_cpu_expert_us = 230.0;
    double stream_cpu_route_us = 58.0;
#else
    double stream_gbps = 20.0;
    double stream_cpu_expert_us = 150.0;
    double stream_cpu_route_us = 38.0;
#endif
    int stream_group = 4;                // experts per ring slot (one H2D copy and event per group)
    int stream_device_slots = 5;         // device ring slots (GPU 0 VRAM, part of the prefill workspace)
#ifdef _WIN32
    int stream_host_slots = 6;           // deeper pinned host ring hides WDDM staging/H2D latency
#else
    int stream_host_slots = 2;           // pinned host ring slots (portable)
#endif
    int stream_copy_threads = 4;
    bool stream_direct = true;           // Linux: DMA streamed experts straight from the registered mapping
    int max_context = 8192;
    int cpu_threads = 12;
    bool mmap_experts = true;        // Zero-copy mmap/MapViewOfFile (instant startup, OS page cache)
    bool lazy_experts = true;        // Used only if mmap_experts == false
    size_t lazy_cache_mb = 4096;
    int max_vram_experts = -1;       // -1 = auto fill up to reserve, 0 = disable VRAM experts
    int experts_per_tok = 0;         // 0 = model default (6), or 5 for faster mode
    std::string expert_profile_path; // Optional 40x384 uint32 frequency file for hot-expert placement
    bool warm_experts = true;
    // Dynamic VRAM experts: fixed slots per layer, exponentially decayed use counts, an expert run on
    // the CPU is promoted when its score beats margin x the layer's weakest resident (max per token).
    bool vram_dynamic = true;
    float dyn_decay = 0.99f;
    float dyn_margin = 1.5f;
    int dyn_max_swaps = -1;       // -1 = auto: 12 (single GPU, expert mode GPU 0), 4 for a layer split
    int dyn_lane_swaps = 12;      // expert mode: GPU 1 promotions requested per token
    size_t lane_upload_kib = 1024; // expert mode: GPU 1 upload bytes per layer (paced between lane work)
    bool lane_chain = false;      // pre-enqueue the decode expert lane once per token
    bool strict_decode = false;  // match the batch/prefill FP32 projection reduction order
    bool fast_decode = false;    // allow dedicated decode kernels alongside batched prefill
    bool fuse_kernels = true;     // fused GPU kernels (false = original unfused launch sequence, for A/B)
    TailSkipPolicy tail_skip;     // lossy CPU-miss tail skip (tail_skip.hpp); off by default
    // Decode pre-gating prefetch (docs/HW_SQUEEZE_DESIGN.md lever A): at layer l, apply the routers of
    // l+1..l+prefetch_ahead to layer l's router input and copy up to `prefetch` predicted non-resident
    // experts per look-ahead layer from the registered model mapping into GPU 0 slots. A routed expert
    // found there runs on GPU 0 instead of the CPU. 0 = off (decode unchanged). Needs mmap_experts.
    int prefetch = 0;
    int prefetch_ahead = 2;       // prediction distance: layer l predicts layer l + 2 (or 3)
    // Decode CPU-miss offload (docs/HW_SQUEEZE_DESIGN.md lever B, expert granularity): after the router
    // of layer l, copy half of its CPU-miss experts (up to `offload_now`) from the registered model
    // mapping to GPU 0 and run them there while the CPU evaluates the rest; at least `offload_keep`
    // stay on the CPU. 0 = off (decode unchanged). Off without mmap_experts and with strict_decode: decode
    // then differs from the batch/prefill paths by CPU/GPU rounding (not bit-exact). Registers the
    // whole routed-expert mapping (~152 GiB for UD-IQ2_XXS, ~7 s at startup).
#ifdef _WIN32
    int offload_now = 0;          // Windows: registering the whole mapping is not possible (DXGI limits)
#else
    int offload_now = 4;
#endif
    int offload_keep = 1;
    bool verbose = false;
#ifdef _WIN32
    bool win_balanced_preset = false; // 1214's optional CPU-route pruning and reduced-precision prefill
#endif

    // Planner contract fields. Defaults keep the current behavior exactly. Fields that are not implemented yet
    // reject non-default values in init() (see unsupported_contract_option).
    CpuExpertIsa cpu_isa = CpuExpertIsa::Auto;   // MOFU_CPU_ISA overrides; never above what the CPU runs
    std::vector<uint32_t> cpu_set;               // empty = CpuPool affinity rules
    int pool_pin = -1;                           // -1 = CpuPool default
    int pool_spin_us = -1;                       // -1 = CpuPool default
    // Tier-2.5 (Windows) cap in bytes, 0 = off; unset = auto. DSV41_WIN_CPU_RAM_GIB, when set, overrides it.
    std::optional<uint64_t> ram_tier_bytes;
    RamTierLock ram_tier_lock = RamTierLock::Off;
    PlacementPublish placement_publish = PlacementPublish::Async;
    int placement_lag = 2;                       // TokenEpoch only: publish uploads requested <= t - lag
};

// Returns the name of the first contract field set to a value the engine does not implement yet,
// or nullptr when every field keeps its default.
inline const char* unsupported_contract_option(const EngineOptions& o) {
    if (!o.cpu_set.empty()) return "cpu_set";
    if (o.pool_pin != -1) return "pool_pin";
    if (o.pool_spin_us != -1) return "pool_spin_us";
    if (o.placement_lag < 1 || o.placement_lag > 64) return "placement_lag (1..64)";
    return nullptr;
}

struct GpuTensorView {
    void* ptr = nullptr;
    GgmlType type = GgmlType::UNKNOWN;
    uint64_t nbytes = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
};

struct LayerGpuWeights {
    GpuTensorView attn_norm, ffn_norm, q_a_norm, kv_a_norm, attn_sinks;
    GpuTensorView wq_a, wq_b, wkv, wo_a, wo_b;
    GpuTensorView hc_attn_fn, hc_attn_base, hc_attn_scale;
    GpuTensorView hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    GpuTensorView gate_inp, exp_bias;
    GpuTensorView sh_gate, sh_up, sh_down;

    // Optional per topology
    GpuTensorView comp_kv, comp_gate, comp_norm;
    GpuTensorView ix_k, ix_k_norm, ix_q_b, ix_proj;
    GpuTensorView engram_kv, engram_gate;
};

struct StageProfile {
    double wall_ms = 0.0;
    double vram_upload_ms = 0.0;
    int vram_exp_hits = 0;
    int cpu_exp_evals = 0;
    int vram_swaps = 0;
    size_t vram_slots = 0;
};

struct StepProfile {
    double total_ms = 0.0;
    double engram_io_ms = 0.0;
    double cpu_experts_ms = 0.0;
    double gpu_other_ms = 0.0;
    int vram_exp_hits = 0;
    int cpu_exp_evals = 0;
    int unique_cpu_experts = 0;       // summed over layers (single token: cpu_exp_evals)
    int vram_swaps = 0;
    int tail_skipped = 0;             // CPU experts skipped by the tail-skip policy (not in cpu_exp_evals)
    double boundary_ms = 0.0;
    size_t boundary_bytes = 0;
    // Expert mode: time the host waited for GPU 1 after its own CPU experts and GPU 0 launches
    // (GPU 1 latency not hidden), and layers that launched work on GPU 1.
    double lane_wait_ms = 0.0;
    int lane_chain_timeouts = 0;
    int lane_layers = 0;
    // Pre-gating prefetch: experts copied, routed experts served from a prefetch slot, routed experts whose
    // slot copy had not finished (run on the CPU instead), and layers without a copy window (no CPU experts).
    int pf_issued = 0;
    int off_experts = 0;      // CPU-miss experts offloaded to GPU 0 (EngineOptions::offload_now)
    int pf_hits = 0;
    int pf_late = 0;
    int pf_unready = 0;
    double pf_host_ms = 0.0;      // host time in the prefetch issue step (wait for predictions + copy submits)
    // PlacementPublish::TokenEpoch: host time spent waiting for a late staging copy or upload event, and the
    // number of such waits (0 / 0 when everything was ready in time, and always in Async mode).
    double epoch_stall_ms = 0.0;
    int epoch_waits = 0;
    std::array<StageProfile, 2> stages{};
};

// DSV41_WIN_STAGE_PROF=1|2 (Windows decode micro-profiler, off by default). Exclusive host phase buckets of
// advance_token(), accumulated over measured tokens: each lap() charges the time since the previous lap to one
// bucket, so the buckets never overlap; `other` = total - sum(buckets) is the unattributed remainder.
struct WinStageProfile {
    enum Bucket : int {
        TokenSetup, EmbedSetup, LaneBegin, EgIo, EgEnqueue, HcLaunch, PreEager, PreLaunch, PreQuery, WaitFlag,
        FallbackSync, RouteHost, DmaEnq, LaneSubmit, PostEnq, PromoD2d, PromoEnq, PostQuery, CpuRun, LaneWait,
        LaneReduce, Y2Prepare, LaneFinish, OutputHead, LogitsCopy, EndSync, BucketCount
    };
    static constexpr const char* kBucketNames[BucketCount] = {
        "token_setup", "embed_setup", "lane_begin", "eg_io", "eg_enqueue", "hc_launch", "pre_eager",
        "pre_launch", "pre_query", "wait_flag", "fallback_sync", "route_host", "dma_enq", "lane_submit",
        "post_enq", "promo_d2d", "promo_enq", "post_query", "cpu_run", "lane_wait", "lane_reduce",
        "y2_prepare", "lane_finish", "output_head", "logits_copy", "end_sync"};
    // Previous layer's pre-router path, for the wait_flag split.
    enum PrevPart : int { PrevFull, PrevTail, PrevEager, PrevPartCount };

    double lap_t = 0.0;                 // now_sec() at the end of the last charged phase
    double ms[BucketCount] = {};
    double total_ms = 0.0;
    uint64_t tokens = 0;
    // Per-layer counters.
    uint64_t full_graph = 0, tail_graph = 0, eager = 0, post_graph = 0, compress_sync = 0;
    uint64_t dma_merged = 0, dma_separate = 0;
    uint64_t y2_direct_cpu = 0, y2_direct_lane = 0, y2_fallback = 0, y2_none = 0;
    uint64_t promo_h2d = 0, promo_d2d = 0, post_query_count = 0, post_query_ready = 0;
    // wait_flag by the previous layer of the same stage ([0] = yes, [1] = no); the first layer has none.
    double wait_part_ms[PrevPartCount] = {};
    uint64_t wait_part_n[PrevPartCount] = {};
    double wait_off_ms[2] = {}, wait_cpu_ms[2] = {};
    uint64_t wait_off_n[2] = {}, wait_cpu_n[2] = {};
    double wait_first_ms = 0.0;
    uint64_t wait_first_n = 0;
    // Level 2: post-router work done when the CPU experts return (non-blocking hipEventQuery).
    uint64_t post_done_checks = 0, post_done_at_cpu_exit = 0;
    double cpu_run_done_us = 0.0, cpu_run_notdone_us = 0.0;
    // Level 3: coherent GPU completion flag vs hipEventQuery on layers with CPU experts ([flag][event],
    // 0 = no, 1 = yes), the flag after the lane wait and before the next layer's pre-router launch.
    uint64_t flag_ev[2][2] = {};
    uint64_t flag_after_lane_yes = 0, flag_after_lane_n = 0;
    uint64_t flag_before_pre_yes = 0, flag_before_pre_n = 0;
    // Level 3: GPU wall_clock64() ticks read back after the end-of-token sync (converted when printed).
    enum GpuPre : int { GpuPreL0, GpuPreFull, GpuPreTail, GpuPreCount };
    double gpu_pre_ticks[GpuPreCount] = {};
    uint64_t gpu_pre_n[GpuPreCount] = {};
    double gpu_post_ticks[2] = {};      // [0] = layer had offload, [1] = no offload
    uint64_t gpu_post_n[2] = {};
    double gpu_pre_sum_ticks = 0.0, gpu_post_sum_ticks = 0.0;
    uint64_t gpu_probe_tokens = 0;
    // Level 3 layer boundary: eager = t_pre_begin[l] - t_layer_begin[l] (graph layers), inter =
    // t_layer_begin[l] - t_post_end[l-1] (all / only where layer l-1's post flag was already set before
    // layer l's pre-router launch), and wait_flag split by that same flag (l > first layer of the stage).
    double gpu_eager_sum_ticks = 0.0, gpu_inter_sum_ticks = 0.0, gpu_inter_done_sum_ticks = 0.0;
    uint64_t gpu_eager_count = 0, gpu_inter_count = 0, gpu_inter_done_count = 0;
    double wait_flag_prev_done_us = 0.0, wait_flag_prev_notdone_us = 0.0;
    uint64_t wait_flag_prev_done_n = 0, wait_flag_prev_notdone_n = 0;

    void mark() { lap_t = now_sec(); }
    // Charges the time since the last lap/mark to `b`; returns it in ms.
    double lap(Bucket b) {
        const double t = now_sec();
        const double d = (t - lap_t) * 1000.0;
        ms[b] += d;
        lap_t = t;
        return d;
    }
};

#ifdef _WIN32
// DSV41_WIN_STAGE_PROF=3: one slot per layer in coherent mapped host memory. The GPU writes wall_clock64()
// timestamps (gpu_win_probe_ts / gpu_win_probe_signal) and a system-scope release store of `seq`.
struct alignas(128) WinGpuProbeSlot {
    uint32_t seq = 0;
    uint32_t pad = 0;
    uint64_t t_pre_begin = 0;
    uint64_t t_pre_end = 0;
    uint64_t t_post_begin = 0;
    uint64_t t_post_end = 0;
    uint64_t t_layer_begin = 0;   // start of layer l, before Engram / Tail eager head / pre-router graph
};
#endif

enum class LogitsMode { None, Last, All, Argmax };

struct PrefillProfile {
    double total_ms = 0, dense_ms = 0, attention_ms = 0, indexer_ms = 0;
    enum DensePart { WqA, WqB, Wkv, WoA, WoB, Shared, Mhc, Compressor, Router, Output, EngramKv, DensePartCount };
    std::array<double, DensePartCount> dense_parts_ms{};
    double engram_gpu_ms = 0, engram_wait_ms = 0, cpu_expert_ms = 0;
    std::array<double, 2> gpu_expert_ms{};
    // Host waits ("host_wait"): sync_ms == host_route_sync_ms + host_lane_sync_ms + host_final_sync_ms
    // (per-layer route barrier D2H sync, expert-lane wait, end-of-chunk stream sync).
    double sync_ms = 0;
    double host_route_sync_ms = 0, host_lane_sync_ms = 0, host_final_sync_ms = 0;
    ExpertBatchStats cpu{};
    // Streamed experts (GPU 0): host memcpy time, main-thread wait after the CPU experts, and the GPU
    // time of their kernels (events) when profiling.
    ExpertBatchStats stream{};
    double stream_copy_ms = 0, stream_wait_ms = 0, stream_wall_ms = 0, stream_gpu_ms = 0, stream_slot_wait_ms = 0;
    // Streamer ring groups by source kind, H2D copy calls, and bytes from the pinned pool vs the staging ring.
    size_t stream_groups_all_pinned = 0, stream_groups_all_staged = 0, stream_groups_mixed = 0;
    size_t stream_h2d_calls = 0;
    uint64_t stream_pinned_bytes = 0, stream_staged_bytes = 0;
    double warm_ms = 0;
    std::array<size_t, 2> warmed{};
    size_t promoted = 0;  // streamed experts copied into GPU 0 expert slots (dynamic VRAM experts)
};

struct BatchResult {
    std::vector<float> logits;
    std::vector<int32_t> argmax;
};

struct VerifyResult {
    size_t accepted = 0; // Draft tokens accepted after the input bonus.
    int32_t next_bonus = -1; // Confirmed by the target, to be consumed in the next round.
};

class Dsv41Engine {
public:
    Dsv41Engine() = default;
    ~Dsv41Engine();

    Dsv41Engine(const Dsv41Engine&) = delete;
    Dsv41Engine& operator=(const Dsv41Engine&) = delete;

    bool init(const std::string& model_path, const EngineOptions& opts, std::string* err = nullptr);

    // Resets sequence state and invalidates prior KV rows through the position counter. KvAndScores / Full also
    // restore the promotion state / expert placement captured at the end of init (see ResetScope).
    void reset(ResetScope scope = ResetScope::Kv);
    // Steps back to at most `keep` tokens (0 < keep <= pos_) and returns the new position. 0: the window ring has
    // overwritten rows from before `keep`; restore_window() can bring them back.
    int rewind(int keep);
    // The state later tokens overwrite: the window ring and the open pairs of the compressors, for the current position.
    size_t window_bytes() const;
    void save_window(std::span<std::byte> out);
    bool restore_window(std::span<const std::byte> saved, int pos);

    // TokenEpoch totals since init: waits for late staging copies / upload events and their host time.
    struct EpochStats {
        uint64_t tokens = 0, waits = 0;
        double stall_ms = 0.0, max_stall_ms = 0.0;
        uint64_t restored_slots = 0;     // slots re-uploaded by reset(Full), summed
        double restore_ms = 0.0;         // time spent in reset(KvAndScores / Full), summed
    };
    EpochStats epoch_stats() const { return epoch_stats_; }
    bool epoch_mode() const { return opts_.placement_publish == PlacementPublish::TokenEpoch && !dyn_score_.empty(); }

    // Advances the model by one token at current pos_.
    // If compute_logits is true and out_logits_host != nullptr, writes vocab_size F32 logits.
    bool forward_token(int32_t token_id, float* out_logits_host, bool compute_logits,
                       StepProfile* prof = nullptr, std::string* err = nullptr);

    // Logit row i is the distribution after consuming token i.
    bool step_batch(std::span<const int32_t> tokens, LogitsMode mode, BatchResult& result,
                    StepProfile* prof = nullptr, std::string* err = nullptr);
    bool prefill_batch(std::span<const int32_t> tokens, int chunk, BatchResult& result,
                       std::string* err = nullptr, PrefillProfile* profile = nullptr);
    // Verifies greedy drafts in a single target pass and commits the input bonus and accepted prefix.
    // When requested, last_logits contains the distribution after the final committed token.
    bool verify_batch(int32_t bonus, std::span<const int32_t> draft, VerifyResult& result,
                      StepProfile* prof = nullptr, std::string* err = nullptr,
                      std::vector<float>* last_logits = nullptr);
    bool supports_batch() const { return compute_stages_ == 1 && opts_.batch_capacity > 1; }

    int pos() const { return pos_; }
    const DeepSeekV41Config& config() const { return cfg_; }
    const HipDeviceInfo& gpu_info() const {
        static const HipDeviceInfo uninitialized{};
        return stages_[0] ? stages_[0]->info : uninitialized;
    }
    int gpu_count() const { return stage_count_; }
    bool expert_mode() const { return expert_mode_; }

    // DSV41_WIN_STAGE_PROF (Windows only; no-ops elsewhere or when the variable is 0/unset). Reset after the
    // decode warmup tokens, print once after the measured decode tokens.
    void reset_win_stage_prof();
    void print_win_stage_prof() const;

private:
    friend struct EngineBatchTest;
    struct StageOutput {
        float* hidden = nullptr;
        float* pre = nullptr;
        int topk_count = 0;
        int candidate_count = 0;
    };

    using EngramCache = std::unordered_map<int64_t, std::vector<float>>;

    struct BatchTxn;
    struct BatchRoutes;
    struct QueryState {
        const float* x;
        const float* q_low;
        int32_t* topk;
        int32_t* blocks;
        int& selected;
        int& candidates;
        float* index_q = nullptr;
        const float* index_w = nullptr;
        bool gpu_topk = false;
    };
    struct CompressorRows {
        const float* key = nullptr;
        const float* gate = nullptr;
        const float* even_key = nullptr;
        const float* even_gate = nullptr;
        bool cache_prepared = false;
    };
    // Packed device scratch sized before allocating the expert caches.
    struct BatchScratch {
        HipBuffer storage;
        HipPinnedBuffer host_io;
        HipPinnedBuffer host_experts;
        float *h0 = nullptr, *h1 = nullptr, *pre0 = nullptr, *pre1 = nullptr;
        float *post = nullptr, *comb = nullptr, *x = nullptr, *q_low = nullptr, *q = nullptr;
        float* hc_scratch = nullptr;
        unsigned int* router_tickets = nullptr;
        float *kv = nullptr, *attn = nullptr, *oa = nullptr, *y = nullptr, *routed = nullptr;
        float *key = nullptr, *gate = nullptr, *win_undo = nullptr;
        float *engram = nullptr, *engram_kv = nullptr;
        int32_t *topk = nullptr, *blocks = nullptr, *best = nullptr;
        float *logits = nullptr, *shared_g = nullptr, *shared_u = nullptr, *shared_act = nullptr;
        IqExpertTile* tiles = nullptr;
        int32_t* gather = nullptr;
        int32_t* ranks = nullptr;
        float* weights = nullptr;
        float *expert_x = nullptr, *expert_g = nullptr, *expert_u = nullptr;
        float *expert_act = nullptr, *expert_y = nullptr;
    };

    struct PrefillChunk;
    struct PrefillRoutes;
    struct PrefillScratch : BatchScratch {
        // FP32 [prefix + chunk rows, head_dim]; with DSV41_WIN_PF_ATTN_KV16 its first half holds the same rows
        // as BF16 bits instead (uint16_t view, built incrementally per tile; only attention reads it).
        float* window = nullptr;
        float* window_commit = nullptr;
        // DSV41_WIN_PF_ATTN_KV16=2 only (else nullptr / 0): BF16 shadow of one compressed-KV source,
        // ckv16_rows rows (the largest d_ckv_ capacity of this stage's sources).
        uint16_t* ckv16 = nullptr;
        int ckv16_rows = 0;
        float* router_scores = nullptr;
        float* index_q = nullptr;
        float* index_w = nullptr;
        float* index_scores = nullptr;   // GPU top-k scores, kIndexerScoreFloats per tile token
        float* latent = nullptr;
        std::vector<float> host_eg;      // Engram rows of the chunk (pageable)
        // Int8 WMMA experts (streamed and, with prefill_wmma, resident): Q8_K x / h rows and h for up to
        // wmma_rows() tokens / routes per pass. GPU 0 also has the streaming ring and job/route arrays.
        uint8_t* stream_ring = nullptr;
        int8_t* stream_xq = nullptr;
        float* stream_xd = nullptr;
        int16_t* stream_xs = nullptr;
        int8_t* stream_hq = nullptr;
        float* stream_hd = nullptr;
        int16_t* stream_hs = nullptr;
        float* stream_h = nullptr;
        float* stream_y = nullptr;       // routed output of the streamed experts (chunk rows)
        float* down_y = nullptr;         // per-route down outputs of one expert batch (wmma_rows() routes)
        WmmaExpertJob* stream_jobs = nullptr;
        int32_t* stream_tokens = nullptr;
        float* stream_weights = nullptr;
        HipPinnedBuffer stream_host;
        HipPinnedBuffer host_selected;
        HipPinnedBuffer warm_host;
        // Resident experts of this GPU's tier (int8 WMMA): per-pass jobs and routes, and their pinned
        // staging (one span per pass of a chunk).
        WmmaExpertJob* wmma_jobs = nullptr;
        int32_t* wmma_tokens = nullptr;
        float* wmma_weights = nullptr;
        HipPinnedBuffer wmma_host;
        // Windows prefill A/B (bound only when the toggle is on, nullptr otherwise): DSV41_WIN_PF_EXP_MCLASS job
        // class indices (n_routed_experts per pass slot), DSV41_WIN_PF_EXP_DIRECT_REDUCE token tables
        // (wmma_rows() counts + wmma_rows() * num_experts_per_tok route indices per pass slot).
        int32_t* wmma_job_idx = nullptr;
        int32_t* wmma_tok_cnt = nullptr;
        int32_t* wmma_tok_idx = nullptr;
    };
    struct GpuStage {
        GpuStage(Dsv41Engine& engine, HipDeviceInfo device, size_t reserve)
            : engine_(engine), info(std::move(device)), reserve_bytes(reserve) {}
        ~GpuStage();

        void drain() noexcept;
        size_t available_vram();
        void require_vram(size_t allocation);
        void evict_experts();
        // Frees at least `bytes` of expert memory: whole chunks (a round, one slot per layer, or a
        // layer group of a round) when the cache is chunked, otherwise everything. Returns the bytes freed.
        size_t release_expert_memory(size_t bytes);
        size_t kv_and_scratch(int first, int end, bool allocate);
        size_t lane_scratch(bool allocate);
        void build_rope_freqs();
        // `exclude`: experts resident there are skipped (disjoint tiers in expert mode).
        bool load_vram_hot_experts(size_t budget_b, int slot_limit, const GpuStage* exclude, std::string* err);
        void start_stager(int requests_per_token, bool defer_upload);
        // Expert lane: GPU 0's routed x (h_stage_x_) -> sum_i w[i] * expert_i(x) into h_lane_y_.
        void lane_launch(uint32_t layer, const int32_t* idx, const float* w, int n);
        void lane_submit(unsigned layer, const int32_t* idx, const float* w, int n);
        void lane_wait();
        // Expert lane promotion: queues the next piece of the current expert upload behind the
        // lane's work on stream_, starting a staged expert if none is in progress. Returns 1 when
        // an expert upload completes (it is mapped for later work in stream_).
        int lane_pump(bool chained = false);
        int lane_publish_upload();
        void lane_abandon_upload();
        uint64_t paced_done_epoch_ = 0;              // TokenEpoch: token whose lane_pump recorded lane_upload_done_
        void spin_sync_stream();
        void wait_host_flag(uint32_t seq);           // wait_host_flag_query() + wait_host_flag_spin(seq)
        void wait_host_flag_query();                 // Windows: hipStreamQuery(stream_) flush; no-op elsewhere
        void wait_host_flag_spin(uint32_t seq);      // spin on the coherent host flag
        void destroy_pre_router_graphs() noexcept;
        void destroy_post_router_graphs() noexcept;
        bool run_stage(int32_t token_id, float* out_logits, int32_t* out_argmax, StageOutput& output,
                       StepProfile& prof, StageProfile& stage_prof, std::string* err);
        // Profile = true only with DSV41_WIN_STAGE_PROF > 0 (Windows): every profiler clock read, counter
        // and branch sits behind `if constexpr (Profile)`, so run_stage_impl<false> carries none of them.
        template <bool Profile>
        bool run_stage_impl(int32_t token_id, float* out_logits, int32_t* out_argmax, StageOutput& output,
                            StepProfile& prof, StageProfile& stage_prof, std::string* err);
        uint64_t host_topk_syncs_ = 0;               // compress_and_select D2H syncs (monotonic)
        std::vector<hipEvent_t> prof_post_done_;     // DSV41_WIN_STAGE_PROF>=2: one per layer (DisableTiming)
#ifdef _WIN32
        // DSV41_WIN_STAGE_PROF=3: [num_hidden_layers] coherent mapped probe slots (hipHostMalloc, freed in
        // ~GpuStage), their device alias, and per-layer host notes of what was probed this token.
        WinGpuProbeSlot* win_probe_host_ = nullptr;
        WinGpuProbeSlot* win_probe_dev_ = nullptr;
        uint32_t win_probe_seq_ = 0;                 // independent of sync_seq_
        struct WinProbeNote {
            int8_t pre = -1;                         // WinStageProfile::GpuPre of the probed graph, -1 = none
            bool post = false;                       // t_post_begin / t_post_end issued
            bool had_off = false;                    // the layer offloaded CPU experts to GPU 0
            bool layer_begin = false;                // t_layer_begin issued
            int8_t prev_done = -1;                   // layer l-1's post flag set before l's pre launch (1/0), -1 = n/a
        };
        std::vector<WinProbeNote> win_probe_note_;
#endif
        // DSV41_WIN_POST_KICK (Windows decode): extra hipStreamQuery flushes of stream_. Baseline = only the
        // query before the CPU experts; Early adds one right after the post-router expert enqueue on layers
        // with CPU experts; Lane adds one before the lane wait when the layer has no CPU experts; All kicks
        // after the post-router enqueue on every layer (plus the lane kick).
        enum class WinPostKick : uint8_t { Baseline, Early, Lane, All };
        WinPostKick win_post_kick_ = WinPostKick::Baseline;
        // DSV41_WIN_POST_GRAPH (Windows decode): Off = existing post-router graph policy. NoOff builds the
        // FFN graphs with DMA offload too and uses them on layers without offload and 2+ GPU experts;
        // Merged also runs same-stream merged DMA layers in the graph (D2D promotions still follow).
        // Bucket = Merged plus smaller-cap graphs (cap 2 and 4 below the full cap), so layers with few GPU
        // experts launch grid.y = 2 / 4 instead of active_k.
        enum class WinPostGraph : uint8_t { Off, NoOff, Merged, Bucket };
        WinPostGraph win_post_graph_ = WinPostGraph::Off;
        bool win_post_graph_merged_dma() const {
            return win_post_graph_ == WinPostGraph::Merged || win_post_graph_ == WinPostGraph::Bucket;
        }
        // DSV41_WIN_POST_DMA_OVERLAP (Windows decode, default 0 = unchanged; always 0 elsewhere). Applies to DMA
        // offload in the merge queue modes on layers with offloaded experts (layers without keep their path):
        // the Tier-2 H2D goes on pf_stream_ (event off_gu_done_[0] + flush query) and the layer runs eagerly,
        // 1: shared expert, wait, VRAM + offloaded experts in one batch, sum;
        // 2: shared expert + VRAM experts, wait, offloaded experts into their rows, one sum over all rows.
        int win_post_dma_overlap_ = 0;
        // DSV41_WIN_OUT_Q6 (Windows decode output head, Q6_K only; 0 = default dispatch, 1 = planar2,
        // 2 = wpr2 (wpr8<2,2>), 3 = wpr4 (wpr8<4,1>)).
        int win_out_q6_ = 0;
        // DSV41_WIN_OUT_CLOCK=1 (Windows decode): wall_clock64 probes before the output RMSNorm, between it and the
        // head GEMV, and after; read after the final stage sync and printed as [WinOutClock] averages.
        bool win_out_clock_ = false;
        HipBuffer win_out_clock_dev_;            // [3] uint64 timestamps
        HipPinnedBuffer win_out_clock_host_;     // [3] uint64, D2H copy queued before the final sync
        double win_out_clock_us_[2] = {};        // accumulated rmsnorm / head GEMV us
        int win_out_clock_n_ = 0;

        // Phase-7 Windows decode toggles (all default off = c6e732f behavior; always off elsewhere).
        // DSV41_WIN_PRIMARY_CHAIN=1: on a layer with CPU experts and a direct coherent y2, the next layer's Full
        // pre-router graph is enqueued behind a GPU gate (gpu_win_wait_host_u32) before the CPU experts run; the
        // host releases the gate with one release store once h_stage_y_ is final.
        // DSV41_WIN_OUTPUT_CHAIN=1: the same for the final layer's post flush + output RMSNorm + head GEMV.
        bool win_primary_chain_ = false;
        bool win_output_chain_ = false;
        // Phase-8 (Windows, default 0; both need DSV41_WIN_PRIMARY_CHAIN=1; always false elsewhere).
        // DSV41_WIN_PRIMARY_CHAIN_LANE=1: also chain layers without CPU experts whose y2 is the lane's coherent
        // h_lane_y_ (lane_y_host_dev_); the gate opens after the lane wait. DSV41_WIN_PRIMARY_CHAIN_NONE=1: also
        // chain layers without CPU or lane experts (no y2, no host producer): the next Full graph is enqueued at
        // once, without a gate. DSV41_WIN_OUTPUT_CHAIN stays on layers with CPU experts.
        bool win_primary_chain_lane_ = false;
        bool win_primary_chain_none_ = false;
        // Gate state in coherent mapped host memory (allocated lazily on the first chained decode, freed by
        // ~GpuStage through HipPinnedBuffer). y2_seq: host release counter; timed_out: set by the GPU gate.
        struct alignas(64) WinChainState {
            uint32_t y2_seq = 0;
            uint32_t timed_out = 0;
            uint32_t pad[14] = {};
        };
        HipPinnedBuffer win_chain_buf_;
        WinChainState* win_chain_host_ = nullptr;
        WinChainState* win_chain_dev_ = nullptr;
        uint32_t win_chain_seq_ = 0;              // last value the GPU gate waits for (monotonic)
        uint64_t win_chain_timeout_ticks_ = 0;    // 500 ms of wall_clock64()
        // DSV41_WIN_ZC_GRAPH=1: batched zero-copy offload layers (DSV41_WIN_OFFLOAD_MODE=zc) may take the
        // post-router graph (Tier-2 mapped pointers in the IqFfnJob).
        bool win_zc_graph_ = false;
        // DSV41_WIN_POST_DMA_GRAPH=1: DMA offload layers with resident GPU experts run as two graphs: res (shared +
        // resident experts) and, after the pf_stream_ H2D event, off (offloaded experts + the single row sum).
        bool win_post_dma_graph_ = false;
        // DSV41_WIN_DYN_NO_LANE_PROMO=1: decode does not request lane hits for promotion into GPU 0.
        bool win_dyn_no_lane_promo_ = false;
        // DSV41_WIN_DYN_DEMOTE=1: a resident expert evicted from GPU 0 by a decode promotion is requested into an
        // empty lane slot of its layer (Dsv41Engine::dyn_demote_to_lane, the lane's own stager / lane_pump).
        bool win_dyn_demote_ = false;

        size_t batch_scratch(bool allocate);
        void compress_and_select(int layer, int position, QueryState query, const CompressorRows& comp);
        bool run_batch(BatchTxn& txn, LogitsMode mode, BatchResult& result, StepProfile& prof,
                       std::string* err);
        void commit_batch(const BatchTxn& txn, int count);
        void launch_batch_experts(uint32_t layer, const BatchRoutes& routes,
                                  int tokens, int active_k, const float* host_x);
        BatchScratch batch_;
        PrefillScratch prefill_;
        size_t prefill_scratch(bool allocate);
        std::unique_ptr<PrefillStreamer> streamer_;
        // Streamed experts run on stream_aux_ (into prefill_.stream_y), concurrently with the resident
        // experts on stream_; ev_aux_start_ / ev_aux_done_ order them against stream_.
        hipStream_t stream_aux_ = nullptr;
        hipEvent_t ev_aux_start_ = nullptr;
        hipEvent_t ev_aux_done_ = nullptr;
        // Expert lane, WMMA prefill: x / y / job buffers alternate between two pass slots so the H2D of
        // x (lane_in_), the kernels (stream_) and the D2H of y (lane_out_) of neighbouring passes overlap.
        hipStream_t lane_in_ = nullptr, lane_out_ = nullptr;
        hipEvent_t lane_ev_in_[2] = {}, lane_ev_done_[2] = {}, lane_ev_out_[2] = {};
        // Windows prefill DSV41_WIN_PF_X_PIPE / DSV41_WIN_PF_LANE_EARLY (GPU 0, set up lazily by the first
        // run_prefill, after the expert cache is loaded, only when one of them is on): b.x -> host_x D2H per
        // 1 / 2 dense tiles on pf_x_copy_ (pf_x_ready_[tile] on stream_), pf_x_done_ after the last copy,
        // pf_x_batch_done_[p] once rows [0, end of lane pass p) are on the host. pf_x_copy_ is pf_stream_ when
        // that exists (idle during prefill; no extra queue), else a stream created here (pf_x_copy_owned_).
        // All events disable-timing; destroyed in ~GpuStage (the stream only when owned).
        void ensure_pf_x_pipe();
        hipStream_t pf_x_copy_ = nullptr;
        bool pf_x_copy_owned_ = false;
        std::vector<hipEvent_t> pf_x_ready_;
        hipEvent_t pf_x_done_ = nullptr;
        std::vector<hipEvent_t> pf_x_batch_done_;
        size_t stream_group_bytes() const;
        // Resident experts run with int8 WMMA during large prefill (prefill_wmma > 0, all layers supported).
        bool wmma_resident_ = false;
        bool wmma_layer(int layer) const;
        // Tokens per resident-expert pass (Q8_K x rows, h routes per kernel batch). GPU 0: the whole chunk;
        // the lane: min(prefill_capacity, lane tile), the tile 512 unless Windows DSV41_WIN_LANE_ROWS sets it.
        // Every lane workspace buffer (x/y pass slots, jobs, routes, Q8_K x/h, down_y, host spans) is sized
        // from this value in prefill_scratch().
        int wmma_rows() const;
        size_t wmma_host_span() const;
        // Windows prefill transport options of the lane's WMMA passes (both default off = FP32 x in / FP32 y out).
        // x_q8_stride != 0 (DSV41_WIN_PF_X_TRANSPORT): host_x holds packed Q8_K rows (gpu_quantize_q8k_packed layout)
        // of that many bytes; the pass copies them into its x slot and unpacks them instead of quantizing x.
        // y_bf16 (DSV41_WIN_PF_LANE_Y_BF16): the pass output goes to host_io as BF16 (uint16_t rows of hidden_size),
        // packed into the pass's x slot after the expert kernels.
        // Plain aggregate (no default member initializers, so `= {}` works as a default argument inside this class):
        // always value-initialize it, WmmaPassIo{} / WmmaPassIo{stride, bf16}.
        struct WmmaPassIo {
            size_t x_q8_stride;
            bool y_bf16;
        };
        // GPU 0 (tier 0): x of the chunk is quantized on stream_aux_ (begin_aux), output added to stream_y.
        // Lane (tier 1): x rows are copied from host_x per pass, output copied to host_io.
        // = begin_wmma_passes + enqueue_wmma_pass per wmma_rows() pass + finish_wmma_passes.
        void launch_wmma_experts(int layer, const PrefillRoutes& routes, int tokens, int active_k,
                                 const float* host_x, hipStream_t stream, WmmaPassIo io = {});
        // Pass-slot state of one layer's WMMA passes (lane pipelining: x / y / job slots in use).
        struct WmmaPassState {
            bool slot_used[2] = {false, false};
        };
        // Orders the passes after earlier work on `stream` (lane pipelining).
        void begin_wmma_passes(WmmaPassState& st, hipStream_t stream);
        // Pass `pass` = tokens [first, first + count) (first == pass * wmma_rows()); skipped (no slot use) when
        // it has no route of this tier. The routes of these tokens must be classified.
        void enqueue_wmma_pass(int layer, const PrefillRoutes& routes, int pass, int first, int count, int active_k,
                               const float* host_x, hipStream_t stream, WmmaPassState& st, WmmaPassIo io = {});
        // `stream` waits for the last D2H of each used slot (the caller's event then covers every pass).
        void finish_wmma_passes(const WmmaPassState& st, hipStream_t stream);
        // Starts stream_aux_ after the router output: zeroes stream_y and quantizes x to Q8_K rows (x_quantized:
        // the rows are already in stream_xq / xd / xs, written per dense tile with DSV41_WIN_PF_X_TRANSPORT).
        void begin_aux(int tokens, bool x_quantized = false);
        // CPU-tier experts of a layer to stream to this GPU, most routes first (may be empty). Windows
        // DSV41_WIN_PREFILL_PINNED_COST=1: pinned/staged transfer prices, most CPU ms saved per streamed ms first.
        std::vector<int32_t> choose_streamed(int layer, const PrefillRoutes& routes, int tokens, int active_k) const;
        // Queues the uploads of the route arrays and starts the streamer for `ids` (routes of expert i:
        // [route0[i], route0[i + 1]) in the pinned staging arrays).
        void start_streaming(int layer, const std::vector<int32_t>& ids, const std::vector<int>& route0,
                             const std::vector<uint8_t*>& promote, PrefillTimings& timings, PrefillProfile& prof);
        // Dynamic VRAM experts: streamed experts that replace weaker slots of the layer. Scores are the
        // dyn scores as they will be after this chunk (uses of all tiers). Maps them now (the copy from the
        // ring follows each group on stream_aux_, behind the resident kernels that may read the victims);
        // returns the slot address per streamed expert (nullptr = not promoted).
        std::vector<uint8_t*> plan_promotions(int layer, const PrefillRoutes& routes, int tokens, int active_k,
                                              const std::vector<int32_t>& ids);
        // Promotions of the current chunk (slot, global expert): unmapped again if the chunk fails, since
        // their copies may not have run.
        std::vector<std::pair<int, size_t>> chunk_promotions_;
        void drop_chunk_promotions();
        bool prefill_borrows_enabled() const;
        void borrow_prefill_slots();
        void return_prefill_slots();
        std::vector<double> prefill_scores(int layer, const PrefillRoutes& routes, int tokens, int active_k) const;
        std::vector<std::pair<int, uint32_t>> plan_prefill_warm(int layer, std::span<const double> score,
                                                               bool workspace) const;
        size_t warm_prefill_workspace();
        size_t warm_prefill_lane(int layer, std::span<const double> score);
        size_t stage_expert(uint32_t layer, uint32_t expert, uint8_t* dst) const;
        void upload_prefill_expert(int layer, int slot, uint32_t expert, const uint8_t* host, size_t bytes);
        hipEvent_t prefill_warm_done_ = nullptr;
        bool prefill_warm_pending_ = false;
        bool run_prefill(PrefillChunk& chunk, BatchResult& result, PrefillProfile* profile,
                         std::string* err);
        void commit_prefill(const PrefillChunk& chunk);
        void launch_prefill_experts(int layer, const PrefillRoutes& routes, int tokens,
                                    int active_k, const float* host_x);

        Dsv41Engine& engine_;
        HipDeviceInfo info;
        size_t reserve_bytes;
        int tier = 0;          // index of this expert cache in Dsv41Engine::dyn_pending_ marks
        bool lane = false;     // expert mode GPU 1: experts only, no dense weights or caches
        bool reserve_warned_ = false;
        size_t fixed_bytes = 0;
        int first_layer = 0;
        int end_layer = 0;
        hipStream_t stream_ = nullptr;
        hipEvent_t ev_sync_ = nullptr;
#ifdef _WIN32
        WinVramBudget win_budget_;
#elif defined(__linux__)
        LinuxVramBudget linux_budget_;
#endif
        HipBuffer dense_slab_;
        HipBuffer boundary_;
        double vram_upload_ms_ = 0.0;

        // RoPE frequency tables on GPU (F32[rope_dim/2])
        HipBuffer d_freqs_win_;
        HipBuffer d_freqs_comp_;

        // KV / Window / Compressor / Indexer caches on GPU (window F32; compressed KV and Indexer keys packed 4-bit)
        HipBuffer d_win_kv_;              // [num_layers, sliding_window, head_dim]
        std::vector<HipBuffer> d_comp_pair_ck_, d_comp_pair_cg_; // Per owned ratio-2 source
        std::vector<HipBuffer> d_ckv_;    // per kv_src_idx: max_comp_len NVFP4 rows of ckv_row_bytes(head_dim)
        std::vector<HipBuffer> d_ik_;     // per kv_src_idx: max_comp_len MXFP4 rows of ik_row_bytes(index_head_dim)

        // Activation scratch buffers on GPU
        HipBuffer d_h_a_, d_h_b_;         // [4, 5120] ping-pong
        HipBuffer d_hc_mix_tmp_;          // [32] F32 scratch for mHC mix dots
        HipBuffer d_hc_fuse_;             // gpu_hc_fused partials + ticket counter (zeroed once)
        HipBuffer d_tickets_;             // [16] uint last-block tickets for fused kernels (self-resetting)
        HipBuffer d_pre_cur_, d_pre_next_;// [4]
        HipBuffer d_post_, d_comb_;       // [4], [16]
        HipBuffer d_x_;                   // [5120]
        HipBuffer d_q_r_;                 // [1280]
        HipBuffer d_q_;                   // [64 * 512]
        HipBuffer d_kv_tmp_;              // [512]
        HipBuffer d_latent_;              // [512]
        HipBuffer d_iq_;                  // [32 * 128]
        HipBuffer d_iw_;                  // [32]
        HipBuffer d_ix_scores_;           // [max_context]
        HipBuffer d_ix_pos_;              // [max_context]
        HipBuffer d_topk_idx_;            // [index_topk]
        HipBuffer d_cand_blocks_;         // [candidate_topk_blocks]
        HipBuffer d_attn_o_;              // [64 * 512]
        HipBuffer d_oa_;                  // [8 * 1024]
        HipBuffer d_y_;                   // [5120]
        HipBuffer d_y_routed_;            // [5120]
        HipBuffer d_router_logits_;       // [384]
        HipBuffer d_pregate_logits_;      // [2 * 384] DSV41_PREGATE_TRACE: next-layer router logits
        HipBuffer d_router_idx_;          // [6]
        HipBuffer d_router_w_;            // [6]
        HipBuffer d_sh_g_, d_sh_u_, d_sh_act_; // [2304]
        HipBuffer d_exp_act_, d_exp_y_;   // decode expert batch: [16 * 2304], [17 * 5120]
        HipBuffer d_eg_in_, d_eg_kv_;     // [6144], [5 * 5120]
        HipBuffer d_logits_;              // [vocab_size]
        HipBuffer d_argmax_;              // [1] int32

        // Small pinned host staging buffers (WDDM-safe, < 1 MiB total)
        HipPinnedBuffer h_stage_x_;       // [5120] F32
        HipPinnedBuffer h_stage_y_;       // [5120] F32
        HipPinnedBuffer h_sync_flag_;     // [1] uint32 coherent host-visible completion counter
        uint32_t* sync_flag_dev_ = nullptr;
        uint32_t sync_seq_ = 0;
        enum class PreRouterPart { Full, Tail };
        struct PreRouterGraph {
            hipGraphExec_t exec = nullptr;
            PreRouterPart part = PreRouterPart::Full;
        };
        HipPinnedBuffer h_decode_state_;
        const DecodeState* d_decode_state_ = nullptr;
        std::vector<PreRouterGraph> pre_router_graphs_;
        bool pre_router_graph_ready_ = false;
        bool pre_router_graph_attempted_ = false;
        struct PostRouterGraph {
            hipGraphExec_t exec = nullptr;
            int cap = 0;
        };
        HipPinnedBuffer h_ffn_job_;
        const IqFfnJob* ffn_job_host_dev_ = nullptr;
        HipBuffer d_ffn_job_;
        std::vector<PostRouterGraph> post_router_graphs_;
        // DSV41_WIN_POST_GRAPH=bucket only (empty otherwise): per layer, the cap-2 and cap-4 graphs when
        // smaller than the layer's full cap, ascending by cap (exec == nullptr when not captured).
        static constexpr int kPostGraphBuckets = 2;
        static constexpr int kPostGraphBucketCaps[kPostGraphBuckets] = {2, 4};
        std::vector<std::array<PostRouterGraph, kPostGraphBuckets>> post_router_bucket_graphs_;
        // DSV41_WIN_POST_DMA_GRAPH only (empty otherwise): per layer, the res / off halves. Their jobs are the second
        // IqFfnJob of h_ffn_job_ / d_ffn_job_ (res uses the first), both with count = all GPU experts and null
        // entries for the other half, so rows and the final sum match the single merged graph.
        struct PostSplitGraph {
            hipGraphExec_t res = nullptr;
            hipGraphExec_t off = nullptr;
        };
        std::vector<PostSplitGraph> post_split_graphs_;
        bool post_router_graph_ready_ = false;
        bool post_router_graph_attempted_ = false;
        HipPinnedBuffer h_stage_eg_[2];   // [6144] F32 per Engram layer (L1, L14) for async prefetch
        HipPinnedBuffer h_stage_ridx_;    // [6] int32
        HipPinnedBuffer h_stage_rw_;      // [6] F32
        HipPinnedBuffer h_lane_y_;        // expert lane output [5120] F32 (portable, mapped)
        bool lane_y_coherent_mapped_ = false;
        // Expert lane: device addresses of GPU 0's h_stage_x_ and of h_lane_y_. The lane moves x and
        // y with copy kernels so they never wait behind expert uploads on the DMA engines.
        const float* lane_x_dev_ = nullptr;
        float* lane_y_dev_ = nullptr;
        std::unique_ptr<IqLaneChain> lane_chain_;

        // Host scratch for indexer top-k selection when n_comp > 512
        HipPinnedBuffer h_ix_scores_;
        HipPinnedBuffer h_ix_pos_;
        HipPinnedBuffer h_topk_;
        HipPinnedBuffer h_cand_blocks_;
        int cur_n_cand_ = 0;

        GpuIqTables gpu_iq_tables_;
        // Expert memory: one slab, or in expert mode one chunk per round (slot r of every layer;
        // Windows DSV41_WIN_CACHE_CHUNK_LAYERS splits a round into layer groups) so VRAM pressure
        // can release part of the cache.
        std::vector<HipBuffer> expert_chunks_;
        std::vector<std::vector<size_t>> static_chunk_experts_; // global expert indices per chunk when !dyn_
        size_t expert_bytes_ = 0;
        // Device address of [layer * n_routed_experts + exp_id], or nullptr if not in this cache.
        std::vector<uint8_t*> vram_exp_ptr_;
        size_t num_vram_experts_ = 0;

        // Dynamic VRAM expert cache (vram_dynamic): per-layer slots, reused only within a layer.
        bool dyn_ = false;
        ExpertSlots dyn_slots_;
        std::vector<uint8_t*> dyn_slot_ptr_;   // [total slots] device address
        std::vector<int> dyn_slot_chunk_;      // [total slots] index into expert_chunks_, -1 for prefill storage
        std::vector<std::pair<uint32_t, int>> prefill_slots_;
        bool prefill_lease_ = false;
        int dyn_tok_requests_ = 0;
        int dyn_max_requests_ = 0;
        // Deferred uploads run on upload_stream_ and are published once complete.
        bool defer_upload_ = false;
        struct Upload {
            int slot = -1;
            size_t expert = 0;
            hipEvent_t start = nullptr;
            hipEvent_t done = nullptr;
        };
        std::vector<Upload> uploads_;
        struct PacedUpload {
            int slot = -1;
            size_t expert = 0;
            ExpertStager::Ready staged;
            size_t sent = 0;
        } paced_;
        hipEvent_t lane_upload_done_ = nullptr;
        hipStream_t upload_stream_ = nullptr;
        hipEvent_t upload_gate_ = nullptr;
        std::unique_ptr<ExpertStager> stager_;
        // max_jobs > 0: commit at most that many staged H2D uploads; the rest stay queued in the
        // stager (pending marks kept) for a later call. 0 = drain everything ready (legacy).
        // demote (decode, DSV41_WIN_DYN_DEMOTE): evicted residents are offered to an empty lane slot.
        int dyn_commit_ready(int max_jobs = 0, bool demote = false);
        int win_promo_max_jobs_ = 0;           // DSV41_WIN_PROMOTION_MAX_JOBS (Windows decode), 0 = unlimited
        // DSV41_WIN_PROMO_SLACK=1 (Windows decode, default on; =0 restores the n_cpu >= 1 rule): mid-stage
        // staged H2D commits only on layers with n_cpu >= win_promo_min_cpu_ (longer CPU window); ready
        // uploads stay queued for the next eligible layer or the stage-end commit. D2D promotion is unaffected.
        bool win_promo_slack_ = false;
        // DSV41_WIN_PROMO_MIN_CPU (Windows decode): minimum CPU experts for a mid-stage H2D commit
        // (default 2 with promo slack, else 1; clamped to >= 1).
        int win_promo_min_cpu_ = 1;
        // DSV41_WIN_VRAM_TRACE=1: one [VramTrace] line (HIP free, DXGI budget/usage) per call; no-op otherwise.
        void vram_trace(const char* phase) noexcept;
        int dyn_publish_uploads();
        // Next staged promotion to commit: TokenEpoch pops the oldest request of token <= t - lag (waiting for
        // the worker), Async whatever is ready.
        bool dyn_pop(ExpertStager::Ready& r);
        // reset(KvAndScores / Full): finishes uploads in flight, drops staged requests and pending marks.
        void dyn_quiesce();
        // reset(Full): uploads the init-time owner of every slot that differs from it. Returns the slots written.
        size_t dyn_restore(const std::vector<int32_t>& owners, size_t max_bytes);
        bool has_free_upload() const;
        void write_pregate_record(int l, const int32_t* all_idx, int active_k, const bool* skip,
                                  const GpuStage* lane);

        // Pre-gating prefetch (EngineOptions::prefetch). Slots form prefetch_ahead + 1 groups, one per
        // target layer modulo the group count, so a group is rewritten only after the layer that last
        // read it has finished (the router sync of a later layer orders it).
        struct PrefetchSlot {
            int32_t layer = -1;
            int32_t expert = -1;
            hipEvent_t done = nullptr;
        };
        static constexpr int kPfTop = 12;   // predicted ids per look-ahead layer
        std::vector<PrefetchSlot> pf_slots_;
        std::vector<uint8_t*> pf_slot_ptr_;
        HipBuffer d_pf_slots_;
        HipBuffer d_pf_idx_, d_pf_w_;
        HipPinnedBuffer h_pf_idx_;
        hipStream_t pf_stream_ = nullptr;
        hipEvent_t pf_ready_ = nullptr;
        int pf_groups_ = 0;
        int pf_group_slots_ = 0;
        int pf_dist_ = 2;
        // With prefetch on, the decode loop's small host transfers run as copy kernels through mapped
        // host memory: on the copy engines they would queue behind multi-MiB prefetch copies.
        float* x_host_dev_ = nullptr;          // h_stage_x_ (GPU-visible)
        const float* y_host_dev_ = nullptr;    // h_stage_y_
        bool stage_y_coherent_mapped_ = false;
        const float* lane_y_host_dev_ = nullptr; // the lane's h_lane_y_, as seen from this GPU
        int32_t* pf_idx_host_dev_ = nullptr;   // h_pf_idx_
        size_t prefetch_scratch(bool allocate);
        // CPU-miss offload slots (EngineOptions::offload_now): rewritten each layer; the router sync
        // of the next layer orders them after this layer's readers.
        HipBuffer d_off_slots_;
        size_t off_slot_bytes_ = 0;
        int off_n_ = 0;
        static constexpr int kMaxOffloadSlots = 8;
        hipEvent_t off_gu_done_[kMaxOffloadSlots] = {};
        hipEvent_t off_dn_done_[kMaxOffloadSlots] = {};
        // Windows Tier-2 pinned hot expert pool (single-GPU 8 GiB slabs via hipHostRegisterMapped).
        std::vector<os::LargePageAlloc> zc_slabs_;
        std::vector<const uint8_t*> zc_exp_dev_;   // [L * E] device-mapped base of [gate|up|down]
        std::vector<const uint8_t*> zc_exp_host_;  // [L * E] host base of [gate|up|down]
        bool win_offload_dma_ = false;             // true: contiguous pf_stream_ DMA + D2D promote; false: batched ZC
        // DSV41_WIN_DMA_QUEUE (DMA offload only). Dual: H2D on pf_stream_ + event + flush query (default).
        // DualNoPfQuery: Dual without the pf_stream_ flush query. Same: H2D on stream_, no cross-queue events.
        // *Merge: VRAM and DMA experts run in one batched launch after the shared expert.
        enum class WinDmaQueue : uint8_t { Dual, DualNoPfQuery, Same, DualMerge, SameMerge };
        WinDmaQueue win_dma_queue_ = WinDmaQueue::Dual;
        bool win_dma_same_stream() const {
            return win_dma_queue_ == WinDmaQueue::Same || win_dma_queue_ == WinDmaQueue::SameMerge;
        }
        bool win_dma_merge() const {
            return win_dma_queue_ == WinDmaQueue::DualMerge || win_dma_queue_ == WinDmaQueue::SameMerge;
        }
        int win_offload_keep_ = 3;                 // minimum experts kept on CPU per layer (DSV41_WIN_OFFLOAD_KEEP)
        // DSV41_WIN_OFFLOAD_RULE (Tier-2 offload target per layer, Windows):
        //   Win:         n_cpu<=keep ? 0 : (n_cpu<=4 ? 1 : min(2, n_cpu-keep))   (default)
        //   Balanced:    n_cpu<=3 ? 0 : (n_cpu<=5 ? 1 : 2), capped by off_n_ and n_cpu-keep
        //   BalancedGpu: Balanced, but 0 when n_cpu==4 and GPU 0 already runs >= 2 experts (lane excluded)
        //   Linux:       (n_gpu<=1) ? ceil(n_cpu/2) : floor(n_cpu/2)
        enum class WinOffloadRule : uint8_t { Win, Balanced, BalancedGpu, Linux };
        WinOffloadRule win_offload_rule_ = WinOffloadRule::Win;
        static const char* win_offload_rule_name(WinOffloadRule r) {
            switch (r) {
            case WinOffloadRule::Balanced: return "balanced";
            case WinOffloadRule::BalancedGpu: return "balanced_gpu";
            case WinOffloadRule::Linux: return "linux";
            default: return "win";
            }
        }
        void pf_predict(int l);
        void pf_issue(int l, int budget, const GpuStage* lane, StepProfile& prof);
        int pf_find(int l, int32_t e) const;
    };

    bool advance_token(int32_t token_id, float* logits, bool compute_logits, StepProfile* prof,
                       std::string* err, int32_t* argmax);
    bool execute_batch(std::span<const int32_t> tokens, LogitsMode mode, BatchResult& result,
                       VerifyResult* verify, StepProfile* prof, std::string* err,
                       std::vector<float>* last_logits = nullptr);
    bool execute_prefill(std::span<const int32_t> tokens, bool last, BatchResult& result,
                         PrefillProfile* profile, std::string* err);
    int prefill_tile() const { return std::min(opts_.prefill_capacity, opts_.prefill_tile); }
    bool large_prefill_enabled() const {
        return compute_stages_ == 1 && opts_.prefill_capacity > kMaxTokenBatch;
    }
    bool valid_batch(std::span<const int32_t> tokens, std::string* err) const;
    bool step_to(int keep);
    template <class F> void each_window_buffer(F&& body) const;

    bool init_impl(const std::string& model_path, std::string* err);
    void shutdown() noexcept;
    bool load_dense_weights(std::string* err);
    bool load_expert_layout(std::string* err);
    // Windows: with DSV41_WIN_ENGRAM_QD > 0 the uncached rows (2+) are read in one overlapped batch;
    // the dequantized rows and cache inserts are bit-identical to the serial path.
    bool lookup_engram_rows(int engram_li, size_t pos, float* dst_6144, std::string* err,
                            EngramCache* pending = nullptr);
    // Persistent decode Engram worker (replaces the per-token std::async). engram_submit queues the rows of
    // Engram layers 0..n_jobs-1 (L1 first, then L14 right after it) for position pos into dst[job]; the
    // worker reads engram_row_cache_ only and stages new rows in pending_engram_rows_, which the caller
    // thread merges into engram_row_cache_ once the batch is idle (engram_wait of the last job or
    // engram_drain). Returns false (caller looks up inline) when the worker is not running.
    bool engram_submit(size_t pos, float* const* dst, int n_jobs);
    // Waits for job `job` of the current batch; err gets its error message on failure.
    bool engram_wait(int job, std::string* err);
    // Waits for the whole batch and merges its staged rows (no-op when idle).
    void engram_drain() noexcept;
    void engram_merge_pending() noexcept;
    void start_engram_worker();
    void stop_engram_worker() noexcept;
    void engram_worker_loop();
    // Rows of positions base..base+n-1 (dst rows of dst_stride floats); same values as
    // lookup_engram_rows, with the uncached table rows read by `threads` threads.
    bool lookup_engram_batch(int engram_li, size_t base, int n, float* dst, size_t dst_stride, int threads,
                             std::string* err, EngramCache* pending);
    void start_expert_warmup();
    void init_transfer();
    void transfer_boundary(const StageOutput& output, StepProfile& prof);
    static constexpr size_t kPrefillLaneHeadroom = 256 * kMiB;
    void check_vram_reserve(GpuStage& stage, size_t headroom = 0);

    // Promotion state shared by all expert caches: decayed use counts and pending marks (tier + 1).
    // An expert is resident in at most one cache, and pending in at most one.
    void dyn_begin_token();
    void dyn_note_use(uint32_t l, const int32_t* idx, int k);
    // Requests promotions of experts idx[0..n) into tiers[0..n_tiers) (fastest first): CPU experts
    // into any tier, or expert lane hits into GPU 0 alone (they leave the lane once mapped there).
    // `tokens`: tokens whose requests are issued together (a verified batch), so the staging queue
    // can hold a per-token budget for each of them.
    void dyn_request(uint32_t l, const int32_t* idx, int n, GpuStage* const* tiers, int n_tiers,
                     int tokens = 1);
    // Unmaps expert gi from every cache except `keep` (its slot there becomes empty).
    void drop_from_other_tiers(size_t gi, const GpuStage* keep);
    // DSV41_WIN_DYN_DEMOTE (expert mode): requests `expert` of layer l, just evicted from GPU 0, into the lane
    // through the lane's stager (pending mark + lane_pump upload) when the lane has an empty slot in layer l,
    // a request budget left, and the expert is neither resident nor pending anywhere. No-op otherwise.
    void dyn_demote_to_lane(uint32_t l, int32_t expert);
    void dyn_clear_pending(int tier);
    bool resident_anywhere(size_t gi) const;
    std::vector<float> dyn_score_;         // [L * E] decayed use counts (scaled by dyn_inc_)
    std::vector<uint8_t> dyn_pending_;     // [L * E] 0, or tier + 1 of a requested promotion
    float dyn_inc_ = 1.0f;

    // PlacementPublish::TokenEpoch. epoch_token_ counts dyn_begin_token() calls (decode tokens, batch and prefill
    // rows); a promotion requested at token r is committed / published no earlier than token r + placement_lag.
    int64_t epoch_token_ = 0;
    int64_t epoch_cutoff() const { return epoch_token_ - opts_.placement_lag; }
    // Waits for `ev` when it is not complete yet, charging the wait to epoch_stats_.
    void epoch_wait_event(hipEvent_t ev);
    void epoch_note_wait(double ms, uint64_t waits);
    EpochStats epoch_stats_{};
    // Promotion state at the end of init (reset(KvAndScores / Full)).
    struct PlacementSnapshot {
        bool valid = false;
        std::vector<float> score;
        float inc = 1.0f;
        int64_t token = 0;
        std::array<std::vector<int32_t>, 2> owners;  // per stage: dyn slot owners
    } placement_snapshot_;
    void take_placement_snapshot();

    std::FILE* route_trace_ = nullptr;
    std::FILE* pregate_trace_ = nullptr;  // DSV41_PREGATE_TRACE (HW_SQUEEZE_DESIGN P0-1)
    int win_stage_prof_ = 0;              // DSV41_WIN_STAGE_PROF (Windows): 0 off, 1 host phases, 2 + GPU probe,
                                          // 3 + coherent flag / wall_clock64 probes
    WinStageProfile win_prof_;
    int win_wall_clock_khz_raw_ = 0;      // hipDeviceAttributeWallClockRate as queried (level 3)
    double win_wall_clock_khz_ = 100000.0;
    std::vector<void*> pf_host_regs_;     // hipHostRegister ranges of the expert mapping (prefetch)
    static constexpr int kPregateTop = 16;    // predicted ids recorded per look-ahead layer
    static constexpr int kPregateAhead = 2;   // look-ahead layers (l + 1, l + 2)
    std::thread warm_thread_;
    std::atomic<bool> warm_stop_{false};

#ifdef _WIN32
    // Windows Tier-2.5 CPU RAM expert pool: ordinary private committed 4 KiB pages (never HIP-registered,
    // never device-mapped, never passed to a direct H2D copy). cpu_exp_host_ is the combined CPU-readable
    // [L * E] table (Tier-2 host pointers + Tier-2.5 pointers) published to CpuExperts::set_pinned_pool();
    // immutable after publication. Tier-2.5 pointers never enter GpuStage::zc_exp_host_ / zc_exp_dev_.
    std::vector<os::LargePageAlloc> cpu_exp_slabs_;
    std::vector<const uint8_t*> cpu_exp_host_;
    size_t cpu_exp_bytes_ = 0;   // allocated bytes of cpu_exp_slabs_
    size_t cpu_exp_count_ = 0;   // Tier-2.5 experts (not counting Tier-2 copies in cpu_exp_host_)
    // DSV41_ENGRAM_CACHE_MIB estimate (payload + per-row overhead) that sets engram_cache_max_rows_; also the
    // future_cache term of the Tier-2.5 and warm-up RAM reserves.
    size_t engram_cache_budget_bytes_ = 0;

    void init_win_cpu_expert_pool();
    void lock_win_cpu_expert_pool(size_t large_slabs);
#endif
    // Engram row cache limit (main cache + pending rows of one lookup batch). Linux keeps 262144 rows;
    // Windows recomputes it from DSV41_ENGRAM_CACHE_MIB at init. 0 disables the cache.
    size_t engram_cache_max_rows_ = 262144;

    EngineOptions opts_{};
    GgufModel gguf_;
    DeepSeekV41Config cfg_;
    std::vector<LayerGpuWeights> layers_;
    GpuTensorView output_norm_;
    GpuTensorView output_head_;

    // Embedding kept on CPU (0.65 GiB) to preserve VRAM for hot experts
    std::vector<uint8_t> embed_ram_;
    GgmlType embed_type_ = GgmlType::Q8_0;
    size_t embed_row_bytes_ = 0;

    // Engram Q5_K tensor ref + small row cache
    const GgufTensorInfo* ple_tensor_ = nullptr;
    size_t ple_row_bytes_ = 0;
    EngramCache engram_row_cache_;
#ifdef _WIN32
    int win_engram_qd_ = 16;              // DSV41_WIN_ENGRAM_QD: overlapped reads in flight, 0 = serial reads
    // DSV41_EXP_PRUNE_FINAL_CPU_ONLY=1 (prefill, default 0): the tail skip runs after choose_streamed, on the routes
    // still on the CPU (tier 2), without renormalization.
    bool win_prune_final_cpu_only_ = false;
#endif

    // Persistent Engram worker state (guarded by engram_mu_, except pending_engram_rows_: written by the
    // worker while a batch runs, read / merged by the caller thread only when the batch is idle).
    std::thread engram_thread_;
    std::mutex engram_mu_;
    std::condition_variable engram_job_cv_;   // batch posted or stop requested
    std::condition_variable engram_done_cv_;  // a job finished
    bool engram_stop_ = false;
    int engram_jobs_ = 0;                     // jobs of the current batch
    int engram_done_ = 0;                     // finished jobs of the current batch (idle: done >= jobs)
    size_t engram_pos_ = 0;
    std::array<float*, 2> engram_dst_{};
    std::array<bool, 2> engram_ok_{};
    std::array<std::string, 2> engram_err_{};
    EngramCache pending_engram_rows_;

    // Sequence state
    int pos_ = 0;
    std::vector<int32_t> comp_history_;

    // CPU routed experts evaluator
    std::unique_ptr<CpuExperts> cpu_experts_;

    struct LayerExpertLayout {
        GgmlType gate_type = GgmlType::UNKNOWN;
        GgmlType up_type   = GgmlType::UNKNOWN;
        GgmlType down_type = GgmlType::UNKNOWN;
        size_t gate_bytes = 0;
        size_t up_bytes   = 0;
        size_t down_bytes = 0;
        const GgufTensorInfo* gate_t = nullptr;
        const GgufTensorInfo* up_t   = nullptr;
        const GgufTensorInfo* down_t = nullptr;
    };
    std::vector<LayerExpertLayout> exp_layout_;

    std::array<std::unique_ptr<GpuStage>, 2> stages_;
    int stage_count_ = 0;
    int compute_stages_ = 0;   // stages that run layers (expert mode: GPU 0 only)
    bool expert_mode_ = false;
    bool ready_ = false;
    SplitPlan split_;
    HipPinnedBuffer boundary_host_;
    bool use_peer_ = false;
    bool owns_peer_access_ = false;
};

} // namespace dsv41
