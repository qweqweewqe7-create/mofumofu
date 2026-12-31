// Gemma 4 26B A4B single-GPU engine (RDNA4). See config.hpp for the layer math and backend.hpp for the modes.
#include "block_experts.hpp"
#include "backend.hpp"
#include "kernels.hpp"

#include "../gemma4/kernels_blocks.hpp"
#include "../gemma4/gguf.hpp"
#include "../gemma4/kernels_fast.hpp"
#include "../gemma4/kernels_ref.hpp"

#include <unordered_map>
#include <unordered_set>
#include <hip/hip_runtime.h>
#include <rdna4/autotuner.hpp>
#include <rdna4/load_phases.hpp>
#include <rdna4/runtime/autotune_timer.hpp>
#include <rdna4/runtime/device_clear.hpp>
#include <rdna4/runtime/image_batch.hpp>
#include <rdna4/runtime/stream_done.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace g4moe {
namespace {
using g4::block_q8_1;
using g4::GGMLType;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

__global__ void k_signal_route_flag(int32_t* flag, int32_t val) {
    __threadfence_system();
    *flag = val;
}

constexpr unsigned kMaxCompact = 1024;
constexpr std::size_t prompt_tables_bytes() { return std::size_t(30) * 8 * 128 * sizeof(std::uint64_t); } // Up to 8 rounds a layer.
struct DeviceCompact {
    gpu::CompactArgmax argmax;
    rdna4::LogitCandidate entries[kMaxCompact];
};
struct HostCompact {
    unsigned count;
    int nonfinite;
    float omitted_logit_upper;
    bool bounded_tail;
    unsigned long long tail_lower, tail_upper;
    rdna4::LogitCandidate entries[kMaxCompact];
};

__device__ float nextdown_f32(float x) {
    if (!(x == x) || x == -INFINITY) return x;
    if (x == 0.0f) return __uint_as_float(0x80000001u);
    unsigned u = __float_as_uint(x);
    u = x > 0.0f ? (u - 1u) : (u + 1u);
    return __uint_as_float(u);
}

__device__ int floor_small(double v) {
    const int i = int(v);
    return double(i) > v ? i - 1 : i;
}

__device__ int ceil_small(double v) {
    const int i = int(v);
    return double(i) < v ? i + 1 : i;
}

__device__ float compact_cut(float max, double offset) {
    const double cut = double(max) + offset;
    return cut < -FLT_MAX ? -INFINITY : nextdown_f32(float(cut));
}

__device__ bool can_bound_tail(float max, double inv_temp) {
    // Bound the absolute difference from separately scaling the two logits on
    // the CPU. For gaps near [-38, -20] the error is under 1e-5 in this range.
    const double a = double(max);
    return inv_temp > 0 && (a < 0.0 ? -a : a) * inv_temp <= 1e9;
}

template<bool BoundTail>
__global__ void k_compact_logits(const float* logits, int n, double offset, double inv_temp, DeviceCompact* out) {
    if (out->argmax.nonfinite) return;
    const float max = out->argmax.max_logit;
    const float cut = compact_cut(max, offset);
    const bool bounded = BoundTail && can_bound_tail(max, inv_temp);
    const unsigned lane = threadIdx.x & 31;
    unsigned long long lower = 0, upper = 0;
    for (int base = blockIdx.x * blockDim.x; base < n; base += gridDim.x * blockDim.x) {
        const int id = base + threadIdx.x;
        const float logit = id < n ? logits[id] : -INFINITY;
        if (bounded && id < n && logit < cut) {
            const double gap = (double(logit) - double(max)) * inv_temp;
            if (gap >= -38.00001) {
                // Enclose exp(gap) between powers of two. Fixed-point addition
                // preserves both bounds independent of the GPU reduction order.
                const double exponent = gap * 0x1.71547652b82fep+0; // log2(e)
                upper += 1ull << (60 + ceil_small(exponent + 0.0001));
                if (gap >= -37.99999)
                    lower += 1ull << (60 + floor_small(exponent - 0.0001));
            }
        }
        const unsigned mask = unsigned(__ballot(id < n && logit >= cut));
        if (!mask) continue;
        const unsigned leader = __ffs(mask) - 1;
        unsigned start = 0;
        if (lane == leader) start = atomicAdd(&out->argmax.count, __popc(mask));
        start = __shfl(start, leader, 32);
        const unsigned bit = 1u << lane;
        const unsigned slot = start + __popc(mask & (bit - 1));
        if ((mask & bit) && slot < kMaxCompact) out->entries[slot] = {id, logit};
    }
    if (bounded) {
        for (unsigned step = 16; step; step >>= 1) {
            lower += __shfl_down(lower, step, 32);
            upper += __shfl_down(upper, step, 32);
        }
        if (lane == 0 && upper) {
            atomicAdd(&out->argmax.tail_lower, lower);
            atomicAdd(&out->argmax.tail_upper, upper);
        }
    }
}

__global__ void k_publish_compact(const DeviceCompact* in, double offset, double inv_temp, HostCompact* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto argmax = in->argmax;
    if (i == 0) {
        out->count = argmax.count;
        out->nonfinite = argmax.nonfinite;
        out->omitted_logit_upper = nextdown_f32(compact_cut(argmax.max_logit, offset));
        out->bounded_tail = can_bound_tail(argmax.max_logit, inv_temp);
        out->tail_lower = argmax.tail_lower;
        out->tail_upper = argmax.tail_upper;
    }
    if (argmax.count <= kMaxCompact && i < argmax.count) out->entries[i] = in->entries[i];
}

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess)
        throw std::runtime_error(std::string("HIP ") + what + ": " + hipGetErrorString(e));
}
#define HIP_OK(expr) hip_ok((expr), #expr)

struct DevBuf {
    void* p = nullptr;
    std::size_t bytes = 0;
};

struct Layer {
    bool q4_qkv = false, q4_shared = false, q4_routed = false;
    void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    void *gate = nullptr, *up = nullptr, *down = nullptr;
    float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr;
    float *post1 = nullptr, *pre2 = nullptr, *post2 = nullptr, *post = nullptr, *out_scale = nullptr;
    float *router = nullptr, *router_scale = nullptr, *down_scale = nullptr, *rope_freqs = nullptr;
    void *exp_gate_up = nullptr, *exp_down = nullptr; // [slots][...] resident experts
    int *table = nullptr;                             // [n_expert] -> slot or -1
    int slots = 0;                                    // resident experts (0 = CPU-only routed experts)
    std::size_t gate_up_stride = 0, down_stride = 0;  // Between slots, in blocks (Q4_0) or bytes (others)
    int8_t *k_qs = nullptr, *v_qs = nullptr;
    uint16_t *k_d = nullptr, *v_d = nullptr;
    int cap = 0;
};

struct StepArgs {
    int32_t tokens[kMaxDecodeRows], positions[kMaxDecodeRows], kv_max_pos;
};

struct DecodeGraph {
    hipGraphExec_t exec = nullptr;
    int split_key = 0;
};

struct DraftLayer {
    void *wq = nullptr, *wo = nullptr;
    void *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;
    float *attn_norm = nullptr, *attn_q_norm = nullptr, *attn_post_norm = nullptr;
    float *ffn_norm = nullptr, *ffn_post_norm = nullptr, *out_scale = nullptr, *rope_freqs = nullptr;
    int n_head_q = 16, n_head_kv = 8, head_dim = 256, d_ff = 8192, kv_source = 28;
    bool is_swa = true, k_eq_v = false;
    float rope_base = 10000.0f;
};

struct DraftState {
    bool loaded = false;
    int n_layer = 0, n_embd = 1024, n_embd_backbone = 2816, n_vocab = 262144, n_swa = 1024;
    float eps = 1e-6f;
    void *pre_proj = nullptr, *post_proj = nullptr, *output = nullptr;
    float *output_norm = nullptr;
    std::vector<DraftLayer> layers;
    float *d_emb = nullptr, *d_xh = nullptr, *d_x = nullptr, *d_norm = nullptr;
    float *d_q = nullptr, *d_att = nullptr, *d_proj = nullptr, *d_ff_gate = nullptr, *d_ff_up = nullptr;
    float *d_h_cur = nullptr;
    block_q8_1 *d_q8 = nullptr;
    Bytes vram_bytes = 0;
};

class EngineImpl final : public Engine {
public:
    explicit EngineImpl(const Options& o) : opt_(o) {}
    ~EngineImpl() override { release(); }

    void load();
    int vocab() const override { return cfg().n_vocab; }
    unsigned context() const override { return opt_.context; }
    unsigned batch() const override { return opt_.batch; }
    const LoadReport& report() const override { return report_; }
    // Misses came from RAM through the cache, or ran on the CPU without it.
    rdna4::ExpertCacheStats expert_cache_stats() const override {
        return {.hits = routes_ - misses_, .misses = misses_, .cpu_fallbacks = cpu_routes_, .valid = true};
    }
    void reset() override;
    void rewind(int new_pos) override;
    unsigned swa_window() const override { return unsigned(cfg().n_swa); }
    unsigned swa_ring_cap() const override {
        return std::min(opt_.context, swa_window() + std::max(opt_.batch, unsigned(kMaxDecodeRows)));
    }
    bool can_rewind_draft() const override {
        // A draft reading a wider (or unbounded) window is outside the target's ring guarantee.
        return !draft_.loaded || (draft_.n_swa > 0 && draft_.n_swa <= cfg().n_swa);
    }
    void forward(const std::int32_t* tokens, int n, int pos, float* logits, std::int32_t* argmax,
                 std::span<const rdna4::ImageInput> images) override;
    bool has_compact_decode() const override { return d_compact_ != nullptr; }
    bool forward_compact(std::int32_t token, int pos, const rdna4::SamplerConfig&, rdna4::CompactLogits&) override;
    void read_logits(float* logits) override;
    bool has_draft() const override { return draft_.loaded; }
    Bytes draft_vram_bytes() const override { return draft_.vram_bytes; }
    std::int32_t draft_step(std::int32_t token, int pos, int step_idx, std::span<const float>* staged) override;
    void verify_batch(const std::int32_t* tokens, int n, int pos, float* logits_all, std::int32_t* argmax_all,
                      std::span<const float>* staged) override;
    void commit_verify(int new_kv_max_pos, int accepted_row) override;

private:
    const Config& cfg() const { return model_.cfg; }
    template <class T> T* alloc(std::size_t bytes) {
        void* p = nullptr;
        HIP_OK(hipMalloc(&p, std::max<std::size_t>(bytes, 256)));
        allocations_.push_back(p);
        device_bytes_ += bytes;
        return static_cast<T*>(p);
    }
    void upload(void* dst, std::uint64_t offset, std::size_t bytes);
    float* upload_f32(const TensorRef& t);
    void* upload_matrix(const TensorRef& t) {
        void* p = alloc<void>(t.bytes);
        upload(p, t.offset, t.bytes);
        types_[p] = GGMLType(t.type);
        return p;
    }
    void load_draft(const std::string& path);
    void release();
    void linear(hipStream_t st, const void* W, const block_q8_1* X, float* Y, int M, int N, int K);
    // --autotune: the native Q8_1 WMMA kernels or the shared block tiles for the dense prefill products, by format and
    // shape, timed over the layers. Fills shared_tiles_.
    void tune_linear(const rdna4::AutotuneConfig&);
    void gate_up(hipStream_t st, const void* gate, const void* up, const block_q8_1* X, block_q8_1* Y, int M, int N, int K);
    void shared_ffn(hipStream_t st, const Layer& layer, int M);
    bool run_chunk(const std::int32_t* tokens, int M, int pos, bool want_out, bool verify = false,
                   std::span<const rdna4::ImageInput> images = {});
    // Layers [l0, l1) of one step. capture: inside a HIP graph capture (enables the shared-FFN overlap stream).
    // step_args: token / position / kv_max_pos come from the mapped StepArgs (graph replay and the eager tail that
    // follows a replayed prefix) instead of d_tokens_ / d_pos_. Embedding runs when l0 == 0, LM head when l1 == n_layer.
    void enqueue_layers(int M, bool capture, bool step_args, bool verify, const int32_t* positions, int l0, int l1);
    // Embedding + layers [0, first_cold_layer): fully resident, no host round trip, capturable.
    void enqueue_prefix(int M, bool graph, bool verify, const int32_t* positions, int first_cold_layer) {
        enqueue_layers(M, graph, graph, verify, positions, 0, first_cold_layer);
    }
    // Layers [first_cold_layer, n_layer) + LM head / argmax, always eager (CPU experts need host syncs).
    void enqueue_tail(int M, int first_cold_layer, bool verify, const int32_t* positions, bool step_args) {
        enqueue_layers(M, false, step_args, verify, positions, first_cold_layer, cfg().n_layer);
    }
    bool decode_graph(int M, bool verify, const int32_t* positions);
    void drop_graphs();
    std::span<const float> stage_logits(int rows) {
        const auto count = std::size_t(rows) * std::size_t(cfg().n_vocab);
        HIP_OK(rdna4::runtime::copy_pinned(h_logits_, logits_, count * sizeof(float), hipMemcpyDeviceToHost, stream_));
        return {h_logits_, count};
    }

    // Elastic global KV (include/rdna4/runtime/elastic_kv.hpp). All device memory comes from one arena allocated at
    // load. Transitions run with a drained stream: grow before the first chunk that needs it, restore on reset().
    void bind_global_kv(unsigned cap);
    void set_resident(std::size_t resident);
    void upload_borrowed(std::size_t count);
    void ensure_kv(unsigned needed);
    void restore_elastic();
    void refresh_report();

    // Expert cache (rdna4/runtime/expert_residency.hpp): every layer runs on the GPU, experts outside VRAM come over PCIe when needed.
    struct Round { // Experts of a layer that go through the grouped kernels together while a prompt is read.
        std::size_t table;  // Offset in prompt_tables_.
        int first, fetches; // In prompt_fetches_.
    };
    void load_cached_experts();
    void settle(); // After a step of up to kMaxDecodeRows tokens.
    void begin_prompt();
    void end_prompt();
    bool cached_ = false;
    rdna4::runtime::ExpertCache cache_;
    hipStream_t copies_ = nullptr;
    bool prompt_ = false;
    std::vector<int> lent_;    // Slots that hold experts of the batch while a prompt is read.
    std::vector<std::vector<Round>> rounds_;
    unsigned *prompt_use_ = nullptr, *h_prompt_use_ = nullptr;
    int* zeros_ = nullptr;     // The slot table of the grouped kernels: none of the experts is on the CPU.
    std::uint8_t *prompt_plan_ = nullptr, *h_prompt_plan_ = nullptr; // Tables, then fetches.
    volatile std::int32_t* h_log_ = nullptr;
    std::int32_t* d_log_ = nullptr;
    int step_rows_ = 0;
    std::uint64_t routes_ = 0, misses_ = 0, cached_steps_ = 0, cpu_routes_ = 0;

    Options opt_;
    ModelFile model_;
    ExpertPlacement place_;
    LoadReport report_;
    CpuExperts cpu_;
    bool hybrid_ = false; // some experts have a host copy (with elastic KV they may all be resident right now)
    std::vector<std::vector<int>> ranking_;
    std::optional<rdna4::runtime::ElasticKvTracker> elastic_;
    ElasticExperts elastic_experts_;
    std::uint8_t* arena_ = nullptr;
    std::uint8_t* h_borrowed_ = nullptr; // pinned mirror of the borrowed records, lowest arena address first
    std::vector<std::uint8_t> borrowed_fallback_; // pageable mirror when pinning fails
    int graph_layers_ = 0; // decode graph covers layers [0, graph_layers_); 0 = eager only
    std::vector<void*> allocations_;
    Bytes device_bytes_ = 0;
    hipStream_t stream_ = nullptr;
    rdna4::runtime::StreamDone done_;   // of stream_
    hipStream_t shared_stream_ = nullptr;
    hipEvent_t ff_ready_ = nullptr, ff_done_ = nullptr;
    FILE* file_ = nullptr;
    void* staging_[2] = {nullptr, nullptr};
    hipEvent_t staging_ev_[2] = {nullptr, nullptr};

    std::unordered_map<const void*, GGMLType> types_; // Of the matrices.
    std::unordered_set<const void*> shared_tiles_;    // Matrices whose prefill products run on the shared block tiles.
    void* tok_embd_ = nullptr;
    float* output_norm_ = nullptr;
    std::vector<Layer> layers_;

    // scratch
    int32_t *d_tokens_ = nullptr, *d_pos_ = nullptr;
    int32_t* d_reach_ = nullptr;             // last position each row of an image batch sees
    std::span<const rdna4::ImageInput> chunk_images_; // of the batch being enqueued, which starts at chunk_pos_
    int chunk_pos_ = 0;
    float *x_ = nullptr, *proj_ = nullptr, *rin_ = nullptr, *pre2_ = nullptr, *mlp_ = nullptr, *moe_ = nullptr;
    float *q_ = nullptr, *att_ = nullptr, *k_ = nullptr, *v_ = nullptr, *g_ = nullptr, *u_ = nullptr;
    block_q8_1 *q8a_ = nullptr, *q8f_ = nullptr, *q8p_ = nullptr, *q8m_ = nullptr, *dact_ = nullptr, *a_ = nullptr;
    float *rlog_ = nullptr, *wts_ = nullptr, *h_ = nullptr, *e_ = nullptr, *logits_ = nullptr, *fd_ = nullptr;
    int *ids_ = nullptr, *perm_ = nullptr, *tiles_ = nullptr, *n_tiles_ = nullptr;
    unsigned* counter_ = nullptr;
    void *moe_parts_ = nullptr, *block_routes_ = nullptr;
    DecodeGroups* groups_ = nullptr;
    void* argmax_scratch_ = nullptr;
    DeviceCompact* d_compact_ = nullptr;
    HostCompact* d_compact_host_ = nullptr;
    HostCompact* h_compact_ = nullptr;
    std::size_t e_bytes_ = 0;
    int max_tiles_ = 0;

    // pinned host
    StepArgs* h_step_ = nullptr;   // mapped
    StepArgs* d_step_ = nullptr;
    int32_t* h_argmax_ = nullptr;  // mapped [kMaxDecodeRows][2]
    int32_t* d_argmax_ = nullptr;
    float* h_logits_ = nullptr;
    int32_t* h_io_ = nullptr;      // tokens + positions + reach staging
    int32_t* h_ids_ = nullptr;
    float* h_wts_ = nullptr;
    float* h_pre2_ = nullptr;
    float* h_extra_[2] = {nullptr, nullptr};
    float* d_extra_ = nullptr;
    volatile int32_t* h_route_flag_ = nullptr;
    int32_t* d_route_flag_ = nullptr;
    int32_t route_seq_ = 0;

    std::array<DecodeGraph, kMaxDecodeRows> graphs_{};
    bool graph_failed_ = false;
    bool graph_overlap_ = false;
    bool verify_graph_ = false;
    bool profile_ = false;
    bool split_last_ = false;
    int kv_max_pos_ = -1;
    int batch_max_pos_ = -1;
    bool want_logits_ = false;
    float* d_h_nextn_ = nullptr;
    int h_nextn_row_ = 0;
    DraftState draft_;
};

void EngineImpl::upload(void* dst, std::uint64_t offset, std::size_t bytes) {
    constexpr std::size_t kChunk = 32u << 20;
    std::size_t done = 0;
    int slot = 0;
    while (done < bytes) {
        const std::size_t n = std::min(kChunk, bytes - done);
        HIP_OK(hipEventSynchronize(staging_ev_[slot]));
#ifdef _WIN32
        if (_fseeki64(file_, std::int64_t(offset + done), SEEK_SET) != 0 || std::fread(staging_[slot], 1, n, file_) != n)
#else
        if (fseeko(file_, off_t(offset + done), SEEK_SET) != 0 || std::fread(staging_[slot], 1, n, file_) != n)
#endif
            throw std::runtime_error("short read from " + opt_.model_path);
        HIP_OK(hipMemcpyAsync(static_cast<char*>(dst) + done, staging_[slot], n, hipMemcpyHostToDevice, stream_));
        HIP_OK(hipEventRecord(staging_ev_[slot], stream_));
        done += n;
        slot ^= 1;
    }
}

float* EngineImpl::upload_f32(const TensorRef& t) {
    auto* p = alloc<float>(t.bytes);
    upload(p, t.offset, t.bytes);
    return p;
}

void EngineImpl::release() {
    if (stream_) (void)hipStreamSynchronize(stream_);
    if (copies_) (void)hipStreamSynchronize(copies_), (void)hipStreamDestroy(copies_), copies_ = nullptr;
    cache_.release();
    if (cached_ && cached_steps_ && (profile_ || std::getenv("MOFU_G4MOE_STATS")))
        std::fprintf(stderr, "[mofu] gemma4-26b-a4b cache: %llu steps, %.2f of %.0f experts per step came from RAM\n", (unsigned long long)cached_steps_,
                     double(misses_) / double(cached_steps_), double(routes_) / double(cached_steps_));
    for (void* p : {(void*)h_prompt_use_, (void*)h_prompt_plan_, (void*)h_log_}) if (p) (void)hipHostFree(p);
    for (const auto& g : graphs_) if (g.exec) (void)hipGraphExecDestroy(g.exec);
    for (void* p : allocations_) (void)hipFree(p);
    allocations_.clear();
    for (void* p : {(void*)h_step_, (void*)h_argmax_, (void*)h_logits_, (void*)h_compact_,
                    (void*)h_io_, (void*)h_ids_, (void*)h_wts_,
                    (void*)h_pre2_, (void*)h_extra_[0], (void*)h_extra_[1], (void*)h_route_flag_, (void*)h_borrowed_, staging_[0], staging_[1]})
        if (p) (void)hipHostFree(p);
    h_step_ = nullptr;
    h_borrowed_ = nullptr;
    h_route_flag_ = nullptr;
    d_route_flag_ = nullptr;
    staging_[0] = staging_[1] = nullptr;
    for (auto& e : staging_ev_) if (e) (void)hipEventDestroy(e), e = nullptr;
    if (ff_ready_) (void)hipEventDestroy(ff_ready_);
    if (ff_done_) (void)hipEventDestroy(ff_done_);
    if (shared_stream_) (void)hipStreamDestroy(shared_stream_);
    done_.reset();
    if (stream_) (void)hipStreamDestroy(stream_), stream_ = nullptr;
    if (file_) std::fclose(file_), file_ = nullptr;
}

void EngineImpl::load() {
    const auto t0 = Clock::now();
    rdna4::LoadPhases phases("gemma4-26b-a4b");
    if (const char* split = std::getenv("MOFU_G4MOE_SPLIT_LAST"))
        split_last_ = std::strcmp(split, "1") == 0;
    const char* profile = std::getenv("MOFU_G4MOE_PROFILE");
    profile_ = profile && std::strcmp(profile, "1") == 0;
    std::string err;
    if (!model_.open(opt_.model_path, err)) throw std::invalid_argument("Gemma 26B A4B: " + err);
    const auto& c = cfg();
    if (!opt_.context || opt_.context > 262144 || !opt_.batch || opt_.batch > 4096)
        throw std::invalid_argument("Gemma 26B A4B: invalid context or batch");
    opt_.batch = std::min(opt_.batch, opt_.context);
    HIP_OK(hipSetDevice(opt_.device));
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, opt_.device));
    const std::string arch(prop.gcnArchName);
    if (arch.rfind("gfx1200", 0) != 0 && arch.rfind("gfx1201", 0) != 0)
        throw std::runtime_error("Gemma 26B A4B backend requires an RDNA4 GPU (gfx1200/gfx1201), got " + arch);
    report_.device_name = prop.name;
    std::size_t free = 0, total = 0;
    HIP_OK(hipMemGetInfo(&free, &total));
    Bytes budget = opt_.vram_budget ? opt_.vram_budget : (free > kDefaultReserve ? free - kDefaultReserve : 0);
    budget = std::min<Bytes>(budget, free > 256 * kMiB ? free - 256 * kMiB : 0);
    const Bytes compact_bytes = opt_.compact_logits ? align256(sizeof(DeviceCompact)) : 0;
    report_.memory = plan_memory(model_, budget >= compact_bytes ? budget - compact_bytes : 0,
                                 opt_.context, opt_.batch, opt_.max_resident);
    report_.memory.scratch += compact_bytes;
    report_.memory.total_vram += compact_bytes;
    const auto& mp = report_.memory;
    if (!mp.fits) {
        char msg[512];
        std::snprintf(msg, sizeof msg,
                      "Gemma 26B A4B needs %.2f GiB for dense weights + KV (ctx %u) + scratch (batch %u) plus %d experts "
                      "(n_layer), but the device budget is %.2f GiB",
                      double(mp.dense + mp.kv + mp.scratch + Bytes(c.n_layer) * c.expert_bytes()) / double(kGiB),
                      opt_.context, opt_.batch, c.n_layer, double(budget) / double(kGiB));
        throw std::runtime_error(msg);
    }
    if (!opt_.expert_ranking.empty() && !read_expert_ranking(opt_.expert_ranking, c, ranking_, err))
        throw std::invalid_argument(err);
    const auto* ranking = ranking_.empty() ? nullptr : &ranking_;
    const PlacementPolicy policy = placement_from_environment();
    // Placement at the full context. Its cold experts get host copies whether or not they can borrow KV space.
    const auto static_place = place_experts(c, mp.resident, ranking, policy);
    place_ = static_place;
    hybrid_ = !place_.all_resident();
    phases.mark("open");
    if (hybrid_ && cache_eligible(mp.resident, opt_.expert_cache, policy == PlacementPolicy::Layer)) {
        cached_ = cache_.allocate(c.n_layer, c.n_expert, int(mp.resident), c.expert_bytes(), int(std::min(opt_.host_records, mp.total)));
        if (!cached_ && c.q4_experts)
            std::fprintf(stderr, "[mofu] gemma4-26b-a4b: Windows gives no pinned RAM for %zu experts, they run on the CPU\n", mp.total - mp.resident);
        if (cached_) hybrid_ = false, place_.first_cold_layer = c.n_layer;
    }
    phases.mark("pin");
    if (hybrid_ && !c.q4_experts)
        throw std::runtime_error("Gemma 26B A4B: the CPU only has kernels for Q4_0 experts. Other formats require a layer cache with "
                                 "enough slots and pinned RAM. Enable the cache, reduce --ctx or use Q4_0 experts");
    if (opt_.elastic_kv && hybrid_ && policy == PlacementPolicy::Layer) {
        if (auto plan = elastic_kv_plan(c, opt_.context, mp.resident); plan.enabled()) {
            elastic_experts_ = ElasticExperts(c, plan, ranking);
            place_ = elastic_experts_.placement(c, plan, plan.peak(), ranking);
            elastic_.emplace(std::move(plan));
        }
    }
    // Every layer before the first CPU expert is GPU-only, so decode can replay those as one graph even in hybrid.
    graph_layers_ = opt_.graph ? place_.first_cold_layer : 0;
    report_.total = std::size_t(c.n_layer) * std::size_t(c.n_expert);
    report_.placement = cached_ ? "cache" : placement_name(policy);
    report_.elastic_kv = elastic_.has_value();
    report_.kv_cap_max = opt_.context;
    refresh_report();

    HIP_OK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    if (graph_layers_ > 0) {
        const char* v = std::getenv("MOFU_G4MOE_VERIFY_GRAPH");
        verify_graph_ = v && std::strcmp(v, "1") == 0;
        const char* overlap = std::getenv("MOFU_G4MOE_GRAPH_OVERLAP");
        graph_overlap_ = overlap && std::strcmp(overlap, "0") != 0;
        if (graph_overlap_) {
            // Reused capture events become dependency edges in the graph.
            HIP_OK(hipStreamCreateWithFlags(&shared_stream_, hipStreamNonBlocking));
            HIP_OK(hipEventCreateWithFlags(&ff_ready_, hipEventDisableTiming));
            HIP_OK(hipEventCreateWithFlags(&ff_done_, hipEventDisableTiming));
        }
    }
    for (int i = 0; i < 2; ++i) {
        HIP_OK(hipHostMalloc(&staging_[i], 32u << 20, hipHostMallocDefault));
        HIP_OK(hipEventCreateWithFlags(&staging_ev_[i], hipEventDisableTiming));
        HIP_OK(hipEventRecord(staging_ev_[i], stream_));
    }
    file_ = std::fopen(opt_.model_path.c_str(), "rb");
    if (!file_) throw std::runtime_error("cannot open " + opt_.model_path);

    // Weights.
    tok_embd_ = upload_matrix(model_.tok_embd);
    output_norm_ = upload_f32(model_.output_norm);
    float* rope_freqs = upload_f32(model_.rope_freqs);
    layers_.assign(std::size_t(c.n_layer), {});
    if (elastic_) {
        arena_ = alloc<std::uint8_t>(std::size_t(elastic_->plan().arena_bytes(elastic_experts_.first_rank(c))));
        bind_global_kv(elastic_->cap());
    }
    std::vector<float> host(std::size_t(c.n_embd));
    const float inv_sqrt = 1.0f / std::sqrt(float(c.n_embd));
    for (int il = 0; il < c.n_layer; ++il) {
        const auto& t = model_.layers[std::size_t(il)];
        const auto& lc = c.layers[std::size_t(il)];
        auto& L = layers_[std::size_t(il)];
        L.q4_routed = t.gate_up_exps.type == kGgmlQ4_0 && t.down_exps.type == kGgmlQ4_0;
        L.q4_qkv = t.wq.type == kGgmlQ4_0 && t.wk.type == kGgmlQ4_0 && (!t.wv || t.wv.type == kGgmlQ4_0);
        L.q4_shared = t.ffn_gate.type == kGgmlQ4_0 && t.ffn_up.type == kGgmlQ4_0 && t.ffn_down.type == kGgmlQ4_0;
        L.wq = upload_matrix(t.wq);
        L.wk = upload_matrix(t.wk);
        if (t.wv) L.wv = upload_matrix(t.wv);
        L.wo = upload_matrix(t.wo);
        L.gate = upload_matrix(t.ffn_gate);
        L.up = upload_matrix(t.ffn_up);
        L.down = upload_matrix(t.ffn_down);
        L.attn_norm = upload_f32(t.attn_norm);
        L.q_norm = upload_f32(t.q_norm);
        L.k_norm = upload_f32(t.k_norm);
        L.post_attn = upload_f32(t.post_attn_norm);
        L.ffn_norm = upload_f32(t.ffn_norm);
        L.post1 = upload_f32(t.post_ffw_norm_1);
        L.pre2 = upload_f32(t.pre_ffw_norm_2);
        L.post2 = upload_f32(t.post_ffw_norm_2);
        L.post = upload_f32(t.post_ffw_norm);
        L.out_scale = upload_f32(t.out_scale);
        L.router = upload_f32(t.router);
        L.down_scale = upload_f32(t.down_scale);
        L.rope_freqs = lc.swa ? nullptr : rope_freqs;
        // Router input scale: rms(x) / sqrt(n_embd) * ffn_gate_inp.scale, folded into one vector.
        {
            std::FILE* f = file_;
#ifdef _WIN32
            if (_fseeki64(f, std::int64_t(t.router_scale.offset), SEEK_SET) != 0 ||
#else
            if (fseeko(f, off_t(t.router_scale.offset), SEEK_SET) != 0 ||
#endif
                std::fread(host.data(), 4, host.size(), f) != host.size())
                throw std::runtime_error("short read (router scale)");
            for (auto& v : host) v *= inv_sqrt;
            L.router_scale = alloc<float>(host.size() * 4);
            HIP_OK(hipMemcpy(L.router_scale, host.data(), host.size() * 4, hipMemcpyHostToDevice));
        }
        // KV cache (head-major Q8_0, see backends/gemma4). Elastic global layers are bound to the arena above.
        if (!elastic_ || lc.swa) {
            L.cap = lc.swa ? int(swa_ring_cap()) : int(opt_.context);
            const std::size_t vals = std::size_t(lc.n_head_kv) * std::size_t(L.cap) * std::size_t(lc.head_dim);
            L.v_qs = alloc<int8_t>(vals);
            L.v_d = alloc<uint16_t>(vals / 32 * 2);
            if (!lc.k_eq_v) {
                L.k_qs = alloc<int8_t>(vals);
                L.k_d = alloc<uint16_t>(vals / 32 * 2);
            }
        }
        // Experts.
        if (cached_) continue;
        const int slots = place_.resident[std::size_t(il)];
        L.slots = slots;
        const bool in_arena = elastic_ && elastic_experts_.contains(il);
        const std::size_t gate_up_pitch = in_arena ? c.expert_bytes() : c.gate_up_bytes(il);
        const std::size_t down_pitch = in_arena ? c.expert_bytes() : c.down_bytes(il);
        L.gate_up_stride = L.q4_routed ? gate_up_pitch / kQ4_0Bytes : gate_up_pitch;
        L.down_stride = L.q4_routed ? down_pitch / kQ4_0Bytes : down_pitch;
        if (in_arena) {
            auto* base = arena_ + elastic_experts_.layer_offset(c, elastic_->plan(), il);
            L.exp_gate_up = base;
            L.exp_down = base + c.gate_up_bytes();
        } else {
            L.exp_gate_up = alloc<void>(std::size_t(slots) * gate_up_pitch);
            L.exp_down = alloc<void>(std::size_t(slots) * down_pitch);
        }
        if (slots == c.n_expert && !in_arena) {
            upload(L.exp_gate_up, t.gate_up_exps.offset, t.gate_up_exps.bytes);
            upload(L.exp_down, t.down_exps.offset, t.down_exps.bytes);
        } else {
            for (int e = 0; e < c.n_expert; ++e) {
                const int s = place_.slot[std::size_t(il)][std::size_t(e)];
                // Borrowed experts are uploaded from their host copies below.
                if (s < 0 || static_place.slot[std::size_t(il)][std::size_t(e)] < 0) continue;
                upload(static_cast<char*>(L.exp_gate_up) + std::size_t(s) * gate_up_pitch,
                       t.gate_up_exps.offset + std::uint64_t(e) * c.gate_up_bytes(), c.gate_up_bytes());
                upload(static_cast<char*>(L.exp_down) + std::size_t(s) * down_pitch,
                       t.down_exps.offset + std::uint64_t(e) * c.down_bytes(), c.down_bytes());
            }
        }
        std::vector<int> table(std::size_t(c.n_expert));
        for (int e = 0; e < c.n_expert; ++e) table[std::size_t(e)] = place_.slot[std::size_t(il)][std::size_t(e)];
        L.table = alloc<int>(table.size() * 4);
        HIP_OK(hipMemcpy(L.table, table.data(), table.size() * 4, hipMemcpyHostToDevice));
    }
    phases.mark("weights");
    if (cached_) load_cached_experts();
    HIP_OK(hipStreamSynchronize(stream_));
    phases.mark("experts");
    std::fclose(file_);
    file_ = nullptr;
    for (auto*& p : staging_) (void)hipHostFree(p), p = nullptr;

    // Scratch (budget.hpp ScratchLayout lists the same buffers).
    const auto s = scratch_layout(c, opt_.batch);
    d_tokens_ = alloc<int32_t>(s.tokens);
    d_pos_ = alloc<int32_t>(s.pos);
    d_reach_ = alloc<int32_t>(s.pos);
    x_ = alloc<float>(s.x); proj_ = alloc<float>(s.proj); rin_ = alloc<float>(s.rin);
    pre2_ = alloc<float>(s.pre2); mlp_ = alloc<float>(s.mlp); moe_ = alloc<float>(s.moe);
    q_ = alloc<float>(s.q); att_ = alloc<float>(s.att); k_ = alloc<float>(s.k); v_ = alloc<float>(s.v);
    q8a_ = alloc<block_q8_1>(s.q8a); q8f_ = alloc<block_q8_1>(s.q8f); q8p_ = alloc<block_q8_1>(s.q8p);
    q8m_ = alloc<block_q8_1>(s.q8m); g_ = alloc<float>(s.g); u_ = alloc<float>(s.u);
    rlog_ = alloc<float>(s.rlog); ids_ = alloc<int>(s.ids); wts_ = alloc<float>(s.wts);
    dact_ = alloc<block_q8_1>(s.dact);
    groups_ = alloc<DecodeGroups>(s.groups);
    if (s.h) {
        h_ = alloc<float>(s.h); a_ = alloc<block_q8_1>(s.a); e_ = alloc<float>(s.e);
        perm_ = alloc<int>(s.perm); tiles_ = alloc<int>(s.tiles); n_tiles_ = alloc<int>(s.counts);
        e_bytes_ = std::size_t(s.e);
        max_tiles_ = int(max_tiles(c, s.batch));
    }
    logits_ = alloc<float>(s.logits);
    fd_ = alloc<float>(s.fd);
    argmax_scratch_ = alloc<void>(s.argmax);
    counter_ = alloc<unsigned>(256);
    moe_parts_ = alloc<void>(gpu::moe_step_bytes());
    if (!c.q4_experts || (cached_ && std::any_of(layers_.begin(), layers_.end(), [](const Layer& l) { return !l.q4_shared; })))
        block_routes_ = alloc<void>(gpu::block_routes_bytes());
    HIP_OK(rdna4::runtime::clear_device(moe_parts_, gpu::moe_step_bytes()));
    HIP_OK(rdna4::runtime::clear_device(argmax_scratch_, s.argmax));
    HIP_OK(rdna4::runtime::clear_device(counter_, 256));
    // CPU-expert sums land in rin_: the router consumed it earlier in the same layer and the next write is the next
    // layer's moe_prep, after launch_combine read it (stream order). Saves an unbudgeted [batch, n_embd] FP32 buffer.
    d_extra_ = rin_;

    HIP_OK(hipHostMalloc((void**)&h_step_, sizeof(StepArgs), hipHostMallocMapped));
    HIP_OK(hipHostGetDevicePointer((void**)&d_step_, h_step_, 0));
    HIP_OK(hipHostMalloc((void**)&h_argmax_, 64 * kMaxDecodeRows, hipHostMallocMapped));
    HIP_OK(hipHostGetDevicePointer((void**)&d_argmax_, h_argmax_, 0));
    HIP_OK(hipHostMalloc((void**)&h_logits_, std::size_t(s.logits), hipHostMallocDefault));
    if (opt_.compact_logits) {
        d_compact_ = alloc<DeviceCompact>(sizeof(DeviceCompact));
        HIP_OK(hipHostMalloc((void**)&h_compact_, sizeof(HostCompact), hipHostMallocMapped | hipHostMallocCoherent));
        HIP_OK(hipHostGetDevicePointer((void**)&d_compact_host_, h_compact_, 0));
    }
    HIP_OK(hipHostMalloc((void**)&h_io_, std::size_t(opt_.context) * 3 * sizeof(int32_t), hipHostMallocDefault));
    d_h_nextn_ = alloc<float>(std::size_t(kMaxDecodeRows) * std::size_t(c.n_embd) * 4);
    std::string draft_path = opt_.draft_path;
    if (draft_path.empty()) {
        if (const char* env_d = std::getenv("MOFU_G4MOE_DRAFT"); env_d && *env_d) draft_path = env_d;
    }
    if (!draft_path.empty()) load_draft(draft_path);
    report_.draft_vram_bytes = draft_.vram_bytes;
    if (hybrid_) {
        const std::size_t rows = s.batch;
        HIP_OK(hipHostMalloc((void**)&h_ids_, rows * std::size_t(c.n_used) * 4, hipHostMallocDefault));
        HIP_OK(hipHostMalloc((void**)&h_wts_, rows * std::size_t(c.n_used) * 4, hipHostMallocDefault));
        HIP_OK(hipHostMalloc((void**)&h_pre2_, rows * std::size_t(c.n_embd) * 4, hipHostMallocDefault));
        for (auto& p : h_extra_) HIP_OK(hipHostMalloc((void**)&p, rows * std::size_t(c.n_embd) * 4, hipHostMallocDefault));
        HIP_OK(hipHostMalloc((void**)&h_route_flag_, 64, hipHostMallocMapped | hipHostMallocCoherent));
        HIP_OK(hipHostGetDevicePointer((void**)&d_route_flag_, (void*)h_route_flag_, 0));
        *h_route_flag_ = 0;
        route_seq_ = 0;
        std::vector<int> borrowed;
        if (elastic_) {
            const auto& plan = elastic_->plan();
            for (std::size_t r = plan.peak(); r > plan.spec().pinned; --r)
                borrowed.push_back(elastic_experts_.order[r - 1]);
            const std::size_t bytes = borrowed.size() * c.expert_bytes();
            if (hipHostMalloc((void**)&h_borrowed_, bytes, hipHostMallocDefault) != hipSuccess) {
                (void)hipGetLastError();
                h_borrowed_ = nullptr;
                borrowed_fallback_.resize(bytes);
            }
        }
        phases.mark("init");
        cpu_.load(model_, static_place, opt_.threads, borrowed,
                  h_borrowed_ ? h_borrowed_ : borrowed_fallback_.data());
        if (elastic_) {
            cpu_.activate(place_);
            upload_borrowed(borrowed.size());
        }
        phases.mark("cpu experts");
    }
    report_.host_expert_bytes = cached_ ? Bytes(cache_.residency.records()) * c.expert_bytes() : cpu_.bytes();
    report_.cpu_isa = hybrid_ ? cpu::isa_name(cpu_.isa()) : "unused";
    if (hybrid_) {
        int cpu_only = 0;
        for (int il = 0; il < c.n_layer; ++il) cpu_only += place_.resident[std::size_t(il)] == 0;
        std::fprintf(stderr,
                     "[mofu] gemma4-26b-a4b: placement=%s gpu_full_layers=%d hybrid_layers=%d (cpu_only=%d) "
                     "first_cold_layer=%d decode_graph_prefix=%d/%d\n",
                     report_.placement.c_str(), place_.full_layers, place_.hybrid_layers(), cpu_only,
                     place_.first_cold_layer, graph_layers_, c.n_layer);
    }
    if (elastic_) {
        const auto& plan = elastic_->plan();
        std::fprintf(stderr,
                     "[mofu] gemma4-26b-a4b: elastic KV %u/%u tokens, %zu experts borrow unused KV (%zu stay at full "
                     "context, %s host copies)\n",
                     elastic_->cap(), plan.max_cap(), plan.peak() - plan.spec().pinned, plan.spec().pinned,
                     h_borrowed_ ? "pinned" : "pageable");
    }
    if (opt_.autotune) tune_linear(*opt_.autotune);
    report_.seconds = elapsed_ms(t0) / 1000.0;
    phases.mark("init");
    phases.print();
}

void EngineImpl::tune_linear(const rdna4::AutotuneConfig& config) {
    using namespace rdna4;
    // Both kernels round the activations to block_q8_1: --reproducible has nothing to choose from here.
    if (config.reproducible) {
        std::fprintf(stderr, "[autotune] gemma4moe: no bit-exact FP16 prefill kernel exists for this backend; keeping default q8_wmma\n");
        return;
    }
    const auto& c = cfg();
    const int M = std::min(int(opt_.batch), 256);
    if (M <= kMaxDecodeRows) return;
    // The prefill quantizes its activations to block_q8_1 for every product: both kernels read the same input.
    struct Group {
        GGMLType type;
        int N, K;
        const block_q8_1* x;
        float* y;
        std::vector<const void*> w;
    };
    std::vector<Group> groups;
    const auto add = [&](const void* W, int N, int K, const block_q8_1* x, float* y) {
        if (!W) return;
        const auto type = types_.at(W);
        for (auto& g : groups)
            if (g.type == type && g.N == N && g.K == K && g.x == x) return g.w.push_back(W);
        groups.push_back({type, N, K, x, y, {W}});
    };
    const int E = c.n_embd, F = c.ff;
    for (int il = 0; il < c.n_layer; ++il) {
        const auto& L = layers_[std::size_t(il)];
        const int Q = c.q_dim(il), KV = c.kv_dim(il);
        add(L.wq, Q, E, q8a_, q_);
        add(L.wk, KV, E, q8a_, k_);
        add(L.wv, KV, E, q8a_, v_);
        add(L.wo, E, Q, q8a_, proj_);
        add(L.gate, F, E, q8f_, g_);
        add(L.up, F, E, q8f_, u_);
        add(L.down, E, F, q8m_, mlp_);
    }
    const auto s = scratch_layout(c, opt_.batch);
    HIP_OK(hipMemsetAsync(q8a_, 0, s.q8a, stream_));
    HIP_OK(hipMemsetAsync(q8f_, 0, s.q8f, stream_));
    HIP_OK(hipMemsetAsync(q8m_, 0, s.q8m, stream_));
    AutotuneSession tune(config);
    for (const auto& g : groups) {
        KernelCandidate native, tiles;
        native.id = "q8_wmma", native.label = "native block_q8_1 WMMA", native.precision = PrecisionClass::LowBit8, native.is_default = true;
        native.eligible = g4::native_blocks(g.type);
        if (!native.eligible) native.ineligible_reason = "no native kernel for this format: it runs the shared block tiles anyway";
        tiles.id = "block_tiles_q8", tiles.label = "shared block tiles over block_q8_1", tiles.precision = PrecisionClass::LowBit8;
        tiles.eligible = g4::reads_blocks(g.type, g.K);
        if (!tiles.eligible) tiles.ineligible_reason = "the shared block kernels do not read this format";
        // On Q4_0 (the QAT files) the tiles moved the logits of a whole model by 19-39% relative L2 against the native
        // kernels, for 4-6% on three shapes. Kept out until KL divergence and perplexity show which is closer.
        if (tiles.eligible && native.eligible && g.type == g4::GGMLType::Q4_0) {
            tiles.eligible = false;
            tiles.ineligible_reason = "restricted pending KL/PPL accuracy gate";
        }
        const KernelCandidate candidates[] = {native, tiles};
        const KernelShapeKey key{"gemma4moe", OpKind::Prefill, g4::ggml_type_name(g.type), std::uint32_t(M), std::uint32_t(g.N),
                                 std::uint32_t(g.K), "q8_1", "f32"};
        const auto timed_layers = runtime::spread_layers(g.w, 8);
        const auto measure = [&](const KernelCandidate& k, unsigned warmup, unsigned timed) {
            bool ran = true;
            auto samples = runtime::time_layers_hip(stream_, timed_layers, warmup, timed, [&](const void* W) {
                if (k.id == "block_tiles_q8") g4::launch_block_tiles(stream_, g.type, W, g.x, g.y, M, g.N, g.K);
                else ran &= g4::launch_gemm_wmma_q8_1_fast(stream_, g.type, W, g.x, g.y, M, g.N, g.K);
            });
            if (!ran) std::fill(samples.begin(), samples.end(), std::numeric_limits<double>::quiet_NaN());
            return samples;
        };
        const auto d = tune.select(key, candidates, measure);
        if (d.ok() && d.selected_id == "block_tiles_q8") shared_tiles_.insert(g.w.begin(), g.w.end());
    }
    HIP_OK(hipStreamSynchronize(stream_));
}

// ---- Expert cache ----

void EngineImpl::load_cached_experts() {
    const auto& c = cfg();
    auto& places = cache_.residency;
    const int X = c.n_expert, all = c.n_layer * X;
    HIP_OK(hipStreamCreateWithFlags(&copies_, hipStreamNonBlocking));
    std::vector<std::uint8_t*> slots;
    for (int have = 0; have < places.slots();) {
        const int n = std::min(64, places.slots() - have);
        auto* data = alloc<std::uint8_t>(std::size_t(n) * c.expert_bytes());
        for (int i = 0; i < n; ++i) slots.push_back(data + std::size_t(i) * c.expert_bytes());
        have += n;
    }
    // At first every layer has the same share. What is left of the RAM has copies of experts in VRAM, to have slots to offer.
    const auto start = place_experts(c, slots.size(), ranking_.empty() ? nullptr : &ranking_, PlacementPolicy::Uniform);
    int slot = 0, record = 0;
    for (int e = 0; e < all; ++e) {
        if (start.slot[std::size_t(e / X)][std::size_t(e % X)] >= 0) places.put(e, slot++);
        else places.store(e, record++);
    }
    for (int s = 0; record < places.records() && s < slot; ++s) {
        const int e = places.holder(int(std::int64_t(s) * 1009 % slot)); // Spread over the layers.
        if (places.record(e) < 0) places.store(e, record++);
    }
    cache_.start(std::move(slots), copies_);
    const auto part = [&](int layer, const TensorRef& t, std::size_t bytes, std::size_t at) {
        const auto each = std::max<std::size_t>(1, (32u << 20) / bytes);
        for (std::size_t first = 0; first < std::size_t(X); first += each) {
            const auto n = std::min(each, std::size_t(X) - first);
            const int side = int(first / each & 1);
            HIP_OK(hipEventSynchronize(staging_ev_[side]));
            const auto offset = t.offset + first * bytes;
#ifdef _WIN32
            if (_fseeki64(file_, std::int64_t(offset), SEEK_SET) != 0 ||
#else
            if (fseeko(file_, off_t(offset), SEEK_SET) != 0 ||
#endif
                std::fread(staging_[side], 1, n * bytes, file_) != n * bytes) throw std::runtime_error("short read from " + opt_.model_path);
            for (std::size_t i = 0; i < n; ++i) {
                const int e = layer * X + int(first + i);
                const auto* from = static_cast<const std::uint8_t*>(staging_[side]) + i * bytes;
                if (places.record(e) >= 0) std::memcpy(cache_.record(places.record(e)) + at, from, bytes);
                if (places.slot(e) >= 0) HIP_OK(hipMemcpyAsync(cache_.slot(places.slot(e)) + at, from, bytes, hipMemcpyHostToDevice, stream_));
            }
            HIP_OK(hipEventRecord(staging_ev_[side], stream_));
        }
    };
    for (int il = 0; il < c.n_layer; ++il) {
        part(il, model_.layers[std::size_t(il)].gate_up_exps, c.gate_up_bytes(il), 0);
        part(il, model_.layers[std::size_t(il)].down_exps, c.down_bytes(il), c.gate_up_bytes(il));
    }
    const std::size_t use_bytes = std::size_t(all) * sizeof(unsigned), log_bytes = std::size_t(c.n_layer) * kMaxDecodeRoutes * sizeof(std::int32_t);
    const std::size_t plan_bytes = prompt_tables_bytes() + std::size_t(all) * sizeof(gpu::ExpertFetch);
    prompt_use_ = alloc<unsigned>(use_bytes);
    zeros_ = alloc<int>(std::size_t(X) * sizeof(int));
    prompt_plan_ = alloc<std::uint8_t>(plan_bytes);
    HIP_OK(rdna4::runtime::clear_device(prompt_use_, use_bytes));
    HIP_OK(rdna4::runtime::clear_device(zeros_, std::size_t(X) * sizeof(int)));
    HIP_OK(hipHostMalloc((void**)&h_prompt_use_, use_bytes, hipHostMallocDefault));
    HIP_OK(hipHostMalloc((void**)&h_prompt_plan_, plan_bytes, hipHostMallocDefault));
    HIP_OK(hipHostMalloc((void**)&h_log_, log_bytes, hipHostMallocMapped | hipHostMallocCoherent));
    HIP_OK(hipHostGetDevicePointer((void**)&d_log_, (void*)h_log_, 0));
    cache_.publish(stream_);
}

void EngineImpl::settle() {
    if (!cached_ || !step_rows_) return;
    const int X = cfg().n_expert, K = cfg().n_used, rows = std::exchange(step_rows_, 0);
    auto& places = cache_.residency;
    places.next_token(float(rows));
    for (int il = 0; il < cfg().n_layer; ++il)
        for (int r = 0; r < rows * K; ++r) {
            const int e = h_log_[il * kMaxDecodeRoutes + r];
            if (e < 0 || e >= X) throw std::runtime_error("Gemma 26B A4B: invalid route");
            places.used(il * X + e);
            misses_ += places.slot(il * X + e) < 0;
        }
    routes_ += std::uint64_t(rows) * std::uint64_t(K) * std::uint64_t(cfg().n_layer);
    ++cached_steps_;
    cache_.settle();
}

// Large batches use most experts of a layer. Those outside VRAM go through slots that are lent for the time of the prompt, as
// many at once as there are slots, and only the ones the batch needs.
void EngineImpl::begin_prompt() {
    if (prompt_) return;
    if (step_rows_) {
        HIP_OK(done_.finish(stream_));
        settle();
    }
    const auto& c = cfg();
    const int X = c.n_expert;
    auto& places = cache_.residency;
    lent_ = cache_.free_slots(kPromptSlots);
    if (int(lent_.size()) < X / 8) throw std::runtime_error("Gemma 26B A4B: no slots to read a prompt with");
    for (const int slot : lent_) places.vacate(slot);
    auto* tables = reinterpret_cast<std::uint64_t*>(h_prompt_plan_);
    auto* fetches = reinterpret_cast<gpu::ExpertFetch*>(h_prompt_plan_ + prompt_tables_bytes());
    rounds_.assign(std::size_t(c.n_layer), {});
    std::size_t table = 0;
    int fetch = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        std::vector<int> outside;
        std::fill_n(tables + table, X, 0);
        for (int e = 0; e < X; ++e) {
            const int slot = places.slot(il * X + e);
            if (slot >= 0) tables[table + std::size_t(e)] = std::uint64_t(cache_.slot(slot));
            else outside.push_back(e);
        }
        for (std::size_t first = 0; first == 0 || first < outside.size(); first += lent_.size()) {
            if (first) std::fill_n(tables + table, X, 0);
            const int n = int(std::min(lent_.size(), outside.size() - first));
            rounds_[std::size_t(il)].push_back({table, fetch, n});
            for (int i = 0; i < n; ++i) {
                const int e = outside[first + std::size_t(i)];
                const auto to = std::uint64_t(cache_.slot(lent_[std::size_t(i)]));
                fetches[fetch++] = {cache_.home(il * X + e), to, e, 0};
                tables[table + std::size_t(e)] = to;
            }
            table += std::size_t(X);
        }
    }
    HIP_OK(hipMemcpyAsync(prompt_plan_, h_prompt_plan_, prompt_tables_bytes() + std::size_t(fetch) * sizeof(gpu::ExpertFetch), hipMemcpyHostToDevice, stream_));
    prompt_ = true;
}

void EngineImpl::end_prompt() {
    const auto& c = cfg();
    auto& places = cache_.residency;
    const std::size_t bytes = std::size_t(places.experts()) * sizeof(unsigned);
    HIP_OK(hipMemcpyAsync(h_prompt_use_, prompt_use_, bytes, hipMemcpyDeviceToHost, stream_));
    HIP_OK(hipStreamSynchronize(stream_));
    HIP_OK(hipMemsetAsync(prompt_use_, 0, bytes, stream_));
    double rows = 0;
    for (int e = 0; e < c.n_expert; ++e) rows += h_prompt_use_[e];
    rows /= c.n_used;
    // A long prompt says as much as the tokens that uses are remembered for, not more.
    const float weight = float(std::min(1.0, double(places.kMemory) / std::max(rows, 1.0)));
    places.next_token(float(rows) * weight);
    for (int e = 0; e < places.experts(); ++e) if (h_prompt_use_[e]) places.used(e, float(h_prompt_use_[e]) * weight);
    cache_.improve(std::exchange(lent_, {}));
    prompt_ = false;
    cache_.publish(stream_);
}

void EngineImpl::drop_graphs() {
    for (auto& g : graphs_) {
        if (g.exec) HIP_OK(hipGraphExecDestroy(g.exec));
        g = {};
    }
}

// Points the global layers at their arrays for capacity `cap` (same array order as elastic_kv_plan).
void EngineImpl::bind_global_kv(unsigned cap) {
    const auto& c = cfg();
    const auto& plan = elastic_->plan();
    std::size_t array = 0;
    const auto next = [&] { return arena_ + plan.array_offset(array++, cap); };
    for (int il = 0; il < c.n_layer; ++il) {
        const auto& lc = c.layers[std::size_t(il)];
        if (lc.swa) continue;
        auto& L = layers_[std::size_t(il)];
        L.cap = int(cap);
        L.v_qs = reinterpret_cast<int8_t*>(next());
        L.v_d = reinterpret_cast<uint16_t*>(next());
        if (!lc.k_eq_v) {
            L.k_qs = reinterpret_cast<int8_t*>(next());
            L.k_d = reinterpret_cast<uint16_t*>(next());
        }
    }
}

// Routes experts [resident, peak) to the CPU and the rest to the GPU. Only arena layers change.
void EngineImpl::set_resident(std::size_t resident) {
    const auto& c = cfg();
    place_ = elastic_experts_.placement(c, elastic_->plan(), resident, ranking_.empty() ? nullptr : &ranking_);
    std::vector<int> table(std::size_t(c.n_expert));
    for (int il = elastic_experts_.first_layer; il < elastic_experts_.end_layer; ++il) {
        auto& L = layers_[std::size_t(il)];
        const auto& slots = place_.slot[std::size_t(il)];
        std::copy(slots.begin(), slots.end(), table.begin());
        HIP_OK(hipMemcpy(L.table, table.data(), table.size() * 4, hipMemcpyHostToDevice));
        L.slots = place_.resident[std::size_t(il)];
    }
    cpu_.activate(place_);
    graph_layers_ = opt_.graph ? place_.first_cold_layer : 0;
}

// Uploads the `count` borrowed experts with the lowest arena addresses, i.e. the first ones growth evicts.
void EngineImpl::upload_borrowed(std::size_t count) {
    const auto& plan = elastic_->plan();
    const auto* src = h_borrowed_ ? h_borrowed_ : borrowed_fallback_.data();
    HIP_OK(hipMemcpyAsync(arena_ + plan.record_offset(plan.peak() - 1), src, count * cfg().expert_bytes(),
                          hipMemcpyHostToDevice, stream_));
    HIP_OK(hipStreamSynchronize(stream_));
}

void EngineImpl::ensure_kv(unsigned needed) {
    if (!elastic_ || needed <= elastic_->cap()) return;
    HIP_OK(hipStreamSynchronize(stream_)); // earlier chunks still read the expert table, evicted experts and old KV
    const auto t0 = profile_ ? Clock::now() : Clock::time_point{}; // after the drain: queued prefill is not overhead
    drop_graphs();
    const auto move = *elastic_->grow_to(needed);
    const unsigned live = std::min(move.from_cap, unsigned(kv_max_pos_ + 1));
    set_resident(move.to_resident);
    for (const auto& copy : elastic_->plan().repack(move.from_cap, move.to_cap, live))
        HIP_OK(hipMemcpyAsync(arena_ + copy.dst, arena_ + copy.src, std::size_t(copy.bytes), hipMemcpyDeviceToDevice,
                              stream_));
    bind_global_kv(move.to_cap);
    refresh_report();
    if (profile_) {
        HIP_OK(hipStreamSynchronize(stream_));
        std::fprintf(stderr, "[mofu] gemma4-26b-a4b elastic KV %u -> %u tokens, experts %zu -> %zu, %.3f ms\n",
                     move.from_cap, move.to_cap, move.from_resident, move.to_resident, elapsed_ms(t0));
    }
}

// Called with a drained stream and no live KV.
void EngineImpl::restore_elastic() {
    if (!elastic_) return;
    const auto move = elastic_->pending_reset();
    if (!move) return;
    const auto t0 = profile_ ? Clock::now() : Clock::time_point{};
    drop_graphs();
    upload_borrowed(move->to_resident - move->from_resident);
    set_resident(move->to_resident);
    bind_global_kv(move->to_cap);
    elastic_->reset();
    refresh_report();
    if (profile_)
        std::fprintf(stderr, "[mofu] gemma4-26b-a4b elastic KV restored to %u tokens, experts %zu -> %zu, %.3f ms\n",
                     move->to_cap, move->from_resident, move->to_resident, elapsed_ms(t0));
}

void EngineImpl::refresh_report() {
    const auto& c = cfg();
    report_.resident = place_.resident_total;
    report_.gpu_full_layers = place_.full_layers;
    report_.hybrid_layers = place_.hybrid_layers();
    report_.first_cold_layer = place_.first_cold_layer;
    report_.gpu_prefix_layers = graph_layers_;
    report_.kv_cap = elastic_ ? elastic_->cap() : opt_.context;
    if (!elastic_) return;
    const auto& plan = elastic_->plan();
    auto& mem = report_.memory;
    mem.kv = kv_bytes(c, opt_.context, opt_.batch) - plan.kv_bytes(plan.max_cap()) + plan.kv_bytes(elastic_->cap());
    mem.resident = place_.resident_total;
    mem.experts_vram = Bytes(place_.resident_total) * c.expert_bytes();
    mem.experts_host = Bytes(place_.cold_total) * c.expert_bytes();
}

void EngineImpl::linear(hipStream_t st, const void* W, const block_q8_1* X, float* Y, int M, int N, int K) {
    const auto type = types_.at(W);
    if (M > kMaxDecodeRows && !shared_tiles_.empty() && shared_tiles_.count(W)) return g4::launch_block_tiles(st, type, W, X, Y, M, N, K);
    if (M <= kMaxDecodeRows ? g4::launch_gemv_q8_1_fast(st, type, W, X, Y, M, N, K) : g4::launch_gemm_wmma_q8_1_fast(st, type, W, X, Y, M, N, K)) return;
    // Not every fast kernel takes every width.
    if (M > kMaxDecodeRows) return g4::launch_block_tiles(st, type, W, X, Y, M, N, K);
    const g4::BlockMatrix w{type, W, N, Y};
    g4::launch_block_rows(st, &w, 1, X, M, K);
}

void EngineImpl::gate_up(hipStream_t st, const void* gate, const void* up, const block_q8_1* X, block_q8_1* Y, int M, int N, int K) {
    const auto a = types_.at(gate), b = types_.at(up);
    if (a != b || !g4::launch_gemv_gate_up_geglu_q8_1_fast(st, a, gate, up, X, Y, M, N, K)) g4::launch_block_glu(st, a, gate, b, up, X, Y, M, N, K, false);
}

void EngineImpl::shared_ffn(hipStream_t st, const Layer& L, int M) {
    const int E = cfg().n_embd, F = cfg().ff;
    if (M <= kMaxDecodeRows) {
        gate_up(st, L.gate, L.up, q8f_, q8m_, M, F, E);
    } else {
        linear(st, L.gate, q8f_, g_, M, F, E);
        linear(st, L.up, q8f_, u_, M, F, E);
        g4::launch_geglu_q8_1(st, g_, u_, q8m_, M, F);
    }
    linear(st, L.down, q8m_, mlp_, M, E, F);
}

void EngineImpl::enqueue_layers(int M, bool capture, bool step_args, bool verify, const int32_t* positions, int l0,
                                int l1) {
    const auto& c = cfg();
    hipStream_t st = stream_;
    const int E = c.n_embd, EF = c.expert_ff, K = c.n_used, X = c.n_expert;
    // Hand-off between a replayed prefix graph and the eager tail is device memory in stream order: x_ (residual),
    // q8a_ (next attn_norm input written by the prefix's last combine) and the mapped StepArgs (positions). Only a
    // capture passes the device kv_max_pos override; eager launches take the same value as the batch_max_pos_ scalar.
    const int32_t* tok = step_args ? d_step_->tokens : d_tokens_;
    const int32_t* pos = step_args ? d_step_->positions : d_pos_;
    const int32_t* kmp = capture ? &d_step_->kv_max_pos : nullptr;
    const bool decode = M <= kMaxDecodeRows;
    const bool overlap = capture && graph_overlap_;
    if (l0 == 0) {
        g4::launch_embed_lookup(st, types_.at(tok_embd_), tok_embd_, 0, c.n_vocab, E, tok, M, std::sqrt(float(E)), x_);
        // Image embeddings enter as they are; only token embeddings are scaled.
        rdna4::runtime::for_images(chunk_images_, std::size_t(chunk_pos_), std::size_t(M), [&](const auto& image, std::size_t row) {
            HIP_OK(hipMemcpyAsync(x_ + row * std::size_t(E), image.rows, image.tokens() * std::size_t(E) * sizeof(float),
                                  hipMemcpyHostToDevice, st));
        });
        g4::launch_rms_norm_q8_1(st, x_, layers_[0].attn_norm, q8a_, nullptr, M, E, c.eps);
    }
    for (int il = l0; il < l1; ++il) {
        const auto& lc = c.layers[std::size_t(il)];
        auto& L = layers_[std::size_t(il)];
        const int Q = c.q_dim(il), KV = c.kv_dim(il), hd = lc.head_dim;
        if (decode) {
            if (L.q4_qkv) gpu::launch_qkv(st, {L.wq, q_, Q}, {L.wk, k_, KV}, {L.wv, v_, L.wv ? KV : 0}, q8a_, M, E);
            else {
                const g4::BlockMatrix w[] = {{types_.at(L.wq), L.wq, Q, q_}, {types_.at(L.wk), L.wk, KV, k_}, {L.wv ? types_.at(L.wv) : GGMLType::Q4_0, L.wv, KV, v_}};
                g4::launch_block_rows(st, w, L.wv ? 3 : 2, q8a_, M, E);
            }
        } else {
            linear(st, L.wq, q8a_, q_, M, Q, E);
            linear(st, L.wk, q8a_, k_, M, KV, E);
            if (L.wv) linear(st, L.wv, q8a_, v_, M, KV, E);
        }
        g4::launch_qnorm_rope_neox_fast(st, q_, L.q_norm, L.rope_freqs, pos, M, c.n_head, hd, c.eps, lc.rope_base);
        g4::launch_kv_norm_rope_store_q8_fast(st, k_, lc.k_eq_v ? k_ : v_, L.k_norm, L.rope_freqs, pos, L.k_qs, L.k_d,
                                              L.v_qs, L.v_d, M, lc.n_head_kv, hd, L.cap, lc.swa, lc.k_eq_v, c.eps,
                                              lc.rope_base);
        if (decode) {
            const bool wrote = g4::launch_flash_decode_q8_fast(
                st, q_, L.k_qs, L.k_d, L.v_qs, L.v_d, L.k_norm, L.rope_freqs, pos, fd_, att_, M, c.n_head,
                lc.n_head_kv, hd, L.cap, lc.swa ? c.n_swa : 0, batch_max_pos_, lc.rope_base, lc.k_eq_v, kFdMaxSplits,
                kmp, 0, q8a_, M > 1 ? positions : nullptr);
            if (!wrote) g4::launch_quantize_q8_1(st, att_, q8a_, M, Q);
        } else {
            g4::launch_flash_prefill_q8_fast(st, q_, L.k_qs, L.k_d, L.v_qs, L.v_d, L.k_norm, L.rope_freqs, pos, att_,
                                             M, c.n_head, lc.n_head_kv, hd, L.cap, lc.swa ? c.n_swa : 0,
                                             batch_max_pos_, lc.rope_base, lc.k_eq_v,
                                             lc.swa && !chunk_images_.empty() ? d_reach_ : nullptr,
                                             e_, e_bytes_);
            g4::launch_quantize_q8_1(st, att_, q8a_, M, Q);
        }
        linear(st, L.wo, q8a_, proj_, M, E, Q);
        // FP32 pre2 rows are written only where CPU experts read them.
        const bool cpu_layer = hybrid_ && cpu_.has_cold(il);
        const bool last = il + 1 == c.n_layer;
        const bool save_hidden = verify || M == 1;
        const float* next = last ? output_norm_ : layers_[std::size_t(il) + 1].attn_norm;
        block_q8_1* q8_out = last ? nullptr : q8a_;
        float* f32_out = last ? (save_hidden ? d_h_nextn_ : proj_) : nullptr;
        if (decode && L.q4_routed && L.q4_shared && (cached_ || (!cpu_layer && !overlap))) {
            const gpu::MoeStep step{x_, proj_, L.post_attn, L.ffn_norm, L.pre2, L.router_scale, L.router, L.down_scale,
                                      L.gate, L.up, L.down, L.exp_gate_up, L.exp_down, L.table, L.gate_up_stride, L.down_stride,
                                      L.post1, L.post2, L.post, L.out_scale, next, q8f_, q8p_, q8m_, dact_, rin_, rlog_, wts_,
                                      mlp_, moe_, ids_, q8_out, f32_out};
            if (cached_) gpu::launch_moe_step(st, gpu::CachedMoeStep{step, cache_.view(), d_log_, il}, moe_parts_, M, c.ff, c.eps);
            else gpu::launch_moe_step(st, step, moe_parts_, M, c.ff, c.eps);
            continue;
        }
        gpu::launch_moe_prep(st, x_, proj_, L.post_attn, L.ffn_norm, L.pre2, L.router_scale, q8f_, q8p_, rin_,
                             cpu_layer ? pre2_ : nullptr, M, E, c.eps);
        if (overlap) {
            HIP_OK(hipEventRecord(ff_ready_, st));
            HIP_OK(hipStreamWaitEvent(shared_stream_, ff_ready_, 0));
            shared_ffn(shared_stream_, L, M);
            HIP_OK(hipEventRecord(ff_done_, shared_stream_));
        }
        const int* table = cached_ ? zeros_ : L.table;
        gpu::launch_router_topk(st, rin_, L.router, L.down_scale, rlog_, ids_, wts_, counter_, table, groups_,
                                M, E, X, K);
        int32_t target_seq = 0;
        if (cpu_layer) {
            HIP_OK(rdna4::runtime::copy_pinned(h_ids_, ids_, std::size_t(M) * K * 4, hipMemcpyDeviceToHost, st));
            HIP_OK(rdna4::runtime::copy_pinned(h_wts_, wts_, std::size_t(M) * K * 4, hipMemcpyDeviceToHost, st));
            HIP_OK(rdna4::runtime::copy_pinned(h_pre2_, pre2_, std::size_t(M) * E * 4, hipMemcpyDeviceToHost, st));
            target_seq = ++route_seq_;
            k_signal_route_flag<<<1, 1, 0, st>>>(d_route_flag_, target_seq);
            HIP_OK(hipGetLastError());
        }
        if (!overlap) shared_ffn(st, L, M);
        // Routed experts resident in VRAM.
        const float* rows = moe_;
        int rows_per_token = 1;
        const auto& file = model_.layers[std::size_t(il)];
        // Tiles of either part of the experts, up: gate and up.
        const auto tiles = [&](bool up, const block_q8_1* X, int x_div, float* Y, const std::uint64_t* where) {
            const void* W = where ? nullptr : up ? L.exp_gate_up : L.exp_down;
            const auto* scale = up ? nullptr : wts_;
            const int n = up ? 2 * EF : E, k = up ? E : EF;
            const std::size_t stride = up ? L.gate_up_stride : L.down_stride, at = up ? 0 : c.gate_up_bytes(il);
            if (L.q4_routed) gpu::launch_moe_gemm(st, W, table, tiles_, n_tiles_, max_tiles_, perm_, X, x_div, Y, scale, n, k, stride, where, at);
            else gpu::launch_block_moe_gemm(st, up ? file.gate_up_exps.type : file.down_exps.type, W, table, tiles_, n_tiles_, max_tiles_, perm_, X, x_div,
                                            Y, scale, n, k, stride, where, at);
        };
        if (decode && (!L.q4_routed || cached_)) {
            gpu::BlockExperts e{file.gate_up_exps.type, file.down_exps.type, static_cast<const std::uint8_t*>(L.exp_gate_up),
                                static_cast<const std::uint8_t*>(L.exp_down), L.gate_up_stride, L.down_stride, L.table, cached_, {}, c.gate_up_bytes(il), d_log_, il};
            if (cached_) e.cache = cache_.view();
            gpu::launch_block_experts(st, e, ids_, wts_, q8p_, block_routes_, dact_, moe_, M);
        } else if (cached_) {
            gpu::launch_route_build(st, ids_, table, M, X, K, perm_, tiles_, n_tiles_, max_tiles_, prompt_use_ + il * X);
            const auto* fetches = reinterpret_cast<const gpu::ExpertFetch*>(prompt_plan_ + prompt_tables_bytes());
            for (const auto& round : rounds_[std::size_t(il)]) {
                const auto* where = reinterpret_cast<const std::uint64_t*>(prompt_plan_) + round.table;
                // Cache slots fit the largest layer; transfer only this layer's payload.
                gpu::launch_fetch(st, fetches + round.first, round.fetches, n_tiles_, c.gate_up_bytes(il) + c.down_bytes(il));
                tiles(true, q8p_, K, h_, where);
                gpu::launch_moe_geglu(st, h_, ids_, table, a_, M * K, EF, where);
                tiles(false, a_, 1, e_, where);
            }
            rows = e_;
            rows_per_token = K;
        } else if (L.slots == 0) {
            // CPU-only layer: no GPU expert launches. The per-route path of launch_combine masks every route
            // (table is all -1) and never reads `rows`, so moe = 0.0f + extra exactly as the zero sum of the
            // skipped kernels would give.
            rows_per_token = K;
        } else if (M == 1) {
            gpu::launch_expert_gate_up(st, L.exp_gate_up, L.table, ids_, q8p_, dact_, M, E, EF, K,
                                       L.gate_up_stride);
            gpu::launch_expert_down_sum(st, L.exp_down, L.table, ids_, wts_, dact_, moe_, M, E, EF, K, L.down_stride);
        } else if (decode) {
            gpu::launch_grouped_experts(st, L.exp_gate_up, L.exp_down, L.table, ids_, wts_, groups_, q8p_, dact_,
                                       moe_, M, E, L.gate_up_stride, L.down_stride);
        } else {
            gpu::launch_route_build(st, ids_, L.table, M, X, K, perm_, tiles_, n_tiles_, max_tiles_);
            tiles(true, q8p_, K, h_, nullptr);
            gpu::launch_moe_geglu(st, h_, ids_, L.table, a_, M * K, EF);
            tiles(false, a_, 1, e_, nullptr);
            rows = e_;
            rows_per_token = K;
        }
        const float* extra = nullptr;
        if (cpu_layer) {
            // Flush WDDM queue and spin on mapped host flag (~2 us vs ~300 us hipEventSynchronize),
            // overlapping CPU cold experts with the dense FFN + resident GPU experts enqueued above.
            done_.submit(st);
            while (*h_route_flag_ < target_seq) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
            float* host_out = h_extra_[il & 1];
            if (cpu_.run(il, M, h_pre2_, h_ids_, h_wts_, host_out)) {
                HIP_OK(rdna4::runtime::copy_pinned(d_extra_, host_out, std::size_t(M) * E * 4, hipMemcpyHostToDevice, st));
                extra = d_extra_;
            }
            if (decode) misses_ += cpu_.last_routes(), cpu_routes_ += cpu_.last_routes();
        }
        if (overlap) HIP_OK(hipStreamWaitEvent(st, ff_done_, 0));
        gpu::launch_combine(st, x_, mlp_, rows, rows_per_token, ids_, table, extra, L.post1, L.post2, L.post,
                            L.out_scale, next, q8_out, f32_out, M, E, c.eps);
    }
    if (want_logits_ && l1 == c.n_layer) {
        const int rows = verify ? M : 1;
        const float* hidden = (verify || M == 1) ? d_h_nextn_ : proj_ + std::size_t(M - 1) * E;
        if (draft_.loaded && !verify && M > 1) {
            HIP_OK(rdna4::runtime::copy_pinned(d_h_nextn_, hidden, std::size_t(E) * 4, hipMemcpyDeviceToDevice, st));
        }
        g4::launch_quantize_q8_1(st, hidden, q8a_, rows, E);
        linear(st, tok_embd_, q8a_, logits_, rows, c.n_vocab, E);
        g4::launch_softcap(st, logits_, std::int64_t(rows) * c.n_vocab, c.softcap);
        gpu::launch_argmax(st, logits_, rows, c.n_vocab, argmax_scratch_, d_argmax_,
                           d_compact_ ? &d_compact_->argmax : nullptr);
    }
}

void EngineImpl::load_draft(const std::string& path) {
    const auto& c = cfg();
    g4::GGUFFile df;
    std::string err;
    if (!df.open(path, err)) throw std::invalid_argument("Gemma 26B A4B MTP: " + err);
    const std::string arch = df.get_str("general.architecture", "");
    if (arch != "gemma4-assistant")
        throw std::invalid_argument("Gemma 26B A4B MTP expects gemma4-assistant GGUF, got '" + arch + "'");
    const std::string p = arch + ".";
    const int embd_out = df.get_i32(p + "embedding_length_out", 0);
    if (embd_out != c.n_embd)
        throw std::invalid_argument("Gemma 26B A4B MTP backbone dim mismatch: expected " + std::to_string(c.n_embd) +
                                    ", got " + std::to_string(embd_out));
    const auto* tok_t = df.find_tensor("token_embd.weight");
    if (!tok_t || int(tok_t->ne[1]) != c.n_vocab)
        throw std::invalid_argument("Gemma 26B A4B MTP vocabulary mismatch");
    const Bytes before_bytes = device_bytes_;
    constexpr std::uint32_t kMatrix = ~0u; // Any format that the kernels read.
    auto upload_t = [&](const std::string& name, bool required, std::uint32_t expect_type) -> void* {
        const auto* t = df.find_tensor(name);
        if (!t) {
            if (required) throw std::invalid_argument("Gemma 26B A4B MTP missing tensor " + name);
            return nullptr;
        }
        if (expect_type == kMatrix ? !g4::reads_blocks(t->type, std::int32_t(t->ne[0])) : t->type != GGMLType(expect_type))
            throw std::invalid_argument("Gemma 26B A4B MTP unsupported type on " + name);
        std::vector<std::uint8_t> buf(t->nbytes);
        if (!df.read_tensor(*t, buf.data()))
            throw std::runtime_error("Gemma 26B A4B MTP read failed on " + name);
        void* dev = alloc<void>(t->nbytes);
        HIP_OK(hipMemcpy(dev, buf.data(), t->nbytes, hipMemcpyHostToDevice));
        types_[dev] = t->type;
        return dev;
    };
    auto upload_f = [&](const std::string& name, bool required) -> float* {
        return static_cast<float*>(upload_t(name, required, kGgmlF32));
    };
    auto& d = draft_;
    d.n_layer = df.get_i32(p + "nextn_predict_layers", df.get_i32(p + "block_count", 4));
    d.n_embd = df.get_i32(p + "embedding_length", 1024);
    d.n_embd_backbone = embd_out;
    d.n_vocab = c.n_vocab;
    d.n_swa = df.get_i32(p + "attention.sliding_window", c.n_swa);
    d.eps = df.get_f32(p + "attention.layer_norm_rms_epsilon", c.eps);
    const int hd_glb = df.get_i32(p + "attention.key_length", c.head_dim_glb);
    const int hd_swa = df.get_i32(p + "attention.key_length_swa", c.head_dim_swa);
    const float rb_glb = df.get_f32(p + "rope.freq_base", c.rope_base_glb);
    const float rb_swa = df.get_f32(p + "rope.freq_base_swa", c.rope_base_swa);
    const auto swa_pat = df.get_bool_arr(p + "attention.sliding_window_pattern");
    const auto head_arr = df.get_u32_arr(p + "attention.head_count");
    const auto ff_arr = df.get_u32_arr(p + "feed_forward_length");
    const int def_head = df.get_i32(p + "attention.head_count", 16);
    const int def_ff = df.get_i32(p + "feed_forward_length", 8192);

    d.pre_proj = upload_t("nextn.pre_projection.weight", true, kMatrix);
    d.post_proj = upload_t("nextn.post_projection.weight", true, kMatrix);
    d.output = upload_t("token_embd.weight", true, kMatrix);
    d.output_norm = upload_f("output_norm.weight", true);
    float* global_rf = upload_f("rope_freqs.weight", false);

    d.layers.resize(std::size_t(d.n_layer));
    int max_q_dim = 0, max_ff = 0;
    for (int il = 0; il < d.n_layer; ++il) {
        auto& dl = d.layers[std::size_t(il)];
        const std::string pfx = "blk." + std::to_string(il) + ".";
        dl.is_swa = std::size_t(il) < swa_pat.size() ? swa_pat[std::size_t(il)] : (il + 1 < d.n_layer);
        dl.kv_source = dl.is_swa ? (c.n_layer - 2) : (c.n_layer - 1);
        const auto& tgt_kv = c.layers[std::size_t(dl.kv_source)];
        dl.n_head_q = std::size_t(il) < head_arr.size() ? int(head_arr[std::size_t(il)]) : def_head;
        dl.n_head_kv = tgt_kv.n_head_kv;
        dl.head_dim = dl.is_swa ? hd_swa : hd_glb;
        dl.d_ff = std::size_t(il) < ff_arr.size() ? int(ff_arr[std::size_t(il)]) : def_ff;
        dl.k_eq_v = tgt_kv.k_eq_v;
        dl.rope_base = dl.is_swa ? rb_swa : rb_glb;
        max_q_dim = std::max(max_q_dim, dl.n_head_q * dl.head_dim);
        max_ff = std::max(max_ff, dl.d_ff);

        dl.attn_norm = upload_f(pfx + "attn_norm.weight", true);
        dl.attn_q_norm = upload_f(pfx + "attn_q_norm.weight", true);
        dl.attn_post_norm = upload_f(pfx + "post_attention_norm.weight", true);
        dl.ffn_norm = upload_f(pfx + "ffn_norm.weight", true);
        dl.ffn_post_norm = upload_f(pfx + "post_ffw_norm.weight", true);
        dl.out_scale = upload_f(pfx + "layer_output_scale.weight", false);
        if (!dl.is_swa) {
            dl.rope_freqs = upload_f(pfx + "rope_freqs.weight", false);
            if (!dl.rope_freqs) dl.rope_freqs = global_rf;
        }
        dl.wq = upload_t(pfx + "attn_q.weight", true, kMatrix);
        dl.wo = upload_t(pfx + "attn_output.weight", true, kMatrix);
        dl.ffn_gate = upload_t(pfx + "ffn_gate.weight", true, kMatrix);
        dl.ffn_up = upload_t(pfx + "ffn_up.weight", true, kMatrix);
        dl.ffn_down = upload_t(pfx + "ffn_down.weight", true, kMatrix);
    }
    const int max_q8_k = std::max({2 * d.n_embd_backbone, max_q_dim, max_ff, d.n_embd});
    d.d_emb = alloc<float>(std::size_t(d.n_embd_backbone) * 4);
    d.d_xh = alloc<float>(std::size_t(2 * d.n_embd_backbone) * 4);
    d.d_x = alloc<float>(std::size_t(d.n_embd) * 4);
    d.d_norm = alloc<float>(std::size_t(d.n_embd) * 4);
    d.d_q = alloc<float>(std::size_t(max_q_dim) * 4);
    d.d_att = alloc<float>(std::size_t(max_q_dim) * 4);
    d.d_proj = alloc<float>(std::size_t(d.n_embd) * 4);
    d.d_ff_gate = alloc<float>(std::size_t(max_ff) * 4);
    d.d_ff_up = alloc<float>(std::size_t(max_ff) * 4);
    d.d_h_cur = alloc<float>(std::size_t(d.n_embd_backbone) * 4);
    d.d_q8 = alloc<block_q8_1>(std::size_t(max_q8_k / kQK) * sizeof(block_q8_1));
    d.vram_bytes = device_bytes_ - before_bytes;
    d.loaded = true;
    std::fprintf(stderr, "[mofu] gemma4-26b-a4b MTP: loaded %d layers (embd=%d backbone=%d, %.1f MiB VRAM)\n",
                 d.n_layer, d.n_embd, d.n_embd_backbone, double(d.vram_bytes) / double(kMiB));
}

std::int32_t EngineImpl::draft_step(std::int32_t token, int pos, int step_idx, std::span<const float>* staged) {
    if (!draft_.loaded) throw std::logic_error("Gemma 26B A4B MTP draft is not loaded");
    const auto& c = cfg();
    auto& d = draft_;
    hipStream_t st = stream_;
    const auto t0 = profile_ ? Clock::now() : Clock::time_point{};
    HIP_OK(hipSetDevice(opt_.device));
    h_io_[0] = token;
    h_io_[1] = pos;
    HIP_OK(rdna4::runtime::copy_pinned(d_tokens_, h_io_, 2 * sizeof(int32_t), hipMemcpyHostToDevice, st));
    const int32_t* draft_pos = d_tokens_ + 1;

    // 1. Target embedding + concat [emb, h_in] -> pre_proj -> d_x
    g4::launch_embed_lookup(st, types_.at(tok_embd_), tok_embd_, 0, c.n_vocab, d.n_embd_backbone,
                            d_tokens_, 1, std::sqrt(float(d.n_embd_backbone)), d.d_emb);
    const float* h_src = (step_idx == 0)
        ? (d_h_nextn_ + std::size_t(h_nextn_row_) * std::size_t(d.n_embd_backbone))
        : d.d_h_cur;
    g4::launch_concat_lastdim(st, d.d_emb, h_src, d.d_xh, 1, d.n_embd_backbone);
    g4::launch_quantize_q8_1(st, d.d_xh, d.d_q8, 1, 2 * d.n_embd_backbone);
    linear(st, d.pre_proj, d.d_q8, d.d_x, 1, d.n_embd, 2 * d.n_embd_backbone);

    // 2. 4 draft transformer layers sharing target layers 28 (SWA) and 29 (Global) KV caches
    for (int il = 0; il < d.n_layer; ++il) {
        const auto& dl = d.layers[std::size_t(il)];
        const auto& dl_kv = layers_[std::size_t(dl.kv_source)];
        const int q_dim = dl.n_head_q * dl.head_dim;
        if (il == 0) g4::launch_rms_norm_q8_1(st, d.d_x, dl.attn_norm, d.d_q8, nullptr, 1, d.n_embd, d.eps);
        linear(st, dl.wq, d.d_q8, d.d_q, 1, q_dim, d.n_embd);
        g4::launch_qnorm_rope_neox_fast(st, d.d_q, dl.attn_q_norm, dl.rope_freqs, draft_pos, 1,
                                        dl.n_head_q, dl.head_dim, d.eps, dl.rope_base);
        const bool wrote = g4::launch_flash_decode_q8_fast(
            st, d.d_q, dl_kv.k_qs, dl_kv.k_d, dl_kv.v_qs, dl_kv.v_d,
            dl_kv.k_norm, dl_kv.rope_freqs, draft_pos, fd_, d.d_att,
            1, dl.n_head_q, dl.n_head_kv, dl.head_dim, dl_kv.cap,
            dl.is_swa ? d.n_swa : 0, kv_max_pos_, dl.rope_base, dl.k_eq_v,
            kFdMaxSplits, nullptr, 0, d.d_q8, nullptr);
        if (!wrote) g4::launch_quantize_q8_1(st, d.d_att, d.d_q8, 1, q_dim);
        linear(st, dl.wo, d.d_q8, d.d_proj, 1, d.n_embd, q_dim);
        g4::launch_post_norm_add_pre_norm_q8_1(st, d.d_x, d.d_proj, dl.attn_post_norm, nullptr,
                                               dl.ffn_norm, d.d_q8, nullptr, 1, d.n_embd, d.eps);
        block_q8_1* ff_q8 = reinterpret_cast<block_q8_1*>(d.d_ff_gate);
        gate_up(st, dl.ffn_gate, dl.ffn_up, d.d_q8, ff_q8, 1, dl.d_ff, d.n_embd);
        linear(st, dl.ffn_down, ff_q8, d.d_proj, 1, d.n_embd, dl.d_ff);
        const bool has_next = (il + 1 < d.n_layer);
        g4::launch_post_norm_add_pre_norm_q8_1(st, d.d_x, d.d_proj, dl.ffn_post_norm, dl.out_scale,
                                               has_next ? d.layers[std::size_t(il + 1)].attn_norm : d.output_norm,
                                               d.d_q8, nullptr, 1, d.n_embd, d.eps);
    }

    // 3. Post-projection for next draft step + draft LM head argmax
    linear(st, d.post_proj, d.d_q8, d.d_h_cur, 1, d.n_embd_backbone, d.n_embd);
    linear(st, d.output, d.d_q8, logits_, 1, d.n_vocab, d.n_embd);
    gpu::launch_argmax(st, logits_, 1, d.n_vocab, argmax_scratch_, d_argmax_);
    if (staged) *staged = stage_logits(1);
    HIP_OK(done_.finish(st));
    if (profile_)
        std::fprintf(stderr, "[mofu] gemma4-26b-a4b draft step=%d pos=%d %.3f ms\n", step_idx, pos, elapsed_ms(t0));
    if (h_argmax_[1]) throw std::runtime_error("Gemma 26B A4B MTP produced non-finite logits");
    return h_argmax_[0];
}

void EngineImpl::verify_batch(const std::int32_t* tokens, int n, int pos, float* logits_all, std::int32_t* argmax_all,
                              std::span<const float>* staged) {
    const auto& c = cfg();
    if (n <= 0 || n > kMaxDecodeRows || pos < 0 || unsigned(pos) + unsigned(n) > opt_.context)
        throw std::invalid_argument("Gemma 26B A4B verify: invalid span");
    for (int i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= c.n_vocab) throw std::invalid_argument("Gemma 26B A4B verify: token out of range");
    const auto t0 = profile_ ? Clock::now() : Clock::time_point{};
    HIP_OK(hipSetDevice(opt_.device));
    const bool graph = run_chunk(tokens, n, pos, true, true);
    std::span<const float> rows;
    if (logits_all || staged) rows = stage_logits(n);
    HIP_OK(done_.finish(stream_));
    if (logits_all) std::memcpy(logits_all, rows.data(), rows.size_bytes());
    if (staged) *staged = rows;
    settle();
    if (profile_)
        std::fprintf(stderr, "[mofu] gemma4-26b-a4b verify rows=%d pos=%d %s %.3f ms\n",
                     n, pos, graph ? "graph" : "eager", elapsed_ms(t0));
    if (argmax_all) {
        for (int r = 0; r < n; ++r) {
            if (h_argmax_[2 * r + 1]) throw std::runtime_error("Gemma 26B A4B verify produced non-finite logits");
            argmax_all[r] = h_argmax_[2 * r];
        }
    }
}

void EngineImpl::commit_verify(int new_kv_max_pos, int accepted_row) {
    kv_max_pos_ = new_kv_max_pos;
    h_nextn_row_ = accepted_row;
}

// Returns false (and disables graphs for the engine) when the runtime cannot capture / instantiate; the caller then
// runs the step eagerly instead of failing every subsequent decode.
bool EngineImpl::decode_graph(int M, bool verify, const int32_t* positions) {
    auto& cached = graphs_[std::size_t(M - 1)];
    const int eff = batch_max_pos_ + 1;
    // WMMA splits grow with depth / 32 until capped. The legacy global attention changes at these four boundaries.
    // Multi-row graphs are admitted only at the shared FlashDecode launcher's stable split limit.
    const int key = M == 1 ? 5 * std::min(eff / 32, kFdMaxSplits) +
                                 int(eff > 128) + int(eff > 1024) + int(eff > 4096) + int(eff > 16384)
                           : 0;
    if (cached.exec && cached.split_key != key) {
        HIP_OK(hipGraphExecDestroy(cached.exec));
        cached.exec = nullptr;
    }
    if (!cached.exec) {
        const auto t0 = profile_ ? Clock::now() : Clock::time_point{};
        hipGraph_t g = nullptr;
        hipGraphExec_t exec = nullptr;
        if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
            (void)hipGetLastError();
            graph_failed_ = true;
            std::fprintf(stderr, "[mofu] gemma4-26b-a4b: HIP graph capture unavailable; eager decode\n");
            return false;
        }
        try {
            enqueue_prefix(M, true, verify, positions, graph_layers_);
        } catch (const std::runtime_error& e) {
            (void)hipStreamEndCapture(stream_, &g);
            if (g) (void)hipGraphDestroy(g);
            (void)hipGetLastError();
            if (graph_overlap_) {
                graph_overlap_ = false;
                std::fprintf(stderr, "[mofu] gemma4-26b-a4b: HIP graph overlap failed (%s); retrying on one stream\n",
                             e.what());
                return decode_graph(M, verify, positions);
            }
            graph_failed_ = true;
            std::fprintf(stderr, "[mofu] gemma4-26b-a4b: HIP graph capture failed (%s); eager decode\n", e.what());
            return false;
        }
        const hipError_t end = hipStreamEndCapture(stream_, &g);
        const hipError_t inst = end == hipSuccess && g ? hipGraphInstantiate(&exec, g, nullptr, nullptr, 0) : end;
        if (g) (void)hipGraphDestroy(g);
        if (inst != hipSuccess || !exec) {
            if (exec) (void)hipGraphExecDestroy(exec);
            (void)hipGetLastError();
            if (graph_overlap_) {
                graph_overlap_ = false;
                std::fprintf(stderr, "[mofu] gemma4-26b-a4b: HIP graph overlap instantiate failed (%s); "
                             "retrying on one stream\n", hipGetErrorString(inst));
                return decode_graph(M, verify, positions);
            }
            graph_failed_ = true;
            std::fprintf(stderr, "[mofu] gemma4-26b-a4b: HIP graph instantiate failed (%s); eager decode\n",
                         hipGetErrorString(inst));
            return false;
        }
        cached = {exec, key};
        if (profile_)
            std::fprintf(stderr, "[mofu] gemma4-26b-a4b graph capture rows=%d %.3f ms\n", M, elapsed_ms(t0));
    }
    HIP_OK(hipGraphLaunch(cached.exec, stream_));
    return true;
}

// Graphs read token, position and KV bounds from StepArgs, with recapture on a split-key change.
void EngineImpl::rewind(int new_pos) {
    if (stream_) {
        HIP_OK(hipSetDevice(opt_.device));
        HIP_OK(hipStreamSynchronize(stream_));
    }
    kv_max_pos_ = new_pos - 1;
    batch_max_pos_ = new_pos - 1;
    h_nextn_row_ = 0;
}

void EngineImpl::reset() {
    rewind(0);
    if (h_route_flag_) {
        // The stream has drained so an earlier signal cannot race the flag reset.
        route_seq_ = 0;
        *h_route_flag_ = 0;
    }
    restore_elastic();
}

bool EngineImpl::run_chunk(const std::int32_t* tokens, int M, int pos, bool want_out, bool verify,
                           std::span<const rdna4::ImageInput> images) {
    const auto& c = cfg();
    ensure_kv(unsigned(pos + M));
    if (cached_) {
        if (M > kMaxDecodeRows) begin_prompt();
        else if (prompt_) end_prompt();
        else if (step_rows_) { // Of a prompt of a few tokens: nobody has waited for them yet.
            HIP_OK(done_.finish(stream_));
            settle();
        }
        step_rows_ = M <= kMaxDecodeRows ? M : 0;
    } else if (M <= kMaxDecodeRows) {
        routes_ += std::uint64_t(M) * std::uint64_t(c.n_used) * std::uint64_t(c.n_layer); // settle() counts them with the cache.
    }
    batch_max_pos_ = std::max(kv_max_pos_, pos + M - 1);
    want_logits_ = want_out;
    int32_t positions[kMaxDecodeRows] = {};
    if (M <= kMaxDecodeRows)
        for (int i = 0; i < M; ++i) positions[i] = pos + i;
    bool graph = graph_layers_ > 0 && !graph_failed_ && want_out && (M == 1 || (verify && verify_graph_));
    if (graph && M > 1) {
        for (int il = 0; il < graph_layers_; ++il) {
            const auto& lc = c.layers[std::size_t(il)];
            if (!g4::flash_decode_verify_graph_stable(lc.head_dim, c.n_head, lc.n_head_kv, lc.k_eq_v,
                                                      lc.swa ? c.n_swa : 0, kFdMaxSplits, positions, M)) {
                graph = false;
                break;
            }
        }
    }
    bool replayed = false;
    if (graph) {
        for (int i = 0; i < M; ++i) {
            h_step_->tokens[i] = tokens[i];
            h_step_->positions[i] = positions[i];
        }
        h_step_->kv_max_pos = batch_max_pos_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        replayed = decode_graph(M, verify, positions);
        // Hybrid: the graph covered the GPU-only prefix; the tail reads positions from the same StepArgs.
        if (replayed && graph_layers_ < c.n_layer) enqueue_tail(M, graph_layers_, verify, positions, true);
    }
    if (!replayed) {
        // A forward may enqueue several chunks before waiting. Keep each pending copy's pinned source intact.
        auto* host_tokens = h_io_ + pos;
        auto* host_positions = h_io_ + opt_.context + pos;
        for (int i = 0; i < M; ++i) {
            host_tokens[i] = tokens[i];
            host_positions[i] = pos + i;
        }
        const std::size_t bytes = std::size_t(M) * sizeof(int32_t);
        HIP_OK(hipMemcpyAsync(d_tokens_, host_tokens, bytes, hipMemcpyHostToDevice, stream_));
        HIP_OK(hipMemcpyAsync(d_pos_, host_positions, bytes, hipMemcpyHostToDevice, stream_));
        bool any = false;
        auto* reach = h_io_ + 2 * std::size_t(opt_.context) + pos;
        rdna4::runtime::for_images(images, std::size_t(pos), std::size_t(M), [&](const auto& image, std::size_t row) {
            if (!any) std::copy_n(host_positions, M, reach);
            any = true;
            std::fill_n(reach + row, image.tokens(), int32_t(image.begin + image.tokens() - 1));
        });
        if (any) {
            HIP_OK(hipMemcpyAsync(d_reach_, reach, bytes, hipMemcpyHostToDevice, stream_));
            chunk_images_ = images;
            chunk_pos_ = pos;
        }
        enqueue_layers(M, false, false, verify, positions, 0, c.n_layer);
        chunk_images_ = {};
    }
    kv_max_pos_ = batch_max_pos_;
    return replayed;
}

void EngineImpl::forward(const std::int32_t* tokens, int n, int pos, float* logits, std::int32_t* argmax,
                         std::span<const rdna4::ImageInput> images) {
    const auto& c = cfg();
    if (n <= 0 || pos < 0 || unsigned(pos) + unsigned(n) > opt_.context)
        throw std::invalid_argument("Gemma 26B A4B: token span exceeds the loaded context");
    for (int i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= c.n_vocab) throw std::invalid_argument("Gemma 26B A4B: token out of range");
    const auto t0 = profile_ ? Clock::now() : Clock::time_point{};
    HIP_OK(hipSetDevice(opt_.device));
    const bool want = logits || argmax;
    bool graph = false;
    for (int off = 0; off < n;) {
        // A prefix-cache hit replays the last row through decode. Use that same
        // path on the first text prefill without changing earlier batch boundaries.
        int m = int(rdna4::runtime::image_batch(images, std::size_t(pos + off), std::size_t(n - off), opt_.batch));
        if (split_last_ && want && images.empty() && m > 1 && off + m == n) --m;
        graph = run_chunk(tokens + off, m, pos + off, want && off + m == n, false, images);
        off += m;
    }
    if (logits) read_logits(logits);
    else HIP_OK(done_.finish(stream_));
    if (prompt_) end_prompt();
    settle();
    if (profile_)
        std::fprintf(stderr, "[mofu] gemma4-26b-a4b forward rows=%d pos=%d %s %.3f ms\n",
                     n, pos, graph ? "graph" : "eager", elapsed_ms(t0));
    if (argmax) {
        if (h_argmax_[1]) throw std::runtime_error("Gemma 26B A4B produced non-finite logits");
        *argmax = h_argmax_[0];
    }
    h_nextn_row_ = 0;
}

void EngineImpl::read_logits(float* logits) {
    const auto bytes = std::size_t(cfg().n_vocab) * sizeof(float);
    HIP_OK(rdna4::runtime::copy_pinned(h_logits_, logits_, bytes, hipMemcpyDeviceToHost, stream_));
    HIP_OK(done_.finish(stream_));
    std::memcpy(logits, h_logits_, bytes);
}

bool EngineImpl::forward_compact(std::int32_t token, int pos, const rdna4::SamplerConfig& config,
                                 rdna4::CompactLogits& out) {
    if (!has_compact_decode() || config.temperature <= 0 || config.repeat_penalty != 1)
        throw std::logic_error("Gemma 26B A4B: unsupported compact decode");
    HIP_OK(hipSetDevice(opt_.device));
    const auto start = profile_ ? Clock::now() : Clock::time_point{};
    const bool graph = run_chunk(&token, 1, pos, true);
    const double gap = config.min_p > 0 ? std::log(double(config.min_p)) : -20.0;
    const double offset = double(config.temperature) * gap;
    // Enqueue behind the graph (or eager tail). Per-request sampling parameters
    // can change independently of the cached graph and its argument buffers.
    const bool bound_tail = !config.top_k && config.min_p == 0 && config.top_p < 1;
    const double inv_temp = bound_tail ? 1.0 / double(config.temperature) : 0.0;
    if (bound_tail)
        k_compact_logits<true><<<128, 128, 0, stream_>>>(logits_, cfg().n_vocab, offset, inv_temp, d_compact_);
    else
        k_compact_logits<false><<<128, 128, 0, stream_>>>(logits_, cfg().n_vocab, offset, inv_temp, d_compact_);
    k_publish_compact<<<kMaxCompact / 128, 128, 0, stream_>>>(d_compact_, offset, inv_temp, d_compact_host_);
    HIP_OK(hipGetLastError());
    HIP_OK(done_.finish(stream_));
    settle();
    if (h_compact_->nonfinite) throw std::invalid_argument("sampler requires finite vocabulary logits");
    h_nextn_row_ = 0;
    if (profile_)
        std::fprintf(stderr, "[mofu] gemma4-26b-a4b compact pos=%d %s count=%u %.3f ms\n",
                     pos, graph ? "graph" : "eager", h_compact_->count, elapsed_ms(start));
    if (h_compact_->count > kMaxCompact) {
        out = {};
        return false;
    }
    out = {{h_compact_->entries, h_compact_->count}, std::size_t(cfg().n_vocab), h_compact_->omitted_logit_upper};
    if (h_compact_->bounded_tail) {
        out.tail_lower = double(h_compact_->tail_lower) * 0x1p-60;
        out.tail_upper = double(h_compact_->tail_upper) * 0x1p-60;
    }
    return true;
}
} // namespace

std::unique_ptr<Engine> Engine::create(const Options& o) {
    auto e = std::make_unique<EngineImpl>(o);
    e->load();
    return e;
}

} // namespace g4moe
