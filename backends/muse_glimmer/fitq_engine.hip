// Native Windows RDNA 4 (gfx1200 / gfx1201) GPU backend for Muse-Glimmer FITQ-Lightning checkpoints (t4).
// Supports target-only inference plus FITQ DFlash-2 (5l-kor / 3l-kor) and GGUF DFlash-2 speculative drafters
// on a single 16 GB GPU, using shared FITQ 1.0 linear kernels (include/rdna4/fitq_kernels.hpp) and Muse kernels.
#include "backend.hpp"
#include "config.hpp"
#include "dflash.hpp"
#include "fitq_model.hpp"
#include "kernels.hpp"
#include "../gemma4/gguf.hpp"
#include "../../src/runtime/tp2_hip_graph.hpp"
#include <rdna4/draft_window.hpp>
#include <rdna4/fitq_format.hpp>
#include <rdna4/fitq_kernels.hpp>
#include <rdna4/hardware.hpp>
#include <rdna4/prefix_cache.hpp>
#include <rdna4/runtime/host_objects.hpp>
#include <rdna4/runtime/stream_done.hpp>
#include <rdna4/speculative.hpp>

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace mg {
namespace {

using rdna4::Bytes;
using rdna4::MiB;
using rdna4::fitq::File;
using rdna4::fitq::Kind;
using rdna4::fitq::Tensor;
using rdna4::fitq::gpu::MatrixDesc;
using rdna4::fitq::gpu::PreparedActivation;
using rdna4::runtime::DeviceMemory;
using rdna4::runtime::MappedFile;
using rdna4::runtime::Pinned;
using rdna4::runtime::StreamDone;

constexpr size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

void hip_check(hipError_t e, const char* what) {
    if (e != hipSuccess)
        throw std::runtime_error(std::string("Muse FITQ ") + what + ": " + hipGetErrorString(e));
}

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("Muse FITQ: " + msg);
}

bool env_flag(const char* key, bool def) {
    if (const char* e = std::getenv(key); e && *e) return std::atoi(e) != 0;
    return def;
}

int env_int(const char* key, int def) {
    if (const char* e = std::getenv(key); e && *e) return std::atoi(e);
    return def;
}

// ---- Lightweight helper kernels (FP32 glue for FITQ linear layers) ----

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Staged BF16 embedding rows [M, dim] -> weightless RMSNorm -> x_out [M, dim] FP32,
// and fused layer-0 pre-attn RMSNorm(attn0_w, eps) -> norm_out [M, dim] FP32.
__global__ __launch_bounds__(256) void k_bf16_embd_rmsnorm(
    const std::uint16_t* __restrict__ embd_bf16,
    const float* __restrict__ attn0_w,
    float* __restrict__ x_out,
    float* __restrict__ norm_out,
    int32_t dim,
    float eps) {
    __shared__ float s_warp[8];
    const int m = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const std::uint16_t* src = embd_bf16 + std::size_t(m) * dim;
    float* xrow = x_out + std::size_t(m) * dim;
    float* nrow = norm_out + std::size_t(m) * dim;

    float ss0 = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = __uint_as_float(static_cast<std::uint32_t>(src[i]) << 16);
        xrow[i] = v;
        ss0 += v * v;
    }
    ss0 = warp_sum32(ss0);
    if (lane == 0) s_warp[wid] = ss0;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        sum = warp_sum32(sum);
        if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv0 = s_warp[0];

    float ss1 = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = xrow[i] * inv0;
        xrow[i] = v;
        ss1 += v * v;
    }
    if (!attn0_w) return;
    ss1 = warp_sum32(ss1);
    __syncthreads();
    if (lane == 0) s_warp[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        sum = warp_sum32(sum);
        if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv1 = s_warp[0];
    for (int i = tid; i < dim; i += 256) {
        nrow[i] = xrow[i] * inv1 * attn0_w[i];
    }
}

// Raw BF16 -> FP32 (for DFlash-2 drafter anchor/mask embeddings — NO RMSNorm).
__global__ __launch_bounds__(256) void k_bf16_to_f32(
    const std::uint16_t* __restrict__ src,
    float* __restrict__ dst,
    std::int64_t n_elems) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n_elems) {
        dst[i] = __uint_as_float(static_cast<std::uint32_t>(src[i]) << 16);
    }
}

// Fused post_norm(proj, post_w, post_eps) -> x += normed -> optional next_pre_norm(x, next_w, pre_eps) -> next_f32.
// Register-caches proj and updated x for dim <= 8192 (eliminating 2 redundant global passes per norm!).
__global__ __launch_bounds__(256) void k_post_norm_add_pre_norm_f32(
    float* __restrict__ x,
    const float* __restrict__ proj,
    const float* __restrict__ post_w,
    const float* __restrict__ next_pre_w,
    float* __restrict__ next_f32,
    int32_t dim,
    float post_eps,
    float pre_eps) {
    __shared__ float s_warp[8];
    const int m = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float* xrow = x + std::size_t(m) * dim;
    const float* prow = proj + std::size_t(m) * dim;

    if (dim <= 8192) {
        constexpr int kMaxReg = 32;
        float rp[kMaxReg];
        int cnt = 0;
        float ss0 = 0.0f;
        for (int i = tid; i < dim; i += 256) {
            const float v = prow[i];
            rp[cnt++] = v;
            ss0 += v * v;
        }
        ss0 = warp_sum32(ss0);
        if (lane == 0) s_warp[wid] = ss0;
        __syncthreads();
        if (wid == 0) {
            float sum = (lane < 8) ? s_warp[lane] : 0.0f;
            sum = warp_sum32(sum);
            if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + post_eps);
        }
        __syncthreads();
        const float inv_post = s_warp[0];

        float ss1 = 0.0f;
        int j = 0;
        for (int i = tid; i < dim; i += 256, ++j) {
            const float nv = xrow[i] + rp[j] * inv_post * post_w[i];
            xrow[i] = nv;
            rp[j] = nv;
            ss1 += nv * nv;
        }
        if (!next_pre_w || !next_f32) return;
        ss1 = warp_sum32(ss1);
        __syncthreads();
        if (lane == 0) s_warp[wid] = ss1;
        __syncthreads();
        if (wid == 0) {
            float sum = (lane < 8) ? s_warp[lane] : 0.0f;
            sum = warp_sum32(sum);
            if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + pre_eps);
        }
        __syncthreads();
        const float inv_pre = s_warp[0];
        float* nrow = next_f32 + std::size_t(m) * dim;
        j = 0;
        for (int i = tid; i < dim; i += 256, ++j) {
            nrow[i] = rp[j] * inv_pre * next_pre_w[i];
        }
        return;
    }

    float ss0 = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = prow[i];
        ss0 += v * v;
    }
    ss0 = warp_sum32(ss0);
    if (lane == 0) s_warp[wid] = ss0;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        sum = warp_sum32(sum);
        if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + post_eps);
    }
    __syncthreads();
    const float inv_post = s_warp[0];

    float ss1 = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float nv = xrow[i] + prow[i] * inv_post * post_w[i];
        xrow[i] = nv;
        ss1 += nv * nv;
    }
    if (!next_pre_w || !next_f32) return;
    ss1 = warp_sum32(ss1);
    __syncthreads();
    if (lane == 0) s_warp[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        sum = warp_sum32(sum);
        if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + pre_eps);
    }
    __syncthreads();
    const float inv_pre = s_warp[0];
    float* nrow = next_f32 + std::size_t(m) * dim;
    for (int i = tid; i < dim; i += 256) {
        nrow[i] = xrow[i] * inv_pre * next_pre_w[i];
    }
}

// In-place SwiGLU: gate[i] = SiLU(gate[i]) * up[i].
__global__ __launch_bounds__(256) void k_swiglu_f32_inplace(
    float* __restrict__ gate,
    const float* __restrict__ up,
    std::int64_t n_elems) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n_elems) {
        const float g = gate[i];
        const float sg = g / (1.0f + __expf(-g));
        gate[i] = sg * up[i];
    }
}

// Convert Q8_1 [n / 32] blocks to FP32 [n].
__global__ __launch_bounds__(256) void k_q8_1_to_f32(
    const g4::block_q8_1* __restrict__ src,
    float* __restrict__ dst,
    int32_t n_elems) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n_elems) {
        const g4::block_q8_1& b = src[i >> 5];
        dst[i] = b.d * static_cast<float>(b.qs[i & 31]);
    }
}

// Convert FP16 [n] to FP32 [n].
__global__ __launch_bounds__(256) void k_f16_to_f32(
    const std::uint16_t* __restrict__ src,
    float* __restrict__ dst,
    std::int64_t n_elems) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n_elems) {
        dst[i] = static_cast<float>(__builtin_bit_cast(_Float16, src[i]));
    }
}

// ---- Host selector walk supporting FITQ plain8 codebooks (zero-copy mapped) ----

int selector_walk_plain8(
    std::int32_t anchor, int rows, int k, int rank,
    const dfl::Cand* cands, const float* gate,
    const std::uint8_t* pred_codes, const std::uint16_t* pred_scales,
    const std::uint8_t* succ_codes, const std::uint16_t* succ_scales,
    bool use_selector, std::int32_t* out_tok, float* out_prob) {
    std::int32_t prev = anchor;
    std::vector<float> cond(static_cast<size_t>(rank));
    std::vector<float> score(static_cast<size_t>(k));
    for (int i = 0; i < rows; ++i) {
        const dfl::Cand* c = cands + static_cast<size_t>(i) * k;
        int n = 0;
        while (n < k && c[n].id >= 0) ++n;
        if (n == 0) return i;
        if (use_selector) {
            const std::uint8_t* pc = pred_codes + static_cast<size_t>(prev) * rank;
            const float ps = rdna4::fitq::fp16_to_fp32(pred_scales[prev]);
            const float* g = gate + static_cast<size_t>(i) * rank;
            for (int r = 0; r < rank; ++r) {
                cond[static_cast<size_t>(r)] = (static_cast<float>(pc[r]) - 128.0f) * ps * g[r];
            }
        }
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            if (use_selector) {
                const std::int32_t tid = c[j].id;
                const std::uint8_t* sc = succ_codes + static_cast<size_t>(tid) * rank;
                const float ss = rdna4::fitq::fp16_to_fp32(succ_scales[tid]);
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    dot = std::fma(static_cast<float>(sc[r]) - 128.0f, cond[static_cast<size_t>(r)], dot);
                }
                acc = dot * ss;
            }
            score[static_cast<size_t>(j)] = c[j].val + acc;
        }
        int best = 0;
        for (int j = 1; j < n; ++j)
            if (score[static_cast<size_t>(j)] > score[static_cast<size_t>(best)]) best = j;
        double z = 0.0;
        for (int j = 0; j < n; ++j)
            z += std::exp(static_cast<double>(score[static_cast<size_t>(j)] - score[static_cast<size_t>(best)]));
        out_tok[i] = c[best].id;
        out_prob[i] = static_cast<float>(1.0 / z);
        prev = c[best].id;
    }
    return rows;
}

// ---- Model & Layer state ----

struct FitqLayer {
    const float* attn_norm = nullptr;
    const float* attn_post_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* ffn_post_norm = nullptr;
    MatrixDesc wq, wk, wv, wgate, wo;
    MatrixDesc ffn_gate, ffn_up, ffn_down;
};

struct DflLayer {
    const float* attn_conv_base = nullptr;
    const float* attn_norm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const float* ffn_conv_base = nullptr;
    const float* ffn_norm = nullptr;

    // FITQ drafter matrices (when is_fitq == true)
    MatrixDesc attn_conv_proj, ffn_conv_proj;
    MatrixDesc wq, wk, wv, wo;
    MatrixDesc gate, up, down;

    // GGUF drafter weights (when is_fitq == false)
    const std::uint16_t* attn_conv_proj_bf16 = nullptr;
    const std::uint16_t* ffn_conv_proj_bf16 = nullptr;
    const void* wq_q4k = nullptr;
    const void* wk_q4k = nullptr;
    const void* wv_q4k = nullptr;
    const void* wo_q4k = nullptr;
    const void* gate_q4k = nullptr;
    const void* up_q4k = nullptr;
    const void* down_q4k = nullptr;
};

struct DflModel {
    bool is_fitq = false;
    std::string path;
    dfl::DflashConfig cfg;
    std::vector<int> tap_slot;      // [target_n_layers]: tap index or -1
    Bytes gpu_bytes = 0;
    DeviceMemory arena;

    const float* enc_norm = nullptr;
    const float* out_norm = nullptr;
    std::vector<DflLayer> layers;

    // FITQ-specific
    MatrixDesc fc;
    MatrixDesc sel_hidden;
    std::unique_ptr<MappedFile> mapped;
    const std::uint8_t* pred_codes = nullptr;
    const std::uint16_t* pred_scales = nullptr;
    const std::uint8_t* succ_codes = nullptr;
    const std::uint16_t* succ_scales = nullptr;

    // GGUF-specific
    const void* fc_q4k = nullptr;
    const std::uint16_t* sel_hidden_bf16 = nullptr;
    std::vector<std::uint16_t> sel_pred_bf16;
    std::vector<std::uint16_t> sel_succ_bf16;
};

struct FitqModelState {
    rdna4::MuseGlimmerOptions opts;
    MuseConfig cfg;
    int device = 0;
    bool kv_q8 = true;
    std::unique_ptr<MappedFile> mapped;
    const std::uint16_t* host_embd = nullptr; // [n_vocab, n_embd] BF16 in mapped file
    DeviceMemory arena;
    const float* q_norm_const = nullptr;      // [128] = 3.87f
    const float* k_norm_const = nullptr;      // [128] = 1.0f
    const float* output_norm = nullptr;       // [6656] FP32 (no +1 shift)
    MatrixDesc head;                          // [202048, 6656] t4, ri=512, ro=1
    std::vector<FitqLayer> layers;
    std::unique_ptr<DflModel> dfl;            // non-null when MOFU_MUSE_DRAFT is set
    std::mutex session_mutex;
};

static std::optional<Bytes> available_vram(int ordinal, Bytes reserve) {
    const auto hw = rdna4::hardware();
    for (const auto& g : hw.gpus) {
        if (g.hip_ordinal == ordinal) return rdna4::planned_budget(g, reserve);
    }
    size_t free_b = 0, total_b = 0;
    if (hipSetDevice(ordinal) == hipSuccess && hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
        return free_b > reserve ? Bytes(free_b) - reserve : Bytes(0);
    }
    return std::nullopt;
}

static size_t layer_cache_bytes(const MuseConfig& cfg, int32_t il, uint32_t ctx, uint32_t chunk, bool q8) {
    const size_t cells = static_cast<size_t>(cfg.kv_cap(il, static_cast<int32_t>(ctx), static_cast<int32_t>(chunk))) * cfg.n_head_kv;
    return rdna4::kvq8::cache_bytes(q8, cells, static_cast<size_t>(cfg.head_dim));
}

static Bytes kv_bytes_for_ctx(const MuseConfig& cfg, uint32_t ctx, uint32_t chunk, bool q8) {
    Bytes total = 0;
    for (int32_t il = 0; il < cfg.n_layers; ++il) total += 2u * static_cast<Bytes>(layer_cache_bytes(cfg, il, ctx, chunk, q8));
    return total;
}

static bool same_rot_in(const MatrixDesc& a, const MatrixDesc& b) {
    return a.rot_in == b.rot_in && a.in_signs == b.in_signs;
}

// ---- Session ----

struct DflSessionState {
    dfl::DflashOptions opt;
    dfl::ContextRing ring;
    int B = 8;
    uint32_t tap_rows = 256;
    size_t args_off = 0;
    DeviceMemory slab;

    float* taps = nullptr;
    float* cx = nullptr;
    float* cx_norm = nullptr;
    float* ck = nullptr;
    float* cv = nullptr;
    std::uint16_t* ring_kv = nullptr;
    std::uint8_t* emb_rows = nullptr;
    float *h = nullptr, *xn = nullptr, *o = nullptr, *fn = nullptr, *xc_f32 = nullptr;
    float* dyn = nullptr;
    float *q = nullptr, *qn = nullptr, *ao_f32 = nullptr;
    float *k = nullptr, *kn = nullptr, *v = nullptr;
    float *ff_gate = nullptr, *ff_up = nullptr;
    g4::block_q8_1* ao_q8 = nullptr;
    float* gate = nullptr;
    float* logits = nullptr;
    float* top_val = nullptr;
    int32_t* top_id = nullptr;

    // GGUF-only scratch inside slab
    g4::block_q8_1* taps_q8 = nullptr;
    g4::block_q8_1* cx_q8 = nullptr;
    std::uint16_t* taps_f16 = nullptr;
    std::uint16_t* cx_f16 = nullptr;
    g4::block_q8_1* xc_q8 = nullptr;
    g4::block_q8_1* ff_q8 = nullptr;

    // Host pinned staging
    Pinned<std::uint8_t> h_emb;
    Pinned<float> h_gate;
    Pinned<float> h_val;
    Pinned<int32_t> h_id;

    // Optional HIP graphs for drafter body (full B and adaptive short B=4)
    hipGraphExec_t graph = nullptr;
    hipGraphExec_t short_graph = nullptr;
    bool graph_failed = false;

    // Stats
    uint64_t rounds = 0, spec_rounds = 0, plain_steps = 0, drafted = 0, accepted = 0, cold_drafts = 0;
    uint64_t ctx_rows = 0, ctx_calls = 0;
    double ms_draft = 0.0, ms_verify = 0.0, ms_ctx = 0.0;
    std::array<uint64_t, dfl::kVerifyRowsMax + 1> rows_hist{}, acc_hist{};

    std::uint16_t* ring_k(int l, const dfl::DflashConfig& c) const {
        return ring_kv + static_cast<size_t>(l) * 2 * c.n_head_kv * dfl::kRingSlots * 128;
    }
    std::uint16_t* ring_v(int l, const dfl::DflashConfig& c) const {
        return ring_k(l, c) + static_cast<size_t>(c.n_head_kv) * dfl::kRingSlots * 128;
    }
    const int32_t* args_dev() const {
        return reinterpret_cast<const int32_t*>(emb_rows + args_off);
    }
    void release_graphs() {
        if (graph) { (void)hipGraphExecDestroy(graph); graph = nullptr; }
        if (short_graph) { (void)hipGraphExecDestroy(short_graph); short_graph = nullptr; }
    }
    ~DflSessionState() { release_graphs(); }
};

// Lightweight optional GPU stage timer (MOFU_MUSE_PROFILE=1).
struct FitqProfile {
    enum Stage { kEmbed, kQkv, kAttn, kWo, kFfnGateUp, kFfnDown, kPostNorm, kLmHead, kTap, kCount };
    hipEvent_t ev_prev = nullptr, ev_cur = nullptr;
    double ms[kCount]{};
    uint64_t prefill_toks = 0, decode_toks = 0, verify_toks = 0;
    double ms_prefill = 0.0, ms_decode = 0.0, ms_verify = 0.0;

    explicit FitqProfile(int device) {
        hip_check(hipSetDevice(device), "prof set device");
        hip_check(hipEventCreate(&ev_prev), "prof event 0");
        hip_check(hipEventCreate(&ev_cur), "prof event 1");
    }
    ~FitqProfile() {
        if (ev_prev) (void)hipEventDestroy(ev_prev);
        if (ev_cur) (void)hipEventDestroy(ev_cur);
    }
    void start(hipStream_t s) { (void)hipEventRecord(ev_prev, s); }
    void mark(hipStream_t s, Stage st) {
        (void)hipEventRecord(ev_cur, s);
        (void)hipEventSynchronize(ev_cur);
        float dt = 0.0f;
        (void)hipEventElapsedTime(&dt, ev_prev, ev_cur);
        ms[st] += dt;
        std::swap(ev_prev, ev_cur);
    }
    void print_summary() const {
        double tot = 0.0;
        for (double v : ms) tot += v;
        if (tot <= 0.0) return;
        std::fprintf(stderr,
            "[mofu] muse-fitq profile: prefill=%llu tok (%.1f ms) | decode=%llu tok (%.1f ms) | verify=%llu tok (%.1f ms)\n"
            "[mofu] muse-fitq stages (total %.1f ms): embd=%.1f (%.1f%%) qkv=%.1f (%.1f%%) attn=%.1f (%.1f%%) wo=%.1f (%.1f%%) "
            "ffn_gu=%.1f (%.1f%%) ffn_dn=%.1f (%.1f%%) norm=%.1f (%.1f%%) head=%.1f (%.1f%%) tap=%.1f (%.1f%%)\n",
            static_cast<unsigned long long>(prefill_toks), ms_prefill,
            static_cast<unsigned long long>(decode_toks), ms_decode,
            static_cast<unsigned long long>(verify_toks), ms_verify,
            tot,
            ms[kEmbed], 100.0 * ms[kEmbed] / tot,
            ms[kQkv], 100.0 * ms[kQkv] / tot,
            ms[kAttn], 100.0 * ms[kAttn] / tot,
            ms[kWo], 100.0 * ms[kWo] / tot,
            ms[kFfnGateUp], 100.0 * ms[kFfnGateUp] / tot,
            ms[kFfnDown], 100.0 * ms[kFfnDown] / tot,
            ms[kPostNorm], 100.0 * ms[kPostNorm] / tot,
            ms[kLmHead], 100.0 * ms[kLmHead] / tot,
            ms[kTap], 100.0 * ms[kTap] / tot);
    }
};

class FitqSession final : public rdna4::SpeculativeSession {
public:
    static constexpr int32_t kMaxSplits = 64;

    FitqSession(std::shared_ptr<FitqModelState> model, uint32_t context)
        : model_(std::move(model)), context_(context),
          max_batch_(std::min<uint32_t>(std::max<uint32_t>(1u, std::min<uint32_t>(model_->opts.max_batch, kFitqMaxBatch)), context)),
          rows_cap_(std::min<uint32_t>(model_->dfl ? uint32_t(dfl::kVerifyRowsMax) : 4u, max_batch_)),
          adaptive_window_(env_flag("MOFU_MUSE_DFLASH_ADAPTIVE", false) &&
                           !std::getenv("MOFU_MUSE_DFLASH_CONF") && !std::getenv("MOFU_MUSE_DFLASH_BLOCK")) {
        lock_ = std::unique_lock<std::mutex>(model_->session_mutex, std::try_to_lock);
        require(lock_.owns_lock(), "only one active session at a time is supported");
        hip_check(hipSetDevice(model_->device), "set device");
        hip_check(hipStreamCreate(&stream_), "create stream");
        hip_check(hipEventCreateWithFlags(&upload_done_, hipEventDisableTiming), "create upload event");
        if (env_int("MOFU_MUSE_PROFILE", 0) > 0) prof_ = std::make_unique<FitqProfile>(model_->device);

        const auto& cfg = model_->cfg;
        // 1. Allocate KV cache arena
        kv_caps_.resize(cfg.n_layers);
        k_cache_.resize(cfg.n_layers);
        v_cache_.resize(cfg.n_layers);
        Bytes kv_total = 0;
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            kv_caps_[il] = cfg.kv_cap(il, static_cast<int32_t>(context_), static_cast<int32_t>(max_batch_));
            kv_total += 2 * align256(layer_cache_bytes(cfg, il, context_, max_batch_, model_->kv_q8));
        }
        kv_arena_.allocate(model_->device, kv_total, "allocate Muse FITQ KV cache");
        hip_check(hipMemsetAsync(kv_arena_.data(), 0, kv_total, stream_), "clear KV cache");
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            const size_t each = layer_cache_bytes(cfg, il, context_, max_batch_, model_->kv_q8);
            k_cache_[il] = kv_arena_.take(each);
            v_cache_[il] = kv_arena_.take(each);
        }

        // 2. Allocate fixed scratch slabs matching fitq_scratch_bytes(dfl != null) contract
        const size_t M = max_batch_;
        const size_t H = static_cast<size_t>(cfg.n_embd);
        const size_t Q = static_cast<size_t>(cfg.n_head) * cfg.head_dim;
        const size_t KV = static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim;
        const size_t FF = static_cast<size_t>(cfg.n_ff);
        const size_t V = static_cast<size_t>(cfg.n_vocab);
        const size_t max_act_k = model_->dfl ? static_cast<size_t>(std::max(cfg.n_ff, model_->dfl->cfg.fc_in())) : FF;
        const size_t act_need = rdna4::fitq::gpu::scratch_bytes(int(M), int(max_act_k));
        require(act_need <= kFitqActivationSlab, "FITQ activation scratch exceeds 64 MiB contract");

        target_slab_.allocate(model_->device, kFitqTargetSlab, "allocate Muse FITQ target slab");
        act_slab_.allocate(model_->device, kFitqActivationSlab, "allocate Muse FITQ activation slab");

        partial_row_floats_ = static_cast<size_t>(kMaxSplits) * static_cast<size_t>(cfg.n_head) * 130u;
        x_ = target_slab_.take<float>(M * H);
        norm_ = target_slab_.take<float>(M * H);
        proj_ = target_slab_.take<float>(M * H);
        q_ = target_slab_.take<float>(M * Q);
        k_ = target_slab_.take<float>(M * KV);
        v_ = target_slab_.take<float>(M * KV);
        gate_ = target_slab_.take<float>(M * Q);
        attn_out_ = target_slab_.take<float>(M * Q);
        attn_tmp_ = target_slab_.take(std::max(M * Q * sizeof(std::uint16_t),
                                               M * (Q / 32) * sizeof(g4::block_q8_1)));
        ff_gate_ = target_slab_.take<float>(M * FF);
        ff_up_ = target_slab_.take<float>(M * FF);
        logits_ = target_slab_.take<float>(static_cast<size_t>(rows_cap_) * V);
        partial_ = target_slab_.take<float>(static_cast<size_t>(rows_cap_) * partial_row_floats_);
        embd_dev_ = target_slab_.take<std::uint16_t>(M * H);
        pos_dev_ = target_slab_.take<int32_t>(M);
        argmax_scratch_ = target_slab_.take<ArgmaxScratch>(rows_cap_);
        decode_out_dev_ = target_slab_.take<rdna4::runtime::SingleTransferDecodeOut>(rows_cap_);

        // 3. Pinned host staging
        embd_host_.allocate(M * H);
        pos_host_.allocate(M);
        logits_host_.allocate(static_cast<size_t>(rows_cap_) * V);
        decode_out_host_.allocate(rows_cap_);

        // 4. Optional DFlash-2 drafter scratch inside kFitqDraftSlab (128 MiB)
        if (model_->dfl) init_dflash();

        hip_check(hipStreamSynchronize(stream_), "init Muse FITQ session");
    }

    ~FitqSession() override {
        if (prof_) prof_->print_summary();
        if (dfl_ && dfl_->rounds > 0) {
            const double acc_rate = dfl_->drafted > 0 ? 100.0 * double(dfl_->accepted) / double(dfl_->drafted) : 0.0;
            const double tpv = dfl_->spec_rounds > 0 ? double(dfl_->accepted + dfl_->spec_rounds) / double(dfl_->spec_rounds) : 0.0;
            std::fprintf(stderr,
                "[mofu] muse-fitq dflash: rounds=%llu (spec=%llu plain=%llu) drafted=%llu accepted=%llu (%.1f%%) "
                "tok/verify=%.2f | draft=%.1f ms verify=%.1f ms ctx=%.1f ms (%llu rows)\n",
                static_cast<unsigned long long>(dfl_->rounds),
                static_cast<unsigned long long>(dfl_->spec_rounds),
                static_cast<unsigned long long>(dfl_->plain_steps),
                static_cast<unsigned long long>(dfl_->drafted),
                static_cast<unsigned long long>(dfl_->accepted),
                acc_rate, tpv, dfl_->ms_draft, dfl_->ms_verify, dfl_->ms_ctx,
                static_cast<unsigned long long>(dfl_->ctx_rows));
        }
        if (stream_) {
            (void)hipSetDevice(model_->device);
            (void)hipStreamSynchronize(stream_);
            verify_graphs_.reset();
            decode_graphs_.reset();
            if (dfl_) dfl_->release_graphs();
            done_.reset();
            if (upload_done_) { (void)hipEventDestroy(upload_done_); upload_done_ = nullptr; }
            (void)hipStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    void reset() override {
        ledger_.begin_reset();
        hip_check(hipSetDevice(model_->device), "set device");
        hip_check(hipStreamSynchronize(stream_), "sync before reset");
        upload_pending_ = false;
        pos_ = 0;
        draft_ms_ = verify_ms_ = 0.0;
        if (dfl_) dfl_->ring.reset();
        window_policy_ = {};
        block_policy_ = {};
        ledger_.finish_reset();
    }

    std::span<const std::int32_t> committed_tokens() const override { return ledger_.committed(); }

    std::size_t rewind_prefix(std::size_t max_keep) override {
        const auto& cfg = model_->cfg;
        const std::size_t swa_win = cfg.n_swa_layers() > 0 ? static_cast<std::size_t>(cfg.swa_window) : 0;
        const std::size_t swa_cap = swa_win ? static_cast<std::size_t>(std::min<int32_t>(
            static_cast<int32_t>(context_), cfg.swa_window + std::max<int32_t>(static_cast<int32_t>(max_batch_), 8))) : 0;
        if (max_keep > pos_ || !ledger_.can_rewind(max_keep, swa_win, swa_cap)) return 0;
        if (dfl_ && !dfl_->ring.rewind(static_cast<std::int64_t>(max_keep))) return 0;
        pos_ = static_cast<uint32_t>(max_keep);
        ledger_.truncate(max_keep);
        block_policy_ = {};
        draft_ms_ = verify_ms_ = 0.0;
        return max_keep;
    }

    bool prefill_context(std::span<const std::int32_t> tokens) override {
        if (tokens.size() < 2) return true;
        tokens = tokens.first(tokens.size() - 1);
        check_input(tokens, static_cast<std::size_t>(model_->cfg.n_vocab));
        ledger_.begin_write(tokens.size());
        run_prefill_span(tokens, false);
        ledger_.commit(tokens);
        return true;
    }

    void prefill(std::span<const std::int32_t> tokens, std::span<float> logits_out) override {
        check_input(tokens, logits_out.size());
        ledger_.begin_write(tokens.size());
        run_prefill_span(tokens, true);
        read_logits(logits_out);
        ledger_.commit(tokens);
    }

    void decode(std::int32_t token, std::span<float> logits_out) override {
        check_input({&token, 1}, logits_out.size());
        ledger_.begin_write(1);
        hip_check(hipSetDevice(model_->device), "set device");
        const int32_t tap_m0 = dfl_ ? 0 : -1;
        run_chunk({&token, 1}, true, tap_m0);
        if (dfl_) dfl_context(pos_, 1, 0);
        ++pos_;
        read_logits(logits_out);
        ledger_.commit({&token, 1});
    }

    bool has_greedy_decode() const override { return true; }

    std::int32_t decode_greedy(std::int32_t token) override {
        check_input({&token, 1}, static_cast<std::size_t>(model_->cfg.n_vocab));
        ledger_.begin_write(1);
        hip_check(hipSetDevice(model_->device), "set device");
        const auto t0 = prof_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int32_t tap_m0 = dfl_ ? 0 : -1;
        run_chunk({&token, 1}, true, tap_m0);
        if (dfl_) dfl_context(pos_, 1, 0);
        ++pos_;
        hip_check(hipMemcpyAsync(decode_out_host_.get(), decode_out_dev_,
                                 sizeof(rdna4::runtime::SingleTransferDecodeOut),
                                 hipMemcpyDeviceToHost, stream_), "read greedy result");
        hip_check(done_.finish(stream_), "finish decode_greedy");
        if (prof_) {
            prof_->decode_toks += 1;
            prof_->ms_decode += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        const auto out = decode_out_host_[0];
        require(!out.nonfinite, "nonfinite logits during decode_greedy");
        ledger_.commit({&token, 1});
        return out.argmax_id;
    }

    void read_decode_logits(std::span<float> logits_out) override {
        require(!ledger_.poisoned() && logits_out.size() == static_cast<std::size_t>(model_->cfg.n_vocab),
                "invalid read_decode_logits call");
        read_logits(logits_out);
    }

    unsigned batch_verify_width() const override { return std::min<unsigned>(4u, max_batch_); }

    unsigned verify_greedy(std::int32_t token, std::span<const std::int32_t> draft, std::int32_t& next) override {
        require(!ledger_.poisoned(), "reset required after a failed step");
        const unsigned width = batch_verify_width();
        require(draft.size() < width, "Muse FITQ verify width exceeded");
        std::array<int32_t, 4> tokens{token};
        std::copy(draft.begin(), draft.end(), tokens.begin() + 1);
        const unsigned rows = static_cast<unsigned>(draft.size() + 1);
        require(pos_ + rows <= context_, "Muse FITQ verify exceeds context");
        ledger_.begin_write(rows);
        std::array<int32_t, 4> preds{};
        run_verify_rows(std::span<const int32_t>(tokens).first(rows), std::span<int32_t>(preds).first(rows),
                        dfl_ ? 0 : -1, false);
        unsigned accepted = 0;
        while (accepted < draft.size() && preds[accepted] == draft[accepted]) ++accepted;
        const uint32_t pos0 = pos_;
        pos_ += accepted + 1;
        if (dfl_) dfl_context(pos0, static_cast<int32_t>(accepted + 1), 0);
        ledger_.commit(std::span<const int32_t>(tokens).first(accepted + 1));
        next = preds[accepted];
        return accepted;
    }

    // ---- SpeculativeSession (DFlash-2 block drafting) ----

    rdna4::SpeculativeBlock decode_greedy(std::int32_t token, unsigned max_predictions) override {
        return dflash_round(token, max_predictions, nullptr, {});
    }

    rdna4::SpeculativeBlock decode_greedy_fast(std::int32_t token, unsigned max_predictions) override {
        return decode_greedy(token, max_predictions);
    }

    bool supports_sampled_decode() const override { return dfl_ != nullptr; }

    rdna4::SpeculativeBlock decode_sampled(std::int32_t token, unsigned max_predictions,
                                           rdna4::Sampler& sampler,
                                           std::span<const std::int32_t> history) override {
        require(dfl_ != nullptr, "sampled speculative decoding needs a DFlash-2 drafter");
        return dflash_round(token, max_predictions, &sampler, history);
    }

    double last_draft_ms() const override { return draft_ms_; }
    double last_verify_ms() const override { return verify_ms_; }
    Bytes extra_vram_bytes() const override {
        return dfl_ ? (model_->dfl->gpu_bytes + kFitqDraftSlab) : 0;
    }

private:
    int32_t choose_swa_splits(uint32_t pos) const {
        const int32_t vis = std::min(static_cast<int32_t>(pos) + 1, model_->cfg.swa_window);
        return std::clamp((vis + 255) / 256, 1, kMaxSplits);
    }

    int32_t choose_global_splits(uint32_t pos) const {
        return std::clamp((static_cast<int32_t>(pos) + 1 + 255) / 256, 1, kMaxSplits);
    }

    void check_input(std::span<const std::int32_t> ids, std::size_t logits_n) const {
        require(!ledger_.poisoned(), "reset required after a failed step");
        require(!ids.empty() && ids.size() <= context_ - pos_, "prompt exceeds session context");
        require(logits_n == static_cast<std::size_t>(model_->cfg.n_vocab), "logits buffer size mismatch");
        for (auto id : ids) require(id >= 0 && id < model_->cfg.n_vocab, "token id out of vocab range");
    }

    void read_logits(std::span<float> logits_out) {
        hip_check(hipSetDevice(model_->device), "set device");
        hip_check(hipMemcpyAsync(logits_host_.get(), logits_, logits_out.size_bytes(),
                                 hipMemcpyDeviceToHost, stream_), "read logits");
        hip_check(hipStreamSynchronize(stream_), "sync logits");
        std::memcpy(logits_out.data(), logits_host_.get(), logits_out.size_bytes());
    }

    void run_prefill_span(std::span<const std::int32_t> ids, bool need_logits) {
        hip_check(hipSetDevice(model_->device), "set device");
        const auto t0 = prof_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int64_t tap_from = dfl_
            ? dfl::ContextRing::needed_from(static_cast<int64_t>(pos_) + static_cast<int64_t>(ids.size()),
                                            model_->dfl->cfg.window)
            : std::numeric_limits<int64_t>::max();
        std::size_t done = 0;
        while (done < ids.size()) {
            const uint32_t M = static_cast<uint32_t>(std::min<std::size_t>(max_batch_, ids.size() - done));
            const bool last_chunk = (done + M == ids.size());
            const int64_t m0 = std::max<int64_t>(0, tap_from - static_cast<int64_t>(pos_));
            const int32_t tap_m0 = (dfl_ && m0 < static_cast<int64_t>(M)) ? static_cast<int32_t>(m0) : -1;
            run_chunk(ids.subspan(done, M), last_chunk && need_logits, tap_m0);
            if (tap_m0 >= 0) dfl_context(pos_ + static_cast<uint32_t>(tap_m0), static_cast<int32_t>(M) - tap_m0, tap_m0);
            pos_ += M;
            done += M;
        }
        if (prof_) {
            hip_check(hipStreamSynchronize(stream_), "prof sync prefill");
            prof_->prefill_toks += ids.size();
            prof_->ms_prefill += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    void dfl_tap(int32_t il, const float* x, int32_t tap_m0, int32_t M) {
        if (!dfl_ || tap_m0 < 0 || M <= tap_m0) return;
        const int slot = model_->dfl->tap_slot[static_cast<size_t>(il)];
        if (slot < 0) return;
        const int32_t dim = model_->cfg.n_embd;
        const size_t fc_in = static_cast<size_t>(model_->dfl->cfg.fc_in());
        launch_dfl_copy_rows(
            stream_,
            x + static_cast<size_t>(tap_m0) * dim, static_cast<size_t>(dim),
            dfl_->taps + static_cast<size_t>(tap_m0) * fc_in + static_cast<size_t>(slot) * dim, fc_in,
            M - tap_m0, dim);
    }

    void wait_host_upload() {
        if (upload_pending_) {
            hip_check(hipEventSynchronize(upload_done_), "wait previous host upload");
            upload_pending_ = false;
        }
    }

    void run_chunk(std::span<const std::int32_t> chunk, bool compute_logits, int32_t tap_m0) {
        const int32_t M = static_cast<int32_t>(chunk.size());
        const auto& cfg = model_->cfg;
        const int32_t H = cfg.n_embd;
        const int32_t Q = cfg.n_head * cfg.head_dim;
        const int32_t FF = cfg.n_ff;

        wait_host_upload();
        for (int32_t m = 0; m < M; ++m) {
            const std::uint16_t* src = model_->host_embd + std::size_t(chunk[m]) * H;
            std::memcpy(embd_host_.get() + std::size_t(m) * H, src, std::size_t(H) * sizeof(std::uint16_t));
            pos_host_[m] = static_cast<int32_t>(pos_) + m;
        }
        if (prof_) prof_->start(stream_);
        hip_check(rdna4::runtime::copy_pinned(embd_dev_, embd_host_.device(),
                                              std::size_t(M) * H * sizeof(std::uint16_t),
                                              hipMemcpyHostToDevice, stream_), "upload embeddings");
        hip_check(rdna4::runtime::copy_pinned(pos_dev_, pos_host_.device(),
                                              std::size_t(M) * sizeof(int32_t),
                                              hipMemcpyHostToDevice, stream_), "upload positions");
        hip_check(hipEventRecord(upload_done_, stream_), "record upload done");
        upload_pending_ = true;

        const int32_t swa_splits = choose_swa_splits(pos_ + static_cast<uint32_t>(M - 1));
        const int32_t glb_splits = choose_global_splits(pos_ + static_cast<uint32_t>(M - 1));

        auto emit_body = [&]() {
            k_bf16_embd_rmsnorm<<<dim3(M), dim3(256), 0, stream_>>>(
                embd_dev_, model_->layers[0].attn_norm, x_, norm_, H, cfg.rms_eps);
            if (prof_) prof_->mark(stream_, FitqProfile::kEmbed);

            for (int32_t il = 0; il < cfg.n_layers; ++il) {
                const auto& lw = model_->layers[il];
                const bool is_swa = cfg.is_swa[il] != 0;

                const auto act_qkv = rdna4::fitq::gpu::prepare(
                    stream_, norm_, M, H, lw.wq.rot_in, lw.wq.in_signs, act_slab_.data(), kFitqActivationSlab);
                if (M <= 8 && lw.wq.bits == lw.wgate.bits && lw.wk.bits == lw.wv.bits) {
                    const rdna4::fitq::gpu::OutputPart qg_parts[2] = {{lw.wq, q_}, {lw.wgate, gate_}};
                    const rdna4::fitq::gpu::OutputPart kv_parts[2] = {{lw.wk, k_}, {lw.wv, v_}};
                    rdna4::fitq::gpu::linear_prepared_multi(stream_, qg_parts, 2, act_qkv);
                    rdna4::fitq::gpu::linear_prepared_multi(stream_, kv_parts, 2, act_qkv);
                } else {
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.wq, act_qkv, q_);
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.wk, act_qkv, k_);
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.wv, act_qkv, v_);
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.wgate, act_qkv, gate_);
                }
                if (prof_) prof_->mark(stream_, FitqProfile::kQkv);

                rdna4::fitq::gpu::interleave_heads_128(stream_, q_, M, cfg.n_head);
                rdna4::fitq::gpu::interleave_heads_128(stream_, k_, M, cfg.n_head_kv);

                launch_qknorm_rope_kv_store(
                    stream_, q_, k_, v_, model_->q_norm_const, model_->k_norm_const, pos_dev_,
                    k_cache_[il], v_cache_[il], model_->kv_q8,
                    M, cfg.n_head, cfg.n_head_kv, cfg.head_dim, kv_caps_[il],
                    is_swa, cfg.uses_rope(il), cfg.rms_eps, cfg.rope_freq_base);

                // One token: the output projection reads the Q8_1 rows of the attention itself.
                const bool wo_q8 = M == 1 && rdna4::fitq::gpu::prepare_q8_1_fits(M, Q, lw.wo.rot_in);
                if (M == 1) {
                    auto* tmp_q8 = reinterpret_cast<g4::block_q8_1*>(attn_tmp_);
                    launch_flash_decode_d128_gated_q8(
                        stream_, q_, gate_, k_cache_[il], v_cache_[il], model_->kv_q8, pos_dev_,
                        partial_, tmp_q8, 0, cfg.n_head, cfg.n_head, cfg.n_head_kv,
                        kv_caps_[il], is_swa ? cfg.swa_window : 0, is_swa ? swa_splits : glb_splits);
                    if (!wo_q8) k_q8_1_to_f32<<<(Q + 255) / 256, 256, 0, stream_>>>(tmp_q8, attn_out_, Q);
                } else {
                    auto* tmp_f16 = reinterpret_cast<std::uint16_t*>(attn_tmp_);
                    launch_flash_prefill_d128_gated_f16(
                        stream_, q_, gate_, k_cache_[il], v_cache_[il], model_->kv_q8, pos_dev_,
                        tmp_f16, M, 0, cfg.n_head, cfg.n_head, cfg.n_head_kv,
                        kv_caps_[il], is_swa ? cfg.swa_window : 0);
                    const std::int64_t n = std::int64_t(M) * Q;
                    k_f16_to_f32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream_>>>(tmp_f16, attn_out_, n);
                }
                if (prof_) prof_->mark(stream_, FitqProfile::kAttn);

                if (wo_q8) {
                    const auto act_o = rdna4::fitq::gpu::prepare_q8_1(
                        stream_, attn_tmp_, M, Q, lw.wo.rot_in, lw.wo.in_signs, act_slab_.data(), kFitqActivationSlab);
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.wo, act_o, proj_);
                } else rdna4::fitq::gpu::linear(stream_, lw.wo, attn_out_, proj_, M, act_slab_.data(), kFitqActivationSlab);
                if (prof_) prof_->mark(stream_, FitqProfile::kWo);

                k_post_norm_add_pre_norm_f32<<<dim3(M), dim3(256), 0, stream_>>>(
                    x_, proj_, lw.attn_post_norm, lw.ffn_norm, norm_, H, cfg.post_norm_eps, cfg.rms_eps);
                if (prof_) prof_->mark(stream_, FitqProfile::kPostNorm);

                const auto act_ffn = rdna4::fitq::gpu::prepare(
                    stream_, norm_, M, H, lw.ffn_gate.rot_in, lw.ffn_gate.in_signs, act_slab_.data(), kFitqActivationSlab);
                if (lw.ffn_gate.bits == lw.ffn_up.bits && lw.ffn_gate.rot_out == lw.ffn_up.rot_out &&
                    lw.ffn_gate.bits != 8) {
                    rdna4::fitq::gpu::linear_swiglu_prepared(stream_, lw.ffn_gate, lw.ffn_up, act_ffn, ff_gate_, ff_up_);
                } else {
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.ffn_gate, act_ffn, ff_gate_);
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.ffn_up, act_ffn, ff_up_);
                    const std::int64_t ff_elems = std::int64_t(M) * FF;
                    k_swiglu_f32_inplace<<<static_cast<unsigned>((ff_elems + 255) / 256), 256, 0, stream_>>>(ff_gate_, ff_up_, ff_elems);
                }
                if (prof_) prof_->mark(stream_, FitqProfile::kFfnGateUp);

                rdna4::fitq::gpu::linear(stream_, lw.ffn_down, ff_gate_, proj_, M, act_slab_.data(), kFitqActivationSlab);
                if (prof_) prof_->mark(stream_, FitqProfile::kFfnDown);

                const float* next_w = (il + 1 < cfg.n_layers) ? model_->layers[il + 1].attn_norm
                                                              : (compute_logits ? model_->output_norm : nullptr);
                k_post_norm_add_pre_norm_f32<<<dim3(M), dim3(256), 0, stream_>>>(
                    x_, proj_, lw.ffn_post_norm, next_w, next_w ? norm_ : nullptr, H, cfg.post_norm_eps, cfg.rms_eps);
                if (prof_) prof_->mark(stream_, FitqProfile::kPostNorm);

                if (tap_m0 >= 0) {
                    dfl_tap(il, x_, tap_m0, M);
                    if (prof_) prof_->mark(stream_, FitqProfile::kTap);
                }
            }

            if (compute_logits) {
                const float* last_norm = norm_ + std::size_t(M - 1) * H;
                rdna4::fitq::gpu::linear(stream_, model_->head, last_norm, logits_, 1, act_slab_.data(), kFitqActivationSlab);
                launch_scale_softcap_argmax(
                    stream_, logits_, cfg.n_vocab, 0, cfg.logit_scale, cfg.final_logit_softcap,
                    argmax_scratch_, decode_out_dev_);
                if (prof_) prof_->mark(stream_, FitqProfile::kLmHead);
            }
        };

        if (M == 1 && compute_logits && !prof_ && use_graph_ && !graph_failed_) {
            rdna4::runtime::GraphKey key{};
            key.batch_bucket = 1;
            key.swa_splits = static_cast<uint16_t>(swa_splits);
            key.global_splits = static_cast<uint16_t>(glb_splits);
            key.verify_width = (tap_m0 >= 0) ? 2 : 1;
            hipGraphExec_t exec = decode_graphs_.find(key);
            if (!exec) {
                exec = rdna4::runtime::capture_graph(stream_, emit_body);
                if (exec) {
                    decode_graphs_.insert(key, exec);
                } else {
                    graph_failed_ = true;
                    std::fprintf(stderr, "[mofu] muse-fitq: M=1 decode HIP graph capture failed; using eager decode\n");
                }
            }
            if (exec) {
                hip_check(hipGraphLaunch(exec, stream_), "launch decode graph");
                return;
            }
        }
        emit_body();
    }

    // Multi-row decode-kernel verify (M = 1..8): bitwise identical per row to M separate decode_greedy steps!
    // Does NOT advance pos_ — caller commits accepted + 1 rows.
    void run_verify_rows(std::span<const int32_t> ids, std::span<int32_t> verify_argmax,
                         int32_t tap_m0, bool want_logits) {
        hip_check(hipSetDevice(model_->device), "set device");
        const int32_t M = static_cast<int32_t>(ids.size());
        const auto& cfg = model_->cfg;
        require(M >= 1 && M <= static_cast<int32_t>(max_batch_) && M <= static_cast<int32_t>(rows_cap_) &&
                M <= kMaxDecodeRows && verify_argmax.size() >= ids.size(), "invalid verify rows");

        RowSplits swa{}, glb{};
        for (int32_t m = 0; m < M; ++m) {
            require(ids[m] >= 0 && ids[m] < cfg.n_vocab, "verify token ID out of range");
            swa.n[m] = choose_swa_splits(pos_ + static_cast<uint32_t>(m));
            glb.n[m] = choose_global_splits(pos_ + static_cast<uint32_t>(m));
        }

        const int32_t H = cfg.n_embd;
        const int32_t Q = cfg.n_head * cfg.head_dim;
        const int32_t FF = cfg.n_ff;
        const int32_t V = cfg.n_vocab;

        wait_host_upload();
        for (int32_t m = 0; m < M; ++m) {
            const std::uint16_t* src = model_->host_embd + std::size_t(ids[m]) * H;
            std::memcpy(embd_host_.get() + std::size_t(m) * H, src, std::size_t(H) * sizeof(std::uint16_t));
            pos_host_[m] = static_cast<int32_t>(pos_) + m;
        }
        const auto t0 = prof_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof_) prof_->start(stream_);
        hip_check(rdna4::runtime::copy_pinned(embd_dev_, embd_host_.device(),
                                              std::size_t(M) * H * sizeof(std::uint16_t),
                                              hipMemcpyHostToDevice, stream_), "upload verify embeddings");
        hip_check(rdna4::runtime::copy_pinned(pos_dev_, pos_host_.device(),
                                              std::size_t(M) * sizeof(int32_t),
                                              hipMemcpyHostToDevice, stream_), "upload verify positions");
        hip_check(hipEventRecord(upload_done_, stream_), "record verify upload done");
        upload_pending_ = true;

        auto emit_verify = [&] {
            k_bf16_embd_rmsnorm<<<dim3(M), dim3(256), 0, stream_>>>(
                embd_dev_, model_->layers[0].attn_norm, x_, norm_, H, cfg.rms_eps);
            if (prof_) prof_->mark(stream_, FitqProfile::kEmbed);

            auto* tmp_q8 = reinterpret_cast<g4::block_q8_1*>(attn_tmp_);
            for (int32_t il = 0; il < cfg.n_layers; ++il) {
                const auto& lw = model_->layers[il];
                const bool is_swa = cfg.is_swa[il] != 0;

                const auto act_qkv = rdna4::fitq::gpu::prepare(
                    stream_, norm_, M, H, lw.wq.rot_in, lw.wq.in_signs, act_slab_.data(), kFitqActivationSlab);
                if (M <= 8 && lw.wq.bits == lw.wgate.bits && lw.wk.bits == lw.wv.bits) {
                    const rdna4::fitq::gpu::OutputPart qg_parts[2] = {{lw.wq, q_}, {lw.wgate, gate_}};
                    const rdna4::fitq::gpu::OutputPart kv_parts[2] = {{lw.wk, k_}, {lw.wv, v_}};
                    rdna4::fitq::gpu::linear_prepared_multi(stream_, qg_parts, 2, act_qkv);
                    rdna4::fitq::gpu::linear_prepared_multi(stream_, kv_parts, 2, act_qkv);
                } else {
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.wq, act_qkv, q_);
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.wk, act_qkv, k_);
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.wv, act_qkv, v_);
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.wgate, act_qkv, gate_);
                }
                if (prof_) prof_->mark(stream_, FitqProfile::kQkv);

                rdna4::fitq::gpu::interleave_heads_128(stream_, q_, M, cfg.n_head);
                rdna4::fitq::gpu::interleave_heads_128(stream_, k_, M, cfg.n_head_kv);

                launch_qknorm_rope_kv_store(
                    stream_, q_, k_, v_, model_->q_norm_const, model_->k_norm_const, pos_dev_,
                    k_cache_[il], v_cache_[il], model_->kv_q8,
                    M, cfg.n_head, cfg.n_head_kv, cfg.head_dim, kv_caps_[il],
                    is_swa, cfg.uses_rope(il), cfg.rms_eps, cfg.rope_freq_base);

                launch_flash_decode_d128_gated_q8_rows(
                    stream_, q_, gate_, k_cache_[il], v_cache_[il], model_->kv_q8, pos_dev_,
                    partial_, partial_row_floats_, tmp_q8, M, is_swa ? swa : glb,
                    0, cfg.n_head, cfg.n_head, cfg.n_head_kv,
                    kv_caps_[il], is_swa ? cfg.swa_window : 0);
                // The output projection reads the Q8_1 rows of the attention itself.
                const bool wo_q8 = rdna4::fitq::gpu::prepare_q8_1_fits(M, Q, lw.wo.rot_in);
                if (!wo_q8)
                    k_q8_1_to_f32<<<static_cast<unsigned>((std::int64_t(M) * Q + 255) / 256), 256, 0, stream_>>>(
                        tmp_q8, attn_out_, M * Q);
                if (prof_) prof_->mark(stream_, FitqProfile::kAttn);

                if (wo_q8) {
                    const auto act_o = rdna4::fitq::gpu::prepare_q8_1(
                        stream_, tmp_q8, M, Q, lw.wo.rot_in, lw.wo.in_signs, act_slab_.data(), kFitqActivationSlab);
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.wo, act_o, proj_);
                } else rdna4::fitq::gpu::linear(stream_, lw.wo, attn_out_, proj_, M, act_slab_.data(), kFitqActivationSlab);
                if (prof_) prof_->mark(stream_, FitqProfile::kWo);

                k_post_norm_add_pre_norm_f32<<<dim3(M), dim3(256), 0, stream_>>>(
                    x_, proj_, lw.attn_post_norm, lw.ffn_norm, norm_, H, cfg.post_norm_eps, cfg.rms_eps);
                if (prof_) prof_->mark(stream_, FitqProfile::kPostNorm);

                const auto act_ffn = rdna4::fitq::gpu::prepare(
                    stream_, norm_, M, H, lw.ffn_gate.rot_in, lw.ffn_gate.in_signs, act_slab_.data(), kFitqActivationSlab);
                if (lw.ffn_gate.bits == lw.ffn_up.bits && lw.ffn_gate.rot_out == lw.ffn_up.rot_out &&
                    lw.ffn_gate.bits != 8) {
                    rdna4::fitq::gpu::linear_swiglu_prepared(stream_, lw.ffn_gate, lw.ffn_up, act_ffn, ff_gate_, ff_up_);
                } else {
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.ffn_gate, act_ffn, ff_gate_);
                    rdna4::fitq::gpu::linear_prepared(stream_, lw.ffn_up, act_ffn, ff_up_);
                    const std::int64_t ff_elems = std::int64_t(M) * FF;
                    k_swiglu_f32_inplace<<<static_cast<unsigned>((ff_elems + 255) / 256), 256, 0, stream_>>>(ff_gate_, ff_up_, ff_elems);
                }
                if (prof_) prof_->mark(stream_, FitqProfile::kFfnGateUp);

                rdna4::fitq::gpu::linear(stream_, lw.ffn_down, ff_gate_, proj_, M, act_slab_.data(), kFitqActivationSlab);
                if (prof_) prof_->mark(stream_, FitqProfile::kFfnDown);

                const float* next_w = (il + 1 < cfg.n_layers) ? model_->layers[il + 1].attn_norm : model_->output_norm;
                k_post_norm_add_pre_norm_f32<<<dim3(M), dim3(256), 0, stream_>>>(
                    x_, proj_, lw.ffn_post_norm, next_w, norm_, H, cfg.post_norm_eps, cfg.rms_eps);
                if (prof_) prof_->mark(stream_, FitqProfile::kPostNorm);

                if (tap_m0 >= 0) {
                    dfl_tap(il, x_, tap_m0, M);
                    if (prof_) prof_->mark(stream_, FitqProfile::kTap);
                }
            }

            // LM head for all M rows in ONE weight pass, then batched scale + softcap + argmax (2 launches total!)
            rdna4::fitq::gpu::linear(stream_, model_->head, norm_, logits_, M, act_slab_.data(), kFitqActivationSlab);
            launch_scale_softcap_argmax_rows(
                stream_, logits_, V, 0, cfg.logit_scale, cfg.final_logit_softcap,
                argmax_scratch_, decode_out_dev_, M);
        };
        // Positions live on device, but RowSplits is passed by value. The split
        // counts are monotone: run boundary-crossing windows eagerly.
        hipGraphExec_t exec = nullptr;
        if (verify_graph_ && use_graph_ && !prof_ && tap_m0 == 0 && M >= 2 && M <= 8 &&
            swa.n[0] == swa.n[M - 1] && glb.n[0] == glb.n[M - 1]) {
            rdna4::runtime::GraphKey key{};
            key.verify_width = static_cast<uint16_t>(M);
            key.swa_splits = static_cast<uint16_t>(swa.n[0]);
            key.global_splits = static_cast<uint16_t>(glb.n[0]);
            exec = verify_graphs_.find(key);
            if (!exec) {
                exec = rdna4::runtime::capture_graph(stream_, emit_verify);
                if (exec) verify_graphs_.insert(key, exec);
                else {
                    verify_graph_ = false;
                    std::fprintf(stderr, "[mofu] muse-fitq: verify graph unavailable, using eager verify\n");
                }
            }
        }
        if (exec) hip_check(hipGraphLaunch(exec, stream_), "launch verify graph");
        else emit_verify();
        hip_check(hipMemcpyAsync(decode_out_host_.get(), decode_out_dev_,
                                 static_cast<size_t>(M) * sizeof(rdna4::runtime::SingleTransferDecodeOut),
                                 hipMemcpyDeviceToHost, stream_), "read verify outs");
        if (want_logits) {
            hip_check(hipMemcpyAsync(logits_host_.get(), logits_,
                                     static_cast<size_t>(M) * V * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_), "read verify logits");
        }
        if (prof_) prof_->mark(stream_, FitqProfile::kLmHead);
        hip_check(prof_ ? hipStreamSynchronize(stream_) : done_.finish(stream_), "finish verify_rows");
        if (prof_) {
            prof_->verify_toks += static_cast<uint64_t>(M);
            prof_->ms_verify += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        for (int32_t m = 0; m < M; ++m) {
            require(decode_out_host_[m].nonfinite == 0, "nonfinite verify logits");
            verify_argmax[m] = decode_out_host_[m].argmax_id;
        }
    }

    // ---- DFlash-2 drafter session ----

    void init_dflash() {
        const auto& dm = *model_->dfl;
        const auto& c = dm.cfg;
        auto d = std::make_unique<DflSessionState>();
        try {
            d->opt = dfl::DflashOptions::from_env(c);
            if (const char* e = std::getenv("MOFU_MUSE_DFLASH_CONF"); !e || !*e) {
                // FITQ M=1..8 GEMV verifies 2..8 rows in nearly M=1 time, so a 0.25 floor wins across all drafters.
                d->opt.conf = 0.25;
            }
        } catch (const std::invalid_argument& e) {
            throw std::runtime_error(std::string("Muse FITQ: ") + e.what());
        }
        d->ring = dfl::ContextRing(dfl::kRingSlots, c.window);
        d->B = d->opt.block;
        d->tap_rows = max_batch_;

        const size_t R = d->tap_rows;
        const size_t B = static_cast<size_t>(d->B);
        const size_t H = static_cast<size_t>(c.n_embd);
        const size_t fc_in = static_cast<size_t>(c.fc_in());
        const size_t qd = static_cast<size_t>(c.q_dim());
        const size_t kvd = static_cast<size_t>(c.kv_dim());
        const size_t ff = static_cast<size_t>(c.n_ff);
        const size_t cpr = static_cast<size_t>(c.conv_proj_rows());
        const size_t V = static_cast<size_t>(model_->cfg.n_vocab);
        const size_t top = B * dfl::kTopBlocks * dfl::kTopK;
        const size_t emb_row_bytes = H * sizeof(std::uint16_t);
        d->args_off = align256(B * emb_row_bytes);

        d->slab.allocate(model_->device, kFitqDraftSlab, "allocate Muse FITQ DFlash-2 slab");
        d->taps = d->slab.take<float>(R * fc_in);
        d->cx = d->slab.take<float>(R * H);
        d->cx_norm = d->slab.take<float>(R * H);
        d->ck = d->slab.take<float>(R * kvd);
        d->cv = d->slab.take<float>(R * kvd);
        d->ring_kv = d->slab.take<std::uint16_t>(
            static_cast<size_t>(c.n_layers) * 2 * c.n_head_kv * dfl::kRingSlots * 128);
        d->emb_rows = d->slab.take(d->args_off + sizeof(dfl::StepArgs));
        d->h = d->slab.take<float>(B * H);
        d->xn = d->slab.take<float>(B * H);
        d->o = d->slab.take<float>(B * H);
        d->fn = d->slab.take<float>(B * H);
        d->xc_f32 = d->slab.take<float>(B * H);
        d->dyn = d->slab.take<float>(B * cpr);
        d->q = d->slab.take<float>(B * qd);
        d->qn = d->slab.take<float>(B * qd);
        d->ao_f32 = d->slab.take<float>(B * qd);
        d->k = d->slab.take<float>(B * kvd);
        d->kn = d->slab.take<float>(B * kvd);
        d->v = d->slab.take<float>(B * kvd);
        d->ff_gate = d->slab.take<float>(B * ff);
        d->ff_up = d->slab.take<float>(B * ff);
        d->ao_q8 = d->slab.take<g4::block_q8_1>(B * (qd / 32));
        d->gate = d->slab.take<float>(B * static_cast<size_t>(c.selector_rank));
        d->logits = d->slab.take<float>(B * V);
        d->top_val = d->slab.take<float>(top);
        d->top_id = d->slab.take<int32_t>(top);

        if (!dm.is_fitq) {
            const size_t ctx16 = std::min<size_t>(R, 16);
            d->taps_q8 = d->slab.take<g4::block_q8_1>(ctx16 * (fc_in / 32));
            d->cx_q8 = d->slab.take<g4::block_q8_1>(ctx16 * (H / 32));
            if (R > 16) {
                d->taps_f16 = d->slab.take<std::uint16_t>(R * fc_in);
                d->cx_f16 = d->slab.take<std::uint16_t>(R * H);
            }
            d->xc_q8 = d->slab.take<g4::block_q8_1>(B * (H / 32));
            d->ff_q8 = d->slab.take<g4::block_q8_1>(B * (ff / 32));
        }

        d->h_emb.allocate(d->args_off + sizeof(dfl::StepArgs));
        d->h_gate.allocate(B * static_cast<size_t>(c.selector_rank));
        d->h_val.allocate(top);
        d->h_id.allocate(top);

        std::string layers_str;
        for (int k = 0; k < c.n_taps(); ++k)
            layers_str += (k ? "," : "") + std::to_string(c.tap_after_layer(k));
        std::fprintf(stderr,
            "[mofu] muse-fitq: DFlash-2 %s drafter (%dL, FF %d) block=%d max_drafts=%d conf=%.2f selector=%s graph=%s taps=[%s]\n",
            dm.is_fitq ? "FITQ" : "GGUF", c.n_layers, c.n_ff, d->B, d->opt.max_drafts(), d->opt.conf,
            d->opt.selector ? "on" : "off", d->opt.graph ? "on" : "off", layers_str.c_str());
        dfl_ = std::move(d);
    }

    void dfl_context(uint32_t pos0, int32_t n, int32_t row0) {
        if (!dfl_ || n <= 0) return;
        auto& d = *dfl_;
        const auto& dm = *model_->dfl;
        const auto& c = dm.cfg;
        require(row0 >= 0 && static_cast<uint32_t>(row0 + n) <= d.tap_rows, "DFlash-2 context rows outside taps buffer");
        hip_check(hipSetDevice(model_->device), "set device");
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t H = c.n_embd, fc_in = c.fc_in(), kvd = c.kv_dim();

        if (dm.is_fitq) {
            const float* tp = d.taps + static_cast<size_t>(row0) * fc_in;
            rdna4::fitq::gpu::linear(stream_, dm.fc, tp, d.cx, n, act_slab_.data(), kFitqActivationSlab);
            launch_dfl_rms_norm(stream_, d.cx, dm.enc_norm, d.cx_norm, nullptr, nullptr, n, H, c.eps);
            for (int l = 0; l < c.n_layers; ++l) {
                const auto& L = dm.layers[static_cast<size_t>(l)];
                if (same_rot_in(L.wk, L.wv)) {
                    const auto act = rdna4::fitq::gpu::prepare(
                        stream_, d.cx_norm, n, H, L.wk.rot_in, L.wk.in_signs, act_slab_.data(), kFitqActivationSlab);
                    rdna4::fitq::gpu::linear_prepared(stream_, L.wk, act, d.ck);
                    rdna4::fitq::gpu::linear_prepared(stream_, L.wv, act, d.cv);
                } else {
                    rdna4::fitq::gpu::linear(stream_, L.wk, d.cx_norm, d.ck, n, act_slab_.data(), kFitqActivationSlab);
                    rdna4::fitq::gpu::linear(stream_, L.wv, d.cx_norm, d.cv, n, act_slab_.data(), kFitqActivationSlab);
                }
                launch_dfl_ctx_kv_ring(
                    stream_, d.ck, d.cv, L.k_norm, d.ring_k(l, c), d.ring_v(l, c),
                    n, c.n_head_kv, dfl::kRingSlots, static_cast<int32_t>(pos0), c.rope_base, c.eps);
            }
            d.ring.commit(static_cast<int64_t>(pos0), n);
        } else {
            const bool wmma = d.taps_f16 != nullptr;
            for (int32_t done = 0; done < n;) {
                const int32_t left = n - done;
                const int32_t mc = (wmma && left > 16) ? left : std::min<int32_t>(left, 16);
                const float* tp = d.taps + static_cast<size_t>(row0 + done) * fc_in;
                const int32_t p = static_cast<int32_t>(pos0) + done;
                if (mc <= 16) {
                    launch_dfl_quant_q8_1(stream_, tp, d.taps_q8, mc, fc_in);
                    require(launch_dfl_gemv_q4k(stream_, dm.fc_q4k, d.taps_q8, d.cx, mc, H, fc_in),
                            "DFlash-2 fc GEMV rejected");
                    launch_dfl_rms_norm(stream_, d.cx, dm.enc_norm, nullptr, d.cx_q8, nullptr, mc, H, c.eps);
                    for (int l = 0; l < c.n_layers; ++l) {
                        const auto& L = dm.layers[static_cast<size_t>(l)];
                        require(launch_dfl_gemv_q4k(stream_, L.wk_q4k, d.cx_q8, d.ck, mc, kvd, H) &&
                                launch_dfl_gemv_q4k(stream_, L.wv_q4k, d.cx_q8, d.cv, mc, kvd, H),
                                "DFlash-2 context K/V GEMV rejected");
                        launch_dfl_ctx_kv_ring(
                            stream_, d.ck, d.cv, L.k_norm, d.ring_k(l, c), d.ring_v(l, c),
                            mc, c.n_head_kv, dfl::kRingSlots, p, c.rope_base, c.eps);
                    }
                } else {
                    launch_dfl_to_f16(stream_, tp, d.taps_f16, static_cast<int64_t>(mc) * fc_in);
                    require(g4::launch_gemm_wmma_f16x_fast(stream_, g4::GGMLType::Q4_K, dm.fc_q4k, d.taps_f16, d.cx, mc, H, fc_in),
                            "DFlash-2 fc GEMM rejected");
                    launch_dfl_rms_norm(stream_, d.cx, dm.enc_norm, nullptr, nullptr, d.cx_f16, mc, H, c.eps);
                    for (int l = 0; l < c.n_layers; ++l) {
                        const auto& L = dm.layers[static_cast<size_t>(l)];
                        const Q4KGemmSeg segs[2] = {{L.wk_q4k, d.ck, kvd}, {L.wv_q4k, d.cv, kvd}};
                        if (!launch_gemm_wmma_q4k_f16x_multi(stream_, segs, 2, d.cx_f16, mc, H))
                            require(g4::launch_gemm_wmma_f16x_fast(stream_, g4::GGMLType::Q4_K, L.wk_q4k, d.cx_f16, d.ck, mc, kvd, H) &&
                                    g4::launch_gemm_wmma_f16x_fast(stream_, g4::GGMLType::Q4_K, L.wv_q4k, d.cx_f16, d.cv, mc, kvd, H),
                                    "DFlash-2 context K/V GEMM rejected");
                        launch_dfl_ctx_kv_ring(
                            stream_, d.ck, d.cv, L.k_norm, d.ring_k(l, c), d.ring_v(l, c),
                            mc, c.n_head_kv, dfl::kRingSlots, p, c.rope_base, c.eps);
                    }
                }
                d.ring.commit(p, mc);
                done += mc;
            }
        }
        d.ctx_rows += static_cast<uint64_t>(n);
        ++d.ctx_calls;
        if (prof_) hip_check(hipStreamSynchronize(stream_), "sync DFlash-2 context");
        d.ms_ctx += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void emit_dfl_body(int B) {
        auto& d = *dfl_;
        const auto& dm = *model_->dfl;
        const auto& c = dm.cfg;
        const int32_t H = c.n_embd, qd = c.q_dim(), kvd = c.kv_dim(), cpr = c.conv_proj_rows(), ff = c.n_ff;
        const int32_t* args = d.args_dev();

        // Raw BF16 embeddings -> FP32 (NO RMSNorm!)
        const std::int64_t emb_n = std::int64_t(B) * H;
        k_bf16_to_f32<<<static_cast<unsigned>((emb_n + 255) / 256), 256, 0, stream_>>>(
            reinterpret_cast<const std::uint16_t*>(d.emb_rows), d.h, emb_n);

        for (int l = 0; l < c.n_layers; ++l) {
            const auto& L = dm.layers[static_cast<size_t>(l)];

            // Attention half
            launch_dfl_rms_norm(stream_, d.h, L.attn_norm, d.xn, nullptr, nullptr, B, H, c.eps);
            if (dm.is_fitq) {
                rdna4::fitq::gpu::linear(stream_, L.attn_conv_proj, d.xn, d.dyn, B, act_slab_.data(), kFitqActivationSlab);
                launch_dfl_conv(stream_, d.xn, d.dyn, cpr, L.attn_conv_base, 0, nullptr, d.xc_f32, nullptr, B, H, c.conv_group);
                if (same_rot_in(L.wq, L.wk) && same_rot_in(L.wq, L.wv)) {
                    const auto act = rdna4::fitq::gpu::prepare(
                        stream_, d.xc_f32, B, H, L.wq.rot_in, L.wq.in_signs, act_slab_.data(), kFitqActivationSlab);
                    const rdna4::fitq::gpu::OutputPart qkv_parts[3] = {{L.wq, d.q}, {L.wk, d.k}, {L.wv, d.v}};
                    rdna4::fitq::gpu::linear_prepared_multi(stream_, qkv_parts, 3, act);
                } else {
                    rdna4::fitq::gpu::linear(stream_, L.wq, d.xc_f32, d.q, B, act_slab_.data(), kFitqActivationSlab);
                    rdna4::fitq::gpu::linear(stream_, L.wk, d.xc_f32, d.k, B, act_slab_.data(), kFitqActivationSlab);
                    rdna4::fitq::gpu::linear(stream_, L.wv, d.xc_f32, d.v, B, act_slab_.data(), kFitqActivationSlab);
                }
            } else {
                require(launch_dfl_gemv_bf16(stream_, L.attn_conv_proj_bf16, d.xn, d.dyn, B, cpr, H),
                        "DFlash-2 conv_proj GEMV rejected");
                launch_dfl_conv(stream_, d.xn, d.dyn, cpr, L.attn_conv_base, 0, nullptr, nullptr, d.xc_q8, B, H, c.conv_group);
                require(launch_dfl_gemv_q4k(stream_, L.wq_q4k, d.xc_q8, d.q, B, qd, H) &&
                        launch_dfl_gemv_q4k(stream_, L.wk_q4k, d.xc_q8, d.k, B, kvd, H) &&
                        launch_dfl_gemv_q4k(stream_, L.wv_q4k, d.xc_q8, d.v, B, kvd, H),
                        "DFlash-2 q/k/v GEMV rejected");
            }
            // Note: FITQ drafter Q/K are already in HF rotate_half layout, matching NEOX RoPE in launch_dfl_head_norm_rope!
            launch_dfl_head_norm_rope(stream_, d.q, L.q_norm, d.qn, B, c.n_head, 0, c.rope_base, c.eps, args);
            launch_dfl_head_norm_rope(stream_, d.k, L.k_norm, d.kn, B, c.n_head_kv, 0, c.rope_base, c.eps, args);
            launch_dfl_attention(stream_, d.qn, d.ring_k(l, c), d.ring_v(l, c), d.kn, d.v, d.ao_q8,
                                 B, c.n_head, c.n_head_kv, dfl::kRingSlots, c.window, 0, 0, 0, args);
            if (dm.is_fitq) {
                k_q8_1_to_f32<<<static_cast<unsigned>((std::int64_t(B) * qd + 255) / 256), 256, 0, stream_>>>(
                    d.ao_q8, d.ao_f32, B * qd);
                rdna4::fitq::gpu::linear(stream_, L.wo, d.ao_f32, d.o, B, act_slab_.data(), kFitqActivationSlab);
            } else {
                require(launch_dfl_gemv_q4k(stream_, L.wo_q4k, d.ao_q8, d.o, B, H, qd), "DFlash-2 wo GEMV rejected");
            }
            launch_dfl_conv(stream_, d.o, d.dyn, cpr, L.attn_conv_base, 1, d.h, d.h, nullptr, B, H, c.conv_group);

            // FFN half
            launch_dfl_rms_norm(stream_, d.h, L.ffn_norm, d.xn, nullptr, nullptr, B, H, c.eps);
            if (dm.is_fitq) {
                rdna4::fitq::gpu::linear(stream_, L.ffn_conv_proj, d.xn, d.dyn, B, act_slab_.data(), kFitqActivationSlab);
                launch_dfl_conv(stream_, d.xn, d.dyn, cpr, L.ffn_conv_base, 0, nullptr, d.xc_f32, nullptr, B, H, c.conv_group);
                if (same_rot_in(L.gate, L.up) && L.gate.bits == L.up.bits && L.gate.rot_out == L.up.rot_out &&
                    L.gate.bits != 8) {
                    const auto act = rdna4::fitq::gpu::prepare(
                        stream_, d.xc_f32, B, H, L.gate.rot_in, L.gate.in_signs, act_slab_.data(), kFitqActivationSlab);
                    rdna4::fitq::gpu::linear_swiglu_prepared(stream_, L.gate, L.up, act, d.ff_gate, d.ff_up);
                } else {
                    if (same_rot_in(L.gate, L.up)) {
                        const auto act = rdna4::fitq::gpu::prepare(
                            stream_, d.xc_f32, B, H, L.gate.rot_in, L.gate.in_signs, act_slab_.data(), kFitqActivationSlab);
                        rdna4::fitq::gpu::linear_prepared(stream_, L.gate, act, d.ff_gate);
                        rdna4::fitq::gpu::linear_prepared(stream_, L.up, act, d.ff_up);
                    } else {
                        rdna4::fitq::gpu::linear(stream_, L.gate, d.xc_f32, d.ff_gate, B, act_slab_.data(), kFitqActivationSlab);
                        rdna4::fitq::gpu::linear(stream_, L.up, d.xc_f32, d.ff_up, B, act_slab_.data(), kFitqActivationSlab);
                    }
                    const std::int64_t ff_elems = std::int64_t(B) * ff;
                    k_swiglu_f32_inplace<<<static_cast<unsigned>((ff_elems + 255) / 256), 256, 0, stream_>>>(
                        d.ff_gate, d.ff_up, ff_elems);
                }
                rdna4::fitq::gpu::linear(stream_, L.down, d.ff_gate, d.o, B, act_slab_.data(), kFitqActivationSlab);
            } else {
                require(launch_dfl_gemv_bf16(stream_, L.ffn_conv_proj_bf16, d.xn, d.dyn, B, cpr, H),
                        "DFlash-2 conv_proj GEMV rejected");
                launch_dfl_conv(stream_, d.xn, d.dyn, cpr, L.ffn_conv_base, 0, nullptr, nullptr, d.xc_q8, B, H, c.conv_group);
                launch_gemv_gate_up_swiglu_q8_1_q4k(stream_, L.gate_q4k, L.up_q4k, d.xc_q8, d.ff_q8, ff, H, B);
                require(launch_dfl_gemv_q4k(stream_, L.down_q4k, d.ff_q8, d.o, B, H, ff), "DFlash-2 down GEMV rejected");
            }
            launch_dfl_conv(stream_, d.o, d.dyn, cpr, L.ffn_conv_base, 1, d.h, d.h, nullptr, B, H, c.conv_group);
        }

        launch_dfl_rms_norm(stream_, d.h, dm.out_norm, d.fn, nullptr, nullptr, B, H, c.eps);
    }

    int dfl_draft(int32_t anchor, uint32_t s_pos, int B, int nd, int32_t* drafts, float* probs) {
        auto& d = *dfl_;
        const auto& dm = *model_->dfl;
        const auto& c = dm.cfg;
        nd = std::min(nd, B - 1);
        if (nd <= 0) return 0;
        require(anchor >= 0 && anchor < model_->cfg.n_vocab, "DFlash-2 anchor token out of range");

        hip_check(hipSetDevice(model_->device), "set device");
        const int32_t H = c.n_embd;
        const size_t row_b = static_cast<size_t>(H) * sizeof(std::uint16_t);
        const size_t top = static_cast<size_t>(dfl::kTopBlocks) * dfl::kTopK;

        // Upload anchor + (B - 1) mask BF16 rows + StepArgs in one H2D
        std::memcpy(d.h_emb.get(), model_->host_embd + static_cast<size_t>(anchor) * H, row_b);
        const auto* mask_row = model_->host_embd + static_cast<size_t>(c.mask_token) * H;
        for (int i = 1; i < B; ++i) std::memcpy(d.h_emb.get() + static_cast<size_t>(i) * row_b, mask_row, row_b);
        if (!d.ring.complete(s_pos)) ++d.cold_drafts;
        const dfl::StepArgs sa = dfl::make_step_args(d.ring, s_pos);
        std::memcpy(d.h_emb.get() + d.args_off, &sa, sizeof(sa));
        hip_check(rdna4::runtime::copy_pinned(d.emb_rows, d.h_emb.device(), d.args_off + sizeof(sa),
                                              hipMemcpyHostToDevice, stream_), "upload DFlash-2 rows");

        // Drafter body (HIP graph when enabled)
        hipGraphExec_t exec = nullptr;
        if (d.opt.graph && !d.graph_failed) {
            auto& graph = (B == d.B) ? d.graph : d.short_graph;
            if (!graph) {
                graph = rdna4::runtime::capture_graph(stream_, [&] { emit_dfl_body(B); });
                if (!graph) {
                    d.graph_failed = true;
                    std::fprintf(stderr, "[mofu] muse-fitq: DFlash-2 graph capture failed; using eager launches\n");
                }
            }
            exec = graph;
        }
        if (exec) hip_check(hipGraphLaunch(exec, stream_), "launch DFlash-2 graph");
        else emit_dfl_body(B);

        // Selector hidden projection on rows 1..nd
        if (d.opt.selector) {
            if (dm.is_fitq) {
                rdna4::fitq::gpu::linear(stream_, dm.sel_hidden, d.fn + H, d.gate, nd,
                                         act_slab_.data(), kFitqActivationSlab);
            } else {
                require(launch_dfl_gemv_bf16(stream_, dm.sel_hidden_bf16, d.fn + H, d.gate, nd, c.selector_rank, H),
                        "DFlash-2 selector GEMV rejected");
            }
            hip_check(hipMemcpyAsync(d.h_gate.get(), d.gate,
                                     static_cast<size_t>(nd) * c.selector_rank * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_), "read DFlash-2 selector gate");
        }

        // Raw target t4 LM head (NO logit_scale / NO softcap) + partial top-k
        rdna4::fitq::gpu::linear(stream_, model_->head, d.fn + H, d.logits, nd, act_slab_.data(), kFitqActivationSlab);
        launch_dfl_topk_partial(stream_, d.logits, nd, model_->cfg.n_vocab, 0, d.top_val, d.top_id);
        hip_check(hipMemcpyAsync(d.h_val.get(), d.top_val, static_cast<size_t>(nd) * top * sizeof(float),
                                 hipMemcpyDeviceToHost, stream_), "read DFlash-2 top_val");
        hip_check(hipMemcpyAsync(d.h_id.get(), d.top_id, static_cast<size_t>(nd) * top * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream_), "read DFlash-2 top_id");
        hip_check(done_.finish(stream_), "finish DFlash-2 draft");

        // Host top-k merge + selector walk
        std::array<dfl::Cand, static_cast<size_t>(dfl::kMaxBlock) * dfl::kTopK> cands{};
        std::vector<dfl::Cand> pool;
        pool.reserve(top);
        for (int i = 0; i < nd; ++i) {
            pool.clear();
            const size_t base = static_cast<size_t>(i) * top;
            for (size_t j = 0; j < top; ++j)
                pool.push_back(dfl::Cand{d.h_val[base + j], d.h_id[base + j]});
            dfl::topk_merge(pool, dfl::kTopK, cands.data() + static_cast<size_t>(i) * dfl::kTopK);
        }

        const int rank = c.selector_rank;
        if (dm.is_fitq) {
            return selector_walk_plain8(anchor, nd, dfl::kTopK, rank, cands.data(), d.h_gate.get(),
                                        dm.pred_codes, dm.pred_scales, dm.succ_codes, dm.succ_scales,
                                        d.opt.selector, drafts, probs);
        }
        const dfl::RowFn pred = [&dm, rank](int32_t t) { return dm.sel_pred_bf16.data() + static_cast<size_t>(t) * rank; };
        const dfl::RowFn succ = [&dm, rank](int32_t t) { return dm.sel_succ_bf16.data() + static_cast<size_t>(t) * rank; };
        return dfl::selector_walk(anchor, nd, dfl::kTopK, rank, cands.data(), d.h_gate.get(),
                                  pred, succ, d.opt.selector, drafts, probs);
    }

    rdna4::SpeculativeBlock dflash_round(int32_t token, unsigned max_predictions,
                                         rdna4::Sampler* sampler, std::span<const int32_t> history) {
        rdna4::SpeculativeBlock block;
        if (!max_predictions) return block;
        require(pos_ < context_, "decode exceeds context");
        draft_ms_ = verify_ms_ = 0.0;
        if (!dfl_) {
            block.tokens[0] = decode_greedy(token);
            block.produced = 1;
            return block;
        }
        auto& d = *dfl_;
        ++d.rounds;
        const bool adaptive = sampler && adaptive_window_ && d.B == 8;
        const bool auto_block = auto_block_ && d.B == 8 && model_->dfl->is_fitq;
        const int draft_block = auto_block ? block_policy_.width() : (adaptive && !window_policy_.wide() ? 4 : d.B);
        const int room = static_cast<int>(context_ - pos_);
        const int nd = std::min({draft_block - 1, d.opt.max_drafts(), static_cast<int>(max_predictions) - 1, room - 1,
                                 static_cast<int>(block.tokens.size()) - 1, static_cast<int>(rows_cap_) - 1});
        std::array<int32_t, dfl::kMaxBlock> drafts{};
        std::array<float, dfl::kMaxBlock> probs{};
        int rows = 1;
        if (nd > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            const int made = dfl_draft(token, pos_, draft_block, nd, drafts.data(), probs.data());
            draft_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            d.ms_draft += draft_ms_;
            if (adaptive && made > 0)
                rows = int(window_policy_.choose(std::span(probs).first(size_t(made))));
            else
                rows = made > 0 ? dfl::choose_rows(std::span<const float>(probs.data(), size_t(made)), made, d.opt.conf) : 1;
        }
        if (sampler) {
            const auto recent = sampler->recent(history);
            penalty_window_.assign(recent.begin(), recent.end());
            row_logits_.resize(static_cast<size_t>(model_->cfg.n_vocab));
        }
        if (rows <= 1) {
            if (auto_block) block_policy_.observe(0);
            if (adaptive) window_policy_.advance(0);
            ++d.plain_steps;
            ++d.rows_hist[1];
            if (sampler) {
                decode(token, row_logits_);
                (void)rdna4::detail::accept_sampled(*sampler, penalty_window_, {}, row_logits_, row_logits_.size(), nullptr,
                                                    block.tokens[0]);
            } else {
                block.tokens[0] = decode_greedy(token);
            }
            block.produced = 1;
            return block;
        }

        std::array<int32_t, dfl::kVerifyRowsMax> ids{};
        std::array<int32_t, dfl::kVerifyRowsMax> preds{};
        ids[0] = token;
        std::copy_n(drafts.begin(), rows - 1, ids.begin() + 1);
        ledger_.begin_write(static_cast<std::size_t>(rows));
        const auto tv = std::chrono::steady_clock::now();
        run_verify_rows(std::span<const int32_t>(ids.data(), size_t(rows)),
                        std::span<int32_t>(preds.data(), size_t(rows)),
                        0, sampler != nullptr);
        const std::span<const int32_t> proposed(drafts.data(), size_t(rows - 1));
        dfl::RoundResult rr;
        if (sampler) {
            const size_t V = static_cast<size_t>(model_->cfg.n_vocab);
            rr.accepted = rdna4::detail::accept_sampled(
                *sampler, penalty_window_, proposed,
                [this, V](unsigned m) { return std::span<const float>(logits_host_.get() + size_t(m) * V, V); },
                nullptr, rr.next);
        } else {
            rr = dfl::accept_prefix(proposed, std::span<const int32_t>(preds.data(), size_t(rows)));
        }
        const uint32_t pos0 = pos_;
        pos_ += rr.commit_rows();
        dfl_context(pos0, static_cast<int32_t>(rr.commit_rows()), 0);
        ledger_.commit(std::span<const int32_t>(ids.data(), rr.commit_rows()));
        verify_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv).count();
        d.ms_verify += verify_ms_;
        if (auto_block) block_policy_.observe(rr.accepted);
        ++d.spec_rounds;
        d.drafted += static_cast<uint64_t>(rows - 1);
        d.accepted += rr.accepted;
        if (adaptive) {
            window_policy_.observe(std::span(probs).first(size_t(rows - 1)), rr.accepted);
            window_policy_.advance(rr.accepted);
        }
        ++d.rows_hist[rows];
        ++d.acc_hist[rr.accepted];
        std::copy_n(drafts.begin(), rr.accepted, block.tokens.begin());
        block.tokens[rr.accepted] = rr.next;
        block.produced = rr.accepted + 1;
        block.drafted = static_cast<unsigned>(rows - 1);
        return block;
    }

    std::shared_ptr<FitqModelState> model_;
    std::unique_lock<std::mutex> lock_;
    uint32_t context_ = 0;
    uint32_t max_batch_ = 0;
    uint32_t rows_cap_ = 4;
    uint32_t pos_ = 0;
    size_t partial_row_floats_ = 0;
    rdna4::PrefixLedger ledger_;
    hipStream_t stream_ = nullptr;
    hipEvent_t upload_done_ = nullptr;
    bool upload_pending_ = false;
    StreamDone done_;
    bool use_graph_ = env_flag("MOFU_MUSE_GRAPH", true);
    bool graph_failed_ = false;
    bool verify_graph_ = env_flag("MOFU_MUSE_VERIFY_GRAPH", false);
    rdna4::runtime::HipGraphCache<8> verify_graphs_;
    rdna4::runtime::HipGraphCache<8> decode_graphs_;
    bool adaptive_window_ = false;
    const bool auto_block_ = env_flag("MOFU_MUSE_FITQ_AUTO", false) && !adaptive_window_ &&
                             !std::getenv("MOFU_MUSE_DFLASH_CONF") && !std::getenv("MOFU_MUSE_DFLASH_BLOCK");
    rdna4::detail::FitqBlockPolicy block_policy_;
    rdna4::detail::DraftWindow window_policy_;
    double draft_ms_ = 0.0, verify_ms_ = 0.0;
    std::vector<float> row_logits_;
    std::vector<int32_t> penalty_window_;

    DeviceMemory kv_arena_, target_slab_, act_slab_;
    std::vector<int32_t> kv_caps_;
    std::vector<void*> k_cache_, v_cache_;

    float *x_{}, *norm_{}, *proj_{}, *q_{}, *k_{}, *v_{}, *gate_{}, *attn_out_{};
    void* attn_tmp_{};
    float *ff_gate_{}, *ff_up_{}, *logits_{}, *partial_{};
    std::uint16_t* embd_dev_{};
    int32_t* pos_dev_{};
    ArgmaxScratch* argmax_scratch_{};
    rdna4::runtime::SingleTransferDecodeOut* decode_out_dev_{};

    Pinned<std::uint16_t> embd_host_;
    Pinned<int32_t> pos_host_;
    Pinned<float> logits_host_;
    Pinned<rdna4::runtime::SingleTransferDecodeOut> decode_out_host_;

    std::unique_ptr<DflSessionState> dfl_;
    std::unique_ptr<FitqProfile> prof_;
};

// ---- Backend ----

class FitqBackend final : public rdna4::ModelBackend {
public:
    explicit FitqBackend(rdna4::MuseGlimmerOptions opts) : opts_(std::move(opts)) {}

    std::size_t vocab() const override {
        return state_ ? static_cast<std::size_t>(state_->cfg.n_vocab) : 0;
    }

    int active_secondary() const override { return -1; }

    void load(const rdna4::WeightIndex& index, const rdna4::ExecutionPlan&) override {
        require(!state_, "model already loaded");
        require(index.fitq != nullptr, "expected a FITQ checkpoint");
        require(!opts_.tp2, "Muse FITQ dual-GPU TP2 is not wired yet; run single 16 GB GPU (--secondary -1)");

        const File& file = *index.fitq;
        auto st = std::make_shared<FitqModelState>();
        st->opts = opts_;
        st->cfg = fitq_config(file);
        st->device = opts_.dev_large >= 0 ? opts_.dev_large : opts_.inference.primary;
        st->kv_q8 = rdna4::kvq8::enabled("MOFU_MUSE_KV_Q8");

        // Inspect optional drafter path BEFORE allocating target arena so VRAM check is exact.
        std::string draft_path;
        if (const char* e = std::getenv("MOFU_MUSE_DRAFT"); e && *e) draft_path = e;
        std::unique_ptr<File> dfile;
        std::unique_ptr<g4::GGUFFile> dgguf;
        bool draft_is_fitq = false;
        Bytes draft_gpu_bytes = 0;
        dfl::DflashConfig draft_cfg;

        if (!draft_path.empty()) {
            const std::filesystem::path dp(draft_path);
            std::error_code ec;
            draft_is_fitq = std::filesystem::is_directory(dp, ec) || dp.extension() == ".fitq";
            if (draft_is_fitq) {
                dfile = std::make_unique<File>(File::open(dp));
                fitq_check_pair(file, *dfile);
                draft_cfg = fitq_drafter_config(*dfile);
                draft_gpu_bytes = fitq_drafter_bytes(*dfile, draft_cfg).gpu();
            } else {
                dgguf = std::make_unique<g4::GGUFFile>();
                std::string err;
                require(dgguf->open(draft_path, err), "DFlash-2 drafter: " + err);
                dfl::MetaSource meta;
                meta.i64 = [&](const std::string& k) -> std::optional<std::int64_t> {
                    const auto* kv = dgguf->get_kv(k);
                    if (!kv) return std::nullopt;
                    if (kv->type == g4::GGUFValType::UINT32 || kv->type == g4::GGUFValType::INT32 ||
                        kv->type == g4::GGUFValType::UINT64 || kv->type == g4::GGUFValType::INT64)
                        return kv->as_i64();
                    return std::nullopt;
                };
                meta.f64 = [&](const std::string& k) -> std::optional<double> {
                    const auto* kv = dgguf->get_kv(k);
                    if (!kv) return std::nullopt;
                    if (kv->type == g4::GGUFValType::FLOAT32 || kv->type == g4::GGUFValType::FLOAT64)
                        return kv->as_f64();
                    return std::nullopt;
                };
                meta.boolean = [&](const std::string& k) -> std::optional<bool> {
                    const auto* kv = dgguf->get_kv(k);
                    return kv && kv->type == g4::GGUFValType::BOOL ? std::optional<bool>(kv->as_bool()) : std::nullopt;
                };
                meta.i64_arr = [&](const std::string& k) -> std::vector<std::int64_t> {
                    const auto* kv = dgguf->get_kv(k);
                    if (!kv) return {};
                    if (const auto* a = std::get_if<std::vector<int64_t>>(&kv->data)) return *a;
                    if (const auto* u = std::get_if<std::vector<uint64_t>>(&kv->data)) {
                        std::vector<int64_t> out;
                        out.reserve(u->size());
                        for (auto v : *u) out.push_back(static_cast<int64_t>(v));
                        return out;
                    }
                    return {};
                };
                meta.str = [&](const std::string& k) -> std::string { return dgguf->get_str(k); };
                draft_cfg = dfl::DflashConfig::parse(meta);
                draft_cfg.validate({st->cfg.n_layers, st->cfg.n_embd, st->cfg.n_vocab});
                for (const auto& t : dgguf->tensors()) {
                    if (t.name == "selector_predecessor.weight" || t.name == "selector_successor.weight") continue;
                    draft_gpu_bytes += align256(t.nbytes);
                }
            }
        }

        const auto& cfg = st->cfg;
        const auto single = MuseTPPlan::make_single(cfg);
        const FitqBytes fb = fitq_target_bytes(file, cfg, single.rank[0]);
        const uint32_t eff_batch = std::max(1u, std::min({opts_.max_batch, kFitqMaxBatch, opts_.inference.context}));
        const Bytes kv_b = kv_bytes_for_ctx(cfg, opts_.inference.context, eff_batch, st->kv_q8);
        const Bytes scratch_b = fitq_scratch_bytes(!draft_path.empty());
        const Bytes need = fb.gpu() + draft_gpu_bytes + kv_b + scratch_b;
        const auto avail = available_vram(st->device, opts_.vram_reserve_large);
        constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
        std::fprintf(stderr,
            "[mofu] muse-fitq: weights %.2f GiB%s, KV %s %.2f GiB (ctx %u), scratch %.2f GiB\n",
            double(fb.gpu()) / GiB,
            draft_gpu_bytes ? (std::string(" + draft ") + std::to_string(draft_gpu_bytes / MiB) + " MiB").c_str() : "",
            st->kv_q8 ? "Q8_0" : "FP16", double(kv_b) / GiB,
            static_cast<unsigned>(opts_.inference.context), double(scratch_b) / GiB);
        if (avail.has_value() && need > *avail) {
            char msg[384];
            std::snprintf(msg, sizeof(msg),
                          "GPU %d needs %.2f GiB (weights %.2f + draft %.2f + KV %.2f + scratch %.2f GiB), available %.2f GiB (short by %.2f GiB)",
                          st->device, double(need) / GiB, double(fb.gpu()) / GiB, double(draft_gpu_bytes) / GiB,
                          double(kv_b) / GiB, double(scratch_b) / GiB, double(*avail) / GiB, double(need - *avail) / GiB);
            require(false, msg);
        }

        // Map target file read-only for zero-copy host BF16 embedding and fast streaming upload.
        st->mapped = std::make_unique<MappedFile>(file.path());
        const auto& t_embd = file.at(file.name_of("embedding"));
        st->host_embd = reinterpret_cast<const std::uint16_t*>(st->mapped->at(t_embd.data.offset, t_embd.data.bytes));

        hip_check(hipSetDevice(st->device), "set device");
        st->arena.allocate(st->device, fb.gpu(), "allocate Muse FITQ weight arena");

        constexpr size_t kChunkBytes = 32u << 20;
        Pinned<std::uint8_t> stage;
        stage.allocate(kChunkBytes);
        hipStream_t up_stream = nullptr;
        hip_check(hipStreamCreate(&up_stream), "create upload stream");

        auto upload_bytes = [&](void* dst_dev, const std::uint8_t* src_host, size_t nbytes) {
            size_t off = 0;
            while (off < nbytes) {
                const size_t chunk = std::min(kChunkBytes, nbytes - off);
                std::memcpy(stage.get(), src_host + off, chunk);
                hip_check(hipMemcpyAsync(static_cast<std::uint8_t*>(dst_dev) + off, stage.get(), chunk,
                                         hipMemcpyHostToDevice, up_stream), "upload FITQ payload");
                hip_check(hipStreamSynchronize(up_stream), "sync upload chunk");
                off += chunk;
            }
        };

        auto upload_bf16_as_f32 = [&](DeviceMemory& arena, const MappedFile& mf, const Tensor& t, float add_bias) -> const float* {
            const size_t count = static_cast<size_t>(t.data.bytes / 2);
            const auto* raw = reinterpret_cast<const std::uint16_t*>(mf.at(t.data.offset, t.data.bytes));
            std::vector<float> vals(count);
            for (size_t i = 0; i < count; ++i) vals[i] = rdna4::fitq::bf16_to_fp32(raw[i]) + add_bias;
            float* dst = arena.take<float>(count);
            hip_check(hipMemcpy(dst, vals.data(), count * sizeof(float), hipMemcpyHostToDevice), "upload norm");
            return dst;
        };

        auto upload_fitq_matrix = [&](DeviceMemory& arena, const File& f, const MappedFile& mf,
                                      std::unordered_map<std::string, const std::uint8_t*>& sign_map,
                                      const Tensor& t) -> MatrixDesc {
            MatrixDesc d;
            d.rows = static_cast<int>(t.rows());
            d.cols = static_cast<int>(t.cols());
            d.rot_in = static_cast<int>(t.rot_in);
            d.rot_out = static_cast<int>(t.rot_out);
            if (t.kind == Kind::Plain8) {
                d.bits = 8;
                d.unit = 1.0f;
                d.centre = 128.0f;
            } else {
                require(t.code != nullptr, "packed matrix missing code: " + t.name);
                require(t.code->kS % 8 == 0 || t.code->kS == 20, "unsupported FITQ code " + std::string(t.code->name) + ": " + t.name);
                d.bits = static_cast<int>(t.code->kS / 4);
                d.unit = t.unit;
                d.centre = t.code->centre();
            }
            auto* d_data = arena.take(t.data.bytes);
            upload_bytes(d_data, mf.at(t.data.offset, t.data.bytes), static_cast<size_t>(t.data.bytes));
            d.data = d_data;

            auto* d_scale = arena.take<std::uint16_t>(t.scale.bytes / 2);
            upload_bytes(d_scale, mf.at(t.scale.offset, t.scale.bytes), static_cast<size_t>(t.scale.bytes));
            d.scales = d_scale;

            if (t.rot_in > 1 && !t.sign_in.empty()) {
                if (const auto it = sign_map.find(t.sign_in); it != sign_map.end()) {
                    d.in_signs = it->second;
                } else {
                    const auto& ts = f.at(t.sign_in);
                    auto* dst = arena.take(ts.data.bytes);
                    upload_bytes(dst, mf.at(ts.data.offset, ts.data.bytes), static_cast<size_t>(ts.data.bytes));
                    sign_map.emplace(t.sign_in, dst);
                    d.in_signs = dst;
                }
            }
            if (t.out_signs) {
                auto* d_so = arena.take(t.out_signs.bytes);
                upload_bytes(d_so, mf.at(t.out_signs.offset, t.out_signs.bytes), static_cast<size_t>(t.out_signs.bytes));
                d.out_signs = d_so;
            }
            return d;
        };

        // Constant Q/K norms (3.87f and 1.0f)
        {
            std::vector<float> qn(cfg.head_dim, 3.87f), kn(cfg.head_dim, 1.0f);
            float* dq = st->arena.take<float>(cfg.head_dim);
            float* dk = st->arena.take<float>(cfg.head_dim);
            hip_check(hipMemcpy(dq, qn.data(), qn.size() * sizeof(float), hipMemcpyHostToDevice), "upload q_norm");
            hip_check(hipMemcpy(dk, kn.data(), kn.size() * sizeof(float), hipMemcpyHostToDevice), "upload k_norm");
            st->q_norm_const = dq;
            st->k_norm_const = dk;
        }

        std::unordered_map<std::string, const std::uint8_t*> target_signs;
        const auto& layers_prefix = file.name_of("layers");
        const std::string final_norm_name = layers_prefix.substr(0, layers_prefix.size() - 7) + "norm.weight";
        st->output_norm = upload_bf16_as_f32(st->arena, *st->mapped, file.at(final_norm_name), 0.0f);
        st->head = upload_fitq_matrix(st->arena, file, *st->mapped, target_signs, file.at(file.name_of("head")));

        st->layers.resize(cfg.n_layers);
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            auto& lw = st->layers[il];
            const std::string p = layers_prefix + std::to_string(il) + ".";
            lw.attn_norm = upload_bf16_as_f32(st->arena, *st->mapped, file.at(p + "input_layernorm.weight"), 1.0f);
            lw.attn_post_norm = upload_bf16_as_f32(st->arena, *st->mapped, file.at(p + "post_attention_layernorm.weight"), 1.0f);
            lw.ffn_norm = upload_bf16_as_f32(st->arena, *st->mapped, file.at(p + "pre_feedforward_layernorm.weight"), 1.0f);
            lw.ffn_post_norm = upload_bf16_as_f32(st->arena, *st->mapped, file.at(p + "post_feedforward_layernorm.weight"), 1.0f);
            lw.wq = upload_fitq_matrix(st->arena, file, *st->mapped, target_signs, file.at(p + "self_attn.q_proj.weight"));
            lw.wk = upload_fitq_matrix(st->arena, file, *st->mapped, target_signs, file.at(p + "self_attn.k_proj.weight"));
            lw.wv = upload_fitq_matrix(st->arena, file, *st->mapped, target_signs, file.at(p + "self_attn.v_proj.weight"));
            lw.wgate = upload_fitq_matrix(st->arena, file, *st->mapped, target_signs, file.at(p + "self_attn.gate_proj.weight"));
            lw.wo = upload_fitq_matrix(st->arena, file, *st->mapped, target_signs, file.at(p + "self_attn.o_proj.weight"));
            lw.ffn_gate = upload_fitq_matrix(st->arena, file, *st->mapped, target_signs, file.at(p + "mlp.gate_proj.weight"));
            lw.ffn_up = upload_fitq_matrix(st->arena, file, *st->mapped, target_signs, file.at(p + "mlp.up_proj.weight"));
            lw.ffn_down = upload_fitq_matrix(st->arena, file, *st->mapped, target_signs, file.at(p + "mlp.down_proj.weight"));
        }

        // Upload optional drafter (FITQ 5l-kor / 3l-kor OR GGUF DFlash-2)
        if (!draft_path.empty()) {
            auto dm = std::make_unique<DflModel>();
            dm->is_fitq = draft_is_fitq;
            dm->path = draft_path;
            dm->cfg = draft_cfg;
            dm->tap_slot = draft_cfg.tap_slots(cfg.n_layers);
            dm->gpu_bytes = draft_gpu_bytes;
            dm->arena.allocate(st->device, draft_gpu_bytes, "allocate DFlash-2 drafter arena");
            dm->layers.resize(static_cast<size_t>(draft_cfg.n_layers));

            if (draft_is_fitq) {
                dm->mapped = std::make_unique<MappedFile>(dfile->path());
                std::unordered_map<std::string, const std::uint8_t*> d_signs;
                dm->fc = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs, dfile->at("fc.weight"));
                dm->enc_norm = upload_bf16_as_f32(dm->arena, *dm->mapped, dfile->at("hidden_norm.weight"), 0.0f);
                dm->out_norm = upload_bf16_as_f32(dm->arena, *dm->mapped, dfile->at("norm.weight"), 0.0f);
                dm->sel_hidden = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs,
                                                    dfile->at("candidate_selector.hidden_projection.weight"));
                const auto& dp = dfile->name_of("layers");
                for (int l = 0; l < draft_cfg.n_layers; ++l) {
                    const std::string p = dp + std::to_string(l) + ".";
                    auto& L = dm->layers[static_cast<size_t>(l)];
                    L.attn_conv_base = upload_bf16_as_f32(dm->arena, *dm->mapped, dfile->at(p + "attention_conv.base_kernel"), 0.0f);
                    L.attn_conv_proj = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs,
                                                          dfile->at(p + "attention_conv.kernel_projection.weight"));
                    L.attn_norm = upload_bf16_as_f32(dm->arena, *dm->mapped, dfile->at(p + "input_layernorm.weight"), 0.0f);
                    L.q_norm = upload_bf16_as_f32(dm->arena, *dm->mapped, dfile->at(p + "self_attn.q_norm.weight"), 0.0f);
                    L.k_norm = upload_bf16_as_f32(dm->arena, *dm->mapped, dfile->at(p + "self_attn.k_norm.weight"), 0.0f);
                    L.wq = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs, dfile->at(p + "self_attn.q_proj.weight"));
                    L.wk = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs, dfile->at(p + "self_attn.k_proj.weight"));
                    L.wv = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs, dfile->at(p + "self_attn.v_proj.weight"));
                    L.wo = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs, dfile->at(p + "self_attn.o_proj.weight"));
                    L.ffn_conv_base = upload_bf16_as_f32(dm->arena, *dm->mapped, dfile->at(p + "mlp_conv.base_kernel"), 0.0f);
                    L.ffn_conv_proj = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs,
                                                         dfile->at(p + "mlp_conv.kernel_projection.weight"));
                    L.ffn_norm = upload_bf16_as_f32(dm->arena, *dm->mapped, dfile->at(p + "post_attention_layernorm.weight"), 0.0f);
                    L.gate = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs, dfile->at(p + "mlp.gate_proj.weight"));
                    L.up = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs, dfile->at(p + "mlp.up_proj.weight"));
                    L.down = upload_fitq_matrix(dm->arena, *dfile, *dm->mapped, d_signs, dfile->at(p + "mlp.down_proj.weight"));
                }
                // Zero-copy mapped host plain8 selector codebooks
                const auto& t_pred = dfile->at("candidate_selector.predecessor_codebook");
                const auto& t_succ = dfile->at("candidate_selector.successor_codebook");
                dm->pred_codes = dm->mapped->at(t_pred.data.offset, t_pred.data.bytes);
                dm->pred_scales = reinterpret_cast<const std::uint16_t*>(dm->mapped->at(t_pred.scale.offset, t_pred.scale.bytes));
                dm->succ_codes = dm->mapped->at(t_succ.data.offset, t_succ.data.bytes);
                dm->succ_scales = reinterpret_cast<const std::uint16_t*>(dm->mapped->at(t_succ.scale.offset, t_succ.scale.bytes));
            } else {
                std::vector<std::uint8_t> tmp_host;
                auto up_gguf = [&](const std::string& name) -> const void* {
                    const auto* t = dgguf->find_tensor(name);
                    require(t != nullptr, "GGUF DFlash-2 missing tensor " + name);
                    tmp_host.resize(t->nbytes);
                    require(dgguf->read_tensor(*t, tmp_host.data()), "failed reading " + name);
                    auto* dst = dm->arena.take(t->nbytes);
                    upload_bytes(dst, tmp_host.data(), t->nbytes);
                    return dst;
                };
                auto f32 = [&](const std::string& n) { return static_cast<const float*>(up_gguf(n)); };
                auto bf16 = [&](const std::string& n) { return static_cast<const std::uint16_t*>(up_gguf(n)); };
                dm->fc_q4k = up_gguf("fc.weight");
                dm->enc_norm = f32("enc.output_norm.weight");
                dm->out_norm = f32("output_norm.weight");
                dm->sel_hidden_bf16 = bf16("selector_hidden.weight");
                for (int l = 0; l < draft_cfg.n_layers; ++l) {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    auto& L = dm->layers[static_cast<size_t>(l)];
                    L.attn_conv_base = f32(p + "attn_conv_base");
                    L.attn_conv_proj_bf16 = bf16(p + "attn_conv_proj.weight");
                    L.attn_norm = f32(p + "attn_norm.weight");
                    L.q_norm = f32(p + "attn_q_norm.weight");
                    L.k_norm = f32(p + "attn_k_norm.weight");
                    L.wq_q4k = up_gguf(p + "attn_q.weight");
                    L.wk_q4k = up_gguf(p + "attn_k.weight");
                    L.wv_q4k = up_gguf(p + "attn_v.weight");
                    L.wo_q4k = up_gguf(p + "attn_output.weight");
                    L.ffn_conv_base = f32(p + "ffn_conv_base");
                    L.ffn_conv_proj_bf16 = bf16(p + "ffn_conv_proj.weight");
                    L.ffn_norm = f32(p + "ffn_norm.weight");
                    L.gate_q4k = up_gguf(p + "ffn_gate.weight");
                    L.up_q4k = up_gguf(p + "ffn_up.weight");
                    L.down_q4k = up_gguf(p + "ffn_down.weight");
                }
                auto host_bf16 = [&](const char* name, std::vector<std::uint16_t>& out) {
                    const auto* t = dgguf->find_tensor(name);
                    require(t != nullptr, std::string("GGUF DFlash-2 missing tensor ") + name);
                    out.resize(t->nbytes / sizeof(std::uint16_t));
                    require(dgguf->read_tensor(*t, out.data()), std::string("failed reading ") + name);
                };
                host_bf16("selector_predecessor.weight", dm->sel_pred_bf16);
                host_bf16("selector_successor.weight", dm->sel_succ_bf16);
            }
            st->dfl = std::move(dm);
        }

        hip_check(hipStreamSynchronize(up_stream), "finish FITQ uploads");
        hip_check(hipStreamDestroy(up_stream), "destroy upload stream");
        st->mapped->release();
        if (st->dfl && st->dfl->mapped) st->dfl->mapped->release();
        state_ = std::move(st);
    }

    std::unique_ptr<rdna4::Session> create_session(uint32_t context) override {
        require(state_ != nullptr, "model not loaded");
        require(context >= 1, "invalid context length");
        return std::make_unique<FitqSession>(state_, context);
    }

private:
    rdna4::MuseGlimmerOptions opts_;
    std::shared_ptr<FitqModelState> state_;
};

} // namespace
} // namespace mg

namespace rdna4 {
std::unique_ptr<ModelBackend> muse_fitq_backend(MuseGlimmerOptions options) {
    return std::make_unique<mg::FitqBackend>(std::move(options));
}
} // namespace rdna4
