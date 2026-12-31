#include "backend.hpp"
#include "config.hpp"
#include "dflash.hpp"
#include <rdna4/draft_window.hpp>
#include "kernels.hpp"
#include "profile.hpp"
#include "../gemma4/gguf.hpp"
#include "../gemma4/hip_common.hpp"
#include "../gemma4/kernels_blocks.hpp"
#include "../gemma4/kernels_fast.hpp"
#include "../../src/runtime/tp2_hip_graph.hpp"
#include <rdna4/runtime/device_clear.hpp>
#include <rdna4/runtime/stream_done.hpp>

#include <rdna4/autotuner.hpp>
#include <rdna4/hardware.hpp>
#include <rdna4/prefix_cache.hpp>
#include <rdna4/runtime/autotune_timer.hpp>
#include <rdna4/runtime/image_batch.hpp>
#include <rdna4/speculative.hpp>
#include <rdna4/runtime/tp2_graph.hpp>

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace mg {
namespace {

using rdna4::Bytes;
using rdna4::MiB;

void hip_require(hipError_t err, const char * op) {
    if (err != hipSuccess)
        throw std::runtime_error(std::string("Muse-Glimmer ") + op + ": " + hipGetErrorString(err));
}

void require(bool ok, const std::string & msg) {
    if (!ok) throw std::runtime_error("Muse-Glimmer: " + msg);
}

struct DevBuf {
    void * ptr = nullptr;
    int dev = -1;
    size_t bytes = 0;

    DevBuf() = default;
    ~DevBuf() { release(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    DevBuf(DevBuf && o) noexcept : ptr(o.ptr), dev(o.dev), bytes(o.bytes) {
        o.ptr = nullptr; o.dev = -1; o.bytes = 0;
    }
    DevBuf & operator=(DevBuf && o) noexcept {
        if (this != &o) { release(); ptr = o.ptr; dev = o.dev; bytes = o.bytes; o.ptr = nullptr; o.dev = -1; o.bytes = 0; }
        return *this;
    }

    void alloc(int device, size_t nbytes) {
        release();
        if (!nbytes) return;
        hip_require(hipSetDevice(device), "set device");
        hip_require(hipMalloc(&ptr, nbytes), "hipMalloc");
        dev = device;
        bytes = nbytes;
    }

    void release() {
        if (ptr) {
            (void)hipSetDevice(dev);
            (void)hipFree(ptr);
            ptr = nullptr; dev = -1; bytes = 0;
        }
    }
};

struct LayerWeights {
    // Set once after sharding. Only a homogeneous group may use a fused Q4_K launch.
    bool q4_qkvg = false, q4_glu = false, q4_wo = false, q4_down = false;
    void * attn_norm = nullptr;      // F32 [dim]
    void * attn_post_norm = nullptr; // F32 [dim]
    void * attn_q_norm = nullptr;    // F32 [128]
    void * attn_k_norm = nullptr;    // F32 [128]
    void * ffn_norm = nullptr;       // F32 [dim]
    void * ffn_post_norm = nullptr;  // F32 [dim]

    void * wq = nullptr;             // Q4_K [dim, q_head_count * 128]
    void * wk = nullptr;             // Q4_K [dim, n_head_kv * 128]
    void * wv = nullptr;             // Q4_K [dim, n_head_kv * 128]
    void * wgate = nullptr;          // Q4_K [dim, q_head_count * 128]
    void * wo = nullptr;             // Q4_K [q_head_count * 128, dim]
    void * ffn_gate = nullptr;       // Q4_K [dim, ff_count]
    void * ffn_up = nullptr;         // Q4_K [dim, ff_count]
    void * ffn_down = nullptr;       // Q4_K [ff_count, dim]

    // wq | wk | wv | wgate carved back-to-back: decode runs them as ONE [2*q_dim + 2*kv_dim, dim] GEMV.
    bool qkvg_contig = false;
};

struct RankWeights {
    int device = 0;
    MuseRankShard shard;
    DevBuf arena; // single monolithic weight arena on device
    void * output_norm = nullptr; // F32 [dim]
    void * output = nullptr;      // Q4_K [dim, vocab_count]
    std::vector<LayerWeights> layers;
    bool q4_output = false;
    std::unordered_map<const void *, g4::GGMLType> types; // Of the matrices.

    // The products below serve files with any other matrices than Q4_K (ModelState::blocks). x: M activation rows. Every row
    // gets the same bits whatever M is.
    void rows(hipStream_t s, std::initializer_list<std::pair<const void *, std::pair<float *, int32_t>>> to, const g4::block_q8_1 * x, int32_t M, int32_t K) const {
        for (int32_t m0 = 0; m0 < M; m0 += g4::kBlockRows) {
            g4::BlockMatrix w[4];
            int n = 0;
            for (const auto & [matrix, out] : to)
                w[n++] = {types.at(matrix), matrix, out.second, out.first + static_cast<size_t>(m0) * out.second};
            g4::launch_block_rows(s, w, n, x + static_cast<size_t>(m0) * (K / 32), std::min(g4::kBlockRows, M - m0), K);
        }
    }
    void glu(hipStream_t s, const LayerWeights & l, const g4::block_q8_1 * x, g4::block_q8_1 * out, int32_t M, int32_t N, int32_t K) const {
        g4::launch_block_glu(s, types.at(l.ffn_gate), l.ffn_gate, types.at(l.ffn_up), l.ffn_up, x, out, M, N, K, true);
    }
};

// DFlash-2 drafter weights (MOFU_MUSE_DRAFT=<dflash GGUF>): resident on the drafter rank (TP2: rank 1 = the large
// GPU; single: rank 0). It borrows Muse's token_embd (host rows) and the rank-sharded output.weight (no extra VRAM);
// the selector's predecessor / successor tables (2 x 103 MiB BF16) stay in host RAM for the host-side walk.
struct DflLayer {
    const float * attn_conv_base = nullptr;   // F32 [2 sides][2 taps][dim]
    const uint16_t * attn_conv_proj = nullptr; // BF16 [conv_proj_rows][dim]
    const float * attn_norm = nullptr, * q_norm = nullptr, * k_norm = nullptr;
    const void * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr; // Q4_K, or DflModel::types
    const float * ffn_conv_base = nullptr;
    const uint16_t * ffn_conv_proj = nullptr;
    const float * ffn_norm = nullptr;
    const void * gate = nullptr, * up = nullptr, * down = nullptr;           // Q4_K, or DflModel::types
};

struct DflModel {
    dfl::DflashConfig cfg;
    std::string path;
    int rank = 0;            // Muse rank whose device holds the drafter
    int device = -1;
    DevBuf arena;
    size_t gpu_bytes = 0;    // arena bytes
    const void * fc = nullptr;            // Q4_K, or DflModel::types [dim][n_taps * dim]
    const float * enc_norm = nullptr;     // F32 [dim] (hidden_norm after fc)
    const float * out_norm = nullptr;     // F32 [dim] (the drafter's final norm)
    const uint16_t * sel_hidden = nullptr; // BF16 [rank][dim]
    std::vector<DflLayer> layers;
    std::vector<uint16_t> sel_pred, sel_succ; // host BF16 [vocab][rank]
    std::vector<int> tap_slot;                // per Muse layer: tap index its output feeds, -1 none
    std::unordered_map<const void *, g4::GGMLType> types; // Of the matrices.
    bool blocks = false; // Some matrices are not Q4_K (Q6_K in a Q4_K_M file, for one): the shared block kernels run them.
    g4::GGMLType type(const void * w) const { return types.at(w); }
};

// The drafter's products over activation blocks or FP16 rows, for matrices of any format the shared block kernels read.
// Y [M][N] = X [M][K] * W^T. Q4_K keeps the drafter's own kernels.
static bool dfl_gemv(hipStream_t s, const DflModel & dm, const void * W, const g4::block_q8_1 * X, float * Y, int32_t M, int32_t N, int32_t K) {
    const auto type = dm.type(W);
    if (type == g4::GGMLType::Q4_K) return launch_dfl_gemv_q4k(s, W, X, Y, M, N, K);
    for (int32_t m0 = 0; m0 < M; m0 += g4::kBlockRows) {
        const g4::BlockMatrix w{type, W, N, Y + static_cast<size_t>(m0) * N};
        g4::launch_block_rows(s, &w, 1, X + static_cast<size_t>(m0) * (K / 32), std::min(g4::kBlockRows, M - m0), K);
    }
    return true;
}
static bool dfl_gemm(hipStream_t s, const DflModel & dm, const void * W, const uint16_t * X, float * Y, int32_t M, int32_t N, int32_t K) {
    return g4::launch_gemm_wmma_f16x_fast(s, dm.type(W), W, X, Y, M, N, K);
}
// out [M][N / 32] = SiLU(gate) * up as activation blocks.
static void dfl_gate_up(hipStream_t s, const DflModel & dm, const void * gate, const void * up, const g4::block_q8_1 * X,
                        g4::block_q8_1 * out, int32_t N, int32_t K, int32_t M) {
    const auto a = dm.type(gate), b = dm.type(up);
    if (a == g4::GGMLType::Q4_K && b == g4::GGMLType::Q4_K) return launch_gemv_gate_up_swiglu_q8_1_q4k(s, gate, up, X, out, N, K, M);
    for (int32_t m0 = 0; m0 < M; m0 += g4::kBlockRows)
        g4::launch_block_glu(s, a, gate, b, up, X + static_cast<size_t>(m0) * (K / 32), out + static_cast<size_t>(m0) * (N / 32),
                             std::min(g4::kBlockRows, M - m0), N, K, true);
}

struct ModelState {
    rdna4::MuseGlimmerOptions opts;
    MuseConfig cfg;
    MuseTPPlan tp;
    int devs[2] = {-1, -1};
    bool kv_q8 = true; // MOFU_MUSE_KV_Q8: Q8_0 KV cache on every layer (0 = FP16)
    std::vector<uint8_t> host_tok_embd; // CPU-resident [n_vocab, dim] (saves 722 MiB VRAM/GPU!)
    size_t embd_row_bytes = 0;
    g4::GGMLType embd_type = g4::GGMLType::Q4_K;
    bool blocks = false; // Not all matrices are Q4_K: the shared block kernels do the products.
    // Q4_K files: prefill chunks above 16 rows in FP8 E4M3. MOFU_MUSE_FP8=0, --reproducible or the autotuner keep FP16.
    bool prefill_fp8 = true;
    // Files of other formats (blocks): bit t set, the prefill chunks above 16 rows multiply the matrices of GGML type t on the
    // FP8 tiles (g4::launch_block_tiles_fp8) instead of FP16. None unless --autotune promotes a format or MOFU_MUSE_FP8=1 asks.
    uint64_t blocks_fp8 = 0;
    bool block_fp8(g4::GGMLType t) const { return unsigned(t) < 64 && (blocks_fp8 >> unsigned(t) & 1u); }
    RankWeights ranks[2];
    std::unique_ptr<DflModel> dfl; // MOFU_MUSE_DRAFT; null = plain Muse (no drafter work anywhere)
    std::mutex session_mutex;
};

static size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

// Read a row-sliced tensor (rows [row_start, row_start + row_count), each row has ne0 elements)
static void upload_rows(
    const g4::GGUFFile & gguf, const g4::GGUFTensorInfo & info,
    int64_t row_start, int64_t row_count,
    void * dst_dev, std::vector<uint8_t> & staging, int dev) {
    const size_t row_bytes = g4::ggml_row_bytes(info.type, info.ne[0]);
    const size_t slice_bytes = static_cast<size_t>(row_count) * row_bytes;
    staging.resize(slice_bytes);
    require(gguf.read_tensor_slice(info, static_cast<size_t>(row_start) * row_bytes, staging.data(), slice_bytes),
            "failed reading tensor slice: " + info.name);
    hip_require(hipSetDevice(dev), "set device");
    hip_require(hipMemcpy(dst_dev, staging.data(), slice_bytes, hipMemcpyHostToDevice), "upload tensor slice");
}

// Read a column-sliced tensor (for each of ne1 rows, read K columns [col_start, col_start + col_count))
// col_start and col_count must be multiples of 256 (a superblock).
static void upload_cols(
    const g4::GGUFFile & gguf, const g4::GGUFTensorInfo & info,
    int64_t col_start, int64_t col_count,
    void * dst_dev, std::vector<uint8_t> & full_buf, std::vector<uint8_t> & pack_buf, int dev) {
    require((col_start % 256) == 0 && (col_count % 256) == 0, "column shard must be multiple of 256");
    const size_t full_row = g4::ggml_row_bytes(info.type, info.ne[0]);
    const size_t col_off = g4::ggml_row_bytes(info.type, col_start);
    const size_t col_len = g4::ggml_row_bytes(info.type, col_count);
    const size_t nrows = static_cast<size_t>(info.ne[1]);
    full_buf.resize(info.nbytes);
    require(gguf.read_tensor(info, full_buf.data()), "failed reading tensor: " + info.name);
    pack_buf.resize(nrows * col_len);
    for (size_t r = 0; r < nrows; ++r) {
        std::memcpy(pack_buf.data() + r * col_len, full_buf.data() + r * full_row + col_off, col_len);
    }
    hip_require(hipSetDevice(dev), "set device");
    hip_require(hipMemcpy(dst_dev, pack_buf.data(), pack_buf.size(), hipMemcpyHostToDevice), "upload column shard");
}

static void upload_full(
    const g4::GGUFFile & gguf, const g4::GGUFTensorInfo & info,
    void * dst_dev, std::vector<uint8_t> & staging, int dev) {
    staging.resize(info.nbytes);
    require(gguf.read_tensor(info, staging.data()), "failed reading tensor: " + info.name);
    hip_require(hipSetDevice(dev), "set device");
    hip_require(hipMemcpy(dst_dev, staging.data(), info.nbytes, hipMemcpyHostToDevice), "upload tensor");
}

static size_t rank_weight_bytes(const g4::GGUFFile & gguf, const MuseConfig & cfg, const MuseRankShard & sh) {
    auto matrix = [&gguf](const std::string & name, int64_t cols, int64_t rows) {
        const auto * t = gguf.find_tensor(name);
        require(t != nullptr, "missing tensor " + name);
        return align256(static_cast<size_t>(rows) * g4::ggml_row_bytes(t->type, cols));
    };
    auto f32 = [](int64_t n) { return align256(static_cast<size_t>(n) * sizeof(float)); };

    size_t total = 0;
    total += f32(cfg.n_embd);                // output_norm
    total += matrix("output.weight", cfg.n_embd, sh.vocab_count); // sharded

    const int64_t q_dim = static_cast<int64_t>(sh.q_head_count) * cfg.head_dim;
    const int64_t kv_dim = static_cast<int64_t>(cfg.n_head_kv) * cfg.head_dim;
    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        total += f32(cfg.n_embd) * 4;     // attn_norm, attn_post_norm, ffn_norm, ffn_post_norm
        total += f32(cfg.head_dim) * 2;   // attn_q_norm, attn_k_norm
        const std::string p = "blk." + std::to_string(il) + ".";
        total += matrix(p + "attn_q.weight", cfg.n_embd, q_dim);
        total += matrix(p + "attn_k.weight", cfg.n_embd, kv_dim);
        total += matrix(p + "attn_v.weight", cfg.n_embd, kv_dim);
        total += matrix(p + "attn_gate.weight", cfg.n_embd, q_dim);
        total += matrix(p + "attn_output.weight", q_dim, cfg.n_embd);
        total += matrix(p + "ffn_gate.weight", cfg.n_embd, sh.ff_count);
        total += matrix(p + "ffn_up.weight", cfg.n_embd, sh.ff_count);
        total += matrix(p + "ffn_down.weight", sh.ff_count, cfg.n_embd);
    }
    return total;
}

static Bytes available_vram_for_device(int ordinal, Bytes reserve) {
    const auto hw = rdna4::hardware();
    for (const auto & g : hw.gpus) {
        if (g.hip_ordinal == ordinal) return rdna4::planned_budget(g, reserve);
    }
    size_t free_b = 0, total_b = 0;
    if (hipSetDevice(ordinal) == hipSuccess && hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
        return free_b > reserve ? Bytes(free_b) - reserve : Bytes(0);
    }
    return 0;
}

// One K (or V) cache of layer il: n_head_kv * kv_cap rows of head_dim values.
static size_t layer_cache_bytes(const MuseConfig & cfg, int32_t il, uint32_t ctx, uint32_t chunk, bool q8) {
    const size_t cells = static_cast<size_t>(cfg.kv_cap(il, static_cast<int32_t>(ctx), static_cast<int32_t>(chunk))) * cfg.n_head_kv;
    return rdna4::kvq8::cache_bytes(q8, cells, static_cast<size_t>(cfg.head_dim));
}

static Bytes kv_bytes_for_context(const MuseConfig & cfg, uint32_t ctx, uint32_t chunk, bool q8) {
    Bytes total = 0;
    for (int32_t il = 0; il < cfg.n_layers; ++il) total += 2u * static_cast<Bytes>(layer_cache_bytes(cfg, il, ctx, chunk, q8));
    return total;
}

// Env flag helper: unset -> default, "0" -> false, anything else -> true.
static bool env_flag(const char * name, bool def) {
    const char * e = std::getenv(name);
    if (!e || !*e) return def;
    return std::atoi(e) != 0;
}

// MOFU_MUSE_FUSED_FFN=1 (default): prefill ffn_gate + ffn_up + SwiGLU in one WMMA kernel writing FP16
// directly (no FP32 [M, ff] gate/up scratch). Halves per-token prefill scratch, so single-GPU prefill
// batches can grow from 256 to 512 inside the same VRAM budget.
static bool muse_fused_ffn() {
    static const bool v = env_flag("MOFU_MUSE_FUSED_FFN", true);
    return v;
}

static int32_t env_int(const char * name, int32_t def) {
    const char * e = std::getenv(name);
    if (!e || !*e) return def;
    return static_cast<int32_t>(std::atoi(e));
}

static uint32_t single_gpu_batch_cap() { return muse_fused_ffn() ? 512u : 256u; }

static constexpr int32_t kMuseFp8MinRows = 16; // Prefill chunks of up to this many rows keep the FP16 WMMA path.
static constexpr int32_t kMuseGluRows = 128;   // Rows of gate and up at a time without the fused kernels.
// The FP8 prefill kernels take this file and split: Q4_K matrices only, even q-head shards, whole superblocks.
static bool fp8_shapes(const ModelState & st) {
    if (st.blocks) return false;
    const auto & cfg = st.cfg;
    for (int r = 0; r < st.tp.n_ranks; ++r) {
        const auto & sh = st.tp.rank[r];
        if ((sh.q_head_start % 2) || (sh.q_head_count % 2) || (cfg.n_head / cfg.n_head_kv) % 2 || (sh.ff_count % 256) || (cfg.n_embd % 256))
            return false;
    }
    return true;
}
static Bytes scratch_per_batch_token() { return muse_fused_ffn() ? Bytes(160) * 1024u : Bytes(320) * 1024u; }

// ---- DFlash-2 drafter loading ----

static dfl::MetaSource gguf_meta(const g4::GGUFFile & f) {
    dfl::MetaSource m;
    m.i64 = [&f](const std::string & k) -> std::optional<int64_t> {
        const auto * v = f.get_kv(k);
        if (!v) return std::nullopt;
        if (const auto * p = std::get_if<int64_t>(&v->data)) return *p;
        if (const auto * p = std::get_if<uint64_t>(&v->data)) return static_cast<int64_t>(*p);
        return std::nullopt;
    };
    m.f64 = [&f](const std::string & k) -> std::optional<double> {
        const auto * v = f.get_kv(k);
        if (!v) return std::nullopt;
        if (const auto * p = std::get_if<double>(&v->data)) return *p;
        if (const auto * p = std::get_if<int64_t>(&v->data)) return static_cast<double>(*p);
        if (const auto * p = std::get_if<uint64_t>(&v->data)) return static_cast<double>(*p);
        return std::nullopt;
    };
    m.boolean = [&f](const std::string & k) -> std::optional<bool> {
        const auto * v = f.get_kv(k);
        if (!v) return std::nullopt;
        if (const auto * p = std::get_if<bool>(&v->data)) return *p;
        if (const auto * p = std::get_if<uint64_t>(&v->data)) return *p != 0;
        return std::nullopt;
    };
    m.i64_arr = [&f](const std::string & k) {
        std::vector<int64_t> out;
        const auto * v = f.get_kv(k);
        if (!v) return out;
        if (const auto * p = std::get_if<std::vector<int64_t>>(&v->data)) out = *p;
        else if (const auto * q = std::get_if<std::vector<uint64_t>>(&v->data)) for (const auto x : *q) out.push_back(static_cast<int64_t>(x));
        else if (const auto * b = std::get_if<std::vector<bool>>(&v->data)) for (const bool x : *b) out.push_back(x ? 1 : 0);
        return out;
    };
    m.str = [&f](const std::string & k) { return f.get_str(k); };
    return m;
}

// One drafter tensor: name, expected type and dims (ne0, ne1, ne2; 0 = unchecked), and whether it lives on the GPU.
struct DflTensorSpec {
    std::string name;
    g4::GGMLType type;
    int64_t ne0, ne1, ne2;
    bool gpu;
};

static std::vector<DflTensorSpec> dfl_tensor_specs(const dfl::DflashConfig & c, int64_t n_vocab) {
    using T = g4::GGMLType;
    const int64_t H = c.n_embd;
    std::vector<DflTensorSpec> v = {
        {"fc.weight", T::Q4_K, c.fc_in(), H, 1, true},
        {"enc.output_norm.weight", T::F32, H, 1, 1, true},
        {"output_norm.weight", T::F32, H, 1, 1, true},
        {"selector_hidden.weight", T::BF16, H, c.selector_rank, 1, true},
        {"selector_predecessor.weight", T::BF16, c.selector_rank, n_vocab, 1, false},
        {"selector_successor.weight", T::BF16, c.selector_rank, n_vocab, 1, false},
    };
    for (int i = 0; i < c.n_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        v.push_back({p + "attn_conv_base", T::F32, H, c.conv_kernel, 2, true});
        v.push_back({p + "attn_conv_proj.weight", T::BF16, H, c.conv_proj_rows(), 1, true});
        v.push_back({p + "attn_norm.weight", T::F32, H, 1, 1, true});
        v.push_back({p + "attn_q_norm.weight", T::F32, c.head_dim, 1, 1, true});
        v.push_back({p + "attn_k_norm.weight", T::F32, c.head_dim, 1, 1, true});
        v.push_back({p + "attn_q.weight", T::Q4_K, H, c.q_dim(), 1, true});
        v.push_back({p + "attn_k.weight", T::Q4_K, H, c.kv_dim(), 1, true});
        v.push_back({p + "attn_v.weight", T::Q4_K, H, c.kv_dim(), 1, true});
        v.push_back({p + "attn_output.weight", T::Q4_K, c.q_dim(), H, 1, true});
        v.push_back({p + "ffn_conv_base", T::F32, H, c.conv_kernel, 2, true});
        v.push_back({p + "ffn_conv_proj.weight", T::BF16, H, c.conv_proj_rows(), 1, true});
        v.push_back({p + "ffn_norm.weight", T::F32, H, 1, 1, true});
        v.push_back({p + "ffn_gate.weight", T::Q4_K, H, c.n_ff, 1, true});
        v.push_back({p + "ffn_up.weight", T::Q4_K, H, c.n_ff, 1, true});
        v.push_back({p + "ffn_down.weight", T::Q4_K, c.n_ff, H, 1, true});
    }
    return v;
}

// Opens the drafter GGUF, parses and validates its config against the target and checks every tensor's type and
// shape. Returns the model description (no GPU work yet) and the GPU arena size in out_bytes.
static std::unique_ptr<DflModel> dfl_open(const std::string & path, const MuseConfig & cfg, g4::GGUFFile & gguf, size_t & out_bytes) {
    std::string err;
    require(gguf.open(path, err), "DFlash-2 drafter: " + err);
    auto m = std::make_unique<DflModel>();
    m->path = path;
    try {
        m->cfg = dfl::DflashConfig::parse(gguf_meta(gguf));
        m->cfg.validate(dfl::TargetShape{cfg.n_layers, cfg.n_embd, cfg.n_vocab});
    } catch (const std::invalid_argument & e) {
        throw std::runtime_error(std::string("Muse-Glimmer: ") + e.what() + " (" + path + ")");
    }
    size_t bytes = 0;
    for (const auto & sp : dfl_tensor_specs(m->cfg, cfg.n_vocab)) {
        const auto * t = gguf.find_tensor(sp.name);
        require(t != nullptr, "DFlash-2 drafter: missing tensor " + sp.name);
        // Quantized matrices may come in any format the shared block kernels read (Q4_K_M files carry Q6_K ones).
        const bool other = sp.type == g4::GGMLType::Q4_K && t->type != sp.type && g4::reads_blocks(t->type, static_cast<int32_t>(t->ne[0]));
        require(t->type == sp.type || other, "DFlash-2 drafter: tensor " + sp.name + " is " + g4::ggml_type_name(t->type) +
                                                 ", expected " + g4::ggml_type_name(sp.type) + " or another format with a kernel");
        require(t->ne[0] == sp.ne0 && t->ne[1] == sp.ne1 && t->ne[2] == sp.ne2,
                "DFlash-2 drafter: tensor " + sp.name + " has shape (" + std::to_string(t->ne[0]) + ", " +
                    std::to_string(t->ne[1]) + ", " + std::to_string(t->ne[2]) + "), expected (" + std::to_string(sp.ne0) +
                    ", " + std::to_string(sp.ne1) + ", " + std::to_string(sp.ne2) + ")");
        if (sp.gpu) bytes += align256(t->nbytes);
    }
    m->tap_slot = m->cfg.tap_slots(cfg.n_layers);
    out_bytes = bytes;
    m->gpu_bytes = bytes;
    return m;
}

// Per-session drafter VRAM on the drafter rank (taps of a full prefill chunk, context scratch, ring, block scratch,
// the head's logits) and on the other TP2 rank (its head shard's logits): estimates for the load-time budget check.
static Bytes dfl_session_bytes(const dfl::DflashConfig & c, uint32_t tap_rows, int32_t vocab_rows) {
    const Bytes H = static_cast<Bytes>(c.n_embd), fc_in = static_cast<Bytes>(c.fc_in()), R = tap_rows;
    Bytes b = 0;
    b += R * fc_in * 4;                        // taps (FP32)
    b += R * fc_in * 2 + R * H * 6;            // FP16 taps, fc out FP32 + FP16 (WMMA context path)
    b += R * static_cast<Bytes>(c.kv_dim()) * 8; // context K / V FP32
    b += static_cast<Bytes>(c.n_layers) * 2 * c.n_head_kv * dfl::kRingSlots * 128 * 2; // FP16 ring
    b += static_cast<Bytes>(dfl::kMaxBlock) * (H * 24 + static_cast<Bytes>(c.n_ff) * 2 + static_cast<Bytes>(vocab_rows) * 4);
    return b + 16 * MiB;
}

// Decode step blob layout (device + pinned host mirror, ONE H2D per rank per token):
//   [0, kStepHdr)              rdna4::runtime::StepArgs (position, AllReduce signal-token base, ...)
//   [kStepHdr, kStepHdr+row_b) Q4_K token embedding row staged from host_tok_embd
static constexpr size_t kStepHdr = 256;
static_assert(sizeof(rdna4::runtime::StepArgs) <= kStepHdr, "StepArgs must fit the step header");

struct RankSession {
    int dev = 0;
    hipStream_t stream = nullptr;
    rdna4::runtime::StreamDone done;   // of stream
    // Pipelined TP2 prefill: the AllReduce of one part of the batch runs here while `stream` computes the next part.
    static constexpr int kPipeParts = 4;
    hipStream_t ar_stream = nullptr;
    hipEvent_t ev_ready[kPipeParts] = {};   // partial sums of a part are complete (stream)
    hipEvent_t ev_reduced[kPipeParts] = {}; // its AllReduce is complete (ar_stream)
    DevBuf kv_arena;
    std::vector<void *> k_cache; // per layer, FP16 or Q8_0 (ModelState::kv_q8)
    std::vector<void *> v_cache;

    // Scratch buffers
    DevBuf x_buf;        // FP32 [max_batch, dim]
    DevBuf proj_buf;     // FP32 [max_batch, dim]
    DevBuf x_q8_buf;     // block_q8_1 [max_batch, dim/32]
    DevBuf x_f16_buf;    // FP16 [max_batch, dim]
    DevBuf q_buf;        // FP32 [max_batch, q_dim]
    DevBuf k_buf;        // FP32 [max_batch, kv_dim]
    DevBuf v_buf;        // FP32 [max_batch, kv_dim]
    DevBuf gate_buf;     // FP32 [max_batch, q_dim]
    DevBuf dec_qkvg_buf; // FP32 [q_dim | kv_dim | kv_dim | q_dim] (decode 4-way fused GEMV output)
    DevBuf o_q8_buf;     // block_q8_1 [kMaxDecodeRows, q_dim/32]
    DevBuf o_f16_buf;    // FP16 [max_batch, q_dim]
    DevBuf ffn_g_buf;    // FP32 [max_batch, ff_count] (only when MOFU_MUSE_FUSED_FFN=0)
    DevBuf ffn_u_buf;    // FP32 [max_batch, ff_count] (only when MOFU_MUSE_FUSED_FFN=0)
    DevBuf ffn_q8_buf;   // block_q8_1 [kMaxDecodeRows, ff_count/32]
    DevBuf ffn_f16_buf;  // FP16 [max_batch, ff_count]
    // MOFU_MUSE_FP8 (prefill chunks above kFp8MinRows rows; the FP16 buffers above then hold kFp8MinRows rows)
    DevBuf x8_buf;       // Fp8Tile256 [max_batch, dim] (attention / FFN inputs, absolute chunk rows)
    DevBuf o8_buf;       // Fp8Tile256 [max_batch, q_dim] (gated attention output, rows of the current part)
    DevBuf h8_buf;       // Fp8Tile64 [max_batch, ff_count] (SiLU(gate) * up, rows of the current part)
    DevBuf blocks8_buf;  // FP8 copy of a product's FP16 rows (ModelState::blocks_fp8 only), block_tiles_fp8_bytes(max_batch, widest K)
    DevBuf logits_buf;   // FP32 [kMaxDecodeRows, vocab_count]
    DevBuf partial_buf;  // FP32 [kMaxDecodeRows][max_splits, q_head_count, 130]
    DevBuf tok_dev;      // int32 [max(max_batch, dfl::kMaxBlock)] (constant 0, 1, 2, ...)
    DevBuf tok_rows_dev; // Q4_K [max_batch, embd_row_bytes] staged from CPU host_tok_embd (prefill)
    DevBuf pos_dev;      // int32 [max_batch] (prefill)
    DevBuf step_dev;     // decode step blob (StepArgs + token row)
    DevBuf argmax_scratch; // ArgmaxScratch (reused serially by the per-row argmax launches)
    DevBuf dec_out;      // rdna4::runtime::SingleTransferDecodeOut [kMaxDecodeRows]

    // Host-pinned staging
    uint8_t * h_tok_rows = nullptr; // prefill token rows
    uint8_t * h_step = nullptr;     // decode step blob mirror
    int32_t * h_pos = nullptr;      // prefill / verify positions (pinned: async H2D never stages pageable memory)
    rdna4::runtime::SingleTransferDecodeOut * h_out = nullptr; // [kMaxDecodeRows]
    float * h_logits = nullptr;     // [1, vocab_count], with DFlash-2 [rows_cap, vocab_count] (sampled tokens)

    // Per-rank HIP Graph cache for decode (keyed by split bucket); capture disabled after a failure.
    rdna4::runtime::HipGraphCache<8> graphs;
    bool graph_failed = false;

    ~RankSession() { release(); }

    rdna4::runtime::StepArgs * step_args_dev() const { return static_cast<rdna4::runtime::StepArgs *>(step_dev.ptr); }
    rdna4::runtime::StepArgs * step_args_host() const { return reinterpret_cast<rdna4::runtime::StepArgs *>(h_step); }
    const void * step_tok_row_dev() const { return static_cast<const uint8_t *>(step_dev.ptr) + kStepHdr; }

    void release() {
        graphs.reset();
        if (h_tok_rows) { (void)hipHostFree(h_tok_rows); h_tok_rows = nullptr; }
        if (h_step) { (void)hipHostFree(h_step); h_step = nullptr; }
        if (h_pos) { (void)hipHostFree(h_pos); h_pos = nullptr; }
        if (h_out) { (void)hipHostFree(h_out); h_out = nullptr; }
        if (h_logits) { (void)hipHostFree(h_logits); h_logits = nullptr; }
        done.reset();
        if (ar_stream) {
            (void)hipSetDevice(dev);
            (void)hipStreamSynchronize(ar_stream);
            for (int c = 0; c < kPipeParts; ++c) {
                if (ev_ready[c]) { (void)hipEventDestroy(ev_ready[c]); ev_ready[c] = nullptr; }
                if (ev_reduced[c]) { (void)hipEventDestroy(ev_reduced[c]); ev_reduced[c] = nullptr; }
            }
            (void)hipStreamDestroy(ar_stream);
            ar_stream = nullptr;
        }
        if (stream) { (void)hipSetDevice(dev); (void)hipStreamDestroy(stream); stream = nullptr; }
        kv_arena.release();
        x_buf.release(); proj_buf.release(); x_q8_buf.release(); x_f16_buf.release();
        q_buf.release(); k_buf.release(); v_buf.release(); gate_buf.release(); dec_qkvg_buf.release();
        o_q8_buf.release(); o_f16_buf.release();
        ffn_g_buf.release(); ffn_u_buf.release(); ffn_q8_buf.release(); ffn_f16_buf.release();
        x8_buf.release(); o8_buf.release(); h8_buf.release();
        logits_buf.release(); partial_buf.release();
        tok_dev.release(); tok_rows_dev.release(); pos_dev.release(); step_dev.release();
        argmax_scratch.release(); dec_out.release();
    }
};

// Per-session DFlash-2 state: the context ring and scratch on the drafter rank's device, the other TP2 rank's head
// scratch, pinned staging and statistics.
struct DflSession {
    dfl::DflashOptions opt;
    dfl::ContextRing ring{dfl::kRingSlots, 2048};
    int rank = 0, dev = -1;            // drafter rank / device (stream = that rank's RankSession stream)
    int B = dfl::kDefaultBlock;        // block rows
    uint32_t tap_rows = 0;             // rows of the taps buffer (= session max_batch)
    // taps + context update
    DevBuf taps, taps_q8, taps_f16, cx, cx_q8, cx_f16, ck, cv, ring_kv;
    // block
    DevBuf emb_rows, h, xn, o, fn, dyn, xc_q8, ao_q8, ff_q8, q, qn, k, kn, v, fn_q8, gate, logits, top_val, top_id;
    // the other TP2 rank's share of the head
    int dev0 = -1;
    DevBuf fn_q8_0, logits0, top_val0, top_id0;
    // pinned staging
    uint8_t * h_emb = nullptr;
    g4::block_q8_1 * h_fnq8 = nullptr;
    float * h_gate = nullptr;
    float * h_val[2] = {nullptr, nullptr};
    int32_t * h_id[2] = {nullptr, nullptr};
    hipEvent_t ev_fn = nullptr;
    size_t args_off = 0;               // dfl::StepArgs offset inside emb_rows / h_emb (behind the B embedding rows)
    // drafter body (embedding dequant + layers + output norm) as one HIP graph (MOFU_MUSE_DFLASH_GRAPH)
    hipGraphExec_t graph = nullptr, short_graph = nullptr;
    bool graph_failed = false;
    // TP2 head hand-off on the GPU (MOFU_MUSE_DFLASH_HEAD_SPIN): mapped host [flag, err]
    int * hand_host = nullptr;
    int * hand_dev = nullptr;
    int token = 0;
    // MOFU_MUSE_PROFILE: drafter sub-stage events (drafter device: body start / body end / selector end / head end;
    // other rank: head start / head end)
    hipEvent_t pe[4] = {};
    hipEvent_t pe0[2] = {};
    Bytes vram = 0;
    // statistics (MOFU_MUSE_PROFILE prints them)
    uint64_t rounds = 0, spec_rounds = 0, drafted = 0, accepted = 0, plain_steps = 0, cold_drafts = 0, ctx_rows = 0, ctx_calls = 0;
    uint64_t rows_hist[dfl::kVerifyRowsMax + 1] = {}, acc_hist[dfl::kVerifyRowsMax + 1] = {};
    double ms_draft = 0, ms_verify = 0, ms_ctx = 0;
    double ms_body = 0, ms_sel = 0, ms_head = 0, ms_head0 = 0, ms_host = 0;
    uint64_t timed_rounds = 0;

    const int32_t * args_dev() const {
        return reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(emb_rows.ptr) + args_off);
    }

    ~DflSession() {
        auto host_free = [](void * p) { if (p) (void)hipHostFree(p); };
        host_free(h_emb); host_free(h_fnq8); host_free(h_gate); host_free(hand_host);
        for (int r = 0; r < 2; ++r) { host_free(h_val[r]); host_free(h_id[r]); }
        if (dev >= 0) {
            (void)hipSetDevice(dev);
            if (graph) (void)hipGraphExecDestroy(graph);
            if (short_graph) (void)hipGraphExecDestroy(short_graph);
            if (ev_fn) (void)hipEventDestroy(ev_fn);
            for (hipEvent_t e : pe) if (e) (void)hipEventDestroy(e);
        }
        if (dev0 >= 0) {
            (void)hipSetDevice(dev0);
            for (hipEvent_t e : pe0) if (e) (void)hipEventDestroy(e);
        }
    }
    uint16_t * ring_k(int l, const dfl::DflashConfig & c) const {
        return static_cast<uint16_t *>(ring_kv.ptr) + static_cast<size_t>(l * 2 + 0) * c.n_head_kv * dfl::kRingSlots * 128;
    }
    uint16_t * ring_v(int l, const dfl::DflashConfig & c) const {
        return static_cast<uint16_t *>(ring_kv.ptr) + static_cast<size_t>(l * 2 + 1) * c.n_head_kv * dfl::kRingSlots * 128;
    }
};

class MuseSession final : public rdna4::SpeculativeSession {
public:
    MuseSession(std::shared_ptr<ModelState> model, uint32_t context)
        : model_(std::move(model)), context_(context) {
        std::lock_guard lock(model_->session_mutex);
        const auto & cfg = model_->cfg;
        const int n_ranks = model_->tp.n_ranks;
        fused_ffn_ = muse_fused_ffn();
        // MOFU_MUSE_FP8 (default on): prefill chunks of more than kFp8MinRows rows run every GEMM on 2x-rate FP8 E4M3
        // WMMA (block-scaled activations and re-encoded Q4_K weights). Not bitwise identical to the FP16 path
        // (prefill logits cos ~0.9999); =0 keeps the FP16 WMMA prefill. Needs the fused FFN and even q-head shards.
        fp8_ = fused_ffn_ && model_->prefill_fp8 && fp8_shapes(*model_);
        graph_env_ = env_flag("MOFU_MUSE_GRAPH", true);
        // Transport / path switches (all default ON; =0 restores the previous g4 path for A/B):
        //   MOFU_MUSE_AR_FUSED   decode / verify / small-chunk BF16 AllReduce fused with the post-norm
        //   MOFU_MUSE_AR_WIDE    prefill Q8-32 AllReduce with 64 blocks x 544-byte tiles (bitwise = g4 Q8)
        //   MOFU_MUSE_AR_DUPLEX  wide AllReduce with dedicated transmit / receive waves (both PCIe directions at
        //                        once; bitwise = MOFU_MUSE_AR_DUPLEX=0)
        //   MOFU_MUSE_VERIFY_ROWS M=2..4 verify through the decode kernels (weight-sharing GEMV, one head sync)
        //   MOFU_MUSE_WARMUP     one short prefill + verify + decode at session creation (first-launch costs)
        ar_fused_ = env_flag("MOFU_MUSE_AR_FUSED", false);
        ar_wide_ = env_flag("MOFU_MUSE_AR_WIDE", true);
        ar_duplex_ = env_flag("MOFU_MUSE_AR_DUPLEX", false);
        //   MOFU_MUSE_PREFILL_PIPE  prefill in parts of whole 128-row tiles: the AllReduce of a part overlaps the
        //                        computation of the next one (bitwise = MOFU_MUSE_PREFILL_PIPE=0)
        //   MOFU_MUSE_PIPE_PARTS / MOFU_MUSE_PIPE_AR_BLOCKS  parts per batch, workgroups of an overlapped AllReduce
        prefill_pipe_ = n_ranks == 2 && env_flag("MOFU_MUSE_PREFILL_PIPE", true);
        pipe_parts_ = std::clamp(env_int("MOFU_MUSE_PIPE_PARTS", 2), 2, RankSession::kPipeParts);
        pipe_ar_blocks_ = std::clamp(env_int("MOFU_MUSE_PIPE_AR_BLOCKS", 3), 1, kArQ8MaxBlocks);
        verify_rows_ = env_flag("MOFU_MUSE_VERIFY_ROWS", true);
        // MOFU_MUSE_DEC_SPLITS_X=2|4 multiplies the FlashDecode split counts (more blocks on 32/64 CUs for the
        // 2-KV-head grid). Changes the split-merge rounding, so it is opt-in (default 1 = bitwise unchanged).
        split_mul_ = std::clamp(env_int("MOFU_MUSE_DEC_SPLITS_X", 1), 1, 8);
        const prof::Level prof_level = prof::level_from_env();
        // Stage stamps must sit between eager launches, so PROFILE=1 replays decode without HIP graphs.
        use_graph_ = graph_env_ && prof_level != prof::Level::Stages;
        max_batch_ = std::max(1u, std::min(model_->opts.max_batch, context_));
        // Single-16GB: fused FFN prefill scratch is ~160 KiB/token, so 512-token chunks fit the same budget
        // the unfused 256-token chunks needed (14.61 GiB weights + KV + scratch inside 15.4 GiB WDDM).
        if (n_ranks == 1) max_batch_ = std::min(max_batch_, single_gpu_batch_cap());
        // Verify rows of the decode-kernel path: 4 (lookup drafts, unchanged buffers) or 8 with the DFlash-2 drafter.
        rows_cap_ = std::min<uint32_t>(max_batch_, model_->dfl ? static_cast<uint32_t>(dfl::kVerifyRowsMax) : 4u);

        for (int r = 0; r < n_ranks; ++r) {
            auto & rs = rs_[r];
            const auto & sh = model_->tp.rank[r];
            rs.dev = model_->devs[r];
            rs.graphs.set_destroyer(rdna4::runtime::HipGraphExecDestroy{rs.dev});
            hip_require(hipSetDevice(rs.dev), "set device");
            hip_require(hipStreamCreateWithFlags(&rs.stream, hipStreamNonBlocking), "create stream");
            if (prefill_pipe_) {
                int low = 0, high = 0;
                (void)hipDeviceGetStreamPriorityRange(&low, &high);
                hip_require(hipStreamCreateWithPriority(&rs.ar_stream, hipStreamNonBlocking, high), "create AllReduce stream");
                for (int c = 0; c < RankSession::kPipeParts; ++c) {
                    hip_require(hipEventCreateWithFlags(&rs.ev_ready[c], hipEventDisableTiming), "create pipeline event");
                    hip_require(hipEventCreateWithFlags(&rs.ev_reduced[c], hipEventDisableTiming), "create pipeline event");
                }
            }

            // Allocate KV arena
            const size_t kv_bytes = static_cast<size_t>(kv_bytes_for_context(cfg, context_, max_batch_, model_->kv_q8));
            rs.kv_arena.alloc(rs.dev, kv_bytes);
            hip_require(rdna4::runtime::clear_device(rs.kv_arena.ptr, kv_bytes), "zero KV");
            rs.k_cache.resize(cfg.n_layers);
            rs.v_cache.resize(cfg.n_layers);
            uint8_t * kv_cur = static_cast<uint8_t *>(rs.kv_arena.ptr);
            for (int32_t il = 0; il < cfg.n_layers; ++il) {
                const size_t one = layer_cache_bytes(cfg, il, context_, max_batch_, model_->kv_q8);
                rs.k_cache[il] = kv_cur; kv_cur += one;
                rs.v_cache[il] = kv_cur; kv_cur += one;
            }

            const size_t M = max_batch_;
            const size_t dim = cfg.n_embd;
            const size_t q_dim = static_cast<size_t>(sh.q_head_count) * cfg.head_dim;
            const size_t kv_dim = static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim;
            const size_t ff_dim = static_cast<size_t>(sh.ff_count);
            const size_t row_b = model_->embd_row_bytes;

            rs.x_buf.alloc(rs.dev, M * dim * sizeof(float));
            rs.proj_buf.alloc(rs.dev, M * dim * sizeof(float));
            rs.x_q8_buf.alloc(rs.dev, M * (dim / 32) * sizeof(g4::block_q8_1));
            // With FP8 the FP16 activations only serve chunks of up to kFp8MinRows rows.
            const size_t M16 = fp8_ ? std::min<size_t>(M, kFp8MinRows) : M;
            rs.x_f16_buf.alloc(rs.dev, M16 * dim * sizeof(uint16_t));
            rs.q_buf.alloc(rs.dev, M * q_dim * sizeof(float));
            rs.k_buf.alloc(rs.dev, M * kv_dim * sizeof(float));
            rs.v_buf.alloc(rs.dev, M * kv_dim * sizeof(float));
            rs.gate_buf.alloc(rs.dev, M * q_dim * sizeof(float));
            rs.dec_qkvg_buf.alloc(rs.dev, (2 * q_dim + 2 * kv_dim) * sizeof(float));
            const size_t R = rows_cap_;
            rs.o_q8_buf.alloc(rs.dev, R * (q_dim / 32) * sizeof(g4::block_q8_1));
            rs.o_f16_buf.alloc(rs.dev, M16 * q_dim * sizeof(uint16_t));
            if (!fused_ffn_ || model_->blocks) {
                const size_t rows = fused_ffn_ ? std::min<size_t>(M, kGluRows) : M;
                rs.ffn_g_buf.alloc(rs.dev, rows * ff_dim * sizeof(float));
                rs.ffn_u_buf.alloc(rs.dev, rows * ff_dim * sizeof(float));
            }
            rs.ffn_q8_buf.alloc(rs.dev, R * (ff_dim / 32) * sizeof(g4::block_q8_1));
            rs.ffn_f16_buf.alloc(rs.dev, M16 * ff_dim * sizeof(uint16_t));
            if (model_->blocks && model_->blocks_fp8 && max_batch_ > kFp8MinRows)
                rs.blocks8_buf.alloc(rs.dev, g4::block_tiles_fp8_bytes(static_cast<int32_t>(M), static_cast<int32_t>(std::max({dim, q_dim, ff_dim}))));
            if (fp8_ && max_batch_ > kFp8MinRows) {
                rs.x8_buf.alloc(rs.dev, fp8_tiles256_bytes(M, dim));
                rs.o8_buf.alloc(rs.dev, fp8_tiles256_bytes(M, q_dim));
                rs.h8_buf.alloc(rs.dev, fp8_tiles64_bytes(M, ff_dim));
            }
            rs.logits_buf.alloc(rs.dev, R * static_cast<size_t>(sh.vocab_count) * sizeof(float));
            rs.partial_buf.alloc(rs.dev, R * partial_row_floats(r) * sizeof(float));
            // The drafter embeds its block rows through the same indices: a block can be longer than a small --batch.
            const size_t ids = std::max<size_t>(M, static_cast<size_t>(dfl::kMaxBlock));
            rs.tok_dev.alloc(rs.dev, ids * sizeof(int32_t));
            rs.tok_rows_dev.alloc(rs.dev, M * row_b);
            std::vector<int32_t> iota(ids);
            for (size_t i = 0; i < ids; ++i) iota[i] = static_cast<int32_t>(i);
            hip_require(hipMemcpy(rs.tok_dev.ptr, iota.data(), ids * sizeof(int32_t), hipMemcpyHostToDevice), "init iota");
            rs.pos_dev.alloc(rs.dev, M * sizeof(int32_t));
            rs.step_dev.alloc(rs.dev, kStepHdr + row_b);
            hip_require(rdna4::runtime::clear_device(rs.step_dev.ptr, kStepHdr + row_b), "zero step args");
            rs.argmax_scratch.alloc(rs.dev, R * sizeof(ArgmaxScratch));
            rs.dec_out.alloc(rs.dev, R * sizeof(rdna4::runtime::SingleTransferDecodeOut));

            hip_require(hipHostMalloc(reinterpret_cast<void **>(&rs.h_tok_rows), M * row_b), "host tok rows");
            hip_require(hipHostMalloc(reinterpret_cast<void **>(&rs.h_step), kStepHdr + row_b), "host step blob");
            std::memset(rs.h_step, 0, kStepHdr + row_b);
            hip_require(hipHostMalloc(reinterpret_cast<void **>(&rs.h_pos), M * sizeof(int32_t)), "host positions");
            hip_require(hipHostMalloc(reinterpret_cast<void **>(&rs.h_out), R * sizeof(rdna4::runtime::SingleTransferDecodeOut)),
                        "host decode out");
            for (size_t i = 0; i < R; ++i) rs.h_out[i] = rdna4::runtime::SingleTransferDecodeOut{};
            hip_require(hipHostMalloc(reinterpret_cast<void **>(&rs.h_logits),
                                      (model_->dfl ? R : 1) * static_cast<size_t>(sh.vocab_count) * sizeof(float)), "host logits");
        }

        if (n_ranks == 2) {
            std::string err;
            const size_t max_ar_elems = static_cast<size_t>(max_batch_) * cfg.n_embd;
            require(ar_ring_.init(model_->devs[0], model_->devs[1], max_ar_elems, 30000, err), err);
            init_ar_transports();
            rdna4::runtime::PersistentRankPool::Options po;
            po.ranks = 2;
            const int d0 = model_->devs[0], d1 = model_->devs[1];
            po.on_start = [d0, d1](int r) { (void)hipSetDevice(r == 0 ? d0 : d1); };
            pool_ = std::make_unique<rdna4::runtime::PersistentRankPool>(std::move(po));
        }

        // The drafter's buffers exist before the warmup, so the decode graphs it captures already hold the tap copies.
        if (model_->dfl) init_dflash();

        if (env_flag("MOFU_MUSE_WARMUP", true)) warmup();

        if (prof_level != prof::Level::Off) {
            prof_ = std::make_unique<prof::Profiler>(prof_level, n_ranks, model_->devs);
            std::fprintf(stderr, "[mofu] muse-glimmer: MOFU_MUSE_PROFILE=%d (%s), HIP graph %s\n",
                         static_cast<int>(prof_level),
                         prof_level == prof::Level::Stages ? "per-stage GPU clock stamps" : "wall clock only",
                         use_graph_ ? "ON" : (graph_env_ ? "DISABLED for stage profiling" : "off (MOFU_MUSE_GRAPH=0)"));
        }
    }

    ~MuseSession() override {
        print_profile("final");
        pool_.reset(); // join persistent rank workers before tearing down streams / ring
        prof_.reset(); // frees each rank's stamp buffer on the device that created it
        ar_ring_.release();
        if (ar_sig_host_) { (void)hipHostFree(ar_sig_host_); ar_sig_host_ = nullptr; }
    }

    void reset() override {
        window_policy_ = {};
        images_.clear();
        ledger_.begin_reset();
        if (prof_ && !prof_->empty()) {
            print_profile("reset");
            prof_->clear();
            clear_dflash_stats();
        }
        pos_ = 0;
        for (int r = 0; r < model_->tp.n_ranks; ++r) {
            hip_require(hipSetDevice(rs_[r].dev), "set device");
            hip_require(hipMemsetAsync(rs_[r].kv_arena.ptr, 0, rs_[r].kv_arena.bytes, rs_[r].stream), "zero KV");
            hip_require(hipStreamSynchronize(rs_[r].stream), "sync reset");
        }
        // The drafter ring holds only committed rows: forgetting them is the whole rollback (its slots are rewritten
        // before any later draft reads them).
        if (dfl_) dfl_->ring.reset();
        draft_ms_ = verify_ms_ = 0.0;
        ledger_.finish_reset();
    }

    std::span<const int32_t> committed_tokens() const override { return ledger_.committed(); }
    bool accepts_images() const override { return true; }
    std::span<const rdna4::ImageInput> images() const override { return images_; }
    void set_images(std::span<const rdna4::ImageInput> images) override {
        rdna4::runtime::check_images(images, context_);
        images_.assign(images.begin(), images.end());
    }
    std::size_t rewind_prefix(std::size_t max_keep) override {
        const auto & cfg = model_->cfg;
        const std::size_t swa_win = cfg.n_swa_layers() > 0 ? static_cast<std::size_t>(cfg.swa_window) : 0;
        const std::size_t swa_cap = swa_win ? static_cast<std::size_t>(std::min<int32_t>(static_cast<int32_t>(context_), cfg.swa_window + std::max<int32_t>(static_cast<int32_t>(max_batch_), 8))) : 0;
        if (max_keep > pos_ || !ledger_.can_rewind(max_keep, swa_win, swa_cap)) return 0;
        if (dfl_) {
            if (!dfl_->ring.rewind(static_cast<std::int64_t>(max_keep))) return 0;
        }
        pos_ = static_cast<uint32_t>(max_keep);
        ledger_.truncate(max_keep);
        draft_ms_ = verify_ms_ = 0.0;
        return max_keep;
    }

    void prefill(std::span<const int32_t> ids, std::span<float> last_logits) override {
        require(!ledger_.poisoned(), "reset required after failed Muse step");
        require(!ids.empty(), "empty prefill");
        require(pos_ + ids.size() <= context_, "prefill exceeds context");
        require(last_logits.size() == static_cast<size_t>(model_->cfg.n_vocab), "invalid logits span");
        rdna4::runtime::check_part(images_, pos_, ids.size());
        ledger_.begin_write(ids.size());
        const size_t n = ids.size();
        // DFlash-2: only the prompt rows a draft anchored at the prompt's end (or later) can read need context taps.
        const int64_t tap_from = dfl_ ? dfl::ContextRing::needed_from(static_cast<int64_t>(pos_) + static_cast<int64_t>(n),
                                                                       model_->dfl->cfg.window)
                                      : std::numeric_limits<int64_t>::max();
        size_t off = 0;
        while (off < n) {
            const size_t chunk = std::min(static_cast<size_t>(max_batch_), n - off);
            const bool is_last = (off + chunk == n);
            const int64_t m0 = std::max<int64_t>(0, tap_from - static_cast<int64_t>(pos_));
            const int32_t tap_m0 = (dfl_ && m0 < static_cast<int64_t>(chunk)) ? static_cast<int32_t>(m0) : -1;
            if (chunk == 1) {
                run_decode_step(ids[off], is_last ? last_logits : std::span<float>{});
            } else {
                run_prefill_chunk(ids.subspan(off, chunk), is_last ? last_logits : std::span<float>{}, {}, tap_m0);
            }
            if (tap_m0 >= 0) dfl_context(pos_ + static_cast<uint32_t>(tap_m0), static_cast<int32_t>(chunk) - tap_m0, tap_m0);
            off += chunk;
            pos_ += static_cast<uint32_t>(chunk);
        }
        ledger_.commit(ids);
    }

    void decode(int32_t token, std::span<float> logits) override {
        require(!ledger_.poisoned(), "reset required after failed Muse step");
        require(pos_ < context_, "decode exceeds context");
        require(logits.size() == static_cast<size_t>(model_->cfg.n_vocab), "invalid logits span");
        ledger_.begin_write(1);
        run_decode_step(token, logits);
        if (dfl_) dfl_context(pos_, 1, 0);
        ++pos_;
        ledger_.commit_one(token);
    }

    bool has_greedy_decode() const override { return true; }

    int32_t decode_greedy(int32_t token) override {
        require(!ledger_.poisoned(), "reset required after failed Muse step");
        require(pos_ < context_, "decode exceeds context");
        ledger_.begin_write(1);
        const int32_t best = run_decode_step(token, {});
        if (dfl_) dfl_context(pos_, 1, 0);
        ++pos_;
        ledger_.commit_one(token);
        return best;
    }

    unsigned batch_verify_width() const override { return std::min<unsigned>(4u, max_batch_); }

    unsigned verify_greedy(int32_t token, std::span<const int32_t> draft, int32_t & next) override {
        require(!ledger_.poisoned(), "reset required after failed Muse step");
        const unsigned width = batch_verify_width();
        require(draft.size() < width, "Muse verify width exceeded");
        std::array<int32_t, 4> tokens{token};
        std::copy(draft.begin(), draft.end(), tokens.begin() + 1);
        const unsigned rows = static_cast<unsigned>(draft.size() + 1);
        require(pos_ + rows <= context_, "Muse verify exceeds context");
        ledger_.begin_write(rows);
        std::array<int32_t, 4> preds{};
        run_prefill_chunk(std::span<const int32_t>(tokens).first(rows), {}, std::span<int32_t>(preds).first(rows),
                          dfl_ ? 0 : -1);
        unsigned accepted = 0;
        while (accepted < draft.size() && preds[accepted] == draft[accepted]) ++accepted;
        if (dfl_) dfl_context(pos_, static_cast<int32_t>(accepted + 1), 0);
        pos_ += accepted + 1;
        ledger_.commit(std::span<const int32_t>(tokens).first(accepted + 1));
        next = preds[accepted];
        return accepted;
    }

    // ---- rdna4::SpeculativeSession (DFlash-2 block drafting; MOFU_MUSE_DRAFT) ----
    //
    // One round: draft from the ring (rows < pos_) for the pending `token` at pos_, keep the drafts the window rule
    // allows, verify [token, d_1 .. d_k] through the decode kernels (every row bitwise a decode step at its position),
    // commit the accepted prefix + 1 rows (KV and drafter ring), leave the target's next pick pending. Without the
    // drafter (lookup builds / no MOFU_MUSE_DRAFT) a round is one plain greedy decode step.
    rdna4::SpeculativeBlock decode_greedy(int32_t token, unsigned max_predictions) override {
        return dflash_round(token, max_predictions, nullptr, {});
    }
    rdna4::SpeculativeBlock decode_greedy_fast(int32_t token, unsigned max_predictions) override {
        return decode_greedy(token, max_predictions);
    }
    // The same round with exact rejection sampling. The drafts are picked without looking at the target rows, so each
    // one is a point-mass proposal and the emitted tokens follow target-only sampling.
    bool supports_sampled_decode() const override { return dfl_ != nullptr; }
    rdna4::SpeculativeBlock decode_sampled(int32_t token, unsigned max_predictions, rdna4::Sampler & sampler,
                                           std::span<const int32_t> history) override {
        require(dfl_ != nullptr, "sampled speculative decoding needs the DFlash-2 drafter");
        return dflash_round(token, max_predictions, &sampler, history);
    }
    double last_draft_ms() const override { return draft_ms_; }
    double last_verify_ms() const override { return verify_ms_; }
    Bytes extra_vram_bytes() const override {
        return dfl_ ? static_cast<Bytes>(model_->dfl->gpu_bytes) + dfl_->vram : 0;
    }

private:
    // sampler == nullptr: greedy.
    rdna4::SpeculativeBlock dflash_round(int32_t token, unsigned max_predictions, rdna4::Sampler * sampler,
                                         std::span<const int32_t> history) {
        rdna4::SpeculativeBlock block;
        if (!max_predictions) return block;
        require(pos_ < context_, "decode exceeds context");
        draft_ms_ = verify_ms_ = 0.0;
        if (!dfl_) {
            block.tokens[0] = decode_greedy(token);
            block.produced = 1;
            return block;
        }
        auto & d = *dfl_;
        ++d.rounds;
        const bool adaptive = sampler && adaptive_window_ && d.B == 8;
        const int draft_block = adaptive && !window_policy_.wide() ? 4 : d.B;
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
            else rows = made > 0 ? dfl::choose_rows(std::span<const float>(probs.data(), static_cast<size_t>(made)), made, d.opt.conf) : 1;
        }
        if (sampler) {
            const auto recent = sampler->recent(history);
            penalty_window_.assign(recent.begin(), recent.end());
            row_logits_.resize(static_cast<size_t>(model_->cfg.n_vocab));
        }
        if (rows <= 1) {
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
        run_prefill_chunk(std::span<const int32_t>(ids.data(), static_cast<size_t>(rows)), {},
                          std::span<int32_t>(preds.data(), static_cast<size_t>(rows)), 0, true, sampler != nullptr);
        const std::span<const int32_t> proposed(drafts.data(), static_cast<size_t>(rows - 1));
        dfl::RoundResult rr;
        if (sampler) {
            rr.accepted = rdna4::detail::accept_sampled(*sampler, penalty_window_, proposed,
                                                        [this](unsigned m) { return verify_row_logits(m); }, nullptr, rr.next);
        } else {
            rr = dfl::accept_prefix(proposed, std::span<const int32_t>(preds.data(), static_cast<size_t>(rows)));
        }
        const uint32_t pos0 = pos_;
        pos_ += rr.commit_rows();
        dfl_context(pos0, static_cast<int32_t>(rr.commit_rows()), 0);
        ledger_.commit(std::span<const int32_t>(ids.data(), rr.commit_rows()));
        verify_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv).count();
        d.ms_verify += verify_ms_;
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

    // Row m of the last verify that ran with want_logits: the scaled, soft-capped full-vocabulary logits a plain decode
    // returns. On TP2 the ranks' vocabulary shards are joined in row_logits_ (valid until the next call).
    std::span<const float> verify_row_logits(unsigned m) {
        const auto & tp = model_->tp;
        for (int r = 0; r < tp.n_ranks; ++r) {
            const auto & sh = tp.rank[r];
            std::copy_n(rs_[r].h_logits + static_cast<size_t>(m) * sh.vocab_count, sh.vocab_count,
                        row_logits_.data() + sh.vocab_start);
        }
        return row_logits_;
    }

    static constexpr int32_t kMaxSplits = 64;
    static constexpr int32_t kGluRows = kMuseGluRows;

    // launch_embd_rms_norm_q4k for rows of any format.
    void embed(hipStream_t s, const void * rows, const int32_t * tokens, const float * norm, float * x, g4::block_q8_1 * q8, uint16_t * f16,
               int32_t M, Fp8Tile256 * x8 = nullptr) {
        const int32_t dim = model_->cfg.n_embd;
        if (model_->blocks) g4::launch_block_embed(s, model_->embd_type, rows, 0, M, dim, tokens, M, 1.0f, x), rows = nullptr, tokens = nullptr;
        launch_embd_rms_norm_q4k(s, rows, tokens, norm, x, q8, f16, M, dim, model_->cfg.rms_eps, x8, 0);
    }

    size_t partial_row_floats(int r) const {
        return static_cast<size_t>(kMaxSplits) * model_->tp.rank[r].q_head_count * 130;
    }

    // Muse-owned mapped signal array for the wide-Q8 and fused-BF16 transports; data slots, token sequence and
    // timeout words are the g4 ring's (so had_timeout() and slot reuse rules are shared with the g4 kernels).
    void init_ar_transports() {
        const size_t sig_ints = static_cast<size_t>(g4::TP2AllReduceRing::kSlots) * 2 * kArSigPerRank;
        hip_require(hipSetDevice(model_->devs[0]), "set device");
        hip_require(hipHostMalloc(reinterpret_cast<void **>(&ar_sig_host_), sig_ints * sizeof(int), hipHostMallocMapped),
                    "host AllReduce signals");
        std::memset(ar_sig_host_, 0, sig_ints * sizeof(int));
        int * sig_dev = nullptr;
        hip_require(hipHostGetDevicePointer(reinterpret_cast<void **>(&sig_dev), ar_sig_host_, 0), "map AllReduce signals");
        for (int r = 0; r < 2; ++r) {
            ArRing & a = ar_[r];
            a.buf[0] = ar_ring_.dev_buf[0];
            a.buf[1] = ar_ring_.dev_buf[1];
            a.slot_elems = ar_ring_.slot_elems;
            a.sig = sig_dev;
            a.err = ar_ring_.dev_err;
            a.timeout_ticks = ar_ring_.timeout_ticks[r];
            a.rank = r;
        }
    }

    // Prefill AllReduce of proj [M, dim] (M * dim > kArBf16MaxElems -> Q8-32 wire, as in g4).
    void prefill_allreduce(int r, hipStream_t s, int slot, int token, float * data, int64_t n_elems, int max_blocks = kArQ8MaxBlocks) {
        if (ar_wide_ && launch_tp2_allreduce_q8_wide(s, ar_[r], slot, token, data, n_elems, ar_duplex_, max_blocks)) return;
        g4::launch_tp2_allreduce_fast(s, ar_ring_, r, slot, token, data, n_elems);
    }

    bool use_fused_ar(int32_t M) const {
        return ar_fused_ && model_->tp.n_ranks == 2 && M <= kArFusedMaxRows &&
               static_cast<int64_t>(M) * model_->cfg.n_embd <= kArBf16MaxElems &&
               (model_->cfg.n_embd % 256) == 0 && model_->cfg.n_embd <= 8192;
    }

    // Prime every kernel / graph the session will use (first launches of a HIP code object, WMMA templates,
    // AllReduce transports and the first decode-graph capture cost 0.2-0.3 s on Windows; that showed up as
    // "host enqueue" of the first prefill chunk). Runs before the profiler exists; KV and position are reset.
    void warmup() {
        const auto & cfg = model_->cfg;
        const uint32_t pre = std::min<uint32_t>(std::min<uint32_t>(max_batch_, 16u), context_ > 8 ? context_ - 8 : 0u);
        if (pre < 2) return;
        try {
            std::vector<float> logits(static_cast<size_t>(cfg.n_vocab));
            std::vector<int32_t> ids(pre);
            for (uint32_t i = 0; i < pre; ++i) ids[i] = static_cast<int32_t>(i + 1) % cfg.n_vocab;
            prefill(ids, logits);
            // MOFU_MUSE_FP8: one chunk just above kFp8MinRows rows (first launches of the FP8 prefill kernels).
            const uint32_t pre8 = fp8_ ? std::min<uint32_t>(max_batch_, kFp8MinRows + 1) : 0u;
            if (pre8 > static_cast<uint32_t>(kFp8MinRows) && pre + pre8 + 8 <= context_) {
                std::vector<int32_t> ids8(pre8);
                for (uint32_t i = 0; i < pre8; ++i) ids8[i] = static_cast<int32_t>(i + 2) % cfg.n_vocab;
                prefill(ids8, logits);
            }
            if (batch_verify_width() >= 2) {
                int32_t next = 0;
                const int32_t draft[1] = {ids[0]};
                (void)verify_greedy(ids[1], std::span<const int32_t>(draft, 1), next);
            }
            (void)decode_greedy(ids[0]);
            // DFlash-2: one draft + 8-row verify round (first launches of the drafter kernels and the M=5..8 paths).
            if (dfl_) (void)decode_greedy(ids[1], static_cast<unsigned>(rows_cap_));
        } catch (const std::exception & e) {
            std::fprintf(stderr, "[mofu] muse-glimmer: warmup skipped (%s)\n", e.what());
        }
        reset();
        clear_dflash_stats();
    }

    void clear_dflash_stats() {
        if (!dfl_) return;
        auto & d = *dfl_;
        d.rounds = d.spec_rounds = d.drafted = d.accepted = d.plain_steps = d.cold_drafts = d.ctx_rows = d.ctx_calls = 0;
        std::fill(std::begin(d.rows_hist), std::end(d.rows_hist), 0);
        std::fill(std::begin(d.acc_hist), std::end(d.acc_hist), 0);
        d.ms_draft = d.ms_verify = d.ms_ctx = 0.0;
        d.ms_body = d.ms_sel = d.ms_head = d.ms_head0 = d.ms_host = 0.0;
        d.timed_rounds = 0;
    }

    // ---- MOFU_MUSE_PROFILE hooks (prof_ == nullptr when off: one pointer test per call site) ----
    prof::RankTimeline * timeline(int r) const { return prof_ ? prof_->timeline(r) : nullptr; }

    void print_profile(const char * tag) const {
        if (!prof_ || prof_->empty()) return;
        const auto & tp = model_->tp;
        prof::ProfileInfo info;
        info.tp2 = tp.n_ranks == 2;
        info.ratio_small = model_->opts.ratio_small;
        for (int r = 0; r < tp.n_ranks; ++r) {
            info.q_heads[r] = tp.rank[r].q_head_count;
            info.ff[r] = tp.rank[r].ff_count;
            info.vocab[r] = tp.rank[r].vocab_count;
            info.dev[r] = model_->devs[r];
        }
        info.fused_ffn = fused_ffn_;
        info.fp8 = fp8_;
        info.ar = std::string(ar_fused_ ? "fused-bf16" : "g4-bf16") + "+" + (ar_wide_ ? (ar_duplex_ ? "wide-q8-duplex" : "wide-q8") : "g4-q8") +
                  (dfl_ ? " dflash2" : "") +
                  (verify_rows_ ? " verify=rows" : " verify=wmma") +
                  (split_mul_ > 1 ? " dec_splits_x" + std::to_string(split_mul_) : std::string());
        bool failed = false;
        for (int r = 0; r < tp.n_ranks; ++r) failed = failed || rs_[r].graph_failed;
        info.graph = use_graph_ ? (failed ? "on (capture failed -> eager)" : "on")
                   : graph_env_ ? "off (disabled for PROFILE=1 stage stamps)" : "off (MOFU_MUSE_GRAPH=0)";
        prof_->print(stderr, tag, info);
        print_dflash();
    }

    void print_dflash() const {
        if (!dfl_ || !dfl_->rounds) return;
        const auto & d = *dfl_;
        const double sr = d.spec_rounds ? static_cast<double>(d.spec_rounds) : 1.0;
        std::fprintf(stderr, "[mofu]   dflash2: block=%d conf=%.2f selector=%d rounds=%llu spec=%llu plain=%llu cold=%llu "
                             "drafted=%llu accepted=%llu (%.1f%%, %.2f tok/round) draft=%.3f verify+ctx=%.3f ms/round "
                             "ctx rows=%llu (%.3f ms total)\n",
                     d.B, d.opt.conf, d.opt.selector ? 1 : 0, static_cast<unsigned long long>(d.rounds),
                     static_cast<unsigned long long>(d.spec_rounds), static_cast<unsigned long long>(d.plain_steps),
                     static_cast<unsigned long long>(d.cold_drafts), static_cast<unsigned long long>(d.drafted),
                     static_cast<unsigned long long>(d.accepted),
                     d.drafted ? 100.0 * static_cast<double>(d.accepted) / static_cast<double>(d.drafted) : 0.0,
                     1.0 + static_cast<double>(d.accepted) / sr, d.ms_draft / static_cast<double>(d.rounds), d.ms_verify / sr,
                     static_cast<unsigned long long>(d.ctx_rows), d.ms_ctx);
        if (d.timed_rounds) {
            const double tr = static_cast<double>(d.timed_rounds);
            std::fprintf(stderr, "[mofu]     draft stages (GPU events, ms/round): body=%.3f selector+d2h=%.3f head=%.3f head_r%d=%.3f "
                                 "host merge+walk=%.3f (graph=%s, head hand-off=%s)\n",
                         d.ms_body / tr, d.ms_sel / tr, d.ms_head / tr, 1 - d.rank, d.ms_head0 / tr, d.ms_host / tr,
                         d.graph ? "on" : (d.graph_failed ? "capture failed" : "off"),
                         model_->tp.n_ranks == 2 ? (d.hand_dev ? "gpu-spin" : "host-event") : "n/a");
        }
        std::fprintf(stderr, "[mofu]     verify rows:");
        for (int i = 1; i <= dfl::kVerifyRowsMax; ++i) std::fprintf(stderr, " %d:%llu", i, static_cast<unsigned long long>(d.rows_hist[i]));
        std::fprintf(stderr, " | accepted:");
        for (int i = 0; i < dfl::kVerifyRowsMax; ++i) std::fprintf(stderr, " %d:%llu", i, static_cast<unsigned long long>(d.acc_hist[i]));
        std::fprintf(stderr, "\n");
    }

    static int32_t base_swa_splits(uint32_t pos) {
        if (pos < 256) return 1;
        if (pos < 1024) return 8;
        return 16;
    }

    static int32_t base_global_splits(uint32_t pos) {
        if (pos < 256) return 1;
        if (pos < 1024) return 8;
        if (pos < 4096) return 16;
        if (pos < 16384) return 32;
        return 64;
    }

    int32_t choose_swa_splits(uint32_t pos) const {
        return pos < 256 ? 1 : std::min(kMaxSplits, base_swa_splits(pos) * split_mul_);
    }
    int32_t choose_global_splits(uint32_t pos) const {
        return pos < 256 ? 1 : std::min(kMaxSplits, base_global_splits(pos) * split_mul_);
    }

    // Enqueue one rank's full decode step. Every per-step input is read from device memory that is
    // refreshed by ONE stream-ordered H2D before launch (token row, position, AllReduce signal-token base),
    // so the identical sequence is captured once per split bucket and replayed with hipGraphLaunch.
    // TP2 AllReduce #i of the step uses token (base + i) and ring slot (base + i) % kSlots, computed on
    // device (g4 k_tp2_allreduce_bf16_graph, the same proven pattern as Gemma 4's TP2 decode graph).
    void emit_decode_rank(int r, int32_t swa_splits, int32_t global_splits, prof::RankTimeline * tl = nullptr) {
        const auto & cfg = model_->cfg;
        const auto & rw = model_->ranks[r];
        const auto & sh = rw.shard;
        auto & rs = rs_[r];
        hipStream_t s = rs.stream;
        const int32_t dim = cfg.n_embd;
        const int32_t q_dim = sh.q_head_count * cfg.head_dim;
        const int32_t kv_dim = cfg.n_head_kv * cfg.head_dim;
        const int32_t ff_dim = sh.ff_count;
        const bool tp2 = (model_->tp.n_ranks == 2);
        const int32_t * pos_ptr = &rs.step_args_dev()->position;
        const int32_t * ar_base_ptr = &rs.step_args_dev()->signal_epoch;

        float * dq = static_cast<float *>(rs.dec_qkvg_buf.ptr);
        float * dk = dq + q_dim;
        float * dv = dk + kv_dim;
        float * dg = dv + kv_dim;
        const auto * xq8 = static_cast<const g4::block_q8_1 *>(rs.x_q8_buf.ptr);
        auto mark = [tl, s](prof::Stage st) { if (tl) tl->mark(s, st); };
        float * taps = dfl_taps(r);

        embed(s, rs.step_tok_row_dev(), static_cast<const int32_t *>(rs.tok_dev.ptr), static_cast<const float *>(rw.layers[0].attn_norm),
              static_cast<float *>(rs.x_buf.ptr), static_cast<g4::block_q8_1 *>(rs.x_q8_buf.ptr), nullptr, 1);
        mark(prof::kEmbed);

        // TP2 AllReduce #ar_idx of the step (token = *ar_base_ptr + ar_idx) followed by the post-norm / residual /
        // next pre-norm -> x_q8. Fused into one kernel when enabled (bitwise identical to the unfused pair).
        int ar_idx = 0;
        const bool fused = tp2 && use_fused_ar(1);
        auto reduce_post_norm = [&](const float * post_w, const float * next_w, prof::Stage st) {
            float * proj = static_cast<float *>(rs.proj_buf.ptr);
            auto * q8 = static_cast<g4::block_q8_1 *>(rs.x_q8_buf.ptr);
            if (fused) {
                require(launch_tp2_ar_post_norm_mg(s, ar_[r], ar_base_ptr, ar_idx, 0,
                                                   static_cast<float *>(rs.x_buf.ptr), proj, post_w, next_w, q8, nullptr,
                                                   1, dim, cfg.post_norm_eps, cfg.rms_eps),
                        "fused AllReduce launch rejected");
                ++ar_idx;
                mark(st);
                return;
            }
            if (tp2) {
                g4::launch_tp2_allreduce_bf16_graph(s, ar_ring_, r, ar_base_ptr, ar_idx, proj, dim);
                ++ar_idx;
                mark(st);
            }
            launch_post_norm_add_pre_norm_mg(s, static_cast<float *>(rs.x_buf.ptr), proj, post_w, next_w, q8, nullptr,
                                             1, dim, cfg.post_norm_eps, cfg.rms_eps);
        };

        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            const auto & lw = rw.layers[il];
            const bool is_swa = cfg.is_swa_layer(il);
            const int32_t cap = cfg.kv_cap(il, static_cast<int32_t>(context_), static_cast<int32_t>(max_batch_));

            if (!lw.q4_qkvg) {
                rw.rows(s, {{lw.wq, {dq, q_dim}}, {lw.wk, {dk, kv_dim}}, {lw.wv, {dv, kv_dim}}, {lw.wgate, {dg, q_dim}}}, xq8, 1, dim);
            } else if (lw.qkvg_contig) {
                // wq | wk | wv | wgate are adjacent rows of one Q4_K matrix: ONE sdot4 GEMV for all four
                // (one activation read + one launch instead of two; per-row math identical).
                g4::launch_gemv_q8_1_fast(s, g4::GGMLType::Q4_K, lw.wq, xq8, dq, 1, 2 * q_dim + 2 * kv_dim, dim);
            } else {
                g4::launch_gemv_multi_q8_1_fast(
                    s, g4::GGMLType::Q4_K, lw.wq, q_dim, dq, lw.wk, kv_dim, dk, lw.wv, kv_dim, dv, xq8, 1, dim);
                g4::launch_gemv_q8_1_fast(s, g4::GGMLType::Q4_K, lw.wgate, xq8, dg, 1, q_dim, dim);
            }
            mark(prof::kAttnNormQkv);

            launch_qknorm_rope_kv_store(
                s, dq, dk, dv,
                static_cast<const float *>(lw.attn_q_norm),
                static_cast<const float *>(lw.attn_k_norm),
                pos_ptr, rs.k_cache[il], rs.v_cache[il], model_->kv_q8,
                1, sh.q_head_count, cfg.n_head_kv, cfg.head_dim,
                cap, is_swa, cfg.uses_rope(il), cfg.rms_eps, cfg.rope_freq_base);

            launch_flash_decode_d128_gated_q8(
                s, dq, dg, rs.k_cache[il], rs.v_cache[il], model_->kv_q8, pos_ptr,
                static_cast<float *>(rs.partial_buf.ptr),
                static_cast<g4::block_q8_1 *>(rs.o_q8_buf.ptr),
                sh.q_head_start, sh.q_head_count, cfg.n_head, cfg.n_head_kv,
                cap, is_swa ? cfg.swa_window : 0, is_swa ? swa_splits : global_splits);
            mark(is_swa ? prof::kSwaAttn : prof::kGlobalAttn);

            if (!lw.q4_wo) rw.rows(s, {{lw.wo, {static_cast<float *>(rs.proj_buf.ptr), dim}}}, static_cast<const g4::block_q8_1 *>(rs.o_q8_buf.ptr), 1, q_dim);
            else g4::launch_gemv_q8_1_fast(
                s, g4::GGMLType::Q4_K, lw.wo,
                static_cast<const g4::block_q8_1 *>(rs.o_q8_buf.ptr),
                static_cast<float *>(rs.proj_buf.ptr), 1, dim, q_dim);
            mark(prof::kWo);

            reduce_post_norm(static_cast<const float *>(lw.attn_post_norm),
                             static_cast<const float *>(lw.ffn_norm), prof::kAttnAllReduce);

            // ffn_gate + ffn_up + SiLU*up + Q8_1 already run as ONE fused 2-way GEMV launch.
            if (!lw.q4_glu) rw.glu(s, lw, xq8, static_cast<g4::block_q8_1 *>(rs.ffn_q8_buf.ptr), 1, ff_dim, dim);
            else launch_gemv_gate_up_swiglu_q8_1_q4k(
                s, lw.ffn_gate, lw.ffn_up, xq8,
                static_cast<g4::block_q8_1 *>(rs.ffn_q8_buf.ptr), ff_dim, dim);
            mark(prof::kFfnNormGateUp);

            if (!lw.q4_down) rw.rows(s, {{lw.ffn_down, {static_cast<float *>(rs.proj_buf.ptr), dim}}}, static_cast<const g4::block_q8_1 *>(rs.ffn_q8_buf.ptr), 1, ff_dim);
            else g4::launch_gemv_q8_1_fast(
                s, g4::GGMLType::Q4_K, lw.ffn_down,
                static_cast<const g4::block_q8_1 *>(rs.ffn_q8_buf.ptr),
                static_cast<float *>(rs.proj_buf.ptr), 1, dim, ff_dim);
            mark(prof::kFfnDown);

            const float * next_w = (il + 1 < cfg.n_layers)
                ? static_cast<const float *>(rw.layers[il + 1].attn_norm)
                : static_cast<const float *>(rw.output_norm);
            reduce_post_norm(static_cast<const float *>(lw.ffn_post_norm), next_w, prof::kFfnAllReduce);
            if (taps) dfl_tap(s, il, static_cast<const float *>(rs.x_buf.ptr), taps, 0, 1);
            // Unfused: this norm also produces the next layer's attn_norm input (or output_norm after the last
            // layer). Fused: the norm ran inside the AllReduce kernel, so this segment is empty.
            if (!fused) mark(il + 1 < cfg.n_layers ? prof::kAttnNormQkv : prof::kLmHead);
        }

        if (!rw.q4_output) rw.rows(s, {{rw.output, {static_cast<float *>(rs.logits_buf.ptr), sh.vocab_count}}}, xq8, 1, dim);
        else g4::launch_gemv_q8_1_fast(
            s, g4::GGMLType::Q4_K, rw.output, xq8,
            static_cast<float *>(rs.logits_buf.ptr), 1, sh.vocab_count, dim);

        launch_scale_softcap_argmax(
            s, static_cast<float *>(rs.logits_buf.ptr),
            sh.vocab_count, sh.vocab_start,
            cfg.logit_scale, cfg.final_logit_softcap,
            static_cast<ArgmaxScratch *>(rs.argmax_scratch.ptr),
            static_cast<rdna4::runtime::SingleTransferDecodeOut *>(rs.dec_out.ptr));
        mark(prof::kLmHead);
    }

    int32_t decode_ar_calls() const { return model_->tp.n_ranks == 2 ? model_->cfg.n_layers * 2 : 0; }

    // One rank's decode step: 1 H2D (step blob) -> graph replay (or eager) -> 1 x 12-byte D2H -> sync.
    void decode_rank(int r, int32_t token, int32_t swa_splits, int32_t global_splits, int32_t ar_base, std::span<float> logits_out) {
        auto & rs = rs_[r];
        hipStream_t s = rs.stream;
        hip_require(hipSetDevice(rs.dev), "set device");
        prof::RankTimeline * tl = timeline(r);
        const auto t_begin = prof_ ? prof::Clock::now() : prof::Clock::time_point{};

        const size_t row_b = model_->embd_row_bytes;
        auto * hs = rs.step_args_host();
        hs->token = token;
        hs->position = static_cast<int32_t>(pos_);
        hs->kv_max_pos = static_cast<int32_t>(pos_);
        hs->signal_epoch = ar_base;
        hs->ring_slot = ar_base % g4::TP2AllReduceRing::kSlots;
        std::memcpy(rs.h_step + kStepHdr, model_->host_tok_embd.data() + static_cast<size_t>(token) * row_b, row_b);
        const auto t_lookup = prof_ ? prof::Clock::now() : prof::Clock::time_point{};
        if (tl) tl->mark(s, prof::kRunStart);
        hip_require(rdna4::runtime::copy_pinned(rs.step_dev.ptr, rs.h_step, kStepHdr + row_b, hipMemcpyHostToDevice, s), "copy step blob");

        hipGraphExec_t exec = nullptr;
        if (use_graph_ && !rs.graph_failed) {
            rdna4::runtime::GraphKey key{};
            key.batch_bucket = 1;
            key.swa_splits = static_cast<uint16_t>(swa_splits);
            key.global_splits = static_cast<uint16_t>(global_splits);
            key.verify_width = 1;
            key.rank = static_cast<uint8_t>(r);
            exec = rs.graphs.find(key);
            if (!exec) {
                exec = rdna4::runtime::capture_graph(s, [&] { emit_decode_rank(r, swa_splits, global_splits); });
                if (exec) {
                    rs.graphs.insert(key, exec);
                } else {
                    rs.graph_failed = true;
                    std::fprintf(stderr, "[mofu] muse-glimmer: rank=%d HIP graph capture failed; using eager decode\n", r);
                }
            }
        }
        if (exec) hip_require(hipGraphLaunch(exec, s), "graph launch");
        else emit_decode_rank(r, swa_splits, global_splits, tl);

        hip_require(rdna4::runtime::copy_pinned(rs.h_out, rs.dec_out.ptr, sizeof(rdna4::runtime::SingleTransferDecodeOut),
                                                hipMemcpyDeviceToHost, s), "copy decode out");
        if (!logits_out.empty()) {
            const auto & sh = model_->tp.rank[r];
            hip_require(rdna4::runtime::copy_pinned(rs.h_logits, rs.logits_buf.ptr,
                                       static_cast<size_t>(sh.vocab_count) * sizeof(float),
                                       hipMemcpyDeviceToHost, s), "copy logits shard");
        }
        if (tl) tl->mark(s, prof::kLmHead);
        const auto t_enqueued = prof_ ? prof::Clock::now() : prof::Clock::time_point{};
        hip_require(prof_ ? hipStreamSynchronize(s) : rs.done.finish(s), "sync decode");
        if (!logits_out.empty()) {
            const auto & sh = model_->tp.rank[r];
            std::copy_n(rs.h_logits, sh.vocab_count, logits_out.data() + sh.vocab_start);
        }
        if (prof_) prof_->host_split(r, t_begin, t_lookup, t_enqueued, prof::Clock::now());
    }

    int32_t run_decode_step(int32_t token, std::span<float> logits_out) {
        if (!prof_) return decode_step_impl(token, logits_out);
        prof_->begin_forward();
        const int32_t best = decode_step_impl(token, logits_out);
        prof_->end_forward(prof::kDecode, 1);
        return best;
    }

    // tap_m0 >= 0 (DFlash-2): rows [tap_m0, M) also land in the drafter's taps buffer. force_rows: the decode-kernel
    // verify regardless of MOFU_MUSE_VERIFY_ROWS (the drafter's rounds need its bitwise parity). want_logits (only with
    // force_rows): every verify row's logits land in the ranks' h_logits (verify_row_logits).
    void run_prefill_chunk(std::span<const int32_t> ids, std::span<float> last_logits,
                           std::span<int32_t> verify_argmax = {}, int32_t tap_m0 = -1, bool force_rows = false,
                           bool want_logits = false) {
        const bool rows = !verify_argmax.empty() && last_logits.empty() && (verify_rows_ || force_rows) &&
                          ids.size() <= static_cast<size_t>(rows_cap_);
        require(!force_rows || rows, "decode-kernel verify unavailable for this window");
        require(!want_logits || rows, "verify logits need the decode-kernel path");
        if (!prof_) return rows ? verify_rows_impl(ids, verify_argmax, tap_m0, want_logits) : prefill_chunk_impl(ids, last_logits, verify_argmax, tap_m0);
        prof_->begin_forward();
        if (rows) verify_rows_impl(ids, verify_argmax, tap_m0, want_logits);
        else prefill_chunk_impl(ids, last_logits, verify_argmax, tap_m0);
        prof_->end_forward(verify_argmax.empty() ? prof::kPrefill : prof::kVerify, static_cast<uint32_t>(ids.size()));
    }

    int32_t decode_step_impl(int32_t token, std::span<float> logits_out) {
        const auto & cfg = model_->cfg;
        require(token >= 0 && token < cfg.n_vocab, "token ID out of range");
        const int n_ranks = model_->tp.n_ranks;
        const int32_t swa_splits = choose_swa_splits(pos_);
        const int32_t global_splits = choose_global_splits(pos_);

        if (n_ranks == 1) {
            decode_rank(0, token, swa_splits, global_splits, 0, logits_out);
            require(rs_[0].h_out->nonfinite == 0, "nonfinite logits");
            return rs_[0].h_out->argmax_id;
        }

        // Dual-GPU asymmetric TP2 decode on the persistent rank workers (no thread spawn/join per token).
        const int32_t ar_base = rdna4::runtime::reserve_signal_tokens(ar_ring_.token_seq, decode_ar_calls());
        pool_->run([&](int r) { decode_rank(r, token, swa_splits, global_splits, ar_base, logits_out); });
        int tout_r = 0, tout_t = 0;
        require(!ar_ring_.had_timeout(tout_r, tout_t), "TP2 AllReduce timeout");
        const auto merged = rdna4::runtime::merge_argmax(*rs_[0].h_out, *rs_[1].h_out);
        require(merged.nonfinite == 0, "nonfinite logits");
        return merged.argmax_id;
    }

    void prefill_chunk_impl(std::span<const int32_t> ids, std::span<float> last_logits,
                            std::span<int32_t> verify_argmax, int32_t tap_m0 = -1) {
        const auto & cfg = model_->cfg;
        const int n_ranks = model_->tp.n_ranks;
        const int32_t M = static_cast<int32_t>(ids.size());
        std::vector<int32_t> positions(M);
        for (int32_t m = 0; m < M; ++m) {
            require(ids[m] >= 0 && ids[m] < cfg.n_vocab, "prefill token ID out of range");
            positions[m] = static_cast<int32_t>(pos_) + m;
        }

        const bool fused = use_fused_ar(M);
        // FP8 for chunks above kFp8MinRows rows (the FP16 buffers hold that many rows when FP8 is on). The fused BF16
        // AllReduce (M * dim <= 65536, M <= 9 here) writes FP16 only and stays on the FP16 path.
        const bool use8 = fp8_ && M > kFp8MinRows;
        require(!use8 || !fused, "FP8 prefill with the fused AllReduce");
        // Parts start at whole 128-row GEMM tiles and 16-row attention tiles, and every Q8-32 wire block lies inside a
        // row: each kernel sees the same tiles as without the pipeline. Stage stamps need one stream.
        struct Part { int32_t first, count; };
        std::vector<Part> parts;
        if (prefill_pipe_ && !fused && !prof_ && verify_argmax.empty() && M >= 256) {
            const int32_t n = std::min<int32_t>(pipe_parts_, M / 128), each = M / n / 128 * 128;
            for (int32_t c = 0; c < n; ++c) parts.push_back({c * each, c + 1 < n ? each : M - c * each});
        }
        const int total_ar = (n_ranks == 2) ? cfg.n_layers * 2 * std::max<int>(1, static_cast<int>(parts.size())) : 0;
        std::vector<int> ar_tok(total_ar), ar_slot(total_ar);
        for (int i = 0; i < total_ar; ++i) ar_tok[i] = ar_ring_.next_token_and_slot(ar_slot[i]);

        const bool blocks = model_->blocks;
        // Block files: the formats the autotuner or MOFU_MUSE_FP8=1 moved to the FP8 tiles, for chunks above kFp8MinRows rows.
        const bool eight_blocks = blocks && model_->blocks_fp8 && M > kFp8MinRows;
        const bool eight_q4 = eight_blocks && model_->block_fp8(g4::GGMLType::Q4_K); // Also leaves the fused Q4_K launches.
        auto run_gemm = [&](const RankWeights & rw, hipStream_t s, const void * W, const uint16_t * X_f16, float * Y, int32_t m, int32_t N, int32_t K) {
            const auto type = blocks ? rw.types.at(W) : g4::GGMLType::Q4_K;
            if (eight_blocks && m > kFp8MinRows && model_->block_fp8(type))
                g4::launch_block_tiles_fp8(s, type, W, X_f16, Y, m, N, K, rs_[&rw - model_->ranks].blocks8_buf.ptr);
            else if (blocks && type != g4::GGMLType::Q4_K) g4::launch_block_tiles(s, type, W, X_f16, Y, m, N, K);
            else if (!g4::launch_gemm_wmma_f16x_fast(s, g4::GGMLType::Q4_K, W, X_f16, Y, m, N, K)) {
                throw std::runtime_error("Muse-Glimmer: WMMA Q4_K GEMM unavailable for shape");
            }
        };

        auto worker = [&](int r) {
            const auto & rw = model_->ranks[r];
            const auto & sh = rw.shard;
            auto & rs = rs_[r];
            hipStream_t s = rs.stream;
            const int32_t dim = cfg.n_embd;
            const int32_t q_dim = sh.q_head_count * cfg.head_dim;
            const int32_t kv_dim = cfg.n_head_kv * cfg.head_dim;
            const int32_t ff_dim = sh.ff_count;
            const bool tp2 = (n_ranks == 2);
            const auto * x_f16 = static_cast<const uint16_t *>(rs.x_f16_buf.ptr);
            auto * x8 = use8 ? static_cast<Fp8Tile256 *>(rs.x8_buf.ptr) : nullptr;
            auto * o8 = use8 ? static_cast<Fp8Tile256 *>(rs.o8_buf.ptr) : nullptr;
            auto * h8 = use8 ? static_cast<Fp8Tile64 *>(rs.h8_buf.ptr) : nullptr;
            uint16_t * x16_out = use8 ? nullptr : static_cast<uint16_t *>(rs.x_f16_buf.ptr);
            float * taps = tap_m0 >= 0 ? dfl_taps(r) : nullptr;

            hip_require(hipSetDevice(rs.dev), "set device");
            prof::RankTimeline * tl = timeline(r);
            auto mark = [tl, s](prof::Stage st) { if (tl) tl->mark(s, st); };
            const auto t_begin = prof_ ? prof::Clock::now() : prof::Clock::time_point{};
            const size_t row_b = model_->embd_row_bytes;
            for (int32_t m = 0; m < M; ++m) {
                std::memcpy(rs.h_tok_rows + static_cast<size_t>(m) * row_b,
                            model_->host_tok_embd.data() + static_cast<size_t>(ids[m]) * row_b, row_b);
            }
            std::memcpy(rs.h_pos, positions.data(), static_cast<size_t>(M) * sizeof(int32_t));
            const auto t_lookup = prof_ ? prof::Clock::now() : prof::Clock::time_point{};
            mark(prof::kRunStart);
            hip_require(hipMemcpyAsync(rs.tok_rows_dev.ptr, rs.h_tok_rows, static_cast<size_t>(M) * row_b, hipMemcpyHostToDevice, s), "copy tok rows");
            hip_require(hipMemcpyAsync(rs.pos_dev.ptr, rs.h_pos, M * sizeof(int32_t), hipMemcpyHostToDevice, s), "copy pos");

            embed(s, rs.tok_rows_dev.ptr, static_cast<const int32_t *>(rs.tok_dev.ptr), static_cast<const float *>(rw.layers[0].attn_norm),
                  static_cast<float *>(rs.x_buf.ptr), nullptr, x16_out, M, x8);
            rdna4::runtime::for_image_cells(images_, pos_, M, dim, [&](size_t first, const float * rows, size_t count) {
                float * to = static_cast<float *>(rs.x_buf.ptr) + first * dim;
                hip_require(hipMemcpyAsync(to, rows, count * dim * sizeof(float), hipMemcpyHostToDevice, s), "copy image rows");
                launch_embd_rms_norm_q4k(s, nullptr, nullptr, static_cast<const float *>(rw.layers[0].attn_norm), to, nullptr,
                                         use8 ? nullptr : static_cast<uint16_t *>(rs.x_f16_buf.ptr) + first * dim,
                                         static_cast<int32_t>(count), dim, cfg.rms_eps, x8, static_cast<int32_t>(first));
            });
            mark(prof::kEmbed);

            // AllReduce of proj [M, dim] + post-norm / residual / next pre-norm. Small chunks (M * dim within the
            // g4 BF16 range) run the fused kernel; larger chunks the wide Q8 transport + the post-norm kernel.
            int ar_idx = 0;
            auto reduce_post_norm = [&](const float * post_w, const float * next_w, g4::block_q8_1 * q8,
                                        uint16_t * f16, prof::Stage st) {
                float * proj = static_cast<float *>(rs.proj_buf.ptr);
                if (fused) {
                    require(launch_tp2_ar_post_norm_mg(s, ar_[r], nullptr, 0, ar_tok[ar_idx],
                                                       static_cast<float *>(rs.x_buf.ptr), proj, post_w, next_w,
                                                       q8, f16, M, dim, cfg.post_norm_eps, cfg.rms_eps),
                            "fused AllReduce launch rejected");
                    ++ar_idx;
                    mark(st);
                    return;
                }
                if (tp2) {
                    prefill_allreduce(r, s, ar_slot[ar_idx], ar_tok[ar_idx], proj, static_cast<int64_t>(M) * dim);
                    ++ar_idx;
                    mark(st);
                }
                launch_post_norm_add_pre_norm_mg(s, static_cast<float *>(rs.x_buf.ptr), proj, post_w, next_w,
                                                 q8, use8 ? nullptr : f16, M, dim, cfg.post_norm_eps, cfg.rms_eps,
                                                 use8 && f16 ? x8 : nullptr, 0);
            };

            const bool want_head = !last_logits.empty() || !verify_argmax.empty();
            // Rows [first, first + count) of layer il, up to this rank's partial sums of the attention output in proj.
            auto attention = [&](int32_t il, int32_t first, int32_t count) {
                const auto & lw = rw.layers[il];
                const bool is_swa = cfg.is_swa_layer(il);
                const int32_t cap = cfg.kv_cap(il, static_cast<int32_t>(context_), static_cast<int32_t>(max_batch_));
                const auto * x16 = use8 ? nullptr : (x_f16 + static_cast<size_t>(first) * dim);
                const auto * pos = static_cast<const int32_t *>(rs.pos_dev.ptr) + first;
                const Fp8Tile256 * xt8 = use8 ? x8 + static_cast<size_t>(first / 128) * (dim / 256) : nullptr;
                require(!use8 || first % 128 == 0, "FP8 prefill part must start at a 128-row tile");

                // Q | K | V | attn-gate in ONE multi-segment WMMA launch (K/V tiles no longer run as tiny
                // 2-column-tile grids on their own; bitwise identical to four separate GEMMs).
                const Q4KGemmSeg segs[4] = {
                    {lw.wq, static_cast<float *>(rs.q_buf.ptr), q_dim},
                    {lw.wk, static_cast<float *>(rs.k_buf.ptr), kv_dim},
                    {lw.wv, static_cast<float *>(rs.v_buf.ptr), kv_dim},
                    {lw.wgate, static_cast<float *>(rs.gate_buf.ptr), q_dim},
                };
                if (use8) {
                    require(launch_gemm_fp8_q4k_multi(s, segs, 4, xt8, count, dim), "FP8 QKVG GEMM rejected");
                } else if (eight_q4 || !lw.q4_qkvg || !launch_gemm_wmma_q4k_f16x_multi(s, segs, 4, x16, count, dim)) {
                    for (const auto & sg : segs) run_gemm(rw, s, sg.W, x16, sg.Y, count, sg.N, dim);
                }
                mark(prof::kAttnNormQkv);

                launch_qknorm_rope_kv_store(
                    s, static_cast<float *>(rs.q_buf.ptr),
                    static_cast<const float *>(rs.k_buf.ptr),
                    static_cast<const float *>(rs.v_buf.ptr),
                    static_cast<const float *>(lw.attn_q_norm),
                    static_cast<const float *>(lw.attn_k_norm),
                    pos, rs.k_cache[il], rs.v_cache[il], model_->kv_q8,
                    count, sh.q_head_count, cfg.n_head_kv, cfg.head_dim,
                    cap, is_swa, cfg.uses_rope(il), cfg.rms_eps, cfg.rope_freq_base);

                launch_flash_prefill_d128_gated_f16(
                    s, static_cast<const float *>(rs.q_buf.ptr),
                    static_cast<const float *>(rs.gate_buf.ptr),
                    rs.k_cache[il], rs.v_cache[il], model_->kv_q8,
                    pos, use8 ? nullptr : static_cast<uint16_t *>(rs.o_f16_buf.ptr),
                    count, sh.q_head_start, sh.q_head_count, cfg.n_head, cfg.n_head_kv,
                    cap, is_swa ? cfg.swa_window : 0, o8);
                mark(is_swa ? prof::kSwaAttn : prof::kGlobalAttn);

                float * proj_rows = static_cast<float *>(rs.proj_buf.ptr) + static_cast<size_t>(first) * dim;
                if (use8) {
                    const Q4KGemmSeg wo_seg{lw.wo, proj_rows, dim};
                    require(launch_gemm_fp8_q4k_multi(s, &wo_seg, 1, o8, count, q_dim), "FP8 wo GEMM rejected");
                } else {
                    run_gemm(rw, s, lw.wo, static_cast<const uint16_t *>(rs.o_f16_buf.ptr), proj_rows, count, dim, q_dim);
                }
                mark(prof::kWo);
            };
            auto feed_forward = [&](int32_t il, int32_t first, int32_t count) {
                const auto & lw = rw.layers[il];
                const auto * x16 = use8 ? nullptr : (x_f16 + static_cast<size_t>(first) * dim);
                auto * ffn_h = static_cast<uint16_t *>(rs.ffn_f16_buf.ptr);
                float * proj_rows = static_cast<float *>(rs.proj_buf.ptr) + static_cast<size_t>(first) * dim;
                if (use8) {
                    const Fp8Tile256 * xt8 = x8 + static_cast<size_t>(first / 128) * (dim / 256);
                    require(launch_gemm_fp8_q4k_gate_up_swiglu(s, lw.ffn_gate, lw.ffn_up, xt8, h8, count, ff_dim, dim),
                            "FP8 gate/up GEMM rejected");
                    mark(prof::kFfnNormGateUp);
                    require(launch_gemm_fp8_q4k_b64(s, lw.ffn_down, h8, proj_rows, count, dim, ff_dim), "FP8 down GEMM rejected");
                    mark(prof::kFfnDown);
                    return;
                }
                if (!fused_ffn_ || !lw.q4_glu || eight_q4 ||
                    !launch_gemm_wmma_q4k_gate_up_swiglu_f16(s, lw.ffn_gate, lw.ffn_up, x16, ffn_h, count, ff_dim, dim)) {
                    require(rs.ffn_g_buf.ptr && rs.ffn_u_buf.ptr, "unfused FFN scratch not allocated");
                    const int32_t each = fused_ffn_ ? kGluRows : count;
                    auto * gate = static_cast<float *>(rs.ffn_g_buf.ptr), * up = static_cast<float *>(rs.ffn_u_buf.ptr);
                    for (int32_t at = 0; at < count; at += each) {
                        const int32_t rows = std::min(each, count - at);
                        const auto * x = x16 + static_cast<size_t>(at) * dim;
                        run_gemm(rw, s, lw.ffn_gate, x, gate, rows, ff_dim, dim);
                        run_gemm(rw, s, lw.ffn_up, x, up, rows, ff_dim, dim);
                        launch_swiglu_f16(s, gate, up, ffn_h + static_cast<size_t>(at) * ff_dim, static_cast<int64_t>(rows) * ff_dim);
                    }
                }
                mark(prof::kFfnNormGateUp);
                run_gemm(rw, s, lw.ffn_down, ffn_h, static_cast<float *>(rs.proj_buf.ptr) + static_cast<size_t>(first) * dim, count, dim, ff_dim);
                mark(prof::kFfnDown);
            };

            if (!parts.empty()) {
                const int n = static_cast<int>(parts.size());
                auto reduce = [&](int c) {
                    const auto [first, count] = parts[static_cast<size_t>(c)];
                    hip_require(hipEventRecord(rs.ev_ready[c], s), "record partial sums");
                    hip_require(hipStreamWaitEvent(rs.ar_stream, rs.ev_ready[c], 0), "wait partial sums");
                    prefill_allreduce(r, rs.ar_stream, ar_slot[ar_idx], ar_tok[ar_idx],
                                      static_cast<float *>(rs.proj_buf.ptr) + static_cast<size_t>(first) * dim,
                                      static_cast<int64_t>(count) * dim, pipe_ar_blocks_);
                    ++ar_idx;
                    hip_require(hipEventRecord(rs.ev_reduced[c], rs.ar_stream), "record AllReduce");
                };
                auto post_norm = [&](int c, const float * post_w, const float * next_w, bool head) {
                    const auto [first, count] = parts[static_cast<size_t>(c)];
                    const size_t at = static_cast<size_t>(first) * dim;
                    hip_require(hipStreamWaitEvent(s, rs.ev_reduced[c], 0), "wait AllReduce");
                    launch_post_norm_add_pre_norm_mg(
                        s, static_cast<float *>(rs.x_buf.ptr) + at, static_cast<float *>(rs.proj_buf.ptr) + at, post_w, next_w,
                        head ? static_cast<g4::block_q8_1 *>(rs.x_q8_buf.ptr) + at / 32 : nullptr,
                        next_w && !head && !use8 ? static_cast<uint16_t *>(rs.x_f16_buf.ptr) + at : nullptr,
                        count, dim, cfg.post_norm_eps, cfg.rms_eps, next_w && !head && use8 ? x8 : nullptr, first);
                };
                // The FFN output of layer il joins the residual once its AllReduce is through.
                auto finish_layer = [&](int32_t il, int c) {
                    const bool last = il + 1 == cfg.n_layers;
                    const float * next_w = !last ? static_cast<const float *>(rw.layers[il + 1].attn_norm)
                                                 : want_head ? static_cast<const float *>(rw.output_norm) : nullptr;
                    post_norm(c, static_cast<const float *>(rw.layers[il].ffn_post_norm), next_w, last && want_head);
                    const auto [first, count] = parts[static_cast<size_t>(c)];
                    if (taps) dfl_tap(s, il, static_cast<const float *>(rs.x_buf.ptr), taps, std::max(tap_m0, first), first + count);
                };
                for (int32_t il = 0; il < cfg.n_layers; ++il) {
                    for (int c = 0; c < n; ++c) {
                        if (il) finish_layer(il - 1, c);
                        attention(il, parts[static_cast<size_t>(c)].first, parts[static_cast<size_t>(c)].count);
                        reduce(c);
                    }
                    for (int c = 0; c < n; ++c) {
                        post_norm(c, static_cast<const float *>(rw.layers[il].attn_post_norm),
                                  static_cast<const float *>(rw.layers[il].ffn_norm), false);
                        feed_forward(il, parts[static_cast<size_t>(c)].first, parts[static_cast<size_t>(c)].count);
                        reduce(c);
                    }
                }
                for (int c = 0; c < n; ++c) finish_layer(cfg.n_layers - 1, c);
            } else for (int32_t il = 0; il < cfg.n_layers; ++il) {
                const auto & lw = rw.layers[il];
                attention(il, 0, M);
                reduce_post_norm(static_cast<const float *>(lw.attn_post_norm),
                                 static_cast<const float *>(lw.ffn_norm),
                                 nullptr, static_cast<uint16_t *>(rs.x_f16_buf.ptr), prof::kAttnAllReduce);
                feed_forward(il, 0, M);

                const bool is_last_layer = (il + 1 == cfg.n_layers);
                const float * next_w = is_last_layer
                    ? (want_head ? static_cast<const float *>(rw.output_norm) : nullptr)
                    : static_cast<const float *>(rw.layers[il + 1].attn_norm);
                reduce_post_norm(static_cast<const float *>(lw.ffn_post_norm), next_w,
                                 is_last_layer && want_head ? static_cast<g4::block_q8_1 *>(rs.x_q8_buf.ptr) : nullptr,
                                 !is_last_layer ? static_cast<uint16_t *>(rs.x_f16_buf.ptr) : nullptr,
                                 prof::kFfnAllReduce);
                if (taps) dfl_tap(s, il, static_cast<const float *>(rs.x_buf.ptr), taps, tap_m0, M);
                if (!fused) mark(is_last_layer ? prof::kLmHead : prof::kAttnNormQkv);
            }

            if (!last_logits.empty()) {
                // Only compute logits for the last row (M - 1) of this final chunk!
                const g4::block_q8_1 * last_q8 = static_cast<const g4::block_q8_1 *>(rs.x_q8_buf.ptr)
                                               + static_cast<size_t>(M - 1) * (dim / 32);
                if (!rw.q4_output) rw.rows(s, {{rw.output, {static_cast<float *>(rs.logits_buf.ptr), sh.vocab_count}}}, last_q8, 1, dim);
                else g4::launch_gemv_q8_1_fast(
                    s, g4::GGMLType::Q4_K, rw.output, last_q8,
                    static_cast<float *>(rs.logits_buf.ptr), 1, sh.vocab_count, dim);
                launch_scale_softcap_argmax(
                    s, static_cast<float *>(rs.logits_buf.ptr),
                    sh.vocab_count, sh.vocab_start,
                    cfg.logit_scale, cfg.final_logit_softcap,
                    static_cast<ArgmaxScratch *>(rs.argmax_scratch.ptr),
                    static_cast<rdna4::runtime::SingleTransferDecodeOut *>(rs.dec_out.ptr));
                hip_require(hipMemcpyAsync(rs.h_out, rs.dec_out.ptr, sizeof(rdna4::runtime::SingleTransferDecodeOut),
                                           hipMemcpyDeviceToHost, s), "copy decode out");
                hip_require(hipMemcpyAsync(last_logits.data() + sh.vocab_start, rs.logits_buf.ptr,
                                           static_cast<size_t>(sh.vocab_count) * sizeof(float),
                                           hipMemcpyDeviceToHost, s), "copy prefill logits");
                mark(prof::kLmHead);
            }
            const auto t_enqueued = prof_ ? prof::Clock::now() : prof::Clock::time_point{};
            hip_require(hipStreamSynchronize(s), "sync prefill chunk");
            if (prof_) prof_->host_split(r, t_begin, t_lookup, t_enqueued, prof::Clock::now());
        };

        if (n_ranks == 1) {
            worker(0);
            if (!last_logits.empty()) require(rs_[0].h_out->nonfinite == 0, "nonfinite prefill logits");
        } else {
            pool_->run(worker);
            int tout_r = 0, tout_t = 0;
            require(!ar_ring_.had_timeout(tout_r, tout_t), "TP2 AllReduce timeout in prefill");
            if (!last_logits.empty()) require(rs_[0].h_out->nonfinite == 0 && rs_[1].h_out->nonfinite == 0, "nonfinite prefill logits");
        }
        if (!verify_argmax.empty()) {
            const int32_t dim = cfg.n_embd;
            for (int32_t m = 0; m < M; ++m) {
                auto head_row = [&](int r) {
                    const auto & rw = model_->ranks[r];
                    const auto & sh = rw.shard;
                    auto & rs = rs_[r];
                    hipStream_t s = rs.stream;
                    hip_require(hipSetDevice(rw.device), "set device verify head");
                    prof::RankTimeline * tl = timeline(r);
                    if (tl) tl->mark(s, prof::kRunStart);
                    const g4::block_q8_1 * row_q8 = static_cast<const g4::block_q8_1 *>(rs.x_q8_buf.ptr)
                                                  + static_cast<size_t>(m) * (dim / 32);
                    if (!rw.q4_output) rw.rows(s, {{rw.output, {static_cast<float *>(rs.logits_buf.ptr), sh.vocab_count}}}, row_q8, 1, dim);
                    else g4::launch_gemv_q8_1_fast(
                        s, g4::GGMLType::Q4_K, rw.output, row_q8,
                        static_cast<float *>(rs.logits_buf.ptr), 1, sh.vocab_count, dim);
                    launch_scale_softcap_argmax(
                        s, static_cast<float *>(rs.logits_buf.ptr),
                        sh.vocab_count, sh.vocab_start,
                        cfg.logit_scale, cfg.final_logit_softcap,
                        static_cast<ArgmaxScratch *>(rs.argmax_scratch.ptr),
                        static_cast<rdna4::runtime::SingleTransferDecodeOut *>(rs.dec_out.ptr));
                    hip_require(hipMemcpyAsync(rs.h_out, rs.dec_out.ptr, sizeof(rdna4::runtime::SingleTransferDecodeOut),
                                               hipMemcpyDeviceToHost, s), "copy verify out");
                    if (tl) tl->mark(s, prof::kLmHead);
                    hip_require(prof_ ? hipStreamSynchronize(s) : rs.done.finish(s), "sync verify head");
                };
                if (n_ranks == 1) {
                    head_row(0);
                    require(rs_[0].h_out->nonfinite == 0, "nonfinite verify logits");
                    verify_argmax[m] = rs_[0].h_out->argmax_id;
                } else {
                    pool_->run(head_row);
                    const auto merged = rdna4::runtime::merge_argmax(*rs_[0].h_out, *rs_[1].h_out);
                    require(merged.nonfinite == 0, "nonfinite verify logits");
                    verify_argmax[m] = merged.argmax_id;
                }
            }
        }
    }

    // Verify M = 2..kMaxDecodeRows draft rows through the DECODE kernels: weight-sharing Q4_K x Q8_1 GEMVs
    // (one weight read for all rows), multi-row FlashDecode, fused AllReduce + post-norm, one multi-row LM-head
    // GEMV + per-row argmax, ONE D2H and ONE sync per rank. Every row follows exactly the arithmetic of a
    // decode step at the same position (g4 GEMV per-row order is fixed across M, split counts per row match
    // decode), so a lookup-drafted greedy run reproduces the plain greedy decode token-for-token.
    //
    // M = 5..8 (DFlash-2 windows): the multi-row FlashDecode and the fused gate/up kernel take all rows at once; the g4
    // GEMVs (<= 4 rows per launch) run in row chunks of 4, so each row still goes through the same kernel arithmetic.
    void verify_rows_impl(std::span<const int32_t> ids, std::span<int32_t> verify_argmax, int32_t tap_m0 = -1,
                          bool want_logits = false) {
        const auto & cfg = model_->cfg;
        const int n_ranks = model_->tp.n_ranks;
        const int32_t M = static_cast<int32_t>(ids.size());
        require(M >= 1 && M <= static_cast<int32_t>(rows_cap_) && M <= kMaxDecodeRows && verify_argmax.size() >= ids.size(),
                "invalid verify rows");
        RowSplits swa{}, glb{};
        for (int32_t m = 0; m < M; ++m) {
            require(ids[m] >= 0 && ids[m] < cfg.n_vocab, "verify token ID out of range");
            swa.n[m] = choose_swa_splits(pos_ + static_cast<uint32_t>(m));
            glb.n[m] = choose_global_splits(pos_ + static_cast<uint32_t>(m));
        }
        const int total_ar = (n_ranks == 2) ? (cfg.n_layers * 2) : 0;
        std::array<int, 256> ar_tok{}, ar_slot{};
        require(total_ar <= static_cast<int>(ar_tok.size()), "too many layers for verify AllReduce tokens");
        for (int i = 0; i < total_ar; ++i) ar_tok[i] = ar_ring_.next_token_and_slot(ar_slot[i]);
        const bool fused = use_fused_ar(M);

        auto worker = [&](int r) {
            const auto & rw = model_->ranks[r];
            const auto & sh = rw.shard;
            auto & rs = rs_[r];
            hipStream_t s = rs.stream;
            const int32_t dim = cfg.n_embd;
            const int32_t q_dim = sh.q_head_count * cfg.head_dim;
            const int32_t kv_dim = cfg.n_head_kv * cfg.head_dim;
            const int32_t ff_dim = sh.ff_count;
            const bool tp2 = (n_ranks == 2);
            const auto * xq8 = static_cast<const g4::block_q8_1 *>(rs.x_q8_buf.ptr);
            auto * q8_mut = static_cast<g4::block_q8_1 *>(rs.x_q8_buf.ptr);
            auto * x = static_cast<float *>(rs.x_buf.ptr);
            auto * proj = static_cast<float *>(rs.proj_buf.ptr);
            auto * q = static_cast<float *>(rs.q_buf.ptr);
            auto * k = static_cast<float *>(rs.k_buf.ptr);
            auto * v = static_cast<float *>(rs.v_buf.ptr);
            auto * g = static_cast<float *>(rs.gate_buf.ptr);
            auto * o_q8 = static_cast<g4::block_q8_1 *>(rs.o_q8_buf.ptr);
            auto * ffn_q8 = static_cast<g4::block_q8_1 *>(rs.ffn_q8_buf.ptr);
            const auto * pos_dev = static_cast<const int32_t *>(rs.pos_dev.ptr);
            float * taps = tap_m0 >= 0 ? dfl_taps(r) : nullptr;
            // DFlash GEMV specializes 1..8 rows with bitwise identical rounding and reduction order to g4::launch_gemv_q8_1_fast.
            // Avoid rereading Q4_K weight matrices in 4-row chunks for both greedy and sampled verifies.
            const bool blocks = model_->blocks, wide = verify_wide_ && M > 4 && M <= 8;
            auto gemv = [&](const void * W, const g4::block_q8_1 * X, float * Y, int32_t N, int32_t K) {
                if (blocks && rw.types.at(W) != g4::GGMLType::Q4_K) return rw.rows(s, {{W, {Y, N}}}, X, M, K), true;
                if (wide) return launch_verify_gemv_q4k(s, W, X, Y, M, N, K);
                for (int32_t m0 = 0; m0 < M; m0 += 4) {
                    const int32_t mc = std::min<int32_t>(4, M - m0);
                    if (!g4::launch_gemv_q8_1_fast(s, g4::GGMLType::Q4_K, W, X + static_cast<size_t>(m0) * (K / 32),
                                                   Y + static_cast<size_t>(m0) * N, mc, N, K)) return false;
                }
                return true;
            };
            auto gemv_qkvg = [&](const LayerWeights & lw, int32_t q_dim, int32_t kv_dim, int32_t dim) {
                if (!lw.q4_qkvg) return rw.rows(s, {{lw.wq, {q, q_dim}}, {lw.wk, {k, kv_dim}}, {lw.wv, {v, kv_dim}}, {lw.wgate, {g, q_dim}}}, xq8, M, dim), true;
                if (verify_wide_ && M >= 2 && M <= 8) {
                    const Q4KGemvSeg segs[4] = {
                        {lw.wq, q, q_dim},
                        {lw.wk, k, kv_dim},
                        {lw.wv, v, kv_dim},
                        {lw.wgate, g, q_dim},
                    };
                    if (launch_verify_gemv_q4k_multi(s, segs, 4, xq8, M, dim)) return true;
                }
                for (int32_t m0 = 0; m0 < M; m0 += 4) {
                    const int32_t mc = std::min<int32_t>(4, M - m0);
                    if (!g4::launch_gemv_multi_q8_1_fast(s, g4::GGMLType::Q4_K,
                                                         lw.wq, q_dim, q + static_cast<size_t>(m0) * q_dim,
                                                         lw.wk, kv_dim, k + static_cast<size_t>(m0) * kv_dim,
                                                         lw.wv, kv_dim, v + static_cast<size_t>(m0) * kv_dim,
                                                         xq8 + static_cast<size_t>(m0) * (dim / 32), mc, dim)) return false;
                }
                return gemv(lw.wgate, xq8, g, q_dim, dim);
            };

            hip_require(hipSetDevice(rs.dev), "set device");
            prof::RankTimeline * tl = timeline(r);
            auto mark = [tl, s](prof::Stage st) { if (tl) tl->mark(s, st); };
            const auto t_begin = prof_ ? prof::Clock::now() : prof::Clock::time_point{};
            const size_t row_b = model_->embd_row_bytes;
            for (int32_t m = 0; m < M; ++m) {
                std::memcpy(rs.h_tok_rows + static_cast<size_t>(m) * row_b,
                            model_->host_tok_embd.data() + static_cast<size_t>(ids[m]) * row_b, row_b);
                rs.h_pos[m] = static_cast<int32_t>(pos_) + m;
            }
            const auto t_lookup = prof_ ? prof::Clock::now() : prof::Clock::time_point{};
            mark(prof::kRunStart);
            hip_require(rdna4::runtime::copy_pinned(rs.tok_rows_dev.ptr, rs.h_tok_rows, static_cast<size_t>(M) * row_b,
                                       hipMemcpyHostToDevice, s), "copy verify rows");
            hip_require(rdna4::runtime::copy_pinned(rs.pos_dev.ptr, rs.h_pos, static_cast<size_t>(M) * sizeof(int32_t),
                                       hipMemcpyHostToDevice, s), "copy verify pos");

            embed(s, rs.tok_rows_dev.ptr, static_cast<const int32_t *>(rs.tok_dev.ptr), static_cast<const float *>(rw.layers[0].attn_norm), x, q8_mut, nullptr, M);
            mark(prof::kEmbed);

            int ar_idx = 0;
            auto reduce_post_norm = [&](const float * post_w, const float * next_w, prof::Stage st) {
                if (fused) {
                    require(launch_tp2_ar_post_norm_mg(s, ar_[r], nullptr, 0, ar_tok[ar_idx], x, proj, post_w, next_w,
                                                       q8_mut, nullptr, M, dim, cfg.post_norm_eps, cfg.rms_eps),
                            "fused AllReduce launch rejected");
                    ++ar_idx;
                    mark(st);
                    return;
                }
                if (tp2) {
                    g4::launch_tp2_allreduce_fast(s, ar_ring_, r, ar_slot[ar_idx], ar_tok[ar_idx], proj,
                                                  static_cast<int64_t>(M) * dim);
                    ++ar_idx;
                    mark(st);
                }
                launch_post_norm_add_pre_norm_mg(s, x, proj, post_w, next_w, q8_mut, nullptr, M, dim,
                                                 cfg.post_norm_eps, cfg.rms_eps);
            };

            for (int32_t il = 0; il < cfg.n_layers; ++il) {
                const auto & lw = rw.layers[il];
                const bool is_swa = cfg.is_swa_layer(il);
                const int32_t cap = cfg.kv_cap(il, static_cast<int32_t>(context_), static_cast<int32_t>(max_batch_));

                require(gemv_qkvg(lw, q_dim, kv_dim, dim),
                        "verify QKV GEMV unavailable");
                mark(prof::kAttnNormQkv);

                launch_qknorm_rope_kv_store(
                    s, q, k, v,
                    static_cast<const float *>(lw.attn_q_norm), static_cast<const float *>(lw.attn_k_norm),
                    pos_dev, rs.k_cache[il], rs.v_cache[il], model_->kv_q8,
                    M, sh.q_head_count, cfg.n_head_kv, cfg.head_dim,
                    cap, is_swa, cfg.uses_rope(il), cfg.rms_eps, cfg.rope_freq_base);
                launch_flash_decode_d128_gated_q8_rows(
                    s, q, g, rs.k_cache[il], rs.v_cache[il], model_->kv_q8, pos_dev,
                    static_cast<float *>(rs.partial_buf.ptr), partial_row_floats(r), o_q8, M, is_swa ? swa : glb,
                    sh.q_head_start, sh.q_head_count, cfg.n_head, cfg.n_head_kv,
                    cap, is_swa ? cfg.swa_window : 0);
                mark(is_swa ? prof::kSwaAttn : prof::kGlobalAttn);

                require(gemv(lw.wo, o_q8, proj, dim, q_dim), "verify wo GEMV unavailable");
                mark(prof::kWo);

                reduce_post_norm(static_cast<const float *>(lw.attn_post_norm),
                                 static_cast<const float *>(lw.ffn_norm), prof::kAttnAllReduce);

                if (!lw.q4_glu) rw.glu(s, lw, xq8, ffn_q8, M, ff_dim, dim);
                else launch_gemv_gate_up_swiglu_q8_1_q4k(s, lw.ffn_gate, lw.ffn_up, xq8, ffn_q8, ff_dim, dim, M);
                mark(prof::kFfnNormGateUp);

                require(gemv(lw.ffn_down, ffn_q8, proj, dim, ff_dim), "verify ffn_down GEMV unavailable");
                mark(prof::kFfnDown);

                const float * next_w = (il + 1 < cfg.n_layers)
                    ? static_cast<const float *>(rw.layers[il + 1].attn_norm)
                    : static_cast<const float *>(rw.output_norm);
                reduce_post_norm(static_cast<const float *>(lw.ffn_post_norm), next_w, prof::kFfnAllReduce);
                if (taps) dfl_tap(s, il, x, taps, tap_m0, M);
                if (!fused) mark(il + 1 < cfg.n_layers ? prof::kAttnNormQkv : prof::kLmHead);
            }

            // LM head for all rows in one weight pass (two for M > 4 without wide GEMV), then batched softcap + argmax into dec_out[0..M).
            auto * logits = static_cast<float *>(rs.logits_buf.ptr);
            auto * outs = static_cast<rdna4::runtime::SingleTransferDecodeOut *>(rs.dec_out.ptr);
            require(gemv(rw.output, xq8, logits, sh.vocab_count, dim), "verify LM-head GEMV unavailable");
            launch_scale_softcap_argmax_rows(
                s, logits, sh.vocab_count, sh.vocab_start,
                cfg.logit_scale, cfg.final_logit_softcap,
                static_cast<ArgmaxScratch *>(rs.argmax_scratch.ptr), outs, M);
            hip_require(rdna4::runtime::copy_pinned(rs.h_out, outs, static_cast<size_t>(M) * sizeof(rdna4::runtime::SingleTransferDecodeOut),
                                       hipMemcpyDeviceToHost, s), "copy verify outs");
            if (want_logits) {   // sampled rounds: the argmax launches above left scaled, soft-capped logits
                require(rs.h_logits != nullptr, "no host storage for verify logits");
                hip_require(rdna4::runtime::copy_pinned(rs.h_logits, logits,
                                           static_cast<size_t>(M) * static_cast<size_t>(sh.vocab_count) * sizeof(float),
                                           hipMemcpyDeviceToHost, s), "copy verify logits");
            }
            mark(prof::kLmHead);
            const auto t_enqueued = prof_ ? prof::Clock::now() : prof::Clock::time_point{};
            hip_require(prof_ ? hipStreamSynchronize(s) : rs.done.finish(s), "sync verify rows");
            if (prof_) prof_->host_split(r, t_begin, t_lookup, t_enqueued, prof::Clock::now());
        };

        if (n_ranks == 1) {
            worker(0);
        } else {
            pool_->run(worker);
            int tout_r = 0, tout_t = 0;
            require(!ar_ring_.had_timeout(tout_r, tout_t), "TP2 AllReduce timeout in verify");
        }
        for (int32_t m = 0; m < M; ++m) {
            const auto merged = (n_ranks == 1) ? rs_[0].h_out[m] : rdna4::runtime::merge_argmax(rs_[0].h_out[m], rs_[1].h_out[m]);
            require(merged.nonfinite == 0, "nonfinite verify logits");
            verify_argmax[m] = merged.argmax_id;
        }
    }

    // ---- DFlash-2 drafter (all no-ops / never called when model_->dfl is null) ----

    float * dfl_taps(int r) const {
        return (dfl_ && r == dfl_->rank) ? static_cast<float *>(dfl_->taps.ptr) : nullptr;
    }

    // Layer il's output rows x[m0, M) -> taps rows [m0, M), at the layer's column of the concatenated fc input
    // (layers that feed no tap: nothing). Runs on the drafter rank's stream right after the layer's FFN post-norm.
    void dfl_tap(hipStream_t s, int32_t il, const float * x, float * taps, int32_t m0, int32_t M) const {
        const int slot = model_->dfl->tap_slot[static_cast<size_t>(il)];
        if (slot < 0 || M <= m0) return;
        const int32_t dim = model_->cfg.n_embd;
        const size_t fc_in = static_cast<size_t>(model_->dfl->cfg.fc_in());
        launch_dfl_copy_rows(s, x + static_cast<size_t>(m0) * dim, static_cast<size_t>(dim),
                             taps + static_cast<size_t>(m0) * fc_in + static_cast<size_t>(slot) * dim, fc_in, M - m0, dim);
    }

    void init_dflash() {
        const auto & dm = *model_->dfl;
        const auto & c = dm.cfg;
        auto d = std::make_unique<DflSession>();
        try {
            d->opt = dfl::DflashOptions::from_env(c);
            if (const char * e = std::getenv("MOFU_MUSE_DFLASH_CONF"); (!e || !*e) && verify_wide_) {
                // With 1-pass M=5..8 verify active, deeper windows do not reread Q4_K weights, so 0.25
                // wins across prose, code, and sampled chat (explicit MOFU_MUSE_DFLASH_CONF overrides).
                d->opt.conf = 0.25;
            }
        } catch (const std::invalid_argument & e) {
            throw std::runtime_error(std::string("Muse-Glimmer: ") + e.what());
        }
        d->ring = dfl::ContextRing(dfl::kRingSlots, c.window);
        d->rank = dm.rank;
        d->dev = dm.device;
        d->B = d->opt.block;
        d->tap_rows = max_batch_;
        const int dev = d->dev;
        const size_t H = static_cast<size_t>(c.n_embd), fc_in = static_cast<size_t>(c.fc_in()), R = d->tap_rows;
        const size_t B = static_cast<size_t>(d->B), kvd = static_cast<size_t>(c.kv_dim()), qd = static_cast<size_t>(c.q_dim());
        const size_t q8 = sizeof(g4::block_q8_1), ctx16 = std::min<size_t>(R, 16);
        const size_t top = B * dfl::kTopBlocks * dfl::kTopK;
        auto alloc = [&](DevBuf & b, int device, size_t bytes) { b.alloc(device, bytes); d->vram += bytes; };
        alloc(d->taps, dev, R * fc_in * sizeof(float));
        alloc(d->taps_q8, dev, ctx16 * (fc_in / 32) * q8);
        alloc(d->cx, dev, R * H * sizeof(float));
        alloc(d->cx_q8, dev, ctx16 * (H / 32) * q8);
        if (R > 16) {   // WMMA context path for prefill chunks
            alloc(d->taps_f16, dev, R * fc_in * sizeof(uint16_t));
            alloc(d->cx_f16, dev, R * H * sizeof(uint16_t));
        }
        alloc(d->ck, dev, R * kvd * sizeof(float));
        alloc(d->cv, dev, R * kvd * sizeof(float));
        alloc(d->ring_kv, dev, static_cast<size_t>(c.n_layers) * 2 * c.n_head_kv * dfl::kRingSlots * 128 * sizeof(uint16_t));
        d->args_off = align256(B * model_->embd_row_bytes);
        alloc(d->emb_rows, dev, d->args_off + sizeof(dfl::StepArgs));
        for (DevBuf * b : {&d->h, &d->xn, &d->o, &d->fn}) alloc(*b, dev, B * H * sizeof(float));
        alloc(d->dyn, dev, B * static_cast<size_t>(c.conv_proj_rows()) * sizeof(float));
        alloc(d->xc_q8, dev, B * (H / 32) * q8);
        alloc(d->ao_q8, dev, B * (qd / 32) * q8);
        alloc(d->ff_q8, dev, B * (static_cast<size_t>(c.n_ff) / 32) * q8);
        alloc(d->q, dev, B * qd * sizeof(float));
        alloc(d->qn, dev, B * qd * sizeof(float));
        for (DevBuf * b : {&d->k, &d->kn, &d->v}) alloc(*b, dev, B * kvd * sizeof(float));
        alloc(d->fn_q8, dev, B * (H / 32) * q8);
        alloc(d->gate, dev, B * static_cast<size_t>(c.selector_rank) * sizeof(float));
        alloc(d->logits, dev, B * static_cast<size_t>(model_->tp.rank[d->rank].vocab_count) * sizeof(float));
        alloc(d->top_val, dev, top * sizeof(float));
        alloc(d->top_id, dev, top * sizeof(int32_t));
        if (model_->tp.n_ranks == 2) {
            const int r0 = 1 - d->rank;
            d->dev0 = model_->devs[r0];
            alloc(d->fn_q8_0, d->dev0, B * (H / 32) * q8);
            alloc(d->logits0, d->dev0, B * static_cast<size_t>(model_->tp.rank[r0].vocab_count) * sizeof(float));
            alloc(d->top_val0, d->dev0, top * sizeof(float));
            alloc(d->top_id0, d->dev0, top * sizeof(int32_t));
        }
        hip_require(hipSetDevice(dev), "set device");
        hip_require(hipEventCreateWithFlags(&d->ev_fn, hipEventDisableTiming), "create DFlash-2 event");
        hip_require(hipHostMalloc(reinterpret_cast<void **>(&d->h_emb), d->args_off + sizeof(dfl::StepArgs)), "host DFlash-2 rows");
        if (model_->tp.n_ranks == 2 && d->opt.head_spin) {
            hip_require(hipHostMalloc(reinterpret_cast<void **>(&d->hand_host), 2 * sizeof(int), hipHostMallocMapped),
                        "host DFlash-2 hand-off flag");
            d->hand_host[0] = d->hand_host[1] = 0;
            hip_require(hipHostGetDevicePointer(reinterpret_cast<void **>(&d->hand_dev), d->hand_host, 0), "map DFlash-2 hand-off flag");
        }
        hip_require(hipHostMalloc(reinterpret_cast<void **>(&d->h_fnq8), B * (H / 32) * q8), "host DFlash-2 head input");
        hip_require(hipHostMalloc(reinterpret_cast<void **>(&d->h_gate), B * static_cast<size_t>(c.selector_rank) * sizeof(float)),
                    "host DFlash-2 selector gate");
        for (int r = 0; r < 2; ++r) {
            hip_require(hipHostMalloc(reinterpret_cast<void **>(&d->h_val[r]), top * sizeof(float)), "host DFlash-2 candidates");
            hip_require(hipHostMalloc(reinterpret_cast<void **>(&d->h_id[r]), top * sizeof(int32_t)), "host DFlash-2 candidates");
        }
        std::string layers;
        for (int k = 0; k < c.n_taps(); ++k) layers += (k ? "," : "") + std::to_string(c.tap_after_layer(k));
        std::fprintf(stderr, "[mofu] muse-glimmer: DFlash-2 drafter rank=%d gpu=%d block=%d max_drafts=%d conf=%.2f selector=%s "
                             "graph=%s head-handoff=%s taps after layers [%s], session scratch %.1f MiB\n",
                     d->rank, d->dev, d->B, d->opt.max_drafts(), d->opt.conf, d->opt.selector ? "on" : "off (head argmax)",
                     d->opt.graph ? "on" : "off", model_->tp.n_ranks == 2 ? (d->hand_dev ? "gpu-spin" : "host-event") : "n/a",
                     layers.c_str(), double(d->vram) / (1024.0 * 1024.0));
        dfl_ = std::move(d);
    }

    // Committed rows [pos0, pos0 + n) whose taps sit in taps rows [row0, row0 + n): fc -> hidden norm -> per layer
    // K (k_norm + RoPE) / V into ring slot pos % kRingSlots. Queued on the drafter rank's stream behind the forward
    // that wrote the taps; the next forward / draft on that stream sees it done.
    void dfl_context(uint32_t pos0, int32_t n, int32_t row0) {
        if (!dfl_ || n <= 0) return;
        auto & d = *dfl_;
        const auto & dm = *model_->dfl;
        const auto & c = dm.cfg;
        require(row0 >= 0 && static_cast<uint32_t>(row0 + n) <= d.tap_rows, "DFlash-2 context rows outside the taps buffer");
        hipStream_t s = rs_[d.rank].stream;
        hip_require(hipSetDevice(d.dev), "set device");
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t H = c.n_embd, fc_in = c.fc_in(), kvd = c.kv_dim();
        auto * taps = static_cast<const float *>(d.taps.ptr);
        auto * cx = static_cast<float *>(d.cx.ptr);
        auto * ck = static_cast<float *>(d.ck.ptr);
        auto * cv = static_cast<float *>(d.cv.ptr);
        auto * taps_q8 = static_cast<g4::block_q8_1 *>(d.taps_q8.ptr);
        auto * cx_q8 = static_cast<g4::block_q8_1 *>(d.cx_q8.ptr);
        const bool wmma = d.taps_f16.ptr != nullptr;
        for (int32_t done = 0; done < n;) {
            const int32_t left = n - done;
            const int32_t mc = (wmma && left > 16) ? left : std::min<int32_t>(left, 16);
            const float * tp = taps + static_cast<size_t>(row0 + done) * fc_in;
            const int32_t p = static_cast<int32_t>(pos0) + done;
            if (mc <= 16) {
                launch_dfl_quant_q8_1(s, tp, taps_q8, mc, fc_in);
                require(dfl_gemv(s, dm, dm.fc, taps_q8, cx, mc, H, fc_in), "DFlash-2 fc GEMV rejected");
                launch_dfl_rms_norm(s, cx, dm.enc_norm, nullptr, cx_q8, nullptr, mc, H, c.eps);
                for (int l = 0; l < c.n_layers; ++l) {
                    const auto & L = dm.layers[static_cast<size_t>(l)];
                    const Q4KGemvSeg kv_segs[2] = {{L.wk, ck, kvd}, {L.wv, cv, kvd}};
                    require((!dm.blocks && launch_dfl_gemv_q4k_multi(s, kv_segs, 2, cx_q8, mc, H)) ||
                                (dfl_gemv(s, dm, L.wk, cx_q8, ck, mc, kvd, H) &&
                                 dfl_gemv(s, dm, L.wv, cx_q8, cv, mc, kvd, H)),
                            "DFlash-2 context K/V GEMV rejected");
                    launch_dfl_ctx_kv_ring(s, ck, cv, L.k_norm, d.ring_k(l, c), d.ring_v(l, c), mc, c.n_head_kv, dfl::kRingSlots, p,
                                           c.rope_base, c.eps);
                }
            } else {
                auto * tf = static_cast<uint16_t *>(d.taps_f16.ptr);
                auto * cf = static_cast<uint16_t *>(d.cx_f16.ptr);
                launch_dfl_to_f16(s, tp, tf, static_cast<int64_t>(mc) * fc_in);
                require(dfl_gemm(s, dm, dm.fc, tf, cx, mc, H, fc_in), "DFlash-2 fc GEMM rejected");
                launch_dfl_rms_norm(s, cx, dm.enc_norm, nullptr, nullptr, cf, mc, H, c.eps);
                for (int l = 0; l < c.n_layers; ++l) {
                    const auto & L = dm.layers[static_cast<size_t>(l)];
                    const Q4KGemmSeg segs[2] = {{L.wk, ck, kvd}, {L.wv, cv, kvd}};
                    if (dm.blocks || !launch_gemm_wmma_q4k_f16x_multi(s, segs, 2, cf, mc, H))
                        require(dfl_gemm(s, dm, L.wk, cf, ck, mc, kvd, H) && dfl_gemm(s, dm, L.wv, cf, cv, mc, kvd, H),
                                "DFlash-2 context K/V GEMM rejected");
                    launch_dfl_ctx_kv_ring(s, ck, cv, L.k_norm, d.ring_k(l, c), d.ring_v(l, c), mc, c.n_head_kv, dfl::kRingSlots, p,
                                           c.rope_base, c.eps);
                }
            }
            d.ring.commit(p, mc);
            done += mc;
        }
        d.ctx_rows += static_cast<uint64_t>(n);
        ++d.ctx_calls;
        if (prof_) hip_require(hipStreamSynchronize(s), "sync DFlash-2 context");   // attribute the GPU time when profiling
        d.ms_ctx += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Drafter body on the drafter rank's stream: embedding dequant -> every layer -> output norm (fn, fn_q8). Reads
    // the round's (s, lo, hi) from the device StepArgs, so the identical sequence is captured once as a HIP graph.
    void emit_dfl_body(hipStream_t s, int B) {
        auto & d = *dfl_;
        const auto & dm = *model_->dfl;
        const auto & c = dm.cfg;
        const int32_t H = c.n_embd, qd = c.q_dim(), kvd = c.kv_dim(), cpr = c.conv_proj_rows(), ff = c.n_ff;
        const int32_t * args = d.args_dev();
        auto * h = static_cast<float *>(d.h.ptr);
        auto * xn = static_cast<float *>(d.xn.ptr);
        auto * o = static_cast<float *>(d.o.ptr);
        auto * fn = static_cast<float *>(d.fn.ptr);
        auto * dyn = static_cast<float *>(d.dyn.ptr);
        auto * xc_q8 = static_cast<g4::block_q8_1 *>(d.xc_q8.ptr);
        auto * ao_q8 = static_cast<g4::block_q8_1 *>(d.ao_q8.ptr);
        auto * ff_q8 = static_cast<g4::block_q8_1 *>(d.ff_q8.ptr);
        auto * q = static_cast<float *>(d.q.ptr);
        auto * qn = static_cast<float *>(d.qn.ptr);
        auto * k = static_cast<float *>(d.k.ptr);
        auto * kn = static_cast<float *>(d.kn.ptr);
        auto * v = static_cast<float *>(d.v.ptr);
        auto * fn_q8 = static_cast<g4::block_q8_1 *>(d.fn_q8.ptr);
        if (model_->blocks)
            g4::launch_block_embed(s, model_->embd_type, d.emb_rows.ptr, 0, B, H, static_cast<const int32_t *>(rs_[d.rank].tok_dev.ptr), B, 1.0f, h);
        else launch_dfl_dequant_q4k_rows(s, d.emb_rows.ptr, h, B, H);
        for (int l = 0; l < c.n_layers; ++l) {
            const auto & L = dm.layers[static_cast<size_t>(l)];
            // attention half: norm -> conv (side 0) -> q / k / v -> q/k norm + rope -> attention -> wo -> conv (side 1) + residual
            launch_dfl_rms_norm(s, h, L.attn_norm, xn, nullptr, nullptr, B, H, c.eps);
            require(launch_dfl_gemv_bf16(s, L.attn_conv_proj, xn, dyn, B, cpr, H), "DFlash-2 conv_proj GEMV rejected");
            launch_dfl_conv(s, xn, dyn, cpr, L.attn_conv_base, 0, nullptr, nullptr, xc_q8, B, H, c.conv_group);
            const Q4KGemvSeg qkv_segs[3] = {{L.wq, q, qd}, {L.wk, k, kvd}, {L.wv, v, kvd}};
            require((!dm.blocks && launch_dfl_gemv_q4k_multi(s, qkv_segs, 3, xc_q8, B, H)) ||
                        (dfl_gemv(s, dm, L.wq, xc_q8, q, B, qd, H) &&
                         dfl_gemv(s, dm, L.wk, xc_q8, k, B, kvd, H) &&
                         dfl_gemv(s, dm, L.wv, xc_q8, v, B, kvd, H)),
                    "DFlash-2 q/k/v GEMV rejected");
            launch_dfl_head_norm_rope(s, q, L.q_norm, qn, B, c.n_head, 0, c.rope_base, c.eps, args);
            launch_dfl_head_norm_rope(s, k, L.k_norm, kn, B, c.n_head_kv, 0, c.rope_base, c.eps, args);
            launch_dfl_attention(s, qn, d.ring_k(l, c), d.ring_v(l, c), kn, v, ao_q8, B, c.n_head, c.n_head_kv, dfl::kRingSlots,
                                 c.window, 0, 0, 0, args);
            require(dfl_gemv(s, dm, L.wo, ao_q8, o, B, H, qd), "DFlash-2 wo GEMV rejected");
            launch_dfl_conv(s, o, dyn, cpr, L.attn_conv_base, 1, h, h, nullptr, B, H, c.conv_group);
            // FFN half: norm -> conv (side 0) -> gate / up / SiLU (ONE weight pass for all B rows) -> down -> conv (side 1) + residual
            launch_dfl_rms_norm(s, h, L.ffn_norm, xn, nullptr, nullptr, B, H, c.eps);
            require(launch_dfl_gemv_bf16(s, L.ffn_conv_proj, xn, dyn, B, cpr, H), "DFlash-2 conv_proj GEMV rejected");
            launch_dfl_conv(s, xn, dyn, cpr, L.ffn_conv_base, 0, nullptr, nullptr, xc_q8, B, H, c.conv_group);
            dfl_gate_up(s, dm, L.gate, L.up, xc_q8, ff_q8, ff, H, B);
            require(dfl_gemv(s, dm, L.down, ff_q8, o, B, H, ff), "DFlash-2 down GEMV rejected");
            launch_dfl_conv(s, o, dyn, cpr, L.ffn_conv_base, 1, h, h, nullptr, B, H, c.conv_group);
        }
        launch_dfl_rms_norm(s, h, dm.out_norm, fn, fn_q8, nullptr, B, H, c.eps);
    }

    // The block for the pending `anchor` at position s_pos (ring rows < s_pos as context): up to `nd` drafts and
    // their selector probabilities; returns how many were made.
    //
    // TP2 timeline (head hand-off on the GPU, the default): the other rank's stream gets [wait flag == token -> H2D
    // head rows -> head + top-k -> D2H] BEFORE the drafter body is launched, so its head starts the moment the
    // drafter's stream has copied the rows out and raised the flag; the host only waits once, at the end.
    int dfl_draft(int32_t anchor, uint32_t s_pos, int B, int nd, int32_t * drafts, float * probs) {
        auto & d = *dfl_;
        const auto & dm = *model_->dfl;
        const auto & c = dm.cfg;
        nd = std::min(nd, B - 1);
        if (nd <= 0) return 0;
        require(anchor >= 0 && anchor < model_->cfg.n_vocab, "DFlash-2 anchor token out of range");
        require(B <= kMaxGateUpRows, "DFlash-2 block exceeds the fused gate/up rows");
        const int dr = d.rank;
        const int32_t H = c.n_embd;
        const size_t nbH = static_cast<size_t>(H) / 32, q8 = sizeof(g4::block_q8_1);
        const size_t top = static_cast<size_t>(dfl::kTopBlocks) * dfl::kTopK;
        hipStream_t s = rs_[dr].stream;
        const bool tp2 = model_->tp.n_ranks == 2;
        const int r0 = 1 - dr;
        hipStream_t s0 = tp2 ? rs_[r0].stream : nullptr;
        const bool spin = tp2 && d.hand_dev != nullptr;
        const bool timing = prof_ != nullptr;
        if (timing) ensure_dfl_events();

        auto * fn = static_cast<float *>(d.fn.ptr);
        const g4::block_q8_1 * fq = static_cast<const g4::block_q8_1 *>(d.fn_q8.ptr) + nbH;
        const size_t fq_bytes = static_cast<size_t>(nd) * nbH * q8;
        auto head = [&](int r, hipStream_t st, const g4::block_q8_1 * x, float * logits, float * tv, int32_t * ti) {
            const auto & sh = model_->tp.rank[r];
            const auto & rw = model_->ranks[r];
            if (!rw.q4_output) rw.rows(st, {{rw.output, {logits, sh.vocab_count}}}, x, nd, H);
            else require(launch_dfl_gemv_q4k(st, rw.output, x, logits, nd, sh.vocab_count, H), "DFlash-2 head GEMV rejected");
            launch_dfl_topk_partial(st, logits, nd, sh.vocab_count, sh.vocab_start, tv, ti);
            hip_require(rdna4::runtime::copy_pinned(d.h_val[r], tv, static_cast<size_t>(nd) * top * sizeof(float), hipMemcpyDeviceToHost, st),
                        "copy DFlash-2 candidates");
            hip_require(rdna4::runtime::copy_pinned(d.h_id[r], ti, static_cast<size_t>(nd) * top * sizeof(int32_t), hipMemcpyDeviceToHost, st),
                        "copy DFlash-2 candidates");
        };
        auto head_other = [&] {   // the other TP2 rank's shard (rows from pinned host memory)
            hip_require(rdna4::runtime::copy_pinned(d.fn_q8_0.ptr, d.h_fnq8, fq_bytes, hipMemcpyHostToDevice, s0), "copy DFlash-2 head rows");
            head(r0, s0, static_cast<const g4::block_q8_1 *>(d.fn_q8_0.ptr), static_cast<float *>(d.logits0.ptr),
                 static_cast<float *>(d.top_val0.ptr), static_cast<int32_t *>(d.top_id0.ptr));
        };

        int token = 0;
        if (spin) {
            d.token = d.token >= 0x3fffffff ? 1 : d.token + 1;   // the flag compares for equality: wrap is harmless
            token = d.token;
        }
        try {
            if (spin) {
                hip_require(hipSetDevice(d.dev0), "set device");
                launch_dfl_wait(s0, d.hand_dev, token, d.hand_dev + 1, ar_ring_.timeout_ticks[r0]);
                if (timing) hip_require(hipEventRecord(d.pe0[0], s0), "record DFlash-2 event");
                head_other();
                if (timing) hip_require(hipEventRecord(d.pe0[1], s0), "record DFlash-2 event");
            }
            hip_require(hipSetDevice(d.dev), "set device");
            // block rows: embd[anchor], embd[mask] x (B - 1) (raw Q4_K rows from Muse's host token_embd) + the round's StepArgs
            const size_t row_b = model_->embd_row_bytes;
            const uint8_t * emb = model_->host_tok_embd.data();
            std::memcpy(d.h_emb, emb + static_cast<size_t>(anchor) * row_b, row_b);
            for (int i = 1; i < B; ++i)
                std::memcpy(d.h_emb + static_cast<size_t>(i) * row_b, emb + static_cast<size_t>(c.mask_token) * row_b, row_b);
            if (!d.ring.complete(s_pos)) ++d.cold_drafts;
            const dfl::StepArgs sa = dfl::make_step_args(d.ring, s_pos);
            std::memcpy(d.h_emb + d.args_off, &sa, sizeof sa);
            hip_require(rdna4::runtime::copy_pinned(d.emb_rows.ptr, d.h_emb, d.args_off + sizeof sa, hipMemcpyHostToDevice, s), "copy DFlash-2 rows");
            if (timing) hip_require(hipEventRecord(d.pe[0], s), "record DFlash-2 event");

            hipGraphExec_t exec = nullptr;
            if (d.opt.graph && !d.graph_failed) {
                auto & graph = B == d.B ? d.graph : d.short_graph;
                if (!graph) {
                    graph = rdna4::runtime::capture_graph(s, [&] { emit_dfl_body(s, B); });
                    if (!graph) {
                        d.graph_failed = true;
                        std::fprintf(stderr, "[mofu] muse-glimmer: DFlash-2 drafter graph capture failed; using eager launches\n");
                    }
                }
                exec = graph;
            }
            if (exec) hip_require(hipGraphLaunch(exec, s), "DFlash-2 graph launch");
            else emit_dfl_body(s, B);
            if (timing) hip_require(hipEventRecord(d.pe[1], s), "record DFlash-2 event");

            // head + top-k over rows 1 .. nd: the drafter rank's vocabulary shard here, the other TP2 rank's shard there
            // (its input rows travel through pinned host memory while this rank's selector and head run)
            if (tp2) {
                hip_require(rdna4::runtime::copy_pinned(d.h_fnq8, fq, fq_bytes, hipMemcpyDeviceToHost, s), "copy DFlash-2 head rows");
                if (spin) launch_dfl_signal(s, d.hand_dev, token);
                else hip_require(hipEventRecord(d.ev_fn, s), "record DFlash-2 event");
            }
            if (d.opt.selector) {
                require(launch_dfl_gemv_bf16(s, dm.sel_hidden, fn + H, static_cast<float *>(d.gate.ptr), nd, c.selector_rank, H),
                        "DFlash-2 selector GEMV rejected");
                hip_require(rdna4::runtime::copy_pinned(d.h_gate, d.gate.ptr, static_cast<size_t>(nd) * c.selector_rank * sizeof(float),
                                           hipMemcpyDeviceToHost, s), "copy DFlash-2 selector gate");
            }
            if (timing) hip_require(hipEventRecord(d.pe[2], s), "record DFlash-2 event");
            head(dr, s, fq, static_cast<float *>(d.logits.ptr), static_cast<float *>(d.top_val.ptr), static_cast<int32_t *>(d.top_id.ptr));
            if (timing) hip_require(hipEventRecord(d.pe[3], s), "record DFlash-2 event");
            if (tp2 && !spin) {
                hip_require(hipEventSynchronize(d.ev_fn), "wait DFlash-2 head rows");
                hip_require(hipSetDevice(d.dev0), "set device");
                if (timing) hip_require(hipEventRecord(d.pe0[0], s0), "record DFlash-2 event");
                head_other();
                if (timing) hip_require(hipEventRecord(d.pe0[1], s0), "record DFlash-2 event");
                hip_require(hipSetDevice(d.dev), "set device");
            }
        } catch (...) {
            // release the other rank's waiting kernel (it then works on stale rows; nothing reads its output)
            if (spin) __atomic_store_n(&d.hand_host[0], token, __ATOMIC_RELEASE);
            throw;
        }
        rs_[dr].done.arm(s);
        if (tp2) {
            hip_require(hipSetDevice(d.dev0), "set device");
            hip_require(timing ? hipStreamSynchronize(s0) : rs_[r0].done.finish(s0), "sync DFlash-2 head");
            hip_require(hipSetDevice(d.dev), "set device");
        }
        hip_require(timing ? hipStreamSynchronize(s) : rs_[dr].done.wait(s), "sync DFlash-2 draft");
        if (spin && __atomic_load_n(&d.hand_host[1], __ATOMIC_ACQUIRE) != 0)
            throw std::runtime_error("Muse-Glimmer: DFlash-2 head hand-off timed out on rank " + std::to_string(r0));
        const auto t_host = std::chrono::steady_clock::now();
        if (timing) {
            float ms[4] = {};
            hip_require(hipEventElapsedTime(&ms[0], d.pe[0], d.pe[1]), "DFlash-2 event time");
            hip_require(hipEventElapsedTime(&ms[1], d.pe[1], d.pe[2]), "DFlash-2 event time");
            hip_require(hipEventElapsedTime(&ms[2], d.pe[2], d.pe[3]), "DFlash-2 event time");
            if (tp2) hip_require(hipEventElapsedTime(&ms[3], d.pe0[0], d.pe0[1]), "DFlash-2 event time");
            d.ms_body += ms[0];
            d.ms_sel += ms[1];
            d.ms_head += ms[2];
            d.ms_head0 += ms[3];
            ++d.timed_rounds;
        }

        // host: merge the shards' candidates per row, then the selector walk
        std::array<dfl::Cand, static_cast<size_t>(dfl::kMaxBlock) * dfl::kTopK> cands{};
        std::vector<dfl::Cand> pool;
        pool.reserve(2 * top);
        for (int i = 0; i < nd; ++i) {
            pool.clear();
            for (int r = 0; r < model_->tp.n_ranks; ++r)
                for (size_t j = 0; j < top; ++j)
                    pool.push_back(dfl::Cand{d.h_val[r][static_cast<size_t>(i) * top + j], d.h_id[r][static_cast<size_t>(i) * top + j]});
            dfl::topk_merge(pool, dfl::kTopK, cands.data() + static_cast<size_t>(i) * dfl::kTopK);
        }
        const int rank = c.selector_rank;
        const dfl::RowFn pred = [&dm, rank](int32_t t) { return dm.sel_pred.data() + static_cast<size_t>(t) * rank; };
        const dfl::RowFn succ = [&dm, rank](int32_t t) { return dm.sel_succ.data() + static_cast<size_t>(t) * rank; };
        const int made = dfl::selector_walk(anchor, nd, dfl::kTopK, rank, cands.data(), d.h_gate, pred, succ, d.opt.selector, drafts, probs);
        if (timing) d.ms_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_host).count();
        return made;
    }

    // MOFU_MUSE_PROFILE only: timing events for the drafter sub-stages (created on first use, on their devices).
    void ensure_dfl_events() {
        auto & d = *dfl_;
        if (d.pe[0]) return;
        hip_require(hipSetDevice(d.dev), "set device");
        for (hipEvent_t & e : d.pe) hip_require(hipEventCreate(&e), "create DFlash-2 profile event");
        if (d.dev0 >= 0) {
            hip_require(hipSetDevice(d.dev0), "set device");
            for (hipEvent_t & e : d.pe0) hip_require(hipEventCreate(&e), "create DFlash-2 profile event");
        }
        hip_require(hipSetDevice(d.dev), "set device");
    }

    std::shared_ptr<ModelState> model_;
    uint32_t context_ = 4096;
    uint32_t max_batch_ = 512;
    uint32_t pos_ = 0;
    rdna4::PrefixLedger ledger_;
    std::vector<rdna4::ImageInput> images_;
    bool fused_ffn_ = true;
    bool fp8_ = false;                            // MOFU_MUSE_FP8 prefill (see the constructor)
    static constexpr int32_t kFp8MinRows = kMuseFp8MinRows;
    bool use_graph_ = true;
    bool graph_env_ = true;
    bool ar_fused_ = false;
    bool ar_wide_ = true;
    bool ar_duplex_ = false;
    bool prefill_pipe_ = false;
    int pipe_parts_ = 2, pipe_ar_blocks_ = 3;
    bool verify_rows_ = true;
    bool verify_wide_ = env_flag("MOFU_MUSE_VERIFY_WIDE", true);
    bool adaptive_window_ = env_flag("MOFU_MUSE_DFLASH_ADAPTIVE", false) &&
                            !std::getenv("MOFU_MUSE_DFLASH_CONF") && !std::getenv("MOFU_MUSE_DFLASH_BLOCK");
    rdna4::detail::DraftWindow window_policy_;
    int32_t split_mul_ = 1;
    uint32_t rows_cap_ = 4;          // verify rows of the decode-kernel path (8 with the DFlash-2 drafter)
    double draft_ms_ = 0.0, verify_ms_ = 0.0;
    std::vector<float> row_logits_;          // one full-vocabulary row (sampled rounds)
    std::vector<int32_t> penalty_window_;    // repeat-penalty history of a sampled round
    RankSession rs_[2];
    std::unique_ptr<DflSession> dfl_; // null without MOFU_MUSE_DRAFT
    g4::TP2AllReduceRing ar_ring_;
    ArRing ar_[2];
    int * ar_sig_host_ = nullptr;
    std::unique_ptr<prof::Profiler> prof_; // non-null only when MOFU_MUSE_PROFILE >= 1
    std::unique_ptr<rdna4::runtime::PersistentRankPool> pool_; // declared last: joined first
};

class MuseBackend final : public rdna4::ModelBackend {
public:
    explicit MuseBackend(rdna4::MuseGlimmerOptions opts) : opts_(std::move(opts)) {}

    std::size_t vocab() const override {
        require(state_ != nullptr, "model not loaded");
        return static_cast<std::size_t>(state_->cfg.n_vocab);
    }

    int active_secondary() const override {
        return (state_ && state_->tp.n_ranks == 2) ? state_->devs[0] : -1;
    }

    void load(const rdna4::WeightIndex & index, const rdna4::ExecutionPlan &) override {
        require(!state_, "model already loaded");
        require(index.files.size() == 1, "Muse-Glimmer expects a single contiguous GGUF file");
        auto st = std::make_shared<ModelState>();
        st->opts = opts_;

        g4::GGUFFile gguf;
        std::string err;
        require(gguf.open(index.files.front().string(), err), err);
        require(gguf.get_str("general.architecture") == "muse-glimmer", "GGUF architecture is not muse-glimmer");

        auto & cfg = st->cfg;
        cfg.n_layers = static_cast<int32_t>(gguf.get_u32("muse-glimmer.block_count", 52));
        cfg.n_embd = static_cast<int32_t>(gguf.get_u32("muse-glimmer.embedding_length", 6656));
        cfg.n_ff = static_cast<int32_t>(gguf.get_u32("muse-glimmer.feed_forward_length", 19968));
        cfg.n_head = static_cast<int32_t>(gguf.get_u32("muse-glimmer.attention.head_count", 32));
        cfg.n_head_kv = static_cast<int32_t>(gguf.get_u32("muse-glimmer.attention.head_count_kv", 2));
        cfg.head_dim = static_cast<int32_t>(gguf.get_u32("muse-glimmer.attention.key_length", 128));
        cfg.swa_window = static_cast<int32_t>(gguf.get_u32("muse-glimmer.attention.sliding_window", 2048));
        cfg.rms_eps = gguf.get_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.post_norm_eps = 1e-8f;
        cfg.rope_freq_base = gguf.get_f32("muse-glimmer.rope.freq_base", 500000.0f);
        cfg.logit_scale = gguf.get_f32("muse-glimmer.logit_scale", 0.1961161345243454f);
        cfg.final_logit_softcap = gguf.get_f32("muse-glimmer.final_logit_softcapping", 20.0f);

        const auto * embd_info = gguf.find_tensor("token_embd.weight");
        require(embd_info != nullptr, "missing token_embd.weight");
        cfg.n_vocab = static_cast<int32_t>(embd_info->ne[1]);
        require(cfg.head_dim == 128 && (cfg.n_embd % 256) == 0 && (cfg.n_ff % 256) == 0,
                "unsupported Muse-Glimmer tensor geometry");

        const auto swa_arr = gguf.get_bool_arr("muse-glimmer.attention.sliding_window_pattern");
        cfg.is_swa.resize(cfg.n_layers);
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            cfg.is_swa[il] = (il < static_cast<int32_t>(swa_arr.size())) ? (swa_arr[il] ? 1 : 0)
                                                                         : (((il + 1) % 4 != 0) ? 1 : 0);
        }

        const bool tp2 = opts_.tp2 && opts_.dev_small >= 0 && opts_.dev_large >= 0 && opts_.dev_small != opts_.dev_large;
        if (tp2) {
            // MOFU_MUSE_Q_HEADS0 (even, 2..n_head-2) / MOFU_MUSE_FF0 (multiple of 256) pin rank 0's attention and
            // FFN shares for A/B sweeps; unset keeps the derived independent split (attention 8/24, FFN 6400).
            const int32_t q0_env = env_int("MOFU_MUSE_Q_HEADS0", 0);
            const int32_t ff0_env = env_int("MOFU_MUSE_FF0", 0);
            require(q0_env <= 0 || MuseTPPlan::valid_q_heads0(cfg, q0_env),
                    "MOFU_MUSE_Q_HEADS0 must be even and in [2, n_head - 2] (wo shards on 256-column Q4_K superblocks)");
            require(ff0_env <= 0 || MuseTPPlan::valid_ff0(cfg, ff0_env),
                    "MOFU_MUSE_FF0 must be a multiple of 256 in [256, n_ff - 256]");
            st->tp = MuseTPPlan::make_tp2(cfg, opts_.ratio_small, q0_env, ff0_env);
            st->devs[0] = opts_.dev_small;
            st->devs[1] = opts_.dev_large;
        } else {
            st->tp = MuseTPPlan::make_single(cfg);
            st->devs[0] = opts_.dev_large >= 0 ? opts_.dev_large : opts_.inference.primary;
            st->devs[1] = -1;
        }

        // DFlash-2 drafter (MOFU_MUSE_DRAFT, set by --draft): opened and validated before any upload, so a wrong file
        // or a shortfall fails fast. Resident on the last rank (TP2: the large GPU, zero PCIe traffic in the draft pass).
        g4::GGUFFile dfl_gguf;
        size_t dfl_bytes = 0;
        if (const char * dp = std::getenv("MOFU_MUSE_DRAFT"); dp && *dp) {
            st->dfl = dfl_open(dp, cfg, dfl_gguf, dfl_bytes);
            st->dfl->rank = st->tp.n_ranks - 1;
            st->dfl->device = st->devs[st->dfl->rank];
        }

        // Pre-allocation VRAM budget check (never silently spill to WDDM shared memory)
        st->kv_q8 = rdna4::kvq8::enabled("MOFU_MUSE_KV_Q8");
        const uint32_t eff_batch = std::max(1u, std::min(opts_.max_batch, opts_.inference.context));
        const uint32_t sess_batch = tp2 ? eff_batch : std::min(eff_batch, single_gpu_batch_cap());
        const Bytes kv_b = kv_bytes_for_context(cfg, opts_.inference.context, sess_batch, st->kv_q8);
        std::fprintf(stderr, "[mofu] muse-glimmer: KV cache %s, %.2f GiB per GPU at context %u\n",
                     st->kv_q8 ? "Q8_0" : "FP16", double(kv_b) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<unsigned>(opts_.inference.context));
        const Bytes scratch_b = 32 * MiB + Bytes(sess_batch) * scratch_per_batch_token();
        constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
        for (int r = 0; r < st->tp.n_ranks; ++r) {
            Bytes need = rank_weight_bytes(gguf, cfg, st->tp.rank[r]) + kv_b + scratch_b;
            Bytes dfl_need = 0;
            if (st->dfl) {
                if (r == st->dfl->rank)
                    dfl_need = Bytes(dfl_bytes) + dfl_session_bytes(st->dfl->cfg, sess_batch, st->tp.rank[r].vocab_count);
                else   // the other TP2 rank's head share: logits + candidates of one block
                    dfl_need = Bytes(dfl::kMaxBlock) * (Bytes(st->tp.rank[r].vocab_count) * 4 + 16384) + 4 * MiB;
            }
            need += dfl_need;
            const Bytes res = (tp2 && r == 0) ? opts_.vram_reserve_small : opts_.vram_reserve_large;
            const Bytes avail = available_vram_for_device(st->devs[r], res);
            if (avail > 0 && need > avail) {
                char msg[512];
                if (dfl_need && r == st->dfl->rank)
                    std::snprintf(msg, sizeof(msg),
                                  "GPU %d needs %.2f GiB (weights+KV+scratch %.2f GiB + DFlash-2 drafter %.2f GiB resident + %.2f GiB "
                                  "session), available %.2f GiB (short by %.2f GiB). Beside a Q4_K target the drafter does not fit "
                                  "one 16 GB card: use a smaller target (Q3_K), Dual TP2 (--secondary) or drop --draft",
                                  st->devs[r], double(need) / GiB, double(need - dfl_need) / GiB, double(dfl_bytes) / GiB,
                                  double(dfl_need - Bytes(dfl_bytes)) / GiB, double(avail) / GiB, double(need - avail) / GiB);
                else
                    std::snprintf(msg, sizeof(msg),
                                  "GPU %d needs %.2f GiB (weights+KV+scratch%s), available %.2f GiB (short by %.2f GiB)",
                                  st->devs[r], double(need) / GiB, dfl_need ? "+DFlash-2 head share" : "",
                                  double(avail) / GiB, double(need - avail) / GiB);
                require(false, msg);
            }
        }

        // Allocate monolithic arena per rank and upload tensors
        std::vector<uint8_t> buf0, buf1;
        auto must_find = [&](const std::string & name) -> const g4::GGUFTensorInfo & {
            const auto * t = gguf.find_tensor(name);
            require(t != nullptr, "missing tensor " + name);
            return *t;
        };

        // Keep token_embd.weight (722 MiB Q4_K) in host RAM so single-16GB RX 9070 XT fits with ~700 MiB headroom!
        const auto & t_embd = must_find("token_embd.weight");
        for (const auto & t : gguf.tensors()) {
            if (t.ne[1] <= 1 || t.type == g4::GGMLType::F32) continue;
            require(g4::reads_blocks(t.type, static_cast<int32_t>(t.ne[0])), std::string("no kernel for ") + g4::ggml_type_name(t.type) + " " + t.name);
            st->blocks |= t.type != g4::GGMLType::Q4_K;
        }
        st->embd_type = t_embd.type;
        st->embd_row_bytes = g4::ggml_row_bytes(t_embd.type, cfg.n_embd);
        st->host_tok_embd.resize(t_embd.nbytes);
        require(gguf.read_tensor(t_embd, st->host_tok_embd.data()), "failed reading token_embd.weight");

        for (int r = 0; r < st->tp.n_ranks; ++r) {
            auto & rw = st->ranks[r];
            rw.device = st->devs[r];
            rw.shard = st->tp.rank[r];
            rw.layers.resize(cfg.n_layers);
            const size_t arena_bytes = rank_weight_bytes(gguf, cfg, rw.shard);
            rw.arena.alloc(rw.device, arena_bytes);
            uint8_t * cur = static_cast<uint8_t *>(rw.arena.ptr);
            auto carve = [&](size_t n) -> void * {
                void * p = cur;
                cur += align256(n);
                return p;
            };

            const auto & t_onorm = must_find("output_norm.weight");
            rw.output_norm = carve(t_onorm.nbytes);
            upload_full(gguf, t_onorm, rw.output_norm, buf0, rw.device);

            // `rows` rows of `cols` weights of a matrix in this rank's arena.
            auto place = [&](const g4::GGUFTensorInfo & t, int64_t rows, int64_t cols) {
                void * p = carve(static_cast<size_t>(rows) * g4::ggml_row_bytes(t.type, cols));
                rw.types[p] = t.type;
                return p;
            };
            const auto & t_out = must_find("output.weight");
            rw.output = place(t_out, rw.shard.vocab_count, cfg.n_embd);
            rw.q4_output = t_out.type == g4::GGMLType::Q4_K;
            upload_rows(gguf, t_out, rw.shard.vocab_start, rw.shard.vocab_count, rw.output, buf0, rw.device);

            const int64_t q_start = static_cast<int64_t>(rw.shard.q_head_start) * cfg.head_dim;
            const int64_t q_count = static_cast<int64_t>(rw.shard.q_head_count) * cfg.head_dim;
            const size_t q_row_b = g4::ggml_row_bytes(g4::GGMLType::Q4_K, cfg.n_embd);
            for (int32_t il = 0; il < cfg.n_layers; ++il) {
                auto & lw = rw.layers[il];
                const std::string p = "blk." + std::to_string(il) + ".";

                auto load_f32 = [&](const std::string & s) -> void * {
                    const auto & info = must_find(p + s);
                    void * dst = carve(info.nbytes);
                    upload_full(gguf, info, dst, buf0, rw.device);
                    return dst;
                };
                lw.attn_norm = load_f32("attn_norm.weight");
                lw.attn_post_norm = load_f32("post_attention_norm.weight");
                lw.attn_q_norm = load_f32("attn_q_norm.weight");
                lw.attn_k_norm = load_f32("attn_k_norm.weight");
                lw.ffn_norm = load_f32("ffn_norm.weight");
                lw.ffn_post_norm = load_f32("post_ffw_norm.weight");

                lw.wq = place(must_find(p + "attn_q.weight"), q_count, cfg.n_embd);
                upload_rows(gguf, must_find(p + "attn_q.weight"), q_start, q_count, lw.wq, buf0, rw.device);

                const auto & t_k = must_find(p + "attn_k.weight");
                lw.wk = place(t_k, t_k.ne[1], t_k.ne[0]);
                upload_full(gguf, t_k, lw.wk, buf0, rw.device);

                const auto & t_v = must_find(p + "attn_v.weight");
                lw.wv = place(t_v, t_v.ne[1], t_v.ne[0]);
                upload_full(gguf, t_v, lw.wv, buf0, rw.device);

                lw.wgate = place(must_find(p + "attn_gate.weight"), q_count, cfg.n_embd);
                upload_rows(gguf, must_find(p + "attn_gate.weight"), q_start, q_count, lw.wgate, buf0, rw.device);
                {
                    const auto * bq = static_cast<const uint8_t *>(lw.wq);
                    const size_t q_b = static_cast<size_t>(q_count) * q_row_b;
                    const size_t kv_b = t_k.nbytes;
                    lw.qkvg_contig = !st->blocks && t_k.type == g4::GGMLType::Q4_K && t_v.type == g4::GGMLType::Q4_K &&
                                     t_k.ne[0] == cfg.n_embd && t_v.ne[0] == cfg.n_embd &&
                                     t_k.ne[1] == static_cast<int64_t>(cfg.n_head_kv) * cfg.head_dim &&
                                     t_k.nbytes == t_v.nbytes &&
                                     static_cast<const uint8_t *>(lw.wk) == bq + q_b &&
                                     static_cast<const uint8_t *>(lw.wv) == bq + q_b + kv_b &&
                                     static_cast<const uint8_t *>(lw.wgate) == bq + q_b + 2 * kv_b;
                }

                lw.wo = place(must_find(p + "attn_output.weight"), cfg.n_embd, q_count);
                if (st->tp.n_ranks == 1) upload_full(gguf, must_find(p + "attn_output.weight"), lw.wo, buf0, rw.device);
                else upload_cols(gguf, must_find(p + "attn_output.weight"), q_start, q_count, lw.wo, buf0, buf1, rw.device);

                lw.ffn_gate = place(must_find(p + "ffn_gate.weight"), rw.shard.ff_count, cfg.n_embd);
                upload_rows(gguf, must_find(p + "ffn_gate.weight"), rw.shard.ff_start, rw.shard.ff_count, lw.ffn_gate, buf0, rw.device);

                lw.ffn_up = place(must_find(p + "ffn_up.weight"), rw.shard.ff_count, cfg.n_embd);
                upload_rows(gguf, must_find(p + "ffn_up.weight"), rw.shard.ff_start, rw.shard.ff_count, lw.ffn_up, buf0, rw.device);

                lw.ffn_down = place(must_find(p + "ffn_down.weight"), cfg.n_embd, rw.shard.ff_count);
                const auto q4 = [&](const void * w) { return rw.types.at(w) == g4::GGMLType::Q4_K; };
                lw.q4_qkvg = q4(lw.wq) && q4(lw.wk) && q4(lw.wv) && q4(lw.wgate);
                lw.q4_wo = q4(lw.wo);
                lw.q4_glu = q4(lw.ffn_gate) && q4(lw.ffn_up);
                lw.q4_down = q4(lw.ffn_down);
                if (st->tp.n_ranks == 1) upload_full(gguf, must_find(p + "ffn_down.weight"), lw.ffn_down, buf0, rw.device);
                else upload_cols(gguf, must_find(p + "ffn_down.weight"), rw.shard.ff_start, rw.shard.ff_count, lw.ffn_down, buf0, buf1, rw.device);
            }
            require(static_cast<size_t>(cur - static_cast<uint8_t *>(rw.arena.ptr)) <= arena_bytes, "arena overrun");
            std::fprintf(stderr, "[mofu] muse-glimmer: rank=%d gpu=%d weights=%.2f GiB q_heads=%d ff=%d vocab=%d\n",
                         r, rw.device, double(arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                         rw.shard.q_head_count, rw.shard.ff_count, rw.shard.vocab_count);
        }

        if (st->dfl) upload_dflash(*st->dfl, dfl_gguf, dfl_bytes, buf0);

        st->prefill_fp8 = env_flag("MOFU_MUSE_FP8", true);
        if (opts_.inference.autotune) tune_prefill(*st, *opts_.inference.autotune);
        else if (st->blocks && rdna4::env_override("MOFU_MUSE_FP8", "1", "0") == "1") // Asked for without --autotune: every format it reads.
            for (const auto type : block_formats(*st)) st->blocks_fp8 |= uint64_t(1) << unsigned(type);
        state_ = std::move(st);
    }

    // --autotune and --reproducible: FP8 E4M3 or FP16 WMMA for the prefill of a Q4_K file, timed over all layers on every
    // rank, one after the other (the session switches all products at once). Temporary buffers, freed before any session.
    // Other formats run the shared block kernels on the FP16 rows of the prefill: the block_q8_1 tiles would need
    // activation blocks of a whole chunk, which the prefill does not make, so they have no candidate here.
    void tune_prefill(ModelState & st, const rdna4::AutotuneConfig & config) {
        using namespace rdna4;
        const auto & cfg = st.cfg;
        AutotuneSession tune(config);
        if (st.blocks) return tune_blocks(st, tune);
        const uint32_t batch = std::max(1u, std::min(opts_.max_batch, opts_.inference.context));
        const int32_t M = static_cast<int32_t>(std::min<uint32_t>(st.tp.n_ranks == 2 ? batch : std::min(batch, single_gpu_batch_cap()), 256u));
        const auto & sh0 = st.tp.rank[0];
        KernelCandidate fp8, fp16;
        fp8.id = "fp8_wmma", fp8.label = "FP8 E4M3 WMMA over re-encoded Q4_K", fp8.precision = PrecisionClass::LowBit8, fp8.is_default = true;
        fp16.id = "fp16_wmma", fp16.label = "FP16 WMMA", fp16.precision = PrecisionClass::BitExact;
        if (!muse_fused_ffn() || !fp8_shapes(st) || M <= kMuseFp8MinRows) {
            fp8.eligible = false;
            fp8.ineligible_reason = st.blocks ? "the file has matrices other than Q4_K" : !muse_fused_ffn() ? "MOFU_MUSE_FUSED_FFN=0"
                                    : M <= kMuseFp8MinRows ? "prefill chunks of 16 rows or fewer" : "the TP2 split leaves odd q-head shards";
        }
        const KernelCandidate candidates[] = {fp8, fp16};
        const KernelShapeKey key{st.tp.n_ranks == 2 ? "muse_glimmer-tp2" : "muse_glimmer", OpKind::Prefill, st.blocks ? "blocks" : "Q4_K",
                                 static_cast<uint32_t>(M), static_cast<uint32_t>(sh0.ff_count), static_cast<uint32_t>(cfg.n_embd), "f16", "f32"};
        struct Scratch {
            int dev = -1;
            hipStream_t stream = nullptr;
            DevBuf x16, o16, h16, x8, o8, h8, qkvg, proj;
            std::vector<const void *> layers;
            ~Scratch() {
                if (!stream) return;
                (void)hipSetDevice(dev);
                (void)hipStreamSynchronize(stream);
                (void)hipStreamDestroy(stream);
            }
        };
        Scratch scratch[2];
        // Made at the first measurement: a cached choice, a single candidate or --autotune off allocate nothing.
        enum class Room { kNone, kReady, kFailed } room = Room::kNone;
        const auto prepare = [&] {
            if (room != Room::kNone) return room == Room::kReady;
            try {
                for (int r = 0; r < st.tp.n_ranks; ++r) {
                    auto & sc = scratch[r];
                    const auto & sh = st.tp.rank[r];
                    const size_t m = static_cast<size_t>(M), dim = cfg.n_embd, q_dim = static_cast<size_t>(sh.q_head_count) * cfg.head_dim;
                    const size_t kv_dim = static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim, ff = static_cast<size_t>(sh.ff_count);
                    const int dev = st.devs[r];
                    hip_require(hipSetDevice(dev), "set device");
                    sc.dev = dev;
                    hip_require(hipStreamCreateWithFlags(&sc.stream, hipStreamNonBlocking), "create stream");
                    for (auto [buf, bytes] : {std::pair{&sc.x16, m * dim * 2}, {&sc.o16, m * q_dim * 2}, {&sc.h16, m * ff * 2},
                                              {&sc.x8, fp8_tiles256_bytes(m, dim)}, {&sc.o8, fp8_tiles256_bytes(m, q_dim)},
                                              {&sc.h8, fp8_tiles64_bytes(m, ff)}, {&sc.qkvg, m * (2 * q_dim + 2 * kv_dim) * 4},
                                              {&sc.proj, m * dim * 4}}) {
                        buf->alloc(dev, bytes);
                        hip_require(hipMemsetAsync(buf->ptr, 0, bytes, sc.stream), "clear the autotune buffers");
                    }
                    for (const auto * buf : {&sc.x16, &sc.o16, &sc.h16})
                        hip_require(hipMemsetD16Async(buf->ptr, 0x2c00, buf->bytes / 2, sc.stream), "fill the autotune inputs");
                    std::vector<const void *> all;
                    for (const auto & lw : st.ranks[r].layers) all.push_back(&lw);
                    sc.layers = runtime::spread_layers(all, 8); // 8 layers of weights are far more than the caches hold.
                }
                room = Room::kReady;
            } catch (const std::exception & e) {
                (void)hipGetLastError(); // A failed allocation is not an error of the next launch.
                std::fprintf(stderr, "[autotune] muse_glimmer: no room to time the prefill kernels (%s); default kept\n", e.what());
                room = Room::kFailed;
            }
            return room == Room::kReady;
        };
        const auto layer = [&](int r, const LayerWeights & lw, bool eight) {
            auto & sc = scratch[r];
            const auto & sh = st.tp.rank[r];
            const int32_t dim = cfg.n_embd, q_dim = sh.q_head_count * cfg.head_dim, kv_dim = cfg.n_head_kv * cfg.head_dim, ff = sh.ff_count;
            auto * q = static_cast<float *>(sc.qkvg.ptr);
            const Q4KGemmSeg segs[4] = {{lw.wq, q, q_dim}, {lw.wk, q + static_cast<size_t>(M) * q_dim, kv_dim},
                                        {lw.wv, q + static_cast<size_t>(M) * (q_dim + kv_dim), kv_dim},
                                        {lw.wgate, q + static_cast<size_t>(M) * (q_dim + 2 * kv_dim), q_dim}};
            auto * proj = static_cast<float *>(sc.proj.ptr);
            const hipStream_t s = sc.stream;
            if (eight) {
                const Q4KGemmSeg wo{lw.wo, proj, dim};
                require(launch_gemm_fp8_q4k_multi(s, segs, 4, static_cast<const Fp8Tile256 *>(sc.x8.ptr), M, dim) &&
                            launch_gemm_fp8_q4k_multi(s, &wo, 1, static_cast<const Fp8Tile256 *>(sc.o8.ptr), M, q_dim) &&
                            launch_gemm_fp8_q4k_gate_up_swiglu(s, lw.ffn_gate, lw.ffn_up, static_cast<const Fp8Tile256 *>(sc.x8.ptr),
                                                               static_cast<Fp8Tile64 *>(sc.h8.ptr), M, ff, dim) &&
                            launch_gemm_fp8_q4k_b64(s, lw.ffn_down, static_cast<const Fp8Tile64 *>(sc.h8.ptr), proj, M, dim, ff),
                        "FP8 prefill GEMM rejected");
                return;
            }
            const auto * x16 = static_cast<const uint16_t *>(sc.x16.ptr);
            require(launch_gemm_wmma_q4k_f16x_multi(s, segs, 4, x16, M, dim) &&
                        g4::launch_gemm_wmma_f16x_fast(s, g4::GGMLType::Q4_K, lw.wo, static_cast<const uint16_t *>(sc.o16.ptr), proj, M, dim, q_dim) &&
                        launch_gemm_wmma_q4k_gate_up_swiglu_f16(s, lw.ffn_gate, lw.ffn_up, x16, static_cast<uint16_t *>(sc.h16.ptr), M, ff, dim) &&
                        g4::launch_gemm_wmma_f16x_fast(s, g4::GGMLType::Q4_K, lw.ffn_down, static_cast<const uint16_t *>(sc.h16.ptr), proj, M, dim, ff),
                    "FP16 prefill GEMM rejected");
        };
        // A sample: the sum over the ranks of one layer's products, as the slower rank sets the pace less than both together.
        const auto measure = [&](const KernelCandidate & c, unsigned warmup, unsigned timed) {
            if (!prepare()) return std::vector<double>{}; // Not measured: the default stays.
            std::vector<double> sum(timed, 0.0);
            for (int r = 0; r < st.tp.n_ranks; ++r) {
                hip_require(hipSetDevice(st.devs[r]), "set device");
                const auto one = runtime::time_layers_hip(scratch[r].stream, scratch[r].layers, warmup, timed, [&](const void * lw) {
                    layer(r, *static_cast<const LayerWeights *>(lw), c.id == "fp8_wmma");
                });
                for (size_t i = 0; i < sum.size(); ++i) sum[i] += i < one.size() ? one[i] : std::numeric_limits<double>::quiet_NaN();
            }
            return sum;
        };
        const auto d = tune.select(key, candidates, measure, env_override("MOFU_MUSE_FP8", "fp8_wmma", "fp16_wmma"));
        if (d.ok()) st.prefill_fp8 = d.selected_id == "fp8_wmma";
    }

    // The formats of the layer matrices of a file with other formats than Q4_K, in the order of their GGML ids. All of them run
    // on the shared block tiles or, Q4_K, the Muse FP16 kernels; launch_block_tiles_fp8 reads every one of them.
    static std::vector<g4::GGMLType> block_formats(const ModelState & st) {
        uint64_t seen = 0;
        for (int r = 0; r < st.tp.n_ranks; ++r)
            for (const auto & lw : st.ranks[r].layers)
                for (const void * w : {lw.wq, lw.wk, lw.wv, lw.wgate, lw.wo, lw.ffn_gate, lw.ffn_up, lw.ffn_down})
                    if (w) seen |= uint64_t(1) << unsigned(st.ranks[r].types.at(w));
        std::vector<g4::GGMLType> out;
        for (unsigned t = 0; t < 64; ++t)
            if (seen >> t & 1u) out.push_back(g4::GGMLType(t));
        return out;
    }

    // --autotune and --reproducible for a file of other formats than Q4_K: for each format, the prefill products of its matrices
    // on the FP16 tiles (Q4_K: the Muse FP16 kernels, fused where a layer allows) or on the FP8 tiles, which the prefill then
    // takes for that format alone. Timed over the layers that hold the format, every rank, one after the other.
    void tune_blocks(ModelState & st, rdna4::AutotuneSession & tune) {
        using namespace rdna4;
        const auto & cfg = st.cfg;
        const uint32_t batch = std::max(1u, std::min(opts_.max_batch, opts_.inference.context));
        const int32_t M = static_cast<int32_t>(std::min<uint32_t>(st.tp.n_ranks == 2 ? batch : std::min(batch, single_gpu_batch_cap()), 256u));
        const bool fused = muse_fused_ffn();
        constexpr int32_t kGlu = kMuseGluRows;
        struct Scratch {
            int dev = -1;
            hipStream_t stream = nullptr;
            DevBuf x16, h16, y, qkvg, g, u, x8;
            ~Scratch() {
                if (!stream) return;
                (void)hipSetDevice(dev);
                (void)hipStreamSynchronize(stream);
                (void)hipStreamDestroy(stream);
            }
        };
        Scratch scratch[2];
        // Made at the first measurement: a cached choice, a single candidate or --autotune off allocate nothing.
        enum class Room { kNone, kReady, kFailed } room = Room::kNone;
        const auto prepare = [&] {
            if (room != Room::kNone) return room == Room::kReady;
            try {
                for (int r = 0; r < st.tp.n_ranks; ++r) {
                    auto & sc = scratch[r];
                    const auto & sh = st.tp.rank[r];
                    const size_t m = static_cast<size_t>(M), dim = cfg.n_embd, q_dim = static_cast<size_t>(sh.q_head_count) * cfg.head_dim;
                    const size_t kv_dim = static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim, ff = static_cast<size_t>(sh.ff_count);
                    const size_t widest = std::max({dim, q_dim, ff});
                    const size_t glu_rows = fused ? std::min<size_t>(m, kGlu) : m;
                    hip_require(hipSetDevice(st.devs[r]), "set device");
                    sc.dev = st.devs[r];
                    hip_require(hipStreamCreateWithFlags(&sc.stream, hipStreamNonBlocking), "create stream");
                    for (auto [buf, bytes] : {std::pair{&sc.x16, m * widest * 2}, {&sc.h16, m * ff * 2}, {&sc.y, m * widest * 4},
                                              {&sc.qkvg, m * (2 * q_dim + 2 * kv_dim) * 4}, {&sc.g, glu_rows * ff * 4},
                                              {&sc.u, glu_rows * ff * 4},
                                              {&sc.x8, g4::block_tiles_fp8_bytes(M, static_cast<int32_t>(widest))}}) {
                        buf->alloc(sc.dev, bytes);
                        hip_require(hipMemsetAsync(buf->ptr, 0, bytes, sc.stream), "clear the autotune buffers");
                    }
                    for (const auto * buf : {&sc.x16, &sc.h16})
                        hip_require(hipMemsetD16Async(buf->ptr, 0x2c00, buf->bytes / 2, sc.stream), "fill the autotune inputs");
                }
                room = Room::kReady;
            } catch (const std::exception & e) {
                (void)hipGetLastError(); // A failed allocation is not an error of the next launch.
                std::fprintf(stderr, "[autotune] muse_glimmer: no room to time the prefill kernels (%s); default kept\n", e.what());
                room = Room::kFailed;
            }
            return room == Room::kReady;
        };
        // The products of layer lw whose matrices are of `type`, as MuseSession::prefill runs them on a chunk of M rows.
        const auto layer = [&](int r, const LayerWeights & lw, g4::GGMLType type, bool eight) {
            auto & sc = scratch[r];
            const auto & rw = st.ranks[r];
            const auto & sh = st.tp.rank[r];
            const int32_t dim = cfg.n_embd, q_dim = sh.q_head_count * cfg.head_dim, kv_dim = cfg.n_head_kv * cfg.head_dim, ff = sh.ff_count;
            const hipStream_t s = sc.stream;
            const auto * x16 = static_cast<const uint16_t *>(sc.x16.ptr);
            auto * h16 = static_cast<uint16_t *>(sc.h16.ptr);
            auto * y = static_cast<float *>(sc.y.ptr);
            const bool q4 = type == g4::GGMLType::Q4_K;
            const auto is = [&](const void * w) { return rw.types.at(w) == type; };
            const auto gemm = [&](const void * W, const uint16_t * X, float * Y, int32_t m, int32_t N, int32_t K) {
                if (eight) g4::launch_block_tiles_fp8(s, type, W, X, Y, m, N, K, sc.x8.ptr);
                else if (!q4) g4::launch_block_tiles(s, type, W, X, Y, m, N, K);
                else require(g4::launch_gemm_wmma_f16x_fast(s, g4::GGMLType::Q4_K, W, X, Y, m, N, K), "FP16 prefill GEMM rejected");
            };
            auto * q = static_cast<float *>(sc.qkvg.ptr);
            const Q4KGemmSeg segs[4] = {{lw.wq, q, q_dim}, {lw.wk, q + static_cast<size_t>(M) * q_dim, kv_dim},
                                        {lw.wv, q + static_cast<size_t>(M) * (q_dim + kv_dim), kv_dim},
                                        {lw.wgate, q + static_cast<size_t>(M) * (q_dim + 2 * kv_dim), q_dim}};
            if (!(q4 && !eight && lw.q4_qkvg && launch_gemm_wmma_q4k_f16x_multi(s, segs, 4, x16, M, dim)))
                for (const auto & sg : segs)
                    if (is(sg.W)) gemm(sg.W, x16, sg.Y, M, sg.N, dim);
            if (is(lw.wo)) gemm(lw.wo, x16, y, M, dim, q_dim);
            if (!(q4 && !eight && fused && lw.q4_glu && launch_gemm_wmma_q4k_gate_up_swiglu_f16(s, lw.ffn_gate, lw.ffn_up, x16, h16, M, ff, dim))) {
                const int32_t each = fused ? kGlu : M;
                auto * g = static_cast<float *>(sc.g.ptr), * u = static_cast<float *>(sc.u.ptr);
                for (int32_t at = 0; at < M; at += each) {
                    const int32_t rows = std::min(each, M - at);
                    const auto * x = x16 + static_cast<size_t>(at) * dim;
                    if (is(lw.ffn_gate)) gemm(lw.ffn_gate, x, g, rows, ff, dim);
                    if (is(lw.ffn_up)) gemm(lw.ffn_up, x, u, rows, ff, dim);
                    // What the fused kernel did as well.
                    if (q4 && lw.q4_glu) launch_swiglu_f16(s, g, u, h16 + static_cast<size_t>(at) * ff, static_cast<int64_t>(rows) * ff);
                }
            }
            if (is(lw.ffn_down)) gemm(lw.ffn_down, h16, y, M, dim, ff);
        };
        for (const auto type : block_formats(st)) {
            const bool q4 = type == g4::GGMLType::Q4_K;
            const std::string name = g4::ggml_type_name(type);
            KernelCandidate sixteen, eight;
            sixteen.id = q4 ? "fp16_wmma" : "block_tiles_f16", sixteen.precision = PrecisionClass::BitExact, sixteen.is_default = true;
            sixteen.label = q4 ? "FP16 WMMA" : "FP16 WMMA on the shared block tiles";
            eight.id = "block_tiles_fp8", eight.label = "FP8 E4M3 WMMA on the shared block tiles", eight.precision = PrecisionClass::LowBit8;
            bool reads = true;
            for (int r = 0; r < st.tp.n_ranks; ++r)
                for (const int32_t K : {cfg.n_embd, st.tp.rank[r].q_head_count * cfg.head_dim, st.tp.rank[r].ff_count})
                    reads = reads && g4::reads_blocks_fp8(type, K);
            if (M <= kMuseFp8MinRows) eight.eligible = false, eight.ineligible_reason = "prefill chunks of 16 rows or fewer";
            else if (!reads) eight.eligible = false, eight.ineligible_reason = "rows of this shard are no whole slices of the format";
            const KernelCandidate candidates[] = {sixteen, eight};
            const KernelShapeKey key{st.tp.n_ranks == 2 ? "muse_glimmer-tp2" : "muse_glimmer", OpKind::Prefill, name, static_cast<uint32_t>(M),
                                     static_cast<uint32_t>(st.tp.rank[0].ff_count), static_cast<uint32_t>(cfg.n_embd), "f16", "f32"};
            // The layers that hold the format, spread over the model: 8 of them hold far more than the caches.
            std::vector<const void *> layers[2];
            for (int r = 0; r < st.tp.n_ranks; ++r) {
                std::vector<const void *> all;
                for (const auto & lw : st.ranks[r].layers)
                    for (const void * w : {lw.wq, lw.wk, lw.wv, lw.wgate, lw.wo, lw.ffn_gate, lw.ffn_up, lw.ffn_down})
                        if (st.ranks[r].types.at(w) == type) {
                            all.push_back(&lw);
                            break;
                        }
                layers[r] = runtime::spread_layers(all, 8);
            }
            const auto measure = [&](const KernelCandidate & c, unsigned warmup, unsigned timed) {
                if (!prepare()) return std::vector<double>{}; // Not measured: the default stays.
                std::vector<double> sum(timed, 0.0);
                for (int r = 0; r < st.tp.n_ranks; ++r) {
                    hip_require(hipSetDevice(st.devs[r]), "set device");
                    if (layers[r].empty()) continue;
                    const auto one = runtime::time_layers_hip(scratch[r].stream, layers[r], warmup, timed, [&](const void * lw) {
                        layer(r, *static_cast<const LayerWeights *>(lw), type, c.id == "block_tiles_fp8");
                    });
                    for (size_t i = 0; i < sum.size(); ++i) sum[i] += i < one.size() ? one[i] : std::numeric_limits<double>::quiet_NaN();
                }
                return sum;
            };
            const auto d = tune.select(key, candidates, measure, env_override("MOFU_MUSE_FP8", "block_tiles_fp8", sixteen.id));
            if (d.ok() && d.selected_id == "block_tiles_fp8") st.blocks_fp8 |= uint64_t(1) << unsigned(type);
        }
        for (int r = 0; r < st.tp.n_ranks; ++r)
            if (scratch[r].stream) hip_require(hipStreamSynchronize(scratch[r].stream), "autotune");
    }

    // Uploads the drafter's GPU tensors into one arena on its device (after a live free-VRAM check) and reads the
    // selector tables into host RAM.
    void upload_dflash(DflModel & m, const g4::GGUFFile & gguf, size_t bytes, std::vector<uint8_t> & staging) {
        constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
        size_t free_b = 0, total_b = 0;
        hip_require(hipSetDevice(m.device), "set device");
        hip_require(hipMemGetInfo(&free_b, &total_b), "query free VRAM");
        const size_t reserve = static_cast<size_t>(opts_.vram_reserve_large);
        if (free_b < bytes + reserve) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "DFlash-2 drafter needs %.2f GiB on GPU %d, only %.2f GiB free (reserve %.2f GiB)",
                          double(bytes) / GiB, m.device, double(free_b) / GiB, double(reserve) / GiB);
            require(false, msg);
        }
        m.arena.alloc(m.device, bytes);
        uint8_t * cur = static_cast<uint8_t *>(m.arena.ptr);
        auto up = [&](const std::string & name) -> void * {
            const auto * t = gguf.find_tensor(name);
            require(t != nullptr, "DFlash-2 drafter: missing tensor " + name);
            void * dst = cur;
            cur += align256(t->nbytes);
            require(static_cast<size_t>(cur - static_cast<uint8_t *>(m.arena.ptr)) <= bytes, "DFlash-2 arena overrun");
            upload_full(gguf, *t, dst, staging, m.device);
            m.types[dst] = t->type;
            m.blocks |= t->ne[1] > 1 && t->type != g4::GGMLType::Q4_K && t->type != g4::GGMLType::F32 && t->type != g4::GGMLType::BF16;
            return dst;
        };
        auto f32 = [&](const std::string & n) { return static_cast<const float *>(up(n)); };
        auto bf16 = [&](const std::string & n) { return static_cast<const uint16_t *>(up(n)); };
        m.fc = up("fc.weight");
        m.enc_norm = f32("enc.output_norm.weight");
        m.out_norm = f32("output_norm.weight");
        m.sel_hidden = bf16("selector_hidden.weight");
        m.layers.resize(static_cast<size_t>(m.cfg.n_layers));
        for (int i = 0; i < m.cfg.n_layers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            auto & L = m.layers[static_cast<size_t>(i)];
            L.attn_conv_base = f32(p + "attn_conv_base");
            L.attn_conv_proj = bf16(p + "attn_conv_proj.weight");
            L.attn_norm = f32(p + "attn_norm.weight");
            L.q_norm = f32(p + "attn_q_norm.weight");
            L.k_norm = f32(p + "attn_k_norm.weight");
            L.wq = up(p + "attn_q.weight");
            L.wk = up(p + "attn_k.weight");
            L.wv = up(p + "attn_v.weight");
            L.wo = up(p + "attn_output.weight");
            L.ffn_conv_base = f32(p + "ffn_conv_base");
            L.ffn_conv_proj = bf16(p + "ffn_conv_proj.weight");
            L.ffn_norm = f32(p + "ffn_norm.weight");
            L.gate = up(p + "ffn_gate.weight");
            L.up = up(p + "ffn_up.weight");
            L.down = up(p + "ffn_down.weight");
        }
        auto host_table = [&](const char * name, std::vector<uint16_t> & out) {
            const auto * t = gguf.find_tensor(name);
            require(t != nullptr, std::string("DFlash-2 drafter: missing tensor ") + name);
            out.resize(t->nbytes / sizeof(uint16_t));
            require(gguf.read_tensor(*t, out.data()), std::string("failed reading ") + name);
        };
        host_table("selector_predecessor.weight", m.sel_pred);
        host_table("selector_successor.weight", m.sel_succ);
        std::fprintf(stderr, "[mofu] muse-glimmer: DFlash-2 drafter %s: %d layers, block_size %d, window %d, %.2f GiB on gpu=%d "
                             "(rank %d) + %.0f MiB selector tables in host RAM\n",
                     m.path.c_str(), m.cfg.n_layers, m.cfg.block_size, m.cfg.window, double(bytes) / GiB, m.device, m.rank,
                     double((m.sel_pred.size() + m.sel_succ.size()) * sizeof(uint16_t)) / (1024.0 * 1024.0));
    }

    std::unique_ptr<rdna4::Session> create_session(uint32_t context) override {
        require(state_ != nullptr, "model not loaded");
        return std::make_unique<MuseSession>(state_, context);
    }

private:
    rdna4::MuseGlimmerOptions opts_;
    std::shared_ptr<ModelState> state_;
};

} // namespace
} // namespace mg

namespace rdna4 {
std::unique_ptr<ModelBackend> muse_glimmer_backend(MuseGlimmerOptions options) {
    return std::make_unique<mg::MuseBackend>(std::move(options));
}
} // namespace rdna4
