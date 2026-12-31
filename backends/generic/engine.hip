// Generic dense decoder (llama / qwen2 / qwen3 / mistral) on the shared RDNA4 runtime:
//   projections  g4 sdot4 GEMV (decode) / g4 FP16- and Q8_1-X WMMA GEMM (prefill), Muse fused Q4_K
//                QKV / gate-up-SwiGLU paths, gd::launch_gemv for everything else (e.g. Q5_K)
//   TP2          g4::TP2AllReduceRing (BF16 graph AllReduce in decode, fast AllReduce in prefill),
//                PersistentRankPool, per-rank HipGraphCache keyed by split bucket
//   glue         backends/generic/kernels.hip (norm, RoPE/QK-norm/bias + FP16 KV store, attention, SwiGLU, argmax)
#include "backend.hpp"
#include "desc_gguf.hpp"
#include "kernels.hpp"
#include "../gemma4/hip_common.hpp"
#include "../gemma4/kernels_blocks.hpp"
#include "../gemma4/kernels_fast.hpp"
#include "../muse_glimmer/kernels.hpp"
#include "../../src/runtime/tp2_hip_graph.hpp"
#include <rdna4/runtime/device_clear.hpp>
#include <rdna4/runtime/stream_done.hpp>

#include <rdna4/kernels/quant.hpp>
#include <rdna4/prefix_cache.hpp>
#include <rdna4/runtime/tp2_graph.hpp>

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gd {
namespace {

using namespace rdna4::runtime;
namespace rk = rdna4::kernels;
using g4::block_q8_1;

void hip_ok(hipError_t e, const char * op) {
    if (e != hipSuccess) throw std::runtime_error(std::string("generic-dense ") + op + ": " + hipGetErrorString(e));
}
void require(bool ok, const std::string & m) {
    if (!ok) throw std::runtime_error("generic-dense: " + m);
}

// One device allocation carved into 256-byte aligned pieces.
struct Arena {
    std::uint8_t * base = nullptr;
    int dev = -1;
    std::size_t size = 0, used = 0;
    Arena() = default;
    Arena(const Arena &) = delete;
    Arena & operator=(const Arena &) = delete;
    ~Arena() {
        if (base) { (void)hipSetDevice(dev); (void)hipFree(base); }
    }
    void alloc(int d, std::size_t n) {
        hip_ok(hipSetDevice(d), "set device");
        hip_ok(hipMalloc(&base, n), "hipMalloc");
        dev = d; size = n;
    }
    template <class T = void> T * take(std::size_t bytes) {
        const std::size_t a = (bytes + 255) & ~std::size_t(255);
        require(used + a <= size, "arena overrun");
        T * p = reinterpret_cast<T *>(base + used);
        used += a;
        return p;
    }
};

struct Mat {
    const void * w = nullptr;
    QType t{};
    int32_t N = 0, K = 0;
};
constexpr bool g4_gemv(QType t) { return t == QType::Q4_K || t == QType::Q6_K || t == QType::Q4_0 || t == QType::Q8_0; }
constexpr bool g4_wmma_f16(QType t) { return t == QType::Q4_K || t == QType::Q6_K; }

struct LayerW {
    Mat q, k, v, o, gate, up, down;
    const float * attn_norm = nullptr, * ffn_norm = nullptr;
    const float * qb = nullptr, * kb = nullptr, * vb = nullptr, * qn = nullptr, * kn = nullptr;
};
struct RankW {
    int dev = -1;
    DenseShard sh;
    Arena arena;
    std::vector<LayerW> L;
    const float * out_norm = nullptr, * rope_freqs = nullptr;
    Mat out;
    const void * embd = nullptr; // device token_embd (single GPU, not host_embd)
};
struct Model {
    rdna4::GenericDenseOptions opt;
    DenseDecoderDesc d;
    DenseExt ext; // sliding window + linear RoPE scale (not part of DenseDecoderDesc)
    DenseTPPlan tp;
    bool host_embd = false;
    std::vector<std::uint8_t> host_tok; // token_embd rows when host_embd
    std::size_t row_b = 0;
    RankW rank[2];
};

// Streams GGUF slices into a rank arena.
struct Loader {
    const g4::GGUFFile & f;
    std::vector<std::uint8_t> buf, pack;
    const g4::GGUFTensorInfo & find(const std::string & n) const {
        const auto * t = f.find_tensor(n);
        require(t != nullptr, "missing tensor " + n);
        return *t;
    }
    void * put(Arena & a, const std::uint8_t * src, std::size_t bytes) {
        void * dst = a.take(bytes);
        hip_ok(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "upload");
        return dst;
    }
    void * bytes(Arena & a, const g4::GGUFTensorInfo & t, std::size_t off, std::size_t n) {
        buf.resize(n);
        require(f.read_tensor_slice(t, off, buf.data(), n), "read " + t.name);
        return put(a, buf.data(), n);
    }
    // Rows [r0, r0 + n) of a 2-D matrix (ne0 elements per row).
    Mat rows(Arena & a, const std::string & name, int64_t r0, int64_t n) {
        const auto & t = find(name);
        const std::size_t rb = g4::ggml_row_bytes(t.type, t.ne[0]);
        return {bytes(a, t, std::size_t(r0) * rb, std::size_t(n) * rb), static_cast<QType>(t.type),
                int32_t(n), int32_t(t.ne[0])};
    }
    // Columns [c0, c0 + n) of every row (c0, n on block boundaries).
    Mat cols(Arena & a, const std::string & name, int64_t c0, int64_t n) {
        const auto & t = find(name);
        if (c0 == 0 && n == t.ne[0]) return rows(a, name, 0, t.ne[1]);
        const std::size_t rb = g4::ggml_row_bytes(t.type, t.ne[0]), off = g4::ggml_row_bytes(t.type, c0),
                          len = g4::ggml_row_bytes(t.type, n);
        require(len && (c0 == 0 || off), "column shard off block boundary in " + name);
        buf.resize(t.nbytes);
        require(f.read_tensor(t, buf.data()), "read " + name);
        pack.resize(std::size_t(t.ne[1]) * len);
        for (int64_t r = 0; r < t.ne[1]; ++r) std::memcpy(pack.data() + r * len, buf.data() + r * rb + off, len);
        return {put(a, pack.data(), pack.size()), static_cast<QType>(t.type), int32_t(t.ne[1]), int32_t(n)};
    }
    const float * vec(Arena & a, const std::string & name, int64_t e0 = 0, int64_t n = -1) {
        const auto & t = find(name);
        if (n < 0) n = t.ne[0];
        return static_cast<const float *>(bytes(a, t, std::size_t(e0) * 4, std::size_t(n) * 4));
    }
};

// Activation [M, K] with lazily materialized Q8_1 and FP16 views of the FP32 source.
struct Act {
    float * f32 = nullptr;
    block_q8_1 * q8 = nullptr;
    std::uint16_t * f16 = nullptr;
    int32_t K = 0;
    bool has32 = false, has8 = false, has16 = false;
    void produced(bool a32, bool a8, bool a16) { has32 = a32; has8 = a8; has16 = a16; }
    void alloc(Arena & a, std::size_t M, int32_t k) {
        K = k;
        f32 = a.take<float>(M * k * 4);
        q8 = a.take<block_q8_1>(M * (k / 32) * sizeof(block_q8_1));
        f16 = a.take<std::uint16_t>(M * k * 2);
    }
    const block_q8_1 * g8(hipStream_t s, int32_t M) {
        if (!has8) { require(has32, "no FP32 source"); g4::launch_quantize_q8_1(s, f32, q8, M, K); has8 = true; }
        return q8;
    }
    const std::uint16_t * h16(hipStream_t s, int32_t M) {
        if (!has16) { require(has32, "no FP32 source"); g4::launch_fp32_to_f16(s, f32, f16, int64_t(M) * K); has16 = true; }
        return f16;
    }
};

void linear(hipStream_t s, const Mat & W, Act & a, float * y, int32_t M) {
    const auto gt = static_cast<g4::GGMLType>(W.t);
    if (M <= 4 && g4_gemv(W.t)) {
        if (g4::launch_gemv_q8_1_fast(s, gt, W.w, a.g8(s, M), y, M, W.N, W.K)) return;
    } else if (M > 4 && g4_wmma_f16(W.t)) {
        if (g4::launch_gemm_wmma_f16x_fast(s, gt, W.w, a.h16(s, M), y, M, W.N, W.K)) return;
    } else if (M > 4 && g4_gemv(W.t)) {
        if (g4::launch_gemm_wmma_q8_1_fast(s, gt, W.w, a.g8(s, M), y, M, W.N, W.K)) return;
    }
    if (M > 4 && g4::reads_blocks(gt, W.K)) return g4::launch_block_tiles(s, gt, W.w, a.h16(s, M), y, M, W.N, W.K);
    if (rdna4::kernels::slices_only(W.t)) {
        const g4::BlockMatrix w{gt, W.w, W.N, y};
        return g4::launch_block_rows(s, &w, 1, a.g8(s, M), M, W.K);
    }
    launch_gemv(s, W.t, W.w, a.g8(s, M), y, M, W.N, W.K);
}

constexpr std::size_t kStepHdr = 256;
static_assert(sizeof(StepArgs) <= kStepHdr);
constexpr int32_t kMaxSplits = 16;

// Split-K count from the attended key span (a sliding window caps it).
int32_t choose_splits(uint32_t pos, int32_t window) {
    const uint32_t span = pos - uint32_t(attn_window_start(int32_t(pos), window));
    return span < 256 ? 1 : span < 1024 ? 4 : span < 4096 ? 8 : 16;
}

bool env_on(const char * name, bool def) {
    const char * e = std::getenv(name);
    return e && *e ? std::atoi(e) != 0 : def;
}

struct RankSession {
    int dev = -1;
    hipStream_t stream = nullptr;
    rdna4::runtime::StreamDone done;   // of stream
    Arena scratch;
    std::size_t kv_bytes = 0; // KV cache prefix of `scratch` (differs per rank when KV heads are split)
    std::vector<std::uint16_t *> kc, vc;
    float * x = nullptr, * proj = nullptr, * q = nullptr, * k = nullptr, * v = nullptr, * g = nullptr, * u = nullptr;
    float * logits = nullptr, * partial = nullptr;
    Act xa, oa, ha;
    int32_t * iota = nullptr, * pos = nullptr, * tok = nullptr;
    std::uint8_t * rows = nullptr, * step = nullptr;   // device: staged token rows / step blob
    std::uint8_t * h_rows = nullptr, * h_step = nullptr; // pinned mirrors
    ArgmaxScratch * am = nullptr;
    SingleTransferDecodeOut * out = nullptr, * h_out = nullptr;
    float * h_logits = nullptr; // [vocab_count], sampled tokens
    HipGraphCache<8> graphs;
    bool graph_failed = false;
    StepArgs * args() const { return reinterpret_cast<StepArgs *>(step); }
    ~RankSession() {
        graphs.reset();
        for (void * p : {static_cast<void *>(h_rows), static_cast<void *>(h_step), static_cast<void *>(h_out),
                         static_cast<void *>(h_logits)})
            if (p) (void)hipHostFree(p);
        done.reset();
        if (stream) { (void)hipSetDevice(dev); (void)hipStreamDestroy(stream); }
    }
};

class Session final : public rdna4::Session {
public:
    Session(std::shared_ptr<Model> m, uint32_t ctx) : m_(std::move(m)), ctx_(ctx) {
        const auto & d = m_->d;
        const int n = m_->tp.n_ranks;
        batch_ = std::max(1u, std::min(m_->opt.max_batch, ctx_));
        use_graph_ = env_on("MOFU_GENERIC_GRAPH", true);
        const std::size_t M = batch_, dim = d.n_embd, D = d.head_dim;
        for (int r = 0; r < n; ++r) {
            auto & R = rs_[r];
            const auto & sh = m_->rank[r].sh;
            R.dev = m_->rank[r].dev;
            R.graphs.set_destroyer(HipGraphExecDestroy{R.dev});
            hip_ok(hipSetDevice(R.dev), "set device");
            hip_ok(hipStreamCreateWithFlags(&R.stream, hipStreamNonBlocking), "create stream");
            const std::size_t qd = sh.q_head_count * D, kvd = sh.kv_head_count * D, ff = sh.ff_count;
            const std::size_t kv_layer = std::size_t(ctx_) * kvd * 2;
            const std::size_t bytes = d.n_layers * 2 * (kv_layer + 256) + dense_fixed_scratch(d, sh) +
                                      dense_scratch_per_token(d, sh) * M + M * m_->row_b + (1u << 20);
            R.scratch.alloc(R.dev, bytes);
            for (int il = 0; il < d.n_layers; ++il) {
                R.kc.push_back(R.scratch.take<std::uint16_t>(kv_layer));
                R.vc.push_back(R.scratch.take<std::uint16_t>(kv_layer));
            }
            R.kv_bytes = R.scratch.used;
            R.x = R.scratch.take<float>(M * dim * 4);
            R.proj = R.scratch.take<float>(M * dim * 4);
            R.q = R.scratch.take<float>(M * qd * 4);
            R.k = R.scratch.take<float>(M * kvd * 4);
            R.v = R.scratch.take<float>(M * kvd * 4);
            R.g = R.scratch.take<float>(M * ff * 4);
            R.u = R.scratch.take<float>(M * ff * 4);
            R.xa.alloc(R.scratch, M, int32_t(dim));
            R.oa.alloc(R.scratch, M, int32_t(qd));
            R.ha.alloc(R.scratch, M, int32_t(ff));
            R.logits = R.scratch.take<float>(std::size_t(sh.vocab_count) * 4);
            R.partial = R.scratch.take<float>(std::size_t(kMaxSplits) * sh.q_head_count * (D + 2) * 4);
            R.iota = R.scratch.take<int32_t>(M * 4);
            R.pos = R.scratch.take<int32_t>(M * 4);
            R.tok = R.scratch.take<int32_t>(M * 4);
            R.rows = R.scratch.take<std::uint8_t>(M * m_->row_b);
            R.step = R.scratch.take<std::uint8_t>(kStepHdr + m_->row_b);
            R.am = R.scratch.take<ArgmaxScratch>(sizeof(ArgmaxScratch));
            R.out = R.scratch.take<SingleTransferDecodeOut>(sizeof(SingleTransferDecodeOut));
            std::vector<int32_t> iota(M);
            for (std::size_t i = 0; i < M; ++i) iota[i] = int32_t(i);
            hip_ok(hipMemcpy(R.iota, iota.data(), M * 4, hipMemcpyHostToDevice), "init iota");
            hip_ok(rdna4::runtime::clear_device(R.step, kStepHdr + m_->row_b), "zero step");
            hip_ok(hipHostMalloc(reinterpret_cast<void **>(&R.h_rows), std::max<std::size_t>(1, M * m_->row_b)), "pinned rows");
            hip_ok(hipHostMalloc(reinterpret_cast<void **>(&R.h_step), kStepHdr + m_->row_b), "pinned step");
            hip_ok(hipHostMalloc(reinterpret_cast<void **>(&R.h_out), sizeof(SingleTransferDecodeOut)), "pinned out");
            hip_ok(hipHostMalloc(reinterpret_cast<void **>(&R.h_logits), std::size_t(m_->rank[r].sh.vocab_count) * 4), "pinned logits");
            std::memset(R.h_step, 0, kStepHdr + m_->row_b);
        }
        reset();
        if (n == 2) {
            std::string err;
            require(ring_.init(m_->rank[0].dev, m_->rank[1].dev, M * dim, 30000, err), err);
            PersistentRankPool::Options po;
            po.ranks = 2;
            const int d0 = m_->rank[0].dev, d1 = m_->rank[1].dev;
            po.on_start = [d0, d1](int r) { (void)hipSetDevice(r == 0 ? d0 : d1); };
            pool_ = std::make_unique<PersistentRankPool>(std::move(po));
        }
    }
    ~Session() override {
        pool_.reset();
        ring_.release();
    }

    void reset() override {
        ledger_.begin_reset();
        pos_ = 0;
        for (int r = 0; r < m_->tp.n_ranks; ++r) {
            auto & R = rs_[r];
            hip_ok(hipSetDevice(R.dev), "set device");
            hip_ok(hipMemsetAsync(R.scratch.base, 0, R.kv_bytes, R.stream), "zero KV");
            hip_ok(hipStreamSynchronize(R.stream), "sync reset");
        }
        ledger_.finish_reset();
    }

    std::span<const int32_t> committed_tokens() const override { return ledger_.committed(); }
    std::size_t rewind_prefix(std::size_t max_keep) override {
        if (!ledger_.can_rewind(max_keep) || max_keep > pos_) return 0;
        pos_ = static_cast<uint32_t>(max_keep);
        ledger_.truncate(max_keep);
        return max_keep;
    }

    void prefill(std::span<const int32_t> ids, std::span<float> logits) override {
        require(!ledger_.poisoned(), "reset required after failed step");
        require(!ids.empty() && pos_ + ids.size() <= ctx_, "prefill exceeds context");
        require(logits.size() == std::size_t(m_->d.n_vocab), "invalid logits span");
        ledger_.begin_write(ids.size());
        for (std::size_t off = 0; off < ids.size();) {
            const std::size_t n = std::min<std::size_t>(batch_, ids.size() - off);
            const auto out = off + n == ids.size() ? logits : std::span<float>{};
            if (n == 1) step(ids[off], out);
            else chunk(ids.subspan(off, n), out);
            off += n;
            pos_ += uint32_t(n);
        }
        ledger_.commit(ids);
    }
    void decode(int32_t token, std::span<float> logits) override {
        require(!ledger_.poisoned(), "reset required after failed step");
        require(pos_ < ctx_ && logits.size() == std::size_t(m_->d.n_vocab), "decode exceeds context or bad logits span");
        ledger_.begin_write(1);
        step(token, logits);
        ++pos_;
        ledger_.commit_one(token);
    }
    bool has_greedy_decode() const override { return true; }
    int32_t decode_greedy(int32_t token) override {
        require(!ledger_.poisoned(), "reset required after failed step");
        require(pos_ < ctx_, "decode exceeds context");
        ledger_.begin_write(1);
        const int32_t best = step(token, {});
        ++pos_;
        ledger_.commit_one(token);
        return best;
    }

private:
    // One rank's forward over M rows. Decode (graph-capturable) reads token / position / AllReduce base from
    // the step blob; prefill reads R.pos / R.tok / R.rows. Writes the last row's logits shard + argmax.
    void forward(int r, int32_t M, bool decode, int32_t n_splits, const int * ar_tok, const int * ar_slot) {
        const auto & d = m_->d;
        const auto & W = m_->rank[r];
        const auto & sh = W.sh;
        auto & R = rs_[r];
        hipStream_t s = R.stream;
        const int32_t dim = d.n_embd, D = d.head_dim;
        const int32_t ff = sh.ff_count;
        const int32_t * positions = decode ? &R.args()->position : R.pos;
        const bool tp2 = m_->tp.n_ranks == 2;
        int ar = 0;
        const auto allreduce = [&](float * p) {
            if (!tp2) return;
            if (decode) g4::launch_tp2_allreduce_bf16_graph(s, ring_, r, &R.args()->signal_epoch, ar, p, dim);
            else g4::launch_tp2_allreduce_fast(s, ring_, r, ar_slot[ar], ar_tok[ar], p, int64_t(M) * dim);
            ++ar;
        };
        const auto norm = [&](const float * proj, const float * w) {
            launch_add_rms_norm(s, R.x, proj, w, R.xa.f32, decode ? R.xa.q8 : nullptr, decode ? nullptr : R.xa.f16,
                                M, dim, d.rms_eps);
            R.xa.produced(true, decode, !decode);
        };
        if (m_->host_embd)
            launch_embed_rows(s, d.embd_type, decode ? R.step + kStepHdr : R.rows, m_->row_b, R.iota, R.x, M, dim);
        else
            launch_embed_rows(s, d.embd_type, W.embd, m_->row_b, decode ? &R.args()->token : R.tok, R.x, M, dim);

        for (int32_t il = 0; il < d.n_layers; ++il) {
            const auto & L = W.L[il];
            norm(il ? R.proj : nullptr, L.attn_norm);
            // Q / K / V projections.
            const bool q4k = L.q.t == QType::Q4_K && L.k.t == QType::Q4_K;
            if (decode && q4k) {
                const bool v4 = L.v.t == QType::Q4_K;
                g4::launch_gemv_multi_q8_1_fast(s, g4::GGMLType::Q4_K, L.q.w, L.q.N, R.q, L.k.w, L.k.N, R.k,
                                                v4 ? L.v.w : nullptr, v4 ? L.v.N : 0, v4 ? R.v : nullptr,
                                                R.xa.g8(s, M), M, dim);
                if (!v4) linear(s, L.v, R.xa, R.v, M);
            } else {
                const mg::Q4KGemmSeg segs[3] = {{L.q.w, R.q, L.q.N}, {L.k.w, R.k, L.k.N}, {L.v.w, R.v, L.v.N}};
                if (decode || !q4k || L.v.t != QType::Q4_K ||
                    !mg::launch_gemm_wmma_q4k_f16x_multi(s, segs, 3, R.xa.h16(s, M), M, dim)) {
                    linear(s, L.q, R.xa, R.q, M);
                    linear(s, L.k, R.xa, R.k, M);
                    linear(s, L.v, R.xa, R.v, M);
                }
            }
            launch_qkv_rope_store(s, {R.q, R.k, R.v, L.qb, L.kb, L.vb, L.qn, L.kn, W.rope_freqs, positions,
                                      R.kc[il], R.vc[il], M, sh.q_head_count, sh.kv_head_count, D, d.rope_dim,
                                      int32_t(ctx_), d.rope_neox, d.rms_eps, d.rope_freq_base, m_->ext.rope_freq_scale});
            const AttnArgs aa{R.q, R.kc[il], R.vc[il], positions, M, sh.q_head_count, D, int32_t(ctx_), d.group(),
                              sh.q_head_start, sh.kv_head_start, R.oa.f32, decode ? nullptr : R.oa.f16,
                              decode ? R.oa.q8 : nullptr, m_->ext.sliding_window};
            if (decode) launch_flash_decode(s, aa, R.partial, n_splits);
            else launch_flash_prefill(s, aa);
            R.oa.produced(true, decode, !decode);
            linear(s, L.o, R.oa, R.proj, M);
            allreduce(R.proj);
            norm(R.proj, L.ffn_norm);
            // FFN: fused Q4_K gate/up/SwiGLU when the down projection can consume its output directly.
            const bool gu4 = L.gate.t == QType::Q4_K && L.up.t == QType::Q4_K;
            if (decode && gu4 && g4_gemv(L.down.t)) {
                mg::launch_gemv_gate_up_swiglu_q8_1_q4k(s, L.gate.w, L.up.w, R.xa.g8(s, M), R.ha.q8, ff, dim);
                R.ha.produced(false, true, false);
            } else if (M > 4 && gu4 && g4_wmma_f16(L.down.t) && // H is FP16-only: down must take WMMA
                       mg::launch_gemm_wmma_q4k_gate_up_swiglu_f16(s, L.gate.w, L.up.w, R.xa.h16(s, M), R.ha.f16, M, ff, dim)) {
                R.ha.produced(false, false, true);
            } else {
                linear(s, L.gate, R.xa, R.g, M);
                linear(s, L.up, R.xa, R.u, M);
                launch_swiglu(s, R.g, R.u, R.ha.f32, decode ? R.ha.q8 : nullptr, decode ? nullptr : R.ha.f16, M, ff);
                R.ha.produced(true, decode, !decode);
            }
            linear(s, L.down, R.ha, R.proj, M);
            allreduce(R.proj);
        }
        norm(R.proj, W.out_norm);
        Act last;
        last.K = dim;
        last.f32 = R.xa.f32 + std::size_t(M - 1) * dim;
        last.q8 = R.xa.q8 + std::size_t(M - 1) * (dim / 32);
        last.f16 = R.xa.f16;
        last.produced(true, decode, false);
        linear(s, W.out, last, R.logits, 1);
        launch_argmax(s, R.logits, sh.vocab_count, sh.vocab_start, R.am, R.out);
    }

    void finish(int r, std::span<float> logits) {
        auto & R = rs_[r];
        const auto & sh = m_->rank[r].sh;
        hip_ok(rdna4::runtime::copy_pinned(R.h_out, R.out, sizeof(SingleTransferDecodeOut), hipMemcpyDeviceToHost, R.stream), "copy out");
        if (!logits.empty())
            hip_ok(rdna4::runtime::copy_pinned(R.h_logits, R.logits, std::size_t(sh.vocab_count) * 4,
                                               hipMemcpyDeviceToHost, R.stream), "copy logits");
        hip_ok(R.done.finish(R.stream), "sync");
        if (!logits.empty()) std::copy_n(R.h_logits, sh.vocab_count, logits.data() + sh.vocab_start);
    }

    int32_t result() {
        auto res = *rs_[0].h_out;
        if (m_->tp.n_ranks == 2) {
            int tr = 0, tt = 0;
            require(!ring_.had_timeout(tr, tt), "TP2 AllReduce timeout");
            res = merge_argmax(res, *rs_[1].h_out);
        }
        require(res.nonfinite == 0, "nonfinite logits");
        return res.argmax_id;
    }

    // Decode: 1 H2D step blob -> graph replay (or eager) -> 1 x 12-byte D2H per rank.
    int32_t step(int32_t token, std::span<float> logits) {
        require(token >= 0 && token < m_->d.n_vocab, "token out of range");
        const int32_t splits = choose_splits(pos_, m_->ext.sliding_window);
        const int32_t base = m_->tp.n_ranks == 2 ? reserve_signal_tokens(ring_.token_seq, 2 * m_->d.n_layers) : 0;
        const auto rank = [&](int r) {
            auto & R = rs_[r];
            hip_ok(hipSetDevice(R.dev), "set device");
            auto * a = reinterpret_cast<StepArgs *>(R.h_step);
            a->token = token;
            a->position = a->kv_max_pos = int32_t(pos_);
            a->signal_epoch = base;
            a->ring_slot = base % g4::TP2AllReduceRing::kSlots;
            if (m_->host_embd)
                std::memcpy(R.h_step + kStepHdr, m_->host_tok.data() + std::size_t(token) * m_->row_b, m_->row_b);
            hip_ok(rdna4::runtime::copy_pinned(R.step, R.h_step, kStepHdr + m_->row_b, hipMemcpyHostToDevice, R.stream), "copy step");
            hipGraphExec_t exec = nullptr;
            if (use_graph_ && !R.graph_failed) {
                GraphKey key{};
                key.swa_splits = key.global_splits = uint16_t(splits);
                key.rank = uint8_t(r);
                exec = R.graphs.find(key);
                if (!exec) {
                    exec = capture_graph(R.stream, [&] { forward(r, 1, true, splits, nullptr, nullptr); });
                    if (exec) R.graphs.insert(key, exec);
                    else {
                        R.graph_failed = true;
                        std::fprintf(stderr, "[mofu] generic-dense: rank=%d HIP graph capture failed; eager decode\n", r);
                    }
                }
            }
            if (exec) hip_ok(hipGraphLaunch(exec, R.stream), "graph launch");
            else forward(r, 1, true, splits, nullptr, nullptr);
            finish(r, logits);
        };
        if (m_->tp.n_ranks == 1) rank(0);
        else pool_->run(rank);
        return result();
    }

    void chunk(std::span<const int32_t> ids, std::span<float> logits) {
        const int32_t M = int32_t(ids.size());
        std::vector<int32_t> positions(M);
        for (int32_t i = 0; i < M; ++i) {
            require(ids[i] >= 0 && ids[i] < m_->d.n_vocab, "token out of range");
            positions[i] = int32_t(pos_) + i;
        }
        const int n_ar = m_->tp.n_ranks == 2 ? 2 * m_->d.n_layers : 0;
        std::vector<int> tok(n_ar), slot(n_ar);
        for (int i = 0; i < n_ar; ++i) tok[i] = ring_.next_token_and_slot(slot[i]);
        const auto rank = [&](int r) {
            auto & R = rs_[r];
            hip_ok(hipSetDevice(R.dev), "set device");
            if (m_->host_embd) {
                for (int32_t i = 0; i < M; ++i)
                    std::memcpy(R.h_rows + std::size_t(i) * m_->row_b,
                                m_->host_tok.data() + std::size_t(ids[i]) * m_->row_b, m_->row_b);
                hip_ok(hipMemcpyAsync(R.rows, R.h_rows, std::size_t(M) * m_->row_b, hipMemcpyHostToDevice, R.stream), "copy rows");
            } else {
                hip_ok(hipMemcpyAsync(R.tok, ids.data(), std::size_t(M) * 4, hipMemcpyHostToDevice, R.stream), "copy ids");
            }
            hip_ok(hipMemcpyAsync(R.pos, positions.data(), std::size_t(M) * 4, hipMemcpyHostToDevice, R.stream), "copy pos");
            forward(r, M, false, 1, tok.data(), slot.data());
            finish(r, logits);
        };
        if (m_->tp.n_ranks == 1) rank(0);
        else pool_->run(rank);
        if (!logits.empty()) (void)result();
    }

    std::shared_ptr<Model> m_;
    uint32_t ctx_, batch_ = 1, pos_ = 0;
    rdna4::PrefixLedger ledger_;
    bool use_graph_ = true;
    RankSession rs_[2];
    g4::TP2AllReduceRing ring_;
    std::unique_ptr<PersistentRankPool> pool_; // declared last: joined first
};

class Backend final : public rdna4::ModelBackend {
public:
    explicit Backend(rdna4::GenericDenseOptions o) : opt_(std::move(o)) {}
    std::size_t vocab() const override { return m_ ? std::size_t(m_->d.n_vocab) : 0; }
    int active_secondary() const override { return m_ && m_->tp.n_ranks == 2 ? m_->rank[0].dev : -1; }
    std::unique_ptr<rdna4::Session> create_session(uint32_t context) override {
        require(m_ && context && context <= opt_.inference.context, "load first; context within the loaded limit");
        return std::make_unique<Session>(m_, context);
    }

    void load(const rdna4::WeightIndex & index, const rdna4::ExecutionPlan &) override {
        require(!m_, "already loaded");
        require(index.files.size() == 1, "expects a single-file GGUF");
        g4::GGUFFile f;
        std::string err;
        require(f.open(index.files.front().string(), err), err);
        auto m = std::make_shared<Model>();
        m->opt = opt_;
        m->d = dense_desc(f);
        m->ext = dense_ext(f, m->d.arch);
        const auto & d = m->d;
        if (m->ext.sliding_window > 0)
            std::fprintf(stderr, "[mofu] generic-dense: sliding-window attention, window=%d\n", m->ext.sliding_window);
        if (m->ext.rope_freq_scale != 1.0f)
            std::fprintf(stderr, "[mofu] generic-dense: linear RoPE scaling, freq_scale=%g\n", double(m->ext.rope_freq_scale));
        if (m->ext.rope_scaling_unsupported)
            std::fprintf(stderr, "[mofu] generic-dense: WARNING yarn/longrope RoPE scaling is not implemented; "
                                 "using unscaled RoPE (long-context outputs will diverge from llama.cpp)\n");
        const bool tp2 = opt_.tp2 && opt_.dev_small >= 0 && opt_.dev_small != opt_.dev_large;
        std::optional<DenseTPPlan> tpp = tp2 ? DenseTPPlan::tp2(d, opt_.ratio_small) : std::nullopt;
        require(!tp2 || tpp, "model shape cannot be TP2-sharded");
        m->tp = tpp.value_or(DenseTPPlan::single(d));
        const int devs[2] = {tp2 ? opt_.dev_small : (opt_.dev_large >= 0 ? opt_.dev_large : opt_.inference.primary),
                             opt_.dev_large};
        // TP2 always stages token rows from host; single GPU + tied output reads the resident output matrix.
        m->host_embd = tp2 || (opt_.host_embd && !d.tied_output);
        m->row_b = rk::row_bytes(d.embd_type, d.n_embd);
        const auto & te = *f.find_tensor("token_embd.weight");
        if (m->host_embd) {
            m->host_tok.resize(te.nbytes);
            require(f.read_tensor(te, m->host_tok.data()), "read token_embd.weight");
        }
        Loader ld{f};
        const int32_t D = d.head_dim;
        for (int r = 0; r < m->tp.n_ranks; ++r) {
            auto & W = m->rank[r];
            W.dev = devs[r];
            W.sh = m->tp.rank[r];
            const auto & sh = W.sh;
            const bool embd_dev = !m->host_embd && !d.tied_output;
            const std::size_t need = dense_rank_weight_bytes(d, sh, embd_dev) + (1u << 20);
            std::size_t free_b = 0, total_b = 0;
            hip_ok(hipSetDevice(W.dev), "set device");
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess)
                require(need <= free_b, "GPU " + std::to_string(W.dev) + " lacks VRAM for " +
                                            std::to_string(need >> 20) + " MiB of weights");
            W.arena.alloc(W.dev, need);
            auto & A = W.arena;
            W.out_norm = ld.vec(A, "output_norm.weight");
            if (d.has_rope_freqs) W.rope_freqs = ld.vec(A, "rope_freqs.weight");
            W.out = ld.rows(A, d.tied_output ? "token_embd.weight" : "output.weight", sh.vocab_start, sh.vocab_count);
            if (!m->host_embd) W.embd = d.tied_output ? W.out.w : ld.rows(A, "token_embd.weight", 0, d.n_vocab).w;
            const int64_t q0 = int64_t(sh.q_head_start) * D, qn = int64_t(sh.q_head_count) * D;
            const int64_t k0 = int64_t(sh.kv_head_start) * D, kn = int64_t(sh.kv_head_count) * D;
            W.L.resize(d.n_layers);
            for (int32_t il = 0; il < d.n_layers; ++il) {
                auto & L = W.L[il];
                const std::string p = "blk." + std::to_string(il) + ".";
                L.attn_norm = ld.vec(A, p + "attn_norm.weight");
                L.ffn_norm = ld.vec(A, p + "ffn_norm.weight");
                L.q = ld.rows(A, p + "attn_q.weight", q0, qn);
                L.k = ld.rows(A, p + "attn_k.weight", k0, kn);
                L.v = ld.rows(A, p + "attn_v.weight", k0, kn);
                L.o = ld.cols(A, p + "attn_output.weight", q0, qn);
                L.gate = ld.rows(A, p + "ffn_gate.weight", sh.ff_start, sh.ff_count);
                L.up = ld.rows(A, p + "ffn_up.weight", sh.ff_start, sh.ff_count);
                L.down = ld.cols(A, p + "ffn_down.weight", sh.ff_start, sh.ff_count);
                if (d.has_qkv_bias) {
                    L.qb = ld.vec(A, p + "attn_q.bias", q0, qn);
                    L.kb = ld.vec(A, p + "attn_k.bias", k0, kn);
                    L.vb = ld.vec(A, p + "attn_v.bias", k0, kn);
                }
                if (d.has_qk_norm) {
                    L.qn = ld.vec(A, p + "attn_q_norm.weight");
                    L.kn = ld.vec(A, p + "attn_k_norm.weight");
                }
            }
            std::fprintf(stderr, "[mofu] generic-dense: rank=%d gpu=%d weights=%.2f GiB q_heads=%d kv_heads=%d ff=%d vocab=%d%s\n",
                         r, W.dev, double(A.used) / double(1u << 30), sh.q_head_count, sh.kv_head_count, sh.ff_count,
                         sh.vocab_count, m->host_embd ? " token_embd=host" : "");
        }
        m_ = std::move(m);
    }

private:
    rdna4::GenericDenseOptions opt_;
    std::shared_ptr<Model> m_;
};

} // namespace
} // namespace gd

namespace rdna4 {
std::unique_ptr<ModelBackend> generic_dense_backend(GenericDenseOptions options) {
    return std::make_unique<gd::Backend>(std::move(options));
}
} // namespace rdna4
