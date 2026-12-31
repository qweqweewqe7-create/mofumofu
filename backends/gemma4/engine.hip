#include <rdna4/autotuner.hpp>
#include <rdna4/runtime/autotune_timer.hpp>
#include <rdna4/runtime/device_clear.hpp>
#include <fstream>
#include <type_traits>
#include "engine_impl.hpp"
#include "kernels_blocks.hpp"
#include "kernels_fast.hpp"
#include "kernels_ref.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace g4 {

namespace {

#include "fitq.inc"

bool upload_float_vec(int dev, const GGUFFile & f, const std::string & name,
                      bool required, float *& d_out, std::string & err) {
    d_out = nullptr;
    const auto * ti = f.find_tensor(name);
    if (!ti) {
        if (required) {
            err = "Missing required tensor: " + name;
            return false;
        }
        return true;
    }
    std::vector<uint8_t> raw(ti->nbytes);
    if (!f.read_tensor(*ti, raw.data())) {
        err = "Failed reading tensor: " + name;
        return false;
    }
    const int64_t total_elems = ti->ne[0] * ti->ne[1] * ti->ne[2] * ti->ne[3];
    std::vector<float> fp32((size_t)total_elems);
    if (!dequant_row(ti->type, raw.data(), total_elems, fp32.data())) {
        err = "Unsupported norm/1D tensor type for " + name + ": " + ggml_type_name(ti->type);
        return false;
    }
    G4_HIP_CHECK(hipSetDevice(dev), err);
    G4_HIP_CHECK(hipMalloc((void **)&d_out, fp32.size() * sizeof(float)), err);
    G4_HIP_CHECK(hipMemcpy(d_out, fp32.data(), fp32.size() * sizeof(float), hipMemcpyHostToDevice), err);
    return true;
}

bool upload_fp8_row_prescales(int dev, GGMLType type, const uint8_t * host_data,
                              int32_t rows, int32_t cols, float *& d_fp8_ps, std::string & err) {
    d_fp8_ps = nullptr;
    if ((type != GGMLType::Q4_K && type != GGMLType::Q6_K) || rows <= 0 || cols <= 0 || (cols & 255) != 0) {
        return true;
    }
    const int32_t n_sb = cols >> 8;
    std::vector<float> ps((size_t)rows, 64.0f);
    if (type == GGMLType::Q4_K) {
        const auto * blocks = (const block_q4_K *)host_data;
        for (int32_t r = 0; r < rows; ++r) {
            const block_q4_K * row = blocks + (size_t)r * n_sb;
            float amax = 0.0f;
            for (int32_t ib = 0; ib < n_sb; ++ib) {
                const float dw   = fp16_to_fp32(row[ib].d);
                const float dmin = fp16_to_fp32(row[ib].dmin);
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc = 0, mm = 0;
                    get_scale_min_k4(j, row[ib].scales, sc, mm);
                    const float lo = -dmin * (float)mm;
                    const float hi = dw * (float)sc * 15.0f + lo;
                    amax = std::max(amax, std::max(std::fabs(lo), std::fabs(hi)));
                }
            }
            ps[(size_t)r] = (amax > 1e-12f) ? std::min(4096.0f, std::max(1e-3f, 240.0f / amax)) : 1.0f;
        }
    } else {
        const auto * blocks = (const block_q6_K *)host_data;
        for (int32_t r = 0; r < rows; ++r) {
            const block_q6_K * row = blocks + (size_t)r * n_sb;
            float amax = 0.0f;
            for (int32_t ib = 0; ib < n_sb; ++ib) {
                const float d = std::fabs(fp16_to_fp32(row[ib].d));
                for (int s = 0; s < 16; ++s) {
                    amax = std::max(amax, d * std::fabs((float)row[ib].scales[s]) * 32.0f);
                }
            }
            ps[(size_t)r] = (amax > 1e-12f) ? std::min(4096.0f, std::max(1e-3f, 240.0f / amax)) : 1.0f;
        }
    }
    G4_HIP_CHECK(hipSetDevice(dev), err);
    G4_HIP_CHECK(hipMalloc((void **)&d_fp8_ps, ps.size() * sizeof(float)), err);
    G4_HIP_CHECK(hipMemcpy(d_fp8_ps, ps.data(), ps.size() * sizeof(float), hipMemcpyHostToDevice), err);
    return true;
}

bool upload_weight_row_slice(int dev, const GGUFFile & f, const std::string & name,
                             int32_t row_start, int32_t row_count, bool required,
                             DevWeight & dst, std::string & err) {
    dst = {};
    const auto * ti = f.find_tensor(name);
    if (!ti) {
        if (required) {
            err = "Missing required weight tensor: " + name;
            return false;
        }
        return true;
    }
    const int32_t K = (int32_t)ti->ne[0];
    const size_t row_bytes = ggml_row_bytes(ti->type, K);
    const size_t slice_off = (size_t)row_start * row_bytes;
    const size_t slice_len = (size_t)row_count * row_bytes;

    std::vector<uint8_t> host_buf(slice_len);
    if (!f.read_tensor_slice(*ti, slice_off, host_buf.data(), slice_len)) {
        err = "Failed reading row slice of " + name;
        return false;
    }
    G4_HIP_CHECK(hipSetDevice(dev), err);
    G4_HIP_CHECK(hipMalloc(&dst.ptr, slice_len), err);
    G4_HIP_CHECK(hipMemcpy(dst.ptr, host_buf.data(), slice_len, hipMemcpyHostToDevice), err);
    dst.type = ti->type;
    dst.rows = row_count;
    dst.cols = K;
    dst.nbytes = slice_len;
    if (!upload_fp8_row_prescales(dev, ti->type, host_buf.data(), row_count, K, dst.d_fp8_ps, err)) {
        dst.free_on(dev);
        return false;
    }
    return true;
}

bool upload_weight_full(int dev, const GGUFFile & f, const std::string & name,
                        bool required, DevWeight & dst, std::string & err) {
    const auto * ti = f.find_tensor(name);
    if (!ti) {
        dst = {};
        if (required) { err = "Missing required weight tensor: " + name; return false; }
        return true;
    }
    return upload_weight_row_slice(dev, f, name, 0, (int32_t)ti->ne[1], required, dst, err);
}

bool upload_weight_col_slice(int dev, const GGUFFile & f, const std::string & name,
                             int32_t col_start, int32_t col_count,
                             DevWeight & dst, std::string & err) {
    dst = {};
    const auto * ti = f.find_tensor(name);
    if (!ti) {
        err = "Missing required weight tensor: " + name;
        return false;
    }
    const uint32_t bs = ggml_block_size(ti->type);
    const uint32_t tb = ggml_type_bytes(ti->type);
    if (bs == 0 || (col_start % (int32_t)bs) != 0 || (col_count % (int32_t)bs) != 0) {
        err = "Column slice not block-aligned for " + name;
        return false;
    }
    const int32_t K = (int32_t)ti->ne[0];
    const int32_t N = (int32_t)ti->ne[1];
    const size_t full_row_bytes  = ggml_row_bytes(ti->type, K);
    const size_t slice_row_off   = (size_t)(col_start / (int32_t)bs) * tb;
    const size_t slice_row_bytes = (size_t)(col_count / (int32_t)bs) * tb;
    const size_t total_dst_bytes = (size_t)N * slice_row_bytes;

    std::vector<uint8_t> dst_host(total_dst_bytes);
    const int32_t chunk_rows = std::max(1, (int32_t)((64ull << 20) / std::max<size_t>(1, full_row_bytes)));
    std::vector<uint8_t> src_chunk((size_t)chunk_rows * full_row_bytes);

    for (int32_t r0 = 0; r0 < N; r0 += chunk_rows) {
        const int32_t r_cnt = std::min(chunk_rows, N - r0);
        const size_t read_bytes = (size_t)r_cnt * full_row_bytes;
        if (!f.read_tensor_slice(*ti, (size_t)r0 * full_row_bytes, src_chunk.data(), read_bytes)) {
            err = "Failed reading column slice of " + name;
            return false;
        }
        for (int32_t i = 0; i < r_cnt; ++i) {
            std::memcpy(
                dst_host.data() + (size_t)(r0 + i) * slice_row_bytes,
                src_chunk.data() + (size_t)i * full_row_bytes + slice_row_off,
                slice_row_bytes);
        }
    }

    G4_HIP_CHECK(hipSetDevice(dev), err);
    G4_HIP_CHECK(hipMalloc(&dst.ptr, total_dst_bytes), err);
    G4_HIP_CHECK(hipMemcpy(dst.ptr, dst_host.data(), total_dst_bytes, hipMemcpyHostToDevice), err);
    dst.type = ti->type;
    dst.rows = N;
    dst.cols = col_count;
    dst.nbytes = total_dst_bytes;
    if (!upload_fp8_row_prescales(dev, ti->type, dst_host.data(), N, col_count, dst.d_fp8_ps, err)) {
        dst.free_on(dev);
        return false;
    }
    return true;
}

template <typename T>
bool dev_alloc(int dev, T *& ptr, size_t count, std::string & err) {
    ptr = nullptr;
    if (count == 0) return true;
    G4_HIP_CHECK(hipSetDevice(dev), err);
    G4_HIP_CHECK(hipMalloc((void **)&ptr, count * sizeof(T)), err);
    return true;
}

template <typename T>
void dev_free(int dev, T *& ptr) {
    if (ptr) {
        (void)hipSetDevice(dev);
        (void)hipFree(ptr);
        ptr = nullptr;
    }
}

// Rows of a prefill chunk above which a matrix of DevWeight::blocks_fp8 takes the FP8 tiles (128 rows a tile).
constexpr int32_t kBlocksFp8MinRows = 16;

inline void linear_dispatch(
    hipStream_t stream, bool use_fast, const DevWeight & W,
    const float * X_fp32, const block_q8_1 * X_q8, float * Y, int32_t M,
    const uint16_t * X_f16 = nullptr,
    const uint8_t * X_fp8 = nullptr, const float * X_fp8_sc = nullptr,
    bool x_tiled = false, bool swizzle = false) {
    if (W.fit.bits) return fit_linear(stream,W,X_fp32,Y,M);
    if (use_fast) {
        if (M <= 4) {
            if (X_q8 && launch_gemv_q8_1_fast(stream, W.type, W.ptr, X_q8, Y, M, W.rows, W.cols)) return;
        } else {
            if (X_fp8 && X_fp8_sc && launch_gemm_wmma_fp8x_fast(stream, W.type, W.ptr, W.d_fp8_ps, X_fp8, X_fp8_sc, Y, M, W.rows, W.cols)) return;
            if (X_f16 && W.blocks_fp8 && M > kBlocksFp8MinRows && !x_tiled && !swizzle)
                return launch_block_tiles_fp8(stream, W.type, W.ptr, X_f16, Y, M, W.rows, W.cols, W.blocks_fp8);
            if (X_f16 && launch_gemm_wmma_f16x_fast(stream, W.type, W.ptr, X_f16, Y, M, W.rows, W.cols, x_tiled, swizzle)) return;
            if (X_q8 && launch_gemm_wmma_q8_1_fast(stream, W.type, W.ptr, X_q8, Y, M, W.rows, W.cols)) return;
        }
    }
    launch_matmul_quant_ref(stream, W.type, W.ptr, X_fp32, Y, M, W.rows, W.cols);
}

} // namespace

bool EngineImpl::load_draft(const std::string & draft_path, std::string & err) {
    GGUFFile df;
    if (!df.open(draft_path, err)) return false;
    if (!draft_cfg.parse_from_gguf(df, cfg, err)) return false;

    for (int r = 0; r < plan.n_ranks; ++r) {
        auto & rs = ranks[r];
        auto & ds = rs.draft;
        const auto & sl = plan.rank[r];
        const int dev = rs.dev_id;

        if (!upload_weight_full(dev, df, "nextn.pre_projection.weight", true, ds.pre_proj, err) ||
            !upload_weight_full(dev, df, "nextn.post_projection.weight", true, ds.post_proj, err) ||
            !upload_weight_row_slice(dev, df, "token_embd.weight",
                                     sl.vocab_start, sl.vocab_count, true, ds.output, err) ||
            !upload_float_vec(dev, df, "output_norm.weight", true, ds.output_norm, err)) {
            return false;
        }

        ds.layers.resize((size_t)draft_cfg.n_layer);
        int32_t max_q_dim = 0, max_ff = 0;

        for (int32_t il = 0; il < draft_cfg.n_layer; ++il) {
            const auto & ls = draft_cfg.layers[(size_t)il];
            auto & dl = ds.layers[(size_t)il];
            const std::string pfx = "blk." + std::to_string(il) + ".";

            // Match draft Q/O split to target layer 58 (SWA) or 59 (Global) KV head split!
            const int32_t kv_start = ls.is_swa ? sl.swa_kv_start : sl.glb_kv_start;
            const int32_t kv_count = ls.is_swa ? sl.swa_kv_count : sl.glb_kv_count;
            const int32_t gqa      = std::max(1, ls.n_head_q / std::max(1, ls.n_head_kv));
            const int32_t q_start  = kv_start * gqa;
            const int32_t q_count  = kv_count * gqa;
            dl.q_heads_local = q_count;

            const int32_t q_dim_local = q_count * ls.head_dim;
            max_q_dim = std::max(max_q_dim, q_dim_local);
            max_ff    = std::max(max_ff, ls.d_ff);

            if (!upload_float_vec(dev, df, pfx + "attn_norm.weight", true, dl.attn_norm, err) ||
                !upload_float_vec(dev, df, pfx + "attn_q_norm.weight", true, dl.attn_q_norm, err) ||
                !upload_float_vec(dev, df, pfx + "post_attention_norm.weight", true, dl.attn_post_norm, err) ||
                !upload_float_vec(dev, df, pfx + "ffn_norm.weight", true, dl.ffn_norm, err) ||
                !upload_float_vec(dev, df, pfx + "post_ffw_norm.weight", true, dl.ffn_post_norm, err) ||
                !upload_float_vec(dev, df, pfx + "layer_output_scale.weight", false, dl.out_scale, err)) {
                return false;
            }
            if (!ls.is_swa) {
                const std::string rf = df.find_tensor(pfx + "rope_freqs.weight")
                    ? (pfx + "rope_freqs.weight") : "rope_freqs.weight";
                if (!upload_float_vec(dev, df, rf, false, dl.rope_freqs, err)) return false;
            }
            if (!upload_weight_row_slice(dev, df, pfx + "attn_q.weight",
                                         q_start * ls.head_dim, q_dim_local, true, dl.wq, err) ||
                !upload_weight_col_slice(dev, df, pfx + "attn_output.weight",
                                         q_start * ls.head_dim, q_dim_local, dl.wo, err) ||
                !upload_weight_full(dev, df, pfx + "ffn_gate.weight", true, dl.ffn_gate, err) ||
                !upload_weight_full(dev, df, pfx + "ffn_up.weight",   true, dl.ffn_up,   err) ||
                !upload_weight_full(dev, df, pfx + "ffn_down.weight", true, dl.ffn_down, err)) {
                return false;
            }
        }

        const int32_t max_q8_k = std::max({2 * draft_cfg.n_embd_backbone, max_q_dim, max_ff, draft_cfg.n_embd});
        if (!dev_alloc(dev, ds.d_xh,      4ull * (2 * draft_cfg.n_embd_backbone), err) ||
            !dev_alloc(dev, ds.d_x,       4ull * draft_cfg.n_embd, err) ||
            !dev_alloc(dev, ds.d_norm,    4ull * draft_cfg.n_embd, err) ||
            !dev_alloc(dev, ds.d_q,       4ull * max_q_dim, err) ||
            !dev_alloc(dev, ds.d_attn,    4ull * max_q_dim, err) ||
            !dev_alloc(dev, ds.d_proj,    4ull * draft_cfg.n_embd, err) ||
            !dev_alloc(dev, ds.d_ff_gate, 4ull * max_ff, err) ||
            !dev_alloc(dev, ds.d_ff_up,   4ull * max_ff, err) ||
            !dev_alloc(dev, ds.d_h_cur,   4ull * draft_cfg.n_embd_backbone, err) ||
            !dev_alloc(dev, ds.d_q8,      4ull * (max_q8_k / 32), err)) {
            return false;
        }
        const size_t topk_scr = (size_t)topk_scratch_elems(4, sl.vocab_count, kDraftTopkMax);
        if (!dev_alloc(dev, ds.d_topk_scr_val, topk_scr, err) ||
            !dev_alloc(dev, ds.d_topk_scr_id,  topk_scr, err) ||
            !dev_alloc(dev, ds.d_topk_val, 4ull * kDraftTopkMax, err) ||
            !dev_alloc(dev, ds.d_topk_id,  4ull * kDraftTopkMax, err)) {
            return false;
        }
        G4_HIP_CHECK(hipSetDevice(dev), err);
        if (hipHostMalloc((void **)&ds.h_topk_val, 4ull * kDraftTopkMax * sizeof(float), hipHostMallocDefault) != hipSuccess) ds.h_topk_val = nullptr;
        if (hipHostMalloc((void **)&ds.h_topk_id,  4ull * kDraftTopkMax * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) ds.h_topk_id = nullptr;
        if (hipHostMalloc((void **)&ds.h_io, 8 * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) ds.h_io = nullptr;
        ds.loaded = true;
    }

    has_draft = true;
    if (params.verbose >= 1) {
        std::fprintf(stderr, "[g4] Loaded MTP draft '%s': layers=%d embd=%d backbone=%d vocab=%d\n",
            draft_path.c_str(), draft_cfg.n_layer, draft_cfg.n_embd, draft_cfg.n_embd_backbone, draft_cfg.n_vocab);
    }
    return true;
}

bool EngineImpl::load(const g4_load_params_t & p, const g4_tune_params_t * tune, std::string & err) {
    destroy();
    params = p;
    if (!p.model_path || !p.model_path[0]) {
        err = "model_path is empty";
        return false;
    }
    if (p.max_ctx <= 0 || p.max_batch <= 0 ||
        (p.parallel_mode != G4_PARALLEL_SINGLE && p.parallel_mode != G4_PARALLEL_TP2) ||
        (p.parallel_mode == G4_PARALLEL_TP2 && p.dev_small == p.dev_large)) {
        err = "invalid context, batch or parallel mode";
        return false;
    }
    const auto setting = [](int value, const char * key, int fallback) {
        if (value != -1) return value;
        const auto * env = std::getenv(key);
        return env ? std::atoi(env) : fallback;
    };
    const auto t = tune ? *tune : g4_default_tune_params();
    const auto valid = [](int v, int min, int max) { return v == -1 || (v >= min && v <= max); };
    if (!valid(t.pp_overlap, 0, 1) || !valid(t.pp_chunks, 2, DevRankState::kPipeMaxChunks) ||
        !valid(t.pp_ar_blocks, 1, TP2AllReduceRing::kMaxBlocks) || !valid(t.fp8x, 0, 3) ||
        !valid(t.f16x, 0, 1) || !valid(t.use_graph, 0, 1)) {
        err = "invalid g4_load_ex compute tuning values";
        return false;
    }
    profile_decode = setting(-1, "G4_PROFILE", 0) != 0;
    profile_prefill = setting(-1, "G4_PROFILE_PP", 0) != 0;
    use_graph = setting(t.use_graph, "G4_USE_GRAPH", 0) != 0;
    verify_graph = setting(-1, "G4_VERIFY_GRAPH", 0) != 0;
    f16x = setting(t.f16x, "G4_F16X", 1) != 0;
    q32_i8 = setting(-1, "G4_Q32_I8", 1) != 0;
    fp8x = setting(t.fp8x, "G4_FP8X", 0);
    pp_overlap = setting(t.pp_overlap, "G4_PP_OVERLAP", 1) != 0;
    chunk_attention = setting(-1, "MOFU_G4_PP_ATTN_CHUNKS", 1) != 0;
    pp_chunks = std::clamp(setting(t.pp_chunks, "G4_PP_CHUNKS", 2), 2, DevRankState::kPipeMaxChunks);
    pp_ar_blocks = std::clamp(setting(t.pp_ar_blocks, "G4_PP_AR_BLOCKS", 8), 1, TP2AllReduceRing::kMaxBlocks);

    GGUFFile gguf;
    if (!gguf.open(p.model_path, err)) return false;
    if (!cfg.parse_from_gguf(gguf, err)) return false;

    plan = TPShardPlan::make(cfg, p.parallel_mode, tune);
    FitReader reader;
    const char *path = t.fitq_path ? t.fitq_path : std::getenv("G4_FITQ");
    const bool fit = path && *path;
    if (fit) {
        if (plan.n_ranks!=2 || cfg.n_layer!=60 || cfg.n_embd!=5376 || cfg.n_vocab!=262144) {
            err="FITQ requires Gemma4 31B TP2 and a matching tokenizer GGUF"; return false;
        }
        if (!reader.open(path,err) || !reader.check_shapes(gguf,err)) return false;
        cfg.tied_output=false;
        // O-projection input rotations span exactly half of all query heads.
        // FFN down uses 512-wide rotations. Untuned callers keep the original split.
        const int ff=t.ff0_blocks == -1 ? 14*512 : plan.rank[0].ff_count;
        if (ff % 512 || (t.swa_kv0 != -1 && t.swa_kv0 != 8) ||
            (t.glb_kv0 != -1 && t.glb_kv0 != 2)) {
            err="FITQ requires equal KV head shards and 512-aligned FFN shards"; return false;
        }
        for(int r=0;r<2;r++) {
            auto &sl=plan.rank[r];
            sl={r*8,8,r*16,16, r*2,2,r*16,16, r*ff,r?21504-ff:ff, sl.vocab_start,sl.vocab_count};
        }
        std::fprintf(stderr,"[g4] FITQ TP2 %s (GGUF supplies config, RoPE and vocabulary)\n",path);
    }

    int dev_count = 0;
    G4_HIP_CHECK(hipGetDeviceCount(&dev_count), err);
    const int devs[2] = {
        (plan.n_ranks == 1) ? p.dev_large : p.dev_small,
        p.dev_large
    };
    for (int r = 0; r < plan.n_ranks; ++r) {
        if (devs[r] < 0 || devs[r] >= dev_count) {
            err = "Requested GPU device ordinal out of range";
            return false;
        }
    }

    if (p.verbose >= 1 && !fit) {
        auto budget = estimate_vram_budget(cfg, gguf, plan, p.max_ctx, p.kv_mode);
        std::fprintf(stderr,
            "[g4] Loaded GGUF '%s': arch=%s layers=%d embd=%d vocab=%d mode=%s kv=%s fast=%d ctx=%d\n",
            p.model_path, cfg.arch.c_str(), cfg.n_layer, cfg.n_embd, cfg.n_vocab,
            plan.n_ranks == 2 ? "TP2" : "SINGLE",
            p.kv_mode == G4_KV_SINGLE_V ? "1-buf-V(k_eq_v)" : "2-buf-KV",
            p.fast_kernels, p.max_ctx);
        for (int r = 0; r < plan.n_ranks; ++r) {
            std::fprintf(stderr,
                "[g4]   rank %d (dev %d): est VRAM = %.2f GiB (W=%.2f, KV_glb=%.2f, KV_swa=%.2f, scr=%.2f)\n",
                r, devs[r], budget.total_gib(r), budget.weights_gib[r],
                budget.kv_global_gib[r], budget.kv_swa_gib[r], budget.scratch_gib[r]);
        }
    }

    if (plan.n_ranks == 2) {
        const size_t max_ar_elems = (size_t)p.max_batch * (size_t)cfg.n_embd;
        if (!ar_ring.init(devs[0], devs[1], max_ar_elems, p.ar_timeout_ms, err)) {
            destroy();
            return false;
        }
    }
    if (hipHostMalloc((void **)&h_step_args, sizeof(G4StepArgs), hipHostMallocMapped) == hipSuccess) {
        std::memset(h_step_args, 0, sizeof(G4StepArgs));
    } else {
        h_step_args = nullptr;
    }

    for (int r = 0; r < plan.n_ranks; ++r) {
        auto & rs = ranks[r];
        const auto & sl = plan.rank[r];
        rs.dev_id = devs[r];
        G4_HIP_CHECK(hipSetDevice(rs.dev_id), err);
        G4_HIP_CHECK(hipStreamCreateWithFlags(&rs.stream, hipStreamNonBlocking), err);
        {
            int prio_lo = 0, prio_hi = 0;
            (void)hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
            G4_HIP_CHECK(hipStreamCreateWithPriority(&rs.ar_stream, hipStreamNonBlocking, prio_hi), err);
            for (int c = 0; c < DevRankState::kPipeMaxChunks; ++c) {
                G4_HIP_CHECK(hipEventCreateWithFlags(&rs.ev_wo[c],  hipEventDisableTiming), err);
                G4_HIP_CHECK(hipEventCreateWithFlags(&rs.ev_ar1[c], hipEventDisableTiming), err);
                G4_HIP_CHECK(hipEventCreateWithFlags(&rs.ev_ffn[c], hipEventDisableTiming), err);
                G4_HIP_CHECK(hipEventCreateWithFlags(&rs.ev_ar2[c], hipEventDisableTiming), err);
            }
        }

        if (fit) {
            if (!dev_alloc(rs.dev_id,rs.fit_tmp,size_t(p.max_batch)*(16384*5/4+2),err)) {
                destroy(); return false;
            }
            reader.scratch=rs.fit_tmp;
            reader.uploaded=0;
        }
        auto vector_load=[&](const std::string &name,bool required,float *&dst,std::string &msg){
            if (fit && name.find("rope_freqs")==std::string::npos) return reader.vec(name,dst,msg);
            return upload_float_vec(rs.dev_id,gguf,name,required,dst,msg);
        };
        auto rows_load=[&](const std::string &name,int start,int count,bool required,DevWeight &w,std::string &msg){
            if (fit) return reader.matrix(name,start,count,false,w,msg);
            return upload_weight_row_slice(rs.dev_id,gguf,name,start,count,required,w,msg);
        };
        auto cols_load=[&](const std::string &name,int start,int count,DevWeight &w,std::string &msg){
            if (fit) return reader.matrix(name,start,count,true,w,msg);
            return upload_weight_col_slice(rs.dev_id,gguf,name,start,count,w,msg);
        };
        if (!rows_load("token_embd.weight",
                                     sl.vocab_start, sl.vocab_count, true, rs.tok_embd, err)) {
            destroy(); return false;
        }
        if (cfg.tied_output) {
            rs.output = rs.tok_embd;
            rs.output_owned = false;
        } else {
            if (!rows_load("output.weight",
                                         sl.vocab_start, sl.vocab_count, true, rs.output, err)) {
                destroy(); return false;
            }
            rs.output_owned = true;
        }
        if (!vector_load("output_norm.weight", true, rs.output_norm, err)) {
            destroy(); return false;
        }

        rs.layers.resize((size_t)cfg.n_layer);
        int32_t max_q_dim_local = 0;
        int32_t max_kv_dim_local = 0;
        int32_t max_q_heads_local = 0;
        int32_t max_head_dim = 0;

        for (int32_t il = 0; il < cfg.n_layer; ++il) {
            const auto & ls = cfg.layers[(size_t)il];
            auto & dl = rs.layers[(size_t)il];
            const std::string pfx = "blk." + std::to_string(il) + ".";

            const int32_t q_start  = ls.is_swa ? sl.swa_q_start  : sl.glb_q_start;
            const int32_t q_count  = ls.is_swa ? sl.swa_q_count  : sl.glb_q_count;
            const int32_t kv_start = ls.is_swa ? sl.swa_kv_start : sl.glb_kv_start;
            const int32_t kv_count = ls.is_swa ? sl.swa_kv_count : sl.glb_kv_count;

            const int32_t q_dim_local  = q_count * ls.head_dim;
            const int32_t kv_dim_local = kv_count * ls.head_dim;
            max_q_dim_local   = std::max(max_q_dim_local,  q_dim_local);
            max_kv_dim_local  = std::max(max_kv_dim_local, kv_dim_local);
            max_q_heads_local = std::max(max_q_heads_local, q_count);
            max_head_dim      = std::max(max_head_dim, ls.head_dim);

            if (!vector_load(pfx + "attn_norm.weight", true, dl.attn_norm, err) ||
                !vector_load(pfx + "attn_q_norm.weight", true, dl.attn_q_norm, err) ||
                !vector_load(pfx + "attn_k_norm.weight", ls.has_kv, dl.attn_k_norm, err) ||
                !vector_load(pfx + "post_attention_norm.weight", true, dl.attn_post_norm, err) ||
                !vector_load(pfx + "ffn_norm.weight", true, dl.ffn_norm, err) ||
                !vector_load(pfx + "post_ffw_norm.weight", true, dl.ffn_post_norm, err) ||
                !vector_load(pfx + "layer_output_scale.weight", false, dl.out_scale, err)) {
                destroy(); return false;
            }
            if (!ls.is_swa) {
                const std::string rf_name = gguf.find_tensor(pfx + "rope_freqs.weight")
                    ? (pfx + "rope_freqs.weight") : "rope_freqs.weight";
                if (!vector_load(rf_name, false, dl.rope_freqs, err)) {
                    destroy(); return false;
                }
            }

            if (!rows_load(pfx + "attn_q.weight",
                                         q_start * ls.head_dim, q_dim_local, true, dl.wq, err)) {
                destroy(); return false;
            }
            if (ls.has_kv) {
                if (!rows_load(pfx + "attn_k.weight",
                                             kv_start * ls.head_dim, kv_dim_local, true, dl.wk, err)) {
                    destroy(); return false;
                }
                if (!ls.k_eq_v) {
                    if (!rows_load(pfx + "attn_v.weight",
                                                 kv_start * ls.head_dim, kv_dim_local, true, dl.wv, err)) {
                        destroy(); return false;
                    }
                }
            }
            if (!cols_load(pfx + "attn_output.weight",
                                         q_start * ls.head_dim, q_dim_local, dl.wo, err)) {
                destroy(); return false;
            }

            if (!rows_load(pfx + "ffn_gate.weight",
                                         sl.ff_start, sl.ff_count, true, dl.ffn_gate, err) ||
                !rows_load(pfx + "ffn_up.weight",
                                         sl.ff_start, sl.ff_count, true, dl.ffn_up, err) ||
                !cols_load(pfx + "ffn_down.weight",
                                         sl.ff_start, sl.ff_count, dl.ffn_down, err)) {
                destroy(); return false;
            }

            if (ls.has_kv) {
                dl.kv_capacity = ls.is_swa ? std::min(p.max_ctx, cfg.n_swa_win + p.max_batch) : p.max_ctx;
                const size_t n_q_elems = (size_t)kv_count * (size_t)dl.kv_capacity * (size_t)ls.head_dim;
                const size_t n_d_elems = n_q_elems / 32;
                const bool use_single_v = (p.kv_mode == G4_KV_SINGLE_V && !ls.is_swa && ls.k_eq_v);
                if (!dev_alloc(rs.dev_id, dl.v_qs, n_q_elems, err) ||
                    !dev_alloc(rs.dev_id, dl.v_d,  n_d_elems, err)) { destroy(); return false; }
                G4_HIP_CHECK(rdna4::runtime::clear_device(dl.v_qs, n_q_elems * sizeof(int8_t)), err);
                G4_HIP_CHECK(rdna4::runtime::clear_device(dl.v_d, n_d_elems * sizeof(uint16_t)), err);
                if (!use_single_v) {
                    if (!dev_alloc(rs.dev_id, dl.k_qs, n_q_elems, err) ||
                        !dev_alloc(rs.dev_id, dl.k_d,  n_d_elems, err)) { destroy(); return false; }
                    G4_HIP_CHECK(rdna4::runtime::clear_device(dl.k_qs, n_q_elems * sizeof(int8_t)), err);
                    G4_HIP_CHECK(rdna4::runtime::clear_device(dl.k_d, n_d_elems * sizeof(uint16_t)), err);
                }
            }
        }

        if(fit) std::fprintf(stderr,"[g4] FITQ rank %d weights %.3f GiB\n",r,reader.uploaded/1073741824.0);
        const size_t B = (size_t)std::max(1, p.max_batch);
        const size_t B_tile = (B + 127ull) & ~127ull;
        const size_t B_ff_gate = std::max<size_t>(B, (B_tile + 1) / 2);
        const int32_t logits_cap = std::max(4, std::min(p.max_batch, 64));
        rs.logits_cap_rows = logits_cap;
        const int32_t max_q8_dim = std::max({cfg.n_embd, max_q_dim_local, sl.ff_count});
        const size_t fd_partial_elems = (size_t)rs.fd_max_splits * 4ull * (size_t)max_q_heads_local * (size_t)(max_head_dim + 2);

        if (!dev_alloc(rs.dev_id, rs.d_tokens,     B, err) ||
            !dev_alloc(rs.dev_id, rs.d_positions,  B, err) ||
            !dev_alloc(rs.dev_id, rs.d_reach,      B, err) ||
            !dev_alloc(rs.dev_id, rs.d_x,          B * cfg.n_embd, err) ||
            !dev_alloc(rs.dev_id, rs.d_norm,       B * cfg.n_embd, err) ||
            !dev_alloc(rs.dev_id, rs.d_q,          B * max_q_dim_local, err) ||
            !dev_alloc(rs.dev_id, rs.d_k,          B * max_kv_dim_local, err) ||
            !dev_alloc(rs.dev_id, rs.d_v,          B * max_kv_dim_local, err) ||
            !dev_alloc(rs.dev_id, rs.d_attn_out,   B * max_q_dim_local, err) ||
            !dev_alloc(rs.dev_id, rs.d_proj,       B * cfg.n_embd, err) ||
            !dev_alloc(rs.dev_id, rs.d_ff_gate,    B_ff_gate * sl.ff_count + 64, err) ||
            !dev_alloc(rs.dev_id, rs.d_ff_up,      B * sl.ff_count, err) ||
            !dev_alloc(rs.dev_id, rs.d_h_nextn,    B * cfg.n_embd, err) ||
            !dev_alloc(rs.dev_id, rs.d_logits,     (size_t)logits_cap * sl.vocab_count, err) ||
            !dev_alloc(rs.dev_id, rs.d_q8_act,     B_tile * (size_t)(max_q8_dim / 32) + 8, err) ||
            !dev_alloc(rs.dev_id, rs.d_x_f16,      B_tile * (size_t)max_q8_dim, err) ||
            !dev_alloc(rs.dev_id, rs.d_x_fp8_sc,   B * (size_t)((max_q8_dim + 255) / 256), err) ||
            !dev_alloc(rs.dev_id, rs.d_fd_partial, fd_partial_elems, err) ||
            !dev_alloc(rs.dev_id, rs.d_prof_stamps, (size_t)(cfg.n_layer * 10 + 16), err)) {
            destroy(); return false;
        }
        int wkhz = 100000;
        (void)hipDeviceGetAttribute(&wkhz, hipDeviceAttributeWallClockRate, rs.dev_id);
        rs.wall_clock_khz = (wkhz > 0) ? wkhz : 100000;
        const size_t pinned_cap = (size_t)logits_cap * (size_t)sl.vocab_count;
        if (hipHostMalloc(&rs.h_logits_pinned, pinned_cap * sizeof(float), hipHostMallocDefault) != hipSuccess) {
            rs.h_logits_pinned = nullptr;
        }
        if (h_step_args) {
            if (hipHostGetDevicePointer((void **)&rs.d_step_args, h_step_args, 0) != hipSuccess) {
                rs.d_step_args = nullptr;
            }
        }
    }

    auto is_k_quant = [](const DevWeight & w) {
        return !w.ptr || ((w.cols & 255) == 0 && (w.type == GGMLType::Q4_K || w.type == GGMLType::Q6_K));
    };
    auto is_f16x_quant = [&](const DevWeight & w) {
        return is_k_quant(w) ||
               ((w.cols & 31) == 0 && (w.type == GGMLType::Q4_0 || w.type == GGMLType::Q8_0)) || reads_blocks(w.type, w.cols);
    };
    // MOFU_G4_Q40_PIPE=0 keeps prefill of Q4_0 / Q8_0 weights out of the AllReduce pipeline. Both give the same bits.
    q32_pipe = !fit && setting(-1, "MOFU_G4_Q40_PIPE", 1) != 0;
    for (int r = 0; r < plan.n_ranks; ++r) {
        if ((plan.rank[r].ff_count & 31) != 0) q32_pipe = false;
        for (const auto & l : ranks[r].layers)
            for (const auto * w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.ffn_gate, &l.ffn_up, &l.ffn_down})
                if (w->ptr && ((w->cols & 31) != 0 || (w->type != GGMLType::Q4_0 && w->type != GGMLType::Q8_0))) q32_pipe = false;
    }
    has_all_k_quants = true;
    has_all_f16x_quants = true;
    f16x_tiles = true;
    for (int r = 0; r < plan.n_ranks; ++r) {
        const auto & rs = ranks[r];
        if (!is_k_quant(rs.output))    has_all_k_quants = false;
        if (!is_f16x_quant(rs.output)) has_all_f16x_quants = false;
        // The head packs its own linear FP16 input; its format does not constrain layer tiles.
        for (const auto & dl : rs.layers) {
            for (const auto * w : {&dl.wq, &dl.wk, &dl.wv, &dl.wo, &dl.ffn_gate, &dl.ffn_up, &dl.ffn_down}) {
                if (!is_k_quant(*w))    has_all_k_quants = false;
                if (!is_f16x_quant(*w)) has_all_f16x_quants = false;
                if (w->ptr && !native_blocks(w->type)) f16x_tiles = false;
            }
        }
    }

    if (p.draft_path && p.draft_path[0]) {
        if (!load_draft(p.draft_path, err)) {
            destroy();
            return false;
        }
    }

    if (t.autotune) {
        try {
            tune_prefill(*static_cast<const rdna4::AutotuneConfig *>(t.autotune),
                         t.f16x != -1 || std::getenv("G4_Q32_I8") || std::getenv("G4_F16X"));
        } catch (const std::exception & e) {
            err = std::string("autotune: ") + e.what();
            destroy();
            return false;
        }
    }
    return true;
}

void EngineImpl::tune_prefill(const rdna4::AutotuneConfig & config, bool explicit_mode) {
    using namespace rdna4;
    // The paths below are those of the fast prefill; FITQ, the reference kernels and FP8 (G4_FP8X, on top of FP16) stay.
    if (!(params.fast_kernels & 1) || ranks[0].output.fit.bits || fp8x || (cfg.n_embd & 31) || cfg.n_embd > 256 * 24) return;
    const int32_t M = std::min(params.max_batch, 256);
    if (M <= 4) return;
    enum Mode { kQ32, kF16x, kQ8 };
    static constexpr const char * kIds[] = {"q32_i8_wmma", "f16x_wmma", "q8_1_wmma"};
    const bool can_q32 = q32_pipe && ranks[0].d_q8_act, can_f16x = has_all_f16x_quants && ranks[0].d_x_f16;
    const Mode usual = can_q32 && q32_i8 ? kQ32 : can_f16x && f16x ? kF16x : kQ8;
    KernelCandidate c[3];
    for (int i = 0; i < 3; ++i) c[i].id = kIds[i], c[i].is_default = i == usual;
    c[kQ32].label = "int8 WMMA over Q4_0 / Q8_0 blocks", c[kQ32].precision = PrecisionClass::LowBit8, c[kQ32].eligible = can_q32;
    if (!can_q32) c[kQ32].ineligible_reason = "not every layer matrix is Q4_0 or Q8_0";
    c[kF16x].label = "FP16 WMMA (shared block tiles for other formats)", c[kF16x].precision = PrecisionClass::BitExact, c[kF16x].eligible = can_f16x;
    if (!can_f16x) c[kF16x].ineligible_reason = "a matrix has no FP16 kernel";
    c[kQ8].label = "block_q8_1 WMMA (shared block tiles for other formats)", c[kQ8].precision = PrecisionClass::LowBit8;
    // What the layers hold, for the cache: "Q4_0+Q8_0" and the like.
    std::string sig;
    for (int r = 0; r < plan.n_ranks; ++r)
        for (const auto & dl : ranks[r].layers)
            for (const auto * w : {&dl.wq, &dl.wk, &dl.wv, &dl.wo, &dl.ffn_gate, &dl.ffn_up, &dl.ffn_down})
                if (w->ptr) {
                    const std::string name = ggml_type_name(w->type);
                    if (("+" + sig + "+").find("+" + name + "+") == std::string::npos) sig += (sig.empty() ? "" : "+") + name;
                }
    const KernelShapeKey key{plan.n_ranks == 2 ? "gemma4-tp2" : "gemma4", OpKind::Prefill, sig.empty() ? "none" : sig, uint32_t(M),
                             uint32_t(plan.rank[0].ff_count), uint32_t(cfg.n_embd), "mode", "f32"};
    AutotuneSession tune(config);
    const auto hip_ok = [](hipError_t e) {
        if (e != hipSuccess) throw std::runtime_error(std::string("HIP error ") + hipGetErrorString(e));
    };
    const bool tiles = f16x_tiles;
    bool launched = true;
    const auto run_layer = [&](int r, const DevLayer & dl, Mode mode) {
        auto & rs = ranks[r];
        const auto st = rs.stream;
        const auto & ls = cfg.layers[size_t(&dl - rs.layers.data())];
        const int32_t m = M, ff = plan.rank[r].ff_count;
        float * q = rs.d_q, * k = rs.d_k, * v = rs.d_v, * proj = rs.d_proj;
        if (mode == kQ32) {
            const void * x = rs.d_q8_act;
            const bool inc_v = ls.has_kv && !ls.k_eq_v && dl.wv.type == dl.wq.type;
            if (!(ls.has_kv && dl.wq.type == dl.wk.type &&
                  launch_gemm_wmma_q32_i8_multi(st, dl.wq.type, dl.wq.ptr, dl.wq.rows, q, dl.wk.ptr, dl.wk.rows, k, inc_v ? dl.wv.ptr : nullptr,
                                                inc_v ? dl.wv.rows : 0, inc_v ? v : nullptr, x, m, cfg.n_embd, true))) {
                launched &= launch_gemm_wmma_q32_i8_fast(st, dl.wq.type, dl.wq.ptr, x, q, m, dl.wq.rows, dl.wq.cols);
                if (ls.has_kv) launched &= launch_gemm_wmma_q32_i8_fast(st, dl.wk.type, dl.wk.ptr, x, k, m, dl.wk.rows, dl.wk.cols);
            }
            if (ls.has_kv && !ls.k_eq_v && !inc_v) launched &= launch_gemm_wmma_q32_i8_fast(st, dl.wv.type, dl.wv.ptr, x, v, m, dl.wv.rows, dl.wv.cols);
            launched &= launch_gemm_wmma_q32_i8_fast(st, dl.wo.type, dl.wo.ptr, x, proj, m, dl.wo.rows, dl.wo.cols);
            if (dl.ffn_gate.type == dl.ffn_up.type &&
                launch_gemm_wmma_q32_i8_geglu(st, dl.ffn_gate.type, dl.ffn_gate.ptr, dl.ffn_up.ptr, x, rs.d_ff_gate, m, ff, cfg.n_embd, true)) {
                launched &= launch_gemm_wmma_q32_i8_fast(st, dl.ffn_down.type, dl.ffn_down.ptr, rs.d_ff_gate, proj, m, dl.ffn_down.rows, dl.ffn_down.cols);
                return;
            }
            launched &= launch_gemm_wmma_q32_i8_fast(st, dl.ffn_gate.type, dl.ffn_gate.ptr, x, rs.d_ff_gate, m, dl.ffn_gate.rows, dl.ffn_gate.cols);
            launched &= launch_gemm_wmma_q32_i8_fast(st, dl.ffn_up.type, dl.ffn_up.ptr, x, rs.d_ff_up, m, dl.ffn_up.rows, dl.ffn_up.cols);
            launched &= launch_gemm_wmma_q32_i8_fast(st, dl.ffn_down.type, dl.ffn_down.ptr, x, proj, m, dl.ffn_down.rows, dl.ffn_down.cols);
            return;
        }
        if (mode == kF16x) {
            const auto * x = rs.d_x_f16;
            const bool inc_v = ls.has_kv && !ls.k_eq_v && dl.wv.type == dl.wq.type;
            if (!(ls.has_kv && dl.wq.type == dl.wk.type &&
                  launch_gemm_wmma_f16x_multi(st, dl.wq.type, dl.wq.ptr, dl.wq.rows, q, dl.wk.ptr, dl.wk.rows, k, inc_v ? dl.wv.ptr : nullptr,
                                              inc_v ? dl.wv.rows : 0, inc_v ? v : nullptr, x, m, cfg.n_embd, tiles, tiles))) {
                linear_dispatch(st, true, dl.wq, nullptr, nullptr, q, m, x, nullptr, nullptr, tiles, tiles);
                if (ls.has_kv) linear_dispatch(st, true, dl.wk, nullptr, nullptr, k, m, x, nullptr, nullptr, tiles, tiles);
            }
            if (ls.has_kv && !ls.k_eq_v && !inc_v) linear_dispatch(st, true, dl.wv, nullptr, nullptr, v, m, x, nullptr, nullptr, tiles, tiles);
            linear_dispatch(st, true, dl.wo, nullptr, nullptr, proj, m, x, nullptr, nullptr, tiles, tiles);
            const bool ff_tiled = tiles && (ff & 31) == 0;
            auto * h = reinterpret_cast<uint16_t *>(rs.d_ff_gate);
            if (dl.ffn_gate.type == dl.ffn_up.type &&
                launch_gemm_wmma_f16x_geglu(st, dl.ffn_gate.type, dl.ffn_gate.ptr, dl.ffn_up.ptr, x, h, m, ff, cfg.n_embd, tiles, ff_tiled, tiles)) {
                linear_dispatch(st, true, dl.ffn_down, nullptr, nullptr, proj, m, h, nullptr, nullptr, ff_tiled, tiles);
                return;
            }
            linear_dispatch(st, true, dl.ffn_gate, nullptr, nullptr, rs.d_ff_gate, m, x, nullptr, nullptr, tiles, tiles);
            linear_dispatch(st, true, dl.ffn_up, nullptr, nullptr, rs.d_ff_up, m, x, nullptr, nullptr, tiles, tiles);
            launch_geglu_f16(st, rs.d_ff_gate, rs.d_ff_up, rs.d_x_f16, int64_t(m) * ff);
            linear_dispatch(st, true, dl.ffn_down, nullptr, nullptr, proj, m, rs.d_x_f16, nullptr, nullptr, ff_tiled, tiles);
            return;
        }
        const auto * x = rs.d_q8_act;
        linear_dispatch(st, true, dl.wq, nullptr, x, q, m);
        if (ls.has_kv) {
            linear_dispatch(st, true, dl.wk, nullptr, x, k, m);
            if (!ls.k_eq_v) linear_dispatch(st, true, dl.wv, nullptr, x, v, m);
        }
        linear_dispatch(st, true, dl.wo, nullptr, x, proj, m);
        linear_dispatch(st, true, dl.ffn_gate, nullptr, x, rs.d_ff_gate, m);
        linear_dispatch(st, true, dl.ffn_up, nullptr, x, rs.d_ff_up, m);
        launch_geglu_q8_1(st, rs.d_ff_gate, rs.d_ff_up, rs.d_q8_act, m, ff);
        linear_dispatch(st, true, dl.ffn_down, nullptr, x, proj, m);
    };
    std::vector<const void *> layers[2];
    for (int r = 0; r < plan.n_ranks; ++r) {
        auto & rs = ranks[r];
        hip_ok(hipSetDevice(rs.dev_id));
        int32_t widest = cfg.n_embd;
        std::vector<const void *> all;
        for (const auto & dl : rs.layers) {
            all.push_back(&dl);
            for (const auto * w : {&dl.wo, &dl.ffn_down}) widest = std::max(widest, w->cols);
        }
        // Spread over the model: layers differ in their attention, and a few of them hold far more than the caches.
        layers[r] = runtime::spread_layers(all, 6);
        // Defined inputs: activations of a usual size, all-zero activation blocks.
        const size_t rows = size_t(M + 127) / 128 * 128;
        if (rs.d_x_f16) hip_ok(hipMemsetD16Async(rs.d_x_f16, 0x2c00, rows * size_t(widest), rs.stream));
        if (rs.d_q8_act) hip_ok(hipMemsetAsync(rs.d_q8_act, 0, rows * size_t(widest / 32) * sizeof(block_q8_1), rs.stream));
    }
    // A sample: one layer of each rank, one after the other.
    const auto measure = [&](const KernelCandidate & k, unsigned warmup, unsigned timed) {
        const Mode mode = k.id == kIds[kQ32] ? kQ32 : k.id == kIds[kF16x] ? kF16x : kQ8;
        std::vector<double> sum(timed, 0.0);
        launched = true;
        for (int r = 0; r < plan.n_ranks; ++r) {
            hip_ok(hipSetDevice(ranks[r].dev_id));
            const auto one = runtime::time_layers_hip(ranks[r].stream, layers[r], warmup, timed,
                                                      [&](const void * dl) { run_layer(r, *static_cast<const DevLayer *>(dl), mode); });
            for (size_t i = 0; i < sum.size(); ++i) sum[i] += i < one.size() ? one[i] : std::numeric_limits<double>::quiet_NaN();
        }
        if (!launched) std::fill(sum.begin(), sum.end(), std::numeric_limits<double>::quiet_NaN()); // Not the path it would run.
        return sum;
    };
    const auto d = tune.select(key, c, measure, explicit_mode ? kIds[usual] : "");
    if (!d.ok()) return;
    const Mode chosen = d.selected_id == kIds[kQ32] ? kQ32 : d.selected_id == kIds[kF16x] ? kF16x : kQ8;
    q32_i8 = chosen == kQ32;
    f16x = chosen != kQ8;
    if (chosen == kF16x) tune_block_tiles(tune, M, explicit_mode, layers);
    for (int r = 0; r < plan.n_ranks; ++r) {
        hip_ok(hipSetDevice(ranks[r].dev_id));
        hip_ok(hipStreamSynchronize(ranks[r].stream));
    }
}

// The FP16 prefill sends formats without kernels of their own (Q3_K, IQ3_*, Q5_K, IQ4_XS, ...) to the shared block tiles: for
// each such format, the FP16 tiles (bit-exact, the default) or the FP8 ones, timed over the layers that hold it, on every rank.
// The FP8 room of a rank is allocated only once a format takes it. The products of a layer as linear_dispatch runs them.
void EngineImpl::tune_block_tiles(rdna4::AutotuneSession & tune, int32_t M, bool explicit_mode, const std::vector<const void *> (&layers)[2]) {
    using namespace rdna4;
    const auto hip_ok = [](hipError_t e) {
        if (e != hipSuccess) throw std::runtime_error(std::string("HIP error ") + hipGetErrorString(e));
    };
    const auto matrices = [](DevLayer & dl) { return std::array<DevWeight *, 7>{&dl.wq, &dl.wk, &dl.wv, &dl.wo, &dl.ffn_gate, &dl.ffn_up, &dl.ffn_down}; };
    uint64_t seen = 0;
    int32_t widest = cfg.n_embd;
    for (int r = 0; r < plan.n_ranks; ++r)
        for (auto & dl : ranks[r].layers)
            for (auto * w : matrices(dl))
                if (w->ptr && !w->fit.bits && !native_blocks(w->type) && reads_blocks_fp8(w->type, w->cols) && unsigned(w->type) < 64) {
                    seen |= uint64_t(1) << unsigned(w->type);
                    widest = std::max(widest, w->cols);
                }
    if (!seen) return;
    void * room[2] = {};
    struct Free {
        void * (&p)[2];
        const EngineImpl & e;
        ~Free() {
            for (int r = 0; r < 2; ++r)
                if (p[r]) (void)hipSetDevice(e.ranks[r].dev_id), (void)hipFree(p[r]);
        }
    } free_room{room, *this};
    bool ready = false, failed = false;
    const auto prepare = [&] { // At the first measurement only.
        if (ready || failed) return ready;
        for (int r = 0; r < plan.n_ranks && !failed; ++r) {
            hip_ok(hipSetDevice(ranks[r].dev_id));
            if (hipMalloc(&room[r], block_tiles_fp8_bytes(M, widest)) != hipSuccess) {
                (void)hipGetLastError();
                std::fprintf(stderr, "[autotune] gemma4: no room to time the FP8 block tiles; default kept\n");
                failed = true;
            }
        }
        return ready = !failed;
    };
    for (unsigned t = 0; t < 64; ++t) {
        if (!(seen >> t & 1u)) continue;
        const auto type = GGMLType(t);
        KernelCandidate c[2];
        c[0].id = "block_tiles_f16", c[0].label = "FP16 WMMA on the shared block tiles", c[0].precision = PrecisionClass::BitExact, c[0].is_default = true;
        c[1].id = "block_tiles_fp8", c[1].label = "FP8 E4M3 WMMA on the shared block tiles", c[1].precision = PrecisionClass::LowBit8;
        if (M <= kBlocksFp8MinRows) c[1].eligible = false, c[1].ineligible_reason = "prefill chunks of 16 rows or fewer";
        const KernelShapeKey key{plan.n_ranks == 2 ? "gemma4-tp2" : "gemma4", OpKind::Prefill, ggml_type_name(type), uint32_t(M),
                                 uint32_t(plan.rank[0].ff_count), uint32_t(cfg.n_embd), "f16", "f32"};
        const auto run = [&](int r, const DevLayer & dl, bool eight) {
            auto & rs = ranks[r];
            float * out[7] = {rs.d_q, rs.d_k, rs.d_v, rs.d_proj, rs.d_ff_gate, rs.d_ff_up, rs.d_proj};
            const auto all = matrices(const_cast<DevLayer &>(dl));
            for (int i = 0; i < 7; ++i) {
                if (!all[size_t(i)]->ptr || all[size_t(i)]->type != type) continue;
                DevWeight w = *all[size_t(i)];
                w.blocks_fp8 = eight ? room[r] : nullptr;
                linear_dispatch(rs.stream, true, w, nullptr, nullptr, out[i], M, rs.d_x_f16);
            }
        };
        const auto measure = [&](const KernelCandidate & k, unsigned warmup, unsigned timed) {
            if (!prepare()) return std::vector<double>{}; // Not measured: the default stays.
            std::vector<double> sum(timed, 0.0);
            for (int r = 0; r < plan.n_ranks; ++r) {
                hip_ok(hipSetDevice(ranks[r].dev_id));
                const auto one = runtime::time_layers_hip(ranks[r].stream, layers[r], warmup, timed,
                                                          [&](const void * dl) { run(r, *static_cast<const DevLayer *>(dl), k.id == "block_tiles_fp8"); });
                for (size_t i = 0; i < sum.size(); ++i) sum[i] += i < one.size() ? one[i] : std::numeric_limits<double>::quiet_NaN();
            }
            return sum;
        };
        const auto d = tune.select(key, c, measure, explicit_mode ? "block_tiles_f16" : "");
        if (!d.ok() || d.selected_id != "block_tiles_fp8") continue;
        for (int r = 0; r < plan.n_ranks; ++r) {
            auto & rs = ranks[r];
            hip_ok(hipSetDevice(rs.dev_id));
            if (!rs.d_blocks_fp8) hip_ok(hipMalloc(&rs.d_blocks_fp8, block_tiles_fp8_bytes(params.max_batch, widest)));
            for (auto & dl : rs.layers)
                for (auto * w : matrices(dl))
                    if (w->ptr && w->type == type && !w->fit.bits) w->blocks_fp8 = rs.d_blocks_fp8;
        }
    }
    for (int r = 0; r < plan.n_ranks; ++r)
        if (room[r]) hip_ok(hipSetDevice(ranks[r].dev_id)), hip_ok(hipStreamSynchronize(ranks[r].stream));
}

void EngineImpl::destroy() {
    for (auto & kv : decode_graphs) {
        for (int r = 0; r < plan.n_ranks; ++r) {
            if (kv.second.exec[r]) {
                (void)hipSetDevice(ranks[r].dev_id);
                (void)hipGraphExecDestroy(kv.second.exec[r]);
                kv.second.exec[r] = nullptr;
            }
        }
    }
    decode_graphs.clear();
    if (h_step_args) {
        (void)hipHostFree(h_step_args);
        h_step_args = nullptr;
    }
    for (int r = 0; r < plan.n_ranks; ++r) {
        ranks[r].d_step_args = nullptr;
    }

    for (int r = 0; r < plan.n_ranks; ++r) {
        auto & rs = ranks[r];
        const int dev = rs.dev_id;

        if (rs.draft.loaded) {
            for (auto & dl : rs.draft.layers) {
                dl.wq.free_on(dev); dl.wo.free_on(dev);
                dl.ffn_gate.free_on(dev); dl.ffn_up.free_on(dev); dl.ffn_down.free_on(dev);
                dev_free(dev, dl.attn_norm); dev_free(dev, dl.attn_q_norm);
                dev_free(dev, dl.attn_post_norm); dev_free(dev, dl.ffn_norm);
                dev_free(dev, dl.ffn_post_norm); dev_free(dev, dl.rope_freqs);
                dev_free(dev, dl.out_scale);
            }
            rs.draft.layers.clear();
            rs.draft.pre_proj.free_on(dev);
            rs.draft.post_proj.free_on(dev);
            rs.draft.output.free_on(dev);
            dev_free(dev, rs.draft.output_norm);
            dev_free(dev, rs.draft.d_xh); dev_free(dev, rs.draft.d_x);
            dev_free(dev, rs.draft.d_norm); dev_free(dev, rs.draft.d_q);
            dev_free(dev, rs.draft.d_attn); dev_free(dev, rs.draft.d_proj);
            dev_free(dev, rs.draft.d_ff_gate); dev_free(dev, rs.draft.d_ff_up);
            dev_free(dev, rs.draft.d_h_cur); dev_free(dev, rs.draft.d_q8);
            dev_free(dev, rs.draft.d_topk_scr_val); dev_free(dev, rs.draft.d_topk_scr_id);
            dev_free(dev, rs.draft.d_topk_val); dev_free(dev, rs.draft.d_topk_id);
            (void)hipSetDevice(dev);
            if (rs.draft.h_topk_val) { (void)hipHostFree(rs.draft.h_topk_val); rs.draft.h_topk_val = nullptr; }
            if (rs.draft.h_topk_id)  { (void)hipHostFree(rs.draft.h_topk_id);  rs.draft.h_topk_id  = nullptr; }
            if (rs.draft.h_io)       { (void)hipHostFree(rs.draft.h_io);       rs.draft.h_io       = nullptr; }
            rs.draft.loaded = false;
        }

        for (auto & dl : rs.layers) {
            dl.wq.free_on(dev); dl.wk.free_on(dev); dl.wv.free_on(dev); dl.wo.free_on(dev);
            dl.ffn_gate.free_on(dev); dl.ffn_up.free_on(dev); dl.ffn_down.free_on(dev);
            dev_free(dev, dl.attn_norm); dev_free(dev, dl.attn_q_norm);
            dev_free(dev, dl.attn_k_norm); dev_free(dev, dl.attn_post_norm);
            dev_free(dev, dl.ffn_norm); dev_free(dev, dl.ffn_post_norm);
            dev_free(dev, dl.rope_freqs); dev_free(dev, dl.out_scale);
            dev_free(dev, dl.k_qs); dev_free(dev, dl.k_d);
            dev_free(dev, dl.v_qs); dev_free(dev, dl.v_d);
        }
        rs.layers.clear();
        if (rs.output_owned) rs.output.free_on(dev);
        rs.tok_embd.free_on(dev);
        dev_free(dev, rs.output_norm);
        dev_free(dev, rs.d_tokens); dev_free(dev, rs.d_positions); dev_free(dev, rs.d_reach);
        dev_free(dev, rs.d_x); dev_free(dev, rs.d_norm);
        dev_free(dev, rs.d_q); dev_free(dev, rs.d_k); dev_free(dev, rs.d_v);
        dev_free(dev, rs.d_attn_out); dev_free(dev, rs.d_proj);
        dev_free(dev, rs.d_ff_gate); dev_free(dev, rs.d_ff_up);
        dev_free(dev, rs.d_h_nextn); dev_free(dev, rs.d_logits);
        dev_free(dev, rs.fit_tmp);
        dev_free(dev, rs.d_q8_act); dev_free(dev, rs.d_x_f16); dev_free(dev, rs.d_x_fp8_sc); dev_free(dev, rs.d_fd_partial);
        if (rs.d_blocks_fp8) {
            (void)hipSetDevice(dev);
            (void)hipFree(rs.d_blocks_fp8);
            rs.d_blocks_fp8 = nullptr;
        }
        dev_free(dev, rs.d_prof_stamps);
        if (rs.h_logits_pinned) { (void)hipHostFree(rs.h_logits_pinned); rs.h_logits_pinned = nullptr; }
        if (rs.ar_stream) {
            (void)hipSetDevice(dev);
            for (int c = 0; c < DevRankState::kPipeMaxChunks; ++c) {
                if (rs.ev_wo[c])  { (void)hipEventDestroy(rs.ev_wo[c]);  rs.ev_wo[c]  = nullptr; }
                if (rs.ev_ar1[c]) { (void)hipEventDestroy(rs.ev_ar1[c]); rs.ev_ar1[c] = nullptr; }
                if (rs.ev_ffn[c]) { (void)hipEventDestroy(rs.ev_ffn[c]); rs.ev_ffn[c] = nullptr; }
                if (rs.ev_ar2[c]) { (void)hipEventDestroy(rs.ev_ar2[c]); rs.ev_ar2[c] = nullptr; }
            }
            (void)hipStreamDestroy(rs.ar_stream);
            rs.ar_stream = nullptr;
        }
        if (rs.stream) {
            (void)hipSetDevice(dev);
            rs.done.reset();
            (void)hipStreamDestroy(rs.stream);
            rs.stream = nullptr;
        }
    }
    has_draft = false;
    last_n_tokens = 0;
    kv_max_pos = -1;
    nextn_h_row = -1;
    prof_calls = 0;
    prof_pp_calls = 0;
    ar_ring.release();
}

int EngineImpl::kv_rm(int32_t /*slot*/, int32_t pos_from, int32_t pos_to) {
    if (pos_to < 0 && pos_from <= kv_max_pos) {
        kv_max_pos = pos_from - 1;
    }
    return 0;
}

int EngineImpl::forward(
    int32_t /*slot*/,
    const int32_t * tokens,
    const int32_t * positions,
    int32_t n_tokens,
    int32_t n_out_logits,
    float * out_logits, bool verify, const g4_image_rows_t * images, int32_t n_images) {
    if (n_tokens <= 0 || n_tokens > params.max_batch) return -1;
    if (n_out_logits < 0 || n_out_logits > n_tokens) return -2;
    std::vector<int32_t> reach;
    if (n_images) {
        // Only the fast prefill attention can look ahead.
        if (n_tokens <= 4 || !(params.fast_kernels & 2)) return -1;
        reach.assign(positions, positions + n_tokens);
        for (const auto * im = images; im != images + n_images; ++im) {
            if (im->first < 0 || im->count < 1 || im->count > n_tokens - im->first || !im->rows) return -1;
            std::fill_n(reach.begin() + im->first, im->count, positions[im->first + im->count - 1]);
        }
    }

    // Compute max position written by this target call (for adaptive FlashDecode splits & draft KV clamp)
    int32_t batch_max_pos = kv_max_pos;
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (positions[i] > batch_max_pos) batch_max_pos = positions[i];
    }
    std::string err;
    const float emb_scale = std::sqrt((float)cfg.n_embd);
    const bool use_fast_gemv = ((params.fast_kernels & 1) != 0) && !ranks[0].output.fit.bits;
    const bool use_fast_qkv_norm = ((params.fast_kernels & 2) != 0);
    const bool use_fast_attn = ((params.fast_kernels & 2) != 0 && n_tokens <= 4);
    const bool use_fast_ar   = ((params.fast_kernels & 4) != 0);
    const bool use_q32_i8 = (use_fast_gemv && n_tokens > 4 && q32_pipe && q32_i8 &&
                             ((cfg.n_embd & 31) == 0) && cfg.n_embd <= 256 * 24 && ranks[0].d_q8_act != nullptr);
    const bool use_f16x = (!use_q32_i8 && use_fast_gemv && n_tokens > 4 && has_all_f16x_quants && f16x &&
                           ((cfg.n_embd & 31) == 0) && cfg.n_embd <= 256 * 24 && ranks[0].d_x_f16 != nullptr);
    const int fp8_mode = (use_f16x && has_all_k_quants && fp8x >= 1 && fp8x <= 3 && ranks[0].d_x_fp8_sc != nullptr) ? fp8x : 0;
    const bool use_fp8x = (fp8_mode > 0);
    const bool use_f16_tiled_embd = (use_f16x && !use_fp8x && f16x_tiles && ((cfg.n_embd & 31) == 0));
    const bool use_f16_swizzle    = ((use_f16x && !use_fp8x && f16x_tiles) || use_q32_i8);
    const bool use_f16_fuse_qkv   = ((use_f16x && !use_fp8x) || use_q32_i8);
    const bool use_f16_fuse_ffn   = ((use_f16x && !use_fp8x) || use_q32_i8);
    auto qkv_use_fp8 = [&](int32_t layer_idx) -> bool {
        if (!use_fp8x) return false;
        if (fp8_mode == 1) return true;
        const auto & l = cfg.layers[(size_t)layer_idx];
        const auto & d = ranks[0].layers[(size_t)layer_idx];
        return d.wq.type == GGMLType::Q4_K &&
               (!l.has_kv || (d.wk.type == GGMLType::Q4_K && (l.k_eq_v || d.wv.type == GGMLType::Q4_K)));
    };
    auto wo_use_fp8 = [&](int32_t layer_idx) -> bool {
        if (!use_fp8x) return false;
        if (fp8_mode == 1) return true;
        return ranks[0].layers[(size_t)layer_idx].wo.type == GGMLType::Q4_K;
    };
    auto ff_gu_use_fp8 = [&](int32_t layer_idx) -> bool {
        if (!use_fp8x) return false;
        if (fp8_mode == 1) return true;
        const auto & d = ranks[0].layers[(size_t)layer_idx];
        return d.ffn_gate.type == GGMLType::Q4_K && d.ffn_up.type == GGMLType::Q4_K;
    };
    auto ff_dn_use_fp8 = [&](int32_t layer_idx) -> bool {
        if (!use_fp8x) return false;
        if (fp8_mode == 1) return true;
        if (fp8_mode == 3) return false;
        return ranks[0].layers[(size_t)layer_idx].ffn_down.type == GGMLType::Q4_K;
    };
    const bool do_prof = (profile_decode && n_tokens <= 4) || (profile_prefill && n_tokens > 4);
    auto stamp = [&](int r, int idx) {
        if (do_prof) launch_gpu_stamp(ranks[r].stream, ranks[r].d_prof_stamps, idx);
    };

    const bool graph_infra = (!do_prof && n_tokens <= 4 && params.fast_kernels == 7 &&
                              h_step_args != nullptr && ranks[0].d_step_args != nullptr &&
                              (plan.n_ranks == 1 || ranks[1].d_step_args != nullptr) &&
                              ranks[0].h_logits_pinned != nullptr &&
                              (plan.n_ranks == 1 || ranks[1].h_logits_pinned != nullptr));
    // MTP verify graphs (G4_VERIFY_GRAPH, default on). Replay must be bit-identical to eager verify, so every
    // launch parameter has to be either a device-resident step argument (tokens, positions, kv_max_pos,
    // AllReduce token in G4StepArgs) or invariant across replays. The only host scalars on the verify path are
    // the per-row FlashDecode split counts; capture/replay is allowed only once every row of every layer on
    // every rank uses its depth-independent split count (flash_decode_verify_graph_stable), otherwise eager.
    auto verify_graph_stable = [&]() -> bool {
        for (int r = 0; r < plan.n_ranks; ++r) {
            const auto & rs = ranks[r];
            const auto & sl = plan.rank[r];
            if (hipSetDevice(rs.dev_id) != hipSuccess) return false;
            for (int32_t il = 0; il < cfg.n_layer; ++il) {
                const auto & ls = cfg.layers[(size_t)il];
                const int32_t kv_src = ls.has_kv ? il : ls.kv_source;
                const bool single_v = (params.kv_mode == G4_KV_SINGLE_V && !ls.is_swa && cfg.layers[(size_t)kv_src].k_eq_v);
                const int32_t q_heads  = ls.is_swa ? sl.swa_q_count  : sl.glb_q_count;
                const int32_t kv_heads = ls.is_swa ? sl.swa_kv_count : sl.glb_kv_count;
                if (!flash_decode_verify_graph_stable(ls.head_dim, q_heads, kv_heads, single_v,
                                                      ls.is_swa ? cfg.n_swa_win : 0, rs.fd_max_splits,
                                                      positions, n_tokens)) return false;
            }
        }
        return true;
    };
    const bool can_use_graph = graph_infra && (verify ? (verify_graph && use_fast_attn && verify_graph_stable())
                                                      : use_graph);

    int graph_ar_offset = 0;
    auto do_allreduce = [&](float * ptrs[2], int64_t n_elems, bool graph_mode) -> bool {
        if (plan.n_ranks < 2) return true;
        if (graph_mode) {
            const int off = graph_ar_offset++;
            for (int r = 0; r < 2; ++r) {
                G4_HIP_CHECK(hipSetDevice(ranks[r].dev_id), err);
                launch_tp2_allreduce_bf16_graph(
                    ranks[r].stream, ar_ring, r,
                    &ranks[r].d_step_args->ar_token_base, off, ptrs[r], n_elems);
            }
            return true;
        }
        int slot_idx = 0;
        const int tok = ar_ring.next_token_and_slot(slot_idx);
        for (int r = 0; r < 2; ++r) {
            G4_HIP_CHECK(hipSetDevice(ranks[r].dev_id), err);
            if (use_fast_ar) {
                launch_tp2_allreduce_fast(ranks[r].stream, ar_ring, r, slot_idx, tok, ptrs[r], n_elems);
            } else {
                launch_tp2_allreduce_f32(ranks[r].stream, ar_ring, r, slot_idx, tok, ptrs[r], n_elems);
            }
        }
        if (n_elems > 65536) {
            for (int r = 0; r < 2; ++r) {
                (void)hipSetDevice(ranks[r].dev_id);
                ranks[r].done.submit(ranks[r].stream);
            }
        }
        return true;
    };

    const int lm_base = 2 + cfg.n_layer * 10;
    const int32_t out_row_off = n_tokens - n_out_logits;

    auto enqueue_body = [&](bool graph_mode, int32_t swa_splits, int32_t glb_splits) -> int {
        graph_ar_offset = 0;
        float * x_ptrs[2] = {ranks[0].d_x, ranks[1].d_x};
        for (int r = 0; r < plan.n_ranks; ++r) {
            auto & rs = ranks[r];
            const auto & sl = plan.rank[r];
            G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -3);
            stamp(r, 0);
            const int32_t * tok_ptr = graph_mode ? rs.d_step_args->tokens : rs.d_tokens;
            if (!graph_mode) {
                G4_HIP_CHECK_RET(hipMemcpyAsync(rs.d_tokens, tokens, (size_t)n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream), err, -3);
                G4_HIP_CHECK_RET(hipMemcpyAsync(rs.d_positions, positions, (size_t)n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream), err, -3);
            }
            launch_embed_lookup(rs.stream, rs.tok_embd.type, rs.tok_embd.ptr,
                                sl.vocab_start, sl.vocab_count, cfg.n_embd,
                                tok_ptr, n_tokens, emb_scale, rs.d_x);
        }
        if (!do_allreduce(x_ptrs, (int64_t)n_tokens * cfg.n_embd, graph_mode)) return -4;
        // Image embeddings enter as they are; only token embeddings are scaled.
        for (int r = 0; n_images && r < plan.n_ranks; ++r) {
            auto & rs = ranks[r];
            G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -4);
            G4_HIP_CHECK_RET(hipMemcpyAsync(rs.d_reach, reach.data(), reach.size() * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream), err, -4);
            for (const auto * im = images; im != images + n_images; ++im)
                G4_HIP_CHECK_RET(hipMemcpyAsync(rs.d_x + (size_t)im->first * cfg.n_embd, im->rows,
                                                (size_t)im->count * cfg.n_embd * sizeof(float), hipMemcpyHostToDevice, rs.stream), err, -4);
        }

        auto qkv_f16x = [&](hipStream_t st, const LayerSpec & ls, const DevLayer & dl,
                            const uint16_t * f16, float * q_out, float * k_out, float * v_out,
                            int32_t m, bool tiled) {
            if (use_f16_fuse_qkv && ls.has_kv && dl.wq.type == dl.wk.type) {
                const bool inc_v = !ls.k_eq_v && dl.wv.type == dl.wq.type;
                if (launch_gemm_wmma_f16x_multi(
                        st, dl.wq.type,
                        dl.wq.ptr, dl.wq.rows, q_out,
                        dl.wk.ptr, dl.wk.rows, k_out,
                        inc_v ? dl.wv.ptr : nullptr, inc_v ? dl.wv.rows : 0, inc_v ? v_out : nullptr,
                        f16, m, cfg.n_embd, tiled, use_f16_swizzle)) {
                    if (!ls.k_eq_v && !inc_v) {
                        linear_dispatch(st, true, dl.wv, nullptr, nullptr, v_out, m, f16, nullptr, nullptr, tiled, use_f16_swizzle);
                    }
                    return;
                }
            }
            linear_dispatch(st, true, dl.wq, nullptr, nullptr, q_out, m, f16, nullptr, nullptr, tiled, use_f16_swizzle);
            if (ls.has_kv) {
                linear_dispatch(st, true, dl.wk, nullptr, nullptr, k_out, m, f16, nullptr, nullptr, tiled, use_f16_swizzle);
                if (!ls.k_eq_v) {
                    linear_dispatch(st, true, dl.wv, nullptr, nullptr, v_out, m, f16, nullptr, nullptr, tiled, use_f16_swizzle);
                }
            }
        };
        auto ffn_f16x = [&](hipStream_t st, const DevLayer & dl,
                            const uint16_t * x_f16, float * ff_gate_base, float * ff_gate_buf, float * ff_up_buf,
                            uint16_t * tmp_f16, float * proj_out, int32_t m, int32_t ff_count) {
            const bool ff_tiled = use_f16x && !use_fp8x && f16x_tiles && ((ff_count & 31) == 0);
            uint16_t * h_f16 = (uint16_t *)ff_gate_base;
            if (use_f16_fuse_ffn && dl.ffn_gate.type == dl.ffn_up.type &&
                launch_gemm_wmma_f16x_geglu(
                    st, dl.ffn_gate.type, dl.ffn_gate.ptr, dl.ffn_up.ptr,
                    x_f16, h_f16, m, ff_count, cfg.n_embd,
                    use_f16_tiled_embd, ff_tiled, use_f16_swizzle)) {
                linear_dispatch(st, true, dl.ffn_down, nullptr, nullptr, proj_out, m, h_f16, nullptr, nullptr, ff_tiled, use_f16_swizzle);
                return;
            }
            linear_dispatch(st, true, dl.ffn_gate, nullptr, nullptr, ff_gate_buf, m, x_f16, nullptr, nullptr, use_f16_tiled_embd, use_f16_swizzle);
            linear_dispatch(st, true, dl.ffn_up,   nullptr, nullptr, ff_up_buf,   m, x_f16, nullptr, nullptr, use_f16_tiled_embd, use_f16_swizzle);
            if (ff_tiled) launch_geglu_f16_tiled(st, ff_gate_buf, ff_up_buf, tmp_f16, m, ff_count);
            else          launch_geglu_f16(st, ff_gate_buf, ff_up_buf, tmp_f16, (int64_t)m * ff_count);
            linear_dispatch(st, true, dl.ffn_down, ff_gate_buf, nullptr, proj_out, m, tmp_f16, nullptr, nullptr, ff_tiled, use_f16_swizzle);
        };
        auto qkv_q32_i8 = [&](hipStream_t st, const LayerSpec & ls, const DevLayer & dl,
                              const void * q8_soa, float * q_out, float * k_out, float * v_out, int32_t m) {
            if (use_f16_fuse_qkv && ls.has_kv && dl.wq.type == dl.wk.type) {
                const bool inc_v = !ls.k_eq_v && dl.wv.type == dl.wq.type;
                if (launch_gemm_wmma_q32_i8_multi(
                        st, dl.wq.type,
                        dl.wq.ptr, dl.wq.rows, q_out,
                        dl.wk.ptr, dl.wk.rows, k_out,
                        inc_v ? dl.wv.ptr : nullptr, inc_v ? dl.wv.rows : 0, inc_v ? v_out : nullptr,
                        q8_soa, m, cfg.n_embd, use_f16_swizzle)) {
                    if (!ls.k_eq_v && !inc_v) {
                        launch_gemm_wmma_q32_i8_fast(st, dl.wv.type, dl.wv.ptr, q8_soa, v_out, m, dl.wv.rows, dl.wv.cols, use_f16_swizzle);
                    }
                    return;
                }
            }
            launch_gemm_wmma_q32_i8_fast(st, dl.wq.type, dl.wq.ptr, q8_soa, q_out, m, dl.wq.rows, dl.wq.cols, use_f16_swizzle);
            if (ls.has_kv) {
                launch_gemm_wmma_q32_i8_fast(st, dl.wk.type, dl.wk.ptr, q8_soa, k_out, m, dl.wk.rows, dl.wk.cols, use_f16_swizzle);
                if (!ls.k_eq_v) {
                    launch_gemm_wmma_q32_i8_fast(st, dl.wv.type, dl.wv.ptr, q8_soa, v_out, m, dl.wv.rows, dl.wv.cols, use_f16_swizzle);
                }
            }
        };
        auto ffn_q32_i8 = [&](hipStream_t st, const DevLayer & dl,
                              void * q8_soa, float * ff_gate_base, float * ff_gate_buf, float * ff_up_buf,
                              float * proj_out, int32_t m, int32_t ff_count) {
            if (use_f16_fuse_ffn && dl.ffn_gate.type == dl.ffn_up.type &&
                launch_gemm_wmma_q32_i8_geglu(
                    st, dl.ffn_gate.type, dl.ffn_gate.ptr, dl.ffn_up.ptr,
                    q8_soa, ff_gate_base, m, ff_count, cfg.n_embd, use_f16_swizzle)) {
                launch_gemm_wmma_q32_i8_fast(st, dl.ffn_down.type, dl.ffn_down.ptr, ff_gate_base, proj_out, m, dl.ffn_down.rows, dl.ffn_down.cols, use_f16_swizzle);
                return;
            }
            launch_gemm_wmma_q32_i8_fast(st, dl.ffn_gate.type, dl.ffn_gate.ptr, q8_soa, ff_gate_buf, m, dl.ffn_gate.rows, dl.ffn_gate.cols, use_f16_swizzle);
            launch_gemm_wmma_q32_i8_fast(st, dl.ffn_up.type,   dl.ffn_up.ptr,   q8_soa, ff_up_buf,   m, dl.ffn_up.rows,   dl.ffn_up.cols,   use_f16_swizzle);
            launch_geglu_q8_soa_tiled(st, ff_gate_buf, ff_up_buf, q8_soa, m, ff_count);
            launch_gemm_wmma_q32_i8_fast(st, dl.ffn_down.type, dl.ffn_down.ptr, q8_soa, proj_out, m, dl.ffn_down.rows, dl.ffn_down.cols, use_f16_swizzle);
        };

        // Pipelined Prefill Compute + AllReduce Overlap (split M along token axis into 128-tok chunks):
        // Overlaps AR1(c) with WO(c+1..)/FFN(0..c-1) and AR2(c) with FFN(c+1..)/QKV(L+1, 0..c-1)!
        // Split only on full 128-token WMMA tiles for FITQ.
        const bool fit_pipe = ranks[0].output.fit.bits && n_tokens % 256 == 0;
        // Q4_0 and Q8_0 weights take Q8_1 rows, with the kernels of the unpipelined path: bitwise identical.
        const bool q8_pipe = use_fast_gemv && !use_f16x && q32_pipe;
        const bool use_pp_overlap = (!graph_mode && !do_prof && pp_overlap && plan.n_ranks == 2 &&
                                     (use_f16x || fit_pipe || q8_pipe) && use_fast_ar && n_tokens >= 512 &&
                                     ranks[0].ar_stream != nullptr && ranks[1].ar_stream != nullptr);
        if (use_pp_overlap) {
            const int n_chunks = fit_pipe ? 2 : std::min(pp_chunks, n_tokens / 128);
            // Preserve the unpipelined FP32 residual and norm operation order.
            auto post_fit = [&](hipStream_t st,float *x,float *proj,const float *post,
                                const float *scale,const float *next,float *out,int count) {
                launch_rms_norm(st,proj,post,proj,count,cfg.n_embd,cfg.rms_eps);
                launch_add_scale(st,x,proj,scale,x,(int64_t)count*cfg.n_embd);
                launch_rms_norm(st,x,next,out,count,cfg.n_embd,cfg.rms_eps);
            };
            int32_t c_off[DevRankState::kPipeMaxChunks];
            int32_t c_len[DevRankState::kPipeMaxChunks];
            const int32_t base_chunk = (n_tokens / n_chunks) & ((q8_pipe || (use_f16x && !use_fp8x)) ? ~127 : ~15); // multiple of 128 for tiled/q8_pipe
            for (int c = 0; c < n_chunks; ++c) {
                c_off[c] = c * base_chunk;
                c_len[c] = (c + 1 < n_chunks) ? base_chunk : (n_tokens - c * base_chunk);
            }

            auto pipe_allreduce = [&](int r, int slot, int tok, float * data, int64_t n_elems) {
                launch_tp2_allreduce_fast(ranks[r].ar_stream, ar_ring, r, slot, tok, data, n_elems, pp_ar_blocks);
            };
            // Attention by chunk as well: the first AllReduce of a chunk then overlaps the projections and the attention
            // of the next one, not just its output projection. A row only looks back, at cells its own or an earlier
            // chunk has stored, so the bits stay the same. Images look ahead and need all rows of the batch at once.
            const bool chunk_attn = (q8_pipe || (use_f16x && !use_fp8x)) && use_fast_qkv_norm && !n_images &&
                                    chunk_attention;

            for (int32_t il = 0; il < cfg.n_layer; ++il) {
                const auto & ls = cfg.layers[(size_t)il];
                const int32_t kv_src_layer = ls.has_kv ? il : ls.kv_source;
                const bool single_v = (params.kv_mode == G4_KV_SINGLE_V && !ls.is_swa && cfg.layers[(size_t)kv_src_layer].k_eq_v);

                if (chunk_attn && (ls.head_dim == 256 || ls.head_dim == 512)) {
                    int slot[DevRankState::kPipeMaxChunks], tok[DevRankState::kPipeMaxChunks];
                    for (int c = 0; c < n_chunks; ++c) tok[c] = ar_ring.next_token_and_slot(slot[c]);
                    for (int c = 0; c < n_chunks; ++c) for (int r = 0; r < 2; ++r) {
                        auto & rs = ranks[r];
                        const auto & sl = plan.rank[r];
                        auto & dl = rs.layers[(size_t)il];
                        auto & dl_kv = rs.layers[(size_t)kv_src_layer];
                        const int32_t q_heads  = ls.is_swa ? sl.swa_q_count  : sl.glb_q_count;
                        const int32_t kv_heads = ls.is_swa ? sl.swa_kv_count : sl.glb_kv_count;
                        const int32_t mo = c_off[c], mc = c_len[c];
                        float * x    = rs.d_x    + (size_t)mo * cfg.n_embd;
                        float * proj = rs.d_proj + (size_t)mo * cfg.n_embd;
                        const int32_t * pos = rs.d_positions + mo;
                        block_q8_1 * q8  = q8_pipe ? rs.d_q8_act : nullptr;
                        uint16_t *   f16 = q8_pipe ? nullptr : rs.d_x_f16;

                        G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -5);
                        const bool f16_tiled_e = !q8_pipe && use_f16_tiled_embd;
                        if (il) {
                            auto & prev = rs.layers[(size_t)(il - 1)];
                            G4_HIP_CHECK_RET(hipStreamWaitEvent(rs.stream, rs.ev_ar2[c], 0), err, -5);
                            launch_post_norm_add_pre_norm_q8_1(rs.stream, x, proj, prev.ffn_post_norm, prev.out_scale,
                                                               dl.attn_norm, q8, nullptr, mc, cfg.n_embd, cfg.rms_eps,
                                                               f16, nullptr, nullptr, f16_tiled_e, use_q32_i8);
                        } else if (use_q32_i8) {
                            launch_rms_norm_q8_soa_tiled(rs.stream, x, dl.attn_norm, q8, mc, cfg.n_embd, cfg.rms_eps);
                        } else if (q8) {
                            launch_rms_norm_q8_1(rs.stream, x, dl.attn_norm, q8, rs.d_norm, mc, cfg.n_embd, cfg.rms_eps);
                        } else {
                            launch_rms_norm_f16(rs.stream, x, dl.attn_norm, f16, nullptr, mc, cfg.n_embd, cfg.rms_eps, f16_tiled_e);
                        }
                        if (use_q32_i8) {
                            qkv_q32_i8(rs.stream, ls, dl, q8, rs.d_q, rs.d_k, rs.d_v, mc);
                        } else if (q8) {
                            linear_dispatch(rs.stream, true, dl.wq, nullptr, q8, rs.d_q, mc, nullptr);
                            if (ls.has_kv) {
                                linear_dispatch(rs.stream, true, dl.wk, nullptr, q8, rs.d_k, mc, nullptr);
                                if (!ls.k_eq_v) linear_dispatch(rs.stream, true, dl.wv, nullptr, q8, rs.d_v, mc, nullptr);
                            }
                        } else {
                            qkv_f16x(rs.stream, ls, dl, f16, rs.d_q, rs.d_k, rs.d_v, mc, f16_tiled_e);
                        }
                        launch_qnorm_rope_neox_fast(rs.stream, rs.d_q, dl.attn_q_norm, dl.rope_freqs, pos, mc, q_heads,
                                                    ls.head_dim, cfg.rms_eps, ls.rope_freq_base);
                        if (ls.has_kv) {
                            launch_kv_norm_rope_store_q8_fast(
                                rs.stream, rs.d_k, ls.k_eq_v ? rs.d_k : rs.d_v, dl.attn_k_norm, dl.rope_freqs, pos,
                                dl.k_qs, dl.k_d, dl.v_qs, dl.v_d, mc, kv_heads, ls.head_dim,
                                dl.kv_capacity, ls.is_swa, single_v, cfg.rms_eps, ls.rope_freq_base);
                        }
                        launch_flash_prefill_q8_fast(
                            rs.stream, rs.d_q, dl_kv.k_qs, dl_kv.k_d, dl_kv.v_qs, dl_kv.v_d,
                            dl_kv.attn_k_norm, dl_kv.rope_freqs, pos, rs.d_attn_out, mc, q_heads, kv_heads, ls.head_dim,
                            dl_kv.kv_capacity, ls.is_swa ? cfg.n_swa_win : 0, batch_max_pos, ls.rope_freq_base, single_v, nullptr);
                        const int32_t q_dim = q_heads * ls.head_dim;
                        if (use_q32_i8) {
                            launch_quantize_q8_soa_tiled(rs.stream, rs.d_attn_out, q8, mc, q_dim);
                            launch_gemm_wmma_q32_i8_fast(rs.stream, dl.wo.type, dl.wo.ptr, q8, proj, mc, dl.wo.rows, dl.wo.cols, use_f16_swizzle);
                        } else if (q8) {
                            launch_quantize_q8_1(rs.stream, rs.d_attn_out, q8, mc, q_dim);
                            linear_dispatch(rs.stream, true, dl.wo, nullptr, q8, proj, mc, nullptr);
                        } else {
                            const bool wo_tiled = f16x_tiles && ((q_dim & 31) == 0);
                            if (wo_tiled) launch_fp32_to_f16_tiled(rs.stream, rs.d_attn_out, f16, mc, q_dim);
                            else          launch_fp32_to_f16(rs.stream, rs.d_attn_out, f16, (int64_t)mc * q_dim);
                            linear_dispatch(rs.stream, true, dl.wo, nullptr, nullptr, proj, mc, f16, nullptr, nullptr, wo_tiled, use_f16_swizzle);
                        }
                        G4_HIP_CHECK_RET(hipEventRecord(rs.ev_wo[c], rs.stream), err, -6);
                        G4_HIP_CHECK_RET(hipStreamWaitEvent(rs.ar_stream, rs.ev_wo[c], 0), err, -6);
                        pipe_allreduce(r, slot[c], tok[c], proj, (int64_t)mc * cfg.n_embd);
                        G4_HIP_CHECK_RET(hipEventRecord(rs.ev_ar1[c], rs.ar_stream), err, -6);
                    }
                }
                else {
                // 1+2+3. Pre-norm (overlapped with prior layer's AR2 chunks for il > 0!) + QKV + RoPE + KV store + Attn
                for (int r = 0; r < 2; ++r) {
                    auto & rs = ranks[r];
                    const auto & sl = plan.rank[r];
                    auto & dl = rs.layers[(size_t)il];
                    auto & dl_kv = rs.layers[(size_t)kv_src_layer];
                    const int32_t q_heads  = ls.is_swa ? sl.swa_q_count  : sl.glb_q_count;
                    const int32_t kv_heads = ls.is_swa ? sl.swa_kv_count : sl.glb_kv_count;
                    const int32_t q_dim    = q_heads * ls.head_dim;
                    const int32_t kv_dim   = kv_heads * ls.head_dim;

                    G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -5);
                    uint8_t * x_fp8_buf = (uint8_t *)rs.d_x_f16;
                    const bool l_qkv_fp8 = qkv_use_fp8(il);
                    if (fit_pipe) {
                        for (int c=0;c<n_chunks;c++) {
                            int mo=c_off[c],mc=c_len[c];
                            size_t off=size_t(mo)*cfg.n_embd;
                            if (!il) {
                                launch_rms_norm(rs.stream,rs.d_x+off,dl.attn_norm,rs.d_norm,mc,cfg.n_embd,cfg.rms_eps);
                            } else {
                                auto &prev=rs.layers[il-1];
                                G4_HIP_CHECK_RET(hipStreamWaitEvent(rs.stream,rs.ev_ar2[c],0),err,-5);
                                post_fit(rs.stream,rs.d_x+off,rs.d_proj+off,prev.ffn_post_norm,prev.out_scale,
                                         dl.attn_norm,rs.d_norm,mc);
                            }
                            fit_linear(rs.stream,dl.wq,rs.d_norm,rs.d_q+mo*q_dim,mc);
                            fit_linear(rs.stream,dl.wk,nullptr,rs.d_k+mo*kv_dim,mc);
                            if (!ls.k_eq_v) fit_linear(rs.stream,dl.wv,nullptr,rs.d_v+mo*kv_dim,mc);
                        }
                    } else if (q8_pipe) {
                        for (int c = 0; c < n_chunks; ++c) {
                            const int32_t mo = c_off[c], mc = c_len[c];
                            const size_t off = (size_t)mo * cfg.n_embd;
                            if (il == 0) {
                                if (use_q32_i8) launch_rms_norm_q8_soa_tiled(rs.stream, rs.d_x + off, dl.attn_norm, rs.d_q8_act, mc, cfg.n_embd, cfg.rms_eps);
                                else            launch_rms_norm_q8_1(rs.stream, rs.d_x + off, dl.attn_norm, rs.d_q8_act, rs.d_norm, mc, cfg.n_embd, cfg.rms_eps);
                            } else {
                                auto & prev = rs.layers[(size_t)(il - 1)];
                                G4_HIP_CHECK_RET(hipStreamWaitEvent(rs.stream, rs.ev_ar2[c], 0), err, -5);
                                launch_post_norm_add_pre_norm_q8_1(rs.stream, rs.d_x + off, rs.d_proj + off, prev.ffn_post_norm, prev.out_scale,
                                                                   dl.attn_norm, rs.d_q8_act, nullptr, mc, cfg.n_embd, cfg.rms_eps,
                                                                   nullptr, nullptr, nullptr, false, use_q32_i8);
                            }
                            if (use_q32_i8) {
                                qkv_q32_i8(rs.stream, ls, dl, rs.d_q8_act,
                                           rs.d_q + (size_t)mo * q_dim, rs.d_k + (size_t)mo * kv_dim, rs.d_v + (size_t)mo * kv_dim, mc);
                            } else {
                                linear_dispatch(rs.stream, true, dl.wq, nullptr, rs.d_q8_act, rs.d_q + (size_t)mo * q_dim, mc);
                                if (ls.has_kv) {
                                    linear_dispatch(rs.stream, true, dl.wk, nullptr, rs.d_q8_act, rs.d_k + (size_t)mo * kv_dim, mc);
                                    if (!ls.k_eq_v) linear_dispatch(rs.stream, true, dl.wv, nullptr, rs.d_q8_act, rs.d_v + (size_t)mo * kv_dim, mc);
                                }
                            }
                        }
                    } else if (il == 0) {
                        if (l_qkv_fp8) {
                            launch_rms_norm_fp8(rs.stream, rs.d_x, dl.attn_norm, x_fp8_buf, rs.d_x_fp8_sc, n_tokens, cfg.n_embd, cfg.rms_eps);
                            linear_dispatch(rs.stream, true, dl.wq, rs.d_norm, nullptr, rs.d_q, n_tokens, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                            if (ls.has_kv) {
                                linear_dispatch(rs.stream, true, dl.wk, rs.d_norm, nullptr, rs.d_k, n_tokens, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                                if (!ls.k_eq_v) {
                                    linear_dispatch(rs.stream, true, dl.wv, rs.d_norm, nullptr, rs.d_v, n_tokens, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                                }
                            }
                        } else {
                            launch_rms_norm_f16(rs.stream, rs.d_x, dl.attn_norm, rs.d_x_f16, nullptr, n_tokens, cfg.n_embd, cfg.rms_eps, use_f16_tiled_embd);
                            qkv_f16x(rs.stream, ls, dl, rs.d_x_f16, rs.d_q, rs.d_k, rs.d_v, n_tokens, use_f16_tiled_embd);
                        }
                    } else {
                        auto & prev_dl = rs.layers[(size_t)(il - 1)];
                        for (int c = 0; c < n_chunks; ++c) {
                            const int32_t mo = c_off[c], mc = c_len[c];
                            float * d_x_c    = rs.d_x    + (size_t)mo * cfg.n_embd;
                            float * d_proj_c = rs.d_proj + (size_t)mo * cfg.n_embd;
                            float * d_q_c    = rs.d_q    + (size_t)mo * q_dim;
                            float * d_k_c    = rs.d_k    + (size_t)mo * kv_dim;
                            float * d_v_c    = rs.d_v    + (size_t)mo * kv_dim;
                            G4_HIP_CHECK_RET(hipStreamWaitEvent(rs.stream, rs.ev_ar2[c], 0), err, -5);
                            if (l_qkv_fp8) {
                                launch_post_norm_add_pre_norm_q8_1(
                                    rs.stream, d_x_c, d_proj_c, prev_dl.ffn_post_norm, prev_dl.out_scale,
                                    dl.attn_norm, nullptr, nullptr, mc, cfg.n_embd, cfg.rms_eps, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                                linear_dispatch(rs.stream, true, dl.wq, rs.d_norm, nullptr, d_q_c, mc, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                                if (ls.has_kv) {
                                    linear_dispatch(rs.stream, true, dl.wk, rs.d_norm, nullptr, d_k_c, mc, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                                    if (!ls.k_eq_v) {
                                        linear_dispatch(rs.stream, true, dl.wv, rs.d_norm, nullptr, d_v_c, mc, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                                    }
                                }
                            } else {
                                launch_post_norm_add_pre_norm_q8_1(
                                    rs.stream, d_x_c, d_proj_c, prev_dl.ffn_post_norm, prev_dl.out_scale,
                                    dl.attn_norm, nullptr, nullptr, mc, cfg.n_embd, cfg.rms_eps, rs.d_x_f16, nullptr, nullptr, use_f16_tiled_embd);
                                qkv_f16x(rs.stream, ls, dl, rs.d_x_f16, d_q_c, d_k_c, d_v_c, mc, use_f16_tiled_embd);
                            }
                        }
                    }

                    if (use_fast_qkv_norm && (ls.head_dim == 256 || ls.head_dim == 512)) {
                        launch_qnorm_rope_neox_fast(rs.stream, rs.d_q, dl.attn_q_norm, dl.rope_freqs,
                                                    rs.d_positions, n_tokens, q_heads, ls.head_dim, cfg.rms_eps, ls.rope_freq_base);
                    } else {
                        launch_rms_norm(rs.stream, rs.d_q, dl.attn_q_norm, rs.d_q, n_tokens * q_heads, ls.head_dim, cfg.rms_eps);
                        launch_rope_neox(rs.stream, rs.d_q, rs.d_q, rs.d_positions, dl.rope_freqs,
                                         n_tokens, q_heads, ls.head_dim, ls.rope_freq_base);
                    }
                    if (ls.has_kv) {
                        if (use_fast_qkv_norm && (ls.head_dim == 256 || ls.head_dim == 512)) {
                            launch_kv_norm_rope_store_q8_fast(
                                rs.stream, rs.d_k, ls.k_eq_v ? rs.d_k : rs.d_v,
                                dl.attn_k_norm, dl.rope_freqs, rs.d_positions,
                                dl.k_qs, dl.k_d, dl.v_qs, dl.v_d, n_tokens, kv_heads, ls.head_dim,
                                dl.kv_capacity, ls.is_swa, single_v, cfg.rms_eps, ls.rope_freq_base);
                        } else {
                            if (ls.k_eq_v) launch_rms_norm(rs.stream, rs.d_k, nullptr, rs.d_v, n_tokens * kv_heads, ls.head_dim, cfg.rms_eps);
                            else           launch_rms_norm(rs.stream, rs.d_v, nullptr, rs.d_v, n_tokens * kv_heads, ls.head_dim, cfg.rms_eps);
                            launch_store_kv_q8_0(rs.stream, rs.d_v, dl.v_qs, dl.v_d, rs.d_positions,
                                                 n_tokens, kv_heads, ls.head_dim, dl.kv_capacity, ls.is_swa);
                            if (!single_v) {
                                launch_rms_norm(rs.stream, rs.d_k, dl.attn_k_norm, rs.d_k, n_tokens * kv_heads, ls.head_dim, cfg.rms_eps);
                                launch_rope_neox(rs.stream, rs.d_k, rs.d_k, rs.d_positions, dl.rope_freqs,
                                                 n_tokens, kv_heads, ls.head_dim, ls.rope_freq_base);
                                launch_store_kv_q8_0(rs.stream, rs.d_k, dl.k_qs, dl.k_d, rs.d_positions,
                                                     n_tokens, kv_heads, ls.head_dim, dl.kv_capacity, ls.is_swa);
                            }
                        }
                    }

                    // 4. Causal Attention on full n_tokens (maximum KV L2 reuse!)
                    if (use_fast_qkv_norm && (ls.head_dim == 256 || ls.head_dim == 512)) {
                        launch_flash_prefill_q8_fast(
                            rs.stream, rs.d_q, dl_kv.k_qs, dl_kv.k_d, dl_kv.v_qs, dl_kv.v_d,
                            dl_kv.attn_k_norm, dl_kv.rope_freqs, rs.d_positions, rs.d_attn_out,
                            n_tokens, q_heads, kv_heads, ls.head_dim,
                            dl_kv.kv_capacity, ls.is_swa ? cfg.n_swa_win : 0,
                            batch_max_pos, ls.rope_freq_base, single_v, n_images && ls.is_swa ? rs.d_reach : nullptr);
                    } else {
                        launch_attention_q8_ref(
                            rs.stream, rs.d_q, dl_kv.k_qs, dl_kv.k_d, dl_kv.v_qs, dl_kv.v_d,
                            dl_kv.attn_k_norm, dl_kv.rope_freqs, rs.d_positions, rs.d_attn_out,
                            n_tokens, q_heads, kv_heads, ls.head_dim,
                            dl_kv.kv_capacity, ls.is_swa ? cfg.n_swa_win : 0,
                            batch_max_pos, ls.rope_freq_base, single_v);
                    }
                    if (fit_pipe) continue;
                    // Convert full attn_out -> FP8, FP16 or Q8_1 once before chunked WO (q32_i8 quantizes per-chunk below)
                    if (use_q32_i8) {
                        // per-chunk SoA quantize inside loop below
                    } else if (q8_pipe) {
                        launch_quantize_q8_1(rs.stream, rs.d_attn_out, rs.d_q8_act, n_tokens, q_dim);
                    } else if (wo_use_fp8(il)) {
                        launch_fp32_to_fp8_rows(rs.stream, rs.d_attn_out, (uint8_t *)rs.d_x_f16, rs.d_x_fp8_sc, n_tokens, q_dim);
                    } else if (!use_fp8x && f16x_tiles && ((base_chunk & 127) == 0) && ((q_dim & 31) == 0)) {
                        launch_fp32_to_f16_tiled(rs.stream, rs.d_attn_out, rs.d_x_f16, n_tokens, q_dim);
                    } else {
                        launch_fp32_to_f16(rs.stream, rs.d_attn_out, rs.d_x_f16, (int64_t)n_tokens * q_dim);
                    }
                }

                // 5. Chunked WO (compute_stream) + AR1 (ar_stream)
                const bool l_wo_fp8 = wo_use_fp8(il);
                for (int c = 0; c < n_chunks; ++c) {
                    const int32_t mo = c_off[c], mc = c_len[c];
                    int slot_idx = 0;
                    const int tok = ar_ring.next_token_and_slot(slot_idx);
                    for (int r = 0; r < 2; ++r) {
                        auto & rs = ranks[r];
                        const auto & sl = plan.rank[r];
                        auto & dl = rs.layers[(size_t)il];
                        const int32_t q_dim = (ls.is_swa ? sl.swa_q_count : sl.glb_q_count) * ls.head_dim;
                        float * d_proj_c = rs.d_proj + (size_t)mo * cfg.n_embd;

                        G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -6);
                        if (fit_pipe) {
                            fit_linear(rs.stream,dl.wo,rs.d_attn_out+mo*q_dim,d_proj_c,mc);
                        } else if (use_q32_i8) {
                            launch_quantize_q8_soa_tiled(rs.stream, rs.d_attn_out + (size_t)mo * q_dim, rs.d_q8_act, mc, q_dim);
                            launch_gemm_wmma_q32_i8_fast(rs.stream, dl.wo.type, dl.wo.ptr, rs.d_q8_act, d_proj_c, mc, dl.wo.rows, dl.wo.cols, use_f16_swizzle);
                        } else if (q8_pipe) {
                            linear_dispatch(rs.stream, true, dl.wo, nullptr, rs.d_q8_act + (size_t)mo * (q_dim / 32), d_proj_c, mc);
                        } else if (l_wo_fp8) {
                            const uint8_t * x_q8_c = (const uint8_t *)rs.d_x_f16 + (size_t)mo * q_dim;
                            linear_dispatch(rs.stream, true, dl.wo, rs.d_attn_out, nullptr, d_proj_c, mc, nullptr, x_q8_c, rs.d_x_fp8_sc + mo);
                        } else {
                            const bool wo_tiled = !use_fp8x && f16x_tiles && ((base_chunk & 127) == 0) && ((q_dim & 31) == 0);
                            const uint16_t * x_q_c = rs.d_x_f16 + (size_t)mo * q_dim;
                            linear_dispatch(rs.stream, true, dl.wo, rs.d_attn_out, nullptr, d_proj_c, mc, x_q_c, nullptr, nullptr, wo_tiled, use_f16_swizzle);
                        }
                        G4_HIP_CHECK_RET(hipEventRecord(rs.ev_wo[c], rs.stream), err, -6);
                        G4_HIP_CHECK_RET(hipStreamWaitEvent(rs.ar_stream, rs.ev_wo[c], 0), err, -6);
                        pipe_allreduce(r, slot_idx, tok, d_proj_c, (int64_t)mc * cfg.n_embd);
                        G4_HIP_CHECK_RET(hipEventRecord(rs.ev_ar1[c], rs.ar_stream), err, -6);
                    }
                }
                // (the event records above submit both streams)
                }

                // 6. Chunked PostNorm1 + FFN (compute_stream) + AR2 (ar_stream)
                const bool l_ff_gu_fp8 = ff_gu_use_fp8(il);
                const bool l_ff_dn_fp8 = ff_dn_use_fp8(il);
                for (int c = 0; c < n_chunks; ++c) {
                    const int32_t mo = c_off[c], mc = c_len[c];
                    int slot_idx = 0;
                    const int tok = ar_ring.next_token_and_slot(slot_idx);
                    for (int r = 0; r < 2; ++r) {
                        auto & rs = ranks[r];
                        const auto & sl = plan.rank[r];
                        auto & dl = rs.layers[(size_t)il];
                        float * d_x_c       = rs.d_x       + (size_t)mo * cfg.n_embd;
                        float * d_proj_c    = rs.d_proj    + (size_t)mo * cfg.n_embd;
                        float * d_ff_gate_c = rs.d_ff_gate + (size_t)mo * sl.ff_count;
                        float * d_ff_up_c   = rs.d_ff_up   + (size_t)mo * sl.ff_count;
                        uint8_t * x_fp8_buf = (uint8_t *)rs.d_x_f16;

                        G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -7);
                        G4_HIP_CHECK_RET(hipStreamWaitEvent(rs.stream, rs.ev_ar1[c], 0), err, -7);
                        if (fit_pipe) {
                            post_fit(rs.stream,d_x_c,d_proj_c,dl.attn_post_norm,nullptr,dl.ffn_norm,rs.d_norm,mc);
                            fit_linear(rs.stream,dl.ffn_gate,rs.d_norm,d_ff_gate_c,mc);
                            fit_linear(rs.stream,dl.ffn_up,nullptr,d_ff_up_c,mc);
                            launch_geglu(rs.stream,d_ff_gate_c,d_ff_up_c,d_ff_gate_c,(int64_t)mc*sl.ff_count);
                            fit_linear(rs.stream,dl.ffn_down,d_ff_gate_c,d_proj_c,mc);
                        } else if (use_q32_i8) {
                            launch_post_norm_add_pre_norm_q8_1(rs.stream, d_x_c, d_proj_c, dl.attn_post_norm, nullptr,
                                                               dl.ffn_norm, rs.d_q8_act, nullptr, mc, cfg.n_embd, cfg.rms_eps,
                                                               nullptr, nullptr, nullptr, false, true);
                            ffn_q32_i8(rs.stream, dl, rs.d_q8_act, rs.d_ff_gate, d_ff_gate_c, d_ff_up_c,
                                       d_proj_c, mc, sl.ff_count);
                        } else if (q8_pipe) {
                            launch_post_norm_add_pre_norm_q8_1(rs.stream, d_x_c, d_proj_c, dl.attn_post_norm, nullptr,
                                                               dl.ffn_norm, rs.d_q8_act, nullptr, mc, cfg.n_embd, cfg.rms_eps);
                            linear_dispatch(rs.stream, true, dl.ffn_gate, nullptr, rs.d_q8_act, d_ff_gate_c, mc);
                            linear_dispatch(rs.stream, true, dl.ffn_up, nullptr, rs.d_q8_act, d_ff_up_c, mc);
                            launch_geglu_q8_1(rs.stream, d_ff_gate_c, d_ff_up_c, rs.d_q8_act, mc, sl.ff_count);
                            linear_dispatch(rs.stream, true, dl.ffn_down, nullptr, rs.d_q8_act, d_proj_c, mc);
                        } else if (!l_ff_gu_fp8 && !l_ff_dn_fp8) {
                            launch_post_norm_add_pre_norm_q8_1(
                                rs.stream, d_x_c, d_proj_c, dl.attn_post_norm, nullptr,
                                dl.ffn_norm, nullptr, nullptr, mc, cfg.n_embd, cfg.rms_eps,
                                rs.d_x_f16, nullptr, nullptr, use_f16_tiled_embd);
                            ffn_f16x(rs.stream, dl, rs.d_x_f16, rs.d_ff_gate, d_ff_gate_c, d_ff_up_c,
                                     rs.d_x_f16, d_proj_c, mc, sl.ff_count);
                        } else {
                            if (l_ff_gu_fp8) {
                                launch_post_norm_add_pre_norm_q8_1(
                                    rs.stream, d_x_c, d_proj_c, dl.attn_post_norm, nullptr,
                                    dl.ffn_norm, nullptr, nullptr, mc, cfg.n_embd, cfg.rms_eps, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                                linear_dispatch(rs.stream, true, dl.ffn_gate, rs.d_norm, nullptr, d_ff_gate_c, mc, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                                linear_dispatch(rs.stream, true, dl.ffn_up,   rs.d_norm, nullptr, d_ff_up_c,   mc, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                            } else {
                                launch_post_norm_add_pre_norm_q8_1(
                                    rs.stream, d_x_c, d_proj_c, dl.attn_post_norm, nullptr,
                                    dl.ffn_norm, nullptr, nullptr, mc, cfg.n_embd, cfg.rms_eps, rs.d_x_f16);
                                linear_dispatch(rs.stream, true, dl.ffn_gate, rs.d_norm, nullptr, d_ff_gate_c, mc, rs.d_x_f16);
                                linear_dispatch(rs.stream, true, dl.ffn_up,   rs.d_norm, nullptr, d_ff_up_c,   mc, rs.d_x_f16);
                            }
                            if (l_ff_dn_fp8) {
                                launch_geglu_fp8(rs.stream, d_ff_gate_c, d_ff_up_c, x_fp8_buf, rs.d_x_fp8_sc, mc, sl.ff_count);
                                linear_dispatch(rs.stream, true, dl.ffn_down, d_ff_gate_c, nullptr, d_proj_c, mc, nullptr, x_fp8_buf, rs.d_x_fp8_sc);
                            } else {
                                launch_geglu_f16(rs.stream, d_ff_gate_c, d_ff_up_c, rs.d_x_f16, (int64_t)mc * sl.ff_count);
                                linear_dispatch(rs.stream, true, dl.ffn_down, d_ff_gate_c, nullptr, d_proj_c, mc, rs.d_x_f16);
                            }
                        }
                        G4_HIP_CHECK_RET(hipEventRecord(rs.ev_ffn[c], rs.stream), err, -7);

                        G4_HIP_CHECK_RET(hipStreamWaitEvent(rs.ar_stream, rs.ev_ffn[c], 0), err, -8);
                        pipe_allreduce(r, slot_idx, tok, d_proj_c, (int64_t)mc * cfg.n_embd);
                        G4_HIP_CHECK_RET(hipEventRecord(rs.ev_ar2[c], rs.ar_stream), err, -8);
                    }
                }
                // (the event records above submit both streams)
            }

            // Final layer PostNorm2 + output_norm -> d_h_nextn (synchronizes ar_stream back into rs.stream!)
            for (int r = 0; r < 2; ++r) {
                auto & rs = ranks[r];
                auto & last_dl = rs.layers[(size_t)(cfg.n_layer - 1)];
                G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -9);
                for (int c = 0; c < n_chunks; ++c) {
                    const int32_t mo = c_off[c], mc = c_len[c];
                    float * d_x_c      = rs.d_x       + (size_t)mo * cfg.n_embd;
                    float * d_proj_c   = rs.d_proj    + (size_t)mo * cfg.n_embd;
                    float * d_h_next_c = rs.d_h_nextn + (size_t)mo * cfg.n_embd;
                    G4_HIP_CHECK_RET(hipStreamWaitEvent(rs.stream, rs.ev_ar2[c], 0), err, -9);
                    if (fit_pipe) {
                        post_fit(rs.stream,d_x_c,d_proj_c,last_dl.ffn_post_norm,last_dl.out_scale,
                                 rs.output_norm,d_h_next_c,mc);
                    } else launch_post_norm_add_pre_norm_q8_1(
                        rs.stream, d_x_c, d_proj_c, last_dl.ffn_post_norm, last_dl.out_scale,
                        rs.output_norm, nullptr, d_h_next_c, mc, cfg.n_embd, cfg.rms_eps, nullptr);
                }
            }
        } else for (int32_t il = 0; il < cfg.n_layer; ++il) {
            const int lb = 2 + il * 10;
            const auto & ls = cfg.layers[(size_t)il];
            const int32_t kv_src_layer = ls.has_kv ? il : ls.kv_source;
            const bool single_v = (params.kv_mode == G4_KV_SINGLE_V && !ls.is_swa && cfg.layers[(size_t)kv_src_layer].k_eq_v);

            float * proj_ptrs[2] = {ranks[0].d_proj, ranks[1].d_proj};

            for (int r = 0; r < plan.n_ranks; ++r) {
                auto & rs = ranks[r];
                const auto & sl = plan.rank[r];
                auto & dl = rs.layers[(size_t)il];
                auto & dl_kv = rs.layers[(size_t)kv_src_layer];

                const int32_t q_heads  = ls.is_swa ? sl.swa_q_count  : sl.glb_q_count;
                const int32_t kv_heads = ls.is_swa ? sl.swa_kv_count : sl.glb_kv_count;
                const int32_t q_dim    = q_heads * ls.head_dim;
                const int32_t * pos_ptr = graph_mode ? rs.d_step_args->positions : rs.d_positions;
                const int32_t * kmp_ptr = graph_mode ? &rs.d_step_args->kv_max_pos : nullptr;

                G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -5);
                stamp(r, lb + 0);

                // 1. Pre-attention RMSNorm (for layer 0, or ref mode; in fast mode layers >0 already fused in P2!)
                const bool l_qkv_fp8 = qkv_use_fp8(il);
                if (l_qkv_fp8) {
                    if (il == 0) {
                        launch_rms_norm_fp8(rs.stream, rs.d_x, dl.attn_norm, (uint8_t *)rs.d_x_f16, rs.d_x_fp8_sc, n_tokens, cfg.n_embd, cfg.rms_eps);
                    }
                } else if (use_f16x) {
                    if (il == 0) {
                        launch_rms_norm_f16(rs.stream, rs.d_x, dl.attn_norm, rs.d_x_f16, nullptr, n_tokens, cfg.n_embd, cfg.rms_eps, use_f16_tiled_embd);
                    }
                } else if (use_q32_i8) {
                    if (il == 0) {
                        launch_rms_norm_q8_soa_tiled(rs.stream, rs.d_x, dl.attn_norm, rs.d_q8_act, n_tokens, cfg.n_embd, cfg.rms_eps);
                    }
                } else if (use_fast_gemv) {
                    if (il == 0) {
                        launch_rms_norm_q8_1(rs.stream, rs.d_x, dl.attn_norm, rs.d_q8_act, rs.d_norm, n_tokens, cfg.n_embd, cfg.rms_eps);
                    }
                } else {
                    launch_rms_norm(rs.stream, rs.d_x, dl.attn_norm, rs.d_norm, n_tokens, cfg.n_embd, cfg.rms_eps);
                }

                // 2+3. Q, K, V projections (fused into 1 GEMV launch on M <= 4 when quant types match!)
                const uint16_t * x_f16_ptr = (use_f16x && !l_qkv_fp8) ? rs.d_x_f16 : nullptr;
                const uint8_t *  x_fp8_ptr = l_qkv_fp8 ? (const uint8_t *)rs.d_x_f16 : nullptr;
                const float *    x_sc_ptr  = l_qkv_fp8 ? rs.d_x_fp8_sc : nullptr;
                const bool can_fuse_qkv = use_fast_gemv && n_tokens <= 4 && ls.has_kv &&
                                          dl.wq.type == GGMLType::Q4_K && dl.wk.type == GGMLType::Q4_K;
                const bool include_v = can_fuse_qkv && !ls.k_eq_v && dl.wv.type == GGMLType::Q4_K;
                if (dl.wq.fit.bits) {
                    // Shared input signs and rotation verified by FitReader.
                    fit_linear(rs.stream,dl.wq,rs.d_norm,rs.d_q,n_tokens);
                    fit_linear(rs.stream,dl.wk,nullptr,rs.d_k,n_tokens);
                    if (!ls.k_eq_v) fit_linear(rs.stream,dl.wv,nullptr,rs.d_v,n_tokens);
                } else if (can_fuse_qkv) {
                    launch_gemv_multi_q8_1_fast(
                        rs.stream, GGMLType::Q4_K,
                        dl.wq.ptr, dl.wq.rows, rs.d_q,
                        dl.wk.ptr, dl.wk.rows, rs.d_k,
                        include_v ? dl.wv.ptr : nullptr, include_v ? dl.wv.rows : 0, include_v ? rs.d_v : nullptr,
                        rs.d_q8_act, n_tokens, cfg.n_embd);
                    if (!ls.k_eq_v && !include_v) {
                        linear_dispatch(rs.stream, use_fast_gemv, dl.wv, rs.d_norm, rs.d_q8_act, rs.d_v, n_tokens);
                    }
                } else if (use_q32_i8) {
                    qkv_q32_i8(rs.stream, ls, dl, rs.d_q8_act, rs.d_q, rs.d_k, rs.d_v, n_tokens);
                } else if (use_f16x && !l_qkv_fp8) {
                    qkv_f16x(rs.stream, ls, dl, rs.d_x_f16, rs.d_q, rs.d_k, rs.d_v, n_tokens, use_f16_tiled_embd);
                } else {
                    linear_dispatch(rs.stream, use_fast_gemv, dl.wq, rs.d_norm, rs.d_q8_act, rs.d_q, n_tokens, x_f16_ptr, x_fp8_ptr, x_sc_ptr);
                    if (ls.has_kv) {
                        linear_dispatch(rs.stream, use_fast_gemv, dl.wk, rs.d_norm, rs.d_q8_act, rs.d_k, n_tokens, x_f16_ptr, x_fp8_ptr, x_sc_ptr);
                        if (!ls.k_eq_v) {
                            linear_dispatch(rs.stream, use_fast_gemv, dl.wv, rs.d_norm, rs.d_q8_act, rs.d_v, n_tokens, x_f16_ptr, x_fp8_ptr, x_sc_ptr);
                        }
                    }
                }
                if (use_fast_qkv_norm && (ls.head_dim == 256 || ls.head_dim == 512)) {
                    launch_qnorm_rope_neox_fast(rs.stream, rs.d_q, dl.attn_q_norm, dl.rope_freqs,
                                                pos_ptr, n_tokens, q_heads, ls.head_dim, cfg.rms_eps, ls.rope_freq_base);
                } else {
                    launch_rms_norm(rs.stream, rs.d_q, dl.attn_q_norm, rs.d_q, n_tokens * q_heads, ls.head_dim, cfg.rms_eps);
                    launch_rope_neox(rs.stream, rs.d_q, rs.d_q, pos_ptr, dl.rope_freqs,
                                     n_tokens, q_heads, ls.head_dim, ls.rope_freq_base);
                }

                // KV fused Norm/RoPE/Q8_0 KV store
                if (ls.has_kv) {
                    if (use_fast_qkv_norm && (ls.head_dim == 256 || ls.head_dim == 512)) {
                        launch_kv_norm_rope_store_q8_fast(
                            rs.stream, rs.d_k, ls.k_eq_v ? rs.d_k : rs.d_v,
                            dl.attn_k_norm, dl.rope_freqs, pos_ptr,
                            dl.k_qs, dl.k_d, dl.v_qs, dl.v_d, n_tokens, kv_heads, ls.head_dim,
                            dl.kv_capacity, ls.is_swa, single_v, cfg.rms_eps, ls.rope_freq_base);
                    } else {
                        if (ls.k_eq_v) {
                            launch_rms_norm(rs.stream, rs.d_k, nullptr, rs.d_v, n_tokens * kv_heads, ls.head_dim, cfg.rms_eps);
                        } else {
                            launch_rms_norm(rs.stream, rs.d_v, nullptr, rs.d_v, n_tokens * kv_heads, ls.head_dim, cfg.rms_eps);
                        }
                        launch_store_kv_q8_0(rs.stream, rs.d_v, dl.v_qs, dl.v_d, pos_ptr,
                                             n_tokens, kv_heads, ls.head_dim, dl.kv_capacity, ls.is_swa);
                        if (!single_v) {
                            launch_rms_norm(rs.stream, rs.d_k, dl.attn_k_norm, rs.d_k, n_tokens * kv_heads, ls.head_dim, cfg.rms_eps);
                            launch_rope_neox(rs.stream, rs.d_k, rs.d_k, pos_ptr, dl.rope_freqs,
                                             n_tokens, kv_heads, ls.head_dim, ls.rope_freq_base);
                            launch_store_kv_q8_0(rs.stream, rs.d_k, dl.k_qs, dl.k_d, pos_ptr,
                                                 n_tokens, kv_heads, ls.head_dim, dl.kv_capacity, ls.is_swa);
                        }
                    }
                }
                stamp(r, lb + 1); // end QKV

                // 4. Causal Attention
                bool attn_wrote_q8 = false;
                if (use_fast_attn) {
                    const int32_t f_splits = graph_mode ? (ls.is_swa ? swa_splits : glb_splits) : 0;
                    attn_wrote_q8 = launch_flash_decode_q8_fast(
                        rs.stream, rs.d_q, dl_kv.k_qs, dl_kv.k_d, dl_kv.v_qs, dl_kv.v_d,
                        dl_kv.attn_k_norm, dl_kv.rope_freqs, pos_ptr,
                        rs.d_fd_partial, rs.d_attn_out,
                        n_tokens, q_heads, kv_heads, ls.head_dim,
                        dl_kv.kv_capacity, ls.is_swa ? cfg.n_swa_win : 0,
                        batch_max_pos, ls.rope_freq_base, single_v, rs.fd_max_splits,
                        kmp_ptr, f_splits, use_fast_gemv ? rs.d_q8_act : nullptr, verify ? positions : nullptr);
                } else if (use_fast_qkv_norm && (ls.head_dim == 256 || ls.head_dim == 512)) {
                    launch_flash_prefill_q8_fast(
                        rs.stream, rs.d_q, dl_kv.k_qs, dl_kv.k_d, dl_kv.v_qs, dl_kv.v_d,
                        dl_kv.attn_k_norm, dl_kv.rope_freqs, pos_ptr, rs.d_attn_out,
                        n_tokens, q_heads, kv_heads, ls.head_dim,
                        dl_kv.kv_capacity, ls.is_swa ? cfg.n_swa_win : 0,
                        batch_max_pos, ls.rope_freq_base, single_v, n_images && ls.is_swa ? rs.d_reach : nullptr);
                } else {
                    launch_attention_q8_ref(
                        rs.stream, rs.d_q, dl_kv.k_qs, dl_kv.k_d, dl_kv.v_qs, dl_kv.v_d,
                        dl_kv.attn_k_norm, dl_kv.rope_freqs, pos_ptr, rs.d_attn_out,
                        n_tokens, q_heads, kv_heads, ls.head_dim,
                        dl_kv.kv_capacity, ls.is_swa ? cfg.n_swa_win : 0,
                        batch_max_pos, ls.rope_freq_base, single_v);
                }
                stamp(r, lb + 2); // end Attn
                const bool l_wo_fp8 = wo_use_fp8(il);
                const bool l_wo_tiled = use_f16x && !use_fp8x && f16x_tiles && !l_wo_fp8 && ((q_dim & 31) == 0);
                if (l_wo_fp8) {
                    launch_fp32_to_fp8_rows(rs.stream, rs.d_attn_out, (uint8_t *)rs.d_x_f16, rs.d_x_fp8_sc, n_tokens, q_dim);
                } else if (use_f16x) {
                    if (l_wo_tiled) launch_fp32_to_f16_tiled(rs.stream, rs.d_attn_out, rs.d_x_f16, n_tokens, q_dim);
                    else            launch_fp32_to_f16(rs.stream, rs.d_attn_out, rs.d_x_f16, (int64_t)n_tokens * q_dim);
                } else if (use_q32_i8) {
                    launch_quantize_q8_soa_tiled(rs.stream, rs.d_attn_out, rs.d_q8_act, n_tokens, q_dim);
                } else if (use_fast_gemv && !attn_wrote_q8) {
                    launch_quantize_q8_1(rs.stream, rs.d_attn_out, rs.d_q8_act, n_tokens, q_dim);
                }

                // 5. Output projection (partial sum across TP ranks)
                if (use_q32_i8) {
                    launch_gemm_wmma_q32_i8_fast(rs.stream, dl.wo.type, dl.wo.ptr, rs.d_q8_act, rs.d_proj, n_tokens, dl.wo.rows, dl.wo.cols, use_f16_swizzle);
                } else {
                    linear_dispatch(rs.stream, use_fast_gemv, dl.wo, rs.d_attn_out, rs.d_q8_act, rs.d_proj, n_tokens,
                                    (use_f16x && !l_wo_fp8) ? rs.d_x_f16 : nullptr,
                                    l_wo_fp8 ? (const uint8_t *)rs.d_x_f16 : nullptr,
                                    l_wo_fp8 ? rs.d_x_fp8_sc : nullptr,
                                    l_wo_tiled, use_f16_swizzle && !l_wo_fp8);
                }
                stamp(r, lb + 3); // end WO
            }

            // Decode: fuse each TP2 AllReduce with the following post-norm kernel (one launch, no proj round trip).
            // MTP verify graphs keep the fused kernel (device-resolved ring token) so graph replay runs exactly the
            // eager verify kernel sequence; decode graphs keep the unfused graph AllReduce (unchanged behaviour).
            const bool fuse_ar = (!graph_mode || verify) && !use_f16x && !use_q32_i8 && plan.n_ranks == 2 && use_fast_gemv &&
                                 use_fast_ar && tp2_ar_post_norm_supported(n_tokens, cfg.n_embd);
            int fuse_slot = 0, fuse_tok = 0, fuse_off = 0;
            auto fused_ar_post_norm = [&](int r, const float * post_w, const float * scale_dev, const float * next_w,
                                          block_q8_1 * next_q8, float * next_f32) {
                auto & rs = ranks[r];
                if (graph_mode) {
                    launch_tp2_ar_post_norm_q8_1_graph(
                        rs.stream, ar_ring, r, &rs.d_step_args->ar_token_base, fuse_off,
                        rs.d_x, rs.d_proj, post_w, scale_dev, next_w, next_q8, next_f32, n_tokens, cfg.n_embd, cfg.rms_eps);
                } else {
                    launch_tp2_ar_post_norm_q8_1(
                        rs.stream, ar_ring, r, fuse_slot, fuse_tok,
                        rs.d_x, rs.d_proj, post_w, scale_dev, next_w, next_q8, next_f32, n_tokens, cfg.n_embd, cfg.rms_eps);
                }
            };
            if (fuse_ar) {
                if (graph_mode) fuse_off = graph_ar_offset++;
                else fuse_tok = ar_ring.next_token_and_slot(fuse_slot);
            } else if (!do_allreduce(proj_ptrs, (int64_t)n_tokens * cfg.n_embd, graph_mode)) {
                return -6;
            }

            // 6. Attention post-norm + residual + FFN
            for (int r = 0; r < plan.n_ranks; ++r) {
                auto & rs = ranks[r];
                const auto & sl = plan.rank[r];
                auto & dl = rs.layers[(size_t)il];

                G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -7);
                stamp(r, lb + 4); // end AR1
                if (fuse_ar) {
                    fused_ar_post_norm(r, dl.attn_post_norm, nullptr, dl.ffn_norm, rs.d_q8_act, nullptr);
                } else if (use_fast_gemv) {
                    const bool l_ff_gu_fp8 = ff_gu_use_fp8(il);
                    launch_post_norm_add_pre_norm_q8_1(
                        rs.stream, rs.d_x, rs.d_proj, dl.attn_post_norm, nullptr,
                        dl.ffn_norm, use_f16x ? nullptr : rs.d_q8_act, nullptr, n_tokens, cfg.n_embd, cfg.rms_eps,
                        (use_f16x && !l_ff_gu_fp8) ? rs.d_x_f16 : nullptr,
                        l_ff_gu_fp8 ? (uint8_t *)rs.d_x_f16 : nullptr,
                        l_ff_gu_fp8 ? rs.d_x_fp8_sc : nullptr,
                        use_f16_tiled_embd && !l_ff_gu_fp8,
                        use_q32_i8);
                } else {
                    launch_rms_norm(rs.stream, rs.d_proj, dl.attn_post_norm, rs.d_proj, n_tokens, cfg.n_embd, cfg.rms_eps);
                    launch_add_scale(rs.stream, rs.d_x, rs.d_proj, nullptr, rs.d_x, (int64_t)n_tokens * cfg.n_embd);
                    launch_rms_norm(rs.stream, rs.d_x, dl.ffn_norm, rs.d_norm, n_tokens, cfg.n_embd, cfg.rms_eps);
                }
                stamp(r, lb + 5); // end FFN pre-norm

                // Fused gate + up + GeGLU + Q8_1 on decode (writes Q8_1 into non-aliasing d_ff_gate buffer!)
                block_q8_1 * ff_q8_out = (block_q8_1 *)rs.d_ff_gate;
                if (use_fast_gemv && n_tokens <= 4 && dl.ffn_gate.type == dl.ffn_up.type &&
                    launch_gemv_gate_up_geglu_q8_1_fast(
                        rs.stream, dl.ffn_gate.type, dl.ffn_gate.ptr, dl.ffn_up.ptr,
                        rs.d_q8_act, ff_q8_out, n_tokens, sl.ff_count, cfg.n_embd)) {
                    linear_dispatch(rs.stream, true, dl.ffn_down, rs.d_ff_gate, ff_q8_out, rs.d_proj, n_tokens);
                } else if (use_q32_i8) {
                    ffn_q32_i8(rs.stream, dl, rs.d_q8_act, rs.d_ff_gate, rs.d_ff_gate, rs.d_ff_up,
                               rs.d_proj, n_tokens, sl.ff_count);
                } else if (use_f16x && !ff_gu_use_fp8(il) && !ff_dn_use_fp8(il)) {
                    ffn_f16x(rs.stream, dl, rs.d_x_f16, rs.d_ff_gate, rs.d_ff_gate, rs.d_ff_up,
                             rs.d_x_f16, rs.d_proj, n_tokens, sl.ff_count);
                } else {
                    const bool l_ff_gu_fp8 = ff_gu_use_fp8(il);
                    const bool l_ff_dn_fp8 = ff_dn_use_fp8(il);
                    const uint16_t * x_f16_ptr = (use_f16x && !l_ff_gu_fp8) ? rs.d_x_f16 : nullptr;
                    const uint8_t *  x_fp8_ptr = l_ff_gu_fp8 ? (const uint8_t *)rs.d_x_f16 : nullptr;
                    const float *    x_sc_ptr  = l_ff_gu_fp8 ? rs.d_x_fp8_sc : nullptr;
                    linear_dispatch(rs.stream, use_fast_gemv, dl.ffn_gate, rs.d_norm, rs.d_q8_act, rs.d_ff_gate, n_tokens, x_f16_ptr, x_fp8_ptr, x_sc_ptr);
                    if (dl.ffn_up.fit.bits) fit_linear(rs.stream,dl.ffn_up,nullptr,rs.d_ff_up,n_tokens);
                    else linear_dispatch(rs.stream, use_fast_gemv, dl.ffn_up,   rs.d_norm, rs.d_q8_act, rs.d_ff_up,   n_tokens, x_f16_ptr, x_fp8_ptr, x_sc_ptr);

                    if (l_ff_dn_fp8) {
                        launch_geglu_fp8(rs.stream, rs.d_ff_gate, rs.d_ff_up, (uint8_t *)rs.d_x_f16, rs.d_x_fp8_sc, n_tokens, sl.ff_count);
                        linear_dispatch(rs.stream, true, dl.ffn_down, rs.d_ff_gate, nullptr, rs.d_proj, n_tokens, nullptr, (const uint8_t *)rs.d_x_f16, rs.d_x_fp8_sc);
                    } else if (use_f16x) {
                        launch_geglu_f16(rs.stream, rs.d_ff_gate, rs.d_ff_up, rs.d_x_f16, (int64_t)n_tokens * sl.ff_count);
                        linear_dispatch(rs.stream, true, dl.ffn_down, rs.d_ff_gate, nullptr, rs.d_proj, n_tokens, rs.d_x_f16);
                    } else if (use_fast_gemv) {
                        launch_geglu_q8_1(rs.stream, rs.d_ff_gate, rs.d_ff_up, rs.d_q8_act, n_tokens, sl.ff_count);
                        linear_dispatch(rs.stream, true, dl.ffn_down, rs.d_ff_gate, rs.d_q8_act, rs.d_proj, n_tokens);
                    } else {
                        launch_geglu(rs.stream, rs.d_ff_gate, rs.d_ff_up, rs.d_ff_gate, (int64_t)n_tokens * sl.ff_count);
                        linear_dispatch(rs.stream,false,dl.ffn_down,rs.d_ff_gate,nullptr,rs.d_proj,n_tokens);
                    }
                }
                stamp(r, lb + 6); // end FFN
            }

            if (fuse_ar) {
                if (graph_mode) fuse_off = graph_ar_offset++;
                else fuse_tok = ar_ring.next_token_and_slot(fuse_slot);
            } else if (!do_allreduce(proj_ptrs, (int64_t)n_tokens * cfg.n_embd, graph_mode)) {
                return -8;
            }

            for (int r = 0; r < plan.n_ranks; ++r) {
                auto & rs = ranks[r];
                auto & dl = rs.layers[(size_t)il];
                G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -9);
                stamp(r, lb + 7); // end AR2
                if (fuse_ar) {
                    const bool has_next = (il + 1 < cfg.n_layer);
                    fused_ar_post_norm(r, dl.ffn_post_norm, dl.out_scale,
                                       has_next ? rs.layers[(size_t)(il + 1)].attn_norm : rs.output_norm,
                                       has_next ? rs.d_q8_act : nullptr,
                                       has_next ? nullptr : rs.d_h_nextn);
                } else if (use_fast_gemv) {
                    const bool has_next = (il + 1 < cfg.n_layer);
                    const bool next_qkv_fp8 = has_next && qkv_use_fp8(il + 1);
                    launch_post_norm_add_pre_norm_q8_1(
                        rs.stream, rs.d_x, rs.d_proj, dl.ffn_post_norm, dl.out_scale,
                        has_next ? rs.layers[(size_t)(il + 1)].attn_norm : rs.output_norm,
                        (has_next && !use_f16x) ? rs.d_q8_act : nullptr,
                        has_next ? nullptr : rs.d_h_nextn,
                        n_tokens, cfg.n_embd, cfg.rms_eps,
                        (has_next && use_f16x && !next_qkv_fp8) ? rs.d_x_f16 : nullptr,
                        next_qkv_fp8 ? (uint8_t *)rs.d_x_f16 : nullptr,
                        next_qkv_fp8 ? rs.d_x_fp8_sc : nullptr,
                        has_next && use_f16_tiled_embd && !next_qkv_fp8,
                        has_next && use_q32_i8);
                } else {
                    launch_rms_norm(rs.stream, rs.d_proj, dl.ffn_post_norm, rs.d_proj, n_tokens, cfg.n_embd, cfg.rms_eps);
                    launch_add_scale(rs.stream, rs.d_x, rs.d_proj, dl.out_scale, rs.d_x, (int64_t)n_tokens * cfg.n_embd);
                }
                stamp(r, lb + 8); // end layer
            }
        }

        for (int r = 0; r < plan.n_ranks; ++r) {
            auto & rs = ranks[r];
            const auto & sl = plan.rank[r];
            G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -10);
            stamp(r, lm_base + 0);
            if (!use_fast_gemv) {
                launch_rms_norm(rs.stream, rs.d_x, rs.output_norm, rs.d_h_nextn, n_tokens, cfg.n_embd, cfg.rms_eps);
            }

            if (out_logits && n_out_logits > 0 && n_out_logits <= rs.logits_cap_rows) {
                const float * h_out = rs.d_h_nextn + (size_t)out_row_off * cfg.n_embd;
                if (use_f16x && n_out_logits > 4) {
                    launch_fp32_to_f16(rs.stream, h_out, rs.d_x_f16, (int64_t)n_out_logits * cfg.n_embd);
                    linear_dispatch(rs.stream, true, rs.output, h_out, nullptr, rs.d_logits, n_out_logits, rs.d_x_f16);
                } else if (use_fast_gemv) {
                    launch_quantize_q8_1(rs.stream, h_out, rs.d_q8_act, n_out_logits, cfg.n_embd);
                    linear_dispatch(rs.stream, true, rs.output, h_out, rs.d_q8_act, rs.d_logits, n_out_logits);
                } else {
                    linear_dispatch(rs.stream,false,rs.output,h_out,nullptr,rs.d_logits,n_out_logits);
                }
                if (cfg.final_logit_softcap > 0.0f) {
                    launch_softcap(rs.stream, rs.d_logits, (int64_t)n_out_logits * sl.vocab_count, cfg.final_logit_softcap);
                }
                if (rs.h_logits_pinned) {
                    G4_HIP_CHECK_RET(rdna4::runtime::copy_pinned(
                        rs.h_logits_pinned, rs.d_logits,
                        (size_t)n_out_logits * (size_t)sl.vocab_count * sizeof(float),
                        hipMemcpyDeviceToHost, rs.stream), err, -12);
                }
            }
            stamp(r, lm_base + 1);
        }
        return 0;
    };

    if (can_use_graph) {
        const int32_t eff_len = batch_max_pos + 1;
        const int32_t swa_len = std::min(eff_len, cfg.n_swa_win);
        int32_t swa_splits = 1;
        if (swa_len >= 512)      swa_splits = 16;
        else if (swa_len >= 128) swa_splits = 8;
        else if (swa_len >= 32)  swa_splits = 4;
        int32_t glb_splits = 1;
        if (eff_len > 16384)     glb_splits = 64;
        else if (eff_len > 4096) glb_splits = 32;
        else if (eff_len > 1024) glb_splits = 16;
        else if (eff_len > 128)  glb_splits = 8;

        // Verify graphs ignore the forced decode splits (their attention splits are the stable per-row limit),
        // so they are keyed by shape only: at most one graph per verify width / logits layout.
        const uint64_t gkey =
            ((uint64_t)(verify ? 1u : 0u) << 40) |
            ((uint64_t)(uint32_t)n_tokens << 24) |
            ((uint64_t)(uint32_t)n_out_logits << 16) |
            ((uint64_t)(out_logits != nullptr ? 1u : 0u) << 15) |
            (verify ? 0ull : (((uint64_t)(uint32_t)swa_splits << 8) | (uint64_t)(uint32_t)glb_splits));

        auto it = decode_graphs.find(gkey);
        if (it == decode_graphs.end()) {
            bool cap_ok = true;
            for (int r = 0; r < plan.n_ranks; ++r) {
                if (hipSetDevice(ranks[r].dev_id) != hipSuccess ||
                    hipStreamBeginCapture(ranks[r].stream, hipStreamCaptureModeThreadLocal) != hipSuccess) {
                    cap_ok = false;
                }
            }
            if (cap_ok && enqueue_body(true, swa_splits, glb_splits) == 0) {
                DecodeGraphEntry entry{};
                for (int r = 0; r < plan.n_ranks; ++r) {
                    hipGraph_t gr = nullptr;
                    if (hipSetDevice(ranks[r].dev_id) != hipSuccess ||
                        hipStreamEndCapture(ranks[r].stream, &gr) != hipSuccess || !gr ||
                        hipGraphInstantiate(&entry.exec[r], gr, nullptr, nullptr, 0) != hipSuccess) {
                        cap_ok = false;
                    }
                    if (gr) (void)hipGraphDestroy(gr);
                }
                if (cap_ok) {
                    it = decode_graphs.emplace(gkey, entry).first;
                } else {
                    for (int r = 0; r < plan.n_ranks; ++r) {
                        if (entry.exec[r]) {
                            (void)hipSetDevice(ranks[r].dev_id);
                            (void)hipGraphExecDestroy(entry.exec[r]);
                        }
                    }
                }
            } else {
                for (int r = 0; r < plan.n_ranks; ++r) {
                    hipGraph_t gr = nullptr;
                    (void)hipSetDevice(ranks[r].dev_id);
                    (void)hipStreamEndCapture(ranks[r].stream, &gr);
                    if (gr) (void)hipGraphDestroy(gr);
                }
            }
        }

        if (it != decode_graphs.end()) {
            for (int32_t i = 0; i < n_tokens; ++i) {
                h_step_args->tokens[i]    = tokens[i];
                h_step_args->positions[i] = positions[i];
            }
            h_step_args->kv_max_pos = batch_max_pos;
            const int ar_calls = 1 + 2 * cfg.n_layer;
            h_step_args->ar_token_base = ar_ring.token_seq;
            ar_ring.token_seq += ar_calls;
            if (ar_ring.token_seq > 1000000000) ar_ring.token_seq = 1;
            std::atomic_thread_fence(std::memory_order_release);

            for (int r = 0; r < plan.n_ranks; ++r) {
                G4_HIP_CHECK_RET(hipSetDevice(ranks[r].dev_id), err, -13);
                G4_HIP_CHECK_RET(hipGraphLaunch(it->second.exec[r], ranks[r].stream), err, -13);
            }
        } else {
            const int rc = enqueue_body(false, 0, 0);
            if (rc != 0) return rc;
        }
    } else {
        const int rc = enqueue_body(false, 0, 0);
        if (rc != 0) return rc;
    }

    for (int r = 0; r < plan.n_ranks; ++r) {
        (void)hipSetDevice(ranks[r].dev_id);
        ranks[r].done.arm(ranks[r].stream);
    }

    if (out_logits && n_out_logits > 0) {
        const int32_t cap = ranks[0].logits_cap_rows;
        if (n_out_logits <= cap) {
            for (int r = 0; r < plan.n_ranks; ++r) {
                auto & rs = ranks[r];
                const auto & sl = plan.rank[r];
                G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -11);
                G4_HIP_CHECK_RET(rs.done.wait(rs.stream), err, -11);
                for (int32_t m = 0; m < n_out_logits; ++m) {
                    if (rs.h_logits_pinned) {
                        std::memcpy(
                            out_logits + (size_t)m * cfg.n_vocab + sl.vocab_start,
                            rs.h_logits_pinned + (size_t)m * sl.vocab_count,
                            (size_t)sl.vocab_count * sizeof(float));
                    } else {
                        G4_HIP_CHECK_RET(hipMemcpy(
                            out_logits + (size_t)m * cfg.n_vocab + sl.vocab_start,
                            rs.d_logits + (size_t)m * sl.vocab_count,
                            (size_t)sl.vocab_count * sizeof(float),
                            hipMemcpyDeviceToHost), err, -12);
                    }
                }
            }
        } else {
            // Tiled LM-head output when n_out_logits > logits_cap_rows (e.g. llama-perplexity)
            for (int32_t roff = 0; roff < n_out_logits; roff += cap) {
                const int32_t chunk = std::min(cap, n_out_logits - roff);
                for (int r = 0; r < plan.n_ranks; ++r) {
                    auto & rs = ranks[r];
                    const auto & sl = plan.rank[r];
                    G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -10);
                    const float * h_out = rs.d_h_nextn + (size_t)(out_row_off + roff) * cfg.n_embd;
                    if (use_f16x && chunk > 4) {
                        launch_fp32_to_f16(rs.stream, h_out, rs.d_x_f16, (int64_t)chunk * cfg.n_embd);
                        linear_dispatch(rs.stream, true, rs.output, h_out, nullptr, rs.d_logits, chunk, rs.d_x_f16);
                    } else if (use_fast_gemv) {
                        launch_quantize_q8_1(rs.stream, h_out, rs.d_q8_act, chunk, cfg.n_embd);
                        linear_dispatch(rs.stream, true, rs.output, h_out, rs.d_q8_act, rs.d_logits, chunk);
                    } else {
                        linear_dispatch(rs.stream,false,rs.output,h_out,nullptr,rs.d_logits,chunk);
                    }
                    if (cfg.final_logit_softcap > 0.0f) {
                        launch_softcap(rs.stream, rs.d_logits, (int64_t)chunk * sl.vocab_count, cfg.final_logit_softcap);
                    }
                    if (rs.h_logits_pinned) {
                        G4_HIP_CHECK_RET(rdna4::runtime::copy_pinned(
                            rs.h_logits_pinned, rs.d_logits,
                            (size_t)chunk * (size_t)sl.vocab_count * sizeof(float),
                            hipMemcpyDeviceToHost, rs.stream), err, -12);
                    }
                }
                for (int r = 0; r < plan.n_ranks; ++r) {
                    auto & rs = ranks[r];
                    const auto & sl = plan.rank[r];
                    G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -11);
                    G4_HIP_CHECK_RET(hipStreamSynchronize(rs.stream), err, -11);
                    for (int32_t m = 0; m < chunk; ++m) {
                        if (rs.h_logits_pinned) {
                            std::memcpy(
                                out_logits + (size_t)(roff + m) * cfg.n_vocab + sl.vocab_start,
                                rs.h_logits_pinned + (size_t)m * sl.vocab_count,
                                (size_t)sl.vocab_count * sizeof(float));
                        } else {
                            G4_HIP_CHECK_RET(hipMemcpy(
                                out_logits + (size_t)(roff + m) * cfg.n_vocab + sl.vocab_start,
                                rs.d_logits + (size_t)m * sl.vocab_count,
                                (size_t)sl.vocab_count * sizeof(float),
                                hipMemcpyDeviceToHost), err, -12);
                        }
                    }
                }
            }
        }
    } else {
        for (int r = 0; r < plan.n_ranks; ++r) {
            G4_HIP_CHECK_RET(hipSetDevice(ranks[r].dev_id), err, -11);
            G4_HIP_CHECK_RET(ranks[r].done.wait(ranks[r].stream), err, -11);
        }
    }

    if (plan.n_ranks == 2) {
        int bad_rank = 0, bad_tok = 0;
        if (ar_ring.had_timeout(bad_rank, bad_tok)) {
            std::fprintf(stderr, "[g4] FATAL: TP2 AllReduce spin timeout on rank %d (token=%d)\n", bad_rank, bad_tok);
            return -99;
        }
    }

    const bool print_prof = (do_prof && n_tokens <= 4 && (++prof_calls == 10)) ||
                            (do_prof && n_tokens > 4 && (++prof_pp_calls == 1));
    if (print_prof) {
        const size_t n_st = (size_t)(cfg.n_layer * 10 + 16);
        std::vector<uint64_t> st(n_st);
        for (int r = 0; r < plan.n_ranks; ++r) {
            auto & rs = ranks[r];
            (void)hipSetDevice(rs.dev_id);
            (void)hipMemcpy(st.data(), rs.d_prof_stamps, n_st * sizeof(uint64_t), hipMemcpyDeviceToHost);
            const double to_ms = 1.0 / (double)rs.wall_clock_khz;
            double t_qkv = 0, t_attn_swa = 0, t_attn_glb = 0, t_wo = 0, t_ar1 = 0, t_p1 = 0, t_ffn = 0, t_ar2 = 0, t_p2 = 0;
            for (int il = 0; il < cfg.n_layer; ++il) {
                const int b = 2 + il * 10;
                t_qkv  += (double)(st[b+1] - st[b+0]) * to_ms;
                if (cfg.layers[(size_t)il].is_swa) t_attn_swa += (double)(st[b+2] - st[b+1]) * to_ms;
                else                               t_attn_glb += (double)(st[b+2] - st[b+1]) * to_ms;
                t_wo   += (double)(st[b+3] - st[b+2]) * to_ms;
                t_ar1  += (double)(st[b+4] - st[b+3]) * to_ms;
                t_p1   += (double)(st[b+5] - st[b+4]) * to_ms;
                t_ffn  += (double)(st[b+6] - st[b+5]) * to_ms;
                t_ar2  += (double)(st[b+7] - st[b+6]) * to_ms;
                t_p2   += (double)(st[b+8] - st[b+7]) * to_ms;
            }
            const double t_lm  = (double)(st[lm_base + 1] - st[lm_base + 0]) * to_ms;
            const double t_tot = (double)(st[lm_base + 1] - st[0]) * to_ms;
            std::fprintf(stderr,
                "[G4_PROF M=%d rank%d(dev%d)] total=%.2fms | QKV=%.2f SWA=%.2f GLB=%.2f WO=%.2f AR1=%.2f P1=%.2f FFN=%.2f AR2=%.2f P2=%.2f LM=%.2f\n",
                n_tokens, r, rs.dev_id, t_tot, t_qkv, t_attn_swa, t_attn_glb, t_wo, t_ar1, t_p1, t_ffn, t_ar2, t_p2, t_lm);
        }
    }

    last_n_tokens = n_tokens;
    kv_max_pos    = batch_max_pos;
    nextn_h_row   = -1;
    return 0;
}

int EngineImpl::draft_forward(
    int32_t /*slot*/,
    const int32_t * tokens,
    const int32_t * positions,
    int32_t n_tokens,
    int32_t draft_step,
    float * out_logits,
    int32_t topk,
    int32_t * out_ids,
    float * out_vals) {
    if (!has_draft) return -100;
    if (n_tokens <= 0 || n_tokens > 4) return -101;
    if (topk < 0 || topk > kDraftTopkMax || (topk > 0 && (!out_ids || !out_vals))) return -112;
    if (last_n_tokens <= 0) return -102;

    std::string err;
    const float emb_scale = std::sqrt((float)draft_cfg.n_embd_backbone);
    const bool use_fast   = (params.fast_kernels != 0);

    auto do_allreduce = [&](float * ptrs[2], int64_t n_elems) -> bool {
        if (plan.n_ranks < 2) return true;
        int slot_idx = 0;
        const int tok = ar_ring.next_token_and_slot(slot_idx);
        for (int r = 0; r < 2; ++r) {
            G4_HIP_CHECK(hipSetDevice(ranks[r].dev_id), err);
            if (use_fast) {
                launch_tp2_allreduce_fast(ranks[r].stream, ar_ring, r, slot_idx, tok, ptrs[r], n_elems);
            } else {
                launch_tp2_allreduce_f32(ranks[r].stream, ar_ring, r, slot_idx, tok, ptrs[r], n_elems);
            }
        }
        return true;
    };

    // 1. Lookup target embeddings for draft tokens (vocab-sharded -> 1 AllReduce into d_x)
    float * x_ptrs[2] = {ranks[0].d_x, ranks[1].d_x};
    for (int r = 0; r < plan.n_ranks; ++r) {
        auto & rs = ranks[r];
        const auto & sl = plan.rank[r];
        G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -103);
        if (rs.draft.h_io) {
            // pinned staging: one true-async DMA instead of two staged pageable copies
            for (int32_t i = 0; i < n_tokens; ++i) {
                rs.draft.h_io[i]     = tokens[i];
                rs.draft.h_io[4 + i] = positions[i];
            }
            G4_HIP_CHECK_RET(rdna4::runtime::copy_pinned(rs.d_tokens, rs.draft.h_io, (size_t)n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream), err, -103);
            G4_HIP_CHECK_RET(rdna4::runtime::copy_pinned(rs.d_positions, rs.draft.h_io + 4, (size_t)n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream), err, -103);
        } else {
            G4_HIP_CHECK_RET(hipMemcpyAsync(rs.d_tokens, tokens, (size_t)n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream), err, -103);
            G4_HIP_CHECK_RET(hipMemcpyAsync(rs.d_positions, positions, (size_t)n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream), err, -103);
        }
        launch_embed_lookup(rs.stream, rs.tok_embd.type, rs.tok_embd.ptr,
                            sl.vocab_start, sl.vocab_count, draft_cfg.n_embd_backbone,
                            rs.d_tokens, n_tokens, emb_scale, rs.d_x);
    }
    if (!do_allreduce(x_ptrs, (int64_t)n_tokens * draft_cfg.n_embd_backbone)) return -104;

    // 2. Concat [target_embd(tok), h_in] -> nextn.pre_projection -> draft.d_x
    //    On draft_step == 0, h_in comes from target's last token `d_h_nextn[last_n_tokens - n_tokens ..]`;
    //    On draft_step > 0, h_in comes from previous draft step's `draft.d_h_cur`!
    for (int r = 0; r < plan.n_ranks; ++r) {
        auto & rs = ranks[r];
        auto & ds = rs.draft;
        G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -105);
        const int32_t h_idx = (nextn_h_row >= 0 && nextn_h_row < last_n_tokens)
            ? nextn_h_row : std::max(0, last_n_tokens - n_tokens);
        const float * h_src = (draft_step == 0)
            ? (rs.d_h_nextn + (size_t)h_idx * draft_cfg.n_embd_backbone)
            : ds.d_h_cur;
        launch_concat_lastdim(rs.stream, rs.d_x, h_src, ds.d_xh, n_tokens, draft_cfg.n_embd_backbone);
        if (use_fast) {
            launch_quantize_q8_1(rs.stream, ds.d_xh, ds.d_q8, n_tokens, 2 * draft_cfg.n_embd_backbone);
        }
        linear_dispatch(rs.stream, use_fast, ds.pre_proj, ds.d_xh, ds.d_q8, ds.d_x, n_tokens);
    }

    // 3. 4 draft transformer layers sharing target layers 58 (SWA) and 59 (Global) KV caches directly!
    for (int32_t il = 0; il < draft_cfg.n_layer; ++il) {
        const auto & ls = draft_cfg.layers[(size_t)il];
        const int32_t kv_src_layer = ls.kv_source;
        const bool single_v = (params.kv_mode == G4_KV_SINGLE_V && !ls.is_swa && cfg.layers[(size_t)kv_src_layer].k_eq_v);

        float * proj_ptrs[2] = {ranks[0].draft.d_proj, ranks[1].draft.d_proj};

        for (int r = 0; r < plan.n_ranks; ++r) {
            auto & rs = ranks[r];
            auto & ds = rs.draft;
            auto & dl = ds.layers[(size_t)il];
            auto & dl_kv = rs.layers[(size_t)kv_src_layer];
            const auto & sl = plan.rank[r];
            const int32_t kv_heads = ls.is_swa ? sl.swa_kv_count : sl.glb_kv_count;
            const int32_t q_heads  = dl.q_heads_local;
            const int32_t q_dim    = q_heads * ls.head_dim;

            G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -106);

            if (use_fast) {
                if (il == 0) {
                    launch_rms_norm_q8_1(rs.stream, ds.d_x, dl.attn_norm, ds.d_q8, ds.d_norm, n_tokens, draft_cfg.n_embd, draft_cfg.rms_eps);
                }
            } else {
                launch_rms_norm(rs.stream, ds.d_x, dl.attn_norm, ds.d_norm, n_tokens, draft_cfg.n_embd, draft_cfg.rms_eps);
            }

            linear_dispatch(rs.stream, use_fast, dl.wq, ds.d_norm, ds.d_q8, ds.d_q, n_tokens);
            if (use_fast && (ls.head_dim == 256 || ls.head_dim == 512)) {
                launch_qnorm_rope_neox_fast(rs.stream, ds.d_q, dl.attn_q_norm, dl.rope_freqs,
                                            rs.d_positions, n_tokens, q_heads, ls.head_dim, draft_cfg.rms_eps, ls.rope_freq_base);
            } else {
                launch_rms_norm(rs.stream, ds.d_q, dl.attn_q_norm, ds.d_q, n_tokens * q_heads, ls.head_dim, draft_cfg.rms_eps);
                launch_rope_neox(rs.stream, ds.d_q, ds.d_q, rs.d_positions, dl.rope_freqs,
                                 n_tokens, q_heads, ls.head_dim, ls.rope_freq_base);
            }

            if (use_fast) {
                const bool wrote_q8 = launch_flash_decode_q8_fast(
                    rs.stream, ds.d_q, dl_kv.k_qs, dl_kv.k_d, dl_kv.v_qs, dl_kv.v_d,
                    dl_kv.attn_k_norm, dl_kv.rope_freqs, rs.d_positions,
                    rs.d_fd_partial, ds.d_attn,
                    n_tokens, q_heads, kv_heads, ls.head_dim,
                    dl_kv.kv_capacity, ls.is_swa ? draft_cfg.n_swa_win : 0,
                    kv_max_pos, ls.rope_freq_base, single_v, rs.fd_max_splits,
                    nullptr, 0, ds.d_q8);
                if (!wrote_q8) {
                    launch_quantize_q8_1(rs.stream, ds.d_attn, ds.d_q8, n_tokens, q_dim);
                }
            } else {
                launch_attention_q8_ref(
                    rs.stream, ds.d_q, dl_kv.k_qs, dl_kv.k_d, dl_kv.v_qs, dl_kv.v_d,
                    dl_kv.attn_k_norm, dl_kv.rope_freqs, rs.d_positions, ds.d_attn,
                    n_tokens, q_heads, kv_heads, ls.head_dim,
                    dl_kv.kv_capacity, ls.is_swa ? draft_cfg.n_swa_win : 0,
                    kv_max_pos, ls.rope_freq_base, single_v);
            }

            linear_dispatch(rs.stream, use_fast, dl.wo, ds.d_attn, ds.d_q8, ds.d_proj, n_tokens);
        }

        const bool fuse_dft_ar = use_fast && plan.n_ranks == 2 && tp2_ar_post_norm_supported(n_tokens, draft_cfg.n_embd);
        int dft_slot = 0, dft_tok = 0;
        if (fuse_dft_ar) {
            dft_tok = ar_ring.next_token_and_slot(dft_slot);
        } else if (!do_allreduce(proj_ptrs, (int64_t)n_tokens * draft_cfg.n_embd)) {
            return -107;
        }

        // Post-attn norm + residual + replicated small draft FFN + out_scale + next pre-norm
        for (int r = 0; r < plan.n_ranks; ++r) {
            auto & rs = ranks[r];
            auto & ds = rs.draft;
            auto & dl = ds.layers[(size_t)il];

            G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -108);
            if (fuse_dft_ar) {
                launch_tp2_ar_post_norm_q8_1(
                    rs.stream, ar_ring, r, dft_slot, dft_tok,
                    ds.d_x, ds.d_proj, dl.attn_post_norm, nullptr,
                    dl.ffn_norm, ds.d_q8, nullptr, n_tokens, draft_cfg.n_embd, draft_cfg.rms_eps);
            } else if (use_fast) {
                launch_post_norm_add_pre_norm_q8_1(
                    rs.stream, ds.d_x, ds.d_proj, dl.attn_post_norm, nullptr,
                    dl.ffn_norm, ds.d_q8, nullptr, n_tokens, draft_cfg.n_embd, draft_cfg.rms_eps);
            } else {
                launch_rms_norm(rs.stream, ds.d_proj, dl.attn_post_norm, ds.d_proj, n_tokens, draft_cfg.n_embd, draft_cfg.rms_eps);
                launch_add_scale(rs.stream, ds.d_x, ds.d_proj, nullptr, ds.d_x, (int64_t)n_tokens * draft_cfg.n_embd);
                launch_rms_norm(rs.stream, ds.d_x, dl.ffn_norm, ds.d_norm, n_tokens, draft_cfg.n_embd, draft_cfg.rms_eps);
            }

            block_q8_1 * dft_ff_q8 = (block_q8_1 *)ds.d_ff_gate;
            if (use_fast && dl.ffn_gate.type == dl.ffn_up.type &&
                launch_gemv_gate_up_geglu_q8_1_fast(
                    rs.stream, dl.ffn_gate.type, dl.ffn_gate.ptr, dl.ffn_up.ptr,
                    ds.d_q8, dft_ff_q8, n_tokens, ls.d_ff, draft_cfg.n_embd)) {
                linear_dispatch(rs.stream, true, dl.ffn_down, ds.d_ff_gate, dft_ff_q8, ds.d_proj, n_tokens);
            } else {
                linear_dispatch(rs.stream, use_fast, dl.ffn_gate, ds.d_norm, ds.d_q8, ds.d_ff_gate, n_tokens);
                linear_dispatch(rs.stream, use_fast, dl.ffn_up,   ds.d_norm, ds.d_q8, ds.d_ff_up,   n_tokens);

                if (use_fast) {
                    launch_geglu_q8_1(rs.stream, ds.d_ff_gate, ds.d_ff_up, ds.d_q8, n_tokens, ls.d_ff);
                    linear_dispatch(rs.stream, true, dl.ffn_down, ds.d_ff_gate, ds.d_q8, ds.d_proj, n_tokens);
                } else {
                    launch_geglu(rs.stream, ds.d_ff_gate, ds.d_ff_up, ds.d_ff_gate, (int64_t)n_tokens * ls.d_ff);
                    launch_matmul_quant_ref(rs.stream, dl.ffn_down.type, dl.ffn_down.ptr, ds.d_ff_gate, ds.d_proj, n_tokens, draft_cfg.n_embd, ls.d_ff);
                }
            }

            if (use_fast) {
                const bool has_next = (il + 1 < draft_cfg.n_layer);
                launch_post_norm_add_pre_norm_q8_1(
                    rs.stream, ds.d_x, ds.d_proj, dl.ffn_post_norm, dl.out_scale,
                    has_next ? ds.layers[(size_t)(il + 1)].attn_norm : ds.output_norm,
                    ds.d_q8, nullptr, n_tokens, draft_cfg.n_embd, draft_cfg.rms_eps);
            } else {
                launch_rms_norm(rs.stream, ds.d_proj, dl.ffn_post_norm, ds.d_proj, n_tokens, draft_cfg.n_embd, draft_cfg.rms_eps);
                launch_add_scale(rs.stream, ds.d_x, ds.d_proj, dl.out_scale, ds.d_x, (int64_t)n_tokens * draft_cfg.n_embd);
            }
        }
    }

    // 4. Draft output_norm (already fused into last layer's post_norm in fast mode!) -> vocab-sharded logits + post_proj
    for (int r = 0; r < plan.n_ranks; ++r) {
        auto & rs = ranks[r];
        auto & ds = rs.draft;
        G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -109);

        if (!use_fast) {
            launch_rms_norm(rs.stream, ds.d_x, ds.output_norm, ds.d_norm, n_tokens, draft_cfg.n_embd, draft_cfg.rms_eps);
        }

        linear_dispatch(rs.stream, use_fast, ds.post_proj, ds.d_norm, ds.d_q8, ds.d_h_cur, n_tokens);
        if (topk > 0) {
            const auto & sl = plan.rank[r];
            linear_dispatch(rs.stream, use_fast, ds.output, ds.d_norm, ds.d_q8, rs.d_logits, n_tokens);
            launch_topk_rows(rs.stream, rs.d_logits, n_tokens, sl.vocab_count, sl.vocab_count, topk, sl.vocab_start,
                             ds.d_topk_scr_val, ds.d_topk_scr_id, ds.d_topk_val, ds.d_topk_id);
            if (ds.h_topk_val && ds.h_topk_id) {
                G4_HIP_CHECK_RET(rdna4::runtime::copy_pinned(ds.h_topk_val, ds.d_topk_val, (size_t)n_tokens * topk * sizeof(float),
                                                hipMemcpyDeviceToHost, rs.stream), err, -111);
                G4_HIP_CHECK_RET(rdna4::runtime::copy_pinned(ds.h_topk_id, ds.d_topk_id, (size_t)n_tokens * topk * sizeof(int32_t),
                                                hipMemcpyDeviceToHost, rs.stream), err, -111);
            }
        } else if (out_logits) {
            linear_dispatch(rs.stream, use_fast, ds.output, ds.d_norm, ds.d_q8, rs.d_logits, n_tokens);
            if (rs.h_logits_pinned) {
                const auto & sl = plan.rank[r];
                G4_HIP_CHECK_RET(rdna4::runtime::copy_pinned(
                    rs.h_logits_pinned, rs.d_logits,
                    (size_t)n_tokens * (size_t)sl.vocab_count * sizeof(float),
                    hipMemcpyDeviceToHost, rs.stream), err, -111);
            }
        }
    }

    for (int r = 0; r < plan.n_ranks; ++r) {
        (void)hipSetDevice(ranks[r].dev_id);
        ranks[r].done.arm(ranks[r].stream);
    }

    if (topk > 0) {
        // merge the per-rank top-k lists (each sorted descending; ties -> lower id)
        for (int r = 0; r < plan.n_ranks; ++r) {
            auto & rs = ranks[r];
            G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -110);
            G4_HIP_CHECK_RET(rs.done.wait(rs.stream), err, -110);
            if (!rs.draft.h_topk_val || !rs.draft.h_topk_id) return -113;
        }
        for (int32_t m = 0; m < n_tokens; ++m) {
            const float *   va = ranks[0].draft.h_topk_val + (size_t)m * topk;
            const int32_t * ia = ranks[0].draft.h_topk_id  + (size_t)m * topk;
            const float *   vb = (plan.n_ranks > 1) ? ranks[1].draft.h_topk_val + (size_t)m * topk : nullptr;
            const int32_t * ib = (plan.n_ranks > 1) ? ranks[1].draft.h_topk_id  + (size_t)m * topk : nullptr;
            int a = 0, b = 0;
            for (int32_t j = 0; j < topk; ++j) {
                bool take_a = true;
                if (vb && b < topk) {
                    take_a = (a < topk) && (va[a] > vb[b] || (va[a] == vb[b] && ia[a] < ib[b]));
                }
                if (take_a) { out_vals[(size_t)m * topk + j] = va[a]; out_ids[(size_t)m * topk + j] = ia[a]; ++a; }
                else        { out_vals[(size_t)m * topk + j] = vb[b]; out_ids[(size_t)m * topk + j] = ib[b]; ++b; }
            }
        }
    } else if (out_logits) {
        for (int r = 0; r < plan.n_ranks; ++r) {
            auto & rs = ranks[r];
            const auto & sl = plan.rank[r];
            G4_HIP_CHECK_RET(hipSetDevice(rs.dev_id), err, -110);
            G4_HIP_CHECK_RET(rs.done.wait(rs.stream), err, -110);
            for (int32_t m = 0; m < n_tokens; ++m) {
                if (rs.h_logits_pinned) {
                    std::memcpy(
                        out_logits + (size_t)m * draft_cfg.n_vocab + sl.vocab_start,
                        rs.h_logits_pinned + (size_t)m * sl.vocab_count,
                        (size_t)sl.vocab_count * sizeof(float));
                } else {
                    G4_HIP_CHECK_RET(hipMemcpy(
                        out_logits + (size_t)m * draft_cfg.n_vocab + sl.vocab_start,
                        rs.d_logits + (size_t)m * sl.vocab_count,
                        (size_t)sl.vocab_count * sizeof(float),
                        hipMemcpyDeviceToHost), err, -111);
                }
            }
        }
    } else {
        for (int r = 0; r < plan.n_ranks; ++r) {
            G4_HIP_CHECK_RET(hipSetDevice(ranks[r].dev_id), err, -110);
            G4_HIP_CHECK_RET(ranks[r].done.wait(ranks[r].stream), err, -110);
        }
    }

    if (plan.n_ranks == 2) {
        int bad_rank = 0, bad_tok = 0;
        if (ar_ring.had_timeout(bad_rank, bad_tok)) {
            std::fprintf(stderr, "[g4] FATAL: TP2 Draft AllReduce timeout on rank %d (token=%d)\n", bad_rank, bad_tok);
            return -99;
        }
    }
    return 0;
}

} // namespace g4
