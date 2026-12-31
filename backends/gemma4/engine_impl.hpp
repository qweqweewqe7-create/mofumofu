#pragma once

#include "gemma4_engine.h"
#include "gguf.hpp"
#include "hip_common.hpp"
#include "kernels_fast.hpp"
#include "model_config.hpp"

#include <rdna4/runtime/stream_done.hpp>
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rdna4 { struct AutotuneConfig; class AutotuneSession; }

namespace g4 {

// Host-pinned mapped per-step arguments for zero-relaunch HIP Graph decode replay
struct G4StepArgs {
    int32_t tokens[4];
    int32_t positions[4];
    int32_t kv_max_pos;
    int32_t ar_token_base;
    int32_t pad[6];
};

struct DecodeGraphEntry {
    hipGraphExec_t exec[2] = {nullptr, nullptr};
};

struct FitMeta {
    int bits=0, ri=1, ro=1;
    float unit=1, centre=0;
    const uint16_t *scales=nullptr;
    const uint8_t *si=nullptr, *so=nullptr;
    float *tmp=nullptr;
};

struct DevWeight {
    FitMeta fit{};
    void *fit_host = nullptr; // owns mapped FITQ embedding, if enabled
    void *   ptr  = nullptr;
    float *  d_fp8_ps = nullptr; // per-row FP8 E4M3 prescale [rows] (240 / row_max) for Q4_K/Q6_K
    // The rank's DevRankState::d_blocks_fp8 where --autotune moved this matrix's format to the FP8 block tiles
    // (launch_block_tiles_fp8) for the FP16 prefill; null: the FP16 tiles. Not owned.
    void *   blocks_fp8 = nullptr;
    GGMLType type = GGMLType::F32;
    int32_t  rows = 0; // N (ne[1])
    int32_t  cols = 0; // K (ne[0])
    size_t   nbytes = 0;

    void free_on(int dev) {
        if (fit_host) {
            (void)hipSetDevice(dev);
            (void)hipHostFree(fit_host);
            fit_host = ptr = nullptr;
        }
        if (ptr) {
            (void)hipSetDevice(dev);
            (void)hipFree(ptr);
            ptr = nullptr;
        }
        if (d_fp8_ps) {
            (void)hipSetDevice(dev);
            (void)hipFree(d_fp8_ps);
            d_fp8_ps = nullptr;
        }
        nbytes = 0;
    }
};

struct DevLayer {
    DevWeight wq, wk, wv, wo;
    DevWeight ffn_gate, ffn_up, ffn_down;

    float * attn_norm      = nullptr; // [n_embd]
    float * attn_q_norm    = nullptr; // [head_dim]
    float * attn_k_norm    = nullptr; // [head_dim]
    float * attn_post_norm = nullptr; // [n_embd]
    float * ffn_norm       = nullptr; // [n_embd]
    float * ffn_post_norm  = nullptr; // [n_embd]
    float * rope_freqs     = nullptr; // [head_dim/2] (global layers only)
    float * out_scale      = nullptr; // [1] (optional)

    // Head-Major SoA Q8_0 KV cache shard (16-byte aligned contiguous tokens per KV head!):
    //   v_qs: [n_kv_local, kv_capacity, head_dim]      (int8_t, 512B/tok D512, 256B/tok D256)
    //   v_d:  [n_kv_local, kv_capacity, head_dim / 32] (uint16_t FP16 scales)
    //   k_qs / k_d: nullptr in G4_KV_SINGLE_V on k_eq_v global layers
    int8_t *   k_qs = nullptr;
    uint16_t * k_d  = nullptr;
    int8_t *   v_qs = nullptr;
    uint16_t * v_d  = nullptr;
    int32_t kv_capacity = 0;
};

struct DevDraftLayer {
    DevWeight wq, wo;                 // Sharded to match target layers 58/59 KV head split!
    DevWeight ffn_gate, ffn_up, ffn_down; // Replicated tiny draft FFN

    float * attn_norm      = nullptr;
    float * attn_q_norm    = nullptr;
    float * attn_post_norm = nullptr;
    float * ffn_norm       = nullptr;
    float * ffn_post_norm  = nullptr;
    float * rope_freqs     = nullptr;
    float * out_scale      = nullptr;
    int32_t q_heads_local  = 0;
};

constexpr int32_t kDraftTopkMax = 64;

struct DevDraftState {
    bool      loaded = false;
    DevWeight pre_proj;   // [n_embd_draft, 2 * n_embd_backbone] (replicated)
    DevWeight post_proj;  // [n_embd_backbone, n_embd_draft] (replicated)
    DevWeight output;     // vocab-sharded [vocab_count, n_embd_draft]
    float *   output_norm = nullptr;
    std::vector<DevDraftLayer> layers;

    // Draft scratch (for M <= 4)
    float * d_xh      = nullptr; // [4, 2 * n_embd_backbone]
    float * d_x       = nullptr; // [4, n_embd_draft]
    float * d_norm    = nullptr; // [4, n_embd_draft]
    float * d_q       = nullptr; // [4, max_draft_q_dim]
    float * d_attn    = nullptr; // [4, max_draft_q_dim]
    float * d_proj    = nullptr; // [4, n_embd_draft]
    float * d_ff_gate = nullptr; // [4, max_draft_ff]
    float * d_ff_up   = nullptr; // [4, max_draft_ff]
    float * d_h_cur   = nullptr; // [4, n_embd_backbone] (recurrent h state across draft steps)
    block_q8_1 * d_q8 = nullptr; // [4, max(2*n_embd_backbone, max_draft_ff)/32]

    // GPU top-k of the vocab-sharded draft logits (only k (value, id) pairs cross PCIe)
    float *   d_topk_scr_val = nullptr; // [topk_scratch_elems(4, vocab_count, 64)]
    int32_t * d_topk_scr_id  = nullptr;
    float *   d_topk_val     = nullptr; // [4, 64]
    int32_t * d_topk_id      = nullptr; // [4, 64]
    float *   h_topk_val     = nullptr; // pinned [4, 64]
    int32_t * h_topk_id      = nullptr; // pinned [4, 64]
    int32_t * h_io           = nullptr; // pinned [8]: tokens[4], positions[4] staging for H2D
};

struct DevRankState {
    float *fit_tmp = nullptr;
    int         dev_id = 0;
    hipStream_t stream = nullptr;
    rdna4::runtime::StreamDone done; // of stream
    hipStream_t ar_stream = nullptr; // high-priority stream for overlapped prefill AllReduce
    static constexpr int kPipeMaxChunks = 4;
    hipEvent_t  ev_wo[kPipeMaxChunks]  = {};
    hipEvent_t  ev_ar1[kPipeMaxChunks] = {};
    hipEvent_t  ev_ffn[kPipeMaxChunks] = {};
    hipEvent_t  ev_ar2[kPipeMaxChunks] = {};

    DevWeight tok_embd;   // vocab-sharded [vocab_count, n_embd]
    DevWeight output;     // vocab-sharded [vocab_count, n_embd] (aliased to tok_embd if tied)
    bool      output_owned = false;
    float *   output_norm  = nullptr; // [n_embd]

    std::vector<DevLayer> layers;
    DevDraftState         draft;

    // Scratch buffers (allocated once for max_batch)
    int32_t *    d_tokens     = nullptr; // [max_batch]
    int32_t *    d_positions  = nullptr; // [max_batch]
    int32_t *    d_reach      = nullptr; // [max_batch] last position each row of an image batch sees
    float *      d_x          = nullptr; // [max_batch, n_embd]
    float *      d_norm       = nullptr; // [max_batch, n_embd]
    float *      d_q          = nullptr; // [max_batch, max_q_dim_local]
    float *      d_k          = nullptr; // [max_batch, max_kv_dim_local]
    float *      d_v          = nullptr; // [max_batch, max_kv_dim_local]
    float *      d_attn_out   = nullptr; // [max_batch, max_q_dim_local]
    float *      d_proj       = nullptr; // [max_batch, n_embd]
    float *      d_ff_gate    = nullptr; // [max_batch, ff_count]
    float *      d_ff_up      = nullptr; // [max_batch, ff_count]
    float *      d_h_nextn    = nullptr; // [max_batch, n_embd] (saved post-output-norm hidden state for MTP)
    float *      d_logits     = nullptr; // [logits_cap_rows, vocab_count]
    int32_t      logits_cap_rows = 64;
    // Phase 1 fast decode scratch (for M <= 4) & Phase 2B FP16 prefill activations (M > 4)
    block_q8_1 * d_q8_act     = nullptr; // [max_batch, max(n_embd, max_q_dim_local, ff_count) / 32]
    uint16_t *   d_x_f16      = nullptr; // [max_batch, max(n_embd, max_q_dim_local, ff_count)] (_Float16; also aliased as FP8)
    float *      d_x_fp8_sc   = nullptr; // [max_batch] per-row FP8 E4M3 activation scales
    void *       d_blocks_fp8 = nullptr; // block_tiles_fp8_bytes(max_batch, widest K): only once a format takes the FP8 block tiles
    float *      d_fd_partial = nullptr; // [64 * 4 * max_q_heads * (max_head_dim + 2)]
    int32_t      fd_max_splits = 64;
    uint64_t *   d_prof_stamps = nullptr; // [60 * 10 + 16] wall_clock64() timestamps for G4_PROFILE=1
    float *      h_logits_pinned = nullptr; // [4 * vocab_count] pinned host staging for async D2H
    G4StepArgs * d_step_args = nullptr;     // device-mapped view of EngineImpl::h_step_args
    int          wall_clock_khz = 100000;
};

struct EngineImpl {
    g4_load_params_t  params{};
    Gemma4Config      cfg;
    Gemma4DraftConfig draft_cfg;
    bool              has_draft = false;
    bool              has_all_k_quants = false;
    bool              has_all_f16x_quants = false;
    bool              f16x_tiles = true; // Every format has a kernel for the tiled FP16 layout (kernels_blocks has none).
    bool              q32_pipe = false; // every layer weight is Q4_0 or Q8_0
    TPShardPlan       plan;
    DevRankState      ranks[2];
    TP2AllReduceRing  ar_ring;
    G4StepArgs *      h_step_args = nullptr;
    std::unordered_map<uint64_t, DecodeGraphEntry> decode_graphs;
    int32_t           last_n_tokens = 0;
    int32_t           kv_max_pos    = -1;
    int32_t           nextn_h_row   = -1; // <0 means last_n_tokens - n_tokens
    bool              profile_decode{}, profile_prefill{}, use_graph{}, verify_graph{}, f16x{}, pp_overlap{}, chunk_attention{};
    bool              q32_i8{};
    int               fp8x{}, pp_chunks{}, pp_ar_blocks{}, prof_calls{}, prof_pp_calls{};

    bool load(const g4_load_params_t & p, const g4_tune_params_t * tune, std::string & err);
    bool load_draft(const std::string & draft_path, std::string & err);
    // --autotune and --reproducible: int8 (Q4_0 / Q8_0 files), FP16 or Q8_1 inputs for the prefill products, timed over the
    // layers of every rank. Sets q32_i8 and f16x, which the prefill reads. explicit_mode: the user chose with G4_Q32_I8 or
    // G4_F16X, which wins.
    void tune_prefill(const rdna4::AutotuneConfig & config, bool explicit_mode);
    // Within tune_prefill, once the FP16 prefill is chosen: FP16 or FP8 block tiles for each format without kernels of its own.
    void tune_block_tiles(rdna4::AutotuneSession & tune, int32_t M, bool explicit_mode, const std::vector<const void *> (&layers)[2]);
    void destroy();

    int kv_rm(int32_t slot, int32_t pos_from, int32_t pos_to);
    int forward(int32_t slot, const int32_t * tokens, const int32_t * positions,
                int32_t n_tokens, int32_t n_out_logits, float * out_logits, bool verify = false,
                const g4_image_rows_t * images = nullptr, int32_t n_images = 0);
    int draft_forward(int32_t slot, const int32_t * tokens, const int32_t * positions,
                      int32_t n_tokens, int32_t draft_step, float * out_logits,
                      int32_t topk = 0, int32_t * out_ids = nullptr, float * out_vals = nullptr);
};

} // namespace g4
