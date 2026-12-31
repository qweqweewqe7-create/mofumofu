#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
#  if defined(G4_ENGINE_BUILD_DLL)
#    define G4_API __declspec(dllexport)
#  elif defined(G4_ENGINE_USE_DLL)
#    define G4_API __declspec(dllimport)
#  else
#    define G4_API
#  endif
#else
#  define G4_API __attribute__((visibility("default")))
#endif

typedef struct g4_engine g4_engine_t;

typedef enum g4_kv_mode {
    G4_KV_TWO_BUFFER = 0, // Standard K + V buffers (Phase 0 exact llama.cpp parity reference)
    G4_KV_SINGLE_V   = 1, // Gemma 4 global k_eq_v single-buffer V cache + on-the-fly 25% p-RoPE
} g4_kv_mode_t;

typedef enum g4_parallel_mode {
    G4_PARALLEL_SINGLE = 0, // Single GPU (for small models / unit verification)
    G4_PARALLEL_TP2    = 1, // 2-GPU Tensor Parallel (RX 9060 XT + RX 9070 XT asymmetric 1:2 split)
} g4_parallel_mode_t;

typedef struct g4_load_params {
    const char * model_path;        // Required: Gemma 4 31B GGUF path
    const char * draft_path;        // Optional: Gemma 4 MTP assistant GGUF path (NULL to disable)
    int32_t      max_ctx;           // Max KV cache context length (e.g., 65536 or 104448)
    int32_t      max_batch;         // Max prefill ubatch size (e.g., 256)
    int32_t      dev_small;         // Smaller GPU ordinal (default 0 = RX 9060 XT)
    int32_t      dev_large;         // Larger GPU ordinal  (default 1 = RX 9070 XT)
    g4_parallel_mode_t parallel_mode;
    g4_kv_mode_t       kv_mode;
    int32_t      fast_kernels;      // 0 = Phase 0 exact FP32 ref kernels, 1 = Phase 1 fast gfx12 decode/AR kernels
    int32_t      ar_timeout_ms;     // Spin-wait timeout in AllReduce kernel (default 5000 ms, prevents WDDM hang)
    int32_t      verbose;           // 0 = quiet, 1 = summary, 2 = detailed tensor/sharding logs
} g4_load_params_t;

// Returns sensible defaults for RX 9060 XT (dev 0) + RX 9070 XT (dev 1) TP2.
G4_API g4_load_params_t g4_default_params(void);

// 1. Load model (+ optional MTP draft) onto GPUs according to params. Returns NULL on error.
G4_API g4_engine_t * g4_load(const g4_load_params_t * params, char * err_buf, size_t err_buf_size);

// Optional tuning overrides for g4_load_ex. -1 (or NULL for pointers) keeps the existing behavior:
// the matching G4_* environment variable if set, otherwise the built-in default. `size` must be set to
// sizeof(g4_tune_params_t) by the caller; fields beyond a smaller `size` are treated as defaults, so
// the struct can grow without breaking older callers.
typedef struct g4_tune_params {
    int32_t      size;
    int32_t      ff0_blocks;    // TP2 FFN blocks on the small rank (G4_FF0_BLOCKS)
    int32_t      vocab0;        // TP2 vocab rows on the small rank (G4_VOCAB0)
    int32_t      swa_kv0;       // TP2 SWA KV heads on the small rank
    int32_t      glb_kv0;       // TP2 global KV heads on the small rank
    int32_t      pp_overlap;    // prefill 2-stream overlap (G4_PP_*)
    int32_t      pp_chunks;
    int32_t      pp_ar_blocks;
    int32_t      fp8x;          // G4_FP8X
    int32_t      f16x;
    int32_t      use_graph;
    const char * fitq_path;     // G4_FITQ
    const void * autotune;      // const rdna4::AutotuneConfig *: time the prefill kernels at load (NULL: defaults)
} g4_tune_params_t;

// All fields -1 / NULL, size = sizeof(g4_tune_params_t).
G4_API g4_tune_params_t g4_default_tune_params(void);

// Same as g4_load when tune is NULL or holds only defaults. Explicit values take priority over
// the environment. TP2 slices must leave both ranks nonempty, with vocab rows aligned to 256.
G4_API g4_engine_t * g4_load_ex(const g4_load_params_t * params, const g4_tune_params_t * tune,
                                char * err_buf, size_t err_buf_size);

// 2. Truncate / clear KV cache for a slot (supports llama-server LCP prefix cache & turn rewind).
//    Removes tokens at positions [pos_from, pos_to). Pass pos_to < 0 for "to end".
G4_API int g4_kv_rm(g4_engine_t * engine, int32_t slot, int32_t pos_from, int32_t pos_to);

// 3. Target model forward pass (prefill or decode/verify).
//    tokens[n_tokens], positions[n_tokens].
//    If out_logits != NULL, computes logits for the last `n_out_logits` tokens (row-major [n_out_logits, vocab]).
//    Always updates internal post-output-norm hidden state `h_nextn` for MTP draft.
G4_API int g4_forward(
    g4_engine_t * engine,
    int32_t       slot,
    const int32_t * tokens,
    const int32_t * positions,
    int32_t       n_tokens,
    int32_t       n_out_logits,
    float *       out_logits);

// Embeddings that replace the token embeddings of rows [first, first + count) of one g4_forward_images call: one image,
// whose rows see each other in both directions on the sliding-window layers.
typedef struct g4_image_rows {
    int32_t       first;
    int32_t       count;
    const float * rows; // [count, hidden]
} g4_image_rows_t;

// g4_forward for a prompt batch of more than 4 tokens that holds whole images.
G4_API int g4_forward_images(
    g4_engine_t * engine,
    int32_t       slot,
    const int32_t * tokens,
    const int32_t * positions,
    int32_t       n_tokens,
    int32_t       n_out_logits,
    float *       out_logits,
    const g4_image_rows_t * images,
    int32_t       n_images);

// Target verification for up to three consecutive rows, with decode attention
// evaluated at each row's own causal depth.
G4_API int g4_verify(g4_engine_t * engine, int32_t slot, const int32_t * tokens,
                    const int32_t * positions, int32_t n_tokens, float * out_logits);

// 4. MTP draft forward pass (shares target layers 58/59 KV cache directly on GPU).
//    Uses target's latest `h_nextn` row `h_row_idx` on draft_step == 0, or previous draft `h_next` on draft_step > 0.
G4_API int g4_draft_forward(
    g4_engine_t * engine,
    int32_t       slot,
    const int32_t * tokens,
    const int32_t * positions,
    int32_t       n_tokens,
    int32_t       draft_step,
    float *       out_logits);

// 4b. Same as g4_draft_forward, but returns only the top-k draft logits per token (k <= 64),
//     computed on the GPU: out_ids / out_logits are [n_tokens, k], sorted descending (ties -> lower id).
//     A sampler whose chain starts with top_k(k' <= k) sees exactly the same candidates as with full logits.
G4_API int g4_draft_forward_topk(
    g4_engine_t * engine,
    int32_t       slot,
    const int32_t * tokens,
    const int32_t * positions,
    int32_t       n_tokens,
    int32_t       draft_step,
    int32_t       k,
    int32_t *     out_ids,
    float *       out_logits);

// Select which row [0..last_n_tokens-1] of target's saved `h_nextn` feeds draft_step == 0 (e.g., `accepted` after MTP verify).
G4_API void g4_draft_set_h_row(g4_engine_t * engine, int32_t row_idx);

// Benchmark helper: zero-fill KV caches and set active KV depth to `depth` tokens instantly (for 32K/64K/100K decode sweeps).
G4_API int g4_bench_seed_kv_depth(g4_engine_t * engine, int32_t depth);

// 5. Destroy engine and release all GPU/pinned resources.
G4_API void g4_free(g4_engine_t * engine);

// Metadata query helpers
G4_API int32_t g4_vocab_size(const g4_engine_t * engine);
G4_API int32_t g4_n_layers(const g4_engine_t * engine);
G4_API int32_t g4_hidden_size(const g4_engine_t * engine);
G4_API int32_t g4_swa_window(const g4_engine_t * engine);
G4_API int32_t g4_swa_kv_capacity(const g4_engine_t * engine);

#ifdef __cplusplus
}
#endif
