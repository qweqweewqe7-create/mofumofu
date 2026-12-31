#include "gemma4_engine.h"
#include "engine_impl.hpp"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

struct g4_engine {
    g4::EngineImpl impl;
};

extern "C" {

G4_API g4_load_params_t g4_default_params(void) {
    g4_load_params_t p{};
    p.model_path    = nullptr;
    p.draft_path    = nullptr;
    p.max_ctx       = 65536;
    p.max_batch     = 256;
    p.dev_small     = 0; // RX 9060 XT
    p.dev_large     = 1; // RX 9070 XT
    p.parallel_mode = G4_PARALLEL_TP2;
    p.kv_mode       = G4_KV_SINGLE_V;
    p.fast_kernels  = 0;
    p.ar_timeout_ms = 5000;
    p.verbose       = 1;
    return p;
}

G4_API g4_engine_t * g4_load(const g4_load_params_t * params, char * err_buf, size_t err_buf_size) {
    return g4_load_ex(params, nullptr, err_buf, err_buf_size);
}

G4_API g4_tune_params_t g4_default_tune_params(void) {
    g4_tune_params_t t;
    t.size         = (int32_t)sizeof(g4_tune_params_t);
    t.ff0_blocks   = -1;
    t.vocab0       = -1;
    t.swa_kv0      = -1;
    t.glb_kv0      = -1;
    t.pp_overlap   = -1;
    t.pp_chunks    = -1;
    t.pp_ar_blocks = -1;
    t.fp8x         = -1;
    t.f16x         = -1;
    t.use_graph    = -1;
    t.fitq_path    = nullptr;
    t.autotune     = nullptr;
    return t;
}

G4_API g4_engine_t * g4_load_ex(const g4_load_params_t * params, const g4_tune_params_t * tune,
                                char * err_buf, size_t err_buf_size) {
    const auto fail = [&](const char * msg) -> g4_engine_t * {
        if (err_buf && err_buf_size) std::snprintf(err_buf, err_buf_size, "%s", msg);
        return nullptr;
    };
    if (!params) return fail("params is NULL");
    auto t = g4_default_tune_params();
    if (tune) {
        // Valid sizes end on a field boundary: whole int32 fields, the struct up to fitq_path, or the full struct.
        const size_t sz = (size_t)tune->size;
        const size_t with_fitq = offsetof(g4_tune_params_t, fitq_path) + sizeof(const char *);
        if (tune->size < (int32_t)sizeof(int32_t) || sz > sizeof(g4_tune_params_t) || sz % sizeof(int32_t) ||
            (sz > offsetof(g4_tune_params_t, fitq_path) && sz != with_fitq && sz != sizeof(g4_tune_params_t)))
            return fail("g4_tune_params_t.size must be sizeof(g4_tune_params_t) of a released header");
        // Copy the caller's prefix over the defaults so a smaller (older) struct reads as defaults.
        std::memcpy(&t, tune, sz);
        t.size = sizeof(t);
    }
    try {
        std::unique_ptr<g4_engine_t, decltype(&g4_free)> eng(new g4_engine{}, g4_free);
        std::string err;
        if (!eng->impl.load(*params, tune ? &t : nullptr, err)) return fail(err.c_str());
        return eng.release();
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

G4_API int g4_kv_rm(g4_engine_t * engine, int32_t slot, int32_t pos_from, int32_t pos_to) {
    if (!engine) return -1;
    return engine->impl.kv_rm(slot, pos_from, pos_to);
}

G4_API int g4_forward(
    g4_engine_t * engine, int32_t slot,
    const int32_t * tokens, const int32_t * positions,
    int32_t n_tokens, int32_t n_out_logits, float * out_logits) {
    if (!engine) return -1;
    return engine->impl.forward(slot, tokens, positions, n_tokens, n_out_logits, out_logits);
}

G4_API int g4_forward_images(
    g4_engine_t * engine, int32_t slot,
    const int32_t * tokens, const int32_t * positions,
    int32_t n_tokens, int32_t n_out_logits, float * out_logits,
    const g4_image_rows_t * images, int32_t n_images) {
    if (!engine || n_images < 0 || (n_images && !images)) return -1;
    return engine->impl.forward(slot, tokens, positions, n_tokens, n_out_logits, out_logits, false, images, n_images);
}

G4_API int g4_verify(g4_engine_t * engine, int32_t slot, const int32_t * tokens,
                    const int32_t * positions, int32_t n_tokens, float * out_logits) {
    if (!engine || !tokens || !positions || !out_logits || n_tokens < 1 || n_tokens > 3) return -1;
    return engine->impl.forward(slot, tokens, positions, n_tokens, n_tokens, out_logits, n_tokens > 1);
}

G4_API int g4_draft_forward(
    g4_engine_t * engine, int32_t slot,
    const int32_t * tokens, const int32_t * positions,
    int32_t n_tokens, int32_t draft_step, float * out_logits) {
    if (!engine) return -1;
    return engine->impl.draft_forward(slot, tokens, positions, n_tokens, draft_step, out_logits);
}

G4_API int g4_draft_forward_topk(
    g4_engine_t * engine, int32_t slot,
    const int32_t * tokens, const int32_t * positions,
    int32_t n_tokens, int32_t draft_step,
    int32_t k, int32_t * out_ids, float * out_logits) {
    if (!engine) return -1;
    return engine->impl.draft_forward(slot, tokens, positions, n_tokens, draft_step, nullptr, k, out_ids, out_logits);
}

G4_API void g4_draft_set_h_row(g4_engine_t * engine, int32_t row_idx) {
    if (engine) engine->impl.nextn_h_row = row_idx;
}

G4_API int g4_bench_seed_kv_depth(g4_engine_t * engine, int32_t depth) {
    if (!engine || depth < 0 || depth >= engine->impl.params.max_ctx) return -1;
    engine->impl.kv_max_pos = depth - 1;
    return 0;
}

G4_API void g4_free(g4_engine_t * engine) {
    if (!engine) return;
    engine->impl.destroy();
    delete engine;
}

G4_API int32_t g4_vocab_size(const g4_engine_t * engine) {
    return engine ? engine->impl.cfg.n_vocab : 0;
}

G4_API int32_t g4_n_layers(const g4_engine_t * engine) {
    return engine ? engine->impl.cfg.n_layer : 0;
}

G4_API int32_t g4_hidden_size(const g4_engine_t * engine) {
    return engine ? engine->impl.cfg.n_embd : 0;
}

G4_API int32_t g4_swa_window(const g4_engine_t * engine) {
    return engine ? engine->impl.cfg.n_swa_win : 0;
}

G4_API int32_t g4_swa_kv_capacity(const g4_engine_t * engine) {
    if (!engine) return 0;
    const auto& p = engine->impl.params;
    const auto& cfg = engine->impl.cfg;
    return std::min(p.max_ctx, cfg.n_swa_win + p.max_batch);
}

} // extern "C"
