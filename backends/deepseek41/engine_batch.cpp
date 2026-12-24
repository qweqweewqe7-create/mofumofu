#include "engine.hpp"
#include "gpu_kernels.hpp"
#include "quant_types.hpp"

#include <rdna4/runtime/device_clear.hpp>
#include <algorithm>
#include <cstring>
#include <future>
#include <type_traits>
#include <utility>

namespace dsv41 {
namespace {

constexpr int kRouteSlots = 16;
constexpr int kRouteTail = 2 * kRouteSlots;
constexpr int kLanePiecesPerLayer = 4;

template <typename T>
T* row(T* base, int i, size_t stride) {
    return base + static_cast<size_t>(i) * stride;
}

} // namespace

struct Dsv41Engine::BatchRoutes {
    struct Token {
        std::array<int32_t, kRouteSlots> ids{};
        std::array<float, kRouteSlots> weights{};
        // 0: GPU 0, 1: expert lane, 2: CPU, 3: CPU expert dropped by the tail-skip policy.
        std::array<int, kRouteSlots> tier{};
    };
    std::array<Token, kMaxTokenBatch> token;
};

struct Dsv41Engine::BatchTxn {
    int base;
    int size;
    int active_k;
    std::span<const int32_t> ids;
    std::vector<BatchRoutes> routes;
    std::array<EngramCache, kMaxTokenBatch> engram;
    bool window_saved = false;
};

size_t Dsv41Engine::GpuStage::batch_scratch(bool allocate) {
    const auto& cfg = engine_.cfg_;
    const size_t cap = engine_.opts_.batch_capacity;
    if (!engine_.supports_batch()) return 0;
    const size_t D = cfg.hidden_size, H = cfg.hc_mult, FF = cfg.moe_intermediate_size;
    const size_t dh = cfg.head_dim, q_dim = cfg.num_attention_heads * dh;
    const size_t eg_in = static_cast<size_t>(cfg.engram.cols_per_layer()) * cfg.engram.head_dim;
    const size_t routes = cap * cfg.num_experts_per_tok;

    auto& b = batch_;
    auto layout = [&] {
        size_t offset = 0;
        auto bind = [&](auto*& ptr, size_t elements) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            offset = (offset + 255) / 256 * 256;
            if (b.storage.data()) ptr = reinterpret_cast<T*>(b.storage.as<uint8_t>() + offset);
            offset += sizeof(T) * elements;
        };
        bind(b.x, cap * (D + kRouteTail));
        bind(b.y, cap * D);
        bind(b.tiles, routes);
        bind(b.gather, routes);
        bind(b.ranks, routes);
        bind(b.weights, routes);
        bind(b.expert_x, routes * D);
        bind(b.expert_g, routes * FF);
        bind(b.expert_u, routes * FF);
        bind(b.expert_act, routes * FF);
        bind(b.expert_y, routes * D);
        if (lane) return offset;

        bind(b.h0, cap * H * D);
        bind(b.h1, cap * H * D);
        bind(b.pre0, cap * H);
        bind(b.pre1, cap * H);
        bind(b.post, cap * H);
        bind(b.comb, cap * H * H);
        bind(b.router_tickets, cap);
        bind(b.hc_scratch, gpu_hc_fused_supported(H, D)
                               ? cap * gpu_hc_fused_scratch_bytes(D) / sizeof(float) : 0);
        bind(b.q_low, cap * cfg.q_lora_rank);
        bind(b.q, cap * q_dim);
        bind(b.kv, cap * dh);
        bind(b.attn, cap * q_dim);
        bind(b.oa, cap * cfg.o_groups * cfg.o_lora_rank);
        bind(b.routed, cap * D);
        bind(b.key, cfg.kv_source_layer_ids.size() * cap * dh);
        bind(b.gate, cfg.kv_source_layer_ids.size() * cap * dh);
        bind(b.win_undo, static_cast<size_t>(cfg.num_hidden_layers) * cap * dh);
        bind(b.engram, cap * eg_in);
        bind(b.engram_kv, cap * (H + 1) * D);
        bind(b.topk, cap * cfg.index_topk);
        bind(b.blocks, cap * cfg.candidate_topk_blocks);
        bind(b.best, cap);
        bind(b.logits, cap * cfg.vocab_size);
        bind(b.shared_g, cap * FF);
        bind(b.shared_u, cap * FF);
        bind(b.shared_act, cap * FF);
        return offset;
    };
    const size_t bytes = (layout() + 65535) / 65536 * 65536;
    if (allocate) {
        b.storage.alloc(bytes);
        layout();
        if (!lane) {
            DSV41_HIP_CHECK(rdna4::runtime::clear_device(b.router_tickets, cap * sizeof(unsigned int)));
            if (gpu_hc_fused_supported(H, D))
                DSV41_HIP_CHECK(rdna4::runtime::clear_device(b.hc_scratch, cap * gpu_hc_fused_scratch_bytes(D)));
        }
        const unsigned int pinned_flags = engine_.expert_mode_ && !lane
            ? hipHostMallocPortable : hipHostMallocDefault;
        b.host_io.alloc(cap * (lane ? D : D + kRouteTail + D + eg_in) * sizeof(float), pinned_flags);
        b.host_experts.alloc(routes * (sizeof(IqExpertTile) + 2 * sizeof(int32_t) + sizeof(float)));
    }
    return bytes;
}

void Dsv41Engine::GpuStage::launch_batch_experts(uint32_t layer, const BatchRoutes& routes,
                                                int tokens, int active_k, const float* host_x) {
    const auto& cfg = engine_.cfg_;
    const auto& le = engine_.exp_layout_[layer];
    const int D = static_cast<int>(cfg.hidden_size), FF = static_cast<int>(cfg.moe_intermediate_size);
    auto& b = batch_;
    const int max_routes = tokens * active_k;
    auto* tiles = b.host_experts.as<IqExpertTile>();
    auto* gather = reinterpret_cast<int32_t*>(tiles + max_routes);
    auto* ranks = gather + max_routes;
    auto* weights = reinterpret_cast<float*>(ranks + max_routes);
    std::fill_n(ranks, max_routes, -1);

    struct Group {
        int32_t id;
        int count = 0;
        int routes[kMaxTokenBatch];
    };
    std::vector<int> by_id(cfg.n_routed_experts, -1);
    std::vector<Group> groups;
    for (int t = 0; t < tokens; ++t) {
        const auto& input = routes.token[t];
        for (int r = 0; r < active_k; ++r) {
            if (input.tier[r] != tier) continue;
            const int32_t id = input.ids[r];
            if (by_id[id] < 0) {
                by_id[id] = static_cast<int>(groups.size());
                groups.push_back(Group{id, 0, {}});
            }
            auto& group = groups[by_id[id]];
            group.routes[group.count++] = t * active_k + r;
        }
    }

    const size_t base = static_cast<size_t>(layer) * cfg.n_routed_experts;
    int n_tiles = 0;
    int n_rows = 0;
    for (const auto& group : groups) {
        const auto* ep = vram_exp_ptr_[base + group.id];
        for (int i = 0; i < group.count; i += kIqTokenTile) {
            tiles[n_tiles++] = {{ep, ep + le.gate_bytes, ep + le.gate_bytes + le.up_bytes},
                                n_rows + i, std::min(group.count - i, kIqTokenTile)};
        }
        for (int i = 0; i < group.count; ++i) {
            const int route = group.routes[i];
            const int t = route / active_k;
            const int slot = n_rows++;
            ranks[route] = slot;
            gather[slot] = t;
            weights[slot] = routes.token[t].weights[route % active_k];
        }
    }
    if (!n_rows) return;

    auto copy = [&](auto* dst, const auto* src, int count) {
        DSV41_HIP_CHECK(hipMemcpyAsync(dst, src, static_cast<size_t>(count) * sizeof(*src),
                                       hipMemcpyHostToDevice, stream_));
    };
    if (lane) copy(b.x, host_x, tokens * (D + kRouteTail));
    copy(b.tiles, tiles, n_tiles);
    copy(b.gather, gather, n_rows);
    copy(b.ranks, ranks, max_routes);
    copy(b.weights, weights, n_rows);
    gpu_gather_expert_inputs(b.x, b.expert_x, n_rows, D, D + kRouteTail, b.gather, stream_);
    if (engine_.opts_.fuse_kernels && le.gate_type == le.up_type) {
        gpu_iq_expert_tiles(le.gate_type, b.tiles, n_tiles, IqProjection::SwiGLU, b.expert_x, b.expert_act,
                            FF, D, cfg.swiglu_limit, gpu_iq_tables_, stream_);
    } else {
        gpu_iq_expert_tiles(le.gate_type, b.tiles, n_tiles, IqProjection::Gate, b.expert_x, b.expert_g,
                            FF, D, cfg.swiglu_limit, gpu_iq_tables_, stream_);
        gpu_iq_expert_tiles(le.up_type, b.tiles, n_tiles, IqProjection::Up, b.expert_x, b.expert_u,
                            FF, D, cfg.swiglu_limit, gpu_iq_tables_, stream_);
        gpu_clamped_swiglu(b.expert_g, b.expert_u, b.expert_act, n_rows * FF, cfg.swiglu_limit, stream_);
    }
    gpu_iq_expert_tiles(le.down_type, b.tiles, n_tiles, IqProjection::Down, b.expert_act, b.expert_y,
                        D, FF, cfg.swiglu_limit, gpu_iq_tables_, stream_);
    gpu_reduce_experts(b.y, b.expert_y, b.ranks, b.weights, tokens, active_k, D, !lane, stream_);
    if (lane) {
        DSV41_HIP_CHECK(hipMemcpyAsync(b.host_io.data(), b.y, static_cast<size_t>(tokens) * D * sizeof(float),
                                       hipMemcpyDeviceToHost, stream_));
        DSV41_HIP_CHECK(hipEventRecord(ev_sync_, stream_));
    }
}

bool Dsv41Engine::GpuStage::run_batch(BatchTxn& txn, LogitsMode mode, BatchResult& result,
                                      StepProfile& prof, std::string* err) {
    const auto& cfg = engine_.cfg_;
    const auto& opts = engine_.opts_;
    const int N = txn.size, D = static_cast<int>(cfg.hidden_size), H = static_cast<int>(cfg.hc_mult);
    const int dh = static_cast<int>(cfg.head_dim), rd = static_cast<int>(cfg.qk_rope_head_dim);
    const int heads = static_cast<int>(cfg.num_attention_heads), FF = static_cast<int>(cfg.moe_intermediate_size);
    const int q_rank = static_cast<int>(cfg.q_lora_rank);
    const int oa_groups = static_cast<int>(cfg.o_groups), oa_rank = static_cast<int>(cfg.o_lora_rank);
    const int oa_width = oa_groups * oa_rank, x_stride = D + kRouteTail;
    const int active_k = txn.active_k, win = static_cast<int>(cfg.sliding_window);
    const int eg_in = static_cast<int>(cfg.engram.cols_per_layer() * cfg.engram.head_dim);
    auto& b = batch_;
    auto* lane_gpu = engine_.expert_mode_ ? engine_.stages_[1].get() : nullptr;

    auto copy_h2d = [&](void* dst, const void* src, size_t floats) {
        DSV41_HIP_CHECK(hipMemcpyAsync(dst, src, floats * sizeof(float), hipMemcpyHostToDevice, stream_));
    };
    auto project = [&](const GpuTensorView& w, const float* x, float* y, int rows, int cols,
                       int xs, int ys, int group_rows = 0, int n = 0) {
        gpu_gemv_tokens(w.type, w.ptr, x, y, n ? n : N, rows, cols, xs, ys, group_rows, 1.0f, stream_);
    };

    float* host_x = b.host_io.as<float>();
    float* host_y = host_x + static_cast<size_t>(opts.batch_capacity) * x_stride;
    float* host_eg = host_y + static_cast<size_t>(opts.batch_capacity) * D;
    std::string engram_error;
    std::future<bool> engram;
    auto prefetch_engram = [&](int ei) {
        engram = std::async(std::launch::async, [&, ei] {
            for (int t = 0; t < N; ++t) {
                if (!engine_.lookup_engram_rows(ei, txn.base + t, row(host_eg, t, eg_in),
                                                &engram_error, &txn.engram[t])) return false;
            }
            return true;
        });
    };
    if (cfg.engram.present) {
        for (int32_t id : txn.ids) {
            const auto i = static_cast<size_t>(id);
            engine_.comp_history_.push_back(i < cfg.engram.token_map.size() ? cfg.engram.token_map[i] : 0);
        }
        prefetch_engram(0);
    }

    // Each layer consumes the window in increasing token order. Take one undo snapshot for the
    // slots touched by this batch, including old rows that are about to fall out of the ring.
    gpu_batch_window_copy(d_win_kv_.as<float>(), b.win_undo, end_layer, win, dh, txn.base, N, 0, false, stream_);
    txn.window_saved = true;
    for (int t = 0; t < N; ++t) {
        const auto* embedding = engine_.embed_ram_.data() +
                                static_cast<size_t>(txn.ids[t]) * engine_.embed_row_bytes_;
        dequant_row_ref(engine_.embed_type_, embedding, row(host_x, t, x_stride), D);
    }
    copy_h2d(b.x, host_x, static_cast<size_t>(N) * x_stride);
    gpu_batch_embed(b.x, b.h0, b.pre0, N, D, H, x_stride, stream_);

    float *h = b.h0, *h_next = b.h1, *pre = b.pre0, *pre_next = b.pre1;
    std::array<int, kMaxTokenBatch> selected{}, candidates{};
    std::array<bool, kMaxTokenBatch> has_routed{};
    bool pending = false;
    const bool hc_fuse = opts.fuse_kernels && gpu_hc_fused_supported(H, D);
    const size_t hc_stride = hc_fuse ? gpu_hc_fused_scratch_bytes(D) / sizeof(float) : 0;
    auto flush_post = [&] {
        if (!pending) return;
        for (int t = 0; t < N; ++t) {
            auto* y = row(b.y, t, D);
            if (has_routed[t]) gpu_vec_add(y, row(b.routed, t, D), D, stream_);
            gpu_hc_post_update(row(h, t, H * D), y, row(b.post, t, H), row(b.comb, t, H * H),
                               row(h_next, t, H * D), H, D, stream_);
        }
        std::swap(h, h_next);
        std::swap(pre, pre_next);
        pending = false;
        has_routed.fill(false);
    };
    auto mhc = [&](const GpuTensorView& fn, const GpuTensorView& sc, const GpuTensorView& bs,
                   const GpuTensorView& norm) {
        const auto* fn_f = static_cast<const float*>(fn.ptr);
        const auto* sc_f = static_cast<const float*>(sc.ptr);
        const auto* bs_f = static_cast<const float*>(bs.ptr);
        const auto* norm_f = static_cast<const float*>(norm.ptr);
        if (!hc_fuse) flush_post();
        const auto* h_in = h;
        if (pending) {
            std::swap(h, h_next);
            std::swap(pre, pre_next);
        }
        if (hc_fuse) {
            const HcFusedRows rows{static_cast<size_t>(H) * D, static_cast<size_t>(D), static_cast<size_t>(H),
                                   static_cast<size_t>(H) * H, static_cast<size_t>(x_stride), hc_stride};
            // Split the reduction at a stream boundary and batch adjacent rows with the same
            // routed input. The rows keep the same partials and reduction order as single decode.
            for (int t = 0; t < N;) {
                const bool routed = pending && has_routed[t];
                int end = t + 1;
                while (end < N && (pending && has_routed[end]) == routed) ++end;
                auto* post = row(b.post, t, H);
                auto* comb = row(b.comb, t, H * H);
                gpu_hc_fused_rows(end - t, rows, row(h_in, t, H * D), pending ? row(b.y, t, D) : nullptr,
                                  routed ? row(b.routed, t, D) : nullptr, post, comb,
                                  pending ? row(h, t, H * D) : nullptr, fn_f, sc_f, bs_f,
                                  row(pre_next, t, H), post, comb, row(pre, t, H), norm_f,
                                  row(b.x, t, x_stride), row(b.hc_scratch, t, hc_stride), D,
                                  static_cast<int>(cfg.hc_sinkhorn_iters), cfg.rms_norm_eps, cfg.hc_eps, stream_);
                t = end;
            }
        } else {
            for (int t = 0; t < N; ++t) {
                gpu_hc_mix_split(row(h, t, H * D), fn_f, sc_f, bs_f, d_hc_mix_tmp_.as<float>(),
                                 row(pre_next, t, H), row(b.post, t, H), row(b.comb, t, H * H), H, D,
                                 static_cast<int>(cfg.hc_sinkhorn_iters), cfg.rms_norm_eps, cfg.hc_eps, stream_);
                gpu_hc_pre_rmsnorm(row(h, t, H * D), row(pre, t, H), norm_f,
                                   row(b.x, t, x_stride), H, D, cfg.rms_norm_eps, stream_);
            }
        }
        pending = false;
        has_routed.fill(false);
    };

    const size_t source_stride = static_cast<size_t>(opts.batch_capacity) * dh;
    for (int l = first_layer; l < end_layer; ++l) {
        const auto& lt = cfg.topo[l];
        const auto& lw = engine_.layers_[l];
        const float* freqs = (lt.compress_ratio == 0 ? d_freqs_win_ : d_freqs_comp_).as<float>();
        if (lt.engram_idx >= 0) {
            flush_post();
            const double started = now_sec();
            if (!engram.get()) {
                if (err) *err = engram_error;
                return false;
            }
            prof.engram_io_ms += (now_sec() - started) * 1000.0;
            copy_h2d(b.engram, host_eg, static_cast<size_t>(N) * eg_in);
            // L1 staging is no longer used when its router barrier has completed.
            project(lw.engram_kv, b.engram, b.engram_kv, (H + 1) * D, eg_in, eg_in, (H + 1) * D);
            for (int t = 0; t < N; ++t) {
                gpu_engram_gate_add(row(h, t, H * D), row(b.engram_kv, t, (H + 1) * D),
                                    static_cast<const float*>(lw.engram_gate.ptr), H, D, cfg.rms_norm_eps, stream_);
            }
        }

        mhc(lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, lw.attn_norm);
        project(lw.wq_a, b.x, b.q_low, q_rank, D, x_stride, q_rank);
        project(lw.wkv, b.x, b.kv, dh, D, x_stride, dh);
        for (int t = 0; t < N; ++t) {
            auto* q_low = row(b.q_low, t, q_rank);
            auto* kv = row(b.kv, t, dh);
            gpu_rmsnorm(q_low, static_cast<const float*>(lw.q_a_norm.ptr), q_low, q_rank, cfg.rms_norm_eps, stream_);
            gpu_rmsnorm(kv, static_cast<const float*>(lw.kv_a_norm.ptr), kv, dh, cfg.rms_norm_eps, stream_);
            gpu_rope_and_quant(kv, freqs, 1, dh, rd, txn.base + t, false, 1, stream_);
        }
        project(lw.wq_b, b.q_low, b.q, heads * dh, q_rank, q_rank, heads * dh);
        float* key = nullptr;
        float* gate = nullptr;
        if (lt.owns_kv_src) {
            key = b.key + lt.kv_src_idx * source_stride;
            project(lw.comp_kv, b.x, key, dh, D, x_stride, dh);
            if (lt.compress_ratio == 2) {
                gate = b.gate + lt.kv_src_idx * source_stride;
                project(lw.comp_gate, b.x, gate, dh, D, x_stride, dh);
            }
        }
        float* ring = row(d_win_kv_.as<float>(), l, win * dh);
        const uint8_t* ckv = lt.kv_src_idx >= 0 ? d_ckv_[lt.kv_src_idx].as<uint8_t>() : nullptr;
        for (int t = 0; t < N; ++t) {
            const int p = txn.base + t;
            gpu_copy_f32(row(ring, p % win, dh), row(b.kv, t, dh), dh, stream_);
            CompressorRows comp{};
            if (key) comp.key = row(key, t, dh);
            if (gate) {
                comp.gate = row(gate, t, dh);
                comp.even_key = t ? row(key, t - 1, dh) : d_comp_pair_ck_[lt.kv_src_idx].as<float>();
                comp.even_gate = t ? row(gate, t - 1, dh) : d_comp_pair_cg_[lt.kv_src_idx].as<float>();
            }
            auto* q = row(b.q, t, heads * dh);
            auto* attn = row(b.attn, t, heads * dh);
            auto* topk = row(b.topk, t, cfg.index_topk);
            compress_and_select(l, p, {row(b.x, t, x_stride), row(b.q_low, t, q_rank), topk,
                                        row(b.blocks, t, cfg.candidate_topk_blocks), selected[t], candidates[t],
                                        nullptr, nullptr, opts.prefill_gpu_topk}, comp);
            const int n_win = std::min(p + 1, win);
            const int win_start = (p + 1 > win) ? (p + 1) % win : 0;
            const auto* sinks = static_cast<const float*>(lw.attn_sinks.ptr);
            if (opts.fuse_kernels) {
                gpu_sparse_window_attn_rope(q, ring, win_start, n_win, win, ckv, topk, selected[t],
                                            sinks, attn, heads, dh, freqs, rd, p, stream_);
            } else {
                gpu_rope_and_quant(q, freqs, heads, dh, rd, p, false, 0, stream_);
                gpu_sparse_window_attn(q, ring, win_start, n_win, win, ckv, topk, selected[t],
                                       sinks, attn, heads, dh, stream_);
                gpu_rope_and_quant(attn, freqs, heads, dh, rd, p, true, 1, stream_);
            }
        }
        project(lw.wo_a, b.attn, b.oa, oa_width, (heads / oa_groups) * dh, heads * dh, oa_width, oa_rank);
        project(lw.wo_b, b.oa, b.y, D, oa_width, oa_width, D);
        pending = true;
        mhc(lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, lw.ffn_norm);

        for (int t = 0; t < N; ++t) {
            auto* x = row(b.x, t, x_stride);
            auto* rid = reinterpret_cast<int32_t*>(x + D);
            auto* rw = x + D + kRouteSlots;
            const auto* bias = static_cast<const float*>(lw.exp_bias.ptr);
            const int experts = static_cast<int>(cfg.n_routed_experts);
            if (!(opts.fuse_kernels &&
                  gpu_gemv_router(lw.gate_inp.type, lw.gate_inp.ptr, x, d_router_logits_.as<float>(), experts,
                                  D, bias, active_k, cfg.routed_scaling_factor, rid, rw,
                                  b.router_tickets + t, stream_))) {
                gpu_gemv(lw.gate_inp.type, lw.gate_inp.ptr, x, d_router_logits_.as<float>(),
                         experts, D, 1.0f, false, stream_);
                gpu_moe_router(d_router_logits_.as<float>(), bias, experts, active_k,
                               cfg.routed_scaling_factor, rid, rw, stream_);
            }
        }
        DSV41_HIP_CHECK(hipMemcpyAsync(host_x, b.x, static_cast<size_t>(N) * x_stride * sizeof(float),
                                       hipMemcpyDeviceToHost, stream_));
        spin_sync_stream();
        if (lt.engram_idx == 0 && cfg.engram.layers.size() > 1) prefetch_engram(1);

        auto& routes = txn.routes[l];
        std::array<CpuExpertInput, kMaxTokenBatch> cpu{};
        const size_t expert_base = static_cast<size_t>(l) * cfg.n_routed_experts;
        std::array<int, kMaxTokenBatch> lane_hits{};
        int n_lane = 0, n_gpu = 0, n_cpu = 0;
        const TailSkipPolicy layer_skip = opts.tail_skip.for_layer(l);
        for (int t = 0; t < N; ++t) {
            auto& input = cpu[t];
            auto& route = routes.token[t];
            input.x = row(host_x, t, x_stride);
            input.out = row(host_y, t, D);
            std::memcpy(route.ids.data(), input.x + D, static_cast<size_t>(active_k) * sizeof(int32_t));
            std::copy_n(input.x + D + kRouteSlots, active_k, route.weights.data());
            for (int r = 0; r < active_k; ++r) {
                const size_t gi = expert_base + route.ids[r];
                if (vram_exp_ptr_[gi]) {
                    route.tier[r] = 0;
                } else if (lane_gpu && lane_gpu->vram_exp_ptr_[gi]) {
                    route.tier[r] = 1;
                } else {
                    route.tier[r] = 2;
                }
            }
            // Same per-token decision as the single-token path; may rescale the kept weights.
            if (layer_skip.enabled()) {
                bool on_cpu[kRouteSlots], skip[kRouteSlots];
                for (int r = 0; r < active_k; ++r) on_cpu[r] = route.tier[r] == 2;
                prof.tail_skipped += apply_tail_skip(layer_skip, route.weights.data(), on_cpu, active_k, skip);
                for (int r = 0; r < active_k; ++r) {
                    if (skip[r]) route.tier[r] = 3;
                }
            }
            for (int r = 0; r < active_k; ++r) {
                if (route.tier[r] == 0) {
                    ++n_gpu;
                } else if (route.tier[r] == 1) {
                    ++lane_hits[t];
                    ++n_lane;
                } else if (route.tier[r] == 2) {
                    input.ids[input.count] = route.ids[r];
                    input.weights[input.count++] = route.weights[r];
                    ++n_cpu;
                }
            }
        }
        if (n_lane) {
            HipDeviceGuard guard(lane_gpu->info.device_id);
            lane_gpu->launch_batch_experts(l, routes, N, active_k, host_x);
            ++prof.lane_layers;
        }
        // As in the single-token path, upload pieces follow this layer's lane work. A pass of N
        // tokens takes longer per layer and queues promotions for N tokens, so it sends up to N
        // pieces to keep the per-token upload rate. Pumping once per pass starved GPU 1.
        if (lane_gpu && lane_gpu->dyn_) {
            for (int i = 0; i < std::min(N, kLanePiecesPerLayer); ++i)
                prof.stages[1].vram_swaps += lane_gpu->lane_pump();
        }
        project(lw.sh_gate, b.x, b.shared_g, FF, D, x_stride, FF);
        project(lw.sh_up, b.x, b.shared_u, FF, D, x_stride, FF);
        gpu_clamped_swiglu(b.shared_g, b.shared_u, b.shared_act, FF * N, cfg.swiglu_limit, stream_);
        project(lw.sh_down, b.shared_act, b.y, D, FF, FF, D);
        if (n_gpu) launch_batch_experts(l, routes, N, active_k, host_x);
        // Staged GPU 0 uploads overlap the CPU experts below. Readers of a new mapping are queued
        // behind its upload on this stream, and work queued earlier still reads the old owner.
        if (dyn_ && !defer_upload_) prof.stages[0].vram_swaps += dyn_commit_ready();

        if (n_cpu) {
            const double started = now_sec();
            int unique = 0;
            if (!engine_.cpu_experts_->eval_batch(l, {cpu.data(), static_cast<size_t>(N)}, unique, err)) return false;
            prof.cpu_experts_ms += (now_sec() - started) * 1000.0;
            prof.unique_cpu_experts += unique;
        }
        if (n_lane) {
            const double started = now_sec();
            {
                HipDeviceGuard guard(lane_gpu->info.device_id);
                lane_gpu->lane_wait();
            }
            prof.lane_wait_ms += (now_sec() - started) * 1000.0;
        }
        for (int t = 0; t < N; ++t) {
            const auto* y_lane = lane_hits[t] ? row(lane_gpu->batch_.host_io.as<float>(), t, D) : nullptr;
            if (y_lane && cpu[t].count) {
                for (int d = 0; d < D; ++d) cpu[t].out[d] += y_lane[d];
            } else if (y_lane) {
                std::copy_n(y_lane, D, cpu[t].out);
            }
            has_routed[t] = cpu[t].count || y_lane;
        }
        if (n_cpu || n_lane) copy_h2d(b.routed, host_y, static_cast<size_t>(N) * D);

        prof.stages[0].cpu_exp_evals += n_cpu;
        prof.stages[0].vram_exp_hits += n_gpu;
        prof.stages[1].vram_exp_hits += n_lane;
        pending = true;
    }

    if (mode != LogitsMode::None) {
        flush_post();
        const int first = mode == LogitsMode::Last ? N - 1 : 0;
        const int n = N - first;
        const int vocab = static_cast<int>(cfg.vocab_size);
        for (int t = first; t < N; ++t) {
            gpu_hc_pre_rmsnorm(row(h, t, H * D), row(pre, t, H),
                               static_cast<const float*>(engine_.output_norm_.ptr), row(b.x, t, x_stride),
                               H, D, cfg.rms_norm_eps, stream_);
        }
        project(engine_.output_head_, row(b.x, first, x_stride), b.logits, vocab, D, x_stride, vocab, 0, n);
        if (mode == LogitsMode::Argmax) {
            result.argmax.resize(n);
            gpu_logits_argmax(b.logits, n, vocab, b.best, stream_);
            DSV41_HIP_CHECK(hipMemcpyAsync(result.argmax.data(), b.best, static_cast<size_t>(n) * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, stream_));
        } else {
            result.logits.resize(static_cast<size_t>(n) * vocab);
            DSV41_HIP_CHECK(hipMemcpyAsync(result.logits.data(), b.logits, result.logits.size() * sizeof(float),
                                           hipMemcpyDeviceToHost, stream_));
        }
    }
    spin_sync_stream();
    return true;
}

void Dsv41Engine::GpuStage::commit_batch(const BatchTxn& txn, int count) {
    const auto& cfg = engine_.cfg_;
    const int dh = static_cast<int>(cfg.head_dim);
    gpu_batch_window_copy(d_win_kv_.as<float>(), batch_.win_undo, end_layer, cfg.sliding_window, dh,
                           txn.base, txn.size, count, true, stream_);
    // Compressed rows append at absolute group positions. Rejected rows are outside the logical
    // length and are overwritten before use. Ratio-two input pairs are published explicitly.
    if (count > 0) {
        const size_t stride = static_cast<size_t>(engine_.opts_.batch_capacity) * dh;
        for (size_t source = 0; source < d_comp_pair_ck_.size(); ++source) {
            if (!d_comp_pair_ck_[source].data()) continue;
            for (int i = std::max(0, count - 2); i < count; ++i) {
                const int slot = (txn.base + i) % 2;
                gpu_copy_f32(row(d_comp_pair_ck_[source].as<float>(), slot, dh),
                             row(batch_.key + source * stride, i, dh), dh, stream_);
                gpu_copy_f32(row(d_comp_pair_cg_[source].as<float>(), slot, dh),
                             row(batch_.gate + source * stride, i, dh), dh, stream_);
            }
        }
    }
    spin_sync_stream();
}

bool Dsv41Engine::valid_batch(std::span<const int32_t> tokens, std::string* err) const {
    if (!ready_) {
        if (err) *err = "engine is not initialized";
        return false;
    }
    if (tokens.empty() || tokens.size() > static_cast<size_t>(opts_.batch_capacity)) {
        if (err) *err = "token count is out of range for this batch capacity";
        return false;
    }
    if (tokens.size() > static_cast<size_t>(opts_.max_context - pos_)) {
        if (err) *err = "batch would exceed max_context";
        return false;
    }
    for (int32_t id : tokens) {
        if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size) {
            if (err) *err = "token_id out of range: " + std::to_string(id);
            return false;
        }
    }
    return true;
}

bool Dsv41Engine::execute_batch(std::span<const int32_t> tokens, LogitsMode mode, BatchResult& result,
                                VerifyResult* verify, StepProfile* prof, std::string* err,
                                std::vector<float>* last_logits) {
    const int active_k = opts_.experts_per_tok > 0 ? opts_.experts_per_tok
                                                   : static_cast<int>(cfg_.num_experts_per_tok);
    BatchTxn txn{pos_, static_cast<int>(tokens.size()), active_k, tokens,
                 std::vector<BatchRoutes>(cfg_.num_hidden_layers), {}, false};
    auto& front = *stages_[0];
    auto* lane = expert_mode_ ? stages_[1].get() : nullptr;
    StepProfile stats{};
    const double start = now_sec();
    bool committing = false;
    auto rollback = [&] {
        // Complete all queued uses of host and device scratch before restoring the window.
        if (lane) lane->drain();
        HipDeviceGuard guard(front.info.device_id);
        if (txn.window_saved) front.commit_batch(txn, 0);
        if (cfg_.engram.present) comp_history_.resize(txn.base);
        result = {};
    };
    try {
        HipDeviceGuard guard(front.info.device_id);
        if (lane) {
            check_vram_reserve(front);
            HipDeviceGuard lane_guard(lane->info.device_id);
            check_vram_reserve(*lane);
        }
        // Promotions are published per layer inside run_batch, as in the single-token path. They
        // change only the cache placement, never the sequence state that a rollback restores.
        if (!front.run_batch(txn, mode, result, stats, err)) {
            rollback();
            return false;
        }

        int count = txn.size;
        VerifyResult verified{};
        if (verify) {
            count = 1;
            const int32_t eos = static_cast<int32_t>(cfg_.eos_token_id);
            while (count < txn.size && tokens[count - 1] != eos && result.argmax[count - 1] == tokens[count])
                ++count;
            verified.accepted = static_cast<size_t>(count - 1);
            if (tokens[count - 1] != eos) verified.next_bonus = result.argmax[count - 1];
            if (last_logits) {
                const size_t vocab = cfg_.vocab_size;
                last_logits->resize(vocab);
                DSV41_HIP_CHECK(hipMemcpyAsync(last_logits->data(), front.batch_.logits + (count - 1) * vocab,
                                               vocab * sizeof(float), hipMemcpyDeviceToHost, front.stream_));
                front.spin_sync_stream();
            }
        }

        committing = true;
        front.commit_batch(txn, count);
        if (cfg_.engram.present) {
            comp_history_.resize(txn.base + count);
            for (int t = 0; t < count && engram_row_cache_.size() < engram_cache_max_rows_; ++t) {
                auto& pending = txn.engram[t];
                while (!pending.empty() && engram_row_cache_.size() < engram_cache_max_rows_)
                    engram_row_cache_.insert(pending.extract(pending.begin()));
            }
        }
        GpuStage* tiers[] = {&front, lane};
        for (int t = 0; t < count && (route_trace_ || !dyn_score_.empty()); ++t) {
            if (!dyn_score_.empty()) dyn_begin_token();
            for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
                const auto& route = txn.routes[l].token[t];
                if (route_trace_) std::fwrite(route.ids.data(), sizeof(int32_t), active_k, route_trace_);
                if (dyn_score_.empty()) continue;
                dyn_note_use(l, route.ids.data(), active_k);
                int32_t cpu_ids[kRouteSlots], lane_ids[kRouteSlots];
                int n_cpu = 0, n_lane = 0;
                for (int r = 0; r < active_k; ++r) {
                    // Skipped tail experts stay promotion candidates.
                    if (route.tier[r] >= 2) cpu_ids[n_cpu++] = route.ids[r];
                    else if (route.tier[r] == 1) lane_ids[n_lane++] = route.ids[r];
                }
                if (n_cpu) dyn_request(l, cpu_ids, n_cpu, tiers, lane ? 2 : 1, count);
                // DSV41_WIN_DYN_NO_LANE_PROMO (Windows, default off): lane hits stay in the lane, as in step().
                if (n_lane && !front.win_dyn_no_lane_promo_) dyn_request(l, lane_ids, n_lane, tiers, 1, count);
            }
        }
        pos_ += count;
        if (verify) *verify = verified;
        stats.stages[0].wall_ms = (now_sec() - start) * 1000.0;
        stats.stages[0].vram_slots = front.num_vram_experts_;
        stats.stages[0].vram_upload_ms = std::exchange(front.vram_upload_ms_, 0.0);
        if (lane) {
            stats.stages[1].wall_ms = stats.lane_wait_ms;
            stats.stages[1].vram_slots = lane->num_vram_experts_;
            stats.stages[1].vram_upload_ms = std::exchange(lane->vram_upload_ms_, 0.0);
        }
        for (const auto& stage : stats.stages) {
            stats.cpu_exp_evals += stage.cpu_exp_evals;
            stats.vram_exp_hits += stage.vram_exp_hits;
            stats.vram_swaps += stage.vram_swaps;
        }
        stats.total_ms = stats.stages[0].wall_ms;
        stats.gpu_other_ms = std::max(0.0, stats.total_ms - stats.engram_io_ms - stats.cpu_experts_ms);
        if (prof) *prof = stats;
        return true;
    } catch (const HipError& e) {
        if (err) *err = e.what();
        // A device error can leave a partially submitted write or commit.
        shutdown();
        reset();
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        try {
            if (committing) {
                shutdown();
                reset();
            } else {
                rollback();
            }
        } catch (const HipError&) {
            shutdown();
            reset();
        }
    }
    result = {};
    return false;
}

bool Dsv41Engine::step_batch(std::span<const int32_t> tokens, LogitsMode mode, BatchResult& result,
                             StepProfile* prof, std::string* err) {
    result.logits.clear();
    result.argmax.clear();
    if (!valid_batch(tokens, err)) return false;
    if (tokens.size() > 1 && supports_batch())
        return execute_batch(tokens, mode, result, nullptr, prof, err);

    // Keep the original single-token kernels and execution entry point.
    const size_t vocab = cfg_.vocab_size;
    if (mode == LogitsMode::All) result.logits.resize(tokens.size() * vocab);
    if (mode == LogitsMode::Last) result.logits.resize(vocab);
    if (mode == LogitsMode::Argmax) result.argmax.resize(tokens.size());
    auto forward = [&](size_t i, StepProfile* step) {
        const bool logits = mode == LogitsMode::All || (mode == LogitsMode::Last && i + 1 == tokens.size());
        auto* out = logits ? result.logits.data() + (mode == LogitsMode::All ? i * vocab : 0) : nullptr;
        if (mode == LogitsMode::Argmax)
            return advance_token(tokens[i], nullptr, true, step, err, &result.argmax[i]);
        return forward_token(tokens[i], out, logits, step, err);
    };
    if (tokens.size() == 1) return forward(0, prof);
    StepProfile total{};
    for (size_t i = 0; i < tokens.size(); ++i) {
        StepProfile step{};
        if (!forward(i, &step)) return false;
        total.total_ms += step.total_ms;
        total.cpu_experts_ms += step.cpu_experts_ms;
        total.engram_io_ms += step.engram_io_ms;
        total.gpu_other_ms += step.gpu_other_ms;
        total.cpu_exp_evals += step.cpu_exp_evals;
        total.unique_cpu_experts += step.unique_cpu_experts;
        total.vram_exp_hits += step.vram_exp_hits;
        total.vram_swaps += step.vram_swaps;
        total.tail_skipped += step.tail_skipped;
        total.boundary_ms += step.boundary_ms;
        total.boundary_bytes += step.boundary_bytes;
        total.lane_wait_ms += step.lane_wait_ms;
        total.lane_layers += step.lane_layers;
        for (size_t s = 0; s < total.stages.size(); ++s) {
            auto& dst = total.stages[s];
            const auto& src = step.stages[s];
            dst.wall_ms += src.wall_ms;
            dst.vram_upload_ms += src.vram_upload_ms;
            dst.vram_exp_hits += src.vram_exp_hits;
            dst.cpu_exp_evals += src.cpu_exp_evals;
            dst.vram_swaps += src.vram_swaps;
            dst.vram_slots = src.vram_slots;
        }
    }
    if (prof) *prof = total;
    return true;
}

bool Dsv41Engine::verify_batch(int32_t bonus, std::span<const int32_t> draft, VerifyResult& result,
                               StepProfile* prof, std::string* err, std::vector<float>* last_logits) {
    result = {};
    if (draft.size() >= static_cast<size_t>(opts_.batch_capacity)) {
        if (err) *err = "bonus and draft exceed batch capacity";
        return false;
    }
    std::array<int32_t, kMaxTokenBatch> ids{};
    ids[0] = bonus;
    std::copy(draft.begin(), draft.end(), ids.begin() + 1);
    const std::span<const int32_t> tokens(ids.data(), draft.size() + 1);
    if (!valid_batch(tokens, err)) return false;
    if (draft.empty()) {
        const bool get_bonus = static_cast<uint32_t>(bonus) != cfg_.eos_token_id;
        if (last_logits) last_logits->resize(cfg_.vocab_size);
        return advance_token(bonus, last_logits ? last_logits->data() : nullptr, get_bonus || last_logits,
                             prof, err, get_bonus ? &result.next_bonus : nullptr);
    }
    if (!supports_batch()) {
        if (err) *err = "speculative batches require a single compute stage";
        return false;
    }
    BatchResult output;
    return execute_batch(tokens, LogitsMode::Argmax, output, &result, prof, err, last_logits);
}

} // namespace dsv41
