// --autotune and --reproducible for the prefill of qwen4exp (prefill_tune.hpp): each group of products is timed over up
// to 8 real layers, spread from the first to the last, with the kernels a batch would run, input conversion included.
// The choice lands in prefill_mode_ before the first session; decode is not touched.
#include "impl.hpp"

#include <rdna4/kernels/gguf_rows.hpp>
#include <rdna4/runtime/autotune_timer.hpp>

#include <cstdio>
#include <cstring>

namespace qx {
bool EngineImpl::autotune_reproducible() const { return opt_.autotune && opt_.autotune->reproducible; }

void EngineImpl::tune_prefill() {
    using namespace rdna4;
    AutotuneSession tune(*opt_.autotune);
    const auto overrides = prefill_overrides_from_env();
    const PrefillMode from_env = prefill_mode_;
    const int E = c_.E, top = c_.top, routes = top + 1;
    // A batch as the prefill runs it, but no larger than 512 rows: enough work for the WMMA units, little memory.
    const int M = opt_.batch ? std::min(opt_.batch, 512) : 0;
    const bool e256 = E % 256 == 0;
    const std::string no_batch = !M ? "no room for prompt batches (--batch or VRAM)" : !e256 ? "the width is not a multiple of 256" : "";
    const auto s = stream_;

    // Layers of the trunk that each group can time. The draft layer runs like them and takes the same choice.
    const auto mixer8 = [&](const Mixer& m) { return c_.low_rank == 256 && !m.up.columns && e256 && E <= 8192; };
    std::vector<const void*> dense_layers, mixer_layers;
    for (int l = 0; l < c_.layers; ++l) {
        const auto& y = layers_[std::size_t(l)];
        dense_layers.push_back(&y);
        if (mixer8(y.block) || mixer8(y.moe)) mixer_layers.push_back(&y);
    }
    // Experts: a fixed set of routes over those of the layer in VRAM, the same for both kernels.
    struct ExpertLayer {
        const Layer* y = nullptr;
        int layer = 0;
        std::vector<int> order;
        std::vector<Tile> tiles16, tiles8;
        int* d_order = nullptr;
        Tile *d_tiles16 = nullptr, *d_tiles8 = nullptr;
    };
    std::vector<ExpertLayer> expert_layers;
    std::string signature; // Formats of the experts.
    for (int l = 0; l < c_.layers; ++l) {
        for (const char* name : {"ffn_gate_exps.weight", "ffn_down_exps.weight"}) {
            const std::string type(rdna4::kernels::row_format(weights_.layer(l, name).type).name);
            if (signature.find(type) == std::string::npos) signature += (signature.empty() ? "" : "+") + type;
        }
        if (fp8_experts(layers_[std::size_t(l)].experts)) expert_layers.push_back({&layers_[std::size_t(l)], l});
    }
    {
        std::vector<const void*> all;
        for (auto& x : expert_layers) all.push_back(&x);
        const auto spread = runtime::spread_layers(all, 8);
        std::vector<ExpertLayer> kept;
        for (const void* p : spread) kept.push_back(std::move(*static_cast<ExpertLayer*>(const_cast<void*>(p))));
        expert_layers = std::move(kept);
    }
    const bool fp8_formats = !expert_layers.empty();
    for (auto& x : expert_layers) {
        std::vector<int> vram;
        for (int e = 0; e < c_.experts; ++e)
            if (cache_->slot({x.layer, e}) >= 0) vram.push_back(e);
        if (!M || int(vram.size()) < top) continue; // Nothing to time there.
        // Route k of row m picks vram[(m * top + k) % n]: distinct within a row, spread evenly over the experts.
        std::vector<int> at(std::size_t(c_.experts) + 1);
        const auto pick = [&](int m, int k) { return vram[std::size_t(m * top + k) % vram.size()]; };
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < top; ++k) ++at[std::size_t(pick(m, k)) + 1];
        for (int e = 0; e < c_.experts; ++e) at[std::size_t(e) + 1] += at[std::size_t(e)];
        const auto first = at;
        x.order.assign(std::size_t(M) * routes, 0);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < top; ++k) x.order[std::size_t(at[std::size_t(pick(m, k))]++)] = m * routes + k;
        for (int m = 0; m < M; ++m) x.order[std::size_t(M) * top + m] = m * routes + top;
        for (auto [tiles, rows] : {std::pair{&x.tiles16, kTileRows}, {&x.tiles8, 128}}) {
            const auto tile = [&, tiles = tiles, rows = rows](std::uint64_t record, int from, int count) {
                for (int i = 0; i < count; i += rows) tiles->push_back({record, from + i, std::min(rows, count - i)});
            };
            for (const int e : vram)
                if (const int n = first[std::size_t(e) + 1] - first[std::size_t(e)]) tile(slot_address(x.layer, cache_->slot({x.layer, e})), first[std::size_t(e)], n);
            tile(0, M * top, M);
        }
    }
    std::erase_if(expert_layers, [](const ExpertLayer& x) { return x.order.empty(); });

    // Scratch for the timings: made at the first measurement, so that a cached choice, a single candidate or --autotune off
    // allocate nothing, and freed before any session. It holds inputs and outputs only; no weight is written.
    struct Scratch {
        void* base = nullptr;
        ~Scratch() {
            if (base) (void)hipFree(base);
        }
    } scratch;
    std::uint16_t *h16 = nullptr, *mid16 = nullptr, *n16 = nullptr, *mix_h = nullptr, *low16 = nullptr, *act = nullptr, *rows16 = nullptr;
    float *y = nullptr, *x = nullptr, *b = nullptr, *spread[2]{}, *low = nullptr;
    EightRows int8_rows{}, fp8_rows{};
    enum class Room { kNone, kReady, kFailed } room = Room::kNone;
    const auto prepare = [&] {
        if (room != Room::kNone) return room == Room::kReady;
        try {
            int most = E;
            for (int l = 0; l < c_.layers; ++l) {
                const auto& w = layers_[std::size_t(l)];
                for (const Mat8* m : {&w.qkvz, &w.q, &w.out}) most = std::max(most, m->rows);
            }
            const auto R = std::size_t(M), W = std::size_t(std::max(c_.inner, c_.heads * kHeadDim)), rank = std::size_t(c_.low_rank);
            PrefillMode widest;
            const Bytes eight = eight_rows(c_, M, widest, nullptr, nullptr, nullptr), low8 = align_up(R * 320, 256) + align_up(R * 4, 256);
            Bytes at = 0;
            std::vector<std::pair<void**, Bytes>> parts;
            const auto take = [&](auto*& p, Bytes bytes) {
                parts.emplace_back(reinterpret_cast<void**>(&p), at);
                at += align_up(std::max<Bytes>(bytes, 1), 256);
            };
            std::uint8_t *eight_at = nullptr, *low8_at = nullptr;
            take(h16, R * E * 2);
            take(mid16, R * W * 2);
            take(n16, R * kStreams * E * 2);
            take(mix_h, R * E * 2);
            take(low16, R * rank * 2);
            take(act, R * routes * std::size_t(c_.ff) * 2);
            take(rows16, R * routes * E * 2);
            take(y, R * std::size_t(most) * 4);
            take(x, R * kStreams * E * 4);
            take(b, R * E * 4);
            take(spread[0], R * kStreams * kStreams * 4);
            take(spread[1], R * kStreams * kStreams * 4);
            take(low, kStreams * R * rank * 4);
            take(eight_at, eight);
            take(low8_at, low8);
            std::vector<std::pair<ExpertLayer*, Bytes>> lists;
            for (auto& l : expert_layers) {
                take(l.d_order, l.order.size() * sizeof(int));
                take(l.d_tiles16, l.tiles16.size() * sizeof(Tile));
                take(l.d_tiles8, l.tiles8.size() * sizeof(Tile));
            }
            ok(hipMalloc(&scratch.base, at), "autotune scratch");
            auto* base = static_cast<std::uint8_t*>(scratch.base);
            for (auto [p, offset] : parts) *p = base + offset;
            ok(hipMemsetAsync(base, 0, at, s), "clear the autotune scratch");
            // Defined inputs of a usual size: FP16 0.0625 for the rows, the same in FP32 for the streams of the mixers.
            for (auto [p, values] : {std::pair{h16, R * E}, {mid16, R * W}})
                ok(hipMemsetD16Async(reinterpret_cast<hipDeviceptr_t>(p), 0x2c00, values, s), "fill the autotune inputs");
            ok(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(x), 0x3d800000, R * kStreams * E, s), "fill the autotune inputs");
            PrefillMode int8_mode, fp8_mode;
            fp8_mode.int8 = false;
            eight_rows(c_, M, int8_mode, eight_at, low8_at, &int8_rows);
            eight_rows(c_, M, fp8_mode, eight_at, low8_at, &fp8_rows);
            for (auto& l : expert_layers) {
                ok(hipMemcpyAsync(l.d_order, l.order.data(), l.order.size() * sizeof(int), hipMemcpyHostToDevice, s), "autotune routes");
                ok(hipMemcpyAsync(l.d_tiles16, l.tiles16.data(), l.tiles16.size() * sizeof(Tile), hipMemcpyHostToDevice, s), "autotune routes");
                ok(hipMemcpyAsync(l.d_tiles8, l.tiles8.data(), l.tiles8.size() * sizeof(Tile), hipMemcpyHostToDevice, s), "autotune routes");
            }
            ok(hipStreamSynchronize(s), "autotune scratch");
            room = Room::kReady;
        } catch (const std::exception& e) {
            (void)hipGetLastError(); // A failed allocation is not an error of the next launch.
            std::fprintf(stderr, "[autotune] qwen4exp: no room to time the prefill kernels (%s); defaults kept\n", e.what());
            room = Room::kFailed;
        }
        return room == Room::kReady;
    };

    // The dense products of a layer: the input conversion once for q / qkvz and once for out, as batch() does.
    const auto dense = [&](const Layer& w, std::string_view id) {
        const bool eight = id != "fp16_wmma", i8 = id == "int8_wmma";
        const auto& v = i8 ? int8_rows : fp8_rows;
        const auto product = [&](const Mat8& m, const std::uint16_t* in, int K, bool mid) {
            if (!eight || m.columns) return launch_gemm(s, m, in, y, M, K);
            if (i8) {
                Int8Rows8 r = mid ? v.mid_int8 : v.h_int8;
                r.k = K;
                launch_gemm_i8(s, m, r, y, m.rows, M, K);
            } else {
                Fp8Rows r = mid ? v.mid : v.h;
                r.k = K;
                launch_gemm8(s, m, r, y, m.rows, M, K);
            }
        };
        const auto rows = [&](const std::uint16_t* in, int K, bool mid) {
            if (i8) {
                Int8Rows8 r = mid ? v.mid_int8 : v.h_int8;
                r.k = K;
                launch_i8_rows(s, in, K, r, M);
            } else {
                Fp8Rows r = mid ? v.mid : v.h;
                r.k = K;
                launch_fp8_rows(s, in, K, r, M);
            }
        };
        const auto l = std::size_t(&w - layers_.data());
        const bool linear = c_.linear[l];
        if (linear ? w.qkvz_raw.empty() : w.q_raw.empty()) {
            if (eight) rows(h16, E, false);
            product(linear ? w.qkvz : w.q, h16, E, false);
        }
        const int inner = linear ? c_.inner : c_.heads * kHeadDim;
        const bool out8 = eight && inner % 256 == 0;
        if (out8) rows(mid16, inner, true);
        if (out8) product(w.out, mid16, inner, true);
        else launch_gemm(s, w.out, mid16, y, M, inner);
    };
    // Both mixers of a layer, each in FP8 where the batch would run it so.
    const auto mixers = [&](const Layer& w, bool fp8) {
        for (const Mixer* m : {&w.block, &w.moe}) {
            const auto rank = std::size_t(c_.low_rank), width = std::size_t(kStreams) * E;
            const Mat8 down{m->down.q, m->down.d, c_.low_rank}, inject{m->down.q + rank * width, m->down.d + rank * width / 32, kStreams};
            const bool e8 = fp8 && mixer8(*m);
            if (e8) launch_wide_mix_in8(s, x, b, m->gamma, inject, spread[0], spread[1], n16, fp8_rows.n, M, E, c_.eps);
            else launch_wide_mix_in(s, x, b, m->gamma, inject, spread[0], spread[1], n16, M, E, c_.eps);
            if (e8) launch_wide_mix8(s, down, m->up, fp8_rows.n, low, fp8_rows.low, n16, mix_h, M, E);
            else launch_wide_mix(s, down, m->up, n16, low, low16, mix_h, M, E);
        }
    };
    const auto experts = [&](const ExpertLayer& l, bool fp8) {
        const auto& ex = l.y->experts;
        if (fp8) {
            const int n = int(l.tiles8.size());
            launch_fp8_rows(s, h16, E, fp8_rows.h, M);
            launch_experts_up8(s, ex, l.d_tiles8, n, 128, l.d_order, fp8_rows.h, act, E);
            launch_fp8_routes(s, l.d_tiles8, n, l.d_order, act, fp8_rows.act);
            launch_experts_down8(s, ex, l.d_tiles8, n, 128, l.d_order, fp8_rows.act, rows16, E);
        } else {
            const int n = int(l.tiles16.size());
            launch_wide_experts_up(s, ex, l.d_tiles16, n, l.d_order, h16, act, E);
            launch_wide_experts_down(s, ex, l.d_tiles16, n, l.d_order, act, rows16, E);
        }
    };

    std::vector<const void*> expert_list;
    for (const auto& l : expert_layers) expert_list.push_back(&l);
    const auto timed_dense = runtime::spread_layers(dense_layers, 8), timed_mixers = runtime::spread_layers(mixer_layers, 8);
    struct Group {
        PrefillGroup group;
        OpKind op;
        std::string sig, input;
        std::uint32_t n, k;
        std::string refused;
        std::span<const void* const> layers;
    };
    const Group groups[] = {
        {PrefillGroup::Dense, OpKind::Prefill, "Q8_0", "f16", std::uint32_t(E), std::uint32_t(E), no_batch, timed_dense},
        {PrefillGroup::Mixer, OpKind::Prefill, "Q8_0", "f32", std::uint32_t(c_.low_rank), std::uint32_t(kStreams * E),
         !no_batch.empty() ? no_batch : mixer_layers.empty() ? "no mixer with Q8_0 up rows and a rank of 256" : "", timed_mixers},
        {PrefillGroup::Experts, OpKind::MoeExpert, signature, "f16", std::uint32_t(c_.ff), std::uint32_t(E),
         !no_batch.empty() ? no_batch : !fp8_formats ? "no FP8 kernel for these expert formats" : "",
         expert_list},
    };
    for (const auto& g : groups) {
        const auto candidates = prefill_candidates(g.group, from_env, g.refused);
        const KernelShapeKey key{"qwen4exp", g.op, g.sig, std::uint32_t(M), g.n, g.k, g.input, "f32"};
        const auto measure = [&](const KernelCandidate& k, unsigned warmup, unsigned timed) {
            // Not measured (no layer to time, or no room): the default stays.
            if (g.layers.empty() || !prepare()) return std::vector<double>{};
            return runtime::time_layers_hip(s, g.layers, warmup, timed, [&](const void* p) {
                switch (g.group) {
                case PrefillGroup::Dense: dense(*static_cast<const Layer*>(p), k.id); break;
                case PrefillGroup::Mixer: mixers(*static_cast<const Layer*>(p), k.id == "fp8_wmma"); break;
                case PrefillGroup::Experts: experts(*static_cast<const ExpertLayer*>(p), k.id == "fp8_experts"); break;
                }
            });
        };
        const auto d = tune.select(key, candidates, measure, overrides.of(g.group));
        apply_prefill_choice(prefill_mode_, g.group, d.selected_id);
    }
    if (tune.reproducible()) bit_exact_prefill(prefill_mode_);
    // Eight-bit rows only where some group kept them: the same buffers as before, or fewer.
    if (!prefill_mode_.dense8) prefill_mode_.int8 = false;
    ok(hipStreamSynchronize(s), "time the prefill kernels");
    if (tune.measuring())
        std::fprintf(stderr, "[autotune] qwen4exp prefill: dense %s, mixers %s, experts %s%s\n",
                     !prefill_mode_.dense8 ? "fp16_wmma" : prefill_mode_.int8 ? "int8_wmma" : "fp8_wmma", prefill_mode_.fp8 ? "fp8_wmma" : "fp16_wmma",
                     prefill_mode_.fp8_experts ? "fp8_experts" : "fp16_experts", tune.reproducible() ? " (--reproducible)" : "");
    tune.save();
}
} // namespace qx
