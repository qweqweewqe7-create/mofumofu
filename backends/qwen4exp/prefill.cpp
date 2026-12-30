// Long inputs. A batch of tokens goes through a layer at a time: matrices run on the WMMA units, and tokens that picked the
// same expert share its weights. The host sorts the routes of each layer, so it sees which experts the batch needs.
#include "impl.hpp"

#include <rdna4/runtime/image_batch.hpp>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace qx {
PrefillMode prefill_mode_from_env() {
    PrefillMode m;
    const auto off = [](const char* name) {
        const char* v = std::getenv(name);
        return v && std::string_view(v) == "0";
    };
    m.fast = !off("MOFU_QWEN4_FAST_PREFILL");
    m.fp8 = !off("MOFU_QWEN4_FP8");
    m.int8 = m.fp8 && !off("MOFU_QWEN4_INT8");
    m.fp8_experts = m.fp8 && !off("MOFU_QWEN4_FP8_EXPERTS");
    return m;
}

// Places the buffers for `rows` tokens. Without a base it only counts the bytes.
Bytes EngineImpl::Batch::place(const Config& c, int count, int tap_width, const PrefillMode& mode, std::uint8_t* base) {
    rows = count;
    Bytes at = 0;
    const auto take = [&](auto*& p, std::size_t values) {
        using T = std::remove_reference_t<decltype(*p)>;
        p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += align_up(values * sizeof(T), 256);
    };
    const auto M = std::size_t(count), M_pad = align_up(M, std::size_t(16)), E = std::size_t(c.E), routes = std::size_t(c.top + 1);
    take(tokens, M);
    take(rope, M + 4);
    take(steps, M / kAttend + 1);
    take(x, M * kStreams * E);
    take(b, M * E);
    take(taps, std::min(M, std::size_t(kTapCells)) * std::size_t(tap_width));
    for (auto& p : spread) take(p, M * kStreams * kStreams);
    take(low, kStreams * M * std::size_t(c.low_rank));
    take(low16, M * std::size_t(c.low_rank));
    take(n, M * kStreams * E);
    take(h, M * E);
    take(mid, M * std::size_t(std::max(c.inner, c.heads * kHeadDim)));
    take(ids, M * std::size_t(c.top));
    take(weights, M * routes);
    take(order, M * routes);
    take(tiles, M * routes / kTileRows + std::size_t(c.experts) + 2);
    // The parts of a layer use the rest one after another.
    const Bytes shared = at;
    Bytes end = at;
    const auto part = [&](auto&&... f) {
        at = shared;
        (f(), ...);
        end = std::max(end, at);
    };
    part([&] { take(up, M * kStreams * E); });
    part([&] { take(wide, M * std::size_t(c.channels() + c.inner)); }, [&] { take(gates, M * std::size_t(2 * c.linear_heads)); },
         [&] { take(convolved, M_pad * std::size_t(c.channels() + c.inner)); });
    part([&] { take(queries, M * std::size_t(2 * c.heads * kHeadDim)); }, [&] { take(q, M * std::size_t(c.heads * kHeadDim)); },
         [&] { take(k, M * kKvHeads * kHeadDim); }, [&] { take(v, M * kKvHeads * kHeadDim); }, [&] { take(index_k, M * kIndexDim); },
         [&] { take(index_q, M * kIndexHeads * kIndexDim); },
         [&] { take(partial, attn_scratch(std::min(count, kAttend), c.heads, 1)); });
    part([&] { take(logits, M * std::size_t(c.experts + 1)); });
    part([&] { take(act, M * routes * std::size_t(c.ff)); }, [&] { take(expert_rows, M * routes * E); });
    part([&] { take(key, M * kStreams * E); }, [&] { take(value, M * E); }, [&] { take(rows16, M * E); }, [&] { take(ngram, M * kStreams * (E + 1)); });
    at = end;
    eight = low8 = nullptr;
    if (mode.eight()) {
        const Bytes room = eight_rows(c, count, mode, nullptr, nullptr, nullptr), low_room = align_up(M * 320, 256) + align_up(M * 4, 256);
        eight = base ? base + at : nullptr;
        at += room;
        low8 = base ? base + at : nullptr;
        at += low_room;
        end = at;
    }
    return end;
}
Bytes EngineImpl::eight_rows(const Config& c, int rows, const PrefillMode& mode, std::uint8_t* base, std::uint8_t* low, EightRows* out) {
    const bool int8 = mode.int8;
    const auto R = std::size_t(rows), routes = R * std::size_t(c.top + 1);
    // Codes [rows][k + 64] (the stride keeps rows off the same cache sets), then the scales.
    const auto bytes = [](std::size_t n, int k, int block) { return align_up(n * std::size_t(k + 64), 256) + align_up(n * std::size_t(k / block) * 4, 256); };
    const auto view = [](std::uint8_t* at, std::size_t n, int k) {
        return Fp8Rows{at, at ? reinterpret_cast<float*>(at + align_up(n * std::size_t(k + 64), 256)) : nullptr, k + 64, k};
    };
    const int E = c.E, W = std::max(c.inner, c.heads * kHeadDim), block = int8 ? 32 : 256;
    const Bytes n_bytes = bytes(R, kStreams * E, 256), h_bytes = bytes(R, E, block), rest = std::max(bytes(R, W, block), bytes(routes, c.ff, 256));
    if (out && base) {
        out->n = view(base, R, kStreams * E);
        out->h = view(base, R, E);
        out->mid = view(base + h_bytes, R, W);
        out->act = view(base + h_bytes, routes, c.ff);
        out->low = {low, low ? reinterpret_cast<float*>(low + align_up(R * 320, 256)) : nullptr, 320, 256};
        const auto int8_view = [&](std::uint8_t* at, int k) { return Int8Rows8{reinterpret_cast<std::int8_t*>(at), reinterpret_cast<float*>(at + align_up(R * std::size_t(k + 64), 256)), k + 64, k}; };
        out->h_int8 = int8_view(base, E);
        out->mid_int8 = int8_view(base + h_bytes, W);
    }
    return std::max(n_bytes, h_bytes + rest);
}

// Takes slots of the expert cache for a batch. The GPU is idle.
void EngineImpl::borrow(int rows) {
    place_experts(true);
    const auto record = layers_[std::size_t(std::find_if(layers_.begin(), layers_.end(), [&](auto& y) { return y.kind == lend_class_; }) - layers_.begin())].record;
    const Bytes need = batch_bytes(rows);
    if (need > Bytes(lend_slots_) * record) throw std::runtime_error("batch exceeds reserved VRAM");
    lent_ = int((need + record - 1) / record);
    std::vector<ExpertCache::Place> leaving;
    cache_->lend(lend_class_, lent_, [&](const ExpertCache::Place& p) {
        if (split_) leaving.push_back(p);
        else patch(p.key, home(p.key));
    });
    clear_lent(leaving);
    send_patches();
    auto* at = lend_at_ + batch_.place(c_, rows, blocks() ? block_.width() : 0, prefill_mode_, lend_at_);
    eight_ = {};
    if (batch_.eight) eight_rows(c_, rows, prefill_mode_, batch_.eight, batch_.low8, &eight_);
    chunk_bytes_ = chunk_experts(rows) * largest_record_;
    for (auto& chunk : chunks_) {
        chunk.at = at;
        chunk.held = false;
        at += chunk_bytes_;
    }
    ahead_.clear();
}
// Puts the experts the input used most into the borrowed slots.
void EngineImpl::give_back() {
    ok(hipStreamSynchronize(copies_), "expert upload");
    const auto places = cache_->refill(lend_class_, lent_);
    if (split_) fill_lent(places);
    else
        for (const auto& p : places) load_slot(p);
    if (!loading_.empty()) ok(hipEventRecord(copied_, copies_), "expert upload");
    lent_ = 0;
}
// Splits experts of a layer over the next chunks of the ring.
std::vector<EngineImpl::Fill> EngineImpl::plan_fills(int layer, std::vector<int> experts) {
    std::sort(experts.begin(), experts.end());
    const auto each = std::ptrdiff_t(per_chunk(layer));
    std::vector<Fill> fills;
    for (auto at = experts.begin(); at != experts.end();) {
        const auto end = at + std::min(each, experts.end() - at);
        fills.push_back({next_chunk_, {at, end}});
        next_chunk_ = (next_chunk_ + 1) % kChunks;
        at = end;
    }
    return fills;
}
// Copies the experts once the GPU is done with what the chunk held before. Neighbours go in one copy.
void EngineImpl::fill(int layer, const Fill& f) {
    auto& chunk = chunks_[f.chunk];
    const Bytes record = layers_[std::size_t(layer)].record;
    if (hipEventQuery(chunk.used) != hipSuccess) ok(hipStreamWaitEvent(copies_, chunk.used, 0), "expert upload");
    if (split_) fill_split(layer, f);
    else for (std::size_t i = 0, n; i < f.experts.size(); i += n) {
        for (n = 1; i + n < f.experts.size() && f.experts[i + n] == f.experts[i] + int(n);) ++n;
        ok(hipMemcpyAsync(chunk.at + i * record, record_of({layer, f.experts[i]}), n * record, hipMemcpyHostToDevice, copies_), "expert upload");
    }
    ok(hipEventRecord(chunk.filled, copies_), "expert upload");
    chunk.held = true;
}
// Experts a layer will probably need, before its router has run. A large batch uses nearly all of them.
void EngineImpl::fetch_ahead(int layer, int rows) {
    std::vector<std::pair<float, int>> missing;
    for (int e = 0; e < c_.experts; ++e)
        if (const Key k{layer, e}; cache_->slot(k) < 0) missing.emplace_back(cache_->rank(k), e);
    const auto room = std::min({missing.size(), std::size_t(kChunks) * per_chunk(layer), std::size_t(rows / 8)});
    std::partial_sort(missing.begin(), missing.begin() + std::ptrdiff_t(room), missing.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::vector<int> list;
    for (std::size_t i = 0; i < room; ++i) list.push_back(missing[i].second);
    ahead_ = plan_fills(layer, std::move(list));
    for (const auto& f : ahead_) fill(layer, f);
}

void EngineImpl::batch_mix(const Mixer& m, float* x, const float* b, int M) {
    const auto rank = std::size_t(c_.low_rank), width = std::size_t(kStreams) * c_.E;
    const Mat8 down{m.down.q, m.down.d, c_.low_rank}, inject{m.down.q + rank * width, m.down.d + rank * width / 32, kStreams};
    const bool eight = prefill_mode_.fp8 && eight_.n.q && c_.low_rank == 256 && !m.up.columns && c_.E % 256 == 0 && c_.E <= 8192;
    if (eight) launch_wide_mix_in8(stream_, x, b, m.gamma, inject, batch_.spread[0], batch_.spread[1], batch_.n, eight_.n, M, c_.E, c_.eps);
    else launch_wide_mix_in(stream_, x, b, m.gamma, inject, batch_.spread[0], batch_.spread[1], batch_.n, M, c_.E, c_.eps);
    std::swap(batch_.spread[0], batch_.spread[1]);
    mark("batch mix in");
    if (eight) launch_wide_mix8(stream_, down, m.up, eight_.n, batch_.low, eight_.low, batch_.n, batch_.h, M, c_.E);
    else launch_wide_mix(stream_, down, m.up, batch_.n, batch_.low, batch_.low16, batch_.h, M, c_.E);
    mark("batch mix");
}
void EngineImpl::quantize_rows(const uint16_t* x, int M, int K, bool mid) {
    if (prefill_mode_.int8) {
        Int8Rows8 v = mid ? eight_.mid_int8 : eight_.h_int8;
        v.k = K;
        launch_i8_rows(stream_, x, K, v, M);
    } else {
        Fp8Rows v = mid ? eight_.mid : eight_.h;
        v.k = K;
        launch_fp8_rows(stream_, x, K, v, M);
    }
}
void EngineImpl::batch_product(const Mat8& w, const uint16_t* x, float* y, int M, int K, bool eight) {
    if (!eight || w.columns) return launch_gemm(stream_, w, x, y, M, K);
    const bool mid = x == batch_.mid;
    if (prefill_mode_.int8) {
        Int8Rows8 v = mid ? eight_.mid_int8 : eight_.h_int8;
        v.k = K;
        launch_gemm_i8(stream_, w, v, y, w.rows, M, K);
    } else {
        Fp8Rows v = mid ? eight_.mid : eight_.h;
        v.k = K;
        launch_gemm8(stream_, w, v, y, w.rows, M, K);
    }
}
// Attention of M rows. `steps` hold the position of every kAttend-th row.
void EngineImpl::batch_attention(const Layer& y, int pos, int M) {
    auto& w = batch_;
    const auto s = stream_;
    const bool pick = pos + M > kPicked * kPool;
    const bool dense8 = prefill_mode_.fp8 && eight_.h.q && c_.E % 256 == 0;
    if (y.q_raw.empty()) batch_product(y.q, w.h, w.queries, M, c_.E, dense8);
    else raw_product(y.q_raw, w.h, w.queries, M, c_.E);
    launch_gemm(s, y.k, w.h, w.k, M, c_.E);
    launch_gemm(s, y.v, w.h, w.v, M, c_.E);
    launch_gemm(s, y.index_k, w.h, w.index_k, M, c_.E);
    if (pick) launch_gemm(s, y.index_q, w.h, w.index_q, M, c_.E);
    mark("batch attn qkv");
    launch_attn_store(s, y.attention, w.steps, w.rope + 3, w.queries, w.k, w.v, w.index_k, pick ? w.index_q : nullptr, w.q, M, c_.heads, c_.eps);
    mark("batch attn store");
    const auto width = std::size_t(c_.heads) * kHeadDim;
    for (int first = 0; first < M; first += kAttend) {
        const int count = std::min(kAttend, M - first), end = pos + first + count;
        const auto* step = w.steps + first / kAttend;
        int chunks = (end + kChunkPools * kPool - 1) / (kChunkPools * kPool);
        const int* list = nullptr;
        if (end / kPool > kPicked) {
            launch_pools(s, y.attention, step, w.index_q + std::size_t(first) * kIndexHeads * kIndexDim, batch_score_, batch_list_, count, end, nullptr, [&] { mark("batch attn pool scores"); });
            list = batch_list_;
            chunks = kListed / kChunkPools;
            mark("batch attn pools");
        }
        launch_attn(s, y.attention, step, w.q + std::size_t(first) * width, list, w.queries + std::size_t(first) * 2 * width, w.partial, nullptr,
                    w.mid + std::size_t(first) * width, count, c_.heads, chunks, kListed / kChunkPools);
        mark("batch attn");
    }
}
void EngineImpl::batch_experts(int l, int M) {
    const auto& y = layers_[std::size_t(l)];
    auto& w = batch_;
    const auto s = stream_;
    const int top = c_.top;
    launch_gemm16(s, y.router, c_.experts + 1, w.h, w.logits, M, c_.E);
    launch_wide_routes(s, w.logits, w.ids, w.weights, M, c_.experts, top);
    // FP8 experts take tiles of 128 routes, so their weights are expanded half as often.
    const bool eight = prefill_mode_.fp8_experts && eight_.h.q && fp8_experts(y.experts) && c_.E % 256 == 0;
    const int tile_rows = eight ? 128 : kTileRows;
    if (eight) launch_fp8_rows(s, w.h, c_.E, eight_.h, M);
    mark("batch router");
    auto& host = *batch_host_;
    rdna4::runtime::copy_pinned(host.ids.device<int>(), w.ids, align_up(std::size_t(M) * top * sizeof(int), 16), hipMemcpyDeviceToHost, s);
    done_.arm(s);
    ok(done_.wait(s), "prefill");

    const auto* ids = host.ids.host<int>();
    auto& at = host.at;
    std::fill(at.begin(), at.end(), 0);
    for (int i = 0; i < M * top; ++i) {
        if (ids[i] < 0 || ids[i] >= c_.experts) throw std::runtime_error("the router returned an unknown expert");
        ++at[std::size_t(ids[i]) + 1];
    }
    const float weight = std::min(1.0f, 128.0f / float(M));
    auto fills = std::move(ahead_);
    ahead_.clear();
    std::vector<bool> fetched(std::size_t(c_.experts));
    for (const auto& f : fills)
        for (const int e : f.experts) fetched[std::size_t(e)] = true;
    std::vector<int> late;
    for (int e = 0; e < c_.experts; ++e) {
        const int uses = at[std::size_t(e) + 1];
        if (!uses) continue;
        const Key key{l, e};
        cache_->use(key, stats_.steps, weight * float(uses));
        count_uses(key, float(uses));
        stats_.batch_routes += std::uint64_t(uses);
        if (cache_->slot(key) >= 0) {
            stats_.batch_hits += std::uint64_t(uses);
            continue;
        }
        ++stats_.batch_reads;
        if (!fetched[std::size_t(e)]) late.push_back(e);
    }
    std::size_t sent = fills.size();
    for (auto& f : plan_fills(l, std::move(late))) fills.push_back(std::move(f));
    const auto send = [&] {
        for (; sent < fills.size() && !chunks_[fills[sent].chunk].held; ++sent) fill(l, fills[sent]);
    };
    send();

    // Routes sorted by expert, in tiles of tile_rows. First those that need no copy.
    auto* order = host.order.host<int>();
    auto* tiles = host.tiles.host<Tile>();
    int count = 0;
    const auto tile = [&](std::uint64_t record, int first, int rows) {
        for (int i = 0; i < rows; i += tile_rows) tiles[count++] = {record, first + i, std::min(tile_rows, rows - i)};
    };
    for (int e = 0; e < c_.experts; ++e) at[std::size_t(e) + 1] += at[std::size_t(e)];
    const auto rows = [&](int e) { return at[std::size_t(e) + 1] - at[std::size_t(e)]; };
    for (int e = 0; e < c_.experts; ++e)
        if (const int slot = cache_->slot({l, e}); slot >= 0) tile(slot_address(l, slot), at[std::size_t(e)], rows(e));
    tile(0, M * top, M);
    std::vector<int> ends{count}; // Of the tiles that need no copy, then those of each fill.
    for (const auto& f : fills) {
        for (std::size_t i = 0; i < f.experts.size(); ++i)
            tile(reinterpret_cast<std::uint64_t>(chunks_[f.chunk].at + i * y.record), at[std::size_t(f.experts[i])], rows(f.experts[i]));
        ends.push_back(count);
    }
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < top; ++k) order[at[std::size_t(ids[m * top + k])]++] = m * (top + 1) + k;
    for (int m = 0; m < M; ++m) order[M * top + m] = m * (top + 1) + top;
    rdna4::runtime::copy_pinned(w.order, host.order.device<int>(), align_up(std::size_t(M) * (top + 1) * sizeof(int), 16), hipMemcpyHostToDevice, s);
    rdna4::runtime::copy_pinned(w.tiles, host.tiles.device<Tile>(), align_up(std::size_t(count) * sizeof(Tile), 16), hipMemcpyHostToDevice, s);
    mark("batch routes");
    const auto run = [&](int first, int n) {
        if (!n) return;
        if (eight) launch_experts_up8(s, y.experts, w.tiles + first, n, tile_rows, w.order, eight_.h, w.act, c_.E);
        else launch_wide_experts_up(s, y.experts, w.tiles + first, n, w.order, w.h, w.act, c_.E);
        mark("batch experts up");
        if (eight) {
            launch_fp8_routes(s, w.tiles + first, n, w.order, w.act, eight_.act);
            launch_experts_down8(s, y.experts, w.tiles + first, n, tile_rows, w.order, eight_.act, w.expert_rows, c_.E);
        } else launch_wide_experts_down(s, y.experts, w.tiles + first, n, w.order, w.act, w.expert_rows, c_.E);
        mark("batch experts down");
    };
    run(0, ends[0]);
    for (std::size_t i = 0; i < fills.size(); ++i) {
        auto& chunk = chunks_[fills[i].chunk];
        if (hipEventQuery(chunk.filled) != hipSuccess) ok(hipStreamWaitEvent(s, chunk.filled, 0), "expert upload");
        mark("batch wait");
        run(ends[i], ends[i + 1] - ends[i]);
        ok(hipEventRecord(chunk.used, s), "experts");
        chunk.held = false;
        send();
    }
    launch_wide_sum(s, w.expert_rows, w.weights, w.b, M, c_.E, top + 1, prefill_mode_.fast);
    mark("batch experts sum");
    if (l + 1 < c_.layers) fetch_ahead(l + 1, M);
}

void EngineImpl::batch(std::span<const std::int32_t> tokens, std::size_t behind) {
    const int M = int(tokens.size()), E = c_.E, layers = c_.layers;
    const auto s = stream_;
    auto& w = batch_;
    auto& host = *batch_host_;
    stages_.clear();
    mark("");
    if (drafts() && !(paired_ && paired_next_ == tokens[0])) {
        pair_rows(tokens[0]);
        enqueue_pairs(false);
    }
    flush_taps();
    // The drafter only ever sees the last positions.
    const int tap_from = int(std::clamp<std::int64_t>(M + std::int64_t(behind) - (kTapCells - 1), 0, M)), tap_count = blocks() ? M - tap_from : 0;
    history_.resize(std::size_t(pos_));
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    std::copy(tokens.begin(), tokens.end(), host.tokens.host<int>());
    auto* rope = host.rope.host<int[3]>(); // Three cells before the batch first.
    for (int i = 0; i < M + 3; ++i) rope_at(pos_ + i - 3, rope[i]);
    // Cells of images: the n-gram layer sees the model's image token there.
    struct Part {
        int first, count;
    };
    std::vector<Part> pictures;
    rdna4::runtime::for_image_cells(images_, pos_, M, E, [&](std::size_t first, const float* rows, std::size_t count) {
        std::memcpy(host.images.host<float>() + first * E, rows, count * E * sizeof(float));
        std::fill_n(history_.begin() + pos_ + first, count, std::int32_t(c_.image_token));
        pictures.push_back({int(first), int(count)});
    });
    const auto place_images = [&](float* x, int streams, int from) {
        for (auto p : pictures) {
            if (p.first < from) p.count -= from - p.first, p.first = from;
            if (p.count > 0) launch_image_rows(s, host.images.device<float>() + std::size_t(p.first) * E, x, streams, p.first - from, p.count, E);
        }
    };
    auto* steps = host.steps.host<Step>();
    for (int i = 0; i * kAttend < M; ++i) steps[i] = {pos_ + i * kAttend, 0, 1, {}, {}};
    const auto up = [&](auto* to, const Pinned& from, std::size_t bytes) {
        rdna4::runtime::copy_pinned(to, from.device<std::remove_reference_t<decltype(*to)>>(), align_up(bytes, 16), hipMemcpyHostToDevice, s);
    };
    up(w.tokens, host.tokens, std::size_t(M) * sizeof(int));
    up(w.rope, host.rope, std::size_t(M + 3) * sizeof(int[3]));
    up(w.steps, host.steps, (std::size_t(M) / kAttend + 1) * sizeof(Step));
    launch_embed(s, embedding_.device<void>(), embedding_super_, w.tokens, w.x, kStreams, M, E);
    place_images(w.x, kStreams, 0);
    mark("batch embed");
    fetch_ahead(0, M);
    const float* b = nullptr;
    // The products in eight bits take K in blocks of 256.
    const bool dense8 = prefill_mode_.fp8 && eight_.h.q && E % 256 == 0;
    for (int l = 0; l < layers; ++l) {
        const auto& y = layers_[std::size_t(l)];
        if (l == c_.ngram_layer) {
            ngram_rows(std::span(history_).subspan(std::size_t(pos_)), host.ngram.host<float>());
            launch_wide_mix_in(s, w.x, b, y.block.gamma, {}, w.spread[0], nullptr, w.n, M, E, c_.eps);
            b = nullptr;
            launch_to16(s, host.ngram.device<float>(), w.rows16, std::size_t(M) * E);
            launch_gemm(s, ngram_key_, w.rows16, w.key, M, E);
            launch_gemm(s, ngram_value_, w.rows16, w.value, M, E);
            launch_wide_ngram(s, w.steps, w.x, w.key, w.value, ngram_norm_key_, ngram_norm_query_, ngram_norm_conv_, ngram_conv_, w.ngram, ngram_ring_, M, E, c_.eps);
            mark("batch ngram");
        }
        batch_mix(y.block, w.x, b, M);
        if (tap_count) tap_batch(l, tap_from, tap_count);
        tap("batch_res", l - 1, w.x, std::size_t(M) * kStreams * E);
        const bool linear = c_.linear[std::size_t(l)];
        if (dense8 && (linear ? y.qkvz_raw.empty() : y.q_raw.empty())) quantize_rows(w.h, M, E, false);
        if (linear) {
            if (y.qkvz_raw.empty()) batch_product(y.qkvz, w.h, w.wide, M, E, dense8);
            else raw_product(y.qkvz_raw, w.h, w.wide, M, E);
            launch_gemm(s, y.gates, w.h, w.gates, M, E);
            mark("batch linear qkvz");
            launch_wide_linear(s, y.linear, w.steps, w.wide, w.gates, w.convolved, w.mid, M, c_.linear_heads, c_.linear_keys, c_.eps, prefill_mode_.fast);
            mark("batch linear state");
        } else batch_attention(y, pos_, M);
        const int inner = linear ? c_.inner : c_.heads * kHeadDim;
        const bool out8 = dense8 && inner % 256 == 0;
        if (out8) quantize_rows(w.mid, M, inner, true);
        batch_product(y.out, w.mid, w.b, M, inner, out8);
        mark("batch block out");
        batch_mix(y.moe, w.x, w.b, M);
        batch_experts(l, M);
        b = w.b;
    }
    if (blocks()) flush_taps(tap_from, tap_count);
    if (drafts()) {
        // The draft layer stores each row with the token behind it. The last one waits in x_ for the next step.
        const auto& y = layers_.back();
        launch_wide_mix_in(s, w.x, b, last_.gamma, {}, w.spread[0], nullptr, w.n, M, E, c_.eps);
        ok(hipMemcpyAsync(x_, w.x + std::size_t(M - 1) * kStreams * E, std::size_t(kStreams) * E * sizeof(float), hipMemcpyDeviceToDevice, s), "prefill");
        if (const int pairs = M - 1; pairs > 0) {
            launch_embed(s, embedding_.device<void>(), embedding_super_, w.tokens + 1, w.b, 1, pairs, E);
            place_images(w.b, 1, 1);
            launch_norm16(s, w.b, draft_.token_norm, w.h, pairs, E, c_.eps);
            launch_gemm(s, draft_.token, w.h, w.b, pairs, E);
            launch_norm16(s, w.x, draft_.hidden_norm, w.n, pairs, kStreams * E, c_.eps);
            launch_gemm(s, draft_.hidden, w.n, w.up, pairs * kStreams, E);
            launch_draft_join(s, w.b, w.up, w.x, pairs, E);
            batch_mix(y.block, w.x, nullptr, pairs);
            launch_gemm(s, y.k, w.h, w.k, pairs, E);
            launch_gemm(s, y.v, w.h, w.v, pairs, E);
            launch_gemm(s, y.index_k, w.h, w.index_k, pairs, E);
            // Without queries, starting at the second row.
            auto* step = host.steps.host<Step>() + M / kAttend + 1;
            *step = {pos_ + 1, 0, 1, {}, {}};
            launch_attn_store(s, y.attention, host.steps.device<Step>() + M / kAttend + 1, w.rope + 4, nullptr, w.k, w.v, w.index_k, nullptr, nullptr, pairs, 0, c_.eps);
        }
        mark("batch draft layer");
    }
    done_.arm(s);
    ok(done_.wait(s), "prefill");
    if (opt_.times) report_marks();
    fresh_at_ = pos_ + M - 1;
    fresh_ = 1;
    paired_ = false;
    pos_ += M;
    committed_ = pos_;
}

void EngineImpl::prefill(std::span<const std::int32_t> tokens) {
    if (open_ || pos_ + tokens.size() > opt_.context) throw std::invalid_argument("invalid prefill");
    for (const auto t : tokens)
        if (t < 0 || t >= c_.vocab) throw std::invalid_argument("token out of range");
    ok(hipSetDevice(opt_.device), "device");
    // Kept tokens of an open step go into the recurrent state with the next step.
    if (committed_ < pos_ && !tokens.empty()) {
        step(tokens.first(1), true, {});
        tokens = tokens.subspan(1);
    }
    if (const auto length = tokens.size(); length > std::size_t(2 * kMaxRows) && opt_.batch) {
        borrow(int(align_up(std::min(tokens.size(), std::size_t(opt_.batch)), kTileRows)));
        while (tokens.size() > std::size_t(kMaxRows)) {
            ++stats_.steps;
            const auto part = std::min(tokens.size(), std::size_t(batch_.rows));
            batch(tokens.first(part), tokens.size() - part);
            age_uses(int(part));
            tokens = tokens.subspan(part);
        }
        give_back();
        if (peer_) {
            patches_end_ = 0;
            move_many(int(std::min<std::size_t>(length / 8, kMoves / 2)));
            send_patches();
            ok(hipStreamSynchronize(stream_), "expert table"); // The next step writes the list again.
        }
    }
    for (std::size_t part; !tokens.empty(); tokens = tokens.subspan(part)) {
        part = std::min(tokens.size(), std::size_t(kMaxRows));
        step(tokens.first(part), true, {});
    }
}
} // namespace qx
