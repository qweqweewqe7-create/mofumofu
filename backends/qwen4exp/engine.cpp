#include "impl.hpp"

#include <cstring>

namespace qx {
// The GPU writes the entries of one list in any order, so each has to be unique.
void EngineImpl::patch(Key k, std::uint64_t address) {
    auto* list = patches_.host<Patch>();
    const auto index = std::uint32_t(k.layer * c_.experts + k.expert);
    auto* to = std::find_if(list, list + patches_end_, [&](const Patch& p) { return p.index == index; });
    if (to == list + patches_end_) ++patches_end_;
    *to = {address, index, 0};
}
void EngineImpl::send_patches() {
    if (patches_end_) launch_patch(stream_, table_, patches_.device<Patch>(), patches_end_);
}
void EngineImpl::load_slot(const ExpertCache::Place& p) {
    ok(hipMemcpyAsync(reinterpret_cast<void*>(slot_address(p.key.layer, p.slot)), record_of(p.key), layers_[std::size_t(p.key.layer)].record,
                      hipMemcpyHostToDevice, copies_), "expert upload");
    loading_.push_back(p);
}
// If a step takes an expert that is also on its way to another slot, the slot it took ends up with nobody. Spares only have
// slots with an expert, so without this it would never be used again. No copies may be under way.
void EngineImpl::fill_vacant() {
    for (std::size_t kind = 0; kind < slot_at_.size(); ++kind)
        for (const auto& p : cache_->refill(int(kind), cache_->vacant(int(kind), int(slot_at_[kind].size())))) load_slot(p);
    if (!loading_.empty()) ok(hipEventRecord(copied_, copies_), "expert upload");
}
// Follows the changes the GPU made to its table.
void EngineImpl::apply_taken() {
    auto* taken = taken_host_.host<int>();
    for (std::size_t kind = 0; kind < offered_.size(); ++kind) {
        if (!offered_[kind].empty()) taken_before_[kind] = 0;
        for (std::size_t i = 0; i < offered_[kind].size(); ++i) {
            const int by = taken[kind * kSpares + i];
            if (by < 0) continue;
            const Key in{by / c_.experts, by % c_.experts};
            if (split_) follow_move(in, offered_[kind][i].key, taken[(offered_.size() + kind) * kSpares + i], int(kind));
            cache_->put(in, offered_[kind][i].slot);
            ++stats_.promoted;
            taken_before_[kind] = int(i) + 1;
        }
        offered_[kind].clear();
    }
}
void EngineImpl::offer_spares() {
    auto* heads = spares_host_.host<Spares::Head>();
    auto* lists = reinterpret_cast<Spare*>(spares_host_.host<std::uint8_t>() + spare_heads());
    std::fill_n(taken_host_.host<int>(), offered_.size() * kSpares * (split_ ? 2 : 1), -1);
    for (std::size_t kind = 0; kind < offered_.size(); ++kind) {
        offered_[kind] = cache_->spares(int(kind), std::min(kSpares, int(slot_at_[kind].size() / 3)));
        auto* to = lists + kind * kSpares;
        for (const auto& p : offered_[kind])
            *to++ = {slot_at_[kind][std::size_t(p.slot)], home(p.key), std::uint32_t(p.key.layer * c_.experts + p.key.expert), p.key.layer};
        heads[kind] = {0, unsigned(offered_[kind].size())};
        if (split_) offer_places(heads[offered_.size() + kind], lists + offered_.size() * kSpares + kind * kPlaces, int(kind));
    }
    rdna4::runtime::copy_pinned(spares_, spares_host_.device<std::uint8_t>(), spare_bytes(), hipMemcpyHostToDevice, stream_);
}
// Between two steps, while the GPU is idle. wait: finish all copies and offer no slots.
void EngineImpl::place_experts(bool wait) {
    apply_taken();
    patches_end_ = 0;
    if (split_) finish_backups(), finish_saves();
    if (wait) {
        move_many(kMoves);
        ok(hipStreamSynchronize(copies_), "expert upload");
    }
    if (!loading_.empty() && (wait || hipEventQuery(copied_) == hipSuccess)) {
        for (const auto& p : loading_) {
            cache_->put(p.key, p.slot);
            patch(p.key, slot_address(p.key.layer, p.slot));
        }
        loading_.clear();
        if (!wait) fill_vacant();
    }
    if (!wait) move_some();
    send_patches();
    if (!wait) offer_spares();
}

void EngineImpl::ngram_rows(std::span<const std::int32_t> tokens, float* out) {
    const auto& t = weights_.at("per_layer_token_embd.weight");
    if (t.type != 20 || t.dimensions[0] != Bytes(c_.ngram_dim)) throw std::runtime_error("n-gram table has an unexpected format");
    const auto* table = files_[t.shard]->map() + t.offset;
    const Bytes row = Bytes(c_.ngram_dim) / 32 * 18;
    std::vector<const std::uint8_t*> rows;
    std::vector<std::span<const std::uint8_t>> ranges;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        // The window ends at the last end-of-text token before this one.
        std::uint64_t mixed = std::uint64_t(tokens[i]) * c_.hash_multipliers[0];
        bool cut = false;
        for (int s = 1; s < c_.ngram; ++s) {
            const auto at = std::ptrdiff_t(pos_) + std::ptrdiff_t(i) - s;
            const std::int64_t token = cut || at < 0 ? c_.eos : history_[std::size_t(at)];
            cut = cut || token == c_.eos;
            mixed ^= std::uint64_t(token) * c_.hash_multipliers[std::size_t(s)];
            for (int g = 0; g < c_.ngram_heads; ++g) {
                const auto h = std::size_t((s - 1) * c_.ngram_heads + g);
                rows.push_back(table + (mixed % c_.hash_sizes[h] + c_.hash_offsets[h]) * row);
                ranges.push_back({rows.back(), row});
            }
        }
    }
    read_ahead(ranges);
    const auto convert = [&](std::size_t r) {
        for (int b = 0; b < c_.ngram_dim / 32; ++b) {
            const auto* block = rows[r] + b * 18;
            std::uint16_t half;
            std::memcpy(&half, block, 2);
            const float d = quant::fp16_to_fp32(half);
            for (int i = 0; i < 16; ++i) {
                out[r * std::size_t(c_.ngram_dim) + std::size_t(b * 32 + i)] = d * float(quant::kIq4nlValues[block[2 + i] & 15]);
                out[r * std::size_t(c_.ngram_dim) + std::size_t(b * 32 + 16 + i)] = d * float(quant::kIq4nlValues[block[2 + i] >> 4]);
            }
        }
    };
    if (tokens.size() > std::size_t(kMaxRows)) parallel(rows.size(), 8, convert);
    else
        for (std::size_t r = 0; r < rows.size(); ++r) convert(r);
}

// Adds a finished block output to x, then leaves the next block's input in h_ and hq_ and its spread in low_.
void EngineImpl::mix(const Mixer& m, float* x, const float* b, const float* low, int M, const Router* router) {
    launch_mix(stream_, {m.gamma, m.down, m.up}, x, b, low, low_, n_, nq_, h_, hq_, meeting_, M, c_.E, c_.eps, router);
    mark(router ? "mix, router" : "mix");
}
void EngineImpl::raw_product(std::span<const Raw> parts, const Act* x, float* y, int M, int K) {
    int stride = 0;
    for (const auto& p : parts) stride += p.rows;
    for (const auto& p : parts) {
        gd::launch_gemv(stream_, gd::QType(p.type), p.w, x, y, M, p.rows, K, stride);
        y += p.rows;
    }
}
void EngineImpl::raw_product(std::span<const Raw> parts, const std::uint16_t* x, float* y, int M, int K) {
    int stride = 0;
    for (const auto& p : parts) stride += p.rows;
    for (const auto& p : parts) {
        launch_gemm(stream_, p.type, p.w, p.rows, x, y, stride, M, K);
        y += p.rows;
    }
}
// Up to this many cells every pool is picked.
constexpr bool sparse(int cells) { return cells / kPool > kPicked; }

// Stores M rows in the cache. end: cells in use afterwards.
void EngineImpl::attention_in(const Layer& y, const Step* step, int M, int end) {
    auto* v = kv_ + std::size_t(M) * kKvHeads * kHeadDim;
    if (y.q_raw.empty()) {
        launch_gemv8(stream_, {y.q, wide_}, {y.k, kv_}, {y.v, v}, hq_, M, c_.E);
        launch_gemv8(stream_, {y.index_k, index_}, {y.index_q, index_q_}, {}, hq_, M, c_.E);
    } else {
        raw_product(y.q_raw, hq_, wide_, M, c_.E);
        launch_gemv8(stream_, {y.k, kv_}, {y.v, v}, {y.index_k, index_}, hq_, M, c_.E);
        launch_gemv8(stream_, {y.index_q, index_q_}, {}, {}, hq_, M, c_.E);
    }
    mark("attn qkv");
    launch_attn_store(stream_, y.attention, step, step->rope + 3, wide_, kv_, v, index_, sparse(end) ? index_q_ : nullptr, q_, M, c_.heads, c_.eps);
    mark("attn store");
}
// Attention of M of those rows from row `first` on. step belongs to that row.
void EngineImpl::attention_out(const Layer& y, const Step* step, int first, int M, int end) {
    const auto row = std::size_t(first);
    int chunks = (end + kChunkPools * kPool - 1) / (kChunkPools * kPool);
    const int* list = nullptr;
    if (sparse(end)) {
        launch_pools(stream_, y.attention, step, index_q_ + row * kIndexHeads * kIndexDim, pool_score_, pool_list_, M, end, pool_space_, [&] { mark("attn pool scores"); });
        list = pool_list_;
        chunks = kListed / kChunkPools;
        mark("attn pools");
    }
    launch_attn(stream_, y.attention, step, q_ + row * c_.heads * kHeadDim, list, wide_ + row * 2 * c_.heads * kHeadDim, partial_, mid_, nullptr, M,
                c_.heads, chunks, 2);
    mark("attn");
}
// Adds b_ to x, then puts the output of the layer's experts in b_.
void EngineImpl::experts(const Layer& y, float* x, const float* low, int* ids, int M) {
    const Routes routes{ids, route_weights_, jobs_};
    const int layer = int(&y - layers_.data());
    const auto letter = letter_to_peer(layer, M);
    const Router router{y.router, router_, routes, table_, spares(y.kind), faults(), meeting_, letter, layer, c_.experts, c_.top};
    mix(y.moe, x, b_, low, M, &router);
    launch_experts_up(stream_, y.experts, routes, hq_, act_, M, c_.E);
    mark("experts up");
    launch_experts_down(stream_, y.experts, routes, act_, b_, M, c_.E, letter, &meeting_->away);
    mark("experts down");
}
void EngineImpl::head(Pick* out, int* next, int M) {
    gd::launch_gemv(stream_, head_type_, head_, hq_, logits_, M, c_.vocab, c_.E);
    mark("head");
    launch_pick(stream_, logits_, pick_, out, next, best_, candidates_, M, c_.vocab);
    mark("pick");
}

void EngineImpl::enqueue(int M, const Cut* cut) {
    const int E = c_.E, end = pos_ + M;
    const auto s = stream_;
    const std::size_t total = std::size_t(M) * E;
    launch_embed(s, embedding_.device<void>(), embedding_super_, step_->tokens, x_, kStreams, M, E);
    mark("embed");
    const float* b = nullptr;
    for (int l = 0; l < c_.layers; ++l) {
        const auto& y = layers_[std::size_t(l)];
        // Launches stay on the CPU until somebody submits them. The GPU would be idle meanwhile, so the first ones go early:
        // the start of the first layer, then two layers.
        if (l == 2) done_.submit(stream_);
        if (l == c_.ngram_layer) {
            launch_mix_in(s, x_, b, low_, c_.low_rank, y.block.gamma, n_, nq_, M, E, c_.eps);
            b = nullptr;
            ngram_rows(std::span(history_).last(std::size_t(M)), ngram_host_.host<float>());
            g4::launch_quantize_q8_1(s, ngram_host_.device<float>(), hq_, M, E);
            float *key = wide_, *value = b_, *gated = n_;
            launch_gemv8(s, {ngram_key_, key}, {ngram_value_, value}, {}, hq_, M, E);
            launch_ngram_a(s, step_, x_, key, value, ngram_norm_key_, ngram_norm_query_, ngram_norm_conv_, gated, ngram_ring_, M, E, c_.eps);
            launch_ngram_b(s, step_, x_, gated, ngram_ring_, ngram_conv_, M, E);
            mark("ngram");
            tap("ngram", l, x_, total * kStreams);
        }
        mix(y.block, x_, b, low_, M);
        tap_rows(l, M);
        tap("block_in", l, h_, total);
        const bool linear = c_.linear[std::size_t(l)];
        if (linear) {
            raw_product(y.qkvz_raw, hq_, wide_, M, E);
            launch_gemv8(s, {y.qkvz, wide_}, {y.gates, gates_}, {}, hq_, M, E);
            mark("linear qkvz");
            launch_linear(s, y.linear, step_, wide_, gates_, mid_, M, c_.linear_heads, c_.linear_keys, c_.eps);
            mark("linear state");
        } else {
            attention_in(y, step_, M, end);
            attention_out(y, step_, 0, M, end);
        }
        launch_gemv8(s, {y.out, b_}, {}, {}, mid_, M, linear ? c_.inner : c_.heads * kHeadDim);
        mark("block out");
        tap("block_out", l, b_, total);
        if (l == 0) done_.submit(stream_);
        if (std::exchange(place_later_, false)) place_experts();
        experts(y, x_, low_, ids_ + std::size_t(l) * M * c_.top, M);
        tap("moe_in", l, h_, total);
        tap("moe_out", l, b_, total);
        b = b_;
    }
    mix(last_, x_, b, low_, M);
    tap("norm", c_.layers, h_, total);
    head(io_.device<Io>()->best, nullptr, M);
    rdna4::runtime::copy_pinned(route_host_.device<int>(), ids_, align_up(std::size_t(c_.layers) * M * c_.top * sizeof(int), 16), hipMemcpyDeviceToHost, s);
    if (cut) {
        launch_candidates(s, logits_, best_, cut->gap, cut->inverse_temperature, candidates_, c_.vocab);
        rdna4::runtime::copy_pinned(candidates_host_.device<Candidates>(), candidates_, sizeof(Candidates), hipMemcpyDeviceToHost, s);
    }
}

// The steps that show the kept rows of x_ to the draft layer, each with the token that follows it.
void EngineImpl::pair_rows(std::int32_t next) {
    auto* steps = io_.host<Io>()->draft_steps;
    const auto fill = [&](Step& to, int pos, int rows) {
        to = {pos, 0, 1, {}, {}};
        for (int i = -3; i < rows; ++i) rope_at(pos + i, to.rope[3 + i]);
    };
    fill(steps[0], fresh_at_ + 1, fresh_);
    for (int i = 0; i < fresh_; ++i) steps[0].tokens[i] = i + 1 < fresh_ ? history_[std::size_t(fresh_at_ + 1 + i)] : next;
    for (int i = 1; i <= kMaxRows; ++i) fill(steps[i], fresh_at_ + fresh_ + i - 1, 1);
    rdna4::runtime::copy_pinned(draft_.steps, io_.device<Io>()->draft_steps, align_up(sizeof(Io::draft_steps), 16), hipMemcpyHostToDevice, stream_);
    paired_ = true;
    paired_next_ = next;
}
void EngineImpl::enqueue_pairs(bool predict) {
    const auto& y = layers_.back();
    const auto s = stream_;
    const int M = fresh_, end = fresh_at_ + 1 + M;
    launch_embed(s, embedding_.device<void>(), embedding_super_, draft_.steps->tokens, draft_.embedded, 1, M, c_.E);
    g4::launch_rms_norm_q8_1(s, draft_.embedded, draft_.token_norm, draft_.token_act, nullptr, M, c_.E, c_.eps);
    g4::launch_rms_norm_q8_1(s, x_, draft_.hidden_norm, draft_.hidden_act, nullptr, M, kStreams * c_.E, c_.eps);
    launch_gemv8(s, {draft_.token, draft_.from_token}, {}, {}, draft_.token_act, M, c_.E);
    for (int m = 0; m < M; ++m)
        launch_gemv8(s, {draft_.hidden, draft_.from_hidden + std::size_t(m) * kStreams * c_.E}, {}, {}, draft_.hidden_act + std::size_t(m) * kStreams * c_.E / 32, kStreams, c_.E);
    launch_draft_join(s, draft_.from_token, draft_.from_hidden, draft_.x, M, c_.E);
    mark("draft in");
    mix(y.block, draft_.x, nullptr, nullptr, M);
    attention_in(y, draft_.steps, M, end);
    if (predict) attention_out(y, draft_.steps + 1, M - 1, 1, end);
}
// The rest of the draft layer for one row, whose attention output is in mid_.
void EngineImpl::enqueue_prediction(const Step* step, float* x, int pass, bool last) {
    const auto& y = layers_.back();
    const auto s = stream_;
    const auto* low = low_ + (pass ? 0 : std::size_t(fresh_ - 1) * (c_.low_rank + kStreams));
    launch_gemv8(s, {y.out, b_}, {}, {}, mid_, 1, c_.heads * kHeadDim);
    mark("block out");
    experts(y, x, low, draft_.ids + std::size_t(pass) * c_.top, 1);
    mix(draft_.last, x, b_, low_, 1);
    head(io_.device<Io>()->drafted + pass, last ? nullptr : draft_.steps[2 + pass].tokens, 1);
    (void)step;
}
void EngineImpl::draft(std::int32_t next, std::span<std::int32_t> tokens, std::span<float> probability) {
    if (blocks()) return draft_block(next, tokens, probability);
    const int count = int(tokens.size());
    if (!drafts() || open_ || count < 1 || count >= kMaxRows || probability.size() != tokens.size() || next < 0 || next >= c_.vocab ||
        pos_ + count >= int(opt_.context) || fresh_at_ + fresh_ != pos_ || paired_)
        throw std::invalid_argument("invalid draft");
    ok(hipSetDevice(opt_.device), "device");
    place_experts();
    serve_step(true);
    const auto s = stream_;
    const auto& y = layers_.back();
    if (opt_.times) stages_.clear();
    mark("");
    pair_rows(next);
    enqueue_pairs(true);
    auto* x = draft_.x + std::size_t(fresh_ - 1) * kStreams * c_.E;
    enqueue_prediction(draft_.steps + 1, x, 0, count == 1);
    for (int i = 1; i < count; ++i) {
        const auto* step = draft_.steps + 1 + i;
        const int at = pos_ + i;
        launch_embed(s, embedding_.device<void>(), embedding_super_, step->tokens, draft_.embedded, 1, 1, c_.E);
        g4::launch_rms_norm_q8_1(s, draft_.embedded, draft_.token_norm, draft_.token_act, nullptr, 1, c_.E, c_.eps);
        g4::launch_rms_norm_q8_1(s, x, draft_.hidden_norm, draft_.hidden_act, nullptr, 1, kStreams * c_.E, c_.eps);
        launch_gemv8(s, {draft_.token, draft_.from_token}, {}, {}, draft_.token_act, 1, c_.E);
        launch_gemv8(s, {draft_.hidden, draft_.from_hidden}, {}, {}, draft_.hidden_act, kStreams, c_.E);
        x = draft_.x;
        launch_draft_join(s, draft_.from_token, draft_.from_hidden, x, 1, c_.E);
        mark("draft in");
        mix(y.block, x, nullptr, nullptr, 1);
        attention_in(y, step, 1, at + 1);
        attention_out(y, step, 0, 1, at + 1);
        enqueue_prediction(step, x, i, i + 1 == count);
    }
    rdna4::runtime::copy_pinned(route_host_.device<int>(), draft_.ids, align_up(std::size_t(count) * c_.top * sizeof(int), 16), hipMemcpyDeviceToHost, s);
    done_.arm(s);
    if (split_) back_up(), save_copies();
    ok(done_.wait(s), "draft");
    serve_step(false);
    if (opt_.times) report_marks();
    for (int i = 0; i < count; ++i) count_routes(route_host_.host<int>() + i * c_.top, c_.layers, 1, 1);
    const auto* picks = io_.host<Io>()->drafted;
    for (int i = 0; i < count; ++i) {
        tokens[std::size_t(i)] = picks[i].token;
        probability[std::size_t(i)] = picks[i].broken ? 0.0f : picks[i].probability;
    }
}

void EngineImpl::count_routes(const int* ids, int first_layer, int layers, int rows) {
    for (int l = 0; l < layers; ++l)
        for (int i = 0; i < rows * c_.top; ++i) {
            const Key k{first_layer + l, ids[std::size_t(l) * rows * c_.top + i]};
            if (k.expert < 0 || k.expert >= c_.experts) throw std::runtime_error("the router returned an unknown expert");
            cache_->use(k, stats_.steps);
            count_uses(k, 1);
            ++stats_.routes;
            if (cache_->slot(k) >= 0) ++stats_.hits;
            else if (cache_->slot(k) == ExpertCache::kElsewhere) ++stats_.away;
        }
}

void EngineImpl::run(std::span<const std::int32_t> tokens, bool certain, std::span<std::int32_t> best, const Cut* cut) {
    const int M = int(tokens.size());
    if (M < 1 || M > kMaxRows || open_ || pos_ + M > int(opt_.context) || (!best.empty() && int(best.size()) != M))
        throw std::invalid_argument("invalid step");
    for (const auto t : tokens)
        if (t < 0 || t >= c_.vocab) throw std::invalid_argument("token out of range");
    ok(hipSetDevice(opt_.device), "device");
    ++stats_.steps;
    // Sorting the experts takes the CPU 0.1 ms, so the GPU gets the start of the first layer before.
    const bool pairs = drafts() && !(paired_ && paired_next_ == tokens[0]);
    place_later_ = !split_ && !pairs;
    if (!place_later_) place_experts();
    stages_.clear();
    mark("");
    if (pairs) {
        pair_rows(tokens[0]);
        enqueue_pairs(false);
    }
    if (tapped_ + M > kWaiting) flush_taps();
    history_.resize(std::size_t(pos_));
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    auto& io = *io_.host<Io>();
    io.step.pos = pos_;
    io.step.replay = pos_ - committed_;
    io.step.commit = certain;
    for (int m = 0; m < M; ++m) {
        io.step.tokens[m] = tokens[std::size_t(m)];
    }
    for (int i = -3; i < M; ++i) rope_at(pos_ + i, io.step.rope[3 + i]);
    rdna4::runtime::copy_pinned(step_, &io_.device<Io>()->step, align_up(sizeof(Step), 16), hipMemcpyHostToDevice, stream_);
    serve_step(true);
    start_peer(M);
    enqueue(M, cut);
    done_.arm(stream_);
    if (split_) back_up(), save_copies();
    if (peer_ && stats_.steps % 32 == 0) plan_peer(64); // Meanwhile.
    ok(done_.wait(stream_), "decode");
    serve_step(false);
    check_peer();
    if (opt_.times) report_marks();
    // An open step leaves the state behind its replayed tokens.
    committed_ = certain ? pos_ + M : pos_;
    fresh_at_ = pos_;
    fresh_ = M;
    paired_ = false;
    if (certain) {
        pos_ += M;
        if (blocks()) tapped_ += M;
    } else open_ = M;

    const auto* ids = route_host_.host<int>();
    if (opt_.routes) opt_.routes({ids, std::size_t(c_.layers) * M * c_.top});
    count_routes(ids, 0, c_.layers, M);
    age_uses(M);
    for (int m = 0; m < M; ++m) {
        if (io.best[m].broken) throw std::runtime_error("the model produced logits that are not finite");
        if (!best.empty()) best[std::size_t(m)] = io.best[m].token;
    }
}

bool EngineImpl::step_candidates(std::int32_t token, float gap, float temperature, rdna4::CompactLogits& out) {
    const Cut cut{gap, 1.0f / temperature};
    run({&token, 1}, true, {}, &cut);
    return listed(out);
}
bool EngineImpl::candidates(int row, float gap, float temperature, rdna4::CompactLogits& out) {
    ok(hipSetDevice(opt_.device), "device");
    ok(hipMemsetAsync(candidates_, 0, offsetof(Candidates, entries), stream_), "candidates");
    launch_candidates(stream_, logits_ + std::size_t(row) * c_.vocab, best_ + row, gap, 1.0f / temperature, candidates_, c_.vocab);
    rdna4::runtime::copy_pinned(candidates_host_.device<Candidates>(), candidates_, sizeof(Candidates), hipMemcpyDeviceToHost, stream_);
    done_.arm(stream_);
    ok(done_.wait(stream_), "candidates");
    return listed(out);
}
bool EngineImpl::listed(rdna4::CompactLogits& out) {
    const auto& found = *candidates_host_.host<Candidates>();
    if (found.count > unsigned(Candidates::kMost)) return false;
    listed_.resize(found.count);
    for (std::size_t i = 0; i < listed_.size(); ++i) listed_[i] = {found.entries[i].token, found.entries[i].logit};
    // The tail is a sum of a quarter million floats: 64 groups of 256 threads add 16 each, so few roundings meet in one path.
    // Those and the rounded exponents stay below 1e-5 of it.
    constexpr double kLoose = 2e-5;
    out = {listed_, std::size_t(c_.vocab), std::nextafterf(found.cut, -INFINITY), std::max(0.0, double(found.tail) * (1 - kLoose) - 1e-10),
           double(found.tail) * (1 + kLoose) + 1e-10};
    return true;
}
std::span<const float> EngineImpl::logits(int row) {
    ok(hipSetDevice(opt_.device), "device");
    const auto n = std::size_t(c_.vocab);
    auto* to = logits_host_.device<float>() + std::size_t(row) * n;
    rdna4::runtime::copy_pinned(to, logits_ + std::size_t(row) * n, n * sizeof(float), hipMemcpyDeviceToHost, stream_);
    done_.arm(stream_);
    ok(done_.wait(stream_), "logits");
    return {logits_host_.host<float>() + std::size_t(row) * n, n};
}

void EngineImpl::rope_at(int cell, int (&to)[3]) const {
    int shift = 0; // Cells minus positions of the images before.
    for (const auto& image : images_) {
        const int begin = int(image.begin), at = cell - begin, count = int(image.tokens());
        if (at < 0) break;
        if (at < count) {
            to[0] = begin - shift;
            to[1] = to[0] + at / int(image.nx);
            to[2] = to[0] + at % int(image.nx);
            return;
        }
        shift += count - int(std::max(image.nx, image.ny));
    }
    for (int& r : to) r = cell - shift;
}
bool EngineImpl::in_image(int cell) const {
    return std::any_of(images_.begin(), images_.end(), [&](auto& i) { return cell >= int(i.begin) && cell < int(i.begin + i.tokens()); });
}

std::vector<EngineImpl::Region> EngineImpl::state_regions() const {
    std::vector<Region> r{{x_, Bytes(kMaxRows) * kStreams * c_.E * sizeof(float)}};
    if (ngram_ring_) r.push_back({ngram_ring_, Bytes(kRing) * kStreams * c_.E * sizeof(float)});
    for (const auto& y : layers_) {
        if (y.linear.state) {
            r.push_back({y.linear.state, state_bytes()});
            r.push_back({y.linear.ring_in, Bytes(kRing) * c_.channels() * sizeof(float)});
            r.push_back({y.linear.ring_gate, Bytes(kRing) * 2 * c_.linear_heads * sizeof(float)});
        } else r.push_back({y.attention.raw, Bytes(kRing) * kIndexDim * sizeof(float)});
    }
    return r;
}
namespace {
struct Saved {
    int pos, committed, fresh_at, fresh, ring_from;
};
} // namespace
// Saved, tokens, then the regions.
void EngineImpl::save(std::vector<std::byte>& state) {
    if (open_) throw std::logic_error("an open step cannot be saved");
    ok(hipSetDevice(opt_.device), "device");
    flush_taps();
    const auto regions = state_regions();
    const Saved head{pos_, committed_, fresh_at_, fresh_, ring_from_};
    Bytes at = sizeof(head) + history_.size() * sizeof(std::int32_t), bytes = at;
    for (const auto& r : regions) bytes += r.bytes;
    state.resize(bytes);
    std::memcpy(state.data(), &head, sizeof(head));
    std::memcpy(state.data() + sizeof(head), history_.data(), at - sizeof(head));
    for (const auto& r : regions) {
        ok(hipMemcpyAsync(state.data() + at, r.at, r.bytes, hipMemcpyDeviceToHost, stream_), "save");
        at += r.bytes;
    }
    ok(hipStreamSynchronize(stream_), "save");
}
void EngineImpl::load(std::span<const std::byte> state) {
    Saved head;
    if (state.size() < sizeof(head)) throw std::invalid_argument("invalid state");
    std::memcpy(&head, state.data(), sizeof(head));
    const auto regions = state_regions();
    Bytes at = sizeof(head) + Bytes(head.pos) * sizeof(std::int32_t), bytes = at;
    for (const auto& r : regions) bytes += r.bytes;
    if (state.size() != bytes) throw std::invalid_argument("invalid state");
    ok(hipSetDevice(opt_.device), "device");
    history_.resize(std::size_t(head.pos));
    std::memcpy(history_.data(), state.data() + sizeof(head), history_.size() * sizeof(std::int32_t));
    for (const auto& r : regions) {
        ok(hipMemcpyAsync(r.at, state.data() + at, r.bytes, hipMemcpyHostToDevice, stream_), "restore");
        at += r.bytes;
    }
    ok(hipStreamSynchronize(stream_), "restore");
    pos_ = head.pos, committed_ = head.committed, fresh_at_ = head.fresh_at, fresh_ = head.fresh;
    open_ = tapped_ = 0;
    ring_from_ = std::min(pos_, std::max(head.ring_from, ring_top_ - kTapCells));
    paired_ = false;
}

std::unique_ptr<Engine> Engine::load(const rdna4::WeightIndex& index, const Options& o) { return std::make_unique<EngineImpl>(index, o); }
} // namespace qx
