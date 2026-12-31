#include "impl.hpp"
#include "../muse_glimmer/kv_q8.hpp"

#include <rdna4/runtime/device_clear.hpp>
#include <cstring>
#include <map>
#include <numeric>
#include <thread>

namespace qx {
std::vector<float> EngineImpl::values(const rdna4::Tensor& t) const {
    const auto raw = bytes_of(t);
    const auto count = std::accumulate(t.dimensions.begin(), t.dimensions.end(), Bytes(1), std::multiplies<>());
    std::vector<float> v(count);
    switch (t.type) {
    case 0: std::memcpy(v.data(), raw.data(), raw.size()); break;
    case 1:
        for (std::size_t i = 0; i < count; ++i) v[i] = quant::fp16_to_fp32(reinterpret_cast<const std::uint16_t*>(raw.data())[i]);
        break;
    case 30:
        for (std::size_t i = 0; i < count; ++i) {
            const auto bits = std::uint32_t(reinterpret_cast<const std::uint16_t*>(raw.data())[i]) << 16;
            std::memcpy(&v[i], &bits, 4);
        }
        break;
    default: {
        const auto k = std::size_t(t.dimensions[0]), row = quant::row_size(t.type, std::int64_t(k));
        if (!row) throw std::runtime_error(t.name + " has a format this engine cannot read");
        parallel(count / k, std::thread::hardware_concurrency() / 2, [&](std::size_t r) {
            quant::decode_row(t.type, raw.data() + r * row, v.data() + r * k, std::int64_t(k));
        });
    }
    }
    return v;
}

void EngineImpl::Rows8::add(std::span<const float> v) {
    for (std::size_t b = 0; b < v.size(); b += 32) {
        float top = 0;
        for (int i = 0; i < 32; ++i) top = std::max(top, std::fabs(v[b + i]));
        const float scale = top / 127.0f;
        d.push_back(quant::fp32_to_fp16(scale));
        for (int i = 0; i < 32; ++i) q.push_back(std::int8_t(scale > 0 ? std::lrintf(v[b + i] / scale) : 0));
    }
}
Mat8 EngineImpl::upload(Rows8& m, int rows, std::size_t k) {
    rows = std::max(rows, int(m.q.size() / k));
    m.q.resize(std::size_t(rows) * k);
    m.d.resize(std::size_t(rows) * k / 32);
    auto *q = dense_.of<std::int8_t>(m.q.size());
    auto *d = dense_.of<std::uint16_t>(m.d.size());
    upload(q, m.q.data(), m.q.size());
    upload(d, m.d.data(), m.d.size() * 2);
    return {q, d, rows};
}
Mat8 EngineImpl::matrix(std::initializer_list<const rdna4::Tensor*> parts, int rows) {
    const auto k = std::size_t((*parts.begin())->dimensions[0]);
    Rows8 m;
    for (const auto* t : parts) {
        if (t->dimensions[0] != k || k % 32) throw std::runtime_error(t->name + " has an unexpected width");
        if (t->type != 8) {
            m.add(values(*t));
            continue;
        }
        const auto raw = bytes_of(*t);
        const auto first = m.d.size(), blocks = std::size_t(t->dimensions[1]) * k / 32;
        m.q.resize((first + blocks) * 32);
        m.d.resize(first + blocks);
        for (std::size_t b = 0; b < blocks; ++b) {
            std::memcpy(&m.d[first + b], &raw[b * 34], 2);
            std::memcpy(&m.q[(first + b) * 32], &raw[b * 34 + 2], 32);
        }
    }
    return upload(m, rows, k);
}
// Scales that run down the columns leave a third of the error for matrices the file has in higher precision.
Mat8 EngineImpl::columns(const rdna4::Tensor& t) {
    if (t.type == 8) return matrix({&t});
    const auto v = values(t);
    const auto k = std::size_t(t.dimensions[0]), rows = v.size() / k;
    if (rows % 32) throw std::runtime_error(t.name + " has an unexpected height");
    Rows8 m;
    m.q.resize(v.size());
    m.d.resize(v.size() / 32);
    for (std::size_t i = 0; i < m.d.size(); ++i) {
        const auto first = i / k * 32 * k + i % k;
        float top = 0;
        for (std::size_t r = 0; r < 32; ++r) top = std::max(top, std::fabs(v[first + r * k]));
        const float scale = top / 127.0f;
        m.d[i] = quant::fp32_to_fp16(scale);
        for (std::size_t r = 0; r < 32; ++r) m.q[first + r * k] = std::int8_t(scale > 0 ? std::lrintf(v[first + r * k] / scale) : 0);
    }
    auto w = upload(m, int(rows), k);
    w.columns = true;
    return w;
}
std::vector<Raw> EngineImpl::raw(std::initializer_list<const rdna4::Tensor*> parts, bool any) {
    const auto fits = [&](const rdna4::Tensor* t) { return (any && (t->type == 2 || t->type == 8)) || (t->type >= 12 && t->type <= 14) || t->type == 23; };
    if (!std::all_of(parts.begin(), parts.end(), fits)) return {};
    const auto* first = *parts.begin();
    Bytes total = 0;
    for (const auto* t : parts) total += t->type == first->type ? t->bytes : 0;
    std::vector<Raw> list{{first->type, dense_.take(total), 0}};
    auto* to = static_cast<std::uint8_t*>(list[0].w);
    for (const auto* t : parts) {
        if (t->type != list.back().type) {
            list.push_back({t->type, dense_.take(t->bytes), 0});
            to = static_cast<std::uint8_t*>(list.back().w);
        }
        upload(to, bytes_of(*t).data(), t->bytes);
        to += t->bytes;
        list.back().rows += int(t->dimensions[1]);
    }
    return list;
}
Mixer EngineImpl::mixer(const std::string& p, const char* norm) {
    const auto* both = weights_.find(p + "down_inject.weight");
    Mixer m{floats(weights_.at(p + norm)), {}, columns(weights_.at(p + "up.weight"))};
    const int rows = c_.low_rank + kStreams;
    if (both) m.down = matrix({both}, rows);
    else if (const auto* inject = weights_.find(p + "inject.weight")) m.down = matrix({&weights_.at(p + "down.weight"), inject}, rows);
    else m.down = matrix({&weights_.at(p + "down.weight")}, rows);
    return m;
}

void EngineImpl::load_dense() {
    const int E = c_.E, M = kMaxRows;
    std::vector<float> freqs(kRopeDims / 2);
    for (std::size_t i = 0; i < freqs.size(); ++i) freqs[i] = float(std::pow(double(c_.rope_base), -2.0 * double(i) / kRopeDims));
    auto* d_freqs = dense_.of<float>(freqs.size());
    upload(d_freqs, freqs.data(), freqs.size() * sizeof(float));

    for (int l = 0; l < c_.layers + (c_.draft && opt_.draft && opt_.drafter.empty()); ++l) {
        auto& y = layers_.emplace_back();
        const auto name = "blk." + std::to_string(l) + ".";
        const auto t = [&](const char* n) { return &weights_.layer(l, n); };
        y.block = mixer(name + "hc_attn_", "norm.weight");
        y.moe = mixer(name + "hc_ffn_", "norm.weight");
        if (l < c_.layers && c_.linear[std::size_t(l)]) {
            if (weights_.find(name + "attn_qkv_gate.weight")) {
                if (y.qkvz_raw = raw({t("attn_qkv_gate.weight")}); y.qkvz_raw.empty()) y.qkvz = matrix({t("attn_qkv_gate.weight")});
            } else if (y.qkvz_raw = raw({t("attn_qkv.weight"), t("attn_gate.weight")}); y.qkvz_raw.empty()) {
                y.qkvz = matrix({t("attn_qkv.weight"), t("attn_gate.weight")});
            }
            y.gates = weights_.find(name + "ssm_beta_alpha.weight") ? matrix({t("ssm_beta_alpha.weight")}) : matrix({t("ssm_beta.weight"), t("ssm_alpha.weight")});
            y.out = matrix(l, "ssm_out.weight");
            y.linear = {floats(*t("ssm_conv1d.weight")), floats(*t("ssm_dt.bias")), floats(*t("ssm_a")), floats(*t("ssm_norm.weight")),
                        static_cast<float*>(dense_.take(state_bytes())), dense_.of<float>(std::size_t(kRing) * c_.channels()),
                        dense_.of<float>(std::size_t(kRing) * 2 * c_.linear_heads)};
        } else {
            if (y.q_raw = raw({t("attn_q.weight")}); y.q_raw.empty()) y.q = matrix(l, "attn_q.weight");
            y.k = matrix(l, "attn_k.weight");
            y.v = matrix(l, "attn_v.weight");
            y.out = matrix(l, "attn_output.weight");
            y.index_q = matrix(l, "indexer.q_proj.weight");
            y.index_k = matrix(l, "indexer.k_proj.weight");
            const std::size_t cells = opt_.context, kv_values = rdna4::kvq8::cache_bytes(opt_.kv_q8, kKvHeads * cells, kHeadDim) / sizeof(std::uint16_t);
            y.attention = {floats(*t("attn_q_norm.weight")), floats(*t("attn_k_norm.weight")), floats(*t("indexer.q_norm.weight")),
                           floats(*t("indexer.k_norm.weight")), d_freqs, dense_.of<std::uint16_t>(kv_values),
                           dense_.of<std::uint16_t>(kv_values), dense_.of<float>(std::size_t(kRing) * kIndexDim),
                           dense_.of<float>((cells / kPool + 1) * kIndexDim), int(cells), opt_.kv_q8};
        }
        if (l == c_.ngram_layer) {
            ngram_key_ = matrix(l, "ple_key.weight");
            ngram_value_ = matrix(l, "ple_value.weight");
            ngram_norm_key_ = floats(*t("ple_norm_key.weight"));
            ngram_norm_query_ = floats(*t("ple_norm_query.weight"));
            ngram_norm_conv_ = floats(*t("ple_norm_conv.weight"));
            ngram_conv_ = floats(*t("ple_conv1d.weight"));
            ngram_ring_ = dense_.of<float>(std::size_t(kRing) * kStreams * E);
        }
        auto router = values(*t("ffn_gate_inp.weight"));
        const auto shared = values(*t("ffn_gate_inp_shexp.weight"));
        router.insert(router.end(), shared.begin(), shared.end());
        std::vector<std::uint16_t> half(router.size());
        std::transform(router.begin(), router.end(), half.begin(), quant::fp32_to_fp16);
        y.router = dense_.of<std::uint16_t>(half.size());
        upload(y.router, half.data(), half.size() * 2);
        y.experts.shared_gate = matrix(l, "ffn_gate_shexp.weight");
        y.experts.shared_up = matrix(l, "ffn_up_shexp.weight");
        y.experts.shared_down = matrix(l, "ffn_down_shexp.weight");
    }
    last_ = mixer("output_hc_", "norm.weight");
    if (drafts()) {
        const auto t = [&](const char* n) -> const rdna4::Tensor& { return weights_.layer(c_.layers, n); };
        const auto both = values(t("nextn.eh_proj.weight"));
        Rows8 token, hidden;
        for (std::size_t r = 0; r < std::size_t(E); ++r) {
            token.add(std::span(both).subspan(2 * r * E, std::size_t(E)));
            hidden.add(std::span(both).subspan((2 * r + 1) * E, std::size_t(E)));
        }
        draft_.token = upload(token, E, std::size_t(E));
        draft_.hidden = upload(hidden, E, std::size_t(E));
        draft_.token_norm = floats(t("nextn.enorm.weight"));
        draft_.hidden_norm = floats(t("nextn.hnorm.weight"));
        draft_.last = mixer("blk." + std::to_string(c_.layers) + ".nextn.hc_head_", "norm.weight");
        const auto n = std::size_t(M) * E;
        draft_.embedded = dense_.of<float>(n);
        draft_.from_token = dense_.of<float>(n);
        draft_.from_hidden = dense_.of<float>(n * kStreams);
        draft_.x = dense_.of<float>(n * kStreams);
        draft_.token_act = dense_.of<Act>(n / 32);
        draft_.hidden_act = dense_.of<Act>(n * kStreams / 32);
        draft_.steps = dense_.of<Step>(std::size_t(M) + 1);
        draft_.ids = dense_.of<int>(std::size_t(M) * c_.top);
    }
    if (!opt_.drafter.empty()) load_drafter(opt_.drafter);
    const auto& head = weights_.at("output.weight");
    head_type_ = quant::QType(head.type);
    head_ = dense_.take(head.bytes);
    const auto head_bytes = bytes_of(head);
    upload(head_, head_bytes.data(), head.bytes);
    const auto& table = weights_.at("token_embd.weight");
    if (!reads_embedding(table.type)) throw std::runtime_error("token embeddings have an unexpected format");
    embedding_type_ = table.type;
    embedding_ = Pinned(table.bytes);
    files_[table.shard]->read(embedding_.host<void>(), table.offset, table.bytes);

    const auto acts = [&](std::size_t values) { return dense_.of<Act>(std::size_t(M) * values / 32); };
    const auto rows = [&](std::size_t values) { return dense_.of<float>(std::size_t(M) * values); };
    step_ = dense_.of<Step>(1);
    x_ = rows(std::size_t(kStreams) * E);
    n_ = rows(std::size_t(kStreams) * E);
    nq_ = acts(std::size_t(kStreams) * E);
    low_ = rows(std::size_t(c_.low_rank + kStreams));
    h_ = rows(std::size_t(E));
    hq_ = acts(std::size_t(E));
    b_ = rows(std::size_t(E));
    wide_ = rows(std::size_t(std::max({c_.channels() + c_.inner, 2 * c_.heads * kHeadDim, 2 * kStreams * E})));
    gates_ = rows(std::size_t(2 * c_.linear_heads));
    q_ = dense_.of<std::uint16_t>(std::size_t(M) * c_.heads * kHeadDim);
    best_ = rows(1);
    candidates_ = dense_.of<Candidates>(1);
    candidates_host_ = Pinned(sizeof(Candidates));
    pick_ = dense_.take(std::size_t(M) * kPickScratch);
    ok(rdna4::runtime::clear_device(pick_, std::size_t(M) * kPickScratch), "scratch");
    index_q_ = rows(std::size_t(kIndexHeads) * kIndexDim);
    pool_score_ = rows(std::size_t(pool_stride(int(opt_.context))));
    pool_space_ = dense_.take(pool_space(M, int(opt_.context)));
    ok(rdna4::runtime::clear_device(pool_space_, pool_space(M, int(opt_.context))), "scratch");
    pool_list_ = dense_.of<int>(std::size_t(M) * kListed);
    kv_ = rows(std::size_t(2 * kKvHeads * kHeadDim));
    index_ = rows(std::size_t(kIndexDim));
    mid_ = acts(std::size_t(std::max(c_.inner, c_.heads * kHeadDim)));
    act_ = acts(std::size_t(c_.top + 1) * c_.ff);
    router_ = rows(std::size_t(c_.experts + 1));
    route_weights_ = rows(std::size_t(c_.top + 1));
    jobs_ = dense_.of<Job>(std::size_t(M) * c_.top + 1);
    logits_ = rows(std::size_t(c_.vocab));
    ids_ = dense_.of<int>(std::size_t(c_.layers) * M * c_.top);
    meeting_ = dense_.of<Meeting>(1);
    ok(rdna4::runtime::clear_device(meeting_, sizeof(Meeting)), "scratch");
    partial_ = dense_.of<float>(attn_scratch(M, c_.heads, kListed / kChunkPools));
    io_ = Pinned(sizeof(Io));
    if (opt_.times) stamps_ = Pinned(65536 * sizeof(std::uint64_t));
    route_host_ = Pinned(align_up(std::size_t(c_.layers) * M * c_.top * sizeof(int), 16));
    if (opt_.batch % kTileRows) throw std::invalid_argument("the batch size has to be a multiple of 64");
    if (opt_.batch) {
        const auto n = std::size_t(opt_.batch);
        batch_score_ = dense_.of<float>(std::size_t(kAttend) * std::size_t(pool_stride(int(opt_.context))));
        batch_list_ = dense_.of<int>(std::size_t(kAttend) * kListed);
        batch_host_.reset(new BatchHost{Pinned(align_up(n * sizeof(int), 16)), Pinned(align_up((n + 4) * sizeof(int[3]), 16)),
                                        Pinned(align_up((n / kAttend + 2) * sizeof(Step), 16)), Pinned(align_up(n * c_.top * sizeof(int), 16)),
                                        Pinned(align_up(n * (c_.top + 1) * sizeof(int), 16)),
                                        Pinned(align_up((n * (c_.top + 1) / kTileRows + c_.experts + 2) * sizeof(Tile), 16)),
                                        Pinned(n * E * sizeof(float)), Pinned(n * E * sizeof(float)), std::vector<int>(std::size_t(c_.experts) + 1)});
    }
    ngram_host_ = Pinned(std::size_t(M) * E * sizeof(float));
    logits_host_ = Pinned(std::size_t(M) * c_.vocab * sizeof(float));
}

void EngineImpl::load_experts(rdna4::LoadPhases& phases) {
    const int layers = int(layers_.size());
    std::map<Bytes, int> kinds;
    std::vector<int> kind_of;
    std::vector<Bytes> total, records;
    for (int l = 0; l < layers; ++l) {
        auto& y = layers_[std::size_t(l)];
        const auto &gate = weights_.layer(l, "ffn_gate_exps.weight"), &up = weights_.layer(l, "ffn_up_exps.weight"),
                   &down = weights_.layer(l, "ffn_down_exps.weight");
        if (gate.type != up.type || !expert_format(gate.type, y.experts.gate_up) || !expert_format(down.type, y.experts.down))
            throw std::runtime_error("no kernel for the expert format of layer " + std::to_string(l));
        const Bytes g = gate.bytes / c_.experts, d = down.bytes / c_.experts;
        y.experts.up_at = align_up(g, 256);
        y.experts.down_at = 2 * y.experts.up_at;
        y.experts.down_bytes = d;
        y.experts.ff = c_.ff;
        y.experts.top = c_.top;
        records.push_back(y.experts.down_at + align_up(d, 256));
    }
    merge_records(records);
    for (int l = 0; l < layers; ++l) {
        auto& y = layers_[std::size_t(l)];
        y.record = records[std::size_t(l)];
        const auto [kind, fresh] = kinds.emplace(y.record, int(kinds.size()));
        if (fresh) total.push_back(0);
        y.kind = kind->second;
        kind_of.push_back(y.kind);
        total[std::size_t(y.kind)] += y.record * c_.experts;
    }
    const auto experts = std::size_t(c_.experts);
    const Bytes sum = std::accumulate(total.begin(), total.end(), Bytes(0));
    largest_record_ = kinds.rbegin()->first;
    const Bytes in_file = std::accumulate(kind_of.begin(), kind_of.end(), Bytes(0), [&, l = 0](Bytes n, int) mutable {
        for (const char* name : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) n += weights_.layer(l, name).bytes;
        ++l;
        return n;
    });
    split_ = opt_.expert_ram && opt_.expert_ram < in_file;
    if (!split_) {
        try {
            for (const auto& y : layers_) records_.emplace_back(y.record * experts);
            phases.mark("pin");
        } catch (const std::runtime_error&) {
            // Windows gives no more. Take what it gave and ordinary memory for the rest.
            Bytes got = 0;
            for (std::size_t l = 0; l < records_.size(); ++l) got += layers_[l].record * experts;
            records_.clear();
            (void)hipGetLastError();
            // A large per-layer allocation can fail even when smaller pieces fit.
            // Reserve room for the inbox and retry within the original host budget.
            const Bytes budget = opt_.expert_ram ? std::min(opt_.expert_ram, sum) : sum;
            opt_.expert_ram = got >= 4096 * MiB ? got - 1024 * MiB : std::min(budget, 2048 * MiB);
            opt_.expert_loose = budget - opt_.expert_ram;
            split_ = true;
        }
    }
    if (!split_) {
        parallel(std::size_t(layers) * experts * 3, 16, [&](std::size_t i) {
            const Key k{int(i / 3 / experts), int(i / 3 % experts)};
            fetch_part(k, int(i % 3), record_of(k));
        });
        phases.mark("read");
    }

    table_ = dense_.of<std::uint64_t>(std::size_t(layers) * experts);
    slot_at_.resize(kinds.size());
    offered_.resize(kinds.size());
    taken_before_.resize(kinds.size());
    crowded_.resize(kinds.size());
    spares_ = dense_.of<std::uint8_t>(spare_bytes());
    spares_host_ = Pinned(spare_bytes());
    taken_host_ = Pinned(kinds.size() * kSpares * (split_ ? 2 : 1) * sizeof(int));
    for (auto* e : {&copied_, &backed_}) ok(hipEventCreateWithFlags(e, hipEventDisableTiming), "event");
    for (auto& c : chunks_)
        for (auto* e : {&c.filled, &c.used}) ok(hipEventCreateWithFlags(e, hipEventDisableTiming), "event");
    std::size_t free = 0, all = 0;
    ok(hipMemGetInfo(&free, &all), "device memory");
    Bytes budget = free > opt_.reserve ? free - opt_.reserve : 0;
    if (opt_.expert_vram) budget = std::min(budget, opt_.expert_vram);
    budget = std::min(budget, sum);
    std::vector<int> count(kinds.size());
    lend_class_ = int(std::max_element(total.begin(), total.end()) - total.begin());
    if (opt_.batch) {
        // Batches may take up to a third of the slots, all from one class.
        const auto lender = std::size_t(lend_class_);
        const Bytes share = Bytes(double(budget) * double(total[lender]) / double(sum)), record = largest_record_;
        const Bytes most = std::min(budget / 3, share - std::min(share, record));
        while (opt_.batch > kTileRows && batch_bytes(opt_.batch) > most) opt_.batch = std::max(kTileRows, opt_.batch / 2 / kTileRows * kTileRows);
        if (batch_bytes(opt_.batch) > most) opt_.batch = 0;
    }
    for (const auto& [record, kind] : kinds) {
        const auto n = std::min<Bytes>(Bytes(double(budget) * double(total[std::size_t(kind)]) / double(sum)) / record, total[std::size_t(kind)] / record);
        count[std::size_t(kind)] = int(n);
        for (Bytes left = n; left;) {
            auto part = std::min<Bytes>(left, Bytes(512) * MiB / record);
            const bool lend = opt_.batch && kind == lend_class_ && left == n;
            if (lend) part = lend_slots_ = int(std::min<Bytes>(left, (batch_bytes(opt_.batch) + record - 1) / record));
            const auto base = reinterpret_cast<std::uint64_t>(slots_.take(part * record));
            if (lend) lend_at_ = reinterpret_cast<std::uint8_t*>(base);
            for (Bytes s = 0; s < part; ++s) slot_at_[std::size_t(kind)].push_back(base + s * record);
            left -= part;
        }
    }
    patches_ = Pinned(Bytes(2 * lend_slots_ + 1 + kSaves + (opt_.peer < 0 ? 0 : c_.experts * layers)) * sizeof(Patch));
    cache_ = std::make_unique<ExpertCache>(c_.experts, kind_of, count);
    // Without a profile every layer gets the same share.
    std::vector<std::uint64_t> table(std::size_t(layers) * experts);
    std::vector<int> used(kinds.size());
    if (split_) place_all(kind_of, count, total, sum, table, phases);
    else
        for (int e = 0; e < c_.experts; ++e)
            for (int l = 0; l < layers; ++l) {
                const auto& y = layers_[std::size_t(l)];
                auto& u = used[std::size_t(y.kind)];
                table[std::size_t(l) * experts + e] = home({l, e});
                if (u == count[std::size_t(y.kind)]) continue;
                cache_->put({l, e}, u);
                const auto to = slot_at_[std::size_t(y.kind)][std::size_t(u++)];
                ok(hipMemcpyAsync(reinterpret_cast<void*>(to), record_of({l, e}), y.record,
                                  hipMemcpyHostToDevice, copies_), "expert upload");
                table[std::size_t(l) * experts + e] = to;
            }
    ok(hipStreamSynchronize(copies_), "expert upload");
    upload(table_, table.data(), table.size() * sizeof(std::uint64_t));
    open_peer(kind_of);
    if (peer_) {
        fill_peer();
    }
    phases.mark("experts");
    stats_.slots = std::size_t(std::accumulate(count.begin(), count.end(), 0));
    stats_.experts = table.size();
    stats_.vram = dense_.total() + slots_.total();
}
} // namespace qx
