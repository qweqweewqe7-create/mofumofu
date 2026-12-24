// DFlash-2 drafter: loads it and drafts blocks of tokens from what the target's layers hold.
#include "impl.hpp"

#include "../gemma4/gguf.hpp"

#include <cstring>
#include <map>

namespace qx {
void EngineImpl::load_drafter(const std::filesystem::path& file) {
    const auto index = rdna4::inspect(file);
    g4::GGUFFile f;
    std::string err;
    if (!f.open(file.string(), err)) throw std::runtime_error("drafter: " + err);
    const auto fail = [](const std::string& why) { throw std::runtime_error("this drafter does not fit the model: " + why); };
    if (f.get_str("general.architecture") != "dflash") fail("not a DFlash file");
    const auto number = [&](const char* key) {
        if (!f.has_kv(std::string("dflash.") + key)) fail(std::string("no ") + key);
        return int(f.get_u32(std::string("dflash.") + key));
    };
    auto& d = block_;
    d.shape = {number("embedding_length"), number("attention.head_count"), number("attention.head_count_kv"), number("feed_forward_length"),
               number("conv_group_size"), f.get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f)};
    d.window = number("attention.sliding_window");
    d.mask = int(f.get_u32("tokenizer.ggml.mask_token_id", 0xffffffffu));
    const auto& s = d.shape;
    const int layers = number("block_count"), E = s.E;
    if (E != c_.E || number("attention.key_length") != kBlockHead || number("attention.value_length") != kBlockHead || E % 256 || s.ff % 64 || s.kv_heads < 1 ||
        s.heads != 4 * s.kv_heads || layers < 1 || number("block_size") < kBlockRows || number("conv_kernel_size") != 2 || s.group < 1 || E % s.group ||
        number("selector_rank") != kSelectorRank || number("selector_top_k") != kChoices || d.window < 1 || d.window > kTapCells || d.mask < 0 || d.mask >= c_.vocab)
        fail("unexpected shape");
    const auto* taps = f.get_kv("dflash.target_layers");
    if (const auto* u = taps ? std::get_if<std::vector<std::uint64_t>>(&taps->data) : nullptr) d.taps.assign(u->begin(), u->end());
    else if (const auto* i = taps ? std::get_if<std::vector<std::int64_t>>(&taps->data) : nullptr) d.taps.assign(i->begin(), i->end());
    for (const int l : d.taps)
        if (l < 1 || l >= c_.layers || l == c_.ngram_layer) fail("it reads layer " + std::to_string(l));
    if (d.taps.empty() || !std::is_sorted(d.taps.begin(), d.taps.end())) fail("no target layers");

    // Its tensors are read like the model's own.
    const auto shard = std::uint32_t(files_.size());
    for (const auto& p : index.files) files_.push_back(std::make_unique<File>(p));
    std::map<std::string, rdna4::Tensor> tensors;
    for (auto t : index.tensors) {
        t.shard += shard;
        tensors.emplace(t.name, t);
    }
    const auto at = [&](const std::string& name, int width, int rows) -> const rdna4::Tensor& {
        const auto i = tensors.find(name);
        if (i == tensors.end()) fail("no tensor " + name);
        Bytes count = 1;
        for (const auto n : i->second.dimensions) count *= n;
        if (i->second.dimensions.at(0) != Bytes(width) || count != Bytes(width) * Bytes(rows)) fail("shape of " + name);
        return i->second;
    };
    const auto kept = [&](std::initializer_list<const rdna4::Tensor*> parts) {
        auto r = raw(parts, true);
        if (r.empty()) fail("no kernel for the format of " + (*parts.begin())->name);
        return r;
    };
    d.join = kept({&at("fc.weight", d.width(), E)});
    d.join_norm = floats(at("enc.output_norm.weight", E, 1));
    d.last_norm = floats(at("output_norm.weight", E, 1));
    d.selector = matrix({&at("selector_hidden.weight", E, kSelectorRank)});
    std::vector<float> freqs(kBlockHead / 2);
    const double base = f.get_f32("dflash.rope.freq_base", 10000.0f);
    for (std::size_t i = 0; i < freqs.size(); ++i) freqs[i] = float(std::pow(base, -2.0 * double(i) / kBlockHead));
    auto* d_freqs = dense_.of<float>(freqs.size());
    upload(d_freqs, freqs.data(), freqs.size() * sizeof(float));
    const int mix = 4 * E / s.group;
    for (int l = 0; l < layers; ++l) {
        const auto t = [&](const char* name, int width, int rows) { return &at("blk." + std::to_string(l) + "." + name, width, rows); };
        const int heads = s.heads * kBlockHead, kv = s.kv_heads * kBlockHead;
        auto& y = d.layers.emplace_back();
        y.qkv = kept({t("attn_q.weight", E, heads), t("attn_k.weight", E, kv), t("attn_v.weight", E, kv)});
        if (y.qkv.size() == 1) {
            const auto row = quant::row_bytes(quant::QType(y.qkv[0].type), E);
            y.kv = {{y.qkv[0].type, static_cast<std::uint8_t*>(y.qkv[0].w) + std::size_t(heads) * row, 2 * kv}};
        } else if (y.qkv[0].rows == heads) y.kv.assign(y.qkv.begin() + 1, y.qkv.end());
        else fail("formats of its attention layers");
        y.out = kept({t("attn_output.weight", heads, E)});
        y.gate_up = kept({t("ffn_gate.weight", E, s.ff), t("ffn_up.weight", E, s.ff)});
        y.down = kept({t("ffn_down.weight", s.ff, E)});
        y.attn_mix = matrix({t("attn_conv_proj.weight", E, mix)});
        y.ff_mix = matrix({t("ffn_conv_proj.weight", E, mix)});
        y.attn_base = floats(*t("attn_conv_base", E, 4));
        y.ff_base = floats(*t("ffn_conv_base", E, 4));
        y.attn_norm = floats(*t("attn_norm.weight", E, 1));
        y.ff_norm = floats(*t("ffn_norm.weight", E, 1));
        y.norms = {floats(*t("attn_q_norm.weight", kBlockHead, 1)), floats(*t("attn_k_norm.weight", kBlockHead, 1)), d_freqs};
    }
    // A draft reads a hundred rows of the two codebooks: they stay in host memory.
    const auto rows = std::size_t(c_.vocab), bytes = rows * kSelectorRank, scales = rows * kSelectorRank / 32 * 2;
    d.codes = Pinned(2 * (bytes + scales));
    int part = 0;
    for (const char* name : {"selector_predecessor.weight", "selector_successor.weight"}) {
        const auto v = values(at(name, kSelectorRank, c_.vocab));
        const auto q = (bytes + scales) * std::size_t(part);
        parallel(rows, 16, [&](std::size_t r) {
            Rows8 row;
            row.add(std::span(v).subspan(r * kSelectorRank, kSelectorRank));
            std::memcpy(d.codes.host<std::int8_t>() + q + r * kSelectorRank, row.q.data(), kSelectorRank);
            std::memcpy(d.codes.host<std::int8_t>() + q + bytes + r * kSelectorRank / 16, row.d.data(), kSelectorRank / 16);
        });
        (part++ ? d.next : d.previous) = {d.codes.device<std::int8_t>() + q, reinterpret_cast<std::uint16_t*>(d.codes.device<std::int8_t>() + q + bytes), c_.vocab};
    }
    d.tokens = Pinned(kBlockRows * sizeof(int));

    const auto cells = std::size_t(layers) * s.kv_heads * kBlockCells * kBlockHead;
    d.cache = {dense_.of<std::uint16_t>(cells), dense_.of<std::uint16_t>(cells)};
    const auto row = [&](std::size_t values) { return dense_.of<float>(std::size_t(kBlockRows) * values); };
    d.waiting = dense_.of<float>(std::size_t(kWaiting) * d.width());
    d.x = row(E);
    d.n = row(E);
    d.dyn = row(mix);
    d.y = row(std::max({d.inputs(), 2 * s.ff, E}));
    d.logits = row(c_.vocab);
    d.choice = row(block_choice_scratch(c_.vocab));
    d.gate = row(kSelectorRank);
    d.scratch = dense_.of<float>(block_scratch(s.heads, s.kv_heads));
    d.act = dense_.of<Act>(std::size_t(kBlockRows) * d.width() / 32);
    d.mid = dense_.of<Act>(std::size_t(kBlockRows) * std::max(s.heads * kBlockHead, s.ff) / 32);
    d.q = dense_.of<std::uint16_t>(std::size_t(kBlockRows) * s.heads * kBlockHead);
}

void EngineImpl::tap_rows(int l, int M) {
    if (!blocks()) return;
    const auto& d = block_;
    for (std::size_t k = 0; k < d.taps.size(); ++k)
        if (d.taps[k] == l) launch_tap(stream_, x_, d.waiting + std::size_t(tapped_) * d.width() + k * d.shape.E, nullptr, d.width(), M, d.shape.E);
}
void EngineImpl::tap_batch(int l, int from, int count) {
    const auto& d = block_;
    for (std::size_t k = 0; k < d.taps.size(); ++k)
        if (d.taps[k] == l)
            launch_tap(stream_, batch_.x + std::size_t(from) * kStreams * d.shape.E, nullptr, batch_.taps + k * d.shape.E, d.width(), count, d.shape.E);
}
void EngineImpl::flush_taps() {
    const auto& d = block_;
    const int first = pos_ - tapped_;
    for (int at = 0, n; at < tapped_; at += n) {
        n = std::min(kBlockRows, tapped_ - at);
        g4::launch_quantize_q8_1(stream_, d.waiting + std::size_t(at) * d.width(), d.act, n, d.width());
        raw_product(d.join, d.act, d.x, n, d.width());
        g4::launch_rms_norm_q8_1(stream_, d.x, d.join_norm, d.act, nullptr, n, d.shape.E, d.shape.eps);
        for (std::size_t l = 0; l < d.layers.size(); ++l) {
            const auto& y = d.layers[l];
            raw_product(y.kv, d.act, d.y, n, d.shape.E);
            launch_block_store(stream_, y.norms, d.y, d.inputs() - d.first_kv(), nullptr, d.cache, int(l), first + at, false, n, 0, d.shape.kv_heads, d.shape.eps);
        }
    }
    if (tapped_) mark("draft context");
    ring_top_ = std::max(ring_top_, pos_);
    tapped_ = 0;
}
// The rows of a batch from row `from` on.
void EngineImpl::flush_taps(int from, int count) {
    const auto& d = block_;
    const auto& w = batch_;
    if (from) ring_from_ = pos_ + from;
    if (!count) return;
    raw_product(d.join, w.taps, w.b, count, d.width());
    launch_norm16(stream_, w.b, d.join_norm, w.h, count, d.shape.E, d.shape.eps);
    for (std::size_t l = 0; l < d.layers.size(); ++l) {
        const auto& y = d.layers[l];
        raw_product(y.kv, w.h, w.up, count, d.shape.E);
        launch_block_store(stream_, y.norms, w.up, d.inputs() - d.first_kv(), nullptr, d.cache, int(l), pos_ + from, false, count, 0, d.shape.kv_heads, d.shape.eps);
    }
    ring_top_ = std::max(ring_top_, pos_ + from + count);
    mark("batch drafter");
}

void EngineImpl::draft_block(std::int32_t next, std::span<std::int32_t> tokens, std::span<float> probability) {
    const int count = int(tokens.size());
    const auto& d = block_;
    const auto& c = d.shape;
    if (open_ || count < 1 || count >= kBlockRows || probability.size() != tokens.size() || next < 0 || next >= c_.vocab || pos_ + count >= int(opt_.context))
        throw std::invalid_argument("invalid draft");
    ok(hipSetDevice(opt_.device), "device");
    const auto s = stream_;
    if (opt_.times) stages_.clear();
    mark("");
    flush_taps();
    std::fill_n(d.tokens.host<int>(), kBlockRows, d.mask);
    *d.tokens.host<int>() = next;
    launch_embed(s, embedding_.device<void>(), embedding_super_, d.tokens.device<int>(), d.x, 1, kBlockRows, c.E);
    const auto weights = [&](const Mat8& w) { // Sums of the convolution depend on the row.
        for (int m = 0; m < kBlockRows; m += kMaxRows)
            launch_gemv8(s, {w, d.dyn + std::size_t(m) * w.rows}, {}, {}, d.act + std::size_t(m) * c.E / 32, std::min(kMaxRows, kBlockRows - m), c.E);
    };
    launch_block_next(s, d.x, nullptr, nullptr, nullptr, d.layers[0].attn_norm, d.n, d.act, c);
    for (std::size_t l = 0; l < d.layers.size(); ++l) {
        const auto& y = d.layers[l];
        weights(y.attn_mix);
        launch_block_conv(s, d.n, d.dyn, y.attn_base, d.act, c);
        mark("draft conv");
        raw_product(y.qkv, d.act, d.y, kBlockRows, c.E);
        mark("draft qkv");
        launch_block_store(s, y.norms, d.y, d.inputs(), d.q, d.cache, int(l), pos_, true, kBlockRows, c.heads, c.kv_heads, c.eps);
        launch_block_attn(s, d.cache, int(l), d.q, d.scratch, d.mid, pos_, ring_from_, d.window, c.heads, c.kv_heads);
        mark("draft attn");
        raw_product(y.out, d.mid, d.y, kBlockRows, c.heads * kBlockHead);
        mark("draft out");
        launch_block_next(s, d.x, d.y, d.dyn, y.attn_base, y.ff_norm, d.n, d.act, c);
        weights(y.ff_mix);
        launch_block_conv(s, d.n, d.dyn, y.ff_base, d.act, c);
        mark("draft conv");
        raw_product(y.gate_up, d.act, d.y, kBlockRows, c.E);
        launch_block_gate(s, d.y, d.mid, kBlockRows, c.ff);
        raw_product(y.down, d.mid, d.y, kBlockRows, c.ff);
        mark("draft ff");
        launch_block_next(s, d.x, d.y, d.dyn, y.ff_base, l + 1 < d.layers.size() ? d.layers[l + 1].attn_norm : d.last_norm, d.n, d.act, c);
    }
    const auto* rows = d.act + c.E / 32; // The first row stands for `next`.
    gd::launch_gemv(s, head_type_, head_, rows, d.logits, count, c_.vocab, c.E);
    mark("draft head");
    for (int m = 0; m < count; m += kMaxRows)
        launch_gemv8(s, {d.selector, d.gate + std::size_t(m) * kSelectorRank}, {}, {}, rows + std::size_t(m) * c.E / 32, std::min(kMaxRows, count - m), c.E);
    launch_block_choose(s, d.logits, d.choice, d.gate, d.previous, d.next, next, io_.device<Io>()->drafted, count, c_.vocab);
    mark("draft choice");
    done_.arm(s);
    ok(done_.wait(s), "draft");
    if (opt_.times) report_marks();
    const auto* picks = io_.host<Io>()->drafted;
    for (int i = 0; i < count; ++i) {
        tokens[std::size_t(i)] = picks[i].token;
        probability[std::size_t(i)] = picks[i].broken ? 0.0f : picks[i].probability;
    }
}
} // namespace qx
