#include "reference.hpp"

#include "../muse_glimmer/kv_q8.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace rdna4::inkling2 {
namespace {
void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("Inkling reference: ") + what);
}
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

double sum_squares(In x) {
    double sum = 0;
    for (const float v : x) {
        const float square = v * v;
        sum += square;
    }
    return sum;
}

// Row-major FP32 matrix times vector.
void multiply(In m, In x, Out y) {
    require(m.size() == x.size() * y.size(), "matrix shape");
    for (std::size_t r = 0; r < y.size(); ++r) y[r] = dot(m.data() + r * x.size(), x.data(), x.size());
}
} // namespace

void rms_norm(In x, In weight, float eps, Out y) {
    require(y.size() == x.size() && (weight.empty() || weight.size() == x.size()), "rms_norm shape");
    const auto mean = static_cast<float>(sum_squares(x) / double(x.size()));
    const float scale = 1.f / std::sqrt(mean + eps);
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] = x[i] * scale;
        if (!weight.empty()) y[i] *= weight[i];
    }
}

void clip_l2(In x, In scale, float limit, Out y) {
    require(y.size() == x.size() && (scale.empty() || scale.size() == x.size()), "clip_l2 shape");
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = scale.empty() ? x[i] : x[i] * scale[i];
    const float inverse = 1.f / std::max(std::sqrt(static_cast<float>(sum_squares(y))), limit);
    for (float& v : y) {
        v *= inverse;
        v *= limit;
    }
}

float position_tau(std::uint32_t position, std::uint32_t floor, float alpha) {
    const float ratio = (static_cast<float>(position) + 1.f) * (1.f / static_cast<float>(floor));
    return std::log(std::max(1.f, ratio)) * alpha + 1.f;
}

float situ(float gate, float up, float beta, float linear_beta) {
    const float g = std::tanh(gate * (1.f / beta)) * beta * sigmoid(gate);
    const float u = std::tanh(up * (1.f / linear_beta)) * linear_beta;
    return g * u;
}

float soft_cap(float logit, float cap) { return std::tanh(logit * (1.f / cap)) * cap; }

void depth_mix(std::span<const Row> blocks, In x, In queries, Out out) {
    const auto n = x.size();
    require(n && queries.size() % n == 0 && out.size() == queries.size(), "depth_mix shape");
    std::vector<Row> states;
    for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) rms_norm(*it, {}, 1e-6f, states.emplace_back(n));
    rms_norm(x, {}, 1e-6f, states.emplace_back(n));
    const float scale = 1.f / std::sqrt(static_cast<float>(n));
    std::vector<float> p(states.size());
    for (std::size_t q = 0; q < queries.size(); q += n) {
        for (std::size_t s = 0; s < states.size(); ++s) p[s] = dot(states[s].data(), queries.data() + q, n) * scale;
        const float top = *std::ranges::max_element(p);
        double sum = 0;
        for (float& v : p) sum += v = std::exp(v - top);
        const auto inverse = static_cast<float>(1.0 / sum);
        for (std::size_t i = 0; i < n; ++i) {
            float value = 0;
            for (std::size_t s = 0; s < states.size(); ++s) value += p[s] * inverse * states[s][i];
            out[q + i] = value;
        }
    }
}

void control(In u, In m, In down, In forget, In gain, Out out) {
    const auto n = u.size(), rank = forget.size() / n;
    require(m.size() == n && out.size() == n && gain.size() == forget.size() && down.size() == 2 * n * rank, "control shape");
    Row joined(2 * n), a(rank), f(n), g(n);
    rms_norm(u, {}, 1e-6f, Out(joined).first(n));
    rms_norm(m, {}, 1e-6f, Out(joined).subspan(n));
    multiply(down, joined, a);
    multiply(forget, a, f);
    multiply(gain, a, g);
    for (std::size_t i = 0; i < n; ++i) {
        const float kept = u[i] - std::tanh(f[i]) * u[i];
        out[i] = kept + std::tanh(g[i]) * m[i];
    }
}

void short_conv(In z, In weight, In dynamic, std::uint32_t taps, Out history, Out out) {
    const auto channels = z.size(), past = std::size_t(taps - 1);
    require(taps >= 2 && weight.size() == channels * taps && history.size() == channels * past && out.size() == channels &&
            dynamic.size() % taps == 0, "short_conv shape");
    const auto heads = dynamic.size() / taps, head_size = heads ? channels / heads : channels;
    require(!heads || channels % heads == 0, "short_conv heads");
    const float scale = 1.f / std::sqrt(static_cast<float>((heads ? 2 : 1) * taps + 1));
    // Input `lag` steps ago.
    const auto input = [&](std::size_t lag, std::size_t channel) {
        return lag ? history[(past - lag) * channels + channel] : z[channel];
    };
    for (std::size_t i = 0; i < channels; ++i) {
        float sum = 0;
        for (std::size_t tap = 0; tap < taps; ++tap) sum += input(past - tap, i) * weight[i * taps + tap];
        for (std::size_t lag = 0; heads && lag < taps; ++lag) sum += input(lag, i) * dynamic[i / head_size * taps + lag];
        out[i] = (z[i] + sum) * scale;
    }
    std::memmove(history.data(), history.data() + channels, (past - 1) * channels * sizeof(float));
    std::ranges::copy(z, history.begin() + std::ptrdiff_t((past - 1) * channels));
}

void attend(const AttentionHead& h, const std::function<In(std::uint32_t)>& key,
            const std::function<In(std::uint32_t)>& value, Out out) {
    require(h.first <= h.position && h.rel_bias.size() == h.extent * h.relative.size(), "attention shape");
    const float scale = 1.f / std::sqrt(static_cast<float>(h.query.size()));
    std::vector<float> scores;
    float top = h.sink;
    for (auto cell = h.first; cell <= h.position; ++cell) {
        const auto distance = h.position - cell;
        float score = dot(h.query.data(), key(cell).data(), h.query.size()) * scale;
        if (distance < h.extent)
            score += dot(h.relative.data(), h.rel_bias.data() + distance * h.relative.size(), h.relative.size());
        scores.push_back(score);
        top = std::max(top, score);
    }
    double sum = std::exp(h.sink - top);
    for (float& s : scores) sum += s = std::exp(s - top);
    const auto inverse = static_cast<float>(1.0 / sum);
    std::ranges::fill(out, 0.f);
    for (std::size_t j = 0; j < scores.size(); ++j) {
        const auto row = value(h.first + static_cast<std::uint32_t>(j));
        const float p = scores[j] * inverse;
        for (std::size_t i = 0; i < out.size(); ++i) out[i] += p * row[i];
    }
}

std::vector<Route> route_experts(In logits, In bias, std::uint32_t active, float scale) {
    require(logits.size() == bias.size() && active && active <= logits.size(), "router shape");
    std::vector<float> p(logits.size()), biased(logits.size());
    for (std::size_t i = 0; i < p.size(); ++i) {
        p[i] = sigmoid(logits[i]);
        biased[i] = p[i] + bias[i];
    }
    std::vector<std::uint32_t> order(p.size());
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::stable_sort(order, [&](auto a, auto b) { return biased[a] > biased[b]; });
    order.resize(active);
    float sum = 0;
    for (const auto e : order) sum += p[e];
    sum += 1e-20f;
    std::vector<Route> out;
    for (const auto e : order) out.push_back({e, p[e] / sum * scale});
    return out;
}

std::size_t Matrix::row_bytes() const {
    switch (type) {
    case kF32: return cols * 4;
    case kBF16: return cols * 2;
    case kQ8_0: return cols / 32 * 34;
    case kNVFP4: return nvfp4_row_bytes(cols);
    default: throw std::invalid_argument("Inkling reference: unsupported GGML type " + std::to_string(type));
    }
}
Matrix Matrix::slice(std::size_t index) const {
    require(index < count, "expert out of range");
    return {type, cols, rows, 1, data + index * rows * row_bytes()};
}

void decode_row(const Matrix& m, std::size_t row, float* out) {
    const auto* src = m.data + row * m.row_bytes();
    if (m.type == kF32) std::memcpy(out, src, m.cols * 4);
    else if (m.type == kNVFP4) nvfp4_unpack(src, out, m.cols);
    else if (m.type == kBF16) {
        for (std::size_t i = 0; i < m.cols; ++i) {
            std::uint16_t half;
            std::memcpy(&half, src + 2 * i, 2);
            out[i] = std::bit_cast<float>(std::uint32_t(half) << 16);
        }
    } else {
        for (std::size_t block = 0; block < m.cols / 32; ++block, src += 34) {
            std::uint16_t half;
            std::memcpy(&half, src, 2);
            const float scale = kvq8::fp16_decode(half);
            for (std::size_t i = 0; i < 32; ++i)
                out[32 * block + i] = static_cast<float>(static_cast<std::int8_t>(src[2 + i])) * scale;
        }
    }
}

Row decode(const Matrix& m) {
    Row out(m.cols * m.rows);
    for (std::size_t r = 0; r < m.rows; ++r) decode_row(m, r, out.data() + r * m.cols);
    return out;
}

void multiply(const Matrix& m, In x, Out y, float side_scale) {
    require(x.size() == m.cols && y.size() <= m.rows, "matrix shape");
    if (m.type == kNVFP4) return nvfp4_gemv(m.data, y.size(), m.cols, x.data(), y.data(), side_scale);
    Row row(m.cols);
    for (std::size_t r = 0; r < y.size(); ++r) {
        decode_row(m, r, row.data());
        y[r] = dot(row.data(), x.data(), x.size()) * side_scale;
    }
}

void run_expert(const Matrix& gate_up, const Matrix& down, float gate_up_scale, float down_scale, In x, float beta,
                float linear_beta, Out y) {
    require(gate_up.rows == 2 * down.cols, "expert shape");
    Row both(gate_up.rows), hidden(down.cols);
    multiply(gate_up, x, both, gate_up_scale);
    for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = situ(both[i], both[hidden.size() + i], beta, linear_beta);
    multiply(down, hidden, y, down_scale);
}

struct Reference::Layer {
    Matrix q, k, v, r, gate, o, sink, k_conv_proj, v_conv_proj, gate_up, down;
    Row k_conv, v_conv, attn_conv, ffn_conv, q_clip, rel_clip, rel_bias;
    Row q_norm, k_norm, v_norm, attn_query, ffn_query, ffn_norm, router, router_bias, gate_up_scale, down_scale;
    Row messages;
    struct Control { Row down, forget, gain; } control[4]; // Q, K, V, FFN.
};

Reference::Reference(Inkling2Config config, Weights weights, KvFormat kv) : c_(config), weights_(std::move(weights)), kv_(kv) {
    const auto row = [&](const std::string& name) { return decode(at(name)); };
    input_norm_ = row("token_embd_norm.weight");
    output_norm_ = row("output_norm.weight");
    output_query_ = row("output_res_query.weight");
    for (std::uint32_t i = 0; i < c_.layers; ++i) {
        const auto p = "blk." + std::to_string(i) + ".";
        auto l = std::make_shared<Layer>();
        l->q = at(p + "attn_q.weight");
        l->k = at(p + "attn_k.weight");
        l->v = at(p + "attn_v.weight");
        l->r = at(p + "attn_rel.weight");
        l->gate = at(p + "attn_gate.weight");
        l->o = at(p + "attn_output.weight");
        l->sink = at(p + "attn_sink_proj.weight");
        l->gate_up = at(p + "ffn_gate_up_exps.weight");
        l->down = at(p + "ffn_down_exps.weight");
        l->k_conv = row(p + "attn_k_conv.weight");
        l->v_conv = row(p + "attn_v_conv.weight");
        l->attn_conv = row(p + "attn_post_conv.weight");
        l->ffn_conv = row(p + "ffn_post_conv.weight");
        l->q_clip = row(p + "attn_q_clip.weight");
        l->rel_clip = row(p + "attn_rel_clip.weight");
        l->rel_bias = row(p + "attn_rel_bias.weight");
        if (c_.full(i)) {
            l->q_norm = row(p + "attn_q_inp_norm.weight");
            l->k_norm = row(p + "attn_k_inp_norm.weight");
            l->v_norm = row(p + "attn_v_inp_norm.weight");
            l->k_conv_proj = at(p + "attn_k_conv_proj.weight");
            l->v_conv_proj = at(p + "attn_v_conv_proj.weight");
        } else l->q_norm = l->k_norm = l->v_norm = row(p + "attn_norm.weight");
        if (i) l->attn_query = row(p + "attn_res_query.weight");
        l->ffn_query = row(p + "ffn_res_query.weight");
        l->ffn_norm = row(p + "ffn_norm.weight");
        l->router = row(p + "ffn_gate_inp.weight");
        l->router_bias = row(p + "exp_probs_b.bias");
        const auto scales = [&](const std::string& name) {
            return weights_.contains(name) ? row(name) : Row(c_.experts, 1.f); // Q8_0 experts have none.
        };
        l->gate_up_scale = scales(p + "ffn_gate_up_exps.scale");
        l->down_scale = scales(p + "ffn_down_exps.scale");
        if (c_.looped(i)) {
            l->messages = row(p + "loop_msg_query.weight");
            const char* names[] = {"q", "k", "v", "ffn"};
            for (int j = 0; j < 4; ++j) {
                const auto name = p + "loop_" + names[j] + "_ctrl_";
                l->control[j] = {row(name + "down.weight"), row(name + "forget.weight"), row(name + "gain.weight")};
            }
        }
        layers_.push_back(std::move(l));
    }
    reset();
}

const Matrix& Reference::at(const std::string& name) const {
    const auto it = weights_.find(name);
    if (it == weights_.end()) throw std::invalid_argument("Inkling reference: missing tensor " + name);
    return it->second;
}

void Reference::reset() {
    position_ = 0;
    const std::size_t past = c_.conv_taps - 1, kv = std::size_t(c_.kv_heads) * c_.head_dim;
    slots_.assign(c_.slots(), {Row(past * kv), Row(past * kv), Row(past * c_.hidden), Row(past * c_.hidden), {}, {}});
}

void Reference::store(Slot& slot, Row key, Row value) const {
    for (auto* row : {&key, &value}) {
        if (kv_ == KvFormat::F16)
            for (float& v : *row) v = kvq8::fp16_decode(kvq8::fp16_encode(v));
        else if (kv_ == KvFormat::Q8_0) {
            std::vector<unsigned char> cache(kvq8::cache_bytes(true, c_.kv_heads, c_.head_dim));
            for (std::uint32_t h = 0; h < c_.kv_heads; ++h) kvq8::store_row(cache.data(), c_.kv_heads, c_.head_dim, h, row->data() + h * c_.head_dim);
            for (std::uint32_t h = 0; h < c_.kv_heads; ++h) kvq8::load_row(cache.data(), c_.kv_heads, c_.head_dim, h, row->data() + h * c_.head_dim);
        }
    }
    slot.keys.push_back(std::move(key));
    slot.values.push_back(std::move(value));
}

void Reference::each(std::size_t count, const std::function<void(std::size_t)>& f) const {
    if (parallel) parallel(count, f);
    else for (std::size_t i = 0; i < count; ++i) f(i);
}

void Reference::project(const Matrix& m, In x, Out y, float side_scale) const {
    constexpr std::size_t part = 64;
    each((y.size() + part - 1) / part, [&](std::size_t i) {
        const auto first = i * part, rows = std::min(part, y.size() - first);
        multiply(Matrix{m.type, m.cols, rows, 1, m.data + first * m.row_bytes()}, x, y.subspan(first, rows), side_scale);
    });
}

void Reference::visit(const Visit& at, Row& cur, std::vector<Row>& blocks, In messages) {
    const auto& l = *layers_[at.physical];
    auto& slot = slots_[at.slot];
    const std::size_t n = c_.hidden, kv = std::size_t(c_.kv_heads) * c_.head_dim, qn = std::size_t(c_.heads) * c_.head_dim;
    const bool full = c_.full(at.physical);
    const Row saved = cur;
    if (!messages.empty()) note("messages", at, messages);

    // Inputs of Q, K and V.
    Row in[3];
    if (l.attn_query.empty()) in[0] = in[1] = in[2] = cur;
    else {
        Row mixed(l.attn_query.size());
        depth_mix(blocks, cur, l.attn_query, mixed);
        for (std::size_t j = 0; j < 3; ++j) {
            const auto part = In(mixed).subspan(full ? j * n : 0, n);
            in[j].assign(part.begin(), part.end());
        }
    }
    const Row* norms[] = {&l.q_norm, &l.k_norm, &l.v_norm};
    for (std::size_t j = 0; j < 3; ++j) {
        if (!messages.empty()) {
            const auto& ctrl = l.control[j];
            Row mixed(n);
            control(in[j], messages.subspan(j * n, n), ctrl.down, ctrl.forget, ctrl.gain, mixed);
            in[j] = std::move(mixed);
        }
        Row normed(n);
        rms_norm(in[j], *norms[j], c_.rms_eps, normed);
        in[j] = std::move(normed);
        note(j == 0 ? "attn_q_in" : j == 1 ? "attn_k_in" : "attn_v_in", at, in[j]);
    }

    Row q(qn), r(std::size_t(c_.heads) * c_.rel_dim), k(kv), v(kv), sinks(c_.heads), gate(qn), taps;
    project(l.q, in[0], q);
    project(l.r, in[0], r);
    project(l.sink, in[0], sinks);
    project(l.gate, in[0], gate);
    const auto convolve = [&](const Matrix& weight, const Matrix& proj, In input, In conv, Row& history, Row& out) {
        Row raw(kv);
        project(weight, input, raw);
        taps.assign(full ? std::size_t(c_.conv_taps) * c_.kv_heads : 0, 0.f);
        if (full) project(proj, input, taps);
        short_conv(raw, conv, taps, c_.conv_taps, history, out);
    };
    convolve(l.k, l.k_conv_proj, in[1], l.k_conv, slot.k_history, k);
    convolve(l.v, l.v_conv_proj, in[2], l.v_conv, slot.v_history, v);

    const std::size_t d = c_.head_dim, rd = c_.rel_dim;
    Row keys(kv), values(kv);
    for (std::size_t h = 0; h < c_.kv_heads; ++h) {
        clip_l2(In(k).subspan(h * d, d), {}, c_.qk_clip, Out(keys).subspan(h * d, d));
        rms_norm(In(v).subspan(h * d, d), {}, c_.rms_eps, Out(values).subspan(h * d, d));
    }
    note("k", at, keys);
    note("v", at, values);
    store(slot, std::move(keys), std::move(values));

    const float tau = full ? position_tau(position_, c_.log_scale_floor, c_.log_scale_alpha) : 1.f;
    const auto first = first_visible(c_, at.physical, position_);
    Row attended(qn);
    each(c_.heads, [&](std::size_t h) {
        Row query(d), relative(rd);
        clip_l2(In(q).subspan(h * d, d), In(l.q_clip).subspan(h * d, d), c_.qk_clip, query);
        clip_l2(In(r).subspan(h * rd, rd), In(l.rel_clip).subspan(h * rd, rd), c_.rel_clip, relative);
        for (float& x : query) x *= tau;
        for (float& x : relative) x *= tau;
        const auto group = h / (c_.heads / c_.kv_heads) * d;
        attend({query, relative, sinks[h], position_, first, c_.rel_extent, l.rel_bias},
               [&](std::uint32_t cell) { return In(slot.keys[cell]).subspan(group, d); },
               [&](std::uint32_t cell) { return In(slot.values[cell]).subspan(group, d); }, Out(attended).subspan(h * d, d));
    });
    note("attn", at, attended);
    for (std::size_t i = 0; i < qn; ++i) attended[i] *= sigmoid(gate[i]);
    Row projected(n), branch(n);
    project(l.o, attended, projected);
    short_conv(projected, l.attn_conv, {}, c_.conv_taps, slot.attn_history, branch);
    note("attn_out", at, branch);

    // The first layer of a block starts a new residual stream; the one it got joins the depth stack.
    if (at.physical % c_.block_size == 0) {
        blocks.push_back(saved);
        cur = std::move(branch);
    } else for (std::size_t i = 0; i < n; ++i) cur[i] = saved[i] + branch[i];

    Row x(n), normed(n), logits(c_.experts), sum(n), out(n);
    depth_mix(blocks, cur, l.ffn_query, x);
    if (!messages.empty()) {
        const auto& ctrl = l.control[3];
        Row mixed(n);
        control(x, messages.subspan(3 * n, n), ctrl.down, ctrl.forget, ctrl.gain, mixed);
        x = std::move(mixed);
    }
    rms_norm(x, l.ffn_norm, c_.rms_eps, normed);
    note("ffn_in", at, normed);
    multiply(In(l.router), normed, logits);
    note("router", at, logits);
    const auto routes = route_experts(logits, l.router_bias, c_.active, c_.expert_scale);
    std::vector<Row> results(routes.size(), Row(n));
    each(routes.size(), [&](std::size_t i) {
        const auto e = routes[i].expert;
        run_expert(l.gate_up.slice(e), l.down.slice(e), l.gate_up_scale[e], l.down_scale[e], normed, c_.situ_beta,
                   c_.situ_linear_beta, results[i]);
    });
    for (std::size_t r = 0; r < routes.size(); ++r)
        for (std::size_t i = 0; i < n; ++i) sum[i] += results[r][i] * routes[r].weight;
    note("experts", at, sum);
    short_conv(sum, l.ffn_conv, {}, c_.conv_taps, slot.ffn_history, out);
    for (std::size_t i = 0; i < n; ++i) cur[i] += out[i];
    note("out", at, cur);
}

void Reference::forward(std::int32_t token, Out logits) {
    require(token >= 0 && std::uint32_t(token) < c_.vocab_size, "token out of range");
    require(logits.empty() || logits.size() == c_.vocab_size, "logits size");
    const std::size_t n = c_.hidden;
    Row raw(n), cur(n), prelude, messages;
    decode_row(at("token_embd.weight"), std::size_t(token), raw.data());
    rms_norm(raw, input_norm_, c_.rms_eps, cur);
    std::vector<Row> blocks, prelude_blocks, bank;
    Row bank_out;
    for (std::uint32_t order = 0; order < c_.slots(); ++order) {
        const auto v = visit_at(c_, order);
        if (v.physical == c_.loop_start && !v.pass) {
            prelude = cur;
            prelude_blocks = blocks;
        }
        if (restarts_core(c_, v)) {
            // The blocks after the first one of the core, which is the output of the prelude and the same in every pass.
            bank.assign(blocks.begin() + std::ptrdiff_t(prelude_blocks.size() + 1), blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        messages.clear();
        if (v.pass) {
            const auto& queries = layers_[v.physical]->messages;
            messages.resize(queries.size());
            depth_mix(bank, bank_out, queries, messages);
        }
        visit(v, cur, blocks, messages);
    }
    ++position_;
    if (logits.empty()) return;
    Row mixed(n), normed(n);
    depth_mix(blocks, cur, output_query_, mixed);
    rms_norm(mixed, output_norm_, c_.rms_eps, normed);
    project(at("output.weight"), normed, logits); // Leaves out the padded rows.
    for (float& v : logits) v = soft_cap(v, c_.logit_cap);
}

} // namespace rdna4::inkling2
