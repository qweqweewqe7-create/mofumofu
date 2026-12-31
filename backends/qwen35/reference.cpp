#include "reference.hpp"

#include "../muse_glimmer/kv_q8.hpp"

#include <rdna4/kernels/gguf_rows.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace q35 {
namespace {
using Rows = std::vector<float>; // [token][value]

class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path) : size_(std::filesystem::file_size(path)) {
#ifdef _WIN32
        const auto file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if (file != INVALID_HANDLE_VALUE) {
            if (const auto mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr)) {
                data_ = static_cast<const std::uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
                CloseHandle(mapping);
            }
            CloseHandle(file);
        }
#else
        if (const int file = open(path.c_str(), O_RDONLY); file >= 0) {
            void* const at = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, file, 0);
            if (at != MAP_FAILED) data_ = static_cast<const std::uint8_t*>(at);
            close(file);
        }
#endif
        if (!data_) throw std::runtime_error("cannot map " + path.string());
    }
    ~MappedFile() {
#ifdef _WIN32
        UnmapViewOfFile(data_);
#else
        munmap(const_cast<std::uint8_t*>(data_), size_);
#endif
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    const std::uint8_t* at(Bytes offset, Bytes bytes) const {
        if (offset > size_ || bytes > size_ - offset) throw std::runtime_error("tensor data outside its file");
        return data_ + offset;
    }
private:
    const std::uint8_t* data_{};
    Bytes size_;
};

float dot(const float* a, const float* b, std::size_t n) {
    float sums[8]{};
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (std::size_t j = 0; j < 8; ++j) sums[j] += a[i + j] * b[i + j];
    float sum = 0;
    for (; i < n; ++i) sum += a[i] * b[i];
    for (const float s : sums) sum += s;
    return sum;
}

double sum_of_squares(std::span<const float> x) {
    double sum = 0;
    for (const float v : x) sum += double(v) * v;
    return sum;
}

void softmax(std::span<float> x) {
    const float peak = *std::ranges::max_element(x);
    double sum = 0;
    for (auto& v : x) sum += v = std::exp(v - peak);
    for (auto& v : x) v = float(v / sum);
}
} // namespace

float softplus(float x) { return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x))); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu(float x) { return x * sigmoid(x); }

void rms_norm(std::span<const float> x, const float* gamma, float eps, float* y) {
    const float scale = 1.0f / std::sqrt(float(sum_of_squares(x) / double(x.size())) + eps);
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * scale * gamma[i];
}

void l2_norm(std::span<float> x, float eps) {
    const float scale = 1.0f / std::sqrt(float(sum_of_squares(x)) + eps);
    for (auto& v : x) v *= scale;
}

void rotate(std::span<float> head, const Config& c, const Position& p) {
    const int half = c.rope_dims / 2;
    const auto& s = c.rope_sections;
    for (int j = 0; j < half; ++j) {
        // The axes take turns, t h w t h w ..., each until its section is used up.
        const std::int64_t at = j % 3 == 1 && j < 3 * s[1] ? p.h : j % 3 == 2 && j < 3 * s[2] ? p.w
                              : j % 3 == 0 && j < 3 * s[0] ? p.t : p.extra;
        const double angle = double(at) * std::pow(double(c.rope_base), -2.0 * j / c.rope_dims);
        const float cosine = float(std::cos(angle)), sine = float(std::sin(angle));
        auto &a = head[std::size_t(j)], &b = head[std::size_t(j + half)];
        const float x = a, y = b;
        a = x * cosine - y * sine;
        b = x * sine + y * cosine;
    }
}

void delta_step(std::span<float> state, std::span<const float> q, std::span<const float> k, std::span<const float> v,
                float decay, float beta, float* out) {
    const auto dim = v.size();
    const float scale = 1.0f / std::sqrt(float(dim));
    for (std::size_t i = 0; i < dim; ++i) {
        float* const row = state.data() + i * dim;
        for (std::size_t j = 0; j < dim; ++j) row[j] *= decay;
        const float delta = (v[i] - dot(row, k.data(), dim)) * beta;
        for (std::size_t j = 0; j < dim; ++j) row[j] += delta * k[j];
        out[i] = dot(row, q.data(), dim) * scale;
    }
}

Routing route(std::span<const float> logits, int top) {
    Rows p(logits.begin(), logits.end());
    softmax(p);
    const auto probability = [&](int e) { return p[std::size_t(e)]; };
    Routing r;
    r.experts.resize(p.size());
    std::iota(r.experts.begin(), r.experts.end(), 0);
    std::ranges::stable_sort(r.experts, std::ranges::greater{}, probability);
    r.experts.resize(std::size_t(top));
    float sum = 0;
    for (const int e : r.experts) sum += probability(e);
    sum = std::max(sum, 0x1p-14f); // ggml's bound: the smallest normal FP16 number.
    for (const int e : r.experts) r.weights.push_back(probability(e) / sum);
    return r;
}

struct Reference::Impl {
    rdna4::WeightIndex index;
    Manifest m;
    ReferenceOptions options;
    std::vector<std::unique_ptr<MappedFile>> files;
    State state;
    const Trace& trace;
    // Sizes of the config, for indexing.
    std::size_t E, C, d, D, inner, value_heads, key_heads, heads, kv_heads;

    Impl(rdna4::WeightIndex w, ReferenceOptions o, const Trace& t)
        : index(std::move(w)), m(read_manifest(index)), options(o), trace(t) {
        const auto& c = m.config;
        E = std::size_t(c.E), C = std::size_t(c.channels()), d = std::size_t(c.state_dim), D = std::size_t(c.head_dim);
        inner = std::size_t(c.inner), value_heads = std::size_t(c.value_heads), key_heads = std::size_t(c.key_heads);
        heads = std::size_t(c.heads), kv_heads = std::size_t(c.kv_heads);
        options.threads = std::clamp(options.threads, 1u, 128u);
        for (const auto& path : index.files) files.push_back(std::make_unique<MappedFile>(path));
        reset();
    }

    void reset() {
        state = {};
        for (const auto& block : m.blocks) {
            auto& layer = state.layers.emplace_back();
            if (!block.recurrent) continue;
            layer.delta.assign(value_heads * d * d, 0.0f);
            layer.history.assign(std::size_t(m.config.conv - 1) * C, 0.0f);
        }
    }

    template<class F> void parallel(std::size_t count, F work) const {
        const auto threads = std::min<std::size_t>(options.threads, count);
        const auto chunk = std::max<std::size_t>(1, count / (threads * 8));
        std::atomic<std::size_t> next{0};
        const auto run = [&] {
            for (std::size_t begin; (begin = next.fetch_add(chunk)) < count;) work(begin, std::min(count, begin + chunk));
        };
        std::vector<std::jthread> pool;
        for (std::size_t i = 1; i < threads; ++i) pool.emplace_back(run);
        run();
    }

    void row(const View& view, int slab, std::size_t at, double* wide, float* out) const {
        const auto cols = std::size_t(view.cols);
        const auto* bytes = files.at(view.tensor->shard)->at(view.offset(slab, int(at)), view.row_bytes());
        if (view.type() == QType::F32) std::memcpy(out, bytes, view.row_bytes());
        else if (view.type() == QType::F16) {
            for (std::size_t i = 0; i < cols; ++i) {
                std::uint16_t half;
                std::memcpy(&half, bytes + 2 * i, 2);
                out[i] = rdna4::kernels::fp16_to_fp32(half);
            }
        } else {
            if (!rdna4::kernels::read_row(view.type(), bytes, wide, view.cols))
                throw std::runtime_error("cannot read " + view.tensor->name);
            for (std::size_t i = 0; i < cols; ++i) out[i] = float(wide[i]);
        }
    }
    Rows all(const View& view) const {
        const auto rows = std::size_t(view.rows), cols = std::size_t(view.cols);
        Rows out(rows * cols);
        std::vector<double> wide(cols);
        for (std::size_t r = 0; r < rows; ++r) row(view, 0, r, wide.data(), out.data() + r * cols);
        return out;
    }
    // x [token][cols] -> [token][rows]
    Rows multiply(const View& view, const Rows& x, int slab = 0) const {
        const auto rows = std::size_t(view.rows), cols = std::size_t(view.cols), tokens = x.size() / cols;
        Rows y(tokens * rows);
        const auto round = [&](std::span<float> values, float lift) {
            if (options.half) for (auto& v : values) v = rdna4::kvq8::fp16_decode(rdna4::kvq8::fp16_encode(v * lift)) / lift;
        };
        Rows rounded;
        if (options.half) rounded = x, round(rounded, 1);
        const float* const inputs = options.half ? rounded.data() : x.data();
        parallel(rows, [&](std::size_t begin, std::size_t end) {
            std::vector<double> wide(cols);
            Rows weights(cols);
            for (auto r = begin; r < end; ++r) {
                row(view, slab, r, wide.data(), weights.data());
                round(weights, 64); // Small weights are not rounded to subnormal numbers.
                for (std::size_t t = 0; t < tokens; ++t) y[t * rows + r] = dot(weights.data(), inputs + t * cols, cols);
            }
        });
        return y;
    }
    // Normalizes each group of as many values as the view has.
    Rows norm(const View& view, const Rows& x) const {
        const auto gamma = all(view);
        Rows y(x.size());
        for (std::size_t i = 0; i < x.size(); i += gamma.size())
            rms_norm(std::span(x).subspan(i, gamma.size()), gamma.data(), m.config.eps, y.data() + i);
        return y;
    }
    void note(std::string_view name, int layer, const Rows& rows) const { if (trace) trace(name, layer, rows); }

    Rows swiglu(const View& gate, const View& up, const View& down, const Rows& x, int slab = 0) const {
        auto hidden = multiply(gate, x, slab);
        const auto wide = multiply(up, x, slab);
        for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = silu(hidden[i]) * wide[i];
        return multiply(down, hidden, slab);
    }

    Rows linear_attention(const Block& b, int l, const Rows& x) {
        const auto tokens = x.size() / E, taps = std::size_t(m.config.conv);
        auto& s = state.layers[std::size_t(l)];
        const auto raw = multiply(b.qkv, x), gate = multiply(b.gate, x), beta = multiply(b.beta, x), alpha = multiply(b.alpha, x);
        const auto kernel = all(b.conv), dt = all(b.dt), rate = all(b.decay);
        // Depthwise convolution over the raw rows, oldest first.
        Rows inputs = s.history;
        inputs.insert(inputs.end(), raw.begin(), raw.end());
        Rows qkv(raw.size());
        for (std::size_t t = 0; t < tokens; ++t)
            for (std::size_t i = 0; i < C; ++i) {
                float sum = 0;
                for (std::size_t tap = 0; tap < taps; ++tap) sum += inputs[(t + tap) * C + i] * kernel[i * taps + tap];
                qkv[t * C + i] = silu(sum);
            }
        s.history.assign(inputs.end() - std::ptrdiff_t((taps - 1) * C), inputs.end());
        for (std::size_t t = 0; t < tokens; ++t)
            for (std::size_t h = 0; h < 2 * key_heads; ++h) l2_norm(std::span(qkv).subspan(t * C + h * d, d), m.config.eps);
        note("qkv_predelta", l, qkv);
        Rows out(tokens * inner);
        parallel(value_heads, [&](std::size_t begin, std::size_t end) {
            for (auto h = begin; h < end; ++h)
                for (std::size_t t = 0; t < tokens; ++t) {
                    const auto token = std::span<const float>(qkv).subspan(t * C, C);
                    const auto at = t * value_heads + h, group = h % key_heads;
                    delta_step(std::span(s.delta).subspan(h * d * d, d * d), token.subspan(group * d, d),
                               token.subspan((key_heads + group) * d, d), token.subspan((2 * key_heads + h) * d, d),
                               std::exp(rate[h] * softplus(alpha[at] + dt[h])), sigmoid(beta[at]), out.data() + at * d);
                }
        });
        note("delta_out", l, out);
        note("delta_state", l, s.delta);
        out = norm(b.state_norm, out);
        for (std::size_t i = 0; i < out.size(); ++i) out[i] *= silu(gate[i]);
        return multiply(b.out, out);
    }

    Rows full_attention(const Block& b, int l, const Rows& x, std::span<const Position> positions) {
        const auto tokens = x.size() / E, cell = kv_heads * D;
        auto& s = state.layers[std::size_t(l)];
        const auto mixed = multiply(b.q, x);
        Rows q(tokens * heads * D), gate(q.size());
        for (std::size_t h = 0; h < tokens * heads; ++h) { // Per head: the query, then its gate.
            std::copy_n(mixed.data() + 2 * h * D, D, q.data() + h * D);
            std::copy_n(mixed.data() + (2 * h + 1) * D, D, gate.data() + h * D);
        }
        q = norm(b.q_norm, q);
        auto k = norm(b.k_norm, multiply(b.k, x)), v = multiply(b.v, x);
        for (std::size_t t = 0; t < tokens; ++t) {
            for (std::size_t h = 0; h < heads; ++h) rotate(std::span(q).subspan((t * heads + h) * D, D), m.config, positions[t]);
            for (std::size_t h = 0; h < kv_heads; ++h) rotate(std::span(k).subspan(t * cell + h * D, D), m.config, positions[t]);
        }
        note("query", l, q);
        note("key", l, k);
        if (options.kv_q8) {
            namespace kv = rdna4::kvq8;
            std::vector<std::uint8_t> stored(kv::cache_bytes(true, 1, D));
            for (auto* rows : {&k, &v})
                for (std::size_t i = 0; i < rows->size(); i += D) {
                    kv::store_row(stored.data(), 1, D, 0, rows->data() + i);
                    kv::load_row(stored.data(), 1, D, 0, rows->data() + i);
                }
        }
        const auto before = s.keys.size() / cell;
        s.keys.insert(s.keys.end(), k.begin(), k.end());
        s.values.insert(s.values.end(), v.begin(), v.end());
        const float scale = 1.0f / std::sqrt(float(D));
        Rows out(q.size());
        parallel(heads, [&](std::size_t begin, std::size_t end) {
            Rows scores;
            for (auto h = begin; h < end; ++h)
                for (std::size_t t = 0; t < tokens; ++t) {
                    const auto at = (t * heads + h) * D, from = h / (heads / kv_heads) * D;
                    scores.resize(before + t + 1);
                    for (std::size_t p = 0; p < scores.size(); ++p)
                        scores[p] = dot(q.data() + at, s.keys.data() + p * cell + from, D) * scale;
                    softmax(scores);
                    for (std::size_t p = 0; p < scores.size(); ++p)
                        for (std::size_t i = 0; i < D; ++i) out[at + i] += scores[p] * s.values[p * cell + from + i];
                }
        });
        note("attention_pregate", l, out);
        for (std::size_t i = 0; i < out.size(); ++i) out[i] *= sigmoid(gate[i]);
        return multiply(b.out, out);
    }

    Rows experts(const Block& b, int l, const Rows& x) const {
        const auto tokens = x.size() / E, count = std::size_t(m.config.experts);
        const auto logits = multiply(b.router, x), shared_gate = multiply(b.shared_router, x);
        const auto top = std::size_t(m.config.top);
        Rows out(x.size()), ids, weights, parts(tokens * top * E);
        for (std::size_t t = 0; t < tokens; ++t) {
            const auto routing = route(std::span(logits).subspan(t * count, count), m.config.top);
            for (const int e : routing.experts) ids.push_back(float(e));
            weights.insert(weights.end(), routing.weights.begin(), routing.weights.end());
        }
        // Each expert runs once, for all of its tokens.
        for (std::size_t e = 0; e < count; ++e) {
            Rows in;
            std::vector<std::size_t> routes;
            for (std::size_t r = 0; r < ids.size(); ++r)
                if (ids[r] == float(e)) routes.push_back(r), in.insert(in.end(), x.begin() + std::ptrdiff_t(r / top * E), x.begin() + std::ptrdiff_t((r / top + 1) * E));
            if (routes.empty()) continue;
            const auto rows = swiglu(b.expert_gate, b.expert_up, b.expert_down, in, int(e));
            for (std::size_t n = 0; n < routes.size(); ++n) std::copy_n(rows.data() + n * E, E, parts.data() + routes[n] * E);
        }
        for (std::size_t r = 0; r < ids.size(); ++r)
            for (std::size_t i = 0; i < E; ++i) out[r / top * E + i] += weights[r] * parts[r * E + i];
        note("routes", l, ids);
        note("experts_out", l, out);
        const auto shared = swiglu(b.shared_gate, b.shared_up, b.shared_down, x);
        for (std::size_t t = 0; t < tokens; ++t)
            for (std::size_t i = 0; i < E; ++i) out[t * E + i] += sigmoid(shared_gate[t]) * shared[t * E + i];
        return out;
    }

    void block(int l, Rows& x, std::span<const Position> positions) {
        const auto& b = m.blocks[std::size_t(l)];
        const auto input = norm(b.mixer_norm, x);
        const auto mixed = b.recurrent ? linear_attention(b, l, input) : full_attention(b, l, input, positions);
        note("mixer_out", l, mixed);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += mixed[i];
        const auto normed = norm(b.ffn_norm, x);
        const auto fed = m.config.moe ? experts(b, l, normed) : swiglu(b.ffn_gate, b.ffn_up, b.ffn_down, normed);
        note("ffn_out", l, fed);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += fed[i];
        note("layer_out", l, x);
    }

    Rows embed(const View& table, std::span<const std::int32_t> ids) const {
        Rows out(ids.size() * E);
        std::vector<double> wide(E);
        for (std::size_t t = 0; t < ids.size(); ++t) row(table, 0, std::size_t(ids[t]), wide.data(), out.data() + t * E);
        return out;
    }
    void check(std::span<const std::int32_t> ids) const {
        if (ids.empty() || std::ranges::any_of(ids, [&](auto id) { return id < 0 || id >= m.config.vocab; }))
            throw std::invalid_argument("no tokens, or one out of range");
    }
};

Reference::Reference(rdna4::WeightIndex index, ReferenceOptions options)
    : impl_(std::make_unique<Impl>(std::move(index), options, trace)) {}
Reference::~Reference() = default;
const Manifest& Reference::manifest() const { return impl_->m; }
Reference::State& Reference::state() { return impl_->state; }
void Reference::reset() { impl_->reset(); }

std::vector<float> Reference::forward(std::span<const std::int32_t> ids, bool every_row, std::span<const Position> positions) {
    auto& r = *impl_;
    r.check(ids);
    if (!positions.empty() && positions.size() != ids.size()) throw std::invalid_argument("a position for every token is needed");
    std::vector<Position> text;
    if (positions.empty()) {
        for (std::size_t i = 0; i < ids.size(); ++i) text.push_back(Position::text(r.state.tokens + std::int64_t(i)));
        positions = text;
    }
    auto x = r.embed(r.m.embed, ids);
    for (int l = 0; l < r.m.config.layers; ++l) r.block(l, x, positions);
    x = r.norm(r.m.norm, x);
    r.state.tokens += std::int64_t(ids.size());
    r.state.hidden.assign(x.end() - std::ptrdiff_t(r.E), x.end());
    auto logits = r.multiply(r.m.head, every_row ? x : r.state.hidden);
    r.note("logits", -1, logits);
    return logits;
}

std::vector<float> Reference::draft(std::int32_t token, const Position& position) {
    auto& r = *impl_;
    const auto& c = r.m.config;
    if (!c.draft || c.nextn != 1) throw std::logic_error("this file has no draft block that can run");
    if (r.state.hidden.empty()) throw std::logic_error("draft needs a forward pass first");
    r.check({&token, 1});
    const auto& b = r.m.blocks[std::size_t(c.layers)];
    auto pair = r.norm(b.embed_norm, r.embed(b.embed ? b.embed : r.m.embed, {&token, 1}));
    const auto hidden = r.norm(b.hidden_norm, r.state.hidden);
    pair.insert(pair.end(), hidden.begin(), hidden.end());
    auto x = r.multiply(b.eh_proj, pair);
    r.block(c.layers, x, {&position, 1});
    r.state.hidden = r.norm(b.head_norm ? b.head_norm : r.m.norm, x);
    return r.multiply(b.head ? b.head : r.m.head, r.state.hidden);
}
} // namespace q35
