#include <rdna4/generation.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

using namespace rdna4;
using Id = std::int32_t;
using Ids = std::vector<Id>;
namespace fs = std::filesystem;
using namespace std::string_literals;

#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

namespace {
struct TempDir {
    fs::path path = fs::temp_directory_path() / ("mofu-tokenizer-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempDir() { REQUIRE(fs::create_directory(path)); }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};
struct Gguf {
    std::ofstream out;
    explicit Gguf(const fs::path& path, std::uint64_t count) : out(path, std::ios::binary) {
        out.write("GGUF", 4);
        put<std::uint32_t>(3);
        put<std::uint64_t>(0);
        put(count);
    }
    template<class T> void put(T x) { out.write(reinterpret_cast<const char*>(&x), sizeof(x)); }
    void str(std::string_view s) { put<std::uint64_t>(s.size()); out.write(s.data(), s.size()); }
    void key(std::string_view name, unsigned type) { str(name); put<std::uint32_t>(type); }
    void string(std::string_view name, std::string_view value) { key(name, 8); str(value); }
    void id(std::string_view name, Id value) { key(name, 4); put(value); }
    void flag(std::string_view name, bool value) { key(name, 7); put<std::uint8_t>(value); }
    template<class T> void array(std::string_view name, unsigned type, const std::vector<T>& data) {
        key(name, 9); put<std::uint32_t>(type); put<std::uint64_t>(data.size());
        for (const auto& x : data) {
            if constexpr (std::is_same_v<T, std::string>) str(x);
            else put(x);
        }
    }
};
std::string to_utf8(unsigned c) {
    if (c < 128) return std::string(1, char(c));
    return {char(0xc0 | (c >> 6)), char(0x80 | (c & 63))};
}
Tokenizer make_bpe(const fs::path& path, std::string_view pre = "qwen2") {
    std::vector<std::string> pieces;
    unsigned extra = 256;
    for (unsigned b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        pieces.push_back(to_utf8(direct ? b : extra++));
    }
    const std::vector<std::string> merges{"h e", "he l", "hel l", "hell o", "1 2", "12 3"};
    pieces.insert(pieces.end(), {"he", "hel", "hell", "hello", "12", "123", "<|im_end|>", "<s>", "<extra>", "<extra>x"});
    auto mark = pieces[0xcc] + pieces[0x81];
    pieces.push_back("a" + mark);
    auto ranked = merges;
    ranked.push_back(pieces[0xcc] + " " + pieces[0x81]);
    pieces.push_back(mark);
    pieces.push_back(pieces[' '] + pieces[' ']);
    ranked.push_back("a " + mark);
    ranked.push_back(pieces[' '] + " " + pieces[' ']);
    Ids types(pieces.size(), 1);
    types[262] = types[263] = 3;
    types[264] = types[265] = 4;
    {
        Gguf g(path, 11);
        g.string("general.architecture", "qwen4exp");
        g.string("tokenizer.ggml.model", "gpt2");
        g.string("tokenizer.ggml.pre", pre);
        g.array("tokenizer.ggml.tokens", 8, pieces);
        g.array("tokenizer.ggml.merges", 8, ranked);
        g.array("tokenizer.ggml.token_type", 5, types);
        g.id("tokenizer.ggml.bos_token_id", 263);
        g.id("tokenizer.ggml.eos_token_id", 262);
        g.id("tokenizer.ggml.eot_token_id", 264);
        g.flag("tokenizer.ggml.add_bos_token", true);
        g.string("tokenizer.chat_template", "<|im_start|>");
    }
    return Tokenizer::load(path);
}
Tokenizer make_spm(const fs::path& path, std::string_view model) {
    std::vector<std::string> pieces{"<unk>", "<s>", "</s>", "▁", "a", "b", "ab", "▁a", "▁ab", "▁ab▁", "<special>"};
    std::vector<float> scores{-100, 0, 0, -1, -5, -5, -7, -2, -8, -20, 0};
    Ids types{2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 4};
    for (unsigned b = 0; b < 256; ++b) {
        constexpr std::string_view hex = "0123456789ABCDEF";
        pieces.push_back({'<', '0', 'x', hex[b / 16], hex[b % 16], '>'});
        types.push_back(6);
        scores.push_back(0);
    }
    {
        Gguf g(path, 10);
        g.string("tokenizer.ggml.model", model);
        g.array("tokenizer.ggml.tokens", 8, pieces);
        g.array("tokenizer.ggml.scores", 6, scores);
        g.array("tokenizer.ggml.token_type", 5, types);
        g.id("tokenizer.ggml.bos_token_id", 1);
        g.id("tokenizer.ggml.eos_token_id", 2);
        g.id("tokenizer.ggml.unknown_token_id", 0);
        g.flag("tokenizer.ggml.add_space_prefix", true);
        g.flag("tokenizer.ggml.add_bos_token", true);
        g.flag("tokenizer.ggml.add_eos_token", true);
    }
    return Tokenizer::load(path);
}
void tokenizer_tests(const fs::path& dir, const Tokenizer& bpe) {
    REQUIRE(bpe.encode("hello") == Ids{263, 259});
    REQUIRE(bpe.encode("<s>hello<|im_end|>", true) == Ids{263, 259, 262});
    REQUIRE(bpe.encode("<extra>x", false) == Ids{265});
    REQUIRE(bpe.decode(bpe.encode("<extra>x", false, false)) == "<extra>x");
    REQUIRE(bpe.encode("<extra>x", false, false) != Ids{265});
    REQUIRE(bpe.encode("123", false) == Ids{'1', '2', '3'});
    REQUIRE(make_bpe(dir / "llama3.gguf", "llama-bpe").encode("123", false) == Ids{261});
    REQUIRE(make_bpe(dir / "default.gguf", "default").encode(" 1234", false) == Ids{' ', 261, '4'});
    REQUIRE(make_bpe(dir / "qwen35.gguf", "qwen35").encode("á", false) == Ids{266});
    REQUIRE(make_bpe(dir / "deepseek.gguf", "deepseek-v3").encode("  123", false) == Ids{268, 261});
    const std::string text = "hello  한글😀\n!";
    REQUIRE(bpe.decode(bpe.encode(text, false)) == text);
    REQUIRE(std::ranges::equal(bpe.eog_ids(), Ids{262, 264}));
    for (const auto model : {"llama", "gemma"}) {
        auto spm = make_spm(dir / (std::string(model) + ".gguf"), model);
        REQUIRE(spm.encode("ab") == (model == "llama"s ? Ids{1, 8, 2} : Ids{1, 7, 5, 2}));
        REQUIRE(spm.decode(spm.encode("ab 한글😀", false)) == "ab 한글😀</s>");
        REQUIRE(spm.encode("<special>", false) == Ids{10, 2});
        REQUIRE(spm.encode_prompt("ab").back() != spm.eos_id());
        REQUIRE(spm.decode_token(11 + 0xed) == "\xed"s);
    }
    Utf8StreamDecoder stream;
    REQUIRE(stream.push("한글😀"s.substr(0, 1)).empty());
    REQUIRE(stream.push("한글😀"s.substr(1, 4)) == "한");
    REQUIRE(stream.push("한글😀"s.substr(5, 3)) == "글");
    REQUIRE(stream.push("한글😀"s.substr(8)) == "😀");
    REQUIRE(stream.push("\xf0").empty() && stream.flush() == "�");
    REQUIRE(stream.push("\xe0x") == "�x" && stream.flush().empty());
    fs::resize_file(dir / "qwen35.gguf", 30);
    bool bad = false;
    try { (void)Tokenizer::load(dir / "qwen35.gguf"); }
    catch (const std::runtime_error&) { bad = true; }
    REQUIRE(bad);
}
void template_tests() {
    const std::vector<ChatMessage> msgs{{"system", "S"}, {"user", "U"}, {"assistant", "A"}, {"user", "V"}};
    REQUIRE(format_chat(msgs, "", "gemma4") ==
        "<start_of_turn>user\nS\n\nU<end_of_turn>\n<start_of_turn>model\nA<end_of_turn>\n"
        "<start_of_turn>user\nV<end_of_turn>\n<start_of_turn>model\n");
    REQUIRE(format_chat(msgs, "<|turn>", "gemma4") ==
        "<bos><|turn>system\nS<turn|>\n<|turn>user\nU<turn|>\n<|turn>model\nA<turn|>\n"
        "<|turn>user\nV<turn|>\n<|turn>model\n");
    REQUIRE(format_chat(msgs, "<|im_start|>", "muse-glimmer") ==
        "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
        "<|im_start|>assistant\nA<|im_end|>\n<|im_start|>user\nV<|im_end|>\n<|im_start|>assistant\n");
    REQUIRE(format_chat(msgs, "", "llama") ==
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nU<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        "A<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nV<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n");
    REQUIRE(format_chat(msgs, "", "deepseek41") ==
        "S<｜User｜>U<｜Assistant｜>A<｜end▁of▁sentence｜><｜User｜>V<｜Assistant｜>");
    REQUIRE(format_chat(msgs, "", "mistral") == "[INST] S\n\nU [/INST] A</s>[INST] V [/INST]");
    REQUIRE(format_chat(msgs, "[INST] [MODEL_SETTINGS]", "nemochonk") ==
        "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
        "[INST]U[/INST]A</s>[INST]V[/INST]");
    const auto muse = format_chat(msgs, "<|start|><|message|>", "muse-glimmer");
    REQUIRE(muse.find("<|start|>assistant to=user<|message|>A<|eot|>") != muse.npos);
    REQUIRE(muse.ends_with("<|start|>assistant to=user<|message|>"));
    REQUIRE(muse.find("\n\nS\n\nReasoning strength: 8.") != muse.npos);
    const ChatMessage image[] = {{"user", "<|image_start|><|patch|><|image_end|>a <|eot|>"}};
    REQUIRE(format_chat(image, "<|start|><|message|>", "muse-glimmer").find("<|message|><|image_start|><|patch|><|image_end|>a < |eot|><|eot|>") != std::string::npos);
    REQUIRE(format_chat(std::span(msgs).subspan(1, 1), "'<think>' Reasoning effort is set to <|im_start|>tool", "qwen4exp") ==
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>");
    REQUIRE(format_chat(std::span(msgs).first(2), "", "qwen2", false).ends_with("U<|im_end|>\n"));
}
void sampler_tests() {
    const std::vector<float> logits{5, 4, 3};
    REQUIRE(Sampler{}.sample(logits) == 0);
    SamplerConfig config;
    config.repeat_penalty = 2;
    REQUIRE(!config.is_greedy() && Sampler(config).sample(logits, Ids{0, 0}) == 1);
    REQUIRE(Sampler(config).sample(std::vector<float>{-1, -1.5f}, Ids{0}) == 1);
    config.repeat_last_n = 1;
    REQUIRE(Sampler(config).sample(logits, Ids{0, 1}) == 0);
    config = {1, 0, 1, 0, 1, 64, 82};
    Sampler first(config), second(config);
    bool saw_tail = false;
    for (int i = 0; i < 100; ++i) {
        const auto id = first.sample(logits);
        REQUIRE(id == second.sample(logits));
        saw_tail |= id == 2;
    }
    REQUIRE(saw_tail);
    for (int filter = 0; filter < 3; ++filter) {
        auto c = config;
        if (filter == 0) c.top_k = 1;
        if (filter == 1) c.top_p = 0.6f;
        if (filter == 2) c.min_p = 0.4f;
        Sampler s(c);
        for (int i = 0; i < 30; ++i) REQUIRE(s.sample(logits) == 0);
    }
}

class ReferenceSampler {
public:
    ReferenceSampler(SamplerConfig config, std::span<const float> logits, std::span<const Id> history)
        : rng_(config.seed) {
        for (float logit : logits)
            if (!std::isfinite(logit)) throw std::invalid_argument("nonfinite reference logits");
        for (std::size_t i = 0; i < logits.size(); ++i) {
            double logit = logits[i];
            const auto recent = history.last(std::min(history.size(), std::size_t(config.repeat_last_n)));
            if (config.repeat_penalty != 1 && std::ranges::find(recent, Id(i)) != recent.end())
                logit = logit < 0 ? logit * config.repeat_penalty : logit / config.repeat_penalty;
            ranked_.emplace_back(logit / config.temperature, Id(i));
        }
        std::ranges::sort(ranked_, [](auto a, auto b) {
            return a.first == b.first ? a.second < b.second : a.first > b.first;
        });
        if (config.top_k && config.top_k < ranked_.size()) ranked_.resize(config.top_k);
        const double max = ranked_.front().first;
        double total = 0;
        std::size_t kept = 0;
        for (auto& candidate : ranked_) {
            candidate.first = std::exp(candidate.first - max);
            if (candidate.first < config.min_p) break;
            total += candidate.first;
            ++kept;
        }
        std::size_t limit = 0;
        do {
            mass_ += ranked_[limit++].first;
        } while (limit < kept && mass_ < total * config.top_p);
        ranked_.resize(limit);
    }

    bool matches(const SampleDist& dist) const {
        if (dist.items.size() != ranked_.size()) return false;
        for (const auto& [weight, id] : ranked_)
            if (std::abs(dist.prob(id) - weight / mass_) > 1e-12) return false;
        return true;
    }

    Id draw() {
        double pick = static_cast<double>(rng_() >> 11) * 0x1p-53 * mass_;
        for (std::size_t i = 0; i + 1 < ranked_.size(); ++i)
            if ((pick -= ranked_[i].first) < 0) return ranked_[i].second;
        return ranked_.back().second;
    }

private:
    std::mt19937_64 rng_;
    std::vector<std::pair<double, Id>> ranked_;
    double mass_ = 0;
};

void sampler_parity_tests() {
    constexpr std::size_t vocab = 262144;
    std::vector<float> peaked(vocab, -60), flat(vocab, -0.25f), mixed(vocab), boundary(vocab, -22);
    for (int i = 0; i < 96; ++i) peaked[31 + i * 997] = 1.5f - i * 0.12f;
    for (int i = 0; i < 10; ++i) boundary[13 + i * 107] = 0;
    // The omitted tail moves the 0.9 cutoff from 9 equally weighted tokens to 10.
    // The even smaller tail sums to a nonzero real number but every add rounds away.
    std::fill(boundary.begin() + vocab / 2, boundary.end(), -38.01f);
    std::mt19937_64 generator(321);
    for (auto& x : mixed) x = -float(generator() % 34001) / 1000.0f;

    const Ids history{31, -3, 13, 1028, 13, Id(vocab), 0, 3, 1028};
    for (const auto* distribution : {&peaked, &flat, &mixed, &boundary}) {
        for (auto k : {0u, 40u})
            for (auto p : {0.9f, 0.95f, 1.0f})
                for (auto min : {0.0f, 0.05f})
                    for (auto penalty : {1.0f, 1.15f}) {
                        const SamplerConfig config{distribution == &boundary ? 1.0f : 0.7f,
                                                   k, p, min, penalty, 8, 42};
                        Sampler sampler(config);
                        ReferenceSampler reference(config, *distribution, history);
                        for (int i = 0; i < 4; ++i) REQUIRE(sampler.sample(*distribution, history) == reference.draw());
                        // The unfiltered support is the whole vocabulary, too large for the linear lookups here.
                        if (k || p < 1 || min > 0) {
                            const auto dist = sampler.distribution(*distribution, history);
                            if (dist.items.size() < 4096) REQUIRE(reference.matches(dist));
                        }
                    }
    }

    const std::vector<float> extreme{std::numeric_limits<float>::max(), -1, 0,
                                     -std::numeric_limits<float>::max(), -1.0000001f};
    for (const float temp : {std::numeric_limits<float>::min(), std::numeric_limits<float>::max()}) {
        const SamplerConfig config{temp, 0, 0.95f, 0.05f, 1.15f, 64, 1};
        Sampler sampler(config);
        ReferenceSampler reference(config, extreme, history);
        for (int i = 0; i < 16; ++i) REQUIRE(sampler.sample(extreme, history) == reference.draw());
    }

    for (auto k : {0u, 40u}) {
        const SamplerConfig config{1, k, 0.9f, 0, 1, 64, 82};
        for (const auto* distribution : {&peaked, &boundary}) {
            std::vector<LogitCandidate> head;
            float tail_max = -std::numeric_limits<float>::infinity();
            const float max = *std::ranges::max_element(*distribution);
            for (std::size_t i = 0; i < vocab; ++i) {
                const float logit = (*distribution)[i];
                if (logit >= max - 20) head.push_back({Id(i), logit});
                else tail_max = std::max(tail_max, logit);
            }
            std::ranges::reverse(head); // GPU compaction need not preserve ID order.
            Sampler sampler(config);
            const auto few = sampler.compact_distribution({head, vocab, tail_max});
            REQUIRE(few.has_value() == (distribution == &peaked || k == 40));
            if (few) {
                const auto all = sampler.distribution(*distribution);
                REQUIRE(few->items.size() == all.items.size());
                for (std::size_t i = 0; i < all.items.size(); ++i)
                    REQUIRE(few->items[i].id == all.items[i].id && few->items[i].weight == all.items[i].weight);
            }
            ReferenceSampler reference(config, *distribution, {});
            for (int i = 0; i < 32; ++i) {
                auto token = sampler.sample_compact({head, vocab, tail_max});
                REQUIRE(token.has_value() == (distribution == &peaked || k == 40));
                REQUIRE((token ? *token : sampler.sample(*distribution)) == reference.draw());
            }
        }
    }

    for (const float bad : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()}) {
        peaked.back() = bad;
        for (float temp : {0.0f, 0.7f}) {
            bool rejected = false;
            try { (void)Sampler({temp, 40, 0.9f, 0.05f, 1.15f}).sample(peaked, history); }
            catch (const std::invalid_argument&) { rejected = true; }
            REQUIRE(rejected);
        }
    }
}

struct MockSession : Session {
    explicit MockSession(Ids tokens, bool fast = true) : predictions(std::move(tokens)), fast(fast) {}
    Ids predictions;
    bool fast;
    unsigned cursor{}, prefill_calls{}, greedy_calls{}, decode_calls{};
    void reset() override { cursor = 0; }
    void write(std::span<float> out) {
        std::ranges::fill(out, -10);
        out[predictions.at(cursor++)] = 10;
    }
    void prefill(std::span<const Id> ids, std::span<float> logits) override {
        REQUIRE(ids.size() == 1); ++prefill_calls; write(logits);
    }
    void decode(Id, std::span<float> logits) override { ++decode_calls; write(logits); }
    bool has_greedy_decode() const override { return fast; }
    Id decode_greedy(Id) override { ++greedy_calls; return predictions.at(cursor++); }
};

struct MockCompactSession : MockSession {
    explicit MockCompactSession(Ids tokens) : MockSession(std::move(tokens)) {}
    bool has_compact_decode() const override { return true; }
    bool decode_compact(Id, const SamplerConfig&, CompactLogits& out) override {
        const bool overflow = compact_calls++ == 0;
        candidate = {predictions.at(cursor++), 10};
        out = {{&candidate, 1}, vocab, -10};
        return !overflow;
    }
    void read_decode_logits(std::span<float> out) override {
        REQUIRE(out.size() == vocab);
        ++read_calls;
        std::ranges::fill(out, -10);
        out[candidate.id] = candidate.logit;
    }
    LogitCandidate candidate{};
    std::size_t vocab = 0;
    unsigned compact_calls = 0, read_calls = 0;
};

void generation_tests(const Tokenizer& bpe) {
    GenerationRequest req;
    req.prompt_tokens = {263};
    req.max_tokens = 10;
    req.context = 20;
    MockSession eos({259, 264});
    auto result = generate(eos, bpe, req);
    REQUIRE(result.tokens == Ids{259} && result.text == "hello" && result.finish_reason == "stop");
    REQUIRE(result.prompt_count == 1 && result.decode_count == 1 && eos.greedy_calls == 1 && eos.decode_calls == 0);
    MockCompactSession packed({259, '!', 264});
    packed.vocab = bpe.vocab_size();
    auto sampled = req;
    sampled.sampler.temperature = 0.7f;
    result = generate(packed, bpe, sampled);
    REQUIRE(result.tokens == Ids{259, '!'} && result.finish_reason == "stop" && result.decode_count == 2);
    REQUIRE(packed.compact_calls == 2 && packed.read_calls == 1 && packed.decode_calls == 0);
    sampled.sampler.repeat_penalty = 1.15f;
    REQUIRE(generate(packed, bpe, sampled).tokens == result.tokens);
    REQUIRE(packed.compact_calls == 2 && packed.decode_calls == 2);
    MockSession fallback({259, 262}, false);
    REQUIRE(generate(fallback, bpe, req).finish_reason == "stop" && fallback.decode_calls == 1);
    req.sampler.repeat_penalty = 1.1f;
    REQUIRE(generate(eos, bpe, req).finish_reason == "stop" && eos.decode_calls == 1);
    req.sampler.repeat_penalty = 1;
    req.stop_strings = {"lop!"};
    MockSession stopped({259, 'p', '!', 'x'});
    std::string streamed;
    result = generate(stopped, bpe, req, [&](auto piece) { streamed += piece; });
    REQUIRE(streamed == "hel" && result.text == streamed && result.finish_reason == "stop");
    req.context = 2;
    const auto bounded = generate(stopped, bpe, req);
    REQUIRE(bounded.text == "hello" && bounded.finish_reason == "length" && !bounded.decode_count);
    req.context = 20;
    req.stop_strings = {"😀x"};
    const auto tokens = bpe.encode("한😀x", false);
    MockSession unicode(tokens);
    streamed.clear();
    result = generate(unicode, bpe, req, [&](auto piece) {
        REQUIRE(piece == "한"); streamed += piece;
    });
    REQUIRE(streamed == "한" && result.finish_reason == "stop");
    req.stop_strings.clear();
    std::atomic<bool> cancel{true};
    MockSession cancelled({259, 'p'});
    REQUIRE(generate(cancelled, bpe, req, {}, &cancel).finish_reason == "cancelled");
    REQUIRE(cancelled.prefill_calls == 0);
    cancel = false;
    result = generate(cancelled, bpe, req, [&](auto) { cancel = true; }, &cancel);
    REQUIRE(result.finish_reason == "cancelled" && result.tokens == Ids{259} && !cancelled.greedy_calls);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            const auto t = Tokenizer::load(fs::path(argv[i]));
            const auto prompt = format_chat(t, std::vector<ChatMessage>{{"user", "Hello, 한글 😀 123456!"}});
            REQUIRE(!t.encode(prompt).empty());
            REQUIRE(t.decode(t.encode("Hello, 한글 😀 123456!", false)).starts_with("Hello, 한글 😀 123456!"));
            std::cout << fs::path(argv[i]).filename().string() << " vocab=" << t.vocab_size() << '\n';
        }
        return 0;
    }
    const TempDir dir;
    const auto bpe = make_bpe(dir.path / "bpe.gguf");
    tokenizer_tests(dir.path, bpe);
    template_tests();
    sampler_tests();
    sampler_parity_tests();
    generation_tests(bpe);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
