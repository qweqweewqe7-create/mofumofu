#include <rdna4/ngram_drafter.hpp>
#include <rdna4/draft_pacer.hpp>
#include <rdna4/draft_window.hpp>
#include <rdna4/prefix_cache.hpp>
#include <rdna4/server.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>

using namespace rdna4;
using Id = std::int32_t;
using Ids = std::vector<Id>;
namespace fs = std::filesystem;

#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

namespace {
enum : Id { unknown, eos, a, b, c, d, vocab };

struct TokenizerFixture {
    fs::path directory = fs::temp_directory_path() / ("mofu-spec-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));

    TokenizerFixture() { REQUIRE(fs::create_directory(directory)); }
    ~TokenizerFixture() {
        std::error_code error;
        fs::remove(directory / "tokens.gguf", error);
        fs::remove(directory, error);
    }

    Tokenizer load() const {
        const auto path = directory / "tokens.gguf";
        std::ofstream file(path, std::ios::binary);
        const auto put = [&]<class T>(T n) { file.write(reinterpret_cast<const char*>(&n), sizeof(n)); };
        const auto str = [&](std::string_view s) { put(std::uint64_t(s.size())); file.write(s.data(), s.size()); };
        file.write("GGUF", 4);
        put(3u); put(std::uint64_t{0}); put(std::uint64_t{6});
        str("general.architecture"); put(8u); str("qwen2");
        str("tokenizer.ggml.model"); put(8u); str("llama");
        str("tokenizer.ggml.eos_token_id"); put(4u); put(Id{eos});
        str("tokenizer.ggml.unknown_token_id"); put(4u); put(Id{unknown});
        str("tokenizer.ggml.add_space_prefix"); put(7u); put(std::uint8_t{0});
        str("tokenizer.ggml.tokens"); put(9u); put(8u); put(std::uint64_t{vocab});
        for (const auto* token : {"<unk>", "</s>", "A", "B", "C", "D"}) str(token);
        file.close();
        REQUIRE(file.good());
        return Tokenizer::load(path);
    }
};

class Target final : public Session {
public:
    Ids script, kv;
    std::size_t prompt_size{};
    unsigned resets{}, verifies{};

    void reset() override { kv.clear(); ++resets; }
    void prefill(std::span<const Id> ids, std::span<float> logits) override {
        REQUIRE(kv.empty());
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        kv.assign(ids.begin(), ids.end());
        prompt_size = kv.size();
        write(logits, script.front());
    }
    void decode(Id previous, std::span<float> logits) override {
        write(logits, advance(previous));
    }
    unsigned batch_verify_width() const override { return 4; }
    unsigned verify_greedy(Id previous, std::span<const Id> draft, Id& next) override {
        REQUIRE(!draft.empty() && draft.size() < batch_verify_width());
        ++verifies;
        next = advance(previous);
        unsigned accepted = 0;
        while (accepted < draft.size() && draft[accepted] == next) {
            next = advance(next);
            ++accepted;
        }
        return accepted;
    }

private:
    Id advance(Id previous) {
        const auto pos = kv.size() - prompt_size;
        REQUIRE(script.at(pos) == previous);
        kv.push_back(previous);
        return script.at(pos + 1);
    }
    static void write(std::span<float> logits, Id id) {
        std::ranges::fill(logits, -1);
        logits[id] = 1;
    }
};

struct TimedSession final : SpeculativeSession {
    void reset() override {}
    void prefill(std::span<const Id>, std::span<float>) override {}
    void decode(Id, std::span<float>) override {}
    SpeculativeBlock decode_greedy(Id, unsigned) override { return {}; }
    double last_draft_ms() const override { return 1.25; }
    double last_verify_ms() const override { return 2.5; }
    Bytes extra_vram_bytes() const override { return 32 * MiB; }
};

class PrefixCacheEnv {
public:
    PrefixCacheEnv() {
        if (const char* old = std::getenv(key)) saved_ = old;
    }
    ~PrefixCacheEnv() { (void)write(saved_ ? saved_->c_str() : nullptr); }
    void set(bool enabled) const { REQUIRE(write(enabled ? "1" : "0") == 0); }
    void clear() const { REQUIRE(write(nullptr) == 0); }

private:
    static constexpr const char* key = "MOFU_KV_PREFIX_CACHE";
    std::optional<std::string> saved_;
    static int write(const char* value) {
#ifdef _WIN32
        return _putenv_s(key, value ? value : "");
#else
        return value ? setenv(key, value, 1) : unsetenv(key);
#endif
    }
};

class PrefixTrackingSession final : public SpeculativeSession {
public:
    Ids kv, suffix;
    unsigned resets = 0, rewind_attempts = 0, max_written_pos = 0;
    std::atomic<bool>* cancel_on_rewind = nullptr;

    void reset() override {
        ++resets;
        kv.clear();
        max_written_pos = 0;
    }
    std::span<const Id> committed_tokens() const override { return kv; }
    std::size_t rewind_prefix(std::size_t keep) override {
        ++rewind_attempts;
        REQUIRE(keep <= kv.size());
        if (!rdna4::swa_prefix_intact(keep, max_written_pos, window, ring_.size()))
            return 0;
        kv.resize(keep);
        check_ring();
        if (cancel_on_rewind) *cancel_on_rewind = true;
        return keep;
    }
    void prefill(std::span<const Id> ids, std::span<float> logits) override {
        REQUIRE(!ids.empty());
        suffix.assign(ids.begin(), ids.end());
        for (const auto id : ids) append(id);
        write_logits(logits, predict(ids.back()));
    }
    void decode(Id token, std::span<float> logits) override { write_logits(logits, decode_greedy(token)); }
    bool has_greedy_decode() const override { return true; }
    Id decode_greedy(Id token) override {
        append(token);
        return predict(token);
    }
    unsigned batch_verify_width() const override { return 4; }
    SpeculativeBlock decode_greedy(Id token, unsigned bound) override {
        check_ring();
        // Propose one correct token, then deliberately reject all remaining draft rows.
        const auto first = predict(token);
        const std::array<Id, 4> input{token, first, first, first};
        const auto rows = std::min(bound, unsigned(input.size()));
        for (unsigned i = 0; i < rows; ++i) write_slot(unsigned(kv.size()) + i, input[i]);
        SpeculativeBlock block;
        block.produced = std::min(rows, 2u);
        block.drafted = rows - 1;
        for (unsigned i = 0; i < block.produced; ++i) {
            kv.push_back(input[i]);
            block.tokens[i] = predict(input[i]);
        }
        check_ring();
        return block;
    }

private:
    static constexpr unsigned window = 4;
    std::array<std::pair<unsigned, Id>, 8> ring_{};
    static Id predict(Id id) { return id == d ? a : id + 1; }
    static void write_logits(std::span<float> logits, Id id) {
        std::ranges::fill(logits, -1.0f);
        logits[id] = 1.0f;
    }
    void check_ring() const {
        const auto end = unsigned(kv.size());
        for (auto t = end > window ? end - window : 0; t < end; ++t)
            REQUIRE(ring_[t % ring_.size()] == std::pair{t, kv[t]});
    }
    void write_slot(unsigned pos, Id id) {
        ring_[pos % ring_.size()] = {pos, id};
        max_written_pos = std::max(max_written_pos, pos + 1);
    }
    void append(Id id) {
        check_ring();
        write_slot(unsigned(kv.size()), id);
        kv.push_back(id);
    }
};

void prefix_scenarios(const Tokenizer& tokenizer, const PrefixCacheEnv& env) {
    env.clear();
    PrefixTrackingSession session;
    GenerationRequest request{{a, b, c}, 64, 1, {}, {}};
    const auto turn = [&](Ids prompt, std::size_t reused, unsigned resets) {
        request.prompt_tokens = std::move(prompt);
        const auto result = generate(session, tokenizer, request);
        REQUIRE(result.prompt_count == request.prompt_tokens.size());
        REQUIRE(result.reused_prompt_tokens == reused && result.prefilled_prompt_tokens == result.prompt_count - reused);
        REQUIRE(std::ranges::equal(session.suffix, std::span(request.prompt_tokens).subspan(reused)));
        REQUIRE(session.kv == request.prompt_tokens && session.resets == resets);
        return result.tokens;
    };
    REQUIRE(turn({a, b, c}, 0, 1) == Ids{d});
    REQUIRE(turn({a, b, c, d, a}, 3, 1) == Ids{b});
    REQUIRE(turn({a, b, c, d, a}, 4, 1) == Ids{b});
    REQUIRE(turn({a, b, d, c}, 2, 1) == Ids{d});
    REQUIRE(turn({d, c}, 0, 2) == Ids{d});
    REQUIRE(turn({d}, 0, 3) == Ids{a}); // Even a fully cached one-token prompt needs fresh logits.
    REQUIRE(turn({d, a, b}, 1, 3) == Ids{c});

    env.set(false);
    const auto rewind_attempts = session.rewind_attempts;
    REQUIRE(turn({d, a, b}, 0, 4) == Ids{c});
    REQUIRE(session.rewind_attempts == rewind_attempts);
    env.set(true);

    std::atomic<bool> cancel{false};
    request.prompt_tokens = {d, a, c, d};
    session.cancel_on_rewind = &cancel;
    const auto before_prefill = generate(session, tokenizer, request, {}, &cancel);
    REQUIRE(before_prefill.finish_reason == "cancelled" && before_prefill.prefilled_prompt_tokens == 0);
    REQUIRE(session.kv == Ids{d, a} && session.suffix == Ids{d, a, b} && session.resets == 4);
    session.cancel_on_rewind = nullptr;
    cancel = false;
    request.max_tokens = 4;
    const auto interrupted = generate(session, tokenizer, request, [&](auto piece) {
        if (piece == "B") cancel = true;
    }, &cancel);
    REQUIRE(interrupted.finish_reason == "cancelled" && interrupted.tokens == Ids{a, b});
    REQUIRE(interrupted.reused_prompt_tokens == 2 && session.kv == Ids{d, a, c, d, a});
    request.max_tokens = 1;
    REQUIRE(turn({d, a, c, d, a, c}, 5, 4) == Ids{d});

    auto lookup = lookup_session(session);
    // LookupSession now forwards target prefix reuse cleanly while synchronizing its N-gram history.
    REQUIRE(lookup->committed_tokens().empty() && !lookup->rewind_prefix(1));
    const auto lookup_turn1 = generate(session, tokenizer, request, {}, nullptr, lookup.get());
    REQUIRE(lookup_turn1.reused_prompt_tokens == 0 && session.resets == 5);
    REQUIRE(std::ranges::equal(lookup->committed_tokens(), request.prompt_tokens));
    request.prompt_tokens.push_back(d);
    request.prompt_tokens.push_back(a);
    const auto lookup_turn2 = generate(session, tokenizer, request, {}, nullptr, lookup.get());
    REQUIRE(lookup_turn2.reused_prompt_tokens == request.prompt_tokens.size() - 2 && session.resets == 5);

    // Hybrid recurrent checkpoint session: pure append is 0-copy; regen/edit restores nearest saved checkpoint.
    struct HybridCheckpointSession final : Session {
        PrefixLedger ledger;
        StateCheckpointStore ckpts{4};
        std::uint64_t recurrent = 0;
        unsigned resets = 0, restores = 0, saves = 0;
        void reset() override {
            ++resets;
            ledger.begin_reset();
            ckpts.clear();
            recurrent = 0;
            ledger.finish_reset();
        }
        std::span<const Id> committed_tokens() const override { return ledger.committed(); }
        bool needs_prefix_checkpoints() const override { return true; }
        void save_prefix_checkpoint() override {
            ++saves;
            std::vector<std::byte> blob(sizeof(recurrent));
            std::memcpy(blob.data(), &recurrent, sizeof(recurrent));
            ckpts.save(ledger.size(), std::move(blob));
        }
        std::size_t rewind_prefix(std::size_t max_keep) override {
            if (!ledger.can_rewind(max_keep)) return 0;
            if (max_keep == ledger.size()) return max_keep; // pure append: 0 copy
            const auto* e = ckpts.find_best(max_keep);
            if (!e) return 0;
            std::memcpy(&recurrent, e->blob.data(), sizeof(recurrent));
            ledger.truncate(e->pos);
            ckpts.prune_after(e->pos);
            ++restores;
            return e->pos;
        }
        void prefill(std::span<const Id> ids, std::span<float> logits) override {
            ledger.begin_write(ids.size());
            for (Id id : ids) recurrent = recurrent * 131 + std::uint64_t(id + 1);
            ledger.commit(ids);
            std::ranges::fill(logits, -1.0f);
            logits[static_cast<std::size_t>(recurrent % 4 + 1)] = 1.0f;
        }
        void decode(Id token, std::span<float> logits) override { prefill({&token, 1}, logits); }
    };
    HybridCheckpointSession hybrid;
    GenerationRequest hreq{{a, b, c, d}, 64, 2, {}, {}};
    const auto h1 = generate(hybrid, tokenizer, hreq);
    REQUIRE(h1.reused_prompt_tokens == 0 && hybrid.resets == 1 && hybrid.saves == 2);
    // Regenerate same prompt: restores checkpoint at prompt.size() - 1 = 3!
    const auto h_regen = generate(hybrid, tokenizer, hreq);
    REQUIRE(h_regen.reused_prompt_tokens == 3 && h_regen.prefilled_prompt_tokens == 1 &&
            hybrid.resets == 1 && hybrid.restores == 1 && h_regen.tokens == h1.tokens);
    // Normal multi-turn append extending [a, b, c, d, h1.tokens[0]]: 0-copy pure append!
    hreq.prompt_tokens = {a, b, c, d, h1.tokens[0], a, b};
    const auto prev_restores = hybrid.restores;
    const auto h_append = generate(hybrid, tokenizer, hreq);
    REQUIRE(h_append.reused_prompt_tokens == 5 && h_append.prefilled_prompt_tokens == 2 &&
            hybrid.resets == 1 && hybrid.restores == prev_restores);
    // Edit turn 2 (still shares [a, b, c, d, h1.tokens[0]]): restores checkpoint <= 5!
    hreq.prompt_tokens = {a, b, c, d, h1.tokens[0], c, d};
    const auto h_edit = generate(hybrid, tokenizer, hreq);
    REQUIRE(h_edit.reused_prompt_tokens == 5 && hybrid.resets == 1 && hybrid.restores == prev_restores + 1);
    // Unrelated new chat: falls back cleanly to reset().
    hreq.prompt_tokens = {d, d, d};
    const auto h_new = generate(hybrid, tokenizer, hreq);
    REQUIRE(h_new.reused_prompt_tokens == 0 && hybrid.resets == 2);
    // A known reply header: the checkpoint sits in front of it, for a retry and for a next turn that drops the header.
    hreq.prompt_tokens = {a, b, c, d, c, d};
    hreq.reply_header = 2;
    const auto h_head = generate(hybrid, tokenizer, hreq);
    REQUIRE(h_head.reused_prompt_tokens == 0);
    const auto h_retry = generate(hybrid, tokenizer, hreq);
    REQUIRE(h_retry.reused_prompt_tokens == 4 && h_retry.tokens == h_head.tokens);
    hreq.prompt_tokens = {a, b, c, d, a, b, c, d};
    REQUIRE(generate(hybrid, tokenizer, hreq).reused_prompt_tokens == 4);
    REQUIRE(generate(hybrid, tokenizer, hreq).reused_prompt_tokens == 6);
    // The evicted checkpoint's buffer is taken over; the store keeps its size and the earliest entry.
    StateCheckpointStore store(3);
    for (std::size_t pos = 1; pos <= 3; ++pos) store.save(pos, std::vector<std::byte>(8, std::byte(pos)));
    auto buffer = store.buffer(4);
    REQUIRE(buffer.size() == 4 && store.size() == 2 && store.find_best(2)->pos == 1);
    store.save(9, std::move(buffer));
    REQUIRE(store.size() == 3 && store.find_best(9)->pos == 9 && store.find_best(8)->pos == 3);
}

void speculative_prefix_scenarios(const Tokenizer& tokenizer, const PrefixCacheEnv& env) {
    for (const unsigned common : {9u, 10u}) {
        Ids baseline;
        for (const bool speculative : {false, true}) {
            for (const bool cache : {false, true}) {
                env.set(cache);
                PrefixTrackingSession session;
                auto* spec = speculative ? &session : nullptr;
                GenerationRequest request{Ids(10, d), 64, 5, {}, {"B"}};
                const auto stopped = generate(session, tokenizer, request, {}, nullptr, spec);
                REQUIRE(stopped.tokens == Ids{a, b} && stopped.text == "A" && stopped.finish_reason == "stop");
                Ids committed(10, d);
                committed.push_back(a);
                if (speculative) committed.push_back(b);
                REQUIRE(std::ranges::equal(session.committed_tokens(), committed));
                REQUIRE(session.max_written_pos == (speculative ? 14u : 11u));
                if (speculative) REQUIRE(stopped.draft_tokens == 3 && stopped.accepted_draft_tokens == 1);

                request.prompt_tokens = Ids(common, d);
                request.prompt_tokens.insert(request.prompt_tokens.end(), {c, b});
                request.stop_strings.clear();
                if (speculative && cache && common == 10) {
                    std::atomic<bool> cancel{false};
                    session.cancel_on_rewind = &cancel;
                    const auto interrupted = generate(session, tokenizer, request, {}, &cancel, spec);
                    session.cancel_on_rewind = nullptr;
                    REQUIRE(interrupted.finish_reason == "cancelled" && interrupted.prefilled_prompt_tokens == 0);
                    REQUIRE(session.kv == Ids(10, d) && session.max_written_pos == 14);
                    REQUIRE(!session.rewind_prefix(9)); // The earlier speculative tail still counts.
                }
                const auto next = generate(session, tokenizer, request, {}, nullptr, spec);
                const auto reused = cache && (!speculative || common == 10) ? common : 0;
                REQUIRE(next.reused_prompt_tokens == reused && next.prefilled_prompt_tokens == common + 2 - reused);
                REQUIRE(session.resets == (reused ? 1u : 2u));
                if (!speculative && !cache) baseline = next.tokens;
                REQUIRE(next.tokens == baseline && next.tokens.size() == request.max_tokens);
            }
        }
    }
}

void telemetry_test() {
    TimedSession spec;
    SpeculativeTelemetry metrics;
    metrics.record(spec, 3, 4);
    metrics.record(spec, 4, 2);
    metrics.record(spec, 0, 1);
    double intervals[]{20, 10, 30};
    metrics.summarize(intervals);
    REQUIRE(metrics.draft_tokens == 7 && metrics.accepted_draft_tokens == 4 && metrics.verify_rounds == 2);
    REQUIRE(metrics.acceptance_rate == 4.0 / 7 && metrics.tokens_per_verify == 3);
    REQUIRE(metrics.draft_ms == 3.75 && metrics.verify_ms == 7.5 && metrics.p95_ms == 29);
    REQUIRE(metrics.extra_vram_bytes == 32 * MiB);
}

void lookup_test() {
    NgramDrafter drafter;
    const Ids longest{1,2,3,4,5,6,9, 5,6,8, 1,2,3,4,5,6};
    REQUIRE(std::ranges::equal(drafter.propose(longest, 2), Ids{9,5}));
    const Ids recent{1,2,7, 1,2,8, 1,2};
    REQUIRE(std::ranges::equal(drafter.propose(recent, 1), Ids{8}));
    const Ids overlapping{1,1,1};
    REQUIRE(std::ranges::equal(drafter.propose(overlapping, 4), Ids{1}));
    const Ids miss{1,2,3,4};
    REQUIRE(drafter.propose(miss, 2).empty());
    REQUIRE(drafter.propose(miss, 2).empty());
    REQUIRE(drafter.propose(recent, 0).empty());
    REQUIRE(drafter.propose(recent, 2).empty());
    REQUIRE(drafter.propose(miss, 2).empty());
    REQUIRE(drafter.propose(recent, 2).empty());
    REQUIRE(drafter.propose(recent, 2).empty());
    REQUIRE(std::ranges::equal(drafter.propose(recent, 1), Ids{8}));
    REQUIRE(drafter.propose(miss, 2).empty());
    REQUIRE(drafter.propose(miss, 2).empty());
    drafter.reset();
    REQUIRE(std::ranges::equal(drafter.propose(recent, 1), Ids{8}));
}

void scenarios(const Tokenizer& tokenizer) {
    const OpenAiApi api(tokenizer, "test", 32);
    const auto complete = [&](std::string_view stop) {
        auto body = std::string(R"({"prompt":"ABCDA","max_tokens":4)");
        if (!stop.empty()) body += R"(,"stop":"CD")";
        body += '}';
        return std::get<CompletionRequest>(api.prepare({"POST", "/v1/completions", {}, body}));
    };
    const auto normal = complete({});
    REQUIRE(normal.generation.prompt_tokens == Ids{a,b,c,d,a});
    Target target;
    auto spec = lookup_session(target);
    const auto check = [&](CompletionRequest request, const Ids& script, std::string_view text,
                           Ids tokens, std::size_t accepted, std::string_view finish) {
        target.script = script;
        const auto start_resets = target.resets;
        const auto start_verifies = target.verifies;
        const auto result = generate(target, tokenizer, request.generation, {}, nullptr, spec.get());
        REQUIRE(result.text == text && result.tokens == tokens && result.finish_reason == finish);
        REQUIRE(result.verify_rounds == 1 && result.draft_tokens == 2 && result.accepted_draft_tokens == accepted);
        REQUIRE(result.acceptance_rate == double(accepted) / 2 && result.tokens_per_verify == accepted + 1);
        REQUIRE(result.extra_vram_bytes == 0 && result.ttft_ms >= 1 && result.p95_ms >= 0);
        const auto committed = target.kv;
        std::atomic<bool> cancel{false};
        const auto response = api.complete(target, spec.get(), request, cancel);
        REQUIRE(response.status == 200);
        const auto parsed = json::parse(response.body);
        const auto& choice = std::get<json::Value::Array>(std::get<json::Value::Object>(parsed.data).at("choices").data).front();
        const auto& fields = std::get<json::Value::Object>(choice.data);
        REQUIRE(std::get<std::string>(fields.at("text").data) == text);
        REQUIRE(std::get<std::string>(fields.at("finish_reason").data) == finish);
        REQUIRE(target.kv == committed && target.resets == start_resets + 2 && target.verifies == start_verifies + 2);
    };
    check(normal, {b,c,d,a}, "BCDA", {b,c,d,a}, 2, "length");
    check(normal, {b,c,a,d}, "BCAD", {b,c,a,d}, 1, "length");
    auto end = normal;
    end.generation.prompt_tokens = {a,b,eos,d,a};
    check(end, {b,eos,d,a}, "B", {b}, 2, "stop");
    check(complete("CD"), {b,c,d,a}, "B", {b,c,d}, 2, "stop");

    std::atomic<bool> cancel{false};
    target.script = {b,c,d,a};
    const auto interrupted = generate(target, tokenizer, normal.generation, [&](auto piece) {
        if (piece == "C") cancel = true;
    }, &cancel, spec.get());
    REQUIRE(interrupted.text == "BC" && interrupted.finish_reason == "cancelled");
    const auto cancelled_kv = target.kv;
    REQUIRE(cancelled_kv.size() == normal.generation.prompt_tokens.size() + 3);
    cancel = false;
    unsigned frames = 0;
    auto stream = normal;
    stream.stream = true;
    api.stream(target, spec.get(), stream, cancel, [&](auto frame) {
        REQUIRE(frame.starts_with("data: "));
        return ++frames < 2;
    });
    REQUIRE(cancel && frames == 2 && target.kv == cancelled_kv);
    check(normal, {b,c,a,d}, "BCAD", {b,c,a,d}, 1, "length");
}

void rejection_sampling_test() {
    constexpr unsigned draws = 50000;
    const std::vector<float> target_logits{1.2f, 0.4f, -0.3f, 0.9f, -1.0f}, draft_logits{-0.5f, 1.5f, 0.2f, 0.6f, 0.1f};
    const Ids history{0, 3, 3};
    const SamplerConfig configs[]{
        {1, 0, 1, 0, 1, 64, 7}, {0.8f, 0, 0.9f, 0, 1.15f, 64, 8}, {0.7f, 3, 1, 0, 1, 64, 9}, {1, 0, 1, 0.3f, 1.3f, 2, 10},
        {0, 40, 0.95f, 0.05f, 1.5f, 64, 11}};
    for (const auto& config : configs) {
        Sampler sampler(config);
        const auto target = sampler.distribution(target_logits, history);
        const auto draft = sampler.distribution(draft_logits, history);
        // Modes: target only, sampled draft, fixed draft (each token, including ones outside the target support).
        for (int mode = -2; mode < 5; ++mode) {
            std::array<unsigned, 5> counts{};
            unsigned accepted = 0;
            for (unsigned i = 0; i < draws; ++i) {
                Id out = -1;
                if (mode == -2) out = sampler.sample(target_logits, history);
                else {
                    const Id proposal = mode == -1 ? sampler.sample_from(draft) : mode;
                    const bool kept = sampler.accept_or_resample(target, proposal, mode == -1 ? &draft : nullptr, out);
                    REQUIRE(kept == (out == proposal));
                    accepted += kept;
                }
                ++counts.at(std::size_t(out));
            }
            double overlap = mode >= 0 ? target.prob(mode) : 0;
            for (Id id = 0; id < 5; ++id) {
                const double p = target.prob(id);
                REQUIRE(std::abs(double(counts[id]) / draws - p) < 0.01);
                REQUIRE(p > 0 || !counts[id]);
                if (mode == -1) overlap += std::min(p, draft.prob(id));
            }
            if (mode >= -1) REQUIRE(std::abs(double(accepted) / draws - overlap) < 0.01);
        }
    }
    // Large unfiltered supports must not go quadratic.
    std::vector<float> wide(262144), wide_draft(262144);
    for (std::size_t i = 0; i < wide.size(); ++i) wide[i] = float(i % 7), wide_draft[i] = float(i % 5);
    Sampler open({1, 0, 1, 0, 1, 64, 3});
    const auto p = open.distribution(wide), q = open.distribution(wide_draft);
    REQUIRE(p.items.size() == wide.size());
    for (int i = 0; i < 8; ++i) {
        Id out = -1;
        (void)open.accept_or_resample(p, open.sample_from(q), &q, out);
        REQUIRE(out >= 0 && std::size_t(out) < wide.size());
    }
}

// A first-order Markov target with a different Markov drafter.
struct MarkovSession final : SpeculativeSession {
    bool sampled_draft = true;
    unsigned sampled_rounds = 0;
    Ids kv, window;

    static std::array<float, vocab> row(Id id, float shift) {
        std::array<float, vocab> logits{};
        for (Id i = 0; i < vocab; ++i) logits[i] = i <= eos ? -30.0f : 1.5f * std::sin(shift + 1.7f * i + 2.3f * id);
        return logits;
    }
    void reset() override { kv.clear(); }
    void prefill(std::span<const Id> ids, std::span<float> logits) override {
        kv.insert(kv.end(), ids.begin(), ids.end());
        std::ranges::copy(row(kv.back(), 0), logits.begin());
    }
    void decode(Id token, std::span<float> logits) override { prefill({&token, 1}, logits); }
    unsigned batch_verify_width() const override { return 4; }
    bool supports_sampled_verify() const override { return true; }
    unsigned verify_sampled(Id token, std::span<const Id> draft, Sampler& sampler, std::span<const Id> history,
                            Id& next) override {
        return verify(token, draft, sampler, history, nullptr, next);
    }
    SpeculativeBlock decode_greedy(Id, unsigned) override { throw std::logic_error("greedy path used for sampling"); }
    bool supports_sampled_decode() const override { return true; }
    SpeculativeBlock decode_sampled(Id token, unsigned bound, Sampler& sampler, std::span<const Id> history) override {
        ++sampled_rounds;
        const auto drafted = std::min(bound, 4u) - 1;
        std::array<Id, 4> tokens{token};
        std::array<SampleDist, 4> dists;
        const auto recent = sampler.recent(history);
        window.assign(recent.begin(), recent.end());
        for (unsigned i = 0; i < drafted; ++i) {
            const auto logits = row(tokens[i], 0.6f);
            dists[i] = sampler.distribution(logits, window);
            tokens[i + 1] = sampled_draft ? sampler.sample_from(dists[i]) : dists[i].items.front().id;
            window.push_back(tokens[i + 1]);
        }
        const auto draft = std::span<const Id>(tokens).subspan(1, drafted);
        Id next = -1;
        const auto accepted = verify(token, draft, sampler, history, sampled_draft ? dists.data() : nullptr, next);
        return detail::sampled_block(draft, accepted, next);
    }

private:
    unsigned verify(Id token, std::span<const Id> draft, Sampler& sampler, std::span<const Id> history,
                    const SampleDist* dists, Id& next) {
        std::vector<float> rows;
        const auto add = [&](Id id) { const auto logits = row(id, 0); rows.insert(rows.end(), logits.begin(), logits.end()); };
        add(token);
        for (const auto id : draft) add(id);
        const auto recent = sampler.recent(history);
        window.assign(recent.begin(), recent.end());
        const auto accepted = detail::accept_sampled(sampler, window, draft, rows, vocab, dists, next);
        kv.push_back(token);
        kv.insert(kv.end(), draft.begin(), draft.begin() + accepted);
        return accepted;
    }
};

void sampled_generation_test(const Tokenizer& tokenizer, const PrefixCacheEnv& env) {
    env.set(false);
    MarkovSession session;
    const auto lookup = lookup_session(session);
    GenerationRequest request{{a, b, c, a, b}, 64, 40, {0.8f, 40, 0.9f, 0.05f, 1.15f, 64, 5}, {}};
    for (const bool sampled : {true, false}) {
        session.sampled_draft = sampled;
        const auto result = generate(session, tokenizer, request, {}, nullptr, &session);
        REQUIRE(result.generated_tokens == 40 && result.draft_steps > 0 && result.draft_tokens > 0);
        REQUIRE(result.accepted_draft_tokens > 0 && result.acceptance_rate <= 1);
        REQUIRE(result.draft_steps < result.generated_tokens);
    }
    REQUIRE(session.sampled_rounds > 0);
    REQUIRE(generate(session, tokenizer, request, {}, nullptr, lookup.get()).draft_tokens > 0);

    // Temperature 0 with a repeat penalty is deterministic, so every path returns the same tokens.
    request.sampler.temperature = 0;
    const auto expected = generate(session, tokenizer, request).tokens;
    for (auto* spec : {static_cast<SpeculativeSession*>(&session), lookup.get()}) {
        const auto result = generate(session, tokenizer, request, {}, nullptr, spec);
        REQUIRE(result.tokens == expected && result.draft_steps > 0);
    }

    // Whole sequences, so an error in the acceptance order or the provisional penalty window shows up.
    constexpr unsigned runs = 50000;
    request.max_tokens = 4;
    request.sampler = {0.9f, 0, 0.9f, 0, 1.4f, 3, 0};
    const auto frequencies = [&](SpeculativeSession* spec, std::uint64_t seed) {
        std::map<Ids, double> counts;
        for (unsigned i = 0; i < runs; ++i) {
            request.sampler.seed = seed + i;
            counts[generate(session, tokenizer, request, {}, nullptr, spec).tokens] += 1.0 / runs;
        }
        return counts;
    };
    const auto baseline = frequencies(nullptr, 1);
    const auto check = [&](SpeculativeSession* spec, std::uint64_t seed) {
        auto difference = frequencies(spec, seed);
        for (const auto& [tokens, share] : baseline) difference[tokens] -= share;
        double worst = 0, total = 0;
        for (const auto& [tokens, delta] : difference) {
            worst = std::max(worst, std::abs(delta));
            total += delta * delta;
        }
        // Two samples of size N have E[sum of squared differences] = 2 * (1 - sum p^2) / N.
        REQUIRE(worst < 0.01 && total < 3 * 2.0 / runs);
    };
    session.sampled_draft = true;
    check(&session, 1000001);
    session.sampled_draft = false;
    check(&session, 2000001);
    check(lookup.get(), 3000001);
}
} // namespace

static void window_test() {
    using Policy = rdna4::detail::DraftWindow;
    Policy w;
    REQUIRE(!w.wide());
    w.advance(3);
    REQUIRE(w.wide());
    w.advance(0);
    w.advance(1);
    REQUIRE(w.wide());
    w.advance(0);
    REQUIRE(!w.wide());
    const std::array<float, 7> certain{1,1,1,1,1,1,1};
    REQUIRE(w.choose({}) == 1);
    REQUIRE(w.choose(certain) == 8);
    const std::array<float, 2> modest{0.15f, 1};
    REQUIRE(w.choose(modest) == 3);
    for (int i = 0; i < 100; ++i) w.observe(modest, 0);
    REQUIRE(w.choose(modest) == 1);
    REQUIRE(w.choose(certain) == 8);
}

// Rounds of a drafter whose block yields `good` tokens when it is followed, on the QFN's measured round times.
static void pacer_test() {
    rdna4::detail::DraftPacer pacer;
    bool have = false;
    const auto run = [&](double tokens, unsigned rows, int rounds) {
        double ms = 0, made = 0, carry = 0;
        for (int i = 0; i < rounds; ++i) {
            const bool next = pacer.drafting();
            // Every third round has no draft worth verifying, as in measured text.
            const unsigned width = have && i % 3 ? rows : 1;
            unsigned produced = 1;
            if (width > 1) { carry += tokens; produced = unsigned(carry); carry -= produced; }
            const double cost = 12.4 + 3.6 * width + (next ? 2.3 : 0.4);
            pacer.round(width, produced, cost, next ? 2.3 : 0.4);
            have = next;
            ms += cost;
            made += produced;
        }
        return ms / made;
    };
    const double plain = 16.4;
    REQUIRE(run(5.8, 8, 200) < 0.7 * plain);       // useful drafts are never paused
    REQUIRE(pacer.drafting());
    REQUIRE(run(1.0, 2, 600) < 1.06 * plain);      // useless ones cost 27% unpaced
    REQUIRE(run(5.8, 8, 200) < 0.8 * plain);       // and useful ones resume
    pacer.restart();
    REQUIRE(pacer.drafting());
}

int main() try {
    window_test();
    pacer_test();
    rejection_sampling_test();
    lookup_test();
    telemetry_test();
    const auto tokenizer = TokenizerFixture{}.load();
    scenarios(tokenizer);
    const PrefixCacheEnv env;
    prefix_scenarios(tokenizer, env);
    speculative_prefix_scenarios(tokenizer, env);
    sampled_generation_test(tokenizer, env);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "speculative test: " << error.what() << '\n';
    return 1;
}
