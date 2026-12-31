#include <rdna4/server.hpp>
#include <rdna4/speculative.hpp>
#include "../src/dashboard_ui.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <cerrno>
#endif

#include <algorithm>
#include <chrono>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace rdna4;
using Id = std::int32_t;
using Ids = std::vector<Id>;
using json::Value;
namespace fs = std::filesystem;
using namespace std::chrono_literals;

#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

namespace {
enum : Id { unknown, bos, eog, a, b, c, d, han, geul, byte_base };
enum : Id { think_open = byte_base + 256, think_and_key, json_text, think_and_invalid, fixture_vocab };

template<class T> void put(std::ofstream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void put_string(std::ofstream& out, std::string_view value) {
    put<std::uint64_t>(out, value.size());
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
}

struct Fixture {
    fs::path dir = fs::temp_directory_path() / ("mofu-server-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    Fixture() { REQUIRE(fs::create_directory(dir)); }
    ~Fixture() { std::error_code ignored; fs::remove_all(dir, ignored); }

    Tokenizer tokenizer(bool space_prefix = true) const {
        const auto path = dir / (space_prefix ? "fixture.gguf" : "plain.gguf");
        std::ofstream out(path, std::ios::binary);
        out.write("GGUF", 4);
        put(out, 3u);
        put<std::uint64_t>(out, 0);
        put<std::uint64_t>(out, space_prefix ? 6 : 7);
        const auto metadata = [&](std::string_view key, std::string_view value) {
            put_string(out, key); put(out, 8u); put_string(out, value);
        };
        const auto token_id = [&](std::string_view key, Id value) {
            put_string(out, key); put(out, 4u); put(out, value);
        };
        metadata("general.architecture", "qwen2");
        metadata("tokenizer.ggml.model", "llama");
        if (!space_prefix) {
            put_string(out, "tokenizer.ggml.add_space_prefix");
            put(out, 7u);
            put(out, std::uint8_t{0});
        }
        token_id("tokenizer.ggml.bos_token_id", bos);
        token_id("tokenizer.ggml.eos_token_id", eog);
        token_id("tokenizer.ggml.unknown_token_id", unknown);
        put_string(out, "tokenizer.ggml.tokens");
        put(out, 9u);
        put(out, 8u);
        put<std::uint64_t>(out, fixture_vocab);
        for (const auto* piece : {"<unk>", "<s>", "</s>", "A", "B", "C", "D", "한", "글"})
            put_string(out, piece);
        constexpr std::string_view hex = "0123456789ABCDEF";
        for (unsigned i = 0; i < 256; ++i) {
            const char piece[] = {'<', '0', 'x', hex[i >> 4], hex[i & 15], '>'};
            put_string(out, {piece, sizeof(piece)});
        }
        for (const auto* piece : {"<think>", "</think>{\"a\":", "\"<think>\"}", "</think>oops"}) put_string(out, piece);
        out.close();
        REQUIRE(out.good());
        return Tokenizer::load(path);
    }
};

const Value& member(const Value& object, const char* name) {
    const auto* fields = object.get_if<Value::Object>();
    REQUIRE(fields && fields->contains(name));
    return fields->at(name);
}

const Value& first(const Value& array) {
    const auto* items = array.get_if<Value::Array>();
    REQUIRE(items && !items->empty());
    return items->front();
}

const std::string& str(const Value& value) {
    const auto* string = value.get_if<std::string>();
    REQUIRE(string);
    return *string;
}

double num(const Value& value) {
    const auto* number = value.get_if<json::Number>();
    REQUIRE(number);
    return std::stod(number->spelling);
}

bool has(const Value& object, const char* name) {
    const auto* fields = object.get_if<Value::Object>();
    return fields && fields->contains(name);
}

void check_status_shape(const Value& status) {
    for (const auto* key : {"version", "model", "hardware", "metrics", "history"}) REQUIRE(has(status, key));
    for (const auto* key : {"name", "file", "family", "context", "max_batch", "vocab_size", "draft_model",
             "vision_model", "speculative_active", "mode", "threads", "cpu_isa", "gpu_ids", "rationale",
              "thinking", "thinking_default", "contexts"})
        REQUIRE(has(member(status, "model"), key));
    for (const auto* key : {"busy", "pending_requests", "total_requests", "total_prompt_tokens",
             "total_generated_tokens", "uptime_seconds", "last_pp_tok_s", "last_tg_tok_s", "last_ttft_ms",
             "last_acceptance_rate", "last_tokens_per_verify"})
        REQUIRE(has(member(status, "metrics"), key));
    REQUIRE(has(member(status, "hardware"), "gpus") && has(member(status, "hardware"), "host"));
    REQUIRE(member(status, "history").get_if<Value::Array>());
}

void dashboard_tests() {
    // Every piece stays far below MSVC's 16,380-byte literal limit and the join is exact.
    std::size_t total = 0;
    for (const auto piece : dashboard_ui_pieces) {
        REQUIRE(!piece.empty() && piece.size() <= dashboard_ui_piece_limit && piece.size() < 16380);
        total += piece.size();
    }
    const auto& html = dashboard_ui_html();
    REQUIRE(html.size() == total && &html == &dashboard_ui_html());
    REQUIRE(html.starts_with("<!doctype html>") && html.find("<html") != html.npos);
    REQUIRE(html.find("</html>") != html.npos && html.find("mofu") != html.npos);
    REQUIRE(html.find("/api/status") != html.npos && html.find("/v1/chat/completions") != html.npos);
    REQUIRE(html.find("id=\"responseFormat\"") != html.npos && html.find("body.response_format={type:formatEl.value}") != html.npos);
    REQUIRE(html.find("KV hit ") != html.npos && html.find("kvHit(t)") != html.npos);
    std::string lower(html);
    for (auto& c : lower) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    std::string retired_name = "s";
    retired_name += "trata"; // A retired project name must never ship in the UI.
    REQUIRE(lower.find(retired_name) == lower.npos);
}

void telemetry_tests() {
    unsigned queries = 0;
    ServerModelInfo info;
    info.version = "9.9.9";
    info.model_name = "fixture";
    info.gpu_ids = {0, 1};
    info.mode = "dual-gpu";
    ServerTelemetry telemetry(info, [&] {
        ++queries;
        HardwareProfile h;
        h.total_ram = 64ull << 30;
        h.available_ram = 40ull << 30;
        h.available_commit = 50ull << 30;
        h.commit_limit = 80ull << 30;
        GpuInfo gpu;
        gpu.hip_ordinal = 1;
        gpu.name = "Radeon";
        gpu.arch = "gfx1201";
        gpu.drives_display = true;
        gpu.vram_total = 16ull << 30;
        gpu.vram_free = 4ull << 30;
        gpu.wddm_known = gpu.wddm_shared_known = true;
        gpu.wddm_budget = 15ull << 30;
        gpu.wddm_usage = 12ull << 30;
        gpu.wddm_shared_budget = 32ull << 30;
        gpu.wddm_shared_usage = 3ull << 30;
        h.gpus.push_back(gpu);
        return h;
    }, std::chrono::hours(1));
    auto snapshot = telemetry.snapshot(3);
    REQUIRE(snapshot.hardware_known && snapshot.gpus.size() == 1 && snapshot.pending_requests == 3);
    REQUIRE(snapshot.gpus[0].wddm_nonlocal_budget == (32ull << 30) && snapshot.gpus[0].drives_display);
    REQUIRE(!snapshot.busy && snapshot.history.empty() && snapshot.last_tg_tok_s == 0);
    telemetry.begin();
    REQUIRE(telemetry.snapshot().busy);
    for (unsigned i = 0; i < ServerTelemetry::history_limit + 5; ++i) {
        ServerTurn turn;
        turn.prompt_tokens = 10;
        turn.prompt_reused_tokens = 7;
        turn.prompt_prefilled_tokens = 3;
        turn.generated_tokens = i + 1;
        turn.tg_tok_s = 50.0 + i;
        turn.stop_reason = "stop";
        telemetry.finish(turn);
    }
    telemetry.begin();
    telemetry.fail();
    snapshot = telemetry.snapshot();
    REQUIRE(queries == 1); // The hardware sample is cached across snapshots.
    REQUIRE(!snapshot.busy && snapshot.total_requests == ServerTelemetry::history_limit + 6);
    REQUIRE(snapshot.failed_requests == 1 && snapshot.total_prompt_tokens == 250);
    REQUIRE(snapshot.history.size() == ServerTelemetry::history_limit);
    REQUIRE(snapshot.history.front().generated_tokens == 6 && snapshot.history.back().generated_tokens == 25);
    REQUIRE(snapshot.last_tg_tok_s == 74.0);

    const auto status = json::parse(status_json(snapshot));
    check_status_shape(status);
    REQUIRE(str(member(status, "version")) == "9.9.9" && str(member(member(status, "model"), "mode")) == "dual-gpu");
    REQUIRE(str(member(member(status, "model"), "file")) == "fixture"); // Without an alias.
    const auto& gpu = first(member(member(status, "hardware"), "gpus"));
    REQUIRE(str(member(gpu, "arch")) == "gfx1201" && num(member(gpu, "wddm_usage")) == double(12ull << 30));
    REQUIRE(member(status, "history").get_if<Value::Array>()->size() == ServerTelemetry::history_limit);
    const auto& history_turn = first(member(status, "history"));
    REQUIRE(num(member(history_turn, "prompt_reused_tokens")) == 7);
    REQUIRE(num(member(history_turn, "prompt_prefilled_tokens")) == 3);
    REQUIRE(num(member(member(status, "metrics"), "last_tg_tok_s")) == 74.0);
    REQUIRE(!has(status, "expert_cache")); // Backends without an expert cache leave it out.

    // The counters of the last turn that had them, as read on the worker thread.
    telemetry.finish({}, {.hits = 300, .misses = 100, .cpu_fallbacks = 40, .valid = true});
    telemetry.finish({}, {.hits = 1, .misses = 1});
    snapshot = telemetry.snapshot();
    REQUIRE(snapshot.expert_cache.valid && snapshot.expert_cache.hits == 300);
    const auto counted = json::parse(status_json(snapshot));
    const auto& experts = member(counted, "expert_cache");
    REQUIRE(num(member(experts, "hits")) == 300 && num(member(experts, "misses")) == 100);
    REQUIRE(num(member(experts, "hit_rate")) == 0.75 && num(member(experts, "cpu_fallbacks")) == 40);
    snapshot.expert_cache = {.valid = true}; // No routes yet: a rate of 0, not NaN.
    REQUIRE(num(member(member(json::parse(status_json(snapshot)), "expert_cache"), "hit_rate")) == 0);

    GenerationResult result;
    result.generated_tokens = 8;
    result.prompt_count = 100;
    result.reused_prompt_tokens = 80;
    result.prefilled_prompt_tokens = 20;
    result.prompt_ms = 50;
    result.decode_count = 7;
    result.decode_ms = 70;
    result.ttft_ms = 55;
    result.draft_steps = 3;
    result.accepted_draft_tokens = 4;
    result.acceptance_rate = 0.5;
    result.tokens_per_verify = 2.25;
    result.finish_reason = "length";
    const auto turn = make_turn(result, 100, true, true);
    REQUIRE(turn.prompt_tokens == 100 && turn.prompt_reused_tokens == 80 && turn.prompt_prefilled_tokens == 20);
    REQUIRE(turn.pp_tok_s == 400.0 && turn.tg_tok_s == 100.0 && turn.ttft_ms == 55);
    REQUIRE(turn.speculative && turn.draft_steps == 3 && turn.accepted_draft_tokens == 4);
    REQUIRE(turn.stop_reason == "length" && turn.timestamp_ms > 0 && turn.chat && turn.stream);

    unsigned refreshes = 0;
    ServerTelemetry expired({}, [&] {
        HardwareProfile h;
        h.available_ram = ++refreshes;
        return h;
    }, std::chrono::milliseconds(0));
    expired.begin();
    const auto cold_busy = expired.snapshot();
    REQUIRE(cold_busy.busy && !cold_busy.hardware_known && refreshes == 0);
    expired.finish({});
    REQUIRE(expired.snapshot().ram_available == 1 && refreshes == 1);
    expired.begin();
    const auto warm_busy = expired.snapshot();
    REQUIRE(warm_busy.busy && warm_busy.hardware_known && warm_busy.ram_available == 1 && refreshes == 1);
    expired.finish({});
    REQUIRE(expired.snapshot().ram_available == 2 && refreshes == 2);
}

void json_tests() {
    const auto parsed = json::parse(R"({"nested":[{"value":"\uD55C\uAE00\uD83D\uDE00","flag":true,"empty":null},-1.25e+6,false],"raw":"한글😀","esc":"\"\\\/\b\f\n\r\t\u0000"})");
    const auto& nested = first(member(parsed, "nested"));
    REQUIRE(str(member(nested, "value")) == str(member(parsed, "raw")));
    REQUIRE(str(member(nested, "value")) == "한글😀");
    REQUIRE(str(member(parsed, "esc")) == std::string("\"\\/\b\f\n\r\t\0", 9));
    REQUIRE(std::get<bool>(member(nested, "flag").data));
    REQUIRE(std::holds_alternative<std::nullptr_t>(member(nested, "empty").data));
    const auto encoded = json::serialize(parsed);
    REQUIRE(json::serialize(json::parse(encoded)) == encoded);
    REQUIRE(json::serialize(json::parse("18446744073709551615")) == "18446744073709551615");
    REQUIRE(json::serialize(json::parse("1e9999")) == "1e9999");
    for (const std::string_view invalid : {"", "{", "[1,]", "{\"x\":0,}", "01", "1.", "1e+", "true null",
             "\"\\uD800\"", "\"\\uDC00\"", "\"\\uD800\\u0000\"", "\"\\q\"", "\"\n\"", "\"\xc0\x80\"",
             "{\"x\":1,\"x\":2}"}) {
        bool rejected = false;
        try { (void)json::parse(invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        REQUIRE(rejected);
    }
    bool deep_rejected = false;
    try { (void)json::parse(std::string(80, '[') + "0" + std::string(80, ']')); }
    catch (const std::invalid_argument&) { deep_rejected = true; }
    REQUIRE(deep_rejected);
}

struct MockSession final : SpeculativeSession {
    explicit MockSession(Ids script, bool full_logits = false)
        : script(std::move(script)), full_logits(full_logits) {}

    Ids script, prompt;
    bool full_logits;
    std::size_t cursor = 0;
    unsigned prefill_calls = 0, decode_calls = 0, block_calls = 0, last_bound = 0;
    Id boosted = -1;
    std::vector<float> rows;
    std::function<void()> before_prefill;

    void reset() override { cursor = 0; }
    void prefill(std::span<const Id> ids, std::span<float> logits) override {
        ++prefill_calls;
        if (before_prefill) before_prefill();
        prompt.assign(ids.begin(), ids.end());
        write(logits);
    }
    void decode(Id previous, std::span<float> logits) override {
        REQUIRE(previous == script.at(cursor - 1));
        ++decode_calls;
        write(logits);
    }
    SpeculativeBlock decode_greedy(Id previous, unsigned bound) override {
        REQUIRE(previous == script.at(cursor - 1));
        ++block_calls;
        last_bound = bound;
        const auto produced = std::min(bound, 3u);
        SpeculativeBlock block{{}, produced, produced - 1};
        if (full_logits) {
            constexpr auto vocab = fixture_vocab;
            rows.resize(produced * vocab);
            for (unsigned i = 0; i < produced; ++i) write(std::span(rows).subspan(i * vocab, vocab));
            block.logits = rows;
        } else {
            for (unsigned i = 0; i < produced; ++i) block.tokens[i] = script.at(cursor++);
        }
        return block;
    }

private:
    void write(std::span<float> logits) {
        std::ranges::fill(logits, -10.0f);
        logits[static_cast<std::size_t>(script.at(cursor++))] = 10.0f;
        if (boosted >= 0) logits[boosted] = 20;
    }
};

void generation_tests(const Tokenizer& tokenizer) {
    GenerationRequest request{{bos}, 20, 7, {}, {}};
    MockSession target({a, eog});
    constexpr Id first_han = byte_base + 0xed, middle_han = byte_base + 0x95, last_han = byte_base + 0x9c;
    for (const bool rows : {false, true}) {
        MockSession spec({first_han, middle_han, last_han, geul, a, eog, d}, rows);
        std::vector<std::string> pieces;
        const auto result = generate(target, tokenizer, request, [&](auto text) { pieces.emplace_back(text); },
                                     nullptr, &spec);
        REQUIRE(pieces == std::vector<std::string>{"한", "글", "A"});
        REQUIRE(result.text == "한글A" && result.finish_reason == "stop");
        REQUIRE(result.generated_tokens == 5 && result.tokens == Ids{first_han, middle_han, last_han, geul, a});
        REQUIRE(result.draft_steps == 2 && result.accepted_draft_tokens == 4 && result.decode_count == 6);
        REQUIRE(result.prompt_count == 1 && result.prompt_ms >= 0 && result.decode_ms >= 0);
        REQUIRE(spec.prefill_calls == 1 && spec.decode_calls == 0 && target.prefill_calls == 0);
    }

    MockSession first_eog({eog});
    auto result = generate(target, tokenizer, request, {}, nullptr, &first_eog);
    REQUIRE(result.generated_tokens == 0 && result.finish_reason == "stop" && !first_eog.block_calls);

    MockSession eos({a, b, eog, -1});
    result = generate(target, tokenizer, request, {}, nullptr, &eos);
    REQUIRE(result.tokens == Ids{a, b} && result.generated_tokens == 2 && result.finish_reason == "stop");
    REQUIRE(result.draft_steps == 1 && result.accepted_draft_tokens == 2);

    MockSession stopped({a, b, c, -1});
    request.stop_strings = {"BC"};
    result = generate(target, tokenizer, request, {}, nullptr, &stopped);
    REQUIRE(result.text == "A" && result.tokens == Ids{a, b, c} && result.finish_reason == "stop");
    REQUIRE(result.generated_tokens == 3 && stopped.block_calls == 1);
    request.stop_strings.clear();

    MockSession limited({a, b, c});
    request.max_tokens = 3;
    result = generate(target, tokenizer, request, {}, nullptr, &limited);
    REQUIRE(result.text == "ABC" && result.generated_tokens == 3 && result.finish_reason == "length");
    REQUIRE(limited.block_calls == 1 && limited.last_bound == 2);
    request.context = 2;
    result = generate(target, tokenizer, request, {}, nullptr, &limited);
    REQUIRE(result.text == "A" && result.draft_steps == 0 && limited.block_calls == 1);
    request.context = 20;
    request.max_tokens = 7;

    MockSession interrupted({a, b, -1, -1});
    std::atomic<bool> cancel{false};
    result = generate(target, tokenizer, request, [&](auto text) { if (text == "B") cancel = true; },
                      &cancel, &interrupted);
    REQUIRE(result.text == "AB" && result.finish_reason == "cancelled" && interrupted.block_calls == 1);
    REQUIRE(generate(target, tokenizer, request, {}, &cancel, &interrupted).generated_tokens == 0);
    REQUIRE(interrupted.prefill_calls == 1);

    MockSession unused({d});
    request.sampler.temperature = 0.5f;
    request.sampler.top_k = 1;
    result = generate(target, tokenizer, request, {}, nullptr, &unused);
    REQUIRE(result.text == "A" && result.finish_reason == "stop" && !result.draft_steps);
    request.sampler.temperature = 0;
    request.sampler.repeat_penalty = 1.5f;
    REQUIRE(generate(target, tokenizer, request, {}, nullptr, &unused).text == "A");
    REQUIRE(target.prefill_calls == 2 && target.decode_calls == 2 && unused.prefill_calls == 0);
}

// The end-of-sequence token plays the image placeholder: it is the fixture's only control token its template leaves out.
struct MockEncoder final : VisionEncoder {
    VisionConfig c;
    unsigned calls = 0;
    MockEncoder() {
        c.patch = 16;
        c.merge = 2;
        c.output = 2;
        c.min_tokens = 1;
        c.max_tokens = 64;
        c.begin = "C";
        c.pad = "</s>";
        c.end = "D";
    }
    const VisionConfig& config() const override { return c; }
    std::uint32_t max_tokens() const override { return 16; }
    void encode(const VisionImage& image, std::span<float> rows) override {
        ++calls;
        std::ranges::fill(rows, float(image.key % 997));
    }
};

struct ImageSession final : Session {
    Ids committed;
    std::vector<ImageInput> pictures;
    std::vector<std::size_t> prefills;
    unsigned resets = 0;
    bool checkpoints = false;

    bool accepts_images() const override { return true; }
    void set_images(std::span<const ImageInput> images) override { pictures.assign(images.begin(), images.end()); }
    std::span<const ImageInput> images() const override { return pictures; }
    std::span<const Id> committed_tokens() const override { return committed; }
    bool needs_prefix_checkpoints() const override { return checkpoints; }
    std::size_t rewind_prefix(std::size_t keep) override {
        committed.resize(std::min(keep, committed.size()));
        return committed.size();
    }
    void reset() override { ++resets; committed.clear(); }
    void prefill(std::span<const Id> ids, std::span<float> logits) override {
        const auto first = committed.size(), last = first + ids.size();
        for (const auto& image : pictures) {
            const auto end = image.begin + image.tokens();
            REQUIRE(last <= image.begin || last > end); // Never ends inside an image or on its last cell.
            if (end > first && image.begin < last) REQUIRE(image.rows && image.rows[0] == float(image.key % 997));
        }
        committed.insert(committed.end(), ids.begin(), ids.end());
        prefills.push_back(ids.size());
        answer(logits);
    }
    void decode(Id id, std::span<float> logits) override { committed.push_back(id); answer(logits); }

private:
    static void answer(std::span<float> logits) {
        std::ranges::fill(logits, 0.0f);
        logits[a] = 1.0f;
    }
};

VisionImage picture(const VisionConfig& c, std::uint8_t shade, std::uint32_t nx = 3, std::uint32_t ny = 2) {
    return prepare_pixels(c, std::vector<std::uint8_t>(std::size_t(nx) * ny * 32 * 32 * 3, shade), nx * 32, ny * 32, 16);
}

void image_generation_tests(const Tokenizer& tokenizer) {
    for (const bool checkpoints : {false, true}) {
        MockEncoder encoder;
        ImageSession session;
        session.checkpoints = checkpoints;
        const auto prompt = [&](std::initializer_list<std::uint8_t> shades, Ids tail) {
            GenerationRequest request{{bos, a}, 200, 1, {}, {}};
            for (const auto shade : shades) {
                auto image = picture(encoder.c, shade);
                const auto n = image.tokens();
                request.prompt_tokens.push_back(c);
                request.images.push_back({request.prompt_tokens.size(), std::move(image)});
                request.prompt_tokens.insert(request.prompt_tokens.end(), n, eog);
                request.prompt_tokens.push_back(d);
            }
            request.prompt_tokens.insert(request.prompt_tokens.end(), tail.begin(), tail.end());
            return request;
        };
        const auto run = [&](const GenerationRequest& request) {
            return generate(session, tokenizer, request, {}, nullptr, nullptr, &encoder);
        };
        auto result = run(prompt({1}, {b, b}));
        REQUIRE(result.image_tokens == 6 && encoder.calls == 1 && result.reused_prompt_tokens == 0);
        // Same picture, longer chat: the picture is neither encoded nor read again.
        result = run(prompt({1}, {b, b, b, b}));
        REQUIRE(encoder.calls == 1 && result.reused_prompt_tokens >= 12);
        // Another picture behind the same tokens: reuse stops in front of it.
        result = run(prompt({2}, {b, b, b, b}));
        REQUIRE(encoder.calls == 2 && result.reused_prompt_tokens == 3);
        // Back to the first one: its rows are still kept.
        result = run(prompt({1, 2}, {b}));
        REQUIRE(encoder.calls == 2 && result.reused_prompt_tokens == 3 && session.images().size() == 2);
        // The text that follows no image, after image cells were committed, starts before them.
        result = run(prompt({}, {b, b}));
        REQUIRE(result.reused_prompt_tokens <= 3 && session.images().empty() && result.image_tokens == 0);

        auto bad = prompt({1}, {});
        bad.prompt_tokens.pop_back(); // The image would end the prompt.
        bool rejected = false;
        try { (void)run(bad); } catch (const std::invalid_argument&) { rejected = true; }
        REQUIRE(rejected);
        rejected = false;
        try { (void)generate(session, tokenizer, prompt({1}, {b}), {}); } catch (const std::invalid_argument&) { rejected = true; }
        REQUIRE(rejected); // No encoder.
    }
}

std::string base64(std::string_view data) {
    constexpr std::string_view digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (std::size_t i = 0; i < data.size(); i += 3) {
        std::uint32_t bits = 0;
        for (std::size_t k = 0; k < 3; ++k) bits = bits << 8 | (i + k < data.size() ? std::uint8_t(data[i + k]) : 0);
        for (std::size_t k = 0; k < 4; ++k) out += i + k > data.size() ? '=' : digits[bits >> (18 - 6 * k) & 63];
    }
    return out;
}

void image_api_tests(const Tokenizer& tokenizer) {
    // 64 x 32 gray BMP: 2 x 1 tokens.
    std::string bmp = "BM";
    const auto u32 = [&](std::uint32_t v) { bmp.append(reinterpret_cast<const char*>(&v), 4); };
    for (const auto v : {54u + 64 * 32 * 3, 0u, 54u, 40u, 64u, 32u, 24u << 16 | 1, 0u, 0u, 0u, 0u, 0u, 0u}) u32(v);
    bmp.append(64 * 32 * 3, char(90));
    const auto url = "data:image/bmp;base64," + base64(bmp);
    const auto body = [](const std::string& parts) {
        return R"({"messages":[{"role":"user","content":[)" + parts + R"(]}],"max_tokens":1})";
    };
    const auto image = [](const std::string& link) { return R"({"type":"image_url","image_url":{"url":")" + link + R"("}})"; };

    MockEncoder encoder;
    OpenAiApi api(tokenizer, "fixture", 200, "key");
    const auto chat = [&](std::string text) { return api.prepare({"POST", "/v1/chat/completions", "Bearer key", std::move(text)}); };
    const auto status = [&](std::string text) { return std::get<HttpResponse>(chat(std::move(text))).status; };
    REQUIRE(api.max_body() == http_max_body && status(body(image(url))) == 400);
    api.set_vision(&encoder);
    REQUIRE(api.max_body() == http_max_image_body);

    auto request = std::get<CompletionRequest>(chat(body(R"({"type":"text","text":"A"},)" + image(url) + "," + image(url) +
                                                         R"(,{"type":"text","text":"B"})"))).generation;
    REQUIRE(request.images.size() == 2 && request.images[0].image.nx == 2 && request.images[0].image.ny == 1);
    REQUIRE(request.images[0].image.rgb[0] == 90 && request.images[0].image.key == request.images[1].image.key);
    const auto& tokens = request.prompt_tokens;
    const auto first = request.images[0].begin;
    REQUIRE(tokens[first - 2] == a && tokens[first - 1] == c && tokens[first] == eog && tokens[first + 1] == eog);
    REQUIRE(tokens[first + 2] == d && tokens[first + 3] == c && request.images[1].begin == first + 4 && tokens[first + 7] == b);
    REQUIRE(std::ranges::count(tokens, Id(eog)) == 4);

    for (const auto& text : {body(image("https://example.com/a.png")), body(image("data:image/png;base64,@@@@")),
                             body(image("data:image/png;base64,QUJD")), body(image("data:image/png,abc")),
                             body(R"({"type":"image_url"})"), body(R"({"type":"text","text":"</s>"})"),
                             body(R"({"type":"text","text":"</s>"},)" + image(url))})
        REQUIRE(status(text) == 400);
    REQUIRE(std::get<HttpResponse>(api.prepare({"POST", "/v1/completions", "Bearer key", R"({"prompt":"</s>"})"})).status == 400);

    ImageSession session;
    std::atomic<bool> cancel{false};
    ServerTurn turn;
    const auto parsed = std::get<CompletionRequest>(chat(body(image(url) + R"(,{"type":"text","text":"B"})")));
    const auto reply = json::parse(api.complete(session, nullptr, parsed, cancel, &turn).body);
    REQUIRE(num(member(member(reply, "timings"), "image_tokens")) == 2 && turn.image_tokens == 2 && encoder.calls == 1);

    encoder.c.pad = "A";
    bool rejected = false;
    try { api.set_vision(&encoder); } catch (const std::invalid_argument&) { rejected = true; }
    REQUIRE(rejected); // An ordinary token cannot stand for images.
}

// The reply header is what the template adds after the last turn, or the last token where it adds nothing.
void reply_header_tests(const Tokenizer& tokenizer) {
    const std::vector<ChatMessage> turns{{"user", "A"}};
    const auto text = format_chat(tokenizer, turns);
    const auto ids = tokenizer.encode_prompt(text);
    const auto header = reply_header_tokens(tokenizer, turns, text, ids);
    const auto closed = tokenizer.encode_prompt(format_chat(tokenizer, turns, false));
    REQUIRE(header > 1 && ids.size() - header == closed.size());
    REQUIRE(std::equal(closed.begin(), closed.end(), ids.begin()));
    REQUIRE(reply_header_tokens(tokenizer, turns, format_chat(tokenizer, turns, false), closed) == 1);
    REQUIRE(reply_header_tokens(tokenizer, turns, "other text", ids) == 0);
    OpenAiApi api(tokenizer, "fixture", 1024, "key");
    REQUIRE(std::get<CompletionRequest>(api.prepare({"POST", "/v1/chat/completions", "Bearer key",
        R"({"messages":[{"role":"user","content":"A"}],"max_tokens":1})"})).generation.reply_header == header);
}

void api_tests(const Tokenizer& tokenizer) {
    OpenAiApi api(tokenizer, "fixture", 64, "key");
    HttpRequest request{"POST", "/v1/completions", "Bearer key",
        R"({"prompt":"A","max_tokens":5,"temperature":0.5,"top_p":0.6,"top_k":2,"min_p":0.1,"repeat_penalty":1.2,"seed":18446744073709551615,"stop":["AB","CD"],"stream":true})"};
    const auto parsed = std::get<CompletionRequest>(api.prepare(request));
    const auto& generation = parsed.generation;
    REQUIRE(parsed.stream && !parsed.chat && generation.max_tokens == 5);
    REQUIRE(generation.sampler.temperature == 0.5f && generation.sampler.top_p == 0.6f &&
            generation.sampler.min_p == 0.1f && generation.sampler.top_k == 2 &&
            generation.sampler.repeat_penalty == 1.2f &&
            generation.sampler.seed == std::numeric_limits<std::uint64_t>::max());
    REQUIRE(generation.stop_strings == std::vector<std::string>{"AB", "CD"});

    const auto chat_body = R"({"messages":[{"role":"user","content":"A"}],"max_tokens":1})";
    const auto chat = std::get<CompletionRequest>(api.prepare({"POST", "/v1/chat/completions", "Bearer key", chat_body}));
    const auto counted = std::get<HttpResponse>(api.prepare({"POST", "/v1/chat/tokenize", "Bearer key", chat_body}));
    REQUIRE(counted.status == 200);
    REQUIRE(num(member(json::parse(counted.body), "prompt_tokens")) == chat.generation.prompt_tokens.size());
    REQUIRE(std::get<HttpResponse>(api.prepare({"POST", "/v1/chat/tokenize", {}, chat_body})).status == 401);
    REQUIRE(std::get<HttpResponse>(api.prepare({"POST", "/v1/chat/tokenize", "Bearer nope", chat_body})).status == 401);
    REQUIRE(std::get<HttpResponse>(api.prepare({"GET", "/v1/chat/tokenize", "Bearer key", {}})).status == 404);
    REQUIRE(std::get<HttpResponse>(api.prepare({"POST", "/v1/chat/tokenize", "Bearer key", "{}"})).status == 400);

    for (const auto* body : {"{", "[]", "{}", R"({"prompt":3})", R"({"prompt":"A","max_tokens":100})",
             R"({"prompt":"A","stream":1})", R"({"prompt":"A","stop":[1]})", R"({"prompt":"A","top_p":0})"}) {
        request.body = body;
        const auto response = std::get<HttpResponse>(api.prepare(request));
        REQUIRE(response.status == 400);
        REQUIRE(str(member(member(json::parse(response.body), "error"), "type")) == "invalid_request_error");
    }
    request.body = std::string(http_max_body + 1, ' ');
    REQUIRE(std::get<HttpResponse>(api.prepare(request)).status == 413);

    for (const auto* path : {"/", "/index.html"}) {
        const auto page = std::get<HttpResponse>(api.prepare({"GET", path, {}, {}}));
        REQUIRE(page.status == 200 && page.content_type == "text/html; charset=utf-8");
        REQUIRE(page.body == dashboard_ui_html());
    }
    REQUIRE(std::get<HttpResponse>(api.prepare({"GET", "/api/status", {}, {}})).status == 401);
    REQUIRE(std::get<HttpResponse>(api.prepare({"GET", "/api/status", "Bearer nope", {}})).status == 401);
    REQUIRE(std::get<HttpResponse>(api.prepare({"POST", "/api/status", "Bearer key", {}})).status == 404);
    const auto status = std::get<HttpResponse>(api.prepare({"GET", "/api/status", "Bearer key", {}}));
    REQUIRE(status.status == 200 && status.content_type == "application/json; charset=utf-8");
    const auto status_body = json::parse(status.body);
    check_status_shape(status_body);
    REQUIRE(str(member(member(status_body, "model"), "name")) == "fixture");
    REQUIRE(num(member(member(status_body, "model"), "context")) == 64);
    request.body = R"({"prompt":"A","stream":true})";
    MockSession session({a, b, -1, -1});
    std::atomic<bool> cancel{false};
    unsigned frames = 0;
    api.stream(session, &session, std::get<CompletionRequest>(api.prepare(request)), cancel, [&](auto frame) {
        REQUIRE(frame.starts_with("data: ") && frame.ends_with("\n\n"));
        ++frames;
        return frames < 2;
    });
    REQUIRE(cancel && frames == 2 && session.block_calls == 1);

    request.body = R"({"prompt":"A","max_tokens":0})";
    cancel = false;
    ServerTurn zero_turn;
    zero_turn.stop_reason = "unset";
    const auto zero = api.complete(session, &session, std::get<CompletionRequest>(api.prepare(request)), cancel,
                                   &zero_turn);
    const auto body = json::parse(zero.body);
    REQUIRE(has(body, "timings") && num(member(member(body, "timings"), "predicted_n")) == 0);
    REQUIRE(zero_turn.generated_tokens == 0 && zero_turn.stop_reason == "length" && zero_turn.tg_tok_s == 0);
    REQUIRE(str(member(first(member(body, "choices")), "text")).empty());
    REQUIRE(json::serialize(member(member(body, "usage"), "prompt_tokens")) ==
            std::to_string(tokenizer.encode_prompt("A").size()));
    REQUIRE(session.prefill_calls == 1);
}

HttpRequest browser(std::string method, std::string path, std::optional<std::string> host,
                    std::optional<std::string> origin, std::string body = {}) {
    HttpRequest request{std::move(method), std::move(path), {}, std::move(body)};
    request.host = std::move(host);
    request.origin = std::move(origin);
    return request;
}

unsigned status_of(const OpenAiApi& api, const HttpRequest& request) {
    const auto prepared = api.prepare(request);
    if (const auto* response = std::get_if<HttpResponse>(&prepared)) return response->status;
    return 200;
}

void origin_tests(const Tokenizer& tokenizer) {
    constexpr std::string_view body = R"({"prompt":"A"})";
    OpenAiApi open(tokenizer, "fixture", 64);
    // Non-browser clients send no Origin; loopback names and IP literals pass the Host check.
    for (const auto* host : {"localhost", "localhost:8080", "127.0.0.1:8080", "127.5.0.1", "[::1]:8080",
             "192.168.0.5:8080", "[fe80::1]:80", "LOCALHOST:8080", "app.localhost:3000"}) {
        REQUIRE(status_of(open, browser("POST", "/v1/completions", host, {}, std::string(body))) == 200);
    }
    REQUIRE(status_of(open, browser("POST", "/v1/completions", {}, {}, std::string(body))) == 200);
    // DNS rebinding: a page on evil.example resolved to 127.0.0.1 sends its own name as Host.
    for (const auto* host : {"evil.example:8080", "evil.example", "localhost.evil.example", "127.0.0.1.nip.io",
             "1.2.3:80", "256.1.1.1", "[::1", "a:b:c"}) {
        REQUIRE(status_of(open, browser("GET", "/health", host, {})) == 403);
        REQUIRE(status_of(open, browser("GET", "/", host, {})) == 403);
    }
    // Cross-origin pages are refused, including preflights and opaque (null) origins.
    for (const auto* origin : {"https://evil.example", "http://evil.example:8080", "null", "file://",
             "chrome-extension://abc", "http://127.0.0.1.evil.example", "http://localhost@evil.example"}) {
        REQUIRE(status_of(open, browser("POST", "/v1/completions", "127.0.0.1:8080", origin, std::string(body))) == 403);
        REQUIRE(status_of(open, browser("OPTIONS", "/v1/completions", "127.0.0.1:8080", origin)) == 403);
        REQUIRE(open.cors_origin(browser("POST", "/v1/completions", "127.0.0.1:8080", origin)).empty());
    }
    // The server's own UI (same origin, also through a LAN address) and loopback dev pages may call it.
    for (const auto& [host, origin] : std::vector<std::pair<std::string, std::string>>{
             {"127.0.0.1:8080", "http://127.0.0.1:8080"}, {"192.168.0.5:8080", "http://192.168.0.5:8080"},
             {"127.0.0.1:8080", "http://localhost:5173"}, {"localhost:8080", "https://[::1]:3000"},
             {"[::1]:8080", "http://[::1]:8080"}}) {
        REQUIRE(status_of(open, browser("POST", "/v1/completions", host, origin, std::string(body))) == 200);
        REQUIRE(open.cors_origin(browser("POST", "/v1/completions", host, origin)) == origin);
    }
    REQUIRE(status_of(open, browser("POST", "/v1/completions", "192.168.0.5:8080", "http://192.168.0.6:8080",
                                    std::string(body))) == 403);
    REQUIRE(open.cors_origin(browser("GET", "/health", "localhost", {})).empty());

    // --allow-origin admits a named host and its pages; "*" restores the open behaviour.
    OpenAiApi named(tokenizer, "fixture", 64);
    named.set_allowed_origins({"HTTP://MyPC.lan:8080/"});
    REQUIRE(status_of(named, browser("GET", "/health", "mypc.lan:8080", "http://mypc.lan:8080")) == 200);
    REQUIRE(named.cors_origin(browser("GET", "/health", "mypc.lan:8080", "http://mypc.lan:8080")) ==
            "http://mypc.lan:8080");
    REQUIRE(status_of(named, browser("GET", "/health", "other.lan:8080", {})) == 403);
    REQUIRE(status_of(named, browser("GET", "/health", "127.0.0.1", "https://mypc.lan:8080")) == 403);
    OpenAiApi any(tokenizer, "fixture", 64);
    any.set_allowed_origins({"*"});
    REQUIRE(status_of(any, browser("GET", "/health", "evil.example", "https://evil.example")) == 200);
    REQUIRE(any.cors_origin(browser("GET", "/health", "evil.example", "https://evil.example")) == "*");
    for (const auto* bad : {"evil.example", "ftp://x", "http://", "http://a/b"}) {
        bool threw = false;
        try { OpenAiApi(tokenizer, "fixture", 64).set_allowed_origins({bad}); }
        catch (const std::invalid_argument&) { threw = true; }
        REQUIRE(threw);
    }

    // With an API key the token guards every origin, so CORS stays open.
    OpenAiApi keyed(tokenizer, "fixture", 64, "key");
    auto request = browser("GET", "/health", "evil.example", "https://evil.example");
    REQUIRE(status_of(keyed, request) == 401 && keyed.cors_origin(request) == "*");
    request.authorization = "bearer key";
    REQUIRE(status_of(keyed, request) == 200);
    for (const auto* authorization : {"Bearer ke", "Bearer keyy", "Basic key", "Bearer", "Bearer  key"}) {
        request.authorization = authorization;
        REQUIRE(status_of(keyed, request) == 401);
    }
}

CompletionRequest accepted(std::variant<HttpResponse, CompletionRequest> prepared) {
    if (const auto* response = std::get_if<HttpResponse>(&prepared))
        throw std::runtime_error("request refused: " + std::to_string(response->status) + " " + response->body);
    return std::get<CompletionRequest>(std::move(prepared));
}

void compatibility_tests(const Tokenizer& tokenizer) {
    // The fixture spells chat markers byte by byte, so multi-message prompts need a wider context.
    constexpr std::size_t context = 1024;
    OpenAiApi api(tokenizer, "fixture", context, "key");
    const auto chat = [&](std::string body) {
        return api.prepare({"POST", "/v1/chat/completions", "Bearer key", std::move(body)});
    };
    const auto prompt_of = [&](std::vector<ChatMessage> messages) {
        return tokenizer.encode_prompt(format_chat(tokenizer, messages));
    };
    // Text content parts, null content and the developer role map onto plain chat messages.
    auto parsed = accepted(chat(
        R"({"messages":[{"role":"developer","content":"B"},)"
        R"({"role":"user","content":[{"type":"text","text":"A"},{"type":"input_text","text":"C"}]},)"
        R"({"role":"assistant","content":null},{"role":"user","content":"D"}],)"
        R"("max_completion_tokens":7,"max_tokens":3,"n":1,"tools":[],"response_format":{"type":"text"},)"
        R"("stop":null,"temperature":null,"stream":null,"stream_options":{"include_usage":true}})"));
    REQUIRE(parsed.chat && !parsed.stream && parsed.generation.max_tokens == 7);
    REQUIRE(parsed.generation.stop_strings.empty() && parsed.generation.sampler.temperature == SamplerConfig{}.temperature);
    REQUIRE(parsed.generation.prompt_tokens ==
            prompt_of({{"system", "B"}, {"user", "A\nC"}, {"assistant", ""}, {"user", "D"}}));
    parsed = accepted(chat(R"({"messages":[{"role":"user","content":"A"}],"max_tokens":4})"));
    REQUIRE(parsed.generation.max_tokens == 4);
    // Without a limit a chat reply may use the rest of the context; /v1/completions keeps its short default.
    REQUIRE(accepted(chat(R"({"messages":[{"role":"user","content":"A"}]})")).generation.max_tokens == parsed.generation.context);
    REQUIRE(accepted(chat(R"({"messages":[{"role":"user","content":"A"}],"max_tokens":null})")).generation.max_tokens ==
            parsed.generation.context);
    REQUIRE(accepted(api.prepare({"POST", "/v1/completions", "Bearer key", R"({"prompt":"A"})"})).generation.max_tokens ==
            GenerationRequest{}.max_tokens);
    // max_completion_tokens is checked against the context like max_tokens.
    for (const auto* body : {
             R"({"messages":[{"role":"user","content":"A"}],"max_completion_tokens":1024})",
             R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})",
             R"({"messages":[{"role":"user","content":[{"type":"text"}]}]})",
             R"({"messages":[{"role":"user","content":[3]}]})",
             R"({"messages":[{"role":"user","content":3}]})",
             R"({"messages":[{"role":"tool","content":"A","tool_call_id":"x"}]})",
             R"({"messages":[{"role":"user","content":"A"}],"n":2})",
             R"({"messages":[{"role":"user","content":"A"}],"tools":[{"type":"function"}]})"}) {
        const auto response = std::get<HttpResponse>(chat(body));
        REQUIRE(response.status == 400);
    }
    // Completions take a one-string prompt array.
    HttpRequest completion{"POST", "/v1/completions", "Bearer key", R"({"prompt":["A"]})"};
    REQUIRE(accepted(api.prepare(completion)).generation.prompt_tokens == tokenizer.encode_prompt("A"));
    for (const auto* body : {R"({"prompt":["A","B"]})", R"({"prompt":[]})", R"({"prompt":[1]})"}) {
        completion.body = body;
        REQUIRE(std::get<HttpResponse>(api.prepare(completion)).status == 400);
    }
}

constexpr std::string_view object_format = R"({"type":"json_object"})";
constexpr std::string_view schema_format = R"({"type":"json_schema","json_schema":{"name":"reply_1","strict":true,
    "schema":{"type":"object","properties":{"a":{"const":"<think>"}},"required":["a"],"additionalProperties":false}}})";
constexpr std::string_view chat_path = "/v1/chat/completions";

std::string structured_body(std::string_view format, std::string_view extra = {}) {
    return R"({"messages":[{"role":"user","content":"A"}],"response_format":)" + std::string(format) +
           std::string(extra) + "}";
}

void check_structured_error(std::string_view body, std::string_view param, std::string_view pointer) {
    const auto result = json::parse(body);
    const auto& error = member(result, "error");
    REQUIRE(str(member(error, "type")) == "invalid_request_error");
    REQUIRE(str(member(error, "param")) == param);
    REQUIRE(str(member(error, "message")).find(pointer) != std::string::npos);
}

void structured_api_tests(const Tokenizer& tokenizer) {
    OpenAiApi api(tokenizer, "fixture", 128, "key");
    const auto prepare = [&](std::string_view path, std::string body) {
        return api.prepare({"POST", std::string(path), "Bearer key", std::move(body)});
    };
    const auto request = accepted(prepare(chat_path, structured_body(schema_format, R"(,"max_tokens":1)")));
    const auto text = accepted(prepare(chat_path, structured_body(R"({"type":"text"})", R"(,"max_tokens":1)")));
    REQUIRE(request.generation.prompt_tokens == text.generation.prompt_tokens);
    const std::atomic<bool> live{false};
    MockSession partial({byte_base + '{'});
    const auto reply = api.complete(partial, nullptr, request, live);
    const auto choice = first(member(json::parse(reply.body), "choices"));
    REQUIRE(str(member(choice, "finish_reason")) == "length" && str(member(member(choice, "message"), "content")) == "{");
    MockSession utf8({byte_base + '{', byte_base + '"', byte_base + 0xf0});
    const auto incomplete = accepted(prepare(chat_path, structured_body(object_format, R"(,"max_tokens":3)")));
    const auto broken = first(member(json::parse(api.complete(utf8, nullptr, incomplete, live).body), "choices"));
    REQUIRE(str(member(broken, "finish_reason")) == "length" && str(member(member(broken, "message"), "content")) == "{\"");

    for (const auto& [format, path] : std::vector<std::pair<std::string_view, std::string_view>>{
         {"null", "/response_format"}, {R"({"type":null})", "/response_format/type"},
         {R"({"type":"json_object","json_schema":{}})", "/response_format/json_schema"},
         {R"({"type":"json_object","streict":true})", "/response_format/streict"},
         {R"({"type":"json_schema","json_schema":{"name":"a b","schema":{}}})", "/response_format/json_schema/name"},
         {R"({"type":"json_schema","json_schema":{"name":"a","schema":null}})", "/response_format/json_schema/schema"},
         {R"({"type":"json_schema","json_schema":{"name":"a","schema":{},"strict":null}})", "/response_format/json_schema/strict"},
         {R"({"type":"json_schema","json_schema":{"name":"a","schema":{"properties":{"a/~":{"pattern":"x"}}}}})",
          "/response_format/json_schema/schema/properties/a~1~0/pattern"},
         {R"({"type":"json_schema","json_schema":{"name":"a","schema":{"oneOf":[{"type":"integer"},{"type":"number"}]}}})",
          "/response_format/json_schema/schema/oneOf/1"}}) {
        const auto response = std::get<HttpResponse>(prepare(chat_path, structured_body(format, R"(,"stream":true)")));
        REQUIRE(response.status == 400);
        check_structured_error(response.body, "response_format", path);
    }
    for (const auto& [extra, param, path] : std::vector<std::array<std::string_view, 3>>{
         {R"(,"stop":["","x"])", "stop", "/stop/1"},
         {R"(,"tools":[{"type":"function","function":{"name":"f"}}])", "tools", "/tools"},
         {R"(,"tool_choice":"required")", "tool_choice", "/tool_choice"}}) {
        const auto response = std::get<HttpResponse>(prepare(chat_path, structured_body(object_format, extra)));
        REQUIRE(response.status == 400);
        check_structured_error(response.body, param, path);
    }
    const auto tools_disabled = accepted(prepare(chat_path, structured_body(object_format,
        R"(,"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"none")")));
    REQUIRE(tools_disabled.tools.empty());
    for (const auto path : {"/v1/completions", "/v1/chat/tokenize"})
        for (const auto format : {object_format, schema_format}) {
            const auto response = std::get<HttpResponse>(prepare(path, structured_body(format)));
            REQUIRE(response.status == 400);
            check_structured_error(response.body, "response_format", path);
        }
}

class Client {
public:
#ifdef _WIN32
    using Handle = SOCKET;
    static constexpr Handle invalid_handle = INVALID_SOCKET;
    static int close_handle(Handle h) { return closesocket(h); }
#else
    using Handle = int;
    static constexpr Handle invalid_handle = -1;
    static int close_handle(Handle h) { return ::close(h); }
#endif
    explicit Client(std::uint16_t port) {
        REQUIRE(socket_ != invalid_handle);
        try {
            sockaddr_in address{};
            address.sin_family = AF_INET;
            address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            address.sin_port = htons(port);
            REQUIRE(connect(socket_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
#ifdef _WIN32
            const DWORD timeout = 5000;
            REQUIRE(setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO,
                               reinterpret_cast<const char*>(&timeout), sizeof(timeout)) == 0);
#else
            const timeval timeout{5, 0};
            REQUIRE(setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0);
#endif
        } catch (...) {
            close_handle(socket_);
            throw;
        }
    }
    ~Client() { if (socket_ != invalid_handle) close_handle(socket_); }
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    void write(std::string_view data) const {
        while (!data.empty()) {
#ifdef _WIN32
            const auto count = send(socket_, data.data(), static_cast<int>(data.size()), 0);
#else
            const auto count = ::send(socket_, data.data(), data.size(), MSG_NOSIGNAL);
            if (count < 0 && errno == EINTR) continue;
#endif
            REQUIRE(count > 0);
            data.remove_prefix(static_cast<std::size_t>(count));
        }
    }

    std::string read() const {
        std::string out;
        char buffer[1024];
        for (;;) {
            const auto count = recv(socket_, buffer, sizeof(buffer), 0);
#ifndef _WIN32
            if (count < 0 && errno == EINTR) continue;
#endif
            REQUIRE(count >= 0);
            if (!count) return out;
            out.append(buffer, static_cast<std::size_t>(count));
        }
    }
    Handle socket() const { return socket_; }

    void disconnect() {
        const linger reset{1, 0};
        REQUIRE(setsockopt(socket_, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&reset), sizeof(reset)) == 0);
        REQUIRE(close_handle(std::exchange(socket_, invalid_handle)) == 0);
    }

private:
    Handle socket_ = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
};

std::string http_request(std::string_view method, std::string_view path, std::string_view body = {},
                         std::string_view key = "key") {
    return std::string(method) + " " + std::string(path) + " HTTP/1.1\r\nHost: localhost\r\n"
        "aUtHoRiZaTiOn: Bearer " + std::string(key) + "\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + std::string(body);
}

std::string_view http_body(std::string_view response, unsigned status) {
    REQUIRE(response.starts_with("HTTP/1.1 " + std::to_string(status) + " "));
    const auto delimiter = response.find("\r\n\r\n");
    REQUIRE(delimiter != response.npos);
    return response.substr(delimiter + 4);
}

void check_stream(std::string_view response, bool chat, std::string_view expected, std::string_view finish,
                  unsigned completion_tokens, std::size_t prompt_tokens, std::string_view expected_reasoning = {}) {
    REQUIRE(response.find("Content-Type: text/event-stream") != response.npos);
    auto frame = http_body(response, 200);
    std::string collected, id, reasoning;
    bool saw_role = false, saw_finish = false;
    while (frame != "data: [DONE]\n\n") {
        REQUIRE(frame.starts_with("data: "));
        const auto end = frame.find("\n\n");
        REQUIRE(end != frame.npos && !saw_finish);
        const auto chunk = json::parse(frame.substr(6, end - 6));
        frame.remove_prefix(end + 2);
        if (id.empty()) id = str(member(chunk, "id"));
        REQUIRE(!id.empty() && str(member(chunk, "id")) == id && str(member(chunk, "model")) == "fixture");
        REQUIRE(str(member(chunk, "object")) == (chat ? "chat.completion.chunk" : "text_completion"));
        const auto& choice = first(member(chunk, "choices"));
        REQUIRE(json::serialize(member(choice, "index")) == "0");
        const auto& reason = member(choice, "finish_reason");
        if (const auto* value = reason.get_if<std::string>()) {
            REQUIRE(*value == finish);
            const auto& usage = member(chunk, "usage");
            REQUIRE(json::serialize(member(usage, "completion_tokens")) == std::to_string(completion_tokens));
            REQUIRE(json::serialize(member(usage, "prompt_tokens")) == std::to_string(prompt_tokens));
            REQUIRE(json::serialize(member(usage, "total_tokens")) == std::to_string(prompt_tokens + completion_tokens));
            const auto& timings = member(chunk, "timings");
            REQUIRE(num(member(timings, "prompt_reused_tokens")) == 0);
            REQUIRE(num(member(timings, "prompt_prefilled_tokens")) == double(prompt_tokens));
            saw_finish = true;
        } else if (chat) {
            const auto& delta = member(choice, "delta");
            if (delta.get_if<Value::Object>()->contains("role")) {
                REQUIRE(!saw_role && collected.empty() && str(member(delta, "role")) == "assistant");
                saw_role = true;
            } else if (has(delta, "reasoning_content")) {
                REQUIRE(saw_role && collected.empty());
                reasoning += str(member(delta, "reasoning_content"));
            } else collected += str(member(delta, "content"));
        } else collected += str(member(choice, "text"));
    }
    REQUIRE(collected == expected && reasoning == expected_reasoning && saw_finish && saw_role == chat);
}

void structured_loopback_tests(const Tokenizer& tokenizer) {
    MockSession target({d});
    MockSession active({think_open, a, think_and_key, json_text});
    active.boosted = think_and_invalid;
    Server server({.port = 0, .api_key = "key"}, target, tokenizer, "fixture", 128, &active);
    server.start();
    const auto post = [&](std::string_view path, std::string_view body) {
        Client client(server.port());
        client.write(http_request("POST", path, body));
        return client.read();
    };
    const auto expected = R"({"a":"<think>"})";
    for (const auto format : {object_format, schema_format}) {
        const auto response = post(chat_path, structured_body(format));
        const auto result = json::parse(http_body(response, 200));
        const auto& choice = first(member(result, "choices"));
        REQUIRE(str(member(choice, "finish_reason")) == "stop");
        const auto& message = member(choice, "message");
        REQUIRE(str(member(message, "content")) == expected && str(member(message, "reasoning_content")) == "A");
        REQUIRE(str(member(json::parse(str(member(message, "content"))), "a")) == "<think>");
        const auto tokens = static_cast<std::size_t>(num(member(member(result, "usage"), "prompt_tokens")));
        check_stream(post(chat_path, structured_body(format, R"(,"stream":true)")), true, expected, "stop", 4, tokens, "A");
    }
    const auto error = post(chat_path, structured_body(R"({"type":"json_object","bad":0})", R"(,"stream":true)"));
    REQUIRE(error.find("text/event-stream") == error.npos);
    check_structured_error(http_body(error, 400), "response_format", "/response_format/bad");
    for (const auto route : {"/v1/completions", "/v1/chat/tokenize"})
        check_structured_error(http_body(post(route, structured_body(schema_format)), 400), "response_format", route);
    server.stop();
    REQUIRE(active.prefill_calls == 4 && active.decode_calls == 12 && active.block_calls == 0 && target.prefill_calls == 0);
}

// A server without a key answers its own and loopback pages with an echoed origin and refuses others.
void keyless_server_tests(const Tokenizer& tokenizer) {
    MockSession session({a, eog, -1});
    Server server({.port = 0, .allowed_origins = {"http://mypc.lan:8080"}}, session, tokenizer, "fixture", 64);
    server.start();
    const auto raw = [&](std::string_view request) {
        Client client(server.port());
        client.write(request);
        return client.read();
    };
    const auto get = [&](std::string_view host, std::string_view origin) {
        std::string request = "GET /health HTTP/1.1\r\nHost: " + std::string(host) + "\r\n";
        if (!origin.empty()) request += "Origin: " + std::string(origin) + "\r\n";
        return raw(request + "\r\n");
    };
    auto response = get("127.0.0.1:8080", "http://localhost:5173");
    REQUIRE(!http_body(response, 200).empty());
    REQUIRE(response.find("Access-Control-Allow-Origin: http://localhost:5173\r\nVary: Origin\r\n") != response.npos);
    response = get("127.0.0.1:8080", {});
    REQUIRE(!http_body(response, 200).empty() && response.find("Access-Control-Allow-Origin") == response.npos);
    response = get("mypc.lan:8080", "http://mypc.lan:8080");
    REQUIRE(!http_body(response, 200).empty());
    REQUIRE(response.find("Access-Control-Allow-Origin: http://mypc.lan:8080\r\n") != response.npos);
    for (const auto& [host, origin] : std::vector<std::pair<std::string_view, std::string_view>>{
             {"127.0.0.1:8080", "https://evil.example"}, {"evil.example:8080", "http://evil.example:8080"},
             {"evil.example:8080", ""}}) {
        response = get(host, origin);
        REQUIRE(response.starts_with("HTTP/1.1 403 Forbidden\r\n"));
        REQUIRE(response.find("Access-Control-Allow-Origin") == response.npos);
    }
    response = raw("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: http://evil.example\r\n"
                   "Content-Type: text/plain\r\nContent-Length: 14\r\n\r\n{\"prompt\":\"A\"}");
    REQUIRE(!http_body(response, 403).empty() && session.prefill_calls == 0);
    response = raw("GET /health HTTP/1.1\r\nHost: localhost\r\nHost: evil.example\r\n\r\n");
    REQUIRE(!http_body(response, 400).empty());
    response = raw("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost\r\n"
                   "Content-Length: 14\r\n\r\n{\"prompt\":\"A\"}");
    REQUIRE(str(member(first(member(json::parse(http_body(response, 200)), "choices")), "text")) == "A");
    REQUIRE(response.find("Access-Control-Allow-Origin: http://localhost\r\n") != response.npos);
    server.stop();
}

void loopback_tests(const Tokenizer& tokenizer) {
    MockSession session({han, geul, a, b, c, eog, -1});
    Server server({.port = 0, .api_key = "key"}, session, tokenizer, "fixture", 64, &session);
    server.start();
    const auto port = server.port();
    REQUIRE(port != 0);
    const auto raw = [&](std::string_view request) {
        Client client(port);
        client.write(request);
        return client.read();
    };
    const auto http = [&](std::string_view method, std::string_view path, std::string_view body = {},
                          std::string_view key = "key") { return raw(http_request(method, path, body, key)); };

    auto response = http("GET", "/health");
    auto body = json::parse(http_body(response, 200));
    REQUIRE(str(member(body, "status")) == "ok" && str(member(body, "model")) == "fixture");
    response = http("GET", "/v1/models");
    body = json::parse(http_body(response, 200));
    REQUIRE(str(member(body, "object")) == "list");
    REQUIRE(str(member(first(member(body, "data")), "owned_by")) == "mofu");
    REQUIRE(str(member(first(member(body, "data")), "id")) == "fixture");
    for (const auto* key : {"context_length", "max_model_len"}) REQUIRE(num(member(first(member(body, "data")), key)) == 64);

    response = http("OPTIONS", "/v1/chat/completions", {}, "wrong");
    REQUIRE(http_body(response, 204).empty());
    REQUIRE(response.find("Access-Control-Allow-Origin: *\r\n") != response.npos);
    REQUIRE(response.find("Access-Control-Allow-Headers: Content-Type, Authorization\r\n") != response.npos);
    REQUIRE(response.find("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n") != response.npos);
    REQUIRE(http_body(http("OPTIONS", "*"), 204).empty());

    response = http("POST", "/v1/completions", R"({"prompt":"A"})");
    body = json::parse(http_body(response, 200));
    REQUIRE(str(member(first(member(body, "choices")), "text")) == "한글ABC");
    REQUIRE(str(member(first(member(body, "choices")), "finish_reason")) == "stop");
    REQUIRE(json::serialize(member(member(body, "usage"), "completion_tokens")) == "5");
    REQUIRE(num(member(member(body, "timings"), "predicted_n")) == 5 &&
            num(member(member(body, "timings"), "decode_tok_s")) > 0);
    const auto& timings = member(body, "timings");
    REQUIRE(num(member(timings, "prompt_reused_tokens")) == 0);
    REQUIRE(num(member(timings, "prompt_prefilled_tokens")) == double(tokenizer.encode_prompt("A").size()));
    response = http("POST", "/v1/completions", R"({"prompt":"A", "stream":true, "max_tokens":2})");
    check_stream(response, false, "한글", "length", 2, tokenizer.encode_prompt("A").size());

    constexpr std::string_view path = "/v1/chat/completions";
    response = http("POST", path, R"({"messages":[{"role":"user","content":"한글"}],"stop":"AB"})");
    body = json::parse(http_body(response, 200));
    const auto& message = member(first(member(body, "choices")), "message");
    REQUIRE(str(member(message, "role")) == "assistant" && str(member(message, "content")) == "한글");
    REQUIRE(json::serialize(member(member(body, "usage"), "completion_tokens")) == "4");
    const auto chat_prompt = tokenizer.encode_prompt(format_chat(tokenizer, std::vector<ChatMessage>{{"user", "한글"}}));
    constexpr std::string_view chat_json =
        R"({"messages":[{"role":"user","content":"\uD55C\uAE00"}],"stop":["AB","C"],"stream":true})";
    {
        Client streaming(port);
        const auto request = http_request("POST", path, chat_json);
        const auto split = request.find("\r\n\r\n") + 2;
        streaming.write(std::string_view(request).substr(0, split));
        streaming.write(std::string_view(request).substr(split, 10));
        streaming.write(std::string_view(request).substr(split + 10));
        check_stream(streaming.read(), true, "한글", "stop", 4, chat_prompt.size());
    }

    REQUIRE(!http_body(http("POST", path, "{"), 400).empty());
    REQUIRE(!http_body(http("POST", path, R"({"messages":[{"role":"user","content":"한글"}],"max_tokens":64})"), 400).empty());
    REQUIRE(!http_body(http("GET", "/missing"), 404).empty());
    response = http("GET", "/v1/models", {}, "wrong");
    REQUIRE(response.find("WWW-Authenticate: Bearer\r\n") != response.npos);
    REQUIRE(!http_body(response, 401).empty());
    response = raw("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(http_max_body + 1) + "\r\n\r\n");
    REQUIRE(!http_body(response, 413).empty());
    response = raw("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nContent-Length: 0\r\n\r\n");
    REQUIRE(!http_body(response, 400).empty());

    // The web UI loads without a key; status needs the same bearer token as /v1/*.
    response = raw("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    REQUIRE(response.find("Content-Type: text/html; charset=utf-8\r\n") != response.npos);
    const auto page = http_body(response, 200);
    REQUIRE(page == dashboard_ui_html() && page.find("<html") != page.npos && page.find("mofu") != page.npos);
    REQUIRE(http_body(raw("GET /index.html HTTP/1.1\r\nHost: localhost\r\n\r\n"), 200) == page);
    // A service worker left by another web UI on this address gets a replacement that removes itself.
    for (const auto* worker_request : {"GET /service-worker.js HTTP/1.1\r\nHost: localhost\r\n\r\n",
             "GET /app/any.js HTTP/1.1\r\nHost: localhost\r\nService-Worker: script\r\n\r\n"})
        REQUIRE(http_body(raw(worker_request), 200).find("registration.unregister()") != std::string::npos);
    REQUIRE(!http_body(raw("GET /app/any.js HTTP/1.1\r\nHost: localhost\r\n\r\n"), 401).empty());
    response = raw("GET /sw.js HTTP/1.1\r\nHost: localhost\r\n\r\n");
    REQUIRE(response.find("Content-Type: text/javascript; charset=utf-8\r\n") != response.npos);
    REQUIRE(response.find("Cache-Control: no-cache\r\n") != response.npos);
    const auto worker = http_body(response, 200);
    REQUIRE(worker.find("skipWaiting()") != worker.npos && worker.find("registration.unregister()") != worker.npos);
    response = raw("GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
    REQUIRE(response.find("WWW-Authenticate: Bearer\r\n") != response.npos && !http_body(response, 401).empty());
    REQUIRE(!http_body(http("GET", "/api/status", {}, "wrong"), 401).empty());
    response = http("GET", "/api/status");
    REQUIRE(response.find("Content-Type: application/json; charset=utf-8\r\n") != response.npos);
    const auto status = json::parse(http_body(response, 200));
    check_status_shape(status);
    const auto& metrics = member(status, "metrics");
    // Four generations ran above (completion, completion stream, chat, chat stream); 5+2+4+4 tokens.
    REQUIRE(num(member(metrics, "total_requests")) == 4 && num(member(metrics, "total_generated_tokens")) == 15);
    REQUIRE(num(member(metrics, "total_prompt_tokens")) > 0 && num(member(metrics, "last_tg_tok_s")) > 0);
    REQUIRE(std::holds_alternative<bool>(member(metrics, "busy").data) && !std::get<bool>(member(metrics, "busy").data));
    const auto& history = *member(status, "history").get_if<Value::Array>();
    REQUIRE(history.size() == 4);
    const auto& last = history.back();
    REQUIRE(num(member(last, "tg_tok_s")) > 0 && num(member(last, "generated_tokens")) == 4);
    REQUIRE(str(member(last, "stop_reason")) == "stop" && std::get<bool>(member(last, "stream").data));
    REQUIRE(num(member(first(member(status, "history")), "generated_tokens")) == 5);
    REQUIRE(str(member(member(status, "model"), "name")) == "fixture");
    REQUIRE(std::get<bool>(member(member(status, "model"), "speculative_active").data));

    server.stop();
    REQUIRE(server.port() == 0 && session.prompt == chat_prompt && session.block_calls > 0);
}

void status_server_tests(const Tokenizer& tokenizer) {
    MockSession session({a, b, eog});
    std::atomic<unsigned> queries{0};
    ServerModelInfo info;
    info.version = "1.2.3";
    info.model_name = "fixture"; // An alias.
    info.file_name = "weights.gguf";
    info.family = "fixture-family";
    info.cpu_isa = "AVX-512";
    Server server({.port = 0, .info = info, .hardware_provider = [&] {
        ++queries;
        HardwareProfile h;
        h.total_ram = 32ull << 30;
        h.available_ram = 16ull << 30;
        GpuInfo gpu;
        gpu.hip_ordinal = 0;
        gpu.arch = "gfx1200";
        gpu.vram_total = 16ull << 30;
        gpu.vram_free = 8ull << 30;
        h.gpus.push_back(gpu);
        return h;
    }, .hardware_cache = std::chrono::hours(1)}, session, tokenizer, "fixture", 64);
    server.start();
    const auto get = [&](std::string_view request) {
        Client client(server.port());
        client.write(request);
        return client.read();
    };
    auto status = json::parse(http_body(get(http_request("GET", "/api/status")), 200));
    check_status_shape(status);
    REQUIRE(str(member(status, "version")) == "1.2.3");
    REQUIRE(str(member(member(status, "model"), "family")) == "fixture-family");
    REQUIRE(str(member(member(status, "model"), "name")) == "fixture" && str(member(member(status, "model"), "file")) == "weights.gguf");
    const auto models = json::parse(http_body(get(http_request("GET", "/v1/models")), 200));
    REQUIRE(str(member(first(member(models, "data")), "id")) == "fixture");
    REQUIRE(str(member(member(status, "model"), "cpu_isa")) == "AVX-512");
    REQUIRE(num(member(member(status, "model"), "context")) == 64);
    REQUIRE(!std::get<bool>(member(member(status, "model"), "speculative_active").data));
    REQUIRE(str(member(first(member(member(status, "hardware"), "gpus")), "arch")) == "gfx1200");
    REQUIRE(member(status, "history").get_if<Value::Array>()->empty());
    const auto stream = get(http_request("POST", "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"A"}],"stream":true})"));
    REQUIRE(stream.find("\"timings\":") != stream.npos && stream.ends_with("data: [DONE]\n\n"));
    status = json::parse(http_body(get(http_request("GET", "/api/status")), 200));
    REQUIRE(num(member(member(status, "metrics"), "total_requests")) == 1);
    REQUIRE(num(member(member(status, "metrics"), "total_generated_tokens")) == 2);
    const auto& turn = first(member(status, "history"));
    REQUIRE(num(member(turn, "tg_tok_s")) > 0 && num(member(turn, "prompt_tokens")) > 0);
    REQUIRE(num(member(turn, "prompt_reused_tokens")) == 0);
    REQUIRE(num(member(turn, "prompt_prefilled_tokens")) == num(member(turn, "prompt_tokens")));
    REQUIRE(!std::get<bool>(member(turn, "speculative").data));
    server.stop();
    REQUIRE(queries == 1);
}

void keep_alive_tests(const Tokenizer& tokenizer) {
    REQUIRE(parse_keep_alive("5m") == 300s && parse_keep_alive("1h30m") == 5400s && parse_keep_alive("90") == 90s);
    REQUIRE(parse_keep_alive("0") == 0s && parse_keep_alive("1.5s") == 1500ms && parse_keep_alive("250ms") == 250ms);
    REQUIRE(!parse_keep_alive("-1") && !parse_keep_alive("-5m") && !parse_keep_alive("99999999h"));
    for (const auto* bad : {"", "-", "m", "5x", "5m30", "5 m", "1e3", "never", "nan", "inf"}) {
        bool threw = false;
        try { (void)parse_keep_alive(bad); } catch (const std::invalid_argument&) { threw = true; }
        REQUIRE(threw);
    }

    // Stands in for the other process: a server of its own on this machine.
    struct Fake final : ModelProcess {
        MockSession session{Ids{a, eog}};
        Server server;
        std::atomic<bool>& crashed;
        Fake(const Tokenizer& tokenizer, unsigned number, std::atomic<bool>& crashed)
            : server({.port = 0, .api_key = "key", .info = info(number), .thinking = {}}, session, tokenizer, "fixture", 64), crashed(crashed) {
            server.start();
            port_ = server.port();
        }
        static ServerModelInfo info(unsigned number) {
            ServerModelInfo out;
            out.mode = "load " + std::to_string(number);
            return out;
        }
        std::uint16_t port() const override { return port_; }
        std::uint16_t port_ = 0;
        bool alive() const override { return !crashed; }
    };
    std::atomic<unsigned> loads{0};
    std::atomic<bool> fail{false}, crashed{false}, stop{false};
    std::promise<void> release;
    std::atomic<bool> hold{false};
    Fake* latest = nullptr;
    ModelKeeper keeper([&](const std::atomic<bool>&, std::size_t) -> std::unique_ptr<ModelProcess> {
        if (hold) release.get_future().wait();
        if (fail) throw std::runtime_error("no room");
        crashed = false;
        auto made = std::make_unique<Fake>(tokenizer, ++loads, crashed);
        latest = made.get();
        return made;
    }, 20ms, "key");
    keeper.load(stop);
    REQUIRE(loads == 1 && keeper.model_name() == "fixture" && keeper.context() == 64);
    Server server({.port = 0, .api_key = "key"}, keeper);
    server.start();
    const auto send = [&](std::string_view request) {
        Client client(server.port());
        client.write(request);
        return client.read();
    };
    const auto status = [&] { return json::parse(http_body(send(http_request("GET", "/api/status")), 200)); };
    const auto model = [&](const char* key) { return str(member(member(status(), "model"), key)); };
    const auto complete = [&](std::string_view more) {
        return send(http_request("POST", "/v1/completions", R"({"prompt":"A")" + std::string(more) + "}"));
    };
    const auto until = [&](std::string_view state) {
        const auto end = std::chrono::steady_clock::now() + 5s;
        while (model("state") != state) {
            REQUIRE(std::chrono::steady_clock::now() < end);
            std::this_thread::sleep_for(2ms);
        }
    };
    until("unloaded");
    // No model is needed to answer these, nor to refuse the others.
    REQUIRE(num(member(member(status(), "model"), "keep_alive")) == 0.02 && model("mode") == "load 1");
    REQUIRE(!http_body(send(http_request("GET", "/health")), 200).empty());
    const auto models = json::parse(http_body(send(http_request("GET", "/v1/models")), 200));
    REQUIRE(str(member(first(member(models, "data")), "id")) == "fixture" && num(member(first(member(models, "data")), "context_length")) == 64);
    REQUIRE(!http_body(send(http_request("POST", "/v1/completions", "{}", "wrong")), 401).empty());
    REQUIRE(!http_body(send(http_request("POST", "/v1/nothing", "{}")), 404).empty());
    REQUIRE(!http_body(complete(R"(,"keep_alive":"soon")"), 400).empty() && !http_body(complete(R"(,"keep_alive":[])"), 400).empty());
    REQUIRE(loads == 1);

    // The answer comes from the model's process as it is.
    const auto first_answer = complete(R"(,"keep_alive":-1)");
    REQUIRE(str(member(first(member(json::parse(http_body(first_answer, 200)), "choices")), "text")) == "A" && loads == 2);
    REQUIRE(first_answer.find("Access-Control-Allow-Origin: *\r\n") == first_answer.rfind("Access-Control-Allow-Origin"));
    std::this_thread::sleep_for(80ms); // Four times the server's time.
    REQUIRE(model("state") == "ready" && model("mode") == "load 2");
    REQUIRE(!http_body(send(http_request("POST", "/v1/chat/tokenize", R"({"messages":[{"role":"user","content":"A"}]})")), 200).empty());
    REQUIRE(!http_body(complete(R"(,"n":2,"keep_alive":-1)"), 400).empty()); // Refused over there.
    REQUIRE(!http_body(complete(R"(,"keep_alive":0)"), 200).empty() && loads == 2);
    until("unloaded");

    // A load that fails leaves the server running.
    fail = true;
    REQUIRE(http_body(complete(""), 503).find("no room") != std::string_view::npos);
    REQUIRE(http_body(complete(R"(,"stream":true)"), 503).find("no room") != std::string_view::npos);
    REQUIRE(model("state") == "unloaded");
    fail = false;
    // Others can see that the model is being loaded.
    hold = true;
    std::string streamed;
    std::thread waiting([&] { streamed = complete(R"(,"stream":true,"keep_alive":"1h")"); });
    until("loading");
    REQUIRE(std::get<bool>(member(member(status(), "metrics"), "busy").data));
    release.set_value();
    waiting.join();
    hold = false;
    REQUIRE(streamed.ends_with("data: [DONE]\n\n") && loads == 3);
    // A process that has ended by itself is replaced. The counts add up, as far as they were seen.
    until("ready");
    crashed = true;
    REQUIRE(!http_body(complete(R"(,"keep_alive":"1h")"), 200).empty() && loads == 4);
    const auto now = status();
    REQUIRE(num(member(member(now, "metrics"), "total_requests")) == 4 && num(member(member(now, "metrics"), "total_generated_tokens")) == 4);
    REQUIRE(member(now, "history").get_if<Value::Array>()->size() == 4 && !std::get<bool>(member(member(now, "metrics"), "busy").data));
    // One whose server has gone while it still counts as alive has not seen the request.
    latest->server.stop();
    REQUIRE(!http_body(complete(R"(,"keep_alive":"1h")"), 200).empty() && loads == 5);
    server.stop();
}

void context_change_tests(const Tokenizer& tokenizer) {
    struct Fake final : ModelProcess {
        MockSession session{Ids{a, eog}};
        Server server;
        Fake(const Tokenizer& tokenizer, std::size_t context)
            : server({.port = 0, .info = info(), .thinking = {}}, session, tokenizer, "fixture", context) { server.start(); }
        static ServerModelInfo info() {
            ServerModelInfo out;
            out.contexts = {{1024, 10, 0, false}, {2048, 20, 0.05, true}, {4096, 40, 0.25, false}};
            return out;
        }
        std::uint16_t port() const override { return server.port(); }
        bool alive() const override { return true; }
    };
    std::vector<std::size_t> loads;
    std::size_t room = 4096;
    std::atomic<bool> stop{false};
    ModelKeeper keeper([&](const std::atomic<bool>&, std::size_t context) -> std::unique_ptr<ModelProcess> {
        loads.push_back(context);
        if (context > room) throw std::runtime_error("no room");
        return std::make_unique<Fake>(tokenizer, context ? context : 2048);
    }, {}, {}, false);
    keeper.load(stop);
    Server server({.port = 0}, keeper);
    server.start();
    const auto send = [&](std::string_view request) {
        Client client(server.port());
        client.write(request);
        return client.read();
    };
    const auto change = [&](const char* body) { return send(http_request("POST", "/api/context", body)); };
    const auto listed = [&] {
        const auto models = json::parse(http_body(send(http_request("GET", "/v1/models")), 200));
        return num(member(first(member(models, "data")), "context_length"));
    };
    const auto model = [&] { return member(json::parse(http_body(send(http_request("GET", "/api/status")), 200)), "model"); };
    REQUIRE(listed() == 2048 && loads == std::vector<std::size_t>{0});
    const auto offered = member(model(), "contexts");
    REQUIRE(offered.get_if<Value::Array>()->size() == 3 && num(member(first(offered), "context")) == 1024);
    // Without --keep-alive there is no such thing, whatever a client sends.
    REQUIRE(!has(model(), "keep_alive"));
    REQUIRE(!http_body(send(http_request("POST", "/v1/completions", R"({"prompt":"A","keep_alive":0})")), 200).empty());
    REQUIRE(str(member(model(), "state")) == "ready");

    REQUIRE(num(member(json::parse(http_body(change(R"({"context":4096})"), 200)), "context")) == 4096);
    REQUIRE(listed() == 4096 && num(member(model(), "context")) == 4096 && loads.size() == 2 && loads.back() == 4096);
    REQUIRE(!http_body(change(R"({"context":4096})"), 200).empty() && loads.size() == 2); // It has that already.
    REQUIRE(num(member(member(json::parse(http_body(send(http_request("GET", "/api/status")), 200)), "metrics"), "total_requests")) == 1);
    for (const auto* bad : {"", "[]", "{}", R"({"context":"4096"})", R"({"context":100})", R"({"context":2048.5})", R"({"context":-1})",
                            R"({"context":8192})", R"({"context":1e99})"})
        REQUIRE(!http_body(change(bad), 400).empty());
    REQUIRE(loads.size() == 2);
    // What does not load after all leaves the model as it was.
    room = 1500;
    REQUIRE(http_body(change(R"({"context":2048})"), 503).find("no room") != std::string_view::npos); // Nor does the old one now.
    room = 1024;
    REQUIRE(!http_body(change(R"({"context":1024})"), 200).empty() && listed() == 1024);
    REQUIRE(http_body(change(R"({"context":2048})"), 400).find("no room") != std::string_view::npos);
    REQUIRE(listed() == 1024 && loads.back() == 1024 && str(member(model(), "state")) == "ready");
    REQUIRE(!http_body(send(http_request("POST", "/v1/completions", R"({"prompt":"A"})")), 200).empty());
    server.stop();

    // A server that cannot do it says so.
    MockSession session(Ids{a, eog});
    Server plain({.port = 0}, session, tokenizer, "fixture", 64);
    plain.start();
    Client client(plain.port());
    client.write(http_request("POST", "/api/context", R"({"context":2048})"));
    REQUIRE(!http_body(client.read(), 404).empty());
    plain.stop();
}

void queue_tests(const Tokenizer& tokenizer) {
    MockSession session({a, eog});
    std::promise<void> entered, release;
    auto waiting = entered.get_future();
    auto released = release.get_future();
    session.before_prefill = [&] {
        if (session.prefill_calls != 1) return;
        entered.set_value();
        REQUIRE(released.wait_for(5s) == std::future_status::ready);
    };
    Server server({.port = 0, .max_pending = 1}, session, tokenizer, "fixture", 64);
    server.start();
    Client active(server.port()), next(server.port()), extra(server.port());
    const auto request = http_request("POST", "/v1/completions", R"({"prompt":"A"})");
    active.write(request);
    REQUIRE(waiting.wait_for(3s) == std::future_status::ready);
    next.write(request);
    extra.write(request);
    fd_set readable;
    FD_ZERO(&readable);
    FD_SET(next.socket(), &readable);
    FD_SET(extra.socket(), &readable);
    timeval timeout{3, 0};
#ifdef _WIN32
    const int nfds = 0;
#else
    const int nfds = std::max(next.socket(), extra.socket()) + 1;
#endif
    REQUIRE(select(nfds, &readable, nullptr, nullptr, &timeout) == 1);
    const bool next_rejected = FD_ISSET(next.socket(), &readable) != 0;
    REQUIRE(!http_body((next_rejected ? next : extra).read(), 503).empty());
    release.set_value();
    REQUIRE(!http_body(active.read(), 200).empty());
    REQUIRE(!http_body((next_rejected ? extra : next).read(), 200).empty());
    server.stop();
    REQUIRE(session.prefill_calls == 2);
}

void disconnect_tests(const Tokenizer& tokenizer) {
    MockSession session(Ids(4096, a));
    std::promise<void> entered, release;
    auto waiting = entered.get_future();
    auto released = release.get_future();
    session.before_prefill = [&] {
        if (session.prefill_calls != 1) return;
        entered.set_value();
        REQUIRE(released.wait_for(5s) == std::future_status::ready);
    };
    Server server({.port = 0}, session, tokenizer, "fixture", 4096);
    server.start();
    {
        Client streaming(server.port()), following(server.port());
        streaming.write(http_request("POST", "/v1/completions", R"({"prompt":"A","stream":true,"max_tokens":4000})"));
        REQUIRE(waiting.wait_for(3s) == std::future_status::ready);
        streaming.disconnect();
        following.write(http_request("POST", "/v1/completions", R"({"prompt":"A","max_tokens":1})"));
        release.set_value();
        REQUIRE(!http_body(following.read(), 200).empty());
    }
    server.stop();
    REQUIRE(session.prefill_calls == 2 && session.decode_calls < 3999);
}
} // namespace

int main() try {
    const Fixture fixture;
    const auto tokenizer = fixture.tokenizer();
    json_tests();
    dashboard_tests();
    telemetry_tests();
    generation_tests(tokenizer);
    api_tests(tokenizer);
    reply_header_tests(fixture.tokenizer(false));
    image_generation_tests(tokenizer);
    image_api_tests(tokenizer);
    origin_tests(tokenizer);
    compatibility_tests(tokenizer);
    structured_api_tests(tokenizer);
    keyless_server_tests(tokenizer);
    loopback_tests(tokenizer);
    structured_loopback_tests(tokenizer);
    status_server_tests(tokenizer);
    keep_alive_tests(tokenizer);
    context_change_tests(tokenizer);
    queue_tests(tokenizer);
    disconnect_tests(tokenizer);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
