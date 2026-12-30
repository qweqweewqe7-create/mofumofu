#include <rdna4/json_grammar.hpp>
#include <rdna4/generation.hpp>
#include <rdna4/speculative.hpp>
#include <rdna4/tokenizer.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>

using namespace rdna4;
using Id = std::int32_t;
namespace fs = std::filesystem;

#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

namespace {
auto grammar(std::string_view schema) { return compile_json_schema(json::parse(schema), "/schema"); }

bool accepts(const std::shared_ptr<const JsonGrammar>& program, std::string_view text) {
    JsonDecodeState whole(program), split(program);
    const bool valid = whole.advance(text) && whole.can_finish();
    for (const char c : text)
        if (!split.advance(std::string_view(&c, 1))) { CHECK(!valid); return false; }
    CHECK(valid == split.can_finish());
    if (valid) (void)json::parse(text);
    return valid;
}

void error(std::string_view schema, std::string_view pointer) {
    try { (void)grammar(schema); }
    catch (const JsonSchemaError& e) { CHECK(e.pointer() == pointer); return; }
    throw std::runtime_error("accepted unsupported schema");
}

void syntax() {
    const auto object = compile_json_object();
    for (const auto text : {R"({})", R"( { "two":[-0,1.1e+7,{"x":"\uD83C\uDF19"}], "t":true,"f":false,"n":null} )",
                            R"({"é":"한글","escaped":"\"\/\\\b\f\n\r\t","​":{}})", R"({"x":1,"x\u0000":2})",
                            R"({"<think>":"</think>"})"})
        CHECK(accepts(object, text));
    for (const auto text : {"", "[]", "null", "17", "{}[]", "{} x", "{ \"a\":1, }", R"({"a": 01})",
                            R"({"a": trueX})", R"({"a":1,"\u0061":2})", R"({"a":"\uD800x"})",
                            R"({"a":"\uD800\uD800"})", R"({"a":"\uDC00"})", R"({"a":"\x"})",
                            "{\"a\":\"\xed\xa0\x80\"}", "{\"a\":\"\xc0\xaf\"}", "{\"a\":\"\xf4\x90\x80\x80\"}",
                            "{\"a\":\"\x80\"}", "{\"a\":\"\xf0\x9f\"}", "\xef\xbb\xbf{}"})
        CHECK(!accepts(object, text));
    std::string deep = "{\"a\":" + std::string(65, '[') + "0" + std::string(65, ']') + "}";
    CHECK(!accepts(object, deep));
    JsonDecodeState state(object);
    CHECK(state.advance(R"({"a":)"));
    ReplyChunks output;
    CHECK(!state.advance("true}[", &output));
    CHECK(output.content.empty() && !state.can_finish());
    CHECK(state.advance("false}", &output) && state.sealed() && output.content == "false}");

    // Exhaust all short strings in a small alphabet against the complete-value JSON parser.
    const auto enumerate = [&](auto&& self, std::string& text, unsigned depth) -> void {
        bool reference = false;
        try { reference = json::parse(text).get_if<json::Object>() != nullptr; }
        catch (const std::invalid_argument&) {}
        CHECK(accepts(object, text) == reference);
        if (!depth) return;
        for (char c : std::string_view("{}\"0:, ")) {
            text += c;
            self(self, text, depth - 1);
            text.pop_back();
        }
    };
    std::string text;
    enumerate(enumerate, text, 5);
    // Pretty-printed whitespace up to the consecutive limit is allowed; runaway whitespace outside strings is rejected.
    CHECK(accepts(object, "{\n  \"a\": 0\n}"));
    CHECK(accepts(object, std::string(32, ' ') + "{}"));
    CHECK(!accepts(object, std::string(33, ' ') + "{}"));
    CHECK(accepts(grammar(R"({"type":"string"})"), "\"" + std::string(80, ' ') + "\""));
}

void schema() {
    const auto object = grammar(R"({
        "type":"object", "properties":{"name":{"type":["string","null"]},"flags":{"type":"array","items":{"type":"boolean"},"minItems":2,"maxItems":3}},
        "required":["name","flags","count"],"additionalProperties":{"type":"integer"}})");
    CHECK(accepts(object, R"({"flags":[true,false],"count":4,"name":null})"));
    CHECK(accepts(object, R"({"name":"a","flags":[true,true,false],"count":1e9,"other":0})"));
    for (const auto text : {R"({"name":1,"flags":[true,false],"count":1})", R"({"name":null,"flags":[true],"count":1})",
                            R"({"name":null,"flags":[true,false,false,true],"count":1})",
                            R"({"name":null,"flags":[false,null],"count":1})", R"({"name":null,"flags":[true,false],"count":1.1})",
                            R"({"flags":[true,false],"count":1})", R"({"name":null,"flags":[true,false]})"})
        CHECK(!accepts(object, text));

    const auto closed = grammar(R"({"type":"object","properties":{"é":{"const":"🌙"},"optional":{"const":true}},
        "required":["é"],"additionalProperties":false})");
    const auto escaped_moon = R"({"\u00e9":"\ud83c\udf19"})";
    CHECK(accepts(closed, escaped_moon));
    CHECK(!accepts(closed, R"({"é":"🌙","x":true})"));
    JsonDecodeState key(closed);
    CHECK(key.advance(R"({"\u00)"));
    CHECK(!key.advance("F")); // The escaped scalar cannot complete the only remaining allowed name.
    CHECK(key.advance("e9\":\"\\uD83C"));
    CHECK(!key.advance("\\uDE"));
    CHECK(key.advance("\\uDF19\"}") && key.sealed());

    auto bounded = grammar(R"({"type":"array","items":false,"maxItems":0})");
    CHECK(accepts(bounded, "[]") && !accepts(bounded, "[0]"));
    bounded = grammar(R"({"type":["array","null"],"items":false,"minItems":1})");
    CHECK(accepts(bounded, "null") && !accepts(bounded, "["));
    JsonDecodeState impossible_array(bounded);
    CHECK(!impossible_array.advance("["));
    bounded = grammar(R"({"type":"array","minItems":2,"maxItems":2,"items":{"const":0}})");
    JsonDecodeState array(bounded);
    CHECK(array.advance("[0,0 "));
    CHECK(!array.advance(",") && array.advance("]") && array.sealed());
}

void applicators() {
    const auto refs = grammar(R"({"$defs":{"a/b~c":{"type":"array","items":{"type":"integer"}}},
        "$ref":"#/%24defs/a~1b~0c", "minItems":1,"maxItems":2})");
    CHECK(accepts(refs, "[2,3]") && !accepts(refs, "[]") && !accepts(refs, "[2.5]"));
    const auto recursive = grammar(R"({"type":["object","null"],"properties":{"next":{"$ref":"#"}},
        "required":["next"],"additionalProperties":false})");
    CHECK(accepts(recursive, R"({"next":{"next":null}})") && !accepts(recursive, R"({"next":{}})"));
    const auto nullable = grammar(R"({"anyOf":[{"type":"null"},{"type":"integer"}]})");
    CHECK(accepts(nullable, "null") && accepts(nullable, "12") && !accepts(nullable, "\"12\""));

    const auto tagged = grammar(R"({"type":"object","required":["tag"],"oneOf":[
        {"properties":{"tag":{"const":"a"},"v":{"type":"number"}},"required":["tag","v"],"additionalProperties":false},
        {"properties":{"tag":{"enum":["b","c"]},"v":{"type":"string"}},"required":["tag","v"],"additionalProperties":false}]})");
    CHECK(accepts(tagged, R"({"v":"abc","tag":"b"})"));
    CHECK(accepts(tagged, R"({"tag":"a","v":5})"));
    CHECK(!accepts(tagged, R"({"v":true,"tag":"a"})"));
    JsonDecodeState partial(tagged);
    CHECK(partial.advance(R"({"v":5,"tag":")"));
    CHECK(!partial.advance("b") && partial.advance(R"(a"})") && partial.sealed());
    const auto common_tag = grammar(R"({"type":"object","required":["tag"],
        "oneOf":[{"properties":{"tag":{"const":"a"}}},{"properties":{"tag":{"const":"b"}}}]})");
    CHECK(accepts(common_tag, R"({"tag":"a"})") && !accepts(common_tag, "{}"));

    const auto any_of = grammar(R"({"anyOf":[{"type":"array","maxItems":2},{"type":"array","minItems":1}],"type":"array"})");
    CHECK(accepts(any_of, "[]") && accepts(any_of, "[0,1,2]") && !accepts(any_of, "null"));
    const auto composite = grammar(R"({"enum":[{"a":[4,"é",null],"b":true},[false,{"x":0}],null]})");
    CHECK(accepts(composite, R"({"b":true,"a":[4.00,"\u00e9",null]})"));
    CHECK(accepts(composite, R"([false,{"x":-0e99}])"));
    CHECK(!accepts(composite, R"({"b":true,"a":[4,"é"]})"));
    CHECK(!accepts(composite, R"([{"x":0},false])"));
    CHECK(accepts(grammar(R"({"oneOf":[{"type":"string"},{"type":"number"},{"type":"null"}]})"), "null"));

    error(R"({"properties":{"a/b~":{"pattern":"a"}}})", "/schema/properties/a~1b~0/pattern");
    error(R"({"format":"date"})", "/schema/format");
    error(R"({"allOf":[]})", "/schema/allOf");
    error(R"({"not":false})", "/schema/not");
    error(R"({"uniqueItems":true})", "/schema/uniqueItems");
    error(R"({"oneOf":[{"type":"integer"},{"type":"number"}]})", "/schema/oneOf/1");
    error(R"({"oneOf":[{"const":1},{"const":1.0}]})", "/schema/oneOf/1");
    error(R"({"oneOf":[{"properties":{"tag":{"const":"a"}}},{"properties":{"tag":{"const":"b"}}}]})", "/schema/oneOf/1");
    error(R"({"$ref":"#"})", "/schema/$ref");
    error(R"({"$ref":"#/$defs/n","$defs":{"n":{"$ref":"#"}}})", "/schema/$defs/n/$ref");
    error(R"({"$ref":"#/~2"})", "/schema/$ref");
    error(R"({"$ref":"#/%X0"})", "/schema/$ref");
    error(R"({"$ref":"#/const","const":true})", "/schema/$ref");
    error(R"({"$ref":"https://example.invalid/schema"})", "/schema/$ref");
    error(R"({"type":"array","minItems":3,"maxItems":2})", "/schema");
    error(R"({"type":"array","minItems":2.5})", "/schema/minItems");
    error(R"({"required":["x","x"]})", "/schema/required/1");
    error(R"({"type":"object","required":["x"],"additionalProperties":false})", "/schema");
}

void numbers() {
    const auto integer = grammar(R"({"type":"integer"})");
    for (const auto text : {"0", "-0.00e-99999999", "1.0", "10e-1", "12.3e1", "-7e90000000000000000000000000",
                            "1234500e-2", "18446744073709551616"})
        CHECK(accepts(integer, text));
    for (const auto text : {"1.2", "1.1e0", "10e-2", "1e-100000000000000000000000000", "1e+", "01", "+1", "NaN", "1."})
        CHECK(!accepts(integer, text));
    const auto exact = grammar(R"({"enum":[9007199254740993,-12.34,0,3e999999999999999999999]})");
    for (const auto text : {"9007199254740993.00", "0.9007199254740993e16", "-1234e-2", "-0.00E+9",
                            "30e999999999999999999998", "0.3e1000000000000000000000"})
        CHECK(accepts(exact, text));
    for (const auto text : {"9007199254740992", "-12.340000000000001", "3e999999999999999999998"})
        CHECK(!accepts(exact, text));
    JsonDecodeState state(integer);
    CHECK(state.advance("1.2e") && !state.can_finish() && !state.advance("-"));
    CHECK(state.advance("+1") && state.can_finish() && !state.sealed());
    CHECK(state.advance(" ") && state.can_finish() && state.sealed());
    CHECK(accepts(grammar(R"({"type":"number"})"), "0.1e-99999999999999999999999"));
}

constexpr std::array<std::string_view, 17> tokens{
    "<unk>", "<s>", "</s>", "{", "}", "{\"a\":", "<think>", "why", "</think>{\"a\":",
    "</think>oops", "0", "1", "\"", " x", " x", "</think>", "true"};
enum : Id { unk, bos, eos, brace, close, object_key, think, why, think_key, think_bad,
            zero, one, quote, space_x, space_dup, unthink, truth, byte_base };

template<class T> void put(std::ofstream& file, T value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
void put_string(std::ofstream& file, std::string_view value) {
    put<std::uint64_t>(file, value.size());
    file.write(value.data(), static_cast<std::streamsize>(value.size()));
}

struct Fixture {
    fs::path path = fs::current_path() / "json-grammar-test.gguf";
    ~Fixture() { std::error_code ignored; fs::remove(path, ignored); }

    Tokenizer tokenizer() const {
        std::ofstream file(path, std::ios::binary);
        file.write("GGUF", 4);
        put(file, 3u);
        put<std::uint64_t>(file, 0);
        put<std::uint64_t>(file, 6);
        const auto string = [&](std::string_view key, std::string_view value) {
            put_string(file, key); put(file, 8u); put_string(file, value);
        };
        const auto id = [&](std::string_view key, Id value) {
            put_string(file, key); put(file, 4u); put(file, value);
        };
        string("general.architecture", "qwen2");
        string("tokenizer.ggml.model", "llama");
        id("tokenizer.ggml.bos_token_id", bos);
        id("tokenizer.ggml.eos_token_id", eos);
        id("tokenizer.ggml.unknown_token_id", unk);
        put_string(file, "tokenizer.ggml.tokens");
        put(file, 9u); put(file, 8u); put<std::uint64_t>(file, tokens.size() + 256);
        for (const auto piece : tokens) put_string(file, piece);
        constexpr std::string_view hex = "0123456789ABCDEF";
        for (unsigned i = 0; i < 256; ++i) {
            const char piece[] = {'<', '0', 'x', hex[i >> 4], hex[i & 15], '>'};
            put_string(file, {piece, sizeof(piece)});
        }
        file.close();
        CHECK(file.good());
        return Tokenizer::load(path);
    }
};

void framing(const Tokenizer& tokenizer) {
    const auto& index = tokenizer.json_token_index();
    CHECK(&index == &tokenizer.json_token_index() && index.piece(space_x) == " x");
    const auto kinds = index.classify(std::array<Id, 2>{think, unthink}, {});
    const auto object = grammar(R"({"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false})");
    const auto envelope = json_reply_envelope(ReplyStyle::HermesJson, "<|im_start|>assistant\n");
    JsonDecodeState state(object, envelope);
    const auto advance = [&](std::string_view bytes) {
        ReplyChunks output;
        CHECK(state.advance(bytes, &output));
        return output;
    };
    CHECK(advance(" \n<thi").content.empty());
    CHECK(advance("nk>why").reasoning == "why");
    auto ids = index.allowed(state, kinds);
    CHECK(std::binary_search(ids.begin(), ids.end(), think_key));
    CHECK(!std::binary_search(ids.begin(), ids.end(), think_bad));
    CHECK(!std::binary_search(ids.begin(), ids.end(), eos));
    CHECK(advance("then</thi").reasoning == "then");
    auto chunks = advance("nk>{\"a\":");
    CHECK(chunks.reasoning.empty() && chunks.content == "{\"a\":" && state.in_final());
    CHECK(advance("\"").content == "\"");
    ids = index.allowed(state, kinds);
    CHECK(std::binary_search(ids.begin(), ids.end(), space_x) && std::binary_search(ids.begin(), ids.end(), space_dup));
    CHECK(advance("<think>\\uD83C\\uDF19</think>\"}").content == "<think>\\uD83C\\uDF19</think>\"}");
    CHECK(state.can_finish() && state.sealed() && !state.advance("{"));
    CHECK(json_reply_envelope(ReplyStyle::Gemma, "<|turn>model\n<|channel>thought\n<channel|>").reasoning == ReasoningStart::Final);
    CHECK(json_reply_envelope(ReplyStyle::Plain, "<think>").reasoning == ReasoningStart::Open);
    for (const auto style : {ReplyStyle::Gemma, ReplyStyle::Mistral, ReplyStyle::DeepSeek}) {
        const auto other = json_reply_envelope(style, "");
        JsonDecodeState framed(compile_json_object(), other);
        ReplyChunks pieces;
        CHECK(framed.advance(std::string(other.opener) + "why" + std::string(other.closer) + "{}", &pieces));
        CHECK(framed.sealed() && pieces.content == "{}" && pieces.reasoning == "why");
    }
    // Muse says who a message is for: the thought to itself, then the answer to the user.
    CHECK(json_reply_envelope(ReplyStyle::Muse, "<|start|>assistant to=user<|message|>").reasoning == ReasoningStart::Final);
    for (const std::string_view reply : {" to=user<|message|>{}", " to=self<|message|>why<|eom|><|start|>assistant to=user<|message|>{}"}) {
        JsonDecodeState framed(compile_json_object(), json_reply_envelope(ReplyStyle::Muse, "<|start|>assistant"));
        ReplyChunks pieces;
        CHECK(framed.advance(reply, &pieces) && framed.sealed() && pieces.content == "{}");
        CHECK(pieces.reasoning == (reply.starts_with(" to=self") ? "why" : ""));
    }
    CHECK(!JsonDecodeState(compile_json_object(), json_reply_envelope(ReplyStyle::Muse, "<|start|>assistant")).advance(" to=f<|message|>"));
    const auto collision = index.classify(std::array<Id, 2>{eos, think}, std::array<Id, 1>{think});
    CHECK(collision[eos] == JsonTokenIndex::Kind::FramingEnd && collision[think] == JsonTokenIndex::Kind::End);
    ConstrainedDecode shared_eos{index, collision, JsonDecodeState(grammar(R"({"type":"number"})"),
        {ReasoningStart::Open, "", "</s>"})};
    CHECK(shared_eos.allows(eos) && !shared_eos.end(eos));
    shared_eos.advance(eos);
    CHECK(!shared_eos.allows(eos) && shared_eos.end(eos));
    shared_eos.advance(zero);
    CHECK(shared_eos.allows(eos) && shared_eos.end(eos));

    // Compare every trie edge outcome against an independent transactional token probe.
    const auto schema = grammar(R"({"type":"array","items":{"enum":["🌙",true,0]},"maxItems":3})");
    JsonDecodeState prefix(schema);
    for (const auto piece : {"", "[", "true,", "\"", "\xf0", "\x9f", "\x8c", "\x99", "\"", "]"}) {
        CHECK(prefix.advance(piece));
        const auto allowed = index.allowed(prefix, kinds);
        for (Id id = 0; static_cast<std::size_t>(id) < kinds.size(); ++id) {
            auto probe = prefix;
            const bool expected = kinds[id] == JsonTokenIndex::Kind::End ? prefix.can_finish()
                : kinds[id] == JsonTokenIndex::Kind::Text && probe.advance(index.piece(id));
            CHECK(expected == std::binary_search(allowed.begin(), allowed.end(), id));
        }
    }
}

void sampler_and_draft(const Tokenizer& tokenizer) {
    const auto illegal = std::numeric_limits<float>::infinity();
    const std::array<float, 5> logits{illegal, 4, 4, 1, illegal};
    const std::array<Id, 3> allowed{1, 2, 3};
    Sampler greedy;
    CHECK(!Sampler::finite_argmax(logits));
    CHECK(Sampler::finite_argmax(std::span(logits).subspan(1, 3)) == 0);
    CHECK(greedy.sample_allowed(logits, allowed) == 1);
    CHECK(greedy.distribution_allowed(logits, allowed).prob(1) == 1);
    Sampler penalized({.temperature = 0, .repeat_penalty = 2});
    CHECK(penalized.sample_allowed(logits, allowed, std::array<Id, 3>{1, 1, 4}) == 2);
    Sampler filtered({.temperature = 1, .top_k = 2, .top_p = .6f, .min_p = .1f, .repeat_penalty = 2});
    auto dist = filtered.distribution_allowed(logits, allowed, std::array<Id, 1>{1});
    CHECK(dist.items.size() == 1 && dist.prob(2) == 1);
    Sampler exact({.temperature = 1, .top_k = 0, .top_p = 1, .min_p = 0});
    dist = exact.distribution_allowed(logits, allowed);
    CHECK(std::abs(dist.prob(1) - 1 / (2 + std::exp(-3.))) < 1e-12);

    const auto& index = tokenizer.json_token_index();
    const auto kinds = index.classify({}, {});
    const auto program = grammar(R"({"enum":[0,1]})");
    std::vector<float> row(tokenizer.vocab_size(), -100);
    row[zero] = 0; row[one] = 0; row[why] = 80;
    const auto rows = [&](unsigned) -> std::span<const float> { return row; };
    std::vector<Id> window{bos};
    const auto cursor = ConstrainedDecode{index, kinds, JsonDecodeState(program)};
    const auto block = detail::verify_constrained(greedy, window, std::array<Id, 1>{why}, rows, nullptr, cursor);
    CHECK(block.produced == 1 && block.tokens[0] == zero && window == std::vector<Id>{bos});

    // q(0)=.5, q(illegal)=.5, whereas p(0)=p(1)=.5. An illegal proposal leaves a
    // residual concentrated on 1. Sampling the target directly here would bias toward 0.
    const SampleDist q{{{zero, .5}, {why, .5}}};
    for (int i = 0; i < 40; ++i) {
        const auto rejected = detail::verify_constrained(exact, window, std::array<Id, 1>{why}, rows, &q, cursor);
        CHECK(rejected.tokens[0] == one && rejected.produced == 1);
    }
    std::mt19937 proposals(123);
    unsigned zeros = 0;
    for (int i = 0; i < 2048; ++i) {
        window = {bos};
        const Id proposal = proposals() & 1 ? zero : why;
        const auto sampled = detail::verify_constrained(exact, window, std::array<Id, 1>{proposal}, rows, &q, cursor);
        zeros += sampled.tokens[0] == zero;
    }
    CHECK(zeros > 920 && zeros < 1128);

    auto greedy_cursor = ConstrainedDecode{index, kinds, JsonDecodeState(compile_json_object())};
    row[brace] = 100; row[close] = 90;
    unsigned calls = 0;
    const auto finish = detail::verify_constrained(greedy, window, std::array<Id, 3>{brace, close, truth},
        [&](unsigned i) -> std::span<const float> {
            ++calls;
            if (i) row[brace] = -100;
            return row;
        }, nullptr, greedy_cursor);
    CHECK(calls == 2 && finish.produced == 2 && finish.tokens[0] == brace && finish.tokens[1] == close);
    CHECK(!greedy_cursor.state.can_finish());
}

// Asking about likely tokens gives what the list of all legal ones gives, to the bit, or nothing.
void legal_tokens() {
    std::mt19937 random(5);
    std::normal_distribution<float> normal;
    unsigned settled = 0, quick = 0, cases = 0;
    for (const std::size_t vocab : {7u, 90u, 3000u})
        for (const float temperature : {0.f, .3f, 1.f, 1.7f})
            for (const unsigned top_k : {0u, 1u, 40u})
                for (const float top_p : {.5f, .95f, 1.f})
                    for (const float min_p : {0.f, .05f, 1.f})
                        for (const float penalty : {1.f, 1.3f})
                            for (const double share : {1., .97, .3, .01}) {
                                std::vector<float> logits(vocab);
                                const float width = 1.f + float(random() % 5);
                                for (auto& v : logits) v = width * normal(random);
                                if (random() % 3 == 0) for (auto& v : logits) v = std::round(v); // Ties.
                                std::vector<char> legal(vocab);
                                for (auto& l : legal) l = std::uniform_real_distribution<>()(random) < share;
                                legal[random() % vocab] = 1;
                                if (random() % 2) logits[random() % vocab] = 60; // One token far above the others, legal or not.
                                std::vector<Id> allowed, history{Id(random() % vocab), Id(random() % vocab), Id(random() % vocab)};
                                for (std::size_t i = 0; i < vocab; ++i) if (legal[i]) allowed.push_back(Id(i));
                                const SamplerConfig config{.temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p,
                                                           .repeat_penalty = penalty, .seed = random()};
                                Sampler a(config), b(config);
                                unsigned asked = 0;
                                const auto ask = [&](Id id) { ++asked; return bool(legal[std::size_t(id)]); };
                                ++cases;
                                const auto want = a.distribution_allowed(logits, allowed, history);
                                if (const auto got = b.distribution_legal(logits, ask, history)) {
                                    ++settled;
                                    quick += asked < 200;
                                    CHECK(got->max_scaled == want.max_scaled);
                                    const bool whole = temperature > 0 && top_p == 1 && min_p == 0 && allowed.size() <= top_k;
                                    if (whole) // Without a filter the list stays in ID order, with a tail that rounds away here.
                                        for (const auto& c : want.items) CHECK(std::abs(got->prob(c.id) - c.weight) < 1e-12);
                                    else CHECK(got->items.size() == want.items.size());
                                    for (std::size_t i = 0; i < want.items.size() && !whole; ++i)
                                        CHECK(got->items[i].id == want.items[i].id && got->items[i].weight == want.items[i].weight);
                                }
                                // The fallback must find the RNG where it was.
                                const auto picked = b.sample_legal(logits, ask, history);
                                CHECK(a.sample_allowed(logits, allowed, history) == (picked ? *picked : b.sample_allowed(logits, allowed, history)));
                                CHECK(a.sample_allowed(logits, allowed) == b.sample_allowed(logits, allowed));
                            }
    CHECK(settled * 10 > cases * 6 && quick * 10 > settled * 5);
    const std::array<float, 3> broken{1, std::numeric_limits<float>::infinity(), 0};
    CHECK(!Sampler().sample_legal(broken, [](Id id) { return id != 1; }));
}

// A backend that only knows sampled rounds follows the grammar through its sampler.
struct SampledVerifier final : SpeculativeSession {
    std::vector<Id> committed;
    std::size_t vocab;
    explicit SampledVerifier(std::size_t vocab) : vocab(vocab) {}
    void reset() override { committed.clear(); }
    void row(std::span<float> logits, Id id) const {
        std::ranges::fill(logits, -10.0f);
        logits[why] = 30; // Never legal.
        logits[id] = 10;
    }
    void prefill(std::span<const Id> ids, std::span<float> logits) override {
        committed.assign(ids.begin(), ids.end());
        row(logits, object_key);
    }
    void decode(Id, std::span<float>) override { throw std::logic_error("expected a draft"); }
    SpeculativeBlock decode_greedy(Id, unsigned) override { throw std::logic_error("expected a grammar"); }
    bool supports_sampled_decode() const override { return true; }
    SpeculativeBlock decode_sampled(Id pending, unsigned, Sampler& sampler, std::span<const Id> history) override {
        CHECK(sampler.rule());
        const std::array<Id, 2> draft{zero, close};
        std::vector<Id> window(history.begin(), history.end());
        std::vector<float> logits(2 * vocab);
        for (unsigned i = 0; i < 2; ++i) row(std::span(logits).subspan(i * vocab, vocab), draft[i]);
        Id next = -1;
        const auto accepted = detail::accept_sampled(sampler, window, draft, logits, vocab, nullptr, next);
        committed.push_back(pending);
        committed.insert(committed.end(), draft.begin(), draft.begin() + accepted);
        return detail::sampled_block(draft, accepted, next);
    }
};

struct MockVerifier final : SpeculativeSession {
    std::vector<Id> committed;
    std::size_t vocab;
    unsigned passes = 0;
    explicit MockVerifier(std::size_t vocab) : vocab(vocab) {}
    void reset() override { committed.clear(); }
    void prefill(std::span<const Id> ids, std::span<float> logits) override {
        committed.assign(ids.begin(), ids.end());
        std::ranges::fill(logits, -10.0f);
        logits[object_key] = 10;
    }
    void decode(Id, std::span<float>) override { throw std::logic_error("expected constrained verification"); }
    SpeculativeBlock decode_greedy(Id, unsigned) override { throw std::logic_error("expected a grammar"); }
    bool supports_constrained_verify() const override { return true; }
    SpeculativeBlock decode_constrained(Id pending, unsigned max, Sampler& sampler,
                                       std::span<const Id> history, const ConstrainedDecode& cursor) override {
        CHECK(pending == object_key && max >= 3);
        ++passes;
        const std::array<Id, 2> draft{zero, close};
        std::vector<Id> window(history.begin(), history.end());
        std::vector<float> logits(vocab, -10.0f);
        const auto block = detail::verify_constrained(sampler, window, draft, [&](unsigned i) -> std::span<const float> {
            CHECK(i < draft.size()); // No bonus beyond an accepted closing brace.
            std::ranges::fill(logits, -10.0f);
            logits[draft[i]] = 10;
            return logits;
        }, nullptr, cursor);
        committed.push_back(pending);
        committed.insert(committed.end(), block.tokens.begin(), block.tokens.begin() + block.produced - 1);
        return block;
    }
};

void verify_generation(const Tokenizer& tokenizer) {
    MockVerifier session(tokenizer.vocab_size());
    GenerationRequest request;
    request.prompt_tokens = {bos};
    request.max_tokens = 4;
    request.json_grammar = grammar(R"({"type":"object","properties":{"a":{"const":0}},"required":["a"],"additionalProperties":false})");
    const auto result = generate(session, tokenizer, request, {}, nullptr, &session);
    CHECK(result.text == R"({"a":0})" && result.finish_reason == "stop");
    CHECK(result.tokens == std::vector<Id>{object_key, zero, close} && result.decode_count == 2);
    CHECK(session.passes == 1 && session.committed == std::vector<Id>{bos, object_key, zero});
    for (const float temperature : {0.f, 1.f}) {
        SampledVerifier sampled(tokenizer.vocab_size());
        request.sampler.temperature = temperature;
        const auto reply = generate(sampled, tokenizer, request, {}, nullptr, &sampled);
        CHECK(reply.text == R"({"a":0})" && reply.finish_reason == "stop" && reply.accepted_draft_tokens == 1);
        CHECK(sampled.committed == std::vector<Id>{bos, object_key, zero});
    }
}
} // namespace

int main() try {
    syntax();
    schema();
    applicators();
    numbers();
    const Fixture fixture;
    const auto tokenizer = fixture.tokenizer();
    framing(tokenizer);
    sampler_and_draft(tokenizer);
    legal_tokens();
    verify_generation(tokenizer);
} catch (const std::exception& e) {
    std::cerr << "json grammar: " << e.what() << '\n';
    return 1;
}
