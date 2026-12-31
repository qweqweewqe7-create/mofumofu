#include <rdna4/server.hpp>

#include "dashboard_ui.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace rdna4 {
namespace {
using json::Value;
using json::Array;
using json::Object;

const Value* field(const Object& object, std::string_view key) {
    const auto it = object.find(key);
    return it == object.end() ? nullptr : &it->second;
}

// A field that is absent or JSON null; clients often send null for options they do not set.
const Value* option(const Object& object, std::string_view key) {
    const auto* value = field(object, key);
    return value && !value->get_if<std::nullptr_t>() ? value : nullptr;
}

template<class T>
const T& require(const Value* value, std::string_view description) {
    if (value) {
        if (const auto* typed = value->get_if<T>()) return *typed;
    }
    throw std::invalid_argument(std::string(description));
}

template<class T>
void read_number(const Object& object, std::string_view key, T& out) {
    const auto* value = option(object, key);
    if (!value) return;
    const auto message = "invalid " + std::string(key);
    const auto& spelling = require<json::Number>(value, message).spelling;
    const auto [end, error] = std::from_chars(spelling.data(), spelling.data() + spelling.size(), out);
    if (error != std::errc{} || end != spelling.data() + spelling.size())
        throw std::invalid_argument(message);
    if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(out)) throw std::invalid_argument(message);
    }
}

template<class T>
const T& format_field(const Object& object, std::string_view key, std::string_view parent, const char* type) {
    if (const auto* value = field(object, key))
        if (const auto* converted = value->get_if<T>()) return *converted;
    throw JsonSchemaError(json_pointer_child(parent, key), std::string("expected ") + type);
}

std::shared_ptr<const JsonGrammar> response_grammar(const Object& request, std::string_view route) {
    constexpr std::string_view path = "/response_format", schema_path = "/response_format/json_schema";
    if (!field(request, "response_format")) return {};
    const auto& envelope = format_field<Object>(request, "response_format", "", "an object");
    if (envelope.empty()) return {}; // Keep the legacy empty-object default.
    const auto& type = format_field<std::string>(envelope, "type", path, "a string");
    if (type != "text" && type != "json_object" && type != "json_schema")
        throw JsonSchemaError("/response_format/type", "expected text, json_object or json_schema");
    for (const auto& [key, value] : envelope)
        if (key != "type" && !(key == "json_schema" && type == "json_schema"))
            throw JsonSchemaError(json_pointer_child(path, key), "unexpected response_format member");
    if (type == "text") return {};
    if (route != "/v1/chat/completions")
        throw JsonSchemaError(std::string(path), "structured response_format is unsupported on " + std::string(route));
    if (type == "json_object") return compile_json_object();

    const auto& spec = format_field<Object>(envelope, "json_schema", path, "an object");
    const auto& name = format_field<std::string>(spec, "name", schema_path, "a string");
    if (name.empty() || name.size() > 64 || !std::ranges::all_of(name, [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        })) throw JsonSchemaError("/response_format/json_schema/name", "expected 1 to 64 characters from [A-Za-z0-9_-]");
    if (field(spec, "description")) (void)format_field<std::string>(spec, "description", schema_path, "a string");
    if (field(spec, "strict")) (void)format_field<bool>(spec, "strict", schema_path, "a boolean");
    for (const auto& [key, value] : spec)
        if (key != "name" && key != "description" && key != "strict" && key != "schema")
            throw JsonSchemaError(json_pointer_child(schema_path, key), "unexpected json_schema member");
    const auto& schema = format_field<Object>(spec, "schema", schema_path, "a schema object");
    return compile_json_schema(schema, "/response_format/json_schema/schema");
}

std::string lower_ascii(std::string_view text) {
    std::string out(text);
    for (auto& c : out) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return out;
}

// Host part of "host[:port]" (IPv6 keeps its brackets); empty when malformed.
std::string_view authority_host(std::string_view authority) {
    if (authority.starts_with('[')) {
        const auto end = authority.find(']');
        if (end == authority.npos || (end + 1 < authority.size() && authority[end + 1] != ':')) return {};
        return authority.substr(0, end + 1);
    }
    const auto colon = authority.find(':');
    if (colon != authority.npos && authority.find(':', colon + 1) != authority.npos) return {};
    return authority.substr(0, colon);
}

bool ipv4_literal(std::string_view host, bool* loopback = nullptr) {
    unsigned parts = 0, first = 0;
    while (!host.empty()) {
        const auto dot = host.find('.');
        const auto part = host.substr(0, dot);
        unsigned value = 0;
        const auto [end, error] = std::from_chars(part.data(), part.data() + part.size(), value);
        if (part.empty() || part.size() > 3 || error != std::errc{} || end != part.data() + part.size() || value > 255)
            return false;
        if (!parts) first = value;
        ++parts;
        if (dot == host.npos) break;
        host.remove_prefix(dot + 1);
        if (host.empty()) return false;
    }
    if (loopback) *loopback = first == 127;
    return parts == 4;
}

bool ip_literal(std::string_view host) {
    if (ipv4_literal(host)) return true;
    return host.size() > 2 && host.front() == '[' && host.back() == ']' &&
           std::ranges::all_of(host.substr(1, host.size() - 2), [](unsigned char c) {
               return c == ':' || c == '.' || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

bool loopback_host(std::string_view host) {
    bool loopback = false;
    return host == "localhost" || host.ends_with(".localhost") || host == "[::1]" ||
           (ipv4_literal(host, &loopback) && loopback);
}

// Authority of "http(s)://authority" with no path; empty when the origin has another shape.
std::string_view origin_authority(std::string_view origin) {
    for (std::string_view scheme : {"http://", "https://"}) {
        if (!origin.starts_with(scheme)) continue;
        const auto authority = origin.substr(scheme.size());
        if (authority.empty() || authority.find_first_of("/?#@") != authority.npos) return {};
        return authority;
    }
    return {};
}

// Compares in time that depends only on the lengths.
bool same_secret(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

// RFC 4648 with optional padding; line breaks are skipped.
std::vector<std::byte> decode_base64(std::string_view text) {
    std::vector<std::byte> out;
    out.reserve(text.size() / 4 * 3 + 3);
    std::uint32_t bits = 0;
    unsigned held = 0, padding = 0;
    for (const char c : text) {
        unsigned value;
        if (c >= 'A' && c <= 'Z') value = c - 'A';
        else if (c >= 'a' && c <= 'z') value = c - 'a' + 26;
        else if (c >= '0' && c <= '9') value = c - '0' + 52;
        else if (c == '+' || c == '-') value = 62;
        else if (c == '/' || c == '_') value = 63;
        else if (c == '\r' || c == '\n') continue;
        else if (c == '=' && ++padding <= 2) continue;
        else throw std::invalid_argument("image data is not valid base64");
        if (padding) throw std::invalid_argument("image data is not valid base64");
        bits = bits << 6 | value;
        if ((held += 6) >= 8) {
            held -= 8;
            out.push_back(std::byte(bits >> held & 0xFF));
        }
    }
    if (held >= 6) throw std::invalid_argument("image data is not valid base64");
    return out;
}

// The file inside "data:image/...;base64,...". Links are not fetched: the server makes no outgoing requests.
std::vector<std::byte> image_file(std::string_view url) {
    const auto comma = url.find(',');
    if (lower_ascii(url.substr(0, 5)) != "data:" || comma == url.npos ||
        !lower_ascii(url.substr(0, comma)).ends_with(";base64"))
        throw std::invalid_argument("images must be sent as data:image/...;base64 URLs; links are not downloaded");
    return decode_base64(url.substr(comma + 1));
}

// Chat content: a string, null, or an array of parts: {"type":"text","text":...} and, where `image` is set,
// {"type":"image_url","image_url":{"url":...}}. `image` takes the URL and returns the text that stands for the image.
std::string message_content(const Value* value, const std::function<std::string(std::string_view)>& image) {
    if (!value || value->get_if<std::nullptr_t>()) return {};
    if (const auto* text = value->get_if<std::string>()) return *text;
    const auto* parts = value->get_if<Array>();
    if (!parts) throw std::invalid_argument("message content must be a string or an array of parts");
    std::string out;
    bool after_text = false;
    for (const auto& item : *parts) {
        const auto& part = require<Object>(&item, "message content parts must be objects");
        const auto& type = require<std::string>(field(part, "type"), "message content parts need a string type");
        if (type == "image_url" || type == "input_image") {
            if (!image) throw std::invalid_argument("this server reads no images; start it with --mmproj FILE");
            const auto* source = field(part, "image_url");
            if (const auto* object = source ? source->get_if<Object>() : nullptr) source = field(*object, "url");
            out += image(require<std::string>(source, "image parts need an image_url with a url string"));
            after_text = false;
            continue;
        }
        if (type != "text" && type != "input_text")
            throw std::invalid_argument("content part type '" + type + "' is not supported; send text or image_url parts");
        if (after_text) out += '\n';
        after_text = true;
        out += require<std::string>(field(part, "text"), "text content parts need a string text");
    }
    return out;
}

const Object& tool_function(const Value& tool) {
    const auto& spec = require<Object>(&tool, "tools entries must be objects");
    const auto* type = option(spec, "type");
    if (type && require<std::string>(type, "tool type must be a string") != "function")
        throw std::invalid_argument("only tools of type 'function' are supported");
    const auto& function = require<Object>(field(spec, "function"), "tools entries need a function object");
    if (require<std::string>(field(function, "name"), "tool functions need a string name").empty())
        throw std::invalid_argument("tool functions need a name");
    return function;
}

// "none", "auto", "required" or {"type":"function","function":{"name":...}}. Leaves the start of a demanded call.
void choose_tool(CompletionRequest& request, const Value& choice) {
    if (const auto* mode = choice.get_if<std::string>()) {
        if (*mode == "none") request.tools.clear();
        else if (*mode == "required") {
            if (request.tools.empty()) throw std::invalid_argument("tool_choice needs tools");
            request.opening = call_opening(request.style, request.tools.size() == 1
                ? *json::string_member(json::member(&request.tools.front(), "function"), "name") : std::string{});
        } else if (*mode != "auto") throw std::invalid_argument("tool_choice must be none, auto, required or a function");
        return;
    }
    const auto* name = json::string_member(json::member(&choice, "function"), "name");
    if (!name) throw std::invalid_argument("tool_choice must be none, auto, required or a function");
    if (std::ranges::none_of(request.tools, [&](const Value& tool) {
            return *json::string_member(json::member(&tool, "function"), "name") == *name;
        })) throw std::invalid_argument("tool_choice names an unknown function");
    request.opening = call_opening(request.style, *name);
}

std::vector<ToolCall> message_calls(const Value& value) {
    std::vector<ToolCall> out;
    for (const auto& item : require<Array>(&value, "tool_calls must be an array")) {
        const auto& call = require<Object>(&item, "tool_calls entries must be objects");
        const auto& function = require<Object>(field(call, "function"), "tool_calls entries need a function object");
        ToolCall parsed;
        if (const auto* id = option(call, "id")) parsed.id = require<std::string>(id, "tool call ids must be strings");
        parsed.name = require<std::string>(field(function, "name"), "tool calls need a function name");
        if (const auto* arguments = option(function, "arguments")) {
            const auto* text = arguments->get_if<std::string>();
            parsed.arguments = text ? *text : json::serialize(*arguments);
        }
        if (parsed.arguments.find_first_not_of(" \t\r\n") == std::string::npos) parsed.arguments = "{}";
        const auto object = json::parse(parsed.arguments);
        if (!object.get_if<Object>()) throw std::invalid_argument("tool call arguments must hold a JSON object");
        out.push_back(std::move(parsed));
    }
    return out;
}

// Gives every tool message the name of the function it answers and puts the answers in the order of the calls.
void match_answers(std::vector<ChatMessage>& chat, std::vector<std::string>& answered) {
    for (std::size_t i = 0; i < chat.size(); ++i) {
        if (chat[i].role != "tool") continue;
        if (!i || chat[i - 1].calls.empty())
            throw std::invalid_argument("tool messages must follow an assistant message with tool_calls");
        const auto& calls = chat[i - 1].calls;
        std::vector<std::pair<std::size_t, ChatMessage>> answers;
        auto end = i;
        for (; end < chat.size() && chat[end].role == "tool"; ++end) {
            const auto found = std::ranges::find(calls, answered[end], &ToolCall::id);
            const bool known = !answered[end].empty() && found != calls.end();
            const auto at = known ? static_cast<std::size_t>(found - calls.begin()) : end - i;
            if (known || chat[end].name.empty()) chat[end].name = calls[std::min(at, calls.size() - 1)].name;
            answers.emplace_back(at, std::move(chat[end]));
        }
        std::ranges::stable_sort(answers, {}, &std::pair<std::size_t, ChatMessage>::first);
        for (auto& [at, answer] : answers) chat[i++] = std::move(answer);
    }
}

Object call_json(const ToolCall& call) {
    static std::atomic<std::uint64_t> next{0};
    const auto now = static_cast<std::uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
    char id[17];
    const auto end = std::to_chars(id, id + sizeof(id), now * 1024 + next.fetch_add(1, std::memory_order_relaxed) % 1024, 16).ptr;
    return {{"id", "call_" + std::string(id, end)}, {"type", "function"},
            {"function", Object{{"name", call.name}, {"arguments", call.arguments}}}};
}

// How much to think, for a template with levels: reasoning_effort by name and chat_template_kwargs.enable_thinking, which
// says whether at all. As in llama.cpp and vLLM the effort may stand among the kwargs too. `standard` is for requests
// that ask for nothing.
std::string_view requested_level(const Object& request, const ThinkingLevels& levels, std::string_view standard) {
    const auto* extra = option(request, "chat_template_kwargs");
    const auto* kwargs = extra ? &require<Object>(extra, "chat_template_kwargs must be an object") : nullptr;
    const auto* effort = kwargs ? option(*kwargs, "reasoning_effort") : nullptr;
    if (!effort) effort = option(request, "reasoning_effort");
    const auto* wish = effort ? effort->get_if<std::string>() : nullptr;
    const auto* on = kwargs ? option(*kwargs, "enable_thinking") : nullptr;
    const bool thinking = on && require<bool>(on, "enable_thinking must be a boolean");
    if (levels.names.empty()) return {};
    if (on && !thinking) return levels.nearest("off");
    const auto level = wish ? levels.nearest(*wish) : standard;
    return thinking && (level == "off" || level == "none") ? levels.on : level;
}

// Inkling also takes the number that stands in its prompt.
std::optional<double> requested_effort(const Object& request) {
    const auto* value = option(request, "reasoning_effort");
    if (!value || value->get_if<std::string>()) return {};
    double effort = 0;
    read_number(request, "reasoning_effort", effort);
    if (effort < 0 || effort > 0.99) throw std::invalid_argument("reasoning_effort must be in [0.0, 0.99]");
    return effort;
}

std::string_view finish_reason(const GenerationResult& result, bool called) {
    return called && result.finish_reason == "stop" ? "tool_calls" : result.finish_reason;
}

// Every image was written as one pad token: repeats it once per image token and notes where the image starts.
void place_images(GenerationRequest& generation, std::int32_t pad) {
    auto& tokens = generation.prompt_tokens;
    const auto pads = static_cast<std::size_t>(std::ranges::count(tokens, pad));
    if (pads != generation.images.size())
        throw std::invalid_argument("the text contains the model's image placeholder token");
    if (!pads) return;
    std::size_t size = tokens.size() - pads;
    for (const auto& image : generation.images) size += image.image.tokens();
    std::vector<std::int32_t> placed;
    placed.reserve(size);
    auto next = generation.images.begin();
    for (const auto id : tokens) {
        if (id != pad) {
            placed.push_back(id);
            continue;
        }
        next->begin = placed.size();
        placed.insert(placed.end(), next++->image.tokens(), pad);
    }
    tokens = std::move(placed);
}

template<class T> Value integer(T value) { return json::Number{std::to_string(value)}; }

// Finite decimal with up to three fractional digits. Non-finite values become 0 to keep JSON valid.
Value real(double value) {
    if (!std::isfinite(value)) value = 0;
    char buffer[64];
    const auto [end, error] = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::fixed, 3);
    if (error != std::errc{}) return json::Number{"0"};
    std::string text(buffer, end);
    if (text.find('.') != text.npos) {
        while (text.back() == '0') text.pop_back();
        if (text.back() == '.') text.pop_back();
    }
    if (text == "-0") text = "0";
    return json::Number{std::move(text)};
}

double per_second(std::size_t tokens, double ms) { return tokens && ms > 0 ? double(tokens) * 1000.0 / ms : 0; }

std::uint64_t epoch_ms() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

// llama.cpp-style timing block plus speculative counters. Extra top-level members leave the
// OpenAI schema intact for standard clients.
Object timings(const ServerTurn& turn) {
    return {{"prompt_n", integer(turn.prompt_tokens)}, {"prompt_ms", real(turn.prompt_ms)},
            {"prompt_reused_tokens", integer(turn.prompt_reused_tokens)},
            {"prompt_prefilled_tokens", integer(turn.prompt_prefilled_tokens)},
            {"prompt_per_second", real(turn.pp_tok_s)}, {"prompt_tok_s", real(turn.pp_tok_s)},
            {"predicted_n", integer(turn.generated_tokens)}, {"predicted_ms", real(turn.decode_ms)},
            {"predicted_per_second", real(turn.tg_tok_s)}, {"decode_ms", real(turn.decode_ms)},
            {"decode_tok_s", real(turn.tg_tok_s)}, {"ttft_ms", real(turn.ttft_ms)},
            {"speculative", turn.speculative}, {"draft_steps", integer(turn.draft_steps)},
            {"accepted_draft_tokens", integer(turn.accepted_draft_tokens)},
            {"acceptance_rate", real(turn.acceptance_rate)}, {"tokens_per_verify", real(turn.tokens_per_verify)},
            {"image_tokens", integer(turn.image_tokens)}, {"image_ms", real(turn.image_ms)}};
}

Object turn_json(const ServerTurn& turn) {
    auto out = timings(turn);
    out["timestamp_ms"] = integer(turn.timestamp_ms);
    out["prompt_tokens"] = integer(turn.prompt_tokens);
    out["generated_tokens"] = integer(turn.generated_tokens);
    out["pp_tok_s"] = real(turn.pp_tok_s);
    out["tg_tok_s"] = real(turn.tg_tok_s);
    out["stop_reason"] = turn.stop_reason;
    out["stream"] = turn.stream;
    out["chat"] = turn.chat;
    return out;
}

HttpResponse response(unsigned status, Object body) { return {status, json::serialize(std::move(body))}; }

Object usage(std::size_t prompt, std::size_t completion) {
    return {{"prompt_tokens", integer(prompt)}, {"completion_tokens", integer(completion)},
            {"total_tokens", integer(prompt + completion)}};
}

Object completion_base(std::string_view model, bool chat, bool stream) {
    static std::atomic<std::uint64_t> next_id{0};
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(now).count();
    const auto id = std::string(chat ? "chatcmpl-" : "cmpl-") + std::to_string(seconds) + "-" +
                    std::to_string(next_id.fetch_add(1, std::memory_order_relaxed));
    return {{"id", id}, {"model", model}, {"created", integer(seconds)},
            {"object", chat ? (stream ? "chat.completion.chunk" : "chat.completion") : "text_completion"}};
}
} // namespace

ServerTurn make_turn(const GenerationResult& result, std::size_t prompt_tokens, bool chat, bool stream) {
    ServerTurn turn;
    turn.timestamp_ms = epoch_ms();
    turn.prompt_tokens = prompt_tokens;
    turn.prompt_reused_tokens = result.reused_prompt_tokens;
    turn.prompt_prefilled_tokens = result.prefilled_prompt_tokens;
    turn.generated_tokens = result.generated_tokens;
    turn.prompt_ms = result.prompt_ms;
    turn.decode_ms = result.decode_ms;
    turn.ttft_ms = result.generated_tokens ? result.ttft_ms : 0;
    turn.pp_tok_s = per_second(result.prefilled_prompt_tokens, result.prompt_ms);
    // Tokens produced by decode calls over decode time. The prefill-sampled token has no decode cost.
    // Sub-microsecond timings (mock sessions) are clamped instead of reporting infinity.
    turn.tg_tok_s = result.decode_count ? per_second(result.decode_count, std::max(result.decode_ms, 1e-3)) : 0;
    turn.speculative = result.draft_steps > 0;
    turn.draft_steps = result.draft_steps;
    turn.accepted_draft_tokens = result.accepted_draft_tokens;
    turn.acceptance_rate = result.acceptance_rate;
    turn.tokens_per_verify = result.tokens_per_verify;
    turn.image_tokens = result.image_tokens;
    turn.image_ms = result.image_ms;
    turn.stop_reason = result.finish_reason;
    turn.stream = stream;
    turn.chat = chat;
    return turn;
}

ServerTelemetry::ServerTelemetry(ServerModelInfo info, std::function<HardwareProfile()> hardware,
                                 std::chrono::milliseconds hardware_cache)
    : info_(std::move(info)), hardware_(std::move(hardware)), hardware_cache_(hardware_cache) {}

void ServerTelemetry::begin() {
    std::lock_guard lock(mutex_);
    busy_ = true;
}

void ServerTelemetry::finish(const ServerTurn& turn, const ExpertCacheStats& experts) {
    std::lock_guard lock(mutex_);
    busy_ = false;
    if (experts.valid) experts_ = experts;
    ++total_requests_;
    prompt_tokens_ += turn.prompt_tokens;
    generated_tokens_ += turn.generated_tokens;
    history_.push_back(turn);
    while (history_.size() > history_limit) history_.pop_front();
}

void ServerTelemetry::fail() {
    std::lock_guard lock(mutex_);
    busy_ = false;
    ++total_requests_;
    ++failed_requests_;
}

ServerStatusSnapshot ServerTelemetry::snapshot(std::size_t pending_requests) const {
    ServerStatusSnapshot out;
    out.model = info_;
    // Keep the idle check and the provider call under the same lock as begin().
    std::lock_guard lock(mutex_);
    if (hardware_) {
        const auto now = Clock::now();
        if (!busy_ && (!cached_ || now - cached_at_ >= hardware_cache_)) {
            try {
                cached_ = hardware_();
            } catch (const std::exception&) {
                // Keep the previous sample; a failed refresh retries after the cache interval.
            }
            cached_at_ = now;
        }
        if (cached_) {
            const auto& h = *cached_;
            out.hardware_known = true;
            out.ram_total = h.total_ram;
            out.ram_available = h.available_ram;
            out.commit_available = h.available_commit;
            out.commit_limit = h.commit_limit;
            out.logical_threads = h.threads;
            for (const auto& gpu : h.gpus) {
                ServerGpuStatus g;
                g.hip_ordinal = gpu.hip_ordinal;
                g.name = gpu.name;
                g.arch = gpu.arch;
                g.drives_display = gpu.drives_display;
                g.wddm_known = gpu.wddm_known;
                g.wddm_nonlocal_known = gpu.wddm_shared_known;
                g.vram_total = gpu.vram_total;
                g.vram_free = unused_vram(gpu);
                g.wddm_budget = gpu.wddm_budget;
                g.wddm_usage = gpu.wddm_usage;
                g.wddm_nonlocal_budget = gpu.wddm_shared_budget;
                g.wddm_nonlocal_usage = gpu.wddm_shared_usage;
                out.gpus.push_back(std::move(g));
            }
        }
    }
    out.busy = busy_;
    out.pending_requests = pending_requests;
    out.total_requests = total_requests_;
    out.failed_requests = failed_requests_;
    out.total_prompt_tokens = prompt_tokens_;
    out.total_generated_tokens = generated_tokens_;
    out.uptime_seconds = std::chrono::duration<double>(Clock::now() - started_).count();
    out.history.assign(history_.begin(), history_.end());
    out.expert_cache = experts_;
    if (!history_.empty()) {
        const auto& last = history_.back();
        out.last_pp_tok_s = last.pp_tok_s;
        out.last_tg_tok_s = last.tg_tok_s;
        out.last_ttft_ms = last.ttft_ms;
        out.last_acceptance_rate = last.acceptance_rate;
        out.last_tokens_per_verify = last.tokens_per_verify;
    }
    return out;
}

std::string status_json(const ServerStatusSnapshot& s) {
    const auto& m = s.model;
    Array gpu_ids, rationale, gpus, history, thinking;
    for (const auto& level : m.thinking) thinking.push_back(level);
    for (const auto id : m.gpu_ids) gpu_ids.push_back(integer(id));
    for (const auto& line : m.rationale) rationale.push_back(line);
    for (const auto& g : s.gpus) {
        gpus.push_back(Object{{"hip_ordinal", integer(g.hip_ordinal)}, {"name", g.name}, {"arch", g.arch},
            {"drives_display", g.drives_display}, {"wddm_known", g.wddm_known},
            {"wddm_nonlocal_known", g.wddm_nonlocal_known}, {"vram_total", integer(g.vram_total)},
            {"vram_free", integer(g.vram_free)}, {"wddm_budget", integer(g.wddm_budget)},
            {"wddm_usage", integer(g.wddm_usage)}, {"wddm_nonlocal_budget", integer(g.wddm_nonlocal_budget)},
            {"wddm_nonlocal_usage", integer(g.wddm_nonlocal_usage)}});
    }
    for (const auto& turn : s.history) history.push_back(turn_json(turn));
    Array contexts;
    for (const auto& c : m.contexts)
        contexts.push_back(Object{{"context", integer(c.context)}, {"vram", integer(c.vram)}, {"lost", real(c.lost)}, {"default", c.standard}});
    Object model{{"name", m.model_name}, {"file", m.file_name.empty() ? m.model_name : m.file_name}, {"family", m.family}, {"context", integer(m.context)},
        {"max_batch", integer(m.max_batch)}, {"vocab_size", integer(m.vocab_size)},
        {"draft_model", m.draft_model}, {"vision_model", m.vision_model}, {"speculative_active", m.speculative_active}, {"mode", m.mode},
        {"thinking", std::move(thinking)}, {"thinking_default", m.thinking_default}, {"contexts", std::move(contexts)},
        {"threads", integer(m.threads)}, {"cpu_isa", m.cpu_isa}, {"gpu_ids", std::move(gpu_ids)},
        {"rationale", std::move(rationale)}};
    Object hardware{{"known", s.hardware_known}, {"gpus", std::move(gpus)},
        {"host", Object{{"ram_total", integer(s.ram_total)}, {"ram_available", integer(s.ram_available)},
                        {"commit_available", integer(s.commit_available)},
                        {"commit_limit", integer(s.commit_limit)},
                        {"logical_threads", integer(s.logical_threads)}}}};
    Object metrics{{"busy", s.busy}, {"pending_requests", integer(s.pending_requests)},
        {"total_requests", integer(s.total_requests)}, {"failed_requests", integer(s.failed_requests)},
        {"total_prompt_tokens", integer(s.total_prompt_tokens)},
        {"total_generated_tokens", integer(s.total_generated_tokens)},
        {"uptime_seconds", real(s.uptime_seconds)}, {"last_pp_tok_s", real(s.last_pp_tok_s)},
        {"last_tg_tok_s", real(s.last_tg_tok_s)}, {"last_ttft_ms", real(s.last_ttft_ms)},
        {"last_acceptance_rate", real(s.last_acceptance_rate)},
        {"last_tokens_per_verify", real(s.last_tokens_per_verify)}};
    Object status{{"object", "mofu.status"}, {"version", m.version.empty() ? "unknown" : m.version},
        {"model", std::move(model)}, {"hardware", std::move(hardware)}, {"metrics", std::move(metrics)},
        {"history", std::move(history)}};
    if (const auto& e = s.expert_cache; e.valid) {
        const auto routes = e.hits + e.misses;
        status["expert_cache"] = Object{{"hits", integer(e.hits)}, {"misses", integer(e.misses)},
            {"hit_rate", real(routes ? double(e.hits) / double(routes) : 0)}, {"cpu_fallbacks", integer(e.cpu_fallbacks)}};
    }
    return json::serialize(std::move(status));
}

// Another local server that ran on this address may have left a service worker in the browser. That
// worker keeps showing its own cached page instead of ours. Browsers check the worker's script for
// updates on each visit and install this replacement. It unregisters right at installation, because a
// cached page that keeps polling can hold off activation for as long as it is open; from then on a
// refresh shows our page. If activation does happen, the open pages reload by themselves. Site data
// such as saved chats stays.
constexpr std::string_view retire_service_worker_js = R"js(self.addEventListener("install", () => {
  self.skipWaiting();
  self.registration.unregister(); // Not awaited: it completes only after the installation.
});
self.addEventListener("activate", (event) => event.waitUntil((async () => {
  const pages = await self.clients.matchAll({ type: "window" });
  await Promise.allSettled(pages.map((page) => page.navigate(page.url)));
})()));
)js";

HttpResponse api_error(unsigned status, std::string_view message) {
    return response(status, {{"error", Object{{"message", message}, {"type", "invalid_request_error"}}}});
}

OpenAiApi::OpenAiApi(const Tokenizer& tokenizer, std::string model, std::size_t context, std::string api_key)
    : tokenizer_(&tokenizer), model_(std::move(model)), api_key_(std::move(api_key)), context_(context),
      thinking_(thinking_levels(tokenizer.chat_template(), tokenizer.architecture())), thinking_default_(thinking_.standard) {}

OpenAiApi::OpenAiApi(std::string model, std::string api_key) : model_(std::move(model)), api_key_(std::move(api_key)) {}

void OpenAiApi::set_thinking(std::string_view level) {
    if (thinking_.names.empty()) throw std::invalid_argument("this model's chat template has no thinking levels");
    thinking_default_ = thinking_.nearest(level);
}

void OpenAiApi::set_vision(VisionEncoder* encoder) {
    if (encoder) {
        const auto ids = tokenizer_->encode(encoder->config().pad, false);
        if (ids.size() != 1 || !tokenizer_->is_control(ids.front()))
            throw std::invalid_argument("the model's vocabulary has no " + encoder->config().pad +
                                        " token; this mmproj belongs to another model");
        image_token_ = ids.front();
    }
    vision_ = encoder;
}

std::optional<HttpResponse> OpenAiApi::answer(const HttpRequest& request) const {
    if (api_key_.empty()) {
        if (!host_allowed(request))
            return api_error(403, "Host is not localhost or an IP address; set --api-key or --allow-origin");
        if (!origin_allowed(request))
            return api_error(403, "cross-origin request refused; set --api-key or --allow-origin");
    }
    if (request.method == "OPTIONS") return HttpResponse{204, {}};
    // The UI page carries no secrets; it asks for the key and sends it on API calls.
    if (request.method == "GET" && (request.path == "/" || request.path == "/index.html"))
        return HttpResponse{200, dashboard_ui_html(), std::string(html_content_type)};
    if (request.method == "GET" && request.path == "/favicon.ico") return HttpResponse{204, {}};
    // Our UI has no worker, so every script asked for belongs to another one. llama.cpp used /sw.js, then /service-worker.js.
    if (request.method == "GET" &&
        (request.service_worker || request.path == "/sw.js" || request.path == "/service-worker.js"))
        return HttpResponse{200, std::string(retire_service_worker_js), std::string(js_content_type)};
    if (!authorized(request)) return api_error(401, "invalid bearer token");
    if (request.method == "GET" && request.path == "/api/status") {
        if (status_text_) return HttpResponse{200, status_text_()};
        auto snapshot = status_ ? status_() : ServerStatusSnapshot{};
        if (snapshot.model.model_name.empty()) snapshot.model.model_name = model_;
        if (!snapshot.model.context) snapshot.model.context = context_;
        snapshot.model.thinking.assign(thinking_.names.begin(), thinking_.names.end());
        snapshot.model.thinking_default = thinking_default_;
        return HttpResponse{200, status_json(snapshot)};
    }
    if (request.method == "GET" && request.path == "/health")
        return response(200, {{"status", "ok"}, {"model", model_}});
    if (request.method == "GET" && request.path == "/v1/models") {
        Object model{{"id", model_}, {"object", "model"}, {"owned_by", "mofu"}};
        // Not in OpenAI's list. Clients look for one name or the other, and some assume a short context without them.
        if (const auto context = context_now_ ? context_now_() : context_)
            for (const auto* name : {"context_length", "max_model_len"}) model[name] = integer(context);
        return response(200, {{"object", "list"}, {"data", Array{std::move(model)}}});
    }
    if (request.method == "POST" && request.path == "/api/context" && context_now_) return {};
    if (request.method != "POST" ||
        (request.path != "/v1/chat/completions" && request.path != "/v1/completions" && request.path != "/v1/chat/tokenize"))
        return api_error(404, "unknown endpoint");
    return {};
}

std::variant<HttpResponse, CompletionRequest> OpenAiApi::prepare(const HttpRequest& request) const {
    if (request.body.size() > max_body())
        return api_error(413, "request body exceeds " + std::to_string(max_body() >> 20) + " MiB");
    if (auto done = answer(request)) return *std::move(done);

    CompletionRequest completion;
    const bool tokenize = request.path == "/v1/chat/tokenize";
    completion.chat = tokenize || request.path == "/v1/chat/completions";

    try {
        const auto root = json::parse(request.body);
        const auto& object = require<Object>(&root, "request body must be a JSON object");
        auto& generation = completion.generation;
        generation.context = context_;
        if (const auto* stream = option(object, "stream"))
            completion.stream = require<bool>(stream, "stream must be a boolean");
        // max_completion_tokens replaces the deprecated max_tokens in the chat API.
        const char* limit_key = option(object, "max_completion_tokens") ? "max_completion_tokens" : "max_tokens";
        const bool explicit_limit = option(object, limit_key) != nullptr;
        // Without a limit a chat reply may use the rest of the context: a short default would end many replies
        // while the model still thinks.
        if (completion.chat) generation.max_tokens = context_;
        read_number(object, limit_key, generation.max_tokens);
        if (option(object, "n")) {
            unsigned n = 0;
            read_number(object, "n", n);
            if (n != 1) throw std::invalid_argument("n must be 1; one completion is generated per request");
        }
        if (const auto* tools = completion.chat ? option(object, "tools") : nullptr) {
            completion.tools = require<Array>(tools, "tools must be an array");
            for (const auto& tool : completion.tools) (void)tool_function(tool);
        }
        generation.json_grammar = response_grammar(object, request.path);
        read_number(object, "temperature", generation.sampler.temperature);
        read_number(object, "top_p", generation.sampler.top_p);
        read_number(object, "top_k", generation.sampler.top_k);
        read_number(object, "min_p", generation.sampler.min_p);
        read_number(object, "repeat_penalty", generation.sampler.repeat_penalty);
        read_number(object, "seed", generation.sampler.seed);
        if (generation.sampler.temperature < 0) throw std::invalid_argument("temperature must be non-negative");
        (void)Sampler(generation.sampler);
        if (const auto* stop = option(object, "stop")) {
            if (generation.json_grammar) {
                if (const auto* list = stop->get_if<Array>()) {
                    for (std::size_t i = 0; i < list->size(); ++i) {
                        const auto* value = (*list)[i].get_if<std::string>();
                        if (!value || !value->empty())
                            throw JsonSchemaError(json_pointer_child("/stop", std::to_string(i)),
                                                  "structured responses require an empty stop string");
                    }
                } else {
                    const auto* value = stop->get_if<std::string>();
                    if (!value || !value->empty())
                        throw JsonSchemaError("/stop", "structured responses require an empty stop string or list");
                }
            }
            if (const auto* text = stop->get_if<std::string>()) generation.stop_strings.push_back(*text);
            else for (const auto& item : require<Array>(stop, "stop must be a string or array of strings"))
                generation.stop_strings.push_back(require<std::string>(&item, "stop entries must be strings"));
        }

        std::string text;
        std::vector<ChatMessage> chat;
        std::optional<double> effort;
        std::string_view level;
        if (completion.chat) {
            const auto& messages = require<Array>(field(object, "messages"), "messages must be an array");
            if (messages.empty()) throw std::invalid_argument("messages must not be empty");
            chat.reserve(messages.size());
            completion.style = reply_style(*tokenizer_);
            const bool inkling = completion.style == ReplyStyle::Inkling2;
            if (inkling) effort = requested_effort(object);
            if (const auto* choice = option(object, "tool_choice")) {
                if (generation.json_grammar) {
                    const auto* mode = choice->get_if<std::string>();
                    if (!mode || (*mode != "none" && (*mode != "auto" || !completion.tools.empty())))
                        throw JsonSchemaError("/tool_choice", "structured responses cannot select a tool");
                }
                choose_tool(completion, *choice);
            }
            if (generation.json_grammar && !completion.tools.empty())
                throw JsonSchemaError("/tools", "structured responses require tool_choice 'none' when tools are supplied");
            std::vector<std::string> answered; // The call id of each tool message.
            std::function<std::string(std::string_view)> image;
            if (vision_) image = [&](std::string_view url) {
                if (generation.images.size() == max_prompt_images)
                    throw std::invalid_argument("a request holds at most " + std::to_string(max_prompt_images) + " images");
                const auto& c = vision_->config();
                // Half the context stays free for text and the answer.
                const auto limit = std::min<std::size_t>(vision_->max_tokens(), std::max<std::size_t>(context_ / 2, 1));
                generation.images.push_back({0, prepare_image(c, image_file(url), std::uint32_t(limit))});
                return c.begin + c.pad + c.end;
            };
            for (const auto& item : messages) {
                const auto& message = require<Object>(&item, "messages entries must be objects");
                auto role = require<std::string>(field(message, "role"), "message role must be a string");
                // OpenAI's newer "developer" role carries system instructions.
                if (role == "developer") role = "system";
                auto& turn = chat.emplace_back();
                turn.role = std::move(role);
                turn.content = message_content(field(message, "content"), image);
                answered.emplace_back();
                if (const auto* reasoning = turn.role == "assistant" ? option(message, "reasoning_content") : nullptr)
                    turn.reasoning = require<std::string>(reasoning, "reasoning_content must be a string");
                if (turn.role == "tool") {
                    if (const auto* name = option(message, "name")) turn.name = require<std::string>(name, "tool names must be strings");
                    if (const auto* id = option(message, "tool_call_id"))
                        answered.back() = require<std::string>(id, "tool_call_id must be a string");
                } else if (const auto* calls = turn.role == "assistant" ? option(message, "tool_calls") : nullptr) {
                    turn.calls = message_calls(*calls);
                }
            }
            match_answers(chat, answered);
            level = requested_level(object, thinking_, thinking_default_);
            if (effort && *effort == 0) level = "none";
            // A demanded call cannot start inside a thought.
            if (!completion.opening.empty() && !level.empty() && thinking_.names.front() == "off") level = "off";
            completion.headers = completion.style == ReplyStyle::Muse && !level.empty() && level != "off";
            std::size_t assistant_begin = std::string::npos;
            text = format_chat(*tokenizer_, chat, true, completion.tools, &assistant_begin, effort, level);
            const auto envelope = json_reply_envelope(completion.style, assistant_begin == std::string::npos
                ? std::string_view{} : std::string_view(text).substr(assistant_begin));
            if (envelope.reasoning == ReasoningStart::Open) completion.thought = envelope.opener;
            text += completion.opening;
            const auto ids = [&](const std::vector<std::string_view>& markers, std::vector<std::int32_t>& out) {
                for (const auto marker : markers)
                    if (const auto id = tokenizer_->encode(marker, false); id.size() == 1) out.push_back(id.front());
            };
            ids(ReplyParser::visible(completion.style, !completion.tools.empty(), completion.headers), generation.visible_tokens);
            ids(ReplyParser::stop(completion.style, !completion.tools.empty()), generation.stop_tokens);
            if (generation.json_grammar) {
                generation.json_reply = envelope;
                if (generation.json_reply.reasoning != ReasoningStart::Final)
                    ids({generation.json_reply.opener, generation.json_reply.closer}, generation.visible_tokens);
                if (!generation.json_reply.end.empty()) ids({generation.json_reply.end}, generation.json_closing_tokens);
            }
        } else {
            const auto* prompt = field(object, "prompt");
            // OpenAI also accepts a batch of prompts; one completion per request means a batch of one.
            if (const auto* batch = prompt ? prompt->get_if<Array>() : nullptr) {
                if (batch->size() != 1) throw std::invalid_argument("prompt arrays must hold exactly one string");
                prompt = &batch->front();
            }
            text = require<std::string>(prompt, "prompt must be a string");
        }
        generation.prompt_tokens = tokenizer_->encode_prompt(text);
        if (completion.chat) generation.reply_header = reply_header_tokens(*tokenizer_, chat, text, generation.prompt_tokens, completion.tools,
                                                                              effort, level);
        if (vision_) place_images(generation, image_token_);
        const auto prompt = generation.prompt_tokens.size();
        if (tokenize) return response(200, {{"prompt_tokens", integer(prompt)}});
        if (!prompt || prompt > context_ || (prompt == context_ && generation.max_tokens) ||
            (explicit_limit && generation.max_tokens > context_ - prompt))
            throw std::invalid_argument("prompt and max_tokens must fit within the session context");
        return completion;
    } catch (const JsonSchemaError& e) {
        const std::string_view pointer = e.pointer();
        const auto param = pointer.substr(1, pointer.find('/', 1) - 1);
        return response(400, {{"error", Object{{"message", e.what()}, {"type", "invalid_request_error"}, {"param", param}}}});
    } catch (const std::invalid_argument& e) {
        return api_error(400, e.what());
    }
}

bool OpenAiApi::authorized(const HttpRequest& request) const {
    if (api_key_.empty()) return true;
    const std::string_view authorization(request.authorization);
    // The auth scheme is case-insensitive (RFC 9110).
    return authorization.size() > 7 && lower_ascii(authorization.substr(0, 7)) == "bearer " &&
           same_secret(authorization.substr(7), api_key_);
}

void OpenAiApi::set_allowed_origins(std::vector<std::string> origins) {
    allowed_origins_ = normalize_allowed_origins(std::move(origins));
}

std::vector<std::string> normalize_allowed_origins(std::vector<std::string> origins) {
    for (auto& origin : origins) {
        origin = lower_ascii(origin);
        while (origin.ends_with('/')) origin.pop_back();
        if (origin != "*" && origin != "null" && authority_host(origin_authority(origin)).empty())
            throw std::invalid_argument("allowed origin must be *, null or http(s)://host[:port]: " + origin);
    }
    return origins;
}

bool OpenAiApi::host_allowed(const HttpRequest& request) const {
    if (!request.host) return true; // Non-browser clients; browsers always send Host.
    const auto host = lower_ascii(authority_host(*request.host));
    if (host.empty()) return false;
    if (loopback_host(host) || ip_literal(host)) return true;
    // This machine as containers on it see it. Public DNS has no .internal names that could be rebound.
    if (host == "host.docker.internal" || host == "host.containers.internal") return true;
    return std::ranges::any_of(allowed_origins_, [&](const std::string& origin) {
        return origin == "*" || authority_host(origin_authority(origin)) == host;
    });
}

bool OpenAiApi::origin_allowed(const HttpRequest& request) const {
    if (!request.origin) return true; // Same-origin navigations and non-browser clients.
    const auto origin = lower_ascii(*request.origin);
    if (std::ranges::any_of(allowed_origins_, [&](const std::string& o) { return o == "*" || o == origin; }))
        return true;
    const auto authority = origin_authority(origin);
    if (authority.empty()) return false; // "null" (file://, sandboxed frames) and other schemes.
    if (loopback_host(authority_host(authority))) return true;
    // The page this server served itself, reached through an address that passed host_allowed.
    return request.host && lower_ascii(*request.host) == authority;
}

std::string OpenAiApi::cors_origin(const HttpRequest& request) const {
    if (!api_key_.empty()) return "*";
    if (std::ranges::find(allowed_origins_, "*") != allowed_origins_.end()) return "*";
    if (!request.origin || !host_allowed(request) || !origin_allowed(request)) return {};
    return *request.origin;
}

HttpResponse OpenAiApi::complete(Session& session, SpeculativeSession* spec, const CompletionRequest& request,
                               const std::atomic<bool>& cancel, ServerTurn* turn) const {
    const auto result = generate(session, *tokenizer_, request.generation, {}, &cancel, spec, vision_);
    const auto metrics = make_turn(result, request.generation.prompt_tokens.size(), request.chat, false);
    if (turn) *turn = metrics;
    auto body = completion_base(model_, request.chat, false);
    Object choice{{"index", integer(0)}, {"finish_reason", result.finish_reason}};
    if (request.generation.json_grammar) {
        Object message{{"role", "assistant"}, {"content", result.text}};
        if (!result.reasoning.empty()) message["reasoning_content"] = result.reasoning;
        choice["message"] = std::move(message);
    } else if (request.chat) {
        std::string text, reasoning;
        Array calls;
        ReplyParser reply(request.style, request.tools,
                          {[&](std::string_view piece) { text += piece; }, [&](std::string_view piece) { reasoning += piece; },
                           [&](const ToolCall& call) { calls.push_back(call_json(call)); }}, request.headers);
        reply.push(request.thought);
        reply.push(request.opening);
        reply.push(result.text);
        reply.finish();
        Object message{{"role", "assistant"}, {"content", calls.empty() || !text.empty() ? Value(std::move(text)) : Value()}};
        if (!reasoning.empty()) message["reasoning_content"] = std::move(reasoning);
        choice["finish_reason"] = finish_reason(result, !calls.empty());
        if (!calls.empty()) message["tool_calls"] = std::move(calls);
        choice["message"] = std::move(message);
    } else {
        choice["text"] = result.text;
        choice["logprobs"] = nullptr;
    }
    body["choices"] = Array{std::move(choice)};
    body["usage"] = usage(request.generation.prompt_tokens.size(), result.generated_tokens);
    body["timings"] = timings(metrics);
    return response(200, std::move(body));
}

void OpenAiApi::stream(Session& session, SpeculativeSession* spec, const CompletionRequest& request,
                       std::atomic<bool>& cancel, const std::function<bool(std::string_view)>& sink,
                       ServerTurn* turn) const {
    auto body = completion_base(model_, request.chat, true);
    const auto send = [&](std::string_view frame) {
        if (cancel.load(std::memory_order_relaxed)) return false;
        if (sink(frame)) return true;
        cancel.store(true, std::memory_order_relaxed);
        return false;
    };
    const auto chunk = [&](Object choice) {
        choice["index"] = integer(0);
        body["choices"] = Array{std::move(choice)};
        return send("data: " + json::serialize(body) + "\n\n");
    };

    // With the first text, not before the prompt is read: clients take the first event for the end of the prefill.
    bool begun = !request.chat;
    const auto begin = [&] {
        if (!std::exchange(begun, true)) chunk({{"delta", Object{{"role", "assistant"}}}, {"finish_reason", nullptr}});
    };
    const auto delta = [&](Object part) {
        begin();
        chunk({{"delta", std::move(part)}, {"finish_reason", nullptr}});
    };
    std::size_t calls = 0;
    ReplyParser reply(request.style, request.tools,
                      {[&](std::string_view piece) { delta({{"content", piece}}); },
                       [&](std::string_view piece) { delta({{"reasoning_content", piece}}); },
                       [&](const ToolCall& call) {
                           auto item = call_json(call);
                           item["index"] = integer(calls++);
                           delta({{"tool_calls", Array{std::move(item)}}});
                       }}, request.headers);
    const bool structured = bool(request.generation.json_grammar);
    if (request.chat && !structured) {
        reply.push(request.thought);
        reply.push(request.opening);
    }
    TokenCallback content;
    if (structured) content = [&](std::string_view piece) { delta({{"content", piece}}); };
    else content = [&](std::string_view piece) {
        if (request.chat) reply.push(piece);
        else chunk({{"text", piece}, {"logprobs", nullptr}, {"finish_reason", nullptr}});
    };
    const auto result = generate(session, *tokenizer_, request.generation, std::move(content), &cancel, spec, vision_,
                                 [&](std::string_view piece) { delta({{"reasoning_content", piece}}); });
    const auto metrics = make_turn(result, request.generation.prompt_tokens.size(), request.chat, true);
    if (turn) *turn = metrics;
    if (cancel.load(std::memory_order_relaxed)) return;
    if (request.chat && !structured) reply.finish();
    begin();
    body["usage"] = usage(request.generation.prompt_tokens.size(), result.generated_tokens);
    body["timings"] = timings(metrics);
    Object final{{"finish_reason", finish_reason(result, calls > 0)}};
    if (request.chat) final["delta"] = Object{};
    else {
        final["text"] = "";
        final["logprobs"] = nullptr;
    }
    if (chunk(std::move(final))) send("data: [DONE]\n\n");
}
} // namespace rdna4
