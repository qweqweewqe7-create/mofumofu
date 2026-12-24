#pragma once

#include <rdna4/generation.hpp>

#include <rdna4/hardware.hpp>

#include <chrono>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <utility>
#include <variant>

namespace rdna4 {
namespace json {
// Keep the original spelling of numbers to round-trip full-width integers and exponents.
struct Number { std::string spelling; };
struct Value {
    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value, std::less<>>;
    using Storage = std::variant<std::nullptr_t, bool, Number, std::string, Array, Object>;
    Storage data = nullptr;

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool value) : data(value) {}
    Value(Number value) : data(std::move(value)) {}
    Value(std::string value) : data(std::move(value)) {}
    Value(std::string_view value) : data(std::string(value)) {}
    Value(const char* value) : Value(std::string_view(value)) {}
    Value(Array value) : data(std::move(value)) {}
    Value(Object value) : data(std::move(value)) {}

    template<class T> const T* get_if() const { return std::get_if<T>(&data); }
};

Value parse(std::string_view text);
std::string serialize(const Value& value);
} // namespace json

inline constexpr std::size_t http_max_body = 4 * 1024 * 1024;
// With image input: base64 pictures travel inside the request.
inline constexpr std::size_t http_max_image_body = 64 * 1024 * 1024;
inline constexpr std::size_t max_prompt_images = 32;

struct HttpRequest {
    std::string method, path, authorization, body;
    // Host and Origin headers as received; absent headers stay empty.
    std::optional<std::string> host, origin;
};
inline constexpr std::string_view json_content_type = "application/json; charset=utf-8";
inline constexpr std::string_view html_content_type = "text/html; charset=utf-8";

struct HttpResponse {
    unsigned status;
    std::string body;
    std::string content_type = std::string(json_content_type);
};
HttpResponse api_error(unsigned status, std::string_view message);

// Static description of the served model and its placement, shown by GET /api/status.
struct ServerModelInfo {
    std::string version, model_name, family;
    std::size_t context = 0, max_batch = 0, vocab_size = 0;
    std::string draft_model; // Basename of the drafter, or a short label for lookup drafting.
    bool speculative_active = false;
    std::string mode = "single-gpu"; // "single-gpu" or "dual-gpu".
    unsigned threads = 0;
    std::string cpu_isa;
    std::vector<int> gpu_ids;
    std::vector<std::string> rationale;
    std::string vision_model; // Basename of the image encoder; empty without image input.
};

// One finished (or cancelled) request as seen by the inference worker.
struct ServerTurn {
    std::uint64_t timestamp_ms = 0; // Unix epoch milliseconds at completion.
    std::size_t prompt_tokens = 0, generated_tokens = 0;
    std::size_t prompt_reused_tokens = 0, prompt_prefilled_tokens = 0;
    double ttft_ms = 0, prompt_ms = 0, decode_ms = 0, pp_tok_s = 0, tg_tok_s = 0;
    bool speculative = false, stream = false, chat = false;
    std::size_t draft_steps = 0, accepted_draft_tokens = 0;
    double acceptance_rate = 0, tokens_per_verify = 0;
    std::size_t image_tokens = 0;
    double image_ms = 0;
    std::string stop_reason;
};

struct ServerGpuStatus {
    int hip_ordinal = -1;
    std::string name, arch;
    bool drives_display = false, wddm_known = false, wddm_nonlocal_known = false;
    Bytes vram_total = 0, vram_free = 0, wddm_budget = 0, wddm_usage = 0;
    Bytes wddm_nonlocal_budget = 0, wddm_nonlocal_usage = 0;
};

struct ServerStatusSnapshot {
    ServerModelInfo model;
    bool hardware_known = false;
    std::vector<ServerGpuStatus> gpus;
    Bytes ram_total = 0, ram_available = 0, commit_available = 0, commit_limit = 0;
    unsigned logical_threads = 0;
    bool busy = false;
    std::size_t pending_requests = 0;
    std::uint64_t total_requests = 0, failed_requests = 0, total_prompt_tokens = 0, total_generated_tokens = 0;
    double uptime_seconds = 0;
    double last_pp_tok_s = 0, last_tg_tok_s = 0, last_ttft_ms = 0;
    double last_acceptance_rate = 0, last_tokens_per_verify = 0;
    std::vector<ServerTurn> history; // Oldest first.
};

// Thread-safe live counters. Hardware is sampled only while idle and at most once per cache interval.
class ServerTelemetry {
public:
    static constexpr std::size_t history_limit = 20;
    explicit ServerTelemetry(ServerModelInfo info = {}, std::function<HardwareProfile()> hardware = {},
                             std::chrono::milliseconds hardware_cache = std::chrono::milliseconds(1000));
    void begin();                   // The worker took a request.
    void finish(const ServerTurn&); // The worker produced a turn (including cancelled turns).
    void fail();                    // The worker gave up on a request without a turn.
    ServerStatusSnapshot snapshot(std::size_t pending_requests = 0) const;
    const ServerModelInfo& info() const { return info_; }
private:
    using Clock = std::chrono::steady_clock;
    ServerModelInfo info_;
    std::function<HardwareProfile()> hardware_;
    std::chrono::milliseconds hardware_cache_;
    Clock::time_point started_ = Clock::now();
    mutable std::mutex mutex_;
    mutable std::optional<HardwareProfile> cached_;
    mutable Clock::time_point cached_at_{};
    bool busy_ = false;
    std::uint64_t total_requests_ = 0, failed_requests_ = 0, prompt_tokens_ = 0, generated_tokens_ = 0;
    std::deque<ServerTurn> history_;
};

std::string status_json(const ServerStatusSnapshot&);
// Builds the per-turn metrics from a generation result.
ServerTurn make_turn(const GenerationResult&, std::size_t prompt_tokens, bool chat, bool stream);

struct CompletionRequest {
    GenerationRequest generation;
    bool chat = false, stream = false;
};

// Lower-cases and validates origins for OpenAiApi::set_allowed_origins; throws std::invalid_argument.
std::vector<std::string> normalize_allowed_origins(std::vector<std::string> origins);

class OpenAiApi {
public:
    OpenAiApi(const Tokenizer& tokenizer, std::string model, std::size_t context, std::string api_key = {});

    // Validate and tokenize before committing a response or placing work on the inference queue.
    // GET / and /index.html serve the embedded web UI without a key so the browser can ask for one.
    std::variant<HttpResponse, CompletionRequest> prepare(const HttpRequest&) const;
    // The optional turn receives timings and token counts for telemetry.
    HttpResponse complete(Session&, SpeculativeSession*, const CompletionRequest&,
                          const std::atomic<bool>& cancel, ServerTurn* turn = nullptr) const;
    // The sink receives complete SSE frames. Returning false cancels generation.
    void stream(Session&, SpeculativeSession*, const CompletionRequest&, std::atomic<bool>& cancel,
                const std::function<bool(std::string_view)>& sink, ServerTurn* turn = nullptr) const;
    bool authorized(const HttpRequest&) const;
    // Without an API key, browsers may only reach the server from loopback pages, the server's own
    // origin, or origins listed here ("*" allows any). Host names other than localhost and IP literals
    // are refused (DNS rebinding) unless an allowed origin names them. With a key every origin may call.
    void set_allowed_origins(std::vector<std::string> origins);
    // Accepts images in chat messages. The encoder must outlive the API; complete() and stream() run it.
    void set_vision(VisionEncoder* encoder);
    std::size_t max_body() const { return vision_ ? http_max_image_body : http_max_body; }
    // Value for Access-Control-Allow-Origin, or empty to send no CORS headers.
    std::string cors_origin(const HttpRequest&) const;
    // Source for GET /api/status. Without one the endpoint reports the model name and context only.
    void set_status_source(std::function<ServerStatusSnapshot()> source) { status_ = std::move(source); }
private:
    const Tokenizer& tokenizer_;
    std::string model_, api_key_;
    std::size_t context_;
    std::vector<std::string> allowed_origins_; // Lower-case.
    std::function<ServerStatusSnapshot()> status_;
    VisionEncoder* vision_ = nullptr;
    std::int32_t image_token_ = -1;
    bool origin_allowed(const HttpRequest&) const;
    bool host_allowed(const HttpRequest&) const;
};

#ifdef _WIN32
struct ServerOptions {
    std::string host = "127.0.0.1";
    std::uint16_t port = 8080;
    std::string api_key;
    std::vector<std::string> allowed_origins; // See OpenAiApi::set_allowed_origins.
    std::size_t max_pending = 16;
    VisionEncoder* vision = nullptr;                // Image input; must outlive the server.
    ServerModelInfo info;                           // Empty name/context fall back to the constructor values.
    std::function<HardwareProfile()> hardware_provider; // Live GPU/RAM telemetry for /api/status.
    std::chrono::milliseconds hardware_cache{1000};
};

class Server {
public:
    // Session and tokenizer must outlive the server. start/stop are called by the owner.
    Server(ServerOptions, Session&, const Tokenizer&, std::string model, std::size_t context,
           SpeculativeSession* spec = nullptr);
    ~Server();
    void start(std::function<void()> initialize_worker = {});
    void stop();
    std::uint16_t port() const;
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
#endif
} // namespace rdna4
