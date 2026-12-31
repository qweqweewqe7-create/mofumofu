#pragma once

#include <rdna4/generation.hpp>
#include <rdna4/model_process.hpp>

#include <rdna4/hardware.hpp>
#include <rdna4/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>
#include <variant>

namespace rdna4 {
// A prompt of a million tokens has 4 to 6 MB of text, more with JSON escapes.
inline constexpr std::size_t http_max_body = 16 * 1024 * 1024;
// With image input: base64 pictures travel inside the request.
inline constexpr std::size_t http_max_image_body = 64 * 1024 * 1024;
inline constexpr std::size_t max_prompt_images = 32;

struct HttpRequest {
    std::string method, path, authorization, body;
    // Host and Origin headers as received; absent headers stay empty.
    std::optional<std::string> host, origin;
    bool service_worker = false; // Service-Worker: script, which browsers send when they fetch or update a worker.
};
inline constexpr std::string_view json_content_type = "application/json; charset=utf-8";
inline constexpr std::string_view html_content_type = "text/html; charset=utf-8";
inline constexpr std::string_view js_content_type = "text/javascript; charset=utf-8";

struct HttpResponse {
    unsigned status;
    std::string body;
    std::string content_type = std::string(json_content_type);
};
HttpResponse api_error(unsigned status, std::string_view message);

// Static description of the served model and its placement, shown by GET /api/status.
// A context length that fits on this PC. See ContextChoice.
struct ContextOption {
    std::size_t context = 0;
    std::uint64_t vram = 0;
    double lost = 0;
    bool standard = false;
};

struct ServerModelInfo {
    std::string version, model_name, family;
    std::string file_name; // Basename of the model file; empty if model_name is that already.
    std::size_t context = 0, max_batch = 0, vocab_size = 0;
    std::string draft_model; // Basename of the drafter, or a short label for lookup drafting.
    bool speculative_active = false;
    std::string mode = "single-gpu"; // "single-gpu" or "dual-gpu".
    unsigned threads = 0;
    std::string cpu_isa;
    std::vector<int> gpu_ids;
    std::vector<std::string> rationale;
    std::string vision_model; // Basename of the image encoder; empty without image input.
    std::vector<std::string> thinking; // Levels of the chat template; see ThinkingLevels.
    std::string thinking_default;
    std::vector<ContextOption> contexts; // Shortest first; empty if not known.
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
    ExpertCacheStats expert_cache;   // As of the last turn. Shown only if valid.
};

// Thread-safe live counters. Hardware is sampled only while idle and at most once per cache interval.
class ServerTelemetry {
public:
    static constexpr std::size_t history_limit = 20;
    explicit ServerTelemetry(ServerModelInfo info = {}, std::function<HardwareProfile()> hardware = {},
                             std::chrono::milliseconds hardware_cache = std::chrono::milliseconds(1000));
    void begin();                   // The worker took a request.
    // The worker produced a turn (including cancelled turns). The session's expert counters come with it, read on that thread.
    void finish(const ServerTurn&, const ExpertCacheStats& experts = {});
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
    ExpertCacheStats experts_;
};

std::string status_json(const ServerStatusSnapshot&);
// Builds the per-turn metrics from a generation result.
ServerTurn make_turn(const GenerationResult&, std::size_t prompt_tokens, bool chat, bool stream);

struct CompletionRequest {
    GenerationRequest generation;
    bool chat = false, stream = false;
    ReplyStyle style = ReplyStyle::Plain;
    std::vector<json::Value> tools;
    std::string opening; // The start of a demanded call; it ends the prompt.
    std::string thought; // The marker of a thought that the prompt opened: the reply begins inside.
    bool headers = false; // See ReplyParser.
};

// Lower-cases and validates origins for OpenAiApi::set_allowed_origins; throws std::invalid_argument.
std::vector<std::string> normalize_allowed_origins(std::vector<std::string> origins);

class OpenAiApi {
public:
    OpenAiApi(const Tokenizer& tokenizer, std::string model, std::size_t context, std::string api_key = {});
    // For a server whose model lives in another process: only answer() may be called.
    explicit OpenAiApi(std::string model, std::string api_key = {});

    // What needs no model: the access checks, the pages and the lists. Empty: a request for the model.
    std::optional<HttpResponse> answer(const HttpRequest&) const;

    // Validate and tokenize before committing a response or placing work on the inference queue.
    // GET / and /index.html serve the embedded web UI without a key so the browser can ask for one.
    // GET for a service worker script, at any path, retires the worker another local web UI left on this address.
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
    // The level for requests that ask for none, in the words of ThinkingLevels::nearest. Without this call the template's.
    void set_thinking(std::string_view level);
    // For a server that can load its model again with another context (POST /api/context). Tells the present one.
    void set_context_source(std::function<std::size_t()> source) { context_now_ = std::move(source); }
    // Accepts images in chat messages. The encoder must outlive the API; complete() and stream() run it.
    void set_vision(VisionEncoder* encoder);
    std::size_t max_body() const { return vision_ ? http_max_image_body : http_max_body; }
    // Value for Access-Control-Allow-Origin, or empty to send no CORS headers.
    std::string cors_origin(const HttpRequest&) const;
    // Source for GET /api/status. Without one the endpoint reports the model name and context only.
    void set_status_source(std::function<ServerStatusSnapshot()> source) { status_ = std::move(source); }
    // The same as finished JSON; comes first.
    void set_status_text(std::function<std::string()> source) { status_text_ = std::move(source); }
private:
    const Tokenizer* tokenizer_ = nullptr;
    std::string model_, api_key_;
    std::size_t context_ = 0;
    ThinkingLevels thinking_;
    std::string_view thinking_default_;
    std::vector<std::string> allowed_origins_; // Lower-case.
    std::function<ServerStatusSnapshot()> status_;
    std::function<std::string()> status_text_;
    std::function<std::size_t()> context_now_;
    VisionEncoder* vision_ = nullptr;
    std::int32_t image_token_ = -1;
    bool origin_allowed(const HttpRequest&) const;
    bool host_allowed(const HttpRequest&) const;
};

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
    std::string thinking;                           // OpenAiApi::set_thinking; empty: the template's default.
    bool images = false;                            // With a ModelKeeper: its model reads images.
};

// How long the model stays loaded after a request. Empty: until the server stops.
using KeepAlive = std::optional<std::chrono::milliseconds>;
// "5m", "1h30m", "90s", "300" (seconds), "0" (unload right away); a negative time: empty. Throws std::invalid_argument.
KeepAlive parse_keep_alive(std::string_view text);

// Stands in for the session of a server that may unload its model, or load it again with another context. The model is in a
// process with a server of its own, which gets the requests as they came. If a time is set, that process ends after a while
// without requests, and the next request starts another.
class ModelKeeper {
public:
    using Clock = std::chrono::steady_clock;
    using Launch = std::function<std::unique_ptr<ModelProcess>(const std::atomic<bool>& stop, std::size_t context)>;
    using Sink = std::function<bool(std::string_view)>; // False: the client has gone.
    // `context` is 0 at the first start, where the process finds its own. `on_request`: requests may bring a keep_alive.
    ModelKeeper(Launch launch, KeepAlive keep_alive, std::string api_key = {}, bool on_request = true);
    ~ModelKeeper();
    // These four are for one thread at a time: the owner before the server starts, then the inference worker.
    void load(const std::atomic<bool>& stop); // Nothing to do while the process runs. Throws std::runtime_error.
    void unload();
    std::optional<Clock::time_point> deadline() const { return deadline_; } // When to call unload(); empty: not at all.
    // Loads the model if it is not there and passes the answer on. Returns the answer if there is none to pass on.
    // POST /api/context {"context": 131072} loads it again; if that fails, with the context it had.
    std::optional<HttpResponse> serve(const HttpRequest&, const Sink&, const std::atomic<bool>& stop);
    // These three may be called from any thread. pass() is for what needs no turn on the GPU. False: no model, no answer.
    bool pass(const HttpRequest&, const Sink&) const;
    std::string status(std::size_t pending);
    std::string model_name() const;
    std::size_t context() const; // 0: not known.
private:
    enum class ModelState : std::uint8_t { Unloaded, Loading, Ready };
    void rest(const KeepAlive& keep);
    void let_go();
    HttpResponse change_context(const std::string& body, const std::atomic<bool>& stop);
    Launch launch_;
    KeepAlive keep_alive_;
    std::string api_key_;
    bool on_request_;
    std::size_t wanted_ = 0; // Context for the next process.
    std::unique_ptr<ModelProcess> process_;
    std::optional<Clock::time_point> deadline_;
    Clock::time_point started_ = Clock::now();
    std::atomic<std::uint16_t> port_{0}; // 0: no process.
    std::atomic<ModelState> state_{ModelState::Unloaded};
    std::atomic<bool> busy_{false};
    mutable std::mutex mutex_; // For the rest.
    std::uint64_t generation_ = 0;
    json::Object last_, earlier_; // The latest status, and the one that the ended processes left behind.
};

class Server {
public:
    // Session and tokenizer must outlive the server. start/stop are called by the owner.
    Server(ServerOptions, Session&, const Tokenizer&, std::string model, std::size_t context,
           SpeculativeSession* spec = nullptr);
    // The model has been loaded. The keeper must outlive the server.
    Server(ServerOptions, ModelKeeper&);
    ~Server();
    void start(std::function<void()> initialize_worker = {});
    void stop();
    std::uint16_t port() const;
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace rdna4
