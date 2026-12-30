#include <rdna4/server.hpp>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <charconv>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace rdna4 {
namespace {
using namespace std::chrono_literals;
using json::Array;
using json::Object;
using json::Value;

#ifdef _WIN32
using SocketId = SOCKET;
constexpr SocketId no_socket = INVALID_SOCKET;
constexpr int send_flags = 0;
void close_socket(SocketId id) { closesocket(id); }
bool interrupted() { return false; }
int wait_readable(SocketId id) {
    WSAPOLLFD wait{id, POLLRDNORM, 0};
    return WSAPoll(&wait, 1, 100);
}
#else
using SocketId = int;
constexpr SocketId no_socket = -1;
constexpr int send_flags = MSG_NOSIGNAL;
void close_socket(SocketId id) { ::close(id); }
bool interrupted() { return errno == EINTR; }
int wait_readable(SocketId id) {
    pollfd wait{id, POLLIN, 0};
    const int ready = ::poll(&wait, 1, 100);
    return ready < 0 && errno == EINTR ? 0 : ready;
}
#endif

struct Loopback {
    SocketId id = no_socket;
    explicit Loopback(std::uint16_t port) : id(::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)) {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(port);
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        const int no_delay = 1;
        if (id == no_socket) return;
        (void)::setsockopt(id, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&no_delay), sizeof(no_delay));
        if (::connect(id, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0)
            close_socket(std::exchange(id, no_socket));
    }
    Loopback(const Loopback&) = delete;
    Loopback& operator=(const Loopback&) = delete;
    ~Loopback() { if (id != no_socket) close_socket(id); }

    bool send(std::string_view data) const {
        while (!data.empty()) {
            const auto count = ::send(id, data.data(), static_cast<int>(std::min<std::size_t>(data.size(), 1 << 20)), send_flags);
            if (count < 0 && interrupted()) continue;
            if (count <= 0) return false;
            data.remove_prefix(static_cast<std::size_t>(count));
        }
        return true;
    }
};

enum class Answer { Unreachable, None, Some };
// One request and its answer, as the bytes come.
Answer exchange(std::uint16_t port, const HttpRequest& request, const ModelKeeper::Sink& sink, const std::function<bool()>& stop) {
    const Loopback socket(port);
    if (socket.id == no_socket) return Answer::Unreachable;
    std::string head = request.method + " " + request.path + " HTTP/1.1\r\n";
    const auto add = [&](std::string_view name, std::string_view value) { head.append(name).append(": ").append(value).append("\r\n"); };
    if (request.host) add("Host", *request.host);
    if (request.origin) add("Origin", *request.origin);
    if (!request.authorization.empty()) add("Authorization", request.authorization);
    add("Content-Length", std::to_string(request.body.size()));
    // A refusal may come before the whole body was taken, so a failed send is no reason not to look for it.
    if (socket.send(head + "\r\n")) (void)socket.send(request.body);
    bool any = false;
    for (std::vector<char> data(64 * 1024); !stop();) {
        const int ready = wait_readable(socket.id);
        if (ready < 0) break;
        if (!ready) continue;
        const auto count = ::recv(socket.id, data.data(), static_cast<int>(data.size()), 0);
        if (count < 0 && interrupted()) continue;
        if (count <= 0) break;
        any = true;
        if (!sink({data.data(), static_cast<std::size_t>(count)})) break;
    }
    return any ? Answer::Some : Answer::None;
}

double number_of(const Object& object, std::string_view key) {
    double value = 0;
    if (const auto it = object.find(key); it != object.end())
        if (const auto* number = it->second.get_if<json::Number>())
            std::from_chars(number->spelling.data(), number->spelling.data() + number->spelling.size(), value);
    return value;
}
Value whole(double value) { return json::Number{std::to_string(static_cast<std::uint64_t>(value))}; }

const Object* part(const Object& status, std::string_view key) {
    const auto it = status.find(key);
    return it == status.end() ? nullptr : it->second.get_if<Object>();
}

// Each process counts from zero; the user sees one server.
void add_earlier(Object& status, const Object& earlier) {
    const auto *now = part(status, "metrics"), *before = part(earlier, "metrics");
    if (!now || !before) return;
    auto metrics = *now;
    if (!number_of(metrics, "total_requests"))
        for (const auto& [key, value] : *before) if (key.starts_with("last_")) metrics[key] = value;
    for (const auto* key : {"total_requests", "failed_requests", "total_prompt_tokens", "total_generated_tokens"})
        metrics[key] = whole(number_of(*now, key) + number_of(*before, key));
    status["metrics"] = std::move(metrics);

    Array history;
    for (const auto* from : {&earlier, &std::as_const(status)})
        if (const auto it = from->find("history"); it != from->end())
            if (const auto* turns = it->second.get_if<Array>()) history.insert(history.end(), turns->begin(), turns->end());
    if (history.size() > ServerTelemetry::history_limit)
        history.erase(history.begin(), history.end() - static_cast<std::ptrdiff_t>(ServerTelemetry::history_limit));
    status["history"] = std::move(history);
}

// Seconds. Below zero, or longer than anyone waits: forever.
KeepAlive keep_for(double seconds) {
    if (seconds < 0 || seconds > 1e8) return {};
    return std::chrono::milliseconds(static_cast<std::int64_t>(seconds * 1000));
}

// The field keep_alive of a request: seconds, or a text such as "5m", as in Ollama.
std::optional<KeepAlive> requested_time(const std::string& body) {
    if (body.find("\"keep_alive\"") == body.npos) return {};
    const auto root = json::parse(body);
    const auto* object = root.get_if<Object>();
    if (!object) return {};
    const auto it = object->find("keep_alive");
    if (it == object->end() || it->second.get_if<std::nullptr_t>()) return {};
    if (const auto* text = it->second.get_if<std::string>()) return parse_keep_alive(*text);
    if (!it->second.get_if<json::Number>()) throw std::invalid_argument("keep_alive must be a number of seconds or a time such as \"5m\"");
    return keep_for(number_of(*object, "keep_alive"));
}
} // namespace

KeepAlive parse_keep_alive(std::string_view text) {
    const auto bad = [&] { return std::invalid_argument("keep_alive must be a time such as 5m, 1h30m or 90 (seconds), 0 or -1: " + std::string(text)); };
    auto rest = text;
    const bool forever = rest.starts_with('-');
    if (forever) rest.remove_prefix(1);
    if (rest.empty()) throw bad();
    double seconds = 0;
    while (!rest.empty()) {
        double value = 0;
        const auto [end, error] = std::from_chars(rest.data(), rest.data() + rest.size(), value, std::chars_format::fixed);
        if (error != std::errc{} || !(value >= 0) || !std::isfinite(value)) throw bad();
        const bool only = rest.data() == text.data() + (forever ? 1 : 0);
        rest.remove_prefix(static_cast<std::size_t>(end - rest.data()));
        const auto unit = rest.substr(0, rest.find_first_of("0123456789."));
        const double scale = unit == "h" ? 3600 : unit == "m" ? 60 : unit == "s" || (unit.empty() && only) ? 1 : unit == "ms" ? 1e-3 : 0;
        if (!scale) throw bad();
        seconds += value * scale;
        rest.remove_prefix(unit.size());
    }
    return forever ? KeepAlive{} : keep_for(seconds);
}

ModelKeeper::ModelKeeper(Launch launch, KeepAlive keep_alive, std::string api_key, bool on_request)
    : launch_(std::move(launch)), keep_alive_(keep_alive), api_key_(std::move(api_key)), on_request_(on_request) {
#ifdef _WIN32
    WSADATA data{};
    if (const int error = WSAStartup(MAKEWORD(2, 2), &data))
        throw std::runtime_error("WSAStartup failed (" + std::to_string(error) + ")");
#endif
}

ModelKeeper::~ModelKeeper() {
    port_ = 0;
    process_.reset();
#ifdef _WIN32
    WSACleanup();
#endif
}

void ModelKeeper::load(const std::atomic<bool>& stop) {
    if (process_ && process_->alive()) return;
    if (process_) {
        std::fputs("[mofu] The process of the model has ended. Starting it again.\n", stderr);
        let_go();
    }
    state_ = ModelState::Loading;
    try {
        process_ = launch_(stop, wanted_);
    } catch (...) {
        state_ = ModelState::Unloaded;
        throw;
    }
    port_ = process_->port();
    state_ = ModelState::Ready;
    (void)status(0); // Known from now on, also when the model is gone.
    if (!wanted_) wanted_ = context(); // The next process gets the one that the clients know.
    rest(keep_alive_);
}

void ModelKeeper::rest(const KeepAlive& keep) {
    deadline_.reset();
    if (keep && process_) deadline_ = Clock::now() + *keep;
}

void ModelKeeper::let_go() {
    deadline_.reset();
    {
        std::lock_guard lock(mutex_);
        port_ = 0;
        ++generation_;
        earlier_ = last_;
    }
    process_.reset();
    state_ = ModelState::Unloaded;
}

void ModelKeeper::unload() {
    if (!process_) return;
    (void)status(0);
    let_go();
    std::fputs("[mofu] Unloaded the model to free its memory. The next request loads it again.\n", stderr);
}

HttpResponse ModelKeeper::change_context(const std::string& body, const std::atomic<bool>& stop) {
    double asked = 0, longest = 0;
    try {
        const auto root = json::parse(body);
        if (const auto* object = root.get_if<Object>()) asked = number_of(*object, "context");
    } catch (const std::invalid_argument&) {
    }
    if (!(asked >= 1024 && asked <= 1048576) || asked != std::floor(asked))
        return api_error(400, "context must be a whole number of tokens from 1024 to 1048576");
    const auto wanted = static_cast<std::size_t>(asked);
    {
        std::lock_guard lock(mutex_);
        if (const auto* model = part(last_, "model"))
            if (const auto it = model->find("contexts"); it != model->end())
                if (const auto* fit = it->second.get_if<Array>(); fit && !fit->empty())
                    if (const auto* last = fit->back().get_if<Object>()) longest = number_of(*last, "context");
    }
    // Known beforehand, so the model that is there can stay.
    if (longest && asked > longest)
        return api_error(400, "a context of " + std::to_string(wanted) + " tokens does not fit; the longest here is " +
                              std::to_string(static_cast<std::size_t>(longest)));
    const auto done = [&] {
        rest(keep_alive_);
        return HttpResponse{200, json::serialize(Object{{"context", whole(double(context()))}})};
    };
    if (wanted == context() && process_ && process_->alive()) return done();
    const auto before = wanted_;
    std::fprintf(stderr, "[mofu] Loading the model with a context of %zu tokens.\n", wanted);
    if (process_) {
        (void)status(0);
        let_go();
    }
    std::string reason;
    try {
        wanted_ = wanted;
        load(stop);
        return done();
    } catch (const std::exception& e) {
        reason = e.what();
    }
    wanted_ = before;
    if (stop) return api_error(503, "the server is stopping");
    std::fprintf(stderr, "[mofu] That failed: %s\n[mofu] Going back to %zu tokens.\n", reason.c_str(), before);
    try {
        load(stop);
    } catch (const std::exception& e) {
        return api_error(503, std::string("the model could not be loaded: ") + e.what());
    }
    rest(keep_alive_);
    return api_error(400, "the model could not be loaded with a context of " + std::to_string(wanted) + " tokens and keeps the one it had: " + reason);
}

std::optional<HttpResponse> ModelKeeper::serve(const HttpRequest& request, const Sink& sink, const std::atomic<bool>& stop) {
    struct Busy {
        std::atomic<bool>& flag;
        explicit Busy(std::atomic<bool>& flag) : flag(flag) { flag = true; }
        ~Busy() { flag = false; }
    } busy(busy_);
    if (request.path == "/api/context") return change_context(request.body, stop);
    std::optional<KeepAlive> asked;
    try {
        if (on_request_) asked = requested_time(request.body);
    } catch (const std::invalid_argument& e) {
        return api_error(400, e.what());
    }
    auto answer = Answer::Unreachable;
    // A process that is just ending may still count as alive, and even take the connection. If it is gone at once, another one
    // gets the request.
    for (int attempt = 0; attempt < 2 && answer == Answer::Unreachable && !stop; ++attempt) {
        try {
            load(stop);
        } catch (const std::exception& e) {
            const auto message = std::string("the model could not be loaded: ") + e.what();
            if (!stop) std::fprintf(stderr, "[mofu] request failed: %s\n", message.c_str());
            return api_error(503, message);
        }
        const auto sent = Clock::now();
        answer = exchange(port_, request, sink, [&] { return stop.load(); });
        if (answer == Answer::None && Clock::now() - sent < 1s) answer = Answer::Unreachable;
        if (answer != Answer::Some && !stop) let_go();
    }
    rest(asked.value_or(keep_alive_));
    if (answer == Answer::Some || stop) return {};
    std::fputs("[mofu] request failed: the process of the model ended without an answer\n", stderr);
    return api_error(500, "generation failed");
}

bool ModelKeeper::pass(const HttpRequest& request, const Sink& sink) const {
    const auto port = port_.load();
    const auto end = Clock::now() + 30s;
    return port && exchange(port, request, sink, [&] { return Clock::now() > end; }) == Answer::Some;
}

std::string ModelKeeper::status(std::size_t pending) {
    std::uint64_t generation;
    {
        std::lock_guard lock(mutex_);
        generation = generation_;
    }
    std::string answer;
    HttpRequest request{"GET", "/api/status", api_key_.empty() ? "" : "Bearer " + api_key_, {}, {}, {}};
    std::optional<Object> live;
    if (pass(request, [&](std::string_view data) { answer += data; return true; }) && answer.starts_with("HTTP/1.1 200 ")) {
        try {
            const auto root = json::parse(std::string_view(answer).substr(std::min(answer.find("\r\n\r\n"), answer.size() - 4) + 4));
            if (const auto* object = root.get_if<Object>()) live = *object;
        } catch (const std::invalid_argument&) {
            // Cut short because the process ended. The last one known will do.
        }
    }
    std::lock_guard lock(mutex_);
    if (live && generation == generation_) {
        add_earlier(*live, earlier_);
        last_ = std::move(*live);
    }
    auto out = last_;
    const auto state = state_.load();
    auto model = part(out, "model") ? *part(out, "model") : Object{};
    model["state"] = state == ModelState::Ready ? "ready" : state == ModelState::Loading ? "loading" : "unloaded";
    if (on_request_) model["keep_alive"] = keep_alive_ ? Value(json::Number{std::to_string(double(keep_alive_->count()) / 1000)}) : Value();
    out["model"] = std::move(model);
    auto metrics = part(out, "metrics") ? *part(out, "metrics") : Object{};
    const auto* working = metrics["busy"].get_if<bool>();
    metrics["busy"] = busy_ || (state == ModelState::Ready && working && *working);
    metrics["pending_requests"] = whole(double(pending));
    metrics["uptime_seconds"] = json::Number{std::to_string(std::chrono::duration<double>(Clock::now() - started_).count())};
    out["metrics"] = std::move(metrics);
    // The figures were taken with the model in memory.
    if (state != ModelState::Ready) out["hardware"] = Object{{"known", false}, {"gpus", Array{}}, {"host", Object{}}};
    return json::serialize(out);
}

std::string ModelKeeper::model_name() const {
    std::lock_guard lock(mutex_);
    if (const auto* model = part(last_, "model"))
        if (const auto it = model->find("name"); it != model->end())
            if (const auto* name = it->second.get_if<std::string>()) return *name;
    return {};
}

std::size_t ModelKeeper::context() const {
    std::lock_guard lock(mutex_);
    const auto* model = part(last_, "model");
    return model ? static_cast<std::size_t>(number_of(*model, "context")) : 0;
}
} // namespace rdna4
