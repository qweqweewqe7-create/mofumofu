#include <rdna4/server.hpp>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>

namespace rdna4 {
namespace {
constexpr std::size_t max_headers = 32 * 1024;
constexpr std::size_t max_connections_waiting_for_read = 16;
constexpr DWORD io_timeout_ms = 5000;

// CORS headers for an allowed origin; none when the origin is empty (refused or not a browser request).
std::string cors(std::string_view origin) {
    if (origin.empty()) return {};
    std::string headers = "Access-Control-Allow-Origin: ";
    headers += origin;
    headers += "\r\n";
    if (origin != "*") headers += "Vary: Origin\r\n";
    headers += "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    return headers;
}

struct Socket {
    SOCKET id = INVALID_SOCKET;
    explicit Socket(SOCKET id = INVALID_SOCKET) : id(id) {}
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    ~Socket() { close(); }
    void close() {
        if (id != INVALID_SOCKET) closesocket(std::exchange(id, INVALID_SOCKET));
    }
};

std::runtime_error socket_error(std::string_view operation) {
    return std::runtime_error(std::string(operation) + " failed (WinSock " + std::to_string(WSAGetLastError()) + ")");
}

bool send_all(SOCKET socket, std::string_view data) {
    while (!data.empty()) {
        const auto size = static_cast<int>(std::min<std::size_t>(data.size(), INT_MAX));
        const int sent = send(socket, data.data(), size, 0);
        if (sent <= 0) return false;
        data.remove_prefix(static_cast<std::size_t>(sent));
    }
    return true;
}

std::string_view reason(unsigned status) {
    switch (status) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
    }
}

void send_response(SOCKET socket, const HttpResponse& response, std::string_view origin) {
    std::string headers = "HTTP/1.1 " + std::to_string(response.status) + " ";
    headers += reason(response.status);
    headers += "\r\nConnection: close\r\n";
    headers += cors(origin);
    if (response.status == 401) headers += "WWW-Authenticate: Bearer\r\n";
    if (response.status != 204) {
        headers += "Content-Type: ";
        headers += response.content_type.empty() ? json_content_type : std::string_view(response.content_type);
        if (response.content_type.starts_with("text/")) headers += "\r\nCache-Control: no-cache";
        headers += "\r\nContent-Length: ";
        headers += std::to_string(response.body.size()) + "\r\n";
    }
    if (send_all(socket, headers + "\r\n")) send_all(socket, response.body);
}

bool start_stream(SOCKET socket, std::string_view origin) {
    std::string headers =
        "HTTP/1.1 200 OK\r\nConnection: close\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n";
    headers += cors(origin);
    return send_all(socket, headers + "\r\n");
}

std::string_view trim_ows(std::string_view value) {
    constexpr std::string_view whitespace = " \t";
    const auto first = value.find_first_not_of(whitespace);
    if (first == value.npos) return {};
    return value.substr(first, value.find_last_not_of(whitespace) - first + 1);
}

bool token_char(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           std::string_view("!#$%&'*+-.^_\x60|~").find(static_cast<char>(c)) != std::string_view::npos;
}

using ReadResult = std::variant<std::monostate, HttpRequest, HttpResponse>;

ReadResult read_request(SOCKET socket, std::size_t max_body) {
    using Clock = std::chrono::steady_clock;
    auto deadline = Clock::now() + std::chrono::milliseconds(io_timeout_ms);
    std::string buffer;
    const auto read = [&](std::size_t max_bytes) {
        const auto remaining = std::chrono::duration_cast<std::chrono::microseconds>(deadline - Clock::now()).count();
        if (remaining <= 0) return false;
        timeval timeout{static_cast<long>(remaining / 1'000'000), static_cast<long>(remaining % 1'000'000)};
        fd_set ready;
        FD_ZERO(&ready);
        FD_SET(socket, &ready);
        if (select(0, &ready, nullptr, nullptr, &timeout) <= 0) return false;
        char data[8192];
        const int bytes = recv(socket, data, static_cast<int>(std::min(max_bytes, sizeof(data))), 0);
        if (bytes <= 0) return false;
        buffer.append(data, static_cast<std::size_t>(bytes));
        return true;
    };

    std::size_t header_end;
    while ((header_end = buffer.find("\r\n\r\n")) == buffer.npos) {
        if (buffer.size() >= max_headers)
            return api_error(431, "request headers exceed 32 KiB");
        if (!read(max_headers - buffer.size())) {
            if (buffer.empty()) return {};
            return api_error(400, "incomplete HTTP headers");
        }
    }

    const auto first_end = buffer.find("\r\n");
    const std::string_view line(buffer.data(), first_end);
    const auto first_space = line.find(' ');
    const auto last_space = line.rfind(' ');
    if (first_space == line.npos || first_space == last_space || line.substr(last_space + 1) != "HTTP/1.1")
        return api_error(400, "expected an HTTP/1.1 request line");
    const auto method = line.substr(0, first_space);
    const auto target = line.substr(first_space + 1, last_space - first_space - 1);
    if (method.empty() || !std::ranges::all_of(method, token_char) || target.empty() ||
        (!target.starts_with('/') && !(method == "OPTIONS" && target == "*")) ||
        !std::ranges::all_of(target, [](unsigned char c) { return c > 0x20 && c != 0x7f; }))
        return api_error(400, "invalid HTTP method or request target");

    HttpRequest request{std::string(method), std::string(target.substr(0, target.find('?'))), {}, {}, {}, {}};
    std::size_t content_length = 0;
    bool length_seen = false, authorization_seen = false, expect_continue = false;
    for (auto pos = first_end + 2; pos < header_end;) {
        const auto end = buffer.find("\r\n", pos);
        const std::string_view header(buffer.data() + pos, end - pos);
        pos = end + 2;
        const auto colon = header.find(':');
        const auto name = header.substr(0, colon);
        if (colon == header.npos || name.empty() || !std::ranges::all_of(name, token_char))
            return api_error(400, "invalid HTTP header");
        const auto value = trim_ows(header.substr(colon + 1));
        if (!std::ranges::all_of(value, [](unsigned char c) { return c == '\t' || (c >= 0x20 && c != 0x7f); }))
            return api_error(400, "invalid HTTP header value");
        std::string lower(name);
        for (auto& c : lower) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (lower == "content-length") {
            if (length_seen) return api_error(400, "duplicate Content-Length");
            length_seen = true;
            if (value.empty()) return api_error(400, "invalid Content-Length");
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), content_length);
            if (last != value.data() + value.size() || error == std::errc::invalid_argument)
                return api_error(400, "invalid Content-Length");
            if (error == std::errc::result_out_of_range || content_length > max_body)
                return api_error(413, "request body exceeds " + std::to_string(max_body >> 20) + " MiB");
        } else if (lower == "authorization") {
            if (authorization_seen) return api_error(400, "duplicate Authorization");
            authorization_seen = true;
            request.authorization = value;
        } else if (lower == "host" || lower == "origin") {
            auto& slot = lower == "host" ? request.host : request.origin;
            if (slot) return api_error(400, "duplicate " + std::string(name) + " header");
            slot = std::string(value);
        } else if (lower == "service-worker") {
            request.service_worker = value == "script";
        } else if (lower == "transfer-encoding") {
            return api_error(400, "use Content-Length for request bodies");
        } else if (lower == "expect") {
            if (value != "100-continue") return api_error(400, "unsupported Expect header");
            expect_continue = true;
        }
    }
    buffer.erase(0, header_end + 4);
    if (expect_continue && buffer.size() < content_length &&
        !send_all(socket, "HTTP/1.1 100 Continue\r\n\r\n")) return {};
    if (content_length > 4 * MiB) // Images or very long prompts over a slow link: at least 1 MiB/s.
        deadline += std::chrono::milliseconds(content_length * 1000 >> 20);
    while (buffer.size() < content_length) {
        if (!read(content_length - buffer.size())) return api_error(400, "incomplete HTTP body");
    }
    buffer.resize(content_length);
    request.body = std::move(buffer);
    return request;
}
} // namespace

class Server::Impl {
public:
    Impl(ServerOptions options, Session& session, const Tokenizer& tokenizer, std::string model,
         std::size_t context, SpeculativeSession* spec)
        : options_(std::move(options)), session_(&session), spec_(spec),
          telemetry_(model_info(options_.info, model, context, spec), std::move(options_.hardware_provider),
                     options_.hardware_cache),
          api_(tokenizer, std::move(model), context, std::move(options_.api_key)) {
        if (!options_.max_pending) throw std::invalid_argument("max_pending must be positive");
        api_.set_allowed_origins(std::move(options_.allowed_origins));
        api_.set_vision(options_.vision);
        if (!options_.thinking.empty()) api_.set_thinking(options_.thinking);
        // Errors sent before a request is parsed carry the origin policy of a request without headers.
        unparsed_origin_ = api_.cors_origin({});
        api_.set_status_source([this] {
            std::size_t pending;
            {
                std::lock_guard lock(mutex_);
                pending = jobs_.size();
            }
            return telemetry_.snapshot(pending);
        });
    }

    Impl(ServerOptions options, ModelKeeper& keeper)
        : options_(std::move(options)), keeper_(&keeper), api_(keeper.model_name(), std::move(options_.api_key)) {
        if (!options_.max_pending) throw std::invalid_argument("max_pending must be positive");
        api_.set_allowed_origins(std::move(options_.allowed_origins));
        unparsed_origin_ = api_.cors_origin({});
        api_.set_context_source([this] { return keeper_->context(); });
        api_.set_status_text([this] {
            std::size_t pending;
            {
                std::lock_guard lock(mutex_);
                pending = jobs_.size();
            }
            return keeper_->status(pending);
        });
    }

    void start(std::function<void()> initialize_worker) {
        if (winsock_) throw std::logic_error("server is already started");
        WSADATA data{};
        if (const int error = WSAStartup(MAKEWORD(2, 2), &data))
            throw std::runtime_error("WSAStartup failed (" + std::to_string(error) + ")");
        winsock_ = true;
        try {
            bind_listener();
            stopping_ = false;
            std::promise<void> initialized;
            auto ready = initialized.get_future();
            inference_ = std::thread([this, init = std::move(initialize_worker), done = std::move(initialized)]() mutable {
                try {
                    if (init) init();
                    done.set_value();
                } catch (...) {
                    done.set_exception(std::current_exception());
                    return;
                }
                infer();
            });
            ready.get();
            for (auto& reader : readers_) reader = std::thread([this] { read_connections(); });
            acceptor_ = std::thread([this] { accept_connections(); });
        } catch (...) {
            stop();
            throw;
        }
    }

    void stop() {
        if (!winsock_) return;
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
            cancel_ = true;
            for (const auto socket : clients_) shutdown(socket, SD_BOTH);
        }
        read_ready_.notify_all();
        infer_ready_.notify_all();
        if (acceptor_.joinable()) acceptor_.join();
        for (auto& reader : readers_) if (reader.joinable()) reader.join();
        if (inference_.joinable()) inference_.join();
        connections_.clear();
        jobs_.clear();
        listener_.close();
        port_ = 0;
        WSACleanup();
        winsock_ = false;
    }

    std::uint16_t port() const { return port_; }

private:
    struct Connection {
        Socket socket;
        Impl& server;
        Connection(Socket& accepted, Impl& server) : server(server) {
            std::lock_guard lock(server.mutex_);
            server.clients_.insert(accepted.id);
            socket.id = std::exchange(accepted.id, INVALID_SOCKET);
        }
        ~Connection() {
            std::lock_guard lock(server.mutex_);
            server.clients_.erase(socket.id);
        }
    };
    struct Job {
        std::unique_ptr<Connection> client;
        CompletionRequest request;
        HttpRequest original; // Instead of the above with a ModelKeeper.
        std::string origin; // Access-Control-Allow-Origin for this client.
    };

    ServerOptions options_;
    // Either a session or a keeper.
    Session* session_ = nullptr;
    SpeculativeSession* spec_ = nullptr;
    ModelKeeper* keeper_ = nullptr;
    ServerTelemetry telemetry_;
    OpenAiApi api_;
    std::string unparsed_origin_;

    static ServerModelInfo model_info(ServerModelInfo info, const std::string& model, std::size_t context,
                                      SpeculativeSession* spec) {
        if (info.model_name.empty()) info.model_name = model;
        if (!info.context) info.context = context;
        if (spec) info.speculative_active = true;
        return info;
    }
    Socket listener_;
    std::uint16_t port_ = 0;
    bool winsock_ = false;
    std::atomic<bool> stopping_{true}, cancel_{false};
    std::mutex mutex_;
    std::set<SOCKET> clients_;
    std::condition_variable read_ready_, infer_ready_;
    std::deque<std::unique_ptr<Connection>> connections_;
    std::deque<Job> jobs_;
    std::thread acceptor_, inference_;
    std::array<std::thread, 4> readers_;

    void bind_listener() {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_protocol = IPPROTO_TCP;
        addrinfo* addresses = nullptr;
        const auto service = std::to_string(options_.port);
        if (const int error = getaddrinfo(options_.host.c_str(), service.c_str(), &hints, &addresses))
            throw std::runtime_error("resolve listen host failed (WinSock " + std::to_string(error) + ")");
        const std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> list(addresses, freeaddrinfo);
        for (auto* address = addresses; address; address = address->ai_next) {
            Socket candidate(socket(address->ai_family, address->ai_socktype, address->ai_protocol));
            if (candidate.id == INVALID_SOCKET) continue;
            const BOOL exclusive = TRUE;
            if (setsockopt(candidate.id, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
                           reinterpret_cast<const char*>(&exclusive), sizeof(exclusive)) == SOCKET_ERROR ||
                bind(candidate.id, address->ai_addr, static_cast<int>(address->ai_addrlen)) == SOCKET_ERROR ||
                listen(candidate.id, SOMAXCONN) == SOCKET_ERROR) continue;
            u_long nonblocking = 1;
            if (ioctlsocket(candidate.id, FIONBIO, &nonblocking) == SOCKET_ERROR) continue;
            sockaddr_storage bound{};
            int size = sizeof(bound);
            if (getsockname(candidate.id, reinterpret_cast<sockaddr*>(&bound), &size) == SOCKET_ERROR) continue;
            port_ = ntohs(bound.ss_family == AF_INET ? reinterpret_cast<const sockaddr_in&>(bound).sin_port
                                                     : reinterpret_cast<const sockaddr_in6&>(bound).sin6_port);
            listener_.id = std::exchange(candidate.id, INVALID_SOCKET);
            return;
        }
        throw socket_error("bind or listen");
    }

    void accept_connections() {
        while (!stopping_) {
            fd_set ready;
            FD_ZERO(&ready);
            FD_SET(listener_.id, &ready);
            timeval timeout{0, 100'000};
            const auto selected = select(0, &ready, nullptr, nullptr, &timeout);
            if (selected == SOCKET_ERROR) return;
            if (!selected) continue;
            Socket accepted(accept(listener_.id, nullptr, nullptr));
            if (accepted.id == INVALID_SOCKET) continue;
            u_long blocking = 0;
            const char* timeout_data = reinterpret_cast<const char*>(&io_timeout_ms);
            const BOOL no_delay = TRUE;
            if (ioctlsocket(accepted.id, FIONBIO, &blocking) == SOCKET_ERROR ||
                setsockopt(accepted.id, SOL_SOCKET, SO_SNDTIMEO, timeout_data, sizeof(io_timeout_ms)) == SOCKET_ERROR ||
                setsockopt(accepted.id, SOL_SOCKET, SO_RCVTIMEO, timeout_data, sizeof(io_timeout_ms)) == SOCKET_ERROR ||
                setsockopt(accepted.id, IPPROTO_TCP, TCP_NODELAY,
                           reinterpret_cast<const char*>(&no_delay), sizeof(no_delay)) == SOCKET_ERROR) continue;
            try {
                auto client = std::make_unique<Connection>(accepted, *this);
                {
                    std::lock_guard lock(mutex_);
                    if (stopping_) return;
                    if (connections_.size() < max_connections_waiting_for_read)
                        connections_.push_back(std::move(client));
                }
                if (client) send_response(client->socket.id, api_error(503, "connection queue is full"), unparsed_origin_);
                else read_ready_.notify_one();
            } catch (const std::exception&) {
                // Release the client and keep accepting after a failed handoff.
            }
        }
    }

    void read_connections() {
        for (;;) {
            std::unique_ptr<Connection> client;
            {
                std::unique_lock lock(mutex_);
                read_ready_.wait(lock, [&] { return stopping_ || !connections_.empty(); });
                if (stopping_) return;
                client = std::move(connections_.front());
                connections_.pop_front();
            }
            const auto socket = client->socket.id;
            std::string origin = unparsed_origin_;
            try {
                auto read = read_request(socket, keeper_ && options_.images ? http_max_image_body : api_.max_body());
                if (auto* error = std::get_if<HttpResponse>(&read)) send_response(socket, *error, origin);
                auto* request = std::get_if<HttpRequest>(&read);
                if (!request || stopping_) continue;
                origin = api_.cors_origin(*request);
                std::variant<HttpResponse, CompletionRequest> prepared{std::in_place_type<CompletionRequest>};
                if (!keeper_) prepared = api_.prepare(*request);
                else if (auto done = api_.answer(*request)) prepared = *std::move(done);
                else if (request->path == "/v1/chat/tokenize" &&
                         keeper_->pass(*request, [&](std::string_view data) { return send_all(socket, data); })) continue;
                if (const auto* response = std::get_if<HttpResponse>(&prepared)) {
                    send_response(socket, *response, origin);
                    continue;
                }
                {
                    std::lock_guard lock(mutex_);
                    if (stopping_) return;
                    if (jobs_.size() < options_.max_pending) {
                        // Allocate the queue entry before moving ownership of the socket under the lock.
                        auto& job = jobs_.emplace_back();
                        job.request = std::get<CompletionRequest>(std::move(prepared));
                        if (keeper_) job.original = std::move(*request);
                        job.origin = origin;
                        job.client = std::move(client);
                    }
                }
                if (client) send_response(socket, api_error(503, "inference queue is full"), origin);
                else infer_ready_.notify_one();
            } catch (const std::exception&) {
                send_response(socket, api_error(500, "request processing failed"), origin);
            }
        }
    }

    void infer() {
        for (;;) {
            Job job;
            {
                std::unique_lock lock(mutex_);
                const auto called = [&] { return stopping_ || !jobs_.empty(); };
                if (const auto end = keeper_ ? keeper_->deadline() : std::nullopt) {
                    if (!infer_ready_.wait_until(lock, *end, called)) {
                        lock.unlock();
                        keeper_->unload();
                        continue;
                    }
                } else infer_ready_.wait(lock, called);
                if (stopping_) return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
                cancel_ = false;
            }
            const auto socket = job.client->socket.id;
            if (keeper_) {
                const auto pass_on = [&](std::string_view data) { return send_all(socket, data); };
                if (const auto failure = keeper_->serve(job.original, pass_on, cancel_); failure && !cancel_)
                    send_response(socket, *failure, job.origin);
                continue;
            }
            // Wait for any idle hardware sample before running the session on this worker.
            telemetry_.begin();
            ServerTurn turn;
            bool produced = false;
            const auto send_chunk = [&](std::string_view frame) {
                if (send_all(socket, frame)) return true;
                cancel_ = true;
                return false;
            };
            try {
                if (job.request.stream) {
                    if (!start_stream(socket, job.origin)) {
                        cancel_ = true;
                        telemetry_.fail();
                        continue;
                    }
                    api_.stream(*session_, spec_, job.request, cancel_, send_chunk, &turn);
                    produced = true;
                } else {
                    auto response = api_.complete(*session_, spec_, job.request, cancel_, &turn);
                    produced = true;
                    if (!cancel_) send_response(socket, response, job.origin);
                }
                telemetry_.finish(turn, session_->expert_cache_stats());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[mofu] request failed: %s\n", e.what());
                if (produced) telemetry_.finish(turn, session_->expert_cache_stats());
                else telemetry_.fail();
                if (cancel_) continue;
                const auto error = api_error(500, "generation failed");
                if (job.request.stream) {
                    if (send_chunk("data: " + error.body + "\n\n")) send_chunk("data: [DONE]\n\n");
                } else send_response(socket, error, job.origin);
            }
        }
    }
};

Server::Server(ServerOptions options, Session& session, const Tokenizer& tokenizer, std::string model,
               std::size_t context, SpeculativeSession* spec)
    : impl_(std::make_unique<Impl>(std::move(options), session, tokenizer, std::move(model), context, spec)) {}
Server::Server(ServerOptions options, ModelKeeper& keeper) : impl_(std::make_unique<Impl>(std::move(options), keeper)) {}
Server::~Server() { impl_->stop(); }
void Server::start(std::function<void()> initialize_worker) { impl_->start(std::move(initialize_worker)); }
void Server::stop() { impl_->stop(); }
std::uint16_t Server::port() const { return impl_->port(); }
} // namespace rdna4
