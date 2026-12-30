#include <rdna4/model_process.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace rdna4 {
namespace {
using namespace std::chrono_literals;
constexpr auto time_to_end = 20s;

#ifdef _WIN32
using PipeId = HANDLE;
const PipeId no_pipe = nullptr;
void close_pipe(PipeId id) { CloseHandle(id); }
std::uint64_t pipe_number(PipeId id) { return reinterpret_cast<std::uintptr_t>(id); }
PipeId pipe_of(std::uint64_t number) { return reinterpret_cast<HANDLE>(static_cast<std::uintptr_t>(number)); }
std::size_t read_pipe(PipeId id, char* data, std::size_t size) { // 0: the other end is closed.
    DWORD count = 0;
    return ReadFile(id, data, static_cast<DWORD>(size), &count, nullptr) ? count : 0;
}
void write_pipe(PipeId id, const std::string& text) {
    DWORD count = 0;
    (void)WriteFile(id, text.data(), static_cast<DWORD>(text.size()), &count, nullptr);
}
bool readable(PipeId id) { // Also when the other end is closed: the read then says so.
    DWORD count = 0;
    if (!PeekNamedPipe(id, nullptr, 0, nullptr, &count, nullptr) || count) return true;
    Sleep(20);
    return false;
}
[[noreturn]] void end_now() {
    TerminateProcess(GetCurrentProcess(), 1);
    std::abort();
}
#else
using PipeId = int;
constexpr PipeId no_pipe = -1;
void close_pipe(PipeId id) { ::close(id); }
PipeId pipe_of(std::uint64_t number) { return static_cast<int>(number); }
std::size_t read_pipe(PipeId id, char* data, std::size_t size) {
    for (;;) {
        const auto count = ::read(id, data, size);
        if (count >= 0) return static_cast<std::size_t>(count);
        if (errno != EINTR) return 0;
    }
}
void write_pipe(PipeId id, const std::string& text) {
    while (::write(id, text.data(), text.size()) < 0 && errno == EINTR) {}
}
bool readable(PipeId id) {
    pollfd wait{id, POLLIN, 0};
    return ::poll(&wait, 1, 20) > 0;
}
[[noreturn]] void end_now() { ::_exit(1); }
#endif

struct Pipe {
    PipeId id = no_pipe;
    Pipe() = default;
    explicit Pipe(PipeId id) : id(id) {}
    Pipe(Pipe&& other) noexcept : id(std::exchange(other.id, no_pipe)) {}
    Pipe& operator=(Pipe&& other) noexcept {
        std::swap(id, other.id);
        return *this;
    }
    ~Pipe() { close(); }
    void close() {
        if (id != no_pipe) close_pipe(std::exchange(id, no_pipe));
    }
};

// Waits for the line that the process writes when its server listens or when it gives up.
std::uint16_t wait_until_ready(PipeId from, const std::atomic<bool>& stop) {
    std::string line;
    for (char data[512]; !line.ends_with('\n');) {
        if (stop) throw std::runtime_error("the server is stopping");
        if (!readable(from)) continue;
        const auto count = read_pipe(from, data, sizeof(data));
        if (!count) break;
        line.append(data, count);
    }
    if (line.starts_with("port ")) {
        std::uint16_t port = 0;
        std::from_chars(line.data() + 5, line.data() + line.size(), port);
        if (port) return port;
    }
    if (line.starts_with("error ")) {
        while (line.ends_with('\n')) line.pop_back();
        throw std::runtime_error(line.substr(6));
    }
    throw std::runtime_error("the process of the model ended while it was loading");
}

#ifdef _WIN32
std::runtime_error windows_error(const char* what) {
    return std::runtime_error(std::string(what) + " failed (Windows error " + std::to_string(GetLastError()) + ")");
}

// As CommandLineToArgvW and the C runtime take it apart again.
void append_argument(std::wstring& line, std::wstring_view argument) {
    if (!line.empty()) line += L' ';
    if (!argument.empty() && argument.find_first_of(L" \t\n\v\"") == argument.npos) {
        line += argument;
        return;
    }
    line += L'"';
    std::size_t slashes = 0;
    for (const wchar_t c : argument) {
        if (c == L'\\') { ++slashes; continue; }
        line.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
        slashes = 0;
        line += c;
    }
    line.append(slashes * 2, L'\\');
    line += L'"';
}

// Read end first. Neither end is inherited; launch() names what the new process gets.
std::pair<Pipe, Pipe> make_pipe() {
    HANDLE read = nullptr, write = nullptr;
    if (!CreatePipe(&read, &write, nullptr, 0)) throw windows_error("CreatePipe");
    return {Pipe(read), Pipe(write)};
}

Pipe inheritable(HANDLE handle) {
    HANDLE copy = nullptr;
    const auto self = GetCurrentProcess();
    if (!handle || handle == INVALID_HANDLE_VALUE ||
        !DuplicateHandle(self, handle, self, &copy, 0, TRUE, DUPLICATE_SAME_ACCESS)) return {};
    return Pipe(copy);
}

class Child final : public ModelProcess {
public:
    Child(const std::filesystem::path& program, std::vector<std::wstring> arguments, const std::atomic<bool>& stop) {
        auto [stop_read, stop_write] = make_pipe();
        auto [news_read, news_write] = make_pipe();
        // Sockets are inheritable by default. A list keeps the port and the connections of this server to itself.
        const Pipe give[]{inheritable(stop_read.id), inheritable(news_write.id), inheritable(GetStdHandle(STD_INPUT_HANDLE)),
                          inheritable(GetStdHandle(STD_OUTPUT_HANDLE)), inheritable(GetStdHandle(STD_ERROR_HANDLE))};
        if (!give[0].id || !give[1].id) throw windows_error("DuplicateHandle");
        std::vector<HANDLE> list;
        for (const auto& pipe : give) if (pipe.id) list.push_back(pipe.id);

        arguments.push_back(L"--model-process");
        arguments.push_back(std::to_wstring(pipe_number(give[0].id)) + L"," + std::to_wstring(pipe_number(give[1].id)));
        std::wstring line;
        append_argument(line, program.native());
        for (const auto& argument : arguments) append_argument(line, argument);

        SIZE_T bytes = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
        std::vector<std::byte> storage(bytes);
        STARTUPINFOEXW start{};
        start.StartupInfo.cb = sizeof(start);
        start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        start.StartupInfo.hStdInput = give[2].id;
        start.StartupInfo.hStdOutput = give[3].id;
        start.StartupInfo.hStdError = give[4].id;
        start.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
        if (!InitializeProcThreadAttributeList(start.lpAttributeList, 1, 0, &bytes)) throw windows_error("InitializeProcThreadAttributeList");
        const bool listed = UpdateProcThreadAttribute(start.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, list.data(),
                                                      list.size() * sizeof(HANDLE), nullptr, nullptr);
        PROCESS_INFORMATION made{};
        const bool started = listed && CreateProcessW(program.c_str(), line.data(), nullptr, nullptr, TRUE, EXTENDED_STARTUPINFO_PRESENT,
                                                      nullptr, nullptr, &start.StartupInfo, &made);
        const auto error = GetLastError();
        DeleteProcThreadAttributeList(start.lpAttributeList);
        if (!started) {
            SetLastError(error);
            throw windows_error("starting the process of the model");
        }
        CloseHandle(made.hThread);
        process_ = Pipe(made.hProcess);
        stop_ = std::move(stop_write);
        // This process must not hold the writing end, or the end of the other one would go unnoticed.
        news_write.close();
        const_cast<Pipe&>(give[1]).close();
        try {
            port_ = wait_until_ready(news_read.id, stop);
        } catch (...) {
            end();
            throw;
        }
    }
    ~Child() override { end(); }
    std::uint16_t port() const override { return port_; }
    bool alive() const override { return WaitForSingleObject(process_.id, 0) == WAIT_TIMEOUT; }

private:
    Pipe process_, stop_;
    std::uint16_t port_ = 0;

    void end() {
        stop_.close();
        constexpr auto limit = std::chrono::duration_cast<std::chrono::milliseconds>(time_to_end).count() + 2000;
        if (WaitForSingleObject(process_.id, static_cast<DWORD>(limit)) == WAIT_OBJECT_0) return;
        TerminateProcess(process_.id, 1);
        WaitForSingleObject(process_.id, 10'000);
    }
};
#else
std::runtime_error system_error(const char* what) {
    return std::runtime_error(std::string(what) + " failed (errno " + std::to_string(errno) + ")");
}

std::pair<Pipe, Pipe> make_pipe() {
    int ends[2];
    if (::pipe2(ends, O_CLOEXEC) != 0) throw system_error("pipe");
    return {Pipe(ends[0]), Pipe(ends[1])};
}

class Child final : public ModelProcess {
public:
    Child(const std::filesystem::path& program, std::vector<std::string> arguments, const std::atomic<bool>& stop) {
        auto [stop_read, stop_write] = make_pipe();
        auto [news_read, news_write] = make_pipe();
        arguments.insert(arguments.begin(), program.string());
        arguments.push_back("--model-process");
        arguments.push_back(std::to_string(stop_read.id) + "," + std::to_string(news_write.id));
        std::vector<char*> argv;
        for (auto& argument : arguments) argv.push_back(argument.data());
        argv.push_back(nullptr);
        const auto limit = static_cast<int>(std::min<long>(std::max(::sysconf(_SC_OPEN_MAX), 256L), 65536L));
        pid_ = ::fork();
        if (pid_ < 0) throw system_error("fork");
        if (!pid_) {
            // Only calls that are safe between fork and exec. The port and the connections stay with the parent.
            for (int fd = 3; fd < limit; ++fd) if (fd != stop_read.id && fd != news_write.id) ::close(fd);
            ::fcntl(stop_read.id, F_SETFD, 0);
            ::fcntl(news_write.id, F_SETFD, 0);
            ::execv(argv[0], argv.data());
            ::_exit(127);
        }
        stop_ = std::move(stop_write);
        news_write.close();
        try {
            port_ = wait_until_ready(news_read.id, stop);
        } catch (...) {
            end();
            throw;
        }
    }
    ~Child() override { end(); }
    std::uint16_t port() const override { return port_; }
    bool alive() const override { return !ended(); }

private:
    mutable std::mutex mutex_;
    mutable pid_t pid_ = -1; // -1 once collected.
    Pipe stop_;
    std::uint16_t port_ = 0;

    bool ended() const {
        std::lock_guard lock(mutex_);
        if (pid_ > 0) {
            const auto got = ::waitpid(pid_, nullptr, WNOHANG);
            if (got == pid_ || (got < 0 && errno == ECHILD)) pid_ = -1;
        }
        return pid_ <= 0;
    }
    void end() {
        stop_.close();
        const auto give_up = std::chrono::steady_clock::now() + time_to_end + 2s;
        while (!ended()) {
            if (std::chrono::steady_clock::now() > give_up) {
                std::lock_guard lock(mutex_);
                if (pid_ > 0) (void)::kill(pid_, SIGKILL);
            }
            std::this_thread::sleep_for(10ms);
        }
    }
};
#endif
} // namespace

std::unique_ptr<ModelProcess> launch_model_process(const std::filesystem::path& program,
                                                   std::vector<std::filesystem::path::string_type> arguments,
                                                   const std::atomic<bool>& stop) {
    return std::make_unique<Child>(program, std::move(arguments), stop);
}

struct ModelProcessLink::State {
    Pipe stop, news;
    std::function<void()> on_close;
    std::atomic<bool> loaded{false};
};

ModelProcessLink::ModelProcessLink(const std::string& link, std::function<void()> on_close) : state_(std::make_shared<State>()) {
    std::uint64_t stop = 0, news = 0;
    const auto* end = link.data() + link.size();
    const auto first = std::from_chars(link.data(), end, stop);
    if (first.ec != std::errc{} || first.ptr == end || *first.ptr != ',' ||
        std::from_chars(first.ptr + 1, end, news).ptr != end || !news)
        throw std::invalid_argument("--model-process is for the server's own use");
    state_->stop = Pipe(pipe_of(stop));
    state_->news = Pipe(pipe_of(news));
    state_->on_close = std::move(on_close);
#ifdef _WIN32
    // A calibrator started from here must not hold the pipes.
    SetHandleInformation(state_->stop.id, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(state_->news.id, HANDLE_FLAG_INHERIT, 0);
#else
    ::fcntl(state_->stop.id, F_SETFD, FD_CLOEXEC);
    ::fcntl(state_->news.id, F_SETFD, FD_CLOEXEC);
    ::signal(SIGPIPE, SIG_IGN);
#endif
    std::thread([state = state_] {
        char data[16];
        while (read_pipe(state->stop.id, data, sizeof(data))) {}
        if (!state->loaded) end_now();
        state->on_close();
        std::this_thread::sleep_for(time_to_end);
        end_now();
    }).detach();
}

void ModelProcessLink::ready(std::uint16_t port) {
    state_->loaded = true;
    write_pipe(state_->news.id, "port " + std::to_string(port) + "\n");
}

void ModelProcessLink::failed(const std::string& message) {
    auto line = "error " + message;
    std::ranges::replace(line, '\n', ' ');
    write_pipe(state_->news.id, line + "\n");
}
} // namespace rdna4
