#include "files.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include <windows.h>

namespace qx {
namespace {
[[noreturn]] void fail(const std::string& what) {
    throw std::system_error(int(GetLastError()), std::system_category(), what);
}
} // namespace

File::File(const std::filesystem::path& path) {
    file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    LARGE_INTEGER size{};
    if (file_ == INVALID_HANDLE_VALUE || !GetFileSizeEx(file_, &size)) {
        file_ = nullptr;
        fail("cannot open " + path.string());
    }
    size_ = std::uint64_t(size.QuadPart);
}
File::~File() {
    if (view_) UnmapViewOfFile(view_);
    if (mapping_) CloseHandle(mapping_);
    if (file_) CloseHandle(file_);
}
void File::read(void* to, std::uint64_t at, std::size_t bytes) const {
    // The handle is asynchronous, so reads of several threads run side by side.
    struct Event {
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Event() { CloseHandle(h); }
    };
    thread_local const Event done;
    for (auto* p = static_cast<std::uint8_t*>(to); bytes;) {
        OVERLAPPED o{};
        o.Offset = DWORD(at);
        o.OffsetHigh = DWORD(at >> 32);
        o.hEvent = done.h;
        DWORD got = 0;
        const auto part = DWORD(std::min<std::size_t>(bytes, 64u << 20));
        if (!ReadFile(file_, p, part, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) fail("cannot read the model");
        if (!GetOverlappedResult(file_, &o, &got, TRUE) || !got) fail("cannot read the model");
        p += got;
        at += got;
        bytes -= got;
    }
}
const std::uint8_t* File::map() {
    if (!view_) {
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping_) view_ = static_cast<const std::uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (!view_) fail("cannot map the model");
    }
    return view_;
}

Crew::Crew(unsigned threads) {
    for (unsigned t = 0; t < threads; ++t) threads_.emplace_back([this] { work(); });
}
Crew::~Crew() {
    stop_ = true;
    ++round_;
    round_.notify_all();
    for (auto& t : threads_) t.join();
}
void Crew::take() {
    try {
        for (std::size_t i; (i = next_++) < count_;) (*job_)(i);
    } catch (...) {
        const std::lock_guard hold(guard_);
        if (!error_) error_ = std::current_exception();
        next_ = count_;
    }
}
void Crew::work() {
    for (unsigned seen = 0;;) {
        round_.wait(seen);
        seen = round_;
        if (stop_) return;
        take();
        if (--busy_ == 0) busy_.notify_one();
    }
}
void Crew::run(std::size_t count, const std::function<void(std::size_t)>& job) {
    if (!count) return;
    if (count > 1 && !threads_.empty()) {
        count_ = count;
        job_ = &job;
        next_ = 0;
        busy_ = unsigned(threads_.size());
        ++round_;
        round_.notify_all();
        take();
        for (unsigned left; (left = busy_);) busy_.wait(left);
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    } else
        for (std::size_t i = 0; i < count; ++i) job(i);
}
void parallel(std::size_t count, unsigned threads, const std::function<void(std::size_t)>& job) {
    std::atomic<std::size_t> next{0};
    std::exception_ptr error;
    std::mutex guard;
    const auto work = [&] {
        try {
            for (std::size_t i; (i = next++) < count;) job(i);
        } catch (...) {
            std::lock_guard hold(guard);
            if (!error) error = std::current_exception();
            next = count;
        }
    };
    {
        std::vector<std::jthread> pool;
        for (unsigned t = 1; t < std::min<std::size_t>(threads, count); ++t) pool.emplace_back(work);
        work();
    }
    if (error) std::rethrow_exception(error);
}
void read_ahead(std::span<const std::span<const std::uint8_t>> ranges) {
    std::vector<WIN32_MEMORY_RANGE_ENTRY> list;
    for (const auto r : ranges) list.push_back({const_cast<std::uint8_t*>(r.data()), r.size()});
    if (!list.empty()) (void)PrefetchVirtualMemory(GetCurrentProcess(), list.size(), list.data(), 0);
}
} // namespace qx
