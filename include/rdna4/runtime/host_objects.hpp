#pragma once
// Host side of a HIP engine: the mapped model file, worker threads and owners of HIP objects. Windows only.
#include <rdna4/engine.hpp>
#include <hip/hip_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace rdna4::runtime {

inline void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path) {
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER size{};
        if (file_ != INVALID_HANDLE_VALUE && GetFileSizeEx(file_, &size)) map_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (map_) data_ = static_cast<const std::uint8_t*>(MapViewOfFile(map_, FILE_MAP_READ, 0, 0, 0));
        size_ = Bytes(size.QuadPart);
        if (!data_) {
            close();
            throw std::runtime_error("cannot map " + path.string());
        }
    }
    ~MappedFile() { close(); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    const std::uint8_t* at(Bytes offset, Bytes bytes) const {
        if (offset > size_ || bytes > size_ - offset) throw std::runtime_error("a tensor lies outside the model file");
        return data_ + offset;
    }

private:
    void close() {
        if (data_) UnmapViewOfFile(data_);
        if (map_) CloseHandle(map_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }
    HANDLE file_ = INVALID_HANDLE_VALUE, map_ = nullptr;
    const std::uint8_t* data_ = nullptr;
    Bytes size_ = 0;
};

// Threads that spin between tasks and then sleep. To wake them takes longer than a short task,
// such as one expert.
class Workers {
public:
    Workers(unsigned threads, std::vector<std::uint32_t> cpus) : cpus_(std::move(cpus)) {
        for (unsigned i = 1; i < std::max(1u, threads); ++i) threads_.emplace_back([this, i] { loop(i); });
    }
    ~Workers() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }
    unsigned size() const { return unsigned(threads_.size()) + 1; }

    // Calls f(0) .. f(count - 1), each once, and returns when all are done.
    template<class F> void run(std::size_t count, F&& f) {
        if (count < 2 || threads_.empty()) {
            for (std::size_t i = 0; i < count; ++i) f(i);
            return;
        }
        call_ = [](void* self, std::size_t i) { (*static_cast<std::remove_reference_t<F>*>(self))(i); };
        self_ = const_cast<void*>(static_cast<const void*>(&f));
        count_ = count;
        next_.store(0, std::memory_order_relaxed);
        busy_.store(unsigned(threads_.size()), std::memory_order_relaxed);
        round_.fetch_add(1, std::memory_order_seq_cst);
        if (asleep_.load(std::memory_order_seq_cst)) {
            { std::lock_guard lock(mutex_); }
            wake_.notify_all();
        }
        work();
        while (busy_.load(std::memory_order_acquire)) _mm_pause();
    }

    void copy(void* dst, const void* src, std::size_t bytes) {
        constexpr std::size_t part = 512 << 10;
        run((bytes + part - 1) / part, [&](std::size_t i) {
            const auto at = i * part;
            std::memcpy(static_cast<std::uint8_t*>(dst) + at, static_cast<const std::uint8_t*>(src) + at, std::min(part, bytes - at));
        });
    }

private:
    static constexpr std::uint64_t kSpinTicks = 40'000'000; // About 10 ms, the time of a token.
    void work() {
        for (std::size_t i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < count_;) call_(self_, i);
    }
    void loop(unsigned index) {
        if (index < cpus_.size()) {
            GROUP_AFFINITY one{};
            one.Group = WORD(cpus_[index] >> 16);
            one.Mask = KAFFINITY{1} << (cpus_[index] & 63);
            SetThreadGroupAffinity(GetCurrentThread(), &one, nullptr);
        }
        std::uint64_t seen = 0;
        for (;;) {
            const auto since = __rdtsc();
            while (round_.load(std::memory_order_acquire) == seen && !stop_ && __rdtsc() - since < kSpinTicks) _mm_pause();
            if (round_.load(std::memory_order_acquire) == seen) {
                std::unique_lock lock(mutex_);
                asleep_.fetch_add(1, std::memory_order_seq_cst);
                wake_.wait(lock, [&] { return stop_ || round_.load(std::memory_order_seq_cst) != seen; });
                asleep_.fetch_sub(1, std::memory_order_relaxed);
            }
            if (stop_) return;
            ++seen; // run() waits for every thread, so none skips a round.
            work();
            busy_.fetch_sub(1, std::memory_order_release);
        }
    }

    std::vector<std::uint32_t> cpus_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::atomic<bool> stop_{false};
    std::atomic<std::uint64_t> round_{0};
    std::atomic<unsigned> asleep_{0}, busy_{0};
    std::atomic<std::size_t> next_{0};
    std::size_t count_ = 0;
    void (*call_)(void*, std::size_t) = nullptr;
    void* self_ = nullptr;
};

// One allocation of device memory, handed out from the front.
class DeviceMemory {
public:
    DeviceMemory() = default;
    ~DeviceMemory() { release(); }
    DeviceMemory(const DeviceMemory&) = delete;
    DeviceMemory& operator=(const DeviceMemory&) = delete;
    static constexpr Bytes round(Bytes n) { return (n + 255) / 256 * 256; }
    void allocate(int device, Bytes bytes, const char* what) {
        release();
        if (!bytes) return;
        check(hipSetDevice(device), "select the GPU");
        check(hipMalloc(&data_, bytes), what);
        device_ = device;
        size_ = bytes;
        used_ = 0;
    }
    void release() {
        if (data_) {
            (void)hipSetDevice(device_);
            (void)hipFree(data_);
        }
        data_ = nullptr;
        size_ = used_ = 0;
    }
    template<class T = std::uint8_t> T* take(Bytes count) {
        const auto bytes = round(count * sizeof(T));
        if (bytes > size_ - used_) throw std::logic_error("device arena too small");
        auto* out = static_cast<std::uint8_t*>(data_) + used_;
        used_ += bytes;
        return reinterpret_cast<T*>(out);
    }
    std::uint8_t* data() const { return static_cast<std::uint8_t*>(data_); }
    Bytes size() const { return size_; }

private:
    void* data_ = nullptr;
    int device_ = 0;
    Bytes size_ = 0, used_ = 0;
};

// Pinned host memory. On Windows every GPU reads and writes it at its host address.
template<class T> class Pinned {
public:
    Pinned() = default;
    ~Pinned() { release(); }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    Pinned(Pinned&& o) noexcept : data_(std::exchange(o.data_, nullptr)) {}
    void allocate(std::size_t count) {
        if (!try_allocate(count)) check(hipErrorOutOfMemory, "allocate pinned memory");
        std::memset(data_, 0, count * sizeof(T));
    }
    // Leaves the memory as it is. False if there is not enough.
    bool try_allocate(std::size_t count) {
        release();
        void* p = nullptr;
        if (hipHostMalloc(&p, count * sizeof(T), hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        data_ = static_cast<T*>(p);
        return true;
    }
    void release() {
        if (data_) (void)hipHostFree(data_);
        data_ = nullptr;
    }
    T* get() const { return data_; }
    T& operator[](std::size_t i) const { return data_[i]; }
    // The address for kernels of the current GPU.
    T* device() const {
        void* p = nullptr;
        check(hipHostGetDevicePointer(&p, data_, 0), "map pinned memory");
        return static_cast<T*>(p);
    }

private:
    T* data_ = nullptr;
};

class Event {
public:
    Event() = default;
    ~Event() { if (event_) (void)hipEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(hipStream_t s) {
        if (!event_) check(hipEventCreateWithFlags(&event_, hipEventDisableTiming), "create an event");
        check(hipEventRecord(event_, s), "record an event");
        pending_ = true;
    }
    void block(hipStream_t s) const { if (pending_) check(hipStreamWaitEvent(s, event_, 0), "wait for an event"); }
    void wait() {
        if (pending_) check(hipEventSynchronize(event_), "wait for an event");
        pending_ = false;
    }
    bool done() const { return !pending_ || hipEventQuery(event_) == hipSuccess; }

private:
    hipEvent_t event_ = nullptr;
    bool pending_ = false;
};

} // namespace rdna4::runtime
