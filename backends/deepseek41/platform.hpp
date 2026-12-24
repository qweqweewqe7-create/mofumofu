#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

#ifdef _WIN32
// One positional read of FileHandle::pread_batch_overlapped: nbytes at file offset into dst.
struct OverlappedReadReq {
    uint64_t offset = 0;
    void* dst = nullptr;
    size_t nbytes = 0;
};
#endif

// Thread-safe positional read-only file handle (POSIX pread / Win32 OVERLAPPED ReadFile).
class FileHandle {
public:
    FileHandle() = default;
    ~FileHandle();

    FileHandle(const FileHandle&) = delete;
    FileHandle& operator=(const FileHandle&) = delete;
    FileHandle(FileHandle&& other) noexcept;
    FileHandle& operator=(FileHandle&& other) noexcept;

    bool open_readonly(const std::string& path, std::string* err = nullptr);
    void close();
    bool is_open() const;
    uint64_t size() const { return size_; }
    const std::string& path() const { return path_; }

    // Reads exactly nbytes starting at offset without mutating any shared file cursor.
    bool pread_all(uint64_t offset, void* dst, size_t nbytes, std::string* err = nullptr) const;

#ifdef _WIN32
    // Opens a separate overlapped handle and reports its required I/O alignment.
    bool open_unbuffered_clone(FileHandle& clone, size_t& alignment, std::string* err) const;
    // Opens a separate buffered overlapped handle (FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, no
    // FILE_FLAG_NO_BUFFERING, so OS file cache hits complete immediately). Needed by pread_batch_overlapped.
    bool open_overlapped_clone(FileHandle& clone, std::string* err) const;
    // Reads every request with up to clamp(max_qd, 1, 32) reads in flight (WaitForMultipleObjects refills
    // each freed slot from the remaining requests). The handle must come from open_overlapped_clone().
    // On failure, in-flight reads are cancelled and drained before returning.
    bool pread_batch_overlapped(const OverlappedReadReq* reqs, size_t count, int max_qd, std::string* err) const;
    void* native_handle() const { return handle_; }
#endif

    // Zero-copy read-only memory mapping of the entire file (mmap on POSIX, MapViewOfFile on Win32).
    const uint8_t* map_readonly(std::string* err = nullptr);
    const uint8_t* mapped_data() const { return mapped_; }

    // Brings [offset, offset+nbytes) into the OS file cache and returns once it is there.
    // Linux: skips the range if mincore() reports it resident, else reads it through the fd in
    // scratch-sized pieces. Windows: PrefetchVirtualMemory on the mapped view (resident pages are
    // skipped by the OS), then touches the last page to wait for it. Requires map_readonly() first.
    bool warm_range(uint64_t offset, size_t nbytes, void* scratch, size_t scratch_bytes) const;

private:
#ifdef _WIN32
    void* handle_ = nullptr;   // HANDLE
    void* mapping_ = nullptr;  // HANDLE from CreateFileMappingA
#else
    int fd_ = -1;
#endif
    uint8_t* mapped_ = nullptr;
    uint64_t size_ = 0;
    std::string path_;
};

#ifdef _WIN32
// Telemetry view of the budget (bytes). effective_avail matches available() without its fallback log.
struct WinVramSnapshot {
    uint64_t hip_free = 0;
    uint64_t dxgi_budget = 0;
    uint64_t dxgi_usage = 0;
    uint64_t dxgi_avail = 0;
    uint64_t effective_avail = 0;
    bool dxgi_valid = false;
};

class WinVramBudget {
public:
    WinVramBudget() = default;
    ~WinVramBudget();
    WinVramBudget(const WinVramBudget&) = delete;
    WinVramBudget& operator=(const WinVramBudget&) = delete;

    void init(const std::array<char, 8>& luid, unsigned node_mask);
    size_t available(size_t hip_free, size_t engine_bytes, int gpu_id);
    // own_used: the engine's allocations, used for the 15.4 GiB cap when DXGI is unavailable.
    WinVramSnapshot snapshot(uint64_t hip_free, uint64_t own_used, int device_id) const;

private:
    void* adapter_ = nullptr;
    unsigned node_ = 0;
    bool logged_fallback_ = false;
};
#elif defined(__linux__)
class LinuxVramBudget {
public:
    LinuxVramBudget() = default;
    ~LinuxVramBudget();
    LinuxVramBudget(const LinuxVramBudget&) = delete;
    LinuxVramBudget& operator=(const LinuxVramBudget&) = delete;

    void init(const std::string& pci_address);
    size_t available(size_t hip_free) const;

private:
    int used_fd_ = -1;
    size_t total_ = 0;
};
#endif

// Aligned host memory allocation (64B+ for AVX-512, optional hugepage hint on Linux).
void* aligned_alloc_bytes(size_t alignment, size_t size, bool hugepage_hint = false);
void aligned_free_bytes(void* ptr);

namespace os {

struct LargePageAlloc {
    void* ptr = nullptr;
    size_t allocated_bytes = 0;
    size_t page_bytes = 0; // Zero for the POSIX aligned-allocation fallback.
    bool is_large_page = false;
};

LargePageAlloc alloc_large_pages_or_4k(size_t bytes, size_t max_bytes, bool prefer_large);
void free_large_pages(const LargePageAlloc& alloc);

} // namespace os

// Monotonic high-resolution wall clock in seconds.
double now_sec();

// Runtime CPU ISA capability flags (x86-64).
struct CpuFeatures {
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512dq = false;
    bool avx512vl = false;
    bool avx512vbmi = false;
    bool avx512vnni = false;
    bool avx512vpopcntdq = false;
    bool avx512bf16 = false;
};

CpuFeatures detect_cpu_features();
int logical_cpu_count();

// Lists files in a directory matching a suffix (sorted lexicographically).
std::vector<std::string> list_files_with_suffix(const std::string& dir, const std::string& suffix);
bool is_directory(const std::string& path);

} // namespace dsv41
