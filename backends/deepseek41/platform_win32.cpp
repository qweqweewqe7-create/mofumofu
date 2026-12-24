#ifdef _WIN32

#include "platform.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00 // PrefetchVirtualMemory needs Windows 8+
#endif
#include <windows.h>
#include <intrin.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <malloc.h>
#include <mutex>
#include <thread>

namespace dsv41 {

WinVramBudget::~WinVramBudget() {
    if (adapter_) static_cast<IDXGIAdapter3*>(adapter_)->Release();
}

void WinVramBudget::init(const std::array<char, 8>& luid, unsigned node_mask) {
    if (node_mask == 0) return;
    LUID wanted{};
    static_assert(sizeof(wanted) == sizeof(luid));
    std::memcpy(&wanted, luid.data(), luid.size());
    node_ = std::countr_zero(node_mask);

    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())))) return;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf())); ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc)) || desc.AdapterLuid.LowPart != wanted.LowPart ||
            desc.AdapterLuid.HighPart != wanted.HighPart) continue;
        Microsoft::WRL::ComPtr<IDXGIAdapter3> budget;
        if (SUCCEEDED(adapter.As(&budget))) adapter_ = budget.Detach();
        return;
    }
}

size_t WinVramBudget::available(size_t hip_free, size_t engine_bytes, int gpu_id) {
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (adapter_ && SUCCEEDED(static_cast<IDXGIAdapter3*>(adapter_)->QueryVideoMemoryInfo(
                        node_, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
        const auto available = info.Budget > info.CurrentUsage ? info.Budget - info.CurrentUsage : 0;
        return static_cast<size_t>(std::min<uint64_t>(hip_free, available));
    }
    if (!logged_fallback_) {
        std::fprintf(stderr, "[Engine] GPU %d: DXGI unavailable, using HIP free VRAM and a 15.4 GiB allocation cap\n",
                     gpu_id);
        logged_fallback_ = true;
    }
    constexpr size_t cap = 154ull * (1ull << 30) / 10;
    return engine_bytes < cap ? std::min(hip_free, cap - engine_bytes) : 0;
}

WinVramSnapshot WinVramBudget::snapshot(uint64_t hip_free, uint64_t own_used, int /*device_id*/) const {
    WinVramSnapshot s{};
    s.hip_free = hip_free;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (adapter_ && SUCCEEDED(static_cast<IDXGIAdapter3*>(adapter_)->QueryVideoMemoryInfo(
                        node_, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
        s.dxgi_valid = true;
        s.dxgi_budget = info.Budget;
        s.dxgi_usage = info.CurrentUsage;
        s.dxgi_avail = info.Budget > info.CurrentUsage ? info.Budget - info.CurrentUsage : 0;
        s.effective_avail = std::min<uint64_t>(hip_free, s.dxgi_avail);
        return s;
    }
    constexpr uint64_t cap = 154ull * (1ull << 30) / 10;
    s.effective_avail = own_used < cap ? std::min<uint64_t>(hip_free, cap - own_used) : 0;
    return s;
}

FileHandle::~FileHandle() {
    close();
}

FileHandle::FileHandle(FileHandle&& other) noexcept
    : handle_(other.handle_), mapping_(other.mapping_), mapped_(other.mapped_),
      size_(other.size_), path_(std::move(other.path_)) {
    other.handle_ = nullptr;
    other.mapping_ = nullptr;
    other.mapped_ = nullptr;
    other.size_ = 0;
}

FileHandle& FileHandle::operator=(FileHandle&& other) noexcept {
    if (this != &other) {
        close();
        handle_ = other.handle_;
        mapping_ = other.mapping_;
        mapped_ = other.mapped_;
        size_ = other.size_;
        path_ = std::move(other.path_);
        other.handle_ = nullptr;
        other.mapping_ = nullptr;
        other.mapped_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

bool FileHandle::open_readonly(const std::string& path, std::string* err) {
    close();
    HANDLE h = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        if (err) *err = "CreateFileA failed for '" + path + "' (err=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    LARGE_INTEGER sz {};
    if (!GetFileSizeEx(h, &sz)) {
        if (err) *err = "GetFileSizeEx failed for '" + path + "'";
        CloseHandle(h);
        return false;
    }
    handle_ = h;
    size_ = static_cast<uint64_t>(sz.QuadPart);
    path_ = path;
    return true;
}

bool FileHandle::open_unbuffered_clone(FileHandle& clone, size_t& alignment, std::string* err) const {
    FileHandle reopened;
    reopened.path_ = path_;
    HANDLE h = ReOpenFile(static_cast<HANDLE>(handle_), GENERIC_READ,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD code = GetLastError();
        if (err) *err = "ReOpenFile for unbuffered I/O failed on '" + path_ +
                        "' (err=" + std::to_string(code) + ")";
        return false;
    }
    reopened.handle_ = h;
    reopened.size_ = size_;
    FILE_STORAGE_INFO storage{};
    alignment = 4096;
    if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage))) {
        alignment = std::bit_ceil(std::max({alignment, size_t{storage.LogicalBytesPerSector},
                                           size_t{storage.PhysicalBytesPerSectorForAtomicity}}));
    }
    clone = std::move(reopened);
    return true;
}

bool FileHandle::open_overlapped_clone(FileHandle& clone, std::string* err) const {
    if (!handle_) {
        if (err) *err = "open_overlapped_clone on closed FileHandle";
        return false;
    }
    FileHandle reopened;
    reopened.path_ = path_;
    // Buffered on purpose (no FILE_FLAG_NO_BUFFERING): OS file cache hits complete synchronously.
    HANDLE h = ReOpenFile(static_cast<HANDLE>(handle_), GENERIC_READ,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD code = GetLastError();
        if (err) *err = "ReOpenFile for overlapped I/O failed on '" + path_ + "' (err=" + std::to_string(code) + ")";
        return false;
    }
    reopened.handle_ = h;
    reopened.size_ = size_;
    clone = std::move(reopened);
    return true;
}

namespace {

constexpr int kMaxOverlappedQd = 32;  // <= MAXIMUM_WAIT_OBJECTS

// Manual-reset events of pread_batch_overlapped, created lazily per calling thread and reused by every
// batch on it (ReadFile resets a slot's event when it starts); closed when the thread exits.
struct OverlappedEventPool {
    HANDLE ev[kMaxOverlappedQd] = {};
    ~OverlappedEventPool() {
        for (HANDLE h : ev) {
            if (h) CloseHandle(h);
        }
    }
    bool ensure(int n, std::string* err) {
        for (int i = 0; i < n; ++i) {
            if (ev[i]) continue;
            ev[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            if (!ev[i]) {
                if (err) *err = "CreateEventA for overlapped read failed (err=" + std::to_string(GetLastError()) + ")";
                return false;
            }
        }
        return true;
    }
};

thread_local OverlappedEventPool t_overlapped_events;

} // namespace

bool FileHandle::pread_batch_overlapped(const OverlappedReadReq* reqs, size_t count, int max_qd,
                                        std::string* err) const {
    if (!handle_) {
        if (err) *err = "overlapped read on closed FileHandle";
        return false;
    }
    if (count == 0) return true;
    if (!reqs) {
        if (err) *err = "overlapped read without requests";
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (reqs[i].nbytes && !reqs[i].dst) {
            if (err) *err = "overlapped read request without a destination";
            return false;
        }
    }
    const int qd = static_cast<int>(std::min<size_t>(static_cast<size_t>(std::clamp(max_qd, 1, kMaxOverlappedQd)), count));
    auto& pool = t_overlapped_events;
    if (!pool.ensure(qd, err)) return false;
    HANDLE h = static_cast<HANDLE>(handle_);

    struct Slot {
        OVERLAPPED ov;
        size_t req;
        size_t done;   // bytes of reqs[req] already read
        bool busy;     // a ReadFile on this slot has been issued and not yet reaped
    };
    Slot slots[kMaxOverlappedQd]{};
    size_t next = 0, completed = 0;
    std::string failure;

    // (Re)issues the remaining bytes of slot s's request. Synchronous completion (TRUE) and ERROR_IO_PENDING
    // both leave the read to be reaped through the slot's event, which the system signals on completion.
    const auto issue = [&](int s) -> bool {
        Slot& sl = slots[s];
        const OverlappedReadReq& r = reqs[sl.req];
        const uint64_t off = r.offset + sl.done;
        sl.ov = {};
        sl.ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
        sl.ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        sl.ov.hEvent = pool.ev[s];
        ResetEvent(pool.ev[s]);
        const DWORD n = static_cast<DWORD>(std::min<size_t>(r.nbytes - sl.done, size_t{1} << 30));
        sl.busy = false;
        if (!ReadFile(h, static_cast<uint8_t*>(r.dst) + sl.done, n, nullptr, &sl.ov)) {
            const DWORD code = GetLastError();
            if (code != ERROR_IO_PENDING) {
                failure = "overlapped ReadFile failed on '" + path_ + "' at offset " + std::to_string(off) +
                          " (err=" + std::to_string(code) + ")";
                return false;
            }
        }
        sl.busy = true;
        return true;
    };
    // Starts the next non-empty request on slot s (the slot stays idle when none is left).
    const auto start_next = [&](int s) -> bool {
        while (next < count && reqs[next].nbytes == 0) {
            ++next;
            ++completed;
        }
        if (next >= count) return true;
        slots[s].req = next++;
        slots[s].done = 0;
        return issue(s);
    };

    bool ok = true;
    for (int s = 0; s < qd && ok; ++s) ok = start_next(s);
    HANDLE wait_ev[kMaxOverlappedQd];
    int wait_slot[kMaxOverlappedQd];
    while (ok && completed < count) {
        int n_wait = 0;
        for (int s = 0; s < qd; ++s) {
            if (!slots[s].busy) continue;
            wait_ev[n_wait] = pool.ev[s];
            wait_slot[n_wait++] = s;
        }
        if (n_wait == 0) {
            failure = "overlapped read scheduler stalled on '" + path_ + "'";
            ok = false;
            break;
        }
        const DWORD w = WaitForMultipleObjects(static_cast<DWORD>(n_wait), wait_ev, FALSE, INFINITE);
        if (w >= WAIT_OBJECT_0 + static_cast<DWORD>(n_wait)) {
            failure = "WaitForMultipleObjects failed on '" + path_ + "' (ret=" + std::to_string(w) +
                      ", err=" + std::to_string(GetLastError()) + ")";
            ok = false;
            break;
        }
        const int s = wait_slot[w - WAIT_OBJECT_0];
        Slot& sl = slots[s];
        DWORD got = 0;
        // The event is signaled, so this returns at once.
        const BOOL done = GetOverlappedResult(h, &sl.ov, &got, TRUE);
        sl.busy = false;
        if (!done) {
            const DWORD code = GetLastError();
            const uint64_t off = reqs[sl.req].offset + sl.done;
            failure = code == ERROR_HANDLE_EOF
                          ? "unexpected EOF on '" + path_ + "' at offset " + std::to_string(off)
                          : "overlapped read failed on '" + path_ + "' at offset " + std::to_string(off) +
                                " (err=" + std::to_string(code) + ")";
            ok = false;
            break;
        }
        if (got == 0) {
            failure = "unexpected EOF on '" + path_ + "' at offset " + std::to_string(reqs[sl.req].offset + sl.done);
            ok = false;
            break;
        }
        sl.done += got;
        if (sl.done < reqs[sl.req].nbytes) {
            ok = issue(s);  // short read: continue the same request
            continue;
        }
        ++completed;
        ok = start_next(s);
    }
    if (!ok) {
        // Destinations and OVERLAPPED structs must outlive every issued read: cancel and reap them.
        for (int s = 0; s < qd; ++s) {
            if (!slots[s].busy) continue;
            (void)CancelIoEx(h, &slots[s].ov);
            DWORD got = 0;
            (void)GetOverlappedResult(h, &slots[s].ov, &got, TRUE);
            slots[s].busy = false;
        }
        if (err) *err = failure;
        return false;
    }
    return true;
}

void FileHandle::close() {
    if (mapped_) {
        UnmapViewOfFile(mapped_);
        mapped_ = nullptr;
    }
    if (mapping_) {
        CloseHandle(static_cast<HANDLE>(mapping_));
        mapping_ = nullptr;
    }
    if (handle_) {
        CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
    size_ = 0;
    path_.clear();
}

const uint8_t* FileHandle::map_readonly(std::string* err) {
    if (mapped_) return mapped_;
    if (!handle_ || size_ == 0) {
        if (err) *err = "map_readonly on closed or empty file";
        return nullptr;
    }
    HANDLE m = CreateFileMappingA(static_cast<HANDLE>(handle_), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) {
        if (err) *err = "CreateFileMappingA failed for '" + path_ + "' (err=" + std::to_string(GetLastError()) + ")";
        return nullptr;
    }
    void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) {
        if (err) *err = "MapViewOfFile failed for '" + path_ + "' (err=" + std::to_string(GetLastError()) + ")";
        CloseHandle(m);
        return nullptr;
    }
    mapping_ = m;
    mapped_ = static_cast<uint8_t*>(p);
    return mapped_;
}

bool FileHandle::warm_range(uint64_t offset, size_t nbytes, void* /*scratch*/, size_t scratch_bytes) const {
    if (!mapped_ || nbytes == 0) return false;
    // Windows 8+: PrefetchVirtualMemory pulls pages into the OS standby/file cache, but does not
    // populate this process's 4 KiB PTEs. When scratch_bytes > 0 (hot budget), touch one byte per
    // 4 KiB page so decode avoids soft faults; beyond the budget, skip PTE touches to prevent
    // Windows from triggering a multi-second working-set trim storm.
    WIN32_MEMORY_RANGE_ENTRY e;
    e.VirtualAddress = const_cast<uint8_t*>(mapped_ + offset);
    e.NumberOfBytes = nbytes;
    if (!PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0)) return false;
    const uint8_t* p = mapped_ + offset;
    uint32_t acc = 0;
    if (scratch_bytes > 0) {
        for (size_t i = 0; i < nbytes; i += 4096) acc += p[i];
    }
    acc += p[nbytes - 1];
    volatile uint32_t sink = acc;
    (void)sink;
    return true;
}

bool FileHandle::is_open() const {
    return handle_ != nullptr;
}

bool FileHandle::pread_all(uint64_t offset, void* dst, size_t nbytes, std::string* err) const {
    if (!handle_) {
        if (err) *err = "pread on closed FileHandle";
        return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        uint64_t cur = offset + done;
        DWORD chunk = static_cast<DWORD>(std::min<size_t>(nbytes - done, 1u << 30));
        OVERLAPPED ov {};
        ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
        DWORD got = 0;
        if (!ReadFile(static_cast<HANDLE>(handle_), out + done, chunk, &got, &ov)) {
            if (err) *err = "ReadFile failed on '" + path_ + "' (err=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        if (got == 0) {
            if (err) *err = "unexpected EOF on '" + path_ + "' at offset " + std::to_string(cur);
            return false;
        }
        done += got;
    }
    return true;
}

void* aligned_alloc_bytes(size_t alignment, size_t size, bool /*hugepage_hint*/) {
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    return _aligned_malloc(size == 0 ? alignment : size, alignment);
}

void aligned_free_bytes(void* ptr) {
    _aligned_free(ptr);
}

namespace os {

LargePageAlloc alloc_large_pages_or_4k(size_t bytes, size_t max_bytes, bool prefer_large) {
    if (bytes == 0) return {};
    const size_t cap = max_bytes ? max_bytes : std::numeric_limits<size_t>::max();
    const auto rounded_bytes = [=](size_t page) {
        return bytes <= cap - cap % page ? ((bytes - 1) / page + 1) * page : size_t{0};
    };

    if (prefer_large) {
        static std::once_flag privilege_once;
        static bool enabled = false;
        std::call_once(privilege_once, [] {
            HANDLE token = nullptr;
            if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) return;
            TOKEN_PRIVILEGES privilege{};
            if (LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &privilege.Privileges[0].Luid)) {
                privilege.PrivilegeCount = 1;
                privilege.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
                enabled = AdjustTokenPrivileges(token, FALSE, &privilege, 0, nullptr, nullptr) != 0 &&
                          GetLastError() == ERROR_SUCCESS;
            }
            CloseHandle(token);
        });

        const size_t page = GetLargePageMinimum();
        if (enabled && page > 0) {
            const size_t rounded = rounded_bytes(page);
            if (rounded > 0) {
                void* p = VirtualAlloc(nullptr, rounded, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
                if (p) return {p, rounded, page, true};
            }
        }
    }

    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const size_t rounded = rounded_bytes(info.dwPageSize);
    if (rounded == 0) return {};
    void* p = VirtualAlloc(nullptr, rounded, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    return p ? LargePageAlloc{p, rounded, info.dwPageSize, false} : LargePageAlloc{};
}

void free_large_pages(const LargePageAlloc& alloc) {
    if (alloc.ptr) VirtualFree(alloc.ptr, 0, MEM_RELEASE);
}

} // namespace os

double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

CpuFeatures detect_cpu_features() {
    CpuFeatures f {};
    int regs[4] = {};
    __cpuid(regs, 1);
    f.fma = (regs[2] & (1 << 12)) != 0;
    __cpuidex(regs, 7, 0);
    f.avx2            = (regs[1] & (1 << 5))  != 0;
    f.avx512f         = (regs[1] & (1 << 16)) != 0;
    f.avx512dq        = (regs[1] & (1 << 17)) != 0;
    f.avx512bw        = (regs[1] & (1 << 30)) != 0;
    f.avx512vl        = (regs[1] & (1 << 31)) != 0;
    f.avx512vbmi      = (regs[2] & (1 << 1))  != 0;
    f.avx512vnni      = (regs[2] & (1 << 11)) != 0;
    f.avx512vpopcntdq = (regs[2] & (1 << 14)) != 0;
    __cpuidex(regs, 7, 1);
    f.avx512bf16      = (regs[0] & (1 << 5))  != 0;
    return f;
}

int logical_cpu_count() {
    unsigned n = std::thread::hardware_concurrency();
    return n ? static_cast<int>(n) : 1;
}

bool is_directory(const std::string& path) {
    DWORD attr = GetFileAttributesA(path.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

std::vector<std::string> list_files_with_suffix(const std::string& dir, const std::string& suffix) {
    std::vector<std::string> out;
    std::string pattern = dir;
    if (!pattern.empty() && pattern.back() != '\\' && pattern.back() != '/') pattern.push_back('\\');
    pattern += "*" + suffix;
    WIN32_FIND_DATAA fd {};
    HANDLE h = FindFirstFileA(pattern.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        std::string full = dir;
        if (!full.empty() && full.back() != '\\' && full.back() != '/') full.push_back('\\');
        full += fd.cFileName;
        out.push_back(std::move(full));
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace dsv41

#endif // _WIN32
