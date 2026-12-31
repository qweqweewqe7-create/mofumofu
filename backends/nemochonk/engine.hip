#include "backend.hpp"
#include "config.hpp"
#include "cpu_pool.hpp"
#include "kernels.hpp"
#include "mxfp4_cpu.hpp"
#include "block_experts.hpp"
#include "dense_blocks.hpp"
#include "readable.hpp"
#include <rdna4/kernels/gguf_rows.hpp>
#include "prefill_policy.hpp"
#include "decode_policy.hpp"
#include "dflash_kernels.hpp"
#include "../generic/kernels.hpp"
#include "expert_mover.hpp"
#include "expert_use.hpp"
#include "host_pages.hpp"
#include "topk_select.hpp"
#include "transfer_tune.hpp"
#include "../gemma4/gguf.hpp"

#include <rdna4/autotuner.hpp>
#include <rdna4/hardware.hpp>
#include <rdna4/load_phases.hpp>
#include <rdna4/prefix_cache.hpp>
#include <rdna4/speculative.hpp>

#include <hip/hip_runtime.h>
#include <rdna4/runtime/autotune_timer.hpp>
#include <rdna4/runtime/device_clear.hpp>
#include <rdna4/runtime/file_pages.hpp>
#include <rdna4/runtime/image_batch.hpp>
#include <rdna4/runtime/stream_done.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <charconv>
#include <exception>
#include <fstream>
#include <functional>
#include <sstream>
#include <memory>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <type_traits>
#include <variant>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#else
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nc {
namespace {

using rdna4::Bytes;
using rdna4::MiB;

struct HipFailure : std::runtime_error {
    hipError_t code;
    HipFailure(hipError_t err, const char* op)
        : std::runtime_error(std::string("NemoChonk ") + op + ": " + hipGetErrorString(err)), code(err) {}
};

void hip_require(hipError_t err, const char* op) {
    if (err != hipSuccess) throw HipFailure(err, op);
}

using ProfileClock = std::chrono::steady_clock;

double profile_ms(ProfileClock::duration elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

struct MoeSample {
    ProfileClock::time_point start, cpu_done, peer_done, host_join, stream_start;
    hipEvent_t local_done = nullptr, stream_done = nullptr;
};

// Keep timed events alive until the end of the forward, including when the host
// reuses staging slots. Each interval stays on its GPU0 compute or copy stream.
class ForwardEvents {
public:
    explicit ForwardEvents(int n_layers) : moe(n_layers) { stats.layers.resize(n_layers); }
    ~ForwardEvents() {
        for (auto event : events_) (void)hipEventDestroy(event);
    }

    void begin(hipStream_t stream) {
        used_ = 0;
        intervals_.clear();
        std::fill(moe.begin(), moe.end(), MoeSample{});
        NemoProfiler::clear(stats);
        origin_ = record(stream);
        (void)hipStreamQuery(stream);
        hipError_t status;
        while ((status = hipEventQuery(origin_)) == hipErrorNotReady) _mm_pause();
        hip_require(status, "profile clock origin");
        // Host observation of the origin anchors GPU0 offsets to the CPU/peer
        // clock. Device-only intervals below need no clock alignment.
        origin_host_ = ProfileClock::now();
    }

    hipEvent_t record(hipStream_t stream) {
        if (used_ == events_.size()) {
            events_.push_back(nullptr);
            const auto status = hipEventCreate(&events_.back());
            if (status != hipSuccess) {
                events_.pop_back();
                hip_require(status, "create profile event");
            }
        }
        const auto event = events_[used_++];
        hip_require(hipEventRecord(event, stream), "record profile event");
        return event;
    }

    void sum(hipEvent_t first, hipEvent_t last, double& total) {
        intervals_.push_back({first, last, &total});
    }

    static double elapsed(hipEvent_t first, hipEvent_t last) {
        float ms = 0;
        auto status = hipEventElapsedTime(&ms, first, last);
        if (status == hipErrorNotReady) { // The host can be ahead of the last marker of a stream.
            hip_require(hipEventSynchronize(first), "wait for profile event");
            hip_require(hipEventSynchronize(last), "wait for profile event");
            status = hipEventElapsedTime(&ms, first, last);
        }
        hip_require(status, "read profile events");
        return ms;
    }

    ProfileClock::time_point host_time(hipEvent_t event) const {
        const std::chrono::duration<double, std::milli> offset(elapsed(origin_, event));
        return origin_host_ + std::chrono::duration_cast<ProfileClock::duration>(offset);
    }

    void collect() const {
        for (const auto& i : intervals_) *i.total += elapsed(i.first, i.last);
    }

    std::vector<MoeSample> moe;
    ClassProfile stats;

private:
    struct Interval {
        hipEvent_t first, last;
        double* total;
    };
    std::vector<hipEvent_t> events_;
    std::vector<Interval> intervals_;
    std::size_t used_ = 0;
    hipEvent_t origin_ = nullptr;
    ProfileClock::time_point origin_host_;
};

// The persistent kernel cannot insert an event per command. Observe the same
// mapped doorbell independently so a CPU-heavy layer does not hide peer completion.
class PeerProfileWatch {
public:
    explicit PeerProfileWatch(PeerDoorbell* db) : worker_([this, db] {
        for (;;) {
            seq_.wait(0, std::memory_order_acquire);
            const int seq = seq_.load(std::memory_order_acquire);
            if (seq < 0) return;
            while (!cancel_.load(std::memory_order_acquire)) {
                if (std::atomic_ref<int32_t>(db->done_seq).load(std::memory_order_acquire) >= seq) {
                    done_ = ProfileClock::now();
                    break;
                }
                _mm_pause();
            }
            seq_.store(0, std::memory_order_release);
            seq_.notify_one();
        }
    }) {}

    ~PeerProfileWatch() {
        finish();
        seq_.store(-1, std::memory_order_release);
        seq_.notify_one();
        worker_.join();
    }

    void arm(int seq) {
        finish(); // also handles a previous round interrupted by an exception
        done_ = {};
        cancel_.store(false, std::memory_order_relaxed);
        seq_.store(seq, std::memory_order_release);
        seq_.notify_one();
    }

    ProfileClock::time_point finish() {
        cancel_.store(true, std::memory_order_release);
        int seq = seq_.load(std::memory_order_acquire);
        while (seq > 0) {
            seq_.wait(seq, std::memory_order_acquire);
            seq = seq_.load(std::memory_order_acquire);
        }
        return done_;
    }

private:
    std::atomic<int> seq_{0};
    std::atomic<bool> cancel_{false};
    ProfileClock::time_point done_{};
    std::thread worker_;
};

void require(bool ok, std::string_view msg) {
    if (!ok) throw std::runtime_error("NemoChonk: " + std::string(msg));
}

// Limit total Nemo-owned pins across models and sessions on stock WDDM.
struct PinLedger {
    std::mutex mutex;
    std::unordered_map<void*, size_t> allocations;
    size_t owned = 0;
};

static PinLedger& pin_ledger() {
    static PinLedger ledger;
    return ledger;
}

static size_t configured_pin_limit() {
    static const size_t bytes = [] {
        size_t mib = 0;
        if (const char* v = std::getenv("MOFU_NEMO_PIN_MIB")) {
            const char* end = v + std::strlen(v);
            const auto result = std::from_chars(v, end, mib);
            require(result.ec == std::errc{} && result.ptr == end &&
                    mib <= (std::numeric_limits<size_t>::max)() / MiB, "invalid MOFU_NEMO_PIN_MIB");
        }
        return mib ? mib * MiB : 2 * MiB * 1024;
    }();
    return bytes;
}

// Of the planned pinned memory for experts. MOFU_NEMO_PIN_MIB caps all pins, and the staging buffers go first.
static size_t pinned_expert_budget(size_t planned, size_t record) {
    if (env_long("MOFU_NEMO_PIN_ARENA", 1, 0, 1) == 0) return 0;
    const char* cap = std::getenv("MOFU_NEMO_PIN_MIB");
    return pin_budget(planned, cap && *cap ? configured_pin_limit() : 0, 2 * MiB * 1024, record);
}

static hipError_t nemo_host_malloc(void** ptr, size_t bytes, unsigned flags = 0, bool optional = false) {
    auto& ledger = pin_ledger();
    std::lock_guard lock(ledger.mutex);
    size_t cap = std::min<size_t>(2 * MiB * 1024, configured_pin_limit());
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        cap = std::min<size_t>(cap, status.ullTotalPhys / 32);
        const size_t headroom = std::max<size_t>(4 * MiB * 1024, status.ullTotalPhys / 8);
        if (optional && (status.ullAvailPhys <= headroom || bytes > status.ullAvailPhys - headroom))
            return hipErrorOutOfMemory;
    } else {
        cap = std::min<size_t>(cap, MiB * 1024);
    }
#else
    auto read_meminfo = [](size_t& total, size_t& avail) -> bool {
        std::ifstream in("/proc/meminfo");
        if (!in) return false;
        size_t mem_free = 0, buffers = 0, cached = 0;
        bool has_avail = false;
        std::string line;
        while (std::getline(in, line)) {
            const auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            const std::string_view key(line.data(), colon);
            size_t pos = colon + 1;
            while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
            unsigned long long kib = 0;
            if (std::sscanf(line.c_str() + pos, "%llu", &kib) != 1) continue;
            const size_t b = size_t(kib) * 1024u;
            if (key == "MemTotal") total = b;
            else if (key == "MemAvailable") { avail = b; has_avail = true; }
            else if (key == "MemFree") mem_free = b;
            else if (key == "Buffers") buffers = b;
            else if (key == "Cached") cached = b;
        }
        if (!has_avail) avail = mem_free + buffers + cached;
        return total > 0;
    };
    size_t total_ram = 0, avail_ram = 0;
    if (read_meminfo(total_ram, avail_ram)) {
        cap = std::min<size_t>(cap, total_ram / 32);
        const size_t headroom = std::max<size_t>(4 * MiB * 1024, total_ram / 8);
        if (optional && (avail_ram <= headroom || bytes > avail_ram - headroom))
            return hipErrorOutOfMemory;
    } else {
        cap = std::min<size_t>(cap, MiB * 1024);
    }
#endif
    if (ledger.owned > cap || bytes > cap - ledger.owned) return hipErrorOutOfMemory;
    const auto result = hipHostMalloc(ptr, bytes, flags);
    if (result == hipSuccess) {
        try {
            ledger.allocations.emplace(*ptr, bytes);
            ledger.owned += bytes;
        } catch (...) {
            (void)hipHostFree(*ptr);
            *ptr = nullptr;
            throw;
        }
    }
    return result;
}

static hipError_t nemo_host_free(void* ptr) {
    auto& ledger = pin_ledger();
    std::lock_guard lock(ledger.mutex);
    const auto result = hipHostFree(ptr);
    if (result == hipSuccess) {
        const auto it = ledger.allocations.find(ptr);
        if (it != ledger.allocations.end()) {
            ledger.owned -= it->second;
            ledger.allocations.erase(it);
        }
    }
    return result;
}

static size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

static size_t host_page_size() {
    static const size_t page = [] {
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return size_t(info.dwPageSize);
#else
        return size_t(sysconf(_SC_PAGESIZE));
#endif
    }();
    return page;
}

// Gives up the mapped pages that lie wholly inside one range without allocating. See host_pages.hpp.
static void release_whole_page_range(const void* ptr, size_t bytes) noexcept {
    const auto r = whole_page_range(reinterpret_cast<uintptr_t>(ptr), bytes, host_page_size());
    if (r.end > r.begin) rdna4::runtime::release_pages(reinterpret_cast<const void*>(r.begin), size_t(r.end - r.begin));
}

// Gives up the mapped pages that lie wholly inside the ranges. See host_pages.hpp.
static void release_whole_pages(std::vector<HostRange> ranges) {
    for (const auto& r : whole_pages(std::move(ranges), host_page_size()))
        rdna4::runtime::release_pages(reinterpret_cast<const void*>(r.begin), size_t(r.end - r.begin));
}

// Read-only memory-mapped GGUF shard (zero-copy for 41.5 GiB MXFP4 experts + 1.5 GiB token_embd)
struct MappedFile {
    const uint8_t * base = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE hfile = INVALID_HANDLE_VALUE;
    HANDLE hmap = nullptr;
#else
    int fd = -1;
#endif

    MappedFile() = default;
    ~MappedFile() { close(); }
    MappedFile(const MappedFile &) = delete;
    MappedFile & operator=(const MappedFile &) = delete;
    MappedFile(MappedFile && o) noexcept : base(o.base), size(o.size)
#ifdef _WIN32
        , hfile(o.hfile), hmap(o.hmap)
#else
        , fd(o.fd)
#endif
    {
        o.base = nullptr; o.size = 0;
#ifdef _WIN32
        o.hfile = INVALID_HANDLE_VALUE; o.hmap = nullptr;
#else
        o.fd = -1;
#endif
    }

    void open(const std::filesystem::path & p) {
        close();
#ifdef _WIN32
        hfile = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        require(hfile != INVALID_HANDLE_VALUE, "failed to open shard: " + p.string());
        LARGE_INTEGER li{};
        require(GetFileSizeEx(hfile, &li) != 0 && li.QuadPart > 0, "empty shard: " + p.string());
        size = static_cast<size_t>(li.QuadPart);
        hmap = CreateFileMappingW(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        require(hmap != nullptr, "CreateFileMapping failed: " + p.string());
        void * view = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
        require(view != nullptr, "MapViewOfFile failed: " + p.string());
        base = static_cast<const uint8_t *>(view);
#else
        fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "failed to open shard: " + p.string());
        struct stat st{};
        require(::fstat(fd, &st) == 0 && st.st_size > 0, "empty shard: " + p.string());
        size = static_cast<size_t>(st.st_size);
        void * view = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        require(view != MAP_FAILED, "mmap failed: " + p.string());
        // No MADV_RANDOM: it turns off readahead, and an expert is a contiguous 3.3 MB read. From a cold
        // page cache that took 4 KiB per fault (load 54 s -> 9.4 s, 2K prompt 66 -> 435 tok/s without it).
        base = static_cast<const uint8_t *>(view);
#endif
    }

    void close() {
#ifdef _WIN32
        if (base) { UnmapViewOfFile(base); base = nullptr; }
        if (hmap) { CloseHandle(hmap); hmap = nullptr; }
        if (hfile != INVALID_HANDLE_VALUE) { CloseHandle(hfile); hfile = INVALID_HANDLE_VALUE; }
#else
        if (base) { ::munmap(const_cast<uint8_t *>(base), size); base = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        size = 0;
    }
};

struct DevBuf {
    void * ptr = nullptr;
    int dev = -1;
    size_t bytes = 0;

    DevBuf() = default;
    ~DevBuf() { release(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    DevBuf(DevBuf && o) noexcept : ptr(o.ptr), dev(o.dev), bytes(o.bytes) {
        o.ptr = nullptr; o.dev = -1; o.bytes = 0;
    }
    DevBuf & operator=(DevBuf && o) noexcept {
        if (this != &o) { release(); ptr = o.ptr; dev = o.dev; bytes = o.bytes; o.ptr = nullptr; o.dev = -1; o.bytes = 0; }
        return *this;
    }

    void alloc(int device, size_t nbytes) {
        release();
        if (!nbytes) return;
        hip_require(hipSetDevice(device), "set device");
        hip_require(hipMalloc(&ptr, nbytes), "hipMalloc");
        dev = device;
        bytes = nbytes;
    }

    void release() {
        if (ptr) {
            (void)hipSetDevice(dev);
            (void)hipFree(ptr);
            ptr = nullptr; dev = -1; bytes = 0;
        }
    }
};

struct LayerWeights {
    // Hyper-Connections & Norms (F32 on GPU 0)
    float * attn_norm = nullptr;
    float * hc_attn_read = nullptr;
    float * hc_attn_mix = nullptr;
    float * hc_attn_write = nullptr;

    // Recurrent GDP/SSM weights (GPU 0)
    DenseView wq;
    DenseView wk;
    DenseView wv;
    DenseView wo;
    DenseView wg;
    uint16_t * ssm_alpha = nullptr;// BF16
    uint16_t * ssm_beta = nullptr; // BF16
    float * ssm_conv1d = nullptr;  // F32
    float * ssm_a = nullptr;       // F32
    float * ssm_dt_b = nullptr;    // F32
    float * ssm_norm = nullptr;    // F32

    // Sparse-Indexer MQA weights (GPU 0)
    float * idx_q_norm = nullptr;
    float * idx_q_norm_b = nullptr;
    float * idx_k_norm = nullptr;
    float * idx_k_norm_b = nullptr;
    uint16_t * idx_attn_q_b = nullptr; // BF16 [512, 3072]
    uint16_t * idx_attn_k = nullptr;   // BF16 [128, 3072]
    float * idx_proj = nullptr;        // F32 [4, 3072]

    // FFN / MoE weights (GPU 0)
    float * ffn_norm = nullptr;
    float * hc_ffn_read = nullptr;
    float * hc_ffn_mix = nullptr;
    float * hc_ffn_write = nullptr;

    // Dense FFN (layers 0, 1, 38, 39)
    DenseView ffn_up;
    DenseView ffn_down;

    // MoE dense components (28 layers, GPU 0)
    float * hc_moe_read = nullptr;
    float * ffn_pre_exp_norm = nullptr;
    float * ffn_gate_inp = nullptr;    // F32 [512, 3072]
    float * ffn_exp_probs_b = nullptr; // F32 [512]
    DenseView ffn_latent_down;
    DenseView ffn_latent_up;
    float * ffn_routed_norm = nullptr;    // F32 [768]
    DenseView ffn_up_shexp;
    DenseView ffn_down_shexp;

    // Routed MXFP4 experts (mmap host pointers -> zero copy!)
    const block_mxfp4 * host_up_exps = nullptr;   // [512, 4096, 768/32]
    const block_mxfp4 * host_down_exps = nullptr; // [512, 768, 4096/32]
    // The same matrices as bytes: those of expert e start at e * up_each and e * down_each. Not of MXFP4 blocks if
    // ModelState::block_experts is set, and then only the block kernels run them.
    const uint8_t *raw_up = nullptr, *raw_down = nullptr;
    size_t up_each = 0, down_each = 0;
    BlockRecord block;
    // Pinned copies [512] of whole experts, null where there is none: up, then down from pinned_down_at on.
    const std::atomic<const uint8_t *> * pinned = nullptr;
    size_t pinned_down_at = 0;
    const uint8_t * pinned_exp(size_t e) const { return pinned ? pinned[e].load(std::memory_order_acquire) : nullptr; }
    const block_mxfp4 * up_exp(size_t e, size_t blocks) const {
        const auto* p = pinned_exp(e);
        return p ? reinterpret_cast<const block_mxfp4*>(p) : host_up_exps + e * blocks;
    }
    const block_mxfp4 * down_exp(size_t e, size_t blocks) const {
        const auto* p = pinned_exp(e);
        return p ? reinterpret_cast<const block_mxfp4*>(p + pinned_down_at) : host_down_exps + e * blocks;
    }
};

// Pinned copies of experts as they are in the file, so that a GPU reads them without a detour. Windows needs seconds to pin tens of
// GiB, so threads of its own make them while steps run, and an expert counts once its copy is complete. Copies stay until the end.
// The pieces are not part of the pin ledger: the planner sets their size.
class PinnedExperts {
public:
    using Copy = std::function<void(int, uint8_t*)>; // Writes the record of an expert.
    using Pinned = std::function<void(int)>;         // After its copy counts: gives up the mapped pages of an expert.
    // Gives up the mapped pages that load() left in RAM for unclaimed experts (claimed[id] == 0). Once when RAM runs short,
    // and at the end if pinning stopped early.
    using Spare = std::function<void(const std::atomic<uint8_t>*)>;

    explicit PinnedExperts(size_t experts) : at_(experts), claimed_(experts) {}
    PinnedExperts(const PinnedExperts&) = delete;
    PinnedExperts& operator=(const PinnedExperts&) = delete;
    ~PinnedExperts() {
        stop_ = true;
        paused_.store(0, std::memory_order_release);
        paused_.notify_all();
        threads_.clear();
        for (auto* p : pieces_) (void)hipHostFree(p);
    }
    const std::atomic<const uint8_t*>* layer(size_t first) const { return at_.data() + first; }

    void pause() noexcept { paused_.fetch_add(1, std::memory_order_seq_cst); }
    void resume() noexcept {
        if (paused_.fetch_sub(1, std::memory_order_acq_rel) == 1) paused_.notify_all();
    }
    // pause(), then wait until no thread is inside a copy or the allocation of a piece: nothing of the background work runs
    // from here to resume().
    void pause_and_drain() noexcept {
        pause();
        for (int n = busy_.load(std::memory_order_seq_cst); n > 0; n = busy_.load(std::memory_order_seq_cst)) busy_.wait(n, std::memory_order_seq_cst);
    }
    struct PauseGuard {
        PinnedExperts* p = nullptr;
        explicit PauseGuard(PinnedExperts* pe) noexcept : p(pe) { if (p) p->pause(); }
        // drain: as pause_and_drain().
        PauseGuard(PinnedExperts* pe, bool drain) noexcept : p(pe) {
            if (p && drain) p->pause_and_drain();
            else if (p) p->pause();
        }
        ~PauseGuard() { if (p) p->resume(); }
        PauseGuard(const PauseGuard&) = delete;
        PauseGuard& operator=(const PauseGuard&) = delete;
    };

    // Copies the first of `ids`, as many as fit into `budget` and as the system allows.
    void start(int device, std::vector<int> ids, size_t record, size_t budget, Copy copy, Pinned pinned, Spare spare) {
        routed_ = ids.size();
        ids.resize(std::min(ids.size(), budget / record));
        ids_ = std::move(ids);
        record_ = record;
        copy_ = std::move(copy);
        pinned_ = std::move(pinned);
        spare_ = std::move(spare);
        pieces_.reserve(ids_.size() / ((kPiece - kGap) / record_) + 1);
        begin_ = ProfileClock::now();
        working_ = kThreads;
        for (int i = 0; i < kThreads; ++i) threads_.emplace_back([this, device] { run(device); });
    }

private:
    static constexpr int kThreads = 4;
    void leave() noexcept {
        if (busy_.fetch_sub(1, std::memory_order_seq_cst) == 1) busy_.notify_all();
    }
    // A copy may not cross pieces, so that records of two pieces must never look adjacent.
    static constexpr size_t kPiece = 256 * MiB, kGap = 4096;

    static HostMemory memory() {
        HostMemory m;
#ifdef _WIN32
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (GlobalMemoryStatusEx(&status)) m = {size_t(status.ullTotalPhys), size_t(status.ullAvailPhys), size_t(status.ullAvailPageFile)};
#else
        std::ifstream in("/proc/meminfo");
        if (in) {
            size_t total_ram = 0, avail_ram = 0, mem_free = 0, buffers = 0, cached = 0;
            bool has_avail = false;
            std::string line;
            while (std::getline(in, line)) {
                const auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                const std::string_view key(line.data(), colon);
                size_t pos = colon + 1;
                while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
                unsigned long long kib = 0;
                if (std::sscanf(line.c_str() + pos, "%llu", &kib) != 1) continue;
                const size_t b = size_t(kib) * 1024u;
                if (key == "MemTotal") total_ram = b;
                else if (key == "MemAvailable") { avail_ram = b; has_avail = true; }
                else if (key == "MemFree") mem_free = b;
                else if (key == "Buffers") buffers = b;
                else if (key == "Cached") cached = b;
            }
            if (!has_avail) avail_ram = mem_free + buffers + cached;
            m = {total_ram, avail_ram, avail_ram}; // MemAvailable already counts clean file pages.
        }
#endif
        return m;
    }
    // How many of the n records of the next piece the system can take. The mapped pages of experts that load() read stay in
    // RAM until their copy exists, so when physical memory (not commit) is short unclaimed ones are given up once and it is
    // measured again. The plan and MOFU_NEMO_PIN_MIB have capped the budget already. Under mutex_.
    size_t fit(size_t n) noexcept {
        auto m = memory();
        if (spare_ && !spared_ && pin_records_fit(m, n, record_, kGap) < n && pin_short_of_ram(m, n, record_, kGap)) {
            spared_ = true;
            spare_(claimed_.data());
            m = memory();
        }
        return pin_records_fit(m, n, record_, kGap);
    }
    void run(int device) noexcept {
        const size_t each = (kPiece - kGap) / record_;
        if (hipSetDevice(device) != hipSuccess) failed_ = true;
        auto wait_unpaused = [&] {
            for (int p = paused_.load(std::memory_order_acquire); p > 0 && !stop_.load(std::memory_order_acquire);
                 p = paused_.load(std::memory_order_acquire)) {
                paused_.wait(p, std::memory_order_acquire);
            }
        };
        // Work that pause_and_drain() waits for: busy_ is raised before paused_ is read again (both sequentially consistent),
        // so either the drain sees this thread busy or this thread sees the pause and steps back.
        auto enter = [&] {
            for (;;) {
                wait_unpaused();
                if (stop_.load(std::memory_order_acquire)) return false;
                busy_.fetch_add(1, std::memory_order_seq_cst);
                if (paused_.load(std::memory_order_seq_cst) == 0) return true;
                leave();
            }
        };
        while (!stop_ && !full_ && !failed_) {
            if (!enter()) break;
            size_t first = 0, n = 0;
            void* piece = nullptr;
            const bool more = [&] { // The next piece, allocated inside enter() / leave() like a copy.
                if (stop_ || full_ || failed_) return false;
                first = next_.fetch_add(each);
                n = first < ids_.size() ? std::min(each, ids_.size() - first) : 0;
                if (!n) return false;
                std::lock_guard lock(mutex_);
                // The plan is older than what other programs have taken since. A smaller piece is the last one.
                const size_t fits = stop_ || full_ || failed_ ? 0 : fit(n);
                if (fits < n) full_ = true;
                n = fits;
                if (!n) return false;
                if (hipHostMalloc(&piece, n * record_ + kGap, hipHostMallocPortable) != hipSuccess) {
                    (void)hipGetLastError();
                    full_ = true;
                    return false;
                }
                pieces_.push_back(piece);
                // Mark this piece's experts claimed under mutex_ so spare_() never trims an expert mid-copy.
                for (size_t i = 0; i < n; ++i) claimed_[size_t(ids_[first + i])].store(1, std::memory_order_release);
                return true;
            }();
            leave();
            if (!more) break;
            for (size_t i = 0; i < n && !stop_; ++i) {
                if (!enter()) break;
                const int id = ids_[first + i];
                auto* to = static_cast<uint8_t*>(piece) + i * record_;
                copy_(id, to);
                // Readers take the copy from here on, so the mapped pages may go.
                at_[size_t(id)].store(to, std::memory_order_release);
                claimed_[size_t(id)].store(2, std::memory_order_release);
                count_.fetch_add(1, std::memory_order_relaxed);
                if (pinned_) pinned_(id);
                leave();
            }
        }
        if (working_.fetch_sub(1) == 1) {
            if (!stop_ && spare_ && count_.load() < routed_) {
                std::lock_guard lock(mutex_);
                spare_(claimed_.data());
            }
            std::fprintf(stderr, "[mofu] nemochonk: %zu of %zu experts in pinned RAM (%.1f GiB, %.1f s in the background)\n", count_.load(),
                         routed_, double(count_ * record_) / double(1024 * MiB), profile_ms(ProfileClock::now() - begin_) * 1e-3);
        }
    }

    std::vector<std::atomic<const uint8_t*>> at_; // [layers * experts]
    std::vector<std::atomic<uint8_t>> claimed_;   // 0 unclaimed, 1 copying, 2 pinned
    std::vector<int> ids_;
    size_t record_ = 0, routed_ = 0;
    Copy copy_;
    ProfileClock::time_point begin_;
    std::atomic<size_t> next_{0}, count_{0};
    std::atomic<int> working_{0}, paused_{0}, busy_{0}; // busy_: threads inside a copy or the allocation of a piece
    std::atomic<bool> stop_{false}, full_{false}, failed_{false}; // stop_: destructor, full_: RAM cap, failed_: device init
    Pinned pinned_;
    Spare spare_;
    bool spared_ = false; // Under mutex_.
    std::mutex mutex_;
    std::vector<void*> pieces_;
    std::vector<std::jthread> threads_;
};

struct ExpertSlotLoc {
    int8_t gpu = -1; // -1 = CPU only, 0 = primary GPU, 1 = secondary GPU
    int32_t slot = -1;
};

enum class BucketMode { Legacy, ScalarOrdered, Bf16, Fp16 };

struct ModelState {
    rdna4::NemoChonkOptions opts;
    NemoConfig cfg;
    std::vector<MappedFile> shards;

    // CPU mmap token_embd [n_vocab, n_embd] in any format with a CPU decoder (BF16 would take 1.50 GiB of VRAM)
    const uint8_t * host_tok_embd = nullptr;
    uint32_t embd_type = 30;
    size_t embd_row = 0;
    void embedding(int32_t token, float* to) const {
        const auto* row = host_tok_embd + size_t(token) * embd_row;
        if (embd_type == 30)
            for (int32_t d = 0; d < cfg.n_embd; ++d) to[d] = bf16_to_f32(reinterpret_cast<const uint16_t*>(row)[d]);
        else (void)rdna4::kernels::decode_row(embd_type, row, to, cfg.n_embd);
    }
    void embedding16(int32_t token, uint16_t* to) const {
        if (embd_type == 30) {
            std::memcpy(to, host_tok_embd + size_t(token) * embd_row, embd_row);
            return;
        }
        std::vector<float> row(size_t(cfg.n_embd));
        embedding(token, row.data());
        for (size_t d = 0; d < row.size(); ++d) to[d] = f32_to_bf16_rne(row[d]);
    }

    // GPU 0 monolithic dense arena
    int dev0 = 0;
    int dev1 = -1; // optional secondary GPU for hot MXFP4 experts
    DevBuf dense_arena;
    float * output_norm = nullptr;
    float * hc_head_read = nullptr;
    DenseView output_w;
    bool exact = false;
    int verify_cap = 1; // widest verification of a session, anchor included (verify_policy.hpp)
    bool kv_q8 = true; // MOFU_NEMO_KV_Q8: Q8_0 MQA K/V caches (0 or MOFU_NEMO_EXACT=1 = FP16)
    BucketMode bucket = BucketMode::Bf16;
    bool stage2 = true;
    DenseKind dense_kind = DenseKind::Q8;
    bool dense_blocks = true; // Those that keeps_blocks() names stay as they are in the file.
    std::vector<LayerWeights> layers;

    // Hot VRAM MXFP4 expert caches on GPU 0 and optional GPU 1
    DevBuf exp_cache_gpu[2];
    int32_t exp_slots[2] = {0, 0};
    size_t up_bytes = 0;
    size_t down_bytes = 0;
    size_t pair_bytes = 0;
    bool block_experts = false; // Some experts are not MXFP4: slots hold records as in the file (block_experts.hpp).
    TransferPlan transfer;      // How prompts stream cold experts (transfer_tune.hpp): set at load, before any session.
    // Flat lookup table [n_layers * n_expert] -> (gpu, slot)
    std::vector<ExpertSlotLoc> exp_table;
    ExpertSlotKind zero_prune = ExpertSlotKind::Dense;
    int zero_min = 256;
    std::vector<ExpertZeroScan> zero_scans;
    std::vector<ExpertSlotLayout> compact_slots[2];
    size_t slot_desc_offset[2]{};

    const Mxfp4CpuOps * cpu_ops = nullptr;
    std::unique_ptr<CpuExpertPool> pool;
    std::mutex session_mutex;
    std::unique_ptr<rdna4::runtime::FrequencyResidencyTracker> frequency;
    std::vector<uint64_t> profile_counts;
    uint8_t* staging = nullptr;
    hipStream_t upload[2]{};
    ExpertSlotLoc pending;
    int incoming = -1;

    // Moves whole experts between RAM and the slots of both GPUs. Pruned slots differ in size and use promote_compact().
    // At most this many a step, by GPU: the second one often sits on a narrow link.
    // The budget of GPU 0 adapts (MoveBudget); kMoves[0] is its most.
    static constexpr int kMoves[2] = {MoveBudget::kLevels[0].moves, 2}, kPromotions = 2, kMovePlaces = 40, kScanSlack = 8;
    static constexpr size_t kMaxFree = 8;
    std::unique_ptr<ExpertUse> use;
    MoveBudget budget;                  // Of GPU 0.
    MoveScan scan;                      // Taken during the LM head, see prepare_moves().
    MoveBudget::Level level{};
    bool level_ready = false;
    std::vector<int> touched;           // Experts whose place changed in move_experts() so far.
    uint8_t* move_staging = nullptr;
    std::vector<uint8_t> moving;
    std::vector<ExpertMove> moves;
    bool promote_hot = true;            // MOFU_NEMO_PROMOTE=0 disables.
    std::vector<int> free_slots;        // Of GPU 1, left by experts that went to GPU 0.
    std::unique_ptr<PinnedExperts> pinned; // Its threads read the weights.
    std::unique_ptr<ExpertMover> mover;    // Its thread reads the rest of this.

    void start_mover() {
        if (nemo_host_malloc(reinterpret_cast<void**>(&move_staging), size_t(kMovePlaces) * pair_bytes, hipHostMallocPortable) != hipSuccess) {
            move_staging = nullptr;
            std::fprintf(stderr, "[mofu] nemochonk: no pinned memory to move experts, they stay where they are\n");
            return;
        }
        use = std::make_unique<ExpertUse>(cfg.n_layers, cfg.n_expert);
        promote_hot = env_long("MOFU_NEMO_PROMOTE", 1, 0, 1) != 0;
        moving.assign(exp_table.size(), 0);
        scan.reserve(exp_table.size());
        touched.reserve(size_t(kMovePlaces) + 2 * (kPromotions + kMoves[1]));
        mover = std::make_unique<ExpertMover>(std::array{dev0, dev1}, move_staging, pair_bytes, kMovePlaces, [this](int id, uint8_t* to) {
            pack_slot(id, to);
        });
    }

    // The weights of an expert as they are in the file.
    void copy_record(const LayerWeights& lw, size_t expert, uint8_t* to) const {
        std::memcpy(to, lw.raw_up + expert * lw.up_each, lw.up_each);
        std::memcpy(to + lw.pinned_down_at, lw.raw_down + expert * lw.down_each, lw.down_each);
    }
    // The weights of an expert as a slot of a GPU holds them.
    void pack_slot(int id, uint8_t* to) const {
        const auto& lw = layers[id / cfg.n_expert];
        const size_t n_blk = size_t(cfg.n_ff_exp[3]) * (cfg.moe_latent_size / QK_MXFP4), expert = size_t(id % cfg.n_expert);
        if (block_experts) {
            if (const auto* p = lw.pinned_exp(expert)) std::memcpy(to, p, lw.block.bytes());
            else copy_record(lw, expert, to);
            return;
        }
        pack_mxfp4_split_plane(to, lw.up_exp(expert, n_blk), n_blk);
        pack_mxfp4_split_plane(to + up_bytes, lw.down_exp(expert, n_blk), n_blk);
    }

    // The mapped pages of an expert's weights, except those it shares with its neighbours, go out of RAM without allocating.
    void release_expert_pages(int id) const noexcept {
        const auto& lw = layers[id / cfg.n_expert];
        const size_t expert = size_t(id % cfg.n_expert);
        release_whole_page_range(lw.raw_up + expert * lw.up_each, lw.up_each);
        release_whole_page_range(lw.raw_down + expert * lw.down_each, lw.down_each);
    }

    // read: the experts whose mapped pages load() read. They stay in RAM until their copy exists, or RAM runs short.
    void pin_experts(std::vector<int> ids, size_t budget, std::vector<int> read) {
        pinned = std::make_unique<PinnedExperts>(exp_table.size());
        for (int il = 0; il < cfg.n_layers; ++il)
            if (cfg.is_moe(il)) layers[il].pinned = pinned->layer(size_t(il) * cfg.n_expert);
        pinned->start(dev0, std::move(ids), pair_bytes, budget, [this](int id, uint8_t* to) {
            copy_record(layers[id / cfg.n_expert], size_t(id % cfg.n_expert), to);
        }, [this](int id) noexcept { release_expert_pages(id); },
        [this, read = std::move(read)](const std::atomic<uint8_t>* claimed) noexcept {
            for (const int id : read)
                if (claimed[size_t(id)].load(std::memory_order_acquire) == 0 &&
                    !layers[id / cfg.n_expert].pinned_exp(size_t(id % cfg.n_expert)))
                    release_expert_pages(id);
        });
    }

    int where_now(int id) const { return moving[id] ? -2 : int(exp_table[id].gpu); }

    void drop_moves() noexcept {
        scan.drop();
        level_ready = false;
    }

    // While the GPU computes the LM head of a step: the budget for its moves, and the scan over all experts that pick_moves()
    // would do. Only reads what move_experts() changes, and allocates nothing.
    void prepare_moves() noexcept {
        if (!mover) return;
        level = budget.next();
        level_ready = true;
        scan.scan(use->scores(), [&](int id) { return where_now(id); },
                  {exp_slots[0] ? level.moves : 0, exp_slots[1] ? kMoves[1] : 0}, {level.margin, kMoveMargin}, kScanSlack);
        if (exp_slots[0]) budget.demand(scan.leading(level.moves, MoveBudget::kDemandLead));
    }

    // Between two steps: no kernel reads a slot.
    void move_experts() {
        touched.clear();
        mover->collect([&](const ExpertMover::Copy& c) {
            auto& at = exp_table[c.expert];
            if (at.gpu == 1) free_slots.push_back(at.slot); // It ran there until now.
            at = {int8_t(c.gpu), c.slot};
            moving[c.expert] = 0;
            touched.push_back(c.expert);
        });
        if (!level_ready) {
            level = budget.next();
            scan.drop();
        }
        level_ready = false;
        const auto where = [&](int id) { return where_now(id); };
        const auto send = [&](int id, int gpu, int slot) {
            moving[id] = 1;
            touched.push_back(id);
            const auto& layer = layers[id / cfg.n_expert];
            // PinnedExperts publishes complete, immutable records and outlives the mover.
            // MXFP4 slots still need the split-plane transform before DMA.
            const auto* direct = block_experts ? layer.pinned_exp(size_t(id % cfg.n_expert)) : nullptr;
            mover->add({id, gpu, slot, static_cast<uint8_t*>(exp_cache_gpu[gpu].ptr) + size_t(slot) * pair_bytes,
                        direct, block_experts ? layer.block.bytes() : pair_bytes});
        };
        const auto replace = [&] {
            for (const auto& m : moves) {
                const int slot = exp_table[m.out].slot;
                exp_table[m.out] = {};
                touched.push_back(m.out);
                send(m.in, m.gpu, slot);
            }
        };
        auto [first, second] = move_room(mover->room(), exp_slots[0] > 0, exp_slots[1] > 0, level.moves, kMoves[1]);
        // GPU 1 costs a round trip a layer, so decoding is faster if what is used most does not stay there. Prefill loses some
        // percent, as GPU 1 then takes less of it.
        if (promote_hot && exp_slots[1] && free_slots.size() < kMaxFree) {
            pick_promotions(use->scores(), where, std::min(kPromotions, first), moves);
            replace();
            first -= int(moves.size());
        }
        for (; second > 0 && !free_slots.empty(); --second) {
            const int id = most_used_absent(use->scores(), where);
            if (id < 0) break;
            send(id, 1, free_slots.back());
            free_slots.pop_back();
        }
        if (!scan.pick(use->scores(), where, touched, {first, second}, moves))
            pick_moves(use->scores(), where, {first, second}, {level.margin, kMoveMargin}, moves);
        replace();
        mover->start();
    }

    // Optional NextN MTP-1 layer (blk.40), with host backing for every expert.
    struct MtpWeights {
        bool loaded = false;
        MappedFile shard;
        Bytes vram_bytes = 0;
        ExpertSlotLoc first;
        int slots = 0;
        std::vector<ExpertSlotLoc> residency;
        std::vector<uint64_t> route_hits;
        float *enorm = nullptr, *hnorm = nullptr, *shared_head_norm = nullptr;
        DenseView eh_proj;
        float *attn_norm = nullptr, *ffn_norm = nullptr;
        DenseView wq, wk, wv, wo;
        float *idx_q_norm = nullptr, *idx_q_norm_b = nullptr;
        float *idx_k_norm = nullptr, *idx_k_norm_b = nullptr, *idx_proj = nullptr;
        DenseView idx_attn_q_b, idx_attn_k;
        float *ffn_pre_exp_norm = nullptr, *ffn_gate_inp = nullptr, *ffn_exp_probs_b = nullptr, *ffn_routed_norm = nullptr;
        DenseView ffn_latent_down, ffn_latent_up;
        DenseView ffn_up_shexp, ffn_down_shexp;
        const block_mxfp4 *host_up_exps = nullptr, *host_down_exps = nullptr;
    } mtp;

    // Optional external DFlash-2 drafter (dflash_policy.hpp): its weights on GPU 0 (the weight part of the layout), both
    // selector codebooks in mapped pinned host memory. Sessions add caches and scratch (the rest of the layout).
    struct Df2Model {
        bool loaded = false;
        df2::DflashConfig config;
        df2::DflashOptions options;
        df2::DflashLayout layout; // weight offsets; block, cells and batch of the load-time budget
        DevBuf arena;             // layout.weight_bytes
        std::int8_t* codes = nullptr;      // host: predecessor rows [vocab][256], then successor rows
        std::uint16_t* scales = nullptr;   // host: predecessor scales [vocab][8], then successor scales
        df2::Df2Codebooks codebooks;       // device views of the above
        Df2Model() = default;
        Df2Model(const Df2Model&) = delete;
        Df2Model& operator=(const Df2Model&) = delete;
        ~Df2Model() {
            if (codes) (void)nemo_host_free(codes);
            if (scales) (void)nemo_host_free(scales);
        }
        const std::uint8_t* weight(std::size_t offset) const { return static_cast<const std::uint8_t*>(arena.ptr) + offset; }
        template <class T> const T* at(std::size_t offset) const { return reinterpret_cast<const T*>(weight(offset)); }
    } df2;

    void place_draft_slots(int gpu, int first, std::span<const int> experts) {
        if (experts.empty()) return;
        mtp.first = {static_cast<int8_t>(gpu), first};
        mtp.slots = static_cast<int>(experts.size());
        for (int i = 0; i < mtp.slots; ++i)
            mtp.residency[experts[i]] = {static_cast<int8_t>(gpu), first + i};
    }

    const ExpertSlotDesc* device_slots(int gpu) const {
        if (!slot_desc_offset[gpu]) return nullptr;
        return reinterpret_cast<const ExpertSlotDesc*>(
            static_cast<const uint8_t*>(exp_cache_gpu[gpu].ptr) + slot_desc_offset[gpu]);
    }

    ExpertSlotLayout layout_expert(int id, size_t start) const {
        return select_expert_slot(start, zero_prune, zero_min, zero_scans[id]);
    }

    void pack_slot(uint8_t* dst, const ExpertSlotLayout& layout, int id, bool draft) const {
        const int expert = id % cfg.n_expert;
        const auto* up = (draft ? mtp.host_up_exps : layers[id / cfg.n_expert].host_up_exps) + size_t(expert) * kZeroExpertBlocks;
        const auto* down = (draft ? mtp.host_down_exps : layers[id / cfg.n_expert].host_down_exps) + size_t(expert) * kZeroExpertBlocks;
        if (layout.desc.kind == ExpertSlotKind::Dense) {
            pack_mxfp4_split_plane(dst, up, kZeroExpertBlocks);
            pack_mxfp4_split_plane(dst + up_bytes, down, kZeroExpertBlocks);
        } else {
            pack_pruned_expert(dst, layout, zero_scans[id].groups, up, down);
        }
    }

    void scan_zero_neurons() {
        require(cfg.moe_latent_size == kZeroLatent && up_bytes == kZeroPlaneBytes && down_bytes == kZeroPlaneBytes,
                "unsupported zero-prune expert dimensions");
        zero_scans.resize(exp_table.size());
        std::atomic<int> next_layer{};
        pool->run([&](uint32_t) {
            for (;;) {
                const int layer = next_layer.fetch_add(1, std::memory_order_relaxed);
                if (layer >= cfg.n_layers) return;
                if (!cfg.is_moe(layer)) continue;
                const auto* down = layers[layer].host_down_exps;
                for (int e = 0; e < cfg.n_expert; ++e)
                    zero_scans[layer * cfg.n_expert + e] = scan_expert_zero_neurons(down + size_t(e) * kZeroExpertBlocks);
            }
        });
    }

    void fill_compact_cache(int gpu, int dev, size_t budget, int draft_limit,
                            std::span<const int> ranking, std::span<const int> draft_ranking, int& dense_remaining) {
        const size_t dense_cost = pair_bytes + sizeof(ExpertSlotDesc);
        const int draft_slots = static_cast<int>(std::min<size_t>(budget / dense_cost, draft_limit));
        const size_t target_budget = budget - size_t(draft_slots) * dense_cost;
        const size_t dense_budget_slots = budget / pair_bytes;
        const size_t dense_draft_slots = std::min<size_t>(dense_budget_slots, draft_limit);
        const int dense_target_slots = static_cast<int>(std::min<size_t>(dense_budget_slots - dense_draft_slots, dense_remaining));
        dense_remaining -= dense_target_slots;

        auto& layouts = compact_slots[gpu];
        std::vector<int> ids;
        size_t payload = 0;
        int pruned = 0, dead = 0;
        const size_t min_slot = expert_slot_layout(0, zero_prune, 0).bytes;
        for (int id : ranking) {
            const size_t used = payload + layouts.size() * sizeof(ExpertSlotDesc);
            if (!expert_slot_fits(target_budget, used, min_slot)) break;
            if (!cfg.is_moe(id / cfg.n_expert) || exp_table[id].gpu >= 0) continue;
            const auto layout = layout_expert(id, payload);
            // A smaller expert may still fit. A skipped expert stays eligible on GPU1.
            if (!expert_slot_fits(target_budget, used, layout.bytes)) continue;
            if (layout.desc.kind != ExpertSlotKind::Dense) {
                ++pruned;
                dead += kZeroHidden - layout.desc.n_live;
            }
            ids.push_back(id);
            layouts.push_back(layout);
            payload += layout.bytes;
        }
        const int target_slots = static_cast<int>(layouts.size());
        for (int e = 0; e < draft_slots; ++e) {
            ids.push_back(draft_ranking[e]);
            layouts.push_back(expert_slot_layout(payload, ExpertSlotKind::Dense, kZeroHidden));
            payload += pair_bytes;
        }
        const int count = static_cast<int>(layouts.size());
        const size_t used = payload + layouts.size() * sizeof(ExpertSlotDesc);
        const auto saved = static_cast<long long>(size_t(count) * pair_bytes) - static_cast<long long>(used);
        std::fprintf(stderr, "[mofu] nemochonk zero-prune=%s min=%d GPU%d pruned_experts=%d dead_neurons=%d "
                     "payload_bytes_saved=%zu bytes_saved=%lld extra_hot_experts=%+d descriptor_bytes=%zu\n",
                     zero_prune == ExpertSlotKind::PrunedW1 ? "w1" : "w1w2", zero_min, gpu, pruned, dead,
                     size_t(count) * pair_bytes - payload, saved, target_slots - dense_target_slots,
                     layouts.size() * sizeof(ExpertSlotDesc));
        if (!count) return;

        exp_cache_gpu[gpu].alloc(dev, used);
        hip_require(hipSetDevice(dev), "set compact cache device");
        auto* base = static_cast<uint8_t*>(exp_cache_gpu[gpu].ptr);
        constexpr int kBatch = 16;
        struct PinGuard { uint8_t* p = nullptr; ~PinGuard() { if (p) (void)nemo_host_free(p); } } pin;
        hip_require(nemo_host_malloc(reinterpret_cast<void**>(&pin.p), kBatch * pair_bytes, hipHostMallocPortable),
                    "pin compact cache stage");
        for (int first = 0; first < count; first += kBatch) {
            const int end = std::min(first + kBatch, count);
            const size_t start = layouts[first].desc.up_offset;
            const size_t bytes = layouts[end - 1].desc.up_offset + layouts[end - 1].bytes - start;
            pool->run([&](uint32_t tid) {
                for (int slot = first + static_cast<int>(tid); slot < end; slot += static_cast<int>(pool->size()))
                    pack_slot(pin.p + (layouts[slot].desc.up_offset - start), layouts[slot], ids[slot], slot >= target_slots);
            });
            hip_require(hipMemcpy(base + start, pin.p, bytes, hipMemcpyHostToDevice), "upload compact expert batch");
        }
        std::vector<ExpertSlotDesc> descriptors;
        descriptors.reserve(layouts.size());
        for (const auto& layout : layouts) descriptors.push_back(layout.desc);
        hip_require(hipMemcpy(base + payload, descriptors.data(), descriptors.size() * sizeof(ExpertSlotDesc),
                              hipMemcpyHostToDevice), "upload compact expert descriptors");
        slot_desc_offset[gpu] = payload;
        exp_slots[gpu] = count;
        for (int s = 0; s < target_slots; ++s) exp_table[ids[s]] = {static_cast<int8_t>(gpu), s};
        place_draft_slots(gpu, target_slots, draft_ranking.first(draft_slots));
        if (target_slots && opts.inference.placement != rdna4::Placement::Frozen) {
            if (!staging)
                hip_require(nemo_host_malloc(reinterpret_cast<void**>(&staging), dense_cost, hipHostMallocPortable),
                            "compact promotion staging");
            hip_require(hipStreamCreateWithFlags(&upload[gpu], hipStreamNonBlocking), "compact promotion stream");
        }
    }

    size_t compact_capacity(ExpertSlotLoc loc) const {
        const auto& slots = compact_slots[loc.gpu];
        const size_t next = size_t(loc.slot) + 1;
        const size_t end = next < slots.size() ? slots[next].desc.up_offset : slot_desc_offset[loc.gpu];
        return end - slots[loc.slot].desc.up_offset;
    }

    void promote_compact() {
        rdna4::runtime::ExpertSwap swap;
        auto tier = [&](int id) {
            if (!cfg.is_moe(id / cfg.n_expert)) return 1;
            return exp_table[id].gpu < 0 ? -1 : 0;
        };
        if (!frequency->swaps(opts.inference.placement, tier, {&swap, 1}, 2.0)) return;
        const int hot = swap.incoming;
        const size_t bytes = layout_expert(hot, 0).bytes;
        if (bytes > compact_capacity(exp_table[swap.outgoing])) {
            auto fitting_tier = [&](int id) {
                const auto loc = exp_table[id];
                if (loc.gpu < 0) return id == hot ? -1 : 1;
                return bytes <= compact_capacity(loc) ? 0 : 1;
            };
            if (!frequency->swaps(opts.inference.placement, fitting_tier, {&swap, 1}, 2.0)) return;
        }
        const auto loc = exp_table[swap.outgoing];
        const int g = loc.gpu;
        auto& slot = compact_slots[g][loc.slot];
        const auto layout = layout_expert(hot, slot.desc.up_offset);
        pack_slot(staging, layout, hot, false);
        std::memcpy(staging + pair_bytes, &layout.desc, sizeof(ExpertSlotDesc));
        hip_require(hipSetDevice(g ? dev1 : dev0), "compact promotion device");
        try {
            auto* base = static_cast<uint8_t*>(exp_cache_gpu[g].ptr);
            hip_require(hipMemcpyAsync(base + layout.desc.up_offset, staging, layout.bytes,
                                       hipMemcpyHostToDevice, upload[g]), "compact promotion payload");
            // Once DMA can write the slot, no route may address the outgoing expert.
            exp_table[swap.outgoing] = {};
            auto* desc = base + slot_desc_offset[g] + size_t(loc.slot) * sizeof(ExpertSlotDesc);
            hip_require(hipMemcpyAsync(desc, staging + pair_bytes, sizeof(ExpertSlotDesc),
                                       hipMemcpyHostToDevice, upload[g]), "compact promotion descriptor");
            slot = layout;
            pending = loc;
            incoming = hot;
        } catch (...) {
            (void)hipStreamSynchronize(upload[g]);
            (void)hipSetDevice(dev0);
            throw;
        }
        hip_require(hipSetDevice(dev0), "restore primary");
    }

    ~ModelState() {
        mover.reset();
        if (move_staging) (void)nemo_host_free(move_staging);
        if (const char* save_p = std::getenv("MOFU_NEMO_SAVE_PROFILE"); save_p && *save_p) {
            std::vector<std::pair<uint64_t, int>> scored;
            const int total = cfg.n_layers * cfg.n_expert;
            scored.reserve(profile_counts.size() + mtp.route_hits.size());
            for (int id = 0; !profile_counts.empty() && id < total; ++id) {
                const int il = id / cfg.n_expert;
                if (!cfg.is_moe(il)) continue;
                const uint64_t sc = profile_counts[static_cast<size_t>(id)];
                if (sc > 0) scored.emplace_back(sc, id);
            }
            for (int e = 0; size_t(e) < mtp.route_hits.size(); ++e)
                if (mtp.route_hits[e]) scored.emplace_back(mtp.route_hits[e], kMtpLayer * cfg.n_expert + e);
            if (!scored.empty()) {
                std::stable_sort(scored.begin(), scored.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                std::ofstream out(save_p, std::ios::binary | std::ios::trunc);
                for (const auto& [sc, id] : scored) {
                    out << (id / cfg.n_expert) << ' ' << (id % cfg.n_expert) << '\n';
                }
                std::fprintf(stderr, "[mofu] nemochonk: saved expert profile (%zu active experts) to %s\n",
                             scored.size(), save_p);
            }
        }
        for (int g = 0; g < 2; ++g) if (upload[g]) {
            (void)hipSetDevice(g ? dev1 : dev0);
            (void)hipStreamSynchronize(upload[g]);
            (void)hipStreamDestroy(upload[g]);
        }
        if (staging) (void)nemo_host_free(staging);
    }

    // Called under session_mutex after the final logits join. The old slot is
    // unavailable throughout DMA. No session can observe partially copied data.
    void promote() {
        if (mover) {
            try {
                move_experts();
            } catch (const std::exception& e) {
                // What was on its way stays in RAM, where the CPU runs it.
                std::fprintf(stderr, "[mofu] nemochonk: experts stay where they are from here on: %s\n", e.what());
                mover.reset();
            }
            return;
        }
        if (!staging) return;
        if (incoming >= 0) {
            hip_require(hipSetDevice(pending.gpu ? dev1 : dev0), "promotion device");
            auto status = hipStreamQuery(upload[pending.gpu]);
            hip_require(hipSetDevice(dev0), "restore primary");
            if (status == hipErrorNotReady) return;
            hip_require(status, "promotion completion");
            exp_table[incoming] = pending;
            incoming = -1;
        }
        promote_compact();
    }
};

static PrefillPeer prefill_peer_policy() {
    const char * v = std::getenv("MOFU_NEMO_PREFILL_PEER");
    PrefillPeer p = PrefillPeer::Off;
    if (v && !parse_prefill_peer(v, p))
        std::fprintf(stderr, "[mofu] MOFU_NEMO_PREFILL_PEER=%s not recognised (0|1|auto), using 0\n", v);
    return p;
}

static PeerPrecision peer_precision_policy() {
    const char * v = std::getenv("MOFU_NEMO_PEER_PRECISION");
    PeerPrecision p = PeerPrecision::Q8;
    if (v && !parse_peer_precision(v, p))
        std::fprintf(stderr, "[mofu] MOFU_NEMO_PEER_PRECISION=%s not recognised (q8|f32), using q8\n", v);
    return p;
}

struct PlanEntry {
    using Target = std::variant<float**, uint16_t**, DenseView*>;
    std::string name;
    const uint8_t* src;
    size_t bytes;
    Target target;
    int N, K;
    uint32_t type = 0;  // Of src.
    size_t count = 0;   // Values.
    DenseKind kind = DenseKind::BF16;
    bool src_q8_0 = false; // Q8_0 blocks that become a Q8 matrix as they are.
    size_t data = 0, scale = 0, end = 0;

    // Everything else goes to the GPU, or to its Q8 packer, as FP32 vectors and BF16 matrices.
    bool vector() const { return std::holds_alternative<float**>(target); }
    size_t source_bytes() const { return count * (vector() ? sizeof(float) : sizeof(uint16_t)); }
    bool converts() const { return !src_q8_0 && type != (vector() ? 0u : 30u); }
    std::vector<uint8_t> converted() const { return converted(vector()); }
    std::vector<uint8_t> converted_bf16() const { return converted(false); }
    std::vector<uint8_t> converted(bool fp32) const {
        std::vector<uint8_t> to(count * (fp32 ? sizeof(float) : sizeof(uint16_t)));
        const size_t k = K > 0 ? size_t(K) : count, rows = count / k, row = rdna4::kernels::row_size(type, int64_t(k));
        std::atomic<size_t> next{0};
        const auto work = [&] {
            std::vector<float> v(k);
            for (size_t r; (r = next.fetch_add(1, std::memory_order_relaxed)) < rows;) {
                (void)rdna4::kernels::decode_row(type, src + r * row, v.data(), int64_t(k));
                if (fp32) std::memcpy(to.data() + r * k * sizeof(float), v.data(), k * sizeof(float));
                else
                    for (size_t i = 0; i < k; ++i) reinterpret_cast<uint16_t*>(to.data())[r * k + i] = f32_to_bf16_rne(v[i]);
            }
        };
        std::vector<std::jthread> threads;
        if (count > (size_t(1) << 20))
            for (unsigned i = 1; i < std::clamp(std::thread::hardware_concurrency(), 1u, 16u); ++i) threads.emplace_back(work);
        work();
        threads.clear();
        return to;
    }
};

// blocks: matrices may stay in the blocks of the file, whatever is requested for the others.
static size_t layout_dense(std::vector<PlanEntry>& plan, DenseKind requested, bool blocks) {
    size_t cursor = 0;
    auto reserve = [&](size_t bytes) {
        constexpr size_t limit = (std::numeric_limits<size_t>::max)();
        require(bytes <= limit - 255 && align256(bytes) <= limit - cursor, "dense arena overflow");
        const size_t offset = cursor;
        cursor += align256(bytes);
        return offset;
    };
    for (auto& entry : plan) {
        entry.kind = std::holds_alternative<DenseView*>(entry.target) && entry.K > 0 && entry.K % 32 == 0 ? requested : DenseKind::BF16;
        entry.src_q8_0 = entry.kind == DenseKind::Q8 && entry.type == 8;
        if (blocks && std::holds_alternative<DenseView*>(entry.target) && keeps_blocks(entry.name, entry.type, entry.K)) {
            entry.kind = DenseKind::Blocks;
            entry.data = reserve(entry.bytes);
            entry.end = cursor;
            continue;
        }
        const size_t src_bytes = entry.source_bytes();
        entry.data = reserve(entry.kind == DenseKind::Q8 ? src_bytes / 2 : src_bytes);
        entry.scale = entry.kind == DenseKind::Q8 ? reserve(src_bytes / 32) : 0;
        entry.end = cursor;
    }
    return cursor;
}

struct DenseUpload {
    int device;
    hipStream_t copy = nullptr, pack = nullptr;
    hipEvent_t ready[2]{}, consumed[2]{};
    DevBuf slabs[2], error;
    uint8_t* pinned[2]{};
    bool used[2]{};
    size_t slab_bytes = 0;

    explicit DenseUpload(int dev) : device(dev) {}

    void free_slabs() {
        for (int i = 0; i < 2; ++i) {
            slabs[i].release();
            if (pinned[i]) {
                (void)nemo_host_free(pinned[i]);
                pinned[i] = nullptr;
            }
        }
    }

    ~DenseUpload() {
        if (copy) (void)hipStreamSynchronize(copy);
        if (pack) (void)hipStreamSynchronize(pack);
        for (int i = 0; i < 2; ++i) {
            if (ready[i]) (void)hipEventDestroy(ready[i]);
            if (consumed[i]) (void)hipEventDestroy(consumed[i]);
        }
        if (copy) (void)hipStreamDestroy(copy);
        if (pack) (void)hipStreamDestroy(pack);
        free_slabs();
    }

    void init(size_t max_row, size_t headroom) {
        error.alloc(device, sizeof(uint32_t));
        hip_require(hipStreamCreateWithFlags(&pack, hipStreamNonBlocking), "dense pack stream");
        hip_require(hipMemsetAsync(error.ptr, 0, sizeof(uint32_t), pack), "clear pack error");
        for (size_t cap = 16 * MiB; cap >= max_row; cap /= 2) {
            if (cap > headroom / 2) continue;
            bool allocated = true;
            for (int i = 0; i < 2; ++i) {
                auto err = nemo_host_malloc(reinterpret_cast<void**>(&pinned[i]), cap, hipHostMallocPortable, true);
                if (err == hipSuccess) {
                    err = hipMalloc(&slabs[i].ptr, cap);
                    if (err == hipSuccess) {
                        slabs[i].dev = device;
                        slabs[i].bytes = cap;
                    }
                }
                if (err != hipSuccess) {
                    hip_require(err == hipErrorOutOfMemory ? hipSuccess : err, "dense staging allocation");
                    (void)hipGetLastError();
                    allocated = false;
                    break;
                }
            }
            if (allocated) {
                slab_bytes = cap;
                hip_require(hipStreamCreateWithFlags(&copy, hipStreamNonBlocking), "dense copy stream");
                for (int i = 0; i < 2; ++i) {
                    hip_require(hipEventCreateWithFlags(&ready[i], hipEventDisableTiming), "dense H2D event");
                    hip_require(hipEventCreateWithFlags(&consumed[i], hipEventDisableTiming), "dense pack event");
                }
                return;
            }
            free_slabs();
        }
        slabs[0].alloc(device, max_row);
    }

    void encode(const uint8_t* src, DenseView dst, size_t& stripe) {
        const size_t row_bytes = size_t(dst.K) * sizeof(uint16_t);
        for (int row = 0; row < dst.N;) {
            const int slot = copy ? (stripe++ & 1) : 0;
            const int rows = copy ? std::min<size_t>(dst.N - row, slab_bytes / row_bytes) : 1;
            const size_t bytes = size_t(rows) * row_bytes;
            if (copy) {
                if (used[slot]) hip_require(hipEventSynchronize(ready[slot]), "dense pinned slot");
                std::memcpy(pinned[slot], src + size_t(row) * row_bytes, bytes);
                if (used[slot]) hip_require(hipStreamWaitEvent(copy, consumed[slot], 0), "dense device slot");
                hip_require(hipMemcpyAsync(slabs[slot].ptr, pinned[slot], bytes, hipMemcpyHostToDevice, copy),
                            "dense stripe copy");
                hip_require(hipEventRecord(ready[slot], copy), "dense stripe ready");
                hip_require(hipStreamWaitEvent(pack, ready[slot], 0), "dense pack wait");
            } else {
                hip_require(hipMemcpy(slabs[0].ptr, src + size_t(row) * row_bytes, bytes, hipMemcpyHostToDevice),
                            "dense row copy");
            }
            launch_pack_dense(pack, static_cast<const uint16_t*>(slabs[slot].ptr), dst, row, rows,
                              static_cast<uint32_t*>(error.ptr));
            hip_require(hipGetLastError(), "dense pack launch");
            if (copy) {
                hip_require(hipEventRecord(consumed[slot], pack), "dense stripe consumed");
                used[slot] = true;
            } else {
                hip_require(hipStreamSynchronize(pack), "dense row packed");
            }
            row += rows;
        }
    }

    uint32_t finish() {
        if (!pack) return 0;
        if (copy) hip_require(hipStreamSynchronize(copy), "drain dense copy");
        hip_require(hipStreamSynchronize(pack), "drain dense pack");
        uint32_t result = 0;
        hip_require(hipMemcpy(&result, error.ptr, sizeof(result), hipMemcpyDeviceToHost), "dense pack status");
        return result;
    }
};

static bool upload_dense(ModelState& model, const std::vector<PlanEntry>& plan, size_t bytes, size_t available) {
    model.dense_arena.alloc(model.dev0, bytes);
    auto* base = static_cast<uint8_t*>(model.dense_arena.ptr);
    DenseUpload staging(model.dev0);
    size_t max_row = 0, stripe = 0, end = 0, packed = 0, source_bytes = 0, kept = 0;
    for (const auto& entry : plan)
        if (entry.kind == DenseKind::Q8 && !entry.src_q8_0) max_row = std::max(max_row, size_t(entry.K) * sizeof(uint16_t));
    if (max_row) {
        size_t free_bytes = 0, total = 0;
        hip_require(hipMemGetInfo(&free_bytes, &total), "dense staging budget");
        const size_t budget = available > bytes ? std::min(available - bytes, free_bytes) : free_bytes;
        staging.init(max_row, budget);
    }
    for (const auto& entry : plan) {
        require(entry.data == end && entry.end <= bytes, "invalid dense upload offset");
        end = entry.end;
        void* dst = base + entry.data;
        DenseView view{dst, entry.kind == DenseKind::Q8 ? base + entry.scale : nullptr,
                       entry.N, entry.K, entry.kind};
        const bool as_is = entry.kind == DenseKind::Blocks;
        if (as_is) view.format = dense_block_format(entry.type), ++kept;
        const auto converted = !as_is && entry.converts() ? entry.converted() : std::vector<uint8_t>{};
        if (entry.src_q8_0) {
            const size_t n_blocks = (size_t(entry.N) * size_t(entry.K)) / 32;
            std::vector<int8_t> q_buf(n_blocks * 32);
            std::vector<uint16_t> s_buf(n_blocks);
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = entry.src + b * 34;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, sizeof(d_bits));
                s_buf[b] = d_bits;
                std::memcpy(q_buf.data() + b * 32, blk + 2, 32);
            }
            hip_require(hipMemcpy(dst, q_buf.data(), q_buf.size(), hipMemcpyHostToDevice),
                        ("upload q8_0 data " + entry.name).c_str());
            hip_require(hipMemcpy(base + entry.scale, s_buf.data(), s_buf.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
                        ("upload q8_0 scale " + entry.name).c_str());
            ++packed;
            source_bytes += entry.bytes;
        } else if (entry.kind == DenseKind::Q8) {
            staging.encode(converted.empty() ? entry.src : converted.data(), view, stripe);
            ++packed;
            source_bytes += entry.bytes;
        } else {
            hip_require(hipMemcpy(dst, converted.empty() ? entry.src : converted.data(), as_is ? entry.bytes : entry.source_bytes(), hipMemcpyHostToDevice),
                        ("upload " + entry.name).c_str());
        }
        std::visit([&](auto target) {
            using T = std::remove_reference_t<decltype(*target)>;
            if constexpr (std::is_same_v<T, DenseView>) *target = view;
            else *target = static_cast<T>(dst);
        }, entry.target);
    }
    require(end == bytes, "incomplete dense upload");
    const uint32_t error = staging.finish();
    if (error) {
        std::fprintf(stderr, "[mofu] nemochonk dense Q8 pack rejected weights (0x%x); retrying BF16\n", error);
        return false;
    }
    std::fprintf(stderr, "[mofu] nemochonk dense=%s exact=%d tensors=%zu Q8=%zu as-in-file=%zu source-Q8=%zu arena=%zu bytes\n",
                 packed ? "q8" : "bf16", model.exact, plan.size(), packed, kept, source_bytes, bytes);
    return true;
}

static Bytes available_vram_for_device(int ordinal, Bytes reserve) {
    const auto hw = rdna4::hardware();
    for (const auto & g : hw.gpus) {
        if (g.hip_ordinal == ordinal) return rdna4::planned_budget(g, reserve);
    }
    size_t free_b = 0, total_b = 0;
    if (hipSetDevice(ordinal) == hipSuccess && hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
        return free_b > reserve ? Bytes(free_b) - reserve : Bytes(0);
    }
    return 0;
}

// One pinned/device metadata slot. The uploader owns reuse fences.
struct RouteCsr {
    DevBuf device;
    int32_t* host = nullptr;

    void alloc(int dev, size_t tokens, size_t routes, bool optional = false) {
        const size_t bytes = (tokens + 1 + routes) * sizeof(int32_t);
        device.alloc(dev, bytes);
        hip_require(nemo_host_malloc(reinterpret_cast<void**>(&host), bytes, hipHostMallocPortable, optional),
                    "route CSR host");
    }

    void release() {
        device.release();
        if (host) (void)nemo_host_free(std::exchange(host, nullptr));
    }
    ~RouteCsr() { release(); }

    void build(int M, int K, std::span<const int> original, std::vector<int>& route_to_compact) {
        require(build_route_csr(M, K, original, route_to_compact, {host, size_t(M) + 1 + original.size()}),
                "invalid route in CSR");
    }

    void upload(hipStream_t stream, int M, int routes) const {
        hip_require(hipMemcpyAsync(device.ptr, host, (size_t(M) + 1 + routes) * sizeof(int32_t),
                                   hipMemcpyHostToDevice, stream), "upload route CSR");
    }

    void reduce(hipStream_t stream, const float* partial, float* sum, int M, int L,
                int first = 0, int count = 0x7fffffff) const {
        const auto* offsets = static_cast<const int32_t*>(device.ptr);
        launch_bucket_reduce(stream, partial, offsets, offsets + M + 1, sum, M, L, first, count);
    }
};

class NemoSession final : public rdna4::SpeculativeSession, public rdna4::NemoChonkVerify {
public:
    NemoSession(std::shared_ptr<ModelState> model, uint32_t context)
        : model_(std::move(model)), context_(context),
          groups_(model_->cfg.n_expert, std::max(1u, std::min(model_->opts.max_batch, context)) * model_->cfg.n_expert_used),
          cost_(model_->opts.expert_cost) {
        std::lock_guard lock(model_->session_mutex);
        try {
            initialize();
        } catch (...) {
            release_resources();
            throw;
        }
    }

private:
    // Bytes of one MQA layer's K (or V) cache, and the q8_cells argument of its kernels.
    size_t kv_cache_bytes() const { return rdna4::kvq8::cache_bytes(model_->kv_q8, context_, model_->cfg.head_dim); }
    int32_t kv_q8_cells() const { return model_->kv_q8 ? static_cast<int32_t>(context_) : 0; }

    void initialize() {
        const auto & cfg = model_->cfg;
        dev0_ = model_->dev0;
        dev1_ = model_->dev1;
        max_batch_ = std::max(1u, std::min(model_->opts.max_batch, context_));

        hip_require(hipSetDevice(dev0_), "set dev0");
        hip_require(hipStreamCreateWithFlags(&s0_, hipStreamNonBlocking), "create stream0");
        if (max_batch_ >= 64) {
            hip_require(hipStreamCreateWithFlags(&copy_s0_, hipStreamNonBlocking), "create copy_stream0");
            for (int i = 0; i < 2; ++i) {
                hip_require(hipEventCreateWithFlags(&stage_copy_ev_[i], hipEventDisableTiming), "stage copy ev");
                hip_require(hipEventCreateWithFlags(&stage_comp_ev_[i], hipEventDisableTiming), "stage comp ev");
            }
            for (int i = 0; i < 4; ++i) {
                hip_require(hipEventCreateWithFlags(&stage_meta_ev_[i], hipEventDisableTiming), "stage meta ev");
            }
        }
        if (dev1_ >= 0) {
            hip_require(hipSetDevice(dev1_), "set dev1");
            hip_require(hipStreamCreateWithFlags(&s1_, hipStreamNonBlocking), "create stream1");
        }
        hip_require(hipSetDevice(dev0_), "set dev0");

        // Allocate recurrent states (32 GDP layers) and MQA KV + Indexer K caches (8 Attn layers)
        const int32_t n_recr = cfg.n_recr_layers();
        const int32_t n_attn = cfg.n_attn_layers();
        conv_states_.alloc(dev0_, static_cast<size_t>(n_recr) * 3 * cfg.ssm_channels() * sizeof(float));
        ssm_states_.alloc(dev0_, static_cast<size_t>(n_recr) * cfg.ssm_n_group * cfg.ssm_v_dim() * cfg.ssm_d_state * sizeof(float));
        k_caches_.alloc(dev0_, static_cast<size_t>(n_attn) * kv_cache_bytes());
        v_caches_.alloc(dev0_, static_cast<size_t>(n_attn) * kv_cache_bytes());
        idx_k_caches_.alloc(dev0_, static_cast<size_t>(n_attn) * context_ * cfg.indexer_head_dim * sizeof(uint16_t));
        // Slot s of the snapshots holds the recurrent state after row s of a verification (slot-major, all layers a slot).
        verify_capacity_ = std::min<int>(model_->verify_cap, static_cast<int>(max_batch_));
        if (const size_t slots = verify_snapshot_slots(model_->exact ? 1 : verify_capacity_)) {
            conv_snap_.alloc(dev0_, slots * conv_states_.bytes);
            ssm_snap_.alloc(dev0_, slots * ssm_states_.bytes);
        }
        if (model_->mtp.loaded) {
            hip_require(hipEventCreateWithFlags(&mtp_embd_ready_, hipEventDisableTiming), "MTP embedding event");
            mtp_k_cache_.alloc(dev0_, kv_cache_bytes());
            mtp_v_cache_.alloc(dev0_, kv_cache_bytes());
            mtp_idx_k_cache_.alloc(dev0_, static_cast<size_t>(context_) * cfg.indexer_head_dim * sizeof(uint16_t));
            mtp_h_saved_.alloc(dev0_, static_cast<size_t>(max_batch_) * cfg.n_embd * sizeof(float));
            mtp_h_last_.alloc(dev0_, static_cast<size_t>(cfg.n_embd) * sizeof(float));
            mtp_eh_buf_.alloc(dev0_, static_cast<size_t>(max_batch_) * 2 * cfg.n_embd * sizeof(float));
            mtp_x_buf_.alloc(dev0_, static_cast<size_t>(max_batch_) * cfg.n_embd * sizeof(float));
            mtp_extra_vram_ = model_->mtp.vram_bytes +
                              mtp_k_cache_.bytes + mtp_v_cache_.bytes + mtp_idx_k_cache_.bytes +
                              mtp_h_saved_.bytes + mtp_h_last_.bytes + mtp_eh_buf_.bytes + mtp_x_buf_.bytes;
        }
        if (model_->df2.loaded) {
            const auto& d = model_->df2;
            df2_ = true;
            df2_layout_ = df2::dflash_layout(d.options.quant, d.options.head, d.options.block, d.options.full_cap(context_), max_batch_,
                                             size_t(cfg.n_vocab));
            require(df2_layout_.weight_bytes == d.layout.weight_bytes, "NemoChonk DFlash-2 weight layout mismatch");
            df2_arena_.alloc(dev0_, df2_layout_.total - df2_layout_.weight_bytes);
            // Masked cells are never read with weight, but must not hold NaN: zero once.
            hip_require(rdna4::runtime::clear_device(df2_arena_.ptr, df2_arena_.bytes), "zero DFlash-2 caches");
            df2_taps_ = df2_at<uint16_t>(df2_layout_.taps);
            constexpr unsigned kMapFlags = hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable;
            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_df2_anchor_), size_t(cfg.n_embd) * sizeof(uint16_t), kMapFlags),
                        "DFlash-2 anchor row");
            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_df2_picks_), size_t(df2::kBlockMax) * sizeof(df2::Pick), kMapFlags),
                        "DFlash-2 picks");
            void* mapped = nullptr;
            hip_require(hipHostGetDevicePointer(&mapped, h_df2_anchor_, 0), "map DFlash-2 anchor");
            d_df2_anchor_ = static_cast<const uint16_t*>(mapped);
            hip_require(hipHostGetDevicePointer(&mapped, h_df2_picks_, 0), "map DFlash-2 picks");
            d_df2_picks_ = static_cast<df2::Pick*>(mapped);
            df2_graph_ = d.options.graph;
            df2_head_rows_ = std::clamp(dflash_max_drafts(d.options.block, verify_capacity_), 1, df2_layout_.block - 1);
            pacer_.configure(model_->mtp.loaded, true, d.options.pacer);
        }

        recr_idx_.assign(cfg.n_layers, -1);
        attn_idx_.assign(cfg.n_layers, -1);
        int32_t ri = 0, ai = 0;
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            if (cfg.is_recr(il)) recr_idx_[il] = ri++;
            else attn_idx_[il] = ai++;
        }

        // GPU 0 activation scratch
        const size_t M = max_batch_;
        const size_t D = cfg.n_embd;
        embd_buf_.alloc(dev0_, M * D * sizeof(float));
        streams_buf_.alloc(dev0_, M * 3 * D * sizeof(float));
        cur_buf_.alloc(dev0_, M * D * sizeof(float));
        shortcut_buf_.alloc(dev0_, M * D * sizeof(float));
        out_buf_.alloc(dev0_, M * D * sizeof(float));
        shared_buf_.alloc(dev0_, M * D * sizeof(float));

        q_buf_.alloc(dev0_, M * std::max<size_t>(cfg.n_head * cfg.head_dim, cfg.ssm_n_group * cfg.ssm_d_state) * sizeof(float));
        k_buf_.alloc(dev0_, M * cfg.ssm_householder * cfg.ssm_n_group * cfg.ssm_d_state * sizeof(float));
        v_buf_.alloc(dev0_, M * cfg.ssm_householder * cfg.ssm_n_group * cfg.ssm_v_dim() * sizeof(float));
        q_conv_buf_.alloc(dev0_, M * cfg.ssm_n_group * cfg.ssm_d_state * sizeof(float));
        k_conv_buf_.alloc(dev0_, M * cfg.ssm_householder * cfg.ssm_n_group * cfg.ssm_d_state * sizeof(float));
        v_conv_buf_.alloc(dev0_, M * cfg.ssm_householder * cfg.ssm_n_group * cfg.ssm_v_dim() * sizeof(float));
        gate_buf_.alloc(dev0_, M * cfg.ssm_d_inner * sizeof(float));
        alpha_raw_buf_.alloc(dev0_, M * cfg.ssm_n_group * sizeof(float));
        beta_raw_buf_.alloc(dev0_, M * cfg.ssm_householder * cfg.ssm_n_group * sizeof(float));
        g_buf_.alloc(dev0_, M * cfg.ssm_n_group * sizeof(float));
        beta_buf_.alloc(dev0_, M * cfg.ssm_householder * cfg.ssm_n_group * sizeof(float));
        gdp_out_buf_.alloc(dev0_, M * cfg.ssm_d_inner * sizeof(float));

        idx_q_norm_buf_.alloc(dev0_, M * D * sizeof(float));
        idx_q_buf_.alloc(dev0_, M * cfg.indexer_n_head * cfg.indexer_head_dim * sizeof(float));
        idx_k_raw_buf_.alloc(dev0_, M * cfg.indexer_head_dim * sizeof(float));
        idx_w_buf_.alloc(dev0_, M * cfg.indexer_n_head * sizeof(float));
        if (context_ > static_cast<uint32_t>(cfg.indexer_top_k)) {
            const size_t idx_slice = std::min<size_t>(M, 256);
            idx_scores_buf_.alloc(dev0_, idx_slice * context_ * sizeof(float));
            idx_topk_buf_.alloc(dev0_, M * cfg.indexer_top_k * sizeof(int32_t));
            if (context_ > static_cast<uint32_t>(topk::kMultiMinKv)) {
                // Multi-workgroup top-K scratch: zeroed once here, kept zero by the selector's cutoff passes.
                idx_select_buf_.alloc(dev0_, topk::kScratchBytes);
                hip_require(rdna4::runtime::clear_device(idx_select_buf_.ptr, topk::kScratchBytes), "zero top-k scratch");
            }
        }
        mqa_partial_buf_.alloc(dev0_, size_t(kMqaMaxSplits) * std::max(4, verify_capacity_) * cfg.n_head *
                                          (cfg.head_dim + 2) * sizeof(float));
        route_done_.alloc(dev0_, sizeof(unsigned));
        hip_require(rdna4::runtime::clear_device(route_done_.ptr, sizeof(unsigned)), "zero route counter");

        ffn_h_buf_.alloc(dev0_, M * 12288 * sizeof(float)); // covers dense 12288 and shared 4096
        router_logits_buf_.alloc(dev0_, M * cfg.n_expert * sizeof(float));
        router_ids_buf_.alloc(dev0_, M * cfg.n_expert_used * sizeof(int32_t));
        router_wts_buf_.alloc(dev0_, M * cfg.n_expert_used * sizeof(float));
        latent_in_buf_.alloc(dev0_, M * cfg.moe_latent_size * sizeof(float));
        latent_out_buf_.alloc(dev0_, M * cfg.moe_latent_size * sizeof(float));
        latent_norm_buf_.alloc(dev0_, M * cfg.moe_latent_size * sizeof(float));
        gpu0_exp_h_.alloc(dev0_, std::min<size_t>(M * cfg.n_expert_used, 1024u) * 4096 * sizeof(float));
        gpu0_exp_y_.alloc(dev0_, M * cfg.moe_latent_size * sizeof(float));
        // Per-route GPU 0 partials of every decode-numerics row (verification, and two-row prefill).
        gpu0_exp_part_.alloc(dev0_, static_cast<size_t>(std::max(2, verify_capacity_)) * cfg.n_expert_used *
                                        cfg.moe_latent_size * sizeof(float));

        const size_t routes = M * cfg.n_expert_used;
        if (ordered_buckets() && M > 1) {
            gpu0_bucket_part_.alloc(dev0_, (model_->block_experts ? routes : std::min<size_t>(routes, 1024u)) * cfg.moe_latent_size * sizeof(float));
            grouped_csr_.alloc(dev0_, M, routes);
            compact_routes_.resize(routes);
            route_to_compact_.resize(routes);
        }

        // Double-buffered pinned + VRAM staging ring for GPU-streamed bucketed MXFP4 prefill (M >= 64).
        if (max_batch_ >= 64) {
            bool want_stream = true;
            if (const char* v = std::getenv("MOFU_NEMO_PREFILL_STREAM")) want_stream = (v[0] != '0');
            const auto split = split_override(std::getenv("MOFU_NEMO_PREFILL_GPU_MIN"), std::getenv("MOFU_NEMO_PREFILL_GPU_SHARE"));
            prefill_gpu_min_ = split.min_bucket;
            prefill_gpu_share_ = split.share;
            if (want_stream && model_->pair_bytes > 0) {
                const size_t capacity = std::min<size_t>(routes, 1024);
                for (int pairs : {kStageBatch, 6, 3, 1}) {
                    try {
                        const size_t chunk_b = size_t(pairs) * model_->pair_bytes;
                        if (!model_->block_experts) gpu0_stage_split_.alloc(dev0_, chunk_b);
                        for (int i = 0; i < 2; ++i) {
                            gpu0_stage_raw_[i].alloc(dev0_, chunk_b);
                            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_stage_raw_[i]), chunk_b,
                                                        hipHostMallocPortable, true), "stage weight pin");
                        }
                        for (int i = 0; i < 4; ++i) {
                            const size_t tile_bytes = capacity * sizeof(ExpertBucketTile);
                            const size_t token_bytes = capacity * sizeof(int32_t);
                            const size_t weight_bytes = capacity * sizeof(float);
                            gpu0_tiles_buf_[i].alloc(dev0_, tile_bytes);
                            gpu0_toks_buf_[i].alloc(dev0_, token_bytes);
                            gpu0_wts_buf_[i].alloc(dev0_, weight_bytes);
                            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_tiles_[i]), tile_bytes,
                                                        hipHostMallocPortable, true), "stage tile pin");
                            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_btoks_[i]), token_bytes,
                                                        hipHostMallocPortable, true), "stage token pin");
                            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_bwts_[i]), weight_bytes,
                                                        hipHostMallocPortable, true), "stage weight metadata pin");
                            if (ordered_buckets()) stage_csr_[i].alloc(dev0_, M, capacity, true);
                        }
                        stage_capacity_ = pairs;
                        prefill_gpu_stream_ = true;
                        break;
                    } catch (const HipFailure& failure) {
                        if (failure.code != hipErrorOutOfMemory) throw;
                        release_stage_buffers();
                        (void)hipGetLastError();
                    }
                }
                if (!prefill_gpu_stream_)
                    std::fprintf(stderr, "[mofu] nemochonk: insufficient staging memory; using host-backed prefill\n");

            }
        }
        set_transfer(model_->transfer);

        if (model_->block_experts) {
            require(prefill_gpu_stream_, "these experts need prompt batches of at least 64 tokens (--max-batch) and memory to stage them");
            const size_t record = model_->pair_bytes, L = size_t(cfg.moe_latent_size);
            block_x16_.alloc(dev0_, M * L * sizeof(uint16_t));
            block_x8_.alloc(dev0_, kVerifyMax * L / 32 * sizeof(g4::block_q8_1));
            block_h8_.alloc(dev0_, kVerifyRoutesMax * size_t(4096) / 32 * sizeof(g4::block_q8_1));
            block_places_.alloc(dev0_, kBlockPlaces * record);
            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_block_stage_), kBlockPlaces * record,
                                         hipHostMallocMapped | hipHostMallocPortable), "expert staging");
            hip_require(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_block_stage_), h_block_stage_, 0), "map expert staging");
            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_block_steps_), size_t(cfg.n_layers) * sizeof(BlockStep),
                                         hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "expert steps");
            hip_require(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_block_steps_), h_block_steps_, 0), "map expert steps");
            const size_t experts = size_t(cfg.n_layers) * cfg.n_expert, routes = size_t(cfg.n_layers) * kVerifyRoutesMax;
            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_records_), experts * sizeof(uint64_t),
                                         hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "expert table");
            hip_require(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_records_), h_records_, 0), "map expert table");
            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_all_ids_), routes * sizeof(int32_t),
                                         hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable), "expert ids");
            hip_require(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_all_ids_), h_all_ids_, 0), "map expert ids");
            records_.assign(experts, 0);
            pinned_at_.assign(experts, {});
            block_step_.alloc(dev0_, sizeof(BlockStep));
            block_zero_.alloc(dev0_, kVerifyMax * L * sizeof(float));
            hip_require(rdna4::runtime::clear_device(block_zero_.ptr, block_zero_.bytes), "zero expert sums");
            route_flag_.alloc(dev0_, sizeof(int32_t));
        }

        const size_t head_rows = verify_head_rows(verify_capacity_, model_->exact, max_batch_);
        logits_buf_.alloc(dev0_, head_rows * cfg.n_vocab * sizeof(float));
        argmax_id_.alloc(dev0_, head_rows * kArgmaxScratchPerRow * sizeof(int32_t));
        argmax_val_.alloc(dev0_, head_rows * kArgmaxScratchPerRow * sizeof(float));
        nonfinite_.alloc(dev0_, head_rows * sizeof(int32_t));

        auto map_routes = [&](int g) {
            if (M > 1) route_cache_[g].alloc(g ? dev1_ : dev0_, routes * sizeof(ExpertRoute));
            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&jobs_[g]), routes * sizeof(ExpertRoute),
                                      hipHostMallocMapped | hipHostMallocPortable), "route descriptors");
            hip_require(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_jobs_[g]), jobs_[g], 0), "map routes");
        };
        map_routes(0);
        if (dev1_ >= 0) {
            hip_require(hipSetDevice(dev1_), "set dev1 init");
            gpu1_exp_x_.alloc(dev1_, M * cfg.moe_latent_size * sizeof(float));
            gpu1_exp_h_.alloc(dev1_, routes * 4096 * sizeof(float));
            gpu1_exp_y_.alloc(dev1_, routes * cfg.moe_latent_size * sizeof(float));
            gpu1_x_q8_.alloc(dev1_, q8_32_bytes(M, cfg.moe_latent_size));
            if (prefill_gpu_stream_) {
                if (ordered_buckets()) {
                    peer_csr_.alloc(dev1_, M, routes);
                    gpu1_bucket_sum_.alloc(dev1_, M * cfg.moe_latent_size * sizeof(float));
                }
                gpu1_tiles_buf_.alloc(dev1_, routes * sizeof(ExpertBucketTile));
                gpu1_toks_buf_.alloc(dev1_, routes * sizeof(int32_t));
                gpu1_wts_buf_.alloc(dev1_, routes * sizeof(float));
                hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_peer_tiles_), routes * sizeof(ExpertBucketTile), hipHostMallocPortable), "h_peer_tiles");
                hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_peer_toks_), routes * sizeof(int32_t), hipHostMallocPortable), "h_peer_toks");
                hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_peer_wts_), routes * sizeof(float), hipHostMallocPortable), "h_peer_wts");
            }
            // The Q8_32 hidden scratch [routes, 4096/32] (40 B/block = 1.25 B/elem) aliases gpu1_exp_h_ (4 B/elem).
            static_assert(sizeof(Q8Block32) == 40, "Q8BlockDev layout");
            map_routes(1);
            void *host, *device;
            hip_require(nemo_host_malloc(&host, sizeof(int), hipHostMallocMapped | hipHostMallocCoherent), "peer flag");
            h_gpu1_done_flag_ = static_cast<volatile int*>(host);
            hip_require(hipHostGetDevicePointer(&device, host, 0), "map peer flag");
            d_gpu1_done_flag_ = static_cast<volatile int*>(device);
            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&h_gpu1_out_),
                                      routes * cfg.moe_latent_size * sizeof(float), hipHostMallocPortable), "peer results");
            // Persistent decode and two-token verification doorbell.
            bool want_persistent = true;
            if (const char* v = std::getenv("MOFU_NEMO_PERSISTENT_PEER")) want_persistent = (v[0] != '0');
            if (want_persistent) {
                void * db_h = nullptr;
                void * db_d = nullptr;
                if (nemo_host_malloc(&db_h, sizeof(PeerDoorbell),
                                  hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable) == hipSuccess &&
                    hipHostGetDevicePointer(&db_d, db_h, 0) == hipSuccess) {
                    h_db_ = static_cast<PeerDoorbell*>(db_h);
                    d_db_ = static_cast<PeerDoorbell*>(db_d);
                    std::memset(h_db_, 0, sizeof(PeerDoorbell));
                    gpu1_bar_.alloc(dev1_, 4 * sizeof(uint32_t));
                    hip_require(rdna4::runtime::clear_device(gpu1_bar_.ptr, 4 * sizeof(uint32_t)), "zero gpu1 bar");
                    gpu1_r_cache_.alloc(dev1_, std::min<size_t>(routes, PeerDoorbell::max_routes) * sizeof(ExpertRoute));
                    int cu_cnt = 16, wall_khz = 100000;
                    (void)hipDeviceGetAttribute(&cu_cnt, hipDeviceAttributeMultiprocessorCount, dev1_);
                    (void)hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, dev1_);
                    // Reserve room for the display and keep the barrier participants co-resident.
                    peer_blocks_ = std::clamp((cu_cnt * 3) / 4, 4, 16);
                    peer_timeout_ticks_ = static_cast<uint64_t>(wall_khz > 0 ? wall_khz : 100000) * 500ull; // 500 ms guard
                    persistent_peer_ = true;
                } else {
                    if (db_h) (void)nemo_host_free(db_h);
                    (void)hipGetLastError();
                }
            }
            hip_require(hipSetDevice(dev0_), "back dev0 init");
        }

        // Pinned + coherent mapped host buffers for tiny (3 KiB/tok) shortcut MoE handoff & embeddings.
        // Zero-SDMA direct GPU reads/writes eliminate 4 WDDM DMA engine switches per MoE layer on M=1 decode!
        hip_require(hipSetDevice(dev0_), "set dev0");
        constexpr unsigned kMapFlags = hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable;
        hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_embd_), M * D * sizeof(float), kMapFlags), "h_embd");
        hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_ids_), M * cfg.n_expert_used * sizeof(int32_t), kMapFlags), "h_ids");
        hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_wts_), M * cfg.n_expert_used * sizeof(float), kMapFlags), "h_wts");
        hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_lat_in_), M * cfg.moe_latent_size * sizeof(float), kMapFlags), "h_lat_in");
        hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_lat_out_), M * cfg.moe_latent_size * sizeof(float), kMapFlags), "h_lat_out");
        hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_verify_groups_),
                                     size_t(cfg.n_layers) * sizeof(VerifyExpertGroups), kMapFlags), "h_verify_groups");
        hip_require(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_h_embd_), h_embd_, 0), "d_h_embd");
        hip_require(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_h_ids_), h_ids_, 0), "d_h_ids");
        hip_require(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_h_wts_), h_wts_, 0), "d_h_wts");
        hip_require(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_h_lat_in_), h_lat_in_, 0), "d_h_lat_in");
        hip_require(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_h_lat_out_), h_lat_out_, 0), "d_h_lat_out");
        hip_require(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_h_verify_groups_), h_verify_groups_, 0),
                    "d_h_verify_groups");
        hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_best_id_), head_rows * sizeof(int32_t)), "h_best_id");
        hip_require(nemo_host_malloc(reinterpret_cast<void **>(&h_nonfinite_), head_rows * sizeof(int32_t)), "h_nonfinite");
        void * rf_h = nullptr;
        void * rf_d = nullptr;
        hip_require(nemo_host_malloc(&rf_h, sizeof(int32_t), hipHostMallocMapped | hipHostMallocCoherent), "h_ready_flag");
        h_ready_flag_ = static_cast<volatile int32_t *>(rf_h);
        hip_require(hipHostGetDevicePointer(&rf_d, rf_h, 0), "d_ready_flag");
        d_ready_flag_ = static_cast<volatile int32_t *>(rf_d);
        *h_ready_flag_ = 0;

        const uint32_t nt = model_->pool->size();
        cpu_h_scratch_.resize(static_cast<size_t>(std::max<uint32_t>(nt, 10u)) * 4096);
        cpu_hq8_scratch_.resize(routes * (4096 / QK_MXFP4));
        cpu_y_partials_.resize(routes * cfg.moe_latent_size);
        // Pinned + portable: also the verbatim GPU1 input of Q8_32-parity peer prefill.
        hip_require(nemo_host_malloc(reinterpret_cast<void**>(&cpu_x_q8_), q8_32_bytes(M, cfg.moe_latent_size),
                                  hipHostMallocPortable), "x_q8");
        buckets_.reserve(cfg.n_expert);
        cpu_jobs_.reserve(cfg.n_expert_used);
        reduction_.resize(routes);
        verify_ids_.assign(size_t(cfg.n_layers) * kVerifyRoutesMax, -1);
        verify_on_gpu_.assign(size_t(cfg.n_layers) * kVerifyMax, 0);
        verify_layer_seen_.assign(size_t(cfg.n_layers), 0);
        prefill_peer_ = prefill_peer_policy();
        prefill_peer_explicit_ = (std::getenv("MOFU_NEMO_PREFILL_PEER") != nullptr);
        decode_peer_ = decode_peer_policy_from_env();
        if (persistent_peer_) {
            if (!std::getenv("MOFU_NEMO_DECODE_PEER_MIN")) decode_peer_.min_routes = 1;
            if (!std::getenv("MOFU_NEMO_PEER_RTT_US")) decode_peer_.rtt_floor_us = 35.0;
        }
        peer_precision_ = peer_precision_policy();
        if (const char* v = std::getenv("MOFU_NEMO_SAVE_PROFILE")) save_profile_ = v[0] != '\0';
        if (const char* v = std::getenv("MOFU_NEMO_PEER_CHECK")) peer_check_ = v[0] && v[0] != '0';
        if (const char* v = std::getenv("MOFU_NEMO_PROFILE")) {
            profile_enabled_ = v[0] && v[0] != '0';
            profile_detail_ = std::string_view(v) == "2";
        }
        graph_enabled_ = !profile_enabled_ && !model_->exact && env_long("MOFU_NEMO_GRAPH", 1, 0, 1) != 0;
        if (graph_enabled_) step_args_.alloc(dev0_, sizeof(DecodeStepArgs));
        bool has_attention = false;
        for (int il = 0; il < cfg.n_layers; ++il) {
            has_attention |= !cfg.is_recr(il);
            if (cfg.is_moe(il) || il == cfg.n_layers - 1) {
                dense_segments_.push_back({il + 1, has_attention});
                has_attention = false;
            }
        }
        if (profile_enabled_) {
            profiler_.init(cfg.n_layers);
            profile_events_ = std::make_unique<ForwardEvents>(cfg.n_layers);
            if (persistent_peer_) profile_peer_watch_ = std::make_unique<PeerProfileWatch>(h_db_);
        }
        if (peer_check_) {
            peer_j_.resize(routes);
            peer_buckets_.reserve(cfg.n_expert);
        }
        reset_locked();
        const char* tile = model_->bucket == BucketMode::Bf16 ? "bf16" :
                           model_->bucket == BucketMode::Fp16 ? "fp16" :
                           ordered_buckets() ? "scalar_ordered" : "legacy";
        const bool use_stage2 = prefill_gpu_stream_ && model_->stage2 && model_->pool->size() > 1 &&
                                model_->cpu_ops->isa == CpuMxfp4Isa::Avx512Vnni;
        std::fprintf(stderr, "[mofu] nemochonk: bucket=%s stream=%s stage-pairs=%d pin-cap<=%zu MiB dense_graph=%d\n",
                     tile, use_stage2 ? "stage2" : prefill_gpu_stream_ ? "legacy" : "off",
                     stage_capacity_, configured_pin_limit() / MiB, int(graph_enabled_));
        if (dev1_ >= 0) {
            peer_ = std::thread([this] {
                if (profile_enabled_) peer_loop<true>();
                else peer_loop<false>();
            });
            std::fprintf(stderr, "[mofu] nemochonk: prefill peer=%s (M>=%d) decode peer=%s (min=%d rtt=%.0fus%s) "
                         "precision=%s%s%s\n",
                         !prefill_peer_explicit_ && prefill_gpu_stream_ ? "0 (capped peer for streaming)" : prefill_peer_name(prefill_peer_),
                         kPrefillPeerMinTokens,
                         decode_peer_name(decode_peer_.mode), decode_peer_.min_routes, decode_peer_.rtt_floor_us,
                         persistent_peer_ ? " persistent" : "",
                         peer_precision_name(peer_precision_), peer_check_ ? " PEER_CHECK=1" : "",
                         profile_detail_ ? " PROFILE=2" : profile_enabled_ ? " PROFILE=1" : "");
        } else if (profile_enabled_) {
            std::fprintf(stderr, "[mofu] nemochonk: single-gpu PROFILE=%d\n", profile_detail_ ? 2 : 1);
        }
    }

public:
    // --autotune (transfer_tune.hpp): the experts of a prompt layer through the streamed path, with fixed routes [M][K] for each
    // layer and the schedule `plan`, timed on the GPU stream from the first copy to the last sum, the CPU buckets and the host
    // reduce included (run_experts returns after them). Replay effects: placement, the mover, the move budget and the route
    // counts stay as they were. Microseconds per layer; nothing if prompts do not stream here.
    struct TransferTrace {
        int layer = 0;
        std::vector<int32_t> ids;
    };
    std::vector<double> replay_transfer(const TransferPlan& plan, std::span<const TransferTrace> traces, int M, unsigned warmup, unsigned timed) {
        std::lock_guard lock(model_->session_mutex);
        const auto& cfg = model_->cfg;
        const int K = cfg.n_expert_used, L = cfg.moe_latent_size;
        if (!prefill_gpu_stream_ || traces.empty() || M < 64 || M > int(max_batch_)) return {};
        hip_require(hipSetDevice(dev0_), "set dev0");
        struct Restore {
            NemoSession& s;
            TransferPlan plan;
            ~Restore() { s.set_transfer(plan); }
        } restore{*this, transfer_};
        set_transfer(plan);
        if (!replay_inputs_) { // Defined latent rows of a usual size, on the GPU and for the CPU buckets.
            hip_require(hipMemsetD32Async(latent_in_buf_.ptr, 0x3d800000, size_t(M) * L, s0_), "replay inputs");
            std::fill_n(h_lat_in_, size_t(M) * L, 0.0625f);
            replay_inputs_ = true;
        }
        std::vector<const void*> layers;
        for (const auto& t : traces) layers.push_back(&t);
        auto samples = rdna4::runtime::time_layers_hip(s0_, layers, warmup, timed, [&](const void* p) {
            const auto& t = *static_cast<const TransferTrace*>(p);
            std::copy(t.ids.begin(), t.ids.end(), h_ids_);
            std::fill_n(h_wts_, size_t(M) * K, 1.0f / float(K));
            (void)run_experts<false>(t.layer, model_->layers[t.layer], M, L, cfg.n_ff_exp[t.layer], ForwardKind::Replay, false);
        });
        if (copy_s0_) hip_require(hipStreamSynchronize(copy_s0_), "replay copies");
        hip_require(hipStreamSynchronize(s0_), "replay");
        return samples;
    }

    ~NemoSession() override {
        if (profile_enabled_ && !profiler_.empty()) {
            profiler_.print(stderr, dev1_ >= 0 ? "dual" : "single");
        }
        release_resources();
    }

private:
    void release_resources() noexcept {
        profile_peer_watch_.reset();
        if (peer_.joinable()) {
            while (slot_.load() == Busy) std::this_thread::yield();
            slot_.store(Stop);
            slot_.notify_one();
            peer_.join();
        }
        if (copy_s0_) { (void)hipSetDevice(dev0_); (void)hipStreamSynchronize(copy_s0_); }
        if (s0_) {
            (void)hipSetDevice(dev0_);
            (void)hipStreamSynchronize(s0_);
            for (auto& segment : dense_segments_)
                for (auto& shape : segment.exec)
                    for (auto& sparse_pair : shape)
                        for (auto exec : sparse_pair)
                            if (exec) (void)hipGraphExecDestroy(exec);
            for (auto& shape : whole_step_)
                for (auto& sparse_pair : shape)
                    for (auto exec : sparse_pair)
                        if (exec) (void)hipGraphExecDestroy(exec);
            done0_.reset();
            (void)hipStreamDestroy(s0_);
        }
        profile_events_.reset();
        if (df2_exec_) { (void)hipSetDevice(dev0_); (void)hipGraphExecDestroy(df2_exec_); df2_exec_ = nullptr; }
        if (h_df2_anchor_) (void)nemo_host_free(std::exchange(h_df2_anchor_, nullptr));
        if (h_df2_picks_) (void)nemo_host_free(std::exchange(h_df2_picks_, nullptr));
        if (mtp_embd_ready_) (void)hipEventDestroy(mtp_embd_ready_);
        done_copy0_.reset();
        if (copy_s0_) (void)hipStreamDestroy(copy_s0_);
        if (s1_) { (void)hipSetDevice(dev1_); (void)hipStreamSynchronize(s1_); }
        release_stage_buffers();
        for (int i = 0; i < 2; ++i) {
            if (stage_copy_ev_[i]) { (void)hipSetDevice(dev0_); (void)hipEventDestroy(stage_copy_ev_[i]); }
            if (stage_comp_ev_[i]) { (void)hipSetDevice(dev0_); (void)hipEventDestroy(stage_comp_ev_[i]); }
        }
        for (int i = 0; i < 4; ++i) {
            if (stage_meta_ev_[i]) { (void)hipSetDevice(dev0_); (void)hipEventDestroy(stage_meta_ev_[i]); }
        }
        if (h_peer_tiles_) (void)nemo_host_free(h_peer_tiles_);
        if (h_peer_toks_) (void)nemo_host_free(h_peer_toks_);
        if (h_peer_wts_) (void)nemo_host_free(h_peer_wts_);
        if (s1_) { (void)hipSetDevice(dev1_); done1_.reset(); (void)hipStreamDestroy(s1_); }
        if (h_gpu1_done_flag_) (void)nemo_host_free(const_cast<int*>(h_gpu1_done_flag_));
        if (h_db_) (void)nemo_host_free(h_db_);
        if (h_logits_) (void)hipHostFree(h_logits_);
        for (auto job : jobs_) if (job) (void)nemo_host_free(job);
        if (h_embd_) (void)nemo_host_free(h_embd_);
        if (h_ids_) (void)nemo_host_free(h_ids_);
        if (h_wts_) (void)nemo_host_free(h_wts_);
        if (h_lat_in_) (void)nemo_host_free(h_lat_in_);
        if (h_lat_out_) (void)nemo_host_free(h_lat_out_);
        if (h_verify_groups_) (void)nemo_host_free(h_verify_groups_);
        if (h_block_stage_) (void)nemo_host_free(h_block_stage_);
        if (h_block_steps_) (void)nemo_host_free(h_block_steps_);
        if (h_records_) (void)nemo_host_free(h_records_);
        if (h_all_ids_) (void)nemo_host_free(h_all_ids_);
        if (cpu_x_q8_) (void)nemo_host_free(cpu_x_q8_);
        if (h_gpu1_out_) (void)nemo_host_free(h_gpu1_out_);
        if (h_best_id_) (void)nemo_host_free(h_best_id_);
        if (h_nonfinite_) (void)nemo_host_free(h_nonfinite_);
        if (h_ready_flag_) (void)nemo_host_free(const_cast<int32_t *>(h_ready_flag_));
    }

public:
    void reset() override {
        std::lock_guard lock(model_->session_mutex);
        reset_locked();
    }

    std::span<const int32_t> committed_tokens() const override { return ledger_.committed(); }
    bool needs_prefix_checkpoints() const override { return true; }
    bool accepts_images() const override { return true; }
    std::span<const rdna4::ImageInput> images() const override { return images_; }
    rdna4::ExpertCacheStats expert_cache_stats() const override { return experts_; }
    void set_images(std::span<const rdna4::ImageInput> images) override {
        std::lock_guard lock(model_->session_mutex);
        rdna4::runtime::check_images(images, context_);
        images_.assign(images.begin(), images.end());
    }

    void save_prefix_checkpoint() override {
        std::lock_guard lock(model_->session_mutex);
        if (ledger_.poisoned() || pos_ <= 0 || ckpts_.max_slots() == 0) return;
        const size_t mtp_b = model_->mtp.loaded ? mtp_h_last_.bytes : 0;
        const size_t total_b = conv_states_.bytes + ssm_states_.bytes + mtp_b;
        if (total_b == 0) return;
        hip_require(hipSetDevice(dev0_), "set dev0 checkpoint");
        hip_require(hipStreamSynchronize(s0_), "sync checkpoint");
        mtp_embd_pending_ = false;
        std::vector<std::byte> blob(total_b);
        hip_require(hipMemcpy(blob.data(), conv_states_.ptr, conv_states_.bytes, hipMemcpyDeviceToHost), "save conv ckpt");
        hip_require(hipMemcpy(blob.data() + conv_states_.bytes, ssm_states_.ptr, ssm_states_.bytes, hipMemcpyDeviceToHost),
                    "save ssm ckpt");
        if (mtp_b) {
            hip_require(hipMemcpy(blob.data() + conv_states_.bytes + ssm_states_.bytes, mtp_h_last_.ptr, mtp_b,
                                  hipMemcpyDeviceToHost), "save mtp ckpt");
        }
        ckpts_.save(static_cast<std::size_t>(pos_), std::move(blob));
    }

    std::size_t rewind_prefix(std::size_t max_keep) override {
        std::lock_guard lock(model_->session_mutex);
        if (ledger_.poisoned() || !max_keep || max_keep > ledger_.size() || max_keep > static_cast<std::size_t>(pos_))
            return 0;
        if (max_keep == static_cast<std::size_t>(pos_)) {
            draft_ms_ = verify_ms_ = 0.0;
            return max_keep;
        }
        const auto* ckpt = ckpts_.find_best(max_keep);
        if (!ckpt) return 0;
        const size_t mtp_b = model_->mtp.loaded ? mtp_h_last_.bytes : 0;
        if (ckpt->blob.size() != conv_states_.bytes + ssm_states_.bytes + mtp_b) return 0;
        if (peer_.joinable()) {
            while (slot_.load(std::memory_order_acquire) == Busy) _mm_pause();
            if (slot_.load(std::memory_order_acquire) == Failed) return 0;
        }
        if (s1_) {
            hip_require(hipSetDevice(dev1_), "set dev1 rewind");
            hip_require(hipStreamSynchronize(s1_), "sync peer rewind");
        }
        hip_require(hipSetDevice(dev0_), "set dev0 rewind");
        if (copy_s0_) hip_require(hipStreamSynchronize(copy_s0_), "drain copy0 rewind");
        hip_require(hipStreamSynchronize(s0_), "drain s0 rewind");
        try {
            hip_require(hipMemcpyAsync(conv_states_.ptr, ckpt->blob.data(), conv_states_.bytes, hipMemcpyHostToDevice, s0_),
                        "restore conv ckpt");
            hip_require(hipMemcpyAsync(ssm_states_.ptr, ckpt->blob.data() + conv_states_.bytes, ssm_states_.bytes,
                                       hipMemcpyHostToDevice, s0_), "restore ssm ckpt");
            if (mtp_b) {
                hip_require(hipMemcpyAsync(mtp_h_last_.ptr, ckpt->blob.data() + conv_states_.bytes + ssm_states_.bytes,
                                           mtp_b, hipMemcpyHostToDevice, s0_), "restore mtp ckpt");
            }
            hip_require(hipStreamSynchronize(s0_), "sync rewind");
            // The drafter's context ends at the checkpoint too (its pending rows below it are flushed first).
            df2_rewind(static_cast<int32_t>(ckpt->pos));
        } catch (...) {
            ledger_.mark_poisoned();
            throw;
        }
        mtp_embd_pending_ = false;
        pos_ = static_cast<int32_t>(ckpt->pos);
        if (df2_) {
            pacer_.restart();
            df2_window_.reset();
        }
        ledger_.truncate(ckpt->pos);
        ckpts_.prune_after(ckpt->pos);
        draft_ms_ = verify_ms_ = 0.0;
        return ckpt->pos;
    }

    void prefill(std::span<const int32_t> tokens, std::span<float> logits) override {
        std::lock_guard lock(model_->session_mutex);
        require(!ledger_.poisoned(), "reset required after failed NemoChonk step");
        require(!tokens.empty(), "prefill tokens empty");
        require(pos_ + tokens.size() <= context_, "prefill exceeds context");
        require(logits.size() == static_cast<size_t>(model_->cfg.n_vocab), "logits size mismatch");
        rdna4::runtime::check_part(images_, static_cast<size_t>(pos_), tokens.size());
        ledger_.begin_write(tokens.size());
        if (tokens.size() >= 64 && model_->mover) model_->budget.recover(); // A long prompt brings experts of its own.
        size_t done = 0;
        const bool track_mtp = model_->mtp.loaded;
        if (track_mtp && pos_ > 0)
            mtp_fill_kv(tokens.first(1), static_cast<const float *>(mtp_h_last_.ptr), pos_ - 1);
        while (done < tokens.size()) {
            const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(max_batch_, tokens.size() - done));
            const bool want_logits = (done + chunk == tokens.size());
            const int32_t chunk_pos = pos_;
            run_forward(tokens.subspan(done, chunk), want_logits ? logits : std::span<float>{}, false, ForwardKind::Prefill);
            if (track_mtp) {
                // Fill blk.40 KV for pairs (tokens[t+1], h[t]) across this chunk (skipping FFN/experts).
                const uint32_t pairs = want_logits ? chunk - 1 : chunk;
                if (pairs > 0)
                    mtp_fill_kv(tokens.subspan(done + 1, pairs), static_cast<const float *>(mtp_h_saved_.ptr), chunk_pos);
                if (want_logits) {
                    save_mtp_hidden(chunk - 1);
                    hip_require(hipStreamSynchronize(s0_), "sync mtp prefill");
                    mtp_embd_pending_ = false;
                }
            }
            done += chunk;
        }
        ledger_.commit(tokens);
    }

    void decode(int32_t token, std::span<float> logits) override {
        std::lock_guard lock(model_->session_mutex);
        require(!ledger_.poisoned(), "reset required after failed NemoChonk step");
        require(static_cast<uint32_t>(pos_ + 1) <= context_, "decode exceeds context");
        require(logits.size() == static_cast<size_t>(model_->cfg.n_vocab), "logits size mismatch");
        ledger_.begin_write(1);
        decode_one(token, logits, false);
        ledger_.commit_one(token);
    }

    bool has_greedy_decode() const override { return true; }

    int32_t decode_greedy(int32_t token) override {
        std::lock_guard lock(model_->session_mutex);
        require(!ledger_.poisoned(), "reset required after failed NemoChonk step");
        require(static_cast<uint32_t>(pos_ + 1) <= context_, "decode exceeds context");
        ledger_.begin_write(1);
        const int32_t out = decode_one(token, {}, true);
        ledger_.commit_one(token);
        return out;
    }

    double last_draft_ms() const override { return draft_ms_; }
    double last_verify_ms() const override { return verify_ms_; }
    rdna4::Bytes extra_vram_bytes() const override {
        return mtp_extra_vram_ + conv_snap_.bytes + ssm_snap_.bytes + (df2_ ? model_->df2.arena.bytes + df2_arena_.bytes : 0);
    }

    rdna4::SpeculativeBlock decode_greedy(int32_t token, unsigned max_predictions) override {
        return run_speculative(token, max_predictions, true);
    }

    rdna4::SpeculativeBlock decode_greedy_fast(int32_t token, unsigned max_predictions) override {
        return run_speculative(token, max_predictions, false);
    }

    // ---- Multi-row verification (rdna4::NemoChonkVerify and Session batch verification) ----
    // Stage A1 bit-exact multi-row verification is single-GPU; dual-GPU keeps M=2 for internal native MTP only.
    int public_verify_capacity() const noexcept {
        return external_verify_capacity(verify_capacity_, model_->exact, dev1_ >= 0);
    }

    unsigned verify_capacity() const override { return static_cast<unsigned>(public_verify_capacity()); }

    void verify_rows(std::span<const int32_t> rows, std::span<int32_t> preds, std::span<float> logits) override {
        std::lock_guard lock(model_->session_mutex);
        require(!ledger_.poisoned(), "reset required after failed NemoChonk step");
        require(dev1_ < 0, "NemoChonk multi-row verification requires single-GPU");
        require(preds.size() == rows.size(), "NemoChonk verification preds size");
        if (profile_enabled_) verify_forward<true>(rows, preds.data(), logits);
        else verify_forward<false>(rows, preds.data(), logits);
    }

    void commit_verified(unsigned keep) override {
        std::lock_guard lock(model_->session_mutex);
        require(dev1_ < 0, "NemoChonk multi-row verification requires single-GPU");
        commit_verify(static_cast<int>(keep), [&](const PendingVerify& pv) {
            track_mtp_rows(std::span<const int32_t>(pv.tokens.data(), keep), pv.old_pos);
        });
    }

    void replay(std::span<const int32_t> tokens) override {
        std::lock_guard lock(model_->session_mutex);
        require(!ledger_.poisoned(), "reset required after failed NemoChonk step");
        replay_locked(tokens);
    }

    unsigned batch_verify_width() const override {
        const int cap = public_verify_capacity();
        return cap >= 2 ? static_cast<unsigned>(cap) : 0;
    }

    unsigned verify_greedy(int32_t token, std::span<const int32_t> draft, int32_t& next) override {
        std::lock_guard lock(model_->session_mutex);
        require(!ledger_.poisoned(), "reset required after failed NemoChonk step");
        require(draft.size() < batch_verify_width(), "NemoChonk verify width exceeded");
        const auto t0 = Clock::now();
        draft_ms_ = 0.0;
        if (draft.empty()) {
            require(static_cast<uint32_t>(pos_ + 1) <= context_, "decode exceeds context");
            ledger_.begin_write(1);
            next = decode_one(token, {}, true);
            ledger_.commit_one(token);
            verify_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return 0;
        }
        std::array<int32_t, kVerifyMax> rows{token};
        std::copy(draft.begin(), draft.end(), rows.begin() + 1);
        const size_t M = draft.size() + 1;
        std::array<int32_t, kVerifyMax> preds{};
        if (profile_enabled_) verify_forward<true>(std::span<const int32_t>(rows.data(), M), preds.data(), {});
        else verify_forward<false>(std::span<const int32_t>(rows.data(), M), preds.data(), {});
        unsigned accepted = 0;
        while (accepted < draft.size() && preds[accepted] == draft[accepted]) ++accepted;
        commit_verify(static_cast<int>(accepted + 1), [&](const PendingVerify& pv) {
            track_mtp_rows(std::span<const int32_t>(pv.tokens.data(), accepted + 1), pv.old_pos);
        });
        next = preds[accepted];
        verify_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return accepted;
    }

    bool supports_sampled_decode() const override { return model_->mtp.loaded || df2_; }

    bool has_dflash() const override { return df2_; }
    void draft_block(int32_t anchor, std::span<int32_t> tokens, std::span<float> probs) override {
        std::lock_guard lock(model_->session_mutex);
        require(!ledger_.poisoned(), "reset required after failed NemoChonk step");
        require(df2_, "NemoChonk DFlash-2 drafter is not loaded");
        const int count = static_cast<int>(std::min({tokens.size(), probs.size(), size_t(df2_layout_.block - 1)}));
        df2_draft_locked(anchor, count, tokens.data(), probs.data());
    }
    rdna4::SpeculativeBlock decode_sampled(int32_t token, unsigned max_predictions, rdna4::Sampler& sampler,
                                           std::span<const int32_t> history) override {
        const auto recent = sampler.recent(history);
        sample_window_.assign(recent.begin(), recent.end());
        return run_speculative(token, max_predictions, true, &sampler);
    }

private:
    void release_stage_buffers() noexcept {
        gpu0_stage_split_.release();
        for (int i = 0; i < 2; ++i) {
            gpu0_stage_raw_[i].release();
            if (h_stage_raw_[i]) (void)nemo_host_free(std::exchange(h_stage_raw_[i], nullptr));
        }
        for (int i = 0; i < 4; ++i) {
            gpu0_tiles_buf_[i].release();
            gpu0_toks_buf_[i].release();
            gpu0_wts_buf_[i].release();
            stage_csr_[i].release();
            if (h_tiles_[i]) (void)nemo_host_free(std::exchange(h_tiles_[i], nullptr));
            if (h_btoks_[i]) (void)nemo_host_free(std::exchange(h_btoks_[i], nullptr));
            if (h_bwts_[i]) (void)nemo_host_free(std::exchange(h_bwts_[i], nullptr));
        }
    }

    bool ordered_buckets() const { return model_->bucket != BucketMode::Legacy; }

    bool wmma_buckets() const {
        return model_->bucket == BucketMode::Bf16 || model_->bucket == BucketMode::Fp16;
    }

    int bucket_tile_width() const { return model_->block_experts ? kBlockTile : wmma_buckets() ? 16 : 8; }

    int partition_tiles(ExpertBucketTile* tiles, int count) const {
        if (!wmma_buckets() || model_->block_experts) return 0;
        return static_cast<int>(std::partition(tiles, tiles + count, [](const ExpertBucketTile& tile) {
            return tile.count > 4;
        }) - tiles);
    }

    void project_buckets(hipStream_t stream, const uint8_t* base, const ExpertBucketTile* tiles,
                         int n_tiles, int n_wmma, const int32_t* tokens, const float* weights,
                         const float* x, float* h, float* y, int latent, int ff,
                         const ExpertSlotDesc* slots) const {
        const auto stride = model_->pair_bytes;
        const auto up = model_->up_bytes;
        const auto clamp = model_->cfg.relu_clamp;
        if (ordered_buckets()) {
            launch_bucket16(stream, base, stride, up, tiles, n_wmma, tokens, weights,
                            x, h, y, latent, ff, clamp, model_->bucket == BucketMode::Fp16, slots);
            hip_require(hipGetLastError(), "WMMA expert bucket");
            launch_mxfp4_bucket_peer(stream, base, stride, up, tiles + n_wmma, n_tiles - n_wmma,
                                     tokens, weights, x, h, y, latent, ff, clamp, slots);
        } else {
            launch_mxfp4_bucket_local(stream, base, stride, up, tiles, n_tiles, tokens, weights,
                                      x, h, y, latent, ff, clamp, slots);
        }
        hip_require(hipGetLastError(), "scalar expert bucket");
    }

    void project_dense(DenseView w, const float* x, float* y, int M, bool add = false) {
        if (model_->exact)
            launch_bf16_linear(s0_, static_cast<const uint16_t*>(w.data), x, y, M, w.N, w.K, add);
        else
            launch_dense(s0_, w, x, y, M, add);
    }

    // rows: decode numerics (verify_policy.hpp decode_rows).
    void project_ffn_up(DenseView w, const float* x, float* y, int M, bool rows) {
        const float clamp = model_->cfg.relu_clamp;
        if (w.kind == DenseKind::Blocks) {
            launch_dense_blocks(s0_, w, x, y, M, false, clamp);
        } else if (rows && w.kind == DenseKind::Q8) {
            launch_dense_q8_up_act(s0_, w, x, y, M, clamp);
        } else {
            project_dense(w, x, y, M);
            launch_relu_clamp_sqr_inplace(s0_, y, M * w.N, clamp);
        }
    }

    // A BF16 matrix [N, K]. Decode-numerics rows share one weight read and keep the one-row kernel's chain for every row.
    void project_bf16(const uint16_t* w, const float* x, float* y, int M, int N, int K, bool rows) {
        if (rows && M >= 2 && K % 8 == 0) launch_dense(s0_, DenseView{w, nullptr, N, K}, x, y, M, false);
        else launch_bf16_linear(s0_, w, x, y, M, N, K);
    }

    template<size_t Count>
    void project_dense_multi(const Proj (&projs)[Count], const float* x, int K, int M = 1) {
        if (M == 1 && model_->dense_kind == DenseKind::BF16) {
            Bf16ProjDesc legacy[Count];
            for (size_t i = 0; i < Count; ++i)
                legacy[i] = {static_cast<const uint16_t*>(projs[i].w.data), projs[i].y, projs[i].w.N};
            launch_bf16_linear_multi(s0_, legacy, Count, x, K);
        } else {
            Multi multi{};
            multi.count = Count;
            multi.K = K;
            std::copy_n(projs, Count, multi.p);
            launch_dense_multi(s0_, multi, x, M);
        }
    }

    // Caller holds model_->session_mutex. Safe after an exception escaped a
    // previous forward: drains the peer worker and both streams before the
    // recurrent/KV state is cleared, then rewinds the mapped ready-flag sequence.
    void reset_locked() {
        if (model_->mover) model_->budget.recover();
        // A verification that failed or was never committed leaves nothing behind: no rows, routes or prepared moves.
        pending_verify_.state = VerifyState::Idle;
        std::fill(verify_layer_seen_.begin(), verify_layer_seen_.end(), uint8_t(0));
        model_->drop_moves();
        images_.clear();
        ledger_.begin_reset();
        ckpts_.clear();
        if (profile_enabled_ && !profiler_.empty()) {
            profiler_.print(stderr, dev1_ >= 0 ? "dual-reset" : "single-reset");
            profiler_.clear();
        }
        if (peer_.joinable()) {
            while (slot_.load(std::memory_order_acquire) == Busy) _mm_pause();
            if (slot_.load(std::memory_order_acquire) == Failed) std::rethrow_exception(peer_error_);
        }
        if (s1_) {
            hip_require(hipSetDevice(dev1_), "set dev1");
            hip_require(hipStreamSynchronize(s1_), "sync peer reset");
        }
        pos_ = 0;
        hip_require(hipSetDevice(dev0_), "set dev0");
        if (copy_s0_) hip_require(hipStreamSynchronize(copy_s0_), "drain copy0");
        hip_require(hipStreamSynchronize(s0_), "drain reset");
        hip_require(hipMemsetAsync(conv_states_.ptr, 0, conv_states_.bytes, s0_), "zero conv");
        hip_require(hipMemsetAsync(ssm_states_.ptr, 0, ssm_states_.bytes, s0_), "zero ssm");
        hip_require(hipMemsetAsync(k_caches_.ptr, 0, k_caches_.bytes, s0_), "zero k");
        hip_require(hipMemsetAsync(v_caches_.ptr, 0, v_caches_.bytes, s0_), "zero v");
        hip_require(hipMemsetAsync(idx_k_caches_.ptr, 0, idx_k_caches_.bytes, s0_), "zero idx_k");
        if (route_done_.ptr) hip_require(hipMemsetAsync(route_done_.ptr, 0, route_done_.bytes, s0_), "zero route_done");
        if (idx_select_buf_.ptr)
            hip_require(hipMemsetAsync(idx_select_buf_.ptr, 0, idx_select_buf_.bytes, s0_), "zero idx_select");
        if (model_->mtp.loaded) {
            hip_require(hipMemsetAsync(mtp_k_cache_.ptr, 0, mtp_k_cache_.bytes, s0_), "zero mtp k");
            hip_require(hipMemsetAsync(mtp_v_cache_.ptr, 0, mtp_v_cache_.bytes, s0_), "zero mtp v");
            hip_require(hipMemsetAsync(mtp_idx_k_cache_.ptr, 0, mtp_idx_k_cache_.bytes, s0_), "zero mtp idx_k");
            draft_ms_ = verify_ms_ = 0.0;
        }
        if (df2_) {
            // The rings keep their bytes; the bounds make them empty.
            df2_pending_ = {};
            df2_swa_lo_ = df2_full_lo_ = df2_written_ = 0;
            pacer_.restart();
            df2_window_.reset();
            draft_ms_ = verify_ms_ = 0.0;
        }
        hip_require(hipStreamSynchronize(s0_), "sync reset");
        mtp_embd_pending_ = false;
        // All signal_flag writes have retired; restart the sequence so a long-lived
        // session can never wrap int32 and spin on a stale (negative) target.
        ready_seq_ = 0;
        *h_ready_flag_ = 0;
        ledger_.finish_reset();
    }

    std::shared_ptr<ModelState> model_;
    uint32_t context_ = 4096;

    // Single producer, single consumer. Busy publishes the entire packet,
    // Idle releases both mapped descriptors and the pinned result buffer.
    enum { Idle, Busy, Failed, Stop };
    static_assert(std::atomic<int>::is_always_lock_free);
    std::atomic<int> slot_{Idle};
    PrefillPeer prefill_peer_ = PrefillPeer::Off;
    DecodePeerPolicy decode_peer_;
    bool profile_enabled_ = false, profile_detail_ = false;
    struct DenseSegment {
        int end; // exclusive, ending at a MoE rendezvous or at the end of the model
        bool has_attention;
        // By width M - 1 (decode numerics), dense/sparse MQA, and with/without verification snapshots.
        hipGraphExec_t exec[kVerifyMax][2][2]{};
    };
    bool graph_enabled_ = false;
    DevBuf step_args_;
    std::vector<DenseSegment> dense_segments_;
    NemoProfiler profiler_;
    std::unique_ptr<ForwardEvents> profile_events_;
    std::unique_ptr<PeerProfileWatch> profile_peer_watch_;
    ProfileClock::time_point peer_profile_done_;
    std::thread peer_;
    std::exception_ptr peer_error_;
    int peer_m_ = 0, peer_n_ = 0, peer_tiles_ = 0;
    bool peer_q8_ = false;      // published with Busy: this packet uses the Q8_32-parity kernels
    bool peer_bucket_ = false;  // published with Busy: bucketed prefill accumulated into [M, L]
    PeerPrecision peer_precision_ = PeerPrecision::Q8;
    bool peer_check_ = false;   // MOFU_NEMO_PEER_CHECK=1: re-run GPU1 prefill routes on the CPU and report drift
    std::vector<int> peer_j_, peer_buckets_;
    DevBuf gpu1_x_q8_;
    volatile int *h_gpu1_done_flag_ = nullptr, *d_gpu1_done_flag_ = nullptr;
    ExpertRoute *jobs_[2]{}, *d_jobs_[2]{};
    DevBuf counters_, route_cache_[2];
    using Clock = ProfileClock;
    Clock::time_point submitted_;
    double peer_elapsed_us_ = 0, roundtrip_us_[11]{};

    // For prefill, stage once per layer rather than fetching a mapped descriptor
    // over PCIe from every block. Decode keeps the tiny direct mapped packet.
    const ExpertRoute* device_routes(int g, int m, int count, hipStream_t stream) {
        if (m == 1) return d_jobs_[g];
        hip_require(hipMemcpyAsync(route_cache_[g].ptr, jobs_[g], count*sizeof(ExpertRoute),
                                   hipMemcpyHostToDevice, stream), "prefill routes");
        return static_cast<const ExpertRoute*>(route_cache_[g].ptr);
    }
    rdna4::runtime::ExpertBatchGrouper groups_;
    rdna4::runtime::HeterogeneousLayerCost cost_;
    std::vector<int> buckets_;
    std::vector<std::pair<int,float>> cpu_jobs_;
    std::vector<const float*> reduction_;
    // One entry a CPU expert of a decode-numerics MoE layer: up to every route of a verification.
    struct RowSync {
        std::atomic<int> next_up{}, up_rem[kVerifyRoutesMax]{}, next_dn[kVerifyRoutesMax]{};
    } rows_;

    template<bool Profile>
    void peer_loop() noexcept {
        try {
            hip_require(hipSetDevice(dev1_), "bind peer");
            const auto& cfg = model_->cfg;
            int L = cfg.moe_latent_size;
            for (;;) {
                int s = slot_.load(std::memory_order_acquire);
                if (s == Idle) {
                    // Spin briefly before OS wait so back-to-back MoE layers (~200 us apart) avoid WDDM/OS wake jitter.
                    for (int spin = 0; spin < 4000 && (s = slot_.load(std::memory_order_acquire)) == Idle; ++spin)
                        _mm_pause();
                    if (s == Idle) {
                        slot_.wait(Idle, std::memory_order_acquire);
                        s = slot_.load(std::memory_order_acquire);
                    }
                }
                if (s == Stop) return;
                *h_gpu1_done_flag_ = 0;
                const auto* base = static_cast<const uint8_t*>(model_->exp_cache_gpu[1].ptr);
                const auto* slots = model_->device_slots(1);
                if (peer_bucket_) {
                    hip_require(hipMemcpyAsync(gpu1_exp_x_.ptr, h_lat_in_, size_t(peer_m_) * L * sizeof(float),
                                               hipMemcpyHostToDevice, s1_), "peer bucket x");
                    hip_require(hipMemcpyAsync(gpu1_tiles_buf_.ptr, h_peer_tiles_, size_t(peer_tiles_) * sizeof(ExpertBucketTile),
                                               hipMemcpyHostToDevice, s1_), "peer bucket tiles");
                    hip_require(hipMemcpyAsync(gpu1_toks_buf_.ptr, h_peer_toks_, size_t(peer_n_) * sizeof(int32_t),
                                               hipMemcpyHostToDevice, s1_), "peer bucket toks");
                    hip_require(hipMemcpyAsync(gpu1_wts_buf_.ptr, h_peer_wts_, size_t(peer_n_) * sizeof(float),
                                               hipMemcpyHostToDevice, s1_), "peer bucket wts");
                    auto* partial = static_cast<float*>(gpu1_exp_y_.ptr);
                    auto* sum = ordered_buckets() ? static_cast<float*>(gpu1_bucket_sum_.ptr) : partial;
                    if (ordered_buckets()) peer_csr_.upload(s1_, peer_m_, peer_n_);
                    hip_require(hipMemsetAsync(sum, 0, size_t(peer_m_) * L * sizeof(float), s1_), "peer bucket zero");
                    project_buckets(s1_, base, static_cast<const ExpertBucketTile*>(gpu1_tiles_buf_.ptr),
                                    peer_tiles_, peer_wmma_tiles_,
                                    static_cast<const int32_t*>(gpu1_toks_buf_.ptr),
                                    static_cast<const float*>(gpu1_wts_buf_.ptr),
                                    static_cast<const float*>(gpu1_exp_x_.ptr),
                                    static_cast<float*>(gpu1_exp_h_.ptr), partial, L, 4096, slots);
                    if (ordered_buckets()) peer_csr_.reduce(s1_, partial, sum, peer_m_, L);
                    hip_require(hipGetLastError(), "peer bucket reduce");
                    hip_require(hipMemcpyAsync(h_gpu1_out_, sum, size_t(peer_m_) * L * sizeof(float),
                                               hipMemcpyDeviceToHost, s1_), "peer bucket d2h");
                } else {
                    const auto* routes = device_routes(1, peer_m_, peer_n_, s1_);
                    if (peer_q8_) {
                        // Q8_32 parity: upload the CPU's quantized blocks verbatim (1.25 B/elem instead of 4).
                        hip_require(hipMemcpyAsync(gpu1_x_q8_.ptr, cpu_x_q8_, q8_32_bytes(peer_m_, L),
                                                   hipMemcpyHostToDevice, s1_), "peer q8 input");
                        launch_mxfp4_peer_grouped_q8(s1_, base, model_->pair_bytes, model_->up_bytes, routes, peer_n_,
                            gpu1_x_q8_.ptr, gpu1_exp_h_.ptr, static_cast<float*>(gpu1_exp_y_.ptr), L, 4096, cfg.relu_clamp, slots);
                    } else {
                        hip_require(hipMemcpyAsync(gpu1_exp_x_.ptr, h_lat_in_, size_t(peer_m_) * L * sizeof(float),
                                                   hipMemcpyHostToDevice, s1_), "peer input");
                        launch_mxfp4_peer_grouped(s1_, base, model_->pair_bytes, model_->up_bytes, routes, peer_n_,
                            static_cast<const float*>(gpu1_exp_x_.ptr), static_cast<float*>(gpu1_exp_h_.ptr),
                            nullptr, static_cast<float*>(gpu1_exp_y_.ptr), L, 4096, cfg.relu_clamp, slots);
                    }
                    hip_require(hipGetLastError(), "peer grouped");
                    hip_require(hipMemcpyAsync(h_gpu1_out_, gpu1_exp_y_.ptr, size_t(peer_n_) * L * sizeof(float),
                                               hipMemcpyDeviceToHost, s1_), "peer output");
                }
                launch_signal_flag(s1_, d_gpu1_done_flag_, 1);
                hip_require(hipGetLastError(), "peer signal");
                done1_.submit(s1_);
                for (unsigned spin = 0; !*h_gpu1_done_flag_; ++spin) {
                    if ((spin & 4095) == 4095) {
                        const auto status = hipStreamQuery(s1_);
                        if (status != hipErrorNotReady) hip_require(status, "peer stream completion");
                    }
                    _mm_pause();
                }
                if (peer_m_ == 1 || Profile) {
                    const auto done = Clock::now();
                    if (peer_m_ == 1)
                        peer_elapsed_us_ = std::chrono::duration<double, std::micro>(done - submitted_).count();
                    if constexpr (Profile) peer_profile_done_ = done;
                }
                slot_.store(Idle, std::memory_order_release);
            }
        } catch (...) {
            peer_error_ = std::current_exception();
            (void)hipStreamSynchronize(s1_);
            slot_.store(Failed, std::memory_order_release);
        }
    }

    template<bool Verify = false>
    // Verify: the CPU buckets of M decode-numerics rows. Each expert's weights are read once for its tokens (gemvn), and every
    // token keeps the one-token chain (gemv), so each route's partial equals the one a one-token decode gives it.
    void decode_cpu(const LayerWeights& lw, int L, int ff, bool x_quantized = false, int M = 1) {
        const size_t n_cpu_jobs = Verify ? buckets_.size() : cpu_jobs_.size();
        require(n_cpu_jobs <= size_t(kVerifyRoutesMax) && M >= 1 && M <= kVerifyMax, "NemoChonk CPU rows exceed kVerifyRoutesMax");
        if (!x_quantized) quantize_f32_to_q8_32(h_lat_in_, cpu_x_q8_, (Verify ? M : 1) * L);
        const int32_t nb_in = L / QK_MXFP4;
        const int32_t nb_ff = ff / QK_MXFP4;
        const size_t up_stride = static_cast<size_t>(ff) * nb_in;
        const size_t dn_stride = static_cast<size_t>(L) * nb_ff;
        constexpr int32_t kUpChunk = 256;
        constexpr int32_t kDnChunk = 64;
        const int32_t up_per_exp = ff / kUpChunk;
        const int32_t dn_per_exp = L / kDnChunk;
        auto job = [&](int j) {
            if constexpr (Verify) {
                const int b = buckets_[j];
                const int first = groups_.offsets[b];
                return std::array{groups_.active_experts[b], first, groups_.offsets[b + 1] - first};
            } else {
                return std::array{cpu_jobs_[j].first, j, 1};
            }
        };
        auto* rs = &rows_;
        rs->next_up.store(0, std::memory_order_relaxed);
        for (size_t j = 0; j < n_cpu_jobs; ++j) {
            rs->up_rem[j].store(up_per_exp, std::memory_order_relaxed);
            rs->next_dn[j].store(0, std::memory_order_relaxed);
        }
        // Chunks come from counters, so a worker that wakes late may stay out.
        model_->pool->run_dynamic([&](uint32_t) {
            const auto & ops = *model_->cpu_ops;
            const int32_t total_up = static_cast<int32_t>(n_cpu_jobs) * up_per_exp;
            while (true) {
                const int32_t c = rs->next_up.fetch_add(1, std::memory_order_relaxed);
                if (c >= total_up) break;
                const int32_t j = c / up_per_exp;
                const int32_t r0 = (c % up_per_exp) * kUpChunk;
                const auto [eid, first, count] = job(j);
                const auto* up = lw.up_exp(size_t(eid), up_stride) + size_t(r0) * nb_in;
                float h_tile[Verify ? kVerifyMax * kUpChunk : 1];
                float* h[kVerifyMax] = {Verify ? h_tile : cpu_h_scratch_.data() + size_t(first) * ff + r0};
                const Q8Block32* x[kVerifyMax] = {cpu_x_q8_};
                if constexpr (Verify) {
                    for (int t = 0; t < count; ++t) {
                        h[t] = h_tile + t * kUpChunk;
                        x[t] = cpu_x_q8_ + groups_.token_indices[first + t] * nb_in;
                    }
                }
                if (Verify && count >= 2) ops.gemvn(up, x, h, count, kUpChunk, L);
                else ops.gemv(up, x[0], h[0], kUpChunk, L);
                for (int t = 0; t < count; ++t) {
                    for (int i = 0; i < kUpChunk; ++i) h[t][i] = relu_clamp_sqr(h[t][i], model_->cfg.relu_clamp);
                    quantize_f32_to_q8_32(h[t], cpu_hq8_scratch_.data() + size_t(first + t) * nb_ff + r0 / QK_MXFP4,
                                          kUpChunk);
                }
                rs->up_rem[j].fetch_sub(1, std::memory_order_release);
            }
            while (true) {
                bool all_done = true;
                bool did_work = false;
                for (size_t j = 0; j < n_cpu_jobs; ++j) {
                    if (rs->up_rem[j].load(std::memory_order_acquire) > 0) {
                        all_done = false;
                        continue;
                    }
                    const int32_t dc = rs->next_dn[j].fetch_add(1, std::memory_order_relaxed);
                    if (dc < dn_per_exp) {
                        all_done = false;
                        did_work = true;
                        const int32_t r0 = dc * kDnChunk;
                        const auto [eid, first, count] = job(static_cast<int>(j));
                        const auto* down = lw.down_exp(size_t(eid), dn_stride) + size_t(r0) * nb_ff;
                        float* y = cpu_y_partials_.data() + size_t(first) * L + r0;
                        const auto* hq = cpu_hq8_scratch_.data() + size_t(first) * nb_ff;
                        if (Verify && count >= 2) {
                            const Q8Block32* x[kVerifyMax]{};
                            float* out[kVerifyMax]{};
                            for (int t = 0; t < count; ++t) x[t] = hq + size_t(t) * nb_ff, out[t] = y + size_t(t) * L;
                            ops.gemvn(down, x, out, count, kDnChunk, ff);
                        } else {
                            ops.gemv(down, hq, y, kDnChunk, ff);
                        }
                        for (int t = 0; t < count; ++t) {
                            const float wt = Verify ? groups_.weights[first + t] : cpu_jobs_[j].second;
                            for (int i = 0; i < kDnChunk; ++i) y[size_t(t) * L + i] *= wt;
                        }
                    }
                }
                if (all_done) break;
                if (!did_work) {
#ifdef _WIN32
                    _mm_pause();
#else
                    std::this_thread::yield();
#endif
                }
            }
        });
    }

    // Quantizes h_lat_in_ [M, L] into cpu_x_q8_ (row-parallel for prefill; bit-identical to one serial call).
    void quantize_latent_q8(int M, int L) {
        if (M <= 2) {
            quantize_f32_to_q8_32(h_lat_in_, cpu_x_q8_, M * L);
            return;
        }
        const uint32_t nt = model_->pool->size();
        model_->pool->run([&](uint32_t tid) {
            const size_t t0 = size_t(M) * tid / nt, t1 = size_t(M) * (tid + 1) / nt;
            if (t1 > t0)
                quantize_f32_to_q8_32(h_lat_in_ + t0 * L, cpu_x_q8_ + t0 * (L / QK_MXFP4), int32_t((t1 - t0) * L));
        });
    }

    // Batched CPU experts for the given expert buckets; route j lands in cpu_y_partials_[j] (disjoint per bucket).
    void run_cpu_buckets(const std::vector<int>& list, const LayerWeights& lw, int L, int ff) {
        const auto& cfg = model_->cfg;
        std::atomic<int> next{};
        model_->pool->run([&](uint32_t tid) {
            for (;;) {
                int idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= int(list.size())) break;
                int b = list[idx], j = groups_.offsets[b];
                const size_t e = size_t(groups_.active_experts[b]), blocks = size_t(ff) * (L/QK_MXFP4);
                run_expert_mxfp4_batch_cpu(*model_->cpu_ops, lw.up_exp(e, blocks),
                    lw.down_exp(e, blocks), cpu_x_q8_, cpu_h_scratch_.data() + tid*4096,
                    cpu_hq8_scratch_.data() + size_t(j)*(ff/QK_MXFP4), cpu_y_partials_.data() + size_t(j)*L,
                    groups_.token_indices.data()+j, groups_.weights.data()+j, groups_.offsets[b+1]-j,
                    L, ff, cfg.relu_clamp);
            }
        });
    }

    // MOFU_NEMO_PEER_CHECK=1 (diagnostic, prefill only): recompute every GPU1 route of this layer with the CPU
    // fold path and report the relative L2 / max-abs error of the GPU1 partials. Expected: ~1e-6 with
    // MOFU_NEMO_PEER_PRECISION=q8, ~1e-3..1e-2 with f32 (activation quantization). Anything O(1) is a
    // routing/staging bug, not numerics. GPU1 buckets own disjoint j ranges, so the CPU scratch is free here.
    void check_peer(int il, int M, const LayerWeights& lw, int L, int ff) {
        run_cpu_buckets(peer_buckets_, lw, L, ff);
        double err = 0, norm = 0, max_abs = 0;
        for (int idx = 0; idx < peer_n_; ++idx) {
            const float* gpu = h_gpu1_out_ + size_t(idx) * L;
            const float* cpu = cpu_y_partials_.data() + size_t(peer_j_[idx]) * L;
            for (int d = 0; d < L; ++d) {
                const double diff = double(gpu[d]) - cpu[d];
                err += diff * diff;
                norm += double(cpu[d]) * cpu[d];
                max_abs = std::max(max_abs, std::fabs(diff));
            }
        }
        std::fprintf(stderr, "[mofu] nemochonk peer-check layer=%d M=%d routes=%d precision=%s relL2=%.3e max_abs=%.3e\n",
                     il, M, peer_n_, peer_q8_ ? "q8" : "f32", norm > 0 ? std::sqrt(err / norm) : 0.0, max_abs);
    }

    // The routes of the given tokens of a MoE layer, for the mover, the residency tracker and MOFU_NEMO_SAVE_PROFILE.
    void observe_routes(int il, std::span<const int> ids, int K) {
        const auto& cfg = model_->cfg;
        if (save_profile_) {
            auto& pc = model_->profile_counts;
            if (pc.empty()) pc.assign(static_cast<size_t>(cfg.n_layers) * cfg.n_expert, 0u);
            const size_t base = static_cast<size_t>(il) * cfg.n_expert;
            for (int e : ids) pc[base + static_cast<size_t>(e)] += 1u;
        }
        if (model_->mover) model_->use->observe(il, ids, K);
        else if (model_->opts.inference.placement != rdna4::Placement::Frozen) model_->frequency->observe(il, ids, K);
    }

    // Brings the table of the experts up to date. Once each of them is in a slot or in pinned RAM the GPU finds them by itself, so
    // that a step runs from the embeddings to the head without waiting for the host after every router. False: not yet.
    bool sync_block_records() {
        const auto& cfg = model_->cfg;
        const auto base = reinterpret_cast<uint64_t>(model_->exp_cache_gpu[0].ptr);
        for (int il = 0; il < cfg.n_layers; ++il) {
            if (!cfg.is_moe(il)) continue;
            const auto& lw = model_->layers[il];
            for (int e = 0, id = il * cfg.n_expert; e < cfg.n_expert; ++e, ++id) {
                uint64_t record;
                if (const auto at = model_->exp_table[id]; at.gpu == 0) {
                    record = base + uint64_t(at.slot) * model_->pair_bytes;
                } else {
                    const auto* host = lw.pinned_exp(size_t(e));
                    if (!host) return false;
                    auto& pinned = pinned_at_[size_t(id)];
                    if (pinned.host != host) {
                        void* device = nullptr;
                        hip_require(hipHostGetDevicePointer(&device, const_cast<uint8_t*>(host), 0), "pinned expert");
                        pinned = {host, reinterpret_cast<uint64_t>(device)};
                    }
                    record = pinned.device | 1;
                }
                if (records_[size_t(id)] != record) h_records_[id] = records_[size_t(id)] = record;
            }
        }
        return true;
    }
    // The experts of a layer in such a step, then what launch_reduce_local_rmsnorm_* makes of them.
    void queue_block_experts(int il, int M, int32_t seq, const DecodeStepArgs* graph_step, bool last) {
        const auto& cfg = model_->cfg;
        const auto& lw = model_->layers[il];
        const int K = cfg.n_expert_used, n = M * K, L = cfg.moe_latent_size;
        auto* x = static_cast<g4::block_q8_1*>(block_x8_.ptr);
        auto* step = static_cast<BlockStep*>(block_step_.ptr);
        auto* partials = static_cast<float*>(gpu0_exp_part_.ptr);
        g4::launch_quantize_q8_1(s0_, static_cast<const float*>(latent_in_buf_.ptr), x, M, L);
        const BlockTable table{d_records_ + size_t(il) * cfg.n_expert, static_cast<uint8_t*>(block_places_.ptr), model_->pair_bytes, kBlockPlaces,
                               d_all_ids_ + size_t(il) * kVerifyRoutesMax, last ? d_ready_flag_ : nullptr, seq, graph_step};
        launch_block_resolve(s0_, table, static_cast<const int32_t*>(router_ids_buf_.ptr), static_cast<const float*>(router_wts_buf_.ptr), n, K, step);
        launch_block_copy(s0_, step->groups, n, lw.block.bytes());
        launch_block_step(s0_, lw.block, step->groups, n, step->routes, x, static_cast<g4::block_q8_1*>(block_h8_.ptr), partials, L, cfg.n_ff_exp[il],
                          cfg.relu_clamp);
        const auto* zero = static_cast<const float*>(block_zero_.ptr);
        auto* out = static_cast<float*>(latent_norm_buf_.ptr);
        if (M == 1) {
            launch_reduce_local_rmsnorm_f32(s0_, zero, partials, n, lw.ffn_routed_norm, out, L, cfg.rms_eps);
        } else {
            VerifyLocalMap all{};
            for (int i = 0; i < n; ++i) all.index[i] = int8_t(i);
            launch_reduce_local_rmsnorm_rows(s0_, zero, partials, all, M, K, lw.ffn_routed_norm, out, L, cfg.rms_eps);
        }
    }
    // Routes of a decode forward, or the kept rows of a verification, and how many of them a GPU ran from VRAM. They steer
    // the move budget and are counted for /api/status. The others ran on the CPU, or were copied in when experts are blocks.
    void tally_routes(int routes, int on_gpu) {
        const auto missed = std::uint64_t(routes - on_gpu);
        experts_.hits += std::uint64_t(on_gpu);
        experts_.misses += missed;
        if (!model_->block_experts) experts_.cpu_fallbacks += missed;
        if (model_->mover) model_->budget.count(routes, on_gpu);
    }
    // Waits for the last routes of such a step and tells the mover about all of them, as run_experts does after each router.
    void take_block_routes(int M, int32_t seq, const ForwardEffects& effects) {
        const auto& cfg = model_->cfg;
        const int K = cfg.n_expert_used, n = M * K;
        for (unsigned spins = 0; *h_ready_flag_ < seq; ++spins) {
            _mm_pause();
            if ((spins & 0xffffu) != 0xffffu) continue;
            const auto status = hipStreamQuery(s0_);
            if (status != hipErrorNotReady) hip_require(status, "nemochonk step");
            if (status == hipSuccess) require(*h_ready_flag_ >= seq, "nemochonk step signal missing");
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        for (int il = 0; il < cfg.n_layers; ++il) {
            if (!cfg.is_moe(il)) continue;
            int32_t ids[kVerifyRoutesMax];
            std::copy_n(h_all_ids_ + size_t(il) * kVerifyRoutesMax, n, ids);
            if (effects.observe_now) observe_routes(il, {ids, size_t(n)}, K);
            if (effects.observe_on_commit) {
                std::copy_n(ids, n, verify_ids_.data() + size_t(il) * kVerifyRoutesMax);
                verify_layer_seen_[il] = 1;
            }
            const auto* table = model_->exp_table.data() + il * cfg.n_expert;
            int hits = 0;
            for (int t = 0; t < M; ++t) {
                const auto here = int(std::count_if(ids + t * K, ids + (t + 1) * K, [&](int e) { return table[e].gpu == 0; }));
                if (effects.budget_on_commit) verify_on_gpu_[size_t(il) * kVerifyMax + t] = uint8_t(here);
                hits += here;
            }
            if (effects.budget_now) tally_routes(n, hits);
        }
    }

    // One token, or the rows of a verification, whose experts are blocks as in the file: all of them on GPU 0. Those without a
    // slot are copied to a place in VRAM first, from pinned RAM or the staging buffer. Every route gets its own partial, whatever
    // slots there are. Steps come here while some experts are not in pinned RAM, and to be profiled; see sync_block_records().
    template<bool Profile>
    int run_block_step(int il, const LayerWeights& lw, int M, int L, int ff, const ForwardEffects& effects) {
        const auto& cfg = model_->cfg;
        const auto* table = model_->exp_table.data() + il * cfg.n_expert;
        const int K = cfg.n_expert_used, n = M * K, count = int(groups_.active_experts.size());
        require(n <= kVerifyRoutesMax, "too many expert routes");
        auto& step = h_block_steps_[il];
        const auto* step_dev = d_block_steps_ + il;
        uint8_t* on_gpu = effects.budget_on_commit ? verify_on_gpu_.data() + size_t(il) * kVerifyMax : nullptr;
        if (on_gpu) std::fill_n(on_gpu, M, uint8_t(0));
        int hot = 0, hits = 0, cold[kVerifyRoutesMax], n_cold = 0;
        for (int b = 0; b < count; ++b) {
            const auto at = table[groups_.active_experts[b]];
            const int first = groups_.offsets[b], end = groups_.offsets[b + 1];
            for (int j = first; j < end; ++j) {
                step.routes[j] = {groups_.token_indices[j], groups_.weights[j], groups_.route_indices[j], 0};
                verify_local_.index[j] = int8_t(j);
                if (on_gpu && at.gpu == 0) ++on_gpu[groups_.token_indices[j]];
            }
            if (at.gpu == 0) {
                const auto record = static_cast<const uint8_t*>(model_->exp_cache_gpu[0].ptr) + size_t(at.slot) * model_->pair_bytes;
                step.groups[hot++] = {reinterpret_cast<uint64_t>(record), 0, first, end - first};
                hits += end - first;
            } else {
                cold[n_cold++] = b;
            }
        }
        if (effects.budget_now) tally_routes(n, hits);
        std::fill_n(h_lat_out_, size_t(M) * L, 0.f);
        auto* events = Profile ? profile_events_.get() : nullptr;
        const auto start = Profile ? events->record(s0_) : nullptr;
        auto* x = static_cast<g4::block_q8_1*>(block_x8_.ptr);
        g4::launch_quantize_q8_1(s0_, static_cast<const float*>(latent_in_buf_.ptr), x, M, L);
        const auto run = [&](int first, int groups) {
            launch_block_step(s0_, lw.block, step_dev->groups + first, groups, step_dev->routes, x, static_cast<g4::block_q8_1*>(block_h8_.ptr),
                              static_cast<float*>(gpu0_exp_part_.ptr), L, ff, cfg.relu_clamp);
        };
        if (hot) {
            run(0, hot);
            if (n_cold) done0_.submit(s0_); // It works on these while the others are collected.
        }
        for (int from = 0; from < n_cold; from += kBlockPlaces) {
            const int places = std::min(kBlockPlaces, n_cold - from);
            int unpinned[kBlockPlaces], n_unpinned = 0;
            for (int p = 0; p < places; ++p) {
                const int b = cold[from + p], first = groups_.offsets[b];
                const auto* pinned = lw.pinned_exp(size_t(groups_.active_experts[b]));
                void* source = d_block_stage_ + size_t(p) * model_->pair_bytes;
                if (pinned) hip_require(hipHostGetDevicePointer(&source, const_cast<uint8_t*>(pinned), 0), "pinned expert");
                else unpinned[n_unpinned++] = p;
                step.groups[hot + from + p] = {reinterpret_cast<uint64_t>(block_places_.ptr) + size_t(p) * model_->pair_bytes,
                                               reinterpret_cast<uint64_t>(source), first, groups_.offsets[b + 1] - first};
            }
            if (n_unpinned) {
                if (from) hip_require(hipStreamSynchronize(s0_), "expert staging"); // The last copies read the same places.
                const auto fill = [&](int i) {
                    model_->copy_record(lw, size_t(groups_.active_experts[cold[from + unpinned[i]]]),
                                        h_block_stage_ + size_t(unpinned[i]) * model_->pair_bytes);
                };
                if (n_unpinned == 1) fill(0);
                else {
                    std::atomic<int> next{0};
                    model_->pool->run([&](uint32_t) {
                        for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n_unpinned;) fill(i);
                    });
                }
            }
            const auto copying = Profile ? events->record(s0_) : nullptr;
            launch_block_copy(s0_, step_dev->groups + hot + from, places, lw.block.bytes());
            const auto copied = Profile ? events->record(s0_) : nullptr;
            run(hot + from, places);
            if constexpr (Profile) {
                events->sum(copying, copied, events->stats.layers[il].stream_h2d_ms);
                events->sum(copied, events->record(s0_), events->stats.layers[il].stream_gpu_ms);
            }
        }
        if constexpr (Profile) {
            auto& layer = events->stats.layers[il];
            ++layer.calls;
            layer.gpu0_hits += hits;
            layer.cpu_misses += n - hits;
            events->moe[il].local_done = events->record(s0_);
            events->sum(start, events->moe[il].local_done, layer.gpu0_local_ms);
            events->moe[il].host_join = Clock::now();
        }
        done0_.submit(s0_);
        return n;
    }

    // rows: decode numerics (verify_policy.hpp). The routes reach the mover as the kind says (forward_effects).
    template<bool Profile>
    int run_experts(int il, const LayerWeights& lw, int M, int L, int ff, ForwardKind kind, bool rows) {
        const auto& cfg = model_->cfg;
        const ForwardEffects effects = forward_effects(kind, M);
        const int K = cfg.n_expert_used, n = M * K;
        const auto* table = model_->exp_table.data() + il * cfg.n_expert;
        std::span<const int> ids(h_ids_, size_t(n));
        groups_.group(ids, {h_wts_, size_t(n)}, K);
        if (effects.observe_now) observe_routes(il, ids, K);
        if (effects.observe_on_commit) {
            std::copy_n(h_ids_, n, verify_ids_.data() + size_t(il) * kVerifyRoutesMax);
            verify_layer_seen_[il] = 1;
        }

        const bool host_backed = lw.host_up_exps != nullptr && lw.host_down_exps != nullptr;
        if (model_->block_experts && (M == 1 || rows)) return run_block_step<Profile>(il, lw, M, L, ff, effects);
        const bool streamed_prefill = (M >= 64 || model_->block_experts) && prefill_gpu_stream_ && host_backed;
        // Decode numerics never use the Q8_32-parity peer (prefill only).
        const bool peer_q8 = effects.prefill_peer && !rows && peer_uses_q8(peer_precision_, M);
        // A dead W1 row can still set the Q8 hidden block scale. Use the original
        // weights on the CPU for these routes when the peer uses grouped Q8.
        const bool fold_pruned_q8 = model_->device_slots(1) && !streamed_prefill && peer_q8;
        auto residency = [&](ExpertSlotLoc loc) -> int {
            if (fold_pruned_q8 && loc.gpu == 1 &&
                model_->compact_slots[1][loc.slot].desc.kind != ExpertSlotKind::Dense)
                return -1;
            return loc.gpu;
        };
        int local = 0, peer = 0;
        for (int e : ids) {
            local += table[e].gpu == 0;
            peer += residency(table[e]) == 1;
        }
        // Frozen scheduling must never vary with OS wakeups or timing noise. A measured round trip is for Auto alone: one slow
        // sample keeps the peer out, and a peer that gets no work is never measured again.
        const bool adapt = effects.timing && M == 1 && decode_peer_.mode == DecodePeer::Auto &&
                           model_->opts.inference.placement != rdna4::Placement::Frozen;
        // Prefill and decode use separate peer policies (prefill_policy.hpp). By default
        // multi-token prefill folds GPU1 routes into the batched CPU GEMM: every routed
        // expert keeps its mmap host copy even when GPU1 holds one.
        bool offload = false;
        const bool prefill_policy = effects.prefill_peer && M >= kPrefillPeerMinTokens;
        const PeerRoute decision = prefill_policy
            ? peer_route(prefill_peer_, M, host_backed, peer)
            : decode_peer_route(decode_peer_, peer, host_backed);
        switch (decision) {
        case PeerRoute::Offload: offload = true; break;
        case PeerRoute::Fold: offload = false; break;
        case PeerRoute::CostModel: {
            const double rtt_us = !prefill_policy
                ? decode_peer_roundtrip(decode_peer_, adapt, adapt && peer < int(std::size(roundtrip_us_)) ? roundtrip_us_[peer] : 0.0)
                : 0.0;
            offload = cost_.admit(local, n-local-peer, peer, size_t(M)*L*sizeof(float),
                                  size_t(peer)*L*sizeof(float), rtt_us);
            break;
        }
        }
        // The share of decode routes that a GPU runs steers the move budget. Prefill and replay are not counted, a
        // verification counts its committed rows only (commit_verify).
        if (effects.budget_now) tally_routes(n, local + (offload ? peer : 0));
        auto* events = Profile ? profile_events_.get() : nullptr;
        auto* lp = Profile ? &events->stats.layers[il] : nullptr;
        auto* sample = Profile ? &events->moe[il] : nullptr;
        auto count_routes = [&](int on_local, int on_peer, int on_cpu) {
            ++lp->calls;
            lp->gpu0_hits += on_local;
            lp->gpu1_hits += on_peer;
            lp->cpu_misses += on_cpu;
            if (on_peer) ++lp->gpu1_dispatches;
            else if (peer) ++lp->gpu1_skipped_to_cpu;
        };
        // Overlap resident GPU work, streamed experts and CPU tail buckets during prefill.
        if (streamed_prefill) {
            const size_t n_blk = static_cast<size_t>(ff) * (L / QK_MXFP4);
            const size_t raw_up = lw.up_each, raw_dn = lw.down_each;
            const int max_chunk_routes = static_cast<int>(gpu0_exp_h_.bytes / (size_t(ff) * sizeof(float)));
            const auto* x_dev = static_cast<const float*>(latent_in_buf_.ptr);
            auto* h_dev = static_cast<float*>(gpu0_exp_h_.ptr);
            auto* y_dev = static_cast<float*>(gpu0_exp_y_.ptr);

            hip_require(hipMemsetAsync(y_dev, 0, size_t(M) * L * sizeof(float), s0_), "zero bucket y");

            const bool use_peer_bucket = (dev1_ >= 0 && peer > 0 && h_peer_tiles_ != nullptr &&
                                          (!prefill_peer_explicit_ || prefill_peer_ != PrefillPeer::Off));
            std::vector<PrefillBucket> buckets;
            buckets.reserve(groups_.active_experts.size());
            for (size_t b = 0; b < groups_.active_experts.size(); ++b)
                buckets.push_back({groups_.offsets[b + 1] - groups_.offsets[b],
                                   table[groups_.active_experts[b]].gpu});
            const bool cap_peer = prefill_peer_ != PrefillPeer::On || model_->exact;
            auto stream_policy = prefill_stream_policy(M, model_->exact, prefill_gpu_min_, prefill_gpu_share_);
            if (transfer_split_) { // Resolved by set_transfer(): the default schedule leaves the policy as it is.
                const auto split = apply_transfer({stream_policy.min_bucket, stream_policy.share}, transfer_);
                stream_policy.min_bucket = split.min_bucket;
                stream_policy.share = split.share;
            }
            const auto plan = model_->block_experts ? plan_buckets(buckets, false, false, 1, 1.0)
                                                    : plan_buckets(buckets, use_peer_bucket, cap_peer, stream_policy.min_bucket, stream_policy.share);
            if (model_->block_experts) g4::launch_fp32_to_f16(s0_, x_dev, static_cast<uint16_t*>(block_x16_.ptr), int64_t(M) * L);
            const auto& gpu0_bkts = plan.local;
            const auto& gpu1_bkts = plan.peer;
            const auto& stream_bkts = plan.streamed;
            const auto& cpu_bkts = plan.cpu;
            const int gpu0_res_routes = plan.local_routes, gpu1_res_routes = plan.peer_routes;
            const int streamed_routes = plan.streamed_routes;
            require(gpu0_res_routes + gpu1_res_routes + streamed_routes + plan.cpu_routes == n,
                    "invalid prefill route partition");

            // Fill reduction_ pointers: only CPU buckets need per-route partials; GPU1 adds 1 [M, L] buffer.
            std::fill_n(reduction_.begin(), n, nullptr);
            for (int b : cpu_bkts) {
                for (int j = groups_.offsets[b]; j < groups_.offsets[b + 1]; ++j) {
                    reduction_[groups_.route_indices[j]] = cpu_y_partials_.data() + size_t(j) * L;
                }
            }

            if constexpr (Profile) count_routes(gpu0_res_routes + streamed_routes, gpu1_res_routes, plan.cpu_routes);
            const bool have_peer = use_peer_bucket && !gpu1_bkts.empty();
            Clock::time_point t_peer_start;

            // 1. Dispatch GPU1 (RX 9060 XT) bucketed resident experts asynchronously!
            if (have_peer) {
                if constexpr (Profile) t_peer_start = Clock::now();
                int p_tiles = 0, p_routes = 0;
                for (int b : gpu1_bkts) {
                    const int j0 = groups_.offsets[b], j1 = groups_.offsets[b + 1];
                    const int cnt = j1 - j0;
                    const int slot = table[groups_.active_experts[b]].slot;
                    const int off0 = p_routes;
                    for (int j = j0; j < j1; ++j) {
                        if (ordered_buckets()) compact_routes_[p_routes] = groups_.route_indices[j];
                        h_peer_toks_[p_routes] = groups_.token_indices[j];
                        h_peer_wts_[p_routes] = groups_.weights[j];
                        ++p_routes;
                    }
                    const int width = bucket_tile_width();
                    for (int t = 0; t < cnt; t += width)
                        h_peer_tiles_[p_tiles++] = {slot, off0 + t, std::min(width, cnt - t), 0};
                }
                if (ordered_buckets())
                    peer_csr_.build(M, K, {compact_routes_.data(), size_t(p_routes)}, route_to_compact_);
                peer_wmma_tiles_ = partition_tiles(h_peer_tiles_, p_tiles);
                peer_m_ = M;
                peer_n_ = p_routes;
                peer_tiles_ = p_tiles;
                peer_q8_ = false;
                peer_bucket_ = true;
                int expected = Idle;
                if (!slot_.compare_exchange_strong(expected, Busy)) {
                    if (expected == Failed) std::rethrow_exception(peer_error_);
                    throw std::logic_error("peer slot busy");
                }
                slot_.notify_one();
            }

            // Quantize activations once for CPU tail buckets (~0.1 ms across 16 cores).
            if (!cpu_bkts.empty()) {
                const auto t_quant = Profile ? Clock::now() : Clock::time_point{};
                quantize_latent_q8(M, L);
                if constexpr (Profile) lp->cpu_ms += profile_ms(Clock::now() - t_quant);
            }

            struct Chunk {
                int experts[kStageBatch]{};
                int unpinned[kStageBatch]{}, n_unpinned = 0; // Places that need the staging buffer.
                int n_exp = 0, n_routes = 0, n_tiles = 0, n_wmma = 0;
            };

            // A block model runs every route on GPU0. Keep partials in submission
            // order, then sum once in router order, independent of changing residency.
            const bool whole_layer = model_->block_experts;
            int submitted = 0;
            // The source offset persists if a single bucket exceeds the hidden scratch.
            auto build_chunk = [&](const std::vector<int>& buckets, size_t& next, int& consumed,
                                   int mbuf, bool staged) {
                Chunk chunk;
                const int width = bucket_tile_width();
                while (next < buckets.size() && (!staged || chunk.n_exp < stage_batch_)) {
                    const int b = buckets[next];
                    const int expert = groups_.active_experts[b];
                    const int first = groups_.offsets[b] + consumed;
                    const int remaining = groups_.offsets[b + 1] - first;
                    const int capacity = max_chunk_routes - chunk.n_routes;
                    if (remaining > capacity && chunk.n_routes) break;
                    const int count = std::min(remaining, capacity);
                    const int slot = staged ? chunk.n_exp : table[expert].slot;
                    if (staged) {
                        if (!lw.pinned_exp(expert)) chunk.unpinned[chunk.n_unpinned++] = slot;
                        chunk.experts[chunk.n_exp++] = expert;
                    }
                    const int offset = chunk.n_routes;
                    for (int j = first; j < first + count; ++j) {
                        if (ordered_buckets()) compact_routes_[submitted + chunk.n_routes] = groups_.route_indices[j];
                        h_btoks_[mbuf][chunk.n_routes] = groups_.token_indices[j];
                        h_bwts_[mbuf][chunk.n_routes++] = groups_.weights[j];
                    }
                    for (int t = 0; t < count; t += width)
                        h_tiles_[mbuf][chunk.n_tiles++] = {slot, offset + t, std::min(width, count - t), 0};
                    if (count < remaining) {
                        consumed += count;
                        break;
                    }
                    consumed = 0;
                    ++next;
                }
                if (ordered_buckets() && !whole_layer)
                    stage_csr_[mbuf].build(M, K, {compact_routes_.data(), size_t(chunk.n_routes)}, route_to_compact_);
                chunk.n_wmma = partition_tiles(h_tiles_[mbuf], chunk.n_tiles);
                return chunk;
            };

            auto wait_host_slot = [&](int buf, bool streaming) {
                if (stage_copy_live_[buf]) {
                    const auto t_wait = Profile && streaming ? Clock::now() : Clock::time_point{};
                    hip_require(hipEventSynchronize(stage_copy_ev_[buf]), "wait staging host slot");
                    stage_copy_live_[buf] = false;
                    if constexpr (Profile)
                        if (streaming) lp->stream_dma_wait_ms += profile_ms(Clock::now() - t_wait);
                }
            };

            // Resident slots fit any layer. A staging batch belongs to just one
            // layer: pack it at its own aligned stride, including the pinned DMA path.
            const size_t stage_stride = model_->block_experts ? lw.block.bytes() : model_->pair_bytes;
            auto submit_chunk = [&](const Chunk& chunk, int buf, int mbuf, const uint8_t* resident_base) {
                const bool staged = resident_base == nullptr;
                if (staged && stage_unpack_live_[buf])
                    hip_require(hipStreamWaitEvent(copy_s0_, stage_comp_ev_[buf], 0), "wait stage unpack");
                if (stage_meta_live_[mbuf])
                    hip_require(hipStreamWaitEvent(copy_s0_, stage_meta_ev_[mbuf], 0), "wait stage metadata");
                const auto copy_start = Profile && staged ? events->record(copy_s0_) : nullptr;
                if (staged) {
                    const size_t record = stage_stride;
                    const auto source = [&](int k) {
                        const auto* p = lw.pinned_exp(chunk.experts[k]);
                        return p ? p : h_stage_raw_[buf] + size_t(k) * record;
                    };
                    for (int k = 0, end; k < chunk.n_exp; k = end) {
                        const auto* from = source(k);
                        for (end = k + 1; end < chunk.n_exp && source(end) == from + size_t(end - k) * record;) ++end;
                        hip_require(hipMemcpyAsync(static_cast<uint8_t*>(gpu0_stage_raw_[buf].ptr) + size_t(k) * record, from,
                                                   size_t(end - k) * record, hipMemcpyHostToDevice, copy_s0_), "stage raw h2d");
                    }
                }
                hip_require(hipMemcpyAsync(gpu0_tiles_buf_[mbuf].ptr, h_tiles_[mbuf],
                                           size_t(chunk.n_tiles) * sizeof(ExpertBucketTile),
                                           hipMemcpyHostToDevice, copy_s0_), "stage tiles");
                hip_require(hipMemcpyAsync(gpu0_toks_buf_[mbuf].ptr, h_btoks_[mbuf],
                                           size_t(chunk.n_routes) * sizeof(int32_t),
                                           hipMemcpyHostToDevice, copy_s0_), "stage toks");
                hip_require(hipMemcpyAsync(gpu0_wts_buf_[mbuf].ptr, h_bwts_[mbuf],
                                           size_t(chunk.n_routes) * sizeof(float),
                                           hipMemcpyHostToDevice, copy_s0_), "stage wts");
                if (ordered_buckets() && !whole_layer) stage_csr_[mbuf].upload(copy_s0_, M, chunk.n_routes);
                if constexpr (Profile)
                    if (staged) events->sum(copy_start, events->record(copy_s0_), lp->stream_h2d_ms);
                hip_require(hipEventRecord(stage_copy_ev_[buf], copy_s0_), "record stage copy");
                stage_copy_live_[buf] = true;
                hip_require(hipStreamWaitEvent(s0_, stage_copy_ev_[buf], 0), "wait stage copy");

                const auto gemm_start = Profile ? events->record(s0_) : nullptr;
                const uint8_t* base = resident_base;
                if (staged && model_->block_experts) {
                    base = static_cast<const uint8_t*>(gpu0_stage_raw_[buf].ptr);
                } else if (staged) {
                    auto* split = static_cast<uint8_t*>(gpu0_stage_split_.ptr);
                    launch_unpack_mxfp4_split_plane(s0_, static_cast<const uint8_t*>(gpu0_stage_raw_[buf].ptr),
                                                    split, chunk.n_exp, model_->pair_bytes, model_->up_bytes, n_blk);
                    hip_require(hipGetLastError(), "unpack staged experts");
                    hip_require(hipEventRecord(stage_comp_ev_[buf], s0_), "record stage unpack");
                    stage_unpack_live_[buf] = true;
                    base = split;
                }
                auto* partial = ordered_buckets() ? static_cast<float*>(gpu0_bucket_part_.ptr) : y_dev;
                const auto* tiles = static_cast<const ExpertBucketTile*>(gpu0_tiles_buf_[mbuf].ptr);
                const auto* tokens = static_cast<const int32_t*>(gpu0_toks_buf_[mbuf].ptr);
                const auto* weights = static_cast<const float*>(gpu0_wts_buf_[mbuf].ptr);
                if (model_->block_experts) {
                    partial += size_t(submitted) * L;
                    submitted += chunk.n_routes;
                    launch_block_tiles(s0_, lw.block, base, staged ? stage_stride : model_->pair_bytes, tiles, chunk.n_tiles, tokens, weights,
                                       static_cast<const uint16_t*>(block_x16_.ptr), reinterpret_cast<uint16_t*>(h_dev), partial, L, ff, cfg.relu_clamp);
                    if (staged) { // The kernels read the staged records themselves.
                        hip_require(hipEventRecord(stage_comp_ev_[buf], s0_), "record staged experts");
                        stage_unpack_live_[buf] = true;
                    }
                } else {
                    project_buckets(s0_, base, tiles, chunk.n_tiles, chunk.n_wmma, tokens, weights, x_dev, h_dev, partial, L, ff,
                                    staged ? nullptr : model_->device_slots(0));
                }
                const auto gemm_end = Profile ? events->record(s0_) : nullptr;
                if (ordered_buckets() && !whole_layer) stage_csr_[mbuf].reduce(s0_, partial, y_dev, M, L);
                hip_require(hipGetLastError(), "stage bucket reduce");
                if constexpr (Profile) {
                    const auto done = ordered_buckets() ? events->record(s0_) : gemm_end;
                    events->sum(gemm_start, gemm_end, staged ? lp->stream_gpu_ms : lp->gpu0_local_ms);
                    if (ordered_buckets()) events->sum(gemm_end, done, lp->reduce_ms);
                    (staged ? sample->stream_done : sample->local_done) = done;
                }
                hip_require(hipEventRecord(stage_meta_ev_[mbuf], s0_), "record stage metadata");
                stage_meta_live_[mbuf] = true;
                done_copy0_.submit(copy_s0_);
                done0_.submit(s0_);
                ++stage_seq_;
            };

            const auto* base0 = static_cast<const uint8_t*>(model_->exp_cache_gpu[0].ptr);
            size_t next_local = 0;
            int local_consumed = 0;
            while (next_local < gpu0_bkts.size()) {
                const int buf = stage_seq_ & 1, mbuf = stage_seq_ & 3;
                wait_host_slot(buf, false);
                submit_chunk(build_chunk(gpu0_bkts, next_local, local_consumed, mbuf, false), buf, mbuf, base0);
            }

            const auto t_par0 = Profile ? Clock::now() : Clock::time_point{};
            std::atomic<int> next_cpu_bkt{0};
            const int n_cpu_bkts = static_cast<int>(cpu_bkts.size());
            // Only the last CPU bucket stamps completion. Stream packers can
            // stay in the pool after the last CPU GEMM has already finished.
            std::conditional_t<Profile, std::atomic<int>, int> cpu_remaining{n_cpu_bkts};
            std::exception_ptr stream_err;
            const bool packing = std::ranges::any_of(stream_bkts, [&](int b) { return !lw.pinned_exp(groups_.active_experts[b]); });
            const bool stage2 = packing && model_->stage2 && model_->pool->size() > 1 &&
                                model_->cpu_ops->isa == CpuMxfp4Isa::Avx512Vnni;
            struct StageWork {
                const Chunk* chunk = nullptr;
                uint8_t* dst = nullptr;
            } work;
            std::atomic<unsigned> pack_total{0}, pack_next{0}, pack_done{0};
            std::atomic<int> pack_in_flight{0};
            const auto* host_up = reinterpret_cast<const uint8_t*>(lw.host_up_exps);
            const auto* host_dn = reinterpret_cast<const uint8_t*>(lw.host_down_exps);
            auto copy_pane = [&](const Chunk& chunk, uint8_t* dst, unsigned pane) {
                const unsigned k = chunk.unpinned[pane / 2];
                const size_t e = chunk.experts[k];
                auto* pair = dst + k * stage_stride;
                auto side = [&](uint8_t* out, const uint8_t* in, size_t bytes) {
                    if (stage2) copy_mxfp4_avx512(out, in, bytes);
                    else std::memcpy(out, in, bytes);
                };
                if (pane & 1) side(pair + lw.pinned_down_at, host_dn + e * raw_dn, raw_dn);
                else side(pair, host_up + e * raw_up, raw_up);
            };
            auto help_pack = [&] {
                if (!stage2 || pack_total.load(std::memory_order_acquire) == 0) return;
                pack_in_flight.fetch_add(1, std::memory_order_seq_cst);
                const unsigned total = pack_total.load(std::memory_order_seq_cst);
                if (total > 0) {
                    const Chunk* ch = work.chunk;
                    uint8_t* dst = work.dst;
                    for (;;) {
                        const unsigned pane = pack_next.fetch_add(1, std::memory_order_relaxed);
                        if (pane >= total) break;
                        copy_pane(*ch, dst, pane);
                        pack_done.fetch_add(1, std::memory_order_release);
                    }
                }
                pack_in_flight.fetch_sub(1, std::memory_order_release);
            };
            auto do_one_cpu_bucket = [&](uint32_t tid) -> bool {
                const int idx = next_cpu_bkt.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_cpu_bkts) return false;
                const int b = cpu_bkts[idx];
                const int j = groups_.offsets[b];
                const size_t e = size_t(groups_.active_experts[b]);
                run_expert_mxfp4_batch_cpu(*model_->cpu_ops, lw.up_exp(e, n_blk),
                    lw.down_exp(e, n_blk), cpu_x_q8_, cpu_h_scratch_.data() + tid * 4096,
                    cpu_hq8_scratch_.data() + size_t(j) * (ff / QK_MXFP4), cpu_y_partials_.data() + size_t(j) * L,
                    groups_.token_indices.data() + j, groups_.weights.data() + j, groups_.offsets[b + 1] - j,
                    L, ff, cfg.relu_clamp);
                if constexpr (Profile)
                    if (cpu_remaining.fetch_sub(1, std::memory_order_relaxed) == 1)
                        sample->cpu_done = Clock::now();
                return true;
            };
            model_->pool->run([&](uint32_t tid) {
                if (tid == 0 && !stream_bkts.empty()) {
                    try {
                        size_t next_stream = 0;
                        int consumed = 0;
                        if constexpr (Profile) sample->stream_start = Clock::now();
                        while (next_stream < stream_bkts.size()) {
                            const int buf = stage_seq_ & 1, mbuf = stage_seq_ & 3;
                            wait_host_slot(buf, true);
                            const auto t_pack = Profile ? Clock::now() : Clock::time_point{};
                            const Chunk chunk = build_chunk(stream_bkts, next_stream, consumed, mbuf, true);
                            const unsigned total = 2u * static_cast<unsigned>(chunk.n_unpinned);
                            if (total > 0) {
                                if (stage2 && chunk.n_unpinned > 1) {
                                    work = {&chunk, h_stage_raw_[buf]};
                                    pack_next.store(0, std::memory_order_relaxed);
                                    pack_done.store(0, std::memory_order_relaxed);
                                    pack_total.store(total, std::memory_order_seq_cst);
                                    for (;;) {
                                        const unsigned pane = pack_next.fetch_add(1, std::memory_order_relaxed);
                                        if (pane >= total) break;
                                        copy_pane(chunk, h_stage_raw_[buf], pane);
                                        pack_done.fetch_add(1, std::memory_order_release);
                                    }
                                    pack_total.store(0, std::memory_order_seq_cst);
                                    while (pack_done.load(std::memory_order_acquire) < total ||
                                           pack_in_flight.load(std::memory_order_acquire) > 0) {
                                        _mm_pause();
                                    }
                                } else {
                                    for (unsigned pane = 0; pane < total; ++pane) copy_pane(chunk, h_stage_raw_[buf], pane);
                                }
                            }
                            if constexpr (Profile) lp->stream_pack_ms += profile_ms(Clock::now() - t_pack);
                            submit_chunk(chunk, buf, mbuf, nullptr);
                        }
                    } catch (...) {
                        pack_total.store(0, std::memory_order_seq_cst);
                        while (pack_in_flight.load(std::memory_order_acquire) > 0) _mm_pause();
                        stream_err = std::current_exception();
                    }
                }
                // All threads (including tid == 0 after streaming finishes!) help finish CPU buckets
                // and opportunistically steal stage2 packing panes between buckets with zero blocking.
                for (;;) {
                    help_pack();
                    if (!do_one_cpu_bucket(tid)) break;
                }
            });
            if (stream_err) std::rethrow_exception(stream_err);
            if constexpr (Profile)
                if (n_cpu_bkts) lp->cpu_ms += profile_ms(sample->cpu_done - t_par0);

            for (int b = 0; b < 2; ++b) wait_host_slot(b, !stream_bkts.empty());
            if (whole_layer) {
                require(submitted == n, "missing block expert routes");
                grouped_csr_.build(M, K, {compact_routes_.data(), size_t(n)}, route_to_compact_);
                grouped_csr_.upload(s0_, M, n);
                grouped_csr_.reduce(s0_, static_cast<const float*>(gpu0_bucket_part_.ptr), y_dev, M, L);
            }
            if (have_peer) {
                wait_peer_stream();
                if constexpr (Profile) {
                    sample->peer_done = peer_profile_done_;
                    const double elapsed = profile_ms(sample->peer_done - t_peer_start);
                    lp->gpu1_peer_ms += elapsed;
                    lp->rtt_us_sum += elapsed * 1000;
                    ++lp->rtt_samples;
                }
            }
            const auto t_red0 = Profile ? Clock::now() : Clock::time_point{};
            const bool avx512 = model_->cpu_ops->isa == CpuMxfp4Isa::Avx512Vnni;
            const uint32_t nt = model_->pool->size();
            model_->pool->run([&](uint32_t tid) {
                const int first = size_t(M) * tid / nt, last = size_t(M) * (tid + 1) / nt;
                for (int t = first; t < last; ++t) {
                    float* dst = h_lat_out_ + size_t(t) * L;
                    const float* initial = have_peer ? h_gpu1_out_ + size_t(t) * L : nullptr;
                    const float* src[PeerDoorbell::max_routes];
                    int count = 0;
                    for (int r = 0; r < K; ++r)
                        if (const auto* p = reduction_[t * K + r]) src[count++] = p;
                    if (avx512 && count) {
                        sum_mxfp4_routes_avx512(dst, initial, src, count, L);
                    } else {
                        if (initial) std::memcpy(dst, initial, size_t(L) * sizeof(float));
                        else std::fill_n(dst, L, 0.f);
                        for (int r = 0; r < count; ++r)
                            for (int d = 0; d < L; ++d) dst[d] += src[r][d];
                    }
                }
            });
            if constexpr (Profile) {
                const double elapsed = profile_ms(Clock::now() - t_red0);
                lp->host_reduce_ms += elapsed;
                lp->reduce_ms += elapsed;
            }
            return gpu0_res_routes + streamed_routes;
        }

        if constexpr (Profile) count_routes(local, offload ? peer : 0, n - local - (offload ? peer : 0));
        cpu_jobs_.clear();
        buckets_.clear();
        const bool use_persistent = offload && peer_active_;
        const bool check = peer_check_ && offload && M > 1 && !use_persistent;
        if (check) peer_buckets_.clear();
        int counts[2]{};
        // Decode-numerics rows: GPU 0 experts by slot for the expert-major kernels, and each route's partial.
        const bool verify_local = rows && M > 1;
        VerifyExpertGroups& vg = h_verify_groups_[il];
        vg.n_groups = vg.n_routes = 0;
        if (verify_local) std::fill_n(verify_local_.index, n, int8_t(-1));
        uint8_t* on_gpu = effects.budget_on_commit ? verify_on_gpu_.data() + size_t(il) * kVerifyMax : nullptr;
        if (on_gpu) std::fill_n(on_gpu, M, uint8_t(0));
        for (int b = 0; b < int(groups_.active_experts.size()); ++b) {
            int e = groups_.active_experts[b];
            auto loc = table[e];
            int g = residency(loc);
            if (g == 1 && !offload) g = -1;
            if (g < 0) buckets_.push_back(b);
            if (check && g == 1) peer_buckets_.push_back(b);
            if (verify_local && g == 0)
                vg.groups[vg.n_groups++] = {loc.slot, counts[0], groups_.offsets[b + 1] - groups_.offsets[b]};
            for (int j = groups_.offsets[b]; j < groups_.offsets[b+1]; ++j) {
                int route = groups_.route_indices[j];
                float w = groups_.weights[j];
                if (on_gpu && g >= 0) ++on_gpu[groups_.token_indices[j]];
                if (g >= 0) {
                    int idx = counts[g]++;
                    if (verify_local && g == 0) {
                        vg.routes[idx] = {groups_.token_indices[j], w};
                        verify_local_.index[route] = static_cast<int8_t>(idx);
                    }
                    if (check && g == 1) peer_j_[idx] = j;
                    if (g == 1 && use_persistent) peer_route_order_[idx] = route;
                    if (g == 0 && M > 1 && ordered_buckets()) compact_routes_[idx] = route;
                    jobs_[g][idx] = {loc.slot, groups_.token_indices[j], w};
                    reduction_[route] = (g == 1 && !use_persistent) ? (h_gpu1_out_ + size_t(idx)*L) : nullptr;
                } else {
                    size_t idx = M == 1 ? cpu_jobs_.size() : size_t(j);
                    reduction_[route] = cpu_y_partials_.data() + idx*L;
                    if (M == 1) cpu_jobs_.emplace_back(e, w);
                }
            }
        }

        // Q8_32 activations are shared by the CPU buckets and (in Q8 parity mode) GPU1, so they are
        // produced once, before GPU1 is released. Per-32-block quantization is order independent.
        const bool q8 = offload && !use_persistent && peer_q8;
        bool x_quantized = false;
        if (q8 || check) {
            quantize_latent_q8(M, L);
            x_quantized = true;
        }
        Clock::time_point t_peer_start;
        if (offload) {
            if (M == 1 || use_persistent) submitted_ = Clock::now();
            if constexpr (Profile) t_peer_start = Clock::now();
            if (use_persistent) {
                if constexpr (Profile) profile_peer_watch_->arm(peer_seq_ + 1);
                ring_peer(M, peer);
            } else {
                submit_peer_routes(M, peer, q8);
            }
        }
        if (local) {
            auto base = static_cast<const uint8_t*>(model_->exp_cache_gpu[0].ptr);
            const auto* slots = model_->device_slots(0);
            const auto* routes = verify_local ? nullptr : device_routes(0, M, local, s0_);
            const auto* x = static_cast<const float*>(latent_in_buf_.ptr);
            auto* h = static_cast<float*>(gpu0_exp_h_.ptr);
            auto local_start = Profile && (M > 2 || profile_detail_) ? events->record(s0_) : nullptr;
            if (verify_local) {
                // Each resident expert read once for its tokens; route idx gets partial idx, as one-token decodes would.
                vg.n_routes = local;
                launch_mxfp4_verify_grouped(s0_, base, model_->pair_bytes, model_->up_bytes, vg,
                                            d_h_verify_groups_ + il, x, h,
                                            static_cast<float*>(gpu0_exp_part_.ptr), L, ff, cfg.relu_clamp, slots);
                hip_require(hipGetLastError(), "verify local experts");
            } else if (M > 1) {
                hip_require(hipMemsetAsync(gpu0_exp_y_.ptr, 0, size_t(M)*L*sizeof(float), s0_), "zero local");
                auto* y = static_cast<float*>(gpu0_exp_y_.ptr);
                // A single CSR indexes the full compact list. Each slice reuses hidden and partial storage.
                if (ordered_buckets()) {
                    grouped_csr_.build(M, K, {compact_routes_.data(), size_t(local)}, route_to_compact_);
                    grouped_csr_.upload(s0_, M, local);
                }
                const int slice = static_cast<int>(gpu0_exp_h_.bytes / (size_t(ff) * sizeof(float)));
                for (int i = 0; i < local; i += slice) {
                    const int rows = std::min(slice, local - i);
                    if (ordered_buckets()) {
                        auto* partial = static_cast<float*>(gpu0_bucket_part_.ptr);
                        launch_mxfp4_peer_grouped(s0_, base, model_->pair_bytes, model_->up_bytes,
                                                  routes + i, rows, x, h, nullptr, partial, L, ff, cfg.relu_clamp, slots);
                        const auto gemm_end = Profile && M > 2 ? events->record(s0_) : nullptr;
                        grouped_csr_.reduce(s0_, partial, y, M, L, i, rows);
                        if constexpr (Profile) {
                            if (M > 2) {
                                const auto reduced = events->record(s0_);
                                events->sum(local_start, gemm_end, lp->gpu0_local_ms);
                                events->sum(gemm_end, reduced, lp->reduce_ms);
                                local_start = reduced;
                            }
                        }
                    } else {
                        launch_mxfp4_local_grouped(s0_, base, model_->pair_bytes, model_->up_bytes,
                                                  routes + i, rows, x, h, y, L, ff, cfg.relu_clamp, slots);
                    }
                }
                hip_require(hipGetLastError(), "local grouped");
            } else {
                // M=1: write disjoint per-route partials (no zeroing, no atomicAdd -> 100% deterministic!)
                auto* partial = static_cast<float*>(gpu0_exp_part_.ptr);
                if (model_->exact) {
                    launch_mxfp4_peer_grouped(s0_, base, model_->pair_bytes, model_->up_bytes,
                        routes, local, x, h, nullptr, partial, L, ff, cfg.relu_clamp);
                } else {
                    launch_mxfp4_decode_grouped(s0_, base, model_->pair_bytes, model_->up_bytes,
                        jobs_[0], local, x, h, partial, L, ff, cfg.relu_clamp, slots);
                }
                hip_require(hipGetLastError(), "local grouped m1 det");
            }
            if constexpr (Profile) {
                sample->local_done = events->record(s0_);
                if (local_start) events->sum(local_start, sample->local_done, lp->gpu0_local_ms);
            }
            done0_.submit(s0_);
        }

        const auto t_cpu0 = Profile ? Clock::now() : Clock::time_point{};
        if (!cpu_jobs_.empty()) {
            decode_cpu(lw, L, ff);
        } else if (!buckets_.empty()) {
            if (rows && model_->cpu_ops->gemvn) {
                decode_cpu<true>(lw, L, ff, x_quantized, M);
            } else {
                if (!x_quantized) quantize_latent_q8(M, L);
                run_cpu_buckets(buckets_, lw, L, ff);
            }
        }
        const bool peer_ready_at_cpu_end = Profile && use_persistent &&
            std::atomic_ref<int32_t>(h_db_->done_seq).load(std::memory_order_acquire) >= peer_seq_;
        const auto t_cpu1 = Profile ? Clock::now() : Clock::time_point{};
        if constexpr (Profile) {
            if (!cpu_jobs_.empty() || !buckets_.empty()) {
                sample->cpu_done = t_cpu1;
                lp->cpu_ms += profile_ms(t_cpu1 - t_cpu0);
            }
        }
        bool persistent_ok = false;
        if (offload) {
            if (use_persistent) {
                if (!wait_persistent_peer()) {
                    for (int i = 0; i < peer; ++i)
                        reduction_[peer_route_order_[i]] = h_gpu1_out_ + size_t(i) * L;
                    submit_peer_routes(M, peer, q8);
                    wait_peer_stream();
                } else {
                    persistent_ok = true;
                    const auto done = Clock::now();
                    peer_elapsed_us_ = std::chrono::duration<double, std::micro>(done - submitted_).count();
                    if constexpr (Profile) sample->peer_done = done;
                }
            } else {
                wait_peer_stream();
            }
            if constexpr (Profile) {
                if (use_persistent) {
                    const auto observed = profile_peer_watch_->finish();
                    if (persistent_ok) {
                        if (observed != Clock::time_point{}) sample->peer_done = std::min(sample->peer_done, observed);
                        if (peer_ready_at_cpu_end) sample->peer_done = std::min(sample->peer_done, t_cpu1);
                    }
                }
                if (!persistent_ok) sample->peer_done = peer_profile_done_;
                lp->gpu1_wait_ms += std::max(0.0, profile_ms(sample->peer_done - t_cpu1));
                const double elapsed = profile_ms(sample->peer_done - t_peer_start);
                lp->gpu1_peer_ms += elapsed;
                lp->rtt_us_sum += elapsed * 1000;
                ++lp->rtt_samples;
            }
            if (adapt) {
                double& sample = roundtrip_us_[peer];
                sample = sample ? 0.75 * sample + 0.25 * peer_elapsed_us_ : peer_elapsed_us_;
            }
        }
        if (check) check_peer(il, M, lw, L, ff);
        const auto t_red0 = Profile ? Clock::now() : Clock::time_point{};
        auto reduce_tokens = [&](int first, int last) {
            std::fill_n(h_lat_out_ + size_t(first)*L, size_t(last - first)*L, 0.f);
            for (int t = first; t < last; ++t) {
                float* dst = h_lat_out_ + size_t(t)*L;
                for (int r = t*K; r < (t+1)*K; ++r) {
                    if (const auto* src = reduction_[r])
                        for (int d = 0; d < L; ++d) dst[d] += src[d];
                }
                if (persistent_ok)
                    for (int d = 0; d < L; ++d) dst[d] += h_db_->y_out[t][d];
            }
        };
        if (M > 2) {
            const uint32_t nt = model_->pool->size();
            model_->pool->run([&](uint32_t tid) {
                reduce_tokens(size_t(M) * tid / nt, size_t(M) * (tid + 1) / nt);
            });
        } else {
            reduce_tokens(0, M);
        }
        if constexpr (Profile) {
            sample->host_join = Clock::now();
            const double elapsed = profile_ms(sample->host_join - t_red0);
            lp->host_reduce_ms += elapsed;
            lp->reduce_ms += elapsed;
        }
        return local;
    }

    // The inputs of the sequence cells from pos on, images included.
    void stage_embeddings(std::span<const int32_t> tokens, int32_t pos) {
        const auto & cfg = model_->cfg;
        const int32_t D = cfg.n_embd;
        if (mtp_embd_pending_) {
            hip_require(hipEventSynchronize(mtp_embd_ready_), "wait MTP embedding upload");
            mtp_embd_pending_ = false;
        }
        for (const int32_t id : tokens) require(id >= 0 && id < cfg.n_vocab, "token id out of range");
        auto copy_rows = [&](size_t first, size_t last) {
            for (size_t t = first; t < last; ++t) model_->embedding(tokens[t], h_embd_ + t * D);
        };
        const uint32_t nt = model_->pool->size();
        if (tokens.size() >= 64 && nt > 1) {
            model_->pool->run([&](uint32_t tid) {
                copy_rows(tokens.size() * tid / nt, tokens.size() * (tid + 1) / nt);
            });
        } else {
            copy_rows(0, tokens.size());
        }
        rdna4::runtime::for_image_cells(images_, static_cast<size_t>(pos), tokens.size(), static_cast<size_t>(D),
                                        [&](size_t first, const float * rows, size_t count) {
            std::memcpy(h_embd_ + first * D, rows, count * D * sizeof(float));
        });
    }

    void mtp_build_x(const float * embd, const float * h_src, int32_t M) {
        const auto & cfg = model_->cfg;
        const auto & mtp = model_->mtp;
        auto * eh = static_cast<float *>(mtp_eh_buf_.ptr);
        launch_rmsnorm_pair_f32(s0_, embd, mtp.enorm, h_src, mtp.hnorm, eh, M, cfg.n_embd, cfg.rms_eps);
        project_dense(mtp.eh_proj, eh, static_cast<float *>(mtp_x_buf_.ptr), M);
    }

    // Each token follows the cell its hidden state comes from.
    void mtp_fill_kv(std::span<const int32_t> tokens, const float * h_src, int32_t start_pos) {
        hip_require(hipSetDevice(dev0_), "set dev0 mtp");
        stage_embeddings(tokens, start_pos + 1);
        hip_require(hipMemcpyAsync(embd_buf_.ptr, h_embd_, tokens.size() * model_->cfg.n_embd * sizeof(float),
                                   hipMemcpyHostToDevice, s0_), "upload mtp embd");
        hip_require(hipEventRecord(mtp_embd_ready_, s0_), "record MTP embedding upload");
        mtp_embd_pending_ = true;
        mtp_fill_kv(static_cast<const float *>(embd_buf_.ptr), h_src, start_pos, static_cast<int32_t>(tokens.size()));
    }

    void mtp_fill_kv(const float * embd, const float * h_src, int32_t start_pos, int32_t M) {
        const auto & cfg = model_->cfg;
        const auto & mtp = model_->mtp;
        const int32_t D = cfg.n_embd;
        mtp_build_x(embd, h_src, M);
        auto * cur = static_cast<float *>(cur_buf_.ptr);
        auto * k = static_cast<float *>(k_buf_.ptr);
        auto * v = static_cast<float *>(v_buf_.ptr);
        auto * idx_k = static_cast<float *>(idx_k_raw_buf_.ptr);
        launch_rmsnorm_f32(s0_, static_cast<const float *>(mtp_x_buf_.ptr), mtp.attn_norm, cur, M, D, cfg.rms_eps);
        if (M == 1) {
            const Proj projs[] = {{mtp.wk, k, 0, 0}, {mtp.wv, v, 0, 0}, {mtp.idx_attn_k, idx_k, 0, 0}};
            project_dense_multi(projs, cur, D);
        } else {
            project_dense(mtp.wk, cur, k, M);
            project_dense(mtp.wv, cur, v, M);
            project_dense(mtp.idx_attn_k, cur, idx_k, M);
        }
        launch_mqa_kv_store(s0_, static_cast<const float *>(k_buf_.ptr), static_cast<const float *>(v_buf_.ptr),
                            mtp_k_cache_.ptr, mtp_v_cache_.ptr, kv_q8_cells(), start_pos, M);
        launch_indexer_k_store_f16(s0_, static_cast<const float *>(idx_k_raw_buf_.ptr),
                                   mtp.idx_k_norm, mtp.idx_k_norm_b,
                                   static_cast<uint16_t *>(mtp_idx_k_cache_.ptr), start_pos, M, cfg.ln_eps);
    }

    template<bool Profile>
    int32_t mtp_draft_one(int32_t token, const float * h_src, int32_t mtp_pos) {
        const auto & cfg = model_->cfg;
        const auto & mtp = model_->mtp;
        const int32_t D = cfg.n_embd, L = cfg.moe_latent_size, ff = 4096, K = cfg.n_expert_used;
        hip_require(hipSetDevice(dev0_), "set dev0 mtp");
        auto* events = Profile ? profile_events_.get() : nullptr;
        if constexpr (Profile) events->begin(s0_);
        const auto t_draft = Profile ? Clock::now() : Clock::time_point{};
        const auto eh_start = Profile ? events->record(s0_) : nullptr;
        struct PeerGuard {
            NemoSession* session;
            ~PeerGuard() { session->stop_persistent_peer(true); }
        } peer_guard{this};
        if (mtp.first.gpu == 1 && persistent_peer_) start_persistent_peer(1);
        stage_embeddings({&token, 1}, mtp_pos + 1);
        mtp_build_x(d_h_embd_, h_src, 1);

        // Publish the shortcut router output before enqueueing attention and the shared expert.
        launch_rmsnorm_f32(s0_, static_cast<const float *>(mtp_x_buf_.ptr), mtp.ffn_pre_exp_norm,
                           static_cast<float *>(shortcut_buf_.ptr), 1, D, cfg.rms_eps);
        auto* router_logits = static_cast<float*>(router_logits_buf_.ptr);
        auto* latent = static_cast<float*>(latent_in_buf_.ptr);
        launch_router_latent(s0_, mtp.ffn_gate_inp, mtp.ffn_latent_down, static_cast<const float*>(shortcut_buf_.ptr), router_logits, latent, 1);
        const int32_t target_seq = ++ready_seq_;
        launch_route_and_publish(s0_, router_logits, mtp.ffn_exp_probs_b, latent, {d_h_ids_, d_h_wts_, d_h_lat_in_, d_ready_flag_}, 1, L,
                                 cfg.expert_weights_scale, cfg.router_bias_on_logits, target_seq, nullptr);

        // MQA + Lightning Indexer Attention on GPU 0 (overlaps with host router wait)
        launch_rmsnorm_f32(s0_, static_cast<const float *>(mtp_x_buf_.ptr), mtp.attn_norm,
                           static_cast<float *>(cur_buf_.ptr), 1, D, cfg.rms_eps);
        const Proj descs[] = {
            {mtp.wq, static_cast<float *>(q_buf_.ptr), 0, 0},
            {mtp.wk, static_cast<float *>(k_buf_.ptr), 0, 0},
            {mtp.wv, static_cast<float *>(v_buf_.ptr), 0, 0},
            {mtp.idx_attn_k, static_cast<float *>(idx_k_raw_buf_.ptr), 0, 0},
        };
        project_dense_multi(descs, static_cast<const float *>(cur_buf_.ptr), D);
        void * kc = mtp_k_cache_.ptr;
        void * vc = mtp_v_cache_.ptr;
        auto * ikc = static_cast<uint16_t *>(mtp_idx_k_cache_.ptr);
        launch_mqa_kv_store(s0_, static_cast<const float *>(k_buf_.ptr), static_cast<const float *>(v_buf_.ptr), kc, vc, kv_q8_cells(), mtp_pos, 1);
        launch_indexer_k_store_f16(s0_, static_cast<const float *>(idx_k_raw_buf_.ptr),
                                   mtp.idx_k_norm, mtp.idx_k_norm_b, ikc, mtp_pos, 1, cfg.ln_eps);
        const int32_t * sparse_ptr = nullptr;
        if (mtp_pos + 1 > cfg.indexer_top_k) {
            launch_layernorm_f32(s0_, static_cast<const float *>(cur_buf_.ptr), mtp.idx_q_norm, mtp.idx_q_norm_b,
                                 static_cast<float *>(idx_q_norm_buf_.ptr), 1, D, cfg.ln_eps);
            project_dense(mtp.idx_attn_q_b, static_cast<const float *>(idx_q_norm_buf_.ptr),
                          static_cast<float *>(idx_q_buf_.ptr), 1);
            launch_f32_linear(s0_, mtp.idx_proj, static_cast<const float *>(cur_buf_.ptr),
                              static_cast<float *>(idx_w_buf_.ptr), 1, 4, D);
            launch_indexer_topk(s0_, static_cast<const float *>(idx_q_buf_.ptr), static_cast<const float *>(idx_w_buf_.ptr),
                                ikc, static_cast<int32_t *>(idx_topk_buf_.ptr), static_cast<float *>(idx_scores_buf_.ptr),
                                mtp_pos, 1, cfg.indexer_top_k, nullptr, 0, idx_select_buf_.ptr);
            sparse_ptr = static_cast<const int32_t *>(idx_topk_buf_.ptr);
        }
        launch_mqa_attn_d256(s0_, static_cast<const float *>(q_buf_.ptr), kc, vc, kv_q8_cells(), sparse_ptr,
                             static_cast<float *>(k_buf_.ptr), mtp_pos, 1, cfg.indexer_top_k,
                             static_cast<float *>(mqa_partial_buf_.ptr));
        project_dense(mtp.wo, static_cast<const float *>(k_buf_.ptr), static_cast<float *>(out_buf_.ptr), 1);
        launch_vec_add_f32(s0_, static_cast<const float *>(mtp_x_buf_.ptr), static_cast<const float *>(out_buf_.ptr),
                           static_cast<float *>(mtp_x_buf_.ptr), D);

        // Shared expert on GPU 0 BEFORE spinning for host MXFP4 experts
        launch_rmsnorm_f32(s0_, static_cast<const float *>(mtp_x_buf_.ptr), mtp.ffn_norm,
                           static_cast<float *>(cur_buf_.ptr), 1, D, cfg.rms_eps);
        project_ffn_up(mtp.ffn_up_shexp, static_cast<const float *>(cur_buf_.ptr),
                       static_cast<float *>(ffn_h_buf_.ptr), 1, !model_->exact);
        project_dense(mtp.ffn_down_shexp, static_cast<const float *>(ffn_h_buf_.ptr),
                      static_cast<float *>(shared_buf_.ptr), 1);
        const auto eh_end = Profile ? events->record(s0_) : nullptr;

        done0_.submit(s0_);
        while (*h_ready_flag_ < target_seq) _mm_pause();

        // The draft cache shares the target's allocation, but the target's
        // residency table contains no entries for these reserved slots.
        LayerWeights mtp_lw;
        mtp_lw.host_up_exps = mtp.host_up_exps;
        mtp_lw.host_down_exps = mtp.host_down_exps;
        const int gpu = mtp.first.gpu;
        int cached = 0;
        cpu_jobs_.clear();
        for (int r = 0; r < K; ++r) {
            const int expert = h_ids_[r];
            ++model_->mtp.route_hits[expert];
            const auto loc = mtp.residency[expert];
            if (loc.gpu >= 0) jobs_[loc.gpu][cached++] = {loc.slot, 0, h_wts_[r]};
            else cpu_jobs_.emplace_back(expert, h_wts_[r]);
        }
        const auto local_start = Profile && cached && gpu == 0 ? events->record(s0_) : nullptr;
        if (cached && gpu == 0) {
            launch_mxfp4_decode_grouped(s0_, static_cast<const uint8_t*>(model_->exp_cache_gpu[0].ptr),
                model_->pair_bytes, model_->up_bytes, jobs_[0], cached, static_cast<const float*>(latent_in_buf_.ptr),
                static_cast<float*>(gpu0_exp_h_.ptr), static_cast<float*>(gpu0_exp_part_.ptr), L, ff, cfg.relu_clamp,
                model_->device_slots(0));
            hip_require(hipGetLastError(), "MTP local experts");
            done0_.submit(s0_);
        }
        const auto local_end = Profile && local_start ? events->record(s0_) : nullptr;
        if (cached && gpu == 1) {
            if (peer_active_) ring_peer(1, cached);
            else {
                submitted_ = Clock::now();
                submit_peer_routes(1, cached, false);
            }
        }
        const auto t_cpu0 = Profile ? Clock::now() : Clock::time_point{};
        if (!cpu_jobs_.empty()) decode_cpu(mtp_lw, L, ff);
        const auto t_cpu1 = Profile ? Clock::now() : Clock::time_point{};
        bool persistent_ok = false;
        if (cached && gpu == 1) {
            if (peer_active_) {
                persistent_ok = wait_persistent_peer();
                if (!persistent_ok) {
                    submitted_ = Clock::now();
                    submit_peer_routes(1, cached, false);
                }
            }
            if (!persistent_ok) wait_peer_stream();
        }
        const auto t_peer1 = Profile ? Clock::now() : Clock::time_point{};
        stop_persistent_peer(false);
        std::fill_n(h_lat_out_, L, 0.f);
        for (size_t r = 0; r < cpu_jobs_.size(); ++r) {
            const float * src = cpu_y_partials_.data() + size_t(r) * L;
            for (int d = 0; d < L; ++d) h_lat_out_[d] += src[d];
        }
        if (persistent_ok) {
            for (int d = 0; d < L; ++d) h_lat_out_[d] += h_db_->y_out[0][d];
        } else if (gpu == 1) {
            for (int r = 0; r < cached; ++r) {
                const float* src = h_gpu1_out_ + size_t(r) * L;
                for (int d = 0; d < L; ++d) h_lat_out_[d] += src[d];
            }
        }
        const auto post_start = Profile ? events->record(s0_) : nullptr;
        const auto t_reduce = Profile ? Clock::now() : Clock::time_point{};
        if (cached && gpu == 0) {
            launch_reduce_local_rmsnorm_f32(s0_, d_h_lat_out_, static_cast<const float*>(gpu0_exp_part_.ptr),
                cached, mtp.ffn_routed_norm, static_cast<float*>(latent_norm_buf_.ptr), L, cfg.rms_eps);
        } else {
            launch_rmsnorm_f32(s0_, d_h_lat_out_, mtp.ffn_routed_norm,
                               static_cast<float*>(latent_norm_buf_.ptr), 1, L, cfg.rms_eps);
        }
        project_dense(mtp.ffn_latent_up, static_cast<const float *>(latent_norm_buf_.ptr),
                      static_cast<float *>(out_buf_.ptr), 1);
        launch_vec_add_f32(s0_, static_cast<const float *>(out_buf_.ptr), static_cast<const float *>(shared_buf_.ptr),
                           static_cast<float *>(out_buf_.ptr), D);
        launch_vec_add_f32(s0_, static_cast<const float *>(mtp_x_buf_.ptr), static_cast<const float *>(out_buf_.ptr),
                           static_cast<float *>(mtp_x_buf_.ptr), D);

        // Shared head norm + target LM head (reused on GPU0!) -> argmax
        launch_rmsnorm_f32(s0_, static_cast<const float *>(mtp_x_buf_.ptr), mtp.shared_head_norm,
                           static_cast<float *>(cur_buf_.ptr), 1, D, cfg.rms_eps);
        const auto head_start = Profile ? events->record(s0_) : nullptr;
        const auto t_head = Profile ? Clock::now() : Clock::time_point{};
        project_dense(model_->output_w, static_cast<const float *>(cur_buf_.ptr),
                           static_cast<float *>(logits_buf_.ptr), 1);
        launch_argmax_f32(s0_, static_cast<const float *>(logits_buf_.ptr), cfg.n_vocab,
                          static_cast<int32_t *>(argmax_id_.ptr), static_cast<float *>(argmax_val_.ptr),
                          static_cast<int32_t *>(nonfinite_.ptr));
        hip_require(rdna4::runtime::copy_pinned(h_best_id_, argmax_id_.ptr, sizeof(int32_t), hipMemcpyDeviceToHost, s0_), "mtp d2h id");
        hip_require(rdna4::runtime::copy_pinned(h_nonfinite_, nonfinite_.ptr, sizeof(int32_t), hipMemcpyDeviceToHost, s0_), "mtp d2h nf");
        hip_require(done0_.finish(s0_), "mtp sync");
        require(*h_nonfinite_ == 0, "nonfinite mtp logits");
        if constexpr (Profile) {
            const auto done = Clock::now();
            auto& p = profiler_.mtp();
            ++p.calls;
            p.total_ms += profile_ms(done - t_draft);
            p.eh_attn_shared_ms += ForwardEvents::elapsed(eh_start, eh_end);
            if (!cpu_jobs_.empty()) p.cpu_moe_ms += profile_ms(t_cpu1 - t_cpu0);
            if (cached && gpu == 0) {
                p.gpu0_routes += cached;
                p.gpu0_moe_ms += ForwardEvents::elapsed(local_start, local_end);
            }
            if (cached && gpu == 1) {
                p.gpu1_routes += cached;
                p.gpu1_wait_ms += profile_ms(t_peer1 - t_cpu1);
            }
            p.cpu_routes += cpu_jobs_.size();
            // The draft consumes the mapped host latent sum directly.
            p.post_moe_ms += profile_ms(t_reduce - t_peer1) + ForwardEvents::elapsed(post_start, head_start);
            const auto start = std::max(t_head, events->host_time(head_start));
            p.lm_head_ms += std::max(0.0, profile_ms(done - start));
        }
        return *h_best_id_;
    }

    void save_mtp_hidden(size_t row) {
        const size_t D = model_->cfg.n_embd;
        hip_require(hipMemcpyAsync(mtp_h_last_.ptr, static_cast<const float *>(mtp_h_saved_.ptr) + row * D,
                                   D * sizeof(float), hipMemcpyDeviceToDevice, s0_), "save mtp h_last");
    }

    // ---- DFlash-2 drafter (dflash_policy.hpp, dflash_kernels.hpp) ----
    // Tap k < 4 is the attention read of layer target_layer_ids[k] + 1; tap 4 the head's read.
    int df2_tap_of(int il) const {
        const auto& ids = model_->df2.config.target_layer_ids;
        for (int k = 0; k + 1 < df2::kTaps; ++k)
            if (il == ids[size_t(k)] + 1) return k;
        return -1;
    }
    // Session part of the layout (offsets from weight_bytes on).
    template <class T>
    T* df2_at(size_t offset) const {
        return reinterpret_cast<T*>(static_cast<uint8_t*>(df2_arena_.ptr) + (offset - df2_layout_.weight_bytes));
    }
    df2::Df2Cache df2_cache(int l) const {
        const auto& L = df2_layout_;
        if (l == df2::kFullLayer)
            return {df2_at<uint16_t>(L.full_k), df2_at<uint16_t>(L.full_v), int(L.full_cap), int(L.full_cap) + df2::kOwnCells};
        const size_t each = size_t(df2::kKvHeads) * df2::kSwaStride * df2::kHeadDim;
        return {df2_at<uint16_t>(L.swa_k) + size_t(l) * each, df2_at<uint16_t>(L.swa_v) + size_t(l) * each, df2::kSwaCells,
                df2::kSwaStride};
    }
    df2::Df2Norms df2_norms(int l) const {
        const auto& d = model_->df2;
        const auto& w = df2_layout_.layers[size_t(l)];
        return {d.at<float>(w.q_norm), d.at<float>(w.k_norm), d.at<double>(df2_layout_.freqs)};
    }
    float df2_eps() const { return static_cast<float>(model_->df2.config.rms_norm_eps); }
    // A drafter matrix (in the drafter's quantization unless `type` says otherwise) times activation rows.
    void df2_gemv(size_t weight, const df2::Act* x, float* y, int m, int n, int k,
                  std::optional<rdna4::kernels::QType> type = std::nullopt) {
        gd::launch_gemv(s0_, type.value_or(df2::qtype(model_->df2.options.quant)), model_->df2.weight(weight), x, y, m, n, k);
    }

    // Committed rows 0 .. rows - 1 of the tap staging (positions pos ..) into the drafter's context: c = rms(fc . taps) *
    // hidden_norm, then each layer's keys and values at their ring cells.
    void df2_flush(int32_t pos, int32_t rows) {
        if (rows <= 0) return;
        const auto& L = df2_layout_;
        const auto& d = model_->df2;
        const auto t0 = profile_enabled_ ? Clock::now() : Clock::time_point{};
        if (profile_enabled_) hip_require(hipStreamSynchronize(s0_), "sync DFlash-2 flush profile");
        auto* act = df2_at<df2::Act>(L.flush_act);
        auto* c = df2_at<float>(L.flush_c);
        auto* cq = df2_at<df2::Act>(L.flush_cq);
        auto* kv = df2_at<float>(L.flush_kv);
        const auto type = df2::qtype(d.options.quant);
        const size_t rb = rdna4::kernels::row_bytes(type, df2::kHidden);
        // A launch never takes more rows than the smallest ring has cells (layer 4 may have only 16).
        const int each = df2::flush_rows(L.full_cap);
        for (int32_t done = 0; done < rows; done += each) {
            const int n = std::min(each, rows - done);
            df2::launch_df2_quantize_taps(s0_, df2_taps_ + size_t(done) * df2::kTapWidth, act, n);
            df2_gemv(L.fc, act, c, n, df2::kHidden, df2::kTapWidth);
            df2::launch_df2_next(s0_, c, nullptr, nullptr, nullptr, d.at<float>(L.hidden_norm), nullptr, cq, n, df2_eps());
            for (int l = 0; l < df2::kLayers; ++l) {
                gd::launch_gemv(s0_, type, d.weight(L.layers[size_t(l)].qkv) + size_t(df2::kQRows) * rb, cq, kv, n, df2::kKvRows,
                                df2::kHidden);
                df2::launch_df2_store(s0_, df2_norms(l), kv, df2::kKvRows, nullptr, df2_cache(l), pos + done, nullptr, false,
                                      l != df2::kFullLayer, n, 0, df2_eps());
            }
        }
        df2_written_ = pos + rows;
        if (profile_enabled_) {
            hip_require(hipStreamSynchronize(s0_), "sync DFlash-2 flush profile");
            auto& p = profiler_.df2();
            p.flush_ms += profile_ms(Clock::now() - t0);
            p.flushed_rows += uint64_t(rows);
        }
    }
    // The pending rows stay pending until their flush is enqueued. A failure may leave some layers written: the session is
    // poisoned (reset() clears the drafter's bounds and the pending rows) and the rows are not retried.
    void df2_flush_pending() {
        if (!df2_pending_.rows) return;
        try {
            df2_flush(df2_pending_.pos, df2_pending_.rows);
        } catch (...) {
            df2_pending_ = {};
            ledger_.mark_poisoned();
            throw;
        }
        df2_pending_ = {};
    }
    // The context ends at kept: rows not yet flushed below it go in, the rest is dropped, and ring cells that later positions may
    // have overwritten leave the window.
    // The caller poisons the session if this throws.
    void df2_rewind(int32_t kept) {
        if (!df2_) return;
        if (df2_pending_.rows) {
            const Df2Pending pending = df2_pending_;
            if (pending.pos < kept) df2_flush(pending.pos, std::min(pending.rows, kept - pending.pos));
            df2_pending_ = {};
        }
        if (kept >= df2_written_) return;
        df2_swa_lo_ = std::min(kept, std::max(df2_swa_lo_, df2_written_ - df2::kSwaCells));
        df2_full_lo_ = std::min(kept, std::max(df2_full_lo_, df2_written_ - int32_t(df2_layout_.full_cap)));
        df2_written_ = kept;
    }

    // Everything of a draft after its block input: graph-capturable, positions come from the device step values. All B rows go
    // through the layers; rows 1 .. rows (<= B - 1) get the head and the selector.
    void df2_body(int rows) {
        const auto& L = df2_layout_;
        const auto& d = model_->df2;
        const int B = L.block;
        require(rows >= 1 && rows <= B - 1, "DFlash-2 head rows");
        const int V = static_cast<int>(L.vocab);
        const float eps = df2_eps();
        auto* x = df2_at<float>(L.x);
        auto* n = df2_at<float>(L.n);
        auto* dyn = df2_at<float>(L.dyn);
        auto* y = df2_at<float>(L.y);
        auto* q16 = df2_at<uint16_t>(L.q16);
        auto* act = df2_at<df2::Act>(L.act);
        auto* mid = df2_at<df2::Act>(L.mid);
        auto* logits = df2_at<float>(L.logits);
        auto* step = df2_at<df2::Df2StepArgs>(L.step);
        auto* scratch = df2_at<float>(L.attn_scratch);
        using namespace df2;
        launch_df2_next(s0_, x, nullptr, nullptr, nullptr, d.at<float>(L.layers[0].in_norm), n, act, B, eps);
        for (int l = 0; l < kLayers; ++l) {
            const auto& w = L.layers[size_t(l)];
            const bool full = l == kFullLayer;
            const auto cache = df2_cache(l);
            df2_gemv(w.attn_mix, act, dyn, B, kMix, kHidden);
            launch_df2_conv0(s0_, n, dyn, d.at<float>(w.attn_base), act, B);
            df2_gemv(w.qkv, act, y, B, kQkvRows, kHidden);
            launch_df2_store(s0_, df2_norms(l), y, kQkvRows, q16, cache, 0, step, true, !full, B, kHeads, eps);
            launch_df2_attn(s0_, cache, q16, scratch, act, B, full ? L.attn_parts_full : L.attn_parts_swa, full,
                            d.config.sliding_window, step);
            df2_gemv(w.o, act, y, B, kHidden, kQRows);
            launch_df2_next(s0_, x, y, dyn, d.at<float>(w.attn_base), d.at<float>(w.post_norm), n, act, B, eps);
            df2_gemv(w.mlp_mix, act, dyn, B, kMix, kHidden);
            launch_df2_conv0(s0_, n, dyn, d.at<float>(w.mlp_base), act, B);
            df2_gemv(w.gate_up, act, y, B, 2 * kFF, kHidden);
            launch_df2_gate(s0_, y, mid, B);
            df2_gemv(w.down, mid, y, B, kHidden, kFF);
            const float* next = l + 1 < kLayers ? d.at<float>(L.layers[size_t(l) + 1].in_norm) : d.at<float>(L.norm);
            launch_df2_next(s0_, x, y, dyn, d.at<float>(w.mlp_base), next, n, act, B, eps);
        }
        // Rows 1 .. rows predict the positions after the anchor.
        const auto* f = act + kHidden / 32;
        if (L.head) {
            df2_gemv(L.head, f, logits, rows, V, kHidden, rdna4::kernels::QType::Q4_0);
        } else {
            // The target's head (decode kernels of 1..8 rows read the weights once).
            for (int r = 0; r < rows; r += kVerifyMax)
                launch_dense(s0_, model_->output_w, n + size_t(1 + r) * kHidden, logits + size_t(r) * V, std::min(kVerifyMax, rows - r));
            if (const auto e = hipGetLastError(); e != hipSuccess) hip_require(e, "DFlash-2 head");
        }
        auto* gate = df2_at<float>(L.gate);
        if (d.options.selector) df2_gemv(L.selector, f, gate, rows, kSelRank, kHidden, rdna4::kernels::QType::Q8_0);
        launch_df2_select(s0_, logits, df2_at<float>(L.choice), gate, d.codebooks, d.options.selector, step, d_df2_picks_, rows, V);
    }

    // Replays the captured body (df2_head_rows_ head rows); captures it first. false: no graph (eager from now on).
    bool df2_replay_graph() {
        if (!df2_exec_) {
            hipGraph_t graph = nullptr;
            (void)hipGetLastError();
            auto status = hipStreamBeginCapture(s0_, hipStreamCaptureModeThreadLocal);
            if (status == hipSuccess) {
                bool thrown = false;
                try {
                    df2_body(df2_head_rows_);
                } catch (...) {
                    thrown = true;
                }
                const auto launch_status = hipGetLastError();
                status = hipStreamEndCapture(s0_, &graph);
                if (status == hipSuccess) status = thrown ? hipErrorUnknown : launch_status;
                if (status == hipSuccess && graph) status = hipGraphInstantiate(&df2_exec_, graph, nullptr, nullptr, 0);
                if (graph) (void)hipGraphDestroy(graph);
            }
            if (status != hipSuccess || !df2_exec_) {
                if (df2_exec_) (void)hipGraphExecDestroy(df2_exec_);
                df2_exec_ = nullptr;
                df2_graph_ = false;
                (void)hipGetLastError();
                std::fprintf(stderr, "[mofu] nemochonk: DFlash-2 graph unavailable (%s), using eager launches\n",
                             hipGetErrorString(status));
                return false;
            }
        }
        hip_require(hipGraphLaunch(df2_exec_, s0_), "DFlash-2 graph launch");
        return true;
    }

    // One draft at pos_ with anchor as row 0: count (<= block - 1) picks and their confidences (0 = not finite). Waits for it.
    // Up to df2_head_rows_ picks come from the graph; a wider public draft_block() runs eagerly. Once the pending flush or the
    // draft has touched the GPU, an exception poisons the session (reset required).
    void df2_draft_locked(int32_t anchor, int count, int32_t* tokens, float* probs) {
        const auto& cfg = model_->cfg;
        const auto& L = df2_layout_;
        require(df2_, "NemoChonk DFlash-2 drafter is not loaded");
        require(anchor >= 0 && anchor < cfg.n_vocab, "DFlash-2 anchor out of range");
        require(pending_verify_.state == VerifyState::Idle, "NemoChonk verification pending during a draft");
        count = std::clamp(count, 0, L.block - 1);
        const int rows = std::max(count, 1);
        try {
            hip_require(hipSetDevice(dev0_), "set dev0 draft");
            df2_flush_pending();
            // The last draft finished reading the row (its picks were read).
            model_->embedding16(anchor, h_df2_anchor_);
            const df2::Df2StepArgs args{pos_, df2_swa_lo_, df2_full_lo_, anchor};
            df2::launch_df2_embed_block(s0_, d_df2_anchor_, model_->df2.at<float>(L.mask_row), df2_at<float>(L.x), L.block,
                                        df2_at<df2::Df2StepArgs>(L.step), args);
            if (rows > df2_head_rows_ || !df2_graph_ || !df2_replay_graph()) df2_body(std::max(rows, df2_head_rows_));
            done0_.arm(s0_);
            hip_require(done0_.wait(s0_), "DFlash-2 draft");
        } catch (...) {
            ledger_.mark_poisoned();
            throw;
        }
        for (int i = 0; i < count; ++i) {
            const volatile df2::Pick& slot = h_df2_picks_[i];
            const int32_t token = slot.token, broken = slot.broken;
            const float prob = slot.prob;
            const bool ok = !broken && token >= 0 && token < cfg.n_vocab && prob > 0 && prob <= 1;
            tokens[i] = ok ? token : 0;
            probs[i] = ok ? prob : 0.0f;
        }
    }

    int32_t decode_one(int32_t token, std::span<float> logits, bool greedy) {
        const int32_t prev_pos = pos_;
        const int32_t pred = run_forward({&token, 1}, logits, greedy, ForwardKind::Decode);
        if (model_->mtp.loaded) {
            if (prev_pos > 0)
                mtp_fill_kv({&token, 1}, static_cast<const float *>(mtp_h_last_.ptr), prev_pos - 1);
            save_mtp_hidden(0);
        }
        return pred;
    }

    // ---- Multi-row verification (verify_policy.hpp) ----
    // Rows [anchor, drafts...] run at pos_ with decode numerics: preds[r] is row r's argmax and logits (rows * vocab floats, or
    // empty) its scores. Every row is written, nothing is committed: commit_verify() keeps a prefix. A throw leaves the session
    // poisoned until reset() and pending_verify_.state == Failed so a subsequent commit_verified() can never revive it.
    template<bool Profile>
    void verify_forward(std::span<const int32_t> rows, int32_t* preds, std::span<float> logits) {
        const int M = static_cast<int>(rows.size());
        require(pending_verify_.state == VerifyState::Idle, "NemoChonk verification already pending");
        require(M >= 2 && M <= verify_capacity_, "NemoChonk verification width exceeds the session's capacity");
        require(static_cast<uint32_t>(pos_ + M) <= context_, "NemoChonk verification exceeds context");
        require(logits.empty() || logits.size() == size_t(M) * model_->cfg.n_vocab, "NemoChonk verification logits size");
        ledger_.begin_write(size_t(M));
        pending_verify_.state = VerifyState::Running;
        pending_verify_.old_pos = pos_;
        pending_verify_.rows = M;
        std::copy(rows.begin(), rows.end(), pending_verify_.tokens.begin());
        std::fill(verify_layer_seen_.begin(), verify_layer_seen_.end(), uint8_t(0));
        try {
            run_forward_impl<Profile>(rows, logits, false, ForwardKind::Verify, preds);
        } catch (...) {
            pending_verify_.state = VerifyState::Failed;
            ledger_.mark_poisoned();
            throw;
        }
        pending_verify_.state = VerifyState::Ready;
    }

    // Keeps rows 0 .. keep - 1 of the pending verification (1 <= keep <= rows): restores the recurrent state after row keep - 1
    // when rows were dropped, rewinds the position, gives the committed routes to the mover, runs any caller state hook (e.g.
    // NextN MTP KV tracking), and commits the ledger LAST. Any exception poisons the session and forbids retry.
    template<class AfterState>
    void commit_verify(int keep, AfterState&& after_state) {
        require(pending_verify_.state == VerifyState::Ready, "NemoChonk has no pending verification");
        const PendingVerify pv = pending_verify_;
        pending_verify_.state = VerifyState::Failed; // never allow retry if validation or commit throws
        try {
            require(keep >= 1 && keep <= pv.rows, "NemoChonk verification keeps 1..rows rows");
            const auto& cfg = model_->cfg;
            if (keep < pv.rows) {
                const size_t slot = size_t(keep - 1);
                hip_require(hipMemcpyAsync(conv_states_.ptr, static_cast<const uint8_t*>(conv_snap_.ptr) + slot * conv_states_.bytes,
                                           conv_states_.bytes, hipMemcpyDeviceToDevice, s0_), "restore conv rows");
                hip_require(hipMemcpyAsync(ssm_states_.ptr, static_cast<const uint8_t*>(ssm_snap_.ptr) + slot * ssm_states_.bytes,
                                           ssm_states_.bytes, hipMemcpyDeviceToDevice, s0_), "restore ssm rows");
            }
            pos_ = pv.old_pos + keep;
            if (df2_) df2_pending_ = {pv.old_pos, keep}; // the kept rows' taps enter the drafter's context
            const ForwardEffects effects = forward_effects(ForwardKind::Verify, pv.rows);
            const int K = cfg.n_expert_used;
            struct MoveCleanup {
                ModelState* m;
                ~MoveCleanup() { if (m) m->drop_moves(); }
            } move_cleanup{model_.get()};
            if (effects.observe_on_commit || effects.budget_on_commit) {
                for (int il = 0; il < cfg.n_layers; ++il) {
                    if (!verify_layer_seen_[il]) continue;
                    if (effects.observe_on_commit)
                        observe_routes(il, {verify_ids_.data() + size_t(il) * kVerifyRoutesMax, size_t(keep) * K}, K);
                    if (effects.budget_on_commit) {
                        const uint8_t* on_gpu = verify_on_gpu_.data() + size_t(il) * kVerifyMax;
                        int routes_on_gpu = 0;
                        for (int r = 0; r < keep; ++r) routes_on_gpu += on_gpu[r];
                        tally_routes(keep * K, routes_on_gpu);
                    }
                }
            }
            if (effects.moves_on_commit) {
                model_->prepare_moves();
                move_cleanup.m = nullptr;
                model_->promote();
            } else {
                move_cleanup.m = nullptr;
            }
            after_state(pv);
        } catch (...) {
            ledger_.mark_poisoned();
            throw;
        }
        pending_verify_.state = VerifyState::Idle;
        ledger_.commit(std::span<const int32_t>(pv.tokens.data(), size_t(keep)));
    }

    // The NextN draft cache of committed rows [first, first + count) that a verification or replay ran at old_pos: the pair
    // (token of cell p, hidden of p - 1) goes to draft cell p - 1, and the hidden of the last row is kept.
    void track_mtp_rows(std::span<const int32_t> tokens, int32_t old_pos) {
        if (!model_->mtp.loaded || tokens.empty()) return;
        if (old_pos > 0) mtp_fill_kv(tokens.first(1), static_cast<const float *>(mtp_h_last_.ptr), old_pos - 1);
        if (tokens.size() > 1) mtp_fill_kv(tokens.subspan(1), static_cast<const float *>(mtp_h_saved_.ptr), old_pos);
        save_mtp_hidden(tokens.size() - 1);
    }

    // Committed tokens run again with decode numerics and no other effect (ForwardKind::Replay), e.g. to rebuild the state
    // past a checkpoint: the session ends where sequential decodes of the same tokens would.
    void replay_locked(std::span<const int32_t> tokens) {
        require(pending_verify_.state == VerifyState::Idle, "NemoChonk verification pending during replay");
        const size_t width = static_cast<size_t>(replay_width(verify_capacity_, model_->exact, max_batch_, dev1_ >= 0));
        require(static_cast<size_t>(pos_) + tokens.size() <= context_, "NemoChonk replay exceeds context");
        if (tokens.empty()) return;
        ledger_.begin_write(tokens.size());
        try {
            for (size_t done = 0; done < tokens.size();) {
                const auto part = tokens.subspan(done, std::min(width, tokens.size() - done));
                const int32_t old_pos = pos_;
                run_forward(part, {}, false, ForwardKind::Replay);
                track_mtp_rows(part, old_pos);
                done += part.size();
            }
            hip_require(hipStreamSynchronize(s0_), "sync replay");
            mtp_embd_pending_ = false;
        } catch (...) {
            ledger_.mark_poisoned();
            throw;
        }
        ledger_.commit(tokens);
    }

    // With a sampler (want_logits must be set), sample_window_ holds the repeat-penalty history and the block
    // returns the chosen tokens instead of logits.
    rdna4::SpeculativeBlock run_speculative(int32_t token, unsigned max_predictions, bool want_logits,
                                            rdna4::Sampler* sampler = nullptr) {
        if (profile_enabled_) return run_speculative_impl<true>(token, max_predictions, want_logits, sampler);
        return run_speculative_impl<false>(token, max_predictions, want_logits, sampler);
    }

    template<bool Profile>
    rdna4::SpeculativeBlock run_speculative_impl(int32_t token, unsigned max_predictions, bool want_logits,
                                                 rdna4::Sampler* sampler) {
        std::lock_guard lock(model_->session_mutex);
        require(!ledger_.poisoned(), "reset required after failed NemoChonk step");
        require(model_->mtp.loaded || df2_, "NemoChonk has no draft loaded");
        require(max_predictions >= 1 && static_cast<uint32_t>(pos_ + 1) <= context_, "NemoChonk speculative exceeds context");
        if (!df2_) return mtp_round<Profile>(token, max_predictions, want_logits, sampler);
        // Plain, native MTP or DFlash-2, whichever commits the most tokens per ms of whole rounds (NemoDraftPacer).
        using Arm = df2::NemoDraftPacer::Arm;
        const Arm arm = pacer_.choose();
        const auto t0 = Clock::now();
        const rdna4::SpeculativeBlock out = arm == Arm::Df2 ? df2_round<Profile>(token, max_predictions, want_logits, sampler)
                                          : arm == Arm::Mtp ? mtp_round<Profile>(token, max_predictions, want_logits, sampler)
                                                            : plain_round(token, want_logits, sampler);
        pacer_.record(arm, out.produced, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        if constexpr (Profile) ++profiler_.df2().arm[arm];
        return out;
    }

    // One decode of the pending token, under the sampler when there is one.
    rdna4::SpeculativeBlock plain_round(int32_t token, bool want_logits, rdna4::Sampler* sampler) {
        const size_t V = static_cast<size_t>(model_->cfg.n_vocab);
        ledger_.begin_write(1);
        draft_ms_ = 0.0;
        const auto t_v0 = Clock::now();
        if (want_logits && verify_logits_.size() < V) verify_logits_.resize(V);
        int32_t pred = decode_one(token, want_logits ? std::span<float>(verify_logits_.data(), V) : std::span<float>{},
                                  !want_logits);
        if (sampler) pred = rdna4::detail::RowPicker(*sampler, sample_window_).sample(std::span<const float>(verify_logits_.data(), V));
        ledger_.commit_one(token);
        verify_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count();
        if (df2_) df2_window_.observe_verify(1, verify_ms_); // the plain step the DFlash-2 cost model compares with
        rdna4::SpeculativeBlock out{};
        out.produced = 1;
        out.drafted = 0;
        if (want_logits && !sampler) out.logits = std::span<const float>(verify_logits_.data(), V);
        else out.tokens[0] = pred;
        return out;
    }

    // DFlash-2: one block draft, then a verification of the anchor and the first k drafts (k by the cost model, a fixed
    // confidence, or all of them without the pacer). k = 0 decodes plainly.
    template<bool Profile>
    rdna4::SpeculativeBlock df2_round(int32_t token, unsigned max_predictions, bool want_logits, rdna4::Sampler* sampler) {
        const size_t V = static_cast<size_t>(model_->cfg.n_vocab);
        const auto& options = model_->df2.options;
        const unsigned room = context_ - static_cast<uint32_t>(pos_); // >= 1
        const unsigned max_drafts = std::min({unsigned(dflash_max_drafts(df2_layout_.block, verify_capacity_)), max_predictions - 1,
                                              room - 1, unsigned(kVerifyMax - 1)});
        if (max_drafts == 0) return plain_round(token, want_logits, sampler);
        auto* profile = Profile ? &profiler_.df2() : nullptr;

        const auto t_d0 = Clock::now();
        std::array<int32_t, df2::kBlockMax> draft{};
        std::array<float, df2::kBlockMax> probs{};
        df2_draft_locked(token, static_cast<int>(max_drafts), draft.data(), probs.data()); // only the rows it can verify
        const double draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_d0).count();
        df2_window_.observe_draft(draft_ms);
        const std::span<const float> offered(probs.data(), max_drafts);
        unsigned k = 0;
        if (options.conf > 0) k = df2::NemoDraftWindow::by_confidence(offered, max_drafts, options.conf);
        else if (!options.pacer) k = df2::NemoDraftWindow::by_confidence(offered, max_drafts, 0.0f); // all finite drafts
        else k = df2_window_.choose(offered, max_drafts);
        if constexpr (Profile) {
            ++profile->drafts;
            profile->draft_ms += draft_ms;
        }
        if (k == 0) {
            if constexpr (Profile) ++profile->skipped;
            auto out = plain_round(token, want_logits, sampler);
            draft_ms_ = draft_ms;
            return out;
        }

        const int M = static_cast<int>(k) + 1;
        std::array<int32_t, kVerifyMax> rows{token};
        std::copy_n(draft.begin(), k, rows.begin() + 1);
        std::array<int32_t, kVerifyMax> preds{};
        const auto t_v0 = Clock::now();
        if (want_logits && verify_logits_.size() < size_t(M) * V) verify_logits_.resize(size_t(M) * V);
        const auto logits = want_logits ? std::span<float>(verify_logits_.data(), size_t(M) * V) : std::span<float>{};
        const std::span<const int32_t> drafted(draft.data(), k);
        unsigned accepted = 0;
        int32_t next = -1;
        // Guard the whole verify -> accept -> commit window so a sampler exception cannot leave pending_verify_ Ready.
        try {
            verify_forward<Profile>(std::span<const int32_t>(rows.data(), size_t(M)), preds.data(), logits);
            if (sampler) {
                accepted = rdna4::detail::accept_sampled(*sampler, sample_window_, drafted,
                    [&](unsigned i) { return std::span<const float>(verify_logits_.data() + size_t(i) * V, V); }, nullptr, next);
            } else {
                accepted = rdna4::detail::accepted_prefix(drafted, std::span<const int32_t>(preds.data(), k));
                next = preds[accepted];
            }
            commit_verify(static_cast<int>(accepted) + 1, [&](const PendingVerify& pv) {
                track_mtp_rows(std::span<const int32_t>(pv.tokens.data(), accepted + 1), pv.old_pos);
            });
        } catch (...) {
            pending_verify_.state = VerifyState::Failed;
            ledger_.mark_poisoned();
            throw;
        }
        draft_ms_ = draft_ms;
        verify_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count();
        df2_window_.observe_verify(M, verify_ms_);
        df2_window_.observe(std::span<const float>(probs.data(), k), accepted);
        const unsigned produced = accepted + 1;
        if constexpr (Profile) {
            ++profile->rounds;
            ++profile->width[size_t(M)];
            profile->drafted += k;
            profile->accepted += accepted;
            profile->committed += produced;
            profile->verify_ms += verify_ms_;
            profile->round_ms += draft_ms + verify_ms_;
        }
        rdna4::SpeculativeBlock out{};
        out.produced = produced;
        out.drafted = k;
        if (want_logits && !sampler) {
            out.logits = std::span<const float>(verify_logits_.data(), size_t(produced) * V);
        } else {
            std::copy_n(draft.begin(), accepted, out.tokens.begin());
            out.tokens[accepted] = next;
        }
        return out;
    }

    // Native MTP-1: one blk.40 draft and a two-row verification (or two decodes in exact mode).
    template<bool Profile>
    rdna4::SpeculativeBlock mtp_round(int32_t token, unsigned max_predictions, bool want_logits, rdna4::Sampler* sampler) {
        const auto & cfg = model_->cfg;
        const size_t V = static_cast<size_t>(cfg.n_vocab);
        const size_t D = static_cast<size_t>(cfg.n_embd);
        (void)D;

        // The draft needs a preceding target hidden state and room for two predictions.
        if (pos_ == 0 || max_predictions == 1 || static_cast<uint32_t>(pos_ + 2) > context_ ||
            (!model_->exact && verify_capacity_ < 2))
            return plain_round(token, want_logits, sampler);

        ledger_.begin_write(2);
        const int32_t old_pos = pos_;
        auto* profile = Profile ? &profiler_.mtp() : nullptr;
        const double prev_draft_ms = Profile ? profile->total_ms : 0;
        const auto t_d0 = Clock::now();
        const auto* hidden = static_cast<const float *>(mtp_h_last_.ptr);
        const int32_t draft1 = mtp_draft_one<Profile>(token, hidden, old_pos - 1);
        draft_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t_d0).count();

        const auto t_v0 = Clock::now();
        if (want_logits && verify_logits_.size() < 2 * V) verify_logits_.resize(2 * V);
        int32_t preds[2] = {-1, -1};
        const auto logits = want_logits ? std::span<float>(verify_logits_.data(), 2 * V) : std::span<float>{};
        // Under a sampler, detail::accept_sampled() decides the round before anything is committed: exact rejection sampling of
        // the greedy draft on row 0, the bonus token from row 1 only after an accept, and the rule's terminal handling (an
        // accepted draft that ends the reply or seals the grammar is the last prediction and is not committed as input).
        // keep_draft: the draft enters the context; preds[0] (and preds[1] when kept) are the tokens returned.
        bool keep_draft = false;
        const auto sampled_round = [&](auto&& row) {
            int32_t next = -1;
            const unsigned kept = rdna4::detail::accept_sampled(*sampler, sample_window_, std::span<const int32_t>(&draft1, 1), row,
                                                                nullptr, next);
            keep_draft = kept == 1;
            preds[0] = keep_draft ? draft1 : next;
            preds[1] = keep_draft ? next : -1;
        };
        if (model_->exact) {
            // Use the same target kernels and route ordering as ordinary single-token decode.
            preds[0] = run_forward({&token, 1}, want_logits ? logits.first(V) : logits, true, ForwardKind::Decode);
            bool second = false;
            const auto decode_draft = [&] {
                mtp_fill_kv({&draft1, 1}, static_cast<const float *>(mtp_h_saved_.ptr), old_pos);
                preds[1] = run_forward({&draft1, 1}, want_logits ? logits.subspan(V) : logits, true, ForwardKind::Decode);
                second = true;
            };
            if (sampler) {
                // Row 1 is decoded only when the sampler asks for it (after accepting the draft).
                sampled_round([&](unsigned i) {
                    if (i == 1) decode_draft();
                    return std::span<const float>(logits.data() + size_t(i) * V, V);
                });
                require(second == keep_draft, "NemoChonk MTP exact round decoded a row it does not keep");
            } else {
                keep_draft = preds[0] == draft1;
                if (keep_draft) decode_draft();
            }
            save_mtp_hidden(0);
        } else {
            // A two-row verification: [token, draft1], every row bitwise the decode of its position.
            // Guard the entire verify -> sample -> commit window so a sampler exception cannot leave pending_verify_ Ready.
            const int32_t pair[2] = {token, draft1};
            auto* verify = Profile ? &profiler_.at(NemoProfiler::verify(2)) : nullptr;
            const double prev_verify_ms = Profile ? verify->total_ms : 0;
            Clock::time_point t_commit{};
            try {
                verify_forward<Profile>(pair, preds, logits);
                if (sampler) {
                    sampled_round([&](unsigned i) { return std::span<const float>(logits.data() + size_t(i) * V, V); });
                } else {
                    keep_draft = preds[0] == draft1;
                }
                if constexpr (Profile) {
                    const double verify_elapsed = verify->total_ms - prev_verify_ms;
                    ++profile->m2_rounds;
                    profile->verify_ms += verify_elapsed;
                    profile->round_total_ms += profile->total_ms - prev_draft_ms + verify_elapsed;
                }
                // Rejected: the recurrent state after row 0 comes back; KV at old_pos + 1 lies outside the committed prefix.
                t_commit = Profile ? Clock::now() : Clock::time_point{};
                commit_verify(keep_draft ? 2 : 1, [&](const PendingVerify&) {
                    if (keep_draft) {
                        // The draft cache already holds cell old_pos - 1 (mtp_draft_one); add the accepted draft's pair.
                        mtp_fill_kv({&draft1, 1}, static_cast<const float *>(mtp_h_saved_.ptr), old_pos);
                        save_mtp_hidden(1);
                    } else {
                        save_mtp_hidden(0);
                    }
                });
            } catch (...) {
                pending_verify_.state = VerifyState::Failed;
                ledger_.mark_poisoned();
                throw;
            }
            if (!keep_draft) {
                if constexpr (Profile) {
                    const double elapsed = profile_ms(Clock::now() - t_commit);
                    ++profile->rollbacks;
                    profile->rollback_ms += elapsed;
                    profile->round_total_ms += elapsed;
                }
            }
        }
        const bool accepted = keep_draft;
        const unsigned produced = accepted ? 2u : 1u;
        if (model_->exact) {
            if (accepted) {
                const int32_t committed_pair[2] = {token, draft1};
                ledger_.commit(committed_pair);
            } else {
                ledger_.commit_one(token);
            }
        }
        if constexpr (Profile) {
            profile->accepted += accepted;
            if (!model_->exact) profile->committed_tokens += produced;
        }
        verify_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count();
        rdna4::SpeculativeBlock out{};
        out.produced = produced;
        out.drafted = 1;
        if (want_logits && !sampler) {
            out.logits = std::span<const float>(verify_logits_.data(), produced * V);
        } else {
            out.tokens[0] = preds[0];
            if (accepted) out.tokens[1] = preds[1];
        }
        return out;
    }

    // preds: the argmax of every row (Verify only).
    int32_t run_forward(std::span<const int32_t> tokens, std::span<float> out_logits, bool greedy, ForwardKind kind,
                        int32_t * preds = nullptr) {
        if (profile_enabled_) return run_forward_impl<true>(tokens, out_logits, greedy, kind, preds);
        return run_forward_impl<false>(tokens, out_logits, greedy, kind, preds);
    }

    template<class Enqueue>
    bool replay_dense_segment(hipGraphExec_t& exec, const Enqueue& enqueue) {
        if (!exec) {
            hipGraph_t graph = nullptr;
            (void)hipGetLastError();
            auto status = hipStreamBeginCapture(s0_, hipStreamCaptureModeThreadLocal);
            if (status == hipSuccess) {
                try {
                    enqueue();
                } catch (...) {
                    (void)hipStreamEndCapture(s0_, &graph);
                    if (graph) (void)hipGraphDestroy(graph);
                    throw;
                }
                const auto launch_status = hipGetLastError();
                status = hipStreamEndCapture(s0_, &graph);
                if (status == hipSuccess) status = launch_status;
                if (status == hipSuccess && graph)
                    status = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                if (graph) (void)hipGraphDestroy(graph);
            }
            if (status != hipSuccess || !exec) {
                if (exec) (void)hipGraphExecDestroy(exec);
                exec = nullptr;
                graph_enabled_ = false;
                (void)hipGetLastError();
                std::fprintf(stderr, "[mofu] nemochonk: HIP dense graph unavailable (%s), using eager launches\n",
                             hipGetErrorString(status));
                return false;
            }
        }
        hip_require(hipGraphLaunch(exec, s0_), "nemochonk dense graph launch");
        return true;
    }

    template<bool Profile>
    int32_t run_forward_impl(std::span<const int32_t> tokens, std::span<float> out_logits, bool greedy, ForwardKind kind,
                             int32_t* verify_preds) {
        const auto & cfg = model_->cfg;
        const int32_t M = static_cast<int32_t>(tokens.size());
        const ForwardEffects effects = forward_effects(kind, M);
        // Decode numerics for every row: each row is bit for bit the decode of its position (verify_policy.hpp).
        const bool rows = decode_rows(kind, M, model_->exact);
        require(kind != ForwardKind::Verify || (rows && M >= 2 && M <= verify_capacity_ && verify_preds),
                "NemoChonk verification width exceeds the session's capacity");
        require(kind != ForwardKind::Replay ||
                    ((model_->exact || dev1_ >= 0) ? M == 1 : (rows && M <= std::max(2, verify_capacity_))),
                "NemoChonk replay width");
        require(kind != ForwardKind::Decode || M == 1, "NemoChonk decode is one row");
        if (rows && M > 1) require(cfg.n_expert_used * M <= kVerifyRoutesMax, "NemoChonk rows exceed the route records");
        PinnedExperts::PauseGuard pin_pause(effects.pause_pinning ? model_->pinned.get() : nullptr);
        const int32_t D = cfg.n_embd;
        const int32_t L = cfg.moe_latent_size;
        auto* events = Profile ? profile_events_.get() : nullptr;
        auto* cp = Profile ? &events->stats : nullptr;

        hip_require(hipSetDevice(dev0_), "set dev0");
        // The drafter's context takes the rows the last forward committed before this one overwrites the tap staging.
        if (df2_) df2_flush_pending();
        if constexpr (Profile) {
            events->begin(s0_);
            cp->detailed = profile_detail_;
        }
        auto measure = [&](DenseStage stage, const auto& enqueue) {
            if constexpr (Profile) {
                if (profile_detail_) {
                    const auto begin = events->record(s0_);
                    enqueue();
                    events->sum(begin, events->record(s0_), cp->dense_stages[size_t(stage)]);
                    return;
                }
            }
            enqueue();
        };
        auto* device_step = !Profile && rows && effects.graphs && graph_enabled_
            ? static_cast<DecodeStepArgs*>(step_args_.ptr) : nullptr;
        const DecodeStepArgs step{pos_, ready_seq_};
        const bool sparse = pos_ + M > cfg.indexer_top_k;
        require(ready_seq_ <= (std::numeric_limits<int32_t>::max)() - int(dense_segments_.size()), "ready sequence exhausted");
        const bool whole = !Profile && model_->block_experts && (M == 1 || rows) && sync_block_records(); // Without the host.
        const auto t_fwd0 = Profile ? Clock::now() : Clock::time_point{};
        stage_embeddings(tokens, pos_);
        if constexpr (Profile) cp->embed_host_ms += profile_ms(Clock::now() - t_fwd0);
        if (M == 1 || rows) {
            launch_hc_init_streams(s0_, d_h_embd_, static_cast<float *>(streams_buf_.ptr), M, D, device_step, step);
        } else {
            hip_require(rdna4::runtime::copy_pinned(embd_buf_.ptr, h_embd_, static_cast<size_t>(M) * D * sizeof(float),
                                       hipMemcpyHostToDevice, s0_), "upload embd");
            launch_hc_init_streams(s0_, static_cast<const float *>(embd_buf_.ptr),
                                   static_cast<float *>(streams_buf_.ptr), M, D, device_step, step);
        }
        const auto embed_done = Profile ? events->record(s0_) : nullptr;
        const auto t_embed = Profile ? Clock::now() : Clock::time_point{};
        auto dense_start = embed_done;

        // Start the persistent worker before the first routed layer.
        struct PersistentGuard {
            NemoSession* self;
            ~PersistentGuard() {
                if constexpr (Profile) {
                    if (self->profile_peer_watch_ && self->peer_active_) self->profile_peer_watch_->finish();
                }
                self->stop_persistent_peer(true);
            }
        } peer_guard{this};
        if ((M == 1 || (M == 2 && !model_->exact)) &&
            persistent_peer_ && decode_peer_.mode != DecodePeer::Off) {
            start_persistent_peer(M);
        }

        // An update of the streams waits here for the next reads of them, to share their launch.
        HcWrite stream_write;
        auto step_streams = [&](const HcRead& read, const HcRead& other = {}) {
            launch_hc_step(s0_, static_cast<float*>(streams_buf_.ptr), stream_write, read, other, M, cfg.rms_eps);
            stream_write = {};
        };

        // The attention read of layer il; after a DFlash-2 tap layer it also leaves its rows in the drafter's tap staging.
        auto attn_read = [&](int il, const LayerWeights& lw) {
            HcRead read{lw.hc_attn_read, lw.attn_norm, static_cast<float*>(cur_buf_.ptr)};
            if (const int tap = df2_ ? df2_tap_of(il) : -1; tap >= 0) {
                read.copy16 = df2_taps_ + size_t(tap) * D;
                read.copy_stride = df2::kTapWidth;
            }
            return read;
        };

        // Publish the router first so routed CPU and GPU1 work can overlap
        // the attention and shared FFN queued immediately afterwards.
        auto queue_layer = [&](int il, int target_seq, const DecodeStepArgs* graph_step) {
            const auto & lw = model_->layers[il];
            const bool is_moe = cfg.is_moe(il);

            // --- Phase A: Enqueue Shortcut-MoE Router + Latent Down + Async D2H + Mapped Signal Flag ---
            if (is_moe) {
                measure(DenseStage::RouterHandoff, [&] {
                    auto* shortcut = static_cast<float*>(shortcut_buf_.ptr);
                    step_streams({lw.hc_moe_read, lw.ffn_pre_exp_norm, shortcut}, attn_read(il, lw));
                    auto* router_logits = static_cast<float*>(router_logits_buf_.ptr);
                    auto* latent = static_cast<float*>(latent_in_buf_.ptr);
                    if (M <= 2 || rows) {
                        launch_router_latent(s0_, lw.ffn_gate_inp, lw.ffn_latent_down, shortcut, router_logits, latent, M);
                        auto* done = M >= 3 ? static_cast<unsigned*>(route_done_.ptr) : nullptr;
                        RouteToHost to{d_h_ids_, d_h_wts_, d_h_lat_in_, d_ready_flag_, done};
                        if (whole) // For queue_block_experts. It has the latent input, so this copy of it goes unused.
                            to = {static_cast<int32_t*>(router_ids_buf_.ptr), static_cast<float*>(router_wts_buf_.ptr),
                                  static_cast<float*>(latent_out_buf_.ptr), static_cast<int32_t*>(route_flag_.ptr), done};
                        launch_route_and_publish(s0_, router_logits, lw.ffn_exp_probs_b, latent, to, M, L,
                                                 cfg.expert_weights_scale, cfg.router_bias_on_logits, target_seq, graph_step);
                        return;
                    }
                    launch_f32_linear(s0_, lw.ffn_gate_inp, static_cast<const float *>(shortcut_buf_.ptr),
                                      static_cast<float *>(router_logits_buf_.ptr), M, cfg.n_expert, D);
                    launch_moe_router_top10(s0_, static_cast<const float *>(router_logits_buf_.ptr), lw.ffn_exp_probs_b,
                                            static_cast<int32_t *>(router_ids_buf_.ptr),
                                            static_cast<float *>(router_wts_buf_.ptr),
                                            M, cfg.expert_weights_scale, cfg.router_bias_on_logits);
                    project_dense(lw.ffn_latent_down, static_cast<const float *>(shortcut_buf_.ptr),
                                       static_cast<float *>(latent_in_buf_.ptr), M);
                    hip_require(rdna4::runtime::copy_pinned(h_ids_, router_ids_buf_.ptr, static_cast<size_t>(M) * cfg.n_expert_used * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, s0_), "d2h ids");
                    hip_require(rdna4::runtime::copy_pinned(h_wts_, router_wts_buf_.ptr, static_cast<size_t>(M) * cfg.n_expert_used * sizeof(float),
                                               hipMemcpyDeviceToHost, s0_), "d2h wts");
                    hip_require(rdna4::runtime::copy_pinned(h_lat_in_, latent_in_buf_.ptr, static_cast<size_t>(M) * L * sizeof(float),
                                               hipMemcpyDeviceToHost, s0_), "d2h latent");
                    launch_signal_flag(s0_, d_ready_flag_, target_seq);
                });
                if (!graph_step && !whole) done0_.submit(s0_);
            }

            // --- Phase B: IMMEDIATELY Enqueue GPU 0 SSM/Attn + Shared Expert (ZERO GPU 0 idle bubble!) ---
            if (!is_moe)
                measure(DenseStage::HcNorm, [&] {
                    step_streams(attn_read(il, lw));
                });

            if (cfg.is_recr(il)) {
                const int32_t ri = recr_idx_[il];
                float * conv_st = static_cast<float *>(conv_states_.ptr) + static_cast<size_t>(ri) * 3 * cfg.ssm_channels();
                float * ssm_st = static_cast<float *>(ssm_states_.ptr) + static_cast<size_t>(ri) * cfg.ssm_n_group * cfg.ssm_v_dim() * cfg.ssm_d_state;

                measure(DenseStage::ProjQkv, [&] {
                    if (rows || M == 1) {
                        // Q, K, V, gate, alpha and beta share a GEMV launch.
                        const Proj descs[6] = {
                            {lw.wq, static_cast<float *>(q_buf_.ptr), 0, 0},
                            {lw.wk, static_cast<float *>(k_buf_.ptr), 0, 0},
                            {lw.wv, static_cast<float *>(v_buf_.ptr), 0, 0},
                            {lw.wg, static_cast<float *>(gate_buf_.ptr), 0, 0},
                            {DenseView{lw.ssm_alpha, nullptr, 24, D}, static_cast<float *>(alpha_raw_buf_.ptr), 0, 0},
                            {DenseView{lw.ssm_beta, nullptr, 72, D}, static_cast<float *>(beta_raw_buf_.ptr), 0, 0},
                        };
                        project_dense_multi(descs, static_cast<const float *>(cur_buf_.ptr), D, M);
                    } else {
                        project_dense(lw.wq, static_cast<const float *>(cur_buf_.ptr), static_cast<float *>(q_buf_.ptr), M);
                        project_dense(lw.wk, static_cast<const float *>(cur_buf_.ptr), static_cast<float *>(k_buf_.ptr), M);
                        project_dense(lw.wv, static_cast<const float *>(cur_buf_.ptr), static_cast<float *>(v_buf_.ptr), M);
                        project_dense(lw.wg, static_cast<const float *>(cur_buf_.ptr), static_cast<float *>(gate_buf_.ptr), M);
                        launch_bf16_linear(s0_, lw.ssm_alpha, static_cast<const float *>(cur_buf_.ptr), static_cast<float *>(alpha_raw_buf_.ptr), M, 24, D);
                        launch_bf16_linear(s0_, lw.ssm_beta,  static_cast<const float *>(cur_buf_.ptr), static_cast<float *>(beta_raw_buf_.ptr),  M, 72, D);
                    }
                });
                // Slot-major snapshots: slot t (all layers) is the state after row t, for rows 0 .. M - 2.
                float * conv_snaps = nullptr;
                float * ssm_snaps = nullptr;
                if (effects.snapshots && M >= 2) {
                    conv_snaps = static_cast<float *>(conv_snap_.ptr) + size_t(ri) * 3 * cfg.ssm_channels();
                    ssm_snaps = static_cast<float *>(ssm_snap_.ptr) +
                                size_t(ri) * cfg.ssm_n_group * cfg.ssm_v_dim() * cfg.ssm_d_state;
                }
                const size_t conv_slot = conv_states_.bytes / sizeof(float), ssm_slot = ssm_states_.bytes / sizeof(float);
                measure(DenseStage::SsmConvGdp, [&] {
                    launch_ssm_conv1d_silu(s0_, static_cast<const float *>(q_buf_.ptr),
                                           static_cast<const float *>(k_buf_.ptr), static_cast<const float *>(v_buf_.ptr),
                                           lw.ssm_conv1d, conv_st,
                                           static_cast<float *>(q_conv_buf_.ptr), static_cast<float *>(k_conv_buf_.ptr),
                                           static_cast<float *>(v_conv_buf_.ptr), M, conv_snaps, conv_slot, rows || M <= 2);
                    if (rows) {
                        launch_gdp_recurrence_fused(s0_, static_cast<const float *>(q_conv_buf_.ptr),
                            static_cast<const float *>(k_conv_buf_.ptr), static_cast<const float *>(v_conv_buf_.ptr),
                            static_cast<const float *>(alpha_raw_buf_.ptr), static_cast<const float *>(beta_raw_buf_.ptr),
                            lw.ssm_dt_b, lw.ssm_a, cfg.ssm_decay_min, ssm_st, static_cast<float *>(gdp_out_buf_.ptr), M,
                            ssm_snaps, ssm_slot);
                    } else {
                        launch_gdp_alpha_beta(s0_, static_cast<const float *>(alpha_raw_buf_.ptr), lw.ssm_dt_b, lw.ssm_a,
                                              static_cast<float *>(g_buf_.ptr),
                                              static_cast<const float *>(beta_raw_buf_.ptr), static_cast<float *>(beta_buf_.ptr),
                                              M, cfg.ssm_decay_min);
                        launch_gdp_recurrence(s0_, static_cast<const float *>(q_conv_buf_.ptr),
                                              static_cast<const float *>(k_conv_buf_.ptr), static_cast<const float *>(v_conv_buf_.ptr),
                                              static_cast<const float *>(g_buf_.ptr), static_cast<const float *>(beta_buf_.ptr),
                                              ssm_st, static_cast<float *>(gdp_out_buf_.ptr), M, ssm_snaps, ssm_slot);
                    }
                    launch_gdp_gate_rmsnorm(s0_, static_cast<const float *>(gdp_out_buf_.ptr),
                                            static_cast<const float *>(gate_buf_.ptr), lw.ssm_norm,
                                            static_cast<float *>(gdp_out_buf_.ptr), M, cfg.rms_eps);
                    project_dense(lw.wo, static_cast<const float *>(gdp_out_buf_.ptr), static_cast<float *>(out_buf_.ptr), M);
                });
            } else {
                const int32_t ai = attn_idx_[il];
                void * kc = static_cast<uint8_t *>(k_caches_.ptr) + static_cast<size_t>(ai) * kv_cache_bytes();
                void * vc = static_cast<uint8_t *>(v_caches_.ptr) + static_cast<size_t>(ai) * kv_cache_bytes();
                uint16_t * ikc = static_cast<uint16_t *>(idx_k_caches_.ptr) + static_cast<size_t>(ai) * context_ * cfg.indexer_head_dim;

                measure(DenseStage::ProjQkv, [&] {
                    if (rows || M == 1) {
                        const Proj descs[4] = {
                            {lw.wq, static_cast<float *>(q_buf_.ptr), 0, 0},
                            {lw.wk, static_cast<float *>(k_buf_.ptr), 0, 0},
                            {lw.wv, static_cast<float *>(v_buf_.ptr), 0, 0},
                            {DenseView{lw.idx_attn_k, nullptr, 128, D}, static_cast<float *>(idx_k_raw_buf_.ptr), 0, 0},
                        };
                        project_dense_multi(descs, static_cast<const float *>(cur_buf_.ptr), D, M);
                    } else {
                        project_dense(lw.wq, static_cast<const float *>(cur_buf_.ptr), static_cast<float *>(q_buf_.ptr), M);
                        project_dense(lw.wk, static_cast<const float *>(cur_buf_.ptr), static_cast<float *>(k_buf_.ptr), M);
                        project_dense(lw.wv, static_cast<const float *>(cur_buf_.ptr), static_cast<float *>(v_buf_.ptr), M);
                        launch_bf16_linear(s0_, lw.idx_attn_k, static_cast<const float *>(cur_buf_.ptr), static_cast<float *>(idx_k_raw_buf_.ptr), M, 128, D);
                    }
                });
                measure(DenseStage::MqaAttn, [&] {
                    launch_mqa_kv_store(s0_, static_cast<const float *>(k_buf_.ptr), static_cast<const float *>(v_buf_.ptr), kc, vc, kv_q8_cells(), pos_, M, graph_step);
                    launch_indexer_k_store_f16(s0_, static_cast<const float *>(idx_k_raw_buf_.ptr),
                                               lw.idx_k_norm, lw.idx_k_norm_b, ikc, pos_, M, cfg.ln_eps, graph_step);

                    const int32_t * sparse_ptr = nullptr;
                    if (sparse) {
                        launch_layernorm_f32(s0_, static_cast<const float *>(cur_buf_.ptr), lw.idx_q_norm, lw.idx_q_norm_b,
                                             static_cast<float *>(idx_q_norm_buf_.ptr), M, D, cfg.ln_eps);
                        project_bf16(lw.idx_attn_q_b, static_cast<const float *>(idx_q_norm_buf_.ptr),
                                     static_cast<float *>(idx_q_buf_.ptr), M, 512, D, rows);
                        launch_f32_linear(s0_, lw.idx_proj, static_cast<const float *>(cur_buf_.ptr),
                                          static_cast<float *>(idx_w_buf_.ptr), M, 4, D);
                        for (int32_t off = 0; off < M; off += 256) {
                            const int32_t slice = std::min<int32_t>(256, M - off);
                            hipEvent_t scored = nullptr;
                            const auto first = Profile && profile_detail_ ? events->record(s0_) : nullptr;
                            launch_indexer_topk(
                                s0_,
                                static_cast<const float *>(idx_q_buf_.ptr) + static_cast<size_t>(off) * 512,
                                static_cast<const float *>(idx_w_buf_.ptr) + static_cast<size_t>(off) * 4,
                                ikc,
                                static_cast<int32_t *>(idx_topk_buf_.ptr) + static_cast<size_t>(off) * cfg.indexer_top_k,
                                static_cast<float *>(idx_scores_buf_.ptr),
                                pos_ + off, slice, cfg.indexer_top_k, graph_step, static_cast<int32_t>(context_),
                                idx_select_buf_.ptr, first ? std::function<void()>([&] { scored = events->record(s0_); }) : nullptr);
                            if (first) {
                                events->sum(first, scored, cp->dense_stages[size_t(DenseStage::IndexerScores)]);
                                events->sum(scored, events->record(s0_), cp->dense_stages[size_t(DenseStage::IndexerSelect)]);
                            }
                        }
                        sparse_ptr = static_cast<const int32_t *>(idx_topk_buf_.ptr);
                    }

                    // Reuse k_buf_ as MQA output (size M * 4096 floats fits easily inside k_buf_ [M * 9216])
                    launch_mqa_attn_d256(s0_, static_cast<const float *>(q_buf_.ptr), kc, vc, kv_q8_cells(), sparse_ptr,
                                         static_cast<float *>(k_buf_.ptr), pos_, M, cfg.indexer_top_k,
                                         static_cast<float *>(mqa_partial_buf_.ptr), graph_step, rows);
                    project_dense(lw.wo, static_cast<const float *>(k_buf_.ptr), static_cast<float *>(out_buf_.ptr), M);
                });
            }

            stream_write = {lw.hc_attn_mix, lw.hc_attn_write, static_cast<const float*>(out_buf_.ptr)};

            // --- Phase C: FFN / MoE Block ---
            if (cfg.has_ffn(il)) {
                measure(DenseStage::HcNorm, [&] {
                    step_streams({lw.hc_ffn_read, lw.ffn_norm, static_cast<float*>(cur_buf_.ptr)});
                });

                measure(DenseStage::SharedDenseFfn, [&] {
                    auto* hidden = static_cast<float*>(ffn_h_buf_.ptr);
                    auto* down = static_cast<float*>(is_moe ? shared_buf_.ptr : out_buf_.ptr);
                    project_ffn_up(is_moe ? lw.ffn_up_shexp : lw.ffn_up, static_cast<const float*>(cur_buf_.ptr), hidden, M, rows);
                    project_dense(is_moe ? lw.ffn_down_shexp : lw.ffn_down, hidden, down, M);
                });
                if (!is_moe) stream_write = {lw.hc_ffn_mix, lw.hc_ffn_write, static_cast<const float*>(out_buf_.ptr)};
            }
        };

        auto queue_moe_output = [&](int il) {
            const auto& lw = model_->layers[il];
            measure(DenseStage::LatentUp, [&] {
                if (M > 1 && !rows) // Decode-numerics rows were normalized by launch_reduce_local_rmsnorm_rows.
                    launch_rmsnorm_f32(s0_, static_cast<const float*>(latent_out_buf_.ptr), lw.ffn_routed_norm,
                                       static_cast<float*>(latent_norm_buf_.ptr), M, L, cfg.rms_eps);
                const auto* latent = static_cast<const float*>(latent_norm_buf_.ptr);
                auto* shared = static_cast<float*>(shared_buf_.ptr);
                auto* out = static_cast<float*>(out_buf_.ptr);
                if (rows) {
                    project_dense(lw.ffn_latent_up, latent, shared, M, true);
                } else {
                    project_dense(lw.ffn_latent_up, latent, out, M);
                    launch_vec_add_f32(s0_, out, shared, out, M * D);
                }
            });
            stream_write = {lw.hc_ffn_mix, lw.hc_ffn_write,
                            static_cast<const float*>(rows ? shared_buf_.ptr : out_buf_.ptr)};
        };

        int first = 0;
        int pending_moe = -1;
        if (whole) {
            const int target_seq = ++ready_seq_;
            const int last_moe = [&] { int il = cfg.n_layers - 1; while (!cfg.is_moe(il)) --il; return il; }();
            const auto queue_step = [&](const DecodeStepArgs* graph_step, int seq) {
                for (int il = 0; il < cfg.n_layers; ++il) {
                    queue_layer(il, seq, graph_step);
                    if (!cfg.is_moe(il)) continue;
                    if (stream_write.update) step_streams({});
                    queue_block_experts(il, M, seq, graph_step, il == last_moe);
                    queue_moe_output(il);
                }
                if (stream_write.update) step_streams({});
            };
            const bool replayed = device_step && graph_enabled_ &&
                replay_dense_segment(whole_step_[M - 1][sparse][effects.snapshots && M >= 2], [&] { queue_step(device_step, target_seq - step.ready_base); });
            if (!replayed) queue_step(nullptr, target_seq);
        } else for (auto& segment : dense_segments_) {
            const int last = segment.end - 1;
            const bool routed = cfg.is_moe(last);
            const int target_seq = routed ? ++ready_seq_ : 0;
            auto queue_segment = [&](const DecodeStepArgs* graph_step, int seq) {
                if (pending_moe >= 0) queue_moe_output(pending_moe);
                for (int il = first; il < segment.end; ++il) queue_layer(il, seq, graph_step);
                if (stream_write.update) step_streams({}); // A replayed graph leaves nothing behind.
            };
            bool replayed = false;
            if (device_step && graph_enabled_) {
                // One graph per width, MQA kind and snapshot use; the live and snapshot buffers never move.
                const bool sparse_shape = segment.has_attention && sparse;
                const bool snap_shape = effects.snapshots && M >= 2;
                replayed = replay_dense_segment(segment.exec[M - 1][sparse_shape][snap_shape], [&] {
                    queue_segment(device_step, target_seq - step.ready_base);
                });
            }
            if (!replayed) queue_segment(nullptr, target_seq);
            first = segment.end;
            if (!routed) break;
            pending_moe = last;
            const int il = last;
            const auto& lw = model_->layers[il];
            const int ff = cfg.n_ff_exp[il];
            if constexpr (Profile) events->sum(dense_start, events->record(s0_), cp->dense_ms);
            // Flush WDDM command queue and spin on mapped host flag (~2 us vs 350 us hipStreamSynchronize!)
            const auto t_wait0 = Profile ? Clock::now() : Clock::time_point{};
            auto check_stream = [&] {
                const auto status = hipStreamQuery(s0_);
                if (status != hipErrorNotReady) hip_require(status, "nemochonk handoff stream");
                if (status == hipSuccess) require(*h_ready_flag_ >= target_seq, "nemochonk handoff signal missing");
            };
            done0_.submit(s0_);
            for (unsigned spins = 0; *h_ready_flag_ < target_seq; ++spins) {
                _mm_pause();
                if ((spins & 0xffffu) == 0xffffu) check_stream();
            }
            if constexpr (Profile) {
                auto& sample = events->moe[il];
                sample.start = Clock::now();
                cp->layers[il].gpu0_ms += profile_ms(sample.start - t_wait0);
            }

            const int local = run_experts<Profile>(il, lw, M, L, ff, kind, rows);
            const auto reduce_start = Profile ? events->record(s0_) : nullptr;

            // Combine CPU+GPU1 latent sum with GPU0 hot experts and run routed_norm -> latent_up.
            // For M=1, fuse deterministic local partial reduction + RMSNorm directly from mapped memory (1 launch, zero SDMA!).
            if (M == 1) {
                launch_reduce_local_rmsnorm_f32(
                    s0_, d_h_lat_out_, static_cast<const float *>(gpu0_exp_part_.ptr), local,
                    lw.ffn_routed_norm, static_cast<float *>(latent_norm_buf_.ptr), L, cfg.rms_eps);
                if constexpr (Profile) dense_start = events->record(s0_);
            } else if (rows) {
                // Every row: its mapped host sum plus its GPU 0 partials in rank order, then the routed norm, as at M = 1.
                launch_reduce_local_rmsnorm_rows(
                    s0_, d_h_lat_out_, static_cast<const float *>(gpu0_exp_part_.ptr), verify_local_, M,
                    cfg.n_expert_used, lw.ffn_routed_norm, static_cast<float *>(latent_norm_buf_.ptr), L, cfg.rms_eps);
                if constexpr (Profile) dense_start = events->record(s0_);
            } else {
                hip_require(rdna4::runtime::copy_pinned(latent_out_buf_.ptr, h_lat_out_, static_cast<size_t>(M) * L * sizeof(float),
                                           hipMemcpyHostToDevice, s0_), "h2d latent_out");
                if (local > 0) {
                    launch_vec_add_f32(s0_, static_cast<const float *>(latent_out_buf_.ptr),
                                       static_cast<const float *>(gpu0_exp_y_.ptr),
                                       static_cast<float *>(latent_out_buf_.ptr), M * L);
                }
                if constexpr (Profile) dense_start = events->record(s0_);
            }
            if constexpr (Profile) events->sum(reduce_start, dense_start, cp->layers[il].reduce_ms);
        }
        if (pending_moe == cfg.n_layers - 1) queue_moe_output(pending_moe);
        if (stream_write.update) step_streams({});

        if constexpr (Profile) events->sum(dense_start, events->record(s0_), cp->dense_ms);

        // Dismiss persistent GPU1 worker BEFORE GPU0 LM head so it exits cleanly during the 3.5 ms LM head!
        stop_persistent_peer(false);

        pos_ += M;

        // Save raw pre-output_norm hidden states for NextN MTP when loaded
        if (model_->mtp.loaded) {
            step_streams({model_->hc_head_read, nullptr, static_cast<float*>(mtp_h_saved_.ptr)});
        }

        // One dense dispatch and one host join for the requested rows.
        int32_t best_id = -1;
        hipEvent_t head_start = nullptr;
        Clock::time_point t_head_start, t_head_done;
        const bool output = effects.all_rows || !out_logits.empty() || greedy;
        // DFlash-2 tap 4 (layer 39) is the head's read. When the head reads fewer rows than ran (prefill, replay), read them all.
        HcRead head_read{model_->hc_head_read, model_->output_norm, static_cast<float*>(cur_buf_.ptr)};
        if (df2_) {
            head_read.copy16 = df2_taps_ + size_t(df2::kTaps - 1) * D;
            head_read.copy_stride = df2::kTapWidth;
            if (!output || (effects.all_rows ? M : 1) != M) {
                launch_hc_step(s0_, static_cast<float*>(streams_buf_.ptr), {}, head_read, {}, M, cfg.rms_eps);
                head_read.copy16 = nullptr;
            }
            // Rows of a verification enter the context once commit_verify() knows how many stay.
            if (kind != ForwardKind::Verify) df2_pending_ = {pos_ - M, M};
        }
        struct MoveCleanup {
            ModelState* m = nullptr;
            ~MoveCleanup() { if (m) m->drop_moves(); }
        } move_cleanup;
        if (output) {
            if constexpr (Profile) {
                t_head_start = Clock::now();
                head_start = events->record(s0_);
            }
            const int32_t head_rows = effects.all_rows ? M : 1;
            const bool find_best = effects.all_rows || greedy;
            auto* head = static_cast<float*>(streams_buf_.ptr) + size_t(M - head_rows) * 3 * D;
            auto * logits = static_cast<float *>(logits_buf_.ptr);
            launch_hc_step(s0_, head, {}, head_read, {}, head_rows, cfg.rms_eps);
            project_dense(model_->output_w, static_cast<const float *>(cur_buf_.ptr), logits, head_rows);
            if (find_best) {
                launch_argmax_f32(s0_, logits, cfg.n_vocab, static_cast<int32_t *>(argmax_id_.ptr),
                                  static_cast<float *>(argmax_val_.ptr), static_cast<int32_t *>(nonfinite_.ptr), head_rows);
                hip_require(rdna4::runtime::copy_pinned(h_best_id_, argmax_id_.ptr, size_t(head_rows) * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, s0_), "d2h id");
                hip_require(rdna4::runtime::copy_pinned(h_nonfinite_, nonfinite_.ptr, size_t(head_rows) * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, s0_), "d2h nonfinite");
            }
            if (!out_logits.empty()) {
                const size_t count = size_t(head_rows) * cfg.n_vocab;
                if (h_logits_count_ < count) {
                    if (h_logits_) (void)hipHostFree(h_logits_);
                    h_logits_ = nullptr;
                    h_logits_count_ = 0;
                    hip_require(hipHostMalloc(reinterpret_cast<void**>(&h_logits_), count * sizeof(float)), "host logits");
                    h_logits_count_ = count;
                }
                hip_require(rdna4::runtime::copy_pinned(h_logits_, logits, count * sizeof(float), hipMemcpyDeviceToHost, s0_), "d2h logits");
            }
            // The moves after this step are looked for while the head runs; discard on error so stale state never leaks.
            // A verification moves nothing before its committed rows are known (commit_verify).
            done0_.arm(s0_);
            if (whole) take_block_routes(M, ready_seq_, effects);
            if (effects.moves_now) {
                move_cleanup.m = model_.get();
                model_->prepare_moves();
            }
            hip_require(done0_.wait(s0_), "sync output head");
            if (!out_logits.empty()) std::copy_n(h_logits_, size_t(head_rows) * cfg.n_vocab, out_logits.data());
            if (find_best) {
                for (int r = 0; r < head_rows; ++r)
                    require(h_nonfinite_[r] == 0, "nonfinite logits");
                if (verify_preds) std::copy_n(h_best_id_, head_rows, verify_preds);
                best_id = h_best_id_[head_rows - 1];
            }
            if constexpr (Profile) t_head_done = Clock::now();
        }
        if (whole && !output) {
            done0_.submit(s0_);
            take_block_routes(M, ready_seq_, effects);
        }
        stop_persistent_peer(true);
        move_cleanup.m = nullptr;
        if (output && effects.moves_now) model_->promote();
        if constexpr (Profile) {
            auto t_fwd1 = Clock::now();
            // The flag behind the head is seen before the runtime has retired the events.
            hip_require(hipStreamSynchronize(s0_), "sync profile forward");
            if (!output) t_fwd1 = Clock::now();
            events->collect();
            cp->embed_ms += profile_ms(std::max(t_embed, events->host_time(embed_done)) - t_fwd0);
            if (output) {
                // Exclude work still queued before the head, including the hidden-state save.
                const auto start = std::max(t_head_start, events->host_time(head_start));
                cp->lm_head_sync_ms += std::max(0.0, profile_ms(t_head_done - start));
            }
            for (int il = 0; il < cfg.n_layers; ++il) {
                const auto& sample = events->moe[il];
                if (sample.start == Clock::time_point{}) continue;
                auto& lp = cp->layers[il];
                if (profile_detail_) cp->dense_stages[size_t(DenseStage::Gpu0Moe)] += lp.gpu0_local_ms + lp.stream_gpu_ms;
                const auto local = sample.local_done ? events->host_time(sample.local_done) : Clock::time_point{};
                const auto stream = sample.stream_done ? events->host_time(sample.stream_done) : Clock::time_point{};
                if (sample.stream_done)
                    lp.stream_ms += std::max(0.0, profile_ms(stream - sample.stream_start));
                if (M <= 2 && sample.local_done)
                    lp.gpu0_residual_ms += std::max(0.0, profile_ms(local - sample.host_join));
                auto offset = [&](Clock::time_point end) {
                    return end == Clock::time_point{} ? -1.0 : std::max(0.0, profile_ms(end - sample.start));
                };
                lp.completions({offset(sample.cpu_done), offset(local), offset(stream), offset(sample.peer_done)});
            }
            ++cp->forwards;
            cp->tokens += static_cast<uint64_t>(M);
            cp->total_ms += profile_ms(t_fwd1 - t_fwd0);
            profiler_.add(NemoProfiler::classify(kind, M), *cp);
        }
        return best_id;
    }

    void start_persistent_peer(int M) {
        h_db_->cmd_seq = 0;
        h_db_->done_seq = 0;
        h_db_->timed_out = 0;
        peer_seq_ = 0;
        hip_require(hipSetDevice(dev1_), "set dev1 persistent");
        launch_peer_persistent_mxfp4(
            s1_, static_cast<const uint8_t*>(model_->exp_cache_gpu[1].ptr),
            model_->pair_bytes, model_->up_bytes,
            d_db_, static_cast<float*>(gpu1_exp_h_.ptr),
            static_cast<float*>(gpu1_exp_x_.ptr),
            static_cast<ExpertRoute*>(gpu1_r_cache_.ptr),
            static_cast<uint32_t*>(gpu1_bar_.ptr),
            M, model_->cfg.moe_latent_size, 4096, model_->cfg.relu_clamp, peer_blocks_, peer_timeout_ticks_,
            model_->device_slots(1));
        hip_require(hipGetLastError(), "launch persistent peer");
        peer_active_ = true;
        done1_.submit(s1_);
        hip_require(hipSetDevice(dev0_), "restore dev0 persistent");
    }

    bool wait_persistent_peer() {
        while (std::atomic_ref<int32_t>(h_db_->done_seq).load(std::memory_order_acquire) < peer_seq_ &&
               !std::atomic_ref<int32_t>(h_db_->timed_out).load(std::memory_order_acquire)) {
            _mm_pause();
        }
        if (!std::atomic_ref<int32_t>(h_db_->timed_out).load(std::memory_order_acquire)) return true;
        std::fprintf(stderr, "[mofu] nemochonk: persistent peer timed out; retrying on the peer stream\n");
        persistent_peer_ = false;
        stop_persistent_peer(true);
        hip_require(hipSetDevice(dev1_), "set peer retry device");
        const auto drained = hipStreamSynchronize(s1_);
        hip_require(hipSetDevice(dev0_), "restore primary after peer drain");
        hip_require(drained, "drain persistent peer");
        return false;
    }

    void submit_peer_routes(int M, int count, bool q8) {
        peer_m_ = M;
        peer_n_ = count;
        peer_q8_ = q8;
        peer_bucket_ = false;
        int expected = Idle;
        if (!slot_.compare_exchange_strong(expected, Busy)) {
            if (expected == Failed) std::rethrow_exception(peer_error_);
            throw std::logic_error("peer slot busy");
        }
        slot_.notify_one();
    }

    void ring_peer(int M, int count) {
        h_db_->n_routes = count;
        std::memcpy(h_db_->routes, jobs_[1], size_t(count) * sizeof(ExpertRoute));
        std::memcpy(h_db_->x_in, h_lat_in_, size_t(M) * model_->cfg.moe_latent_size * sizeof(float));
        std::atomic_ref<int32_t>(h_db_->cmd_seq).store(++peer_seq_, std::memory_order_release);
    }

    void wait_peer_stream() {
        while (slot_.load(std::memory_order_acquire) == Busy) _mm_pause();
        if (slot_.load(std::memory_order_acquire) == Failed) std::rethrow_exception(peer_error_);
    }

    void stop_persistent_peer(bool wait_exit) {
        if (!peer_active_) return;
        std::atomic_ref<int32_t>(h_db_->cmd_seq).store(-1, std::memory_order_release);
        if (!wait_exit) return;
        while (std::atomic_ref<int32_t>(h_db_->done_seq).load(std::memory_order_acquire) != -1 &&
               !std::atomic_ref<int32_t>(h_db_->timed_out).load(std::memory_order_acquire)) {
            _mm_pause();
        }
        peer_active_ = false;
    }

    uint32_t max_batch_ = 256;
    int32_t pos_ = 0;
    int dev0_ = 0;
    int dev1_ = -1;
    hipStream_t s0_ = nullptr;
    hipStream_t copy_s0_ = nullptr;
    hipStream_t s1_ = nullptr;
    float* h_logits_ = nullptr;     // pinned rows of a sampled step
    size_t h_logits_count_ = 0;
    rdna4::runtime::StreamDone done0_, done_copy0_, done1_;   // of s0_, copy_s0_, s1_
    hipEvent_t stage_copy_ev_[2]{};
    hipEvent_t stage_comp_ev_[2]{};
    hipEvent_t stage_meta_ev_[4]{};
    static constexpr int kStageBatch = 12;
    // Block experts: places in VRAM for those without a slot, and their activations.
    static constexpr int kBlockPlaces = 16;
    DevBuf block_places_, block_x16_, block_x8_, block_h8_;
    uint8_t *h_block_stage_ = nullptr, *d_block_stage_ = nullptr; // [kBlockPlaces] records
    BlockStep *h_block_steps_ = nullptr, *d_block_steps_ = nullptr; // [layers]
    // Steps without the host (sync_block_records): where every expert is, as BlockTable::records, and what the GPU routed to.
    uint64_t *h_records_ = nullptr, *d_records_ = nullptr;          // [layers][experts]
    int32_t *h_all_ids_ = nullptr, *d_all_ids_ = nullptr;           // [layers][kVerifyRoutesMax]
    std::vector<uint64_t> records_;                                 // Copy of h_records_, which is slow to read.
    struct PinnedAt { const uint8_t* host = nullptr; uint64_t device = 0; };
    std::vector<PinnedAt> pinned_at_;                               // [layers * experts]
    DevBuf block_step_, block_zero_, route_flag_;                   // BlockStep, [kVerifyMax][latent] zeros, unused flag
    hipGraphExec_t whole_step_[kVerifyMax][2][2]{};                 // As DenseSegment::exec.
    int stage_capacity_ = 0;
    int stage_batch_ = 0;     // Experts a chunk takes, at most stage_capacity_: TransferPlan::stage_divisor.
    TransferPlan transfer_;   // ModelState::transfer, or the plan a replay times.
    bool transfer_split_ = false; // transfer_ changes the stream policy (not the default schedule).
    // The schedule once, for every prompt after it: the streaming path reads the results, not the plan's options.
    void set_transfer(const TransferPlan& plan) {
        transfer_ = plan;
        stage_batch_ = stage_batch(stage_capacity_, plan);
        transfer_split_ = plan.stream_all || plan.share_scale != 1.0;
    }
    bool replay_inputs_ = false;
    uint64_t stage_seq_ = 0;
    bool stage_copy_live_[2]{}, stage_unpack_live_[2]{}, stage_meta_live_[4]{};
    RouteCsr grouped_csr_, stage_csr_[4], peer_csr_;
    std::vector<int> compact_routes_, route_to_compact_;
    DevBuf gpu0_bucket_part_, gpu1_bucket_sum_;
    int peer_wmma_tiles_ = 0;
    bool prefill_gpu_stream_ = false;
    bool prefill_peer_explicit_ = false;
    int prefill_gpu_min_ = 0;
    double prefill_gpu_share_ = -1.0;
    DevBuf gpu0_stage_raw_[2], gpu0_stage_split_;
    DevBuf gpu0_tiles_buf_[4], gpu0_toks_buf_[4], gpu0_wts_buf_[4];
    uint8_t * h_stage_raw_[2]{};
    ExpertBucketTile * h_tiles_[4]{};
    int32_t * h_btoks_[4]{};
    float * h_bwts_[4]{};
    DevBuf gpu1_tiles_buf_, gpu1_toks_buf_, gpu1_wts_buf_;
    ExpertBucketTile * h_peer_tiles_ = nullptr;
    int32_t * h_peer_toks_ = nullptr;
    float * h_peer_wts_ = nullptr;

    std::vector<int32_t> recr_idx_;
    std::vector<int32_t> attn_idx_;

    DevBuf conv_states_, ssm_states_, k_caches_, v_caches_, idx_k_caches_;
    DevBuf conv_snap_, ssm_snap_, mtp_k_cache_, mtp_v_cache_, mtp_idx_k_cache_;
    DevBuf mtp_h_saved_, mtp_h_last_, mtp_eh_buf_, mtp_x_buf_;
    hipEvent_t mtp_embd_ready_ = nullptr;
    bool mtp_embd_pending_ = false;
    double draft_ms_ = 0.0, verify_ms_ = 0.0;
    rdna4::Bytes mtp_extra_vram_ = 0;
    // DFlash-2 drafter (ModelState::Df2Model): caches and scratch of this session, the rows the target's reads left in the tap
    // staging (pending until flushed into the drafter's context), the ring bounds after rewinds, and the round policies.
    bool df2_ = false;
    df2::DflashLayout df2_layout_;
    DevBuf df2_arena_;                    // df2_layout_.total - weight_bytes, from offset weight_bytes on
    uint16_t* df2_taps_ = nullptr;        // [max_batch][5][3072] FP16
    uint16_t* h_df2_anchor_ = nullptr;    // mapped pinned bf16 row of the anchor
    const uint16_t* d_df2_anchor_ = nullptr;
    df2::Pick* h_df2_picks_ = nullptr;    // mapped pinned, block - 1 rows
    df2::Pick* d_df2_picks_ = nullptr;
    struct Df2Pending { int32_t pos = 0, rows = 0; } df2_pending_;
    int32_t df2_swa_lo_ = 0, df2_full_lo_ = 0, df2_written_ = 0; // positions below lo are not in the rings; written: end of context
    hipGraphExec_t df2_exec_ = nullptr;
    bool df2_graph_ = false;
    // Rows after the anchor that get the head and the selector: the most a round can verify (dflash_max_drafts), not
    // block - 1. All B rows still run through the five layers (the block attends to itself without a causal mask).
    int df2_head_rows_ = 1;
    df2::NemoDraftWindow df2_window_;
    df2::NemoDraftPacer pacer_;
    // Multi-row verification (verify_policy.hpp). The rows of a verification stay uncommitted until commit_verify().
    int verify_capacity_ = 1;
    DevBuf route_done_;               // block counter of k_route_and_publish for three rows or more
    VerifyLocalMap verify_local_{};   // of the current decode-numerics MoE layer: route -> GPU 0 partial or -1
    VerifyExpertGroups * h_verify_groups_ = nullptr; // mapped pinned per-layer GPU 0 expert groups (avoids 1.6 KB kernarg spill)
    VerifyExpertGroups * d_h_verify_groups_ = nullptr;
    enum class VerifyState : uint8_t { Idle, Running, Ready, Failed };
    struct PendingVerify {
        VerifyState state = VerifyState::Idle;
        int32_t old_pos = 0, rows = 0;
        std::array<int32_t, kVerifyMax> tokens{};
    } pending_verify_;
    // The routes of a verification by MoE layer, for the mover once the committed rows are known: ids [layer][row * K + r],
    // and how many routes of a row ran on a GPU.
    std::vector<int32_t> verify_ids_;
    std::vector<uint8_t> verify_on_gpu_, verify_layer_seen_;
    rdna4::PrefixLedger ledger_;
    std::vector<rdna4::ImageInput> images_;
    rdna4::StateCheckpointStore ckpts_{rdna4::kv_prefix_max_checkpoints(4)};
    std::vector<float> verify_logits_;
    std::vector<int32_t> sample_window_; // repeat-penalty history of the current sampled round
    DevBuf embd_buf_, streams_buf_, cur_buf_, shortcut_buf_, out_buf_, shared_buf_;
    DevBuf q_buf_, k_buf_, v_buf_, q_conv_buf_, k_conv_buf_, v_conv_buf_, gate_buf_;
    DevBuf alpha_raw_buf_, beta_raw_buf_, g_buf_, beta_buf_, gdp_out_buf_;
    DevBuf idx_q_norm_buf_, idx_q_buf_, idx_k_raw_buf_, idx_w_buf_, idx_scores_buf_, idx_topk_buf_, mqa_partial_buf_;
    DevBuf idx_select_buf_;
    DevBuf ffn_h_buf_, router_logits_buf_, router_ids_buf_, router_wts_buf_;
    DevBuf latent_in_buf_, latent_out_buf_, latent_norm_buf_, gpu0_exp_h_, gpu0_exp_y_, gpu0_exp_part_;
    DevBuf logits_buf_, argmax_id_, argmax_val_, nonfinite_;
    DevBuf gpu1_exp_x_, gpu1_exp_h_, gpu1_exp_y_, gpu1_bar_, gpu1_r_cache_;
    PeerDoorbell * h_db_ = nullptr;
    PeerDoorbell * d_db_ = nullptr;
    bool persistent_peer_ = false;
    bool peer_active_ = false;
    bool save_profile_ = false;
    int32_t peer_seq_ = 0;
    int peer_route_order_[kVerifyRoutesMax]{};
    int32_t peer_blocks_ = 12;
    rdna4::ExpertCacheStats experts_{.valid = true}; // See tally_routes().
    uint64_t peer_timeout_ticks_ = 50000000ull;

    float * h_embd_ = nullptr;
    int32_t * h_ids_ = nullptr;
    float * h_wts_ = nullptr;
    float * h_lat_in_ = nullptr;
    float * h_lat_out_ = nullptr;
    float * d_h_embd_ = nullptr;
    int32_t * d_h_ids_ = nullptr;
    float * d_h_wts_ = nullptr;
    float * d_h_lat_in_ = nullptr;
    float * d_h_lat_out_ = nullptr;
    float * h_gpu1_out_ = nullptr;
    int32_t * h_best_id_ = nullptr;
    int32_t * h_nonfinite_ = nullptr;
    volatile int32_t * h_ready_flag_ = nullptr;
    volatile int32_t * d_ready_flag_ = nullptr;
    int32_t ready_seq_ = 0;

    std::vector<float> cpu_h_scratch_;
    std::vector<Q8Block32> cpu_hq8_scratch_;
    std::vector<float> cpu_y_partials_;
    Q8Block32* cpu_x_q8_ = nullptr; // [max_batch, latent/32], pinned + portable
};

class NemoBackend final : public rdna4::ModelBackend {
public:
    explicit NemoBackend(rdna4::NemoChonkOptions opts) : opts_(std::move(opts)) {}

    std::size_t vocab() const override {
        require(state_ != nullptr, "model not loaded");
        return static_cast<std::size_t>(state_->cfg.n_vocab);
    }

    int active_secondary() const override {
        return state_ ? state_->dev1 : -1;
    }

    void load(const rdna4::WeightIndex & index, const rdna4::ExecutionPlan &) override {
        require(!state_, "model already loaded");
        require(!index.files.empty(), "no GGUF shards provided");
        rdna4::LoadPhases phases("nemochonk");

        auto st = std::make_shared<ModelState>();
        st->opts = opts_;
        if (const char* exact = std::getenv("MOFU_NEMO_EXACT")) {
            const std::string_view value = exact;
            require(value == "0" || value == "1", "MOFU_NEMO_EXACT expects 0 or 1");
            st->exact = value == "1";
        }
        if (!st->exact) {
            if (const char* mode = std::getenv("MOFU_NEMO_ZERO_PRUNE")) {
                const std::string_view value = mode;
                if (value == "w1") st->zero_prune = ExpertSlotKind::PrunedW1;
                else if (value == "w1w2") st->zero_prune = ExpertSlotKind::PrunedW1W2;
                else require(value == "0", "MOFU_NEMO_ZERO_PRUNE expects 0, w1 or w1w2");
            }
            if (st->zero_prune != ExpertSlotKind::Dense) {
                if (const char* min = std::getenv("MOFU_NEMO_ZERO_MIN")) {
                    const auto* end = min + std::strlen(min);
                    const auto parsed = std::from_chars(min, end, st->zero_min);
                    require(parsed.ec == std::errc{} && parsed.ptr == end &&
                            st->zero_min >= 1 && st->zero_min <= kZeroHidden,
                            "MOFU_NEMO_ZERO_MIN expects 1..4096");
                }
            }
        }
        if (const char* dense = std::getenv("MOFU_NEMO_DENSE")) {
            const std::string_view value = dense;
            require(value == "bf16" || value == "q8", "MOFU_NEMO_DENSE expects bf16 or q8");
            st->dense_kind = value == "bf16" ? DenseKind::BF16 : DenseKind::Q8;
            st->dense_blocks = false;
        }
        (void)configured_pin_limit();
        if (const char* bucket = std::getenv("MOFU_NEMO_BUCKET")) {
            const std::string_view value = bucket;
            if (value == "legacy") st->bucket = BucketMode::Legacy;
            else if (value == "scalar_ordered") st->bucket = BucketMode::ScalarOrdered;
            else if (value == "bf16") st->bucket = BucketMode::Bf16;
            else if (value == "fp16") st->bucket = BucketMode::Fp16;
            else require(false, "MOFU_NEMO_BUCKET expects legacy, scalar_ordered, bf16 or fp16");
        }
        if (const char* transfer = std::getenv("MOFU_NEMO_TRANSFER")) {
            const std::string_view value = transfer;
            require(value == "legacy" || value == "stage2", "MOFU_NEMO_TRANSFER expects legacy or stage2");
            st->stage2 = value == "stage2";
        }
        st->kv_q8 = !st->exact && rdna4::kvq8::enabled("MOFU_NEMO_KV_Q8");
        // The schedule MOFU_NEMO_MOE_TRANSFER names, checked before anything is read: an 8-bit one under --reproducible fails.
        const auto* autotune = opts_.inference.autotune.get();
        const char* transfer_env = std::getenv("MOFU_NEMO_MOE_TRANSFER");
        const bool tune_moves = autotune || (transfer_env && *transfer_env);
        const std::string transfer_id = tune_moves ? transfer_override(transfer_env) : std::string{};
        if (tune_moves) reject_low_bit_transfer(transfer_id, autotune && autotune->reproducible);
        if (st->exact) {
            st->dense_kind = DenseKind::BF16;
            st->dense_blocks = false;
            st->bucket = BucketMode::Legacy;
            st->stage2 = false;
        }
        // Frozen placement needs a fixed sum order even with legacy scalar arithmetic.
        if (st->bucket == BucketMode::Legacy && opts_.inference.placement == rdna4::Placement::Frozen)
            st->bucket = BucketMode::ScalarOrdered;
        st->dev0 = opts_.gpu_primary >= 0 ? opts_.gpu_primary : opts_.inference.primary;
        st->dev1 = (opts_.gpu_secondary >= 0 && opts_.gpu_secondary != st->dev0) ? opts_.gpu_secondary : -1;

        // Read metadata from shard 0 using g4::GGUFFile
        g4::GGUFFile meta;
        std::string err;
        require(meta.open(index.files.front().string(), err), err);
        require(meta.get_str("general.architecture") == "nemochonk", "GGUF architecture is not nemochonk");

        auto & cfg = st->cfg;
        cfg = NemoConfig::default_nano_95b();
        cfg.n_layers = static_cast<int32_t>(meta.get_u32("nemochonk.block_count", 40));
        cfg.n_embd = static_cast<int32_t>(meta.get_u32("nemochonk.embedding_length", 3072));
        cfg.n_vocab = static_cast<int32_t>(meta.get_u32("nemochonk.vocab_size", 262144));
        cfg.n_head = static_cast<int32_t>(meta.get_u32("nemochonk.attention.head_count", 16));
        cfg.head_dim = static_cast<int32_t>(meta.get_u32("nemochonk.attention.key_length", 256));
        cfg.indexer_n_head = static_cast<int32_t>(meta.get_u32("nemochonk.attention.indexer.head_count", 4));
        cfg.indexer_head_dim = static_cast<int32_t>(meta.get_u32("nemochonk.attention.indexer.key_length", 128));
        cfg.indexer_top_k = static_cast<int32_t>(meta.get_u32("nemochonk.attention.indexer.top_k", 2048));
        cfg.n_expert = static_cast<int32_t>(meta.get_u32("nemochonk.expert_count", 512));
        cfg.n_expert_used = static_cast<int32_t>(meta.get_u32("nemochonk.expert_used_count", 10));
        cfg.moe_latent_size = static_cast<int32_t>(meta.get_u32("nemochonk.moe_latent_size", 768));
        cfg.expert_weights_scale = meta.get_f32("nemochonk.expert_weights_scale", 3.16f);
        cfg.rms_eps = meta.get_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.ln_eps = meta.get_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
        cfg.ssm_decay_min = meta.get_f32("nemochonk.ssm.decay_min", 0.0f);
        cfg.router_bias_on_logits = (meta.get_str("nemochonk.router_bias_space", "score") == "logit");

        require(cfg.n_expert == 512 && cfg.n_expert_used == kDecodeExpertRoutes && cfg.moe_latent_size == 768 &&
                cfg.n_layers == 40 && cfg.n_embd == 3072 && cfg.n_head == 16 && cfg.head_dim == 256 &&
                cfg.indexer_n_head == 4 && cfg.indexer_head_dim == 128 && cfg.n_vocab > 0,
                "unsupported Nano dimensions");
        // Memory-map all shards (zero copy!) and build tensor lookup map from rdna4::WeightIndex
        st->shards.resize(index.files.size());
        for (size_t i = 0; i < index.files.size(); ++i) st->shards[i].open(index.files[i]);
        phases.mark("map");

        std::unordered_map<std::string, const rdna4::Tensor *> tmap;
        tmap.reserve(index.tensors.size());
        for (const auto& t : index.tensors)
            require(tmap.emplace(t.name, &t).second, "duplicate tensor: " + t.name);

        auto must_find = [&](const std::string & name) -> const rdna4::Tensor & {
            auto it = tmap.find(name);
            require(it != tmap.end(), "missing tensor: " + name);
            return *it->second;
        };
        auto host_ptr = [&](const rdna4::Tensor & t) -> const uint8_t * {
            require(t.shard < st->shards.size(), "bad shard index");
            const auto& shard = st->shards[t.shard];
            require(t.offset <= shard.size && t.bytes <= shard.size - t.offset, "tensor outside shard: " + t.name);
            return shard.base + t.offset;
        };

        // Keep token_embd on CPU mmap (saves 1.50 GiB VRAM!)
        // Rows are read straight from the mapping (staged embeddings, the DFlash-2 anchor and mask rows): [n_embd, n_vocab],
        // every byte inside its shard.
        const auto & t_embd = must_find("token_embd.weight");
        const auto matrix = [](const rdna4::Tensor& t, int N, int K) { // The bytes of a row, 0 for another shape or an unknown format.
            const auto& d = t.dimensions;
            const size_t row = rdna4::kernels::row_size(t.type, K);
            const bool shaped = d.size() >= 2 && d[0] == Bytes(K) && d[1] == Bytes(N) && std::all_of(d.begin() + 2, d.end(), [](auto n) { return n == 1; });
            return shaped && t.bytes == row * size_t(N) ? row : size_t(0);
        };
        st->embd_type = t_embd.type;
        st->embd_row = matrix(t_embd, cfg.n_vocab, cfg.n_embd);
        require(st->embd_row != 0, "bad shape or format: token_embd.weight");
        st->host_tok_embd = host_ptr(t_embd);

        std::vector<PlanEntry> plan;
        const int D = cfg.n_embd;
        auto add = [&](const std::string& name, PlanEntry::Target target, int N = 0, int K = 0) {
            const auto& tensor = must_find(name);
            const auto* src = host_ptr(tensor);
            size_t count = 1;
            for (const auto d : tensor.dimensions) count *= size_t(d);
            if (N || K) require(matrix(tensor, N, K) != 0, "bad shape or format: " + name);
            else require(count && rdna4::kernels::row_size(tensor.type, int64_t(count)) == tensor.bytes, "bad size or format: " + name);
            plan.push_back({name, src, tensor.bytes, target, N, K, tensor.type, count});
        };
        st->layers.resize(cfg.n_layers);
        add("output_norm.weight", &st->output_norm);
        add("hc_head_read.weight", &st->hc_head_read);
        add("output.weight", &st->output_w, cfg.n_vocab, D);

        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            auto & lw = st->layers[il];
            const std::string p = "blk." + std::to_string(il) + ".";
            add(p + "attn_norm.weight", &lw.attn_norm);
            add(p + "hc_attn_read.weight", &lw.hc_attn_read);
            add(p + "hc_attn_mix.weight", &lw.hc_attn_mix);
            add(p + "hc_attn_write.weight", &lw.hc_attn_write);
            add(p + "attn_q.weight", &lw.wq, cfg.is_recr(il) ? 3072 : 4096, D);
            add(p + "attn_k.weight", &lw.wk, cfg.is_recr(il) ? 9216 : 256, D);
            add(p + "attn_v.weight", &lw.wv, cfg.is_recr(il) ? 4608 : 256, D);
            add(p + "attn_output.weight", &lw.wo, D, cfg.is_recr(il) ? 1536 : 4096);
            if (cfg.is_recr(il)) {
                add(p + "attn_gate.weight", &lw.wg, 1536, D);
                add(p + "ssm_alpha.weight", &lw.ssm_alpha, cfg.ssm_n_group, D);
                add(p + "ssm_beta.weight", &lw.ssm_beta, cfg.ssm_householder * cfg.ssm_n_group, D);
                add(p + "ssm_conv1d.weight", &lw.ssm_conv1d);
                add(p + "ssm_a.weight", &lw.ssm_a);
                add(p + "ssm_dt.bias", &lw.ssm_dt_b);
                add(p + "ssm_norm.weight", &lw.ssm_norm);
            } else {
                add(p + "indexer.q_norm.weight", &lw.idx_q_norm);
                add(p + "indexer.q_norm.bias", &lw.idx_q_norm_b);
                add(p + "indexer.k_norm.weight", &lw.idx_k_norm);
                add(p + "indexer.k_norm.bias", &lw.idx_k_norm_b);
                add(p + "indexer.attn_q_b.weight", &lw.idx_attn_q_b, cfg.indexer_n_head * cfg.indexer_head_dim, D);
                add(p + "indexer.attn_k.weight", &lw.idx_attn_k, cfg.indexer_head_dim, D);
                add(p + "indexer.proj.weight", &lw.idx_proj);
            }
            if (cfg.has_ffn(il)) {
                add(p + "ffn_norm.weight", &lw.ffn_norm);
                add(p + "hc_ffn_read.weight", &lw.hc_ffn_read);
                add(p + "hc_ffn_mix.weight", &lw.hc_ffn_mix);
                add(p + "hc_ffn_write.weight", &lw.hc_ffn_write);
                if (cfg.is_dense_ffn(il)) {
                    add(p + "ffn_up.weight", &lw.ffn_up, 12288, D);
                    add(p + "ffn_down.weight", &lw.ffn_down, D, 12288);
                } else {
                    add(p + "hc_moe_read.weight", &lw.hc_moe_read);
                    add(p + "ffn_pre_exp_norm.weight", &lw.ffn_pre_exp_norm);
                    add(p + "ffn_gate_inp.weight", &lw.ffn_gate_inp);
                    add(p + "exp_probs_b.bias", &lw.ffn_exp_probs_b);
                    add(p + "ffn_latent_down.weight", &lw.ffn_latent_down, 768, D);
                    add(p + "ffn_latent_up.weight", &lw.ffn_latent_up, D, 768);
                    add(p + "ffn_routed_norm.weight", &lw.ffn_routed_norm);
                    add(p + "ffn_up_shexp.weight", &lw.ffn_up_shexp, 4096, D);
                    add(p + "ffn_down_shexp.weight", &lw.ffn_down_shexp, D, 4096);
                    const auto &up = must_find(p + "ffn_up_exps.weight"), &down = must_find(p + "ffn_down_exps.weight");
                    const auto L = cfg.moe_latent_size, F = cfg.n_ff_exp[il], E = cfg.n_expert;
                    lw.up_each = size_t(F) * rdna4::kernels::row_size(up.type, L);
                    lw.down_each = size_t(L) * rdna4::kernels::row_size(down.type, F);
                    require(lw.up_each && up.bytes == lw.up_each * size_t(E) && qx::expert_format(up.type, lw.block.up), "bad size or format: " + up.name);
                    require(lw.down_each && down.bytes == lw.down_each * size_t(E) && qx::expert_format(down.type, lw.block.down),
                            "bad size or format: " + down.name);
                    lw.raw_up = host_ptr(up);
                    lw.raw_down = host_ptr(down);
                    lw.host_up_exps = reinterpret_cast<const block_mxfp4*>(lw.raw_up);
                    lw.host_down_exps = reinterpret_cast<const block_mxfp4*>(lw.raw_down);
                    lw.block.up_bytes = lw.up_each;
                    lw.block.down_at = lw.pinned_down_at = align256(lw.up_each);
                    lw.block.down_bytes = lw.down_each;
                    st->pair_bytes = std::max(st->pair_bytes, lw.block.bytes());
                    st->block_experts |= up.type != 39 || down.type != 39;
                }
            }
        }


        if (st->block_experts) {
            require(!st->exact, "MOFU_NEMO_EXACT needs MXFP4 experts");
            st->zero_prune = ExpertSlotKind::Dense;
            if (st->bucket == BucketMode::Legacy) st->bucket = BucketMode::Bf16; // Its reduction in the order of the routes.
            if (st->dev1 >= 0) std::fprintf(stderr, "[mofu] nemochonk-95b: these experts run on one GPU, the second one stays idle\n");
            st->dev1 = -1;
        }

        const size_t mtp_first = plan.size();
        std::vector<float> draft_bias;
        // Drafts: MOFU_NEMO_DRAFT and MOFU_NEMO_DFLASH2 each name a native MTP GGUF or a DFlash-2 folder (one of each at most).
        df2::NemoDraftSpec drafts;
        for (const char* name : {"MOFU_NEMO_DRAFT", "MOFU_NEMO_DFLASH2"}) {
            const char* value = std::getenv(name);
            if (!value || !*value) continue;
            try {
                drafts.add(std::filesystem::path(value));
            } catch (const std::exception& e) {
                throw std::invalid_argument(std::string(name) + ": " + e.what());
            }
        }
        if (drafts.dflash) {
            require(!st->exact && st->dev1 < 0, "NemoChonk DFlash-2 currently requires single-GPU non-exact mode");
            auto& d = st->df2;
            d.config = df2::DflashConfig::load(drafts.dflash->config);
            d.options = df2::DflashOptions::from_env();
            require(d.options.block <= d.config.block_size, "MOFU_NEMO_DF2_BLOCK exceeds the drafter's block_size " +
                                                                std::to_string(d.config.block_size));
            require(cfg.n_embd == df2::kHidden && cfg.n_layers == d.config.num_target_layers &&
                        cfg.n_vocab == d.config.vocab_size && d.config.mask_token_id < cfg.n_vocab,
                    "NemoChonk DFlash-2 drafter does not match the target");
            const uint32_t batch = std::max(1u, std::min(opts_.max_batch, opts_.inference.context));
            d.layout = df2::dflash_layout(d.options.quant, d.options.head, d.options.block,
                                          d.options.full_cap(opts_.inference.context), batch, size_t(cfg.n_vocab));
        }
        if (const std::string mtp_path = drafts.mtp ? drafts.mtp->weights.string() : std::string(); !mtp_path.empty()) {
            const char* draft_env = mtp_path.c_str();
            g4::GGUFFile df;
            std::string derr;
            require(df.open(draft_env, derr), "NemoChonk MTP open: " + derr);
            require(df.get_str("general.architecture") == "nemochonk", "NemoChonk MTP expects nemochonk architecture");
            require(static_cast<int32_t>(df.get_u32("nemochonk.embedding_length", 0)) == D,
                    "NemoChonk MTP hidden dim mismatch");
            require(static_cast<int32_t>(df.get_u32("nemochonk.vocab_size", 0)) == cfg.n_vocab,
                    "NemoChonk MTP vocab mismatch");
            auto& mtp = st->mtp;
            mtp.shard.open(draft_env);
            auto find_mtp = [&](const char* name) -> const g4::GGUFTensorInfo& {
                const auto* tensor = df.find_tensor(name);
                require(tensor != nullptr, std::string("NemoChonk MTP missing tensor ") + name);
                return *tensor;
            };
            auto mtp_source = [&](const g4::GGUFTensorInfo& tensor, size_t bytes) {
                require(tensor.abs_offset <= mtp.shard.size && bytes <= mtp.shard.size - tensor.abs_offset,
                        "MTP tensor outside shard: " + tensor.name);
                return mtp.shard.base + tensor.abs_offset;
            };
            auto add_mtp = [&](const char* name, PlanEntry::Target target, int N = 0, int K = 0) {
                const auto& tensor = find_mtp(name);
                size_t count = 1;
                for (uint32_t d = 0; d < tensor.n_dims; ++d) count *= size_t(tensor.ne[d]);
                const auto type = uint32_t(tensor.type);
                if (K)
                    require(tensor.n_dims >= 2 && tensor.ne[0] == K && tensor.ne[1] == N && count == size_t(N) * K,
                            "bad MTP 2D shape: " + tensor.name);
                require(count && size_t(K ? N : 1) * rdna4::kernels::row_size(type, K ? K : int64_t(count)) == tensor.nbytes,
                        "bad MTP size or format: " + tensor.name);
                plan.push_back({name, mtp_source(tensor, tensor.nbytes), tensor.nbytes, target, N, K, type, count});
            };
            const int L = cfg.moe_latent_size, F = cfg.n_ff_exp[3];
            add_mtp("blk.40.nextn.enorm.weight", &mtp.enorm);
            add_mtp("blk.40.nextn.hnorm.weight", &mtp.hnorm);
            add_mtp("blk.40.nextn.shared_head_norm.weight", &mtp.shared_head_norm);
            add_mtp("blk.40.nextn.eh_proj.weight", &mtp.eh_proj, D, 2 * D);
            add_mtp("blk.40.attn_norm.weight", &mtp.attn_norm);
            add_mtp("blk.40.ffn_norm.weight", &mtp.ffn_norm);
            add_mtp("blk.40.attn_q.weight", &mtp.wq, cfg.n_head * cfg.head_dim, D);
            add_mtp("blk.40.attn_k.weight", &mtp.wk, cfg.head_dim, D);
            add_mtp("blk.40.attn_v.weight", &mtp.wv, cfg.head_dim, D);
            add_mtp("blk.40.attn_output.weight", &mtp.wo, D, cfg.n_head * cfg.head_dim);
            add_mtp("blk.40.indexer.q_norm.weight", &mtp.idx_q_norm);
            add_mtp("blk.40.indexer.q_norm.bias", &mtp.idx_q_norm_b);
            add_mtp("blk.40.indexer.k_norm.weight", &mtp.idx_k_norm);
            add_mtp("blk.40.indexer.k_norm.bias", &mtp.idx_k_norm_b);
            add_mtp("blk.40.indexer.attn_q_b.weight", &mtp.idx_attn_q_b, cfg.indexer_n_head * cfg.indexer_head_dim, D);
            add_mtp("blk.40.indexer.attn_k.weight", &mtp.idx_attn_k, cfg.indexer_head_dim, D);
            add_mtp("blk.40.indexer.proj.weight", &mtp.idx_proj);
            add_mtp("blk.40.ffn_pre_exp_norm.weight", &mtp.ffn_pre_exp_norm);
            add_mtp("blk.40.ffn_gate_inp.weight", &mtp.ffn_gate_inp);
            add_mtp("blk.40.exp_probs_b.bias", &mtp.ffn_exp_probs_b);
            require(plan.back().type == 0 && plan.back().count == size_t(cfg.n_expert), "bad MTP router bias");
            draft_bias.resize(cfg.n_expert);
            std::memcpy(draft_bias.data(), plan.back().src, plan.back().bytes);
            mtp.residency.resize(cfg.n_expert);
            mtp.route_hits.resize(cfg.n_expert);
            add_mtp("blk.40.ffn_routed_norm.weight", &mtp.ffn_routed_norm);
            add_mtp("blk.40.ffn_latent_down.weight", &mtp.ffn_latent_down, L, D);
            add_mtp("blk.40.ffn_latent_up.weight", &mtp.ffn_latent_up, D, L);
            add_mtp("blk.40.ffn_up_shexp.weight", &mtp.ffn_up_shexp, F, D);
            add_mtp("blk.40.ffn_down_shexp.weight", &mtp.ffn_down_shexp, D, F);
            for (const char* name : {"blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight"})
                require(uint32_t(find_mtp(name).type) == 39, std::string("the MTP draft needs MXFP4 experts: ") + name);
            mtp.host_up_exps = reinterpret_cast<const block_mxfp4*>(mtp_source(
                find_mtp("blk.40.ffn_up_exps.weight"), size_t(cfg.n_expert) * cfg.expert_up_bytes(3)));
            mtp.host_down_exps = reinterpret_cast<const block_mxfp4*>(mtp_source(
                find_mtp("blk.40.ffn_down_exps.weight"), size_t(cfg.n_expert) * cfg.expert_down_bytes(3)));
            mtp.loaded = true;
        }
        size_t dense_bytes = layout_dense(plan, st->dense_kind, st->dense_blocks);
        // Pre-allocation VRAM budget check (never silently spill to WDDM shared memory!)
        const Bytes recurrent_b = Bytes(cfg.n_recr_layers()) *
            (3 * cfg.ssm_channels() + cfg.ssm_n_group * cfg.ssm_v_dim() * cfg.ssm_d_state) * sizeof(float);
        const Bytes kv_layer_b = 2 * Bytes(rdna4::kvq8::cache_bytes(st->kv_q8, opts_.inference.context, cfg.head_dim)) +
            Bytes(opts_.inference.context) * cfg.indexer_head_dim * sizeof(uint16_t);
        const Bytes state_kv_b = recurrent_b + cfg.n_attn_layers() * kv_layer_b;
        const Bytes mtp_batch = std::max(1u, std::min(opts_.max_batch, opts_.inference.context));
        const Bytes mtp_reserve = (st->mtp.loaded ? Bytes(mtp_session_bytes(kv_layer_b, mtp_batch, size_t(D))) : 0) +
                                  (drafts.dflash ? Bytes(st->df2.layout.total) : 0); // DFlash-2 weights, caches and scratch
        const Bytes ordered_scratch = st->bucket == BucketMode::Legacy || opts_.max_batch < 2 ? 0 :
            (st->block_experts ? Bytes(opts_.max_batch) * cfg.n_expert_used : std::min<Bytes>(1024, Bytes(opts_.max_batch) * cfg.n_expert_used)) * cfg.moe_latent_size * sizeof(float) +
            (Bytes(opts_.max_batch) * (1 + cfg.n_expert_used) + 1 +
             (opts_.max_batch >= 64 ? 4 * (Bytes(opts_.max_batch) + 1 + 1024) : 0)) * sizeof(int32_t);
        // Snapshots, extra head rows and MQA partials of the widest verification (the defaults reserve what they always did).
        st->verify_cap = verify_capacity(verify_capacity_request(), st->mtp.loaded, bool(drafts.dflash), st->df2.options.block,
                                         st->exact, opts_.max_batch, opts_.inference.context, st->dev1 >= 0);
        const Bytes verify_scratch = verify_reserve_bytes(
            st->verify_cap, st->exact, opts_.max_batch, recurrent_b, size_t(cfg.n_vocab), size_t(kArgmaxScratchPerRow),
            size_t(kMqaMaxSplits) * cfg.n_head * (cfg.head_dim + 2) * sizeof(float));
        const Bytes topk_scratch = opts_.inference.context > static_cast<uint32_t>(topk::kMultiMinKv) ? topk::kScratchBytes : 0;
        const Bytes scratch_b = ordered_scratch + verify_scratch + topk_scratch + (opts_.max_batch >= 64 ? 320 : 192) * MiB + Bytes(opts_.max_batch) * (340u * 1024u)
                              + Bytes(std::min<uint32_t>(opts_.max_batch, 256u)) * opts_.inference.context * sizeof(float);
        std::fprintf(stderr, "[mofu] nemochonk-95b: MQA KV cache %s, %.2f GiB with FP16 indexer keys at context %u\n",
                     st->kv_q8 ? "Q8_0" : "FP16",
                     double(Bytes(cfg.n_attn_layers() + (st->mtp.loaded ? 1 : 0)) * kv_layer_b) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<unsigned>(opts_.inference.context));
        const Bytes avail0 = available_vram_for_device(st->dev0, opts_.vram_reserve_primary);
        auto check_dense_budget = [&](size_t bytes) {
            const Bytes required = bytes + state_kv_b + scratch_b + mtp_reserve;
            if (avail0 == 0 || required <= avail0) return;
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "GPU %d needs %.2f GiB for dense+KV+scratch, available %.2f GiB",
                          st->dev0, double(required) / (1024.0 * 1024.0 * 1024.0),
                          double(avail0) / (1024.0 * 1024.0 * 1024.0));
            require(false, msg);
        };

        check_dense_budget(dense_bytes);
        if (!upload_dense(*st, plan, dense_bytes, avail0)) {
            st->dense_arena.release();
            st->dense_kind = DenseKind::BF16;
            st->dense_blocks = false;
            dense_bytes = layout_dense(plan, st->dense_kind, false);
            check_dense_budget(dense_bytes);
            require(upload_dense(*st, plan, dense_bytes, avail0), "BF16 dense fallback failed");
        }
        if (st->mtp.loaded) {
            st->mtp.vram_bytes = dense_bytes - plan[mtp_first].data;
            std::fprintf(stderr, "[mofu] nemochonk-95b MTP: loaded blk.40 (%.1f MiB %s dense GPU0 + %d MXFP4 CPU mmap)\n",
                         double(st->mtp.vram_bytes) / double(MiB), st->dense_kind == DenseKind::Q8 ? "Q8" : "BF16",
                         cfg.n_expert);
        }
        if (drafts.dflash) {
            // Quantized on the host from the mapped BF16 file (and the target's output.weight for a Q4_0 head copy), then uploaded.
            auto& d = st->df2;
            const auto t0 = std::chrono::steady_clock::now();
            const df2::DflashWeights weights(drafts.dflash->weights);
            const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
            const auto output = std::ranges::find(plan, "output.weight", &PlanEntry::name);
            const bool plain = output->type == 30;
            const auto decoded = plain || d.options.head != df2::DraftHead::Q4_0 ? std::vector<uint8_t>{} : output->converted_bf16();
            std::vector<uint16_t> mask(static_cast<size_t>(D));
            st->embedding16(d.config.mask_token_id, mask.data());
            const auto bytes = df2::build_df2_weights(weights, d.config, d.layout, d.options.quant,
                                                      reinterpret_cast<const uint16_t*>(plain ? output->src : decoded.data()), mask.data(), threads);
            d.arena.alloc(st->dev0, bytes.size());
            hip_require(hipSetDevice(st->dev0), "set dev0 DFlash-2");
            hip_require(hipMemcpy(d.arena.ptr, bytes.data(), bytes.size(), hipMemcpyHostToDevice), "upload DFlash-2 weights");
            const size_t V = size_t(cfg.n_vocab);
            constexpr unsigned kMapFlags = hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable;
            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&d.codes), 2 * V * df2::kSelRank, kMapFlags), "DFlash-2 codebooks");
            hip_require(nemo_host_malloc(reinterpret_cast<void**>(&d.scales), 2 * V * (df2::kSelRank / 32) * sizeof(uint16_t), kMapFlags),
                        "DFlash-2 codebook scales");
            df2::build_df2_codebooks(weights, d.codes, d.scales, d.codes + V * df2::kSelRank, d.scales + V * (df2::kSelRank / 32), V,
                                     threads);
            void* codes = nullptr;
            void* scales = nullptr;
            hip_require(hipHostGetDevicePointer(&codes, d.codes, 0), "map DFlash-2 codebooks");
            hip_require(hipHostGetDevicePointer(&scales, d.scales, 0), "map DFlash-2 codebook scales");
            const auto* q = static_cast<const int8_t*>(codes);
            const auto* sc = static_cast<const uint16_t*>(scales);
            d.codebooks = {q, q + V * df2::kSelRank, sc, sc + V * (df2::kSelRank / 32)};
            d.loaded = true;
            std::fprintf(stderr, "[mofu] nemochonk-95b DFlash-2: %s block=%d %s head=%s selector=%d weights %.1f MiB + %.1f MiB "
                                 "caches/scratch, codebooks %.1f MiB pinned, %.2f s\n",
                         drafts.dflash->path.string().c_str(), d.options.block,
                         d.options.quant == df2::DraftQuant::Q4_0 ? "q4_0" : "q8_0",
                         d.options.head == df2::DraftHead::Shared ? "shared" : "q4_0", int(d.options.selector),
                         double(d.layout.weight_bytes) / double(MiB), double(d.layout.total - d.layout.weight_bytes) / double(MiB),
                         double(2 * V * (df2::kSelRank + df2::kSelRank / 16)) / double(MiB),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        // The dense weights are in VRAM now, their mapped pages can go. token_embd and the experts stay: the CPU reads them.
        {
            std::vector<HostRange> uploaded;
            uploaded.reserve(plan.size());
            for (const auto& entry : plan)
                uploaded.push_back({reinterpret_cast<uintptr_t>(entry.src), reinterpret_cast<uintptr_t>(entry.src) + entry.bytes});
            release_whole_pages(std::move(uploaded));
        }

        phases.mark("dense");
        // Fill spare VRAM on GPU 0 (and optional GPU 1) with hot MXFP4 experts (round-robin across 28 MoE layers)
        st->up_bytes = align256(cfg.expert_up_bytes(3));
        st->down_bytes = align256(cfg.expert_down_bytes(3));
        if (!st->block_experts) st->pair_bytes = st->up_bytes + st->down_bytes; // Else that of the largest record.
        st->exp_table.assign(static_cast<size_t>(cfg.n_layers) * cfg.n_expert, ExpertSlotLoc{-1, -1});

        st->frequency = std::make_unique<rdna4::runtime::FrequencyResidencyTracker>(cfg.n_layers, cfg.n_expert);
        std::ifstream profile(index.files.front().parent_path() / "expert-profile.bin", std::ios::binary);
        ExpertProfileRows profile_rows;
        if (profile && !read_expert_profile(profile, cfg.n_layers, cfg.n_expert, profile_rows))
            std::fprintf(stderr, "[mofu] invalid expert-profile.bin, using balanced placement\n");
        if (!profile_rows.empty()) {
            std::stringstream target_profile;
            for (const auto& [layer, expert] : profile_rows)
                if (layer < cfg.n_layers) target_profile << layer << ' ' << expert << '\n';
            (void)st->frequency->load(target_profile);
        }
        const auto draft_ranking = rank_draft_experts(profile_rows, draft_bias);
        const std::span<const int> draft_experts = draft_ranking.experts;
        auto ranking = st->frequency->ranking();
        size_t cursor = 0;
        int remaining = cfg.n_moe_layers() * cfg.n_expert;
        auto fill_cache = [&](int gidx, int dev, Bytes budget_bytes, int draft_limit) {
            const Bytes budget_slots = budget_bytes / st->pair_bytes;
            const int draft_slots = static_cast<int>(std::min<Bytes>(budget_slots, draft_limit));
            const int target_slots = static_cast<int>(std::min<Bytes>(budget_slots - draft_slots, remaining));
            const int max_slots = target_slots + draft_slots;
            if (max_slots <= 0) return;
            st->exp_cache_gpu[gidx].alloc(dev, static_cast<size_t>(max_slots) * st->pair_bytes);
            hip_require(hipSetDevice(dev), "set cache dev");
            uint8_t * dst_base = static_cast<uint8_t *>(st->exp_cache_gpu[gidx].ptr);
            const size_t n_blk = static_cast<size_t>(cfg.n_ff_exp[3]) * (cfg.moe_latent_size / QK_MXFP4);
            // Pinned double-buffered staging for fast parallel split-plane repack + DMA upload.
            constexpr int kBatch = 16;
            uint8_t * pin_buf = nullptr;
            hip_require(nemo_host_malloc(reinterpret_cast<void **>(&pin_buf),
                                      static_cast<size_t>(kBatch) * st->pair_bytes, hipHostMallocPortable),
                        "pin cache stage");
            struct PinGuard { uint8_t * p; ~PinGuard() { if (p) (void)nemo_host_free(p); } } pg{pin_buf};
            int32_t slot = 0;
            int32_t ids_batch[kBatch];
            while (slot < max_slots) {
                int count = 0;
                const bool draft = slot >= target_slots;
                if (draft) {
                    count = std::min(kBatch, max_slots - slot);
                    for (int k = 0; k < count; ++k) ids_batch[k] = draft_experts[slot - target_slots + k];
                } else {
                    while (count < kBatch && cursor < ranking.size() && slot + count < target_slots) {
                        int id = ranking[cursor++];
                        if (!cfg.is_moe(id / cfg.n_expert)) continue;
                        ids_batch[count++] = id;
                    }
                }
                require(count > 0, "incomplete expert placement ranking");
                st->pool->run([&](uint32_t tid) {
                    const uint32_t nt = st->pool->size();
                    for (int k = static_cast<int>(tid); k < count; k += static_cast<int>(nt)) {
                        const int id = ids_batch[k];
                        uint8_t * bp = pin_buf + static_cast<size_t>(k) * st->pair_bytes;
                        if (!draft) {
                            st->pack_slot(id, bp);
                            continue;
                        }
                        const size_t first = static_cast<size_t>(id % cfg.n_expert) * n_blk;
                        pack_mxfp4_split_plane(bp, st->mtp.host_up_exps + first, n_blk);
                        pack_mxfp4_split_plane(bp + st->up_bytes, st->mtp.host_down_exps + first, n_blk);
                    }
                });
                hip_require(hipMemcpy(dst_base + static_cast<size_t>(slot) * st->pair_bytes, pin_buf,
                                      static_cast<size_t>(count) * st->pair_bytes, hipMemcpyHostToDevice),
                            "upload hot exp batch");
                if (!draft)
                    for (int k = 0; k < count; ++k)
                        st->exp_table[ids_batch[k]] = ExpertSlotLoc{static_cast<int8_t>(gidx), slot + k};
                slot += count;
            }
            st->exp_slots[gidx] = max_slots;
            remaining -= target_slots;
            st->place_draft_slots(gidx, target_slots, draft_experts.first(draft_slots));
        };

        st->cpu_ops = &select_mxfp4_cpu_ops();
        int cpu_pin = 1;
        if (const char* v = std::getenv("MOFU_NEMO_CPU_PIN"); v && *v) cpu_pin = std::atoi(v);
        st->pool = std::make_unique<CpuExpertPool>(opts_.cpu_threads, opts_.cpu_set, cpu_pin);
        if (st->zero_prune != ExpertSlotKind::Dense) st->scan_zero_neurons();
        int dense_remaining = remaining;
        auto place_cache = [&](int gpu, int dev, Bytes budget, int draft_slots) {
            if (st->zero_prune == ExpertSlotKind::Dense)
                fill_cache(gpu, dev, budget, draft_slots);
            else
                st->fill_compact_cache(gpu, dev, static_cast<size_t>(budget), draft_slots, ranking, draft_experts, dense_remaining);
        };
        const Bytes free0 = avail0 > (dense_bytes + state_kv_b + scratch_b + mtp_reserve)
                          ? (avail0 - dense_bytes - state_kv_b - scratch_b - mtp_reserve) : 0;
        const Bytes cache0 = opts_.expert_cache_primary ? std::min(opts_.expert_cache_primary, free0) : free0;
        auto draft_limit = [&](int gpu, Bytes budget) {
            if (!st->mtp.loaded || st->exact || st->block_experts) return 0; // Slots of block experts hold no MXFP4 planes.
            const size_t slot_bytes = st->pair_bytes + (st->zero_prune != ExpertSlotKind::Dense ? sizeof(ExpertSlotDesc) : 0);
            const int capacity = static_cast<int>(std::min<Bytes>(budget / slot_bytes, Bytes(cfg.n_moe_layers() + 1) * cfg.n_expert));
            const char* name = "MOFU_NEMO_MTP_EXPERTS";
            const char* value = std::getenv(name);
            if (!value || !*value) {
                name = gpu == 1 ? "MOFU_NEMO_MTP_GPU1_EXPS" : "MOFU_NEMO_MTP_GPU0_EXPS";
                value = std::getenv(name);
            }
            if (!value || !*value || std::string_view(value) == "auto") return auto_draft_experts(capacity, gpu == 1);
            char* end = nullptr;
            const long parsed = std::strtol(value, &end, 10);
            require(end != value && *end == '\0' && parsed >= 0 && parsed <= cfg.n_expert,
                    std::string(name) + " expects auto or 0.." + std::to_string(cfg.n_expert));
            return static_cast<int>(parsed);
        };
        place_cache(0, st->dev0, cache0, st->dev1 < 0 ? draft_limit(0, cache0) : 0);

        Bytes cache1 = 0;
        if (st->dev1 >= 0) {
            const Bytes avail1 = available_vram_for_device(st->dev1, opts_.vram_reserve_secondary);
            const Bytes peer_ordered = st->bucket != BucketMode::Legacy && opts_.max_batch >= 64 ?
                Bytes(opts_.max_batch) * cfg.moe_latent_size * sizeof(float) +
                (Bytes(opts_.max_batch) * (1 + cfg.n_expert_used) + 1) * sizeof(int32_t) : 0;
            const Bytes peer_scratch = peer_ordered + std::max<Bytes>(128 * MiB, Bytes(opts_.max_batch) *
                (cfg.n_expert_used * ((4096 + cfg.moe_latent_size + 1) * sizeof(float) + sizeof(ExpertRoute))
                 + cfg.moe_latent_size * sizeof(float) + q8_32_bytes(1, cfg.moe_latent_size)));
            const Bytes free1 = avail1 > peer_scratch ? avail1 - peer_scratch : 0;
            cache1 = opts_.expert_cache_secondary ? std::min(opts_.expert_cache_secondary, free1) : free1;
            place_cache(1, st->dev1, cache1, draft_limit(1, cache1));
        }
        phases.mark("experts");
        // The experts whose mapped pages were read here: those now on a GPU, or all of them after a zero scan.
        std::vector<int> read;
        for (int id = 0; id < int(st->exp_table.size()); ++id)
            if (cfg.is_moe(id / cfg.n_expert) && (st->zero_prune != ExpertSlotKind::Dense || st->exp_table[id].gpu >= 0)) read.push_back(id);
        if (const auto budget = pinned_expert_budget(opts_.expert_pin, st->pair_bytes); budget && opts_.max_batch >= 64)
            st->pin_experts(pin_order(ranking, [&](int id) { return cfg.is_moe(id / cfg.n_expert) ? int(st->exp_table[id].gpu) : -2; }), budget,
                            std::move(read));
        else
            for (const int id : read) st->release_expert_pages(id);
        if (opts_.inference.placement != rdna4::Placement::Frozen && st->zero_prune == ExpertSlotKind::Dense &&
            st->exp_slots[0] + st->exp_slots[1] > 0)
            st->start_mover();
        if (!st->staging && !st->zero_scans.empty())
            std::vector<ExpertZeroScan>{}.swap(st->zero_scans);
        // The slots are known now: how prompts move the others, before any session captures a graph.
        if (tune_moves) tune_transfer(st, autotune, transfer_id, index);

        std::string pin_str;
        if (st->pool->pin_mode() > 0 && !st->pool->pinned_cpus().empty()) {
            pin_str = " pin=";
            const auto& cpus = st->pool->pinned_cpus();
            for (size_t i = 0; i < cpus.size(); ++i) {
                if (i) pin_str += ',';
                pin_str += std::to_string(cpus[i] & 0xFFFFu);
            }
        }
        const int draft0 = st->mtp.first.gpu == 0 ? st->mtp.slots : 0;
        const int draft1 = st->mtp.first.gpu == 1 ? st->mtp.slots : 0;
        std::fprintf(stderr,
                     "[mofu] nemochonk-95b: gpu0=%d dense=%.2f GiB target_hot_exps=%d draft_hot_exps=%d (%.2f GiB) "
                     "gpu1=%d target_hot_exps=%d draft_hot_exps=%d (%.2f GiB) cpu=%s/%ut%s\n",
                     st->dev0, double(dense_bytes) / (1024.0 * 1024.0 * 1024.0),
                     st->exp_slots[0] - draft0, draft0, double(st->exp_cache_gpu[0].bytes) / (1024.0 * 1024.0 * 1024.0),
                     st->dev1, st->exp_slots[1] - draft1, draft1, double(st->exp_cache_gpu[1].bytes) / (1024.0 * 1024.0 * 1024.0),
                     st->cpu_ops->name, st->pool->size(), pin_str.c_str());
        if (st->mtp.loaded) {
            const int from_profile = std::min(st->mtp.slots, draft_ranking.profiled);
            std::fprintf(stderr, "[mofu] nemochonk-95b: blk.40 draft_profile=%d draft_fallback=%d draft_cpu=%d profile_ranked=%d\n",
                         from_profile, st->mtp.slots - from_profile, cfg.n_expert - st->mtp.slots, draft_ranking.profiled);
        }

        std::fprintf(stderr, "[mofu] nemochonk expert-cache unused budget GPU0=%llu B GPU1=%llu B\n",
                     static_cast<unsigned long long>(cache0 - st->exp_cache_gpu[0].bytes),
                     static_cast<unsigned long long>(cache1 - st->exp_cache_gpu[1].bytes));
        phases.mark("init"); // Experts go on being pinned in the background.
        phases.print();

        state_ = std::move(st);
    }

    std::unique_ptr<rdna4::Session> create_session(uint32_t context) override {
        require(state_ != nullptr, "model not loaded");
        return std::make_unique<NemoSession>(state_, context);
    }

private:
    // --autotune, --reproducible or MOFU_NEMO_MOE_TRANSFER (transfer_tune.hpp): the schedule of prompt expert transfers, timed by
    // a fixed replay through a temporary session that exists only while something is measured.
    void tune_transfer(const std::shared_ptr<ModelState>& st, const rdna4::AutotuneConfig* config, const std::string& override_id,
                       const rdna4::WeightIndex& index) {
        using namespace rdna4;
        const AutotuneConfig only_override; // MOFU_NEMO_MOE_TRANSFER alone: no measurement, no cache.
        AutotuneSession tune(config ? *config : only_override);
        const auto& cfg = st->cfg;
        const uint32_t context = std::min(opts_.inference.context, std::max(8192u, opts_.max_batch));
        const int M = int(std::min<uint32_t>(256, std::min(opts_.max_batch, context)));
        const char* stream = std::getenv("MOFU_NEMO_PREFILL_STREAM");
        const auto set = [](const char* name) { const char* v = std::getenv(name); return v && *v; };
        TransferSetup setup;
        setup.block_experts = st->block_experts;
        setup.streaming = M >= 64 && !(stream && stream[0] == '0') && st->pair_bytes > 0;
        setup.dynamic = st->mover != nullptr;
        setup.exact = st->exact;
        setup.reproducible = tune.reproducible();
        setup.split_env = set("MOFU_NEMO_PREFILL_GPU_SHARE") || set("MOFU_NEMO_PREFILL_GPU_MIN");
        // The split a session takes from them changes what the replay streams: the key names it.
        const auto split = split_override(std::getenv("MOFU_NEMO_PREFILL_GPU_MIN"), std::getenv("MOFU_NEMO_PREFILL_GPU_SHARE"));
        setup.overridden = !override_id.empty();
        // A fixed replay: in each token 8 of 10 routes to experts resident on GPU 0 (the decode hit rate the mover keeps), 2 to the
        // first 24 cold experts of the layer, two chunks of the default staging ring.
        constexpr int kColdSet = 24, kColdEach = 2, kLayers = 4;
        std::vector<NemoSession::TransferTrace> all;
        setup.cold = false;
        for (int il = 0; il < cfg.n_layers; ++il) {
            if (!cfg.is_moe(il)) continue;
            std::vector<int> hot, cold;
            for (int e = 0; e < cfg.n_expert; ++e) {
                const int gpu = st->exp_table[size_t(il) * cfg.n_expert + e].gpu;
                if (gpu == 0) hot.push_back(e);
                else if (gpu < 0) {
                    setup.cold = true;
                    if (int(cold.size()) < kColdSet) cold.push_back(e);
                }
            }
            if (auto ids = transfer_routes(hot, cold, M, cfg.n_expert_used, kColdEach); !ids.empty()) all.push_back({il, std::move(ids)});
        }
        std::vector<const void*> spread;
        for (const auto& t : all) spread.push_back(&t);
        std::vector<NemoSession::TransferTrace> traces;
        for (const void* p : runtime::spread_layers(spread, kLayers)) traces.push_back(*static_cast<const NemoSession::TransferTrace*>(p));

        std::string sig;
        for (const auto& t : index.tensors)
            if (t.name.ends_with("_exps.weight")) {
                const std::string type(rdna4::kernels::row_format(t.type).name);
                if (sig.find(type) == std::string::npos) sig += (sig.empty() ? "" : "+") + type;
            }
        const auto candidates = transfer_candidates(setup);
        const KernelShapeKey key{std::string(setup.dynamic ? "nemochonk" : "nemochonk-frozen") + split_key(split), OpKind::MoeTransfer,
                                 sig.empty() ? "none" : sig, uint32_t(M),
                                 uint32_t(st->exp_slots[0]), uint32_t(st->exp_slots[1]), st->block_experts ? "f16" : "f32", "f32"};
        std::unique_ptr<NemoSession> session;
        // From the first measurement to the end of the selection: the same pinned experts for every schedule and every round,
        // and no copy of the background threads in flight while one is timed. A cached or single choice pauses nothing.
        std::optional<PinnedExperts::PauseGuard> pause;
        enum class Room { kNone, kReady, kFailed } room = Room::kNone;
        const auto prepare = [&] {
            if (room != Room::kNone) return room == Room::kReady;
            try {
                if (traces.empty()) throw std::runtime_error("no layer has the resident and cold experts of the replay");
                pause.emplace(st->pinned.get(), true);
                session = std::make_unique<NemoSession>(st, context);
                const double record = double(st->pair_bytes) / double(MiB); // The largest record of a block file.
                std::fprintf(stderr, "[autotune] nemochonk moe_transfer replay: %d tokens x %zu layers, %d%% of routes on GPU 0, "
                                     "%d cold experts a layer (%.1f MiB a layer)\n",
                             M, traces.size(), 100 * (cfg.n_expert_used - kColdEach) / cfg.n_expert_used, kColdSet, kColdSet * record);
                room = Room::kReady;
            } catch (const std::exception& e) {
                session.reset();
                pause.reset();
                (void)hipGetLastError(); // A failed allocation is not an error of the next launch.
                std::fprintf(stderr, "[autotune] nemochonk: cannot replay the expert transfers (%s); default kept\n", e.what());
                room = Room::kFailed;
            }
            return room == Room::kReady;
        };
        const auto measure = [&](const KernelCandidate& c, unsigned warmup, unsigned timed) {
            if (!prepare()) return std::vector<double>{}; // Not measured: the default stays.
            return session->replay_transfer(*transfer_plan(c.id), traces, M, warmup, timed);
        };
        const auto d = tune.select(key, candidates, measure, override_id);
        session.reset(); // Its memory is back before the first real session.
        pause.reset();
        if (d.ok()) st->transfer = *transfer_plan(d.selected_id);
        if (!tune.measuring() && !override_id.empty())
            std::fprintf(stderr, "%s\n", describe_decision(key, d).c_str());
        tune.save();
    }

    rdna4::NemoChonkOptions opts_;
    std::shared_ptr<ModelState> state_;
};

} // namespace
} // namespace nc

namespace rdna4 {
std::unique_ptr<ModelBackend> nemochonk_backend(NemoChonkOptions options) {
    return std::make_unique<nc::NemoBackend>(std::move(options));
}
} // namespace rdna4
