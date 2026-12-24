#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define DSV41_CPU_PAUSE() _mm_pause()
#else
#define DSV41_CPU_PAUSE() std::this_thread::yield()
#endif

namespace dsv41 {

#ifdef _WIN32
namespace detail {
struct WinCpuTopology {
    std::vector<unsigned> order;
    size_t l3_domains = 1;
};

// Order logical CPUs in group 0 physical-core-first (one thread per core, then SMT siblings).
// When multiple L3 cache domains (CCDs) are present, interleave physical cores across L3 domains
// so partial thread counts saturate every CCD's memory link and hard-pinning wakes parked CCDs.
inline WinCpuTopology win32_physical_first_cpus() {
    WinCpuTopology topo;
    std::vector<KAFFINITY> l3_masks;
    {
        DWORD clen = 0;
        GetLogicalProcessorInformationEx(RelationCache, nullptr, &clen);
        if (clen > 0 && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
            std::vector<uint8_t> cbuf(clen);
            if (GetLogicalProcessorInformationEx(
                    RelationCache,
                    reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(cbuf.data()),
                    &clen)) {
                size_t off = 0;
                while (off < clen) {
                    const auto* info =
                        reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(cbuf.data() + off);
                    if (info->Relationship == RelationCache && info->Cache.Level == 3 &&
                        info->Cache.GroupMask.Group == 0 && info->Cache.GroupMask.Mask != 0) {
                        l3_masks.push_back(info->Cache.GroupMask.Mask);
                    }
                    if (info->Size == 0) break;
                    off += info->Size;
                }
            }
        }
    }
    if (l3_masks.empty()) l3_masks.push_back(~KAFFINITY{0});
    topo.l3_domains = l3_masks.size();

    std::vector<std::vector<unsigned>> dom_primary(l3_masks.size());
    std::vector<std::vector<unsigned>> dom_siblings(l3_masks.size());
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0 || GetLastError() != ERROR_INSUFFICIENT_BUFFER) return topo;
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
            &len)) {
        return topo;
    }
    auto domain_of = [&](unsigned bit) -> size_t {
        const KAFFINITY bm = KAFFINITY{1} << bit;
        for (size_t d = 0; d < l3_masks.size(); ++d) {
            if (l3_masks[d] & bm) return d;
        }
        return 0;
    };
    size_t off = 0;
    while (off < len) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount == 1 &&
            info->Processor.GroupMask[0].Group == 0) {
            KAFFINITY mask = info->Processor.GroupMask[0].Mask;
            bool first = true;
            for (unsigned bit = 0; bit < sizeof(KAFFINITY) * 8 && mask != 0; ++bit) {
                if (mask & (KAFFINITY{1} << bit)) {
                    const size_t d = domain_of(bit);
                    (first ? dom_primary[d] : dom_siblings[d]).push_back(bit);
                    first = false;
                    mask &= ~(KAFFINITY{1} << bit);
                }
            }
        }
        if (info->Size == 0) break;
        off += info->Size;
    }
    auto interleave = [](const std::vector<std::vector<unsigned>>& buckets) {
        std::vector<unsigned> out;
        size_t max_n = 0;
        for (const auto& b : buckets) {
            if (b.size() > max_n) max_n = b.size();
        }
        for (size_t i = 0; i < max_n; ++i) {
            for (const auto& b : buckets) {
                if (i < b.size()) out.push_back(b[i]);
            }
        }
        return out;
    };
    std::vector<unsigned> primary = interleave(dom_primary);
    std::vector<unsigned> siblings = interleave(dom_siblings);
    // Move physical core 0's SMT sibling to the very end so the main thread (HIP dispatch /
    // GPU doorbell polling on core 0) does not share core 0 with a spinning worker thread.
    if (siblings.size() > 1) {
        const unsigned core0_sib = siblings.front();
        siblings.erase(siblings.begin());
        siblings.push_back(core0_sib);
    }
    primary.insert(primary.end(), siblings.begin(), siblings.end());
    topo.order = std::move(primary);
    return topo;
}

// Cached count of L3 cache domains (CCDs) in group 0 on Windows (1 on single-CCD, >=2 on dual-CCD).
inline size_t win32_l3_domain_count() {
    static const size_t n = win32_physical_first_cpus().l3_domains;
    return n;
}

// DSV41_WIN_POOL_PIN: hard-affinity mode for Windows CpuExperts worker pools to force-unpark
// dual-CCD cores under Balanced + 3D V-Cache core parking.
//   unset / auto : 1 on multi-CCD (>=2 L3 domains) when default_pin=true, else 0
//   0            : soft SetThreadIdealProcessor only
//   1            : hard SetThreadAffinityMask on workers 1..N-1 (caller thread stays soft-hinted)
//   2            : hard SetThreadAffinityMask on workers 1..N-1 AND caller thread 0
inline int win32_pool_pin_mode(bool default_pin, size_t l3_domains) {
    static const int env_v = []() {
        const char* s = std::getenv("DSV41_WIN_POOL_PIN");
        if (!s || !*s) return -1;
        if (s[0] == 'a' || s[0] == 'A') return -1; // "auto"
        char* end = nullptr;
        const long parsed = std::strtol(s, &end, 10);
        if (end == s || parsed < 0 || parsed > 2) return -1;
        return static_cast<int>(parsed);
    }();
    if (!default_pin) return 0;
    if (env_v >= 0) return env_v;
    return l3_domains > 1 ? 1 : 0;
}

// DSV41_WIN_POOL_SPIN_US: worker idle spin window before the CV wait (0 = no spin). When set to a valid
// value it overrides every pool's default; otherwise each pool uses its constructor's default_win_spin_us
// (decode CpuExperts 550 us, everything else 100 us). Parsed and logged once per process.
inline int win32_pool_spin_us(int default_us) {
    static const int v = []() {
        const char* s = std::getenv("DSV41_WIN_POOL_SPIN_US");
        if (!s || !*s) return -1;
        char* end = nullptr;
        const long parsed = std::strtol(s, &end, 10);
        if (end == s || parsed < 0) return -1;
        const int us = parsed > 1000000 ? 1000000 : static_cast<int>(parsed);
        std::fprintf(stderr, "[CpuPool] DSV41_WIN_POOL_SPIN_US=%d (all pools)\n", us);
        return us;
    }();
    return v >= 0 ? v : (default_us < 0 ? 0 : default_us);
}
} // namespace detail
#endif

// Low-latency portable spin-then-sleep thread pool (C++20, Windows & Linux).
// Spins briefly between layers (~0.2 us wake latency) and sleeps via CV when idle.
class CpuPool {
public:
    // default_win_spin_us: Windows idle spin window when DSV41_WIN_POOL_SPIN_US is unset (ignored elsewhere).
    // default_win_pin: allow hard-affinity worker pinning on Windows multi-CCD CPUs (CpuExperts only).
    explicit CpuPool(int num_threads = 1, int default_win_spin_us = 100, bool default_win_pin = false) {
        if (num_threads < 1) num_threads = 1;
        n_threads_ = num_threads;
#ifdef _WIN32
        auto topo = detail::win32_physical_first_cpus();
        cpu_order_ = std::move(topo.order);
        l3_domains_ = topo.l3_domains;
        spin_us_ = detail::win32_pool_spin_us(default_win_spin_us);
        pin_mode_ = detail::win32_pool_pin_mode(default_win_pin, l3_domains_);
        if (pin_mode_ > 0 && num_threads > 1 && !cpu_order_.empty()) {
            std::fprintf(stderr, "[CpuPool] Windows affinity pin=%d: %d threads across %zu L3 domains (cpus:",
                         pin_mode_, num_threads, l3_domains_);
            const size_t show = static_cast<size_t>(num_threads) < cpu_order_.size()
                                    ? static_cast<size_t>(num_threads)
                                    : cpu_order_.size();
            for (size_t i = 0; i < show; ++i) std::fprintf(stderr, "%s%u", i ? "," : " ", cpu_order_[i]);
            std::fprintf(stderr, ")\n");
        }
#else
        (void)default_win_spin_us;
        (void)default_win_pin;
#endif
        if (num_threads > 1) {
            workers_.reserve(static_cast<size_t>(num_threads - 1));
            for (int t = 1; t < num_threads; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~CpuPool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;

    int num_threads() const { return n_threads_; }

    void run(const std::function<void(int, int)>& fn) {
        if (n_threads_ <= 1) {
            fn(0, 1);
            return;
        }
#ifdef _WIN32
        if (!caller_hinted_ && !cpu_order_.empty()) {
            const unsigned cpu = cpu_order_[0];
            if (pin_mode_ >= 2 && cpu < sizeof(KAFFINITY) * 8) {
                SetThreadAffinityMask(GetCurrentThread(), KAFFINITY{1} << cpu);
            } else {
                SetThreadIdealProcessor(GetCurrentThread(), static_cast<DWORD>(cpu));
            }
            caller_hinted_ = true;
        }
#endif
        active_fn_ = &fn;
        done_count_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        if (sleepers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        // Calling thread executes worker 0
        fn(0, n_threads_);

        const int wait_for = n_threads_ - 1;
        while (done_count_.load(std::memory_order_acquire) < wait_for) {
            DSV41_CPU_PAUSE();
        }
        active_fn_ = nullptr;
    }

    template <typename Fn>
    void parallel_for(size_t total_items, size_t chunk_size, Fn&& fn) {
        if (total_items == 0) return;
        if (n_threads_ <= 1) {
            fn(0, total_items, 0);
            return;
        }
        if (chunk_size == 0) chunk_size = 1;
        std::atomic<size_t> next_item{0};
        run([&](int tid, int /*nt*/) {
            while (true) {
                size_t start = next_item.fetch_add(chunk_size, std::memory_order_relaxed);
                if (start >= total_items) break;
                size_t end = start + chunk_size;
                if (end > total_items) end = total_items;
                fn(start, end, tid);
            }
        });
    }

private:
    void worker_loop(int tid) {
#ifdef _WIN32
        if (static_cast<size_t>(tid) < cpu_order_.size()) {
            const unsigned cpu = cpu_order_[static_cast<size_t>(tid)];
            if (pin_mode_ >= 1 && cpu < sizeof(KAFFINITY) * 8) {
                // Hard-pinning each worker to its physical-first/CCD-interleaved CPU forces Windows
                // Balanced + 3D V-Cache core parking to immediately unpark both CCDs for short bursts.
                SetThreadAffinityMask(GetCurrentThread(), KAFFINITY{1} << cpu);
            } else {
                // Soft physical-core-first placement: spreads threads across all physical cores first
                // without hard-pinning against PrefillStreamer / WDDM / background I/O threads.
                SetThreadIdealProcessor(GetCurrentThread(), static_cast<DWORD>(cpu));
            }
        }
#endif
        uint64_t seen = 0;
        while (true) {
            uint64_t cur = gen_.load(std::memory_order_acquire);
            if (cur == seen) {
#ifdef _WIN32
                // Spin for spin_us_ before the CV wait. Decode's pool (550 us) stays warm across the
                // ~460 us inter-layer wait_flag gap to avoid 40x/tok Windows CV wakeups; other pools
                // (prefill streamer) default to 100 us so they do not burn CPU while idle.
                // DSV41_WIN_POOL_SPIN_US overrides all pools; 0 = no spin (CV wait immediately).
                const auto spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
                for (int outer = 0; spin_us_ > 0 && cur == seen; ++outer) {
                    for (int sp = 0; sp < 256; ++sp) {
                        DSV41_CPU_PAUSE();
                        cur = gen_.load(std::memory_order_acquire);
                        if (cur != seen) break;
                    }
                    if (cur != seen) break;
                    if ((outer & 3) == 3 && std::chrono::steady_clock::now() >= spin_until) break;
                }
#else
                // Brief spin (~30-50 us) to catch back-to-back layer dispatches with zero futex cost.
                for (int sp = 0; sp < 4000; ++sp) {
                    DSV41_CPU_PAUSE();
                    cur = gen_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
#endif
            }
            if (cur == seen) {
                sleepers_.fetch_add(1, std::memory_order_relaxed);
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_.load(std::memory_order_acquire) != seen; });
                sleepers_.fetch_sub(1, std::memory_order_relaxed);
                cur = gen_.load(std::memory_order_acquire);
            }
            seen = cur;
            if (stop_.load(std::memory_order_acquire)) return;
            (*active_fn_)(tid, n_threads_);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
#ifdef _WIN32
    std::vector<unsigned> cpu_order_;
    size_t l3_domains_ = 1;
    bool caller_hinted_ = false;
    int spin_us_ = 100;
    int pin_mode_ = 0;
#endif
    std::mutex mu_;
    std::condition_variable cv_;
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> done_count_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(int, int)>* active_fn_ = nullptr;
};

} // namespace dsv41
