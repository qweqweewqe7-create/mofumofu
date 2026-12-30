#pragma once
// The CPU threads that run routed experts. HIP-free; exercised by tests/nemochonk_cpu_test.cpp.
#include <rdna4/hardware.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <immintrin.h>
#else
#include <pthread.h>
#include <sched.h>
#endif

namespace nc {

inline std::vector<uint32_t> build_physical_cpu_set(uint32_t n_threads) {
    std::vector<uint32_t> out;
    const auto hw = rdna4::hardware();
    const auto& topo = hw.topo;
    if (topo.cores.empty()) return out;
    const auto fastest = std::max_element(topo.cores.begin(), topo.cores.end(),
        [](const auto& a, const auto& b) { return a.efficiency_class < b.efficiency_class; })->efficiency_class;
    std::map<unsigned, std::vector<uint32_t>> domains;
    for (const auto& c : topo.cores) {
        if (c.smt_sibling || (topo.e_cores && c.efficiency_class != fastest)) continue;
        domains[c.l3_domain].push_back((uint32_t(c.group) << 16) | c.logical);
    }
    for (size_t offset = 0; n_threads == 0 || out.size() < n_threads; ++offset) {
        const size_t before = out.size();
        for (const auto& [domain, ids] : domains)
            if (offset < ids.size() && (n_threads == 0 || out.size() < n_threads)) out.push_back(ids[offset]);
        if (out.size() == before) break;
    }
    if (n_threads > 0 && out.size() != n_threads) out.clear();
    return out;
}

inline void pin_thread_to_packed_cpu(uint32_t packed, uint64_t physical_mask, int pin_mode) {
#ifdef _WIN32
    const uint16_t group = static_cast<uint16_t>(packed >> 16);
    const uint16_t logical = static_cast<uint16_t>(packed & 0xFFFFu);
    if (logical >= sizeof(KAFFINITY) * 8) return;
    if (pin_mode >= 2) {
        GROUP_AFFINITY ga{};
        ga.Group = group;
        ga.Mask = KAFFINITY{1} << logical;
        (void)SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
    } else if (pin_mode == 1) {
        // Restrict to physical cores across all CCDs (forbidding SMT stacking on one CCD, so Windows
        // must unpark CCD0+CCD1) while keeping ideal-core locality and allowing instant migration
        // around DPC/ISR/page-fault preemptions (no single-core barrier stalls).
        if (physical_mask) {
            GROUP_AFFINITY ga{};
            ga.Group = group;
            ga.Mask = static_cast<KAFFINITY>(physical_mask);
            (void)SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
        }
        PROCESSOR_NUMBER pn{};
        pn.Group = group;
        pn.Number = static_cast<BYTE>(logical);
        (void)SetThreadIdealProcessorEx(GetCurrentThread(), &pn, nullptr);
    }
#elif defined(__linux__)
    const uint16_t logical = static_cast<uint16_t>(packed & 0xFFFFu);
    if (pin_mode >= 2 && logical < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(logical, &set);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    } else if (pin_mode == 1 && physical_mask) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (unsigned i = 0; i < 64 && i < CPU_SETSIZE; ++i)
            if (physical_mask & (uint64_t{1} << i)) CPU_SET(i, &set);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#else
    (void)packed; (void)physical_mask; (void)pin_mode;
#endif
}

// Persistent threads for the CPU experts. Within a decode turn they spin (_mm_pause) through the gaps, also through the LM head
// and layers whose experts are all on a GPU, as waking a sleeping thread costs more than a layer's CPU work. After about 10 ms
// without work, between requests, they sleep on a condition variable at 0% CPU.
// Physical-core affinity across all L3/CCD domains forces Windows Balanced + 3D V-Cache core parking
// to unpark every CCD instead of crowding SMT siblings on one CCD.
class CpuExpertPool {
public:
    // pin_mode: 0 none, 1 physical cores, 2 one core each (MOFU_NEMO_CPU_PIN). admit_delay: for tests, called by a worker
    // just before it tries to enter a round of run_dynamic().
    CpuExpertPool(uint32_t n_threads, std::vector<uint32_t> cpu_set = {}, int pin_mode = 1, void (*admit_delay)(uint32_t) = nullptr)
        : n_threads_(std::max(1u, n_threads)), pin_mode_(std::clamp(pin_mode, 0, 2)), cpu_set_(std::move(cpu_set)),
          admit_delay_(admit_delay) {
        if (pin_mode_ > 0 && cpu_set_.size() < n_threads_)
            cpu_set_ = build_physical_cpu_set(n_threads_);
        if (pin_mode_ == 1 && !cpu_set_.empty()) {
            // Build mask of ALL physical cores in the primary group (even spare cores not in cpu_set_)
            // so workers never stack on SMT siblings yet can dodge transient OS/DPC preemptions.
            const auto all_phys = build_physical_cpu_set(0);
            const auto& src = all_phys.empty() ? cpu_set_ : all_phys;
            const uint16_t g0 = static_cast<uint16_t>(cpu_set_[0] >> 16);
            for (uint32_t packed : src) {
                if ((packed >> 16) == g0 && (packed & 0xFFFFu) < 64)
                    physical_mask_ |= (uint64_t{1} << (packed & 0xFFFFu));
            }
        }
        if (n_threads_ <= 1) return;
        workers_.reserve(n_threads_ - 1);
        for (uint32_t t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t] { worker_loop(t); });
        }
    }

    ~CpuExpertPool() {
        {
            std::lock_guard lk(mu_);
            stop_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto & th : workers_) if (th.joinable()) th.join();
    }

    uint32_t size() const { return n_threads_; }
    const std::vector<uint32_t>& pinned_cpus() const { return cpu_set_; }
    int pin_mode() const { return pin_mode_; }

    // Calls fn(t) once on every thread, t = 0 being the caller, and returns when all are done. For work split by t.
    // Borrow the caller's stack closure until all workers have joined.
    template<class F> void run(F fn) {
        if (pin_mode_ > 0 && !caller_pinned_ && !cpu_set_.empty()) {
            pin_thread_to_packed_cpu(cpu_set_[0], physical_mask_, pin_mode_);
            caller_pinned_ = true;
        }
        if (n_threads_ == 1) return fn(0);
        ctx_ = &fn;
        invoke_ = [](void* ctx, uint32_t t) { (*static_cast<F*>(ctx))(t); };
        remaining_.store(n_threads_ - 1, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard lk(mu_);
            cv_.notify_all();
        }
        fn(0);
        while (remaining_.load(std::memory_order_acquire) != 0) {
#ifdef _WIN32
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
    }

    // Calls fn(t) on the caller (t = 0) and on the workers that come while the round is open, and returns when every call has
    // returned. For work that fn hands out itself, such as chunks taken from a counter, so that the caller alone could do all
    // of it: once the caller's call returns, no worker enters any more. A worker that the system wakes late then finds the
    // round closed and touches neither fn nor what it refers to; one already inside is waited for. Note: a late worker that
    // catches up as the next round opens may enter that new round twice; fn must dispatch work atomically and not depend on
    // tid uniqueness.
    template<class F> void run_dynamic(F fn) {
        pin_caller();
        if (n_threads_ == 1) return fn(0);
        dctx_ = &fn;
        dinvoke_ = [](void* ctx, uint32_t t) { (*static_cast<F*>(ctx))(t); };
        struct Close {
            CpuExpertPool* pool;
            ~Close() {
                pool->open_.store(false, std::memory_order_seq_cst);
                while (pool->inside_.load(std::memory_order_seq_cst) != 0) {
#ifdef _WIN32
                    _mm_pause();
#else
                    std::this_thread::yield();
#endif
                }
            }
        };
        open_.store(true, std::memory_order_seq_cst);
        const Close close{this};
        dgen_.fetch_add(1, std::memory_order_seq_cst);
        wake();
        fn(0);
    }

private:
    static constexpr auto kSpin = std::chrono::milliseconds(10);

    void pin_caller() {
        if (pin_mode_ > 0 && !caller_pinned_ && !cpu_set_.empty()) {
            pin_thread_to_packed_cpu(cpu_set_[0], physical_mask_, pin_mode_);
            caller_pinned_ = true;
        }
    }
    void wake() {
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard lk(mu_);
            cv_.notify_all();
        }
    }

    void worker_loop(uint32_t tid) {
        if (pin_mode_ > 0 && tid < cpu_set_.size())
            pin_thread_to_packed_cpu(cpu_set_[tid], physical_mask_, pin_mode_);
        uint64_t my_gen = 0, my_dgen = 0;
        const auto idle = [&] {
            return gen_.load(std::memory_order_acquire) == my_gen && dgen_.load(std::memory_order_acquire) == my_dgen;
        };
        while (true) {
            if (idle()) {
                const auto since = std::chrono::steady_clock::now();
                for (unsigned spin = 1; idle() && !stop_.load(std::memory_order_acquire); ++spin) {
#ifdef _WIN32
                    _mm_pause();
#endif
                    if ((spin & 63) == 0 && std::chrono::steady_clock::now() - since > kSpin) break;
                }
                if (idle()) {
                    if (stop_.load(std::memory_order_acquire)) return;
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    std::unique_lock lk(mu_);
                    cv_.wait(lk, [&] {
                        return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_seq_cst) != my_gen ||
                               dgen_.load(std::memory_order_seq_cst) != my_dgen;
                    });
                    sleeping_.fetch_sub(1, std::memory_order_relaxed);
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            // run() waits for every worker, so a round of it is never missed.
            if (const uint64_t cur = gen_.load(std::memory_order_acquire); cur != my_gen) {
                my_gen = cur;
                invoke_(ctx_, tid);
                remaining_.fetch_sub(1, std::memory_order_release);
                continue;
            }
            // Rounds of run_dynamic() that ended meanwhile are skipped.
            if (const uint64_t cur = dgen_.load(std::memory_order_acquire); cur != my_dgen) {
                my_dgen = cur;
                if (admit_delay_) admit_delay_(tid);
                inside_.fetch_add(1, std::memory_order_seq_cst);
                if (open_.load(std::memory_order_seq_cst)) dinvoke_(dctx_, tid);
                inside_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    uint32_t n_threads_ = 1;
    int pin_mode_ = 1;
    bool caller_pinned_ = false;
    uint64_t physical_mask_ = 0;
    std::vector<uint32_t> cpu_set_;
    void (*admit_delay_)(uint32_t) = nullptr;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<uint32_t> sleeping_{0};
    // run()
    std::atomic<uint64_t> gen_{0};
    std::atomic<uint32_t> remaining_{0};
    void* ctx_ = nullptr;
    void (*invoke_)(void*, uint32_t) = nullptr;
    // run_dynamic()
    std::atomic<uint64_t> dgen_{0};
    std::atomic<bool> open_{false};
    std::atomic<uint32_t> inside_{0};
    void* dctx_ = nullptr;
    void (*dinvoke_)(void*, uint32_t) = nullptr;
};

} // namespace nc
