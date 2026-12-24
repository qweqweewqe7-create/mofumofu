#pragma once
// Shared persistent TP2 execution primitives (v0.4 runtime):
//   - PersistentRankPool: N (default 2) long-lived worker threads, one per TP rank. Dispatch is a single
//     atomic generation bump (spin -> yield -> futex-style atomic wait), so per-token TP2 steps never pay
//     std::thread spawn/join. Exceptions thrown on a rank are captured and rethrown on the caller.
//   - GraphBucketCache: small fixed-capacity LRU map GraphKey -> executable graph handle with RAII destroy.
//   - SingleTransferDecodeOut: packed 12-byte decode result so decode D2H is ONE copy per rank.
//   - reserve_signal_tokens(): monotonic AllReduce signal-token block reservation for graph replay.
//
// Pure C++20, HIP-free: CPU tests exercise everything here. HIP-specific aliases live in
// src/runtime/tp2_hip_graph.hpp.

#include <rdna4/runtime/contracts.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define RDNA4_TP2_CPU_RELAX() _mm_pause()
#else
#define RDNA4_TP2_CPU_RELAX() std::this_thread::yield()
#endif

namespace rdna4::runtime {

// ---------------------------------------------------------------------------------------------
// Packed decode output: argmax id/value + nonfinite flag written by one kernel, read by one D2H.
// ---------------------------------------------------------------------------------------------
struct SingleTransferDecodeOut {
    std::int32_t argmax_id{-1};
    float        argmax_val{0.0f};
    std::int32_t nonfinite{0};
};
static_assert(sizeof(SingleTransferDecodeOut) == 12, "SingleTransferDecodeOut must be one 12-byte transfer");
static_assert(alignof(SingleTransferDecodeOut) == 4, "SingleTransferDecodeOut must be 4-byte aligned");
static_assert(std::is_standard_layout_v<SingleTransferDecodeOut>);
static_assert(std::is_trivially_copyable_v<SingleTransferDecodeOut>);
static_assert(offsetof(SingleTransferDecodeOut, argmax_id) == 0);
static_assert(offsetof(SingleTransferDecodeOut, argmax_val) == 4);
static_assert(offsetof(SingleTransferDecodeOut, nonfinite) == 8);

// Merge two vocab-shard argmax results: higher value wins, ties go to the lower token id.
constexpr SingleTransferDecodeOut merge_argmax(const SingleTransferDecodeOut & a,
                                               const SingleTransferDecodeOut & b) noexcept {
    SingleTransferDecodeOut r = (b.argmax_val > a.argmax_val ||
                                 (b.argmax_val == a.argmax_val && b.argmax_id >= 0 &&
                                  (a.argmax_id < 0 || b.argmax_id < a.argmax_id))) ? b : a;
    r.nonfinite = (a.nonfinite != 0 || b.nonfinite != 0) ? 1 : 0;
    return r;
}

// ---------------------------------------------------------------------------------------------
// AllReduce signal tokens. A captured TP2 decode graph performs `count` AllReduces whose tokens are
// (base + call_offset); slots are token % kSlots. Tokens must stay strictly increasing between wraps so
// a stale signal word can never equal a fresh token. Returns base; advances token_seq by count.
// ---------------------------------------------------------------------------------------------
inline constexpr std::int32_t kSignalTokenWrap = 100000000;

constexpr std::int32_t reserve_signal_tokens(std::int32_t & token_seq, std::int32_t count,
                                             std::int32_t wrap_limit = kSignalTokenWrap) noexcept {
    if (count < 1) count = 1;
    if (token_seq <= 0 || token_seq > wrap_limit - count + 1) token_seq = 1;
    const std::int32_t base = token_seq;
    token_seq += count;
    return base;
}

// ---------------------------------------------------------------------------------------------
// Fixed-capacity LRU cache: Key -> Handle (e.g. hipGraphExec_t). Destroy(handle) runs on eviction,
// replacement, reset() and destruction. Handle{} is the "empty" value.
// ---------------------------------------------------------------------------------------------
struct NoopGraphDestroy {
    template <class H> void operator()(H) const noexcept {}
};

template <class Key = GraphKey, class Handle = void *, class Destroy = NoopGraphDestroy, std::size_t Capacity = 8>
class GraphBucketCache {
    static_assert(Capacity > 0, "GraphBucketCache capacity must be > 0");

public:
    GraphBucketCache() = default;
    explicit GraphBucketCache(Destroy d) : destroy_(std::move(d)) {}
    ~GraphBucketCache() { reset(); }
    GraphBucketCache(const GraphBucketCache &) = delete;
    GraphBucketCache & operator=(const GraphBucketCache &) = delete;

    void set_destroyer(Destroy d) { destroy_ = std::move(d); }

    // Returns the cached handle (and marks it most recently used) or Handle{} on miss.
    Handle find(const Key & key) noexcept {
        for (auto & e : slots_) {
            if (e.used && e.key == key) {
                e.stamp = ++clock_;
                return e.handle;
            }
        }
        return Handle{};
    }

    bool contains(const Key & key) const noexcept {
        for (const auto & e : slots_)
            if (e.used && e.key == key) return true;
        return false;
    }

    // Inserts (or replaces) key. Evicts + destroys the least recently used entry when full.
    // Returns true if an existing entry was evicted or replaced.
    bool insert(const Key & key, Handle handle) {
        for (auto & e : slots_) {
            if (e.used && e.key == key) {
                if (e.handle != handle) destroy_(e.handle);
                e.handle = handle;
                e.stamp = ++clock_;
                return true;
            }
        }
        Entry * victim = nullptr;
        for (auto & e : slots_) {
            if (!e.used) { victim = &e; break; }
            if (!victim || e.stamp < victim->stamp) victim = &e;
        }
        const bool evicted = victim->used;
        if (evicted) destroy_(victim->handle);
        victim->used = true;
        victim->key = key;
        victim->handle = handle;
        victim->stamp = ++clock_;
        return evicted;
    }

    // Destroys and removes key. Returns true if present.
    bool erase(const Key & key) {
        for (auto & e : slots_) {
            if (e.used && e.key == key) {
                destroy_(e.handle);
                e = Entry{};
                return true;
            }
        }
        return false;
    }

    void reset() {
        for (auto & e : slots_) {
            if (e.used) destroy_(e.handle);
            e = Entry{};
        }
    }

    std::size_t size() const noexcept {
        std::size_t n = 0;
        for (const auto & e : slots_) n += e.used ? 1u : 0u;
        return n;
    }
    static constexpr std::size_t capacity() noexcept { return Capacity; }

private:
    struct Entry {
        Key key{};
        Handle handle{};
        std::uint64_t stamp{0};
        bool used{false};
    };
    std::array<Entry, Capacity> slots_{};
    std::uint64_t clock_{0};
    Destroy destroy_{};
};

// ---------------------------------------------------------------------------------------------
// PersistentRankPool: one long-lived worker per rank. run(f) executes f(rank) on every worker in
// parallel and returns when all ranks finished; the lowest-rank exception (if any) is rethrown.
// run() must not be called concurrently from multiple threads (guarded: throws std::logic_error).
// ---------------------------------------------------------------------------------------------
class PersistentRankPool {
public:
    static constexpr int kMaxRanks = 8;

    struct Options {
        int ranks = 2;
        std::uint32_t spin_iters = 4096;                     // busy-spin (pause) iterations
        std::chrono::microseconds yield_window{2000};        // then yield() up to this long, then block
        std::function<void(int)> on_start;                   // per-worker init (e.g. hipSetDevice)
    };

    PersistentRankPool() : PersistentRankPool(Options{}) {}
    explicit PersistentRankPool(int ranks) : PersistentRankPool(make_opts(ranks)) {}
    explicit PersistentRankPool(Options opts) : opts_(std::move(opts)) {
        if (opts_.ranks < 1 || opts_.ranks > kMaxRanks)
            throw std::invalid_argument("PersistentRankPool: ranks must be in [1, 8]");
        threads_.reserve(static_cast<std::size_t>(opts_.ranks));
        try {
            for (int r = 0; r < opts_.ranks; ++r) threads_.emplace_back([this, r] { worker_main(r); });
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~PersistentRankPool() { shutdown(); }
    PersistentRankPool(const PersistentRankPool &) = delete;
    PersistentRankPool & operator=(const PersistentRankPool &) = delete;

    int ranks() const noexcept { return opts_.ranks; }
    std::uint64_t generation() const noexcept { return gen_.load(std::memory_order_acquire); }

    template <class F>
    void run(F && f) {
        using Fn = std::remove_reference_t<F>;
        bool expected = false;
        if (!busy_.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
            throw std::logic_error("PersistentRankPool::run is not reentrant");
        struct BusyGuard {
            std::atomic<bool> & b;
            ~BusyGuard() { b.store(false, std::memory_order_release); }
        } guard{busy_};

        ctx_ = const_cast<void *>(static_cast<const void *>(std::addressof(f)));
        thunk_ = [](void * c, int r) { (*static_cast<Fn *>(c))(r); };
        for (int r = 0; r < opts_.ranks; ++r) errors_[r] = nullptr;
        pending_.store(opts_.ranks, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_acq_rel);
        gen_.notify_all();

        wait_until([&] { return pending_.load(std::memory_order_acquire) == 0; },
                   [&] {
                       const int p = pending_.load(std::memory_order_acquire);
                       if (p != 0) pending_.wait(p, std::memory_order_acquire);
                   });

        for (int r = 0; r < opts_.ranks; ++r)
            if (errors_[r]) std::rethrow_exception(errors_[r]);
    }

private:
    static Options make_opts(int ranks) {
        Options o;
        o.ranks = ranks;
        return o;
    }

    template <class Ready, class Block>
    void wait_until(Ready ready, Block block) const {
        for (std::uint32_t i = 0; i < opts_.spin_iters; ++i) {
            if (ready()) return;
            RDNA4_TP2_CPU_RELAX();
        }
        const auto t0 = std::chrono::steady_clock::now();
        while (!ready()) {
            if (std::chrono::steady_clock::now() - t0 < opts_.yield_window) {
                std::this_thread::yield();
            } else {
                block();
            }
        }
    }

    void worker_main(int r) {
        if (opts_.on_start) {
            try {
                opts_.on_start(r);
            } catch (...) {
                start_error_[r] = std::current_exception();
            }
        }
        std::uint64_t seen = 0;
        for (;;) {
            wait_until([&] { return gen_.load(std::memory_order_acquire) != seen ||
                                    stop_.load(std::memory_order_acquire); },
                       [&] {
                           const std::uint64_t g = gen_.load(std::memory_order_acquire);
                           if (g == seen && !stop_.load(std::memory_order_acquire))
                               gen_.wait(g, std::memory_order_acquire);
                       });
            if (stop_.load(std::memory_order_acquire)) return;
            seen = gen_.load(std::memory_order_acquire);
            if (start_error_[r]) {
                errors_[r] = start_error_[r];
            } else {
                try {
                    thunk_(ctx_, r);
                } catch (...) {
                    errors_[r] = std::current_exception();
                }
            }
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) pending_.notify_all();
        }
    }

    void shutdown() noexcept {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_acq_rel);
        gen_.notify_all();
        for (auto & t : threads_)
            if (t.joinable()) t.join();
        threads_.clear();
    }

    Options opts_;
    std::vector<std::thread> threads_;
    std::atomic<std::uint64_t> gen_{0};
    std::atomic<int> pending_{0};
    std::atomic<bool> stop_{false};
    std::atomic<bool> busy_{false};
    void (*thunk_)(void *, int) = nullptr;
    void * ctx_ = nullptr;
    std::array<std::exception_ptr, kMaxRanks> errors_{};
    std::array<std::exception_ptr, kMaxRanks> start_error_{};
};

} // namespace rdna4::runtime
