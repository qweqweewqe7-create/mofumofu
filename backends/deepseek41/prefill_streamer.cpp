#include "prefill_streamer.hpp"
#include "platform.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace dsv41 {

namespace {

// Copy into the pinned ring with non-temporal stores: no read-for-ownership of the destination and no
// eviction of the CPU experts' working set from the cache.
void copy_streaming(uint8_t* dst, const uint8_t* src, size_t bytes) {
#if defined(__x86_64__) || defined(_M_X64)
    const size_t head = std::min(bytes, (16 - reinterpret_cast<uintptr_t>(dst) % 16) % 16);
    std::memcpy(dst, src, head);
    dst += head;
    src += head;
    bytes -= head;
    size_t i = 0;
    for (; i + 64 <= bytes; i += 64) {
        const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
        const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32));
        const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48));
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), a);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 16), b);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 32), c);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 48), d);
    }
    std::memcpy(dst + i, src + i, bytes - i);
    _mm_sfence();
#else
    std::memcpy(dst, src, bytes);
#endif
}

} // namespace

PrefillStreamer::~PrefillStreamer() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    pool_.reset();
    HipDeviceGuard guard(cfg_.device, std::nothrow);
    if (!guard.ok()) return;
    for (auto ev : uploaded_) (void)hipEventDestroy(ev);
    for (auto ev : consumed_) (void)hipEventDestroy(ev);
    for (auto ev : group_uploaded_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    if (copy_) (void)hipStreamDestroy(copy_);
}

void PrefillStreamer::upload(uint8_t* dst, const uint8_t* src, size_t bytes) {
    DSV41_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, copy_));
    ++stats_.h2d_calls;
}

void PrefillStreamer::init(const Config& cfg, uint8_t* device_ring, hipStream_t compute) {
    if (cfg.group_bytes == 0 || cfg.host_slots < 2 || cfg.device_slots < 2 || cfg.group < 1)
        throw std::runtime_error("invalid prefill streamer configuration");
    cfg_ = cfg;
    compute_ = compute;
    host_ring_.alloc(cfg.group_bytes * cfg.host_slots, hipHostMallocPortable);
    DSV41_HIP_CHECK(hipStreamCreateWithFlags(&copy_, hipStreamNonBlocking));
    uploaded_.resize(cfg.host_slots);
    consumed_.resize(cfg.device_slots);
    for (auto& ev : uploaded_) DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    for (auto& ev : consumed_) DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
#ifdef _WIN32
    {
        const auto env_is = [](const char* name, const char* value) {
            const char* env = std::getenv(name);
            return env && std::strcmp(env, value) == 0;
        };
        coalesce_ = env_is("DSV41_WIN_PF_COALESCE", "1");
        kick_ = env_is("DSV41_WIN_PF_KICK", "both") ? Kick::Both
              : env_is("DSV41_WIN_PF_KICK", "copy") ? Kick::Copy : Kick::Off;
        split_events_ = env_is("DSV41_WIN_PF_SPLIT_EVENTS", "1");
        if (const char* k = std::getenv("DSV41_WIN_PF_KICK"); k && kick_ == Kick::Off && std::strcmp(k, "0") != 0)
            std::fprintf(stderr, "[Streamer] ignoring DSV41_WIN_PF_KICK=%s (0, copy, both)\n", k);
        if (coalesce_ || kick_ != Kick::Off || split_events_) {
            std::fprintf(stderr, "[Streamer] GPU %d: coalesce=%d kick=%s split_events=%d\n", cfg.device,
                         coalesce_ ? 1 : 0, kick_ == Kick::Both ? "both" : kick_ == Kick::Copy ? "copy" : "0",
                         split_events_ ? 1 : 0);
        }
    }
#endif
    if (split_events_) {
        group_uploaded_.resize(cfg.device_slots);
        for (auto& ev : group_uploaded_) DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    }
    upload_pending_.assign(cfg.host_slots, 0);
    consume_pending_.assign(cfg.device_slots, 0);
    pool_ = std::make_unique<CpuPool>(std::max(1, cfg.copy_threads));
    device_ring_ = device_ring;
    thread_ = std::thread([this] {
        std::unique_lock<std::mutex> lock(mu_);
        while (true) {
            cv_.wait(lock, [this] { return job_ || stop_; });
            if (stop_) return;
            lock.unlock();
            try {
                dispatch();
            } catch (...) {
                error_ = std::current_exception();
                // A failure between enqueueing H2D and recording its event can leave a copy
                // without a dependency on the compute stream. Drain both before reusing the ring.
                HipDeviceGuard guard(cfg_.device, std::nothrow);
                if (guard.ok()) {
                    (void)hipStreamSynchronize(compute_);
                    (void)hipStreamSynchronize(copy_);
                }
            }
            lock.lock();
            job_ = false;
            done_ = true;
            cv_.notify_all();
        }
    });
}

PrefillStreamer::Plan PrefillStreamer::plan(const std::vector<Source>& sources, int route_cap) const {
    Plan plan;
    plan.device.resize(sources.size());
    size_t used = 0;
    int count = 0, routes = 0;
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto& s = sources[i];
        const size_t bytes = (s.bytes[0] + s.bytes[1] + s.bytes[2] + 255) / 256 * 256;
        if (bytes > cfg_.group_bytes) throw std::runtime_error("expert exceeds the prefill streaming slot");
        if (plan.group_first.empty() || count == cfg_.group || used + bytes > cfg_.group_bytes ||
            routes + s.routes > route_cap) {
            plan.group_first.push_back(static_cast<int>(i));
            used = count = routes = 0;
        }
        const size_t slot = (plan.group_first.size() - 1) % cfg_.device_slots;
        plan.device[i] = device_ring_ + slot * cfg_.group_bytes + used;
        used += bytes;
        routes += s.routes;
        ++count;
    }
    plan.group_first.push_back(static_cast<int>(sources.size()));
    return plan;
}

void PrefillStreamer::start(std::vector<Source> sources, Plan plan, LaunchFn launch) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [this] { return done_; });
    sources_ = std::move(sources);
    plan_ = std::move(plan);
    launch_ = std::move(launch);
    stats_ = {};
    error_ = nullptr;
    done_ = false;
    job_ = true;
    cv_.notify_all();
}

PrefillStreamer::Stats PrefillStreamer::finish() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [this] { return done_; });
    if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    return stats_;
}

void PrefillStreamer::dispatch() {
    HipDeviceGuard guard(cfg_.device);
    const double started = now_sec();
    struct Piece {
        uint8_t* dst;
        const uint8_t* src;
        size_t bytes;
    };
    constexpr size_t kPiece = size_t{1} << 20;
    std::vector<Piece> pieces;
    const int groups = static_cast<int>(plan_.group_first.size()) - 1;
    for (int g = 0; g < groups; ++g) {
        const int first = plan_.group_first[g], last = plan_.group_first[g + 1];
        const int hs = g % cfg_.host_slots, ds = g % cfg_.device_slots;
        if (cfg_.direct) {
            const uint8_t* device = device_ring_ + static_cast<size_t>(ds) * cfg_.group_bytes;
            if (consume_pending_[ds]) DSV41_HIP_CHECK(hipStreamWaitEvent(copy_, consumed_[ds], 0));
            for (int i = first; i < last; ++i) {
                size_t offset = static_cast<size_t>(plan_.device[i] - device);
                const auto& s = sources_[i];
                for (int m = 0; m < 3; ++m) {
                    upload(const_cast<uint8_t*>(device) + offset, s.src[m], s.bytes[m]);
                    offset += s.bytes[m];
                    stats_.bytes += s.bytes[m];
                    stats_.pinned_bytes += s.bytes[m];
                }
            }
            ++stats_.groups_all_pinned;
            DSV41_HIP_CHECK(hipEventRecord(uploaded_[hs], copy_));
            DSV41_HIP_CHECK(hipStreamWaitEvent(compute_, uploaded_[hs], 0));
            launch_(g, first, last - first);
            DSV41_HIP_CHECK(hipEventRecord(consumed_[ds], compute_));
            consume_pending_[ds] = 1;
            stats_.experts += static_cast<size_t>(last - first);
            continue;
        }
        uint8_t* host = host_ring_.as<uint8_t>() + static_cast<size_t>(hs) * cfg_.group_bytes;
        const uint8_t* device = device_ring_ + static_cast<size_t>(ds) * cfg_.group_bytes;

        bool any_pinned = false, any_unpinned = false;
        for (int i = first; i < last; ++i) {
            const auto& s = sources_[i];
            const uint64_t total = s.bytes[0] + s.bytes[1] + s.bytes[2];
            if (s.pinned) {
                any_pinned = true;
                stats_.pinned_bytes += total;
            } else {
                any_unpinned = true;
                stats_.staged_bytes += total;
            }
        }
        if (any_pinned && any_unpinned) ++stats_.groups_mixed;
        else if (any_pinned) ++stats_.groups_all_pinned;
        else ++stats_.groups_all_staged;

        size_t group_bytes = 0;
        if (any_unpinned) {
            if (upload_pending_[hs]) {
                const double wait = now_sec();
                DSV41_HIP_CHECK(hipEventSynchronize(uploaded_[hs]));
                stats_.host_wait_ms += (now_sec() - wait) * 1000.0;
            }
            pieces.clear();
            for (int i = first; i < last; ++i) {
                const auto& s = sources_[i];
                size_t offset = static_cast<size_t>(plan_.device[i] - device);
                const size_t total = s.bytes[0] + s.bytes[1] + s.bytes[2];
                stats_.bytes += total;
                if (!s.pinned) {
                    for (int m = 0; m < 3; ++m) {
                        for (size_t done = 0; done < s.bytes[m]; done += kPiece)
                            pieces.push_back({host + offset + done, s.src[m] + done, std::min(kPiece, s.bytes[m] - done)});
                        offset += s.bytes[m];
                    }
                    group_bytes = offset;
                } else {
                    group_bytes = offset + total;
                }
            }
            const double copy = now_sec();
            std::atomic<size_t> next{0};
            pool_->run([&](int, int) {
                for (size_t p = next.fetch_add(1); p < pieces.size(); p = next.fetch_add(1))
                    copy_streaming(pieces[p].dst, pieces[p].src, pieces[p].bytes);
            });
            stats_.copy_ms += (now_sec() - copy) * 1000.0;
        } else {
            for (int i = first; i < last; ++i) {
                const auto& s = sources_[i];
                stats_.bytes += s.bytes[0] + s.bytes[1] + s.bytes[2];
            }
        }

        if (consume_pending_[ds]) DSV41_HIP_CHECK(hipStreamWaitEvent(copy_, consumed_[ds], 0));
        if (!any_pinned) {
            upload(const_cast<uint8_t*>(device), host, group_bytes);
        } else if (coalesce_) {
            // DSV41_WIN_PF_COALESCE: one copy per run of consecutive experts of the same kind whose source
            // and device addresses advance by the same (256-byte aligned) stride. Staged experts always do
            // (they sit at their device offset in the host slot); pinned ones only when adjacent in the pool.
            // The 256-byte padding between run members is copied too: the device ring never reads it.
            // Expert order, offsets and the event sequence below are unchanged.
            const uint8_t* run_src = nullptr;
            size_t run_off = 0, run_end = 0;
            bool run_pinned = false;
            for (int i = first; i < last; ++i) {
                const auto& s = sources_[i];
                const size_t offset = static_cast<size_t>(plan_.device[i] - device);
                const size_t total = s.bytes[0] + s.bytes[1] + s.bytes[2];
                const uint8_t* src_ptr = s.pinned ? s.src[0] : (host + offset);
                if (run_src && s.pinned == run_pinned && offset >= run_end &&
                    src_ptr == run_src + (offset - run_off)) {
                    run_end = offset + total;
                    continue;
                }
                if (run_src) upload(const_cast<uint8_t*>(device) + run_off, run_src, run_end - run_off);
                run_src = src_ptr;
                run_off = offset;
                run_end = offset + total;
                run_pinned = s.pinned;
            }
            if (run_src) upload(const_cast<uint8_t*>(device) + run_off, run_src, run_end - run_off);
        } else {
            for (int i = first; i < last; ++i) {
                const auto& s = sources_[i];
                const size_t offset = static_cast<size_t>(plan_.device[i] - device);
                const size_t total = s.bytes[0] + s.bytes[1] + s.bytes[2];
                const uint8_t* src_ptr = s.pinned ? s.src[0] : (host + offset);
                upload(const_cast<uint8_t*>(device) + offset, src_ptr, total);
            }
        }
        const auto kick = [](hipStream_t stream) {
            const hipError_t e = hipStreamQuery(stream);
            if (e != hipSuccess && e != hipErrorNotReady) DSV41_HIP_CHECK(e);
        };
        if (split_events_) {
            // uploaded_[hs] guards only the staging slot, so all-pinned groups leave it (and its pending
            // mark) alone; the compute stream waits for this group's own upload event.
            if (any_unpinned) {
                DSV41_HIP_CHECK(hipEventRecord(uploaded_[hs], copy_));
                upload_pending_[hs] = 1;
            }
            DSV41_HIP_CHECK(hipEventRecord(group_uploaded_[ds], copy_));
            if (kick_ != Kick::Off) kick(copy_);
            DSV41_HIP_CHECK(hipStreamWaitEvent(compute_, group_uploaded_[ds], 0));
        } else {
            DSV41_HIP_CHECK(hipEventRecord(uploaded_[hs], copy_));
            if (any_unpinned) upload_pending_[hs] = 1;
            if (kick_ != Kick::Off) kick(copy_);
            DSV41_HIP_CHECK(hipStreamWaitEvent(compute_, uploaded_[hs], 0));
        }
        launch_(g, first, last - first);
        DSV41_HIP_CHECK(hipEventRecord(consumed_[ds], compute_));
        if (kick_ == Kick::Both) kick(compute_);
        consume_pending_[ds] = 1;
        stats_.experts += static_cast<size_t>(last - first);
    }
    stats_.groups = static_cast<size_t>(groups);
    stats_.wall_ms = (now_sec() - started) * 1000.0;
}

} // namespace dsv41
