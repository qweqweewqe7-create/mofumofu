#pragma once
// Waits for a decode step on a mapped flag instead of hipStreamSynchronize.
//
// On Windows hipStreamSynchronize returns 50-180 us after a step's last kernel ended, longer the more launches the step has.
// A flag stored by one more kernel is seen at once. The flag needs something behind it that submits the queue: an event
// record does so at no cost to the GPU, a stream query adds up to 170 us of GPU time in front of whatever follows it.
//
// Only for steps whose results land in pinned or mapped host memory: a copy to pageable memory may still be finishing on the
// host when the stream has passed it.

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>

namespace rdna4::runtime {

// Stores seq to a mapped word, visible to the host (backends/gemma4/kernels_fast.hip, linked by every backend).
void launch_stream_done(hipStream_t stream, volatile std::uint32_t* flag, std::uint32_t seq);

void launch_copy_pinned(hipStream_t stream, void* dst, const void* src, std::size_t bytes);

inline bool stream_sync_mode() {   // MOFU_STREAM_SYNC=1: hipStreamSynchronize, hipStreamQuery and hipMemcpyAsync as before
    static const bool on = [] { const char* v = std::getenv("MOFU_STREAM_SYNC"); return v && *v == '1'; }();
    return on;
}

// Enqueues a copy between device memory and pinned host memory (hipHostMalloc, never pageable) as a kernel. A hipMemcpyAsync
// inside a step makes the queue change engines, which costs more than a small copy itself. Both pointers 16-byte aligned.
inline hipError_t copy_pinned(void* dst, const void* src, std::size_t bytes, hipMemcpyKind kind, hipStream_t s) {
    if (bytes > (std::size_t(5) << 18) || stream_sync_mode()) return hipMemcpyAsync(dst, src, bytes, kind, s);
    launch_copy_pinned(s, dst, src, bytes);
    return hipGetLastError();
}

// One per stream, used by one host thread at a time. The stream's device must be current in every call.
class StreamDone {
public:
    StreamDone() = default;
    StreamDone(const StreamDone&) = delete;
    StreamDone& operator=(const StreamDone&) = delete;
    ~StreamDone() { reset(); }

    void reset() {
        if (event_) (void)hipEventDestroy(event_);
        if (host_) (void)hipHostFree(const_cast<std::uint32_t*>(host_));
        event_ = nullptr;
        host_ = dev_ = nullptr;
        state_ = 0;
        armed_ = false;
    }

    // Submits what the stream holds, without waiting.
    void submit(hipStream_t s) {
        if (!ready() || hipEventRecord(event_, s) != hipSuccess) (void)hipStreamQuery(s);
    }

    // Marks the end of the step and submits it; wait() then waits for everything enqueued before this call.
    void arm(hipStream_t s) {
        armed_ = false;
        if (ready()) {
            launch_stream_done(s, dev_, ++seq_);
            armed_ = hipGetLastError() == hipSuccess && hipEventRecord(event_, s) == hipSuccess;
        }
        if (!armed_) (void)hipStreamQuery(s);
    }

    // Whether wait() would return at once. False also if it has to use hipStreamSynchronize.
    bool passed() const { return armed_ && *host_ == seq_; }
    bool armed() const { return armed_; }

    hipError_t wait(hipStream_t s) {
        if (!armed_) return hipStreamSynchronize(s);
        armed_ = false;
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        for (unsigned spins = 1; *host_ != seq_; ++spins) {
            _mm_pause();
            // A lost device never stores the flag; the synchronize then reports the error.
            if ((spins & 0xfff) == 0 && Clock::now() - start > std::chrono::milliseconds(200)) return hipStreamSynchronize(s);
        }
        _mm_lfence();
        return hipSuccess;
    }

    hipError_t finish(hipStream_t s) {
        arm(s);
        return wait(s);
    }

private:
    bool ready() {
        if (state_ == 0) {
            void *host = nullptr, *dev = nullptr;
            const bool ok = !stream_sync_mode() && hipHostMalloc(&host, 64, hipHostMallocMapped) == hipSuccess &&
                            hipHostGetDevicePointer(&dev, host, 0) == hipSuccess &&
                            hipEventCreateWithFlags(&event_, hipEventDisableTiming) == hipSuccess;
            host_ = static_cast<volatile std::uint32_t*>(host);
            dev_ = static_cast<volatile std::uint32_t*>(dev);
            if (host_) *host_ = 0;
            seq_ = 0;
            if (!ok) (void)hipGetLastError();
            state_ = ok ? 1 : 2;
        }
        return state_ == 1;
    }

    int state_ = 0;   // 0 = not set up yet, 1 = flag, 2 = fall back
    bool armed_ = false;
    std::uint32_t seq_ = 0;
    volatile std::uint32_t* host_ = nullptr;
    volatile std::uint32_t* dev_ = nullptr;
    hipEvent_t event_ = nullptr;
};

} // namespace rdna4::runtime
