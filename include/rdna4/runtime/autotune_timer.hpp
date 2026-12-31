// Timings for select_kernel (autotuner.hpp): one kernel over the weights of each layer in turn. A matrix that stays in
// the L2 cache from the call before looks faster than it is in a forward pass. Header only; the HIP part needs a HIP
// compile, the rest does not.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#define RDNA4_AUTOTUNE_HIP 1
#endif

namespace rdna4::runtime {

// launch(layers[0]), launch(layers[1]), ... for `warmup` untimed passes and `timed` timed ones. A sample is a pass over
// all layers divided by their number: microseconds of one call, including what launch does around the kernel.
// timer.start() and timer.stop_us(): microseconds since start, NaN if they could not be measured.
template <class Timer, class Launch>
std::vector<double> cycle_layers(std::span<const void* const> layers, unsigned warmup, unsigned timed, Timer& timer, Launch&& launch) {
    std::vector<double> samples;
    if (layers.empty()) return samples;
    for (unsigned pass = 0; pass < warmup; ++pass)
        for (const void* w : layers) launch(w);
    samples.reserve(timed);
    for (unsigned pass = 0; pass < timed; ++pass) {
        timer.start();
        for (const void* w : layers) launch(w);
        samples.push_back(timer.stop_us() / double(layers.size()));
    }
    return samples;
}

// At most `most` of the layers, evenly spaced from the first to the last: enough weights to leave the caches behind,
// in a fraction of the time all of them take.
inline std::vector<const void*> spread_layers(std::span<const void* const> layers, std::size_t most) {
    if (layers.size() <= most || most < 2) return {layers.begin(), layers.begin() + std::ptrdiff_t(std::min(layers.size(), std::max<std::size_t>(most, 1)))};
    std::vector<const void*> out;
    out.reserve(most);
    for (std::size_t i = 0; i < most; ++i) out.push_back(layers[i * (layers.size() - 1) / (most - 1)]);
    return out;
}

// Wall time of synchronous work: CPU kernels, and tests.
struct HostTimer {
    std::chrono::steady_clock::time_point at;
    void start() { at = std::chrono::steady_clock::now(); }
    double stop_us() const { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - at).count(); }
};

template <class Launch>
std::vector<double> time_layers_host(std::span<const void* const> layers, unsigned warmup, unsigned timed, Launch&& launch) {
    HostTimer timer;
    return cycle_layers(layers, warmup, timed, timer, launch);
}

#ifdef RDNA4_AUTOTUNE_HIP
// Events on the stream: the time the GPU spends between them, whatever the host does meanwhile.
class HipEventTimer {
public:
    explicit HipEventTimer(hipStream_t stream) : stream_(stream) {
        ok_ = hipEventCreate(&start_) == hipSuccess && hipEventCreate(&stop_) == hipSuccess;
    }
    ~HipEventTimer() {
        if (start_) (void)hipEventDestroy(start_);
        if (stop_) (void)hipEventDestroy(stop_);
    }
    HipEventTimer(const HipEventTimer&) = delete;
    HipEventTimer& operator=(const HipEventTimer&) = delete;
    void start() { ok_ = ok_ && hipEventRecord(start_, stream_) == hipSuccess; }
    double stop_us() {
        float ms = 0;
        ok_ = ok_ && hipEventRecord(stop_, stream_) == hipSuccess && hipEventSynchronize(stop_) == hipSuccess &&
              hipEventElapsedTime(&ms, start_, stop_) == hipSuccess;
        return ok_ ? double(ms) * 1000.0 : std::numeric_limits<double>::quiet_NaN();
    }

private:
    hipStream_t stream_;
    hipEvent_t start_{}, stop_{};
    bool ok_{};
};

// launch(weights) enqueues on `stream`: activation conversion, the kernel and any reduction after it.
template <class Launch>
std::vector<double> time_layers_hip(hipStream_t stream, std::span<const void* const> layers, unsigned warmup, unsigned timed,
                                    Launch&& launch) {
    HipEventTimer timer(stream);
    return cycle_layers(layers, warmup, timed, timer, launch);
}
#endif
} // namespace rdna4::runtime
