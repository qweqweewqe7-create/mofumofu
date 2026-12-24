#pragma once

#include "cpu_pool.hpp"
#include "hip_common.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace dsv41 {

// Streams routed experts from host memory (the GGUF mmap view) to the GPU during large prefill,
// without registering that memory: copy threads fill a small portable pinned host ring, one async H2D
// copy per group moves it into a device ring, and the caller's kernels for the group run behind it.
//
// Ring slots hold whole groups (up to `group` experts, contiguous). One event per group and direction
// (sparse event records): the host slot is refilled once its H2D copy has finished, the device slot
// once the compute stream has finished the group that used it.
class PrefillStreamer {
public:
    struct Config {
        int device = 0;
        size_t group_bytes = 0;   // capacity of one ring slot (group)
        int host_slots = 2;       // pinned host ring = host_slots * group_bytes
        int device_slots = 4;     // device ring = device_slots * group_bytes (memory owned by the caller)
        int group = 4;            // max experts per group
        int copy_threads = 4;     // memcpy threads, including the dispatcher
        // Sources are registered host memory (hipHostRegister): copy them to the device ring directly,
        // without the pinned host ring and its memcpy threads.
        bool direct = false;
    };
    struct Source {
        const uint8_t* src[3];
        size_t bytes[3];
        int routes;
        // True when src[0] points to a contiguous [gate|up|down] block in pinned host memory
        // (e.g. Windows Tier-2 pool): DMA directly to the device ring without host memcpy.
        bool pinned = false;
    };
    struct Plan {
        std::vector<int> group_first;          // expert index starting each group (+ end)
        std::vector<const uint8_t*> device;    // device address of each expert's [gate|up|down]
    };
    struct Stats {
        uint64_t bytes = 0;
        size_t experts = 0;
        size_t groups = 0;
        double copy_ms = 0;     // host memcpy into the pinned ring
        double host_wait_ms = 0; // dispatcher waiting for a host slot (H2D still running)
        double wall_ms = 0;     // dispatcher wall time
        // Ring groups by source kind (direct mode counts registered sources as pinned), hipMemcpyAsync
        // calls, and bytes copied from pinned sources vs through the staging ring.
        size_t groups_all_pinned = 0, groups_all_staged = 0, groups_mixed = 0;
        size_t h2d_calls = 0;
        uint64_t pinned_bytes = 0, staged_bytes = 0;
    };
    using LaunchFn = std::function<void(int group, int first, int count)>;

    PrefillStreamer() = default;
    ~PrefillStreamer();
    PrefillStreamer(const PrefillStreamer&) = delete;
    PrefillStreamer& operator=(const PrefillStreamer&) = delete;

    static size_t device_bytes(const Config& cfg) { return cfg.group_bytes * cfg.device_slots; }
    void init(const Config& cfg, uint8_t* device_ring, hipStream_t compute);
    bool ready() const { return device_ring_ != nullptr; }
    // Call between jobs (sources registered after init).
    void set_direct(bool direct) { cfg_.direct = direct; }
    bool direct() const { return cfg_.direct; }

    // Groups experts in order (each group within the slot capacity, `group` experts and route_cap routes)
    // and assigns ring addresses. Deterministic for a given input.
    Plan plan(const std::vector<Source>& sources, int route_cap) const;

    // Starts the dispatcher: copies, uploads and calls launch(group, first, count) for each group in
    // order from the dispatcher thread (HIP device set), with the compute stream waiting for the upload.
    void start(std::vector<Source> sources, Plan plan, LaunchFn launch);
    // Waits for the dispatcher; all work is queued on the compute stream when this returns.
    Stats finish();

private:
    void dispatch();

    Config cfg_{};
    uint8_t* device_ring_ = nullptr;
    hipStream_t compute_ = nullptr;
    hipStream_t copy_ = nullptr;
    HipPinnedBuffer host_ring_;
    std::vector<hipEvent_t> uploaded_, consumed_;
    std::vector<uint8_t> upload_pending_, consume_pending_;
    // Windows A/B toggles (read once in init, default off = existing behavior):
    // DSV41_WIN_PF_COALESCE=1: one H2D per contiguous run of a mixed group instead of one per expert.
    // DSV41_WIN_PF_KICK=copy|both: hipStreamQuery(copy_) after each upload event (+ compute_ after consumed_).
    // DSV41_WIN_PF_SPLIT_EVENTS=1: uploaded_[host slot] only guards staging-buffer reuse (recorded only for
    // groups with staged experts); the compute stream waits on group_uploaded_[device slot] instead.
    enum class Kick : uint8_t { Off, Copy, Both };
    bool coalesce_ = false;
    Kick kick_ = Kick::Off;
    bool split_events_ = false;
    std::vector<hipEvent_t> group_uploaded_;
    // hipMemcpyAsync on copy_ with h2d_calls accounting.
    void upload(uint8_t* dst, const uint8_t* src, size_t bytes);
    std::unique_ptr<CpuPool> pool_;

    std::vector<Source> sources_;
    Plan plan_;
    LaunchFn launch_;
    Stats stats_;
    std::exception_ptr error_;

    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool job_ = false, done_ = true, stop_ = false;
};

} // namespace dsv41
