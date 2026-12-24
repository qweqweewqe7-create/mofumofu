#pragma once

#include "hip_common.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace dsv41 {

// Background copier for dynamic VRAM expert promotion.
// A worker thread copies an expert's [gate|up|down] bytes from host memory (mmap view) into one of
// a few pinned staging buffers. The engine's main thread later uploads a ready buffer with an
// async H2D copy on its own stream and hands the buffer back with release(), which records an
// event; the worker reuses that buffer only after the event has completed.
class ExpertStager {
public:
    // Returns where the expert's bytes are: dst, after filling it, or memory registered with this device that already holds
    // them. nullptr if the expert cannot be read.
    using CopyFn = std::function<const uint8_t*(uint32_t layer, uint32_t exp_id, uint8_t* dst, size_t* nbytes)>;

    struct Ready {
        uint32_t layer = 0;
        uint32_t exp_id = 0;
        int buf = -1;
        const uint8_t* host = nullptr;
        size_t nbytes = 0;
        int64_t token = 0;  // epoch token of the request (EngineOptions::placement_publish TokenEpoch)
    };

    ExpertStager() = default;
    ~ExpertStager();
    ExpertStager(const ExpertStager&) = delete;
    ExpertStager& operator=(const ExpertStager&) = delete;

    void init(int device, size_t max_expert_bytes, int n_buffers, CopyFn copy);
    void stop();
    // Queues a request; returns false when the queue already holds max(n_buffers, queue_limit)
    // requests. Requests beyond n_buffers wait for a buffer. In epoch mode the limit counts every request
    // not yet consumed by pop (queued, being copied or ready), which depends only on the caller's history.
    bool request(uint32_t layer, uint32_t exp_id, size_t queue_limit = 0, int64_t token = 0);
    // Async: the oldest ready buffer, if any (depends on the worker's timing).
    bool pop_ready(Ready& out);
    // Epoch mode: the oldest outstanding request if its token is <= cutoff, waiting for the worker when it is
    // not ready yet (wait time added to *wait_ms, ++*waits). False when the oldest request is newer than cutoff
    // or none is outstanding. Same requests and cutoffs -> same results, whatever the worker's timing.
    bool pop_ready_upto(int64_t cutoff, Ready& out, double* wait_ms = nullptr, uint64_t* waits = nullptr);
    // Drops every outstanding request (waits for a copy in progress); their buffers become free at once
    // (none of them was uploaded). Used by Dsv41Engine::reset(KvAndScores / Full).
    void discard_pending();
    void set_epoch(bool on) { epoch_ = on; }
    size_t outstanding() const;
    // Gives a buffer back; it becomes reusable once all work queued on `stream` so far is done.
    void release(int buf, hipStream_t stream);

private:
    void worker();

    int device_ = -1;
    CopyFn copy_;
    std::vector<std::unique_ptr<HipPinnedBuffer>> bufs_;
    std::vector<hipEvent_t> buf_ev_;
    std::vector<int> buf_state_; // 0 free, 1 filling/ready, 2 released (pending event)
    struct Request {
        uint32_t layer = 0;
        uint32_t exp_id = 0;
        int64_t token = 0;
    };
    std::deque<Request> requests_;
    std::deque<Ready> ready_;
    std::deque<int64_t> issued_;  // tokens of requests not yet popped (queued, being copied or ready), FIFO
    bool busy_ = false;           // the worker is copying a request (it is in neither requests_ nor ready_)
    bool epoch_ = false;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable ready_cv_;  // a request became ready, or the worker went idle
    std::thread th_;
    bool stop_ = false;
};

} // namespace dsv41
