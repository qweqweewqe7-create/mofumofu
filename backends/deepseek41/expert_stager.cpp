#include "expert_stager.hpp"

#include "platform.hpp"

#include <algorithm>

namespace dsv41 {

ExpertStager::~ExpertStager() {
    stop();
    HipDeviceGuard device(device_, std::nothrow);
    if (device.ok()) {
        for (hipEvent_t e : buf_ev_) {
            if (e) (void)hipEventDestroy(e);
        }
    }
}

void ExpertStager::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    ready_cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void ExpertStager::init(int device, size_t max_expert_bytes, int n_buffers, CopyFn copy) {
    device_ = device;
    copy_ = std::move(copy);
    bufs_.resize(static_cast<size_t>(n_buffers));
    buf_ev_.resize(static_cast<size_t>(n_buffers), nullptr);
    buf_state_.assign(static_cast<size_t>(n_buffers), 0);
    for (int i = 0; i < n_buffers; ++i) {
        bufs_[static_cast<size_t>(i)] = std::make_unique<HipPinnedBuffer>();
        bufs_[static_cast<size_t>(i)]->alloc(max_expert_bytes);
        DSV41_HIP_CHECK(hipEventCreateWithFlags(&buf_ev_[static_cast<size_t>(i)], hipEventDisableTiming));
    }
    th_ = std::thread([this]() { worker(); });
}

bool ExpertStager::request(uint32_t layer, uint32_t exp_id, size_t queue_limit, int64_t token) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t queued = epoch_ ? issued_.size() : requests_.size();
        if (stop_ || queued >= std::max(bufs_.size(), queue_limit)) return false;
        requests_.push_back({layer, exp_id, token});
        issued_.push_back(token);
    }
    cv_.notify_one();
    return true;
}

bool ExpertStager::pop_ready(Ready& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ready_.empty()) return false;
    out = ready_.front();
    ready_.pop_front();
    if (!issued_.empty()) issued_.pop_front();
    return true;
}

bool ExpertStager::pop_ready_upto(int64_t cutoff, Ready& out, double* wait_ms, uint64_t* waits) {
    std::unique_lock<std::mutex> lk(mu_);
    if (issued_.empty() || issued_.front() > cutoff) return false;
    // One worker serves requests in order, so the oldest outstanding request is the next ready one.
    if (ready_.empty()) {
        const double t0 = now_sec();
        ready_cv_.wait(lk, [&]() { return stop_ || !ready_.empty(); });
        if (wait_ms) *wait_ms += (now_sec() - t0) * 1000.0;
        if (waits) ++*waits;
        if (ready_.empty()) return false;
    }
    out = ready_.front();
    ready_.pop_front();
    issued_.pop_front();
    return true;
}

void ExpertStager::discard_pending() {
    std::unique_lock<std::mutex> lk(mu_);
    requests_.clear();
    ready_cv_.wait(lk, [&]() { return stop_ || !busy_; });
    for (const Ready& r : ready_) {
        if (r.buf >= 0) buf_state_[static_cast<size_t>(r.buf)] = 0;
    }
    ready_.clear();
    issued_.clear();
}

size_t ExpertStager::outstanding() const {
    std::lock_guard<std::mutex> lk(mu_);
    return issued_.size();
}

void ExpertStager::release(int buf, hipStream_t stream) {
    DSV41_HIP_CHECK(hipEventRecord(buf_ev_[static_cast<size_t>(buf)], stream));
    {
        std::lock_guard<std::mutex> lk(mu_);
        buf_state_[static_cast<size_t>(buf)] = 2;
    }
    cv_.notify_one();
}

void ExpertStager::worker() {
    HipDeviceGuard device(device_, std::nothrow);
    while (true) {
        Request req;
        int buf = -1;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stop_ || !requests_.empty(); });
            if (stop_) return;
            req = requests_.front();
            requests_.pop_front();
            if (!device.ok()) {
                ready_.push_back({req.layer, req.exp_id, -1, nullptr, 0, req.token});
                ready_cv_.notify_all();
                continue;
            }
            busy_ = true;
            // Find a free buffer; a released one is free once its upload has finished.
            while (buf < 0) {
                for (size_t i = 0; i < bufs_.size() && buf < 0; ++i) {
                    if (buf_state_[i] == 0) buf = static_cast<int>(i);
                }
                for (size_t i = 0; i < bufs_.size() && buf < 0; ++i) {
                    if (buf_state_[i] == 2 && hipEventQuery(buf_ev_[i]) == hipSuccess) buf = static_cast<int>(i);
                }
                if (buf < 0) {
                    lk.unlock();
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                    lk.lock();
                    if (stop_) {
                        busy_ = false;
                        ready_cv_.notify_all();
                        return;
                    }
                }
            }
            buf_state_[static_cast<size_t>(buf)] = 1;
        }
        auto* dst = static_cast<uint8_t*>(bufs_[static_cast<size_t>(buf)]->data());
        size_t n = 0;
        const uint8_t* const host = copy_(req.layer, req.exp_id, dst, &n);
        std::lock_guard<std::mutex> lk(mu_);
        busy_ = false;
        if (host) {
            ready_.push_back({req.layer, req.exp_id, buf, host, n, req.token});
        } else {
            buf_state_[static_cast<size_t>(buf)] = 0;
            ready_.push_back({req.layer, req.exp_id, -1, nullptr, 0, req.token});
        }
        ready_cv_.notify_all();
    }
}

} // namespace dsv41
