#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace rdna4::calibration {
using Clock = std::chrono::steady_clock;
using Job = std::function<void(unsigned)>;
constexpr int kWarmup = 1, kSamples = 5;

// Persistent worker pool: one generation per run(), main thread waits for all workers.
class Pool {
  std::mutex m_;
  std::condition_variable go_, done_;
  std::vector<std::thread> ts_;
  const Job* job_ = nullptr;
  unsigned gen_ = 0;
  std::size_t pending_ = 0;
  bool stop_ = false;
  std::exception_ptr err_;

  void loop(unsigned id) {
    unsigned seen = 0;
    for (;;) {
      const Job* f;
      {
        std::unique_lock l(m_);
        go_.wait(l, [&] { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
        f = job_;
      }
      std::exception_ptr e;
      try { (*f)(id); } catch (...) { e = std::current_exception(); }
      std::lock_guard l(m_);
      if (e && !err_) err_ = e;
      if (--pending_ == 0) done_.notify_one();
    }
  }

 public:
  // Separate from construction so the destructor always joins partially started pools.
  void start(unsigned n) {
    for (unsigned i = 0; i < n; ++i) ts_.emplace_back([this, i] { loop(i); });
  }
  ~Pool() {
    { std::lock_guard l(m_); stop_ = true; }
    go_.notify_all();
    for (auto& t : ts_) t.join();
  }
  void run(const Job& f) {
    std::unique_lock l(m_);
    job_ = &f;
    pending_ = ts_.size();
    err_ = nullptr;
    ++gen_;
    go_.notify_all();
    done_.wait(l, [&] { return pending_ == 0; });
    if (err_) std::rethrow_exception(err_);
  }
};

inline double median_seconds(Pool& p, const Job& job) {
  std::vector<double> t;
  for (int s = 0; s < kWarmup + kSamples; ++s) {
    const auto t0 = Clock::now();
    p.run(job);
    const auto t1 = Clock::now();
    if (s >= kWarmup) t.push_back(std::chrono::duration<double>(t1 - t0).count());
  }
  std::sort(t.begin(), t.end());
  if (t[t.size() / 2] <= 0.0) throw std::runtime_error("calibration: timer resolution failure");
  return t[t.size() / 2];
}
} // namespace rdna4::calibration
