#pragma once
// Copies experts from RAM to GPU slots while steps run. Between two steps the caller hands over what expert_use.hpp picked; a
// thread of its own packs and sends it, and an expert counts as resident once its copy has landed.
#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <hip/hip_runtime.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace nc {

class ExpertMover {
public:
    struct Copy {
        int expert, gpu, slot;
        void* to;
        // An immutable page-locked record can be sent without a staging copy.
        const std::uint8_t* pinned;
        std::size_t payload;
    };
    // pack(expert, staging) runs on the thread. staging: `places` pieces of `bytes` in pinned memory.
    ExpertMover(std::array<int, 2> devices, std::uint8_t* staging, std::size_t bytes, int places, std::function<void(int, std::uint8_t*)> pack)
        : devices_(devices), staging_(staging), bytes_(bytes), pack_(std::move(pack)) {
        for (int i = 0; i < places; ++i) free_.push_back(i);
        done_.resize(std::size_t(places));
        thread_ = std::thread([this] { run(); });
    }
    ~ExpertMover() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_one();
        thread_.join();
        for (int g = 0; g < 2; ++g)
            if (stream_[g] && hipSetDevice(devices_[g]) == hipSuccess) {
                (void)hipStreamSynchronize(stream_[g]);
                (void)hipStreamDestroy(stream_[g]);
            }
        for (auto e : done_)
            if (e) (void)hipEventDestroy(e);
    }
    ExpertMover(const ExpertMover&) = delete;
    ExpertMover& operator=(const ExpertMover&) = delete;

    int room() const { return int(free_.size()); }
    // Nobody may read the slot any more.
    void add(const Copy& copy) {
        if (!copy.payload || copy.payload > bytes_) throw std::logic_error("expert payload exceeds slot");
        const int place = free_.back();
        free_.pop_back();
        flying_.push_back({copy, place});
        std::lock_guard lock(mutex_);
        queue_.push_back({copy, place});
    }
    void start() { wake_.notify_one(); }
    // Calls landed(copy) for what is in VRAM now. Throws if a copy failed; then no further ones land.
    template <class F>
    void collect(F&& landed) {
        if (flying_.empty()) return;
        std::size_t sent;
        {
            std::lock_guard lock(mutex_);
            if (error_) std::rethrow_exception(error_);
            sent = sent_;
        }
        // The copies of a GPU land in order.
        bool open[2] = {true, true};
        std::size_t kept = 0;
        for (std::size_t i = 0; i < flying_.size(); ++i) {
            const auto item = flying_[i];
            const int g = item.copy.gpu;
            if (open[g] && i < sent) {
                const auto status = hipEventQuery(done_[std::size_t(item.place)]);
                if (status != hipSuccess && status != hipErrorNotReady) throw std::runtime_error("copying an expert failed");
                open[g] = status == hipSuccess;
            } else open[g] = false;
            if (open[g]) {
                landed(item.copy);
                free_.push_back(item.place);
                std::lock_guard lock(mutex_);
                --sent_;
            } else flying_[kept++] = item;
        }
        flying_.resize(kept);
    }

private:
    struct Item {
        Copy copy;
        int place;
    };
    static void check(hipError_t e) {
        if (e != hipSuccess) throw std::runtime_error(std::string("copying an expert: ") + hipGetErrorString(e));
    }
    void run() {
        for (;;) {
            Item item;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                if (stop_) return;
                item = queue_.front();
                queue_.pop_front();
            }
            try {
                const auto* from = item.copy.pinned;
                if (!from) {
                    auto* scratch = staging_ + std::size_t(item.place) * bytes_;
                    pack_(item.copy.expert, scratch);
                    from = scratch;
                }
                const int g = item.copy.gpu;
                check(hipSetDevice(devices_[g]));
                if (!stream_[g]) check(hipStreamCreateWithFlags(&stream_[g], hipStreamNonBlocking));
                // An event belongs to the device it was made on.
                auto& done = done_[std::size_t(item.place)];
                if (done) check(hipEventDestroy(done)), done = nullptr;
                check(hipEventCreateWithFlags(&done, hipEventDisableTiming));
                check(hipMemcpyAsync(item.copy.to, from, item.copy.payload, hipMemcpyHostToDevice, stream_[g]));
                check(hipEventRecord(done, stream_[g]));
                std::lock_guard lock(mutex_);
                ++sent_;
            } catch (...) {
                std::lock_guard lock(mutex_);
                error_ = std::current_exception();
                return;
            }
        }
    }

    std::array<int, 2> devices_;
    std::uint8_t* staging_;
    std::size_t bytes_;
    std::function<void(int, std::uint8_t*)> pack_;
    hipStream_t stream_[2]{};
    std::vector<int> free_;        // Of the caller's thread, like flying_.
    std::vector<Item> flying_;     // In the order of add().
    std::vector<hipEvent_t> done_; // By place.
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Item> queue_;
    std::size_t sent_ = 0; // How many of flying_, from the front, have their copy enqueued.
    bool stop_ = false;
    std::exception_ptr error_;
    std::thread thread_;
};
} // namespace nc
