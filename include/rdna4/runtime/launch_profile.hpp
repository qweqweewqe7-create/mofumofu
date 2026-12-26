#pragma once
#include <rdna4/runtime/host_objects.hpp>

#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace rdna4::runtime {

// Milliseconds of GPU time by kind of launch. Does nothing unless `on` is set.
class Profile {
public:
    bool on = false;
    void begin(hipStream_t s) {
        if (!on) return;
        used_ = 0;
        marks_.clear();
        marks_.push_back({next(s), ""});
    }
    void mark(hipStream_t s, const char* name) {
        if (on) marks_.push_back({next(s), name});
    }
    void collect() { // The stream has to be idle.
        for (std::size_t i = 1; i < marks_.size(); ++i) {
            float ms = 0;
            if (hipEventElapsedTime(&ms, marks_[i - 1].first, marks_[i].first) != hipSuccess) continue;
            auto& [total, count] = sums_[marks_[i].second];
            total += ms;
            ++count;
        }
        marks_.clear();
    }
    void print(const char* title) {
        if (!on || sums_.empty()) return;
        double all = 0;
        for (const auto& [name, v] : sums_) all += v.first;
        std::fprintf(stderr, "%s: %.2f ms of GPU time\n", title, all);
        for (const auto& [name, v] : sums_) std::fprintf(stderr, "  %-14s %9.3f ms %7llu launches\n", name.c_str(), v.first, (unsigned long long)v.second);
        sums_.clear();
    }
    ~Profile() { for (auto e : events_) (void)hipEventDestroy(e); }

private:
    hipEvent_t next(hipStream_t s) {
        if (used_ == events_.size()) check(hipEventCreate(&events_.emplace_back()), "create an event");
        check(hipEventRecord(events_[used_], s), "record an event");
        return events_[used_++];
    }
    std::vector<hipEvent_t> events_;
    std::size_t used_ = 0;
    std::vector<std::pair<hipEvent_t, const char*>> marks_;
    std::map<std::string, std::pair<double, std::uint64_t>> sums_;
};

} // namespace rdna4::runtime
