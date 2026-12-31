#pragma once
// Where a model load spends its time, as one line on stderr:
//   [mofu] inkling2 load: total 41.2 s (map 0.3 s, weights 6.0 s, pin 9.4 s, experts 21.7 s, init 3.8 s)
// A mark costs a clock read: loaders mark the end of each phase and print once.
#include <chrono>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4 {
class LoadPhases {
public:
    explicit LoadPhases(const char* backend) : backend_(backend) {}
    // The time since the previous mark, or since the start, belongs to `phase`. Phases of the same name add up.
    void mark(const char* phase) {
        const auto now = Clock::now();
        const double seconds = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        for (auto& p : phases_)
            if (std::string_view(p.name) == phase) {
                p.seconds += seconds;
                return;
            }
        phases_.push_back({phase, seconds});
    }
    void print() const {
        std::string parts;
        for (const auto& p : phases_) {
            char part[64];
            std::snprintf(part, sizeof(part), "%s%s %.1f s", parts.empty() ? "" : ", ", p.name, p.seconds);
            parts += part;
        }
        std::fprintf(stderr, "[mofu] %s load: total %.1f s (%s)\n", backend_, std::chrono::duration<double>(last_ - start_).count(),
                     parts.c_str());
    }

private:
    using Clock = std::chrono::steady_clock;
    struct Phase {
        const char* name;
        double seconds;
    };
    const char* backend_;
    Clock::time_point start_ = Clock::now(), last_ = start_;
    std::vector<Phase> phases_;
};
} // namespace rdna4
