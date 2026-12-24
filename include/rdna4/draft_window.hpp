#pragma once
#include <algorithm>
#include <array>
#include <span>

namespace rdna4::detail {
// Relative round costs (including draft) from short-context RDNA4 profiles.
// Muse shares weights in groups of four.
// Compare all widths: a cost jump at a tile boundary may pay off several rows later.
class DraftWindow {
    struct Bin { float hits = 0, trials = 0; };
    std::array<Bin, 10> stats_{};
    static unsigned bin(float p) { return std::min(9u, unsigned(p * 10)); }
    unsigned remaining_ = 0;
public:
    // Keep a short burst of full blocks after a fully useful 4-row block.
    // Falling back after three short matches avoids oscillation on a single miss.
    bool wide() const { return remaining_ != 0; }
    void advance(unsigned accepted) {
        if (accepted >= 3) remaining_ = 3;
        else if (remaining_) --remaining_;
    }
    unsigned choose(std::span<const float> probs) const {
        constexpr float cost[] = {28, 30, 31, 32, 39, 40, 41, 42};
        float expected = 1, survival = 1, best = 1 / cost[0];
        unsigned rows = 1;
        for (unsigned i = 1; i <= 7 && i <= probs.size(); ++i) {
            const float p = probs[i - 1];
            if (!(p > 0 && p <= 1)) break;
            const auto& s = stats_[bin(p)];
            survival *= (s.hits + 16 * p) / (s.trials + 16);
            expected += survival;
            if (expected / cost[i] > best) {
                rows = i + 1;
                best = expected / cost[i];
            }
        }
        return rows;
    }
    // Later proposals after the first rejection have no observed target outcome.
    void observe(std::span<const float> verified, unsigned accepted) {
        for (unsigned i = 0; i < verified.size() && i <= accepted; ++i) {
            const float p = verified[i];
            if (!(p >= 0 && p <= 1)) continue;
            auto& s = stats_[bin(p)];
            s.hits = s.hits * 0.97f + (i < accepted);
            s.trials = s.trials * 0.97f + 1;
        }
    }
};
} // namespace rdna4::detail
