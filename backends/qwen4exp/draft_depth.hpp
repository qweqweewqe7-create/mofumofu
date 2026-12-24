#pragma once
// How many tokens to draft and how many of them to verify, from what the last rounds accepted.
#include <algorithm>
#include <array>
#include <span>

namespace qx {
class DraftDepth {
public:
    static constexpr int kMost = 5;
    // Relative times: a step with one token, one more row, one draft, the first draft on top of that. least: the chance
    // that makes a draft worth its row.
    struct Costs {
        float step, row, draft, start, least;
    };
    static constexpr Costs kLayer{7.3f, 1.35f, 1.0f, 0.0f, 0.25f};
    static constexpr Costs kBlock{14.0f, 4.2f, 0.0f, 2.1f, 0.5f}; // A block costs the same however much of it is used.

    explicit DraftDepth(const Costs& costs = kLayer) : c_(costs) { reset(); }

    void reset() {
        hit_.fill(kInitial);
        rest_ = 0;
    }
    // A branch still shares some text. Discard the pause and reduce the influence of the abandoned suffix.
    void rewind() {
        for (auto& h : hit_) h = (h + kInitial) * 0.5f;
        rest_ = 0;
    }

    // Drafts that promise the most tokens for the time of a round. 0: decode plainly for now.
    int depth() {
        if (rest_ > 0) return --rest_, 0;
        int best = 0;
        float most = 1 / c_.step, tokens = 1, time = c_.step + c_.start, alive = 1;
        for (int n = 1; n <= kMost; ++n) {
            const float reached = alive;
            alive *= hit_[std::size_t(n - 1)];
            tokens += alive;
            time += c_.draft + c_.row * std::min(1.0f, 1.2f * reached * std::min(1.0f, hit_[std::size_t(n - 1)] + 0.25f));
            if (tokens / time > most) most = tokens / time, best = n;
        }
        if (!best) rest_ = kRest;
        else if (!c_.draft) best = kMost;
        return std::max(best, 1);
    }
    // Leading drafts worth a row in the verifying step, given the probability the drafter gave each.
    int worth(std::span<const float> probability) const {
        float alive = 1;
        int n = 0;
        for (const float p : probability) {
            alive *= p;
            if (!(alive >= c_.least)) break;
            ++n;
        }
        return n;
    }
    // Of `verified` drafts the first `accepted` were right. The draft behind them counts with its own probability.
    void observe(std::span<const float> probability, int verified, int accepted) {
        for (int i = 0; i < int(probability.size()) && i <= accepted; ++i) {
            auto& h = hit_[std::size_t(i)];
            const float seen = i < accepted ? 1.0f : i < verified ? 0.0f : probability[std::size_t(i)];
            h += kLearn * (seen - h);
        }
    }

private:
    static constexpr float kInitial = 0.7f;
    static constexpr float kLearn = 0.06f;
    static constexpr int kRest = 24;
    Costs c_;
    std::array<float, kMost> hit_{};
    int rest_ = 0;
};
} // namespace qx
