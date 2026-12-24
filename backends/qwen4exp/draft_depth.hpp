#pragma once
// How many tokens to draft and how many of them to verify, from what the last rounds accepted.
#include <algorithm>
#include <array>
#include <cmath>
#include <span>

namespace qx {
class DraftDepth {
public:
    static constexpr int kMost = 5;
    // Relative times: a step with one token, one more row, one draft, the first draft on top of that.
    struct Costs {
        float step, row, draft, start;
    };
    static constexpr Costs kLayer{7.3f, 1.35f, 1.0f, 0.0f};
    static constexpr Costs kBlock{14.0f, 4.2f, 0.0f, 2.1f}; // A block costs the same however much of it is used.

    explicit DraftDepth(const Costs& costs = kLayer) : c_(costs) { reset(); }

    void reset() {
        hit_.fill(kInitial);
        rest_ = 0;
        shift_ = 0;
        speed_ = 1 / c_.step;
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
        speed_ = most;
        if (!best) rest_ = kRest;
        else if (!c_.draft) best = kMost;
        return std::max(best, 1);
    }
    // Leading drafts worth a row in the verifying step, given the probability the drafter gave each. A row has to bring
    // more tokens than its time does elsewhere. The margin is for the drafts behind a wrong one.
    int worth(std::span<const float> probability) const {
        float alive = 1;
        int n = 0;
        for (const float p : probability) {
            alive *= corrected(p);
            if (!(alive >= std::min(0.9f, kMargin * c_.row * speed_))) break;
            ++n;
        }
        return n;
    }
    // The first `accepted` drafts were right. next_right: so was the one behind them, though nobody verified it. The token
    // that came tells. Drafters overrate themselves in languages they know little of, so their word is not enough.
    void observe(std::span<const float> probability, int accepted, bool next_right) {
        for (int i = 0; i < int(probability.size()) && i <= accepted; ++i) {
            auto& h = hit_[std::size_t(i)];
            const float seen = i < accepted || next_right ? 1.0f : 0.0f;
            shift_ = std::clamp(shift_ + kCorrect * (seen - corrected(probability[std::size_t(i)])), -kMostShift, kMostShift);
            h += kLearn * (seen - h);
        }
    }

private:
    static constexpr float kInitial = 0.7f;
    static constexpr float kLearn = 0.06f;
    static constexpr float kCorrect = 0.2f, kMostShift = 1.0f;
    static constexpr float kMargin = 1.2f;
    static constexpr int kRest = 24;
    // A drafter's probability with its logit moved by what it was off so far.
    float corrected(float p) const {
        if (!(p > 0)) return 0;
        const float odds = p * std::exp(shift_);
        return odds / (odds + 1 - p);
    }
    Costs c_;
    float shift_ = 0, speed_ = 0; // Tokens for a unit of time.
    std::array<float, kMost> hit_{};
    int rest_ = 0;
};
} // namespace qx
