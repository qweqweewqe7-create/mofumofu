#pragma once
#include <algorithm>

namespace rdna4::detail {
// Stops drafting while the measured speculative rounds are slower per token than plain decoding, and tries again after
// a pause. Judges time only, so it needs no knowledge of the text: prose the drafter cannot follow stops it, and code or
// repetition brings it back at the next trial. The pause doubles while trials keep failing.
class DraftPacer {
    static constexpr double kDecay = 0.95;      // about the last 20 rounds
    static constexpr unsigned kTrial = 16;      // speculative rounds before a first judgement
    static constexpr unsigned kRetrial = 8;     // and after a pause
    static constexpr unsigned kPause = 16, kLongPause = 64;
    double tokens_ = 0, ms_ = 0, plain_ms_ = 0;
    unsigned rounds_ = 0, need_ = kTrial, left_ = 0, pause_ = kPause;
    bool drafted_ = false; // the round before drafted for this one
public:
    // Whether the round under way should draft for the next one.
    bool drafting() const { return left_ == 0; }
    // A finished round of `rows` verified rows: `ms` for the whole round, `draft_ms` of it for drafting the next block.
    void round(unsigned rows, unsigned produced, double ms, double draft_ms) {
        const bool drafts_next = drafting();
        if (rows == 1) {
            const double plain = ms - (drafts_next ? draft_ms : 0);
            plain_ms_ = plain_ms_ > 0 ? 0.9 * plain_ms_ + 0.1 * plain : plain;
        }
        if (!drafts_next) {
            drafted_ = false;
            --left_;
            return;
        }
        // The round that ends a pause pays for a draft it did not use.
        if (drafted_) {
            tokens_ = tokens_ * kDecay + produced;
            ms_ = ms_ * kDecay + ms;
            ++rounds_;
        }
        drafted_ = true;
        if (rounds_ < need_ || plain_ms_ <= 0) return;
        if (ms_ <= plain_ms_ * tokens_) {
            if (rounds_ >= need_ + kTrial) pause_ = kPause;
            return;
        }
        left_ = pause_;
        pause_ = std::min(2 * pause_, kLongPause);
        need_ = kRetrial;
        forget();
    }
    // A new sequence: the plain round's time still holds, the text does not.
    void restart() {
        forget();
        left_ = 0;
        pause_ = kPause;
        need_ = kTrial;
    }
private:
    void forget() {
        tokens_ = ms_ = 0;
        rounds_ = 0;
        drafted_ = false;
    }
};
} // namespace rdna4::detail
