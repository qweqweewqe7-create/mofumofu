#pragma once
// Shared KV / recurrent-state prefix caching primitives used by rdna4::generate() and every backend session.
//
// Pure-KV models (Gemma 4 26B/31B, Muse-Glimmer, Generic Dense, DeepSeek V4.1) reuse any committed prefix
// whose sliding-window ring (if any) has not overwritten slots needed at the resume position.
// Hybrid recurrent models (NemoChonk SSM/GDP, QFN GDN+PLE) resume at zero cost on pure appends (keep == pos)
// and restore lightweight host-RAM recurrent checkpoints on backward rewinds (regenerate / edit / cancel).
#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace rdna4 {

inline bool kv_prefix_cache_enabled() noexcept {
    const char* v = std::getenv("MOFU_KV_PREFIX_CACHE");
    return !v || std::string_view(v) != "0";
}

inline std::size_t kv_prefix_max_checkpoints(std::size_t default_slots = 4) noexcept {
    const char* v = std::getenv("MOFU_KV_PREFIX_CHECKPOINTS");
    if (!v || !*v) return default_slots;
    std::size_t n = 0;
    const auto [p, ec] = std::from_chars(v, v + std::strlen(v), n);
    if (ec != std::errc{} || *p) return default_slots;
    return std::min<std::size_t>(n, 16);
}

struct PrefixPlan {
    std::size_t lcp = 0;
    std::size_t max_keep = 0;
};

// Computes the longest common token prefix and caps reuse at prompt.size() - 1 so at least the final
// prompt token always executes to refresh output logits and speculative hidden states.
inline PrefixPlan plan_prefix_reuse(std::span<const std::int32_t> cached,
                                    std::span<const std::int32_t> prompt) noexcept {
    if (cached.empty() || prompt.size() <= 1) return {};
    const auto match = std::ranges::mismatch(cached, prompt);
    const auto lcp = static_cast<std::size_t>(match.in2 - prompt.begin());
    return {lcp, std::min(lcp, prompt.size() - 1)};
}

// True when a sliding-window ring buffer of size `ring_cap` (window `window`) still holds every entry in
// [max(0, keep - window), keep) after positions [0, max_written) were written (including rejected drafts).
inline bool swa_prefix_intact(std::size_t keep, std::size_t max_written,
                              std::size_t window, std::size_t ring_cap) noexcept {
    if (window == 0 || ring_cap == 0 || max_written <= ring_cap) return true;
    const std::size_t t_min = keep > window ? keep - window : 0;
    return max_written <= t_min + ring_cap;
}

// Drop-in token ledger shared across backends: tracks committed tokens, the high-water written position
// (including rejected speculative draft writes), and poison state on failed forwards.
class PrefixLedger {
public:
    void begin_reset() noexcept { poisoned_ = true; }
    void finish_reset() noexcept {
        tokens_.clear();
        max_written_ = 0;
        poisoned_ = false;
    }
    void begin_write(std::size_t count) noexcept {
        poisoned_ = true;
        max_written_ = std::max(max_written_, tokens_.size() + count);
    }
    void commit(std::span<const std::int32_t> ids) {
        tokens_.insert(tokens_.end(), ids.begin(), ids.end());
        max_written_ = std::max(max_written_, tokens_.size());
        poisoned_ = false;
    }
    void commit_one(std::int32_t id) {
        tokens_.push_back(id);
        max_written_ = std::max(max_written_, tokens_.size());
        poisoned_ = false;
    }
    void mark_poisoned() noexcept { poisoned_ = true; }
    void clear_poisoned() noexcept { poisoned_ = false; }

    bool poisoned() const noexcept { return poisoned_; }
    std::size_t size() const noexcept { return tokens_.size(); }
    std::size_t max_written() const noexcept { return max_written_; }
    std::span<const std::int32_t> committed() const noexcept {
        return poisoned_ ? std::span<const std::int32_t>{} : std::span<const std::int32_t>(tokens_);
    }

    bool can_rewind(std::size_t keep, std::size_t swa_window = 0, std::size_t swa_cap = 0) const noexcept {
        if (poisoned_ || keep == 0 || keep > tokens_.size()) return false;
        return swa_prefix_intact(keep, max_written_, swa_window, swa_cap);
    }
    void truncate(std::size_t keep) noexcept {
        if (keep < tokens_.size()) tokens_.resize(keep);
        poisoned_ = false;
    }

private:
    std::vector<std::int32_t> tokens_;
    std::size_t max_written_ = 0;
    bool poisoned_ = false;
};

// Bounded host-RAM store of opaque recurrent-state checkpoints (e.g. SSM/GDP or GDN/PLE) keyed by sequence
// position. Keeps the highest checkpoint <= max_keep ready for instant restore on regen / edit / cancel.
class StateCheckpointStore {
public:
    struct Entry {
        std::size_t pos = 0;
        std::vector<std::byte> blob;
        std::uint64_t tick = 0;
    };

    explicit StateCheckpointStore(std::size_t max_slots = 4) : max_slots_(max_slots) {}

    void set_max_slots(std::size_t n) {
        max_slots_ = n;
        while (entries_.size() > max_slots_) evict_one();
    }
    std::size_t max_slots() const noexcept { return max_slots_; }
    std::size_t size() const noexcept { return entries_.size(); }
    bool empty() const noexcept { return entries_.empty(); }

    void clear() noexcept {
        entries_.clear();
        clock_ = 0;
    }

    // Drop any checkpoint beyond `pos` after rewinding and diverging.
    void prune_after(std::size_t pos) {
        std::erase_if(entries_, [pos](const Entry& e) { return e.pos > pos; });
    }

    void save(std::size_t pos, std::vector<std::byte> blob) {
        if (max_slots_ == 0 || pos == 0 || blob.empty()) return;
        const auto now = ++clock_;
        for (auto& e : entries_) {
            if (e.pos == pos) {
                e.blob = std::move(blob);
                e.tick = now;
                return;
            }
        }
        if (entries_.size() >= max_slots_) evict_one();
        entries_.push_back(Entry{pos, std::move(blob), now});
    }

    // A buffer of `bytes`, taken from the entry save() would evict when the store is full: a fresh one costs page faults.
    std::vector<std::byte> buffer(std::size_t bytes) {
        std::vector<std::byte> out;
        if (max_slots_ && entries_.size() >= max_slots_) {
            const auto victim = pick_victim();
            out = std::move(victim->blob);
            entries_.erase(victim);
        }
        out.resize(bytes);
        return out;
    }

    // Returns the checkpoint with the largest pos <= max_keep, or nullptr if none exists.
    const Entry* find_best(std::size_t max_keep) const noexcept {
        const Entry* best = nullptr;
        for (const auto& e : entries_) {
            if (e.pos <= max_keep && (!best || e.pos > best->pos)) best = &e;
        }
        return best;
    }

private:
    void evict_one() {
        if (!entries_.empty()) entries_.erase(pick_victim());
    }
    std::vector<Entry>::iterator pick_victim() {
        // Prefer retaining the earliest prompt checkpoint when multiple slots exist, evicting the oldest
        // non-minimal entry; otherwise evict LRU.
        auto victim = entries_.begin();
        if (entries_.size() > 2) {
            auto earliest = std::min_element(entries_.begin(), entries_.end(),
                                             [](const Entry& a, const Entry& b) { return a.pos < b.pos; });
            victim = entries_.end();
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (it == earliest) continue;
                if (victim == entries_.end() || it->tick < victim->tick) victim = it;
            }
        } else {
            victim = std::min_element(entries_.begin(), entries_.end(),
                                      [](const Entry& a, const Entry& b) { return a.tick < b.tick; });
        }
        return victim;
    }

    std::size_t max_slots_ = 4;
    std::uint64_t clock_ = 0;
    std::vector<Entry> entries_;
};

} // namespace rdna4
