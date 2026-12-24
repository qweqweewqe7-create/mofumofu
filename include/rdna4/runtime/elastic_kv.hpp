#pragma once
// Grow-on-demand KV cache that lends its unused VRAM to routed experts. Backend-agnostic arithmetic, no device calls.
//
// One fixed arena, allocated once:
//
//   0                kv_bytes(cap)            kv_bytes(max_cap)                arena_bytes()
//   [ KV at `cap` ...|  free  | borrowed experts  | pinned experts of the same layers ]
//
// Experts are ranked: rank 0 is the last one to leave VRAM. Records are stored top-down (rank r + 1 sits directly
// below rank r), so KV growth always reclaims the highest ranks first and never moves a surviving record.
// Every borrowed expert must also have a host copy; eviction then only updates the expert table.
//
// The KV arrays keep their dense [heads][cap][row] layout at every capacity, so kernels need only the new base
// pointers and stride. Growth repacks the live rows in place with the copies from repack().
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rdna4::runtime {

struct ElasticKvArray {
    unsigned heads = 0;
    std::uint64_t row_bytes = 0; // bytes per token and head
};

struct ElasticKvSpec {
    std::vector<ElasticKvArray> arrays; // arena order
    unsigned max_cap = 0;               // tokens
    unsigned step = 32768;              // tokens per tier
    std::uint64_t expert_bytes = 0;     // one record; keep it a multiple of `alignment` to align every record
    std::size_t experts = 0;            // all routed experts of the model
    std::size_t pinned = 0;             // experts resident even at max_cap (ranks [0, pinned))
    std::uint64_t alignment = 256;
};

struct ElasticKvCopy {
    std::uint64_t dst = 0, src = 0, bytes = 0;
};

class ElasticKvPlan {
public:
    explicit ElasticKvPlan(ElasticKvSpec spec) : spec_(std::move(spec)) {
        if (!spec_.max_cap || !spec_.step || !spec_.expert_bytes || !spec_.alignment || spec_.pinned > spec_.experts)
            throw std::invalid_argument("invalid elastic KV geometry");
        // The last tier absorbs a remainder below half a step. This also bounds the copy count of repack().
        for (std::uint64_t t = spec_.step; t + spec_.step / 2 < spec_.max_cap; t += spec_.step)
            tiers_.push_back(unsigned(t));
        tiers_.push_back(spec_.max_cap);
        // The largest tier that keeps as many experts as the smallest one.
        const std::size_t most = resident_at(tiers_.front());
        initial_cap_ = tiers_.front();
        for (unsigned t : tiers_)
            if (resident_at(t) == most) initial_cap_ = t;
    }

    const ElasticKvSpec& spec() const { return spec_; }
    const std::vector<unsigned>& tiers() const { return tiers_; }
    unsigned initial_cap() const { return initial_cap_; }
    unsigned max_cap() const { return spec_.max_cap; }
    // False when nothing can be borrowed: callers keep their static allocation.
    bool enabled() const { return peak() > spec_.pinned; }
    std::size_t peak() const { return resident_at(initial_cap_); }

    unsigned tier_for(std::uint64_t needed) const {
        if (needed > spec_.max_cap) throw std::out_of_range("KV position exceeds the elastic capacity");
        return *std::lower_bound(tiers_.begin(), tiers_.end(), unsigned(needed));
    }

    // Offset of array `i` at capacity `cap`; i == arrays.size() gives the end of the KV region.
    std::uint64_t array_offset(std::size_t i, unsigned cap) const {
        std::uint64_t at = 0;
        for (std::size_t j = 0; j < i; ++j) {
            const auto& a = spec_.arrays[j];
            const std::uint64_t bytes = std::uint64_t(a.heads) * cap * a.row_bytes;
            at += (bytes + spec_.alignment - 1) / spec_.alignment * spec_.alignment;
        }
        return at;
    }
    std::uint64_t kv_bytes(unsigned cap) const { return array_offset(spec_.arrays.size(), cap); }

    std::size_t resident_at(unsigned cap) const {
        const std::uint64_t room = kv_bytes(spec_.max_cap) - kv_bytes(cap);
        return spec_.pinned + std::size_t(std::min<std::uint64_t>(room / spec_.expert_bytes,
                                                                  spec_.experts - spec_.pinned));
    }

    // Pinned ranks end above kv_bytes(max_cap), borrowed ranks below it.
    std::uint64_t record_offset(std::size_t rank) const {
        const std::uint64_t kv = kv_bytes(spec_.max_cap);
        return rank < spec_.pinned ? kv + std::uint64_t(spec_.pinned - rank - 1) * spec_.expert_bytes
                                   : kv - std::uint64_t(rank - spec_.pinned + 1) * spec_.expert_bytes;
    }
    // Arena holding the KV region and the records of ranks >= first_rank.
    std::uint64_t arena_bytes(std::size_t first_rank) const {
        return kv_bytes(spec_.max_cap) + std::uint64_t(spec_.pinned - std::min(first_rank, spec_.pinned)) *
                                             spec_.expert_bytes;
    }

    // In-place stride expansion of the first `live` rows of every head. Run the copies in the returned order, each
    // finishing before the next starts. No copy overlaps itself, and none overwrites a row that is still to be read:
    // runs go from the last to the first, and a run that overlaps its own target is split and moved back to front.
    std::vector<ElasticKvCopy> repack(unsigned from, unsigned to, unsigned live) const {
        if (from > to || to > spec_.max_cap || live > from) throw std::invalid_argument("invalid elastic KV repack");
        std::vector<ElasticKvCopy> copies;
        for (std::size_t i = spec_.arrays.size(); i-- > 0;) {
            const auto& a = spec_.arrays[i];
            const std::uint64_t bytes = live * a.row_bytes;
            for (unsigned h = a.heads; h-- > 0;) {
                const std::uint64_t src = array_offset(i, from) + std::uint64_t(h) * from * a.row_bytes;
                const std::uint64_t dst = array_offset(i, to) + std::uint64_t(h) * to * a.row_bytes;
                if (src == dst) continue;
                for (std::uint64_t end = bytes; end;) {
                    const std::uint64_t n = std::min(end, dst - src);
                    end -= n;
                    copies.push_back({dst + end, src + end, n});
                }
            }
        }
        return copies;
    }

private:
    ElasticKvSpec spec_;
    std::vector<unsigned> tiers_;
    unsigned initial_cap_ = 0;
};

struct ElasticKvMove {
    unsigned from_cap = 0, to_cap = 0;
    std::size_t from_resident = 0, to_resident = 0;
    // Growth evicts ranks [to_resident, from_resident), restoration re-uploads ranks [from_resident, to_resident).
    std::vector<std::size_t> evicted() const { // highest rank first
        std::vector<std::size_t> ranks;
        for (std::size_t r = from_resident; r > to_resident; --r) ranks.push_back(r - 1);
        return ranks;
    }
};

// Current capacity. It only grows between resets.
// Failure handling: grow_to() commits before the caller touches the arena, and reset() is called after the caller
// restored it. If either device sequence fails, the next pending_reset() still covers every overwritten record.
class ElasticKvTracker {
public:
    explicit ElasticKvTracker(ElasticKvPlan plan) : plan_(std::move(plan)), cap_(plan_.initial_cap()) {}

    const ElasticKvPlan& plan() const { return plan_; }
    unsigned cap() const { return cap_; }
    std::size_t resident() const { return plan_.resident_at(cap_); }

    // `needed` is an exclusive token position. Empty when the current capacity already covers it.
    std::optional<ElasticKvMove> grow_to(std::uint64_t needed) {
        if (needed <= cap_) return std::nullopt;
        const auto m = move_to(plan_.tier_for(needed));
        cap_ = m.to_cap;
        return m;
    }
    std::optional<ElasticKvMove> pending_reset() const {
        if (cap_ == plan_.initial_cap()) return std::nullopt;
        return move_to(plan_.initial_cap());
    }
    void reset() { cap_ = plan_.initial_cap(); }

private:
    ElasticKvMove move_to(unsigned cap) const { return {cap_, cap, resident(), plan_.resident_at(cap)}; }

    ElasticKvPlan plan_;
    unsigned cap_;
};

} // namespace rdna4::runtime
