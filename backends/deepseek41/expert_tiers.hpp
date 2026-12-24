#pragma once

// GPU-independent placement and promotion policy for VRAM expert caches ("tiers").
// Single GPU and split mode use one tier per layer; expert mode uses two disjoint tiers
// (GPU 0 and the GPU 1 expert lane) over every layer.

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace dsv41 {

// Slots per layer for a cache of `budget` bytes over layers [first, end): the same base count for
// every layer (at most cap[l] and slot_limit / layers when slot_limit > 0), then, if
// fill_leftovers, one more slot for each leading layer that still fits in the remaining bytes.
// slot_bytes[l] is the aligned size of one expert of layer l. slot_limit < 0 means unlimited.
std::vector<int> plan_layer_slots(const std::vector<size_t>& slot_bytes, int first, int end,
                                  size_t budget, int slot_limit, const std::vector<int>& cap,
                                  bool fill_leftovers);

// Value-per-byte variant (Windows DSV41_WIN_SLOT_VALUE_ALLOC): first floor_slots round-robin rounds (as far as the
// budget, cap and slot_limit allow), then each further slot goes to the layer whose next slot has the highest
// value[l][slots[l]] / slot_bytes[l] (missing entries count 0; ties: fewer slots, then lower layer), skipping layers
// whose next slot no longer fits, until nothing fits. value[l] lists the layer's candidate experts' profile counts in
// rank order, without experts another tier already holds. Guarantees sum(slots[l] * slot_bytes[l]) <= budget,
// slots[l] <= cap[l] and, when slot_limit >= 0, sum(slots) <= slot_limit.
std::vector<int> plan_layer_slots_by_value(const std::vector<size_t>& slot_bytes, int first, int end,
                                           size_t budget, int slot_limit, const std::vector<int>& cap,
                                           const std::vector<std::vector<uint32_t>>& value, int floor_slots);

// Expert ids of one layer by descending profile count (ties: lower id first).
std::vector<uint32_t> rank_layer_experts(const uint32_t* counts, uint32_t n_experts);

// Per-layer slot table of one tier. A slot holds an expert id or one of the states below.
class ExpertSlots {
public:
    static constexpr int32_t kEmpty = -1; // free; counts as score 0
    static constexpr int32_t kBusy = -2;  // upload in flight; neither a hit nor a victim
    static constexpr int32_t kDead = -3;  // memory released by a partial eviction

    static constexpr int32_t kBorrowed = -4; // temporarily owns prefill scratch, unavailable to promotions

    void assign(const std::vector<int>& per_layer);
    // Moves a live slot into the workspace lease and removes its expert mapping.
    bool borrow(int slot, uint8_t** layer_map);
    bool give_back(int slot);
    int begin(uint32_t layer) const { return start_[layer]; }
    int end(uint32_t layer) const { return start_[layer + 1]; }
    int size() const { return static_cast<int>(owner_.size()); }
    int32_t owner(int slot) const { return owner_[static_cast<size_t>(slot)]; }
    void set_owner(int slot, int32_t value) { owner_[static_cast<size_t>(slot)] = value; }
    // Weakest usable slot of a layer (empty = 0, busy and dead skipped) and its score;
    // {-1, +inf} if the layer has no usable slot. scores is the layer's [n_experts] row.
    std::pair<int, float> weakest(uint32_t layer, const float* scores) const;

private:
    std::vector<int> start_{0};
    std::vector<int32_t> owner_;
};

// Tier for promoting an expert with `score`: the first usable tier (tiers are ordered fastest
// first) whose weakest slot it beats by `margin` (score > margin x weakest); otherwise -1.
// The hottest experts therefore collect in the fastest tier.
int choose_promotion_tier(float score, float margin, const float* weakest, const bool* usable, int n_tiers);

} // namespace dsv41
