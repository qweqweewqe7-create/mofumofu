#include "expert_tiers.hpp"

#include <algorithm>
#include <limits>
#include <numeric>

namespace dsv41 {

std::vector<int> plan_layer_slots(const std::vector<size_t>& slot_bytes, int first, int end,
                                  size_t budget, int slot_limit, const std::vector<int>& cap,
                                  bool fill_leftovers) {
    std::vector<int> slots(slot_bytes.size(), 0);
    if (first >= end || slot_limit == 0) return slots;
    size_t sum = 0;
    int max_base = std::numeric_limits<int>::max();
    for (int l = first; l < end; ++l) {
        sum += slot_bytes[l];
        max_base = std::min(max_base, cap[l]);
    }
    if (sum == 0) return slots;
    size_t base = std::min<size_t>(budget / sum, static_cast<size_t>(std::max(max_base, 0)));
    if (slot_limit > 0) base = std::min<size_t>(base, static_cast<size_t>(slot_limit / (end - first)));
    std::fill(slots.begin() + first, slots.begin() + end, static_cast<int>(base));
    size_t left = budget - base * sum;
    size_t total = base * static_cast<size_t>(end - first);
    for (int l = first; l < end && fill_leftovers; ++l) {
        if (slot_limit >= 0 && total >= static_cast<size_t>(slot_limit)) break;
        if (slot_bytes[l] <= left && slots[l] < cap[l]) {
            ++slots[l];
            left -= slot_bytes[l];
            ++total;
        }
    }
    return slots;
}

std::vector<int> plan_layer_slots_by_value(const std::vector<size_t>& slot_bytes, int first, int end,
                                           size_t budget, int slot_limit, const std::vector<int>& cap,
                                           const std::vector<std::vector<uint32_t>>& value, int floor_slots) {
    std::vector<int> slots(slot_bytes.size(), 0);
    if (first >= end || slot_limit == 0) return slots;
    size_t left = budget;
    size_t total = 0;
    const auto fits = [&](int l) {
        return slots[l] < cap[l] && slot_bytes[l] <= left &&
               (slot_limit < 0 || total < static_cast<size_t>(slot_limit));
    };
    const auto take = [&](int l) {
        ++slots[l];
        left -= slot_bytes[l];
        ++total;
    };
    // Safety floor: whole rounds across the layers first, like the uniform plan under a tight budget.
    for (int r = 0; r < floor_slots; ++r) {
        for (int l = first; l < end; ++l) {
            if (slots[l] == r && fits(l)) take(l);
        }
    }
    while (true) {
        int best = -1;
        double best_value = 0.0;
        for (int l = first; l < end; ++l) {
            if (!fits(l)) continue;
            const auto next = static_cast<size_t>(slots[l]);
            const bool listed = static_cast<size_t>(l) < value.size() && next < value[static_cast<size_t>(l)].size();
            const double count = listed ? static_cast<double>(value[static_cast<size_t>(l)][next]) : 0.0;
            const double per_byte = count / static_cast<double>(std::max<size_t>(slot_bytes[l], 1));
            if (best < 0 || per_byte > best_value || (per_byte == best_value && slots[l] < slots[best])) {
                best = l;
                best_value = per_byte;
            }
        }
        if (best < 0) break;
        take(best);
    }
    return slots;
}

std::vector<uint32_t> rank_layer_experts(const uint32_t* counts, uint32_t n_experts) {
    std::vector<uint32_t> ids(n_experts);
    std::iota(ids.begin(), ids.end(), 0u);
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return counts[a] > counts[b]; });
    return ids;
}

void ExpertSlots::assign(const std::vector<int>& per_layer) {
    start_.assign(per_layer.size() + 1, 0);
    for (size_t l = 0; l < per_layer.size(); ++l) start_[l + 1] = start_[l] + per_layer[l];
    owner_.assign(static_cast<size_t>(start_.back()), kEmpty);
}

bool ExpertSlots::borrow(int slot, uint8_t** layer_map) {
    const int32_t current = owner(slot);
    if (current < kEmpty) return false;
    if (current >= 0) layer_map[current] = nullptr;
    set_owner(slot, kBorrowed);
    return true;
}

bool ExpertSlots::give_back(int slot) {
    if (owner(slot) != kBorrowed) return false;
    set_owner(slot, kEmpty);
    return true;
}

std::pair<int, float> ExpertSlots::weakest(uint32_t layer, const float* scores) const {
    int victim = -1;
    float best = std::numeric_limits<float>::infinity();
    for (int s = begin(layer); s < end(layer); ++s) {
        const int32_t o = owner_[static_cast<size_t>(s)];
        if (o < kEmpty) continue;
        const float v = o < 0 ? 0.0f : scores[o];
        if (victim < 0 || v < best) {
            victim = s;
            best = v;
        }
    }
    return {victim, best};
}

int choose_promotion_tier(float score, float margin, const float* weakest, const bool* usable, int n_tiers) {
    for (int t = 0; t < n_tiers; ++t) {
        if (usable[t] && score > margin * weakest[t]) return t;
    }
    return -1;
}

} // namespace dsv41
