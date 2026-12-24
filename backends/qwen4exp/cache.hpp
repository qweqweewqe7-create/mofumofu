#pragma once
// Which experts sit in the slots of a memory. VRAM is the one that matters: every expert also stays in host memory if there
// is room, so taking one out costs nothing. memory.cpp has two more for when there is not.
//
// An expert that a step reads over PCIe stays in VRAM: the GPU stores it in the slot of the expert that was used least,
// from a list the host prepared (spares). What counts is the number of uses, halved every kHalfLife steps. That is close to
// "longest unused goes first": experts come back soon or not for a long time.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace qx {
struct Key {
    int layer = -1, expert = -1;
    explicit operator bool() const { return layer >= 0; }
};
class ExpertCache {
public:
    struct Place {
        Key key;
        int slot;
    };
    // Layers of one class have records of the same size and share slots[class].
    ExpertCache(int experts, std::vector<int> layer_class, const std::vector<int>& slots)
        : experts_(experts), class_(std::move(layer_class)), entries_(class_.size() * std::size_t(experts)) {
        for (const int n : slots) held_.emplace_back(std::size_t(n));
    }
    int slot(Key k) const { return at(k).slot; }
    int class_of(int layer) const { return class_[std::size_t(layer)]; }
    // Whoever had the slot is out.
    void put(Key k, int slot) {
        Key& held = held_[std::size_t(class_of(k.layer))][std::size_t(slot)];
        if (held && at(held).slot == slot) at(held).slot = kNone;
        at(k).slot = slot;
        held = k;
    }
    void clear(int slot_class, int slot) {
        Key& k = held_[std::size_t(slot_class)][std::size_t(slot)];
        if (k && at(k).slot == slot) at(k).slot = kNone;
        k = {};
    }
    Key holder(int slot_class, int slot) const { return held_[std::size_t(slot_class)][std::size_t(slot)]; }
    // Experts that never get a slot here, until release().
    void exclude(Key k) { at(k).slot = kElsewhere; }
    void release(Key k) { at(k).slot = kNone; }
    // Up to n slots of a class that nobody has.
    std::vector<int> vacant(int slot_class, int n) const {
        std::vector<int> free;
        const auto& held = held_[std::size_t(slot_class)];
        for (std::size_t s = 0; s < held.size() && int(free.size()) < n; ++s)
            if (!held[s] || at(held[s]).slot != int(s)) free.push_back(int(s));
        return free;
    }
    void use(Key k, std::uint64_t now, float uses = 1) {
        auto& r = at(k).rank;
        const float t = float(double(now) / kHalfLife);
        r = std::log2(std::exp2(r - t) + uses) + t;
    }
    // Grows with the decayed number of uses. Ranks from any time can be compared.
    float rank(Key k) const { return at(k).rank; }

    // The n slots of a class that can be given away first, in order.
    std::vector<Place> spares(int slot_class, int n) {
        return spares(slot_class, n, [&](Key k) { return rank(k); });
    }
    // rank_of(key): ranks from another cache.
    template <class F>
    std::vector<Place> spares(int slot_class, int n, F&& rank_of) {
        const auto& held = held_[std::size_t(slot_class)];
        order_.clear();
        for (std::size_t s = 0; s < held.size(); ++s)
            if (held[s] && at(held[s]).slot == int(s)) order_.emplace_back(rank_of(held[s]), int(s));
        const auto count = std::min(order_.size(), std::size_t(n));
        const auto end = order_.begin() + std::ptrdiff_t(count);
        if (count < order_.size()) std::nth_element(order_.begin(), end, order_.end());
        std::sort(order_.begin(), end);
        std::vector<Place> places(count);
        for (std::size_t i = 0; i < count; ++i) places[i] = {held[std::size_t(order_[i].second)], order_[i].second};
        return places;
    }

    // Empties the first n slots of a class for another use. Calls left({key, slot}) for each expert that was there.
    template <class F>
    void lend(int slot_class, int n, F&& left) {
        for (int s = 0; s < n; ++s) {
            Key& k = held_[std::size_t(slot_class)][std::size_t(s)];
            if (k && at(k).slot == s) at(k).slot = kNone, left(Place{k, s});
            k = {};
        }
    }
    // Gives those slots to the most used experts of the class that have none. The caller calls put() once a copy is done.
    std::vector<Place> refill(int slot_class, int n) {
        std::vector<int> slots(static_cast<std::size_t>(n));
        std::iota(slots.begin(), slots.end(), 0);
        return refill(slot_class, slots);
    }
    std::vector<Place> refill(int slot_class, const std::vector<int>& slots) {
        std::vector<std::pair<float, Key>> best;
        for (std::size_t l = 0; l < class_.size(); ++l)
            if (class_[l] == slot_class)
                for (int e = 0; e < experts_; ++e)
                    if (const Key k{int(l), e}; at(k).slot == kNone) best.emplace_back(at(k).rank, k);
        const auto count = std::min(best.size(), slots.size());
        std::partial_sort(best.begin(), best.begin() + std::ptrdiff_t(count), best.end(), [](auto& a, auto& b) { return a.first > b.first; });
        std::vector<Place> places;
        for (std::size_t s = 0; s < count; ++s) {
            places.push_back({best[s].second, slots[s]});
            at(best[s].second).slot = kLoading;
        }
        return places;
    }

    static constexpr int kNone = -1, kLoading = -2, kElsewhere = -3;

private:
    static constexpr float kHalfLife = 8;
    struct Entry {
        float rank = -std::numeric_limits<float>::infinity();
        int slot = kNone;
    };
    Entry& at(Key k) { return entries_[std::size_t(k.layer) * std::size_t(experts_) + std::size_t(k.expert)]; }
    const Entry& at(Key k) const { return entries_[std::size_t(k.layer) * std::size_t(experts_) + std::size_t(k.expert)]; }

    int experts_;
    std::vector<int> class_;
    std::vector<Entry> entries_;
    std::vector<std::vector<Key>> held_;
    std::vector<std::pair<float, int>> order_;
};
} // namespace qx
