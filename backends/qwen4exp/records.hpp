// Sizes of the expert records, layer by layer.
#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <span>

namespace qx {
// The cache has separate slots for each size of a record, and prompts borrow theirs from the size that takes up most. A
// file with another mix of formats in every layer has a dozen sizes and more, none of them with room to lend. Such sizes
// grow to the next larger one, those that waste least first, until one has a third of all bytes.
inline void merge_records(std::span<std::uint64_t> layers) {
    for (;;) {
        std::map<std::uint64_t, std::uint64_t> count;
        std::uint64_t sum = 0, most = 0;
        for (const auto r : layers) ++count[r], sum += r;
        for (const auto& [record, n] : count) most = std::max(most, record * n);
        if (count.size() < 2 || most * 3 >= sum) return;
        std::uint64_t from = 0, to = 0, least = UINT64_MAX;
        for (auto i = count.begin(), next = std::next(i); next != count.end(); i = next++)
            if (const auto waste = (next->first - i->first) * i->second; waste < least) least = waste, from = i->first, to = next->first;
        std::ranges::replace(layers, from, to);
    }
}
} // namespace qx
