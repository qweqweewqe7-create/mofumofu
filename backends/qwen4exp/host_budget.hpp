#pragma once
#include <algorithm>
#include <cstdint>

namespace qx {
// Count records, not bytes. Keep partial allocations and retry smaller chunks down to one record.
template<class Take>
std::uint64_t allocate_records(std::uint64_t target, std::uint64_t record, Take take) {
    std::uint64_t chunk = std::max<std::uint64_t>(1, (512ull << 20) / record);
    std::uint64_t done = 0;
    while (done < target) {
        const auto n = std::min(chunk, target - done);
        if (take(n)) done += n;
        else if (n == 1) break;
        else chunk = n / 2;
    }
    return done;
}

// The inbox has already been subtracted from the pinned budget. Reuse only unallocated slots of this size class.
inline std::uint64_t loose_target(std::uint64_t planned_pin, std::uint64_t actual_pin, std::uint64_t planned_loose,
                                  std::uint64_t wanted, std::uint64_t total) {
    return std::min({planned_loose + (planned_pin - actual_pin), wanted, total});
}
} // namespace qx
