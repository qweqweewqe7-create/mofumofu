#pragma once
// Pages of the mapped model files given back to the system once their data lives elsewhere, and how much pinned memory the
// system can take right now. HIP-free; exercised by tests/nemochonk_cpu_test.cpp.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nc {

struct HostRange {
    std::uintptr_t begin = 0, end = 0;
    bool operator==(const HostRange&) const = default;
};

// The whole pages inside one [begin, begin + bytes) range, without allocating.
constexpr HostRange whole_page_range(std::uintptr_t begin, std::size_t bytes, std::size_t page) noexcept {
    if (!page || bytes < page) return {};
    const std::uintptr_t first = (begin + page - 1) / page * page;
    const std::uintptr_t last = (begin + bytes) / page * page;
    return last > first ? HostRange{first, last} : HostRange{};
}

// The whole pages inside the given ranges, once ranges that overlap or touch are joined. Windows takes every page a range
// spans out of the working set, so a page that a range shares with other data (token_embd, experts that are not pinned yet)
// is left alone.
inline std::vector<HostRange> whole_pages(std::vector<HostRange> ranges, std::size_t page) {
    std::vector<HostRange> joined, out;
    if (!page) return out;
    std::sort(ranges.begin(), ranges.end(), [](const HostRange& a, const HostRange& b) { return a.begin < b.begin; });
    for (const auto& r : ranges) {
        if (r.end <= r.begin) continue;
        if (!joined.empty() && r.begin <= joined.back().end) joined.back().end = std::max(joined.back().end, r.end);
        else joined.push_back(r);
    }
    for (const auto& r : joined) {
        const std::uintptr_t first = (r.begin + page - 1) / page * page, last = r.end / page * page;
        if (last > first) out.push_back({first, last});
    }
    return out;
}

// What the system has left: physical memory, and commit (pinned memory is committed, mapped file pages are not).
struct HostMemory {
    std::size_t total = 0, physical = 0, commit = 0;
};

// How many of n records fit into a new piece now (n * record + gap bytes), so that both physical memory and commit keep a
// reserve of an eighth of the RAM, at least 4 GiB.
constexpr std::size_t pin_records_fit(std::size_t available, std::size_t total, std::size_t n, std::size_t record,
                                      std::size_t gap) noexcept {
    if (!total || !record) return 0;
    const std::size_t reserve = std::max<std::size_t>(std::size_t(4) << 30, total / 8) + gap;
    return available > reserve ? std::min(n, (available - reserve) / record) : 0;
}
constexpr std::size_t pin_records_fit(const HostMemory& m, std::size_t n, std::size_t record, std::size_t gap) noexcept {
    return pin_records_fit(std::min(m.physical, m.commit), m.total, n, record, gap);
}
// Whether giving pages of the mapped files back could make more of them fit: physical memory is short, commit is not.
constexpr bool pin_short_of_ram(const HostMemory& m, std::size_t n, std::size_t record, std::size_t gap) noexcept {
    return pin_records_fit(m.physical, m.total, n, record, gap) < pin_records_fit(m.commit, m.total, n, record, gap);
}

} // namespace nc
