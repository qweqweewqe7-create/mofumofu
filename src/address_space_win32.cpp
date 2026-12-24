#include <rdna4/address_space.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <system_error>
#include <thread>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace rdna4 {
namespace {
// Reserves each free piece below `limit` from its first 64 KiB boundary on.
void hold_free_space(std::uint64_t limit) {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    const std::uint64_t unit = info.dwAllocationGranularity;
    auto at = reinterpret_cast<std::uint64_t>(info.lpMinimumApplicationAddress);
    MEMORY_BASIC_INFORMATION region;
    while (at < limit && VirtualQuery(reinterpret_cast<void*>(at), &region, sizeof region) == sizeof region) {
        const auto end = reinterpret_cast<std::uint64_t>(region.BaseAddress) + region.RegionSize;
        if (region.State == MEM_FREE) {
            const auto first = (at + unit - 1) & ~(unit - 1), last = std::min(end, limit);
            if (first < last) (void)VirtualAlloc(reinterpret_cast<void*>(first), last - first, MEM_RESERVE, PAGE_NOACCESS);
        }
        if (end <= at) break;
        at = end;
    }
}
} // namespace

int run_isolated(int (*entry)(int, wchar_t**), int argc, wchar_t** argv) {
    if (const auto* off = std::getenv("MOFU_STACK_ISOLATE"); off && off[0] == '0') return entry(argc, argv);
    hold_free_space(1ull << 40);
    int code = 1;
    std::thread engine;
    try {
        engine = std::thread([&] { code = entry(argc, argv); });
    } catch (const std::system_error&) {
        return entry(argc, argv);
    }
    engine.join();
    return code;
}
} // namespace rdna4
