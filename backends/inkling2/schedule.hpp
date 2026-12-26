#pragma once
// Order in which a token passes through the layers. The core [loop_start, loop_end) runs loop_count times.
// Weights, routers and expert caches belong to the physical layer; KV and convolution histories to the slot.
#include "config.hpp"
#include <array>

namespace rdna4::inkling2 {

struct Visit {
    std::uint8_t physical{}, slot{}, pass{};
    constexpr bool operator==(const Visit&) const = default;
};

constexpr Visit visit_at(const Inkling2Config& c, std::uint32_t order) {
    const auto byte = [](std::uint32_t v) { return static_cast<std::uint8_t>(v); };
    const auto core = c.core_layers(), loop_visits = core * c.loop_count;
    if (order < c.loop_start) return {byte(order), byte(order), 0};
    if (order >= c.loop_start + loop_visits) {
        const auto layer = byte(order - loop_visits + core);
        return {layer, layer, 0};
    }
    const auto pass = (order - c.loop_start) / core, offset = (order - c.loop_start) % core;
    const auto physical = c.loop_start + offset;
    return {byte(physical), byte(pass ? c.layers + (pass - 1) * core + offset : physical), byte(pass)};
}

inline constexpr Inkling2Config kReleased{};
inline constexpr std::size_t kVisits = kReleased.slots();
inline constexpr auto kSchedule = [] {
    std::array<Visit, kVisits> out{};
    for (std::uint32_t i = 0; i < kVisits; ++i) out[i] = visit_at(kReleased, i);
    return out;
}();
static_assert(kVisits == 48);
static_assert(kSchedule[17] == Visit{17, 17, 0} && kSchedule[18] == Visit{6, 24, 1} && kSchedule[30] == Visit{6, 36, 2} &&
              kSchedule[41] == Visit{17, 47, 2} && kSchedule[42] == Visit{18, 18, 0} && kSchedule[47] == Visit{23, 23, 0});

// A core layer at the start of a repeated pass: the previous pass becomes the message bank, then the state from before
// the loop is restored.
constexpr bool restarts_core(const Inkling2Config& c, const Visit& v) { return v.pass && v.physical == c.loop_start; }

// Oldest cell a token at `position` sees. A window layer sees `window` cells, the token's own included.
constexpr std::uint32_t first_visible(const Inkling2Config& c, std::uint32_t physical, std::uint32_t position) {
    return c.full(physical) || position < c.window ? 0 : position - c.window + 1;
}

} // namespace rdna4::inkling2
