#pragma once
#include <rdna4/plan.hpp>

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4 {
// The context lengths to offer when the user names none. A longer context takes VRAM from the experts of an MoE model.
struct ContextChoice {
    unsigned context{};
    Bytes kv{};           // VRAM of keys and values, on all GPUs.
    double lost{};        // Share of the weights that no longer fits in VRAM, compared with the shortest context.
    bool crowds_others{}; // Fits only if other programs give VRAM back.
};
struct ContextChoices {
    std::vector<ContextChoice> fit; // Shortest first. Empty: not even the shortest one fits.
    std::size_t standard{};         // Index of the default.
    unsigned longest{};             // What the model can take, whether it fits or not.
};
using ContextPlanner = std::function<PlacementPlan(unsigned context)>;

// The default is the longest context up to 128K that leaves at least 88% of the weights that were in VRAM there, and not
// less than 32K if that fits.
ContextChoices context_choices(unsigned longest, const ContextPlanner& plan);

// "65536", "64K" or "1M". Throws std::invalid_argument.
unsigned parse_context(std::string_view text);
std::string context_text(unsigned context); // 65536 -> "64K"

// The question for the console, one line for each length.
std::string context_question(const ContextChoices& choices, unsigned seconds);
// An answer to it: empty for the default, the number of a line or a length. Throws std::invalid_argument with what to type
// instead; whether a length fits is up to the caller.
unsigned context_answer(const ContextChoices& choices, std::string_view answer);
} // namespace rdna4
