#include <rdna4/context_choice.hpp>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace rdna4 {
namespace {
constexpr unsigned K = 1024, shortest = 4 * K, least_shown = 16 * K, least_default = 32 * K, most_default = 128 * K;
constexpr double most_lost = 0.12;
} // namespace

ContextChoices context_choices(unsigned longest, const ContextPlanner& plan) {
    ContextChoices out;
    out.longest = longest;
    double in_vram = 0;
    for (unsigned context = std::min(shortest, longest); context; ) {
        const auto planned = plan(context);
        if (!planned.runnable) break;
        ContextChoice choice{context, 0, 0, planned.crowds_others};
        double weights = 0;
        for (const auto& gpu : planned.budget.gpu_weights) weights += double(gpu);
        for (const auto kv : planned.budget.gpu_kv) choice.kv += kv;
        if (out.fit.empty()) in_vram = weights;
        if (in_vram > 0) choice.lost = std::max(0.0, 1 - weights / in_vram);
        out.fit.push_back(choice);
        // The last step goes to the limit of the model, which need not be a power of two.
        context = context == longest ? 0 : context > longest / 2 ? longest : context * 2;
    }
    // Nobody needs the very short ones where longer ones fit.
    const auto first = std::ranges::find_if(out.fit, [](const auto& c) { return c.context >= least_shown; });
    if (first != out.fit.end()) out.fit.erase(out.fit.begin(), first);
    for (std::size_t i = 0; i < out.fit.size(); ++i) {
        const auto& choice = out.fit[i];
        if (choice.context > most_default || (choice.crowds_others && !out.fit.front().crowds_others)) break;
        if (choice.context <= least_default || choice.lost <= most_lost) out.standard = i;
    }
    return out;
}

unsigned parse_context(std::string_view text) {
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    const auto unit = error == std::errc{} ? text.substr(static_cast<std::size_t>(end - text.data())) : std::string_view("?");
    const std::uint64_t scale = unit.empty() ? 1 : unit == "k" || unit == "K" ? K : unit == "m" || unit == "M" ? K * K : 0;
    if (!scale || value > std::uint64_t(std::numeric_limits<std::int32_t>::max()) / scale)
        throw std::invalid_argument("a context length is a number of tokens such as 65536, 64K or 1M");
    return static_cast<unsigned>(value * scale);
}

std::string context_text(unsigned context) {
    if (context && context % (K * K) == 0) return std::to_string(context / (K * K)) + "M";
    if (context && context % K == 0) return std::to_string(context / K) + "K";
    return std::to_string(context);
}

std::string context_question(const ContextChoices& choices, unsigned seconds) {
    std::string out = "\nContext length - how many tokens of a conversation the model can keep:\n";
    for (std::size_t i = 0; i < choices.fit.size(); ++i) {
        const auto& c = choices.fit[i];
        char line[160];
        std::snprintf(line, sizeof(line), "  %zu) %5s  %5.2f GiB of VRAM", i + 1, context_text(c.context).c_str(), double(c.kv) / double(1024 * MiB));
        out += line;
        if (c.lost >= choices.fit[choices.standard].lost + 0.03) {
            std::snprintf(line, sizeof(line), ", may be slower: %.0f%% less of the model in VRAM", c.lost * 100);
            out += line;
        }
        if (c.crowds_others) out += ", needs the VRAM of other programs";
        if (i == choices.standard) out += "  <- default";
        out += '\n';
    }
    if (choices.fit.back().context < choices.longest)
        out += "  The model can take up to " + context_text(choices.longest) + ", but that does not fit here.\n";
    const auto standard = context_text(choices.fit[choices.standard].context);
    return out + "Type a number from the list or a length such as " + standard + ", or press Enter for " + standard +
        ". It starts with " + standard + " in " + std::to_string(seconds) + " s.\n> ";
}

unsigned context_answer(const ContextChoices& choices, std::string_view answer) {
    while (!answer.empty() && (answer.front() == ' ' || answer.front() == '\t')) answer.remove_prefix(1);
    while (!answer.empty() && (answer.back() == ' ' || answer.back() == '\t')) answer.remove_suffix(1);
    if (answer.empty()) return choices.fit[choices.standard].context;
    unsigned context = 0;
    try {
        context = parse_context(answer);
    } catch (const std::invalid_argument&) {
    }
    const bool plain = answer.find_first_not_of("0123456789") == answer.npos;
    if (plain && context && context <= choices.fit.size()) return choices.fit[context - 1].context;
    // A bare 64 is neither a line nor a useful length. It is not for us to guess.
    if (context < K)
        throw std::invalid_argument("Please type 1 to " + std::to_string(choices.fit.size()) + ", or a length such as 64K.");
    if (context > choices.longest)
        throw std::invalid_argument("This model takes up to " + context_text(choices.longest) + ".");
    return context;
}
} // namespace rdna4
