#include <rdna4/sampler.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rdna4 {
Sampler::Sampler(SamplerConfig config) : config_(config), rng_(config.seed) {
    if (!std::isfinite(config.temperature) || !std::isfinite(config.top_p) ||
        config.top_p <= 0 || config.top_p > 1 || !std::isfinite(config.min_p) ||
        config.min_p < 0 || config.min_p > 1 || !std::isfinite(config.repeat_penalty) ||
        config.repeat_penalty <= 0)
        throw std::invalid_argument("invalid sampler settings");
}

namespace {
constexpr double head_gap = -20;
// A sorted addition below this gap rounds away once the running sum is at least 1.
constexpr double invisible_gap = -38;

[[noreturn]] void reject_logits() {
    throw std::invalid_argument("sampler requires finite vocabulary logits");
}

// The largest float below value, or -infinity.
float rounded_cut(double value) {
    constexpr float bottom = -std::numeric_limits<float>::infinity();
    return value < std::numeric_limits<float>::lowest() ? bottom : std::nextafter(float(value), bottom);
}

// Fixed-size blocks let the compiler vectorize the vocabulary scans.
constexpr std::size_t block_size = 16;

void scan(std::span<const float> values, float& max, bool& finite) {
    const auto nonfinite = [](float v) {
        return (std::bit_cast<std::uint32_t>(v) & 0x7f800000u) == 0x7f800000u ? 1u : 0u;
    };
    float tops[block_size];
    std::uint32_t bad[block_size]{};
    std::fill(std::begin(tops), std::end(tops), max);
    std::size_t i = 0;
    for (; i + block_size <= values.size(); i += block_size)
        for (std::size_t j = 0; j < block_size; ++j) {
            const float v = values[i + j];
            tops[j] = v > tops[j] ? v : tops[j];
            bad[j] |= nonfinite(v);
        }
    for (; i < values.size(); ++i) {
        tops[0] = values[i] > tops[0] ? values[i] : tops[0];
        bad[0] |= nonfinite(values[i]);
    }
    for (std::size_t j = 0; j < block_size; ++j) {
        max = std::max(max, tops[j]);
        finite &= !bad[j];
    }
}

template<class Visit> void visit_at_least(std::span<const float> values, float cut, Visit visit) {
    std::size_t i = 0;
    for (; i + block_size <= values.size(); i += block_size) {
        std::uint32_t hits = 0;
        for (std::size_t j = 0; j < block_size; ++j) hits |= values[i + j] >= cut ? 1u : 0u;
        if (!hits) continue;
        for (std::size_t j = 0; j < block_size; ++j)
            if (values[i + j] >= cut) visit(i + j);
    }
    for (; i < values.size(); ++i)
        if (values[i] >= cut) visit(i);
}

// Scaled gap below the maximum down to which a filter likely keeps tokens: `count` of them, or `share` of the mass. Only a
// guess to sort fewer tokens; the caller proves its cutoff or takes another way.
double likely_gap(std::span<const float> values, double max, double temperature, std::size_t count, double share) {
    constexpr int bins = 160;
    constexpr double width = -head_gap / bins;
    std::array<std::uint32_t, bins + 1> found{};
    const float top = float(max), scale = float(1 / (temperature * width));
    if (!std::isfinite(scale)) return head_gap;
    std::int32_t bin[block_size];
    std::size_t i = 0;
    const auto bin_of = [&](float v) {
        const float at = (top - v) * scale;
        return std::int32_t(at < float(bins) ? (at > 0 ? at : 0.0f) : float(bins));
    };
    for (; i + block_size <= values.size(); i += block_size) {
        for (std::size_t j = 0; j < block_size; ++j) bin[j] = bin_of(values[i + j]);
        for (const auto b : bin) ++found[std::size_t(b)];
    }
    for (; i < values.size(); ++i) ++found[std::size_t(bin_of(values[i]))];
    const auto mass = [&](int b) { return found[std::size_t(b)] * std::exp(-(b + 0.5) * width); };
    double total = 0, sum = 0;
    for (int b = 0; b < bins; ++b) total += mass(b);
    std::size_t n = 0;
    for (int b = 0; b < bins; ++b) {
        sum += mass(b);
        n += found[std::size_t(b)];
        if (n >= count || sum >= share * total) return -(b + 1) * width;
    }
    return head_gap;
}

double total_weight(std::span<const Candidate> items) {
    double sum = 0;
    for (const auto& c : items) sum += c.weight;
    return sum;
}
} // namespace

double SampleDist::prob(std::int32_t id) const {
    const auto it = std::find_if(items.begin(), items.end(), [id](const Candidate& c) { return c.id == id; });
    return it == items.end() ? 0 : it->weight;
}

std::span<const std::int32_t> Sampler::recent(std::span<const std::int32_t> history) const {
    if (config_.repeat_penalty == 1) return {};
    return history.last(std::min(history.size(), std::size_t(config_.repeat_last_n)));
}

void Sampler::order(std::size_t k) {
    const auto better = [](const Candidate& a, const Candidate& b) {
        return a.weight != b.weight ? a.weight > b.weight : a.id < b.id;
    };
    if (candidates_.size() > k) {
        std::nth_element(candidates_.begin(), candidates_.begin() + k, candidates_.end(), better);
        candidates_.resize(k);
    }
    std::sort(candidates_.begin(), candidates_.end(), better);
}

double Sampler::weights(double max_scaled) {
    max_scaled_ = max_scaled;
    double total = 0;
    std::size_t kept = 0;
    for (; kept < candidates_.size(); ++kept) {
        auto& c = candidates_[kept];
        c.weight = std::exp(c.weight - max_scaled);
        if (c.weight < config_.min_p) break;
        total += c.weight;
    }
    candidates_.resize(kept);
    return total;
}

std::optional<double> Sampler::truncate(double total, double tail_lower, double tail_upper, std::size_t omitted) {
    // A reference sum adds each tail weight to the running head sum in rank order.
    // Bound its rounding and, for a measured tail sum, rounding in that sum too.
    const double slack = (4.0 * omitted + 8.0) * std::numeric_limits<double>::epsilon();
    const double lower = tail_lower > 0 ? std::max(total, (total + tail_lower) * (1 - slack)) : total;
    const double upper = tail_upper > 0 ? (total + tail_upper) * (1 + slack) : total;
    double mass = 0;
    std::size_t limit = 0;
    do {
        mass += candidates_[limit++].weight;
    } while (limit < candidates_.size() && mass < lower * config_.top_p);
    if (mass < upper * config_.top_p) return std::nullopt;
    candidates_.resize(limit);
    return mass;
}

double Sampler::uniform() {
    // Use the high 53 bits so the seed is reproducible across standard libraries.
    return static_cast<double>(rng_() >> 11) * 0x1p-53;
}

std::int32_t Sampler::pick(std::span<const Candidate> items, double mass) {
    double left = uniform() * mass;
    for (std::size_t i = 0; i + 1 < items.size(); ++i) {
        left -= items[i].weight;
        if (left < 0) return items[i].id;
    }
    return items.back().id;
}

double Sampler::select(std::span<const float> logits, std::span<const std::int32_t> history, bool ranked) {
    if (logits.empty() || logits.size() > INT32_MAX) reject_logits();
    penalized_.clear();
    for (const auto id : recent(history)) {
        if (id < 0 || std::size_t(id) >= logits.size()) continue;
        const double logit = logits[id];
        if (!std::isfinite(logit)) reject_logits();
        penalized_.push_back({id, logit < 0 ? logit * config_.repeat_penalty : logit / config_.repeat_penalty});
    }
    std::sort(penalized_.begin(), penalized_.end(), [](const auto& a, const auto& b) { return a.id < b.id; });
    penalized_.erase(std::unique(penalized_.begin(), penalized_.end(),
                                 [](const auto& a, const auto& b) { return a.id == b.id; }), penalized_.end());
    // Runs of untouched logits between the penalized IDs.
    const auto each_run = [&](auto visit) {
        std::size_t start = 0;
        for (const auto& c : penalized_) {
            visit(start, logits.subspan(start, std::size_t(c.id) - start));
            start = std::size_t(c.id) + 1;
        }
        visit(start, logits.subspan(start));
    };

    bool finite = true;
    float run_max = -std::numeric_limits<float>::infinity();
    each_run([&](std::size_t, std::span<const float> run) { scan(run, run_max, finite); });
    if (!finite) reject_logits();
    double max = run_max;
    for (const auto& c : penalized_) max = std::max(max, c.weight);

    const auto collect = [&](float cut, double scale) {
        candidates_.clear();
        each_run([&](std::size_t start, std::span<const float> run) {
            visit_at_least(run, cut, [&](std::size_t i) {
                candidates_.push_back({static_cast<std::int32_t>(start + i), double(run[i]) / scale});
            });
        });
        for (const auto& c : penalized_)
            if (c.weight >= cut) candidates_.push_back({c.id, c.weight / scale});
    };
    const double temp = config_.temperature;
    if (temp <= 0) {
        // Greedy after the penalty: a point mass on the lowest ID among the maxima.
        std::int32_t best = INT32_MAX;
        for (const auto& c : penalized_)
            if (c.weight == max) best = std::min(best, c.id);
        if (run_max == max) {
            const auto first = [&](std::size_t start, std::span<const float> run) {
                if (start >= std::size_t(best)) return;
                const auto it = std::find(run.begin(), run.end(), run_max);
                if (it != run.end()) best = std::min(best, static_cast<std::int32_t>(start + (it - run.begin())));
            };
            each_run(first);
        }
        candidates_.assign(1, {best, 1});
        max_scaled_ = max;
        return 1;
    }

    const double scaled_max = max / temp;
    const auto k = config_.top_k ? std::min<std::size_t>(config_.top_k, logits.size()) : logits.size();
    const bool filtered = config_.min_p > 0 || k < logits.size() || config_.top_p < 1;
    if (filtered) {
        // Use a raw-logit cutoff for the scan, then certify it in the reference's
        // scaled double space. Round the cutoff down to include boundary ties.
        const double gap = config_.min_p > 0 ? std::log(double(config_.min_p))
            : likely_gap(logits, max, temp, k < logits.size() ? k : SIZE_MAX, 1 - 0.75 * (1 - double(config_.top_p)));
        const float cut = rounded_cut(max + temp * gap);
        collect(cut, temp);
        const auto omitted = logits.size() - candidates_.size();
        order(k);
        const double omitted_scaled = double(cut) / temp;
        const double omitted_gap = omitted_scaled - scaled_max;
        if (!omitted || (candidates_.size() == k && omitted_scaled < candidates_.back().weight) ||
            (config_.min_p > 0 && std::exp(omitted_gap) < config_.min_p))
            return *truncate(weights(scaled_max));
        if (config_.top_p < 1 && omitted_scaled < candidates_.back().weight) {
            const auto remaining = k - candidates_.size();
            const double head_total = weights(scaled_max);
            const double upper = omitted_gap < invisible_gap ? 0 : double(remaining) * std::exp(omitted_gap);
            if (const auto mass = truncate(head_total, 0, upper, remaining)) return *mass;

            // Refine the bound only if the coarse bound straddled the prefix boundary.
            const float scan_cut = rounded_cut(max + temp * invisible_gap);
            // At extreme scales the raw cutoff may round onto the maximum. Include
            // any excluded values if the scaled boundary cannot be certified.
            const float scan_from = double(scan_cut) / temp - scaled_max < invisible_gap
                ? scan_cut : -std::numeric_limits<float>::infinity();
            double tail_sum = 0;
            const auto add = [&](double value) {
                if (value >= cut || value < scan_from) return;
                const double diff = value / temp - scaled_max;
                if (diff >= invisible_gap) tail_sum += std::exp(diff);
            };
            each_run([&](std::size_t, std::span<const float> run) { for (const float value : run) add(value); });
            for (const auto& c : penalized_) add(c.weight);
            const double lower = k == logits.size() && config_.min_p == 0 ? tail_sum : 0;
            if (const auto mass = truncate(head_total, lower, tail_sum, omitted)) return *mass;
        }
    }
    collect(-std::numeric_limits<float>::infinity(), temp);
    if (ranked || filtered) order(k);
    return *truncate(weights(scaled_max));
}

std::int32_t Sampler::sample(std::span<const float> logits, std::span<const std::int32_t> history) {
    const double mass = select(logits, history, true);
    return config_.temperature <= 0 ? candidates_.front().id : pick(candidates_, mass);
}

std::optional<std::int32_t> Sampler::finite_argmax(std::span<const float> logits) {
    if (logits.empty() || logits.size() > INT32_MAX) return std::nullopt;
    auto best = -std::numeric_limits<float>::infinity();
    bool finite = true;
    scan(logits, best, finite);
    if (!finite) return std::nullopt;
    return static_cast<std::int32_t>(std::find(logits.begin(), logits.end(), best) - logits.begin());
}

SampleDist Sampler::distribution(std::span<const float> logits, std::span<const std::int32_t> history) {
    return normalized(select(logits, history, false));
}

double Sampler::select_allowed(std::span<const float> logits, std::span<const std::int32_t> allowed,
                               std::span<const std::int32_t> history, bool ranked) {
    if (allowed.empty()) throw std::runtime_error("structured JSON has no allowed token");
    if (logits.size() > INT32_MAX) reject_logits();
    penalized_.clear();
    for (const auto id : recent(history)) penalized_.push_back({id, 0});
    const auto by_id = [](const Candidate& a, const Candidate& b) { return a.id < b.id; };
    std::ranges::sort(penalized_, by_id);
    auto repeated = penalized_.begin();
    candidates_.clear();
    Candidate best{-1, -std::numeric_limits<double>::infinity()};
    const double temp = config_.temperature;
    std::int32_t previous = -1;
    for (const auto id : allowed) {
        if (id <= previous || std::size_t(id) >= logits.size()) reject_logits();
        previous = id;
        double logit = logits[id];
        if (!std::isfinite(logit)) reject_logits();
        while (repeated != penalized_.end() && repeated->id < id) ++repeated;
        if (repeated != penalized_.end() && repeated->id == id)
            logit = logit < 0 ? logit * config_.repeat_penalty : logit / config_.repeat_penalty;
        if (logit > best.weight) best = {id, logit};
        if (temp > 0) candidates_.push_back({id, logit / temp});
    }
    if (temp <= 0) {
        candidates_.assign(1, {best.id, 1});
        max_scaled_ = best.weight;
        return 1;
    }
    const auto k = config_.top_k ? std::min<std::size_t>(config_.top_k, allowed.size()) : allowed.size();
    if (ranked || k < allowed.size() || config_.min_p > 0 || config_.top_p < 1) order(k);
    return *truncate(weights(best.weight / temp));
}

std::int32_t Sampler::sample_allowed(std::span<const float> logits, std::span<const std::int32_t> allowed,
                                     std::span<const std::int32_t> history) {
    const auto mass = select_allowed(logits, allowed, history, true);
    return config_.temperature <= 0 ? candidates_.front().id : pick(candidates_, mass);
}

SampleDist Sampler::distribution_allowed(std::span<const float> logits, std::span<const std::int32_t> allowed,
                                          std::span<const std::int32_t> history) {
    return normalized(select_allowed(logits, allowed, history, false));
}

std::optional<SampleDist> Sampler::compact_distribution(const CompactLogits& logits) {
    const auto mass = select_compact(logits);
    if (!mass) return std::nullopt;
    return normalized(*mass);
}

SampleDist Sampler::normalized(double mass) const {
    SampleDist dist{{candidates_.begin(), candidates_.end()}, max_scaled_};
    for (auto& c : dist.items) c.weight /= mass;
    return dist;
}

std::int32_t Sampler::sample_from(const SampleDist& dist) {
    if (dist.items.empty()) throw std::invalid_argument("cannot sample an empty distribution");
    return pick(dist.items, total_weight(dist.items));
}

bool Sampler::accept_or_resample(const SampleDist& target, std::int32_t draft_id, const SampleDist* draft_dist,
                                 std::int32_t& out_token) {
    if (target.items.empty()) throw std::invalid_argument("cannot sample an empty distribution");
    const double p = target.prob(draft_id);
    const double q = draft_dist ? draft_dist->prob(draft_id) : 1;
    // uniform() can be 0, so a strict comparison keeps tokens outside the target support out.
    if (q > 0 && uniform() * q < p) {
        out_token = draft_id;
        return true;
    }
    // The residual max(0, p - q), renormalized.
    candidates_.clear();
    if (draft_dist) {
        const auto by_id = [](const Candidate& a, const Candidate& b) { return a.id < b.id; };
        scratch_ = draft_dist->items;
        if (!std::is_sorted(scratch_.begin(), scratch_.end(), by_id)) std::sort(scratch_.begin(), scratch_.end(), by_id);
        for (const auto& c : target.items) {
            const auto it = std::lower_bound(scratch_.begin(), scratch_.end(), c, by_id);
            const double left = c.weight - (it != scratch_.end() && it->id == c.id ? it->weight : 0);
            if (left > 0) candidates_.push_back({c.id, left});
        }
    } else {
        for (const auto& c : target.items)
            if (c.id != draft_id) candidates_.push_back(c);
    }
    const double mass = total_weight(candidates_);
    if (mass > 0) {
        out_token = pick(candidates_, mass);
        return false;
    }
    // Only rounding leaves a rejected draft without a residual: the two distributions are equal.
    out_token = draft_dist ? sample_from(target) : draft_id;
    return out_token == draft_id;
}

std::optional<std::int32_t> Sampler::sample_compact(const CompactLogits& logits) {
    const auto mass = select_compact(logits);
    if (!mass) return std::nullopt;
    return pick(candidates_, *mass);
}

std::optional<double> Sampler::select_compact(const CompactLogits& logits) {
    if (config_.temperature <= 0 || config_.repeat_penalty != 1) return std::nullopt;
    if (logits.candidates.empty() || logits.candidates.size() > logits.vocab_size ||
        logits.vocab_size > INT32_MAX) reject_logits();
    candidates_.clear();
    for (const auto& c : logits.candidates) {
        if (c.id < 0 || std::size_t(c.id) >= logits.vocab_size || !std::isfinite(c.logit)) reject_logits();
        candidates_.push_back({c.id, double(c.logit) / config_.temperature});
    }
    const auto k = config_.top_k ? std::min<std::size_t>(config_.top_k, logits.vocab_size) : logits.vocab_size;
    const auto omitted = logits.vocab_size - candidates_.size();
    order(k);
    const double omitted_scaled = double(logits.omitted_logit_upper) / config_.temperature;
    const double max_scaled = candidates_.front().weight;
    const double gap = omitted_scaled - max_scaled;
    if (!omitted || (candidates_.size() == k && omitted_scaled < candidates_.back().weight) ||
        (config_.min_p > 0 && std::exp(gap) < config_.min_p))
        return truncate(weights(max_scaled));
    if (config_.top_p == 1 || !(omitted_scaled < candidates_.back().weight))
        return std::nullopt;
    const auto remaining = k - candidates_.size();
    const double coarse = gap < invisible_gap ? 0 : double(remaining) * std::exp(gap);
    const double upper = std::min(coarse, logits.tail_upper);
    const double lower = k == logits.vocab_size && config_.min_p == 0 ? logits.tail_lower : 0;
    return truncate(weights(max_scaled), lower, upper, omitted);
}
} // namespace rdna4
