#pragma once

#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace dsv41 {

// Latency-aware routing tail skip (optional and lossy; ratio == 0 is the exact model).
// Only routed experts that would run on the CPU are candidates: VRAM hits on either GPU are
// already cheap and always run. A CPU expert is skipped when its share of the routed weight is
// below `ratio` (w_i < ratio * sum_r w_r), lowest weight first, at most `max_skip` per token and
// layer. The largest routed expert always runs. Promotion scores and requests keep the full
// routing, so a frequently skipped expert still moves into VRAM and then always runs.
//
// The share of the routed sum drops less routed weight than a threshold relative to the top-1
// weight at the same skip rate, and gave a lower KLD (DSv4.1 UD-IQ2_XXS, 5 prompts x 400 tokens).
// Renormalizing the kept weights raised the KLD at every threshold, so it is off by default.
struct TailSkipPolicy {
    float ratio = 0.0f;
    int max_skip = 2;
    // Rescale the kept weights to the original routed sum.
    bool renormalize = false;
    // Cumulative cap on the skipped weight as a fraction of the routed sum (0 = no cap): skipping stops before
    // sum(skipped w) would exceed mass_cap * sum(all w) (Windows DSV41_EXP_PRUNE_MASS_CAP).
    float mass_cap = 0.0f;

    // Optional per-layer ratio / mass_cap (parse_tail_skip_layer_spec, Windows DSV41_EXP_PRUNE_LAYER_SPEC). Off by
    // default; when set, call sites evaluate for_layer(l) and the global ratio / mass_cap only seed unlisted layers.
    static constexpr int kMaxLayers = 64;
    bool has_layer_spec = false;
    std::array<float, kMaxLayers> layer_ratio{};
    std::array<float, kMaxLayers> layer_mass_cap{};

    // With a layer spec some layer may skip even when the global ratio is 0; for_layer(l).enabled() is exact.
    bool enabled() const { return (ratio > 0.0f || has_layer_spec) && max_skip > 0; }

    // The flat policy of one layer (has_layer_spec == false). Without a layer spec, or for a layer outside the
    // table, this is the global ratio / mass_cap.
    TailSkipPolicy for_layer(int layer) const noexcept {
        TailSkipPolicy p;
        p.max_skip = max_skip;
        p.renormalize = renormalize;
        if (has_layer_spec && layer >= 0 && layer < kMaxLayers) {
            p.ratio = layer_ratio[static_cast<size_t>(layer)];
            p.mass_cap = layer_mass_cap[static_cast<size_t>(layer)];
        } else {
            p.ratio = ratio;
            p.mass_cap = mass_cap;
        }
        return p;
    }
};

namespace tail_skip_detail {

// kind 0: "*:" / "default:" (every layer), 1: "A[-B]:" (a layer range), 2: "only:A[-B]:" (the range; every
// layer not named by a range clause is set to 0).
struct LayerClause {
    int kind = 0;
    int first = 0;
    int last = 0;
    float tau = 0.0f;
    float cap = 0.0f;
};

// "tau[/cap]": 0 <= tau < 1 (the global ratio range), 0 <= cap <= 1; cap defaults to tau.
inline bool parse_layer_value(const char* s, float& tau, float& cap) {
    if (!*s) return false;
    char* end = nullptr;
    tau = std::strtof(s, &end);
    if (end == s) return false;
    cap = tau;
    if (*end == '/') {
        const char* p = end + 1;
        if (!*p) return false;
        cap = std::strtof(p, &end);
        if (end == p) return false;
    }
    if (*end) return false;
    return std::isfinite(tau) && std::isfinite(cap) && tau >= 0.0f && tau < 1.0f && cap >= 0.0f && cap <= 1.0f;
}

inline bool parse_layer_clause(const char* s, LayerClause& c) {
    if (s[0] == '*' && s[1] == ':') {
        c.kind = 0;
        return parse_layer_value(s + 2, c.tau, c.cap);
    }
    if (std::strncmp(s, "default:", 8) == 0) {
        c.kind = 0;
        return parse_layer_value(s + 8, c.tau, c.cap);
    }
    c.kind = 1;
    if (std::strncmp(s, "only:", 5) == 0) {
        c.kind = 2;
        s += 5;
    }
    if (!std::isdigit(static_cast<unsigned char>(*s))) return false;
    char* end = nullptr;
    const long a = std::strtol(s, &end, 10);
    long b = a;
    if (*end == '-') {
        const char* p = end + 1;
        if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
        b = std::strtol(p, &end, 10);
    }
    if (*end != ':' || a < 0 || b < a || b >= TailSkipPolicy::kMaxLayers) return false;
    c.first = static_cast<int>(a);
    c.last = static_cast<int>(b);
    return parse_layer_value(end + 1, c.tau, c.cap);
}

} // namespace tail_skip_detail

// Per-layer tail skip spec: comma-separated clauses, applied as "*:" / "default:" first, then "only:", then the
// layer ranges in order (a later range wins on overlap):
//   A[-B]:tau[/cap]       layers A..B (0 <= A <= B < kMaxLayers) use ratio tau and mass_cap cap (default cap = tau)
//   *:tau[/cap]           every layer (also "default:"); unlisted layers otherwise keep the global ratio / mass_cap
//   only:A[-B]:tau[/cap]  layers A..B as above and every other layer 0 (sensitivity probes)
// tau = 0 protects a layer. On success fills layer_ratio / layer_mass_cap, sets has_layer_spec and raises max_skip to
// at least 1. Returns false on malformed or empty input and then leaves the policy unchanged.
inline bool parse_tail_skip_layer_spec(const char* spec, TailSkipPolicy& policy) {
    using tail_skip_detail::LayerClause;
    if (!spec) return false;
    constexpr int kMaxClauses = 2 * TailSkipPolicy::kMaxLayers;
    std::array<LayerClause, kMaxClauses> clauses{};
    int n = 0;
    const char* p = spec;
    while (true) {
        const char* end = p;
        while (*end && *end != ',') ++end;
        const char* b = p;
        const char* e = end;
        while (b < e && std::isspace(static_cast<unsigned char>(*b))) ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(e[-1]))) --e;
        if (e > b) {
            char buf[64];
            const size_t len = static_cast<size_t>(e - b);
            if (len >= sizeof(buf) || n >= kMaxClauses) return false;
            std::memcpy(buf, b, len);
            buf[len] = '\0';
            if (!tail_skip_detail::parse_layer_clause(buf, clauses[static_cast<size_t>(n)])) return false;
            ++n;
        }
        if (!*end) break;
        p = end + 1;
    }
    if (n == 0) return false;

    std::array<float, TailSkipPolicy::kMaxLayers> ratio{}, cap{};
    ratio.fill(policy.ratio);
    cap.fill(policy.mass_cap);
    bool only = false;
    for (int i = 0; i < n; ++i) {
        const auto& c = clauses[static_cast<size_t>(i)];
        if (c.kind == 0) {
            ratio.fill(c.tau);
            cap.fill(c.cap);
        }
        only = only || c.kind == 2;
    }
    if (only) {
        ratio.fill(0.0f);
        cap.fill(0.0f);
    }
    for (int i = 0; i < n; ++i) {
        const auto& c = clauses[static_cast<size_t>(i)];
        if (c.kind == 0) continue;
        for (int l = c.first; l <= c.last; ++l) {
            ratio[static_cast<size_t>(l)] = c.tau;
            cap[static_cast<size_t>(l)] = c.cap;
        }
    }
    policy.layer_ratio = ratio;
    policy.layer_mass_cap = cap;
    policy.has_layer_spec = true;
    if (policy.max_skip <= 0) policy.max_skip = 1;
    return true;
}

// on_cpu[r] marks experts that would be evaluated on the CPU. Sets skip[r] and returns the number
// of skipped experts; with renormalize, rescales w[] in place when anything was skipped.
inline int apply_tail_skip(const TailSkipPolicy& policy, float* w, const bool* on_cpu, int k, bool* skip) {
    for (int r = 0; r < k; ++r) skip[r] = false;
    if (!policy.enabled() || k < 2) return 0;
    float sum = 0.0f;
    int top = 0;
    for (int r = 0; r < k; ++r) {
        sum += w[r];
        if (w[r] > w[top]) top = r;
    }
    const float threshold = policy.ratio * sum;
    const bool capped = policy.mass_cap > 0.0f;
    const float mass_limit = capped ? policy.mass_cap * sum : 0.0f;
    float dropped = 0.0f;
    int skipped = 0;
    while (skipped < policy.max_skip && skipped + 1 < k) {
        int pick = -1;
        for (int r = 0; r < k; ++r) {
            // Ties go to the later route, which the router ranked lower.
            if (r == top || skip[r] || !on_cpu[r] || !(w[r] < threshold)) continue;
            if (pick < 0 || w[r] <= w[pick]) pick = r;
        }
        if (pick < 0) break;
        // The weakest candidate is picked first, so once it would cross the cap every other one would too.
        if (capped && dropped + w[pick] > mass_limit) break;
        skip[pick] = true;
        dropped += w[pick];
        ++skipped;
    }
    if (skipped && policy.renormalize) {
        float kept = 0.0f;
        for (int r = 0; r < k; ++r) {
            if (!skip[r]) kept += w[r];
        }
        const float scale = sum / kept;
        for (int r = 0; r < k; ++r) {
            if (!skip[r]) w[r] *= scale;
        }
    }
    return skipped;
}

} // namespace dsv41
