#include <rdna4/autotuner.hpp>
#include <rdna4/calibration_v3.hpp>
#include <rdna4/kernels/gguf_rows.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace rdna4 {
namespace {
constexpr auto kSchema = "mofu-autotune-v1";
constexpr std::size_t kMaxFile = 1024u * 1024u;
constexpr std::size_t kMaxKeys = 32, kMaxEntries = 4096, kMaxWord = 128;

constexpr const char* kOps[]{"gemv", "verify", "prefill", "glu", "moe_expert", "lm_head", "moe_transfer"};

bool word_ok(std::string_view word) {
    return !word.empty() && word.size() <= kMaxWord &&
           std::none_of(word.begin(), word.end(), [](unsigned char c) { return c <= ' ' || c == 0x7f; });
}
bool hex_key_ok(std::string_view key) {
    return key.size() == 16 && key.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}
bool time_ok(double us) { return std::isfinite(us) && us >= 0.0; }

bool valid(const AutotuneCacheKey& k) {
    return hex_key_ok(k.hw_key) && word_ok(k.driver_version) && word_ok(k.engine_build_id) && word_ok(k.model_fingerprint) &&
           word_ok(k.tensor_signature) && word_ok(k.speculative_mode);
}
bool valid(const AutotuneEntry& e) {
    const auto& s = e.shape;
    return word_ok(s.backend) && word_ok(s.qtype_sig) && word_ok(s.input_fmt) && word_ok(s.accum_fmt) && word_ok(e.candidate_id) &&
           time_ok(e.median_us) && time_ok(e.default_median_us);
}

std::string percent(double fraction) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(1) << fraction * 100.0 << '%';
    return out.str();
}

double quantile(const std::vector<double>& sorted, double q) {
    const double at = q * double(sorted.size() - 1);
    const auto low = static_cast<std::size_t>(at);
    const auto high = std::min(low + 1, sorted.size() - 1);
    return sorted[low] + (sorted[high] - sorted[low]) * (at - double(low));
}

// The keys of one file, the newest first.
using Sections = std::vector<AutotuneCache>;

std::string encode(std::string_view hw_key, const Sections& sections) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10) << kSchema << '\n' << hw_key << '\n'
        << sections.size() << '\n';
    for (const auto& section : sections) {
        const auto& k = section.key;
        out << k.driver_version << ' ' << k.engine_build_id << ' ' << k.model_fingerprint << ' ' << k.tensor_signature << ' '
            << k.ctx_bucket << ' ' << k.vram_bucket_mib << ' ' << k.pin_bucket_mib << ' ' << k.speculative_mode << ' '
            << unsigned(k.reproducible) << ' ' << section.entries.size() << '\n';
        for (const auto& e : section.entries) {
            const auto& s = e.shape;
            out << s.backend << ' ' << op_kind_name(s.op) << ' ' << s.qtype_sig << ' ' << s.m << ' ' << s.n << ' ' << s.k << ' '
                << s.input_fmt << ' ' << s.accum_fmt << ' ' << e.candidate_id << ' ' << e.median_us << ' ' << e.default_median_us
                << '\n';
        }
    }
    const auto payload = out.str();
    return payload + detail::fnv1a_hex(payload) + '\n';
}

// Nothing unless the whole file is intact and written by encode() for this hardware.
std::optional<Sections> decode(const std::filesystem::path& directory, std::string_view hw_key) {
    if (!hex_key_ok(hw_key)) return {};
    const auto text = detail::read_small_file(autotune_cache_path(directory, hw_key), kMaxFile);
    std::istringstream in(text);
    in.imbue(std::locale::classic());
    std::string schema, saved_key;
    std::size_t count{};
    if (!(in >> schema >> saved_key >> count) || schema != kSchema || saved_key != hw_key || count > kMaxKeys) return {};
    Sections sections(count);
    for (auto& section : sections) {
        auto& k = section.key;
        k.hw_key = hw_key;
        unsigned reproducible{};
        std::size_t entries{};
        if (!(in >> k.driver_version >> k.engine_build_id >> k.model_fingerprint >> k.tensor_signature >> k.ctx_bucket >>
              k.vram_bucket_mib >> k.pin_bucket_mib >> k.speculative_mode >> reproducible >> entries) ||
            reproducible > 1 || entries > kMaxEntries || !valid(k))
            return {};
        k.reproducible = reproducible;
        section.entries.resize(entries);
        for (auto& e : section.entries) {
            auto& s = e.shape;
            std::string op;
            if (!(in >> s.backend >> op >> s.qtype_sig >> s.m >> s.n >> s.k >> s.input_fmt >> s.accum_fmt >> e.candidate_id >>
                  e.median_us >> e.default_median_us))
                return {};
            const auto kind = parse_op_kind(op);
            if (!kind || !valid(e)) return {};
            s.op = *kind;
        }
    }
    if (encode(hw_key, sections) != text) return {}; // Checksum, and nothing before or after.
    return sections;
}

// Why ctx excludes a candidate, empty if it does not.
std::string exclusion(const KernelCandidate& c, const TuneContext& ctx) {
    if (!c.eligible) return c.ineligible_reason.value_or("cannot run this shape");
    if (c.scratch_bytes > ctx.scratch_budget_bytes) return "needs more scratch memory than the budget";
    if (ctx.reproducible && c.precision != PrecisionClass::BitExact) return "not bit-exact under --reproducible";
    return {};
}

bool measured(const CandidateTiming& t) {
    return !t.samples_us.empty() && std::all_of(t.samples_us.begin(), t.samples_us.end(), [](double us) { return std::isfinite(us) && us > 0.0; });
}
} // namespace

std::vector<TensorTypeCount> tensor_type_inventory(const WeightIndex& w) {
    std::map<std::uint32_t, TensorTypeCount> types;
    for (const auto& t : w.tensors) {
        auto& row = types[t.type];
        row.type = t.type;
        ++row.tensors;
        row.bytes += t.bytes;
    }
    std::vector<TensorTypeCount> out;
    out.reserve(types.size());
    for (auto& [type, row] : types) {
        const std::string_view known = kernels::row_format(type).name;
        row.name = type == fitq_tensor_type ? "FITQ" : known != "?" ? std::string(known) : "type " + std::to_string(type);
        out.push_back(std::move(row));
    }
    return out;
}

std::string tensor_type_signature(std::span<const TensorTypeCount> inventory) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "mofu-tensor-types-v1\n";
    for (const auto& row : inventory) out << row.type << ' ' << row.tensors << ' ' << row.bytes << '\n';
    return detail::fnv1a_hex(out.str());
}
std::string tensor_type_signature(const WeightIndex& w) { return tensor_type_signature(tensor_type_inventory(w)); }

const char* autotune_mode_name(AutotuneMode mode) {
    switch (mode) {
    case AutotuneMode::Off: return "off";
    case AutotuneMode::Fast: return "fast";
    case AutotuneMode::Full: return "full";
    }
    return "off";
}
std::optional<AutotuneMode> parse_autotune_mode(std::string_view text) {
    for (const auto mode : {AutotuneMode::Off, AutotuneMode::Fast, AutotuneMode::Full})
        if (text == autotune_mode_name(mode)) return mode;
    return {};
}

const char* op_kind_name(OpKind op) {
    const auto i = std::size_t(op);
    return i < std::size(kOps) ? kOps[i] : "gemv";
}
std::optional<OpKind> parse_op_kind(std::string_view text) {
    for (std::size_t i = 0; i < std::size(kOps); ++i)
        if (text == kOps[i]) return OpKind(i);
    return {};
}

TuneContext TuneContext::for_mode(AutotuneMode mode) {
    TuneContext ctx;
    ctx.mode = mode;
    ctx.budget_ms = mode == AutotuneMode::Full ? 30000.0 : mode == AutotuneMode::Fast ? 3000.0 : 0.0;
    ctx.rounds = mode == AutotuneMode::Full ? 9 : 5;
    return ctx;
}

CandidateTiming summarize_timing(std::vector<double> samples_us) {
    CandidateTiming t;
    t.samples_us = std::move(samples_us);
    if (t.samples_us.empty()) return t;
    auto sorted = t.samples_us;
    std::sort(sorted.begin(), sorted.end());
    t.median_us = quantile(sorted, 0.5);
    t.p95_us = quantile(sorted, 0.95);
    t.iqr_us = quantile(sorted, 0.75) - quantile(sorted, 0.25);
    return t;
}

std::string promotion_failure(const CandidateTiming& base, const CandidateTiming& c) {
    const double gain = base.median_us - c.median_us;
    if (!(base.median_us > 0.0) || gain / base.median_us < kPromoteMedianGain)
        return "below 3% threshold (" + percent(base.median_us > 0.0 ? gain / base.median_us : 0.0) + " faster)";
    if (gain <= std::max(base.iqr_us, c.iqr_us)) return "within measurement jitter";
    if (c.p95_us > base.p95_us * (1.0 + kPromoteP95Slack))
        return "p95 regression > 5% (" + percent(c.p95_us / base.p95_us - 1.0) + ")";
    return {};
}

TuneDecision select_kernel(const KernelShapeKey& shape, std::span<const KernelCandidate> all, TuneContext& ctx,
                           const MeasureFn& measure, AutotuneCache* cache) {
    TuneDecision d;
    if (!ctx.explicit_override_id.empty()) {
        const auto& id = ctx.explicit_override_id;
        const auto it = std::find_if(all.begin(), all.end(), [&](const auto& c) { return c.id == id; });
        // Neither may quietly win: the user asked for both.
        if (it != all.end() && ctx.reproducible && it->precision != PrecisionClass::BitExact)
            throw std::invalid_argument("--reproducible conflicts with explicit LowBit8 override '" + id + "' (" + shape.backend + ' ' +
                                        op_kind_name(shape.op) + ' ' + shape.qtype_sig + "): unset the override or drop --reproducible");
        if (it == all.end()) d.rationale = "explicit override " + id + " is not a kernel of this shape";
        else if (!it->eligible) d.rationale = "explicit override " + id + " cannot run: " + it->ineligible_reason.value_or("ineligible");
        else {
            d.selected_id = id;
            d.used_default = it->is_default;
            d.rationale = "explicit user override";
        }
        return d;
    }

    std::vector<const KernelCandidate*> pool;
    std::string excluded;
    bool only_precision = false; // A candidate could run, but --reproducible left it out.
    for (const auto& c : all) {
        if (const auto why = exclusion(c, ctx); why.empty()) pool.push_back(&c);
        else {
            excluded += (excluded.empty() ? "" : "; ") + c.id + ": " + why;
            only_precision = only_precision || (c.eligible && c.scratch_bytes <= ctx.scratch_budget_bytes);
        }
    }
    if (pool.empty()) {
        d.rationale = "no eligible kernel" + (excluded.empty() ? std::string{} : " (" + excluded + ")") +
                      (only_precision ? "; no bit-exact kernel exists for this shape, so the backend keeps its default, "
                                        "which --reproducible does not make bit-exact"
                                      : "; the format is refused, not quantized again");
        return d;
    }
    const auto marked = std::find_if(pool.begin(), pool.end(), [](const auto* c) { return c->is_default; });
    const KernelCandidate* base = marked != pool.end() ? *marked : pool.front();
    const auto choose = [&](const KernelCandidate* c, std::string why) {
        d.selected_id = c->id;
        d.used_default = c == base;
        d.rationale = std::move(why);
        return d;
    };
    if (pool.size() == 1) return choose(base, excluded.empty() ? "single eligible candidate" : "single eligible candidate (excluded: " + excluded + ")");
    if (ctx.mode == AutotuneMode::Off) return choose(base, "autotune disabled; using default");

    std::string stale;
    if (cache) {
        if (const auto* hit = cache->find(shape)) {
            const auto it = std::find_if(pool.begin(), pool.end(), [&](const auto* c) { return c->id == hit->candidate_id; });
            if (it != pool.end()) {
                d.from_cache = true;
                d.median_us = hit->median_us;
                d.default_median_us = hit->default_median_us;
                d.gain_pct = hit->default_median_us > 0.0 ? (1.0 - hit->median_us / hit->default_median_us) * 100.0 : 0.0;
                return choose(*it, "cached selection");
            }
            stale = "cached " + hit->candidate_id + " is no longer eligible; ";
            cache->erase(shape);
        }
    }
    if (ctx.remaining_ms() <= 0.0) return choose(base, stale + "autotune time budget exhausted; kept default");

    std::vector<std::vector<double>> samples(pool.size());
    double reported_us = 0.0;
    const auto start = std::chrono::steady_clock::now();
    for (unsigned round = 0; round < std::max(ctx.rounds, 1u); ++round)
        for (std::size_t i = 0; i < pool.size(); ++i) {
            const auto at = (i + round) % pool.size();
            for (const double us : measure(*pool[at], ctx.warmup_iters, ctx.timed_iters)) {
                if (std::isfinite(us) && us > 0.0) reported_us += us;
                samples[at].push_back(us);
            }
        }
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    // A synchronous callback reports less than the wall time; one that only reads back GPU timestamps may report more.
    ctx.spent_ms += std::max(wall_ms, reported_us / 1000.0);

    std::vector<CandidateTiming> timing;
    timing.reserve(pool.size());
    for (auto& s : samples) timing.push_back(summarize_timing(std::move(s)));
    const auto base_at = std::size_t(std::find(pool.begin(), pool.end(), base) - pool.begin());
    const auto& base_time = timing[base_at];
    if (!measured(base_time)) return choose(base, stale + "default kernel could not be measured; kept default");
    d.default_median_us = d.median_us = base_time.median_us;

    std::optional<std::size_t> best, fastest;
    for (std::size_t i = 0; i < pool.size(); ++i) {
        if (i == base_at || !measured(timing[i])) continue;
        if (!fastest || timing[i].median_us < timing[*fastest].median_us) fastest = i;
        if (promotion_failure(base_time, timing[i]).empty() && (!best || timing[i].median_us < timing[*best].median_us)) best = i;
    }
    const auto record = [&] {
        if (cache) cache->put({shape, d.selected_id, d.median_us, d.default_median_us});
        return d;
    };
    if (best) {
        d.median_us = timing[*best].median_us;
        d.gain_pct = (1.0 - d.median_us / d.default_median_us) * 100.0;
        choose(pool[*best], stale + "adopted " + pool[*best]->id + ": median " + percent(d.gain_pct / 100.0) + " faster than " + base->id);
        return record();
    }
    if (!fastest) return choose(base, stale + "no other kernel could be measured; kept default");
    choose(base, stale + "kept default " + base->id + ": " + pool[*fastest]->id + " " + promotion_failure(base_time, timing[*fastest]));
    return record();
}

unsigned autotune_ctx_bucket(unsigned context) {
    constexpr unsigned kTop = 1u << 31;
    return context > kTop ? kTop : std::max(256u, std::bit_ceil(context));
}
std::uint64_t autotune_mib_bucket(Bytes limit) {
    constexpr Bytes kStep = 512 * MiB;
    return limit ? (limit / kStep + (limit % kStep != 0)) * (kStep / MiB) : 0;
}

AutotuneCacheKey autotune_cache_key(const HardwareProfile& h, std::string_view build_id, const WeightIndex& w, unsigned context,
                                    Bytes vram_limit, Bytes pin_limit, std::string_view speculative_mode, bool reproducible) {
    AutotuneCacheKey k;
    k.hw_key = calibration_key_v3(h, build_id);
    auto gpus = h.gpus;
    std::sort(gpus.begin(), gpus.end(), [](const auto& a, const auto& b) { return a.pci_bus < b.pci_bus; });
    for (const auto& gpu : gpus) k.driver_version += (k.driver_version.empty() ? "" : "+") + std::to_string(gpu.driver_version);
    if (k.driver_version.empty()) k.driver_version = "none";
    k.engine_build_id = build_id;
    k.model_fingerprint = model_fingerprint(w);
    k.tensor_signature = tensor_type_signature(w);
    k.ctx_bucket = autotune_ctx_bucket(context);
    k.vram_bucket_mib = autotune_mib_bucket(vram_limit);
    k.pin_bucket_mib = autotune_mib_bucket(pin_limit);
    k.speculative_mode = speculative_mode;
    k.reproducible = reproducible;
    return k;
}

const AutotuneEntry* AutotuneCache::find(const KernelShapeKey& shape) const {
    const auto it = std::find_if(entries.begin(), entries.end(), [&](const auto& e) { return e.shape == shape; });
    return it == entries.end() ? nullptr : &*it;
}
void AutotuneCache::put(AutotuneEntry entry) {
    const auto it = std::find_if(entries.begin(), entries.end(), [&](const auto& e) { return e.shape == entry.shape; });
    if (it != entries.end()) *it = std::move(entry);
    else entries.push_back(std::move(entry));
}
bool AutotuneCache::erase(const KernelShapeKey& shape) {
    return std::erase_if(entries, [&](const auto& e) { return e.shape == shape; }) != 0;
}

std::filesystem::path autotune_cache_path(const std::filesystem::path& directory, std::string_view hw_key) {
    return directory / ("autotune-v1-" + std::string(hw_key) + ".txt");
}

bool read_autotune_cache(const std::filesystem::path& directory, const AutotuneCacheKey& key, AutotuneCache& out) {
    if (!valid(key)) return false;
    auto sections = decode(directory, key.hw_key);
    if (!sections) return false;
    const auto it = std::find_if(sections->begin(), sections->end(), [&](const auto& s) { return s.key == key; });
    if (it == sections->end()) return false;
    out = std::move(*it);
    return true;
}

bool write_autotune_cache(const std::filesystem::path& directory, const AutotuneCache& cache) {
    if (!valid(cache.key) || cache.entries.size() > kMaxEntries ||
        !std::all_of(cache.entries.begin(), cache.entries.end(), [](const auto& e) { return valid(e); }))
        return false;
    // Another process may write the same file meanwhile. The rename keeps the file whole; a lost key is measured again.
    auto sections = decode(directory, cache.key.hw_key).value_or(Sections{});
    std::erase_if(sections, [&](const auto& s) { return s.key == cache.key; });
    sections.insert(sections.begin(), cache);
    if (sections.size() > kMaxKeys) sections.resize(kMaxKeys);
    auto text = encode(cache.key.hw_key, sections);
    while (text.size() > kMaxFile && sections.size() > 1) {
        sections.pop_back();
        text = encode(cache.key.hw_key, sections);
    }
    return text.size() <= kMaxFile && detail::replace_file(autotune_cache_path(directory, cache.key.hw_key), text);
}

std::shared_ptr<const AutotuneConfig> make_autotune_config(AutotuneMode mode, bool reproducible, const HardwareProfile& h,
                                                           std::filesystem::path directory, std::string_view build_id,
                                                           const WeightIndex& w, unsigned context, Bytes vram_limit, Bytes pin_limit,
                                                           std::string_view speculative_mode) {
    if (mode == AutotuneMode::Off && !reproducible) return nullptr;
    auto config = std::make_shared<AutotuneConfig>();
    config->mode = mode;
    config->reproducible = reproducible;
    // Nothing to keep without measurements, and nothing to read back.
    if (mode == AutotuneMode::Off || build_id.empty()) return config;
    config->key = autotune_cache_key(h, build_id, w, context, vram_limit, pin_limit, speculative_mode.empty() ? "none" : speculative_mode,
                                     reproducible);
    if (!config->key.hw_key.empty() && !config->key.model_fingerprint.empty()) config->directory = std::move(directory);
    return config;
}

std::string env_override(const char* variable, std::string_view on_id, std::string_view off_id) {
    const char* v = std::getenv(variable);
    if (!v || !*v) return {};
    return std::string(std::atoi(v) != 0 ? on_id : off_id);
}

std::string describe_decision(const KernelShapeKey& s, const TuneDecision& d) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "[autotune] " << s.backend << ' ' << op_kind_name(s.op) << ' ' << s.qtype_sig << " m=" << s.m << " n=" << s.n << " k=" << s.k
        << ": ";
    if (!d.ok()) {
        out << "default kept (" << d.rationale << ')';
        return out.str();
    }
    out << d.selected_id << (d.used_default ? " (default" : " (") << (d.used_default ? ", " : "")
        << (d.from_cache ? "cache hit" : d.median_us > 0.0 ? "measured" : "not measured");
    if (d.median_us > 0.0) out << ", " << std::fixed << std::setprecision(1) << d.median_us << " us, gain " << d.gain_pct << '%';
    out << "): " << d.rationale;
    return out.str();
}

AutotuneSession::AutotuneSession(const AutotuneConfig& config) : config_(config), context_(TuneContext::for_mode(config.mode)) {
    context_.reproducible = config.reproducible;
    cache_.key = config.key;
    if (!config_.directory.empty()) cached_ = read_autotune_cache(config_.directory, config_.key, cache_);
    if (!cached_) cache_ = {config.key, {}};
}

AutotuneSession::~AutotuneSession() {
    try {
        (void)save();
    } catch (...) {
    }
}

TuneDecision AutotuneSession::select(const KernelShapeKey& shape, std::span<const KernelCandidate> candidates, const MeasureFn& measure,
                                     std::string_view override_id) {
    auto ctx = context_;
    ctx.explicit_override_id = override_id;
    const bool keep = !config_.directory.empty();
    const auto before = keep ? cache_.entries.size() : 0;
    const auto* old = keep ? cache_.find(shape) : nullptr;
    const auto old_id = old ? old->candidate_id : std::string{};
    auto d = select_kernel(shape, candidates, ctx, measure, keep ? &cache_ : nullptr);
    context_.spent_ms = ctx.spent_ms;
    if (keep) {
        const auto* now = cache_.find(shape);
        dirty_ = dirty_ || cache_.entries.size() != before || (now ? now->candidate_id : std::string{}) != old_id || (now && !d.from_cache);
    }
    if (measuring()) std::fprintf(stderr, "%s\n", describe_decision(shape, d).c_str());
    return d;
}

bool AutotuneSession::save() {
    if (!dirty_ || config_.directory.empty()) return true;
    std::error_code ec;
    std::filesystem::create_directories(config_.directory, ec);
    const bool ok = write_autotune_cache(config_.directory, cache_);
    if (ok) dirty_ = false;
    return ok;
}
} // namespace rdna4
