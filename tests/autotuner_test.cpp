// The kernel autotuner without a GPU: selection rules, measurement order, the cache file and the tensor inventory.
#include <rdna4/autotuner.hpp>
#include <rdna4/json.hpp>
#include <rdna4/kernels/gguf_rows.hpp>
#include <rdna4/plan.hpp>
#include <rdna4/runtime/autotune_timer.hpp>
#include "../backends/nemochonk/readable.hpp"
#include "../backends/nemochonk/transfer_tune.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

using namespace rdna4;
namespace fs = std::filesystem;
namespace {
#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

bool has(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

KernelCandidate candidate(std::string id, bool is_default = false, PrecisionClass precision = PrecisionClass::BitExact,
                          Bytes scratch = 0) {
    KernelCandidate c;
    c.id = id;
    c.label = id;
    c.precision = precision;
    c.scratch_bytes = scratch;
    c.is_default = is_default;
    return c;
}

KernelShapeKey shape(std::uint32_t n = 4096) { return {"qwen35", OpKind::Gemv, "Q4_K", 1, n, 4096, "q8_1", "f32"}; }

// Each call returns the same samples of a candidate, and records which one ran.
struct Bench {
    std::map<std::string, std::vector<double>> samples;
    std::string order;
    unsigned calls{};
    MeasureFn fn() {
        return [this](const KernelCandidate& c, unsigned, unsigned) {
            ++calls;
            order += c.id;
            return samples.at(c.id);
        };
    }
};

TuneContext fast() {
    auto ctx = TuneContext::for_mode(AutotuneMode::Fast);
    REQUIRE(ctx.budget_ms == 3000.0 && ctx.rounds >= 5);
    return ctx;
}

void test_timing() {
    const auto t = summarize_timing({5, 1, 4, 2, 3});
    REQUIRE(t.median_us == 3 && t.iqr_us == 2 && std::abs(t.p95_us - 4.8) < 1e-9 && t.samples_us.size() == 5);
    const auto empty = summarize_timing({});
    REQUIRE(empty.median_us == 0 && empty.p95_us == 0 && empty.iqr_us == 0);
    REQUIRE(TuneContext::for_mode(AutotuneMode::Full).budget_ms == 30000.0);
    REQUIRE(TuneContext::for_mode(AutotuneMode::Off).mode == AutotuneMode::Off);
    REQUIRE(TuneContext{}.mode == AutotuneMode::Off && UserRequest{}.autotune == AutotuneMode::Off);
}

void test_filters() {
    Bench bench;
    bench.samples = {{"a", {100}}, {"b", {50}}, {"c", {40}}};
    auto ctx = fast();

    // One candidate left: chosen without a measurement.
    std::vector<KernelCandidate> two{candidate("a", true), candidate("b")};
    two[1].eligible = false;
    two[1].ineligible_reason = "rows of 4096 only";
    auto d = select_kernel(shape(), two, ctx, bench.fn());
    // The reason names what was left out and why, so that stderr shows it.
    REQUIRE(d.ok() && d.selected_id == "a" && d.used_default && d.rationale == "single eligible candidate (excluded: b: rows of 4096 only)" &&
            bench.calls == 0);

    // A non-default single candidate is still the choice.
    two[0].eligible = false;
    two[1].eligible = true;
    d = select_kernel(shape(), two, ctx, bench.fn());
    REQUIRE(d.selected_id == "b" && d.rationale == "single eligible candidate (excluded: a: cannot run this shape)" && bench.calls == 0);

    // None: refused, nothing quantized again.
    two[1].eligible = false;
    d = select_kernel(shape(), two, ctx, bench.fn());
    REQUIRE(!d.ok() && has(d.rationale, "no eligible kernel") && has(d.rationale, "rows of 4096 only") &&
            has(d.rationale, "not quantized again") && bench.calls == 0);

    // The override wins over a faster kernel and over autotuning.
    const std::vector<KernelCandidate> three{candidate("a", true), candidate("b"), candidate("c")};
    ctx.explicit_override_id = "b";
    d = select_kernel(shape(), three, ctx, bench.fn());
    REQUIRE(d.selected_id == "b" && !d.used_default && d.rationale == "explicit user override" && bench.calls == 0);
    ctx.explicit_override_id = "missing";
    d = select_kernel(shape(), three, ctx, bench.fn());
    REQUIRE(!d.ok() && has(d.rationale, "missing") && bench.calls == 0);
    ctx.explicit_override_id.clear();

    // --reproducible keeps the bit-exact kernels only, and never measures the others.
    const std::vector<KernelCandidate> mixed{candidate("a", true), candidate("b", false, PrecisionClass::LowBit8), candidate("c")};
    ctx.reproducible = true;
    d = select_kernel(shape(), mixed, ctx, bench.fn());
    REQUIRE(d.selected_id == "c" && !has(bench.order, "b") && bench.calls > 0);
    const std::vector<KernelCandidate> low{candidate("a", true), candidate("b", false, PrecisionClass::LowBit8)};
    bench.calls = 0;
    d = select_kernel(shape(), low, ctx, bench.fn());
    REQUIRE(d.selected_id == "a" && d.rationale == "single eligible candidate (excluded: b: not bit-exact under --reproducible)" &&
            bench.calls == 0);
    // An explicit LowBit8 choice under --reproducible is an error, not a quiet switch; a bit-exact one stands.
    ctx.explicit_override_id = "b";
    bench.calls = 0;
    bool conflict = false;
    try {
        (void)select_kernel(shape(), mixed, ctx, bench.fn());
    } catch (const std::invalid_argument& e) {
        conflict = has(e.what(), "--reproducible conflicts with explicit LowBit8 override 'b'");
    }
    REQUIRE(conflict && bench.calls == 0);
    ctx.explicit_override_id = "c";
    d = select_kernel(shape(), mixed, ctx, bench.fn());
    REQUIRE(d.selected_id == "c" && d.rationale == "explicit user override" && bench.calls == 0);
    ctx.explicit_override_id.clear();
    // Only LowBit8 kernels could run: the backend keeps its default, and the reason says that, not that it refused.
    const std::vector<KernelCandidate> eights{candidate("a", true, PrecisionClass::LowBit8), candidate("b", false, PrecisionClass::LowBit8)};
    d = select_kernel(shape(), eights, ctx, bench.fn());
    REQUIRE(!d.ok() && has(d.rationale, "no bit-exact kernel exists") && has(d.rationale, "keeps its default") &&
            !has(d.rationale, "refused") && bench.calls == 0);
    ctx.reproducible = false;
    d = select_kernel(shape(), low, ctx, bench.fn());
    REQUIRE(d.selected_id == "b" && bench.calls > 0);

    // Scratch budget.
    const std::vector<KernelCandidate> big{candidate("a", true), candidate("b", false, PrecisionClass::BitExact, 1024 * MiB), candidate("c")};
    ctx.scratch_budget_bytes = 64 * MiB;
    bench.order.clear();
    d = select_kernel(shape(), big, ctx, bench.fn());
    REQUIRE(d.selected_id == "c" && !has(bench.order, "b"));
    std::vector<KernelCandidate> only_big{candidate("a", true), candidate("b", false, PrecisionClass::BitExact, 1024 * MiB)};
    bench.calls = 0;
    d = select_kernel(shape(), only_big, ctx, bench.fn());
    REQUIRE(d.selected_id == "a" && d.rationale == "single eligible candidate (excluded: b: needs more scratch memory than the budget)" &&
            bench.calls == 0);
    // Nothing left out: the reason stays as it was.
    const std::vector<KernelCandidate> one{candidate("a", true)};
    d = select_kernel(shape(), one, ctx, bench.fn());
    REQUIRE(d.rationale == "single eligible candidate" && bench.calls == 0);
    only_big[0].eligible = false;
    d = select_kernel(shape(), only_big, ctx, bench.fn());
    REQUIRE(!d.ok() && has(d.rationale, "scratch"));

    // Off: the default, unmeasured.
    auto off = TuneContext::for_mode(AutotuneMode::Off);
    bench.calls = 0;
    d = select_kernel(shape(), three, off, bench.fn());
    REQUIRE(d.selected_id == "a" && d.used_default && d.rationale == "autotune disabled; using default" && bench.calls == 0);
}

// Default: median 100, IQR 1, p95 100.5.
const std::vector<double> kDefault{100, 100.5, 99.5};

TuneDecision race(const std::vector<double>& fast_samples, const std::vector<double>& default_samples = kDefault) {
    Bench bench;
    bench.samples = {{"base", default_samples}, {"new", fast_samples}};
    auto ctx = fast();
    const std::vector<KernelCandidate> pair{candidate("base", true), candidate("new")};
    auto d = select_kernel(shape(), pair, ctx, bench.fn());
    REQUIRE(bench.calls == 2 * ctx.rounds && ctx.spent_ms > 0);
    return d;
}

void test_promotion() {
    auto d = race({95, 95.5, 94.5});
    REQUIRE(d.selected_id == "new" && !d.used_default && !d.from_cache && d.median_us == 95 && d.default_median_us == 100 &&
            std::abs(d.gain_pct - 5.0) < 1e-9 && has(d.rationale, "adopted new"));

    d = race({98, 98.5, 97.5});
    REQUIRE(d.selected_id == "base" && d.used_default && has(d.rationale, "below 3% threshold") && d.default_median_us == 100);

    // 5% faster, but the default spreads over 20.
    d = race({95, 95.5, 94.5}, {100, 90, 110});
    REQUIRE(d.selected_id == "base" && has(d.rationale, "within measurement jitter"));

    // 5% faster in the median, a fifth of the calls 30% slower.
    d = race({95, 95, 95, 95, 130});
    REQUIRE(d.selected_id == "base" && has(d.rationale, "p95 regression > 5%"));

    // Slower: below the threshold too.
    d = race({120, 120, 120});
    REQUIRE(d.selected_id == "base" && has(d.rationale, "below 3% threshold"));

    // A default that cannot be measured stays.
    d = race({95, 95, 95}, {0, 0, 0});
    REQUIRE(d.selected_id == "base" && has(d.rationale, "could not be measured"));

    // Of two that pass, the faster.
    Bench bench;
    bench.samples = {{"a", kDefault}, {"b", {95, 95, 95}}, {"c", {90, 90, 90}}};
    auto ctx = fast();
    const std::vector<KernelCandidate> three{candidate("a", true), candidate("b"), candidate("c")};
    REQUIRE(select_kernel(shape(), three, ctx, bench.fn()).selected_id == "c");

    const CandidateTiming base = summarize_timing({100, 100, 100}), close = summarize_timing({97.5, 97.5, 97.5});
    REQUIRE(has(promotion_failure(base, close), "below 3%") && promotion_failure(base, summarize_timing({96, 96, 96})).empty());
}

void test_order_and_budget() {
    Bench bench;
    bench.samples = {{"A", {10}}, {"B", {10}}, {"C", {10}}};
    auto ctx = fast();
    ctx.rounds = 4;
    const std::vector<KernelCandidate> pair{candidate("A", true), candidate("B")};
    (void)select_kernel(shape(), pair, ctx, bench.fn());
    REQUIRE(bench.order == "ABBAABBA");
    bench.order.clear();
    ctx.rounds = 3;
    const std::vector<KernelCandidate> three{candidate("A", true), candidate("B"), candidate("C")};
    (void)select_kernel(shape(), three, ctx, bench.fn());
    REQUIRE(bench.order == "ABCBCACAB");

    // 5 rounds of 3 ms and 2.7 ms reported: the 10 ms budget runs out after the first shape.
    bench.samples = {{"A", {1000, 1000, 1000}}, {"B", {900, 900, 900}}};
    ctx = fast();
    ctx.budget_ms = 10;
    bench.calls = 0;
    auto d = select_kernel(shape(1024), pair, ctx, bench.fn());
    REQUIRE(d.selected_id == "B" && bench.calls == 10 && ctx.spent_ms >= 28.5 && ctx.remaining_ms() < 0);
    for (std::uint32_t n : {2048u, 4096u}) {
        d = select_kernel(shape(n), pair, ctx, bench.fn());
        REQUIRE(d.selected_id == "A" && d.used_default && d.rationale == "autotune time budget exhausted; kept default");
    }
    REQUIRE(bench.calls == 10);
}

void test_cached_selection() {
    Bench bench;
    bench.samples = {{"a", kDefault}, {"b", {90, 90, 90}}};
    auto ctx = fast();
    AutotuneCache cache;
    const std::vector<KernelCandidate> pair{candidate("a", true), candidate("b")};
    auto d = select_kernel(shape(), pair, ctx, bench.fn(), &cache);
    REQUIRE(d.selected_id == "b" && cache.entries.size() == 1 && cache.find(shape())->candidate_id == "b");
    const auto calls = bench.calls;
    d = select_kernel(shape(), pair, ctx, bench.fn(), &cache);
    REQUIRE(d.selected_id == "b" && d.from_cache && d.rationale == "cached selection" && d.median_us == 90 && bench.calls == calls);

    // A cached kernel that cannot run any more: measured again.
    auto ineligible = pair;
    ineligible[1].eligible = false;
    ineligible.push_back(candidate("c"));
    bench.samples["c"] = {99, 99, 99};
    d = select_kernel(shape(), ineligible, ctx, bench.fn(), &cache);
    REQUIRE(!d.from_cache && d.selected_id == "a" && has(d.rationale, "no longer eligible") && bench.calls > calls &&
            cache.find(shape())->candidate_id == "a");
    // Off ignores the cache.
    auto off = TuneContext::for_mode(AutotuneMode::Off);
    cache.put({shape(), "b", 90, 100});
    REQUIRE(select_kernel(shape(), pair, off, bench.fn(), &cache).selected_id == "a");
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("mofu-autotuner-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
void spit(const fs::path& p, std::string_view text) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << text;
}

AutotuneCacheKey cache_key() {
    AutotuneCacheKey k;
    k.hw_key = "0123456789abcdef";
    k.driver_version = "32.0.21001";
    k.engine_build_id = "00000000feedbeef";
    k.model_fingerprint = "1111222233334444";
    k.tensor_signature = "aaaabbbbccccdddd";
    k.ctx_bucket = 8192;
    k.vram_bucket_mib = 12288;
    k.pin_bucket_mib = 0;
    k.speculative_mode = "mtp";
    return k;
}

void test_cache_file() {
    TempDir dir;
    AutotuneCache cache;
    cache.key = cache_key();
    cache.put({shape(), "q4k_wide", 81.25, 100.0 / 3.0});
    cache.put({{"gemma4", OpKind::MoeExpert, "Q4_K+Q6_K", 8, 2816, 704, "q8_1", "f32"}, "rows8", 12.5, 13});
    AutotuneCache out;
    REQUIRE(!read_autotune_cache(dir.path, cache.key, out)); // Missing.
    REQUIRE(write_autotune_cache(dir.path, cache));
    const auto file = autotune_cache_path(dir.path, cache.key.hw_key);
    REQUIRE(file.filename() == "autotune-v1-0123456789abcdef.txt" && fs::exists(file));
    REQUIRE(read_autotune_cache(dir.path, cache.key, out));
    REQUIRE(out.key == cache.key && out.entries.size() == 2 && out.find(shape())->candidate_id == "q4k_wide" &&
            out.find(shape())->default_median_us == 100.0 / 3.0 && out.entries[1].shape.op == OpKind::MoeExpert &&
            out.entries[1].shape.qtype_sig == "Q4_K+Q6_K");
    // Nothing but the cache file: the temporary one was renamed.
    REQUIRE(std::distance(fs::directory_iterator(dir.path), fs::directory_iterator{}) == 1);

    // Any other key misses.
    const auto misses = [&](auto change) {
        auto other = cache.key;
        change(other);
        AutotuneCache unused;
        return !read_autotune_cache(dir.path, other, unused);
    };
    REQUIRE(misses([](auto& k) { k.driver_version = "32.0.21002"; }));
    REQUIRE(misses([](auto& k) { k.engine_build_id = "00000000feedbeee"; }));
    REQUIRE(misses([](auto& k) { k.model_fingerprint = "1111222233334445"; }));
    REQUIRE(misses([](auto& k) { k.tensor_signature = "aaaabbbbccccddde"; }));
    REQUIRE(misses([](auto& k) { k.reproducible = true; }));
    REQUIRE(misses([](auto& k) { k.ctx_bucket = 16384; }));
    REQUIRE(misses([](auto& k) { k.vram_bucket_mib = 0; }));
    REQUIRE(misses([](auto& k) { k.pin_bucket_mib = 4096; }));
    REQUIRE(misses([](auto& k) { k.speculative_mode = "none"; }));
    REQUIRE(misses([](auto& k) { k.hw_key = "0123456789abcdee"; }));

    // Another key of the same hardware joins the file, the newest first; rewriting a key replaces only its choices.
    AutotuneCache repro;
    repro.key = cache.key;
    repro.key.reproducible = true;
    repro.put({shape(), "default", 100, 100});
    REQUIRE(write_autotune_cache(dir.path, repro));
    REQUIRE(read_autotune_cache(dir.path, repro.key, out) && out.entries.size() == 1 && out.entries[0].candidate_id == "default");
    REQUIRE(read_autotune_cache(dir.path, cache.key, out) && out.entries.size() == 2);
    cache.erase(shape());
    REQUIRE(write_autotune_cache(dir.path, cache));
    REQUIRE(read_autotune_cache(dir.path, cache.key, out) && out.entries.size() == 1 && !out.find(shape()));
    REQUIRE(read_autotune_cache(dir.path, repro.key, out));

    // Damage of any kind is a miss, and a write afterwards starts a clean file.
    const auto good = slurp(file);
    const auto broken = [&](std::string text) {
        spit(file, text);
        AutotuneCache unused;
        unused.entries.push_back({});
        const bool miss = !read_autotune_cache(dir.path, cache.key, unused) && unused.entries.size() == 1;
        spit(file, good);
        return miss;
    };
    auto digit = good;
    digit[digit.find("12.5")] = '7';
    REQUIRE(broken(digit));
    auto sum = good;
    sum[sum.size() - 2] = sum[sum.size() - 2] == '0' ? '1' : '0';
    REQUIRE(broken(sum));
    auto schema = good;
    schema.replace(0, std::string_view("mofu-autotune-v1").size(), "mofu-autotune-v2");
    REQUIRE(broken(schema));
    REQUIRE(broken(good.substr(0, good.size() / 2)));
    REQUIRE(broken(good + "extra\n"));
    REQUIRE(broken(""));
    REQUIRE(broken(std::string(2 * 1024 * 1024, 'x')));
    REQUIRE(read_autotune_cache(dir.path, cache.key, out));
    spit(file, "garbage");
    REQUIRE(write_autotune_cache(dir.path, cache) && read_autotune_cache(dir.path, cache.key, out));
    REQUIRE(!read_autotune_cache(dir.path, repro.key, out)); // Lost with the damaged file: measured again.

    // Words with blanks, bad keys and bad times are refused before anything is written.
    auto bad = cache;
    bad.key.speculative_mode = "two words";
    REQUIRE(!write_autotune_cache(dir.path, bad));
    bad = cache;
    bad.key.hw_key = "XYZ";
    REQUIRE(!write_autotune_cache(dir.path, bad));
    bad = cache;
    bad.key.model_fingerprint.clear();
    REQUIRE(!write_autotune_cache(dir.path, bad));
    bad = cache;
    bad.put({shape(1), "x", -1, 1});
    REQUIRE(!write_autotune_cache(dir.path, bad));
    REQUIRE(slurp(file).size() > 0 && read_autotune_cache(dir.path, cache.key, out));
}

HardwareProfile hardware_fixture() {
    HardwareProfile h{};
    h.threads = 2;
    h.total_ram = h.installed_ram = 64 * 1024 * MiB;
    h.topo = {2, 1, 1, 0, 1, {{0, 1, 0, false, 0}, {0, 1, 0, true, 1}}};
    GpuInfo card{};
    card.arch = "gfx1201";
    card.pci_bus = "0000:03:00.0";
    card.vram_total = 16 * 1024 * MiB;
    card.driver_version = 17;
    h.gpus = {card};
    return h;
}

// Q4_K, Q6_K, IQ4_XS, Q8_0, Q4_1, Q5_0 and Q5_1 matrices with F32 norms.
WeightIndex mixed_index() {
    WeightIndex w;
    w.model = {"autotune-test", 1, 1024}; // No planner: make_plan only describes the file.
    const auto add = [&](std::string name, std::uint32_t type, Bytes cols, Bytes rows) {
        const auto bytes = rows * kernels::row_size(type, std::int64_t(cols));
        REQUIRE(bytes > 0);
        w.tensors.push_back({std::move(name), type, 0, {cols, rows}, w.bytes, bytes});
        w.bytes += bytes;
    };
    add("token_embd.weight", 14, 1024, 4096);
    add("blk.0.attn_norm.weight", 0, 1024, 1);
    add("blk.0.attn_q.weight", 12, 1024, 1024);
    add("blk.0.attn_k.weight", 12, 1024, 512);
    add("blk.0.attn_v.weight", 14, 1024, 512);
    add("blk.0.attn_output.weight", 23, 1024, 1024);
    add("blk.0.ffn_gate.weight", 3, 1024, 4096);
    add("blk.0.ffn_up.weight", 6, 1024, 4096);
    add("blk.0.ffn_down.weight", 7, 4096, 1024);
    add("output.weight", 8, 1024, 4096);
    return w;
}

void test_inventory() {
    auto w = mixed_index();
    const auto inventory = tensor_type_inventory(w);
    std::vector<std::uint32_t> ids;
    for (const auto& row : inventory) ids.push_back(row.type);
    REQUIRE((ids == std::vector<std::uint32_t>{0, 3, 6, 7, 8, 12, 14, 23}));
    const auto row = [&](std::uint32_t type) { return *std::find_if(inventory.begin(), inventory.end(), [&](const auto& r) { return r.type == type; }); };
    REQUIRE(row(12).name == "Q4_K" && row(12).tensors == 2 && row(12).bytes == (1024 + 512) * 4 * 144);
    REQUIRE(row(14).name == "Q6_K" && row(14).tensors == 2 && row(14).bytes == (4096 + 512) * 4 * 210);
    REQUIRE(row(23).name == "IQ4_XS" && row(23).bytes == 1024 * 4 * 136);
    REQUIRE(row(8).name == "Q8_0" && row(8).bytes == 4096 * 32 * 34);
    REQUIRE(row(3).name == "Q4_1" && row(3).bytes == 4096 * 32 * 20);
    REQUIRE(row(6).name == "Q5_0" && row(6).bytes == 4096 * 32 * 22);
    REQUIRE(row(7).name == "Q5_1" && row(7).bytes == 1024 * 128 * 24);
    REQUIRE(row(0).name == "F32" && row(0).tensors == 1 && row(0).bytes == 4096);
    Bytes total = 0;
    for (const auto& r : inventory) total += r.bytes;
    REQUIRE(total == w.bytes);

    const auto signature = tensor_type_signature(w);
    REQUIRE(signature.size() == 16 && signature.find_first_not_of("0123456789abcdef") == std::string::npos);
    auto reordered = w;
    std::reverse(reordered.tensors.begin(), reordered.tensors.end());
    REQUIRE(tensor_type_signature(reordered) == signature);
    auto requantized = w;
    requantized.tensors.back().type = 12; // The same bytes in another type.
    REQUIRE(tensor_type_signature(requantized) != signature);
    auto resized = w;
    resized.tensors.back().bytes += 34;
    REQUIRE(tensor_type_signature(resized) != signature);
    REQUIRE(tensor_type_signature(WeightIndex{}) != signature && tensor_type_inventory(WeightIndex{}).empty());

    WeightIndex odd;
    odd.tensors.push_back({"fitq.part", fitq_tensor_type, 0, {}, 0, 10});
    odd.tensors.push_back({"future.weight", 99, 0, {}, 0, 5});
    const auto names = tensor_type_inventory(odd);
    REQUIRE(names.size() == 2 && names[0].name == "type 99" && names[1].name == "FITQ");

    // --plan-only shows the inventory and the mode.
    UserRequest u;
    u.autotune = AutotuneMode::Fast;
    const HardwareProfile h = hardware_fixture();
    auto no_gpu = h;
    no_gpu.gpus.clear();
    const auto plan = make_plan(no_gpu, nullptr, w, u);
    REQUIRE(plan.autotune == AutotuneMode::Fast && plan.tensor_signature == signature && plan.tensor_types.size() == inventory.size());
    const auto shown = json::parse(plan_json(plan, no_gpu, false, 0));
    REQUIRE(*json::string_member(&shown, "autotune") == "fast");
    const auto* types = json::member(&shown, "tensor_types");
    REQUIRE(types && *json::string_member(types, "signature") == signature);
    const auto* list = json::member(types, "types")->get_if<json::Array>();
    REQUIRE(list && list->size() == inventory.size() && *json::string_member(&(*list)[1], "name") == "Q4_1");
    REQUIRE(json::member(&(*list)[1], "bytes")->get_if<json::Number>()->spelling == std::to_string(row(3).bytes));
    const auto plain = json::parse(plan_json(make_plan(no_gpu, nullptr, w, UserRequest{}), no_gpu, false, 0));
    REQUIRE(*json::string_member(&plain, "autotune") == "off");
}

void test_cache_key() {
    TempDir dir;
    auto w = mixed_index();
    const auto h = hardware_fixture();
    // No readable file: no model fingerprint, so nothing is cached.
    auto k = autotune_cache_key(h, "00000000feedbeef", w, 5000, 12000 * MiB, 0, "none", false);
    REQUIRE(k.model_fingerprint.empty() && k.hw_key.size() == 16 && k.driver_version == "17");
    REQUIRE(k.ctx_bucket == 8192 && k.vram_bucket_mib == 12288 && k.pin_bucket_mib == 0 && k.tensor_signature == tensor_type_signature(w));
    AutotuneCache cache;
    cache.key = k;
    REQUIRE(!write_autotune_cache(dir.path, cache));

    const auto model = dir.path / "model.gguf";
    spit(model, std::string(4096, 'g'));
    w.files = {model};
    w.file_bytes = 4096;
    cache.key = autotune_cache_key(h, "00000000feedbeef", w, 5000, 12000 * MiB, 0, "none", false);
    cache.put({shape(), "a", 1, 1});
    REQUIRE(cache.key.model_fingerprint.size() == 16 && write_autotune_cache(dir.path, cache));
    AutotuneCache out;
    REQUIRE(read_autotune_cache(dir.path, autotune_cache_key(h, "00000000feedbeef", w, 8000, 11800 * MiB, 0, "none", false), out));
    auto updated = h;
    updated.gpus[0].driver_version = 18;
    const auto changed = autotune_cache_key(updated, "00000000feedbeef", w, 5000, 12000 * MiB, 0, "none", false);
    REQUIRE(changed.driver_version == "18" && changed.hw_key != cache.key.hw_key && !read_autotune_cache(dir.path, changed, out));
    REQUIRE(autotune_cache_key(h, "", w, 5000, 0, 0, "none", false).hw_key.empty());

    REQUIRE(autotune_ctx_bucket(0) == 256 && autotune_ctx_bucket(256) == 256 && autotune_ctx_bucket(257) == 512 &&
            autotune_ctx_bucket(1u << 20) == 1u << 20);
    REQUIRE(autotune_mib_bucket(0) == 0 && autotune_mib_bucket(1) == 512 && autotune_mib_bucket(512 * MiB) == 512 &&
            autotune_mib_bucket(513 * MiB) == 1024);
}

void test_cli() {
    REQUIRE(parse_autotune_mode("off") == AutotuneMode::Off && parse_autotune_mode("fast") == AutotuneMode::Fast &&
            parse_autotune_mode("full") == AutotuneMode::Full);
    for (const auto* bad : {"", "on", "FAST", "fast ", "quick", "1"}) REQUIRE(!parse_autotune_mode(bad));
    for (const auto mode : {AutotuneMode::Off, AutotuneMode::Fast, AutotuneMode::Full})
        REQUIRE(parse_autotune_mode(autotune_mode_name(mode)) == mode);
    for (const auto op : {OpKind::Gemv, OpKind::Verify, OpKind::Prefill, OpKind::Glu, OpKind::MoeExpert, OpKind::LmHead, OpKind::MoeTransfer})
        REQUIRE(parse_op_kind(op_kind_name(op)) == op);
    REQUIRE(!parse_op_kind("gemm"));
}

void test_layer_cycles() {
    std::array<int, 3> weights{};
    const std::array<const void*, 3> layers{&weights[0], &weights[1], &weights[2]};
    std::vector<const void*> seen;
    const auto samples = runtime::time_layers_host(layers, 1, 2, [&](const void* w) { seen.push_back(w); });
    REQUIRE(samples.size() == 2 && std::all_of(samples.begin(), samples.end(), [](double us) { return us >= 0; }));
    REQUIRE(seen.size() == 9);
    for (std::size_t i = 0; i < seen.size(); ++i) REQUIRE(seen[i] == layers[i % 3]);
    REQUIRE(runtime::time_layers_host({}, 1, 2, [](const void*) {}).empty());
    // A spread keeps the first and the last layer, in order, and all of them when there are few.
    std::array<int, 60> many{};
    std::vector<const void*> all;
    for (auto& w : many) all.push_back(&w);
    const auto six = runtime::spread_layers(all, 6);
    REQUIRE(six.size() == 6 && six.front() == all.front() && six.back() == all.back() && std::is_sorted(six.begin(), six.end()));
    REQUIRE(runtime::spread_layers(layers, 8).size() == 3 && runtime::spread_layers({}, 8).empty());
}

// The helpers of the backends: no configuration without --autotune or --reproducible, switches that win, a session that
// keeps its choices in the file of its key, and one line per shape.
void test_backend_helpers() {
    HardwareProfile h{};
    WeightIndex w{};
    REQUIRE(!make_autotune_config(AutotuneMode::Off, false, h, {}, "build", w, 4096, 0, 0, "none"));
    const auto repro = make_autotune_config(AutotuneMode::Off, true, h, {}, "build", w, 4096, 0, 0, "none");
    REQUIRE(repro && repro->reproducible && repro->mode == AutotuneMode::Off && repro->directory.empty());
#ifdef _WIN32
    _putenv_s("MOFU_AUTOTUNE_TEST_SWITCH", "0");
#else
    setenv("MOFU_AUTOTUNE_TEST_SWITCH", "0", 1);
#endif
    REQUIRE(env_override("MOFU_AUTOTUNE_TEST_SWITCH", "fp8", "fp16") == "fp16");
#ifdef _WIN32
    _putenv_s("MOFU_AUTOTUNE_TEST_SWITCH", "1");
#else
    setenv("MOFU_AUTOTUNE_TEST_SWITCH", "1", 1);
#endif
    REQUIRE(env_override("MOFU_AUTOTUNE_TEST_SWITCH", "fp8", "fp16") == "fp8");
    REQUIRE(env_override("MOFU_AUTOTUNE_TEST_UNSET", "fp8", "fp16").empty());

    const auto dir = fs::temp_directory_path() / "mofu-autotuner-helpers";
    fs::remove_all(dir);
    AutotuneConfig config;
    config.mode = AutotuneMode::Fast;
    config.directory = dir;
    config.key = {"0123456789abcdef", "1", "b", "0123456789abcdef", "0123456789abcdef", 4096, 0, 0, "none", false};
    const std::array cands{candidate("fast_one", true), candidate("other")};
    Bench bench;
    bench.samples = {{"fast_one", {10, 10, 10}}, {"other", {5, 5, 5}}};
    {
        AutotuneSession tune(config);
        const auto d = tune.select(shape(), cands, bench.fn());
        REQUIRE(d.selected_id == "other" && !d.from_cache && has(describe_decision(shape(), d), "other (measured"));
        REQUIRE(tune.save() && fs::exists(autotune_cache_path(dir, config.key.hw_key)));
    }
    {
        AutotuneSession tune(config);
        bench.calls = 0;
        const auto d = tune.select(shape(), cands, bench.fn());
        REQUIRE(d.from_cache && d.selected_id == "other" && !bench.calls && has(describe_decision(shape(), d), "cache hit"));
        const auto pick = tune.select(shape(), cands, bench.fn(), "fast_one");
        REQUIRE(pick.selected_id == "fast_one" && !bench.calls && has(pick.rationale, "explicit"));
    }
    {
        auto bit_exact = config;
        bit_exact.reproducible = true;
        bit_exact.key.reproducible = true;
        AutotuneSession tune(bit_exact);
        const std::array low{candidate("eight", true, PrecisionClass::LowBit8), candidate("sixteen")};
        const auto d = tune.select(shape(), low, bench.fn());
        REQUIRE(d.selected_id == "sixteen" && has(describe_decision(shape(), d), "single eligible"));
        const std::array none{candidate("eight", true, PrecisionClass::LowBit8)};
        REQUIRE(!tune.select(shape(), none, bench.fn()).ok());
        // MOFU_QWEN35_FP8=1 and the like with --reproducible.
        bool conflict = false;
        try {
            (void)tune.select(shape(), low, bench.fn(), "eight");
        } catch (const std::invalid_argument& e) {
            conflict = has(e.what(), "--reproducible conflicts with explicit LowBit8 override 'eight'");
        }
        REQUIRE(conflict);
        REQUIRE(tune.select(shape(), low, bench.fn(), "sixteen").selected_id == "sixteen");
    }
    fs::remove_all(dir);
}

const KernelCandidate& by_id(std::span<const KernelCandidate> list, std::string_view id) {
    const auto it = std::find_if(list.begin(), list.end(), [&](const auto& c) { return c.id == id; });
    REQUIRE(it != list.end());
    return *it;
}

// Step 4 of docs/quant-autotuner.ko.md (nemochonk/transfer_tune.hpp): the schedules of prompt expert transfers, which of
// them each file and placement may take, the choice through a session and its cache file.
void test_moe_transfer() {
    // Block formats (IQ2_XXS and the like): GPU only, so no CPU split; the chunking keeps every bit, with the mover or without.
    nc::TransferSetup block;
    block.block_experts = block.dynamic = true;
    const auto b = nc::transfer_candidates(block);
    REQUIRE(b.size() == 5 && b[0].id == "stage_full" && b[0].is_default && b[0].eligible);
    REQUIRE(std::count_if(b.begin(), b.end(), [](const auto& c) { return c.is_default; }) == 1);
    for (const char* id : {"stage_half", "stage_quarter"})
        REQUIRE(by_id(b, id).eligible && by_id(b, id).precision == PrecisionClass::BitExact);
    for (const char* id : {"gpu_stream_all", "cpu_split_wide"})
        REQUIRE(!by_id(b, id).eligible && has(by_id(b, id).ineligible_reason.value_or(""), "GPU only: no CPU split"));
    // The same under --reproducible: the chunking is bit-exact there.
    auto block_repro = block;
    block_repro.reproducible = true;
    REQUIRE(by_id(nc::transfer_candidates(block_repro), "stage_half").eligible);

    // MXFP4 with frozen placement: the chunk sizes are timed; the CPU split runs only where MOFU_NEMO_MOE_TRANSFER names it,
    // as the replay does not price it. The wider CPU share rounds activations to Q8_32.
    nc::TransferSetup frozen;
    const auto timed = nc::transfer_candidates(frozen);
    REQUIRE(by_id(timed, "stage_half").eligible && by_id(timed, "stage_quarter").eligible);
    for (const char* id : {"gpu_stream_all", "cpu_split_wide"})
        REQUIRE(!by_id(timed, id).eligible && has(by_id(timed, id).ineligible_reason.value_or(""), "only with MOFU_NEMO_MOE_TRANSFER"));
    auto named = frozen;
    named.overridden = true;
    const auto f = nc::transfer_candidates(named);
    REQUIRE(std::all_of(f.begin(), f.end(), [](const auto& c) { return c.eligible; }));
    REQUIRE(by_id(f, "cpu_split_wide").precision == PrecisionClass::LowBit8 && by_id(f, "gpu_stream_all").precision == PrecisionClass::BitExact);
    // MXFP4 with the mover running: the default itself moves, nothing is promoted over it, but an explicit choice can run.
    auto moving = frozen;
    moving.dynamic = true;
    const auto m = nc::transfer_candidates(moving);
    REQUIRE(m[0].eligible && std::none_of(m.begin() + 1, m.end(), [](const auto& c) { return c.eligible; }));
    REQUIRE(has(m[1].ineligible_reason.value_or(""), "mover running"));
    moving.overridden = true;
    REQUIRE(by_id(nc::transfer_candidates(moving), "stage_half").eligible);
    // MXFP4 under --reproducible keeps its schedule; MOFU_NEMO_PREFILL_GPU_SHARE fixes the split only.
    auto repro = frozen;
    repro.reproducible = repro.overridden = true;
    const auto r = nc::transfer_candidates(repro);
    REQUIRE(std::count_if(r.begin(), r.end(), [](const auto& c) { return c.eligible; }) == 1 && has(r[1].ineligible_reason.value_or(""), "--reproducible"));
    auto split = frozen;
    split.split_env = true;
    const auto sp = nc::transfer_candidates(split);
    REQUIRE(by_id(sp, "stage_half").eligible && !by_id(sp, "cpu_split_wide").eligible &&
            has(by_id(sp, "gpu_stream_all").ineligible_reason.value_or(""), "MOFU_NEMO_PREFILL_GPU_SHARE"));
    for (auto off : {&nc::TransferSetup::streaming, &nc::TransferSetup::cold}) {
        auto none = frozen;
        none.*off = false;
        const auto n = nc::transfer_candidates(none);
        REQUIRE(std::count_if(n.begin(), n.end(), [](const auto& c) { return c.eligible; }) == 1);
    }

    // The plans: the default changes nothing.
    REQUIRE(*nc::transfer_plan("stage_full") == nc::TransferPlan{} && !nc::transfer_plan("stage_eighth"));
    REQUIRE(nc::stage_batch(12, *nc::transfer_plan("stage_full")) == 12 && nc::stage_batch(12, *nc::transfer_plan("stage_half")) == 6 &&
            nc::stage_batch(12, *nc::transfer_plan("stage_quarter")) == 3 && nc::stage_batch(1, *nc::transfer_plan("stage_quarter")) == 1);
    const nc::StreamSplit policy{4, 0.35};
    const auto same = nc::apply_transfer(policy, {});
    const auto all = nc::apply_transfer(policy, *nc::transfer_plan("gpu_stream_all"));
    const auto wide = nc::apply_transfer(policy, *nc::transfer_plan("cpu_split_wide"));
    REQUIRE(same.min_bucket == 4 && same.share == 0.35 && all.min_bucket == 1 && all.share == 1.0 && wide.min_bucket == 4 && wide.share == 0.175);

    // The replay routes: fixed, distinct within a token, the hot ones before the cold ones.
    const std::vector<int> hot{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, cold{100, 101, 102};
    const auto ids = nc::transfer_routes(hot, cold, 64, 10, 2);
    REQUIRE(ids.size() == 640 && ids == nc::transfer_routes(hot, cold, 64, 10, 2));
    for (int t = 0; t < 64; ++t) {
        std::vector<int> row(ids.begin() + t * 10, ids.begin() + t * 10 + 10);
        REQUIRE(std::all_of(row.begin(), row.begin() + 8, [](int e) { return e < 100; }) && row[8] >= 100 && row[9] >= 100);
        std::sort(row.begin(), row.end());
        REQUIRE(std::adjacent_find(row.begin(), row.end()) == row.end());
    }
    REQUIRE(nc::transfer_routes(std::span(hot).first(7), cold, 64, 10, 2).empty() && nc::transfer_routes(hot, std::span(cold).first(1), 64, 10, 2).empty());

    // Through a session: the fastest schedule beyond the threshold, kept in the cache file under moe_transfer, and given back
    // without a measurement.
    TempDir dir;
    AutotuneConfig config;
    config.mode = AutotuneMode::Fast;
    config.directory = dir.path;
    config.key = cache_key();
    const KernelShapeKey key{"nemochonk", OpKind::MoeTransfer, "IQ2_XXS", 256, 9000, 0, "f16", "f32"};
    Bench bench;
    bench.samples = {{"stage_full", {100, 101, 99}}, {"stage_half", {80, 81, 79}}, {"stage_quarter", {90, 91, 89}}};
    {
        AutotuneSession tune(config);
        const auto d = tune.select(key, b, bench.fn(), nc::transfer_override(nullptr));
        REQUIRE(d.selected_id == "stage_half" && !d.from_cache && bench.calls == 15 && !has(bench.order, "cpu_split"));
        REQUIRE(has(describe_decision(key, d), "nemochonk moe_transfer IQ2_XXS m=256"));
        REQUIRE(tune.save());
    }
    AutotuneCache saved;
    REQUIRE(read_autotune_cache(dir.path, config.key, saved) && saved.find(key) && saved.find(key)->candidate_id == "stage_half");
    REQUIRE(has(slurp(autotune_cache_path(dir.path, config.key.hw_key)), "nemochonk moe_transfer IQ2_XXS 256 9000 0 f16 f32 stage_half"));
    {
        AutotuneSession tune(config);
        bench.calls = 0;
        const auto d = tune.select(key, b, bench.fn());
        REQUIRE(d.from_cache && d.selected_id == "stage_half" && !bench.calls);
        // An explicit schedule wins over the cache.
        REQUIRE(tune.select(key, b, bench.fn(), nc::transfer_override("stage_quarter")).selected_id == "stage_quarter" && !bench.calls);
    }
    // --reproducible: a Q8_32 split named by MOFU_NEMO_MOE_TRANSFER is refused, before the load and in the session alike.
    bool unknown = false, before = false, during = false;
    try {
        (void)nc::transfer_override("stage_eighth");
    } catch (const std::invalid_argument& e) {
        unknown = has(e.what(), "MOFU_NEMO_MOE_TRANSFER expects");
    }
    try {
        nc::reject_low_bit_transfer("cpu_split_wide", true);
    } catch (const std::invalid_argument& e) {
        before = has(e.what(), "--reproducible conflicts with explicit LowBit8 override 'cpu_split_wide'");
    }
    nc::reject_low_bit_transfer("cpu_split_wide", false);
    nc::reject_low_bit_transfer("stage_half", true);
    auto bit_exact = config;
    bit_exact.reproducible = bit_exact.key.reproducible = true;
    {
        AutotuneSession tune(bit_exact);
        try {
            (void)tune.select(key, f, bench.fn(), "cpu_split_wide");
        } catch (const std::invalid_argument& e) {
            during = has(e.what(), "--reproducible conflicts with explicit LowBit8 override 'cpu_split_wide'");
        }
    }
    REQUIRE(unknown && before && during);
}

// Step 6 of docs/quant-autotuner.ko.md: Q4_1, Q5_0 and Q5_1 are read by every list the planner checks, and decode as
// the GGML reference does.
void test_old_formats() {
    for (const std::uint32_t type : {3u, 6u, 7u}) {
        REQUIRE(qx::reads_experts(type) && qx::reads_embedding(type) && qx::reads_head(type) && qx::reads_rows(type, 4096));
        REQUIRE(nc::keeps_blocks("blk.0.attn_q.weight", type, 4096) && !nc::keeps_blocks("blk.0.ffn_latent_down.weight", type, 4096));
    }
    constexpr std::uint8_t one[] = {0x00, 0x3c}, half[] = {0x00, 0x38}, minus8[] = {0x00, 0xc8};
    std::array<std::uint8_t, 16> nibbles{};
    for (int i = 0; i < 16; ++i) nibbles[i] = std::uint8_t(i | (15 - i) << 4);
    float y[32];
    // Q4_1: d * q + m.
    std::vector<std::uint8_t> b{one[0], one[1], minus8[0], minus8[1]};
    b.insert(b.end(), nibbles.begin(), nibbles.end());
    REQUIRE(kernels::decode_row(3, b.data(), y, 32));
    for (int i = 0; i < 16; ++i) REQUIRE(y[i] == float(i - 8) && y[i + 16] == float(7 - i));
    // Q5_0: d * ((q | fifth << 4) - 16), fifth bits of weights 0-31 in one little-endian word.
    b = {half[0], half[1], 0x01, 0x00, 0x00, 0x80};
    b.insert(b.end(), nibbles.begin(), nibbles.end());
    REQUIRE(kernels::decode_row(6, b.data(), y, 32));
    REQUIRE(y[0] == 0.0f && y[1] == -7.5f && y[31] == 0.5f * float((0 | 16) - 16) && y[16] == -0.5f);
    // Q5_1: d * (q | fifth << 4) + m.
    b = {one[0], one[1], minus8[0], minus8[1], 0xff, 0xff, 0xff, 0xff};
    b.insert(b.end(), nibbles.begin(), nibbles.end());
    REQUIRE(kernels::decode_row(7, b.data(), y, 32));
    for (int i = 0; i < 16; ++i) REQUIRE(y[i] == float((i | 16) - 8) && y[i + 16] == float(((15 - i) | 16) - 8));
}
} // namespace

int main() try {
    test_timing();
    test_filters();
    test_promotion();
    test_order_and_budget();
    test_cached_selection();
    test_cache_file();
    test_inventory();
    test_cache_key();
    test_cli();
    test_layer_cycles();
    test_backend_helpers();
    test_moe_transfer();
    test_old_formats();
    std::cout << "autotuner tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
