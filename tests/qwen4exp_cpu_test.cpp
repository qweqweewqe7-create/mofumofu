// Host parts of backends/qwen4exp: which experts get VRAM and how far to draft.
#include "../backends/qwen4exp/cache.hpp"
#include "../backends/qwen4exp/host_budget.hpp"
#include "../backends/qwen4exp/draft_depth.hpp"
#include "../backends/qwen4exp/records.hpp"
#include "../backends/qwen4exp/prefill_tune.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAILED: %s\n", what);
    ++failures;
}

void cache() {
    // Two layers share class 0, one has class 1.
    qx::ExpertCache c(8, {0, 0, 1}, {4, 2});
    for (int e = 0; e < 4; ++e) c.put({0, e}, e);
    c.put({2, 0}, 0);
    c.put({2, 1}, 1);
    check(c.slot({0, 3}) == 3 && c.slot({1, 0}) == qx::ExpertCache::kNone, "filled slots");

    for (int e = 0; e < 3; ++e) c.use({0, e}, 1);
    c.use({0, 0}, 1);
    auto spares = c.spares(0, 3);
    check(spares.size() == 3 && spares[0].slot == 3 && spares[0].key.expert == 3, "the unused expert goes first");
    check(spares[1].slot != 0 && spares[2].slot != 0, "the most used one is not offered");
    check(c.spares(1, 5).size() == 2, "a class offers its own slots only");
    c.put({1, 5}, 3);
    check(c.slot({1, 5}) == 3 && c.slot({0, 3}) == qx::ExpertCache::kNone, "a slot has one expert");
    // An expert may take a second slot. The first one then belongs to nobody.
    c.put({1, 5}, 2);
    check(c.slot({1, 5}) == 2 && c.slot({0, 2}) == qx::ExpertCache::kNone, "the last copy counts");
    check(c.spares(0, 4).size() == 3, "a slot nobody has is not a spare one");

    // Old uses fade.
    for (int i = 0; i < 3; ++i) c.use({0, 0}, 2);
    c.use({0, 6}, 2000);
    check(c.rank({0, 6}) > c.rank({0, 0}), "a recent use beats many old ones");
}
void lending() {
    qx::ExpertCache c(8, {0, 0}, {6});
    for (int e = 0; e < 6; ++e) c.put({0, e}, e);
    std::set<int> left;
    c.lend(0, 4, [&](qx::ExpertCache::Place p) { left.insert(p.key.expert); });
    check(left == std::set<int>{0, 1, 2, 3}, "lent slots report their experts");
    check(c.slot({0, 1}) == qx::ExpertCache::kNone && c.slot({0, 5}) == 5, "only lent slots are empty");
    c.use({0, 1}, 1, 5);
    c.use({1, 2}, 1, 9);
    const auto back = c.refill(0, 4);
    check(back.size() == 4 && back[0].key.layer == 1 && back[0].key.expert == 2 && back[1].key.expert == 1, "the most used experts come first");
    std::set<int> slots;
    for (const auto& s : back) {
        check(c.slot(s.key) == qx::ExpertCache::kLoading, "an expert on its way is not offered twice");
        slots.insert(s.slot);
        c.put(s.key, s.slot);
    }
    check(slots == std::set<int>{0, 1, 2, 3}, "every lent slot is used again");

    // The GPU takes an expert that is also on its way to a lent slot.
    c.lend(0, 1, [](qx::ExpertCache::Place) {});
    c.use({1, 7}, 1, 20);
    const auto twice = c.refill(0, 1);
    check(twice.size() == 1 && twice[0].key.expert == 7 && twice[0].slot == 0, "the expert is on its way");
    c.put({1, 7}, 5);
    c.put(twice[0].key, twice[0].slot);
    check(c.vacant(0, 6) == std::vector<int>{5}, "the slot the GPU took has nobody");
    for (const auto& s : c.refill(0, c.vacant(0, 6))) c.put(s.key, s.slot);
    check(c.vacant(0, 6).empty() && c.spares(0, 6).size() == 6, "a vacant slot is used again");
}
void host_budget() {
    std::uint64_t available = 11;
    const auto actual = qx::allocate_records(20, 4ull << 20, [&](std::uint64_t n) {
        if (n > 5 || n > available) return false;
        available -= n;
        return true;
    });
    check(actual == 11 && !available, "smaller chunks recover partial allocations");
    check(qx::loose_target(20, actual, 7, 100, 100) == 16, "transfer the missing nine records to ordinary RAM");
    check(qx::loose_target(20, 20, 7, 100, 100) == 7, "keep the planned split on success");
    check(qx::loose_target(20, 0, 7, 10, 100) == 10, "allocate only useful slots");
    check(qx::loose_target(20, 0, 7, 100, 12) == 12, "limit by class size");
    check(qx::allocate_records(5, 1ull << 30, [](auto) { return false; }) == 0, "stop if one record fails");
    check(qx::allocate_records(0, 32, [](auto) { return true; }) == 0, "empty budget");
}

void drafting() {
    qx::MtpRamp ramp;
    check(ramp.adjust(0, 5) == 0 && ramp.adjust(5, 5) == 1, "respect a pause and start short");
    for (int i = 0; i < 4; ++i) ramp.observe(1, 1, false);
    check(ramp.adjust(3, 5) == 3 && ramp.adjust(0, 5) == 0, "sustained hits release the depth limit");
    for (int i = 0; i < 20; ++i) ramp.observe(1, 1, false);
    ramp.observe(1, 0, false);
    check(ramp.adjust(5, 5) == 5, "one miss after a long streak keeps the depth");
    ramp.observe(1, 0, false);
    check(ramp.adjust(5, 5) == 1, "repeated misses shorten drafts");
    for (int i = 0; i < 3; ++i) ramp.observe(3, 3, false);
    check(ramp.adjust(3, 5) == 5 && ramp.adjust(0, 5) == 0, "probe longer only on complete matches");
    ramp.observe(5, 4, false);
    check(ramp.adjust(3, 5) == 3, "return to the estimate after a partial match");
    qx::DraftDepth good, bad;
    const float sure[] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f}, guess[] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    for (int i = 0; i < 100; ++i) {
        good.observe(sure, 5, false);
        bad.observe(guess, 0, false);
    }
    check(good.depth() == qx::DraftDepth::kMost, "text the drafts follow gets long drafts");
    int plain = 0;
    for (int i = 0; i < 100; ++i) plain += bad.depth() == 0;
    check(plain > 80 && plain < 100, "other text is decoded plainly, with a trial now and then");
    check(good.worth(sure) == 5 && good.worth(guess) == 0, "unlikely drafts are not verified");
    qx::DraftDepth boastful(qx::DraftDepth::kBlock);
    const float half[] = {0.55f, 0.1f, 0.1f, 0.1f, 0.1f};
    check(boastful.worth(half) == 1, "a drafter is trusted at first");
    for (int i = 0; i < 40; ++i) boastful.observe(half, 0, i % 10 == 0);
    check(boastful.worth(half) == 0, "a drafter that promised too much is trusted less");
    const float mixed[] = {0.9f, 0.5f, 0.4f, 0.9f};
    check(good.worth(mixed) == 2, "a draft counts with everything before it");

    for (const auto costs : {qx::DraftDepth::kLayer, qx::DraftDepth::kBlock}) {
        qx::DraftDepth paused(costs), fresh(costs);
        for (int i = 0; i < 100; ++i) paused.observe(guess, 0, false);
        check(paused.depth() == 1 && paused.depth() == 0, "a failed trial pauses drafting");
        auto branch = paused;
        branch.rewind();
        check(branch.depth() > 0, "a branch can try again immediately");
        paused.reset();
        check(paused.depth() == fresh.depth() && paused.worth(mixed) == fresh.worth(mixed), "new chat starts fresh with the same costs");
    }
    qx::DraftDepth block(qx::DraftDepth::kBlock);
    for (int i = 0; i < 100; ++i) block.observe(guess, i % 2, false);
    check(block.depth() == qx::DraftDepth::kMost, "a block is drafted whole");
}

void records() {
    const auto merged = [](std::vector<std::uint64_t> v) {
        qx::merge_records(v);
        return v;
    };
    const std::vector<std::uint64_t> usual{12, 12, 12, 12, 14, 14, 17}, one{5, 5, 5}, none;
    check(merged(usual) == usual && merged(one) == one && merged(none) == none, "a common size stays as it is");
    check(merged({10, 20, 21, 25, 26}) == std::vector<std::uint64_t>({10, 21, 21, 25, 26}), "the nearest sizes become one");
    std::vector<std::uint64_t> many;
    for (std::uint64_t i = 0; i < 41; ++i) many.push_back(700 + i % 17 * 60);
    const auto fewer = merged(many);
    std::uint64_t before = 0, after = 0, most = 0;
    bool grew = true;
    for (std::size_t i = 0; i < many.size(); ++i) {
        before += many[i], after += fewer[i], grew = grew && fewer[i] >= many[i];
        most = std::max(most, fewer[i] * std::uint64_t(std::count(fewer.begin(), fewer.end(), fewer[i])));
    }
    check(grew && most * 3 >= after && after < before * 5 / 4, "one size has a third, at little waste");
}
// The kernels of the prefill (prefill_tune.hpp): the switches as before, the candidates of each group, --reproducible against
// a switch that asks for eight bits, and the choices in the mode.
void prefill_tuning() {
    using qx::PrefillGroup;
    const auto same = [](const qx::PrefillMode& a, bool fast, bool fp8, bool dense8, bool int8, bool experts) {
        return a.fast == fast && a.fp8 == fp8 && a.dense8 == dense8 && a.int8 == int8 && a.fp8_experts == experts;
    };
    check(same(qx::prefill_mode(nullptr, nullptr, nullptr, nullptr), true, true, true, true, true), "eight bits by default");
    check(same(qx::prefill_mode("0", "0", "1", "1"), false, false, false, false, false), "MOFU_QWEN4_FP8=0 leaves FP16 everywhere");
    check(same(qx::prefill_mode(nullptr, "1", "0", nullptr), true, true, true, false, true), "MOFU_QWEN4_INT8=0: dense products in FP8");
    check(same(qx::prefill_mode(nullptr, nullptr, nullptr, "0"), true, true, true, true, false), "MOFU_QWEN4_FP8_EXPERTS=0: FP16 experts");
    check(qx::prefill_mode(nullptr, nullptr, nullptr, nullptr).eight() && !qx::prefill_mode(nullptr, "0", nullptr, nullptr).eight(), "eight-bit rows");

    const auto none = qx::prefill_overrides(nullptr, nullptr, nullptr);
    check(none.dense.empty() && none.mixer.empty() && none.experts.empty(), "no switch, no override");
    const auto off = qx::prefill_overrides("0", "1", "1");
    check(off.dense == "fp16_wmma" && off.mixer == "fp16_wmma" && off.experts == "fp16_experts", "MOFU_QWEN4_FP8=0 wins");
    const auto on = qx::prefill_overrides("1", "0", nullptr);
    check(on.dense == "fp8_wmma" && on.mixer == "fp8_wmma" && on.experts == "fp8_experts", "MOFU_QWEN4_FP8=1 names eight bits");
    const auto one = qx::prefill_overrides(nullptr, nullptr, "0");
    check(one.dense.empty() && one.mixer.empty() && one.experts == "fp16_experts", "one switch, one group");

    // --reproducible with a switch that asks for eight bits: refused before the load. FP16 switches stand.
    const auto refused = [](const qx::PrefillOverrides& o, const char* what) {
        try {
            qx::reject_low_bit_overrides(o, true);
        } catch (const std::invalid_argument& e) {
            return std::string(e.what()).find(what) != std::string::npos;
        }
        return false;
    };
    check(refused(on, "--reproducible conflicts with explicit LowBit8 override 'fp8_wmma' (qwen4exp prefill dense, MOFU_QWEN4_INT8)"),
          "MOFU_QWEN4_INT8=0 with --reproducible");
    check(refused(qx::prefill_overrides(nullptr, "1", nullptr), "'int8_wmma'"), "MOFU_QWEN4_INT8=1 with --reproducible");
    check(refused(qx::prefill_overrides(nullptr, nullptr, "1"), "'fp8_experts' (qwen4exp prefill experts, MOFU_QWEN4_FP8_EXPERTS)"),
          "MOFU_QWEN4_FP8_EXPERTS=1 with --reproducible");
    bool fine = true;
    try {
        qx::reject_low_bit_overrides(off, true);
        qx::reject_low_bit_overrides(none, true);
        qx::reject_low_bit_overrides(on, false);
    } catch (const std::exception&) {
        fine = false;
    }
    check(fine, "FP16 switches, none, or no --reproducible");

    // Candidates: one default each, the eight-bit one where the switches leave it; FP8 dense products only on request.
    const qx::PrefillMode all;
    for (const auto g : {PrefillGroup::Dense, PrefillGroup::Mixer, PrefillGroup::Experts}) {
        const auto list = qx::prefill_candidates(g, all, {});
        check(std::count_if(list.begin(), list.end(), [](const auto& c) { return c.is_default; }) == 1, "one default");
        check(list.front().is_default && list.front().precision == rdna4::PrecisionClass::LowBit8 && list.front().eligible, "eight bits by default");
        check(list.back().precision == rdna4::PrecisionClass::BitExact && list.back().eligible, "an FP16 kernel");
    }
    const auto dense = qx::prefill_candidates(PrefillGroup::Dense, all, {});
    check(!dense[1].eligible && dense[1].id == "fp8_wmma", "FP8 dense products only with MOFU_QWEN4_INT8=0");
    const auto narrow = qx::prefill_candidates(PrefillGroup::Mixer, all, "the width is not a multiple of 256");
    check(!narrow[0].eligible && *narrow[0].ineligible_reason == "the width is not a multiple of 256" && narrow[1].eligible, "why not");
    const auto sixteen = qx::prefill_candidates(PrefillGroup::Experts, qx::prefill_mode(nullptr, "0", nullptr, nullptr), {});
    check(sixteen[1].is_default && !sixteen[0].eligible, "MOFU_QWEN4_FP8=0: FP16 by default");

    // Through select_kernel: --reproducible leaves FP16 in every group, and an eight-bit switch under it throws.
    auto ctx = rdna4::TuneContext::for_mode(rdna4::AutotuneMode::Off);
    ctx.reproducible = true;
    const rdna4::KernelShapeKey key{"qwen4exp", rdna4::OpKind::Prefill, "Q8_0", 512, 2048, 2048, "f16", "f32"};
    unsigned calls = 0;
    const rdna4::MeasureFn measure = [&](const rdna4::KernelCandidate&, unsigned, unsigned) {
        ++calls;
        return std::vector<double>{1.0};
    };
    qx::PrefillMode mode;
    for (const auto g : {PrefillGroup::Dense, PrefillGroup::Mixer, PrefillGroup::Experts}) {
        const auto list = qx::prefill_candidates(g, mode, {});
        qx::apply_prefill_choice(mode, g, rdna4::select_kernel(key, list, ctx, measure).selected_id);
    }
    check(same(mode, true, false, false, false, false) && !calls, "--reproducible: FP16 for all groups, nothing measured");
    bool threw = false;
    try {
        auto with = ctx;
        with.explicit_override_id = "int8_wmma";
        (void)rdna4::select_kernel(key, qx::prefill_candidates(PrefillGroup::Dense, all, {}), with, measure);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "an eight-bit override under --reproducible throws");
    qx::PrefillMode applied;
    qx::apply_prefill_choice(applied, PrefillGroup::Dense, "fp8_wmma");
    qx::apply_prefill_choice(applied, PrefillGroup::Experts, "");
    check(applied.dense8 && !applied.int8 && applied.fp8_experts, "an empty choice keeps what was there");
    qx::bit_exact_prefill(applied);
    check(!applied.eight() && applied.fast, "--reproducible keeps the bit-exact fast kernels");
}
} // namespace

int main() {
    records();
    cache();
    lending();
    host_budget();
    drafting();
    prefill_tuning();
    if (!failures) std::puts("qwen4exp host tests passed");
    return failures != 0;
}
