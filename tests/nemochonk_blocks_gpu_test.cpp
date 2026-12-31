// Routed experts and dense matrices of the NemoChonk engine in GGUF blocks against the CPU decoder, for each format, on the first visible GPU.
#include "../backends/nemochonk/block_experts.hpp"
#include "../backends/nemochonk/dense_blocks.hpp"
#include "../backends/nemochonk/readable.hpp"

#include "block_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rdna4::kernels;

namespace {
constexpr int kLatent = 768, kFf = 4096;
constexpr float kClamp = 16;

// Two experts. In a step the first is copied from RAM and serves every token, the second lies in its slot and serves some. In a
// prompt they are tiles of 64 and 3 routes.
bool experts(std::uint32_t up, std::uint32_t down, std::mt19937& rng) {
    constexpr int kExperts = 2, kTokens = nc::kVerifyMax, kSome = 3, kRoutes = kTokens + kSome, kWide = nc::kBlockTile + kSome;
    nc::BlockRecord r;
    if (!qx::expert_format(up, r.up) || !qx::expert_format(down, r.down)) return false;
    r.up_bytes = row_size(up, kLatent) * kFf, r.down_bytes = row_size(down, kFf) * kLatent, r.down_at = (r.up_bytes + 255) & ~std::size_t(255);
    const std::size_t stride = r.bytes() + 512; // As if another layer had larger ones.
    HostArray<std::uint8_t> file(stride * kExperts);
    std::vector<Matrix> ups, downs;
    for (int e = 0; e < kExperts; ++e) {
        ups.emplace_back(up, file.p + e * stride, kFf, kLatent, rng, 0.05f);
        downs.emplace_back(down, file.p + e * stride + r.down_at, kLatent, kFf, rng, 0.02f);
    }
    std::uint8_t* slots;
    check(hipMalloc(&slots, stride * kExperts), "allocate slots");
    check(hipMemcpy(slots + stride, file.p + stride, stride, hipMemcpyHostToDevice), "upload");
    check(hipMemset(slots, 0, stride), "clear");
    HostArray<float> x(std::size_t(kTokens) * kLatent), step(std::size_t(kRoutes) * kLatent), wide(std::size_t(kWide) * kLatent), weights(kWide);
    std::normal_distribution<float> normal(0.3f, 1); // Off zero, so that the offsets of a format count.
    for (int i = 0; i < kTokens * kLatent; ++i) x.p[i] = normal(rng);
    HostArray<g4::block_q8_1> x8(std::size_t(kTokens) * kLatent / 32), h8(std::size_t(kRoutes) * kFf / 32);
    HostArray<std::uint16_t> x16(std::size_t(kTokens) * kLatent), h16(std::size_t(kWide) * kFf);
    HostArray<nc::BlockStep> plan(1);
    HostArray<nc::ExpertBucketTile> tiles(kExperts);
    HostArray<std::int32_t> tokens(kWide);
    const auto weight = [](int route) { return 0.1f + 0.01f * float(route); };
    plan.p->groups[0] = {reinterpret_cast<std::uint64_t>(slots), reinterpret_cast<std::uint64_t>(file.p), 0, kTokens};
    plan.p->groups[1] = {reinterpret_cast<std::uint64_t>(slots + stride), 0, kTokens, kSome};
    for (int i = 0; i < kRoutes; ++i) plan.p->routes[i] = {i < kTokens ? i : 2 * (i - kTokens) + 1, weight(i), i, 0};
    tiles.p[0] = {0, 0, nc::kBlockTile, 0};
    tiles.p[1] = {1, nc::kBlockTile, kSome, 0};
    for (int i = 0; i < kWide; ++i) tokens.p[i] = i % kTokens, weights.p[i] = weight(i);

    hipStream_t s;
    check(hipStreamCreate(&s), "stream");
    g4::launch_quantize_q8_1(s, x.p, x8.p, kTokens, kLatent);
    g4::launch_fp32_to_f16(s, x.p, x16.p, std::int64_t(kTokens) * kLatent);
    nc::launch_block_copy(s, plan.p->groups, 1, r.bytes());
    nc::launch_block_step(s, r, plan.p->groups, kExperts, plan.p->routes, x8.p, h8.p, step.p, kLatent, kFf, kClamp);
    nc::launch_block_tiles(s, r, slots, stride, tiles.p, kExperts, tokens.p, weights.p, x16.p, h16.p, wide.p, kLatent, kFf, kClamp);
    check(hipStreamSynchronize(s), "wait");
    // Each route by itself gives the very same bits, or a verification could decide otherwise than a decode.
    HostArray<nc::BlockStep> single(kRoutes);
    HostArray<float> alone(std::size_t(kRoutes) * kLatent);
    for (int i = 0; i < kRoutes; ++i) {
        single.p[i].groups[0] = {reinterpret_cast<std::uint64_t>(slots + (i < kTokens ? 0 : stride)), 0, 0, 1};
        single.p[i].routes[0] = plan.p->routes[i];
        nc::launch_block_step(s, r, single.p[i].groups, 1, single.p[i].routes, x8.p, h8.p, alone.p, kLatent, kFf, kClamp);
    }
    check(hipStreamSynchronize(s), "wait");
    int other = 0;
    for (int i = 0; i < kRoutes; ++i) other += std::memcmp(alone.p + std::size_t(i) * kLatent, step.p + std::size_t(i) * kLatent, kLatent * sizeof(float)) != 0;
    std::vector<std::uint8_t> back(r.bytes());
    check(hipMemcpy(back.data(), slots, back.size(), hipMemcpyDeviceToHost), "read back");
    const bool copied = !std::memcmp(back.data(), file.p, back.size());
    check(hipStreamDestroy(s), "stream");
    check(hipFree(slots), "free");

    std::vector<std::vector<float>> want(std::size_t(kExperts) * kTokens);
    for (int e = 0; e < kExperts; ++e)
        for (int t = 0; t < kTokens; ++t) {
            auto h = ups[std::size_t(e)].times(x.p + std::size_t(t) * kLatent, kFf, kLatent);
            for (auto& v : h) v = v > 0 ? float(std::pow(kClamp * std::tanh(double(v) / kClamp), 2)) : 0;
            want[std::size_t(e) * kTokens + t] = downs[std::size_t(e)].times(h.data(), kLatent, kFf);
        }
    double in_step = 0, in_prompt = 0;
    const auto compare = [&](double& worst, int e, int t, float w, const float* got) {
        auto v = want[std::size_t(e) * kTokens + t];
        for (auto& a : v) a *= w;
        worst = std::max(worst, apart(v.data(), got, v.size()));
    };
    for (int i = 0; i < kRoutes; ++i) compare(in_step, i >= kTokens, plan.p->routes[i].token, weight(i), step.p + std::size_t(i) * kLatent);
    for (int i = 0; i < kWide; ++i) compare(in_prompt, i >= nc::kBlockTile, tokens.p[i], weight(i), wide.p + std::size_t(i) * kLatent);
    const bool ok = copied && !other && in_step < 0.02 && in_prompt < 0.02;
    std::printf("%s %-7s %-7s  off by %.2f%% in a step, %.2f%% in a prompt, %d routes differ alone%s\n", ok ? "ok  " : "FAIL", row_format(up).name, row_format(down).name,
                100 * in_step, 100 * in_prompt, other, copied ? "" : ", copy differs");
    return ok;
}
// The lists the GPU makes from the router's choices: every route once, in the group of its expert, the experts in RAM copied while
// there are places.
bool resolves(int tokens, std::mt19937& rng) {
    constexpr int kEach = 10, kExperts = 40, kPlaces = 5;
    const int n = tokens * kEach;
    HostArray<std::uint64_t> records(kExperts);
    HostArray<std::int32_t> ids(n), seen(n), flag(1);
    HostArray<float> weights(n);
    HostArray<nc::BlockStep> step(1);
    std::memset(static_cast<void*>(step.p), 0xff, sizeof(nc::BlockStep));
    for (int e = 0; e < kExperts; ++e) records.p[e] = 4096 * std::uint64_t(e + 1) + (e % 3 == 0);
    std::vector<int> all(kExperts);
    for (int e = 0; e < kExperts; ++e) all[std::size_t(e)] = e;
    for (int t = 0; t < tokens; ++t) {
        std::shuffle(all.begin(), all.end(), rng);
        for (int k = 0; k < kEach; ++k) ids.p[t * kEach + k] = all[std::size_t(k)], weights.p[t * kEach + k] = float(t * kEach + k);
    }
    flag.p[0] = 0;
    const std::uint64_t places = 1 << 30, stride = 512;
    hipStream_t s;
    check(hipStreamCreate(&s), "stream");
    nc::launch_block_resolve(s, {records.p, reinterpret_cast<std::uint8_t*>(places), stride, kPlaces, seen.p, flag.p, 7, nullptr}, ids.p, weights.p, n, kEach, step.p);
    check(hipStreamSynchronize(s), "wait");
    check(hipStreamDestroy(s), "stream");
    bool ok = flag.p[0] == 7 && std::equal(ids.p, ids.p + n, seen.p);
    std::vector<int> used(std::size_t(n), 0), experts;
    int next = 0, copies = 0, cold = 0;
    for (int g = 0; g < n && ok; ++g) {
        const auto& group = step.p->groups[g];
        if (!group.count) {
            ok = next == n; // Only after the last one.
            continue;
        }
        ok = group.first == next && next + group.count <= n;
        if (!ok) break;
        const int e = ids.p[step.p->routes[next].partial];
        ok = std::ranges::find(experts, e) == experts.end();
        experts.push_back(e);
        const std::uint64_t record = 4096 * std::uint64_t(e + 1);
        const bool in_ram = e % 3 == 0, copied = in_ram && cold++ < kPlaces;
        ok &= copied ? group.record == places + std::uint64_t(copies++) * stride && group.from == record : group.record == record && !group.from;
        for (int j = next; j < next + group.count; ++j) {
            const auto& route = step.p->routes[j];
            ok = ok && route.partial >= 0 && route.partial < n && !used[std::size_t(route.partial)]++ && ids.p[route.partial] == e &&
                 route.token == route.partial / kEach && route.weight == float(route.partial);
        }
        next += group.count;
    }
    ok &= next == n;
    std::printf("%s lists of %d tokens: %zu experts, %d copied\n", ok ? "ok  " : "FAIL", tokens, experts.size(), copies);
    return ok;
}
// A dense matrix in the blocks of the file, for a step (alone, in rows and with others) and for a prompt.
bool dense(std::uint32_t type, std::mt19937& rng) {
    constexpr int kN = 200, kK = 1536, kM = 77, kWide = nc::kVerifyMax;
    HostArray<std::uint8_t> bytes(row_size(type, kK) * kN);
    HostArray<std::uint16_t> plain(std::size_t(24) * kK);
    HostArray<float> x(std::size_t(kM) * kK), one(std::size_t(kM) * kN), rows(std::size_t(kM) * kN), many(std::size_t(kM) * kN), other(std::size_t(kWide) * 24);
    const Matrix w(type, bytes.p, kN, kK, rng, 0.02f);
    std::normal_distribution<float> normal;
    for (int i = 0; i < kM * kK; ++i) x.p[i] = normal(rng);
    for (int i = 0; i < 24 * kK; ++i) plain.p[i] = std::uint16_t(0x3c00 + (rng() & 0x80ff));
    const nc::DenseView view{bytes.p, nullptr, kN, kK, nc::DenseKind::Blocks, nc::dense_block_format(type)};
    hipStream_t s;
    check(hipStreamCreate(&s), "stream");
    for (int m = 0; m < kM; ++m) nc::launch_dense_blocks(s, view, x.p + std::size_t(m) * kK, one.p + std::size_t(m) * kN, 1, false, 0);
    nc::launch_dense_blocks(s, view, x.p, many.p, kM, false, 0);
    check(hipStreamSynchronize(s), "wait");
    int differ = 0;
    for (int m = 2; m <= kWide; ++m) {
        nc::Multi multi{};
        multi.count = 2, multi.K = kK;
        multi.p[0] = {view, rows.p, 0, 0};
        multi.p[1] = {{plain.p, nullptr, 24, kK}, other.p, 0, 0};
        if (m % 2) nc::launch_dense_multi(s, multi, x.p, m);
        else nc::launch_dense(s, view, x.p, rows.p, m);
        check(hipStreamSynchronize(s), "wait");
        differ += std::memcmp(rows.p, one.p, std::size_t(m) * kN * sizeof(float)) != 0;
    }
    double in_step = 0, in_prompt = 0, all = 0;
    for (int m = 0; m < kM; ++m) {
        const auto y = w.times(x.p + std::size_t(m) * kK, kN, kK);
        for (int n = 0; n < kN; ++n) {
            const auto at = std::size_t(m) * kN + std::size_t(n);
            const auto want = double(y[std::size_t(n)]);
            in_step += (one.p[at] - want) * (one.p[at] - want), in_prompt += (many.p[at] - want) * (many.p[at] - want), all += want * want;
        }
    }
    in_step = std::sqrt(in_step / all), in_prompt = std::sqrt(in_prompt / all);
    // Added to what is there, and through the activation.
    std::vector<float> sums(one.p, one.p + kWide * kN);
    std::memcpy(rows.p, one.p, std::size_t(kWide) * kN * sizeof(float));
    nc::launch_dense_blocks(s, view, x.p, rows.p, kWide, true, 0);
    nc::launch_dense_blocks(s, view, x.p, many.p, kWide, false, kClamp);
    check(hipStreamSynchronize(s), "wait");
    check(hipStreamDestroy(s), "stream");
    for (std::size_t i = 0; i < sums.size(); ++i) {
        const float v = sums[i], f = v > 0 ? kClamp * std::tanh(v / kClamp) : 0;
        differ += rows.p[i] != v + v || std::abs(many.p[i] - f * f) > 1e-4f * (1 + f * f);
    }
    const bool ok = !differ && in_step < 0.02 && in_prompt < 0.02;
    std::printf("%s dense %-8s off by %.2f%% in a step, %.2f%% in a prompt, %d differ\n", ok ? "ok  " : "FAIL", row_format(type).name, 100 * in_step, 100 * in_prompt, differ);
    return ok;
}
} // namespace

int main() try {
    std::mt19937 rng(20261231);
    bool ok = true;
    for (const int tokens : {1, 2, 5, nc::kVerifyMax}) ok &= resolves(tokens, rng);
    for (std::uint32_t type = 0; type < 64; ++type)
        if (qx::reads_experts(type)) ok &= experts(type, type, rng);
    ok &= experts(18, 39, rng) && experts(39, 21, rng);
    for (std::uint32_t type = 0; type < 64; ++type)
        if (nc::keeps_blocks("output.weight", type, 1536)) ok &= dense(type, rng);
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
