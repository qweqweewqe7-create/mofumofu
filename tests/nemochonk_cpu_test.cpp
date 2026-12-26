#include "config.hpp"
#include "mxfp4_cpu.hpp"
#include "decode_policy.hpp"
#include "expert_use.hpp"
#include "prefill_policy.hpp"
#include "zero_prune.hpp"
#include "topk_select.hpp"
#include "../backends/muse_glimmer/kv_q8.hpp"
#include <rdna4/plan.hpp>
#include <rdna4/runtime/expert_scheduler.hpp>
#include <cstdlib>
#include <new>
#include <sstream>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <vector>

static thread_local size_t allocations;
void* operator new(size_t size) {
    ++allocations;
    if (auto ptr = std::malloc(size ? size : 1)) return ptr;
    throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, size_t) noexcept { std::free(ptr); }

namespace {

int g_failed = 0;
#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        ++g_failed; \
    } \
} while (0)

std::vector<const nc::Mxfp4CpuOps*> available_mxfp4_ops() {
    const auto hw = nc::detect_mxfp4_cpu_isa();
    std::vector<const nc::Mxfp4CpuOps*> ops{&nc::mxfp4_ops_scalar()};
    if (hw >= nc::CpuMxfp4Isa::Avx2) ops.push_back(&nc::mxfp4_ops_avx2());
    if (hw >= nc::CpuMxfp4Isa::Avx512Vnni) ops.push_back(&nc::mxfp4_ops_avx512());
    return ops;
}

double relative_l2(std::span<const float> ref, std::span<const float> actual) {
    double err = 0, norm = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = double(ref[i]) - actual[i];
        err += diff * diff;
        norm += double(ref[i]) * ref[i];
    }
    CHECK(norm > 0);
    return std::sqrt(err / norm);
}

void fill_mxfp4(std::span<nc::block_mxfp4> matrix, std::mt19937& rng, int exp_min, int exp_range) {
    for (auto& b : matrix) {
        b.e = uint8_t(exp_min + rng() % exp_range);
        for (auto& q : b.qs) q = uint8_t(rng());
    }
}

void test_exact_zero_neuron_scan() {
    using namespace nc;
    std::vector<block_mxfp4> down(kZeroExpertBlocks);
    for (auto& block : down)
        std::fill(std::begin(block.qs), std::end(block.qs), uint8_t{0x88});
    auto scan = scan_expert_zero_neurons(down.data());
    CHECK(!scan.has_nan && scan.n_live() == 0);
    CHECK(std::all_of(std::begin(scan.groups.live_mask), std::end(scan.groups.live_mask),
                      [](uint32_t mask) { return mask == 0; }));
    const auto all_dead = scan;

    // The minimum nonzero code and exponent must survive, even in the final output row.
    down.back().qs[15] = 0x99;
    down[kZeroGroups].qs[0] = 0x18;
    down[0].qs[9] = 0x87;
    scan = scan_expert_zero_neurons(down.data());
    CHECK(!scan.has_nan && scan.n_live() == 4);
    CHECK(scan.groups.live_mask[0] == ((1u << 9) | (1u << 16)));
    CHECK(scan.groups.live_mask[kZeroGroups - 1] == ((1u << 15) | (1u << 31)));
    CHECK(scan.groups.group_nib_off[1] == 2 && scan.groups.group_nib_off[kZeroGroups - 1] == 2);
    for (auto mode : {ExpertSlotKind::PrunedW1, ExpertSlotKind::PrunedW1W2}) {
        CHECK(select_expert_slot(0, mode, kZeroHidden - 4, scan).desc.kind == mode);
        CHECK(select_expert_slot(0, mode, kZeroHidden - 3, scan).desc.kind == ExpertSlotKind::Dense);
    }
    down.back().e = 0xff;
    scan = scan_expert_zero_neurons(down.data());
    CHECK(scan.has_nan && scan.n_live() == kZeroHidden);
    CHECK(select_expert_slot(0, ExpertSlotKind::PrunedW1W2, 1, scan).desc.kind == ExpertSlotKind::Dense);

    down[0].qs[9] = down[kZeroGroups].qs[0] = down.back().qs[15] = 0x88;
    down.back().e = 127;
    const auto zero = expert_slot_layout(0, ExpertSlotKind::PrunedW1W2, 0);
    std::vector<uint8_t> packed(zero.bytes, 0xaa);
    pack_pruned_expert(packed.data(), zero, all_dead.groups, nullptr, down.data());
    CHECK(zero.desc.down_offset == 0 && zero.desc.mask_offset == kZeroExpertBlocks);
    CHECK(packed[kZeroExpertBlocks - 1] == 127);
    CHECK(std::all_of(packed.begin() + kZeroExpertBlocks, packed.end(), [](uint8_t b) { return b == 0; }));
}

unsigned mxfp4_code(const uint8_t* qs, int col) {
    return (qs[col % 16] >> (col >= 16 ? 4 : 0)) & 15;
}

float reference_mxfp4_block(const uint8_t* qs, const float* x) {
    float sum = 0.f;
    for (int j = 0; j < 16; ++j) {
        sum = std::fma(float(nc::kvalues_mxfp4[mxfp4_code(qs, j)]), x[j], sum);
        sum = std::fma(float(nc::kvalues_mxfp4[mxfp4_code(qs, j + 16)]), x[j + 16], sum);
    }
    return sum;
}

void test_pruned_expert_compute() {
    using namespace nc;
    std::mt19937 rng(9513);
    std::vector<block_mxfp4> up(kZeroExpertBlocks), down(kZeroExpertBlocks);
    fill_mxfp4(up, rng, 113, 10);
    fill_mxfp4(down, rng, 115, 12);
    std::vector<int> live;
    for (int j = 0; j < kZeroHidden; ++j) {
        const int group = j / 32, col = j % 32;
        const bool survives = group == 1 || (group > 1 && j != 67 && col % 4 != 0);
        if (survives) live.push_back(j);
        for (int row = 0; row < kZeroLatent; ++row) {
            auto& byte = down[row * kZeroGroups + group].qs[col % 16];
            const int shift = col >= 16 ? 4 : 0;
            const unsigned code = survives ? (row == 0 ? 1 : (byte >> shift) & 15) : ((row + j) & 1) * 8;
            byte = uint8_t((byte & ~(15u << shift)) | (code << shift));
        }
    }
    const auto scan = scan_expert_zero_neurons(down.data());
    CHECK(scan.n_live() == int(live.size()) && live.size() % 2 == 1);
    CHECK(scan.groups.live_mask[0] == 0 && scan.groups.live_mask[1] == 0xffffffffu);
    down[2 * kZeroGroups + 1].e = 0; // Retain the original subnormal scale byte.

    std::array<std::vector<uint8_t>, 2> payloads;
    std::array<ExpertSlotLayout, 2> layouts;
    for (int mode = 0; mode < 2; ++mode) {
        const auto kind = mode == 0 ? ExpertSlotKind::PrunedW1 : ExpertSlotKind::PrunedW1W2;
        layouts[mode] = select_expert_slot(256, kind, 256, scan);
        const auto& layout = layouts[mode];
        CHECK(layout.desc.kind == kind);
        payloads[mode].resize(256 + layout.bytes);
        auto* bytes = payloads[mode].data();
        pack_pruned_expert(bytes + layout.desc.up_offset, layout, scan.groups, up.data(), down.data());
        ExpertLiveGroups metadata;
        std::memcpy(&metadata, bytes + layout.desc.mask_offset, sizeof(metadata));
        CHECK(std::equal(std::begin(metadata.live_mask), std::end(metadata.live_mask), scan.groups.live_mask));
        CHECK(std::equal(std::begin(metadata.group_nib_off), std::end(metadata.group_nib_off), scan.groups.group_nib_off));
        const auto* plane = bytes + layout.desc.up_offset;
        const size_t up_blocks = live.size() * kZeroUpGroups;
        for (size_t i = 0; i < live.size(); ++i) {
            for (int b = 0; b < kZeroUpGroups; ++b) {
                const auto& original = up[live[i] * kZeroUpGroups + b];
                const size_t block = i * kZeroUpGroups + b;
                CHECK(std::memcmp(plane + 16 * block, original.qs, 16) == 0);
                CHECK(plane[16 * up_blocks + block] == original.e);
            }
        }
    }
    const auto* w1_down = payloads[0].data() + layouts[0].desc.down_offset;
    const auto* w1w2_down = payloads[1].data() + layouts[1].desc.down_offset;
    for (size_t b = 0; b < kZeroExpertBlocks; ++b) {
        CHECK(std::memcmp(w1_down + b * 16, down[b].qs, 16) == 0);
        CHECK(w1_down[kZeroExpertBlocks * 16 + b] == down[b].e);
        CHECK(w1w2_down[b] == down[b].e);
    }

    for (int token = 0; token < 2; ++token) {
        std::array<float, kZeroLatent> x{};
        for (auto& value : x) value = (int(rng() % 2001) - 1000) / 1024.f;
        std::vector<float> dense_h(kZeroHidden), h(kZeroHidden);
        for (int j = 0; j < kZeroHidden; ++j) {
            float sum = 0.f;
            for (int b = 0; b < kZeroUpGroups; ++b) {
                const auto& block = up[j * kZeroUpGroups + b];
                sum = std::fma(e8m0_to_fp32_half(block.e), reference_mxfp4_block(block.qs, x.data() + b * 32), sum);
            }
            dense_h[j] = relu_clamp_sqr(sum);
        }
        const auto* w1_up = payloads[0].data() + layouts[0].desc.up_offset;
        for (size_t i = 0; i < live.size(); ++i) {
            float sum = 0.f;
            for (int b = 0; b < kZeroUpGroups; ++b) {
                const size_t block = i * kZeroUpGroups + b;
                const uint8_t e = w1_up[16 * live.size() * kZeroUpGroups + block];
                sum = std::fma(e8m0_to_fp32_half(e), reference_mxfp4_block(w1_up + 16 * block, x.data() + b * 32), sum);
            }
            h[live[i]] = relu_clamp_sqr(sum);
            CHECK(std::bit_cast<uint32_t>(h[live[i]]) == std::bit_cast<uint32_t>(dense_h[live[i]]));
        }

        std::vector<float> dense_y(kZeroLatent), w1_y(kZeroLatent), w1w2_y(kZeroLatent);
        const size_t row_bytes = (live.size() + 1) / 2;
        for (int row = 0; row < kZeroLatent; ++row) {
            const auto* packed_row = w1w2_down + kZeroExpertBlocks + row * row_bytes;
            for (int b = 0; b < kZeroGroups; ++b) {
                const int index = row * kZeroGroups + b;
                const auto& raw = down[index];
                const float ref = reference_mxfp4_block(raw.qs, dense_h.data() + b * 32);
                const float w1 = reference_mxfp4_block(w1_down + index * 16, h.data() + b * 32);
                const uint32_t mask = scan.groups.live_mask[b];
                const uint32_t lo = mask & 0xffffu, hi = mask >> 16;
                unsigned low_index = scan.groups.group_nib_off[b];
                unsigned high_index = low_index + std::popcount(lo);
                auto code_at = [&](unsigned i) { return (unsigned(packed_row[i / 2]) >> (4 * (i % 2))) & 15u; };
                float compressed = 0.f;
                for (uint32_t pairs = lo | hi; pairs; pairs &= pairs - 1) {
                    const int j = std::countr_zero(pairs);
                    const uint32_t bit = 1u << j;
                    if (lo & bit) {
                        const auto code = code_at(low_index++);
                        CHECK(code == mxfp4_code(raw.qs, j));
                        compressed = std::fma(float(kvalues_mxfp4[code]), h[b * 32 + j], compressed);
                    }
                    if (hi & bit) {
                        const auto code = code_at(high_index++);
                        CHECK(code == mxfp4_code(raw.qs, j + 16));
                        compressed = std::fma(float(kvalues_mxfp4[code]), h[b * 32 + j + 16], compressed);
                    }
                }
                CHECK(std::bit_cast<uint32_t>(ref) == std::bit_cast<uint32_t>(w1));
                CHECK(std::bit_cast<uint32_t>(ref) == std::bit_cast<uint32_t>(compressed));
                dense_y[row] = std::fma(e8m0_to_fp32_half(raw.e), ref, dense_y[row]);
                w1_y[row] = std::fma(e8m0_to_fp32_half(w1_down[kZeroExpertBlocks * 16 + index]), w1, w1_y[row]);
                w1w2_y[row] = std::fma(e8m0_to_fp32_half(w1w2_down[index]), compressed, w1w2_y[row]);
            }
        }
        CHECK(relative_l2(dense_y, w1_y) == 0.0);
        CHECK(relative_l2(dense_y, w1w2_y) == 0.0);
    }
}

void test_variable_expert_pool_accounting() {
    using namespace nc;
    const size_t pair_bytes = 2 * kZeroPlaneBytes;
    const size_t budget = 10 * pair_bytes;
    const auto dense = expert_slot_layout(0, ExpertSlotKind::Dense, kZeroHidden);
    CHECK(dense.bytes == pair_bytes && dense.desc.down_offset == kZeroPlaneBytes);
    ExpertZeroScan almost_dense;
    almost_dense.groups.group_nib_off[kZeroGroups] = kZeroHidden - 1;
    CHECK(select_expert_slot(0, ExpertSlotKind::PrunedW1, 1, almost_dense).desc.kind == ExpertSlotKind::Dense);
    CHECK(!expert_slot_fits(pair_bytes, 0, pair_bytes));
    CHECK(expert_slot_fits(pair_bytes + sizeof(ExpertSlotDesc), 0, pair_bytes));
    CHECK(!expert_slot_fits(1, 2, pair_bytes));
    int w1_slots = 0;
    for (auto mode : {ExpertSlotKind::PrunedW1, ExpertSlotKind::PrunedW1W2}) {
        size_t start = 0;
        int admitted = 0;
        while (true) {
            const bool pruned = admitted % 5 != 0;
            const auto layout = expert_slot_layout(start, pruned ? mode : ExpertSlotKind::Dense,
                                                    pruned ? 1433 : kZeroHidden);
            const size_t used = start + admitted * sizeof(ExpertSlotDesc);
            if (!expert_slot_fits(budget, used, layout.bytes)) break;
            CHECK(layout.desc.up_offset == start && start % 256 == 0);
            CHECK(layout.desc.down_offset % 256 == 0 && layout.desc.down_offset < start + layout.bytes);
            if (pruned) {
                CHECK(layout.desc.mask_offset % 4 == 0);
                CHECK(layout.desc.mask_offset + sizeof(ExpertLiveGroups) <= start + layout.bytes);
                CHECK(layout.bytes < pair_bytes);
            }
            start += layout.bytes;
            ++admitted;
        }
        CHECK(admitted > int(budget / pair_bytes));
        CHECK(start + admitted * sizeof(ExpertSlotDesc) <= budget);
        if (mode == ExpertSlotKind::PrunedW1) w1_slots = admitted;
        else CHECK(admitted > w1_slots);
    }
}

void test_scheduler() {
    using namespace rdna4::runtime;
    ExpertBatchGrouper g(5, 6);
    int ids[]{3, 0, 4, 3, 3, 3};
    float w[]{.25f, 1, 0, -1, .75f, 2};
    auto before = allocations;
    for (int i = 0; i < 100; ++i) {
        g.group({}, {}, 2);
        g.group({ids, 2}, {w, 2}, 2);
        g.group(ids, w, 2);
    }
    CHECK(allocations == before);
    CHECK(g.active_experts == std::vector<int>({3, 0, 4}));
    CHECK(g.offsets == std::vector<int>({0, 4, 5, 6}));
    CHECK(g.token_indices == std::vector<int>({0, 1, 2, 2, 0, 1}));
    CHECK(g.route_indices == std::vector<int>({0, 3, 4, 5, 1, 2}));
    CHECK(g.weights == std::vector<float>({.25f, -1, .75f, 2, 1, 0}));
    ids[0] = -1;
    try { g.group(ids, w, 2); CHECK(false); } catch (const std::out_of_range&) {}

    FrequencyResidencyTracker f(2, 4, .5);
    CHECK(f.ranking()[0] == 0 && f.ranking()[1] == 5);
    std::istringstream text("1 3\n0 2\n");
    CHECK(f.load(text) && f.ranking()[0] == 7 && f.ranking()[1] == 2);
    std::istringstream bad("1 2 1 2");
    CHECK(!f.load(bad) && f.ranking()[0] == 7);
    std::string binary("STRP");
    uint32_t header[]{1, 2, 4, 2, 2};
    uint16_t pairs[]{0, 3, 1, 0};
    binary.append(reinterpret_cast<char*>(header), sizeof header);
    binary.append(reinterpret_cast<char*>(pairs), sizeof pairs);
    std::istringstream profile(binary), truncated(binary.substr(0, binary.size()-1));
    CHECK(f.load(profile) && f.ranking()[0] == 3 && f.ranking()[1] == 4);
    CHECK(!f.load(truncated));
    int routes[]{2, 3, 2, 1};
    f.observe(0, routes, 2);
    CHECK(f.score(2) == 1.5 && f.score(3) == .5 && f.score(6) == 0);
    f.observe(0, {routes, 2}, 2);
    CHECK(f.score(2) == 1.75 && f.score(3) == 1.25);
    auto tier = [](int id) { return id == 2 || id == 3 ? -1 : 0; };
    ExpertSwap swaps[2]{};
    CHECK(f.swaps(rdna4::Placement::Frozen, tier, swaps) == 0);
    CHECK(f.swaps(rdna4::Placement::Epoch, tier, swaps, 1.5) == 1);
    CHECK(f.swaps(rdna4::Placement::Async, tier, swaps) == 2);
    CHECK(swaps[0].incoming == 2 && swaps[1].incoming == 3);
    CHECK(swaps[0].outgoing != swaps[1].outgoing);
    HeterogeneousLayerCost c;
    CHECK(!c.admit(0, 0, 0, 0, 0));
    CHECK(!c.admit(0, 0, 1, 3072, 3072));
    CHECK(c.admit(0, 0, 4, 3072, 12288));
    CHECK(!c.admit(0, 0, 4, 3072, 12288, 230));
    CHECK(!c.admit(30, 0, 4, 3072, 12288));
    CHECK(!c.admit(0, 0, 4, 3072, 4000000));
    c.signal_us = 200;
    CHECK(!c.admit(0, 0, 4, 3072, 12288));
}

void test_gemm_nt() {
    constexpr int rows = 11, max_nt = 16;
    std::mt19937 rng(91);
    const auto& scalar = nc::mxfp4_ops_scalar();
    const auto isas = available_mxfp4_ops();
    for (int cols : {32, 96, 768, 4096}) {
        const int nb = cols / nc::QK_MXFP4;
        std::vector<nc::block_mxfp4> w(rows * nb);
        fill_mxfp4(w, rng, 119, 14);
        std::vector<float> input(max_nt * cols), ref(max_nt * rows), actual(ref.size());
        std::vector<nc::Q8Block32> x(max_nt * nb);
        for (auto& v : input) v = float(int(rng() % 2001) - 1000) / 1000;
        nc::quantize_f32_to_q8_32(input.data(), x.data(), int(input.size()));
        const nc::Q8Block32* x_ptrs[max_nt];
        float* y_ptrs[max_nt];
        for (int t = 0; t < max_nt; ++t) {
            x_ptrs[t] = x.data() + (max_nt - 1 - t) * nb;
            y_ptrs[t] = actual.data() + t * rows;
            scalar.gemv(w.data(), x_ptrs[t], ref.data() + t * rows, rows, cols);
        }
        for (const auto* ops : isas) {
            CHECK(ops->gemm_nt != nullptr);
            if (!ops->gemm_nt) continue;
            for (int nt : {1, 2, 3, 4, 7, 16}) {
                std::fill(actual.begin(), actual.end(), 0.f);
                ops->gemm_nt(w.data(), x_ptrs, y_ptrs, nt, rows, cols);
                const size_t used = nt * rows;
                const double error = relative_l2({ref.data(), used}, {actual.data(), used});
                std::printf("gemm_nt %s cols=%d NT=%d relL2=%.9g\n", ops->name, cols, nt, error);
                CHECK(error < 1e-5);
                CHECK(std::all_of(actual.begin() + used, actual.end(), [](float v) { return v == 0.f; }));
            }
            if (ops->gemv2) {
                float singles[2 * rows];
                for (int t = 0; t < 2; ++t) ops->gemv(w.data(), x_ptrs[t], singles + t * rows, rows, cols);
                ops->gemv2(w.data(), x_ptrs, y_ptrs, rows, cols);
                CHECK(std::memcmp(singles, actual.data(), sizeof(singles)) == 0);
            }
        }
    }
}

void test_decode_pair_expert() {
    if (nc::detect_mxfp4_cpu_isa() < nc::CpuMxfp4Isa::Avx512Vnni) return;
    constexpr int L = 768, F = 4096, up_stride = L / 32, down_stride = F / 32;
    const auto& ops = nc::mxfp4_ops_avx512();
    CHECK(ops.gemv2 != nullptr);
    if (!ops.gemv2) return;
    std::mt19937 rng(97);
    std::vector<nc::block_mxfp4> up(F * up_stride), down(L * down_stride);
    fill_mxfp4(up, rng, 119, 5);
    fill_mxfp4(down, rng, 119, 5);
    std::vector<float> input(2 * L), reference(2 * L), actual(2 * L), h(2 * F);
    std::vector<nc::Q8Block32> x(2 * up_stride), hq(2 * down_stride);
    for (auto& v : input) v = float(int(rng() % 2001) - 1000) / 1000;
    nc::quantize_f32_to_q8_32(input.data(), x.data(), 2 * L);
    const nc::Q8Block32* x_ptrs[] = {x.data(), x.data() + up_stride};
    const nc::Q8Block32* hq_ptrs[] = {hq.data(), hq.data() + down_stride};
    constexpr float weights[] = {0.25f, 0.7f};

    for (int t = 0; t < 2; ++t) {
        ops.gemv(up.data(), x_ptrs[t], h.data(), F, L);
        for (int r = 0; r < F; ++r) h[r] = nc::relu_clamp_sqr(h[r], 16.f);
        nc::quantize_f32_to_q8_32(h.data(), hq.data(), F);
        ops.gemv(down.data(), hq.data(), reference.data() + t * L, L, F);
        for (int d = 0; d < L; ++d) reference[t * L + d] *= weights[t];
    }
    for (int r = 0; r < F; r += 256) {
        float* out[] = {h.data() + r, h.data() + F + r};
        ops.gemv2(up.data() + r * up_stride, x_ptrs, out, 256, L);
        for (int t = 0; t < 2; ++t) {
            for (int i = 0; i < 256; ++i) out[t][i] = nc::relu_clamp_sqr(out[t][i], 16.f);
            nc::quantize_f32_to_q8_32(out[t], hq.data() + t * down_stride + r / 32, 256);
        }
    }
    for (int r = 0; r < L; r += 64) {
        float* out[] = {actual.data() + r, actual.data() + L + r};
        ops.gemv2(down.data() + r * down_stride, hq_ptrs, out, 64, F);
        for (int t = 0; t < 2; ++t)
            for (int i = 0; i < 64; ++i) out[t][i] *= weights[t];
    }
    CHECK(std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)) == 0);
}

void test_expert_major() {
    constexpr int L = 768, F = 4096, E = 3, K = 2, stride = L * F / 32;
    std::mt19937 rng(92);
    std::vector<nc::block_mxfp4> up(E*stride), down(E*stride);
    fill_mxfp4(up, rng, 119, 5);
    fill_mxfp4(down, rng, 119, 5);
    const auto isas = available_mxfp4_ops();
    rdna4::runtime::ExpertBatchGrouper g(E, 64*K);
    for (int m : {1, 8, 64}) {
        std::vector<int> ids(m*K);
        std::vector<float> w(m*K), input(m*L), ref(m*L), actual(m*L), h(F), partial(m*K*L);
        std::vector<nc::Q8Block32> x(m*L/32), hidden(m*K*F/32);
        for (auto& v : input) v = float(int(rng()%2001)-1000)/1000;
        nc::quantize_f32_to_q8_32(input.data(), x.data(), m*L);
        for (int r = 0; r < m*K; ++r) {
            // Shift the last route to exercise odd expert buckets at larger batch sizes.
            const int e = ids[r] = (r + r/K/4 + (m > 1 && r == m*K - 1)) % E;
            w[r] = float(rng()%1000)*.00316f;
            nc::run_expert_mxfp4_cpu(nc::mxfp4_ops_scalar(), up.data()+e*stride, down.data()+e*stride,
                x.data()+(r/K)*L/32, h.data(), hidden.data(), ref.data()+(r/K)*L, L, F, w[r], 16);
        }
        g.group(ids, w, K);
        std::vector<const float*> routes(m*K);
        for (int j = 0; j < m*K; ++j) routes[g.route_indices[j]] = partial.data() + j*L;
        for (const auto* ops : isas) {
            for (size_t b = 0; b < g.active_experts.size(); ++b) {
                int e = g.active_experts[b], j = g.offsets[b];
                nc::run_expert_mxfp4_batch_cpu(*ops, up.data()+e*stride, down.data()+e*stride, x.data(),
                    h.data(), hidden.data()+j*F/32, partial.data()+j*L, g.token_indices.data()+j,
                    g.weights.data()+j, g.offsets[b+1]-j, L, F, 16);
            }
            std::fill(actual.begin(), actual.end(), 0.f);
            for (int r = 0; r < m*K; ++r)
                for (int d = 0; d < L; ++d) actual[(r/K)*L+d] += routes[r][d];
            const double error = relative_l2(ref, actual);
            std::printf("expert-major %s M=%d relL2=%.9g\n", ops->name, m, error);
            CHECK(error < 1e-5);
        }
    }
}

void benchmark_expert_batch() {
    constexpr int L = 768, F = 4096, M = 32, blocks = L * F / nc::QK_MXFP4;
    std::mt19937 rng(93);
    std::vector<nc::block_mxfp4> up(blocks), down(blocks);
    fill_mxfp4(up, rng, 119, 5);
    fill_mxfp4(down, rng, 119, 5);
    std::vector<float> input(M * L), partial(M * L);
    std::vector<nc::Q8Block32> x(M * L / nc::QK_MXFP4), hidden(M * F / nc::QK_MXFP4);
    float tile[nc::QK_MXFP4];
    int tokens[M];
    float weights[M];
    for (int t = 0; t < M; ++t) {
        tokens[t] = t;
        weights[t] = 1.f;
    }
    for (auto& v : input) v = float(int(rng() % 2001) - 1000) / 1000;
    nc::quantize_f32_to_q8_32(input.data(), x.data(), int(input.size()));

    for (const auto* ops : available_mxfp4_ops()) {
        auto gemv_ops = *ops;
        gemv_ops.gemm_nt = nullptr;
        const auto measure = [&](const nc::Mxfp4CpuOps& table) {
            const auto start = std::chrono::steady_clock::now();
            nc::run_expert_mxfp4_batch_cpu(table, up.data(), down.data(), x.data(), tile, hidden.data(),
                partial.data(), tokens, weights, M, L, F, 16);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        };
        measure(gemv_ops);
        const auto reference = partial;
        measure(*ops);
        CHECK(relative_l2(reference, partial) < 1e-5);
        std::array<double, 7> gemv_ms{}, gemm_ms{};
        for (size_t i = 0; i < gemv_ms.size(); ++i) {
            if (i % 2 == 0) {
                gemv_ms[i] = measure(gemv_ops);
                gemm_ms[i] = measure(*ops);
            } else {
                gemm_ms[i] = measure(*ops);
                gemv_ms[i] = measure(gemv_ops);
            }
        }
        std::sort(gemv_ms.begin(), gemv_ms.end());
        std::sort(gemm_ms.begin(), gemm_ms.end());
        const double before = gemv_ms[gemv_ms.size() / 2], after = gemm_ms[gemm_ms.size() / 2];
        std::printf("32-token expert %s (median): GEMV %.3f ms, GEMM %.3f ms, %.2fx\n",
                    ops->name, before, after, before / after);
    }
}

void test_mxfp4_isa_parity() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(122, 132);
    std::uniform_real_distribution<float> f_dist(-1.5f, 1.5f);

    const int32_t rows = 64, cols = 768;
    const int32_t nb = cols / nc::QK_MXFP4;
    std::vector<nc::block_mxfp4> W(static_cast<size_t>(rows) * nb);
    for (auto & blk : W) {
        blk.e = static_cast<uint8_t>(exp_dist(rng));
        for (int j = 0; j < 16; ++j) blk.qs[j] = static_cast<uint8_t>(byte_dist(rng));
    }
    std::vector<float> x(cols);
    for (float & v : x) v = f_dist(rng);

    std::vector<float> y_ref(rows, 0.0f);
    nc::gemv_mxfp4_f32_ref(W.data(), x.data(), y_ref.data(), rows, cols);

    std::vector<nc::Q8Block32> x_q8(nb);
    nc::quantize_f32_to_q8_32(x.data(), x_q8.data(), cols);

    auto check_isa = [&](const nc::Mxfp4CpuOps & ops) {
        std::vector<float> y(rows, 0.0f);
        ops.gemv(W.data(), x_q8.data(), y.data(), rows, cols);
        double num = 0.0, den = 0.0;
        for (int32_t r = 0; r < rows; ++r) {
            const double d = double(y[r]) - double(y_ref[r]);
            num += d * d;
            den += double(y_ref[r]) * double(y_ref[r]);
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
        // Q8_32 activation quantization gives relL2 ~ 2e-3 vs FP32 reference;
        // scalar vs AVX2 vs AVX-512 must match each other to < 1e-5!
        CHECK(rel_l2 < 1e-2);
        return y;
    };

    const auto y_scalar = check_isa(nc::mxfp4_ops_scalar());
    const auto hw = nc::detect_mxfp4_cpu_isa();

    auto check_exact_vs_scalar = [&](const nc::Mxfp4CpuOps & ops) {
        const auto y = check_isa(ops);
        double num = 0.0, den = 0.0;
        for (int32_t r = 0; r < rows; ++r) {
            const double d = double(y[r]) - double(y_scalar[r]);
            num += d * d;
            den += double(y_scalar[r]) * double(y_scalar[r]);
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
        CHECK(rel_l2 < 1e-5);
    };

    if (static_cast<int>(hw) >= static_cast<int>(nc::CpuMxfp4Isa::Avx2)) {
        check_exact_vs_scalar(nc::mxfp4_ops_avx2());
    }
    if (static_cast<int>(hw) >= static_cast<int>(nc::CpuMxfp4Isa::Avx512Vnni)) {
        check_exact_vs_scalar(nc::mxfp4_ops_avx512());
    }
}

void test_gdp_rectangular_equivalence() {
    // Verify that rectangular state S[64, 128] produces bit-equivalent output to
    // ggml's padded square state S_sq[128, 128] across 3 Householder steps!
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    constexpr int D = 128, V = 64, R = 3;

    std::vector<float> S_sq(D * D, 0.0f);
    std::vector<float> S_rect(V * D, 0.0f);

    const float g = -0.15f;
    const float decay = std::exp(g);
    const float beta[R] = {0.2f, 0.35f, 0.5f};
    std::vector<float> k(R * D), v(R * V), q(D);
    for (float & x : k) x = dist(rng);
    for (float & x : v) x = dist(rng);
    for (float & x : q) x = dist(rng);

    // Square reference (matching ggml_compute_forward_gated_delta_net_one_chunk)
    for (float & x : S_sq) x *= decay;
    for (int r = 0; r < R; ++r) {
        std::vector<float> delta(D, 0.0f);
        for (int j = 0; j < D; ++j) {
            float sum = 0.0f;
            for (int i = 0; i < D; ++i) sum += S_sq[j * D + i] * k[r * D + i];
            const float vj = (j < V) ? v[r * V + j] : 0.0f;
            delta[j] = (vj - sum) * beta[r];
        }
        for (int j = 0; j < D; ++j)
            for (int i = 0; i < D; ++i) S_sq[j * D + i] += delta[j] * k[r * D + i];
    }
    std::vector<float> out_sq(V, 0.0f);
    const float scale = 1.0f / std::sqrt(float(D));
    for (int j = 0; j < V; ++j) {
        float sum = 0.0f;
        for (int i = 0; i < D; ++i) sum += S_sq[j * D + i] * q[i];
        out_sq[j] = sum * scale;
    }

    // Rectangular 2x-faster state [V, D]
    for (float & x : S_rect) x *= decay;
    for (int r = 0; r < R; ++r) {
        for (int j = 0; j < V; ++j) {
            float sum = 0.0f;
            for (int i = 0; i < D; ++i) sum += S_rect[j * D + i] * k[r * D + i];
            const float delta = (v[r * V + j] - sum) * beta[r];
            for (int i = 0; i < D; ++i) S_rect[j * D + i] += delta * k[r * D + i];
        }
    }
    std::vector<float> out_rect(V, 0.0f);
    for (int j = 0; j < V; ++j) {
        float sum = 0.0f;
        for (int i = 0; i < D; ++i) sum += S_rect[j * D + i] * q[i];
        out_rect[j] = sum * scale;
    }

    float max_diff = 0.0f;
    for (int j = 0; j < V; ++j) max_diff = std::max(max_diff, std::fabs(out_sq[j] - out_rect[j]));
    CHECK(max_diff < 1e-6f);
}

void test_gdp_fused_gates() {
    constexpr int M = 2, H = 24, R = 3;
    std::array<float, M * H> alpha{}, stored_decay{};
    std::array<float, M * R * H> beta{}, stored_beta{};
    for (size_t i = 0; i < alpha.size(); ++i) alpha[i] = float(int(i) - 20) * 1.25f;
    for (size_t i = 0; i < beta.size(); ++i) beta[i] = float(int(i % 31) - 15) * 2.0f;
    for (float decay_min : {0.f, -0.4f}) {
        for (size_t i = 0; i < alpha.size(); ++i) {
            const float x = alpha[i] + 0.25f;
            const float g = (x > 20.f ? x : std::log1p(std::exp(x))) * -0.20f;
            stored_decay[i] = decay_min < 0.f ? std::clamp(g, decay_min, 0.f) : g;
        }
        for (size_t i = 0; i < beta.size(); ++i)
            stored_beta[i] = 1.f / (1.f + std::exp(-beta[i]));
        for (int h = 0; h < H; ++h) {
            float eager = 0.5f, fused = eager;
            for (int t = 0; t < M; ++t) {
                const int i = t * H + h;
                eager *= std::exp(stored_decay[i]);
                fused *= std::exp(nc::gdp_log_decay(alpha[i], 0.25f, -0.20f, decay_min));
                for (int r = 0; r < R; ++r) {
                    const int j = (t * R + r) * H + h;
                    const float k = 0.1f * float(r + 1);
                    const float v = 0.2f * float(t + 1);
                    eager = std::fma((v - eager * k) * stored_beta[j], k, eager);
                    fused = std::fma((v - fused * k) * nc::gdp_beta(beta[j]), k, fused);
                }
                CHECK(std::bit_cast<uint32_t>(eager) == std::bit_cast<uint32_t>(fused));
            }
        }
    }
}

void test_activation_and_config() {
    const auto cfg = nc::NemoConfig::default_nano_95b();
    CHECK(cfg.n_recr_layers() == 32);
    CHECK(cfg.n_attn_layers() == 8);
    CHECK(cfg.n_moe_layers() == 28);
    CHECK(cfg.ssm_channels() == 16896);
    CHECK(cfg.expert_pair_bytes(3) == 3342336u);

    // relu_clamp_sqr: negative -> 0, positive -> (16 * tanh(x / 16))^2
    CHECK(nc::relu_clamp_sqr(-3.0f) == 0.0f);
    CHECK(nc::relu_clamp_sqr(0.0f) == 0.0f);
    const float y8 = 16.0f * std::tanh(0.5f);
    CHECK(std::fabs(nc::relu_clamp_sqr(8.0f) - y8 * y8) < 1e-4f);
    CHECK(nc::relu_clamp_sqr(1000.0f) < 256.01f && nc::relu_clamp_sqr(1000.0f) > 255.99f);
}

void test_planner() {
    rdna4::WeightIndex w;
    w.model.architecture = "nemochonk";
    w.model.layers = 40;
    w.model.hidden = 3072;
    w.model.experts = 512;
    w.model.active = 10;
    w.bytes = 58025000000ull; // ~54.04 GiB

    CHECK(rdna4::identify(w.model) == "nemochonk-nano-95b");

    // 1. Single 16GB headless RX 9070 XT -> runnable with hot VRAM expert cache!
    rdna4::HardwareProfile h;
    h.threads = 16;
    h.total_ram = 64ull << 30;
    h.available_ram = 48ull << 30;
    rdna4::GpuInfo g0;
    g0.hip_ordinal = 0;
    g0.name = "AMD Radeon RX 9070 XT";
    g0.arch = "gfx1201";
    g0.vram_total = 16304 * rdna4::MiB;
    g0.vram_free = 16100 * rdna4::MiB;
    g0.wddm_known = true;
    g0.wddm_budget = 15800 * rdna4::MiB;
    g0.wddm_usage = 64 * rdna4::MiB;
    g0.display_known = true;
    g0.drives_display = false;
    h.gpus.push_back(g0);

    {
        rdna4::UserRequest u;
        u.context = 8192;
        const auto p = rdna4::make_plan(h, nullptr, w, u);
        CHECK(p.family == "nemochonk-nano-95b");
        CHECK(p.runnable);
        CHECK(p.shortfall == 0);
        const auto & np = std::get<rdna4::NemoChonkPlan>(p.backend);
        CHECK(np.gpu_ids.size() == 1 && np.gpu_ids[0] == 0);
        CHECK(np.expert_cache_primary > 2000 * rdna4::MiB); // ~3.5+ GiB hot MXFP4 experts on 16GB!
    }

    // 2. Dual 9070 XT + 9060 XT -> adds huge second GPU expert tier!
    {
        rdna4::GpuInfo g1 = g0;
        g1.hip_ordinal = 1;
        g1.name = "AMD Radeon RX 9060 XT";
        g1.arch = "gfx1200";
        g1.drives_display = true;
        g1.wddm_budget = 15419 * rdna4::MiB;
        g1.wddm_usage = 900 * rdna4::MiB;
        h.gpus.push_back(g1);

        rdna4::UserRequest u;
        u.context = 8192;
        const auto p = rdna4::make_plan(h, nullptr, w, u);
        CHECK(p.runnable);
        const auto & np = std::get<rdna4::NemoChonkPlan>(p.backend);
        CHECK(np.gpu_ids.size() == 2);
        CHECK(np.expert_cache_secondary > 8000 * rdna4::MiB); // ~11+ GiB hot MXFP4 experts on 9060 XT!
    }
}

// MOFU_NEMO_PREFILL_PEER: prefill (M >= 4) folds host-backed GPU1 routes into the CPU path by default, so
// Dual prefill schedules exactly like Single; decode always keeps the cost model.
void test_prefill_peer_policy() {
    using nc::PeerRoute;
    using nc::PrefillPeer;
    PrefillPeer p = PrefillPeer::On;
    CHECK(nc::parse_prefill_peer("", p) && p == PrefillPeer::Off);
    CHECK(nc::parse_prefill_peer("0", p) && p == PrefillPeer::Off);
    CHECK(nc::parse_prefill_peer("cpu", p) && p == PrefillPeer::Off);
    CHECK(nc::parse_prefill_peer("1", p) && p == PrefillPeer::On);
    CHECK(nc::parse_prefill_peer("peer", p) && p == PrefillPeer::On);
    CHECK(nc::parse_prefill_peer("auto", p) && p == PrefillPeer::Auto);
    CHECK(!nc::parse_prefill_peer("2", p) && p == PrefillPeer::Off);
    CHECK(std::string_view(nc::prefill_peer_name(PrefillPeer::Auto)) == "auto");

    for (PrefillPeer policy : {PrefillPeer::Off, PrefillPeer::On, PrefillPeer::Auto}) {
        // Decode and short batches (M < 4) never change behaviour.
        for (int M : {1, 2, 3}) CHECK(nc::peer_route(policy, M, true, 5) == PeerRoute::CostModel);
        // No GPU1 routes: nothing to offload.
        for (int M : {1, 4, 512}) CHECK(nc::peer_route(policy, M, true, 0) == PeerRoute::Fold);
        // No host copy: GPU1 must execute its routes at any M.
        for (int M : {1, 4, 512}) CHECK(nc::peer_route(policy, M, false, 3) == PeerRoute::Offload);
    }
    for (int M : {4, 64, 512}) {
        CHECK(nc::peer_route(PrefillPeer::Off, M, true, 7) == PeerRoute::Fold);
        CHECK(nc::peer_route(PrefillPeer::On, M, true, 7) == PeerRoute::Offload);
        CHECK(nc::peer_route(PrefillPeer::Auto, M, true, 7) == PeerRoute::CostModel);
    }
    CHECK(nc::kPrefillPeerMinTokens == 4);
}

// Host model of k_grouped_up_q8 / k_grouped_down_q8 (backends/nemochonk/kernels.hip), including the wave32
// lane partitioning and __shfl_xor butterfly reduction order, so CPU CTest pins the arithmetic that
// MOFU_NEMO_PEER_PRECISION=q8 runs on GPU1.
float wave_sum32(std::array<float, 32> v) {
    for (int off = 16; off >= 1; off /= 2) {
        std::array<float, 32> next{};
        for (int l = 0; l < 32; ++l) next[l] = v[l] + v[l ^ off];
        v = next;
    }
    return v[0];
}

float wave_q8_dot(const nc::block_mxfp4* row, const nc::Q8Block32* x, int nb) {
    std::array<float, 32> lane{};
    for (int l = 0; l < 32; ++l) {
        for (int b = l; b < nb; b += 32) {
            int isum = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = row[b].qs[j];
                isum += int(nc::kvalues_mxfp4[q & 0x0F]) * x[b].qs[j];
                isum += int(nc::kvalues_mxfp4[q >> 4]) * x[b].qs[j + 16];
            }
            lane[l] += (nc::e8m0_to_fp32_half(row[b].e) * x[b].d) * float(isum);
        }
    }
    return wave_sum32(lane);
}

void peer_q8_route(const nc::block_mxfp4* up, const nc::block_mxfp4* down, const nc::Q8Block32* x,
                   float weight, int L, int F, float* y) {
    std::vector<float> h(F);
    std::vector<nc::Q8Block32> hq(F / 32);
    for (int r = 0; r < F; ++r) h[r] = nc::relu_clamp_sqr(wave_q8_dot(up + size_t(r) * (L / 32), x, L / 32), 16);
    nc::quantize_f32_to_q8_32(h.data(), hq.data(), F); // k_grouped_up_q8 tail: same absmax/127 + round-half-away
    for (int r = 0; r < L; ++r) y[r] = wave_q8_dot(down + size_t(r) * (F / 32), hq.data(), F / 32) * weight;
}

// Legacy MOFU_NEMO_PEER_PRECISION=f32 peer arithmetic (FP32 activations, FP32 hidden).
void peer_f32_route(const nc::block_mxfp4* up, const nc::block_mxfp4* down, const float* x,
                    float weight, int L, int F, float* y) {
    std::vector<float> h(F);
    nc::gemv_mxfp4_f32_ref(up, x, h.data(), F, L);
    for (auto& v : h) v = nc::relu_clamp_sqr(v, 16);
    nc::gemv_mxfp4_f32_ref(down, h.data(), y, L, F);
    for (int r = 0; r < L; ++r) y[r] *= weight;
}

// MOFU_NEMO_PREFILL_PEER=1 must reproduce MOFU_NEMO_PREFILL_PEER=0 (CPU fold) numerics. The Q8 peer kernels
// match the CPU batch path to float-reassociation level, while the legacy FP32 peer path is orders of magnitude
// further away (the Wave 1 p512 score drift 13.5363 -> 11.6691).
void test_peer_q8_parity() {
    using nc::PeerPrecision;
    PeerPrecision p = PeerPrecision::F32;
    CHECK(nc::parse_peer_precision("", p) && p == PeerPrecision::Q8);
    CHECK(nc::parse_peer_precision("q8", p) && p == PeerPrecision::Q8);
    CHECK(nc::parse_peer_precision("f32", p) && p == PeerPrecision::F32);
    CHECK(nc::parse_peer_precision("fp32", p) && p == PeerPrecision::F32);
    CHECK(!nc::parse_peer_precision("bf16", p) && p == PeerPrecision::Q8);
    CHECK(std::string_view(nc::peer_precision_name(PeerPrecision::F32)) == "f32");
    for (int M : {1, 2, 3}) CHECK(!nc::peer_uses_q8(PeerPrecision::Q8, M)); // decode keeps FP32 peer kernels
    for (int M : {4, 512}) {
        CHECK(nc::peer_uses_q8(PeerPrecision::Q8, M));
        CHECK(!nc::peer_uses_q8(PeerPrecision::F32, M));
    }
    CHECK(nc::q8_32_bytes(512, 768) == 512u * 24u * sizeof(nc::Q8Block32));

    constexpr int L = 768, F = 4096, E = 3, M = 6, K = 2, stride = L * F / 32;
    std::mt19937 rng(94);
    std::vector<nc::block_mxfp4> up(E * stride), down(E * stride);
    fill_mxfp4(up, rng, 119, 5);
    fill_mxfp4(down, rng, 119, 5);
    std::vector<float> input(M * L);
    for (auto& v : input) v = float(int(rng() % 2001) - 1000) / 1000;
    std::vector<nc::Q8Block32> x(M * L / 32);
    nc::quantize_f32_to_q8_32(input.data(), x.data(), M * L);

    std::vector<int> ids(M * K);
    std::vector<float> w(M * K);
    for (int r = 0; r < M * K; ++r) {
        ids[r] = (r + r / K) % E;
        w[r] = 0.25f + float(rng() % 1000) * 0.001f;
    }
    rdna4::runtime::ExpertBatchGrouper g(E, M * K);
    g.group(ids, w, K);
    const int n = M * K;
    std::vector<float> cpu(n * L), q8(n * L), f32(n * L), tile(nc::QK_MXFP4);
    std::vector<nc::Q8Block32> hidden(n * F / 32);
    for (const auto* ops : available_mxfp4_ops()) {
        for (size_t b = 0; b < g.active_experts.size(); ++b) {
            const int e = g.active_experts[b], j = g.offsets[b];
            nc::run_expert_mxfp4_batch_cpu(*ops, up.data() + e * stride, down.data() + e * stride, x.data(),
                tile.data(), hidden.data() + j * F / 32, cpu.data() + j * L, g.token_indices.data() + j,
                g.weights.data() + j, g.offsets[b + 1] - j, L, F, 16);
        }
        for (int j = 0; j < n; ++j) {
            const int e = ids[g.route_indices[j]], t = g.token_indices[j];
            peer_q8_route(up.data() + e * stride, down.data() + e * stride, x.data() + t * (L / 32),
                          g.weights[j], L, F, q8.data() + j * L);
            peer_f32_route(up.data() + e * stride, down.data() + e * stride, input.data() + t * L,
                           g.weights[j], L, F, f32.data() + j * L);
        }
        const double q8_err = relative_l2(cpu, q8), f32_err = relative_l2(cpu, f32);
        std::printf("peer parity %s: q8 relL2=%.3g f32 relL2=%.3g\n", ops->name, q8_err, f32_err);
        CHECK(q8_err < 1e-5);
        CHECK(f32_err > 100 * q8_err);
    }
}

void test_decode_peer_policy() {
    nc::DecodePeer mode = nc::DecodePeer::Cost;
    CHECK(nc::parse_decode_peer("", mode) && mode == nc::DecodePeer::Cost);
    CHECK(nc::parse_decode_peer("cost", mode) && mode == nc::DecodePeer::Cost);
    CHECK(nc::parse_decode_peer("0", mode) && mode == nc::DecodePeer::Off);
    CHECK(nc::parse_decode_peer("cpu", mode) && mode == nc::DecodePeer::Off);
    CHECK(nc::parse_decode_peer("1", mode) && mode == nc::DecodePeer::On);
    CHECK(nc::parse_decode_peer("auto", mode) && mode == nc::DecodePeer::Auto);
    CHECK(!nc::parse_decode_peer("bogus", mode) && mode == nc::DecodePeer::Cost);

    nc::DecodePeerPolicy p; // default: Cost, min_routes=2, rtt_floor_us=700
    CHECK(nc::decode_peer_route(p, 0, true) == nc::PeerRoute::Fold);
    CHECK(nc::decode_peer_route(p, 1, true) == nc::PeerRoute::Fold); // below min_routes
    CHECK(nc::decode_peer_route(p, 2, true) == nc::PeerRoute::CostModel);
    CHECK(nc::decode_peer_route(p, 1, false) == nc::PeerRoute::Offload); // no host copy -> must offload
    p.mode = nc::DecodePeer::Off;
    CHECK(nc::decode_peer_route(p, 8, true) == nc::PeerRoute::Fold);
    p.mode = nc::DecodePeer::On;
    CHECK(nc::decode_peer_route(p, 2, true) == nc::PeerRoute::Offload);
    CHECK(nc::decode_peer_route(p, 1, true) == nc::PeerRoute::Fold);
    p.mode = nc::DecodePeer::Cost;
    CHECK(nc::decode_peer_roundtrip(p, false, 900.0) == 700.0); // Frozen ignores timing
    CHECK(nc::decode_peer_roundtrip(p, true, 400.0) == 700.0);  // floor enforced
    CHECK(nc::decode_peer_roundtrip(p, true, 900.0) == 900.0);  // measured above floor
    p.mode = nc::DecodePeer::Auto;
    CHECK(nc::decode_peer_roundtrip(p, false, 900.0) == 900.0);
}

void test_pinned_experts() {
    constexpr size_t G = size_t(1) << 30, record = 3342336;
    CHECK(nc::pin_budget(10 * G, 0, 2 * G, record) == 10 * G / record * record);
    CHECK(nc::pin_budget(10 * G, 8 * G, 2 * G, record) == 6 * G / record * record); // The cap is for all pins.
    CHECK(nc::pin_budget(4 * G, 64 * G, 2 * G, record) == 4 * G / record * record); // It never raises the plan.
    CHECK(nc::pin_budget(10 * G, 2 * G, 2 * G, record) == 0 && nc::pin_budget(10 * G, G, 2 * G, record) == 0);
    CHECK(nc::pin_budget(record - 1, 0, 0, record) == 0 && nc::pin_budget(G, 0, 0, 0) == 0);

    // 3 and 0 are in VRAM, 5 is of a layer without routed experts.
    const std::array ranking{3, 1, 5, 0, 4, 2};
    const std::array<int, 6> at{0, -1, -1, 1, -1, -2};
    CHECK((nc::pin_order(ranking, [&](int id) { return at[size_t(id)]; }) == std::vector<int>{1, 4, 2, 0, 3}));
}

void test_expert_moves() {
    nc::ExpertUse use(2, 4);
    const std::array ids{0, 1, 0, 2}; // Two tokens of two experts.
    use.observe(1, ids, 2);
    const auto score = use.scores();
    CHECK(score[0] == 0 && score[7] == 0);
    CHECK(score[4] > score[6] && score[6] > score[5] && score[5] > 0.9f);

    // GPU 0 holds 0 and 1, GPU 1 holds 2 and 3, the rest is in RAM or on its way.
    const std::array<int, 8> at{0, 0, 1, 1, -1, -1, -1, -2};
    const std::array<float, 8> used{3, 0, 1, 0.2f, 9, 5, 0.4f, 9};
    std::vector<nc::ExpertMove> moves;
    const auto pick = [&](int a, int b) { nc::pick_moves(used, [&](int id) { return at[id]; }, {a, b}, moves); };
    pick(2, 2);
    CHECK(moves.size() == 2); // 6 is used too little, 7 is not to be touched.
    CHECK(moves[0].in == 4 && moves[0].out == 1 && moves[0].gpu == 0);
    CHECK(moves[1].in == 5 && moves[1].out == 3 && moves[1].gpu == 1);
    pick(2, 0);
    CHECK(moves.size() == 2 && moves[1].in == 5 && moves[1].out == 0 && moves[1].gpu == 0);
    pick(0, 1);
    CHECK(moves.size() == 1 && moves[0].in == 4 && moves[0].out == 3);
    pick(0, 0);
    CHECK(moves.empty());

    // 2 on GPU 1 is used more than 1 on GPU 0, 3 is not used enough.
    const std::array<float, 8> busy{3, 0, 4, 0.2f, 9, 5, 0.4f, 9};
    const auto where = [&](int id) { return at[id]; };
    nc::pick_promotions(busy, where, 2, moves);
    CHECK(moves.size() == 1 && moves[0].in == 2 && moves[0].out == 1 && moves[0].gpu == 0);
    nc::pick_promotions(busy, where, 0, moves);
    CHECK(moves.empty());
    nc::pick_promotions(used, where, 2, moves);
    CHECK(moves.empty());
    CHECK(nc::most_used_absent(busy, where) == 4);
    CHECK(nc::most_used_absent(busy, [](int) { return 0; }) == -1);
}

void test_bucket_partition() {
    const std::array<nc::PrefillBucket, 13> buckets{{
        {1025, 0}, {4, 1}, {4, 1}, {4, 1}, {4, 1}, {4, 1}, {4, 1},
        {4, 1}, {4, 1}, {4, 1}, {15, -1}, {3, -1}, {9, -1}
    }};
    const auto capped = nc::plan_buckets(buckets, true, true, 4, 0.45);
    CHECK(capped.local == std::vector<int>({0}));
    CHECK(capped.peer == std::vector<int>({1, 2, 3, 4, 5, 6}));
    CHECK(capped.streamed == std::vector<int>({10, 12}));
    CHECK(capped.cpu == std::vector<int>({7, 8, 9, 11}));
    CHECK(capped.local_routes + capped.peer_routes + capped.streamed_routes + capped.cpu_routes == 1088);
    const auto forced = nc::plan_buckets(buckets, true, false, 4, 0.0);
    CHECK(forced.peer_routes == 36);
    CHECK(forced.cpu_routes == 27);
    CHECK(forced.streamed.empty());
    const auto off = nc::plan_buckets(buckets, false, true, 4, 1.0);
    CHECK(off.peer.empty());
    CHECK(off.streamed_routes == 60);
    CHECK(off.cpu == std::vector<int>({11}));
    const auto empty = nc::plan_buckets({}, false, true, 4, 0.45);
    CHECK(empty.local.empty() && empty.peer.empty() && empty.streamed.empty() && empty.cpu.empty());

    const std::array<nc::PrefillBucket, 6> cold{{{4, -1}, {3, -1}, {2, -1}, {2, -1}, {2, -1}, {1, -1}}};
    CHECK(nc::default_prefill_gpu_share(false) == 0.78);
    const auto defaults = nc::plan_buckets(cold, false, false, nc::kPrefillGpuMin, nc::default_prefill_gpu_share(false));
    CHECK(defaults.streamed == std::vector<int>({0, 1, 2, 3}));
    CHECK(defaults.cpu == std::vector<int>({4, 5}));
    CHECK(defaults.streamed_routes == 11 && defaults.cpu_routes == 3);
    CHECK(nc::default_prefill_gpu_share(true) == 0.88);
    const auto exact = nc::plan_buckets(cold, false, false, nc::kPrefillGpuMin, nc::default_prefill_gpu_share(true));
    CHECK(exact.streamed == std::vector<int>({0, 1, 2, 3, 4}));
    CHECK(exact.cpu == std::vector<int>({5}));
}

void test_adaptive_prefill_stream() {
    const std::array<nc::PrefillBucket, 6> cold{{{1, -1}, {2, -1}, {2, -1}, {3, -1}, {4, -1}, {5, -1}}};
    auto plan = [&](int M, bool exact, int min_bucket = 0, double share = -1.0) {
        const auto p = nc::prefill_stream_policy(M, exact, min_bucket, share);
        return nc::plan_buckets(cold, false, false, p.min_bucket, p.share);
    };
    CHECK(plan(75, false).streamed == std::vector<int>({5, 4}));
    CHECK(plan(75, false).cpu == std::vector<int>({3, 1, 2, 0}));
    CHECK(plan(4096, false).streamed == std::vector<int>({5, 4, 3, 1}));
    CHECK(plan(512, false).streamed == plan(4096, false).streamed);
    CHECK(plan(75, false, 0, 0.78).streamed == plan(4096, false).streamed);
    CHECK(plan(75, false, 0, 0).streamed.empty());
    CHECK(plan(75, false, 5).streamed == std::vector<int>({5}));
    CHECK(plan(75, true).streamed == plan(4096, true).streamed);
    CHECK(nc::prefill_stream_policy(128, false).min_bucket == 4);
    CHECK(nc::prefill_stream_policy(129, false).min_bucket == 3);
}

void test_draft_expert_ranking() {
    std::istringstream profile("3 6\n40 7\n8 4\n40 2\n");
    nc::ExpertProfileRows rows;
    CHECK(nc::read_expert_profile(profile, 40, 512, rows));
    std::array<float, 512> bias{};
    bias[17] = bias[19] = 1.f;
    bias[301] = 2.f;
    const auto ranked = nc::rank_draft_experts(rows, bias);
    CHECK(ranked.profiled == 2 && ranked.experts.size() == 512);
    CHECK(std::vector<int>(ranked.experts.begin(), ranked.experts.begin() + 4) ==
          std::vector<int>({7, 2, 301, 17}));
    CHECK(ranked.experts[4] == 19);
    const auto fallback = nc::rank_draft_experts({{3, 6}}, bias);
    CHECK(fallback.profiled == 0 && fallback.experts.front() == 301);
    std::vector<int> all = ranked.experts;
    std::sort(all.begin(), all.end());
    for (int i = 0; i < 512; ++i) CHECK(all[i] == i);

    std::stringstream binary;
    const uint32_t header[] = {1, 41, 512, 3, 2};
    const uint16_t entries[] = {40, 99, 2, 124};
    binary.write("STRP", 4);
    binary.write(reinterpret_cast<const char*>(header), sizeof header);
    binary.write(reinterpret_cast<const char*>(entries), sizeof entries);
    CHECK(nc::read_expert_profile(binary, 40, 512, rows));
    CHECK(nc::rank_draft_experts(rows, bias).experts.front() == 99);
    std::istringstream duplicate("40 8\n40 8\n");
    CHECK(!nc::read_expert_profile(duplicate, 40, 512, rows));
    CHECK(nc::rank_draft_experts(rows, bias).experts.front() == 99);
    CHECK(nc::auto_draft_experts(4096, true) == 256);
    CHECK(nc::auto_draft_experts(1024, true) == 128);
    CHECK(nc::auto_draft_experts(7, true) == 0);
    CHECK(nc::auto_draft_experts(4096, false) == 0);
}

void test_ordered_bucket_csr() {
    const int routes[] = {9, 2, 0, 10, 8, 1};
    int scratch[12]{};
    int32_t csr[11]{};
    CHECK(nc::build_route_csr(4, 3, routes, scratch, csr));
    const int32_t expected[] = {0, 3, 3, 4, 6, 2, 5, 1, 4, 0, 3};
    CHECK(std::equal(std::begin(csr), std::end(csr), std::begin(expected)));
    const int duplicate[] = {0, 2, 0};
    const int outside[] = {0, 12};
    CHECK(!nc::build_route_csr(4, 3, duplicate, scratch, csr));
    CHECK(!nc::build_route_csr(4, 3, outside, scratch, csr));
    CHECK(!nc::build_route_csr(4, 3, routes, scratch, std::span(csr).first(10)));
    CHECK(nc::build_route_csr(4, 3, {}, scratch, csr));
    CHECK(std::all_of(csr, csr + 5, [](int v) { return v == 0; }));
}

void test_profiler_classes_and_completion() {
    using nc::NemoProfiler;
    using enum nc::LayerProfile::Lane;
    static_assert(NemoProfiler::classify(1) == NemoProfiler::Decode);
    static_assert(NemoProfiler::classify(2) == NemoProfiler::Verify);
    static_assert(NemoProfiler::classify(3) == NemoProfiler::Prefill);

    nc::LayerProfile layer;
    layer.completions({5, 2, 4, -1});
    layer.completions({-1, 2, 4, 3});
    layer.completions({0, 2, -1, 3});
    layer.completions({-1, -1, -1, -1});

    NemoProfiler profiler;
    profiler.init(1);
    nc::ClassProfile pass;
    pass.layers.push_back(layer);
    pass.forwards = 1;
    profiler.add(NemoProfiler::Prefill, pass);
    const auto& accumulated = profiler.at(NemoProfiler::Prefill).layers.front();
    CHECK(accumulated.critical[Cpu] == 1 && accumulated.critical[Stream] == 1 && accumulated.critical[Gpu1] == 1);
    CHECK(accumulated.critical[Gpu0] == 0 && accumulated.done_samples[Gpu0] == 3 &&
          accumulated.done_samples[Gpu1] == 2);
    profiler.clear();
    CHECK(profiler.empty() && profiler.at(NemoProfiler::Prefill).layers.front().done_samples[Gpu0] == 0);
}

void test_non_temporal_copy() {
    if (nc::detect_mxfp4_cpu_isa() != nc::CpuMxfp4Isa::Avx512Vnni) return;
    std::mt19937 rng(773152);
    constexpr size_t bytes = 4352;
    alignas(64) std::array<uint8_t, bytes> source{}, destination{}, expected{};
    for (auto& u : source) u = static_cast<uint8_t>(rng());
    for (size_t trial = 0; trial < 256; ++trial) {
        const size_t src = rng() % 64;
        const size_t dst = rng() % 64;
        const size_t count = trial < 129 ? trial : rng() % 4097;
        destination.fill(0xd5);
        expected.fill(0xd5);
        std::memcpy(expected.data() + dst, source.data() + src, count);
        nc::copy_mxfp4_avx512(destination.data() + dst, source.data() + src, count);
        CHECK(destination == expected);
    }
}

void test_ordered_host_sum() {
    if (nc::detect_mxfp4_cpu_isa() < nc::CpuMxfp4Isa::Avx512Vnni) return;
    constexpr int cols = 19;
    std::array<float, cols> initial, a, b, c, expected, actual;
    initial.fill(4.f);
    a.fill(1e20f);
    b.fill(-1e20f);
    c.fill(1.f);
    const float* ordered[] = {a.data(), b.data(), c.data()};
    for (const float* base : {static_cast<const float*>(nullptr), static_cast<const float*>(initial.data())}) {
        for (int d = 0; d < cols; ++d) {
            expected[d] = base ? base[d] : 0.f;
            for (const auto* route : ordered) expected[d] += route[d];
        }
        nc::sum_mxfp4_routes_avx512(actual.data(), base, ordered, 3, cols);
        CHECK(std::memcmp(expected.data(), actual.data(), sizeof(expected)) == 0);
    }
}

// Single-workgroup selector contract: 4 x 8-bit radix threshold, ties by smallest index, ascending.
std::vector<int32_t> radix_topk_reference(const std::vector<float>& sc, int32_t top_k) {
    const auto kv_len = static_cast<int32_t>(sc.size());
    std::vector<int32_t> out(static_cast<size_t>(top_k), -1);
    if (kv_len <= top_k) {
        for (int32_t i = 0; i < kv_len; ++i) out[i] = i;
        return out;
    }
    uint32_t prefix = 0;
    int32_t need = top_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        std::array<int32_t, 256> hist{};
        const uint32_t mask = shift == 24 ? 0u : (~0u << (shift + 8));
        for (float f : sc) {
            const uint32_t k = nc::topk::sortable_key(f);
            if ((k & mask) == prefix) ++hist[(k >> shift) & 0xFFu];
        }
        int chosen = 0;
        for (int b = 255; b >= 0; --b) {
            if (hist[b] >= need) { chosen = b; break; }
            need -= hist[b];
        }
        prefix |= static_cast<uint32_t>(chosen) << shift;
    }
    int32_t slot = 0, ties = need;
    for (int32_t i = 0; i < kv_len; ++i) {
        const uint32_t k = nc::topk::sortable_key(sc[i]);
        if (k > prefix || (k == prefix && ties-- > 0)) out[slot++] = i;
    }
    return out;
}

// Plain sort reference: K best by (score desc, index asc), emitted in ascending index order.
std::vector<int32_t> sort_topk_reference(const std::vector<float>& sc, int32_t top_k) {
    const auto kv_len = static_cast<int32_t>(sc.size());
    std::vector<int32_t> out(static_cast<size_t>(top_k), -1);
    if (kv_len <= top_k) {
        for (int32_t i = 0; i < kv_len; ++i) out[i] = i;
        return out;
    }
    std::vector<int32_t> idx(static_cast<size_t>(kv_len));
    for (int32_t i = 0; i < kv_len; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int32_t a, int32_t b) {
        const uint32_t ka = nc::topk::sortable_key(sc[a]), kb = nc::topk::sortable_key(sc[b]);
        return ka != kb ? ka > kb : a < b;
    });
    std::sort(idx.begin(), idx.begin() + top_k);
    std::copy(idx.begin(), idx.begin() + top_k, out.begin());
    return out;
}

void test_indexer_topk_select() {
    constexpr int32_t top_k = 2048;
    std::mt19937 rng(0x70c4u);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::uniform_real_distribution<float> unit(0.f, 1.f);
    enum Dist { Random, Clustered, Negative, HeavyTie, CausalMasked, ExactBin, Count };
    const int32_t lengths[] = {1, 2047, 2048, 2049, 3000, 8193, 20011, 65536 + 37};
    for (int dist = 0; dist < Count; ++dist) {
        for (int32_t kv_len : lengths) {
            std::vector<float> sc(static_cast<size_t>(kv_len));
            for (int32_t i = 0; i < kv_len; ++i) {
                switch (dist) {
                case Random: sc[i] = normal(rng) * 3.f; break;
                // Every key shares the top 11 bits: forces all three histogram levels.
                case Clustered: sc[i] = 1.f + unit(rng) * 0.2f; break;
                case Negative: sc[i] = -std::fabs(normal(rng)) - 1e-3f * unit(rng); break;
                // ReLU-weighted indexer scores: many exact zeros plus a few hundred distinct values.
                case HeavyTie: sc[i] = (rng() % 3 == 0) ? 0.f : static_cast<float>(rng() % 300) * 0.25f; break;
                case CausalMasked: sc[i] = (i % 5 == 0) ? -1e30f : std::fabs(normal(rng)); break;
                case ExactBin: sc[i] = 0.5f; break;
                }
            }
            if (dist == ExactBin) {
                // 1948 keys in the 1000.x level-0 bin and exactly 100 at 10.0: the cutoff bin holds the
                // remaining budget, so the selector stops after level 0 with a partial mask.
                const int32_t n_hi = std::min(kv_len, top_k - 100), n_all = std::min(kv_len, top_k);
                for (int32_t j = 0; j < n_all; ++j) {
                    const auto i = static_cast<int32_t>((static_cast<int64_t>(j) * 7919) % kv_len);
                    sc[i] = j < n_hi ? 1000.f + static_cast<float>(j % 3) : 10.f;
                }
            }
            const auto expected = sort_topk_reference(sc, top_k);
            CHECK(radix_topk_reference(sc, top_k) == expected);
            for (int32_t nb : {1, 2, 7, nc::topk::blocks_per_row(1), nc::topk::blocks_per_row(256)}) {
                std::vector<int32_t> got(static_cast<size_t>(top_k), -7);
                nc::topk::select_reference(sc.data(), kv_len, top_k, nb, got.data());
                CHECK(got == expected);
            }
        }
    }
    // Chunking covers each row exactly once for every launch shape.
    for (int32_t kv_len : {8193, 65536, 262144}) {
        for (int32_t nb : {1, 4, 64}) {
            const int32_t chunk = nc::topk::chunk_size(kv_len, nb);
            CHECK(chunk % nc::topk::kBlockThreads == 0);
            CHECK(static_cast<int64_t>(chunk) * nb >= kv_len);
        }
    }
    // Half a million and a million cells: chunks, list and cache offsets.
    for (int32_t kv_len : {524288, 1048576 - 3, 1048576}) {
        std::vector<float> sc(static_cast<size_t>(kv_len));
        for (auto& v : sc) v = normal(rng);
        sc.back() = sc[static_cast<size_t>(kv_len) / 2] = 100.f;
        const auto expected = sort_topk_reference(sc, top_k);
        for (int32_t nb : {1, nc::topk::blocks_per_row(256), nc::topk::blocks_per_row(1)}) {
            CHECK(static_cast<int64_t>(nc::topk::chunk_size(kv_len, nb)) * nb >= kv_len);
            CHECK(static_cast<int64_t>(nc::topk::chunk_size(kv_len, nb)) * nb <= std::numeric_limits<int32_t>::max());
            std::vector<int32_t> got(static_cast<size_t>(top_k), -7);
            nc::topk::select_reference(sc.data(), kv_len, top_k, nb, got.data());
            CHECK(got == expected);
        }
    }
    static_assert(rdna4::kvq8::cache_bytes(true, size_t(8) * 1048576, 256) == 2281701376ull, "above 2^31 bytes");
    static_assert(rdna4::kvq8::cache_bytes(false, size_t(8) * 1048576, 256) == 4294967296ull, "above 2^32 bytes");
    static_assert(rdna4::kvq8::scale_offset(size_t(8) * 1048576, 256) == 2147483648ull, "scales behind 2^31 codes");
    CHECK(nc::topk::blocks_per_row(1) == nc::topk::kMaxBlocks);
    CHECK(nc::topk::blocks_per_row(nc::topk::kMaxRows) >= 1);
}

// MOFU_*_KV_Q8 switch for the duration of a scope (nullptr = unset).
struct ScopedEnv {
    const char * key;
    ScopedEnv(const char * k, const char * v) : key(k) { set(v); }
    ~ScopedEnv() { set(nullptr); }
    void set(const char * v) const {
#ifdef _WIN32
        _putenv_s(key, v ? v : "");
#else
        if (v) setenv(key, v, 1); else unsetenv(key);
#endif
    }
};

// Q8_0 MQA K/V cache (D = 256, one KV head): row round trip, dot products through a sparse index list, budget.
void test_kv_q8() {
    namespace kq = rdna4::kvq8;
    constexpr size_t kDim = 256, kContext = 131;
    CHECK(kq::cache_bytes(true, 1, kDim) == 272 && kq::cache_bytes(false, 1, kDim) == 512);

    std::mt19937 rng(77);
    std::normal_distribution<float> normal;
    std::vector<float> src(kContext * kDim), got(kDim), q(kDim);
    for (size_t t = 0; t < kContext; ++t)
        for (size_t d = 0; d < kDim; ++d) src[t * kDim + d] = normal(rng) * (d / 32 == t % 8 ? 20.0f : 1.0f);
    for (auto & x : q) x = normal(rng);

    // Two layers back to back, as in the engine's arena: each layer is a self-contained codes + scales slice.
    const size_t layer = kq::cache_bytes(true, kContext, kDim);
    std::vector<unsigned char> arena(2 * layer, 0);
    for (size_t t = 0; t < kContext; ++t) kq::store_row(arena.data() + layer, kContext, kDim, t, &src[t * kDim]);
    CHECK(std::all_of(arena.begin(), arena.begin() + layer, [](unsigned char b) { return b == 0; }));

    for (size_t t : {size_t(130), size_t(0), size_t(64), size_t(7), size_t(99)}) {
        const float * x = &src[t * kDim];
        kq::load_row(arena.data() + layer, kContext, kDim, t, got.data());
        CHECK(relative_l2({x, kDim}, got) < 0.01);
        double dot = 0, dot_q8 = 0, qn = 0, xn = 0;
        for (size_t d = 0; d < kDim; ++d) {
            dot += double(q[d]) * x[d];
            dot_q8 += double(q[d]) * got[d];
            qn += double(q[d]) * q[d];
            xn += double(x[d]) * x[d];
        }
        CHECK(std::fabs(dot - dot_q8) < 5e-3 * std::sqrt(qn * xn));
    }

    // Planner: 6,400 B/token by default, 10,240 B/token in FP16; the freed VRAM goes to primary expert slots.
    rdna4::WeightIndex w;
    w.model.architecture = "nemochonk";
    w.model.layers = 40;
    w.model.experts = 512;
    w.model.active = 10;
    w.bytes = 58025000000ull;
    const auto q8 = rdna4::needs_nemochonk(w);
    CHECK(q8.kv_per_token == 6400);
    {
        ScopedEnv off("MOFU_NEMO_KV_Q8", "0");
        CHECK(rdna4::needs_nemochonk(w).kv_per_token == 10240);
    }
    {
        ScopedEnv exact("MOFU_NEMO_EXACT", "1");
        CHECK(rdna4::needs_nemochonk(w).kv_per_token == 10240);
    }
    CHECK((10240 - q8.kv_per_token) * 262144 / q8.per_expert == 301);
}

} // namespace

int main() {
    test_kv_q8();
    test_indexer_topk_select();
    test_exact_zero_neuron_scan();
    test_pruned_expert_compute();
    test_variable_expert_pool_accounting();
    test_prefill_peer_policy();
    test_pinned_experts();
    test_expert_moves();
    test_bucket_partition();
    test_adaptive_prefill_stream();
    test_draft_expert_ranking();
    test_ordered_bucket_csr();
    test_ordered_host_sum();
    test_non_temporal_copy();
    test_decode_peer_policy();
    test_profiler_classes_and_completion();
    test_peer_q8_parity();
    test_scheduler();
    test_gemm_nt();
    test_decode_pair_expert();
    test_expert_major();
    test_mxfp4_isa_parity();
    test_gdp_rectangular_equivalence();
    test_gdp_fused_gates();
    test_activation_and_config();
    test_planner();
    if (!g_failed) benchmark_expert_batch();
    if (g_failed) {
        std::fprintf(stderr, "nemochonk_cpu_test: %d checks failed\n", g_failed);
        return 1;
    }
    std::printf("nemochonk_cpu_test: all checks passed (isa=%s)\n", nc::select_mxfp4_cpu_ops().name);
    return 0;
}
