#include "config.hpp"
#include "cpu_pool.hpp"
#include "mxfp4_cpu.hpp"
#include "decode_policy.hpp"
#include "expert_use.hpp"
#include "host_pages.hpp"
#include "prefill_policy.hpp"
#include "zero_prune.hpp"
#include "topk_select.hpp"
#include "transfer_tune.hpp"
#include "verify_policy.hpp"
#include "dflash_policy.hpp"
#include "dflash_safetensors.hpp"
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
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <limits>
#include <random>
#include <span>
#include <vector>
#include <thread>
#include <memory>
#include <atomic>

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

// gemvn: NT verification rows share one weight decode, and row t is bit for bit gemv of x[t], on every ISA and row tail.
void test_gemvn() {
    std::mt19937 rng(131);
    for (const auto* ops : available_mxfp4_ops()) {
        CHECK(ops->gemvn != nullptr);
        if (!ops->gemvn) continue;
        for (int cols : {32, 96, 768, 4096}) {
            for (int rows : {1, 3, 4, 11, 64, 256}) {
                const int nb = cols / nc::QK_MXFP4;
                std::vector<nc::block_mxfp4> w(size_t(rows) * nb);
                fill_mxfp4(w, rng, 117, 12);
                std::vector<float> input(size_t(nc::kGemvnMax) * cols);
                for (auto& v : input) v = float(int(rng() % 2001) - 1000) / 997;
                std::vector<nc::Q8Block32> x(size_t(nc::kGemvnMax) * nb);
                nc::quantize_f32_to_q8_32(input.data(), x.data(), int(input.size()));
                std::vector<float> single(size_t(nc::kGemvnMax) * rows), rowsout(single.size());
                const nc::Q8Block32* x_ptrs[nc::kGemvnMax];
                float* y_ptrs[nc::kGemvnMax];
                for (int t = 0; t < nc::kGemvnMax; ++t) {
                    x_ptrs[t] = x.data() + size_t(nc::kGemvnMax - 1 - t) * nb; // any order of activations
                    y_ptrs[t] = rowsout.data() + size_t(t) * rows;
                    ops->gemv(w.data(), x_ptrs[t], single.data() + size_t(t) * rows, rows, cols);
                }
                for (int nt = 1; nt <= nc::kGemvnMax; ++nt) {
                    std::fill(rowsout.begin(), rowsout.end(), -7.f);
                    ops->gemvn(w.data(), x_ptrs, y_ptrs, nt, rows, cols);
                    CHECK(std::memcmp(single.data(), rowsout.data(), size_t(nt) * rows * sizeof(float)) == 0);
                    CHECK(std::all_of(rowsout.begin() + size_t(nt) * rows, rowsout.end(), [](float v) { return v == -7.f; }));
                }
                if (ops->gemv2) {
                    std::vector<float> pair(2 * size_t(rows));
                    float* pair_ptrs[2] = {pair.data(), pair.data() + rows};
                    ops->gemv2(w.data(), x_ptrs, pair_ptrs, rows, cols);
                    CHECK(std::memcmp(single.data(), pair.data(), pair.size() * sizeof(float)) == 0);
                }
            }
        }
    }
}

// One expert of a verification on the CPU, as decode_cpu<true> runs it (up in chunks of 256 rows, relu, Q8 hidden, down in
// chunks of 64, weight), for 1..8 tokens: every token's partial equals its one-token decode bit for bit.
void test_verify_expert_rows() {
    constexpr int L = 768, F = 4096, up_stride = L / 32, down_stride = F / 32, T = nc::kVerifyMax;
    std::mt19937 rng(137);
    std::vector<nc::block_mxfp4> up(size_t(F) * up_stride), down(size_t(L) * down_stride);
    fill_mxfp4(up, rng, 119, 5);
    fill_mxfp4(down, rng, 119, 5);
    std::vector<float> input(size_t(T) * L);
    for (auto& v : input) v = float(int(rng() % 2001) - 1000) / 1000;
    std::vector<nc::Q8Block32> x(size_t(T) * up_stride);
    nc::quantize_f32_to_q8_32(input.data(), x.data(), T * L);
    float weights[T];
    for (int t = 0; t < T; ++t) weights[t] = 0.05f + 0.11f * float(t);
    for (const auto* ops : available_mxfp4_ops()) {
        if (!ops->gemvn) continue;
        std::vector<float> reference(size_t(T) * L), h(F);
        std::vector<nc::Q8Block32> hq1(down_stride);
        for (int t = 0; t < T; ++t) {
            const nc::Q8Block32* xt = x.data() + size_t(T - 1 - t) * up_stride;
            for (int r = 0; r < F; r += 256) ops->gemv(up.data() + size_t(r) * up_stride, xt, h.data() + r, 256, L);
            for (int r = 0; r < F; ++r) h[r] = nc::relu_clamp_sqr(h[r], 16.f);
            nc::quantize_f32_to_q8_32(h.data(), hq1.data(), F);
            for (int r = 0; r < L; r += 64)
                ops->gemv(down.data() + size_t(r) * down_stride, hq1.data(), reference.data() + size_t(t) * L + r, 64, F);
            for (int d = 0; d < L; ++d) reference[size_t(t) * L + d] *= weights[t];
        }
        for (int count = 1; count <= T; ++count) {
            std::vector<float> actual(size_t(count) * L), tile(size_t(T) * 256);
            std::vector<nc::Q8Block32> hq(size_t(count) * down_stride);
            const nc::Q8Block32* xs[T]{};
            for (int t = 0; t < count; ++t) xs[t] = x.data() + size_t(T - 1 - t) * up_stride;
            for (int r = 0; r < F; r += 256) {
                float* out[T]{};
                for (int t = 0; t < count; ++t) out[t] = tile.data() + size_t(t) * 256;
                if (count >= 2) ops->gemvn(up.data() + size_t(r) * up_stride, xs, out, count, 256, L);
                else ops->gemv(up.data() + size_t(r) * up_stride, xs[0], out[0], 256, L);
                for (int t = 0; t < count; ++t) {
                    for (int i = 0; i < 256; ++i) out[t][i] = nc::relu_clamp_sqr(out[t][i], 16.f);
                    nc::quantize_f32_to_q8_32(out[t], hq.data() + size_t(t) * down_stride + r / 32, 256);
                }
            }
            for (int r = 0; r < L; r += 64) {
                const nc::Q8Block32* hs[T]{};
                float* out[T]{};
                for (int t = 0; t < count; ++t) hs[t] = hq.data() + size_t(t) * down_stride, out[t] = actual.data() + size_t(t) * L + r;
                if (count >= 2) ops->gemvn(down.data() + size_t(r) * down_stride, hs, out, count, 64, F);
                else ops->gemv(down.data() + size_t(r) * down_stride, hs[0], out[0], 64, F);
                for (int t = 0; t < count; ++t)
                    for (int i = 0; i < 64; ++i) out[t][i] *= weights[t];
            }
            const bool same = std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)) == 0;
            if (!same) std::fprintf(stderr, "verify expert rows %s count=%d differ\n", ops->name, count);
            CHECK(same);
        }
    }
}

// What each kind of forward may do, which rows take decode numerics, the verification capacity, and its VRAM.
void test_verify_policy() {
    using nc::ForwardKind;
    static_assert(nc::kVerifyRoutesMax == 80 && nc::kMqaMaxSplits == 32);
    constexpr auto decode = nc::forward_effects(ForwardKind::Decode, 1);
    static_assert(decode.observe_now && decode.budget_now && decode.moves_now && decode.timing && decode.graphs);
    static_assert(!decode.all_rows && !decode.snapshots && !decode.prefill_peer && !decode.pause_pinning);
    constexpr auto verify = nc::forward_effects(ForwardKind::Verify, 4);
    static_assert(verify.all_rows && verify.snapshots && verify.graphs);
    static_assert(!verify.observe_now && !verify.budget_now && !verify.moves_now && !verify.timing && !verify.pause_pinning);
    static_assert(verify.observe_on_commit && verify.budget_on_commit && verify.moves_on_commit && !verify.prefill_peer);
    constexpr auto prefill = nc::forward_effects(ForwardKind::Prefill, 512);
    static_assert(prefill.observe_now && prefill.moves_now && prefill.prefill_peer && prefill.pause_pinning);
    static_assert(!prefill.budget_now && !prefill.timing && !prefill.all_rows && !prefill.snapshots);
    static_assert(!nc::forward_effects(ForwardKind::Prefill, 2).pause_pinning);
    constexpr auto replay = nc::forward_effects(ForwardKind::Replay, 8);
    static_assert(!replay.observe_now && !replay.observe_on_commit && !replay.budget_now && !replay.budget_on_commit);
    static_assert(!replay.moves_now && !replay.moves_on_commit && !replay.timing && !replay.graphs && !replay.all_rows);
    static_assert(!replay.snapshots && !replay.pause_pinning && !replay.prefill_peer);

    for (int M = 0; M <= 10; ++M) {
        const bool in = M >= 1 && M <= nc::kVerifyMax;
        CHECK(nc::decode_rows(ForwardKind::Decode, M, false) == in);
        CHECK(nc::decode_rows(ForwardKind::Verify, M, false) == in);
        CHECK(nc::decode_rows(ForwardKind::Replay, M, false) == in);
        CHECK(nc::decode_rows(ForwardKind::Prefill, M, false) == (M >= 1 && M <= 2));
        CHECK(!nc::decode_rows(ForwardKind::Verify, M, true));
    }

    CHECK(nc::verify_capacity(0, true, false, 0, false, 1024, 8192) == 2);   // native MTP
    CHECK(nc::verify_capacity(0, false, false, 0, false, 1024, 8192) == 1);  // no drafting: nothing reserved
    CHECK(nc::verify_capacity(8, false, false, 0, false, 1024, 8192) == 8);
    CHECK(nc::verify_capacity(1, true, false, 0, false, 1024, 8192) == 2);   // MTP needs two rows
    CHECK(nc::verify_capacity(8, true, false, 0, true, 1024, 8192) == 1);    // exact verifies sequentially
    CHECK(nc::verify_capacity(8, false, false, 0, false, 4, 8192) == 4);
    CHECK(nc::verify_capacity(8, true, false, 0, false, 1, 8192) == 1);
    CHECK(nc::verify_capacity(6, false, false, 0, false, 1024, 3) == 3);
    CHECK(nc::verify_capacity(8, false, false, 0, false, 1024, 8192, true) == 1); // dual-GPU: no non-MTP snapshots
    CHECK(nc::verify_capacity(8, true, false, 0, false, 1024, 8192, true) == 2);  // dual-GPU: native MTP keeps 2
    // DFlash-2: the block decides the width unless MOFU_NEMO_VERIFY_MAX asks; MTP + DF2 likewise.
    CHECK(nc::verify_capacity(0, false, true, 8, false, 1024, 8192) == 8);
    CHECK(nc::verify_capacity(0, false, true, 16, false, 1024, 8192) == 8);
    CHECK(nc::verify_capacity(0, false, true, 4, false, 1024, 8192) == 4);
    CHECK(nc::verify_capacity(0, true, true, 8, false, 1024, 8192) == 8);
    CHECK(nc::verify_capacity(3, false, true, 8, false, 1024, 8192) == 3);
    CHECK(nc::verify_capacity(1, false, true, 8, false, 1024, 8192) == 2);  // at least one draft
    CHECK(nc::verify_capacity(0, false, true, 8, false, 4, 8192) == 4);     // batch
    CHECK(nc::verify_capacity(0, false, true, 8, false, 1024, 5) == 5);     // context
    CHECK(nc::verify_capacity(0, false, true, 8, true, 1024, 8192) == 1);   // exact: refused by the backend
    CHECK(nc::verify_capacity(0, false, true, 8, false, 1024, 8192, true) == 1);
    CHECK(nc::dflash_max_drafts(8, 8) == 7 && nc::dflash_max_drafts(16, 8) == 7 && nc::dflash_max_drafts(8, 4) == 3);
    CHECK(nc::dflash_max_drafts(2, 8) == 1 && nc::dflash_max_drafts(8, 1) == 0);
    CHECK(nc::external_verify_capacity(8, false, false) == 8);
    CHECK(nc::external_verify_capacity(2, false, true) == 1);           // dual-GPU: single-GPU bit-exact contract
    CHECK(nc::external_verify_capacity(8, true, false) == 1);
    CHECK(nc::replay_width(8, false, 1024, false) == 8);
    CHECK(nc::replay_width(1, false, 1024, false) == 2);
    CHECK(nc::replay_width(8, true, 1024, false) == 1);                 // exact replays sequentially
    CHECK(nc::replay_width(2, false, 1024, true) == 1);                 // dual-GPU replays sequentially
    CHECK(nc::verify_snapshot_slots(1) == 0 && nc::verify_snapshot_slots(2) == 1 && nc::verify_snapshot_slots(8) == 7);
    CHECK(nc::verify_head_rows(1, false, 1024) == 2 && nc::verify_head_rows(8, false, 1024) == 8);
    CHECK(nc::verify_head_rows(8, true, 1024) == 1 && nc::verify_head_rows(2, false, 1) == 1);

    // The defaults reserve what the backend always did: one extra head row, plus one snapshot with the MTP draft.
    constexpr size_t state = nc::recurrent_state_bytes(32, 16896, 24 * 64 * 128), vocab = 262144, argmax = 129;
    constexpr size_t mqa_row = 32 * 16 * 258 * sizeof(float);
    constexpr size_t head_row = vocab * sizeof(float) + argmax * (sizeof(float) + sizeof(int32_t)) + sizeof(int32_t);
    static_assert(state == 32u * (3 * 16896 + 196608) * sizeof(float));
    CHECK(nc::verify_reserve_bytes(1, false, 1024, state, vocab, argmax, mqa_row) == head_row);
    CHECK(nc::verify_reserve_bytes(2, false, 1024, state, vocab, argmax, mqa_row) == state + head_row);
    CHECK(nc::verify_reserve_bytes(4, false, 1024, state, vocab, argmax, mqa_row) == 3 * state + 3 * head_row);
    CHECK(nc::verify_reserve_bytes(8, false, 1024, state, vocab, argmax, mqa_row) == 7 * state + 7 * head_row + 4 * mqa_row);
    CHECK(nc::verify_reserve_bytes(8, true, 1024, state, vocab, argmax, mqa_row) == 0);
    CHECK(nc::verify_reserve_bytes(1, false, 1, state, vocab, argmax, mqa_row) == 0);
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

        // The native MTP draft costs VRAM the expert cache gives up: blk.40 (Q8 ~85 MiB), its KV layer and hidden rows. MTP alone
        // also widens verification to 2 rows, so it gives up at least that much; beside DFlash-2 (same verification width)
        // exactly that much, to the expert.
        const rdna4::Bytes per_expert = 3342336;
        const auto cache_of = [&](bool mtp, bool dflash) {
            rdna4::UserRequest r;
            r.context = 8192;
            if (mtp) r.draft_path = "nemochonk-mtp.gguf";
            if (dflash) r.nemo_dflash_path = "NemoChonk-Nano-95B-A7B-DFlash2";
            const auto plan = rdna4::make_plan(h, nullptr, w, r);
            CHECK(plan.runnable);
            return std::get<rdna4::NemoChonkPlan>(plan.backend).expert_cache_primary;
        };
        const unsigned batch = std::get<rdna4::NemoChonkPlan>(p.backend).max_batch;
        const rdna4::Bytes kv_layer = (rdna4::needs_nemochonk(w).kv_per_token / 8) * 8192;
        const rdna4::Bytes mtp_cost = nc::mtp_dense_bytes(false) + nc::mtp_session_bytes(kv_layer, batch, 3072);
        CHECK(nc::kMtpMatrixParams == 77463552);
        CHECK(nc::mtp_dense_bytes(false) > 80 * rdna4::MiB && nc::mtp_dense_bytes(false) < 90 * rdna4::MiB);
        CHECK(nc::mtp_dense_bytes(true) > 150 * rdna4::MiB && nc::mtp_dense_bytes(true) < 160 * rdna4::MiB);
        const rdna4::Bytes plain = cache_of(false, false), mtp = cache_of(true, false);
        CHECK(plain == np.expert_cache_primary);
        CHECK(plain - mtp >= mtp_cost / per_expert * per_expert);
        const rdna4::Bytes df2 = cache_of(false, true), both = cache_of(true, true);
        CHECK(df2 - both >= mtp_cost / per_expert * per_expert && df2 - both <= mtp_cost + per_expert);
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

void test_host_pages() {
    constexpr uintptr_t P = 4096;
    using R = nc::HostRange;
    // Ranges that touch or overlap are joined; only the whole pages inside them go.
    CHECK((nc::whole_pages({{8000, 3 * P + 10}, {100, 5000}, {5000, 9000}}, P) == std::vector<R>{{P, 3 * P}}));
    // A page shared with other data stays, and so does a range shorter than a page.
    CHECK(nc::whole_pages({{100, P + 50}}, P).empty());
    CHECK(nc::whole_pages({{10, 5}}, P).empty() && nc::whole_pages({{0, P}}, 0).empty());
    // A padding gap between two tensors does not join them: what lies between them is not known.
    CHECK((nc::whole_pages({{0, 2 * P}, {2 * P + 32, 5 * P}}, P) == std::vector<R>{{0, 2 * P}, {3 * P, 5 * P}}));
    // Records of experts in a tensor that is not page aligned: the pages of one never include bytes of its neighbours.
    constexpr uintptr_t base = 7 * 32, record = 1671168;
    for (uintptr_t e = 0; e < 4; ++e) {
        const auto pages = nc::whole_pages({{base + e * record, base + (e + 1) * record}}, P);
        const auto single = nc::whole_page_range(base + e * record, record, P);
        CHECK(pages.size() == 1 && pages[0] == single &&
              pages[0].begin >= base + e * record && pages[0].end <= base + (e + 1) * record &&
              pages[0].begin % P == 0 && pages[0].end % P == 0 && pages[0].end - pages[0].begin == record - P);
    }
    CHECK((nc::whole_page_range(100, P + 50, P) == R{}));
    CHECK((nc::whole_page_range(0, P, 0) == R{}));

    constexpr size_t G = size_t(1) << 30, rec = 3342336, gap = 4096;
    CHECK(nc::pin_records_fit(nc::HostMemory{192 * G, 100 * G, 300 * G}, 80, rec, gap) == 80);
    // 64 GiB keep 8 GiB in reserve. The actual size of the piece counts, not a full one.
    nc::HostMemory m{64 * G, 8 * G + gap + 10 * rec, 100 * G};
    CHECK(nc::pin_records_fit(m, 80, rec, gap) == 10 && nc::pin_records_fit(m, 7, rec, gap) == 7);
    CHECK(nc::pin_short_of_ram(m, 80, rec, gap) && !nc::pin_short_of_ram(m, 7, rec, gap));
    // Giving mapped pages back adds no commit.
    m.commit = m.physical;
    CHECK(!nc::pin_short_of_ram(m, 80, rec, gap) && nc::pin_records_fit(m, 80, rec, gap) == 10);
    m.physical = 100 * G;
    CHECK(nc::pin_records_fit(m, 80, rec, gap) == 10); // Commit is the limit now.
    CHECK(nc::pin_records_fit(nc::HostMemory{64 * G, 7 * G, 100 * G}, 80, rec, gap) == 0);
    CHECK(nc::pin_records_fit(nc::HostMemory{16 * G, 4 * G + gap + rec, 100 * G}, 80, rec, gap) == 1); // At least 4 GiB stay.
    CHECK(nc::pin_records_fit(nc::HostMemory{}, 80, rec, gap) == 0 && nc::pin_records_fit(m, 80, 0, gap) == 0);
}

namespace pool_test {
// 0: random, 1: every worker very late (the caller does all the work).
std::atomic<int> g_mode{0};

unsigned next_random(uint64_t& x) {
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    return unsigned(x >> 11);
}
void pause_for(uint64_t& x, unsigned percent_sleep, unsigned spin_us, unsigned sleep_us) {
    const unsigned r = next_random(x);
    if (r % 100 < percent_sleep) {
        std::this_thread::sleep_for(std::chrono::microseconds(1 + r % sleep_us));
    } else if (spin_us) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(r % spin_us);
        while (std::chrono::steady_clock::now() < until) {}
    }
}
void late_worker(uint32_t tid) {
    thread_local uint64_t x = 0x9E3779B97F4A7C15ull * (tid + 7);
    if (g_mode.load(std::memory_order_relaxed) == 1) std::this_thread::sleep_for(std::chrono::microseconds(300));
    else pause_for(x, 10, 30, 400);
}

// One round of the decode_cpu shape: up chunks, then down chunks of a job once all of its up chunks are done.
constexpr int kJobs = 5, kUp = 4, kDown = 3;
struct Round {
    std::atomic<bool> open{false};
    std::atomic<int> calls{0}, inside{0};
    std::atomic<int> next_up{0}, up_rem[kJobs], next_dn[kJobs];
    std::atomic<int> up_hits[kJobs * kUp], dn_hits[kJobs * kDown];
    int up_val[kJobs * kUp], dn_val[kJobs * kDown];
};
std::atomic<int> g_violations{0};

void work(Round& r, uint32_t tid) {
    thread_local uint64_t x = 0xD1B54A32D192ED03ull * (tid + 3);
    if (!r.open.load(std::memory_order_acquire)) { g_violations.fetch_add(1); return; }
    r.calls.fetch_add(1), r.inside.fetch_add(1);
    for (int c; (c = r.next_up.fetch_add(1)) < kJobs * kUp;) {
        pause_for(x, 3, 15, 200); // mid-work
        r.up_val[c] = 1000 * c + 1;
        r.up_hits[c].fetch_add(1);
        r.up_rem[c / kUp].fetch_sub(1, std::memory_order_release);
    }
    for (bool all = false; !all;) {
        all = true;
        for (int j = 0; j < kJobs; ++j) {
            if (r.up_rem[j].load(std::memory_order_acquire) > 0) { all = false; continue; }
            const int d = r.next_dn[j].fetch_add(1);
            if (d >= kDown) continue;
            all = false;
            pause_for(x, 3, 15, 200);
            int sum = 0;
            for (int u = 0; u < kUp; ++u) sum += r.up_val[j * kUp + u];
            r.dn_val[j * kDown + d] = sum + d;
            r.dn_hits[j * kDown + d].fetch_add(1);
        }
    }
    pause_for(x, 5, 20, 300); // before leaving
    if (!r.open.load(std::memory_order_acquire)) g_violations.fetch_add(1);
    r.inside.fetch_sub(1);
}
} // namespace pool_test

// run_dynamic() may return before late workers arrive. None of them may enter the round afterwards, and every chunk is done
// exactly once by the time it returns, also with run() rounds in between and with workers that never come in time.
void test_cpu_pool_dynamic() {
    using namespace pool_test;
    nc::CpuExpertPool pool(8, {}, 0, late_worker);
    std::vector<std::unique_ptr<Round>> rounds(16); // Reused, never freed while workers run: a late entry is seen, not a crash.
    for (auto& r : rounds) r = std::make_unique<Round>();
    int bad = 0, fixed_bad = 0, alone = 0;
    for (int n = 0; n < 4000; ++n) {
        g_mode.store(n >= 3700 ? 1 : 0);
        if (n % 9 == 4) {
            std::array<std::atomic<int>, 8> seen{};
            pool.run([&](uint32_t t) { seen[t].fetch_add(1); });
            for (const auto& s : seen) fixed_bad += s.load() != 1;
            continue;
        }
        Round& r = *rounds[size_t(n) % rounds.size()];
        r.calls = 0, r.inside = 0, r.next_up = 0;
        for (int j = 0; j < kJobs; ++j) r.up_rem[j] = kUp, r.next_dn[j] = 0;
        for (auto& h : r.up_hits) h = 0;
        for (auto& h : r.dn_hits) h = 0;
        r.open.store(true, std::memory_order_release);
        Round* p = &r;
        pool.run_dynamic([p](uint32_t t) { work(*p, t); });
        const bool drained = r.inside.load() == 0;
        r.open.store(false, std::memory_order_release);
        bool ok = drained;
        for (int c = 0; c < kJobs * kUp; ++c) ok &= r.up_hits[c].load() == 1 && r.up_val[c] == 1000 * c + 1;
        for (int j = 0; j < kJobs; ++j) {
            int sum = 0;
            for (int u = 0; u < kUp; ++u) sum += 1000 * (j * kUp + u) + 1;
            for (int d = 0; d < kDown; ++d) ok &= r.dn_hits[j * kDown + d].load() == 1 && r.dn_val[j * kDown + d] == sum + d;
        }
        bad += !ok;
        alone += n >= 3700 && r.calls.load() == 1;
    }
    // Give stragglers time to show up late.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    std::printf("cpu pool: run_dynamic bad=%d run bad=%d late entries=%d caller-only rounds=%d of 300\n", bad, fixed_bad,
                g_violations.load(), alone);
    CHECK(bad == 0 && fixed_bad == 0 && g_violations.load() == 0);
    CHECK(alone > 0); // Workers 300 us late: the caller finished alone and did not wait for them.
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

void test_move_budget() {
    using B = nc::MoveBudget;
    B b;
    const auto step = [](B& x, float h) { x.count(1000, int(h * 1000 + 0.5f)); return x.next(); };
    CHECK(b.state() == B::Recovery && b.next().moves == 16 && b.next().margin == 0.5f); // No decode yet: the level stays.
    // A calm h steps down one level at a time: 24 steps out of Recovery, 16 out of Adapt, 32 out of Stable.
    int steps = 0;
    for (; b.state() == B::Recovery; ++steps) step(b, 0.8f);
    CHECK(steps == 24 && b.state() == B::Adapt && b.next().moves == 8);
    for (steps = 0; b.state() == B::Adapt; ++steps) step(b, 0.8f);
    CHECK(steps == 16 && b.state() == B::Stable && b.next().moves == 4 && b.next().margin == 1.5f);
    for (steps = 0; b.state() == B::Stable; ++steps) step(b, 0.8f);
    CHECK(steps == 32 && b.state() == B::Quiet && b.next().moves == 2 && b.next().margin == 2.0f);
    for (int i = 0; i < 100; ++i) step(b, 0.8f);
    CHECK(b.state() == B::Quiet);
    // One step far below the slow average: Recovery at once, for at least 24 steps.
    CHECK(step(b, 0.45f).moves == 16 && b.state() == B::Recovery);
    for (int i = 0; i < 23; ++i) step(b, 0.8f);
    CHECK(b.state() == B::Recovery);
    // A fall of h that the fast average follows: by 0.14 it wants Adapt (at once, but not Recovery), by 0.25 Recovery.
    const auto quiet = [&] { B x; for (int i = 0; i < 300; ++i) step(x, 0.8f); return x; };
    B c = quiet();
    CHECK(c.state() == B::Quiet);
    for (int i = 0; i < 40 && c.state() == B::Quiet; ++i) step(c, 0.66f);
    CHECK(c.state() == B::Adapt);
    for (int i = 0; i < 40; ++i) step(c, 0.66f);
    CHECK(c.state() != B::Recovery);
    B d = quiet();
    for (int i = 0; i < 40 && d.state() != B::Recovery; ++i) step(d, 0.55f);
    CHECK(d.state() == B::Recovery);
    // A reset or a long prompt: Recovery, clearing stale pending routes and EWMA history.
    c.count(1000, 100);
    c.recover();
    CHECK(c.state() == B::Recovery && c.next().moves == 16);
    CHECK(step(c, 0.2f).moves == 16 && c.state() == B::Recovery); // Fresh EWMA initialized at 0.2, no stale high slow_.
    // A spike on the 24th step of Recovery must reset calm_ instead of stepping down to Adapt.
    B spike_rec;
    for (int i = 0; i < 23; ++i) step(spike_rec, 0.8f);
    CHECK(spike_rec.state() == B::Recovery);
    CHECK(step(spike_rec, 0.45f).moves == 16 && spike_rec.state() == B::Recovery);
    for (int i = 0; i < 23; ++i) step(spike_rec, 0.8f);
    CHECK(spike_rec.state() == B::Recovery);
    step(spike_rec, 0.8f);
    CHECK(spike_rec.state() == B::Adapt);
    // Every move of Stable finds an expert far ahead, two steps in a row: one level up, to Adapt and not further. Such steps
    // are not calm; once the demand is gone the level steps down again.
    B e = quiet();
    while (e.state() == B::Quiet) e.demand(2), step(e, 0.8f);
    CHECK(e.state() == B::Stable);
    e.demand(4), step(e, 0.8f);
    CHECK(e.state() == B::Stable);
    e.demand(4), step(e, 0.8f);
    CHECK(e.state() == B::Adapt);
    for (int i = 0; i < 100; ++i) e.demand(8), step(e, 0.8f);
    CHECK(e.state() == B::Adapt);
    for (int i = 0; i < 16; ++i) e.demand(3), step(e, 0.8f);
    CHECK(e.state() == B::Stable);
    e.demand(3), step(e, 0.8f);
    CHECK(e.state() == B::Stable); // 3 of 4 is not all of them.
    // The noise of h on one topic (about 0.07 a step) keeps the budget low.
    B f;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> noise(-0.12f, 0.12f);
    int low = 0;
    for (int i = 0; i < 600; ++i) {
        step(f, 0.8f + noise(rng));
        low += i >= 200 && f.state() >= B::Stable;
    }
    CHECK(low >= 360);

    // GPU 1 keeps its two moves first; GPU 0 gets the budget's share of the rest.
    CHECK((nc::move_room(40, true, false, 16, 2) == std::array{16, 0}));
    CHECK((nc::move_room(40, true, true, 4, 2) == std::array{4, 2}));
    CHECK((nc::move_room(3, true, true, 16, 2) == std::array{1, 2}));
    CHECK((nc::move_room(1, true, true, 16, 2) == std::array{0, 1}));
    CHECK((nc::move_room(0, true, true, 16, 2) == std::array{0, 0}));
    CHECK((nc::move_room(40, false, true, 16, 2) == std::array{0, 2}));

    // GPU 0's stricter margin is not applied to GPU 1: 4 (5 uses) leads 1 on GPU 0 (3.5) by less than 2.0, but 3 on GPU 1 (0.2)
    // by more than 0.5.
    const std::array<int, 6> at{0, 0, 1, 1, -1, -1};
    const std::array<float, 6> used{9, 3.5f, 9, 0.2f, 5, 0.3f};
    std::vector<nc::ExpertMove> moves;
    nc::pick_moves(used, [&](int id) { return at[id]; }, {2, 2}, {2.0f, 0.5f}, moves);
    CHECK(moves.size() == 1 && moves[0].in == 4 && moves[0].out == 3 && moves[0].gpu == 1);
    nc::pick_moves(used, [&](int id) { return at[id]; }, {2, 0}, {2.0f, 0.5f}, moves);
    CHECK(moves.empty());
    nc::pick_moves(used, [&](int id) { return at[id]; }, {2, 0}, {1.0f, 0.5f}, moves);
    CHECK(moves.size() == 1 && moves[0].in == 4 && moves[0].out == 1 && moves[0].gpu == 0);
}

// The scan taken during the LM head, then the pick after copies landed, promotions and refills changed some experts, gives the
// moves that pick_moves() finds on the new state.
void test_move_scan() {
    std::mt19937 rng(11);
    int same = 0, fallback = 0, differ = 0;
    nc::MoveScan scan;
    scan.reserve(400);
    std::vector<nc::ExpertMove> a, b;
    for (int iter = 0; iter < 20000; ++iter) {
        const int n = 40 + int(rng() % 360);
        std::vector<float> score(static_cast<size_t>(n));
        std::vector<int> at(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            score[size_t(i)] = rng() % 4 == 0 ? float(rng() % 6) : float(rng() % 1000) / 100.0f; // ties too
            const unsigned r = rng() % 10;
            at[size_t(i)] = r < 4 ? 0 : r < 5 ? (iter % 3 ? 1 : 0) : r < 9 ? -1 : -2;
        }
        const bool two = iter % 3 != 0;
        const std::array<int, 2> cap{int(1 + rng() % 16), two ? 2 : 0};
        const std::array<float, 2> margin{nc::MoveBudget::kLevels[rng() % 4].margin, 0.5f};
        const int slack = int(rng() % 9);
        const auto where = [&](int id) { return at[size_t(id)]; };
        scan.scan(score, where, cap, margin, slack);
        // What move_experts() does before it picks: copies land, promotions and refills.
        std::vector<int> touched;
        for (int k = int(rng() % 12); k-- > 0;) {
            const int id = int(rng() % unsigned(n));
            const unsigned r = rng() % 3;
            at[size_t(id)] = r == 0 ? (two ? int(rng() % 2) : 0) : r == 1 ? -1 : -2;
            touched.push_back(id);
        }
        const std::array<int, 2> room{int(rng() % unsigned(cap[0] + 1)), two ? int(rng() % 3) : 0};
        nc::pick_moves(score, where, room, margin, a);
        if (!scan.pick(score, where, touched, room, b)) {
            ++fallback;
            continue;
        }
        bool eq = a.size() == b.size();
        for (size_t i = 0; eq && i < a.size(); ++i) eq = a[i].in == b[i].in && a[i].out == b[i].out && a[i].gpu == b[i].gpu;
        (eq ? same : differ) += 1;
    }
    std::printf("move scan: %d same, %d fallbacks, %d different\n", same, fallback, differ);
    CHECK(differ == 0 && same > 15000);
    // A pick without a scan, or a second one, falls back.
    CHECK(!scan.pick(std::vector<float>(4), [](int) { return -1; }, {}, {1, 0}, b));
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

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// MOFU_NEMO_MOE_TRANSFER against --reproducible, the file's formats and the placement (transfer_tune.hpp): an explicit schedule
// wins over measurements and the cache where it can run, an 8-bit one under --reproducible is an error, and one that the
// setup refuses leaves the default.
void test_transfer_overrides() {
    using rdna4::AutotuneConfig;
    using rdna4::AutotuneMode;
    using rdna4::AutotuneSession;
    const rdna4::KernelShapeKey key{"nemochonk-frozen", rdna4::OpKind::MoeTransfer, "MXFP4", 256, 9000, 0, "f32", "f32"};
    unsigned calls = 0;
    const rdna4::MeasureFn never = [&](const rdna4::KernelCandidate&, unsigned, unsigned) {
        ++calls;
        return std::vector<double>{1.0};
    };
    const auto pick = [&](const nc::TransferSetup& setup, bool reproducible, AutotuneMode mode = AutotuneMode::Fast) {
        AutotuneConfig config; // No directory: no cache file.
        config.mode = mode;
        config.reproducible = reproducible;
        AutotuneSession tune(config);
        const auto id = nc::transfer_override(std::getenv("MOFU_NEMO_MOE_TRANSFER"));
        nc::reject_low_bit_transfer(id, reproducible);
        auto with = setup;
        with.reproducible = reproducible;
        with.overridden = !id.empty();
        return tune.select(key, nc::transfer_candidates(with), never, id);
    };
    nc::TransferSetup mxfp4, block;
    block.block_experts = true;

    set_env("MOFU_NEMO_MOE_TRANSFER", "stage_half");
    CHECK(pick(mxfp4, false).selected_id == "stage_half");
    CHECK(pick(block, true).selected_id == "stage_half");                  // Bit-exact for block formats.
    CHECK(pick(block, false, AutotuneMode::Off).selected_id == "stage_half"); // Also with --autotune off.
    auto moving = mxfp4;
    moving.dynamic = true;
    CHECK(pick(moving, false).selected_id == "stage_half"); // An explicit choice may run with the mover.
    const auto kept = pick(mxfp4, true);                    // MXFP4 under --reproducible keeps its schedule.
    CHECK(!kept.ok() && kept.rationale.find("--reproducible keeps the default MXFP4 schedule") != std::string::npos);

    set_env("MOFU_NEMO_MOE_TRANSFER", "gpu_stream_all");
    const auto gpu_only = pick(block, false);
    CHECK(!gpu_only.ok() && gpu_only.rationale.find("GPU only") != std::string::npos);
    auto split = mxfp4;
    split.split_env = true; // MOFU_NEMO_PREFILL_GPU_SHARE wins over the schedule.
    CHECK(!pick(split, false).ok());
    CHECK(pick(mxfp4, true).ok() == false && pick(mxfp4, false).selected_id == "gpu_stream_all");

    set_env("MOFU_NEMO_MOE_TRANSFER", "cpu_split_wide");
    CHECK(pick(mxfp4, false).selected_id == "cpu_split_wide");
    bool refused = false;
    try {
        (void)pick(mxfp4, true);
    } catch (const std::invalid_argument& e) {
        refused = std::string_view(e.what()).find("--reproducible conflicts with explicit LowBit8 override 'cpu_split_wide'") != std::string_view::npos;
    }
    CHECK(refused);

    set_env("MOFU_NEMO_MOE_TRANSFER", "no_such_schedule");
    bool unknown = false;
    try {
        (void)pick(mxfp4, false);
    } catch (const std::invalid_argument&) {
        unknown = true;
    }
    CHECK(unknown);

    // Unset: --reproducible alone, with --autotune off, measures nothing and keeps the default; IQ2 never times a CPU split.
    set_env("MOFU_NEMO_MOE_TRANSFER", nullptr);
    CHECK(pick(mxfp4, true, AutotuneMode::Off).selected_id == "stage_full" && pick(block, true, AutotuneMode::Off).selected_id == "stage_full");
    CHECK(calls == 0);
    const auto list = nc::transfer_candidates(block);
    CHECK(std::none_of(list.begin(), list.end(), [](const auto& c) {
        return c.eligible && (c.id == std::string_view("gpu_stream_all") || c.id == std::string_view("cpu_split_wide"));
    }));
}

// MOFU_NEMO_PREFILL_GPU_SHARE / _GPU_MIN name the split in the cache key: a choice timed with one split is never reused for another.
void test_transfer_split_key() {
    using nc::split_key;
    using nc::split_override;
    CHECK(split_override(nullptr, nullptr) == nc::SplitOverride{});
    CHECK(split_key(split_override(nullptr, nullptr)).empty()); // The default load keeps the key it had.
    CHECK(split_key(split_override("", "")).empty());
    CHECK(split_key(split_override("0", "1.5")).empty());       // As a session reads them: values it ignores change nothing.
    CHECK(split_key(split_override("x", "0.5x")).empty());
    const auto zero = split_key(split_override(nullptr, "0"));
    const auto usual = split_key(split_override(nullptr, "0.78"));
    CHECK(zero == "-share0" && usual == "-share0.78" && zero != usual);
    CHECK(split_key(split_override("3", nullptr)) == "-min3");
    CHECK(split_key(split_override("3", "0.5")) == "-min3-share0.5");
    CHECK(split_override("3", "0.5").min_bucket == 3 && split_override("3", "0.5").share == 0.5);

    // The same shape with and without the split: the cache keeps them apart.
    using namespace rdna4;
    const auto key = [](const std::string& split) {
        return KernelShapeKey{"nemochonk-frozen" + split, OpKind::MoeTransfer, "MXFP4", 256, 2914, 0, "f32", "f32"};
    };
    AutotuneCache cache;
    cache.put({key(""), "stage_half", 10.0, 12.0});
    CHECK(cache.find(key("")) != nullptr);
    CHECK(cache.find(key(zero)) == nullptr);
    TuneContext ctx = TuneContext::for_mode(AutotuneMode::Fast);
    int calls = 0;
    const MeasureFn timed = [&](const KernelCandidate& c, unsigned, unsigned n) {
        ++calls;
        return std::vector<double>(n, c.id == "stage_full" ? 100.0 : 101.0);
    };
    nc::TransferSetup setup;
    setup.block_experts = true;
    setup.split_env = true;
    const auto candidates = nc::transfer_candidates(setup);
    const auto hit = select_kernel(key(""), candidates, ctx, timed, &cache);
    CHECK(hit.from_cache && hit.selected_id == "stage_half" && calls == 0);
    const auto measured = select_kernel(key(zero), candidates, ctx, timed, &cache);
    CHECK(!measured.from_cache && calls > 0 && measured.selected_id == "stage_full");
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
    using nc::ForwardKind;
    static_assert(NemoProfiler::classify(ForwardKind::Decode, 1) == NemoProfiler::Decode);
    static_assert(NemoProfiler::classify(ForwardKind::Verify, 2) == NemoProfiler::Verify);
    static_assert(NemoProfiler::classify(ForwardKind::Verify, 2) == NemoProfiler::verify(2));
    static_assert(NemoProfiler::classify(ForwardKind::Verify, 8) == NemoProfiler::verify(8));
    static_assert(NemoProfiler::verify(8) == NemoProfiler::kClasses - 1);
    static_assert(NemoProfiler::classify(ForwardKind::Prefill, 1) == NemoProfiler::Prefill);
    static_assert(NemoProfiler::classify(ForwardKind::Prefill, 2) == NemoProfiler::Prefill);
    static_assert(NemoProfiler::classify(ForwardKind::Prefill, 3) == NemoProfiler::Prefill);
    static_assert(NemoProfiler::classify(ForwardKind::Replay, 2) == NemoProfiler::Replay);
    CHECK(std::string_view(NemoProfiler::name(NemoProfiler::verify(5))) == "verify5");
    CHECK(std::string_view(NemoProfiler::name(NemoProfiler::Replay)) == "replay");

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

// ---- DFlash-2 drafter: policies, loader and CPU references (dflash_policy.hpp, dflash_safetensors.hpp) ----

namespace df2t {
namespace fs = std::filesystem;
using namespace nc::df2;

const char* kGoodConfig = R"({
  "architectures": ["DFlash2DraftModel"],
  "attention_bias": false,
  "bos_token_id": 1,
  "dflash_config": {
    "block_size": 16, "conv_group_size": 16, "conv_kernel_size": 4, "mask_token_id": 999,
    "selector_rank": 256, "selector_top_k": 32, "tap_mode": "block_readout",
    "target_layer_ids": [0, 10, 19, 29, 39]
  },
  "draft_vocab_size": 262144, "dtype": "bfloat16", "head_dim": 128, "hidden_act": "silu",
  "hidden_size": 3072, "intermediate_size": 12288, "is_causal": false,
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
  "max_position_embeddings": 1048576, "model_type": "qwen3", "no_rope_layers": [4],
  "num_attention_heads": 24, "num_hidden_layers": 5, "num_key_value_heads": 8, "num_target_layers": 40,
  "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
  "rope_theta": 10000.0, "sliding_window": 4096, "vocab_size": 262144
})";

std::string replaced(std::string text, const std::string& from, const std::string& to) {
    const auto at = text.find(from);
    CHECK(at != std::string::npos);
    if (at != std::string::npos) text.replace(at, from.size(), to);
    return text;
}
// The config fails and the message names `field`.
void rejects(const std::string& text, const std::string& field) {
    bool threw = false;
    try {
        (void)DflashConfig::parse(text);
    } catch (const std::invalid_argument& e) {
        threw = std::string(e.what()).find(field) != std::string::npos;
        if (!threw) std::fprintf(stderr, "  config error without '%s': %s\n", field.c_str(), e.what());
    }
    CHECK(threw);
}

void test_config() {
    const auto c = DflashConfig::parse(kGoodConfig);
    CHECK(c.block_size == 16 && c.mask_token_id == 999 && c.hidden_size == 3072 && c.num_key_value_heads == 8);
    CHECK(c.target_layer_ids == std::vector<int>({0, 10, 19, 29, 39}) && c.no_rope_layers == std::vector<int>{4});
    CHECK(std::fabs(c.rms_norm_eps - 1e-6) < 1e-12 && c.rope_theta == 10000.0 && !c.is_causal);
    const std::string g = kGoodConfig;
    rejects(replaced(g, "\"DFlash2DraftModel\"", "\"Qwen3ForCausalLM\""), "architectures");
    rejects(replaced(g, "\"num_hidden_layers\": 5", "\"num_hidden_layers\": 6"), "num_hidden_layers");
    rejects(replaced(g, "\"hidden_size\": 3072", "\"hidden_size\": 4096"), "hidden_size");
    rejects(replaced(g, "\"intermediate_size\": 12288", "\"intermediate_size\": 8192"), "intermediate_size");
    rejects(replaced(g, "\"num_target_layers\": 40", "\"num_target_layers\": 48"), "num_target_layers");
    rejects(replaced(g, "\"vocab_size\": 262144", "\"vocab_size\": 151936"), "vocab_size");
    rejects(replaced(g, "\"draft_vocab_size\": 262144", "\"draft_vocab_size\": 32000"), "draft_vocab_size");
    rejects(replaced(g, "\"head_dim\": 128", "\"head_dim\": 64"), "head_dim");
    rejects(replaced(g, "\"num_attention_heads\": 24", "\"num_attention_heads\": 32"), "num_attention_heads");
    rejects(replaced(g, "\"num_key_value_heads\": 8", "\"num_key_value_heads\": 6"), "num_key_value_heads");
    rejects(replaced(g, "\"is_causal\": false", "\"is_causal\": true"), "is_causal");
    rejects(replaced(g, "\"sliding_window\": 4096", "\"sliding_window\": 2048"), "sliding_window");
    rejects(replaced(g, "\"no_rope_layers\": [4]", "\"no_rope_layers\": []"), "no_rope_layers");
    rejects(replaced(g, "\"no_rope_layers\": [4]", "\"no_rope_layers\": [0]"), "no_rope_layers");
    rejects(replaced(g, "\"full_attention\"]", "\"sliding_attention\"]"), "layer_types");
    rejects(replaced(g, "\"block_readout\"", "\"mean\""), "tap_mode");
    rejects(replaced(g, "[0, 10, 19, 29, 39]", "[1, 10, 19, 29, 39]"), "target_layer_ids");
    rejects(replaced(g, "\"conv_kernel_size\": 4", "\"conv_kernel_size\": 2"), "conv_kernel_size");
    rejects(replaced(g, "\"conv_group_size\": 16", "\"conv_group_size\": 8"), "conv_group_size");
    rejects(replaced(g, "\"selector_rank\": 256", "\"selector_rank\": 128"), "selector_rank");
    rejects(replaced(g, "\"selector_top_k\": 32", "\"selector_top_k\": 16"), "selector_top_k");
    rejects(replaced(g, "\"block_size\": 16", "\"block_size\": 4"), "block_size");
    rejects(replaced(g, "\"mask_token_id\": 999", "\"mask_token_id\": 262144"), "mask_token_id");
    rejects(replaced(g, "\"mask_token_id\": 999", "\"mask_token_id\": -1"), "mask_token_id");
    rejects(replaced(g, "\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": 0"), "rms_norm_eps");
    rejects(replaced(g, "\"rope_theta\": 10000.0, \"sliding", "\"rope_theta\": -1, \"sliding"), "rope_theta");
    rejects(replaced(g, "\"num_hidden_layers\": 5,", ""), "num_hidden_layers");
    rejects(replaced(g, "\"hidden_size\": 3072", "\"hidden_size\": \"3072\""), "hidden_size");
    rejects(replaced(g, "\"num_hidden_layers\": 5", "\"num_hidden_layers\": 5.5"), "num_hidden_layers");
    rejects("[1, 2]", "top level");
    rejects("{not json", "not JSON");
    // rope_theta only inside rope_parameters is fine.
    const auto nested = DflashConfig::parse(replaced(g, "\"rope_theta\": 10000.0, \"sliding", "\"sliding"));
    CHECK(nested.rope_theta == 10000.0);
    // ... or only at the top level.
    CHECK(DflashConfig::parse(replaced(g, "\"rope_parameters\": {\"rope_theta\": 10000.0, \"rope_type\": \"default\"},", ""))
              .rope_theta == 10000.0);
    // The drafter was trained at theta 1e4: another theta, two different thetas, or a scaled RoPE are refused.
    const std::string top = "\"rope_theta\": 10000.0, \"sliding", nest = "{\"rope_theta\": 10000.0, \"rope_type\"";
    rejects(replaced(g, top, "\"rope_theta\": 500000.0, \"sliding"), "rope_theta");                 // differs from the nested one
    rejects(replaced(g, nest, "{\"rope_theta\": 1000000.0, \"rope_type\""), "rope_theta");
    rejects(replaced(replaced(g, top, "\"rope_theta\": 500000.0, \"sliding"), nest, "{\"rope_theta\": 500000.0, \"rope_type\""),
            "rope_theta");                                                                             // consistent, but not 1e4
    rejects(replaced(replaced(g, top, "\"sliding"), nest, "{\"rope_theta\": 500000.0, \"rope_type\""), "rope_theta");
    rejects(replaced(g, "\"rope_type\": \"default\"", "\"rope_type\": \"yarn\""), "rope_parameters.rope_type");
    rejects(replaced(g, "\"rope_type\": \"default\"", "\"rope_type\": 1"), "rope_parameters.rope_type");
    rejects(replaced(g, "\"rope_parameters\": {\"rope_theta\": 10000.0, \"rope_type\": \"default\"}", "\"rope_parameters\": 3"),
            "rope_parameters");
    rejects(replaced(g, top, "\"rope_scaling\": {\"type\": \"linear\", \"factor\": 4.0}, " + top), "rope_scaling");
    rejects(replaced(replaced(g, top, "\"sliding"), "\"rope_parameters\": {\"rope_theta\": 10000.0, \"rope_type\": \"default\"},", ""),
            "rope_theta");                                                                             // no theta anywhere
    CHECK(DflashConfig::parse(replaced(g, top, "\"rope_scaling\": null, " + top)).rope_theta == 10000.0);
    const fs::path real = "D:/llm-models/dflash2/NemoChonk-Nano-95B-A7B-DFlash2/config.json";
    std::error_code ec;
    if (fs::is_regular_file(real, ec)) CHECK(DflashConfig::load(real).block_size >= 8);
}

// A minimal GGUF v3 header: general.alignment first (skipped), then general.architecture.
void write_gguf(const fs::path& file, const std::string& arch) {
    std::ofstream o(file, std::ios::binary);
    const auto u32 = [&](std::uint32_t v) { o.write(reinterpret_cast<const char*>(&v), 4); };
    const auto u64 = [&](std::uint64_t v) { o.write(reinterpret_cast<const char*>(&v), 8); };
    const auto str = [&](const std::string& s) { u64(s.size()); o.write(s.data(), std::streamsize(s.size())); };
    o.write("GGUF", 4);
    u32(3);
    u64(0);
    u64(3);
    str("general.alignment");
    u32(4);
    u32(32);
    str("tokenizer.ggml.tokens"); // an array of strings before the key
    u32(9);
    u32(8);
    u64(2);
    str("a");
    str("bc");
    str("general.architecture");
    u32(8);
    str(arch);
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

void test_classify() {
    const fs::path root = fs::temp_directory_path() / ("mofu_df2_classify_" + std::to_string(std::random_device{}()));
    fs::create_directories(root / "df2");
    { std::ofstream(root / "df2" / "config.json") << kGoodConfig; }
    { std::ofstream(root / "df2" / "model.safetensors") << "x"; }
    fs::create_directories(root / "half");
    { std::ofstream(root / "half" / "config.json") << kGoodConfig; }
    write_gguf(root / "mtp.gguf", "nemochonk");
    write_gguf(root / "mtp2.gguf", "nemochonk");
    write_gguf(root / "other.gguf", "llama");
    write_gguf(root / "df.gguf", "dflash");
    { std::ofstream(root / "random.bin") << "not a model"; }

    const auto dir = classify_nemo_draft(root / "df2");
    CHECK(dir.kind == NemoDraftKind::Dflash2 && dir.config == root / "df2" / "config.json" &&
          dir.weights == root / "df2" / "model.safetensors");
    CHECK(classify_nemo_draft(root / "df2" / "config.json").kind == NemoDraftKind::Dflash2);
    CHECK(classify_nemo_draft(root / "df2" / "model.safetensors").weights == root / "df2" / "model.safetensors");
    const auto mtp = classify_nemo_draft(root / "mtp.gguf");
    CHECK(mtp.kind == NemoDraftKind::Mtp && mtp.weights == root / "mtp.gguf");
    CHECK(gguf_architecture(root / "mtp.gguf") == std::optional<std::string>("nemochonk"));
    CHECK(!gguf_architecture(root / "random.bin"));
    CHECK(throws([&] { (void)classify_nemo_draft(root / "half"); }));          // no weights
    CHECK(throws([&] { (void)classify_nemo_draft(root / "half" / "config.json"); }));
    CHECK(throws([&] { (void)classify_nemo_draft(root / "other.gguf"); }));
    CHECK(throws([&] { (void)classify_nemo_draft(root / "df.gguf"); }));
    CHECK(throws([&] { (void)classify_nemo_draft(root / "random.bin"); }));
    CHECK(throws([&] { (void)classify_nemo_draft(root / "missing"); }));

    NemoDraftSpec spec;
    spec.add(root / "mtp.gguf");
    spec.add(root / "df2");
    CHECK(spec.mtp && spec.dflash && !spec.empty());
    CHECK(throws([&] { spec.add(root / "mtp2.gguf"); }));
    CHECK(throws([&] { spec.add(root / "df2" / "config.json"); }));
    NemoDraftSpec only;
    only.add(root / "df2");
    CHECK(!only.mtp && only.dflash);
    // A damaged GGUF header is an error, not "no GGUF".
    {
        std::ofstream o(root / "cut.gguf", std::ios::binary);
        o.write("GGUF\x03\x00\x00\x00", 8);
    }
    CHECK(throws([&] { (void)gguf_architecture(root / "cut.gguf"); }));
    std::error_code ec;
    fs::remove_all(root, ec);
}

void test_options() {
    std::map<std::string, std::string> env;
    const auto get = [&](const char* key) -> const char* {
        const auto it = env.find(key);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    auto o = DflashOptions::parse(get);
    CHECK(o.quant == DraftQuant::Q4_0 && o.head == DraftHead::Shared && o.block == 8 && o.full_ctx == 0);
    CHECK(o.selector && o.graph && o.pacer && o.conf == 0.0f);
    CHECK(o.full_cap(8192) == 8192 && o.full_cap(8190) == 8192 && o.full_cap(1) == 16);
    env = {{"MOFU_NEMO_DF2_QUANT", "q8_0"}, {"MOFU_NEMO_DF2_HEAD", "q4_0"}, {"MOFU_NEMO_DF2_BLOCK", "16"},
           {"MOFU_NEMO_DF2_FULL_CTX", "1000"}, {"MOFU_NEMO_DF2_SELECTOR", "0"}, {"MOFU_NEMO_DF2_GRAPH", "0"},
           {"MOFU_NEMO_DF2_PACER", "0"}, {"MOFU_NEMO_DF2_CONF", "0.3"}};
    o = DflashOptions::parse(get);
    CHECK(o.quant == DraftQuant::Q8_0 && o.head == DraftHead::Q4_0 && o.block == 16 && o.full_ctx == 1000);
    CHECK(!o.selector && !o.graph && !o.pacer && std::fabs(o.conf - 0.3f) < 1e-6f);
    CHECK(o.full_cap(8192) == 1008 && o.full_cap(512) == 512); // a ring below the context, never above it
    for (const auto& [key, value] : std::vector<std::pair<std::string, std::string>>{
             {"MOFU_NEMO_DF2_QUANT", "q4_k"}, {"MOFU_NEMO_DF2_HEAD", "q8_0"}, {"MOFU_NEMO_DF2_BLOCK", "1"},
             {"MOFU_NEMO_DF2_BLOCK", "17"}, {"MOFU_NEMO_DF2_BLOCK", "8x"}, {"MOFU_NEMO_DF2_FULL_CTX", "8"},
             {"MOFU_NEMO_DF2_SELECTOR", "2"}, {"MOFU_NEMO_DF2_GRAPH", "yes"}, {"MOFU_NEMO_DF2_PACER", "-1"},
             {"MOFU_NEMO_DF2_CONF", "1.5"}, {"MOFU_NEMO_DF2_CONF", "-0.1"}, {"MOFU_NEMO_DF2_CONF", "abc"}}) {
        env = {{key, value}};
        bool named = false;
        try {
            (void)DflashOptions::parse(get);
        } catch (const std::invalid_argument& e) {
            named = std::string(e.what()).find(key) != std::string::npos;
        }
        CHECK(named);
    }
}

void test_vram() {
    const auto L = dflash_layout(DraftQuant::Q4_0, DraftHead::Shared, 8, 8192, 1024, kVocab);
    CHECK(L.total == dflash_vram_bytes(DraftQuant::Q4_0, DraftHead::Shared, 8, 8192, 1024));
    CHECK(L.groups_per_kv == 2 && L.attn_parts_swa == 17 && L.attn_parts_full == 33);
    CHECK(attn_groups_per_kv(16) == 3 && attn_groups_per_kv(2) == 1 && attn_groups_per_kv(6) == 2);
    // Every region is aligned and inside the arena, in order.
    const std::size_t regions[] = {L.fc, L.selector, L.hidden_norm, L.norm, L.freqs, L.mask_row, L.swa_k, L.swa_v, L.full_k, L.full_v,
                                   L.attn_scratch, L.x, L.n, L.dyn, L.y, L.q16, L.act, L.mid, L.logits, L.choice, L.gate, L.step,
                                   L.flush_act, L.flush_c, L.flush_cq, L.flush_kv, L.taps};
    for (std::size_t i = 0; i < std::size(regions); ++i) {
        CHECK(regions[i] % kAlign == 0 && regions[i] < L.total);
        if (i) CHECK(regions[i] > regions[i - 1]);
    }
    // Q4_0 matrices: 786.4 M drafter parameters at 18 / 32 B, plus the Q8_0 selector and F32 vectors.
    constexpr std::size_t params = std::size_t(kHidden) * kTapWidth +
                                   kLayers * (std::size_t(kQkvRows) * kHidden + std::size_t(kHidden) * kQRows + 2 * std::size_t(kFF) * kHidden +
                                              std::size_t(kHidden) * kFF + 2 * std::size_t(kMix) * kHidden);
    static_assert(params + std::size_t(kSelRank) * kHidden == 787218432); // the design's matrix parameter count
    CHECK(L.weight_bytes >= params / 32 * 18 + 256 * 3072 / 32 * 34);
    CHECK(L.weight_bytes < params / 32 * 18 + 256 * 3072 / 32 * 34 + 2 * 1024 * 1024);
    // FP16 KV: 4 SWA layers x 8 heads x 4112 cells x 128 x 2 B, twice; layer 4: (cap + 16) cells.
    CHECK(L.swa_v - L.swa_k == align_up(std::size_t(4) * 8 * 4112 * 128 * 2));
    CHECK(L.full_v - L.full_k == align_up(std::size_t(8) * (8192 + 16) * 128 * 2));
    // Tap staging FP16 [batch][5][3072]: 30 MiB at 1024.
    CHECK(dflash_vram_bytes(DraftQuant::Q4_0, DraftHead::Shared, 8, 8192, 1024) -
              dflash_vram_bytes(DraftQuant::Q4_0, DraftHead::Shared, 8, 8192, 512) == 512 * std::size_t(kTapWidth) * 2);
    // The Q4_0 head copy: 262144 x 3072 at 18 / 32 B = 432 MiB.
    CHECK(dflash_vram_bytes(DraftQuant::Q4_0, DraftHead::Q4_0, 8, 8192, 1024) - L.total == 452984832);
    CHECK(dflash_vram_bytes(DraftQuant::Q8_0, DraftHead::Shared, 8, 8192, 1024) > L.total + 390 * 1000 * 1000);
    // Longer layer-4 context, wider block: more.
    CHECK(dflash_vram_bytes(DraftQuant::Q4_0, DraftHead::Shared, 8, 32768, 1024) > L.total + 2 * std::size_t(8) * 24576 * 128 * 2);
    CHECK(dflash_vram_bytes(DraftQuant::Q4_0, DraftHead::Shared, 16, 8192, 1024) > L.total);
    CHECK(throws([] { (void)dflash_layout(DraftQuant::Q4_0, DraftHead::Shared, 1, 8192, 1024, kVocab); }));
    CHECK(throws([] { (void)dflash_layout(DraftQuant::Q4_0, DraftHead::Shared, 8, 8190, 1024, kVocab); }));
    // Total at ctx 8K, batch 1024 near the design's ~0.6 GB for Q4_0 + shared head.
    CHECK(L.total > 520u * 1000 * 1000 && L.total < 640u * 1000 * 1000);
    // Selector scratch of a row: 1024 run maxima, 32 tokens, 32 logits and the not-finite flag.
    CHECK(choice_stride(kVocab) == 1024 + 2 * 32 + 1);
    CHECK(L.gate - L.choice == align_up(7 * choice_stride(kVocab) * sizeof(float)));
}

// A context flush of `rows` rows at `pos` into a ring of `cap` cells, in launches of flush_rows(cap) rows as df2_flush() issues
// them: no launch writes a cell twice (the kernel's waves would race), and the ring ends as with one store per row in order.
void test_flush_rows() {
    CHECK(flush_rows(16) == 16 && flush_rows(32) == 32 && flush_rows(48) == 48 && flush_rows(64) == 64);
    CHECK(flush_rows(4096) == kFlushRows && flush_rows(8192) == kFlushRows && flush_rows(0) == 1);
    for (const std::uint32_t cap : {16u, 32u, 48u, 64u, 4096u}) {
        const int each = flush_rows(cap);
        CHECK(each <= int(cap) && each <= kFlushRows);
        for (const int rows : {1, 16, 17, 33, 49, 64, 65, 127, 300})
            for (const int pos : {0, 5, 15, 16, 4095}) {
                std::vector<int> sequential(cap, -1), launched(cap, -1);
                for (int m = 0; m < rows; ++m) sequential[std::size_t((pos + m) % int(cap))] = pos + m;
                bool race = false;
                for (int done = 0; done < rows; done += each) {
                    const int n = std::min(each, rows - done);
                    std::vector<char> hit(cap, 0);
                    for (int m = 0; m < n; ++m) {
                        const auto cell = std::size_t((pos + done + m) % int(cap));
                        race = race || hit[cell];
                        hit[cell] = 1;
                        launched[cell] = pos + done + m;
                    }
                }
                CHECK(!race);
                CHECK(launched == sequential);
            }
    }
    // A single launch of 64 rows into 16 cells would write every cell four times.
    std::vector<int> writes(16, 0);
    for (int m = 0; m < 64; ++m) ++writes[std::size_t(m % 16)];
    CHECK(*std::max_element(writes.begin(), writes.end()) == 4);
}

void test_window() {
    NemoDraftWindow w;
    CHECK(std::fabs(w.verify_ms(1) - 15.4) < 1e-9 && std::fabs(w.verify_ms(8) - 15.4 * 3.25) < 1e-9);
    const std::array<float, 7> sure{0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    const std::array<float, 7> weak{0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    CHECK(w.choose(sure, 7) == 7);
    CHECK(w.choose(sure, 3) == 3);
    CHECK(w.choose(weak, 7) == 0);
    CHECK(w.choose(weak, 7, true) >= 1);
    CHECK(w.choose(std::span<const float>(sure.data(), 0), 7) == 0);
    // Expected tokens of k drafts.
    CHECK(std::fabs(w.expected(sure, 0) - 1.0) < 1e-9);
    CHECK(w.expected(sure, 3) > 3.5 && w.expected(sure, 3) < 4.0);
    // Calibration: drafts at 0.9 that always fail pull the estimate down until nothing is drafted.
    const std::array<float, 7> claim{0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
    const unsigned before = w.choose(claim, 7);
    CHECK(before >= 3);
    for (int i = 0; i < 200; ++i) w.observe(claim, 0);
    CHECK(w.choose(claim, 7) < before);
    CHECK(w.calibrated(0.9f) < 0.35f); // (0 + 16 * 0.9) / (33 + 16)
    w.reset();
    CHECK(w.choose(claim, 7) == before);
    // Costs: a slow verify narrows the window; the table survives reset().
    for (int i = 0; i < 200; ++i) w.observe_verify(8, 400.0);
    CHECK(std::fabs(w.verify_ms(8) - 400.0) < 1.0);
    CHECK(w.choose(sure, 7) < 7);
    w.observe_draft(1.0);
    CHECK(w.draft_ms() < NemoDraftWindow::kSeedDraftMs);
    w.observe_verify(0, 10.0);
    w.observe_verify(3, -1.0);
    CHECK(std::fabs(w.verify_ms(3) - 15.4 * 1.65) < 1e-9);
    // Fixed confidence: running product.
    const std::array<float, 4> p{0.9f, 0.8f, 0.5f, 0.9f};
    CHECK(NemoDraftWindow::by_confidence(p, 4, 0.5f) == 2); // 0.9, 0.72, 0.36 < 0.5
    CHECK(NemoDraftWindow::by_confidence(p, 1, 0.1f) == 1);
    CHECK(NemoDraftWindow::by_confidence(p, 4, 0.95f) == 0);
    CHECK(NemoDraftWindow::by_confidence(p, 4, 0.01f) == 4);
}

void test_pacer() {
    using Arm = NemoDraftPacer::Arm;
    // Two arms: DF2 at 2 tokens / 20 ms beats plain at 1 / 15 ms.
    NemoDraftPacer p(false, true);
    CHECK(p.arms() == 2 && !p.available(Arm::Mtp));
    auto run = [&](int rounds, double df2_rate, double plain_rate, double mtp_rate = 0) {
        std::array<int, 3> used{};
        for (int i = 0; i < rounds; ++i) {
            const Arm a = p.choose();
            ++used[a];
            const double rate = a == Arm::Df2 ? df2_rate : a == Arm::Mtp ? mtp_rate : plain_rate;
            p.record(a, 2, 2.0 / rate);
        }
        return used;
    };
    auto used = run(200, 0.1, 1.0 / 15);
    CHECK(p.current() == Arm::Df2);
    CHECK(used[Arm::Df2] > 150 && used[Arm::Plain] >= NemoDraftPacer::kWarm);
    // The text turns: DF2 drops to half of plain. The pacer leaves it at once and only tries it again on trials.
    used = run(400, 1.0 / 30, 1.0 / 15);
    CHECK(p.current() == Arm::Plain);
    CHECK(used[Arm::Plain] > 300);
    CHECK(p.pause() == NemoDraftPacer::kLongPause); // 16 -> 32 -> 64 after failed trials
    // Trials keep coming at the long pause: about one 4-round trial each 64 plain rounds.
    used = run(680, 1.0 / 30, 1.0 / 15);
    CHECK(used[Arm::Df2] >= 30 && used[Arm::Df2] <= 60);
    // DF2 recovers: the next trial wins (the pause resets, then grows again while plain trials lose).
    used = run(200, 0.2, 1.0 / 15);
    CHECK(p.current() == Arm::Df2 && used[Arm::Df2] > 100);
    // restart(): rates forgotten, warm-up again.
    p.restart();
    CHECK(p.rounds(Arm::Df2) == 0 && p.choose() == Arm::Df2);

    // Three arms: MTP best.
    NemoDraftPacer q(true, true);
    CHECK(q.arms() == 3);
    std::array<int, 3> used3{};
    for (int i = 0; i < 300; ++i) {
        const Arm a = q.choose();
        ++used3[a];
        const double rate = a == Arm::Df2 ? 0.08 : a == Arm::Mtp ? 0.12 : 1.0 / 15;
        q.record(a, 2, 2.0 / rate);
    }
    CHECK(q.current() == Arm::Mtp && used3[Arm::Mtp] > 200 && used3[Arm::Plain] >= 4 && used3[Arm::Df2] >= 4);
    // Disabled: always the drafting arm (DF2 first), never records.
    NemoDraftPacer off(true, true, false);
    for (int i = 0; i < 20; ++i) {
        CHECK(off.choose() == Arm::Df2);
        off.record(Arm::Df2, 1, 100.0);
    }
    CHECK(off.rounds(Arm::Df2) == 0);
    // Bad timings are ignored.
    NemoDraftPacer r(false, true);
    r.record(Arm::Df2, 3, 0.0);
    r.record(Arm::Df2, 3, std::numeric_limits<double>::infinity());
    CHECK(r.rounds(Arm::Df2) == 0);
}

void test_conv4() {
    constexpr int E = 32, rows = 6, groups = E / kConvGroup; // 2 groups of 16
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-1, 1);
    std::vector<float> v(rows * E), dyn(rows * 2 * kConvTaps * groups), base(2 * kConvTaps * E), out(rows * E);
    for (auto& f : v) f = u(rng);
    for (auto& f : dyn) f = u(rng);
    for (auto& f : base) f = u(rng);
    for (int side = 0; side < 2; ++side) {
        conv4_ref(v.data(), dyn.data(), base.data(), side, rows, E, out.data());
        for (int b = 0; b < rows; ++b)
            for (int i = 0; i < E; ++i) {
                double want = 0;
                for (int t = 0; t < 4 && t <= b; ++t)
                    want += (double(base[(side * 4 + t) * E + i]) + dyn[(b * 8 + side * 4 + t) * groups + i / 16]) * v[(b - t) * E + i];
                CHECK(std::fabs(want - out[b * E + i]) < 1e-5);
            }
    }
    // Tap 0 = identity (base 1 at [s][0], nothing else) leaves the row as it is.
    std::fill(base.begin(), base.end(), 0.0f);
    std::fill(dyn.begin(), dyn.end(), 0.0f);
    for (int i = 0; i < E; ++i) base[i] = 1.0f;
    conv4_ref(v.data(), dyn.data(), base.data(), 0, rows, E, out.data());
    CHECK(out == v);
}

void test_top32() {
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> small(0, 40); // many ties
    std::vector<float> logits(5000);
    for (auto& f : logits) f = float(small(rng)) * 0.25f;
    logits[4999] = 100.0f;
    logits[17] = -1e30f;
    std::array<std::int32_t, 32> tok{};
    std::array<float, 32> val{};
    selector_top32_ref(logits.data(), int(logits.size()), tok.data(), val.data());
    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    for (int j = 0; j < 32; ++j) {
        CHECK(tok[j] == order[j]);
        CHECK(val[j] == logits[order[j]]);
    }
    CHECK(tok[0] == 4999);
    // Negative values order correctly too.
    std::vector<float> neg = {-3.0f, -1.0f, -2.0f, -1.0f};
    std::array<std::int32_t, 32> t4{};
    std::array<float, 32> v4{};
    selector_top32_ref(neg.data(), 4, t4.data(), v4.data());
    CHECK(t4[0] == 1 && t4[1] == 3 && t4[2] == 2 && t4[3] == 0);
}

void test_quant() {
    namespace kq = rdna4::kernels;
    std::mt19937 rng(3);
    std::normal_distribution<float> n(0, 0.02f);
    constexpr int K = 256;
    std::vector<float> x(K);
    for (auto& f : x) f = n(rng);
    x[5] = 0.3f;   // the largest magnitude of block 0 is positive
    x[40] = -0.5f; // and of block 1 negative
    // Q4_0: 18 B a block; the GGML reference dequantizer (= slices.hpp layout) gives (q - 8) * d.
    std::vector<std::uint8_t> q4(kq::row_bytes(kq::QType::Q4_0, K));
    CHECK(q4.size() == K / 32 * 18);
    quantize_row_q4_0(x.data(), K, q4.data());
    std::vector<double> y(K);
    CHECK(kq::dequantize_row(kq::QType::Q4_0, q4.data(), y.data(), K));
    for (int b = 0; b < K / 32; ++b) {
        float amax = 0, mx = 0;
        for (int j = 0; j < 32; ++j)
            if (std::fabs(x[b * 32 + j]) > amax) amax = std::fabs(x[b * 32 + j]), mx = x[b * 32 + j];
        const float d = kq::fp16_to_fp32(kq::fp32_to_fp16(mx / -8));
        for (int j = 0; j < 32; ++j) {
            const int q = std::clamp(int(std::floor(x[b * 32 + j] / d + 8.5f)), 0, 15);
            CHECK(std::fabs(y[b * 32 + j] - double(d) * (q - 8)) < 1e-9);
            CHECK(std::fabs(y[b * 32 + j] - x[b * 32 + j]) <= std::fabs(d) * 0.5001 + 1e-7 || q == 0 || q == 15);
        }
    }
    // The largest magnitude maps exactly to -8 * d (nibble 0).
    CHECK(std::fabs(y[5] - 0.3) < 1e-3 && std::fabs(y[40] + 0.5) < 2e-3);
    // Byte layout: byte j of a block = q[j] | q[j + 16] << 4, scale first (little-endian FP16).
    {
        std::array<float, 32> ramp{};
        for (int j = 0; j < 32; ++j) ramp[j] = float(j % 16 - 8); // max |.| = -8 -> d = 1
        kq::BlockQ4_0 blk{};
        quantize_row_q4_0(ramp.data(), 32, &blk);
        CHECK(kq::fp16_to_fp32(blk.d) == 1.0f);
        for (int j = 0; j < 16; ++j) CHECK(blk.qs[j] == std::uint8_t((j % 16) | (j % 16) << 4));
        std::array<std::uint8_t, 18> raw{};
        std::memcpy(raw.data(), &blk, 18);
        CHECK(raw[0] == 0x00 && raw[1] == 0x3c && raw[2] == 0x00 && raw[17] == 0xff);
    }
    // Q8_0: 34 B a block; amax maps to +-127.
    std::vector<std::uint8_t> q8(kq::row_bytes(kq::QType::Q8_0, K));
    CHECK(q8.size() == K / 32 * 34);
    quantize_row_q8_0(x.data(), K, q8.data());
    CHECK(kq::dequantize_row(kq::QType::Q8_0, q8.data(), y.data(), K));
    double err = 0, norm = 0;
    for (int i = 64; i < K; ++i) err += (y[i] - x[i]) * (y[i] - x[i]), norm += double(x[i]) * x[i]; // blocks without outliers
    CHECK(std::sqrt(err / norm) < 0.01);
    const auto* b1 = reinterpret_cast<const kq::BlockQ8_0*>(q8.data()) + 1;
    CHECK(b1->qs[8] == -127);
    // Codebook rows: the same rule, int8 and scales apart (272 B a row).
    std::array<std::int8_t, kSelRank> cq{};
    std::array<std::uint16_t, kSelRank / 32> cd{};
    quantize_codebook_row_q8(x.data(), cq.data(), cd.data());
    for (int b = 0; b < kSelRank / 32; ++b) {
        const auto* blk = reinterpret_cast<const kq::BlockQ8_0*>(q8.data()) + b;
        CHECK(cd[b] == blk->d);
        CHECK(std::memcmp(cq.data() + b * 32, blk->qs, 32) == 0);
    }
    static_assert(kSelRank + kSelRank / 32 * 2 == 272);
    // From BF16 rows.
    std::vector<std::uint16_t> bf(2 * 64);
    for (std::size_t i = 0; i < bf.size(); ++i) {
        const float f = float(int(i) - 64) / 32.0f;
        std::uint32_t bits;
        std::memcpy(&bits, &f, 4);
        bf[i] = std::uint16_t(bits >> 16);
    }
    std::vector<std::uint8_t> rows(2 * kq::row_bytes(kq::QType::Q8_0, 64));
    quantize_bf16_rows(kq::QType::Q8_0, bf.data(), 2, 64, rows.data());
    std::vector<double> back(64);
    CHECK(kq::dequantize_row(kq::QType::Q8_0, rows.data() + rows.size() / 2, back.data(), 64));
    CHECK(std::fabs(back[63] - 63.0 / 32) < 0.02);
    CHECK(bf16_to_f32(0x3f80) == 1.0f && bf16_to_f32(0xc000) == -2.0f);
    // A NaN or infinite weight is refused, not turned into integers.
    const auto refuses = [](auto&& f) {
        try {
            f();
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
        auto y2 = x;
        y2[37] = bad;
        CHECK(refuses([&] { quantize_row_q4_0(y2.data(), K, q4.data()); }));
        CHECK(refuses([&] { quantize_row_q8_0(y2.data(), K, q8.data()); }));
        CHECK(refuses([&] { quantize_codebook_row_q8(y2.data(), cq.data(), cd.data()); }));
    }
    CHECK(!finite_bits(bf16_to_f32(0x7f80)) && !finite_bits(bf16_to_f32(0xffc1)) && finite_bits(bf16_to_f32(0x7f7f)));
    auto bad_rows = bf;
    bad_rows[70] = 0x7fc0; // BF16 NaN in row 1
    CHECK(refuses([&] { quantize_bf16_rows(kq::QType::Q8_0, bad_rows.data(), 2, 64, rows.data()); }));
    CHECK(refuses([&] { quantize_bf16_rows(kq::QType::Q4_0, bad_rows.data(), 2, 64, rows.data()); }));
    quantize_bf16_rows(kq::QType::Q8_0, bf.data(), 2, 64, rows.data()); // finite rows still pass
}

// A safetensors image with the given header JSON and data bytes.
std::vector<std::uint8_t> image(const std::string& header, std::size_t data) {
    std::vector<std::uint8_t> out(8 + header.size() + data, 0);
    std::uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out[std::size_t(i)] = std::uint8_t(n >> (8 * i));
    std::memcpy(out.data() + 8, header.data(), header.size());
    return out;
}

void test_safetensors() {
    const std::string h = R"({"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},)"
                          R"("b":{"dtype":"F32","shape":[2],"data_offsets":[12,20]}})";
    const auto ok = parse_safetensors_header(image(h, 20));
    CHECK(ok.tensors.size() == 2 && ok.data_offset == 8 + h.size());
    CHECK(ok.tensors.at("a").shape == std::vector<std::int64_t>({2, 3}) && ok.tensors.at("a").end == 12);
    CHECK(ok.tensors.at("b").dtype == "F32" && ok.tensors.at("b").elements() == 2);
    // Damaged files.
    CHECK(throws([&] { (void)parse_safetensors_header(image(h, 19)); }));                  // data shorter than the ranges
    CHECK(throws([] { (void)parse_safetensors_header(std::vector<std::uint8_t>(5)); }));    // no length
    {
        auto big = image(h, 20);
        big[7] = 0x10; // header length far beyond the file
        CHECK(throws([&] { (void)parse_safetensors_header(big); }));
    }
    CHECK(throws([] { (void)parse_safetensors_header(image(R"({"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,10]}})", 12)); }));
    CHECK(throws([] { (void)parse_safetensors_header(image(R"({"a":{"dtype":"Q4","shape":[2],"data_offsets":[0,2]}})", 2)); }));
    CHECK(throws([] { (void)parse_safetensors_header(image(R"({"a":{"dtype":"BF16","shape":[-2],"data_offsets":[0,4]}})", 4)); }));
    CHECK(throws([] { (void)parse_safetensors_header(image(R"({"a":{"dtype":"BF16","shape":[2],"data_offsets":[4,0]}})", 4)); }));
    CHECK(throws([] { (void)parse_safetensors_header(image(R"({"a":{"dtype":"BF16","shape":[2]}})", 4)); }));
    CHECK(throws([] { (void)parse_safetensors_header(image(R"({"a":[1,2]})", 4)); }));
    CHECK(throws([] { (void)parse_safetensors_header(image("{oops", 4)); }));
    // The data section must be the tensors back to back: no overlap, no gap, nothing after the last, BF16 at even offsets.
    // Headers padded to an even length (JSON whitespace), so BF16 at even data offsets is aligned unless a test wants otherwise.
    const auto rejects_st = [](std::string header, std::size_t data, const std::string& why, bool even = true) {
        if (even && header.size() % 2) header += ' ';
        bool named = false;
        try {
            (void)parse_safetensors_header(image(header, data));
        } catch (const std::invalid_argument& e) {
            named = std::string(e.what()).find(why) != std::string::npos;
            if (!named) std::fprintf(stderr, "  safetensors error without '%s': %s\n", why.c_str(), e.what());
        }
        CHECK(named);
    };
    rejects_st(R"({"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})", 4,
               "overlap"); // two tensors on the same bytes
    rejects_st(R"({"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]}})", 8,
               "overlap"); // one inside the other
    rejects_st(R"({"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[6,10]}})", 10,
               "gap");
    rejects_st(R"({"a":{"dtype":"BF16","shape":[2],"data_offsets":[2,6]}})", 6, "gap");                     // not from 0
    rejects_st(R"({"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})", 6, "data section");            // bytes after the last
    rejects_st(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[1,5]}})", 5,
               "odd"); // BF16 at an odd offset in the data
    {
        // An odd header length puts BF16 at offset 0 of the data on an odd file offset.
        std::string odd = R"({"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})";
        if ((8 + odd.size()) % 2 == 0) odd += ' ';
        rejects_st(odd, 4, "odd", false);
        odd += ' ';
        CHECK(parse_safetensors_header(image(odd, 4)).tensors.size() == 1);
    }
    // The drafter contract: 81 tensors, BF16, exact shapes.
    const auto expected = nemo_df2_expected_tensors();
    CHECK(expected.size() == 81);
    SafeTensorsHeader full;
    std::size_t at = 0;
    for (const auto& e : expected) {
        SafeTensorInfo t{"BF16", e.shape, at, 0};
        t.end = at + t.elements() * 2;
        at = t.end;
        full.tensors.emplace(e.name, t);
    }
    validate_nemo_df2(full); // no throw
    auto wrong = full;
    wrong.tensors["layers.2.self_attn.k_proj.weight"].shape = {3072, 1024};
    CHECK(throws([&] { validate_nemo_df2(wrong); }));
    wrong = full;
    wrong.tensors["norm.weight"].dtype = "F32";
    CHECK(throws([&] { validate_nemo_df2(wrong); }));
    wrong = full;
    wrong.tensors.erase("candidate_selector.successor_codebook");
    CHECK(throws([&] { validate_nemo_df2(wrong); }));
    wrong = full;
    wrong.tensors["extra.weight"] = {"BF16", {1}, 0, 2};
    CHECK(throws([&] { validate_nemo_df2(wrong); }));
    // Through a mapped temporary file.
    const fs::path file = fs::temp_directory_path() / ("mofu_df2_st_" + std::to_string(std::random_device{}()) + ".safetensors");
    {
        auto bytes = image(h, 20);
        bytes[8 + h.size()] = 0x80; // a[0] = BF16 0x3f80 little-endian
        bytes[8 + h.size() + 1] = 0x3f;
        std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    }
    {
        MappedReadOnly m(file);
        CHECK(m.size() == 8 + h.size() + 20);
        const auto hdr = parse_safetensors_header(m.bytes());
        std::uint16_t first = 0;
        std::memcpy(&first, m.data() + hdr.data_offset + hdr.tensors.at("a").begin, 2);
        CHECK(bf16_to_f32(first) == 1.0f);
        MappedReadOnly moved = std::move(m);
        CHECK(moved.size() == 8 + h.size() + 20 && m.data() == nullptr);
        CHECK(throws([&] { DflashWeights w(file); })); // not the drafter
    }
    std::error_code ec;
    fs::remove(file, ec);
    CHECK(throws([] { MappedReadOnly m("Z:/no/such/file.safetensors"); }));
    // The real drafter's header, when present (only the header pages are touched).
    const fs::path real = "D:/llm-models/dflash2/NemoChonk-Nano-95B-A7B-DFlash2/model.safetensors";
    if (fs::is_regular_file(real, ec)) {
        DflashWeights w(real);
        CHECK(w.header().tensors.size() == 81 && w.elements("fc.weight") == std::size_t(kHidden) * kTapWidth);
    }
}

} // namespace df2t

void test_df2_policies() {
    df2t::test_config();
    df2t::test_classify();
    df2t::test_options();
    df2t::test_vram();
    df2t::test_flush_rows();
    df2t::test_window();
    df2t::test_pacer();
    df2t::test_conv4();
    df2t::test_top32();
    df2t::test_quant();
    df2t::test_safetensors();
}

} // namespace

int main() {
    test_df2_policies();
    test_kv_q8();
    test_indexer_topk_select();
    test_exact_zero_neuron_scan();
    test_pruned_expert_compute();
    test_variable_expert_pool_accounting();
    test_prefill_peer_policy();
    test_pinned_experts();
    test_host_pages();
    test_cpu_pool_dynamic();
    test_expert_moves();
    test_move_budget();
    test_move_scan();
    test_bucket_partition();
    test_adaptive_prefill_stream();
    test_transfer_overrides();
    test_transfer_split_key();
    test_draft_expert_ranking();
    test_ordered_bucket_csr();
    test_ordered_host_sum();
    test_non_temporal_copy();
    test_decode_peer_policy();
    test_profiler_classes_and_completion();
    test_peer_q8_parity();
    test_scheduler();
    test_gemm_nt();
    test_gemvn();
    test_verify_expert_rows();
    test_verify_policy();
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
