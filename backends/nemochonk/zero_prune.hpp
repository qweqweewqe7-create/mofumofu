#pragma once

#include "config.hpp"
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>

namespace nc {

inline constexpr int kZeroHidden = 4096;
inline constexpr int kZeroLatent = 768;
inline constexpr int kZeroGroups = kZeroHidden / QK_MXFP4;
inline constexpr int kZeroUpGroups = kZeroLatent / QK_MXFP4;
inline constexpr size_t kZeroExpertBlocks = size_t(kZeroLatent) * kZeroGroups;
inline constexpr size_t kZeroPlaneBytes = kZeroExpertBlocks * sizeof(block_mxfp4);

enum class ExpertSlotKind : uint8_t { Dense, PrunedW1, PrunedW1W2 };

struct ExpertSlotDesc {
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t mask_offset;
    uint16_t n_live;
    ExpertSlotKind kind;
};
static_assert(sizeof(ExpertSlotDesc) == 32);

struct ExpertLiveGroups {
    uint32_t live_mask[kZeroGroups];
    uint16_t group_nib_off[kZeroGroups + 1];
};
static_assert(sizeof(ExpertLiveGroups) == 772);

struct ExpertZeroScan {
    ExpertLiveGroups groups{};
    bool has_nan = false;
    int n_live() const { return has_nan ? kZeroHidden : groups.group_nib_off[kZeroGroups]; }
};

inline ExpertZeroScan scan_expert_zero_neurons(const block_mxfp4* down) {
    std::array<std::array<uint8_t, 16>, kZeroGroups> magnitude{};
    ExpertZeroScan scan;
    for (int row = 0; row < kZeroLatent; ++row) {
        for (int b = 0; b < kZeroGroups; ++b) {
            const auto& block = down[row * kZeroGroups + b];
            if (block.e == 0xff) {
                scan.has_nan = true;
                return scan;
            }
            for (int j = 0; j < 16; ++j) magnitude[b][j] |= block.qs[j];
        }
    }
    int prefix = 0;
    for (int b = 0; b < kZeroGroups; ++b) {
        uint32_t mask = 0;
        for (int j = 0; j < 16; ++j) {
            mask |= uint32_t((magnitude[b][j] & 0x07) != 0) << j;
            mask |= uint32_t((magnitude[b][j] & 0x70) != 0) << (j + 16);
        }
        scan.groups.live_mask[b] = mask;
        scan.groups.group_nib_off[b] = static_cast<uint16_t>(prefix);
        prefix += std::popcount(mask);
    }
    scan.groups.group_nib_off[kZeroGroups] = static_cast<uint16_t>(prefix);
    return scan;
}

struct ExpertSlotLayout {
    ExpertSlotDesc desc;
    size_t bytes;
};

inline size_t expert_slot_align(size_t bytes) { return (bytes + 255u) & ~size_t(255u); }

inline ExpertSlotLayout expert_slot_layout(size_t start, ExpertSlotKind kind, int n_live) {
    if (kind == ExpertSlotKind::Dense)
        return {{start, start + kZeroPlaneBytes, 0, kZeroHidden, kind}, 2 * kZeroPlaneBytes};

    const size_t up_bytes = size_t(n_live) * kZeroUpGroups * sizeof(block_mxfp4);
    const size_t down = expert_slot_align(up_bytes);
    const size_t down_bytes = kind == ExpertSlotKind::PrunedW1 ? kZeroPlaneBytes
        : kZeroExpertBlocks + size_t(kZeroLatent) * ((n_live + 1) / 2);
    const size_t mask = (down + down_bytes + 3u) & ~size_t(3u);
    return {{start, start + down, start + mask, static_cast<uint16_t>(n_live), kind},
            expert_slot_align(mask + sizeof(ExpertLiveGroups))};
}

inline ExpertSlotLayout select_expert_slot(size_t start, ExpertSlotKind mode, int min_dead,
                                           const ExpertZeroScan& scan) {
    const int n_live = scan.n_live();
    if (kZeroHidden - n_live >= min_dead && !scan.has_nan) {
        const auto layout = expert_slot_layout(start, mode, n_live);
        if (layout.bytes < 2 * kZeroPlaneBytes) return layout;
    }
    return expert_slot_layout(start, ExpertSlotKind::Dense, kZeroHidden);
}

// Include the descriptor in the same budget as the payload.
inline bool expert_slot_fits(size_t budget, size_t used, size_t payload) {
    return used <= budget && payload + sizeof(ExpertSlotDesc) <= budget - used;
}

// Repack interleaved blocks into 16-byte-aligned nibble and exponent planes.
inline void pack_mxfp4_split_plane(uint8_t* dst, const block_mxfp4* src, size_t n_blocks) {
    uint8_t* exponents = dst + n_blocks * 16u;
    for (size_t i = 0; i < n_blocks; ++i) {
        std::memcpy(dst + i * 16u, src[i].qs, 16u);
        exponents[i] = src[i].e;
    }
}

inline void pack_pruned_expert(uint8_t* dst, const ExpertSlotLayout& slot,
                               const ExpertLiveGroups& groups,
                               const block_mxfp4* up, const block_mxfp4* down) {
    const auto& desc = slot.desc;
    const size_t up_blocks = size_t(desc.n_live) * kZeroUpGroups;
    auto* up_exp = dst + 16 * up_blocks;
    auto* down_plane = dst + (desc.down_offset - desc.up_offset);
    auto* mask = dst + (desc.mask_offset - desc.up_offset);
    std::memset(dst, 0, slot.bytes);
    // Copy the arrays separately so the metadata padding remains zero.
    std::memcpy(mask + offsetof(ExpertLiveGroups, live_mask), groups.live_mask, sizeof(groups.live_mask));
    std::memcpy(mask + offsetof(ExpertLiveGroups, group_nib_off),
                groups.group_nib_off, sizeof(groups.group_nib_off));

    std::array<uint16_t, kZeroHidden> live;
    size_t i = 0;
    for (int b = 0; b < kZeroGroups; ++b) {
        for (uint32_t bits = groups.live_mask[b]; bits; bits &= bits - 1) {
            const int j = b * QK_MXFP4 + std::countr_zero(bits);
            live[i++] = static_cast<uint16_t>(j);
            const auto* src = up + j * kZeroUpGroups;
            const size_t first = (i - 1) * kZeroUpGroups;
            for (int k = 0; k < kZeroUpGroups; ++k) {
                std::memcpy(dst + (first + k) * 16, src[k].qs, 16);
                up_exp[first + k] = src[k].e;
            }
        }
    }
    if (desc.kind == ExpertSlotKind::PrunedW1) {
        pack_mxfp4_split_plane(down_plane, down, kZeroExpertBlocks);
        return;
    }

    // W2 exponent plane first, then byte-aligned rows of nibbles in original column order.
    auto* nibbles = down_plane + kZeroExpertBlocks;
    const int row_bytes = (desc.n_live + 1) / 2;
    for (int row = 0; row < kZeroLatent; ++row) {
        const auto* src = down + row * kZeroGroups;
        for (int b = 0; b < kZeroGroups; ++b) down_plane[row * kZeroGroups + b] = src[b].e;
        auto nibble = [&](unsigned j) -> unsigned {
            return (src[j / 32].qs[j % 16] >> (j & 16 ? 4 : 0)) & 15;
        };
        int k = 0;
        for (; k + 1 < desc.n_live; k += 2)
            nibbles[row * row_bytes + k / 2] = static_cast<uint8_t>(nibble(live[k]) | (nibble(live[k + 1]) << 4));
        if (k < desc.n_live) nibbles[row * row_bytes + k / 2] = static_cast<uint8_t>(nibble(live[k]));
    }
}

} // namespace nc
