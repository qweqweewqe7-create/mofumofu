#pragma once

// Multi-workgroup deterministic indexer top-K selection: shared constants, scratch layout and
// the host reference of the exact device algorithm (used by tests/nemochonk_cpu_test.cpp).
//
// Contract (identical to the single-workgroup 4 x 8-bit radix selector):
//   key(i) = order-preserving u32 of score[i] for i < kv_len.
//   T      = K-th largest key; need = K - #{key > T}.
//   out    = {i : key(i) > T} U {the `need` smallest i with key(i) == T}, ascending, exactly K entries.
//   kv_len <= K: out[i] = i for i < kv_len, -1 otherwise.
//
// Device pipeline (per row): three histogram levels over key bits [31:21] (2048 bins), [20:10]
// (2048 bins) and [9:0] (1024 bins). Each level is a multi-workgroup LDS histogram flushed with one
// global atomicAdd per non-zero bin, then a single-workgroup cutoff pass that finds the cutoff bin,
// narrows (prefix, mask, need) and clears the global histogram row for the next use. A level stops
// the descent early (`done`) once the whole cutoff bin is taken (bin count == need): the selected
// set is then fully determined by the resolved high bits. Finally a per-chunk count pass and an
// ordered emit pass write the indices in ascending order without any data-dependent atomics.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nc::topk {

inline constexpr int kBins = 2048;            // global histogram row width (u32)
inline constexpr int kMaxRows = 256;          // rows per launch (engine slices prefill by 256)
inline constexpr int kMaxBlocks = 64;         // workgroups per row
inline constexpr int kBlockThreads = 256;
inline constexpr int32_t kMultiMinKv = 8192;  // single-workgroup path at or below this length

inline constexpr int kLevelShift[3] = {21, 10, 0};
inline constexpr int kLevelBins[3] = {2048, 2048, 1024};

struct RowState {
    uint32_t prefix;  // resolved high bits of the cutoff key
    uint32_t mask;    // bits resolved so far
    int32_t need;     // keys still to take from the (key & mask) == prefix group
    int32_t done;     // 1 once the selected set is fully determined
};
static_assert(sizeof(RowState) == 16, "RowState layout is shared with device code");

struct ChunkCount {
    int32_t gt;
    int32_t eq;
};

inline constexpr size_t kHistBytes = size_t(kMaxRows) * kBins * sizeof(uint32_t);
inline constexpr size_t kStateBytes = size_t(kMaxRows) * sizeof(RowState);
inline constexpr size_t kCountBytes = size_t(kMaxRows) * kMaxBlocks * sizeof(ChunkCount);
inline constexpr size_t kStateOffset = kHistBytes;
inline constexpr size_t kCountOffset = kStateOffset + kStateBytes;
// Must be zero-filled once at allocation; the cutoff passes keep the histogram rows zero afterwards.
inline constexpr size_t kScratchBytes = kCountOffset + kCountBytes;

// Workgroups per row for an eager launch with M rows (graph launches use kMaxBlocks for M <= 2).
inline constexpr int blocks_per_row(int rows) {
    const int nb = (1024 + rows - 1) / rows;
    return nb < 2 ? 2 : (nb > kMaxBlocks ? kMaxBlocks : nb);
}

// Chunk of a row owned by one workgroup: multiple of the block size, identical in every pass.
inline constexpr int32_t chunk_size(int32_t kv_len, int32_t nb) {
    const int32_t per = (kv_len + nb - 1) / nb;
    return (per + kBlockThreads - 1) / kBlockThreads * kBlockThreads;
}

inline uint32_t sortable_key(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Host mirror of the device pipeline (same levels, cutoff scan, early stop, chunked emit).
inline void select_reference(const float* scores, int32_t kv_len, int32_t top_k, int32_t nb, int32_t* dst) {
    if (kv_len <= top_k) {
        for (int32_t i = 0; i < top_k; ++i) dst[i] = i < kv_len ? i : -1;
        return;
    }
    RowState st{0u, 0u, top_k, 0};
    std::vector<uint32_t> hist(kBins);
    for (int level = 0; level < 3 && !st.done; ++level) {
        const int shift = kLevelShift[level];
        const uint32_t bins = static_cast<uint32_t>(kLevelBins[level]);
        std::fill(hist.begin(), hist.end(), 0u);
        for (int32_t i = 0; i < kv_len; ++i) {
            const uint32_t k = sortable_key(scores[i]);
            if ((k & st.mask) == st.prefix) ++hist[(k >> shift) & (bins - 1)];
        }
        uint32_t rem = static_cast<uint32_t>(st.need);
        uint32_t chosen = 0;
        for (int b = static_cast<int>(bins) - 1; b >= 0; --b) {
            if (hist[b] >= rem) { chosen = static_cast<uint32_t>(b); break; }
            rem -= hist[b];
        }
        st.prefix |= chosen << shift;
        st.mask |= (bins - 1) << shift;
        st.done = (level == 2 || hist[chosen] == rem) ? 1 : 0;
        st.need = static_cast<int32_t>(rem);
    }
    const int32_t chunk = chunk_size(kv_len, nb);
    std::vector<ChunkCount> counts(static_cast<size_t>(nb), ChunkCount{0, 0});
    for (int32_t b = 0; b < nb; ++b) {
        const int32_t end = std::min(kv_len, (b + 1) * chunk);
        for (int32_t i = b * chunk; i < end; ++i) {
            const uint32_t k = sortable_key(scores[i]) & st.mask;
            counts[b].gt += k > st.prefix;
            counts[b].eq += k == st.prefix;
        }
    }
    int32_t gt_base = 0, eq_base = 0;
    for (int32_t b = 0; b < nb; ++b) {
        int32_t out = gt_base + std::min(eq_base, st.need);
        int32_t eq_seen = eq_base;
        const int32_t end = std::min(kv_len, (b + 1) * chunk);
        for (int32_t i = b * chunk; i < end; ++i) {
            const uint32_t k = sortable_key(scores[i]) & st.mask;
            const bool eq = k == st.prefix;
            if (k > st.prefix || (eq && eq_seen < st.need)) {
                if (out < top_k) dst[out] = i;
                ++out;
            }
            eq_seen += eq;
        }
        gt_base += counts[b].gt;
        eq_base += counts[b].eq;
    }
}

} // namespace nc::topk
