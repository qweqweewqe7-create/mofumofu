#pragma once
// NemoChonk multi-row verification: what each kind of forward may do, how wide a verification can be, and what it costs in VRAM
// (HIP-free; exercised by tests/nemochonk_cpu_test.cpp and shared by the planner and the backend).
//
// A forward has an explicit kind. The number of rows no longer decides the path:
//   Decode  M == 1, the plain step.
//   Verify  2 <= M <= verify capacity. Rows are [anchor, drafts...]. Every row gets logits and an argmax, each row equals the
//           matching one of M sequential Decodes bit for bit (same placement), and the recurrent state after every row but the
//           last is kept so that a partial accept rolls back by one copy. Routes are recorded and reach the mover only for the
//           committed rows, after acceptance.
//   Prefill Any M up to max_batch. Only the last row may produce logits. Bucketed / streamed MoE is allowed. Routes are observed
//           as they run, the move budget does not see them, and they never feed the decode round-trip estimate.
//   Replay  Committed rows run again with Decode/Verify numerics to rebuild the state (after a rewind to an older checkpoint).
//           No outputs, no snapshots, no graphs, and nothing that steers later steps: no mover, move budget, promotion or timing.
//           The sampler is not part of a forward, so no forward kind consumes random numbers.

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace nc {

enum class ForwardKind : uint8_t { Decode, Verify, Prefill, Replay };

inline constexpr int kVerifyMax = 8;                          // widest verification (rows, anchor included)
inline constexpr int kExpertsPerToken = 10;                   // NemoChonk-95B routes per token and layer
inline constexpr int kVerifyRoutesMax = kVerifyMax * kExpertsPerToken; // CPU jobs, GPU0 partials, route records of one layer
inline constexpr int kMqaMaxSplits = 32;                      // physical stride of the MQA split partials of a row

constexpr const char* forward_kind_name(ForwardKind k) noexcept {
    return k == ForwardKind::Decode ? "decode" : k == ForwardKind::Verify ? "verify" : k == ForwardKind::Prefill ? "prefill"
                                                                                                                 : "replay";
}

// The side effects of one forward. Replay has none of them.
struct ForwardEffects {
    bool all_rows = false;          // logits and argmax for every row (else at most the last)
    bool snapshots = false;         // recurrent state kept after rows 0..M-2
    bool pause_pinning = false;     // background expert pinning waits (long prefill chunks only)
    bool prefill_peer = false;      // GPU1 routes follow MOFU_NEMO_PREFILL_PEER (else the decode peer policy)
    bool observe_now = false;       // ExpertUse / frequency / saved profile see the routes during the forward
    bool observe_on_commit = false; // ... or only for the committed rows, after acceptance
    bool budget_now = false;        // MoveBudget counts the routes during the forward
    bool budget_on_commit = false;  // ... or only for the committed rows, after acceptance
    bool moves_now = false;         // prepare_moves during the head and promote at its end
    bool moves_on_commit = false;   // ... or once, after acceptance
    bool timing = false;            // may update the measured GPU1 round trip (MOFU_NEMO_DECODE_PEER=auto)
    bool graphs = false;            // may replay captured dense segments
};

constexpr ForwardEffects forward_effects(ForwardKind k, int M) noexcept {
    ForwardEffects e;
    switch (k) {
    case ForwardKind::Decode:
        e.observe_now = e.budget_now = e.moves_now = e.graphs = true;
        e.timing = M == 1;
        break;
    case ForwardKind::Verify:
        e.all_rows = e.snapshots = true;
        e.observe_on_commit = e.budget_on_commit = e.moves_on_commit = e.graphs = true;
        break;
    case ForwardKind::Prefill:
        e.pause_pinning = M >= 4;
        e.prefill_peer = true;
        e.observe_now = e.moves_now = e.graphs = true;
        break;
    case ForwardKind::Replay:
        break;
    }
    return e;
}

// Rows run with the bit-exact multi-row (decode numerics) kernels instead of the generic prefill ones. Exact mode keeps its own
// M = 1 paths and runs every verification sequentially. Prefill keeps today's paths for M > 2.
constexpr bool decode_rows(ForwardKind k, int M, bool exact) noexcept {
    if (exact || M < 1 || M > kVerifyMax) return false;
    return k != ForwardKind::Prefill || M <= 2;
}

// MOFU_NEMO_VERIFY_MAX: the widest verification a session may run, anchor included (1 = none). It is decided at load because
// the snapshots and head rows come out of the expert-slot budget. Unset: min(8, block) with a DFlash-2 drafter, 2 with the
// native MTP draft (MTP-1), else 1, so sessions without drafting keep every expert slot. Exact mode verifies sequentially and needs no capacity.
inline int verify_capacity_request() {
    std::string value;
#ifdef _WIN32
    char* env = nullptr;
    size_t length = 0;
    if (_dupenv_s(&env, &length, "MOFU_NEMO_VERIFY_MAX") == 0 && env) value = env;
    std::free(env);
#else
    if (const char* env = std::getenv("MOFU_NEMO_VERIFY_MAX")) value = env;
#endif
    if (value.empty()) return 0;
    int n = 0;
    const char* end = value.data() + value.size();
    const auto r = std::from_chars(value.data(), end, n);
    if (r.ec != std::errc{} || r.ptr != end || n < 1 || n > kVerifyMax) {
        std::fprintf(stderr, "[mofu] MOFU_NEMO_VERIFY_MAX=%s ignored (expects 1..%d)\n", value.c_str(), kVerifyMax);
        return 0;
    }
    return n;
}

// dflash: the external DFlash-2 drafter is loaded with blocks of df2_block rows. Unrequested, it reserves
// min(kVerifyMax, df2_block, max_batch, context) rows: a block verifies at most min(df2_block - 1, cap - 1) drafts. DFlash-2
// needs single-GPU, non-exact sessions (the backend refuses it otherwise; here it then adds nothing).
constexpr int verify_capacity(int requested, bool mtp, bool dflash, int df2_block, bool exact, uint32_t max_batch, uint32_t context,
                              bool dual_gpu = false) noexcept {
    if (exact) return 1;
    const int limit = int(std::max(1u, std::min(max_batch, context)));
    // Stage A1 bit-exact multi-row verification is single-GPU; dual-GPU reserves M = 2 only for native MTP.
    if (dual_gpu) return mtp ? std::min(2, limit) : 1;
    int cap = requested > 0 ? requested : dflash ? std::max(2, std::min(df2_block, kVerifyMax)) : (mtp ? 2 : 1);
    if (mtp || dflash) cap = std::max(cap, 2);
    cap = std::min<int>(cap, kVerifyMax);
    cap = std::min<int>(cap, limit);
    return std::max(cap, 1);
}

// Drafts a DFlash-2 round can verify: the block's rows after the anchor, within the verification width.
constexpr int dflash_max_drafts(int df2_block, int cap) noexcept { return std::max(0, std::min(df2_block - 1, cap - 1)); }

// Width exposed by NemoChonkVerify / Session::batch_verify_width (single-GPU bit-exact contract).
constexpr int external_verify_capacity(int session_cap, bool exact, bool dual_gpu) noexcept {
    return (exact || dual_gpu) ? 1 : std::max(session_cap, 1);
}

// Chunk width of ForwardKind::Replay: 1 under Exact or Dual-GPU (matches sequential M = 1 Decode bit for bit),
// else up to max(2, session_cap) bounded by max_batch.
constexpr int replay_width(int session_cap, bool exact, uint32_t max_batch, bool dual_gpu = false) noexcept {
    if (exact || dual_gpu || max_batch < 2) return 1;
    return std::min<int>(int(max_batch), std::min(kVerifyMax, std::max(2, session_cap)));
}

// The recurrent state of one verification row: conv history (3 rows) and the GDP state, of every recurrent layer.
constexpr size_t recurrent_state_bytes(size_t recurrent_layers, size_t conv_channels, size_t gdp_floats) noexcept {
    return recurrent_layers * (3 * conv_channels + gdp_floats) * sizeof(float);
}

// Snapshots kept by a verification of `capacity` rows: one per row but the last.
constexpr size_t verify_snapshot_slots(int capacity) noexcept { return capacity > 1 ? size_t(capacity - 1) : 0; }

// LM-head rows a session allocates: every verification row, and two as before so that sessions without drafting keep the same
// budget (and expert slots) they always had.
constexpr size_t verify_head_rows(int capacity, bool exact, uint32_t max_batch) noexcept {
    if (exact || max_batch < 2) return 1;
    return std::max<size_t>(2, size_t(capacity));
}

// VRAM of the verification state beyond what every session has: snapshots, the extra head rows (logits + argmax scratch +
// nonfinite flag) and the extra MQA split partials (four rows are always there for short prefill).
constexpr size_t verify_reserve_bytes(int capacity, bool exact, uint32_t max_batch, size_t recurrent_bytes, size_t vocab,
                                      size_t argmax_scratch_per_row, size_t mqa_row_bytes) noexcept {
    const int cap = exact ? 1 : capacity; // exact verifies sequentially
    const size_t rows = verify_head_rows(cap, exact, max_batch);
    const size_t head = (rows - 1) * (vocab * sizeof(float) + argmax_scratch_per_row * (sizeof(float) + sizeof(int32_t)) +
                                      sizeof(int32_t));
    const size_t mqa = cap > 4 ? size_t(cap - 4) * mqa_row_bytes : 0;
    return verify_snapshot_slots(cap) * recurrent_bytes + head + mqa;
}

// ---- Native MTP draft (blk.40) on GPU 0, priced the same way by the planner and the backend ----------------------------
// Matrix parameters of blk.40 (N x K, K a multiple of 32): eh_proj 3072 x 6144, q 4096 x 3072, k and v 256 x 3072, o 3072 x 4096,
// indexer q_b 512 x 3072 and k 128 x 3072, latent down/up 768 x 3072 each, shared expert up/down 4096 x 3072 each.
inline constexpr size_t kMtpMatrixParams = size_t(3072) * 6144 + size_t(4096) * 3072 + 2 * size_t(256) * 3072 +
                                           size_t(3072) * 4096 + size_t(512) * 3072 + size_t(128) * 3072 +
                                           2 * size_t(768) * 3072 + 2 * size_t(4096) * 3072; // 77,463,552
// The F32 tensors: the router (512 x 3072) and the norms, biases and indexer projection (well under 256 KiB), with alignment.
inline constexpr size_t kMtpF32Bytes = size_t(512) * 3072 * sizeof(float) + 256 * 1024;
// Dense VRAM of blk.40 as the backend lays it out: BF16, or Q8 (one int8 and one FP16 scale for each 32 values, ~85 MiB).
constexpr size_t mtp_dense_bytes(bool bf16) noexcept {
    return (bf16 ? kMtpMatrixParams * 2 : kMtpMatrixParams + kMtpMatrixParams / 32 * 2) + kMtpF32Bytes;
}
// The draft's session buffers: one more MQA KV layer (kv_layer_bytes at the context) and the hidden / activation rows of a batch:
// saved hiddens (batch), the last hidden (1), the eh input (2 x batch) and the layer input (batch), n_embd floats each.
constexpr size_t mtp_session_bytes(size_t kv_layer_bytes, size_t batch, size_t n_embd) noexcept {
    return kv_layer_bytes + (4 * batch + 1) * n_embd * sizeof(float);
}

} // namespace nc
