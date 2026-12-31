#pragma once
// HIP kernels of the qwen35 and qwen35moe hybrids for RDNA 4 (wave32).
//
// decode.hip    one token: matrix-vector products in FP32, the recurrent update, split attention, router and experts
// prefill.hip   many tokens: FP16 products with FP32 sums on the matrix units, blocked recurrent updates, tiled attention
//
// Rows are [token][value]. Weights stay as they are in the GGUF, except that vectors and routers are FP32.
#include "config.hpp"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace q35::gpu {

inline constexpr int kState = 128;                   // A recurrent state is kState x kState per value head.
inline constexpr int kHeadDim = 256, kRopeDims = 64; // Full attention.
inline constexpr int kTaps = 4;
inline constexpr int kHistory = 4;                   // Rows of the convolution ring, by position.
inline constexpr int kMaxTop = 8, kMaxExperts = 256;
inline constexpr int kCellTile = 128;                // The cells of a cache are a multiple of this.
inline constexpr float kHiddenScale = 1.f / 16;      // FP16 activations of a feed-forward block are stored that much smaller.

struct Matrix {
    const std::uint8_t* w{};
    int rows{};
    QType type{};
};

// Ends a launch: x += its output, then n = rms(x) * gamma. Without gamma only the sum.
struct Tail {
    float* x{}; // Null: nothing.
    const float* gamma{};
    float* n{};
    std::uint32_t* counter{}; // Zero between launches.
    float eps{};
};

// ---- Decode ----

// The input of the first layer: x from a table on this GPU, or a row in pinned memory. Then n = rms(x) * gamma.
struct Begin {
    Matrix table; // w null: x comes from `row`.
    std::int32_t token{};
    const float* row{};
    std::uint32_t* counters{}; // Set to zero.
    int counter_count{};
};
void launch_begin(hipStream_t s, const Begin& b, const Tail& t, int E);

struct GemvPart { Matrix m; float* y{}; };
inline constexpr int kGemvParts = 4;
// y = W x for matrices with `cols` columns. A tail takes the first y.
void launch_gemv(hipStream_t s, const GemvPart* parts, int count, const float* x, int cols, const Tail& tail = {});
// y = silu(gate x) * (up x)
void launch_swiglu(hipStream_t s, const Matrix& gate, const Matrix& up, const float* x, float* y, int cols);

struct Delta { // Recurrent layer.
    const float *conv, *shift, *rate, *norm; // [channels][4], [heads], [heads], [128]
    float *state, *history;                  // [heads][128][128] as [value][key], [kHistory][channels]
    int heads, key_heads;
    float eps;
    constexpr int channels() const { return (2 * key_heads + heads) * kState; }
};
// qkvz: queries, keys, values and output gates. ab: raw beta, raw alpha. out [heads][128], ready for the output matrix.
void launch_delta(hipStream_t s, const Delta& d, const float* qkvz, const float* ab, float* out, int position);

// Caches of a full attention layer. Codes and scales of keys are [kv][cell][256] and [kv][cell][8]. Of values, eight cells
// lie side by side: [kv][cell / 8][256][8] and [kv][cell / 8][8][8]. In FP16 there are no scales.
struct Cache {
    std::uint8_t *k{}, *v{};
    int cells{}, kv_heads{};
    bool q8{};
};
struct Rope { // cos and sin of position * frequency for positions coarse * kFine + fine, [n][32][2]
    static constexpr int kFine = 512;
    const float *coarse{}, *fine{};
};
struct Store {
    Cache cache;
    Rope rope;
    const float *q_norm{}, *k_norm{};
    const float *qg{}, *k{}, *v{}; // [M][heads][2][256] query and gate, [M][kv][256]
    _Float16* q{};                 // [M][heads][256], normed and rotated
    int heads{}, position{};
    float eps{};
};
void launch_store(hipStream_t s, const Store& a, int M);

struct Attention {
    Cache cache;
    const _Float16* q{};
    const float* qg{};
    int heads{}, position{};
};
inline constexpr int kMaxParts = kAttentionParts;
inline constexpr int kPartial = kHeadDim + 8; // Values of a head, its largest score and the sum of its weights.
// partial: [kMaxParts][heads][kPartial], counters: [kv_heads], zero between launches.
void launch_attention(hipStream_t s, const Attention& a, float* partial, std::uint32_t* counters, float* out);

// Where the experts are, [layer][expert]: an address in this GPU's memory, one in pinned memory | 1, or just 1 if the expert
// is in neither. A picked expert outside of VRAM takes the slot of one that the host offered.
inline constexpr std::uint64_t kOutside = 1;
struct Spare {
    std::uint64_t slot, home; // home: the entry its expert gets when it leaves.
    std::uint32_t index;      // Of that expert in the table.
    std::int32_t layer;       // A layer does not take slots from itself.
};
struct RouteLog { // In mapped memory, one for each layer.
    std::int32_t ids[kMaxTop];
    std::uint32_t absent;   // Bit k: route k has to come from the host.
    std::uint32_t sequence; // Written last.
};
struct Pick {
    const std::uint8_t* read; // Null: at answers[k].
    std::uint8_t* fill;       // Copy it there first.
};
struct Router {
    const float* w{}; // [experts + 1][E], the gate of the shared expert last.
    float* logits{};
    std::uint32_t* counter{};
    Pick* picks{};
    float* weights{};         // [top + 1]
    std::uint64_t* table{};   // The whole one.
    std::uint32_t* taken{};   // Spares used so far.
    const Spare* spares{};
    std::int32_t* taken_by{}; // Mapped: the table index of the expert that took spare n.
    int spare_count{};
    RouteLog* log{};          // Null if all experts are in VRAM.
    std::uint32_t sequence{};
    int layer{}, experts{}, top{};
};
void launch_route(hipStream_t s, const Router& r, const float* x, int E);

struct Experts { // Of one layer. A record is gate, up, down.
    std::size_t up_at{}, down_at{};
    QType gate_type{}, up_type{}, down_type{};
    Matrix shared_gate, shared_up, shared_down;
    int ff{}, shared_ff{}, top{};
    constexpr int widest() const { return ff > shared_ff ? ff : shared_ff; }
};
// hidden: [top + 1][widest()], rows: [top + 1][E]. The second launch ends with the weighted sum as output of the tail.
void launch_experts_up(hipStream_t s, const Experts& e, const Pick* picks, const std::uint64_t* answers, const float* x, float* hidden, int E);
void launch_experts_down(hipStream_t s, const Experts& e, const Pick* picks, const std::uint64_t* answers, const float* hidden, float* rows,
                         const float* weights, int E, const Tail& tail);

struct Best { std::int32_t id; float logit; std::uint32_t bad; };
inline constexpr int kBestParts = 256;
void launch_argmax(hipStream_t s, const float* logits, int n, Best* scratch, Best* out);
// Copies candidates within `gap` of the best logit as pairs of ID and logit. counter: zero before, their number after.
void launch_candidates(hipStream_t s, const float* logits, int n, const Best* best, float gap, std::uint32_t* counter, std::int32_t* out, int capacity);

// ---- Prefill ----

void launch_embed(hipStream_t s, const Matrix& table, const std::int32_t* tokens, float* x, int M, int E);

// x += y unless y is null, then n = rms(x) * gamma as FP16 and, if n32 is not null, FP32. Without gamma only the sum.
// n_tiled: write n in [M/64, E/32, 64, 32] contiguous tiles (requires E % 32 == 0).
void launch_add_norm(hipStream_t s, float* x, const float* y, const float* gamma, _Float16* n, float* n32, int M, int E, float eps,
                     bool n_tiled = false);

struct GemmPart {
    Matrix m;
    void* y{};
    int stride{}; // Values from one row of y to the next, 0 for m.rows.
    bool half{};  // y in FP16.
};
inline constexpr int kGemmParts = 4;
// Room for X in FP8 E4M3: tiles of 128 rows x 256 columns, one scale per row and tile (kFp8TileBytes, config.hpp). With
// it, products over Q4_K, Q5_K, Q6_K, Q8_0, Q4_0 and IQ4_XS weights run at the doubled FP8 rate of the matrix units; the
// weights get their scales from the block headers. Null, too small, or M <= 16: FP16 as before.
struct Fp8Room {
    std::uint8_t* data{};
    std::size_t bytes{};
};
// Whether launch_gemm and launch_swiglu_batch run a product over weights of this type with M rows of `cols` in FP8 with
// this room. Otherwise they take the FP16 inputs.
bool fp8_runs(const Fp8Room& room, QType type, int M, int cols);
// Y[M][rows] = scale * X[M][cols] * W^T. cols is a multiple of 32.
void launch_gemm(hipStream_t s, const GemmPart* parts, int count, const _Float16* x, int M, int cols, float scale = 1,
                 bool x_tiled = false, bool swizzle = true, Fp8Room fp8 = {});
// y = silu(gate x) * (up x) * kHiddenScale. scratch: M * 2 * rows floats, used if the two matrices have different types.
void launch_swiglu_batch(hipStream_t s, const Matrix& gate, const Matrix& up, const _Float16* x, _Float16* y, float* scratch, int M, int cols,
                         bool x_tiled = false, bool y_tiled = false, bool swizzle = true, Fp8Room fp8 = {});

std::size_t delta_scratch(int heads, int key_heads, int M); // Bytes.
void launch_delta_batch(hipStream_t s, const Delta& d, const float* qkvz, const float* ab, void* scratch, _Float16* out, int M, int position,
                        bool out_tiled = false);

// out [M][heads][256], gated.
void launch_attention_batch(hipStream_t s, const Attention& a, _Float16* out, int M, bool out_tiled = false);

void launch_router_batch(hipStream_t s, const float* w, const float* x, float* logits, int M, int E, int rows);
// ids [M][top], weights [M][top + 1]
void launch_topk_batch(hipStream_t s, const float* logits, std::int32_t* ids, float* weights, int M, int experts, int top);
struct RouteTile { std::int32_t expert, first, count, pad; };
inline constexpr int kTileRows = 64;
constexpr int max_route_tiles(int M, int top, int experts) { return M * top / kTileRows + experts; }
// Lists the routes of every expert in tiles. counts, if any, gets the routes per expert.
void launch_route_build(hipStream_t s, const std::int32_t* ids, int routes, int experts, std::int32_t* perm, RouteTile* tiles, std::int32_t* n_tiles,
                        std::int32_t* counts);
struct ExpertBatch {
    Experts experts;
    const std::uint64_t* table{}; // Of this layer. Experts outside of VRAM are left out.
    const RouteTile* tiles{};
    const std::int32_t *n_tiles{}, *perm{};
    int max_tiles{}, E{};
};
// hidden: [M * top][ff], scaled by kHiddenScale. rows: [M * top][E]
void launch_expert_batch_up(hipStream_t s, const ExpertBatch& b, const _Float16* x, _Float16* hidden);
void launch_expert_batch_down(hipStream_t s, const ExpertBatch& b, const _Float16* hidden, _Float16* rows);
// y[m] = sum of weights[m][k] * rows[m * top + k] + weights[m][top] * shared[m]
void launch_expert_sum(hipStream_t s, const _Float16* rows, const _Float16* shared, const float* weights, float* y, int M, int E, int top);

} // namespace q35::gpu
