#pragma once
// HIP kernels of Inkling-2-Mini for RDNA 4 (wave32). Shapes are those of the released model.
//
// kernels.hip   the state of a token (depth mixing, controllers, convolutions), attention and decode
// prefill.hip   matrix products of many tokens with WMMA, grouped experts and attention
#include "config.hpp"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace rdna4::inkling2::gpu {

inline constexpr int kHidden = 2304, kFf = 1152, kHeads = 24, kKvHeads = 8, kHeadDim = 128, kExperts = 128, kActive = 8;
inline constexpr int kQ = kHeads * kHeadDim, kKv = kKvHeads * kHeadDim, kRelDim = 16, kRel = kHeads * kRelDim;
inline constexpr int kRelExtent = 1024, kRank = 64, kTaps = 4;
inline constexpr int kHistory = 8;    // Rows of a convolution ring; a token reads the last three.
inline constexpr int kMaxSplits = 128; // Parts of one decode attention.

// Both matrices of an expert in the memory of this GPU, null if they are elsewhere.
struct ExpertRef {
    const std::uint8_t* gate_up{};
    const std::uint8_t* down{};
};

// Attention over depth. All rows are [tokens][hidden] and already divided by their RMS, except x.
struct Depth {
    const float* blocks[4]{};
    int count{};
};
struct Controls { // Weights of the three (Q, K, V) or one (FFN) controllers.
    const float *down[3]{}, *forget[3]{}, *gain[3]{};
};

struct ControlScratch { // Between the two launches of a controller in decode.
    float *mixed{}, *message{}, *out{}, *rank{};
    std::uint32_t* counter{}; // Zero.
};

// One step of the residual state for M tokens, one workgroup per token and output:
//   z    = the routed experts (routes + route_w) or `z`, or nothing
//   x    = base + conv(z), stored in x_out and, divided by its RMS, in norm_out
//   out  = norm(control(mix(blocks, x, query), message)) per output
struct StateArgs {
    // Decode: rows of the eight routed experts. Bit k of cold: row k is in routes_host.
    const float *routes{}, *routes_host{}, *route_w{};
    std::uint32_t cold{};
    const float* z{};          // [M][hidden]
    const float* conv{};       // [hidden][4], the oldest input first
    float* history{};          // [kHistory][hidden], by position; written here only if M == 1
    const float* base{};
    float *x_out{}, *norm_out{};
    Depth depth;
    const float* query[3]{};   // Null: no output.
    const float* bank{};       // State of the previous pass, null in the first one.
    const float* bank_out{};
    const float* message[3]{}; // Their queries.
    Controls control;
    ControlScratch control_scratch[3];
    const float* norm[3]{};
    float* out[3]{};           // FP32
    _Float16* out16[3]{};
    // Prefill computes the controllers as matrix products: the mixed states and messages, and [M][2 * hidden] inputs.
    float *mixed[3]{}, *messages[3]{};
    _Float16* joined[3]{};
    int outputs{};
    int position{};            // Of the first token.
};
void launch_state(hipStream_t s, const StateArgs& a, int M);

// z[m] = sum of weight * routes, for all M tokens. The same order of operations as in launch_state.
void launch_reduce_routes(hipStream_t s, const float* routes, const float* weights, float* z, int M);

struct HistoryCopy { const float* src{}; float* ring{}; int channels{}; };
void launch_save_history(hipStream_t s, const HistoryCopy (&copies)[4], int count, int M, int position);

// ---- Decode ----

enum WeightType : int { kWeightQ8 = 0, kWeightBf16 = 1 };
struct GemvPart { const std::uint8_t* w{}; const float* x{}; float* y{}; int rows{}; int type{}; };
inline constexpr int kGemvParts = 8;
// y = W x for matrices of the same width, 2304 or 3072.
void launch_gemv(hipStream_t s, const GemvPart* parts, int count, int cols);
// The output matrix, with cap * tanh(y / cap).
void launch_head(hipStream_t s, const std::uint8_t* w, const float* x, float* logits, int rows, float cap);
struct Best { std::int32_t id; float logit; std::uint32_t bad; };
void launch_argmax(hipStream_t s, const float* logits, int rows, Best* scratch, Best* out); // scratch: 256 entries
// Copies candidates within `gap` of the best logit: count, then pairs of ID and logit. count > capacity: overflow.
void launch_candidates(hipStream_t s, const float* logits, int rows, const Best* best, float gap, std::uint32_t* counter,
                       std::int32_t* out, int capacity);

struct KvArgs {
    float* q{};                                // [M][3072], replaced by the clipped and scaled query
    float* rel{};                              // [M][384], the same
    const float *k{}, *v{};                    // [M][1024]
    const float *k_taps{}, *v_taps{};          // [M][32], full layers only
    const float *k_conv{}, *v_conv{};          // [1024][4]
    float *k_history{}, *v_history{};          // [kHistory][1024]
    const float *q_clip{}, *rel_clip{};
    void *k_cache{}, *v_cache{};               // [8][cells][128], FP16 or Q8_0
    bool q8{};
    int cells{}, position{};
    float eps{}, limit{}, rel_limit{}, tau_alpha{}, tau_floor{}; // tau_alpha 0: no tau
};
void launch_kv(hipStream_t s, const KvArgs& a, int M);

struct AttentionArgs {
    const float *q{}, *rel{}, *sinks{}, *gate{};
    const float* rel_bias{};                   // [1024][16], by distance
    const void *k_cache{}, *v_cache{};
    bool q8{};
    int cells{}, position{}, window{};         // window 0: the whole context
};
// One token. partial: [kMaxSplits][24][130] floats, counters: [8], zero.
void launch_attention(hipStream_t s, const AttentionArgs& a, float* partial, std::uint32_t* counters, float* out);

// Router of one token: IDs and weights. With `host`, the IDs and x also go to host memory, then the flag to `sequence`.
struct RouteHost { float x[kHidden]; std::int32_t ids[kActive]; std::uint32_t sequence; };
void launch_route(hipStream_t s, const float* w, const float* bias, const float* x, float* logits, std::uint32_t* counter,
                  std::int32_t* ids, float* weights, float scale, RouteHost* host, std::uint32_t sequence);

struct ExpertArgs {
    const ExpertRef* refs{};  // [128]
    const std::int32_t* ids{};
    const float *gate_up_scale{}, *down_scale{}; // [128] by expert ID, null for Q8_0
    bool nvfp4{};
};
void launch_expert_up(hipStream_t s, const ExpertArgs& a, const float* x, float* hidden);     // hidden: [8][1152]
void launch_expert_down(hipStream_t s, const ExpertArgs& a, const float* hidden, float* out); // out: [8][2304]

void launch_fill(hipStream_t s, float* dst, std::size_t floats);

// ---- Prefill ----

enum class Packed : int { Nvfp4, Q8_0, Bf16, F32 };
struct GemmPart {
    const std::uint8_t* w{};
    const _Float16* x{};
    void* y{};
    int rows{};      // Of W, so columns of Y.
    bool half{};     // y in FP16
};
inline constexpr int kGemmParts = 8;
// Y[M][rows] = X[M][cols] * W^T. cols is a multiple of 32, or 16.
void launch_gemm(hipStream_t s, Packed type, const GemmPart* parts, int count, int M, int cols);

// Exact FP32 router for M tokens, then the choice of the experts.
void launch_router_batch(hipStream_t s, const float* w, const float* x, float* logits, int M);
void launch_topk_batch(hipStream_t s, const float* logits, const float* bias, float scale, std::int32_t* ids, float* weights, int M);

struct RouteTile { std::int32_t expert, first, count, pad; };
inline constexpr int kTileRows = 64;
constexpr int max_route_tiles(int M) { return M * kActive / kTileRows + kExperts; }
// Lists the routes of every expert in tiles. counts, if any, gets the routes per expert.
void launch_route_build(hipStream_t s, const std::int32_t* ids, int M, std::int32_t* perm, RouteTile* tiles,
                        std::int32_t* n_tiles, std::int32_t* counts);
// hidden: [M * 8][1152] in FP16, out: [M * 8][2304]. Only the experts in refs run.
void launch_expert_batch_up(hipStream_t s, const ExpertArgs& a, const RouteTile* tiles, const std::int32_t* n_tiles,
                            const std::int32_t* perm, const _Float16* x, _Float16* hidden, int M);
void launch_expert_batch_down(hipStream_t s, const ExpertArgs& a, const RouteTile* tiles, const std::int32_t* n_tiles,
                              const std::int32_t* perm, const _Float16* hidden, float* out, int M);

// out[m] = norm(mixed - tanh(forget) * mixed + tanh(gain) * message)
struct ControlOut {
    const float *mixed{}, *message{}, *forget{}, *gain{}, *norm{};
    float* out{};
    _Float16* out16{};
};
void launch_control(hipStream_t s, const ControlOut (&parts)[3], int count, int M);

void launch_to_half(hipStream_t s, const float* src, _Float16* dst, std::size_t n);
// bias: [M * 24][1024] from launch_gemm(rel, rel_bias). out: [M][3072] in FP16, gated.
void launch_attention_batch(hipStream_t s, const AttentionArgs& a, const float* bias, _Float16* out, int M);

} // namespace rdna4::inkling2::gpu
