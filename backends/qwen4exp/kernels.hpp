#pragma once
// Decode kernels for the qwen4exp family (Qwen4-35B-A3B, Qwen3.8-Flash-Next) on RDNA4, wave32.
//
// One step runs M tokens at positions pos .. pos + M - 1. Everything a layer remembers sits at its position: attention
// cells, convolution inputs and the inputs of the recurrent update. The recurrent state itself is only written for
// tokens that are certain. A step first replays the tokens the previous step left open and that were kept, so taking
// back a draft needs no copy of the state: the next step just starts at an earlier position.
#include "../gemma4/kernels_fast.hpp"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace qx {
using Act = g4::block_q8_1; // 32 activations: scale, scale * sum, int8

inline constexpr int kMaxRows = 6;      // Tokens of one decode step.
inline constexpr int kMaxTop = 11;     // Experts of a token with the shared one.
inline constexpr int kRing = 16;        // Positions kept by the convolution and replay rings, at least 2 kMaxRows + 3.
inline constexpr int kStreams = 4;      // Hyper-connection streams.
inline constexpr int kState = 128;      // Recurrent state: kState x kState a head.
inline constexpr int kHeadDim = 256, kKvHeads = 2, kRopeDims = 64;
inline constexpr int kIndexHeads = 4, kIndexDim = 128;
inline constexpr int kPool = 4;         // Cells that sparse attention picks together.
inline constexpr int kPicked = 512;     // Pools a token attends to, besides the cells of the unfinished pool.
inline constexpr int kListed = 520;     // Pools in the list of a token: the picked ones, the unfinished one, padding.
inline constexpr int kChunkPools = 8;   // Pools one attention workgroup reads.

// Values that change from step to step. Kernels read them on the device, so a captured graph can be replayed.
struct Step {
    int pos;      // Position of row 0.
    int replay;   // Open tokens before pos to add to the recurrent state first.
    int commit;   // 1: this step's tokens are certain, write the state behind them.
    int tokens[kMaxRows];
    int rope[3 + kMaxRows][3]; // Rotary positions (time, row, column), three rows before pos first.
};

// int8 rows with one FP16 scale for 32 weights: q[rows][k], d[rows][k / 32].
// columns: the 32 weights lie below each other instead, d[rows / 32][k]. Only the `up` matrices of mixers can be like that.
struct Mat8 {
    const int8_t* q = nullptr;
    const uint16_t* d = nullptr;
    int rows = 0;
    bool columns = false;
};
struct Part8 {
    Mat8 w;
    float* y;
};

// Token embeddings (IQ4_NL or IQ4_XS rows in host memory) copied to all streams of x [M][streams][E].
void launch_embed(hipStream_t, const void* table, bool superblocks, const int* tokens, float* x, int streams, int M, int E);

// x += b * 2 sigmoid(inject / 4) unless b is null; n = rms(x) * gamma for each stream, as floats and Q8.
void launch_mix_in(hipStream_t, float* x, const float* b, const float* low, int low_rank, const float* gamma, float* n,
                   Act* q, int M, int E, float eps);
// mixed = mean over the streams of n * sigmoid(up . silu(low / 4)).  low: [M][low_rank + 4]
void launch_mix_out(hipStream_t, const float* low, int low_rank, Mat8 up, const float* n, float* mixed, Act* q, int M, int E);

// Up to three int8 matrices with the same input. y[m][row]
void launch_gemv8(hipStream_t, Part8 a, Part8 b, Part8 c, const Act* x, int M, int K);

// Convolution, recurrent update and output norm of a linear attention layer. One workgroup a head.
struct Linear {
    const float *conv, *shift, *rate, *norm; // [channels][4], [heads], [heads], [128]
    float *state, *ring_in, *ring_gate;      // [heads][128][128], [kRing][channels], [kRing][2 heads]
};
void launch_linear(hipStream_t, const Linear&, const Step*, const float* qkvz, const float* gates, Act* out, int M,
                   int heads, int key_heads, float eps);

// n-gram layer. a: gated value and its norm; b: dilated convolution, added to x.
void launch_ngram_a(hipStream_t, const Step*, const float* x, const float* key, const float* value, const float* norm_key,
                    const float* norm_query, const float* norm_conv, float* gated, float* ring, int M, int E, float eps);
void launch_ngram_b(hipStream_t, const Step*, float* x, const float* gated, const float* ring, const float* conv, int M,
                    int E);

struct Attention {
    const float *q_norm, *k_norm, *index_q_norm, *index_k_norm, *freqs;
    uint16_t *k, *v;            // FP16: [2][cells][256], [2][cells / 4][256][4]
    float *raw, *pooled;        // Index keys: the last ones [kRing][128], means of finished pools [cells / 4][128]
    int cells;
};
// Norms, rotates and stores. qg: [M][heads][2][256] query and gate. On return q holds the rotated queries in FP16, and
// index_q [M][4][128], unless null, is normed and rotated in place. rope: positions of the rows, three rows before them
// included at negative indices. Of the step only pos is used.
void launch_attn_store(hipStream_t, const Attention&, const Step*, const int (*rope)[3], const float* qg, const float* k, const float* v,
                       const float* index_k, float* index_q, uint16_t* q, int M, int heads, float eps);
// Lists the pools each token attends to, [M][kListed]. score: [M][cells / 4 + 1]. cells: cells in use after the step.
void launch_pools(hipStream_t, const Attention&, const Step*, const float* index_q, float* score, int* list, int M, int cells);
// Attention over the listed pools, or over every cell up to each row's own if list is null. The result goes to out, or to
// out16 in FP16 if that is not null. A wave takes `each` chunks. scratch: attn_scratch(M, heads, chunks / each) floats.
std::size_t attn_scratch(int M, int heads, int chunks);
void launch_attn(hipStream_t, const Attention&, const Step*, const uint16_t* q, const int* list, const float* qg, float* scratch, Act* out,
                 std::uint16_t* out16, int M, int heads, int chunks, int each);

// An expert that some tokens of a step picked. Route m * (top + 1) + rank stands for a token and its rank-th expert, rank
// `top` for the shared one.
struct Job {
    int expert; // -1: the shared expert
    int count;
    int route[kMaxRows];
    std::uint64_t record, from; // Where its weights are. from: they still have to be copied to record from there.
    std::uint64_t to;           // Host memory for what is in record now, or 0. May be the same as from: then the two swap places.
};
struct Routes {
    int* ids;       // [M][top]
    float* weights; // [M][top + 1], the last one is the sigmoid of the shared expert's gate
    Job* jobs;      // [M * top + 1], unused ones have count 0
};
// Addresses of all experts, [layer][expert]. The lowest bit marks host memory.
//
// An expert in host memory takes the next slot of a list the host prepared, and the expert that had it goes back to its
// home. launch_experts_up copies the weights there, so that they are read over PCIe only once.
//
// If host memory cannot hold every expert, most are either in VRAM or in host memory. The host copies the experts that will
// leave VRAM next in advance. One that has no such copy yet swaps places with the expert that takes its slot. An entry kAbsent stands for an expert that is in neither. The router asks the
// host to read it from the file and waits. The expert that has to leave VRAM for it then goes to host memory in place of
// one the host listed there, which becomes absent.
struct Spare {
    std::uint64_t slot, home; // home: the table entry of the expert that has the slot now
    std::uint32_t index;      // of that expert in the table
    int layer;                // of that expert. A layer never gives away its own.
};
struct Spares {
    struct Head {
        unsigned taken, count;
    };
    Head* head;
    const Spare* list;
    int* taken_by; // Mapped: the table index of the expert that took the slot. Untouched for the others.
    // Null if host memory holds every expert.
    Head* host_head;
    const Spare* host_list; // Places in host memory. index -1: nobody has it.
    int* moved_to;          // Mapped, for each slot taken by an absent expert: which place its expert went to, -1 for none.
};
inline constexpr std::uint64_t kAbsent = 1;
inline constexpr int kInbox = 128; // Experts the host can hold ready.
// Mapped. The GPU fills in layer, count and expert, then sets asked to a new number. The host answers with addresses and the
// same number.
struct Faults {
    alignas(64) unsigned asked;
    int layer, count, expert[kInbox];
    alignas(64) unsigned answered;
    unsigned failed; // Set by either side. Nobody waits any more until the step is over.
    std::uint64_t address[kInbox];
};
// w: [experts + 1][E] in FP16, the shared expert's gate comes last. counter: one word, zero between calls.
void launch_router(hipStream_t, const std::uint16_t* w, const float* h, float* logits, unsigned* counter, const Routes&,
                   std::uint64_t* table, const Spares&, Faults*, int layer, int M, int E, int experts, int top);
enum class ExpertFormat { Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q2_0, IQ2_S, IQ3_XXS, IQ3_S };
bool expert_format(std::uint32_t ggml_type, ExpertFormat&);
// The routed experts and the shared one. A record is [gate | up | down], in VRAM or mapped host memory.
struct Experts {
    std::size_t up_at, down_at, down_bytes; // Offsets inside a record.
    ExpertFormat gate_up, down;
    Mat8 shared_gate, shared_up, shared_down;
    int ff, top;
};
void launch_experts_up(hipStream_t, const Experts&, const Routes&, const Act* x, Act* act, int M, int E);
void launch_experts_down(hipStream_t, const Experts&, const Routes&, const Act* act, float* out, int M, int E);

// table[index] = address for each entry of a mapped list.
struct Patch {
    std::uint64_t address;
    std::uint32_t index, unused;
};
void launch_patch(hipStream_t, std::uint64_t* table, const Patch* list, int n);

// x[m][c] = token[m] + hidden[m][c]
void launch_draft_join(hipStream_t, const float* token, const float* hidden, float* x, int M, int E);

// The most likely token of each row. broken: some logit is not finite. next, unless null, also gets the tokens.
struct Pick {
    int token, broken;
    float probability;
};
inline constexpr std::size_t kPickScratch = 32; // Bytes a row, zero between calls.
// best, unless null, gets the logits of the tokens. candidates, unless null, is cleared for the next call below.
struct Candidates {
    static constexpr int kMost = 1024;
    unsigned count;
    float tail, cut, unused; // Sum of exp((logit - best) * inverse_temperature) over the tokens below the cut.
    struct {
        int token;
        float logit;
    } entries[kMost]; // In no order. Valid if count <= kMost.
};
void launch_pick(hipStream_t, const float* logits, void* scratch, Pick* out, int* next, float* best, Candidates* candidates, int M, int n);
// Tokens of one row with logit >= best - gap.
void launch_candidates(hipStream_t, const float* logits, const float* best, float gap, float inverse_temperature, Candidates*, int n);
} // namespace qx
