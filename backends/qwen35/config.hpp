#pragma once
// Shape and tensor manifest of the qwen35 (dense) and qwen35moe (routed) hybrids. Host only, no HIP.
//
// A block is x += mixer(rms(x)); x += ffn(rms(x)). The mixer is a gated delta net (GDN: a linear-attention state with a
// 4-tap convolution in front) or, usually every fourth block, gated full attention. The ffn is a SwiGLU, or the top-k
// routed SwiGLU experts plus one shared expert behind a sigmoid gate.
// Reference: llama.cpp src/models/qwen35.cpp and qwen35moe.cpp.
#include <rdna4/engine.hpp>
#include <rdna4/kernels/quant.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace q35 {
using rdna4::Bytes;
using rdna4::kernels::QType;
using rdna4::kernels::slices_only;

struct Config {
    bool moe{}, tied{};                  // tied: no output.weight, token_embd.weight is the head.
    int blocks{}, layers{}, nextn{};     // blocks = layers + nextn.
    int E{}, vocab{}, context{};
    int heads{}, kv_heads{}, head_dim{}; // Full attention.
    int value_heads{}, key_heads{}, state_dim{}, inner{}, conv{}; // GDN. Value head h reads key head h % key_heads.
    int ff{};                            // Dense blocks.
    int experts{}, top{}, expert_ff{}, shared_ff{};
    float eps{}, rope_base{};
    int rope_dims{};
    std::array<int, 4> rope_sections{};
    std::vector<std::uint8_t> recurrent; // Per block: GDN or full attention.
    bool draft{};                        // The file holds the tensors of the NextN block behind the layers.

    int channels() const { return 2 * key_heads * state_dim + inner; } // Q, K, V slabs of a GDN projection.
    int full_layers() const;             // Without the draft block.
    int recurrent_layers() const { return layers - full_layers(); }
    // One sequence, one GDN block: the FP32 state and the convolution history.
    Bytes state_bytes_per_layer() const;
    // One full-attention block.
    Bytes kv_bytes_per_token(bool q8) const;
};

// Rows [first, first + rows) of a tensor. In an expert bank, slab e starts `stride` rows after slab e - 1.
struct View {
    const rdna4::Tensor* tensor{};
    int cols{}, rows{}, first{}, stride{};
    explicit operator bool() const { return tensor != nullptr; }
    QType type() const { return static_cast<QType>(tensor->type); }
    std::size_t row_bytes() const { return rdna4::kernels::row_bytes(type(), cols); }
    Bytes offset(int slab, int row) const {
        return tensor->offset + (Bytes(slab) * Bytes(stride) + Bytes(first) + Bytes(row)) * row_bytes();
    }
    View part(int begin, int count) const { return {tensor, cols, count, first + begin, stride}; }
};

struct Block {
    bool recurrent{};
    View mixer_norm, ffn_norm, out;
    View qkv, gate, beta, alpha, conv, dt, decay, state_norm; // GDN.
    View q, k, v, q_norm, k_norm;                             // Full attention. q interleaves query and gate per head.
    View ffn_gate, ffn_up, ffn_down;
    View router, expert_gate, expert_up, expert_down, shared_router, shared_gate, shared_up, shared_down;
    View eh_proj, embed_norm, hidden_norm, embed, head_norm, head; // Draft block. The last three are optional.
    Bytes bytes{}, expert_bytes{};       // All tensors, and the routed banks among them.
};

// Views point into the index, which has to outlive them.
struct Manifest {
    Config config;
    View embed, norm, head;              // head aliases embed when tied.
    std::vector<Block> blocks;
    Bytes expert_bytes() const;          // Without the draft block.
    Bytes draft_bytes() const;
};

// A routed expert as a GPU stores it: gate, up and down projection.
struct Record {
    Bytes up_at{}, down_at{}, bytes{};
};
Record expert_record(const Block&, const Config&);

// Scratch memory of one GPU, by buffer. A single token has its own, small ones.
struct Work {
    enum Buffer {
        Counters, OneNorm, OneIn, OneGates, OneMixed, OneQuery, Partial, OneHidden, OneRows, OneOut, RouteLogits, Picks, RouteWeights,
        Logits, BestParts, Best, Found,             // One token.
        X, Wide, Norm,                              // [chunk][E]: the residual stream, a second one in FP32, its norm in FP16.
        In, Gates, Mixed, Update, Out,              // [batch]: the mixers. Update holds what lies between In and Mixed.
        Hidden, Both,                               // [chunk]: SwiGLU blocks. Both only if gate and up differ in format.
        BatchLogits, Ids, BatchWeights, Perm, Tiles, TileCount, Rows, SharedHidden, Shared, // [chunk]: the experts.
        Fp8,                                        // [chunk]: the input of a product in FP8, unless MOFU_QWEN35_FP8=0.
        Stage, Count
    };
    std::array<Bytes, Count> at{}, size{};
    Bytes total{};
};
inline constexpr int kAttentionParts = 128;       // Of the attention of one token.
inline constexpr Bytes kExpertStage = 128u << 20; // Experts on their way through VRAM, in two halves.
// Mixers take fewer tokens at once than experts, which gain from large groups.
constexpr int mixer_batch(bool moe, int chunk) { return moe && chunk > 512 ? 512 : chunk; }
// FP8 E4M3 inputs of the prefill products: 128 rows x 256 columns of codes, then 128 FP32 scales.
inline constexpr Bytes kFp8TileBytes = 4 * 128 * 64 + 128 * 4;
constexpr Bytes fp8_bytes(int M, int cols) {
    if (M <= 0 || cols <= 0) return 0;
    return ((Bytes(M) + 127u) / 128u) * Bytes(cols / 256) * kFp8TileBytes;
}
bool fp8_prefill(); // MOFU_QWEN35_FP8, on by default.
Work lay_out_work(const Manifest&, int chunk, Bytes stage);
// The same, with the tables and the padding of the other allocations.
Bytes scratch_bytes(const Manifest&, int chunk, Bytes stage);

bool supported_type(std::uint32_t ggml_type);

// Checks every key, tensor name, shape, type and byte count. Throws std::runtime_error naming the first problem.
Manifest read_manifest(const rdna4::WeightIndex&);
} // namespace q35
