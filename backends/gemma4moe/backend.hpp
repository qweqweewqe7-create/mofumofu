#pragma once
// Gemma 4 26B A4B native RDNA4 engine: public C++ facade (no HIP types).
//
// One GPU holds the embeddings, attention, dense FFN, router, KV and as many routed experts as fit. With the whole
// model resident (RX 9070 XT, 16 GB) every layer runs on the GPU and single-token decode replays a HIP graph. When
// VRAM is short (display card, long context, simulated cap) the experts used least stay in pinned RAM. Every layer still
// runs on the GPU, and an expert moves into the slot of a less used one as soon as a token needs it
// (rdna4/runtime/expert_residency.hpp). Only without enough pinned RAM the cold experts run on the CPU
// (cpu_q4_0.*) in parallel with the GPU's resident experts and dense FFN; the router result crosses PCIe per layer
// that has CPU experts. The default layer placement keeps a fully resident prefix of layers, which decode replays as
// one HIP graph before running the hybrid tail layers eagerly.
#include "loader.hpp"
#include "cpu_q4_0.hpp"
#include <rdna4/engine.hpp>
#include <rdna4/runtime/expert_residency.hpp>
#include <rdna4/sampler.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace g4moe {

struct Options {
    std::string model_path;
    int device = 0;                  // visible HIP ordinal
    unsigned context = 4096, batch = 1024, threads = 12;
    Bytes vram_budget = 0;           // net bytes for this engine; 0 = HIP free VRAM minus kDefaultReserve
    std::size_t max_resident = SIZE_MAX; // cap on VRAM experts (simulated small cards, tests)
    std::size_t host_records = 0;    // copies of experts the pinned RAM has room for, at least those outside VRAM and a few more
    std::string expert_ranking;      // optional ranking file (loader.hpp read_expert_ranking)
    std::string draft_path;          // optional gemma4-assistant MTP GGUF (26B A4B, hidden_out=2816)
    bool graph = true;               // HIP graph replay for single-token decode (whole model, or the GPU prefix)
    bool expert_cache = true;        // experts beyond the VRAM stay in pinned RAM and move in when used (MOFU_G4MOE_CACHE=0: on the CPU)
    bool elastic_kv = true;          // lend unused global KV to cold experts (MOFU_G4MOE_ELASTIC_KV=0 disables)
    bool compact_logits = true;      // GPU-compacted candidate transfer for temp > 0 (MOFU_G4MOE_COMPACT_LOGITS=0 disables)
    std::vector<std::uint32_t> cpu_set; // optional CPU affinity hint (planner format), unused when empty
    std::shared_ptr<const rdna4::AutotuneConfig> autotune; // --autotune / --reproducible; null: the default kernels
};
inline constexpr Bytes kDefaultReserve = 768 * kMiB;

// Cold experts in host RAM plus the CPU executor.
class CpuExperts {
public:
    CpuExperts() = default;
    // Reads every expert with slot -1 from the GGUF into RAM. Experts listed in `pooled` (id = layer * n_expert +
    // expert) go to consecutive [gate_up | down] records in caller memory, which must outlive this object.
    void load(const ModelFile& m, const ExpertPlacement& p, unsigned threads, std::span<const int> pooled = {},
              std::uint8_t* pool = nullptr);
    // Selects the loaded experts that run on the CPU: those with slot -1 in `p`.
    void activate(const ExpertPlacement& p);
    bool empty() const { return bytes_ == 0; }
    Bytes bytes() const { return bytes_; }
    cpu::Isa isa() const { return isa_; }
    bool has_cold(int layer) const { return active_[std::size_t(layer)] != 0; }
    // out[m] = sum over the token's CPU experts (k order) of wts[m][k] * expert(pre2[m]); returns false when none ran.
    // ids / wts come from the GPU router (wts already include the per-expert down scale).
    bool run(int layer, int M, const float* pre2, const int* ids, const float* wts, float* out);
    std::size_t last_routes() const { return jobs_.size(); } // Those that the last run() computed.

private:
    struct Expert {
        std::vector<std::uint8_t> owned; // empty for pooled experts
        const std::uint8_t *gate_up = nullptr, *down = nullptr;
    };
    int embd_ = 0, ff_ = 0, used_ = 0;
    Bytes bytes_ = 0;
    cpu::Isa isa_ = cpu::Isa::Scalar;
    std::vector<std::vector<int>> stored_;         // [layer][expert] -> cold_ entry or -1
    std::vector<std::vector<int>> index_;          // stored_ restricted to the experts that run on the CPU now
    std::vector<int> active_;                      // [layer] experts in index_
    std::vector<std::vector<Expert>> cold_;
    std::unique_ptr<cpu::ThreadPool> pool_;
    std::vector<cpu::Q8Row> x_;
    std::vector<cpu::ExpertJob> jobs_;
    std::vector<float> h_, out_rows_;
    std::vector<cpu::Q8Row> act_;
    std::vector<int> owner_;
};

struct LoadReport {
    MemoryPlan memory;
    std::size_t resident = 0, total = 0;
    Bytes host_expert_bytes = 0;
    // Global KV capacity in tokens. With elastic KV, kv_cap < kv_cap_max while experts borrow the difference; memory
    // and the placement fields describe the current tier (total_vram is the fixed reservation).
    bool elastic_kv = false;
    unsigned kv_cap = 0, kv_cap_max = 0;
    Bytes draft_vram_bytes = 0;
    double seconds = 0;
    std::string device_name, cpu_isa;
    // Expert placement (loader.hpp PlacementPolicy). gpu_prefix_layers = layers in the GPU-only prefix that the
    // single-token decode graph covers (n_layer when every expert is resident, 0 = no prefix graph).
    std::string placement;
    int gpu_full_layers = 0, hybrid_layers = 0, first_cold_layer = 0, gpu_prefix_layers = 0;
};

class Engine {
public:
    virtual ~Engine() = default;
    // Throws std::runtime_error / std::invalid_argument with a readable message before touching VRAM when the
    // plan cannot fit.
    static std::unique_ptr<Engine> create(const Options& o);

    virtual int vocab() const = 0;
    virtual unsigned context() const = 0;
    virtual unsigned batch() const = 0; // Most rows per step, and so the largest image.
    virtual const LoadReport& report() const = 0;
    virtual void reset() = 0;
    // Rewind the logical position after the caller checks that the retained KV slots are intact.
    virtual void rewind(int new_pos) = 0;
    virtual unsigned swa_window() const = 0;
    virtual unsigned swa_ring_cap() const = 0;
    virtual bool can_rewind_draft() const = 0;
    // Runs tokens at positions [pos, pos + n) (chunked by the batch size). The last token's logits go to `logits`
    // (vocab floats, softcapped) and/or its greedy argmax to `argmax` (either may be null). `images` lists the images
    // of the whole sequence; those in the span replace the token embeddings of their cells.
    virtual void forward(const std::int32_t* tokens, int n, int pos, float* logits, std::int32_t* argmax,
                         std::span<const rdna4::ImageInput> images = {}) = 0;
    virtual bool has_compact_decode() const = 0;
    virtual bool forward_compact(std::int32_t token, int pos, const rdna4::SamplerConfig&, rdna4::CompactLogits&) = 0;
    virtual void read_logits(float* logits) = 0;
    // Optional MTP speculative decoding & batch verification (1 <= n <= kMaxDecodeRows).
    virtual bool has_draft() const { return false; }
    virtual Bytes draft_vram_bytes() const { return 0; }
    // `staged`, when set, receives a view of the step's logits (all rows) in pinned host memory. It stays valid
    // until the next engine call.
    virtual std::int32_t draft_step(std::int32_t /*token*/, int /*pos*/, int /*step_idx*/,
                                    std::span<const float>* /*staged*/ = nullptr) { return -1; }
    virtual void verify_batch(const std::int32_t* /*tokens*/, int /*n*/, int /*pos*/,
                              float* /*logits_all*/, std::int32_t* /*argmax_all*/,
                              std::span<const float>* /*staged*/ = nullptr) {}
    virtual void commit_verify(int /*new_kv_max_pos*/, int /*accepted_row*/) {}
    // Routes of steps of up to kMaxDecodeRows rows since the engine was created. Host counters only.
    virtual rdna4::ExpertCacheStats expert_cache_stats() const { return {}; }
};

} // namespace g4moe
