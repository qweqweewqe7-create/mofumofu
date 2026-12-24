#pragma once

#include "cpu_experts_avx512.hpp"
#include "cpu_experts_isa.hpp"
#include "cpu_pool.hpp"
#include "gguf.hpp"
#include "model_config.hpp"

#include <array>
#include <span>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

struct ExpertMatRef {
    const GgufTensorInfo* tensor = nullptr;
    const uint8_t* mapped_base = nullptr; // non-null in zero-copy mmap mode
    GgmlType type = GgmlType::UNKNOWN;
    size_t rows = 0;
    size_t cols = 0;
    size_t row_bytes = 0;
    size_t expert_bytes = 0;
};

struct LayerExpertsMeta {
    ExpertMatRef gate; // [FF, D] per expert
    ExpertMatRef up;   // [FF, D] per expert
    ExpertMatRef down; // [D, FF] per expert
};

struct CpuExpertsOptions {
    int num_threads = 12;
    // true: zero-copy read-only mmap/MapViewOfFile directly from GGUF shards (instant startup, OS page cache).
    bool mmap_experts = true;
    // Used only when mmap_experts=false:
    bool lazy_load = true;
    size_t lazy_cache_mb = 4096;
    // Kernel table (cpu_experts_isa.hpp). Auto = best supported; MOFU_CPU_ISA overrides; a request the CPU
    // cannot run falls back below it. Every table computes the same Q8_K integer sums.
    CpuExpertIsa isa = CpuExpertIsa::Auto;
    // Contract fields (defaults = current behavior). Not consumed yet: Dsv41Engine::init rejects
    // non-default values so a caller cannot silently get the default path.
    std::vector<uint32_t> cpu_set;   // logical CPUs for the pool; empty = CpuPool affinity rules
    int pin = -1;                    // -1 = CpuPool default pinning
    int spin_us = -1;                // -1 = CpuPool default spin before sleeping
};

inline constexpr int kMaxTokenBatch = 16;

struct CpuExpertInput {
    const float* x;
    float* out;
    std::array<int32_t, 16> ids;
    std::array<float, 16> weights;
    int count = 0;
    // eval_prefill only (Windows DSV41_WIN_PF_X_TRANSPORT): hidden_size / 256 Q8_K blocks of x, bitwise equal to
    // quantize_row_q8_k(x) (64-byte aligned). When set, the AVX-512 path uses them instead of quantizing x, and x
    // may be nullptr (needs prefill_q8k_input()).
    const BlockQ8K* xq = nullptr;
};

struct ExpertBatchStats {
    size_t experts = 0;
    size_t routes = 0;
    uint64_t weight_bytes = 0;
};

class CpuExperts {
public:
    CpuExperts() = default;
    ~CpuExperts();

    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;

    bool init(GgufModel& model, const DeepSeekV41Config& cfg,
              const CpuExpertsOptions& opts, std::string* err = nullptr);

    // Evaluates routed experts idx[0..k-1] with weights w[0..k-1] on input x[D],
    // writing weighted sum into out[D] (overwrites out).
    bool eval_routed_experts(uint32_t layer, const float* x, const int32_t* idx,
                             const float* w, int k, float* out, std::string* err = nullptr);

    bool eval_batch(uint32_t layer, std::span<const CpuExpertInput> inputs,
                    int& unique_experts, std::string* err = nullptr);

    bool eval_prefill(uint32_t layer, std::span<const CpuExpertInput> inputs,
                      ExpertBatchStats& stats, std::string* err = nullptr);

    // Zero-copy mmap mode only: where the [gate, up, down] bytes of one expert live in the GGUF.
    bool expert_slices(uint32_t layer, uint32_t exp_id, const GgufTensorInfo* t[3],
                       uint64_t off[3], size_t n[3]) const;

    // mmap or preloaded mode: host pointers to the [gate, up, down] bytes of one expert.
    bool expert_host_ptrs(uint32_t layer, uint32_t exp_id, const uint8_t* ptr[3], size_t n[3]) const;

    // Optional CPU-readable contiguous [gate|up|down] host pool (indexed by layer * n_experts + exp_id).
    // Entries may be HIP-registered or ordinary private RAM.
    // Presence does not imply DMA eligibility.
    // Non-owning; immutable after publication.
    // When non-null for an expert, CPU evaluation reads directly from that RAM copy.
    void set_pinned_pool(const uint8_t* const* ptrs, uint32_t layers, uint32_t experts) {
        pinned_exp_ptrs_ = ptrs;
        pinned_layers_ = layers;
        pinned_experts_ = experts;
    }

    CpuPool* pool() const { return pool_.get(); }
    // eval_prefill reads only the Q8_K rows of x (every kernel table), so CpuExpertInput::xq can replace x.
    bool prefill_q8k_input() const { return k_ != nullptr; }
    // The kernel table chosen at init.
    const CpuExpertKernels& kernels() const { return *k_; }

    bool is_lazy() const { return opts_.lazy_load; }
    uint64_t total_ram_bytes() const { return preloaded_bytes_; }
    uint64_t cache_hits() const { return cache_hits_; }
    uint64_t cache_misses() const { return cache_misses_; }

private:
    struct CachedExpert {
        uint8_t* buf = nullptr; // [gate | up | down]
        size_t bytes = 0;
    };

    const uint8_t* get_expert_bytes(uint32_t layer, uint32_t exp_id,
                                    const uint8_t*& gate_p, const uint8_t*& up_p,
                                    const uint8_t*& down_p, std::string* err);

    const GgufModel* model_ = nullptr;
    const DeepSeekV41Config* cfg_ = nullptr;
    CpuExpertsOptions opts_ {};
    std::vector<LayerExpertsMeta> layers_;
    std::unique_ptr<CpuPool> pool_;

    // Preloaded mode: one contiguous aligned buffer per layer [n_experts * (gate+up+down)]
    std::vector<uint8_t*> layer_ram_;
    uint64_t preloaded_bytes_ = 0;
    const uint8_t* const* pinned_exp_ptrs_ = nullptr;
    uint32_t pinned_layers_ = 0;
    uint32_t pinned_experts_ = 0;

    // Lazy mode: LRU cache keyed by (layer << 16 | exp_id)
    std::list<uint32_t> lru_order_;
    std::unordered_map<uint32_t, std::pair<CachedExpert, std::list<uint32_t>::iterator>> lru_map_;
    size_t lru_bytes_ = 0;
    size_t lru_cap_bytes_ = 0;
    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;

    // Scratch buffers (reused across layers to avoid per-layer allocations)
    std::vector<float> scratch_h_; // [k * FF]
    std::vector<float> scratch_y_; // [k * D]
    std::vector<BlockQ8K> scratch_x_q8_; // [D / 256]
    std::vector<BlockQ8K> scratch_h_q8_; // [k * (FF / 256)]
    std::vector<BlockQ8K> batch_x_q8_, batch_h_q8_;
    std::vector<float> batch_h_, batch_y_;
    std::vector<BlockQ8K> prefill_x_q8_, prefill_group_x_, prefill_group_h_;
    std::unique_ptr<float[]> prefill_tiles_; // shared by the sequential gate/up and down phases
    size_t prefill_tile_floats_ = 0;
    std::vector<float> prefill_y_;
    const CpuExpertKernels* k_ = nullptr;  // set once in init; never null afterwards
};

} // namespace dsv41
