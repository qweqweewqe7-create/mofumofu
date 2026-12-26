#pragma once

#include "engine.hpp"
#include "calibration_v3.hpp"
#include "runtime/decoder_desc.hpp"

#include <array>
#include <map>
#include <optional>
#include <variant>

namespace rdna4 {

struct UserRequest {
    unsigned context = 4096, max_batch = 0, prompt_tokens = 0, max_threads = 0;
    std::optional<unsigned> threads; // Exact override, including SMT workers.
    std::optional<int> primary, secondary; // Unset = automatic; secondary -1 = single.
    std::optional<Placement> placement;
    std::optional<Bytes> gpu_limit, host_limit;
    std::map<int, Bytes> dwm_bytes; // Measured local DWM usage by HIP ordinal, when known.
    std::filesystem::path draft_path;
    int draft_topk = 2;
    Bytes draft_bytes{};
    std::optional<double> muse_ratio_small;
    std::string model_hash;
    std::span<const ModelSplitRecord> verified_splits;
    bool reproducible = false, fitq = false;
    bool images = false; // An image encoder is loaded beside the model.
    int gemma_ff0_blocks{-1}, gemma_vocab0{-1}, gemma_swa_kv0{-1}, gemma_glb_kv0{-1};
};

struct ModelNeeds {
    Bytes dense{}, experts{}, per_expert{}, kv_per_token{}, scratch_per_batch_token{}, fixed_scratch{};
    unsigned layers{}, experts_per_layer{}, active{};
    Bytes mapped{}, max_expert{};
    std::array<Bytes, 8> expert_format_bytes{}; // Same order as CpuRate::expert_gbs.
};

ModelNeeds needs_gemma(const WeightIndex&);
ModelNeeds needs_deepseek(const WeightIndex&);
ModelNeeds needs_qwen4exp(const WeightIndex&);
ModelNeeds needs_muse(const WeightIndex&);
ModelNeeds needs_nemochonk(const WeightIndex&);
ModelNeeds needs_generic_dense(const WeightIndex&);
// Descriptor of a llama / qwen2 / qwen3 / mistral index (throws std::invalid_argument when unsupported).
runtime::DenseDecoderDesc dense_desc(const WeightIndex&);

struct PlacementBudget {
    // All GPU vectors share gpu_ids ordering (Gemma: small first; MoE: primary first).
    std::vector<int> gpu_ids;
    std::vector<Bytes> gpu_available, gpu_weights, gpu_kv, gpu_scratch, gpu_reserve;
    Bytes host_weights{}, host_pinned{}, host_reserve{}, host_mapped{};
};

struct CpuPlan {
    CpuIsa isa{CpuIsa::Scalar};
    std::vector<std::uint32_t> cpu_set; // Group in upper 16 bits, logical processor in lower 16.
    unsigned threads{};
    int spin_us{-1};
};

struct GemmaPlan {
    enum Mode { Single, Tp2 };
    Mode mode{Single};
    int dev_small{-1}, dev_large{-1};
    unsigned max_ctx{}, max_batch{};
    int ff0_blocks{-1}, vocab0{-1}, swa_kv0{-1}, glb_kv0{-1};
    int pp_overlap{-1}, pp_chunks{-1}, fp8x{-1};
    std::filesystem::path draft_path;
    int draft_topk{2};
};

// Gemma 4 26B A4B MoE (backends/gemma4moe): one GPU, all experts resident when they fit, otherwise the
// cold experts stay in host RAM and run on the CPU (hybrid).
struct GemmaMoePlan {
    int gpu{-1};
    unsigned max_ctx{}, max_batch{};
    std::size_t resident_experts{}, total_experts{};
    Bytes vram_budget{}, expert_vram_bytes{}, expert_host_bytes{};
    Bytes draft_vram_bytes{};
    bool hybrid{};
};

struct DeepSeekPlan {
    std::vector<int> gpu_ids;
    std::vector<std::size_t> reserve_mb;
    int dual_mode{}; // 0 = single (Auto), 1 = Expert
    std::filesystem::path expert_profile;
    bool vram_dynamic{true}, lane_chain{}, fast_decode{true}, warm{true};
    int offload_now{4};
    unsigned prefill_capacity{}, max_context{};
    Placement placement_publish{Placement::Async};
    std::optional<Bytes> ram_tier_bytes;
    int ram_tier_lock{}; // Off
};

// Qwen3.8-Flash-Next and Qwen4-35B-A3B (backends/qwen4exp).
struct Qwen4ExpPlan {
    int gpu{-1};
    unsigned context{}, prefill_chunk{};
    bool kv_q8{}; // Keys and values in Q8_0 instead of FP16.
    Bytes vram_reserve_bytes{}, expert_cache_bytes{};
    // Host memory for experts, pinned and all of it. Experts without room there and in VRAM stay in the file.
    Bytes host_pinned_bytes{}, host_arena_bytes{};
    int second_gpu{-1}; // Holds experts too, if --secondary asked for it.
    Bytes second_reserve_bytes{}, second_expert_bytes{};
};

struct MusePlan {
    bool tp2{};
    int dev_small{-1}, dev_large{-1};
    unsigned max_ctx{}, max_batch{};
    double ratio_small{1.0 / 3.0};
    Bytes vram_reserve_large{}, vram_reserve_small{};
};

struct NemoChonkPlan {
    std::vector<int> gpu_ids;
    unsigned max_ctx{}, max_batch{};
    Bytes vram_reserve_primary{}, vram_reserve_secondary{};
    Bytes expert_cache_primary{}, expert_cache_secondary{};
    Bytes expert_pin_bytes{}; // RAM for pinned copies of experts, which a GPU reads without staging
};

// Standard dense decoders (backends/generic): single GPU or asymmetric TP2 (rank 0 = small GPU).
struct GenericDensePlan {
    bool tp2{}, host_embd{}; // host_embd: token_embd stays in host RAM, one row staged per token
    int dev_small{-1}, dev_large{-1};
    unsigned max_ctx{}, max_batch{};
    double ratio_small{1.0};
    Bytes vram_reserve_large{}, vram_reserve_small{};
};

// The original capacity-only API and backend load signature stay source-compatible.
struct PlacementPlan : ExecutionPlan {
    CpuPlan cpu;
    PlacementBudget budget;
    ModelNeeds needs;
    std::variant<std::monostate, GemmaPlan, DeepSeekPlan, Qwen4ExpPlan, GemmaMoePlan, MusePlan, NemoChonkPlan,
                 GenericDensePlan> backend;
    bool runnable{}; // The estimated allocation fits and has a supported runtime path.
    std::vector<std::string> rationale;
};

std::vector<int> recommended_gpu_order(const HardwareProfile&, const CalibrationProfile* = nullptr);
PlacementPlan make_plan(const HardwareProfile&, const CalibrationProfile*, const WeightIndex&,
                        const UserRequest&);

namespace detail {
// Classify the routed expert banks from the index. Shared experts remain dense.
void count_expert_tensor(ModelNeeds&, const Tensor&, unsigned experts_per_layer);
bool gemma_a4b(const ModelSpec&);
std::array<Bytes, 2> gemma_weights(const WeightIndex&, const GemmaPlan&);
std::array<Bytes, 2> gemma_kv(const WeightIndex&, const GemmaPlan&);
Bytes gemma_scratch(const GemmaPlan&, unsigned rank);
}
} // namespace rdna4
