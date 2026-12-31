#pragma once

#include "engine.hpp"
#include "autotuner.hpp"
#include "calibration_v3.hpp"
#include "runtime/decoder_desc.hpp"

#include <array>
#include <map>
#include <optional>
#include <variant>

namespace rdna4 {

// A DFlash-2 drafter of Muse-Glimmer: what it keeps in VRAM and in host memory, without session buffers.
struct MuseDrafterCost {
    bool fitq{};
    unsigned layers{};
    Bytes gpu{}, host{};
};
// Reads the header of a FITQ or GGUF drafter. Throws when it does not belong to the target.
MuseDrafterCost muse_drafter_cost(const std::filesystem::path& drafter, const WeightIndex& target);

struct UserRequest {
    unsigned context = 4096, max_batch = 0, prompt_tokens = 0, max_threads = 0;
    std::optional<unsigned> threads; // Exact override, including SMT workers.
    std::optional<int> primary, secondary; // Unset = automatic; secondary -1 = single.
    std::optional<Placement> placement;
    std::optional<Bytes> gpu_limit, host_limit;
    std::optional<Bytes> pin_limit; // Most RAM for pinned experts. The others stay in ordinary RAM.
    std::map<int, Bytes> dwm_bytes; // Measured local DWM usage by HIP ordinal, when known.
    std::filesystem::path draft_path;
    std::filesystem::path nemo_dflash_path; // NemoChonk: a DFlash-2 drafter folder (draft_path is then its MTP GGUF, if any)
    int draft_topk = 2;
    Bytes draft_bytes{};
    std::optional<MuseDrafterCost> muse_drafter; // Muse: exact cost of draft_path, else draft_bytes counts as VRAM.
    std::optional<double> muse_ratio_small;
    std::string model_hash;
    std::span<const ModelSplitRecord> verified_splits;
    bool reproducible = false, fitq = false;
    AutotuneMode autotune = AutotuneMode::Off; // --autotune: measure kernel candidates at load (opt-in).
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
ModelNeeds needs_qwen35(const WeightIndex&);
ModelNeeds needs_muse(const WeightIndex&);
ModelNeeds needs_nemochonk(const WeightIndex&);
ModelNeeds needs_generic_dense(const WeightIndex&);
// Checks the whole tensor manifest and throws std::invalid_argument if anything differs from the supported file.
ModelNeeds needs_inkling2(const WeightIndex&);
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
    Bytes record_bytes{}; // Of an expert's slot.
    bool hybrid{}; // Not all experts are in VRAM.
    bool cache{};  // Those outside are in pinned RAM and move in when used. Otherwise they run on the CPU.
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

// Qwen3.5 hybrids, dense and routed (backends/qwen35).
struct Qwen35Plan {
    // Contiguous layers. The first GPU has the token embeddings, unless they stay in RAM, and the last the output head.
    struct Rank {
        int gpu{-1};
        unsigned first_layer{}, layers{};
        Bytes dense_bytes{}, kv_bytes{}, state_bytes{}, scratch_bytes{};
        Bytes expert_bytes{}; // Room for experts of these layers.
        Bytes vram_reserve_bytes{};
    };
    std::vector<Rank> ranks; // Primary first.
    bool moe{}, kv_q8{}, host_embedding{};
    unsigned host_layers{}; // The weights and caches of layers [0, host_layers) stay in RAM, where the GPU reads them.
    unsigned layers{}, full_layers{}, context{}, prefill_chunk{};
    // Host memory for experts if some are not in VRAM: pinned, and all of it. The rest stays in the file.
    Bytes expert_bytes{}, host_pinned_bytes{}, host_arena_bytes{}, file_expert_bytes{};
    // One sequence's recurrent state, and its snapshots in RAM.
    Bytes state_bytes{}, checkpoint_bytes{};
    unsigned checkpoint_interval{}, checkpoint_slots{};
};
std::string plan_json(const Qwen35Plan&);

struct MusePlan {
    bool tp2{};
    int dev_small{-1}, dev_large{-1};
    unsigned max_ctx{}, max_batch{};
    double ratio_small{1.0 / 3.0};
    Bytes vram_reserve_large{}, vram_reserve_small{};
    bool fitq{};              // The target is a FITQ checkpoint.
    Bytes draft_vram_bytes{}; // Drafter weights on the large GPU, part of its gpu_weights.
    unsigned fit_ctx{};       // FITQ: longest context, in steps of 256, that this placement holds.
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

// Inkling-2-Mini (backends/inkling2): layers 6..17 run three times per token. One GPU, or layers 0..17 on the first
// and 18..23 with the output matrix on the second.
struct Inkling2Plan {
    struct Rank {
        int gpu{-1};
        unsigned first_layer{}, last_layer{}; // Physical layers [first, last).
        bool output{};                        // Computes the logits.
        // Bit i: every expert of layer i stays in VRAM. The layers of cached_layers share the slots below, which follow
        // the experts in use. Any other expert runs on the CPU, or is copied over for a prompt.
        std::uint32_t pinned_layers{}, cached_layers{};
        unsigned nvfp4_slots{}, q8_slots{};   // Slots of 4,478,976 and 8,460,288 bytes.
        Bytes fixed_bytes{}, pinned_bytes{}, cache_bytes{};
        Bytes kv_bytes{}, conv_bytes{}, scratch_bytes{};
        Bytes vram_reserve{};
    };
    std::vector<Rank> ranks;
    unsigned max_ctx{}, max_batch{};
    unsigned ring_cells{};          // Cells of a sliding-window layer's KV ring.
    bool kv_q8{true};               // Keys and values in Q8_0 instead of FP16 (MOFU_INKLING_KV_Q8).
    unsigned vocab{}, padded_vocab{}; // The head computes `vocab` rows; the matrix has padded_vocab.
    Bytes host_expert_bytes{};      // Experts of every layer that is not pinned. They stay in RAM.
    Bytes staging_bytes{};          // Pinned, in two buffers.
    bool gpu_cache{};               // Experts outside VRAM are in pinned RAM and move in when used, instead of running on the CPU.
    unsigned nvfp4_records{}, q8_records{}; // Experts of each size in that RAM. Some are also in VRAM, to move out without a copy.
};

// The planner prices Muse FITQ targets and drafters. The GPU engine has no FITQ kernels for Muse yet and refuses them.
inline constexpr const char* muse_fitq_plan_only =
    "this build reads and plans Muse-Glimmer FITQ files (--plan-only) but cannot run them yet; use the GGUF model and drafter";

// The original capacity-only API and backend load signature stay source-compatible.
struct PlacementPlan : ExecutionPlan {
    CpuPlan cpu;
    PlacementBudget budget;
    ModelNeeds needs;
    std::variant<std::monostate, GemmaPlan, DeepSeekPlan, Qwen4ExpPlan, GemmaMoePlan, MusePlan, NemoChonkPlan,
                 GenericDensePlan, Inkling2Plan, Qwen35Plan> backend;
    bool runnable{}; // The estimated allocation fits and has a supported runtime path.
    bool crowds_others{}; // It fits only without the VRAM that other programs use now.
    AutotuneMode autotune{AutotuneMode::Off};
    std::vector<TensorTypeCount> tensor_types; // What the file holds, which its name may not say.
    std::string tensor_signature;
    std::vector<std::string> rationale;
};

std::vector<int> recommended_gpu_order(const HardwareProfile&, const CalibrationProfile* = nullptr);
PlacementPlan make_plan(const HardwareProfile&, const CalibrationProfile*, const WeightIndex&,
                        const UserRequest&);
// The JSON printed by --plan-only.
std::string plan_json(const PlacementPlan&, const HardwareProfile&, bool calibrated, double calibration_ms);

namespace detail {
// Classify the routed expert banks from the index. Shared experts remain dense.
void count_expert_tensor(ModelNeeds&, const Tensor&, unsigned experts_per_layer);
bool gemma_a4b(const ModelSpec&);
std::array<Bytes, 2> gemma_weights(const WeightIndex&, const GemmaPlan&);
std::array<Bytes, 2> gemma_kv(const WeightIndex&, const GemmaPlan&);
Bytes gemma_scratch(const GemmaPlan&, unsigned rank);
bool inkling2_kv_q8(); // MOFU_INKLING_KV_Q8: unset or 1 for Q8_0, 0 for FP16.
Bytes inkling2_kv_cell(bool q8); // Keys and values of one token in one layer visit.
}
} // namespace rdna4
