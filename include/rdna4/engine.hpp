#pragma once
#include "hardware.hpp"
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4 {
struct CompactLogits;
struct SamplerConfig;
class Sampler;
namespace fitq { class File; }

struct ModelSpec {
    std::string architecture;
    std::uint32_t layers{}, hidden{}, experts{}, active{}, nextn{};
};
struct Tensor {
    std::string name;
    std::uint32_t type{}, shard{};
    std::vector<Bytes> dimensions;
    Bytes offset{}, bytes{};
};
struct WeightIndex {
    ModelSpec model;
    std::vector<std::filesystem::path> files;
    std::vector<Tensor> tensors;
    Bytes bytes{};
    std::map<std::string, double> metadata; // Scalar numeric GGUF metadata of the first shard.
    Bytes file_bytes{}; // Sum of shard sizes, including GGUF headers and padding.
    std::map<std::string, std::vector<double>> arrays; // Numeric arrays of the first shard with up to 4096 entries.
    std::shared_ptr<const fitq::File> fitq; // Set for a FITQ checkpoint: its header and part directory.
};
inline constexpr std::uint32_t fitq_tensor_type = UINT32_MAX; // Tensor::type of the FITQ storage kinds.
// First GGUF shard, *.fitq file or folder with one *.fitq file.
WeightIndex inspect(const std::filesystem::path& first);
std::string_view identify(const ModelSpec& model);
// Error text for a model without a backend: what the file is and what runs instead.
std::string unsupported_model(const ModelSpec& model);
// Models of backends/qwen4exp.
inline bool qwen4exp_family(std::string_view family) { return family == "qwen3.8-flash-next" || family == "qwen4-35b-a3b"; }
// Models of backends/qwen35: the hybrids of linear and full attention, any size, dense and with routed experts.
inline bool qwen35_family(std::string_view family) { return family == "qwen35" || family == "qwen35moe"; }
// Error text where a build without the GPU part of that backend is asked to run one.
std::string qwen35_unavailable(const ModelSpec& model);
// Longest session context in tokens. Every backend takes 256K. Beyond that, up to 1M, the backend has to be one whose cell
// arithmetic is known to hold there, and the context_length in the GGUF has to cover it.
inline constexpr unsigned base_context = 262144, longest_context = 1048576;
unsigned max_context(const WeightIndex& index);
// The longest one worth offering: also not above the context_length in the GGUF, where max_context() lets --ctx go further.
unsigned trained_context(const WeightIndex& index);
// Error text for a context above max_context().
std::string context_too_long(const WeightIndex& index, unsigned context);
struct Budget {
    // Caller supplies net budgets after KV, scratch, OS and driver reservations.
    Bytes gpu{}, host{};
};
struct ExecutionPlan {
    std::string_view family;
    Bytes gpu_weights{}, host_weights{}, shortfall{};
};
ExecutionPlan plan(const WeightIndex&, Budget);

// One image of a prompt: tokens() embeddings that replace the token embeddings of the cells from begin on.
struct ImageInput {
    std::size_t begin{};            // Sequence position of the first cell.
    std::uint32_t nx{}, ny{};       // Token grid, row by row.
    std::uint64_t key{};            // Identity of the pixels.
    const float* rows{};            // tokens() x hidden floats; null when those cells are already committed.
    std::uint32_t breaks{};         // Cells between the rows.
    std::size_t tokens() const { return std::size_t(nx) * ny + breaks; }
    bool same_cells(const ImageInput& o) const { return begin == o.begin && nx == o.nx && ny == o.ny && key == o.key; }
};

// Experts of the decode routes since the session began, for GET /api/status. Hits ran from VRAM, misses did not; of those,
// cpu_fallbacks ran on the CPU. Host counters that the engine keeps anyway: reading them costs no GPU sync.
struct ExpertCacheStats {
    std::uint64_t hits{}, misses{}, cpu_fallbacks{};
    bool valid{}; // False for backends without an expert cache.
};

// Backend owns the model weights. Each session owns its KV and sequence position.
class Session {
public:
    virtual ~Session() = default;
    virtual void reset() = 0;
    // Exact token IDs committed at KV positions [0, pos), or empty if unsupported or invalid.
    virtual std::span<const std::int32_t> committed_tokens() const { return {}; }
    // Keep at most max_keep committed tokens (0 < max_keep <= committed_tokens().size()) and rewind.
    // Returns the actual kept prefix length in [1, max_keep] when KV, SWA rings, recurrent states, and
    // speculative state can safely resume; returns 0 when reset() and a full prefill are required.
    virtual std::size_t rewind_prefix(std::size_t max_keep) { (void)max_keep; return 0; }
    // True for hybrid recurrent backends (SSM / GDN) that benefit from host-RAM checkpoints at turn boundaries.
    virtual bool needs_prefix_checkpoints() const { return false; }
    // Snapshot the current recurrent state at committed_tokens().size() (no-op for pure-KV backends).
    virtual void save_prefix_checkpoint() {}
    // Image input (InferenceOptions::images). set_images names every image of the sequence, in order, after a reset or
    // rewind and before the prefill calls that commit it; the rows stay valid until those return. A prefill call cannot
    // end in an image. An empty list makes the sequence text-only again.
    virtual bool accepts_images() const { return false; }
    virtual void set_images(std::span<const ImageInput>);
    virtual std::span<const ImageInput> images() const { return {}; }
    // Read on the thread that runs the session, between calls.
    virtual ExpertCacheStats expert_cache_stats() const { return {}; }
    virtual void prefill(std::span<const std::int32_t>, std::span<float> last_logits) = 0;
    // Commits all but the last of `ids`, the token that comes next, without logits. False: not supported, nothing done.
    virtual bool prefill_context(std::span<const std::int32_t> ids) { (void)ids; return false; }
    virtual void decode(std::int32_t token, std::span<float> logits) = 0;
    // A backend can return the device's greedy result without transferring the vocabulary.
    virtual bool has_greedy_decode() const { return false; }
    virtual std::int32_t decode_greedy(std::int32_t token);
    // Compact decode commits one token even on overflow (false). Read the same
    // step's full logits for overflow or an unresolved sampling cutoff.
    virtual bool has_compact_decode() const { return false; }
    virtual bool decode_compact(std::int32_t, const SamplerConfig&, CompactLogits&);
    virtual void read_decode_logits(std::span<float>);
    // Total input width, including the pending target token. 0 means unsupported.
    virtual unsigned batch_verify_width() const { return 0; }
    // Verify proposals, commit the pending token and accepted prefix, and return
    // the prefix length. The next prediction remains uncommitted.
    virtual unsigned verify_greedy(std::int32_t token, std::span<const std::int32_t> draft,
                                   std::int32_t& next);
    // The same step with exact rejection sampling: the accepted prefix plus next follow the sampler's target
    // distribution. The proposals must not depend on the target rows. history ends with token.
    virtual bool supports_sampled_verify() const { return false; }
    virtual unsigned verify_sampled(std::int32_t token, std::span<const std::int32_t> draft, Sampler& sampler,
                                    std::span<const std::int32_t> history, std::int32_t& next);
};
struct PlacementPlan;
class ModelBackend {
public:
    virtual ~ModelBackend() = default;
    virtual std::size_t vocab() const = 0;
    virtual void load(const WeightIndex&, const ExecutionPlan&) = 0;
    virtual std::unique_ptr<Session> create_session(std::uint32_t context) = 0;
    virtual int active_secondary() const { return -1; }
    virtual void describe_split(PlacementPlan&) const {}
};
// Reset scope for Session::reset(). Kv clears the KV cache and position only. Full also restores
// mutable placement state; backends reject it where that state cannot be restored yet.
enum class ResetMode : std::uint8_t { Kv, Full };
// DeepSeek expert placement. Frozen = fixed placement (byte-identical parity mode). Async = dynamic
// promotions published when uploads complete. Epoch = promotions published at token boundaries.
enum class Placement : std::uint8_t { Frozen, Async, Epoch };
// --autotune: how much time a load may spend timing the kernels a matrix may use (autotuner.hpp).
enum class AutotuneMode { Off, Fast, Full };
struct AutotuneConfig;
struct InferenceOptions {
    int primary=0,secondary=-1;   // secondary -1 = single GPU
    unsigned context=4096,batch=1,threads=12;
    ResetMode reset_mode=ResetMode::Kv;
    Placement placement=Placement::Frozen;
    bool explicit_batch=false;
    bool images=false;            // Prepare sessions for image input.
    std::optional<double> dense_ratio_small;
    // Null: every backend runs its default kernels and measures nothing (--autotune off without --reproducible).
    std::shared_ptr<const AutotuneConfig> autotune;
};
std::unique_ptr<ModelBackend> native_backend(InferenceOptions);
// Options carry the resolved session controls. The plan supplies backend tuning.
std::unique_ptr<ModelBackend> native_backend(InferenceOptions, const PlacementPlan&);
} // namespace rdna4
