// Picks the fastest kernel of those a backend declares for a matrix shape, without changing the output beyond what
// the caller allows. Host only: the timings come from a callback (runtime/autotune_timer.hpp times kernels with HIP).
#pragma once
#include "engine.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4 {

// Tensors and bytes of each storage type in a file. The name of a file says less: its matrices can be of other types.
struct TensorTypeCount {
    std::uint32_t type{};  // GGML type id, or fitq_tensor_type.
    std::string name;      // "Q4_K", "FITQ", or "type 99" for an id without a name.
    std::size_t tensors{};
    Bytes bytes{};
};
// Ordered by type id.
std::vector<TensorTypeCount> tensor_type_inventory(const WeightIndex&);
// 16 hex digits of the inventory: the same for the same types, counts and bytes, whatever the order of the tensors.
std::string tensor_type_signature(const WeightIndex&);
// The same from an inventory already taken, without another pass over the tensors.
std::string tensor_type_signature(std::span<const TensorTypeCount> inventory);

// AutotuneMode (engine.hpp): off until the measurements of a backend have been checked against its default path.
const char* autotune_mode_name(AutotuneMode);
// "off", "fast" or "full"; nothing for any other text.
std::optional<AutotuneMode> parse_autotune_mode(std::string_view);

enum class OpKind { Gemv, Verify, Prefill, Glu, MoeExpert, LmHead, MoeTransfer };
const char* op_kind_name(OpKind);
std::optional<OpKind> parse_op_kind(std::string_view);

// BitExact: activations stay in FP16 or wider, the numerics of the reference kernels, and --reproducible keeps them.
// LowBit8: rounds activations or partial sums to 8 bits (FP8 E4M3, or the int8 blocks of block_q8_1).
enum class PrecisionClass { BitExact, LowBit8 };

// One multiplication as a backend runs it. Text fields are single words: they are stored in the cache as they are.
struct KernelShapeKey {
    std::string backend;   // "qwen35", "gemma4", ...
    OpKind op{OpKind::Gemv};
    std::string qtype_sig; // "Q4_K", or "Q4_K+Q6_K" for matrices that run together.
    std::uint32_t m{}, n{}, k{};
    std::string input_fmt{"q8_1"}, accum_fmt{"f32"};
    bool operator==(const KernelShapeKey&) const = default;
};

struct KernelCandidate {
    std::string id;    // Stable across builds: the cache and --autotune overrides name it.
    std::string label;
    PrecisionClass precision{PrecisionClass::BitExact};
    Bytes scratch_bytes{};
    bool is_default{};
    bool eligible{true};                      // False: the kernel cannot run this shape.
    std::optional<std::string> ineligible_reason;
};

struct TuneContext {
    AutotuneMode mode{AutotuneMode::Off};
    bool reproducible{};       // Only BitExact candidates.
    Bytes scratch_budget_bytes{~Bytes(0)};
    double budget_ms{};        // Measurement time of a whole load. for_mode() sets 3 s for Fast and 30 s for Full.
    double spent_ms{};         // Of budget_ms, so far. select_kernel adds to it.
    std::string explicit_override_id; // Wins over measurements. A LowBit8 one under --reproducible: invalid_argument.
    unsigned rounds{5}, warmup_iters{2}, timed_iters{3}; // Calls to the callback for each candidate, and their iterations.
    static TuneContext for_mode(AutotuneMode);
    double remaining_ms() const { return budget_ms - spent_ms; }
};

struct CandidateTiming {
    std::vector<double> samples_us;
    double median_us{}, p95_us{}, iqr_us{};
};
// Linear interpolation between the closest ranks. Empty samples give zeros.
CandidateTiming summarize_timing(std::vector<double> samples_us);

struct TuneDecision {
    std::string selected_id; // Empty: no candidate can run this shape. Nothing is quantized again to make one.
    bool used_default{}, from_cache{};
    double median_us{}, default_median_us{}, gain_pct{};
    std::string rationale;
    bool ok() const { return !selected_id.empty(); }
};

// Thresholds of docs/quant-autotuner.ko.md: a faster median by 3%, beyond the jitter of either side, and a p95 at most
// 5% worse. Empty when the candidate passes, otherwise why not.
inline constexpr double kPromoteMedianGain = 0.03, kPromoteP95Slack = 0.05;
std::string promotion_failure(const CandidateTiming& baseline, const CandidateTiming& candidate);

// Microseconds of each timed iteration of one call. Runs warmup iterations first, which it does not report.
using MeasureFn = std::function<std::vector<double>(const KernelCandidate&, unsigned warmup_iters, unsigned timed_iters)>;

struct AutotuneCache;
// Measures the candidates in turn, round after round, starting each round one candidate later, so that clock and
// thermal drift spread over all of them. Adds the time to ctx.spent_ms, and the choice to the cache, if there is one.
TuneDecision select_kernel(const KernelShapeKey&, std::span<const KernelCandidate>, TuneContext& ctx, const MeasureFn&,
                           AutotuneCache* cache = nullptr);

// What the choices of a cache file hold for. Text fields are single words.
struct AutotuneCacheKey {
    std::string hw_key;            // calibration_key_v3: 16 hex digits.
    std::string driver_version, engine_build_id, model_fingerprint, tensor_signature;
    unsigned ctx_bucket{};
    std::uint64_t vram_bucket_mib{}, pin_bucket_mib{};
    std::string speculative_mode{"none"};
    bool reproducible{};
    bool operator==(const AutotuneCacheKey&) const = default;
};
// Buckets, so that a slightly different limit reuses the measurements: the next power of two of a context of 256 or
// more, and limits in steps of 512 MiB (0: no limit).
unsigned autotune_ctx_bucket(unsigned context);
std::uint64_t autotune_mib_bucket(Bytes limit);
// driver_version: the drivers of all GPUs by PCI bus. Empty hw_key when calibration_key_v3 has no stable identity.
AutotuneCacheKey autotune_cache_key(const HardwareProfile&, std::string_view engine_build_id, const WeightIndex&,
                                    unsigned context, Bytes vram_limit, Bytes pin_limit, std::string_view speculative_mode,
                                    bool reproducible);

struct AutotuneEntry {
    KernelShapeKey shape;
    std::string candidate_id;
    double median_us{}, default_median_us{};
};
struct AutotuneCache {
    AutotuneCacheKey key;
    std::vector<AutotuneEntry> entries;
    const AutotuneEntry* find(const KernelShapeKey&) const;
    void put(AutotuneEntry);
    bool erase(const KernelShapeKey&);
};

// <directory>/autotune-v1-<hw_key>.txt, beside the calibration profiles and apart from them. A file keeps the choices of
// up to 32 keys of the same hardware, the newest first.
std::filesystem::path autotune_cache_path(const std::filesystem::path& directory, std::string_view hw_key);
// False, and out untouched, for a missing, damaged or foreign file, or one without this key.
bool read_autotune_cache(const std::filesystem::path& directory, const AutotuneCacheKey&, AutotuneCache& out);
// Replaces the choices of cache.key and keeps those of other keys. Writes a temporary file and renames it.
bool write_autotune_cache(const std::filesystem::path& directory, const AutotuneCache&);

// What a backend gets to tune its kernels at load (InferenceOptions::autotune). Null there: nothing is measured.
struct AutotuneConfig {
    AutotuneMode mode{AutotuneMode::Off};
    bool reproducible{};             // --reproducible: BitExact candidates only, also with --autotune off.
    std::filesystem::path directory; // Of the calibration profiles. Empty, or an empty key.hw_key: no cache file.
    AutotuneCacheKey key;
};
// Null unless --autotune is fast or full, or --reproducible is given: off stays the path it was, at no cost.
// engine_build_id: the hash of the running executable, whose kernels the measurements are of.
std::shared_ptr<const AutotuneConfig> make_autotune_config(AutotuneMode, bool reproducible, const HardwareProfile&,
                                                           std::filesystem::path directory, std::string_view engine_build_id,
                                                           const WeightIndex&, unsigned context, Bytes vram_limit, Bytes pin_limit,
                                                           std::string_view speculative_mode);

// The id an environment switch of a backend names: on_id for a value other than 0, off_id for 0, nothing if unset.
// A backend passes it to AutotuneSession::select, where it wins over measurements; with --reproducible, one that names
// a LowBit8 candidate throws std::invalid_argument rather than run a kernel that is not bit-exact.
std::string env_override(const char* variable, std::string_view on_id, std::string_view off_id);

// The tuning of one load: the cached choices of its key, one time budget for all shapes, and with --autotune fast or
// full a line on stderr for each shape. A backend selects every shape before it captures a graph, and keeps the choices.
//   AutotuneSession tune(*options.autotune);
//   const auto d = tune.select(shape, candidates, measure, env_override("MOFU_X", "a", "b"));
//   tune.save(); // Also done by the destructor.
class AutotuneSession {
public:
    explicit AutotuneSession(const AutotuneConfig&);
    ~AutotuneSession();
    AutotuneSession(const AutotuneSession&) = delete;
    AutotuneSession& operator=(const AutotuneSession&) = delete;
    // Empty selected_id: nothing can run the shape, or nothing that --reproducible allows; the backend keeps its default.
    TuneDecision select(const KernelShapeKey&, std::span<const KernelCandidate>, const MeasureFn&, std::string_view override_id = {});
    // Writes the cache if a measurement changed it. False if that failed; a later load measures again.
    bool save();
    bool reproducible() const { return context_.reproducible; }
    bool measuring() const { return context_.mode != AutotuneMode::Off; }
    const TuneContext& context() const { return context_; }

private:
    AutotuneConfig config_;
    TuneContext context_;
    AutotuneCache cache_;
    bool cached_{}, dirty_{};
};
// One line for stderr: the shape, the kernel taken, whether it came from the cache or a measurement, the gain and why.
std::string describe_decision(const KernelShapeKey&, const TuneDecision&);
} // namespace rdna4
