#pragma once
// Internal contract between the generic session code (inference.cpp) and the native backends
// (backend_gemma.cpp, backend_deepseek.cpp). Not a public header.
#include <rdna4/engine.hpp>
#include <rdna4/plan.hpp>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace rdna4::backend {
using Id = std::int32_t;

// A loaded native model. Shared by the backend object and its single live session.
class Context {
public:
    virtual ~Context() = default;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    // Clears the sequence state for the given scope. Throws on failure.
    virtual void clear(ResetMode mode) = 0;
    // Rewinds the sequence state to at most max_keep committed tokens (given high-water max_written).
    // Returns the kept prefix length in [1, max_keep], or 0 if full clear() is required.
    virtual std::size_t rewind_prefix(std::size_t max_keep, std::size_t max_written) {
        (void)max_keep;
        (void)max_written;
        return 0;
    }
    // For models whose state cannot step back by itself: keeps a copy of the state at the current end.
    virtual bool needs_checkpoints() const { return false; }
    virtual void save_checkpoint() {}
    // Runs ids at positions [pos, pos + ids.size()). Writes the last token's logits into `logits`.
    // ids is non-empty and validated by the caller; logits.size() == vocab. Throws on failure.
    virtual void forward(std::span<const Id> ids, unsigned pos, std::span<float> logits) = 0;
    virtual unsigned batch_verify_width() const { return 0; }
    virtual unsigned verify_greedy(Id, std::span<const Id>, Id&) {
        throw std::logic_error("target does not support batch verification");
    }
    virtual void describe_split(PlacementPlan&) const {}

    std::string path;           // model file or shard directory passed to the native engine
    unsigned vocab{}, limit{}, batch{};
    ResetMode reset_mode{ResetMode::Kv};

protected:
    Context() = default;
};

// Both loaders validate their family-specific options, load the model and return a ready context.
// `opt` has passed the generic checks in inference.cpp.
std::shared_ptr<Context> load_gemma(const InferenceOptions& opt, const WeightIndex& w);
GemmaPlan describe_gemma_split(const std::string& model_path, GemmaPlan);
std::shared_ptr<Context> load_deepseek(const InferenceOptions& opt, const WeightIndex& w,
                                      const DeepSeekPlan* plan, const CpuPlan* cpu);
} // namespace rdna4::backend
