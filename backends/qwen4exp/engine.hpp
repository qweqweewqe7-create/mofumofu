#pragma once
// Engine for the qwen4exp family. A step runs on the GPU from the tokens to the result: experts that are not in VRAM are read
// by the kernels from pinned host memory, so no step waits for the CPU in the middle. A second GPU can hold more experts.
#include "config.hpp"

#include <rdna4/sampler.hpp>

#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace rdna4 {
struct AutotuneConfig;
}

namespace qx {
struct Options {
    int device = 0;
    unsigned context = 8192;
    int batch = 4096;                         // Most tokens of a long input that run together.
    bool draft = true;                        // Load the draft layer if the file has one.
    bool kv_q8 = false;                       // Keys and values of the attention layers in Q8_0 instead of FP16.
    std::filesystem::path drafter;            // A DFlash-2 drafter (GGUF) to use instead.
    rdna4::Bytes reserve = 1024 * rdna4::MiB; // VRAM to leave free.
    rdna4::Bytes expert_vram = 0;             // Limit for experts in VRAM. 0: what is left.
    rdna4::Bytes expert_ram = 0;              // Limit for experts in pinned host memory. 0: room for all.
    rdna4::Bytes expert_loose = 0;            // Limit for those that fit neither there nor in VRAM, in ordinary memory.
                                              // The rest is read from the file.
    int peer = -1;                            // A second GPU for experts.
    rdna4::Bytes peer_reserve = 3072 * rdna4::MiB; // VRAM to leave free there.
    // --autotune and --reproducible (prefill_tune.hpp): the kernels of the prefill products, chosen before the first batch.
    // Null: those the MOFU_QWEN4_* switches leave, and nothing is measured.
    std::shared_ptr<const rdna4::AutotuneConfig> autotune;
    // Receives the experts of each step, [layers][tokens][top].
    std::function<void(std::span<const std::int32_t>)> routes;
    // Tests: GPU milliseconds of each stage of a step.
    std::function<void(const char* stage, double ms)> times;
    // Tests: receives values of the last step after each stage.
    std::function<void(const char* what, int layer, std::span<const float>)> tap;
};
struct Stats {
    std::uint64_t steps = 0, routes = 0, hits = 0, away = 0, promoted = 0; // away: on the second GPU
    std::uint64_t batch_routes = 0, batch_hits = 0, batch_reads = 0; // Long inputs. Reads: experts from host memory.
    std::size_t slots = 0, away_slots = 0, experts = 0, host_slots = 0, loose_slots = 0;
    double fetch_ms = 0; // Wall time servicing decode requests, including file and ordinary RAM copies.
    std::uint64_t fetches = 0, file_reads = 0; // Experts that were neither in VRAM nor pinned, and those of them from the file.
    rdna4::Bytes vram = 0;
};

class Engine {
public:
    static std::unique_ptr<Engine> load(const rdna4::WeightIndex&, const Options&);
    virtual ~Engine() = default;
    virtual const Config& config() const = 0;
    virtual int position() const = 0;
    virtual void reset() = 0;
    // Runs up to 6 tokens behind the kept ones. best, unless empty, gets the most likely successor of each. certain: the
    // tokens stay. Otherwise call keep() before the next step.
    virtual void step(std::span<const std::int32_t> tokens, bool certain, std::span<std::int32_t> best) = 0;
    // The same for one token that stays, and lists the successors with logit >= best - gap. False: too many, use logits().
    // The tail bounds hold for logits divided by the temperature.
    virtual bool step_candidates(std::int32_t token, float gap, float temperature, rdna4::CompactLogits& out) = 0;
    // Logits of a row of the last step. Valid until the next call for the same row or the next step.
    virtual std::span<const float> logits(int row) = 0;
    // Candidates of a row of the last step, as in step_candidates().
    virtual bool candidates(int row, float gap, float temperature, rdna4::CompactLogits& out) = 0;
    // Images of the sequence, in order. Their rows must be there while prefill() reads their cells.
    virtual void set_images(std::span<const rdna4::ImageInput> images) = 0;
    // Runs any number of tokens that stay, in large batches.
    virtual void prefill(std::span<const std::int32_t> tokens) = 0;
    // Keeps the first n tokens of the last step, at least one.
    virtual void keep(int n) = 0;
    // Up to 5 proposals behind the kept tokens and `next`, from the model's draft layer, with the probability it gave each.
    virtual bool can_draft() const = 0;
    virtual void draft(std::int32_t next, std::span<std::int32_t> tokens, std::span<float> probability) = 0;
    // Everything a later step needs besides the cells of the attention layers, which stay in place. load() goes back to a
    // position whose cells have not been written again since.
    virtual void save(std::vector<std::byte>& state) = 0;
    virtual void load(std::span<const std::byte> state) = 0;
    virtual Stats stats() const = 0;
};
} // namespace qx
