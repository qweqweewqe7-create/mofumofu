// Inkling-2-Mini on one or two RDNA 4 GPUs.
//
// Decode runs the 48 visits of a token one after the other. A layer whose experts do not all fit in VRAM hands its routes to
// the host, which computes the missing experts with the same bits as the GPU (exact.hpp).
// Prefill goes layer by layer through a large chunk: attention in small batches, then the experts of all tokens at once. So
// the groups of tokens per expert are large, and an expert that is not in VRAM is copied over only once per chunk.
#include "../muse_glimmer/kv_q8.hpp"
#include "backend.hpp"
#include "host.hpp"
#include "kernels.hpp"
#include "reference.hpp"
#include "schedule.hpp"

#include <rdna4/hardware.hpp>
#include <rdna4/load_phases.hpp>
#include <rdna4/prefix_cache.hpp>
#include <rdna4/runtime/launch_profile.hpp>
#include <rdna4/runtime/stream_done.hpp>
#include <rdna4/sampler.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>

namespace rdna4::inkling2 {
namespace {
using namespace gpu;
using Clock = std::chrono::steady_clock;
using runtime::Profile; // MOFU_INKLING_PROFILE=1

constexpr int kLayers = 24, kLoopStart = 6, kLoopEnd = 18, kBlock = 6;
constexpr int kAttentionBatch = 256; // Tokens per attention launch in prefill.
constexpr int kLargestChunk = 4096;
constexpr int kCandidates = 4096;    // Logits of a compact decode.
constexpr std::size_t kRowBytes = kHidden * sizeof(float);

long setting(const char* name, long fallback, long low, long high) {
    const char* v = std::getenv(name);
    return v && *v ? std::clamp(std::strtol(v, nullptr, 10), low, high) : fallback;
}

struct LayerWeights {
    bool full{}, nvfp4{}, resident{}; // resident: every expert stays in VRAM.
    const std::uint8_t *q{}, *k{}, *v{}, *gate{}, *o{}, *rel{}, *sink{}, *k_taps{}, *v_taps{};
    const float *q_clip{}, *rel_clip{}, *rel_bias{}, *k_conv{}, *v_conv{}, *attn_conv{}, *ffn_conv{};
    const float *norm[3]{}, *attn_query{}, *ffn_query{}, *ffn_norm{}, *router{}, *router_bias{}, *up_scale{}, *down_scale{};
    const float* messages{};
    Controls attention_control, ffn_control;
    ExpertRef* refs{};                         // On the device.
    std::array<ExpertRef, kExperts> host_refs; // The same.
    const std::uint8_t *up_file{}, *down_file{};
    std::array<float, kExperts> up_scale_host{}, down_scale_host{};
    std::array<float, kExperts> use{};         // Running mean of the uses per token.
    int cache_layer = -1;                      // In Rank::cache.
    Bytes up_bytes() const { return nvfp4 ? Bytes(2 * kFf) * (kHidden / 64 * 36) : Bytes(2 * kFf) * (kHidden / 32 * 34); }
    Bytes down_bytes() const { return nvfp4 ? Bytes(kHidden) * (kFf / 64 * 36) : Bytes(kHidden) * (kFf / 32 * 34); }
    Bytes pair_bytes() const { return up_bytes() + down_bytes(); }
};

struct SlotState { // Of one visit: caches and convolution inputs.
    void *keys{}, *values{};
    float *k_history{}, *v_history{}, *attn_history{}, *ffn_history{};
};

struct CacheSlot { // VRAM for one expert of a layer that is not resident.
    std::uint8_t* data{};
    int layer = -1, expert = -1;
};

struct ChunkRows { // Scratch with one row per token of a chunk.
    // Residual states. `before` is the input of a visit, `after` its state between attention and experts. The input of the
    // core and its last output outlive the visits in between.
    float *before{}, *after{}, *prelude{}, *bank_out{}, *blocks[4]{}, *other_block{};
    float *ffn_in{}, *router_logits{}, *route_weights{}, *routes{}, *reduced{};
    _Float16 *ffn_in16{}, *hidden16{};
    std::int32_t *ids{}, *perm{}, *n_tiles{};
    RouteTile* tiles{};
};

struct Rank : ChunkRows {
    int device = 0, first = 0, last = 0;
    bool output = false, cached = false;
    hipStream_t stream = nullptr, copies = nullptr;
    DeviceMemory weights, experts, caches, rings, histories, work, stage_memory;
    std::array<LayerWeights, kLayers> layers;
    std::array<SlotState, kVisits> slots;
    std::vector<CacheSlot> expert_slots[2]; // NVFP4, Q8_0
    runtime::ExpertCache cache[2];           // The same slots, if the GPU gets experts from pinned RAM itself.
    std::vector<int> lent[2];                // Its slots whose memory a long prompt uses.
    bool own_cache = false;
    ExpertPick* picks{};
    const float *output_norm{}, *output_query{};
    const std::uint8_t* head{};
    // Scratch of an attention batch or of a decode step.
    float *q{}, *gate{}, *k{}, *v{}, *rel{}, *sinks{}, *k_taps{}, *v_taps{}, *bias{}, *projected{};
    float *in[3]{}, *mixed[3]{}, *messages[3]{}, *forget[3]{}, *gain[3]{};
    _Float16 *in16[3]{}, *rel16{}, *attended16{}, *joined[3]{}, *rank16[3]{};
    float *attended{}, *partial{};
    std::uint32_t* counters{};
    float* hidden{};
    // Rows for the chunks of a long prompt, in the memory of the last expert slots. `usual` are those of the work memory.
    ChunkRows usual;
    int lent_rows = 0; // The most of them, 0: never.
    float *head_in{}, *logits{};
    Best *best_parts{}, *best{};
    std::uint32_t* found{};
    std::uint8_t* stage[2]{};
    Event stage_used[2];
    runtime::StreamDone done;
    Profile profile;

    ~Rank() {
        if (stream) {
            (void)hipSetDevice(device);
            (void)hipStreamSynchronize(stream);
            (void)hipStreamDestroy(stream);
            if (copies) (void)hipStreamDestroy(copies);
        }
    }
    void use() const { check(hipSetDevice(device), "select the GPU"); }
};

struct Moved { // An expert on its way into a slot.
    CacheSlot* slot;
    int layer, expert;
    Event copied;
    int side = 0;
};

// Weights and buffers. One session at a time uses them.
class Model {
public:
    Model(Inkling2Options options, const WeightIndex& index) : options_(std::move(options)), config_(parse_config(index)) {
        validate_manifest(index, config_);
        const auto& plan = options_.plan;
        if (config_.vocab_size != plan.vocab) throw std::invalid_argument("the plan belongs to another model");
        LoadPhases phases("inkling2");
        for (const auto& f : index.files) files_.push_back(std::make_unique<MappedFile>(f));
        for (const auto& t : index.tensors) tensors_[t.name] = &t;
        // Reading at most 16 threads: memory bandwidth ends there.
        workers = std::make_unique<Workers>(std::clamp(options_.cpu.threads ? options_.cpu.threads : options_.inference.threads, 1u, 16u), options_.cpu.cpu_set);
        for (int i = 0; i < 2; ++i) staging[i].allocate(stage_bytes());
        phases.mark("map");
        for (const auto& r : plan.ranks) load(r, phases);
        for (const auto& f : files_) f->release();
        for (const auto& r : ranks) touch(*r);
        phases.mark("page-in");
        for (auto& e : embedding) e.allocate(std::size_t(std::max(chunk, ranks.front()->lent_rows)) * kHidden);
        embedding_rows_ = bytes_of("token_embd.weight");
        embedding_norm_ = floats_of("token_embd_norm.weight");
        // The index does not outlive load().
        tensors_.clear();
        phases.mark("init");
        phases.print();
    }

    const Inkling2Config& config() const { return config_; }
    const Inkling2Plan& plan() const { return options_.plan; }
    Bytes stage_bytes() const { return options_.plan.staging_bytes / 2; }

    // Rows of the token embedding, as Reference::forward computes them.
    void embed(std::span<const std::int32_t> ids, float* out) {
        const Matrix m{kQ8_0, kHidden, config_.padded_vocab, 1, embedding_rows_};
        constexpr std::size_t part = 16;
        workers->run((ids.size() + part - 1) / part, [&](std::size_t p) {
            Row raw(kHidden);
            for (auto i = p * part; i < std::min(ids.size(), (p + 1) * part); ++i) {
                decode_row(m, std::size_t(ids[i]), raw.data());
                rms_norm(raw, embedding_norm_, config_.rms_eps, Out(out + i * kHidden, kHidden));
            }
        });
    }

    std::vector<std::unique_ptr<Rank>> ranks;
    std::unique_ptr<Workers> workers;
    Pinned<std::uint8_t> staging[2];
    Pinned<float> embedding[2];
    int chunk = kLargestChunk; // Tokens of a prefill chunk.
    bool busy = false;

private:
    const Tensor& tensor(const std::string& name) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::invalid_argument("Inkling-2-Mini: missing tensor " + name);
        return *it->second;
    }
    const std::uint8_t* bytes_of(const std::string& name) const {
        const auto& t = tensor(name);
        return files_.at(t.shard)->at(t.offset, t.bytes);
    }
    Row floats_of(const std::string& name) const {
        const auto& t = tensor(name);
        Row out(t.bytes / 4);
        std::memcpy(out.data(), bytes_of(name), t.bytes);
        return out;
    }

    // Copies through the two pinned buffers, one filled while the other is read.
    void upload(Rank& r, void* dst, const std::uint8_t* src, Bytes bytes) {
        for (Bytes at = 0; at < bytes;) {
            if (stage_at_ == stage_bytes()) {
                stage_side_ ^= 1;
                stage_at_ = 0;
                r.stage_used[stage_side_].wait();
            }
            const auto part = std::min(bytes - at, stage_bytes() - stage_at_);
            auto* host = staging[stage_side_].get() + stage_at_;
            workers->copy(host, src + at, part);
            check(hipMemcpyAsync(static_cast<std::uint8_t*>(dst) + at, host, part, hipMemcpyHostToDevice, r.copies), "upload weights");
            r.stage_used[stage_side_].record(r.copies);
            at += part;
            stage_at_ = std::min(stage_bytes(), DeviceMemory::round(stage_at_ + part));
        }
    }
    template<class T = float> const T* put(Rank& r, const std::string& name) {
        const auto& t = tensor(name);
        auto* out = r.weights.take(t.bytes);
        upload(r, out, bytes_of(name), t.bytes);
        return reinterpret_cast<const T*>(out);
    }

public:
    static Bytes slot_bytes(bool nvfp4) {
        LayerWeights l;
        l.nvfp4 = nvfp4;
        return l.pair_bytes();
    }
private:
    // Maps the pages of the experts that are read from the file while the model runs. The first touch of a page is slow.
    void touch(const Rank& r) {
        constexpr std::size_t part = 2 << 20, page = 4096;
        for (int i = r.first; i < r.last; ++i) {
            const auto& l = r.layers[i];
            if (l.resident || r.own_cache) continue;
            const std::pair<const std::uint8_t*, std::size_t> ranges[] = {{l.up_file, l.up_bytes() * kExperts}, {l.down_file, l.down_bytes() * kExperts}};
            for (const auto& [data, bytes] : ranges)
                workers->run((bytes + part - 1) / part, [&](std::size_t p) {
                    for (auto at = p * part; at < std::min(bytes, (p + 1) * part); at += page) (void)*static_cast<const volatile std::uint8_t*>(data + at);
                });
        }
    }

    void load(const Inkling2Plan::Rank& p, LoadPhases& phases) {
        auto& r = *ranks.emplace_back(std::make_unique<Rank>());
        r.device = p.gpu;
        r.first = int(p.first_layer);
        r.last = int(p.last_layer);
        r.output = p.output;
        r.cached = p.cached_layers != 0;
        r.profile.on = setting("MOFU_INKLING_PROFILE", 0, 0, 1) != 0;
        r.use();
        check(hipStreamCreate(&r.stream), "create a stream");
        check(hipStreamCreate(&r.copies), "create a stream");
        stage_at_ = 0;
        stage_side_ = 0;

        Bytes fixed = 64 * 1024, resident = 0;
        for (const auto& [name, t] : tensors_) {
            int layer = -1;
            if (std::sscanf(name.c_str(), "blk.%d.", &layer) == 1) {
                if (layer < r.first || layer >= r.last) continue;
                if (!name.ends_with("_exps.weight")) fixed += DeviceMemory::round(t->bytes);
                else if (p.pinned_layers >> layer & 1) resident += DeviceMemory::round(t->bytes);
            } else if (r.output && name.starts_with("output")) fixed += DeviceMemory::round(t->bytes);
        }
        fixed += Bytes(r.last - r.first) * DeviceMemory::round(kExperts * sizeof(ExpertRef));
        r.weights.allocate(r.device, fixed, "allocate the weights");
        r.experts.allocate(r.device, resident + p.nvfp4_slots * slot_bytes(true) + p.q8_slots * slot_bytes(false), "allocate the experts");

        for (int i = r.first; i < r.last; ++i) load_layer(r, i, p.pinned_layers >> i & 1);
        if (r.output) {
            r.head = put<std::uint8_t>(r, "output.weight");
            r.output_norm = put(r, "output_norm.weight");
            r.output_query = put(r, "output_res_query.weight");
        }
        phases.mark("weights");
        for (const bool nvfp4 : {true, false})
            for (unsigned i = 0; i < (nvfp4 ? p.nvfp4_slots : p.q8_slots); ++i)
                r.expert_slots[nvfp4 ? 0 : 1].push_back({r.experts.take(slot_bytes(nvfp4))});
        r.own_cache = r.cached && options_.plan.gpu_cache && allocate_cache(r);
        phases.mark("pin");
        if (r.own_cache) fill_cache(r);
        else fill_slots(r);
        for (int i = r.first; i < r.last; ++i)
            check(hipMemcpyAsync(r.layers[i].refs, r.layers[i].host_refs.data(), sizeof(r.layers[i].host_refs), hipMemcpyHostToDevice, r.copies),
                  "upload the expert table");
        check(hipStreamSynchronize(r.copies), "upload the weights");
        phases.mark("experts");
        for (auto& cache : r.cache) if (cache) cache.publish(r.stream);

        allocate_caches(r);
        allocate_work(r, p);
        phases.mark("init");
    }

    void load_layer(Rank& r, int i, bool resident) {
        auto& l = r.layers[i];
        const auto p = "blk." + std::to_string(i) + ".";
        const auto raw = [&](const char* name) { return put<std::uint8_t>(r, p + name); };
        const auto row = [&](const char* name) { return put(r, p + name); };
        l.full = config_.full(i);
        l.nvfp4 = std::uint32_t(i) < kNvfp4Layers;
        l.resident = resident;
        l.q = raw("attn_q.weight"), l.k = raw("attn_k.weight"), l.v = raw("attn_v.weight"), l.gate = raw("attn_gate.weight");
        l.o = raw("attn_output.weight"), l.rel = raw("attn_rel.weight"), l.sink = raw("attn_sink_proj.weight");
        l.q_clip = row("attn_q_clip.weight"), l.rel_clip = row("attn_rel_clip.weight"), l.rel_bias = row("attn_rel_bias.weight");
        l.k_conv = row("attn_k_conv.weight"), l.v_conv = row("attn_v_conv.weight");
        l.attn_conv = row("attn_post_conv.weight"), l.ffn_conv = row("ffn_post_conv.weight");
        if (l.full) {
            l.k_taps = raw("attn_k_conv_proj.weight"), l.v_taps = raw("attn_v_conv_proj.weight");
            l.norm[0] = row("attn_q_inp_norm.weight"), l.norm[1] = row("attn_k_inp_norm.weight"), l.norm[2] = row("attn_v_inp_norm.weight");
        } else l.norm[0] = l.norm[1] = l.norm[2] = row("attn_norm.weight");
        l.ffn_query = row("ffn_res_query.weight");
        l.attn_query = i ? row("attn_res_query.weight") : l.ffn_query; // Layer 0 has no stack: any query gives its input.
        l.ffn_norm = row("ffn_norm.weight");
        l.router = row("ffn_gate_inp.weight"), l.router_bias = row("exp_probs_b.bias");
        if (l.nvfp4) {
            l.up_scale = row("ffn_gate_up_exps.scale"), l.down_scale = row("ffn_down_exps.scale");
            std::ranges::copy(floats_of(p + "ffn_gate_up_exps.scale"), l.up_scale_host.begin());
            std::ranges::copy(floats_of(p + "ffn_down_exps.scale"), l.down_scale_host.begin());
        } else {
            l.up_scale_host.fill(1);
            l.down_scale_host.fill(1);
        }
        if (config_.looped(i)) {
            l.messages = row("loop_msg_query.weight");
            const char* names[] = {"q", "k", "v", "ffn"};
            for (int j = 0; j < 4; ++j) {
                auto& c = j < 3 ? l.attention_control : l.ffn_control;
                const auto at = j % 3;
                const auto name = p + "loop_" + names[j] + "_ctrl_";
                c.down[at] = put(r, name + "down.weight"), c.forget[at] = put(r, name + "forget.weight"), c.gain[at] = put(r, name + "gain.weight");
            }
        }
        l.up_file = bytes_of(p + "ffn_gate_up_exps.weight");
        l.down_file = bytes_of(p + "ffn_down_exps.weight");
        l.refs = r.weights.take<ExpertRef>(kExperts);
        if (!resident) return;
        auto* up = r.experts.take(l.up_bytes() * kExperts);
        auto* down = r.experts.take(l.down_bytes() * kExperts);
        upload(r, up, l.up_file, l.up_bytes() * kExperts);
        upload(r, down, l.down_file, l.down_bytes() * kExperts);
        for (int e = 0; e < kExperts; ++e) l.host_refs[e] = {up + e * l.up_bytes(), down + e * l.down_bytes()};
    }

    static constexpr int kSpares = 24; // Slots of each size on offer in one token, and up to three times as many with enough RAM.
    static constexpr int kLeastSlots = 64;
    bool allocate_cache(Rank& r) {
        for (int kind = 0; kind < 2; ++kind) {
            int layers = 0;
            for (int i = r.first; i < r.last; ++i)
                if (auto& l = r.layers[i]; !l.resident && l.nvfp4 == (kind == 0)) l.cache_layer = layers++;
            const int slots = int(r.expert_slots[kind].size());
            if (!layers) continue;
            const int records = int(kind == 0 ? options_.plan.nvfp4_records : options_.plan.q8_records);
            if (slots < kLeastSlots || !r.cache[kind].allocate(layers, kExperts, slots, slot_bytes(kind == 0), records, kSpares)) {
                for (auto& cache : r.cache) cache.release();
                std::fprintf(stderr, "[inkling2] no pinned RAM for the experts outside VRAM, they run on the CPU\n");
                return false;
            }
        }
        return true;
    }
    // Every layer gets the same share of the slots. The rest goes to pinned RAM, and copies of a few that are in VRAM.
    void fill_cache(Rank& r) {
        for (int kind = 0; kind < 2; ++kind) {
            auto& cache = r.cache[kind];
            std::vector<LayerWeights*> layers;
            for (int i = r.first; i < r.last; ++i) if (auto& l = r.layers[i]; !l.resident && l.nvfp4 == (kind == 0)) layers.push_back(&l);
            if (layers.empty()) continue;
            auto& places = cache.residency;
            std::vector<std::uint8_t*> slots;
            for (const auto& slot : r.expert_slots[kind]) slots.push_back(slot.data);
            const int count = int(layers.size()), held = int(slots.size());
            cache.start(std::move(slots), r.copies);
            for (int n = 0; n < places.experts(); ++n) {
                const int layer = n % count, expert = n / count, index = layer * kExperts + expert;
                const auto& l = *layers[std::size_t(layer)];
                if (n < held) {
                    places.put(index, n);
                    upload(r, cache.slot(n), l.up_file + expert * l.up_bytes(), l.up_bytes());
                    upload(r, cache.slot(n) + l.up_bytes(), l.down_file + expert * l.down_bytes(), l.down_bytes());
                }
                const int record = n < held ? n < places.records() - (places.experts() - held) ? n + places.experts() - held : -1 : n - held;
                if (record < 0) continue;
                places.store(index, record);
                workers->copy(cache.record(record), l.up_file + expert * l.up_bytes(), l.up_bytes());
                workers->copy(cache.record(record) + l.up_bytes(), l.down_file + expert * l.down_bytes(), l.down_bytes());
            }
            sync_refs(r);
        }
    }
public:
    // The table of the grouped kernels, from the places of the cache.
    static void sync_refs(Rank& r) {
        for (int i = r.first; i < r.last; ++i) {
            auto& l = r.layers[i];
            if (l.cache_layer < 0) continue;
            const auto& cache = r.cache[l.nvfp4 ? 0 : 1];
            for (int e = 0; e < kExperts; ++e) {
                const int slot = cache.residency.slot(l.cache_layer * kExperts + e);
                l.host_refs[e] = slot >= 0 ? ExpertRef{cache.slot(slot), cache.slot(slot) + l.up_bytes()} : ExpertRef{};
            }
        }
    }
private:
    // Nothing is known about the use of the experts yet, so every layer gets the same share. The first prompt changes that.
    void fill_slots(Rank& r) {
        for (int kind = 0; kind < 2; ++kind) {
            std::vector<int> waiting;
            for (int i = r.first; i < r.last; ++i) if (!r.layers[i].resident && r.layers[i].nvfp4 == (kind == 0)) waiting.push_back(i);
            if (waiting.empty()) continue;
            std::size_t n = 0;
            for (auto& slot : r.expert_slots[kind]) {
                slot.layer = waiting[n % waiting.size()];
                slot.expert = int(n / waiting.size());
                ++n;
                auto& l = r.layers[slot.layer];
                upload(r, slot.data, l.up_file + slot.expert * l.up_bytes(), l.up_bytes());
                upload(r, slot.data + l.up_bytes(), l.down_file + slot.expert * l.down_bytes(), l.down_bytes());
                l.host_refs[slot.expert] = {slot.data, slot.data + l.up_bytes()};
            }
        }
    }

    void allocate_caches(Rank& r) {
        const auto& plan = options_.plan;
        const auto bytes = [&](std::uint32_t cells) { return DeviceMemory::round(kvq8::cache_bytes(plan.kv_q8, std::size_t(kKvHeads) * cells, kHeadDim)); };
        constexpr std::size_t history = std::size_t(kHistory) * 2 * (kKv + kHidden);
        Bytes full = 0, ring = 0, past = 0;
        const auto each = [&](auto&& f) { for (const auto& v : kSchedule) if (v.physical >= r.first && v.physical < r.last) f(v, config_.full(v.physical)); };
        each([&](const Visit&, bool is_full) {
            (is_full ? full : ring) += 2 * bytes(is_full ? plan.max_ctx : plan.ring_cells);
            past += history * sizeof(float);
        });
        r.caches.allocate(r.device, full, "allocate the KV cache");
        r.rings.allocate(r.device, ring, "allocate the KV rings");
        r.histories.allocate(r.device, past, "allocate the convolution inputs");
        each([&](const Visit& v, bool is_full) {
            auto& s = r.slots[v.slot];
            auto& from = is_full ? r.caches : r.rings;
            const auto size = bytes(is_full ? plan.max_ctx : plan.ring_cells);
            s.keys = from.take(size);
            s.values = from.take(size);
            s.k_history = r.histories.take<float>(kHistory * kKv);
            s.v_history = r.histories.take<float>(kHistory * kKv);
            s.attn_history = r.histories.take<float>(kHistory * kHidden);
            s.ffn_history = r.histories.take<float>(kHistory * kHidden);
        });
    }

public:
    // Rows for chunks of `rows` tokens. Without memory it only counts the bytes.
    static Bytes lay_out_rows(const Rank& r, ChunkRows& c, int rows, std::uint8_t* base) {
        Bytes total = 0;
        const auto take = [&](auto*& p, Bytes count) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(p)>>;
            if (base) p = reinterpret_cast<T*>(base + total);
            total += DeviceMemory::round(count * sizeof(T));
        };
        const Bytes S = rows, H = kHidden;
        take(c.before, S * H);
        take(c.after, S * H);
        for (int i = 0; i < 4; ++i) if (i < 3 || r.output) take(c.blocks[i], S * H);
        if (r.first < kLoopEnd) take(c.prelude, S * H), take(c.bank_out, S * H), take(c.other_block, S * H);
        take(c.ffn_in, S * H);
        take(c.ffn_in16, S * H);
        take(c.router_logits, S * kExperts);
        take(c.route_weights, S * kActive);
        take(c.ids, S * kActive);
        take(c.perm, S * kActive);
        take(c.n_tiles, 1);
        take(c.tiles, max_route_tiles(rows));
        take(c.hidden16, S * kActive * kFf);
        take(c.routes, S * kActive * H);
        take(c.reduced, S * H);
        return total;
    }
private:
    // The rest of the scratch memory, for attention batches and decode steps.
    static Bytes lay_out(Rank& r, int batch, std::uint32_t vocab, bool commit) {
        Bytes total = 0;
        const auto take = [&](auto*& p, Bytes count) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(p)>>;
            total += DeviceMemory::round(count * sizeof(T));
            if (commit) p = r.work.take<T>(count);
        };
        const Bytes B = batch, H = kHidden;
        take(r.projected, B * H);
        take(r.picks, kActive);
        // The controllers of Q, K and V run before the projections and the one of the experts after them: shared memory.
        const auto share = [&](std::uint8_t* base) {
            Bytes at = 0, most = 0;
            const auto part = [&](auto*& p, Bytes count) {
                using T = std::remove_pointer_t<std::remove_reference_t<decltype(p)>>;
                if (base) p = reinterpret_cast<T*>(base + at);
                at += DeviceMemory::round(count * sizeof(T));
                most = std::max(most, at);
            };
            part(r.q, B * kQ);
            part(r.gate, B * kQ);
            part(r.k, B * kKv);
            part(r.v, B * kKv);
            part(r.rel, B * kRel);
            part(r.rel16, B * kRel);
            part(r.sinks, B * kHeads);
            part(r.k_taps, B * kKvHeads * kTaps);
            part(r.v_taps, B * kKvHeads * kTaps);
            part(r.bias, B * kHeads * kRelExtent);
            at = 0;
            for (int j = 0; j < 3; ++j) {
                part(r.mixed[j], B * H);
                part(r.messages[j], B * H);
                part(r.joined[j], B * 2 * H);
                part(r.rank16[j], B * kRank);
                part(r.forget[j], B * H);
                part(r.gain[j], B * H);
            }
            return most;
        };
        const Bytes shared = share(nullptr);
        total += shared;
        if (commit) share(r.work.take(shared));
        for (auto& p : r.in16) take(p, B * H);
        take(r.attended16, B * kQ);
        for (auto& p : r.in) take(p, H);
        take(r.attended, kQ);
        take(r.partial, Bytes(kMaxSplits) * kHeads * 130);
        take(r.counters, 64);
        take(r.hidden, Bytes(kActive) * kFf);
        if (r.output) {
            take(r.head_in, H);
            take(r.logits, vocab);
            take(r.best_parts, 256);
            take(r.best, 1);
            take(r.found, 4);
        }
        return total;
    }

    void allocate_work(Rank& r, const Inkling2Plan::Rank& p) {
        const int batch = std::min<int>(kAttentionBatch, options_.plan.max_batch);
        batch_ = batch;
        const Bytes stage = r.cached ? 2 * stage_bytes() : 0;
        const Bytes room = p.scratch_bytes > stage ? p.scratch_bytes - stage : 0;
        // The longest chunk in the planned scratch memory. All ranks use the shortest one.
        ChunkRows none;
        const int most = int(setting("MOFU_INKLING_CHUNK", std::min<long>(kLargestChunk, options_.plan.max_ctx), batch, kLargestChunk));
        const Bytes fixed = lay_out(r, batch, config_.vocab_size, false);
        int rows = most;
        while (rows > batch && fixed + lay_out_rows(r, none, rows, nullptr) > room) rows -= std::min(64, rows - batch);
        const Bytes needed = lay_out_rows(r, none, rows, nullptr);
        r.work.allocate(r.device, fixed + needed, "allocate scratch memory");
        lay_out(r, batch, config_.vocab_size, true);
        lay_out_rows(r, r.usual, rows, r.work.take(needed));
        static_cast<ChunkRows&>(r) = r.usual;
        chunk = std::min(chunk, rows);
        if (options_.plan.ranks.size() > 1) chunk = std::min(chunk, int(stage_bytes() / (4 * kRowBytes))); // Sent in one buffer.
        // Every chunk of a long prompt needs nearly all missing experts once, so longer chunks are worth some slots.
        else if (r.cached && rows < most) {
            r.lent_rows = most;
            while (r.lent_rows > rows && lay_out_rows(r, none, r.lent_rows, nullptr) > p.cache_bytes / 4) r.lent_rows -= batch;
            if (r.lent_rows <= rows) r.lent_rows = 0;
        }
        check(hipMemsetAsync(r.counters, 0, 64 * sizeof(std::uint32_t), r.stream), "clear the counters");
        if (stage) {
            r.stage_memory.allocate(r.device, stage, "allocate the staging buffers");
            for (auto& s : r.stage) s = r.stage_memory.take(stage_bytes());
        }
        check(hipStreamSynchronize(r.stream), "prepare the GPU");
    }

public:
    int batch() const { return batch_; }

private:
    Inkling2Options options_;
    Inkling2Config config_;
    std::vector<std::unique_ptr<MappedFile>> files_;
    std::map<std::string, const Tensor*, std::less<>> tensors_;
    const std::uint8_t* embedding_rows_ = nullptr;
    Row embedding_norm_;
    Bytes stage_at_ = 0;
    int stage_side_ = 0, batch_ = 0;
};

class InklingSession final : public Session {
public:
    InklingSession(std::shared_ptr<Model> model, std::uint32_t context) : model_(std::move(model)), context_(context), c_(model_->config()) {
        model_->busy = true;
        route_host_.allocate(1);
        route_log_.allocate(kSchedule.size() * kActive);
        cold_rows_.allocate(std::size_t(kActive) * kHidden);
        best_host_.allocate(2);
        logits_host_.allocate(c_.vocab_size);
        list_.allocate(2 * kCandidates + 8);
        counts_.allocate(kExperts);
        ref_updates_.allocate(kRefUpdates);
        lanes_.resize(kHidden);
        for (auto& v : wide_) v.resize(2 * kFf);
        for (auto& v : hidden_) v.resize(kFf);
        for (auto& v : hidden_lanes_) v.resize(lane_floats(true, kFf));
        adapt_ = setting("MOFU_INKLING_ADAPT", 1, 0, 1) != 0;
        stats_ = setting("MOFU_INKLING_STATS", 0, 0, 1) != 0 || out().profile.on;
        reset();
    }
    ~InklingSession() override {
        try {
            for (auto& r : model_->ranks) {
                r->use();
                (void)hipStreamSynchronize(r->stream);
                (void)hipStreamSynchronize(r->copies);
            }
            report();
        } catch (...) {}
        model_->busy = false;
    }

    void reset() override {
        ledger_.begin_reset();
        report();
        settle_moves();
        for (auto& r : model_->ranks) {
            r->use();
            check(hipMemsetAsync(r->histories.data(), 0, r->histories.size(), r->stream), "clear the convolution inputs");
        }
        for (auto& r : model_->ranks) { // After a failed prompt.
            static_cast<ChunkRows&>(*r) = r->usual;
            if (r->lent[0].empty() && r->lent[1].empty()) continue;
            r->use();
            check(hipStreamSynchronize(r->stream), "stop the prompt");
            adapt_cache(*r);
        }
        position_ = 0;
        ring_written_ = history_written_ = 0;
        checkpoints_.clear();
        ledger_.finish_reset();
    }
    std::span<const std::int32_t> committed_tokens() const override { return ledger_.committed(); }
    bool needs_prefix_checkpoints() const override { return true; }
    // Every route of a decoded token. Misses were fetched from pinned RAM by the GPU, or run on the CPU.
    ExpertCacheStats expert_cache_stats() const override {
        auto s = experts_;
        s.hits = decode_routes_ - s.misses;
        return s;
    }

    void save_prefix_checkpoint() override {
        if (ledger_.poisoned() || !position_) return;
        const auto most = kv_prefix_max_checkpoints(4);
        if (!most) return;
        std::erase_if(checkpoints_, [&](const Checkpoint& c) { return c.position == position_; });
        if (checkpoints_.size() >= most) {
            // The earliest one often ends a system prompt, so it stays as long as there are others.
            auto victim = checkpoints_.begin();
            if (checkpoints_.size() > 2) {
                const auto earliest = std::ranges::min_element(checkpoints_, {}, &Checkpoint::position);
                if (victim == earliest) ++victim;
            }
            checkpoints_.erase(victim);
        }
        Checkpoint c;
        c.position = position_;
        for (auto& r : model_->ranks) {
            r->use();
            check(hipStreamSynchronize(r->stream), "save the state");
            auto& blob = c.histories.emplace_back(r->histories.size());
            check(hipMemcpy(blob.data(), r->histories.data(), blob.size(), hipMemcpyDeviceToHost), "save the state");
        }
        checkpoints_.push_back(std::move(c));
    }

    std::size_t rewind_prefix(std::size_t most) override {
        if (ledger_.poisoned() || !most || most > position_) return 0;
        if (most == position_) return most;
        // A few tokens back everything is still in the rings.
        if (ring_intact(most) && history_written_ + kTaps - 1 <= most + kHistory) {
            keep(most);
            return most;
        }
        const Checkpoint* best = nullptr;
        for (const auto& c : checkpoints_)
            if (c.position <= most && (!best || c.position > best->position) && (!c.rings.empty() || ring_intact(c.position))) best = &c;
        if (!best) return 0;
        const auto to = best->position;
        for (std::size_t i = 0; i < model_->ranks.size(); ++i) {
            auto& r = *model_->ranks[i];
            r.use();
            check(hipStreamSynchronize(r.stream), "restore the state");
            check(hipMemcpy(r.histories.data(), best->histories[i].data(), best->histories[i].size(), hipMemcpyHostToDevice), "restore the state");
            if (!best->rings.empty()) check(hipMemcpy(r.rings.data(), best->rings[i].data(), best->rings[i].size(), hipMemcpyHostToDevice), "restore the state");
        }
        history_written_ = to;
        if (!best->rings.empty()) ring_written_ = to;
        keep(to);
        return to;
    }

    void prefill(std::span<const std::int32_t> ids, std::span<float> last) override {
        check_input(ids, last.size());
        run(ids, true);
        read(last);
        report_step(ids.size());
    }
    bool prefill_context(std::span<const std::int32_t> ids) override {
        if (ids.size() < 2) return true;
        ids = ids.first(ids.size() - 1);
        check_input(ids, c_.vocab_size);
        run(ids, false);
        return true;
    }
    void decode(std::int32_t token, std::span<float> logits) override { prefill({&token, 1}, logits); }

    bool has_greedy_decode() const override { return true; }
    std::int32_t decode_greedy(std::int32_t token) override {
        check_input({&token, 1}, c_.vocab_size);
        run({&token, 1}, true);
        report_step(1);
        return best_host_[0].id;
    }

    bool has_compact_decode() const override { return true; }
    bool decode_compact(std::int32_t token, const SamplerConfig& s, CompactLogits& few) override {
        if (!s.can_sample_compact()) throw std::logic_error("these sampler settings need all logits");
        check_input({&token, 1}, c_.vocab_size);
        // How far below the best logit a token can still matter. min-p has a hard cut, top-k needs k tokens, and for
        // top-p alone the bound on the omitted tail does the rest.
        gap_ = float(double(s.temperature) * (s.min_p > 0 ? -std::log(double(s.min_p)) + 1e-3 : s.top_k ? 16. : 12.));
        run({&token, 1}, true);
        gap_ = 0;
        report_step(1);
        const auto n = std::uint32_t(list_[2 * kCandidates]);
        if (!n || n > kCandidates) return false;
        found_.resize(n);
        float best = -3e38f;
        for (std::uint32_t i = 0; i < n; ++i) {
            std::memcpy(&found_[i].logit, &list_[2 * i + 1], 4);
            found_[i].id = list_[2 * i];
            best = std::max(best, found_[i].logit);
        }
        std::ranges::sort(found_, {}, &LogitCandidate::id);
        few = {};
        few.candidates = found_;
        few.vocab_size = c_.vocab_size;
        few.omitted_logit_upper = best_host_[0].logit - last_gap_;
        return best == best_host_[0].logit;
    }
    void read_decode_logits(std::span<float> logits) override {
        if (ledger_.poisoned() || logits.size() != c_.vocab_size) throw std::invalid_argument("invalid logits read");
        read(logits);
    }

private:
    struct Checkpoint {
        std::size_t position = 0;
        std::vector<std::vector<std::byte>> histories, rings; // Per rank. The rings follow when they are about to change.
    };
    static constexpr int kRefUpdates = 64;

    Rank& in() { return *model_->ranks.front(); }
    Rank& out() { return *model_->ranks.back(); }

    void check_input(std::span<const std::int32_t> ids, std::size_t logits) const {
        if (ledger_.poisoned()) throw std::runtime_error("reset required after a failed step");
        if (ids.empty() || ids.size() > context_ - position_ || logits != c_.vocab_size)
            throw std::invalid_argument("bad token count, context or logits size");
        for (const auto id : ids) if (id < 0 || std::uint32_t(id) >= c_.vocab_size) throw std::invalid_argument("token out of range");
    }
    bool ring_intact(std::size_t position) const { return swa_prefix_intact(position, ring_written_, c_.window, model_->plan().ring_cells); }
    void keep(std::size_t position) {
        std::erase_if(checkpoints_, [&](const Checkpoint& c) { return c.position > position; });
        ledger_.truncate(position);
        position_ = position;
    }

    void run(std::span<const std::int32_t> ids, bool logits) {
        ledger_.begin_write(ids.size());
        const auto start = Clock::now();
        const bool one = ids.size() == 1;
        for (auto& r : model_->ranks) r->use(), r->profile.begin(r->stream);
        if (one) {
            before_write(1);
            decode_token(ids.front(), logits);
        } else prefill_tokens(ids, logits);
        const auto wall = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        (one ? decode_ms_ : prefill_ms_) += wall;
        (one ? decoded_ : prefilled_) += ids.size();
        if (logits && best_host_[0].bad) throw std::runtime_error("Inkling-2-Mini: nonfinite logits");
        ledger_.commit(ids);
    }
    // Rings of a checkpoint are saved as late as possible: most are never needed.
    void before_write(std::size_t count) {
        const auto end = position_ + count;
        for (auto& c : checkpoints_) {
            if (!c.rings.empty() || !ring_intact(c.position) || swa_prefix_intact(c.position, std::max(ring_written_, end), c_.window, model_->plan().ring_cells)) continue;
            for (auto& r : model_->ranks) {
                r->use();
                check(hipStreamSynchronize(r->stream), "save the KV rings");
                auto& blob = c.rings.emplace_back(r->rings.size());
                check(hipMemcpy(blob.data(), r->rings.data(), blob.size(), hipMemcpyDeviceToHost), "save the KV rings");
            }
        }
        ring_written_ = std::max(ring_written_, end);
        history_written_ = std::max(history_written_, end);
    }

    // ---- The residual state of a visit ----

    static float* block(Rank& r, int index, int pass) { return index == 2 && pass & 1 ? r.other_block : r.blocks[index]; }
    // Input of the attention: up to three outputs (Q, K, V). first_row: token of the chunk.
    static StateArgs attention_input(Rank& r, const Visit& v, int first_row, int position) {
        const auto& l = r.layers[v.physical];
        const auto at = std::size_t(first_row) * kHidden;
        StateArgs a;
        a.position = position;
        a.base = (v.physical == kLoopStart ? r.prelude : r.before) + at;
        a.depth.count = (v.physical + kBlock - 1) / kBlock;
        for (int i = 0; i < a.depth.count; ++i) a.depth.blocks[i] = block(r, i, v.pass) + at;
        // The state in front of a block joins the stack. The first one of the core is the same in every pass.
        if (v.physical % kBlock == 0 && !(v.pass && v.physical == kLoopStart)) a.norm_out = block(r, v.physical / kBlock, v.pass) + at;
        a.outputs = l.full || v.pass ? 3 : 1;
        for (int j = 0; j < a.outputs; ++j) {
            a.query[j] = l.attn_query + (l.full ? j * kHidden : 0);
            a.norm[j] = l.norm[j];
            if (v.pass) a.message[j] = l.messages + j * kHidden;
        }
        if (v.pass) bank(r, v, at, a);
        a.control = l.attention_control;
        return a;
    }
    static void bank(Rank& r, const Visit& v, std::size_t at, StateArgs& a) {
        a.bank = block(r, 2, v.pass - 1) + at;
        a.bank_out = r.bank_out + at;
    }
    // Residual, convolution of the attention output and input of the experts.
    static StateArgs expert_input(Rank& r, const Visit& v, int first_row, int position) {
        const auto& l = r.layers[v.physical];
        const auto at = std::size_t(first_row) * kHidden;
        const bool starts = v.physical % kBlock == 0;
        StateArgs a;
        a.position = position;
        a.z = r.projected;
        a.conv = l.attn_conv;
        a.history = r.slots[v.slot].attn_history;
        a.base = starts ? nullptr : r.before + at;
        a.x_out = r.after + at;
        a.depth.count = v.physical / kBlock + 1;
        for (int i = 0; i < a.depth.count; ++i) a.depth.blocks[i] = block(r, i, v.pass) + at;
        a.outputs = 1;
        a.query[0] = l.ffn_query;
        a.norm[0] = l.ffn_norm;
        if (v.pass) {
            a.message[0] = l.messages + 3 * kHidden;
            bank(r, v, at, a);
        }
        a.control = l.ffn_control;
        return a;
    }
    static void control_scratch(Rank& r, StateArgs& a) {
        for (int j = 0; j < a.outputs; ++j) a.control_scratch[j] = {r.mixed[j], r.messages[j], r.forget[j], r.gain[j], r.counters + 40 + j};
    }
    static StateArgs head_input(Rank& r, int row, int position) {
        const auto at = std::size_t(row) * kHidden;
        StateArgs a;
        a.position = position;
        a.base = r.before + at;
        a.depth.count = 4;
        for (int i = 0; i < 4; ++i) a.depth.blocks[i] = r.blocks[i] + at;
        a.outputs = 1;
        a.query[0] = r.output_query;
        a.norm[0] = r.output_norm;
        a.out[0] = r.head_in;
        return a;
    }
    KvArgs kv_args(Rank& r, const Visit& v, int position) const {
        const auto& l = r.layers[v.physical];
        const auto& s = r.slots[v.slot];
        const auto& p = model_->plan();
        KvArgs a;
        a.q = r.q, a.rel = r.rel, a.k = r.k, a.v = r.v;
        if (l.full) a.k_taps = r.k_taps, a.v_taps = r.v_taps;
        a.k_conv = l.k_conv, a.v_conv = l.v_conv;
        a.k_history = s.k_history, a.v_history = s.v_history;
        a.q_clip = l.q_clip, a.rel_clip = l.rel_clip;
        a.k_cache = s.keys, a.v_cache = s.values;
        a.q8 = p.kv_q8;
        a.cells = int(l.full ? p.max_ctx : p.ring_cells);
        a.position = position;
        a.eps = c_.rms_eps, a.limit = c_.qk_clip, a.rel_limit = c_.rel_clip;
        a.tau_alpha = l.full ? c_.log_scale_alpha : 0;
        a.tau_floor = float(c_.log_scale_floor);
        return a;
    }
    AttentionArgs attention_args(Rank& r, const Visit& v, const KvArgs& k) const {
        AttentionArgs a;
        a.q = r.q, a.rel = r.rel, a.sinks = r.sinks, a.gate = r.gate;
        a.rel_bias = r.layers[v.physical].rel_bias;
        a.k_cache = k.k_cache, a.v_cache = k.v_cache;
        a.q8 = k.q8, a.cells = k.cells, a.position = k.position;
        a.window = r.layers[v.physical].full ? 0 : int(c_.window);
        return a;
    }
    static ExpertArgs expert_args(Rank& r, const LayerWeights& l) {
        ExpertArgs a;
        a.refs = l.refs, a.ids = r.ids;
        a.gate_up_scale = l.up_scale, a.down_scale = l.down_scale;
        a.nvfp4 = l.nvfp4;
        return a;
    }

    // ---- Decode ----

    void decode_token(std::int32_t token, bool logits) {
        const int position = int(position_);
        decode_routes_ += kSchedule.size() * kActive;
        publish_moves();
        model_->embed({&token, 1}, model_->embedding[0].get());
        for (std::size_t i = 0; i < model_->ranks.size(); ++i) {
            auto& r = *model_->ranks[i];
            r.use();
            if (i) receive(r, *model_->ranks[i - 1]);
            else check(runtime::copy_pinned(r.before, model_->embedding[0].device(), kRowBytes, hipMemcpyHostToDevice, r.stream), "upload the token");
            decode_visits(r, position, logits, i + 1 < model_->ranks.size());
        }
        // Without logits only the last GPU is still busy. Nothing on the host waits for it, except the tables below.
        if (!logits) check(out().done.finish(out().stream), "run the model");
        position_ += 1;
        for (auto& r : model_->ranks) finish_profile(*r);
        if (in().own_cache) settle_cache(in());
        else if (adapt_) adapt(false);
    }
    void settle_cache(Rank& r) {
        r.use();
        for (auto& cache : r.cache) if (cache) cache.residency.next_token();
        for (std::size_t i = 0; i < kSchedule.size(); ++i) {
            const auto& l = r.layers[kSchedule[i].physical];
            if (l.cache_layer < 0) continue;
            auto& places = r.cache[l.nvfp4 ? 0 : 1].residency;
            for (int k = 0; k < kActive; ++k) {
                const int e = route_log_[i * kActive + std::size_t(k)];
                if (e < 0 || e >= kExperts) throw std::runtime_error("Inkling-2-Mini: invalid route");
                places.used(l.cache_layer * kExperts + e);
                const bool missed = places.slot(l.cache_layer * kExperts + e) < 0;
                cold_ += missed;
                experts_.misses += missed;
            }
            routed_ += kActive;
        }
        for (auto& cache : r.cache) if (cache) cache.settle(r.stream);
    }

    void decode_visits(Rank& r, int position, bool logits, bool send) {
        const auto s = r.stream;
        const LayerWeights* last = nullptr; // Its experts are done, but not added to the state yet.
        int last_slot = 0;
        std::uint32_t cold = 0;
        bool started[2] = {};
        const auto add_experts = [&](StateArgs& a) {
            a.base = r.after;
            a.routes = r.routes;
            a.routes_host = cold_rows_.device();
            a.route_w = r.route_weights;
            a.cold = cold;
            a.conv = last->ffn_conv;
            a.history = r.slots[last_slot].ffn_history;
            last = nullptr;
        };
        for (const auto& v : kSchedule) {
            if (v.physical < r.first || v.physical >= r.last) continue;
            const auto& l = r.layers[v.physical];
            if (restarts_core(c_, v)) {
                StateArgs a;
                a.position = position;
                add_experts(a);
                a.norm_out = r.bank_out;
                launch_state(s, a, 1);
                r.profile.mark(s, "state");
            }
            auto a = attention_input(r, v, 0, position);
            if (last) {
                a.x_out = const_cast<float*>(a.base);
                add_experts(a);
            }
            for (int j = 0; j < a.outputs; ++j) a.out[j] = r.in[j];
            control_scratch(r, a);
            launch_state(s, a, 1);
            r.profile.mark(s, v.pass ? "state+control" : "state");
            const float* x[3] = {r.in[0], a.outputs == 3 ? r.in[1] : r.in[0], a.outputs == 3 ? r.in[2] : r.in[0]};
            const GemvPart parts[] = {{l.q, x[0], r.q, kQ, kWeightQ8}, {l.gate, x[0], r.gate, kQ, kWeightQ8},
                                      {l.k, x[1], r.k, kKv, kWeightQ8}, {l.v, x[2], r.v, kKv, kWeightQ8},
                                      {l.rel, x[0], r.rel, kRel, kWeightQ8}, {l.sink, x[0], r.sinks, kHeads, kWeightBf16},
                                      {l.k_taps, x[1], r.k_taps, kKvHeads * kTaps, kWeightBf16},
                                      {l.v_taps, x[2], r.v_taps, kKvHeads * kTaps, kWeightBf16}};
            launch_gemv(s, parts, l.full ? 8 : 6, kHidden);
            r.profile.mark(s, "projections");
            const auto k = kv_args(r, v, position);
            launch_kv(s, k, 1);
            r.profile.mark(s, "kv");
            launch_attention(s, attention_args(r, v, k), r.partial, r.counters, r.attended);
            r.profile.mark(s, l.full ? "attention full" : "attention");
            const GemvPart o{l.o, r.attended, r.projected, kHidden, kWeightQ8};
            launch_gemv(s, &o, 1, kQ);
            r.profile.mark(s, "attn output");
            auto e = expert_input(r, v, 0, position);
            e.out[0] = r.ffn_in;
            control_scratch(r, e);
            launch_state(s, e, 1);
            r.profile.mark(s, v.pass ? "state+control" : "state");
            auto* host = l.resident || r.own_cache ? nullptr : route_host_.device();
            RouteCache cache;
            if (l.cache_layer >= 0) {
                const int kind = l.nvfp4 ? 0 : 1;
                cache = {r.cache[kind].view(), r.picks, route_log_.device() + (&v - kSchedule.data()) * kActive, l.cache_layer, !std::exchange(started[kind], true)};
            }
            launch_route(s, l.router, l.router_bias, r.ffn_in, r.router_logits, r.counters + 32, r.ids, r.route_weights,
                         c_.expert_scale, host, ++route_sequence_, cache);
            r.profile.mark(s, "router");
            auto args = expert_args(r, l);
            if (cache.picks) args.picks = cache.picks;
            launch_expert_up(s, args, r.ffn_in, r.hidden);
            r.profile.mark(s, l.nvfp4 ? "expert up" : "expert up q8");
            launch_expert_down(s, args, r.hidden, r.routes);
            r.profile.mark(s, l.nvfp4 ? "expert down" : "expert down q8");
            cold = host ? cold_experts(r, v.physical) : 0;
            last = &l;
            last_slot = v.slot;
        }
        StateArgs a = logits && r.output ? head_input(r, 0, position) : StateArgs{};
        a.position = position;
        add_experts(a);
        if (send) a.x_out = r.before;
        launch_state(s, a, 1);
        r.profile.mark(s, "state");
        if (send) send_state(r, 1, 0);
        if (logits && r.output) launch_logits(r);
    }

    // Waits for the routes of a layer and computes the experts that are not in VRAM. The GPU has the others in its queue.
    std::uint32_t cold_experts(Rank& r, int layer) {
        r.done.submit(r.stream);
        const auto start = Clock::now();
        auto* flag = reinterpret_cast<volatile std::uint32_t*>(&route_host_[0].sequence);
        for (unsigned spins = 1; *flag != route_sequence_; ++spins) {
            _mm_pause();
            if ((spins & 0xfff) == 0 && Clock::now() - start > std::chrono::milliseconds(500)) {
                check(hipStreamSynchronize(r.stream), "wait for the router");
                if (*flag != route_sequence_) throw std::runtime_error("Inkling-2-Mini: the router did not answer");
            }
        }
        _mm_lfence();
        auto& l = r.layers[layer];
        std::uint32_t cold = 0;
        int list[kActive], n = 0;
        constexpr float decay = 1.f / 256;
        for (float& u : l.use) u *= 1 - decay;
        for (int k = 0; k < kActive; ++k) {
            const auto e = route_host_[0].ids[k];
            if (e < 0 || e >= kExperts) throw std::runtime_error("Inkling-2-Mini: invalid route");
            l.use[e] += decay;
            if (!l.host_refs[e].gate_up) cold |= 1u << k, list[n++] = k;
        }
        routed_ += kActive;
        cold_ += n;
        experts_.misses += std::uint64_t(n);
        experts_.cpu_fallbacks += std::uint64_t(n);
        if (!n) return 0;
        const auto begin = Clock::now();
        const auto isa = best_expert_isa();
        const auto matrix = [&](int k, bool down) {
            const int e = route_host_[0].ids[k];
            return down ? ExpertMatrix{l.down_file + e * l.down_bytes(), l.nvfp4, kFf, l.down_scale_host[e]}
                        : ExpertMatrix{l.up_file + e * l.up_bytes(), l.nvfp4, kHidden, l.up_scale_host[e]};
        };
        to_lanes(l.nvfp4, route_host_[0].x, kHidden, lanes_.data());
        constexpr int kParts = 16;
        model_->workers->run(std::size_t(n) * kParts, [&](std::size_t i) {
            const int k = list[i / kParts], from = int(i % kParts) * (kFf / kParts), to = from + kFf / kParts;
            const auto m = matrix(k, false);
            auto* y = wide_[k].data();
            lane_gemv(isa, m, from, to, lanes_.data(), y);
            lane_gemv(isa, m, kFf + from, kFf + to, lanes_.data(), y);
            lane_situ(isa, y + from, y + kFf + from, hidden_[k].data() + from, kFf / kParts);
        });
        for (int i = 0; i < n; ++i) to_lanes(l.nvfp4, hidden_[list[i]].data(), kFf, hidden_lanes_[list[i]].data());
        model_->workers->run(std::size_t(n) * kParts, [&](std::size_t i) {
            const int k = list[i / kParts], from = int(i % kParts) * (kHidden / kParts);
            alignas(64) float y[kHidden / kParts];
            auto m = matrix(k, true);
            m.data += std::size_t(from) * m.row_bytes();
            lane_gemv(isa, m, 0, kHidden / kParts, hidden_lanes_[k].data(), y);
            std::memcpy(cold_rows_.get() + std::size_t(k) * kHidden + from, y, sizeof(y));
        });
        _mm_sfence();
        cold_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        return cold;
    }

    void launch_logits(Rank& r) {
        const auto s = r.stream;
        launch_head(s, r.head, r.head_in, r.logits, int(c_.vocab_size), c_.logit_cap);
        launch_argmax(s, r.logits, int(c_.vocab_size), r.best_parts, r.best);
        last_gap_ = gap_;
        if (gap_ > 0) {
            launch_fill(s, reinterpret_cast<float*>(r.found), 4);
            launch_candidates(s, r.logits, int(c_.vocab_size), r.best, gap_, r.found, list_.device(), kCandidates);
            check(runtime::copy_pinned(list_.device() + 2 * kCandidates, r.found, 16, hipMemcpyDeviceToHost, s), "read the logits");
        }
        check(runtime::copy_pinned(best_host_.device(), r.best, 16, hipMemcpyDeviceToHost, s), "read the token");
        r.profile.mark(s, "head");
        check(r.done.finish(s), "run the model");
    }
    void read(std::span<float> logits) {
        auto& r = out();
        r.use();
        // A kernel copies them: the DMA engine may still be busy with the experts of ExpertCache::fill().
        check(runtime::copy_pinned(logits_host_.device(), r.logits, logits.size_bytes(), hipMemcpyDeviceToHost, r.stream), "read the logits");
        check(hipStreamSynchronize(r.stream), "read the logits");
        std::memcpy(logits.data(), logits_host_.get(), logits.size_bytes());
    }

    // ---- From the first GPU to the second: the state and the three saved blocks ----

    static constexpr int kSent = 4;
    void send_state(Rank& r, int rows, int side) {
        const auto bytes = std::size_t(rows) * kRowBytes;
        const float* from[kSent] = {r.before, r.blocks[0], r.blocks[1], block(r, 2, int(c_.loop_count) - 1)};
        for (int i = 0; i < kSent; ++i)
            check(runtime::copy_pinned(model_->staging[side].device() + i * bytes, from[i], bytes, hipMemcpyDeviceToHost, r.stream), "send the state");
        r.profile.mark(r.stream, "send");
        if (rows == 1) check(r.done.finish(r.stream), "send the state");
    }
    void receive(Rank& r, Rank&, int rows = 1, int side = 0) {
        const auto bytes = std::size_t(rows) * kRowBytes;
        float* to[kSent] = {r.before, r.blocks[0], r.blocks[1], r.blocks[2]};
        r.use();
        for (int i = 0; i < kSent; ++i)
            check(runtime::copy_pinned(to[i], model_->staging[side].device() + i * bytes, bytes, hipMemcpyHostToDevice, r.stream), "receive the state");
        r.profile.mark(r.stream, "receive");
    }

    // ---- Prefill ----

    void prefill_tokens(std::span<const std::int32_t> ids, bool logits) {
        settle_moves();
        const bool dual = model_->ranks.size() > 1;
        auto &first = in(), &second = out();
        std::size_t total = ids.size(), at = 0;
        // With two GPUs the first one is a chunk ahead.
        struct Chunk { std::span<const std::int32_t> ids; int position; };
        std::vector<Chunk> chunks;
        const bool lent = adapt_ && first.lent_rows && total > std::size_t(model_->chunk);
        // Chunks of about the same length, in whole attention batches.
        const auto longest = std::size_t(lent ? first.lent_rows : model_->chunk), count = (total + longest - 1) / longest;
        const auto batch = std::size_t(model_->batch()), even = std::min(longest, ((total + count - 1) / count + batch - 1) / batch * batch);
        for (auto& cache : first.cache) if (cache) cache.finish();
        if (lent) lend_slots(first, int(even));
        if (first.own_cache) {
            first.use();
            Model::sync_refs(first);
            for (int i = first.first; i < first.last; ++i)
                if (auto& l = first.layers[i]; l.cache_layer >= 0)
                    check(hipMemcpyAsync(l.refs, l.host_refs.data(), sizeof(l.host_refs), hipMemcpyHostToDevice, first.stream), "update the expert table");
            check(hipStreamSynchronize(first.stream), "update the expert table");
        }
        for (; at < total; at += chunks.back().ids.size()) chunks.push_back({ids.subspan(at, std::min(even, total - at)), int(position_ + at)});
        const auto start = [&](std::size_t i) {
            const auto& c = chunks[i];
            const int side = int(i & 1), rows = int(c.ids.size());
            received_[side].wait();
            embedded_[side].wait();
            model_->embed(c.ids, model_->embedding[side].get());
            before_write(c.ids.size());
            first.use();
            check(hipMemcpyAsync(first.before, model_->embedding[side].get(), rows * kRowBytes, hipMemcpyHostToDevice, first.stream), "upload the tokens");
            embedded_[side].record(first.stream);
            prefill_visits(first, rows, c.position);
            if (dual) {
                send_state(first, rows, side);
                sent_[side].record(first.stream);
            }
            (void)hipStreamQuery(first.stream);
            position_ += c.ids.size();
        };
        start(0);
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            const int rows = int(chunks[i].ids.size());
            if (dual) {
                if (i + 1 < chunks.size()) start(i + 1);
                first.use();
                sent_[i & 1].wait();
                receive(second, first, rows, int(i & 1));
                received_[i & 1].record(second.stream);
                prefill_visits(second, rows, chunks[i].position);
                (void)hipStreamQuery(second.stream);
            } else if (i) start(i);
        }
        second.use();
        if (logits) {
            launch_state(second.stream, head_input(second, int(chunks.back().ids.size()) - 1, int(position_) - 1), 1);
            second.profile.mark(second.stream, "state");
            launch_logits(second);
        } else check(second.done.finish(second.stream), "run the model");
        static_cast<ChunkRows&>(first) = first.usual;
        for (auto& r : model_->ranks) finish_profile(*r);
        if (first.own_cache) {
            if (adapt_ && total >= 8) adapt_cache(first);
        } else if (adapt_ && total >= 8) adapt(true);
    }

    // Fills the slots that were lent and gives others to experts the prompt used more.
    void adapt_cache(Rank& r) {
        r.use();
        for (int kind = 0; kind < 2; ++kind) {
            auto& cache = r.cache[kind];
            if (!cache) continue;
            auto& places = cache.residency;
            auto& free = r.lent[kind];
            if (!free.empty()) { // Experts that lost their slot without a copy in RAM come back from the file.
                std::vector<const LayerWeights*> layers;
                for (int i = r.first; i < r.last; ++i) if (r.layers[i].cache_layer >= 0 && r.layers[i].nvfp4 == (kind == 0)) layers.push_back(&r.layers[i]);
                Bytes at = 0;
                int side = 0;
                for (int e = 0; e < places.experts(); ++e) {
                    if (places.slot(e) >= 0 || places.record(e) >= 0) continue;
                    const auto& l = *layers[std::size_t(e / kExperts)];
                    if (at + l.pair_bytes() > model_->stage_bytes()) {
                        side ^= 1, at = 0;
                        check(hipStreamSynchronize(r.copies), "move experts");
                    }
                    auto* host = model_->staging[side].get() + at;
                    at += l.pair_bytes();
                    model_->workers->copy(host, l.up_file + e % kExperts * l.up_bytes(), l.up_bytes());
                    model_->workers->copy(host + l.up_bytes(), l.down_file + e % kExperts * l.down_bytes(), l.down_bytes());
                    check(hipMemcpyAsync(cache.slot(free.back()), host, l.pair_bytes(), hipMemcpyHostToDevice, r.copies), "move an expert");
                    places.put(e, free.back());
                    free.pop_back();
                }
                check(hipStreamSynchronize(r.copies), "move experts");
            }
            // The lent slots fill while the answer starts. Without them the prompt was short, and some experts change places.
            if (free.empty()) cache.improve({});
            else cache.fill(std::exchange(free, {}));
            cache.publish(r.stream);
        }
    }

    // Takes the memory of the last expert slots for the rows of a long prompt. adapt() fills the slots again.
    void lend_slots(Rank& r, int rows) {
        r.use();
        ChunkRows lent;
        const auto end = std::uintptr_t(r.experts.data() + r.experts.size());
        auto* base = reinterpret_cast<std::uint8_t*>((end - Model::lay_out_rows(r, lent, rows, nullptr)) & ~std::uintptr_t(255));
        for (const bool nvfp4 : {true, false}) for (auto& slot : r.expert_slots[nvfp4 ? 0 : 1]) {
            if (slot.data + Model::slot_bytes(nvfp4) <= base) continue;
            if (r.own_cache) {
                r.lent[nvfp4 ? 0 : 1].push_back(int(&slot - r.expert_slots[nvfp4 ? 0 : 1].data()));
                continue;
            }
            if (slot.layer >= 0) set_ref(r, slot.layer, slot.expert, {});
            slot.layer = slot.expert = -1;
        }
        // An expert of a lent slot without a copy in RAM takes the slot of the coldest one that has a copy. The copy in VRAM
        // is done before the rows are written, and no expert has to come back from the file after the prompt.
        for (int kind = 0; r.own_cache && kind < 2; ++kind) {
            auto& cache = r.cache[kind];
            auto& places = cache.residency;
            if (r.lent[kind].empty()) continue;
            std::vector<char> lent(std::size_t(places.slots()));
            for (const int s : r.lent[kind]) lent[std::size_t(s)] = 1;
            const auto order = places.coldest(places.slots());
            auto next = order.begin();
            for (const int s : r.lent[kind]) {
                const int e = places.holder(s);
                if (e >= 0 && places.record(e) < 0) {
                    while (next != order.end() && (lent[std::size_t(*next)] || places.record(places.holder(*next)) < 0)) ++next;
                    if (next != order.end()) {
                        check(hipMemcpyAsync(cache.slot(*next), cache.slot(s), cache.bytes(), hipMemcpyDeviceToDevice, r.stream), "move an expert");
                        places.put(e, *next++);
                    }
                }
                places.vacate(s);
            }
        }
        Model::lay_out_rows(r, lent, rows, base);
        static_cast<ChunkRows&>(r) = lent;
    }

    void prefill_visits(Rank& r, int rows, int position) {
        for (const auto& v : kSchedule) {
            if (v.physical < r.first || v.physical >= r.last) continue;
            for (int m = 0; m < rows; m += model_->batch()) attention_batch(r, v, m, std::min(model_->batch(), rows - m), position + m);
            experts_batch(r, v, rows, position);
            r.done.submit(r.stream);
        }
    }

    // Controllers as matrix products over the batch. `out16` and `out` get the normalized rows.
    void control_batch(Rank& r, const StateArgs& a, int M, _Float16* const (&out16)[3], float* const (&out)[3]) {
        const auto s = r.stream;
        const auto bytes = [](const float* p) { return reinterpret_cast<const std::uint8_t*>(p); };
        GemmPart down[3], gates[6];
        ControlOut parts[3];
        for (int j = 0; j < a.outputs; ++j) {
            down[j] = {bytes(a.control.down[j]), r.joined[j], r.rank16[j], kRank, true};
            gates[2 * j] = {bytes(a.control.forget[j]), r.rank16[j], r.forget[j], kHidden, false};
            gates[2 * j + 1] = {bytes(a.control.gain[j]), r.rank16[j], r.gain[j], kHidden, false};
            parts[j] = {r.mixed[j], r.messages[j], r.forget[j], r.gain[j], a.norm[j], out[j], out16[j]};
        }
        launch_gemm(s, Packed::F32, down, a.outputs, M, 2 * kHidden);
        launch_gemm(s, Packed::F32, gates, 2 * a.outputs, M, kRank);
        launch_control(s, parts, a.outputs, M);
        r.profile.mark(s, "control");
    }
    static void use_matrices(Rank& r, StateArgs& a) {
        for (int j = 0; j < a.outputs; ++j) a.mixed[j] = r.mixed[j], a.messages[j] = r.messages[j], a.joined[j] = r.joined[j];
    }

    void attention_batch(Rank& r, const Visit& v, int row, int M, int position) {
        const auto s = r.stream;
        const auto& l = r.layers[v.physical];
        auto a = attention_input(r, v, row, position);
        if (v.pass) use_matrices(r, a);
        else for (int j = 0; j < a.outputs; ++j) a.out16[j] = r.in16[j];
        launch_state(s, a, M);
        r.profile.mark(s, "state");
        if (v.pass) control_batch(r, a, M, r.in16, {nullptr, nullptr, nullptr});
        const _Float16* x[3] = {r.in16[0], a.outputs == 3 ? r.in16[1] : r.in16[0], a.outputs == 3 ? r.in16[2] : r.in16[0]};
        const GemmPart parts[] = {{l.q, x[0], r.q, kQ}, {l.gate, x[0], r.gate, kQ}, {l.k, x[1], r.k, kKv}, {l.v, x[2], r.v, kKv}, {l.rel, x[0], r.rel, kRel}};
        launch_gemm(s, Packed::Q8_0, parts, 5, M, kHidden);
        const GemmPart small[] = {{l.sink, x[0], r.sinks, kHeads}, {l.k_taps, x[1], r.k_taps, kKvHeads * kTaps}, {l.v_taps, x[2], r.v_taps, kKvHeads * kTaps}};
        launch_gemm(s, Packed::Bf16, small, l.full ? 3 : 1, M, kHidden);
        r.profile.mark(s, "projections");
        const auto k = kv_args(r, v, position);
        launch_kv(s, k, M);
        launch_to_half(s, r.rel, r.rel16, std::size_t(M) * kRel);
        const GemmPart bias{reinterpret_cast<const std::uint8_t*>(l.rel_bias), r.rel16, r.bias, kRelExtent};
        launch_gemm(s, Packed::F32, &bias, 1, M * kHeads, kRelDim);
        r.profile.mark(s, "kv");
        launch_attention_batch(s, attention_args(r, v, k), r.bias, r.attended16, M);
        r.profile.mark(s, l.full ? "attention full" : "attention");
        const auto& slot = r.slots[v.slot];
        if (M > 1) {
            const HistoryCopy copies[4] = {{r.k, slot.k_history, kKv}, {r.v, slot.v_history, kKv}};
            launch_save_history(s, copies, 2, M, position);
        }
        const GemmPart o{l.o, r.attended16, r.projected, kHidden};
        launch_gemm(s, Packed::Q8_0, &o, 1, M, kQ);
        r.profile.mark(s, "attn output");
        auto e = expert_input(r, v, row, position);
        const auto at = std::size_t(row) * kHidden;
        if (v.pass) use_matrices(r, e);
        else e.out[0] = r.ffn_in + at, e.out16[0] = r.ffn_in16 + at;
        launch_state(s, e, M);
        r.profile.mark(s, "state");
        if (v.pass) control_batch(r, e, M, {r.ffn_in16 + at, nullptr, nullptr}, {r.ffn_in + at, nullptr, nullptr});
        if (M > 1) {
            const HistoryCopy copy[4] = {{r.projected, slot.attn_history, kHidden}};
            launch_save_history(s, copy, 1, M, position);
        }
    }

    void experts_batch(Rank& r, const Visit& v, int rows, int position) {
        const auto s = r.stream;
        auto& l = r.layers[v.physical];
        launch_router_batch(s, l.router, r.ffn_in, r.router_logits, rows);
        launch_topk_batch(s, r.router_logits, l.router_bias, c_.expert_scale, r.ids, r.route_weights, rows);
        launch_route_build(s, r.ids, rows, r.perm, r.tiles, r.n_tiles, l.resident ? nullptr : counts_.device());
        r.profile.mark(s, "router");
        const auto launch = [&](const ExpertRef* refs) {
            auto a = expert_args(r, l);
            a.refs = refs;
            launch_expert_batch_up(s, a, r.tiles, r.n_tiles, r.perm, r.ffn_in16, r.hidden16, rows);
            r.profile.mark(s, l.nvfp4 ? "expert up" : "expert up q8");
            launch_expert_batch_down(s, a, r.tiles, r.n_tiles, r.perm, r.hidden16, r.routes, rows);
            r.profile.mark(s, l.nvfp4 ? "expert down" : "expert down q8");
        };
        if (!l.resident) r.done.arm(s);
        const auto sent = l.resident ? std::vector<int>{} : prefetch_experts(r, l, rows, launch);
        launch(l.refs);
        if (!l.resident) {
            r.done.submit(s);
            check(r.done.wait(s), "wait for the router");
            stream_experts(r, l, rows, launch, sent);
        }
        launch_reduce_routes(s, r.routes, r.route_weights, r.reduced, rows);
        StateArgs a;
        a.position = position;
        a.z = r.reduced;
        a.conv = l.ffn_conv;
        a.history = r.slots[v.slot].ffn_history;
        a.base = r.after;
        a.x_out = v.physical + 1 == kLoopStart ? r.prelude : r.before;
        if (v.physical + 1 == kLoopEnd && v.pass + 1u < c_.loop_count) a.norm_out = r.bank_out;
        launch_state(s, a, rows);
        if (rows > 1) {
            const HistoryCopy copy[4] = {{r.reduced, r.slots[v.slot].ffn_history, kHidden}};
            launch_save_history(s, copy, 1, rows, position);
        }
        r.profile.mark(s, "state");
    }

    // Copies the experts of this chunk that are not in VRAM into two buffers in turn and runs them from there.
    template<class Launch> void stream_experts(Rank& r, LayerWeights& l, int rows, const Launch& launch, const std::vector<int>& sent) {
        const float weight = 1 - std::pow(1 - 1.f / 256, float(rows));
        auto* cache = l.cache_layer >= 0 ? &r.cache[l.nvfp4 ? 0 : 1] : nullptr;
        const auto index = [&](int e) { return l.cache_layer * kExperts + e; };
        // A long prompt says as much as the tokens that uses are remembered for, not more.
        const float share = std::min(1.f, float(runtime::ExpertResidency::kMemory) / float(rows));
        if (cache && l.cache_layer == 0) cache->residency.next_token(float(rows) * share);
        std::vector<int> missing;
        for (int e = 0; e < kExperts; ++e) {
            const int n = counts_[e];
            if (cache && n) cache->residency.used(index(e), float(n) * share);
            l.use[e] += weight * (float(n) / float(rows) - l.use[e]);
            if (n && !l.host_refs[e].gate_up && std::ranges::find(sent, e) == sent.end()) missing.push_back(e);
        }
        const auto most = per_buffer(l);
        for (std::size_t i = 0; i < missing.size(); i += most) send_experts(r, l, std::span(missing).subspan(i, std::min(most, missing.size() - i)), launch);
    }
    // A long chunk needs nearly every expert. The most used of those outside VRAM go over PCIe while the GPU still works on
    // the attention, and run right after the router: the copies of the others then overlap the experts in VRAM.
    template<class Launch> std::vector<int> prefetch_experts(Rank& r, const LayerWeights& l, int rows, const Launch& launch) {
        if (l.cache_layer < 0 || rows < kPrefetchRows) return {};
        const auto& places = r.cache[l.nvfp4 ? 0 : 1].residency;
        std::vector<int> outside;
        for (int e = 0; e < kExperts; ++e) if (!l.host_refs[e].gate_up) outside.push_back(e);
        const auto most = per_buffer(l), n = std::min(outside.size(), 2 * most);
        std::ranges::partial_sort(outside, outside.begin() + std::ptrdiff_t(n), [&](int a, int b) {
            const float x = places.use(l.cache_layer * kExperts + a), y = places.use(l.cache_layer * kExperts + b);
            return x != y ? x > y : a < b;
        });
        outside.resize(n);
        for (std::size_t i = 0; i < n; i += most) send_experts(r, l, std::span(outside).subspan(i, std::min(most, n - i)), launch);
        return outside;
    }
    static constexpr int kPrefetchRows = 512;
    static constexpr Bytes kTable = DeviceMemory::round(kExperts * sizeof(ExpertRef)); // In front of the experts of a buffer.
    std::size_t per_buffer(const LayerWeights& l) const { return std::size_t((model_->stage_bytes() - kTable) / l.pair_bytes()); }
    // One buffer: its table and experts go to the GPU, from pinned RAM or through the staging memory, and run there.
    template<class Launch> void send_experts(Rank& r, const LayerWeights& l, std::span<const int> experts, const Launch& launch) {
        constexpr Bytes table = kTable;
        auto* cache = l.cache_layer >= 0 ? &r.cache[l.nvfp4 ? 0 : 1] : nullptr;
        const int side = stream_side_ ^= 1;
        copied_[side].wait();
        auto* host = model_->staging[side].get();
        const auto n = experts.size();
        auto* refs = reinterpret_cast<ExpertRef*>(host);
        std::fill_n(refs, kExperts, ExpertRef{});
        constexpr Bytes part = 256 << 10;
        const auto up_parts = std::size_t((l.up_bytes() + part - 1) / part), down_parts = std::size_t((l.down_bytes() + part - 1) / part);
        for (std::size_t k = 0; k < n; ++k) {
            const auto at = table + k * l.pair_bytes();
            refs[experts[k]] = {r.stage[side] + at, r.stage[side] + at + l.up_bytes()};
        }
        const auto record = [&](std::size_t k) { return cache ? cache->residency.record(l.cache_layer * kExperts + experts[k]) : -1; };
        bool from_file = false;
        for (std::size_t k = 0; k < n; ++k) from_file |= record(k) < 0;
        if (from_file) model_->workers->run(n * (up_parts + down_parts), [&](std::size_t j) {
            const auto k = j / (up_parts + down_parts), p = j % (up_parts + down_parts);
            const auto e = experts[k];
            if (record(k) >= 0) return;
            const bool down = p >= up_parts;
            const auto at = (down ? p - up_parts : p) * part, bytes = std::min(part, (down ? l.down_bytes() : l.up_bytes()) - at);
            std::memcpy(host + table + k * l.pair_bytes() + (down ? l.up_bytes() : 0) + at,
                        (down ? l.down_file + e * l.down_bytes() : l.up_file + e * l.up_bytes()) + at, bytes);
        });
        r.stage_used[side].block(r.copies);
        if (!cache) check(hipMemcpyAsync(r.stage[side], host, table + n * l.pair_bytes(), hipMemcpyHostToDevice, r.copies), "copy experts");
        else {
            check(hipMemcpyAsync(r.stage[side], host, table, hipMemcpyHostToDevice, r.copies), "copy experts");
            for (std::size_t k = 0; k < n; ++k) {
                const auto at = table + k * l.pair_bytes();
                const auto* from = record(k) >= 0 ? cache->record(record(k)) : host + at;
                check(hipMemcpyAsync(r.stage[side] + at, from, l.pair_bytes(), hipMemcpyHostToDevice, r.copies), "copy experts");
            }
        }
        copied_[side].record(r.copies);
        copied_[side].block(r.stream);
        launch(reinterpret_cast<const ExpertRef*>(r.stage[side]));
        r.stage_used[side].record(r.stream);
        (void)hipStreamQuery(r.stream);
        streamed_ += n;
    }

    // ---- Which experts stay in VRAM ----

    // Replaces the experts in the cache slots that are used less than others outside. After a prompt many at once, between
    // the tokens of an answer one at a time and without waiting.
    void adapt(bool all) {
        auto& r = in();
        if (!r.cached || (!all && !moves_.empty())) return;
        r.use();
        for (int kind = 0; kind < 2; ++kind) {
            auto& slots = r.expert_slots[kind];
            if (slots.empty()) continue;
            struct Wanted { float use; int layer, expert; };
            std::vector<Wanted> outside;
            for (int i = r.first; i < r.last; ++i) {
                const auto& l = r.layers[i];
                if (l.resident || l.nvfp4 != (kind == 0)) continue;
                for (int e = 0; e < kExperts; ++e) if (!l.host_refs[e].gate_up) outside.push_back({l.use[e], i, e});
            }
            std::vector<CacheSlot*> inside;
            for (auto& s : slots) inside.push_back(&s);
            const auto use = [&](const CacheSlot* s) { return s->layer < 0 ? -1.f : r.layers[s->layer].use[s->expert]; };
            const auto most = std::min<std::size_t>({all ? std::size_t(128) : std::size_t(1), outside.size(), inside.size()});
            std::ranges::partial_sort(outside, outside.begin() + std::ptrdiff_t(most), std::greater{}, &Wanted::use);
            std::ranges::partial_sort(inside, inside.begin() + std::ptrdiff_t(most), std::less{}, use);
            for (std::size_t i = 0; i < most; ++i) {
                // Not for small differences: a copy costs about as much as four runs on the CPU.
                if (outside[i].use < use(inside[i]) * 1.2f + (all ? .01f : .02f)) break;
                move(r, *inside[i], outside[i].layer, outside[i].expert);
            }
        }
        if (all) {
            settle_moves();
            return;
        }
        for (auto& m : moves_) m->copied.record(r.copies);
        if (!moves_.empty()) (void)hipStreamQuery(r.copies);
    }
    void move(Rank& r, CacheSlot& slot, int layer, int expert) {
        if (slot.layer >= 0) set_ref(r, slot.layer, slot.expert, {});
        slot.layer = slot.expert = -1;
        const auto& l = r.layers[layer];
        const auto bytes = l.pair_bytes();
        if (move_at_ + bytes > model_->stage_bytes()) {
            move_side_ ^= 1;
            move_at_ = 0;
            check(hipStreamSynchronize(r.copies), "move experts");
        }
        // Staging is free: prefill has ended and decode uses it only between two GPUs, where nothing moves.
        r.stage_used[move_side_].wait();
        auto* host = model_->staging[move_side_].get() + move_at_;
        move_at_ += bytes;
        model_->workers->copy(host, l.up_file + expert * l.up_bytes(), l.up_bytes());
        model_->workers->copy(host + l.up_bytes(), l.down_file + expert * l.down_bytes(), l.down_bytes());
        check(hipMemcpyAsync(slot.data, host, bytes, hipMemcpyHostToDevice, r.copies), "move an expert");
        auto& m = *moves_.emplace_back(std::make_unique<Moved>());
        m.slot = &slot, m.layer = layer, m.expert = expert;
        ++moved_;
    }
    void set_ref(Rank& r, int layer, int expert, const ExpertRef& ref) {
        auto& l = r.layers[layer];
        l.host_refs[expert] = ref;
        if (ref_at_ == kRefUpdates) {
            check(hipStreamSynchronize(r.stream), "update the expert table");
            ref_at_ = 0;
        }
        auto& staged = ref_updates_[ref_at_++];
        staged = ref;
        check(runtime::copy_pinned(l.refs + expert, ref_updates_.device() + (&staged - ref_updates_.get()), sizeof(ref), hipMemcpyHostToDevice, r.stream),
              "update the expert table");
    }
    void publish(Moved& m) {
        auto& r = in();
        const auto& l = r.layers[m.layer];
        m.slot->layer = m.layer, m.slot->expert = m.expert;
        set_ref(r, m.layer, m.expert, {m.slot->data, m.slot->data + l.up_bytes()});
    }
    void publish_moves() { // Those that have arrived.
        if (moves_.empty()) return;
        in().use();
        std::erase_if(moves_, [&](auto& m) {
            if (!m->copied.done()) return false;
            publish(*m);
            return true;
        });
    }
    void settle_moves() {
        if (moves_.empty()) return;
        in().use();
        check(hipStreamSynchronize(in().copies), "move experts");
        for (auto& m : moves_) publish(*m);
        moves_.clear();
        move_at_ = 0;
    }

    // ---- Statistics on stderr ----

    void finish_profile(Rank& r) {
        if (!r.profile.on) return;
        r.use();
        check(hipStreamSynchronize(r.stream), "profile");
        r.profile.collect();
    }
    void report_step(std::size_t tokens) {
        if (tokens > 1 && stats_) report();
    }
    void report() {
        if (stats_ && prefilled_) std::fprintf(stderr, "[inkling2] prefill: %zu tokens, %.1f ms, %.1f tok/s, %zu experts streamed\n", prefilled_, prefill_ms_, 1000. * double(prefilled_) / prefill_ms_, streamed_);
        if (stats_ && decoded_)
            std::fprintf(stderr, "[inkling2] decode: %zu tokens, %.3f ms each, cold experts %zu of %zu (hit rate %.1f%%), %.3f ms each on the CPU, %zu moved\n",
                         decoded_, decode_ms_ / double(decoded_), cold_, routed_, routed_ ? 100. - 100. * double(cold_) / double(routed_) : 100., cold_ ? cold_ms_ / double(cold_) : 0., moved_);
        for (auto& r : model_->ranks) r->profile.print(prefilled_ ? "[inkling2] prefill" : "[inkling2] decode");
        prefilled_ = decoded_ = cold_ = routed_ = moved_ = streamed_ = 0;
        prefill_ms_ = decode_ms_ = cold_ms_ = 0;
    }

    std::shared_ptr<Model> model_;
    std::uint32_t context_;
    Inkling2Config c_;
    PrefixLedger ledger_;
    std::size_t position_ = 0;
    std::size_t ring_written_ = 0, history_written_ = 0; // End of what the rings were ever given, taken back tokens included.
    std::vector<Checkpoint> checkpoints_;

    Pinned<RouteHost> route_host_;
    Pinned<std::int32_t> route_log_; // [visits][8]
    std::uint32_t route_sequence_ = 0;
    Pinned<float> cold_rows_, logits_host_;
    Pinned<Best> best_host_;
    Pinned<std::int32_t> list_, counts_;
    Pinned<ExpertRef> ref_updates_;
    int ref_at_ = 0;
    float gap_ = 0, last_gap_ = 0;
    std::vector<LogitCandidate> found_;
    std::vector<float> lanes_;
    std::array<std::vector<float>, kActive> wide_, hidden_, hidden_lanes_;
    Event sent_[2], received_[2], embedded_[2], copied_[2];
    int stream_side_ = 0;

    bool adapt_ = true, stats_ = false;
    std::vector<std::unique_ptr<Moved>> moves_;
    int move_side_ = 0;
    Bytes move_at_ = 0;

    std::size_t prefilled_ = 0, decoded_ = 0, cold_ = 0, routed_ = 0, moved_ = 0, streamed_ = 0;
    double prefill_ms_ = 0, decode_ms_ = 0, cold_ms_ = 0;
    // For /api/status, since the session began; report() clears the counters above.
    std::uint64_t decode_routes_ = 0;
    ExpertCacheStats experts_{.valid = true};
};

class InklingBackend final : public ModelBackend {
public:
    explicit InklingBackend(Inkling2Options options) : options_(std::move(options)) {}
    std::size_t vocab() const override { return model_ ? model_->config().vocab_size : 0; }
    void load(const WeightIndex& index, const ExecutionPlan&) override {
        if (model_) throw std::logic_error("backend already loaded");
        model_ = std::make_shared<Model>(options_, index);
    }
    std::unique_ptr<Session> create_session(std::uint32_t context) override {
        if (!model_ || !context || context > options_.plan.max_ctx || model_->busy)
            throw std::logic_error("one active session, within the loaded context, required");
        return std::make_unique<InklingSession>(model_, context);
    }
    int active_secondary() const override { return options_.plan.ranks.size() > 1 ? options_.plan.ranks[1].gpu : -1; }
    void describe_split(PlacementPlan& out) const override { out.backend = options_.plan; }

private:
    Inkling2Options options_;
    std::shared_ptr<Model> model_;
};

} // namespace
} // namespace rdna4::inkling2

namespace rdna4 {
std::unique_ptr<ModelBackend> inkling2_backend(Inkling2Options options) {
    if (options.plan.ranks.empty()) throw std::invalid_argument("no placement for Inkling-2-Mini");
    return std::make_unique<inkling2::InklingBackend>(std::move(options));
}
} // namespace rdna4
