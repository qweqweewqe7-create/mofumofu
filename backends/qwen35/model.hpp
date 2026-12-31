#pragma once
// Weights, caches and buffers of a Qwen3.5 hybrid on its GPUs, and its experts in VRAM, pinned RAM or only in the file.
#include "kernels.hpp"

#include <rdna4/kernels/gguf_rows.hpp>
#include <rdna4/plan.hpp>
#include <rdna4/runtime/host_objects.hpp>
#include <rdna4/runtime/launch_profile.hpp>
#include <rdna4/runtime/stream_done.hpp>

#include <cmath>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <span>

namespace q35 {
using namespace gpu;
using rdna4::Qwen35Plan;
using rdna4::runtime::check;
using rdna4::runtime::DeviceMemory;
using rdna4::runtime::Event;
using rdna4::runtime::MappedFile;
using rdna4::runtime::Pinned;
using rdna4::runtime::Workers;

constexpr Bytes kStaging = 64u << 20; // Each of two staging buffers.
constexpr int kMaxSpares = 128;       // Slots offered to the experts of one token.
constexpr int kTables = 16;           // Tables of streamed experts that may be in use at once.
enum Counter { kTailCounter, kRouteCounter, kTakenCounter, kAttentionCounter = 16, kCounters = 64 };
constexpr int kMaxKinds = kAttentionCounter - kTakenCounter;

inline long setting(const char* name, long fallback, long low, long high) {
    const char* v = std::getenv(name);
    return v && *v ? std::clamp(std::strtol(v, nullptr, 10), low, high) : fallback;
}

struct Layer {
    bool recurrent{}, host{}; // host: weights and cache lie in pinned memory.
    const std::uint8_t* base{};
    Bytes bytes{};
    const float *mixer_norm{}, *ffn_norm{};
    Matrix out;
    Matrix qkv, gate, beta, alpha;
    const float *conv{}, *shift{}, *rate{}, *state_norm{};
    Matrix q, k, v;
    const float *q_norm{}, *k_norm{};
    Matrix ffn_gate, ffn_up, ffn_down; // Dense, or of the shared expert.
    const float* router{};
    // Not in the block of weights:
    float *state{}, *history{};
    Cache cache;
    Experts experts;
    int kind{}; // Of its experts, by the size of a record.
    std::uint8_t fp16{}; // Roles (engine.cpp) whose prefill products keep FP16 inputs: the autotuner found FP8 no faster.

    // The same with the weights in another place.
    Layer moved(const std::uint8_t* to) const {
        Layer l = *this;
        for (auto* m : {&l.out, &l.qkv, &l.gate, &l.beta, &l.alpha, &l.q, &l.k, &l.v, &l.ffn_gate, &l.ffn_up, &l.ffn_down})
            if (m->w) m->w = to + (m->w - base);
        for (auto* p : {&l.mixer_norm, &l.ffn_norm, &l.conv, &l.shift, &l.rate, &l.state_norm, &l.q_norm, &l.k_norm, &l.router})
            if (*p) *p = reinterpret_cast<const float*>(to + (reinterpret_cast<const std::uint8_t*>(*p) - base));
        l.base = to;
        return l;
    }
};

struct Slot { // VRAM for one expert.
    std::uint8_t* data{};
    int index{};
};
struct Kind { // Experts whose records have the same size.
    Bytes record{};
    int experts{};
    std::vector<Slot> slots;
    Pinned<Spare> spares;
    Pinned<std::int32_t> taken_by;
    std::vector<int> offered; // The slot behind each spare.
    std::vector<int> cold;    // With Rank::absent: the least used slots, the offered ones among them.
    int records = 0;          // In RAM.
    bool too_many() const { return int(slots.size()) + records <= experts; } // For VRAM and RAM together, with one record to spare.
};
struct Saved { // An expert on its way from VRAM to pinned memory.
    int index{};
    std::uint8_t* record{};
};

struct Rank {
    int device = 0, first = 0, last = 0;
    bool output = false;
    hipStream_t stream = nullptr, copies = nullptr;
    DeviceMemory weights, expert_memory, caches, states, work, table_memory, rope_memory;
    Pinned<std::uint8_t> host_weights, host_caches;
    std::vector<Layer> layers; // [first, last)
    Matrix embedding, head;
    const float* output_norm{};
    Rope rope;
    Work layout;

    // Experts by index (layer - first) * experts + expert.
    std::vector<Kind> kinds;
    std::uint64_t* table{};
    std::vector<std::uint64_t> where;   // The same as the table, between tokens.
    std::vector<std::uint8_t*> pinned;  // Null: no copy in RAM. Such an expert keeps its slot, or is only in the file.
    std::vector<float> use;             // Running mean of the uses per token.
    std::vector<Pinned<std::uint8_t>> arena;
    Pinned<std::uint64_t> table_host, answers, stage_tables; // answers: where the host put absent experts.
    Pinned<std::uint8_t> inbox[2];      // For experts from the file.
    Pinned<RouteLog> logs;
    Pinned<std::int32_t> counts;
    std::uint32_t sequence = 0;
    bool partial = false, absent = false; // Some experts are outside of VRAM; some have no copy in RAM.
    bool lost = false;                    // Some are only in the file right now.
    std::vector<Saved> saving;            // Until `saved`.
    Event saved;
    Event stage_used[2], table_used[kTables], inbox_used[2], upload_used[2];
    int stage_side = 0, table_side = 0;

    // Snapshots of `states` on their way to a checkpoint.
    Pinned<std::uint8_t> snapshot;
    Event snapshot_taken;
    std::uint8_t* snapshot_to{};

    rdna4::runtime::StreamDone done;
    rdna4::runtime::Profile profile; // MOFU_QWEN35_PROFILE=1

    ~Rank() {
        if (!stream) return;
        (void)hipSetDevice(device);
        (void)hipStreamSynchronize(stream);
        if (copies) (void)hipStreamSynchronize(copies);
        done.reset();
        (void)hipStreamDestroy(stream);
        if (copies) (void)hipStreamDestroy(copies);
    }
    void use_device() const { check(hipSetDevice(device), "select the GPU"); }
    template<class T = float> T* buffer(Work::Buffer b) const { return reinterpret_cast<T*>(work.data() + layout.at[b]); }
    std::uint64_t home(int index) const { return reinterpret_cast<std::uint64_t>(pinned[std::size_t(index)]) | kOutside; }
};

// One session at a time uses it.
class Model {
public:
    Model(Qwen35Plan plan, unsigned threads, const rdna4::WeightIndex& index) : plan_(std::move(plan)), index_(index), manifest_(read_manifest(index_)) {
        const auto& c = config();
        if (int(plan_.layers) != c.layers || plan_.moe != c.moe) throw std::invalid_argument("the plan belongs to another model");
        if (c.E % 256 || c.E > 8192 || c.state_dim != kState || c.head_dim != kHeadDim || c.rope_dims != kRopeDims || c.conv != kTaps ||
            c.kv_heads > kCounters - kAttentionCounter || c.heads / c.kv_heads > 16 || c.key_heads % 2 || c.value_heads % 2)
            throw std::invalid_argument("qwen35: the GPU kernels do not support the shape of this model");
        if (c.moe && (c.experts > kMaxExperts || c.top > kMaxTop || c.expert_ff % 64 || c.shared_ff % 64))
            throw std::invalid_argument("qwen35: the GPU kernels do not support the experts of this model");
        if (!c.moe && (c.ff % 32))
            throw std::invalid_argument("qwen35: the GPU kernels do not support the feed-forward width of this model");
        for (const auto& f : index_.files) files_.push_back(std::make_unique<MappedFile>(f));
        workers = std::make_unique<Workers>(std::clamp(threads, 1u, 16u), std::vector<std::uint32_t>{});
        for (auto& s : staging) s.allocate(kStaging);
        chunk = int(plan_.prefill_chunk);
        if (plan_.ranks.size() > 1) chunk = std::min(chunk, int(kStaging / (Bytes(c.E) * sizeof(float)))); // Sent in one buffer.
        batch = mixer_batch(c.moe, chunk);
        for (std::size_t i = 0; i < plan_.ranks.size(); ++i) load(i);
        for (const auto& f : files_) f->release();
        for (auto& ids : tokens) ids.allocate(std::size_t(chunk));
        if (plan_.host_embedding) for (auto& e : embedding) e.allocate(std::size_t(chunk) * std::size_t(c.E));
    }
    const Config& config() const { return manifest_.config; }
    const Manifest& manifest() const { return manifest_; }
    const Qwen35Plan& plan() const { return plan_; }
    Bytes state_bytes() const { // Of a checkpoint.
        Bytes sum = 0;
        for (const auto& r : ranks) sum += r->states.size();
        return sum;
    }

    void embed(std::span<const std::int32_t> ids, float* out) {
        const auto E = std::size_t(config().E);
        constexpr std::size_t part = 16;
        workers->run((ids.size() + part - 1) / part, [&](std::size_t p) {
            std::vector<double> wide(E);
            for (auto i = p * part; i < std::min(ids.size(), (p + 1) * part); ++i) dequantize(manifest_.embed, ids[i], wide, out + i * E);
        });
    }

    // Copies the record of an expert out of the file. Part 0 to 2: gate, up, down.
    static constexpr int kPieces = 3;
    void read_expert(const Rank& r, int index, int piece, std::uint8_t* to) const {
        const auto& c = config();
        const auto& b = manifest_.blocks[std::size_t(r.first + index / c.experts)];
        const auto record = expert_record(b, c);
        const View& v = piece == 0 ? b.expert_gate : piece == 1 ? b.expert_up : b.expert_down;
        std::memcpy(to + (piece == 0 ? 0 : piece == 1 ? record.up_at : record.down_at), file(v, index % c.experts), v.row_bytes() * std::size_t(v.rows));
    }
    void read_experts(const Rank& r, std::span<const int> which, std::span<std::uint8_t* const> to) const {
        workers->run(which.size() * kPieces, [&](std::size_t i) { read_expert(r, which[i / kPieces], int(i % kPieces), to[i / kPieces]); });
    }

    std::vector<std::unique_ptr<Rank>> ranks;
    std::unique_ptr<Workers> workers;
    Pinned<std::uint8_t> staging[2];
    Pinned<std::int32_t> tokens[2];
    Pinned<float> embedding[2];
    int chunk = 0, batch = 0; // Tokens of a prefill chunk, and of a mixer launch in it.
    bool busy = false;

private:
    const std::uint8_t* file(const View& v, int slab = 0, int row = 0) const {
        const auto at = v.offset(slab, row);
        return files_[v.tensor->shard]->at(at, v.row_bytes() * std::size_t(v.rows - row));
    }
    void dequantize(const View& v, int row, std::vector<double>& wide, float* out) const {
        if (!rdna4::kernels::read_row(v.type(), file(v, 0, row), wide.data(), v.cols)) throw std::runtime_error("cannot read " + v.tensor->name);
        for (std::size_t i = 0; i < std::size_t(v.cols); ++i) out[i] = float(wide[i]);
    }

    // Copies through the two staging buffers, one filled while the other is read.
    void upload(Rank& r, std::uint8_t* to, const std::uint8_t* from, Bytes bytes) {
        for (Bytes at = 0; at < bytes;) {
            if (stage_at_ == kStaging) {
                stage_side_ ^= 1;
                stage_at_ = 0;
                r.upload_used[stage_side_].wait();
            }
            const auto part = std::min(bytes - at, kStaging - stage_at_);
            auto* host = staging[stage_side_].get() + stage_at_;
            workers->copy(host, from + at, part);
            check(hipMemcpyAsync(to + at, host, part, hipMemcpyHostToDevice, r.copies), "upload weights");
            r.upload_used[stage_side_].record(r.copies);
            at += part;
            stage_at_ = std::min(kStaging, DeviceMemory::round(stage_at_ + part));
        }
    }

    // A block of memory for weights: first only counted, then filled. host: at its host address if it is pinned.
    struct Block {
        std::uint8_t *device{}, *host{};
        Bytes used{};
    };
    const std::uint8_t* put(Rank& r, Block& b, const std::uint8_t* from, Bytes bytes) {
        const auto at = b.used;
        b.used += DeviceMemory::round(bytes);
        if (b.host) workers->copy(b.host + at, from, bytes);
        else if (b.device) upload(r, b.device + at, from, bytes);
        return b.device + at;
    }
    Matrix matrix(Rank& r, Block& b, const View& v) { return {put(r, b, file(v), v.row_bytes() * std::size_t(v.rows)), v.rows, v.type()}; }
    const float* floats(Rank& r, Block& b, std::initializer_list<const View*> views) { // One after the other, in FP32.
        std::vector<float> all;
        std::size_t at = 0;
        for (const auto* v : views) all.resize(all.size() + std::size_t(v->cols) * std::size_t(v->rows));
        if (b.device) {
            std::vector<double> wide;
            for (const auto* v : views) {
                wide.resize(std::size_t(v->cols));
                for (int row = 0; row < v->rows; ++row, at += std::size_t(v->cols)) dequantize(*v, row, wide, all.data() + at);
            }
        }
        return reinterpret_cast<const float*>(put(r, b, reinterpret_cast<const std::uint8_t*>(all.data()), all.size() * sizeof(float)));
    }

    void load_layer(Rank& r, Block& to, int i, Layer& l) {
        const auto& c = config();
        const auto& b = manifest_.blocks[std::size_t(i)];
        const auto from = to.used;
        l.recurrent = b.recurrent;
        l.base = to.device + from;
        l.mixer_norm = floats(r, to, {&b.mixer_norm});
        l.ffn_norm = floats(r, to, {&b.ffn_norm});
        l.out = matrix(r, to, b.out);
        if (b.recurrent) {
            l.qkv = matrix(r, to, b.qkv), l.gate = matrix(r, to, b.gate), l.beta = matrix(r, to, b.beta), l.alpha = matrix(r, to, b.alpha);
            l.conv = floats(r, to, {&b.conv}), l.shift = floats(r, to, {&b.dt}), l.rate = floats(r, to, {&b.decay}), l.state_norm = floats(r, to, {&b.state_norm});
        } else {
            l.q = matrix(r, to, b.q), l.k = matrix(r, to, b.k), l.v = matrix(r, to, b.v);
            l.q_norm = floats(r, to, {&b.q_norm}), l.k_norm = floats(r, to, {&b.k_norm});
        }
        l.ffn_gate = matrix(r, to, c.moe ? b.shared_gate : b.ffn_gate);
        l.ffn_up = matrix(r, to, c.moe ? b.shared_up : b.ffn_up);
        l.ffn_down = matrix(r, to, c.moe ? b.shared_down : b.ffn_down);
        if (c.moe) l.router = floats(r, to, {&b.router, &b.shared_router});
        l.bytes = to.used - from;
        if (!c.moe) return;
        if (b.expert_gate.type() != b.expert_up.type()) throw std::invalid_argument("qwen35: gate and up projection of the experts differ in format");
        const auto record = expert_record(b, c);
        auto& e = l.experts;
        e.up_at = record.up_at, e.down_at = record.down_at;
        e.gate_type = b.expert_gate.type(), e.up_type = b.expert_up.type(), e.down_type = b.expert_down.type();
        e.shared_gate = l.ffn_gate, e.shared_up = l.ffn_up, e.shared_down = l.ffn_down;
        e.ff = c.expert_ff, e.shared_ff = c.shared_ff, e.top = c.top;
    }
    void load_ends(Rank& r, Block& to) {
        const bool alone = plan_.ranks.size() == 1;
        if (r.output) {
            r.head = matrix(r, to, manifest_.head);
            r.output_norm = floats(r, to, {&manifest_.norm});
        }
        if (r.first || plan_.host_embedding) return;
        r.embedding = config().tied && alone ? r.head : matrix(r, to, manifest_.embed);
    }

    void load(std::size_t number) {
        const auto& p = plan_.ranks[number];
        const auto& c = config();
        auto& r = *ranks.emplace_back(std::make_unique<Rank>());
        r.device = p.gpu;
        r.first = number ? int(p.first_layer) : 0; // Layers in RAM are the first ones.
        r.last = int(p.first_layer + p.layers);
        r.output = number + 1 == plan_.ranks.size();
        r.profile.on = setting("MOFU_QWEN35_PROFILE", 0, 0, 1) != 0;
        r.use_device();
        check(hipStreamCreate(&r.stream), "create a stream");
        check(hipStreamCreate(&r.copies), "create a stream");
        stage_at_ = 0, stage_side_ = 0;

        r.layers.resize(std::size_t(r.last - r.first));
        Block blocks[2]; // VRAM, pinned RAM.
        const auto all = [&] {
            for (int i = r.first; i < r.last; ++i) {
                auto& l = r.layers[std::size_t(i - r.first)];
                l.host = i < int(plan_.host_layers);
                load_layer(r, blocks[l.host], i, l);
            }
            load_ends(r, blocks[0]);
        };
        all();
        r.weights.allocate(r.device, blocks[0].used, "allocate the weights");
        if (blocks[1].used) r.host_weights.allocate(blocks[1].used);
        blocks[0] = {r.weights.data(), nullptr, 0};
        if (blocks[1].used) blocks[1] = {r.host_weights.device(), r.host_weights.get(), 0};
        all();
        if (c.moe) load_experts(r, p.expert_bytes);
        allocate_caches(r);
        allocate_work(r);
        check(hipStreamSynchronize(r.copies), "upload the weights");
        check(hipStreamSynchronize(r.stream), "prepare the GPU");
        for (auto& e : r.upload_used) e.wait();
    }

    void load_experts(Rank& r, Bytes room) {
        const auto& c = config();
        const auto total = std::size_t(r.last - r.first) * std::size_t(c.experts);
        Bytes bank = 0;
        for (auto& l : r.layers) {
            const auto bytes = expert_record(manifest_.blocks[std::size_t(r.first) + std::size_t(&l - r.layers.data())], c).bytes;
            const auto kind = std::ranges::find(r.kinds, bytes, &Kind::record);
            l.kind = int(kind - r.kinds.begin());
            if (kind == r.kinds.end()) r.kinds.emplace_back().record = bytes;
            r.kinds[std::size_t(l.kind)].experts += c.experts;
            bank += bytes * Bytes(c.experts);
        }
        if (r.kinds.size() > std::size_t(kMaxKinds)) throw std::invalid_argument("qwen35: experts of too many sizes");
        r.partial = room < bank;
        // Every kind and every layer gets the same share of the slots. The first prompt changes the latter.
        Bytes slots = 0;
        for (auto& k : r.kinds) {
            k.slots.resize(r.partial ? std::size_t(double(room) / double(bank) * k.experts) : std::size_t(k.experts));
            slots += k.slots.size() * k.record;
        }
        r.expert_memory.allocate(r.device, slots + r.kinds.size() * 256, "allocate the experts");
        r.where.assign(total, kOutside);
        r.pinned.assign(total, nullptr);
        r.use.assign(total, 0.f);
        for (std::size_t kind = 0; kind < r.kinds.size(); ++kind) {
            auto& k = r.kinds[kind];
            auto* data = r.expert_memory.take(k.slots.size() * k.record);
            std::size_t n = 0;
            for (int e = 0; e < c.experts; ++e)
                for (std::size_t l = 0; l < r.layers.size(); ++l)
                    if (r.layers[l].kind == int(kind) && n < k.slots.size()) {
                        const auto index = l * std::size_t(c.experts) + std::size_t(e);
                        k.slots[n] = {data + n * k.record, int(index)};
                        r.where[index] = reinterpret_cast<std::uint64_t>(k.slots[n++].data);
                    }
        }
        if (r.partial) pin_experts(r);
        for (auto& k : r.kinds) fill_slots(r, k);
        r.table_memory.allocate(r.device, DeviceMemory::round(total * sizeof(std::uint64_t)), "allocate the expert table");
        r.table = r.table_memory.take<std::uint64_t>(total);
        r.table_host.allocate(total);
        std::ranges::copy(r.where, r.table_host.get());
        check(hipMemcpyAsync(r.table, r.table_host.get(), total * sizeof(std::uint64_t), hipMemcpyHostToDevice, r.copies), "upload the expert table");
        if (!r.partial) return;
        r.answers.allocate(kMaxTop);
        r.stage_tables.allocate(std::size_t(kTables) * kMaxExperts);
        r.logs.allocate(r.layers.size());
        r.counts.allocate(kMaxExperts);
        for (auto& k : r.kinds) {
            k.spares.allocate(kMaxSpares);
            k.taken_by.allocate(kMaxSpares);
            std::fill_n(k.taken_by.get(), kMaxSpares, -1);
        }
        if (r.absent) for (auto& i : r.inbox) i.allocate(kStaging);
    }

    // Copies experts to pinned memory: all of them if the plan has room, else first those that got no slot.
    void pin_experts(Rank& r) {
        const auto& c = config();
        const auto size = [&](int index) { return r.kinds[std::size_t(r.layers[std::size_t(index / c.experts)].kind)].record; };
        std::vector<int> order(r.where.size());
        std::iota(order.begin(), order.end(), 0);
        // Then copies of some from every layer, so that each kind has records to give to those that leave VRAM.
        const auto rest = std::ranges::stable_partition(order, [&](int i) { return (r.where[std::size_t(i)] & kOutside) != 0; });
        std::ranges::stable_sort(rest, {}, [&](int i) { return i % c.experts; });
        Bytes left = plan_.host_pinned_bytes - std::min(plan_.host_pinned_bytes, pinned_);
        if (plan_.host_pinned_bytes < plan_.expert_bytes) left /= plan_.ranks.size() - (ranks.size() - 1);
        std::size_t next = 0;
        while (next < order.size()) {
            constexpr Bytes kBlock = Bytes(1) << 30;
            Bytes bytes = 0;
            auto end = next;
            for (; end < order.size() && bytes + size(order[end]) <= std::min(kBlock, left); ++end) bytes += size(order[end]);
            if (end == next) break;
            auto& block = r.arena.emplace_back();
            if (!block.try_allocate(bytes)) { // Windows maps less than the plan assumed. The file still has them.
                r.arena.pop_back();
                break;
            }
            std::vector<std::uint8_t*> to;
            for (Bytes at = 0; next + to.size() < end;) {
                const int index = order[next + to.size()];
                to.push_back(block.get() + at);
                r.pinned[std::size_t(index)] = block.device() + at;
                at += size(index);
            }
            read_experts(r, std::span(order).subspan(next, end - next), to);
            left -= bytes, pinned_ += bytes, next = end;
        }
        r.absent = next < order.size();
        for (std::size_t i = 0; i < r.where.size(); ++i) if (r.where[i] & kOutside) r.where[i] = r.home(int(i));
        r.lost = std::ranges::find(r.where, kOutside) != r.where.end();
        for (std::size_t i = 0; i < r.where.size(); ++i) r.kinds[std::size_t(r.layers[i / std::size_t(c.experts)].kind)].records += r.pinned[i] != nullptr;
    }
    void fill_slots(Rank& r, Kind& k) {
        // From pinned memory at once, the others through the staging buffers.
        for (std::size_t n = 0; n < k.slots.size();) {
            const auto& s = k.slots[n];
            if (const auto* from = r.pinned[std::size_t(s.index)]) {
                check(hipMemcpyAsync(s.data, from, k.record, hipMemcpyHostToDevice, r.copies), "upload experts");
                ++n;
                continue;
            }
            const auto most = std::min<std::size_t>(k.slots.size() - n, kStaging / k.record);
            std::vector<int> which;
            std::vector<std::uint8_t*> to;
            stage_side_ ^= 1;
            r.upload_used[stage_side_].wait();
            auto* host = staging[stage_side_].get();
            for (std::size_t i = 0; i < most && !r.pinned[std::size_t(k.slots[n + i].index)]; ++i) which.push_back(k.slots[n + i].index), to.push_back(host + i * k.record);
            read_experts(r, which, to);
            check(hipMemcpyAsync(s.data, host, which.size() * k.record, hipMemcpyHostToDevice, r.copies), "upload experts"); // Slots lie side by side.
            r.upload_used[stage_side_].record(r.copies);
            n += which.size();
        }
        stage_at_ = kStaging; // The next upload starts with the other buffer.
    }

    void allocate_caches(Rank& r) {
        const auto& c = config();
        const auto cells = (int(plan_.context) + kCellTile - 1) / kCellTile * kCellTile;
        const auto each = DeviceMemory::round(c.kv_bytes_per_token(plan_.kv_q8) / 2 * Bytes(cells));
        const auto state = Bytes(c.value_heads) * kState * kState, history = Bytes(kHistory) * Bytes(c.channels());
        Bytes caches[2] = {}, states = 0;
        for (const auto& l : r.layers)
            if (l.recurrent) states += DeviceMemory::round(state * sizeof(float)) + DeviceMemory::round(history * sizeof(float));
            else caches[l.host] += 2 * each;
        r.caches.allocate(r.device, caches[0], "allocate the KV cache");
        r.states.allocate(r.device, states, "allocate the recurrent states");
        if (caches[1]) {
            r.host_caches.allocate(caches[1]);
            std::memset(r.host_caches.get(), 0, caches[1]);
        }
        if (caches[0]) check(hipMemsetAsync(r.caches.data(), 0, caches[0], r.stream), "clear the KV cache"); // Unused cells have to be finite.
        auto* host = caches[1] ? r.host_caches.device() : nullptr;
        for (auto& l : r.layers) {
            if (l.recurrent) {
                l.state = r.states.take<float>(state);
                l.history = r.states.take<float>(history);
                continue;
            }
            l.cache.cells = cells, l.cache.kv_heads = c.kv_heads, l.cache.q8 = plan_.kv_q8;
            l.cache.k = l.host ? host : r.caches.take(each);
            l.cache.v = l.host ? host + each : r.caches.take(each);
            if (l.host) host += 2 * each;
        }
        if (states) r.snapshot.allocate(states);

        // cos and sin of all positions as a product of two tables, exact to FP32.
        const int coarse = cells / Rope::kFine + 1, half = kRopeDims / 2;
        rope_.assign(std::size_t(coarse + Rope::kFine) * std::size_t(half) * 2, 0.f);
        for (int n = 0; n < coarse + Rope::kFine; ++n)
            for (int j = 0; j < half; ++j) {
                const double angle = double(n < coarse ? n * Rope::kFine : n - coarse) * std::pow(double(c.rope_base), -2.0 * j / kRopeDims);
                rope_[std::size_t(n * half + j) * 2] = float(std::cos(angle));
                rope_[std::size_t(n * half + j) * 2 + 1] = float(std::sin(angle));
            }
        r.rope_memory.allocate(r.device, rope_.size() * sizeof(float), "allocate the tables");
        check(hipMemcpy(r.rope_memory.data(), rope_.data(), rope_.size() * sizeof(float), hipMemcpyHostToDevice), "upload the tables");
        r.rope.coarse = reinterpret_cast<const float*>(r.rope_memory.data());
        r.rope.fine = r.rope.coarse + std::size_t(coarse) * std::size_t(half) * 2;
    }

    void allocate_work(Rank& r) {
        Bytes stage = r.partial ? kExpertStage : 0;
        for (const auto& l : r.layers) if (l.host) stage = std::max(stage, l.bytes);
        r.layout = lay_out_work(manifest_, chunk, stage);
        const auto& c = config();
        if (delta_scratch(c.value_heads, c.key_heads, batch) > r.layout.size[Work::Update]) throw std::logic_error("qwen35: scratch memory of the linear attention");
        r.work.allocate(r.device, r.layout.total, "allocate scratch memory");
        check(hipMemsetAsync(r.buffer<>(Work::Counters), 0, kCounters * sizeof(std::uint32_t), r.stream), "clear the counters");
    }

    Qwen35Plan plan_;
    rdna4::WeightIndex index_;
    Manifest manifest_; // Points into the index.
    std::vector<std::unique_ptr<MappedFile>> files_;
    std::vector<float> rope_;
    Bytes stage_at_ = 0, pinned_ = 0;
    int stage_side_ = 0;
};

} // namespace q35
