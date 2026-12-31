#pragma once
// Inside of the engine. load.cpp fills it, engine.cpp runs decode steps and drafts, prefill.cpp long inputs.
#include "engine.hpp"

#include "block_draft.hpp"
#include "cache.hpp"
#include "files.hpp"
#include "kernels.hpp"
#include "prefill.hpp"
#include "readable.hpp"
#include "records.hpp"

#include "../generic/kernels.hpp"

#include <rdna4/load_phases.hpp>
#include <rdna4/runtime/stream_done.hpp>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

namespace qx {
using rdna4::Bytes;
using rdna4::MiB;
namespace quant = rdna4::kernels;

inline void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
constexpr Bytes align_up(Bytes n, Bytes a) { return (n + a - 1) / a * a; }

// Device memory in large pieces, freed together.
class Arena {
public:
    ~Arena() {
        for (auto* p : pieces_) (void)hipFree(p);
    }
    void* take(Bytes bytes) {
        bytes = align_up(std::max<Bytes>(bytes, 1), 256);
        if (bytes > left_) {
            const auto piece = bytes > kPiece / 4 ? bytes : kPiece;
            void* p = nullptr;
            ok(hipMalloc(&p, piece), "device memory");
            pieces_.push_back(p);
            total_ += piece;
            if (piece == bytes) return p;
            next_ = static_cast<std::uint8_t*>(p);
            left_ = piece;
        }
        auto* p = next_;
        next_ += bytes;
        left_ -= bytes;
        return p;
    }
    template <class T> T* of(std::size_t count) { return static_cast<T*>(take(count * sizeof(T))); }
    Bytes total() const { return total_; }

private:
    static constexpr Bytes kPiece = 64 * MiB;
    std::vector<void*> pieces_;
    std::uint8_t* next_ = nullptr;
    Bytes left_ = 0, total_ = 0;
};
// Pinned host memory, also mapped into the device's address space.
class Pinned {
public:
    Pinned() = default;
    explicit Pinned(Bytes bytes) {
        ok(hipHostMalloc(&host_, bytes, hipHostMallocMapped), "pinned host memory");
        void* d = nullptr;
        if (const auto e = hipHostGetDevicePointer(&d, host_, 0); e != hipSuccess) {
            (void)hipHostFree(host_); // A failed constructor has no destructor.
            ok(e, "mapped host memory");
        }
        device_ = d;
    }
    Pinned(Pinned&& o) noexcept { swap(o); }
    Pinned& operator=(Pinned&& o) noexcept {
        swap(o);
        return *this;
    }
    ~Pinned() {
        if (host_) (void)hipHostFree(host_);
    }
    template <class T> T* host() const { return static_cast<T*>(host_); }
    template <class T> T* device() const { return static_cast<T*>(device_); }

private:
    void swap(Pinned& o) {
        std::swap(host_, o.host_);
        std::swap(device_, o.device_);
    }
    void *host_ = nullptr, *device_ = nullptr;
};

// Ordinary host memory in large pieces. take() returns null if Windows has none left.
class Loose {
public:
    ~Loose();
    std::uint8_t* take(Bytes bytes);

private:
    std::vector<void*> pieces_;
};

struct Mixer {
    float* gamma;
    Mat8 down, up; // down has the four inject rows at its end.
};
// Rows of a tensor as they are in the file.
struct Raw {
    std::uint32_t type = 0;
    void* w = nullptr;
    int rows = 0;
};
struct Layer {
    Mixer block, moe;
    // Linear attention
    Mat8 qkvz, gates, out;
    std::vector<Raw> qkvz_raw, q_raw; // Used instead of qkvz and q if the file has fewer bits.
    Linear linear{};
    // Sparse attention
    Mat8 q, k, v, index_q, index_k;
    Attention attention{};
    // Experts
    std::uint16_t* router = nullptr;
    Experts experts{};
    Bytes record = 0;
    int kind = 0;
};

class EngineImpl final : public Engine {
public:
    EngineImpl(const rdna4::WeightIndex& index, const Options& o) : weights_(index), c_(weights_.config), opt_(o), prefill_mode_(prefill_mode_from_env()) {
        // A switch that asks for eight bits under --reproducible fails before anything is read.
        if (opt_.autotune) reject_low_bit_overrides(prefill_overrides_from_env(), autotune_reproducible());
        opt_.context = unsigned(align_up(opt_.context, kPool));
        rdna4::LoadPhases phases("qwen4exp");
        ok(hipSetDevice(opt_.device), "device");
        for (const auto& f : weights_.files) files_.push_back(std::make_unique<File>(f));
        ok(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "stream");
        ok(hipStreamCreateWithFlags(&copies_, hipStreamNonBlocking), "stream");
        phases.mark("map");
        load_dense();
        phases.mark("dense");
        load_experts(phases);
        if (opt_.autotune) tune_prefill();
        reset();
        ok(hipStreamSynchronize(stream_), "load");
        phases.mark("init");
        phases.print();
    }
    ~EngineImpl() override {
        stop_serving();
        peer_.reset();
        (void)hipSetDevice(opt_.device);
        for (auto* s : {stream_, copies_})
            if (s) (void)hipStreamSynchronize(s), (void)hipStreamDestroy(s);
        for (auto e : {copied_, backed_})
            if (e) (void)hipEventDestroy(e);
        for (auto& c : chunks_)
            for (auto e : {c.filled, c.used})
                if (e) (void)hipEventDestroy(e);
    }

    const Config& config() const override { return c_; }
    int position() const override { return pos_; }
    void reset() override {
        ok(hipSetDevice(opt_.device), "device");
        for (const auto& l : layers_)
            if (l.linear.state) ok(hipMemsetAsync(l.linear.state, 0, state_bytes(), stream_), "reset");
        pos_ = committed_ = open_ = 0;
        history_.clear();
        images_.clear();
        // The draft layer pairs each token with the residual of the one before. The first token gets zeros.
        ok(hipMemsetAsync(x_, 0, std::size_t(kStreams) * c_.E * sizeof(float), stream_), "reset");
        fresh_at_ = -1;
        fresh_ = 1;
        paired_ = false;
        tapped_ = ring_from_ = ring_top_ = 0;
    }
    void step(std::span<const std::int32_t> tokens, bool certain, std::span<std::int32_t> best) override { run(tokens, certain, best, nullptr); }
    bool step_candidates(std::int32_t token, float gap, float temperature, rdna4::CompactLogits& out) override;
    std::span<const float> logits(int row) override;
    bool candidates(int row, float gap, float temperature, rdna4::CompactLogits& out) override;
    void set_images(std::span<const rdna4::ImageInput> images) override { images_.assign(images.begin(), images.end()); }
    void save(std::vector<std::byte>& state) override;
    void load(std::span<const std::byte> state) override;
    void prefill(std::span<const std::int32_t> tokens) override;
    void keep(int n) override {
        if (n < 1 || n > open_) throw std::invalid_argument("cannot keep tokens that did not run");
        fresh_ = n;
        pos_ += n;
        if (blocks()) tapped_ += n;
        open_ = 0;
        history_.resize(std::size_t(pos_));
    }
    bool can_draft() const override { return drafts() || blocks(); }
    void draft(std::int32_t next, std::span<std::int32_t> tokens, std::span<float> probability) override;
    Stats stats() const override { return stats_; }

private:
    Bytes state_bytes() const { return Bytes(c_.linear_heads) * kState * kState * sizeof(float); }
    void load_dense();
    void load_experts(rdna4::LoadPhases&); // Marks "pin" (allocation), "read" (file to RAM) and "experts" (to VRAM).
    void upload(void* to, const void* from, Bytes bytes) const { ok(hipMemcpy(to, from, bytes, hipMemcpyHostToDevice), "upload"); }
    std::vector<std::uint8_t> bytes_of(const rdna4::Tensor& t) const {
        std::vector<std::uint8_t> b(t.bytes);
        files_[t.shard]->read(b.data(), t.offset, t.bytes);
        return b;
    }
    std::vector<float> values(const rdna4::Tensor& t) const;
    float* floats(const rdna4::Tensor& t) {
        const auto v = values(t);
        auto* p = dense_.of<float>(v.size());
        upload(p, v.data(), v.size() * sizeof(float));
        return p;
    }
    // Rows of one or more tensors with the same width as one int8 matrix, zero rows at the end up to `rows`.
    Mat8 matrix(std::initializer_list<const rdna4::Tensor*> parts, int rows = 0);
    struct Rows8 {
        std::vector<std::int8_t> q;
        std::vector<std::uint16_t> d;
        void add(std::span<const float> values);
    };
    Mat8 upload(Rows8& m, int rows, std::size_t k);
    Mat8 matrix(int l, const char* name) { return matrix({&weights_.layer(l, name)}); }
    Mat8 columns(const rdna4::Tensor& t); // For the `up` matrix of a mixer.
    Mixer mixer(const std::string& prefix, const char* norm);
    // Keeps the tensors as they are if there is a kernel for them and that saves memory.
    // Tensors of the same type become one matrix.
    std::vector<Raw> raw(std::initializer_list<const rdna4::Tensor*> parts, bool any = false);
    // y = [parts] x for rows of K values.
    void raw_product(std::span<const Raw> parts, const Act* x, float* y, int M, int K);
    void raw_product(std::span<const Raw> parts, const std::uint16_t* x, float* y, int M, int K);

    bool drafts() const { return int(layers_.size()) > c_.layers; }
    bool blocks() const { return !block_.layers.empty(); }
    void load_drafter(const std::filesystem::path& file);
    // Copies what the drafter reads of layer l's input, if anything.
    void tap_rows(int l, int M);
    void tap_batch(int l, int from, int count);
    // Moves waiting rows into the drafter's cache.
    void flush_taps();
    void flush_taps(int from, int count);
    void draft_block(std::int32_t next, std::span<std::int32_t> tokens, std::span<float> probability);
    struct Cut {
        float gap, inverse_temperature;
    };
    void run(std::span<const std::int32_t> tokens, bool certain, std::span<std::int32_t> best, const Cut* cut);
    void enqueue(int M, const Cut* cut);
    bool listed(rdna4::CompactLogits& out);
    // Rotary position of a cell: the cells of an image share the time and spread over its grid, the text behind goes on after
    // the longer side.
    void rope_at(int cell, int (&to)[3]) const;
    bool in_image(int cell) const;
    struct Region {
        void* at;
        Bytes bytes;
    };
    std::vector<Region> state_regions() const;
    void mix(const Mixer& m, float* x, const float* b, const float* low, int M, const Router* router = nullptr);
    void attention_in(const Layer& y, const Step* step, int M, int end);
    void attention_out(const Layer& y, const Step* step, int first, int M, int end);
    void experts(const Layer& y, float* x, const float* low, int* ids, int M);
    void head(Pick* out, int* next, int M);
    void pair_rows(std::int32_t next);
    void enqueue_pairs(bool predict);
    void enqueue_prediction(const Step* step, float* x, int pass, bool last);
    void count_routes(const int* ids, int first_layer, int layers, int rows);
    void ngram_rows(std::span<const std::int32_t> tokens, float* out);

    void batch(std::span<const std::int32_t> tokens, std::size_t behind);
    void batch_mix(const Mixer& m, float* x, const float* b, int M);
    // y = w . x for rows x of a batch, in FP8 or INT8 from x8 if the mode says so (x8 holds x then), else in FP16.
    void batch_product(const Mat8& w, const uint16_t* x, float* y, int M, int K, bool eight);
    void quantize_rows(const uint16_t* x, int M, int K, bool mid); // x into eight_.h (or mid): FP8 or INT8, as products need it
    void batch_attention(const Layer& y, int pos, int M);
    void batch_experts(int l, int M);
    void place_experts(bool wait = false);
    void fill_vacant();
    bool place_later_ = false; // enqueue() has to call it, before the first router.
    void tap(const char* what, int layer, const float* from, std::size_t count) {
        if (!opt_.tap) return;
        std::vector<float> v(count);
        ok(hipStreamSynchronize(stream_), "tap");
        ok(hipMemcpy(v.data(), from, count * sizeof(float), hipMemcpyDeviceToHost), "tap");
        opt_.tap(what, layer, v);
    }

    // Tests: GPU time of each stage, from time stamps between the launches.
    void mark(const char* stage) {
        if (!opt_.times) return;
        g4::launch_gpu_stamp(stream_, stamps_.device<std::uint64_t>(), int(stages_.size()));
        stages_.push_back(stage);
    }
    void report_marks() {
        const auto* at = stamps_.host<std::uint64_t>();
        for (std::size_t i = 1; i < stages_.size(); ++i) opt_.times(stages_[i], double(at[i] - at[i - 1]) * 1e-5);
        stages_.clear();
    }
    Pinned stamps_;
    std::vector<const char*> stages_;

    Weights weights_;
    const Config& c_;
    Options opt_;
    std::vector<std::unique_ptr<File>> files_;
    hipStream_t stream_ = nullptr, copies_ = nullptr;
    rdna4::runtime::StreamDone done_;
    Arena dense_, slots_;

    std::vector<Layer> layers_;
    Mixer last_{};
    void* head_ = nullptr;
    quant::QType head_type_{};
    Pinned embedding_;
    std::uint32_t embedding_type_ = 0;
    Mat8 ngram_key_, ngram_value_;
    float *ngram_norm_key_ = nullptr, *ngram_norm_query_ = nullptr, *ngram_norm_conv_ = nullptr, *ngram_conv_ = nullptr, *ngram_ring_ = nullptr;

    // Draft layer: its input is token . rms(embedding) + hidden . rms(residual of the token before).
    struct {
        Mat8 token, hidden;
        float *token_norm = nullptr, *hidden_norm = nullptr;
        Mixer last{};
        float *embedded = nullptr, *from_token = nullptr, *from_hidden = nullptr, *x = nullptr;
        Act *token_act = nullptr, *hidden_act = nullptr;
        Step* steps = nullptr; // [0]: all rows, [1]: the last of them, [2..]: one token each
        int* ids = nullptr;    // [pass][top]
    } draft_;

    // DFlash-2 drafter from a file of its own.
    struct BlockLayer {
        std::vector<Raw> qkv, kv, out, gate_up, down;
        Mat8 attn_mix, ff_mix;
        float *attn_base = nullptr, *ff_base = nullptr, *attn_norm = nullptr, *ff_norm = nullptr;
        BlockNorms norms{};
    };
    static constexpr int kWaiting = 16; // Rows that can wait for the next draft.
    struct {
        BlockShape shape{};
        int window = 0, mask = 0;
        std::vector<int> taps; // Layers whose inputs it reads.
        std::vector<BlockLayer> layers;
        std::vector<Raw> join;
        float *join_norm = nullptr, *last_norm = nullptr;
        Mat8 selector, previous, next;
        Pinned codes, tokens;
        BlockCache cache{};
        float *waiting = nullptr, *x = nullptr, *n = nullptr, *dyn = nullptr, *y = nullptr, *logits = nullptr, *scratch = nullptr, *choice = nullptr, *gate = nullptr;
        Act *act = nullptr, *mid = nullptr;
        std::uint16_t* q = nullptr;
        int width() const { return int(taps.size()) * shape.E; }
        int inputs() const { return (shape.heads + 2 * shape.kv_heads) * kBlockHead; }
        int first_kv() const { return shape.heads * kBlockHead; }
    } block_;
    int tapped_ = 0;                   // Kept rows that wait.
    int ring_from_ = 0, ring_top_ = 0; // First position in the cache, end of the positions ever written.

    int fresh_at_ = -1, fresh_ = 0;     // Position and number of the kept rows in x_.
    bool paired_ = false;               // The draft layer has seen them, followed by paired_next_.
    std::int32_t paired_next_ = 0;

    // One step
    Step* step_ = nullptr;
    float *x_ = nullptr, *n_ = nullptr, *low_ = nullptr, *h_ = nullptr, *b_ = nullptr, *wide_ = nullptr, *gates_ = nullptr;
    std::uint16_t* q_ = nullptr;
    float *index_q_ = nullptr, *pool_score_ = nullptr;
    int* pool_list_ = nullptr;
    void* pool_space_ = nullptr;
    void* pick_ = nullptr;
    float *kv_ = nullptr, *index_ = nullptr, *partial_ = nullptr, *logits_ = nullptr;
    float *router_ = nullptr, *route_weights_ = nullptr;
    Job* jobs_ = nullptr;
    Act *nq_ = nullptr, *hq_ = nullptr, *mid_ = nullptr, *act_ = nullptr;
    int* ids_ = nullptr;       // [layers][M][top]
    Meeting* meeting_ = nullptr;
    Pinned io_, route_host_, ngram_host_, logits_host_, candidates_host_;
    float* best_ = nullptr;
    Candidates* candidates_ = nullptr;
    std::vector<rdna4::LogitCandidate> listed_;
    std::vector<rdna4::ImageInput> images_;
    struct Io {
        alignas(16) Step step;
        alignas(16) Step draft_steps[kMaxRows + 1];
        Pick best[kMaxRows], drafted[kBlockRows];
    };

    // Long inputs
    static constexpr int kAttend = 256; // Rows whose attention runs together.
    struct Batch {
        int rows = 0;
        int *tokens, *ids, *order, (*rope)[3];
        Step* steps;
        Tile* tiles;
        float *x, *b, *spread[2], *low, *up, *wide, *gates, *convolved, *queries, *k, *v, *index_k, *index_q, *partial, *logits, *weights, *key, *value, *ngram;
        std::uint16_t *taps, *low16, *n, *h, *mid, *q, *act, *expert_rows, *rows16;
        std::uint8_t *eight, *low8; // 8-bit rows if the mode has them (eight_rows)
        Bytes place(const Config&, int rows, int tap_width, const PrefillMode&, std::uint8_t* base);
    } batch_{};
    // Views of the 8-bit rows of a batch. n and h share the start of the space: n is read before h is written; mid and act
    // follow h and are never needed at the same time.
    struct EightRows {
        Fp8Rows n, h, mid, act, low;
        Int8Rows8 h_int8, mid_int8;
    };
    // From the switches; --autotune and --reproducible change it at load (tune_prefill), never after. Batches placed with it
    // need no more room than with the switches alone: the lent slots are counted before.
    PrefillMode prefill_mode_;
    bool autotune_reproducible() const;
    void tune_prefill(); // prefill_tune.cpp
    static Bytes eight_rows(const Config&, int rows, const PrefillMode&, std::uint8_t* base, std::uint8_t* low, EightRows* out);
    EightRows eight_{};
    struct BatchHost {
        Pinned tokens, rope, steps, ids, order, tiles, ngram, images;
        std::vector<int> at;
    };
    std::unique_ptr<BatchHost> batch_host_;
    float* batch_score_ = nullptr;
    int* batch_list_ = nullptr;
    // A batch borrows the first slots of the largest class, which lie together: buffers first, then a ring of chunks. Experts
    // from host memory pass through it: the copy engine fills a chunk as soon as the GPU has used what was in it, for the
    // layer that runs or already for the next one.
    int lend_class_ = 0, lend_slots_ = 0, lent_ = 0;
    std::uint8_t* lend_at_ = nullptr;
    Bytes largest_record_ = 0, chunk_bytes_ = 0;
    static constexpr int kChunks = 8;
    struct Chunk {
        std::uint8_t* at = nullptr;
        hipEvent_t filled = nullptr, used = nullptr;
        bool held = false; // Its experts wait for launches that are not in the stream yet.
    } chunks_[kChunks];
    int next_chunk_ = 0;
    struct Fill {
        int chunk;
        std::vector<int> experts; // In the order of their places.
    };
    std::vector<Fill> ahead_; // For the next layer.
    static Bytes chunk_experts(int rows) { return Bytes(std::clamp(rows / 32, 8, 32)); }
    Bytes batch_bytes(int rows) const { return Batch{}.place(c_, rows, blocks() ? block_.width() : 0, prefill_mode_, nullptr) + kChunks * chunk_experts(rows) * largest_record_; }
    void borrow(int rows);
    void give_back();
    std::size_t per_chunk(int layer) const {
        const auto fit = std::size_t(chunk_bytes_ / layers_[std::size_t(layer)].record);
        return split_ ? std::min(fit, std::size_t(kInboxPart)) : fit;
    }
    std::vector<Fill> plan_fills(int layer, std::vector<int> experts);
    void fill(int layer, const Fill&);
    void fetch_ahead(int layer, int rows);

    // Experts
    std::vector<Pinned> records_; // [layer]: [experts][record]
    std::vector<std::vector<std::uint64_t>> slot_at_; // [kind][slot]
    std::uint64_t* table_ = nullptr;
    std::unique_ptr<ExpertCache> cache_;
    Pinned patches_;
    int patches_end_ = 0;
    std::uint8_t* record_of(Key k) const {
        if (split_) return host_at_[std::size_t(layers_[std::size_t(k.layer)].kind)][std::size_t(host_->slot(k))].host;
        return records_[std::size_t(k.layer)].host<std::uint8_t>() + Bytes(k.expert) * layers_[std::size_t(k.layer)].record;
    }
    // Entry of the table for an expert that is not in VRAM.
    std::uint64_t home(Key k) const {
        if (split_) return host_->slot(k) < 0 ? kAbsent : host_at_[std::size_t(layers_[std::size_t(k.layer)].kind)][std::size_t(host_->slot(k))].device | 1;
        return host_address(k) | 1;
    }
    std::uint64_t host_address(Key k) const { return reinterpret_cast<std::uint64_t>(records_[std::size_t(k.layer)].device<std::uint8_t>() + Bytes(k.expert) * layers_[std::size_t(k.layer)].record); }
    std::uint64_t slot_address(int layer, int slot) const { return slot_at_[std::size_t(layers_[std::size_t(layer)].kind)][std::size_t(slot)]; }
    void patch(Key k, std::uint64_t address);
    void send_patches();
    void load_slot(const ExpertCache::Place& p);
    std::vector<ExpertCache::Place> loading_;
    hipEvent_t copied_ = nullptr;
    // Slots the next steps may take, per class: heads, then lists of kSpares.
    static constexpr int kSpares = 512;
    // If host memory is split (memory.cpp), the same follows for places there.
    static constexpr int kPlaces = 256;
    Bytes spare_heads() const { return align_up(2 * slot_at_.size() * sizeof(Spares::Head), 256); }
    Bytes spare_bytes() const { return spare_heads() + slot_at_.size() * (kSpares + (split_ ? kPlaces : 0)) * sizeof(Spare); }
    Spares spares(int kind) const {
        auto* heads = reinterpret_cast<Spares::Head*>(spares_) + kind;
        auto* lists = reinterpret_cast<Spare*>(spares_ + spare_heads());
        auto* taken = taken_host_.device<int>() + std::size_t(kind) * kSpares;
        const auto kinds = slot_at_.size();
        if (!split_) return {heads, lists + std::size_t(kind) * kSpares, taken, nullptr, nullptr, nullptr};
        return {heads, lists + std::size_t(kind) * kSpares, taken, heads + kinds, lists + kinds * kSpares + std::size_t(kind) * kPlaces, taken + kinds * kSpares};
    }
    void apply_taken();
    void offer_spares();
    std::uint8_t* spares_ = nullptr;
    Pinned spares_host_, taken_host_;
    std::vector<std::vector<ExpertCache::Place>> offered_; // [kind]

    // Host memory that cannot hold every expert (memory.cpp)
    bool split_ = false;
    struct HostPlace {
        std::uint8_t* host;
        std::uint64_t device;
    };
    std::vector<Pinned> host_pieces_;
    std::vector<std::vector<HostPlace>> host_at_; // [kind][slot]
    std::unique_ptr<ExpertCache> host_;           // Ranks are in cache_.
    Loose loose_pieces_;
    std::vector<std::vector<std::uint8_t*>> loose_at_; // [kind][slot]
    std::unique_ptr<ExpertCache> loose_;               // May keep copies of experts that moved up.
    std::vector<std::vector<int>> host_offered_;       // [kind]: slots
    struct Save {
        Key key;
        int from, to, kind;
    };
    static constexpr int kSaves = 24;
    std::vector<Save> saving_;
    // Copies of the VRAM experts that leave next, made while the GPU computes. They take the pinned slots of experts that
    // moved to VRAM and are used a lot there.
    static constexpr int kBackups = 256, kBackupRoom = 768; // Copies a step, slots a class keeps for them
    std::vector<Save> backing_;
    std::vector<int> taken_before_; // [kind]: how far the last step came in the list
    std::vector<char> crowded_;     // [kind]: too few slots for copies were left
    hipEvent_t backed_ = nullptr;
    static constexpr int kInboxPart = kInbox / 4; // Long inputs fill a chunk from a quarter of it.
    Pinned inbox_, faults_;
    int inbox_next_ = 0;
    std::unique_ptr<Crew> crew_;
    std::thread server_;
    std::atomic<int> serving_{0}; // 1: a step runs, -1: end of the thread
    std::exception_ptr fault_error_;
    bool broken_ = false;
    Faults* faults() const { return split_ ? faults_.device<Faults>() : nullptr; }
    void start_split();
    void place_all(const std::vector<int>& kind_of, const std::vector<int>& vram, const std::vector<Bytes>& total, Bytes sum, std::vector<std::uint64_t>& table,
                   rdna4::LoadPhases& phases);
    void fetch_part(Key k, int part, std::uint8_t* record) const;
    void fetch(std::span<const Key> keys, int first);
    void serve();
    void serve_step(bool on);
    void stop_serving();
    struct Room {
        int slot;
        float rank; // Of the expert that has to leave.
    };
    std::vector<Room> loose_room(int kind, int n, float cold);
    void follow_move(Key in, Key out, int moved_to, int kind);
    void offer_places(Spares::Head& head, Spare* list, int kind);
    void save_copies();
    void finish_saves();
    void back_up();
    void finish_backups();
    std::vector<int> pinned_room(int kind, int n);
    void clear_lent(std::span<const ExpertCache::Place> leaving);
    void fill_lent(std::span<const ExpertCache::Place> places);
    void fill_split(int layer, const Fill& f);

    // Second GPU (peer.cpp)
    struct Peer;
    struct PeerDelete {
        void operator()(Peer*) const;
    };
    std::unique_ptr<Peer, PeerDelete> peer_;
    struct Move {
        Key key;
        int slot; // of the second GPU
    };
    static constexpr int kFlight = 16, kMoves = 512; // Experts that move together, and at once around a long input.
    std::vector<float> uses_; // [layer][expert]: over some thousand tokens, times gain_
    float gain_ = 1;
    void open_peer(const std::vector<int>& kind_of);
    void fill_peer();
    void plan_peer(int most);
    void start_moves(int n);
    void finish_moves();
    void move_some();
    void move_many(int n);
    void count_uses(Key k, float n);
    void age_uses(int tokens);
    Letter letter_to_peer(int layer, int M) const;
    void start_peer(int M);
    void enqueue_peer(int M);
    void check_peer();

    int pos_ = 0, committed_ = 0, open_ = 0;
    std::vector<std::int32_t> history_;
    Stats stats_;
};
} // namespace qx
