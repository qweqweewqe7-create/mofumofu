#pragma once
// Experts of one size that do not all fit in VRAM. The GPU runs a whole step without the host: the router looks the experts
// up in a table, and one that is only in RAM is copied into the slot of a less used one by the kernel that needs it. Between
// steps the host learns what moved, copies the experts that leave next to RAM and offers their slots.
// expert_residency.hpp has the bookkeeping. The first half of this file is for kernels, the second for engines.
#include <rdna4/runtime/expert_residency.hpp>
#include <rdna4/runtime/stream_done.hpp>

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rdna4::runtime {
inline constexpr std::uint64_t kOutside = 1ull << 63;
struct CacheSpare {
    std::uint64_t slot, home; // 0 ends the list. home: where the expert in the slot also is in RAM.
    std::int32_t index, layer;
};
inline constexpr int kCacheSpares = ExpertResidency::kMostSpares;
struct ExpertCacheView {
    std::uint64_t* table;     // [layers * experts] address of the record, with kOutside if that is in RAM.
    unsigned* taken;          // Spares used in this step. The first router of a step sets it to zero.
    const CacheSpare* spares; // This and the next are mapped host memory.
    std::int32_t* taken_by;   // Index of the expert that took a spare.
    int experts;              // Per layer.
};

#if defined(__HIP__)
// Finds the record of an expert. If it is only in RAM, `from` is where: fetch() then brings it to `record`, a slot. Without a
// slot left `record` itself is in RAM.
__device__ __forceinline__ void find_expert(const ExpertCacheView& c, int layer, int id, const std::uint8_t*& record, const std::uint8_t*& from) {
    const int index = layer * c.experts + id;
    const std::uint64_t entry = c.table[index];
    from = nullptr;
    record = reinterpret_cast<const std::uint8_t*>(entry & ~kOutside);
    if (!(entry & kOutside)) return;
    for (unsigned n; (n = atomicAdd(c.taken, 1u)) < unsigned(kCacheSpares);) {
        const CacheSpare spare = c.spares[n];
        if (!spare.slot) return;
        if (spare.layer == layer) continue; // This layer may read it.
        c.table[spare.index] = spare.home | kOutside;
        c.table[index] = spare.slot;
        c.taken_by[n] = index;
        from = record;
        record = reinterpret_cast<const std::uint8_t*>(spare.slot);
        return;
    }
}
// Bytes [at, at + bytes) of a record on the way into its slot, by a workgroup of 256. Only this workgroup may read them in the
// same launch, behind __syncthreads().
__device__ __forceinline__ void fetch(const std::uint8_t* record, const std::uint8_t* from, std::size_t at, int bytes) {
    if (!from) return;
    auto* to = reinterpret_cast<uint4*>(const_cast<std::uint8_t*>(record) + at);
    for (int i = threadIdx.x; i < bytes / 16; i += 256) to[i] = reinterpret_cast<const uint4*>(from + at)[i];
    __threadfence();
}
#endif

class ExpertCache {
public:
    ExpertCache() = default;
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    ~ExpertCache() { release(); }

    // Takes the pinned RAM first: false if Windows does not give what is necessary. bytes: of a record, a multiple of 256.
    // records: as many as the RAM is good for. More than every expert are of no use, and fewer than necessary are not possible.
    bool allocate(int layers, int per_layer, int slots, std::size_t bytes, int records = 0, int spares = ExpertResidency::kSpares) {
        release();
        const int all = layers * per_layer, least = ExpertResidency::records_for(all, slots, spares);
        records = std::clamp(records, least, all);
        per_layer_ = per_layer;
        bytes_ = bytes;
        for (int have = 0; have < records; have += kChunk) {
            void *host = nullptr, *device = nullptr;
            if (hipHostMalloc(&host, std::size_t(std::min(kChunk, records - have)) * bytes, hipHostMallocMapped) != hipSuccess ||
                hipHostGetDevicePointer(&device, host, 0) != hipSuccess) {
                (void)hipGetLastError();
                if (host) (void)hipHostFree(host);
                if (have >= least) {
                    records = have;
                    break;
                }
                release();
                return false;
            }
            chunks_.emplace_back(static_cast<std::uint8_t*>(host), reinterpret_cast<std::uint64_t>(device));
        }
        most_ = ExpertResidency::spares_for(all, slots, records, spares);
        residency = ExpertResidency(all, slots, records);
        return true;
    }
    // Once every expert has its first place in `residency`. Copies go through a stream of their own.
    void start(std::vector<std::uint8_t*> slots, hipStream_t copies) {
        slots_ = std::move(slots);
        copies_ = copies;
        const auto entries = std::size_t(residency.experts());
        const std::size_t spares = kCacheSpares * sizeof(CacheSpare), taken = kCacheSpares * sizeof(std::int32_t);
        void* seen = nullptr;
        check(hipEventCreateWithFlags(&copied_, hipEventDisableTiming));
        check(hipEventCreateWithFlags(&filled_, hipEventDisableTiming));
        check(hipMalloc(&device_, entries * sizeof(std::uint64_t) + 256));
        check(hipHostMalloc(reinterpret_cast<void**>(&table_), entries * sizeof(std::uint64_t), hipHostMallocMapped));
        check(hipHostGetDevicePointer(&seen, table_, 0));
        table_device_ = static_cast<const std::uint64_t*>(seen);
        check(hipHostMalloc(reinterpret_cast<void**>(&mapped_), spares + taken, hipHostMallocMapped | hipHostMallocCoherent));
        std::memset(mapped_, 0, spares);
        std::memset(mapped_ + spares, 0xff, taken);
        check(hipHostGetDevicePointer(&seen, mapped_, 0));
        auto* mapped = static_cast<std::uint8_t*>(seen);
        spares_ = reinterpret_cast<CacheSpare*>(mapped_);
        taken_by_ = reinterpret_cast<std::int32_t*>(mapped_ + spares);
        auto* table = static_cast<std::uint64_t*>(device_);
        view_ = {table, reinterpret_cast<unsigned*>(table + entries), reinterpret_cast<const CacheSpare*>(mapped),
                 reinterpret_cast<std::int32_t*>(mapped + spares), per_layer_};
    }
    void release() {
        for (auto& c : chunks_) (void)hipHostFree(c.first);
        chunks_.clear();
        for (void* p : {static_cast<void*>(table_), static_cast<void*>(mapped_)}) if (p) (void)hipHostFree(p);
        if (device_) (void)hipFree(device_);
        for (auto* e : {copied_, filled_}) if (e) (void)hipEventDestroy(e);
        table_ = nullptr, table_device_ = nullptr, mapped_ = nullptr, device_ = nullptr, copied_ = nullptr, filled_ = nullptr;
        slots_.clear(), copying_.clear(), filling_.clear(), offered_.clear();
    }

    explicit operator bool() const { return !slots_.empty(); }
    const ExpertCacheView& view() const { return view_; }
    std::size_t bytes() const { return bytes_; }
    std::uint8_t* slot(int s) const { return slots_[std::size_t(s)]; }
    std::uint8_t* record(int r) const { return chunks_[std::size_t(r / kChunk)].first + std::size_t(r % kChunk) * bytes_; }
    // Where a kernel finds the RAM copy of an expert.
    std::uint64_t home(int expert) const {
        const int r = residency.record(expert);
        return chunks_[std::size_t(r / kChunk)].second + std::size_t(r % kChunk) * bytes_;
    }

    // Puts the table on the GPU, and slots on offer. Only while no step runs.
    void publish(hipStream_t s) {
        upload(s);
        check(hipStreamSynchronize(s));
        offer();
    }
    // After a step, once residency.used() has its experts. s: the stream of the steps, if fill() was used.
    void settle(hipStream_t s = nullptr) {
        bool changed = false;
        for (std::size_t n = 0; n < offered_.size(); ++n) {
            const int by = taken_by_[n];
            if (by < 0) continue;
            taken_by_[n] = -1;
            residency.put(by, offered_[n]);
            changed = true;
        }
        // After the spares that the GPU took: the table it has then says the same.
        if (!filling_.empty() && hipEventQuery(filled_) == hipSuccess) {
            place();
            upload(s); // Before the next step. The table in RAM changes again only after that step.
            changed = true;
        }
        if (!copying_.empty() && hipEventQuery(copied_) == hipSuccess) copying_.clear(), changed = true;
        if (!changed) return;
        offer();
        copy_cold(most_ * 3 / 4);
    }

    // Until the copies to RAM, and those of fill(), are there. Before the slots are used for something else.
    void finish() {
        if (!copying_.empty()) check(hipEventSynchronize(copied_));
        copying_.clear();
        if (filling_.empty()) return;
        check(hipEventSynchronize(filled_));
        place();
        upload(copies_);
        check(hipStreamSynchronize(copies_));
    }
    // Slots that can be overwritten now, coldest first. They stay with their experts until residency.vacate().
    std::vector<int> free_slots(int most) {
        finish();
        copy_cold(2 * most_);
        finish();
        std::vector<int> free;
        for (const int s : residency.coldest(most_))
            if (int(free.size()) < most && residency.record(residency.holder(s)) >= 0) free.push_back(s);
        return free;
    }
    // After a prompt: experts it used more go into the empty slots `to` and those of less used ones. publish() has to follow.
    void improve(std::vector<int> to) {
        finish();
        for (int round = 0;; ++round) {
            const auto in = residency.wanted(int(to.size()));
            std::size_t n = 0;
            for (; n < in.size(); ++n) {
                if (const int e = residency.holder(to[n]); e >= 0 && residency.use(in[n]) < residency.use(e) * 1.5f + residency.unit()) break;
                check(hipMemcpyAsync(slot(to[n]), record(residency.record(in[n])), bytes_, hipMemcpyHostToDevice, copies_));
                residency.put(in[n], to[n]);
            }
            check(hipStreamSynchronize(copies_));
            const bool more = n == to.size() && round < 2;
            to = free_slots(most_);
            if (!more || to.empty()) return;
        }
    }

    // After a prompt: the experts it used most go into the empty slots `to`, without waiting for the copies. Until settle()
    // or finish() sees them arrive, those slots are on nobody's list, and their experts are found in RAM. publish() follows.
    void fill(const std::vector<int>& to) {
        finish();
        const auto in = residency.wanted(int(to.size()));
        for (std::size_t n = 0; n < in.size(); ++n) {
            const int r = residency.record(in[n]);
            if (r < 0) continue;
            check(hipMemcpyAsync(slot(to[n]), record(r), bytes_, hipMemcpyHostToDevice, copies_));
            filling_.push_back({in[n], to[n]});
        }
        if (!filling_.empty()) check(hipEventRecord(filled_, copies_));
    }

    ExpertResidency residency;

private:
    static constexpr int kChunk = 64; // Records in one allocation.
    static void check(hipError_t e) {
        if (e != hipSuccess) throw std::runtime_error(std::string("HIP expert cache: ") + hipGetErrorString(e));
    }
    // An expert that found a slot in the meantime, on the GPU's own, keeps it. Its copy waits for the next fill.
    void place() {
        for (const auto& [e, s] : filling_) if (residency.slot(e) < 0) residency.put(e, s);
        filling_.clear();
    }
    void upload(hipStream_t s) {
        for (int e = 0; e < residency.experts(); ++e) {
            const int at = residency.slot(e);
            table_[e] = at >= 0 ? reinterpret_cast<std::uint64_t>(slot(at)) : home(e) | kOutside;
        }
        // A kernel reads it: a copy through the DMA engine would wait behind those of fill().
        check(copy_pinned(view_.table, table_device_, std::size_t(residency.experts()) * sizeof(std::uint64_t), hipMemcpyHostToDevice, s));
    }
    void offer() {
        offered_.clear();
        for (const int s : residency.coldest(most_)) {
            const int e = residency.holder(s);
            if (residency.record(e) < 0 || std::ranges::any_of(copying_, [&](const auto& c) { return c.expert == e; })) continue;
            spares_[offered_.size()] = {reinterpret_cast<std::uint64_t>(slot(s)), home(e), e, e / per_layer_};
            offered_.push_back(s);
        }
        std::fill(spares_ + offered_.size(), spares_ + kCacheSpares, CacheSpare{});
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    void copy_cold(int most) {
        if (!copying_.empty()) return;
        // Looks further than the slots on offer, so that the copies are there in time.
        copying_ = residency.copies(residency.coldest(most_ * 3 / 2), most);
        for (const auto& c : copying_) {
            // The record's old expert is in VRAM and not on offer, so nobody reads the record.
            residency.store(c.expert, c.record);
            check(hipMemcpyAsync(record(c.record), slot(c.slot), bytes_, hipMemcpyDeviceToHost, copies_));
        }
        if (!copying_.empty()) check(hipEventRecord(copied_, copies_));
    }

    int per_layer_ = 1, most_ = ExpertResidency::kSpares;
    std::size_t bytes_ = 0;
    std::vector<std::pair<std::uint8_t*, std::uint64_t>> chunks_; // Host and device address.
    std::vector<std::uint8_t*> slots_;
    hipStream_t copies_ = nullptr;
    hipEvent_t copied_ = nullptr, filled_ = nullptr;
    void* device_ = nullptr;
    std::uint64_t* table_ = nullptr;
    const std::uint64_t* table_device_ = nullptr;
    std::uint8_t* mapped_ = nullptr;
    CacheSpare* spares_ = nullptr;
    volatile std::int32_t* taken_by_ = nullptr;
    ExpertCacheView view_{};
    std::vector<ExpertResidency::Copy> copying_;
    std::vector<std::pair<int, int>> filling_; // Expert and slot of fill().
    std::vector<int> offered_; // Slots, in the order of the spares.
};
} // namespace rdna4::runtime
