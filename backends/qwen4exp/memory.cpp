// Where experts are when pinned host memory cannot hold all of them:
//
//   VRAM slots  <->  pinned host slots  <->  ordinary RAM  <-  the file
//
// Most are in one place only. Those that are next to leave a place also have a copy in the one below, so that it costs
// nothing to drop them.
//
// The GPU moves experts between the first two by itself (kernels.hpp, Spares). For any other one its router asks: a thread
// here copies the expert to the inbox, which is pinned, and answers while the kernel waits. The expert that leaves VRAM for it takes
// the pinned slot of the least used one there, so those are copied to ordinary RAM in advance.
#include "impl.hpp"
#include "host_budget.hpp"

#include <chrono>

#include <cstring>
#include <immintrin.h>
#include <limits>
#ifdef _WIN32
#include <windows.h>
#else
#include <cstdlib>
#endif

namespace qx {
Loose::~Loose() {
#ifdef _WIN32
    for (auto* p : pieces_) VirtualFree(p, 0, MEM_RELEASE);
#else
    for (auto* p : pieces_) std::free(p);
#endif
}
std::uint8_t* Loose::take(Bytes bytes) {
#ifdef _WIN32
    auto* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    const std::size_t alloc_bytes = bytes ? std::size_t(bytes) : 4096;
    if (::posix_memalign(&p, 4096, alloc_bytes) != 0) p = nullptr;
    else if (bytes) std::memset(p, 0, std::size_t(bytes));
#endif
    if (p) pieces_.push_back(p);
    return static_cast<std::uint8_t*>(p);
}

// One of the three matrices of an expert.
void EngineImpl::fetch_part(Key k, int part, std::uint8_t* record) const {
    const auto& y = layers_[std::size_t(k.layer)];
    const Bytes at[] = {0, y.experts.up_at, y.experts.down_at};
    if (loose_) {
        if (const int s = loose_->slot(k); s >= 0) {
            const Bytes end[] = {y.experts.up_at, y.experts.down_at, y.record};
            std::memcpy(record + at[part], loose_at_[std::size_t(y.kind)][std::size_t(s)] + at[part], end[part] - at[part]);
            return;
        }
    }
    const char* names[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    const auto& t = weights_.layer(k.layer, names[part]);
    const Bytes each = t.bytes / Bytes(c_.experts);
    files_[t.shard]->read(record + at[part], t.offset + Bytes(k.expert) * each, each);
}
// Fills places of the inbox from `first` on.
void EngineImpl::fetch(std::span<const Key> keys, int first) {
    const auto start = std::chrono::steady_clock::now();
    stats_.fetches += keys.size();
    for (const Key k : keys) stats_.file_reads += !loose_ || loose_->slot(k) < 0;
    crew_->run(keys.size() * 3, [&](std::size_t i) { fetch_part(keys[i / 3], int(i % 3), inbox_.host<std::uint8_t>() + (std::size_t(first) + i / 3) * largest_record_); });
    stats_.fetch_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void EngineImpl::start_split() {
    crew_ = std::make_unique<Crew>(7);
    inbox_ = Pinned(kInbox * largest_record_);
    faults_ = Pinned(sizeof(Faults));
    auto& f = *faults_.host<Faults>();
    std::memset(&f, 0, sizeof(f));
    for (auto& a : f.address) a = reinterpret_cast<std::uint64_t>(inbox_.device<std::uint8_t>());
}
// Gives every expert its first place, without knowing yet which ones matter: the same share for each layer.
void EngineImpl::place_all(const std::vector<int>& kind_of, const std::vector<int>& vram, const std::vector<Bytes>& total, Bytes sum,
                           std::vector<std::uint64_t>& table, rdna4::LoadPhases& phases) {
    start_split();
    const auto kinds = total.size();
    const auto experts = std::size_t(c_.experts);
    std::vector<Bytes> record(kinds);
    for (const auto& y : layers_) record[std::size_t(y.kind)] = y.record;
    host_at_.resize(kinds);
    loose_at_.resize(kinds);
    host_offered_.resize(kinds);
    std::vector<int> pinned, loose;
    const Bytes ram = opt_.expert_ram - std::min(opt_.expert_ram, kInbox * largest_record_);
    for (std::size_t k = 0; k < kinds; ++k) {
        const auto all = total[k] / record[k];
        const double share = double(total[k]) / double(sum);
        const auto planned = std::min<Bytes>(Bytes(double(ram) * share) / record[k], all);
        const auto actual = allocate_records(planned, record[k], [&](Bytes n) {
            try {
                host_pieces_.emplace_back(n * record[k]);
            } catch (const std::runtime_error&) {
                (void)hipGetLastError(); // Clear the failed allocation before trying a smaller one.
                return false;
            }
            const auto& p = host_pieces_.back();
            for (Bytes s = 0; s < n; ++s) host_at_[k].push_back({p.host<std::uint8_t>() + s * record[k], reinterpret_cast<std::uint64_t>(p.device<std::uint8_t>() + s * record[k])});
            return true;
        });
        pinned.push_back(int(host_at_[k].size()));
        // Room for the experts of lent slots too, and for copies of pinned ones.
        const Bytes above = Bytes(vram[k]) + host_at_[k].size() - std::min<Bytes>(host_at_[k].size() / 8, kBackupRoom);
        const Bytes wanted = (above < all ? all - above : 0) + (int(k) == lend_class_ ? Bytes(lend_slots_) : 0) + kPlaces;
        const auto target = loose_target(planned, actual, Bytes(double(opt_.expert_loose) * share) / record[k], wanted, all);
        allocate_records(target, record[k], [&](Bytes n) {
            auto* p = loose_pieces_.take(n * record[k]);
            for (Bytes s = 0; p && s < n; ++s) loose_at_[k].push_back(p + s * record[k]);
            return p != nullptr;
        });
        loose.push_back(int(loose_at_[k].size()));
        stats_.host_slots += host_at_[k].size();
        stats_.loose_slots += loose_at_[k].size();
    }
    phases.mark("pin");
    host_ = std::make_unique<ExpertCache>(c_.experts, kind_of, pinned);
    if (stats_.loose_slots) loose_ = std::make_unique<ExpertCache>(c_.experts, kind_of, loose);

    std::vector<Key> to_vram;
    std::vector<std::pair<Key, std::uint8_t*>> to_ram;
    std::vector<int> v(kinds), h(kinds), o(kinds), room(kinds); // room: pinned slots left empty for copies
    for (std::size_t k = 0; k < kinds; ++k) {
        const int all = int(total[k] / record[k]);
        room[k] = std::clamp(vram[k] + pinned[k] + loose[k] - all, 0, std::min(pinned[k] / 8, kBackupRoom));
    }
    std::fill(table.begin(), table.end(), kAbsent);
    for (int e = 0; e < c_.experts; ++e)
        for (int l = 0; l < int(layers_.size()); ++l) {
            const auto k = std::size_t(kind_of[std::size_t(l)]);
            const Key key{l, e};
            auto& entry = table[std::size_t(l) * experts + std::size_t(e)];
            if (v[k] < vram[k]) {
                entry = slot_at_[k][std::size_t(v[k])];
                cache_->put(key, v[k]++);
                to_vram.push_back(key);
            } else if (h[k] < pinned[k] - room[k]) {
                const auto& place = host_at_[k][std::size_t(h[k])];
                entry = place.device | 1;
                host_->put(key, h[k]++);
                to_ram.emplace_back(key, place.host);
            } else if (o[k] < loose[k]) {
                to_ram.emplace_back(key, loose_at_[k][std::size_t(o[k]++)]);
            }
        }
    parallel(to_ram.size() * 3, 16, [&](std::size_t i) { fetch_part(to_ram[i / 3].first, int(i % 3), to_ram[i / 3].second); });
    phases.mark("read");
    o.assign(kinds, 0);
    for (const auto& [key, at] : to_ram)
        if (const auto k = std::size_t(kind_of[std::size_t(key.layer)]); host_->slot(key) < 0) loose_->put(key, o[k]++);
    // Half of the inbox is read from the file while the GPU copies the other.
    constexpr std::size_t kHalf = kInbox / 2;
    for (std::size_t first = 0, n; first < to_vram.size(); first += n) {
        n = std::min(to_vram.size() - first, kHalf);
        auto* from = inbox_.host<std::uint8_t>() + first / kHalf % 2 * kHalf * largest_record_;
        parallel(n * 3, 16, [&](std::size_t i) { fetch_part(to_vram[first + i / 3], int(i % 3), from + i / 3 * largest_record_); });
        ok(hipStreamSynchronize(copies_), "expert upload");
        for (std::size_t i = 0; i < n; ++i) {
            const Key key = to_vram[first + i];
            ok(hipMemcpyAsync(reinterpret_cast<void*>(slot_address(key.layer, cache_->slot(key))), from + i * largest_record_, layers_[std::size_t(key.layer)].record,
                              hipMemcpyHostToDevice, copies_), "expert upload");
        }
    }
}
void EngineImpl::serve() {
    auto& f = *faults_.host<Faults>();
    auto& asked = *reinterpret_cast<volatile unsigned*>(&f.asked);
    auto& answered = *reinterpret_cast<volatile unsigned*>(&f.answered);
    for (;;) {
        serving_.wait(0);
        if (serving_ < 0) return;
        while (serving_ == 1) {
            const unsigned number = asked;
            if (number == answered) {
                _mm_pause();
                continue;
            }
            _mm_lfence();
            // Experts of earlier layers have left the inbox: this layer's router runs behind them.
            const int count = std::clamp(f.count, 0, kInbox);
            if (inbox_next_ + count > kInbox) inbox_next_ = 0;
            try {
                std::vector<Key> keys;
                for (int i = 0; i < count; ++i) keys.push_back({f.layer, f.expert[i]});
                fetch(keys, inbox_next_);
                for (int i = 0; i < count; ++i)
                    f.address[i] = reinterpret_cast<std::uint64_t>(inbox_.device<std::uint8_t>() + std::size_t(inbox_next_ + i) * largest_record_);
            } catch (...) {
                fault_error_ = std::current_exception();
                f.failed = 1;
            }
            inbox_next_ += count;
            _mm_sfence();
            answered = number;
        }
    }
}
void EngineImpl::serve_step(bool on) {
    if (!split_) return;
    if (on) {
        if (broken_) throw std::runtime_error("experts were lost after a failed read; load the model again");
        if (!server_.joinable()) server_ = std::thread([this] { serve(); });
        serving_ = 1;
        serving_.notify_one();
        return;
    }
    serving_ = 0;
    if (!faults_.host<Faults>()->failed) return;
    broken_ = true;
    if (fault_error_) std::rethrow_exception(std::exchange(fault_error_, nullptr));
    throw std::runtime_error("reading experts from the model file took too long");
}
void EngineImpl::stop_serving() {
    if (!server_.joinable()) return;
    serving_ = -1;
    serving_.notify_one();
    server_.join();
}

// Follows a move of the GPU: `in` took the slot of `out`.
void EngineImpl::follow_move(Key in, Key out, int moved_to, int kind) {
    for (auto& s : saving_)
        if (s.key.layer == in.layer && s.key.expert == in.expert) s.key = {};
    if (host_->slot(out) >= 0) return; // It had a copy, and so has `in` if it came from pinned memory.
    if (const int h = host_->slot(in); h >= 0) host_->put(out, h);
    else if (moved_to >= 0) host_->put(out, host_offered_[std::size_t(kind)][std::size_t(moved_to)]);
}
// Slots of ordinary RAM that can take another expert: empty ones and copies first, then those of the least used experts.
// Copies of pinned experts colder than `cold` stay, since those are about to leave. The slots are empty afterwards.
std::vector<EngineImpl::Room> EngineImpl::loose_room(int kind, int n, float cold) {
    constexpr float kNobody = -std::numeric_limits<float>::max();
    std::vector<Room> room;
    for (const int s : loose_->vacant(kind, n)) room.push_back({s, kNobody});
    if (int(room.size()) == n) return room;
    const auto rank = [&](Key k) {
        const float r = cache_->rank(k);
        if (cache_->slot(k) >= 0) return kNobody;
        if (host_->slot(k) >= 0) return r > cold ? kNobody : -kNobody;
        return std::max(r, -1e30f);
    };
    for (const auto& p : loose_->spares(kind, n - int(room.size()), rank)) {
        const float r = rank(p.key);
        if (r == -kNobody) break;
        room.push_back({p.slot, r});
    }
    return room;
}
// Pinned slots that can be written without losing an expert: empty ones, then copies of the most used experts in VRAM.
// The slots are empty afterwards.
std::vector<int> EngineImpl::pinned_room(int kind, int n) {
    auto slots = host_->vacant(kind, n);
    constexpr float kStays = std::numeric_limits<float>::max();
    const auto rank = [&](Key k) { return cache_->slot(k) >= 0 ? -cache_->rank(k) : kStays; };
    // The coldest ones are copies for the next steps.
    const float soon = offered_[std::size_t(kind)].empty() ? -kStays : cache_->rank(offered_[std::size_t(kind)].back().key);
    for (const auto& p : host_->spares(kind, n - int(slots.size()), rank)) {
        if (rank(p.key) == kStays || cache_->rank(p.key) <= soon) break;
        host_->clear(kind, p.slot);
        slots.push_back(p.slot);
    }
    return slots;
}
// While the GPU runs a step. It may take slots meanwhile: finish_backups() tells which copies are good.
void EngineImpl::back_up() {
    for (std::size_t kind = 0; kind < offered_.size(); ++kind) {
        std::vector<ExpertCache::Place> todo;
        const auto& next = offered_[kind];
        // This step probably takes the first ones.
        for (auto i = std::min(next.size() / 2, std::size_t(taken_before_[kind])); i < next.size() && todo.size() < std::size_t(kBackups); ++i)
            if (host_->slot(next[i].key) < 0) todo.push_back(next[i]);
        const auto& listed = host_offered_[kind];
        std::size_t at = 0;
        const auto room = pinned_room(int(kind), int(todo.size() + listed.size()));
        crowded_[kind] = room.size() < todo.size() + listed.size();
        for (const int s : room) {
            if (at == todo.size()) break;
            if (std::find(listed.begin(), listed.end(), s) != listed.end()) continue; // The GPU may write there.
            const auto& p = todo[at++];
            ok(hipMemcpyAsync(host_at_[kind][std::size_t(s)].host, reinterpret_cast<void*>(slot_address(p.key.layer, p.slot)), layers_[std::size_t(p.key.layer)].record,
                              hipMemcpyDeviceToHost, copies_), "expert download");
            backing_.push_back({p.key, p.slot, s, int(kind)});
        }
    }
    if (!backing_.empty()) ok(hipEventRecord(backed_, copies_), "expert download");
}
void EngineImpl::finish_backups() {
    if (backing_.empty()) return;
    ok(hipEventSynchronize(backed_), "expert download");
    for (const auto& b : backing_)
        if (cache_->slot(b.key) == b.from) host_->put(b.key, b.to);
    backing_.clear();
}
// Pinned slots the next step may take, least used first, and copies to make of experts there that have none.
void EngineImpl::offer_places(Spares::Head& head, Spare* list, int kind) {
    auto& offered = host_offered_[std::size_t(kind)];
    const auto& at = host_at_[std::size_t(kind)];
    offered = host_->vacant(kind, kPlaces / 8);
    for (std::size_t i = 0; i < offered.size(); ++i) list[i] = {at[std::size_t(offered[i])].device, 0, ~0u, -1};
    constexpr float kStays = std::numeric_limits<float>::max();
    auto cold = host_->spares(kind, kPlaces - int(offered.size()), [&](Key k) { return cache_->slot(k) >= 0 ? kStays : cache_->rank(k); });
    while (!cold.empty() && cache_->slot(cold.back().key) >= 0) cold.pop_back();
    const auto offer = [&](const ExpertCache::Place& p) {
        const auto address = at[std::size_t(p.slot)].device;
        list[offered.size()] = {address, address | 1, std::uint32_t(p.key.layer * c_.experts + p.key.expert), p.key.layer};
        offered.push_back(p.slot);
    };
    std::vector<ExpertCache::Place> single;
    for (const auto& p : cold) {
        if (!loose_ || loose_->slot(p.key) >= 0) offer(p);
        else single.push_back(p);
    }
    if (const int n = std::min(int(single.size()), kSaves - int(saving_.size())); loose_ && n > 0) {
        const auto room = loose_room(kind, n, cache_->rank(cold.back().key));
        for (std::size_t i = 0; i < room.size(); ++i) {
            if (room[i].rank >= std::max(cache_->rank(single[i].key), -1e30f)) break;
            loose_->clear(kind, room[i].slot);
            saving_.push_back({single[i].key, single[i].slot, room[i].slot, kind});
        }
    }
    for (const auto& p : single) offer(p);
    head = {0, unsigned(offered.size())};
}
// While the GPU runs. finish_saves() tells which copies are good.
void EngineImpl::save_copies() {
    for (const auto& s : saving_)
        std::memcpy(loose_at_[std::size_t(s.kind)][std::size_t(s.to)], host_at_[std::size_t(s.kind)][std::size_t(s.from)].host, layers_[std::size_t(s.key.layer)].record);
}
void EngineImpl::finish_saves() {
    for (const auto& s : saving_)
        if (s.key && host_->slot(s.key) == s.from) {
            loose_->put(s.key, s.to);
            if (!crowded_[std::size_t(s.kind)] || cache_->slot(s.key) >= 0) continue;
            host_->clear(s.kind, s.from);
            patch(s.key, kAbsent);
        }
    saving_.clear();
}

// The experts of lent slots go to free pinned slots and to ordinary RAM, or else take the pinned slots of less used ones.
void EngineImpl::clear_lent(std::span<const ExpertCache::Place> leaving) {
    if (leaving.empty()) return;
    const int kind = lend_class_;
    const auto k = std::size_t(kind);
    const Bytes record = layers_[std::size_t(leaving[0].key.layer)].record;
    const auto rank = [&](Key e) { return cache_->rank(e); };
    std::vector<ExpertCache::Place> order;
    for (const auto& p : leaving) {
        if (host_->slot(p.key) >= 0 || (loose_ && loose_->slot(p.key) >= 0)) patch(p.key, home(p.key));
        else order.push_back(p);
    }
    std::sort(order.begin(), order.end(), [&](auto& a, auto& b) { return rank(a.key) > rank(b.key); });
    std::size_t at = 0;
    const auto download = [&](std::uint8_t* to, const ExpertCache::Place& p) {
        ok(hipMemcpyAsync(to, reinterpret_cast<void*>(slot_address(p.key.layer, p.slot)), record, hipMemcpyDeviceToHost, copies_), "expert download");
    };
    const auto to_host = [&](int slot) {
        const auto& p = order[at++];
        const auto& place = host_at_[k][std::size_t(slot)];
        download(place.host, p);
        patch(p.key, place.device | 1);
        host_->put(p.key, slot);
    };
    for (const int s : pinned_room(kind, int(order.size()))) to_host(s);
    if (loose_ && at < order.size()) {
        auto room = loose_room(kind, int(order.size() - at), std::numeric_limits<float>::max());
        std::size_t good = 0;
        while (good < room.size() && room[good].rank < std::max(rank(order[at + good].key), -1e30f)) ++good;
        for (std::size_t first = 0, n; first < good; first += n) {
            n = std::min(good - first, std::size_t(kInbox));
            for (std::size_t i = 0; i < n; ++i) download(inbox_.host<std::uint8_t>() + i * largest_record_, order[at + i]);
            ok(hipStreamSynchronize(copies_), "expert download");
            crew_->run(n, [&](std::size_t i) { std::memcpy(loose_at_[k][std::size_t(room[first + i].slot)], inbox_.host<std::uint8_t>() + i * largest_record_, record); });
            for (std::size_t i = 0; i < n; ++i) {
                loose_->put(order[at + i].key, room[first + i].slot);
                patch(order[at + i].key, kAbsent);
            }
            at += n;
        }
    }
    if (at < order.size())
        for (const auto& c : host_->spares(kind, int(order.size() - at), rank)) {
            if (at == order.size() || rank(c.key) >= rank(order[at].key)) break;
            patch(c.key, kAbsent);
            to_host(c.slot);
        }
    for (; at < order.size(); ++at) patch(order[at].key, kAbsent);
    ok(hipStreamSynchronize(copies_), "expert download");
}
// Copies experts of a layer to a chunk. Those that are not pinned go through a part of the inbox.
void EngineImpl::fill_split(int layer, const Fill& f) {
    const Bytes record = layers_[std::size_t(layer)].record;
    const int parts = kInbox / kInboxPart, first = f.chunk % parts * kInboxPart;
    std::vector<Key> keys;
    for (const int e : f.experts)
        if (const Key k{layer, e}; host_->slot(k) < 0) keys.push_back(k);
    if (!keys.empty()) {
        ok(hipEventSynchronize(chunks_[(f.chunk + kChunks - parts) % kChunks].filled), "expert upload");
        fetch(keys, first);
    }
    std::vector<const std::uint8_t*> from;
    int next = first;
    for (const int e : f.experts) from.push_back(host_->slot({layer, e}) < 0 ? inbox_.host<std::uint8_t>() + std::size_t(next++) * largest_record_ : record_of({layer, e}));
    for (std::size_t i = 0, n; i < from.size(); i += n) {
        for (n = 1; i + n < from.size() && from[i + n] == from[i] + n * record;) ++n;
        ok(hipMemcpyAsync(chunks_[f.chunk].at + i * record, from[i], n * record, hipMemcpyHostToDevice, copies_), "expert upload");
    }
}
// Fills lent slots again and waits for it, since the GPU may write to pinned slots in the next step.
void EngineImpl::fill_lent(std::span<const ExpertCache::Place> places) {
    ok(hipStreamSynchronize(stream_), "expert upload");
    patches_end_ = 0;
    std::vector<Key> keys;
    for (std::size_t first = 0, last; first < places.size(); first = last) {
        keys.clear();
        for (last = first; last < places.size() && keys.size() < std::size_t(kInbox); ++last)
            if (host_->slot(places[last].key) < 0) keys.push_back(places[last].key);
        fetch(keys, 0);
        std::size_t n = 0;
        for (std::size_t i = first; i < last; ++i) {
            const Key k = places[i].key;
            const auto* from = host_->slot(k) < 0 ? inbox_.host<std::uint8_t>() + n++ * largest_record_ : record_of(k);
            ok(hipMemcpyAsync(reinterpret_cast<void*>(slot_address(k.layer, places[i].slot)), from, layers_[std::size_t(k.layer)].record, hipMemcpyHostToDevice, copies_),
               "expert upload");
        }
        ok(hipStreamSynchronize(copies_), "expert upload");
    }
    for (const auto& p : places) {
        cache_->put(p.key, p.slot);
        patch(p.key, slot_address(p.key.layer, p.slot));
    }
    send_patches();
    ok(hipStreamSynchronize(stream_), "expert upload");
    patches_end_ = 0;
}
} // namespace qx
