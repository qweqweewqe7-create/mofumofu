// Experts on a second GPU: those that are used less than the ones the first GPU has room for, but more than the rest. They
// change slowly, since its link is slow. Which GPU has an expert makes no difference for the results.
//
// Before a step the host enqueues the work of all layers on the second GPU: wait for the letter of the router, compute, answer.
// It then has nothing to do with the two while they run.
#include "impl.hpp"

#include <cstring>
#include <deque>

namespace qx {
struct EngineImpl::Peer {
    int device = -1;
    hipStream_t stream = nullptr, copies = nullptr;
    rdna4::runtime::StreamDone done;
    Arena memory;
    std::vector<std::vector<std::uint64_t>> slot_at; // [kind][slot]
    std::unique_ptr<ExpertCache> held;
    Pinned mail;
    void* mail_there = nullptr; // As the second GPU sees it.
    Bytes letter_bytes = 0;
    std::uint8_t* letter = nullptr;
    Act* act = nullptr;
    unsigned* parts = nullptr;
    unsigned number = 0;
    std::vector<Move> planned; // The best one last.
    struct Flight {
        hipEvent_t there = nullptr;
        std::vector<Move> moves;
    };
    std::deque<Flight> flights;
    std::vector<hipEvent_t> events; // Unused ones.

    ~Peer() {
        if (mail.host<void>()) *failed(mail.host<std::uint8_t>()) = 1;
        (void)hipSetDevice(device);
        for (auto* s : {stream, copies})
            if (s) (void)hipStreamSynchronize(s), (void)hipStreamDestroy(s);
        done.reset();
        for (const auto& f : flights) (void)hipEventDestroy(f.there);
        for (const auto e : events) (void)hipEventDestroy(e);
    }
    static unsigned* failed(std::uint8_t* mail) { return reinterpret_cast<unsigned*>(mail); }
    // [failed][layers][call | jobs, x | y]
    Letter at(void* base, int layer, int M, const Config& c) const {
        auto* p = static_cast<std::uint8_t*>(base) + 256 + Bytes(layer) * letter_bytes;
        Letter l;
        l.call = reinterpret_cast<Call*>(p);
        p += 256;
        l.jobs = reinterpret_cast<Job*>(p);
        l.x = reinterpret_cast<Act*>(p + Letter::jobs_bytes(M, c.top));
        l.y = reinterpret_cast<float*>(static_cast<std::uint8_t*>(base) + 256 + Bytes(layer) * letter_bytes + 256 + align_up(Letter::bytes(kMaxRows, c.top, c.E), 256));
        l.failed = failed(static_cast<std::uint8_t*>(base));
        l.number = number;
        return l;
    }
};
void EngineImpl::PeerDelete::operator()(Peer* p) const { delete p; }

void EngineImpl::open_peer(const std::vector<int>& kind_of) {
    if (opt_.peer < 0) return;
    if (split_) {
        std::fprintf(stderr, "[mofu] qwen4exp: the second GPU stays unused, it needs all experts in pinned memory\n");
        return;
    }
    peer_.reset(new Peer);
    auto& p = *peer_;
    p.device = opt_.peer;
    p.letter_bytes = 256 + align_up(Letter::bytes(kMaxRows, c_.top, c_.E), 256) + align_up(Bytes(kMaxRows) * (c_.top + 1) * c_.E * sizeof(float), 256);
    p.mail = Pinned(256 + Bytes(c_.layers) * p.letter_bytes);
    std::memset(p.mail.host<void>(), 0, 256 + Bytes(c_.layers) * p.letter_bytes);
    ok(hipSetDevice(p.device), "second GPU");
    ok(hipHostGetDevicePointer(&p.mail_there, p.mail.host<void>(), 0), "mapped host memory");
    ok(hipStreamCreateWithFlags(&p.stream, hipStreamNonBlocking), "stream");
    ok(hipStreamCreateWithFlags(&p.copies, hipStreamNonBlocking), "stream");
    p.letter = p.memory.of<std::uint8_t>(Letter::bytes(kMaxRows, c_.top, c_.E));
    p.act = p.memory.of<Act>(std::size_t(kMaxRows) * (c_.top + 1) * (c_.ff / 32));
    p.parts = p.memory.of<unsigned>(1);
    ok(hipMemsetAsync(p.parts, 0, sizeof(unsigned), p.stream), "second GPU");
    std::size_t free = 0, all = 0;
    ok(hipMemGetInfo(&free, &all), "device memory");
    Bytes budget = free > opt_.peer_reserve ? free - opt_.peer_reserve : 0;
    std::vector<Bytes> total(slot_at_.size()), record(slot_at_.size());
    for (int l = 0; l < c_.layers; ++l) {
        const auto& y = layers_[std::size_t(l)];
        record[std::size_t(y.kind)] = y.record;
        total[std::size_t(y.kind)] += y.record * c_.experts;
    }
    const auto sum = std::accumulate(total.begin(), total.end(), Bytes(0));
    budget = std::min(budget, sum / 2);
    std::vector<int> count(total.size());
    p.slot_at.resize(total.size());
    for (std::size_t kind = 0; kind < total.size(); ++kind) {
        if (!record[kind]) continue;
        count[kind] = int(Bytes(double(budget) * double(total[kind]) / double(sum)) / record[kind]);
        for (Bytes left = Bytes(count[kind]); left;) {
            const auto part = std::min<Bytes>(left, Bytes(512) * MiB / record[kind]);
            const auto base = reinterpret_cast<std::uint64_t>(p.memory.take(part * record[kind]));
            for (Bytes s = 0; s < part; ++s) p.slot_at[kind].push_back(base + s * record[kind]);
            left -= part;
        }
    }
    p.held = std::make_unique<ExpertCache>(c_.experts, kind_of, count);
    stats_.away_slots = std::size_t(std::accumulate(count.begin(), count.end(), 0));
    // The runtime wants an idle queue the first time a kernel needs more scratch memory, but here the queue waits for the
    // first GPU, which starts later. So all kernels run once now, on empty letters with the number 0.
    for (int M = 1; M <= kMaxRows; ++M) enqueue_peer(M);
    ok(hipStreamSynchronize(p.stream), "second GPU");
    ok(hipSetDevice(opt_.device), "device");
    uses_.assign(std::size_t(c_.layers) * c_.experts, 0.0f);
}

// Lists up to `most` experts the second GPU should have next, with the slots they get there. It should have the ones behind
// those that fit in the first GPU, by the number of uses. A margin keeps experts from going back and forth.
void EngineImpl::plan_peer(int most) {
    auto& p = *peer_;
    p.planned.clear();
    std::vector<std::pair<float, int>> order; // [uses, index]
    for (std::size_t kind = 0; kind < slot_at_.size(); ++kind) {
        order.clear();
        // Without any uses the first GPU starts with the lowest experts of all layers.
        for (int l = 0; l < c_.layers; ++l)
            if (layers_[std::size_t(l)].kind == int(kind))
                for (int e = 0, i = l * c_.experts; e < c_.experts; ++e, ++i) order.emplace_back(-uses_[std::size_t(i)] + 1e-6f * float(e), i);
        const auto here = slot_at_[kind].size(), there = p.slot_at[kind].size();
        std::sort(order.begin(), order.end());
        const auto key = [&](std::size_t rank) { return Key{order[rank].second / c_.experts, order[rank].second % c_.experts}; };
        auto room = p.held->vacant(int(kind), int(there));
        for (const auto& f : p.flights) // Their experts are not there yet.
            for (const auto& m : f.moves)
                if (m.key && layers_[std::size_t(m.key.layer)].kind == int(kind)) std::erase(room, m.slot);
        const auto end = std::min(order.size(), here + there);
        const auto leave = [&](std::size_t rank) {
            if (p.held->slot(key(rank)) >= 0) room.push_back(p.held->slot(key(rank)));
        };
        for (std::size_t r = order.size(); r-- > std::min(order.size(), here + there + there / 4);) leave(r);
        for (std::size_t r = 0; r < std::min(order.size(), here * 3 / 4); ++r) leave(r);
        std::size_t used = 0;
        for (std::size_t r = std::min(here, end); r < end && int(p.planned.size()) < most && used < room.size(); ++r)
            if (p.held->slot(key(r)) == ExpertCache::kNone) p.planned.push_back({key(r), room[used++]});
    }
    std::reverse(p.planned.begin(), p.planned.end()); // Taken from the back.
}
// Starts to copy up to n of the planned experts. Those that leave are read from host memory again from the next step on. The
// caller sends the patches. No step may be running.
void EngineImpl::start_moves(int n) {
    auto& p = *peer_;
    ok(hipSetDevice(p.device), "second GPU");
    while (n > 0 && !p.planned.empty()) {
        Peer::Flight f;
        for (int i = 0; i < std::min(n, kFlight) && !p.planned.empty(); ++i) {
            const auto m = p.planned.back();
            p.planned.pop_back();
            const auto& y = layers_[std::size_t(m.key.layer)];
            if (const Key out = p.held->holder(y.kind, m.slot); out && p.held->slot(out) == m.slot) {
                p.held->clear(y.kind, m.slot);
                cache_->release(out);
                patch(out, home(out));
            }
            p.held->exclude(m.key); // On its way.
            ok(hipMemcpyAsync(reinterpret_cast<void*>(p.slot_at[std::size_t(y.kind)][std::size_t(m.slot)]), record_of(m.key), y.record, hipMemcpyHostToDevice, p.copies),
               "expert upload");
            f.moves.push_back(m);
        }
        if (p.events.empty()) ok(hipEventCreateWithFlags(&p.events.emplace_back(), hipEventDisableTiming), "event");
        f.there = p.events.back();
        p.events.pop_back();
        ok(hipEventRecord(f.there, p.copies), "expert upload");
        p.flights.push_back(std::move(f));
        n -= kFlight;
    }
    ok(hipSetDevice(opt_.device), "device");
}
// Sends the router to the experts that have arrived.
void EngineImpl::finish_moves() {
    auto& p = *peer_;
    std::vector<std::vector<int>> vacated(slot_at_.size());
    while (!p.flights.empty() && hipEventQuery(p.flights.front().there) == hipSuccess) {
        const auto& moves = p.flights.front().moves;
        // One that is being copied to the first GPU has to get there first.
        if (std::any_of(moves.begin(), moves.end(), [&](const Move& m) { return cache_->slot(m.key) == ExpertCache::kLoading; })) break;
        for (const auto& [k, slot] : moves) {
            const auto kind = std::size_t(layers_[std::size_t(k.layer)].kind);
            p.held->put(k, slot);
            if (const int s = cache_->slot(k); s >= 0) cache_->clear(int(kind), s), vacated[kind].push_back(s);
            cache_->exclude(k);
            patch(k, p.slot_at[kind][std::size_t(slot)] | kAway);
        }
        p.events.push_back(p.flights.front().there);
        p.flights.pop_front();
    }
    (void)hipGetLastError(); // "Not ready" is no error.
    for (std::size_t kind = 0; kind < vacated.size(); ++kind)
        if (!vacated[kind].empty()) {
            for (const auto& place : cache_->refill(int(kind), vacated[kind])) load_slot(place);
            ok(hipEventRecord(copied_, copies_), "expert upload");
        }
}
// At the start.
void EngineImpl::fill_peer() {
    auto& p = *peer_;
    patches_end_ = 0;
    plan_peer(c_.layers * c_.experts);
    start_moves(c_.layers * c_.experts);
    ok(hipStreamSynchronize(p.copies), "expert upload");
    finish_moves();
    send_patches();
    ok(hipStreamSynchronize(stream_), "expert table");
}
// Between two steps. At this pace the copies do not get in the way of the letters.
void EngineImpl::move_some() {
    if (!peer_) return;
    finish_moves();
    if (peer_->flights.empty()) start_moves(2);
}
// Around long inputs, when the second GPU has nothing else to do. The slots of the first one must not be lent.
void EngineImpl::move_many(int n) {
    if (!peer_) return;
    finish_moves();
    plan_peer(n);
    start_moves(n);
}
void EngineImpl::count_uses(Key k, float n) {
    if (peer_ && k.layer < c_.layers) uses_[std::size_t(k.layer) * c_.experts + std::size_t(k.expert)] += n * gain_;
}
// After each step, while the next one is prepared: forgets old uses and looks for better places now and then.
void EngineImpl::age_uses(int tokens) {
    if (!peer_) return;
    gain_ *= std::exp2(float(tokens) / 4096);
    if (gain_ > 1e6f) {
        for (float& u : uses_) u /= gain_;
        gain_ = 1;
    }
}

Letter EngineImpl::letter_to_peer(int layer, int M) const {
    return peer_ && layer < c_.layers ? peer_->at(peer_->mail.device<void>(), layer, M, c_) : Letter{};
}
void EngineImpl::start_peer(int M) {
    if (!peer_) return;
    auto& p = *peer_;
    ok(hipSetDevice(p.device), "second GPU");
    ++p.number;
    enqueue_peer(M);
    ok(hipSetDevice(opt_.device), "device");
}
void EngineImpl::enqueue_peer(int M) {
    auto& p = *peer_;
    auto* jobs = reinterpret_cast<Job*>(p.letter);
    const auto* x = reinterpret_cast<const Act*>(p.letter + Letter::jobs_bytes(M, c_.top));
    for (int l = 0; l < c_.layers; ++l) {
        const auto letter = p.at(p.mail_there, l, M, c_);
        launch_receive(p.stream, letter, p.letter, M, c_.top, c_.E);
        launch_away(p.stream, layers_[std::size_t(l)].experts, {nullptr, nullptr, jobs}, x, p.act, letter, p.parts, M, c_.E);
        if (!l) p.done.submit(p.stream);
    }
    p.done.submit(p.stream);
}
void EngineImpl::check_peer() {
    if (peer_ && *Peer::failed(peer_->mail.host<std::uint8_t>())) {
        broken_ = true;
        throw std::runtime_error("the two GPUs lost touch; load the model again");
    }
}
} // namespace qx
