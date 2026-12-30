#pragma once
// Which experts a conversation uses, and which ones should trade places between RAM and the GPUs' slots.
#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace nc {

// Uses of each expert, halved every 32 tokens.
class ExpertUse {
public:
    static constexpr float kDecay = 0.97857f;  // 0.5^(1/32)
    ExpertUse(int layers, int experts) : experts_(experts), score_(std::size_t(layers) * experts) {}

    // One call per layer and batch. ids: k experts for each token.
    void observe(int layer, std::span<const int> ids, int k) {
        float* row = score_.data() + std::size_t(layer) * experts_;
        // Tokens further back than this no longer matter.
        const std::size_t tokens = ids.size() / k, first = tokens > 256 ? tokens - 256 : 0;
        for (std::size_t t = first; t < tokens; ++t) {
            for (int e = 0; e < experts_; ++e) row[e] *= kDecay;
            for (int i = 0; i < k; ++i) row[ids[t * k + i]] += 1.0f;
        }
    }
    std::span<const float> scores() const { return score_; }

private:
    int experts_;
    std::vector<float> score_;
};

struct ExpertMove {
    int in, out, gpu;
};

// The best candidates of pick_moves(), best first: cold by falling score (key -score), warm[g] by rising score.
struct MoveLists {
    std::vector<std::pair<float, int>> cold, warm[2];
    bool cold_all = true, warm_all[2] = {true, true}; // Whether a list holds every expert that qualified, not just the best.

    template <class Where>
    void fill(std::span<const float> score, Where&& where, float min_score, int cold_n, std::array<int, 2> warm_n) {
        cold.clear(), warm[0].clear(), warm[1].clear();
        for (int id = 0; id < int(score.size()); ++id) {
            const int g = where(id);
            if (g == -1 && score[id] > min_score) cold.push_back({-score[id], id});
            else if (g >= 0 && warm_n[g] > 0) warm[g].push_back({score[id], id});
        }
        cold_all = best(cold, cold_n);
        warm_all[0] = best(warm[0], warm_n[0]);
        warm_all[1] = best(warm[1], warm_n[1]);
    }
    // Keeps the n best, sorted. True if none was dropped.
    static bool best(std::vector<std::pair<float, int>>& v, int n) {
        const auto keep = std::min(std::size_t(std::max(n, 0)), v.size());
        std::partial_sort(v.begin(), v.begin() + std::ptrdiff_t(keep), v.end());
        const bool all = keep == v.size();
        v.resize(keep);
        return all;
    }
};

// Pairs the best cold experts with the weakest warm ones of a GPU while one leads by more than that GPU's margin.
inline void pair_moves(const MoveLists& l, std::array<int, 2> room, std::array<float, 2> margin, std::vector<ExpertMove>& out) {
    out.clear();
    const std::size_t n = std::min(l.cold.size(), std::size_t(std::max(room[0], 0) + std::max(room[1], 0)));
    std::size_t warm[2], next[2]{};
    for (int g = 0; g < 2; ++g) warm[g] = room[g] > 0 ? std::min(l.warm[g].size(), std::size_t(room[g])) : 0;
    for (std::size_t c = 0; c < n; ++c) {
        const auto [value, id] = l.cold[c];
        int g = -1;
        for (int i = 0; i < 2; ++i)
            if (next[i] < warm[i] && (g < 0 || l.warm[i][next[i]].first + margin[i] < l.warm[g][next[g]].first + margin[g])) g = i;
        if (g < 0 || -value <= l.warm[g][next[g]].first + margin[g]) break;
        out.push_back({id, l.warm[g][next[g]++].second, g});
    }
}

constexpr float kMoveMargin = 0.5f; // Half a use, or both would take turns.

// Moves a step may start, by GPU, out of `room` free staging places. GPU 1 keeps its own first (it often sits on a narrow link),
// GPU 0 takes what its budget allows of the rest.
constexpr std::array<int, 2> move_room(int room, bool gpu0, bool gpu1, int budget0, int moves1) noexcept {
    const int second = gpu1 ? std::min(moves1, std::max(room, 0)) : 0;
    return {gpu0 ? std::max(0, std::min(budget0, room - second)) : 0, second};
}

// The most used absent experts against the least used resident ones. where(id): GPU of an expert, -1 absent, below that not to
// be touched. Each GPU takes at most room[gpu] of them, best first, and only an expert that leads by more than margin[gpu].
template <class Where>
void pick_moves(std::span<const float> score, Where&& where, std::array<int, 2> room, std::array<float, 2> margin,
                std::vector<ExpertMove>& out) {
    out.clear();
    if (room[0] + room[1] <= 0) return;
    thread_local MoveLists l;
    const float min_score = room[0] > 0 && room[1] > 0 ? std::min(margin[0], margin[1]) : room[0] > 0 ? margin[0] : margin[1];
    l.fill(score, where, min_score, room[0] + room[1], room);
    pair_moves(l, room, margin, out);
}
template <class Where>
void pick_moves(std::span<const float> score, Where&& where, std::array<int, 2> room, std::vector<ExpertMove>& out) {
    pick_moves(score, where, room, {kMoveMargin, kMoveMargin}, out);
}

// pick_moves() in two parts, so that the scan over all experts runs while the GPU computes the LM head. scan() only reads, and
// its lists are longer than any room can be. pick() runs once the state of `touched` experts has changed (copies that landed,
// promotions, refills of GPU 1) and of no others; it finds the same moves as pick_moves() on the new state, or returns false
// when its lists cannot tell.
class MoveScan {
public:
    void reserve(std::size_t experts) {
        for (auto* v : {&lists_.cold, &lists_.warm[0], &lists_.warm[1], &final_.cold, &final_.warm[0], &final_.warm[1]})
            v->reserve(experts);
        seen_.reserve(64);
    }
    template <class Where>
    void scan(std::span<const float> score, Where&& where, std::array<int, 2> cap, std::array<float, 2> margin, int slack) {
        ready_ = false;
        cap_ = cap, margin_ = margin;
        min_score_ = cap[0] > 0 && cap[1] > 0 ? std::min(margin[0], margin[1]) : cap[0] > 0 ? margin[0] : margin[1];
        if (cap[0] + cap[1] <= 0) return;
        lists_.fill(score, where, min_score_, cap[0] + cap[1] + slack,
                    {cap[0] > 0 ? cap[0] + slack : 0, cap[1] > 0 ? cap[1] + slack : 0});
        ready_ = true;
    }
    // Of the n best absent experts against the n weakest of GPU 0 in pairs, how many lead by more than `lead`.
    int leading(int n, float lead) const {
        const auto& cold = lists_.cold;
        const auto& warm = lists_.warm[0];
        int strong = 0;
        while (strong < n && std::size_t(strong) < cold.size() && std::size_t(strong) < warm.size() &&
               -cold[std::size_t(strong)].first > warm[std::size_t(strong)].first + lead)
            ++strong;
        return strong;
    }
    template <class Where>
    bool pick(std::span<const float> score, Where&& where, std::span<const int> touched, std::array<int, 2> room,
              std::vector<ExpertMove>& out) {
        if (!ready_) return false;
        ready_ = false;
        out.clear();
        if (room[0] + room[1] <= 0) return true;
        if (room[0] > cap_[0] || room[1] > cap_[1] || (room[0] > 0 && cap_[0] <= 0) || (room[1] > 0 && cap_[1] <= 0)) return false;
        seen_.assign(touched.begin(), touched.end());
        std::sort(seen_.begin(), seen_.end());
        seen_.erase(std::unique(seen_.begin(), seen_.end()), seen_.end());
        const auto is_touched = [&](int id) { return std::binary_search(seen_.begin(), seen_.end(), id); };
        // The untouched part of a list is still the best of the untouched experts; touched ones join as they are now.
        const auto keep = [&](const std::vector<std::pair<float, int>>& from, std::vector<std::pair<float, int>>& to, bool all,
                              int need) {
            to.clear();
            for (const auto& e : from)
                if (!is_touched(e.second)) to.push_back(e);
            return all || int(to.size()) >= need;
        };
        if (!keep(lists_.cold, final_.cold, lists_.cold_all, room[0] + room[1])) return false;
        for (int g = 0; g < 2; ++g) {
            if (room[g] <= 0) final_.warm[g].clear();
            else if (!keep(lists_.warm[g], final_.warm[g], lists_.warm_all[g], room[g])) return false;
        }
        for (const int id : seen_) {
            const int g = where(id);
            if (g == -1 && score[id] > min_score_) final_.cold.push_back({-score[id], id});
            else if (g >= 0 && room[g] > 0) final_.warm[g].push_back({score[id], id});
        }
        MoveLists::best(final_.cold, room[0] + room[1]);
        MoveLists::best(final_.warm[0], room[0]);
        MoveLists::best(final_.warm[1], room[1]);
        pair_moves(final_, room, margin_, out);
        return true;
    }
    bool ready() const { return ready_; }
    void drop() { ready_ = false; }

private:
    MoveLists lists_, final_;
    std::vector<int> seen_;
    std::array<int, 2> cap_{};
    std::array<float, 2> margin_{};
    float min_score_ = kMoveMargin;
    bool ready_ = false;
};

// How many experts GPU 0 may take in a step, and by how many uses one must lead the resident expert it replaces. A move costs
// about as much step time (~60 us of packing and DMA) as the CPU miss it saves (~57 us), so moves pay while the share of routes
// that run on a GPU falls, after a new prompt or a change of topic, and hardly at all while it holds.
//
// h: the share of a decode step's routes that a GPU ran, CPU fallback included; prefill is not counted. fast and slow average
// it over about 8 and 32 steps, drop = slow - fast. A drop raises the budget at once; a calm h lowers it one level at a time.
// h of one step varies by about 0.07 even on one topic, hence the long averages and thresholds. A topic can also settle at a
// low h without a drop: so a level whose every move found an expert that leads by more than kDemandLead uses, two steps in a
// row, goes up one level (not to Recovery), and such a step does not count as calm.
// Tuned by replaying decode route traces (KO, EN, C++, JSON) through this policy: on one topic about 4 moves a step instead of
// 16, at the same h, and after a change of topic as few CPU misses in the first 32 tokens as with 16.
class MoveBudget {
public:
    struct Level {
        int moves;
        float margin;
    };
    enum State { Recovery, Adapt, Stable, Quiet };
    static constexpr Level kLevels[4] = {{16, 0.5f}, {8, 1.0f}, {4, 1.5f}, {2, 2.0f}};
    static constexpr float kFast = 1.0f / 8, kSlow = 1.0f / 32;
    static constexpr float kRise = 0.05f;  // A drop of this much wants Adapt at least,
    static constexpr float kFall = 0.09f;  // this much Recovery,
    static constexpr float kSpike = 0.3f;  // and so does one step this far below slow.
    static constexpr int kCalm[3] = {24, 16, 32}; // Calm steps before leaving Recovery, Adapt, Stable.
    static constexpr float kDemandLead = 4.0f;
    static constexpr int kDemandSteps = 2;

    // A new prompt brings experts of its own: after a reset, and after a long prefill.
    void recover() {
        state_ = Recovery, in_state_ = calm_ = demand_steps_ = 0, saturated_ = false;
        routes_ = on_gpu_ = 0;
        fast_ = slow_ = -1.0f;
    }
    // Of a decode forward: its routes, and how many of them ran on a GPU.
    void count(int routes, int on_gpu) { routes_ += routes, on_gpu_ += on_gpu; }
    // Once a step, before the moves are picked. Without decode routes since the last call the level stays.
    Level next() {
        if (routes_ > 0) update(float(on_gpu_) / float(routes_));
        routes_ = on_gpu_ = 0;
        return kLevels[state_];
    }
    // After next(): of the level's moves, how many found an expert that leads by more than kDemandLead uses.
    void demand(int strong) { saturated_ = strong >= kLevels[state_].moves; }
    State state() const { return state_; }

private:
    void update(float h) {
        if (fast_ < 0) fast_ = slow_ = h;
        fast_ += kFast * (h - fast_);
        slow_ += kSlow * (h - slow_);
        const float drop = slow_ - fast_;
        const bool spike = slow_ - h >= kSpike;
        ++in_state_;
        State want = drop >= kFall || spike ? Recovery : drop >= kRise ? std::min(state_, Adapt) : state_;
        demand_steps_ = saturated_ ? demand_steps_ + 1 : 0;
        if (demand_steps_ >= kDemandSteps && state_ > Adapt) want = std::min(want, State(state_ - 1));
        if (want < state_) {
            state_ = want, in_state_ = calm_ = demand_steps_ = 0;
        } else if (spike || drop >= kRise || saturated_) {
            calm_ = 0;
        } else {
            ++calm_;
            if (state_ < Quiet && calm_ >= kCalm[state_] && in_state_ >= kCalm[state_])
                state_ = State(state_ + 1), in_state_ = calm_ = 0;
        }
    }
    State state_ = Recovery;
    int in_state_ = 0, calm_ = 0, demand_steps_ = 0;
    bool saturated_ = false;
    long long routes_ = 0, on_gpu_ = 0;
    float fast_ = -1, slow_ = -1;
};

// The most used experts of GPU 1 against the least used ones of GPU 0, at most n. They run on GPU 1 until their copy has landed.
template <class Where>
void pick_promotions(std::span<const float> score, Where&& where, int n, std::vector<ExpertMove>& out) {
    out.clear();
    if (n <= 0) return;
    thread_local std::vector<std::pair<float, int>> hot, weak;
    hot.clear(), weak.clear();
    for (int id = 0; id < int(score.size()); ++id) {
        const int g = where(id);
        if (g == 1 && score[id] > 1.0f) hot.push_back({-score[id], id});
        else if (g == 0) weak.push_back({score[id], id});
    }
    const auto count = std::min({std::size_t(n), hot.size(), weak.size()});
    std::partial_sort(hot.begin(), hot.begin() + std::ptrdiff_t(count), hot.end());
    std::partial_sort(weak.begin(), weak.begin() + std::ptrdiff_t(count), weak.end());
    for (std::size_t i = 0; i < count && -hot[i].first > weak[i].first + 0.5f; ++i) out.push_back({hot[i].second, weak[i].second, 0});
}

// -1 if every expert is on a GPU or on its way.
template <class Where>
int most_used_absent(std::span<const float> score, Where&& where) {
    int best = -1;
    for (int id = 0; id < int(score.size()); ++id)
        if (where(id) == -1 && (best < 0 || score[id] > score[best])) best = id;
    return best;
}
} // namespace nc
