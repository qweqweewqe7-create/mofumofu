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

// The most used absent experts against the least used resident ones. where(id): GPU of an expert, -1 absent, below that not to
// be touched. Each GPU takes at most room[gpu] of them, best first.
template <class Where>
void pick_moves(std::span<const float> score, Where&& where, std::array<int, 2> room, std::vector<ExpertMove>& out) {
    constexpr float kMargin = 0.5f; // Half a use, or both would take turns.
    out.clear();
    if (room[0] + room[1] <= 0) return;
    thread_local std::vector<std::pair<float, int>> cold, warm[2];
    cold.clear(), warm[0].clear(), warm[1].clear();
    for (int id = 0; id < int(score.size()); ++id) {
        const int g = where(id);
        if (g == -1 && score[id] > kMargin) cold.push_back({-score[id], id});
        else if (g >= 0 && room[g] > 0) warm[g].push_back({score[id], id});
    }
    const auto best = [](auto& v, int n) {
        const auto keep = std::min(std::size_t(n), v.size());
        std::partial_sort(v.begin(), v.begin() + std::ptrdiff_t(keep), v.end());
        v.resize(keep);
    };
    best(cold, room[0] + room[1]);
    best(warm[0], room[0]);
    best(warm[1], room[1]);
    std::size_t next[2]{};
    for (const auto& [value, id] : cold) {
        int g = -1;
        for (int i = 0; i < 2; ++i)
            if (next[i] < warm[i].size() && (g < 0 || warm[i][next[i]].first < warm[g][next[g]].first)) g = i;
        if (g < 0 || -value <= warm[g][next[g]].first + kMargin) break;
        out.push_back({id, warm[g][next[g]++].second, g});
    }
}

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
