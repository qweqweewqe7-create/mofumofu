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
} // namespace nc
