#pragma once

#include <rdna4/engine.hpp>
#include <rdna4/runtime/contracts.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <istream>
#include <stdexcept>

namespace rdna4::runtime {

// Stable counting scatter. Bucket order is first occurrence (preserves decode order).
// offsets indexes active_experts, route_indices maps back to the original [M,K].
struct ExpertBatchGrouper {
    std::vector<int> active_experts, offsets, token_indices, route_indices;
    std::vector<float> weights;

    ExpertBatchGrouper(int experts, int max_routes) : counts_(experts), cursor_(experts) {
        active_experts.reserve(experts);
        offsets.reserve(experts + 1);
        token_indices.reserve(max_routes);
        route_indices.reserve(max_routes);
        weights.reserve(max_routes);
    }

    void group(std::span<const int> ids, std::span<const float> w, int k) {
        if (k <= 0 || ids.size() != w.size() || ids.size() % k || ids.size() > weights.capacity())
            throw std::invalid_argument("invalid expert batch");
        active_experts.clear();
        offsets.clear();
        std::fill(counts_.begin(), counts_.end(), 0);
        for (int e : ids) {
            if (size_t(e) >= counts_.size()) throw std::out_of_range("expert id");
            if (!counts_[e]++) active_experts.push_back(e);
        }
        offsets.push_back(0);
        for (int e : active_experts) {
            cursor_[e] = offsets.back();
            offsets.push_back(cursor_[e] + counts_[e]);
        }
        token_indices.resize(ids.size());
        route_indices.resize(ids.size());
        weights.resize(ids.size());
        for (int i = 0; i < int(ids.size()); ++i) {
            int j = cursor_[ids[i]]++;
            token_indices[j] = i / k;
            route_indices[j] = i;
            weights[j] = w[i];
        }
    }
private:
    std::vector<int> counts_, cursor_;
};

struct ExpertSwap { int incoming, outgoing; double gain; };

class FrequencyResidencyTracker {
    int layers_, experts_;
    double decay_;
    std::vector<double> hits_;
    std::vector<int> ranking_;
public:
    FrequencyResidencyTracker(int layers, int experts, double decay = 0.995)
        : layers_(layers), experts_(experts), decay_(decay), hits_(size_t(layers)*experts) {
        if (!(decay > 0 && decay <= 1) || layers <= 0 || experts <= 0)
            throw std::invalid_argument("invalid tracker shape or decay");
        // Cycle layers evenly. Rotate the starting expert per layer.
        for (int r = 0; r < experts; ++r)
            for (int l = 0; l < layers; ++l)
                ranking_.push_back(l * experts + (r + 37 * l) % experts);
    }
    std::span<const int> ranking() const { return ranking_; }
    double score(int id) const { return hits_.at(id); }

    // STRP v1 (little-endian), or whitespace-separated layer/expert pairs, hottest first.
    // Partial lists keep the balanced tail. Commit only after complete validation.
    bool load(std::istream& in) {
        std::vector<int> order;
        std::vector<bool> seen(hits_.size());
        auto append = [&](unsigned l, unsigned e) {
            if (l >= unsigned(layers_) || e >= unsigned(experts_)) return false;
            int id = int(l)*experts_ + int(e);
            if (seen[id]) return false;
            seen[id] = true;
            order.push_back(id);
            return true;
        };
        if (in.peek() == 'S') {
            char magic[4];
            uint32_t h[5];
            if (!in.read(magic, 4) || std::string_view(magic, 4) != "STRP" ||
                !in.read(reinterpret_cast<char*>(h), sizeof h) || h[0] != 1 ||
                h[1] != unsigned(layers_) || h[2] != unsigned(experts_) ||
                h[4] > h[3] || h[3] > hits_.size()) return false;
            for (unsigned i = 0; i < h[4]; ++i) {
                uint16_t p[2];
                if (!in.read(reinterpret_cast<char*>(p), sizeof p) || !append(p[0], p[1])) return false;
            }
            if (in.peek() != EOF) return false;
        } else {
            unsigned l, e;
            while (in >> std::ws && !in.eof())
                if (!(in >> l >> e) || !append(l, e)) return false;
        }
        if (order.empty()) return false;
        for (int id : ranking_) if (!seen[id]) order.push_back(id);
        ranking_.swap(order);
        return true;
    }

    // Exactly one call per layer/chunk. Apply the same decay as M single-token calls.
    void observe(int layer, std::span<const int> ids, int k) {
        if (unsigned(layer) >= unsigned(layers_) || k <= 0 || ids.size() % k)
            throw std::invalid_argument("invalid route shape");
        double* row = hits_.data() + layer * experts_;
        double factor = std::pow(decay_, double(ids.size()/k));
        for (int i = 0; i < experts_; ++i) row[i] *= factor;
        double weight = 1;
        for (size_t i = ids.size(); i; i -= k, weight *= decay_)
            for (size_t j = i-k; j < i; ++j) {
                if (unsigned(ids[j]) >= unsigned(experts_)) throw std::out_of_range("expert id");
                row[ids[j]] += weight;
            }
    }

    // Highest marginal gains across eligible slots. tier(id): -1 cold, 0 resident,
    // other values excluded (e.g. unavailable layers or in-flight transfers).
    template<class TierOf>
    size_t swaps(Placement policy, TierOf tier, std::span<ExpertSwap> out, double margin = 0) const {
        if (policy == Placement::Frozen) return 0;
        size_t n = 0;
        for (; n < out.size(); ++n) {
            int hot = -1, victim = -1;
            for (int i = 0; i < int(hits_.size()); ++i) {
                bool used = false;
                for (auto s : out.first(n)) used |= s.incoming == i || s.outgoing == i;
                if (used) continue;
                int t = tier(i);
                if (t == -1 && (hot < 0 || hits_[i] > hits_[hot])) hot = i;
                if (t == 0 && (victim < 0 || hits_[i] < hits_[victim])) victim = i;
            }
            if (hot < 0 || victim < 0 || hits_[hot] - hits_[victim] <= margin) break;
            out[n] = {hot, victim, hits_[hot] - hits_[victim]};
        }
        return n;
    }
};

// All costs in microseconds. Peer copies and compute are serialized on its stream.
// Only admit a strict predicted critical-path improvement, including the join.
struct HeterogeneousLayerCost {
    double cpu_route_us = 55, peer_route_us = 16, local_route_us = 10;
    double h2d_us = 8, d2h_us = 8, signal_us = 32, bytes_per_us = 12000;

    bool admit(int local, int cold, int peer, size_t input_bytes, size_t output_bytes,
               double observed_roundtrip_us = 0) const {
        if (peer <= 0 || !(bytes_per_us > 0)) return false;
        LayerCostModel folded{}, split{};
        folded.gpu0_us = split.gpu0_us = local * local_route_us;
        folded.cpu_us = (cold + peer) * cpu_route_us;
        split.cpu_us = cold * cpu_route_us;
        split.dma_us = h2d_us + d2h_us + (double(input_bytes) + output_bytes) / bytes_per_us;
        split.gpu1_us = std::max(split.dma_us + peer * peer_route_us,
                                 observed_roundtrip_us - signal_us);
        split.join_us = signal_us;
        return split.critical_path_us() < folded.critical_path_us();
    }
};

} // namespace rdna4::runtime
