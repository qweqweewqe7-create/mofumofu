#include "cpu_experts.hpp"
#include "quant_types.hpp"

#include <algorithm>
#include <cmath>

namespace dsv41 {

bool CpuExperts::eval_prefill(uint32_t layer, std::span<const CpuExpertInput> inputs,
                              ExpertBatchStats& stats, std::string* err) {
    struct Route {
        size_t token;
        size_t output;
    };
    struct Group {
        std::vector<Route> routes;
        size_t offset = 0;
        const uint8_t* gate = nullptr;
        const uint8_t* up = nullptr;
        const uint8_t* down = nullptr;
    };
    std::vector<Group> groups(cfg_->n_routed_experts);
    std::vector<size_t> offsets(inputs.size());
    size_t routes = 0;
    for (size_t t = 0; t < inputs.size(); ++t) {
        offsets[t] = routes;
        for (int r = 0; r < inputs[t].count; ++r) {
            groups[inputs[t].ids[r]].routes.push_back({t, routes++});
        }
    }

    size_t unique = 0;
    for (const auto& group : groups) unique += !group.routes.empty();
    const auto& lm = layers_[layer];
    const size_t bytes = lm.gate.expert_bytes + lm.up.expert_bytes + lm.down.expert_bytes;
    stats = {unique, routes, unique * static_cast<uint64_t>(bytes)};
    if (!routes) return true;
    // Experts with more routes than one dot panel holds are split into consecutive route slices.
    std::vector<uint32_t> experts, expert_id;
    {
        std::vector<Group> slices;
        for (uint32_t e = 0; e < groups.size(); ++e) {
            auto& all = groups[e].routes;
            if (all.empty()) continue;
            if (all.size() <= kMaxPrefillChunk) {
                experts.push_back(static_cast<uint32_t>(slices.size()));
                expert_id.push_back(e);
                slices.push_back(std::move(groups[e]));
                continue;
            }
            for (size_t first = 0; first < all.size(); first += kMaxPrefillChunk) {
                Group slice;
                slice.routes.assign(all.begin() + first,
                                    all.begin() + std::min(all.size(), first + kMaxPrefillChunk));
                experts.push_back(static_cast<uint32_t>(slices.size()));
                expert_id.push_back(e);
                slices.push_back(std::move(slice));
            }
        }
        groups = std::move(slices);
    }

    const size_t D = cfg_->hidden_size, FF = cfg_->moe_intermediate_size;
    const size_t nx = D / 256, nh = FF / 256;
    const float limit = cfg_->swiglu_limit;
    // Pre-quantized inputs (CpuExpertInput::xq, Windows DSV41_WIN_PF_X_TRANSPORT) skip the quantization. Every
    // kernel table reads only the Q8_K rows.
    const CpuExpertKernels& kt = *k_;
    bool need_quant = false;
    for (const auto& in : inputs) {
        if (in.count) need_quant = need_quant || !in.xq;
    }
    prefill_y_.resize(routes * D);
    if (need_quant) {
        prefill_x_q8_.resize(inputs.size() * nx);
        pool_->parallel_for(inputs.size(), 8, [&](size_t begin, size_t end, int) {
            for (size_t t = begin; t < end; ++t) {
                if (inputs[t].count && !inputs[t].xq)
                    kt.quant_q8k(inputs[t].x, prefill_x_q8_.data() + t * nx, D);
            }
        });
    }
    // Q8_K row of token t.
    const auto x_q8 = [&](size_t t) -> const BlockQ8K* {
        return inputs[t].xq ? inputs[t].xq : prefill_x_q8_.data() + t * nx;
    };

    // Start the largest groups first and split them into row panels. The group scratch
    // is block-major so each activation block stays hot across the rows of a dot tile.
    std::stable_sort(experts.begin(), experts.end(), [&](uint32_t a, uint32_t b) {
        return groups[a].routes.size() > groups[b].routes.size();
    });
    size_t group_offset = 0;
    for (uint32_t id : experts) {
        groups[id].offset = group_offset;
        group_offset += groups[id].routes.size();
    }
    prefill_group_x_.resize(routes * nx);
    prefill_group_h_.resize(routes * nh);
    pool_->parallel_for(experts.size(), 1, [&](size_t first, size_t last, int) {
        for (size_t i = first; i < last; ++i) {
            const auto& group = groups[experts[i]];
            const size_t m = group.routes.size();
            if (m <= 4) continue;
            auto* x = prefill_group_x_.data() + group.offset * nx;
            for (size_t b = 0; b < nx; ++b) {
                for (size_t t = 0; t < m; ++t)
                    x[b * m + t] = x_q8(group.routes[t].token)[b];
            }
        }
    });

    constexpr int tile = 256;
    constexpr int h_stride = tile + 16;
    constexpr size_t down_tile = 96;
    static_assert(down_tile <= h_stride);
    const size_t max_m = groups[experts.front()].routes.size();
    const size_t worker_tile_floats = max_m * h_stride;
    const size_t tile_floats = pool_->num_threads() * worker_tile_floats;
    if (tile_floats > prefill_tile_floats_) {
        // Each phase writes its entire active tile before reading it.
        prefill_tiles_ = std::make_unique_for_overwrite<float[]>(tile_floats);
        prefill_tile_floats_ = tile_floats;
    }
    const size_t capacity = !opts_.mmap_experts && opts_.lazy_load
        ? std::max<size_t>(1, lru_cap_bytes_ / bytes) : experts.size();
    for (size_t begin = 0; begin < experts.size(); begin += capacity) {
        const size_t end = std::min(begin + capacity, experts.size());
        for (size_t i = begin; i < end; ++i) {
            auto& group = groups[experts[i]];
            if (!get_expert_bytes(layer, expert_id[experts[i]], group.gate, group.up, group.down, err)) return false;
        }

        auto dot = [&](const Group& group, const ExpertMatRef& mat, const uint8_t* w,
                       size_t row, int rows, bool down, float* out, int /*worker*/) {
            const int m = static_cast<int>(group.routes.size());
            const auto* weights = w + row * mat.row_bytes;
            const size_t blocks = mat.cols / 256;
            if (m <= 4) {
                const BlockQ8K* x[4];
                for (int t = 0; t < m; ++t) {
                    x[t] = down ? prefill_group_h_.data() + (group.offset + t) * nh
                                : x_q8(group.routes[t].token);
                }
                for (int r = 0; r < rows; ++r)
                    kt.dot_multi(mat.type, weights + r * mat.row_bytes, x, m, mat.cols, out + r * m);
                return;
            }
            const auto* packed = (down ? prefill_group_h_ : prefill_group_x_).data() + group.offset * blocks;
            kt.dot_prefill(mat.type, weights, mat.row_bytes, rows, packed, m, mat.cols, out);
        };

        const size_t gate_jobs = (FF + tile - 1) / tile;
        pool_->parallel_for((end - begin) * gate_jobs, 1, [&](size_t first, size_t last, int worker) {
            float* h = prefill_tiles_.get() + static_cast<size_t>(worker) * worker_tile_floats;
            float gate[kMaxPrefillChunk * kPrefillDotRows], up[kMaxPrefillChunk * kPrefillDotRows];
            for (size_t job = first; job < last; ++job) {
                const auto& group = groups[experts[begin + job / gate_jobs]];
                const int m = static_cast<int>(group.routes.size());
                const size_t f = (job % gate_jobs) * tile;
                const int span = static_cast<int>(std::min<size_t>(tile, FF - f));
                for (int j = 0; j < span; j += kPrefillDotRows) {
                    const int rows = std::min(kPrefillDotRows, span - j);
                    dot(group, lm.gate, group.gate, f + j, rows, false, gate, worker);
                    dot(group, lm.up, group.up, f + j, rows, false, up, worker);
                    for (int r = 0; r < rows; ++r) {
                        for (int t = 0; t < m; ++t) {
                            const float g = std::min(gate[r * m + t], limit);
                            const float u = std::clamp(up[r * m + t], -limit, limit);
                            const float sig = 1.0f / (1.0f + std::exp(-g));
                            h[t * h_stride + j + r] = (g * sig) * u;
                        }
                    }
                }
                auto* dst = prefill_group_h_.data() + group.offset * nh;
                for (int t = 0; t < m; ++t) {
                    const size_t block = m <= 4 ? t * nh + f / 256 : (f / 256) * m + t;
                    kt.quant_q8k(h + t * h_stride, dst + block, span);
                }
            }
        });

        const size_t down_jobs = (D + down_tile - 1) / down_tile;
        pool_->parallel_for((end - begin) * down_jobs, 1, [&](size_t first, size_t last, int worker) {
            float* y = prefill_tiles_.get() + static_cast<size_t>(worker) * worker_tile_floats;
            for (size_t job = first; job < last; ++job) {
                const auto& group = groups[experts[begin + job / down_jobs]];
                const int m = static_cast<int>(group.routes.size());
                const size_t start = (job % down_jobs) * down_tile;
                const size_t stop = std::min(start + down_tile, D);
                for (size_t d = start; d < stop; d += kPrefillDotRows) {
                    const int rows = static_cast<int>(std::min<size_t>(stop - d, kPrefillDotRows));
                    dot(group, lm.down, group.down, d, rows, true, y + (d - start) * m, worker);
                }
                for (int t = 0; t < m; ++t) {
                    auto* dst = prefill_y_.data() + group.routes[t].output * D + start;
                    for (size_t r = 0; r < stop - start; ++r) dst[r] = y[r * m + t];
                }
            }
        });
    }

    pool_->parallel_for(inputs.size(), 4, [&](size_t begin, size_t end, int) {
        for (size_t t = begin; t < end; ++t) {
            const auto& in = inputs[t];
            std::fill_n(in.out, D, 0.0f);
            for (int r = 0; r < in.count; ++r) {
                const float* y = prefill_y_.data() + (offsets[t] + r) * D;
                for (size_t d = 0; d < D; ++d) in.out[d] += in.weights[r] * y[d];
            }
        }
    });
    return true;
}

} // namespace dsv41
