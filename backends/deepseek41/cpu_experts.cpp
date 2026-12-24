#include "cpu_experts.hpp"
#include "platform.hpp"
#include "quant_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace dsv41 {

CpuExperts::~CpuExperts() {
    for (uint8_t* p : layer_ram_) aligned_free_bytes(p);
    layer_ram_.clear();
    for (auto& [k, v] : lru_map_) aligned_free_bytes(v.first.buf);
    lru_map_.clear();
    lru_order_.clear();
}

bool CpuExperts::init(GgufModel& model, const DeepSeekV41Config& cfg,
                      const CpuExpertsOptions& opts, std::string* err) {
    model_ = &model;
    cfg_ = &cfg;
    opts_ = opts;
    // Decode pool: on Windows spin 550 us (> ~460 us inter-layer wait_flag gap) so workers do not
    // sleep/wake 40x per token (measured -1.5 ms/tok), and hard-pin workers on multi-CCD CPUs to
    // force-unpark parked CCDs under Balanced + 3D V-Cache core parking.
    pool_ = std::make_unique<CpuPool>(opts.num_threads, /*default_win_spin_us=*/550, /*default_win_pin=*/true);
    lru_cap_bytes_ = opts.lazy_cache_mb * 1024ull * 1024ull;

    layers_.resize(cfg.num_hidden_layers);
    const size_t D = cfg.hidden_size;
    const size_t FF = cfg.moe_intermediate_size;

    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto fill = [&](const std::string& name, size_t rows, size_t cols, ExpertMatRef& ref) -> bool {
            const auto* t = model.find_tensor(name);
            if (!t) {
                if (err) *err = "missing expert tensor: " + name;
                return false;
            }
            ref.tensor = t;
            ref.type = t->type;
            ref.rows = rows;
            ref.cols = cols;
            ref.row_bytes = (cols / ggml_type_block_elems(t->type)) * ggml_type_block_bytes(t->type);
            ref.expert_bytes = ref.row_bytes * rows;
            if (opts_.mmap_experts) {
                ref.mapped_base = model.map_tensor_readonly(*t, err);
                if (!ref.mapped_base) return false;
            }
            return true;
        };
        if (!fill(p + "ffn_gate_exps.weight", FF, D, layers_[l].gate) ||
            !fill(p + "ffn_up_exps.weight",   FF, D, layers_[l].up) ||
            !fill(p + "ffn_down_exps.weight", D, FF, layers_[l].down)) {
            return false;
        }
    }

    scratch_h_.resize(static_cast<size_t>(cfg.num_experts_per_tok) * FF);
    scratch_y_.resize(static_cast<size_t>(cfg.num_experts_per_tok) * D);
    scratch_x_q8_.resize(D / 256);
    scratch_h_q8_.resize(static_cast<size_t>(cfg.num_experts_per_tok) * (FF / 256));
    // One table for the life of the engine: the hot loops below call through it (one indirect call per
    // 32/64-row tile), with no ISA branch of their own.
    std::string isa_note;
    k_ = &select_cpu_expert_kernels(opts.isa, &isa_note);
    std::fprintf(stderr, "[CpuExperts] threads=%d backend=%s (requested %s%s%s) mode=%s\n",
                 opts_.num_threads, k_->name, cpu_expert_isa_name(opts.isa), isa_note.empty() ? "" : "; ",
                 isa_note.c_str(),
                 opts_.mmap_experts ? "mmap-zero-copy" : (opts_.lazy_load ? "lazy-LRU" : "preloaded-RAM"));
    std::vector<int> unsupported;
    for (const auto& lm : layers_) {
        for (const ExpertMatRef* m : {&lm.gate, &lm.up, &lm.down}) {
            const int t = static_cast<int>(m->type);
            if (!k_->supports(m->type) && std::find(unsupported.begin(), unsupported.end(), t) == unsupported.end()) {
                unsupported.push_back(t);
                std::fprintf(stderr, "[CpuExperts] warning: expert type %d has no %s kernel (scalar reference path)\n",
                             t, k_->name);
            }
        }
    }

    if (!opts_.mmap_experts && !opts_.lazy_load) {
        double t0 = now_sec();
        layer_ram_.resize(cfg.num_hidden_layers, nullptr);
        preloaded_bytes_ = 0;
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lm = layers_[l];
            const size_t per_exp = lm.gate.expert_bytes + lm.up.expert_bytes + lm.down.expert_bytes;
            const size_t layer_sz = per_exp * cfg.n_routed_experts;
            auto* mem = static_cast<uint8_t*>(aligned_alloc_bytes(64, layer_sz, /*hugepage=*/true));
            if (!mem) {
                if (err) *err = "OOM allocating RAM for layer " + std::to_string(l) + " experts";
                return false;
            }
            layer_ram_[l] = mem;
            preloaded_bytes_ += layer_sz;

            // Read 3 stacked tensors sequentially into interleaved per-expert slices [gate|up|down]
            // (so each expert sits contiguously in RAM for better TLB/prefetch locality).
            std::vector<uint8_t> tmp_g(lm.gate.tensor->nbytes);
            std::vector<uint8_t> tmp_u(lm.up.tensor->nbytes);
            std::vector<uint8_t> tmp_d(lm.down.tensor->nbytes);
            if (!model.read_tensor(*lm.gate.tensor, tmp_g.data(), err) ||
                !model.read_tensor(*lm.up.tensor,   tmp_u.data(), err) ||
                !model.read_tensor(*lm.down.tensor, tmp_d.data(), err)) {
                return false;
            }
            for (uint32_t e = 0; e < cfg.n_routed_experts; ++e) {
                uint8_t* dst = mem + static_cast<size_t>(e) * per_exp;
                std::memcpy(dst, tmp_g.data() + static_cast<size_t>(e) * lm.gate.expert_bytes, lm.gate.expert_bytes);
                dst += lm.gate.expert_bytes;
                std::memcpy(dst, tmp_u.data() + static_cast<size_t>(e) * lm.up.expert_bytes, lm.up.expert_bytes);
                dst += lm.up.expert_bytes;
                std::memcpy(dst, tmp_d.data() + static_cast<size_t>(e) * lm.down.expert_bytes, lm.down.expert_bytes);
            }
        }
        double dt = now_sec() - t0;
        std::fprintf(stderr, "[CpuExperts] preloaded %.2f GiB across %u layers in %.2f s (%.2f GiB/s)\n",
                     static_cast<double>(preloaded_bytes_) / (1024.0 * 1024.0 * 1024.0),
                     cfg.num_hidden_layers, dt,
                     (static_cast<double>(preloaded_bytes_) / (1024.0 * 1024.0 * 1024.0)) / std::max(dt, 1e-6));
    }

    return true;
}

const uint8_t* CpuExperts::get_expert_bytes(uint32_t layer, uint32_t exp_id,
                                            const uint8_t*& gate_p, const uint8_t*& up_p,
                                            const uint8_t*& down_p, std::string* err) {
    const auto& lm = layers_[layer];
    const size_t g_sz = lm.gate.expert_bytes;
    const size_t u_sz = lm.up.expert_bytes;
    const size_t d_sz = lm.down.expert_bytes;
    const size_t tot = g_sz + u_sz + d_sz;

    if (pinned_exp_ptrs_ && layer < pinned_layers_ && exp_id < pinned_experts_) {
        const uint8_t* base = pinned_exp_ptrs_[static_cast<size_t>(layer) * pinned_experts_ + exp_id];
        if (base) {
            gate_p = base;
            up_p   = base + g_sz;
            down_p = base + g_sz + u_sz;
            return base;
        }
    }

    if (opts_.mmap_experts) {
        gate_p = lm.gate.mapped_base + static_cast<size_t>(exp_id) * g_sz;
        up_p   = lm.up.mapped_base   + static_cast<size_t>(exp_id) * u_sz;
        down_p = lm.down.mapped_base + static_cast<size_t>(exp_id) * d_sz;
        return gate_p;
    }

    if (!opts_.lazy_load) {
        const uint8_t* base = layer_ram_[layer] + static_cast<size_t>(exp_id) * tot;
        gate_p = base;
        up_p   = base + g_sz;
        down_p = base + g_sz + u_sz;
        return base;
    }

    const uint32_t key = (layer << 16) | exp_id;
    auto it = lru_map_.find(key);
    if (it != lru_map_.end()) {
        ++cache_hits_;
        lru_order_.splice(lru_order_.begin(), lru_order_, it->second.second);
        const uint8_t* base = it->second.first.buf;
        gate_p = base;
        up_p   = base + g_sz;
        down_p = base + g_sz + u_sz;
        return base;
    }

    ++cache_misses_;
    while (lru_bytes_ + tot > lru_cap_bytes_ && !lru_order_.empty()) {
        uint32_t victim = lru_order_.back();
        lru_order_.pop_back();
        auto vit = lru_map_.find(victim);
        if (vit != lru_map_.end()) {
            lru_bytes_ -= vit->second.first.bytes;
            aligned_free_bytes(vit->second.first.buf);
            lru_map_.erase(vit);
        }
    }

    auto* buf = static_cast<uint8_t*>(aligned_alloc_bytes(64, tot, false));
    if (!buf) {
        if (err) *err = "OOM allocating lazy expert buffer";
        return nullptr;
    }
    if (!model_->read_tensor_slice(*lm.gate.tensor, static_cast<uint64_t>(exp_id) * g_sz, buf, g_sz, err) ||
        !model_->read_tensor_slice(*lm.up.tensor,   static_cast<uint64_t>(exp_id) * u_sz, buf + g_sz, u_sz, err) ||
        !model_->read_tensor_slice(*lm.down.tensor, static_cast<uint64_t>(exp_id) * d_sz, buf + g_sz + u_sz, d_sz, err)) {
        aligned_free_bytes(buf);
        return nullptr;
    }

    lru_order_.push_front(key);
    lru_map_[key] = {{buf, tot}, lru_order_.begin()};
    lru_bytes_ += tot;

    gate_p = buf;
    up_p   = buf + g_sz;
    down_p = buf + g_sz + u_sz;
    return buf;
}

bool CpuExperts::expert_slices(uint32_t layer, uint32_t exp_id, const GgufTensorInfo* t[3],
                               uint64_t off[3], size_t n[3]) const {
    if (!opts_.mmap_experts || layer >= layers_.size()) return false;
    const auto& lm = layers_[layer];
    const ExpertMatRef* m[3] = {&lm.gate, &lm.up, &lm.down};
    for (int i = 0; i < 3; ++i) {
        t[i] = m[i]->tensor;
        n[i] = m[i]->expert_bytes;
        off[i] = static_cast<uint64_t>(exp_id) * n[i];
    }
    return true;
}

bool CpuExperts::expert_host_ptrs(uint32_t layer, uint32_t exp_id,
                                  const uint8_t* ptr[3], size_t n[3]) const {
    if (layer >= layers_.size()) return false;
    const auto& lm = layers_[layer];
    n[0] = lm.gate.expert_bytes;
    n[1] = lm.up.expert_bytes;
    n[2] = lm.down.expert_bytes;
    if (pinned_exp_ptrs_ && layer < pinned_layers_ && exp_id < pinned_experts_) {
        const uint8_t* base = pinned_exp_ptrs_[static_cast<size_t>(layer) * pinned_experts_ + exp_id];
        if (base) {
            ptr[0] = base;
            ptr[1] = base + n[0];
            ptr[2] = base + n[0] + n[1];
            return true;
        }
    }
    if (opts_.mmap_experts) {
        ptr[0] = lm.gate.mapped_base + static_cast<size_t>(exp_id) * n[0];
        ptr[1] = lm.up.mapped_base   + static_cast<size_t>(exp_id) * n[1];
        ptr[2] = lm.down.mapped_base + static_cast<size_t>(exp_id) * n[2];
        return true;
    }
    if (!opts_.lazy_load && layer < layer_ram_.size()) {
        ptr[0] = layer_ram_[layer] + static_cast<size_t>(exp_id) * (n[0] + n[1] + n[2]);
        ptr[1] = ptr[0] + n[0];
        ptr[2] = ptr[1] + n[1];
        return true;
    }
    return false;
}

bool CpuExperts::eval_routed_experts(uint32_t layer, const float* x, const int32_t* idx,
                                     const float* w, int k, float* out, std::string* err) {
    const auto& lm = layers_[layer];
    const size_t D = cfg_->hidden_size;
    const size_t FF = cfg_->moe_intermediate_size;
    const float limit = cfg_->swiglu_limit;

    if (static_cast<size_t>(k) * FF > scratch_h_.size()) scratch_h_.resize(static_cast<size_t>(k) * FF);
    if (static_cast<size_t>(k) * D  > scratch_y_.size()) scratch_y_.resize(static_cast<size_t>(k) * D);

    constexpr size_t kMaxK = 16;
    const uint8_t* gate_ptrs[kMaxK] = {};
    const uint8_t* up_ptrs[kMaxK] = {};
    const uint8_t* down_ptrs[kMaxK] = {};
    for (int r = 0; r < k; ++r) {
        if (!get_expert_bytes(layer, static_cast<uint32_t>(idx[r]),
                              gate_ptrs[r], up_ptrs[r], down_ptrs[r], err)) {
            return false;
        }
    }

    {
        const CpuExpertKernels& kt = *k_;
        const size_t n_sb_ff = FF / 256; // 9 superblocks per expert
        if (static_cast<size_t>(k) * n_sb_ff > scratch_h_q8_.size()) {
            scratch_h_q8_.resize(static_cast<size_t>(k) * n_sb_ff);
        }

        // Quantize input x[D] -> BlockQ8K[20] (~1 us with AVX-512)
        kt.quant_q8k(x, scratch_x_q8_.data(), D);

        // Stage 1: gate + up + clamped SwiGLU in 32-row jobs (k * FF / 32 jobs, so 12 threads stay
        // balanced even with 2-3 CPU experts per layer), then a short serial Q8_K quantization of h.
        constexpr size_t kRows1 = 32;
        const size_t jobs_per_exp = FF / kRows1;
        float* hbuf = scratch_h_.data();
        pool_->parallel_for(static_cast<size_t>(k) * jobs_per_exp, 1, [&](size_t start, size_t end, int /*tid*/) {
            for (size_t job = start; job < end; ++job) {
                const size_t r = job / jobs_per_exp;
                const size_t row0 = (job % jobs_per_exp) * kRows1;
                const uint8_t* gp = gate_ptrs[r] + row0 * lm.gate.row_bytes;
                const uint8_t* up = up_ptrs[r]   + row0 * lm.up.row_bytes;
                float* h = hbuf + r * FF + row0;
                float g_tile[kRows1], u_tile[kRows1];
                kt.gemv_rows(lm.gate.type, gp, lm.gate.row_bytes, scratch_x_q8_.data(),
                             g_tile, static_cast<int>(kRows1), D);
                kt.gemv_rows(lm.up.type, up, lm.up.row_bytes, scratch_x_q8_.data(),
                             u_tile, static_cast<int>(kRows1), D);
                for (size_t i = 0; i < kRows1; ++i) {
                    const float g = g_tile[i];
                    const float u = u_tile[i];
                    const float gc = g > limit ? limit : g;
                    const float uc = u > limit ? limit : (u < -limit ? -limit : u);
                    const float sig = 1.0f / (1.0f + std::exp(-gc));
                    h[i] = (gc * sig) * uc;
                }
            }
        });
        for (int r = 0; r < k; ++r) {
            kt.quant_q8k(hbuf + static_cast<size_t>(r) * FF, &scratch_h_q8_[static_cast<size_t>(r) * n_sb_ff], FF);
        }

        // Stage 2: Fused Down projection + weighted accumulation directly into out[D]!
        // Zero scratch_y buffer, zero serial Stage 3 reduction!
        constexpr size_t kDownChunk = 64;
        const size_t n_down_chunks = (D + kDownChunk - 1) / kDownChunk;
        pool_->parallel_for(n_down_chunks, 1, [&](size_t start, size_t end, int /*tid*/) {
            for (size_t ch = start; ch < end; ++ch) {
                const size_t e0 = ch * kDownChunk;
                const size_t e1 = std::min(e0 + kDownChunk, D);
                float acc[kDownChunk] = {};
                float y[kDownChunk];
                for (int r = 0; r < k; ++r) {
                    const float wr = w[r];
                    const BlockQ8K* hr = scratch_h_q8_.data() + static_cast<size_t>(r) * n_sb_ff;
                    const uint8_t* dp = down_ptrs[r] + e0 * lm.down.row_bytes;
                    kt.gemv_rows(lm.down.type, dp, lm.down.row_bytes, hr, y, static_cast<int>(e1 - e0), FF);
                    for (size_t j = 0; j < e1 - e0; ++j) acc[j] += wr * y[j];
                }
                std::memcpy(out + e0, acc, (e1 - e0) * sizeof(float));
            }
        });
        return true;
    }
}

bool CpuExperts::eval_batch(uint32_t layer, std::span<const CpuExpertInput> inputs,
                            int& unique_experts, std::string* err) {
    struct Task {
        size_t token;
        size_t slot;
    };
    struct Group {
        uint32_t id;
        int count = 0;
        std::array<Task, kMaxTokenBatch> tasks;
        const uint8_t* gate = nullptr;
        const uint8_t* up = nullptr;
        const uint8_t* down = nullptr;
    };
    std::vector<int> by_id(cfg_->n_routed_experts, -1);
    std::vector<Group> groups;
    std::array<size_t, kMaxTokenBatch> offsets{};
    size_t routes = 0;
    for (size_t t = 0; t < inputs.size(); ++t) {
        offsets[t] = routes;
        for (int r = 0; r < inputs[t].count; ++r) {
            const uint32_t id = inputs[t].ids[r];
            if (by_id[id] < 0) {
                by_id[id] = static_cast<int>(groups.size());
                groups.push_back(Group{id, 0, {}});
            }
            auto& group = groups[by_id[id]];
            group.tasks[group.count++] = {t, routes++};
        }
    }
    unique_experts = static_cast<int>(groups.size());
    if (groups.empty()) return true;

    const CpuExpertKernels& kt = *k_;
    const auto& lm = layers_[layer];
    const size_t D = cfg_->hidden_size;
    const size_t FF = cfg_->moe_intermediate_size;
    const size_t nx = D / 256;
    const size_t nh = FF / 256;
    const float limit = cfg_->swiglu_limit;
    batch_x_q8_.resize(inputs.size() * nx);
    batch_h_.resize(routes * FF);
    batch_h_q8_.resize(routes * nh);
    batch_y_.resize(routes * D);
    for (size_t t = 0; t < inputs.size(); ++t) {
        if (inputs[t].count) kt.quant_q8k(inputs[t].x, batch_x_q8_.data() + t * nx, D);
    }

    const size_t expert_bytes = lm.gate.expert_bytes + lm.up.expert_bytes + lm.down.expert_bytes;
    // Loading this many distinct LRU entries cannot evict one already loaded by the chunk.
    const size_t chunk = !opts_.mmap_experts && opts_.lazy_load
        ? std::max<size_t>(1, lru_cap_bytes_ / expert_bytes) : groups.size();
    for (size_t begin = 0; begin < groups.size(); begin += chunk) {
        const size_t end = std::min(begin + chunk, groups.size());
        for (size_t g = begin; g < end; ++g) {
            auto& group = groups[g];
            if (!get_expert_bytes(layer, group.id, group.gate, group.up, group.down, err)) return false;
        }

        constexpr size_t gate_tile = 32;
        const size_t gate_jobs = (FF + gate_tile - 1) / gate_tile;
        pool_->parallel_for((end - begin) * gate_jobs, 1, [&](size_t first, size_t last, int) {
            for (size_t job = first; job < last; ++job) {
                const auto& group = groups[begin + job / gate_jobs];
                const size_t row_start = (job % gate_jobs) * gate_tile;
                const BlockQ8K* x[kMaxTokenBatch];
                for (int t = 0; t < group.count; ++t) x[t] = batch_x_q8_.data() + group.tasks[t].token * nx;
                for (size_t row = row_start; row < std::min(row_start + gate_tile, FF); ++row) {
                    float gate[kMaxTokenBatch], up[kMaxTokenBatch];
                    kt.dot_multi(lm.gate.type, group.gate + row * lm.gate.row_bytes, x, group.count, D, gate);
                    kt.dot_multi(lm.up.type, group.up + row * lm.up.row_bytes, x, group.count, D, up);
                    for (int t = 0; t < group.count; ++t) {
                        const float gc = gate[t] > limit ? limit : gate[t];
                        const float uc = up[t] > limit ? limit : (up[t] < -limit ? -limit : up[t]);
                        const float sig = 1.0f / (1.0f + std::exp(-gc));
                        batch_h_[group.tasks[t].slot * FF + row] = (gc * sig) * uc;
                    }
                }
            }
        });

        for (size_t g = begin; g < end; ++g) {
            for (int t = 0; t < groups[g].count; ++t) {
                const size_t slot = groups[g].tasks[t].slot;
                kt.quant_q8k(batch_h_.data() + slot * FF, batch_h_q8_.data() + slot * nh, FF);
            }
        }

        constexpr size_t down_tile = 64;
        const size_t down_jobs = (D + down_tile - 1) / down_tile;
        pool_->parallel_for((end - begin) * down_jobs, 1, [&](size_t first, size_t last, int) {
            for (size_t job = first; job < last; ++job) {
                const auto& group = groups[begin + job / down_jobs];
                const size_t row_start = (job % down_jobs) * down_tile;
                const BlockQ8K* h[kMaxTokenBatch];
                for (int t = 0; t < group.count; ++t) h[t] = batch_h_q8_.data() + group.tasks[t].slot * nh;
                for (size_t row = row_start; row < std::min(row_start + down_tile, D); ++row) {
                    float y[kMaxTokenBatch];
                    kt.dot_multi(lm.down.type, group.down + row * lm.down.row_bytes, h, group.count, FF, y);
                    for (int t = 0; t < group.count; ++t) batch_y_[group.tasks[t].slot * D + row] = y[t];
                }
            }
        });
    }

    for (size_t t = 0; t < inputs.size(); ++t) {
        const auto& in = inputs[t];
        if (!in.count) continue;
        std::fill_n(in.out, D, 0.0f);
        for (int r = 0; r < in.count; ++r) {
            const float* y = batch_y_.data() + (offsets[t] + r) * D;
            for (size_t d = 0; d < D; ++d) in.out[d] += in.weights[r] * y[d];
        }
    }
    return true;
}

} // namespace dsv41
