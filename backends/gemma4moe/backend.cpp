#include "backend.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace g4moe {
namespace {
struct File {
    FILE* f = nullptr;
    explicit File(const std::string& path) : f(std::fopen(path.c_str(), "rb")) {
        if (!f) throw std::runtime_error("cannot open " + path);
        std::setvbuf(f, nullptr, _IOFBF, 1 << 20);
    }
    ~File() { if (f) std::fclose(f); }
    void read(std::uint64_t offset, void* dst, std::size_t n) {
#ifdef _WIN32
        if (_fseeki64(f, std::int64_t(offset), SEEK_SET) != 0 || std::fread(dst, 1, n, f) != n)
#else
        if (fseeko(f, off_t(offset), SEEK_SET) != 0 || std::fread(dst, 1, n, f) != n)
#endif
            throw std::runtime_error("short read from the GGUF");
    }
};
} // namespace

void CpuExperts::load(const ModelFile& m, const ExpertPlacement& p, unsigned threads, std::span<const int> pooled,
                      std::uint8_t* pool) {
    const auto& c = m.cfg;
    embd_ = c.n_embd;
    ff_ = c.expert_ff;
    used_ = c.n_used;
    isa_ = cpu::isa_from_environment();
    stored_.assign(std::size_t(c.n_layer), std::vector<int>(std::size_t(c.n_expert), -1));
    index_ = stored_;
    active_.assign(std::size_t(c.n_layer), 0);
    cold_.assign(std::size_t(c.n_layer), {});
    bytes_ = 0;
    if (p.all_resident()) return;
    std::vector<std::uint8_t*> record(std::size_t(c.n_layer) * std::size_t(c.n_expert), nullptr);
    for (std::size_t i = 0; i < pooled.size(); ++i) record.at(std::size_t(pooled[i])) = pool + i * c.expert_bytes();
    File file(m.path);
    for (int il = 0; il < c.n_layer; ++il) {
        const auto& t = m.layers[std::size_t(il)];
        for (int e = 0; e < c.n_expert; ++e) {
            if (p.slot[std::size_t(il)][std::size_t(e)] >= 0) continue;
            Expert x;
            auto* dst = record[std::size_t(il) * std::size_t(c.n_expert) + std::size_t(e)];
            if (!dst) {
                x.owned.resize(c.expert_bytes());
                dst = x.owned.data();
            }
            file.read(t.gate_up_exps.offset + std::uint64_t(e) * c.gate_up_bytes(), dst, c.gate_up_bytes());
            file.read(t.down_exps.offset + std::uint64_t(e) * c.down_bytes(), dst + c.gate_up_bytes(), c.down_bytes());
            x.gate_up = dst;
            x.down = dst + c.gate_up_bytes();
            stored_[std::size_t(il)][std::size_t(e)] = int(cold_[std::size_t(il)].size());
            cold_[std::size_t(il)].push_back(std::move(x));
            bytes_ += c.expert_bytes();
        }
    }
    pool_ = std::make_unique<cpu::ThreadPool>(threads ? threads : 1);
    activate(p);
}

void CpuExperts::activate(const ExpertPlacement& p) {
    for (std::size_t il = 0; il < stored_.size(); ++il) {
        active_[il] = 0;
        for (std::size_t e = 0; e < stored_[il].size(); ++e) {
            const bool cold = p.slot[il][e] < 0;
            if (cold && stored_[il][e] < 0) throw std::logic_error("cold expert has no host copy");
            index_[il][e] = cold ? stored_[il][e] : -1;
            active_[il] += cold;
        }
    }
}

bool CpuExperts::run(int layer, int M, const float* pre2, const int* ids, const float* wts, float* out) {
    const auto& index = index_[std::size_t(layer)];
    jobs_.clear();
    owner_.clear();
    if (x_.size() < std::size_t(M)) x_.resize(std::size_t(M));
    for (int m = 0; m < M; ++m) {
        bool any = false;
        for (int k = 0; k < used_; ++k) {
            const int e = ids[m * used_ + k];
            const int ci = (e >= 0 && e < int(index.size())) ? index[std::size_t(e)] : -1;
            if (ci < 0) continue;
            if (!any) x_[std::size_t(m)].quantize(pre2 + std::size_t(m) * std::size_t(embd_), embd_);
            any = true;
            const auto& ex = cold_[std::size_t(layer)][std::size_t(ci)];
            jobs_.push_back({ex.gate_up, ex.down, &x_[std::size_t(m)], wts[m * used_ + k], nullptr});
            owner_.push_back(m);
        }
    }
    if (jobs_.empty()) return false;
    std::memset(out, 0, sizeof(float) * std::size_t(M) * std::size_t(embd_));
    out_rows_.resize(jobs_.size() * std::size_t(embd_));
    for (std::size_t j = 0; j < jobs_.size(); ++j) jobs_[j].out = out_rows_.data() + j * std::size_t(embd_);
    cpu::run_experts(isa_, pool_.get(), jobs_, embd_, ff_, h_, act_);
    // Jobs are in (token, k) order, so each token's sum follows the router's k order.
    for (std::size_t j = 0; j < jobs_.size(); ++j) {
        float* dst = out + std::size_t(owner_[j]) * std::size_t(embd_);
        const float* src = jobs_[j].out;
        for (int i = 0; i < embd_; ++i) dst[i] += src[i];
    }
    return true;
}

} // namespace g4moe
