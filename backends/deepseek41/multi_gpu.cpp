#include "multi_gpu.hpp"

#include <algorithm>
#include <charconv>
#include <limits>

namespace dsv41 {
namespace {

bool fail(std::string* err, std::string value) {
    if (err) *err = std::move(value);
    return false;
}

template <typename Int>
bool read_list(std::string_view value, std::vector<Int>& out) {
    std::vector<Int> parsed;
    for (;;) {
        const auto comma = value.find(',');
        const auto item = value.substr(0, comma);
        if (item.empty()) return false;
        Int n = 0;
        const auto [end, status] = std::from_chars(item.data(), item.data() + item.size(), n);
        if (status != std::errc{} || end != item.data() + item.size() || n < 0) {
            return false;
        }
        parsed.push_back(n);
        if (comma == std::string_view::npos) break;
        if (parsed.size() == 2) return false;
        value.remove_prefix(comma + 1);
    }
    out = std::move(parsed);
    return true;
}

} // namespace

bool GpuOptions::validate_gpu_options(std::string* err) const {
    const bool dual = gpu_ids.size() == 2;
    if (gpu_ids.size() > 2 || (dual && gpu_ids[0] == gpu_ids[1]) ||
        std::any_of(gpu_ids.begin(), gpu_ids.end(), [](int id) { return id < 0; }) ||
        (gpu_ids.empty() && gpu_id < 0)) {
        return fail(err, "expected one GPU or two distinct GPU IDs");
    }
    if (split_layer != 0 && (!dual ||
        std::find(kSupportedSplits.begin(), kSupportedSplits.end(), split_layer) == kSupportedSplits.end())) {
        return fail(err, "split layer must be auto, or 20/24/26/28 with two GPUs");
    }
    if (dual_mode != DualMode::Auto && !dual) return fail(err, "--dual-mode requires two GPUs");
    if (dual_mode == DualMode::Expert && split_requested) {
        return fail(err, "--split-layer requires --dual-mode split");
    }
    if (gpu_transfer == GpuTransfer::Peer && !dual) return fail(err, "p2p requires two GPUs");
    if (gpu_reserve_mb.size() > (dual ? 2u : 1u)) {
        return fail(err, "VRAM reserve requires one value or one per GPU");
    }
    constexpr size_t max_mb = std::numeric_limits<size_t>::max() / kMiB;
    if (vram_reserve_mb > max_mb || std::any_of(gpu_reserve_mb.begin(), gpu_reserve_mb.end(),
                                               [](size_t mb) { return mb > max_mb; })) {
        return fail(err, "VRAM reserve is too large");
    }
    return true;
}

size_t GpuOptions::reserve_bytes(size_t stage) const {
    if (!gpu_reserve_mb.empty()) return gpu_reserve_mb[gpu_reserve_mb.size() == 1 ? 0 : stage] * kMiB;
    if (gpu_ids.size() == 2) {
#ifdef _WIN32
        return (stage == 0 ? 1536 : kSecondGpuReserveMb) * kMiB;
#else
        return (stage == 0 ? vram_reserve_mb : std::max(vram_reserve_mb, kSecondGpuReserveMb)) * kMiB;
#endif
    }
    return vram_reserve_mb * kMiB;
}

DualMode GpuOptions::resolved_dual_mode() const {
    if (gpu_ids.size() != 2) return DualMode::Auto;
    if (dual_mode != DualMode::Auto) return dual_mode;
    return split_requested ? DualMode::Split : DualMode::Expert;
}

bool GpuCli::handles(std::string_view option) {
    return option == "--gpu" || option == "--gpus" || option == "--split-layer" ||
           option == "--vram-reserve-mb" || option == "--gpu-transfer" || option == "--dual-mode";
}

bool GpuCli::parse(std::string_view option, std::string_view value, GpuOptions& opts, std::string* err) {
    if (option == "--gpu" || option == "--gpus") {
        if (legacy_device_ || device_list_) return fail(err, "specify --gpu or --gpus once");
        std::vector<int> ids;
        if (!read_list(value, ids) || (option == "--gpu" && ids.size() != 1) ||
            (ids.size() == 2 && ids[0] == ids[1])) {
            return fail(err, "invalid GPU selection: " + std::string(value));
        }
        if (option == "--gpu") {
            legacy_device_ = true;
            opts.gpu_id = ids.front();
        } else {
            device_list_ = true;
            opts.gpu_ids = std::move(ids);
        }
    } else if (option == "--dual-mode") {
        if (value == "expert") opts.dual_mode = DualMode::Expert;
        else if (value == "split") opts.dual_mode = DualMode::Split;
        else return fail(err, "invalid dual mode: " + std::string(value));
    } else if (option == "--split-layer") {
        opts.split_requested = true;
        if (value == "auto") opts.split_layer = 0;
        else {
            for (int split : kSupportedSplits) {
                if (value == std::to_string(split)) {
                    opts.split_layer = split;
                    return true;
                }
            }
            return fail(err, "invalid split layer: " + std::string(value));
        }
    } else if (option == "--vram-reserve-mb") {
        if (!read_list(value, opts.gpu_reserve_mb)) return fail(err, "invalid VRAM reserve: " + std::string(value));
    } else if (option == "--gpu-transfer") {
        if (value == "auto") opts.gpu_transfer = GpuTransfer::Auto;
        else if (value == "host") opts.gpu_transfer = GpuTransfer::Host;
        else if (value == "p2p") opts.gpu_transfer = GpuTransfer::Peer;
        else return fail(err, "invalid GPU transfer mode: " + std::string(value));
    }
    return true;
}

SplitPlan plan_split(const DeepSeekV41Config& cfg, int split) {
    SplitPlan plan;
    const auto& first = cfg.topo[split];
    plan.topk = first.compress_ratio > 0 && first.ix_src_layer >= 0 && first.ix_src_layer < split;
    for (size_t l = split; l < cfg.topo.size(); ++l) {
        const auto& layer = cfg.topo[l];
        if (layer.kv_src_layer >= 0 && layer.kv_src_layer < split) {
            plan.kv_source = layer.kv_src_idx;
            plan.kv_ratio = static_cast<int>(cfg.topo[layer.kv_src_layer].compress_ratio);
        }
        plan.candidates |= cfg.candidate_source_layer_id < split && layer.uses_cand;
    }
    return plan;
}

BoundaryPlan plan_boundary(const DeepSeekV41Config& cfg, const SplitPlan& split, int pos,
                           int topk_count, int candidate_count) {
    BoundaryPlan plan;
    auto append = [&](BoundaryPlan::Field field, size_t words) {
        const size_t bytes = words * sizeof(uint32_t);
        plan.slices[field] = {plan.bytes, bytes};
        plan.bytes += bytes;
    };
    append(BoundaryPlan::Hidden, static_cast<size_t>(cfg.hc_mult) * cfg.hidden_size);
    append(BoundaryPlan::Pre, cfg.hc_mult);
    if (split.kv_source >= 0 && (pos + 1) % split.kv_ratio == 0) {
        plan.kv_row = (pos + 1) / split.kv_ratio - 1;
        append(BoundaryPlan::Ckv, ckv_row_bytes(cfg.head_dim) / sizeof(uint32_t));
        append(BoundaryPlan::Ik, ik_row_bytes(cfg.index_head_dim) / sizeof(uint32_t));
    }
    if (split.topk) {
        plan.topk_count = topk_count;
        append(BoundaryPlan::Topk, topk_count);
    }
    if (split.candidates) {
        const size_t ratio = cfg.topo[cfg.candidate_source_layer_id].compress_ratio;
        const size_t compressed = (static_cast<size_t>(pos) + 1) / ratio;
        const size_t limit = static_cast<size_t>(cfg.candidate_block_size) * cfg.candidate_topk_blocks;
        if (compressed > limit) {
            plan.candidate_count = candidate_count;
            append(BoundaryPlan::Candidates, candidate_count);
        }
    }
    return plan;
}

} // namespace dsv41
