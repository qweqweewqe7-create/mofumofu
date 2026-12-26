#include <rdna4/plan.hpp>

#include "../backends/muse_glimmer/kv_q8.hpp"
#include "../backends/qwen35/config.hpp"

#include <algorithm>
#include <sstream>

namespace rdna4 {
ModelNeeds needs_qwen35(const WeightIndex& w) {
    ModelNeeds n{};
    n.layers = w.model.layers - std::min(w.model.layers, w.model.nextn);
    n.experts_per_layer = w.model.experts;
    n.active = w.model.active;
    n.dense = w.bytes;
    q35::Manifest m;
    try {
        m = q35::read_manifest(w);
    } catch (const std::runtime_error&) {
        return n; // plan_qwen35 reports the reason.
    }
    const auto& c = m.config;
    const auto layers = std::span(m.blocks).first(std::size_t(c.layers));
    for (const auto& block : layers) {
        n.experts += block.expert_bytes;
        if (!c.moe) continue;
        n.max_expert = std::max(n.max_expert, q35::expert_record(block, c).bytes);
        for (const auto* bank : {block.expert_gate.tensor, block.expert_up.tensor, block.expert_down.tensor}) {
            // The formats of CpuRate::expert_gbs that occur here.
            if (bank->type == 12) n.expert_format_bytes[6] += bank->bytes;
            if (bank->type == 14) n.expert_format_bytes[7] += bank->bytes;
        }
    }
    if (c.moe) n.per_expert = n.experts / (Bytes(c.layers) * Bytes(c.experts));
    n.dense -= n.experts + m.draft_bytes(); // The draft block is not loaded.
    n.kv_per_token = Bytes(c.full_layers()) * c.kv_bytes_per_token(kvq8::enabled("MOFU_QWEN35_KV_Q8"));

    // Buffers, as a line through two sizes of a prompt batch. plan_qwen35 takes the exact sizes.
    const auto small = q35::scratch_bytes(m, 512, 0), large = q35::scratch_bytes(m, 1024, 0);
    n.scratch_per_batch_token = (large - small) / 512;
    n.fixed_scratch = small - 512 * n.scratch_per_batch_token;
    return n;
}

std::string plan_json(const Qwen35Plan& p) {
    std::ostringstream j;
    j << std::boolalpha << "{\"mode\":\"" << (p.ranks.size() > 1 ? "dual" : "single") << "\",\"moe\":" << p.moe
      << ",\"context\":" << p.context << ",\"prefill_chunk\":" << p.prefill_chunk << ",\"kv_q8\":" << p.kv_q8
      << ",\"layers\":" << p.layers << ",\"full_layers\":" << p.full_layers << ",\"host_layers\":" << p.host_layers
      << ",\"host_embedding\":" << p.host_embedding << ",\"ranks\":[";
    for (const auto& r : p.ranks)
        j << (&r == &p.ranks.front() ? "" : ",") << "{\"gpu\":" << r.gpu << ",\"first_layer\":" << r.first_layer
          << ",\"layers\":" << r.layers << ",\"dense_bytes\":" << r.dense_bytes << ",\"kv_bytes\":" << r.kv_bytes
          << ",\"state_bytes\":" << r.state_bytes << ",\"scratch_bytes\":" << r.scratch_bytes
          << ",\"expert_bytes\":" << r.expert_bytes << ",\"vram_reserve_bytes\":" << r.vram_reserve_bytes << '}';
    j << "],\"expert_bytes\":" << p.expert_bytes << ",\"host_pinned_bytes\":" << p.host_pinned_bytes
      << ",\"host_arena_bytes\":" << p.host_arena_bytes << ",\"file_expert_bytes\":" << p.file_expert_bytes
      << ",\"state_bytes\":" << p.state_bytes << ",\"checkpoint_interval\":" << p.checkpoint_interval
      << ",\"checkpoint_slots\":" << p.checkpoint_slots << ",\"checkpoint_bytes\":" << p.checkpoint_bytes << '}';
    return j.str();
}
} // namespace rdna4
