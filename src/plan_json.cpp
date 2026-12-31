#include <rdna4/json.hpp>
#include <rdna4/plan.hpp>
#include <algorithm>
#include <sstream>

namespace rdna4 {
static std::string jstr(std::string_view s) { return json::serialize(json::Value(s)); }
static std::string path_text(const std::filesystem::path& p) {
    const auto u8=p.u8string();
    return {u8.begin(),u8.end()};
}

std::string plan_json(const PlacementPlan& p, const HardwareProfile& h, bool calibrated, double calibration_ms) {
    static constexpr const char* isa_names[]{"scalar","avx2","avx-vnni","avx512"};
    std::ostringstream j;
    j<<std::boolalpha;
    const auto array=[&](const auto& values) {
        j<<'[';
        for(std::size_t i=0;i<values.size();++i) j<<(i?",":"")<<values[i];
        j<<']';
    };
    const auto& b=p.budget;
    const auto& n=p.needs;
    j<<"{\"family\":"<<jstr(p.family)<<",\"runnable\":"<<p.runnable<<",\"calibrated\":"<<calibrated
     <<",\"calibration_lookup_ms\":"<<calibration_ms<<",\"autotune\":"<<jstr(autotune_mode_name(p.autotune))
     <<",\"gpu_weights\":"<<p.gpu_weights<<",\"host_weights\":"<<p.host_weights
     <<",\"shortfall\":"<<p.shortfall<<",\"cpu\":{\"isa\":"<<jstr(isa_names[unsigned(p.cpu.isa)])
     <<",\"threads\":"<<p.cpu.threads<<",\"spin_us\":"<<p.cpu.spin_us<<",\"cpu_set\":";
    array(p.cpu.cpu_set);
    j<<"},\"needs\":{\"dense\":"<<n.dense<<",\"experts\":"<<n.experts<<",\"per_expert\":"<<n.per_expert
     <<",\"max_expert\":"<<n.max_expert<<",\"mapped\":"<<n.mapped<<",\"kv_per_token\":"<<n.kv_per_token
     <<",\"fixed_scratch\":"<<n.fixed_scratch<<",\"scratch_per_batch_token\":"<<n.scratch_per_batch_token
     <<",\"layers\":"<<n.layers<<",\"experts_per_layer\":"<<n.experts_per_layer<<",\"active\":"<<n.active
     <<",\"expert_format_bytes\":";
    array(n.expert_format_bytes);
    j<<"},\"budget\":{\"gpu\":[";
    for(std::size_t i=0;i<b.gpu_ids.size();++i) {
        const auto gpu=std::find_if(h.gpus.begin(),h.gpus.end(),[&](const auto& g){return g.hip_ordinal==b.gpu_ids[i];});
        j<<(i?",":"")<<"{\"id\":"<<b.gpu_ids[i]<<",\"name\":"<<jstr(gpu->name)<<",\"arch\":"<<jstr(gpu->arch)
         <<",\"vram_total\":"<<gpu->vram_total<<",\"hip_free\":"<<gpu->vram_free<<",\"wddm_known\":"<<gpu->wddm_known
         <<",\"wddm_budget\":"<<gpu->wddm_budget<<",\"wddm_usage\":"<<gpu->wddm_usage
         <<",\"wddm_shared_known\":"<<gpu->wddm_shared_known
         <<",\"wddm_shared_budget\":"<<gpu->wddm_shared_budget<<",\"wddm_shared_usage\":"<<gpu->wddm_shared_usage
         <<",\"wddm_pin_budget\":"<<wddm_pin_budget(h,*gpu)
         <<",\"display_known\":"<<gpu->display_known<<",\"drives_display\":"<<gpu->drives_display
         <<",\"available\":"<<b.gpu_available[i]<<",\"weights\":"<<b.gpu_weights[i]
         <<",\"kv\":"<<b.gpu_kv[i]<<",\"scratch\":"<<b.gpu_scratch[i]<<",\"reserve\":"<<b.gpu_reserve[i]<<'}';
    }
    j<<"],\"host_total\":"<<h.total_ram<<",\"host_available\":"<<h.available_ram
     <<",\"host_weights\":"<<b.host_weights<<",\"host_pinned\":"<<b.host_pinned
     <<",\"host_mapped\":"<<b.host_mapped<<",\"host_reserve\":"<<b.host_reserve<<"},\"backend\":";
    if (const auto* g=std::get_if<GemmaPlan>(&p.backend)) {
        j<<"{\"mode\":"<<jstr(g->mode==GemmaPlan::Tp2?"tp2":"single")
         <<",\"dev_small\":"<<g->dev_small<<",\"dev_large\":"<<g->dev_large
         <<",\"max_ctx\":"<<g->max_ctx<<",\"max_batch\":"<<g->max_batch<<",\"ff0_blocks\":"<<g->ff0_blocks
         <<",\"vocab0\":"<<g->vocab0<<",\"swa_kv0\":"<<g->swa_kv0<<",\"glb_kv0\":"<<g->glb_kv0
         <<",\"pp_overlap\":"<<g->pp_overlap<<",\"pp_chunks\":"<<g->pp_chunks<<",\"fp8x\":"<<g->fp8x
         <<",\"draft_path\":"<<jstr(path_text(g->draft_path))<<",\"draft_topk\":"<<g->draft_topk<<'}';
    } else if (const auto* d=std::get_if<DeepSeekPlan>(&p.backend)) {
        j<<"{\"mode\":"<<jstr(d->dual_mode?"expert":"single")<<",\"dual_mode\":"<<d->dual_mode<<",\"gpu_ids\":";
        array(d->gpu_ids);
        j<<",\"reserve_mb\":";
        array(d->reserve_mb);
        j<<",\"expert_profile\":"<<jstr(path_text(d->expert_profile))<<",\"vram_dynamic\":"<<d->vram_dynamic
         <<",\"lane_chain\":"<<d->lane_chain<<",\"fast_decode\":"<<d->fast_decode<<",\"warm\":"<<d->warm
         <<",\"offload_now\":"<<d->offload_now<<",\"prefill_capacity\":"<<d->prefill_capacity
         <<",\"max_context\":"<<d->max_context
         <<",\"placement_publish\":"<<jstr(d->placement_publish==Placement::Epoch?"epoch":
                                             d->placement_publish==Placement::Frozen?"frozen":"async")
         <<",\"ram_tier_bytes\":";
        if(d->ram_tier_bytes) j<<*d->ram_tier_bytes; else j<<"null";
        j<<",\"ram_tier_lock\":"<<d->ram_tier_lock<<'}';
    } else if (const auto* m=std::get_if<GemmaMoePlan>(&p.backend)) {
        j<<"{\"mode\":"<<jstr(m->cache?"cache":m->hybrid?"hybrid":"resident")<<",\"gpu\":"<<m->gpu<<",\"max_ctx\":"<<m->max_ctx
         <<",\"max_batch\":"<<m->max_batch<<",\"resident_experts\":"<<m->resident_experts
         <<",\"total_experts\":"<<m->total_experts<<",\"vram_budget\":"<<m->vram_budget
         <<",\"expert_vram_bytes\":"<<m->expert_vram_bytes<<",\"expert_host_bytes\":"<<m->expert_host_bytes<<'}';
    } else if (const auto* q=std::get_if<Qwen4ExpPlan>(&p.backend)) {
        j<<"{\"mode\":"<<jstr(q->second_gpu<0?"single":"dual")<<",\"gpu\":"<<q->gpu<<",\"second_gpu\":"<<q->second_gpu
         <<",\"second_expert_bytes\":"<<q->second_expert_bytes<<",\"context\":"<<q->context<<",\"prefill_chunk\":"<<q->prefill_chunk
         <<",\"expert_cache_bytes\":"<<q->expert_cache_bytes<<",\"host_pinned_bytes\":"<<q->host_pinned_bytes
         <<",\"host_arena_bytes\":"<<q->host_arena_bytes<<",\"vram_reserve_bytes\":"<<q->vram_reserve_bytes
         <<",\"kv_q8\":"<<(q->kv_q8?"true":"false")<<'}';
    } else if (const auto* mu=std::get_if<MusePlan>(&p.backend)) {
        j<<"{\"mode\":"<<jstr(mu->tp2?"tp2":"single")<<",\"dev_small\":"<<mu->dev_small
         <<",\"dev_large\":"<<mu->dev_large<<",\"max_ctx\":"<<mu->max_ctx<<",\"max_batch\":"<<mu->max_batch
         <<",\"ratio_small\":"<<mu->ratio_small
         <<",\"vram_reserve_large\":"<<mu->vram_reserve_large
         <<",\"vram_reserve_small\":"<<mu->vram_reserve_small
         <<",\"format\":"<<jstr(mu->fitq?"fitq":"gguf")<<",\"draft_vram_bytes\":"<<mu->draft_vram_bytes;
        if(mu->fitq) j<<",\"fit_ctx\":"<<mu->fit_ctx;
        j<<'}';
    } else if (const auto* nc=std::get_if<NemoChonkPlan>(&p.backend)) {
        j<<"{\"mode\":"<<jstr(nc->gpu_ids.size()>1?"dual-expert":"single")<<",\"gpu_ids\":";
        array(nc->gpu_ids);
        j<<",\"max_ctx\":"<<nc->max_ctx<<",\"max_batch\":"<<nc->max_batch
         <<",\"expert_cache_primary\":"<<nc->expert_cache_primary
         <<",\"expert_cache_secondary\":"<<nc->expert_cache_secondary
         <<",\"expert_pin_bytes\":"<<nc->expert_pin_bytes
         <<",\"vram_reserve_primary\":"<<nc->vram_reserve_primary
         <<",\"vram_reserve_secondary\":"<<nc->vram_reserve_secondary<<'}';
    } else if (const auto* gd=std::get_if<GenericDensePlan>(&p.backend)) {
        j<<"{\"mode\":"<<jstr(gd->tp2?"tp2":"single")<<",\"dev_small\":"<<gd->dev_small
         <<",\"dev_large\":"<<gd->dev_large<<",\"max_ctx\":"<<gd->max_ctx<<",\"max_batch\":"<<gd->max_batch
         <<",\"ratio_small\":"<<gd->ratio_small<<",\"host_embd\":"<<gd->host_embd
         <<",\"vram_reserve_large\":"<<gd->vram_reserve_large
         <<",\"vram_reserve_small\":"<<gd->vram_reserve_small<<'}';
    } else if (const auto* ik=std::get_if<Inkling2Plan>(&p.backend)) {
        j<<"{\"mode\":"<<jstr(ik->ranks.size()>1?"dual-layer":"single")<<",\"max_ctx\":"<<ik->max_ctx
         <<",\"max_batch\":"<<ik->max_batch<<",\"kv_q8\":"<<ik->kv_q8<<",\"gpu_cache\":"<<ik->gpu_cache<<",\"ring_cells\":"<<ik->ring_cells
         <<",\"vocab\":"<<ik->vocab<<",\"padded_vocab\":"<<ik->padded_vocab
         <<",\"host_expert_bytes\":"<<ik->host_expert_bytes<<",\"staging_bytes\":"<<ik->staging_bytes<<",\"ranks\":[";
        for(std::size_t i=0;i<ik->ranks.size();++i) {
            const auto& r=ik->ranks[i];
            const auto layers=[](std::uint32_t mask) {
                std::vector<int> out;
                for(int l=0;l<32;++l) if(mask>>l&1) out.push_back(l);
                return out;
            };
            j<<(i?",":"")<<"{\"gpu\":"<<r.gpu<<",\"first_layer\":"<<r.first_layer<<",\"last_layer\":"<<r.last_layer
             <<",\"output\":"<<r.output<<",\"pinned_layers\":";
            array(layers(r.pinned_layers));
            j<<",\"cached_layers\":";
            array(layers(r.cached_layers));
            j<<",\"nvfp4_slots\":"<<r.nvfp4_slots<<",\"q8_slots\":"<<r.q8_slots<<",\"fixed_bytes\":"<<r.fixed_bytes
             <<",\"pinned_bytes\":"<<r.pinned_bytes<<",\"cache_bytes\":"<<r.cache_bytes<<",\"kv_bytes\":"<<r.kv_bytes
             <<",\"conv_bytes\":"<<r.conv_bytes<<",\"scratch_bytes\":"<<r.scratch_bytes
             <<",\"vram_reserve\":"<<r.vram_reserve<<'}';
        }
        j<<"]}";
    } else if (const auto* q35=std::get_if<Qwen35Plan>(&p.backend)) {
        j<<plan_json(*q35);
    } else j<<"null";
    j<<",\"tensor_types\":{\"signature\":"<<jstr(p.tensor_signature)<<",\"types\":[";
    for(std::size_t i=0;i<p.tensor_types.size();++i) {
        const auto& t=p.tensor_types[i];
        j<<(i?",":"")<<"{\"name\":"<<jstr(t.name)<<",\"id\":"<<t.type<<",\"tensors\":"<<t.tensors<<",\"bytes\":"<<t.bytes<<'}';
    }
    j<<"]},\"rationale\":[";
    for(std::size_t i=0;i<p.rationale.size();++i) j<<(i?",":"")<<jstr(p.rationale[i]);
    j<<"]}\n";
    return j.str();
}
} // namespace rdna4
