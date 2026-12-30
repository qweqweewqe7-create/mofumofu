#include <rdna4/plan.hpp>
#include "calibration.hpp"
#include <charconv>
#include <iostream>
#include <stdexcept>

using namespace rdna4;
static Bytes budget(std::string_view s) {
    Bytes v{};
    auto [p,ec]=std::from_chars(s.data(),s.data()+s.size(),v);
    if(ec!=std::errc{} || p!=s.data()+s.size() || v>UINT64_MAX/MiB)
        throw std::invalid_argument("budget must be a nonnegative integer in MiB");
    return v*MiB;
}
static void usage() {
    std::cout<<"mofu-inspect hardware\n"
             <<"mofu-inspect benchmark-cpu\n"
             <<"mofu-inspect inspect FIRST.gguf\n"
             <<"mofu-inspect plan FIRST.gguf GPU_NET_MiB HOST_NET_MiB\n"
             <<"mofu-inspect placement FIRST.gguf [--ctx N] [--batch N] [--host-limit MIB] [--pin-limit MIB] --gpu 9070xt|9060xt [--gpu ...]\n"
             <<"  prints what mofu --plan-only would plan on this PC with idle 16 GB cards; no GPU is opened\n"
             <<"mofu-inspect plan-muse MODEL GPU_NET_MiB[,SECOND_GPU_NET_MiB] CTX [DRAFTER]\n"
             <<"  MODEL and DRAFTER: GGUF, FILE.fitq or a folder with one *.fitq file\n";
}
static GpuInfo nominal_card(std::string_view name, int ordinal) {
    const bool large=name=="9070xt";
    if(!large && name!="9060xt") throw std::invalid_argument("--gpu expects 9070xt or 9060xt");
    GpuInfo g;
    g.hip_ordinal=ordinal;
    g.name=large?"AMD Radeon RX 9070 XT (nominal)":"AMD Radeon RX 9060 XT (nominal)";
    g.arch=large?"gfx1201":"gfx1200";
    g.pci_bus="nominal:"+std::to_string(ordinal);
    g.vram_total=16384*MiB;
    g.vram_free=15700*MiB;
    g.wddm_budget=15600*MiB;
    g.wddm_usage=100*MiB;
    g.wddm_known=g.display_known=true;
    return g;
}
static std::string placement(int argc, const std::vector<std::string>& args, const WeightIndex& w) {
#ifdef _WIN32
    auto h=hardware_windows_host();
#else
    auto h=hardware();
    h.gpus.clear();
#endif
    UserRequest request;
    const auto number=[](const std::string& s) {
        unsigned v{};
        const auto [p,ec]=std::from_chars(s.data(),s.data()+s.size(),v);
        if(ec!=std::errc{} || p!=s.data()+s.size()) throw std::invalid_argument("invalid number "+s);
        return v;
    };
    for(int i=3;i+1<argc;i+=2) {
        const auto& value=args[i+1];
        if(args[i]=="--ctx") request.context=number(value);
        else if(args[i]=="--batch") request.max_batch=number(value);
        else if(args[i]=="--host-limit") request.host_limit=Bytes{number(value)}*MiB;
        else if(args[i]=="--pin-limit") request.pin_limit=Bytes{number(value)}*MiB;
        else if(args[i]=="--gpu") h.gpus.push_back(nominal_card(value,int(h.gpus.size())));
        else throw std::invalid_argument("unknown argument "+args[i]);
    }
    return plan_json(make_plan(h,nullptr,w,request),h,false,0);
}
// Placement on described GPUs, without looking at the real ones.
static int plan_muse(const std::filesystem::path& model, std::string_view net, std::string_view context,
                     const std::filesystem::path& drafter) {
    const auto w=inspect(model);
    if(identify(w.model)!="muse-glimmer-30b") throw std::runtime_error("plan-muse needs a Muse-Glimmer model");
    UserRequest u;
    const auto [end,ec]=std::from_chars(context.data(),context.data()+context.size(),u.context);
    if(ec!=std::errc{} || end!=context.data()+context.size()) throw std::invalid_argument("bad context");
    if(!drafter.empty()) {
        u.muse_drafter=muse_drafter_cost(drafter,w);
        u.draft_path=drafter;
    }
    HardwareProfile h{};
    for(auto rest=net;;) {
        const auto comma=rest.find(',');
        GpuInfo g{};
        g.hip_ordinal=int(h.gpus.size());
        g.arch=h.gpus.empty()?"gfx1201":"gfx1200";
        g.display_known=true;
        // The planner takes its driver headroom off the free memory.
        g.vram_total=g.vram_free=budget(rest.substr(0,comma))+256*MiB;
        h.gpus.push_back(std::move(g));
        if(comma==rest.npos) break;
        rest.remove_prefix(comma+1);
    }
    if(h.gpus.size()>2) throw std::invalid_argument("plan-muse takes one or two GPUs");
    const auto p=make_plan(h,nullptr,w,u);
    const auto& m=std::get<MusePlan>(p.backend);
    std::cout<<"format="<<(m.fitq?"fitq":"gguf")<<" mode="<<(m.tp2?"tp2":"single")<<" fits="<<!p.shortfall
             <<" context="<<m.max_ctx<<" batch="<<m.max_batch;
    if(m.fitq) std::cout<<" fit_ctx="<<m.fit_ctx;
    std::cout<<" draft_vram_bytes="<<m.draft_vram_bytes<<" host_bytes="<<p.budget.host_weights<<" shortfall="<<p.shortfall<<'\n';
    for(std::size_t i=0;i<p.budget.gpu_ids.size();++i) {
        const auto& b=p.budget;
        std::cout<<"gpu="<<b.gpu_ids[i]<<" net="<<b.gpu_available[i]<<" weights="<<b.gpu_weights[i]<<" kv="<<b.gpu_kv[i]
                 <<" scratch="<<b.gpu_scratch[i]<<" total="<<b.gpu_weights[i]+b.gpu_kv[i]+b.gpu_scratch[i]<<'\n';
    }
    for(const auto& line:p.rationale) std::cout<<"  "<<line<<'\n';
    return p.shortfall?3:0;
}
#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    if(argc<2) { usage(); return 2; }
    auto cmd=std::filesystem::path(argv[1]).string();
    if(cmd=="--help") { usage(); return 0; }
    if(cmd=="benchmark-cpu" && argc==2) {
#ifdef _WIN32
        auto h=hardware_windows_host();
#else
        auto h=hardware();
#endif
        if(h.available_ram<1024*MiB) throw std::runtime_error("low host memory");
        auto r=benchmark_cpu(h.threads);
        std::cout<<"isa="<<dot_isa()<<" threads="<<r.threads<<" dot_gops="<<r.dot_gops
                 <<" ram_read_GBs="<<r.ram_gbs<<" gpu=not-probed\n";
        return 0;
    }
    if(cmd=="hardware" && argc==2) {
        auto h=hardware();
        auto c=h.cpu;
        std::cout<<"threads="<<h.threads<<" physical_cores="<<h.topo.physical
                 <<" p_cores="<<h.topo.p_cores<<" e_cores="<<h.topo.e_cores
                 <<" smt_siblings="<<h.topo.logical-h.topo.physical<<" l3_domains="<<h.topo.l3_domains<<'\n'
                 <<"ram_mib="<<h.total_ram/MiB<<" installed_ram_mib="<<h.installed_ram/MiB
                 <<" available_mib="<<h.available_ram/MiB
                 <<" commit_limit_mib="<<h.commit_limit/MiB<<" available_commit_mib="<<h.available_commit/MiB<<'\n'
                 <<"avx2="<<c.avx2<<" fma="<<c.fma<<" avx_vnni="<<c.avx_vnni
                 <<" avx512f="<<c.avx512f<<" bw="<<c.avx512bw<<" vl="<<c.avx512vl
                 <<" dq="<<c.avx512dq<<" vnni512="<<c.avx512vnni<<" vbmi="<<c.vbmi<<'\n';
        for(const auto& core:h.topo.cores) {
            std::cout<<"cpu_group="<<core.group<<" logical="<<core.logical<<" physical="<<core.physical
                     <<" class="<<unsigned(core.efficiency_class)<<" smt_sibling="<<core.smt_sibling
                     <<" l3_domain=";
            if(core.l3_domain==255) std::cout<<"unknown";
            else std::cout<<unsigned(core.l3_domain);
            std::cout<<'\n';
        }
        std::cout<<"rdna4_visible="<<h.gpus.size()<<'\n';
        for(const auto& gpu:h.gpus) {
            std::cout<<"gpu="<<gpu.hip_ordinal<<" name=\""<<gpu.name<<"\" arch="<<gpu.arch
                     <<" pci="<<gpu.pci_bus<<" vram_mib="<<gpu.vram_total/MiB
                     <<" free_mib="<<unused_vram(gpu)/MiB;
            if(gpu.vram_others_known) std::cout<<" others_mib="<<gpu.vram_others/MiB;
            std::cout<<" driver_version="<<gpu.driver_version;
            if(gpu.wddm_known) std::cout<<" wddm_budget_mib="<<gpu.wddm_budget/MiB
                                         <<" wddm_usage_mib="<<gpu.wddm_usage/MiB;
            else std::cout<<" wddm_budget=unknown wddm_usage=unknown";
            std::cout<<" display="<<(gpu.display_known?(gpu.drives_display?"yes":"no"):"unknown")<<'\n';
        }
        return 0;
    }
    if(cmd=="placement" && argc>=3 && argc%2==1) {
        std::vector<std::string> args;
        for(int i=0;i<argc;++i) args.push_back(i==2?std::string{}:std::filesystem::path(argv[i]).string());
        std::cout<<placement(argc,args,inspect(argv[2]));
        return 0;
    }
    if(cmd=="plan-muse" && (argc==5 || argc==6))
        return plan_muse(argv[2],std::filesystem::path(argv[3]).string(),std::filesystem::path(argv[4]).string(),
                         argc==6?std::filesystem::path(argv[5]):std::filesystem::path{});
    if(!((cmd=="inspect" && argc==3) || (cmd=="plan" && argc==5))) {
        usage(); return 2;
    }
    auto w=inspect(argv[2]);
    auto& m=w.model;
    std::cout<<"family="<<identify(m)<<" arch="<<m.architecture<<" layers="<<m.layers
             <<" hidden="<<m.hidden<<" experts="<<m.experts<<" active="<<m.active
             <<" nextn="<<m.nextn<<" shards="<<w.files.size()<<" tensors="<<w.tensors.size()
             <<" weight_bytes="<<w.bytes<<" inspection_only=1\n";
    if(cmd=="plan") {
        auto p=plan(w,{budget(std::filesystem::path(argv[3]).string()),
                       budget(std::filesystem::path(argv[4]).string())});
        std::cout<<"weights-only estimate (bytes): gpu="<<p.gpu_weights
                 <<" host="<<p.host_weights<<" shortfall="<<p.shortfall<<'\n';
        if(p.shortfall) return 3;
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"error: "<<e.what()<<'\n';
    return 1;
}
