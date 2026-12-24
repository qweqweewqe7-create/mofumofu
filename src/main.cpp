#include <rdna4/engine.hpp>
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
             <<"mofu-inspect plan FIRST.gguf GPU_NET_MiB HOST_NET_MiB\n";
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
                     <<" hip_free_mib="<<gpu.vram_free/MiB<<" driver_version="<<gpu.driver_version;
            if(gpu.wddm_known) std::cout<<" wddm_budget_mib="<<gpu.wddm_budget/MiB
                                         <<" wddm_usage_mib="<<gpu.wddm_usage/MiB;
            else std::cout<<" wddm_budget=unknown wddm_usage=unknown";
            std::cout<<" display="<<(gpu.display_known?(gpu.drives_display?"yes":"no"):"unknown")<<'\n';
        }
        return 0;
    }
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
