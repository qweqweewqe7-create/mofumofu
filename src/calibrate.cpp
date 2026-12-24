#include "calibration.hpp"
#include <rdna4/engine.hpp>
#include <rdna4/plan.hpp>
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace rdna4;
namespace fs=std::filesystem;

static void check(hipError_t e) {
    if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
static void model_probe(const fs::path& model) {
    auto w=inspect(model);
    for(unsigned type:{12u,8u}) for(const auto& t:w.tensors) {
        if(t.type!=type || (t.dimensions.size()!=2 && t.dimensions.size()!=3) ||
           t.dimensions[0]>16384 || t.dimensions[1]>32768 || !t.name.starts_with("blk.")) continue;
        const bool experts=t.dimensions.size()==3;
        const auto matrix_bytes=t.bytes/(experts?t.dimensions[2]:1);
        if(matrix_bytes>128*MiB) continue;
        std::vector<unsigned char> raw(matrix_bytes);
        std::ifstream f(w.files.at(t.shard),std::ios::binary);
        f.seekg(static_cast<std::streamoff>(t.offset));
        if(!f.read(reinterpret_cast<char*>(raw.data()),raw.size()))
            throw std::runtime_error("cannot read weight");
        std::cout<<"tensor="<<t.name<<(experts?" slice=0":"")<<" rows="<<t.dimensions[1]<<" cols="<<t.dimensions[0]<<'\n';
        weight_probe(raw.data(),int(t.dimensions[1]),int(t.dimensions[0]),type==8);
        return;
    }
    throw std::runtime_error("no eligible Q4_K or Q8_0 layer tensor");
}
int wmain(int argc,wchar_t** argv) try {
    auto start=std::chrono::steady_clock::now();
    const auto usage=[] {
        std::cout<<"mofu-calibrate (--device VISIBLE_INDEX | --all-devices)"
                    " [--cache-dir DIR] [--quick] [--recalibrate] [--model FIRST.gguf]\n"
                    "mofu-calibrate --quick  (all visible RDNA4 GPUs)\n"
                    "mofu-calibrate --all-devices --record-split FIRST.gguf R  (after verifying TP2 in a model run)\n";
    };
    if(argc==2 && std::wstring_view(argv[1])==L"--help") { usage(); return 0; }
    if(argc<2) { usage(); return 2; }
    bool all=false,force=false,quick=false,quiet=false;
    int device=-1;
    fs::path dir,model,split_model;
    double split_ratio{};
    for(int i=1;i<argc;++i) {
        std::wstring_view flag=argv[i];
        if(flag==L"--recalibrate") force=true;
        else if(flag==L"--quick") quick=true;
        else if(flag==L"--quiet") quiet=true;
        else if(flag==L"--all-devices" && !all && device<0) all=true;
        else if(flag==L"--device" && !all && device<0 && i+1<argc) {
            const auto arg=fs::path(argv[++i]).string();
            const auto [ptr,ec]=std::from_chars(arg.data(),arg.data()+arg.size(),device);
            if(ec!=std::errc{} || ptr!=arg.data()+arg.size() || device<0)
                throw std::invalid_argument("--device expects a nonnegative visible HIP ordinal");
        }
        else if(flag==L"--record-split" && i+2<argc) {
            split_model=argv[++i];
            const auto ratio=fs::path(argv[++i]).string();
            const auto [end,ec]=std::from_chars(ratio.data(),ratio.data()+ratio.size(),split_ratio);
            if(ec!=std::errc{} || end!=ratio.data()+ratio.size() || !valid_split_ratio(split_ratio))
                throw std::invalid_argument("--record-split expects a ratio in [0.20, 0.50]");
        }
        else if(flag==L"--cache-dir" && i+1<argc) dir=argv[++i];
        else if(flag==L"--model" && i+1<argc) model=argv[++i];
        else throw std::invalid_argument("invalid arguments");
    }
    if(quick && device<0) all=true;
    if(!all && device<0) { usage(); return 2; }
    if(quick && !model.empty()) throw std::invalid_argument("--quick does not combine with --model");
    if(dir.empty()) {
        wchar_t base[32768]{};
        size_t length{};
        auto error=_wgetenv_s(&length,base,32768,L"LOCALAPPDATA");
        if(error || !length) throw std::runtime_error("specify --cache-dir");
        dir=fs::path(base)/"mofu"/"profiles";
    }
    const auto host=hardware();
    std::vector<const GpuInfo*> selected;
    for(const auto& gpu:host.gpus)
        if(all || gpu.hip_ordinal==device) selected.push_back(&gpu);
    if(selected.empty()) throw std::runtime_error("no selected RDNA4 gfx1200/1201 devices");
    std::sort(selected.begin(),selected.end(),[](const auto* a,const auto* b) { return a->pci_bus<b->pci_bus; });

    const auto build=calibration_build_id();
    const auto key=calibration_key_v3(host,build);
    if(!split_model.empty()) {
        if(!all || selected.size()!=2 || force || quick || !model.empty())
            throw std::invalid_argument("--record-split needs exactly two visible RDNA4 GPUs and --all-devices");
        const auto weights=inspect(split_model);
        const auto family=identify(weights.model);
        if(family!="muse-glimmer-30b" && family!="generic-dense")
            throw std::invalid_argument("--record-split requires Muse or generic dense TP2");
        const auto order=recommended_gpu_order(host);
        if(selected.front()->hip_ordinal==order.front()) std::swap(selected[0],selected[1]);
        const ModelSplitRecord record{model_fingerprint(weights),selected[0]->pci_bus,selected[1]->pci_bus,split_ratio};
        fs::create_directories(dir);
        if(!write_model_split(dir,key,record)) throw std::runtime_error("cannot write verified split cache");
        std::cout<<"model_hash="<<record.model_hash<<" calibration_key="<<key<<" ratio_small="<<split_ratio<<'\n';
        return 0;
    }
    auto scope=all?std::string("all"):selected.front()->pci_bus;
    std::replace(scope.begin(),scope.end(),':','-');
    const auto full_path=dir/(key+"-"+scope+".profile");
    const auto path=quick?dir/(key+"-"+scope+"-quick.profile"):full_path;
    CalibrationProfile result{};
    const auto read=[&](const fs::path& candidate) {
        return read_calibration_v3(candidate,key,result) &&
            std::all_of(result.cpu.begin(),result.cpu.end(),[&](const auto& r) { return r.threads<=host.threads; }) &&
            result.gpu.size()==selected.size() &&
            std::equal(result.gpu.begin(),result.gpu.end(),selected.begin(),
                       [](const auto& r,const auto* gpu) { return r.pci_bus==gpu->pci_bus; });
    };
    const bool hit=!force && !key.empty() && (read(full_path) || (quick && read(path)));
    if(!hit || !model.empty()) {
        if(host.available_ram<1024*MiB || (host.commit_limit && host.available_commit<1024*MiB))
            throw std::runtime_error("insufficient host calibration headroom");
        for(const auto* gpu:selected)
            if(gpu_budget(*gpu,0)<(quick?128:768)*MiB)
                throw std::runtime_error("insufficient calibration headroom on "+gpu->name);
    }
    if(!hit) result=benchmark_cpu_v3(host.threads,quick);
    for(const auto* gpu:selected) {
        if(!hit || !model.empty()) check(hipSetDevice(gpu->hip_ordinal));
        if(!hit) result.gpu.push_back(benchmark_gpu_v3(gpu->pci_bus,quick));
        if(!model.empty()) {
            std::cout<<"model_probe_device="<<gpu->hip_ordinal<<'\n';
            model_probe(model);
        }
    }
    if(!hit && !key.empty()) {
        fs::create_directories(dir);
        if(!write_calibration_v3(path,key,result)) throw std::runtime_error("cannot write calibration v3 cache");
    }
    if(quiet) return 0;
    std::cout<<"schema=rdna4-calibration-v3 build="<<build<<" profile="<<key
             <<" cache="<<(hit?"hit":key.empty()?"disabled":"measured")
             <<" level="<<(result.quick?"quick":"full")<<" logical_cores="<<host.threads
             <<" physical_cores="<<host.topo.physical<<" p_cores="<<host.topo.p_cores<<" e_cores="<<host.topo.e_cores
             <<" ram_read_GBs="<<result.ram_gbs<<'\n';
    constexpr std::array isa{"scalar","avx2","avx-vnni","avx512"};
    constexpr std::array formats{"q2_0","iq2_xxs","iq2_xs","iq3_xxs","iq3_s","iq4_nl","q4_k","q6_k"};
    for(const auto& c:result.cpu) {
        std::cout<<"cpu_isa="<<isa[unsigned(c.isa)]<<" threads="<<c.threads;
        for(std::size_t i=0;i<formats.size();++i) if(c.expert_gbs[i]>0) std::cout<<' '<<formats[i]<<"_GBs="<<c.expert_gbs[i];
        std::cout<<'\n';
    }
    for(std::size_t i=0;i<selected.size();++i) {
        const auto& g=result.gpu[i];
        const auto& gpu=*selected[i];
        std::cout<<"device="<<gpu.hip_ordinal<<" name=\""<<gpu.name<<"\" arch="<<gpu.arch<<" pci="<<g.pci_bus
                 <<" free_mib="<<gpu.vram_free/MiB<<" wddm_known="<<gpu.wddm_known
                 <<" wddm_budget_mib="<<gpu.wddm_budget/MiB<<" H2D_GBs="<<g.h2d_gbs<<" D2H_GBs="<<g.d2h_gbs
                 <<" D2D_RW_GBs="<<g.copy_gbs<<" fp16_gemv_GBs="<<g.gemv_f16_gbs
                 <<" q4k_gemv_GBs="<<g.gemv_q4k_gbs<<" q8_gemv_GBs="<<g.gemv_q8_gbs<<'\n';
    }
    if(key.empty()) std::cerr<<"calibration cache disabled: hardware or build identity unavailable\n";
    std::cout<<"elapsed_s="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"error: "<<e.what()<<'\n';
    return 1;
}
