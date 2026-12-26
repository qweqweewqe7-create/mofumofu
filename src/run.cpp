#include <rdna4/engine.hpp>
#include <rdna4/address_space.hpp>
#include <rdna4/calibration_v3.hpp>
#include <rdna4/generation.hpp>
#include <rdna4/ngram_drafter.hpp>
#include <rdna4/server.hpp>
#include <rdna4/speculative.hpp>
#include <rdna4/vision.hpp>
#include <hip/hip_runtime_api.h>
#include <charconv>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#include <process.h>
#endif
// Upper bound accepted by --ctx. The model may allow less, and the planner decides whether a context actually fits.
static constexpr unsigned max_cli_context=rdna4::longest_context;

#ifndef MOFU_VERSION_STRING
#define MOFU_VERSION_STRING "0.2.0"
#endif
using namespace rdna4;
namespace fs=std::filesystem;

static unsigned number(const wchar_t* str) {
    auto s=fs::path(str).string();
    unsigned n{};
    auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),n);
    if(e!=std::errc{} || p!=s.data()+s.size() || n>INT32_MAX)
        throw std::invalid_argument("invalid number");
    return n;
}
static bool is_number(const wchar_t* str) {
    return *str && std::all_of(str,str+std::wcslen(str),[](wchar_t c){return c>=L'0' && c<=L'9';});
}

static std::string utf8_arg(std::wstring_view wide) {
    if(wide.empty()) return {};
    if(wide.size()>INT_MAX) throw std::invalid_argument("UTF-16 input is too long");
    const auto length=static_cast<int>(wide.size());
    const auto n=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,wide.data(),length,nullptr,0,nullptr,nullptr);
    if(!n) throw std::invalid_argument("invalid UTF-16 input");
    std::string text(n,'\0');
    if(!WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,wide.data(),length,text.data(),n,nullptr,nullptr))
        throw std::invalid_argument("invalid UTF-16 input");
    return text;
}
template<class T>
static T numeric_arg(std::wstring_view wide) {
    const auto text=utf8_arg(wide);
    T value{};
    const auto [end,error]=std::from_chars(text.data(),text.data()+text.size(),value);
    if(error!=std::errc{} || end!=text.data()+text.size()) throw std::invalid_argument("invalid number");
    return value;
}

static std::optional<unsigned> env_number(const wchar_t* key) {
    const auto* value=_wgetenv(key);
    return value && *value ? std::optional{number(value)} : std::nullopt;
}

struct Device {
    int id;
    std::string role,name,arch;
    std::size_t free_mib,total_mib;
    std::optional<std::size_t> loaded_free_mib{},end_free_mib{};
};
static Device describe(int id,const char* role,std::ostream& log) {
    hipDeviceProp_t p{};
    if(hipGetDeviceProperties(&p,id)!=hipSuccess || hipSetDevice(id)!=hipSuccess)
        throw std::runtime_error("invalid device");
    auto arch=std::string_view(p.gcnArchName);
    if(!arch.starts_with("gfx1201") && !arch.starts_with("gfx1200")) throw std::runtime_error("requires RDNA4");
    size_t free=0,total=0;
    if(hipMemGetInfo(&free,&total)!=hipSuccess) throw std::runtime_error("cannot query VRAM");
    log<<"device="<<id<<" "<<p.name<<" free_mib="<<free/MiB<<std::endl;
    return {id,role,p.name,std::string(arch.substr(0,arch.find(':'))),free/MiB,total/MiB};
}

static void sample_vram(std::vector<Device>& devices, std::optional<std::size_t> Device::* field) {
    int previous=-1;
    if(hipGetDevice(&previous)!=hipSuccess) return;
    for(auto& device:devices) {
        std::size_t free=0,total=0;
        if(hipSetDevice(device.id)==hipSuccess && hipMemGetInfo(&free,&total)==hipSuccess)
            device.*field=free/MiB;
    }
    (void)hipSetDevice(previous);
}

// Process memory counters. Sampled only outside the timed regions.
struct Mem { std::uint64_t faults{},ws{},peak_ws{},priv{}; };
static Mem mem_sample() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX c{};
    c.cb=sizeof(c);
    if(K32GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c),sizeof(c)))
        return {c.PageFaultCount,c.WorkingSetSize,c.PeakWorkingSetSize,c.PrivateUsage};
#endif
    return {};
}
static double mib(std::uint64_t b) { return double(b)/double(MiB); }

struct Stats { std::size_t n{}; double mean{},min{},p50{},p95{},max{},tok_s{}; };
static double pct(const std::vector<double>& s,double q) {   // linear interpolation, s sorted
    double x=q*double(s.size()-1);
    auto i=std::size_t(x);
    return i+1<s.size()?s[i]+(s[i+1]-s[i])*(x-double(i)):s[i];
}
static Stats stats(std::vector<double> ms) {
    Stats r;
    if(ms.empty()) return r;
    std::sort(ms.begin(),ms.end());
    double sum=0;
    for(double v:ms) sum+=v;
    r.n=ms.size(), r.mean=sum/double(ms.size()), r.min=ms.front(), r.max=ms.back();
    r.p50=pct(ms,0.50), r.p95=pct(ms,0.95), r.tok_s=1000.0*double(ms.size())/sum;
    return r;
}

static std::string jstr(std::string_view s) {
    std::string o="\"";
    for(unsigned char c:s) {
        if(c=='"' || c=='\\') {o+='\\';o+=char(c);}
        else if(c<0x20) {char b[8];std::snprintf(b,sizeof b,"\\u%04x",c);o+=b;}
        else o+=char(c);
    }
    return o+"\"";
}
static std::string path_text(const fs::path& p) {
    const auto u8=p.u8string();
    return {u8.begin(),u8.end()};
}

static fs::path executable_path() {
    wchar_t exe[32768];
    const auto n=GetModuleFileNameW(nullptr,exe,32768);
    return n && n<std::size(exe)?fs::path(std::wstring_view(exe,n)):fs::path{};
}

struct CalibrationLookup {
    fs::path calibrator, directory;
    std::string key;
    CalibrationProfile profile;
    std::string_view status(const HardwareProfile& h) const {
        if(profile.cpu.empty()) return "miss";
        return profile.quick || profile.gpu.size()<h.gpus.size()?"partial":"hit";
    }
};

static CalibrationProfile read_planner_calibration(const HardwareProfile& h, const CalibrationLookup& cache) {
    if(cache.key.empty() || cache.directory.empty()) return {};
    const auto& key=cache.key;
    const auto& dir=cache.directory;
    CalibrationProfile result;
    const auto matches=[&](const CalibrationProfile& candidate) {
        return std::all_of(candidate.cpu.begin(),candidate.cpu.end(),
                           [&](const auto& row){return row.threads<=h.threads;});
    };
    const auto all_matches=[&](const fs::path& path) {
        return read_calibration_v3(path,key,result) && matches(result) &&
       result.gpu.size()==h.gpus.size() &&
       std::all_of(h.gpus.begin(),h.gpus.end(),[&](const auto& gpu) {
           return std::any_of(result.gpu.begin(),result.gpu.end(),
                              [&](const auto& rate){return rate.pci_bus==gpu.pci_bus;});
       });
    };
    if(all_matches(dir/(key+"-all.profile"))) return result;
    result={};
    for(const auto& gpu:h.gpus) {
        auto scope=gpu.pci_bus;
        std::replace(scope.begin(),scope.end(),':','-');
        CalibrationProfile single;
        if(!read_calibration_v3(dir/(key+"-"+scope+".profile"),key,single) || !matches(single) ||
           single.gpu.size()!=1 || single.gpu.front().pci_bus!=gpu.pci_bus) continue;
        if(result.gpu.empty()) {
            result.cpu=std::move(single.cpu);
            result.ram_gbs=single.ram_gbs;
        }
        result.gpu.push_back(std::move(single.gpu.front()));
    }
    if(result.gpu.size()==h.gpus.size() && !result.cpu.empty()) return result;
    const auto full=result;
    if(all_matches(dir/(key+"-all-quick.profile"))) {
        if(!full.cpu.empty()) result.cpu=full.cpu;
        for(auto& row:result.gpu)
            if(const auto match=std::ranges::find(full.gpu,row.pci_bus,&GpuRate::pci_bus);match!=full.gpu.end())
                row=*match;
        return result;
    }
    result=full;
    for(const auto& gpu:h.gpus) {
        if(std::ranges::find(result.gpu,gpu.pci_bus,&GpuRate::pci_bus)!=result.gpu.end()) continue;
        auto scope=gpu.pci_bus;
        std::replace(scope.begin(),scope.end(),':','-');
        CalibrationProfile single;
        if(!read_calibration_v3(dir/(key+"-"+scope+"-quick.profile"),key,single) || !matches(single) ||
           single.gpu.size()!=1 || single.gpu.front().pci_bus!=gpu.pci_bus) continue;
        if(result.cpu.empty()) {
            result.cpu=std::move(single.cpu);
            result.ram_gbs=single.ram_gbs;
        }
        result.quick=true;
        result.gpu.push_back(std::move(single.gpu.front()));
    }
    return result;
}

static CalibrationLookup lookup_calibration(const HardwareProfile& h, bool measure_if_missing=false) {
    CalibrationLookup result;
    const auto exe=executable_path();
    if(exe.empty()) return result;
    result.calibrator=exe.parent_path()/L"mofu-calibrate.exe";
    result.key=calibration_key_v3(h,file_hash(result.calibrator));
    if(const auto* appdata=_wgetenv(L"LOCALAPPDATA");appdata && *appdata)
        result.directory=fs::path(appdata)/"mofu"/"profiles";
    result.profile=read_planner_calibration(h,result);
    if(measure_if_missing && result.profile.cpu.empty() && !result.key.empty() && !result.directory.empty() &&
       !h.gpus.empty()) {
        const auto* calibrator=result.calibrator.c_str();
        const auto status=_wspawnl(_P_WAIT,calibrator,L"mofu-calibrate.exe",L"--all-devices",L"--quick",L"--quiet",
                                  static_cast<const wchar_t*>(nullptr));
        if(status==0) result.profile=read_planner_calibration(h,result);
        else std::cerr<<"note: quick calibration unavailable; using hardware defaults\n";
    }
    return result;
}

static int doctor(bool json) {
    const auto h=hardware();
    const auto lookup=lookup_calibration(h);
    const auto& calibration=lookup.profile;
    const auto order=recommended_gpu_order(h,&calibration);
    const auto primary=order.empty()?-1:order.front();
    const auto secondary=order.size()<2?-1:order[1];
    const auto cache=lookup.status(h);
    const auto regs=rdna4::detail::cpuid(0,0);
    const std::array vendor_words{regs.b,regs.d,regs.c};
    std::string vendor(reinterpret_cast<const char*>(vendor_words.data()),12);
    if(const auto end=vendor.find('\0');end!=vendor.npos) vendor.resize(end);
    std::ostringstream signature;
    signature<<"0x"<<std::hex<<std::setw(8)<<std::setfill('0')
             <<(regs.a?rdna4::detail::cpuid(1,0).a:0);
    auto& out=std::cout;
    out<<std::boolalpha;
    if(json) {
        out<<"{\"cpu\":{\"vendor\":"<<jstr(vendor)<<",\"signature\":"<<jstr(signature.str())
           <<",\"threads\":"<<h.threads<<",\"avx2\":"<<h.cpu.avx2<<",\"avx_vnni\":"<<h.cpu.avx_vnni
           <<",\"avx512\":"<<h.cpu.avx512f<<"},\"memory\":{\"installed_ram\":"<<h.installed_ram
           <<",\"physical_total\":"<<h.total_ram<<",\"physical_available\":"<<h.available_ram
           <<",\"commit_limit\":"<<h.commit_limit<<",\"commit_available\":"<<h.available_commit
           <<"},\"calibration_v3\":{\"status\":"<<jstr(cache)<<",\"gpu_profiles\":"<<calibration.gpu.size()
           <<"},\"recommended\":{\"primary\":"<<primary<<",\"secondary\":"<<secondary<<"},\"gpus\":[";
    } else {
        out<<"CPU "<<vendor<<" "<<signature.str()<<" | "<<h.threads<<" threads"
           <<" | AVX2="<<h.cpu.avx2<<" AVX-VNNI="<<h.cpu.avx_vnni<<" AVX-512="<<h.cpu.avx512f<<'\n'
           <<"Physical RAM "<<h.available_ram/MiB<<" / "<<h.total_ram/MiB<<" MiB available";
        if(h.installed_ram) out<<" ("<<h.installed_ram/MiB<<" MiB installed)";
        out<<"\nCommit "<<h.available_commit/MiB<<" / "<<h.commit_limit/MiB<<" MiB available\n"
           <<"Calibration v3 cache "<<cache<<" ("<<calibration.gpu.size()<<" GPU profiles)\n";
    }
    bool first=true;
    for(const auto id:order) {
        const auto& g=*std::find_if(h.gpus.begin(),h.gpus.end(),[id](const auto& x){return x.hip_ordinal==id;});
        const auto pin=wddm_pin_budget(h,g);
        const auto display=g.display_known?(g.drives_display?"true":"false"):"unknown";
        if(json) {
            out<<(first?"":",")<<"{\"hip_ordinal\":"<<g.hip_ordinal<<",\"name\":"<<jstr(g.name)
               <<",\"arch\":"<<jstr(g.arch)<<",\"pci_bdf\":"<<jstr(g.pci_bus)
               <<",\"vram_free\":"<<g.vram_free<<",\"vram_total\":"<<g.vram_total
               <<",\"drives_display\":"<<(g.display_known?display:"null")
               <<",\"wddm_non_local_known\":"<<g.wddm_shared_known
               <<",\"wddm_non_local_budget\":"<<g.wddm_shared_budget
               <<",\"wddm_non_local_usage\":"<<g.wddm_shared_usage
               <<",\"wddm_pin_budget\":"<<pin<<'}';
        } else {
            out<<"HIP "<<id<<" "<<g.name<<" ("<<g.arch<<", "<<g.pci_bus<<") | VRAM "
               <<g.vram_free/MiB<<" / "<<g.vram_total/MiB<<" MiB free | display="<<display
               <<" | WDDM NON_LOCAL pin budget "<<pin/MiB<<" MiB"
               <<(g.wddm_shared_known?"":" (estimated)")<<'\n';
        }
        first=false;
    }
    if(json) out<<"]}\n";
    else if(order.empty()) out<<"No visible RDNA4 GPU.\n";
    else out<<"Recommended primary="<<primary<<" secondary="<<secondary<<'\n';
    return 0;
}

static std::string jplan(const PlacementPlan& p, const HardwareProfile& h, bool calibrated, double calibration_ms) {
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
     <<",\"calibration_lookup_ms\":"<<calibration_ms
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
        j<<"{\"mode\":"<<jstr(m->hybrid?"hybrid":"resident")<<",\"gpu\":"<<m->gpu<<",\"max_ctx\":"<<m->max_ctx
         <<",\"max_batch\":"<<m->max_batch<<",\"resident_experts\":"<<m->resident_experts
         <<",\"total_experts\":"<<m->total_experts<<",\"vram_budget\":"<<m->vram_budget
         <<",\"expert_vram_bytes\":"<<m->expert_vram_bytes<<",\"expert_host_bytes\":"<<m->expert_host_bytes<<'}';
    } else if (const auto* q=std::get_if<Qwen4ExpPlan>(&p.backend)) {
        j<<"{\"mode\":"<<jstr(q->second_gpu<0?"single":"dual")<<",\"gpu\":"<<q->gpu<<",\"second_gpu\":"<<q->second_gpu
         <<",\"second_expert_bytes\":"<<q->second_expert_bytes<<",\"context\":"<<q->context<<",\"prefill_chunk\":"<<q->prefill_chunk
         <<",\"expert_cache_bytes\":"<<q->expert_cache_bytes<<",\"host_pinned_bytes\":"<<q->host_pinned_bytes
         <<",\"host_arena_bytes\":"<<q->host_arena_bytes<<",\"vram_reserve_bytes\":"<<q->vram_reserve_bytes
         <<",\"kv_q8\":"<<(q->kv_q8?"true":"false")<<'}';
    } else if (const auto* m=std::get_if<MusePlan>(&p.backend)) {
        j<<"{\"mode\":"<<jstr(m->tp2?"tp2":"single")<<",\"dev_small\":"<<m->dev_small
         <<",\"dev_large\":"<<m->dev_large<<",\"max_ctx\":"<<m->max_ctx<<",\"max_batch\":"<<m->max_batch
         <<",\"ratio_small\":"<<m->ratio_small
         <<",\"vram_reserve_large\":"<<m->vram_reserve_large
         <<",\"vram_reserve_small\":"<<m->vram_reserve_small<<'}';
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
    } else j<<"null";
    j<<",\"rationale\":[";
    for(std::size_t i=0;i<p.rationale.size();++i) j<<(i?",":"")<<jstr(p.rationale[i]);
    j<<"]}\n";
    return j.str();
}

static void write_json(const fs::path& path, const std::string& data) {
    std::ofstream out(path,std::ios::binary);
    out<<data;
    out.close();
    if(!out) throw std::runtime_error("JSON write failed");
}
static std::string jnum(double v,int prec=4) {
    if(!std::isfinite(v)) return "null";
    char b[64];
    std::snprintf(b,sizeof b,"%.*f",prec,v);
    return b;
}
static std::string jstats(const Stats& s) {
    if(!s.n) return "null";
    std::ostringstream o;
    o<<"{\"n\":"<<s.n<<",\"mean_ms\":"<<jnum(s.mean)<<",\"min_ms\":"<<jnum(s.min)<<",\"p50_ms\":"<<jnum(s.p50)
     <<",\"p95_ms\":"<<jnum(s.p95)<<",\"max_ms\":"<<jnum(s.max)<<",\"tok_s\":"<<jnum(s.tok_s,3)<<"}";
    return o.str();
}

struct Provenance {
    std::string exe_hash, model_hash, calibration_key;
    std::string_view calibration_status="miss";
    PlacementPlan split;
};

template<class T>
static void jnumeric_array(std::ostream& j, const std::vector<T>& values) {
    j<<'[';
    for(std::size_t i=0;i<values.size();++i) j<<(i?",":"")<<values[i];
    j<<']';
}

static void jprovenance(std::ostream& j, const Provenance& p) {
    j<<"\"version\":"<<jstr(MOFU_VERSION_STRING)<<",\"exe_hash\":"<<jstr(p.exe_hash)
     <<",\"model_hash\":"<<jstr(p.model_hash)<<",\"calibration_key\":"<<jstr(p.calibration_key)
     <<",\"calibration_status\":"<<jstr(p.calibration_status)<<",\"split\":"<<std::boolalpha;
    if(const auto* m=std::get_if<MusePlan>(&p.split.backend))
        j<<"{\"tp2\":"<<m->tp2<<",\"ratio_small\":"<<jnum(m->ratio_small,12)<<'}';
    else if(const auto* g=std::get_if<GenericDensePlan>(&p.split.backend))
        j<<"{\"tp2\":"<<g->tp2<<",\"ratio_small\":"<<jnum(g->ratio_small,12)
         <<",\"host_embd\":"<<g->host_embd<<'}';
    else if(const auto* g=std::get_if<GemmaPlan>(&p.split.backend))
        j<<"{\"mode\":"<<jstr(g->mode==GemmaPlan::Tp2?"tp2":"single")
         <<",\"ff0_blocks\":"<<g->ff0_blocks<<",\"vocab0\":"<<g->vocab0
         <<",\"swa_kv0\":"<<g->swa_kv0<<",\"glb_kv0\":"<<g->glb_kv0<<'}';
    else if(const auto* m=std::get_if<GemmaMoePlan>(&p.split.backend))
        j<<"{\"hybrid\":"<<m->hybrid<<",\"resident_experts\":"<<m->resident_experts
         <<",\"total_experts\":"<<m->total_experts<<'}';
    else if(const auto* n=std::get_if<NemoChonkPlan>(&p.split.backend)) {
        j<<"{\"gpu_ids\":";
        jnumeric_array(j,n->gpu_ids);
        j<<",\"expert_cache_primary\":"<<n->expert_cache_primary
         <<",\"expert_cache_secondary\":"<<n->expert_cache_secondary
         <<",\"expert_pin_bytes\":"<<n->expert_pin_bytes<<'}';
    } else if(const auto* d=std::get_if<DeepSeekPlan>(&p.split.backend)) {
        j<<"{\"dual_mode\":"<<d->dual_mode<<",\"reserve_mb\":";
        jnumeric_array(j,d->reserve_mb);
        j<<",\"ram_tier_bytes\":"<<(d->ram_tier_bytes?std::to_string(*d->ram_tier_bytes):"null")<<'}';
    } else if(const auto* q=std::get_if<Qwen4ExpPlan>(&p.split.backend))
        j<<"{\"expert_cache_bytes\":"<<q->expert_cache_bytes
         <<",\"host_arena_bytes\":"<<q->host_arena_bytes<<'}';
    else j<<"null";
}

static void jtelemetry(std::ostream& j, const SpeculativeTelemetry& t) {
    j<<",\"draft_tokens\":"<<t.draft_tokens<<",\"accepted_draft_tokens\":"<<t.accepted_draft_tokens
     <<",\"verify_rounds\":"<<t.verify_rounds<<",\"acceptance_rate\":"<<jnum(t.acceptance_rate)
     <<",\"tokens_per_verify\":"<<jnum(t.tokens_per_verify)<<",\"draft_ms\":"<<jnum(t.draft_ms)
     <<",\"verify_ms\":"<<jnum(t.verify_ms)<<",\"ttft_ms\":"<<jnum(t.ttft_ms)
     <<",\"p95_ms\":"<<jnum(t.p95_ms)<<",\"extra_vram_bytes\":"<<t.extra_vram_bytes;
}

// Environment variables that change backend behavior. Recorded so runs are comparable.
static std::vector<std::pair<std::string,std::string>> tuning_env() {
    std::vector<std::pair<std::string,std::string>> out;
#ifdef _WIN32
    if(auto* block=GetEnvironmentStringsA()) {
        for(const char* p=block;*p;p+=std::strlen(p)+1) {
            std::string_view kv=p;
            auto eq=kv.find('=');
            if(eq==0 || eq==std::string_view::npos) continue;
            auto k=kv.substr(0,eq);
            if(k.starts_with("DSV41_") || k.starts_with("G4_") || k.starts_with("MOFU_") ||
               k=="HIP_VISIBLE_DEVICES" || k=="GPU_MAX_HW_QUEUES")
                out.emplace_back(std::string(k),std::string(kv.substr(eq+1)));
        }
        FreeEnvironmentStringsA(block);
    }
#endif
    std::sort(out.begin(),out.end());
    return out;
}

static std::vector<int32_t> read_tokens(const fs::path& file) {
    std::ifstream in(file);
    if(!in) throw std::runtime_error("cannot read tokens file");
    std::vector<int32_t> ids;
    std::string tok;
    while(in>>tok) {
        std::replace(tok.begin(),tok.end(),',',' ');
        std::istringstream parts(tok);
        long long v;
        while(parts>>v) {
            if(v<0 || v>INT32_MAX) throw std::invalid_argument("tokens file holds an invalid ID");
            ids.push_back(int32_t(v));
        }
        if(!parts.eof()) throw std::invalid_argument("tokens file holds a non-numeric entry");
    }
    return ids;
}

static const char* name(ResetMode m) { return m==ResetMode::Full?"full":"kv"; }
static const char* name(Placement p) { return p==Placement::Async?"async":p==Placement::Epoch?"epoch":"frozen"; }

struct StepRec { double ms; int32_t top1; float score; std::int64_t pf; double ws_mib; };
struct PassRec : SpeculativeTelemetry {
    std::vector<StepRec> steps;
    int first_mismatch=-1;
    std::uint64_t pf_total{};
    unsigned draft_steps{};
    bool prefill_identical=true;
};

static bool read_chat_line(std::string& line) {
    const auto input=GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode{};
    if(!GetConsoleMode(input,&mode)) {
        if(!std::getline(std::cin,line)) return false;
        if(!line.empty() && line.back()=='\r') line.pop_back();
        return true;
    }
    std::wstring wide;
    wchar_t chunk[512];
    DWORD count{};
    while(ReadConsoleW(input,chunk,static_cast<DWORD>(std::size(chunk)),&count,nullptr) && count) {
        wide.append(chunk,count);
        if(wide.back()==L'\n') break;
    }
    if(wide.empty() || wide.front()==L'\x1a') return false;
    while(!wide.empty() && (wide.back()==L'\r' || wide.back()==L'\n')) wide.pop_back();
    line=utf8_arg(wide);
    return true;
}

static void set_text_prompt(GenerationRequest& request, const Tokenizer& tokenizer, std::span<const ChatMessage> messages,
                            bool raw) {
    if(!raw) {
        const auto text=format_chat(tokenizer,messages);
        request.prompt_tokens=tokenizer.encode_prompt(text);
        request.reply_header=reply_header_tokens(tokenizer,messages,text,request.prompt_tokens);
        return;
    }
    std::string joined;
    for(const auto& message:messages) {
        if(!joined.empty()) joined+='\n';
        joined+=message.content;
    }
    request.prompt_tokens=tokenizer.encode_prompt(joined);
}

static int text_console(Session& session, SpeculativeSession* spec, const Tokenizer& tokenizer, GenerationRequest request,
                        std::vector<ChatMessage> messages, bool chat, bool raw, const fs::path& json_out,
                        const Provenance& provenance) {
    const auto base=(!messages.empty() && messages.front().role=="system")?std::size_t{1}:0;
    unsigned pass=0;
    const auto respond=[&] {
        const auto before=json_out.empty()?Mem{}:mem_sample();
        auto result=generate(session,tokenizer,request,[](std::string_view piece){std::cout<<piece<<std::flush;},
                             nullptr,spec);
        std::cout<<'\n'<<std::flush;
        const auto rate=[](std::size_t n,double ms){return ms>0?1000.0*n/ms:0;};
        const auto pp=rate(result.prefilled_prompt_tokens,result.prompt_ms), tg=rate(result.decode_count,result.decode_ms);
        std::cerr<<"PP "<<jnum(pp,2)<<" tok/s | TG "<<jnum(tg,2)<<" tok/s | "<<result.finish_reason;
        if(result.reused_prompt_tokens)
            std::cerr<<" | reused="<<result.reused_prompt_tokens<<" prefilled="<<result.prefilled_prompt_tokens;
        if(result.draft_steps)
            std::cerr<<" | draft_steps="<<result.draft_steps<<" accepted_draft_tokens="<<result.accepted_draft_tokens;
        std::cerr<<'\n';
        if(!json_out.empty()) {
            const auto after=mem_sample();
            const auto pf_total=std::max<std::int64_t>(std::int64_t(after.faults)-std::int64_t(before.faults),0);
            std::ostringstream j;
            j<<'{';
            jprovenance(j,provenance);
            j<<",\"pass\":"<<pass<<",\"state\":"<<jstr(pass==0 && pf_total>1024?"cold":"warm")
             <<",\"pf_total\":"<<pf_total<<",\"text\":"<<jstr(result.text)<<",\"finish_reason\":"<<jstr(result.finish_reason)
             <<",\"prompt_count\":"<<result.prompt_count<<",\"decode_count\":"<<result.decode_count
             <<",\"reused_prompt_tokens\":"<<result.reused_prompt_tokens
             <<",\"prefilled_prompt_tokens\":"<<result.prefilled_prompt_tokens
             <<",\"prompt_ms\":"<<jnum(result.prompt_ms)<<",\"decode_ms\":"<<jnum(result.decode_ms)
             <<",\"prompt_tok_s\":"<<jnum(pp)<<",\"decode_tok_s\":"<<jnum(tg)
             <<",\"generated_tokens\":"<<result.generated_tokens
             <<",\"draft_steps\":"<<result.draft_steps;
            jtelemetry(j,result);
            j<<",\"generated\":[";
            for(std::size_t i=0;i<result.tokens.size();++i) j<<(i?",":"")<<result.tokens[i];
            j<<"]}\n";
            write_json(json_out,j.str());
        }
        ++pass;
        if(chat) messages.push_back({"assistant",std::move(result.text)});
    };
    if(messages.size()>base) respond();
    if(!chat) return 0;
    std::cerr<<"Chat commands: /reset, /exit, /quit\n";
    for(std::string line;;) {
        std::cerr<<"> "<<std::flush;
        if(!read_chat_line(line) || line=="/exit" || line=="/quit") break;
        if(line=="/reset") {
            if(spec) spec->reset();
            else session.reset();
            messages.resize(base);
            continue;
        }
        if(line.empty()) continue;
        messages.push_back({"user",std::move(line)});
        set_text_prompt(request,tokenizer,messages,raw);
        if(request.prompt_tokens.empty() || request.prompt_tokens.size()>=request.context) {
            std::cerr<<"Prompt leaves no room for a reply. Shorten the message or use /reset.\n";
            messages.pop_back();
            continue;
        }
        respond();
    }
    return 0;
}

static std::atomic<bool> stop_server{false};

static BOOL WINAPI handle_server_interrupt(DWORD event) {
    if(event!=CTRL_C_EVENT && event!=CTRL_BREAK_EVENT) return FALSE;
    stop_server.store(true,std::memory_order_relaxed);
    return TRUE;
}

// Browsers cannot open wildcard listen addresses; show the loopback form for those.
static std::string browse_url(const std::string& host, std::uint16_t port) {
    std::string shown=host;
    if(host.empty() || host=="0.0.0.0") shown="127.0.0.1";
    else if(host=="::" || host=="[::]") shown="[::1]";
    else if(host.find(':')!=std::string::npos && host.front()!='[') shown="["+host+"]";
    return "http://"+shown+":"+std::to_string(port)+"/";
}

static int serve_model(ServerOptions options, Session& session, SpeculativeSession* spec,
                       const Tokenizer& tokenizer, const fs::path& model, const InferenceOptions& inference) {
    const auto host=options.host;
    const bool open_to_network=options.api_key.empty() && host!="127.0.0.1" && host!="localhost" && host!="::1" && host!="[::1]";
    options.info.model_name=path_text(model.filename());
    options.info.context=inference.context;
    options.hardware_provider=[] { return hardware(); };
    Server server(std::move(options),session,tokenizer,path_text(model.filename()),inference.context,spec);
    stop_server=false;
    if(!SetConsoleCtrlHandler(handle_server_interrupt,TRUE))
        throw std::runtime_error("cannot install the server console control handler");
    struct Unregister {
        ~Unregister() { SetConsoleCtrlHandler(handle_server_interrupt,FALSE); }
    } unregister;
    server.start([device=inference.primary] {
        if(hipSetDevice(device)!=hipSuccess) throw std::runtime_error("cannot select the inference worker GPU");
    });
    std::cerr<<"Listening on "<<host<<':'<<server.port()<<" (Ctrl+C to stop)\n"
             <<"Web UI and dashboard: "<<browse_url(host,server.port())
             <<"  |  OpenAI API: "<<browse_url(host,server.port())<<"v1\n";
    if(open_to_network)
        std::cerr<<"Warning: listening beyond loopback without --api-key; anyone who can reach this port can run prompts.\n";
    while(!stop_server.load(std::memory_order_relaxed)) Sleep(100);
    server.stop();
    return 0;
}

static int mofu_main(int argc,wchar_t** argv) try {
    using Clock=std::chrono::steady_clock;
    if(argc>=2 && std::wstring_view(argv[1])==L"doctor") {
        const bool json=argc==3 && std::wstring_view(argv[2])==L"--json";
        if(argc!=2 && !json) throw std::invalid_argument("usage: mofu doctor [--json]");
        return doctor(json);
    }
    if(argc==2 && std::wstring_view(argv[1])==L"--version") {
        std::cout<<"mofu " MOFU_VERSION_STRING "\n";
        return 0;
    }
    const bool serve=argc>=2 && std::wstring_view(argv[1])==L"serve";
    if(argc<2 || std::wstring_view(argv[1])==L"--help" ||
       (serve && (argc==2 || (argc==3 && std::wstring_view(argv[2])==L"--help")))) {
        std::cout<<"mofu --version\n"
                   "mofu doctor [--json]\n"
                   "mofu serve FIRST.gguf [--host 127.0.0.1] [--port 8080] [--api-key KEY] [--allow-origin URL|*]\n"
                   "     [--ctx N] [--batch N] [--threads N] [--primary ID] [--secondary ID|-1]\n"
                   "     [--draft PATH] [--placement frozen|async|epoch] [--host-limit MIB]\n"
                   "     [--mmproj FILE] [--image-max-tokens N] [--vision-device ID]\n"
                   "mofu FIRST.gguf (-p TEXT | --chat [-p TEXT]) [-n N] [--system TEXT] [--no-chat-template]\n"
                   "     [--temp F] [--top-k N] [--top-p F] [--min-p F] [--repeat-penalty F] [--seed N]\n"
                   "mofu FIRST.gguf [--primary ID] [--secondary ID|-1] [--steps N] [--warmup N] [--ctx N]\n"
                   "     [--threads N] [--batch N] [--dump NEW_DIR] [--json OUT] [--repeat [N]]\n"
                   "     [--reset-mode kv|full] [--placement frozen|async|epoch]\n"
                   "     (--tokens ID ... | --tokens-file FILE)\n"
                   "mofu FIRST.gguf --plan-only [--primary ID] [--secondary ID|-1] [--json OUT]\n"
                   "  --plan-only        inspect headers and device budgets, print the plan, and exit\n"
                   "  --ctx N            session context in tokens, 1..1048576 (1M), above 262144 only if the model has it\n"
                   "  --host, --port     serve: listen address; open http://HOST:PORT/ for the web UI\n"
                   "  --api-key KEY      serve: require Authorization: Bearer KEY (also allows any browser origin)\n"
                   "  --allow-origin URL serve without a key: let pages from URL (http(s)://host[:port], or *)\n"
                   "                     call the API (repeatable); default: loopback pages and the web UI only\n"
                   "  --mmproj FILE      serve: read images with this encoder (Qwen4 35B, Qwen3.8 Flash Next,\n"
                   "                     Gemma 4 26B and 31B, Muse Glimmer, NemoChonk)\n"
                   "  --image-max-tokens N  tokens a large image may take (default 2048, Muse on one GPU 1024;\n"
                   "                     Gemma at most 1024 and --batch)\n"
                   "  --vision-device ID GPU that encodes images (default: the primary)\n"
                   "  -p, --prompt TEXT  submit a text prompt; with --chat, start with this message\n"
                   "  -n, --max-tokens N limit generated tokens in text/chat mode (default 256)\n"
                   "  --chat             interactive conversation; /reset clears turns, /exit or /quit exits\n"
                   "  --no-chat-template encode raw text without adding conversation markers\n"
                   "  --stop STR         stop text/chat at STR without displaying it (repeatable)\n"
                   "  --auto-plan       use the hardware plan at load (default); --no-plan uses manual settings\n"
                   "  --secondary ID|-1  second GPU, -1: none. Default: the plan decides. Qwen3.8 Flash Next uses\n"
                   "                     one only if you name it here\n"
                   "  --draft PATH       model drafter for Gemma 31B, Gemma 26B A4B, NemoChonk or\n"
                   "                     Qwen3.8 Flash Next (GGUF)\n"
                   "  --draft-lookup     prompt/history n-gram drafting with a batch-verify target\n"
                   "  --draft-topk N     GPU draft candidates (1-64, default 2); greedy uses rank 0\n"
                   "  --muse-split R     Muse/generic TP2 rank-0 share, 0.20..0.50 (overrides MOFU_MUSE_SPLIT)\n"
                   "  --skip-calibrate   skip a first-run quick calibration when the cache is missing\n"
                   "  --steps N          predictions: prefill + N-1 greedy decode steps per pass\n"
                   "  --warmup N         first N decode steps of each pass are excluded from statistics\n"
                   "  --repeat [N]       N extra passes (default 1) after reset; greedy IDs must match pass 0\n"
                   "  --json OUT         per-step latency, page faults and working set as JSON (no logits)\n"
                   "  --reset-mode       kv: clear KV/position; full: also restore placement state\n"
                   "  --placement        expert placement for DeepSeek (async, epoch, frozen) and NemoChonk (async, frozen)\n"
                   "  --host-limit MIB   plan for this much RAM (DeepSeek, Qwen 3.8 / 4, Gemma 26B A4B, NemoChonk)\n"
                   "  --vram-limit MIB   cap the planned GPU budget (Gemma 26B A4B hybrid CPU-expert mode)\n"
                   "  --force FILE       teacher forcing: decode step i feeds FILE's token i-1 instead of the greedy\n"
                   "                     prediction (parity against a reference continuation; top1 is still recorded)\n";
        return argc<2 || (serve && argc==2)?2:0;
    }
    const auto model_arg=serve?2:1;
    ServerOptions server_options;
    if (serve) {
        if (const auto* key = std::getenv("MOFU_API_KEY"); key && *key) server_options.api_key = key;
    }
    InferenceOptions o;
    o.primary=-1;
    fs::path dump,json_out,tokens_file,draft_path,force_file,mmproj;
    std::optional<unsigned> image_max_tokens,vision_device;
    bool explicit_secondary=false,plan_only=false,auto_plan=true,chat=false,raw=false,sampling_flags=false;
    bool draft_lookup=false,skip_calibrate=false;
    std::optional<std::string> prompt,system;
    std::optional<unsigned> max_tokens;
    GenerationRequest generation;
    std::optional<unsigned> threads;
    std::optional<Bytes> host_limit,vram_limit;
    std::optional<Placement> placement;
    std::optional<int> draft_topk;
    unsigned steps=1,warmup=0,extra_passes=0;
    bool explicit_steps=false;
    std::vector<int32_t> ids;
    for(int i=model_arg+1;i<argc;++i) {
        std::wstring_view k=argv[i];
        if(k==L"--plan-only") { plan_only=true; continue; }
        if(k==L"--draft-lookup") { draft_lookup=true; continue; }
        if(k==L"--skip-calibrate") { skip_calibrate=true; continue; }
        if(k==L"--chat") { chat=true; continue; }
        if(k==L"--no-chat-template") { raw=true; continue; }
        if(k==L"--auto-plan" || k==L"--no-plan") { auto_plan=k==L"--auto-plan"; continue; }
        if(k==L"--repeat") {
            extra_passes=(i+1<argc && is_number(argv[i+1]))?number(argv[++i]):1;
            continue;
        }
        if(++i>=argc) throw std::invalid_argument("missing argument");
        std::wstring_view v=argv[i];
        if(k==L"--tokens") {
            if(!is_number(argv[i])) throw std::invalid_argument("--tokens requires at least one ID");
            do { ids.push_back(int32_t(number(argv[i++]))); } while(i<argc && is_number(argv[i]));
            --i;
        } else if(k==L"--prompt" || k==L"-p") prompt=utf8_arg(v);
        else if(k==L"--system") system=utf8_arg(v);
        else if(k==L"--stop") {
            if(v.empty()) throw std::invalid_argument("--stop expects a non-empty string");
            generation.stop_strings.push_back(utf8_arg(v));
        }
        else if(k==L"--max-tokens" || k==L"-n") max_tokens=number(argv[i]);
        else if(k==L"--temp") { generation.sampler.temperature=numeric_arg<float>(v); sampling_flags=true; }
        else if(k==L"--top-k") { generation.sampler.top_k=number(argv[i]); sampling_flags=true; }
        else if(k==L"--top-p") { generation.sampler.top_p=numeric_arg<float>(v); sampling_flags=true; }
        else if(k==L"--min-p") { generation.sampler.min_p=numeric_arg<float>(v); sampling_flags=true; }
        else if(k==L"--repeat-penalty") { generation.sampler.repeat_penalty=numeric_arg<float>(v); sampling_flags=true; }
        else if(k==L"--seed") { generation.sampler.seed=numeric_arg<std::uint64_t>(v); sampling_flags=true; }
        else if(k==L"--dump") dump=argv[i];
        else if(k==L"--json") json_out=argv[i];
        else if(k==L"--tokens-file") tokens_file=argv[i];
        else if(k==L"--force") force_file=argv[i];
        else if(k==L"--draft") {
            if(v.empty()) throw std::invalid_argument("--draft expects a model path");
            draft_path=argv[i];
        }
        else if(k==L"--draft-topk") draft_topk=int(number(argv[i]));
        else if(k==L"--muse-split") o.dense_ratio_small=numeric_arg<double>(v);
        else if(serve && k==L"--host") {
            if(v.empty()) throw std::invalid_argument("--host expects a host name or address");
            server_options.host=utf8_arg(v);
        }
        else if(serve && k==L"--port") server_options.port=numeric_arg<std::uint16_t>(v);
        else if(serve && k==L"--api-key") {
            if(v.empty()) throw std::invalid_argument("--api-key expects a non-empty key");
            server_options.api_key=utf8_arg(v);
        }
        else if(serve && k==L"--allow-origin") {
            if(v.empty()) throw std::invalid_argument("--allow-origin expects an origin such as http://host:port or *");
            server_options.allowed_origins.push_back(utf8_arg(v));
            // Reject a malformed origin now rather than after the model has loaded.
            (void)normalize_allowed_origins({server_options.allowed_origins.back()});
        }
        else if(serve && k==L"--mmproj") {
            if(v.empty()) throw std::invalid_argument("--mmproj expects a GGUF file");
            mmproj=argv[i];
        }
        else if(serve && k==L"--image-max-tokens") image_max_tokens=number(argv[i]);
        else if(serve && k==L"--vision-device") vision_device=number(argv[i]);
        else if(k==L"--primary") o.primary=int(number(argv[i]));
        else if(k==L"--secondary") {o.secondary=v==L"-1"?-1:int(number(argv[i]));explicit_secondary=true;}
        else if(k==L"--steps") { steps=number(argv[i]); explicit_steps=true; }
        else if(k==L"--warmup") warmup=number(argv[i]);
        else if(k==L"--ctx") o.context=number(argv[i]);
        else if(k==L"--batch") {o.batch=number(argv[i]);o.explicit_batch=true;}
        else if(k==L"--threads") threads=number(argv[i]);
        else if(k==L"--host-limit") host_limit=Bytes{number(argv[i])}*MiB;
        else if(k==L"--vram-limit") vram_limit=Bytes{number(argv[i])}*MiB;
        else if(k==L"--reset-mode") {
            if(v==L"kv") o.reset_mode=ResetMode::Kv;
            else if(v==L"full") o.reset_mode=ResetMode::Full;
            else throw std::invalid_argument("--reset-mode expects kv or full");
        } else if(k==L"--placement") {
            if(v==L"frozen") placement=Placement::Frozen;
            else if(v==L"async") placement=Placement::Async;
            else if(v==L"epoch") placement=Placement::Epoch;
            else throw std::invalid_argument("--placement expects frozen, async or epoch");
        } else throw std::invalid_argument("unknown argument");
    }
    const bool text_mode=chat || prompt.has_value();
    if(serve && (text_mode || plan_only || !ids.empty() || !tokens_file.empty() || explicit_steps ||
                 !dump.empty() || !force_file.empty() || !json_out.empty() || warmup || extra_passes))
        throw std::invalid_argument("serve accepts model and server options");
    if(!plan_only && !text_mode && (max_tokens || raw || system || sampling_flags || !generation.stop_strings.empty()))
        throw std::invalid_argument("text options require --prompt or --chat");
    if(text_mode && (!ids.empty() || !tokens_file.empty()))
        throw std::invalid_argument("choose text prompts or token IDs");
    if(text_mode && (!dump.empty() || !force_file.empty() || warmup || extra_passes))
        throw std::invalid_argument("--dump, --force, --warmup and --repeat require token ID mode");
    if(max_tokens && explicit_steps) throw std::invalid_argument("choose --steps or --max-tokens");
    if(!tokens_file.empty()) {
        if(!ids.empty()) throw std::invalid_argument("use either --tokens or --tokens-file");
        ids=read_tokens(tokens_file);
    }
    std::vector<int32_t> forced;
    if(!force_file.empty()) {
        forced=read_tokens(force_file);
        if(forced.size()+1<steps) throw std::invalid_argument("--force needs at least steps-1 tokens");
    }
    if(!o.context || o.context>max_cli_context)
        throw std::invalid_argument("--ctx expects 1.."+std::to_string(max_cli_context)+" tokens");
    if(!o.batch || o.batch>4096 || (threads && (!*threads || *threads>128)))
        throw std::invalid_argument("invalid batch or thread count");
    if(draft_topk && (draft_path.empty() || *draft_topk<1 || *draft_topk>64))
        throw std::invalid_argument("--draft-topk expects 1-64 and requires --draft");
    if(!plan_only && !text_mode && !serve && (!steps || ids.empty() || ids.size()+steps-1>o.context))
        throw std::invalid_argument("specify token IDs and predictions within context");
    if(extra_passes>64) throw std::invalid_argument("--repeat accepts at most 64 passes");
    auto w=inspect(argv[model_arg]);
    auto family=identify(w.model);
    const bool gemma=family=="gemma4-31b";
    const bool deepseek=family=="deepseek-v4.1-flash";
    const bool qwen4exp=qwen4exp_family(family);
    const bool muse=family=="muse-glimmer-30b";
    const bool nemochonk=family=="nemochonk-nano-95b";
    const bool gemma_moe=family=="gemma4-26b-a4b";
    const bool generic=family=="generic-dense";
    if(!plan_only && !gemma && !deepseek && !qwen4exp && !gemma_moe && !muse && !nemochonk && !generic)
        throw std::runtime_error(unsupported_model(w.model));
    if(o.context>max_context(w)) throw std::invalid_argument(context_too_long(w,o.context));
    const auto* draft_env=qwen4exp?L"MOFU_QFN_DFLASH2":gemma_moe?L"MOFU_G4MOE_DRAFT":nemochonk?L"MOFU_NEMO_DRAFT":muse?L"MOFU_MUSE_DRAFT":nullptr;
    if(!draft_path.empty() && !gemma && !draft_env)
        throw std::invalid_argument("--draft requires Gemma 31B, Gemma 26B A4B, Muse, NemoChonk or Qwen3.8 Flash Next");
    if(draft_topk && !gemma) throw std::invalid_argument("--draft-topk applies to Gemma 31B MTP only");
    if(draft_env) {
        if(!draft_path.empty()) {
            if(_wputenv_s(draft_env,draft_path.c_str())) throw std::runtime_error("cannot set draft backend environment");
        } else if(const auto* value=_wgetenv(draft_env);value && *value) {
            if(!qwen4exp || std::wstring_view(value)!=L"0") draft_path=value;
        }
    }
    // The file of Qwen4 35B has its own draft layer. MOFU_QWEN4_DRAFT=0 leaves it out.
    const bool qwen4=family=="qwen4-35b-a3b";
    const auto* own_draft_env=_wgetenv(L"MOFU_QWEN4_DRAFT");
    const bool own_draft=qwen4 && w.model.nextn && (serve || text_mode) && !draft_lookup && draft_path.empty() &&
        !(own_draft_env && std::wstring_view(own_draft_env)==L"0");
    if(qwen4 && !own_draft && _wputenv_s(L"MOFU_QWEN4_DRAFT",L"0")) throw std::runtime_error("cannot set draft backend environment");
    const bool use_draft=!draft_path.empty() || own_draft;
    if(draft_lookup && (use_draft || !dump.empty()))
        throw std::invalid_argument("--draft-lookup cannot be combined with --draft or --dump");
    if(!forced.empty() && (use_draft || draft_lookup))
        throw std::invalid_argument("--force does not combine with speculative decoding");
    if(muse || generic) {
        if(!o.dense_ratio_small)
            if(const auto* ratio=_wgetenv(L"MOFU_MUSE_SPLIT");ratio && *ratio)
                o.dense_ratio_small=numeric_arg<double>(ratio);
    } else if(o.dense_ratio_small) throw std::invalid_argument("--muse-split applies to Muse and generic dense TP2");
    if(o.dense_ratio_small && !valid_split_ratio(*o.dense_ratio_small))
        throw std::invalid_argument("Muse/generic TP2 split expects a ratio in [0.20, 0.50]");
    // Token ID runs keep the experts where they are, so that they repeat exactly.
    o.placement=placement.value_or(nemochonk && (serve || text_mode)?Placement::Async:Placement::Frozen);
    if(!deepseek && !nemochonk && o.placement!=Placement::Frozen)
        throw std::invalid_argument("--placement applies to DeepSeek and NemoChonk");
    if(host_limit && ((!qwen4exp && !gemma_moe && !deepseek && !nemochonk) || (!plan_only && !auto_plan)))
        throw std::invalid_argument("--host-limit requires DeepSeek, Qwen3.8 Flash Next, Qwen4 35B, Gemma 26B A4B or NemoChonk planning");
    if(vram_limit && (!gemma_moe || (!plan_only && !auto_plan)))
        throw std::invalid_argument("--vram-limit requires Gemma 26B A4B planning");
    const auto batch_env=o.explicit_batch?std::nullopt:gemma?env_number(L"MOFU_G4_UBATCH"):
        deepseek?env_number(L"MOFU_DS_PREFILL"):qwen4exp?env_number(L"MOFU_QFN_PREFILL"):
        gemma_moe?env_number(L"MOFU_G4MOE_UBATCH"):muse?env_number(L"MOFU_MUSE_PREFILL"):
        nemochonk?env_number(L"MOFU_NC_PREFILL"):generic?env_number(L"MOFU_GENERIC_PREFILL"):std::nullopt;
    if(batch_env && (!*batch_env || *batch_env>4096))
        throw std::invalid_argument("prefill batch environment setting expects 1..4096");
    std::optional<VisionConfig> vision_config;
    Bytes vision_vram=0;
    if(mmproj.empty()) {
        if(image_max_tokens || vision_device) throw std::invalid_argument("--image-max-tokens and --vision-device need --mmproj");
    } else {
        vision_config=read_vision_config(mmproj);
        const auto kind=vision_config->family;
        const bool supported=kind==VisionFamily::Qwen?qwen4exp:kind==VisionFamily::Gemma?gemma || gemma_moe:
            kind==VisionFamily::Muse?muse:nemochonk;
        if(!supported)
            throw std::invalid_argument("image input supports Qwen4 35B, Qwen3.8 Flash Next, Gemma 4 26B/31B, Muse Glimmer and NemoChonk, each with its own mmproj");
        if(vision_config->output!=w.model.hidden)
            throw std::invalid_argument("this mmproj belongs to another model: its embeddings are "+
                std::to_string(vision_config->output)+" wide, the model's "+std::to_string(w.model.hidden));
        // One 16 GB card has little room left beside Muse.
        if(!image_max_tokens) image_max_tokens=muse && o.secondary<0?1024:2048;
        vision_vram=vision_vram_bytes(*vision_config,*image_max_tokens);
        o.images=true;
    }
    std::optional<Tokenizer> tokenizer;
    std::vector<ChatMessage> messages;
    if(serve) tokenizer=Tokenizer::load(w.files.front());
    if(text_mode && !plan_only) {
        SetConsoleOutputCP(CP_UTF8);
        SetConsoleCP(CP_UTF8);
        (void)Sampler(generation.sampler); // Validate before loading model weights.
        tokenizer=Tokenizer::load(w.files.front());
        if(system) messages.push_back({"system",std::move(*system)});
        if(prompt) {
            messages.push_back({"user",std::move(*prompt)});
            set_text_prompt(generation,*tokenizer,messages,raw);
            if(generation.prompt_tokens.empty() || generation.prompt_tokens.size()>=o.context)
                throw std::invalid_argument("prompt leaves no room for generation within --ctx");
        } else if(!raw) (void)format_chat(*tokenizer,std::vector<ChatMessage>{{"user",""}});
        generation.context=o.context;
        generation.max_tokens=max_tokens.value_or(explicit_steps?steps:256);
    }
    PlacementPlan planned;
    GemmaPlan gemma_plan;
    Provenance provenance;
    if(!json_out.empty() || muse || generic) provenance.model_hash=model_fingerprint(w);
    if(plan_only || auto_plan) {
        UserRequest request;
        request.context=o.context;
        request.max_batch=o.explicit_batch?o.batch:batch_env.value_or(0);
        request.threads=threads;
        request.host_limit=host_limit;
        request.gpu_limit=vram_limit;
        // 0: later prompts of any length may follow (serve, --chat).
        request.prompt_tokens=chat?0:static_cast<unsigned>(tokenizer?generation.prompt_tokens.size():ids.size());
        if(o.primary>=0) request.primary=o.primary;
        if(explicit_secondary) request.secondary=o.secondary;
        request.placement=placement;
        const auto * fitq=std::getenv("G4_FITQ");
        request.fitq=gemma && fitq && *fitq;
        request.images=o.images;
        if(gemma) {
            // Use the same legacy FFN/vocabulary values the engine accepts when pricing the ranks.
            const auto override_value=[](const wchar_t* key, unsigned low, unsigned high, unsigned alignment=1) {
                const auto n=env_number(key).value_or(0)/alignment*alignment;
                return n>=low && n<=high ? static_cast<int>(n) : -1;
            };
            request.gemma_ff0_blocks=override_value(L"G4_FF0_BLOCKS",1,83);
            request.gemma_vocab0=override_value(L"G4_VOCAB0",256,262143,256);
            request.gemma_swa_kv0=override_value(L"G4_SWA_KV0",1,15);
            request.gemma_glb_kv0=override_value(L"G4_GLB_KV0",1,3);
        }
        request.muse_ratio_small=o.dense_ratio_small;
        request.model_hash=provenance.model_hash;
        if(use_draft && (gemma || gemma_moe)) {
            request.draft_path=draft_path;
            request.draft_topk=draft_topk.value_or(2);
            request.draft_bytes=fs::file_size(draft_path);
        }
        if((qwen4exp || muse) && !draft_path.empty()) {
            std::error_code none;
            request.draft_path=draft_path;
            request.draft_bytes=fs::is_regular_file(draft_path,none)?fs::file_size(draft_path):0;
        }
        auto h=hardware();
        const auto lookup_start=Clock::now();
        const auto cache=lookup_calibration(h,!plan_only && !skip_calibrate);
        const auto& calibration=cache.profile;
        const auto splits=request.model_hash.empty() || cache.directory.empty()?std::vector<ModelSplitRecord>{}:
            read_model_splits(cache.directory,cache.key);
        request.verified_splits=splits;
        provenance.calibration_key=cache.key;
        provenance.calibration_status=cache.status(h);
        // Refresh free headroom after the child exits and releases its allocations.
        if(!plan_only && !skip_calibrate && calibration.quick) h=hardware();
        // The encoder is opened before the model: plan with what it leaves.
        for(auto& gpu:h.gpus) {
            const int only=vision_device?int(*vision_device):o.primary;
            if(!vision_vram || (only>=0 && gpu.hip_ordinal!=only)) continue;
            gpu.vram_free-=std::min(gpu.vram_free,vision_vram);
            gpu.wddm_usage+=vision_vram;
        }
        const double lookup_ms=std::chrono::duration<double,std::milli>(Clock::now()-lookup_start).count();
        const bool cached=!calibration.cpu.empty();
        planned=make_plan(h,cached?&calibration:nullptr,w,request);
        if(plan_only) {
            const auto json=jplan(planned,h,cached,lookup_ms);
            std::cout<<json;
            if(!json_out.empty()) write_json(json_out,json);
            return 0;
        }
        if(!planned.runnable) {
            for(const auto& line:planned.rationale) std::cerr<<line<<'\n';
            throw std::runtime_error("Placement failed. Use --plan-only to inspect the per-device budget.");
        }
        o.threads=planned.cpu.threads;
        if(gemma) {
            gemma_plan=std::get<GemmaPlan>(planned.backend);
            o.primary=gemma_plan.dev_large;
            o.secondary=gemma_plan.dev_small;
            o.batch=gemma_plan.max_batch;
        } else if(gemma_moe) {
            const auto& m=std::get<GemmaMoePlan>(planned.backend);
            o.primary=m.gpu;
            o.secondary=-1;
            o.batch=m.max_batch;
        } else if(deepseek) {
            const auto& ds=std::get<DeepSeekPlan>(planned.backend);
            o.primary=ds.gpu_ids.front();
            o.secondary=ds.dual_mode?ds.gpu_ids[1]:-1;
            o.batch=ds.prefill_capacity;
            o.placement=ds.placement_publish;
        } else if(muse) {
            const auto& m=std::get<MusePlan>(planned.backend);
            o.primary=m.dev_large;
            o.secondary=m.tp2?m.dev_small:-1;
            o.batch=m.max_batch;
        } else if(generic) {
            const auto& gd=std::get<GenericDensePlan>(planned.backend);
            o.primary=gd.dev_large;
            o.secondary=gd.tp2?gd.dev_small:-1;
            o.batch=gd.max_batch;
        } else if(nemochonk) {
            const auto& nc=std::get<NemoChonkPlan>(planned.backend);
            o.primary=nc.gpu_ids.front();
            o.secondary=nc.gpu_ids.size()>1?nc.gpu_ids[1]:-1;
            o.batch=nc.max_batch;
        } else {
            const auto& q=std::get<Qwen4ExpPlan>(planned.backend);
            o.primary=q.gpu;
            o.secondary=q.second_gpu;
            o.batch=q.prefill_chunk;
        }
    } else {
        if(o.primary<0) throw std::invalid_argument("--no-plan requires --primary ID");
        // DeepSeek uses the same HIP device initialization order in both modes.
        if(deepseek || !json_out.empty()) {
            const auto h=hardware();
            if(!json_out.empty()) {
                const auto cache=lookup_calibration(h);
                provenance.calibration_key=cache.key;
                provenance.calibration_status=cache.status(h);
            }
        }
        o.threads=threads.value_or(o.threads);
        if(!o.explicit_batch) o.batch=batch_env.value_or(deepseek && o.secondary>=0?4096u:qwen4exp?512u:1024u);
    }
    if(deepseek && o.batch>1)
        std::cerr<<"DeepSeek batched prefill can produce different logits from --batch 1.\n";
    if(!dump.empty() && fs::exists(dump)) throw std::runtime_error("dump directory must be new");
    if(!auto_plan && (use_draft || draft_lookup || vision_config) && gemma) {
        // Explicit TP2 keeps the same rank ordering and tuning defaults as the target-only runner.
        gemma_plan.mode=o.secondary>=0?GemmaPlan::Tp2:GemmaPlan::Single;
        gemma_plan.dev_large=o.primary;
        gemma_plan.dev_small=o.secondary;
        gemma_plan.max_ctx=o.context;
        gemma_plan.max_batch=o.batch;
        gemma_plan.draft_path=draft_path;
        gemma_plan.draft_topk=draft_topk.value_or(2);
    }
    auto& log=text_mode || serve?std::cerr:std::cout;
    std::vector<Device> devices{describe(o.primary,"primary",log)};
    if(o.secondary>=0) devices.push_back(describe(o.secondary,"secondary",log));
    std::unique_ptr<VisionEncoder> vision;
    if(vision_config) {
        auto tokens=*image_max_tokens;
        // Gemma reads an image in one prompt batch.
        if(gemma || gemma_moe) {
            if(o.batch<vision_config->min_tokens)
                throw std::invalid_argument("image input needs a --batch of at least "+std::to_string(vision_config->min_tokens));
            tokens=std::min(tokens,o.batch);
        }
        vision=open_vision_encoder(std::move(*vision_config),vision_device?int(*vision_device):o.primary,tokens);
        server_options.vision=vision.get();
        server_options.info.vision_model=path_text(mmproj.filename());
    }
    auto engine=gemma && (auto_plan || use_draft || draft_lookup || vision) ? gemma_planned_backend(std::move(gemma_plan)) :
        auto_plan ? native_backend(o,planned) : native_backend(o);
    auto start=Clock::now();
    const ExecutionPlan manual{family};
    engine->load(w,auto_plan?static_cast<const ExecutionPlan&>(planned):manual);
    if(qwen4exp || generic || nemochonk) {
        o.secondary=engine->active_secondary();
        if(o.secondary<0) devices.resize(1);
    }
    const bool dual=o.secondary>=0;
    log<<"mode="<<(dual?"dual-gpu":"single-gpu")<<" primary="<<o.primary<<" secondary="<<o.secondary
             <<" placement="<<name(o.placement)<<" reset_mode="<<name(o.reset_mode)<<std::endl;
    auto target=engine->create_session(o.context);
    auto lookup=draft_lookup?lookup_session(*target):nullptr;
    auto* session=lookup?static_cast<Session*>(lookup.get()):target.get();
    auto* spec=(use_draft || draft_lookup)?dynamic_cast<SpeculativeSession*>(session):nullptr;
    const bool fast_greedy=dump.empty() && !spec && session->has_greedy_decode();
    if(vision && !session->accepts_images()) throw std::runtime_error("this session cannot read images; Qwen models need --batch 64 or more");
    if(use_draft && !spec) throw std::logic_error("Speculative session is unavailable for this backend build");
    const double load_s=std::chrono::duration<double>(Clock::now()-start).count();
    log<<"loaded="<<family<<" vocab="<<engine->vocab()<<" seconds="<<load_s<<std::endl;
    if(!json_out.empty()) {
        provenance.exe_hash=file_hash(executable_path());
        engine->describe_split(provenance.split);
    }
    if(tokenizer) {
        if(tokenizer->vocab_size()!=engine->vocab()) throw std::runtime_error("GGUF tokenizer and backend vocabulary sizes differ");
        if(serve) {
            auto& info=server_options.info;
            info.version=MOFU_VERSION_STRING;
            info.family=std::string(family);
            info.max_batch=o.batch;
            info.vocab_size=engine->vocab();
            info.threads=o.threads;
            info.speculative_active=spec!=nullptr;
            info.draft_model=own_draft?"built-in draft layer":use_draft?path_text(draft_path.filename()):draft_lookup?"n-gram lookup":"";
            info.mode=dual?"dual-gpu":"single-gpu";
            info.gpu_ids={o.primary};
            if(dual) info.gpu_ids.push_back(o.secondary);
            CpuIsa isa=planned.cpu.isa;
            if(!auto_plan) {
                const auto caps=detect_cpu();
                isa=caps.avx512f&&caps.avx512bw?CpuIsa::Avx512:caps.avx_vnni?CpuIsa::AvxVnni:
                    caps.avx2?CpuIsa::Avx2:CpuIsa::Scalar;
            }
            static constexpr const char* isa_labels[]{"Scalar","AVX2","AVX-VNNI","AVX-512"};
            info.cpu_isa=isa_labels[unsigned(isa)];
            if(auto_plan) info.rationale=planned.rationale;
            return serve_model(std::move(server_options),*session,spec,*tokenizer,argv[model_arg],o);
        }
        return text_console(*session,spec,*tokenizer,std::move(generation),std::move(messages),chat,raw,json_out,provenance);
    }
    const Mem loaded_mem=mem_sample();
    if(!json_out.empty()) sample_vram(devices,&Device::loaded_free_mib);
    if(!dump.empty() && !fs::create_directory(dump)) throw std::runtime_error("cannot create dump directory");
    std::vector<float> logits(engine->vocab());
    std::vector<float> initial_prefill;
    std::vector<int32_t> generated;
    std::vector<PassRec> passes;
    for(unsigned pass=0;pass<1+extra_passes;++pass) {
        if(pass) session->reset();
        PassRec rec;
        if(spec) rec.extra_vram_bytes=spec->extra_vram_bytes();
        int32_t token=-1;
        double decode=0;
        for(unsigned i=0;i<steps;) {
            const Mem before=mem_sample();
            start=Clock::now();
            SpeculativeBlock block{logits,1,0};
            if(i==0) session->prefill(ids,logits);
            else if(spec) {
                // End a verify round at the measurement boundary if it would mix
                // warmup and measured predictions.
                const unsigned left=i<=warmup?std::min(steps-i,warmup-i+1):steps-i;
                block=dump.empty()?spec->decode_greedy_fast(token,left):spec->decode_greedy(token,left);
                if(!block.produced || block.produced>left || block.produced-1>block.drafted ||
                   (block.logits.empty()?block.produced>block.tokens.size() || !dump.empty():
                                         block.logits.size()!=block.produced*logits.size()))
                    throw std::runtime_error("session returned an invalid speculative block");
                rec.record(*spec,block.drafted,block.produced);
                ++rec.draft_steps;
            }
            else if(fast_greedy) {
                token=session->decode_greedy(forced.empty()?token:forced[i-1]);
                block.logits={};
            } else session->decode(forced.empty()?token:forced[i-1],logits);
            auto elapsed=std::chrono::duration<double>(Clock::now()-start).count();
            const Mem after=mem_sample();
            if(i) decode+=elapsed;
            if(!i && extra_passes && !json_out.empty()) {
                if(!pass) initial_prefill=logits;
                else rec.prefill_identical=std::memcmp(initial_prefill.data(),logits.data(),
                                                       logits.size()*sizeof(float))==0;
            }
            const auto pf=std::int64_t(after.faults)-std::int64_t(before.faults);
            rec.pf_total+=std::uint64_t(std::max<std::int64_t>(pf,0));
            const auto ms=elapsed*1000/block.produced;
            for(unsigned k=0;k<block.produced;++k,++i) {
                const auto row=block.logits.empty()?std::span<const float>{}:
                    block.logits.subspan(k*logits.size(),logits.size());
                float score{};
                if(!row.empty()) {
                    if(!std::all_of(row.begin(),row.end(),[](float v){return std::isfinite(v);}))
                        throw std::runtime_error("nonfinite logits");
                    token=int32_t(std::max_element(row.begin(),row.end())-row.begin());
                    score=row[token];
                } else if(spec) {
                    token=block.tokens[k];
                }
                if(token<0 || std::size_t(token)>=logits.size())
                    throw std::runtime_error("session returned an invalid token");
                if(!i) rec.ttft_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                if(!pass) generated.push_back(token);
                else if(generated[i]!=token && rec.first_mismatch<0) rec.first_mismatch=int(i);
                if(!dump.empty() && !pass) {
                    std::ofstream out(dump/(std::to_string(i)+".bin"),std::ios::binary);
                    out.write(reinterpret_cast<const char*>(row.data()),row.size_bytes());
                    out.close();
                    if(!out) throw std::runtime_error("logits write failed");
                }
                rec.steps.push_back({ms,token,score,k?0:pf,mib(after.ws)});
                std::cout<<"pass="<<pass<<" step="<<i<<" top1="<<token;
                if(!row.empty()) std::cout<<" score="<<score;
                std::cout<<" ms="<<ms<<" pf_delta="<<(k?0:pf)<<" ws_mib="<<std::llround(mib(after.ws))<<std::endl;
            }
        }
        if(spec) std::cout<<"mtp pass="<<pass<<" rounds="<<rec.draft_steps
                         <<" drafted="<<rec.draft_tokens<<" accepted="<<rec.accepted_draft_tokens<<std::endl;
        if(decode>0) std::cout<<"forward_decode_tok_s="<<(steps-1)/decode<<std::endl;
        std::vector<double> ms;
        for(unsigned i=1+warmup;i<rec.steps.size();++i) ms.push_back(rec.steps[i].ms);
        auto s=stats(ms);
        rec.summarize(ms);
        if(s.n) std::cout<<"decode_stats pass="<<pass<<" n="<<s.n<<" warmup="<<warmup<<" p50_ms="<<s.p50
                         <<" p95_ms="<<s.p95<<" max_ms="<<s.max<<" tok_s="<<s.tok_s
                         <<" pf_total="<<rec.pf_total<<std::endl;
        if(rec.first_mismatch>=0)
            std::cout<<"greedy_mismatch pass="<<pass<<" first_step="<<rec.first_mismatch<<std::endl;
        passes.push_back(std::move(rec));
    }
    bool consistent=std::all_of(passes.begin(),passes.end(),[](auto& p){return p.first_mismatch<0;});
    std::vector<double> pooled;
    for(auto& p:passes) for(unsigned i=1+warmup;i<p.steps.size();++i) pooled.push_back(p.steps[i].ms);
    auto all=stats(pooled);
    if(all.n) std::cout<<"decode_summary mode="<<(dual?"dual-gpu":"single-gpu")<<" passes="<<passes.size()
                       <<" n="<<all.n<<" p50_ms="<<all.p50<<" p95_ms="<<all.p95<<" max_ms="<<all.max
                       <<" tok_s="<<all.tok_s<<std::endl;
    if(!json_out.empty()) {
        const Mem end_mem=mem_sample();
        sample_vram(devices,&Device::end_free_mib);
        std::ostringstream j;
        j<<"{\"tool\":\"mofu\",";
        jprovenance(j,provenance);
        j<<",\"model\":"<<jstr(path_text(fs::path(argv[model_arg]).filename()))
         <<",\"family\":"<<jstr(family)<<",\"mode\":"<<jstr(dual?"dual-gpu":"single-gpu")<<",\"devices\":[";
        for(std::size_t d=0;d<devices.size();++d)
            j<<(d?",":"")<<"{\"role\":"<<jstr(devices[d].role)<<",\"id\":"<<devices[d].id<<",\"name\":"<<jstr(devices[d].name)
             <<",\"arch\":"<<jstr(devices[d].arch)<<",\"free_mib\":"<<devices[d].free_mib<<",\"total_mib\":"<<devices[d].total_mib
             <<",\"loaded_free_mib\":"<<(devices[d].loaded_free_mib?std::to_string(*devices[d].loaded_free_mib):"null")
             <<",\"end_free_mib\":"<<(devices[d].end_free_mib?std::to_string(*devices[d].end_free_mib):"null")<<'}';
        j<<"],\"options\":{\"ctx\":"<<o.context<<",\"batch\":"<<o.batch<<",\"threads\":"<<o.threads<<",\"steps\":"<<steps
         <<",\"warmup\":"<<warmup<<",\"passes\":"<<passes.size()<<",\"prompt_tokens\":"<<ids.size()
         <<",\"auto_plan\":"<<(auto_plan?"true":"false")<<",\"fast_greedy\":"<<(fast_greedy?"true":"false")
         <<",\"placement\":"<<jstr(name(o.placement))<<",\"reset_mode\":"<<jstr(name(o.reset_mode));
        if(spec) j<<",\"draft_path\":"<<jstr(path_text(draft_path))<<",\"draft_topk\":"<<draft_topk.value_or(2)
                  <<",\"draft_lookup\":"<<draft_lookup
                  <<",\"mtp_latency\":\"verify round time amortized over returned predictions\"";
        j<<"},\"env\":{";
        auto env=tuning_env();
        for(std::size_t e=0;e<env.size();++e) j<<(e?",":"")<<jstr(env[e].first)<<":"<<jstr(env[e].second);
        j<<"},\"load_s\":"<<jnum(load_s,3)<<",\"mem\":{\"loaded_ws_mib\":"<<jnum(mib(loaded_mem.ws),1)
         <<",\"loaded_private_mib\":"<<jnum(mib(loaded_mem.priv),1)<<",\"end_ws_mib\":"<<jnum(mib(end_mem.ws),1)
         <<",\"peak_ws_mib\":"<<jnum(mib(end_mem.peak_ws),1)<<",\"end_private_mib\":"<<jnum(mib(end_mem.priv),1)<<"},\"passes\":[";
        for(std::size_t p=0;p<passes.size();++p) {
            auto& r=passes[p];
            std::vector<double> ms;
            for(unsigned i=1+warmup;i<r.steps.size();++i) ms.push_back(r.steps[i].ms);
            auto s=stats(ms);
            j<<(p?",":"")<<"{\"pass\":"<<p<<",\"state\":"<<jstr(p==0 && r.pf_total>1024?"cold":"warm")
             <<",\"prefill_ms\":"<<jnum(r.steps[0].ms)
             <<",\"prefill_tok_s\":"<<jnum(1000.0*double(ids.size())/r.steps[0].ms,3)<<",\"decode\":"<<jstats(s)
             <<",\"max_over_p50\":"<<(s.n?jnum(s.max/s.p50,3):"null")<<",\"pf_total\":"<<r.pf_total
             <<",\"first_mismatch_step\":"<<r.first_mismatch
             <<",\"prefill_logits_identical\":"<<(p?(r.prefill_identical?"true":"false"):"null");
            jtelemetry(j,r);
            if(spec) j<<",\"mtp\":{\"rounds\":"<<r.draft_steps<<",\"drafted\":"<<r.draft_tokens
                      <<",\"accepted\":"<<r.accepted_draft_tokens<<'}';
            j<<",\"steps\":[";
            for(std::size_t i=0;i<r.steps.size();++i) {
                auto& st=r.steps[i];
                j<<(i?",":"")<<"{\"ms\":"<<jnum(st.ms)<<",\"top1\":"<<st.top1<<",\"pf\":"<<st.pf<<",\"ws_mib\":"<<jnum(st.ws_mib,1)<<"}";
            }
            j<<"]}";
        }
        j<<"],\"summary\":{\"decode\":"<<jstats(all)<<",\"greedy_consistent\":"<<(consistent?"true":"false")<<",\"generated\":[";
        for(std::size_t i=0;i<generated.size();++i) j<<(i?",":"")<<generated[i];
        j<<"]}}\n";
        write_json(json_out,j.str());
    }
    if(!consistent) {
        const bool async_kv=o.placement==Placement::Async && o.reset_mode==ResetMode::Kv;
        if(deepseek && async_kv)
            std::cerr<<"note: async dynamic expert promotion with --reset-mode kv changes CPU/GPU expert placement "
                       "across passes; use --reset-mode full or --placement frozen for strict repeat parity\n";
        else throw std::runtime_error("greedy tokens differ after reset");
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"error: "<<e.what()<<'\n';
    return 1;
}

int wmain(int argc,wchar_t** argv) { return rdna4::run_isolated(mofu_main,argc,argv); }
