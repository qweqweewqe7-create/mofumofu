#include <rdna4/engine.hpp>
#include "../src/calibration.hpp"
#include "q8_reference.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstddef>
#include <cstring>
#endif

using namespace rdna4;
namespace fs=std::filesystem;
#define REQUIRE(expr) do { if(!(expr)) throw std::runtime_error(#expr); } while(false)

template<class T> void put(std::ofstream& f,T v) {
    f.write(reinterpret_cast<const char*>(&v),sizeof(v));
}
void str(std::ofstream& f,std::string_view s) {
    put<Bytes>(f,s.size());
    f.write(s.data(),s.size());
}
void fixture(const fs::path& path,unsigned index,unsigned type=42) {
    std::ofstream f(path,std::ios::binary);
    f.write("GGUF",4);
    put(f,3u);
    put<Bytes>(f,index?1:0);
    put<Bytes>(f,index?3:4);
    if(!index) {
        str(f,"general.architecture"); put(f,8u); str(f,"fixture");
    }
    str(f,"split.count"); put(f,2u); put<std::uint16_t>(f,2);
    str(f,"split.no"); put(f,2u); put<std::uint16_t>(f,index);
    str(f,"split.tensors.count"); put(f,5u); put(f,1u);
    if(index) {
        str(f,"weights"); put(f,1u); put<Bytes>(f,64); put(f,type); put<Bytes>(f,0);
        while(static_cast<Bytes>(f.tellp())%32) f.put(0);
        f.write("012345678901234567",18);
    }
    REQUIRE(f.good());
}

#ifdef _WIN32
void topology_fixture() {
    using Record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    constexpr auto header = offsetof(Record, Processor);
    constexpr auto core_bytes = header + offsetof(PROCESSOR_RELATIONSHIP, GroupMask) + sizeof(GROUP_AFFINITY);
    constexpr auto cache_bytes = header + offsetof(CACHE_RELATIONSHIP, GroupMask) + sizeof(GROUP_AFFINITY);
    std::vector<std::byte> core_data, cache_data;
    auto append=[](auto& bytes,const Record& r) {
        const auto* start=reinterpret_cast<const std::byte*>(&r);
        bytes.insert(bytes.end(),start,start+r.Size);
    };
    auto add_core=[&](WORD group, KAFFINITY mask, BYTE efficiency) {
        Record core{};
        core.Relationship=RelationProcessorCore;
        core.Size=core_bytes;
        core.Processor.GroupCount=1;
        core.Processor.GroupMask[0].Group=group;
        core.Processor.GroupMask[0].Mask=mask;
        core.Processor.EfficiencyClass=efficiency;
        append(core_data,core);
    };
    auto add_cache=[&](WORD group, KAFFINITY mask, BYTE level, WORD count) {
        Record cache{};
        cache.Relationship=RelationCache;
        cache.Size=cache_bytes;
        cache.Cache.Level=level;
        cache.Cache.Type=CacheUnified;
        cache.Cache.GroupCount=count;
        cache.Cache.GroupMask.Group=group;
        cache.Cache.GroupMask.Mask=mask;
        append(cache_data,cache);
    };
    add_core(0,0b0011,1);
    add_core(0,0b0100,0);
    add_core(1,0b0001,1);
    add_cache(0,0b0011,2,1);
    add_cache(0,0b0111,3,0); // Windows versions that reported one GroupMask.
    add_cache(1,0b0001,3,1);
    const auto topo=detail::parse_windows_topology(core_data,cache_data);
    REQUIRE(topo.logical==4 && topo.physical==3 && topo.p_cores==2 && topo.e_cores==1 && topo.l3_domains==2);
    REQUIRE(!topo.cores[0].smt_sibling && topo.cores[1].smt_sibling && !topo.cores[2].smt_sibling);
    REQUIRE(topo.cores[2].l3_domain==0 && topo.cores[2].efficiency_class==0);
    REQUIRE(topo.cores[3].group==1 && topo.cores[3].logical==0 && topo.cores[3].l3_domain==1);
    REQUIRE(detail::parse_windows_topology(std::span(core_data).first(core_data.size()-1),cache_data).cores.empty());
    const auto missing_cache=detail::parse_windows_topology(core_data,std::span(cache_data).first(cache_data.size()-1));
    REQUIRE(missing_cache.l3_domains==0 && missing_cache.cores[3].l3_domain==255);
}

void calibration_v3_fixture(const fs::path& dir) {
    HardwareProfile host{};
    host.threads=2;
    host.total_ram=64*1024*MiB;
    host.topo={2,1,1,0,1,{{0,1,0,false,0},{0,1,0,true,1}}};
    GpuInfo card{};
    card.arch="gfx1200";
    card.pci_bus="0000:10:00.0";
    card.vram_total=16*1024*MiB;
    card.vram_free=15*1024*MiB;
    card.wddm_known=true;
    card.wddm_budget=14*1024*MiB;
    card.wddm_usage=1024*MiB;
    card.driver_version=17;
    constexpr Bytes reserve=1536*MiB;
    REQUIRE(gpu_budget(card,reserve)==11776*MiB);
    card.wddm_known=false;
    REQUIRE(gpu_budget(card,reserve)==13824*MiB);
    card.wddm_known=true;
    card.wddm_usage=card.wddm_budget+1;
    REQUIRE(gpu_budget(card,reserve)==0);
    host.gpus.push_back(card);
    const auto key=calibration_key_v3(host,"build-a");
    REQUIRE(key.size()==16 && calibration_key_v3(host,"build-b")!=key);
    auto other=host;
    ++other.gpus[0].driver_version;
    REQUIRE(calibration_key_v3(other,"build-a")!=key);
    other.gpus[0].driver_version=0;
    REQUIRE(calibration_key_v3(other,"build-a").empty());
    other=host;
    other.topo.cores[1].l3_domain=1;
    REQUIRE(calibration_key_v3(other,"build-a")!=key);
    other=host;
    card.pci_bus="0000:03:00.0";
    other.gpus.push_back(card);
    const auto dual_key=calibration_key_v3(other,"build-a");
    REQUIRE(dual_key!=key && dual_key.size()==16);
    std::swap(other.gpus[0],other.gpus[1]);
    REQUIRE(calibration_key_v3(other,"build-a")==dual_key);
    ++other.gpus[1].vram_total;
    REQUIRE(calibration_key_v3(other,"build-a")!=dual_key);

    const auto path=dir/"v3.profile";
    CalibrationProfile original{74.5,{{CpuIsa::Avx2,2,{11.25f,0,32.1f}}},{{"0000:10:00.0",21,24,400,499,512,460}}};
    CalibrationProfile output{};
    REQUIRE(!read_calibration_v3(path,key,output));
    REQUIRE(write_calibration_v3(path,key,original));
    REQUIRE(!read_calibration_v3(path,dual_key,output));
    REQUIRE(read_calibration_v3(path,key,output));
    REQUIRE(output.gpu[0].gemv_q8_gbs==499 && output.gpu[0].gemv_f16_gbs==460 &&
            output.cpu[0].expert_gbs[2]==32.1f);
    std::ofstream(path,std::ios::binary|std::ios::app)<<'x';
    REQUIRE(!read_calibration_v3(path,key,output) && output.ram_gbs==74.5);
    write_cache(path,key,{{2,74.5,100},{21,24,512,460}});
    REQUIRE(!read_calibration_v3(path,key,output));
    REQUIRE(write_calibration_v3(path,key,original));
    fs::remove(path);

    CalibrationProfile quick{74.5,{{CpuIsa::Avx2,2,{}}},{{"0000:10:00.0",21,24,0,0,512,0}},true};
    REQUIRE(write_calibration_v3(path,key,quick) && read_calibration_v3(path,key,output));
    REQUIRE(output.quick && output.gpu[0].copy_gbs==512 && output.gpu[0].gemv_q4k_gbs==0);
    quick.quick=false;
    REQUIRE(!write_calibration_v3(path,key,quick));
    fs::remove(path);

    ModelSplitRecord split{"0123456789abcdef",host.gpus[0].pci_bus,card.pci_bus,0.35};
    REQUIRE(write_model_split(dir,dual_key,split));
    REQUIRE(read_model_splits(dir,key).empty());
    auto other_split=split;
    other_split.model_hash="fedcba9876543210";
    REQUIRE(write_model_split(dir,dual_key,other_split));
    split.ratio_small=0.374;
    REQUIRE(write_model_split(dir,dual_key,split));
    const auto splits=read_model_splits(dir,dual_key);
    REQUIRE(splits.size()==2 && splits[0].ratio_small==0.374 && splits[1].model_hash==other_split.model_hash);
    split.ratio_small=0.51;
    REQUIRE(!write_model_split(dir,dual_key,split));
    const auto split_path=dir/("splits-"+dual_key+".profile");
    std::ofstream(split_path,std::ios::binary|std::ios::app)<<'x';
    REQUIRE(read_model_splits(dir,dual_key).empty());
    const bool removed=fs::remove(split_path);
    REQUIRE(removed);
    fs::remove(dir/("splits-"+dual_key+".profile.lock"));

    const auto artifact=dir/"hash-fixture";
    std::ofstream(artifact,std::ios::binary)<<"hello";
    REQUIRE(file_hash(artifact)=="a430d84680aabd0b");
    fs::resize_file(artifact,256*1024+1);
    WeightIndex model;
    model.files={artifact};
    model.file_bytes=fs::file_size(artifact);
    const auto hash=model_fingerprint(model);
    REQUIRE(hash.size()==16);
    {
        std::fstream file(artifact,std::ios::binary|std::ios::in|std::ios::out);
        file.seekp(256*1024);
        file.put('x');
    }
    REQUIRE(model_fingerprint(model)==hash);
    ++model.file_bytes;
    REQUIRE(model_fingerprint(model)!=hash);
    --model.file_bytes;
    model.files.push_back(artifact);
    REQUIRE(model_fingerprint(model)!=hash);
    fs::remove(artifact);
}
#endif

int main() try {
    unsigned char q8[34]={0,0x3c,0x80,0x7f};
    float input[32]={1,1},output[1]{};
    q8_reference(q8,input,output,1,32);
    REQUIRE(output[0]==-1);
    constexpr unsigned all=~0u;
    REQUIRE(!decode_cpu(0,all,all,all,0xe6).avx2);
    REQUIRE(!decode_cpu(all,all,all,all,2).avx2);
    auto ymm=decode_cpu(all,all,all,all,6);
    REQUIRE(ymm.avx2 && ymm.avx_vnni && !ymm.avx512f && !ymm.vbmi);
    auto zmm=decode_cpu(all,all,all,all,0xe6);
    REQUIRE(zmm.avx512f && zmm.avx512vnni && zmm.vbmi);
    REQUIRE(identify({"qwen4exp",41,2048,256,8,1})=="qwen4-35b-a3b");
    REQUIRE(identify({"qwen4exp",41,2048,256,8,0})=="unknown");
    REQUIRE(identify({"qwen4exp",48,2560,512,10})=="qwen3.8-flash-next");
    auto dir=fs::current_path()/("fixture-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    REQUIRE(fs::create_directory(dir));
#ifdef _WIN32
    topology_fixture();
    calibration_v3_fixture(dir);
#endif
    signed char a[4096],b[4096];
    int ref=0;
    for(int i=0;i<4096;++i) {
        a[i]=static_cast<signed char>((i%256)-128);
        b[i]=static_cast<signed char>(((i*11)%256)-128);
        ref+=int(a[i])*int(b[i]);
        if(i<80 || i==4095) REQUIRE(dot_i8(a,b,i+1)==ref);
    }
    auto cache=dir/"test.profile";
    Profile original{{8,74.5,122.75},{24,23,542,480}},loaded{};
    REQUIRE(!read_cache(cache,"fa01",loaded));
    write_cache(cache,"fa01",original);
    REQUIRE(!read_cache(cache,"fa02",loaded));
    REQUIRE(read_cache(cache,"fa01",loaded) && loaded.cpu.threads==8);
    original.cpu.threads=0;
    bool bad=false;
    try { write_cache(cache,"fa01",original); } catch(const std::runtime_error&) { bad=true; }
    REQUIRE(bad && read_cache(cache,"fa01",loaded));
    std::ofstream(cache,std::ios::app)<<"x";
    REQUIRE(!read_cache(cache,"fa01",loaded));
    write_cache(cache,"fa01",loaded);
    REQUIRE(read_cache(cache,"fa01",loaded) && loaded.gpu.gemv_gbs==480);
    fs::remove(cache);
    auto first=dir/"test-00001-of-00002.gguf";
    auto last=dir/"test-00002-of-00002.gguf";
    auto rejected=[&] {
        try { inspect(first); } catch(const std::exception&) { return true; }
        return false;
    };
    fixture(first,0);
    REQUIRE(rejected());
    fixture(last,1);
    auto w=inspect(first);
    REQUIRE(w.bytes==18 && w.files.size()==2 && w.tensors.size()==1);
    REQUIRE(w.file_bytes==fs::file_size(first)+fs::file_size(last));
    REQUIRE(w.tensors[0].shard==1 && w.tensors[0].offset+18==fs::file_size(last));
    auto p=plan(w,{10,5});
    REQUIRE(p.shortfall==3 && p.gpu_weights==10 && p.host_weights==5);
    REQUIRE(plan(w,{UINT64_MAX,UINT64_MAX}).shortfall==0);
    fs::resize_file(last,fs::file_size(last)-1);
    REQUIRE(rejected());
    fixture(last,1,999);
    REQUIRE(rejected());
    fs::remove(first); fs::remove(last); fs::remove(dir);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
