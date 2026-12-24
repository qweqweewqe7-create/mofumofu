#include <rdna4/engine.hpp>
#include <rdna4/runtime/decoder_desc.hpp>
#include <algorithm>
#include <stdexcept>
#include <thread>
#ifdef __linux__
#include <sys/sysinfo.h>
#endif

namespace rdna4 {
std::int32_t Session::decode_greedy(std::int32_t) {
    throw std::logic_error("this session requires full-vocabulary logits storage");
}

#ifndef _WIN32
HardwareProfile hardware() {
    HardwareProfile p{};
    p.cpu=detect_cpu();
    p.threads=std::thread::hardware_concurrency();
#ifdef __linux__
    struct sysinfo mem{};
    if(sysinfo(&mem)==0) {
        p.total_ram=Bytes(mem.totalram)*mem.mem_unit;
        p.available_ram=Bytes(mem.freeram)*mem.mem_unit;
    }
#endif
    return p;
}
#endif

std::string_view identify(const ModelSpec& m) {
    auto matches=[&](std::string_view arch,unsigned layers,unsigned hidden,
                     unsigned experts,unsigned active){
        return m.architecture==arch && m.layers==layers && m.hidden==hidden &&
               m.experts==experts && m.active==active;
    };
    if(matches("gemma4",60,5376,0,0)) return "gemma4-31b";
    if(matches("gemma4",30,2816,128,8)) return "gemma4-26b-a4b";
    if(matches("deepseek41",40,5120,384,6)) return "deepseek-v4.1-flash";
    if(matches("glm5-next",46,4096,288,8)) return "glm-5.3-flash";
    if(matches("qwen4exp",48,2560,512,10)) return "qwen3.8-flash-next";
    // 40 layers: the trunk alone, without the MTP block the published files count as layer 41.
    if((matches("qwen4exp",41,2048,256,8) && m.nextn==1) || (matches("qwen4exp",40,2048,256,8) && !m.nextn))
        return "qwen4-35b-a3b";
    if(matches("muse-glimmer",52,6656,0,0)) return "muse-glimmer-30b";
    if(matches("nemochonk",40,3072,512,10)) return "nemochonk-nano-95b";
    // Standard HuggingFace dense decoders (any size): backends/generic.
    if(m.experts==0 && runtime::dense_arch(m.architecture)) return "generic-dense";
    return "unknown";
}

ExecutionPlan plan(const WeightIndex& w, Budget b) {
    // Capacity lower bound only. Does not imply a valid kernel or physical placement.
    Bytes gpu=std::min(b.gpu,w.bytes);
    Bytes host=std::min(b.host,w.bytes-gpu);
    return {identify(w.model),gpu,host,w.bytes-gpu-host};
}
} // namespace rdna4
