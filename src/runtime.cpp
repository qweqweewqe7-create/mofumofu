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
    if(matches("inkling2_loop",24,2304,128,8) && !m.nextn) return "inkling-2-mini";
    if(m.architecture=="qwen35" && !m.experts) return "qwen35";
    if(m.architecture=="qwen35moe" && m.experts && m.active) return "qwen35moe";
    // Standard HuggingFace dense decoders (any size): backends/generic.
    if(m.experts==0 && runtime::dense_arch(m.architecture)) return "generic-dense";
    return "unknown";
}

std::string unsupported_model(const ModelSpec& m) {
    std::string s="unsupported model: architecture '"+m.architecture+"', "+std::to_string(m.layers)+
        " layers, hidden size "+std::to_string(m.hidden);
    if(m.experts) s+=", "+std::to_string(m.experts)+" experts";
    return s+"\n"
        "Supported models: Gemma 4 26B A4B, Gemma 4 31B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Muse-Glimmer-1.5-30B,\n"
        "NemoChonk-Nano-95B, DeepSeek-V4.1-Flash, and dense models with architecture llama, qwen2, qwen3 or mistral.";
}

std::string qwen35_unavailable(const ModelSpec& m) {
    return "this build cannot run "+m.architecture+" models yet: it can inspect and plan them (--plan-only), but the GPU part "
           "of the backend (MOFU_QWEN35_HIP) is not in it";
}

unsigned max_context(const WeightIndex& w) {
    const auto family=identify(w.model);
    if(qwen35_family(family)) { // Also below 256K, where the file says so.
        const auto it=w.metadata.find(w.model.architecture+".context_length");
        return it==w.metadata.end() || !(it->second>=1)?base_context:unsigned(std::min(it->second,double(longest_context)));
    }
    if(!qwen4exp_family(family) && family!="muse-glimmer-30b" && family!="nemochonk-nano-95b" &&
       family!="inkling-2-mini") return base_context;
    const auto it=w.metadata.find(w.model.architecture+".context_length");
    if(it==w.metadata.end() || !(it->second>base_context)) return base_context;
    return it->second<longest_context?unsigned(it->second):longest_context;
}
std::string context_too_long(const WeightIndex& w, unsigned context) {
    return "--ctx "+std::to_string(context)+" is too long: "+std::string(identify(w.model))+" supports up to "+
        std::to_string(max_context(w))+" tokens";
}

ExecutionPlan plan(const WeightIndex& w, Budget b) {
    // Capacity lower bound only. Does not imply a valid kernel or physical placement.
    Bytes gpu=std::min(b.gpu,w.bytes);
    Bytes host=std::min(b.host,w.bytes-gpu);
    return {identify(w.model),gpu,host,w.bytes-gpu-host};
}
} // namespace rdna4
