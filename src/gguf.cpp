#include <rdna4/engine.hpp>
#include "gguf_reader.hpp"
#include <algorithm>
#include <bit>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>

namespace rdna4 {
namespace {
using namespace gguf_detail;

struct Header {
    std::string arch;
    std::map<std::string,U> values;
    std::map<std::string,double> numbers; // every scalar numeric value (incl. float, bool, 64-bit)
    U value(const std::string& k, U d=0) const {
        auto it=values.find(k);
        return it==values.end()?d:it->second;
    }
};
Header metadata(Reader& r) {
    Header h;
    auto count=r.get<Bytes>();
    check(count<=65536,"too many metadata keys");
    for(Bytes i=0;i<count;++i) {
        auto key=r.str();
        U t=r.get<U>();
        if (key=="general.architecture") {
            check(t==8 && h.arch.empty(),"invalid architecture");
            h.arch=r.str();
        } else if(t==4 || t==5 || t==2 || t==0) {
            U v=t==0?r.get<std::uint8_t>():t==2?r.get<std::uint16_t>():r.get<U>();
            check(h.values.emplace(key,v).second,"duplicate numeric key");
            h.numbers.emplace(key,t==5?double(std::int32_t(v)):double(v));
        } else if(t==1 || t==3 || t==6 || t==7 || (t>=10 && t<=12)) {
            double v=t==1?r.get<std::int8_t>():t==3?r.get<std::int16_t>():t==6?r.get<float>():
                     t==7?r.get<std::uint8_t>():t==10?double(r.get<std::uint64_t>()):
                     t==11?double(r.get<std::int64_t>()):r.get<double>();
            check(h.numbers.emplace(key,v).second,"duplicate numeric key");
        } else r.discard(t);
    }
    return h;
}
Bytes payload(const Tensor& t) {
    struct Format { U elements, bytes; };
    static const std::map<U,Format> formats={
        {0,{1,4}},{1,{1,2}},{2,{32,18}},{3,{32,20}},{6,{32,22}},{7,{32,24}},
        {8,{32,34}},{9,{32,36}},{10,{256,84}},{11,{256,110}},{12,{256,144}},
        {13,{256,176}},{14,{256,210}},{15,{256,292}},{16,{256,66}},
        {17,{256,74}},{18,{256,98}},{19,{256,50}},{20,{32,18}},{21,{256,110}},
        {22,{256,82}},{23,{256,136}},{24,{1,1}},{25,{1,2}},{26,{1,4}},
        {27,{1,8}},{28,{1,8}},{29,{256,56}},{30,{1,2}},{39,{32,17}},{42,{64,18}}
    };
    auto it=formats.find(t.type);
    check(it!=formats.end(),"unknown type "+std::to_string(t.type)+" on "+t.name);
    auto [block,width]=it->second;
    check(t.dimensions.front()%block==0,"invalid block size on "+t.name);
    Bytes n=1;
    for(auto d:t.dimensions) { check(d>0,"empty tensor"); n=mul(n,d); }
    return mul(n/block,width);
}
std::wstring digits(U n) {
    auto s=std::to_wstring(n);
    return std::wstring(5-s.size(),L'0')+s;
}
Path shard(const Path& p,U i,U count) {
    if(count==1) return p;
    auto name=p.filename().wstring();
    auto suffix=L"-00001-of-"+digits(count)+L".gguf";
    check(name.ends_with(suffix),"pass the first standard numbered GGUF shard");
    return p.parent_path()/(name.substr(0,name.size()-suffix.size())+L"-"+digits(i+1)+
                            L"-of-"+digits(count)+L".gguf");
}
} // namespace

WeightIndex inspect(const Path& first) {
    WeightIndex out;
    std::set<std::string> names;
    U count=1,expected=0;
    for(U i=0;i<count;++i) {
        auto path=shard(first,i,count);
        Reader r(path);
        out.file_bytes=add(out.file_bytes,r.size);
        check(r.get<U>()==0x46554747 && r.get<U>()==3,"expected GGUF v3");
        auto n=r.get<Bytes>();
        auto h=metadata(r);
        if(i==0) {
            count=h.value("split.count",1);
            check(count>0 && count<=4096,"invalid split count");
            expected=h.value("split.tensors.count");
            check(!h.arch.empty(),"missing architecture; pass shard 1");
            auto k=h.arch+".";
            out.model={h.arch,h.value(k+"block_count"),h.value(k+"embedding_length"),
                       h.value(k+"expert_count"),h.value(k+"expert_used_count"),
                       h.value(k+"nextn_predict_layers")};
            out.metadata=std::move(h.numbers);
        }
        check(h.value("split.count",1)==count && h.value("split.no",count==1?0:UINT32_MAX)==i
              && h.value("split.tensors.count",expected)==expected,"inconsistent shard metadata");
        check(h.arch.empty() || h.arch==out.model.architecture,"mixed architectures");
        U alignment=h.value("general.alignment",32);
        check(std::has_single_bit(alignment) && alignment<=MiB,"invalid alignment");
        check(n<=1000000-out.tensors.size(),"too many tensors");
        auto start=out.tensors.size();
        for(Bytes j=0;j<n;++j) {
            Tensor t;
            t.shard=i;
            t.name=r.str();
            check(!t.name.empty() && names.insert(t.name).second,"empty or duplicate tensor name");
            U dims=r.get<U>();
            check(dims>=1 && dims<=4,"bad rank");
            while(dims--) t.dimensions.push_back(r.get<Bytes>());
            t.type=r.get<U>();
            t.offset=r.get<Bytes>();
            t.bytes=payload(t);
            out.bytes=add(out.bytes,t.bytes);
            out.tensors.push_back(std::move(t));
        }
        Bytes base=add(r.pos,alignment-1)/alignment*alignment;
        std::map<Bytes,Bytes> ranges;
        for(auto j=start;j<out.tensors.size();++j) {
            auto& t=out.tensors[j];
            check(t.offset%alignment==0,"misaligned tensor "+t.name);
            t.offset=add(t.offset,base);
            auto end=add(t.offset,t.bytes);
            check(end<=r.size && ranges.emplace(t.offset,end).second,"invalid range on "+t.name);
        }
        Bytes prev=base;
        for(auto [begin,end]:ranges) { check(begin>=prev,"overlapping tensors"); prev=end; }
        out.files.push_back(path);
    }
    check(out.bytes && (!expected || out.tensors.size()==expected),"incomplete model");
    return out;
}
} // namespace rdna4
