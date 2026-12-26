#pragma once
#include <rdna4/hardware.hpp>
#include <bit>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace rdna4::gguf_detail {
using U = std::uint32_t;
using Path = std::filesystem::path;

static_assert(std::endian::native == std::endian::little);
inline constexpr Bytes max_metadata_array = 4096; // Entries of an array that inspect() keeps.

inline void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
inline Bytes mul(Bytes a, Bytes b) {
    check(!a || b <= UINT64_MAX / a, "size overflow");
    return a*b;
}
inline Bytes add(Bytes a, Bytes b) {
    check(b <= UINT64_MAX-a, "offset overflow");
    return a+b;
}
class Reader {
    std::ifstream file;
public:
    Bytes pos{}, size;
    explicit Reader(const Path& p) : file(p,std::ios::binary), size(std::filesystem::file_size(p)) {
        check(file.good(),"cannot open shard");
    }
    void read(char* dst, Bytes n) {
        check(n<=size-pos && file.read(dst,static_cast<std::streamsize>(n)).good(),"short read");
        pos+=n;
    }
    template<class T> T get() {
        T value;
        read(reinterpret_cast<char*>(&value),sizeof(T));
        return value;
    }
    std::string str(Bytes max_size = 65536) {
        auto n=get<Bytes>();
        check(n<=max_size,"oversized GGUF string");
        std::string s(static_cast<size_t>(n),0);
        read(s.data(),n);
        return s;
    }
    void skip(Bytes n) {
        check(n<=size-pos,"truncated metadata");
        if (n<1024) { char buf[1024]; read(buf,n); return; }
        file.seekg(static_cast<std::streamoff>(n),std::ios::cur);
        check(file.good(),"seek failed");
        pos+=n;
    }
    void discard(U type) {
        Bytes n=1;
        if (type==9) { type=get<U>(); n=get<Bytes>(); }
        discard(type,n);
    }
    void discard(U type, Bytes n) {
        check(type<13 && type!=9,"invalid GGUF value");
        if (type==8) {
            check(n<=4000000,"too many strings");
            for (Bytes i=0;i<n;++i) skip(get<Bytes>());
        } else {
            constexpr U widths[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
            skip(mul(n,widths[type]));
        }
    }
};
} // namespace rdna4::gguf_detail
