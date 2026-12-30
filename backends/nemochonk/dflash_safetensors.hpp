#pragma once
// A read-only, bounds-checked view of a safetensors file: 8-byte little-endian header length, a JSON header naming each
// tensor's dtype, shape and [begin, end) byte range in the data that follows. The file is memory-mapped (RAII), nothing is
// copied. HIP-free; tests/nemochonk_cpu_test.cpp feeds it synthetic and damaged headers.
#include "dflash_policy.hpp"

#include <rdna4/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nc::df2 {

// A whole file mapped read-only. Move-only.
class MappedReadOnly {
public:
    MappedReadOnly() = default;
    explicit MappedReadOnly(const std::filesystem::path& path) { open(path); }
    MappedReadOnly(const MappedReadOnly&) = delete;
    MappedReadOnly& operator=(const MappedReadOnly&) = delete;
    MappedReadOnly(MappedReadOnly&& o) noexcept { *this = std::move(o); }
    MappedReadOnly& operator=(MappedReadOnly&& o) noexcept {
        if (this != &o) {
            close();
            data_ = std::exchange(o.data_, nullptr);
            size_ = std::exchange(o.size_, 0);
#ifdef _WIN32
            file_ = std::exchange(o.file_, INVALID_HANDLE_VALUE);
            mapping_ = std::exchange(o.mapping_, nullptr);
#endif
        }
        return *this;
    }
    ~MappedReadOnly() { close(); }

    void open(const std::filesystem::path& path) {
        close();
#ifdef _WIN32
        file_ = CreateFileW(path.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path.string());
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file_, &size)) {
            close();
            throw std::runtime_error("cannot size " + path.string());
        }
        size_ = std::size_t(size.QuadPart);
        if (size_) {
            mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!mapping_) {
                close();
                throw std::runtime_error("cannot map " + path.string());
            }
            data_ = static_cast<const std::uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
            if (!data_) {
                close();
                throw std::runtime_error("cannot map a view of " + path.string());
            }
        }
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path.string());
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("cannot size " + path.string());
        }
        size_ = std::size_t(st.st_size);
        if (size_) {
            void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED) {
                ::close(fd);
                size_ = 0;
                throw std::runtime_error("cannot map " + path.string());
            }
            data_ = static_cast<const std::uint8_t*>(p);
        }
        ::close(fd);
#endif
    }
    void close() noexcept {
#ifdef _WIN32
        if (data_) UnmapViewOfFile(data_);
        if (mapping_) CloseHandle(mapping_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
        mapping_ = nullptr;
        file_ = INVALID_HANDLE_VALUE;
#else
        if (data_) munmap(const_cast<std::uint8_t*>(data_), size_);
#endif
        data_ = nullptr;
        size_ = 0;
    }
    std::span<const std::uint8_t> bytes() const noexcept { return {data_, size_}; }
    const std::uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }

private:
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
#endif
};

struct SafeTensorInfo {
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::size_t begin = 0, end = 0; // byte range inside the data section
    std::size_t elements() const {
        std::size_t n = 1;
        for (const auto d : shape) n *= std::size_t(d);
        return n;
    }
};

struct SafeTensorsHeader {
    std::size_t data_offset = 0; // 8 + header length
    std::map<std::string, SafeTensorInfo> tensors;
};

inline std::size_t safetensors_dtype_bytes(const std::string& dtype) {
    if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
    return 0;
}

// Parses and checks the header of a whole file image. Throws std::invalid_argument with the reason.
inline SafeTensorsHeader parse_safetensors_header(std::span<const std::uint8_t> file) {
    const auto fail = [](const std::string& why) -> std::invalid_argument {
        return std::invalid_argument("safetensors: " + why);
    };
    if (file.size() < 8) throw fail("file shorter than its 8-byte header length");
    std::uint64_t n = 0;
    for (int i = 7; i >= 0; --i) n = n << 8 | file[std::size_t(i)];
    if (n < 2 || n > (std::uint64_t(100) << 20) || n > file.size() - 8) throw fail("header length " + std::to_string(n) + " out of range");
    const std::string_view text(reinterpret_cast<const char*>(file.data() + 8), std::size_t(n));
    rdna4::json::Value root;
    try {
        root = rdna4::json::parse(text);
    } catch (const std::exception& e) {
        throw fail(std::string("header is not JSON (") + e.what() + ")");
    }
    const auto* top = root.get_if<rdna4::json::Object>();
    if (!top) throw fail("header is not an object");
    SafeTensorsHeader h;
    h.data_offset = 8 + std::size_t(n);
    const std::size_t data_size = file.size() - h.data_offset;
    for (const auto& [name, value] : *top) {
        if (name == "__metadata__") continue;
        const auto* o = value.get_if<rdna4::json::Object>();
        if (!o) throw fail(name + " is not an object");
        SafeTensorInfo t;
        const auto* dtype = o->contains("dtype") ? o->at("dtype").get_if<std::string>() : nullptr;
        if (!dtype) throw fail(name + ": no dtype");
        t.dtype = *dtype;
        const auto ints = [&](const char* key) {
            const auto* a = o->contains(key) ? o->at(key).get_if<rdna4::json::Array>() : nullptr;
            if (!a) throw fail(name + ": no " + key);
            std::vector<std::int64_t> out;
            for (const auto& e : *a) {
                const auto* num = e.get_if<rdna4::json::Number>();
                if (!num) throw fail(name + ": " + key + " holds a non-number");
                std::int64_t x = -1;
                const auto& s = num->spelling;
                const auto r = std::from_chars(s.data(), s.data() + s.size(), x);
                if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || x < 0) throw fail(name + ": bad " + key + " entry " + s);
                out.push_back(x);
            }
            return out;
        };
        t.shape = ints("shape");
        const auto range = ints("data_offsets");
        if (range.size() != 2) throw fail(name + ": data_offsets needs two entries");
        t.begin = std::size_t(range[0]);
        t.end = std::size_t(range[1]);
        if (t.begin > t.end || t.end > data_size) throw fail(name + ": data_offsets outside the file");
        const std::size_t each = safetensors_dtype_bytes(t.dtype);
        if (!each) throw fail(name + ": unknown dtype " + t.dtype);
        std::size_t count = 1;
        for (const auto d : t.shape) {
            if (d && count > (std::size_t(1) << 40) / std::size_t(d)) throw fail(name + ": shape too large");
            count *= std::size_t(d);
        }
        if (count * each != t.end - t.begin) throw fail(name + ": byte range does not match dtype x shape");
        // BF16 data is read in place through uint16_t pointers: the file offset must be even (the mapping is page-aligned).
        if (t.dtype == "BF16" && (t.begin % 2 != 0 || (h.data_offset + t.begin) % 2 != 0))
            throw fail(name + ": BF16 data at an odd file offset");
        if (!h.tensors.emplace(name, std::move(t)).second) throw fail("duplicate tensor " + name);
    }
    // The data section is the tensors back to back, as the reference writer lays them out and its reader demands: sorted by
    // offset, the first at 0, each starting where the one before ends (no overlap, no gap), the last ending at the file's end.
    std::vector<std::pair<std::size_t, const std::string*>> order;
    order.reserve(h.tensors.size());
    for (const auto& [name, t] : h.tensors) order.emplace_back(t.begin, &name);
    std::sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
        const auto& x = h.tensors.at(*a.second);
        const auto& y = h.tensors.at(*b.second);
        return x.begin != y.begin ? x.begin < y.begin : x.end < y.end;
    });
    std::size_t end = 0;
    for (const auto& [begin, name] : order) {
        const auto& t = h.tensors.at(*name);
        if (t.begin < end) throw fail(*name + ": data_offsets overlap another tensor");
        if (t.begin > end) throw fail(*name + ": gap before data_offsets " + std::to_string(t.begin));
        end = t.end;
    }
    if (end != data_size)
        throw fail("tensor data ends at " + std::to_string(end) + ", the data section is " + std::to_string(data_size) + " bytes");
    return h;
}

// The 81 tensors of the NemoChonk DFlash-2 drafter (HF names, HF [out, in] shapes, all BF16).
struct ExpectedTensor {
    std::string name;
    std::vector<std::int64_t> shape;
};
inline std::vector<ExpectedTensor> nemo_df2_expected_tensors() {
    const std::int64_t E = kHidden, V = kVocab;
    std::vector<ExpectedTensor> t = {
        {"fc.weight", {E, kTapWidth}},
        {"hidden_norm.weight", {E}},
        {"norm.weight", {E}},
        {"candidate_selector.hidden_projection.weight", {kSelRank, E}},
        {"candidate_selector.predecessor_codebook", {V, kSelRank}},
        {"candidate_selector.successor_codebook", {V, kSelRank}},
    };
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        t.push_back({p + "input_layernorm.weight", {E}});
        t.push_back({p + "post_attention_layernorm.weight", {E}});
        t.push_back({p + "attention_conv.base_kernel", {2, kConvTaps, E}});
        t.push_back({p + "mlp_conv.base_kernel", {2, kConvTaps, E}});
        t.push_back({p + "attention_conv.kernel_projection.weight", {kMix, E}});
        t.push_back({p + "mlp_conv.kernel_projection.weight", {kMix, E}});
        t.push_back({p + "self_attn.q_proj.weight", {kQRows, E}});
        t.push_back({p + "self_attn.k_proj.weight", {kKvHeads * kHeadDim, E}});
        t.push_back({p + "self_attn.v_proj.weight", {kKvHeads * kHeadDim, E}});
        t.push_back({p + "self_attn.o_proj.weight", {E, kQRows}});
        t.push_back({p + "self_attn.q_norm.weight", {kHeadDim}});
        t.push_back({p + "self_attn.k_norm.weight", {kHeadDim}});
        t.push_back({p + "mlp.gate_proj.weight", {kFF, E}});
        t.push_back({p + "mlp.up_proj.weight", {kFF, E}});
        t.push_back({p + "mlp.down_proj.weight", {E, kFF}});
    }
    return t;
}

// Exactly the expected tensors (no more, no fewer), BF16, the expected shapes. Throws std::invalid_argument.
inline void validate_nemo_df2(const SafeTensorsHeader& h) {
    const auto expected = nemo_df2_expected_tensors();
    for (const auto& e : expected) {
        const auto it = h.tensors.find(e.name);
        if (it == h.tensors.end()) throw std::invalid_argument("NemoChonk DFlash-2 weights: missing tensor " + e.name);
        if (it->second.dtype != "BF16")
            throw std::invalid_argument("NemoChonk DFlash-2 weights: " + e.name + " is " + it->second.dtype + ", expects BF16");
        if (it->second.shape != e.shape) {
            std::string have;
            for (const auto d : it->second.shape) have += (have.empty() ? "" : ",") + std::to_string(d);
            throw std::invalid_argument("NemoChonk DFlash-2 weights: " + e.name + " has shape [" + have + "]");
        }
    }
    if (h.tensors.size() != expected.size())
        throw std::invalid_argument("NemoChonk DFlash-2 weights: " + std::to_string(h.tensors.size()) + " tensors, expects " +
                                    std::to_string(expected.size()));
}

// The drafter's weights file, mapped and checked.
class DflashWeights {
public:
    explicit DflashWeights(const std::filesystem::path& path) : file_(path) {
        header_ = parse_safetensors_header(file_.bytes());
        validate_nemo_df2(header_);
    }
    const SafeTensorsHeader& header() const { return header_; }
    // BF16 values of a tensor (validated above).
    const std::uint16_t* bf16(const std::string& name) const {
        const auto it = header_.tensors.find(name);
        if (it == header_.tensors.end()) throw std::invalid_argument("NemoChonk DFlash-2 weights: no tensor " + name);
        return reinterpret_cast<const std::uint16_t*>(file_.data() + header_.data_offset + it->second.begin);
    }
    std::size_t elements(const std::string& name) const { return header_.tensors.at(name).elements(); }

private:
    MappedReadOnly file_;
    SafeTensorsHeader header_;
};

} // namespace nc::df2
