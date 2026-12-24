#include "gguf.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>

#ifdef _WIN32
#include <cstdio>
#include <windows.h>
#endif

namespace dsv41 {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF"
constexpr size_t kReadChunk = 16ull << 20;

#ifdef _WIN32
struct UnbufferedShard {
    FileHandle file;
    size_t alignment = 0;
};

struct UnbufferedReadScratch {
    void* allocation = nullptr;
    uint8_t* data = nullptr;
    HANDLE event = nullptr;

    ~UnbufferedReadScratch() {
        if (event) CloseHandle(event);
        if (allocation) VirtualFree(allocation, 0, MEM_RELEASE);
    }

    bool init(size_t alignment, std::string& err) {
        // One alignment unit covers the rounded read; the other covers aligning the buffer.
        allocation = VirtualAlloc(nullptr, kReadChunk + 2 * alignment, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!allocation) {
            err = "VirtualAlloc for unbuffered GGUF scratch failed (err=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        const uintptr_t mask = alignment - 1;
        data = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(allocation) + mask) & ~mask);
        event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!event) {
            err = "CreateEventW for unbuffered GGUF read failed (err=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        return true;
    }

    bool read(const UnbufferedShard& shard, uint64_t off, uint8_t* dst, size_t n, std::string& err) const {
        const uint64_t mask = shard.alignment - 1;
        const uint64_t lo = off & ~mask;
        const uint64_t hi = (off + n + mask) & ~mask;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(lo);
        ov.OffsetHigh = static_cast<DWORD>(lo >> 32);
        ov.hEvent = event;
        ResetEvent(event);
        HANDLE h = shard.file.native_handle();
        DWORD got = 0;
        const BOOL started = ReadFile(h, data, static_cast<DWORD>(hi - lo), &got, &ov);
        DWORD code = started ? ERROR_SUCCESS : GetLastError();
        if (started || code == ERROR_IO_PENDING) {
            code = GetOverlappedResult(h, &ov, &got, TRUE) ? ERROR_SUCCESS : GetLastError();
        }
        if (code != ERROR_SUCCESS) {
            err = "unbuffered ReadFile failed on '" + shard.file.path() + "' at offset " +
                  std::to_string(lo) + " (err=" + std::to_string(code) + ")";
            return false;
        }
        const size_t skip = static_cast<size_t>(off - lo);
        // The trailing sector can be partial at EOF, provided the requested slice is complete.
        if (got < skip + n) {
            err = "short unbuffered read on '" + shard.file.path() + "' at offset " + std::to_string(off);
            return false;
        }
        std::memcpy(dst, data + skip, n);
        return true;
    }
};
#endif

enum GgufValType : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

size_t scalar_byte_size(uint32_t vtype) {
    switch (vtype) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

// Buffered sequential reader backed by FileHandle::pread_all.
class SeqReader {
public:
    explicit SeqReader(const FileHandle& f) : file_(f), buf_(1u << 20) {}

    uint64_t pos() const { return pos_; }

    bool skip(uint64_t n, std::string* err) {
        if (pos_ + n > file_.size()) {
            if (err) *err = "unexpected EOF skipping bytes in " + file_.path();
            return false;
        }
        if (n <= avail()) {
            buf_pos_ += static_cast<size_t>(n);
            pos_ += n;
            return true;
        }
        pos_ += n;
        buf_pos_ = buf_len_ = 0;
        return true;
    }

    bool read_bytes(void* dst, size_t n, std::string* err) {
        auto* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (avail() == 0) {
                if (n >= buf_.size()) {
                    if (!file_.pread_all(pos_, out, n, err)) return false;
                    pos_ += n;
                    return true;
                }
                if (!refill(err)) return false;
            }
            size_t take = std::min(n, avail());
            std::memcpy(out, buf_.data() + buf_pos_, take);
            buf_pos_ += take;
            pos_ += take;
            out += take;
            n -= take;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T& v, std::string* err) {
        return read_bytes(&v, sizeof(T), err);
    }

    bool read_string(std::string& s, std::string* err) {
        uint64_t len = 0;
        if (!read_pod(len, err)) return false;
        if (len > (256ull << 20)) {
            if (err) *err = "unreasonable GGUF string length: " + std::to_string(len);
            return false;
        }
        s.resize(static_cast<size_t>(len));
        if (len > 0 && !read_bytes(s.data(), static_cast<size_t>(len), err)) return false;
        return true;
    }

    bool skip_string(std::string* err) {
        uint64_t len = 0;
        if (!read_pod(len, err)) return false;
        return skip(len, err);
    }

private:
    size_t avail() const { return buf_len_ - buf_pos_; }

    bool refill(std::string* err) {
        if (pos_ >= file_.size()) {
            if (err) *err = "unexpected EOF in " + file_.path();
            return false;
        }
        size_t to_read = static_cast<size_t>(std::min<uint64_t>(buf_.size(), file_.size() - pos_));
        if (!file_.pread_all(pos_, buf_.data(), to_read, err)) return false;
        buf_pos_ = 0;
        buf_len_ = to_read;
        return true;
    }

    const FileHandle& file_;
    std::vector<uint8_t> buf_;
    size_t buf_pos_ = 0;
    size_t buf_len_ = 0;
    uint64_t pos_ = 0;
};

bool skip_gguf_value(SeqReader& r, uint32_t vtype, std::string* err) {
    if (size_t sz = scalar_byte_size(vtype)) {
        return r.skip(sz, err);
    }
    if (vtype == GGUF_TYPE_STRING) {
        return r.skip_string(err);
    }
    if (vtype == GGUF_TYPE_ARRAY) {
        uint32_t etype = 0;
        uint64_t count = 0;
        if (!r.read_pod(etype, err) || !r.read_pod(count, err)) return false;
        if (size_t esz = scalar_byte_size(etype)) {
            return r.skip(esz * count, err);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_gguf_value(r, etype, err)) return false;
        }
        return true;
    }
    if (err) *err = "unsupported GGUF value type " + std::to_string(vtype);
    return false;
}

bool read_gguf_value(SeqReader& r, uint32_t vtype, const std::string& key,
                     const GgufLoadOptions& opts, bool& stored, GgufValue& out, std::string* err) {
    stored = true;
    switch (vtype) {
        case GGUF_TYPE_UINT8:   { uint8_t  v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_TYPE_INT8:    { int8_t   v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_TYPE_UINT16:  { uint16_t v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_TYPE_INT16:   { int16_t  v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_TYPE_UINT32:  { uint32_t v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_TYPE_INT32:   { int32_t  v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_TYPE_UINT64:  { uint64_t v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_TYPE_INT64:   { int64_t  v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_TYPE_FLOAT32: { float    v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_TYPE_FLOAT64: { double   v; if (!r.read_pod(v, err)) return false; out = v; return true; }
        case GGUF_TYPE_BOOL:    { uint8_t  v; if (!r.read_pod(v, err)) return false; out = (v != 0); return true; }
        case GGUF_TYPE_STRING:  { std::string s; if (!r.read_string(s, err)) return false; out = std::move(s); return true; }
        case GGUF_TYPE_ARRAY: {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!r.read_pod(etype, err) || !r.read_pod(count, err)) return false;

            if (etype == GGUF_TYPE_STRING && !opts.load_tokenizer_strings &&
                key.rfind("tokenizer.ggml.", 0) == 0) {
                // Record array length under "<key>.__len" and skip huge string tables for fast inspect.
                stored = false;
                for (uint64_t i = 0; i < count; ++i) {
                    if (!r.skip_string(err)) return false;
                }
                return true;
            }
            if (etype == GGUF_TYPE_INT32) {
                std::vector<int32_t> v(static_cast<size_t>(count));
                if (count > 0 && !r.read_bytes(v.data(), v.size() * sizeof(int32_t), err)) return false;
                out = std::move(v);
                return true;
            }
            if (etype == GGUF_TYPE_UINT32) {
                std::vector<uint32_t> v(static_cast<size_t>(count));
                if (count > 0 && !r.read_bytes(v.data(), v.size() * sizeof(uint32_t), err)) return false;
                out = std::move(v);
                return true;
            }
            if (etype == GGUF_TYPE_INT64) {
                std::vector<int64_t> v(static_cast<size_t>(count));
                if (count > 0 && !r.read_bytes(v.data(), v.size() * sizeof(int64_t), err)) return false;
                out = std::move(v);
                return true;
            }
            if (etype == GGUF_TYPE_UINT64) {
                std::vector<uint64_t> v(static_cast<size_t>(count));
                if (count > 0 && !r.read_bytes(v.data(), v.size() * sizeof(uint64_t), err)) return false;
                out = std::move(v);
                return true;
            }
            if (etype == GGUF_TYPE_FLOAT32) {
                std::vector<float> v(static_cast<size_t>(count));
                if (count > 0 && !r.read_bytes(v.data(), v.size() * sizeof(float), err)) return false;
                out = std::move(v);
                return true;
            }
            if (etype == GGUF_TYPE_STRING) {
                std::vector<std::string> v;
                v.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    std::string s;
                    if (!r.read_string(s, err)) return false;
                    v.push_back(std::move(s));
                }
                out = std::move(v);
                return true;
            }
            // Skip other uncommon array element types safely.
            stored = false;
            if (size_t esz = scalar_byte_size(etype)) {
                return r.skip(esz * count, err);
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_gguf_value(r, etype, err)) return false;
            }
            return true;
        }
        default:
            if (err) *err = "unknown GGUF value type " + std::to_string(vtype) + " for key " + key;
            return false;
    }
}

bool is_auxiliary_gguf(const std::string& path) {
    // Skip standalone mmproj or dspark files when auto-scanning a model folder.
    std::string lower = path;
    size_t slash = lower.find_last_of("/\\");
    if (slash != std::string::npos) lower = lower.substr(slash + 1);
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    });
    return lower.find("mmproj") != std::string::npos || lower.find("dspark") != std::string::npos;
}

} // namespace

const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32:     return "F32";
        case GgmlType::F16:     return "F16";
        case GgmlType::Q4_0:    return "Q4_0";
        case GgmlType::Q4_1:    return "Q4_1";
        case GgmlType::Q5_0:    return "Q5_0";
        case GgmlType::Q5_1:    return "Q5_1";
        case GgmlType::Q8_0:    return "Q8_0";
        case GgmlType::Q8_1:    return "Q8_1";
        case GgmlType::Q2_K:    return "Q2_K";
        case GgmlType::Q3_K:    return "Q3_K";
        case GgmlType::Q4_K:    return "Q4_K";
        case GgmlType::Q5_K:    return "Q5_K";
        case GgmlType::Q6_K:    return "Q6_K";
        case GgmlType::Q8_K:    return "Q8_K";
        case GgmlType::IQ2_XXS: return "IQ2_XXS";
        case GgmlType::IQ2_XS:  return "IQ2_XS";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ1_S:   return "IQ1_S";
        case GgmlType::IQ4_NL:  return "IQ4_NL";
        case GgmlType::IQ3_S:   return "IQ3_S";
        case GgmlType::IQ2_S:   return "IQ2_S";
        case GgmlType::IQ4_XS:  return "IQ4_XS";
        case GgmlType::I8:      return "I8";
        case GgmlType::I16:     return "I16";
        case GgmlType::I32:     return "I32";
        case GgmlType::I64:     return "I64";
        case GgmlType::F64:     return "F64";
        case GgmlType::IQ1_M:   return "IQ1_M";
        case GgmlType::BF16:    return "BF16";
        case GgmlType::MXFP4:   return "MXFP4";
        default:                return "UNKNOWN";
    }
}

size_t ggml_type_block_elems(GgmlType t) {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::I8:
        case GgmlType::I16:
        case GgmlType::I32:
        case GgmlType::I64:
        case GgmlType::F64:     return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q8_1:
        case GgmlType::IQ4_NL:
        case GgmlType::MXFP4:   return 32;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ1_S:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
        case GgmlType::IQ4_XS:
        case GgmlType::IQ1_M:   return 256;
        default:                return 0;
    }
}

size_t ggml_type_block_bytes(GgmlType t) {
    switch (t) {
        case GgmlType::F32:     return 4;
        case GgmlType::F16:     return 2;
        case GgmlType::BF16:    return 2;
        case GgmlType::I8:      return 1;
        case GgmlType::I16:     return 2;
        case GgmlType::I32:     return 4;
        case GgmlType::I64:     return 8;
        case GgmlType::F64:     return 8;
        case GgmlType::Q4_0:    return 18;
        case GgmlType::Q4_1:    return 20;
        case GgmlType::Q5_0:    return 22;
        case GgmlType::Q5_1:    return 24;
        case GgmlType::Q8_0:    return 34;
        case GgmlType::Q8_1:    return 36;
        case GgmlType::Q2_K:    return 84;
        case GgmlType::Q3_K:    return 110;
        case GgmlType::Q4_K:    return 144;
        case GgmlType::Q5_K:    return 176;
        case GgmlType::Q6_K:    return 210;
        case GgmlType::Q8_K:    return 292;
        case GgmlType::IQ2_XXS: return 66;
        case GgmlType::IQ2_XS:  return 74;
        case GgmlType::IQ3_XXS: return 98;
        case GgmlType::IQ1_S:   return 50;
        case GgmlType::IQ4_NL:  return 18;
        case GgmlType::IQ3_S:   return 110;
        case GgmlType::IQ2_S:   return 82;
        case GgmlType::IQ4_XS:  return 136;
        case GgmlType::IQ1_M:   return 56;
        case GgmlType::MXFP4:   return 17;
        default:                return 0;
    }
}

uint64_t ggml_tensor_nbytes(GgmlType t, const uint64_t dims[4], uint32_t n_dims) {
    size_t blk_e = ggml_type_block_elems(t);
    size_t blk_b = ggml_type_block_bytes(t);
    if (blk_e == 0 || blk_b == 0 || n_dims == 0) return 0;
    uint64_t row_bytes = (dims[0] / blk_e) * blk_b;
    uint64_t rows = 1;
    for (uint32_t i = 1; i < n_dims; ++i) rows *= dims[i];
    return row_bytes * rows;
}

bool GgufModel::open(const std::string& path, const GgufLoadOptions& opts, std::string* err) {
#ifdef _WIN32
    // Clones of the previous shards must close before their originals are replaced.
    if (!overlapped_) overlapped_ = std::make_unique<OverlappedShards>();
    {
        std::lock_guard<std::mutex> lock(overlapped_->mu);
        overlapped_->files.clear();
        overlapped_->failed.clear();
    }
#endif
    shards_.clear();
    kv_.clear();
    tensors_.clear();
    tensor_order_.clear();

    std::vector<std::string> files;
    if (is_directory(path)) {
        auto all = list_files_with_suffix(path, ".gguf");
        for (auto& f : all) {
            if (!is_auxiliary_gguf(f)) files.push_back(std::move(f));
        }
        if (files.empty()) {
            if (err) *err = "no model .gguf files found in directory: " + path;
            return false;
        }
    } else {
        files.push_back(path);
    }

    shards_.resize(files.size());
    for (uint32_t i = 0; i < files.size(); ++i) {
        shards_[i].path = files[i];
        if (!shards_[i].file.open_readonly(files[i], err)) return false;
        if (!parse_shard(i, opts, err)) return false;
    }
    return true;
}

bool GgufModel::parse_shard(uint32_t shard_idx, const GgufLoadOptions& opts, std::string* err) {
    GgufShard& sh = shards_[shard_idx];
    SeqReader r(sh.file);

    uint32_t magic = 0;
    if (!r.read_pod(magic, err)) return false;
    if (magic != kGgufMagic) {
        if (err) *err = "invalid GGUF magic in " + sh.path;
        return false;
    }
    if (!r.read_pod(sh.version, err)) return false;
    if (sh.version < 2 || sh.version > 3) {
        if (err) *err = "unsupported GGUF version " + std::to_string(sh.version) + " in " + sh.path;
        return false;
    }
    if (!r.read_pod(sh.n_tensors, err) || !r.read_pod(sh.n_kv, err)) return false;

    sh.alignment = 32;
    for (uint64_t i = 0; i < sh.n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_string(key, err) || !r.read_pod(vtype, err)) return false;

        // Avoid re-reading huge arrays duplicated across split shards (keep shard 0's metadata).
        bool already_have = (shard_idx > 0 && kv_.find(key) != kv_.end() && key != "general.alignment");
        if (already_have) {
            if (!skip_gguf_value(r, vtype, err)) return false;
            continue;
        }

        bool stored = false;
        GgufValue val;
        if (!read_gguf_value(r, vtype, key, opts, stored, val, err)) return false;
        if (stored) {
            if (key == "general.alignment") {
                if (auto* p = std::get_if<uint32_t>(&val)) sh.alignment = *p;
                else if (auto* p64 = std::get_if<uint64_t>(&val)) sh.alignment = *p64;
            }
            kv_[std::move(key)] = std::move(val);
        }
    }

    std::vector<GgufTensorInfo> shard_tensors;
    shard_tensors.reserve(static_cast<size_t>(sh.n_tensors));
    for (uint64_t i = 0; i < sh.n_tensors; ++i) {
        GgufTensorInfo ti {};
        ti.shard_idx = shard_idx;
        if (!r.read_string(ti.name, err) || !r.read_pod(ti.n_dims, err)) return false;
        if (ti.n_dims == 0 || ti.n_dims > 4) {
            if (err) *err = "invalid n_dims=" + std::to_string(ti.n_dims) + " for tensor " + ti.name;
            return false;
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!r.read_pod(ti.dims[d], err)) return false;
        }
        uint32_t raw_type = 0;
        if (!r.read_pod(raw_type, err) || !r.read_pod(ti.rel_offset, err)) return false;
        ti.type = static_cast<GgmlType>(raw_type);
        ti.nbytes = ggml_tensor_nbytes(ti.type, ti.dims, ti.n_dims);
        if (ti.nbytes == 0) {
            if (err) *err = "unsupported ggml type " + std::to_string(raw_type) + " for tensor " + ti.name;
            return false;
        }
        shard_tensors.push_back(std::move(ti));
    }

    uint64_t align = sh.alignment ? sh.alignment : 32;
    sh.data_offset = (r.pos() + align - 1) & ~(align - 1);

    for (auto& ti : shard_tensors) {
        ti.file_offset = sh.data_offset + ti.rel_offset;
        if (ti.file_offset + ti.nbytes > sh.file.size()) {
            if (err) *err = "tensor '" + ti.name + "' exceeds file size in " + sh.path;
            return false;
        }
        tensor_order_.push_back(ti.name);
        tensors_[ti.name] = std::move(ti);
    }
    return true;
}

const GgufTensorInfo* GgufModel::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool GgufModel::read_tensor(const GgufTensorInfo& t, void* dst, std::string* err) const {
    return read_tensor_slice(t, 0, dst, static_cast<size_t>(t.nbytes), err);
}

bool GgufModel::read_tensor_slice(const GgufTensorInfo& t, uint64_t byte_offset, void* dst,
                                  size_t nbytes, std::string* err) const {
    if (t.shard_idx >= shards_.size()) {
        if (err) *err = "invalid shard index for tensor " + t.name;
        return false;
    }
    if (byte_offset + nbytes > t.nbytes) {
        if (err) *err = "slice out of bounds for tensor " + t.name;
        return false;
    }
    return shards_[t.shard_idx].file.pread_all(t.file_offset + byte_offset, dst, nbytes, err);
}

#ifdef _WIN32
bool GgufModel::read_tensor_slices_overlapped(const GgufTensorInfo& t, const uint64_t* byte_offsets,
                                              void* const* dsts, size_t nbytes, size_t count, int max_qd,
                                              std::string* err) const {
    if (count == 0) return true;
    if (t.shard_idx >= shards_.size()) {
        if (err) *err = "invalid shard index for tensor " + t.name;
        return false;
    }
    if (!byte_offsets || !dsts) {
        if (err) *err = "overlapped tensor read without offsets or destinations";
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (byte_offsets[i] > t.nbytes || nbytes > t.nbytes - byte_offsets[i]) {
            if (err) *err = "slice out of bounds for tensor " + t.name;
            return false;
        }
    }
    const FileHandle* clone = nullptr;
    if (overlapped_) {
        std::lock_guard<std::mutex> lock(overlapped_->mu);
        auto& ov = *overlapped_;
        if (ov.files.size() < shards_.size()) {
            ov.files.resize(shards_.size());
            ov.failed.resize(shards_.size(), 0);
        }
        auto& slot = ov.files[t.shard_idx];
        if (!slot && !ov.failed[t.shard_idx]) {
            auto file = std::make_unique<FileHandle>();
            std::string reason;
            if (shards_[t.shard_idx].file.open_overlapped_clone(*file, &reason)) {
                slot = std::move(file);
            } else {
                ov.failed[t.shard_idx] = 1;
                std::fprintf(stderr, "[GGUF] %s; using serial reads\n", reason.c_str());
            }
        }
        // The clone stays open until the model is reopened or destroyed (never while reads run).
        clone = slot.get();
    }
    if (!clone) {
        for (size_t i = 0; i < count; ++i) {
            if (!read_tensor_slice(t, byte_offsets[i], dsts[i], nbytes, err)) return false;
        }
        return true;
    }
    constexpr size_t kStackReqs = 64;
    OverlappedReadReq stack_reqs[kStackReqs];
    std::vector<OverlappedReadReq> heap_reqs;
    OverlappedReadReq* reqs = stack_reqs;
    if (count > kStackReqs) {
        heap_reqs.resize(count);
        reqs = heap_reqs.data();
    }
    for (size_t i = 0; i < count; ++i) reqs[i] = {t.file_offset + byte_offsets[i], dsts[i], nbytes};
    return clone->pread_batch_overlapped(reqs, count, max_qd, err);
}
#endif

bool GgufModel::read_slices_parallel(const std::vector<ReadJob>& jobs, int num_threads,
                                     std::string* err, bool unbuffered, bool* used_unbuffered) const {
    if (used_unbuffered) *used_unbuffered = false;
    struct Piece { const ReadJob* job; size_t off; size_t n; };
    std::vector<Piece> pieces;
    for (const auto& j : jobs) {
        if (j.nbytes == 0) continue;
        if (!j.t || !j.dst) {
            if (err) *err = "GGUF read job is missing a tensor or destination";
            return false;
        }
        const auto& t = *j.t;
        if (t.shard_idx >= shards_.size()) {
            if (err) *err = "invalid shard index for tensor " + t.name;
            return false;
        }
        if (j.byte_offset > t.nbytes || j.nbytes > t.nbytes - j.byte_offset) {
            if (err) *err = "slice out of bounds for tensor " + t.name;
            return false;
        }
        const uint64_t file_size = shards_[t.shard_idx].file.size();
        if (t.file_offset > file_size || j.byte_offset > file_size - t.file_offset ||
            j.nbytes > file_size - t.file_offset - j.byte_offset) {
            if (err) *err = "slice exceeds file size for tensor " + t.name;
            return false;
        }
        for (size_t o = 0; o < j.nbytes;) {
            const size_t n = std::min(kReadChunk, j.nbytes - o);
            pieces.push_back({&j, o, n});
            o += n;
        }
    }
    if (pieces.empty()) return true;

#ifdef _WIN32
    std::vector<UnbufferedShard> direct;
    size_t max_alignment = 0;
    if (unbuffered) {
        direct.resize(shards_.size());
        for (const auto& j : jobs) {
            if (j.nbytes == 0) continue;
            const size_t i = j.t->shard_idx;
            auto& shard = direct[i];
            if (shard.file.is_open()) continue;
            std::string reason;
            if (!shards_[i].file.open_unbuffered_clone(shard.file, shard.alignment, &reason)) {
                std::fprintf(stderr, "[GGUF] %s; using buffered reads\n", reason.c_str());
                direct.clear();
                max_alignment = 0;
                break;
            }
            if (shard.alignment > kReadChunk) {
                if (err) *err = "unbuffered sector alignment exceeds the GGUF read chunk on '" + shard.file.path() + "'";
                return false;
            }
            max_alignment = std::max(max_alignment, shard.alignment);
        }
    }
#else
    (void)unbuffered; // POSIX uses positional reads on the original shard handles.
#endif

    num_threads = static_cast<int>(std::min(pieces.size(), static_cast<size_t>(std::max(1, num_threads))));
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    auto fail = [&](const std::string& message) {
        if (!failed.exchange(true) && err) *err = message;
    };
    auto worker = [&]() {
        std::string e;
#ifdef _WIN32
        UnbufferedReadScratch scratch;
        if (max_alignment > 0 && !scratch.init(max_alignment, e)) {
            fail(e);
            return;
        }
#endif
        while (!failed.load(std::memory_order_relaxed)) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= pieces.size()) break;
            const Piece& p = pieces[i];
            const auto& t = *p.job->t;
            const uint64_t off = t.file_offset + p.job->byte_offset + p.off;
            auto* dst = static_cast<uint8_t*>(p.job->dst) + p.off;
#ifdef _WIN32
            const bool ok = max_alignment > 0 ? scratch.read(direct[t.shard_idx], off, dst, p.n, e)
                                              : shards_[t.shard_idx].file.pread_all(off, dst, p.n, &e);
#else
            const bool ok = shards_[t.shard_idx].file.pread_all(off, dst, p.n, &e);
#endif
            if (!ok) {
                fail(e);
                break;
            }
        }
    };
    std::vector<std::jthread> th;
    for (int t = 1; t < num_threads; ++t) th.emplace_back(worker);
    worker();
    for (auto& t : th) t.join();
    const bool ok = !failed.load();
#ifdef _WIN32
    if (used_unbuffered) *used_unbuffered = ok && max_alignment > 0;
#endif
    return ok;
}

const uint8_t* GgufModel::map_tensor_readonly(const GgufTensorInfo& t, std::string* err) {
    if (t.shard_idx >= shards_.size()) {
        if (err) *err = "invalid shard index for tensor " + t.name;
        return nullptr;
    }
    const uint8_t* base = shards_[t.shard_idx].file.map_readonly(err);
    if (!base) return nullptr;
    return base + t.file_offset;
}

bool GgufModel::get_u32(const std::string& key, uint32_t& out) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return false;
    if (auto* p = std::get_if<uint32_t>(&it->second)) { out = *p; return true; }
    if (auto* p = std::get_if<int32_t>(&it->second))  { out = static_cast<uint32_t>(*p); return true; }
    if (auto* p = std::get_if<uint64_t>(&it->second)) { out = static_cast<uint32_t>(*p); return true; }
    return false;
}

bool GgufModel::get_i32(const std::string& key, int32_t& out) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return false;
    if (auto* p = std::get_if<int32_t>(&it->second))  { out = *p; return true; }
    if (auto* p = std::get_if<uint32_t>(&it->second)) { out = static_cast<int32_t>(*p); return true; }
    if (auto* p = std::get_if<int64_t>(&it->second))  { out = static_cast<int32_t>(*p); return true; }
    return false;
}

bool GgufModel::get_u64(const std::string& key, uint64_t& out) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return false;
    if (auto* p = std::get_if<uint64_t>(&it->second)) { out = *p; return true; }
    if (auto* p = std::get_if<uint32_t>(&it->second)) { out = *p; return true; }
    if (auto* p = std::get_if<int64_t>(&it->second))  { out = static_cast<uint64_t>(*p); return true; }
    return false;
}

bool GgufModel::get_f32(const std::string& key, float& out) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return false;
    if (auto* p = std::get_if<float>(&it->second))  { out = *p; return true; }
    if (auto* p = std::get_if<double>(&it->second)) { out = static_cast<float>(*p); return true; }
    return false;
}

bool GgufModel::get_str(const std::string& key, std::string& out) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return false;
    if (auto* p = std::get_if<std::string>(&it->second)) { out = *p; return true; }
    return false;
}

bool GgufModel::get_u32_array(const std::string& key, std::vector<uint32_t>& out) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return false;
    if (auto* p = std::get_if<std::vector<uint32_t>>(&it->second)) { out = *p; return true; }
    if (auto* p = std::get_if<std::vector<int32_t>>(&it->second)) {
        out.resize(p->size());
        for (size_t i = 0; i < p->size(); ++i) out[i] = static_cast<uint32_t>((*p)[i]);
        return true;
    }
    return false;
}

bool GgufModel::get_i32_array(const std::string& key, std::vector<int32_t>& out) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return false;
    if (auto* p = std::get_if<std::vector<int32_t>>(&it->second)) { out = *p; return true; }
    return false;
}

bool GgufModel::get_i64_array(const std::string& key, std::vector<int64_t>& out) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return false;
    if (auto* p = std::get_if<std::vector<int64_t>>(&it->second)) { out = *p; return true; }
    if (auto* p = std::get_if<std::vector<uint64_t>>(&it->second)) {
        out.resize(p->size());
        for (size_t i = 0; i < p->size(); ++i) out[i] = static_cast<int64_t>((*p)[i]);
        return true;
    }
    return false;
}

bool GgufModel::get_f32_array(const std::string& key, std::vector<float>& out) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return false;
    if (auto* p = std::get_if<std::vector<float>>(&it->second)) { out = *p; return true; }
    return false;
}

bool GgufModel::get_str_array(const std::string& key, std::vector<std::string>& out) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return false;
    if (auto* p = std::get_if<std::vector<std::string>>(&it->second)) { out = *p; return true; }
    return false;
}

} // namespace dsv41
