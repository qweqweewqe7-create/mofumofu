#include "gguf.hpp"

#include <cstdio>
#include <cstring>

namespace g4 {

namespace {

bool read_exact(FILE * f, void * dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, f) == n;
}

template <typename T>
bool read_pod(FILE * f, T & v) {
    return read_exact(f, &v, sizeof(T));
}

bool seek64(FILE * f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (int64_t)off, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t)off, SEEK_SET) == 0;
#endif
}

uint64_t tell64(FILE * f) {
#if defined(_WIN32)
    return (uint64_t)_ftelli64(f);
#else
    return (uint64_t)ftello(f);
#endif
}

bool read_string(FILE * f, std::string & out) {
    uint64_t len = 0;
    if (!read_pod(f, len)) return false;
    if (len > (1ull << 30)) return false;
    out.resize((size_t)len);
    return read_exact(f, out.data(), (size_t)len);
}

bool skip_string(FILE * f) {
    uint64_t len = 0;
    if (!read_pod(f, len)) return false;
    return seek64(f, tell64(f) + len);
}

bool read_scalar(FILE * f, GGUFValType t, GGUFValue & out) {
    out.type = t;
    switch (t) {
        case GGUFValType::UINT8:   { uint8_t  v; if (!read_pod(f, v)) return false; out.data = (uint64_t)v; return true; }
        case GGUFValType::INT8:    { int8_t   v; if (!read_pod(f, v)) return false; out.data = (int64_t)v;  return true; }
        case GGUFValType::UINT16:  { uint16_t v; if (!read_pod(f, v)) return false; out.data = (uint64_t)v; return true; }
        case GGUFValType::INT16:   { int16_t  v; if (!read_pod(f, v)) return false; out.data = (int64_t)v;  return true; }
        case GGUFValType::UINT32:  { uint32_t v; if (!read_pod(f, v)) return false; out.data = (uint64_t)v; return true; }
        case GGUFValType::INT32:   { int32_t  v; if (!read_pod(f, v)) return false; out.data = (int64_t)v;  return true; }
        case GGUFValType::UINT64:  { uint64_t v; if (!read_pod(f, v)) return false; out.data = v;           return true; }
        case GGUFValType::INT64:   { int64_t  v; if (!read_pod(f, v)) return false; out.data = v;           return true; }
        case GGUFValType::FLOAT32: { float    v; if (!read_pod(f, v)) return false; out.data = (double)v;   return true; }
        case GGUFValType::FLOAT64: { double   v; if (!read_pod(f, v)) return false; out.data = v;           return true; }
        case GGUFValType::BOOL:    { uint8_t  v; if (!read_pod(f, v)) return false; out.data = (v != 0);    return true; }
        case GGUFValType::STRING:  { std::string s; if (!read_string(f, s)) return false; out.data = std::move(s); return true; }
        default: return false;
    }
}

bool read_value(FILE * f, const std::string & key, GGUFValType t, GGUFValue & out) {
    if (t != GGUFValType::ARRAY) {
        // Skip huge tokenizer chat_template / merges if unnecessary? Keep strings, skip huge tokenizer arrays.
        return read_scalar(f, t, out);
    }
    out.type = GGUFValType::ARRAY;
    uint32_t elem_type_raw = 0;
    uint64_t count = 0;
    if (!read_pod(f, elem_type_raw) || !read_pod(f, count)) return false;
    const auto elem_type = (GGUFValType)elem_type_raw;

    // Tokenizer vocab/merges arrays can have 262k+ strings; skip storing them in KV map to keep open <2ms
    const bool skip_large_tokenizer = (key.rfind("tokenizer.ggml.", 0) == 0 && count > 1024);

    if (elem_type == GGUFValType::STRING) {
        if (skip_large_tokenizer) {
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_string(f)) return false;
            }
            out.data = std::vector<std::string>{};
            return true;
        }
        std::vector<std::string> arr;
        arr.resize((size_t)count);
        for (uint64_t i = 0; i < count; ++i) {
            if (!read_string(f, arr[(size_t)i])) return false;
        }
        out.data = std::move(arr);
        return true;
    }

    if (elem_type == GGUFValType::BOOL) {
        std::vector<bool> arr((size_t)count, false);
        for (uint64_t i = 0; i < count; ++i) {
            uint8_t v = 0;
            if (!read_pod(f, v)) return false;
            arr[(size_t)i] = (v != 0);
        }
        out.data = std::move(arr);
        return true;
    }

    // Numeric arrays
    if (elem_type == GGUFValType::UINT8 || elem_type == GGUFValType::UINT16 ||
        elem_type == GGUFValType::UINT32 || elem_type == GGUFValType::UINT64) {
        size_t esz = (elem_type == GGUFValType::UINT8) ? 1 : (elem_type == GGUFValType::UINT16) ? 2 : (elem_type == GGUFValType::UINT32) ? 4 : 8;
        if (skip_large_tokenizer) {
            out.data = std::vector<uint64_t>{};
            return seek64(f, tell64(f) + count * esz);
        }
        std::vector<uint64_t> arr((size_t)count);
        for (uint64_t i = 0; i < count; ++i) {
            GGUFValue tmp;
            if (!read_scalar(f, elem_type, tmp)) return false;
            arr[(size_t)i] = std::get<uint64_t>(tmp.data);
        }
        out.data = std::move(arr);
        return true;
    }

    if (elem_type == GGUFValType::INT8 || elem_type == GGUFValType::INT16 ||
        elem_type == GGUFValType::INT32 || elem_type == GGUFValType::INT64) {
        size_t esz = (elem_type == GGUFValType::INT8) ? 1 : (elem_type == GGUFValType::INT16) ? 2 : (elem_type == GGUFValType::INT32) ? 4 : 8;
        if (skip_large_tokenizer) {
            out.data = std::vector<int64_t>{};
            return seek64(f, tell64(f) + count * esz);
        }
        std::vector<int64_t> arr((size_t)count);
        for (uint64_t i = 0; i < count; ++i) {
            GGUFValue tmp;
            if (!read_scalar(f, elem_type, tmp)) return false;
            arr[(size_t)i] = std::get<int64_t>(tmp.data);
        }
        out.data = std::move(arr);
        return true;
    }

    if (elem_type == GGUFValType::FLOAT32 || elem_type == GGUFValType::FLOAT64) {
        size_t esz = (elem_type == GGUFValType::FLOAT32) ? 4 : 8;
        if (skip_large_tokenizer) {
            out.data = std::vector<double>{};
            return seek64(f, tell64(f) + count * esz);
        }
        std::vector<double> arr((size_t)count);
        for (uint64_t i = 0; i < count; ++i) {
            GGUFValue tmp;
            if (!read_scalar(f, elem_type, tmp)) return false;
            arr[(size_t)i] = std::get<double>(tmp.data);
        }
        out.data = std::move(arr);
        return true;
    }

    return false;
}

} // namespace

uint64_t GGUFValue::as_u64(uint64_t def) const {
    if (auto * p = std::get_if<uint64_t>(&data)) return *p;
    if (auto * p = std::get_if<int64_t>(&data))  return (uint64_t)*p;
    return def;
}

int64_t GGUFValue::as_i64(int64_t def) const {
    if (auto * p = std::get_if<int64_t>(&data))  return *p;
    if (auto * p = std::get_if<uint64_t>(&data)) return (int64_t)*p;
    return def;
}

double GGUFValue::as_f64(double def) const {
    if (auto * p = std::get_if<double>(&data))   return *p;
    if (auto * p = std::get_if<uint64_t>(&data)) return (double)*p;
    if (auto * p = std::get_if<int64_t>(&data))  return (double)*p;
    return def;
}

bool GGUFValue::as_bool(bool def) const {
    if (auto * p = std::get_if<bool>(&data))     return *p;
    if (auto * p = std::get_if<uint64_t>(&data)) return *p != 0;
    return def;
}

std::string GGUFValue::as_str(const std::string & def) const {
    if (auto * p = std::get_if<std::string>(&data)) return *p;
    return def;
}

GGUFFile::~GGUFFile() {
    close();
}

void GGUFFile::close() {
    if (file_handle_) {
        std::fclose((FILE *)file_handle_);
        file_handle_ = nullptr;
    }
    kvs_.clear();
    tensors_.clear();
    tensor_index_.clear();
}

bool GGUFFile::open(const std::string & path, std::string & err) {
    close();
    path_ = path;
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "Failed to open GGUF file: " + path;
        return false;
    }
    file_handle_ = f;

    char magic[4] = {};
    if (!read_exact(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "Invalid GGUF magic header in: " + path;
        close();
        return false;
    }

    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!read_pod(f, version_) || !read_pod(f, n_tensors) || !read_pod(f, n_kv)) {
        err = "Truncated GGUF header";
        close();
        return false;
    }
    if (version_ < 2 || version_ > 3) {
        err = "Unsupported GGUF version: " + std::to_string(version_);
        close();
        return false;
    }

    kvs_.reserve((size_t)n_kv);
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_string(f, key) || !read_pod(f, vtype)) {
            err = "Failed reading GGUF KV key at index " + std::to_string(i);
            close();
            return false;
        }
        GGUFValue val;
        if (!read_value(f, key, (GGUFValType)vtype, val)) {
            err = "Failed reading GGUF KV value for key: " + key;
            close();
            return false;
        }
        kvs_.emplace(std::move(key), std::move(val));
    }

    alignment_ = get_u32("general.alignment", 32);
    if (alignment_ == 0) alignment_ = 32;

    tensors_.resize((size_t)n_tensors);
    tensor_index_.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto & ti = tensors_[(size_t)i];
        uint32_t ttype = 0;
        if (!read_string(f, ti.name) || !read_pod(f, ti.n_dims) || ti.n_dims > 4) {
            err = "Invalid GGUF tensor header at index " + std::to_string(i);
            close();
            return false;
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            uint64_t dim = 1;
            if (!read_pod(f, dim)) {
                err = "Truncated tensor dims for " + ti.name;
                close();
                return false;
            }
            ti.ne[d] = (int64_t)dim;
        }
        for (uint32_t d = ti.n_dims; d < 4; ++d) ti.ne[d] = 1;
        if (!read_pod(f, ttype) || !read_pod(f, ti.rel_offset)) {
            err = "Truncated tensor type/offset for " + ti.name;
            close();
            return false;
        }
        ti.type = (GGMLType)ttype;
        const size_t row_bytes = ggml_row_bytes(ti.type, ti.ne[0]);
        ti.nbytes = row_bytes * (size_t)ti.ne[1] * (size_t)ti.ne[2] * (size_t)ti.ne[3];
        tensor_index_[ti.name] = (size_t)i;
    }

    const uint64_t pos = tell64(f);
    data_offset_ = (pos + alignment_ - 1) & ~(alignment_ - 1);
    for (auto & ti : tensors_) {
        ti.abs_offset = data_offset_ + ti.rel_offset;
    }
    return true;
}

bool GGUFFile::has_kv(const std::string & key) const {
    return kvs_.find(key) != kvs_.end();
}

const GGUFValue * GGUFFile::get_kv(const std::string & key) const {
    auto it = kvs_.find(key);
    return (it == kvs_.end()) ? nullptr : &it->second;
}

uint32_t GGUFFile::get_u32(const std::string & key, uint32_t def) const {
    auto * v = get_kv(key);
    return v ? (uint32_t)v->as_u64(def) : def;
}

int32_t GGUFFile::get_i32(const std::string & key, int32_t def) const {
    auto * v = get_kv(key);
    return v ? (int32_t)v->as_i64(def) : def;
}

float GGUFFile::get_f32(const std::string & key, float def) const {
    auto * v = get_kv(key);
    return v ? (float)v->as_f64(def) : def;
}

bool GGUFFile::get_bool(const std::string & key, bool def) const {
    auto * v = get_kv(key);
    return v ? v->as_bool(def) : def;
}

std::string GGUFFile::get_str(const std::string & key, const std::string & def) const {
    auto * v = get_kv(key);
    return v ? v->as_str(def) : def;
}

std::vector<uint32_t> GGUFFile::get_u32_arr(const std::string & key) const {
    std::vector<uint32_t> res;
    auto * v = get_kv(key);
    if (!v) return res;
    if (auto * p = std::get_if<std::vector<uint64_t>>(&v->data)) {
        res.reserve(p->size());
        for (auto x : *p) res.push_back((uint32_t)x);
    } else if (auto * p2 = std::get_if<std::vector<int64_t>>(&v->data)) {
        res.reserve(p2->size());
        for (auto x : *p2) res.push_back((uint32_t)x);
    }
    return res;
}

std::vector<bool> GGUFFile::get_bool_arr(const std::string & key) const {
    auto * v = get_kv(key);
    if (!v) return {};
    if (auto * p = std::get_if<std::vector<bool>>(&v->data)) return *p;
    if (auto * p2 = std::get_if<std::vector<uint64_t>>(&v->data)) {
        std::vector<bool> r(p2->size());
        for (size_t i = 0; i < p2->size(); ++i) r[i] = ((*p2)[i] != 0);
        return r;
    }
    return {};
}

const GGUFTensorInfo * GGUFFile::find_tensor(const std::string & name) const {
    auto it = tensor_index_.find(name);
    return (it == tensor_index_.end()) ? nullptr : &tensors_[it->second];
}

bool GGUFFile::read_tensor_slice(const GGUFTensorInfo & info, size_t byte_offset, void * dst, size_t nbytes) const {
    if (!file_handle_ || byte_offset + nbytes > info.nbytes) return false;
    FILE * f = (FILE *)file_handle_;
    if (!seek64(f, info.abs_offset + byte_offset)) return false;
    return read_exact(f, dst, nbytes);
}

} // namespace g4
