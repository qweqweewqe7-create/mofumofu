#pragma once

#include "ggml_quants.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace g4 {

enum class GGUFValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GGUFValue {
    GGUFValType type = GGUFValType::UINT32;
    std::variant<
        uint64_t,
        int64_t,
        double,
        bool,
        std::string,
        std::vector<uint64_t>,
        std::vector<int64_t>,
        std::vector<double>,
        std::vector<bool>,
        std::vector<std::string>
    > data;

    uint64_t as_u64(uint64_t def = 0) const;
    int64_t  as_i64(int64_t def = 0) const;
    double   as_f64(double def = 0.0) const;
    bool     as_bool(bool def = false) const;
    std::string as_str(const std::string & def = "") const;
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t    n_dims = 0;
    int64_t     ne[4]  = {1, 1, 1, 1};
    GGMLType    type   = GGMLType::F32;
    uint64_t    rel_offset = 0; // Offset relative to data_offset
    uint64_t    abs_offset = 0; // Absolute file offset
    size_t      nbytes = 0;
};

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile();
    GGUFFile(const GGUFFile &) = delete;
    GGUFFile & operator=(const GGUFFile &) = delete;

    bool open(const std::string & path, std::string & err);
    void close();

    bool has_kv(const std::string & key) const;
    const GGUFValue * get_kv(const std::string & key) const;

    uint32_t    get_u32(const std::string & key, uint32_t def = 0) const;
    int32_t     get_i32(const std::string & key, int32_t def = 0) const;
    float       get_f32(const std::string & key, float def = 0.0f) const;
    bool        get_bool(const std::string & key, bool def = false) const;
    std::string get_str(const std::string & key, const std::string & def = "") const;
    std::vector<uint32_t> get_u32_arr(const std::string & key) const;
    std::vector<bool>     get_bool_arr(const std::string & key) const;

    const GGUFTensorInfo * find_tensor(const std::string & name) const;
    const std::vector<GGUFTensorInfo> & tensors() const { return tensors_; }
    const std::unordered_map<std::string, GGUFValue> & kvs() const { return kvs_; }

    // Streaming file read (supports >4GB files on Windows without polluting OS Standby RAM mmap)
    bool read_tensor_slice(const GGUFTensorInfo & info, size_t byte_offset, void * dst, size_t nbytes) const;
    bool read_tensor(const GGUFTensorInfo & info, void * dst) const {
        return read_tensor_slice(info, 0, dst, info.nbytes);
    }

    uint32_t version() const { return version_; }
    uint64_t data_offset() const { return data_offset_; }
    uint64_t alignment() const { return alignment_; }
    const std::string & path() const { return path_; }

private:
    std::string path_;
    void *      file_handle_ = nullptr; // FILE*
    uint32_t    version_     = 0;
    uint64_t    alignment_   = 32;
    uint64_t    data_offset_ = 0;

    std::unordered_map<std::string, GGUFValue> kvs_;
    std::vector<GGUFTensorInfo>                tensors_;
    std::unordered_map<std::string, size_t>    tensor_index_;
};

} // namespace g4
