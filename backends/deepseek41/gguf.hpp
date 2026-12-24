#pragma once

#include "platform.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace dsv41 {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    MXFP4   = 39,
    UNKNOWN = 0xFFFFFFFFu,
};

const char* ggml_type_name(GgmlType t);
size_t ggml_type_block_elems(GgmlType t);
size_t ggml_type_block_bytes(GgmlType t);
uint64_t ggml_tensor_nbytes(GgmlType t, const uint64_t dims[4], uint32_t n_dims);

using GgufValue = std::variant<
    uint8_t, int8_t, uint16_t, int16_t,
    uint32_t, int32_t, uint64_t, int64_t,
    float, double, bool, std::string,
    std::vector<int32_t>,
    std::vector<uint32_t>,
    std::vector<int64_t>,
    std::vector<uint64_t>,
    std::vector<float>,
    std::vector<std::string>
>;

struct GgufTensorInfo {
    std::string name;
    uint32_t shard_idx = 0;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1}; // GGUF order: dims[0] = innermost (ne0)
    GgmlType type = GgmlType::UNKNOWN;
    uint64_t rel_offset = 0;   // offset from shard data_offset
    uint64_t file_offset = 0;  // absolute byte offset inside shard file
    uint64_t nbytes = 0;

    uint64_t nelements() const {
        uint64_t n = 1;
        for (uint32_t i = 0; i < n_dims; ++i) n *= dims[i];
        return n;
    }
};

struct GgufShard {
    std::string path;
    FileHandle file;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    uint64_t alignment = 32;
    uint64_t data_offset = 0;
};

struct GgufLoadOptions {
    // Loading 129k tokenizer string tokens takes ~30ms; skip when only inspecting weights.
    bool load_tokenizer_strings = false;
};

class GgufModel {
public:
    // Opens either a directory containing split *.gguf shards or a single .gguf file.
    bool open(const std::string& path, const GgufLoadOptions& opts = {}, std::string* err = nullptr);

    const std::vector<GgufShard>& shards() const { return shards_; }
    const std::unordered_map<std::string, GgufValue>& kv() const { return kv_; }
    const std::unordered_map<std::string, GgufTensorInfo>& tensors() const { return tensors_; }
    const std::vector<std::string>& tensor_order() const { return tensor_order_; }

    const GgufTensorInfo* find_tensor(const std::string& name) const;
    bool read_tensor(const GgufTensorInfo& t, void* dst, std::string* err = nullptr) const;
    bool read_tensor_slice(const GgufTensorInfo& t, uint64_t byte_offset, void* dst, size_t nbytes,
                           std::string* err = nullptr) const;

    // One piece of a batched read: nbytes of tensor t starting at byte_offset, into dst.
    struct ReadJob {
        const GgufTensorInfo* t = nullptr;
        uint64_t byte_offset = 0;
        void* dst = nullptr;
        size_t nbytes = 0;
    };
    // Reads all jobs with num_threads threads, splitting them into <= 16 MiB positional reads,
    // so the NVMe sees a deep queue instead of one small read at a time.
    // Windows unbuffered reads fall back to buffered reads if a shard cannot be reopened.
    // used_unbuffered reports whether the entire batch was successfully read unbuffered.
    bool read_slices_parallel(const std::vector<ReadJob>& jobs, int num_threads,
                              std::string* err = nullptr, bool unbuffered = false,
                              bool* used_unbuffered = nullptr) const;

#ifdef _WIN32
    // Reads `count` slices of nbytes each (tensor byte offsets byte_offsets[i] into dsts[i]) with up to
    // max_qd overlapped reads in flight on a lazily opened buffered overlapped clone of the tensor's shard
    // (cached per shard, closed with the model). Falls back to serial positional reads if the clone
    // cannot be opened. Same bytes as read_tensor_slice per slice. Thread-safe.
    bool read_tensor_slices_overlapped(const GgufTensorInfo& t, const uint64_t* byte_offsets, void* const* dsts,
                                       size_t nbytes, size_t count, int max_qd, std::string* err = nullptr) const;
#endif

    // See FileHandle::warm_range (the tensor's shard must already be mapped).
    bool warm_tensor_slice(const GgufTensorInfo& t, uint64_t byte_offset, size_t nbytes,
                           void* scratch, size_t scratch_bytes) const {
        if (t.shard_idx >= shards_.size()) return false;
        return shards_[t.shard_idx].file.warm_range(t.file_offset + byte_offset, nbytes, scratch, scratch_bytes);
    }

    // Zero-copy read-only pointer into mmap'd shard for a tensor (maps shard on first call).
    const uint8_t* map_tensor_readonly(const GgufTensorInfo& t, std::string* err = nullptr);

    // Metadata typed getters
    bool has_kv(const std::string& key) const { return kv_.find(key) != kv_.end(); }
    bool get_u32(const std::string& key, uint32_t& out) const;
    bool get_i32(const std::string& key, int32_t& out) const;
    bool get_u64(const std::string& key, uint64_t& out) const;
    bool get_f32(const std::string& key, float& out) const;
    bool get_str(const std::string& key, std::string& out) const;
    bool get_u32_array(const std::string& key, std::vector<uint32_t>& out) const;
    bool get_i32_array(const std::string& key, std::vector<int32_t>& out) const;
    bool get_i64_array(const std::string& key, std::vector<int64_t>& out) const;
    bool get_f32_array(const std::string& key, std::vector<float>& out) const;
    bool get_str_array(const std::string& key, std::vector<std::string>& out) const;

private:
    bool parse_shard(uint32_t shard_idx, const GgufLoadOptions& opts, std::string* err);

    std::vector<GgufShard> shards_;
    std::unordered_map<std::string, GgufValue> kv_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
    std::vector<std::string> tensor_order_;

#ifdef _WIN32
    // Lazily opened overlapped clones per shard (read_tensor_slices_overlapped). Behind a pointer so the
    // model stays movable; the FileHandles close their handles when the model is destroyed or reopened.
    struct OverlappedShards {
        std::mutex mu;
        std::vector<std::unique_ptr<FileHandle>> files;  // [shard], nullptr until opened
        std::vector<uint8_t> failed;                     // [shard], 1 = clone failed (serial fallback)
    };
    std::unique_ptr<OverlappedShards> overlapped_ = std::make_unique<OverlappedShards>();
#endif
};

} // namespace dsv41
