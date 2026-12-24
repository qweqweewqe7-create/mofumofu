#pragma once
// Shared pieces of the encoders: HIP helpers and the weight store. Weights stay in pinned host memory, laid out in units
// that are streamed to the GPU one at a time.
#include "../../src/vision/mmproj.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rdna4::vision {
inline void check(hipError_t status, const char* what) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string("vision encoder: ") + what + ": " + hipGetErrorString(status));
}
inline int round_up(int value, int step) { return (value + step - 1) / step * step; }

class DeviceScope {
public:
    explicit DeviceScope(int device) {
        check(hipGetDevice(&previous_), "current device");
        check(hipSetDevice(device), "select device");
    }
    ~DeviceScope() { (void)hipSetDevice(previous_); }
    DeviceScope(const DeviceScope&) = delete;
private:
    int previous_{};
};

template <class T> class Memory {
public:
    Memory() = default;
    Memory(const Memory&) = delete;
    ~Memory() {
        if (!data_) return;
        if (host_) (void)hipHostFree(data_);
        else (void)hipFree(data_);
    }
    void device(std::size_t count) { check(hipMalloc(&data_, count * sizeof(T)), "allocate VRAM"); }
    void host(std::size_t count) { check(hipHostMalloc(&data_, count * sizeof(T), 0), "allocate pinned memory"); host_ = true; }
    T* get() const { return static_cast<T*>(data_); }
    operator T*() const { return get(); }
private:
    void* data_{};
    bool host_{};
};

// Offsets are relative to the unit that holds the tensor.
struct Matrix {
    static constexpr std::size_t none = ~std::size_t{};
    std::size_t weight{}, bias{none};
    int columns{}, depth{}; // FP16 rows of `depth` elements, zero-padded to kDepthAlign.
};
struct Unit { std::size_t begin{}, bytes{}; };
// A matrix of the file. Its row r becomes row rows[r], unless rows is empty.
struct Part {
    Part(std::string tensor, std::vector<int> order = {}, float factor = 1)
        : name(std::move(tensor)), rows(std::move(order)), scale(factor) {}
    Part(const char* tensor) : name(tensor) {}
    std::string name;
    std::vector<int> rows;
    float scale;
};

class WeightStore {
public:
    explicit WeightStore(VisionFile file) : file_(std::move(file)) {}

    // Tensors named inside `body` are laid out next to each other.
    template <class Body> Unit unit(Body&& body) {
        begin_ = size_;
        body();
        return {begin_, size_ - begin_};
    }
    // `count` FP32 values from element `first` on, of a tensor with `total` elements (default: exactly these).
    std::size_t vector(const std::string& name, std::size_t count, std::size_t first = 0, std::size_t total = 0);
    // Adds another tensor to the vector placed last.
    void add_to_last(const std::string& name);
    // Element i of a row becomes element inputs[i], unless inputs is empty.
    Matrix matrix(const Part& part, int columns, int depth, bool bias, const std::vector<int>& inputs = {});
    // Several matrices of the same shape as one, `block` rows from each in turn. Biases need block == columns.
    Matrix stack(const std::vector<Part>& parts, int columns, int depth, int block, bool bias = false,
                 const std::vector<int>& inputs = {});

    void load(); // Reads and converts everything placed so far.
    std::size_t bytes() const { return size_; }
    const std::byte* host(std::size_t begin) const { return data_ + begin; }
    void upload(hipStream_t stream, std::size_t begin, std::size_t bytes, void* to) const {
        check(hipMemcpyAsync(to, data_ + begin, bytes, hipMemcpyHostToDevice, stream), "upload weights");
    }
    void upload(hipStream_t stream, const Unit& unit, void* to) const { upload(stream, unit.begin, unit.bytes, to); }

private:
    struct Job {
        const VisionTensor *tensor{}, *add{};
        std::size_t to{}, first{}, count{};
        int row{}, stride{};        // Elements per row, in the file and in memory.
        int block{}, step{};        // Row r goes to r / block * step + r % block.
        bool half{};
        std::vector<int> rows, inputs; // New places of the rows (or the elements of a vector) and of a row's elements.
        float scale{1};
    };
    const VisionTensor& shaped(const std::string& name, int columns, int depth) const;
    std::size_t place(std::size_t bytes);

    VisionFile file_;
    std::vector<Job> jobs_;
    std::size_t size_{}, begin_{};
    Memory<std::byte> data_;
};

// Streams the units of a WeightStore through two device buffers: while the GPU computes with one unit, the next one is
// on its way over PCIe.
class UnitStream {
public:
    ~UnitStream();
    void open(std::size_t slot_bytes); // On the selected device.
    // The device copy of `now`, for work enqueued on `stream` until the next call. `after`, if any, starts uploading and
    // must be the next call's unit.
    const std::byte* next(const WeightStore& store, hipStream_t stream, const Unit& now, const Unit* after);
private:
    struct Slot { Memory<std::byte> data; hipEvent_t uploaded{}, used{}; const Unit* unit{}; };
    void upload(const WeightStore& store, const Unit& unit, Slot& slot);
    Slot slots_[2];
    int current_{};
    hipStream_t copies_{};
};
} // namespace rdna4::vision
