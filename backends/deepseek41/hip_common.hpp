#pragma once

#include <rdna4/runtime/device_clear.hpp>
#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace dsv41 {

class HipError : public std::runtime_error {
public:
    HipError(hipError_t code, const char* operation)
        : std::runtime_error(std::string(operation) + ": " + hipGetErrorString(code)), code(code) {}
    hipError_t code;
};

inline void hip_check(hipError_t status, const char* operation) {
    if (status != hipSuccess) throw HipError(status, operation);
}

#define DSV41_HIP_CHECK(call) ::dsv41::hip_check((call), #call)

class HipDeviceGuard {
public:
    HipDeviceGuard(int device, std::nothrow_t) noexcept {
        if (device < 0) return;
        status_ = hipGetDevice(&previous_);
        if (status_ == hipSuccess && previous_ != device) {
            status_ = hipSetDevice(device);
            changed_ = status_ == hipSuccess;
        }
    }

    explicit HipDeviceGuard(int device) : HipDeviceGuard(device, std::nothrow) {
        DSV41_HIP_CHECK(status_);
    }
    ~HipDeviceGuard() {
        if (changed_) (void)hipSetDevice(previous_);
    }
    HipDeviceGuard(const HipDeviceGuard&) = delete;
    HipDeviceGuard& operator=(const HipDeviceGuard&) = delete;
    bool ok() const { return status_ == hipSuccess; }

private:
    int previous_ = -1;
    hipError_t status_ = hipSuccess;
    bool changed_ = false;
};

struct HipDeviceInfo {
    int device_id = 0;
    std::string name;
    std::string gcn_arch;
    size_t total_vram = 0;
    size_t free_vram = 0;
    int warp_size = 32;
    int multiprocessor_count = 0;
    int pci_bus_id = 0;
    std::string pci_address;
#ifdef _WIN32
    std::array<char, 8> luid{};
    unsigned node_mask = 0;
#endif
};

inline HipDeviceInfo init_hip_device(int device_id, std::string* err = nullptr) {
    HipDeviceInfo info {};
    int count = 0;
    hipError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess || count <= 0) {
        if (err) *err = std::string("hipGetDeviceCount failed: ") + hipGetErrorString(e);
        info.device_id = -1;
        return info;
    }
    if (device_id < 0 || device_id >= count) {
        if (err) *err = "requested GPU id " + std::to_string(device_id) +
                        " out of range (visible GPUs=" + std::to_string(count) + ")";
        info.device_id = -1;
        return info;
    }
    HipDeviceGuard device(device_id);
    hipDeviceProp_t prop {};
    DSV41_HIP_CHECK(hipGetDeviceProperties(&prop, device_id));
    size_t free_b = 0, total_b = 0;
    DSV41_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));

    info.device_id = device_id;
    info.name = prop.name;
    info.gcn_arch = prop.gcnArchName;
    info.total_vram = total_b;
    info.free_vram = free_b;
    info.warp_size = prop.warpSize;
    info.multiprocessor_count = prop.multiProcessorCount;
    info.pci_bus_id = prop.pciBusID;
    char pci_address[32] = {};
    if (hipDeviceGetPCIBusId(pci_address, sizeof(pci_address), device_id) == hipSuccess) {
        info.pci_address = pci_address;
    }
#ifdef _WIN32
    std::memcpy(info.luid.data(), prop.luid, info.luid.size());
    info.node_mask = prop.luidDeviceNodeMask;
#endif
    return info;
}

class HipBuffer {
public:
    HipBuffer() = default;
    ~HipBuffer() { reset(); }

    HipBuffer(const HipBuffer&) = delete;
    HipBuffer& operator=(const HipBuffer&) = delete;
    HipBuffer(HipBuffer&& o) noexcept : ptr_(o.ptr_), bytes_(o.bytes_), device_(o.device_) {
        o.ptr_ = nullptr;
        o.bytes_ = 0;
    }
    HipBuffer& operator=(HipBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_;
            bytes_ = o.bytes_;
            device_ = o.device_;
            o.ptr_ = nullptr;
            o.bytes_ = 0;
        }
        return *this;
    }

    void alloc(size_t bytes) {
        reset();
        if (bytes == 0) return;
        DSV41_HIP_CHECK(hipGetDevice(&device_));
        DSV41_HIP_CHECK(hipMalloc(&ptr_, bytes));
        bytes_ = bytes;
    }

    void alloc_zero(size_t bytes) {
        alloc(bytes);
        if (bytes > 0) DSV41_HIP_CHECK(rdna4::runtime::clear_device(ptr_, bytes));
    }

    void reset() noexcept {
        if (ptr_) {
            HipDeviceGuard guard(device_, std::nothrow);
            if (guard.ok()) (void)hipFree(ptr_);
            ptr_ = nullptr;
            bytes_ = 0;
        }
    }

    void* data() const { return ptr_; }
    template <typename T>
    T* as() const { return static_cast<T*>(ptr_); }
    size_t bytes() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
    int device_ = -1;
};

class HipPinnedBuffer {
public:
    HipPinnedBuffer() = default;
    ~HipPinnedBuffer() { reset(); }

    HipPinnedBuffer(const HipPinnedBuffer&) = delete;
    HipPinnedBuffer& operator=(const HipPinnedBuffer&) = delete;

    void alloc(size_t bytes, unsigned flags = hipHostMallocDefault) {
        reset();
        if (bytes == 0) return;
        DSV41_HIP_CHECK(hipGetDevice(&device_));
        DSV41_HIP_CHECK(hipHostMalloc(&ptr_, bytes, flags));
        bytes_ = bytes;
    }

    void reset() noexcept {
        if (ptr_) {
            HipDeviceGuard guard(device_, std::nothrow);
            if (guard.ok()) (void)hipHostFree(ptr_);
            ptr_ = nullptr;
            bytes_ = 0;
        }
    }

    void* data() const { return ptr_; }
    template <typename T>
    T* as() const { return static_cast<T*>(ptr_); }
    size_t bytes() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
    int device_ = -1;
};

} // namespace dsv41
