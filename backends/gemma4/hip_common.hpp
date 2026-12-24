#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <string>

namespace g4 {

inline bool hip_check(hipError_t err, const char * expr, const char * file, int line, std::string & out_err) {
    if (err == hipSuccess) return true;
    char buf[512];
    std::snprintf(buf, sizeof(buf), "HIP error %d (%s) at %s:%d in %s",
        (int)err, hipGetErrorString(err), file, line, expr);
    out_err = buf;
    return false;
}

#define G4_HIP_CHECK(expr, err_str) do { \
    if (!g4::hip_check((expr), #expr, __FILE__, __LINE__, (err_str))) return false; \
} while (0)

#define G4_HIP_CHECK_RET(expr, err_str, ret_val) do { \
    if (!g4::hip_check((expr), #expr, __FILE__, __LINE__, (err_str))) return (ret_val); \
} while (0)

// Host-pinned double-buffered AllReduce ring shared across 2 GPUs (no P2P required on Windows WDDM).
struct TP2AllReduceRing {
    static constexpr int kMaxBlocks = 16;
    static constexpr int kSlots     = 8;

    size_t   slot_elems = 0;       // Max float elements per slot (e.g., 256 * 5376)
    float *  host_buf[2] = {nullptr, nullptr}; // host_buf[r] written by rank r, read by peer
    float *  dev_buf[2]  = {nullptr, nullptr}; // device-mapped pointer for host_buf[r]
    int *    host_sig    = nullptr; // [kSlots][2][kMaxBlocks] arrival tokens
    int *    dev_sig     = nullptr;
    int *    host_err    = nullptr; // [2] timeout error words
    int *    dev_err     = nullptr;
    uint64_t timeout_ticks[2] = {0, 0};
    int32_t  token_seq   = 1;

    bool init(int dev0, int dev1, size_t max_elems, int timeout_ms, std::string & err) {
        release();
        slot_elems = max_elems;
        const size_t buf_bytes = (size_t)kSlots * slot_elems * sizeof(float);
        const size_t sig_bytes = (size_t)kSlots * 2 * kMaxBlocks * sizeof(int);
        const size_t err_bytes = 2 * sizeof(int);

        G4_HIP_CHECK(hipSetDevice(dev0), err);
        for (int r = 0; r < 2; ++r) {
            G4_HIP_CHECK(hipHostMalloc((void **)&host_buf[r], buf_bytes, hipHostMallocMapped), err);
            G4_HIP_CHECK(hipHostGetDevicePointer((void **)&dev_buf[r], host_buf[r], 0), err);
        }
        G4_HIP_CHECK(hipHostMalloc((void **)&host_sig, sig_bytes, hipHostMallocMapped), err);
        G4_HIP_CHECK(hipHostGetDevicePointer((void **)&dev_sig, host_sig, 0), err);
        std::memset(host_sig, 0, sig_bytes);

        G4_HIP_CHECK(hipHostMalloc((void **)&host_err, err_bytes, hipHostMallocMapped), err);
        G4_HIP_CHECK(hipHostGetDevicePointer((void **)&dev_err, host_err, 0), err);
        host_err[0] = 0;
        host_err[1] = 0;

        int devs[2] = {dev0, dev1};
        for (int r = 0; r < 2; ++r) {
            int wall_khz = 100000; // default 100 MHz
            (void)hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, devs[r]);
            if (wall_khz <= 0) wall_khz = 100000;
            timeout_ticks[r] = (timeout_ms > 0) ? (uint64_t)timeout_ms * (uint64_t)wall_khz : 0ull;
        }
        token_seq = 1;
        return true;
    }

    void release() {
        for (int r = 0; r < 2; ++r) {
            if (host_buf[r]) { (void)hipHostFree(host_buf[r]); host_buf[r] = nullptr; dev_buf[r] = nullptr; }
        }
        if (host_sig) { (void)hipHostFree(host_sig); host_sig = nullptr; dev_sig = nullptr; }
        if (host_err) { (void)hipHostFree(host_err); host_err = nullptr; dev_err = nullptr; }
    }

    int next_token_and_slot(int & out_slot) {
        const int tok = token_seq++;
        if (token_seq <= 0 || token_seq > 100000000) token_seq = 1;
        out_slot = tok % kSlots;
        return tok;
    }

    bool had_timeout(int & out_rank, int & out_tok) const {
        if (!host_err) return false;
        for (int r = 0; r < 2; ++r) {
            const int v = ((volatile int *)host_err)[r];
            if (v != 0) {
                out_rank = r;
                out_tok = v;
                return true;
            }
        }
        return false;
    }
};

} // namespace g4
