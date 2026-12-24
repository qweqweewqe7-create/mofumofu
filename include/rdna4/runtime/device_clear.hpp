#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>

namespace rdna4::runtime {
// hipMemset returns before the memory is cleared, and the command may stay in the queue until the next call on the
// default stream. The engines work on streams of their own, so a late clear would hit data that is already in use.
inline hipError_t clear_device(void* memory, std::size_t bytes) {
    const auto error = hipMemset(memory, 0, bytes);
    return error == hipSuccess ? hipStreamSynchronize(nullptr) : error;
}
} // namespace rdna4::runtime
