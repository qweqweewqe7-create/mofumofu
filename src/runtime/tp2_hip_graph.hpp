#pragma once
// HIP companion to <rdna4/runtime/tp2_graph.hpp>: hipGraphExec_t bucket cache + capture helper.
// Include only from HIP translation units.

#include <rdna4/runtime/tp2_graph.hpp>

#include <hip/hip_runtime.h>
#include <exception>
#include <utility>

namespace rdna4::runtime {

struct HipGraphExecDestroy {
    int device = -1;
    void operator()(hipGraphExec_t g) const noexcept {
        if (!g) return;
        if (device >= 0) (void)hipSetDevice(device);
        (void)hipGraphExecDestroy(g);
    }
};

template <std::size_t Capacity = 8>
using HipGraphCache = GraphBucketCache<GraphKey, hipGraphExec_t, HipGraphExecDestroy, Capacity>;

// Captures everything `emit()` enqueues on `stream` (thread-local capture mode, so each persistent rank
// worker can capture its own stream concurrently) and instantiates it. Returns nullptr on any failure,
// always leaving the stream out of capture mode and clearing the sticky HIP error. If emit() throws, the
// capture is aborted and the exception is rethrown.
template <class Emit>
hipGraphExec_t capture_graph(hipStream_t stream, Emit && emit) {
    if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }
    std::exception_ptr ex;
    try {
        std::forward<Emit>(emit)();
    } catch (...) {
        ex = std::current_exception();
    }
    hipGraph_t graph = nullptr;
    const hipError_t end_rc = hipStreamEndCapture(stream, &graph);
    hipGraphExec_t exec = nullptr;
    if (!ex && end_rc == hipSuccess && graph) {
        if (hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != hipSuccess) exec = nullptr;
    }
    if (graph) (void)hipGraphDestroy(graph);
    (void)hipGetLastError();
    if (ex) std::rethrow_exception(ex);
    return exec;
}

} // namespace rdna4::runtime
