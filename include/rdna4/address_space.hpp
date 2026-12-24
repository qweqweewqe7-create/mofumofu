#pragma once
namespace rdna4 {
// Runs `entry` on a new thread after reserving the free address space below 1 TiB for the life of the process.
//
// The Windows HIP runtime maps registered host memory for the GPU at low addresses without reserving them in the
// process, and then takes any host pointer in that range for the registered memory. Windows places thread stacks at
// random below 1 TiB, so a large registration (47 GiB of experts) covered the loading thread's stack in about one start
// in twenty. With the range held, the engine's stacks and later allocations land above it. MOFU_STACK_ISOLATE=0 runs `entry` on the calling thread instead.
int run_isolated(int (*entry)(int, wchar_t**), int argc, wchar_t** argv);
} // namespace rdna4
