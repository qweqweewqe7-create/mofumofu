#pragma once
// CPU Q4_0 x Q8_0 expert kernels for the Gemma 26B A4B hybrid (VRAM-short) mode.
//
// Every ISA computes the same canonical value, bit for bit:
//   block b:   isum_b = sum_j q4_j * x_j - 8 * sum_j x_j            (exact int32; q4_j unsigned nibble)
//              t_b    = fp16(d_w) * fp16(d_x)                         (one fp32 multiply)
//   lanes:     acc[b % 8] = fma(t_b, float(isum_b), acc[b % 8])        (blocks in increasing order)
//   row:       ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7))
// AVX2 (maddubs), AVX-VNNI (vpdpbusd ymm) and AVX-512 VNNI (vpdpbusd zmm) only change how isum_b is obtained,
// so results match the scalar table exactly (tests/gemma4moe_cpu_test.cpp checks this on real shapes).
// Q8_0 activations follow ggml quantize_row_q8_0: d = amax / 127, q = round(x / d), d stored as fp16.
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace g4moe::cpu {

enum class Isa : std::uint8_t { Scalar, Avx2, AvxVnni, Avx512 };
const char* isa_name(Isa);
// Strict runtime check: CPUID feature bits plus OSXSAVE / XGETBV state (YMM, and ZMM/opmask for AVX-512).
bool isa_supported(Isa);
Isa best_isa();
// MOFU_G4MOE_CPU_ISA=scalar|avx2|avx-vnni|avx512 forces a table (rejected when unsupported).
Isa isa_from_environment();

#pragma pack(push, 1)
struct BlockQ8_0 {
    std::uint16_t d;
    std::int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34);

// Quantized activation row: Q8_0 blocks plus per-block sums of qs (for the -8 nibble offset).
struct Q8Row {
    std::vector<BlockQ8_0> blocks;
    std::vector<std::int32_t> sums;
    void quantize(const float* x, int n);
    int nb() const { return int(blocks.size()); }
};

std::uint16_t fp32_to_fp16(float f);
float fp16_to_fp32(std::uint16_t h);
float gelu_tanh(float x);

// y[r] = dot(row r of W (Q4_0, `nb` blocks per row), x) for r in [row0, row1).
void matvec(Isa isa, const std::uint8_t* w, int nb, int row0, int row1, const Q8Row& x, float* y);
// Single canonical dot product (exposed for tests).
float dot_row(Isa isa, const std::uint8_t* w_row, const Q8Row& x);

// Small persistent pool: run(n, fn) calls fn(i) for i in [0, n) on the workers and the calling thread.
class ThreadPool {
public:
    explicit ThreadPool(unsigned threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    void run(int n, const std::function<void(int)>& fn);
    unsigned size() const { return unsigned(workers_.size()) + 1; }

private:
    void work();
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    const std::function<void(int)>* fn_ = nullptr;
    std::atomic<int> next_{0}, done_{0}, active_{0};
    int n_ = 0;
    std::uint64_t generation_ = 0;
    bool stop_ = false;
};

// One routed expert evaluated on the CPU: out[0..embd) = scale * Wd (gelu(Wg x) * (Wu x)).
// gate_up: [2*ff rows][embd/32 blocks], down: [embd rows][ff/32 blocks], both raw GGUF Q4_0 bytes.
struct ExpertJob {
    const std::uint8_t* gate_up = nullptr;
    const std::uint8_t* down = nullptr;
    const Q8Row* x = nullptr;
    float scale = 0.0f;
    float* out = nullptr;
};
// Evaluates all jobs in two phases (gate/up rows, then down rows) split across the pool. Deterministic for any
// thread count: each output element is produced by exactly one task in the canonical order.
void run_experts(Isa isa, ThreadPool* pool, std::vector<ExpertJob>& jobs, int embd, int ff,
                 std::vector<float>& h_scratch, std::vector<Q8Row>& act_scratch);

} // namespace g4moe::cpu
