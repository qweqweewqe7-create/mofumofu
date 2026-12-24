#include "cpu_q4_0.hpp"

#include <rdna4/cpu.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define G4MOE_X86 1
#endif

namespace g4moe::cpu {
namespace {
constexpr int kBlockBytes = 18;

inline std::uint32_t f2u(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float u2f(std::uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

inline float lane_sum(const float a[8]) {
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

// Canonical scalar block integer dot: sum q4 * x - 8 * sum x.
inline std::int32_t block_isum(const std::uint8_t* wb, const BlockQ8_0& xb, std::int32_t xsum) {
    std::int32_t s = 0;
    for (int j = 0; j < 16; ++j) {
        s += std::int32_t(wb[2 + j] & 0x0F) * xb.qs[j];
        s += std::int32_t(wb[2 + j] >> 4) * xb.qs[j + 16];
    }
    return s - 8 * xsum;
}
inline std::uint16_t block_d(const std::uint8_t* wb) { std::uint16_t d; std::memcpy(&d, wb, 2); return d; }

// Applies blocks [b0, nb) in canonical order to the 8 lane accumulators.
inline void scalar_tail(const std::uint8_t* w, const Q8Row& x, int b0, int nb, float acc[8]) {
    for (int b = b0; b < nb; ++b) {
        const std::uint8_t* wb = w + std::size_t(b) * kBlockBytes;
        const float t = fp16_to_fp32(block_d(wb)) * fp16_to_fp32(x.blocks[std::size_t(b)].d);
        const std::int32_t is = block_isum(wb, x.blocks[std::size_t(b)], x.sums[std::size_t(b)]);
        acc[b & 7] = std::fma(t, float(is), acc[b & 7]);
    }
}

float dot_scalar(const std::uint8_t* w, const Q8Row& x) {
    float acc[8] = {};
    scalar_tail(w, x, 0, x.nb(), acc);
    return lane_sum(acc);
}

#if G4MOE_X86
// Block scales t_b = fp16(dw) * fp16(dx) for 8 blocks, as the scalar path computes them.
inline void scales8(const std::uint8_t* w, const Q8Row& x, int b, float t[8]) {
    for (int i = 0; i < 8; ++i)
        t[i] = fp16_to_fp32(block_d(w + std::size_t(b + i) * kBlockBytes)) * fp16_to_fp32(x.blocks[std::size_t(b + i)].d);
}

__attribute__((target("avx2,fma"))) inline __m256i unpack_q4(const std::uint8_t* wb) {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + 2));
    const __m128i m = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(q, m);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m);
    return _mm256_set_m128i(hi, lo);
}

// [s0..s7] where s_i = horizontal int32 sum of v[i].
__attribute__((target("avx2,fma"))) inline __m256i reduce8(const __m256i v[8]) {
    const __m256i h1 = _mm256_hadd_epi32(v[0], v[1]), h2 = _mm256_hadd_epi32(v[2], v[3]);
    const __m256i h3 = _mm256_hadd_epi32(v[4], v[5]), h4 = _mm256_hadd_epi32(v[6], v[7]);
    const __m256i a = _mm256_hadd_epi32(h1, h2), b = _mm256_hadd_epi32(h3, h4);
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}

template <class BlockDot>
__attribute__((target("avx2,fma"))) inline float dot_groups(const std::uint8_t* w, const Q8Row& x, BlockDot&& dot8) {
    const int nb = x.nb();
    __m256 acc = _mm256_setzero_ps();
    int b = 0;
    for (; b + 8 <= nb; b += 8) {
        __m256i s[8];
        dot8(w, x, b, s);
        __m256i is = reduce8(s);
        const __m256i xs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.sums.data() + b));
        is = _mm256_sub_epi32(is, _mm256_slli_epi32(xs, 3));
        float t[8];
        scales8(w, x, b, t);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(t), _mm256_cvtepi32_ps(is), acc);
    }
    float a[8];
    _mm256_storeu_ps(a, acc);
    scalar_tail(w, x, b, nb, a);
    return lane_sum(a);
}

__attribute__((target("avx2,fma"))) float dot_avx2(const std::uint8_t* w, const Q8Row& x) {
    return dot_groups(w, x, [](const std::uint8_t* wr, const Q8Row& xr, int b, __m256i s[8])
                                __attribute__((target("avx2,fma"))) {
        const __m256i ones = _mm256_set1_epi16(1);
        for (int i = 0; i < 8; ++i) {
            const __m256i wv = unpack_q4(wr + std::size_t(b + i) * kBlockBytes);
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr.blocks[std::size_t(b + i)].qs));
            s[i] = _mm256_madd_epi16(_mm256_maddubs_epi16(wv, xv), ones);
        }
    });
}

__attribute__((target("avxvnni,avx2,fma"))) float dot_avxvnni(const std::uint8_t* w, const Q8Row& x) {
    return dot_groups(w, x, [](const std::uint8_t* wr, const Q8Row& xr, int b, __m256i s[8])
                                __attribute__((target("avxvnni,avx2,fma"))) {
        for (int i = 0; i < 8; ++i) {
            const __m256i wv = unpack_q4(wr + std::size_t(b + i) * kBlockBytes);
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr.blocks[std::size_t(b + i)].qs));
            s[i] = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wv, xv);
        }
    });
}

#define G4MOE_AVX512 "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma"
// One lane per token for a common expert. Keep the canonical eight accumulators
// per token, including the scalar tail's b % 8 mapping and final reduction tree.
__attribute__((target(G4MOE_AVX512), noinline))
void matvec16(const std::uint8_t* w, int nb, int r0, int r1,
              const Q8Row* const* inputs, float* const* outputs, int count) {
    struct alignas(64) Block { int qs[8][16], bias[16]; float d[16]; };
    Block x[88];
    for (int b = 0; b < nb; ++b) {
        auto& dst = x[b];
        for (int k = 0; k < 16; ++k) {
            const auto& input = *inputs[k < count ? k : 0];
            const auto& block = input.blocks[b];
            for (int t = 0; t < 8; ++t) std::memcpy(&dst.qs[t][k], block.qs + t * 4, 4);
            dst.bias[k] = -8 * input.sums[b];
            dst.d[k] = fp16_to_fp32(block.d);
        }
    }
    for (int r = r0; r < r1; ++r) {
        __m512 a[8]{};
        const auto* wb = w + std::size_t(r) * nb * kBlockBytes;
        for (int b = 0; b < nb; ++b, wb += kBlockBytes) {
            const auto& in = x[b];
            __m512i lo = _mm512_load_si512(in.bias), hi = _mm512_setzero_si512();
            for (int t = 0; t < 4; ++t) {
                std::uint32_t v;
                std::memcpy(&v, wb + 2 + 4 * t, 4);
                lo = _mm512_dpbusd_epi32(lo, _mm512_set1_epi32(v & 0x0f0f0f0fu), _mm512_load_si512(in.qs[t]));
                hi = _mm512_dpbusd_epi32(hi, _mm512_set1_epi32((v >> 4) & 0x0f0f0f0fu), _mm512_load_si512(in.qs[t + 4]));
            }
            const auto scale = _mm512_mul_ps(_mm512_set1_ps(fp16_to_fp32(block_d(wb))), _mm512_load_ps(in.d));
            const auto dot = _mm512_cvtepi32_ps(_mm512_add_epi32(lo, hi));
            a[b & 7] = _mm512_fmadd_ps(scale, dot, a[b & 7]);
        }
        alignas(64) float out[16];
        _mm512_store_ps(out, ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])));
        for (int k = 0; k < count; ++k) outputs[k][r] = out[k];
    }
}

__attribute__((target(G4MOE_AVX512))) float dot_avx512(const std::uint8_t* w, const Q8Row& x) {
    return dot_groups(w, x, [](const std::uint8_t* wr, const Q8Row& xr, int b, __m256i s[8])
                                __attribute__((target(G4MOE_AVX512))) {
        for (int i = 0; i < 8; i += 2) {
            const __m512i wz = _mm512_inserti64x4(
                _mm512_castsi256_si512(unpack_q4(wr + std::size_t(b + i) * kBlockBytes)),
                unpack_q4(wr + std::size_t(b + i + 1) * kBlockBytes), 1);
            const __m512i xz = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr.blocks[std::size_t(b + i)].qs))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr.blocks[std::size_t(b + i + 1)].qs)), 1);
            const __m512i r = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wz, xz);
            s[i] = _mm512_castsi512_si256(r);
            s[i + 1] = _mm512_extracti64x4_epi64(r, 1);
        }
    });
}
#endif

using DotFn = float (*)(const std::uint8_t*, const Q8Row&);
DotFn dot_fn(Isa isa) {
#if G4MOE_X86
    switch (isa) {
        case Isa::Avx2: return dot_avx2;
        case Isa::AvxVnni: return dot_avxvnni;
        case Isa::Avx512: return dot_avx512;
        case Isa::Scalar: break;
    }
#else
    (void)isa;
#endif
    return dot_scalar;
}

void require(Isa isa) {
    if (!isa_supported(isa))
        throw std::runtime_error(std::string("CPU ISA ") + isa_name(isa) + " is not supported by this CPU/OS");
}
} // namespace

const char* isa_name(Isa isa) {
    switch (isa) {
        case Isa::Scalar: return "scalar";
        case Isa::Avx2: return "avx2";
        case Isa::AvxVnni: return "avx-vnni";
        case Isa::Avx512: return "avx512";
    }
    return "?";
}

bool isa_supported(Isa isa) {
#if G4MOE_X86
    static const rdna4::CpuCaps c = rdna4::detect_cpu(); // CPUID + OSXSAVE + XGETBV(XCR0) checks
    switch (isa) {
        case Isa::Scalar: return true;
        case Isa::Avx2: return c.avx2 && c.fma;
        case Isa::AvxVnni: return c.avx2 && c.fma && c.avx_vnni;
        case Isa::Avx512: return c.avx2 && c.fma && c.avx512f && c.avx512bw && c.avx512vl && c.avx512dq && c.avx512vnni;
    }
    return false;
#else
    return isa == Isa::Scalar;
#endif
}

Isa best_isa() {
    for (auto isa : {Isa::Avx512, Isa::AvxVnni, Isa::Avx2})
        if (isa_supported(isa)) return isa;
    return Isa::Scalar;
}

Isa isa_from_environment() {
    const char* v = std::getenv("MOFU_G4MOE_CPU_ISA");
    if (!v || !*v) return best_isa();
    for (auto isa : {Isa::Scalar, Isa::Avx2, Isa::AvxVnni, Isa::Avx512}) {
        if (std::string_view(v) == isa_name(isa)) {
            require(isa);
            return isa;
        }
    }
    throw std::invalid_argument("MOFU_G4MOE_CPU_ISA expects scalar, avx2, avx-vnni or avx512");
}

std::uint16_t fp32_to_fp16(float f) {
    // Round to nearest even (FP16 library algorithm), identical to F16C vcvtps2ph with imm 0.
    const float scale_to_inf = u2f(0x77800000u), scale_to_zero = u2f(0x08800000u);
    float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;
    const std::uint32_t w = f2u(f), shl1_w = w + w, sign = w & 0x80000000u;
    std::uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    base = u2f((bias >> 1) + 0x07800000u) + base;
    const std::uint32_t bits = f2u(base);
    const std::uint32_t nonsign = ((bits >> 13) & 0x00007C00u) + (bits & 0x00000FFFu);
    return std::uint16_t((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t w = std::uint32_t(h) << 16, sign = w & 0x80000000u, two_w = w + w;
    const float normalized = u2f((two_w >> 4) + (0xE0u << 23)) * u2f(0x07800000u);
    const float denormalized = u2f((two_w >> 17) | (126u << 23)) - 0.5f;
    return u2f(sign | (two_w < (1u << 27) ? f2u(denormalized) : f2u(normalized)));
}

float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f, kCoef = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * x * (1.0f + kCoef * x * x)));
}

void Q8Row::quantize(const float* x, int n) {
    const int nb = n / 32;
    blocks.resize(std::size_t(nb));
    sums.resize(std::size_t(nb));
    for (int b = 0; b < nb; ++b) {
        const float* v = x + std::size_t(b) * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        auto& out = blocks[std::size_t(b)];
        out.d = fp32_to_fp16(d);
        std::int32_t s = 0;
        for (int j = 0; j < 32; ++j) {
            out.qs[j] = std::int8_t(std::round(v[j] * id)); // roundf, as ggml quantize_row_q8_0_ref
            s += out.qs[j];
        }
        sums[std::size_t(b)] = s;
    }
}

float dot_row(Isa isa, const std::uint8_t* w_row, const Q8Row& x) { return dot_fn(isa)(w_row, x); }

void matvec(Isa isa, const std::uint8_t* w, int nb, int row0, int row1, const Q8Row& x, float* y) {
    const auto fn = dot_fn(isa);
    const std::size_t row_bytes = std::size_t(nb) * kBlockBytes;
    for (int r = row0; r < row1; ++r) y[r] = fn(w + std::size_t(r) * row_bytes, x);
}

ThreadPool::ThreadPool(unsigned threads) {
    for (unsigned i = 1; i < threads; ++i) workers_.emplace_back([this] { work(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard lk(mu_);
        stop_ = true;
        ++generation_;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::work() {
    std::uint64_t seen = 0;
    for (;;) {
        const std::function<void(int)>* fn = nullptr;
        int n = 0;
        {
            std::unique_lock lk(mu_);
            cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            fn = fn_;
            n = n_;
        }
        for (int i; (i = next_.fetch_add(1, std::memory_order_acq_rel)) < n;) {
            (*fn)(i);
        }
        active_.fetch_sub(1, std::memory_order_release);
    }
}

void ThreadPool::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    if (workers_.empty() || n == 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    {
        std::lock_guard lk(mu_);
        fn_ = &fn;
        n_ = n;
        next_.store(0, std::memory_order_relaxed);
        active_.store(int(workers_.size()), std::memory_order_release);
        ++generation_;
    }
    cv_.notify_all();
    for (int i; (i = next_.fetch_add(1, std::memory_order_acq_rel)) < n;) {
        fn(i);
    }
    while (active_.load(std::memory_order_acquire) != 0) std::this_thread::yield();
}

void run_experts(Isa isa, ThreadPool* pool, std::vector<ExpertJob>& jobs, int embd, int ff,
                 std::vector<float>& h, std::vector<Q8Row>& act) {
    const int n = int(jobs.size());
    if (!n) return;
    const int nb_in = embd / 32, nb_ff = ff / 32, rows_gu = 2 * ff;
    constexpr int kChunk = 64;
    h.resize(std::size_t(n) * std::size_t(rows_gu));
    act.resize(std::size_t(n));
    auto parallel = [&](int tasks, const std::function<void(int)>& fn) {
        if (pool) pool->run(tasks, fn);
        else for (int i = 0; i < tasks; ++i) fn(i);
    };
    // Group prefill routes by expert without permuting the caller's token/rank order.
    // Each task owns a stripe of output rows. Decode keeps its original scheduling.
    struct Group { int start, count; };
    std::vector<int> order;
    std::vector<Group> groups;
    if (n >= 64) {
        order.resize(n);
        for (int i = 0; i < n; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return std::less<>{}(jobs[a].gate_up, jobs[b].gate_up);
        });
        for (int i = 0; i < n;) {
            const auto& first = jobs[order[i]];
            int j = i + 1;
            while (j < n && j - i < 16 && jobs[order[j]].gate_up == first.gate_up &&
                   jobs[order[j]].down == first.down) ++j;
            groups.push_back({i, j - i});
            i = j;
        }
    }
    auto project = [&](bool down, int rows, int nb, int stripe) {
        const int chunks = (rows + stripe - 1) / stripe;
        const int count = order.empty() ? n : int(groups.size());
        parallel(count * chunks, [&](int t) {
            const int g = t / chunks, r0 = (t % chunks) * stripe, r1 = std::min(rows, r0 + stripe);
            const Group group = order.empty() ? Group{g, 1} : groups[g];
            const Q8Row* inputs[16];
            float* outputs[16];
            const auto& first = jobs[order.empty() ? g : order[group.start]];
            const auto* w = down ? first.down : first.gate_up;
            for (int k = 0; k < group.count; ++k) {
                const int j = order.empty() ? g : order[group.start + k];
                inputs[k] = down ? &act[j] : jobs[j].x;
                outputs[k] = down ? jobs[j].out : h.data() + std::size_t(j) * rows_gu;
            }
#if G4MOE_X86
            if (isa == Isa::Avx512 && group.count >= 5 && nb <= 88)
                matvec16(w, nb, r0, r1, inputs, outputs, group.count);
            else
#endif
                for (int k = 0; k < group.count; ++k)
                    matvec(isa, w, nb, r0, r1, *inputs[k], outputs[k]);
            if (down) {
                for (int k = 0; k < group.count; ++k) {
                    const int j = order.empty() ? g : order[group.start + k];
                    for (int r = r0; r < r1; ++r) outputs[k][r] *= jobs[j].scale;
                }
            }
        });
    };
    project(false, rows_gu, nb_in, kChunk);
    parallel(n, [&](int j) {
        float* hj = h.data() + std::size_t(j) * rows_gu;
        for (int i = 0; i < ff; ++i) hj[i] = gelu_tanh(hj[i]) * hj[ff + i];
        act[std::size_t(j)].quantize(hj, ff);
    });
    project(true, embd, nb_ff, 2 * kChunk);
}

} // namespace g4moe::cpu
