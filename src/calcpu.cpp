#include "calibration.hpp"
#include "calpool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace rdna4 {
extern int dot_i8(const signed char*, const signed char*, int) noexcept;

namespace {
using namespace calibration;
constexpr int kCols = 4096;
constexpr std::size_t kMatBytes = 128ull << 20, kRows = kMatBytes / kCols;
constexpr std::size_t kRamBytes = 192ull << 20, kRamWords = kRamBytes / 8;
constexpr double kNearPeak = 0.95;

struct alignas(64) Slot { std::uint64_t v; };
}  // namespace

CpuResult benchmark_cpu(unsigned max_threads, bool quick) {
  try {
    if (max_threads == 0) max_threads = std::max(1u, std::thread::hardware_concurrency());
    const unsigned cap = std::min(max_threads, 32u);
    std::vector<unsigned> counts;
    if (!quick)
      for (unsigned c : {1u, 4u, 8u, 16u}) if (c < cap) counts.push_back(c);
    counts.push_back(cap);

    // Int8 expert-style matrix: independent rows of 4096, values in [-63, 63].
    std::vector<signed char> mat(quick ? 0 : kMatBytes), x(quick ? 0 : kCols);
    std::vector<int> out(quick ? 0 : kRows);
    std::uint32_t s = 0x12345678u;
    auto rnd = [&s] { s = s * 1664525u + 1013904223u; return static_cast<signed char>(int((s >> 16) % 127u) - 63); };
    for (auto& v : mat) v = rnd();
    for (auto& v : x) v = rnd();

    // Streaming buffer with known checksum.
    std::vector<std::uint64_t> ram(kRamWords);
    std::uint64_t expect = 0;
    for (std::size_t i = 0; i < kRamWords; ++i) expect += (ram[i] = i * 0x9E3779B97F4A7C15ull);
    std::vector<Slot> part(32);

    std::vector<double> gops(counts.size());
    double best_ram = 0.0;
    for (std::size_t ci = 0; ci < counts.size(); ++ci) {
      const unsigned T = counts[ci];
      Pool pool;
      pool.start(T);

      if (!quick) {
        const Job gemv = [&, T](unsigned i) {
          const std::size_t b = kRows * i / T, e = kRows * (i + 1) / T;
          for (std::size_t r = b; r < e; ++r) out[r] = dot_i8(mat.data() + r * kCols, x.data(), kCols);
        };
        const double tg = median_seconds(pool, gemv);
        for (std::size_t r = 0; r < kRows; r = (r + 1021 < kRows) ? r + 1021 : (r == kRows - 1 ? kRows : kRows - 1)) {
          int ref = 0;
          for (int k = 0; k < kCols; ++k) ref += int(mat[r * kCols + k]) * int(x[k]);
          if (out[r] != ref) throw std::runtime_error("benchmark_cpu: dot_i8 mismatch at row " + std::to_string(r));
        }
        gops[ci] = 2.0 * double(kCols) * double(kRows) / tg / 1e9;
      }

      const Job stream = [&, T](unsigned i) {
        const std::size_t b = kRamWords * i / T, e = kRamWords * (i + 1) / T;
        const std::uint64_t* p = ram.data();
        std::uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        std::size_t k = b;
        for (; k + 4 <= e; k += 4) { a0 += p[k]; a1 += p[k + 1]; a2 += p[k + 2]; a3 += p[k + 3]; }
        for (; k < e; ++k) a0 += p[k];
        part[i].v = a0 + a1 + a2 + a3;
      };
      const double tr = median_seconds(pool, stream);
      std::uint64_t sum = 0;
      for (unsigned i = 0; i < T; ++i) sum += part[i].v;
      if (sum != expect) throw std::runtime_error("benchmark_cpu: RAM checksum mismatch");

      best_ram = std::max(best_ram, double(kRamBytes) / tr / 1e9);
    }

    const double peak = *std::max_element(gops.begin(), gops.end());
    std::size_t pick = 0;
    while (gops[pick] < kNearPeak * peak) ++pick;
    return CpuResult{counts[pick], best_ram, gops[pick]};
  } catch (const std::runtime_error&) {
    throw;
  } catch (const std::bad_alloc&) {
    throw std::runtime_error("benchmark_cpu: out of memory");
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("benchmark_cpu: ") + e.what());
  }
}
}  // namespace rdna4
