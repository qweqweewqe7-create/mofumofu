// The autotuner on the first visible RDNA 4 GPU: runtime::time_layers_hip and select_kernel over synthetic Q4_K, Q3_K, IQ4_XS
// and IQ3_S matrices, with the kernels the engines choose between at load (block_tiles_fp8 among them). Checks that every candidate runs without a HIP
// error and multiplies right, that the choice is one of them, that the cache gives it back, and that --reproducible keeps
// the FP16 ones. A few seconds. Exit code 77 without a GPU.
#include "../backends/gemma4/kernels_blocks.hpp"
#include "../backends/gemma4/kernels_fast.hpp"
#include "block_rows.hpp"

#include <rdna4/autotuner.hpp>
#include <rdna4/runtime/autotune_timer.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {
using g4::GGMLType;
namespace fs = std::filesystem;

long long process_id() {
#ifdef _WIN32
    return _getpid();
#else
    return getpid();
#endif
}

template <typename T>
struct DeviceArray {
    T* p{};
    std::size_t n{};
    explicit DeviceArray(std::size_t count) : n(count) { check(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)), "allocate"); }
    ~DeviceArray() { (void)hipFree(p); }
    DeviceArray(const DeviceArray&) = delete;
};

struct Failure {
    int count = 0;
    void operator()(bool ok, const std::string& what) {
        if (ok) return;
        ++count;
        std::fprintf(stderr, "FAILED: %s\n", what.c_str());
    }
};

constexpr int kM = 96, kN = 384, kK = 2048, kLayers = 4;

// One format: the weights of kLayers layers in VRAM, the activations in FP16 and block_q8_1, and the CPU products of layer 0.
struct Case {
    std::uint32_t type;
    std::vector<std::unique_ptr<DeviceArray<std::uint8_t>>> layers;
    std::vector<const void*> pointers;
    std::vector<float> want; // [kM][kN] of layer 0.
    DeviceArray<std::uint16_t> x16{std::size_t(kM) * kK};
    DeviceArray<g4::block_q8_1> x8{std::size_t(kM) * kK / 32};
    DeviceArray<float> y{std::size_t(kM) * kN};
    DeviceArray<std::uint8_t> scratch{g4::block_tiles_fp8_bytes(kM, kK)}; // Of block_tiles_fp8.

    Case(std::uint32_t t, std::mt19937& rng, hipStream_t s) : type(t) {
        const auto bytes = row_size(t, kK) * kN;
        HostArray<std::uint8_t> host(bytes);
        HostArray<float> x(std::size_t(kM) * kK);
        std::normal_distribution<float> normal(0.3f, 1);
        for (int i = 0; i < kM * kK; ++i) x.p[i] = normal(rng);
        for (int l = 0; l < kLayers; ++l) {
            const Matrix w(t, host.p, kN, kK, rng, 0.02f);
            if (!l)
                for (int m = 0; m < kM; ++m) {
                    const auto row = w.times(x.p + std::size_t(m) * kK, kN, kK);
                    want.insert(want.end(), row.begin(), row.end());
                }
            layers.push_back(std::make_unique<DeviceArray<std::uint8_t>>(bytes));
            check(hipMemcpyAsync(layers.back()->p, host.p, bytes, hipMemcpyHostToDevice, s), "upload");
            check(hipStreamSynchronize(s), "upload");
            pointers.push_back(layers.back()->p);
        }
        DeviceArray<float> x32(std::size_t(kM) * kK);
        check(hipMemcpyAsync(x32.p, x.p, x32.n * sizeof(float), hipMemcpyHostToDevice, s), "upload");
        g4::launch_quantize_q8_1(s, x32.p, x8.p, kM, kK);
        g4::launch_fp32_to_f16(s, x32.p, x16.p, std::int64_t(kM) * kK);
        check(hipStreamSynchronize(s), "convert");
    }

    // The products of the engines: the shared block tiles over FP16 rows or activation blocks, and for the formats with
    // kernels of their own the native FP16 and block_q8_1 WMMA kernels (which send other formats to the tiles).
    bool run(hipStream_t s, const std::string& id, const void* w) {
        const auto t = GGMLType(type);
        if (id == "block_tiles_f16") return g4::launch_block_tiles(s, t, w, x16.p, y.p, kM, kN, kK), true;
        if (id == "block_tiles_q8") return g4::launch_block_tiles(s, t, w, x8.p, y.p, kM, kN, kK), true;
        if (id == "block_tiles_fp8") return g4::launch_block_tiles_fp8(s, t, w, x16.p, y.p, kM, kN, kK, scratch.p), true;
        if (id == "f16x_wmma") return g4::launch_gemm_wmma_f16x_fast(s, t, w, x16.p, y.p, kM, kN, kK);
        if (id == "q8_wmma") return g4::launch_gemm_wmma_q8_1_fast(s, t, w, x8.p, y.p, kM, kN, kK);
        return false;
    }
    std::vector<rdna4::KernelCandidate> candidates() const {
        using rdna4::PrecisionClass;
        std::vector<rdna4::KernelCandidate> c(3);
        c[0].id = "block_tiles_f16", c[0].precision = PrecisionClass::BitExact, c[0].is_default = true;
        c[1].id = "block_tiles_q8", c[1].precision = PrecisionClass::LowBit8;
        c[2].id = "block_tiles_fp8", c[2].precision = PrecisionClass::LowBit8, c[2].eligible = g4::reads_blocks_fp8(GGMLType(type), kK);
        c[2].scratch_bytes = g4::block_tiles_fp8_bytes(kM, kK);
        if (g4::native_blocks(GGMLType(type))) {
            c.resize(5);
            c[3].id = "f16x_wmma", c[3].precision = PrecisionClass::BitExact;
            c[4].id = "q8_wmma", c[4].precision = PrecisionClass::LowBit8;
        }
        for (auto& k : c) k.label = k.id;
        return c;
    }
    rdna4::KernelShapeKey key() const {
        return {"autotuner_gpu_test", rdna4::OpKind::Prefill, std::string(row_format(type).name), kM, kN, kK, "any", "f32"};
    }
    // Relative L2 distance of layer 0's product from the CPU one.
    double error(hipStream_t s, const std::string& id) {
        check(hipMemsetAsync(y.p, 0xff, y.n * sizeof(float), s), "clear");
        if (!run(s, id, pointers[0])) return 1e3;
        check(hipGetLastError(), id.c_str());
        HostArray<float> got(y.n);
        check(hipMemcpyAsync(got.p, y.p, y.n * sizeof(float), hipMemcpyDeviceToHost, s), "download");
        check(hipStreamSynchronize(s), id.c_str());
        return apart(want.data(), got.p, want.size());
    }
};
} // namespace

int main() try {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) {
        std::fprintf(stderr, "no GPU: skipped\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0), "device");
    if (std::string(prop.gcnArchName).rfind("gfx12", 0) != 0) {
        std::fprintf(stderr, "%s is not RDNA 4: skipped\n", prop.gcnArchName);
        return 77;
    }
    check(hipSetDevice(0), "device");
    hipStream_t s{};
    check(hipStreamCreate(&s), "stream");
    std::mt19937 rng(20261231);
    Failure fail;

    // Of this process and this moment: runs side by side never share a cache file.
    const auto dir = fs::temp_directory_path() /
                     ("mofu-autotuner-gpu-" + std::to_string(process_id()) + "-" +
                      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    rdna4::AutotuneConfig config;
    config.mode = rdna4::AutotuneMode::Fast;
    config.directory = dir;
    config.key = {"0123456789abcdef", "test", "test", "0123456789abcdef", "0123456789abcdef", 4096, 0, 0, "none", false};

    for (const std::uint32_t type : {12u, 11u, 23u, 21u}) { // Q4_K, Q3_K, IQ4_XS, IQ3_S
        Case c(type, rng, s);
        const std::string name(row_format(type).name);
        const auto candidates = c.candidates();
        for (const auto& k : candidates) {
            const double e = c.error(s, k.id);
            // The bounds of block_kernels_gpu_test: 2% with FP16 rows, 3% with activation blocks, 5% in FP8 E4M3.
            const double most = k.precision == rdna4::PrecisionClass::BitExact ? 0.02 : k.id == "block_tiles_fp8" ? 0.05 : 0.03;
            std::printf("%-6s %-16s rel L2 %.2e\n", name.c_str(), k.id.c_str(), e);
            fail(e < most, name + " " + k.id + " product");
        }
        unsigned calls = 0;
        const auto measure = [&](const rdna4::KernelCandidate& k, unsigned warmup, unsigned timed) {
            ++calls;
            return rdna4::runtime::time_layers_hip(s, c.pointers, warmup, timed, [&](const void* w) { (void)c.run(s, k.id, w); });
        };
        std::string first;
        {
            rdna4::AutotuneSession tune(config);
            const auto d = tune.select(c.key(), candidates, measure);
            fail(d.ok() && !d.from_cache && d.median_us > 0 && d.default_median_us > 0, name + " measured selection");
            fail(std::any_of(candidates.begin(), candidates.end(), [&](const auto& k) { return k.id == d.selected_id; }), name + " known id");
            fail(calls == candidates.size() * tune.context().rounds, name + " rounds");
            fail(tune.context().spent_ms > 0 && tune.context().spent_ms < 3000, name + " time budget");
            first = d.selected_id;
            fail(tune.save(), name + " cache written");
        }
        check(hipGetLastError(), "timing");
        {
            rdna4::AutotuneSession again(config);
            calls = 0;
            const auto d = again.select(c.key(), candidates, measure);
            fail(d.ok() && d.from_cache && d.selected_id == first && calls == 0, name + " cache hit");
        }
        {
            auto bit_exact = config;
            bit_exact.reproducible = true;
            bit_exact.key.reproducible = true;
            rdna4::AutotuneSession tune(bit_exact);
            const auto d = tune.select(c.key(), candidates, measure);
            const auto it = std::find_if(candidates.begin(), candidates.end(), [&](const auto& k) { return k.id == d.selected_id; });
            fail(d.ok() && it != candidates.end() && it->precision == rdna4::PrecisionClass::BitExact, name + " --reproducible");
            // An explicit bit-exact choice of the user wins without a measurement; a LowBit8 one conflicts.
            calls = 0;
            const auto pick = tune.select(c.key(), candidates, measure, "block_tiles_f16");
            fail(pick.selected_id == "block_tiles_f16" && calls == 0, name + " explicit override");
            bool conflict = false;
            try {
                (void)tune.select(c.key(), candidates, measure, "block_tiles_q8");
            } catch (const std::invalid_argument& e) {
                conflict = std::string(e.what()).find("--reproducible conflicts with explicit LowBit8 override 'block_tiles_q8'") !=
                           std::string::npos;
            }
            fail(conflict && calls == 0, name + " --reproducible against a LowBit8 override");
            conflict = false;
            try {
                (void)tune.select(c.key(), candidates, measure, "block_tiles_fp8"); // MOFU_MUSE_FP8=1 with --reproducible.
            } catch (const std::invalid_argument& e) {
                conflict = std::string(e.what()).find("--reproducible conflicts with explicit LowBit8 override 'block_tiles_fp8'") !=
                           std::string::npos;
            }
            fail(conflict && calls == 0, name + " --reproducible against the FP8 tiles");
        }
        {
            // The FP16 tiles against the FP8 ones alone, as the engines offer them for a format.
            const std::vector<rdna4::KernelCandidate> pair{candidates[0], candidates[2]};
            auto key = c.key();
            key.input_fmt = "f16";
            rdna4::AutotuneSession tune(config);
            const auto d = tune.select(key, pair, measure);
            fail(d.ok() && (d.selected_id == "block_tiles_f16" || d.selected_id == "block_tiles_fp8"), name + " FP16 against FP8 tiles");
        }
        check(hipGetLastError(), "timing");
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    check(hipStreamDestroy(s), "stream");
    if (fail.count) return 1;
    std::printf("autotuner GPU smoke test passed\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
