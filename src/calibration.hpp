#pragma once
#include <rdna4/calibration_v3.hpp>
#include <filesystem>
#include <string>
namespace rdna4 {
struct CpuResult { unsigned threads{}; double ram_gbs{}, dot_gops{}; };
struct GpuResult { double h2d_gbs{}, d2h_gbs{}, copy_gbs{}, gemv_gbs{}; };
struct Profile { CpuResult cpu; GpuResult gpu; };
int dot_i8(const signed char*, const signed char*, int) noexcept;
const char* dot_isa() noexcept;
CpuResult benchmark_cpu(unsigned max_threads, bool quick = false);
GpuResult benchmark_gpu(bool quick = false);
CalibrationProfile benchmark_cpu_v3(unsigned max_threads, bool quick = false);
GpuRate benchmark_gpu_v3(std::string pci_bus, bool quick = false);
double matrix_rate(bool q8); // GB/s of weights, else Q4_K.
#ifdef _WIN32
std::string calibration_build_id();
#endif
bool read_cache(const std::filesystem::path&, const std::string&, Profile&);
void write_cache(const std::filesystem::path&, const std::string&, const Profile&);
void weight_probe(const unsigned char*, int rows, int cols, bool q8);
}
