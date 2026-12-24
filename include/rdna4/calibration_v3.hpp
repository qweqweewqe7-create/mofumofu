#pragma once
#include "hardware.hpp"

#include <filesystem>
#include <string_view>

namespace rdna4 {
struct WeightIndex;

struct ModelSplitRecord {
    std::string model_hash;
    std::string small_pci_bus, large_pci_bus;
    double ratio_small{};
};

// Fingerprints identify a benchmark artifact. The model fingerprint hashes the
// first 256 KiB and the little-endian shard count and aggregate file size.
std::string file_hash(const std::filesystem::path&);
std::string model_fingerprint(const WeightIndex&);
// Comparisons also reject NaN and infinities.
inline bool valid_split_ratio(double ratio) { return ratio >= 0.20 && ratio <= 0.50; }
std::vector<ModelSplitRecord> read_model_splits(const std::filesystem::path& directory, std::string_view key);
bool write_model_split(const std::filesystem::path& directory, std::string_view key, const ModelSplitRecord&);

// Empty when a stable identity could not be collected. Re-profile in that case.
std::string calibration_key_v3(const HardwareProfile&, std::string_view engine_build_id);
bool read_calibration_v3(const std::filesystem::path&, std::string_view key, CalibrationProfile& out);
bool write_calibration_v3(const std::filesystem::path&, std::string_view key, const CalibrationProfile&);
} // namespace rdna4
