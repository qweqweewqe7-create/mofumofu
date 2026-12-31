#include <rdna4/calibration_v3.hpp>
#include <rdna4/engine.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <tuple>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace rdna4 {
namespace {
constexpr auto kSchema = "rdna4-calibration-v3";
constexpr auto kQuickSchema = "rdna4-calibration-v3-quick";
constexpr auto kSplitSchema = "mofu-verified-splits-v1";
constexpr std::size_t kMaxFile = 64u * 1024u;
constexpr std::size_t kMaxCpuRows = 512;
constexpr std::size_t kMaxGpuRows = 64;

constexpr std::uint64_t offset_basis = 14695981039346656037ull;

std::uint64_t hash_bytes(std::string_view bytes, std::uint64_t value = offset_basis) {
    for (unsigned char byte : bytes) {
        value ^= byte;
        value *= 1099511628211ull;
    }
    return value;
}

std::string hex(std::uint64_t value) {
    std::array<char, 16> buffer{};
    const auto encoded = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value, 16);
    const auto digits = static_cast<std::size_t>(encoded.ptr - buffer.data());
    return std::string(buffer.size() - digits, '0') + std::string(buffer.data(), digits);
}

std::string checksum(std::string_view bytes) {
    return hex(hash_bytes(bytes));
}

bool key_ok(std::string_view key) {
    return key.size() == 16 && key.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

bool bus_ok(std::string_view bus) {
    return !bus.empty() && bus.size() <= 31 &&
           bus.find_first_not_of("0123456789ABCDEFabcdef:.") == std::string_view::npos;
}

bool rate_ok(double value) { return std::isfinite(value) && value > 0.0 && value <= 1e6; }

bool valid(const CalibrationProfile& profile) {
    if (!rate_ok(profile.ram_gbs) || profile.cpu.empty() || profile.cpu.size() > kMaxCpuRows ||
        profile.gpu.size() > kMaxGpuRows) return false;
    std::set<std::pair<CpuIsa, unsigned>> cpu;
    for (const auto& row : profile.cpu) {
        if (row.isa > CpuIsa::Avx512 || !row.threads || row.threads > 4096 ||
            !cpu.emplace(row.isa, row.threads).second) return false;
        bool measured = false;
        for (float rate : row.expert_gbs) {
            if (rate == 0.0f) continue;
            if (!rate_ok(rate)) return false;
            measured = true;
        }
        if (!measured && !profile.quick) return false;
    }
    std::set<std::string> gpu;
    for (const auto& row : profile.gpu) {
        if (!bus_ok(row.pci_bus) || !gpu.insert(row.pci_bus).second ||
            !rate_ok(row.h2d_gbs) || !rate_ok(row.d2h_gbs) ||
            !rate_ok(row.copy_gbs)) return false;
        for (const auto rate : {row.gemv_q4k_gbs, row.gemv_q8_gbs, row.gemv_f16_gbs})
            if (!rate_ok(rate) && (!profile.quick || rate != 0.0)) return false;
    }
    return true;
}

std::string encode(std::string_view key, const CalibrationProfile& profile) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << (profile.quick ? kQuickSchema : kSchema) << '\n' << key << '\n' << profile.ram_gbs << '\n' << profile.cpu.size() << '\n';
    for (const auto& row : profile.cpu) {
        out << unsigned(row.isa) << ' ' << row.threads;
        for (float rate : row.expert_gbs) out << ' ' << rate;
        out << '\n';
    }
    out << profile.gpu.size() << '\n';
    for (const auto& row : profile.gpu)
        out << row.pci_bus << ' ' << row.h2d_gbs << ' ' << row.d2h_gbs << ' '
            << row.gemv_q4k_gbs << ' ' << row.gemv_q8_gbs << ' '
            << row.copy_gbs << ' ' << row.gemv_f16_gbs << '\n';
    const std::string payload = out.str();
    return payload + checksum(payload) + '\n';
}
std::string read_profile(const std::filesystem::path& path) { return detail::read_small_file(path, kMaxFile); }

bool valid_split(const ModelSplitRecord& record) {
    return key_ok(record.model_hash) && bus_ok(record.small_pci_bus) && bus_ok(record.large_pci_bus) &&
           record.small_pci_bus != record.large_pci_bus && valid_split_ratio(record.ratio_small);
}

std::string encode_splits(std::string_view key, const std::vector<ModelSplitRecord>& splits) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << kSplitSchema << '\n' << key << '\n' << splits.size() << '\n'
        << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto& split : splits)
        out << split.model_hash << ' ' << split.small_pci_bus << ' ' << split.large_pci_bus << ' '
            << split.ratio_small << '\n';
    const auto payload = out.str();
    return payload + checksum(payload) + '\n';
}

bool write_profile(const std::filesystem::path& path, const std::string& data) {
    return data.size() <= kMaxFile && detail::replace_file(path, data);
}
} // namespace

std::string detail::fnv1a_hex(std::string_view bytes) { return checksum(bytes); }

std::string detail::read_small_file(const std::filesystem::path& path, std::size_t max_bytes) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    std::string text(max_bytes + 1, '\0');
    file.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (file.bad() || file.gcount() > static_cast<std::streamsize>(max_bytes)) return {};
    text.resize(static_cast<std::size_t>(file.gcount()));
    return text;
}

std::string file_hash(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    std::array<char, 64 * 1024> buffer{};
    auto hash = offset_basis;
    do {
        file.read(buffer.data(), buffer.size());
        hash = hash_bytes({buffer.data(), static_cast<std::size_t>(file.gcount())}, hash);
    } while (file);
    return file.eof() && !file.bad() ? hex(hash) : std::string{};
}

std::string calibration_build_id() {
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    const auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length == path.size()) return {};
    path.resize(length);
    return file_hash(path);
#else
    std::error_code ec;
    const auto path = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec || path.empty()) return {};
    return file_hash(path);
#endif
}

std::string model_fingerprint(const WeightIndex& weights) {
    if (weights.files.empty() || !weights.file_bytes) return {};
    std::ifstream file(weights.files.front(), std::ios::binary);
    if (!file) return {};
    std::vector<char> header(256 * 1024);
    file.read(header.data(), static_cast<std::streamsize>(header.size()));
    if (file.bad() || file.gcount() < 4) return {};
    auto hash = hash_bytes({header.data(), static_cast<std::size_t>(file.gcount())});
    for (std::uint64_t value : {std::uint64_t(weights.files.size()), weights.file_bytes}) {
        for (unsigned i = 0; i < 8; ++i) {
            hash ^= value & 0xff;
            hash *= 1099511628211ull;
            value >>= 8;
        }
    }
    return hex(hash);
}

std::vector<ModelSplitRecord> read_model_splits(const std::filesystem::path& directory, std::string_view key) {
    if (!key_ok(key)) return {};
    const auto text = read_profile(directory / ("splits-" + std::string(key) + ".profile"));
    std::istringstream in(text);
    in.imbue(std::locale::classic());
    std::string schema, saved_key;
    std::size_t rows{};
    if (!(in >> schema >> saved_key >> rows) || schema != kSplitSchema || saved_key != key || rows > 1024)
        return {};
    std::vector<ModelSplitRecord> splits(rows);
    for (auto& split : splits)
        if (!(in >> split.model_hash >> split.small_pci_bus >> split.large_pci_bus >> split.ratio_small) ||
            !valid_split(split)) return {};
    return encode_splits(key, splits) == text ? std::move(splits) : std::vector<ModelSplitRecord>{};
}

bool write_model_split(const std::filesystem::path& directory, std::string_view key, const ModelSplitRecord& record) {
    if (!key_ok(key) || !valid_split(record)) return false;
    const auto path = directory / ("splits-" + std::string(key) + ".profile");
    auto lock_path = path;
    lock_path += ".lock";
#ifdef _WIN32
    struct File {
        HANDLE value;
        ~File() { if (value != INVALID_HANDLE_VALUE) CloseHandle(value); }
    } lock{CreateFileW(lock_path.c_str(), GENERIC_WRITE, FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                       FILE_ATTRIBUTE_NORMAL, nullptr)};
    OVERLAPPED range{};
    if (lock.value == INVALID_HANDLE_VALUE || !LockFileEx(lock.value, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &range))
        return false;
#else
    struct File {
        int fd;
        ~File() { if (fd >= 0) ::close(fd); }
    } lock{::open(lock_path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644)};
    if (lock.fd < 0) return false;
    while (::flock(lock.fd, LOCK_EX) != 0) {
        if (errno != EINTR) return false;
    }
#endif
    auto splits = read_model_splits(directory, key);
    const auto match = std::find_if(splits.begin(), splits.end(), [&](const auto& row) {
        return std::tie(row.model_hash, row.small_pci_bus, row.large_pci_bus) ==
               std::tie(record.model_hash, record.small_pci_bus, record.large_pci_bus);
    });
    if (match != splits.end()) *match = record;
    else splits.push_back(record);
    return splits.size() <= 1024 && write_profile(path, encode_splits(key, splits));
}

std::string calibration_key_v3(const HardwareProfile& profile, std::string_view build_id) {
    if (build_id.empty() || !profile.total_ram || !profile.topo.physical) return {};
    std::ostringstream out;
    out.imbue(std::locale::classic());
    const auto vendor = detail::cpuid(0, 0);
    const auto leaf = detail::cpuid(1, 0);
    const auto& caps = profile.cpu;
    out << kSchema << ' ' << build_id.size() << ' ' << build_id << '\n'
        << vendor.b << ' ' << vendor.c << ' ' << vendor.d << ' ' << leaf.a << ' '
        << caps.avx2 << caps.fma << caps.avx_vnni << caps.avx512f << caps.avx512bw
        << caps.avx512vl << caps.avx512dq << caps.avx512vnni << caps.vbmi << '\n'
        << profile.installed_ram << ' ' << profile.total_ram << ' ' << profile.threads << ' ' << profile.topo.physical << ' '
        << profile.topo.l3_domains << '\n';
    if (detail::cpuid(0x80000000, 0).a >= 0x80000004) {
        for (unsigned i = 0x80000002; i <= 0x80000004; ++i) {
            const auto brand = detail::cpuid(i, 0);
            out << brand.a << ' ' << brand.b << ' ' << brand.c << ' ' << brand.d << '\n';
        }
    }

    auto cores = profile.topo.cores;
    std::sort(cores.begin(), cores.end(), [](const auto& a, const auto& b) {
        return std::tie(a.group, a.logical) < std::tie(b.group, b.logical);
    });
    for (const auto& core : cores)
        out << core.group << ' ' << core.logical << ' ' << core.physical << ' ' << unsigned(core.efficiency_class) << ' '
            << unsigned(core.l3_domain) << ' ' << core.smt_sibling << '\n';

    auto gpus = profile.gpus;
    std::sort(gpus.begin(), gpus.end(), [](const auto& a, const auto& b) { return a.pci_bus < b.pci_bus; });
    std::string_view last;
    for (const auto& gpu : gpus) {
        if (!bus_ok(gpu.pci_bus) || gpu.pci_bus == last || !gpu.vram_total || !gpu.driver_version) return {};
        out << gpu.pci_bus << ' ' << gpu.arch << ' ' << gpu.vram_total << ' ' << gpu.driver_version << '\n';
        last = gpu.pci_bus;
    }
    return checksum(out.str());
}

bool read_calibration_v3(const std::filesystem::path& path, std::string_view key, CalibrationProfile& out) {
    if (!key_ok(key)) return false;
    const auto text = read_profile(path);
    std::istringstream in(text);
    in.imbue(std::locale::classic());
    std::string schema, saved_key;
    CalibrationProfile candidate{};
    std::size_t rows{};
    if (!(in >> schema >> saved_key >> candidate.ram_gbs >> rows) ||
        (schema != kSchema && schema != kQuickSchema) || saved_key != key || rows == 0 || rows > kMaxCpuRows)
        return false;
    candidate.quick = schema == kQuickSchema;
    candidate.cpu.resize(rows);
    for (auto& row : candidate.cpu) {
        unsigned isa{};
        if (!(in >> isa >> row.threads) || isa > unsigned(CpuIsa::Avx512)) return false;
        row.isa = static_cast<CpuIsa>(isa);
        for (float& rate : row.expert_gbs) if (!(in >> rate)) return false;
    }
    if (!(in >> rows) || rows > kMaxGpuRows) return false;
    candidate.gpu.resize(rows);
    for (auto& row : candidate.gpu)
        if (!(in >> row.pci_bus >> row.h2d_gbs >> row.d2h_gbs >> row.gemv_q4k_gbs >> row.gemv_q8_gbs
                 >> row.copy_gbs >> row.gemv_f16_gbs))
            return false;
    if (!valid(candidate) || encode(key, candidate) != text) return false;
    out = std::move(candidate);
    return true;
}

bool write_calibration_v3(const std::filesystem::path& path, std::string_view key, const CalibrationProfile& profile) {
    if (!key_ok(key) || path.filename().empty() || !valid(profile)) return false;
    return write_profile(path, encode(key, profile));
}

bool detail::replace_file(const std::filesystem::path& path, std::string_view data) {
    static std::atomic_uint64_t sequence{};
    for (unsigned attempt = 0; attempt < 16; ++attempt) {
        auto temp = path;
#ifdef _WIN32
        temp += L".tmp-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                std::to_wstring(sequence.fetch_add(1, std::memory_order_relaxed));
        HANDLE file = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_FILE_EXISTS) continue;
            return false;
        }
        const auto bytes = static_cast<DWORD>(data.size());
        DWORD written{};
        bool success = WriteFile(file, data.data(), bytes, &written, nullptr) &&
                       written == bytes && FlushFileBuffers(file);
        success = CloseHandle(file) && success;
        if (success && MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            return true;
        DeleteFileW(temp.c_str());
#else
        temp += ".tmp-" + std::to_string(::getpid()) + "-" +
                std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
        const int fd = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd < 0) {
            if (errno == EEXIST) continue;
            return false;
        }
        std::size_t off = 0;
        bool success = true;
        while (success && off < data.size()) {
            const ssize_t w = ::write(fd, data.data() + off, data.size() - off);
            if (w > 0) off += static_cast<std::size_t>(w);
            else if (!(w < 0 && errno == EINTR)) success = false;
        }
        success = ::fsync(fd) == 0 && success;
        success = ::close(fd) == 0 && success;
        if (success && std::rename(temp.c_str(), path.c_str()) == 0) return true;
        ::unlink(temp.c_str());
#endif
        return false;
    }
    return false;
}
} // namespace rdna4
