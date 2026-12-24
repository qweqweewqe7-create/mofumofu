#include "calibration.hpp"

#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace rdna4 {
namespace {

constexpr const char* kSchema = "rdna4-calibration-v2";
constexpr std::size_t kMaxFile = 4096;

// Keys are restricted to lowercase hex so files stay ASCII and deterministic.
bool valid_key(const std::string& k) {
  if (k.empty() || k.size() > 128) return false;
  for (char c : k)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  return true;
}

bool in_range(double v, double hi) { return std::isfinite(v) && v > 0.0 && v <= hi; }

bool valid(const Profile& p) {
  return p.cpu.threads >= 1 && p.cpu.threads <= 32 && in_range(p.cpu.ram_gbs, 1e4) &&
         in_range(p.cpu.dot_gops, 1e6) && in_range(p.gpu.h2d_gbs, 64) && in_range(p.gpu.d2h_gbs, 64) &&
         in_range(p.gpu.copy_gbs, 1e5) && in_range(p.gpu.gemv_gbs, 1e5);
}

std::string hex(std::uint64_t v) {
  char b[17];
  auto r = std::to_chars(b, b + 16, v, 16);
  return std::string(b, r.ptr);
}

// Shortest round-trip, locale-independent formatting.
std::string num(double v) {
  char b[64];
  auto r = std::to_chars(b, b + sizeof b, v);
  return std::string(b, r.ptr);
}

std::uint64_t fnv1a(const std::string& s) {
  std::uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
  return h;
}

std::string serialize(const std::string& key, const Profile& p) {
  std::string s = std::string(kSchema) + "\nkey " + key + "\nthreads " + std::to_string(p.cpu.threads) +
                  "\nram_gbs " + num(p.cpu.ram_gbs) + "\ndot_gops " + num(p.cpu.dot_gops) +
                  "\nh2d_gbs " + num(p.gpu.h2d_gbs) + "\nd2h_gbs " + num(p.gpu.d2h_gbs) +
                  "\ncopy_gbs " + num(p.gpu.copy_gbs) + "\ngemv_gbs " + num(p.gpu.gemv_gbs) + "\n";
  return s + "checksum " + hex(fnv1a(s)) + "\n";
}

template <class T> bool field(const std::string& t, const char* name, T& v) {
  const std::string tag = std::string("\n") + name + " ";
  const auto pos = t.find(tag);
  if (pos == std::string::npos) return false;
  const char* b = t.data() + pos + tag.size();
  const char* e = t.data() + t.size();
  auto r = std::from_chars(b, e, v);
  return r.ec == std::errc{} && r.ptr != e && *r.ptr == '\n';
}

[[noreturn]] void fail(const char* msg) { throw std::runtime_error(std::string("rdna4 cache: ") + msg); }

}  // namespace

bool read_cache(const std::filesystem::path& path, const std::string& key, Profile& out) {
  if (!valid_key(key)) fail("invalid key");
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::string text(kMaxFile + 1, '\0');
  f.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (f.bad()) return false;
  text.resize(static_cast<std::size_t>(f.gcount()));
  if (text.size() > kMaxFile) return false;
  Profile p{};
  if (!field(text, "threads", p.cpu.threads) || !field(text, "ram_gbs", p.cpu.ram_gbs) ||
      !field(text, "dot_gops", p.cpu.dot_gops) || !field(text, "h2d_gbs", p.gpu.h2d_gbs) ||
      !field(text, "d2h_gbs", p.gpu.d2h_gbs) || !field(text, "copy_gbs", p.gpu.copy_gbs) ||
      !field(text, "gemv_gbs", p.gpu.gemv_gbs))
    return false;
  // Exact re-serialization checks schema, key, field order, checksum and trailing bytes at once.
  if (!valid(p) || serialize(key, p) != text) return false;
  out = p;
  return true;
}

void write_cache(const std::filesystem::path& path, const std::string& key, const Profile& p) {
  if (!valid_key(key)) fail("invalid key");
  if (!valid(p)) fail("invalid profile");
  if (path.filename().empty()) fail("invalid path");
  const std::string data = serialize(key, p);
  static std::atomic<std::uint64_t> counter{0};
  std::random_device rd;
  for (int attempt = 0; attempt < 16; ++attempt) {
    const std::uint64_t r = ((std::uint64_t(rd()) << 32) | rd()) ^ (counter.fetch_add(1) * 0x9E3779B97F4A7C15ull);
    std::filesystem::path tmp = path;
    tmp += ".tmp-" + hex(r);  // Sibling in the same directory so the rename is atomic.
#ifdef _WIN32
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
      if (GetLastError() == ERROR_FILE_EXISTS) continue;
      fail("cannot create temporary file");
    }
    DWORD n = 0;
    bool good = WriteFile(h, data.data(), static_cast<DWORD>(data.size()), &n, nullptr) && n == data.size() &&
                FlushFileBuffers(h);
    good = CloseHandle(h) && good;
    if (good && MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return;
    DeleteFileW(tmp.c_str());
#else
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) {
      if (errno == EEXIST) continue;
      fail("cannot create temporary file");
    }
    std::size_t off = 0;
    bool good = true;
    while (good && off < data.size()) {
      ssize_t w = ::write(fd, data.data() + off, data.size() - off);
      if (w > 0) off += static_cast<std::size_t>(w);
      else if (!(w < 0 && errno == EINTR)) good = false;
    }
    good = ::fsync(fd) == 0 && good;
    good = ::close(fd) == 0 && good;
    if (good && std::rename(tmp.c_str(), path.c_str()) == 0) return;
    ::unlink(tmp.c_str());
#endif
    fail("cannot write or replace cache file");
  }
  fail("cannot allocate unique temporary file");
}

}  // namespace rdna4
