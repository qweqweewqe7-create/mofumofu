#pragma once
// Read-only model files: parallel reads for loading, a mapping for scattered rows.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace qx {
class File {
public:
    explicit File(const std::filesystem::path&);
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    void read(void* to, std::uint64_t at, std::size_t bytes) const; // Any thread.
    const std::uint8_t* map();                                      // Whole file, mapped on first use.
    std::uint64_t size() const { return size_; }

private:
    void *file_ = nullptr, *mapping_ = nullptr;
    const std::uint8_t* view_ = nullptr;
    std::uint64_t size_ = 0;
};
// Threads that stay, for many short parallel jobs.
class Crew {
public:
    explicit Crew(unsigned threads);
    ~Crew();
    void run(std::size_t count, const std::function<void(std::size_t)>& job); // One caller at a time. Throws what a job threw.

private:
    void work();
    void take();
    std::vector<std::thread> threads_;
    std::atomic<unsigned> round_{0}, busy_{0};
    std::atomic<std::size_t> next_{0};
    std::size_t count_ = 0;
    const std::function<void(std::size_t)>* job_ = nullptr;
    std::mutex guard_;
    std::exception_ptr error_;
    std::atomic<bool> stop_{false};
};
// Runs job(0 .. count - 1) on several threads. The first exception is thrown again here.
void parallel(std::size_t count, unsigned threads, const std::function<void(std::size_t)>& job);
// Asks Windows to read these ranges of a mapping ahead of their use.
void read_ahead(std::span<const std::span<const std::uint8_t>> ranges);
} // namespace qx
