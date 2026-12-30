#include <rdna4/model_process.hpp>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif

using namespace rdna4;
using namespace std::chrono_literals;
namespace fs = std::filesystem;
using Text = fs::path::string_type;

#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (0)

namespace {
std::string plain(const Text& text) { return fs::path(text).string(); }
Text native(std::string_view text) { return fs::path(text).native(); }

fs::path self() {
#ifdef _WIN32
    wchar_t path[4096];
    return fs::path(std::wstring_view(path, GetModuleFileNameW(nullptr, path, 4096)));
#else
    return fs::read_symlink("/proc/self/exe");
#endif
}

// The same program as the model's process: test MODE FILE ODD... --model-process LINK
int child(const std::vector<Text>& arguments) {
    static std::atomic<bool> closed{false};
    const auto mode = plain(arguments[1]);
    ModelProcessLink link(plain(arguments.back()), [] { closed = true; });
    if (mode == "crash") std::_Exit(3);
    if (mode == "fail") {
        link.failed("no room\nfor it");
        return 1;
    }
    if (mode == "slow") std::this_thread::sleep_for(60s);
    std::ofstream(fs::path(arguments[2]), std::ios::binary) << arguments.size();
    for (std::size_t i = 3; i + 2 < arguments.size(); ++i) std::ofstream(fs::path(arguments[2]), std::ios::binary | std::ios::app) << '\n' << plain(arguments[i]);
    link.ready(4711);
    while (!closed) std::this_thread::sleep_for(5ms);
    std::ofstream(fs::path(arguments[2]), std::ios::binary | std::ios::app) << "\nclosed";
    return 0;
}

std::string error_of(const std::vector<Text>& arguments, const std::atomic<bool>& stop) {
    try {
        (void)launch_model_process(self(), arguments, stop);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return {};
}

void parent() {
    const auto file = fs::temp_directory_path() / ("mofu model process " + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto content = [&] {
        std::ifstream in(file, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    std::atomic<bool> stop{false};
    const std::vector<std::string> odd{"", "a b", "D:\\models\\", "ends in \\", "say \"hi\"", "\\\\\"", "a\tb", "%PATH%", "x^&|y"};
    std::vector<Text> arguments{native("run"), file.native()};
    std::string expected = std::to_string(odd.size() + 5);
    for (const auto& text : odd) {
        arguments.push_back(native(text));
        expected += "\n" + text;
    }
    {
        const auto process = launch_model_process(self(), arguments, stop);
        REQUIRE(process->port() == 4711 && process->alive());
        REQUIRE(content() == expected);
    }
    REQUIRE(content() == expected + "\nclosed"); // The destructor waited for an orderly end.
    fs::remove(file);

    REQUIRE(error_of({native("fail"), file.native()}, stop) == "no room for it");
    REQUIRE(error_of({native("crash"), file.native()}, stop).find("ended while it was loading") != std::string::npos);
    const auto start = std::chrono::steady_clock::now();
    std::thread later([&] {
        std::this_thread::sleep_for(200ms);
        stop = true;
    });
    const auto stopped = error_of({native("slow"), file.native()}, stop);
    later.join();
    REQUIRE(stopped.find("stopping") != stopped.npos && std::chrono::steady_clock::now() - start < 10s);
    REQUIRE(!fs::exists(file));
    for (const auto* bad : {"", "7", "7,", ",7", "7,x", "a,b"}) {
        bool threw = false;
        try { ModelProcessLink(bad, [] {}); } catch (const std::invalid_argument&) { threw = true; }
        REQUIRE(threw);
    }
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    if (argc > 1) return child({argv, argv + argc});
    parent();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
