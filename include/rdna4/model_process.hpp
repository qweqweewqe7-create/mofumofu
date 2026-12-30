#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rdna4 {
// The model in a process of its own. HIP keeps gigabytes of VRAM (scratch, code, pools) for as long as a process lives,
// so a server that is to give the memory back has to end the process that holds the model.
class ModelProcess {
public:
    virtual ~ModelProcess() = default; // Asks the process to end, and ends it if it does not.
    virtual std::uint16_t port() const = 0; // Its server listens on 127.0.0.1.
    virtual bool alive() const = 0;
};

// Starts `program` with `arguments` and "--model-process LINK", on the same console, and waits until its server listens.
// Throws std::runtime_error with the message of the process if it ends before, or when `stop` is set.
std::unique_ptr<ModelProcess> launch_model_process(const std::filesystem::path& program,
                                                   std::vector<std::filesystem::path::string_type> arguments,
                                                   const std::atomic<bool>& stop);

// The other end, inside the new process.
class ModelProcessLink {
public:
    // `link` is the value of --model-process. If the parent ends or lets go while the model is loading, this process ends
    // at once; later `on_close` runs, and the process has 20 seconds to end by itself.
    ModelProcessLink(const std::string& link, std::function<void()> on_close);
    void ready(std::uint16_t port);
    void failed(const std::string& message);
private:
    struct State;
    std::shared_ptr<State> state_;
};
} // namespace rdna4
