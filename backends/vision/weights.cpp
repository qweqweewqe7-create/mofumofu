#include "weights.hpp"
#include "kernels.hpp"
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

namespace rdna4::vision {
namespace {
std::uint16_t half_bits(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, 4);
    const std::uint16_t sign = std::uint16_t(bits >> 16 & 0x8000);
    const float magnitude = std::fabs(value);
    if (!(magnitude < 65520.0f)) throw std::runtime_error("vision encoder: a weight is outside the FP16 range");
    if (magnitude < 6.103515625e-05f) return sign | std::uint16_t(std::nearbyint(magnitude * 16777216.0f));
    bits &= 0x7FFFFFFF;
    bits += 0xFFF + (bits >> 13 & 1);
    return sign | std::uint16_t((bits >> 13) - (112 << 10));
}
} // namespace

std::size_t WeightStore::place(std::size_t bytes) {
    const auto offset = size_;
    size_ += (bytes + 255) / 256 * 256;
    return offset;
}

std::size_t WeightStore::vector(const std::string& name, std::size_t count, std::size_t first, std::size_t total) {
    const auto& t = file_.at(name);
    if (t.elements != (total ? total : count) || first + count > t.elements)
        throw std::runtime_error("vision encoder: unexpected shape of " + name);
    Job job;
    job.tensor = &t;
    job.to = place(count * 4);
    job.first = first;
    job.count = count;
    jobs_.push_back(job);
    return job.to - begin_;
}

void WeightStore::add_to_last(const std::string& name) {
    auto& job = jobs_.back();
    job.add = &file_.at(name);
    if (job.half || job.add->elements != job.tensor->elements)
        throw std::runtime_error("vision encoder: unexpected shape of " + name);
}

const VisionTensor& WeightStore::shaped(const std::string& name, int columns, int depth) const {
    const auto& t = file_.at(name);
    if (t.shape != std::vector<std::uint64_t>{std::uint64_t(depth), std::uint64_t(columns)})
        throw std::runtime_error("vision encoder: unexpected shape of " + name);
    return t;
}

Matrix WeightStore::stack(const std::vector<Part>& parts, int columns, int depth, int block, bool bias,
                          const std::vector<int>& inputs) {
    const int count = int(parts.size());
    const auto fits = [](const std::vector<int>& order, int size) { return order.empty() || order.size() == std::size_t(size); };
    if (columns % block || (bias && block != columns) || !fits(inputs, depth))
        throw std::logic_error("vision encoder: unsupported matrix layout");
    Matrix m;
    m.columns = columns * count;
    m.depth = round_up(depth, kDepthAlign);
    const auto row = std::size_t(m.depth) * 2, to = place(row * m.columns);
    for (int i = 0; i < count; ++i) {
        if (!fits(parts[i].rows, columns)) throw std::logic_error("vision encoder: unsupported matrix layout");
        Job job;
        job.tensor = &shaped(parts[i].name + ".weight", columns, depth);
        job.to = to + row * block * i;
        job.count = job.tensor->elements;
        job.row = depth;
        job.stride = m.depth;
        job.block = block;
        job.step = block * count;
        job.half = true;
        job.rows = parts[i].rows;
        job.inputs = inputs;
        job.scale = parts[i].scale;
        jobs_.push_back(job);
    }
    m.weight = to - begin_;
    if (!bias) return m;
    const auto biases = place(std::size_t(m.columns) * 4);
    for (int i = 0; i < count; ++i) {
        Job job;
        job.tensor = &file_.at(parts[i].name + ".bias");
        if (job.tensor->elements != std::uint64_t(columns))
            throw std::runtime_error("vision encoder: unexpected shape of " + parts[i].name + ".bias");
        job.to = biases + std::size_t(columns) * 4 * i;
        job.count = columns;
        job.rows = parts[i].rows;
        job.scale = parts[i].scale;
        jobs_.push_back(job);
    }
    m.bias = biases - begin_;
    return m;
}

Matrix WeightStore::matrix(const Part& part, int columns, int depth, bool bias, const std::vector<int>& inputs) {
    return stack({part}, columns, depth, columns, bias, inputs);
}

void WeightStore::load() {
    data_.host(size_);
    std::vector<std::uint16_t> from_bf16(65536);
    for (std::uint32_t i = 0; i < 65536; ++i) {
        const std::uint32_t bits = i << 16;
        float value;
        std::memcpy(&value, &bits, 4);
        from_bf16[i] = std::fabs(value) < 65520.0f ? half_bits(value) : 0xFFFF; // 0xFFFF marks what FP16 cannot hold.
    }
    std::atomic<std::size_t> next{0};
    std::mutex mutex;
    std::exception_ptr failure;
    const auto work = [&] {
        try {
            std::ifstream in(file_.config.file, std::ios::binary);
            std::vector<char> raw;
            const auto fetch = [&](const VisionTensor& t, std::size_t first, std::size_t count) {
                const std::size_t size = t.type == 0 ? 4 : 2;
                raw.resize(count * size);
                in.seekg(std::streamoff(t.offset + first * size));
                if (!in.read(raw.data(), std::streamsize(raw.size())))
                    throw std::runtime_error("vision encoder: cannot read the weights");
            };
            const auto value = [&](const VisionTensor& t, std::size_t i) {
                float f;
                if (t.type == 0) {
                    std::memcpy(&f, &raw[i * 4], 4);
                    return f;
                }
                if (t.type == 1) throw std::runtime_error("vision encoder: FP16 vectors are not supported");
                std::uint16_t bits;
                std::memcpy(&bits, &raw[i * 2], 2);
                const std::uint32_t wide = std::uint32_t(bits) << 16;
                std::memcpy(&f, &wide, 4);
                return f;
            };
            for (std::size_t j; (j = next.fetch_add(1)) < jobs_.size();) {
                const auto& job = jobs_[j];
                const auto& t = *job.tensor;
                fetch(t, job.first, job.count);
                if (!job.half) {
                    auto* to = reinterpret_cast<float*>(data_ + job.to);
                    for (std::size_t i = 0; i < job.count; ++i)
                        to[job.rows.empty() ? i : std::size_t(job.rows[i])] = value(t, i) * job.scale;
                    if (job.add) {
                        fetch(*job.add, job.first, job.count);
                        for (std::size_t i = 0; i < job.count; ++i) to[i] += value(*job.add, i);
                    }
                    continue;
                }
                for (std::size_t row = 0; row < job.count / job.row; ++row) {
                    const auto place = job.rows.empty() ? row : std::size_t(job.rows[row]);
                    auto* to = reinterpret_cast<std::uint16_t*>(data_ + job.to) +
                               (place / job.block * job.step + place % job.block) * job.stride;
                    const auto first = row * job.row;
                    for (int i = 0; i < job.row; ++i) {
                        auto& half = to[job.inputs.empty() ? i : job.inputs[i]];
                        if (t.type == 0 || job.scale != 1) {
                            half = half_bits(value(t, first + i) * job.scale);
                            continue;
                        }
                        std::uint16_t bits;
                        std::memcpy(&bits, &raw[(first + i) * 2], 2);
                        half = t.type == 30 ? from_bf16[bits] : bits;
                        if ((half & 0x7C00) == 0x7C00)
                            throw std::runtime_error("vision encoder: a weight is outside the FP16 range");
                    }
                    std::fill(to + job.row, to + job.stride, std::uint16_t(0));
                }
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            if (!failure) failure = std::current_exception();
            next = jobs_.size();
        }
    };
    {
        std::vector<std::jthread> threads;
        for (unsigned i = 0; i < std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u); ++i) threads.emplace_back(work);
    }
    if (failure) std::rethrow_exception(failure);
}

UnitStream::~UnitStream() {
    if (copies_) {
        (void)hipStreamSynchronize(copies_);
        (void)hipStreamDestroy(copies_);
    }
    for (auto& slot : slots_)
        for (const auto event : {slot.uploaded, slot.used})
            if (event) (void)hipEventDestroy(event);
}

void UnitStream::open(std::size_t slot_bytes) {
    check(hipStreamCreate(&copies_), "create copy stream");
    for (auto& slot : slots_) {
        slot.data.device(slot_bytes);
        check(hipEventCreateWithFlags(&slot.uploaded, hipEventDisableTiming), "create event");
        check(hipEventCreateWithFlags(&slot.used, hipEventDisableTiming), "create event");
    }
}

void UnitStream::upload(const WeightStore& store, const Unit& unit, Slot& slot) {
    // An event that was never recorded counts as complete.
    check(hipStreamWaitEvent(copies_, slot.used, 0), "wait for a buffer");
    store.upload(copies_, unit, slot.data);
    check(hipEventRecord(slot.uploaded, copies_), "record upload");
    slot.unit = &unit;
}

const std::byte* UnitStream::next(const WeightStore& store, hipStream_t stream, const Unit& now, const Unit* after) {
    check(hipEventRecord(slots_[current_].used, stream), "record use");
    current_ ^= 1;
    auto& slot = slots_[current_];
    if (slot.unit != &now) upload(store, now, slot);
    check(hipStreamWaitEvent(stream, slot.uploaded, 0), "wait for weights");
    slot.unit = nullptr;
    if (after) upload(store, *after, slots_[current_ ^ 1]);
    return slot.data;
}
} // namespace rdna4::vision
