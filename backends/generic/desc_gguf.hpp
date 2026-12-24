#pragma once
// DenseDecoderDesc from a g4::GGUFFile (host only; shared by engine.hip and the CPU tests).

#include "../gemma4/gguf.hpp"
#include "dense_ext.hpp"
#include <rdna4/runtime/decoder_desc.hpp>

#include <optional>
#include <string>

namespace gd {

inline rdna4::runtime::DenseDecoderDesc dense_desc(const g4::GGUFFile & f) {
    using namespace rdna4::runtime;
    const auto num = [&](const std::string & key) -> std::optional<double> {
        const auto * v = f.get_kv(key);
        if (!v || v->type == g4::GGUFValType::STRING || v->type == g4::GGUFValType::ARRAY) return std::nullopt;
        return v->as_f64();
    };
    const auto tensor = [&](const std::string & name) -> std::optional<DenseTensor> {
        const auto * t = f.find_tensor(name);
        if (!t) return std::nullopt;
        return DenseTensor{static_cast<QType>(t->type), t->ne[0], t->ne[1], t->nbytes};
    };
    return parse_dense_decoder(f.get_str("general.architecture"), num, tensor);
}

inline DenseExt dense_ext(const g4::GGUFFile & f, rdna4::runtime::DenseArch arch) {
    const auto num = [&](const std::string & key) -> std::optional<double> {
        const auto * v = f.get_kv(key);
        if (!v || v->type == g4::GGUFValType::STRING || v->type == g4::GGUFValType::ARRAY) return std::nullopt;
        return v->as_f64();
    };
    const auto str = [&](const std::string & key) -> std::string {
        const auto * v = f.get_kv(key);
        return v && v->type == g4::GGUFValType::STRING ? f.get_str(key) : std::string();
    };
    return parse_dense_ext(f.get_str("general.architecture"), arch, num, str);
}

} // namespace gd
