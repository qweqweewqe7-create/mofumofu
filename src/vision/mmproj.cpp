#include "mmproj.hpp"
#include "../gguf_reader.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <variant>

namespace rdna4 {
namespace {
using namespace gguf_detail;
using Metadata = std::variant<double, std::string, std::vector<double>>;

double scalar(Reader& in, U type) {
    switch (type) {
    case 0: return in.get<std::uint8_t>();
    case 1: return in.get<std::int8_t>();
    case 2: return in.get<std::uint16_t>();
    case 3: return in.get<std::int16_t>();
    case 4: return in.get<std::uint32_t>();
    case 5: return in.get<std::int32_t>();
    case 6: return in.get<float>();
    case 7: return in.get<std::uint8_t>() != 0;
    case 10: return double(in.get<std::uint64_t>());
    case 11: return double(in.get<std::int64_t>());
    case 12: return in.get<double>();
    default: check(false, "invalid GGUF value"); return 0;
    }
}

struct Fields {
    std::map<std::string, Metadata, std::less<>> values;

    template <class T> const T* find(std::string_view key) const {
        const auto it = values.find(key);
        return it == values.end() ? nullptr : std::get_if<T>(&it->second);
    }
    U count(std::string_view key) const {
        const auto* value = find<double>(key);
        check(value && *value >= 1 && *value <= (1 << 20) && *value == std::floor(*value),
              "vision encoder: missing or invalid " + std::string(key));
        return U(*value);
    }
    void channels(std::string_view key, float (&out)[3]) const {
        const auto* list = find<std::vector<double>>(key);
        check(list && list->size() == 3, "vision encoder: missing or invalid " + std::string(key));
        std::copy(list->begin(), list->end(), out);
    }
};
} // namespace

const VisionTensor& VisionFile::at(std::string_view name) const {
    const auto it = tensors.find(name);
    check(it != tensors.end(), "vision encoder: missing tensor " + std::string(name));
    return it->second;
}

VisionFile read_vision_file(const std::filesystem::path& path) {
    Reader in(path);
    check(in.get<U>() == 0x46554747, "vision encoder: not a GGUF file");
    const auto version = in.get<U>();
    check(version == 2 || version == 3, "vision encoder: unsupported GGUF version");
    const auto tensor_count = in.get<Bytes>(), field_count = in.get<Bytes>();
    check(tensor_count <= 100000 && field_count <= 100000, "vision encoder: oversized GGUF header");

    Fields fields;
    for (Bytes i = 0; i < field_count; ++i) {
        auto key = in.str();
        const auto type = in.get<U>();
        if (type == 8) {
            fields.values[std::move(key)] = in.str(1 << 20);
        } else if (type == 9) {
            const auto item = in.get<U>();
            const auto n = in.get<Bytes>();
            check(n <= 4096 && item != 9, "vision encoder: unexpected array in the header");
            std::vector<double> list;
            for (Bytes j = 0; j < n; ++j) {
                if (item == 8) (void)in.str(1 << 20);
                else list.push_back(scalar(in, item));
            }
            fields.values[std::move(key)] = std::move(list);
        } else {
            fields.values[std::move(key)] = scalar(in, type);
        }
    }

    VisionFile out;
    Bytes data_end = 0;
    for (Bytes i = 0; i < tensor_count; ++i) {
        auto name = in.str();
        VisionTensor tensor;
        const auto rank = in.get<U>();
        check(rank >= 1 && rank <= 4, "vision encoder: invalid tensor rank");
        tensor.elements = 1;
        for (U d = 0; d < rank; ++d) {
            tensor.shape.push_back(in.get<Bytes>());
            check(tensor.shape.back() > 0, "vision encoder: empty tensor");
            tensor.elements = mul(tensor.elements, tensor.shape.back());
        }
        tensor.type = in.get<U>();
        check(tensor.type == 0 || tensor.type == 1 || tensor.type == 30,
              "vision encoder: " + name + " is quantized; use the BF16, F16 or F32 mmproj file");
        tensor.bytes = mul(tensor.elements, tensor.type == 0 ? 4 : 2);
        tensor.offset = in.get<Bytes>();
        data_end = std::max(data_end, add(tensor.offset, tensor.bytes));
        out.tensors[std::move(name)] = std::move(tensor);
    }
    const auto* alignment = fields.find<double>("general.alignment");
    const Bytes align = alignment ? Bytes(*alignment) : 32;
    check(align >= 1 && align <= (1 << 20), "vision encoder: invalid alignment");
    const Bytes data = add(in.pos, align - 1) / align * align;
    check(add(data, data_end) <= in.size, "vision encoder: the file is truncated");
    for (auto& [name, tensor] : out.tensors) tensor.offset += data;

    const auto* architecture = fields.find<std::string>("general.architecture");
    check(architecture && *architecture == "clip", "vision encoder: expected a mmproj GGUF (architecture clip)");
    const auto* projector = fields.find<std::string>("clip.vision.projector_type");
    if (!projector) projector = fields.find<std::string>("clip.projector_type");
    check(projector != nullptr, "vision encoder: missing projector type");

    auto& c = out.config;
    c.file = path;
    c.width = fields.count("clip.vision.embedding_length");
    c.ffn = fields.count("clip.vision.feed_forward_length");
    c.heads = fields.count("clip.vision.attention.head_count");
    c.layers = fields.count("clip.vision.block_count");
    c.patch = fields.count("clip.vision.patch_size");
    c.output = fields.count("clip.vision.projection_dim");
    const auto* eps = fields.find<double>("clip.vision.attention.layer_norm_epsilon");
    check(eps && *eps > 0 && *eps < 1, "vision encoder: missing layer norm epsilon");
    c.eps = float(*eps);
    fields.channels("clip.vision.image_mean", c.mean);
    fields.channels("clip.vision.image_std", c.std);
    check(c.width % c.heads == 0 && c.std[0] > 0 && c.std[1] > 0 && c.std[2] > 0, "vision encoder: invalid header");

    if (*projector == "qwen3vl_merger") {
        c.family = VisionFamily::Qwen;
        c.merge = fields.count("clip.vision.spatial_merge_size");
        check(c.merge == 2, "vision encoder: Qwen encoders merge 2x2 patches");
        if (const auto* deepstack = fields.find<std::vector<double>>("clip.vision.is_deepstack_layers"))
            check(std::ranges::none_of(*deepstack, [](double on) { return on != 0; }),
                  "vision encoder: deepstack layers are not supported");
        const auto& grid = out.at("v.position_embd.weight");
        c.position_side = U(std::lround(std::sqrt(double(grid.shape.back()))));
        check(grid.shape.size() == 2 && grid.shape[0] == c.width &&
              Bytes(c.position_side) * c.position_side == grid.shape[1], "vision encoder: invalid position grid");
        c.projector = c.width * 4;
        c.min_tokens = 8;
        c.max_tokens = 4096;
        c.begin = "<|vision_start|>";
        c.pad = "<|image_pad|>";
        c.end = "<|vision_end|>";
    } else if (*projector == "gemma4v") {
        c.family = VisionFamily::Gemma;
        c.merge = fields.find<double>("clip.vision.projector.scale_factor")
            ? fields.count("clip.vision.projector.scale_factor") : 3;
        const auto& tables = out.at("v.position_embd.weight");
        check(tables.shape.size() == 3 && tables.shape[0] == c.width && tables.shape[2] == 2,
              "vision encoder: invalid position tables");
        c.position_side = U(tables.shape[1]);
        // The language model reads an image inside one prompt batch and one attention window, both 1024 tokens.
        c.min_tokens = 70;
        c.max_tokens = 1024;
        check(Bytes(c.max_tokens) * c.merge <= c.position_side, "vision encoder: the position tables are too short");
        check(!out.tensors.contains("v.blk.0.attn_q.input_max"), "vision encoder: clipped layers are not supported");
        c.begin = "<|image>";
        c.pad = "<|image|>";
        // Without the line break Gemma 31B reads a digit that follows the image twice ("5" as "55").
        c.end = "<image|>\n";
    } else if (*projector == "muse-glimmer" || *projector == "muse-glimmer-1.5") {
        c.family = VisionFamily::Muse;
        c.merge = fields.count("clip.vision.spatial_merge_size");
        const auto& grid = out.at("v.position_embd.weight");
        const auto& adapter = out.at("mm.0.weight");
        c.position_side = U(std::lround(std::sqrt(double(grid.shape.back()))));
        check(c.merge == 2 && grid.shape.size() == 2 && Bytes(c.position_side) * c.position_side == grid.shape[1] &&
              c.position_side % c.merge == 0 && adapter.shape.size() == 2, "vision encoder: unexpected Muse layout");
        c.projector = U(adapter.shape[1]);
        c.window = c.position_side / c.merge;
        c.min_tokens = 1;
        c.max_tokens = 4096;
        c.begin = "<|image_start|>";
        c.pad = "<|patch|>";
        c.end = "<|image_end|>";
    } else if (*projector == "pixtral") {
        c.family = VisionFamily::Pixtral;
        c.merge = fields.count("clip.vision.spatial_merge_size");
        const auto* silu = fields.find<double>("clip.use_silu");
        const auto* base = fields.find<double>("clip.rope.freq_base");
        check(c.merge == 2 && silu && *silu != 0 && (!base || *base == 10000) && out.tensors.contains("mm.patch_merger.weight") &&
              out.tensors.contains("v.token_embd.img_break"), "vision encoder: unexpected Pixtral layout");
        c.projector = c.width;
        c.longest_edge = fields.count("clip.vision.image_size");
        c.row_breaks = true;
        c.min_tokens = 1;
        const auto side = (c.longest_edge + c.patch * c.merge - 1) / (c.patch * c.merge);
        c.max_tokens = side * side + side - 1;
        c.pad = "[IMG]";
        c.end = "[IMG_END]";
    } else {
        check(false, "vision encoder: " + *projector + " is not supported yet");
    }
    return out;
}

VisionConfig read_vision_config(const std::filesystem::path& mmproj) { return read_vision_file(mmproj).config; }
} // namespace rdna4
