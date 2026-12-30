#pragma once
// NemoChonk-Nano-95B external DFlash-2 drafter (TensorFold NemoChonk-Nano-95B-A7B-DFlash2): the config contract, how a
// --draft path is classified, the options, the VRAM layout that the planner and the backend share byte for byte, the
// width / arm policies, and CPU references of the drafter kernels. HIP-free: tests/nemochonk_cpu_test.cpp runs all of it.
//
// Contract (verified against the real weights on dumped target states, scratch design §1):
//   tap k      the normalized input the target's next consumer reads after block L = target_layer_ids[k]:
//              rms(hc_attn_read[L+1] . streams) * attn_norm[L+1], and for L = 39 rms(hc_head_read . streams) * output_norm
//   context    c(t) = rms(fc . [tap_0..tap_4](t)) * hidden_norm; K_l(t) = rope_l(rms_head(W_k c) * k_norm, t), V_l = W_v c
//   block      x_0 = E[anchor], x_b = E[mask]; per layer: n = rms(x) * in_ln; dyn = W_kp n ([side][tap][group]);
//              u = conv_0(n); q, k, v = W u; per-head rms; NEOX RoPE (theta 1e4) except layer 4; attention over the
//              committed context (window 4096 on layers 0..3, all of it on layer 4) and all block rows (no causal mask);
//              x += conv_1(W_o a); the same around the SiLU-gated MLP; f = rms(x) * norm; logits_b = W_out f_b (b >= 1)
//   selector   C_b = top-32 logits_b; score = logit + succ[c] . (pred[prev] * (W_sel f_b)); prev_1 = anchor

#include <rdna4/json.hpp>
#include <rdna4/kernels/quant.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nc {
namespace df2 {

// ---- Shape of the one drafter this backend runs -------------------------------------------------------------------
inline constexpr int kHidden = 3072, kLayers = 5, kFF = 12288, kTaps = 5, kTargetLayers = 40;
inline constexpr int kHeads = 24, kKvHeads = 8, kHeadDim = 128, kGqa = kHeads / kKvHeads; // 3:1 GQA
inline constexpr int kVocab = 262144;
inline constexpr int kSwaCells = 4096;                  // ring of layers 0..3 (= sliding_window)
inline constexpr int kOwnCells = 16;                    // the block's own keys/values lie behind each layer's ring
inline constexpr int kSwaStride = kSwaCells + kOwnCells; // 4112 cells a kv head of an SWA layer
inline constexpr int kFullLayer = 4;                     // the full-attention, no-RoPE layer
inline constexpr int kConvTaps = 4, kConvGroup = 16, kConvGroups = kHidden / kConvGroup; // 192
inline constexpr int kMix = 2 * kConvTaps * kConvGroups; // 1536 dynamic conv weights a row: [side][tap][group]
inline constexpr int kSelRank = 256, kSelTop = 32;
inline constexpr int kBlockMin = 2, kBlockMax = 16, kBlockDefault = 8;
inline constexpr int kTapWidth = kTaps * kHidden;        // 15360: fc input
inline constexpr int kQRows = kHeads * kHeadDim;         // 3072
inline constexpr int kKvRows = 2 * kKvHeads * kHeadDim; // 2048: k then v
inline constexpr int kQkvRows = kQRows + kKvRows;        // 5120
inline constexpr int kFlushRows = 64;                    // context rows a flush launch takes at most (flush_rows())
inline constexpr int kTapLayers[kTaps] = {0, 10, 19, 29, 39};
inline constexpr float kEps = 1e-6f;
inline constexpr double kRopeTheta = 10000.0;
inline constexpr std::size_t kAlign = 256;

// Block attention: one wave reads up to kAttnTilesEach tiles of kAttnTile cells for kAttnGroup queries of one kv head.
inline constexpr int kAttnTile = 16, kAttnTilesEach = 16, kAttnGroup = 16, kAttnPart = kAttnGroup * (kHeadDim + 2);
// Query groups of one kv head: B rows x 3 heads, rounded up (B = 8 -> 2, B = 16 -> 3). Scratch, read grid.y and join agree.
constexpr int attn_groups_per_kv(int block) noexcept { return (block * kGqa + kAttnGroup - 1) / kAttnGroup; }
// Parts of a layer whose ring has `cap` cells: tiles 0 .. cap/16 - 1 of the ring and one more for the own block.
constexpr int attn_parts(std::uint32_t cap) noexcept { return int(cap / kAttnTile) / kAttnTilesEach + 1; }
constexpr std::uint32_t align16(std::uint32_t n) noexcept { return (n + 15u) & ~15u; }
constexpr std::size_t align_up(std::size_t n, std::size_t a = kAlign) noexcept { return (n + a - 1) / a * a; }
// Floats of the selector scratch of a row: one maximum per run of 256 logits (NaN where the run holds a value that is not
// finite), then 32 tokens, 32 logits and the row's not-finite flag (int bits, written by the top-32 pass).
constexpr std::size_t choice_stride(std::size_t vocab) noexcept { return (vocab + 255) / 256 + 2 * kSelTop + 1; }
// Context rows one flush launch may take: no two rows of a launch may land in the same ring cell (position % cap), so a
// layer-4 ring smaller than kFlushRows (MOFU_NEMO_DF2_FULL_CTX 16..48) takes at most cap rows a launch. Launches on one
// stream run in order, so the newest position of a cell wins as with sequential stores.
constexpr int flush_rows(std::uint32_t full_cap) noexcept {
    return int(std::max<std::uint32_t>(1u, std::min<std::uint32_t>({std::uint32_t(kFlushRows), full_cap, std::uint32_t(kSwaCells)})));
}

inline float bf16_to_f32(std::uint16_t v) noexcept {
    const std::uint32_t bits = std::uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// ---- config.json ----------------------------------------------------------------------------------------------------
struct DflashConfig {
    std::vector<std::string> architectures, layer_types;
    int num_hidden_layers = 0, hidden_size = 0, intermediate_size = 0, num_target_layers = 0;
    int vocab_size = 0, draft_vocab_size = 0, head_dim = 0, num_attention_heads = 0, num_key_value_heads = 0;
    int sliding_window = 0, block_size = 0, mask_token_id = -1, conv_kernel_size = 0, conv_group_size = 0;
    int selector_rank = 0, selector_top_k = 0;
    bool is_causal = true;
    double rms_norm_eps = 0, rope_theta = 0;
    std::vector<int> no_rope_layers, target_layer_ids;
    std::string tap_mode;

    // Throws std::invalid_argument naming the first field that is missing or differs from the supported drafter.
    static DflashConfig parse(std::string_view text);
    static DflashConfig load(const std::filesystem::path& config_json);
};

namespace detail {
[[noreturn]] inline void bad(const std::string& field, const std::string& why) {
    throw std::invalid_argument("NemoChonk DFlash-2 config: " + field + " " + why);
}
inline const rdna4::json::Value& need(const rdna4::json::Object& o, std::string_view key, const std::string& where) {
    const auto it = o.find(key);
    if (it == o.end()) bad(where + std::string(key), "is missing");
    return it->second;
}
inline long long as_int(const rdna4::json::Value& v, const std::string& field) {
    const auto* n = v.get_if<rdna4::json::Number>();
    if (!n) bad(field, "is not a number");
    long long out = 0;
    const auto& s = n->spelling;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size()) bad(field, "is not an integer (" + s + ")");
    return out;
}
inline double as_double(const rdna4::json::Value& v, const std::string& field) {
    const auto* n = v.get_if<rdna4::json::Number>();
    if (!n) bad(field, "is not a number");
    char* end = nullptr;
    const double out = std::strtod(n->spelling.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(out)) bad(field, "is not a finite number (" + n->spelling + ")");
    return out;
}
inline bool as_bool(const rdna4::json::Value& v, const std::string& field) {
    const auto* b = v.get_if<bool>();
    if (!b) bad(field, "is not a boolean");
    return *b;
}
inline std::string as_string(const rdna4::json::Value& v, const std::string& field) {
    const auto* s = v.get_if<std::string>();
    if (!s) bad(field, "is not a string");
    return *s;
}
inline std::vector<int> as_ints(const rdna4::json::Value& v, const std::string& field) {
    const auto* a = v.get_if<rdna4::json::Array>();
    if (!a) bad(field, "is not an array");
    std::vector<int> out;
    for (const auto& e : *a) {
        const long long x = as_int(e, field + "[]");
        if (x < std::numeric_limits<int>::min() || x > std::numeric_limits<int>::max()) bad(field, "has an element out of range");
        out.push_back(int(x));
    }
    return out;
}
inline std::vector<std::string> as_strings(const rdna4::json::Value& v, const std::string& field) {
    const auto* a = v.get_if<rdna4::json::Array>();
    if (!a) bad(field, "is not an array");
    std::vector<std::string> out;
    for (const auto& e : *a) out.push_back(as_string(e, field + "[]"));
    return out;
}
inline int as_int32(const rdna4::json::Value& v, const std::string& field) {
    const long long x = as_int(v, field);
    if (x < std::numeric_limits<int>::min() || x > std::numeric_limits<int>::max()) bad(field, "is out of range");
    return int(x);
}
inline void expect(bool ok, const std::string& field, const std::string& want) {
    if (!ok) bad(field, "must be " + want);
}
} // namespace detail

inline DflashConfig DflashConfig::parse(std::string_view text) {
    using namespace detail;
    rdna4::json::Value root;
    try {
        root = rdna4::json::parse(text);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("NemoChonk DFlash-2 config: not JSON (") + e.what() + ")");
    }
    const auto* top = root.get_if<rdna4::json::Object>();
    if (!top) throw std::invalid_argument("NemoChonk DFlash-2 config: top level is not an object");
    const auto& o = *top;
    const auto* dfv = &need(o, "dflash_config", "");
    const auto* df = dfv->get_if<rdna4::json::Object>();
    if (!df) bad("dflash_config", "is not an object");
    DflashConfig c;
    c.architectures = as_strings(need(o, "architectures", ""), "architectures");
    c.num_hidden_layers = as_int32(need(o, "num_hidden_layers", ""), "num_hidden_layers");
    c.hidden_size = as_int32(need(o, "hidden_size", ""), "hidden_size");
    c.intermediate_size = as_int32(need(o, "intermediate_size", ""), "intermediate_size");
    c.num_target_layers = as_int32(need(o, "num_target_layers", ""), "num_target_layers");
    c.vocab_size = as_int32(need(o, "vocab_size", ""), "vocab_size");
    c.draft_vocab_size = as_int32(need(o, "draft_vocab_size", ""), "draft_vocab_size");
    c.head_dim = as_int32(need(o, "head_dim", ""), "head_dim");
    c.num_attention_heads = as_int32(need(o, "num_attention_heads", ""), "num_attention_heads");
    c.num_key_value_heads = as_int32(need(o, "num_key_value_heads", ""), "num_key_value_heads");
    c.is_causal = as_bool(need(o, "is_causal", ""), "is_causal");
    c.sliding_window = as_int32(need(o, "sliding_window", ""), "sliding_window");
    c.no_rope_layers = as_ints(need(o, "no_rope_layers", ""), "no_rope_layers");
    c.layer_types = as_strings(need(o, "layer_types", ""), "layer_types");
    c.rms_norm_eps = as_double(need(o, "rms_norm_eps", ""), "rms_norm_eps");
    // RoPE: top-level rope_theta and/or rope_parameters.rope_theta (equal when both are there), plain RoPE only.
    std::optional<double> top_theta, nested_theta;
    if (o.contains("rope_theta")) top_theta = as_double(o.at("rope_theta"), "rope_theta");
    if (o.contains("rope_parameters")) {
        const auto* rp = o.at("rope_parameters").get_if<rdna4::json::Object>();
        if (!rp) bad("rope_parameters", "is not an object");
        if (rp->contains("rope_theta")) nested_theta = as_double(rp->at("rope_theta"), "rope_parameters.rope_theta");
        if (rp->contains("rope_type"))
            expect(as_string(rp->at("rope_type"), "rope_parameters.rope_type") == "default", "rope_parameters.rope_type",
                   "\"default\"");
    }
    if (o.contains("rope_scaling") && !o.at("rope_scaling").get_if<std::nullptr_t>())
        bad("rope_scaling", "must be null or absent (no RoPE scaling)");
    if (!top_theta && !nested_theta) bad("rope_theta", "is missing");
    if (top_theta && nested_theta && *top_theta != *nested_theta)
        bad("rope_theta", "differs from rope_parameters.rope_theta");
    c.rope_theta = top_theta ? *top_theta : *nested_theta;
    const std::string d = "dflash_config.";
    c.tap_mode = as_string(need(*df, "tap_mode", d), d + "tap_mode");
    c.target_layer_ids = as_ints(need(*df, "target_layer_ids", d), d + "target_layer_ids");
    c.conv_kernel_size = as_int32(need(*df, "conv_kernel_size", d), d + "conv_kernel_size");
    c.conv_group_size = as_int32(need(*df, "conv_group_size", d), d + "conv_group_size");
    c.selector_rank = as_int32(need(*df, "selector_rank", d), d + "selector_rank");
    c.selector_top_k = as_int32(need(*df, "selector_top_k", d), d + "selector_top_k");
    c.block_size = as_int32(need(*df, "block_size", d), d + "block_size");
    c.mask_token_id = as_int32(need(*df, "mask_token_id", d), d + "mask_token_id");

    expect(std::find(c.architectures.begin(), c.architectures.end(), "DFlash2DraftModel") != c.architectures.end(),
           "architectures", "a list containing \"DFlash2DraftModel\"");
    expect(c.num_hidden_layers == kLayers, "num_hidden_layers", std::to_string(kLayers));
    expect(c.hidden_size == kHidden, "hidden_size", std::to_string(kHidden));
    expect(c.intermediate_size == kFF, "intermediate_size", std::to_string(kFF));
    expect(c.num_target_layers == kTargetLayers, "num_target_layers", std::to_string(kTargetLayers));
    expect(c.vocab_size == kVocab, "vocab_size", std::to_string(kVocab));
    expect(c.draft_vocab_size == kVocab, "draft_vocab_size", std::to_string(kVocab));
    expect(c.head_dim == kHeadDim, "head_dim", std::to_string(kHeadDim));
    expect(c.num_attention_heads == kHeads, "num_attention_heads", std::to_string(kHeads));
    expect(c.num_key_value_heads == kKvHeads, "num_key_value_heads", std::to_string(kKvHeads));
    expect(!c.is_causal, "is_causal", "false");
    expect(c.sliding_window == kSwaCells, "sliding_window", std::to_string(kSwaCells));
    expect(c.no_rope_layers == std::vector<int>{kFullLayer}, "no_rope_layers", "[4]");
    expect(c.layer_types == std::vector<std::string>{"sliding_attention", "sliding_attention", "sliding_attention",
                                                     "sliding_attention", "full_attention"},
           "layer_types", "4 x \"sliding_attention\" then \"full_attention\"");
    expect(c.tap_mode == "block_readout", d + "tap_mode", "\"block_readout\"");
    expect(c.target_layer_ids == std::vector<int>(std::begin(kTapLayers), std::end(kTapLayers)), d + "target_layer_ids",
           "[0, 10, 19, 29, 39]");
    expect(c.conv_kernel_size == kConvTaps, d + "conv_kernel_size", std::to_string(kConvTaps));
    expect(c.conv_group_size == kConvGroup, d + "conv_group_size", std::to_string(kConvGroup));
    expect(c.selector_rank == kSelRank, d + "selector_rank", std::to_string(kSelRank));
    expect(c.selector_top_k == kSelTop, d + "selector_top_k", std::to_string(kSelTop));
    expect(c.block_size >= kBlockDefault, d + "block_size", ">= " + std::to_string(kBlockDefault));
    expect(c.mask_token_id >= 0 && c.mask_token_id < kVocab, d + "mask_token_id", "in [0, 262144)");
    expect(c.rms_norm_eps > 0, "rms_norm_eps", "> 0");
    expect(c.rope_theta == kRopeTheta, "rope_theta", "10000");
    return c;
}

inline DflashConfig DflashConfig::load(const std::filesystem::path& config_json) {
    std::ifstream in(config_json, std::ios::binary);
    if (!in) throw std::runtime_error("NemoChonk DFlash-2: cannot open " + config_json.string());
    std::stringstream text;
    text << in.rdbuf();
    if (text.str().size() > (1u << 20)) throw std::invalid_argument("NemoChonk DFlash-2 config: " + config_json.string() + " is too large");
    return parse(text.str());
}

// ---- GGUF architecture (no tensor data is read) -------------------------------------------------------------------
// general.architecture of a GGUF file, or nullopt when it is no GGUF. Throws std::runtime_error on a damaged header.
inline std::optional<std::string> gguf_architecture(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + file.string());
    char magic[4] = {};
    in.read(magic, 4);
    if (!in || std::memcmp(magic, "GGUF", 4) != 0) return std::nullopt;
    const auto fail = [&](const char* why) -> std::runtime_error {
        return std::runtime_error("damaged GGUF header in " + file.string() + ": " + why);
    };
    const auto u32 = [&] {
        std::uint32_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 4);
        if (!in) throw fail("truncated");
        return v;
    };
    const auto u64 = [&] {
        std::uint64_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 8);
        if (!in) throw fail("truncated");
        return v;
    };
    const auto text = [&](std::uint64_t limit) {
        const std::uint64_t n = u64();
        if (n > limit) throw fail("string too long");
        std::string s(std::size_t(n), '\0');
        in.read(s.data(), std::streamsize(n));
        if (!in) throw fail("truncated");
        return s;
    };
    const auto scalar_bytes = [](std::uint32_t type) -> std::uint64_t {
        switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
        }
    };
    const std::uint32_t version = u32();
    if (version < 2 || version > 3) throw fail("unsupported version");
    (void)u64(); // tensors
    const std::uint64_t n_kv = u64();
    if (n_kv > (1u << 20)) throw fail("too many keys");
    for (std::uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = text(1u << 16);
        const std::uint32_t type = u32();
        if (key == "general.architecture") {
            if (type != 8) throw fail("general.architecture is not a string");
            return text(1u << 10);
        }
        if (type == 8) {
            (void)text(1u << 26);
        } else if (type == 9) {
            const std::uint32_t inner = u32();
            const std::uint64_t n = u64();
            if (inner == 8) {
                if (n > (1u << 24)) throw fail("array too long");
                for (std::uint64_t j = 0; j < n; ++j) (void)text(1u << 20);
            } else {
                const std::uint64_t each = scalar_bytes(inner);
                if (!each || n > (std::uint64_t(1) << 32)) throw fail("bad array");
                in.seekg(std::streamoff(n * each), std::ios::cur);
                if (!in) throw fail("truncated");
            }
        } else {
            const std::uint64_t each = scalar_bytes(type);
            if (!each) throw fail("bad value type");
            in.seekg(std::streamoff(each), std::ios::cur);
            if (!in) throw fail("truncated");
        }
    }
    throw fail("no general.architecture");
}

// ---- What a --draft path is ---------------------------------------------------------------------------------------
enum class NemoDraftKind : std::uint8_t { Mtp, Dflash2 };

struct NemoDraftFile {
    NemoDraftKind kind{};
    std::filesystem::path path;    // as given
    std::filesystem::path config;  // DFlash-2: config.json
    std::filesystem::path weights; // DFlash-2: model.safetensors; MTP: the GGUF
};

// A folder or config.json or *.safetensors of a DFlash-2 drafter (both files beside each other), or a NemoChonk GGUF with
// the native MTP layer. Anything else throws (std::invalid_argument for a wrong kind, std::runtime_error when unreadable).
inline NemoDraftFile classify_nemo_draft(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto pair = [&](const fs::path& dir) {
        NemoDraftFile f{NemoDraftKind::Dflash2, path, dir / "config.json", dir / "model.safetensors"};
        if (!fs::is_regular_file(f.config, ec)) throw std::invalid_argument("NemoChonk DFlash-2 draft " + path.string() + ": no config.json beside it");
        if (!fs::is_regular_file(f.weights, ec))
            throw std::invalid_argument("NemoChonk DFlash-2 draft " + path.string() + ": no model.safetensors beside it");
        return f;
    };
    if (fs::is_directory(path, ec)) return pair(path);
    if (!fs::is_regular_file(path, ec)) throw std::runtime_error("NemoChonk draft " + path.string() + " does not exist");
    const auto name = path.filename().string();
    const auto ext = path.extension().string();
    if (name == "config.json" || ext == ".safetensors") return pair(path.parent_path().empty() ? fs::path(".") : path.parent_path());
    const auto arch = gguf_architecture(path);
    if (!arch) throw std::invalid_argument("NemoChonk draft " + path.string() + " is neither a DFlash-2 folder nor a GGUF file");
    if (*arch == "nemochonk") return {NemoDraftKind::Mtp, path, {}, path};
    if (*arch == "dflash")
        throw std::invalid_argument("NemoChonk draft " + path.string() + ": DFlash-2 GGUF files are not supported, pass the folder "
                                    "with config.json and model.safetensors");
    throw std::invalid_argument("NemoChonk draft " + path.string() + " has GGUF architecture \"" + *arch +
                                "\" (expects nemochonk MTP or a DFlash-2 folder)");
}

// At most one native MTP draft and one DFlash-2 drafter.
struct NemoDraftSpec {
    std::optional<NemoDraftFile> mtp, dflash;
    bool empty() const { return !mtp && !dflash; }
    void add(const std::filesystem::path& path) {
        auto f = classify_nemo_draft(path);
        auto& slot = f.kind == NemoDraftKind::Mtp ? mtp : dflash;
        if (slot)
            throw std::invalid_argument(std::string("NemoChonk takes one ") +
                                        (f.kind == NemoDraftKind::Mtp ? "native MTP draft" : "DFlash-2 drafter") + ": got " +
                                        slot->path.string() + " and " + path.string());
        slot = std::move(f);
    }
};

// ---- Options -------------------------------------------------------------------------------------------------------
enum class DraftQuant : std::uint8_t { Q4_0, Q8_0 };
enum class DraftHead : std::uint8_t { Shared, Q4_0 };

struct DflashOptions {
    DraftQuant quant = DraftQuant::Q4_0; // MOFU_NEMO_DF2_QUANT   q4_0 | q8_0
    DraftHead head = DraftHead::Shared;  // MOFU_NEMO_DF2_HEAD    shared (target Q8 head) | q4_0 (own copy, +432 MiB)
    int block = kBlockDefault;           // MOFU_NEMO_DF2_BLOCK   2..16
    std::uint32_t full_ctx = 0;          // MOFU_NEMO_DF2_FULL_CTX layer-4 KV cells, 0 = the context
    bool selector = true;                // MOFU_NEMO_DF2_SELECTOR 1 | 0 (0: plain argmax of the drafter logits)
    bool graph = true;                   // MOFU_NEMO_DF2_GRAPH   1 | 0
    bool pacer = true;                   // MOFU_NEMO_DF2_PACER   1 | 0 (0: always draft)
    float conf = 0.0f;                   // MOFU_NEMO_DF2_CONF    0 = cost model, (0, 1] = fixed running-product threshold

    // Layer-4 cells: the context (or MOFU_NEMO_DF2_FULL_CTX if smaller), a multiple of 16. Below the context it is a ring.
    std::uint32_t full_cap(std::uint32_t context) const noexcept {
        const std::uint32_t whole = align16(std::max(context, 1u));
        return full_ctx ? std::min(align16(full_ctx), whole) : whole;
    }

    // `get` returns the variable's value or null; strict: a malformed value throws std::invalid_argument.
    template <class Get>
    static DflashOptions parse(Get&& get) {
        DflashOptions o;
        const auto text = [&](const char* key) -> std::optional<std::string> {
            const char* v = get(key);
            if (!v || !*v) return std::nullopt;
            return std::string(v);
        };
        const auto fail = [](const char* key, const std::string& value, const char* want) {
            throw std::invalid_argument(std::string(key) + "=" + value + " (expects " + want + ")");
        };
        const auto integer = [&](const char* key, const std::string& value, long long low, long long high, const char* want) {
            long long n = 0;
            const auto r = std::from_chars(value.data(), value.data() + value.size(), n);
            if (r.ec != std::errc{} || r.ptr != value.data() + value.size() || n < low || n > high) fail(key, value, want);
            return n;
        };
        const auto flag = [&](const char* key, bool& out) {
            if (const auto v = text(key)) {
                if (*v == "1") out = true;
                else if (*v == "0") out = false;
                else fail(key, *v, "0 or 1");
            }
        };
        if (const auto v = text("MOFU_NEMO_DF2_QUANT")) {
            if (*v == "q4_0") o.quant = DraftQuant::Q4_0;
            else if (*v == "q8_0") o.quant = DraftQuant::Q8_0;
            else fail("MOFU_NEMO_DF2_QUANT", *v, "q4_0 or q8_0");
        }
        if (const auto v = text("MOFU_NEMO_DF2_HEAD")) {
            if (*v == "shared") o.head = DraftHead::Shared;
            else if (*v == "q4_0") o.head = DraftHead::Q4_0;
            else fail("MOFU_NEMO_DF2_HEAD", *v, "shared or q4_0");
        }
        if (const auto v = text("MOFU_NEMO_DF2_BLOCK")) o.block = int(integer("MOFU_NEMO_DF2_BLOCK", *v, kBlockMin, kBlockMax, "2..16"));
        if (const auto v = text("MOFU_NEMO_DF2_FULL_CTX"))
            o.full_ctx = std::uint32_t(integer("MOFU_NEMO_DF2_FULL_CTX", *v, 16, 1ll << 24, "16..16777216"));
        flag("MOFU_NEMO_DF2_SELECTOR", o.selector);
        flag("MOFU_NEMO_DF2_GRAPH", o.graph);
        flag("MOFU_NEMO_DF2_PACER", o.pacer);
        if (const auto v = text("MOFU_NEMO_DF2_CONF")) {
            char* end = nullptr;
            const double c = std::strtod(v->c_str(), &end);
            if (!end || *end != '\0' || !(c >= 0.0 && c <= 1.0)) fail("MOFU_NEMO_DF2_CONF", *v, "0 or a value in (0, 1]");
            o.conf = float(c);
        }
        return o;
    }
    static DflashOptions from_env() {
        return parse([](const char* key) -> const char* { return std::getenv(key); });
    }
};

// ---- Device layout and VRAM cost (shared by src/planner.cpp and engine.hip) ------------------------------------------
inline constexpr rdna4::kernels::QType qtype(DraftQuant q) noexcept {
    return q == DraftQuant::Q4_0 ? rdna4::kernels::QType::Q4_0 : rdna4::kernels::QType::Q8_0;
}
inline constexpr std::size_t matrix_bytes(DraftQuant q, std::size_t rows, std::size_t k) noexcept {
    return rows * rdna4::kernels::row_bytes(qtype(q), std::int64_t(k));
}

// Byte offsets into one device arena. Every region starts on kAlign.
struct DflashLayout {
    struct Layer {
        std::size_t qkv, o, gate_up, down, attn_mix, mlp_mix;             // matrices (quant)
        std::size_t in_norm, post_norm, q_norm, k_norm, attn_base, mlp_base; // F32
    };
    std::array<Layer, kLayers> layers{};
    std::size_t fc = 0, selector = 0, hidden_norm = 0, norm = 0, freqs = 0, mask_row = 0, head = 0;
    std::size_t swa_k = 0, swa_v = 0, full_k = 0, full_v = 0, attn_scratch = 0;
    std::size_t x = 0, n = 0, dyn = 0, y = 0, q16 = 0, act = 0, mid = 0, logits = 0, choice = 0, gate = 0, step = 0;
    std::size_t flush_act = 0, flush_c = 0, flush_cq = 0, flush_kv = 0, taps = 0;
    std::size_t weight_bytes = 0; // fc .. head: what the loader uploads
    std::size_t total = 0;
    int block = 0, attn_parts_swa = 0, attn_parts_full = 0, groups_per_kv = 0;
    std::uint32_t full_cap = 0, max_batch = 0;
    std::size_t vocab = 0;
};

inline constexpr std::size_t kActBlockBytes = 48; // g4::block_q8_1 (32 activations)

inline DflashLayout dflash_layout(DraftQuant quant, DraftHead head, int block, std::uint32_t full_cap, std::uint32_t max_batch,
                                  std::size_t vocab) {
    if (block < kBlockMin || block > kBlockMax) throw std::invalid_argument("NemoChonk DFlash-2 block must be 2..16");
    if (!full_cap || full_cap % 16) throw std::invalid_argument("NemoChonk DFlash-2 full-attention cells must be a multiple of 16");
    if (!max_batch || !vocab) throw std::invalid_argument("NemoChonk DFlash-2 layout needs a batch and a vocabulary");
    DflashLayout L;
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) {
        const std::size_t here = at;
        at += align_up(bytes);
        return here;
    };
    const std::size_t E = kHidden, B = std::size_t(block), f32 = sizeof(float);
    L.fc = take(matrix_bytes(quant, E, kTapWidth));
    for (auto& y : L.layers) {
        y.qkv = take(matrix_bytes(quant, kQkvRows, E));
        y.o = take(matrix_bytes(quant, E, kQRows));
        y.gate_up = take(matrix_bytes(quant, 2 * std::size_t(kFF), E));
        y.down = take(matrix_bytes(quant, E, kFF));
        y.attn_mix = take(matrix_bytes(quant, kMix, E));
        y.mlp_mix = take(matrix_bytes(quant, kMix, E));
    }
    L.selector = take(matrix_bytes(DraftQuant::Q8_0, kSelRank, E));
    for (auto& y : L.layers) {
        y.in_norm = take(E * f32);
        y.post_norm = take(E * f32);
        y.q_norm = take(kHeadDim * f32);
        y.k_norm = take(kHeadDim * f32);
        y.attn_base = take(2 * kConvTaps * E * f32);
        y.mlp_base = take(2 * kConvTaps * E * f32);
    }
    L.hidden_norm = take(E * f32);
    L.norm = take(E * f32);
    L.freqs = take(kHeadDim / 2 * sizeof(double)); // NEOX inverse frequencies, double: angles stay exact at long positions
    L.mask_row = take(E * f32);
    if (head == DraftHead::Q4_0) L.head = take(matrix_bytes(DraftQuant::Q4_0, vocab, E));
    L.weight_bytes = at;
    // KV: k [layer][kv][cells][128], v [layer][kv][cells / 8][128][8], FP16. Layers 0..3: 4096 + 16 cells; layer 4: cap + 16.
    const std::size_t swa = std::size_t(kFullLayer) * kKvHeads * kSwaStride * kHeadDim * 2;
    const std::size_t full = std::size_t(kKvHeads) * (full_cap + kOwnCells) * kHeadDim * 2;
    L.swa_k = take(swa);
    L.swa_v = take(swa);
    L.full_k = take(full);
    L.full_v = take(full);
    L.groups_per_kv = attn_groups_per_kv(block);
    L.attn_parts_swa = attn_parts(kSwaCells);
    L.attn_parts_full = attn_parts(full_cap);
    L.attn_scratch = take(std::size_t(kKvHeads) * L.groups_per_kv * std::max(L.attn_parts_swa, L.attn_parts_full) * kAttnPart * f32);
    // Block scratch.
    L.x = take(B * E * f32);
    L.n = take(B * E * f32);
    L.dyn = take(B * kMix * f32);
    L.y = take(B * 2 * kFF * f32);
    L.q16 = take(B * kQRows * 2);
    L.act = take(B * (E / 32) * kActBlockBytes);
    L.mid = take(B * (kFF / 32) * kActBlockBytes);
    L.logits = take((B - 1) * vocab * f32);
    L.choice = take((B - 1) * choice_stride(vocab) * f32);
    L.gate = take((B - 1) * kSelRank * f32);
    L.step = take(16);
    // Context flush scratch: up to kFlushRows rows a pass.
    L.flush_act = take(std::size_t(kFlushRows) * (kTapWidth / 32) * kActBlockBytes);
    L.flush_c = take(std::size_t(kFlushRows) * E * f32);
    L.flush_cq = take(std::size_t(kFlushRows) * (E / 32) * kActBlockBytes);
    L.flush_kv = take(std::size_t(kFlushRows) * kKvRows * f32);
    // Tap staging: FP16 [max_batch][5][3072], written by the target's reads.
    L.taps = take(std::size_t(max_batch) * kTapWidth * 2);
    L.total = at;
    L.block = block;
    L.full_cap = full_cap;
    L.max_batch = max_batch;
    L.vocab = vocab;
    return L;
}

// Device bytes of the drafter: weights, caches and scratch. The backend allocates exactly this (one arena).
inline std::size_t dflash_vram_bytes(DraftQuant quant, DraftHead head, int block, std::uint32_t full_cap, std::uint32_t max_batch,
                                     std::size_t vocab = kVocab) {
    return dflash_layout(quant, head, block, full_cap, max_batch, vocab).total;
}

// ---- Width of a DFlash-2 verification -----------------------------------------------------------------------------
// Online cost table of verify_ms[M] (M = 1..8 rows) and draft_ms, seeded from the Stage A1 cost ratios, plus a calibration of
// the selector probabilities against verified outcomes (ten bins), as the Muse DraftWindow does.
class NemoDraftWindow {
public:
    static constexpr int kMaxRows = 8;
    static constexpr double kSeedPlainMs = 15.4; // measured plain step, RX 9070 XT
    static constexpr double kSeedRatio[kMaxRows] = {1.0, 1.32, 1.65, 1.98, 2.30, 2.62, 2.94, 3.25};
    static constexpr double kSeedDraftMs = 2.8;
    static constexpr double kCostAlpha = 0.125; // EMA of a cost sample

    NemoDraftWindow() { seed(); }
    void seed() {
        for (int m = 1; m <= kMaxRows; ++m) verify_ms_[m] = kSeedPlainMs * kSeedRatio[m - 1];
        draft_ms_ = kSeedDraftMs;
    }
    // A new sequence: the calibration goes, the cost table (a property of this PC and context) stays.
    void reset() { stats_ = {}; }

    double verify_ms(int rows) const { return verify_ms_[std::clamp(rows, 1, kMaxRows)]; }
    double draft_ms() const { return draft_ms_; }
    void observe_verify(int rows, double ms) {
        if (rows < 1 || rows > kMaxRows || !(ms > 0) || !std::isfinite(ms)) return;
        verify_ms_[rows] += kCostAlpha * (ms - verify_ms_[rows]);
    }
    void observe_draft(double ms) {
        if (!(ms > 0) || !std::isfinite(ms)) return;
        draft_ms_ += kCostAlpha * (ms - draft_ms_);
    }
    // Calibrated chance that draft i is accepted given that the previous ones were.
    float calibrated(float p) const {
        const auto& s = stats_[bin(p)];
        return (s.hits + 16.0f * p) / (s.trials + 16.0f);
    }
    // Expected tokens of a round that verifies the first k drafts: 1 + sum_i prod_{j <= i} p_j.
    double expected(std::span<const float> probs, unsigned k) const {
        double expected = 1, survival = 1;
        for (unsigned i = 0; i < k && i < probs.size(); ++i) {
            const float p = probs[i];
            if (!(p > 0 && p <= 1)) break;
            survival *= calibrated(p);
            expected += survival;
        }
        return expected;
    }
    // k in 0..max_drafts with the most expected tokens per ms of (draft + verify of k + 1 rows). 0 when even the best k is
    // slower than a plain step (1 / verify_ms[1]), unless forced (then at least 1 if max_drafts allows).
    unsigned choose(std::span<const float> probs, unsigned max_drafts, bool force = false) const {
        max_drafts = std::min<unsigned>({max_drafts, unsigned(probs.size()), unsigned(kMaxRows - 1)});
        double expected = 1, survival = 1, best = -1;
        unsigned rows = 0;
        for (unsigned k = 1; k <= max_drafts; ++k) {
            const float p = probs[k - 1];
            if (!(p > 0 && p <= 1)) break;
            survival *= calibrated(p);
            expected += survival;
            const double rate = expected / (draft_ms_ + verify_ms_[k + 1]);
            if (rate > best) best = rate, rows = k;
        }
        if (force) return rows;
        return best > 1.0 / verify_ms_[1] ? rows : 0;
    }
    // Drafts after the first rejection have no observed outcome.
    void observe(std::span<const float> verified, unsigned accepted) {
        for (unsigned i = 0; i < verified.size() && i <= accepted; ++i) {
            const float p = verified[i];
            if (!(p >= 0 && p <= 1)) continue;
            auto& s = stats_[bin(p)];
            s.hits = s.hits * 0.97f + float(i < accepted);
            s.trials = s.trials * 0.97f + 1.0f;
        }
    }
    // Fixed threshold: the longest prefix whose running product stays >= conf.
    static unsigned by_confidence(std::span<const float> probs, unsigned max_drafts, float conf) {
        double run = 1;
        unsigned k = 0;
        for (; k < max_drafts && k < probs.size(); ++k) {
            const float p = probs[k];
            if (!(p > 0 && p <= 1)) break;
            run *= p;
            if (run < conf) break;
        }
        return k;
    }

private:
    struct Bin { float hits = 0, trials = 0; };
    static unsigned bin(float p) { return std::min(9u, unsigned(std::max(0.0f, p) * 10)); }
    std::array<Bin, 10> stats_{};
    std::array<double, kMaxRows + 1> verify_ms_{};
    double draft_ms_ = kSeedDraftMs;
};

// ---- Which kind of round to run --------------------------------------------------------------------------------------
// Two arms (plain, DF2) or three (plain, native MTP, DF2), judged by measured committed tokens per ms of whole rounds, so
// it never stays below plain for long. Each arm's rate is a decayed EMA. The best arm runs; every `pause` rounds the
// others get a short trial with fresh statistics. A trial that loses doubles the pause (16 -> 32 -> 64), one that wins
// takes over and resets it.
class NemoDraftPacer {
public:
    enum Arm : std::uint8_t { Plain = 0, Mtp = 1, Df2 = 2, kArms = 3 };
    static constexpr double kDecay = 0.9;    // about the last ten rounds of an arm
    static constexpr unsigned kWarm = 4;     // rounds of an arm before its rate counts
    static constexpr unsigned kTrial = 4;    // rounds of a trial
    static constexpr unsigned kPause = 16, kLongPause = 64;
    static constexpr double kMargin = 1.02;  // a trial must win by 2 %

    NemoDraftPacer() = default;
    NemoDraftPacer(bool mtp, bool df2, bool enabled = true) { configure(mtp, df2, enabled); }
    void configure(bool mtp, bool df2, bool enabled = true) {
        available_ = {true, mtp, df2};
        enabled_ = enabled;
        restart();
    }
    bool available(Arm a) const { return available_[a]; }
    unsigned arms() const { return unsigned(available_[0]) + available_[1] + available_[2]; }

    // The arm of the next round.
    Arm choose() const {
        if (!enabled_) return available_[Df2] ? Df2 : available_[Mtp] ? Mtp : Plain;
        if (trial_ != kArms) return Arm(trial_);
        for (const Arm a : {Df2, Mtp, Plain}) // warm-up: every arm gets its first rounds, drafting first
            if (available_[a] && stats_[a].rounds < kWarm) return a;
        return current_;
    }
    // A finished round of `arm`: committed tokens and its wall time (draft + verify + commit).
    void record(Arm arm, unsigned produced, double ms) {
        if (!enabled_ || !available_[arm] || !(ms > 0) || !std::isfinite(ms)) return;
        const bool was_warm = warm();
        auto& s = stats_[arm];
        s.tokens = s.tokens * kDecay + produced;
        s.ms = s.ms * kDecay + ms;
        ++s.rounds;
        if (trial_ != kArms) {
            if (arm == trial_ && --trial_left_ == 0) finish_trial();
            return;
        }
        if (!was_warm) {
            if (warm()) {
                current_ = best();
                until_trial_ = pause_;
            }
            return;
        }
        // The current arm's own rate fell below a measured rival: switch without waiting (a rival is as fresh as its last
        // trial).
        const Arm b = best();
        if (b != current_ && rate(b) > rate(current_) * kMargin) current_ = b;
        else if (arm == current_ && until_trial_ && --until_trial_ == 0) start_trial();
    }
    // A new sequence (reset / rewind): forget the rates of this text and explore again soon.
    void restart() {
        stats_ = {};
        current_ = available_[Df2] ? Df2 : available_[Mtp] ? Mtp : Plain;
        trial_ = kArms;
        trial_left_ = 0;
        pause_ = kPause;
        until_trial_ = kPause;
        next_trial_ = 0;
    }
    double rate(Arm a) const { return stats_[a].ms > 0 ? stats_[a].tokens / stats_[a].ms : 0.0; }
    Arm current() const { return current_; }
    unsigned pause() const { return pause_; }
    bool in_trial() const { return trial_ != kArms; }
    unsigned rounds(Arm a) const { return stats_[a].rounds; }

private:
    struct Stat { double tokens = 0, ms = 0; unsigned rounds = 0; };
    bool warm() const {
        for (int a = 0; a < kArms; ++a)
            if (available_[a] && stats_[a].rounds < kWarm) return false;
        return true;
    }
    Arm best() const {
        Arm b = current_;
        for (const Arm a : {Plain, Mtp, Df2})
            if (available_[a] && (rate(a) > rate(b) || !available_[b])) b = a;
        return b;
    }
    void start_trial() {
        // The next rival in turn.
        for (int i = 0; i < kArms; ++i) {
            const Arm a = Arm((next_trial_ + i) % kArms);
            if (available_[a] && a != current_) {
                next_trial_ = (a + 1) % kArms;
                trial_ = a;
                trial_left_ = kTrial;
                stats_[a] = {};
                return;
            }
        }
        until_trial_ = pause_;
    }
    void finish_trial() {
        const Arm a = Arm(trial_);
        trial_ = kArms;
        if (rate(a) > rate(current_) * kMargin) {
            current_ = a;
            pause_ = kPause;
        } else {
            pause_ = std::min(2 * pause_, kLongPause);
        }
        stats_[a].rounds = std::max(stats_[a].rounds, kWarm);
        until_trial_ = pause_;
    }

    std::array<bool, kArms> available_{true, false, false};
    std::array<Stat, kArms> stats_{};
    bool enabled_ = true;
    Arm current_ = Plain;
    std::uint8_t trial_ = kArms;
    unsigned trial_left_ = 0, pause_ = kPause, until_trial_ = kPause, next_trial_ = 0;
};

// ---- CPU references of the kernels ----------------------------------------------------------------------------------
// out[b][i] = sum_{t < 4, t <= b} (base[side][t][i] + dyn[b][side][t][i / 16]) * v[b - t][i]; v/out [rows][E], dyn [rows][1536],
// base [2][4][E]. The GPU kernels add the taps in this order with fmaf.
inline void conv4_ref(const float* v, const float* dyn, const float* base, int side, int rows, int E, float* out) {
    const int groups = E / kConvGroup;
    for (int b = 0; b < rows; ++b)
        for (int i = 0; i < E; ++i) {
            float sum = 0;
            for (int t = 0; t < kConvTaps && t <= b; ++t)
                sum = std::fmaf(base[(side * kConvTaps + t) * E + i] + dyn[(std::size_t(b) * 2 * kConvTaps + side * kConvTaps + t) * groups + i / kConvGroup],
                                v[std::size_t(b - t) * E + i], sum);
            out[std::size_t(b) * E + i] = sum;
        }
}

// Orders logits by value, ties by the smaller token, as the GPU's 64-bit keys do.
inline std::uint64_t rank_key(float v, std::uint32_t index) noexcept {
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    const std::uint32_t up = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return std::uint64_t(up) << 32 | (0xffffffffu - index);
}
// The 32 largest logits of a row, best first.
inline void selector_top32_ref(const float* logits, int n, std::int32_t* tokens, float* values) {
    std::vector<std::uint64_t> keys(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) keys[std::size_t(i)] = rank_key(logits[i], std::uint32_t(i));
    const int k = std::min(n, kSelTop);
    std::partial_sort(keys.begin(), keys.begin() + k, keys.end(), std::greater<>());
    for (int j = 0; j < k; ++j) {
        tokens[j] = std::int32_t(0xffffffffu - std::uint32_t(keys[std::size_t(j)]));
        values[j] = logits[tokens[j]];
    }
}

// A weight that is NaN or infinite would turn into garbage integers: the loaders refuse it. Bit test, so it holds under
// -ffast-math too.
inline bool finite_bits(float v) noexcept {
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    return (b & 0x7f800000u) != 0x7f800000u;
}
inline void require_finite_block(const float* s, int n) {
    for (int j = 0; j < n; ++j)
        if (!finite_bits(s[j])) throw std::runtime_error("NemoChonk DFlash-2 weights: a value is NaN or infinite");
}

// Q4_0 block of 32 (rdna4/kernels/quant.hpp BlockQ4_0, read by slices.hpp Q4_0): d = fp16(max / -8) where max is the value
// of largest magnitude, q = clamp(floor(x / d + 8.5), 0, 15); byte j holds q[j] (low nibble) and q[j + 16] (high nibble).
inline void quantize_row_q4_0(const float* x, std::int64_t k, void* out) {
    auto* blocks = static_cast<rdna4::kernels::BlockQ4_0*>(out);
    for (std::int64_t b = 0; b < k / 32; ++b) {
        const float* s = x + b * 32;
        require_finite_block(s, 32);
        float amax = 0, max = 0;
        for (int j = 0; j < 32; ++j)
            if (std::fabs(s[j]) > amax) amax = std::fabs(s[j]), max = s[j];
        const std::uint16_t dh = rdna4::kernels::fp32_to_fp16(max / -8.0f);
        const float d = rdna4::kernels::fp16_to_fp32(dh);
        const float id = d != 0 ? 1.0f / d : 0.0f;
        auto& blk = blocks[b];
        blk.d = dh;
        for (int j = 0; j < 16; ++j) {
            const int lo = std::clamp(int(std::floor(s[j] * id + 8.5f)), 0, 15);
            const int hi = std::clamp(int(std::floor(s[j + 16] * id + 8.5f)), 0, 15);
            blk.qs[j] = std::uint8_t(lo | hi << 4);
        }
    }
}
// Q8_0 block of 32 (BlockQ8_0): d = fp16(amax / 127), q = clamp(round(x / d), -127, 127).
inline void quantize_row_q8_0(const float* x, std::int64_t k, void* out) {
    auto* blocks = static_cast<rdna4::kernels::BlockQ8_0*>(out);
    for (std::int64_t b = 0; b < k / 32; ++b) {
        const float* s = x + b * 32;
        require_finite_block(s, 32);
        float amax = 0;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(s[j]));
        const std::uint16_t dh = rdna4::kernels::fp32_to_fp16(amax / 127.0f);
        const float d = rdna4::kernels::fp16_to_fp32(dh);
        auto& blk = blocks[b];
        blk.d = dh;
        for (int j = 0; j < 32; ++j)
            blk.qs[j] = std::int8_t(d > 0 ? std::clamp(int(std::nearbyint(s[j] / d)), -127, 127) : 0);
    }
}
// A selector codebook row: 256 int8 and one FP16 scale for each 32, the rule of Q8_0. q [256], d [8].
inline void quantize_codebook_row_q8(const float* x, std::int8_t* q, std::uint16_t* d) {
    require_finite_block(x, kSelRank);
    for (int b = 0; b < kSelRank / 32; ++b) {
        rdna4::kernels::BlockQ8_0 blk;
        quantize_row_q8_0(x + b * 32, 32, &blk);
        d[b] = blk.d;
        std::memcpy(q + b * 32, blk.qs, 32);
    }
}
// Same from BF16 source rows (the loader's path; one temporary row).
inline void quantize_bf16_rows(rdna4::kernels::QType type, const std::uint16_t* src, std::size_t rows, std::size_t k, std::uint8_t* out) {
    std::vector<float> row(k);
    const std::size_t rb = rdna4::kernels::row_bytes(type, std::int64_t(k));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t i = 0; i < k; ++i) row[i] = bf16_to_f32(src[r * k + i]);
        if (type == rdna4::kernels::QType::Q4_0) quantize_row_q4_0(row.data(), std::int64_t(k), out + r * rb);
        else quantize_row_q8_0(row.data(), std::int64_t(k), out + r * rb);
    }
}

} // namespace df2
} // namespace nc
