#include "tokenizer_detail.hpp"
#include "gguf_reader.hpp"
#include <rdna4/fitq_format.hpp>
#include <rdna4/json_grammar.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <mutex>
#include <unordered_set>

namespace rdna4 {
using namespace tokenizer_detail;
struct Tokenizer::Data {
    Vocabulary vocab;
    std::string architecture, chat;
    Id bos = -1, eos = -1;
    bool add_bos = false, add_eos = false, add_prefix = false;
    std::vector<Id> eog;
    std::array<std::vector<Id>, 256> specials;
    mutable std::once_flag json_index_once;
    mutable std::unique_ptr<const JsonTokenIndex> json_index;
};

const JsonTokenIndex& Tokenizer::json_token_index() const {
    std::call_once(data_->json_index_once, [&] { data_->json_index = std::make_unique<JsonTokenIndex>(*this); });
    return *data_->json_index;
}

namespace {
constexpr std::string_view replacement = "\xef\xbf\xbd";
constexpr std::string_view end_markers[] = {
    "</s>", "<eos>", "<end_of_turn>", "<turn|>", "<|im_end|>", "<|eot_id|>", "<|eom_id|>",
    "<|eot|>", "<|eom|>", "<|endoftext|>", "<|end_of_text|>",
    "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>"
};
constexpr std::string_view chat_markers[] = {
    "<start_of_turn>", "<|turn>", "<|im_start|>", "<|begin_of_text|>",
    "<|start_header_id|>", "<|end_header_id|>", "[INST]", "[/INST]",
    "<\xef\xbd\x9c" "User\xef\xbd\x9c>", "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>"
};

int byte_piece(std::string_view piece) {
    if (piece.size() != 6 || !piece.starts_with("<0x") || piece.back() != '>') return -1;
    auto hex = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    const int hi = hex(piece[3]), lo = hex(piece[4]);
    return hi < 0 || lo < 0 ? -1 : hi * 16 + lo;
}
} // namespace

Tokenizer::Tokenizer(std::shared_ptr<const Data> data) : data_(std::move(data)) {}

Tokenizer Tokenizer::load(const std::filesystem::path& path) {
    using namespace gguf_detail;
    if (fitq::is_fitq(path)) return load_fitq(path);
    Reader r(path);
    check(r.get<U>() == 0x46554747 && r.get<U>() == 3, "tokenizer requires GGUF v3");
    (void)r.get<Bytes>(); // Tensor count. The tokenizer never visits tensor descriptors or payloads.
    const auto count = r.get<Bytes>();
    check(count <= 100000, "too many GGUF metadata entries");
    auto data = std::make_shared<Data>();
    auto& v = data->vocab;
    std::string model;
    std::optional<bool> add_bos, add_prefix;
    std::unordered_set<std::string> read_keys;
    for (Bytes i = 0; i < count; ++i) {
        const auto key = r.str();
        const auto type = r.get<U>();
        if (key == "split.no") {
            check((type == 2 && r.get<std::uint16_t>() == 0) ||
                  (type == 4 && r.get<U>() == 0), "tokenizer requires the first GGUF shard");
            continue;
        }
        const auto string = [&] {
            check(type == 8, "expected GGUF string: " + key);
            return r.str(4 * MiB);
        };
        const auto array = [&](U element) {
            check(type == 9 && r.get<U>() == element, "unexpected GGUF array type: " + key);
            const auto n = r.get<Bytes>();
            check(n <= 4000000 && n <= (r.size - r.pos) / (element == 8 ? 8 : 4),
                  "invalid GGUF array length: " + key);
            return static_cast<std::size_t>(n);
        };
        const auto flag = [&] {
            check(type == 7, "expected GGUF boolean: " + key);
            const auto b = r.get<std::uint8_t>();
            check(b <= 1, "invalid GGUF boolean: " + key);
            return b != 0;
        };
        const auto id = [&] {
            check(type == 4 || type == 5, "expected GGUF token ID: " + key);
            const auto value = r.get<U>();
            check(value <= INT32_MAX || value == UINT32_MAX, "invalid GGUF token ID: " + key);
            return value == UINT32_MAX ? Id{-1} : static_cast<Id>(value);
        };
        if (key.starts_with("tokenizer.") || key == "general.architecture")
            check(read_keys.insert(key).second, "duplicate GGUF metadata: " + key);
        if (key == "general.architecture") data->architecture = string();
        else if (key == "tokenizer.chat_template") data->chat = string();
        else if (key == "tokenizer.ggml.model") model = string();
        else if (key == "tokenizer.ggml.pre") v.pre = string();
        else if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") {
            auto& pieces = key.ends_with(".tokens") ? v.tokens : v.merges;
            const auto n = array(8);
            pieces.reserve(n);
            for (std::size_t j = 0; j < n; ++j) pieces.push_back(r.str(MiB));
        } else if (key == "tokenizer.ggml.scores") {
            check(type == 9, "expected GGUF scores array");
            const auto element = r.get<U>();
            const auto n = r.get<Bytes>();
            check((element == 5 || element == 6) && n <= 4000000 && n <= (r.size - r.pos) / 4,
                  "invalid GGUF scores array");
            v.scores.resize(static_cast<std::size_t>(n));
            for (auto& score : v.scores)
                score = element == 6 ? r.get<float>() : static_cast<float>(r.get<Id>());
        } else if (key == "tokenizer.ggml.token_type") {
            v.types.resize(array(5));
            for (auto& attr : v.types) attr = r.get<Id>();
        } else if (key == "tokenizer.ggml.bos_token_id") data->bos = id();
        else if (key == "tokenizer.ggml.eos_token_id") data->eos = id();
        else if (key == "tokenizer.ggml.unknown_token_id") v.unknown = id();
        else if (key == "tokenizer.ggml.eot_token_id" || key == "tokenizer.ggml.eom_token_id")
            data->eog.push_back(id());
        else if (key == "tokenizer.ggml.add_bos_token") add_bos = flag();
        else if (key == "tokenizer.ggml.add_eos_token") data->add_eos = flag();
        else if (key == "tokenizer.ggml.add_space_prefix") add_prefix = flag();
        else r.discard(type);
    }
    if (model == "gpt2") v.algorithm = Algorithm::ByteBpe;
    else if (model == "llama") v.algorithm = Algorithm::SpmBpe;
    else if (model == "gemma" || model == "gemma4")
        v.algorithm = v.merges.empty() ? Algorithm::Unigram : Algorithm::MetaspaceBpe;
    else throw std::runtime_error("unsupported GGUF tokenizer: " + model);
    check(v.types.empty() || v.types.size() == v.tokens.size(), "token types do not match vocabulary");
    check(v.scores.empty() || v.scores.size() == v.tokens.size(), "token scores do not match vocabulary");
    data->add_bos = add_bos.value_or(model == "llama" || model == "gemma" ||
                                    v.pre == "llama-bpe" || v.pre == "llama3" || v.pre == "llama-v3" ||
                                    v.pre == "tekken" || v.pre == "tekken-num3");
    data->add_prefix = add_prefix.value_or(model == "llama" || model == "gemma");
    if (v.algorithm == Algorithm::ByteBpe || v.algorithm == Algorithm::MetaspaceBpe)
        check(read_keys.contains("tokenizer.ggml.merges"), "missing GGUF BPE merges");
    return finish(std::move(data));
}

// A FITQ checkpoint brings the tokenizer of its source model: tokenizer.json, generation_config.json and
// chat_template.jinja beside it, each checked against the hash in the header.
Tokenizer Tokenizer::load_fitq(const std::filesystem::path& path) {
    using gguf_detail::check;
    const auto file = fitq::File::open(path);
    const auto* type = json::string_member(json::member(&file.meta(), "model"), "model_type");
    check(type && *type == "muse_glimmer", "no tokenizer support for this FITQ model");
    const auto parsed = [&](const std::string& name) {
        const auto text = file.sidecar(name);
        check(!text.empty(), "the FITQ checkpoint does not list " + name);
        try {
            return json::parse(text);
        } catch (const std::invalid_argument& e) {
            throw std::runtime_error(name + ": " + e.what());
        }
    };
    const auto id = [](const json::Value* value, const char* what) {
        const auto* n = value ? value->get_if<json::Number>() : nullptr;
        Id out = -1;
        if (n) {
            const auto* end = n->spelling.data() + n->spelling.size();
            const auto [p, ec] = std::from_chars(n->spelling.data(), end, out);
            if (ec != std::errc{} || p != end) out = -1;
        }
        check(out >= 0 && out < 4000000, std::string("invalid token ID: ") + what);
        return out;
    };
    const auto is = [](const json::Value* value, std::string_view text) {
        const auto* s = value ? value->get_if<std::string>() : nullptr;
        return s && *s == text;
    };
    const auto root = parsed("tokenizer.json");
    const auto* model = json::member(&root, "model");
    const auto* vocab = json::member(model, "vocab") ? json::member(model, "vocab")->get_if<json::Object>() : nullptr;
    const auto* merges = json::member(model, "merges") ? json::member(model, "merges")->get_if<json::Array>() : nullptr;
    const auto* added = json::member(&root, "added_tokens") ? json::member(&root, "added_tokens")->get_if<json::Array>() : nullptr;
    check(is(json::member(model, "type"), "BPE") && vocab && merges && added, "tokenizer.json is not a BPE tokenizer");
    const auto* normalizer = json::member(&root, "normalizer");
    check(!normalizer || normalizer->get_if<std::nullptr_t>(), "tokenizer.json has an unsupported normalizer");
    // The word pattern the runtime implements as inkling2, then the GPT-2 byte alphabet.
    constexpr std::string_view pattern =
        R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|)re"
        R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|)re"
        R"re(\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
    const auto* pre = json::member(&root, "pre_tokenizer");
    const auto* steps = json::member(pre, "pretokenizers") ? json::member(pre, "pretokenizers")->get_if<json::Array>() : nullptr;
    check(steps && steps->size() == 2 && is(json::member(&(*steps)[0], "type"), "Split") &&
          is(json::member(json::member(&(*steps)[0], "pattern"), "Regex"), pattern) &&
          is(json::member(&(*steps)[1], "type"), "ByteLevel"), "tokenizer.json splits words in an unsupported way");
    const auto* ignore_merges = json::member(model, "ignore_merges") ? json::member(model, "ignore_merges")->get_if<bool>() : nullptr;
    check(ignore_merges && *ignore_merges, "tokenizer.json does not set ignore_merges");

    auto data = std::make_shared<Data>();
    auto& v = data->vocab;
    v.algorithm = Algorithm::ByteBpe;
    v.pre = "inkling2";
    data->architecture = "muse-glimmer"; // As in the GGUF. The chat code picks the template by it.
    data->chat = file.sidecar("chat_template.jinja");
    const auto place = [&](Id at, const std::string& piece, Id attr) {
        if (std::size_t(at) >= v.tokens.size()) v.tokens.resize(std::size_t(at) + 1), v.types.resize(std::size_t(at) + 1, Unused);
        check(v.types[at] == Unused || v.tokens[at] == piece, "tokenizer.json gives a token ID twice");
        v.tokens[at] = piece;
        v.types[at] = attr;
    };
    v.tokens.reserve(vocab->size() + added->size());
    for (const auto& entry : *vocab) place(id(&entry.second, "vocab"), entry.first, Normal);
    for (const auto& entry : *added) {
        const auto* content = json::string_member(&entry, "content");
        const auto* special = json::member(&entry, "special") ? json::member(&entry, "special")->get_if<bool>() : nullptr;
        check(content && special, "tokenizer.json has a malformed added token");
        place(id(json::member(&entry, "id"), "added_tokens"), *content, *special ? Control : UserDefined);
    }
    check(std::ranges::find(v.types, Id{Unused}) == v.types.end(), "tokenizer.json leaves token IDs unused");
    v.merges.reserve(merges->size());
    for (const auto& merge : *merges) {
        const auto* pair = merge.get_if<json::Array>();
        const auto* text = merge.get_if<std::string>();
        if (text) { v.merges.push_back(*text); continue; }
        const auto* left = pair && pair->size() == 2 ? (*pair)[0].get_if<std::string>() : nullptr;
        const auto* right = left ? (*pair)[1].get_if<std::string>() : nullptr;
        check(right, "tokenizer.json has a malformed merge");
        v.merges.push_back(*left + ' ' + *right);
    }
    // One end token, or the end of text followed by the end of turn.
    const auto config = parsed("generation_config.json");
    data->bos = id(json::member(&config, "bos_token_id"), "bos_token_id");
    const auto* eos = json::member(&config, "eos_token_id");
    if (const auto* list = eos ? eos->get_if<json::Array>() : nullptr) {
        check(!list->empty(), "generation_config.json has no eos_token_id");
        for (const auto& entry : *list) data->eog.push_back(id(&entry, "eos_token_id"));
        data->eos = data->eog.front();
    } else data->eos = id(eos, "eos_token_id");
    // The post-processor puts the BOS token first.
    const auto* single = json::member(json::member(&root, "post_processor"), "single");
    const auto* order = single ? single->get_if<json::Array>() : nullptr;
    const auto* first = order && !order->empty() ? json::string_member(json::member(&order->front(), "SpecialToken"), "id") : nullptr;
    data->add_bos = first && std::size_t(data->bos) < v.tokens.size() && *first == v.tokens[data->bos];
    return finish(std::move(data));
}

Tokenizer Tokenizer::finish(std::shared_ptr<Data> data) {
    using gguf_detail::check;
    auto& v = data->vocab;
    check(!v.tokens.empty(), "empty tokenizer vocabulary");
    v.ids.reserve(v.tokens.size());
    v.bytes.fill(-1);
    float min_score = std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < v.tokens.size(); ++i) {
        const auto& piece = v.tokens[i];
        const auto id = static_cast<Id>(i);
        if (piece.empty()) continue;
        auto [entry, inserted] = v.ids.try_emplace(piece, id);
        if (!inserted && v.ordinary(id) && !v.ordinary(entry->second)) entry->second = id;
        if (v.ordinary(id)) {
            v.max_piece = std::max(v.max_piece, piece.size());
            if (i < v.scores.size() && std::isfinite(v.scores[i])) min_score = std::min(min_score, v.scores[i]);
        }
        if (!v.types.empty() && v.types[i] == Unknown && v.unknown < 0) v.unknown = id;
        const auto byte = v.algorithm == Algorithm::ByteBpe ? -1 : byte_piece(piece);
        if (byte >= 0 && (v.types.empty() || v.types[i] == Byte)) v.bytes[byte] = id;
    }
    if (std::isfinite(min_score)) v.unknown_score = min_score - 10;
    if (v.algorithm == Algorithm::ByteBpe) {
        const auto& table = byte_encoding();
        for (std::size_t i = 0; i < table.size(); ++i) v.bytes[i] = v.find(table[i]);
    }
    if (v.algorithm == Algorithm::ByteBpe || v.algorithm == Algorithm::MetaspaceBpe) {
        v.ranks.reserve(v.merges.size());
        for (std::size_t i = 0; i < v.merges.size(); ++i) {
            const std::string_view merge = v.merges[i];
            const auto split = merge.find(' ');
            check(split != std::string_view::npos && split > 0 && split + 1 < merge.size(),
                  "invalid GGUF BPE merge");
            v.ranks.try_emplace(Pair{merge.substr(0, split), merge.substr(split + 1)}, i);
        }
    }
    const auto validate_id = [&](Id id) {
        check(id < 0 || static_cast<std::size_t>(id) < v.tokens.size(), "special ID outside GGUF vocabulary");
    };
    validate_id(data->bos);
    validate_id(data->eos);
    validate_id(v.unknown);
    data->eog.push_back(data->eos);
    // Inkling ends its replies with the EOS token alone. Its <|endoftext|> is only padding.
    if (v.pre != "inkling2")
        for (const auto marker : end_markers) data->eog.push_back(v.find(marker));
    for (const auto id : data->eog) validate_id(id);
    std::erase(data->eog, Id{-1});
    std::sort(data->eog.begin(), data->eog.end());
    data->eog.erase(std::unique(data->eog.begin(), data->eog.end()), data->eog.end());
    for (std::size_t i = 0; i < v.tokens.size(); ++i) {
        const auto& s = v.tokens[i];
        const auto id = static_cast<Id>(i);
        const auto attr = v.types.empty() ? Normal : v.types[i];
        if (!s.empty() && (attr == Control || attr == UserDefined || attr == Unknown ||
            id == data->bos || std::binary_search(data->eog.begin(), data->eog.end(), id) ||
            std::find(std::begin(chat_markers), std::end(chat_markers), s) != std::end(chat_markers)))
            data->specials[static_cast<unsigned char>(s.front())].push_back(id);
    }
    for (auto& bucket : data->specials)
        std::stable_sort(bucket.begin(), bucket.end(), [&](Id a, Id b) {
            return v.tokens[a].size() > v.tokens[b].size();
        });
    return Tokenizer(std::move(data));
}

std::vector<Id> Tokenizer::encode(std::string_view text, bool add_bos, bool parse_special) const {
    return encode_impl(text, add_bos, parse_special, data_->add_eos);
}

std::vector<Id> Tokenizer::encode_prompt(std::string_view text, bool parse_special) const {
    return encode_impl(text, true, parse_special, false);
}

std::vector<Id> Tokenizer::encode_impl(std::string_view text, bool add_bos, bool parse_special, bool add_eos) const {
    const auto& v = data_->vocab;
    std::vector<Id> out;
    if (add_bos && data_->add_bos && data_->bos >= 0) out.push_back(data_->bos);
    const auto encode_text = [&](std::string_view part, bool first) {
        if (part.empty()) return;
        if (v.algorithm == Algorithm::ByteBpe) encode_byte_bpe(v, part, out);
        else encode_spm(v, part, first && data_->add_prefix, out);
    };
    std::size_t start = 0;
    for (std::size_t i = 0; parse_special && i < text.size();) {
        const auto& bucket = data_->specials[static_cast<unsigned char>(text[i])];
        const auto match = std::find_if(bucket.begin(), bucket.end(), [&](Id id) {
            return text.substr(i).starts_with(v.tokens[id]);
        });
        if (match == bucket.end()) { ++i; continue; }
        encode_text(text.substr(start, i - start), start == 0);
        const auto id = *match;
        if (i || out.empty() || out.back() != id || id != data_->bos) out.push_back(id);
        i += v.tokens[id].size();
        start = i;
    }
    encode_text(text.substr(start), start == 0);
    if (add_eos && data_->eos >= 0 && (out.empty() || out.back() != data_->eos))
        out.push_back(data_->eos);
    return out;
}

std::size_t Tokenizer::vocab_size() const { return data_->vocab.tokens.size(); }
Id Tokenizer::bos_id() const { return data_->bos; }
Id Tokenizer::eos_id() const { return data_->eos; }
std::string_view Tokenizer::chat_template() const { return data_->chat; }
std::string_view Tokenizer::architecture() const { return data_->architecture; }
std::span<const Id> Tokenizer::eog_ids() const { return data_->eog; }
bool Tokenizer::is_control(Id id) const {
    const auto& v = data_->vocab;
    if (id < 0 || static_cast<std::size_t>(id) >= v.tokens.size()) return false;
    return id == data_->bos || id == data_->eos || (!v.types.empty() && v.types[id] == Control);
}

std::string Tokenizer::decode_token(Id id) const {
    const auto& v = data_->vocab;
    if (id < 0 || static_cast<std::size_t>(id) >= v.tokens.size()) throw std::out_of_range("invalid token ID");
    const auto& piece = v.tokens[id];
    const auto attr = v.types.empty() ? Normal : v.types[id];
    if (is_control(id) || attr == Unknown || attr == UserDefined ||
        std::binary_search(data_->eog.begin(), data_->eog.end(), id)) return piece;
    if (v.algorithm == Algorithm::ByteBpe) return decode_bytes(piece);
    const auto byte = byte_piece(piece);
    if (byte >= 0 && v.bytes[byte] == id) return std::string(1, static_cast<char>(byte));
    std::string result;
    std::size_t begin = 0, pos;
    while ((pos = piece.find(metaspace, begin)) != std::string::npos) {
        result.append(piece, begin, pos - begin);
        result += ' ';
        begin = pos + metaspace.size();
    }
    return result.append(piece, begin);
}

std::string Tokenizer::decode(std::span<const Id> ids) const {
    std::string out;
    bool first = true;
    for (auto id : ids) {
        auto piece = decode_token(id);
        if (first && id != data_->bos) {
            if (data_->add_prefix && piece.starts_with(' ')) piece.erase(0, 1);
            first = false;
        }
        out += piece;
    }
    return out;
}

std::string Utf8StreamDecoder::push(std::string_view bytes) {
    pending_.append(bytes);
    std::string out;
    std::size_t i = 0;
    while (i < pending_.size()) {
        const auto rune = read_utf8(std::string_view(pending_).substr(i));
        if (rune.incomplete) break;
        if (rune.width) out.append(pending_, i, rune.width);
        else out += replacement;
        i += rune.width ? rune.width : 1;
    }
    pending_.erase(0, i);
    return out;
}
std::string Utf8StreamDecoder::flush() {
    if (pending_.empty()) return {};
    pending_.clear();
    return std::string(replacement);
}
} // namespace rdna4

namespace rdna4::tokenizer_detail {
std::size_t PairHash::operator()(const Pair& p) const {
    const auto hash = std::hash<std::string_view>{};
    const auto left = hash(p.left);
    return left ^ (hash(p.right) + 0x9e3779b9u + (left << 6) + (left >> 2));
}
Id Vocabulary::find(std::string_view piece) const {
    const auto p = ids.find(piece);
    return p == ids.end() ? -1 : p->second;
}
bool Vocabulary::ordinary(Id id) const {
    return id >= 0 && (types.empty() || types[id] == Normal || types[id] == 0);
}
void Vocabulary::fallback(std::string_view piece, std::vector<Id>& out) const {
    for (const unsigned char b : piece) {
        const auto id = bytes[b] >= 0 ? bytes[b] : unknown;
        if (id < 0) throw std::runtime_error("GGUF tokenizer lacks a required byte token");
        out.push_back(id);
    }
}

Rune read_utf8(std::string_view s) {
    if (s.empty()) return {};
    const auto lead = static_cast<unsigned char>(s.front());
    if (lead < 0x80) return {lead, 1};
    if (lead < 0xc2 || lead > 0xf4) return {};
    const std::size_t width = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    char32_t cp = lead & (0x7f >> width);
    for (std::size_t i = 1; i < width; ++i) {
        if (i == s.size()) return {0, 0, true};
        const auto b = static_cast<unsigned char>(s[i]);
        if ((b & 0xc0) != 0x80 || (i == 1 && ((lead == 0xe0 && b < 0xa0) ||
            (lead == 0xed && b >= 0xa0) || (lead == 0xf0 && b < 0x90) ||
            (lead == 0xf4 && b >= 0x90)))) return {};
        cp = (cp << 6) | (b & 0x3f);
    }
    return {cp, width};
}
std::string utf8(char32_t cp) {
    if (cp < 0x80) return std::string(1, static_cast<char>(cp));
    const int width = cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    std::string result(width, '\0');
    for (int i = width - 1; i > 0; --i) {
        result[i] = static_cast<char>(0x80 | (cp & 0x3f));
        cp >>= 6;
    }
    result.front() = static_cast<char>(((0xf00 >> width) & 0xff) | cp);
    return result;
}
} // namespace rdna4::tokenizer_detail
