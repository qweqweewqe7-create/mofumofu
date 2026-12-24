#pragma once
#include <rdna4/tokenizer.hpp>
#include <array>
#include <optional>
#include <unordered_map>

namespace rdna4::tokenizer_detail {
using Id = std::int32_t;
enum Type { Normal = 1, Unknown = 2, Control = 3, UserDefined = 4, Unused = 5, Byte = 6 };
enum class Algorithm { ByteBpe, SpmBpe, Unigram, MetaspaceBpe };
inline constexpr std::string_view metaspace = "\xe2\x96\x81";

struct Pair {
    std::string_view left, right;
    bool operator==(const Pair&) const = default;
};
struct PairHash {
    std::size_t operator()(const Pair& p) const;
};
struct Vocabulary {
    Algorithm algorithm{};
    std::string pre;
    std::vector<std::string> tokens, merges;
    std::vector<float> scores;
    std::vector<Id> types;
    std::unordered_map<std::string_view, Id> ids;
    std::unordered_map<Pair, std::size_t, PairHash> ranks;
    std::array<Id, 256> bytes;
    Id unknown = -1;
    std::size_t max_piece = 0;
    float unknown_score = -10;
    Id find(std::string_view piece) const;
    bool ordinary(Id id) const;
    void fallback(std::string_view piece, std::vector<Id>& out) const;
};

struct Rune {
    char32_t value;
    std::size_t width; // zero for invalid UTF-8
    bool incomplete = false;
};
Rune read_utf8(std::string_view);
std::string utf8(char32_t);
const std::array<std::string, 256>& byte_encoding();
std::string decode_bytes(std::string_view);
void encode_byte_bpe(const Vocabulary&, std::string_view, std::vector<Id>&);
void encode_spm(const Vocabulary&, std::string_view, bool add_prefix, std::vector<Id>&);
void merge_pieces(const Vocabulary&, std::string_view, std::vector<Id>&);
} // namespace rdna4::tokenizer_detail
