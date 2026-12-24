#include "tokenizer_detail.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace rdna4::tokenizer_detail {
namespace {
bool direct_byte(unsigned b) {
    return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
}

enum Category { Other, Upper, Lower, Letter, Mark, Number, Punctuation, Symbol, Space, SplitPunct };
struct CategoryStart { char32_t start; Category category; };
constexpr CategoryStart categories[] = {
#include "tokenizer_unicode.inc"
};
Category classify(char32_t cp) {
    return std::prev(std::upper_bound(std::begin(categories), std::end(categories), cp,
        [](char32_t value, CategoryStart c) { return value < c.start; }))->category;
}
bool is_letter(Category c) { return c >= Upper && c <= Letter; }
bool is_punct_or_symbol(Category c) { return c == Punctuation || c == Symbol; }
bool is_cjk(char32_t c) {
    return (c >= 0x4e00 && c <= 0x9fa5) || (c >= 0x3040 && c <= 0x30ff);
}
bool newline(char32_t c) { return c == '\r' || c == '\n'; }

enum class Pre { Default, Gpt2, Llama, Qwen2, Qwen35, DeepSeek, DeepSeek3, Tekken, Tekken3, Inkling };
Pre pretokenizer(std::string_view pre) {
    if (pre.empty() || pre == "default") return Pre::Default;
    if (pre == "llama-bpe" || pre == "llama3" || pre == "llama-v3" || pre == "glm4") return Pre::Llama;
    if (pre == "qwen2") return Pre::Qwen2;
    if (pre == "qwen35" || pre == "qwen4") return Pre::Qwen35;
    if (pre == "deepseek-llm") return Pre::DeepSeek;
    if (pre == "deepseek-v3" || pre == "deepseek3-llm" || pre == "joyai-llm") return Pre::DeepSeek3;
    if (pre == "tekken") return Pre::Tekken;
    if (pre == "tekken-num3") return Pre::Tekken3;
    if (pre == "inkling2") return Pre::Inkling;
    return Pre::Gpt2;
}

struct Character { char32_t cp; Category category; std::size_t offset; };
class Pretokenizer {
public:
    Pretokenizer(std::string_view text, Pre pre) : pre_(pre) {
        for (std::size_t i = 0; i < text.size();) {
            const auto rune = read_utf8(text.substr(i));
            auto category = classify(rune.value);
            if (pre == Pre::Default && (category == Punctuation ||
                (rune.value && rune.value < 128 &&
                 std::string_view("$+<=>^~|").find(static_cast<char>(rune.value)) != std::string_view::npos)))
                category = SplitPunct;
            chars_.push_back({rune.value, category, i});
            i += rune.width ? rune.width : 1;
        }
        size_ = chars_.size();
        chars_.push_back({0, Other, text.size()});
    }
    std::size_t size() const { return size_; }
    std::size_t offset(std::size_t i) const { return chars_[i].offset; }
    std::size_t next(std::size_t i) const {
        const auto cp = chars_[i].cp;
        const auto category = chars_[i].category;
        const bool gpt = pre_ == Pre::Gpt2 || pre_ == Pre::Default;
        const bool deep = pre_ == Pre::DeepSeek || pre_ == Pre::DeepSeek3;
        const bool tekken = pre_ == Pre::Tekken || pre_ == Pre::Tekken3 || pre_ == Pre::Inkling;
        const bool marks = pre_ == Pre::Qwen35 || deep || tekken;
        const auto letter = [&](Category c) { return is_letter(c) || (marks && c == Mark); };
        const auto number = [](Category c) { return c == Number; };
        const auto run = [&](std::size_t pos, const auto& accepts) {
            while (pos < size_ && accepts(chars_[pos].category)) ++pos;
            return pos;
        };
        if (category == SplitPunct) return run(i, [](Category c) { return c == SplitPunct; });
        if (pre_ == Pre::DeepSeek && newline(cp)) return i + 1;
        if (deep && is_cjk(cp)) {
            auto end = i + 1;
            while (end < size_ && is_cjk(chars_[end].cp)) ++end;
            return end;
        }
        if (!deep && !tekken) {
            if (const auto end = contraction(i, !gpt); end > i) return end;
        }
        const auto after = chars_[i + 1].category;
        const bool ascii_punct = cp < 128 && is_punct_or_symbol(category);
        const bool ascii_letter = after == Upper || after == Lower;
        bool prefix = !newline(cp) && !is_letter(category) && category != Number;
        if (gpt) prefix = cp == ' ';
        if (deep) prefix = !newline(cp) && !is_letter(category) && !is_punct_or_symbol(category) &&
                           category != Number;
        if (pre_ == Pre::DeepSeek3 && ascii_punct && ascii_letter && chars_[i + 1].cp < 128) {
            auto end = i + 2;
            while (end < size_ && chars_[end].cp < 128 && is_letter(chars_[end].category)) ++end;
            return end;
        }
        if (letter(category) || (prefix && letter(after))) {
            const auto start = i + (letter(category) ? 0 : 1);
            if (tekken) {
                const auto upper = [](Category c) { return c == Upper || c == Letter || c == Mark; };
                const auto lower = [](Category c) { return c == Lower || c == Letter || c == Mark; };
                auto upper_end = run(start, upper);
                auto end = run(upper_end, lower);
                if (end == upper_end) {
                    // A caseless rune can satisfy either side of the first alternative.
                    while (upper_end > start && !lower(chars_[upper_end - 1].category)) --upper_end;
                    end = upper_end > start ? upper_end : run(start, upper);
                }
                if (end > start) return pre_ == Pre::Inkling ? contraction(end, true) : end;
            }
            auto end = start;
            while (end < size_ && letter(chars_[end].category) && !(deep && is_cjk(chars_[end].cp))) ++end;
            if (end > start) return end;
        }
        if (number(category) || (gpt && cp == ' ' && number(after))) {
            const auto end = run(i + (number(category) ? 0 : 1), number);
            if (pre_ == Pre::Default) return number(category) ? std::min(end, i + 3) : i + 1;
            if (pre_ == Pre::Qwen2 || pre_ == Pre::Qwen35 || pre_ == Pre::Tekken) return i + 1;
            if (pre_ == Pre::Tekken3) return i + (end - i - 1) % 3 + 1;
            if (pre_ == Pre::Llama || pre_ == Pre::DeepSeek3 || pre_ == Pre::Inkling)
                return std::min(end, i + 3);
            return end;
        }
        const auto punct = [&](Category c) {
            return deep ? is_punct_or_symbol(c) : c != Space && !letter(c) && c != Number && c != SplitPunct;
        };
        auto start = i + (cp == ' ' && punct(after) ? 1 : 0);
        if (start < size_ && punct(chars_[start].category)) {
            auto end = run(start, punct);
            if (!gpt && pre_ != Pre::DeepSeek) {
                while (end < size_ && (newline(chars_[end].cp) || (tekken && chars_[end].cp == '/'))) ++end;
            }
            return end;
        }
        if (category == Space) {
            const auto end = run(i, [](Category c) { return c == Space; });
            if (!gpt && pre_ != Pre::DeepSeek) {
                auto last = end;
                while (last > i && !newline(chars_[last - 1].cp)) --last;
                if (last > i) return last;
            }
            // DeepSeek V3 isolates number triples and CJK before applying its
            // general pattern, so whitespace immediately before them is trailing.
            if (end < size_ && (chars_[end].category == SplitPunct ||
                (pre_ == Pre::DeepSeek3 && (chars_[end].category == Number || is_cjk(chars_[end].cp))))) return end;
            return end < size_ && end - i > 1 ? end - 1 : end;
        }
        return i + 1;
    }

private:
    std::size_t contraction(std::size_t i, bool case_insensitive) const {
        if (i == size_ || chars_[i].cp != '\'') return i;
        const auto lower = [&](char32_t c) { return case_insensitive && c >= 'A' && c <= 'Z' ? c + 32 : c; };
        const auto first = lower(chars_[i + 1].cp);
        if (first == 's' || first == 't' || first == 'm' || first == 'd') return i + 2;
        if (i + 2 >= size_) return i;
        const auto second = lower(chars_[i + 2].cp);
        return ((first == 'r' || first == 'v') && second == 'e') ||
               (first == 'l' && second == 'l') ? i + 3 : i;
    }
    Pre pre_;
    std::size_t size_;
    std::vector<Character> chars_;
};
} // namespace

const std::array<std::string, 256>& byte_encoding() {
    static const auto table = [] {
        std::array<std::string, 256> result;
        char32_t extra = 256;
        for (unsigned b = 0; b < result.size(); ++b) result[b] = utf8(direct_byte(b) ? b : extra++);
        return result;
    }();
    return table;
}

std::string decode_bytes(std::string_view piece) {
    static const auto inverse = [] {
        std::array<int, 512> result;
        result.fill(-1);
        const auto& table = byte_encoding();
        for (unsigned b = 0; b < table.size(); ++b) result[read_utf8(table[b]).value] = static_cast<int>(b);
        return result;
    }();
    std::string bytes;
    while (!piece.empty()) {
        const auto rune = read_utf8(piece);
        const auto width = rune.width ? rune.width : 1;
        if (rune.width && rune.value < inverse.size() && inverse[rune.value] >= 0)
            bytes += static_cast<char>(inverse[rune.value]);
        else bytes.append(piece.substr(0, width));
        piece.remove_prefix(width);
    }
    return bytes;
}

void encode_byte_bpe(const Vocabulary& v, std::string_view text, std::vector<Id>& out) {
    const auto type = pretokenizer(v.pre);
    const Pretokenizer pre(text, type);
    const bool ignore_merges = v.pre == "llama-bpe" || v.pre == "llama3" || v.pre == "llama-v3" ||
        v.pre == "qwen4" || type == Pre::Tekken || type == Pre::Tekken3 || type == Pre::Inkling;
    const auto& table = byte_encoding();
    std::string encoded;
    for (std::size_t i = 0; i < pre.size();) {
        const auto begin = pre.offset(i);
        i = pre.next(i);
        const auto word = text.substr(begin, pre.offset(i) - begin);
        encoded.clear();
        for (const unsigned char b : word) encoded += table[b];
        const auto direct = ignore_merges ? v.find(encoded) : -1;
        if (v.ordinary(direct)) out.push_back(direct);
        else merge_pieces(v, encoded, out);
    }
}

void merge_pieces(const Vocabulary& v, std::string_view text, std::vector<Id>& out) {
    constexpr auto none = std::numeric_limits<std::size_t>::max();
    struct Piece { std::size_t begin, end, prev, next; };
    struct Candidate { double priority; std::size_t left, right, split, end; };
    const auto worse = [](const Candidate& a, const Candidate& b) {
        return a.priority != b.priority ? a.priority > b.priority : a.left > b.left;
    };
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(worse)> queue(worse);
    std::vector<Piece> pieces;
    for (std::size_t i = 0; i < text.size();) {
        const auto rune = read_utf8(text.substr(i));
        const auto end = i + (rune.width ? rune.width : 1);
        const auto index = pieces.size();
        pieces.push_back({i, end, index ? index - 1 : none, end < text.size() ? index + 1 : none});
        i = end;
    }
    if (pieces.empty()) return;
    const auto schedule = [&](std::size_t left) {
        if (left == none || pieces[left].next == none) return;
        const auto right = pieces[left].next;
        const auto [begin, split, prev, next] = pieces[left];
        const auto end = pieces[right].end;
        double priority;
        if (v.algorithm == Algorithm::SpmBpe) {
            const auto id = v.find(text.substr(begin, end - begin));
            if (!v.ordinary(id)) return;
            priority = v.scores.empty() ? 0 : -v.scores[id];
            if (!std::isfinite(priority)) return;
        } else {
            const auto rank = v.ranks.find({text.substr(begin, split - begin), text.substr(split, end - split)});
            if (rank == v.ranks.end()) return;
            priority = static_cast<double>(rank->second);
        }
        queue.push({priority, left, right, split, end});
    };
    for (std::size_t i = 0; i < pieces.size(); ++i) schedule(i);
    while (!queue.empty()) {
        const auto [priority, left, right, split, end] = queue.top();
        queue.pop();
        auto& a = pieces[left];
        auto& b = pieces[right];
        if (a.next != right || a.end != split || b.end != end) continue;
        a.end = end;
        a.next = b.next;
        b.next = none;
        if (a.next != none) pieces[a.next].prev = left;
        schedule(a.prev);
        schedule(left);
    }
    for (std::size_t i = 0; i != none; i = pieces[i].next) {
        const auto piece = text.substr(pieces[i].begin, pieces[i].end - pieces[i].begin);
        const auto id = v.find(piece);
        if (v.ordinary(id) || (id >= 0 && !v.types.empty() && v.types[id] == Byte)) out.push_back(id);
        else if (v.algorithm == Algorithm::ByteBpe) v.fallback(decode_bytes(piece), out);
        else v.fallback(piece, out);
    }
}
} // namespace rdna4::tokenizer_detail
