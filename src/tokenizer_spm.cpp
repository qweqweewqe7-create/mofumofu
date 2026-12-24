#include "tokenizer_detail.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace rdna4::tokenizer_detail {
namespace {
void unigram(const Vocabulary& v, std::string_view text, std::vector<Id>& out) {
    struct Node {
        double score = -std::numeric_limits<double>::infinity();
        std::size_t from = 0;
        Id id = -1;
    };
    std::vector<Node> best(text.size() + 1);
    best.front().score = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (!std::isfinite(best[i].score)) continue;
        const auto rune = read_utf8(text.substr(i));
        const auto width = rune.width ? rune.width : 1;
        const auto relax = [&](std::size_t end, Id id, double score) {
            const auto total = best[i].score + score;
            if (total > best[end].score) best[end] = {total, i, id};
        };
        bool has_rune = false;
        const auto max = std::min(text.size() - i, v.max_piece);
        for (std::size_t len = width; len <= max;) {
            const auto id = v.find(text.substr(i, len));
            const auto score = id < 0 || v.scores.empty() ? 0 : v.scores[id];
            if (v.ordinary(id) && std::isfinite(score)) {
                relax(i + len, id, score);
                has_rune |= len == width;
            }
            const auto next = read_utf8(text.substr(i + len));
            len += next.width ? next.width : 1;
        }
        if (!has_rune) relax(i + width, -1, v.unknown_score);
    }
    const auto begin = out.size();
    for (std::size_t end = text.size(); end;) {
        const auto [score, from, id] = best[end];
        if (id >= 0) out.push_back(id);
        else {
            const auto fallback = out.size();
            v.fallback(text.substr(from, end - from), out);
            std::reverse(out.begin() + fallback, out.end());
        }
        end = from;
    }
    std::reverse(out.begin() + begin, out.end());
}
} // namespace

void encode_spm(const Vocabulary& v, std::string_view text, bool add_prefix, std::vector<Id>& out) {
    std::string normalized;
    normalized.reserve(text.size());
    if (add_prefix) normalized += metaspace;
    for (const char c : text) {
        if (c == ' ') normalized += metaspace;
        else normalized += c;
    }
    if (v.algorithm == Algorithm::Unigram) unigram(v, normalized, out);
    else if (v.algorithm == Algorithm::MetaspaceBpe) {
        std::string_view tail = normalized;
        while (!tail.empty()) {
            const bool break_run = tail.front() == '\n';
            auto end = break_run ? tail.find_first_not_of('\n') : tail.find('\n');
            if (end == std::string_view::npos) end = tail.size();
            const auto piece = tail.substr(0, end);
            const auto direct = break_run ? v.find(piece) : -1;
            if (v.ordinary(direct)) out.push_back(direct);
            else merge_pieces(v, piece, out);
            tail.remove_prefix(end);
        }
    } else merge_pieces(v, normalized, out);
}
} // namespace rdna4::tokenizer_detail
