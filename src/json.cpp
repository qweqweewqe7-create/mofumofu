#include <rdna4/json.hpp>

#include "tokenizer_detail.hpp"
#include <algorithm>
#include <stdexcept>

namespace rdna4::json {
namespace {
class Parser {
public:
    explicit Parser(std::string_view text) : rest_(text) {}

    Value parse() {
        auto value = read_value(0);
        skip_space();
        if (!rest_.empty()) fail();
        return value;
    }

private:
    std::string_view rest_;

    [[noreturn]] static void fail() { throw std::invalid_argument("malformed JSON"); }
    char peek() const { return rest_.empty() ? '\0' : rest_.front(); }

    bool take(char c) {
        if (peek() != c) return false;
        rest_.remove_prefix(1);
        return true;
    }

    void expect(char c) { if (!take(c)) fail(); }

    void skip_space() {
        while (!rest_.empty() && std::string_view(" \t\r\n").find(peek()) != std::string_view::npos)
            rest_.remove_prefix(1);
    }

    void literal(std::string_view spelling) {
        if (!rest_.starts_with(spelling)) fail();
        rest_.remove_prefix(spelling.size());
    }

    static bool digit(char c) { return c >= '0' && c <= '9'; }

    void digits() {
        if (!digit(peek())) fail();
        do { rest_.remove_prefix(1); } while (digit(peek()));
    }

    Number number() {
        const auto start = rest_;
        take('-');
        if (!take('0')) digits();
        if (take('.')) digits();
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            digits();
        }
        return {std::string(start.substr(0, start.size() - rest_.size()))};
    }

    char32_t hex4() {
        if (rest_.size() < 4) fail();
        char32_t code = 0;
        for (const char c : rest_.substr(0, 4)) {
            code <<= 4;
            if (c >= '0' && c <= '9') code += c - '0';
            else if (c >= 'a' && c <= 'f') code += c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') code += c - 'A' + 10;
            else fail();
        }
        rest_.remove_prefix(4);
        return code;
    }

    std::string string() {
        expect('"');
        std::string out;
        while (!take('"')) {
            if (static_cast<unsigned char>(peek()) < 0x20) fail();
            if (!take('\\')) {
                // Long plain runs, such as base64 images, in one step.
                const auto plain = std::ranges::find_if_not(rest_, [](unsigned char c) {
                    return c >= 0x20 && c < 0x80 && c != '"' && c != '\\';
                });
                if (const auto run = static_cast<std::size_t>(plain - rest_.begin())) {
                    out.append(rest_.substr(0, run));
                    rest_.remove_prefix(run);
                    continue;
                }
                const auto rune = tokenizer_detail::read_utf8(rest_);
                if (!rune.width) fail();
                out.append(rest_.substr(0, rune.width));
                rest_.remove_prefix(rune.width);
                continue;
            }
            if (rest_.empty()) fail();
            const char escape = peek();
            rest_.remove_prefix(1);
            switch (escape) {
            case '"': case '\\': case '/': out += escape; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                auto code = hex4();
                if (code >= 0xd800 && code <= 0xdbff) {
                    literal("\\u");
                    const auto low = hex4();
                    if (low < 0xdc00 || low > 0xdfff) fail();
                    code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                } else if (code >= 0xdc00 && code <= 0xdfff) fail();
                out += tokenizer_detail::utf8(code);
                break;
            }
            default: fail();
            }
        }
        return out;
    }

    static bool repeated_key(const Object& items) {
        std::vector<std::string_view> keys;
        keys.reserve(items.size());
        for (const auto& [key, value] : items) keys.push_back(key);
        std::ranges::sort(keys);
        return std::ranges::adjacent_find(keys) != keys.end();
    }

    Value read_value(unsigned depth) {
        if (depth > 64) throw std::invalid_argument("JSON nesting exceeds 64 levels");
        skip_space();
        switch (peek()) {
        case '"': return string();
        case 't': literal("true"); return true;
        case 'f': literal("false"); return false;
        case 'n': literal("null"); return nullptr;
        case '[': {
            take('[');
            Array items;
            skip_space();
            if (take(']')) return items;
            do {
                items.push_back(read_value(depth + 1));
                skip_space();
            } while (take(','));
            expect(']');
            return items;
        }
        case '{': {
            take('{');
            Object items;
            skip_space();
            if (take('}')) return items;
            do {
                skip_space();
                auto key = string();
                skip_space();
                expect(':');
                auto value = read_value(depth + 1);
                items.add(std::move(key), std::move(value));
                skip_space();
            } while (take(','));
            expect('}');
            if (repeated_key(items)) fail();
            return items;
        }
        default: return number();
        }
    }
};

void write_string(std::string& out, std::string_view value) {
    constexpr std::string_view hex = "0123456789abcdef";
    out += '"';
    for (const unsigned char c : value) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += static_cast<char>(c);
        } else if (const auto at = std::string_view("\b\f\n\r\t").find(static_cast<char>(c)); at != std::string_view::npos) {
            out += '\\';
            out += "bfnrt"[at];
        } else if (c < 0x20) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 0x0f];
        } else {
            out += static_cast<char>(c);
        }
    }
    out += '"';
}

void write(std::string& out, const Value& value, bool spaced) {
    if (std::holds_alternative<std::nullptr_t>(value.data)) out += "null";
    else if (const auto* boolean = value.get_if<bool>()) out += *boolean ? "true" : "false";
    else if (const auto* number = value.get_if<Number>()) out += number->spelling;
    else if (const auto* string = value.get_if<std::string>()) write_string(out, *string);
    else if (const auto* array = value.get_if<Array>()) {
        out += '[';
        bool comma = false;
        for (const auto& item : *array) {
            if (comma) out += spaced ? ", " : ",";
            write(out, item, spaced);
            comma = true;
        }
        out += ']';
    } else {
        out += '{';
        bool comma = false;
        for (const auto& [key, item] : std::get<Object>(value.data)) {
            if (comma) out += spaced ? ", " : ",";
            write_string(out, key);
            out += spaced ? ": " : ":";
            write(out, item, spaced);
            comma = true;
        }
        out += '}';
    }
}
} // namespace

Value parse(std::string_view text) { return Parser(text).parse(); }
std::string serialize(const Value& value, bool spaced) {
    std::string out;
    write(out, value, spaced);
    return out;
}
} // namespace rdna4::json
