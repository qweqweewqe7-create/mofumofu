#include <rdna4/json_grammar.hpp>
#include <rdna4/tokenizer.hpp>

#include "tokenizer_detail.hpp"
#include <array>
#include <bit>
#include <deque>
#include <map>
#include <set>

namespace rdna4 {
JsonSchemaError::JsonSchemaError(std::string pointer, std::string message)
    : std::invalid_argument((pointer.empty() ? std::string("schema root") : pointer) + ": " + message),
      pointer_(std::move(pointer)) {}

std::string json_pointer_child(std::string_view path, std::string_view member) {
    std::string out(path);
    out += '/';
    for (const char c : member) {
        if (c == '~') out += "~0";
        else if (c == '/') out += "~1";
        else out += c;
    }
    return out;
}

namespace {
using Id = std::uint32_t;
using Ids = std::vector<Id>;
constexpr Id any = 0, never = 1;
constexpr unsigned depth_limit = 64, count_limit = 4096, number_limit = 1024, key_limit = 16384, space_limit = 32;
constexpr std::size_t output_limit = 1u << 20;
enum Type : unsigned { Null = 1, False = 2, True = 4, Integer = 8, Fraction = 16, String = 32,
                       Array = 64, Object = 128, Boolean = False | True, Number = Integer | Fraction, All = 255 };

bool digit(unsigned char c) { return c >= '0' && c <= '9'; }
bool space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
int hex(unsigned char c) {
    if (digit(c)) return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string_view without_zeros(std::string_view s) {
    const auto start = s.find_first_not_of('0');
    return start == s.npos ? std::string_view{} : s.substr(start);
}

// A signed decimal exponent with an unbounded spelling and a small, checked adjustment.
std::string exponent(std::string_view s, int shift = 0) {
    const bool negative = s.starts_with('-');
    if (negative || s.starts_with('+')) s.remove_prefix(1);
    s = without_zeros(s);
    if (s.size() <= 4) {
        int n = 0;
        for (const char c : s) n = n * 10 + c - '0';
        return std::to_string((negative ? -n : n) + shift);
    }
    std::string out(s);
    int carry = negative ? -shift : shift;
    for (std::size_t i = out.size(); i && carry;) {
        const int n = out[--i] - '0' + carry;
        const int remainder = (n % 10 + 10) % 10;
        out[i] = static_cast<char>('0' + remainder);
        carry = (n - remainder) / 10;
    }
    if (carry) out.insert(0, std::to_string(carry));
    out = std::string(without_zeros(out));
    if (negative) out.insert(0, 1, '-');
    return out;
}

struct Decimal {
    std::string digits, power; // digits without leading/trailing zeroes, signed base-10 power
    bool negative = false;
    bool operator==(const Decimal&) const = default;
    bool integral() const { return !power.starts_with('-'); }
};
struct Mantissa {
    std::string digits;
    int fraction = 0;
    bool negative = false;
};
Mantissa mantissa(std::string_view s) {
    Mantissa m;
    m.negative = s.starts_with('-');
    if (m.negative) s.remove_prefix(1);
    bool fractional = false;
    for (char c : s) {
        if (c == '.') fractional = true;
        else {
            m.digits += c;
            if (fractional) ++m.fraction;
        }
    }
    m.digits = std::string(without_zeros(m.digits));
    return m;
}
int strip_trailing(Mantissa& m) {
    const auto last = m.digits.find_last_not_of('0');
    if (last == m.digits.npos) return 0;
    const int trailing = static_cast<int>(m.digits.size() - last - 1);
    m.digits.resize(last + 1);
    return trailing;
}
Decimal decimal(std::string_view s) {
    const auto e = s.find_first_of("eE");
    auto m = mantissa(s.substr(0, e));
    if (m.digits.empty()) return {{}, "0", false};
    const int shift = strip_trailing(m) - m.fraction;
    return {std::move(m.digits), exponent(e == s.npos ? "" : s.substr(e + 1), shift), m.negative};
}

using Exact = std::variant<std::monostate, Decimal, std::string>;
struct Rules {
    unsigned types = All;
    Exact exact;
    std::map<std::string, Id, std::less<>> properties;
    std::set<std::string, std::less<>> required;
    Id extra = any, items = any;
    unsigned min_items = 0, max_items = count_limit;
    std::vector<Id> positions; // Used only for array constants.
};
struct Schema : Rules {
    std::string path, reference;
    Id ref = any;
    std::vector<Ids> choices; // Each applicator contributes one union to the intersection.
    Ids exclusive;
};
struct Shape : Rules {
    std::array<unsigned, depth_limit + 1> productive{};
};
using Plan = std::vector<Shape>;

[[noreturn]] void fail(std::string_view path, std::string message) {
    throw JsonSchemaError(std::string(path), std::move(message));
}
template<class T>
const T& as(const json::Value& v, std::string_view path, const char* expected) {
    if (const auto* value = v.get_if<T>()) return *value;
    fail(path, std::string("expected ") + expected);
}
Id property(const Rules& r, std::string_view key) {
    const auto it = r.properties.find(key);
    return it == r.properties.end() ? r.extra : it->second;
}
Id item(const Rules& r, unsigned index) {
    return index < r.positions.size() ? r.positions[index] : r.items;
}
} // namespace

class JsonGrammar {
public:
    std::deque<Plan> plans;
    Id root{};
    bool productive(Id id, unsigned depth) const {
        return std::ranges::any_of(plans[id], [depth](const Shape& s) { return s.productive[depth]; });
    }
};

namespace {
class Compiler {
public:
    std::shared_ptr<const JsonGrammar> compile(const json::Value& input, std::string_view pointer) {
        base_ = pointer;
        if (json::serialize(input).size() > 256 * 1024) fail(base_, "schema exceeds 256 KiB");
        nodes_[never].types = 0;
        const auto root = schema(input, base_, 0);
        for (auto& n : nodes_) if (!n.reference.empty()) {
            const auto target = positions_.find(resolve(n.reference, n.path + "/$ref"));
            if (target == positions_.end()) fail(n.path + "/$ref", "$ref must point to a schema");
            n.ref = target->second;
        }
        marks_.resize(nodes_.size());
        for (Id id = 0; id < nodes_.size(); ++id) check_refs(id, nodes_[id].path, 0);
        plan({any});
        plan({never});
        out_->root = plan({root});
        std::vector<std::pair<std::string, Ids>> exclusive;
        const auto size = nodes_.size();
        for (Id id = 0; id < size; ++id) {
            const auto& n = nodes_[id];
            if (n.exclusive.empty()) continue;
            const auto common = node(n.path);
            nodes_[common] = n;
            nodes_[common].exclusive.clear();
            Ids branches;
            for (Id branch : n.exclusive) branches.push_back(plan({common, branch}));
            exclusive.emplace_back(n.path, std::move(branches));
        }
        for (unsigned depth = 0; depth <= depth_limit; ++depth)
            for (auto& p : out_->plans)
                for (auto& s : p) s.productive[depth] = productive(s, depth);
        for (const auto& [path, branches] : exclusive)
            for (std::size_t i = 0; i < branches.size(); ++i)
                for (std::size_t j = 0; j < i; ++j)
                    if (!disjoint(branches[i], branches[j], true))
                        fail(path + "/oneOf/" + std::to_string(i), "overlapping oneOf branches; use disjoint types or required tags");
        if (!out_->productive(out_->root, depth_limit)) fail(base_, "schema admits no value within the depth limit");
        return out_;
    }

private:
    std::string base_;
    std::deque<Schema> nodes_{2};
    std::map<std::string, Id, std::less<>> positions_;
    std::vector<unsigned> marks_;
    std::map<Ids, Id> plans_;
    std::shared_ptr<JsonGrammar> out_ = std::make_shared<JsonGrammar>();
    unsigned work_ = 0, planning_ = 0;
    std::size_t plan_bytes_ = 0;

    void account(std::size_t bytes) {
        plan_bytes_ += bytes;
        if (plan_bytes_ > (16u << 20)) fail(base_, "compiled schema exceeds 16 MiB");
    }

    Id node(const std::string& path) {
        if (nodes_.size() >= 4096) fail(path, "schema exceeds 4096 nodes");
        nodes_.emplace_back().path = path;
        return static_cast<Id>(nodes_.size() - 1);
    }
    static unsigned type(const json::Value& value, std::string_view path) {
        const auto& s = as<std::string>(value, path, "a type name");
        if (s == "null") return Null;
        if (s == "boolean") return Boolean;
        if (s == "number") return Number;
        if (s == "integer") return Integer;
        if (s == "string") return String;
        if (s == "array") return Array;
        if (s == "object") return Object;
        fail(path, "unknown JSON Schema type '" + s + "'");
    }
    static unsigned count(const json::Value& value, std::string_view path) {
        const auto& n = as<json::Number>(value, path, "a nonnegative integer");
        if (n.spelling.size() > number_limit) fail(path, "numeric literal exceeds 1024 bytes");
        const auto d = decimal(n.spelling);
        if (d.digits.empty()) return 0;
        if (d.negative || !d.integral()) fail(path, "expected a nonnegative integer");
        if (d.digits.size() <= 4 && d.power.size() == 1 && d.power[0] <= '3') {
            unsigned result = 0;
            for (char c : d.digits) result = result * 10 + c - '0';
            for (int i = 0; i < d.power[0] - '0'; ++i) result *= 10;
            if (result <= count_limit) return result;
        }
        fail(path, "array bound exceeds 4096 items");
    }
    Id constant(const json::Value& value, const std::string& path) {
        const Id id = node(path);
        auto& n = nodes_[id];
        if (const auto* obj = value.get_if<json::Object>()) {
            n.types = Object;
            n.extra = never;
            for (const auto& [key, child] : *obj) {
                if (key.size() > key_limit) fail(path, "constant key exceeds 16384 bytes");
                n.required.insert(key);
                n.properties.emplace(key, constant(child, json_pointer_child(path, key)));
            }
        } else if (const auto* arr = value.get_if<json::Array>()) {
            n.types = Array;
            n.min_items = n.max_items = static_cast<unsigned>(arr->size());
            for (const auto& child : *arr)
                n.positions.push_back(constant(child, json_pointer_child(path, std::to_string(n.positions.size()))));
        } else if (const auto* s = value.get_if<std::string>()) {
            n.types = String;
            n.exact = *s;
        } else if (const auto* num = value.get_if<json::Number>()) {
            if (num->spelling.size() > number_limit) fail(path, "numeric constant exceeds 1024 bytes");
            auto d = decimal(num->spelling);
            n.types = d.integral() ? Integer : Fraction;
            n.exact = std::move(d);
        } else if (const auto* b = value.get_if<bool>()) n.types = *b ? True : False;
        else n.types = Null;
        return id;
    }
    Id schema(const json::Value& value, const std::string& path, unsigned depth) {
        if (depth > depth_limit) fail(path, "schema exceeds 64 levels");
        const Id id = node(path);
        positions_.emplace(path, id);
        auto& n = nodes_[id];
        if (const auto* b = value.get_if<bool>()) {
            n.types = *b ? All : 0;
            return id;
        }
        for (const auto& [key, child] : as<json::Object>(value, path, "a schema object or boolean")) {
            const auto p = json_pointer_child(path, key);
            if (key == "type") {
                if (const auto* a = child.get_if<json::Array>()) {
                    if (a->empty() || a->size() > 7) fail(p, "expected 1 to 7 type names");
                    n.types = 0;
                    std::set<std::string> names;
                    for (std::size_t i = 0; i < a->size(); ++i) {
                        const auto q = json_pointer_child(p, std::to_string(i));
                        n.types |= type((*a)[i], q);
                        if (!names.insert(*(*a)[i].get_if<std::string>()).second) fail(q, "duplicate type name");
                    }
                } else n.types = type(child, p);
            } else if (key == "properties" || key == "$defs") {
                const auto& obj = as<json::Object>(child, p, "an object");
                if (key == "properties" && obj.size() > 256) fail(p, "at most 256 properties per schema");
                for (const auto& [name, sub] : obj) {
                    const auto q = json_pointer_child(p, name);
                    if (key == "properties" && name.size() > key_limit) fail(q, "property name exceeds 16384 bytes");
                    const Id sub_id = schema(sub, q, depth + 1);
                    if (key == "properties") n.properties.emplace(name, sub_id);
                }
            } else if (key == "required") {
                const auto& a = as<json::Array>(child, p, "an array of strings");
                if (a.size() > 256) fail(p, "at most 256 required properties per schema");
                for (std::size_t i = 0; i < a.size(); ++i) {
                    const auto q = json_pointer_child(p, std::to_string(i));
                    const auto& name = as<std::string>(a[i], q, "a string");
                    if (name.size() > key_limit) fail(q, "property name exceeds 16384 bytes");
                    if (!n.required.insert(name).second) fail(q, "duplicate required property");
                }
            } else if (key == "additionalProperties") n.extra = schema(child, p, depth + 1);
            else if (key == "items") n.items = schema(child, p, depth + 1);
            else if (key == "minItems") n.min_items = count(child, p);
            else if (key == "maxItems") n.max_items = count(child, p);
            else if (key == "const") n.choices.push_back({constant(child, p)});
            else if (key == "enum" || key == "anyOf" || key == "oneOf") {
                const auto& entries = as<json::Array>(child, p, "a nonempty array");
                if (entries.empty() || entries.size() > (key == "enum" ? 256u : 32u)) fail(p, "invalid number of alternatives");
                Ids ids;
                for (std::size_t i = 0; i < entries.size(); ++i) {
                    const auto q = json_pointer_child(p, std::to_string(i));
                    ids.push_back(key == "enum" ? constant(entries[i], q) : schema(entries[i], q, depth + 1));
                }
                if (key == "oneOf") n.exclusive = std::move(ids);
                else n.choices.push_back(std::move(ids));
            } else if (key == "$ref") {
                n.reference = as<std::string>(child, p, "a local JSON Pointer");
                if (n.reference.empty()) fail(p, "expected a local JSON Pointer");
            } else if (key == "$schema") {
                if (as<std::string>(child, p, "a schema URI") != "https://json-schema.org/draft/2020-12/schema")
                    fail(p, "only JSON Schema 2020-12 is supported");
            } else if (key == "title" || key == "description" || key == "$comment") (void)as<std::string>(child, p, "a string");
            else if (key == "examples") (void)as<json::Array>(child, p, "an array");
            else if (key == "deprecated" || key == "readOnly" || key == "writeOnly") (void)as<bool>(child, p, "a boolean");
            else if (key != "default") fail(p, "unsupported schema keyword '" + key + "'");
        }
        return id;
    }
    std::string resolve(std::string_view reference, const std::string& path) const {
        if (!reference.starts_with('#')) fail(path, "only local $ref is supported");
        std::string decoded;
        for (std::size_t i = 1; i < reference.size(); ++i) {
            if (reference[i] != '%') decoded += reference[i];
            else {
                if (i + 2 >= reference.size() || hex(reference[i + 1]) < 0 || hex(reference[i + 2]) < 0)
                    fail(path, "invalid percent escape in $ref");
                decoded += static_cast<char>(16 * hex(reference[i + 1]) + hex(reference[i + 2]));
                i += 2;
            }
        }
        std::string out = base_;
        for (std::size_t pos = 0; pos < decoded.size();) {
            if (decoded[pos++] != '/') fail(path, "expected a local JSON Pointer");
            std::string key;
            while (pos < decoded.size() && decoded[pos] != '/') {
                char c = decoded[pos++];
                if (c == '~') {
                    if (pos == decoded.size() || (decoded[pos] != '0' && decoded[pos] != '1'))
                        fail(path, "invalid JSON Pointer escape in $ref");
                    c = decoded[pos++] == '0' ? '~' : '/';
                }
                key += c;
            }
            out = json_pointer_child(out, key);
        }
        return out;
    }
    void check_refs(Id id, const std::string& path, unsigned depth) {
        if (depth > depth_limit || marks_[id] == 1) fail(path, "non-consuming schema cycle or reference depth exceeds 64");
        if (marks_[id] == 2) return;
        marks_[id] = 1;
        const auto& n = nodes_[id];
        if (n.ref) check_refs(n.ref, n.path + "/$ref", depth + 1);
        for (const auto& group : n.choices)
            for (Id branch : group) check_refs(branch, nodes_[branch].path, depth + 1);
        for (Id branch : n.exclusive) check_refs(branch, nodes_[branch].path, depth + 1);
        marks_[id] = 2;
    }
    static void sort_unique(Ids& ids) {
        std::ranges::sort(ids);
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    }
    // Flatten applicators at a single instance position. Subschemas at child positions
    // are compiled independently, so recursion never expands the same value indefinitely.
    std::vector<Ids> expand(const Ids& ids, unsigned depth = 0) {
        std::vector<Ids> alternatives{{}};
        for (Id id : ids) {
            const auto& n = nodes_[id];
            if (depth > depth_limit) fail(n.path, "reference depth exceeds 64");
            if (!n.types) return {};
            for (auto& a : alternatives) a.push_back(id);
            const auto intersect = [&](const Ids& group) {
                std::vector<Ids> next;
                for (Id branch : group)
                    for (const auto& right : expand({branch}, depth + 1))
                        for (const auto& left : alternatives) {
                            if (++work_ > 16384 || next.size() >= 256)
                                fail(n.path, "schema alternative budget exceeded");
                            auto& a = next.emplace_back(left);
                            a.insert(a.end(), right.begin(), right.end());
                        }
                alternatives = std::move(next);
            };
            if (n.ref) intersect({n.ref});
            for (const auto& group : n.choices) intersect(group);
            if (!n.exclusive.empty()) intersect(n.exclusive);
        }
        return alternatives;
    }
    Id plan(Ids ids) {
        if (std::ranges::find(ids, never) != ids.end()) ids = {never};
        else {
            std::erase(ids, any);
            if (ids.empty()) ids.push_back(any);
            else sort_unique(ids);
        }
        if (const auto found = plans_.find(ids); found != plans_.end()) return found->second;
        if (plans_.size() >= 4096) fail(base_, "schema exceeds 4096 compiled plans");
        if (++planning_ > 128) fail(base_, "schema compilation depth exceeds 128");
        account(sizeof(Plan) + ids.size() * sizeof(Id));
        const auto id = static_cast<Id>(out_->plans.size());
        plans_.emplace(ids, id);
        auto& result = out_->plans.emplace_back();
        for (auto a : expand(ids)) {
            sort_unique(a);
            account(sizeof(Shape));
            auto s = shape(a);
            if (s.types) result.push_back(std::move(s));
        }
        --planning_;
        return id;
    }
    Shape shape(const Ids& ids) {
        Shape s;
        for (Id id : ids) {
            const auto& n = nodes_[id];
            s.types &= n.types;
            if (n.exact.index()) {
                if (s.exact.index() && s.exact != n.exact) s.types = 0;
                if (const auto* text = std::get_if<std::string>(&n.exact)) account(text->size());
                if (const auto* num = std::get_if<Decimal>(&n.exact)) account(num->digits.size() + num->power.size());
                s.exact = n.exact;
            }
        }
        if (s.types & Object) {
            Ids extra;
            for (Id id : ids) {
                const auto& n = nodes_[id];
                s.required.insert(n.required.begin(), n.required.end());
                for (const auto& [key, child] : n.properties) s.properties.try_emplace(key);
                extra.push_back(n.extra);
            }
            for (const auto& name : s.required) s.properties.try_emplace(name);
            s.extra = plan(std::move(extra));
            for (auto& [key, child] : s.properties) {
                account(128 + key.size() * (s.required.contains(key) ? 2 : 1));
                Ids parts;
                for (Id id : ids) parts.push_back(property(nodes_[id], key));
                child = plan(std::move(parts));
            }
        }
        if (s.types & Array) {
            Ids items;
            std::size_t positions = 0;
            for (Id id : ids) {
                const auto& n = nodes_[id];
                s.min_items = std::max(s.min_items, n.min_items);
                s.max_items = std::min(s.max_items, n.max_items);
                positions = std::max(positions, n.positions.size());
                items.push_back(n.items);
            }
            s.items = plan(std::move(items));
            account(std::min<std::size_t>(positions, s.max_items) * sizeof(Id));
            for (unsigned i = 0; i < positions && i < s.max_items; ++i) {
                Ids parts;
                for (Id id : ids) parts.push_back(item(nodes_[id], i));
                s.positions.push_back(plan(std::move(parts)));
            }
        }
        return s;
    }
    bool disjoint(Id a, Id b, bool tags) const {
        for (const auto& left : out_->plans[a])
            for (const auto& right : out_->plans[b]) {
                const unsigned types = left.productive[depth_limit] & right.productive[depth_limit];
                if (!types) continue;
                if (left.exact.index() && right.exact.index() && left.exact != right.exact) continue;
                if (tags && types == Object && std::ranges::any_of(left.required, [&](const auto& key) {
                    return right.required.contains(key) && disjoint(property(left, key), property(right, key), false);
                })) continue;
                return false;
            }
        return true;
    }
    unsigned productive(const Shape& s, unsigned d) const {
        unsigned types = s.types & (All ^ (Array | Object));
        if ((s.types & Object) && s.required.size() <= count_limit &&
            (s.required.empty() || (d && std::ranges::all_of(s.required, [&](const auto& key) {
                return out_->productive(property(s, key), d - 1);
            })))) types |= Object;
        if (!(s.types & Array) || s.min_items > s.max_items) return types;
        if (!s.min_items) return types | Array;
        if (!d) return types;
        for (unsigned i = 0; i < s.min_items; ++i) {
            if (!out_->productive(item(s, i), d - 1)) return types;
            if (i >= s.positions.size()) break;
        }
        return types | Array;
    }
};
} // namespace

std::shared_ptr<const JsonGrammar> compile_json_schema(const json::Value& input, std::string_view pointer) {
    return Compiler().compile(input, pointer);
}
std::shared_ptr<const JsonGrammar> compile_json_object() {
    static const auto grammar = compile_json_schema(json::Object{{"type", "object"}});
    return grammar;
}

namespace {
enum class Phase { Value, First, Next, Colon, After };
struct Choice {
    const Shape* shape;
    std::size_t parent;
};
using Choices = std::vector<Choice>;

struct Key {
    std::string name;
    std::shared_ptr<const Key> previous;
};
struct Frame {
    std::shared_ptr<const Frame> parent;
    std::shared_ptr<const Choices> choices;
    std::shared_ptr<const Key> keys;
    unsigned remaining = depth_limit, count = 0, type = 0;
    Phase phase = Phase::Value;
    bool seen(std::string_view key) const {
        for (auto* k = keys.get(); k; k = k->previous.get()) if (k->name == key) return true;
        return false;
    }
};
template<class Predicate>
bool retain(std::shared_ptr<Frame>& frame, Predicate keep) {
    const auto& choices = *frame->choices;
    auto it = std::ranges::find_if_not(choices, keep);
    if (it == choices.end()) return true;
    Choices next(choices.begin(), it);
    for (++it; it != choices.end(); ++it) if (keep(*it)) next.push_back(*it);
    if (next.empty()) return false;
    if (frame.use_count() != 1) frame = std::make_shared<Frame>(*frame);
    frame->choices = std::make_shared<const Choices>(std::move(next));
    return true;
}

enum class NumPhase { Sign, Zero, Whole, Dot, Decimal, E, ESign, EDigits };
bool complete(NumPhase n) {
    return n == NumPhase::Zero || n == NumPhase::Whole || n == NumPhase::Decimal || n == NumPhase::EDigits;
}
bool number_step(NumPhase& state, unsigned char c) {
    switch (state) {
    case NumPhase::Sign:
        if (!digit(c)) return false;
        state = c == '0' ? NumPhase::Zero : NumPhase::Whole;
        return true;
    case NumPhase::Whole: case NumPhase::Decimal:
        if (digit(c)) return true;
        [[fallthrough]];
    case NumPhase::Zero:
        if (c == '.' && state != NumPhase::Decimal) state = NumPhase::Dot;
        else if (c == 'e' || c == 'E') state = NumPhase::E;
        else return false;
        return true;
    case NumPhase::Dot:
        if (!digit(c)) return false;
        state = NumPhase::Decimal;
        return true;
    case NumPhase::E:
        if (c == '+' || c == '-') { state = NumPhase::ESign; return true; }
        [[fallthrough]];
    case NumPhase::ESign: case NumPhase::EDigits:
        if (!digit(c)) return false;
        state = NumPhase::EDigits;
        return true;
    }
    return false;
}
bool exponent_prefix(std::string_view prefix, std::string_view target, std::size_t left) {
    if (prefix.empty()) return target.size() <= left;
    const bool negative = prefix.starts_with('-');
    if (negative || prefix.starts_with('+')) prefix.remove_prefix(1);
    if (target != "0" && negative != target.starts_with('-')) return false;
    if (negative && target.starts_with('-')) target.remove_prefix(1);
    if (target == "0") return without_zeros(prefix).empty() && (!prefix.empty() || left);
    prefix = without_zeros(prefix);
    return target.starts_with(prefix) && target.size() - prefix.size() <= left;
}
bool number_prefix(std::string_view word, NumPhase phase, unsigned types, const Decimal* exact) {
    const auto left = number_limit - word.size();
    if (!left && !complete(phase)) return false;
    if (!exact && (types & Fraction)) return true;
    const auto e = word.find_first_of("eE");
    auto m = mantissa(word.substr(0, e));
    if (exact && !exact->digits.empty() && m.negative != exact->negative) return false;
    if (e != word.npos) {
        const auto tail = word.substr(e + 1);
        if (m.digits.empty()) return !exact || exact->digits.empty();
        const int threshold = m.fraction - strip_trailing(m);
        if (exact) return m.digits == exact->digits && exponent_prefix(tail, exponent(exact->power, threshold), left);
        // Appending exponent digits can only increase the magnitude. With a positive exponent,
        // a still-incomplete integer can grow enough unless the number budget is exhausted.
        if (tail.starts_with('-') || !left) {
            const auto power = exponent(tail, -threshold);
            return !power.starts_with('-');
        }
        if (!exponent(tail, -threshold).starts_with('-')) return true;
        std::string largest(tail);
        largest.append(left, '9');
        return !exponent(largest, -threshold).starts_with('-');
    }
    if (!exact) {
        if (m.digits.empty()) return true;
        const int threshold = m.fraction - strip_trailing(m);
        if (complete(phase) && threshold <= 0) return true;
        const auto need = std::to_string(std::max(threshold, 1)).size() + 1;
        return left >= need + (phase == NumPhase::Dot ? 1 : 0);
    }
    if (exact->digits.empty()) return m.digits.empty();
    if (m.digits.size() > exact->digits.size() &&
        (!m.digits.starts_with(exact->digits) || !without_zeros(std::string_view(m.digits).substr(exact->digits.size())).empty()))
        return false;
    const auto common = std::min(m.digits.size(), exact->digits.size());
    if (m.digits.compare(0, common, exact->digits, 0, common) != 0) return false;
    // Finish the significant digits, then use an exponent if the decimal point
    // implied by the prefix does not already put the number in the right place.
    std::size_t need = exact->digits.size() - common;
    if (m.digits.empty() && phase == NumPhase::Zero) {
        m.fraction = static_cast<int>(need);
        ++need;
    }
    if (phase == NumPhase::Dot && !need) ++need;
    if (phase == NumPhase::Dot || phase == NumPhase::Decimal)
        m.fraction += static_cast<int>(need);
    if (!need && complete(phase) && decimal(word) == *exact) return true;
    const int trailing = static_cast<int>(m.digits.size() - common) + (phase == NumPhase::Dot && common == exact->digits.size());
    const auto power = exponent(exact->power, m.fraction - trailing);
    if (need <= left && (power == "0" || need + 1 + power.size() <= left)) return true;
    // An integer can also be written by extending its whole part with zeroes.
    if (phase == NumPhase::Whole || phase == NumPhase::Sign) {
        if (!power.starts_with('-') && power.size() <= 4)
            return need + static_cast<unsigned>(std::stoi(power)) <= left;
    }
    return false;
}

enum class Lex { None, Key, String, Number, Literal };
enum class Escape { Plain, Slash, Hex, LowSlash, LowU, LowHex };
struct Scalar {
    Escape mode = Escape::Plain;
    unsigned left = 0, utf8 = 0;
    char32_t code = 0, high = 0, minimum = 0;

    // Returns false for an invalid byte. An emitted scalar is always complete.
    bool push(unsigned char c, std::optional<char32_t>& out) {
        if (utf8) {
            if ((c & 0xc0) != 0x80) return false;
            code = (code << 6) | (c & 63);
            --utf8;
            const auto lo = code << (6 * utf8);
            const auto hi = lo + (char32_t{1} << (6 * utf8)) - 1;
            if (hi < minimum || lo > 0x10ffff || (lo >= 0xd800 && hi <= 0xdfff)) return false;
            if (!utf8) out = code;
            return true;
        }
        switch (mode) {
        case Escape::Plain:
            if (c == '\\') { mode = Escape::Slash; return true; }
            if (c < 0x20) return false;
            if (c < 0x80) { out = c; return true; }
            if (c >= 0xc2 && c <= 0xdf) { utf8 = 1; code = c & 31; minimum = 0x80; }
            else if (c >= 0xe0 && c <= 0xef) { utf8 = 2; code = c & 15; minimum = 0x800; }
            else if (c >= 0xf0 && c <= 0xf4) { utf8 = 3; code = c & 7; minimum = 0x10000; }
            else return false;
            return true;
        case Escape::Slash:
            mode = Escape::Plain;
            switch (c) {
            case '"': case '\\': case '/': out = c; break;
            case 'b': out = '\b'; break;
            case 'f': out = '\f'; break;
            case 'n': out = '\n'; break;
            case 'r': out = '\r'; break;
            case 't': out = '\t'; break;
            case 'u': mode = Escape::Hex; left = 4; code = 0; break;
            default: return false;
            }
            return true;
        case Escape::LowSlash:
            if (c != '\\') return false;
            mode = Escape::LowU;
            return true;
        case Escape::LowU:
            if (c != 'u') return false;
            mode = Escape::LowHex;
            left = 4;
            code = 0;
            return true;
        case Escape::Hex: case Escape::LowHex:
            if (hex(c) < 0) return false;
            code = (code << 4) | hex(c);
            --left;
            const auto lo = code << (4 * left);
            const auto hi = lo + (char32_t{1} << (4 * left)) - 1;
            if (mode == Escape::LowHex) {
                if (hi < 0xdc00 || lo > 0xdfff) return false;
                if (!left) out = 0x10000 + ((high - 0xd800) << 10) + code - 0xdc00;
            } else {
                if (lo >= 0xdc00 && hi <= 0xdfff) return false;
                if (!left && code >= 0xd800 && code <= 0xdbff) {
                    high = code;
                    mode = Escape::LowSlash;
                    return true;
                }
                if (!left) out = code;
            }
            if (!left) mode = Escape::Plain;
            return true;
        }
        return false;
    }

    bool idle() const { return mode == Escape::Plain && !utf8; }
    bool matches(char32_t next) const {
        if (utf8) return next >= minimum && (next >> (6 * utf8)) == code;
        if (mode == Escape::Hex) {
            const auto unit = next < 0x10000 ? next : 0xd800 + ((next - 0x10000) >> 10);
            return (unit >> (4 * left)) == code;
        }
        if (mode == Escape::LowSlash || mode == Escape::LowU || mode == Escape::LowHex) {
            if (next < 0x10000 || high != 0xd800 + ((next - 0x10000) >> 10)) return false;
            return mode != Escape::LowHex || ((0xdc00 + ((next - 0x10000) & 1023)) >> (4 * left)) == code;
        }
        return true;
    }
};
} // namespace

struct JsonDecodeState::Cursor {
    struct Markers { std::string opener, closer, answer, reopen, end; };
    std::shared_ptr<const JsonGrammar> grammar;
    std::shared_ptr<Frame> frame;
    std::shared_ptr<const Markers> markers;
    std::string framing;
    ReasoningStart mode;
    Lex lex = Lex::None;
    NumPhase number{};
    Scalar scalar;
    std::string word;
    std::string_view literal;
    std::size_t bytes = 0, matched = 0;
    unsigned spaces = 0;
    bool done = false, track = false;

    Cursor(std::shared_ptr<const JsonGrammar> g, ReplyEnvelope envelope)
        : grammar(std::move(g)), frame(std::make_shared<Frame>()), mode(envelope.reasoning) {
        if ((mode != ReasoningStart::Final && envelope.closer.empty()) ||
            (mode == ReasoningStart::Optional && envelope.opener.empty()))
            throw std::invalid_argument("structured reasoning requires its framing markers");
        if (mode != ReasoningStart::Final)
            markers = std::make_shared<const Markers>(Markers{
                std::string(envelope.opener), std::string(envelope.closer), std::string(envelope.answer),
                std::string(envelope.reopen), std::string(envelope.end)});
        Choices choices;
        append(choices, grammar->root, depth_limit, 0);
        frame->choices = std::make_shared<const Choices>(std::move(choices));
    }

    Frame& edit() {
        if (frame.use_count() != 1) frame = std::make_shared<Frame>(*frame);
        return *frame;
    }
    void append(Choices& into, Id plan, unsigned depth, std::size_t parent) const {
        for (const auto& s : grammar->plans[plan])
            if (s.productive[depth]) {
                if (into.size() == 16384) throw std::runtime_error("structured JSON runtime alternative budget exceeded");
                into.push_back({&s, parent});
            }
    }
    bool available(Id plan) const {
        return frame->remaining && grammar->productive(plan, frame->remaining - 1);
    }
    bool choose(unsigned type) {
        return retain(frame, [&](const Choice& c) { return (c.shape->productive[frame->remaining] & type) != 0; });
    }
    bool close_value() {
        lex = Lex::None;
        if (!frame->parent) { done = true; return true; }
        const auto choices = frame->choices;
        frame = std::make_shared<Frame>(*frame->parent);
        auto it = choices->begin();
        std::size_t i = 0;
        retain(frame, [&](const Choice&) {
            while (it != choices->end() && it->parent < i) ++it;
            const auto index = i++;
            return it != choices->end() && it->parent == index;
        });
        ++frame->count;
        frame->phase = Phase::After;
        return true;
    }
    bool satisfied(const Shape& s) const {
        if (frame->type == Array) return frame->count >= s.min_items;
        return std::ranges::all_of(s.required, [&](const auto& key) { return frame->seen(key); });
    }
    bool key_possible(const Shape& s, bool end) const {
        const auto left = count_limit - frame->count;
        const bool required_only = s.required.size() >= left && std::ranges::count_if(s.required, [&](const auto& name) {
            return !frame->seen(name);
        }) >= left;
        if (end || word.size() == key_limit)
            return scalar.idle() && !frame->seen(word) && available(property(s, word)) &&
                   (!required_only || s.required.contains(word));
        if (!required_only && available(s.extra)) return true;
        for (auto it = s.properties.lower_bound(word); it != s.properties.end() && it->first.starts_with(word); ++it)
            if ((!required_only || s.required.contains(it->first)) &&
                !frame->seen(it->first) && available(it->second) && string_prefix(it->first)) return true;
        return false;
    }
    bool string_prefix(std::string_view target) const {
        if (!target.starts_with(word)) return false;
        if (scalar.idle()) return true;
        const auto rune = tokenizer_detail::read_utf8(target.substr(word.size()));
        return rune.width && scalar.matches(rune.value);
    }
    bool string_step(unsigned char c) {
        const bool key = lex == Lex::Key;
        if (scalar.idle() && c == '"') {
            if (!retain(frame, [&](const Choice& choice) {
                if (key) return key_possible(*choice.shape, true);
                const auto* exact = std::get_if<std::string>(&choice.shape->exact);
                return !exact || matched == exact->size();
            })) return false;
            if (!key) return close_value();
            auto& f = edit();
            f.keys = std::make_shared<const Key>(Key{std::move(word), f.keys});
            f.phase = Phase::Colon;
            lex = Lex::None;
            return true;
        }
        std::optional<char32_t> rune;
        if (!scalar.push(c, rune)) return false;
        if (rune && key) word += tokenizer_detail::utf8(*rune);
        if (key && word.size() > key_limit) return false;
        if (!track) return true;
        const bool viable = retain(frame, [&](const Choice& choice) {
            if (key) return key_possible(*choice.shape, false);
            const auto* exact = std::get_if<std::string>(&choice.shape->exact);
            if (!exact) return true;
            const auto expected = tokenizer_detail::read_utf8(std::string_view(*exact).substr(matched));
            return expected.width && (rune ? *rune == expected.value : scalar.matches(expected.value));
        });
        if (!key && rune) matched += tokenizer_detail::utf8(*rune).size();
        return viable;
    }
    void start_string(Lex kind) {
        lex = kind;
        track = kind == Lex::Key || std::ranges::any_of(*frame->choices, [](const Choice& c) {
            return std::holds_alternative<std::string>(c.shape->exact);
        });
        scalar = {};
        matched = 0;
        word.clear();
    }
    bool numeric_prefix() {
        return retain(frame, [&](const Choice& c) {
            return number_prefix(word, number, c.shape->types, std::get_if<Decimal>(&c.shape->exact));
        });
    }
    static bool numeric_match(const Shape& s, const Decimal& value) {
        if (!(s.types & (value.integral() ? Integer : Fraction))) return false;
        const auto* exact = std::get_if<Decimal>(&s.exact);
        return !exact || *exact == value;
    }
    bool start_value(unsigned char c) {
        unsigned type;
        switch (c) {
        case '{': type = Object; break;
        case '[': type = Array; break;
        case '"': type = String; break;
        case 't': type = True; literal = "rue"; break;
        case 'f': type = False; literal = "alse"; break;
        case 'n': type = Null; literal = "ull"; break;
        default:
            if (c != '-' && !digit(c)) return false;
            type = Number;
        }
        if (!choose(type)) return false;
        if (type == Object || type == Array) {
            auto& f = edit();
            f.type = type;
            f.phase = Phase::First;
        } else if (type == String) start_string(Lex::String);
        else if (type == Number) {
            lex = Lex::Number;
            word.assign(1, static_cast<char>(c));
            number = c == '-' ? NumPhase::Sign : c == '0' ? NumPhase::Zero : NumPhase::Whole;
            return numeric_prefix();
        } else lex = Lex::Literal;
        return true;
    }
    bool child(unsigned char c) {
        if (!frame->remaining) return false;
        Choices choices;
        for (std::size_t i = 0; i < frame->choices->size(); ++i) {
            const auto& s = *(*frame->choices)[i].shape;
            if (frame->type == Array && frame->count >= s.max_items) continue;
            append(choices, frame->type == Array ? item(s, frame->count) : property(s, frame->keys->name),
                   frame->remaining - 1, i);
        }
        if (choices.empty()) return false;
        auto nested = std::make_shared<Frame>();
        nested->remaining = frame->remaining - 1;
        nested->parent = frame;
        nested->choices = std::make_shared<const Choices>(std::move(choices));
        frame = std::move(nested);
        return start_value(c);
    }
    bool more_members() const {
        if (frame->count >= count_limit || !frame->remaining) return false;
        return std::ranges::any_of(*frame->choices, [&](const Choice& c) {
            const auto& s = *c.shape;
            if (frame->type == Array) return frame->count < s.max_items && available(item(s, frame->count));
            if (available(s.extra)) return true;
            return std::ranges::any_of(s.properties, [&](const auto& p) {
                return !frame->seen(p.first) && available(p.second);
            });
        });
    }
    bool parse(unsigned char c) {
        if (lex == Lex::Key || lex == Lex::String) return string_step(c);
        if (lex == Lex::Literal) {
            if (c != literal.front()) return false;
            literal.remove_prefix(1);
            return !literal.empty() || close_value();
        }
        if (lex == Lex::Number) {
            if (number_step(number, c)) {
                if (word.size() == number_limit) return false;
                word += static_cast<char>(c);
                return numeric_prefix();
            }
            if (!complete(number) || (!space(c) && c != ',' && c != '}' && c != ']')) return false;
            const auto value = decimal(word);
            if (!retain(frame, [&](const Choice& choice) { return numeric_match(*choice.shape, value); })) return false;
            close_value();
        }
        if (space(c)) return ++spaces <= space_limit;
        spaces = 0;
        if (done) return false;
        const auto closing = frame->type == Object ? '}' : ']';
        switch (frame->phase) {
        case Phase::Value: return start_value(c);
        case Phase::First: case Phase::After:
            if (c == closing)
                return retain(frame, [&](const Choice& choice) { return satisfied(*choice.shape); }) && close_value();
            if (frame->phase == Phase::After) {
                if (c != ',' || !more_members()) return false;
                edit().phase = Phase::Next;
                return true;
            }
            [[fallthrough]];
        case Phase::Next:
            if (frame->type == Array) return child(c);
            if (c != '"' || !more_members()) return false;
            start_string(Lex::Key);
            return retain(frame, [&](const Choice& choice) { return key_possible(*choice.shape, false); });
        case Phase::Colon:
            if (c != ':') return false;
            edit().phase = Phase::Value;
            return true;
        }
        return false;
    }

    bool final_byte(char c, ReplyChunks* chunks) {
        // An object waiting for its value uses the same phase as the root.
        if (bytes >= output_limit) return false;
        // Blanks between a thought and the value belong to neither.
        const bool blank = space(c) && !frame->parent && !frame->type && lex == Lex::None && !done;
        if (lex == Lex::None && !done && frame->type == Object && frame->phase == Phase::Value && !space(c)) {
            spaces = 0;
            if (!child(c)) return false;
        } else if (!parse(static_cast<unsigned char>(c))) return false;
        ++bytes;
        if (chunks && !blank) chunks->content += c;
        return true;
    }
    // The same for replies whose segments carry headers: anything but a known header is refused.
    bool push_segment(ReplyChunks* chunks) {
        const auto& m = *markers;
        const auto enter = [&](ReasoningStart next) {
            framing.clear();
            mode = next;
            return true;
        };
        if (mode == ReasoningStart::Optional) {
            if (framing == m.opener) return enter(ReasoningStart::Open);
            if (framing == m.answer) return enter(ReasoningStart::Final);
            return m.opener.starts_with(framing) || m.answer.starts_with(framing);
        }
        if (framing == m.closer) return enter(ReasoningStart::Final);
        if (framing == m.reopen) {
            if (chunks) chunks->reasoning += "\n\n";
            return enter(ReasoningStart::Open);
        }
        const auto viable = [&](std::string_view tail) { return m.closer.starts_with(tail) || m.reopen.starts_with(tail); };
        if (viable(framing)) return true;
        if (framing.starts_with(m.end)) return false;
        std::size_t emitted = 0;
        while (!viable(std::string_view(framing).substr(emitted))) ++emitted;
        if (chunks) chunks->reasoning.append(framing, 0, emitted);
        framing.erase(0, emitted);
        return true;
    }
    bool push(char c, ReplyChunks* chunks) {
        if (mode == ReasoningStart::Final) return final_byte(c, chunks);
        framing += c;
        if (!markers->answer.empty()) return push_segment(chunks);
        if (mode == ReasoningStart::Optional) {
            const auto pos = framing.find_first_not_of(" \t\r\n");
            const auto marker = pos == framing.npos ? std::string_view{} : std::string_view(framing).substr(pos);
            if (marker == markers->opener) {
                framing.clear();
                mode = ReasoningStart::Open;
            } else if (!std::string_view(markers->opener).starts_with(marker) || framing.size() > 256) {
                mode = ReasoningStart::Final;
                for (char b : framing) if (!final_byte(b, chunks)) return false;
                framing.clear();
            }
        } else {
            std::size_t emitted = 0;
            while (!std::string_view(markers->closer).starts_with(std::string_view(framing).substr(emitted))) ++emitted;
            if (chunks) chunks->reasoning.append(framing, 0, emitted);
            framing.erase(0, emitted);
            if (framing == markers->closer) {
                framing.clear();
                mode = ReasoningStart::Final;
            }
        }
        return true;
    }
    bool can_finish() const {
        if (mode != ReasoningStart::Final) return false;
        if (done) return true;
        if (frame->parent || lex != Lex::Number || !complete(number)) return false;
        const auto value = decimal(word);
        return std::ranges::any_of(*frame->choices, [&](const Choice& c) { return numeric_match(*c.shape, value); });
    }
};

JsonDecodeState::JsonDecodeState(std::shared_ptr<const JsonGrammar> grammar, ReplyEnvelope reply)
    : cursor_(std::make_shared<Cursor>(std::move(grammar), reply)) {}
bool JsonDecodeState::advance(std::string_view bytes, ReplyChunks* out) {
    auto next = std::make_shared<Cursor>(*cursor_);
    ReplyChunks staged;
    for (char c : bytes) if (!next->push(c, out ? &staged : nullptr)) return false;
    cursor_ = std::move(next);
    if (out) {
        out->content += staged.content;
        out->reasoning += staged.reasoning;
    }
    return true;
}
bool JsonDecodeState::can_finish() const { return cursor_->can_finish(); }
bool JsonDecodeState::sealed() const { return cursor_->done; }
bool JsonDecodeState::in_final() const { return cursor_->mode == ReasoningStart::Final; }
std::string JsonDecodeState::finish_reasoning() const {
    const auto& c = *cursor_;
    if (c.mode != ReasoningStart::Open || (!c.markers->end.empty() && c.framing.starts_with(c.markers->end))) return {};
    return c.framing;
}

struct JsonTokenIndex::Data {
    struct Edge {
        Id child{}, sibling{}, begin{}, end{};
        char byte{};
    };
    std::vector<Edge> trie{1};
    std::vector<Id> offsets;
    std::vector<std::int32_t> ids;
    std::vector<Kind> kinds;
    std::string pieces;
    std::string_view piece(std::int32_t id) const {
        const auto i = static_cast<std::size_t>(id);
        return std::string_view(pieces).substr(offsets[i], offsets[i + 1] - offsets[i]);
    }

    void check_size() const {
        constexpr auto budget = 32u << 20;
        if (pieces.capacity() + trie.capacity() * sizeof(Edge) + offsets.capacity() * sizeof(Id) +
            ids.capacity() * sizeof(std::int32_t) + kinds.capacity() * sizeof(Kind) > budget)
            throw std::runtime_error("structured JSON tokenizer index exceeds 32 MiB");
    }
};

JsonTokenIndex::JsonTokenIndex(const Tokenizer& tokenizer) {
    auto data = std::make_unique<Data>();
    const auto vocab = tokenizer.vocab_size();
    if (vocab > (1u << 20)) throw std::runtime_error("structured JSON vocabulary exceeds 1048576 IDs");
    data->offsets.reserve(vocab + 1);
    data->ids.reserve(vocab);
    data->kinds.reserve(vocab);
    for (std::int32_t id = 0; static_cast<std::size_t>(id) < vocab; ++id) {
        const auto piece = tokenizer.decode_token(id);
        data->offsets.push_back(static_cast<Id>(data->pieces.size()));
        data->pieces += piece;
        const auto eog = tokenizer.eog_ids();
        auto kind = std::binary_search(eog.begin(), eog.end(), id) ? Kind::End
                   : tokenizer.is_control(id) || piece.empty() ? Kind::Hidden : Kind::Text;
        data->kinds.push_back(kind);
        if (!piece.empty()) data->ids.push_back(id);
        data->check_size();
    }
    data->offsets.push_back(static_cast<Id>(data->pieces.size()));
    std::ranges::sort(data->ids, [&](auto a, auto b) { return data->piece(a) < data->piece(b); });
    Ids path{0};
    std::string_view previous;
    for (Id i = 0; i < data->ids.size(); ++i) {
        const auto bytes = data->piece(data->ids[i]);
        const auto common = std::mismatch(previous.begin(), previous.end(), bytes.begin(), bytes.end());
        path.resize(static_cast<std::size_t>(common.first - previous.begin()) + 1);
        for (char c : bytes.substr(path.size() - 1)) {
            const auto parent = path.back();
            const auto edge = static_cast<Id>(data->trie.size());
            data->trie.push_back({0, data->trie[parent].child, 0, 0, c});
            data->trie[parent].child = edge;
            path.push_back(edge);
            data->check_size();
        }
        auto& leaf = data->trie[path.back()];
        if (leaf.end == 0) leaf.begin = i;
        leaf.end = i + 1;
        previous = bytes;
    }
    data_ = std::move(data);
}

JsonTokenIndex::~JsonTokenIndex() = default;
std::string_view JsonTokenIndex::piece(std::int32_t id) const { return data_->piece(id); }
std::vector<JsonTokenIndex::Kind> JsonTokenIndex::classify(std::span<const std::int32_t> visible,
                                                          std::span<const std::int32_t> stop,
                                                          std::span<const std::int32_t> closing) const {
    auto kinds = data_->kinds;
    const auto valid = [&](auto id) { return id >= 0 && static_cast<std::size_t>(id) < kinds.size(); };
    for (auto id : visible) {
        if (!valid(id) || piece(id).empty()) continue;
        if (kinds[id] == Kind::End) kinds[id] = Kind::FramingEnd;
        else if (kinds[id] == Kind::Hidden) kinds[id] = Kind::Framing;
    }
    for (auto id : closing) if (valid(id) && !piece(id).empty()) kinds[id] = Kind::FramingEnd;
    for (auto id : stop) if (valid(id)) kinds[id] = Kind::End;
    return kinds;
}

std::vector<std::int32_t> JsonTokenIndex::allowed(const JsonDecodeState& state, std::span<const Kind> kinds) const {
    std::vector<std::uint64_t> mask((kinds.size() + 63) / 64);
    const auto allow = [&](std::size_t id) { mask[id / 64] |= std::uint64_t{1} << (id % 64); };
    if (state.can_finish())
        for (std::size_t i = 0; i < kinds.size(); ++i)
            if (kinds[i] == Kind::End || kinds[i] == Kind::FramingEnd) allow(i);
    struct Visit { Id edge; JsonDecodeState::Cursor cursor; };
    std::vector<Visit> stack{{data_->trie.front().child, *state.cursor_}};
    const bool framing = stack.front().cursor.mode != ReasoningStart::Final;
    while (!stack.empty()) {
        auto& visit = stack.back();
        if (!visit.edge) { stack.pop_back(); continue; }
        const auto& edge = data_->trie[visit.edge];
        auto next = visit.cursor;
        visit.edge = edge.sibling;
        if (!visit.edge) stack.pop_back();
        if (!next.push(edge.byte, nullptr)) continue;
        for (Id i = edge.begin; i < edge.end; ++i) {
            const auto id = data_->ids[i];
            if (kinds[id] == Kind::Text || (framing && (kinds[id] == Kind::Framing || kinds[id] == Kind::FramingEnd)))
                allow(id);
        }
        if (edge.child) {
            if (stack.size() == 512) throw std::runtime_error("structured JSON token trie traversal exceeds 512 pending branches");
            stack.push_back({edge.child, std::move(next)});
        }
    }
    std::vector<std::int32_t> ids;
    for (std::size_t i = 0; i < mask.size(); ++i)
        for (auto word = mask[i]; word; word &= word - 1)
            ids.push_back(static_cast<std::int32_t>(i * 64 + std::countr_zero(word)));
    return ids;
}
} // namespace rdna4
