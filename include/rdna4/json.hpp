#pragma once
#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace rdna4::json {
struct Value;
struct Member;
using Array = std::vector<Value>;

// Keeps the members in the order they came: prompts repeat tool schemas and call arguments as the client or the
// model wrote them.
class Object {
public:
    using Iterator = std::vector<Member>::const_iterator;
    // Defined below, where Member is complete.
    Object();
    Object(std::initializer_list<Member> members);
    Object(const Object&);
    Object(Object&&) noexcept;
    Object& operator=(const Object&);
    Object& operator=(Object&&) noexcept;
    ~Object();
    Iterator begin() const;
    Iterator end() const;
    std::size_t size() const;
    bool empty() const;
    Iterator find(std::string_view key) const;
    bool contains(std::string_view key) const;
    const Value& at(std::string_view key) const; // Throws std::out_of_range.
    Value& operator[](std::string_view key); // Appends a null member for a new key.
    void add(std::string key, Value value);  // The caller vouches that the key is new.
private:
    std::vector<Member> members_;
};

// Keep the original spelling of numbers to round-trip full-width integers and exponents.
struct Number { std::string spelling; };
struct Value {
    using Array = json::Array;
    using Object = json::Object;
    using Storage = std::variant<std::nullptr_t, bool, Number, std::string, Array, Object>;
    Storage data = nullptr;

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool value) : data(value) {}
    Value(Number value) : data(std::move(value)) {}
    Value(std::string value) : data(std::move(value)) {}
    Value(std::string_view value) : data(std::string(value)) {}
    Value(const char* value) : Value(std::string_view(value)) {}
    Value(Array value) : data(std::move(value)) {}
    Value(Object value) : data(std::move(value)) {}

    template<class T> const T* get_if() const { return std::get_if<T>(&data); }
};
struct Member {
    std::string first;
    Value second;
};

inline Object::Object() = default;
inline Object::Object(std::initializer_list<Member> members) : members_(members) {}
inline Object::Object(const Object&) = default;
inline Object::Object(Object&&) noexcept = default;
inline Object& Object::operator=(const Object&) = default;
inline Object& Object::operator=(Object&&) noexcept = default;
inline Object::~Object() = default;
inline Object::Iterator Object::begin() const { return members_.begin(); }
inline Object::Iterator Object::end() const { return members_.end(); }
inline std::size_t Object::size() const { return members_.size(); }
inline bool Object::empty() const { return members_.empty(); }
inline Object::Iterator Object::find(std::string_view key) const {
    return std::ranges::find(members_, key, &Member::first);
}
inline const Value& Object::at(std::string_view key) const {
    const auto it = find(key);
    if (it == end()) throw std::out_of_range("no JSON member " + std::string(key));
    return it->second;
}
inline bool Object::contains(std::string_view key) const { return find(key) != end(); }
inline Value& Object::operator[](std::string_view key) {
    const auto it = std::ranges::find(members_, key, &Member::first);
    if (it != members_.end()) return it->second;
    members_.push_back({std::string(key), {}});
    return members_.back().second;
}
inline void Object::add(std::string key, Value value) { members_.push_back({std::move(key), std::move(value)}); }

// Throws std::invalid_argument.
Value parse(std::string_view text);
// Spaced: a blank after every comma and colon, the form chat templates write.
std::string serialize(const Value& value, bool spaced = false);

// The member's value; null when `value` is no object or lacks the key.
inline const Value* member(const Value* value, std::string_view key) {
    const auto* object = value ? value->get_if<Object>() : nullptr;
    if (!object) return nullptr;
    const auto it = object->find(key);
    return it == object->end() ? nullptr : &it->second;
}
inline const std::string* string_member(const Value* value, std::string_view key) {
    const auto* found = member(value, key);
    return found ? found->get_if<std::string>() : nullptr;
}
} // namespace rdna4::json
