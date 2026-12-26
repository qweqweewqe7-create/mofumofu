#pragma once
#include <rdna4/chat.hpp>
#include <cstdint>

namespace rdna4 {
class Tokenizer;
class JsonGrammar;
class JsonTokenIndex;

class JsonSchemaError : public std::invalid_argument {
public:
    JsonSchemaError(std::string pointer, std::string message);
    const std::string& pointer() const noexcept { return pointer_; }
private:
    std::string pointer_;
};

std::string json_pointer_child(std::string_view path, std::string_view member);
std::shared_ptr<const JsonGrammar> compile_json_object();
std::shared_ptr<const JsonGrammar> compile_json_schema(const json::Value&, std::string_view pointer = "");

struct ReplyChunks {
    std::string content, reasoning;
};

enum class ReasoningStart { Final, Optional, Open };
struct ReplyEnvelope {
    ReasoningStart reasoning = ReasoningStart::Final;
    std::string_view opener, closer;
    // For replies made of segments that each carry a header (Inkling). `answer` opens the answer without a thought before
    // it, `reopen` closes one thought and opens the next, `end` is the token that ends a segment. If they are set, the
    // reply has to open with a header, and only another header may follow `end`.
    std::string_view answer, reopen, end;
};
ReplyEnvelope json_reply_envelope(ReplyStyle, std::string_view assistant_header);

// A transaction on raw bytes, including any reply framing. Copies share their grammar and frame stack.
class JsonDecodeState {
public:
    explicit JsonDecodeState(std::shared_ptr<const JsonGrammar>, ReplyEnvelope = {});
    bool advance(std::string_view bytes, ReplyChunks* = nullptr);
    bool can_finish() const;
    bool sealed() const;
    bool in_final() const;
    // Flush a pending reasoning prefix on length cutoff. Incomplete final UTF-8 is withheld.
    std::string finish_reasoning() const;
private:
    struct Cursor;
    std::shared_ptr<Cursor> cursor_;
    friend class JsonTokenIndex;
};

class JsonTokenIndex {
public:
    explicit JsonTokenIndex(const Tokenizer&);
    ~JsonTokenIndex();
    JsonTokenIndex(const JsonTokenIndex&) = delete;
    JsonTokenIndex& operator=(const JsonTokenIndex&) = delete;

    // Visible controls take precedence during framing. Explicit stops always take precedence.
    enum class Kind { Hidden, Text, Framing, End, FramingEnd };
    // `closing` tokens belong to the framing before the answer and end the reply after it.
    std::vector<Kind> classify(std::span<const std::int32_t> visible, std::span<const std::int32_t> stop,
                               std::span<const std::int32_t> closing = {}) const;
    std::vector<std::int32_t> allowed(const JsonDecodeState&, std::span<const Kind>) const;
    std::string_view piece(std::int32_t id) const;
private:
    struct Data;
    std::unique_ptr<const Data> data_;
};
} // namespace rdna4
