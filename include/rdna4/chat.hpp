#pragma once
#include <rdna4/json.hpp>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4 {
struct ToolCall {
    std::string id, name;
    std::string arguments; // A JSON object.
};
struct ChatMessage {
    std::string role, content;
    std::vector<ToolCall> calls; // Assistant messages.
    std::string name;            // Tool messages: the function that answered.
    std::optional<std::string> reasoning{}; // Assistant messages: thoughts sent apart from the content.
};

// How a model family writes calls and reasoning into its replies.
enum class ReplyStyle { Plain, Gemma, QwenXml, HermesJson, Mistral, Muse, DeepSeek, Inkling2 };
ReplyStyle reply_style(std::string_view gguf_template, std::string_view family);

// Tools are OpenAI function tools: {"type":"function","function":{"name":...,"description":...,"parameters":...}}.
// Tool messages follow the assistant message whose calls they answer.
// `effort` is the thinking effort from 0 to 0.99, 0.9 if absent (Inkling).
// `thinking` asks for a reply with or without thoughts where the template has that switch (Qwen3.5), instead of its default.
// Throws std::invalid_argument for a template without a known form for the request.
std::string format_chat(std::span<const ChatMessage> messages, std::string_view gguf_template,
                        std::string_view family, bool add_assistant = true, std::span<const json::Value> tools = {},
                        std::size_t* assistant_begin = nullptr, std::optional<double> effort = {},
                        std::optional<bool> thinking = {});
// The effort behind OpenAI's reasoning_effort (none, minimal, low, medium, high, xhigh, max). Throws std::invalid_argument.
double thinking_effort(std::string_view level);

// Text that opens a call, put after the prompt when the client demands one. Without a name the model picks it.
std::string call_opening(ReplyStyle style, std::string_view name);

// Splits a streamed reply into text, reasoning and finished calls. The markers of the style must arrive literally.
class ReplyParser {
public:
    struct Sink {
        std::function<void(std::string_view)> text, reasoning;
        std::function<void(ToolCall)> call; // Without an id.
    };
    // Without tools, calls stay part of the text.
    ReplyParser(ReplyStyle style, std::span<const json::Value> tools, Sink sink);
    // Special tokens of the style: `visible` ones belong into the text given to push(), `stop` ones end the reply.
    static std::vector<std::string_view> visible(ReplyStyle style, bool tools);
    static std::vector<std::string_view> stop(ReplyStyle style, bool tools);
    void push(std::string_view text);
    // The reply is over. An unfinished or unreadable call is passed on as text.
    void finish();
private:
    enum class State { Text, Reasoning, Call, Header };
    bool step(bool last);
    bool segment_step(bool last); // Inkling.
    void text(std::string_view piece);
    void flush_space();
    bool calls(std::string_view body);
    const json::Value* parameters(std::string_view function) const;
    bool gemma_calls(std::string_view body, std::vector<ToolCall>& out) const;
    bool xml_calls(std::string_view body, std::vector<ToolCall>& out) const;
    bool named_parameter_calls(std::string_view body, std::string_view prefix, std::vector<ToolCall>& out) const;

    ReplyStyle style_;
    std::span<const json::Value> tools_;
    Sink sink_;
    State state_ = State::Text;
    std::string pending_, space_, recipient_;
    bool called_ = false, trim_ = false;
    bool said_ = false, thought_ = false; // Whether text and reasoning have been passed on.
};
} // namespace rdna4
