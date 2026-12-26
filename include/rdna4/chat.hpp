#pragma once
#include <rdna4/json.hpp>
#include <functional>
#include <memory>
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
};

// How a model family writes calls and reasoning into its replies.
enum class ReplyStyle { Plain, Gemma, QwenXml, HermesJson, Mistral, Muse, DeepSeek };
ReplyStyle reply_style(std::string_view gguf_template, std::string_view family);

// Tools are OpenAI function tools: {"type":"function","function":{"name":...,"description":...,"parameters":...}}.
// Tool messages follow the assistant message whose calls they answer.
// Throws std::invalid_argument for a template without a known form for the request.
std::string format_chat(std::span<const ChatMessage> messages, std::string_view gguf_template,
                        std::string_view family, bool add_assistant = true, std::span<const json::Value> tools = {},
                        std::size_t* assistant_begin = nullptr);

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
};
} // namespace rdna4
