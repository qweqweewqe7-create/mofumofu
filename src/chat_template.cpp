#include <rdna4/tokenizer.hpp>
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace rdna4 {
namespace {
enum class Template { Gemma, Gemma4, ChatML, Llama3, DeepSeek, Mistral, Mistral15, Muse, Inkling2 };

std::optional<Template> find_template(std::string_view jinja, std::string_view family) {
    const auto has = [&](std::string_view marker) { return jinja.find(marker) != jinja.npos; };
    if (has("<|message_model|>") && has("<|content_text|>")) return Template::Inkling2;
    if (has("<|turn>")) return Template::Gemma4;
    if (has("<start_of_turn>")) return Template::Gemma;
    if (has("<|im_start|>")) return Template::ChatML;
    if (has("<|start_header_id|>")) return Template::Llama3;
    if (has("<｜User｜>") || has("<｜Assistant｜>")) return Template::DeepSeek;
    if (has("<|start|>") && has("<|message|>")) return Template::Muse;
    if (has("[INST]")) return has("[MODEL_SETTINGS]") ? Template::Mistral15 : Template::Mistral;
    if (family.starts_with("inkling")) return Template::Inkling2;
    if (family.starts_with("gemma")) return Template::Gemma;
    if (family.starts_with("deepseek")) return Template::DeepSeek;
    if (family.starts_with("qwen") || family == "qfn") return Template::ChatML;
    if (family.starts_with("llama")) return Template::Llama3;
    if (family.starts_with("mistral") || family.starts_with("nemochonk") || family.starts_with("muse"))
        return Template::Mistral;
    return {};
}

Template select(std::string_view jinja, std::string_view family) {
    if (const auto found = find_template(jinja, family)) return *found;
    throw std::invalid_argument("unsupported chat template; use --no-chat-template for raw text");
}

std::string_view trim(std::string_view text) {
    constexpr std::string_view whitespace = " \t\r\n";
    const auto first = text.find_first_not_of(whitespace);
    return first == text.npos ? std::string_view{} : text.substr(first, text.find_last_not_of(whitespace) - first + 1);
}
using json::Object;
using json::Value;

std::string lower(std::string_view text) {
    std::string out(text);
    for (auto& c : out) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return out;
}

std::string upper(std::string_view text) {
    std::string out(text);
    for (auto& c : out) if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
    return out;
}

const Object& object_of(const Value* value) {
    static const Object none;
    const auto* object = value ? value->get_if<Object>() : nullptr;
    return object ? *object : none;
}

const Value& function_of(const Value& tool) { return *json::member(&tool, "function"); }
const std::string& name_of(const Value& tool) { return *json::string_member(&function_of(tool), "name"); }

std::string description_of(const Value* schema) {
    const auto* text = json::string_member(schema, "description");
    return text ? *text : std::string{};
}

Value arguments_of(const ToolCall& call) {
    auto value = json::parse(call.arguments);
    if (!value.get_if<Object>()) throw std::invalid_argument("tool call arguments must hold a JSON object");
    return value;
}

// Strings as they are, everything else as JSON.
std::string plain(const Value& value) {
    const auto* text = value.get_if<std::string>();
    return text ? *text : json::serialize(value, true);
}

struct Conversation {
    std::string system; // The leading system messages.
    std::span<const ChatMessage> turns;
};
Conversation split_system(std::span<const ChatMessage> messages, std::string_view separator) {
    Conversation out;
    while (!messages.empty() && messages.front().role == "system") {
        if (!out.system.empty()) out.system += separator;
        out.system += trim(messages.front().content);
        messages = messages.subspan(1);
    }
    out.turns = messages;
    return out;
}

// The last message of the user, or turns.size().
std::size_t last_question(std::span<const ChatMessage> turns) {
    for (auto i = turns.size(); i--;)
        if (turns[i].role == "user") return i;
    return turns.size();
}

// Gemma writes schemas and arguments in a notation of its own: bare keys, strings between <|"|> marks.
constexpr std::string_view gemma_quote = "<|\"|>";

std::string gemma_string(std::string_view text) {
    return std::string(gemma_quote).append(text).append(gemma_quote);
}

std::vector<const json::Member*> by_key(const Object& object) {
    std::vector<const json::Member*> out;
    for (const auto& member : object) out.push_back(&member);
    std::ranges::stable_sort(out, {}, [](const json::Member* m) { return lower(m->first); });
    return out;
}

std::string gemma_value(const Value& value) {
    if (const auto* text = value.get_if<std::string>()) return gemma_string(*text);
    std::string out;
    if (const auto* list = value.get_if<json::Array>()) {
        for (const auto& item : *list) out += (out.empty() ? "" : ",") + gemma_value(item);
        return "[" + out + "]";
    }
    if (const auto* object = value.get_if<Object>()) {
        for (const auto* member : by_key(*object))
            out += (out.empty() ? "" : ",") + member->first + ":" + gemma_value(member->second);
        return "{" + out + "}";
    }
    return json::serialize(value);
}

// The first type a schema allows besides null, looked up through anyOf and oneOf.
const Value* typed_schema(const Value& schema, bool& nullable) {
    for (const auto* key : {"anyOf", "oneOf"}) {
        const auto* list = json::member(&schema, key);
        const auto* options = list ? list->get_if<json::Array>() : nullptr;
        if (!options || json::member(&schema, "type")) continue;
        const Value* found = nullptr;
        for (const auto& option : *options) {
            const auto* type = json::string_member(&option, "type");
            if (type && *type == "null") nullable = true;
            else if (!found) found = &option;
        }
        if (found) return typed_schema(*found, nullable);
    }
    return &schema;
}

std::string gemma_type(const Value& schema, bool& nullable) {
    const auto* type = json::member(&schema, "type");
    if (!type) return json::member(&schema, "properties") ? "OBJECT" : "STRING";
    if (const auto* text = type->get_if<std::string>()) return upper(*text);
    std::string out;
    if (const auto* list = type->get_if<json::Array>())
        for (const auto& item : *list) {
            const auto* text = item.get_if<std::string>();
            if (text && *text == "null") nullable = true;
            else if (text && out.empty()) out = upper(*text);
        }
    return out.empty() ? "STRING" : out;
}

std::string gemma_required(const Value& schema) {
    const auto* required = json::member(&schema, "required");
    const auto* list = required ? required->get_if<json::Array>() : nullptr;
    return list && !list->empty() ? "required:" + gemma_value(*required) : std::string{};
}

std::string gemma_properties(const Object& properties);

// The fields of one schema, without its braces.
std::string gemma_schema(const Value& declared) {
    bool nullable = false;
    const auto& schema = *typed_schema(declared, nullable);
    const auto type = gemma_type(schema, nullable);
    std::string out;
    const auto add = [&](std::string_view field) {
        if (field.empty()) return;
        if (!out.empty()) out += ',';
        out += field;
    };
    auto description = description_of(&declared);
    if (description.empty()) description = description_of(&schema);
    if (!description.empty()) add("description:" + gemma_string(description));
    if (const auto* choices = json::member(&schema, "enum"); choices && choices->get_if<json::Array>())
        add("enum:" + gemma_value(*choices));
    if (type == "ARRAY") {
        if (const auto* items = json::member(&schema, "items"); !object_of(items).empty())
            add("items:{" + gemma_schema(*items) + "}");
    }
    if (nullable) add("nullable:true");
    if (type == "OBJECT") {
        add("properties:{" + gemma_properties(object_of(json::member(&schema, "properties"))) + "}");
        add(gemma_required(schema));
    }
    add("type:" + gemma_string(type));
    return out;
}

std::string gemma_properties(const Object& properties) {
    std::string out;
    for (const auto* member : by_key(properties))
        out += (out.empty() ? "" : ",") + member->first + ":{" + gemma_schema(member->second) + "}";
    return out;
}

std::string gemma_tools_chat(std::span<const ChatMessage> messages, std::span<const Value> tools, std::string_view jinja,
                             bool add_assistant, bool thinking, std::size_t* assistant_begin) {
    const auto [system, turns] = split_system(messages, "\n\n");
    std::string out = "<bos>";
    if (!system.empty() || !tools.empty() || thinking) {
        out += "<|turn>system\n" + std::string(thinking ? "<|think|>\n" : "") + system;
        for (const auto& tool : tools) {
            const auto& function = function_of(tool);
            out += "<|tool>declaration:" + name_of(tool) + "{description:" + gemma_string(description_of(&function));
            const auto* parameters = json::member(&function, "parameters");
            if (!object_of(parameters).empty()) {
                out += ",parameters:{";
                if (const auto& fields = object_of(json::member(parameters, "properties")); !fields.empty())
                    out += "properties:{" + gemma_properties(fields) + "},";
                if (const auto required = gemma_required(*parameters); !required.empty()) out += required + ",";
                out += "type:" + gemma_string("OBJECT") + "}";
            }
            out += "}<tool|>";
        }
        out += "<turn|>\n";
    }
    // Calls, their answers and the text that follows make up one model turn. Its thoughts stay until the next question.
    const auto question = last_question(turns);
    bool open = false;
    for (std::size_t i = 0; i < turns.size(); ++i) {
        const auto& m = turns[i];
        if (m.role == "tool") {
            out += "<|tool_response>response:" + m.name + "{value:" + gemma_string(m.content) + "}<tool_response|>";
            continue;
        }
        if (open && m.role != "assistant") {
            out += "<turn|>\n";
            open = false;
        }
        if (!open) out += "<|turn>" + std::string(m.role == "assistant" ? "model" : m.role) + "\n";
        if (m.reasoning && !m.reasoning->empty() && !m.calls.empty() && (question == turns.size() || i > question))
            out += "<|channel>thought\n" + *m.reasoning + "\n<channel|>";
        out += trim(m.content);
        for (const auto& call : m.calls) out += "<|tool_call>call:" + call.name + gemma_value(arguments_of(call)) + "<tool_call|>";
        open = m.role == "assistant" && !m.calls.empty();
        if (open && (i + 1 == turns.size() || turns[i + 1].role != "tool")) {
            out += "<|tool_response>";
            open = false;
        } else if (!open) out += "<turn|>\n";
    }
    if (assistant_begin) *assistant_begin = out.size();
    if (add_assistant && !open) {
        out += "<|turn>model\n";
        if (!thinking && jinja.find("<|channel>thought") != jinja.npos) out += "<|channel>thought\n<channel|>";
    } else if (add_assistant && thinking && jinja.find("'tool_response' and enable_thinking") != jinja.npos) {
        out += "<|channel>thought\n";
    }
    return out;
}

std::string xml_call(const ToolCall& call) {
    std::string out = "<tool_call>\n<function=" + call.name + ">\n";
    const auto arguments = arguments_of(call);
    for (const auto& [key, value] : object_of(&arguments)) out += "<parameter=" + key + ">\n" + plain(value) + "\n</parameter>\n";
    return out + "</function>\n</tool_call>";
}

// Declares tools in the system message of the Qwen templates with XML calls. `list` holds a line of JSON for each.
std::string xml_tools(const std::string& list, const std::string& system) {
    return "# Tools\n\nYou have access to the following functions:\n\n<tools>\n" + list +
           "</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
           "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
           "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
           "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
           "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
           "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural "
           "language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question "
           "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>" +
           (system.empty() ? "" : "\n\n" + system);
}

// The templates of Qwen3.5 answer with or without thoughts, and differ in what they do unless told.
constexpr std::string_view qwen35_on = "enable_thinking is defined and enable_thinking is true",
                           qwen35_off = "enable_thinking is defined and enable_thinking is false";
bool qwen35_template(std::string_view jinja) {
    const auto has = [&](std::string_view marker) { return jinja.find(marker) != jinja.npos; };
    return has("<|im_start|>") && has("<function=") && has("last_query_index") && has("<tool_response>") &&
           (has(qwen35_on) || has(qwen35_off)) && !has("<|im_start|>tool");
}

// What Qwen3.8 tells the model about its effort. Medium goes without a word.
constexpr std::string_view qwen38_xhigh = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
    "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
constexpr std::string_view qwen38_low = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly "
    "to the conclusion without unnecessary elaboration.";

// Of the templates above, the one of Qwen3.8 also has levels and keeps the thoughts about earlier questions.
bool qwen38_template(std::string_view jinja) {
    const auto has = [&](std::string_view marker) { return jinja.find(marker) != jinja.npos; };
    return has(qwen38_xhigh) && has(qwen38_low) && has("preserve_thinking is undefined or preserve_thinking is true");
}

// An argument as Jinja prints it: lists and objects as JSON, other values as Python writes them.
std::string python_text(const Value& value) {
    if (const auto* flag = value.get_if<bool>()) return *flag ? "True" : "False";
    if (value.get_if<std::nullptr_t>()) return "None";
    return plain(value);
}

std::string qwen35_chat(std::span<const ChatMessage> messages, std::span<const Value> tools, bool keep_thoughts,
                        bool add_assistant, std::string_view level, std::size_t* assistant_begin) {
    const auto [system, turns] = split_system(messages, "\n");
    const auto effort = level == "xhigh" ? qwen38_xhigh : level == "low" ? qwen38_low : std::string_view{};
    std::string out;
    if (!tools.empty()) {
        std::string list;
        for (const auto& tool : tools) list += json::serialize(tool, true) + "\n";
        out = "<|im_start|>system\n" + std::string(effort) + (effort.empty() ? "" : "\n\n") + xml_tools(list, system) + "<|im_end|>\n";
    } else if (!effort.empty()) {
        out = "<|im_start|>system\n" + std::string(effort) + (system.empty() ? "" : "\n\n") + system + "<|im_end|>\n";
    } else if (turns.size() < messages.size()) out = "<|im_start|>system\n" + system + "<|im_end|>\n";
    // Thoughts are kept from the last question on, so while the model works on it with tools. Answers of tools that a client
    // sends as the user are no question.
    std::size_t question = turns.size();
    for (std::size_t i = turns.size(); i-- && question == turns.size();) {
        const auto text = trim(turns[i].content);
        if (turns[i].role == "user" && !(text.starts_with("<tool_response>") && text.ends_with("</tool_response>"))) question = i;
    }
    if (question == turns.size()) throw std::invalid_argument("this model's chat template needs a user message");
    for (std::size_t i = 0; i < turns.size(); ++i) {
        const auto& m = turns[i];
        auto content = trim(m.content);
        if (m.role == "user") {
            out.append("<|im_start|>user\n").append(content).append("<|im_end|>\n");
        } else if (m.role == "tool") {
            if (i && turns[i - 1].role != "tool") out += "<|im_start|>user";
            out.append("\n<tool_response>\n").append(content).append("\n</tool_response>");
            if (i + 1 == turns.size() || turns[i + 1].role != "tool") out += "<|im_end|>\n";
        } else if (m.role == "assistant") {
            constexpr std::string_view open = "<think>", close = "</think>";
            std::string_view reasoning = m.reasoning ? std::string_view(*m.reasoning) : std::string_view{};
            if (const auto end = content.find(close); !m.reasoning && end != content.npos) {
                reasoning = content.substr(0, end);
                if (const auto begin = reasoning.rfind(open); begin != reasoning.npos) reasoning.remove_prefix(begin + open.size());
                content.remove_prefix(content.rfind(close) + close.size());
                content.remove_prefix(std::min(content.find_first_not_of('\n'), content.size()));
            }
            out += "<|im_start|>assistant\n";
            if (keep_thoughts || i > question) out.append("<think>\n").append(trim(reasoning)).append("\n</think>\n\n");
            out += content;
            for (const auto& call : m.calls) {
                if (&call != &m.calls.front()) out += '\n';
                else if (!content.empty()) out += "\n\n";
                out += "<tool_call>\n<function=" + call.name + ">\n";
                const auto arguments = arguments_of(call);
                for (const auto& [key, value] : object_of(&arguments))
                    out += "<parameter=" + key + ">\n" + python_text(value) + "\n</parameter>\n";
                out += "</function>\n</tool_call>";
            }
            out += "<|im_end|>\n";
        } else if (m.role == "system") {
            throw std::invalid_argument("this model's chat template takes system messages only at the beginning");
        } else throw std::invalid_argument("chat roles must be system, user, assistant or tool");
    }
    if (assistant_begin) *assistant_begin = out.size();
    if (add_assistant) out += level != "off" ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    return out;
}

std::string hermes_call(const ToolCall& call) {
    return "<tool_call>\n{\"name\": " + json::serialize(call.name) + ", \"arguments\": " +
           json::serialize(arguments_of(call), true) + "}\n</tool_call>";
}

std::string chatml_tools_chat(std::span<const ChatMessage> messages, std::span<const Value> tools, std::string_view jinja,
                              ReplyStyle style, bool add_assistant, std::string_view level, std::size_t* assistant_begin) {
    // Qwen4 has a tool role and declares tools in front of the client's system message; others merge the two.
    const bool tool_role = jinja.find("<|im_start|>tool") != jinja.npos;
    const bool xml = style == ReplyStyle::QwenXml;
    std::string_view open, close;
    if (jinja.find("<think>\\n\\n</think>") != jinja.npos) open = "<think>\n", close = "\n</think>\n\n";
    else if (jinja.find("'<think>'") != jinja.npos) open = "<think>", close = "</think>";
    const auto thought = [&](const std::optional<std::string>& text) {
        return std::string(open).append(open.empty() || !text ? std::string_view{} : trim(*text)).append(close);
    };
    const auto [system, turns] = split_system(messages, "\n");
    std::string list;
    for (const auto& tool : tools) list += json::serialize(tool, true) + "\n";
    std::string out;
    const auto turn = [&](std::string_view role, std::string_view content) {
        out.append("<|im_start|>").append(role).append("\n").append(content).append("<|im_end|>\n");
    };
    if (tool_role) {
        std::string head = "Reasoning effort is set to " + std::string(level.empty() ? "off" : level) + ".";
        if (!tools.empty())
            head += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided "
                    "with function signatures within <tools></tools> XML tags:\n<tools>\n" + list +
                    "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n"
                    "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
                    "</function>\n</tool_call>";
        turn("system", head);
        if (!system.empty()) turn("system", system);
    } else if (tools.empty()) {
        if (!system.empty()) turn("system", system);
    } else if (xml) {
        turn("system", xml_tools(list, system));
    } else {
        turn("system", (system.empty() ? "" : system + "\n\n") +
             "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
             "signatures within <tools></tools> XML tags:\n<tools>\n" + list + "</tools>\n\nFor each function call, return a "
             "json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
             "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    }
    for (std::size_t i = 0; i < turns.size(); ++i) {
        const auto& m = turns[i];
        if (m.role == "tool" && tool_role) turn("tool", m.content + "\n");
        else if (m.role == "tool") {
            if (!i || turns[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + std::string(trim(m.content)) + "\n</tool_response>";
            if (i + 1 == turns.size() || turns[i + 1].role != "tool") out += "<|im_end|>\n";
        } else if (m.role == "assistant") {
            auto body = std::string(trim(m.content));
            for (std::size_t n = 0; n < m.calls.size(); ++n) {
                if (!tool_role && (n || !body.empty())) body += n || !xml ? "\n" : "\n\n";
                body += xml ? xml_call(m.calls[n]) : hermes_call(m.calls[n]);
            }
            turn("assistant", thought(m.reasoning) + body);
        } else turn(m.role, m.content);
    }
    if (assistant_begin) *assistant_begin = out.size();
    if (add_assistant) out.append("<|im_start|>assistant\n").append(open).append(level.empty() || level == "off" ? close : std::string_view{});
    return out;
}

// Mistral's settings, which stand in front of the conversation.
std::string mistral_settings(std::string_view level) {
    return R"([MODEL_SETTINGS]{"reasoning_effort": ")" + std::string(level.empty() ? "high" : level) + R"("}[/MODEL_SETTINGS])";
}

std::string mistral_tools_chat(std::span<const ChatMessage> messages, std::span<const Value> tools, std::string_view level) {
    const auto [system, turns] = split_system(messages, "\n\n");
    std::string out = "<s>";
    if (!system.empty()) out += "[SYSTEM_PROMPT]" + system + "[/SYSTEM_PROMPT]";
    if (!tools.empty())
        out += "[AVAILABLE_TOOLS]" + json::serialize(json::Array(tools.begin(), tools.end()), true) + "[/AVAILABLE_TOOLS]";
    out += mistral_settings(level);
    for (const auto& m : turns) {
        if (m.role == "tool") out += "[TOOL_RESULTS]" + m.content + "[/TOOL_RESULTS]";
        else if (m.role == "assistant") {
            out += m.content;
            for (const auto& call : m.calls)
                out += "[TOOL_CALLS]" + call.name + "[ARGS]" + json::serialize(arguments_of(call), true);
            out += "</s>";
        } else if (m.role == "system") out += "[SYSTEM_PROMPT]" + m.content + "[/SYSTEM_PROMPT]";
        else out += "[INST]" + m.content + "[/INST]";
    }
    return out;
}

// Text from outside must not open a message of its own.
std::string muse_text(std::string_view text) {
    std::string out;
    for (std::size_t at; (at = text.find("<|")) != text.npos;) {
        out.append(text.substr(0, at));
        text.remove_prefix(at);
        // The server writes images as these. It rejects a message with a patch of its own.
        std::string_view mark;
        for (const std::string_view m : {"<|image_start|>", "<|patch|>", "<|image_end|>"})
            if (text.starts_with(m)) mark = m;
        out.append(mark.empty() ? "< |" : mark);
        text.remove_prefix(mark.empty() ? 2 : mark.size());
    }
    return out.append(text);
}

// Off is not a level of the template: the prompt opens the answer, and the strength is that of low.
constexpr std::pair<std::string_view, std::string_view> muse_strengths[] = {{"off", "8"}, {"low", "8"}, {"medium", "32"},
                                                                          {"high", "256"}, {"xhigh", "512"}};

std::string muse_tools_chat(std::span<const ChatMessage> messages, std::span<const Value> tools, bool add_assistant,
                            std::string_view level, std::size_t* assistant_begin) {
    const auto [system, turns] = split_system(messages, "\n\n");
    std::string out = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by "
                      "Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n";
    if (!system.empty()) out += muse_text(system) + "\n\n";
    if (!tools.empty()) {
        out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
               "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
               "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">"
               "$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
               "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note "
               "that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with "
               "regular expressions.\nHere are the functions available in JSONSchema format:\n"
               "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
        for (const auto& tool : tools) {
            const auto& function = function_of(tool);
            auto parameters = object_of(json::member(&function, "parameters"));
            if (parameters.empty()) parameters = {{"type", "object"}, {"properties", Object{}}};
            if (!parameters.contains("additionalProperties")) parameters.add("additionalProperties", false);
            out += "\n" + muse_text(json::serialize(Object{{"name", name_of(tool)}, {"description", description_of(&function)},
                                                           {"parameters", std::move(parameters)}}, true));
        }
        out += "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as "
               "its own message (one tool call per message) in consecutive messages, as shown below:\n(If the tool namespace is "
               "not specified, invoke the function directly as `example_function_name_1` rather than "
               "`example_tool_name_1.example_function_name_1`)\n\nto=example_tool_name_1.example_function_name_1\n\n"
               "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
               "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
               "to=example_tool_name_2.example_function_name_2\n\n"
               "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
               "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n"
               "\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
               "</atem:invoke>\n</atem:function_calls>\n\nTool Use Constraints:\nYou can only invoke one tool call in a single "
               "message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, "
               "one per message.\n\n";
    }
    std::string_view strength = "8";
    for (const auto& [name, value] : muse_strengths) if (level == name) strength = value;
    out.append("Reasoning strength: ").append(strength).append(".\n\nUse the appropriate recipient for each message:\n\n"
           "- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the "
           "assistant will continue working, including messages sent to the user before or between tool calls.\n");
    std::vector<std::string> recipients{"\"self\"", "\"commentary\""};
    if (!tools.empty()) {
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
        recipients.push_back("\"[func_name] (e.g., " + muse_text(name_of(tools.front())) + ")\"");
    }
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits "
           "for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ";
    for (const auto& recipient : recipients) out += recipient + ", ";
    out += "\"user\".<|eot|>";
    const auto quoted = [](std::string_view text) {
        std::string name;
        for (const char c : text) {
            if (c == '&') name += "&amp;";
            else if (c == '"') name += "&quot;";
            else if (c == '\'') name += "&#39;";
            else if (c == '<') name += "&lt;";
            else if (c == '>') name += "&gt;";
            else name += c;
        }
        return name;
    };
    for (std::size_t i = 0; i < turns.size(); ++i) {
        const auto& m = turns[i];
        const auto content = muse_text(m.content);
        if (m.role == "assistant" && m.reasoning && !m.reasoning->empty())
            out += "<|start|>assistant to=self<|message|>" + muse_text(*m.reasoning) + "<|eom|>";
        if (m.role == "tool") {
            out += "<|start|>tool " + muse_text(m.name) + "<|message|><tool_output name=\"" + quoted(m.name) + "\">\n" +
                   content + "\n</tool_output><|eot|>";
        } else if (m.role == "assistant" && !m.calls.empty()) {
            if (!content.empty()) out += "<|start|>assistant to=commentary<|message|>" + content + "<|eom|>";
            const bool more = i + 1 < turns.size() && turns[i + 1].role == "assistant";
            for (const auto& call : m.calls) {
                out += "<|start|>assistant to=" + muse_text(call.name) + "<|message|><atem:function_calls>\n<atem:invoke name=\"" +
                       quoted(call.name) + "\">\n";
                const auto arguments = arguments_of(call);
                for (const auto& [key, value] : object_of(&arguments))
                    out += "<atem:parameter name=\"" + quoted(key) + "\">" + muse_text(plain(value)) + "</atem:parameter>\n";
                out += "</atem:invoke>\n</atem:function_calls>";
                out += &call != &m.calls.back() || more ? "<|eom|>" : "<|eot|>";
            }
        } else if (m.role != "assistant" || !content.empty() || !m.reasoning || m.reasoning->empty()) {
            out += "<|start|>" + m.role + (m.role == "assistant" ? " to=user" : "") + "<|message|>" + content + "<|eot|>";
        }
    }
    if (assistant_begin) *assistant_begin = out.size();
    if (add_assistant) out += "<|start|>assistant";
    return out;
}

std::string deepseek_tools_chat(std::span<const ChatMessage> messages, std::span<const Value> tools, bool add_assistant,
                               std::string_view level, std::size_t* assistant_begin) {
    const auto [system, turns] = split_system(messages, "\n\n");
    const bool thinking = !level.empty() && level != "off";
    std::string out = "<｜begin▁of▁sentence｜>";
    if (!system.empty() || !tools.empty() || thinking) out += "<｜System｜>";
    if (thinking)
        out += "Reasoning Effort: " + std::string(level == "low" ? "50" : level == "max" ? "100" : "75") +
               " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    out += system;
    if (!tools.empty()) {
        out += "\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
               "writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
               "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n"
               "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n"
               "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, "
               "arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled "
               "(triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls "
               "or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n"
               "### Available Tool Schemas\n\n";
        for (const auto& tool : tools) out += json::serialize(function_of(tool), true) + (&tool == &tools.back() ? "" : "\n");
        out += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    }
    // Thoughts about earlier questions stay only beside tools.
    std::size_t question = 0;
    for (std::size_t i = 0; i < turns.size(); ++i)
        if (turns[i].role == "user" || turns[i].role == "system") question = i;
    for (std::size_t i = 0; i < turns.size(); ++i) {
        const auto& m = turns[i];
        if (m.role == "assistant") {
            out += "<｜Assistant｜>";
            if (thinking && (!tools.empty() || i > question)) out += "<think>" + m.reasoning.value_or("");
            out += "</think>" + m.content;
            if (!m.calls.empty()) {
                out += "\n\n<｜DSML｜ calls>\n";
                for (const auto& call : m.calls) {
                    out += "<｜DSML｜ invoke name=\"" + call.name + "\">\n";
                    const auto arguments = arguments_of(call);
                    for (const auto& [key, value] : object_of(&arguments))
                        out += "<｜DSML｜ parameter name=\"" + key + "\" string=\"" + (value.get_if<std::string>() ? "true" : "false") +
                               "\">" + plain(value) + "</｜DSML｜ parameter>\n";
                    out += "</｜DSML｜ invoke>\n";
                }
                out += "</｜DSML｜ calls>";
            }
            out += "<｜end▁of▁sentence｜>";
            continue;
        }
        // Tool results count as user input and share the message with the text around them.
        const bool joined = m.role != "system" && i && (turns[i - 1].role == "user" || turns[i - 1].role == "tool");
        out += joined ? "\n\n" : m.role == "system" ? "<｜System｜>" : "<｜User｜>";
        out += m.role == "tool" ? "<tool_result>" + m.content + "</tool_result>" : m.content;
    }
    if (assistant_begin) *assistant_begin = out.size();
    if (add_assistant) out += thinking ? "<｜Assistant｜><think>" : "<｜Assistant｜></think>";
    return out;
}

// Keeps text from outside from spelling a control token: "<|name|>" becomes "< |name|>". Any other "<|" stays.
std::string inkling_text(std::string_view text) {
    std::string out;
    for (std::size_t at; (at = text.find("<|")) != text.npos;) {
        const auto name = text.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_", at + 2);
        const bool control = name != text.npos && name > at + 2 && text.substr(name).starts_with("|>");
        out.append(text.substr(0, at)).append(control ? "< |" : "<|");
        text.remove_prefix(at + 2);
    }
    return out.append(text);
}

// Members in the order of their keys, at every depth or only the first.
Value sorted(const Value& value, bool deep) {
    if (const auto* list = value.get_if<json::Array>(); list && deep) {
        json::Array out;
        for (const auto& item : *list) out.push_back(sorted(item, true));
        return out;
    }
    const auto* object = value.get_if<Object>();
    if (!object) return value;
    std::vector<const json::Member*> members;
    for (const auto& member : *object) members.push_back(&member);
    std::ranges::sort(members, {}, [](const json::Member* m) -> const std::string& { return m->first; });
    Object out;
    for (const auto* m : members) out.add(m->first, deep ? sorted(m->second, true) : m->second);
    return out;
}

// As Python prints the number, which is what the template does.
std::string effort_text(double effort) {
    if (effort == 0) return "0";
    char buffer[400];
    const auto end = std::to_chars(buffer, buffer + sizeof(buffer), effort,
                                   effort < 1e-4 ? std::chars_format::scientific : std::chars_format::fixed).ptr;
    return {buffer, end};
}

// The prompt ends with the last message: the model writes the header of its reply, with or without a thought.
std::string inkling_chat(std::span<const ChatMessage> messages, std::span<const Value> tools, double level,
                         std::size_t* assistant_begin) {
    constexpr std::string_view end = "<|end_message|>";
    if (!(level >= 0 && level <= 0.99)) throw std::invalid_argument("reasoning_effort must be in [0.0, 0.99]");
    std::string out;
    if (!tools.empty()) {
        json::Array specs;
        for (const auto& tool : tools) {
            const auto& function = function_of(tool);
            const auto* parameters = json::member(&function, "parameters");
            specs.push_back(Object{{"description", description_of(&function)}, {"name", name_of(tool)},
                                   {"parameters", object_of(parameters).empty() ? Value(Object{}) : *parameters}, {"type", "function"}});
        }
        out.append("<|message_system|>tool_declare<|content_xml|>").append(inkling_text(json::serialize(sorted(specs, true)))).append(end);
    }
    bool stated = false;
    const auto state_effort = [&] {
        if (!std::exchange(stated, true))
            out.append("<|message_system|><|content_text|>Thinking effort level: ").append(effort_text(level)).append(end);
    };
    for (const auto& m : messages) {
        const bool model = m.role == "assistant";
        if (!model && m.role != "user" && m.role != "system" && m.role != "tool")
            throw std::invalid_argument("chat roles must be system, user, assistant or tool");
        if (m.role != "system") state_effort();
        const auto header = "<|message_" + (model ? "model" : m.role) + "|>" + (m.role == "tool" ? inkling_text(m.name) : "");
        const bool has_thought = m.reasoning && !m.reasoning->empty();
        if (model && has_thought)
            out.append(header).append("<|content_thinking|>").append(inkling_text(*m.reasoning)).append(end);
        if (!m.content.empty() || !model || (m.calls.empty() && !has_thought))
            out.append(header).append("<|content_text|>").append(inkling_text(m.content)).append(end);
        for (const auto& call : m.calls)
            out.append(header).append(inkling_text(call.name)).append("<|content_invoke_tool_json|>")
               .append(inkling_text("{\"name\":" + json::serialize(call.name) + ",\"args\":" +
                                    json::serialize(sorted(arguments_of(call), false)) + "}")).append(end);
        if (model) out += "<|content_model_end_sampling|>";
    }
    state_effort();
    if (assistant_begin) *assistant_begin = out.size();
    return out;
}
} // namespace

double thinking_effort(std::string_view level) {
    constexpr std::pair<std::string_view, double> levels[] = {{"none", 0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7},
                                                              {"high", 0.9}, {"xhigh", 0.99}, {"max", 0.99}};
    for (const auto& [name, effort] : levels) if (trim(level) == name) return effort;
    throw std::invalid_argument("unknown reasoning_effort: " + std::string(level));
}

ThinkingLevels thinking_levels(std::string_view jinja, std::string_view family) {
    const auto has = [&](std::string_view marker) { return jinja.find(marker) != jinja.npos; };
    // Without a word about it Qwen3.8 thinks as much as at medium, though its template would ask for xhigh.
    if (qwen35_template(jinja) && qwen38_template(jinja)) return {{"off", "low", "medium", "xhigh"}, "medium", "medium"};
    if (qwen35_template(jinja)) return {{"off", "on"}, has(qwen35_off) ? "on" : "off", "on"};
    const auto type = find_template(jinja, family);
    if (!type || family == "qwen35" || family == "qwen35moe") return {}; // Raw prompts still work.
    switch (*type) {
    case Template::Inkling2: return {{"none", "minimal", "low", "medium", "high", "xhigh"}, "high", "high"};
    case Template::Gemma4:
        if (has("<|think|>") && has("enable_thinking")) return {{"off", "on"}, "off", "on"};
        break;
    case Template::ChatML:
        if (has("('xhigh', 'high', 'low', 'off')") && has("'<think>'") && has("<|im_start|>tool"))
            return {{"off", "low", "high", "xhigh"}, "off", "high"};
        break;
    case Template::Mistral15:
        if (has("['low', 'high', 'max']")) return {{"low", "high", "max"}, "high", "high"};
        break;
    case Template::Muse:
        if (has("{'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}")) return {{"off", "low", "medium", "high", "xhigh"}, "off", "xhigh"};
        break;
    case Template::DeepSeek:
        if (has("thinking_mode") && has("DSML") && has("(range 1-100, the higher the value")) return {{"off", "low", "high", "max"}, "off", "high"};
        break;
    default: break;
    }
    return {};
}

std::string_view ThinkingLevels::nearest(std::string_view wish) const {
    const auto rank = [](std::string_view name) {
        constexpr std::string_view order[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
        return int(std::ranges::find(order, name == "off" ? "none" : name) - std::begin(order));
    };
    if (names.empty()) return {};
    if (const auto exact = std::ranges::find(names, wish); exact != names.end()) return *exact;
    if (wish == "on") return on;
    const int wanted = rank(wish);
    if (wanted == 7) throw std::invalid_argument("unknown reasoning effort: " + std::string(wish));
    if (!wanted) return names.front();
    std::string_view best = on;
    int distance = 99;
    for (const auto name : names) {
        const int there = rank(name);
        if (!there || there == 7 || std::abs(there - wanted) > distance) continue;
        distance = std::abs(there - wanted); // Of two that are equally far the higher one, as Qwen3.8 reads high as xhigh.
        best = name;
    }
    return best;
}

ReplyStyle reply_style(std::string_view jinja, std::string_view family) {
    const auto has = [&](std::string_view marker) { return jinja.find(marker) != jinja.npos; };
    switch (select(jinja, family)) {
    case Template::Gemma4: return ReplyStyle::Gemma;
    case Template::ChatML:
        return has("<function=") ? ReplyStyle::QwenXml : has("<tool_call>") ? ReplyStyle::HermesJson : ReplyStyle::Plain;
    case Template::Mistral15: return ReplyStyle::Mistral;
    case Template::Muse: return ReplyStyle::Muse;
    case Template::Inkling2: return ReplyStyle::Inkling2;
    case Template::DeepSeek: return has("DSML") ? ReplyStyle::DeepSeek : ReplyStyle::Plain;
    default: return ReplyStyle::Plain;
    }
}

ReplyStyle reply_style(const Tokenizer& tokenizer) {
    return reply_style(tokenizer.chat_template(), tokenizer.architecture());
}

std::string format_chat(std::span<const ChatMessage> messages, std::string_view jinja,
                        std::string_view family, bool add_assistant, std::span<const Value> tools,
                        std::size_t* assistant_begin, std::optional<double> effort, std::string_view level) {
    if (!level.empty()) {
        const auto levels = thinking_levels(jinja, family);
        if (std::ranges::find(levels.names, level) == levels.names.end())
            throw std::invalid_argument("this model's chat template has no thinking level " + std::string(level));
    }
    if (qwen35_template(jinja))
        return qwen35_chat(messages, tools, qwen38_template(jinja), add_assistant,
                           !level.empty() ? level : jinja.find(qwen35_off) != jinja.npos ? "on" : "off", assistant_begin);
    // Another template with this architecture would lose its rules for thoughts without a word.
    if (family == "qwen35" || family == "qwen35moe")
        throw std::invalid_argument("unsupported Qwen3.5 chat template; use --no-chat-template for raw text");
    const auto type = select(jinja, family);
    if (type == Template::Inkling2) {
        auto out = inkling_chat(messages, tools, effort ? *effort : thinking_effort(level.empty() ? "high" : level), assistant_begin);
        // The model thinks even at effort 0. Opening its answer prevents that. With tools it has to be free to call one.
        if (add_assistant && level == "none" && !(effort && *effort > 0) && tools.empty()) out += "<|message_model|><|content_text|>";
        return out;
    }
    const bool thinking = !level.empty() && level != "off";
    // Without tools and thoughts the prompt opens the message to the user, also behind the answer to an earlier call. Otherwise
    // the model picks the recipient, and ReplyParser reads the header.
    const auto muse_chat = [&] {
        return muse_tools_chat(messages, tools, add_assistant, level, assistant_begin) +
               (add_assistant && tools.empty() && !thinking ? " to=user<|message|>" : "");
    };
    if (!tools.empty() || std::ranges::any_of(messages, [](const ChatMessage& m) { return m.role == "tool" || !m.calls.empty(); })) {
        switch (const auto style = reply_style(jinja, family)) {
        case ReplyStyle::Gemma:
            return gemma_tools_chat(messages, tools, jinja, add_assistant, thinking, assistant_begin);
        case ReplyStyle::QwenXml:
        case ReplyStyle::HermesJson: return chatml_tools_chat(messages, tools, jinja, style, add_assistant, level, assistant_begin);
        case ReplyStyle::Mistral: return mistral_tools_chat(messages, tools, level);
        case ReplyStyle::Muse: return muse_chat();
        case ReplyStyle::DeepSeek: return deepseek_tools_chat(messages, tools, add_assistant, level, assistant_begin);
        case ReplyStyle::Inkling2: break; // Returned above.
        case ReplyStyle::Plain: throw std::invalid_argument("this model's chat template has no tool calls");
        }
    }
    // These two always have a system message of their own. An answer of Muse starts behind its private reasoning.
    if (type == Template::ChatML && jinja.find("Reasoning effort is set to ") != jinja.npos)
        return chatml_tools_chat(messages, tools, jinja, reply_style(jinja, family), add_assistant, level, assistant_begin);
    if (type == Template::Muse) return muse_chat();
    if (type == Template::Gemma4 && thinking) return gemma_tools_chat(messages, tools, jinja, add_assistant, true, assistant_begin);
    if (type == Template::DeepSeek && jinja.find("thinking_mode") != jinja.npos) return deepseek_tools_chat(messages, tools, add_assistant, level, assistant_begin);
    std::string out;
    std::string system;
    if (type == Template::Llama3) out = "<|begin_of_text|>";
    if (type == Template::Gemma4) out = "<bos>";
    if (type == Template::DeepSeek && jinja.find("begin▁of▁sentence") != jinja.npos)
        out = "<｜begin▁of▁sentence｜>";
    if (type == Template::Mistral15) {
        out = "<s>";
        if (!messages.empty() && messages.front().role == "system") {
            out += "[SYSTEM_PROMPT]" + messages.front().content + "[/SYSTEM_PROMPT]";
            messages = messages.subspan(1);
        }
        out += mistral_settings(level);
    }
    const auto header = [&](std::string_view role) {
        switch (type) {
        case Template::Gemma:
        case Template::Gemma4:
            out += type == Template::Gemma4 ? "<|turn>" : "<start_of_turn>";
            out += role == "assistant" ? "model" : role;
            out += '\n';
            break;
        case Template::ChatML:
            out += "<|im_start|>";
            out += role;
            out += '\n';
            break;
        case Template::Llama3:
            out += "<|start_header_id|>";
            out += role;
            out += "<|end_header_id|>\n\n";
            break;
        case Template::DeepSeek:
            if (role == "user") out += "<｜User｜>";
            if (role == "assistant") out += "<｜Assistant｜>";
            break;
        default: break;
        }
    };
    for (const auto& message : messages) {
        const auto& role = message.role;
        const auto& content = message.content;
        if (role != "system" && role != "user" && role != "assistant")
            throw std::invalid_argument("chat roles must be system, user or assistant");
        if (type == Template::Mistral || type == Template::Mistral15) {
            if (role == "system") {
                if (!system.empty()) system += "\n\n";
                system += content;
            } else if (role == "user") {
                const bool spaced = type == Template::Mistral;
                out += spaced ? "[INST] " : "[INST]";
                if (!system.empty()) { out += system + "\n\n"; system.clear(); }
                out += content;
                out += spaced ? " [/INST]" : "[/INST]";
            } else {
                if (type == Template::Mistral) out += ' ';
                out += content + "</s>";
            }
            continue;
        }
        if (type == Template::Gemma && role == "system") {
            if (!system.empty()) system += "\n\n";
            system += trim(content);
            continue;
        }
        header(role);
        if (role == "user" && !system.empty()) { out += system + "\n\n"; system.clear(); }
        out += type == Template::Gemma || type == Template::Gemma4 || type == Template::Llama3
            ? trim(content) : std::string_view(content);
        switch (type) {
        case Template::Gemma: out += "<end_of_turn>\n"; break;
        case Template::Gemma4: out += "<turn|>\n"; break;
        case Template::ChatML: out += "<|im_end|>\n"; break;
        case Template::Llama3: out += "<|eot_id|>"; break;
        case Template::DeepSeek:
            if (role == "assistant") out += "<｜end▁of▁sentence｜>";
            break;
        default: break;
        }
    }
    if (assistant_begin) *assistant_begin = out.size();
    if (add_assistant) {
        header("assistant");
        if (type == Template::Gemma4 && jinja.find("<|channel>thought") != jinja.npos)
            out += "<|channel>thought\n<channel|>";
        if (type == Template::ChatML && family == "qwen4exp") {
            if (jinja.find("<think>\\n\\n</think>") != jinja.npos) out += "<think>\n\n</think>\n\n";
            else if (jinja.find("'<think>'") != jinja.npos) out += "<think></think>";
        }
    }
    return out;
}

std::string format_chat(const Tokenizer& tokenizer, std::span<const ChatMessage> messages, bool add_assistant,
                        std::span<const Value> tools, std::size_t* assistant_begin, std::optional<double> effort,
                        std::string_view level) {
    return format_chat(messages, tokenizer.chat_template(), tokenizer.architecture(), add_assistant, tools, assistant_begin, effort, level);
}
} // namespace rdna4
