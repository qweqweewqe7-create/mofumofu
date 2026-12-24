#include <rdna4/tokenizer.hpp>
#include <stdexcept>

namespace rdna4 {
namespace {
enum class Template { Gemma, Gemma4, ChatML, Llama3, DeepSeek, Mistral, Mistral15, Muse };

Template select(std::string_view jinja, std::string_view family) {
    const auto has = [&](std::string_view marker) { return jinja.find(marker) != jinja.npos; };
    if (has("<|turn>")) return Template::Gemma4;
    if (has("<start_of_turn>")) return Template::Gemma;
    if (has("<|im_start|>")) return Template::ChatML;
    if (has("<|start_header_id|>")) return Template::Llama3;
    if (has("<｜User｜>") || has("<｜Assistant｜>")) return Template::DeepSeek;
    if (has("<|start|>") && has("<|message|>")) return Template::Muse;
    if (has("[INST]")) return has("[MODEL_SETTINGS]") ? Template::Mistral15 : Template::Mistral;
    if (family.starts_with("gemma")) return Template::Gemma;
    if (family.starts_with("deepseek")) return Template::DeepSeek;
    if (family.starts_with("qwen") || family == "qfn") return Template::ChatML;
    if (family.starts_with("llama")) return Template::Llama3;
    if (family.starts_with("mistral") || family.starts_with("nemochonk") || family.starts_with("muse"))
        return Template::Mistral;
    throw std::invalid_argument("unsupported chat template; use --no-chat-template for raw text");
}

std::string_view trim(std::string_view text) {
    constexpr std::string_view whitespace = " \t\r\n";
    const auto first = text.find_first_not_of(whitespace);
    return first == text.npos ? std::string_view{} : text.substr(first, text.find_last_not_of(whitespace) - first + 1);
}
} // namespace

std::string format_chat(std::span<const ChatMessage> messages, std::string_view jinja,
                        std::string_view family, bool add_assistant) {
    const auto type = select(jinja, family);
    const bool deepseek_chat = type == Template::DeepSeek && jinja.find("thinking_mode") != jinja.npos;
    std::string out;
    std::string system;
    if (type == Template::Llama3 || type == Template::Muse) out = "<|begin_of_text|>";
    if (type == Template::Gemma4) out = "<bos>";
    if (type == Template::DeepSeek && jinja.find("begin▁of▁sentence") != jinja.npos)
        out = "<｜begin▁of▁sentence｜>";
    if (type == Template::Mistral15) {
        out = "<s>";
        if (!messages.empty() && messages.front().role == "system") {
            out += "[SYSTEM_PROMPT]" + messages.front().content + "[/SYSTEM_PROMPT]";
            messages = messages.subspan(1);
        }
        out += R"([MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS])";
    }
    if (type == Template::Muse) {
        out += "<|start|>system<|message|>You are an open source large language model trained by "
               "Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n";
        if (!messages.empty() && messages.front().role == "system") {
            out += messages.front().content + "\n\n";
            messages = messages.subspan(1);
        }
        out += "Reasoning strength: 512.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>";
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
            if (role == "assistant") {
                out += "<｜Assistant｜>";
                if (deepseek_chat) out += "</think>";
            }
            break;
        case Template::Muse:
            out += "<|start|>";
            out += role;
            break;
        default: break;
        }
    };
    for (const auto& [role, content] : messages) {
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
        if (type == Template::Muse) {
            if (role == "assistant") out += " to=user";
            out += "<|message|>";
        }
        if (role == "user" && !system.empty()) { out += system + "\n\n"; system.clear(); }
        out += type == Template::Gemma || type == Template::Gemma4 || type == Template::Llama3
            ? trim(content) : std::string_view(content);
        switch (type) {
        case Template::Gemma: out += "<end_of_turn>\n"; break;
        case Template::Gemma4: out += "<turn|>\n"; break;
        case Template::ChatML: out += "<|im_end|>\n"; break;
        case Template::Llama3: out += "<|eot_id|>"; break;
        case Template::Muse: out += "<|eot|>"; break;
        case Template::DeepSeek:
            if (role == "assistant") out += "<｜end▁of▁sentence｜>";
            break;
        default: break;
        }
    }
    if (add_assistant) {
        header("assistant");
        if (type == Template::Gemma4 && jinja.find("<|channel>thought") != jinja.npos)
            out += "<|channel>thought\n<channel|>";
        if (type == Template::Muse) out += " to=user<|message|>";
        if (type == Template::ChatML && family == "qwen4exp") {
            if (jinja.find("<think>\\n\\n</think>") != jinja.npos) out += "<think>\n\n</think>\n\n";
            else if (jinja.find("'<think>'") != jinja.npos) out += "<think></think>";
        }
    }
    return out;
}

std::string format_chat(const Tokenizer& tokenizer, std::span<const ChatMessage> messages, bool add_assistant) {
    return format_chat(messages, tokenizer.chat_template(), tokenizer.architecture(), add_assistant);
}
} // namespace rdna4
