#include <rdna4/chat.hpp>
#include <rdna4/json_grammar.hpp>
#include <algorithm>
#include <optional>
#include <stdexcept>

namespace rdna4 {
namespace {
using json::Value;
constexpr std::string_view blanks = " \t\r\n";
constexpr std::string_view muse_end = "<|eom|>", muse_body = "<|message|>";
// Inkling replies are segments: HEADER [function] KIND body END. The model writes every header itself.
constexpr std::string_view ink_header = "<|message_model|>", ink_think = "<|content_thinking|>", ink_text = "<|content_text|>",
                           ink_call = "<|content_invoke_tool_json|>", ink_end = "<|end_message|>";
constexpr std::string_view dsml = "｜DSML｜ ", atem = "atem:";

struct Markers {
    std::string_view think, unthink, call, uncall; // An empty uncall: the next call or the end of the reply closes it.
};
Markers markers(ReplyStyle style) {
    switch (style) {
    case ReplyStyle::Gemma: return {"<|channel>thought\n", "<channel|>", "<|tool_call>", "<tool_call|>"};
    case ReplyStyle::QwenXml:
    case ReplyStyle::HermesJson: return {"<think>", "</think>", "<tool_call>", "</tool_call>"};
    case ReplyStyle::Mistral: return {"[THINK]", "[/THINK]", "[TOOL_CALLS]", {}};
    case ReplyStyle::DeepSeek: return {"<think>", "</think>", "<｜DSML｜ calls>", "</｜DSML｜ calls>"};
    default: return {};
    }
}

std::string_view trim(std::string_view text) {
    const auto first = text.find_first_not_of(blanks);
    return first == text.npos ? std::string_view{} : text.substr(first, text.find_last_not_of(blanks) - first + 1);
}

// Takes everything up to `end` and `end` itself off the front.
std::optional<std::string_view> take(std::string_view& text, std::string_view end) {
    const auto at = text.find(end);
    if (at == text.npos) return {};
    const auto out = text.substr(0, at);
    text.remove_prefix(at + end.size());
    return out;
}

std::optional<Value> parsed(std::string_view text) {
    try { return json::parse(text); }
    catch (const std::invalid_argument&) { return {}; }
}

bool allows(const Value* schema, std::string_view type) {
    const auto* declared = json::member(schema, "type");
    if (declared) {
        if (const auto* one = declared->get_if<std::string>()) return *one == type;
        if (const auto* list = declared->get_if<json::Array>())
            return std::ranges::any_of(*list, [&](const Value& v) {
                const auto* one = v.get_if<std::string>();
                return one && *one == type;
            });
    }
    for (const auto* key : {"anyOf", "oneOf"}) {
        const auto* options = json::member(schema, key);
        if (const auto* list = options ? options->get_if<json::Array>() : nullptr)
            return std::ranges::any_of(*list, [&](const Value& v) { return allows(&v, type); });
    }
    return false;
}

// The value behind an argument written without type marks: text where the schema takes text, else JSON.
Value typed(std::string_view raw, const Value* schema) {
    const auto word = trim(raw);
    if (allows(schema, "null") && word == "null") return nullptr;
    if (allows(schema, "string")) return raw;
    if (allows(schema, "null") && word == "None") return nullptr; // Qwen3.5 reads its earlier calls in Python's spelling.
    if (allows(schema, "boolean") && (word == "True" || word == "False")) return word == "True";
    if (auto value = parsed(word)) return std::move(*value);
    return raw;
}

// Gemma's notation: {key:<|"|>text<|"|>,other:[1,true]}.
class GemmaReader {
public:
    explicit GemmaReader(std::string_view text) : rest_(text) {}
    Value read() {
        auto value = next(0);
        skip();
        if (!rest_.empty()) fail();
        return value;
    }
private:
    static constexpr std::string_view quote = "<|\"|>";
    std::string_view rest_;

    [[noreturn]] static void fail() { throw std::invalid_argument("malformed call"); }
    void skip() { rest_.remove_prefix(std::min(rest_.find_first_not_of(blanks), rest_.size())); }
    bool eat(std::string_view text) {
        skip();
        if (!rest_.starts_with(text)) return false;
        rest_.remove_prefix(text.size());
        return true;
    }
    std::optional<std::string_view> quoted() {
        if (eat(quote)) {
            if (const auto text = take(rest_, quote)) return text;
            fail();
        }
        return {};
    }
    std::string_view bare(std::string_view ends) {
        const auto size = std::min(rest_.find_first_of(ends), rest_.size());
        const auto out = trim(rest_.substr(0, size));
        rest_.remove_prefix(size);
        return out;
    }
    std::string key() {
        if (const auto text = quoted()) return std::string(*text);
        auto name = bare(":,{}[]");
        if (name.size() > 1 && name.front() == '"' && name.back() == '"') name = name.substr(1, name.size() - 2);
        if (name.empty()) fail();
        return std::string(name);
    }
    Value next(unsigned depth) {
        if (depth > 64) fail();
        if (const auto text = quoted()) return *text;
        if (eat("{")) {
            json::Object out;
            if (eat("}")) return out;
            do {
                auto name = key();
                if (!eat(":")) fail();
                out[name] = next(depth + 1);
            } while (eat(","));
            if (!eat("}")) fail();
            return out;
        }
        if (eat("[")) {
            json::Array out;
            if (eat("]")) return out;
            do out.push_back(next(depth + 1)); while (eat(","));
            if (!eat("]")) fail();
            return out;
        }
        if (rest_.starts_with('"')) { // Plain JSON strings happen too.
            std::size_t end = 1;
            while (end < rest_.size() && rest_[end] != '"') end += rest_[end] == '\\' ? 2 : 1;
            if (end >= rest_.size()) fail();
            const auto text = rest_.substr(0, end + 1);
            rest_.remove_prefix(end + 1);
            if (auto value = parsed(text)) return std::move(*value);
            return text.substr(1, text.size() - 2);
        }
        const auto word = bare(",}]");
        if (word.empty()) fail();
        if (auto value = parsed(word)) return std::move(*value);
        return word;
    }
};

std::string unescaped(std::string_view text) {
    std::string out;
    while (!text.empty()) {
        bool found = false;
        for (const auto& [name, c] : {std::pair<std::string_view, char>{"&amp;", '&'}, {"&quot;", '"'}, {"&#39;", '\''},
                                      {"&lt;", '<'}, {"&gt;", '>'}}) {
            if (!text.starts_with(name)) continue;
            out += c;
            text.remove_prefix(name.size());
            found = true;
            break;
        }
        if (found) continue;
        out += text.front();
        text.remove_prefix(1);
    }
    return out;
}

bool json_call(std::string_view text, std::vector<ToolCall>& out) {
    const auto value = parsed(trim(text));
    const auto* name = value ? json::string_member(&*value, "name") : nullptr;
    if (!name || name->empty()) return false;
    const auto* arguments = json::member(&*value, "arguments");
    if (arguments && !arguments->get_if<json::Object>()) return false;
    out.push_back({{}, *name, arguments ? json::serialize(*arguments) : "{}"});
    return true;
}
} // namespace

std::string call_opening(ReplyStyle style, std::string_view name) {
    const std::string function(name);
    const auto then = [&](std::string_view rest) { return function.empty() ? std::string{} : function + std::string(rest); };
    switch (style) {
    case ReplyStyle::Gemma: return "<|tool_call>call:" + then("{");
    case ReplyStyle::QwenXml: return "<tool_call>\n<function=" + then(">\n");
    case ReplyStyle::HermesJson: return "<tool_call>\n{\"name\": \"" + then("\", \"arguments\": ");
    // Without a closed thought in front the model breaks off the call to think.
    case ReplyStyle::Mistral: return "[THINK][/THINK][TOOL_CALLS]" + then("[ARGS]");
    case ReplyStyle::DeepSeek: return "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"" + then("\">\n");
    case ReplyStyle::Muse:
        return " to=" + (function.empty() ? std::string{} :
                         function + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + function + "\">\n");
    // Without a name, the header of a call has none and the JSON names the function.
    case ReplyStyle::Inkling2:
        return std::string(ink_header) + function + std::string(ink_call) + "{\"name\":" +
               (function.empty() ? "\"" : json::serialize(function) + ",\"args\":");
    case ReplyStyle::Plain: break;
    }
    return {};
}

ReplyEnvelope json_reply_envelope(ReplyStyle style, std::string_view assistant_header) {
    if (style == ReplyStyle::Muse) {
        if (assistant_header.empty() || assistant_header.ends_with(muse_body)) return {};
        return {ReasoningStart::Optional, " to=self<|message|>", "<|eom|><|start|>assistant to=user<|message|>",
                " to=user<|message|>", "<|eom|><|start|>assistant to=self<|message|>", muse_end};
    }
    if (style == ReplyStyle::Inkling2 && assistant_header.ends_with(ink_text)) return {ReasoningStart::Final, {}, {}, {}, {}, ink_end};
    if (style == ReplyStyle::Inkling2)
        return {ReasoningStart::Optional, "<|message_model|><|content_thinking|>", "<|end_message|><|message_model|><|content_text|>",
                "<|message_model|><|content_text|>", "<|end_message|><|message_model|><|content_thinking|>", ink_end};
    const auto m = markers(style);
    const auto open = m.think.empty() ? std::string_view("<think>") : m.think;
    const auto close = m.unthink.empty() ? std::string_view("</think>") : m.unthink;
    const auto opening = assistant_header.rfind(open);
    const auto closing = assistant_header.rfind(close);
    if (closing != assistant_header.npos && (opening == assistant_header.npos || closing > opening)) return {};
    return {opening == assistant_header.npos ? ReasoningStart::Optional : ReasoningStart::Open, open, close};
}

std::vector<std::string_view> ReplyParser::visible(ReplyStyle style, bool tools, bool headers) {
    if (style == ReplyStyle::Muse) return tools || headers ? std::vector<std::string_view>{"<|start|>", muse_body, muse_end}
                                                           : std::vector<std::string_view>{};
    if (style == ReplyStyle::Inkling2) return {ink_header, ink_think, ink_text, ink_call, ink_end};
    const auto m = markers(style);
    std::vector<std::string_view> out;
    if (style == ReplyStyle::Gemma) out = {"<|channel>", "<channel|>"};
    else if (!m.think.empty()) out = {m.think, m.unthink};
    if (!tools) return out;
    switch (style) {
    case ReplyStyle::Gemma: out.insert(out.end(), {m.call, m.uncall, "<|\"|>"}); break;
    case ReplyStyle::QwenXml:
    case ReplyStyle::HermesJson: out.insert(out.end(), {m.call, m.uncall}); break;
    case ReplyStyle::Mistral: out.insert(out.end(), {m.call, "[ARGS]"}); break;
    case ReplyStyle::DeepSeek: out.push_back("｜DSML｜"); break;
    default: break;
    }
    return out;
}

std::vector<std::string_view> ReplyParser::stop(ReplyStyle style, bool tools) {
    // Gemma opens the answer to its calls, which is the client's to give.
    if (style == ReplyStyle::Gemma && tools) return {"<|tool_response>"};
    return {};
}

ReplyParser::ReplyParser(ReplyStyle style, std::span<const Value> tools, Sink sink, bool headers)
    : style_(style), tools_(tools), sink_(std::move(sink)) {
    if (style == ReplyStyle::Muse) {
        if (tools.empty() && !headers) style_ = ReplyStyle::Plain; // The prompt opens the message to the user.
        else state_ = State::Header;
    }
    if (style == ReplyStyle::Inkling2) state_ = State::Header;
}

void ReplyParser::push(std::string_view text) {
    if (style_ == ReplyStyle::Plain) {
        if (!text.empty()) sink_.text(text);
        return;
    }
    pending_ += text;
    while (style_ == ReplyStyle::Inkling2 ? segment_step(false) : step(false)) {}
}

void ReplyParser::finish() {
    while (style_ == ReplyStyle::Inkling2 ? segment_step(true) : step(true)) {}
    if (state_ == State::Text && !called_) flush_space();
}

void ReplyParser::flush_space() {
    if (!space_.empty()) (state_ == State::Reasoning ? sink_.reasoning : sink_.text)(space_);
    space_.clear();
}

// Blanks wait until something follows them: none remain around calls and reasoning.
void ReplyParser::text(std::string_view piece) {
    if (trim_) {
        piece.remove_prefix(std::min(piece.find_first_not_of(blanks), piece.size()));
        if (piece.empty()) return;
        trim_ = false;
    }
    const auto last = piece.find_last_not_of(blanks);
    if (last == piece.npos) {
        space_ += piece;
        return;
    }
    flush_space();
    (state_ == State::Reasoning ? thought_ : said_) = true;
    (state_ == State::Reasoning ? sink_.reasoning : sink_.text)(piece.substr(0, last + 1));
    space_ = piece.substr(last + 1);
}

// Consumes one stretch of the pending text. False: nothing more to do until the next push.
bool ReplyParser::step(bool last) {
    if (pending_.empty()) return false;
    const auto m = markers(style_);
    const bool muse = style_ == ReplyStyle::Muse;
    const auto enter = [&](State state) {
        space_.clear();
        trim_ = true;
        state_ = state;
    };
    if (state_ == State::Header) {
        const auto at = pending_.find(muse_body);
        if (at == pending_.npos) return false;
        const auto header = std::string_view(pending_).substr(0, at);
        const auto to = header.find("to=");
        recipient_ = to == header.npos ? "user" : std::string(trim(header.substr(to + 3)));
        pending_.erase(0, at + muse_body.size());
        const bool prose = recipient_ == "user" || recipient_ == "commentary" || (tools_.empty() && recipient_ != "self");
        if (prose) {
            state_ = State::Text; // Keeps the blank line owed after an earlier message.
            return true;
        }
        enter(recipient_ == "self" ? State::Reasoning : State::Call);
        return true;
    }
    if (state_ == State::Call) {
        const auto close = muse ? muse_end : m.uncall.empty() ? m.call : m.uncall;
        const auto at = pending_.find(close);
        if (at == pending_.npos && !last) return false;
        const bool closed = at != pending_.npos;
        const auto body = pending_.substr(0, at);
        pending_.erase(0, closed ? at + (m.uncall.empty() && !muse ? 0 : close.size()) : pending_.size());
        // At the end of the reply only the styles without a closing marker have a whole call.
        const bool whole = closed || muse || m.uncall.empty();
        state_ = State::Text;
        if (whole && calls(body)) {
            space_.clear();
            trim_ = called_ = true;
        } else {
            trim_ = false;
            text(std::string(m.call).append(body).append(closed && !m.uncall.empty() ? m.uncall : std::string_view{}));
        }
        if (muse && closed) state_ = State::Header;
        return true;
    }
    // Text or reasoning up to the next marker.
    std::vector<std::string_view> ends;
    if (state_ == State::Reasoning) ends = {muse ? muse_end : m.unthink};
    else if (muse) ends = {muse_end};
    else {
        ends = {m.think};
        if (!tools_.empty()) ends.push_back(m.call);
    }
    std::size_t at = pending_.npos;
    std::string_view found;
    for (const auto end : ends)
        if (const auto here = pending_.find(end); here < at) at = here, found = end;
    if (at == pending_.npos) {
        std::size_t hold = 0;
        if (!last)
            for (const auto end : ends)
                for (auto n = std::min(pending_.size(), end.size() - 1); n > hold; --n)
                    if (pending_.ends_with(end.substr(0, n))) hold = n;
        const auto ready = pending_.substr(0, pending_.size() - hold);
        pending_.erase(0, ready.size());
        if (!ready.empty()) text(ready);
        return false;
    }
    if (at) text(pending_.substr(0, at));
    pending_.erase(0, at + found.size());
    if (muse) {
        const bool prose = state_ == State::Text;
        enter(State::Header);
        trim_ = !prose;
        if (prose) space_ = "\n\n";
    } else if (state_ == State::Reasoning) enter(State::Text);
    else enter(found == m.think ? State::Reasoning : State::Call);
    return true;
}

bool ReplyParser::segment_step(bool last) {
    if (pending_.empty()) return false;
    // Segments of a kind are paragraphs: a blank line stands between them, no blanks before the first or after the last.
    const auto enter = [&](State state) {
        state_ = state;
        trim_ = true;
        space_.clear();
        if (state == State::Reasoning ? thought_ : state == State::Text && said_) space_ = "\n\n";
    };
    if (state_ == State::Header) {
        if (!pending_.starts_with(ink_header)) {
            if (!last && ink_header.starts_with(pending_)) return false;
            enter(State::Text); // A reply without framing.
            trim_ = said_;
            return true;
        }
        std::size_t at = pending_.npos;
        std::string_view kind;
        for (const auto marker : {ink_think, ink_text, ink_call, ink_end})
            if (const auto here = pending_.find(marker, ink_header.size()); here < at) at = here, kind = marker;
        if (at == pending_.npos && !last) return false;
        recipient_ = pending_.substr(ink_header.size(), at == pending_.npos ? at : at - ink_header.size());
        pending_.erase(0, at == pending_.npos ? at : at + kind.size());
        if (kind == ink_think || kind == ink_text) {
            enter(kind == ink_think ? State::Reasoning : State::Text);
            return true;
        }
        if (kind == ink_call && !tools_.empty()) {
            enter(State::Call);
            return true;
        }
        // An empty or cut-off segment, or a call nobody asked for: its words are text.
        enter(State::Text);
        if (kind == ink_call) recipient_ += ink_call;
        if (!recipient_.empty()) text(recipient_);
        if (kind == ink_end) state_ = State::Header;
        return true;
    }
    if (state_ == State::Call) {
        const auto at = pending_.find(ink_end);
        if (at == pending_.npos && !last) return false;
        const auto body = pending_.substr(0, at);
        pending_.erase(0, at == pending_.npos ? at : at + ink_end.size());
        if (calls(body)) called_ = true;
        else {
            enter(State::Text);
            text(recipient_ + std::string(ink_call) + body + std::string(at == std::string::npos ? std::string_view{} : ink_end));
        }
        state_ = State::Header;
        return true;
    }
    // A header without the end of the segment before it opens the next one as well.
    std::size_t at = pending_.npos, hold = 0;
    std::string_view found;
    for (const auto marker : {ink_end, ink_header}) {
        if (const auto here = pending_.find(marker); here < at) at = here, found = marker;
        for (auto n = std::min(pending_.size(), marker.size() - 1); !last && n > hold; --n)
            if (pending_.ends_with(marker.substr(0, n))) hold = n;
    }
    const bool ends = at != pending_.npos;
    const auto ready = pending_.substr(0, ends ? at : pending_.size() - hold);
    pending_.erase(0, ready.size() + (found == ink_end ? ink_end.size() : 0));
    if (!ready.empty()) text(ready);
    if (ends) state_ = State::Header;
    return ends;
}

const Value* ReplyParser::parameters(std::string_view function) const {
    for (const auto& tool : tools_) {
        const auto* declared = json::member(&tool, "function");
        const auto* name = json::string_member(declared, "name");
        if (name && *name == function) return json::member(json::member(declared, "parameters"), "properties");
    }
    return nullptr;
}

bool ReplyParser::calls(std::string_view body) {
    std::vector<ToolCall> found;
    bool ok = false;
    try {
        switch (style_) {
        case ReplyStyle::Gemma: ok = gemma_calls(body, found); break;
        case ReplyStyle::QwenXml:
        case ReplyStyle::HermesJson: ok = xml_calls(body, found) || json_call(body, found); break;
        case ReplyStyle::Mistral:
            if (const auto name = take(body, "[ARGS]")) {
                const auto arguments = parsed(trim(body));
                if (arguments && arguments->get_if<json::Object>()) {
                    found.push_back({{}, std::string(trim(*name)), json::serialize(*arguments)});
                    ok = true;
                }
            }
            break;
        case ReplyStyle::Muse: ok = named_parameter_calls(body, atem, found); break;
        case ReplyStyle::DeepSeek: ok = named_parameter_calls(body, dsml, found); break;
        case ReplyStyle::Inkling2:
            if (const auto value = parsed(trim(body))) {
                const auto* name = json::string_member(&*value, "name");
                const auto* arguments = json::member(&*value, "args");
                if (value->get_if<json::Object>() && (!arguments || arguments->get_if<json::Object>())) {
                    found.push_back({{}, name ? *name : std::string(trim(recipient_)), arguments ? json::serialize(*arguments) : "{}"});
                    ok = !found.back().name.empty();
                }
            }
            break;
        case ReplyStyle::Plain: break;
        }
    } catch (const std::invalid_argument&) {
        ok = false;
    }
    if (!ok || found.empty()) return false;
    for (auto& call : found) sink_.call(std::move(call));
    return true;
}

bool ReplyParser::gemma_calls(std::string_view body, std::vector<ToolCall>& out) const {
    body = trim(body);
    if (!body.starts_with("call:")) return false;
    body.remove_prefix(5);
    const auto open = body.find('{');
    const auto name = trim(body.substr(0, open));
    if (open == body.npos || name.empty()) return false;
    out.push_back({{}, std::string(name), json::serialize(GemmaReader(body.substr(open)).read())});
    return true;
}

bool ReplyParser::xml_calls(std::string_view body, std::vector<ToolCall>& out) const {
    constexpr std::string_view open = "<parameter=", close = "</parameter>";
    if (!take(body, "<function=")) return false;
    const auto name = take(body, ">");
    if (!name) return false;
    const auto* declared = parameters(trim(*name));
    json::Object arguments;
    while (take(body, open)) {
        const auto key = take(body, ">");
        if (!key) return false;
        // The value may itself contain the closing tag: the real one has another tag or nothing behind it.
        std::size_t end = 0;
        for (;; end += close.size()) {
            end = body.find(close, end);
            if (end == body.npos) return false;
            const auto rest = trim(body.substr(end + close.size()));
            if (rest.empty() || rest.starts_with(open) || rest.starts_with("</function>")) break;
        }
        auto value = body.substr(0, end);
        body.remove_prefix(end + close.size());
        if (value.starts_with('\n')) value.remove_prefix(1);
        if (value.ends_with('\n')) value.remove_suffix(1);
        arguments[trim(*key)] = typed(value, json::member(declared, trim(*key)));
    }
    out.push_back({{}, std::string(trim(*name)), json::serialize(arguments)});
    return true;
}

bool ReplyParser::named_parameter_calls(std::string_view body, std::string_view prefix, std::vector<ToolCall>& out) const {
    const auto tag = [&](std::string_view open, std::string_view rest) {
        return std::string(open).append(prefix).append(rest);
    };
    const auto invoke = tag("<", "invoke name=\""), done = tag("</", "invoke>");
    const auto parameter = tag("<", "parameter name=\""), close = tag("</", "parameter>");
    while (take(body, invoke)) {
        const auto name = take(body, "\"");
        if (!name || !take(body, ">")) return false;
        const auto function = unescaped(*name);
        const auto* declared = parameters(function);
        json::Object arguments;
        for (;;) {
            const auto next = body.find(parameter), end = body.find(done);
            if (end == body.npos) return false;
            if (next > end) {
                body.remove_prefix(end + done.size());
                break;
            }
            body.remove_prefix(next + parameter.size());
            const auto key = take(body, "\"");
            const auto attributes = key ? take(body, ">") : std::nullopt;
            const auto value = attributes ? take(body, close) : std::nullopt;
            if (!value) return false;
            const auto field = unescaped(*key);
            if (attributes->find("string=\"true\"") != attributes->npos) arguments[field] = *value;
            else arguments[field] = typed(*value, attributes->find("string=") != attributes->npos
                                                      ? nullptr : json::member(declared, field));
        }
        out.push_back({{}, function, json::serialize(arguments)});
    }
    return !out.empty();
}
} // namespace rdna4
