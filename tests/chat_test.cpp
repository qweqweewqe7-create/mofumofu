// Prompts with tools and the parser of the replies, for every template family.
#include <rdna4/chat.hpp>
#include <iostream>
#include <stdexcept>

using namespace rdna4;

#define REQUIRE(x) do { if (!(x)) throw std::runtime_error(std::string(__FILE__ ":") + std::to_string(__LINE__) + ": " #x); } while (0)

struct Reply {
    std::string text, reasoning;
    std::vector<ToolCall> calls;
};

const json::Array tools = *json::parse(R"([{"type":"function","function":{"name":"f","description":"d","parameters":
    {"type":"object","properties":{"s":{"type":"string"},"n":{"type":"integer"},"b":{"type":"boolean"},
     "l":{"type":"array"},"o":{"anyOf":[{"type":"string"},{"type":"null"}]}},"required":["s"]}}},
    {"type":"function","function":{"name":"g"}}])").get_if<json::Array>();

// The result must not depend on where the stream is cut.
Reply parse(ReplyStyle style, std::string_view input, std::span<const json::Value> with = tools, bool headers = false) {
    Reply first;
    for (std::size_t width : {input.size() + 1, std::size_t{1}, std::size_t{3}, std::size_t{7}}) {
        Reply out;
        ReplyParser parser(style, with, {[&](std::string_view s) { REQUIRE(!s.empty()); out.text += s; },
                                         [&](std::string_view s) { REQUIRE(!s.empty()); out.reasoning += s; },
                                         [&](ToolCall c) { out.calls.push_back(std::move(c)); }}, headers);
        for (std::size_t i = 0; i < input.size(); i += width) parser.push(input.substr(i, width));
        parser.finish();
        if (width > input.size()) { first = std::move(out); continue; }
        REQUIRE(out.text == first.text && out.reasoning == first.reasoning && out.calls.size() == first.calls.size());
        for (std::size_t i = 0; i < out.calls.size(); ++i)
            REQUIRE(out.calls[i].name == first.calls[i].name && out.calls[i].arguments == first.calls[i].arguments);
    }
    return first;
}

void two_calls(ReplyStyle style, std::string_view input) {
    const auto r = parse(style, input);
    REQUIRE(r.text == "Hi" && r.calls.size() == 2);
    REQUIRE(r.calls[0].name == "f" && r.calls[0].arguments == R"({"s":"12","n":3,"b":true,"l":[1,"x"],"o":null})");
    REQUIRE(r.calls[1].name == "g" && r.calls[1].arguments == "{}");
}

void call_tests() {
    two_calls(ReplyStyle::Gemma, "Hi<|tool_call>call:f{s:<|\"|>12<|\"|>,n:3,b:true,l:[1,<|\"|>x<|\"|>],o:null}<tool_call|>"
                                 "<|tool_call>call:g{}<tool_call|>");
    two_calls(ReplyStyle::QwenXml,
              "Hi\n\n<tool_call>\n<function=f>\n<parameter=s>\n12\n</parameter>\n<parameter=n>\n3\n</parameter>\n<parameter=b>\n"
              "True\n</parameter>\n<parameter=l>\n[1, \"x\"]\n</parameter>\n<parameter=o>\nnull\n</parameter>\n</function>\n"
              "</tool_call>\n<tool_call>\n<function=g>\n</function>\n</tool_call>\n");
    two_calls(ReplyStyle::HermesJson, "Hi\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"s\":\"12\",\"n\":3,\"b\":true,"
                                      "\"l\":[1,\"x\"],\"o\":null}}\n</tool_call>\n<tool_call>\n{\"name\":\"g\"}\n</tool_call>");
    two_calls(ReplyStyle::Mistral, "Hi[TOOL_CALLS]f[ARGS]{\"s\": \"12\", \"n\": 3, \"b\": true, \"l\": [1, \"x\"], \"o\": null}"
                                   "[TOOL_CALLS]g[ARGS]{}");
    two_calls(ReplyStyle::DeepSeek,
              "Hi\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"s\" string=\"true\">12</｜DSML｜ parameter>\n"
              "<｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"b\" string=\"false\">true"
              "</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"l\" string=\"false\">[1, \"x\"]</｜DSML｜ parameter>\n"
              "<｜DSML｜ parameter name=\"o\" string=\"false\">null</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"g\">\n"
              "</｜DSML｜ invoke>\n</｜DSML｜ calls>");
    const std::string muse = " to=self<|message|>think\n<|eom|><|start|>assistant to=commentary<|message|>Hi<|eom|><|start|>assistant to=f"
        "<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">12</atem:parameter>\n"
        "<atem:parameter name=\"n\">3</atem:parameter>\n<atem:parameter name=\"b\">true</atem:parameter>\n"
        "<atem:parameter name=\"l\">[1, \"x\"]</atem:parameter>\n<atem:parameter name=\"o\">null</atem:parameter>\n</atem:invoke>\n"
        "</atem:function_calls><|eom|><|start|>assistant to=g<|message|><atem:function_calls>\n<atem:invoke name=\"g\">\n"
        "</atem:invoke>\n</atem:function_calls>";
    two_calls(ReplyStyle::Muse, muse);
    REQUIRE(parse(ReplyStyle::Muse, muse).reasoning == "think");
}

void text_tests() {
    // Text around reasoning keeps its own blanks; markers that never complete stay text.
    auto r = parse(ReplyStyle::QwenXml, "<think>\na b\n</think>\n\nx < y <tool \n z\n");
    REQUIRE(r.reasoning == "a b" && r.text == "x < y <tool \n z\n" && r.calls.empty());
    r = parse(ReplyStyle::Mistral, "[THINK]why[/THINK]so [1]");
    REQUIRE(r.reasoning == "why" && r.text == "so [1]");
    r = parse(ReplyStyle::Gemma, "<|channel>thought\n<channel|>ok");
    REQUIRE(r.reasoning.empty() && r.text == "ok");
    r = parse(ReplyStyle::Muse, " to=user<|message|>a <b>\n");
    REQUIRE(r.text == "a <b>\n");
    r = parse(ReplyStyle::Muse, " to=commentary<|message|>a<|eom|><|start|>assistant to=user<|message|>b");
    REQUIRE(r.text == "a\n\nb");
    r = parse(ReplyStyle::Plain, "<tool_call>x</tool_call>");
    REQUIRE(r.text == "<tool_call>x</tool_call>");
    // Without tools a call is text, and so are cut-off and unreadable ones.
    const std::string call = "<tool_call>\n<function=g>\n</function>\n</tool_call>";
    REQUIRE(parse(ReplyStyle::QwenXml, call, {}).text == call);
    for (const auto* broken : {"<tool_call>\n<function=f>\n<parameter=s>\n1", "<tool_call>oops</tool_call>"}) {
        r = parse(ReplyStyle::QwenXml, broken);
        REQUIRE(r.calls.empty() && r.text == broken);
    }
    REQUIRE(parse(ReplyStyle::Mistral, "[TOOL_CALLS]f[ARGS]{\"s\": \"").calls.empty());
    REQUIRE(parse(ReplyStyle::Gemma, "<|tool_call>call:f{s:}<tool_call|>").calls.empty());
    // A value may hold the tag that ends it.
    r = parse(ReplyStyle::QwenXml, "<tool_call>\n<function=f>\n<parameter=s>\n\na</parameter>b\n\n</parameter>\n</function>\n</tool_call>");
    REQUIRE(r.calls.size() == 1 && r.calls[0].arguments == R"({"s":"\na</parameter>b\n"})");
    REQUIRE(json::serialize(json::parse("\"a\\u0001\\n\\\"\"")) == "\"a\\u0001\\n\\\"\"");
}

void prompt_tests() {
    const std::vector<ChatMessage> chat{{"user", "q"}, {"assistant", "", {{"1", "f", R"({"z":"a","b":[1,2]})"}}}, {"tool", "r", {}, "f"}};
    const auto prompt = [&](std::string_view jinja) { return format_chat(chat, jinja, "", true, tools); };
    REQUIRE(prompt("<|turn>").ends_with("<|tool_call>call:f{b:[1,2],z:<|\"|>a<|\"|>}<tool_call|>"
                                        "<|tool_response>response:f{value:<|\"|>r<|\"|>}<tool_response|>"));
    REQUIRE(prompt("<|im_start|><function=").ends_with("</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nr\n"
                                                       "</tool_response><|im_end|>\n<|im_start|>assistant\n"));
    REQUIRE(prompt("[INST][MODEL_SETTINGS]").ends_with("[TOOL_CALLS]f[ARGS]{\"z\": \"a\", \"b\": [1, 2]}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]"));
    bool threw = false;
    try { (void)prompt("<start_of_turn>"); } catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);
    // A demanded call is parsed together with its opening, which the prompt holds.
    for (const auto& [style, rest] : {std::pair{ReplyStyle::Gemma, "s:1}<tool_call|>"},
                                      std::pair{ReplyStyle::QwenXml, "<parameter=s>\n1\n</parameter>\n</function>\n</tool_call>"},
                                      std::pair{ReplyStyle::Mistral, "{\"s\":\"1\"}"}}) {
        const auto r = parse(style, call_opening(style, "f") + rest);
        REQUIRE(r.calls.size() == 1 && r.calls[0].name == "f" && r.text.empty());
    }
}

// The parts of the published templates that mofu goes by.
constexpr std::string_view gemma = "<|turn><|think|>enable_thinking<|channel>thought ns.prev_message_type == 'tool_response' and enable_thinking",
    qwen4 = "<|im_start|>tool '<think>' ('xhigh', 'high', 'low', 'off') Reasoning effort is set to <function=",
    qwen38 = "<|im_start|><function= last_query_index <tool_response> enable_thinking is defined and enable_thinking is false "
             "preserve_thinking is undefined or preserve_thinking is true "
             "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible "
             "alternatives, and prioritize correctness, consistency, and clarity in the final answer. "
             "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
    nemo = "[INST][MODEL_SETTINGS] ['low', 'high', 'max']",
    muse = "<|start|><|message|> {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}",
    deepseek = "<｜User｜> thinking_mode DSML (range 1-100, the higher the value";

void thinking_tests() {
    const auto near = [](std::string_view jinja, std::string_view wish) { return thinking_levels(jinja, "").nearest(wish); };
    REQUIRE(thinking_levels(gemma, "").names == (std::vector<std::string_view>{"off", "on"}) && thinking_levels(gemma, "").standard == "off");
    REQUIRE(thinking_levels(qwen4, "").standard == "off" && thinking_levels(qwen38, "").standard == "medium");
    REQUIRE(thinking_levels(nemo, "").standard == "high" && thinking_levels(muse, "").standard == "off");
    REQUIRE(thinking_levels("", "inkling2_loop").standard == "high" && thinking_levels("<|im_start|>", "").names.empty());
    // OpenAI's words go to the closest level, and never to off unless they say so.
    REQUIRE(near(gemma, "none") == "off" && near(gemma, "minimal") == "on" && near(gemma, "max") == "on");
    REQUIRE(near(qwen4, "minimal") == "low" && near(qwen4, "medium") == "high" && near(qwen4, "on") == "high" && near(qwen4, "max") == "xhigh");
    REQUIRE(near(qwen38, "high") == "xhigh" && near(nemo, "off") == "low" && near(nemo, "medium") == "high");
    REQUIRE(near(deepseek, "medium") == "high" && near(deepseek, "max") == "max" && near("", "low").empty());
    REQUIRE(thinking_levels("", "inkling").nearest("off") == "none" && thinking_levels("", "inkling").nearest("max") == "xhigh");
    bool threw = false;
    try { (void)near(gemma, "lots"); } catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);
    threw = false;
    try { (void)format_chat(std::vector<ChatMessage>{{"user", "q"}}, gemma, "", true, {}, nullptr, {}, "low"); }
    catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);

    const std::vector<ChatMessage> chat{{"system", "S"}, {"user", "q"}, {"assistant", "a", {}, "", "old"}, {"user", "r"}};
    const auto prompt = [&](std::string_view jinja, std::string_view level) { return format_chat(chat, jinja, "", true, {}, nullptr, {}, level); };
    REQUIRE(prompt(gemma, "on") == "<bos><|turn>system\n<|think|>\nS<turn|>\n<|turn>user\nq<turn|>\n<|turn>model\na<turn|>\n"
                                   "<|turn>user\nr<turn|>\n<|turn>model\n");
    REQUIRE(prompt(gemma, "off") == prompt(gemma, "") && prompt(gemma, "").ends_with("<|turn>model\n<|channel>thought\n<channel|>"));
    REQUIRE(prompt(qwen4, "low").starts_with("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"));
    REQUIRE(prompt(qwen4, "low").ends_with("assistant\n<think>old</think>a<|im_end|>\n<|im_start|>user\nr<|im_end|>\n<|im_start|>assistant\n<think>"));
    REQUIRE(prompt(qwen4, "").ends_with("<|im_start|>assistant\n<think></think>"));
    REQUIRE(prompt(qwen38, "low").starts_with("<|im_start|>system\nReasoning effort is set to low. Keep"));
    REQUIRE(prompt(qwen38, "medium") == prompt(qwen38, "") && prompt(qwen38, "").starts_with("<|im_start|>system\nS<|im_end|>\n"));
    REQUIRE(prompt(qwen38, "").find("<think>\nold\n</think>\n\na") != std::string::npos && prompt(qwen38, "").ends_with("<think>\n"));
    REQUIRE(prompt(qwen38, "off").ends_with("<think>\n\n</think>\n\n"));
    REQUIRE(prompt(nemo, "max").find("{\"reasoning_effort\": \"max\"}") != std::string::npos);
    REQUIRE(prompt(muse, "medium").find("Reasoning strength: 32.") != std::string::npos && prompt(muse, "medium").ends_with("<|start|>assistant"));
    REQUIRE(prompt(muse, "off").ends_with("<|start|>assistant to=user<|message|>"));
    REQUIRE(prompt(deepseek, "max") == "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100, the higher the value, the more "
        "thorough the reasoning)\n\nS<｜User｜>q<｜Assistant｜></think>a<｜end▁of▁sentence｜><｜User｜>r<｜Assistant｜><think>");
    REQUIRE(prompt(deepseek, "").starts_with("<｜begin▁of▁sentence｜><｜System｜>S<｜User｜>") && prompt(deepseek, "").ends_with("<｜Assistant｜></think>"));

    // Between a call and its answer the thoughts stay, and Gemma goes on with one.
    const std::vector<ChatMessage> loop{{"user", "q"}, {"assistant", "", {{"1", "g", "{}"}}, "", "why"}, {"tool", "r", {}, "g"}};
    REQUIRE(format_chat(loop, gemma, "", true, tools, nullptr, {}, "on").ends_with(
        "<|turn>model\n<|channel>thought\nwhy\n<channel|><|tool_call>call:g{}<tool_call|><|tool_response>response:g{value:<|\"|>r<|\"|>}"
        "<tool_response|><|channel>thought\n"));

    // The client may leave out the tools when it sends the answer to a call (#7). The prompt then opens the message to the user,
    // as the parser takes the reply for plain text.
    REQUIRE(format_chat(loop, muse, "", true, {}, nullptr, {}, "off").ends_with("</tool_output><|eot|><|start|>assistant to=user<|message|>"));
    REQUIRE(format_chat(loop, muse, "", true, {}, nullptr, {}, "").ends_with("<|start|>assistant to=user<|message|>"));
    REQUIRE(format_chat(loop, muse, "", true, {}, nullptr, {}, "low").ends_with("<|eot|><|start|>assistant"));
    REQUIRE(format_chat(loop, muse, "", true, tools, nullptr, {}, "off").ends_with("<|eot|><|start|>assistant"));

    // Muse may think even without tools: the reply opens with a header, and prose in any message is text.
    const auto r = parse(ReplyStyle::Muse, " to=self<|message|>why<|eom|><|start|>assistant to=user<|message|>Hi", {}, true);
    REQUIRE(r.reasoning == "why" && r.text == "Hi" && r.calls.empty());
    REQUIRE(parse(ReplyStyle::Muse, " to=user<|message|>Hi", {}, true).text == "Hi");
    REQUIRE(ReplyParser::visible(ReplyStyle::Muse, false).empty() && ReplyParser::visible(ReplyStyle::Muse, false, true).size() == 3);
}

int main() {
    try {
        thinking_tests();
        call_tests();
        text_tests();
        prompt_tests();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    std::cout << "chat tests passed\n";
}
