"""Renders the conversations of qwen35_chat_goldens.inc with the chat template inside a Qwen3.5 GGUF.

usage: python tests/qwen35_chat_goldens.py MODEL.gguf > tests/qwen35_chat_goldens.inc
Needs jinja2. The options are those of transformers' apply_chat_template.
"""
import json
import struct
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment


def chat_template(path):
    with open(path, "rb") as f:
        read = lambda form: struct.unpack("<" + form, f.read(struct.calcsize("<" + form)))[0]
        text = lambda: f.read(read("Q")).decode("utf8", "replace")
        scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                kind, count = read("I"), read("Q")
                return [value(kind) for _ in range(count)]
            return read(scalars[kind])

        assert f.read(4) == b"GGUF"
        read("I"), read("Q")
        for _ in range(read("Q")):
            key = text()
            found = value(read("I"))
            if key == "tokenizer.chat_template":
                return found
    raise SystemExit("no chat template")


TOOLS = [
    {"type": "function", "function": {"name": "weather", "description": "Wetter für <Ort> & \"mehr\"", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "clock"}},
]


def call(name, **arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


user = lambda text: {"role": "user", "content": text}
system = lambda text: {"role": "system", "content": text}
tool = lambda text: {"role": "tool", "content": text}
assistant = lambda text, **more: {"role": "assistant", "content": text, **more}

CASES = [
    ([user("Hi")], None),
    ([system("  Be brief.\n"), user("\n 안녕 😀 \n")], None),
    ([system(""), user("a")], None),
    # Earlier thoughts go, wherever they were stored.
    ([user("1"), assistant("<think>\nold\n</think>\n\nA"), user("2"), assistant("B", reasoning_content="old"), user("3")], None),
    # Without the opening marker, as a reply to an open thought comes back.
    ([user("1"), assistant("old\n</think>\n\nA\n"), user("2")], None),
    # A prompt that ends in an answer keeps its thoughts.
    ([user("1"), assistant("\n\nsee\n</think>\n\n\nA")], None),
    ([user("Q")], TOOLS),
    ([system(" S "), user("Q"), assistant("", reasoning_content=" look it up \n", tool_calls=[call("weather", city="Köln", days=3)]),
      tool(" 12 °C\n")], TOOLS),
    ([user("Q"), assistant("Two calls.", tool_calls=[
        call("weather", city="a\nb", days=1.5, on=True, off=False, none=None, list=[1, "x", None], map={"k": "ä", "n": {}}), call("clock")]),
      tool("r1"), tool("r2"), assistant("Done."), user("Next")], TOOLS),
    ([user("Q"), assistant("x", tool_calls=[call("clock")]), user("<tool_response>\n12:00\n</tool_response>"), assistant("y")], TOOLS),
    ([user("Q"), assistant("", tool_calls=[call("clock")]), tool("12:00"), assistant("It is noon.", reasoning_content="t"),
      user("Thanks")], None),
]


def main():
    sys.stdout.reconfigure(encoding="utf8", newline="\n")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)

    def fail(message):
        raise ValueError(message)

    env.globals["raise_exception"] = fail
    template = env.from_string(chat_template(sys.argv[1]))
    print("// Written by qwen35_chat_goldens.py: messages, tools, and the prompt without the opening of the next reply.")
    for messages, tools in CASES:
        text = template.render(messages=messages, tools=tools, add_generation_prompt=False)
        parts = [json.dumps(messages, ensure_ascii=False), json.dumps(tools, ensure_ascii=False) if tools else "[]", text]
        print("{" + ",\n ".join('R"GOLD(' + part + ')GOLD"' for part in parts) + "},")


main()
