// Written by qwen35_chat_goldens.py: messages, tools, and the prompt without the opening of the next reply.
{R"GOLD([{"role": "user", "content": "Hi"}])GOLD",
 R"GOLD([])GOLD",
 R"GOLD(<|im_start|>user
Hi<|im_end|>
)GOLD"},
{R"GOLD([{"role": "system", "content": "  Be brief.\n"}, {"role": "user", "content": "\n 안녕 😀 \n"}])GOLD",
 R"GOLD([])GOLD",
 R"GOLD(<|im_start|>system
Be brief.<|im_end|>
<|im_start|>user
안녕 😀<|im_end|>
)GOLD"},
{R"GOLD([{"role": "system", "content": ""}, {"role": "user", "content": "a"}])GOLD",
 R"GOLD([])GOLD",
 R"GOLD(<|im_start|>system
<|im_end|>
<|im_start|>user
a<|im_end|>
)GOLD"},
{R"GOLD([{"role": "user", "content": "1"}, {"role": "assistant", "content": "<think>\nold\n</think>\n\nA"}, {"role": "user", "content": "2"}, {"role": "assistant", "content": "B", "reasoning_content": "old"}, {"role": "user", "content": "3"}])GOLD",
 R"GOLD([])GOLD",
 R"GOLD(<|im_start|>user
1<|im_end|>
<|im_start|>assistant
A<|im_end|>
<|im_start|>user
2<|im_end|>
<|im_start|>assistant
B<|im_end|>
<|im_start|>user
3<|im_end|>
)GOLD"},
{R"GOLD([{"role": "user", "content": "1"}, {"role": "assistant", "content": "old\n</think>\n\nA\n"}, {"role": "user", "content": "2"}])GOLD",
 R"GOLD([])GOLD",
 R"GOLD(<|im_start|>user
1<|im_end|>
<|im_start|>assistant
A<|im_end|>
<|im_start|>user
2<|im_end|>
)GOLD"},
{R"GOLD([{"role": "user", "content": "1"}, {"role": "assistant", "content": "\n\nsee\n</think>\n\n\nA"}])GOLD",
 R"GOLD([])GOLD",
 R"GOLD(<|im_start|>user
1<|im_end|>
<|im_start|>assistant
<think>
see
</think>

A<|im_end|>
)GOLD"},
{R"GOLD([{"role": "user", "content": "Q"}])GOLD",
 R"GOLD([{"type": "function", "function": {"name": "weather", "description": "Wetter für <Ort> & \"mehr\"", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "clock"}}])GOLD",
 R"GOLD(<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "weather", "description": "Wetter für <Ort> & \"mehr\"", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "clock"}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT><|im_end|>
<|im_start|>user
Q<|im_end|>
)GOLD"},
{R"GOLD([{"role": "system", "content": " S "}, {"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "reasoning_content": " look it up \n", "tool_calls": [{"type": "function", "function": {"name": "weather", "arguments": {"city": "Köln", "days": 3}}}]}, {"role": "tool", "content": " 12 °C\n"}])GOLD",
 R"GOLD([{"type": "function", "function": {"name": "weather", "description": "Wetter für <Ort> & \"mehr\"", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "clock"}}])GOLD",
 R"GOLD(<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "weather", "description": "Wetter für <Ort> & \"mehr\"", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "clock"}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>

S<|im_end|>
<|im_start|>user
Q<|im_end|>
<|im_start|>assistant
<think>
look it up
</think>

<tool_call>
<function=weather>
<parameter=city>
Köln
</parameter>
<parameter=days>
3
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
12 °C
</tool_response><|im_end|>
)GOLD"},
{R"GOLD([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "Two calls.", "tool_calls": [{"type": "function", "function": {"name": "weather", "arguments": {"city": "a\nb", "days": 1.5, "on": true, "off": false, "none": null, "list": [1, "x", null], "map": {"k": "ä", "n": {}}}}}, {"type": "function", "function": {"name": "clock", "arguments": {}}}]}, {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"}, {"role": "assistant", "content": "Done."}, {"role": "user", "content": "Next"}])GOLD",
 R"GOLD([{"type": "function", "function": {"name": "weather", "description": "Wetter für <Ort> & \"mehr\"", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "clock"}}])GOLD",
 R"GOLD(<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "weather", "description": "Wetter für <Ort> & \"mehr\"", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "clock"}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT><|im_end|>
<|im_start|>user
Q<|im_end|>
<|im_start|>assistant
Two calls.

<tool_call>
<function=weather>
<parameter=city>
a
b
</parameter>
<parameter=days>
1.5
</parameter>
<parameter=on>
True
</parameter>
<parameter=off>
False
</parameter>
<parameter=none>
None
</parameter>
<parameter=list>
[1, "x", null]
</parameter>
<parameter=map>
{"k": "ä", "n": {}}
</parameter>
</function>
</tool_call>
<tool_call>
<function=clock>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
r1
</tool_response>
<tool_response>
r2
</tool_response><|im_end|>
<|im_start|>assistant
Done.<|im_end|>
<|im_start|>user
Next<|im_end|>
)GOLD"},
{R"GOLD([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "x", "tool_calls": [{"type": "function", "function": {"name": "clock", "arguments": {}}}]}, {"role": "user", "content": "<tool_response>\n12:00\n</tool_response>"}, {"role": "assistant", "content": "y"}])GOLD",
 R"GOLD([{"type": "function", "function": {"name": "weather", "description": "Wetter für <Ort> & \"mehr\"", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "clock"}}])GOLD",
 R"GOLD(<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "weather", "description": "Wetter für <Ort> & \"mehr\"", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "clock"}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT><|im_end|>
<|im_start|>user
Q<|im_end|>
<|im_start|>assistant
<think>

</think>

x

<tool_call>
<function=clock>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
12:00
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

y<|im_end|>
)GOLD"},
{R"GOLD([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "clock", "arguments": {}}}]}, {"role": "tool", "content": "12:00"}, {"role": "assistant", "content": "It is noon.", "reasoning_content": "t"}, {"role": "user", "content": "Thanks"}])GOLD",
 R"GOLD([])GOLD",
 R"GOLD(<|im_start|>user
Q<|im_end|>
<|im_start|>assistant
<tool_call>
<function=clock>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
12:00
</tool_response><|im_end|>
<|im_start|>assistant
It is noon.<|im_end|>
<|im_start|>user
Thanks<|im_end|>
)GOLD"},
