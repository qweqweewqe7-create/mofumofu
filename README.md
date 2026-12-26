<div align="center">

<img src="assets/hero.webp" width="760" alt="mofumofu mascot hugging a cushion by a sunlit window" />

# mofumofu

**A native Windows GGUF & FITQ inference engine for AMD Radeon RDNA 4 GPUs, with a built-in web UI and an OpenAI-compatible API.**

[![Release v0.3.1](https://img.shields.io/badge/release-v0.3.1-f0604d)](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.3.1)
![Windows x64](https://img.shields.io/badge/Windows-x64-0078d4)
![AMD RDNA 4 gfx1200 / gfx1201](https://img.shields.io/badge/AMD_RDNA_4-gfx1200%2F1201-c8102e)
![ROCm 10.4 bundled](https://img.shields.io/badge/ROCm_10.4-bundled-2d7d46)
[![License MIT](https://img.shields.io/badge/license-MIT-6e7b8f)](LICENSE)

**English** | [한국어](README.ko.md)

**[Download v0.3.1](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.3.1)** · [Quick start](#quick-start) · [Performance](#performance) · [Supported models](#supported-models) · [Current limits](#current-limits)

</div>

<p align="center">
  <img src="assets/webui-preview.png" alt="The mofumofu web UI after a two-turn chat with Gemma 4 26B, showing VRAM use, generation speed, time to first token and the number of accepted draft tokens." />
</p>

<p align="center"><sub>Built-in web UI running Gemma 4 26B A4B + MTP draft at temperature 0.7 on a single RX 9070 XT. Short-reply speeds vary widely; see <a href="#performance">Performance</a> for measured averages.</sub></p>

## Highlights

- **Fast on a single 16 GB card.** On one RX 9070 XT, Gemma 4 26B A4B writes **291 tok/s** with its MTP draft, against 222 tok/s for the best `llama.cpp` setup on the same inputs.
- **New in v0.3.0 — Qwen3.5 (Dense & MoE), Inkling-2-Mini, and Muse FITQ-Lightning.**
  - **`qwen35` & `qwen35moe`** (Dense 4B/9B/27B and MoE 35B-A3B/122B-A10B): on one RX 9070 XT, **Qwen3.5-9B** runs at **4,016 PP / 92.7 TG** (128K: **2,915 PP / 69.4 TG**), and **Qwen3.5-35B-A3B** reaches **7,360 PP / 130.8 TG** at 4K (32K: **6,579 PP / 117.4 TG**).
  - **`Inkling-2-Mini`** (`inkling2_loop` NVFP4/Q8_0): native RDNA 4 loop-transformer backend reaching **3,667 PP / 106.2 TG** at 4K on a single RX 9070 XT (**3,998 PP / 83.0 TG** dual 100% VRAM).
  - **`Muse-Glimmer-1.5-30B-FITQ-Lightning` (`t4`, 12.65 GiB) + FITQ `5l-kor` / `3l-kor` DFlash-2**: runs the 30B dense model **with DFlash-2 drafting on a single 16 GB GPU** (`t4` target-only **35.7 tok/s** up to 282K ctx; `+5l-kor` +718 MiB reaches **52.5 tok/s** Korean / **100.5 tok/s** Python code / **89.4 tok/s** sampled chat, bit-identical greedy output).
  - **2.3× faster Gemma 4 D512 long-context attention**: rotated-K panel optimization with zero extra VRAM boosts Gemma 4 26B single-GPU prefill by **+20% at 42K (5,134 tok/s)**, **+54% at 177K (3,239 tok/s)**, and **+63% at 256K (2,575 tok/s)**, bit-identical.
- **Native MoE engine for 64 GB PCs.** The built-in `qwen4exp` engine runs **Qwen4-35B-A3B** at **155 tok/s** and **Qwen3.8-Flash-Next (QFN)** at **95 tok/s** on one 16 GB GPU, both with drafts. A second RDNA 4 GPU takes QFN to **126 tok/s**.
- **Speculative decoding in normal chat.** Gemma 4 / Qwen4 / NemoChonk MTP drafts and Muse-Glimmer (GGUF & FITQ) / QFN DFlash-2 drafts all work with `temperature`, `top_k`, `top_p`, `min_p` and `repeat_penalty`. Exact rejection sampling preserves the target model's output distribution.
- **Tool calling, JSON output, and image input.** The OpenAI API supports `tool_calls` and grammar-constrained `response_format` (`json_object` / `json_schema`), streamed or not, and works with clients such as Open WebUI. With `--mmproj`, **Gemma 4 26B/31B**, **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next**, **Muse-Glimmer** and **NemoChonk** also read images.
- **Fast long context up to 512K–1M.** Context limits follow each model's GGUF ceiling (up to 1M). On a single RX 9070 XT, **Qwen4-35B-A3B** sustains **4,325 tok/s PP** and **138–142 tok/s TG** at **500K** tokens; **Gemma 4 26B** Elastic KV keeps **174 tok/s** at 4K even with `--ctx 262144`. Mixed dual-GPU setups (RX 9070 XT + RX 9060 XT) are also supported.
- **One ~66 MB download.** Engine, web UI, API server, ROCm 10.4 runtime and Visual C++ runtime ship in a single standalone ZIP — no toolkit installation required.

## Quick Start

1. Download **`mofu-0.3.1-win64-rdna4-standalone.zip`** (~66 MB) from the [v0.3.1 release](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.3.1) and unzip it. All you need besides is a current AMD graphics driver. *(Binaries are not code-signed, so Windows SmartScreen may show a one-time warning on first run.)*
2. Download a GGUF model (models are not included in the ZIP). On a single 16 GB GPU, [`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/main/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf) is a great starting point.
3. Open PowerShell in the unzipped folder:

```powershell
.\mofu.exe doctor                                                  # check GPUs, memory and CPU
$model = 'D:\models\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf'        # your model path
.\mofu.exe serve $model                                            # start the web UI and API
```

4. Open **http://127.0.0.1:8080**.

To enable speculative decoding in chat, download the matching [MTP draft](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/main/mtp-gemma-4-26B-A4B-it.gguf) and pass `--draft`:

```powershell
.\mofu.exe serve $model --draft 'D:\models\mtp-gemma-4-26B-A4B-it.gguf'
```

## Performance

Speeds are in `tok/s`: **TG** is generation, **PP** is prompt processing. All numbers come from [SpeedBench](https://github.com/gpdev-Pilcothink/SpeedBench), which measures both engines through the same OpenAI API with the same inputs.

![Bar charts of generation speed. The tables below hold the same numbers.](assets/speed-021-en.png)

### One RX 9070 XT 16 GB

| Model | Draft | mofumofu TG | llama.cpp TG | Ratio | mofumofu PP | llama.cpp PP |
|---|---|---:|---:|---:|---:|---:|
| **Gemma 4 26B A4B** (`QAT Q4_K_XL`) | MTP | **291** | 222 | **1.31×** | 6,027 | 4,197 |
| **Qwen4-35B-A3B** (`Q4_K_XL`) | MTP | **154.6** | 69.6 | **2.22×** | 4,369 | 1,437 |
| **Qwen3.8-Flash-Next** (`IQ3_S`) | DFlash-2 | **95.2** | 21.4 | **4.44×** | 2,288 | 320 |
| **NemoChonk-Nano-95B** (`MXFP4`) | MTP | **80.1** | 25.9 | **3.09×** | 951 | 1,130 |
| **Muse-Glimmer-1.5-30B** (`Q4_K_XL`) | — | **35.8** | 37.1 | 0.96× | 1,609 | 1,331 |
| **DeepSeek-V4.1-Flash** (`IQ2_XXS`) | — | **24.0** | 9.3 | **2.57×** | 320 | 213 |

### RX 9070 XT 16 GB + RX 9060 XT 16 GB

| Model | Draft | mofumofu TG | llama.cpp TG | Ratio | mofumofu PP | llama.cpp PP |
|---|---|---:|---:|---:|---:|---:|
| **Gemma 4 31B** (`QAT Q4_K_XL`) | MTP | **84.5** | 23.1 | **3.66×** | 1,331 | 563 |
| **Muse-Glimmer-1.5-30B** (`Q4_K_XL`) | DFlash-2 | **110.7** | 52.6 | **2.10×** | 1,548 | 911 |
| **Qwen3.8-Flash-Next** (`IQ3_S`) | DFlash-2 | **126.1** | — | — | 2,326 | — |
| **NemoChonk-Nano-95B** (`MXFP4`) | MTP | **72.7** | — | — | 1,066 | — |
| **DeepSeek-V4.1-Flash** (`IQ2_XXS`) | — | **25.8** | — | — | 428 | — |

- MoE models are meant for one GPU, dense models gain most from two. Qwen3.8-Flash-Next uses the second GPU only with `--secondary ID`; NemoChonk is faster on one card in this test (`--secondary -1`).
- `—` in a llama.cpp column means not measured.

<details>
<summary>Test conditions</summary>

- Windows 11, 16-core CPU, 192 GB RAM. The RX 9070 XT has no display attached, the RX 9060 XT drives the desktop.
- Mean of eight workloads with real data (prose, code, JSON, random, literature, pattern, math, reasoning): 2,048 tokens in, up to 256 out, three rounds each after a warm-up, seed 20261224, temperature 0, 32K context, thinking off (NemoChonk always thinks a little).
- Both engines read the same GGUF files and got the same prompts with the same token counts. For Muse-Glimmer, llama.cpp used a template that writes mofumofu's prompt.
- Each engine is shown with drafts on or off, whichever was faster. llama.cpp is the official b13578, Vulkan or ROCm, with the fastest settings found (KV type, batch size, memory mapping, expert placement).
- This llama.cpp build cannot load the DFlash-2 drafter of Qwen3.8-Flash-Next, so its number is without a draft.

</details>

### Drafts in normal chat

MTP and DFlash-2 also work with sampling. At `temp 0.7, top-p 0.9` on one RX 9070 XT: Gemma 4 26B 181 → **247**, Qwen4-35B-A3B 133 → **158**, Qwen3.8-Flash-Next 70 → **89**; on both cards: Gemma 4 31B 42.5 → **84**, Muse-Glimmer 47.5 → **66** tok/s. Short chat prompts, up to 256 tokens each. A sampled reply can differ from the one without a draft at the same seed, but it follows the same probability distribution.

### New in v0.3.0 (One RX 9070 XT 16 GB, Q8_0 KV, Greedy)

| Model | Prompt / Workload | Draft | PP | TG | VRAM |
|---|---|---|---:|---:|---:|
| **Qwen3.5-9B** (`UD-Q4_K_XL`) | 4K / 32K / 128K | — | **4,016** / 3,689 / 2,915 | **92.7** / 86.1 / 69.4 | 6.2–8.2 GiB |
| **Qwen3.5-35B-A3B** (`UD-Q4_K_XL`) | 4K / 32K | — | **7,360** / 6,579 | **130.8** / 117.4 | 14.5 GiB |
| **Inkling-2-Mini** (`UD-Q4_K_XL`) | 4K / 32K (single) | — | **3,667** / 3,517 | **106.2** / 86.7 | 14.6 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | 4K / 32K / 110K | — | **1,450** / 1,297 / 1,009 | **34.8** / 33.1 / 29.3 | 13.1–13.8 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | Korean / Python code (128 tok) | **FITQ `5l-kor`** (+718 MiB) | 1,156 / 1,068 | **52.5** / **100.5** | 13.9 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | Korean / Python code (128 tok) | **FITQ `3l-kor`** (+310 MiB) | 1,169 / 1,056 | **48.0** / **81.7** | 13.5 GiB |

### Long context

| Model | GPUs | Prompt | PP | TG |
|---|---|---:|---:|---:|
| **Gemma 4 26B A4B** + MTP *(0.3.0 D512)* | Single | 42K | **5,134** *(+20%)* | **246–255** |
| | | 177K | **3,239** *(+54%)* | **143–154** |
| | | 256K | **2,575** *(+63%)* | — |
| **Qwen4-35B-A3B** + MTP *(0.2.2)* | Single | 44K | 6,069 | **178–179** |
| | | 184K | 5,443 | **155–156** |
| | | 500K | 4,325 | **138–142** |
| **Qwen3.8-Flash-Next** + DFlash-2 | Single | 44K | 2,058 | **54–63** |
| | | 184K | 1,244 | **53–60** |
| | Dual | 44K | 2,092 | **74–85** |
| | | 184K | 1,250 | **70–77** |
| **NemoChonk-Nano-95B** + MTP *(0.2.2)* | Single | 500K | 1,069 | **64–65** |
| | Dual | 256K | 1,255 | **73–75** |
| | | 500K | 1,156 | **66–67** |

500K rows use `--ctx 524288`; earlier rows use `--ctx 262144` (200K for Qwen4 44K/184K). The TG range covers the first answer after the prompt and a repeated/follow-up reply. In 0.2.0, without drafts: Gemma 4 26B wrote 106 tok/s after 256K, Muse-Glimmer 29.9 after 256K on two GPUs, DeepSeek-V4.1-Flash 18.4 after 128K on two GPUs.

- **Elastic KV (Gemma 4 26B)**: lends unused KV memory to model weights and takes it back only as the conversation grows, so a large `--ctx` does not slow down short chats.
- **Packed 4-bit KV (DeepSeek-V4.1-Flash)**: fits 131,072 tokens of KV cache and index keys into **115 MiB**.
- **Q8_0 KV by default**: enabled on Muse-Glimmer and NemoChonk.
- **64 GB PCs (simulated)**: planned for 64 GB with `--host-limit` on the 192 GB test PC, Qwen3.8-Flash-Next (`IQ3_S`) kept full speed with 11 GB used by other apps and **75–80 tok/s** with 21 GB. Results from real 32 GB and 64 GB PCs are very welcome.

## Supported Models

| Model | Architecture | Single 16 GB | Dual 16 + 16 GB | Images (`--mmproj`) | Sampled chat draft | Greedy draft |
|---|---|---|---|---|---|---|
| **Gemma 4 26B A4B** | `gemma4` MoE | Yes | Uses 1 GPU | **Yes** | MTP / Lookup | MTP / Lookup |
| **Gemma 4 31B** | `gemma4` dense | No (20 GB+ needed) | Yes | **Yes** | MTP / Lookup | MTP / Lookup |
| **Qwen4-35B-A3B** | `qwen4exp` | [Yes](PORTS.md#qfn-and-qwen4-35b-a3b) (64 GB RAM best; 32 GB slower) | — | **Yes** | Built-in MTP | Built-in MTP |
| **Qwen3.8-Flash-Next (QFN)** | `qwen4exp` | [Yes](PORTS.md#qfn-and-qwen4-35b-a3b) (64 GB RAM mostly free best; 32 GB+ slower) | [With `--secondary ID`](docs/second-gpu-experts.md) | **Yes** | DFlash-2 | DFlash-2 |
| **Qwen3.5** (4B / 9B / 27B) & **Qwen3.5-MoE** (35B-A3B / 122B-A10B) | `qwen35`, `qwen35moe` | Yes | Yes | No | — | — |
| **Inkling-2-Mini** | `inkling2_loop` (`NVFP4`) | Yes | Yes (100% VRAM) | No | — | — |
| **Muse-Glimmer-1.5-30B** (GGUF & **FITQ `t4`**) | `muse` dense | Yes (**FITQ + `5l-kor`/`3l-kor`**) | Yes (GGUF TP2) | **Yes** (GGUF) | DFlash-2 (GGUF & FITQ) | DFlash-2 / Lookup |
| **NemoChonk-Nano-95B** | `nemochonk` MoE | Yes | Yes | **Yes** | MTP-1 | MTP-1 |
| **DeepSeek-V4.1-Flash** | `deepseek41` MoE | Yes (RAM + SSD) | Yes | No | — | Lookup |
| **Generic Dense** | `llama`, `qwen2`, `qwen3`, `mistral` | Yes (`Q4_0`–`Q8_0`) | Yes | No | — | — |

- Speculative decoding is off by default, except **Qwen4-35B-A3B**, whose GGUF carries a built-in MTP layer. Pass `--draft FILE` for MTP or DFlash-2, or `--draft-lookup` for prompt lookup (choose one).
- Greedy-only methods require `temperature=0` and `repeat_penalty=1`; with sampling enabled, they fall back to the target model. Check `timings.draft_steps` and `timings.accepted_draft_tokens` in API responses to verify draft activity.
- **QFN DFlash-2** uses a GGUF drafter (`dflash` architecture, as produced by llama.cpp's `convert_hf_to_gguf.py`).
- **Generic Dense** passes CPU unit tests and GPU kernel benchmarks; broader community GGUF testing is ongoing.

## Web UI and OpenAI API

`mofu serve` starts both on the same port (`http://127.0.0.1:8080`).

- **Chat**: streams replies (with optional image attachments when `--mmproj` is loaded) and shows per-turn speed, TTFT, reused KV tokens and accepted draft tokens. Starts with the **Balanced** settings (`temperature 0.7`); click **Greedy** for `temperature 0`.
- **Dashboard**: live VRAM usage, Windows memory budgets per GPU, and recent request history.
- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` and `/api/status`, with SSE streaming, tool calling (`tool_calls`), and `reasoning_content`.

```powershell
# PowerShell 7.3 or later
curl.exe -s http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"mofu","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

With the OpenAI Python SDK, set `base_url="http://127.0.0.1:8080/v1"`. Pass your `--api-key` value as `api_key` if enabled, or any placeholder such as `api_key="local"`.

<details>
<summary>Request compatibility and browser access</summary>

**Requests.** `content` accepts a string, `null`, or an array of `text` and (with `--mmproj`) `image_url` parts. Images must be `data:image/...;base64,` URLs in any format Windows can decode (JPEG, PNG, WebP, GIF, BMP, TIFF, and HEIC with its codec); remote URLs are not fetched. The `developer` role maps to `system`, and `max_completion_tokens` overrides `max_tokens`. Without either, a chat reply may use the rest of the context (`/v1/completions`: 256 tokens). `tools` and `tool_choice` (`auto`, `none`, `required` or one function) work with each model's own call format, and `tool` messages carry the results back. The thinking part of a reply arrives as `reasoning_content`. Requests require `n = 1`. Responses include a `timings` object with speed, TTFT, KV reuse and draft stats.

**JSON output.** On `/v1/chat/completions`, set `response_format` to `{"type":"json_object"}` or `{"type":"json_schema","json_schema":{"name":"reply","strict":true,"schema":{...}}}`. The web UI Settings panel offers **Text** and **JSON object**. JSON Schema v1 supports scalar types and nullable type arrays, object properties and required keys, `additionalProperties`, homogeneous arrays with `items`, `minItems` and `maxItems`, `enum`, `const`, local `$ref` and `$defs`, `anyOf`, and `oneOf` with disjoint types or required discriminator values. Schema validation applies for every accepted `strict` setting. Invalid or unsupported schemas return HTTP 400 with `error.param` and a JSON Pointer in the message.

JSON output requires an empty `stop` and disabled tools. Describe the desired output and field meanings in the messages. The current backends use exact target-only sampling for these requests. Reasoning is streamed separately and `finish_reason: "stop"` guarantees a complete JSON value. A `"length"` result may be partial. Limits include 256 KiB per schema, 64 nested levels, 4,096 members or items per container, 16 KiB per key, 1,024 bytes per number and 1 MiB for JSON content.

**Browser access.** Without `--api-key`, browser requests are accepted only from the built-in web UI and loopback origins (`localhost`, `127.x`, `[::1]`), returning `403` for other sites or non-loopback `Host` names. Pass `--allow-origin http://mypc.lan:8080` (`*` allows all) to permit another page. With `--api-key`, any origin sending the key is allowed. Non-browser clients (`curl`, SDKs) omit `Origin`, so only the `Host` check applies.

</details>

## More Commands

```powershell
# Single prompt
.\mofu.exe $model -p "Explain RDNA 4 in two sentences." -n 128

# Console chat (/reset, /exit)
.\mofu.exe $model --chat --temp 0.7 --top-p 0.95 --min-p 0.05

# Image input: pass the model's mmproj file
.\mofu.exe serve $model --mmproj D:\models\mmproj-Qwen4-35B-A3B-BF16.gguf

# Qwen3.8-Flash-Next with a second RDNA 4 GPU for experts (IDs from `mofu doctor`)
.\mofu.exe serve $model --draft D:\models\qwen3.8-flash-next-dflash2.gguf --secondary 0

# Muse-Glimmer-1.5-30B FITQ-Lightning (t4) with FITQ 5L DFlash-2 on a single 16 GB GPU
.\mofu.exe serve D:\models\Muse-Glimmer-1.5-30B-FITQ-Lightning\t4 `
  --draft D:\models\Muse-Glimmer-1.5-30B-FITQ-Lightning\drafters\5l-kor\drafter.fitq

# Serve with a draft model and full 256K context
.\mofu.exe serve $model --draft D:\models\mtp-gemma-4-26B-A4B-it.gguf --ctx 262144
```

Already have the matching ROCm runtime (`amdhip64_7.dll`) on `PATH` and the [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)? Download the smaller **`mofu-0.3.1-win64-rdna4-bin.zip`** (~15 MB) instead.

## Current Limits

- **Hardware:** Windows 11 with RDNA 4 (`gfx1200`, `gfx1201`) only. Linux is not supported, and 32–64 GB RAM machines were tested via `--host-limit` simulation on a larger host (close other large apps before running Qwen models).
- **Memory:** Gemma 4 31B does not fit on a single 16 GB card. Driving a monitor from the compute GPU reduces usable VRAM.
- **Speculative decoding:** MTP, DFlash-2, and Gemma 4 `--draft-lookup` work with sampling. Prompt lookup on other models requires `temperature 0` and `repeat_penalty 1`.
- **Images:** not for DeepSeek and Generic Dense. Only via `mofu serve` (web UI and API). No audio or video.
- **API & concurrency:** Requests share one KV cache and run one at a time. First-time prefill of very long documents can take minutes.

## Reference

<details>
<summary>Command-line options</summary>

| Command / Flag | Description |
|---|---|
| `mofu --version` | Print the version |
| `mofu doctor [--json]` | Print RDNA 4 GPUs, WDDM pin budgets, CPU ISA, RAM/commit, calibration cache, and recommended GPU order |
| `mofu <model.gguf> -p "TEXT" [-n 256]` | Generate text from a prompt (uses GGUF chat template unless `--no-chat-template`) |
| `mofu <model.gguf> --chat` | Interactive multi-turn console chat (`/reset`, `/exit`) |
| `mofu serve <model.gguf> [--port 8080] [--api-key KEY] [--allow-origin URL]` | Start the OpenAI-compatible HTTP/SSE server and web UI |
| `--temp F --top-k N --top-p F --min-p F --repeat-penalty F --seed N` | Sampling controls (`--temp 0` uses zero-copy device greedy argmax) |
| `--stop STR` | Stop generation on string (repeatable) |
| `--draft FILE` | Speculative draft model (Gemma 4 31B/26B MTP, Muse-Glimmer DFlash-2, QFN DFlash-2, or opt-in NemoChonk MTP). All run with sampling |
| `--mmproj FILE` | `serve`: image input for Gemma 4 26B/31B, Qwen4-35B-A3B, Qwen3.8-Flash-Next (~0.3 GB VRAM and ~1 GB RAM), Muse-Glimmer and NemoChonk (~0.5 GB and ~3.5 GB); BF16/F16/F32 |
| `--image-max-tokens N` | Max tokens per image: `8–4096` (default `2048`, ~1450×1450 px; Muse-Glimmer on one GPU `1024`); Gemma 4: `70–1024` and `<= --batch` (default `1024`, ~1536×1536 px) |
| `--vision-device ID` | GPU ordinal used to encode images (default: primary) |
| `--draft-lookup` | Zero-VRAM prompt-lookup N-gram speculative decoding (Muse 30B, Gemma 4, DeepSeek) |
| `--muse-split R` | Override Muse TP2 small-GPU share (`0.20..0.50`; default `1/3` for `gfx1200+gfx1201`) |
| `--skip-calibrate` | Skip first-run calibration prompt and use architecture defaults |
| `--ctx N --batch N --threads N` | Context length, prefill chunk width, CPU worker threads |
| `--primary N --secondary M` | Explicit HIP device ordinals (`-1` disables secondary GPU). Qwen3.8-Flash-Next uses a second GPU only if you name it |
| `--placement frozen\|async\|epoch` | Expert residency policy for DeepSeek and NemoChonk |
| `--host-limit MIB` | Simulate a PC with this much RAM (Qwen models), or cap the RAM budget (other models) |
| `--plan-only` | Emit JSON placement plan without loading weights |
| `--tokens ... --steps N --repeat K --json OUT` | Deterministic token-ID benchmark and parity harness |

</details>

<details>
<summary>Hardware and Windows memory notes</summary>

- **Target GPUs**: AMD Radeon RX 9000 series (`gfx1200`, `gfx1201`). Auto-selection prefers `gfx1201` / calibrated highest-bandwidth compute GPU as primary and secondary display GPU as secondary. Override with `--primary N --secondary M` (`--secondary -1` forces single GPU).
- **Automatic single-GPU fallback**: when auto-selected dual-GPU placement does not fit, the planner retries each RDNA 4 GPU individually (fastest first) and picks the first one that fits. Explicit `--primary` / `--secondary` and TP2 split overrides are never replaced.
- **Display GPU reserve**: on a monitor-driving GPU, live DXGI WDDM budget/usage already account for the desktop, so the planner keeps **1 GiB** of compositing headroom (or measured DWM usage + 512 MiB if larger; 3 GiB fallback without DXGI). Override with `MOFU_DISPLAY_RESERVE_MIB` (`256..8192`).
- **Context length**: the placement planner prices contexts up to **256K (`262,144`) tokens** where VRAM allows, using 64-bit byte accounting and reporting exact shortfalls when a plan does not fit.
- **Minimal ROCm runtime**: every model runs on just three stock ROCm Windows DLLs (`amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll`). hipBLAS and rocBLAS are not needed.
- **WDDM Pinned-Memory Limits (32–64 GB RAM)**: `mofumofu` queries DXGI `NON_LOCAL` budgets (`mofu doctor`) and applies adaptive pinned/pageable fallbacks to avoid page-fault storms and OOMs.
- **Calibration Cache**: ship `mofu-calibrate.exe` beside `mofu.exe`. On first run `mofu` spawns `--all-devices --quick` if no profile exists in `%LOCALAPPDATA%\mofu\profiles`. Run `.\mofu-calibrate.exe --all-devices` for a full measurement, or `--skip-calibrate` to use defaults.

</details>

<details>
<summary>Architecture</summary>

`mofumofu` uses a **shared RDNA 4 runtime + compiled per-family static runners** (no runtime ggml graph interpreter overhead):

- **Shared RDNA 4 Kernels** (`backends/gemma4/kernels_fast.hip`): wave32 GEMV for Q4_K, Q6_K, Q4_0 and Q8_0, FP16 WMMA prefill and attention kernels, used across dense runners.
- **Shared Runtime** (`include/rdna4/runtime/`): `tp2_graph.hpp` (persistent TP2 workers + HIP Graph bucket cache), `expert_scheduler.hpp` (zero-alloc batch grouper + frequency tracker), `contracts.hpp` (5-tier memory contracts), DXGI WDDM budgeter (`src/hardware_win32.cpp`).
- **Shared Frontend** (`src/`): on-demand GGUF v3 BPE/SentencePiece tokenizer, chat templates, CPU sampler + greedy fast path, shared `rdna4::generate()` loop + universal KV/recurrent prefix cache ([prefix_cache.hpp](include/rdna4/prefix_cache.hpp), `MOFU_KV_PREFIX_CACHE=1|0`, `MOFU_KV_PREFIX_CHECKPOINTS=N`), WinSock2 OpenAI HTTP/SSE server, embedded mascot web UI (`web/`).
- **Compiled Runners** (`backends/`): `gemma4`, `gemma4moe`, `muse_glimmer`, `fitq`, `qwen35`, `inkling2`, `generic`, `qwen4exp`, `nemochonk`, `deepseek41`, `vision`.

</details>

## Building from Source

### CPU-only Build (MSVC / Clang, no ROCm required)

Builds `mofu-inspect.exe` and CPU unit tests including `qwen4exp_cpu`:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

### Windows HIP Build (RDNA 4)

Tested with ROCm Windows SDK (`clang++` 24 / `amdhip64_7.dll`) and Visual Studio x64 toolset `14.44`. From an x64 Developer PowerShell (`VsDevCmd.bat -arch=x64 -vcvars_ver=14.44`) with `ROCM_PATH` pointing at the SDK root:

```powershell
$r = $env:ROCM_PATH.Replace('\','/')
$env:HIP_PATH = $r          # must be the SDK root; an older system HIP_PATH (e.g. HIP SDK 7.1) breaks .hip builds
$env:HIP_PLATFORM = "amd"
$env:PATH = "$r/bin;$r/lib/llvm/bin;$env:PATH"
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DRDNA4_HIP=ON `
  "-DCMAKE_CXX_COMPILER=$r/lib/llvm/bin/clang++.exe" `
  "-DCMAKE_PREFIX_PATH=$r" `
  "-DRDNA4_ROCM_ROOT=$r" `
  "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$PWD/bin"
cmake --build build-hip --parallel 4
ctest --test-dir build-hip --output-on-failure
```

- Outputs: `bin\mofu.exe`, `bin\mofu-calibrate.exe`, `bin\mofu-inspect.exe` and test executables. Keep `mofu.exe` and `mofu-calibrate.exe` in the same directory.
- Package a Release build with `python tools/package_windows.py bin --sdk "$env:ROCM_PATH"` from a Visual Studio prompt (Python 3.10+). It verifies the bundled DLLs against the SDK, smoke-tests the extracted standalone binaries with a clean `PATH`, and writes both ZIPs plus `SHA256SUMS.txt` to `out/mofu-0.3.1` (pass `--out` for a custom folder).
- `MOFU_BUNDLE_ROCM=ON` (default) copies the minimal ROCm runtime DLLs beside `mofu.exe`; `MOFU_PATH_PREFIX_MAP=ON` (default) strips checkout paths from compiled `__FILE__` strings.

## Roadmap

- `GLM-5.3-Flash`
- Continuous batching and separate KV caches per conversation in `mofu serve`

## Acknowledgements and License

`mofumofu` builds on work from the ggml and llama.cpp community, AMD ROCm, and the projects credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [PORTS.md](PORTS.md).

Released under the [MIT License](LICENSE). Third-party components keep their own licenses.
