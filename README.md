<div align="center">

<img src="assets/hero.webp" width="760" alt="mofumofu mascot hugging a cushion by a sunlit window" />

# mofumofu

**A native Windows GGUF inference engine for AMD Radeon RDNA 4 GPUs, with a built-in web UI and an OpenAI-compatible API.**

[![Release v0.2.0](https://img.shields.io/badge/release-v0.2.0-f0604d)](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.2.0)
![Windows x64](https://img.shields.io/badge/Windows-x64-0078d4)
![AMD RDNA 4 gfx1200 / gfx1201](https://img.shields.io/badge/AMD_RDNA_4-gfx1200%2F1201-c8102e)
![ROCm 10.4 bundled](https://img.shields.io/badge/ROCm_10.4-bundled-2d7d46)
[![License MIT](https://img.shields.io/badge/license-MIT-6e7b8f)](LICENSE)

**English** | [한국어](README.ko.md)

**[Download v0.2.0](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.2.0)** · [Quick start](#quick-start) · [Performance](#performance) · [Supported models](#supported-models) · [Current limits](#current-limits)

</div>

<p align="center">
  <img src="assets/webui-preview.png" alt="The mofumofu web UI after a two-turn chat with Gemma 4 26B, showing VRAM use, generation speed, time to first token and the number of accepted draft tokens." />
</p>

<p align="center"><sub>Built-in web UI running Gemma 4 26B A4B + MTP draft at temperature 0.7 on a single RX 9070 XT. Short-reply speeds vary widely; see <a href="#performance">Performance</a> for measured averages.</sub></p>

## Highlights

- **Fast on a single 16 GB card.** Gemma 4 26B A4B reaches **172.9 tok/s** in 4K chat on one RX 9070 XT and starts answering a 32K follow-up in **123 ms** — outpacing `llama.cpp` Vulkan and ROCm.
- **Native MoE engine for 64 GB PCs.** Built-in `qwen4exp` runner drives **Qwen4-35B-A3B** at **132–134 tok/s** (**163–164 tok/s** with its built-in MTP layer) and **Qwen3.8-Flash-Next (QFN)** at **73 tok/s** (**82–92 tok/s** with DFlash-2) on one 16 GB GPU.
- **Speculative decoding in normal chat.** Gemma 4 / Qwen4 / NemoChonk MTP drafts and Muse-Glimmer / QFN DFlash-2 drafts all work with `temperature`, `top_k`, `top_p`, `min_p` and `repeat_penalty`. Exact rejection sampling preserves the target model's output distribution.
- **Image input (`--mmproj`).** Built-in vision encoder support in `mofu serve` (web UI and OpenAI API) for **Gemma 4 26B/31B**, **Qwen4-35B-A3B**, and **Qwen3.8-Flash-Next**.
- **Long context without the short-chat penalty.** Gemma 4 26B with `--ctx 262144` still runs at **174 tok/s** on a 4K prompt — KV memory grows only as the conversation does. Mixed dual-GPU setups (RX 9070 XT + RX 9060 XT) are also supported.
- **One ~64 MB download.** Engine, web UI, API server, ROCm 10.4 runtime and Visual C++ runtime ship in a single standalone ZIP — no toolkit installation required.

## Quick Start

1. Download **`mofu-0.2.0-win64-rdna4-standalone.zip`** (~64 MB) from the [v0.2.0 release](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.2.0) and unzip it. All you need besides is a current AMD graphics driver. *(Binaries are not code-signed, so Windows SmartScreen may show a one-time warning on first run.)*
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

Unless noted, results are from Windows 11 with a headless **RX 9070 XT 16 GB (`gfx1201`)**. "Dual" adds an **RX 9060 XT 16 GB (`gfx1200`)**. **PP** is prompt processing speed and **TG** is generation speed, both in `tok/s`.

![Bar charts for Gemma 4 26B A4B on one RX 9070 XT. mofumofu generates 172.9 tok/s in 4K chat against 162.9 for llama.cpp Vulkan and 118.8 for llama.cpp ROCm. MTP speculative decoding raises chat speed from 186.0 to 245.1 tok/s.](assets/bench-9070xt.svg)

*Top: 4,110-token prompt, 128 output tokens (3-run median). Bottom: separate 12-run suite (five short prompts + one 4K prompt, up to 256 output tokens each); compare 186.0 vs 245.1 tok/s within the bottom suite for MTP speedup.*

### Compared with llama.cpp b13578

Gemma 4 26B A4B (`QAT UD-Q4_K_XL`) on a single RX 9070 XT, without a draft model:

| Engine | 4K chat TG | 4K chat TTFT | 32K follow-up TG | 32K follow-up TTFT |
|---|---:|---:|---:|---:|
| **mofumofu** (ROCm 10.4) | **172.9 tok/s** | **695 ms** | **165.6 tok/s** | **123 ms** |
| llama.cpp Vulkan | 162.9 tok/s | 1,004 ms | 140.0 tok/s | 460 ms |
| llama.cpp ROCm 10.0 | 118.8 tok/s | 858 ms | 109.6 tok/s | 268 ms |

<details>
<summary>Test conditions and greedy results</summary>

- All engines used the same GGUF file and prompts, Q8_0 KV, batch 1,024 and 16 CPU threads (`llama.cpp` commit `58b4833a3`; `mofumofu` 0.2.0 pre-release build).
- **4K chat**: 4,110-token prompt, 128 generated tokens, 1 warmup + 3 measured runs (`temp 0.7, top-k 40, top-p 0.9, min-p 0, repeat penalty 1.0, seed 42`).
- **32K follow-up**: 32,778-token conversation primed once, then three ~200-token follow-ups. All engines reused the cached prefix (32,784 tokens median).
- Client-side medians: TTFT runs from HTTP request to first text; TG covers first text to end of stream.
- **4K greedy**: mofumofu `172.9 tok/s` (`705 ms`), Vulkan `163.7 tok/s` (`1,005 ms`), ROCm `118.9 tok/s` (`857 ms`).

</details>

### Speculative decoding

| Model and draft | Setting | Draft off | Draft on | Speedup |
|---|---|---:|---:|---:|
| **Gemma 4 26B + MTP**, single | Greedy | 185.6 | **274.3** | **1.48×** |
| | `temp 0.7, top-p 0.9` | 186.0 | **245.1** | **1.32×** |
| | `temp 0.7, top-p 0.9`, repeat penalty 1.1 | 176.5 | **238.5** | **1.35×** |
| **Gemma 4 31B + MTP**, dual | Five greedy and chat settings | 44 | **83–89** | **1.9–2.0×** |
| **Qwen4-35B-A3B + built-in MTP**, single | `temp 0` and `0.7` | 132–134 | **163–164** | **1.23×** |
| **Qwen3.8-Flash-Next (QFN) + DFlash-2**, single | `temp 0` to `1.0` | 73 | **82–92** | **1.12–1.26×** |

<details>
<summary>Measurement notes</summary>

- **Gemma 4 26B**: 12 runs of up to 256 tokens per setting via `mofu serve` (five short prompts + one 4K prompt, two seeds each; 53% acceptance in chat).
- **Gemma 4 31B**: one 200-token CLI run per setting.
- **Qwen4-35B-A3B** (`UD-Q4_K_XL`, 24 GB) and **QFN** (`IQ3_S`, 45 GB experts): three short prompts via `mofu serve` on a single RX 9070 XT.
- With a draft active under sampling, the same seed can produce a different token sequence than without one, while preserving the exact same output probability distribution.

</details>

### Throughput across models (4K prompt)

| Model | GPUs | PP (tok/s) | TG (tok/s) | TG with draft |
|---|---|---:|---:|---:|
| **Qwen4-35B-A3B** (`UD-Q4_K_XL`) | Single | 4,700–5,300 | **132–134** | **163–164** (built-in MTP) |
| **Qwen3.8-Flash-Next / QFN** (`IQ3_S`) | Single | 2,890–2,970 | **73.5** | **84.0–90.7** (DFlash-2) |
| **Muse-Glimmer-1.5-30B** | Single | 1,555 | 36.0 | — |
| **Muse-Glimmer-1.5-30B** | Dual | 1,600 | 45.6 | **75.1** (DFlash-2, greedy) |
| **NemoChonk-Nano-95B** | Single | 1,102 | 44.7 | — |
| **NemoChonk-Nano-95B** | Dual | 1,284 | 49.9 | 50.0–51.7 (MTP-1, greedy) |
| **DeepSeek-V4.1-Flash** | Dual | 712 | 34.3 | — |

- Planned for a **64 GB RAM PC**, QFN (`IQ3_S`) keeps full speed with 11 GB occupied by other apps, and holds **75–80 tok/s** with 21 GB occupied.
- `—` means not measured. Draft runs for Muse-Glimmer and NemoChonk used separate greedy prompts from the base TG column; DeepSeek is a warm run with `--placement async`.

### Long context (100K–256K)

| Model | GPUs | Context setting | Prompt | PP (tok/s) | TG (tok/s) |
|---|---|---:|---:|---:|---:|
| **Gemma 4 26B A4B** | Single | 262,144 | 4K | 6,207 | **174** |
| **Gemma 4 26B A4B** | Single | 262,144 | 32K | 4,743 | **165.5** |
| **Gemma 4 26B A4B** | Single | 262,144 | 256K | 1,597 | **106** |
| **Muse-Glimmer-1.5-30B** | Single | 100,200 | 100K | 888 | **31.8** |
| **Muse-Glimmer-1.5-30B** | Dual | 262,144 | 256K | 780 | **29.9** |
| **NemoChonk-Nano-95B** | Dual | 262,144 | 256K | 1,024 | **50.7** |
| **DeepSeek-V4.1-Flash** | Dual | 131,072 | 128K | 545 | **18.4** |

Mostly single runs without a draft (Gemma 4K and 32K average two runs); default settings except DeepSeek (`--placement frozen`).

- **Elastic KV (Gemma 4 26B)**: lends unused KV memory to model weights and reclaims it only as the conversation grows — keeping 4K speed at **174 tok/s** instead of 139 tok/s under `--ctx 262144`.
- **Packed 4-bit KV (DeepSeek-V4.1-Flash)**: fits 131,072 tokens of KV cache and index keys into **115 MiB**.
- **Q8_0 KV by default**: enabled on Muse-Glimmer and NemoChonk.

## Supported Models

| Model | Architecture | Single 16 GB | Dual 16 + 16 GB | Images (`--mmproj`) | Sampled chat draft | Greedy draft |
|---|---|---|---|---|---|---|
| **Gemma 4 26B A4B** | `gemma4` MoE | Yes | Uses 1 GPU | **Yes** | MTP / Lookup | MTP / Lookup |
| **Gemma 4 31B** | `gemma4` dense | No (20 GB+ needed) | Yes | **Yes** | MTP / Lookup | MTP / Lookup |
| **Qwen4-35B-A3B** | `qwen4exp` | [Yes](PORTS.md#qfn-and-qwen4-35b-a3b) (64 GB RAM best; 32 GB slower) | — | **Yes** | Built-in MTP | Built-in MTP |
| **Qwen3.8-Flash-Next (QFN)** | `qwen4exp` | [Yes](PORTS.md#qfn-and-qwen4-35b-a3b) (64 GB RAM mostly free best; 32 GB+ slower) | — ([design](docs/second-gpu-experts.md)) | **Yes** | DFlash-2 | DFlash-2 |
| **Muse-Glimmer-1.5-30B** | `muse` dense | Yes | Yes | No | DFlash-2 | DFlash-2 / Lookup |
| **NemoChonk-Nano-95B** | `nemochonk` MoE | Yes | Yes | No | MTP-1 | MTP-1 |
| **DeepSeek-V4.1-Flash** | `deepseek41` MoE | Yes (RAM + SSD) | Yes | No | — | Lookup |
| **Generic Dense** | `llama`, `qwen2`, `qwen3`, `mistral` | Yes (`Q4_0`–`Q8_0`) | Yes | No | — | — |

- Speculative decoding is off by default, except **Qwen4-35B-A3B**, whose GGUF carries a built-in MTP layer. Pass `--draft FILE` for MTP or DFlash-2, or `--draft-lookup` for prompt lookup (choose one).
- Greedy-only methods require `temperature=0` and `repeat_penalty=1`; with sampling enabled, they fall back to the target model. Check `timings.draft_steps` and `timings.accepted_draft_tokens` in API responses to verify draft activity.
- **QFN DFlash-2** uses a GGUF drafter (`dflash` architecture, as produced by llama.cpp's `convert_hf_to_gguf.py`).
- **Generic Dense** passes CPU unit tests and GPU kernel benchmarks; broader community GGUF testing is ongoing.

## Web UI and OpenAI API

`mofu serve` starts both on the same port (`http://127.0.0.1:8080`).

- **Chat**: streams replies (with optional image attachments when `--mmproj` is loaded) and shows per-turn speed, TTFT, reused KV tokens and accepted draft tokens. Starts in greedy mode; click **Balanced** for `temperature 0.7`.
- **Dashboard**: live VRAM usage, Windows memory budgets per GPU, and recent request history.
- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` and `/api/status`, with SSE streaming.

```powershell
# PowerShell 7.3 or later
curl.exe -s http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"mofu","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

With the OpenAI Python SDK, set `base_url="http://127.0.0.1:8080/v1"`. Pass your `--api-key` value as `api_key` if enabled, or any placeholder such as `api_key="local"`.

<details>
<summary>Request compatibility and browser access</summary>

**Requests.** `content` accepts a string, `null`, or an array of `text` and (with `--mmproj`) `image_url` parts. Images must be `data:image/...;base64,` URLs (JPEG, PNG, BMP, or GIF); remote URLs are not fetched. The `developer` role maps to `system`, and `max_completion_tokens` overrides `max_tokens`. Tool calling, `n != 1`, and JSON output formats return `400` with an explanation. Responses include a `timings` object with speed, TTFT, KV reuse and draft stats.

**Browser access.** Without `--api-key`, browser requests are accepted only from the built-in web UI and loopback origins (`localhost`, `127.x`, `[::1]`), returning `403` for other sites or non-loopback `Host` names. Pass `--allow-origin http://mypc.lan:8080` (`*` allows all) to permit another page. With `--api-key`, any origin sending the key is allowed. Non-browser clients (`curl`, SDKs) omit `Origin`, so only the `Host` check applies.

</details>

## More Commands

```powershell
# Single prompt
.\mofu.exe $model -p "Explain RDNA 4 in two sentences." -n 128

# Console chat (/reset, /exit)
.\mofu.exe $model --chat --temp 0.7 --top-p 0.95 --min-p 0.05

# Image input (Gemma 4, Qwen4-35B-A3B, Qwen3.8-Flash-Next): pass the model's mmproj file
.\mofu.exe serve $model --mmproj D:\models\mmproj-Qwen4-35B-A3B-BF16.gguf

# Serve with a draft model and full 256K context
.\mofu.exe serve $model --draft D:\models\mtp-gemma-4-26B-A4B-it.gguf --ctx 262144
```

Already have the matching ROCm runtime (`amdhip64_7.dll`) on `PATH` and the [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)? Download the smaller **`mofu-0.2.0-win64-rdna4-bin.zip`** (~13 MB) instead.

## Current Limits

- **Hardware:** Windows 11 with RDNA 4 (`gfx1200`, `gfx1201`) only. Linux is not supported, and 32–64 GB RAM machines were tested via `--host-limit` simulation on a larger host (close other large apps before running Qwen models).
- **Memory:** Gemma 4 31B does not fit on a single 16 GB card. Driving a monitor from the compute GPU reduces usable VRAM.
- **Speculative decoding:** MTP, DFlash-2, and Gemma 4 `--draft-lookup` work with sampling. Prompt lookup on other models requires `temperature 0` and `repeat_penalty 1`.
- **Images:** Gemma 4 26B/31B, Qwen4-35B-A3B and Qwen3.8-Flash-Next only, via `mofu serve` (web UI and API).
- **API & concurrency:** No tool calling or JSON output mode. Requests share one KV cache and run one at a time; first-time prefill of very long documents can take minutes.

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
| `--mmproj FILE` | `serve`: image input for Gemma 4 26B/31B, Qwen4-35B-A3B and Qwen3.8-Flash-Next (BF16/F16/F32; ~0.3 GB VRAM and ~1 GB RAM) |
| `--image-max-tokens N` | Max tokens per image: `8–4096` (default `2048`, ~1450×1450 px); Gemma 4: `70–1024` and `<= --batch` (default `1024`, ~1536×1536 px) |
| `--vision-device ID` | GPU ordinal used to encode images (default: primary) |
| `--draft-lookup` | Zero-VRAM prompt-lookup N-gram speculative decoding (Muse 30B, Gemma 4, DeepSeek) |
| `--muse-split R` | Override Muse TP2 small-GPU share (`0.20..0.50`; default `1/3` for `gfx1200+gfx1201`) |
| `--skip-calibrate` | Skip first-run calibration prompt and use architecture defaults |
| `--ctx N --batch N --threads N` | Context length, prefill chunk width, CPU worker threads |
| `--primary N --secondary M` | Explicit HIP device ordinals (`-1` disables secondary GPU) |
| `--placement frozen\|async\|epoch` | Expert residency policy for DeepSeek |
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
- **Compiled Runners** (`backends/`): `gemma4`, `gemma4moe`, `muse_glimmer`, `generic`, `qwen4exp`, `nemochonk`, `deepseek41`, `vision`.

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
- Package a Release build with `python tools/package_windows.py bin --sdk "$env:ROCM_PATH"` from a Visual Studio prompt (Python 3.10+). It verifies the bundled DLLs against the SDK, smoke-tests the extracted standalone binaries with a clean `PATH`, and writes both ZIPs plus `SHA256SUMS.txt` to `out/mofu-0.2.0` (pass `--out` for a custom folder).
- `MOFU_BUNDLE_ROCM=ON` (default) copies the minimal ROCm runtime DLLs beside `mofu.exe`; `MOFU_PATH_PREFIX_MAP=ON` (default) strips checkout paths from compiled `__FILE__` strings.

## Roadmap

- `GLM-5.3-Flash`
- `Inkling-2-Mini` with an RDNA 4 `NVFP4` kernel
- Continuous batching and separate KV caches per conversation in `mofu serve`

## Acknowledgements and License

`mofumofu` builds on work from the ggml and llama.cpp community, AMD ROCm, and the projects credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [PORTS.md](PORTS.md).

Released under the [MIT License](LICENSE). Third-party components keep their own licenses.
