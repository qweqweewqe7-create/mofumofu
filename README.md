<div align="center">

<img src="assets/hero.webp" width="760" alt="mofumofu mascot hugging a cushion by a sunlit window" />

# mofumofu

**A native GGUF & FITQ inference engine for AMD Radeon RDNA 4 GPUs on Windows and Linux (experimental), with a built-in web UI and an OpenAI-compatible API.**

[![Release v0.4.1](https://img.shields.io/badge/release-v0.4.1-f0604d)](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.4.1)
![Runs on Windows, and on Linux as an experiment](https://img.shields.io/badge/platform-Windows_%7C_Linux_(experimental)-0078d4)
![AMD RDNA 4 gfx1200 / gfx1201](https://img.shields.io/badge/AMD_RDNA_4-gfx1200%2F1201-c8102e)
![Built on ROCm / HIP](https://img.shields.io/badge/ROCm-HIP-2d7d46)
[![License MIT](https://img.shields.io/badge/license-MIT-6e7b8f)](LICENSE)

**English** | [한국어](README.ko.md)

**[Download for Windows](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.4.1)** · **[Build on Linux (experimental)](#linux-experimental)** · [Quick start](#quick-start) · [Performance](#performance) · [Supported models](#supported-models) · [Current limits](#current-limits)

</div>

<p align="center">
  <img src="assets/webui-preview.png" alt="The mofumofu web UI after a two-turn chat with Gemma 4 26B, showing VRAM use, generation speed, time to first token and the number of accepted draft tokens." />
</p>

<p align="center"><sub>Built-in web UI running Gemma 4 26B A4B + MTP draft at temperature 0.7 on a single RX 9070 XT. Short-reply speeds vary widely; see <a href="#performance">Performance</a> for measured averages.</sub></p>

## Highlights

- **Fast on a single 16 GB card.** On one RX 9070 XT, Gemma 4 26B A4B writes **306 tok/s** with its MTP draft, against 222 tok/s for the best `llama.cpp` setup on the same inputs.
- **New in v0.4.1 — nearly every GGUF quantization.** Gemma 4, Muse-Glimmer, Qwen4, Qwen3.5, NemoChonk and generic models now read 21 quantized formats, from `IQ1_S` to `Q8_0`, also mixed in one file ([which files load](#supported-models)). `--autotune` (off by default) times the kernels on your GPU at load and keeps the faster ones.
- **New in v0.4.0 — 2×-rate RDNA 4 INT8/FP8 WMMA prefill, faster MoE residency, and interactive context picker.**
  - **`Qwen4-35B-A3B` + MTP**: reaches **226.1 TG / 6,072 PP** on one RX 9070 XT (**3.25× TG / 4.23× PP** vs `llama.cpp`), driven by fast linear/sum prefill, hybrid INT8/FP8 2×-rate WMMA, and fixed multi-request expert slot residency.
  - **2×-rate INT8/FP8 WMMA prefill across dense & hybrid backends**: **Gemma 4 31B** TP2 reaches **88.0 TG / 1,872 PP** (**3.81× TG / 3.33× PP** vs `llama.cpp`), **Muse-Glimmer-1.5-30B** GGUF TP2 + DFlash-2 reaches **140.1 TG / 2,619 PP** (**2.66× TG / 2.87× PP**), and **Qwen3.5** (not in the main tables below) reaches **137.0 TG / 6,343 PP** (`35B-A3B`) and **99.4 TG / 6,462 PP** (`9B`, **+76% PP** vs v0.3.2) on SpeedBench.
  - **`Muse-Glimmer-1.5-30B-FITQ-Lightning` (`t4`, 12.65 GiB) + FITQ `5l-kor` / `3l-kor` DFlash-2**: runs the 30B dense model **with DFlash-2 drafting on a single 16 GB GPU** at **142.6 TG / 1,986 PP** SpeedBench mean — matching dual-GPU GGUF DFlash-2 (**140.1 TG**) on a single card!
  - **`Inkling-2-Mini`** (`inkling2_loop` NVFP4/Q8_0): native RDNA 4 loop-transformer backend reaching **113.7 TG / 3,813 PP** on SpeedBench — **1.77× faster TG** and **11.4× faster PP** than `llama.cpp b13578` (`64.4 TG / 335 PP`).
  - **2.3× faster Gemma 4 D512 long-context attention**: rotated-K panel optimization with zero extra VRAM boosts Gemma 4 26B single-GPU prefill by **+20% at 42K (5,134 tok/s)**, **+54% at 177K (3,239 tok/s)**, and **+63% at 256K (2,575 tok/s)**, bit-identical.
- **Native MoE engine for 64 GB PCs.** The built-in `qwen4exp` engine runs **Qwen4-35B-A3B** at **226 tok/s** and **Qwen3.8-Flash-Next (QFN)** at **107 tok/s** (**5.02× TG / 7.52× PP** vs `llama.cpp`) on one 16 GB GPU, both with drafts.
- **Speculative decoding in normal chat.** Gemma 4 / Qwen4 / NemoChonk MTP drafts and Muse-Glimmer (GGUF & FITQ) / QFN DFlash-2 drafts all work with `temperature`, `top_k`, `top_p`, `min_p` and `repeat_penalty`. Exact rejection sampling preserves the target model's output distribution.
- **Tool calling, JSON output, and image input.** The OpenAI API supports `tool_calls` and grammar-constrained `response_format` (`json_object` / `json_schema`), streamed or not, and works with clients such as Open WebUI. With `--mmproj`, **Gemma 4 26B/31B**, **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next**, **Muse-Glimmer** and **NemoChonk** also read images.
- **Fast long context up to 512K–1M.** Context limits follow each model's GGUF ceiling (up to 1M). On a single RX 9070 XT, **Qwen4-35B-A3B** sustains **4,325 tok/s PP** and **138–142 tok/s TG** at **500K** tokens; **Gemma 4 26B** Elastic KV keeps **174 tok/s** at 4K even with `--ctx 262144`. Mixed dual-GPU setups (RX 9070 XT + RX 9060 XT) are also supported.
- **Shares the GPU with your desktop.** Plans leave the VRAM that a monitor or other programs hold and keep the rest of a MoE model in RAM. With 5 GB of VRAM taken on one RX 9070 XT, Gemma 4 26B A4B with its MTP draft still writes **262 tok/s** (v0.3.3: 71).
- **Easy to set up on Windows and Linux.** On Windows, one ~80 MB ZIP holds the engine, web UI, API server, ROCm 10.4 runtime and Visual C++ runtime, with no toolkit to install. On Linux (experimental), one script builds the same engine against your ROCm.

## Quick Start

### Windows

1. Download **`mofu-0.4.1-win64-rdna4-standalone.zip`** (~80 MB) from the [v0.4.1 release](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.4.1) and unzip it. All you need besides is a current AMD graphics driver. *(Binaries are not code-signed, so Windows SmartScreen may show a one-time warning on first run.)*
2. Download a GGUF model (models are not included in the ZIP). On a single 16 GB GPU, [`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/main/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf) is a great starting point.
3. Open PowerShell in the unzipped folder:

```powershell
.\mofu.exe doctor                                                  # check GPUs, memory and CPU
$model = 'D:\models\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf'        # your model path
.\mofu.exe serve $model                                            # start the web UI and API
```

   It first asks for the [context length](#context-length). Press Enter for the default, or wait 20 seconds.

4. Open **http://127.0.0.1:8080**.

### Linux (experimental)

Linux support is experimental. It has run on a Radeon GPU, but newer versions are only compiled and CPU-tested on Linux, so reports are very welcome in [Issues](https://github.com/qweqweewqe7-create/mofumofu/issues).

A prebuilt Linux package is coming soon. Until then you build it once. You need a ROCm with RDNA 4 support, CMake, Ninja and Python 3 ([details](#linux-build-rocm--rdna-4)).

```bash
git clone https://github.com/qweqweewqe7-create/mofumofu.git
cd mofumofu
./build-linux.sh                                                   # finds ROCm and builds into bin/
./bin/mofu doctor                                                  # check GPUs, memory and CPU
./bin/mofu serve ~/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf   # start the web UI and API
```

Then open **http://127.0.0.1:8080**. The options are the same on both systems: where this README shows `.\mofu.exe`, use `./bin/mofu`.

### Faster replies with a draft

To enable speculative decoding in chat, download the matching [MTP draft](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/main/mtp-gemma-4-26B-A4B-it.gguf) (252 MB, `Q4_0`) and pass `--draft`:

```powershell
.\mofu.exe serve $model --draft 'D:\models\mtp-gemma-4-26B-A4B-it.gguf'
```

## Performance

Speeds are in `tok/s`: **TG** is generation, **PP** is prompt processing. All numbers come from [SpeedBench](https://github.com/gpdev-Pilcothink/SpeedBench), which measures both engines through the same OpenAI API with the same inputs.

![Bar charts of generation speed. The tables below hold the same numbers.](assets/speed-040-en.png)

![Bar charts of prompt processing (prefill) speed. The tables below hold the same numbers.](assets/prefill-040-en.png)

### One RX 9070 XT 16 GB

| Model | Draft | mofumofu TG | llama.cpp TG | Ratio | mofumofu PP | llama.cpp PP |
|---|---|---:|---:|---:|---:|---:|
| **Gemma 4 26B A4B** (`QAT Q4_K_XL`) | MTP | **305.6** | 222.4 | **1.37×** | **6,202** | 4,197 |
| **Qwen4-35B-A3B** (`Q4_K_XL`) | MTP | **226.1** | 69.6 | **3.25×** | **6,072** | 1,437 |
| **Muse-Glimmer-1.5-30B** (`FITQ t4`) | `5l-kor` | **142.6** | — | — | **1,986** | — |
| **Inkling-2-Mini** (`NVFP4 / UD-Q4_K_XL`) | — | **113.7** | 64.4 | **1.77×** | **3,813** | 335 |
| **Qwen3.8-Flash-Next** (`IQ3_S`) | DFlash-2 | **107.4** | 21.4 | **5.02×** | **2,408** | 320 |
| **NemoChonk-Nano-95B** (`MXFP4`) | MTP | **86.2** | 25.9 | **3.33×** | **1,183** | 1,130 |
| **DeepSeek-V4.1-Flash** (`IQ2_XXS`) | — | **23.8** | 9.3 | **2.56×** | **431** | 213 |

### RX 9070 XT 16 GB + RX 9060 XT 16 GB

| Model | Draft | mofumofu TG | llama.cpp TG | Ratio | mofumofu PP | llama.cpp PP |
|---|---|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B** (`Q4_K_XL`) | DFlash-2 | **140.1** | 52.6 | **2.66×** | **2,619** | 911 |
| **Gemma 4 31B** (`QAT Q4_K_XL`) | MTP | **88.0** | 23.1 | **3.81×** | **1,872** | 563 |

- MoE models are meant for one GPU, dense models gain most from two, so the dual-GPU table lists dense models only (Qwen3.8-Flash-Next still supports a second GPU via `--secondary ID`). On a single 16 GB card, **Muse-Glimmer-1.5-30B FITQ `t4` + `5l-kor`** (**142.6 tok/s**) matches dual-GPU GGUF DFlash-2 (**140.1 tok/s**, **2.66×** vs `llama.cpp`). Without a draft on one GPU, Muse-Glimmer runs at **38.0 TG / 2,379 PP** (GGUF, vs `llama.cpp` 37.1 / 1,331) and **37.9 TG / 2,052 PP** (FITQ `t4`).
- **Qwen3.5** (omitted from the main tables/charts above, measured with the same SpeedBench suite on one RX 9070 XT): **Qwen3.5-35B-A3B** (`UD-Q4_K_XL`) runs at **137.0 TG / 6,343 PP**, and **Qwen3.5-9B** (`UD-Q4_K_XL`) runs at **99.4 TG / 6,462 PP**.
- `—` in a llama.cpp column means unsupported format/drafter (FITQ).

<details>
<summary>Test conditions</summary>

- Windows 11, 16-core CPU, 192 GB RAM. The RX 9070 XT has no display attached, the RX 9060 XT drives the desktop.
- Mean of eight workloads with real data (prose, code, JSON, random, literature, pattern, math, reasoning): 2,048 tokens in, up to 256 out, three rounds each after a warm-up, seed 20261224, temperature 0, 32K context, thinking off (NemoChonk always thinks a little).
- Both engines read the same GGUF files and got the same prompts with the same token counts. For Muse-Glimmer, llama.cpp used a template that writes mofumofu's prompt.
- Each engine is shown with drafts on or off, whichever was faster. llama.cpp is the official b13578, Vulkan or ROCm, with the fastest settings found (KV type, batch size, memory mapping, expert placement).
- This llama.cpp build cannot load the DFlash-2 drafter of Qwen3.8-Flash-Next, so its number is without a draft.

</details>

### Drafts in normal chat

MTP and DFlash-2 also work with sampling. At `temp 0.7, top-p 0.9` on one RX 9070 XT: Gemma 4 26B 181 → **247**, Qwen4-35B-A3B 133 → **158**, Qwen3.8-Flash-Next 70 → **89**, Muse-Glimmer FITQ `t4` + `5l-kor` 36 → **45–66** (prose, up to **142** on code); on both cards: Gemma 4 31B 42.5 → **84**, Muse-Glimmer GGUF 47.5 → **66** tok/s. Short chat prompts, up to 256 tokens each. A sampled reply can differ from the one without a draft at the same seed, but it follows the same probability distribution.

### Additional single-GPU benchmarks (4K–128K, Q8_0 KV, Greedy)

| Model | Prompt / Workload | Draft | PP | TG | VRAM |
|---|---|---|---:|---:|---:|
| **Qwen3.5-9B** (`UD-Q4_K_XL`) | 4K / 32K / 128K | — | **4,016** / 3,689 / 2,915 | **92.7** / 86.1 / 69.4 | 6.2–8.2 GiB |
| **Qwen3.5-35B-A3B** (`UD-Q4_K_XL`) | 4K / 32K | — | **7,360** / 6,579 | **130.8** / 117.4 | 14.5 GiB |
| **Inkling-2-Mini** (`UD-Q4_K_XL`) | 4K / 32K (single) | — | **3,667** / 3,517 | **106.2** / 86.7 | 14.6 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | 4K / 32K | — | **1,855** / 1,708 | **35.8** / 33.3 | 13.1–13.6 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | Korean / Python code (128 tok) | **FITQ `5l-kor`** (+718 MiB) | 1,207 / 1,122 | **61.5** / **156.3** | 13.9 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | Korean / Python code (128 tok) | **FITQ `3l-kor`** (+310 MiB) | 1,204 / 1,120 | **54.4** / **88.8** | 13.5 GiB |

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
| **Generic Dense** | `llama`, `qwen2`, `qwen3`, `mistral` | Yes | Yes | No | — | — |

- Speculative decoding is off by default, except **Qwen4-35B-A3B**, whose GGUF carries a built-in MTP layer. Pass `--draft FILE` for MTP or DFlash-2, or `--draft-lookup` for prompt lookup (choose one).
- Greedy-only methods require `temperature=0` and `repeat_penalty=1`; with sampling enabled, they fall back to the target model. Check `timings.draft_steps` and `timings.accepted_draft_tokens` in API responses to verify draft activity.
- **QFN DFlash-2** uses a GGUF drafter (`dflash` architecture, as produced by llama.cpp's `convert_hf_to_gguf.py`).
- **Generic Dense** passes CPU unit tests and GPU kernel benchmarks; broader community GGUF testing is ongoing.

**Which quantizations load.** Most engines read nearly every GGUF quantization, but some files of a supported model still do not work. Check a file before you load it with `mofu FILE.gguf --plan-only`: it reads only the header, and names the first tensor that the engine cannot read.

| Model | Files that work |
|---|---|
| Gemma 4 26B A4B | `Q2_K` to `Q6_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_0`, `MXFP4` or any `IQ` format, also mixed in one file. `Q4_0` (the QAT files) is the fastest, and the only one whose experts can run on the CPU when there is too little RAM to pin |
| Gemma 4 31B | As Gemma 4 26B A4B. `Q4_0`, `Q8_0`, `Q4_K` and `Q6_K` have the fastest kernels |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next | Experts and the output head support the Gemma 4 26B A4B quantizations, with `gate` and `up` of a layer in the same one. `token_embd` in any of these, `BF16` or `F16`, and the n-gram table also in `Q5_1`. Prompts run fastest with `Q4_K` to `Q6_K` experts |
| Qwen3.5 | As Gemma 4 26B A4B, and `F16` or `BF16`. Prompts run fastest with `Q4_0`, `Q8_0`, `Q4_K` to `Q6_K` and `IQ4_XS` |
| Inkling-2-Mini | The release with `NVFP4` and `Q8_0` experts (`UD-Q4_K_XL`) |
| Muse-Glimmer | GGUF as Gemma 4 26B A4B, fastest with every matrix in `Q4_K`; FITQ codes `t2`, `t3`, `t3p5`, `t4`, `t5` and `t6`. The GGUF DFlash-2 draft takes the same formats and is fastest in `Q4_K` |
| Generic Dense | As Gemma 4 26B A4B |
| DeepSeek-V4.1-Flash | Experts in `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS` or `Q2_K` |
| NemoChonk | Matrices, `token_embd` and `output` in `BF16`, `F16` or any quantization in the Qwen4 row. Quantized matrices smaller than `Q8_0` keep their size in VRAM. Experts in `MXFP4` or in the formats of the Qwen4 experts: those run on one GPU, which also reads the ones that do not fit into VRAM. The MTP draft needs `MXFP4` experts |

## Web UI and OpenAI API

`mofu serve` starts both on the same port (`http://127.0.0.1:8080`).

- **Chat**: streams replies (with optional image attachments when `--mmproj` is loaded) and shows per-turn speed, TTFT, reused KV tokens and accepted draft tokens. Starts with the **Balanced** settings (`temperature 0.7`); click **Greedy** for `temperature 0`.
- **Dashboard**: live VRAM usage, memory budgets per GPU, and recent request history.
- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` and `/api/status`, with SSE streaming, tool calling (`tool_calls`), and `reasoning_content`.

```powershell
# PowerShell 7.3 or later
curl.exe -s http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"mofu","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

With the OpenAI Python SDK, set `base_url="http://127.0.0.1:8080/v1"`. Pass your `--api-key` value as `api_key` if enabled, or any placeholder such as `api_key="local"`. The key guards every endpoint, `/health` too: health checks of a router have to send it.

The API reports the file name as the model name. Use `--alias NAME` to choose a fixed one, so clients keep working when you load another model: `mofu serve model.gguf --alias my-model`. The name in a request is not checked.

<details>
<summary>Request compatibility and browser access</summary>

**Requests.** `content` accepts a string, `null`, or an array of `text` and (with `--mmproj`) `image_url` parts. Images must be `data:image/...;base64,` URLs in JPEG, PNG, BMP or GIF, and on Windows also WebP, TIFF and HEIC (with its codec); remote URLs are not fetched. The `developer` role maps to `system`, and `max_completion_tokens` overrides `max_tokens`. Without either, a chat reply may use the rest of the context (`/v1/completions`: 256 tokens). `tools` and `tool_choice` (`auto`, `none`, `required` or one function) work with each model's own call format, and `tool` messages carry the results back. The thinking part of a reply arrives as `reasoning_content`. Requests require `n = 1`. Responses include a `timings` object with speed, TTFT, KV reuse and draft stats.

**Thinking.** How much a model thinks before it answers can be set in the web UI (Settings, **Thinking**), per request with `reasoning_effort`, or for the whole server with `--reasoning LEVEL`. The levels are those of the model's own chat template:

| Model | Levels (default in bold) |
|---|---|
| Gemma 4 26B / 31B | **off**, on |
| Qwen4-35B-A3B | **off**, low, high, xhigh |
| Qwen3.8-Flash-Next | off, low, **medium**, xhigh |
| Qwen3.5 | off, on (the default depends on the model file) |
| Muse-Glimmer | **off**, low, medium, high, xhigh |
| NemoChonk | low, **high**, max |
| Inkling-2-Mini | none, minimal, low, medium, **high**, xhigh |
| DeepSeek-V4.1-Flash | **off**, low, high, max |

Other OpenAI names (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) go to the closest level. `chat_template_kwargs: {"enable_thinking": false}` works too. NemoChonk cannot be told not to think. Inkling-2-Mini thinks even at effort 0, so at `none` mofu opens the answer for it; in requests with tools it may still think. On Inkling-2-Mini, `--reasoning low` gives the best balance of quality and speed; `none` (or `off`) answers directly.

**Unloading an idle model.** By default the model stays loaded until the server stops. If you want the memory back while nobody uses it, start the server with `--keep-alive 5m`: five minutes after the last reply the model is unloaded, and the next request loads it again and waits for it. With this option a request may also bring its own `keep_alive` (`"5m"`, seconds, `0` for right after the reply, `-1` for never), and the web UI shows **Unload when idle**. `--keep-alive -1` unloads only when a request or the web UI asks for it. The `mofu` process that holds the model ends when it is unloaded, so all of its VRAM and RAM is free again. After loading, mofu plans with the memory that is free at that moment, so the model may be placed differently; if there is no room, the request fails with HTTP 503 and the server keeps running. The conversation cache is lost: the next prompt is read from the start.

**JSON output.** On `/v1/chat/completions`, set `response_format` to `{"type":"json_object"}` or `{"type":"json_schema","json_schema":{"name":"reply","strict":true,"schema":{...}}}`. The web UI Settings panel offers **Text** and **JSON object**. JSON Schema v1 supports scalar types and nullable type arrays, object properties and required keys, `additionalProperties`, homogeneous arrays with `items`, `minItems` and `maxItems`, `enum`, `const`, local `$ref` and `$defs`, `anyOf`, and `oneOf` with disjoint types or required discriminator values. Schema validation applies for every accepted `strict` setting. Invalid or unsupported schemas return HTTP 400 with `error.param` and a JSON Pointer in the message.

JSON output requires an empty `stop` and disabled tools. Describe the desired output and field meanings in the messages. Drafts stay on for these requests, and the reply is about as fast as plain text. Reasoning is streamed separately and `finish_reason: "stop"` guarantees a complete JSON value. A `"length"` result may be partial. Limits include 256 KiB per schema, 64 nested levels, 4,096 members or items per container, 16 KiB per key, 1,024 bytes per number and 1 MiB for JSON content.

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

Already have the matching ROCm runtime (`amdhip64_7.dll`) on `PATH` and the [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)? Download the smaller **`mofu-0.4.1-win64-rdna4-bin.zip`** (~32 MB) instead.

### Context length

The context is how much of a conversation the model can keep. Coding agents fill it quickly and then compact the conversation, so give them a long one. `mofu serve` and `--chat` list the lengths that fit on your GPU when they start in a console, with the VRAM each one takes:

- Type a number from the list or any length such as `100K`. Enter, or no answer within 20 seconds, takes the default.
- You can change it later under **Context length** in the settings of the web UI, or with `POST /api/context` and `{"context": 131072}`. The model is loaded again, which takes a few seconds to a minute, and the chat stays. If the new length cannot be loaded, the model comes back with the old one.
- `--ctx 128K` sets the length without the question. Without a console (a script, a service, redirected output) the server does not ask and takes the default.
- The default is up to 128K. A longer context leaves less VRAM for the experts of an MoE model, so where that would push out more than 12% of the weights in VRAM, the default is shorter: 64K for Qwen4-35B-A3B, Qwen3.8-Flash-Next and Inkling-2-Mini on an idle 16 GB card, 128K for the other models.
- `/v1/models` reports the length as `context_length` and `max_model_len`. If your client does not read it, set the same number in the client. Otherwise it may compact too early.

## Current Limits

- **Hardware:** RDNA 4 (`gfx1200`, `gfx1201`) only. Runs on Windows 11 and, experimentally, on x86-64 Linux. Prebuilt downloads are for Windows; a Linux package is coming soon, until then you [build from source](#linux-build-rocm--rdna-4). WSL2 is not supported yet. The published benchmarks are from Windows. 32–64 GB RAM machines were tested via `--host-limit` simulation on a larger host (close other large apps before running Qwen models).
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
| `-a NAME`, `--alias NAME` | `serve`: model name shown by the API (default: the file name) |
| `--reasoning LEVEL` | `serve`: how much the model thinks if a request does not say (`off`, `on`, `low`, `medium`, `high`, ...) |
| `--keep-alive TIME` | `serve`: unload the model after this time without a request (`5m`, `1h30m`, `90` seconds, `-1`: only when a request asks) and load it again for the next one (default: always loaded) |
| `--temp F --top-k N --top-p F --min-p F --repeat-penalty F --seed N` | Sampling controls (`--temp 0` uses zero-copy device greedy argmax) |
| `--stop STR` | Stop generation on string (repeatable) |
| `--draft FILE` | Speculative draft model (Gemma 4 31B/26B MTP, Muse-Glimmer DFlash-2, QFN DFlash-2, or opt-in NemoChonk MTP). All run with sampling |
| `--mmproj FILE` | `serve`: image input for Gemma 4 26B/31B, Qwen4-35B-A3B, Qwen3.8-Flash-Next (~0.3 GB VRAM and ~1 GB RAM), Muse-Glimmer and NemoChonk (~0.5 GB and ~3.5 GB); BF16/F16/F32 |
| `--image-max-tokens N` | Max tokens per image: `8–4096` (default `2048`, ~1450×1450 px; Muse-Glimmer on one GPU `1024`); Gemma 4: `70–1024` and `<= --batch` (default `1024`, ~1536×1536 px) |
| `--vision-device ID` | GPU ordinal used to encode images (default: primary) |
| `--draft-lookup` | Zero-VRAM prompt-lookup N-gram speculative decoding (Muse 30B, Gemma 4, DeepSeek) |
| `--muse-split R` | Override Muse TP2 small-GPU share (`0.20..0.50`; default `1/3` for `gfx1200+gfx1201`) |
| `--skip-calibrate` | Skip first-run calibration prompt and use architecture defaults |
| `--ctx N` | Context length in tokens (`65536`, `64K`, `1M`). Without it, `serve` and `--chat` ask when they start in a console; the default is up to `128K` (see [Context length](#context-length)). Elsewhere `4096` |
| `--batch N --threads N` | Prefill chunk width, CPU worker threads |
| `--primary N --secondary M` | Explicit HIP device ordinals (`-1` disables secondary GPU). Qwen3.8-Flash-Next uses a second GPU only if you name it |
| `--placement frozen\|async\|epoch` | Expert residency policy for DeepSeek and NemoChonk |
| `--host-limit MIB` | Simulate a PC with this much total RAM (OS reserve is still subtracted; use `--pin-limit` to cap pinned experts) |
| `--vram-limit MIB` | Plan with at most this much VRAM on each GPU, for example to leave room for a game. No effect above what is free anyway; to keep a fixed amount free on a GPU with a monitor, set `MOFU_DISPLAY_RESERVE_MIB` instead |
| `--pin-limit MIB` | Pin at most this much RAM for experts, at least `2048` (Qwen4, QFN, Qwen3.5 MoE, NemoChonk, Inkling-2-Mini). The Task Manager counts it as shared GPU memory. The others stay in ordinary RAM, which is slower |
| `--autotune off\|fast\|full` | Kernel autotuning at load, off by default: `fast` times for about 3 s, `full` for 30 s, and another kernel replaces the default only with a median 3% faster beyond the jitter and a p95 at most 5% worse. Each layer's real weights are cycled, every choice is made before any HIP graph is captured, one line per shape goes to stderr, and the choices are cached in `autotune-v1-<key>.txt` beside the calibration profiles (a new build, driver, file or limit measures again). Candidates: Qwen3.5 prefill FP8 or FP16 WMMA per product and format (`MOFU_QWEN35_FP8` wins), Muse-Glimmer Q4_K prefill FP8 or FP16 WMMA, and in files of other formats (`UD-Q3_K_XL`: IQ3_S, IQ3_XXS, Q5_K, Q6_K, Q4_K) FP16 or FP8 E4M3 block tiles per format (`MOFU_MUSE_FP8` wins; `=1` also asks for the FP8 tiles with `--autotune off`), Gemma 4 31B prefill int8 (Q4_0/Q8_0 files), FP16 or Q8_1 WMMA (`G4_Q32_I8`/`G4_F16X` win), and with FP16 the FP16 or FP8 block tiles for each format without kernels of its own (Q3_K, IQ3_*, Q5_K, IQ4_XS, ...), Gemma 4 26B A4B dense prefill on the native Q8_1 kernels or the shared block tiles (not for `Q4_0` matrices until an accuracy gate passes), Qwen4-35B-A3B and Qwen3.8-Flash-Next prefill dense products int8 or FP16 WMMA, mixers FP8 or FP16 WMMA, experts FP8 or FP16 tiles (`MOFU_QWEN4_FP8`, `MOFU_QWEN4_INT8`, `MOFU_QWEN4_FP8_EXPERTS` win), NemoChonk prompt expert transfers: experts per staging chunk, timed end to end by a fixed routing replay (IQ2_XXS and other block formats, and MXFP4 with `--placement frozen`; MXFP4 with the mover running keeps its default). The CPU share of cold MXFP4 experts runs only where `MOFU_NEMO_MOE_TRANSFER=gpu_stream_all\|cpu_split_wide` names it, as the short replay does not price it; block formats run on the GPU only and have no CPU split. `MOFU_NEMO_MOE_TRANSFER=stage_full\|stage_half\|stage_quarter` wins over the measurements. A kernel other than the default can change the logits slightly; `--plan-only` shows the mode and the tensor types of the file. Not measured and not cached: a shape with a single eligible candidate (the stderr line names the others and why they were left out), shapes that `--reproducible` leaves one bit-exact kernel, and NemoChonk MXFP4 with the mover running |
| `--reproducible` | Prefill products that have an FP16 kernel use it instead of the FP8 or int8 one (Qwen3.5, also its layers in RAM, Muse-Glimmer Q4_K and its block tiles, Gemma 4 31B and its block tiles, Qwen4-35B-A3B and Qwen3.8-Flash-Next in every layer, wherever its experts lie), also with `--autotune off`; Gemma 4 26B A4B has no FP16 prefill kernel and keeps its Q8_1 one. NemoChonk keeps the default MXFP4 transfer schedule and never leaves more cold experts to the CPU; block-format files may still take another chunk size, which leaves every bit as it was. A switch above that asks for an FP8, int8 or Q8_32 path (`MOFU_QWEN35_FP8=1`, `MOFU_MUSE_FP8=1`, `MOFU_QWEN4_FP8=1`, `MOFU_NEMO_MOE_TRANSFER=cpu_split_wide` and the like) is refused with it. DeepSeek publishes expert placements at token boundaries |
| `--plan-only` | Emit JSON placement plan without loading weights |
| `--tokens ... --steps N --repeat K --json OUT` | Deterministic token-ID benchmark and parity harness |

</details>

<details>
<summary>Hardware and Windows memory notes</summary>

- **Target GPUs**: AMD Radeon RX 9000 series (`gfx1200`, `gfx1201`). Auto-selection prefers `gfx1201` / calibrated highest-bandwidth compute GPU as primary and secondary display GPU as secondary. Override with `--primary N --secondary M` (`--secondary -1` forces single GPU).
- **Automatic single-GPU fallback**: when auto-selected dual-GPU placement does not fit, the planner retries each RDNA 4 GPU individually (fastest first) and picks the first one that fits. Explicit `--primary` / `--secondary` and TP2 split overrides are never replaced.
- **VRAM of other programs**: on Windows the planner reads how much VRAM all programs have in use, as in the Task Manager, and plans with the rest, less 5% that Windows needs. A GPU with a monitor keeps another **1 GiB** for windows that open later (`MOFU_DISPLAY_RESERVE_MIB`, `256..8192`). This happens once at the start: after closing a game or ComfyUI, restart `mofu` to get their VRAM. `mofu doctor` shows what is free.
- **Context length**: the placement planner prices contexts up to **256K (`262,144`) tokens** where VRAM allows, using 64-bit byte accounting and reporting exact shortfalls when a plan does not fit.
- **Minimal ROCm runtime**: every model runs on just three stock ROCm Windows DLLs (`amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll`). hipBLAS and rocBLAS are not needed.
- **WDDM Pinned-Memory Limits (32–64 GB RAM)**: `mofumofu` queries DXGI `NON_LOCAL` budgets (`mofu doctor`) and applies adaptive pinned/pageable fallbacks to avoid page-fault storms and OOMs.
- **Calibration Cache**: ship `mofu-calibrate.exe` beside `mofu.exe`. On first run `mofu` spawns `--all-devices --quick` if no profile exists in `%LOCALAPPDATA%\mofu\profiles` (Linux: `~/.cache/mofu/profiles`). Run `.\mofu-calibrate.exe --all-devices` for a full measurement, or `--skip-calibrate` to use defaults.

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
- Package a Release build with `python tools/package_windows.py bin --sdk "$env:ROCM_PATH"` from a Visual Studio prompt (Python 3.10+). It verifies the bundled DLLs against the SDK, smoke-tests the extracted standalone binaries with a clean `PATH`, and writes both ZIPs plus `SHA256SUMS.txt` to `out/mofu-0.4.1` (pass `--out` for a custom folder).
- `MOFU_BUNDLE_ROCM=ON` (default) copies the minimal ROCm runtime DLLs beside `mofu.exe`; `MOFU_PATH_PREFIX_MAP=ON` (default) strips checkout paths from compiled `__FILE__` strings.

### Linux Build (ROCm / RDNA 4)

A prebuilt Linux package is coming soon. Until then, build from source; performance figures in this README were measured on Windows.

**Requirements**

- x86-64 Linux with the in-kernel `amdgpu` driver (developed on Ubuntu 24.04). Your user needs access to `/dev/kfd` and `/dev/dri` (usually the `render` and `video` groups).
- RDNA 4 GPU: `gfx1200` (RX 9060 series) or `gfx1201` (RX 9070 series).
- A ROCm with RDNA 4 support that provides ROCm `clang++` and `lib/cmake/hip/hip-config.cmake`: a system install in `/opt/rocm`, or the TheRock `rocm-sdk` Python wheels in a venv (`rocm-sdk path --root`).
- CMake 3.22 or later, Ninja (`sudo apt install cmake ninja-build`) and Python 3.

**Using the script**

```bash
./build-linux.sh                    # HIP build: build-hip/ -> bin/mofu, bin/mofu-calibrate, bin/mofu-inspect
./build-linux.sh --rocm /opt/rocm   # pick the ROCm root explicitly
./build-linux.sh --test             # also run ctest (includes GPU tests in a HIP build)
./build-linux.sh --cpu --test       # CPU-only build: build-cpu/ -> build-cpu/bin (no ROCm needed)
./build-linux.sh --clean            # delete the selected build directory first
```

Without `--rocm`, the script uses `$ROCM_PATH`, then `rocm-sdk path --root` (from an activated venv), then `/opt/rocm`, and accepts the first root that has both `clang++` and `hip-config.cmake`. The CPU build writes to `build-cpu/bin`, so it never overwrites the HIP binaries in `bin/`. A build directory configured with a different compiler has to be rebuilt with `--clean`.

**Manual CMake**

```bash
ROCM=/opt/rocm                      # or: ROCM="$(rocm-sdk path --root)"
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DRDNA4_HIP=ON \
  -DCMAKE_CXX_COMPILER="$ROCM/lib/llvm/bin/clang++" \
  -DCMAKE_PREFIX_PATH="$ROCM" \
  -DRDNA4_ROCM_ROOT="$ROCM" \
  -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$PWD/bin"
cmake --build build-hip --parallel
ctest --test-dir build-hip --output-on-failure
```

Older ROCm packages keep `clang++` in `$ROCM/llvm/bin` instead. For a CPU-only build, use the same commands as the [CPU-only build](#cpu-only-build-msvc--clang-no-rocm-required) with GCC or Clang.

**Running on Linux**

```bash
./bin/mofu doctor                                   # RDNA 4 GPUs, VRAM, display use, CPU ISA, RAM
./bin/mofu-calibrate --all-devices                  # optional full calibration (first run does --quick)
./bin/mofu serve ~/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
HIP_VISIBLE_DEVICES=0 ./bin/mofu serve "$model"     # expose only HIP device 0 to mofu
```

- **Runtime libraries:** with `RDNA4_ROCM_ROOT` set, binaries in the build tree carry an RPATH to `$ROCM/lib`. If you move them or the ROCm root, set `LD_LIBRARY_PATH="$ROCM/lib"`.
- **Calibration cache:** `$XDG_CACHE_HOME/mofu/profiles`, or `~/.cache/mofu/profiles` without it. Keep `mofu` and `mofu-calibrate` in the same directory.
- **GPU selection:** `HIP_VISIBLE_DEVICES` hides GPUs and renumbers the rest, so `--primary` / `--secondary` take ordinals from the visible set (check with `mofu doctor`). Pin other HIP programs you run next to `mofu` (benchmarks, PyTorch) to their own GPU too, so they don't open contexts on the cards `mofu` uses.
- **Memory budgets:** there is no WDDM on Linux. Free VRAM comes from HIP plus the `amdgpu` sysfs counters (which include the desktop's framebuffers), and `mofu doctor` shows a pinned host budget instead of the WDDM `NON_LOCAL` budget. A commit limit applies only under strict overcommit (`vm.overcommit_memory=2`).
- **Allocator settings:** `mofu` does not read `PYTORCH_CUDA_ALLOC_CONF`. If you run PyTorch workloads on the same ROCm Linux machine, leave `expandable_segments` off: in our Linux testing it produced corrupted outputs and HIP launch failures.
- **Images:** without Windows codecs, image input accepts JPEG, PNG, BMP and GIF. WebP, TIFF and HEIC need Windows.
- **WSL2:** not supported yet. In our test Qwen4 35B stopped at the first request with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`. `HIP_LAUNCH_BLOCKING=1` avoided it, but generation was more than three times slower than on Windows.
- **Stopping the server:** `Ctrl+C` or `SIGTERM` stops `mofu serve` cleanly.

## Roadmap

- `GLM-5.3-Flash`
- Continuous batching and separate KV caches per conversation in `mofu serve`

## Acknowledgements and License

`mofumofu` builds on work from the ggml and llama.cpp community, AMD ROCm, and the projects credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [PORTS.md](PORTS.md).

Released under the [MIT License](LICENSE). Third-party components keep their own licenses.
