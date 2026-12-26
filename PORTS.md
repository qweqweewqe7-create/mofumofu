# Native Integration Record · 0.3.0

The build consumes in-tree backends under `backends/` without requiring external source trees. Never package local launchers, checkpoints, or private `_local/` artifacts for public distribution.

| Component | Path | Status in 0.2.1 (SpeedBench, 2K prompts) | Notes |
|---|---|---|---|
| Shared Runtime | `include/rdna4/runtime/` | Production (`tp2_graph.hpp`, `expert_scheduler.hpp`, `contracts.hpp`, `decoder_desc.hpp`) | Shared across Muse, Generic, NemoChonk, and planner |
| Tokenizer / Sampler / HTTP Server | `src/tokenizer*.cpp`, `src/sampler.cpp`, `src/generation.cpp`, `src/openai_api.cpp`, `src/server_win32.cpp` | Production (CTest + live HTTP/SSE + universal KV prefix caching verified) | Zero external dependencies beyond WinSock2 (`ws2_32`) on Windows |
| Gemma 4 31B (+ MTP) | `backends/gemma4/` | Production (Dual TP2 + MTP verify graph `84.5 tok/s`) | MIT (`backends/gemma4/LICENSE`) |
| Gemma 4 26B A4B | `backends/gemma4moe/` | Production (Single 16 GB full-VRAM `291 tok/s` w/ MTP, 100% exact) | Reuses `g4` fast GEMV & flash prefill; M=2..4 multi-token verify |
| Muse-Glimmer-1.5-30B | `backends/muse_glimmer/` + `backends/fitq/` | Production (GGUF Dual TP2 `1,548 PP` / `111 tok/s` w/ DFlash-2; **FITQ `t4`** Single 16 GB `1,450 PP` / `35.6 TG`, **`52.5–100.5 tok/s`** w/ `5l-kor` +718 MiB, 100% exact) | 52-layer GGUF TP2 HIP Graph + standalone RDNA 4 FITQ 1.0 (`t2`/`t4`/`t5`/`t6`/`plain8`) single-GPU runner w/ `5l-kor`/`3l-kor`/GGUF DFlash-2 |
| Generic Dense | `backends/generic/` | Beta (1,471 CPU checks + the `g4` GPU kernels, own GEMV in `gemv.hip` for Q5_K and IQ4_XS) | Supports `llama`, `qwen2`, `qwen3`, `mistral` (incl. Mistral SWA + linear RoPE scaling) |
| QFN (+ DFlash-2), Qwen4-35B-A3B (+ MTP) | `backends/qwen4exp/` | One GPU: QFN `2,288 PP` / `95 tok/s` w/ DFlash-2 (`126 tok/s` with a second GPU), Qwen4 `4,369 PP` / `155 tok/s` w/ MTP | Reads the published GGUF files, see below |
| Qwen3.5 hybrids (`qwen35`, `qwen35moe`) | `backends/qwen35/` | Production (Single 16 GB: 9B `4,016 PP` / `92.7 TG`, 128K `2,915 PP` / `69.4 TG`; 35B-A3B `7,360 PP` / `130.8 TG`, 32K `6,579 PP` / `117.4 TG`) | Unified RDNA 4 GDN + full-attention hybrid backend for Dense (4B/9B/27B) and MoE (35B-A3B/122B-A10B), Q8_0 KV, host-layer & file-expert tiers |
| Inkling-2-Mini (`inkling2_loop`) | `backends/inkling2/` | Production (Single 16 GB 4K `3,667 PP` / `106.2 TG`, 32K `3,517 PP` / `86.7 TG`; Dual 4K `3,998 PP` / `83.0 TG` 100% VRAM) | Native RDNA 4 `NVFP4`/Q8_0 loop-transformer (12-layer × 3 passes) + WMMA router + Q8_0 KV |
| NemoChonk-Nano-95B | `backends/nemochonk/` | Production (one GPU `951 PP` / `80 tok/s`, two `1,066 PP` / `73 tok/s`, w/ MTP-1 BF16+Q8_0) | Q8 split-plane dense, GPU0 dense HIP Graphs, 4-token AVX-512/AVX2 MXFP4 + Q8-parity GPU1 peer |
| DeepSeek-V4.1-Flash | `backends/deepseek41/` | Production (one GPU `320 PP` / `24 tok/s`, two `428 PP` / `26 tok/s`) | MIT, author-owned (`dsv41_engine`, root [LICENSE](LICENSE)); ggml / Unicode notices in `backends/deepseek41/THIRD_PARTY_NOTICES.md` |

### Muse DFlash-2 adaptive blocks (experimental, source builds)

Set `MOFU_MUSE_DFLASH_ADAPTIVE=1` before starting a sampled Muse session with `--draft`.
The drafter starts with four rows and switches to eight after three or more accepted
tokens in one round. Three consecutive shorter matches switch it back to four.
Verification width uses a short-context RDNA4 cost estimate and recent acceptance
by confidence range. The two HIP graphs are captured on demand. Sampling still
uses the target distribution, but changing proposals can change fixed-seed text.
The default is off. Greedy decoding and explicit `MOFU_MUSE_DFLASH_BLOCK` or
`MOFU_MUSE_DFLASH_CONF` settings keep the original policy.

### Muse sampled verification (source builds)

By default Muse processes 5–8 sampled verification rows in one pass over
each Q4_K matrix. The kernel matches the target GEMV accumulation and reduction
order. Set `MOFU_MUSE_VERIFY_WIDE=0` to restore the two-pass path.
This works independently of `MOFU_MUSE_DFLASH_ADAPTIVE`, which remains off by default.
The fused gate/up kernel uses one output row per wave at M=8. Set
`MOFU_MUSE_GATEUP_RPW=2` to restore the previous scheduling for that width.

With `BUILD_TESTING=ON`, build `cmake --build build-hip --target muse_verify_gpu_test`
and run `.\bin\muse_verify_gpu_test.exe` to check GEMV and gate/up output bits
on each visible GPU. This test is excluded from the regular CPU suite.

### QFN and Qwen4-35B-A3B

`backends/qwen4exp` reads the published GGUF files as downloaded, with one RDNA 4 GPU:

```powershell
mofu serve Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
mofu serve Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf --draft qwen3.8-flash-next-dflash2.gguf
```

Every expert stays in pinned RAM if it fits (about 22 GB for Qwen4 UD-Q4_K_XL, 46 GB for QFN IQ3_S), and the ones in use also in
VRAM. The GPU runs a whole decode step alone. When it reads a missing expert over PCIe, it stores it in the slot of the
expert that was used least, from a list the host prepares between steps. The text does not depend on the cache size or on
drafting. Prompts run in batches of up to 4,096 tokens (`--batch`), whose buffers borrow expert slots.

| Setting | Drafts from |
|---|---|
| Qwen4 file with an MTP layer | that layer, up to 5 tokens deep depending on how many were right lately. `MOFU_QWEN4_DRAFT=0` turns it off |
| `--draft FILE.gguf` | a DFlash-2 drafter: blocks of 8 rows, of which up to 5 drafts are verified while their joint probability is at least 0.5 |

A full session reset clears the drafter's acceptance history and any pause. A direct continuation keeps both.
Rewinding to an earlier checkpoint ends the pause and moves the acceptance estimates halfway back to their initial values.

Experts may be Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS or Q2_0.

Windows says how much RAM a GPU may map. On the current version that is about 80% of it, on others half, and the planner
goes by the reported amount. It leaves 4 GiB of RAM free, or a sixteenth if that is more. A PC with 64 GB and 10 GB in use
can so just keep all experts of QFN pinned.

With less, most experts are in one place only: in VRAM, in pinned RAM, in ordinary RAM, or just in the model file. While the
GPU computes a step, the host copies the experts that will leave VRAM next back to pinned RAM, so that their slots can be
taken without waiting. An expert that has no such copy yet swaps places with the one that takes its slot. For one that is not
pinned the GPU asks the host and waits.

When a pinned allocation fails, the engine retries with smaller chunks. Unfilled slots in each size class increase
the ordinary RAM allowance by the same number of records, within the host budget. The session summary reports expert
fetches outside pinned RAM, how many came from the model file and the combined time spent fetching. File reads may
hit the Windows file cache. These times include transfers for prompt processing and refilling borrowed slots.

QFN IQ3_S with DFlash-2 through the server, RX 9070 XT, temperature 0, 4,077-token prompt:

| RAM | in use by others | pinned | only in the file | tok/s | prompt |
|---:|---:|---:|---:|---:|---:|
| 192 GB | 21 GB | 47 GB | – | 91.3 | 2,880–2,960 tok/s |
| 64 GB | 11 GB | 47 GB | – | 91.2 | 2,880–2,960 tok/s |
| 64 GB | 21 GB | 38 GB | – | 79.9 | 2,650–2,760 tok/s |
| 32 GB | 11 GB | 17 GB | 21 GB | 59.3 | 1,500–1,660 tok/s |

Qwen4 UD-Q4_K_XL planned for 32 GB with 11 GB in use wrote 154 tok/s, against 165 tok/s with all experts pinned.

The rows below the first come from `--host-limit` on a PC with 192 GB, which plans for that much RAM with as much of it in
use as there is now. Windows had the whole model file in its cache there, so a real 32 GB PC is slower, depending on its SSD.

Pinned memory, the requests of the GPU for experts it does not find, and the ordinary-RAM level are in `memory.cpp`. A read
that fails or takes longer than 1.5 s ends the request with an error, and the model has to be loaded again. `--secondary ID`
puts experts of QFN on a second GPU, see [docs/second-gpu-experts.md](docs/second-gpu-experts.md).

### Image input (QFN, Qwen4, Gemma 4, Muse-Glimmer and NemoChonk)

`mofu serve --mmproj FILE` reads images with the model's vision encoder (`backends/vision/`, projectors `qwen3vl_merger`, `gemma4v`, `muse-glimmer-1.5` and `pixtral`). The encoders run in FP16 on the matrix cores. Their weights stay in pinned host memory; the next layer is uploaded while the current one computes, so VRAM holds two layers and the working buffers (306 MiB for Qwen at 2048 tokens per image, 319 MiB for Gemma at 1024).

| Encoder | Image tokens | RX 9070 XT | RX 9060 XT, PCIe 4.0 x4 |
|---|---:|---:|---:|
| Qwen | 300 | 42 ms | 176 ms |
| Qwen | 1024 | 146 ms | 277 ms |
| Qwen | 2000 | 346 ms | 634 ms |
| Gemma 4 | 80 | 37 ms | 195 ms |
| Gemma 4 | 280 | 94 ms | 247 ms |
| Gemma 4 | 1024 | 445 ms | 804 ms |
| Muse-Glimmer | 252 | 96 ms | |
| Muse-Glimmer | 1369 | 411 ms | |
| Muse-Glimmer | 2000 | 616 ms | |
| NemoChonk | 265 | 87 ms | |
| NemoChonk | 1405 | 612 ms | |
| NemoChonk | 2039 | 1,070 ms | |

- **QFN and Qwen4:** image cells enter the prompt pass as rows with interleaved M-RoPE positions from a per-cell table.
- **Gemma 4 26B and 31B:** image tokens attend to each other in both directions on the sliding-window layers, and backwards only on the global ones. An image therefore has to lie in one prompt batch (`include/rdna4/runtime/image_batch.hpp`), which limits it to 1024 tokens and to `--batch`. Those batches run a second instance of the D256 prefill attention (`SPAN`); text batches keep theirs. The prompt puts a line break after each image, because 31B QAT otherwise reads a digit right behind it twice ("line 5" as "line 55", in llama.cpp too).
- **Muse-Glimmer:** the encoder attends in windows of 16 x 16 tokens except on every fourth layer and the last. One GPU takes up to 1,024 tokens an image by default, two take 2,048. Its weights need 3.7 GB of RAM.
- **NemoChonk:** images keep their shape up to 1,540 pixels on the longer side, with a break token after each line of patches. 3.2 GB of RAM.

Encoded images are kept in RAM (up to 256 MiB), so later turns of a chat do not encode them again. KV reuse stops at the first image that differs. Tests: `vision` and `server_api_test`.

### Qwen3.5 hybrids (`qwen35`, `qwen35moe`)

`backends/qwen35` runs both the dense (`qwen35`: 4B, 9B, 27B) and routed MoE (`qwen35moe`: 35B-A3B, 122B-A10B) hybrid GDN + full-attention models natively on RDNA 4 (`MOFU_QWEN35_HIP`, built by default with `-DRDNA4_HIP=ON`). Supports single and dual GPUs, Q8_0 KV cache, host-layer streaming, file-backed expert tiers, and recurrent prefix checkpoints (`rewind_prefix`).

- `MOFU_QWEN35_KV_Q8=0` uses FP16 keys and values instead of Q8_0. `MOFU_QWEN35_PREFILL=N` caps the prompt batch.
- Tests: `qwen35_cpu` (no model needed) and `qwen35_gpu` (`MOFU_QWEN35_TEST_FULL=1` enables extended multi-tier parity checks).
- `tests/qwen35_chat_goldens.py` rewrites the expected prompts from the template in a GGUF.

### Tool calls and thinking

`src/chat_template.cpp` writes the tools and earlier calls of a request in the format the model was trained on, and
`src/chat_reply.cpp` reads calls back out of the reply while it streams. `tool_choice` `required` or a named function starts
the reply with the opening of a call. The thinking part goes to `reasoning_content`. Tags that belong to neither do not reach
the client. The prompts match the templates in the GGUF files, checked against jinja. Tests: `chat` and `server_api_test`.

Qwen3.5 answers with or without thoughts. The small models do not think unless told to, the large ones do unless told not to.
Requests choose with `"chat_template_kwargs": {"enable_thinking": true}` or `false`. Other templates ignore that. Clients that
send `reasoning_content` back with the assistant messages let the model go on from its thoughts between tool calls.

### Prefix reuse with a drafter (QFN and Qwen4)

Chats reuse the committed prefix with MTP and DFlash-2 drafting too. A rewind restores the target's recurrent state from the
nearest checkpoint. The MTP layer needs nothing, since later rows overwrite its cells. `generate()` keeps one checkpoint per
prompt, in front of the reply header (`GenerationRequest::reply_header`).

A second turn behind 4,070 reused tokens began after 128 ms with Qwen4 (71 new tokens) and 309 ms with QFN (52 new tokens).

### End of a decode step (Gemma 4, Muse-Glimmer, NemoChonk, generic)

These backends wait for a step on a flag in mapped memory (`rdna4/runtime/stream_done.hpp`) instead of
`hipStreamSynchronize`, which returns 50-180 us late on Windows. An event record submits the work; a `hipStreamQuery` after
a launch costs up to 170 us of GPU time, once per layer where the CPU computes experts. Copies of up to 1.25 MB inside a step
run as kernels, because a DMA copy makes the queue change engines. `MOFU_STREAM_SYNC=1` restores the HIP calls.

Milliseconds per token before and after, short prompts, greedy, 160 tokens (100 for the CPU-expert rows):

| Model | GPUs | Before | After |
|---|---|---:|---:|
| Gemma 4 26B | 9070 XT | 5.64 | 5.53 |
| Gemma 4 26B, MTP | 9070 XT | 3.63 | 3.54 |
| Gemma 4 26B, 44% of experts on the CPU | 9070 XT | 15.63 | 12.42 |
| Gemma 4 26B, MTP, 44% of experts on the CPU | 9070 XT | 11.95 | 10.66 |
| Gemma 4 31B | dual | 23.59 | 23.45 |
| Gemma 4 31B, MTP | dual | 12.02 | 11.84 |
| Muse-Glimmer | dual | 21.53 | 21.24 |
| Muse-Glimmer, DFlash-2 | dual | 16.01 | 14.97 |
| NemoChonk 95B | 9070 XT | 21.3 | 20.2 |
| NemoChonk 95B | dual | 18.9 | 16.8 |
| NemoChonk 95B, MTP | dual | 16.9 | 15.3 |
