# Native Integration Record · 0.3.6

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

### Gemma 4 26B text regeneration (experimental, source builds)

Set `MOFU_G4MOE_SPLIT_LAST=1` before loading the model to run the last prompt
token through single-row decode, as on a repeated request that reuses all but
one token. Earlier batches keep their boundaries. This can change the first
greedy answer, so the default is off. Image batches are untouched. Different
prefix histories can still change earlier batch boundaries and the output.

### Muse FITQ verification (source builds)

For the t4 target and 5l-kor drafter, try `MOFU_MUSE_DFLASH_BLOCK=4` for chat.
The block includes the anchor, leaving up to three proposals. The default of
eight can work better on highly predictable text. Changing proposal length can
change a sampled answer at the same seed.

`MOFU_MUSE_VERIFY_GRAPH=1` opts into HIP graph replay of the multi-row FITQ
target verifier. This is separate from the drafter graph. It requires the
target graph path and no stage profiler. Windows crossing a split boundary
use eager verification. The option is off by default because short chat tests
on the RX 9070 XT showed no speedup.

### Adaptive draft lengths (experimental, source builds)

These options are off by default. Set them before starting the server.
Changing proposals can change sampled text even at the same seed.

- `MOFU_MUSE_FITQ_AUTO=1` starts a FITQ drafter on the Muse FITQ target at
  four rows. Three full matches switch to eight rows. Two rounds in a row
  with fewer than four accepted proposals switch back. Leave the DFlash block,
  confidence and adaptive-window overrides unset.
- `MOFU_QWEN4_MTP_RAMP=1` limits the built-in Qwen4 MTP layer to one proposal
  until the first token is consistently correct. Three full matches at depth
  three or greater allow a probe at maximum depth. The existing confidence
  check still selects the rows to verify. QFN uses a separate block drafter.

### Muse DFlash-2 adaptive blocks (experimental, source builds)

Set `MOFU_MUSE_DFLASH_ADAPTIVE=1` before starting a sampled Muse session with `--draft`.
The drafter starts with four rows and switches to eight after three or more accepted
tokens in one round. Three consecutive shorter matches switch it back to four.
Verification width uses a short-context RDNA4 cost estimate and recent acceptance
by confidence range. The two HIP graphs are captured on demand. Sampling still
uses the target distribution, but changing proposals can change fixed-seed text.
The default is off. Greedy decoding and explicit `MOFU_MUSE_DFLASH_BLOCK` or
`MOFU_MUSE_DFLASH_CONF` settings keep the original policy.

### Muse multi-row verification (source builds)

By default Muse processes 5–8 verification rows (both greedy and sampled) in
one pass over each Q4_K matrix, with Q/K/V/gate fused into a single multi-segment
launch for 2–8 rows and batched softcap+argmax. The kernel matches the target
GEMV accumulation and reduction order bit for bit. Set `MOFU_MUSE_VERIFY_WIDE=0`
to restore the two-pass path. With one-pass wide verify active, the default
DFlash-2 confidence floor is `0.25` (override with `MOFU_MUSE_DFLASH_CONF`).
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

### Experts outside VRAM (Gemma 4 26B and Inkling-2-Mini on one GPU)

Every layer runs on the GPU. Experts without a slot in VRAM are in pinned RAM, and a decode step never waits for the CPU:

1. Between steps the host offers 128 to 192 slots (48 to 72 of each size for Inkling) with little-used experts that also have a copy in RAM.
2. The router looks its experts up in a table on the GPU. One that is only in RAM gets the next slot on offer.
3. The kernels that compute with an expert copy their part of it into the slot first. If no slot is left they read it from RAM.
4. After the step the host reads which slots were taken and copies the experts that leave next to RAM, on a second stream.

Uses are counted with a memory of 64 tokens. Prompts bring the missing experts over in groups and then keep the ones they used
most. RAM holds the experts without a slot and at least 128 more (48 of each size for Inkling). While a quarter of the RAM and at
least 8 GiB stay free, it holds up to three times what is missing: an expert with a copy leaves VRAM without a transfer, and more
slots are on offer. A slow PCIe link needs that most: RX 9060 XT on PCIe 4.0 x4 with 2385 of 3840 experts in VRAM, MTP 67 -> 104
tokens/s, without draft 74 -> 81. Before, drafts were slower than no drafts there. With slower links simulated on an RX 9070 XT
(every fetch read 1, 2, 4 or 8 times), three drafts stay the best length or within 1% of it on average, so the length does not
depend on the link: 273 / 244 / 197 / 148 tokens/s with drafts, 189 / 174 / 152 / 123 without. The kernels compute the same as with
every expert in VRAM. If Windows does not give the pinned RAM, those experts run on the CPU as before.
`MOFU_G4MOE_CACHE=0` turns the cache off for Gemma, `MOFU_G4MOE_STATS=1` and `MOFU_INKLING_STATS=1` print hit rates.
Code: `rdna4/runtime/expert_cache.hpp` and `expert_residency.hpp`. Tests: `gemma4moe_cpu`, `planner`, `inkling2_plan_chat`.

### Thinking levels and unloading

`thinking_levels()` names the levels a chat template offers; `format_chat()` takes one of them. Its prompts were compared with
the published templates rendered by Jinja: 204 cases (ten templates, every level, with and without tools), all equal.

With `--keep-alive` the server that owns the port never touches a GPU. `ModelKeeper` starts `mofu serve` once more with the same
options on a free loopback port (`launch_model_process()`), passes the requests on as they came and ends that process when the
time is up. Destroying the engine in the same process was tried first: HIP kept 2.2 GiB of VRAM, a second load of
Qwen4 failed with `unspecified launch failure`, and Gemma had room for fewer experts. A pipe tells the process to end, also if
the server crashes. Without `--keep-alive` there is one process, as before.

RX 9070 XT, 16K context: VRAM in use after unloading is 0.15 GiB, the idle level, for every model; answers at temperature 0 and speeds
are the same after each load. The first reply after unloading takes 3 s (Qwen3.5 9B), 6 s (Gemma 4 26B), 9 s (Qwen4, Muse FITQ), 8 s
(Inkling) and 20 s (Qwen3.8), with the model file in the Windows file cache.

### JSON replies

A reply with `response_format` may only use tokens that the grammar allows. Listing them walks the whole vocabulary: 14-27 ms a
token for Gemma 4. One token is checked in 0.3 us, so `Sampler::sample_legal()` asks about the likeliest tokens until top-k, top-p
and min-p are settled, and picks what the full list would give, to the bit (`json_grammar` test). The list remains for the places
where few tokens are legal. Drafts work too: `Sampler::rule()` carries the grammar into the sampled round of every backend, through
`detail::accept_sampled()` or `detail::RowPicker`.

RX 9070 XT, 12 subtitles into Korean as JSON, temperature 1, tokens/s:

| Model | Plain text | `json_schema` in 0.3.5 | in 0.3.6 |
|---|---:|---:|---:|
| Gemma 4 26B | 203 | 57 | 199 |
| Gemma 4 26B, MTP | 304 | 54 | 303 |
| Qwen4-35B-A3B, MTP | 200 | 50 | 200 |
| Muse FITQ `t4`, DFlash-2 | 66 | 27 | 66 |
| Inkling-2-Mini | 109 | 32 | 106 |
| NemoChonk, MTP | 74 | 21 | 72 |

### VRAM of other programs (Windows)

HIP and the DXGI budget describe this process only. The planner asks Windows (`D3DKMTQueryStatistics`) for the memory that is
resident on the GPU and plans with the rest, less 5%: above about 95% in use Windows moves allocations to RAM, and
every token then waits for PCIe. If the model cannot run in what is left, the plan ignores the other programs and warns.

RX 9070 XT, tokens/s with VRAM held by another program, greedy, same prompts and same text in every column of a row:

| Model | Held | 0.3.3 | 0.3.4 |
|---|---:|---:|---:|
| Gemma 4 26B, MTP | 0 GB | 301 | 303 |
| Gemma 4 26B, MTP | 2 GB | 116 | 282 |
| Gemma 4 26B, MTP | 5 GB | 71 | 262 |
| Gemma 4 26B | 5 GB | 57 | 191 |
| Inkling-2-Mini | 4 GB | 66 | 91 |
| Qwen4-35B-A3B | 4 GB | 112 | 163 |
| Qwen3.5-35B-A3B | 4 GB | 74 | 127 |

### RAM

Plans start from the RAM that is free, less a reserve for other programs. Model files are read through a mapping, and its
pages are given back once the data is in VRAM or in a pinned copy (`rdna4/runtime/file_pages.hpp`). Before, Windows counted
them as RAM in use: 39 GB instead of 19 GB for Qwen3.5-35B, 19 instead of 3 GB for Inkling-2-Mini, 14 instead of 0.4 GB for
Muse FITQ.

With too little RAM for a copy of every expert, Qwen3.5 keeps each one in VRAM or in RAM. Experts that will lose their slot
next are copied to RAM, into the records of experts that will stay in VRAM. Only if both together are too small, the least
used ones are left to the model file. With 3 GB of VRAM held and 20 GB of RAM free that took Qwen3.5-35B-A3B from 94 to
125 tokens/s. The plan says how much of a model has no room in memory.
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
