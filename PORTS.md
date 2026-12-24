# Native Integration Record · 0.2.0

The build consumes in-tree backends under `backends/` without requiring external source trees. Never package local launchers, checkpoints, or private `_local/` artifacts for public distribution.

| Component | Path | Status in 0.2.0 | Notes |
|---|---|---|---|
| Shared Runtime | `include/rdna4/runtime/` | Production (`tp2_graph.hpp`, `expert_scheduler.hpp`, `contracts.hpp`, `decoder_desc.hpp`) | Shared across Muse, Generic, NemoChonk, and planner |
| Tokenizer / Sampler / HTTP Server | `src/tokenizer*.cpp`, `src/sampler.cpp`, `src/generation.cpp`, `src/openai_api.cpp`, `src/server_win32.cpp` | Production (CTest + live HTTP/SSE + universal KV prefix caching verified) | Zero external dependencies beyond WinSock2 (`ws2_32`) on Windows |
| Gemma 4 31B (+ MTP) | `backends/gemma4/` | Production (Dual TP2 + MTP verify graph `86.4 tok/s`) | MIT (`backends/gemma4/LICENSE`) |
| Gemma 4 26B A4B | `backends/gemma4moe/` | Production (Single 16 GB full-VRAM `182.4 tok/s` raw / `279.4 tok/s` w/ MTP, 100% exact) | Reuses `g4` fast GEMV & flash prefill; M=2..4 multi-token verify |
| Muse-Glimmer-1.5-30B | `backends/muse_glimmer/` | Production (Dual TP2 `1,600 PP` (4K) / `47.7 tok/s` raw / `75.1–111.5 tok/s` w/ DFlash-2, 100% exact) | 52-layer TP2 HIP Graph, fused QKVG & SwiGLU, 5-layer DFlash-2 drafter graph |
| Generic Dense | `backends/generic/` | Beta (1,471 CPU checks + the `g4` GPU kernels, own GEMV in `gemv.hip` for Q5_K and IQ4_XS) | Supports `llama`, `qwen2`, `qwen3`, `mistral` (incl. Mistral SWA + linear RoPE scaling) |
| QFN (+ DFlash-2), Qwen4-35B-A3B (+ MTP) | `backends/qwen4exp/` | One GPU: QFN `2,890–2,970 PP` (4K) / `73.5 tok/s` raw / `84.0–90.7 tok/s` w/ DFlash-2, Qwen4 `163 tok/s` w/ MTP | Reads the published GGUF files, see below |
| NemoChonk-Nano-95B | `backends/nemochonk/` | Production (`1,406 PP` w/ `PEER=1` / `50.0 tok/s` raw / `50.0–51.7 tok/s` w/ MTP-1 BF16+Q8_0) | Q8 split-plane dense, GPU0 dense HIP Graphs, 4-token AVX-512/AVX2 MXFP4 + Q8-parity GPU1 peer |
| DeepSeek-V4.1-Flash | `backends/deepseek41/` | Production (`712 PP` (4K) / `34.3 tok/s` 4K warm async TG, 84.2% VRAM hit, 99.7% resident) | MIT, author-owned (`dsv41_engine`, root [LICENSE](LICENSE)); ggml / Unicode notices in `backends/deepseek41/THIRD_PARTY_NOTICES.md` |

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
that fails or takes longer than 1.5 s ends the request with an error, and the model has to be loaded again. A plan for
experts on a second GPU is in [docs/second-gpu-experts.md](docs/second-gpu-experts.md).

### Image input (QFN, Qwen4 and Gemma 4)

`mofu serve --mmproj FILE` reads images with the model's vision encoder (`backends/vision/`, projectors `qwen3vl_merger` and `gemma4v`). The encoders run in FP16 on the matrix cores. Their weights stay in pinned host memory; the next layer is uploaded while the current one computes, so VRAM holds two layers and the working buffers (306 MiB for Qwen at 2048 tokens per image, 319 MiB for Gemma at 1024).

| Encoder | Image tokens | RX 9070 XT | RX 9060 XT, PCIe 4.0 x4 |
|---|---:|---:|---:|
| Qwen | 300 | 42 ms | 176 ms |
| Qwen | 1024 | 146 ms | 277 ms |
| Qwen | 2000 | 346 ms | 634 ms |
| Gemma 4 | 80 | 37 ms | 195 ms |
| Gemma 4 | 280 | 94 ms | 247 ms |
| Gemma 4 | 1024 | 445 ms | 804 ms |

- **QFN and Qwen4:** image cells enter the prompt pass as rows with interleaved M-RoPE positions from a per-cell table.
- **Gemma 4 26B and 31B:** image tokens attend to each other in both directions on the sliding-window layers, and backwards only on the global ones. An image therefore has to lie in one prompt batch (`include/rdna4/runtime/image_batch.hpp`), which limits it to 1024 tokens and to `--batch`. Those batches run a second instance of the D256 prefill attention (`SPAN`); text batches keep theirs. The prompt puts a line break after each image, because 31B QAT otherwise reads a digit right behind it twice ("line 5" as "line 55", in llama.cpp too).

Encoded images are kept in RAM (up to 256 MiB), so later turns of a chat do not encode them again. KV reuse stops at the first image that differs. Tests: `vision` and `server_api_test`.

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
