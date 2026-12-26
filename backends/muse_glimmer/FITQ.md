# Muse-Glimmer FITQ files

Status: the CPU side is complete (reader, reference math, planner). The GPU engine cannot run these files yet and refuses
them before touching a device. `--plan-only` and `mofu-inspect` accept them.

```
mofu D:\models\Muse-FITQ\t4 --draft D:\models\Muse-FITQ\drafters\5l-kor\drafter.fitq --ctx 65536 --plan-only
mofu-inspect plan-muse t4 15872 262144 drafters\5l-kor          one GPU with 15.5 GiB net, no GPU is touched
mofu-inspect plan-muse t4 15872,15872 524288 drafters\5l-kor    two GPUs
```

A path is a `*.fitq` file or a folder with exactly one. No Python index and no GGUF is needed.

| What | From |
|---|---|
| Model configuration | the header of `model.fitq` (`meta.model.config.text_config`) |
| Vocabulary, merges, special tokens, BOS rule | `tokenizer.json` |
| BOS and end-of-generation IDs | `generation_config.json` |
| Chat template | `chat_template.jinja` |

The last three files have to sit beside the checkpoint. Their size and SHA-256 are compared with the header. For `t4` the
result equals the tokenizer of the GGUF release, token by token.

## Code

- `include/rdna4/fitq_format.hpp`: container, all seven code types and six storage kinds, reference math.
- `fitq_model.hpp`: configuration, tensor map, memory ledger, conventions of the Muse tensors.
- `plan_muse_fitq` in `src/planner.cpp`: placement. Two GPUs are used when one is too small or with `--secondary`.

`File::open` checks the header, its signature and the layout of every part. It does not read the payload. `File::verify`
hashes a tensor, `ctest -R muse_fitq_files` does it for the published files (folder: `MOFU_MUSE_FITQ_DIR`).

## Memory

Bytes on the GPU, parts aligned to 256 bytes, norms as FP32:

| | weights | in host RAM |
|---|---:|---:|
| `t4` | 13,584,769,792 | 2,689,662,976 (BF16 embedding) |
| `5l-kor` | 753,511,680 | 104,256,768 (codebooks) |
| `3l-kor` | 325,324,288 | 104,256,768 |
| GGUF DFlash-2 | 1,664,005,120 | 206,897,152 |

Scratch is a contract for the engine, not a measurement: fixed slabs of 128 MiB (target), 64 MiB (activations), 64 MiB
(spare) and 128 MiB (drafter), for prompt chunks of up to 256 tokens. The Q8_0 cache takes 7,072 bytes per token plus
48,881,664 bytes for the sliding windows.
