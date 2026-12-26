# Third-Party Notices

`mofumofu` incorporates code, quantization tables, and data derived from the following third-party components. All original notices and license files are preserved alongside their respective subdirectories.

`mofumofu` itself, including the author-owned `backends/deepseek41/` (`dsv41_engine`) backend, is licensed under the MIT License; see the root [LICENSE](LICENSE). The notices below cover the third-party portions only.

---

## 1. ggml / llama.cpp (MIT License)

GGUF v3 format definitions, quantized block layouts (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q8_1`, `Q8_K`, `IQ*`, `MXFP4`), codebook tables, and BPE/SentencePiece vocabulary conventions originate from `ggml` / `llama.cpp`.

- Vendored notices:
  - `backends/gemma4/THIRD_PARTY_NOTICES.md`
  - `backends/deepseek41/THIRD_PARTY_NOTICES.md`

```
MIT License
Copyright (c) 2023-2026 The ggml authors
```

---

## 2. Gemma 4 Engine Backend & FITQ Reference (MIT / Apache-2.0)

`backends/gemma4/` is integrated from `gemma4_engine` (MIT License, see `backends/gemma4/LICENSE`). Optional FITQ format support follows the FITQ 1.0 specification (Copyright 2026 Morrowmake, Apache-2.0; see `backends/gemma4/THIRD_PARTY_NOTICES.md` and `licenses/apache-2.0.txt`). The FITQ reader in `src/fitq_format.cpp` follows the same specification and its Apache-2.0 reference decoder. The stream test vectors in `tests/muse_fitq_cpu_test.cpp` are from its FORMAT.md (Copyright 2026 Morrowmake, CC BY 4.0).

---

## 3. DeepSeek V4.1 Engine Backend (MIT License, author-owned)

`backends/deepseek41/` is integrated from `dsv41_engine`, the `mofumofu` author's own original work, and is licensed under the MIT License together with `mofumofu` (see the root [LICENSE](LICENSE)). The third-party material it contains keeps its own notices in `backends/deepseek41/THIRD_PARTY_NOTICES.md`: the ggml / llama.cpp derived GGUF and quantization layouts (Section 1, MIT) and the Unicode character category tables (Section 4, Unicode License V3).

---

## 4. Unicode Character Categories (Unicode License V3)

`src/tokenizer_unicode.inc` derives its character category tables from the Unicode Character Database (Copyright © 1991-2024 Unicode, Inc., Unicode License V3; full text in `backends/deepseek41/THIRD_PARTY_NOTICES.md`).

---

## 5. stb_image (MIT License / public domain)

`src/vision/third_party/stb_image.h` (v2.34, Copyright (c) 2017 Sean Barrett) decodes the images sent to the server. It is used under the MIT License; the full text is at the end of the file and in `licenses/stb_image.txt` in the release ZIPs.

---

## 6. AMD ROCm runtime (Windows standalone ZIP)

The Windows standalone ZIP redistributes AMD ROCm runtime components, HIP (`amdhip64_7.dll`), AMD COMGR (`amd_comgr.dll`) and `rocm_kpack.dll`. HIP and kpack are under the MIT License (`licenses/rocm_runtime.txt`), COMGR under the Apache License 2.0 with LLVM exceptions (`licenses/amd_comgr.txt` in the ZIP).

---

## 7. Microsoft Visual C++ runtime (Windows standalone ZIP)

`msvcp140.dll`, `msvcp140_atomic_wait.dll`, `vcruntime140.dll` and `vcruntime140_1.dll` are unmodified redistributable files of Visual Studio, Copyright (c) Microsoft Corporation, distributed under the Microsoft Visual Studio license terms. They are not covered by the MIT License of `mofumofu`.
