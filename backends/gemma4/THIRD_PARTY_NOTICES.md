# Third-party notices

## ggml / llama.cpp

The GGUF reader, the quantized block layouts (`block_q4_K`, `block_q6_K`, `block_q8_0`, `block_q8_1`, ...) and their
dequantization follow the formats defined by ggml / llama.cpp, so that GGUF files produced by llama.cpp load unchanged.

https://github.com/ggml-org/llama.cpp

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## FITQ

`fitq.inc` follows the FITQ 1.0 format and adapts its Apache-2.0 reference arithmetic for HIP vector operations.

Source: https://github.com/Morrowmake/fitq/blob/main/FORMAT.md
Copyright 2026 Morrowmake. Licensed under the Apache License 2.0, full text in `licenses/apache-2.0.txt` of this repository
and of the release ZIPs.
