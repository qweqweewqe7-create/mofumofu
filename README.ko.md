<div align="center">

<img src="assets/hero.webp" width="760" alt="햇살 드는 창가에서 쿠션을 끌어안은 mofumofu 마스코트" />

# mofumofu

**Windows에서 AMD Radeon RDNA 4 GPU로 GGUF·FITQ 모델을 실행하는 네이티브 추론 엔진. 웹 UI와 OpenAI 호환 API를 내장했습니다.**

[![릴리스 v0.3.1](https://img.shields.io/badge/release-v0.3.1-f0604d)](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.3.1)
![Windows x64](https://img.shields.io/badge/Windows-x64-0078d4)
![AMD RDNA 4 gfx1200 / gfx1201](https://img.shields.io/badge/AMD_RDNA_4-gfx1200%2F1201-c8102e)
![ROCm 10.4 포함](https://img.shields.io/badge/ROCm_10.4-bundled-2d7d46)
[![MIT 라이선스](https://img.shields.io/badge/license-MIT-6e7b8f)](LICENSE)

[English](README.md) | **한국어**

**[v0.3.1 다운로드](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.3.1)** · [빠른 시작](#빠른-시작) · [성능](#성능) · [지원 모델](#지원-모델) · [현재 한계](#현재-한계)

</div>

<p align="center">
  <img src="assets/webui-preview.png" alt="Gemma 4 26B와 두 차례 대화한 mofumofu 웹 UI. VRAM 사용량, 생성 속도, 첫 토큰까지 걸린 시간, 수락된 드래프트 토큰 수가 표시됨." />
</p>

<p align="center"><sub>RX 9070 XT 한 장에서 Gemma 4 26B A4B + MTP 드래프트(temperature 0.7)를 실행 중인 내장 웹 UI. 아주 짧은 답변은 속도 편차가 크므로 평균 수치는 <a href="#성능">성능</a>을 참고하세요.</sub></p>

## 주요 특징

- **16GB GPU 한 장으로도 빠릅니다.** RX 9070 XT 한 장에서 MTP를 켠 Gemma 4 26B A4B가 **291 tok/s**를 냅니다. 같은 입력에서 가장 빠른 `llama.cpp` 설정은 222 tok/s입니다.
- **v0.3.0 신규 지원 — Qwen3.5(Dense·MoE), Inkling-2-Mini, Muse FITQ-Lightning.**
  - **`qwen35` · `qwen35moe`** (Dense 4B/9B/27B, MoE 35B-A3B/122B-A10B): 단일 RX 9070 XT에서 **Qwen3.5-9B** **4,016 PP / 92.7 TG** (128K: **2,915 PP / 69.4 TG**), **Qwen3.5-35B-A3B** 4K **7,360 PP / 130.8 TG** (32K: **6,579 PP / 117.4 TG**).
  - **`Inkling-2-Mini`** (`inkling2_loop` NVFP4/Q8_0): RDNA 4 전용 루프 트랜스포머 백엔드로 단일 RX 9070 XT 4K **3,667 PP / 106.2 TG** (듀얼 100% VRAM **3,998 PP / 83.0 TG**).
  - **`Muse-Glimmer-1.5-30B-FITQ-Lightning` (`t4`, 12.65 GiB) + FITQ `5l-kor` / `3l-kor` DFlash-2**: **단일 16GB GPU에서 30B Dense 모델 + DFlash-2 투기적 디코딩**을 실행합니다(`t4` 단독 **35.7 tok/s** 최대 282K 문맥; `+5l-kor` +718 MiB 한국어 **52.5 tok/s** / Python 코드 **100.5 tok/s** / 샘플링 채팅 **89.4 tok/s**, greedy 출력 100% 비트 일치).
  - **Gemma 4 D512 롱 컨텍스트 어텐션 2.3배 가속**: 추가 VRAM 0으로 Gemma 4 26B 단일 GPU 프리필이 **42K +20%(5,134 tok/s)**, **177K +54%(3,239 tok/s)**, **256K +63%(2,575 tok/s)** 빨라졌습니다(비트 동일).
- **64GB PC에 맞춘 자체 MoE 엔진.** 내장 `qwen4exp` 엔진이 16GB GPU 한 장에서 드래프트를 켠 **Qwen4-35B-A3B**를 **155 tok/s**, **Qwen3.8-Flash-Next(QFN)** 를 **95 tok/s**로 돌립니다. RDNA 4 GPU를 한 장 더하면 QFN은 **126 tok/s**가 됩니다.
- **일반 채팅에서도 투기적 디코딩이 동작합니다.** Gemma 4·Qwen4·NemoChonk의 MTP와 Muse-Glimmer(GGUF·FITQ)·QFN의 DFlash-2 모두 `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty` 설정에서 작동하며, 정확한 기각 샘플링으로 원본 모델의 출력 분포를 유지합니다.
- **도구 호출, JSON 출력, 이미지 입력.** OpenAI API가 `tool_calls`와 문법 제약 `response_format`(`json_object` / `json_schema`)을 스트리밍 포함 지원하며 Open WebUI 같은 클라이언트와 함께 쓸 수 있습니다. `--mmproj`를 지정하면 **Gemma 4 26B·31B**, **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next**, **Muse-Glimmer**, **NemoChonk**가 이미지도 읽습니다.
- **최대 512K~1M 초장문 고속 처리.** 문맥 상한이 각 모델 GGUF 최대치(최대 1M)까지 열렸습니다. 단일 RX 9070 XT에서 **Qwen4-35B-A3B**가 **500K 입력에서도 4,325 tok/s PP · 138~142 tok/s TG**를 유지하며, **Gemma 4 26B** Elastic KV는 `--ctx 262144`에서도 4K 기준 **174 tok/s**를 유지합니다. RX 9070 XT + RX 9060 XT 혼합 듀얼 GPU도 지원합니다.
- **약 66MB ZIP 하나면 끝.** 엔진, 웹 UI, API 서버, ROCm 10.4 런타임, Visual C++ 런타임이 모두 들어 있어 별도 툴킷을 설치할 필요가 없습니다.

## 빠른 시작

1. [v0.3.1 릴리스](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.3.1)에서 **`mofu-0.3.1-win64-rdna4-standalone.zip`** (약 66MB)을 받아 압축을 풉니다. 최신 AMD 그래픽 드라이버만 있으면 바로 실행됩니다. *(코드 서명이 없어 첫 실행 시 Windows SmartScreen 경고가 한 번 뜰 수 있습니다.)*
2. GGUF 모델을 준비합니다(ZIP에는 모델이 들어 있지 않습니다). 16GB GPU 한 장이라면 [`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/main/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf)로 시작하는 것을 권합니다.
3. 압축을 푼 폴더에서 PowerShell을 엽니다.

```powershell
.\mofu.exe doctor                                                  # GPU, 메모리, CPU 확인
$model = 'D:\models\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf'        # 내 모델 경로
.\mofu.exe serve $model                                            # 웹 UI와 API 시작
```

4. 브라우저에서 **http://127.0.0.1:8080** 을 엽니다.

일반 채팅에서 투기적 디코딩을 쓰려면 [MTP 드래프트](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/main/mtp-gemma-4-26B-A4B-it.gguf)를 내려받고 `--draft`를 붙여 실행합니다.

```powershell
.\mofu.exe serve $model --draft 'D:\models\mtp-gemma-4-26B-A4B-it.gguf'
```

## 성능

단위는 `tok/s`이며 **TG**는 생성, **PP**는 입력 처리 속도입니다. 모든 수치는 [SpeedBench](https://github.com/gpdev-Pilcothink/SpeedBench)로 쟀습니다. 두 엔진을 같은 OpenAI API로, 같은 입력을 넣어 측정합니다.

![생성 속도 막대그래프. 아래 표와 같은 수치입니다.](assets/speed-021-ko.png)

### RX 9070 XT 16GB 한 장

| 모델 | 드래프트 | mofumofu TG | llama.cpp TG | 배율 | mofumofu PP | llama.cpp PP |
|---|---|---:|---:|---:|---:|---:|
| **Gemma 4 26B A4B** (`QAT Q4_K_XL`) | MTP | **291** | 222 | **1.31×** | 6,027 | 4,197 |
| **Qwen4-35B-A3B** (`Q4_K_XL`) | MTP | **154.6** | 69.6 | **2.22×** | 4,369 | 1,437 |
| **Qwen3.8-Flash-Next** (`IQ3_S`) | DFlash-2 | **95.2** | 21.4 | **4.44×** | 2,288 | 320 |
| **NemoChonk-Nano-95B** (`MXFP4`) | MTP | **80.1** | 25.9 | **3.09×** | 951 | 1,130 |
| **Muse-Glimmer-1.5-30B** (`Q4_K_XL`) | — | **35.8** | 37.1 | 0.96× | 1,609 | 1,331 |
| **DeepSeek-V4.1-Flash** (`IQ2_XXS`) | — | **24.0** | 9.3 | **2.57×** | 320 | 213 |

### RX 9070 XT 16GB + RX 9060 XT 16GB

| 모델 | 드래프트 | mofumofu TG | llama.cpp TG | 배율 | mofumofu PP | llama.cpp PP |
|---|---|---:|---:|---:|---:|---:|
| **Gemma 4 31B** (`QAT Q4_K_XL`) | MTP | **84.5** | 23.1 | **3.66×** | 1,331 | 563 |
| **Muse-Glimmer-1.5-30B** (`Q4_K_XL`) | DFlash-2 | **110.7** | 52.6 | **2.10×** | 1,548 | 911 |
| **Qwen3.8-Flash-Next** (`IQ3_S`) | DFlash-2 | **126.1** | — | — | 2,326 | — |
| **NemoChonk-Nano-95B** (`MXFP4`) | MTP | **72.7** | — | — | 1,066 | — |
| **DeepSeek-V4.1-Flash** (`IQ2_XXS`) | — | **25.8** | — | — | 428 | — |

- MoE 모델은 GPU 한 장을 기준으로 만들었고, Dense 모델은 두 장에서 이득이 큽니다. Qwen3.8-Flash-Next는 `--secondary ID`를 줄 때만 두 번째 GPU를 씁니다. NemoChonk는 이 시험에서 한 장이 더 빨랐습니다(`--secondary -1`).
- llama.cpp 열의 ‘—’는 미측정입니다.

<details>
<summary>측정 조건</summary>

- Windows 11, 16코어 CPU, RAM 192GB. RX 9070 XT에는 모니터를 연결하지 않았고 화면은 RX 9060 XT가 담당합니다.
- 실제 데이터 8종(글, 코드, JSON, 무작위, 문학, 패턴, 수학, 추론)의 평균입니다. 입력 2,048토큰, 출력 최대 256토큰, 워밍업 후 작업마다 3회, 시드 20261224, temperature 0, 문맥 32K, 생각 모드 끔(NemoChonk는 항상 조금 생각합니다).
- 두 엔진 모두 같은 GGUF 파일을 쓰고, 토큰 수까지 같은 입력을 받았습니다. Muse-Glimmer는 llama.cpp에 mofumofu와 같은 입력을 만드는 템플릿을 지정했습니다.
- 엔진마다 드래프트를 켠 쪽과 끈 쪽 중 빠른 결과만 실었습니다. llama.cpp는 공식 b13578의 Vulkan·ROCm 중 빠른 쪽이며 KV 형식, 배치 크기, 메모리 매핑, 전문가 배치를 바꿔 가며 찾은 가장 빠른 설정입니다.
- 이 llama.cpp 버전은 Qwen3.8-Flash-Next용 DFlash-2 드래프트를 읽지 못해 드래프트 없이 쟀습니다.

</details>

### 일반 채팅에서의 드래프트

MTP와 DFlash-2는 샘플링을 켠 일반 채팅에서도 동작합니다. `temp 0.7, top-p 0.9`에서 RX 9070 XT 한 장: Gemma 4 26B 181 → **247**, Qwen4-35B-A3B 133 → **158**, Qwen3.8-Flash-Next 70 → **89**. 두 장: Gemma 4 31B 42.5 → **84**, Muse-Glimmer 47.5 → **66** tok/s. 짧은 채팅 입력에서 최대 256토큰씩 생성한 결과입니다. 같은 시드라도 드래프트를 켜면 문장이 달라질 수 있지만 원본 모델과 같은 확률 분포를 따릅니다.

### v0.3.0 신규 모델 (RX 9070 XT 16GB 한 장, Q8_0 KV, Greedy)

| 모델 | 입력 / 워크로드 | 드래프트 | PP | TG | VRAM |
|---|---|---|---:|---:|---:|
| **Qwen3.5-9B** (`UD-Q4_K_XL`) | 4K / 32K / 128K | — | **4,016** / 3,689 / 2,915 | **92.7** / 86.1 / 69.4 | 6.2~8.2 GiB |
| **Qwen3.5-35B-A3B** (`UD-Q4_K_XL`) | 4K / 32K | — | **7,360** / 6,579 | **130.8** / 117.4 | 14.5 GiB |
| **Inkling-2-Mini** (`UD-Q4_K_XL`) | 4K / 32K (단일) | — | **3,667** / 3,517 | **106.2** / 86.7 | 14.6 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | 4K / 32K / 110K | — | **1,450** / 1,297 / 1,009 | **34.8** / 33.1 / 29.3 | 13.1~13.8 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | 한국어 / Python 코드 (128 tok) | **FITQ `5l-kor`** (+718 MiB) | 1,156 / 1,068 | **52.5** / **100.5** | 13.9 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | 한국어 / Python 코드 (128 tok) | **FITQ `3l-kor`** (+310 MiB) | 1,169 / 1,056 | **48.0** / **81.7** | 13.5 GiB |

### 긴 문맥

| 모델 | GPU | 입력 | PP | TG |
|---|---|---:|---:|---:|
| **Gemma 4 26B A4B** + MTP *(0.3.0 D512)* | 단일 | 42K | **5,134** *(+20%)* | **246~255** |
| | | 177K | **3,239** *(+54%)* | **143~154** |
| | | 256K | **2,575** *(+63%)* | — |
| **Qwen4-35B-A3B** + MTP *(0.2.2)* | 단일 | 44K | 6,069 | **178~179** |
| | | 184K | 5,443 | **155~156** |
| | | 500K | 4,325 | **138~142** |
| **Qwen3.8-Flash-Next** + DFlash-2 | 단일 | 44K | 2,058 | **54~63** |
| | | 184K | 1,244 | **53~60** |
| | 듀얼 | 44K | 2,092 | **74~85** |
| | | 184K | 1,250 | **70~77** |
| **NemoChonk-Nano-95B** + MTP *(0.2.2)* | 단일 | 500K | 1,069 | **64~65** |
| | 듀얼 | 256K | 1,255 | **73~75** |
| | | 500K | 1,156 | **66~67** |

500K 행은 `--ctx 524288`, 나머지 행은 `--ctx 262144`(Qwen4 44K/184K는 200K) 기준이며 TG 범위는 첫 답과 재사용/후속 답입니다. 0.2.0에서 드래프트 없이 잰 값은 Gemma 4 26B 256K 입력 106, Muse-Glimmer 듀얼 256K 입력 29.9, DeepSeek-V4.1-Flash 듀얼 128K 입력 18.4 tok/s입니다.

- **Elastic KV (Gemma 4 26B)**: 비어 있는 KV 메모리를 모델 가중치에 빌려주고 대화가 길어질 때만 돌려받아, `--ctx`를 크게 잡아도 짧은 대화가 느려지지 않습니다.
- **4비트 압축 KV (DeepSeek-V4.1-Flash)**: 131,072토큰 분량의 KV 캐시와 인덱스 키를 **115MiB**에 저장합니다.
- **Q8_0 KV 기본 적용**: Muse-Glimmer와 NemoChonk에 기본으로 켜져 있습니다.
- **램 64GB PC(시뮬레이션)**: 192GB PC에서 `--host-limit`로 64GB에 맞춰 배치했을 때, Qwen3.8-Flash-Next(`IQ3_S`)는 다른 프로그램이 11GB를 써도 같은 속도를 유지했고 21GB를 쓸 때는 **75~80 tok/s**였습니다. 실제 32GB·64GB PC의 결과를 알려 주시면 큰 도움이 됩니다.

## 지원 모델

| 모델 | 구조 | 단일 16GB | 듀얼 16+16GB | 이미지 (`--mmproj`) | 샘플링 채팅 드래프트 | Greedy 드래프트 |
|---|---|---|---|---|---|---|
| **Gemma 4 26B A4B** | `gemma4` MoE | 가능 | GPU 1장 사용 | **지원** | MTP / 조회(Lookup) | MTP / 조회(Lookup) |
| **Gemma 4 31B** | `gemma4` dense | 불가(20GB 이상 필요) | 가능 | **지원** | MTP / 조회(Lookup) | MTP / 조회(Lookup) |
| **Qwen4-35B-A3B** | `qwen4exp` | [가능](PORTS.md#qfn-and-qwen4-35b-a3b) (램 64GB 권장, 32GB는 더 느림) | — | **지원** | 내장 MTP | 내장 MTP |
| **Qwen3.8-Flash-Next (QFN)** | `qwen4exp` | [가능](PORTS.md#qfn-and-qwen4-35b-a3b) (램 64GB 여유 권장, 32GB부터 느림) | [`--secondary ID` 지정 시](docs/second-gpu-experts.md) | **지원** | DFlash-2 | DFlash-2 |
| **Qwen3.5** (4B / 9B / 27B) · **Qwen3.5-MoE** (35B-A3B / 122B-A10B) | `qwen35`, `qwen35moe` | 가능 | 가능 | 미지원 | — | — |
| **Inkling-2-Mini** | `inkling2_loop` (`NVFP4`) | 가능 | 가능 (100% VRAM) | 미지원 | — | — |
| **Muse-Glimmer-1.5-30B** (GGUF · **FITQ `t4`**) | `muse` dense | 가능 (**FITQ + `5l-kor`/`3l-kor`**) | 가능 (GGUF TP2) | **지원** (GGUF) | DFlash-2 (GGUF·FITQ) | DFlash-2 / 조회(Lookup) |
| **NemoChonk-Nano-95B** | `nemochonk` MoE | 가능 | 가능 | **지원** | MTP-1 | MTP-1 |
| **DeepSeek-V4.1-Flash** | `deepseek41` MoE | 가능 (RAM + SSD) | 가능 | 미지원 | — | 조회(Lookup) |
| **Generic Dense** | `llama`, `qwen2`, `qwen3`, `mistral` | 가능 (`Q4_0`~`Q8_0`) | 가능 | 미지원 | — | — |

- 투기적 디코딩은 기본적으로 꺼져 있으며, GGUF 자체에 MTP 층이 들어 있는 **Qwen4-35B-A3B**만 예외로 켜져 있습니다. MTP·DFlash-2는 `--draft FILE`, 프롬프트 조회는 `--draft-lookup`으로 켭니다(둘 중 하나 선택).
- Greedy 전용 방식은 `temperature=0`, `repeat_penalty=1`에서만 동작하며 일반 채팅에서는 원본 모델로 자동 폴백합니다. API 응답의 `timings.draft_steps`와 `timings.accepted_draft_tokens`로 실제 동작을 확인할 수 있습니다.
- **QFN DFlash-2**는 GGUF 형식 드래프터(`dflash` 아키텍처, llama.cpp의 `convert_hf_to_gguf.py` 생성 형식)를 사용합니다.
- **Generic Dense**는 CPU 단위 검사와 GPU 커널 벤치마크를 통과했으며, 다양한 커뮤니티 GGUF 호환성 검증이 진행 중입니다.

## 웹 UI와 OpenAI API

`mofu serve`는 두 기능을 같은 포트(`http://127.0.0.1:8080`)에서 제공합니다.

- **채팅:** 답변을 스트리밍하며(`--mmproj` 로드 시 이미지 첨부 가능) 답변마다 생성 속도, TTFT, 재사용 KV 토큰, 수락된 드래프트 토큰을 표시합니다. 기본 설정은 **Balanced**(`temperature 0.7`)이며 **Greedy** 프리셋으로 `temperature 0`으로 전환합니다.
- **대시보드:** GPU별 실시간 VRAM, Windows 메모리 예산, 최근 요청 이력을 보여 줍니다.
- **API:** `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/api/status`를 제공하며 SSE 스트리밍, 도구 호출(`tool_calls`), `reasoning_content`를 지원합니다.

```powershell
# PowerShell 7.3 이상
curl.exe -s http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"mofu","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

OpenAI Python SDK에서는 `base_url="http://127.0.0.1:8080/v1"`을 지정합니다. 서버에 `--api-key`를 설정했다면 같은 키를, 설정하지 않았다면 `api_key="local"` 같은 임의의 값을 넣으면 됩니다.

<details>
<summary>요청 호환 범위와 브라우저 접근</summary>

**요청:** `content`는 문자열, `null`, `text` 배열을 지원하며 `--mmproj` 사용 시 `image_url`도 넣을 수 있습니다. 이미지는 `data:image/...;base64,` 형식이어야 하며 Windows가 읽을 수 있는 형식(JPEG, PNG, WebP, GIF, BMP, TIFF, 코덱이 있으면 HEIC)을 모두 받습니다. 외부 링크를 서버가 내려받지는 않습니다. `developer` 역할은 `system`으로 처리되고, `max_completion_tokens`가 `max_tokens`보다 우선합니다. 둘 다 없으면 채팅 답변은 남은 컨텍스트까지 쓸 수 있습니다(`/v1/completions`는 256토큰). `tools`와 `tool_choice`(`auto`, `none`, `required`, 특정 함수)는 모델마다 정해진 호출 형식으로 동작하고, 결과는 `tool` 메시지로 돌려줍니다. 답변의 생각 부분은 `reasoning_content`로 나옵니다. `n`은 1이어야 합니다. 응답의 `timings`에는 속도, TTFT, KV 재사용, 드래프트 통계가 포함됩니다.

**JSON 출력:** `/v1/chat/completions`의 `response_format`에 `{"type":"json_object"}` 또는 `{"type":"json_schema","json_schema":{"name":"reply","strict":true,"schema":{...}}}`를 지정할 수 있습니다. 웹 UI 설정에서 **Text**와 **JSON object**를 선택할 수 있습니다. JSON Schema v1은 기본 타입과 nullable 타입 배열, 객체 필드와 필수 키, `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`, `const`, 로컬 `$ref`와 `$defs`, `anyOf`, 타입이 겹치지 않거나 필수 구분 필드로 나뉘는 `oneOf`를 지원합니다. 허용된 모든 `strict` 설정에서 스키마를 적용합니다. 잘못되었거나 지원 범위를 벗어난 스키마는 HTTP 400을 반환하며, 오류에 `error.param`과 JSON Pointer를 담습니다.

JSON 출력에서는 `stop`을 비우고 도구를 끕니다. 메시지에 원하는 JSON의 역할과 필드의 의미를 적어 모델에 전달할 수 있습니다. 현재 백엔드는 대상 모델의 로짓으로 제약 샘플링을 수행합니다. 추론 텍스트는 별도 채널로 전달되며, `finish_reason: "stop"`은 완성된 JSON 값을 보장합니다. `"length"`는 생성 도중 토큰 한도에 도달했을 수도 있습니다. 스키마는 256 KiB, 중첩은 64단계, 컨테이너마다 멤버와 항목은 4,096개, 키는 16 KiB, 숫자 표기는 1,024바이트, JSON 본문은 1 MiB까지 허용됩니다.

**브라우저 접근:** `--api-key`가 없으면 자체 웹 UI와 루프백 출처(`localhost`, `127.x`, `[::1]`)의 브라우저 요청만 허용하며, 다른 사이트 요청이나 `localhost`/IP가 아닌 `Host`는 `403`으로 거부합니다. 다른 페이지를 허용하려면 `--allow-origin http://mypc.lan:8080`(`*`는 전체 허용)을 지정하세요. `--api-key`를 켜면 키를 보내는 모든 출처를 허용합니다. `curl`이나 SDK처럼 `Origin` 헤더가 없는 클라이언트에는 `Host` 검사만 적용됩니다.

</details>

## 추가 명령

```powershell
# 질문 하나에 답하기
.\mofu.exe $model -p "RDNA 4를 두 문장으로 설명해 줘." -n 128

# 콘솔 채팅 (/reset, /exit)
.\mofu.exe $model --chat --temp 0.7 --top-p 0.95 --min-p 0.05

# 이미지 입력: 해당 모델의 mmproj 파일 지정
.\mofu.exe serve $model --mmproj D:\models\mmproj-Qwen4-35B-A3B-BF16.gguf

# Qwen3.8-Flash-Next의 전문가를 두 번째 RDNA 4 GPU에도 올리기 (번호는 `mofu doctor`로 확인)
.\mofu.exe serve $model --draft D:\models\qwen3.8-flash-next-dflash2.gguf --secondary 0

# 단일 16GB GPU에서 Muse-Glimmer-1.5-30B FITQ-Lightning(t4) + FITQ 5L DFlash-2 실행
.\mofu.exe serve D:\models\Muse-Glimmer-1.5-30B-FITQ-Lightning\t4 `
  --draft D:\models\Muse-Glimmer-1.5-30B-FITQ-Lightning\drafters\5l-kor\drafter.fitq

# 드래프트 모델과 256K 문맥으로 서버 실행
.\mofu.exe serve $model --draft D:\models\mtp-gemma-4-26B-A4B-it.gguf --ctx 262144
```

이미 호환 ROCm 런타임(`amdhip64_7.dll`)이 `PATH`에 있고 [Visual C++ 재배포 패키지](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)가 설치되어 있다면 더 가벼운 **`mofu-0.3.1-win64-rdna4-bin.zip`** (약 15MB)을 받아도 됩니다. 전체 CLI 옵션과 하드웨어 세부 설명은 [영문 README](README.md#reference)를 참고하세요.

## 현재 한계

- **하드웨어:** Windows 11과 RDNA 4(`gfx1200`, `gfx1201`)만 지원합니다. Linux는 미지원이며, 32~64GB RAM 환경은 더 큰 호스트에서 `--host-limit`로 시뮬레이션해 검증했습니다(Qwen 모델 실행 전 큰 프로그램은 닫아 두는 것을 권합니다).
- **메모리:** Gemma 4 31B는 16GB GPU 한 장에 들어가지 않습니다. 연산용 GPU에 모니터가 연결돼 있으면 가용 VRAM이 줄어듭니다.
- **투기적 디코딩:** MTP, DFlash-2, Gemma 4 `--draft-lookup`은 샘플링과 함께 작동합니다. 다른 모델의 프롬프트 조회는 `temperature 0`, `repeat_penalty 1`에서만 동작합니다.
- **이미지:** DeepSeek과 Generic Dense는 미지원입니다. `mofu serve`(웹 UI, API)에서만 쓸 수 있고, 음성과 영상은 받지 않습니다.
- **API 및 동시 요청:** 요청들이 KV 캐시 하나를 공유해 한 번에 하나씩 처리됩니다. 아주 긴 문서를 처음 읽을 때는 몇 분 걸릴 수 있습니다.

## 소스 빌드

CPU 전용 빌드와 Windows HIP 빌드·패키징 방법은 [영문 README](README.md#building-from-source)를 참고하세요.

## 감사의 말과 라이선스

`mofumofu`는 ggml과 llama.cpp 커뮤니티, AMD ROCm을 비롯한 여러 프로젝트의 성과를 바탕으로 만들었습니다. 전체 출처는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)와 [PORTS.md](PORTS.md)에 있습니다.

[MIT 라이선스](LICENSE)로 배포합니다. 외부 구성 요소에는 각각의 라이선스가 적용됩니다.
