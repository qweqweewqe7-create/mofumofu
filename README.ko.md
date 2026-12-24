<div align="center">

<img src="assets/hero.webp" width="760" alt="햇살 드는 창가에서 쿠션을 끌어안은 mofumofu 마스코트" />

# mofumofu

**Windows에서 AMD Radeon RDNA 4 GPU로 GGUF 모델을 실행하는 네이티브 추론 엔진. 웹 UI와 OpenAI 호환 API를 내장했습니다.**

[![릴리스 v0.2.0](https://img.shields.io/badge/release-v0.2.0-f0604d)](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.2.0)
![Windows x64](https://img.shields.io/badge/Windows-x64-0078d4)
![AMD RDNA 4 gfx1200 / gfx1201](https://img.shields.io/badge/AMD_RDNA_4-gfx1200%2F1201-c8102e)
![ROCm 10.4 포함](https://img.shields.io/badge/ROCm_10.4-bundled-2d7d46)
[![MIT 라이선스](https://img.shields.io/badge/license-MIT-6e7b8f)](LICENSE)

[English](README.md) | **한국어**

**[v0.2.0 다운로드](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.2.0)** · [빠른 시작](#빠른-시작) · [성능](#성능) · [지원 모델](#지원-모델) · [현재 한계](#현재-한계)

</div>

<p align="center">
  <img src="assets/webui-preview.png" alt="Gemma 4 26B와 두 차례 대화한 mofumofu 웹 UI. VRAM 사용량, 생성 속도, 첫 토큰까지 걸린 시간, 수락된 드래프트 토큰 수가 표시됨." />
</p>

<p align="center"><sub>RX 9070 XT 한 장에서 Gemma 4 26B A4B + MTP 드래프트(temperature 0.7)를 실행 중인 내장 웹 UI. 아주 짧은 답변은 속도 편차가 크므로 평균 수치는 <a href="#성능">성능</a>을 참고하세요.</sub></p>

## 주요 특징

- **16GB GPU 한 장으로도 빠릅니다.** RX 9070 XT 16GB에서 Gemma 4 26B A4B의 4K 채팅 속도는 **172.9 tok/s**, 32K 대화의 후속 질문 첫 토큰 지연은 **123ms**로 `llama.cpp` Vulkan·ROCm보다 빠릅니다.
- **64GB PC에 맞춘 자체 MoE 엔진.** 내장 `qwen4exp` 엔진으로 단일 16GB GPU에서 **Qwen4-35B-A3B** **132~134 tok/s**(내장 MTP 적용 시 **163~164 tok/s**), **Qwen3.8-Flash-Next(QFN)** **73 tok/s**(DFlash-2 적용 시 **82~92 tok/s**)를 냅니다.
- **일반 채팅에서도 투기적 디코딩이 동작합니다.** Gemma 4·Qwen4·NemoChonk의 MTP와 Muse-Glimmer·QFN의 DFlash-2 모두 `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty` 설정에서 작동하며, 정확한 기각 샘플링으로 원본 모델의 출력 분포를 유지합니다.
- **이미지 입력(`--mmproj`) 지원.** `mofu serve`(웹 UI 및 OpenAI API)에서 **Gemma 4 26B·31B**, **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next**에 이미지를 함께 보낼 수 있습니다.
- **긴 문맥을 설정해도 짧은 대화가 느려지지 않습니다.** Gemma 4 26B는 `--ctx 262144`에서도 4K 입력 기준 **174 tok/s**를 유지하며 대화가 길어질 때만 KV 메모리를 늘립니다. RX 9070 XT + RX 9060 XT 혼합 듀얼 GPU도 지원합니다.
- **약 64MB ZIP 하나면 끝.** 엔진, 웹 UI, API 서버, ROCm 10.4 런타임, Visual C++ 런타임이 모두 들어 있어 별도 툴킷을 설치할 필요가 없습니다.

## 빠른 시작

1. [v0.2.0 릴리스](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.2.0)에서 **`mofu-0.2.0-win64-rdna4-standalone.zip`** (약 64MB)을 받아 압축을 풉니다. 최신 AMD 그래픽 드라이버만 있으면 바로 실행됩니다. *(코드 서명이 없어 첫 실행 시 Windows SmartScreen 경고가 한 번 뜰 수 있습니다.)*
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

별도 표시가 없으면 Windows 11에서 모니터를 연결하지 않은 **RX 9070 XT 16GB(`gfx1201`)** 기준입니다. ‘듀얼’은 여기에 **RX 9060 XT 16GB(`gfx1200`)** 를 더한 구성입니다. **PP**는 입력 처리 속도, **TG**는 생성 속도이며 단위는 모두 `tok/s`입니다.

![RX 9070 XT 한 장에서 Gemma 4 26B A4B를 측정한 막대그래프. 4K 채팅 생성 속도는 mofumofu 172.9, llama.cpp Vulkan 162.9, llama.cpp ROCm 118.8 tok/s. MTP 투기적 디코딩을 켜면 채팅 속도가 186.0에서 245.1 tok/s로 오름.](assets/bench-9070xt.svg)

*위: 4,110토큰 입력 · 128토큰 생성(3회 중앙값). 아래: 별도 12회 시험(짧은 입력 5개 + 4K 입력 1개, 각 최대 256토큰). MTP 효과는 아래 그래프의 186.0과 245.1 tok/s를 비교하세요.*

### llama.cpp b13578과 비교

RX 9070 XT 한 장, Gemma 4 26B A4B(`QAT UD-Q4_K_XL`), 드래프트 미사용:

| 엔진 | 4K 채팅 TG | 4K 채팅 TTFT | 32K 후속 질문 TG | 32K 후속 질문 TTFT |
|---|---:|---:|---:|---:|
| **mofumofu** (ROCm 10.4) | **172.9 tok/s** | **695ms** | **165.6 tok/s** | **123ms** |
| llama.cpp Vulkan | 162.9 tok/s | 1,004ms | 140.0 tok/s | 460ms |
| llama.cpp ROCm 10.0 | 118.8 tok/s | 858ms | 109.6 tok/s | 268ms |

<details>
<summary>측정 조건과 greedy 결과</summary>

- 세 엔진 모두 같은 GGUF 파일과 입력, Q8_0 KV, 배치 1,024, CPU 스레드 16개를 사용했습니다(`llama.cpp` 커밋 `58b4833a3`, `mofumofu` 0.2.0 출시 직전 빌드).
- **4K 채팅**: 입력 4,110토큰 · 생성 128토큰, 워밍업 1회 후 3회 측정(`temp 0.7, top-k 40, top-p 0.9, min-p 0, 반복 패널티 1.0, seed 42`).
- **32K 후속 질문**: 32,778토큰 대화를 먼저 읽힌 뒤 약 200토큰이 추가되는 질문을 3회 측정. 세 엔진 모두 캐시된 앞부분을 재사용했습니다(중앙값 32,784토큰).
- 클라이언트 기준 중앙값입니다. TTFT는 HTTP 요청~첫 텍스트, TG는 첫 텍스트~스트림 종료 기준입니다.
- **4K greedy**: mofumofu `172.9 tok/s`(`705ms`), Vulkan `163.7 tok/s`(`1,005ms`), ROCm `118.9 tok/s`(`857ms`).

</details>

### 투기적 디코딩

| 모델과 드래프트 | 설정 | 드래프트 끔 | 드래프트 켬 | 향상 |
|---|---|---:|---:|---:|
| **Gemma 4 26B + MTP**, 단일 | Greedy | 185.6 | **274.3** | **1.48배** |
| | `temp 0.7, top-p 0.9` | 186.0 | **245.1** | **1.32배** |
| | `temp 0.7, top-p 0.9`, 반복 패널티 1.1 | 176.5 | **238.5** | **1.35배** |
| **Gemma 4 31B + MTP**, 듀얼 | Greedy 및 채팅 설정 5종 | 44 | **83~89** | **1.9~2.0배** |
| **Qwen4-35B-A3B + 내장 MTP**, 단일 | `temp 0` 및 `0.7` | 132~134 | **163~164** | **1.23배** |
| **Qwen3.8-Flash-Next(QFN) + DFlash-2**, 단일 | `temp 0` ~ `1.0` | 73 | **82~92** | **1.12~1.26배** |

<details>
<summary>측정 메모</summary>

- **Gemma 4 26B**: `mofu serve`에서 설정마다 최대 256토큰씩 12회 생성(짧은 입력 5개 + 4K 입력 1개, 시드 2개; 채팅 설정 수락률 53%).
- **Gemma 4 31B**: 명령줄에서 설정마다 200토큰씩 1회 생성.
- **Qwen4-35B-A3B**(`UD-Q4_K_XL`, 24GB)와 **QFN**(`IQ3_S`, 전문가 45GB): RX 9070 XT 한 장에서 짧은 입력 3개 측정.
- 샘플링 상태에서 드래프트를 켜면 같은 시드라도 답변 문장이 달라질 수 있지만, 원본 모델과 완전히 동일한 확률 분포를 따릅니다.

</details>

### 모델별 처리 속도 (4K 입력)

| 모델 | GPU | PP (tok/s) | TG (tok/s) | 드래프트 사용 TG |
|---|---|---:|---:|---:|
| **Qwen4-35B-A3B** (`UD-Q4_K_XL`) | 단일 | 4,700~5,300 | **132~134** | **163~164** (내장 MTP) |
| **Qwen3.8-Flash-Next / QFN** (`IQ3_S`) | 단일 | 2,890~2,970 | **73.5** | **84.0~90.7** (DFlash-2) |
| **Muse-Glimmer-1.5-30B** | 단일 | 1,555 | 36.0 | — |
| **Muse-Glimmer-1.5-30B** | 듀얼 | 1,600 | 45.6 | **75.1** (DFlash-2, greedy) |
| **NemoChonk-Nano-95B** | 단일 | 1,102 | 44.7 | — |
| **NemoChonk-Nano-95B** | 듀얼 | 1,284 | 49.9 | 50.0~51.7 (MTP-1, greedy) |
| **DeepSeek-V4.1-Flash** | 듀얼 | 712 | 34.3 | — |

- **램 64GB PC 기준**으로 배치할 때 QFN(`IQ3_S`)은 다른 프로그램이 11GB를 사용 중이어도 같은 속도를 유지하고, 21GB를 쓸 때도 **75~80 tok/s**를 냅니다.
- ‘—’는 미측정입니다. Muse-Glimmer와 NemoChonk의 드래프트 수치는 기본 TG 열과 다른 greedy 입력으로 쟀으며, DeepSeek은 캐시가 채워진 상태의 `--placement async` 결과입니다.

### 긴 문맥 (100K~256K)

| 모델 | GPU | 문맥 설정 | 입력 | PP (tok/s) | TG (tok/s) |
|---|---|---:|---:|---:|---:|
| **Gemma 4 26B A4B** | 단일 | 262,144 | 4K | 6,207 | **174** |
| **Gemma 4 26B A4B** | 단일 | 262,144 | 32K | 4,743 | **165.5** |
| **Gemma 4 26B A4B** | 단일 | 262,144 | 256K | 1,597 | **106** |
| **Muse-Glimmer-1.5-30B** | 단일 | 100,200 | 100K | 888 | **31.8** |
| **Muse-Glimmer-1.5-30B** | 듀얼 | 262,144 | 256K | 780 | **29.9** |
| **NemoChonk-Nano-95B** | 듀얼 | 262,144 | 256K | 1,024 | **50.7** |
| **DeepSeek-V4.1-Flash** | 듀얼 | 131,072 | 128K | 545 | **18.4** |

드래프트 없이 대부분 1회 측정(Gemma 4K·32K는 2회 평균)이며, `--placement frozen`을 쓴 DeepSeek 외에는 기본 설정입니다.

- **Elastic KV (Gemma 4 26B)**: 비어 있는 KV 메모리를 모델 가중치에 빌려주고 대화가 길어질 때만 돌려받아, `--ctx 262144`에서도 4K 속도를 139가 아닌 **174 tok/s**로 유지합니다.
- **4비트 압축 KV (DeepSeek-V4.1-Flash)**: 131,072토큰 분량의 KV 캐시와 인덱스 키를 **115MiB**에 저장합니다.
- **Q8_0 KV 기본 적용**: Muse-Glimmer와 NemoChonk에 기본으로 켜져 있습니다.

## 지원 모델

| 모델 | 구조 | 단일 16GB | 듀얼 16+16GB | 이미지 (`--mmproj`) | 샘플링 채팅 드래프트 | Greedy 드래프트 |
|---|---|---|---|---|---|---|
| **Gemma 4 26B A4B** | `gemma4` MoE | 가능 | GPU 1장 사용 | **지원** | MTP / 조회(Lookup) | MTP / 조회(Lookup) |
| **Gemma 4 31B** | `gemma4` dense | 불가(20GB 이상 필요) | 가능 | **지원** | MTP / 조회(Lookup) | MTP / 조회(Lookup) |
| **Qwen4-35B-A3B** | `qwen4exp` | [가능](PORTS.md#qfn-and-qwen4-35b-a3b) (램 64GB 권장, 32GB는 더 느림) | — | **지원** | 내장 MTP | 내장 MTP |
| **Qwen3.8-Flash-Next (QFN)** | `qwen4exp` | [가능](PORTS.md#qfn-and-qwen4-35b-a3b) (램 64GB 여유 권장, 32GB부터 느림) | — ([설계](docs/second-gpu-experts.md)) | **지원** | DFlash-2 | DFlash-2 |
| **Muse-Glimmer-1.5-30B** | `muse` dense | 가능 | 가능 | 미지원 | DFlash-2 | DFlash-2 / 조회(Lookup) |
| **NemoChonk-Nano-95B** | `nemochonk` MoE | 가능 | 가능 | 미지원 | MTP-1 | MTP-1 |
| **DeepSeek-V4.1-Flash** | `deepseek41` MoE | 가능 (RAM + SSD) | 가능 | 미지원 | — | 조회(Lookup) |
| **Generic Dense** | `llama`, `qwen2`, `qwen3`, `mistral` | 가능 (`Q4_0`~`Q8_0`) | 가능 | 미지원 | — | — |

- 투기적 디코딩은 기본적으로 꺼져 있으며, GGUF 자체에 MTP 층이 들어 있는 **Qwen4-35B-A3B**만 예외로 켜져 있습니다. MTP·DFlash-2는 `--draft FILE`, 프롬프트 조회는 `--draft-lookup`으로 켭니다(둘 중 하나 선택).
- Greedy 전용 방식은 `temperature=0`, `repeat_penalty=1`에서만 동작하며 일반 채팅에서는 원본 모델로 자동 폴백합니다. API 응답의 `timings.draft_steps`와 `timings.accepted_draft_tokens`로 실제 동작을 확인할 수 있습니다.
- **QFN DFlash-2**는 GGUF 형식 드래프터(`dflash` 아키텍처, llama.cpp의 `convert_hf_to_gguf.py` 생성 형식)를 사용합니다.
- **Generic Dense**는 CPU 단위 검사와 GPU 커널 벤치마크를 통과했으며, 다양한 커뮤니티 GGUF 호환성 검증이 진행 중입니다.

## 웹 UI와 OpenAI API

`mofu serve`는 두 기능을 같은 포트(`http://127.0.0.1:8080`)에서 제공합니다.

- **채팅:** 답변을 스트리밍하며(`--mmproj` 로드 시 이미지 첨부 가능) 답변마다 생성 속도, TTFT, 재사용 KV 토큰, 수락된 드래프트 토큰을 표시합니다. 기본 설정은 greedy이며 **Balanced** 프리셋으로 `temperature 0.7`로 전환합니다.
- **대시보드:** GPU별 실시간 VRAM, Windows 메모리 예산, 최근 요청 이력을 보여 줍니다.
- **API:** `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/api/status`를 제공하며 SSE 스트리밍을 지원합니다.

```powershell
# PowerShell 7.3 이상
curl.exe -s http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"mofu","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

OpenAI Python SDK에서는 `base_url="http://127.0.0.1:8080/v1"`을 지정합니다. 서버에 `--api-key`를 설정했다면 같은 키를, 설정하지 않았다면 `api_key="local"` 같은 임의의 값을 넣으면 됩니다.

<details>
<summary>요청 호환 범위와 브라우저 접근</summary>

**요청:** `content`는 문자열, `null`, `text` 배열을 지원하며 `--mmproj` 사용 시 `image_url`도 넣을 수 있습니다. 이미지는 `data:image/...;base64,` 형식(JPEG, PNG, BMP, GIF)이어야 하며 외부 링크를 서버가 내려받지 않습니다. `developer` 역할은 `system`으로 처리되고, `max_completion_tokens`가 `max_tokens`보다 우선합니다. 도구 호출, 1이 아닌 `n`, JSON 출력 형식은 이유와 함께 `400`을 반환합니다. 응답의 `timings`에는 속도, TTFT, KV 재사용, 드래프트 통계가 포함됩니다.

**브라우저 접근:** `--api-key`가 없으면 자체 웹 UI와 루프백 출처(`localhost`, `127.x`, `[::1]`)의 브라우저 요청만 허용하며, 다른 사이트 요청이나 `localhost`/IP가 아닌 `Host`는 `403`으로 거부합니다. 다른 페이지를 허용하려면 `--allow-origin http://mypc.lan:8080`(`*`는 전체 허용)을 지정하세요. `--api-key`를 켜면 키를 보내는 모든 출처를 허용합니다. `curl`이나 SDK처럼 `Origin` 헤더가 없는 클라이언트에는 `Host` 검사만 적용됩니다.

</details>

## 추가 명령

```powershell
# 질문 하나에 답하기
.\mofu.exe $model -p "RDNA 4를 두 문장으로 설명해 줘." -n 128

# 콘솔 채팅 (/reset, /exit)
.\mofu.exe $model --chat --temp 0.7 --top-p 0.95 --min-p 0.05

# 이미지 입력 (Gemma 4, Qwen4-35B-A3B, Qwen3.8-Flash-Next): 해당 모델의 mmproj 파일 지정
.\mofu.exe serve $model --mmproj D:\models\mmproj-Qwen4-35B-A3B-BF16.gguf

# 드래프트 모델과 256K 문맥으로 서버 실행
.\mofu.exe serve $model --draft D:\models\mtp-gemma-4-26B-A4B-it.gguf --ctx 262144
```

이미 호환 ROCm 런타임(`amdhip64_7.dll`)이 `PATH`에 있고 [Visual C++ 재배포 패키지](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)가 설치되어 있다면 더 가벼운 **`mofu-0.2.0-win64-rdna4-bin.zip`** (약 13MB)을 받아도 됩니다. 전체 CLI 옵션과 하드웨어 세부 설명은 [영문 README](README.md#reference)를 참고하세요.

## 현재 한계

- **하드웨어:** Windows 11과 RDNA 4(`gfx1200`, `gfx1201`)만 지원합니다. Linux는 미지원이며, 32~64GB RAM 환경은 더 큰 호스트에서 `--host-limit`로 시뮬레이션해 검증했습니다(Qwen 모델 실행 전 큰 프로그램은 닫아 두는 것을 권합니다).
- **메모리:** Gemma 4 31B는 16GB GPU 한 장에 들어가지 않습니다. 연산용 GPU에 모니터가 연결돼 있으면 가용 VRAM이 줄어듭니다.
- **투기적 디코딩:** MTP, DFlash-2, Gemma 4 `--draft-lookup`은 샘플링과 함께 작동합니다. 다른 모델의 프롬프트 조회는 `temperature 0`, `repeat_penalty 1`에서만 동작합니다.
- **이미지:** Gemma 4 26B·31B, Qwen4-35B-A3B, Qwen3.8-Flash-Next만 지원하며 `mofu serve`(웹 UI, API)에서 사용할 수 있습니다.
- **API 및 동시 요청:** 도구 호출과 JSON 출력 형식은 미지원입니다. 요청들이 KV 캐시 하나를 공유해 한 번에 하나씩 처리되며, 아주 긴 문서를 처음 읽을 때는 몇 분 걸릴 수 있습니다.

## 소스 빌드

CPU 전용 빌드와 Windows HIP 빌드·패키징 방법은 [영문 README](README.md#building-from-source)를 참고하세요.

## 감사의 말과 라이선스

`mofumofu`는 ggml과 llama.cpp 커뮤니티, AMD ROCm을 비롯한 여러 프로젝트의 성과를 바탕으로 만들었습니다. 전체 출처는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)와 [PORTS.md](PORTS.md)에 있습니다.

[MIT 라이선스](LICENSE)로 배포합니다. 외부 구성 요소에는 각각의 라이선스가 적용됩니다.
