<div align="center">

<img src="assets/hero.webp" width="760" alt="햇살 드는 창가에서 쿠션을 끌어안은 mofumofu 마스코트" />

# mofumofu

**Windows와 Linux(실험적)에서 AMD Radeon RDNA 4 GPU로 GGUF·FITQ 모델을 실행하는 네이티브 추론 엔진. 웹 UI와 OpenAI 호환 API를 내장했습니다.**

[![릴리스 v0.4.1](https://img.shields.io/badge/release-v0.4.1-f0604d)](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.4.1)
![Windows 지원, Linux는 실험적 지원](https://img.shields.io/badge/platform-Windows_%7C_Linux_(experimental)-0078d4)
![AMD RDNA 4 gfx1200 / gfx1201](https://img.shields.io/badge/AMD_RDNA_4-gfx1200%2F1201-c8102e)
![ROCm / HIP 기반](https://img.shields.io/badge/ROCm-HIP-2d7d46)
[![MIT 라이선스](https://img.shields.io/badge/license-MIT-6e7b8f)](LICENSE)

[English](README.md) | **한국어**

**[Windows용 다운로드](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.4.1)** · **[Linux에서 빌드(실험적)](#linux-실험적)** · [빠른 시작](#빠른-시작) · [성능](#성능) · [지원 모델](#지원-모델) · [현재 한계](#현재-한계)

</div>

<p align="center">
  <img src="assets/webui-preview.png" alt="Gemma 4 26B와 두 차례 대화한 mofumofu 웹 UI. VRAM 사용량, 생성 속도, 첫 토큰까지 걸린 시간, 수락된 드래프트 토큰 수가 표시됨." />
</p>

<p align="center"><sub>RX 9070 XT 한 장에서 Gemma 4 26B A4B + MTP 드래프트(temperature 0.7)를 실행 중인 내장 웹 UI. 아주 짧은 답변은 속도 편차가 크므로 평균 수치는 <a href="#성능">성능</a>을 참고하세요.</sub></p>

## 주요 특징

- **16GB GPU 한 장으로도 빠릅니다.** RX 9070 XT 한 장에서 MTP를 켠 Gemma 4 26B A4B가 **306 tok/s**를 냅니다. 같은 입력에서 가장 빠른 `llama.cpp` 설정은 222 tok/s입니다.
- **v0.4.1 신규 개선 — 거의 모든 GGUF 양자화 지원.** Gemma 4, Muse-Glimmer, Qwen4, Qwen3.5, NemoChonk와 일반 모델이 `IQ1_S`부터 `Q8_0`까지 양자화 형식 21종을 읽고, 한 파일에 섞여 있어도 됩니다([쓸 수 있는 파일](#지원-모델)). `--autotune`(기본값은 꺼짐)을 켜면 로드할 때 내 GPU에서 커널 속도를 재고 더 빠른 쪽을 씁니다.
- **v0.4.0 신규 개선 — RDNA 4 2×-rate INT8/FP8 WMMA 프리필, MoE 상주율 개선, 대화형 컨텍스트 선택.**
  - **`Qwen4-35B-A3B` + MTP**: RX 9070 XT 한 장에서 SpeedBench **226.1 TG / 6,072 PP** (`llama.cpp` 대비 **TG 3.25× · PP 4.23×**) — 고속 linear/sum 프리필, INT8/FP8 2×-rate WMMA 하이브리드, 다중 요청 전문가 슬롯 상주율 개선이 반영되었습니다.
  - **Dense·하이브리드 백엔드 2×-rate INT8/FP8 WMMA 프리필**: **Gemma 4 31B** 듀얼 **88.0 TG / 1,872 PP** (`llama.cpp` 대비 **TG 3.81× · PP 3.33×**), **Muse-Glimmer-1.5-30B** GGUF 듀얼 + DFlash-2 **140.1 TG / 2,619 PP** (**TG 2.66× · PP 2.87×**), **Qwen3.5**(아래 메인 표 제외)는 SpeedBench 단일 RX 9070 XT 기준 **35B-A3B 137.0 TG / 6,343 PP**, **9B 99.4 TG / 6,462 PP**(v0.3.2 대비 PP **+76%**)를 기록했습니다.
  - **`Muse-Glimmer-1.5-30B-FITQ-Lightning` (`t4`, 12.65 GiB) + FITQ `5l-kor` / `3l-kor` DFlash-2**: **단일 16GB GPU에서 30B Dense 모델 + DFlash-2 투기적 디코딩**으로 SpeedBench 평균 **142.6 TG / 1,986 PP**를 달성해 GPU 한 장으로 듀얼 GPU GGUF DFlash-2(**140.1 TG**)와 동급 속도를 냅니다.
  - **`Inkling-2-Mini`** (`inkling2_loop` NVFP4/Q8_0): RDNA 4 전용 루프 트랜스포머 백엔드로 SpeedBench **113.7 TG / 3,813 PP** — `llama.cpp b13578` (`64.4 TG / 335 PP`) 대비 **TG 1.77× · PP 11.4×**.
  - **Gemma 4 D512 롱 컨텍스트 어텐션 2.3배 가속**: 추가 VRAM 0으로 Gemma 4 26B 단일 GPU 프리필이 **42K +20%(5,134 tok/s)**, **177K +54%(3,239 tok/s)**, **256K +63%(2,575 tok/s)** 빨라졌습니다(비트 동일).
- **64GB PC에 맞춘 자체 MoE 엔진.** 내장 `qwen4exp` 엔진이 16GB GPU 한 장에서 드래프트를 켠 **Qwen4-35B-A3B**를 **226 tok/s**, **Qwen3.8-Flash-Next(QFN)** 를 **107 tok/s** (`llama.cpp` 대비 **TG 5.02× · PP 7.52×**)로 돌립니다.
- **일반 채팅에서도 투기적 디코딩이 동작합니다.** Gemma 4·Qwen4·NemoChonk의 MTP와 Muse-Glimmer(GGUF·FITQ)·QFN의 DFlash-2 모두 `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty` 설정에서 작동하며, 정확한 기각 샘플링으로 원본 모델의 출력 분포를 유지합니다.
- **도구 호출, JSON 출력, 이미지 입력.** OpenAI API가 `tool_calls`와 문법 제약 `response_format`(`json_object` / `json_schema`)을 스트리밍 포함 지원하며 Open WebUI 같은 클라이언트와 함께 쓸 수 있습니다. `--mmproj`를 지정하면 **Gemma 4 26B·31B**, **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next**, **Muse-Glimmer**, **NemoChonk**가 이미지도 읽습니다.
- **최대 512K~1M 초장문 고속 처리.** 문맥 상한이 각 모델 GGUF 최대치(최대 1M)까지 열렸습니다. 단일 RX 9070 XT에서 **Qwen4-35B-A3B**가 **500K 입력에서도 4,325 tok/s PP · 138~142 tok/s TG**를 유지하며, **Gemma 4 26B** Elastic KV는 `--ctx 262144`에서도 4K 기준 **174 tok/s**를 유지합니다. RX 9070 XT + RX 9060 XT 혼합 듀얼 GPU도 지원합니다.
- **다른 프로그램과 GPU를 나눠 써도 빠릅니다.** 모니터나 다른 프로그램이 쓰는 VRAM은 비워 두고, MoE 모델의 나머지는 램에 둡니다. RX 9070 XT의 VRAM 5GB가 이미 차 있어도 MTP를 켠 Gemma 4 26B A4B가 **262 tok/s**를 냅니다(v0.3.3은 71).
- **Windows와 Linux 모두 설치가 간단합니다.** Windows용은 약 80MB ZIP 하나에 엔진, 웹 UI, API 서버, ROCm 10.4 런타임, Visual C++ 런타임이 모두 들어 있어 별도 툴킷을 설치할 필요가 없습니다. Linux(실험적 지원)에서는 설치된 ROCm으로 같은 엔진을 스크립트 하나로 빌드합니다.

## 빠른 시작

### Windows

1. [v0.4.1 릴리스](https://github.com/qweqweewqe7-create/mofumofu/releases/tag/v0.4.1)에서 **`mofu-0.4.1-win64-rdna4-standalone.zip`** (약 80MB)을 받아 압축을 풉니다. 최신 AMD 그래픽 드라이버만 있으면 바로 실행됩니다. *(코드 서명이 없어 첫 실행 시 Windows SmartScreen 경고가 한 번 뜰 수 있습니다.)*
2. GGUF 모델을 준비합니다(ZIP에는 모델이 들어 있지 않습니다). 16GB GPU 한 장이라면 [`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/main/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf)로 시작하는 것을 권합니다.
3. 압축을 푼 폴더에서 PowerShell을 엽니다.

```powershell
.\mofu.exe doctor                                                  # GPU, 메모리, CPU 확인
$model = 'D:\models\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf'        # 내 모델 경로
.\mofu.exe serve $model                                            # 웹 UI와 API 시작
```

   먼저 [컨텍스트 길이](#컨텍스트-길이)를 묻습니다. Enter를 누르거나 20초 기다리면 기본값으로 시작합니다.

4. 브라우저에서 **http://127.0.0.1:8080** 을 엽니다.

### Linux (실험적)

Linux 지원은 아직 실험적입니다. Radeon GPU에서 실행해 본 적은 있지만, 이후 버전은 Linux에서 컴파일과 CPU 테스트까지만 확인했습니다. 써 보신 결과를 [이슈](https://github.com/qweqweewqe7-create/mofumofu/issues)로 알려 주시면 큰 도움이 됩니다.

Linux용 압축 파일도 조만간 제공할 예정입니다. 그전까지는 처음에 한 번 빌드해야 합니다. RDNA 4를 지원하는 ROCm과 CMake, Ninja, Python 3이 필요합니다([자세히](#linux-빌드-rocm--rdna-4)).

```bash
git clone https://github.com/qweqweewqe7-create/mofumofu.git
cd mofumofu
./build-linux.sh                                                   # ROCm을 찾아 bin/에 빌드
./bin/mofu doctor                                                  # GPU, 메모리, CPU 확인
./bin/mofu serve ~/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf   # 웹 UI와 API 시작
```

브라우저에서 **http://127.0.0.1:8080** 을 엽니다. 옵션은 두 운영체제가 같으니, 이 문서의 `.\mofu.exe`를 `./bin/mofu`로 바꿔 쓰면 됩니다.

### 드래프트로 더 빠르게

일반 채팅에서 투기적 디코딩을 쓰려면 [MTP 드래프트](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/main/mtp-gemma-4-26B-A4B-it.gguf)(252MB, `Q4_0`)를 내려받고 `--draft`를 붙여 실행합니다.

```powershell
.\mofu.exe serve $model --draft 'D:\models\mtp-gemma-4-26B-A4B-it.gguf'
```

## 성능

단위는 `tok/s`이며 **TG**는 생성, **PP**는 입력 처리 속도입니다. 모든 수치는 [SpeedBench](https://github.com/gpdev-Pilcothink/SpeedBench)로 쟀습니다. 두 엔진을 같은 OpenAI API로, 같은 입력을 넣어 측정합니다.

![생성 속도 막대그래프. 아래 표와 같은 수치입니다.](assets/speed-040-ko.png)

![입력 처리(프리필) 속도 막대그래프. 아래 표와 같은 수치입니다.](assets/prefill-040-ko.png)

### RX 9070 XT 16GB 한 장

| 모델 | 드래프트 | mofumofu TG | llama.cpp TG | 배율 | mofumofu PP | llama.cpp PP |
|---|---|---:|---:|---:|---:|---:|
| **Gemma 4 26B A4B** (`QAT Q4_K_XL`) | MTP | **305.6** | 222.4 | **1.37×** | **6,202** | 4,197 |
| **Qwen4-35B-A3B** (`Q4_K_XL`) | MTP | **226.1** | 69.6 | **3.25×** | **6,072** | 1,437 |
| **Muse-Glimmer-1.5-30B** (`FITQ t4`) | `5l-kor` | **142.6** | — | — | **1,986** | — |
| **Inkling-2-Mini** (`NVFP4 / UD-Q4_K_XL`) | — | **113.7** | 64.4 | **1.77×** | **3,813** | 335 |
| **Qwen3.8-Flash-Next** (`IQ3_S`) | DFlash-2 | **107.4** | 21.4 | **5.02×** | **2,408** | 320 |
| **NemoChonk-Nano-95B** (`MXFP4`) | MTP | **86.2** | 25.9 | **3.33×** | **1,183** | 1,130 |
| **DeepSeek-V4.1-Flash** (`IQ2_XXS`) | — | **23.8** | 9.3 | **2.56×** | **431** | 213 |

### RX 9070 XT 16GB + RX 9060 XT 16GB

| 모델 | 드래프트 | mofumofu TG | llama.cpp TG | 배율 | mofumofu PP | llama.cpp PP |
|---|---|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B** (`Q4_K_XL`) | DFlash-2 | **140.1** | 52.6 | **2.66×** | **2,619** | 911 |
| **Gemma 4 31B** (`QAT Q4_K_XL`) | MTP | **88.0** | 23.1 | **3.81×** | **1,872** | 563 |

- MoE 모델은 GPU 한 장을 기준으로 만들었고 Dense 모델은 두 장에서 이득이 크므로, 듀얼 GPU 표에는 Dense 모델만 실었습니다(Qwen3.8-Flash-Next는 `--secondary ID`로 두 번째 GPU도 계속 지원합니다). 단일 16GB 카드에서 **Muse-Glimmer-1.5-30B FITQ `t4` + `5l-kor`** (**142.6 tok/s**)가 듀얼 GPU GGUF DFlash-2 (**140.1 tok/s**, `llama.cpp` 대비 **2.66×**)와 동급 속도를 냅니다. 단일 GPU에서 드래프트 없이 돌리면 Muse-Glimmer는 **38.0 TG / 2,379 PP**(GGUF, `llama.cpp` 37.1 / 1,331)와 **37.9 TG / 2,052 PP**(FITQ `t4`)입니다.
- **Qwen3.5** (위 표·그래프에서는 제외, 같은 SpeedBench 조건의 RX 9070 XT 단일 측정): **Qwen3.5-35B-A3B** (`UD-Q4_K_XL`) **137.0 TG / 6,343 PP**, **Qwen3.5-9B** (`UD-Q4_K_XL`) **99.4 TG / 6,462 PP**.
- llama.cpp 열의 ‘—’는 미지원 형식/드래프트(FITQ)입니다.

<details>
<summary>측정 조건</summary>

- Windows 11, 16코어 CPU, RAM 192GB. RX 9070 XT에는 모니터를 연결하지 않았고 화면은 RX 9060 XT가 담당합니다.
- 실제 데이터 8종(글, 코드, JSON, 무작위, 문학, 패턴, 수학, 추론)의 평균입니다. 입력 2,048토큰, 출력 최대 256토큰, 워밍업 후 작업마다 3회, 시드 20261224, temperature 0, 문맥 32K, 생각 모드 끔(NemoChonk는 항상 조금 생각합니다).
- 두 엔진 모두 같은 GGUF 파일을 쓰고, 토큰 수까지 같은 입력을 받았습니다. Muse-Glimmer는 llama.cpp에 mofumofu와 같은 입력을 만드는 템플릿을 지정했습니다.
- 엔진마다 드래프트를 켠 쪽과 끈 쪽 중 빠른 결과만 실었습니다. llama.cpp는 공식 b13578의 Vulkan·ROCm 중 빠른 쪽이며 KV 형식, 배치 크기, 메모리 매핑, 전문가 배치를 바꿔 가며 찾은 가장 빠른 설정입니다.
- 이 llama.cpp 버전은 Qwen3.8-Flash-Next용 DFlash-2 드래프트를 읽지 못해 드래프트 없이 쟀습니다.

</details>

### 일반 채팅에서의 드래프트

MTP와 DFlash-2는 샘플링을 켠 일반 채팅에서도 동작합니다. `temp 0.7, top-p 0.9`에서 RX 9070 XT 한 장: Gemma 4 26B 181 → **247**, Qwen4-35B-A3B 133 → **158**, Qwen3.8-Flash-Next 70 → **89**, Muse-Glimmer FITQ `t4` + `5l-kor` 36 → **45~66** (산문, 코드 최대 **142**). 두 장: Gemma 4 31B 42.5 → **84**, Muse-Glimmer GGUF 47.5 → **66** tok/s. 짧은 채팅 입력에서 최대 256토큰씩 생성한 결과입니다. 같은 시드라도 드래프트를 켜면 문장이 달라질 수 있지만 원본 모델과 같은 확률 분포를 따릅니다.

### 단일 GPU 추가 벤치마크 (4K~128K, Q8_0 KV, Greedy)

| 모델 | 입력 / 워크로드 | 드래프트 | PP | TG | VRAM |
|---|---|---|---:|---:|---:|
| **Qwen3.5-9B** (`UD-Q4_K_XL`) | 4K / 32K / 128K | — | **4,016** / 3,689 / 2,915 | **92.7** / 86.1 / 69.4 | 6.2~8.2 GiB |
| **Qwen3.5-35B-A3B** (`UD-Q4_K_XL`) | 4K / 32K | — | **7,360** / 6,579 | **130.8** / 117.4 | 14.5 GiB |
| **Inkling-2-Mini** (`UD-Q4_K_XL`) | 4K / 32K (단일) | — | **3,667** / 3,517 | **106.2** / 86.7 | 14.6 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | 4K / 32K | — | **1,855** / 1,708 | **35.8** / 33.3 | 13.1~13.6 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | 한국어 / Python 코드 (128 tok) | **FITQ `5l-kor`** (+718 MiB) | 1,207 / 1,122 | **61.5** / **156.3** | 13.9 GiB |
| **Muse-Glimmer-30B FITQ** (`t4`) | 한국어 / Python 코드 (128 tok) | **FITQ `3l-kor`** (+310 MiB) | 1,204 / 1,120 | **54.4** / **88.8** | 13.5 GiB |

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
| **Generic Dense** | `llama`, `qwen2`, `qwen3`, `mistral` | 가능 | 가능 | 미지원 | — | — |

- 투기적 디코딩은 기본적으로 꺼져 있으며, GGUF 자체에 MTP 층이 들어 있는 **Qwen4-35B-A3B**만 예외로 켜져 있습니다. MTP·DFlash-2는 `--draft FILE`, 프롬프트 조회는 `--draft-lookup`으로 켭니다(둘 중 하나 선택).
- Greedy 전용 방식은 `temperature=0`, `repeat_penalty=1`에서만 동작하며 일반 채팅에서는 원본 모델로 자동 폴백합니다. API 응답의 `timings.draft_steps`와 `timings.accepted_draft_tokens`로 실제 동작을 확인할 수 있습니다.
- **QFN DFlash-2**는 GGUF 형식 드래프터(`dflash` 아키텍처, llama.cpp의 `convert_hf_to_gguf.py` 생성 형식)를 사용합니다.
- **Generic Dense**는 CPU 단위 검사와 GPU 커널 벤치마크를 통과했으며, 다양한 커뮤니티 GGUF 호환성 검증이 진행 중입니다.

**불러올 수 있는 양자화:** 대부분의 엔진이 거의 모든 GGUF 양자화를 읽지만, 지원 모델이라도 안 되는 파일이 일부 있습니다. `mofu FILE.gguf --plan-only`로 먼저 확인하세요. 파일의 헤더만 읽고, 읽을 수 없는 텐서가 있으면 이름을 알려 줍니다.

| 모델 | 쓸 수 있는 파일 |
|---|---|
| Gemma 4 26B A4B | `Q2_K`~`Q6_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_0`, `MXFP4`와 모든 `IQ` 형식. 한 파일에 섞여 있어도 됩니다. `Q4_0`(QAT 파일)이 가장 빠르고, RAM이 모자라 전문가를 고정하지 못할 때 CPU로 계산할 수 있는 형식도 `Q4_0`뿐입니다 |
| Gemma 4 31B | Gemma 4 26B A4B와 같음. `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`가 가장 빠릅니다 |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next | 전문가와 출력층은 Gemma 4 26B A4B와 같은 양자화 형식을 지원하고, 한 층의 `gate`와 `up`은 형식이 같아야 합니다. `token_embd`는 여기에 `BF16`과 `F16`도, n-gram 표는 `Q5_1`도 됩니다. 프롬프트는 전문가가 `Q4_K`~`Q6_K`일 때 가장 빠릅니다 |
| Qwen3.5 | Gemma 4 26B A4B와 같고 `F16`, `BF16`도 됩니다. 프롬프트는 `Q4_0`, `Q8_0`, `Q4_K`~`Q6_K`, `IQ4_XS`가 가장 빠릅니다 |
| Inkling-2-Mini | 전문가가 `NVFP4`와 `Q8_0`인 배포 파일(`UD-Q4_K_XL`) |
| Muse-Glimmer | GGUF는 Gemma 4 26B A4B와 같고, 모든 행렬이 `Q4_K`일 때 가장 빠릅니다. FITQ 코드는 `t2`, `t3`, `t3p5`, `t4`, `t5`, `t6`. GGUF DFlash-2 드래프트도 같은 형식을 읽고 `Q4_K`가 가장 빠릅니다 |
| Generic Dense | Gemma 4 26B A4B와 같음 |
| DeepSeek-V4.1-Flash | 전문가가 `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `Q2_K`인 파일 |
| NemoChonk | 행렬과 `token_embd`, `output`은 `BF16`, `F16`이나 위 Qwen4 줄에 있는 양자화 형식. `Q8_0`보다 작은 행렬은 VRAM에도 그 크기 그대로 올라갑니다. 전문가는 `MXFP4`나 Qwen4 전문가와 같은 형식. `MXFP4`가 아닌 전문가는 GPU 한 장이 모두 계산하고, VRAM에 못 올린 것도 GPU가 RAM에서 읽습니다. MTP 드래프트는 전문가가 `MXFP4`여야 합니다 |

## 웹 UI와 OpenAI API

`mofu serve`는 두 기능을 같은 포트(`http://127.0.0.1:8080`)에서 제공합니다.

- **채팅:** 답변을 스트리밍하며(`--mmproj` 로드 시 이미지 첨부 가능) 답변마다 생성 속도, TTFT, 재사용 KV 토큰, 수락된 드래프트 토큰을 표시합니다. 기본 설정은 **Balanced**(`temperature 0.7`)이며 **Greedy** 프리셋으로 `temperature 0`으로 전환합니다.
- **대시보드:** GPU별 실시간 VRAM, 메모리 예산, 최근 요청 이력을 보여 줍니다.
- **API:** `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/api/status`를 제공하며 SSE 스트리밍, 도구 호출(`tool_calls`), `reasoning_content`를 지원합니다.

```powershell
# PowerShell 7.3 이상
curl.exe -s http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"mofu","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

OpenAI Python SDK에서는 `base_url="http://127.0.0.1:8080/v1"`을 지정합니다. 서버에 `--api-key`를 설정했다면 같은 키를, 설정하지 않았다면 `api_key="local"` 같은 임의의 값을 넣으면 됩니다. 키를 설정하면 `/health`를 포함한 모든 주소에 필요하므로, 라우터의 상태 확인 요청에도 넣어야 합니다.

API의 모델 이름은 기본적으로 파일 이름입니다. `--alias 이름`으로 고정하면 모델을 바꿔 실행해도 클라이언트 설정을 그대로 쓸 수 있습니다. 예: `mofu serve model.gguf --alias my-model`. 요청에 적힌 모델 이름은 검사하지 않습니다.

<details>
<summary>요청 호환 범위와 브라우저 접근</summary>

**요청:** `content`는 문자열, `null`, `text` 배열을 지원하며 `--mmproj` 사용 시 `image_url`도 넣을 수 있습니다. 이미지는 `data:image/...;base64,` 형식이어야 하며 JPEG, PNG, BMP, GIF를 받습니다. Windows에서는 WebP, TIFF, HEIC(코덱 필요)도 됩니다. 외부 링크를 서버가 내려받지는 않습니다. `developer` 역할은 `system`으로 처리되고, `max_completion_tokens`가 `max_tokens`보다 우선합니다. 둘 다 없으면 채팅 답변은 남은 컨텍스트까지 쓸 수 있습니다(`/v1/completions`는 256토큰). `tools`와 `tool_choice`(`auto`, `none`, `required`, 특정 함수)는 모델마다 정해진 호출 형식으로 동작하고, 결과는 `tool` 메시지로 돌려줍니다. 답변의 생각 부분은 `reasoning_content`로 나옵니다. `n`은 1이어야 합니다. 응답의 `timings`에는 속도, TTFT, KV 재사용, 드래프트 통계가 포함됩니다.

**생각 단계:** 모델이 답하기 전에 얼마나 생각할지는 웹 UI 설정의 **Thinking**, 요청의 `reasoning_effort`, 서버 전체 기본값인 `--reasoning 단계`로 정할 수 있습니다. 단계는 각 모델의 채팅 템플릿이 제공하는 그대로입니다.

| 모델 | 단계 (굵은 글씨가 기본값) |
|---|---|
| Gemma 4 26B / 31B | **off**, on |
| Qwen4-35B-A3B | **off**, low, high, xhigh |
| Qwen3.8-Flash-Next | off, low, **medium**, xhigh |
| Qwen3.5 | off, on (기본값은 모델 파일마다 다름) |
| Muse-Glimmer | **off**, low, medium, high, xhigh |
| NemoChonk | low, **high**, max |
| Inkling-2-Mini | none, minimal, low, medium, **high**, xhigh |
| DeepSeek-V4.1-Flash | **off**, low, high, max |

다른 OpenAI 이름(`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`)은 가장 가까운 단계로 바뀝니다. `chat_template_kwargs: {"enable_thinking": false}`도 쓸 수 있습니다. NemoChonk는 생각을 완전히 끌 수 없습니다. Inkling-2-Mini는 강도 0에서도 생각하므로, `none`이면 mofu가 답변 부분을 먼저 열어 줍니다. 도구가 있는 요청에서는 `none`이어도 생각할 수 있습니다. Inkling-2-Mini는 `--reasoning low`가 품질과 속도의 균형이 가장 좋고, `none`(또는 `off`)은 생각 없이 바로 답합니다.

**쉬는 모델 내리기:** 기본적으로 모델은 서버를 끌 때까지 메모리에 남습니다. 쓰지 않는 동안 메모리를 비우려면 `--keep-alive 5m`으로 실행하세요. 마지막 답변 뒤 5분이 지나면 모델을 내리고, 다음 요청이 오면 다시 올린 뒤 답합니다. 이 옵션을 켜면 요청마다 `keep_alive`를 따로 줄 수 있고(`"5m"`, 초 단위 숫자, 답변 직후는 `0`, 계속 유지는 `-1`), 웹 UI에도 **Unload when idle** 항목이 나타납니다. `--keep-alive -1`은 요청이나 웹 UI에서 시간을 정했을 때만 내립니다. 모델을 내릴 때 모델이 있던 `mofu` 프로세스가 끝나므로 VRAM과 RAM이 모두 비워집니다. 다시 올릴 때는 그때 비어 있는 메모리에 맞춰 배치를 새로 정하므로 이전과 다르게 배치될 수 있고, 자리가 없으면 그 요청만 HTTP 503으로 실패하고 서버는 계속 켜져 있습니다. 대화 캐시도 사라져서 다음 프롬프트는 처음부터 다시 읽습니다.

**JSON 출력:** `/v1/chat/completions`의 `response_format`에 `{"type":"json_object"}` 또는 `{"type":"json_schema","json_schema":{"name":"reply","strict":true,"schema":{...}}}`를 지정할 수 있습니다. 웹 UI 설정에서 **Text**와 **JSON object**를 선택할 수 있습니다. JSON Schema v1은 기본 타입과 nullable 타입 배열, 객체 필드와 필수 키, `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`, `const`, 로컬 `$ref`와 `$defs`, `anyOf`, 타입이 겹치지 않거나 필수 구분 필드로 나뉘는 `oneOf`를 지원합니다. 허용된 모든 `strict` 설정에서 스키마를 적용합니다. 잘못되었거나 지원 범위를 벗어난 스키마는 HTTP 400을 반환하며, 오류에 `error.param`과 JSON Pointer를 담습니다.

JSON 출력에서는 `stop`을 비우고 도구를 끕니다. 메시지에 원하는 JSON의 역할과 필드의 의미를 적어 모델에 전달할 수 있습니다. JSON 요청에도 드래프트가 그대로 쓰이며, 속도는 일반 텍스트와 비슷합니다. 추론 텍스트는 별도 채널로 전달되며, `finish_reason: "stop"`은 완성된 JSON 값을 보장합니다. `"length"`는 생성 도중 토큰 한도에 도달했을 수도 있습니다. 스키마는 256 KiB, 중첩은 64단계, 컨테이너마다 멤버와 항목은 4,096개, 키는 16 KiB, 숫자 표기는 1,024바이트, JSON 본문은 1 MiB까지 허용됩니다.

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

이미 호환 ROCm 런타임(`amdhip64_7.dll`)이 `PATH`에 있고 [Visual C++ 재배포 패키지](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)가 설치되어 있다면 더 가벼운 **`mofu-0.4.1-win64-rdna4-bin.zip`** (약 32MB)을 받아도 됩니다. 전체 CLI 옵션과 하드웨어 세부 설명은 [영문 README](README.md#reference)를 참고하세요.

### 컨텍스트 길이

컨텍스트는 모델이 한 번에 기억하는 대화의 길이입니다. 코딩 에이전트는 이 길이를 금방 채우고 대화를 압축하므로 길게 잡는 편이 좋습니다. `mofu serve`와 `--chat`은 콘솔에서 시작하면 내 GPU에 들어가는 길이와 각각 필요한 VRAM을 보여 주고 고르게 합니다.

- 목록의 번호나 `100K` 같은 길이를 입력합니다. Enter를 누르거나 20초 동안 고르지 않으면 기본값으로 시작합니다.
- 실행 중에도 웹 UI 설정의 **Context length**나 `POST /api/context`(`{"context": 131072}`)로 바꿀 수 있습니다. 모델을 다시 올리므로 몇 초에서 1분쯤 걸리고, 채팅은 그대로 남습니다. 새 길이로 올리지 못하면 이전 길이로 되돌아갑니다.
- `--ctx 128K`처럼 지정하면 묻지 않습니다. 콘솔이 없을 때(스크립트, 서비스, 출력 리디렉션)도 묻지 않고 기본값을 씁니다.
- 기본값은 최대 128K입니다. 컨텍스트가 길수록 MoE 모델의 전문가가 쓸 VRAM이 줄어듭니다. VRAM에 있던 가중치가 12% 넘게 밀려나면 기본값을 더 짧게 잡습니다. 비어 있는 16GB 카드에서 Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Mini는 64K이고 다른 모델은 128K입니다.
- `/v1/models`가 이 길이를 `context_length`와 `max_model_len`으로 알려 줍니다. 클라이언트가 이 값을 읽지 않으면 클라이언트 설정에도 같은 값을 넣으세요. 그러지 않으면 너무 일찍 압축할 수 있습니다.

### 커널 자동 튜닝

`--autotune fast`(약 3초) 또는 `--autotune full`(30초)을 주면 로드할 때 실제 가중치로 후보 커널을 재고, 기본값보다 중앙값이 3% 넘게 빠르고 편차를 넘으며 p95가 5% 이내로만 나빠질 때에만 바꿉니다. 기본값은 `off`입니다. 모든 선택은 HIP 그래프를 캡처하기 전에 끝나며, 형태마다 한 줄이 stderr에 남고, 보정 프로필 옆 `autotune-v1-<key>.txt`에 저장되어 다음 로드에서는 다시 재지 않습니다. 다만 후보가 하나뿐인 형태(stderr 줄에 빠진 후보와 이유가 함께 나옵니다), `--reproducible`로 비트 동일 커널 하나만 남는 형태, 전문가 이동기가 도는 NemoChonk MXFP4는 재지도 저장하지도 않습니다.

- **Qwen3.5:** 프리필 곱셈마다 FP8 또는 FP16 WMMA (`MOFU_QWEN35_FP8` 우선)
- **Muse-Glimmer:** Q4_K 프리필 FP8 또는 FP16 WMMA, 다른 형식이 섞인 파일(`UD-Q3_K_XL`의 IQ3_S·IQ3_XXS·Q5_K·Q6_K·Q4_K)은 형식마다 FP16 또는 FP8 E4M3 블록 타일 (`MOFU_MUSE_FP8` 우선, `=1`이면 `--autotune off`에서도 FP8 타일)
- **Gemma 4:** 31B 프리필 int8·FP16·Q8_1 WMMA(FP16이면 전용 커널이 없는 Q3_K·IQ3_*·Q5_K·IQ4_XS 등은 형식마다 FP16 또는 FP8 블록 타일), 26B A4B 밀집 프리필의 전용 Q8_1 커널 또는 공통 블록 타일
- **Qwen4-35B-A3B·Qwen3.8-Flash-Next:** 프리필 밀집 곱셈 int8 또는 FP16 WMMA, 믹서 FP8 또는 FP16 WMMA, 전문가 FP8 또는 FP16 타일 (`MOFU_QWEN4_FP8`, `MOFU_QWEN4_INT8`, `MOFU_QWEN4_FP8_EXPERTS` 우선)
- **NemoChonk:** 프롬프트의 전문가 전송. 고정 라우팅 재생으로 전송과 연산이 겹친 전체 지연을 재서 스테이징 묶음 크기를 고릅니다(IQ2_XXS 등 블록 형식, `--placement frozen`의 MXFP4). 전문가 이동기가 도는 MXFP4는 기준 자체가 흔들리므로 기본값을 유지합니다. 차가운 MXFP4 전문가의 CPU 분담은 짧은 재생으로는 실제 프롬프트의 비용을 잴 수 없어 `MOFU_NEMO_MOE_TRANSFER=gpu_stream_all|cpu_split_wide`로 지정할 때만 쓰며, 블록 형식은 GPU 전용이라 CPU 분배를 탐색하지 않습니다. `MOFU_NEMO_MOE_TRANSFER=stage_full|stage_half|stage_quarter`는 측정보다 우선합니다.

`--reproducible`은 `--autotune off`에서도 FP16 커널이 있는 프리필 곱셈을 FP8·int8 대신 FP16으로 돌립니다(Qwen3.5, Muse-Glimmer Q4_K와 블록 타일, Gemma 4 31B와 블록 타일, Qwen4·Qwen3.8-Flash-Next는 전문가가 어디 있든 모든 층). NemoChonk는 기본 MXFP4 전송 순서를 유지합니다. 이와 함께 FP8·int8·Q8_32 경로를 명시적으로 고르는 스위치(`MOFU_QWEN4_FP8=1`, `MOFU_NEMO_MOE_TRANSFER=cpu_split_wide` 등)를 주면 로드 전에 오류로 거절합니다.

## 현재 한계

- **하드웨어:** RDNA 4(`gfx1200`, `gfx1201`)만 지원합니다. Windows 11에서 동작하고, x86-64 Linux는 실험적으로 지원합니다. 배포 파일은 아직 Windows용만 있습니다. Linux용은 조만간 제공할 예정이며, 그전까지는 [소스에서 빌드](#linux-빌드-rocm--rdna-4)합니다. WSL2는 아직 지원하지 않습니다. 공개한 벤치마크는 Windows에서 측정했습니다. 32~64GB RAM 환경은 더 큰 호스트에서 `--host-limit`로 시뮬레이션해 검증했습니다(Qwen 모델 실행 전 큰 프로그램은 닫아 두는 것을 권합니다).
- **메모리:** Gemma 4 31B는 16GB GPU 한 장에 들어가지 않습니다. 연산용 GPU에 모니터가 연결돼 있으면 가용 VRAM이 줄어듭니다.
- **투기적 디코딩:** MTP, DFlash-2, Gemma 4 `--draft-lookup`은 샘플링과 함께 작동합니다. 다른 모델의 프롬프트 조회는 `temperature 0`, `repeat_penalty 1`에서만 동작합니다.
- **이미지:** DeepSeek과 Generic Dense는 미지원입니다. `mofu serve`(웹 UI, API)에서만 쓸 수 있고, 음성과 영상은 받지 않습니다.
- **API 및 동시 요청:** 요청들이 KV 캐시 하나를 공유해 한 번에 하나씩 처리됩니다. 아주 긴 문서를 처음 읽을 때는 몇 분 걸릴 수 있습니다.

## 소스 빌드

CPU 전용 빌드와 Windows HIP 빌드·패키징 방법은 [영문 README](README.md#building-from-source)를 참고하세요.

### Linux 빌드 (ROCm / RDNA 4)

Linux용 압축 파일은 조만간 제공할 예정입니다. 그전까지는 소스에서 빌드합니다. 이 문서의 성능 수치는 Windows에서 측정한 값입니다.

**요구 사항**

- `amdgpu` 커널 드라이버를 쓰는 x86-64 Linux(Ubuntu 24.04에서 개발). 실행 사용자가 `/dev/kfd`, `/dev/dri`에 접근할 수 있어야 합니다(보통 `render`, `video` 그룹).
- RDNA 4 GPU: `gfx1200`(RX 9060 시리즈) 또는 `gfx1201`(RX 9070 시리즈).
- RDNA 4를 지원하는 ROCm. ROCm `clang++`와 `lib/cmake/hip/hip-config.cmake`가 있어야 하며, `/opt/rocm` 시스템 설치나 venv에 설치한 TheRock `rocm-sdk` 파이썬 휠(`rocm-sdk path --root`) 모두 됩니다.
- CMake 3.22 이상, Ninja(`sudo apt install cmake ninja-build`), Python 3.

**스크립트로 빌드**

```bash
./build-linux.sh                    # HIP 빌드: build-hip/ -> bin/mofu, bin/mofu-calibrate, bin/mofu-inspect
./build-linux.sh --rocm /opt/rocm   # ROCm 경로 직접 지정
./build-linux.sh --test             # 빌드 후 ctest 실행 (HIP 빌드면 GPU 테스트 포함)
./build-linux.sh --cpu --test       # CPU 전용 빌드: build-cpu/ -> build-cpu/bin (ROCm 불필요)
./build-linux.sh --clean            # 선택한 빌드 폴더를 지우고 새로 빌드
```

`--rocm`이 없으면 `$ROCM_PATH`, 활성화된 venv의 `rocm-sdk path --root`, `/opt/rocm` 순서로 찾아서 `clang++`와 `hip-config.cmake`가 모두 있는 첫 경로를 씁니다. CPU 빌드는 `build-cpu/bin`에 출력하므로 `bin/`의 HIP 실행 파일을 덮어쓰지 않습니다. 다른 컴파일러로 구성한 빌드 폴더는 `--clean`으로 다시 만들어야 합니다.

**CMake 직접 실행**

```bash
ROCM=/opt/rocm                      # 또는 ROCM="$(rocm-sdk path --root)"
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DRDNA4_HIP=ON \
  -DCMAKE_CXX_COMPILER="$ROCM/lib/llvm/bin/clang++" \
  -DCMAKE_PREFIX_PATH="$ROCM" \
  -DRDNA4_ROCM_ROOT="$ROCM" \
  -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$PWD/bin"
cmake --build build-hip --parallel
ctest --test-dir build-hip --output-on-failure
```

오래된 ROCm 패키지는 `clang++`가 `$ROCM/llvm/bin`에 있습니다. CPU 전용 빌드는 GCC나 Clang으로 [영문 README의 CPU 빌드](README.md#cpu-only-build-msvc--clang-no-rocm-required)와 같은 명령을 쓰면 됩니다.

**Linux에서 실행**

```bash
./bin/mofu doctor                                   # RDNA 4 GPU, VRAM, 모니터 연결, CPU ISA, RAM 확인
./bin/mofu-calibrate --all-devices                  # 선택: 전체 보정 (첫 실행 때는 --quick이 자동 실행)
./bin/mofu serve ~/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
HIP_VISIBLE_DEVICES=0 ./bin/mofu serve "$model"     # HIP 장치 0번만 mofu에 보이게 하기
```

- **런타임 라이브러리:** `RDNA4_ROCM_ROOT`를 지정해 빌드하면 빌드 결과물에 `$ROCM/lib` RPATH가 들어갑니다. 실행 파일이나 ROCm 경로를 옮겼다면 `LD_LIBRARY_PATH="$ROCM/lib"`를 지정하세요.
- **보정 캐시:** `$XDG_CACHE_HOME/mofu/profiles`, 없으면 `~/.cache/mofu/profiles`에 저장됩니다. `mofu`와 `mofu-calibrate`는 같은 폴더에 두세요.
- **GPU 선택:** `HIP_VISIBLE_DEVICES`는 GPU를 숨기고 남은 GPU의 번호를 다시 매기므로, `--primary` / `--secondary`에는 보이는 GPU 기준 번호를 씁니다(`mofu doctor`로 확인). `mofu` 옆에서 다른 HIP 프로그램(벤치마크, PyTorch 등)을 돌릴 때도 각각 `HIP_VISIBLE_DEVICES`로 GPU를 고정해야 `mofu`가 쓰는 GPU에 컨텍스트가 생기지 않습니다.
- **메모리 예산:** Linux에는 WDDM이 없습니다. 남은 VRAM은 HIP 값과 `amdgpu` sysfs 카운터(데스크톱 프레임버퍼 포함)로 계산하고, `mofu doctor`는 WDDM `NON_LOCAL` 대신 고정(pinned) 호스트 메모리 예산을 보여 줍니다. 커밋 한도는 엄격한 오버커밋(`vm.overcommit_memory=2`)일 때만 적용됩니다.
- **할당자 설정:** `mofu`는 `PYTORCH_CUDA_ALLOC_CONF`를 읽지 않습니다. 같은 ROCm Linux 머신에서 PyTorch 작업을 돌린다면 `expandable_segments`는 켜지 마세요. Linux 테스트에서 출력이 깨지고 HIP launch failure가 났습니다.
- **이미지:** Windows 코덱이 없으므로 JPEG, PNG, BMP, GIF만 받습니다. WebP, TIFF, HEIC는 Windows에서만 됩니다.
- **WSL2:** 아직 지원하지 않습니다. 시험해 보니 Qwen4 35B가 첫 요청에서 `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`으로 멈췄습니다. `HIP_LAUNCH_BLOCKING=1`을 켜면 동작하지만 생성 속도가 Windows의 3분의 1 이하로 떨어집니다.
- **서버 종료:** `Ctrl+C`나 `SIGTERM`으로 `mofu serve`를 정상 종료합니다.

## 감사의 말과 라이선스

`mofumofu`는 ggml과 llama.cpp 커뮤니티, AMD ROCm을 비롯한 여러 프로젝트의 성과를 바탕으로 만들었습니다. 전체 출처는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)와 [PORTS.md](PORTS.md)에 있습니다.

[MIT 라이선스](LICENSE)로 배포합니다. 외부 구성 요소에는 각각의 라이선스가 적용됩니다.
