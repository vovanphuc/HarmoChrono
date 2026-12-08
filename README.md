<div align="center">

# 🎙️ HarmoChrono

**48 kHz Real-Time Streaming Voice Isolator — `< 9 ms` on CPU, Zero PyTorch, Pure Opset-17 ONNX**

[![Live Browser Demo](https://img.shields.io/badge/Live%20Demo-WebGPU%20%2F%20WASM%20Space-10b981?logo=huggingface)](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-HarmoChrono-f59e0b?logo=huggingface)](https://huggingface.co/VoVanPhuc/HarmoChrono)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Weights License](https://img.shields.io/badge/Research%20Weights-CC--BY--NC--SA--4.0-orange.svg)](WEIGHTS_LICENSE.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)

*Drop-in local CPU speech isolation for Voice AI Agents (**Pipecat**, **LiveKit**, **WebRTC**) and browsers — suppressing competing human babble, room reverberation, and street noise without cloud APIs or GPU servers.*

</div>

---

## ✨ Why HarmoChrono?

Most open-source denoisers (`RNNoise`, `DeepFilterNet`) suppress stationary background noise well but struggle when **other humans are talking nearby (babble)**, forcing Voice AI teams onto closed commercial SDKs (`Krisp`, `ai-coustics`) or heavy GPU models (`Inworld RT 58M` with `914 MB` state RAM).

**HarmoChrono** introduces an original causal streaming architecture (**46-Band Psychoacoustic Front-End + Multi-Pole X-SSM + Sparse Pyramid GQA + Residual Complex Decoder**) paired with near-lossless mixed-precision INT8 quantization:

- ⚡ **Strictly Real-Time on CPU (`0` GPU):** `8.81 ms` p50 (`Pro`, `2.57×` faster than `Inworld RT 58M` on CPU) and `5.68 ms` p50 (`Base`, `3.97×` faster!) per 10 ms frame on 4 CPU threads.
- 🧠 **`37×–91×` Smaller Streaming State RAM (FP32) / `74×–182×` (FP16):** `24.68 MB` FP32 / `12.34 MB` FP16 (`Pro`) and `10.02 MB` FP32 / `5.01 MB` FP16 (`Base`) vs `914.4 MB` FP32 for `Inworld RT 58M`.
- 🎯 **True Voice Isolation (Babble + Noise + Reverb):** Cuts competing-speaker Whisper WER dramatically while preserving laughter, whispers, and fullband 48 kHz harmonics (`> 53 dB` clean transparency).
- 🌐 **Pure ONNX Opset-17 (`domains=['']`) for FP32 / FP16 / INT8:** Zero custom ops and zero PyTorch runtime dependency — runs identically in Python (`onnxruntime`), Browser (`onnxruntime-web` WebGPU/WASM), C++, and mobile *(optional `model_int4.onnx` uses ONNX Runtime's `com.microsoft::MatMulNBits`)*.
- 📏 **Strict Causal Contract:** `52.67 ms` exact algorithmic delay (`2` lookahead frames × `10 ms` + `32.67 ms` causal STFT window) with float64 RoPE for drift-free multi-hour streams.

---

## ⚡ Model Size, Memory & Runtime Speed Comparison (9 Open-Source Models)

Measured on the exact same machine (`4` CPU threads; total inference time across all `1,053` official real-world blind clips = `DNS-2020 Real 300` + `DNS5 48 kHz Headset 389` + `Speakerphone 364`):

| Model | Mode / SR | Params | Serving Size | Streaming State RAM | CPU 4t (`10 ms` / hop) | CPU 4t (`3.0s` audio) | `1,053` Real Clips Time | Real-Time Streaming on CPU? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Inworld Offline `64M`** | Offline · `48 kHz` | `64.05M` | `256.26 MB` *(FP32)* | N/A *(non-causal)* | — | — | `984.8 s` *(GPU)* | ❌ Offline only |
| **MossFormer2_SE_48K** *(Alibaba)* | Offline · `48 kHz` | `55.26M` | `212.0 MB` *(FP32)* | N/A *(non-causal)* | N/A *(whole-file)* | `0.23 s` *(`RTF 0.08`‡)* | `54.1 s` *(GPU)* | ❌ Offline only |
| **resemble-enhance** *(denoise)* | Offline · `44.1 kHz` | `10.75M` | `20.5 MB` *(`681 MB` ckpt)* | N/A *(non-causal)* | N/A *(whole-file)* | `0.38 s` *(`RTF 0.13`‡)* | `119.9 s` *(GPU)* | ❌ Offline only |
| **Inworld RT `58M`** | Causal · `48 kHz` | `58.18M` | `232.78 MB` *(FP32)* | `914.4 MB` *(FP32)* | `~23.11 ms` *(`RTF 2.31`†)* | `6.93 s` | `578.2 s` *(GPU)* | ❌ `2.31×` slower |
| **GTCRN (`DNS3`)** | Causal · `16 kHz` | `0.048M` | `0.52 MB` *(ONNX)* | `< 0.5 MB` | `< 0.1 ms` | `0.021 s` (`RTF 0.007`) | `10.6 s` *(GPU)* | ✅ Ultra-light *(basic denoiser)* |
| **FastEnhancer-L `48k`** | Causal · `48 kHz` | `1.15M` | `4.40 MB` *(ONNX)* | `~0.2 MB` | `1.43 ms` *(4.17ms hop)* | `1.03 s` (`RTF 0.34`) | `45.5 s` *(GPU)* | ✅ Ultra-light *(basic denoiser)* |
| **DeepFilterNet3** | Causal · `48 kHz` | `2.13M` | `~8.5 MB` *(`35 MB` CLI)* | `< 2 MB` | `~1.5 ms` | `0.45 s` (`RTF 0.15`) | `187.6 s` *(8t CPU)* | ✅ Ultra-light *(basic denoiser)* |
| **`HarmoChrono Base` (`base/model_int8.onnx`)** | **Causal · `48 kHz`** | **`12.46M`** | **`15.52 MB`** | **`10.02 MB`** FP32 / **`5.01 MB`** FP16 | **`5.68 ms` p50** (`RTF 0.57`) | **`1.75 s`** *(`3.97×`↑ vs RT58)* | **`301.1 s`** *(GPU)* | ✅ **Real-time Voice Isolator** |
| **`HarmoChrono Pro` (`pro/model_int8.onnx`)** | **Causal · `48 kHz`** | **`22.60M`** | **`26.46 MB`** | **`24.68 MB`** FP32 / **`12.34 MB`** FP16 | **`8.81 ms` p50** (`RTF 0.88`) | **`2.70 s`** *(`2.57×`↑ vs RT58)* | **`356.7 s`** *(GPU)* | ✅ **Real-time Voice Isolator** |
| **`HarmoChrono Pro` (`pro/model.onnx`)** | Causal · `48 kHz` | `22.60M` | `91.47 MB` *(FP32)* | `24.68 MB` FP32 | `11.73 ms` p50 (`RTF 1.18`) | `3.62 s` | `356.7 s` *(GPU)* | ⚠️ GPU / 6t+ CPU |

*`†` Inworld RT 58M ships PyTorch `.safetensors` without an ONNX export, measured in batched 3.0s mode (true 10 ms step-by-step streaming is slower). `‡` MossFormer2_SE_48K and resemble-enhance (denoise) are strictly offline non-causal whole-file models (`resemble-enhance` ships inside a `681 MB` stage-2 checkpoint; its denoiser UNet alone is `10.75M / 20.5 MB` FP16-stored weights). HarmoChrono & FastEnhancer-L timings are true causal frame-by-frame ONNXRuntime streaming. FP16 (`25.6 / 46.1 MB`) and INT4 (`11.1 / 18.1 MB`) ONNX variants are also included.*

---

## 🚀 Quick Start (Zero PyTorch Required)

### 1. Install
```bash
pip install harmochrono
# Optional: NVIDIA CUDA / TensorRT acceleration (Ubuntu / Windows)
pip install "harmochrono[gpu]"
# Optional: scipy polyphase resampling
pip install "harmochrono[resample]"
```

### 2. CLI One-Liner
```bash
# Auto-detects CPU (INT8) or NVIDIA CUDA (Block-64 FP16 + GPU IOBinding + CUDA Graphs)
harmochrono clean noisy.wav clean.wav

# Force NVIDIA CUDA or TensorRT FP16 on Ubuntu/Windows GPUs
harmochrono clean noisy.wav clean.wav --device cuda --variant block64_fp16
harmochrono clean noisy.wav clean.wav --device tensorrt --variant block64_fp16

# Choose ultra-light Base model on CPU (15.5 MB, 5.68 ms / 10 ms hop)
harmochrono clean noisy.wav clean.wav --model base --variant int8 --device cpu

# Run 100% offline with a local .onnx file
harmochrono clean noisy.wav clean.wav --onnx path/to/model_int8.onnx

# Benchmark real-time 10 ms streaming or Block-64 throughput
harmochrono bench --model pro --variant int8 --device cpu --threads 4
harmochrono bench --model pro --variant block64_fp16 --device cuda
```

### 3. Python File, Real-Time 10 ms Streaming & NVIDIA GPU API
```python
import numpy as np
from harmochrono import VoiceIsolator, HOP_SAMPLES

# CPU real-time 10 ms streaming (no PyTorch!)
iso = VoiceIsolator.from_pretrained("pro", variant="int8", device="cpu", threads=4)
clean_wav, sr = iso.process_file("noisy.wav", "clean.wav")

# NVIDIA GPU (Ubuntu / Windows): zero-copy on-GPU IOBinding + CUDA Graph replay!
gpu_iso = VoiceIsolator.from_pretrained("pro", variant="block64_fp16", device="cuda")
clean_wav, sr = gpu_iso.process_file("noisy.wav", "clean.wav")

# Real-time 10 ms causal streaming mode (480 float32 samples @ 48 kHz)
iso.reset()
frame_480 = np.zeros(HOP_SAMPLES, dtype=np.float32)
clean_frame_480 = iso.step_10ms(frame_480)
```

---

## 🔌 Drop-In Ecosystem Integrations

| Stack | Adapter | Description |
|---|---|---|
| **Pipecat** | [`integrations/pipecat/harmochrono_filter.py`](integrations/pipecat/harmochrono_filter.py) | Drop-in `BaseAudioFilter` replacing paid cloud filters before VAD/STT |
| **LiveKit Agents** | [`livekit-plugins-harmochrono`](integrations/livekit/livekit-plugins-harmochrono/README.md) | Official PyPI `rtc.FrameProcessor` plugin (`pip install livekit-plugins-harmochrono`, drop-in `harmochrono.BVC()`) |
| **Browser (WebGPU / WASM)** | [`integrations/web_audioworklet/`](integrations/web_audioworklet/README.md) | 100% client-side Static HF Space (`$0` server cost, live A/B + mic) |
| **Live Microphone** | [`examples/stream_microphone.py`](examples/stream_microphone.py) | 48 kHz live mic-to-speaker local CPU demo |

---

## 🏗️ Architecture Overview

```
48 kHz Audio (10 ms hop = 480 samples)
  └─► Causal STFT (N_FFT=2048, HOP=480, Periodic Hann, 1025 complex bins)
        └─► 46-Band Psychoacoustic Front-End (0..24 kHz non-uniform tokens)
              └─► 8× HarmoChrono-Pro Blocks (d=384):
                    ├─ Causal X-SSM8 (8 log-spaced decay poles: 15 ms → 32 s, O(1) state)
                    ├─ Sparse Pyramid GQA (layers 2/4/6 with 0.64s / 1.60s / 2.56s ring-buffer KV)
                    ├─ Bi-Directional Frequency HSSD (cross-band harmonic coupling across 46 bands)
                    └─ SwiGLU FFN
              └─► Protected Residual Complex Decoder (FP16-protected inside model_int8.onnx)
                    ├─ Full-rank buckets (0..8 kHz) + 12-mode DCT basis (8..24 kHz)
                    └─ Bounded Complex Mask + Residual ΔS applied with 2-frame lookahead
  └─► Exact OLA Causal iSTFT (52.67 ms algorithmic delay, < 1e-7 reconstruction error)
```

---

## 🎧 Audio Comparison Samples (Easy → Extreme · 5 Open-Source Models · 100% Unseen Clips)

Listen to real-world side-by-side comparisons progressing from **Level 1 (Easy)** to **Level 4 (Extreme)** — comparing **`pro/model_int8.onnx` (`26.5 MB`, `8.81 ms` CPU)** directly against **`DeepFilterNet3`** (`2.1M` causal), **`MossFormer2_SE_48K`** (`55.3M` offline Alibaba), **`Inworld Offline 64M`** (non-causal), and **`Inworld RT 58M`** (`2.57×` larger):

> 🔊 **Inline browser audio player:** Press Play directly on the [Hugging Face Model Card](https://huggingface.co/VoVanPhuc/HarmoChrono) or test live in your browser via the [WebGPU / WASM Space](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU) (all 8 clips preloaded as 1-click presets!).

| # | Level & Scenario | Raw (`OVR/NQ`) | DeepFilterNet3 | MossFormer2 `48K` | Inworld Off `64M` | Inworld RT `58M` | **HarmoChrono Pro INT8** | Audio Files (`48` WAVs) |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **1** | **L1 · Easy** — Room & Door Noise *(DNS-2020)* | `2.64 / 2.71` | `3.10 / 3.91` | `2.85 / 2.99` | `2.97 / 3.85` | `2.96 / 3.26` | **`3.27 / 3.97`** | [Raw](samples/01_door_room/raw.wav) · [DF3](samples/01_door_room/deepfilternet3.wav) · [Moss2](samples/01_door_room/mossformer2_48k.wav) · [Off64](samples/01_door_room/inworld_off_64m.wav) · [RT58](samples/01_door_room/inworld_rt_58m.wav) · **[Pro INT8](samples/01_door_room/harmochrono_pro_int8.wav)** |
| **2** | **L2 · Medium** — Heavy Mic & Breathing *(DNS-2020)* | `2.27 / 0.97` | `3.07 / 3.11` | `3.07 / 2.67` | `2.41 / 2.13` | `2.82 / 1.20` | **`3.11 / 2.98`** | [Raw](samples/02_mic_breathing/raw.wav) · [DF3](samples/02_mic_breathing/deepfilternet3.wav) · [Moss2](samples/02_mic_breathing/mossformer2_48k.wav) · [Off64](samples/02_mic_breathing/inworld_off_64m.wav) · [RT58](samples/02_mic_breathing/inworld_rt_58m.wav) · **[Pro INT8](samples/02_mic_breathing/harmochrono_pro_int8.wav)** |
| **3** | **L2 · Medium** — Baby Crying *(DNS-2020)* | `2.25 / 2.06` | `2.93 / 4.20` | `3.05 / 4.05` | `2.40 / 2.26` | `2.70 / 2.93` | **`3.07 / 3.11`** | [Raw](samples/03_baby_crying/raw.wav) · [DF3](samples/03_baby_crying/deepfilternet3.wav) · [Moss2](samples/03_baby_crying/mossformer2_48k.wav) · [Off64](samples/03_baby_crying/inworld_off_64m.wav) · [RT58](samples/03_baby_crying/inworld_rt_58m.wav) · **[Pro INT8](samples/03_baby_crying/harmochrono_pro_int8.wav)** |
| **4** | **L2 · Medium** — Loud Dog Barking *(DNS-2020)* | `2.24 / 2.73` | `2.86 / 3.24` | `2.90 / 2.76` | `2.64 / 2.59` | `2.69 / 2.73` | **`2.92 / 3.01`** | [Raw](samples/04_dog_barking/raw.wav) · [DF3](samples/04_dog_barking/deepfilternet3.wav) · [Moss2](samples/04_dog_barking/mossformer2_48k.wav) · [Off64](samples/04_dog_barking/inworld_off_64m.wav) · [RT58](samples/04_dog_barking/inworld_rt_58m.wav) · **[Pro INT8](samples/04_dog_barking/harmochrono_pro_int8.wav)** |
| **5** | **L2 · Medium** — 48 kHz Headset Call *(DNS5)* | `2.16 / 0.99` | `3.12 / 3.07` | `3.01 / 2.87` | `3.03 / 2.65` | `3.08 / 2.64` | **`3.17 / 3.47`** | [Raw](samples/05_headset_48k/raw.wav) · [DF3](samples/05_headset_48k/deepfilternet3.wav) · [Moss2](samples/05_headset_48k/mossformer2_48k.wav) · [Off64](samples/05_headset_48k/inworld_off_64m.wav) · [RT58](samples/05_headset_48k/inworld_rt_58m.wav) · **[Pro INT8](samples/05_headset_48k/harmochrono_pro_int8.wav)** |
| **6** | **L3 · Hard** — 48 kHz Speakerphone *(DNS5)* | `2.11 / 2.60` | `2.97 / 4.10` | `3.15 / 3.22` | `2.85 / 3.14` | `3.10 / 3.34` | **`3.25 / 4.13`** | [Raw](samples/06_speakerphone_48k/raw.wav) · [DF3](samples/06_speakerphone_48k/deepfilternet3.wav) · [Moss2](samples/06_speakerphone_48k/mossformer2_48k.wav) · [Off64](samples/06_speakerphone_48k/inworld_off_64m.wav) · [RT58](samples/06_speakerphone_48k/inworld_rt_58m.wav) · **[Pro INT8](samples/06_speakerphone_48k/harmochrono_pro_int8.wav)** |
| **7** | **L3 · Hard** — 3-Talker Babble `+2 dB` *(Libri)* | `1.72 / 1.61` | `1.92 / 2.84` | `2.29 / 3.17` | `2.55 / 2.33` | `1.87 / 0.92` | **`2.73 / 3.05`** | [Raw](samples/07_babble_3talker/raw.wav) · [DF3](samples/07_babble_3talker/deepfilternet3.wav) · [Moss2](samples/07_babble_3talker/mossformer2_48k.wav) · [Off64](samples/07_babble_3talker/inworld_off_64m.wav) · [RT58](samples/07_babble_3talker/inworld_rt_58m.wav) · **[Pro INT8](samples/07_babble_3talker/harmochrono_pro_int8.wav)** |
| **8** | **L4 · Extreme** — Siren + Multi-Talker *(DNS5)* | `1.23 / 1.71` | `2.60 / 3.47` | `2.93 / 2.06` | `2.84 / 2.34` | `1.97 / 1.78` | **`3.00 / 2.82`** | [Raw](samples/08_extreme_siren_babble/raw.wav) · [DF3](samples/08_extreme_siren_babble/deepfilternet3.wav) · [Moss2](samples/08_extreme_siren_babble/mossformer2_48k.wav) · [Off64](samples/08_extreme_siren_babble/inworld_off_64m.wav) · [RT58](samples/08_extreme_siren_babble/inworld_rt_58m.wav) · **[Pro INT8](samples/08_extreme_siren_babble/harmochrono_pro_int8.wav)** |

---

## 🏆 9-Model Open-Source SOTA Leaderboard (`8` Core Tracks · `1,653` Unseen Clips)

Covers **100% of the open-source baselines from Inworld's VIBE benchmark** (`Inworld Offline 64M`, `Inworld RT 58M`, `MossFormer2_SE_48K`, `resemble-enhance denoise`, `FastEnhancer-L 48k`, `DeepFilterNet3`) plus `GTCRN (DNS3)` and `HarmoChrono Base & Pro`, evaluated on the exact same `1,653` public zero-leak clips (`DNSMOS P.835`, `NISQA v2`, `Whisper small.en` corpus WER, `PESQ-WB`, `STOI`, `SI-SDR`):

| Model | Mode / SR | Params / Size | DNS-2020 Real (`300`)<br>`OVRL / NISQA` | DNS5 Headset (`389`)<br>`OVRL / NISQA` | DNS5 Speaker (`364`)<br>`OVRL / NISQA` | Libri Babble (`100`)<br>**`WER ↓`** `/ OVRL` | Libri Noisy (`100`)<br>**`WER ↓`** `/ OVRL` | EARS Babble (`100`)<br>`OVRL / PESQ / SDR` | DNS Reverb (`150`)<br>`OVRL / NISQA` | DNS No-Reverb (`150`)<br>`OVRL / PESQ / SDR` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Offline* **Inworld Off `64M`** | Non-causal · 48k | `64.1M / 256 MB` | `3.089 / 3.587` | `3.149 / 3.756` | `3.066 / 3.579` | `30.02% / 2.73` | `7.43% / 3.29` | `2.23 / 1.33 / +3.4` | `3.120 / 3.769` | `3.389 / 3.38 / +20.2` |
| *Offline* **MossFormer2 `48K`** | Non-causal · 48k | `55.3M / 212 MB` | `3.007 / 3.377` | `3.057 / 3.443` | `2.963 / 3.229` | `32.12% / 2.87` | `9.19% / 3.10` | `2.49 / 1.34 / +2.1` | `2.218 / 2.524`† | `3.268 / 2.97 / +18.6` |
| *Offline* **resemble-enhance** *(denoise)* | Non-causal · 44k | `10.8M / 20.5 MB` | `2.890 / 2.940` | `2.938 / 3.152` | `2.796 / 2.934` | `57.09% / 2.61` | `12.54% / 3.07` | `2.49 / 1.12 / -0.6` | `2.034 / 2.245`† | `3.255 / 2.52 / +17.0` |
| *Causal* **GTCRN (`DNS3`)** | Streaming · 16k | `0.05M / 0.5 MB` | `2.738 / 2.952` | `2.824 / 3.067` | `2.681 / 2.805` | `66.69% / 2.36` | `18.44% / 2.55` | `1.97 / 1.13 / -1.3` | `2.398 / 2.559`† | `3.043 / 2.24 / +14.8` |
| *Causal* **FastEnhancer-L `48k`** | Streaming · 48k | `1.15M / 4.4 MB` | `2.779 / 3.316` | `2.889 / 3.488` | `2.720 / 3.071` | `72.70% / 2.59` | **`7.32%`** `/ 3.12` | `2.40 / 1.18 / -1.4` | `1.690 / 1.433`§ | `3.262 / 2.45 / +18.5` |
| *Causal* **DeepFilterNet3** | Streaming · 48k | `2.13M / ~8.5 MB` | `2.941 / 3.466` | `2.965 / 3.423` | `2.846 / 3.229` | `64.59% / 2.53` | `15.89% / 2.98` | `2.27 / 1.12 / -5.4` | `2.514 / 2.809`† | `3.252 / 2.43 / +15.6` |
| *Causal* **Inworld RT `58M`** | Streaming · 48k | `58.2M / 233 MB` | `3.007 / 3.404` | `3.020 / 3.510` | `2.945 / 3.350` | `57.09% / 2.34` | `10.16% / 3.12` | `2.00 / 1.21 / -2.0` | **`2.945 / 3.284`** | **`3.362 / 3.16 / +18.9`** |
| **Causal · `HarmoChrono Base` *(FP32)*** | **Streaming · 48k** | **`12.5M`** *(FP32 `50.7 MB` / INT8 `15.5 MB`)* | `3.013 / 3.467` | `2.996 / 3.407` | `2.916 / 3.236` | `37.68% / 2.70` | `10.05% / 3.11` | `2.36 / 1.31 / +3.5` | `2.658 / 2.659` | `3.323 / 2.88 / +18.2` |
| **Causal · `HarmoChrono Pro` *(FP32)*** 🏆 | **Streaming · 48k** | **`22.6M`** *(FP32 `91.5 MB` / INT8 `26.5 MB`)* | **`3.051 / 3.520`** 🥇 | **`3.072 / 3.528`** 🥇 | **`2.992 / 3.392`** 🥇 | **`34.51% / 2.77`** 🥇 | `9.53% /` **`3.15`** | **`2.40 / 1.38 / +3.4`** 🥇 | `2.868 / 3.050` | `3.345 / 2.94 / +17.9` |

*(Scores in both benchmark tables report FP32 checkpoints for exact apples-to-apples precision against FP32 baselines; `pro/model_int8.onnx` matches FP32 on DNS-2020 No-Reverb `OVRL 3.348 vs 3.345`, With-Reverb `2.866 vs 2.868`, and LibriSpeech Clean WER `3.69% vs 3.69%`, with `41.83%` WER on LibriSpeech Babble — still `-15.3%` better than `Inworld RT 58M`.)*

- **#1 Causal Real-Time Model Across ALL `1,053` Real-World Blind Recordings:** **`HarmoChrono-Pro (22.6M causal, 8.81 ms CPU)`** sweeps ALL 3 real-world blind sets (`DNS-2020 Real`, `DNS5 48k Headset`, `DNS5 48k Speakerphone`) — beating `DeepFilterNet3`, `FastEnhancer-L 48k`, `GTCRN`, `Inworld RT 58M`, **AND both offline `MossFormer2_SE_48K (55.3M)` & offline `resemble-enhance (denoise)`** on every single real-world dataset! Even **`HarmoChrono-Base (12.5M, 5.68 ms CPU)`** beats `DeepFilterNet3`, `FastEnhancer-L 48k`, `GTCRN`, and offline `resemble-enhance` across all 3 real-world sets.
- **Why Traditional Denoisers Collapse in Voice AI Agents (Babble):** On `LibriSpeech Babble +2 dB`, `FastEnhancer-L` (`72.70%` WER), `GTCRN` (`66.69%`), `DeepFilterNet3` (`64.59%`), offline `resemble-enhance` (`57.09%`), and `Inworld RT 58M` (`57.09%`) all break down when competing talkers speak. **`HarmoChrono-Pro`** cuts babble WER to **`34.51%`** (`-22.6%` to `-38.2%` better!) and ranks **#1 across all 9 models** on `EARS 48 kHz Babble` `PESQ (1.38)`, `STOI (0.704)`, and `SI-SDR (+3.44 dB)`.
- **Honest Trade-Offs:** `GTCRN` (`0.5 MB`), `FastEnhancer-L 48k` (`4.4 MB`), and `DeepFilterNet3` (`~8.5 MB`) are much lighter on CPU for simple stationary noise — in particular, `FastEnhancer-L 48k` shines on dry zero-reverb non-speech noise (`LibriSpeech Noisy 0 dB` `7.32%` WER, `DNS-2020 no_reverb NISQA 4.77`), but breaks severely under room reverb (`§` `DNS-2020 with_reverb`: `OVRL 1.69`, `71.6%` speech deletion), competing talkers (`72.70%` WER), and real-world blind recordings (`2.72–2.89` OVRL). Offline non-causal models (`Inworld Offline 64M`, `MossFormer2_SE_48K`) cannot run in real-time streaming. *(`†` Models that skip dereverberation leave room echo intact on `DNS-2020 with_reverb`, yielding low perceptual `OVRL/NISQA` `2.03–2.56`.)*

---

## 📊 Full `14/14` Zero-Leak Paired Benchmark vs Inworld (`2,253` Clips)

All evaluation sets are **100% disjoint** from training and DEV splits (`VoiceBank+DEMAND` is excluded due to VCTK `p257` overlap with DNS5; `MUSAN` is excluded from test tracks). Paired 95% confidence intervals use `2,000`-resample bootstrap (`*` denotes statistically significant difference vs `Inworld RT 58M`).

<!-- BENCHMARK_TABLE_START -->
| Official Zero-Leak Track (`N`) | Primary Metrics | Inworld Off `64M` *(non-causal)* | Inworld RT `58M` *(causal)* | **HarmoChrono Base (`12.5M`)** | **HarmoChrono Pro (`22.6M`)** | Pro vs RT 58M |
|---|---|---:|---:|---:|---:|---|
| **DNS-2020 Real Recordings (Blind)** (`300`) | OVRL / NISQA / Pause | 3.089 / 3.587 / -41.4 | 3.007 / 3.404 / -40.9 | 3.013 / 3.467 / -41.9 | **3.051\* / 3.520\* / -41.8** | **`+0.044` OVR · `+0.116` NISQA** |
| **DNS5 48 kHz Blind · Headset** (`389`) | OVRL / NISQA / Pause | 3.149 / 3.756 / -30.4 | 3.020 / 3.510 / -28.7 | 2.996 / 3.407 / -32.7 | **3.072\* / 3.528 / -32.1** | **`+0.052` OVR · `+0.018` NISQA** |
| **DNS5 48 kHz Blind · Speakerphone** (`364`) | OVRL / NISQA / Pause | 3.066 / 3.579 / -32.3 | 2.945 / 3.350 / -31.0 | 2.916 / 3.236 / -35.2 | **2.992\* / 3.392 / -34.6** | **`+0.048` OVR · `+0.042` NISQA** |
| **LibriSpeech Babble `+2 dB` (WER)** (`100`) | Corpus WER (↓) / OVRL / SDR | 30.02% / 2.732 / +6.3 | 57.09% / 2.342 / -1.5 | 37.68% / 2.701 / +4.6 | **34.51%\* / 2.774\* / +4.4\*** | **`-22.58%` WER · `+5.82 dB`** |
| **LibriSpeech Noisy `0 dB` (WER)** (`100`) | Corpus WER (↓) / OVRL / SDR | 7.43% / 3.292 / +14.1 | 10.16% / 3.120 / +11.8 | 10.05% / 3.113 / +13.1 | **9.53% / 3.152 / +12.7\*** | **`-0.63%` WER · `+0.83 dB`** |
| **LibriSpeech Clean (WER)** (`100`) | Corpus WER (↓) / OVRL / SDR | 3.75% / 3.328 / +33.8 | 3.63% / 3.312 / +31.4 | 3.52% / 3.310 / +36.3 | **3.69% / 3.330 / +33.6** | `+0.06%` WER · **`+2.25 dB`** |
| **EARS 48 kHz · Babble `0 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 2.234 / 2.564 / 1.33 / +3.4 | 1.997 / 2.025 / 1.21 / -2.0 | 2.356 / 2.736 / 1.31 / +3.5 | **2.401\* / 2.667\* / 1.38\* / +3.4\*** | **`+0.404` OVR · `+5.44 dB` SDR** |
| **EARS 48 kHz · Clean Transparency** (`100`) | OVRL / NISQA / PESQ / SDR | 3.005 / 4.378 / 4.57 / +53.3 | 3.005 / 4.369 / 4.59 / +49.9 | 3.002 / 4.342 / 4.62 / +57.7 | **3.003 / 4.343† / 4.63\* / +53.9\*** | `-0.002` OVR · `+3.93 dB` SDR |
| **EARS 48 kHz · Room Reverb** (`100`) | OVRL / NISQA / PESQ / SDR | 2.969 / 3.999 / 2.25 / -5.4 | 2.848 / 3.655 / 1.90 / -6.4 | 2.609 / 3.434 / 1.78 / -6.5 | **2.668† / 3.490 / 1.89 / -5.4\*** | `-0.180` OVR · `+0.95 dB` SDR |
| **EARS 48 kHz · Stationary `-5 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 3.015 / 3.908 / 1.99 / +9.5 | 2.946 / 3.844 / 1.79 / +8.9 | 2.770 / 3.117 / 1.65 / +7.9 | **2.846† / 2.710† / 1.77 / +8.7** | `-0.100` OVR · `-0.17 dB` SDR |
| **EARS 48 kHz · Ambience `-5 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 2.954 / 4.149 / 2.00 / +4.9 | 2.809 / 3.715 / 1.84 / +5.8 | 2.640 / 3.354 / 1.84 / +7.1 | **2.713† / 3.218† / 1.81 / +6.4** | `-0.096` OVR · `+0.66 dB` SDR |
| **EARS 48 kHz · Events `0 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 3.010 / 4.301 / 3.07 / +16.0 | 2.959 / 4.171 / 2.78 / +14.3 | 2.887 / 3.758 / 2.65 / +14.3 | **2.898† / 3.724† / 2.66† / +13.7†** | `-0.061` OVR · `-0.59 dB` SDR |
| **DNS-2020 Synthetic · No Reverb** (`150`) | OVRL / NISQA / PESQ / SDR | 3.389 / 4.649 / 3.38 / +20.2 | 3.362 / 4.594 / 3.15 / +18.9 | 3.323 / 4.376 / 2.88 / +18.2 | **3.345 / 4.362† / 2.94† / +17.9†** | `-0.016` OVR · `-0.98 dB` SDR |
| **DNS-2020 Synthetic · With Reverb** (`150`) | OVRL / NISQA / PESQ / SDR | 3.120 / 3.769 / 1.27 / -10.0 | 2.945 / 3.284 / 1.29 / -8.0 | 2.658 / 2.659 / 1.51 / +2.3 | **2.868† / 3.050† / 1.57\* / +2.5\*** | `-0.077` OVR · `+10.55 dB` SDR |

**Key Honest Takeaways (`2.57×` fewer parameters & `37×` less state RAM than `Inworld RT 58M`):**
- **3/3 Complete Sweep on ALL `1,053` Official Real-World Blind Recordings** (`DNS-2020 Real 300`, `DNS5 48 kHz Headset 389`, `DNS5 48 kHz Speakerphone 364`): **HarmoChrono-Pro** wins every single metric (`DNSMOS OVRL`, `NISQA MOS`, and `-0.9` to `-3.6 dB` quieter Pause Floor) while running `1.62×` faster on GPU (and `2.57×` faster on CPU).
- **Dominates Competing Human Speech (Babble):** Cuts corpus Whisper WER on LibriSpeech Babble by **`-22.58%` absolute** (`34.51%` vs `57.09%`, `12.6×` lower voice deletion `2.3% vs 29.0%`) and wins EARS Babble by **`+0.404` OVRL / `+0.642` NISQA / `+5.44 dB` SI-SDR** — outperforming even non-causal `Inworld Offline 64M` on DNSMOS OVRL & NISQA.
- **Near-Lossless INT8 (`model_int8.onnx`, `26.5 MB`, `8.81 ms` CPU):** Matches FP32 on DNS-2020 No-Reverb (`OVRL 3.348 vs 3.345`, `NISQA 4.367 vs 4.362`, `SDR +17.91 vs +17.92 dB`) and With-Reverb (`OVRL 2.866 vs 2.868`, `PESQ 1.583 vs 1.571`), and achieves `41.83%` WER on LibriSpeech Babble (still `-15.26%` better than `Inworld RT 58M`!).
- **Honest Limitations vs 58M Causal Baseline:** On synthetic high-SNR `DNS-2020 No-Reverb` (`PESQ 2.94 vs 3.16`), `EARS Stationary -5 dB` (`NISQA 2.71 vs 3.84`, while `PESQ 1.77 vs 1.79` & `SI-SDR +8.69 vs +8.86 dB` are tied), and `EARS Events 0 dB`, the `2.57×` larger `Inworld RT 58M` still scores higher on synthetic quality metrics. `\*` = statistically significant win vs `Inworld RT 58M` (`p < 0.05`, 2,000-resample paired bootstrap); `†` = statistically significant deficit.
<!-- BENCHMARK_TABLE_END -->

---

## 📄 Licensing & Attribution

- **Source Code, Architecture, Runtime & Integrations:** [Apache License 2.0](LICENSE)
- **Pre-trained Research Checkpoints:** [CC-BY-NC-SA-4.0](WEIGHTS_LICENSE.md) *(due to non-commercial / share-alike EARS, ESC-50, and DEMAND training splits; full dataset and third-party attributions are documented in `WEIGHTS_LICENSE.md`)*.

## 📚 Citation

```bibtex
@misc{harmochrono2026,
  title  = {HarmoChrono: Compact 48 kHz Causal Voice Isolation via Multi-Pole X-SSM, Sparse Pyramid Attention, and Protected INT8 Quantization},
  author = {HarmoChrono Contributors},
  year   = {2026},
  url    = {https://github.com/vovanphuc/HarmoChrono}
}
```
