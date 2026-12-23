---
language:
- en
- vi
- multilingual
license: cc-by-nc-sa-4.0
library_name: onnx
pipeline_tag: audio-to-audio
tags:
- voice-isolation
- speech-enhancement
- noise-suppression
- denoiser
- music-source-separation
- vocal-separation
- karaoke
- target-speaker-extraction
- real-time
- streaming
- 48khz
- 16khz
- onnx
- webgpu
- wasm
- audio
datasets:
- openslr/librispeech_asr
- 0x3/DNS-Challenge
- philgzl/ears
- ashraq/esc50
- SPARCO-project/benchmark_DEMAND_noise
- FluidInference/musan
- google/fleurs
- facebook/multilingual_librispeech
metrics:
- dnsmos
- nisqa
- pesq
- stoi
- si-sdr
- sdr
- wer
---

# 🎙️ HarmoChrono v1.2 — Real-Time Voice Clean · Heavy SE · Music Sep · Voice Lock (ONNX / WebGPU / CPU)

**Try it now:** [Chrome extension](https://chromewebstore.google.com/detail/harmochrono-studio/dilhgkbapjljgpadfolobihahlikcnih) for any tab and your own files · [Browser demo](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU) · [Source code](https://github.com/vovanphuc/HarmoChrono)

**HarmoChrono** is a unified family of compact, strictly causal streaming audio models (`11.5M–25.8M` params) built for **local CPU (`0` GPU)**, **browser WebGPU/WASM**, and real-time Voice AI pipelines (**LiveKit**, **Pipecat**, **WebRTC**).

**New in `v1.2.0`** (all packaged inside this single repository with 100% backward compatibility for `v1.1` presets):
- 🧹 **`se_base_48k` & `se_pro_48k` (Heavy Speech Enhancement, 48 kHz, `52.67 ms`):** Studio-grade denoising for extreme street, blender, baby-crying, and cafe noise — matching/surpassing offline 55M MossFormer2 on many real-world wild clips while running causally.
- 🎵 **`sep_base_48k` & `sep_pro_48k` (Stereo Music Separation / Live Karaoke, 48 kHz, `52.67 / 72.67 ms`):** Exact stereo complement (`vocals + accompaniment == mixture` to `6.0e-8`), **`7.30–7.41 dB` median `cSDR` (`7.62–7.83 dB` median `uSDR`)** on the **locked MUSDB18-HQ Test Set (50 songs)**, and **`RTF 0.59`** on 4 CPU threads (`sep_base_48k` INT8, `15.7 MB`).
- 🎯 **Voice Lock** uses `tse_16k` with the same `speakers/campp_192.onnx` encoder. Enroll about 10 seconds of one clear voice to keep or mute that speaker. See Track C for measured results and CUDA settings.
- ⚡ **Pure-WebGPU Zero-Softplus Exports:** All browser graphs (`model_block64_fp16.onnx`, `model_wgpu_b8_{fp16,fp32}.onnx`) eliminate every WebGPU CPU-fallback op (`0 Softplus`, `0 Conv`), delivering **~11× faster WebGPU execution** with zero-copy GPU-resident state in Chrome.

> **Licensing:** All source code, SDK, ONNX exporters, browser runtimes, and `speakers/campp_192.onnx` (`3D-Speaker`) are **Apache-2.0**. Pre-trained HarmoChrono weights are **CC-BY-NC-SA-4.0**. See [`WEIGHTS_LICENSE.md`](WEIGHTS_LICENSE.md).

---

## Core ML on Apple devices

All nine presets have FP32 packages for 10 ms calls. Five also support 80 ms blocks. Open the `coreml/` directory of your preset for downloads, checksums and validation results.

| Task | Packages |
|---|---|
| Voice isolation | [`base`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/base/coreml), [`pro`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/pro/coreml), [`base_16k`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/base_16k/coreml), [`pro_16k`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/pro_16k/coreml) |
| Speech enhancement | [`se_base_48k`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/se_base_48k/coreml), [`se_pro_48k`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/se_pro_48k/coreml) |
| Music separation | [`sep_base_48k`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/sep_base_48k/coreml), [`sep_pro_48k`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/sep_pro_48k/coreml) |
| Voice Lock | [`tse_16k`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/tse_16k/coreml) |

The [Core ML guide](https://github.com/vovanphuc/HarmoChrono/tree/78f0a55abe4a978f9852655ccf8ed60d2ccdf4fa/integrations/coreml) covers native state handling and SDK examples. Voice Lock uses the separate CAM++ encoder for audio enrollment or accepts an existing speaker embedding.

## 🧭 Which Model Should I Pick?

| Use Case | Recommended Preset | Sample Rate | Algo Delay | INT8 Size | Why this preset? |
|---|---|---:|---:|---:|---|
| **Voice AI / ASR / Calls** *(keep natural voice)* | `base_16k` / `pro_16k` / `base` / `pro` | `16 / 48 kHz` | `50.0 / 52.7 ms` | `13.1–27.6 MB` | Balanced Voice Isolator trained for low WER, high transparency & low bystander leakage. |
| **Extreme Outdoor / Street / Blender / Cafe Noise** | **`se_base_48k`** / **`se_pro_48k`** | `48 kHz` | `52.67 ms` | `14.8 / 25.2 MB` | Heavy Speech Enhancement tuned for harsh real-world noise (MossFormer2-grade at 52.7 ms). |
| **Live Karaoke / Stereo Vocal & Music Separation** | **`sep_base_48k`** / **`sep_pro_48k`** | `48 kHz Stereo` | `52.67 / 72.67 ms` | `15.7 / 28.0 MB` | Exact stereo sum (`6e-8`), `7.30–7.41 dB` locked MUSDB18-HQ test `cSDR`; `sep_base_48k` runs realtime on CPU & WebGPU. |
| **Lock / Mute One Specific Speaker** | **`tse_16k`** + `speakers/campp_192.onnx` | `16 kHz` | `50.0 ms` | `14.3 MiB` | Use Keep (+1), Mute (−1) or Neutral (0). |
| **Microphone on a laptop or in a browser without a GPU** | **`lite_16k`** | `16 kHz` | `32.0 ms` | `4.0 MB` | Noise removal on one CPU thread. A voice sample keeps one speaker. |

---

## 📦 Complete v1.2.0 Model Matrix & Real-Time Speed

Algorithmic delay uses the exact causal STFT + lookahead formula: `(N_FFT - Hop + Lookahead × Hop) / SampleRate` *(for browser Block-B graphs, add `(B - 1) × 10 ms`)*.

| Folder / Preset | Task | Params | SR / Ch | Step-1 Algo Delay | INT8 Size | WebGPU B8 FP16 | WebGPU B64 FP16 | Native CPU 4t INT8 | Chrome 144 WebGPU B8 (FP32 worst-case) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `base_16k/` | Voice Isolator | `11.5M` | `16k` Mono | `50.00 ms` | `13.1 MB` | `22.6 MB` | `23.1 MB` | `RTF ~0.46` | **`RTF 0.484`** (`p50 4.79 ms`, `0%` over) |
| `pro_16k/` | Voice Isolator | `21.4M` | `16k` Mono | `50.00 ms` | `24.7 MB` | — | `42.2 MB` | `RTF ~0.63` | — |
| `base/` | Voice Isolator | `12.5M` | `48k` Mono | `52.67 ms` | `15.5 MB` | — | `25.2 MB` | `p50 5.68 ms` (`RTF 0.57`) | — |
| `pro/` | Voice Isolator | `22.6M` | `48k` Mono | `52.67 ms` | `27.6 MB` | — | `45.2 MB` | `p50 ~9.0 ms` (`RTF ~0.90`) | — |
| **`se_base_48k/`** | **Heavy SE** | `12.5M` | `48k` Mono | `52.67 ms` | `14.8 MB` | `24.7 MB` | `25.2 MB` | `RTF ~0.57` | **`RTF 0.651`** (`p50 6.45 ms`, `0%` over) |
| **`se_pro_48k/`** | **Heavy SE** | `22.6M` | `48k` Mono | `52.67 ms` | `25.2 MB` *(stem `33.0 MB`)* | — | `45.2 MB` | `RTF ~0.90` | File / B64 Space |
| **`sep_base_48k/`** | **Music Sep** | `14.1M` | `48k` Stereo | `52.67 ms` | `15.7 MB` | `27.9 MB` | `28.5 MB` | **`p50 5.89 ms` (`RTF 0.59`)** | **`RTF 0.766`** (`p50 7.56 ms`, `0.67%` over) |
| **`sep_pro_48k/`** | **Music Sep** | `25.8M` | `48k` Stereo | `72.67 ms` | `28.0 MB` *(`35.5 dB` parity)* | — | `51.4 MB` | **`p50 9.19 ms` (`RTF 0.92`, `0%` over)** | File / B64 Space |
| **`tse_16k/`** | **Voice Lock TSE** | `13.8M` | `16k` Mono | `50.00 ms` | `14.3 MiB` | `30.7 MiB` | `31.7 MiB` | **`RTF 0.62`** | **`RTF 0.574`** (p50 45.63 ms per 80 ms block) |
| **`lite_16k/`** | **Lite Isolator** | `3.2M` | `16k` Mono | `32.00 ms` | `4.0 MB` | — | — | **`RTF 0.10` on 1 thread** (i5-11400F) | WASM, 1 thread: `RTF 0.37` |
| `speakers/` | `campp_192.onnx` | `7.2M` | `16k` Fbank | Once on enroll | `27.0 MB` *(FP32)* | — | — | 119–200 ms for 2.4 s including encoder setup on the tested CPU | Separate from streaming |

---

## 🎵 Track B — Stereo Music Separation Benchmark (Official Locked MUSDB18-HQ Test Set · 50 Songs)

Evaluated **once** on the locked 50-song `MUSDB18-HQ/test` split using both full-song stereo **`uSDR`** and official SiSEC18/MDX **`museval` `cSDR`** (`win=48000, hop=48000`). Both models enforce exact Mid/Side stereo complementarity (`max |vocals + accomp - mix| = 6.00e-08`, mono collapse error `0.0`).

| Model | Mode / Latency | Params | Vocal `uSDR` (Mean / Med) | Vocal `cSDR` (Med) | Accomp `uSDR` (Mean / Med) | Accomp `cSDR` (Med) | Sum Residual |
|---|---|---:|---:|---:|---:|---:|---:|
| **`sep_base_48k`** | **Causal · `52.67 ms`** | **`14.1M`** | **`7.58 / 7.62 dB`** | **`7.30 dB`** | **`14.21 / 14.21 dB`** | **`14.00 dB`** | `6.00e-08` |
| **`sep_pro_48k`** | **Causal · `72.67 ms`** | **`25.8M`** | **`7.58 / 7.83 dB`** | **`7.41 dB`** | **`14.20 / 14.15 dB`** | **`14.10 dB`** | `6.00e-08` |

*Honest real-world notes (30-song commercial VI / EN / Multilingual blind ear audit, avg `8.43/10`):* Clean vocal/instrumental separation across pop, ballad, rap, and multilingual vocals; ultra-sparse solo piano ballads can retain faint vocal reverb tails in the instrumental stem, and dense distorted rock/live crowds remain harder than offline non-causal RoFormer models.

---

## 🎯 Track C — Multilingual Target Speaker Extraction (`tse_16k`, 16 kHz, `50.0 ms`)

The 16 kHz separator was fine-tuned from the earlier weights. CAM++ supplies the same normalized 192-dimensional embedding. Enroll a single speaker for Keep (+1) or Mute (−1). Neutral (0) needs no enrollment. The activity output tracks the requested speaker in Keep mode and the output voice in Mute and Neutral.

We evaluated the source checkpoints on controlled two-speaker mixtures. Each score averages Keep and Mute SI-SDR in dB. Higher is better. The [previous weights](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/d50368440d176bfb8a697257168e6db653bb4ed4/tse_16k) use the same interface.

| Evaluation | Pairs | Previous | Current |
|---|---:|---:|---:|
| ViMD Vietnamese, equal weight for each of three regions | 226 | 3.44 | 6.12 |
| Multilingual LibriSpeech, equal weight for each of seven languages | 328 | 4.77 | 7.68 |
| FLEURS Vietnamese | 48 | 0.33 | 2.80 |
| FLEURS, 15 additional languages | 360 | 2.38 | 4.51 |

ViMD and MLS use separate enrollment utterances. FLEURS uses disjoint excerpts of a recording and lacks speaker IDs. FLEURS Japanese and French declined by 0.64 and 0.05 dB. Three-speaker mixtures, similar voices and solo speech can still regress. These scores do not guarantee quality on live calls. A separate INT8 export check on 19 short mixtures improved from 2.13 to 3.94 dB on average, with gains in 12 cases.

**Streaming notes**

- Native INT8 ran on four threads of a Core Ultra 9 285K. In two 60-second Keep runs, 19 of 12,000 calls took over 10 ms. Chrome 144 WebGPU FP32 on an RTX 3060 had zero calls over 80 ms on 750 blocks in a headless Vulkan test. Browser WASM exceeded real time on an i5-11400F. FP16 requires shader-f16 support.
- For CUDA FP32 on RTX 5090 with ONNX Runtime 1.23.2, use `cuda_graph=False` on both single-frame and B8 exports. CUDA Graph replay produced incorrect audio on both generations of FP32 weights in this setup. Native CUDA FP16 passed with graph replay.
- Framing delay is 50 ms for a single frame, 120 ms for B8 and 680 ms for B64. Timings exclude enrollment, device buffers and I/O.

---

## Track D — HarmoChrono Lite (`lite_16k`, 16 kHz, `32.0 ms`)

`lite_16k` is a separate, much smaller network for microphones: 3.2 million parameters, an LSTM over time with attention across 24 bands, and a 3.96 MB INT8 file. Without a voice sample it removes noise and keeps the people who are talking. With one it keeps only that speaker.

DNS Challenge 2020 synthetic test set, 150 clips in each half, the same 16 kHz files for every system. "Lost" is the share of 100 ms speech blocks that come out more than 12 dB too quiet or replaced by something else.

| System | SI-SDR | PESQ | STOI | Lost | SI-SDR, reverb | Lost, reverb |
|---|---:|---:|---:|---:|---:|---:|
| Noisy input | 9.23 | 1.58 | 91.5 | 0.0% | 9.19 | 0.0% |
| GTCRN (DNS3 checkpoint) | 14.84 | 2.26 | 93.4 | 1.3% | 12.69 | 4.1% |
| DeepFilterNet3 | 15.37 | 2.38 | 95.0 | 2.9% | 8.22 | 20.2% |
| **`lite_16k` INT8** | 15.50 | 2.31 | 95.6 | 0.4% | 11.09 | 0.8% |
| `base_16k` | 16.45 | 2.57 | 95.3 | 0.9% | 6.02 | 23.4% |

The reverberant half led to a retraining step, so read it as a development result. Without a voice sample, speech from others stays while you are silent. With one, Lite can also mute its owner: in ten 11-minute sessions eight speakers lost at most 3% of their speech, the other two 21% and 44%. [All results and limits](https://github.com/vovanphuc/HarmoChrono/blob/main/docs/BENCHMARKS.md#harmochrono-lite)

---

## Quick Start (Zero PyTorch!)

```bash
python -m pip install --upgrade "harmochrono>=1.2.0"
harmochrono models

# Default Voice Isolator 48 kHz (22.6M, stem-protected INT8 27.6 MB)
harmochrono clean noisy.wav clean.wav

# Native 16 kHz for ASR / LiveKit (13.1 MB / 24.7 MB, ~35% fewer MACs)
harmochrono clean noisy.wav clean.wav --model base_16k
harmochrono clean noisy.wav clean.wav --model pro_16k

# Heavy Speech Enhancement 48 kHz (MossFormer2-grade causal 52.7 ms)
harmochrono clean noisy.wav clean.wav --model se_base_48k
harmochrono clean noisy.wav clean.wav --model se_pro_48k

# Music Splitter and Voice Lock
harmochrono separate song.wav --output-dir stems
harmochrono lock meeting.wav output.wav --reference speaker.wav --mode keep
```

```python
from harmochrono import VoiceIsolator

iso = VoiceIsolator.from_pretrained("VoVanPhuc/HarmoChrono", preset="pro", variant="int8")
clean_48k, sr = iso.process_file("noisy.wav", "clean.wav")
```

---

## 🎧 Voice Isolator — Listen & Compare Inline (8 Unseen Official Samples)

Press Play directly below to compare **Raw** vs **DeepFilterNet3** (`2.1M` causal) vs **MossFormer2_SE_48K** (`55.3M` offline) vs **Inworld Offline 64M** vs **Inworld RT 58M** vs **`HarmoChrono Pro INT8`** (`pro/model_int8.onnx`, `27.6 MB`, stem-protected INT8):

| # | Level & Scenario | Raw Input | DeepFilterNet3 | MossFormer2 `48K` | Inworld Off `64M` | Inworld RT `58M` | **HarmoChrono Pro INT8** |
|---:|---|---|---|---|---|---|---|
| **1** | **L1 · Easy**<br>Room & Door *(DNS-2020)* | `2.64 / 2.71`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/raw.wav"></audio> | `3.10 / 3.91`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/deepfilternet3.wav"></audio> | `2.85 / 2.99`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/mossformer2_48k.wav"></audio> | `2.97 / 3.85`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/inworld_off_64m.wav"></audio> | `2.96 / 3.26`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/inworld_rt_58m.wav"></audio> | **`3.00 / 3.64`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/01_door_room/harmochrono_pro_int8.wav"></audio> |
| **2** | **L2 · Medium**<br>Mic & Breathing *(DNS-2020)* | `2.27 / 0.97`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/raw.wav"></audio> | `3.07 / 3.11`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/deepfilternet3.wav"></audio> | `3.07 / 2.67`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/mossformer2_48k.wav"></audio> | `2.41 / 2.13`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/inworld_off_64m.wav"></audio> | `2.82 / 1.20`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/inworld_rt_58m.wav"></audio> | **`2.96 / 3.03`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/02_mic_breathing/harmochrono_pro_int8.wav"></audio> |
| **3** | **L2 · Medium**<br>Baby Crying *(DNS-2020)* | `2.25 / 2.06`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/raw.wav"></audio> | `2.93 / 4.20`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/deepfilternet3.wav"></audio> | `3.05 / 4.05`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/mossformer2_48k.wav"></audio> | `2.40 / 2.26`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/inworld_off_64m.wav"></audio> | `2.70 / 2.93`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/inworld_rt_58m.wav"></audio> | **`2.67 / 3.00`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/03_baby_crying/harmochrono_pro_int8.wav"></audio> |
| **4** | **L2 · Medium**<br>Dog Barking *(DNS-2020)* | `2.24 / 2.73`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/raw.wav"></audio> | `2.86 / 3.24`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/deepfilternet3.wav"></audio> | `2.90 / 2.76`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/mossformer2_48k.wav"></audio> | `2.64 / 2.59`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/inworld_off_64m.wav"></audio> | `2.69 / 2.73`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/inworld_rt_58m.wav"></audio> | **`2.79 / 2.49`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/04_dog_barking/harmochrono_pro_int8.wav"></audio> |
| **5** | **L2 · Medium**<br>48 kHz Headset *(DNS5)* | `2.16 / 0.99`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/raw.wav"></audio> | `3.12 / 3.07`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/deepfilternet3.wav"></audio> | `3.01 / 2.87`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/mossformer2_48k.wav"></audio> | `3.03 / 2.65`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/inworld_off_64m.wav"></audio> | `3.08 / 2.64`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/inworld_rt_58m.wav"></audio> | **`3.06 / 3.09`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/05_headset_48k/harmochrono_pro_int8.wav"></audio> |
| **6** | **L3 · Hard**<br>48 kHz Speaker *(DNS5)* | `2.11 / 2.60`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/raw.wav"></audio> | `2.97 / 4.10`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/deepfilternet3.wav"></audio> | `3.15 / 3.22`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/mossformer2_48k.wav"></audio> | `2.85 / 3.14`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/inworld_off_64m.wav"></audio> | `3.10 / 3.34`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/inworld_rt_58m.wav"></audio> | **`3.09 / 3.76`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/06_speakerphone_48k/harmochrono_pro_int8.wav"></audio> |
| **7** | **L3 · Hard**<br>3-Talker Babble *(Libri)* | `1.72 / 1.61`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/raw.wav"></audio> | `1.92 / 2.84`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/deepfilternet3.wav"></audio> | `2.29 / 3.17`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/mossformer2_48k.wav"></audio> | `2.55 / 2.33`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/inworld_off_64m.wav"></audio> | `1.87 / 0.92`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/inworld_rt_58m.wav"></audio> | **`2.85 / 2.59`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/07_babble_3talker/harmochrono_pro_int8.wav"></audio> |
| **8** | **L4 · Extreme**<br>Siren + Babble *(DNS5)* | `1.23 / 1.71`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/raw.wav"></audio> | `2.60 / 3.47`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/deepfilternet3.wav"></audio> | `2.93 / 2.06`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/mossformer2_48k.wav"></audio> | `2.84 / 2.34`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/inworld_off_64m.wav"></audio> | `1.97 / 1.78`<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/inworld_rt_58m.wav"></audio> | **`3.11 / 2.53`**<br><audio controls preload="none" src="https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/samples/08_extreme_siren_babble/harmochrono_pro_int8.wav"></audio> |

*(Scores shown as `DNSMOS OVRL / NISQA MOS`.)*

---

## 🏆 Voice Isolator — 9-Model Open-Source Leaderboard (`8` Core Tracks · `1,653` Unseen Clips)

| Model | Mode / SR | Params / Size | DNS-2020 Real (`300`)<br>`OVRL / NISQA` | DNS5 Headset (`389`)<br>`OVRL / NISQA` | DNS5 Speaker (`364`)<br>`OVRL / NISQA` | Libri Babble (`100`)<br>**`WER ↓`** `/ OVRL` | Libri Noisy (`100`)<br>**`WER ↓`** `/ OVRL` | EARS Babble (`100`)<br>`OVRL / PESQ / SDR` | DNS Reverb (`150`)<br>`OVRL / NISQA` | DNS No-Reverb (`150`)<br>`OVRL / PESQ / SDR` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Offline* **Inworld Off `64M`** | Non-causal · 48k | `64.1M / 256 MB` | `3.089 / 3.587` | `3.149 / 3.756` | `3.066 / 3.579` | `30.02% / 2.73` | `7.43% / 3.29` | `2.23 / 1.33 / +3.4` | `3.120 / 3.769` | `3.389 / 3.38 / +20.2` |
| *Offline* **MossFormer2 `48K`** | Non-causal · 48k | `55.3M / 212 MB` | `3.007 / 3.377` | `3.057 / 3.443` | `2.963 / 3.229` | `32.12% / 2.87` | `9.19% / 3.10` | `2.49 / 1.34 / +2.1` | `2.218 / 2.524` | `3.268 / 2.97 / +18.6` |
| *Offline* **resemble-enhance** *(denoise)* | Non-causal · 44k | `10.8M / 20.5 MB` | `2.890 / 2.940` | `2.938 / 3.152` | `2.796 / 2.934` | `57.09% / 2.61` | `12.54% / 3.07` | `2.49 / 1.12 / -0.6` | `2.034 / 2.245` | `3.255 / 2.52 / +17.0` |
| *Causal* **GTCRN (`DNS3`)** | Streaming · 16k | `0.05M / 0.5 MB` | `2.738 / 2.952` | `2.824 / 3.067` | `2.681 / 2.805` | `66.69% / 2.36` | `18.44% / 2.55` | `1.97 / 1.13 / -1.3` | `2.398 / 2.559` | `3.043 / 2.24 / +14.8` |
| *Causal* **FastEnhancer-L `48k`** | Streaming · 48k | `1.15M / 4.4 MB` | `2.779 / 3.316` | `2.889 / 3.488` | `2.720 / 3.071` | `72.70% / 2.59` | **`7.32%`** `/ 3.12` | `2.40 / 1.18 / -1.4` | `1.690 / 1.433` | `3.262 / 2.45 / +18.5` |
| *Causal* **DeepFilterNet3** | Streaming · 48k | `2.13M / ~8.5 MB` | `2.941 / 3.466` | `2.965 / 3.423` | `2.846 / 3.229` | `64.59% / 2.53` | `15.89% / 2.98` | `2.27 / 1.12 / -5.4` | `2.514 / 2.809` | `3.252 / 2.43 / +15.6` |
| *Causal* **Inworld RT `58M`** | Streaming · 48k | `58.2M / 233 MB` | `3.007 / 3.404` | `3.020 / 3.510` | `2.945 / 3.350` | `57.09% / 2.34` | `10.16% / 3.12` | `2.00 / 1.21 / -2.0` | **`2.945 / 3.284`** | **`3.362 / 3.16 / +18.9`** |
| **Causal · `HarmoChrono Base` *(FP32)*** | **Streaming · 48k** | **`12.5M`** *(INT8 `15.5 MB`)* | `2.951 / 3.428` | `2.986 / 3.468` | `2.911 / 3.349` | **`44.89%`** `/ 2.72` | `9.65% / 2.97` | `2.39 / 1.31 / +3.5` | `2.546 / 2.683` | `3.266 / 2.78 / +17.1` |
| **Causal · `HarmoChrono Pro` *(FP32)*** 🏆 | **Streaming · 48k** | **`22.6M`** *(INT8 `27.6 MB`)* | **`2.999 / 3.459`** | **`3.000 / 3.473`** | **`2.925 / 3.334`** | `47.79%`‡ `/ 2.78` | `9.70% / 3.02` | **`2.40 / 1.34 / +3.4`** 🥇 | `2.643 / 2.584` *(PESQ `1.90`)* | `3.299 / 2.80 / +17.0` |

*Previous `v1.0` checkpoints remain pinned at [`revision="v1.0"`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/v1.0) and `v1.1` at [`1fabe72b`](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/1fabe72ba3c42d4ecbe53da322a9d230f681f2df).*

---

## 🙏 Acknowledgements

HarmoChrono's streaming band-split architecture and evaluation protocols build on open research from **BSRNN** (Yu et al.), **BS-RoFormer / Mel-Band-RoFormer** (Lu et al., Wang et al.), **Mamba / Structured State-Space Models** (Gu & Dao), **3D-Speaker CAM++** (Alibaba DAMO Academy, Apache-2.0), and the **Inworld Voice Isolator / VIBE** benchmark. Thanks to the maintainers of **DNS Challenge**, **MUSDB18-HQ**, **EARS**, **LibriSpeech**, **FLEURS**, **VIVOS**, **ONNX Runtime**, **LiveKit Agents**, and **Pipecat**.
