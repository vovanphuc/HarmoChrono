# HarmoChrono benchmarks

[Project overview](../README.md) · [Browser performance](#browser-performance) · [Music separation](#music-separation) · [Voice Lock](#voice-lock) · [Lite](#harmochrono-lite) · [CPU and memory](#cpu-and-memory) · [Audio comparisons](#audio-comparisons) · [Voice isolation](#voice-isolation) · [All 14 tracks](#all-14-tracks)

The browser tests measure processing speed. Unless a table says otherwise, the results belong to the [earlier weights](https://huggingface.co/VoVanPhuc/HarmoChrono), not to [HarmoChrono v2](https://huggingface.co/VoVanPhuc/HarmoChrono-v2). The quality tables use separate evaluations for voice isolation, music separation and speaker extraction. Higher SDR, PESQ, DNSMOS and NISQA scores are better. Lower word error rate (WER) and real-time factor (RTF) are better.

## Python SDK v1.2.0 streaming

Intel Core Ultra 9 285K on Linux, Python 3.12.3, ONNX Runtime 1.32.0 CPU, INT8, four intra-op threads, one inter-op thread. Each preset ran 100 warm-up hops, a reset and 6,000 timed calls to `step_10ms`. Audio was looped in memory from the Studio samples (baby crying, Mallory, Vietnamese overlap). These runs used [snapshot 7e4eb9a](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/7e4eb9ac9a3d1306b8dbe00a8eda789929dd2e9b). Timing excludes model loading, enrollment, device I/O and resampling.

| Preset | p50 ms | p95 ms | p99 ms | RTF | Calls over 10 ms |
|---|---:|---:|---:|---:|---:|
| `se_base_48k` | 5.360 | 5.531 | 5.636 | 0.5383 | 0 |
| `se_pro_48k` | 8.285 | 9.063 | 9.438 | 0.8468 | 0 |
| `sep_base_48k` | 5.780 | 5.917 | 5.984 | 0.5794 | 0 |
| `sep_pro_48k` | 8.905 | 9.021 | 9.097 | 0.8915 | 0 |
| `tse_16k` Keep | 5.400 | 5.529 | 5.619 | 0.5413 | 0 |

Use Base for live music if your audio pipeline also needs CPU time for other effects. Pro had less than 1 ms to spare at p99 in this run. The CLI reports the audio framing delay separately. Supply native-rate audio to reproduce the timing protocol, or omit `--input` for synthetic audio.

```bash
harmochrono bench --model sep_base_48k --input stereo48.wav --device cpu --threads 4 --warmup 100 --frames 6000
harmochrono bench --model tse_16k --reference voice.wav --input mix16.wav --device cpu --threads 4 --warmup 100 --frames 6000
```

## Browser performance

Chrome 144 on Linux, NVIDIA RTX 3060, WebGPU FP32. Each row covers 60 seconds of audio after warm-up. Times are in milliseconds. The p50, p95 and p99 columns divide block execution time by the number of 10 ms hops in each block. An overrun means a block took longer than its audio duration.

| Graph | Model delay | p50 / hop | p95 / hop | p99 / hop | RTF | Overruns |
|---|---:|---:|---:|---:|---:|---:|
| Voice Isolator 16 kHz B4 | 80 | 6.793 | 8.189 | 8.477 | 0.6912 | 0% |
| Voice Isolator 16 kHz B8 | 120 | 4.791 | 5.451 | 5.638 | 0.4835 | 0% |
| Voice Clean 48 kHz B8 | 122.67 | 6.451 | 7.152 | 7.676 | 0.651 | 0% |
| Music Splitter 48 kHz B8 | 122.67 | 7.563 | 8.221 | 9.363 | 0.766 | 0.67% |

B4 collects four hops and B8 collects eight. At 16 kHz, moving from B4 to B8 adds 40 ms of model delay and reduces the measured RTF. Model delay includes frame collection, STFT overlap and lookahead. Capture, computation, playout buffering and audio hardware add further latency. A mean RTF below 1 can still include late blocks.

[Raw runs](../chrome_extension/tests/p0_bench/p0_sustained_60s.json) · [Test setup](../chrome_extension/tests/p0_bench/P0_BENCHMARK_REPORT.md) · [Test your device](../chrome_extension/README.md#reading-live-performance)

The [Voice Lock integration test](../chrome_extension/tests/e2e/e2e_results.json) recorded 0.620 RTF, 5.98 ms median per hop and zero underruns over 19 processed blocks. This shorter run used B8 with a 120 ms algorithmic delay.

## Music separation

The [v1.2 model card](https://huggingface.co/VoVanPhuc/HarmoChrono/blob/ec6bfd3a121a8869eebb41ed5497626d6cca96ad/README.md) reports results on 50 held-out MUSDB18-HQ songs. Both columns for each stem are medians in dB. uSDR scores the whole song. cSDR uses museval with a 48,000-sample window and hop.

| Stereo graph | Vocal uSDR | Vocal cSDR | Backing uSDR | Backing cSDR |
|---|---:|---:|---:|---:|
| Base 48 kHz | 7.62 | 7.30 | 14.21 | 14.00 |
| Pro 48 kHz | 7.83 | 7.41 | 14.15 | 14.10 |

The largest reported sample error after adding the two stems back together was `6 × 10⁻⁸`. This measures reconstruction of the original mix. cSDR and uSDR measure how well the model separated the sources.

## Voice Lock

The [updated Voice Lock weights](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/56cf885996d29225df2b32ec8c1c0933cf729915/tse_16k) retain the same paths and CAM++ encoder. We compared checkpoint outputs on the same two-speaker mixtures. Scores average Keep and Mute SI-SDR. The ViMD result weights the three regions equally. The Multilingual LibriSpeech (MLS) result weights the seven languages equally.

| Test set | Pairs | Previous | Updated |
|---|---:|---:|---:|
| ViMD Vietnamese | 226 | 3.44 dB | 6.12 dB |
| MLS | 328 | 4.77 dB | 7.68 dB |

Use a separate utterance for enrollment. Results can vary with the speaker and recording conditions. Japanese and French declined on FLEURS. Some three-speaker mixes and solo speech also regressed.

In two 60-second Keep tests on the Core Ultra 9 with four CPU threads, INT8 took 6.21 and 6.24 ms on average per 10 ms hop. Across both runs, 19 of 12,000 calls exceeded 10 ms. In a separate Chrome 144 headless Vulkan test on RTX 3060, WebGPU B8 FP32 had a real-time factor of 0.574 and no calls over 80 ms in 750 blocks. Measurements exclude enrollment and device buffers.

With ONNX Runtime 1.23.2 on RTX 5090, CUDA Graph replay distorted audio from both generations of Voice Lock FP32 weights. The source SDK disables replay and TF32 for the two standard Voice Lock FP32 filenames on CUDA. On older SDKs, use `cuda_graph=False` for FP32. CUDA FP16 retained graph replay in these tests.

### Earlier development results

The [v1.2 speaker extraction evaluation](https://huggingface.co/VoVanPhuc/HarmoChrono/blob/ec6bfd3a121a8869eebb41ed5497626d6cca96ad/README.md) used speaker-disjoint development mixtures with two voices at 0 dB. Keep scores the enrolled voice. Mute scores the other voice after suppressing the enrolled speaker.

| Development set | Keep SI-SDR | Mute SI-SDR |
|---|---:|---:|
| English, 12 pairs | 8.82 dB | 8.65 dB |
| Vietnamese, 12 pairs | 6.83 dB | 6.24 dB |
| Vietnamese, 16 similar same-gender pairs | 3.36 dB | 2.29 dB |
| Multilingual, 15 FLEURS languages | 4.45 dB | 3.53 dB |

These small development sets show how results vary with speaker similarity. The Vietnamese Keep score fell from 6.83 dB to 3.36 dB on the harder pairs.

## HarmoChrono Lite

`lite_16k` is part of [HarmoChrono v2](https://huggingface.co/VoVanPhuc/HarmoChrono-v2). It has 3.2 million parameters in a 3.96 MB INT8 file. On an Intel Core i5-11400F, one thread takes 0.95 ms per 10 ms hop in ONNX Runtime. ONNX Runtime Web 1.22 in WebAssembly takes 3.7 ms, 4.4 ms at p99. The algorithmic delay is 32 ms.

The table uses the DNS Challenge 2020 synthetic test set, 150 clips without and 150 with reverberation. Every system heard the same 16 kHz files. "Lost" is the share of 100 ms speech blocks that come out more than 12 dB too quiet or replaced by something else.

| System | SI-SDR | PESQ | STOI | Lost | SI-SDR, reverb | PESQ, reverb | STOI, reverb | Lost, reverb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Noisy input | 9.23 dB | 1.58 | 91.5 | 0.0% | 9.19 dB | 1.82 | 86.6 | 0.0% |
| GTCRN (DNS3 checkpoint) | 14.84 dB | 2.26 | 93.4 | 1.3% | 12.69 dB | 2.19 | 89.5 | 4.1% |
| DeepFilterNet3 | 15.37 dB | 2.38 | 95.0 | 2.9% | 8.22 dB | 1.92 | 84.8 | 20.2% |
| `lite_16k` INT8 | 16.13 dB | 2.43 | 96.1 | 0.3% | 10.52 dB | 2.16 | 88.3 | 0.7% |

The reference of the reverberant half includes the room, so models that also remove reverberation score lower there. An early Lite model removed people who sat far from the microphone. The reverberant half showed it, and every later model was trained with distant speakers, so read those columns as development results. The noise of 26 of the 300 files was also in our training collection at an early stage. Without these files the scores of Lite change by at most 0.13 dB.

Know these limits before you use it:

- Without a voice sample Lite removes noise, not people. Speech from others stays, mostly unchanged, while you are silent.
- With a four-second voice sample it can also mute its owner. In ten 11-minute sessions it dropped 1.5% of the enrolled speaker's speech. Nine speakers lost at most 1.3%, the other one 7.6%. Test it with your own voice.
- For two people close to the same microphone, use Voice Lock. It separates the voices better.
- Input quieter than -28 dBFS is raised by up to 24 dB for the network and lowered again at the output.

## CPU and memory

The tables below preserve the [voice isolation evaluation](https://github.com/vovanphuc/HarmoChrono/blob/bcbfb06630728f9bc291221e52b540e7e8dfeffb/README.md) for the original Base and Pro presets. CPU timing uses four threads unless marked otherwise. The column for 1,053 recordings combines DNS-2020 Real (300), DNS5 Headset (389) and DNS5 Speakerphone (364). That column mixes devices, so use the per-hop column for CPU comparisons.

| Model | Mode / SR | Params | Serving Size | Streaming State RAM | CPU 4t (`10 ms` / hop) | CPU 4t (`3.0s` audio) | `1,053` Real Clips Time | Real-Time Streaming on CPU? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Inworld Offline `64M`** | Offline · `48 kHz` | `64.05M` | `256.26 MB` *(FP32)* | N/A *(non-causal)* | — | — | `984.8 s` *(GPU)* | ❌ Offline only |
| **MossFormer2_SE_48K** *(Alibaba)* | Offline · `48 kHz` | `55.26M` | `212.0 MB` *(FP32)* | N/A *(non-causal)* | N/A *(whole-file)* | `0.23 s` *(`RTF 0.08`‡)* | `54.1 s` *(GPU)* | ❌ Offline only |
| **resemble-enhance** *(denoise)* | Offline · `44.1 kHz` | `10.75M` | `20.5 MB` *(`681 MB` ckpt)* | N/A *(non-causal)* | N/A *(whole-file)* | `0.38 s` *(`RTF 0.13`‡)* | `119.9 s` *(GPU)* | ❌ Offline only |
| **Inworld RT `58M`** | Causal · `48 kHz` | `58.18M` | `232.78 MB` *(FP32)* | `914.4 MB` *(FP32)* | `~23.11 ms` *(`RTF 2.31`†)* | `6.93 s` | `578.2 s` *(GPU)* | ❌ `2.31×` slower |
| **GTCRN (`DNS3`)** | Causal · `16 kHz` | `0.048M` | `0.52 MB` *(ONNX)* | `< 0.5 MB` | `< 0.1 ms` | `0.021 s` (`RTF 0.007`) | `10.6 s` *(GPU)* | ✅ Ultra-light *(basic denoiser)* |
| **FastEnhancer-L `48k`** | Causal · `48 kHz` | `1.15M` | `4.40 MB` *(ONNX)* | `~0.2 MB` | `1.43 ms` *(4.17ms hop)* | `1.03 s` (`RTF 0.34`) | `45.5 s` *(GPU)* | ✅ Ultra-light *(basic denoiser)* |
| **DeepFilterNet3** | Causal · `48 kHz` | `2.13M` | `~8.5 MB` *(`35 MB` CLI)* | `< 2 MB` | `~1.5 ms` | `0.45 s` (`RTF 0.15`) | `187.6 s` *(8t CPU)* | ✅ Ultra-light *(basic denoiser)* |
| **`HarmoChrono Base 16k` (`base_16k/model_int8.onnx`)** | **Causal · `16 kHz`** | **`11.48M`** | **`13.14 MB`** | **`6.52 MB`** FP32 / **`3.26 MB`** FP16 | **~`35%` fewer MACs** (`50.0 ms` delay) | **~`1.4 s`** | **Native ASR** | ✅ **Lightest Voice Isolator** |
| **`HarmoChrono Pro 16k` (`pro_16k/model_int8.onnx`)** | **Causal · `16 kHz`** | **`21.41M`** | **`24.68 MB`** | **`16.08 MB`** FP32 / **`8.04 MB`** FP16 | **~`35%` fewer MACs** (`50.0 ms` delay) | **~`1.9 s`** | **Native ASR** | ✅ **ASR-Native Pro Isolator** |
| **`HarmoChrono Base` (`base/model_int8.onnx`)** | **Causal · `48 kHz`** | **`12.46M`** | **`15.52 MB`** | **`10.03 MB`** FP32 / **`5.01 MB`** FP16 | **`5.68 ms` p50** (`RTF 0.57`) | **`1.75 s`** *(`3.97×`↑ vs RT58)* | **`301.1 s`** *(GPU)* | ✅ **Real-time Voice Isolator** |
| **`HarmoChrono Pro` (`pro/model_int8.onnx`)** | **Causal · `48 kHz`** | **`22.60M`** | **`27.56 MB`** *(stem-protected)* | **`24.68 MB`** FP32 / **`12.34 MB`** FP16 | **`~9 ms` p50** (`RTF ~0.9`) | **`~2.8 s`** *(`2.5×`↑ vs RT58)* | **`356.7 s`** *(GPU)* | ✅ **Real-time Voice Isolator** |
| **`HarmoChrono Pro` (`pro/model.onnx`)** | Causal · `48 kHz` | `22.60M` | `91.47 MB` *(FP32)* | `24.68 MB` FP32 | `11.73 ms` p50 (`RTF 1.18`) | `3.62 s` | `356.7 s` *(GPU)* | ⚠️ GPU / 6t+ CPU |

† Inworld RT uses three-second batches. Its per-hop value is an estimate from that timing. ‡ The two offline models process whole files. Their throughput does not establish streaming latency. Streaming state memory excludes weights and other runtime allocations.

## Audio comparisons

Each row links to the original clip and five outputs. The scores are DNSMOS overall quality and NISQA, in that order. HarmoChrono uses the 48 kHz Pro INT8 graph. [Listen in the browser](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU).

| # | Level & Scenario | Raw (`OVR/NQ`) | DeepFilterNet3 | MossFormer2 `48K` | Inworld Off `64M` | Inworld RT `58M` | **HarmoChrono Pro INT8** | Audio Files (`48` WAVs) |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **1** | **L1 · Easy** — Room & Door Noise *(DNS-2020)* | `2.64 / 2.71` | `3.10 / 3.91` | `2.85 / 2.99` | `2.97 / 3.85` | `2.96 / 3.26` | **`3.00 / 3.64`** | [Raw](../samples/01_door_room/raw.wav) · [DF3](../samples/01_door_room/deepfilternet3.wav) · [Moss2](../samples/01_door_room/mossformer2_48k.wav) · [Off64](../samples/01_door_room/inworld_off_64m.wav) · [RT58](../samples/01_door_room/inworld_rt_58m.wav) · **[Pro INT8](../samples/01_door_room/harmochrono_pro_int8.wav)** |
| **2** | **L2 · Medium** — Heavy Mic & Breathing *(DNS-2020)* | `2.27 / 0.97` | `3.07 / 3.11` | `3.07 / 2.67` | `2.41 / 2.13` | `2.82 / 1.20` | **`2.96 / 3.03`** | [Raw](../samples/02_mic_breathing/raw.wav) · [DF3](../samples/02_mic_breathing/deepfilternet3.wav) · [Moss2](../samples/02_mic_breathing/mossformer2_48k.wav) · [Off64](../samples/02_mic_breathing/inworld_off_64m.wav) · [RT58](../samples/02_mic_breathing/inworld_rt_58m.wav) · **[Pro INT8](../samples/02_mic_breathing/harmochrono_pro_int8.wav)** |
| **3** | **L2 · Medium** — Baby Crying *(DNS-2020)* | `2.25 / 2.06` | `2.93 / 4.20` | `3.05 / 4.05` | `2.40 / 2.26` | `2.70 / 2.93` | **`2.67 / 3.00`** | [Raw](../samples/03_baby_crying/raw.wav) · [DF3](../samples/03_baby_crying/deepfilternet3.wav) · [Moss2](../samples/03_baby_crying/mossformer2_48k.wav) · [Off64](../samples/03_baby_crying/inworld_off_64m.wav) · [RT58](../samples/03_baby_crying/inworld_rt_58m.wav) · **[Pro INT8](../samples/03_baby_crying/harmochrono_pro_int8.wav)** |
| **4** | **L2 · Medium** — Loud Dog Barking *(DNS-2020)* | `2.24 / 2.73` | `2.86 / 3.24` | `2.90 / 2.76` | `2.64 / 2.59` | `2.69 / 2.73` | **`2.79 / 2.49`** | [Raw](../samples/04_dog_barking/raw.wav) · [DF3](../samples/04_dog_barking/deepfilternet3.wav) · [Moss2](../samples/04_dog_barking/mossformer2_48k.wav) · [Off64](../samples/04_dog_barking/inworld_off_64m.wav) · [RT58](../samples/04_dog_barking/inworld_rt_58m.wav) · **[Pro INT8](../samples/04_dog_barking/harmochrono_pro_int8.wav)** |
| **5** | **L2 · Medium** — 48 kHz Headset Call *(DNS5)* | `2.16 / 0.99` | `3.12 / 3.07` | `3.01 / 2.87` | `3.03 / 2.65` | `3.08 / 2.64` | **`3.06 / 3.09`** | [Raw](../samples/05_headset_48k/raw.wav) · [DF3](../samples/05_headset_48k/deepfilternet3.wav) · [Moss2](../samples/05_headset_48k/mossformer2_48k.wav) · [Off64](../samples/05_headset_48k/inworld_off_64m.wav) · [RT58](../samples/05_headset_48k/inworld_rt_58m.wav) · **[Pro INT8](../samples/05_headset_48k/harmochrono_pro_int8.wav)** |
| **6** | **L3 · Hard** — 48 kHz Speakerphone *(DNS5)* | `2.11 / 2.60` | `2.97 / 4.10` | `3.15 / 3.22` | `2.85 / 3.14` | `3.10 / 3.34` | **`3.09 / 3.76`** | [Raw](../samples/06_speakerphone_48k/raw.wav) · [DF3](../samples/06_speakerphone_48k/deepfilternet3.wav) · [Moss2](../samples/06_speakerphone_48k/mossformer2_48k.wav) · [Off64](../samples/06_speakerphone_48k/inworld_off_64m.wav) · [RT58](../samples/06_speakerphone_48k/inworld_rt_58m.wav) · **[Pro INT8](../samples/06_speakerphone_48k/harmochrono_pro_int8.wav)** |
| **7** | **L3 · Hard** — 3-Talker Babble `+2 dB` *(Libri)* | `1.72 / 1.61` | `1.92 / 2.84` | `2.29 / 3.17` | `2.55 / 2.33` | `1.87 / 0.92` | **`2.85 / 2.59`** | [Raw](../samples/07_babble_3talker/raw.wav) · [DF3](../samples/07_babble_3talker/deepfilternet3.wav) · [Moss2](../samples/07_babble_3talker/mossformer2_48k.wav) · [Off64](../samples/07_babble_3talker/inworld_off_64m.wav) · [RT58](../samples/07_babble_3talker/inworld_rt_58m.wav) · **[Pro INT8](../samples/07_babble_3talker/harmochrono_pro_int8.wav)** |
| **8** | **L4 · Extreme** — Siren + Multi-Talker *(DNS5)* | `1.23 / 1.71` | `2.60 / 3.47` | `2.93 / 2.06` | `2.84 / 2.34` | `1.97 / 1.78` | **`3.11 / 2.53`** | [Raw](../samples/08_extreme_siren_babble/raw.wav) · [DF3](../samples/08_extreme_siren_babble/deepfilternet3.wav) · [Moss2](../samples/08_extreme_siren_babble/mossformer2_48k.wav) · [Off64](../samples/08_extreme_siren_babble/inworld_off_64m.wav) · [RT58](../samples/08_extreme_siren_babble/inworld_rt_58m.wav) · **[Pro INT8](../samples/08_extreme_siren_babble/harmochrono_pro_int8.wav)** |

## Voice isolation

Eight tracks cover 1,653 clips. The HarmoChrono rows here and in the paired comparison use FP32. OVRL is the DNSMOS overall score. SDR is in dB. Use the paired table for the individual track values.

| Model | Mode / SR | Params / Size | DNS-2020 Real (`300`)<br>`OVRL / NISQA` | DNS5 Headset (`389`)<br>`OVRL / NISQA` | DNS5 Speaker (`364`)<br>`OVRL / NISQA` | Libri Babble (`100`)<br>**`WER ↓`** `/ OVRL` | Libri Noisy (`100`)<br>**`WER ↓`** `/ OVRL` | EARS Babble (`100`)<br>`OVRL / PESQ / SDR` | DNS Reverb (`150`)<br>`OVRL / NISQA` | DNS No-Reverb (`150`)<br>`OVRL / PESQ / SDR` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Offline* **Inworld Off `64M`** | Non-causal · 48k | `64.1M / 256 MB` | `3.089 / 3.587` | `3.149 / 3.756` | `3.066 / 3.579` | `30.02% / 2.73` | `7.43% / 3.29` | `2.23 / 1.33 / +3.4` | `3.120 / 3.769` | `3.389 / 3.38 / +20.2` |
| *Offline* **MossFormer2 `48K`** | Non-causal · 48k | `55.3M / 212 MB` | `3.007 / 3.377` | `3.057 / 3.443` | `2.963 / 3.229` | `32.12% / 2.87` | `9.19% / 3.10` | `2.49 / 1.34 / +2.1` | `2.218 / 2.524`† | `3.268 / 2.97 / +18.6` |
| *Offline* **resemble-enhance** *(denoise)* | Non-causal · 44k | `10.8M / 20.5 MB` | `2.890 / 2.940` | `2.938 / 3.152` | `2.796 / 2.934` | `57.09% / 2.61` | `12.54% / 3.07` | `2.49 / 1.12 / -0.6` | `2.034 / 2.245`† | `3.255 / 2.52 / +17.0` |
| *Causal* **GTCRN (`DNS3`)** | Streaming · 16k | `0.05M / 0.5 MB` | `2.738 / 2.952` | `2.824 / 3.067` | `2.681 / 2.805` | `66.69% / 2.36` | `18.44% / 2.55` | `1.97 / 1.13 / -1.3` | `2.398 / 2.559`† | `3.043 / 2.24 / +14.8` |
| *Causal* **FastEnhancer-L `48k`** | Streaming · 48k | `1.15M / 4.4 MB` | `2.779 / 3.316` | `2.889 / 3.488` | `2.720 / 3.071` | `72.70% / 2.59` | **`7.32%`** `/ 3.12` | `2.40 / 1.18 / -1.4` | `1.690 / 1.433`§ | `3.262 / 2.45 / +18.5` |
| *Causal* **DeepFilterNet3** | Streaming · 48k | `2.13M / ~8.5 MB` | `2.941 / 3.466` | `2.965 / 3.423` | `2.846 / 3.229` | `64.59% / 2.53` | `15.89% / 2.98` | `2.27 / 1.12 / -5.4` | `2.514 / 2.809`† | `3.252 / 2.43 / +15.6` |
| *Causal* **Inworld RT `58M`** | Streaming · 48k | `58.2M / 233 MB` | `3.007 / 3.404` | `3.020 / 3.510` | `2.945 / 3.350` | `57.09% / 2.34` | `10.16% / 3.12` | `2.00 / 1.21 / -2.0` | **`2.945 / 3.284`** | **`3.362 / 3.15 / +18.9`** |
| **Causal · `HarmoChrono Base` *(FP32)*** | **Streaming · 48k** | **`12.5M`** *(FP32 `50.7 MB` / INT8 `15.5 MB`)* | `2.951 / 3.428` | `2.986 / 3.468` | `2.911 / 3.349` | **`44.89%`** `/ 2.72` | `9.65% / 2.97` | `2.39 / 1.31 / +3.5` | `2.546 / 2.683` | `3.266 / 2.78 / +17.1` |
| **Causal · `HarmoChrono Pro` *(FP32)*** | **Streaming · 48k** | **`22.6M`** *(FP32 `91.5 MB` / INT8 `27.6 MB`)* | **`2.999 / 3.459`** | **`3.000 / 3.473`** | **`2.925 / 3.334`** | `47.79%`‡ `/ 2.78` | `9.70% / 3.02` | **`2.40 / 1.34 / +3.4`** | `2.643 / 2.584` *(PESQ `1.90`!)* | `3.299 / 2.80 / +17.0` |

† Residual room echo affects the reverb set. § FastEnhancer-L had 71.6% speech deletion on this track. ‡ The full Pro babble WER includes a Whisper repetition loop. Excluding that clip yields 41.88%, but the tables retain the complete set.

The native 16 kHz models scored 46.25% (Base) and 54.43% (Pro) WER on LibriSpeech Babble, and 12.88% and 10.84% on LibriSpeech Noisy. The original [v1.0 voice isolation checkpoints](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/v1.0) remain available for comparison.

## All 14 tracks

The paired evaluation covers 2,253 clips. The evaluation excluded VoiceBank+DEMAND because of VCTK speaker overlap with DNS5, and excluded MUSAN from the test tracks. The final column compares HarmoChrono Pro with Inworld RT. WER differences are percentage points (pp).

<!-- BENCHMARK_TABLE_START -->
| Official Zero-Leak Track (`N`) | Primary Metrics | Inworld Off `64M` *(non-causal)* | Inworld RT `58M` *(causal)* | **HarmoChrono Base (`12.5M`)** | **HarmoChrono Pro (`22.6M`)** | Pro vs RT 58M |
|---|---|---:|---:|---:|---:|---|
| **DNS-2020 Real Recordings (Blind)** (`300`) | OVRL / NISQA / Pause | 3.089 / 3.587 / -41.4 | 3.007 / 3.404 / -40.9 | 2.951 / 3.428 / -40.1 | **2.999 / 3.459 / -40.5** | `-0.008` OVR · **`+0.055` NISQA** |
| **DNS5 48 kHz Blind · Headset** (`389`) | OVRL / NISQA / Pause | 3.149 / 3.756 / -30.4 | 3.020 / 3.510 / -28.7 | 2.986 / 3.468 / -29.0 | **3.000 / 3.473 / -28.8** | `-0.020` OVR · `-0.037` NISQA |
| **DNS5 48 kHz Blind · Speakerphone** (`364`) | OVRL / NISQA / Pause | 3.066 / 3.579 / -32.3 | 2.945 / 3.350 / -31.0 | 2.911 / 3.349 / -30.8 | **2.925 / 3.334 / -30.7** | `-0.020` OVR · `-0.016` NISQA |
| **LibriSpeech Babble `+2 dB` (WER)** (`100`) | Corpus WER (↓) / OVRL / SDR | 30.02% / 2.732 / +6.3 | 57.09% / 2.342 / -1.5 | **44.89% / 2.717 / +4.4** | **47.79%‡ / 2.775 / +4.1** | **`−9.30 pp` WER · `+5.60 dB`** |
| **LibriSpeech Noisy `0 dB` (WER)** (`100`) | Corpus WER (↓) / OVRL / SDR | 7.43% / 3.292 / +14.1 | 10.16% / 3.120 / +11.8 | **9.65% / 2.969 / +12.6** | **9.70% / 3.017 / +12.6** | **`−0.46 pp` WER · `+0.80 dB`** |
| **LibriSpeech Clean (WER)** (`100`) | Corpus WER (↓) / OVRL / SDR | 3.75% / 3.328 / +33.8 | 3.63% / 3.312 / +31.4 | **3.58% / 3.280 / +34.3** | 4.26% / 3.304 / +31.1 | `+0.63 pp` WER · `-0.30 dB` |
| **EARS 48 kHz · Babble `0 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 2.234 / 2.564 / 1.33 / +3.4 | 1.997 / 2.025 / 1.21 / -2.0 | 2.389 / 2.844 / 1.31 / +3.5 | **2.396 / 2.826 / 1.34 / +3.4** | **`+0.399` OVR · `+5.40 dB` SDR** |
| **EARS 48 kHz · Clean Transparency** (`100`) | OVRL / NISQA / PESQ / SDR | 3.005 / 4.378 / 4.57 / +53.3 | 3.005 / 4.369 / 4.59 / +49.9 | 3.007 / 4.353 / 4.62 / +39.6 | **3.007 / 4.351 / 4.62 / +37.6** | **`+0.002` OVR · `STOI 1.000`** |
| **EARS 48 kHz · Room Reverb** (`100`) | OVRL / NISQA / PESQ / SDR | 2.969 / 3.999 / 2.25 / -5.4 | 2.848 / 3.655 / 1.90 / -6.4 | 2.411 / 3.274 / 1.76 / -5.6 | **2.430 / 3.249 / 1.82 / -5.3** | `-0.418` OVR · **`+1.10 dB` SDR** |
| **EARS 48 kHz · Stationary `-5 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 3.015 / 3.908 / 1.99 / +9.5 | 2.946 / 3.844 / 1.79 / +8.9 | 2.679 / 3.073 / 1.67 / +8.0 | **2.723 / 3.071 / 1.79 / +7.9** | `-0.223` OVR · **`PESQ tied`** |
| **EARS 48 kHz · Ambience `-5 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 2.954 / 4.149 / 2.00 / +4.9 | 2.809 / 3.715 / 1.84 / +5.8 | 2.572 / 3.383 / 1.87 / +7.2 | **2.580 / 3.345 / 1.87 / +7.2** | `-0.229` OVR · **`+1.40 dB` SDR** |
| **EARS 48 kHz · Events `0 dB`** (`100`) | OVRL / NISQA / PESQ / SDR | 3.010 / 4.301 / 3.07 / +16.0 | 2.959 / 4.171 / 2.78 / +14.3 | 2.838 / 3.825 / 2.60 / +13.4 | **2.848 / 3.886 / 2.61 / +12.8** | `-0.111` OVR · `-1.50 dB` SDR |
| **DNS-2020 Synthetic · No Reverb** (`150`) | OVRL / NISQA / PESQ / SDR | 3.389 / 4.649 / 3.38 / +20.2 | 3.362 / 4.594 / 3.15 / +18.9 | 3.266 / 4.272 / 2.78 / +17.1 | **3.299 / 4.294 / 2.80 / +17.0** | `-0.063` OVR · `Del 0.1%` |
| **DNS-2020 Synthetic · With Reverb** (`150`) | OVRL / NISQA / PESQ / SDR | 3.120 / 3.769 / 1.27 / -10.0 | 2.945 / 3.284 / 1.29 / -8.0 | 2.546 / 2.683 / 1.86 / +5.9 | **2.643 / 2.584 / 1.90 / +5.2** | **`+0.61` PESQ · `+13.2 dB` SDR** |
<!-- BENCHMARK_TABLE_END -->

On LibriSpeech Babble, Base reached 44.89% WER and Pro reached 47.79%. On DNS-2020 with reverb, Pro had higher SDR than Inworld RT (+5.2 vs −8.0 dB) and lower DNSMOS overall quality (2.643 vs 2.945). The metrics capture different properties of the audio.
