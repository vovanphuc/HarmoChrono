# HarmoChrono Python SDK v1.3.0

[Back to HarmoChrono](../README.md) · [Streaming API](STREAMING.md) · [Browser tools](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU)

## Installation

```bash
python -m pip install --upgrade "harmochrono>=1.3.0"
# Optional: NVIDIA CUDA / TensorRT acceleration (Ubuntu / Windows)
python -m pip install --upgrade "harmochrono[gpu]>=1.3.0"
harmochrono models
```

## Music and speaker selection

| Python API | CLI | Presets |
|---|---|---|
| `VoiceIsolator` | `clean` | `base`, `pro`, `base_16k`, `pro_16k`, `se_base_48k`, `se_pro_48k` |
| `LiteIsolator` | `clean` | `lite_16k` |
| `MusicSeparator` | `separate` | `sep_base_48k`, `sep_pro_48k` |
| `VoiceLock` | `lock` | `tse_16k` |

```bash
harmochrono clean street.wav clean.wav --model se_base_48k
harmochrono separate music.wav --output-dir stems --mix karaoke.wav --vocal-gain 0
harmochrono lock call.wav keep.wav --reference speaker.wav --mode keep
harmochrono lock call.wav mute.wav --reference speaker.wav --mode mute
harmochrono lock call.wav all.wav --mode neutral
harmochrono bench --model tse_16k --reference speaker.wav --device cpu --threads 4
```

```python
from harmochrono import MusicSeparator, VoiceLock

sep = MusicSeparator.from_pretrained("sep_base_48k", device="cpu")
sep.process_file("song.wav", vocals="vocals.wav", accompaniment="music.wav",
                 mix="practice.wav", vocal_gain=0.35, music_gain=1.0)

lock = VoiceLock.from_pretrained("tse_16k", device="cpu")
lock.enroll("speaker.wav")
lock.process_file_streaming("call.wav", "speaker_only.wav", mode="keep")
lock.process_file_streaming("call.wav", "others.wav", mode="mute")
lock.clear_enrollment()
```

Music separation expects channels-last audio. A mono input is duplicated. The two float WAV files retain the source rate and length. The backing track is the source minus the aligned vocals. The SDK keeps both stems unclipped so they sum to the original. Reduce gains before playback if the mix exceeds full scale.

Give Voice Lock about 10 seconds of clear speech from one person. With a short sample it removes more of that person by mistake: in 16 test sessions of 11 minutes, 15.2% of the speech was lost with 3 seconds, 14.3% with 6 and 10.6% with 10. The SDK accepts references between 0.25 and 30 seconds. It loads CAM++ on first audio enrollment and keeps the embedding in memory. For offline use, supply `VoiceLock.from_onnx("tse_16k/model_int8.onnx", encoder_path="speakers/campp_192.onnx")`. The CLI accepts `--onnx` and `--encoder` for the same files. A precomputed CAM++ vector can be set via `lock.set_embedding(vector)`. Neutral mode works without enrollment. The model can leak competing voices, particularly in reverberant rooms. Do not use it to authenticate a speaker.

`lite_16k` takes the same kind of voice sample, and works without one:

```python
from harmochrono import LiteIsolator

lite = LiteIsolator.from_pretrained("lite_16k", device="cpu", threads=1)
lite.process_file_streaming("mic.wav", "no_noise.wav")

lite.enroll("my_voice.wav")
lite.process_file_streaming("mic.wav", "only_me.wav")
lite.clear_enrollment()
```

For offline use, supply `LiteIsolator.from_onnx("lite_16k/model_int8.onnx", encoder_path="speakers/campp_192.onnx")` and keep `model_enroll.onnx` in the same folder. Neither extra file is needed without a voice sample. Lite raises quiet input by up to 24 dB for the network and lowers it again at the output, so the level of your recording does not change. See its [limits](BENCHMARKS.md#harmochrono-lite) before you rely on it to mute other people.

The presets load the [earlier weights](https://huggingface.co/VoVanPhuc/HarmoChrono) for non-commercial use, except for `lite_16k`. For the Apache 2.0 weights, pass the repository and the preset: `VoiceLock.from_pretrained("VoVanPhuc/HarmoChrono-v2", preset="tse_16k")` in Python, or `--repo VoVanPhuc/HarmoChrono-v2 --model tse_16k` on the CLI.

Use `revision=` in Python or `--revision` on the CLI to select a model snapshot. The loader uses the same snapshot for the config, audio graph and encoder. Supported variants depend on the preset. They include `int8`, `fp16`, `fp32`, `int4`, `int8_stem`, `webgpu_b4_fp16`, `webgpu_b4_fp32`, `webgpu_b8_fp16`, `webgpu_b8_fp32` and `block64_fp16`. The WebGPU names identify exported graphs. Python still uses its selected ONNX Runtime provider.

## Command line

```bash
# Auto-detects CPU (INT8) or NVIDIA CUDA (Block-64 FP16 + GPU IOBinding + CUDA Graphs)
harmochrono clean noisy.wav clean.wav

# Clean every recording in a folder. The model loads once, damaged files are reported and skipped
harmochrono clean recordings/ clean/

# Force NVIDIA CUDA or TensorRT FP16 on Ubuntu/Windows GPUs
harmochrono clean noisy.wav clean.wav --device cuda --variant block64_fp16
harmochrono clean noisy.wav clean.wav --device tensorrt --variant block64_fp16

# Choose native 16 kHz models for ASR / telephony / LiveKit (13.1 MB / 24.7 MB, ~35% fewer MACs)
harmochrono clean noisy.wav clean.wav --model base_16k --variant int8 --device cpu
harmochrono clean noisy.wav clean.wav --model pro_16k --variant int8 --device cpu

# Choose ultra-light Base 48 kHz model on CPU (15.5 MB, 5.68 ms / 10 ms hop)
harmochrono clean noisy.wav clean.wav --model base --variant int8 --device cpu

# Run 100% offline with a local .onnx file
harmochrono clean noisy.wav clean.wav --onnx path/to/model_int8.onnx

# Benchmark real-time 10 ms streaming or Block-64 throughput
harmochrono bench --model pro --variant int8 --device cpu --threads 4
harmochrono bench --model pro --variant block64_fp16 --device cuda
```

## Python

```python
import numpy as np
from harmochrono import VoiceIsolator, HOP_SAMPLES

# CPU real-time 10 ms streaming for voice isolation
iso = VoiceIsolator.from_pretrained("pro", variant="int8", device="cpu", threads=4)
clean_wav, sr = iso.process_file("noisy.wav", "clean.wav")

# Native 16 kHz preset for ASR / Voice Agents (zero 48k resampling overhead!)
iso16 = VoiceIsolator.from_pretrained("base_16k", variant="int8", device="cpu", threads=4)
info = iso16.process_file_streaming("long_call.wav", "clean_call.wav")

# NVIDIA GPU (Ubuntu / Windows): zero-copy on-GPU IOBinding + CUDA Graph replay!
gpu_iso = VoiceIsolator.from_pretrained("pro", variant="block64_fp16", device="cuda")
clean_wav, sr = gpu_iso.process_file("noisy.wav", "clean.wav")

# Real-time 10 ms causal streaming mode (480 float32 samples @ 48 kHz)
iso.reset()
frame_480 = np.zeros(HOP_SAMPLES, dtype=np.float32)
clean_frame_480 = iso.step_10ms(frame_480)
```

## Architecture

| Preset | Samples per 10 ms | FFT size | Bands | Blocks | Algorithmic delay |
|---|---:|---:|---:|---:|---:|
| Base · 48 kHz | 480 | 2,048 | 46 | 6 | 52.67 ms |
| Pro · 48 kHz | 480 | 2,048 | 46 | 8 | 52.67 ms |
| Base · 16 kHz | 160 | 640 | 30 | 6 | 50.00 ms |
| Pro · 16 kHz | 160 | 640 | 30 | 8 | 50.00 ms |
| Heavy SE Base / Pro | 480 | 2,048 | 46 | 6 / 8 | 52.67 ms |
| Music Base / Pro | 480 per channel | 2,048 | 46 | 6 / 8 | 52.67 / 72.67 ms |
| Voice Lock | 160 | 640 | 30 | 6 | 50.00 ms |
| Lite · 16 kHz | 160 | 512 | 24 | 5 | 32.00 ms |

<details>
<summary>How a frame moves through Pro at 48 kHz</summary>

1. **Input.** A periodic Hann window covers 2,048 samples and advances by 480. The STFT produces 1,025 complex frequency bins.
2. **Encoder.** The encoder groups bins into 46 nonuniform bands. Each band contributes a 384-dimensional representation per frame.
3. **Core.** Eight blocks combine temporal X-SSM, bidirectional frequency mixing (Bi-HSSD) and a SwiGLU feed-forward network. Blocks 3, 5 and 7 use grouped-query attention over 64, 160 and 256 frames respectively, counting from one.
4. **Decoder.** Narrow bands use full-rank projections. Wider bands use a 12-mode DCT basis. A complex mask and a bounded residual predict the correction with two frames of lookahead.
5. **Output.** The streaming SDK applies an inverse STFT and overlap-add to the correction, then mixes it with the aligned input. The 1,568 samples of window overlap and 960 samples of lookahead give 2,528 samples of algorithmic delay. Device buffering and compute time are additional.

</details>

[Interactive diagram](../media-kit/README.md#architecture) · [Model implementation](../harmochrono/modeling_torch.py)
