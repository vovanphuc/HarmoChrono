<div align="center">

<img src="media-kit/web/mark.svg" width="78" height="78" alt="">

# HarmoChrono

**Clean speech, separate vocals from music, or keep one speaker in a conversation.**

[![Chrome Web Store](https://img.shields.io/badge/Chrome%20Web%20Store-HarmoChrono%20Studio-4285F4?logo=googlechrome&logoColor=white)](https://chromewebstore.google.com/detail/harmochrono-studio/dilhgkbapjljgpadfolobihahlikcnih)
[![Live Browser Demo](https://img.shields.io/badge/Live%20Demo-WebGPU%20%2F%20WASM%20Space-10b981?logo=huggingface)](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-HarmoChrono-f59e0b?logo=huggingface)](https://huggingface.co/VoVanPhuc/HarmoChrono)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![v2 Weights License](https://img.shields.io/badge/v2%20Weights-Apache%202.0-blue.svg)](WEIGHTS_LICENSE.md)
[![Earlier Weights License](https://img.shields.io/badge/Earlier%20Weights-CC--BY--NC--SA--4.0-orange.svg)](WEIGHTS_LICENSE.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)

**[Install Chrome Extension](https://chromewebstore.google.com/detail/harmochrono-studio/dilhgkbapjljgpadfolobihahlikcnih)** · **[Try Studio in your browser](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU)** · [Python quick start](#python-quick-start) · [Core ML for Apple devices](integrations/coreml/README.md) · [Benchmarks](docs/BENCHMARKS.md)

[![Play the 1:08 HarmoChrono Studio demo with Voice Clean, Voice Lock and Music Splitter.](media-kit/preview.png)](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@2207c399edbf818e5782fa1e91decdc3b2c8cbbb/media-kit/demo.mp4)

[Watch the 1:08 demo](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@2207c399edbf818e5782fa1e91decdc3b2c8cbbb/media-kit/demo.mp4) · [Samples](media-kit/README.md#hugging-face-samples)

</div>

## HarmoChrono Studio

Install **[HarmoChrono Studio on the Chrome Web Store](https://chromewebstore.google.com/detail/harmochrono-studio/dilhgkbapjljgpadfolobihahlikcnih)** ([extension docs & build from source](chrome_extension/README.md)) to process any playing tab, or open the [browser demo](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU) to hear **20 examples** and process your own files. Audio stays on your device. The browser demo and unpacked extension from this checkout download [v1.2 model weights](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/56cf885996d29225df2b32ec8c1c0933cf729915) on demand and run them locally with WebGPU or WebAssembly. The Chrome Web Store still serves Studio 1.1.0, which uses the earlier Voice Lock weights and processes the first 60 seconds of a file.

| Tool | What you can do | Audio |
|---|---|---|
| **Voice Clean** | Reduce background noise on calls or isolate speech for transcription. | 48 or 16 kHz mono |
| **Music Splitter** | Solo the vocals, play the backing track, or adjust both levels for karaoke. | 48 kHz stereo |
| **Voice Lock** | Give Studio a short voice sample to keep or mute that speaker during overlapping speech. | 16 kHz mono |

In Chrome, use **Hold to hear original** for an instant comparison or replay the last five seconds. In **Files**, process a song or recording of up to 10 minutes, compare tracks and export WAVs. The browser demo also supports microphone recordings.

## Python quick start

The [Python SDK](https://pypi.org/project/harmochrono/) runs all ten presets locally without PyTorch.

```bash
python -m pip install --upgrade "harmochrono>=1.3.0"
harmochrono clean noisy.wav clean.wav --model se_base_48k
harmochrono separate song.wav --output-dir stems/
harmochrono lock meeting.wav speaker.wav --reference voice.wav --mode keep
```

Use `harmochrono models` to list presets and `harmochrono bench --model sep_base_48k --device cpu` to measure your device.

### Weights for commercial use

[HarmoChrono v2](https://huggingface.co/VoVanPhuc/HarmoChrono-v2) holds weights for all ten presets under Apache 2.0. Add `--repo` to load them:

```bash
harmochrono separate song.wav --output-dir stems/ --repo VoVanPhuc/HarmoChrono-v2 --model sep_base_48k
```

In Python, pass the repository and the preset: `MusicSeparator.from_pretrained("VoVanPhuc/HarmoChrono-v2", preset="sep_base_48k")`. Without a repository the SDK loads the [earlier weights](https://huggingface.co/VoVanPhuc/HarmoChrono), which are for non-commercial use, for every preset except `lite_16k`. Read the [limits](https://huggingface.co/VoVanPhuc/HarmoChrono-v2#limits) before you use the v2 weights in a product.

### HarmoChrono Lite

`lite_16k` is a 4 MB model for microphones and computers without a GPU. It needs about 1 ms of one CPU thread per 10 ms of audio, or 4 ms in WebAssembly, and adds 32 ms of delay.

```bash
harmochrono clean mic.wav clean.wav --model lite_16k                          # remove noise
harmochrono clean mic.wav me.wav --model lite_16k --reference my_voice.wav    # keep only your voice
```

Without a voice sample it removes noise and keeps the people who are talking. With one it also removes the other voices. [Results and limits](docs/BENCHMARKS.md#harmochrono-lite)

For LiveKit Agents, install the [LiveKit plugin](https://pypi.org/project/livekit-plugins-harmochrono/) with `python -m pip install --upgrade "livekit-plugins-harmochrono>=1.2.0"`. It includes the SDK and supports speech enhancement and Voice Lock.

[Python examples](docs/USAGE.md#music-and-speaker-selection) · [Streaming API](docs/STREAMING.md) · [CLI and GPU examples](docs/USAGE.md) · [Pipecat](integrations/pipecat/harmochrono_filter.py) · [LiveKit Agents](integrations/livekit/livekit-plugins-harmochrono/README.md) · [Microphone example](examples/stream_microphone.py)

## Performance at a glance

| Task | Measured result | Test conditions |
|---|---|---|
| Voice isolation | **5.68 ms** median per 10 ms hop | Base 48 kHz, INT8, 4 CPU threads |
| Voice Clean | **0.651 RTF** · **7.15 ms** p95 per hop | 48 kHz, Chrome 144, RTX 3060, WebGPU FP32, 60 s |
| Music Splitter | **7.30 dB** vocals · **14.00 dB** backing | Base, median cSDR on 50 MUSDB18-HQ test songs |
| Voice Lock | **6.12 dB** Vietnamese · **7.68 dB** multilingual | Mean Keep and Mute SI-SDR on 226 ViMD and 328 MLS two-speaker mixtures |

For Voice Lock FP32 on CUDA with an older SDK, set `cuda_graph=False` to avoid incorrect audio on RTX 5090. See [Voice Lock validation](docs/BENCHMARKS.md#voice-lock) for the setup and limitations.

An RTF below 1 means processing keeps up with playback on average. Browser buffering adds latency. Check **Settings → Device → Benchmark** in the extension to test your hardware.

[Full results, latency and model comparisons](docs/BENCHMARKS.md) · [Chrome on Ubuntu](chrome_extension/README.md#chrome-on-ubuntu-runs-on-cpu)

## Architecture

![HarmoChrono Pro processes a microphone signal in five stages, from a 10 ms hop through frequency bands, temporal blocks and complex correction to 48 kHz audio.](media-kit/architecture.gif)

[Interactive diagram](media-kit/README.md#architecture) · [Inside the streaming model](docs/USAGE.md#architecture) · [Model source](harmochrono/modeling_torch.py)

## Licensing & Attribution

- [Apache 2.0](LICENSE) covers the source code, runtime and integrations.
- [Apache 2.0](LICENSE) also covers the weights at [HarmoChrono-v2](https://huggingface.co/VoVanPhuc/HarmoChrono-v2), for personal and commercial use.
- [CC BY-NC-SA 4.0](WEIGHTS_LICENSE.md) covers the weights at [HarmoChrono](https://huggingface.co/VoVanPhuc/HarmoChrono), which Studio and the browser demo use. See its [model card](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/56cf885996d29225df2b32ec8c1c0933cf729915) for the speaker encoder and individual artifacts.

<details>
<summary>Acknowledgements and citation</summary>

HarmoChrono's streaming band-split architecture and evaluation protocol build on ideas from the broader speech enhancement and sequence-modeling community, including **BSRNN** (Yu et al.), **BS-RoFormer** (Lu et al.), **Mamba / Structured State-Space Models** (Gu & Dao), and the **Inworld Voice Isolator** / VIBE benchmark. Thanks also to the maintainers of the **DNS Challenge**, **EARS**, **LibriSpeech**, **ONNX Runtime**, **LiveKit Agents**, and **Pipecat** ecosystems.

```bibtex
@misc{harmochrono2026,
  title  = {HarmoChrono: Compact 48 kHz Causal Voice Isolation via Multi-Pole X-SSM, Sparse Pyramid Attention, and Protected INT8 Quantization},
  author = {HarmoChrono Contributors},
  year   = {2026},
  url    = {https://github.com/vovanphuc/HarmoChrono}
}
```

</details>
