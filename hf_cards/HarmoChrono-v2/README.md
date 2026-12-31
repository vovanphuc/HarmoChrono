---
language:
- en
- vi
- multilingual
license: apache-2.0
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
- coreml
- webgpu
- audio
---

# HarmoChrono v2

Streaming audio models for noise removal, music separation and speaker selection. They run on a CPU, in the browser with WebGPU, and on Apple devices with Core ML. **The weights are released under Apache 2.0, for personal and commercial use.**

[Source code and SDK](https://github.com/vovanphuc/HarmoChrono) · [Python guide](https://github.com/vovanphuc/HarmoChrono/blob/main/docs/USAGE.md) · [Core ML guide](https://github.com/vovanphuc/HarmoChrono/tree/main/integrations/coreml)

## Models

| Preset | Task | Audio | Parameters | Delay | INT8 file |
|---|---|---|---:|---:|---:|
| `base` | Voice isolation | 48 kHz mono | 12.5M | 52.67 ms | 15.5 MB |
| `pro` | Voice isolation | 48 kHz mono | 22.6M | 52.67 ms | 27.6 MB |
| `base_16k` | Voice isolation | 16 kHz mono | 11.5M | 50 ms | 13.1 MB |
| `pro_16k` | Voice isolation | 16 kHz mono | 21.4M | 50 ms | 24.7 MB |
| `se_base_48k` | Speech enhancement | 48 kHz mono | 12.5M | 52.67 ms | 15.5 MB |
| `se_pro_48k` | Speech enhancement | 48 kHz mono | 22.6M | 52.67 ms | 26.5 MB |
| `sep_base_48k` | Vocals and backing music | 48 kHz stereo | 14.1M | 52.67 ms | 16.4 MB |
| `sep_pro_48k` | Vocals and backing music | 48 kHz stereo | 25.8M | 72.67 ms | 29.3 MB |
| `tse_16k` | Voice Lock: keep or mute one speaker | 16 kHz mono | 13.8M | 50 ms | 15.0 MB |
| `lite_16k` | Noise removal on one CPU thread, optional voice sample | 16 kHz mono | 3.2M | 32 ms | 4.0 MB |

The delay is the algorithmic delay of the 10 ms graphs. Browser graphs that process 8 frames per call add 70 ms.

Each folder holds the PyTorch weights (`model.pt`), except for `lite_16k`, and ONNX files in FP32 and INT8. Depending on the preset there are also FP16, INT4 and WebGPU graphs. `config.json` lists them. All presets except `lite_16k` have Core ML packages in `coreml/`.

## Quick start

```bash
python -m pip install --upgrade "harmochrono>=1.3.0"

harmochrono clean noisy.wav clean.wav --repo VoVanPhuc/HarmoChrono-v2 --model se_base_48k
harmochrono separate song.wav --output-dir stems --repo VoVanPhuc/HarmoChrono-v2 --model sep_base_48k
harmochrono lock meeting.wav output.wav --reference speaker.wav --mode keep --repo VoVanPhuc/HarmoChrono-v2
harmochrono clean mic.wav clean.wav --model lite_16k
```

```python
from harmochrono import MusicSeparator, VoiceIsolator, VoiceLock

REPO = "VoVanPhuc/HarmoChrono-v2"
voice = VoiceIsolator.from_pretrained(REPO, preset="base")
music = MusicSeparator.from_pretrained(REPO, preset="sep_base_48k")
lock = VoiceLock.from_pretrained(REPO, preset="tse_16k")

voice.process_file("noisy.wav", "clean.wav")
```

Without a repository the SDK loads the earlier weights for every preset except `lite_16k`. Pin `revision=` in production, because we plan to update the weights in this repository.

## Limits

- The voice isolation and speech enhancement models can leave breathing, crying babies, barking dogs and people talking in the background. In loud noise they can also damage words. Test them on your own recordings before you rely on them.
- Voice Lock needs about 10 seconds of clear speech from one person. It can still leak other voices or drop words of the enrolled speaker. Mute removes less in English than in Vietnamese. Do not use it to authenticate a speaker.
- Without a voice sample `lite_16k` removes noise, not other people. With a sample it can also mute its owner by mistake. [Results and limits](https://github.com/vovanphuc/HarmoChrono/blob/main/docs/BENCHMARKS.md#harmochrono-lite)
- The music models work best on a full mix. Very sparse songs and live recordings can leave traces of the voice in the backing track.

## License

[Apache 2.0](LICENSE) covers all HarmoChrono weights in this repository, including the ONNX and Core ML conversions. They were trained from scratch. The speaker encoder `speakers/campp_192.onnx` is [3D-Speaker CAM++](https://github.com/modelscope/3D-Speaker) from Alibaba, also under Apache 2.0.

The earlier weights at [VoVanPhuc/HarmoChrono](https://huggingface.co/VoVanPhuc/HarmoChrono) keep their own non-commercial license.
