# `livekit-plugins-harmochrono`

Self-hosted **48 kHz real-time Voice Isolation & Background Voice Cancellation (BVC)** plugin for [LiveKit Agents](https://github.com/livekit/agents), powered by **[HarmoChrono](https://github.com/vovanphuc/HarmoChrono)**.

Drop-in replacement for cloud-only noise cancellation (`livekit-plugins-noise-cancellation`) — runs **100% locally on CPU (`5.68–8.81 ms` per 10 ms frame, zero PyTorch)** or **NVIDIA CUDA (`IOBinding` + CUDA Graphs)**, suppressing both background noise and competing human speakers (babble) before VAD / Turn Detection / STT.

## Installation

```bash
# CPU (Linux / macOS / Windows — <9 ms real-time on 4 CPU threads)
pip install livekit-plugins-harmochrono

# Optional: NVIDIA GPU acceleration (CUDA IOBinding + CUDA Graphs)
pip install "livekit-plugins-harmochrono[gpu]"

# Optional: scipy polyphase resampling (for 16 kHz / 24 kHz LiveKit rooms)
pip install "livekit-plugins-harmochrono[resample]"
```

## Quick Start (LiveKit Agents)

```python
from livekit.agents import AgentSession, room_io
from livekit.plugins import harmochrono

await session.start(
    agent=my_agent,
    room=ctx.room,
    room_input_options=room_io.RoomInputOptions(
        # Drop-in self-hosted BVC (Pro 22.6M INT8, 8.81 ms CPU, 24.7 MB state RAM)
        noise_cancellation=harmochrono.BVC(),
    ),
)
```

### Presets & Options

```python
# Ultra-light Base model (12.5M, 15.5 MB INT8, 5.68 ms CPU, 10.0 MB state RAM)
nc = harmochrono.BVC(model="base", variant="int8", threads=4)

# NVIDIA GPU (Ubuntu / Windows): FP16 + zero-copy VRAM IOBinding + CUDA Graphs
nc = harmochrono.BVC(model="pro", variant="fp16", device="cuda")

# 100% offline with a local ONNX file
nc = harmochrono.BVC(onnx_path="/path/to/pro/model_int8.onnx", threads=4)

# Toggle bypass live at runtime
nc.enabled = False
```

## Highlights

- **Strict `livekit.rtc.FrameProcessor[rtc.AudioFrame]` implementation:** Native 1-in-1-out frame processing for `8 / 16 / 24 / 48 kHz`, mono or stereo, any frame size (`10 / 20 / 50 ms`).
- **True Background Voice Cancellation (Babble + Noise + Reverb):** Cuts competing-speaker LibriSpeech Babble WER to `34.51%` while preserving fullband 48 kHz speech clarity.
- **Zero Cloud Lock-In:** Works identically on self-hosted LiveKit servers and LiveKit Cloud.

## Licenses

- Plugin & runtime code: **Apache-2.0**
- Pretrained HarmoChrono weights (`VoVanPhuc/HarmoChrono`): **CC-BY-NC-SA-4.0** (research / non-commercial; contact authors for commercial licensing).
