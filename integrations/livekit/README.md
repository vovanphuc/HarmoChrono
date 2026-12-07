# LiveKit Self-Hosted Audio Integration

Run **HarmoChrono** directly inside self-hosted [LiveKit Agents](https://github.com/livekit/agents) on CPU (`< 9 ms / 10 ms frame`, `12.3 MB` FP16 state RAM) to clean incoming participant audio before Silero VAD and STT.

## Install

```bash
pip install "harmochrono[livekit,resample]"
```

## Usage

```python
from livekit import rtc
from integrations.livekit.agent_example import LiveKitHarmoChronoStream

denoiser = LiveKitHarmoChronoStream(model_id="pro", variant="int8", threads=4)

async def consume_track(track: rtc.Track):
    raw_stream = rtc.AudioStream(track, sample_rate=48000, num_channels=1)
    async for clean_frame in denoiser.wrap_audio_stream(raw_stream):
        # Forward `clean_frame` directly into VAD / STT
        ...
```
