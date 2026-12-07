"""Self-hosted LiveKit real-time 48 kHz Voice Isolation stream wrapper.

Wraps an async stream of `livekit.rtc.AudioFrame` (48 kHz mono 10 ms / 20 ms int16 PCM)
and yields cleaned `AudioFrame`s using HarmoChrono on CPU before VAD / STT.
"""

from __future__ import annotations

from typing import AsyncIterator

import numpy as np

from harmochrono import HOP_SAMPLES, SAMPLE_RATE, VoiceIsolator
from harmochrono.runtime import _resample_audio


class LiveKitHarmoChronoStream:
    """Zero-GPU causal Voice Isolator adapter for LiveKit audio tracks."""

    def __init__(
        self,
        model_id: str = "pro",
        variant: str = "int8",
        onnx_path: str | None = None,
        threads: int = 4,
    ) -> None:
        self.isolator = (
            VoiceIsolator.from_onnx(onnx_path, threads=threads)
            if onnx_path
            else VoiceIsolator.from_pretrained(model_id=model_id, variant=variant, threads=threads)
        )
        self._buf = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        self.isolator.reset()
        self._buf = np.zeros(0, dtype=np.float32)

    def process_pcm16(self, pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE, num_channels: int = 1) -> bytes:
        x16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        if num_channels > 1:
            x16 = x16.reshape(-1, num_channels).mean(axis=1).astype(np.int16)
        x = x16.astype(np.float32) / 32768.0
        x48 = _resample_audio(x, sample_rate, SAMPLE_RATE)

        self._buf = np.concatenate([self._buf, x48])
        n_frames = self._buf.size // HOP_SAMPLES
        if n_frames == 0:
            return b""

        outs48 = [
            self.isolator.step_10ms(self._buf[i * HOP_SAMPLES : (i + 1) * HOP_SAMPLES])
            for i in range(n_frames)
        ]
        self._buf = self._buf[n_frames * HOP_SAMPLES :]
        y = _resample_audio(np.concatenate(outs48), SAMPLE_RATE, sample_rate)
        return np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.int16).tobytes()

    async def wrap_audio_stream(self, frame_stream: AsyncIterator) -> AsyncIterator:
        """Yields cleaned `livekit.rtc.AudioFrame` objects from an incoming AudioStream."""
        from livekit import rtc

        async for event in frame_stream:
            frame = getattr(event, "frame", event)
            cleaned = self.process_pcm16(
                bytes(frame.data),
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
            )
            if not cleaned:
                continue
            samples_per_channel = len(cleaned) // 2
            yield rtc.AudioFrame(
                data=cleaned,
                sample_rate=frame.sample_rate,
                num_channels=1,
                samples_per_channel=samples_per_channel,
            )
