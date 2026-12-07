"""Drop-in Pipecat BaseAudioFilter powered by HarmoChrono (48 kHz real-time CPU ONNX).

Free Apache-2.0 code alternative to paid cloud noise/babble filters (e.g. KrispVivaFilter)
for local and self-hosted Voice AI Agents. Automatically resamples arbitrary transport
sample rates (8/16/24/48 kHz int16 PCM) into HarmoChrono's 48 kHz 10 ms streaming engine.
"""

from __future__ import annotations

import numpy as np

from harmochrono import HOP_SAMPLES, SAMPLE_RATE, VoiceIsolator
from harmochrono.runtime import _resample_audio

try:
    from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
    from pipecat.frames.frames import FilterControlFrame, FilterEnableFrame
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Pipecat is required for this integration: pip install 'harmochrono[pipecat]'"
    ) from exc


class HarmoChronoAudioFilter(BaseAudioFilter):
    """Real-time causal Voice Isolator filter for Pipecat pipelines.

    Example:
        ```python
        from integrations.pipecat.harmochrono_filter import HarmoChronoAudioFilter

        transport = DailyTransport(
            room_url, token, "Assistant",
            DailyParams(
                audio_in_enabled=True,
                audio_in_filter=HarmoChronoAudioFilter(model_id="pro", variant="int8"),
            ),
        )
        ```
    """

    def __init__(
        self,
        model_id: str = "pro",
        variant: str = "int8",
        onnx_path: str | None = None,
        threads: int = 4,
        suppression_level: float = 100.0,
    ) -> None:
        super().__init__()
        self._isolator = (
            VoiceIsolator.from_onnx(onnx_path, threads=threads, suppression_level=suppression_level)
            if onnx_path
            else VoiceIsolator.from_pretrained(
                model_id=model_id,
                variant=variant,
                threads=threads,
                suppression_level=suppression_level,
            )
        )
        self._enabled = True
        self._sample_rate = SAMPLE_RATE
        self._in_buf = np.zeros(0, dtype=np.float32)

    async def start(self, sample_rate: int) -> None:
        self._sample_rate = int(sample_rate)
        self._isolator.reset()
        self._in_buf = np.zeros(0, dtype=np.float32)

    async def stop(self) -> None:
        self._isolator.reset()
        self._in_buf = np.zeros(0, dtype=np.float32)

    async def process_frame(self, frame: FilterControlFrame) -> None:
        if isinstance(frame, FilterEnableFrame):
            self._enabled = bool(frame.enable)
            if not self._enabled:
                self._isolator.reset()
                self._in_buf = np.zeros(0, dtype=np.float32)

    async def filter(self, audio: bytes) -> bytes:
        if not self._enabled or not audio:
            return audio

        pcm16 = np.frombuffer(audio, dtype=np.int16)
        x = pcm16.astype(np.float32) / 32768.0
        x48 = _resample_audio(x, self._sample_rate, SAMPLE_RATE)

        self._in_buf = np.concatenate([self._in_buf, x48])
        n_frames = self._in_buf.size // HOP_SAMPLES
        if n_frames == 0:
            return b""

        outs48 = []
        for i in range(n_frames):
            chunk = self._in_buf[i * HOP_SAMPLES : (i + 1) * HOP_SAMPLES]
            outs48.append(self._isolator.step_10ms(chunk))
        self._in_buf = self._in_buf[n_frames * HOP_SAMPLES :]

        y48 = np.concatenate(outs48)
        y = _resample_audio(y48, SAMPLE_RATE, self._sample_rate)
        y16 = np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.int16)
        return y16.tobytes()
