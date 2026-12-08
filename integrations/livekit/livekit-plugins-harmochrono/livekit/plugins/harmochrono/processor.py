"""Self-hosted LiveKit `rtc.FrameProcessor[rtc.AudioFrame]` powered by HarmoChrono."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from livekit import rtc

from harmochrono import HOP_SAMPLES, SAMPLE_RATE, VoiceIsolator
from harmochrono.runtime import _resample_audio


class HarmoChronoProcessor(rtc.FrameProcessor[rtc.AudioFrame]):
    """Self-hosted 48 kHz causal Voice Isolation & Background Voice Cancellation (BVC)
    frame processor implementing `livekit.rtc.FrameProcessor[rtc.AudioFrame]`.

    Drop-in compatible with `livekit.agents.room_io.RoomInputOptions(noise_cancellation=...)`
    and `AudioInputOptions(noise_cancellation=...)` — runs 100% locally on CPU (`< 9 ms` /
    10 ms hop) or NVIDIA CUDA (`IOBinding` + CUDA Graphs) with zero cloud API fees.

    Args:
        model: Preset name (`"pro"` 22.6M or `"base"` 12.5M) or Hugging Face repo ID.
        variant: ONNX streaming variant (`"int8"` recommended for CPU, `"fp16"` for NVIDIA CUDA,
            `"fp32"`, or `"int4"`). Must be a 1-frame (10 ms) streaming variant.
        onnx_path: Optional local `.onnx` file path (skips Hugging Face Hub, 100% offline).
        device: Target device (`"cpu"`, `"cuda"`, `"cuda:0"`, `"tensorrt"`, or `"auto"`).
        threads: Intra-op CPU threads for ONNX Runtime (default `4`).
        suppression_level: Wet/dry isolation blend in `[0.0, 100.0]` (default `100.0`).
        enabled: Initial enabled state (can be toggled live at runtime).
        cuda_graph: Enable ONNX Runtime CUDA Graph replay when running on NVIDIA CUDA.
    """

    def __init__(
        self,
        *,
        model: str = "pro",
        variant: str | None = None,
        onnx_path: str | Path | None = None,
        device: str = "cpu",
        threads: int = 4,
        suppression_level: float = 100.0,
        enabled: bool = True,
        cuda_graph: bool = True,
    ) -> None:
        self._enabled = bool(enabled)
        self._closed = False
        self._lock = threading.Lock()

        resolved_variant = variant
        if resolved_variant is None:
            dev_low = device.strip().lower()
            resolved_variant = "fp16" if (dev_low.startswith("cuda") or dev_low.startswith("tensorrt")) else "int8"

        if onnx_path is not None:
            self._isolator = VoiceIsolator.from_onnx(
                onnx_path,
                threads=threads,
                device=device,
                cuda_graph=cuda_graph,
                suppression_level=suppression_level,
            )
        else:
            self._isolator = VoiceIsolator.from_pretrained(
                model_id=model,
                variant=resolved_variant,
                threads=threads,
                device=device,
                cuda_graph=cuda_graph,
                suppression_level=suppression_level,
            )

        if self._isolator.is_block_mode:
            raise ValueError(
                "LiveKit real-time FrameProcessor requires a 1-frame (10 ms) streaming ONNX "
                "variant ('int8', 'fp16', 'fp32', or 'int4'), not a Block-64 model."
            )

        self._in_buf48 = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._last_sr: int | None = None

    @property
    def isolator(self) -> VoiceIsolator:
        return self._isolator

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        new_val = bool(value)
        with self._lock:
            if new_val and not self._enabled:
                self._reset_locked()
            self._enabled = new_val

    def reset(self) -> None:
        """Reset internal streaming state (KV caches, X-SSM states, and frame buffers)."""
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._isolator.reset()
        self._in_buf48 = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._last_sr = None

    def _on_stream_info_updated(
        self,
        *,
        room_name: str,
        participant_identity: str,
        publication_sid: str,
    ) -> None:
        self.reset()

    def _on_stream_info_cleared(self) -> None:
        self.reset()

    def _process(self, frame: rtc.AudioFrame) -> rtc.AudioFrame:
        if self._closed or not self._enabled:
            return frame

        sr = int(frame.sample_rate)
        n_ch = int(frame.num_channels)
        n_spc = int(frame.samples_per_channel)
        if n_spc <= 0:
            return frame

        with self._lock:
            if self._closed or not self._enabled:
                return frame
            if self._last_sr is not None and self._last_sr != sr:
                self._reset_locked()
            self._last_sr = sr

            pcm = np.frombuffer(frame.data, dtype=np.int16)
            if n_ch > 1:
                mono = pcm.reshape(-1, n_ch).astype(np.float32).mean(axis=-1) / 32768.0
            else:
                mono = pcm.astype(np.float32) / 32768.0

            x48 = _resample_audio(mono, sr, SAMPLE_RATE) if sr != SAMPLE_RATE else mono
            if self._in_buf48.size > 0:
                buf48 = np.concatenate([self._in_buf48, x48])
            else:
                buf48 = x48

            n_hops = buf48.size // HOP_SAMPLES
            if n_hops > 0:
                outs48 = [
                    self._isolator.step_10ms(buf48[i * HOP_SAMPLES : (i + 1) * HOP_SAMPLES])
                    for i in range(n_hops)
                ]
                self._in_buf48 = buf48[n_hops * HOP_SAMPLES :].copy()
                y48 = np.concatenate(outs48)
                y_sr = _resample_audio(y48, SAMPLE_RATE, sr) if sr != SAMPLE_RATE else y48
                if self._out_buf.size > 0:
                    self._out_buf = np.concatenate([self._out_buf, y_sr])
                else:
                    self._out_buf = y_sr
            else:
                self._in_buf48 = buf48.copy()

            if self._out_buf.size >= n_spc:
                emit = self._out_buf[:n_spc]
                self._out_buf = self._out_buf[n_spc:].copy()
            else:
                # Only happens on initial sub-10ms frames while filling the first 10 ms hop
                pad = n_spc - self._out_buf.size
                emit = np.concatenate([np.zeros(pad, dtype=np.float32), self._out_buf])
                self._out_buf = np.zeros(0, dtype=np.float32)

        out_i16 = np.clip(np.round(emit * 32768.0), -32768, 32767).astype(np.int16)
        if n_ch > 1:
            out_i16 = np.repeat(out_i16[:, None], n_ch, axis=1).reshape(-1)

        return rtc.AudioFrame(
            data=out_i16.tobytes(),
            sample_rate=sr,
            num_channels=n_ch,
            samples_per_channel=n_spc,
            userdata=frame.userdata,
        )

    def _close(self) -> None:
        with self._lock:
            self._closed = True
            self._reset_locked()


def BVC(
    *,
    model: str = "pro",
    variant: str | None = None,
    onnx_path: str | Path | None = None,
    device: str = "cpu",
    threads: int = 4,
    suppression_level: float = 100.0,
    enabled: bool = True,
    cuda_graph: bool = True,
) -> HarmoChronoProcessor:
    """Create a self-hosted HarmoChrono Background Voice Cancellation (BVC) processor.

    Drop-in replacement for LiveKit Cloud `noise_cancellation.BVC()` that runs 100% locally
    on CPU (`< 9 ms` / 10 ms hop) or NVIDIA GPU (`device="cuda"`).
    """
    return HarmoChronoProcessor(
        model=model,
        variant=variant,
        onnx_path=onnx_path,
        device=device,
        threads=threads,
        suppression_level=suppression_level,
        enabled=enabled,
        cuda_graph=cuda_graph,
    )


# Ergonomic aliases
processor = BVC
NC = BVC
