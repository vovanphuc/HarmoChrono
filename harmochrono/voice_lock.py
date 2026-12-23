"""Voice Lock with on-demand, local CAM++ enrollment."""

from pathlib import Path
from typing import ClassVar

import numpy as np
import onnxruntime as ort
import soundfile as sf

from .runtime import VoiceIsolator, _resample_audio


def _fbank80(samples):
    """16 kHz Kaldi log-power fbank, no dither, Povey window, utterance CMN."""
    frames = np.lib.stride_tricks.sliding_window_view(samples, 400)[::160]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    frames *= np.hanning(400).astype(np.float32) ** 0.85
    power = np.abs(np.fft.rfft(frames, n=512)) ** 2

    def mel(hz):
        return 1127 * np.log1p(hz / 700)

    edges = np.linspace(mel(20), mel(8000), 82)
    freq = mel(np.arange(257) * 16000 / 512)
    triangles = np.maximum(0, 1 - np.abs(freq[:, None] - edges[1:-1]) / (edges[1] - edges[0]))
    features = np.log(np.maximum(power @ triangles, np.finfo(np.float32).eps))
    return (features - features.mean(axis=0)).astype(np.float32)


class VoiceLock(VoiceIsolator):
    """16 kHz target speaker extraction. Each instance owns one stream and speaker."""

    task = "lock"
    default_preset = "tse_16k"
    modes: ClassVar[dict[str, float]] = {"keep": 1.0, "mute": -1.0, "neutral": 0.0}

    def __init__(self, onnx_path, *args, encoder_path=None, **kwargs):
        self._encoder_path = encoder_path
        self._embedding = None
        self._mode = "keep"
        super().__init__(onnx_path, *args, **kwargs)

    @classmethod
    def from_onnx(cls, onnx_path, *, encoder_path=None, **kwargs):
        """Load local files only. The encoder is only required for audio enrollment."""
        return cls(onnx_path, encoder_path=encoder_path, **kwargs)

    @property
    def mode(self):
        return self._mode

    @property
    def activity_label(self):
        return "target_speaker_active" if self.mode == "keep" else "output_voice_activity"

    def set_mode(self, mode):
        """Switch task and clear acoustic history to prevent stale speaker output."""
        if mode not in self.modes:
            raise ValueError("mode must be keep, mute or neutral")
        if mode != self.mode:
            self._mode = mode
            self.reset()

    def reset(self):
        super().reset()
        self.activity = np.zeros(self.block_frames, np.float32)
        self._inputs["mode"][0] = self.modes[self.mode]
        self._inputs["e_spk"].fill(0)
        if self.mode != "neutral" and self._embedding is not None:
            self._inputs["e_spk"][0] = self._embedding

    def clear_enrollment(self):
        """Discard the in-memory speaker reference and reset the stream."""
        if self._embedding is not None:
            self._embedding.fill(0)
        self._embedding = None
        self.reset()
        if self.use_cuda_iobinding:
            self._gpu_in["e_spk"].update_inplace(self._inputs["e_spk"])

    def set_embedding(self, embedding):
        """Enroll an existing 192-dimensional CAM++ embedding."""
        vec = np.asarray(embedding, np.float32)
        norm = np.linalg.norm(vec)
        if vec.shape != (192,) or not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("Expected a finite, nonzero CAM++ vector of length 192")
        self._embedding = vec / norm
        self.reset()

    def enroll(self, reference, sample_rate=None):
        """Use a clean speech file or a mono/channels-last array, ideally about 10 seconds."""
        if isinstance(reference, (str, Path)):
            with sf.SoundFile(reference) as source:
                sample_rate = source.samplerate
                if len(source) > 30 * sample_rate:
                    raise ValueError("Use at most 30 seconds for enrollment")
                samples = source.read(dtype="float32")
        else:
            samples = np.asarray(reference, np.float32)
        if samples.ndim == 2:
            samples = samples.mean(axis=1)
        if samples.ndim != 1:
            raise ValueError("Expected mono or channels-last speaker reference")
        rate = 16000 if sample_rate is None else int(sample_rate)
        if rate <= 0 or not 0.25 * rate <= samples.size <= 30 * rate:
            raise ValueError("Use a short speaker reference (0.25–30 s, ideally 2–5 s)")
        samples = _resample_audio(samples, rate, 16000)
        if not np.isfinite(samples).all() or samples.std() < 1e-6:
            raise ValueError("Speaker reference must contain audible, finite audio")
        if self._encoder_path is None:
            raise ValueError("Pass encoder_path to VoiceLock.from_onnx() or use set_embedding()")
        path = self._encoder_path() if callable(self._encoder_path) else self._encoder_path
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        encoder = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        features = _fbank80(samples)[None]
        self.set_embedding(encoder.run(None, {encoder.get_inputs()[0].name: features})[0][0])

    def _step(self, samples):
        if self._embedding is None and self.mode != "neutral":
            raise ValueError("Enroll a speaker before keep/mute, or select neutral mode")
        return super()._step(samples)

    def _synthesize(self, raw, correction, gains, result):
        logits = result["tsad_logits"].reshape(-1)
        if not np.isfinite(logits).all():
            raise FloatingPointError("Invalid voice activity logits")
        self.activity = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        return super()._synthesize(raw, correction, gains, result)

    def process_array(self, wav, sample_rate=None, preserve_sample_rate=True, *, mode=None):
        if mode is not None:
            self.set_mode(mode)
        return super().process_array(wav, sample_rate, preserve_sample_rate)

    def process_file_streaming(self, in_path, out_path, *, mode=None, **kwargs):
        if mode is not None:
            self.set_mode(mode)
        return super().process_file_streaming(in_path, out_path, **kwargs)

    def process_file(self, in_path, out_path=None, preserve_sample_rate=True, *, mode=None):
        if mode is not None:
            self.set_mode(mode)
        return super().process_file(in_path, out_path, preserve_sample_rate)
