"""HarmoChrono Lite: 16 kHz voice isolation for a single CPU thread, with an optional voice sample."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .audio import Geometry
from .runtime import VoiceIsolator
from .voice_lock import VoiceLock

_STATE = {"past": "past_out", "h": "h_out", "c": "c_out"}
# The network expects speech near -28 dBFS. Quieter input is raised by at most 24 dB. The gain falls at once when the
# input gets louder and comes back at 10 dB per second.
_LEVEL_DB, _RELEASE_DB_PER_S, _MAX_GAIN_DB = -28.0, 10.0, 24.0


class LiteIsolator(VoiceIsolator):
    """Keep the voice near the microphone or, after enroll(), only the enrolled speaker.

    The graph returns the finished spectrum. It is turned into a correction of the input here, so levels, limits and
    the gain guard work as they do in VoiceIsolator.
    """

    default_preset = "lite_16k"

    def __init__(self, onnx_path, *, encoder_path=None, enroller_path=None, **kwargs):
        self._encoder_path = encoder_path
        beside = Path(onnx_path).with_name("model_enroll.onnx")
        self._enroller_path = enroller_path or (beside if beside.is_file() else None)
        self._embedding = None
        super().__init__(onnx_path=onnx_path, **kwargs)

    @classmethod
    def from_onnx(cls, onnx_path, *, encoder_path=None, enroller_path=None, **kwargs):
        """Load local files only. The encoder and model_enroll.onnx are only needed for a voice sample."""
        return cls(onnx_path, encoder_path=encoder_path, enroller_path=enroller_path, **kwargs)

    def _bind_graph(self):
        ins = {i.name: tuple(i.shape) for i in self.sess.get_inputs()}
        if set(ins) != {"spec", "film", *_STATE}:
            raise ValueError("Expected a HarmoChrono Lite graph")
        meta = {k: json.loads(v) for k, v in self.sess.get_modelmeta().custom_metadata_map.items()}
        self.geometry = Geometry(
            meta["sample_rate"], meta["n_fft"], meta["hop"], sum(n for n, _ in meta["bands"])
        )
        self.lookahead_frames = meta["lookahead"]
        self.sample_rate, self.n_fft = self.geometry.sample_rate, self.geometry.n_fft
        self.hop_samples, self.pad_left = self.geometry.hop_length, self.geometry.pad_left
        self.n_bins, self.flush_frames = self.geometry.n_bins, self.geometry.flush_frames
        self.win, self.inv_env = self.geometry.hann(), self.geometry.inverse_envelope()
        self.block_frames, self.is_block_mode = 1, False
        # The recurrent state is small. Host arrays are simpler than GPU buffers, and as fast.
        self.use_cuda_iobinding = self.cuda_graph_enabled = False
        self._spectra, self._full_state, self.n_layers, self.n_attn = ("x",), True, 0, 0
        self.inv_freq_f64 = np.empty(0)
        self._model_bins = ins["spec"][0]
        self._full_scale = self.n_fft * float((self.win.astype(np.float64) ** 2).sum())
        self._film = np.zeros(ins["film"], np.float32)
        self._state_shapes, self._next_state = {k: ins[k] for k in _STATE}, dict(_STATE)
        spectrum = (1, 1, self.n_bins, 2)
        self._inputs = {
            "x_in_ri": np.zeros(spectrum, np.float32),
            "x_apply_ri": np.zeros(spectrum, np.float32),
        }
        self._inputs.update({k: np.zeros((1, 0), np.float32) for k in ("rope_cos", "rope_sin")})

    def reset(self):
        super().reset()
        self._loudest = _LEVEL_DB
        self._levels = [1.0] * self.lookahead_frames

    def _input_gain(self):
        """Gain of the newest frame, from its level and the loudest one of the recent past."""
        power = float((self._inputs["x_in_ri"].astype(np.float64) ** 2).sum())
        level = 10 * np.log10(2 * power / self._full_scale + 1e-12)
        fallen = self._loudest - _RELEASE_DB_PER_S * self.hop_samples / self.sample_rate
        self._loudest = max(level, fallen, _LEVEL_DB - _MAX_GAIN_DB)
        return 10 ** (max(_LEVEL_DB - self._loudest, 0.0) / 20)

    def _infer(self):
        self._levels.append(self._input_gain())
        spec = self._inputs["x_in_ri"][0, 0, : self._model_bins] * np.float32(self._levels[-1])
        out, *state = self.sess.run(
            ["out", *self._next_state.values()], {"spec": spec, "film": self._film, **self._state}
        )
        self._state = dict(zip(self._next_state, state))
        delta = -self._inputs["x_apply_ri"]
        # The graph answers for the frame that came in `lookahead_frames` hops ago.
        delta[0, 0, : self._model_bins] += out / np.float32(self._levels.pop(0))
        return {"delta_ri": delta}

    def state_ram_mb(self):
        """Streaming state in MB, excluding the ONNX session."""
        net = sum(4 * np.prod(s) for s in self._state_shapes.values()) / 1e6
        stft = (
            4
            * (
                self.pad_left
                + self.n_fft
                + self.raw_fifo.size
                + 2 * self.n_bins * (self.lookahead_frames + 1)
            )
            / 1e6
        )
        total = round(float(net + stft), 3)
        return {
            "network_state_fp32_mb": round(float(net), 3),
            "stft_ola_fp32_mb": round(float(stft), 3),
            "total_fp32_mb": total,
            "total_fp16_mb": round(total / 2, 3),
        }

    enroll = VoiceLock.enroll

    def set_embedding(self, embedding):
        """Use a 192-value CAM++ embedding of the wanted speaker and reset the stream."""
        e = np.asarray(embedding, np.float32).reshape(-1)
        norm = float(np.linalg.norm(e))
        if e.shape != (192,) or not np.isfinite(norm) or norm < 1e-6:
            raise ValueError("Speaker embedding must contain 192 finite values and be nonzero")
        path = self._enroller_path() if callable(self._enroller_path) else self._enroller_path
        if path is None:
            raise ValueError("A voice sample needs model_enroll.onnx. Pass enroller_path")
        net = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._embedding = e / norm
        self._film = net.run(None, {"embedding": self._embedding[None]})[0].astype(np.float32)
        self.reset()

    def clear_enrollment(self):
        """Forget the speaker, keep every near voice again and reset the stream."""
        if self._embedding is not None:
            self._embedding.fill(0)
        self._embedding = None
        self._film = np.zeros_like(self._film)
        self.reset()
