"""Pure NumPy + ONNXRuntime 48 kHz causal streaming engine for HarmoChrono.

Zero PyTorch dependency. Automatically introspects ONNX graph state shapes so the
exact same runtime serves both HarmoChrono-Base (12.5M, 6L/2A/N=4) and
HarmoChrono-Pro (22.6M, 8L/3A/N=8) across FP32, FP16, INT8, and INT4 exports.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

SAMPLE_RATE = 48_000
N_FFT = 2048
HOP_SAMPLES = 480          # 10.0 ms hop @ 48 kHz
N_BINS = N_FFT // 2 + 1    # 1025 bins
PAD_LEFT = N_FFT - HOP_SAMPLES  # 1568 samples = 32.67 ms strict causal STFT delay
FLUSH_FRAMES = 4

DEFAULT_REPO_ID = "VoVanPhuc/HarmoChrono"

DEFAULT_MODELS: dict[str, dict[str, Any]] = {
    "pro": {
        "repo_id": DEFAULT_REPO_ID,
        "subdir": "pro",
    },
    "base": {
        "repo_id": DEFAULT_REPO_ID,
        "subdir": "base",
    },
}

_VARIANT_FILENAMES = {
    "int8": "model_int8.onnx",
    "fp16": "model_fp16.onnx",
    "fp32": "model.onnx",
    "int4": "model_int4.onnx",
}


def periodic_hann_2048() -> np.ndarray:
    """Periodic Hann window matching exact causal STFT/iSTFT training contract."""
    n = np.arange(N_FFT, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(N_FFT))).astype(np.float32)


def exact_ola_inv_env() -> np.ndarray:
    """Exact overlap-add inverse envelope for N_FFT=2048, HOP=480 (error < 1e-7)."""
    w = periodic_hann_2048().astype(np.float64)
    env = np.zeros(HOP_SAMPLES, dtype=np.float64)
    for k in range(0, (N_FFT + HOP_SAMPLES - 1) // HOP_SAMPLES):
        s = k * HOP_SAMPLES
        e = min(N_FFT, s + HOP_SAMPLES)
        env[: e - s] += w[s:e] ** 2
    return (1.0 / np.maximum(env, 1e-12)).astype(np.float32)


def _resample_audio(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """High-quality polyphase resampling (uses scipy if available, else FFT fallback)."""
    if src_sr == dst_sr:
        return wav.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(src_sr, dst_sr)
        return resample_poly(wav.astype(np.float32), dst_sr // g, src_sr // g).astype(np.float32)
    except ImportError:
        # Band-limited FFT resampling fallback (zero extra dependencies)
        dst_len = max(1, int(round(wav.size * (dst_sr / float(src_sr)))))
        spec = np.fft.rfft(wav.astype(np.float64))
        dst_bins = dst_len // 2 + 1
        out_spec = np.zeros(dst_bins, dtype=np.complex128)
        copy_bins = min(spec.size, dst_bins)
        out_spec[:copy_bins] = spec[:copy_bins]
        out = np.fft.irfft(out_spec, n=dst_len) * (dst_len / float(max(1, wav.size)))
        return out.astype(np.float32)


class VoiceIsolator:
    """48 kHz causal streaming Voice Isolator powered by ONNX Runtime + NumPy.

    Args:
        onnx_path: Local path to an exported HarmoChrono ONNX file.
        threads: Intra-op CPU threads for ONNX Runtime (`4` recommended for <9 ms CPU RT).
        provider: ONNX Runtime execution provider (e.g. `"CPUExecutionProvider"`,
            `"CUDAExecutionProvider"`, `"CoreMLExecutionProvider"`).
        suppression_level: Wet/dry blend percentage in `[0.0, 100.0]` (default `100.0`).
        config: Optional parsed `config.json` metadata dictionary.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        threads: int = 4,
        provider: str = "CPUExecutionProvider",
        suppression_level: float = 100.0,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.config = config or {}

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(self.onnx_path), so, providers=providers)

        self.win = periodic_hann_2048()
        self.inv_env = exact_ola_inv_env()
        self.wet = float(max(0.0, min(1.0, suppression_level / 100.0)))

        ins = {inp.name: inp for inp in self.sess.get_inputs()}
        self.n_layers = sum(1 for k in ins if k.startswith("ssm_"))
        self.n_attn = sum(1 for k in ins if k.startswith("k_cache_"))
        self.conv_shape = tuple(int(d) for d in ins["conv_0"].shape)
        self.ssm_shape = tuple(int(d) for d in ins["ssm_0"].shape)
        self.k_shapes = [tuple(int(d) for d in ins[f"k_cache_{j}"].shape) for j in range(self.n_attn)]
        self.v_shapes = [tuple(int(d) for d in ins[f"v_cache_{j}"].shape) for j in range(self.n_attn)]
        self.val_shapes = [tuple(int(d) for d in ins[f"kv_valid_{j}"].shape) for j in range(self.n_attn)]
        self.w_pasts = [int(s[2]) for s in self.k_shapes]
        self.half_hd = int(ins["rope_cos"].shape[1])
        # Float64 RoPE frequencies keep infinite continuous streams drift-free
        self.inv_freq_f64 = 10000.0 ** (-np.arange(0, self.half_hd, dtype=np.float64) / float(self.half_hd))

        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        self.lookahead_frames = int(meta.get("lookahead_frames", self.config.get("lookahead_frames", 2)))
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.reset()

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "pro",
        variant: str = "int8",
        preset: str | None = None,
        threads: int = 4,
        provider: str = "CPUExecutionProvider",
        suppression_level: float = 100.0,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
    ) -> "VoiceIsolator":
        """Download and load a pretrained HarmoChrono model from Hugging Face Hub.

        Always resolves the unified root `config.json` alongside the selected ONNX
        weight (`pro/model_int8.onnx` or `base/model_int8.onnx`) so all downloads
        aggregate cleanly on the single HarmoChrono Hub repository.

        Args:
            model_id: Preset shortcut (`"pro"` for 22.6M, `"base"` for 12.5M) or full
                Hugging Face repo ID (`"VoVanPhuc/HarmoChrono"`).
            variant: Precision variant: `"int8"` (recommended CPU/edge),
                `"fp16"`, `"fp32"`, or `"int4"`.
            preset: Sub-model preset (`"pro"` or `"base"`) when `model_id` is a full repo ID.
        """
        if model_id in DEFAULT_MODELS:
            repo_id = DEFAULT_MODELS[model_id]["repo_id"]
            sub_preset = preset or DEFAULT_MODELS[model_id]["subdir"]
        else:
            repo_id = model_id
            sub_preset = preset or "pro"

        if variant not in _VARIANT_FILENAMES:
            raise ValueError(f"Unknown variant '{variant}'. Expected one of: ['int8', 'fp16', 'fp32', 'int4']")

        ua = {"library": "harmochrono", "version": "1.0.0"}
        cfg_file = hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            user_agent=ua,
        )
        cfg = json.loads(Path(cfg_file).read_text(encoding="utf-8"))

        norm_key = variant
        models_cfg = cfg.get("models", {})
        if sub_preset in models_cfg:
            sub_cfg = models_cfg[sub_preset]
            onnx_filename = sub_cfg.get("onnx_files", {}).get(norm_key) or f"{sub_preset}/{_VARIANT_FILENAMES[variant]}"
        else:
            onnx_filename = cfg.get("onnx_files", {}).get(norm_key) or f"{sub_preset}/{_VARIANT_FILENAMES[variant]}"

        onnx_path = hf_hub_download(
            repo_id=repo_id,
            filename=onnx_filename,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            user_agent=ua,
        )
        return cls(
            onnx_path=onnx_path,
            threads=threads,
            provider=provider,
            suppression_level=suppression_level,
            config=cfg,
        )

    @classmethod
    def from_onnx(
        cls,
        onnx_path: str | Path,
        threads: int = 4,
        provider: str = "CPUExecutionProvider",
        suppression_level: float = 100.0,
    ) -> "VoiceIsolator":
        """Load directly from a local ONNX file (100% offline)."""
        return cls(
            onnx_path=onnx_path,
            threads=threads,
            provider=provider,
            suppression_level=suppression_level,
        )

    @property
    def algorithmic_delay_samples(self) -> int:
        return PAD_LEFT + self.lookahead_frames * HOP_SAMPLES

    @property
    def algorithmic_delay_ms(self) -> float:
        return 1000.0 * self.algorithmic_delay_samples / float(SAMPLE_RATE)

    def state_ram_mb(self) -> dict[str, float]:
        """Exact streaming state RAM footprint in megabytes."""
        kv_tot = sum(
            (np.prod(self.k_shapes[j]) + np.prod(self.v_shapes[j]) + np.prod(self.val_shapes[j])) * 4
            for j in range(self.n_attn)
        )
        ssm = self.n_layers * np.prod(self.ssm_shape) * 4
        conv = self.n_layers * np.prod(self.conv_shape) * 4
        stft = (
            PAD_LEFT
            + N_FFT
            + (PAD_LEFT + (1 + self.lookahead_frames) * HOP_SAMPLES)
            + (self.lookahead_frames + 1) * N_BINS * 2
        ) * 4
        tot = kv_tot + ssm + conv + stft
        return {
            "kv_cache_fp32_mb": round(float(kv_tot) / 1e6, 3),
            "ssm_state_fp32_mb": round(float(ssm) / 1e6, 3),
            "conv_cache_fp32_mb": round(float(conv) / 1e6, 3),
            "stft_ola_fp32_mb": round(float(stft) / 1e6, 3),
            "total_fp32_mb": round(float(tot) / 1e6, 3),
            "total_fp16_mb": round(float(tot) * 0.5 / 1e6, 3),
        }

    def reset(self) -> None:
        """Reset all streaming ring buffers, X-SSM states, and OLA accumulators."""
        self.c_hist = np.zeros(PAD_LEFT, dtype=np.float32)
        self.ola_delta = np.zeros(N_FFT, dtype=np.float32)
        self.raw_fifo = np.zeros(PAD_LEFT + (1 + self.lookahead_frames) * HOP_SAMPLES, dtype=np.float32)
        self.convs = [np.zeros(self.conv_shape, dtype=np.float32) for _ in range(self.n_layers)]
        self.ssms = [np.zeros(self.ssm_shape, dtype=np.float32) for _ in range(self.n_layers)]
        self.ks = [np.zeros(s, dtype=np.float32) for s in self.k_shapes]
        self.vs = [np.zeros(s, dtype=np.float32) for s in self.v_shapes]
        self.vals = [np.zeros(s, dtype=np.float32) for s in self.val_shapes]
        self.slots = [0 for _ in range(self.n_attn)]
        self.x_fifo: list[np.ndarray] = []
        self.frame_pos = 0

    def step_10ms(self, frame_480: np.ndarray) -> np.ndarray:
        """Process one 10 ms mono frame (480 samples @ 48 kHz) causally.

        Returns:
            Float32 NumPy array of shape `(480,)` containing the isolated speech frame
            (aligned to `algorithmic_delay_samples`).
        """
        c = np.asarray(frame_480, dtype=np.float32).reshape(-1)
        if c.size < HOP_SAMPLES:
            c = np.pad(c, (0, HOP_SAMPLES - c.size))
        elif c.size > HOP_SAMPLES:
            c = c[:HOP_SAMPLES]

        c_win = np.concatenate([self.c_hist, c])
        self.c_hist = c_win[HOP_SAMPLES:].copy()
        mic_spec = np.fft.rfft(c_win * self.win, n=N_FFT).astype(np.complex64)
        x_in_ri = np.stack([mic_spec.real, mic_spec.imag], axis=-1).astype(np.float32)[None, None, :, :]

        self.raw_fifo[:-HOP_SAMPLES] = self.raw_fifo[HOP_SAMPLES:]
        self.raw_fifo[-HOP_SAMPLES:] = c
        raw_aligned = self.raw_fifo[:HOP_SAMPLES].copy()

        ang = (float(self.frame_pos) * self.inv_freq_f64) % (2.0 * math.pi)
        rope_cos = np.cos(ang).astype(np.float32)[None, :]
        rope_sin = np.sin(ang).astype(np.float32)[None, :]
        self.frame_pos += 1

        self.x_fifo.append(x_in_ri)
        if len(self.x_fifo) <= self.lookahead_frames:
            x_apply_ri = np.zeros_like(x_in_ri)
            emit = False
        else:
            x_apply_ri = self.x_fifo.pop(0)
            emit = True

        feeds: dict[str, np.ndarray] = {
            "x_in_ri": x_in_ri,
            "x_apply_ri": x_apply_ri,
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
        }
        L = self.n_layers
        for i in range(L):
            feeds[f"conv_{i}"] = self.convs[i]
            feeds[f"ssm_{i}"] = self.ssms[i]
        for j in range(self.n_attn):
            feeds[f"k_cache_{j}"] = self.ks[j]
            feeds[f"v_cache_{j}"] = self.vs[j]
            feeds[f"kv_valid_{j}"] = self.vals[j]

        outs = self.sess.run(self.out_names, feeds)
        delta_ri = outs[0]

        for i in range(L):
            self.convs[i][:, :, :-1] = self.convs[i][:, :, 1:]
            self.convs[i][:, :, -1] = outs[1 + i]
            self.ssms[i] = outs[1 + L + i]

        kv_base = 1 + 2 * L
        for j in range(self.n_attn):
            sj = self.slots[j]
            self.ks[j][:, :, sj : sj + 1, :] = outs[kv_base + 2 * j]
            self.vs[j][:, :, sj : sj + 1, :] = outs[kv_base + 2 * j + 1]
            self.vals[j][0, 0, 0, sj] = 1.0
            self.slots[j] = (sj + 1) % self.w_pasts[j]

        if not emit:
            return np.zeros(HOP_SAMPLES, dtype=np.float32)

        delta_c = delta_ri[0, :, 0] + 1j * delta_ri[0, :, 1]
        frame_t = np.fft.irfft(delta_c, n=N_FFT).astype(np.float32) * self.win
        self.ola_delta += frame_t
        out_delta = self.ola_delta[:HOP_SAMPLES] * self.inv_env
        self.ola_delta[:-HOP_SAMPLES] = self.ola_delta[HOP_SAMPLES:]
        self.ola_delta[-HOP_SAMPLES:] = 0.0
        return np.clip(raw_aligned + self.wet * out_delta, -1.0, 1.0).astype(np.float32)

    def process_array(
        self,
        wav: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        preserve_sample_rate: bool = True,
    ) -> np.ndarray:
        """Isolate voice from a complete audio waveform (exact delay compensation)."""
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=-1)
        orig_sr = int(sample_rate)
        orig_len = x.size
        x48 = _resample_audio(x, orig_sr, SAMPLE_RATE)

        self.reset()
        len48 = x48.size
        pad_rem = (HOP_SAMPLES - (len48 % HOP_SAMPLES)) % HOP_SAMPLES
        xp = np.pad(x48, (0, pad_rem + (FLUSH_FRAMES + self.lookahead_frames) * HOP_SAMPLES))
        chunks = [self.step_10ms(xp[off : off + HOP_SAMPLES]) for off in range(0, xp.size, HOP_SAMPLES)]
        y48_all = np.concatenate(chunks)
        delay = self.algorithmic_delay_samples
        y48 = y48_all[delay : delay + len48].astype(np.float32)

        if preserve_sample_rate and orig_sr != SAMPLE_RATE:
            y_out = _resample_audio(y48, SAMPLE_RATE, orig_sr)
            if y_out.size < orig_len:
                y_out = np.pad(y_out, (0, orig_len - y_out.size))
            return np.clip(y_out[:orig_len], -1.0, 1.0).astype(np.float32)
        return np.clip(y48, -1.0, 1.0).astype(np.float32)

    def process_file(
        self,
        in_path: str | Path,
        out_path: str | Path | None = None,
        preserve_sample_rate: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Read an audio file, isolate speech, and optionally save to `out_path`."""
        import soundfile as sf

        wav, sr = sf.read(str(in_path), dtype="float32")
        out = self.process_array(wav, sample_rate=sr, preserve_sample_rate=preserve_sample_rate)
        out_sr = sr if preserve_sample_rate else SAMPLE_RATE
        if out_path is not None:
            out_p = Path(out_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_p), out, out_sr, subtype="PCM_16")
        return out, out_sr
