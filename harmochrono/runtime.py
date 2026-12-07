"""Pure NumPy + ONNXRuntime 48 kHz causal streaming engine for HarmoChrono.

Zero PyTorch dependency. Automatically introspects ONNX graph state shapes so the
exact same runtime serves both HarmoChrono-Base (12.5M, 6L/2A/N=4) and
HarmoChrono-Pro (22.6M, 8L/3A/N=8) across:
  - 1-frame (10 ms) real-time streaming ONNX (`int8`, `fp16`, `fp32`, `int4`)
  - Block-64 (640 ms) causal parallel-scan ONNX (`block64_fp16`)
  - CPU (`CPUExecutionProvider`), NVIDIA GPU (`CUDAExecutionProvider` with
    zero-copy on-GPU `IOBinding` + `CUDA Graph` replay), and NVIDIA TensorRT
    (`TensorrtExecutionProvider` FP16 engine cache).
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

SAMPLE_RATE = 48_000
N_FFT = 2048
HOP_SAMPLES = 480                 # 10.0 ms hop @ 48 kHz
N_BINS = N_FFT // 2 + 1           # 1025 bins
PAD_LEFT = N_FFT - HOP_SAMPLES    # 1568 samples = 32.67 ms strict causal STFT delay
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
    "block64_fp16": "model_block64_fp16.onnx",
}

_CONFIG_VARIANT_ALIASES = {
    "block64_fp16": ("block64_fp16", "webgpu_block64_fp16"),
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
        dst_len = max(1, int(round(wav.size * (dst_sr / float(src_sr)))))
        spec = np.fft.rfft(wav.astype(np.float64))
        dst_bins = dst_len // 2 + 1
        out_spec = np.zeros(dst_bins, dtype=np.complex128)
        copy_bins = min(spec.size, dst_bins)
        out_spec[:copy_bins] = spec[:copy_bins]
        out = np.fft.irfft(out_spec, n=dst_len) * (dst_len / float(max(1, wav.size)))
        return out.astype(np.float32)


def _parse_device_spec(device: str | None, provider: str | None) -> tuple[str, int]:
    """Resolve `(target_kind, device_id)` where `target_kind` is 'cpu' | 'cuda' | 'tensorrt' | 'custom'."""
    if provider is not None and (device is None or device == "cpu"):
        if provider == "CPUExecutionProvider":
            return "cpu", 0
        if provider == "CUDAExecutionProvider":
            return "cuda", 0
        if provider == "TensorrtExecutionProvider":
            return "tensorrt", 0
        return "custom", 0

    spec = (device or "cpu").strip().lower()
    if spec == "auto":
        avail = set(ort.get_available_providers())
        if "CUDAExecutionProvider" in avail:
            return "cuda", 0
        return "cpu", 0
    if spec == "cpu":
        return "cpu", 0
    if spec == "cuda":
        return "cuda", 0
    if spec.startswith("cuda:"):
        return "cuda", int(spec.split(":", 1)[1])
    if spec == "tensorrt":
        return "tensorrt", 0
    if spec.startswith("tensorrt:"):
        return "tensorrt", int(spec.split(":", 1)[1])
    raise ValueError(
        f"Unknown device '{device}'. Expected one of: 'auto', 'cpu', 'cuda', 'cuda:<id>', 'tensorrt', 'tensorrt:<id>'."
    )


def _is_quantized_int_path(path: Path) -> bool:
    name = path.name.lower()
    return ("int8" in name) or ("int4" in name)


def _build_providers(
    target_kind: str,
    device_id: int,
    provider: str | None,
    enable_cuda_graph: bool,
    trt_cache_dir: str | Path | None,
) -> list[Any]:
    if target_kind == "custom" and provider:
        return [provider, "CPUExecutionProvider"]
    if target_kind == "cpu":
        return ["CPUExecutionProvider"]

    cuda_opts: dict[str, Any] = {
        "device_id": int(device_id),
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "HEURISTIC",
        "do_copy_in_default_stream": True,
    }
    if target_kind == "tensorrt":
        cache_dir = Path(trt_cache_dir) if trt_cache_dir else (Path(tempfile.gettempdir()) / "harmochrono_trt_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        trt_opts: dict[str, Any] = {
            "device_id": int(device_id),
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache_dir),
        }
        return [
            ("TensorrtExecutionProvider", trt_opts),
            ("CUDAExecutionProvider", cuda_opts),
            "CPUExecutionProvider",
        ]

    if enable_cuda_graph:
        cuda_opts["enable_cuda_graph"] = True
    return [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]


class VoiceIsolator:
    """48 kHz causal streaming Voice Isolator powered by ONNX Runtime + NumPy.

    Supports both 1-frame (`10 ms`) streaming ONNX models (`int8`, `fp16`, `fp32`, `int4`)
    and causal Block-64 (`640 ms`) FP16 ONNX models (`block64_fp16`).

    When running on NVIDIA GPUs (`device="cuda"` or `device="tensorrt"`), automatically
    enables zero-copy GPU-resident `IOBinding` (ping-pong state buffers kept 100% in VRAM,
    zero PCIe state transfers) and CUDA Graph replay (`gpu_graph_id` 0/1) for minimal
    kernel-launch overhead.

    Args:
        onnx_path: Local path to an exported HarmoChrono ONNX file.
        threads: Intra-op CPU threads for ONNX Runtime (`4` recommended for <9 ms CPU RT).
        provider: Legacy explicit ONNX Runtime execution provider name (e.g.
            `"CPUExecutionProvider"`, `"CUDAExecutionProvider"`, `"CoreMLExecutionProvider"`).
        device: High-level device selector (`"cpu"`, `"cuda"`, `"cuda:0"`, `"tensorrt"`, `"auto"`).
        cuda_graph: Enable ONNX Runtime CUDA Graph capture/replay on `CUDAExecutionProvider`
            (automatically falls back if unsupported by the local driver/model).
        trt_cache_dir: Optional directory for cached TensorRT FP16 engines.
        suppression_level: Wet/dry blend percentage in `[0.0, 100.0]` (default `100.0`).
        config: Optional parsed `config.json` metadata dictionary.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        threads: int = 4,
        provider: str | None = None,
        suppression_level: float = 100.0,
        config: dict[str, Any] | None = None,
        *,
        device: str | None = None,
        cuda_graph: bool = True,
        trt_cache_dir: str | Path | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.config = config or {}

        target_kind, self.device_id = _parse_device_spec(device, provider)
        # INT8/INT4 quantized MatMulInteger graphs run slower on CUDA due to CPU fallback splits;
        # when user explicitly asked for `device="auto"`, keep INT8/INT4 on fast CPU SIMD.
        if (device or "").strip().lower() == "auto" and _is_quantized_int_path(self.onnx_path):
            target_kind = "cpu"

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        want_cuda_graph = bool(cuda_graph) and (target_kind == "cuda") and not _is_quantized_int_path(self.onnx_path)
        providers = _build_providers(
            target_kind=target_kind,
            device_id=self.device_id,
            provider=provider,
            enable_cuda_graph=want_cuda_graph,
            trt_cache_dir=trt_cache_dir,
        )

        self.cuda_graph_enabled = False
        try:
            self.sess = ort.InferenceSession(str(self.onnx_path), so, providers=providers)
            self.cuda_graph_enabled = want_cuda_graph and ("CUDAExecutionProvider" in self.sess.get_providers())
        except Exception:
            if want_cuda_graph:
                # Fallback cleanly without CUDA Graph if driver/build rejects graph capture
                providers_ng = _build_providers(
                    target_kind=target_kind,
                    device_id=self.device_id,
                    provider=provider,
                    enable_cuda_graph=False,
                    trt_cache_dir=trt_cache_dir,
                )
                self.sess = ort.InferenceSession(str(self.onnx_path), so, providers=providers_ng)
                self.cuda_graph_enabled = False
            else:
                raise

        active_provs = list(self.sess.get_providers())
        self.active_provider = active_provs[0] if active_provs else "CPUExecutionProvider"
        self.use_cuda_iobinding = self.active_provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider")

        self.win = periodic_hann_2048()
        self.inv_env = exact_ola_inv_env()
        self.wet = float(max(0.0, min(1.0, suppression_level / 100.0)))

        ins = {inp.name: inp for inp in self.sess.get_inputs()}
        self.out_names = [o.name for o in self.sess.get_outputs()]
        out_set = set(self.out_names)

        self.is_block_mode = ("out_conv_0" in out_set) and ("out_k_cache_0" in out_set)
        self.block_frames = int(ins["x_in_ri"].shape[1])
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

        # Pre-map output shapes for zero-allocation GPU IOBinding
        outs_meta = {o.name: tuple(int(d) for d in o.shape) for o in self.sess.get_outputs()}
        self._out_shapes = outs_meta

        self._state_pairs: list[tuple[str, str]] = []
        if self.is_block_mode:
            for i in range(self.n_layers):
                self._state_pairs.append((f"conv_{i}", f"out_conv_{i}"))
                self._state_pairs.append((f"ssm_{i}", f"out_ssm_{i}"))
            for j in range(self.n_attn):
                self._state_pairs.append((f"k_cache_{j}", f"out_k_cache_{j}"))
                self._state_pairs.append((f"v_cache_{j}", f"out_v_cache_{j}"))
                self._state_pairs.append((f"kv_valid_{j}", f"out_kv_valid_{j}"))

        # Pre-allocate reusable CPU input buffers for low-overhead framing
        self._x_in_buf = np.zeros((1, self.block_frames, N_BINS, 2), dtype=np.float32)
        self._x_apply_buf = np.zeros((1, self.block_frames, N_BINS, 2), dtype=np.float32)
        self._rc_buf = np.zeros((self.block_frames, self.half_hd), dtype=np.float32)
        self._rs_buf = np.zeros((self.block_frames, self.half_hd), dtype=np.float32)

        # Initialize GPU-resident IOBinding buffers (ping-pong banks 0 <-> 1) when CUDA/TRT active
        self._gpu_in: dict[str, ort.OrtValue] = {}
        self._gpu_out_small: dict[str, ort.OrtValue] = {}
        self._gpu_state_banks: list[dict[str, ort.OrtValue]] = []
        self._iobindings: list[Any] = []
        self._run_options: list[Any] = []
        self._gpu_bank: int = 0
        if self.use_cuda_iobinding:
            self._init_cuda_iobinding()

        self.reset()

    def _init_cuda_iobinding(self) -> None:
        """Pre-allocate static CUDA OrtValues & ping-pong IOBindings (0 MB PCIe state copy!)."""
        dev = "cuda"
        did = int(self.device_id)

        self._gpu_in = {
            "x_in_ri": ort.OrtValue.ortvalue_from_numpy(self._x_in_buf, dev, did),
            "x_apply_ri": ort.OrtValue.ortvalue_from_numpy(self._x_apply_buf, dev, did),
            "rope_cos": ort.OrtValue.ortvalue_from_numpy(self._rc_buf, dev, did),
            "rope_sin": ort.OrtValue.ortvalue_from_numpy(self._rs_buf, dev, did),
        }

        delta_name = self.out_names[0]
        self._gpu_out_small = {
            delta_name: ort.OrtValue.ortvalue_from_shape_and_type(self._out_shapes[delta_name], np.float32, dev, did)
        }

        if self.is_block_mode:
            # Ping-pong ALL causal state tensors (conv, ssm, k_cache, v_cache, kv_valid) 100% on VRAM!
            state_shapes: dict[str, tuple[int, ...]] = {}
            for i in range(self.n_layers):
                state_shapes[f"conv_{i}"] = self.conv_shape
                state_shapes[f"ssm_{i}"] = self.ssm_shape
            for j in range(self.n_attn):
                state_shapes[f"k_cache_{j}"] = self.k_shapes[j]
                state_shapes[f"v_cache_{j}"] = self.v_shapes[j]
                state_shapes[f"kv_valid_{j}"] = self.val_shapes[j]

            bank0 = {k: ort.OrtValue.ortvalue_from_numpy(np.zeros(sh, dtype=np.float32), dev, did) for k, sh in state_shapes.items()}
            bank1 = {k: ort.OrtValue.ortvalue_from_numpy(np.zeros(sh, dtype=np.float32), dev, did) for k, sh in state_shapes.items()}
            self._gpu_state_banks = [bank0, bank1]

            self._iobindings = []
            for src_idx in (0, 1):
                dst_idx = 1 - src_idx
                iob = self.sess.io_binding()
                for k, ov in self._gpu_in.items():
                    iob.bind_ortvalue_input(k, ov)
                for in_name, out_name in self._state_pairs:
                    iob.bind_ortvalue_input(in_name, self._gpu_state_banks[src_idx][in_name])
                    iob.bind_ortvalue_output(out_name, self._gpu_state_banks[dst_idx][in_name])
                iob.bind_ortvalue_output(delta_name, self._gpu_out_small[delta_name])
                self._iobindings.append(iob)
        else:
            # 1-frame streaming on CUDA: ping-pong `ssm_*` 100% on VRAM; keep static GPU buffers
            # for ring-buffer caches & small per-frame outputs so CUDA Graph addresses stay invariant!
            for i in range(self.n_layers):
                self._gpu_in[f"conv_{i}"] = ort.OrtValue.ortvalue_from_numpy(
                    np.zeros(self.conv_shape, dtype=np.float32), dev, did
                )
                u_name = self.out_names[1 + i]
                self._gpu_out_small[u_name] = ort.OrtValue.ortvalue_from_shape_and_type(
                    self._out_shapes[u_name], np.float32, dev, did
                )
            kv_base = 1 + 2 * self.n_layers
            for j in range(self.n_attn):
                self._gpu_in[f"k_cache_{j}"] = ort.OrtValue.ortvalue_from_numpy(
                    np.zeros(self.k_shapes[j], dtype=np.float32), dev, did
                )
                self._gpu_in[f"v_cache_{j}"] = ort.OrtValue.ortvalue_from_numpy(
                    np.zeros(self.v_shapes[j], dtype=np.float32), dev, did
                )
                self._gpu_in[f"kv_valid_{j}"] = ort.OrtValue.ortvalue_from_numpy(
                    np.zeros(self.val_shapes[j], dtype=np.float32), dev, did
                )
                kc_name = self.out_names[kv_base + 2 * j]
                vc_name = self.out_names[kv_base + 2 * j + 1]
                self._gpu_out_small[kc_name] = ort.OrtValue.ortvalue_from_shape_and_type(
                    self._out_shapes[kc_name], np.float32, dev, did
                )
                self._gpu_out_small[vc_name] = ort.OrtValue.ortvalue_from_shape_and_type(
                    self._out_shapes[vc_name], np.float32, dev, did
                )

            bank0 = {
                f"ssm_{i}": ort.OrtValue.ortvalue_from_numpy(np.zeros(self.ssm_shape, dtype=np.float32), dev, did)
                for i in range(self.n_layers)
            }
            bank1 = {
                f"ssm_{i}": ort.OrtValue.ortvalue_from_numpy(np.zeros(self.ssm_shape, dtype=np.float32), dev, did)
                for i in range(self.n_layers)
            }
            self._gpu_state_banks = [bank0, bank1]

            self._iobindings = []
            for src_idx in (0, 1):
                dst_idx = 1 - src_idx
                iob = self.sess.io_binding()
                for k, ov in self._gpu_in.items():
                    iob.bind_ortvalue_input(k, ov)
                for i in range(self.n_layers):
                    iob.bind_ortvalue_input(f"ssm_{i}", self._gpu_state_banks[src_idx][f"ssm_{i}"])
                    iob.bind_ortvalue_output(self.out_names[1 + self.n_layers + i], self._gpu_state_banks[dst_idx][f"ssm_{i}"])
                for out_name, ov in self._gpu_out_small.items():
                    iob.bind_ortvalue_output(out_name, ov)
                self._iobindings.append(iob)

        # Pair each ping-pong IOBinding with its dedicated CUDA Graph ID ("0" and "1")
        self._run_options = []
        for gid in ("0", "1"):
            ro = ort.RunOptions()
            if self.cuda_graph_enabled:
                ro.add_run_config_entry("gpu_graph_id", gid)
            self._run_options.append(ro)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "pro",
        variant: str = "int8",
        preset: str | None = None,
        threads: int = 4,
        provider: str | None = None,
        suppression_level: float = 100.0,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        *,
        device: str | None = None,
        cuda_graph: bool = True,
        trt_cache_dir: str | Path | None = None,
    ) -> "VoiceIsolator":
        """Download and load a pretrained HarmoChrono model from Hugging Face Hub.

        Always resolves the unified root `config.json` alongside the selected ONNX
        weight (`pro/model_int8.onnx`, `pro/model_block64_fp16.onnx`, etc.).

        Args:
            model_id: Preset shortcut (`"pro"` for 22.6M, `"base"` for 12.5M) or full
                Hugging Face repo ID (`"VoVanPhuc/HarmoChrono"`).
            variant: Precision/mode variant: `"int8"` (recommended CPU/edge),
                `"fp16"` (10 ms GPU streaming), `"block64_fp16"` (ultra-fast 640 ms GPU/WebGPU),
                `"fp32"`, `"int4"`, or `"auto"` (selects `"block64_fp16"` on CUDA/TensorRT, `"int8"` on CPU).
            preset: Sub-model preset (`"pro"` or `"base"`) when `model_id` is a full repo ID.
            device: Target device (`"cpu"`, `"cuda"`, `"cuda:0"`, `"tensorrt"`, `"auto"`).
            cuda_graph: Enable ONNX Runtime CUDA Graph capture/replay on NVIDIA GPUs.
            trt_cache_dir: Optional directory for cached TensorRT FP16 engines.
        """
        if model_id in DEFAULT_MODELS:
            repo_id = DEFAULT_MODELS[model_id]["repo_id"]
            sub_preset = preset or DEFAULT_MODELS[model_id]["subdir"]
        else:
            repo_id = model_id
            sub_preset = preset or "pro"

        resolved_variant = variant
        if variant == "auto":
            kind, _ = _parse_device_spec(device, provider)
            resolved_variant = "block64_fp16" if kind in ("cuda", "tensorrt") else "int8"

        if resolved_variant not in _VARIANT_FILENAMES:
            valid = list(_VARIANT_FILENAMES.keys()) + ["auto"]
            raise ValueError(f"Unknown variant '{variant}'. Expected one of: {valid}")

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

        models_cfg = cfg.get("models", {})
        onnx_map = models_cfg.get(sub_preset, {}).get("onnx_files", {}) or cfg.get("onnx_files", {})
        onnx_filename = None
        for key in _CONFIG_VARIANT_ALIASES.get(resolved_variant, (resolved_variant,)):
            if key in onnx_map:
                onnx_filename = onnx_map[key]
                break
        if not onnx_filename:
            onnx_filename = f"{sub_preset}/{_VARIANT_FILENAMES[resolved_variant]}"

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
            device=device,
            cuda_graph=cuda_graph,
            trt_cache_dir=trt_cache_dir,
        )

    @classmethod
    def from_onnx(
        cls,
        onnx_path: str | Path,
        threads: int = 4,
        provider: str | None = None,
        suppression_level: float = 100.0,
        *,
        device: str | None = None,
        cuda_graph: bool = True,
        trt_cache_dir: str | Path | None = None,
    ) -> "VoiceIsolator":
        """Load directly from a local ONNX file (100% offline)."""
        return cls(
            onnx_path=onnx_path,
            threads=threads,
            provider=provider,
            suppression_level=suppression_level,
            device=device,
            cuda_graph=cuda_graph,
            trt_cache_dir=trt_cache_dir,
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
        """Reset all streaming ring buffers, X-SSM states, GPU state banks, and OLA accumulators."""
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

        if self.use_cuda_iobinding and self._gpu_state_banks:
            # Zero-fill bank 0 in-place so GPU pointers & captured CUDA Graphs remain intact!
            self._gpu_bank = 0
            bank0 = self._gpu_state_banks[0]
            for i in range(self.n_layers):
                bank0[f"ssm_{i}"].update_inplace(self.ssms[i])
                if self.is_block_mode:
                    bank0[f"conv_{i}"].update_inplace(self.convs[i])
                else:
                    self._gpu_in[f"conv_{i}"].update_inplace(self.convs[i])
            for j in range(self.n_attn):
                if self.is_block_mode:
                    bank0[f"k_cache_{j}"].update_inplace(self.ks[j])
                    bank0[f"v_cache_{j}"].update_inplace(self.vs[j])
                    bank0[f"kv_valid_{j}"].update_inplace(self.vals[j])
                else:
                    self._gpu_in[f"k_cache_{j}"].update_inplace(self.ks[j])
                    self._gpu_in[f"v_cache_{j}"].update_inplace(self.vs[j])
                    self._gpu_in[f"kv_valid_{j}"].update_inplace(self.vals[j])

    def _run_cuda_step(self) -> None:
        idx = self._gpu_bank
        try:
            self.sess.run_with_iobinding(self._iobindings[idx], run_options=self._run_options[idx])
        except Exception:
            if not self.cuda_graph_enabled:
                raise
            # Self-healing fallback: disable CUDA Graph via gpu_graph_id=-1 while keeping GPU IOBinding
            self.cuda_graph_enabled = False
            for ro in self._run_options:
                ro.add_run_config_entry("gpu_graph_id", "-1")
            self.sess.run_with_iobinding(self._iobindings[idx], run_options=self._run_options[idx])
        self._gpu_bank = 1 - idx

    def step_block(self, block_samples: np.ndarray) -> np.ndarray:
        """Process one causal block (`block_frames * 480` samples = 640 ms for Block-64).

        Uses zero-copy on-GPU ping-pong `IOBinding` + CUDA Graph replay when running on
        NVIDIA GPUs (`CUDAExecutionProvider` / `TensorrtExecutionProvider`).
        """
        if not self.is_block_mode:
            raise RuntimeError(
                "step_block() requires a Block-N ONNX model (e.g. variant='block64_fp16'). "
                "Use step_10ms() or process_array() for 1-frame streaming models."
            )

        B = self.block_frames
        need = B * HOP_SAMPLES
        blk = np.asarray(block_samples, dtype=np.float32).reshape(-1)
        if blk.size < need:
            blk = np.pad(blk, (0, need - blk.size))
        elif blk.size > need:
            blk = blk[:need]

        # 1. Exact causal STFT + lookahead + raw alignment over all `B` frames
        raw_aligned_blk = np.empty((B, HOP_SAMPLES), dtype=np.float32)
        emit_flags = np.zeros(B, dtype=np.bool_)
        two_pi = 2.0 * math.pi

        for f in range(B):
            c = blk[f * HOP_SAMPLES : (f + 1) * HOP_SAMPLES]
            c_win = np.concatenate([self.c_hist, c])
            self.c_hist = c_win[HOP_SAMPLES:].copy()
            spec = np.fft.rfft(c_win * self.win, n=N_FFT).astype(np.complex64)
            x_f = np.stack([spec.real, spec.imag], axis=-1).astype(np.float32)
            self._x_in_buf[0, f] = x_f

            self.raw_fifo[:-HOP_SAMPLES] = self.raw_fifo[HOP_SAMPLES:]
            self.raw_fifo[-HOP_SAMPLES:] = c
            raw_aligned_blk[f] = self.raw_fifo[:HOP_SAMPLES]

            ang = (float(self.frame_pos) * self.inv_freq_f64) % two_pi
            self._rc_buf[f] = np.cos(ang).astype(np.float32)
            self._rs_buf[f] = np.sin(ang).astype(np.float32)
            self.frame_pos += 1

            self.x_fifo.append(x_f)
            if len(self.x_fifo) <= self.lookahead_frames:
                self._x_apply_buf[0, f].fill(0.0)
                emit_flags[f] = False
            else:
                self._x_apply_buf[0, f] = self.x_fifo.pop(0)
                emit_flags[f] = True

        # 2. Single ONNXRuntime execution for all `B` frames (640 ms)
        if self.use_cuda_iobinding:
            self._gpu_in["x_in_ri"].update_inplace(self._x_in_buf)
            self._gpu_in["x_apply_ri"].update_inplace(self._x_apply_buf)
            self._gpu_in["rope_cos"].update_inplace(self._rc_buf)
            self._gpu_in["rope_sin"].update_inplace(self._rs_buf)
            self._run_cuda_step()
            delta_ri = self._gpu_out_small[self.out_names[0]].numpy()
        else:
            feeds: dict[str, np.ndarray] = {
                "x_in_ri": self._x_in_buf,
                "x_apply_ri": self._x_apply_buf,
                "rope_cos": self._rc_buf,
                "rope_sin": self._rs_buf,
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
                self.convs[i] = outs[1 + i]
                self.ssms[i] = outs[1 + L + i]
            kv_base = 1 + 2 * L
            for j in range(self.n_attn):
                self.ks[j] = outs[kv_base + 3 * j]
                self.vs[j] = outs[kv_base + 3 * j + 1]
                self.vals[j] = outs[kv_base + 3 * j + 2]

        # 3. Exact causal iSTFT + OLA synthesis across all `B` frames
        out = np.zeros(need, dtype=np.float32)
        for f in range(B):
            if not emit_flags[f]:
                continue
            delta_c = delta_ri[0, f, :, 0] + 1j * delta_ri[0, f, :, 1]
            frame_t = np.fft.irfft(delta_c, n=N_FFT).astype(np.float32) * self.win
            self.ola_delta += frame_t
            out_delta = self.ola_delta[:HOP_SAMPLES] * self.inv_env
            self.ola_delta[:-HOP_SAMPLES] = self.ola_delta[HOP_SAMPLES:]
            self.ola_delta[-HOP_SAMPLES:] = 0.0
            out[f * HOP_SAMPLES : (f + 1) * HOP_SAMPLES] = np.clip(
                raw_aligned_blk[f] + self.wet * out_delta, -1.0, 1.0
            )
        return out

    def step_10ms(self, frame_480: np.ndarray) -> np.ndarray:
        """Process one 10 ms mono frame (480 samples @ 48 kHz) causally.

        Returns:
            Float32 NumPy array of shape `(480,)` containing the isolated speech frame
            (aligned to `algorithmic_delay_samples`).
        """
        if self.is_block_mode:
            raise RuntimeError(
                f"Loaded model is a Block-{self.block_frames} ({self.block_frames * 10} ms/call) ONNX. "
                "Use process_array()/process_file()/step_block(), or load variant='fp16'/'int8' for 10 ms step_10ms() streaming."
            )

        c = np.asarray(frame_480, dtype=np.float32).reshape(-1)
        if c.size < HOP_SAMPLES:
            c = np.pad(c, (0, HOP_SAMPLES - c.size))
        elif c.size > HOP_SAMPLES:
            c = c[:HOP_SAMPLES]

        c_win = np.concatenate([self.c_hist, c])
        self.c_hist = c_win[HOP_SAMPLES:].copy()
        mic_spec = np.fft.rfft(c_win * self.win, n=N_FFT).astype(np.complex64)
        x_f = np.stack([mic_spec.real, mic_spec.imag], axis=-1).astype(np.float32)
        self._x_in_buf[0, 0] = x_f

        self.raw_fifo[:-HOP_SAMPLES] = self.raw_fifo[HOP_SAMPLES:]
        self.raw_fifo[-HOP_SAMPLES:] = c
        raw_aligned = self.raw_fifo[:HOP_SAMPLES].copy()

        ang = (float(self.frame_pos) * self.inv_freq_f64) % (2.0 * math.pi)
        self._rc_buf[0] = np.cos(ang).astype(np.float32)
        self._rs_buf[0] = np.sin(ang).astype(np.float32)
        self.frame_pos += 1

        self.x_fifo.append(x_f)
        if len(self.x_fifo) <= self.lookahead_frames:
            self._x_apply_buf.fill(0.0)
            emit = False
        else:
            self._x_apply_buf[0, 0] = self.x_fifo.pop(0)
            emit = True

        L = self.n_layers
        kv_base = 1 + 2 * L

        if self.use_cuda_iobinding:
            self._gpu_in["x_in_ri"].update_inplace(self._x_in_buf)
            self._gpu_in["x_apply_ri"].update_inplace(self._x_apply_buf)
            self._gpu_in["rope_cos"].update_inplace(self._rc_buf)
            self._gpu_in["rope_sin"].update_inplace(self._rs_buf)
            self._run_cuda_step()

            delta_ri = self._gpu_out_small[self.out_names[0]].numpy()
            for i in range(L):
                u_cur = self._gpu_out_small[self.out_names[1 + i]].numpy()
                self.convs[i][:, :, :-1] = self.convs[i][:, :, 1:]
                self.convs[i][:, :, -1] = u_cur
                self._gpu_in[f"conv_{i}"].update_inplace(self.convs[i])
            for j in range(self.n_attn):
                sj = self.slots[j]
                self.ks[j][:, :, sj : sj + 1, :] = self._gpu_out_small[self.out_names[kv_base + 2 * j]].numpy()
                self.vs[j][:, :, sj : sj + 1, :] = self._gpu_out_small[self.out_names[kv_base + 2 * j + 1]].numpy()
                self.vals[j][0, 0, 0, sj] = 1.0
                self.slots[j] = (sj + 1) % self.w_pasts[j]
                self._gpu_in[f"k_cache_{j}"].update_inplace(self.ks[j])
                self._gpu_in[f"v_cache_{j}"].update_inplace(self.vs[j])
                self._gpu_in[f"kv_valid_{j}"].update_inplace(self.vals[j])
        else:
            feeds: dict[str, np.ndarray] = {
                "x_in_ri": self._x_in_buf,
                "x_apply_ri": self._x_apply_buf,
                "rope_cos": self._rc_buf,
                "rope_sin": self._rs_buf,
            }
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
        min_frames = (len48 + pad_rem) // HOP_SAMPLES + FLUSH_FRAMES + self.lookahead_frames

        if self.is_block_mode:
            B = self.block_frames
            n_blocks = int(math.ceil(min_frames / float(B)))
            total_samples = n_blocks * B * HOP_SAMPLES
            xp = np.pad(x48, (0, total_samples - len48))
            blk_stride = B * HOP_SAMPLES
            chunks = [
                self.step_block(xp[b * blk_stride : (b + 1) * blk_stride])
                for b in range(n_blocks)
            ]
        else:
            total_samples = min_frames * HOP_SAMPLES
            xp = np.pad(x48, (0, total_samples - len48))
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
