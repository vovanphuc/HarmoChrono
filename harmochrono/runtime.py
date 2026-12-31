"""Causal ONNX streaming runtime shared by the HarmoChrono models."""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

if __package__:
    from .audio import FULLBAND, StreamingResampler, preset_config, resolve_geometry
    from .version import __version__
else:  # Used by the standalone modeling_torch benchmark.
    from audio import FULLBAND, StreamingResampler, preset_config, resolve_geometry
    from version import __version__

SAMPLE_RATE = 48_000
N_FFT = 2048
HOP_SAMPLES = 480  # 10.0 ms hop @ 48 kHz
N_BINS = N_FFT // 2 + 1  # 1025 bins
PAD_LEFT = N_FFT - HOP_SAMPLES  # 1568 samples = 32.67 ms strict causal STFT delay
FLUSH_FRAMES = 4

DEFAULT_REPO_ID = "VoVanPhuc/HarmoChrono"
V2_REPO_ID = "VoVanPhuc/HarmoChrono-v2"  # Apache 2.0 weights

DEFAULT_MODELS = {
    name: {"repo_id": V2_REPO_ID if name == "lite_16k" else DEFAULT_REPO_ID, "subdir": name, "task": task}
    for task, names in (
        ("clean", ("base", "pro", "base_16k", "pro_16k", "se_base_48k", "se_pro_48k", "lite_16k")),
        ("separate", ("sep_base_48k", "sep_pro_48k")),
        ("lock", ("tse_16k",)),
    )
    for name in names
}

_VARIANT_FILENAMES = {
    "int8_stem": "model_int8_stem.onnx",
    **{f"webgpu_b{b}_{p}": f"model_wgpu_b{b}_{p}.onnx" for b in (4, 8) for p in ("fp16", "fp32")},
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
    return FULLBAND.hann()


def exact_ola_inv_env() -> np.ndarray:
    return FULLBAND.inverse_envelope()


def _resample_audio(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample a complete mono waveform with the same FIR used for streams."""
    return StreamingResampler(src_sr, dst_sr).push(wav, final=True)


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
        cache_dir = (
            Path(trt_cache_dir) if trt_cache_dir else (Path(tempfile.gettempdir()) / "harmochrono_trt_cache")
        )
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


class _StreamingModel:
    """Share the ONNX state contract, DSP and model resolver across tasks."""

    task = "clean"
    default_preset = "pro"
    channels = 1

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
        attenuation_limit_db: float | None = None,
        input_gain_guard: bool = False,
    ) -> None:
        self.config = config or {}
        self._open_session(onnx_path, threads, provider, device, cuda_graph, trt_cache_dir)
        self._set_level(suppression_level, attenuation_limit_db, input_gain_guard)
        self._bind_graph()
        self.reset()

    def _open_session(self, onnx_path, threads, provider, device, cuda_graph, trt_cache_dir) -> None:
        self.onnx_path = Path(onnx_path)
        target_kind, self.device_id = _parse_device_spec(device, provider)
        # INT8/INT4 quantized MatMulInteger graphs run slower on CUDA due to CPU fallback splits;
        # when user explicitly asked for `device="auto"`, keep INT8/INT4 on fast CPU SIMD.
        if (device or "").strip().lower() == "auto" and _is_quantized_int_path(self.onnx_path):
            target_kind = "cpu"

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # Voice Lock FP32 diverged from CPU with CUDA Graph replay on RTX 5090
        # and ORT 1.23.2. Keep GPU I/O binding and use full FP32 on both exports.
        lock_fp32 = (
            self.task == "lock"
            and target_kind == "cuda"
            and self.onnx_path.name in ("model.onnx", "model_wgpu_b8_fp32.onnx")
        )
        want_cuda_graph = (
            not lock_fp32
            and bool(cuda_graph)
            and target_kind == "cuda"
            and not _is_quantized_int_path(self.onnx_path)
        )
        providers = _build_providers(
            target_kind=target_kind,
            device_id=self.device_id,
            provider=provider,
            enable_cuda_graph=want_cuda_graph,
            trt_cache_dir=trt_cache_dir,
        )

        if lock_fp32:
            providers[0][1]["use_tf32"] = 0
        self.cuda_graph_enabled = False
        try:
            self.sess = ort.InferenceSession(str(self.onnx_path), so, providers=providers)
            self.cuda_graph_enabled = want_cuda_graph and (
                "CUDAExecutionProvider" in self.sess.get_providers()
            )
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
        self.use_cuda_iobinding = self.active_provider in (
            "CUDAExecutionProvider",
            "TensorrtExecutionProvider",
        )

    def _set_level(self, suppression_level, attenuation_limit_db, input_gain_guard) -> None:
        if not math.isfinite(suppression_level):
            raise ValueError("suppression_level must be finite")
        self.wet = float(max(0.0, min(1.0, suppression_level / 100.0)))

        if attenuation_limit_db is not None:
            if not math.isfinite(attenuation_limit_db) or attenuation_limit_db < 0:
                raise ValueError("attenuation_limit_db must be finite and nonnegative")
            self.wet = min(self.wet, 1.0 - 10.0 ** (-attenuation_limit_db / 20.0))
        self.input_gain_guard = input_gain_guard

    def _bind_graph(self) -> None:
        """Read the streaming contract of the HarmoChrono graphs: state names, shapes and audio geometry."""
        ins = {inp.name: inp for inp in self.sess.get_inputs()}
        if "film" in ins:
            raise ValueError("This is a Lite model. Use LiteIsolator")
        self.out_names = [o.name for o in self.sess.get_outputs()]
        outs = {o.name: o for o in self.sess.get_outputs()}
        kind = "separate" if "m_in_ri" in ins else "lock" if "e_spk" in ins else "clean"
        if kind != self.task:
            raise ValueError(f"This is a {kind} model, incompatible with {self.task}")
        self._spectra = ("m", "s") if self.channels == 2 else ("x",)
        self.block_frames = int(ins[self._spectra[0] + "_in_ri"].shape[1])
        self.is_block_mode = self.block_frames > 1
        # TSE B1 emits all next states, unlike the B1 ring-buffer speech and music graphs.
        self._full_state = "out_conv_0" in outs and "out_k_cache_0" in outs
        if (self.is_block_mode or kind == "lock") and not self._full_state:
            raise ValueError("Expected full streaming state outputs")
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
        if kind == "separate" and "lookahead_frames" not in meta:
            # Released B1 stereo graphs have no timing metadata. Base and Pro differ.
            inferred = {(6, 384): 2, (8, 480): 4}.get((self.n_layers, self.conv_shape[1]))
            if inferred is None and "lookahead_frames" not in self.config:
                raise ValueError("Stereo graph requires explicit lookahead_frames")
            if inferred is not None:
                meta = {**meta, "lookahead_frames": inferred}
        self.geometry, self.lookahead_frames = resolve_geometry(
            meta, self.config, ins, outs, self.is_block_mode
        )
        self.sample_rate = self.geometry.sample_rate
        self.hop_samples = self.geometry.hop_length
        self.n_fft = self.geometry.n_fft
        self.n_bins = self.geometry.n_bins
        self.pad_left = self.geometry.pad_left
        self.flush_frames = self.geometry.flush_frames
        self.win = self.geometry.hann()
        self.inv_env = self.geometry.inverse_envelope()

        self._state_shapes = {
            k: tuple(int(d) for d in v.shape)
            for k, v in ins.items()
            if k.startswith(("conv_", "ssm_", "k_cache_", "v_cache_", "kv_valid_"))
        }
        self._inputs = {
            k: np.zeros(v.shape, dtype=np.float32) for k, v in ins.items() if k not in self._state_shapes
        }
        self._next_state = {}
        for key, shape in self._state_shapes.items():
            if self._full_state or key.startswith("ssm_"):
                name = "out_" + key
                if name not in outs and key.startswith("ssm_"):
                    name = key.replace("ssm_", "ssm_out_")
                if name not in outs or tuple(outs[name].shape) != shape:
                    raise ValueError(f"Incompatible next state for {key}")
                self._next_state[key] = name
        self._gpu_bank = 0
        if self.use_cuda_iobinding:
            self._init_cuda_iobinding(outs)

    def _init_cuda_iobinding(self, outs):
        """Keep full recurrent tensors in alternating banks at stable GPU addresses."""
        dev = ("cuda", self.device_id)

        def allocate(shape):
            return ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, *dev)

        self._gpu_in = {k: allocate(v.shape) for k, v in self._inputs.items()}
        self._gpu_in.update(
            {k: allocate(s) for k, s in self._state_shapes.items() if k not in self._next_state}
        )
        self._gpu_out_small = {
            k: allocate(tuple(v.shape)) for k, v in outs.items() if k not in self._next_state.values()
        }
        self._gpu_state_banks = [
            {k: allocate(self._state_shapes[k]) for k in self._next_state} for _ in range(2)
        ]
        self._iobindings, self._run_options = [], []
        for bank in (0, 1):
            binding = self.sess.io_binding()
            for k, v in self._gpu_in.items():
                binding.bind_ortvalue_input(k, v)
            for k, v in self._gpu_out_small.items():
                binding.bind_ortvalue_output(k, v)
            for k, name in self._next_state.items():
                binding.bind_ortvalue_input(k, self._gpu_state_banks[bank][k])
                binding.bind_ortvalue_output(name, self._gpu_state_banks[1 - bank][k])
            self._iobindings.append(binding)
            opts = ort.RunOptions()
            if self.cuda_graph_enabled:
                opts.add_run_config_entry("gpu_graph_id", str(bank))
            self._run_options.append(opts)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str | None = None,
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
        attenuation_limit_db: float | None = None,
        input_gain_guard: bool = False,
    ) -> _StreamingModel:
        """Load a supported preset or an explicit repo ID and preset pair."""
        model_id = model_id or cls.default_preset
        repo_id = DEFAULT_MODELS.get(model_id, {}).get("repo_id", model_id)
        sub_preset = preset or (model_id if model_id in DEFAULT_MODELS else cls.default_preset)
        task = DEFAULT_MODELS.get(sub_preset, {}).get("task")
        if task and task != cls.task:
            api = {"separate": "MusicSeparator", "lock": "VoiceLock", "clean": "VoiceIsolator"}[task]
            raise ValueError(f"Use {api} for {sub_preset}")
        resolved_variant = {"webgpu_block64_fp16": "block64_fp16"}.get(variant, variant)
        if variant == "auto":
            kind, _ = _parse_device_spec(device, provider)
            resolved_variant = "block64_fp16" if kind in ("cuda", "tensorrt") else "int8"

        if resolved_variant not in _VARIANT_FILENAMES:
            valid = list(_VARIANT_FILENAMES.keys()) + ["auto"]
            raise ValueError(f"Unknown variant '{variant}'. Expected one of: {valid}")

        options = {
            "repo_id": repo_id,
            "revision": revision,
            "cache_dir": cache_dir,
            "token": token,
            "user_agent": {"library": "harmochrono", "version": __version__},
        }
        cfg_file = Path(hf_hub_download(filename="config.json", **options))
        if cfg_file.parent.parent.name == "snapshots":
            options["revision"] = cfg_file.parent.name  # fetch all artifacts from this snapshot
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        selected = preset_config(cfg, sub_preset, resolved_variant)
        onnx_map = selected.get("onnx_files", {})
        keys = _CONFIG_VARIANT_ALIASES.get(resolved_variant, (resolved_variant,))
        onnx_filename = next((onnx_map[k] for k in keys if k in onnx_map), None)
        if not onnx_filename:
            # Pro B8 was published before the Hub config acquired its entries.
            pro_b8 = (
                repo_id == DEFAULT_REPO_ID
                and sub_preset == "pro"
                and resolved_variant.startswith("webgpu_b8_")
                and cfg.get("version") == "1.2.0"
            )
            if onnx_map and not pro_b8:
                raise ValueError(f"{resolved_variant} is unavailable for {sub_preset}")
            onnx_filename = f"{sub_preset}/{_VARIANT_FILENAMES[resolved_variant]}"

        api = cls
        if sub_preset.startswith("lite"):
            from .lite import LiteIsolator as api
        onnx_path = hf_hub_download(filename=onnx_filename, **options)
        model = api(
            onnx_path=onnx_path,
            threads=threads,
            provider=provider,
            suppression_level=suppression_level,
            attenuation_limit_db=attenuation_limit_db,
            input_gain_guard=input_gain_guard,
            config=selected,
            device=device,
            cuda_graph=cuda_graph,
            trt_cache_dir=trt_cache_dir,
        )

        if hasattr(model, "enroll"):
            encoder = selected.get("speaker_encoder", "speakers/campp_192.onnx")
            model._encoder_path = lambda: hf_hub_download(filename=encoder, **options)
        if sub_preset.startswith("lite"):
            model._enroller_path = lambda: hf_hub_download(filename=f"{sub_preset}/model_enroll.onnx", **options)
        return model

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
        attenuation_limit_db: float | None = None,
        input_gain_guard: bool = False,
    ) -> _StreamingModel:
        """Load directly from a local ONNX file (100% offline)."""
        return cls(
            onnx_path=onnx_path,
            threads=threads,
            provider=provider,
            suppression_level=suppression_level,
            attenuation_limit_db=attenuation_limit_db,
            input_gain_guard=input_gain_guard,
            device=device,
            cuda_graph=cuda_graph,
            trt_cache_dir=trt_cache_dir,
        )

    @property
    def algorithmic_delay_samples(self) -> int:
        return self.pad_left + self.lookahead_frames * self.hop_samples

    @property
    def algorithmic_delay_ms(self) -> float:
        return 1000.0 * self.algorithmic_delay_samples / float(self.sample_rate)

    def state_ram_mb(self) -> dict[str, float]:
        """Estimated single-bank streaming state in MB, excluding the ONNX session."""
        kv_tot = sum(
            (np.prod(self.k_shapes[j]) + np.prod(self.v_shapes[j]) + np.prod(self.val_shapes[j])) * 4
            for j in range(self.n_attn)
        )
        ssm = self.n_layers * np.prod(self.ssm_shape) * 4
        conv = self.n_layers * np.prod(self.conv_shape) * 4
        stft = (
            self.pad_left
            + self.n_fft
            + (self.pad_left + (1 + self.lookahead_frames) * self.hop_samples)
            + (self.lookahead_frames + 1) * self.n_bins * 2
        ) * 4
        stft *= self.channels
        tot = kv_tot + ssm + conv + stft
        return {
            "kv_cache_fp32_mb": round(float(kv_tot) / 1e6, 3),
            "ssm_state_fp32_mb": round(float(ssm) / 1e6, 3),
            "conv_cache_fp32_mb": round(float(conv) / 1e6, 3),
            "stft_ola_fp32_mb": round(float(stft) / 1e6, 3),
            "total_fp32_mb": round(float(tot) / 1e6, 3),
            "total_fp16_mb": round(float(tot) * 0.5 / 1e6, 3),
        }

    @property
    def streaming_delay_ms(self):
        """Worst-case framing delay before inference, including block collection."""
        return self.algorithmic_delay_ms + (self.block_frames - 1) * 10

    def reset(self):
        """Drop temporal state. Voice Lock retains its enrolled speaker."""
        self.c_hist = np.zeros((self.channels, self.pad_left), np.float32)
        self.ola_delta = np.zeros((self.channels, self.n_fft), np.float32)
        self._gain = self._next_gain = 1.0
        self._gain_fifo = np.ones(self.algorithmic_delay_samples + self.hop_samples, np.float32)
        self.raw_fifo = np.zeros((self.channels, len(self._gain_fifo)), np.float32)
        self.slots = [0] * self.n_attn
        self.x_fifo = []
        self.frame_pos = 0
        self._state = {}
        self._gpu_bank = 0
        for name, shape in self._state_shapes.items():
            zero = np.zeros(shape, np.float32)
            if not self.use_cuda_iobinding or name not in self._next_state:
                self._state[name] = zero
            else:
                self._gpu_state_banks[0][name].update_inplace(zero)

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

    def _guard(self, c: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if not self.input_gain_guard:
            return c, None
        # Only past hops set the current gain. Smooth each transition and undo
        # it on the corresponding output samples, even for non-hop-aligned delays.
        gain = np.linspace(self._gain, self._next_gain, self.hop_samples, dtype=np.float32)
        self._gain = self._next_gain
        rms = float(np.sqrt(np.mean(c * c)))
        target = min(10.0, max(1.0, 0.04 / max(rms, 1e-6))) if rms > 1e-5 else 1.0
        self._next_gain += (target - self._next_gain) * (0.12 if target > self._gain else 0.55)
        self._gain_fifo[: -self.hop_samples] = self._gain_fifo[self.hop_samples :]
        self._gain_fifo[-self.hop_samples :] = gain
        return c * gain, self._gain_fifo[: self.hop_samples].copy()

    def _blend(self, raw, delta, aligned_gain):
        mixed = raw + self.wet * delta
        if aligned_gain is not None:
            mixed /= aligned_gain
        if not np.isfinite(mixed).all():
            raise FloatingPointError("Non-finite model output. Reset the stream before reusing it.")
        return np.clip(mixed, -1.0, 1.0).astype(np.float32)

    def _infer(self):
        feeds = {**self._inputs, **self._state}
        if self.use_cuda_iobinding:
            for key, buf in feeds.items():
                self._gpu_in[key].update_inplace(buf)
            self._run_cuda_step()
            result = {k: v.numpy() for k, v in self._gpu_out_small.items()}
        else:
            result = dict(zip(self.out_names, self.sess.run(self.out_names, feeds)))
            for key, name in self._next_state.items():
                self._state[key] = result[name]
        if not self._full_state:
            for i in range(self.n_layers):
                conv = self._state[f"conv_{i}"]
                conv[..., :-1] = conv[..., 1:]
                conv[..., -1] = result[f"u_cur_{i}"]
            for j, slot in enumerate(self.slots):
                for which in ("k", "v"):
                    self._state[f"{which}_cache_{j}"][:, :, slot : slot + 1] = result[f"{which}_cur_{j}"]
                self._state[f"kv_valid_{j}"][0, 0, 0, slot] = 1.0
                self.slots[j] = (slot + 1) % self.w_pasts[j]
        return result

    def _process(self, samples):
        """Run one graph invocation. DSP layout is (channels, samples)."""
        b, h = self.block_frames, self.hop_samples
        if not np.isfinite(samples).all():
            raise ValueError("Non-finite input audio")
        aligned = np.zeros((b, self.channels, h), np.float32)
        gains = []
        warmup = max(0, self.lookahead_frames - self.frame_pos)
        for f in range(b):
            raw, gain = self._guard(samples[:, f * h : (f + 1) * h])
            gains.append(gain)
            self.raw_fifo[:, :-h] = self.raw_fifo[:, h:]
            self.raw_fifo[:, -h:] = raw
            aligned[f] = self.raw_fifo[:, :h]
            if self.channels == 2:
                raw = np.stack((raw[0] + raw[1], raw[0] - raw[1])) * 0.5
            window = np.concatenate((self.c_hist, raw), axis=1)
            self.c_hist[:] = window[:, h:]
            spec = np.fft.rfft(window * self.win, axis=1).astype(np.complex64)
            ri = np.stack((spec.real, spec.imag), axis=-1)
            self.x_fifo.append(ri)
            delayed = self.x_fifo.pop(0) if len(self.x_fifo) > self.lookahead_frames else None
            for ch, prefix in enumerate(self._spectra):
                self._inputs[prefix + "_in_ri"][0, f] = ri[ch]
                self._inputs[prefix + "_apply_ri"][0, f] = delayed[ch] if delayed is not None else 0
            angle = (self.frame_pos * self.inv_freq_f64) % (2.0 * math.pi)
            self._inputs["rope_cos"][f] = np.cos(angle)
            self._inputs["rope_sin"][f] = np.sin(angle)
            self.frame_pos += 1

        result = self._infer()
        names = ("delta_vm_ri", "delta_vs_ri") if self.channels == 2 else ("delta_ri",)
        delta = np.stack([result[k].reshape(b, self.n_bins, 2) for k in names])
        frames = np.fft.irfft(delta[..., 0] + 1j * delta[..., 1], n=self.n_fft, axis=-1)
        frames = frames.astype(np.float32) * self.win
        corrections = np.zeros_like(aligned)
        for f in range(warmup, b):
            self.ola_delta += frames[:, f]
            corrections[f] = self.ola_delta[:, :h] * self.inv_env
            self.ola_delta[:, :-h] = self.ola_delta[:, h:]
            self.ola_delta[:, -h:] = 0
        return self._synthesize(aligned, corrections, gains, result)

    def step_10ms(self, frame_480):
        """Process one native 10 ms hop. Stereo uses (480, 2)."""
        if self.is_block_mode:
            raise RuntimeError(f"Use step_block() with this Block-{self.block_frames} graph")
        return self._step(frame_480)

    def step_block(self, block_samples):
        """Process one block of block_frames * hop_samples samples per channel."""
        if not self.is_block_mode:
            raise RuntimeError("Use step_10ms() with a single-frame graph")
        return self._step(block_samples)

    def flush(self):
        """Drain the delayed tail of a native stream, then reset its temporal state."""
        stride = self.hop_samples * self.block_frames
        n = self.algorithmic_delay_samples if self.frame_pos else 0
        zeros = np.zeros((stride, 2) if self.channels == 2 else stride, np.float32)
        chunks = [self._step(zeros) for _ in range(math.ceil(n / stride))]
        self.reset()
        if self.channels == 2:
            return tuple(np.concatenate([zeros[:0]] + [pair[i] for pair in chunks])[:n] for i in range(2))
        return np.concatenate([zeros[:0]] + chunks)[:n]


class VoiceIsolator(_StreamingModel):
    """16 or 48 kHz voice isolation and Heavy SE with optional input gain control."""

    def _step(self, samples):
        x = np.asarray(samples, np.float32).reshape(-1)
        n = self.hop_samples * self.block_frames
        if x.size < n:
            x = np.pad(x, (0, n - x.size))
        return self._process(x[:n][None, :])

    def _synthesize(self, raw, correction, gains, result):
        gain = np.concatenate(gains) if self.input_gain_guard else None
        return self._blend(raw.reshape(-1), correction.reshape(-1), gain)

    def process_array(
        self,
        wav: np.ndarray,
        sample_rate: int | None = None,
        preserve_sample_rate: bool = True,
    ) -> np.ndarray:
        """Isolate a waveform with file delay compensated. Default to the model's native rate."""
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=-1)
        orig_sr = self.sample_rate if sample_rate is None else int(sample_rate)
        orig_len = x.size
        native = _resample_audio(x, orig_sr, self.sample_rate)

        self.reset()
        n_native = native.size
        pad_rem = (self.hop_samples - (n_native % self.hop_samples)) % self.hop_samples
        min_frames = (n_native + pad_rem) // self.hop_samples + self.flush_frames + self.lookahead_frames

        if self.is_block_mode:
            B = self.block_frames
            n_blocks = math.ceil(min_frames / float(B))
            total_samples = n_blocks * B * self.hop_samples
            xp = np.pad(native, (0, total_samples - n_native))
            blk_stride = B * self.hop_samples
            chunks = [self.step_block(xp[b * blk_stride : (b + 1) * blk_stride]) for b in range(n_blocks)]
        else:
            total_samples = min_frames * self.hop_samples
            xp = np.pad(native, (0, total_samples - n_native))
            chunks = [
                self.step_10ms(xp[off : off + self.hop_samples])
                for off in range(0, xp.size, self.hop_samples)
            ]

        all_samples = np.concatenate(chunks)
        delay = self.algorithmic_delay_samples
        enhanced = all_samples[delay : delay + n_native].astype(np.float32)

        if preserve_sample_rate and orig_sr != self.sample_rate:
            y_out = _resample_audio(enhanced, self.sample_rate, orig_sr)
            if y_out.size < orig_len:
                y_out = np.pad(y_out, (0, orig_len - y_out.size))
            return np.clip(y_out[:orig_len], -1.0, 1.0).astype(np.float32)
        return np.clip(enhanced, -1.0, 1.0).astype(np.float32)

    def process_file_streaming(
        self,
        in_path: str | Path,
        out_path: str | Path,
        *,
        preserve_sample_rate: bool = True,
        output_sample_rate: int | None = None,
        block_samples: int = 16384,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        """Stream a file to disk with one reset and one final flush.

        Returns input/output sample counts and rates. Progress reports input
        frames read. The destination is replaced after a successful close.
        """
        import soundfile as sf

        src, dst = Path(in_path), Path(out_path)
        if src.resolve() == dst.resolve() or (dst.exists() and dst.samefile(src)):
            raise ValueError("Use distinct input and output files")
        if block_samples <= 0:
            raise ValueError("block_samples must be positive")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            staging = Path(tmp) / ("output" + dst.suffix)
            with sf.SoundFile(src) as source:
                sr, frames = source.samplerate, len(source)
                out_sr = (
                    output_sample_rate
                    if output_sample_rate is not None
                    else (sr if preserve_sample_rate else self.sample_rate)
                )
                up = StreamingResampler(sr, self.sample_rate)
                down = StreamingResampler(self.sample_rate, out_sr)
                expected = (frames * out_sr + sr - 1) // sr
                count = 0
                with sf.SoundFile(staging, "w", samplerate=out_sr, channels=1, subtype="PCM_16") as sink:

                    def blocks():
                        for arr in source.blocks(blocksize=block_samples, dtype="float32", always_2d=True):
                            yield up.push(arr.mean(axis=1))
                            if progress:
                                progress(source.tell(), frames)
                        yield up.push(np.empty(0, dtype=np.float32), final=True)

                    def write(samples):
                        nonlocal count
                        data = samples[: expected - count]
                        if len(data):
                            if not np.isfinite(data).all():
                                raise FloatingPointError("Non-finite enhanced audio")
                            sink.write(np.clip(data, -1.0, 1.0))
                            count += len(data)

                    for y in self._stream_blocks(blocks()):
                        write(down.push(y))
                    write(down.push(np.empty(0, dtype=np.float32), final=True))
                    if count != expected:
                        raise RuntimeError(f"Expected {expected} output samples, wrote {count}")
            staging.replace(dst)
        return {"input_frames": frames, "input_rate": sr, "output_frames": count, "output_rate": out_sr}

    def _stream_blocks(self, chunks):
        """Yield aligned audio, bounded by one transfer chunk and the model delay."""
        self.reset()
        stride = self.block_frames * self.hop_samples
        step = self.step_block if self.is_block_mode else self.step_10ms
        carry = np.empty(0, dtype=np.float32)
        skip = self.algorithmic_delay_samples
        for chunk in chunks:
            x = np.concatenate((carry, chunk)) if carry.size else chunk
            end = len(x) // stride * stride
            carry = x[end:].copy()
            if end:
                out = np.empty(end, dtype=np.float32)
                for off in range(0, end, stride):
                    out[off : off + stride] = step(x[off : off + stride])
                cut = min(skip, end)
                skip -= cut
                if cut < end:
                    yield out[cut:]
        # Match process_array even when the pad and the final partial hop
        # could fit within a single hop. This also leaves identical EOF state.
        needed = len(carry) + self.algorithmic_delay_samples
        hops = (len(carry) + self.hop_samples - 1) // self.hop_samples
        hops += self.flush_frames + self.lookahead_frames
        blocks = (hops + self.block_frames - 1) // self.block_frames
        padded = np.pad(carry, (0, blocks * stride - len(carry)))
        for off in range(0, padded.size, stride):
            out = step(padded[off : off + stride])
            cut = min(skip, stride)
            skip -= cut
            if off + cut < needed:
                yield out[cut : needed - off]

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
        out_sr = sr if preserve_sample_rate else self.sample_rate
        if out_path is not None:
            out_p = Path(out_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_p), out, out_sr, subtype="PCM_16")
        return out, out_sr
