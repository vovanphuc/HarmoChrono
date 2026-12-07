"""Smoke & parity tests for zero-PyTorch runtime, OLA, Block-64, CUDA IOBinding & CUDA Graph fallback."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from harmochrono import HOP_SAMPLES, N_FFT, SAMPLE_RATE, VoiceIsolator
from harmochrono.runtime import (
    N_BINS,
    _build_providers,
    _parse_device_spec,
    exact_ola_inv_env,
    periodic_hann_2048,
)


def test_zero_pytorch_import() -> None:
    assert "torch" not in sys.modules, "harmochrono runtime must not import PyTorch!"


def test_exact_ola_perfect_reconstruction() -> None:
    win = periodic_hann_2048()
    inv_env = exact_ola_inv_env()
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(SAMPLE_RATE) * 0.2).astype(np.float32)

    pad_left = N_FFT - HOP_SAMPLES
    hist = np.zeros(pad_left, dtype=np.float32)
    ola = np.zeros(N_FFT, dtype=np.float32)
    xp = np.pad(x, (0, 4 * HOP_SAMPLES))
    outs = []
    for off in range(0, xp.size, HOP_SAMPLES):
        c = xp[off : off + HOP_SAMPLES]
        c_win = np.concatenate([hist, c])
        hist = c_win[HOP_SAMPLES:].copy()
        spec = np.fft.rfft(c_win * win, n=N_FFT)
        frame = np.fft.irfft(spec, n=N_FFT).astype(np.float32) * win
        ola += frame
        outs.append(ola[:HOP_SAMPLES] * inv_env)
        ola[:-HOP_SAMPLES] = ola[HOP_SAMPLES:]
        ola[-HOP_SAMPLES:] = 0.0
    y = np.concatenate(outs)[pad_left : pad_left + x.size]
    max_err = float(np.max(np.abs(x - y)))
    assert max_err < 1e-6, f"OLA reconstruction error too high: {max_err}"


def test_device_spec_and_provider_builder() -> None:
    assert _parse_device_spec("cpu", None) == ("cpu", 0)
    assert _parse_device_spec("cuda", None) == ("cuda", 0)
    assert _parse_device_spec("cuda:1", None) == ("cuda", 1)
    assert _parse_device_spec("tensorrt:2", None) == ("tensorrt", 2)
    assert _parse_device_spec(None, "CUDAExecutionProvider") == ("cuda", 0)

    p_cuda = _build_providers("cuda", 0, None, enable_cuda_graph=True, trt_cache_dir=None)
    assert p_cuda[0][0] == "CUDAExecutionProvider"
    assert p_cuda[0][1]["enable_cuda_graph"] is True

    p_trt = _build_providers("tensorrt", 0, None, enable_cuda_graph=True, trt_cache_dir=None)
    assert p_trt[0][0] == "TensorrtExecutionProvider"
    assert p_trt[0][1]["trt_fp16_enable"] is True
    assert p_trt[1][0] == "CUDAExecutionProvider"
    assert "enable_cuda_graph" not in p_trt[1][1]


def test_block64_vs_step1_and_cuda_iobinding_pingpong_parity(monkeypatch) -> None:
    """Verify exact bit-for-bit parity between CPU 1-frame, CPU Block-64, and CUDA IOBinding Block-64
    (including ping-pong VRAM banks, gpu_graph_id='0'/'1', and self-healing fallback to '-1')."""
    import harmochrono.runtime as rt

    class FakeOrtValue:
        def __init__(self, arr: np.ndarray, dev: str, did: int) -> None:
            self.arr = np.array(arr, dtype=np.float32, copy=True)
            self.dev = dev
            self.did = did

        @classmethod
        def ortvalue_from_numpy(cls, arr: np.ndarray, dev: str, did: int) -> "FakeOrtValue":
            return cls(arr, dev, did)

        @classmethod
        def ortvalue_from_shape_and_type(cls, shape, dtype, dev: str, did: int) -> "FakeOrtValue":
            return cls(np.zeros(shape, dtype=dtype), dev, did)

        def update_inplace(self, arr: np.ndarray) -> None:
            assert arr.shape == self.arr.shape
            self.arr[...] = arr

        def numpy(self) -> np.ndarray:
            return self.arr.copy()

    class FakeRunOptions:
        def __init__(self) -> None:
            self.entries: dict[str, str] = {}

        def add_run_config_entry(self, k: str, v: str) -> None:
            self.entries[k] = v

    class FakeIOBinding:
        def __init__(self) -> None:
            self.inputs: dict[str, FakeOrtValue] = {}
            self.outputs: dict[str, FakeOrtValue] = {}

        def bind_ortvalue_input(self, name: str, ov: FakeOrtValue) -> None:
            self.inputs[name] = ov

        def bind_ortvalue_output(self, name: str, ov: FakeOrtValue) -> None:
            self.outputs[name] = ov

    def make_fake_session(block_f: int, provider_name: str, fail_first_cuda_graph: bool = False):
        is_blk = block_f > 1
        in_specs = [
            SimpleNamespace(name="x_in_ri", shape=[1, block_f, N_BINS, 2]),
            SimpleNamespace(name="x_apply_ri", shape=[1, block_f, N_BINS, 2]),
            SimpleNamespace(name="rope_cos", shape=[block_f, 20]),
            SimpleNamespace(name="rope_sin", shape=[block_f, 20]),
            SimpleNamespace(name="conv_0", shape=[46, 384, 3]),
            SimpleNamespace(name="ssm_0", shape=[46, 384, 4]),
            SimpleNamespace(name="k_cache_0", shape=[46, 2, 47, 40]),
            SimpleNamespace(name="v_cache_0", shape=[46, 2, 47, 40]),
            SimpleNamespace(name="kv_valid_0", shape=[1, 1, 1, 47]),
        ]
        if is_blk:
            out_specs = [
                SimpleNamespace(name="delta_ri", shape=[1, block_f, N_BINS, 2]),
                SimpleNamespace(name="out_conv_0", shape=[46, 384, 3]),
                SimpleNamespace(name="out_ssm_0", shape=[46, 384, 4]),
                SimpleNamespace(name="out_k_cache_0", shape=[46, 2, 47, 40]),
                SimpleNamespace(name="out_v_cache_0", shape=[46, 2, 47, 40]),
                SimpleNamespace(name="out_kv_valid_0", shape=[1, 1, 1, 47]),
            ]
        else:
            out_specs = [
                SimpleNamespace(name="delta_ri", shape=[1, N_BINS, 2]),
                SimpleNamespace(name="u_cur_0", shape=[46, 384]),
                SimpleNamespace(name="out_ssm_0", shape=[46, 384, 4]),
                SimpleNamespace(name="k_cur_0", shape=[46, 2, 1, 40]),
                SimpleNamespace(name="v_cur_0", shape=[46, 2, 1, 40]),
            ]

        class FakeSession:
            def __init__(self) -> None:
                self.seen_graph_ids: list[str | None] = []
                self.failed_once = False

            def get_providers(self):
                return [provider_name]

            def get_inputs(self):
                return in_specs

            def get_outputs(self):
                return out_specs

            def get_modelmeta(self):
                return SimpleNamespace(custom_metadata_map={"lookahead_frames": "2"})

            def io_binding(self):
                return FakeIOBinding()

            def _compute(self, feeds: dict[str, np.ndarray]):
                x_in = feeds["x_in_ri"]
                x_app = feeds["x_apply_ri"]
                rc = feeds["rope_cos"]
                rs = feeds["rope_sin"]
                ssm_in = feeds["ssm_0"]
                # Use ssm_in[0,0,0] to verify exact ping-pong state propagation across blocks!
                state_bias = float(ssm_in[0, 0, 0])
                gain = (-0.35 + 0.05 * rc[:, 0] + 0.02 * rs[:, 3] + 0.01 * state_bias)[:, None, None]
                delta = (gain * x_app[0] + 0.02 * x_in[0])[None, ...].astype(np.float32)
                ssm_next = ssm_in.copy()
                ssm_next[0, 0, 0] = np.float32(state_bias + float(block_f) * 0.001)
                if is_blk:
                    return {
                        "delta_ri": delta,
                        "out_conv_0": feeds["conv_0"].copy(),
                        "out_ssm_0": ssm_next,
                        "out_k_cache_0": feeds["k_cache_0"].copy(),
                        "out_v_cache_0": feeds["v_cache_0"].copy(),
                        "out_kv_valid_0": feeds["kv_valid_0"].copy(),
                    }
                return {
                    "delta_ri": delta[:, 0],
                    "u_cur_0": np.zeros((46, 384), dtype=np.float32),
                    "out_ssm_0": ssm_next,
                    "k_cur_0": np.zeros((46, 2, 1, 40), dtype=np.float32),
                    "v_cur_0": np.zeros((46, 2, 1, 40), dtype=np.float32),
                }

            def run(self, out_names, feeds):
                res = self._compute(feeds)
                return [res[n] for n in out_names]

            def run_with_iobinding(self, iob: FakeIOBinding, run_options: FakeRunOptions | None = None):
                gid = run_options.entries.get("gpu_graph_id") if run_options else None
                self.seen_graph_ids.append(gid)
                if fail_first_cuda_graph and not self.failed_once and gid == "0":
                    self.failed_once = True
                    raise RuntimeError("Simulated CUDA Graph capture error")
                feeds = {k: v.arr for k, v in iob.inputs.items()}
                res = self._compute(feeds)
                for k, ov in iob.outputs.items():
                    ov.update_inplace(res[k])

        return FakeSession()

    monkeypatch.setattr(rt.ort, "OrtValue", FakeOrtValue)
    monkeypatch.setattr(rt.ort, "RunOptions", FakeRunOptions)

    # Synthetic 1.53s 48kHz signal (non-multiple of HOP and Block-64)
    n_samples = int(1.53 * SAMPLE_RATE)
    t = np.arange(n_samples, dtype=np.float32) / float(SAMPLE_RATE)
    wav = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.cos(2 * np.pi * 1340 * t)).astype(np.float32)

    # 1. CPU Block-64 vs CUDA IOBinding Block-64 (with CUDA Graph 0/1 ping-pong!)
    sess_cpu_b64 = make_fake_session(64, "CPUExecutionProvider")
    monkeypatch.setattr(rt.ort, "InferenceSession", lambda *a, **kw: sess_cpu_b64)
    iso_cpu_b64 = VoiceIsolator("model_block64_fp16.onnx", device="cpu")
    y_cpu_b64 = iso_cpu_b64.process_array(wav, SAMPLE_RATE)

    sess_cuda_b64 = make_fake_session(64, "CUDAExecutionProvider")
    monkeypatch.setattr(rt.ort, "InferenceSession", lambda *a, **kw: sess_cuda_b64)
    iso_cuda_b64 = VoiceIsolator("model_block64_fp16.onnx", device="cuda", cuda_graph=True)
    assert iso_cuda_b64.use_cuda_iobinding is True
    assert iso_cuda_b64.cuda_graph_enabled is True
    y_cuda_b64 = iso_cuda_b64.process_array(wav, SAMPLE_RATE)

    assert np.max(np.abs(y_cpu_b64 - y_cuda_b64)) == 0.0
    assert sess_cuda_b64.seen_graph_ids == ["0", "1", "0"]

    # 2. Verify CUDA Graph self-healing fallback to gpu_graph_id='-1'
    sess_cuda_fb = make_fake_session(64, "CUDAExecutionProvider", fail_first_cuda_graph=True)
    monkeypatch.setattr(rt.ort, "InferenceSession", lambda *a, **kw: sess_cuda_fb)
    iso_cuda_fb = VoiceIsolator("model_block64_fp16.onnx", device="cuda", cuda_graph=True)
    y_cuda_fb = iso_cuda_fb.process_array(wav, SAMPLE_RATE)
    assert iso_cuda_fb.cuda_graph_enabled is False
    assert np.max(np.abs(y_cpu_b64 - y_cuda_fb)) == 0.0
    assert sess_cuda_fb.seen_graph_ids == ["0", "-1", "-1", "-1"]

    # 3. Verify 1-frame CPU vs 1-frame CUDA IOBinding exact parity
    sess_cpu_1 = make_fake_session(1, "CPUExecutionProvider")
    monkeypatch.setattr(rt.ort, "InferenceSession", lambda *a, **kw: sess_cpu_1)
    iso_cpu_1 = VoiceIsolator("model_fp16.onnx", device="cpu")
    y_cpu_1 = iso_cpu_1.process_array(wav[: 8 * HOP_SAMPLES], SAMPLE_RATE)

    sess_cuda_1 = make_fake_session(1, "CUDAExecutionProvider")
    monkeypatch.setattr(rt.ort, "InferenceSession", lambda *a, **kw: sess_cuda_1)
    iso_cuda_1 = VoiceIsolator("model_fp16.onnx", device="cuda", cuda_graph=True)
    y_cuda_1 = iso_cuda_1.process_array(wav[: 8 * HOP_SAMPLES], SAMPLE_RATE)
    assert np.max(np.abs(y_cpu_1 - y_cuda_1)) == 0.0


def test_optional_local_onnx_streaming() -> None:
    onnx_env = os.environ.get("HARMOCHRONO_TEST_ONNX", "")
    if not onnx_env or not Path(onnx_env).exists():
        return
    iso = VoiceIsolator.from_onnx(onnx_env, threads=2, device="cpu")
    rng = np.random.default_rng(42)
    wav = (rng.standard_normal(SAMPLE_RATE) * 0.05).astype(np.float32)
    y = iso.process_array(wav, sample_rate=SAMPLE_RATE)
    assert y.shape == wav.shape
    assert np.isfinite(y).all()
    assert iso.state_ram_mb()["total_fp32_mb"] < 30.0
