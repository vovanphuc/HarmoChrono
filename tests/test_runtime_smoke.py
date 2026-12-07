"""Smoke tests verifying zero-PyTorch runtime, exact OLA envelope, and optional local ONNX inference."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from harmochrono import HOP_SAMPLES, N_FFT, SAMPLE_RATE, VoiceIsolator
from harmochrono.runtime import exact_ola_inv_env, periodic_hann_2048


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


def test_optional_local_onnx_streaming() -> None:
    onnx_env = os.environ.get("HARMOCHRONO_TEST_ONNX", "")
    if not onnx_env or not Path(onnx_env).exists():
        return
    iso = VoiceIsolator.from_onnx(onnx_env, threads=2)
    rng = np.random.default_rng(42)
    wav = (rng.standard_normal(SAMPLE_RATE) * 0.05).astype(np.float32)
    y = iso.process_array(wav, sample_rate=SAMPLE_RATE)
    assert y.shape == wav.shape
    assert np.isfinite(y).all()
    assert iso.state_ram_mb()["total_fp32_mb"] < 30.0
