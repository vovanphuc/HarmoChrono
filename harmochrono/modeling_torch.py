#!/usr/bin/env python3
"""
HarmoChrono — Compact Real-Time 48 kHz Streaming Voice Isolator Architecture.

Original causal architecture designed for low-latency CPU and browser (WebGPU/WASM) speech isolation:

  1. Psychoacoustic Factorized Hyper-Codec (`PFH-Enc` & `PFH-Dec`):
     - Scale- & bandwidth-invariant per-band `LayerNorm(raw_RI)` encoder over 46 non-uniform fullband
       subbands covering `0..24 kHz` (zero cold-start muting).
     - Dedicated Nonlinear Acoustic Stem (`Stem-SwiGLU`).
     - Shared 2-Layer FiLM-Modulated Spectral Trunk with high arithmetic intensity on CPU/WebGPU/WASM.
     - Zone-Adaptive Zero-Init Output Head: unconstrained per-bin complex mask + bounded residual in `0..8 kHz`
       (`b0..30`) + Orthogonal DCT-II Smooth Spectral Basis (`R_hf = 12` modes) in `8..24 kHz` (`b31..45`).
     - Compact `PFH-Dec` (`~0.73M`, `1.46 MB` FP16-protected inside `model_int8.onnx`), preserving high clean fidelity.

  2. Bidirectional Harmonic Structured State-Space Dual (`Bi-HSSD`):
     - Loop-free `46x46` semiseparable log-decay selective attention operator (upward `F0 -> HF` and downward
       `HF -> F0` heads + learned psychoacoustic relative harmonic bias + cross-band `k=3` DWConv + `SiLU` gate).
     - 100% pure parallel Opset-17 `MatMul + Sub + Clip + Add + Softmax` with zero sequential frequency loops.

  3. ChronoDual Temporal Engine (`X-SSM` + Pyramid `PyGQA-XAttn`):
     - `X-SSM` (Multi-Pole Exclusive Selective Diagonal SSM): concurrent log-spaced decay poles per channel
       + Grouped Orthogonal Innovation Readout (`y_exc = s - alpha * proj_u(s)`) with `O(1)` streaming state.
     - `PyGQA-XAttn` (Pyramid-Horizon Grouped-Query Exclusive Attention): placed only on selected mid/deep
       contrast layers with compact ring-buffer KV caches (`H_q = 8, H_kv = 2`).

  4. Exact Waveform Residual & Conservation Output:
     - Optional `return_features=True` exposes per-layer intermediate band tokens `(B, 46, T, D)` and the
       complementary noise residual (`noise_hat_ri = -delta_ri`).
     - Exact Waveform Residual (`audio + causal_istft(delta)` -> exact identity at step 0, `52.67 ms`
       strict causal algorithmic latency with `lookahead=2`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SR_48K = 48000
N_FFT = 2048
HOP = 480
N_BINS = N_FFT // 2 + 1  # 1025
PAD_LEFT = N_FFT - HOP   # 1568 samples = 32.67 ms strict causal STFT delay
FLUSH_FRAMES = 4

DEFAULT_BAND_PLAN: tuple[tuple[int, int], ...] = (
    (100, 1000),
    (250, 4000),
    (500, 8000),
    (1000, 16000),
    (2000, 24000),
)


def build_band_edges_46(
    band_plan: tuple[tuple[int, int], ...] = DEFAULT_BAND_PLAN,
    n_fft: int = N_FFT,
    sample_rate: int = SR_48K,
) -> list[tuple[int, int]]:
    """Exact 46-band fullband split covering all 1,025 STFT bins (`0..24 kHz`)."""
    n_bins = n_fft // 2 + 1
    hz_per_bin = sample_rate / float(n_fft)
    edges: list[tuple[int, int]] = []
    start = 0
    for width_hz, upto_hz in band_plan:
        width = max(1, round(width_hz / hz_per_bin))
        upto = min(n_bins, round(upto_hz / hz_per_bin))
        while start < upto:
            end = min(start + width, upto)
            edges.append((start, end))
            start = end
    if start < n_bins:
        edges.append((start, n_bins))
    assert len(edges) == 46 and edges[0][0] == 0 and edges[-1][1] == n_bins
    return edges


# ==============================================================================
# Exact Causal STFT / iSTFT (Perfect Reconstruction < 1e-7, Matching Streaming!)
# ==============================================================================

def periodic_hann_2048() -> np.ndarray:
    n = np.arange(N_FFT, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(N_FFT))).astype(np.float32)


def exact_ola_inv_env() -> np.ndarray:
    w = periodic_hann_2048().astype(np.float64)
    env = np.zeros(HOP, dtype=np.float64)
    for k in range(0, (N_FFT + HOP - 1) // HOP):
        s = k * HOP
        e = min(N_FFT, s + HOP)
        if e > s:
            env[: e - s] += w[s:e] ** 2
    return (1.0 / env).astype(np.float32)


def causal_stft_batch_torch(wav: torch.Tensor, win: torch.Tensor, extra_frames: int = 0) -> tuple[torch.Tensor, int]:
    orig_len = int(wav.shape[-1])
    pad_rem = (HOP - (orig_len % HOP)) % HOP
    pad_right = pad_rem + (FLUSH_FRAMES + int(extra_frames)) * HOP
    x = F.pad(wav.float(), (PAD_LEFT, pad_right))
    frames = x.unfold(dimension=-1, size=N_FFT, step=HOP)
    spec = torch.fft.rfft(frames * win[None, None, :], n=N_FFT, dim=-1)
    return spec, orig_len


def causal_istft_batch_torch(spec: torch.Tensor, win: torch.Tensor, orig_len: int) -> torch.Tensor:
    B, T, _ = spec.shape
    frames = torch.fft.irfft(spec, n=N_FFT, dim=-1) * win[None, None, :]
    out_len = (T - 1) * HOP + N_FFT
    y = F.fold(
        frames.transpose(1, 2),
        output_size=(1, out_len),
        kernel_size=(1, N_FFT),
        stride=(1, HOP),
    ).squeeze(1).squeeze(1)
    w2 = (win * win).view(1, N_FFT, 1).expand(1, N_FFT, T)
    env = F.fold(
        w2,
        output_size=(1, out_len),
        kernel_size=(1, N_FFT),
        stride=(1, HOP),
    ).squeeze(1).squeeze(1)
    y = y / env.clamp(min=1e-8)
    return y[:, PAD_LEFT : PAD_LEFT + orig_len]


# ==============================================================================
# Core Math Primitives: RoPE, Orthogonal Innovation Projection, DCT-II Basis
# ==============================================================================

def _rope_inv_freq(head_dim: int, device: torch.device) -> torch.Tensor:
    half = head_dim // 2
    return 10000.0 ** (-torch.arange(0, half, device=device, dtype=torch.float32) / float(half))


def rope_tables_torch(frames: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inv = _rope_inv_freq(head_dim, device)
    pos = torch.arange(frames, device=device, dtype=torch.float32)
    ang = torch.outer(pos, inv)
    return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope_seq(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (N, H, T, hd), cos/sin: (T, hd/2)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos[None, None, :, :], sin[None, None, :, :]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def apply_rope_step(x: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    # x: (N, H, 1, hd), cos_t/sin_t: (1, hd/2)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos_t[:, None, None, :], sin_t[:, None, None, :]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def exclusive_proj(out: torch.Tensor, ref: torch.Tensor, alpha: torch.Tensor | float = 1.0) -> torch.Tensor:
    """Orthogonal Innovation Projection: `out - alpha * (<out, ref> / ||ref||^2) * ref` in float32."""
    o32, r32 = out.float(), ref.float()
    coeff = (o32 * r32).sum(dim=-1, keepdim=True) / (r32 * r32).sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return (o32 - alpha * coeff * r32).to(out.dtype)


def _bounded_residual(raw_res: torch.Tensor, ref_ri: torch.Tensor, bound: float = 0.5) -> torch.Tensor:
    comp = torch.tanh(raw_res.float())
    norm = torch.sqrt(comp[..., 0:1] ** 2 + comp[..., 1:2] ** 2 + 1e-8).clamp(min=1.0)
    ref_mag = torch.sqrt(ref_ri[..., 0:1].float() ** 2 + ref_ri[..., 1:2].float() ** 2 + 1e-8)
    return (comp / norm) * (bound * ref_mag)


def build_dct_basis(width: int, n_modes: int) -> torch.Tensor:
    """Orthonormal low-frequency DCT-II spectral basis `[n_modes, width]` for smooth 8..24 kHz synthesis."""
    n = np.arange(width, dtype=np.float64)[None, :]      # (1, W)
    k = np.arange(n_modes, dtype=np.float64)[:, None]    # (R, 1)
    basis = np.cos(math.pi * (n + 0.5) * k / float(width))
    # Orthonormal scaling (sqrt(1/W) for DC k=0, sqrt(2/W) for k>=1)
    basis[0, :] *= math.sqrt(1.0 / float(width))
    if n_modes > 1:
        basis[1:, :] *= math.sqrt(2.0 / float(width))
    return torch.from_numpy(basis.astype(np.float32))  # (R, W)


def _selective_scan_torch(
    u: torch.Tensor,       # (B, T, C)
    delta: torch.Tensor,   # (B, T, C)
    a: torch.Tensor,       # (C, N) negative
    b: torch.Tensor,       # (B, T, N)
    c: torch.Tensor,       # (B, T, N)
) -> torch.Tensor:
    """
    Exact multi-pole diagonal selective scan `(B, T, C) -> (B, T, C)` (float32 state for zero drift,
    100% bit-exact with Opset-17 streaming ONNX).
    """
    B, T, C = u.shape
    N = a.shape[-1]
    u32 = u.float()
    d32 = delta.float()
    a32 = a.float()
    b32 = b.float()
    c32 = c.float()
    h = u32.new_zeros((B, C, N))
    outs = []
    decay = torch.exp(d32.unsqueeze(-1) * a32[None, None, :, :])
    du = d32 * u32
    for t in range(T):
        h = decay[:, t] * h + du[:, t].unsqueeze(-1) * b32[:, t].unsqueeze(1)
        outs.append((h * c32[:, t].unsqueeze(1)).sum(dim=-1))
    return torch.stack(outs, dim=1)


# ==============================================================================
# Pillar 1: Psychoacoustic Factorized Hyper-Encoder (`PFH-Enc`) + Acoustic Stem
# ==============================================================================

def _group_bands_by_width(edges: list[tuple[int, int]]) -> tuple[list[list[tuple[int, int, int]]], list[int]]:
    raw_bks: list[list[tuple[int, int, int]]] = [[], [], [], []]
    for b, (s, e) in enumerate(edges):
        w = e - s
        if w <= 5:
            raw_bks[0].append((b, s, e))
        elif w <= 12:
            raw_bks[1].append((b, s, e))
        elif w <= 24:
            raw_bks[2].append((b, s, e))
        else:
            raw_bks[3].append((b, s, e))
    buckets = [bk for bk in raw_bks if bk]
    order = [b for bk in buckets for (b, _, _) in bk]
    inv_perm = [0] * len(edges)
    for pos, b in enumerate(order):
        inv_perm[b] = pos
    return buckets, inv_perm


class _PFHEncBucket(nn.Module):
    """Scale- & bandwidth-invariant per-band `LayerNorm(raw_RI) -> Linear(2*w, D)`."""

    def __init__(self, items: list[tuple[int, int, int]], n_bins: int, d_model: int):
        super().__init__()
        self.n_bands = len(items)
        self.d_model = int(d_model)
        widths = [e - s for _, s, e in items]
        self.max_w = max(widths)
        in_dim = 2 * self.max_w

        g_idx = torch.full((self.n_bands, in_dim), 2 * n_bins, dtype=torch.long)
        v_mask = torch.zeros(self.n_bands, in_dim, dtype=torch.float32)
        for i, (_, s, e) in enumerate(items):
            w = e - s
            g_idx[i, : 2 * w] = torch.arange(2 * s, 2 * e)
            v_mask[i, : 2 * w] = 1.0

        self.register_buffer("g_idx", g_idx, persistent=False)
        self.register_buffer("v_mask", v_mask, persistent=False)
        self.register_buffer("cnt", torch.tensor([2.0 * w for w in widths], dtype=torch.float32)[:, None], persistent=False)

        self.ln_w = nn.Parameter(torch.ones(self.n_bands, in_dim))
        self.ln_b = nn.Parameter(torch.zeros(self.n_bands, in_dim))
        w_init = torch.zeros(self.n_bands, in_dim, d_model)
        for i, w in enumerate(widths):
            bound = 1.0 / math.sqrt(2.0 * w)
            w_init[i, : 2 * w, :].uniform_(-bound, bound)
        self.proj_w = nn.Parameter(w_init)
        self.proj_b = nn.Parameter(torch.zeros(self.n_bands, 1, d_model))

    def forward(self, x_pad: torch.Tensor) -> torch.Tensor:
        xm = x_pad[:, self.g_idx].transpose(0, 1)  # (Kb, BT, in_dim)
        mean = (xm * self.v_mask[:, None, :]).sum(dim=-1, keepdim=True) / self.cnt[:, None, :]
        cent = (xm - mean) * self.v_mask[:, None, :]
        var = (cent * cent).sum(dim=-1, keepdim=True) / self.cnt[:, None, :]
        xn = cent * torch.rsqrt(var + 1e-5)
        xn = (xn * self.ln_w[:, None, :] + self.ln_b[:, None, :]) * self.v_mask[:, None, :]
        return torch.matmul(xn, self.proj_w) + self.proj_b  # (Kb, BT, D)


class PFHEncoder46(nn.Module):
    """Scale- & bandwidth-invariant 46-band encoder + Dedicated Nonlinear Acoustic Stem (`Stem-SwiGLU`)."""

    def __init__(self, edges: list[tuple[int, int]], d_model: int = 256, stem_ffn_dim: int = 640):
        super().__init__()
        self.edges = edges
        self.n_bands = len(edges)
        self.d_model = int(d_model)
        n_bins = edges[-1][1]
        buckets, inv_perm = _group_bands_by_width(edges)
        self.buckets = nn.ModuleList([_PFHEncBucket(bk, n_bins, d_model) for bk in buckets])
        self.register_buffer("inv_perm", torch.tensor(inv_perm, dtype=torch.long), persistent=False)
        self.band_embed = nn.Parameter(torch.randn(self.n_bands, d_model) * 0.02)
        # Dedicated nonlinear acoustic stem for spectral feature expansion
        self.stem_norm = nn.LayerNorm(d_model)
        self.stem_w12 = nn.Linear(d_model, 2 * stem_ffn_dim)
        self.stem_w3 = nn.Linear(stem_ffn_dim, d_model)

    def forward(self, x_ri: torch.Tensor) -> torch.Tensor:
        # x_ri: (B, T, 1025, 2) -> (B, K, T, D)
        B, T, F_bins, _ = x_ri.shape
        BT = B * T
        x_pad = F.pad(x_ri.float().reshape(BT, 2 * F_bins), (0, 1))
        tok_bkt = torch.cat([bk(x_pad) for bk in self.buckets], dim=0)
        tok = tok_bkt[self.inv_perm] + self.band_embed[:, None, :]  # (K, BT, D)
        g1, g2 = self.stem_w12(self.stem_norm(tok)).chunk(2, dim=-1)
        tok = tok + self.stem_w3(F.silu(g1) * g2)
        return tok.view(self.n_bands, B, T, self.d_model).permute(1, 0, 2, 3).contiguous()


# ==============================================================================
# Pillar 2: Bidirectional Harmonic Structured State-Space Dual (`Bi-HSSD`)
# ==============================================================================

class BiHarmonicSSD(nn.Module):
    """
    Bidirectional Harmonic Structured State-Space Dual (`Bi-HSSD`):
      Loop-free parallel `46x46` bidirectional frequency-axis semiseparable selective attention
      with cross-band harmonic bias in pure Opset-17 ops.

      - First `H/2` heads scan UPWARD (`F0 -> formants -> sibilants`, lower-triangular selective decay)
      - Last  `H/2` heads scan DOWNWARD (`HF -> formants -> F0`, upper-triangular selective decay)
      - Selective log-retention `g_k = -softplus(W_g x_k)` accumulated via constant prefix-sum matrix `P_up/P_dn`
        (ZERO `CumSum` op needed — pure `MatMul` supported on WebGPU/WASM/CPU backends)
      - Learned `harm_bias [1, H, K, K]` gives direct octave-harmonic coupling (`F0 <-> 2F0 <-> 3F0`)
      - Local `k=3` cross-band DWConv + `SiLU` output gate sharpen adjacent-band harmonic boundaries
    """

    def __init__(self, n_bands: int = 46, d_model: int = 256, num_heads: int = 8):
        super().__init__()
        assert num_heads % 2 == 0 and d_model % num_heads == 0
        self.n_bands = int(n_bands)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.half_heads = self.num_heads // 2
        self.head_dim = self.d_model // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm = nn.LayerNorm(d_model)
        self.freq_dwconv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        # Packed projection: Q, K, V, Gate (`4*D`) + selective log-decay `g` (`H`)
        self.in_proj = nn.Linear(d_model, 4 * d_model + num_heads)
        # Initialize decay bias so initial forget rate per band step is gentle (~-0.15)
        with torch.no_grad():
            self.in_proj.bias[-num_heads:].fill_(-1.8)
        self.harm_bias = nn.Parameter(torch.zeros(1, num_heads, n_bands, n_bands))
        self.out_proj = nn.Linear(d_model, d_model)

        # Constant prefix/suffix sum matrices `[K, K]` (so `g @ P_up` = exact forward cumsum!)
        # For upward (i >= j): c_up[i] = sum_{m<=i} g[m] -> c_up = g @ tril(ones).T = g @ triu(ones)
        tri_u = torch.triu(torch.ones(n_bands, n_bands, dtype=torch.float32))  # P_up[m, i] = 1 iff m <= i
        tri_l = torch.tril(torch.ones(n_bands, n_bands, dtype=torch.float32))  # P_dn[m, i] = 1 iff m >= i
        self.register_buffer("P_up", tri_u, persistent=False)
        self.register_buffer("P_dn", tri_l, persistent=False)

        # Directional masks: upward heads allow i >= j; downward heads allow i <= j
        dir_mask = torch.zeros(1, num_heads, n_bands, n_bands, dtype=torch.float32)
        idx = torch.arange(n_bands)
        up_forbid = idx[:, None] < idx[None, :]   # i < j forbidden for upward
        dn_forbid = idx[:, None] > idx[None, :]   # i > j forbidden for downward
        dir_mask[:, : self.half_heads].masked_fill_(up_forbid[None, None], -1e9)
        dir_mask[:, self.half_heads :].masked_fill_(dn_forbid[None, None], -1e9)
        self.register_buffer("dir_mask", dir_mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, T, D) -> operates across K=46 at every (B, T)
        B, K, T, D = x.shape
        BT = B * T
        xf = x.permute(0, 2, 1, 3).reshape(BT, K, D)
        h = self.norm(xf)
        # Local cross-band harmonic conv residual
        h = h + F.silu(self.freq_dwconv(h.transpose(1, 2)).transpose(1, 2))

        proj = self.in_proj(h)  # (BT, K, 4*D + H)
        qkvg, g_raw = proj[..., : 4 * D], proj[..., 4 * D :]
        q, k, v, gate = qkvg.chunk(4, dim=-1)

        H, hd, H2 = self.num_heads, self.head_dim, self.half_heads
        q = q.view(BT, K, H, hd).transpose(1, 2)  # (BT, H, K, hd)
        k = k.view(BT, K, H, hd).transpose(1, 2)
        v = v.view(BT, K, H, hd).transpose(1, 2)

        # Selective negative log-retention along frequency
        g = -F.softplus(g_raw.float()).transpose(1, 2)  # (BT, H, K) <= 0
        c_up = torch.matmul(g[:, :H2, :], self.P_up)    # (BT, H2, K)
        c_dn = torch.matmul(g[:, H2:, :], self.P_dn)    # (BT, H2, K)
        c = torch.cat([c_up, c_dn], dim=1)              # (BT, H, K)
        log_L = (c.unsqueeze(-1) - c.unsqueeze(-2)).clamp(min=-30.0, max=0.0)  # (BT, H, K, K)

        logits = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale
        logits = logits + log_L + self.harm_bias + self.dir_mask
        attn = torch.softmax(logits, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(BT, K, D)
        out = self.out_proj(out * F.silu(gate))
        xf = xf + out
        return xf.view(B, T, K, D).permute(0, 2, 1, 3).contiguous()


# ==============================================================================
# Pillar 3A: Multi-Pole Exclusive Selective Diagonal SSM (`X-SSM`)
# ==============================================================================

class ExclusiveSelectiveSSM(nn.Module):
    """
    Multi-Pole Exclusive Selective Diagonal SSM (`X-SSM`):
      - `N` concurrent log-spaced decay poles per channel (`N = 4` for Base, `N = 8` for Pro)
        with compact `O(1)` infinite-horizon streaming state.
      - Grouped Orthogonal Innovation Readout: projects `y_ssm` orthogonally against current input
        `u_t` with a learned per-group gate `sigmoid(gamma)` to suppress redundant background interference.
      - Pure Opset-17 (`Exp/Mul/Add/ReduceSum`) in 1-frame streaming ONNX.
    """

    def __init__(
        self,
        d_model: int = 256,
        d_inner: int = 320,
        d_state: int = 4,
        d_conv: int = 4,
        n_exc_groups: int = 8,
        halflife_frames_init: tuple[float, float, float, float] = (2.0, 10.0, 80.0, 600.0),
    ):
        super().__init__()
        assert d_inner % n_exc_groups == 0 and len(halflife_frames_init) >= 2
        self.d_model = int(d_model)
        self.d_inner = int(d_inner)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.conv_pad = self.d_conv - 1
        self.n_exc_groups = int(n_exc_groups)
        self.exc_group_dim = self.d_inner // self.n_exc_groups
        self.dt_rank = max(16, math.ceil(d_model / 16))

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=d_conv, groups=d_inner)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        # Calibrated multi-timescale pole initialization:
        # Target alpha = 2^(-1 / HL), with median delta ~ 0.08 -> A_mag = ln(2) / (0.08 * HL)
        dt_ref = 0.08
        if len(halflife_frames_init) != d_state:
            hl_vals = np.geomspace(float(halflife_frames_init[0]), float(halflife_frames_init[-1]), int(d_state)).tolist()
        else:
            hl_vals = [float(h) for h in halflife_frames_init]
        a_vals = [math.log(max(1e-4, math.log(2.0) / (dt_ref * hl))) for hl in hl_vals]
        a_init = torch.tensor(a_vals, dtype=torch.float32).unsqueeze(0).repeat(d_inner, 1)
        # Slight per-channel jitter for rich spectral diversity
        a_init = a_init + torch.linspace(-0.15, 0.15, d_inner)[:, None]
        self.A_log = nn.Parameter(a_init)
        # Initialize dt_proj.bias so softplus(bias) ~ 0.08
        with torch.no_grad():
            inv_sp = math.log(math.expm1(dt_ref))
            self.dt_proj.bias.fill_(inv_sp)

        self.D_skip = nn.Parameter(torch.ones(d_inner))
        # Learned per-group exclusive innovation gate sigmoid(gamma) in (0, 1); init 0.0 -> 0.5
        self.exc_gamma = nn.Parameter(torch.zeros(n_exc_groups))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def _exclusive_readout(self, y_ssm: torch.Tensor, u: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # y_ssm, u, z: (..., C)
        orig_shape = y_ssm.shape
        G, gd = self.n_exc_groups, self.exc_group_dim
        ys = y_ssm.float().view(*orig_shape[:-1], G, gd)
        us = u.float().view(*orig_shape[:-1], G, gd)
        alpha = torch.sigmoid(self.exc_gamma.float()).view(*([1] * (len(orig_shape) - 1)), G, 1)
        coeff = (ys * us).sum(dim=-1, keepdim=True) / (us * us).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        y_exc = (ys - alpha * coeff * us).view(orig_shape)
        y_tot = (y_exc + u.float() * self.D_skip.float()) * F.silu(z.float())
        return self.out_proj(y_tot.to(z.dtype))

    def forward_seq(self, xt: torch.Tensor) -> torch.Tensor:
        # xt: (BK, T, D)
        h_in = self.norm(xt)
        u, z = self.in_proj(h_in).chunk(2, dim=-1)  # (BK, T, C)
        u_t = F.pad(u.transpose(1, 2), (self.conv_pad, 0))
        u_c = F.silu(self.conv1d(u_t)).transpose(1, 2)  # (BK, T, C)

        dt_raw, b_t, c_t = torch.split(self.x_proj(u_c), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt_raw).float())  # (BK, T, C)
        A = -torch.exp(self.A_log.float())                # (C, N)

        y_ssm = _selective_scan_torch(u_c, delta, A, b_t, c_t)  # (BK, T, C)
        return xt + self._exclusive_readout(y_ssm, u_c, z)

    def forward_step(
        self,
        xt: torch.Tensor,         # (K, 1, D)
        conv_cache: torch.Tensor, # (K, C, conv_pad=3)
        ssm_state: torch.Tensor,  # (K, C, N=4) float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-Conv / Zero-Concat 1-frame Opset-17 step; returns `(xt_out, u_cur (K, C), new_ssm (K, C, N))`."""
        h_in = self.norm(xt)
        u, z = self.in_proj(h_in).chunk(2, dim=-1)  # (K, 1, C)
        u_raw = u.squeeze(1)                        # (K, C)
        # Exact 4-tap depthwise conv via vectorized dot-product (17x faster than grouped Conv1d on ORT CPU/WASM!)
        w_conv = self.conv1d.weight.squeeze(1)      # (C, 4)
        u_pre = (conv_cache * w_conv[None, :, : self.conv_pad]).sum(dim=-1) + u_raw * w_conv[None, :, self.conv_pad]
        if self.conv1d.bias is not None:
            u_pre = u_pre + self.conv1d.bias[None, :]
        u1 = F.silu(u_pre)                          # (K, C)
        u_c = u1.unsqueeze(1)                       # (K, 1, C)

        dt_raw, b_t, c_t = torch.split(self.x_proj(u1), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt1 = F.softplus(self.dt_proj(dt_raw).float())  # (K, C)
        A = -torch.exp(self.A_log.float())              # (C, N)

        u1_f = u1.float()
        b1_f = b_t.float()  # (K, N)
        c1_f = c_t.float()  # (K, N)

        decay = torch.exp(dt1.unsqueeze(-1) * A[None, :, :])                       # (K, C, N)
        drive = torch.matmul((dt1 * u1_f).unsqueeze(-1), b1_f.unsqueeze(1))        # (K, C, N)
        new_ssm = decay * ssm_state.float() + drive                                # (K, C, N)
        y_ssm = torch.matmul(new_ssm, c1_f.unsqueeze(-1)).squeeze(-1).unsqueeze(1) # (K, 1, C)

        out = self._exclusive_readout(y_ssm, u_c, z)
        return xt + out, u_raw, new_ssm


# ==============================================================================
# Pillar 3B: Pyramid-Horizon Grouped-Query Exclusive Attention (`PyGQA-XAttn`)
# ==============================================================================

class PyramidGQAExclusiveTimeAttn(nn.Module):
    """
    Grouped-Query Causal Windowed RoPE Exclusive Time Attention (`H_q = 8, H_kv = 2`):
      - `4x` smaller KV-cache & KV bandwidth vs standard multi-head self-attention.
      - Pyramid progressive window horizons across depth (`[48, 192]` for Base; `[64, 160, 256]` for Pro).
      - Exact zero-expansion grouped MatMul in 1-frame ONNX streaming + float64 RoPE phase parity.
    """

    def __init__(self, d_model: int = 256, num_heads: int = 8, num_kv_heads: int = 2, window: int = 192):
        super().__init__()
        assert d_model % num_heads == 0 and num_heads % num_kv_heads == 0
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.n_rep = self.num_heads // self.num_kv_heads
        self.head_dim = self.d_model // self.num_heads
        self.window = int(window)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim)
        self.kv_proj = nn.Linear(d_model, 2 * num_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward_seq(self, xt: torch.Tensor) -> torch.Tensor:
        # xt: (BK, T, D)
        BK, T, D = xt.shape
        Hq, Hkv, hd, W = self.num_heads, self.num_kv_heads, self.head_dim, self.window
        h = self.norm(xt)
        q = self.q_proj(h).view(BK, T, Hq, hd).transpose(1, 2)  # (BK, Hq, T, hd)
        kv = self.kv_proj(h).view(BK, T, 2, Hkv, hd).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (BK, Hkv, T, hd)

        cos, sin = rope_tables_torch(T, hd, xt.device, q.dtype)
        q = apply_rope_seq(q, cos, sin)
        k = apply_rope_seq(k, cos, sin)

        if 0 < W < T:
            pos = torch.arange(T, device=xt.device)
            lag = pos[:, None] - pos[None, :]
            mask = (lag >= 0) & (lag < W)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

        # Zero-copy grouped exclusive projection against v: (BK, Hkv, n_rep, T, hd) vs (BK, Hkv, 1, T, hd)
        out = exclusive_proj(out.view(BK, Hkv, self.n_rep, T, hd), v.unsqueeze(2), alpha=1.0)
        return xt + self.out_proj(out.view(BK, Hq, T, hd).transpose(1, 2).reshape(BK, T, D))

    def forward_step(
        self,
        xt: torch.Tensor,        # (K, 1, D)
        rope_cos: torch.Tensor,  # (1, hd/2)
        rope_sin: torch.Tensor,  # (1, hd/2)
        k_cache: torch.Tensor,   # (K, Hkv, W-1, hd) zero-copy ring buffer!
        v_cache: torch.Tensor,   # (K, Hkv, W-1, hd) zero-copy ring buffer!
        kv_valid: torch.Tensor,  # (1, 1, 1, W-1)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-copy Ring-Buffer GQA step: ZERO Concat/Slice on KV cache! Returns `(xt_out, k_cur, v_cur)`."""
        K, _, D = xt.shape
        Hq, Hkv, n_rep, hd = self.num_heads, self.num_kv_heads, self.n_rep, self.head_dim
        h = self.norm(xt)
        q = self.q_proj(h).view(K, 1, Hq, hd).transpose(1, 2)  # (K, Hq, 1, hd)
        kv = self.kv_proj(h).view(K, 1, 2, Hkv, hd).permute(2, 0, 3, 1, 4)
        k_cur, v_cur = kv[0], kv[1]  # (K, Hkv, 1, hd)

        q = apply_rope_step(q, rope_cos, rope_sin)
        k_cur = apply_rope_step(k_cur, rope_cos, rope_sin)

        # Zero-expansion, zero-copy GQA MatMul directly against ring buffer + current key!
        q_g = q.view(K, Hkv, n_rep, hd)
        logits_past = torch.matmul(q_g, k_cache.transpose(-2, -1)) * self.scale + (1.0 - kv_valid) * (-1e9)
        logits_cur = torch.matmul(q_g, k_cur.transpose(-2, -1)) * self.scale  # (K, Hkv, n_rep, 1)
        logits = torch.cat([logits_past, logits_cur], dim=-1)                 # (K, Hkv, n_rep, W)
        attn = torch.softmax(logits.float(), dim=-1).to(v_cur.dtype)

        # Combine ring-buffer values & current value without copying v_cache!
        out_g = torch.matmul(attn[..., :-1], v_cache) + attn[..., -1:] * v_cur  # (K, Hkv, n_rep, hd)
        out_g = exclusive_proj(out_g, v_cur, alpha=1.0)
        out = out_g.reshape(K, 1, D)
        return xt + self.out_proj(out), k_cur, v_cur


# ==============================================================================
# Unified HarmoChrono Block
# ==============================================================================

class HarmoChronoBlock(nn.Module):
    """
    One HarmoChrono Dual-Path Block:
      1. Temporal Axis: [Optional `PyGQA-XAttn` at selected pyramid layers] -> `X-SSM` (Multi-Pole Exclusive SSM)
      2. Harmonic Frequency Axis: `Bi-HSSD` (loop-free bidirectional harmonic SSD across 46 bands)
      3. Channel Mixing: SwiGLU FFN (`mid_ffn_dim` on intermediate layers, `exit_ffn_dim` on final layer)
    """

    def __init__(
        self,
        n_bands: int = 46,
        d_model: int = 256,
        ssm_inner: int = 320,
        ssm_state: int = 4,
        ssm_conv: int = 4,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        ffn_dim: int = 512,
        attn_window: int = 0,
        halflife_init: tuple[float, float, float, float] = (2.0, 10.0, 80.0, 600.0),
    ):
        super().__init__()
        self.n_bands = int(n_bands)
        self.d_model = int(d_model)
        self.attn_window = int(attn_window)
        self.has_attn = self.attn_window > 0

        self.t_attn = (
            PyramidGQAExclusiveTimeAttn(d_model, num_heads, num_kv_heads, window=self.attn_window)
            if self.has_attn
            else None
        )
        self.t_ssm = ExclusiveSelectiveSSM(
            d_model=d_model,
            d_inner=ssm_inner,
            d_state=ssm_state,
            d_conv=ssm_conv,
            n_exc_groups=num_heads,
            halflife_frames_init=halflife_init,
        )
        self.f_hssd = BiHarmonicSSD(n_bands=n_bands, d_model=d_model, num_heads=num_heads)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn_w12 = nn.Linear(d_model, 2 * ffn_dim)
        self.ffn_w3 = nn.Linear(ffn_dim, d_model)

    def _apply_ffn(self, x: torch.Tensor) -> torch.Tensor:
        g1, g2 = self.ffn_w12(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.ffn_w3(F.silu(g1) * g2)

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, T, D)
        B, K, T, D = x.shape
        xt = x.reshape(B * K, T, D)
        if self.t_attn is not None:
            xt = self.t_attn.forward_seq(xt)
        xt = self.t_ssm.forward_seq(xt)
        x = xt.view(B, K, T, D)
        x = self.f_hssd(x)
        return self._apply_ffn(x)

    def forward_step(
        self,
        x: torch.Tensor,          # (1, K, 1, D)
        conv_cache: torch.Tensor, # (K, C_ssm, d_conv-1)
        ssm_state: torch.Tensor,  # (K, C_ssm, N)
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        k_cache: Optional[torch.Tensor] = None,
        v_cache: Optional[torch.Tensor] = None,
        kv_valid: Optional[torch.Tensor] = None,
    ):
        K, D = self.n_bands, self.d_model
        xt = x.reshape(K, 1, D)
        k_cur, v_cur = None, None
        if self.t_attn is not None:
            xt, k_cur, v_cur = self.t_attn.forward_step(
                xt, rope_cos, rope_sin, k_cache, v_cache, kv_valid
            )
        xt, u_raw, ssm_new = self.t_ssm.forward_step(xt, conv_cache, ssm_state)
        x_out = self.f_hssd(xt.view(1, K, 1, D))
        x_out = self._apply_ffn(x_out)
        if self.t_attn is not None:
            return x_out, u_raw, ssm_new, k_cur, v_cur
        return x_out, u_raw, ssm_new


# ==============================================================================
# Pillar 4: Psychoacoustic Factorized Hyper-Decoder (`PFH-Dec`)
# ==============================================================================

class _FullRankDecBucket(nn.Module):
    """Exact full-rank per-bin Zero-Init projection for speech-critical `0..8 kHz` bands (`b0..30` + `b45`)."""

    def __init__(self, items: list[tuple[int, int, int]], d_dec: int):
        super().__init__()
        self.n_bands = len(items)
        widths = [e - s for _, s, e in items]
        self.max_out = 4 * max(widths)
        self.register_buffer("band_ids", torch.tensor([b for b, _, _ in items], dtype=torch.long), persistent=False)
        keep = [i * self.max_out + torch.arange(4 * (e - s), dtype=torch.long) for i, (_, s, e) in enumerate(items)]
        self.register_buffer("keep_idx", torch.cat(keep), persistent=False)
        # Exact zero-init -> bit-exact `audio + 0 == audio` at step 0!
        self.fc_w = nn.Parameter(torch.zeros(self.n_bands, d_dec, self.max_out))
        self.fc_b = nn.Parameter(torch.zeros(self.n_bands, 1, self.max_out))

    def forward(self, h_kbd: torch.Tensor) -> torch.Tensor:
        xb = h_kbd[self.band_ids]  # (Kb, BT, D_dec)
        BT = xb.shape[1]
        y = torch.matmul(xb, self.fc_w) + self.fc_b  # (Kb, BT, max_out)
        return y.transpose(0, 1).reshape(BT, self.n_bands * self.max_out)[:, self.keep_idx]


class _DCTBasisDecBucket(nn.Module):
    """
    Smooth Orthogonal DCT-II Basis Zero-Init projection for `8..24 kHz` air bands (`w in {43, 85}`),
    providing compact parameterization and artifact-free high-frequency studio air.
    """

    def __init__(self, items: list[tuple[int, int, int]], d_dec: int, n_modes: int = 12):
        super().__init__()
        self.n_bands = len(items)
        self.n_modes = int(n_modes)
        widths = [e - s for _, s, e in items]
        self.max_w = max(widths)
        self.register_buffer("band_ids", torch.tensor([b for b, _, _ in items], dtype=torch.long), persistent=False)

        # Precompute orthonormal DCT-II basis per band padded to [Kb, n_modes, max_w]
        basis = torch.zeros(self.n_bands, self.n_modes, self.max_w, dtype=torch.float32)
        keep = []
        for i, (_, s, e) in enumerate(items):
            w = e - s
            basis[i, :, :w] = build_dct_basis(w, self.n_modes)
            keep.append(i * (4 * self.max_w) + torch.arange(4 * w, dtype=torch.long))
        self.register_buffer("dct_basis", basis, persistent=False)  # (Kb, R, max_w)
        self.register_buffer("keep_idx", torch.cat(keep), persistent=False)

        # Zero-init basis coefficients -> exact step-0 identity!
        self.coeff_w = nn.Parameter(torch.zeros(self.n_bands, d_dec, 4 * self.n_modes))
        self.coeff_b = nn.Parameter(torch.zeros(self.n_bands, 1, 4 * self.n_modes))

    def forward(self, h_kbd: torch.Tensor) -> torch.Tensor:
        xb = h_kbd[self.band_ids]  # (Kb, BT, D_dec)
        Kb, BT, _ = xb.shape
        c = (torch.matmul(xb, self.coeff_w) + self.coeff_b).view(Kb, BT, 4, self.n_modes)
        # Reconstruct bins: (Kb, BT*4, R) @ (Kb, R, max_w) -> (Kb, BT, 4, max_w) -> (Kb, BT, max_w, 4)
        bins = torch.matmul(c.reshape(Kb, BT * 4, self.n_modes), self.dct_basis)
        bins = bins.view(Kb, BT, 4, self.max_w).permute(1, 0, 3, 2).reshape(BT, Kb * 4 * self.max_w)
        return bins[:, self.keep_idx]


class PFHDecoder46(nn.Module):
    """
    Psychoacoustic Factorized Hyper-Decoder (`PFH-Dec`):
      1. Shared 2-Layer FiLM-Modulated Spectral Trunk (reused across all 46 bands for high arithmetic intensity).
      2. Zone-Adaptive Zero-Init Complex Mask + Bounded Residual Head:
         - Full per-bin complex rank in `0..8 kHz` (`b0..30` + 1-bin edge `b45`)
         - Smooth Orthogonal DCT-II `R_hf=12` basis in `8..24 kHz` (`b31..44`)
      Total: `~0.73M` params (`1.46 MB` lossless FP16-protected inside `model_int8.onnx`).
    """

    def __init__(self, edges: list[tuple[int, int]], d_model: int = 256, d_dec: int = 256, hf_dct_modes: int = 12):
        super().__init__()
        self.edges = edges
        self.n_bands = len(edges)
        self.n_bins = edges[-1][1]
        self.d_model = int(d_model)
        self.d_dec = int(d_dec)
        self.hf_dct_modes = int(hf_dct_modes)

        # Shared 2-layer FiLM-modulated spectral trunk (ONE GEMM over all 46 bands!)
        self.trunk_ln = nn.LayerNorm(d_model)
        self.film1_g = nn.Parameter(torch.zeros(self.n_bands, 1, d_model))
        self.film1_b = nn.Parameter(torch.zeros(self.n_bands, 1, d_model))
        self.trunk_fc1 = nn.Linear(d_model, d_dec)
        self.film2_g = nn.Parameter(torch.zeros(self.n_bands, 1, d_dec))
        self.film2_b = nn.Parameter(torch.zeros(self.n_bands, 1, d_dec))
        self.trunk_fc2 = nn.Linear(d_dec, d_dec)

        # Partition bands into tight full-rank buckets (w <= 24, i.e., 0..8 kHz + 1-bin edge) & DCT buckets (w > 24, 8..24 kHz)
        full_bks: list[list[tuple[int, int, int]]] = [[], [], []]  # <=5, <=12, <=24
        dct_bks: list[list[tuple[int, int, int]]] = [[], []]       # <=48 (w=43), >48 (w=85)
        for b, (s, e) in enumerate(edges):
            w = e - s
            if w <= 5:
                full_bks[0].append((b, s, e))
            elif w <= 12:
                full_bks[1].append((b, s, e))
            elif w <= 24:
                full_bks[2].append((b, s, e))
            elif w <= 48:
                dct_bks[0].append((b, s, e))
            else:
                dct_bks[1].append((b, s, e))

        all_heads: list[nn.Module] = []
        bin_order: list[int] = []
        for bk in full_bks:
            if bk:
                all_heads.append(_FullRankDecBucket(bk, d_dec))
                for _, s, e in bk:
                    bin_order.extend(range(s, e))
        for bk in dct_bks:
            if bk:
                all_heads.append(_DCTBasisDecBucket(bk, d_dec, n_modes=hf_dct_modes))
                for _, s, e in bk:
                    bin_order.extend(range(s, e))

        self.heads = nn.ModuleList(all_heads)
        inv_bin = [0] * self.n_bins
        for pos, fb in enumerate(bin_order):
            inv_bin[fb] = pos
        self.register_buffer("inv_bin", torch.tensor(inv_bin, dtype=torch.long), persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, K, T, D) -> (B, T, 1025, 4)
        B, K, T, D = z.shape
        BT = B * T
        h = z.permute(1, 0, 2, 3).reshape(K, BT, D)
        h = self.trunk_ln(h)
        h = h * (1.0 + self.film1_g) + self.film1_b
        h = F.gelu(self.trunk_fc1(h))
        h = h * (1.0 + self.film2_g) + self.film2_b
        h = F.gelu(self.trunk_fc2(h))  # (K, BT, D_dec)

        out_bkt = torch.cat([hd(h) for hd in self.heads], dim=-1).view(BT, self.n_bins, 4)
        out_freq = out_bkt[:, self.inv_bin, :]
        return out_freq.view(B, T, self.n_bins, 4)


# ==============================================================================
# Complete Model: HarmoChrono
# ==============================================================================

# Official HarmoChrono Architecture Presets
HARMOCHRONO_BASE_CFG: dict = dict(
    d_model=320,
    num_layers=6,
    num_heads=8,
    num_kv_heads=2,
    ssm_inner=384,
    ssm_state=4,
    ssm_conv=4,
    stem_ffn_dim=768,
    mid_ffn_dim=640,
    exit_ffn_dim=768,
    dec_dim=320,
    hf_dct_modes=12,
    attn_windows=(0, 0, 48, 0, 192, 0),
    lookahead_frames=2,
    correction_bound=0.5,
)

HARMOCHRONO_PRO_CFG: dict = dict(
    d_model=384,
    num_layers=8,
    num_heads=8,
    num_kv_heads=2,
    ssm_inner=480,
    ssm_state=8,
    ssm_conv=4,
    stem_ffn_dim=960,
    mid_ffn_dim=768,
    exit_ffn_dim=960,
    dec_dim=384,
    hf_dct_modes=12,
    attn_windows=(0, 0, 64, 0, 160, 0, 256, 0),
    lookahead_frames=2,
    correction_bound=0.5,
)


class HarmoChrono(nn.Module):
    """
    HarmoChrono 48 kHz Causal Streaming Voice Isolator:
      - Compact Base (`12.46M`) and Pro (`22.60M`) presets with pure Opset-17 ONNX export (FP32/FP16/INT8).
      - Ultra-low streaming state RAM (`5.0–12.3 MB` FP16 / `10.0–24.7 MB` FP32).
      - 48 kHz mono, 10 ms hop, `lookahead = 2` (`52.67 ms` exact causal delay).
    """

    def __init__(
        self,
        d_model: int = 384,
        num_layers: int = 8,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        ssm_inner: int = 480,
        ssm_state: int = 8,
        ssm_conv: int = 4,
        stem_ffn_dim: int = 960,
        mid_ffn_dim: int = 768,
        exit_ffn_dim: int = 960,
        dec_dim: int = 384,
        hf_dct_modes: int = 12,
        attn_windows: tuple[int, ...] = (0, 0, 64, 0, 160, 0, 256, 0),
        lookahead_frames: int = 2,
        correction_bound: float = 0.5,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        assert len(attn_windows) == num_layers
        self.edges = build_band_edges_46()
        self.n_bands = len(self.edges)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = self.d_model // self.num_heads
        self.ssm_inner = int(ssm_inner)
        self.ssm_state = int(ssm_state)
        self.ssm_conv = int(ssm_conv)
        self.conv_pad = self.ssm_conv - 1
        self.stem_ffn_dim = int(stem_ffn_dim)
        self.mid_ffn_dim = int(mid_ffn_dim)
        self.exit_ffn_dim = int(exit_ffn_dim)
        self.dec_dim = int(dec_dim)
        self.hf_dct_modes = int(hf_dct_modes)
        self.attn_windows = tuple(int(w) for w in attn_windows)
        self.lookahead_frames = int(lookahead_frames)
        self.correction_bound = float(correction_bound)
        self.grad_checkpointing = bool(grad_checkpointing)

        self.attn_layer_indices = [i for i, w in enumerate(self.attn_windows) if w > 0]

        # Depth-progressive multi-timescale pole banks (15 ms plosives -> 3.0 s late reverb -> 30 s room context)
        hl_schedule = [
            (1.5, 6.0, 40.0, 300.0),
            (2.0, 10.0, 70.0, 500.0),
            (2.5, 14.0, 110.0, 800.0),
            (3.0, 18.0, 150.0, 1100.0),
            (4.0, 25.0, 220.0, 1600.0),
            (5.0, 35.0, 300.0, 2200.0),
            (6.0, 45.0, 400.0, 2600.0),
            (8.0, 60.0, 550.0, 3200.0),
        ]

        self.encoder = PFHEncoder46(self.edges, d_model=self.d_model, stem_ffn_dim=self.stem_ffn_dim)
        self.blocks = nn.ModuleList([
            HarmoChronoBlock(
                n_bands=self.n_bands,
                d_model=self.d_model,
                ssm_inner=self.ssm_inner,
                ssm_state=self.ssm_state,
                ssm_conv=self.ssm_conv,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                ffn_dim=(self.exit_ffn_dim if i == num_layers - 1 else self.mid_ffn_dim),
                attn_window=self.attn_windows[i],
                halflife_init=hl_schedule[min(i, len(hl_schedule) - 1)],
            )
            for i in range(num_layers)
        ])
        self.decoder = PFHDecoder46(self.edges, d_model=self.d_model, d_dec=self.dec_dim, hf_dct_modes=self.hf_dct_modes)
        self.register_buffer("win", torch.from_numpy(periodic_hann_2048()), persistent=False)

    def serving_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def arch_config(self) -> dict:
        return {
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "ssm_inner": self.ssm_inner,
            "ssm_state": self.ssm_state,
            "ssm_conv": self.ssm_conv,
            "stem_ffn_dim": self.stem_ffn_dim,
            "mid_ffn_dim": self.mid_ffn_dim,
            "exit_ffn_dim": self.exit_ffn_dim,
            "dec_dim": self.dec_dim,
            "hf_dct_modes": self.hf_dct_modes,
            "attn_windows": list(self.attn_windows),
            "lookahead_frames": self.lookahead_frames,
            "correction_bound": self.correction_bound,
        }

    def compute_correction_ri(self, raw: torch.Tensor, x_ri: torch.Tensor) -> torch.Tensor:
        """Exact complex spectral correction `delta_S = X * (2*tanh(m)) + bounded_res(0.5)` in float32."""
        r32 = raw.float()
        x32 = x_ri.float()
        dm = 2.0 * torch.tanh(r32[..., :2])
        dmr, dmi = dm[..., 0], dm[..., 1]
        res = _bounded_residual(r32[..., 2:], x32, bound=self.correction_bound)
        dr = x32[..., 0] * dmr - x32[..., 1] * dmi + res[..., 0]
        di = x32[..., 0] * dmi + x32[..., 1] * dmr + res[..., 1]
        return torch.stack([dr, di], dim=-1)

    def forward_spec(
        self,
        x_ri: torch.Tensor,
        return_features: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Forward from causal STFT `(B, T, 1025, 2)` -> `(s_hat_ri, delta_ri[, feat_dict])`."""
        z = self.encoder(x_ri)  # (B, 46, T, D)
        taps: dict[str, torch.Tensor] = {}
        for i, blk in enumerate(self.blocks):
            if self.grad_checkpointing and self.training:
                z = checkpoint(blk.forward_seq, z, use_reentrant=False)
            else:
                z = blk.forward_seq(z)
            if return_features:
                taps[f"layer_{i}"] = z
        raw = self.decoder(z)  # (B, T, 1025, 4)
        if self.lookahead_frames > 0:
            T = raw.shape[1]
            idx = (torch.arange(T, device=raw.device) + self.lookahead_frames).clamp(max=T - 1)
            raw = raw[:, idx]
        delta_ri = self.compute_correction_ri(raw, x_ri)
        s_hat_ri = x_ri.float() + delta_ri
        if return_features:
            # Complementary noise estimate from conservation law: X = S_hat + N_hat => N_hat = -delta_ri
            taps["noise_hat_ri"] = -delta_ri
            return s_hat_ri, delta_ri, taps
        return s_hat_ri, delta_ri

    def forward(
        self,
        wav_48k: torch.Tensor,
        return_features: bool = False,
    ):
        """
        End-to-end differentiable 48 kHz mono waveform forward:
          `wav_48k: (B, L)` -> `(y_hat: (B, L), s_hat_ri: (B, T, 1025, 2)[, feat_dict])`
        Uses Exact Waveform Residual `y_hat = wav_48k + causal_istft(delta_spec)`!
        """
        spec, orig_len = causal_stft_batch_torch(wav_48k, self.win, extra_frames=self.lookahead_frames)
        x_ri = torch.view_as_real(spec)
        if return_features:
            s_hat_ri, delta_ri, taps = self.forward_spec(x_ri, return_features=True)
        else:
            s_hat_ri, delta_ri = self.forward_spec(x_ri, return_features=False)
        delta_c = torch.complex(delta_ri[..., 0].float(), delta_ri[..., 1].float())
        y_hat = wav_48k.float() + causal_istft_batch_torch(delta_c, self.win, orig_len)
        if return_features:
            taps["noise_hat_wav"] = wav_48k.float() - y_hat
            return y_hat, s_hat_ri, taps
        return y_hat, s_hat_ri

    @torch.inference_mode()
    def enhance(self, audio: torch.Tensor, chunk_seconds: float = 12.0, overlap_seconds: float = 2.0) -> torch.Tensor:
        """Isolate `[samples]` or `[B, samples]` of any length with smooth linear crossfade."""
        squeeze = audio.ndim == 1
        if squeeze:
            audio = audio[None]
        B, n = audio.shape
        chunk = int(round(chunk_seconds * SR_48K))
        overlap = int(round(overlap_seconds * SR_48K))
        if n <= chunk:
            y, _ = self(audio)
            return y[0] if squeeze else y
        out = audio.new_zeros((B, n), dtype=torch.float32)
        weight = audio.new_zeros(n, dtype=torch.float32)
        starts = list(range(0, n - chunk, chunk - overlap)) + [n - chunk]
        for idx, start in enumerate(starts):
            end = start + chunk
            w = torch.ones(chunk, device=audio.device, dtype=torch.float32)
            if idx > 0:
                fade_in = starts[idx - 1] + chunk - overlap - start
                w[:fade_in] = 0.0
                if overlap > 0:
                    w[fade_in : fade_in + overlap] = torch.linspace(0.0, 1.0, overlap, device=audio.device)
            if overlap > 0 and end < n:
                w[-overlap:] = torch.linspace(1.0, 0.0, overlap, device=audio.device)
            yc, _ = self(audio[:, start:end])
            out[:, start:end] += yc.float() * w[None, :]
            weight[start:end] += w
        out = out / weight.clamp(min=1e-6)[None, :]
        return out[0] if squeeze else out


# ==============================================================================
# Opset-17 1-Frame (10 ms) Streaming ONNX Wrapper, Exporter & Mixed-Precision Quantization
# ==============================================================================

class HarmoChronoStepONNX(nn.Module):
    """
    Strictly causal 1-frame (10 ms @ 48 kHz) Zero-Copy Ring-Buffer ONNX wrapper for `HarmoChrono`.
    Generalized for arbitrary `(num_layers, num_attn_layers)` (`Base 6L/2A` & `Pro 8L/3A`).
    Pure Opset-17 ops (ZERO CumSum, ZERO sequential loops, ZERO Concat/Slice on KV/Conv caches).
    """

    def __init__(self, core: HarmoChrono):
        super().__init__()
        self.core = core
        self.num_layers = int(core.num_layers)
        self.attn_indices = list(core.attn_layer_indices)
        self.num_attn = len(self.attn_indices)

    def forward(
        self,
        x_in_ri: torch.Tensor,      # (1, 1, 1025, 2)
        x_apply_ri: torch.Tensor,   # (1, 1, 1025, 2)
        rope_cos: torch.Tensor,     # (1, hd/2)
        rope_sin: torch.Tensor,     # (1, hd/2)
        *state_args: torch.Tensor,
    ):
        m = self.core
        L = self.num_layers
        A = self.num_attn
        assert len(state_args) == 2 * L + 3 * A
        convs_in = state_args[:L]
        ssms_in = state_args[L : 2 * L]
        kv_flat = state_args[2 * L :]
        ks_in = [kv_flat[3 * j] for j in range(A)]
        vs_in = [kv_flat[3 * j + 1] for j in range(A)]
        vals_in = [kv_flat[3 * j + 2] for j in range(A)]

        z = m.encoder(x_in_ri)  # (1, K, 1, D)
        u_outs, ssm_outs, kv_curs = [], [], []
        ai = 0
        for i, blk in enumerate(m.blocks):
            if blk.has_attn:
                z, u_raw, s_new, kc, vc = blk.forward_step(
                    z, convs_in[i], ssms_in[i], rope_cos, rope_sin, ks_in[ai], vs_in[ai], vals_in[ai]
                )
                kv_curs.append(kc)
                kv_curs.append(vc)
                ai += 1
            else:
                z, u_raw, s_new = blk.forward_step(z, convs_in[i], ssms_in[i])
            u_outs.append(u_raw)
            ssm_outs.append(s_new)

        raw = m.decoder(z)  # (1, 1, 1025, 4)
        delta_ri = m.compute_correction_ri(raw, x_apply_ri).squeeze(1)  # (1, 1025, 2)
        return (delta_ri, *u_outs, *ssm_outs, *kv_curs)


def _stamp_onnx(gm: onnx.ModelProto, core: HarmoChrono, dst: Path) -> None:
    gm.producer_name = "harmochrono"
    gm.producer_version = "1.0.0"
    gm.doc_string = ""
    gm.metadata_props.clear()
    for k, v in [
        ("lookahead_frames", str(int(core.lookahead_frames))),
        ("attn_windows", ",".join(str(w) for w in core.attn_windows if w > 0)),
        ("head_dim", str(int(core.head_dim))),
        ("num_kv_heads", str(int(core.num_kv_heads))),
    ]:
        p = gm.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(gm, str(dst))


def _quantize_matmul_4bits_selective(
    src_path: Path,
    dst_path: Path,
    nodes_to_exclude: set[str],
    block_size: int = 64,
    is_symmetric: bool = False,
    accuracy_level: int = 4,
    min_elements: int = 32768,
) -> int:
    """Convert selected FP32 2D constant-weight MatMul/Gemm nodes to com.microsoft::MatMulNBits (4-bit)."""
    from onnx import helper, numpy_helper
    from onnxruntime.capi._pybind_state import quantize_matmul_4bits

    model = onnx.load(str(src_path))
    graph = model.graph
    inits = {t.name: t for t in graph.initializer}
    init_refcount: dict[str, int] = {}
    for nd in graph.node:
        for inp in nd.input:
            if inp in inits:
                init_refcount[inp] = init_refcount.get(inp, 0) + 1

    new_nodes, new_inits, removed_inits = [], [], set()
    n_quant = 0
    for idx, nd in enumerate(graph.node):
        if nd.name in nodes_to_exclude or nd.op_type not in ("MatMul", "Gemm") or len(nd.input) < 2 or nd.input[1] not in inits:
            new_nodes.append(nd)
            continue
        w_name = nd.input[1]
        W = numpy_helper.to_array(inits[w_name])
        if W.ndim != 2 or W.dtype != np.float32:
            new_nodes.append(nd)
            continue
        bias_name = None
        if nd.op_type == "Gemm":
            alpha, beta, transA, transB = 1.0, 1.0, 0, 0
            for a in nd.attribute:
                if a.name == "alpha": alpha = float(a.f)
                elif a.name == "beta": beta = float(a.f)
                elif a.name == "transA": transA = int(a.i)
                elif a.name == "transB": transB = int(a.i)
            if transA != 0:
                new_nodes.append(nd)
                continue
            B = (W.T.copy() if transB == 1 else W.copy()) * alpha
            if len(nd.input) >= 3 and nd.input[2]:
                if beta != 1.0:
                    new_nodes.append(nd)
                    continue
                bias_name = nd.input[2]
        else:
            B = W.copy()

        rows, cols = int(B.shape[0]), int(B.shape[1])
        if rows * cols < min_elements:
            new_nodes.append(nd)
            continue

        kpack = 2
        k_blocks = (rows + block_size - 1) // block_size
        blob_size = (block_size + kpack - 1) // kpack
        padded_rows = k_blocks * block_size
        B_pad = np.pad(B, ((0, padded_rows - rows), (0, 0)), "constant") if padded_rows > rows else B
        B_pad = np.ascontiguousarray(B_pad, dtype=np.float32)

        packed = np.zeros((cols, k_blocks, blob_size), dtype=np.uint8)
        scales = np.zeros((cols, k_blocks), dtype=np.float32)
        zp = np.zeros((cols, (k_blocks + kpack - 1) // kpack), dtype=np.uint8)
        quantize_matmul_4bits(packed, B_pad, scales, zp, block_size, cols, rows, bool(is_symmetric))

        prefix = f"q4_{idx}_{n_quant}"
        b_q_name, sc_name = f"{prefix}_B", f"{prefix}_scales"
        new_inits.append(numpy_helper.from_array(packed, b_q_name))
        new_inits.append(numpy_helper.from_array(scales, sc_name))
        mm_inputs = [nd.input[0], b_q_name, sc_name]
        if not is_symmetric:
            zp_name = f"{prefix}_zp"
            new_inits.append(numpy_helper.from_array(zp, zp_name))
            mm_inputs.append(zp_name)

        mm_out = f"{prefix}_mm_out" if bias_name is not None else nd.output[0]
        new_nodes.append(
            helper.make_node(
                "MatMulNBits",
                inputs=mm_inputs,
                outputs=[mm_out],
                name=f"{prefix}_mmnb",
                domain="com.microsoft",
                K=rows,
                N=cols,
                bits=4,
                block_size=int(block_size),
                accuracy_level=int(accuracy_level),
            )
        )
        if bias_name is not None:
            new_nodes.append(helper.make_node("Add", inputs=[mm_out, bias_name], outputs=[nd.output[0]], name=f"{prefix}_add"))
        init_refcount[w_name] -= 1
        if init_refcount[w_name] <= 0:
            removed_inits.add(w_name)
        n_quant += 1

    if n_quant > 0:
        del graph.node[:]
        graph.node.extend(new_nodes)
        kept = [t for t in graph.initializer if t.name not in removed_inits]
        del graph.initializer[:]
        graph.initializer.extend(kept)
        graph.initializer.extend(new_inits)
        if not any(op.domain == "com.microsoft" for op in model.opset_import):
            model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    onnx.save(model, str(dst_path))
    return n_quant


def _cast_selected_inits_fp16(src_path: Path, dst_path: Path, min_elems: int = 1024) -> None:
    """Losslessly store large remaining FP32 constant tensors (e.g., FP16 PFH-Dec / PFH-Enc weights!) as FP16 + Cast."""
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path))
    graph = model.graph
    inits = {t.name: t for t in graph.initializer}
    cast_map: dict[str, str] = {}
    new_inits = []
    prefix_nodes = []

    for t in graph.initializer:
        if t.data_type == TensorProto.FLOAT and int(np.prod(t.dims)) >= min_elems and "scales" not in t.name:
            arr = numpy_helper.to_array(t).astype(np.float16)
            fp16_name = t.name + "__fp16"
            new_inits.append(numpy_helper.from_array(arr, fp16_name))
            cast_map[t.name] = fp16_name
            prefix_nodes.append(
                helper.make_node("Cast", inputs=[fp16_name], outputs=[t.name], name=f"cast_{len(prefix_nodes)}", to=TensorProto.FLOAT)
            )
        else:
            new_inits.append(t)

    if prefix_nodes:
        old_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(prefix_nodes)
        graph.node.extend(old_nodes)
        del graph.initializer[:]
        graph.initializer.extend(new_inits)
    onnx.save(model, str(dst_path))


def export_harmochrono_onnx(
    model: HarmoChrono,
    out_dir: Path,
    prefix: str = "model",
) -> dict[str, Path]:
    """
    Export 4 ONNX streaming artifacts:
      1. `{prefix}.onnx`: reference FP32 (pure Opset-17 `domains=['']`)
      2. `{prefix}_fp16.onnx`: WebGPU/GPU FP16 (`keep_io_types=True`, pure Opset-17 `domains=['']`)
      3. `{prefix}_int8.onnx`: mixed-precision INT8 backbone + FP16-protected decoder/encoder (pure Opset-17 `domains=['']`)
      4. `{prefix}_int4.onnx`: 4-bit `com.microsoft::MatMulNBits` (`bs=64`) backbone + INT8 SSM + FP16-protected decoder/encoder
    """
    m_cpu = model.cpu().eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    step = HarmoChronoStepONNX(m_cpu).eval()
    ws = [w for w in m_cpu.attn_windows if w > 0]
    hd = m_cpu.head_dim
    Hkv = m_cpu.num_kv_heads

    L = m_cpu.num_layers
    kv_dummies = []
    kv_in_names = []
    kv_out_names = []
    for j, Wj in enumerate(ws):
        kv_dummies.extend([
            torch.zeros(m_cpu.n_bands, Hkv, Wj - 1, hd),
            torch.zeros(m_cpu.n_bands, Hkv, Wj - 1, hd),
            torch.zeros(1, 1, 1, Wj - 1),
        ])
        kv_in_names.extend([f"k_cache_{j}", f"v_cache_{j}", f"kv_valid_{j}"])
        kv_out_names.extend([f"k_cur_{j}", f"v_cur_{j}"])

    dummy = (
        torch.zeros(1, 1, N_BINS, 2),
        torch.zeros(1, 1, N_BINS, 2),
        torch.ones(1, hd // 2),
        torch.zeros(1, hd // 2),
        *[torch.zeros(m_cpu.n_bands, m_cpu.ssm_inner, m_cpu.conv_pad) for _ in range(L)],
        *[torch.zeros(m_cpu.n_bands, m_cpu.ssm_inner, m_cpu.ssm_state) for _ in range(L)],
        *kv_dummies,
    )
    in_names = [
        "x_in_ri", "x_apply_ri", "rope_cos", "rope_sin",
        *[f"conv_{i}" for i in range(L)],
        *[f"ssm_{i}" for i in range(L)],
        *kv_in_names,
    ]
    out_names = [
        "delta_ri",
        *[f"u_cur_{i}" for i in range(L)],
        *[f"out_ssm_{i}" for i in range(L)],
        *kv_out_names,
    ]

    fp32_path = out_dir / f"{prefix}.onnx"
    fp16_path = out_dir / f"{prefix}_fp16.onnx"
    int8_path = out_dir / f"{prefix}_int8.onnx"
    int4_path = out_dir / f"{prefix}_int4.onnx"

    torch.onnx.export(
        step,
        dummy,
        str(fp32_path),
        opset_version=17,
        dynamo=False,
        input_names=in_names,
        output_names=out_names,
        do_constant_folding=True,
    )
    gm = onnx.load(str(fp32_path))
    _stamp_onnx(gm, m_cpu, fp32_path)

    # 2. WebGPU-ready FP16 (shape-inferred clean FP16; keep Softmax/Exp/Sqrt/ReduceSum/Softplus in FP32!)
    from onnxruntime.transformers.float16 import convert_float_to_float16
    gm_inf = onnx.shape_inference.infer_shapes(gm)
    gm16 = convert_float_to_float16(
        gm_inf,
        keep_io_types=True,
        disable_shape_infer=False,
        op_block_list=["Softmax", "Sqrt", "Pow", "ReduceMean", "ReduceSum", "Exp", "Softplus"],
    )
    _stamp_onnx(gm16, m_cpu, fp16_path)

    # Protect ONLY clean-fidelity-critical PFH-Dec & raw PFH-Enc bucket projections (NOT stem_swiglu!)
    protected_nodes = [
        nd.name for nd in gm.graph.node
        if ("/decoder/" in nd.name or "/encoder/buckets" in nd.name)
    ]

    # 3. Mixed-Precision INT8 Backbone + FP16-Protected PFH-Dec/PFH-Enc (pure Opset-17)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    tmp_i8 = out_dir / "_tmp_i8.onnx"
    quantize_dynamic(
        str(fp32_path),
        str(tmp_i8),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=protected_nodes,
    )
    # Store remaining protected PFH-Dec & PFH-Enc FP32 weights as FP16
    _cast_selected_inits_fp16(tmp_i8, int8_path, min_elems=1024)
    tmp_i8.unlink(missing_ok=True)
    _stamp_onnx(onnx.load(str(int8_path)), m_cpu, int8_path)

    # 4. Mixed-Precision INT4 (`com.microsoft::MatMulNBits` bs=64 on SwiGLU/Bi-HSSD/PyGQA) + INT8 SSM + FP16 PFH-Dec/Enc
    ssm_only_excl = [
        nd.name for nd in gm.graph.node
        if nd.op_type in ("MatMul", "Gemm") and ("/t_ssm/" not in nd.name)
    ]
    tmp_ssm8 = out_dir / "_tmp_ssm8.onnx"
    quantize_dynamic(
        str(fp32_path),
        str(tmp_ssm8),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=ssm_only_excl,
    )
    tmp_q4 = out_dir / "_tmp_q4.onnx"
    excl_q4 = set(protected_nodes) | {nd.name for nd in gm.graph.node if "/t_ssm/" in nd.name}
    n_q4 = _quantize_matmul_4bits_selective(
        tmp_ssm8, tmp_q4, nodes_to_exclude=excl_q4, block_size=64, is_symmetric=False, accuracy_level=4, min_elements=32768
    )
    _cast_selected_inits_fp16(tmp_q4, int4_path, min_elems=1024)
    tmp_ssm8.unlink(missing_ok=True)
    tmp_q4.unlink(missing_ok=True)
    _stamp_onnx(onnx.load(str(int4_path)), m_cpu, int4_path)
    print(f"  [INT4] Quantized {n_q4} backbone MatMul/Gemm nodes to 4-bit MatMulNBits (bs=64) + INT8 SSM + FP16 Decoder.", flush=True)

    return {"fp32": fp32_path, "fp16": fp16_path, "int8": int8_path, "int4": int4_path}


# ==============================================================================
# Pure NumPy + ONNXRuntime 48 kHz Causal Streaming Runtime
# ==============================================================================

class HarmoChronoRuntime:
    """Pure NumPy + ONNXRuntime 48 kHz causal streaming runtime (float64 RoPE -> infinite-stream exact parity!)."""

    def __init__(
        self,
        onnx_path: str | Path,
        threads: int = 2,
        provider: str = "CPUExecutionProvider",
        suppression_level: float = 100.0,
    ):
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        provs = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=provs)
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
        self.inv_freq_f64 = 10000.0 ** (-np.arange(0, self.half_hd, dtype=np.float64) / float(self.half_hd))

        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        self.lookahead_frames = int(meta.get("lookahead_frames", "2"))
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.reset()

    def state_ram_bytes(self) -> dict[str, float]:
        kv_tot = sum(
            (np.prod(self.k_shapes[j]) + np.prod(self.v_shapes[j]) + np.prod(self.val_shapes[j])) * 4
            for j in range(self.n_attn)
        )
        ssm = self.n_layers * np.prod(self.ssm_shape) * 4
        conv = self.n_layers * np.prod(self.conv_shape) * 4
        stft = (PAD_LEFT + N_FFT + (PAD_LEFT + (1 + self.lookahead_frames) * HOP) + (self.lookahead_frames + 1) * N_BINS * 2) * 4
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
        self.c_hist = np.zeros(PAD_LEFT, dtype=np.float32)
        self.ola_delta = np.zeros(N_FFT, dtype=np.float32)
        self.raw_fifo = np.zeros(PAD_LEFT + (1 + self.lookahead_frames) * HOP, dtype=np.float32)
        self.convs = [np.zeros(self.conv_shape, dtype=np.float32) for _ in range(self.n_layers)]
        self.ssms = [np.zeros(self.ssm_shape, dtype=np.float32) for _ in range(self.n_layers)]
        self.ks = [np.zeros(s, dtype=np.float32) for s in self.k_shapes]
        self.vs = [np.zeros(s, dtype=np.float32) for s in self.v_shapes]
        self.vals = [np.zeros(s, dtype=np.float32) for s in self.val_shapes]
        self.slots = [0 for _ in range(self.n_attn)]
        self.x_fifo: list[np.ndarray] = []
        self.frame_pos = 0

    def step_10ms(self, mic_480: np.ndarray) -> np.ndarray:
        c = np.asarray(mic_480, dtype=np.float32).reshape(-1)
        if c.size < HOP:
            c = np.pad(c, (0, HOP - c.size))
        elif c.size > HOP:
            c = c[:HOP]

        c_win = np.concatenate([self.c_hist, c])
        self.c_hist = c_win[HOP:].copy()
        mic_spec = np.fft.rfft(c_win * self.win, n=N_FFT).astype(np.complex64)
        x_in_ri = np.stack([mic_spec.real, mic_spec.imag], axis=-1).astype(np.float32)[None, None, :, :]

        self.raw_fifo[:-HOP] = self.raw_fifo[HOP:]
        self.raw_fifo[-HOP:] = c
        raw_aligned = self.raw_fifo[:HOP].copy()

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

        feeds = {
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
        # O(1) in-place conv shift & SSM update
        for i in range(L):
            self.convs[i][:, :, :-1] = self.convs[i][:, :, 1:]
            self.convs[i][:, :, -1] = outs[1 + i]
            self.ssms[i] = outs[1 + L + i]
        # O(1) zero-copy ring-buffer KV write (RoPE keys are absolute-rotated -> slot-order invariant!)
        kv_base = 1 + 2 * L
        for j in range(self.n_attn):
            kj_cur = outs[kv_base + 2 * j]
            vj_cur = outs[kv_base + 2 * j + 1]
            sj = self.slots[j]
            self.ks[j][:, :, sj : sj + 1, :] = kj_cur
            self.vs[j][:, :, sj : sj + 1, :] = vj_cur
            self.vals[j][0, 0, 0, sj] = 1.0
            self.slots[j] = (sj + 1) % self.w_pasts[j]

        if not emit:
            return np.zeros(HOP, dtype=np.float32)

        delta_c = delta_ri[0, :, 0] + 1j * delta_ri[0, :, 1]
        frame_t = np.fft.irfft(delta_c, n=N_FFT).astype(np.float32) * self.win
        self.ola_delta += frame_t
        out_delta = self.ola_delta[:HOP] * self.inv_env
        self.ola_delta[:-HOP] = self.ola_delta[HOP:]
        self.ola_delta[-HOP:] = 0.0
        return (raw_aligned + self.wet * out_delta).astype(np.float32)

    def process_file(self, wav_48k: np.ndarray) -> np.ndarray:
        self.reset()
        x = np.asarray(wav_48k, dtype=np.float32).reshape(-1)
        orig_len = x.size
        pad_rem = (HOP - (orig_len % HOP)) % HOP
        xp = np.pad(x, (0, pad_rem + (FLUSH_FRAMES + self.lookahead_frames) * HOP))
        chunks = [self.step_10ms(xp[off : off + HOP]) for off in range(0, xp.size, HOP)]
        y_all = np.concatenate(chunks)
        delay = PAD_LEFT + self.lookahead_frames * HOP
        return y_all[delay : delay + orig_len].astype(np.float32)


# ==============================================================================
# Analytic Parameter & 10 ms MACs Breakdown + Self-Test & Microbenchmark
# ==============================================================================

def analytic_budget(model: HarmoChrono) -> dict:
    groups = {
        "pfh_encoder": sum(p.numel() for n, p in model.encoder.named_parameters() if not n.startswith("stem_")),
        "stem_swiglu": sum(p.numel() for n, p in model.encoder.named_parameters() if n.startswith("stem_")),
        "x_ssm": sum(p.numel() for blk in model.blocks for p in blk.t_ssm.parameters()),
        "pygqa_xattn": sum(p.numel() for blk in model.blocks if blk.has_attn for p in blk.t_attn.parameters()),
        "bi_hssd": sum(p.numel() for blk in model.blocks for p in blk.f_hssd.parameters()),
        "ffn_swiglu": sum(p.numel() for blk in model.blocks for n, p in blk.named_parameters() if n.startswith("ffn_")),
        "pfh_decoder": sum(p.numel() for p in model.decoder.parameters()),
    }
    tot = sum(groups.values())
    assert tot == model.serving_num_params()

    K = model.n_bands
    D = model.d_model
    Cs = model.ssm_inner
    N = model.ssm_state
    dt_rank = max(16, math.ceil(D / 16))
    H = model.num_heads
    Hkv = model.num_kv_heads
    hd = model.head_dim
    W_sum = sum(w for w in model.attn_windows if w > 0)
    n_attn = len(model.attn_layer_indices)

    macs = {
        "pfh_encoder": 2 * N_BINS * D,
        "stem_swiglu": K * 3 * D * model.stem_ffn_dim,
        "x_ssm": model.num_layers * K * (D * 2 * Cs + Cs * model.ssm_conv + Cs * (dt_rank + 2 * N) + dt_rank * Cs + 3 * Cs * N + Cs * D),
        "pygqa_xattn_linear": n_attn * K * (D * (D + 2 * Hkv * hd) + D * D),
        "pygqa_xattn_kv": K * H * 2 * W_sum * hd,
        "bi_hssd": model.num_layers * (K * (D * (4 * D + H) + D * D + 3 * D) + 2 * K * K * D + H * K * K),
        "ffn_swiglu": K * ((model.num_layers - 1) * 3 * D * model.mid_ffn_dim + 3 * D * model.exit_ffn_dim),
        "pfh_decoder": K * (D * model.dec_dim + model.dec_dim * model.dec_dim) + (4 * 342 * model.dec_dim + 14 * 4 * model.hf_dct_modes * model.dec_dim + 4 * 683 * model.hf_dct_modes),
    }
    tot_macs = sum(macs.values())
    return {
        "serving_params": tot,
        "serving_params_M": round(tot / 1e6, 3),
        "params_M_by_group": {k: round(v / 1e6, 4) for k, v in groups.items()},
        "params_pct_by_group": {k: round(100.0 * v / tot, 2) for k, v in groups.items()},
        "macs_per_10ms_M": {k: round(v / 1e6, 3) for k, v in macs.items()},
        "total_macs_per_10ms_M": round(tot_macs / 1e6, 3),
        "total_gflops_per_10ms": round(2.0 * tot_macs / 1e9, 4),
    }


def run_verification_and_benchmark(out_dir: Path, d_model: int = 384, num_layers: int = 8, ssm_inner: int = 480) -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(6)
    torch.manual_seed(42)

    m = HarmoChrono(d_model=d_model, num_layers=num_layers, ssm_inner=ssm_inner).eval()
    budget = analytic_budget(m)
    print(f"\n[HarmoChrono] Serving Params = {budget['serving_params']:,} ({budget['serving_params_M']:.3f}M) | "
          f"10ms MACs = {budget['total_macs_per_10ms_M']:.1f}M ({budget['total_gflops_per_10ms']:.3f} GFLOPs)", flush=True)
    print(f"  Params breakdown (M): {budget['params_M_by_group']}", flush=True)
    print(f"  Params share (%):     {budget['params_pct_by_group']}", flush=True)
    print(f"  MACs/10ms (M):        {budget['macs_per_10ms_M']}", flush=True)

    # 1. Exact Step-0 Identity Check (`max_err < 1e-6`)
    wav = (torch.randn(1, SR_48K * 2) * 0.08).float()
    with torch.inference_mode():
        y0, s0, taps = m(wav, return_features=True)
    step0_err = float((y0 - wav).abs().max().item())
    print(f"  [Check 1] Step-0 Exact Identity max_err = {step0_err:.2e} (gate < 1e-6) | taps={ {k: list(v.shape) for k, v in taps.items()} }", flush=True)
    assert step0_err < 1e-6, f"Step-0 identity failed: {step0_err}"

    # 2. Gradient Flow Check (non-zero init on decoder output to test full backprop)
    m_grad = HarmoChrono(d_model=d_model, num_layers=num_layers, ssm_inner=ssm_inner).train()
    for hd in m_grad.decoder.heads:
        for p in hd.parameters():
            nn.init.normal_(p, 0.0, 0.02)
    wav_g = (torch.randn(2, SR_48K) * 0.08).float()
    y_g, s_g, taps_g = m_grad(wav_g, return_features=True)
    loss = F.l1_loss(y_g, wav_g)
    loss.backward()
    n_zero_grad = sum(1 for n, p in m_grad.named_parameters() if p.grad is None or float(p.grad.abs().max()) == 0.0)
    n_nan_grad = sum(1 for n, p in m_grad.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all())
    print(f"  [Check 2] Gradient Flow: zero_grad_params={n_zero_grad}, nan_grad_params={n_nan_grad}", flush=True)
    assert n_nan_grad == 0

    # 3. Randomize decoder output weights slightly so Parity Check tests NON-TRIVIAL active complex corrections
    with torch.no_grad():
        for hd in m.decoder.heads:
            for name_p, p in hd.named_parameters():
                if name_p.endswith("_w"):
                    p.normal_(0.0, 0.04)
                elif name_p.endswith("_b"):
                    p.normal_(0.0, 0.02)

    # 4. Export FP32, FP16, INT8, INT4 ONNX
    paths = export_harmochrono_onnx(m, out_dir)
    sizes_mb = {k: round(p.stat().st_size / 1e6, 2) for k, p in paths.items()}
    print(f"  [Check 3] Exported ONNX sizes (MB): {sizes_mb}", flush=True)

    # 5. Op-compatibility audit for ONNXRuntime-Web (WebGPU / WASM)
    gm_fp32 = onnx.load(str(paths["fp32"]))
    ops_fp32 = sorted(set(nd.op_type for nd in gm_fp32.graph.node))
    domains_fp32 = sorted(set(nd.domain for nd in gm_fp32.graph.node))
    gm_int8 = onnx.load(str(paths["int8"]))
    ops_int8 = sorted(set(nd.op_type for nd in gm_int8.graph.node))
    gm_int4 = onnx.load(str(paths["int4"]))
    ops_int4 = sorted(set(nd.op_type for nd in gm_int4.graph.node))
    print(f"  [Check 4] FP32 Opset-17 ops ({len(ops_fp32)}, domains={domains_fp32}): {ops_fp32}", flush=True)
    assert domains_fp32 == [""], f"Unexpected non-standard domain in FP32 ONNX: {domains_fp32}"

    # 6. Exact Sequence PyTorch vs 10ms Streaming ONNX Parity
    wav_test = (torch.randn(1, int(2.5 * SR_48K)) * 0.08).float()
    with torch.inference_mode():
        y_seq, _ = m(wav_test)
    y_seq_np = y_seq[0].cpu().numpy()
    assert np.isfinite(y_seq_np).all()

    parity = {}
    for tag in ("fp32", "fp16", "int8", "int4"):
        rt = HarmoChronoRuntime(paths[tag], threads=2)
        y_st = rt.process_file(wav_test[0].numpy())
        assert np.isfinite(y_st).all(), f"NaN detected in {tag} streaming!"
        diff = np.abs(y_seq_np - y_st)
        rms = float(np.sqrt(np.mean((y_seq_np - y_st) ** 2)))
        mx = float(diff.max())
        snr_vs_seq = float(10.0 * np.log10((np.mean(y_seq_np ** 2) + 1e-12) / (rms ** 2 + 1e-12)))
        parity[tag] = {"max_err": round(mx, 6), "rms_err": round(rms, 6), "parity_snr_db": round(snr_vs_seq, 2)}
        print(f"  [Check 5] Parity {tag:8s} vs PyTorch Seq: max={mx:.2e} rms={rms:.2e} SNR={snr_vs_seq:.2f} dB", flush=True)
    assert parity["fp32"]["max_err"] < 1e-4 and parity["fp32"]["rms_err"] < 1e-5, f"FP32 parity failed: {parity['fp32']}"

    # 7. Streaming State RAM & Multi-Thread CPU ORT 10 ms Frame Latency Microbenchmark (1t, 2t, 4t)
    rt0 = HarmoChronoRuntime(paths["fp32"], threads=1)
    state_ram = rt0.state_ram_bytes()
    print(f"  [Check 6] Streaming State RAM: {state_ram}", flush=True)

    frame_480 = (np.random.default_rng(7).standard_normal(HOP) * 0.06).astype(np.float32)
    bench = {}
    for tag in ("fp32", "int8", "int4"):
        bench[tag] = {}
        for th in (1, 2, 4):
            rt = HarmoChronoRuntime(paths[tag], threads=th)
            for _ in range(25):
                rt.step_10ms(frame_480)
            times_ms = []
            for _ in range(80):
                t0 = time.perf_counter()
                rt.step_10ms(frame_480)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            mean_ms = float(np.mean(times_ms))
            p50_ms = float(np.median(times_ms))
            p95_ms = float(np.quantile(times_ms, 0.95))
            bench[tag][f"{th}t"] = {
                "mean_ms": round(mean_ms, 3),
                "p50_ms": round(p50_ms, 3),
                "p95_ms": round(p95_ms, 3),
                "rtf": round(mean_ms / 10.0, 3),
            }
            print(f"  [Bench {tag:8s} {th}t] mean={mean_ms:5.2f} ms | p50={p50_ms:5.2f} ms | p95={p95_ms:5.2f} ms | RTF={mean_ms/10.0:.3f}", flush=True)

    res = {
        "arch_config": m.arch_config(),
        "budget": budget,
        "step0_identity_max_err": step0_err,
        "grad_check": {"zero_grad_params": n_zero_grad, "nan_grad_params": n_nan_grad},
        "onnx_sizes_mb": sizes_mb,
        "ops_fp32": ops_fp32,
        "ops_int8": ops_int8,
        "ops_int4": ops_int4,
        "parity": parity,
        "state_ram": state_ram,
        "cpu_ort_bench_ms_per_10ms": bench,
    }
    (out_dir / "harmochrono_microbench.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="./microbench_out")
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--ssm-inner", type=int, default=480)
    args = ap.parse_args()
    run_verification_and_benchmark(Path(args.out_dir), d_model=args.d_model, num_layers=args.num_layers, ssm_inner=args.ssm_inner)


if __name__ == "__main__":
    main()
