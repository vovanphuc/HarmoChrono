"""Command-line interface for HarmoChrono (`harmochrono clean` & `harmochrono bench`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .runtime import HOP_SAMPLES, SAMPLE_RATE, VoiceIsolator


def _load_isolator(args: argparse.Namespace) -> VoiceIsolator:
    if args.onnx:
        return VoiceIsolator.from_onnx(
            args.onnx,
            threads=args.threads,
            provider=args.provider,
            suppression_level=args.level,
        )
    return VoiceIsolator.from_pretrained(
        model_id=args.model,
        variant=args.variant,
        threads=args.threads,
        provider=args.provider,
        suppression_level=args.level,
    )


def cmd_clean(args: argparse.Namespace) -> int:
    iso = _load_isolator(args)
    in_p = Path(args.input)
    out_p = Path(args.output)
    t0 = time.perf_counter()
    y, sr = iso.process_file(in_p, out_p, preserve_sample_rate=not args.force_48k)
    dt = time.perf_counter() - t0
    dur = y.size / float(sr)
    print(
        f"[HarmoChrono] {in_p.name} -> {out_p} ({dur:.2f}s @ {sr} Hz) "
        f"in {dt:.2f}s (RTF={dt / max(1e-6, dur):.3f}x, delay={iso.algorithmic_delay_ms:.2f} ms)"
    )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    iso = _load_isolator(args)
    rng = np.random.default_rng(7)
    frame = (rng.standard_normal(HOP_SAMPLES) * 0.05).astype(np.float32)
    for _ in range(args.warmup):
        iso.step_10ms(frame)
    ts = []
    for _ in range(args.frames):
        t0 = time.perf_counter()
        iso.step_10ms(frame)
        ts.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(ts))
    p50_ms = float(np.median(ts))
    p95_ms = float(np.quantile(ts, 0.95))
    ram = iso.state_ram_mb()
    print(f"[HarmoChrono Bench] onnx={iso.onnx_path.name} threads={args.threads} provider={args.provider}")
    print(f"  Latency / 10ms hop : mean={mean_ms:.2f} ms | p50={p50_ms:.2f} ms | p95={p95_ms:.2f} ms | RTF={mean_ms/10.0:.3f}")
    print(f"  Algorithmic delay  : {iso.algorithmic_delay_ms:.2f} ms ({iso.algorithmic_delay_samples} samples @ {SAMPLE_RATE} Hz)")
    print(f"  Streaming state RAM: {ram['total_fp32_mb']:.2f} MB (FP32) / {ram['total_fp16_mb']:.2f} MB (FP16)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="harmochrono", description="48 kHz real-time streaming Voice Isolator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default="pro", help="Model preset ('pro' | 'base') or HF repo ID")
        p.add_argument("--variant", default="int8", choices=["int8", "fp16", "fp32", "int4"])
        p.add_argument("--onnx", default="", help="Optional local .onnx path (skips Hugging Face Hub)")
        p.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU threads")
        p.add_argument("--provider", default="CPUExecutionProvider", help="ONNX Runtime execution provider")
        p.add_argument("--level", type=float, default=100.0, help="Suppression wet/dry level 0..100")

    p_cln = sub.add_parser("clean", help="Isolate speech from an audio file")
    p_cln.add_argument("input", help="Path to noisy input WAV/FLAC")
    p_cln.add_argument("output", help="Path to cleaned output WAV")
    p_cln.add_argument("--force-48k", action="store_true", help="Always save output at 48 kHz")
    add_common(p_cln)
    p_cln.set_defaults(func=cmd_clean)

    p_b = sub.add_parser("bench", help="Benchmark 10 ms streaming frame latency & state RAM")
    p_b.add_argument("--warmup", type=int, default=25)
    p_b.add_argument("--frames", type=int, default=100)
    add_common(p_b)
    p_b.set_defaults(func=cmd_bench)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
