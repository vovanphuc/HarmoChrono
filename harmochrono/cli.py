"""Command-line interface for HarmoChrono (`harmochrono clean` & `harmochrono bench`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .runtime import HOP_SAMPLES, SAMPLE_RATE, VoiceIsolator, _parse_device_spec


def _resolve_cli_variant(args: argparse.Namespace, for_bench: bool = False) -> str:
    if args.variant != "auto":
        return str(args.variant)
    kind, _ = _parse_device_spec(args.device, args.provider)
    if kind in ("cuda", "tensorrt"):
        # `clean` prefers Block-64 FP16 (640 ms/call, 100-200x RT on NVIDIA GPUs);
        # `bench` defaults to 10 ms FP16 streaming unless `--variant block64_fp16` is passed.
        return "fp16" if for_bench else "block64_fp16"
    return "int8"


def _load_isolator(args: argparse.Namespace, for_bench: bool = False) -> VoiceIsolator:
    kwargs = dict(
        threads=args.threads,
        provider=args.provider,
        device=args.device,
        cuda_graph=not args.no_cuda_graph,
        trt_cache_dir=args.trt_cache or None,
        suppression_level=args.level,
    )
    if args.onnx:
        return VoiceIsolator.from_onnx(args.onnx, **kwargs)
    return VoiceIsolator.from_pretrained(
        model_id=args.model,
        variant=_resolve_cli_variant(args, for_bench=for_bench),
        **kwargs,
    )


def cmd_clean(args: argparse.Namespace) -> int:
    iso = _load_isolator(args, for_bench=False)
    in_p = Path(args.input)
    out_p = Path(args.output)
    t0 = time.perf_counter()
    y, sr = iso.process_file(in_p, out_p, preserve_sample_rate=not args.force_48k)
    dt = time.perf_counter() - t0
    dur = y.size / float(sr)
    mode = f"Block-{iso.block_frames}" if iso.is_block_mode else "10ms"
    cg = "+CUDAGraph" if iso.cuda_graph_enabled else ""
    iob = "+IOBind" if iso.use_cuda_iobinding else ""
    print(
        f"[HarmoChrono] {in_p.name} -> {out_p} ({dur:.2f}s @ {sr} Hz) "
        f"in {dt:.2f}s (RTF={dt / max(1e-6, dur):.3f}x, {mode}, {iso.active_provider}{iob}{cg}, "
        f"delay={iso.algorithmic_delay_ms:.2f} ms)"
    )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    iso = _load_isolator(args, for_bench=True)
    rng = np.random.default_rng(7)
    ram = iso.state_ram_mb()
    cg = "+CUDAGraph" if iso.cuda_graph_enabled else ""
    iob = "+IOBind" if iso.use_cuda_iobinding else ""

    if iso.is_block_mode:
        blk_len = iso.block_frames * HOP_SAMPLES
        blk = (rng.standard_normal(blk_len) * 0.05).astype(np.float32)
        warmup_blocks = max(2, min(args.warmup, 5))
        bench_blocks = max(5, min(args.frames, 30))
        for _ in range(warmup_blocks):
            iso.step_block(blk)
        ts = []
        for _ in range(bench_blocks):
            t0 = time.perf_counter()
            iso.step_block(blk)
            ts.append((time.perf_counter() - t0) * 1000.0)
        mean_blk = float(np.mean(ts))
        p50_blk = float(np.median(ts))
        eff_10ms = mean_blk / float(iso.block_frames)
        rtf = eff_10ms / 10.0
        print(
            f"[HarmoChrono Bench] onnx={iso.onnx_path.name} mode=Block-{iso.block_frames} "
            f"provider={iso.active_provider}{iob}{cg} threads={args.threads}"
        )
        print(
            f"  Latency / {iso.block_frames * 10}ms blk: mean={mean_blk:.2f} ms | p50={p50_blk:.2f} ms | "
            f"eff/10ms={eff_10ms:.3f} ms | RTF={rtf:.4f} ({1.0 / max(rtf, 1e-6):.1f}x RT)"
        )
    else:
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
        print(
            f"[HarmoChrono Bench] onnx={iso.onnx_path.name} mode=10ms "
            f"provider={iso.active_provider}{iob}{cg} threads={args.threads}"
        )
        print(
            f"  Latency / 10ms hop : mean={mean_ms:.2f} ms | p50={p50_ms:.2f} ms | "
            f"p95={p95_ms:.2f} ms | RTF={mean_ms / 10.0:.3f}"
        )

    print(f"  Algorithmic delay  : {iso.algorithmic_delay_ms:.2f} ms ({iso.algorithmic_delay_samples} samples @ {SAMPLE_RATE} Hz)")
    print(f"  Streaming state RAM: {ram['total_fp32_mb']:.2f} MB (FP32) / {ram['total_fp16_mb']:.2f} MB (FP16)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="harmochrono", description="48 kHz real-time streaming Voice Isolator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default="pro", help="Model preset ('pro' | 'base') or HF repo ID")
        p.add_argument(
            "--variant",
            default="auto",
            choices=["auto", "int8", "fp16", "block64_fp16", "fp32", "int4"],
            help="ONNX variant ('auto' picks block64_fp16/fp16 on GPU, int8 on CPU)",
        )
        p.add_argument("--onnx", default="", help="Optional local .onnx path (skips Hugging Face Hub)")
        p.add_argument(
            "--device",
            default="auto",
            help="Device: 'auto' (uses NVIDIA CUDA if available), 'cpu', 'cuda', 'cuda:0', or 'tensorrt'",
        )
        p.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU threads")
        p.add_argument("--provider", default=None, help="Optional explicit ONNX Runtime execution provider")
        p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture on CUDA EP")
        p.add_argument("--trt-cache", default="", help="Directory for TensorRT FP16 engine cache")
        p.add_argument("--level", type=float, default=100.0, help="Suppression wet/dry level 0..100")

    p_cln = sub.add_parser("clean", help="Isolate speech from an audio file")
    p_cln.add_argument("input", help="Path to noisy input WAV/FLAC")
    p_cln.add_argument("output", help="Path to cleaned output WAV")
    p_cln.add_argument("--force-48k", action="store_true", help="Always save output at 48 kHz")
    add_common(p_cln)
    p_cln.set_defaults(func=cmd_clean)

    p_b = sub.add_parser("bench", help="Benchmark streaming frame or Block-64 latency & state RAM")
    p_b.add_argument("--warmup", type=int, default=25)
    p_b.add_argument("--frames", type=int, default=100)
    add_common(p_b)
    p_b.set_defaults(func=cmd_bench)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
