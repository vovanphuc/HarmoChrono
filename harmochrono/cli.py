"""Command-line tools for HarmoChrono speech and stereo models."""

from __future__ import annotations

import argparse
import os
import stat
import sys
import time
from pathlib import Path

import numpy as np

from .runtime import (
    _VARIANT_FILENAMES,
    DEFAULT_MODELS,
    VoiceIsolator,
    _parse_device_spec,
)
from .separation import MusicSeparator
from .version import __version__
from .voice_lock import VoiceLock


def _resolve_cli_variant(args: argparse.Namespace, for_bench: bool = False) -> str:
    if args.variant != "auto":
        return str(args.variant)
    kind, _ = _parse_device_spec(args.device, args.provider)
    if kind in ("cuda", "tensorrt"):
        # `clean` prefers Block-64 FP16 (640 ms/call, 100-200x RT on NVIDIA GPUs);
        # `bench` defaults to 10 ms FP16 streaming unless `--variant block64_fp16` is passed.
        return "fp16" if for_bench else "block64_fp16"
    return "int8"


def _check_audio_path(name: str, path: str, *, allow_fifo: bool = False) -> None:
    if not path:
        raise ValueError(f"{name} path cannot be empty")
    try:
        mode = Path(path).stat().st_mode
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(f"{name} file not found: {path}") from exc
    except OSError as exc:
        raise ValueError(f"cannot access {name} file {path}: {exc.strerror}") from exc
    if not stat.S_ISREG(mode) and not (allow_fifo and stat.S_ISFIFO(mode)):
        raise ValueError(f"{name} is not a regular file: {path}")


def _is_folder(path: str) -> bool:
    """Whether path names a folder. Unlike Path("").is_dir(), False for "" and for paths that can't be read."""
    return os.path.isdir(path)


def _load_model(args):
    task = args.cmd
    if task == "bench":
        task = args.task or DEFAULT_MODELS.get(args.model, {}).get("task", "clean")

    # Validate only the audio the selected task will read, before downloading a model.
    mode = None
    if task == "lock":
        mode = args.mode or ("neutral" if args.cmd == "bench" and args.reference is None else "keep")
        if mode != "neutral":
            if args.reference is None:
                raise ValueError("keep and mute require --reference")
            _check_audio_path("reference", args.reference)
    if args.input is not None and not (args.cmd in ("clean", "lock") and _is_folder(args.input)):
        _check_audio_path("input", args.input, allow_fifo=args.cmd == "bench")

    api = {"clean": VoiceIsolator, "separate": MusicSeparator, "lock": VoiceLock}[task]
    kwargs = {
        "threads": args.threads,
        "provider": args.provider,
        "device": args.device,
        "cuda_graph": not args.no_cuda_graph,
        "trt_cache_dir": args.trt_cache or None,
    }
    if task == "clean":
        kwargs.update(
            suppression_level=args.level,
            attenuation_limit_db=args.attenuation_limit_db,
            input_gain_guard=args.input_gain_guard,
        )
    if args.onnx:
        if task == "lock":
            kwargs["encoder_path"] = args.encoder
        model = api.from_onnx(args.onnx, **kwargs)
    else:
        model = api.from_pretrained(
            args.model,
            variant=_resolve_cli_variant(args, args.cmd == "bench"),
            revision=args.revision,
            **kwargs,
        )
    if mode is not None:
        model.set_mode(mode)
        if mode != "neutral":
            model.enroll(args.reference)
    return model


def cmd_models(args):
    for name, preset in DEFAULT_MODELS.items():
        rate = 16000 if name.endswith("_16k") else 48000
        channels = "stereo" if preset["task"] == "separate" else "mono"
        print(f"{name:16} {preset['task']:10} {rate} Hz {channels}")
    return 0


def cmd_separate(args):
    model = _load_model(args)
    folder = Path(args.output_dir)
    stats = model.process_file(
        args.input,
        folder / "vocals.wav",
        folder / "accompaniment.wav",
        mix=args.mix,
        vocal_gain=args.vocal_gain,
        music_gain=args.music_gain,
    )
    print(f"Saved stereo stems to {folder} ({stats['output_frames']} frames at {stats['output_rate']} Hz)")
    return 0


# Extensions that name a soundfile format by another name.
_FORMAT_ALIASES = {"AIF": "AIFF", "OGA": "OGG", "OPUS": "OGG"}


def _audio_files(folder: Path) -> list[Path]:
    """Files directly in folder that soundfile can read, judged by their extension.

    Hidden files are left out, such as the ._name.wav files macOS leaves on other drives."""
    import soundfile as sf

    formats = set(sf.available_formats())
    try:
        entries = list(folder.iterdir())
    except OSError as exc:
        raise ValueError(f"cannot read the input folder {folder}: {exc.strerror}") from exc
    return sorted(
        p
        for p in entries
        if not p.name.startswith(".")
        and p.is_file()
        and _FORMAT_ALIASES.get(p.suffix[1:].upper(), p.suffix[1:].upper()) in formats
    )


def _clean_folder(args: argparse.Namespace) -> int:
    in_dir, out_dir = Path(args.input), Path(args.output)
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"output must be a folder when the input is a folder: {out_dir}")
    if out_dir.resolve() == in_dir.resolve():
        raise ValueError("Use an output folder other than the input folder")
    files = _audio_files(in_dir)
    reference = getattr(args, "reference", None)
    if reference and os.path.isfile(reference):
        # Voice Lock's reference recording is not one of the files to clean.
        files = [p for p in files if not p.samefile(reference)]
    if not files:
        raise ValueError(f"no audio files in {in_dir}")
    iso = _load_model(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    failed, taken = [], {}
    for src in files:
        dst = out_dir / (src.stem + ".wav")
        key = dst.name.casefold()  # A.wav and a.wav are one file on macOS and Windows
        if key in taken:
            failed.append((src, f"{taken[key].name} is also saved as {dst}"))
            continue
        taken[key] = src
        try:
            _clean_file(iso, src, dst, args)
        # soundfile and ONNX Runtime raise RuntimeError; non-finite output raises FloatingPointError
        except (OSError, RuntimeError, ValueError, ArithmeticError) as exc:
            failed.append((src, str(exc) or type(exc).__name__))
    for src, reason in failed:
        print(f"[HarmoChrono] could not clean {src}: {reason}", file=sys.stderr)
    print(f"[HarmoChrono] cleaned {len(files) - len(failed)} of {len(files)} files into {out_dir}")
    return 1 if failed else 0


def cmd_clean(args: argparse.Namespace) -> int:
    if _is_folder(args.input):
        return _clean_folder(args)
    iso = _load_model(args)
    _clean_file(iso, Path(args.input), Path(args.output), args)
    return 0


def _clean_file(iso, in_p: Path, out_p: Path, args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    last_percent = -1

    def progress(done, total):
        nonlocal last_percent
        percent = 100 * done // max(1, total)
        if percent != last_percent:
            print(
                f"\r[{('#' * (percent // 5)).ljust(20)}] {percent:3d}%", end="", file=sys.stderr, flush=True
            )
            last_percent = percent

    show = args.progress if args.progress is not None else sys.stderr.isatty()
    try:
        stats = iso.process_file_streaming(
            in_p,
            out_p,
            output_sample_rate=48000 if args.force_48k else None,
            progress=progress if show else None,
        )
    finally:
        if show:
            print(file=sys.stderr)
    sr = stats["output_rate"]
    dt = time.perf_counter() - t0
    dur = stats["output_frames"] / float(sr)
    mode = f"Block-{iso.block_frames}" if iso.is_block_mode else "10ms"
    cg = "+CUDAGraph" if iso.cuda_graph_enabled else ""
    iob = "+IOBind" if iso.use_cuda_iobinding else ""
    print(
        f"[HarmoChrono] {in_p.name} -> {out_p} ({dur:.2f}s @ {sr} Hz) "
        f"in {dt:.2f}s (RTF={dt / max(1e-6, dur):.3f}x, {mode}, {iso.active_provider}{iob}{cg}, "
        f"delay={iso.algorithmic_delay_ms:.2f} ms)"
    )


def cmd_bench(args: argparse.Namespace) -> int:
    iso = _load_model(args)
    size = iso.block_frames * iso.hop_samples
    step = iso.step_block if iso.is_block_mode else iso.step_10ms
    shape = (size, 2) if iso.channels == 2 else (size,)
    if args.input:
        import soundfile as sf

        # Read at most a minute, outside the timed loop. Replay only complete hops.
        with sf.SoundFile(args.input) as source:
            if source.samplerate != iso.sample_rate or source.channels != iso.channels:
                raise ValueError(f"Benchmark expects {iso.sample_rate} Hz, {iso.channels} channel(s)")
            data = source.read(60 * iso.sample_rate, dtype="float32")
        if len(data) < size:
            raise ValueError(f"Benchmark needs at least {size} samples per channel")
        chunks = data[: len(data) // size * size].reshape(-1, *shape)
    else:
        chunks = (np.random.default_rng(7).standard_normal((1, *shape)) * 0.05).astype(np.float32)

    for i in range(args.warmup):
        step(chunks[i % len(chunks)])
    iso.reset()
    ts = np.empty(args.frames)
    for i in range(args.frames):
        chunk = chunks[i % len(chunks)]
        t0 = time.perf_counter()
        step(chunk)
        ts[i] = (time.perf_counter() - t0) * 1000

    ram = iso.state_ram_mb()
    mode = f"Block-{iso.block_frames}" if iso.is_block_mode else "10ms"
    cg = "+CUDAGraph" if iso.cuda_graph_enabled else ""
    iob = "+IOBind" if iso.use_cuda_iobinding else ""
    budget = iso.block_frames * 10
    p50, p95, p99 = np.quantile(ts, [0.50, 0.95, 0.99])
    print(
        f"[HarmoChrono Bench] onnx={iso.onnx_path.name} mode={mode} "
        f"provider={iso.active_provider}{iob}{cg} threads={args.threads}"
    )
    print(
        f"  Latency / {budget}ms : mean={ts.mean():.2f} ms | p50={p50:.2f} ms | "
        f"p95={p95:.2f} ms | p99={p99:.2f} ms | RTF={ts.mean() / budget:.4f} | "
        f"over budget={np.count_nonzero(ts > budget)}/{len(ts)}"
    )
    if iso.task == "lock":
        print(f"  Voice Lock mode    : {iso.mode}")
    print(f"  Framing + buffering: {iso.streaming_delay_ms:.2f} ms")
    print(
        f"  Algorithmic delay  : {iso.algorithmic_delay_ms:.2f} ms ({iso.algorithmic_delay_samples} samples @ {iso.sample_rate} Hz)"
    )
    print(
        f"  Streaming state RAM: {ram['total_fp32_mb']:.2f} MB (FP32) / {ram['total_fp16_mb']:.2f} MB (FP16)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="harmochrono", description="Streaming speech and music processing")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", help="Preset from harmochrono models or a Hugging Face repository ID")
        p.add_argument("--revision", help="Hugging Face revision or commit hash")
        p.add_argument(
            "--variant",
            default="auto",
            choices=["auto", *_VARIANT_FILENAMES, "webgpu_block64_fp16"],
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

    def add_speech(p):
        p.add_argument("--attenuation-limit-db", type=float, help="Soft wet/dry attenuation limit in dB")
        p.add_argument("--input-gain-guard", action="store_true", help="Apply causal pre-gain to quiet input")
        p.add_argument("--level", type=float, default=100.0, help="Suppression wet/dry level 0..100")

    def add_speaker(p):
        p.add_argument("--reference", help="Short, clean recording of one speaker")
        p.add_argument("--encoder", help="Local CAM++ encoder for use with --onnx")
        p.add_argument("--mode", choices=VoiceLock.modes)

    sub.add_parser("models", help="List supported presets").set_defaults(func=cmd_models)
    sep = sub.add_parser("separate", help="Split music into stereo vocals and accompaniment")
    sep.add_argument("input")
    sep.add_argument("--output-dir", required=True)
    sep.add_argument("--mix", help="Optional WAV destination for the custom mix")
    sep.add_argument("--vocal-gain", type=float, default=1.0)
    sep.add_argument("--music-gain", type=float, default=1.0)
    add_common(sep)
    sep.set_defaults(func=cmd_separate)

    lock = sub.add_parser("lock", help="Keep or mute a reference speaker, or clean all speech")
    lock.add_argument("input", help="Audio file, or a folder of them")
    lock.add_argument("output", help="Output WAV, or a folder for a folder input")
    add_common(lock)
    add_speaker(lock)
    lock.set_defaults(func=cmd_clean, force_48k=False, progress=None)

    p_cln = sub.add_parser("clean", help="Isolate speech from an audio file or a folder of them")
    p_cln.add_argument("input", help="Path to noisy input WAV/FLAC, or a folder of them")
    p_cln.add_argument("output", help="Path to cleaned output WAV, or a folder for a folder input")
    p_cln.add_argument("--force-48k", action="store_true", help="Always save output at 48 kHz")
    p_cln.add_argument(
        "--progress", action=argparse.BooleanOptionalAction, default=None, help="Show progress on stderr"
    )
    add_common(p_cln)
    add_speech(p_cln)
    p_cln.set_defaults(func=cmd_clean)

    p_b = sub.add_parser("bench", help="Benchmark streaming hops or blocks and state RAM")
    p_b.add_argument("--input", help="Replay native-rate audio instead of synthetic input (up to 60s)")
    p_b.add_argument("--warmup", type=int, default=25)
    p_b.add_argument("--frames", type=int, default=100, help="Number of timed calls (hops or blocks)")
    p_b.add_argument("--task", choices=["clean", "lock", "separate"], help="Task for local graphs")
    add_common(p_b)
    add_speech(p_b)
    add_speaker(p_b)
    p_b.set_defaults(func=cmd_bench)

    args = ap.parse_args(argv)
    if args.cmd == "bench" and (args.frames < 1 or args.warmup < 0):
        ap.error("Use positive --frames and nonnegative --warmup")
    if args.cmd == "separate" and not args.mix and (args.vocal_gain, args.music_gain) != (1, 1):
        ap.error("Use --mix PATH to render custom gains")
    try:
        return int(args.func(args))
    except ValueError as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
