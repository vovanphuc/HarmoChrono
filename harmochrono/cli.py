"""Command-line tools for HarmoChrono speech and stereo models."""

from __future__ import annotations

import argparse
import itertools
import os
import stat
import sys
import time
from pathlib import Path

import numpy as np

from .lite import LiteIsolator
from .runtime import (
    _VARIANT_FILENAMES,
    DEFAULT_MODELS,
    VoiceIsolator,
    _parse_device_spec,
)
from .separation import MusicSeparator
from .version import __version__
from .voice_lock import VoiceLock

# What libsndfile opens. Anything else in a folder of recordings is left alone.
AUDIO_SUFFIXES = {".aif", ".aiff", ".au", ".caf", ".flac", ".mp3", ".oga", ".ogg", ".opus", ".w64", ".wav"}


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


def _load_model(args):
    task = args.cmd
    if task == "bench":
        task = args.task or DEFAULT_MODELS.get(args.model, {}).get("task", "clean")

    # Validate only the audio the selected task will read, before downloading a model.
    mode = None
    lite = task == "clean" and (args.model or "").startswith("lite")
    if task == "clean" and args.reference is not None:
        if not lite:
            raise ValueError("--reference needs --model lite_16k here. Voice Lock is the lock command")
        _check_audio_path("reference", args.reference)
    if task == "lock":
        mode = args.mode or ("neutral" if args.cmd == "bench" and args.reference is None else "keep")
        if mode != "neutral":
            if args.reference is None:
                raise ValueError("keep and mute require --reference")
            _check_audio_path("reference", args.reference)
    if args.input is not None:
        _check_audio_path("input", args.input, allow_fifo=args.cmd == "bench")

    api = {"clean": VoiceIsolator, "separate": MusicSeparator, "lock": VoiceLock}[task]
    api = LiteIsolator if lite else api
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
        if task == "lock" or lite:
            kwargs["encoder_path"] = args.encoder
        model = api.from_onnx(args.onnx, **kwargs)
    else:
        model = api.from_pretrained(
            args.repo or args.model,
            preset=args.model if args.repo else None,
            variant=_resolve_cli_variant(args, args.cmd == "bench"),
            revision=args.revision,
            **kwargs,
        )
    if mode is not None:
        model.set_mode(mode)
        if mode != "neutral":
            model.enroll(args.reference)
    elif lite and args.reference is not None:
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


def _plan_folder(folder: Path, target: Path) -> list[tuple[Path, Path]]:
    """Pairs of (recording, WAV to write) for the audio files directly in folder.

    WAV files keep their name. A second recording with that name, a.flac next to a.wav, becomes a.flac.wav."""
    if target.exists() and not target.is_dir():
        raise ValueError(f"the input is a folder, so the output must be a folder too: {target}")
    if target.resolve() == folder.resolve():
        raise ValueError("choose another output folder, or the recordings would be overwritten")
    try:
        found = sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES and p.is_file())
    except OSError as exc:
        raise ValueError(f"cannot read folder {folder}: {exc.strerror}") from exc
    found = [p for p in found if not p.name.startswith(".")]  # ._a.wav is macOS metadata, not a recording
    if not found:
        raise ValueError(f"no audio files in {folder}")
    jobs, taken = [], set()  # names in lower case: A.wav and a.wav are one file on Windows and macOS
    for p in sorted(found, key=lambda p: p.suffix.lower() != ".wav"):
        options = itertools.chain((p.stem, p.name), (f"{p.name}-{i}" for i in itertools.count(2)))
        name = next(n for n in options if n.lower() not in taken)
        taken.add(name.lower())
        jobs.append((p, target / f"{name}.wav"))
    return sorted(jobs)


def cmd_clean(args: argparse.Namespace) -> int:
    source, target = Path(args.input), Path(args.output)
    if not os.path.isdir(args.input):
        _clean_file(_load_model(args), source, target, args)
        return 0

    jobs = _plan_folder(source, target)
    model = _load_model(argparse.Namespace(**{**vars(args), "input": None}))  # the input is checked already
    failed = 0
    for i, (src, dst) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {src.name}", file=sys.stderr)
        try:
            _clean_file(model, src, dst, args)
        except (ArithmeticError, OSError, RuntimeError, ValueError) as exc:  # one damaged file
            failed += 1
            print(f"[HarmoChrono] {src.name} was skipped: {exc or type(exc).__name__}", file=sys.stderr)
    print(f"[HarmoChrono] {len(jobs) - failed} of {len(jobs)} recordings saved in {target}")
    return 1 if failed else 0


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
    stats = iso.process_file_streaming(
        in_p,
        out_p,
        output_sample_rate=48000 if args.force_48k else None,
        progress=progress if show else None,
    )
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
        p.add_argument("--repo", help="Hugging Face repository to load --model from, such as VoVanPhuc/HarmoChrono-v2")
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

    def add_speaker(p, modes=True):
        p.add_argument("--reference", help="Clean recording of one speaker, about 10 seconds")
        p.add_argument("--encoder", help="Local CAM++ encoder for use with --onnx")
        if modes:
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
    lock.add_argument("input", help="Recording, or a folder of recordings")
    lock.add_argument("output", help="WAV file, or a folder if the input is one")
    add_common(lock)
    add_speaker(lock)
    lock.set_defaults(func=cmd_clean, force_48k=False, progress=None)

    p_cln = sub.add_parser("clean", help="Isolate speech from a recording or a folder of recordings")
    p_cln.add_argument("input", help="Noisy recording, or a folder of them (WAV, FLAC, MP3, OGG, AIFF)")
    p_cln.add_argument("output", help="Cleaned WAV file, or a folder if the input is one")
    p_cln.add_argument("--force-48k", action="store_true", help="Always save output at 48 kHz")
    p_cln.add_argument(
        "--progress", action=argparse.BooleanOptionalAction, default=None, help="Show progress on stderr"
    )
    add_common(p_cln)
    add_speech(p_cln)
    add_speaker(p_cln, modes=False)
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
