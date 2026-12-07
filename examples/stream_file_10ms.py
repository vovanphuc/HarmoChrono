"""Minimal 10 ms frame-by-frame streaming example with live latency readout."""

from __future__ import annotations

import argparse
import time

import numpy as np
import soundfile as sf

from harmochrono import HOP_SAMPLES, SAMPLE_RATE, VoiceIsolator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_wav")
    ap.add_argument("output_wav")
    ap.add_argument("--onnx", default="", help="Optional local .onnx path")
    ap.add_argument("--model", default="pro", choices=["pro", "base"])
    ap.add_argument("--variant", default="int8")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    iso = (
        VoiceIsolator.from_onnx(args.onnx, threads=args.threads)
        if args.onnx
        else VoiceIsolator.from_pretrained(args.model, variant=args.variant, threads=args.threads)
    )
    wav, sr = sf.read(args.input_wav, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    assert sr == SAMPLE_RATE, f"Expected 48 kHz mono input for raw step_10ms demo (got {sr} Hz)"

    pad_rem = (HOP_SAMPLES - (wav.size % HOP_SAMPLES)) % HOP_SAMPLES
    xp = np.pad(wav, (0, pad_rem + (4 + iso.lookahead_frames) * HOP_SAMPLES))
    out_chunks = []
    step_ms = []
    for off in range(0, xp.size, HOP_SAMPLES):
        t0 = time.perf_counter()
        out_chunks.append(iso.step_10ms(xp[off : off + HOP_SAMPLES]))
        step_ms.append((time.perf_counter() - t0) * 1000.0)

    y_all = np.concatenate(out_chunks)
    d = iso.algorithmic_delay_samples
    y = y_all[d : d + wav.size]
    sf.write(args.output_wav, y, SAMPLE_RATE, subtype="PCM_16")
    print(
        f"Done! {len(step_ms)} frames | mean={np.mean(step_ms):.2f} ms | "
        f"p95={np.quantile(step_ms, 0.95):.2f} ms | RTF={np.mean(step_ms)/10.0:.3f}"
    )


if __name__ == "__main__":
    main()
