"""Real-time 48 kHz microphone-to-speaker Voice Isolation demo (CPU only)."""

from __future__ import annotations

import argparse

import numpy as np
import sounddevice as sd

from harmochrono import HOP_SAMPLES, SAMPLE_RATE, VoiceIsolator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="", help="Optional local .onnx path")
    ap.add_argument("--model", default="pro", choices=["pro", "base"])
    ap.add_argument("--variant", default="int8")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--level", type=float, default=100.0)
    args = ap.parse_args()

    iso = (
        VoiceIsolator.from_onnx(args.onnx, threads=args.threads, suppression_level=args.level)
        if args.onnx
        else VoiceIsolator.from_pretrained(args.model, variant=args.variant, threads=args.threads, suppression_level=args.level)
    )
    print(f"[HarmoChrono Live Mic] 48 kHz / 10 ms hop | delay={iso.algorithmic_delay_ms:.2f} ms. Press Ctrl+C to stop.")

    def callback(indata: np.ndarray, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(status)
        y = iso.step_10ms(indata[:, 0])
        outdata[:, 0] = y

    with sd.Stream(samplerate=SAMPLE_RATE, blocksize=HOP_SAMPLES, channels=1, dtype="float32", callback=callback):
        try:
            while True:
                sd.sleep(500)
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
