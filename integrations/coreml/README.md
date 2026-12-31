# Core ML (iOS, iPadOS, macOS)

Run HarmoChrono locally on Apple hardware with FP32 ML Programs. Each package consumes spectral tensors and keeps recurrent state in explicit inputs and outputs. A host supplies the STFT, updates the state and synthesizes audio. For a Python reference, run the examples from the repository root on macOS.

## Packages

Choose a preset folder on [Hugging Face](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main). Download the entire `coreml/model_fp32.mlpackage` directory and the matching `model.onnx` for the SDK. For an 80 ms block use `coreml/model_b8_fp32.mlpackage` with `model_wgpu_b8_fp32.onnx`.

| Preset | Audio | 10 ms | 80 ms | Signal offset in samples |
|---|---|---|---|---:|
| [base](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/base/coreml) | Mono 48 kHz | Yes | — | 2,528 |
| [pro](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/pro/coreml) | Mono 48 kHz | Yes | Yes | 2,528 |
| [base_16k](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/base_16k/coreml) | Mono 16 kHz | Yes | Yes | 800 |
| [pro_16k](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/pro_16k/coreml) | Mono 16 kHz | Yes | — | 800 |
| [se_base_48k](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/se_base_48k/coreml) | Mono 48 kHz | Yes | Yes | 2,528 |
| [se_pro_48k](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/se_pro_48k/coreml) | Mono 48 kHz | Yes | — | 2,528 |
| [sep_base_48k](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/sep_base_48k/coreml) | Stereo 48 kHz | Yes | Yes | 2,528 |
| [sep_pro_48k](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/sep_pro_48k/coreml) | Stereo 48 kHz | Yes | — | 3,488 |
| [tse_16k](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/main/tse_16k/coreml) | Mono 16 kHz | Yes | Yes | 800 |

For speech enhancement and Voice Lock, the following example assumes a local copy of the selected weights under `weights/`. The SDK reads model metadata from the ONNX graph before switching inference to Core ML.

```python
from pathlib import Path
from harmochrono import VoiceIsolator, VoiceLock
from integrations.coreml.sdk_session import use_coreml

root = Path("weights")
se = root / "se_base_48k"
cleaner = use_coreml(VoiceIsolator.from_onnx(se / "model.onnx"), se / "coreml/model_fp32.mlpackage")
cleaner.process_file_streaming("noisy.wav", "clean.wav")

tse = root / "tse_16k"
lock = VoiceLock.from_onnx(tse / "model.onnx", encoder_path=root / "speakers/campp_192.onnx")
use_coreml(lock, tse / "coreml/model_fp32.mlpackage")
lock.enroll("reference.wav")
lock.process_file_streaming("mix.wav", "speaker.wav", mode="keep")
```

Voice Lock accepts a normalized 192-dimensional CAM++ embedding for keep or mute. The SDK uses the separate ONNX encoder for audio enrollment. Use `lock.set_embedding(vector)` for an existing embedding. Neutral mode needs neither enrollment nor the encoder.

## Convert and verify

Install the dependencies from the repository root. The commands below use the 10 ms `sep_base_48k/model.onnx` graph as `model.onnx`. The converter traces the graph through `onnx2torch` and `coremltools`. For Voice Lock it flattens the trailing dimensions of two conditioning heads before field selection and restores their shapes afterwards. The original ONNX file remains unchanged.

```bash
python -m pip install ".[torch]" "coremltools==9.0" "torch==2.7.0" "onnx2torch==1.5.15" pytest
python integrations/coreml/convert.py --onnx model.onnx --out out/ --name sep_base_48k --precision fp32
python integrations/coreml/drift.py --onnx model.onnx --mlpackage out/sep_base_48k_fp32.mlpackage --edge-cases
python integrations/coreml/bench.py --onnx model.onnx --mlpackage out/sep_base_48k_fp32.mlpackage --units cpu
python -m pytest integrations/coreml/test_convert.py
```

`convert.py` writes `<name>_<precision>.mlpackage` (iOS 18 / macOS 15 target), then checks it against ONNX Runtime CPU on nine feeds, one of them a 0.8 full-scale 750 Hz tone (bin 32 at 48 kHz, bin 30 at 16 kHz). Every output, spectral and state, must be finite and above the SNR limit (80 dB for FP32, 20 dB for FP16); silent reference outputs must stay silent. A correction is measured against itself or the audio it corrects, whichever is louder. Any violation exits with status 1. It also works around two converter gaps: an omitted `Clip` bound, and the `greater`/`less`/`resolve_conj` names that coremltools 9.0 does not register.

The stereo-only `drift.py` comparison runs the SDK on both runtimes. Add `--edge-cases` to measure the peak and RMS errors for silence and an opposite-phase stereo tone. These absolute errors remain meaningful when the expected vocals are almost silent.

## Precision on sep_base_48k (M1)

| Package | Per-call parity (9 feeds) | 20 s in the SDK, worst segment | 20 s whole |
|---|---:|---:|---:|
| 10 ms graph FP32, CPU | 122.6 dB | 90.3 dB (tone) | 102.6 dB |
| 80 ms graph FP32, CPU + GPU | 115.0 dB | 89.3 dB (tone) | 94.5 dB |
| 10 ms graph FP16, CPU | 48.9 dB | 12.0 dB (tone) | 13.8 dB |
| 80 ms graph FP16, CPU + GPU | 47.1 dB | 23.1 dB (tone) | 45.3 dB |

The 20 s columns come from `drift.py`: the SDK runs once on ONNX Runtime and once on Core ML, each carrying its own state, over noise with a moving "voice", the loud tone at 10–12 s, then noise again. SNR is of the vocals against ONNX Runtime.

FP16 is experimental. Squaring raw FFT coefficients overflows FP16 (409.6² = 167,772 > 65,504), so FP16 packages keep the spectral front end in FP32: every op from `*_in_ri` / `*_apply_ri` to the first linear layer, plus any square with the sum and square root that follow it. With that, outputs stay finite and match per call, but error still accumulates through the recurrent state over long streams. Core ML state buffers (`MLState`) are FP16 only, so keep state as FP32 inputs and outputs.

## State and delay for native hosts

`sdk_session.py` lets the SDK run its normal streaming loop on a Core ML package, which is the reference for what a host has to do:

```python
from harmochrono.separation import MusicSeparator
from integrations.coreml.sdk_session import use_coreml

sep = use_coreml(MusicSeparator("model.onnx"), "out/sep_base_48k_fp32.mlpackage", units="cpu")
vocals, accompaniment = sep.process_array(wav, 48000)
```

For `sep_base_48k`, the SDK handles the following steps.

- The **80 ms graph** (`model_wgpu_b8_*.onnx`) returns every next state as `out_*`: feed each one back as the input of the same name.
- The **10 ms graph** (`model.onnx`) returns only the new parts. The host shifts each `conv_i` history left by one frame and appends `u_cur_i`, carries `ssm_out_i` into `ssm_i`, writes `k_cur_j` / `v_cur_j` into the current slot of the `k_cache_j` / `v_cache_j` ring buffers, sets that slot in `kv_valid_j` to 1 and advances the slot. See the [SDK state update](https://github.com/vovanphuc/HarmoChrono/blob/7d26516df6f0cbf1bc63e5c820a5aa2f6029c7b7/harmochrono/runtime.py#L533-L554).
- **Signal offset** is 2,528 samples (52.67 ms) for both graphs: trim this much to align output with input. The 80 ms graph's **streaming delay** is 122.67 ms because it also waits 70 ms to collect a block; do not trim those 70 ms.

Voice Lock returns full next-state tensors at both block sizes. The speech graphs can use `out_ssm_i` in place of `ssm_out_i`. For each graph use the [SDK mapping](../../harmochrono/runtime.py) and its signal offset from the table above.

## Speed on Apple M1

MacBook Pro M1 (2020), macOS 27.2, coremltools 9.0, ONNX Runtime 1.22.1, [snapshot 7e4eb9a](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/7e4eb9ac9a3d1306b8dbe00a8eda789929dd2e9b). `bench.py` times the model call only (no STFT or I/O, unlike `harmochrono bench`), Python `predict`, 100 warm-up calls.

| Graph | Runtime | Units | p50 ms | p95 ms | p99 ms | RTF | Calls over budget |
|---|---|---|---:|---:|---:|---:|---:|
| 10 ms | ONNX Runtime INT8, 4 threads | CPU | 7.64 | 9.95 | 15.92 | 0.81 | 282 / 6,000 |
| 10 ms | ONNX Runtime FP32, 4 threads | CPU | 8.58 | 11.19 | 17.34 | 0.91 | 778 / 6,000 |
| 10 ms | Core ML FP32 | CPU | 6.22 | 7.25 | 8.89 | 0.64 | 29 / 6,000 |
| 10 ms | Core ML FP32 | CPU + GPU | 10.62 | 12.32 | 12.94 | 1.06 | (300 calls) |
| 80 ms | ONNX Runtime FP32, 4 threads | CPU | 64.8 | 146.2 | 224.0 | 0.81 | (300 calls) |
| 80 ms | Core ML FP32 | CPU + GPU | 23.8 | 25.0 | 25.4 | 0.30 | (300 calls) |
| 80 ms | Core ML FP32 | CPU | 32.5 | 33.1 | 35.7 | 0.41 | (300 calls) |

On the same Mac, `harmochrono bench --model sep_base_48k --variant int8 --device cpu --threads 4` (full step incl. STFT) gave p50 7.68 ms, p99 17.76 ms, RTF 0.85, 743 / 6,000 over budget. Timing runs on a loaded machine kept the same order with longer tails.

Apple M4 Max on battery, macOS 27.2.1, Python 3.12.13, the same versions and snapshot, model calls only, 100 warm-ups, four ONNX Runtime threads (measured by @vovanphuc):

| Graph | Runtime | Units | p50 ms | p95 ms | p99 ms | RTF | Calls over budget |
|---|---|---|---:|---:|---:|---:|---:|
| 10 ms | ONNX Runtime INT8 | CPU | 5.47 | 5.93 | 6.76 | 0.549 | 18 / 6,000 |
| 10 ms | ONNX Runtime FP32 | CPU | 5.97 | 6.34 | 7.20 | 0.599 | 20 / 6,000 |
| 10 ms | Core ML FP32 | CPU | 4.14 | 4.46 | 4.74 | 0.419 | 0 / 6,000 |
| 80 ms | Core ML FP32 | CPU + GPU | 7.94 | 8.78 | 8.96 | 0.100 | 0 / 300 |

On the M4 Max, the full SDK step (STFT and state updates included) on the 10 ms FP32 CPU package had a p99 of 5.56 ms with 0 / 2,000 overruns, and the 20 s vocals SNR against ONNX Runtime was 102.7 dB (10 ms, CPU) and 102.8 dB (80 ms, CPU + GPU).

- Live use in an app: the 10 ms graph in FP32 on the CPU gives the lowest buffering delay in this comparison.
- On the M1, CPU-only execution was faster for the 10 ms graph. The 80 ms graph benefited from allowing GPU execution.
- The measurements cover Mac hardware. See [issue #3](https://github.com/vovanphuc/HarmoChrono/issues/3) for the FP16 drift investigation.

The converted packages use the [license of the weights](../../WEIGHTS_LICENSE.md) they were made from.
