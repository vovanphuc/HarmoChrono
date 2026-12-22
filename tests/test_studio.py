"""Offline model routing plus optional released ONNX regression tests."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from harmochrono import (
    DEFAULT_MODELS,
    MusicSeparator,
    VoiceIsolator,
    VoiceLock,
    cli,
    runtime,
)
from harmochrono.voice_lock import _fbank80


def signal(n, channels=1):
    shape = n if channels == 1 else (n, channels)
    return np.random.default_rng(5).normal(0, 0.05, shape).astype("f")


@pytest.mark.parametrize("preset", DEFAULT_MODELS)
def test_registry_routes(preset, monkeypatch):
    config = Path(__file__).parents[1] / "hf_cards/HarmoChrono/config.json"
    entries = json.loads(config.read_text())["models"]
    assert set(entries) == set(DEFAULT_MODELS)
    api = {"clean": VoiceIsolator, "separate": MusicSeparator, "lock": VoiceLock}[
        DEFAULT_MODELS[preset]["task"]
    ]
    calls = []

    def download(**options):
        assert options["repo_id"] == "VoVanPhuc/HarmoChrono"
        assert options["revision"] == "testing"
        calls.append(options["filename"])
        return str(config)

    monkeypatch.setattr(runtime, "hf_hub_download", download)
    monkeypatch.setattr(api, "__init__", lambda self, **kw: None)
    for variant, name in entries[preset]["onnx_files"].items():
        api.from_pretrained(preset, variant=variant, revision="testing")
        assert calls[-2:] == ["config.json", name]
    if api is not VoiceIsolator:
        with pytest.raises(ValueError, match=api.__name__):
            VoiceIsolator.from_pretrained(preset)


def test_fbank_training_parity():
    audio = pytest.importorskip("torchaudio")
    torch = pytest.importorskip("torch")
    x = signal(16001)
    ref = audio.compliance.kaldi.fbank(
        torch.from_numpy(x)[None], num_mel_bins=80, sample_frequency=16000, dither=0.0
    )
    ref -= ref.mean(dim=0, keepdim=True)
    assert np.sqrt(np.mean((_fbank80(x) - ref.numpy()) ** 2)) < 5e-5


def test_cli_models(capsys):
    assert cli.main(["models"]) == 0
    assert {line.split()[0] for line in capsys.readouterr().out.splitlines()} == set(DEFAULT_MODELS)
    with pytest.raises(SystemExit):
        cli.main(["lock", "a.wav", "b.wav", "--mode", "mute"])
    assert "keep and mute require --reference" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["clean", "missing.wav", "out.wav"],
        ["separate", "missing.wav", "--output-dir", "stems"],
        ["lock", "missing.wav", "out.wav", "--mode", "neutral"],
        ["bench", "--input", "missing.wav"],
    ],
)
def test_cli_missing_input(argv, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runtime, "hf_hub_download", lambda **kw: pytest.fail("downloaded a model"))
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert "input file not found: missing.wav" in capsys.readouterr().err


def test_cli_missing_reference(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sf.write("call.wav", signal(1600), 16000)
    monkeypatch.setattr(runtime, "hf_hub_download", lambda **kw: pytest.fail("downloaded a model"))
    with pytest.raises(SystemExit):
        cli.main(["lock", "call.wav", "out.wav", "--reference", "voice.wav"])
    assert "reference file not found: voice.wav" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, message",
    [
        (["clean", "", "out.wav"], "input path cannot be empty"),
        (["bench", "--input", ""], "input path cannot be empty"),
        (["bench", "--input", "."], "not a regular file"),
        (["bench", "--model", "tse_16k", "--mode", "mute"], "require --reference"),
        (["bench", "--model", "tse_16k", "--reference", ""], "reference path cannot be empty"),
        (["bench", "--task", "lock", "--reference", "missing.wav"], "reference file not found"),
    ],
)
def test_cli_rejects_invalid_audio_before_download(argv, message, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runtime, "hf_hub_download", lambda **kw: pytest.fail("downloaded a model"))
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_audio_stat_error(monkeypatch, capsys):
    original_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path.name == "blocked.wav":
            raise PermissionError(13, "Permission denied", str(path))
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(runtime, "hf_hub_download", lambda **kw: pytest.fail("downloaded a model"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["clean", "blocked.wav", "out.wav"])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "blocked.wav" in error and "Permission denied" in error


class _CopyCleaner:
    """Stands in for VoiceIsolator: copies the audio through soundfile, as the real one reads it."""

    block_frames, is_block_mode = 1, False
    cuda_graph_enabled = use_cuda_iobinding = False
    active_provider, algorithmic_delay_ms = "CPUExecutionProvider", 0.0

    def process_file_streaming(self, in_path, out_path, output_sample_rate=None, progress=None):
        if Path(in_path).stem == "silent_nan":
            raise FloatingPointError("Non-finite enhanced audio")
        x, sr = sf.read(in_path, dtype="float32")
        sf.write(out_path, x, sr)
        return {"output_rate": sr, "output_frames": len(x)}


def test_cli_clean_folder(tmp_path, monkeypatch, capsys):
    src, out = tmp_path / "recordings", tmp_path / "clean"
    src.mkdir()
    sf.write(src / "a.wav", signal(1600), 16000)
    sf.write(src / "b.FLAC", signal(800), 16000)
    sf.write(src / "b.wav", signal(400), 16000)
    (src / "broken.wav").write_bytes(b"not audio")
    (src / "notes.txt").write_text("not audio either")
    (src / "nested").mkdir()
    sf.write(src / "nested" / "c.wav", signal(160), 16000)
    loads = []
    monkeypatch.setattr(cli, "_load_model", lambda args: loads.append(args.input) or _CopyCleaner())

    assert cli.main(["clean", str(src), str(out), "--no-progress"]) == 1
    assert loads == [str(src)]
    assert sorted(p.name for p in out.iterdir()) == ["a.wav", "b.wav"]
    assert sf.info(out / "a.wav").frames == 1600
    assert sf.info(out / "b.wav").frames == 800
    captured = capsys.readouterr()
    assert "cleaned 2 of 4 files" in captured.out
    assert f"could not clean {src / 'broken.wav'}" in captured.err
    assert f"could not clean {src / 'b.wav'}: b.FLAC is also saved as {out / 'b.wav'}" in captured.err

    # One name in two cases is one file on macOS and Windows; a failure partway goes on to the next
    # file; hidden files are skipped and .aif and .opus count as audio.
    for name in ("b.wav", "broken.wav", "b.FLAC"):
        (src / name).unlink()
    sf.write(src / "A.flac", signal(320), 16000)
    sf.write(src / "silent_nan.wav", signal(16), 16000)
    sf.write(src / "c.aif", signal(48), 16000, format="AIFF")
    sf.write(src / "d.opus", signal(48000), 48000, format="OGG", subtype="OPUS")
    sf.write(src / "._a.wav", signal(16), 16000)
    assert cli.main(["clean", str(src), str(out / "2"), "--no-progress"]) == 1
    assert sorted(p.name for p in (out / "2").iterdir()) == ["A.wav", "c.wav", "d.wav"]
    captured = capsys.readouterr()
    assert "cleaned 3 of 5 files" in captured.out
    assert f"could not clean {src / 'a.wav'}: A.flac is also saved as" in captured.err
    assert "silent_nan.wav: Non-finite enhanced audio" in captured.err

    # Voice Lock leaves its reference out when it sits in the folder.
    for name in ("A.flac", "silent_nan.wav", "c.aif", "d.opus"):
        (src / name).unlink()
    sf.write(src / "voice.wav", signal(160), 16000)
    assert cli.main(["lock", str(src), str(out / "3"), "--reference", str(src / "voice.wav")]) == 0
    assert sorted(p.name for p in (out / "3").iterdir()) == ["a.wav"]
    assert "cleaned 1 of 1 files" in capsys.readouterr().out


@pytest.mark.parametrize(
    "files, output, message",
    [
        (["notes.txt"], "clean", "no audio files in"),
        (["a.wav"], "in", "Use an output folder other than the input folder"),
        (["a.wav"], "taken.wav", "output must be a folder when the input is a folder"),
    ],
)
def test_cli_clean_folder_rejects_before_download(files, output, message, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    Path("in").mkdir()
    for name in files:
        Path("in", name).write_bytes(b"")
    Path("taken.wav").write_bytes(b"")
    monkeypatch.setattr(runtime, "hf_hub_download", lambda **kw: pytest.fail("downloaded a model"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["clean", "in", output])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.fixture
def models(monkeypatch):
    folder = os.getenv("HARMOCHRONO_TEST_V12")
    if not folder:
        pytest.skip("Set HARMOCHRONO_TEST_V12 to a local snapshot containing the v1.2 models")
    root = Path(folder)
    monkeypatch.setattr(runtime, "hf_hub_download", lambda **kw: str(root / kw["filename"]))
    return root


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Uses a Linux stdin pipe")
@pytest.mark.parametrize("rate", [48000, 16000])
def test_cli_bench_stdin_pipe(models, tmp_path, rate):
    src = tmp_path / "audio.wav"
    sf.write(src, signal(1440), rate)
    model = models.resolve() / "se_base_48k/model_int8.onnx"
    result = subprocess.run(
        [
            sys.executable, "-m", "harmochrono.cli", "bench", "--input", "/dev/stdin",
            "--onnx", str(model), "--device", "cpu", "--threads", "1", "--warmup", "0", "--frames", "1",
        ],
        cwd=Path(__file__).resolve().parents[1],
        input=src.read_bytes(),
        capture_output=True,
        timeout=30,
    )
    if rate == 48000:
        assert result.returncode == 0, result.stderr.decode()
        assert b"over budget=" in result.stdout
    else:
        # Confirm that bench read the pipe instead of using synthetic input.
        assert result.returncode == 2
        assert b"Benchmark expects 48000 Hz" in result.stderr


@pytest.mark.parametrize(
    "options", [["--model", "tse_16k", "--mode", "neutral"], ["--model", "sep_base_48k"]]
)
def test_cli_bench_ignores_unused_reference(models, options, tmp_path):
    args = ["bench", *options, "--reference", str(tmp_path / "missing.wav")]
    assert cli.main(args + ["--device", "cpu", "--threads", "1", "--warmup", "0", "--frames", "1"]) == 0


@pytest.mark.parametrize(
    "name,variant,lookahead",
    [
        ("sep_base_48k", "int8", 2),
        ("sep_pro_48k", "int8", 4),
        ("sep_base_48k", "webgpu_b8_fp32", 2),
    ],
)
def test_stereo_timing(models, name, variant, lookahead):
    model = MusicSeparator.from_pretrained(name, variant=variant, threads=1)
    assert model.lookahead_frames == lookahead
    n = model.block_frames * model.hop_samples
    x = signal(n * 3, 2)
    step = model.step_block if model.is_block_mode else model.step_10ms
    chunks = [step(part) for part in np.split(x, 3)] + [model.flush()]
    v, a = [np.concatenate(track) for track in zip(*chunks)]
    d = 1568 + 480 * lookahead
    np.testing.assert_allclose(v + a, np.pad(x, ((d, 0), (0, 0))), atol=2e-7)
    assert model.frame_pos == 0
    pair = model.process_array(x)
    np.testing.assert_allclose(v[d:], pair[0], atol=1e-6)
    np.testing.assert_allclose(a[d:], pair[1], atol=1e-6)
    assert np.max(abs(pair[0])) > 1e-7
    with pytest.raises(ValueError, match="stereo"):
        step(x[:n, :].T)


def test_stereo_file_and_cli(models, tmp_path):
    sep = MusicSeparator.from_onnx(models / "sep_base_48k/model_int8.onnx", threads=1)
    src = tmp_path / "input.wav"
    voc, acc = tmp_path / "vocals.wav", tmp_path / "accompaniment.wav"
    for n in (0, 1, 477, 12349):
        x = signal(n, 2)
        sf.write(src, x, 44100, subtype="FLOAT")
        sep.process_file(src, voc, acc, block_samples=137)
        v, a = [sf.read(p, dtype="float32")[0] for p in (voc, acc)]
        assert sf.info(voc).samplerate == 44100
        np.testing.assert_allclose(v + a, x, atol=2e-7)
        np.testing.assert_allclose(v, sep.process_array(x, 44100)[0], atol=1e-6)
    with pytest.raises(ValueError, match="distinct"):
        sep.process_file(src, src, acc)
    with pytest.raises(ValueError, match="distinct"):
        sep.process_file(src, voc, voc)
    mix = tmp_path / "karaoke.wav"
    assert (
        cli.main(
            [
                "separate",
                str(src),
                "--output-dir",
                str(tmp_path),
                "--mix",
                str(mix),
                "--vocal-gain",
                "0",
                "--device",
                "cpu",
                "--threads",
                "1",
            ]
        )
        == 0
    )
    np.testing.assert_array_equal(sf.read(mix)[0], sf.read(acc)[0])


@pytest.mark.parametrize("variant", ["int8", "webgpu_b8_fp32"])
def test_lock_conditions_and_reset(models, variant):
    lock = VoiceLock.from_pretrained(variant=variant, threads=1)
    x = signal(5671)
    with pytest.raises(ValueError, match="Enroll"):
        lock.process_array(x)
    with pytest.raises(ValueError):
        lock.enroll(np.zeros(32000))
    for bad in (signal(19), np.full(192, np.nan), np.zeros(192)):
        with pytest.raises(ValueError):
            lock.set_embedding(bad)
    neutral = lock.process_array(x, mode="neutral")
    lock.enroll(signal(32123))
    np.testing.assert_array_equal(neutral, lock.process_array(x))
    keep = lock.process_array(x, mode="keep")
    mute = lock.process_array(x, mode="mute")
    assert not np.allclose(keep, mute)
    assert lock.activity_label == "output_voice_activity"
    lock.set_mode("keep")
    step = lock.step_block if lock.is_block_mode else lock.step_10ms
    stride = lock.block_frames * 160
    padded = np.pad(x, (0, (-len(x)) % stride))
    out = [step(padded[i : i + stride]) for i in range(0, len(padded), stride)]
    assert lock.activity.shape == (lock.block_frames,) and np.all((lock.activity >= 0) & (lock.activity <= 1))
    assert lock.activity_label == "target_speaker_active"
    y = np.concatenate(out + [lock.flush()])
    np.testing.assert_allclose(keep, y[800 : 800 + len(x)], atol=1e-6)
    lock.clear_enrollment()
    with pytest.raises(ValueError, match="Enroll"):
        lock.process_array(x)


def test_speech_cli(models, tmp_path):
    src, out = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(src, signal(5407), 16000)
    for task in (
        ["clean", str(src), str(out), "--model", "se_base_48k"],
        ["clean", str(src), str(out), "--model", "se_pro_48k", "--variant", "int8_stem"],
        ["lock", str(src), str(out), "--reference", str(src), "--mode", "keep"],
        ["lock", str(src), str(out), "--mode", "neutral"],
        ["lock", str(src), str(out), "--mode", "neutral", "--reference", str(tmp_path / "missing.wav")],
    ):
        assert cli.main(task + ["--device", "cpu", "--threads", "1"]) == 0
        assert sf.info(out).frames == 5407


def test_native_benchmark(models, tmp_path, capsys):
    src = tmp_path / "track.wav"
    sf.write(src, signal(480 * 3, 2), 48000)
    assert (
        cli.main(
            [
                "bench",
                "--input",
                str(src),
                "--model",
                "sep_base_48k",
                "--device",
                "cpu",
                "--threads",
                "1",
                "--warmup",
                "1",
                "--frames",
                "5",
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "over budget=" in text and "/5" in text and "p99=" in text


@pytest.mark.parametrize(
    "api,preset", [(VoiceIsolator, "se_base_48k"), (VoiceLock, "tse_16k"), (MusicSeparator, "sep_base_48k")]
)
def test_step_and_block_fp32_match(models, api, preset):
    x = signal(7123, api.channels)
    outputs = []
    for variant in ["fp32", "webgpu_b8_fp32"]:
        model = api.from_pretrained(preset, variant=variant, threads=1)
        if api == VoiceLock:
            model.set_embedding(signal(192))
        outputs.append(model.process_array(x))
    np.testing.assert_allclose(outputs[0], outputs[1], atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize(
    "api,filename,guard",
    [
        (VoiceLock, "model.onnx", True),
        (VoiceLock, "model_wgpu_b8_fp32.onnx", True),
        (VoiceLock, "model_fp16.onnx", False),
        (VoiceLock, "model_wgpu_b8_fp16.onnx", False),
        (VoiceIsolator, "model.onnx", False),
        (MusicSeparator, "model_wgpu_b8_fp32.onnx", False),
    ],
)
def test_cuda_graph_policy_for_voice_lock_fp32(monkeypatch, api, filename, guard):
    """Inspect provider options before loading weights or initializing a GPU."""
    calls = []

    class SessionProbe(Exception):
        pass

    def probe(*args, providers, **kwargs):
        calls.append(providers[0])
        raise SessionProbe

    monkeypatch.setattr(runtime.ort, "InferenceSession", probe)
    with pytest.raises(SessionProbe):
        api.from_onnx(filename, device="cuda:1")
    name, options = calls[0]
    assert name == "CUDAExecutionProvider"
    assert options["device_id"] == 1
    if guard:
        assert len(calls) == 1
        assert not options.get("enable_cuda_graph")
        assert options["use_tf32"] == 0
    else:
        assert options["enable_cuda_graph"]
        assert "use_tf32" not in options
