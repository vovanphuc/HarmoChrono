"""Offline model routing plus optional released ONNX regression tests."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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


@pytest.mark.parametrize("model, preset", [("base", "base"), (None, "pro")])
def test_cli_repo(model, preset, monkeypatch, tmp_path):
    config = Path(__file__).parents[1] / "hf_cards/HarmoChrono-v2/config.json"
    asked = []

    def download(**options):
        asked.append((options["repo_id"], options["filename"]))
        return str(config)

    monkeypatch.setattr(runtime, "hf_hub_download", download)
    monkeypatch.setattr(VoiceIsolator, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(cli, "cmd_clean", lambda args: cli._load_model(args) and 0)
    sf.write(tmp_path / "in.wav", signal(480), 48000)
    argv = ["clean", str(tmp_path / "in.wav"), str(tmp_path / "out.wav"), "--repo", runtime.V2_REPO_ID]
    cli.main(argv + (["--model", model] if model else []))
    assert asked == [(runtime.V2_REPO_ID, f) for f in ("config.json", f"{preset}/model_int8.onnx")]


@pytest.mark.parametrize("preset", DEFAULT_MODELS)
def test_registry_routes(preset, monkeypatch):
    repo = DEFAULT_MODELS[preset]["repo_id"]
    config = Path(__file__).parents[1] / "hf_cards" / repo.split("/")[1] / "config.json"
    entries = json.loads(config.read_text())["models"]
    assert set(entries) == set(DEFAULT_MODELS) - ({"lite_16k"} if repo == runtime.DEFAULT_REPO_ID else set())
    api = {"clean": VoiceIsolator, "separate": MusicSeparator, "lock": VoiceLock}[
        DEFAULT_MODELS[preset]["task"]
    ]
    calls = []

    def download(**options):
        assert options["repo_id"] == repo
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


def test_cli_clean_folder(tmp_path, monkeypatch, capsys):
    calls = tmp_path / "calls"
    (calls / "older").mkdir(parents=True)
    lengths = {"b.wav": 800, "b.flac": 1600, "B.OGG": 3200, "Ghi âm.ogg": 1600, "older/c.wav": 400, "._b.wav": 400}
    for name, frames in lengths.items():
        sf.write(calls / name, signal(frames), 16000)
    (calls / "damaged.mp3").write_bytes(b"no audio in here")
    (calls / "notes.txt").write_text("call back on Monday")

    def process(source, target, **options):
        x, rate = sf.read(source, dtype="float32")
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, x, rate)
        return {"output_rate": rate, "output_frames": len(x)}

    model = SimpleNamespace(
        process_file_streaming=process,
        block_frames=1,
        is_block_mode=False,
        cuda_graph_enabled=False,
        use_cuda_iobinding=False,
        active_provider="CPUExecutionProvider",
        algorithmic_delay_ms=0.0,
    )
    loads = []
    monkeypatch.setattr(cli, "_load_model", lambda args: loads.append(args.input) or model)

    # The output folder may sit inside the input folder: only files directly in the folder are read.
    assert cli.main(["clean", str(calls), str(calls / "clean")]) == 1
    assert len(loads) == 1
    saved = {p.name: sf.info(p).frames for p in (calls / "clean").iterdir()}
    assert saved == {"b.wav": 800, "b.flac.wav": 1600, "B.OGG.wav": 3200, "Ghi âm.wav": 1600}
    out, err = capsys.readouterr()
    assert "4 of 5 recordings saved" in out
    assert "damaged.mp3 was skipped" in err and "notes.txt" not in err

    (calls / "damaged.mp3").unlink()
    assert cli.main(["clean", str(calls), str(tmp_path / "again")]) == 0


@pytest.mark.parametrize(
    "output, message",
    [
        ("calls", "choose another output folder"),
        ("taken.wav", "the output must be a folder too"),
        ("clean", "no audio files in calls"),
    ],
)
def test_cli_clean_folder_checks_first(output, message, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    Path("calls").mkdir()
    Path("calls/notes.txt").write_text("nothing recorded")
    Path("taken.wav").write_bytes(b"")
    monkeypatch.setattr(runtime, "hf_hub_download", lambda **kw: pytest.fail("downloaded a model"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["clean", "calls", output])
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
