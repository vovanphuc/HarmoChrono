"""Lite runtime against a tiny graph: it returns the middle frame times 0.5, or 0.75 for the voice sample used here."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from harmochrono import LiteIsolator, VoiceIsolator, VoiceLock, cli, runtime
from harmochrono.speech import load_speech_model

GRAPH = Path(__file__).parent / "data/lite_tiny/model_int8.onnx"
VOICE = np.eye(192, dtype="f")[0]


def noise(n):
    return np.random.default_rng(3).normal(0, 0.05, n).astype("f")


def test_alignment_and_level():
    x = noise(16001)
    model = LiteIsolator.from_onnx(GRAPH)
    assert (model.sample_rate, model.hop_samples, model.algorithmic_delay_ms) == (16000, 160, 32.0)
    # Only the bin at 8 kHz lies outside the model, so white noise keeps a small residue.
    y = model.process_array(x)
    assert len(y) == len(x) and np.std(y - 0.5 * x) < 0.05 * np.std(x)
    np.testing.assert_allclose(
        LiteIsolator.from_onnx(GRAPH, suppression_level=0).process_array(x), x, atol=1e-5
    )


def test_quiet_input_reaches_the_network_louder(monkeypatch):
    model, seen = LiteIsolator.from_onnx(GRAPH), []
    run = model.sess.run

    class Spy:
        def run(self, names, feed):
            seen.append(float(np.sqrt(np.mean(feed["spec"] ** 2))))
            return run(names, feed)

    monkeypatch.setattr(model, "sess", Spy())
    x = noise(80000)

    def heard(level):
        """Input level of the network after 4 s and output of the model, both back at the scale of x."""
        seen.clear()
        y = model.process_array(x * level)
        return np.median(seen[400:500]) / level, y / level

    loud, reference = heard(1.0)  # -26 dBFS, above the target
    for level, gain in ((0.1, 18.0), (0.001, 24.0)):  # the second one would need more than the largest gain
        raised, y = heard(level)
        assert abs(20 * np.log10(raised / loud) - gain) < 0.7
        np.testing.assert_allclose(y, reference, atol=1e-3)
    assert not model.process_array(np.zeros(3200, "f")).any()


def test_streaming_matches_file(tmp_path):
    x = noise(32000)
    model = LiteIsolator.from_onnx(GRAPH)
    live = np.concatenate([model.step_10ms(x[i : i + 160]) for i in range(0, len(x), 160)] + [model.flush()])
    np.testing.assert_allclose(live[model.algorithmic_delay_samples :], model.process_array(x), atol=1e-6)
    sf.write(tmp_path / "in.wav", x, 16000, subtype="FLOAT")
    stats = model.process_file_streaming(tmp_path / "in.wav", tmp_path / "out.wav")
    assert stats["output_frames"] == len(x)
    np.testing.assert_allclose(sf.read(tmp_path / "out.wav")[0], model.process_array(x), atol=1e-4)


def test_voice_sample():
    x, model = noise(8000), LiteIsolator.from_onnx(GRAPH)
    plain = model.process_array(x)
    model.set_embedding(3 * VOICE)
    assert np.std(model.process_array(x) - 1.5 * plain) < 1e-5
    model.clear_enrollment()
    np.testing.assert_array_equal(model.process_array(x), plain)
    for bad in (np.zeros(192), np.ones(191), np.full(192, np.nan)):
        with pytest.raises(ValueError, match="192"):
            model.set_embedding(bad)
    with pytest.raises(ValueError, match="encoder_path"):
        model.enroll(noise(32000), 16000)


def test_wrong_graph():
    with pytest.raises(ValueError, match="Use LiteIsolator"):
        VoiceIsolator.from_onnx(GRAPH)
    with pytest.raises(ValueError, match="Lite graph"):
        LiteIsolator.from_onnx(GRAPH.with_name("model_enroll.onnx"))


def test_hub_and_adapters(monkeypatch):
    config, asked = Path(__file__).parents[1] / "hf_cards/HarmoChrono-v2/config.json", []

    def download(**options):
        asked.append(options["filename"])
        return str(
            config
            if options["filename"] == "config.json"
            else GRAPH.with_name(Path(options["filename"]).name)
        )

    monkeypatch.setattr(runtime, "hf_hub_download", download)
    model = VoiceIsolator.from_pretrained("lite_16k")
    assert isinstance(model, LiteIsolator) and asked == ["config.json", "lite_16k/model_int8.onnx"]
    model.set_embedding(VOICE)
    assert asked[2:] == ["lite_16k/model_enroll.onnx"]
    assert isinstance(load_speech_model("lite_16k"), LiteIsolator)
    with pytest.raises(ValueError, match="VoiceIsolator"):
        VoiceLock.from_pretrained("lite_16k")
    with pytest.raises(ValueError, match="tse_16k"):
        load_speech_model("lite_16k", mode="mute")
    meta = json.loads(config.read_text())["models"]["lite_16k"]
    assert meta["algorithmic_delay_ms"] == model.algorithmic_delay_ms


def test_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sf.write("in.wav", noise(4800), 16000)
    assert (
        cli.main(["clean", "in.wav", "out.wav", "--model", "lite_16k", "--onnx", str(GRAPH), "--no-progress"])
        == 0
    )
    assert "delay=32.00 ms" in capsys.readouterr().out and sf.info("out.wav").frames == 4800
    for argv, message in (
        (["--reference", "in.wav"], "--reference needs --model lite_16k"),
        (["--model", "lite_16k", "--reference", "gone.wav"], "reference file not found: gone.wav"),
    ):
        with pytest.raises(SystemExit):
            cli.main(["clean", "in.wav", "out.wav", *argv])
        assert message in capsys.readouterr().err
