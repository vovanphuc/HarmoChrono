"""Converter workarounds, FP16 energy path and the parity gate, on tiny graphs and mock predictors."""
import sys

import numpy as np
import pytest

ct = pytest.importorskip("coremltools")
torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnx2torch")
requires_mac = pytest.mark.skipif(sys.platform != "darwin", reason="Core ML prediction needs macOS")

from onnx import TensorProto, helper  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import drift  # noqa: E402
from convert import (  # noqa: E402
    check_parity,
    fill_omitted_clip_bounds,
    loud_tone_feed,
    lower_voice_lock_reshapes,
    make_feeds,
    make_fp16_selector,
    register_missing_torch_ops,
    snr_db,
)


def tiny_graph():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    lo = helper.make_tensor("lo", TensorProto.FLOAT, [], [0.1])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])
    nodes = [
        helper.make_node("Clip", ["x", "lo", ""], ["c"], name="clip"),  # max omitted
        helper.make_node("Greater", ["x", "zero"], ["g"]),
        helper.make_node("Cast", ["g"], ["gf"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["c", "gf"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "tiny", [x], [y], initializer=[lo, zero])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


@requires_mac
def test_tiny_graph_converts_and_matches():
    from onnx2torch import convert as onnx_to_torch

    proto = tiny_graph()
    fill_omitted_clip_bounds(proto)
    register_missing_torch_ops()
    module = onnx_to_torch(proto).eval()
    x = np.linspace(-1, 1, 8, dtype=np.float32)[None]
    traced = torch.jit.trace(module, (torch.from_numpy(x),), check_trace=False)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=x.shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="y", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS18,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    expected = np.where(x > 0, np.maximum(x, 0.1), 0.0)
    np.testing.assert_allclose(ml.predict({"x": x})["y"], expected, atol=1e-6)


def energy_graph():
    """Same pattern as tests/test_fp16_energy.py: 2 * sqrt(re^2 + im^2 + eps)."""
    t = TensorProto
    shape = [1, 1, 3]
    inputs = [helper.make_tensor_value_info(k, t.FLOAT, shape) for k in ("m_in_ri", "s_in_ri")]
    out = helper.make_tensor_value_info("magnitude", t.FLOAT, shape)
    consts = [helper.make_tensor(n, t.FLOAT, [], [v]) for n, v in (("two", 2.0), ("eps", 1e-8))]
    ops = [
        ("Pow", ["m_in_ri", "two"], "real_energy"),
        ("Pow", ["s_in_ri", "two"], "imag_energy"),
        ("Add", ["real_energy", "imag_energy"], "power"),
        ("Add", ["power", "eps"], "safe_power"),
        ("Sqrt", ["safe_power"], "norm"),
        ("Mul", ["norm", "two"], "magnitude"),
    ]
    nodes = [helper.make_node(op, args, [key], name="op_" + key) for op, args, key in ops]
    graph = helper.make_graph(nodes, "spectral_norm", inputs, [out], consts)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


@requires_mac
def test_fp16_package_keeps_large_fft_energy_finite():
    from onnx2torch import convert as onnx_to_torch

    proto = energy_graph()
    register_missing_torch_ops()
    re = np.array([[[409.6, 1024.0, 200.0]]], np.float32)
    im = np.array([[[0.0, 1.0, 200.0]]], np.float32)
    traced = torch.jit.trace(onnx_to_torch(proto).eval(), (torch.from_numpy(re), torch.from_numpy(im)), check_trace=False)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name=n, shape=re.shape, dtype=np.float32) for n in ("m_in_ri", "s_in_ri")],
        outputs=[ct.TensorType(name="magnitude", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.transform.FP16ComputePrecision(op_selector=make_fp16_selector()),
        minimum_deployment_target=ct.target.iOS18,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    got = ml.predict({"m_in_ri": re, "s_in_ri": im})["magnitude"]
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, 2 * np.hypot(re, im), rtol=2e-3)


@pytest.mark.parametrize("tail", [(1, 1, 320), (30, 1, 1)])
def test_voice_lock_conditioning_preserves_both_fields(tail):
    import onnxruntime as ort

    def constant(name, dims, values):
        tensor = helper.make_tensor(name, TensorProto.INT64, dims, values)
        return helper.make_node("Constant", [], [name], value=tensor)

    width = 6 * 2 * int(np.prod(tail))
    x = helper.make_tensor_value_info("e_spk", TensorProto.FLOAT, [1, width])
    outputs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 6, *tail]) for n in ("a", "b")]
    nodes = [
        constant("shape", [6], [-1, 6, 2, *tail]),
        constant("zero", [], [0]),
        constant("one", [], [1]),
        helper.make_node("Reshape", ["e_spk", "shape"], ["pair"]),
        helper.make_node("Gather", ["pair", "zero"], ["a"], axis=2),
        helper.make_node("Gather", ["pair", "one"], ["b"], axis=2),
    ]
    graph = helper.make_graph(nodes, "conditioning", [x], outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    model = onnx.shape_inference.infer_shapes(model)
    lower_voice_lock_reshapes(model)
    onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model)
    assert all(len(v.type.tensor_type.shape.dim) <= 5 for v in inferred.graph.value_info)
    values = np.arange(width, dtype=np.float32).reshape(1, width)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    for i, field in enumerate(session.run(None, {"e_spk": values})):
        np.testing.assert_array_equal(field, values.reshape(1, 6, 2, *tail)[:, :, i])


def test_voice_lock_feeds_use_native_rate_and_speaker_modes():
    shapes = {"x_in_ri": [1, 8, 321, 2], "e_spk": [1, 192], "mode": [1]}
    feeds = make_feeds(shapes, 3)
    assert [f["mode"].item() for f in feeds] == [1.0, -1.0, 0.0]
    np.testing.assert_allclose([np.linalg.norm(f["e_spk"]) for f in feeds], [1, 1, 0], atol=1e-6)
    tone = loud_tone_feed(shapes, feeds[0])["x_in_ri"]
    # 750 Hz at 16 kHz is bin 30 of a 640-point FFT.
    np.testing.assert_allclose(tone[0, :, 30, 0], 128.0)


def test_drift_reports_absolute_error_for_quiet_vocals():
    class Mid:
        def process_array(self, x, rate):
            assert rate == 48000
            return np.repeat(x.mean(axis=1, keepdims=True), 2, axis=1), None

    class Leaky:
        def process_array(self, x, rate):
            return x * 0.01, None

    silent, opposite = drift.edge_errors(Mid(), Leaky())
    assert silent == ("silence", 0.0, 0.0)
    assert opposite[0] == "opposite phase"
    np.testing.assert_allclose(opposite[1:], [0.008, 0.008 / np.sqrt(2)], rtol=1e-6)
    x, segments = drift.test_signal(0.4)
    assert segments == [("0-0.4 s", 0, len(x))]


OUTS = ["delta", "state"]


def test_parity_flags_non_finite_outputs():
    ref = [[np.ones(4, np.float32), np.ones(3, np.float32)]]
    bad = lambda f: {"delta": np.ones(4, np.float32), "state": np.array([1, np.nan, 1], np.float32)}
    problems, _ = check_parity(bad, [{}], ref, OUTS, min_snr_db=80)
    assert problems and "non-finite" in problems[0]


def test_parity_handles_silent_references():
    ref = [[np.zeros(4, np.float32), np.ones(3, np.float32)]]
    good = lambda f: {"delta": np.zeros(4, np.float32), "state": np.ones(3, np.float32)}
    loud = lambda f: {"delta": np.full(4, 0.1, np.float32), "state": np.ones(3, np.float32)}
    assert check_parity(good, [{}], ref, OUTS, min_snr_db=80) == ([], float("inf"))
    assert "silent" in check_parity(loud, [{}], ref, OUTS, min_snr_db=80)[0][0]


def test_parity_flags_low_snr_and_snr_edges():
    ref = [[np.ones(4, np.float32), np.ones(3, np.float32)]]
    off = lambda f: {"delta": np.ones(4, np.float32) * 1.1, "state": np.ones(3, np.float32)}
    assert "SNR" in check_parity(off, [{}], ref, OUTS, min_snr_db=80)[0][0]
    assert snr_db(np.zeros(3), np.zeros(3)) == float("inf")
    assert snr_db(np.zeros(3), np.ones(3)) == float("-inf")


def test_parity_measures_a_correction_against_the_audio():
    audio, ref = np.full(4, 100, np.float32), [[np.full(4, 1e-3, np.float32), np.ones(3, np.float32)]]
    names = ["delta_ri", "out_ssm_0"]

    def problems(delta_error, state_error=0.0):
        got = {"delta_ri": ref[0][0] + np.float32(delta_error), "out_ssm_0": ref[0][1] + np.float32(state_error)}
        return check_parity(lambda f: got, [{"x_apply_ri": audio}], ref, names, min_snr_db=80)[0]

    assert problems(1e-4) == []  # 20 dB below the correction, 120 dB below the audio
    assert "delta_ri" in problems(0.02)[0]  # 74 dB below the audio
    assert "out_ssm_0" in problems(0, 1e-3)[0]  # states keep their own reference


def test_parity_success_path_predicts_once_per_feed():
    """The reported worst SNR comes from the validated predictions, not from new calls."""
    feeds = [{"k": i} for i in range(9)]
    refs = [[np.full(4, i + 1.0, np.float32), np.ones(3, np.float32)] for i in range(9)]
    calls = []

    def predictor(feed):
        calls.append(feed["k"])
        drift = 1e-6 if len(calls) <= len(feeds) else 0.5  # would fail if called again
        return {"delta": refs[feed["k"]][0] * (1 + drift), "state": np.ones(3, np.float32)}

    problems, worst = check_parity(predictor, feeds, refs, OUTS, min_snr_db=80)
    assert problems == []
    assert calls == list(range(9))
    assert 110 < worst < 130  # ~120 dB from the 1e-6 error, not 0 dB from a tenth call
