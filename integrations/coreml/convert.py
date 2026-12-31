"""Convert a HarmoChrono ONNX graph to a Core ML ML Program and check it against ONNX Runtime.

The ONNX graph is translated to PyTorch with onnx2torch (same graph, no re-implementation),
traced, and converted with coremltools. Recurrent state stays as explicit inputs and outputs,
exactly as in the ONNX graph, so a host feeds the state outputs back on the next call.

    python integrations/coreml/convert.py --onnx model.onnx --out out/ --name SepBase48k

Tested with coremltools 9.0, torch 2.7.0, onnx2torch 1.5.15 on macOS (Apple silicon).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import onnxruntime as ort
import torch
import coremltools as ct
from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY, register_torch_op
from onnx2torch import convert as onnx_to_torch

AUDIO_INPUTS = {"m_in_ri", "s_in_ri", "m_apply_ri", "s_apply_ri", "x_in_ri", "x_apply_ri", "rope_cos", "rope_sin"}


def fill_omitted_clip_bounds(proto: onnx.ModelProto) -> None:
    """onnx2torch reads an omitted optional Clip bound ("") as a tensor name; make bounds explicit."""
    for node in proto.graph.node:
        if node.op_type != "Clip":
            continue
        ins = list(node.input)
        while ins and ins[-1] == "":
            ins.pop()
        for idx, val in ((1, -np.inf), (2, np.inf)):
            if idx < len(ins) and ins[idx] == "":
                name = f"{node.name or 'clip'}_bound{idx}"
                proto.graph.initializer.append(onnx.numpy_helper.from_array(np.array(val, np.float32), name))
                ins[idx] = name
        del node.input[:]
        node.input.extend(ins)


def lower_voice_lock_reshapes(proto: onnx.ModelProto) -> None:
    """Keep Voice Lock's conditioning heads within the Core ML rank limit.

    The two heads select one of two fields per layer. Flatten the trailing
    dimensions before the scalar Gather and restore them after it, so the
    intermediate [batch, layers, 2, a, b, c] never needs to be materialized.
    """
    graph = proto.graph
    if not any(i.name == "e_spk" for i in graph.input):
        return
    constants = {}
    consumers = defaultdict(list)
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == onnx.TensorProto.INT64:
                    constants[node.output[0]] = onnx.numpy_helper.to_array(attr.t)
        for name in node.input:
            consumers[name].append(node)

    def scalar_gather(node, source):
        return (
            node.op_type == "Gather"
            and node.input[0] == source
            and node.input[1] in constants
            and constants[node.input[1]].ndim == 0
            and any(a.name == "axis" and a.i == 2 for a in node.attribute)
        )

    restore = {}
    flattened = set()
    unused_shapes = set()
    public = {v.name for v in graph.output}
    for node in graph.node:
        if node.op_type != "Reshape":
            continue
        shape = constants.get(node.input[1])
        if shape is None or shape.shape != (6,) or shape[0] != -1 or shape[2] != 2 or min(shape[1:]) <= 0:
            continue
        name = node.output[0]
        users = consumers[name]
        if name in public or not users or not all(scalar_gather(u, name) for u in users):
            continue
        flat = np.array([*shape[:3], np.prod(shape[3:])], dtype=np.int64)
        graph.initializer.append(onnx.numpy_helper.from_array(flat, name + "_flat_shape"))
        graph.initializer.append(onnx.numpy_helper.from_array(np.delete(shape, 2), name + "_field_shape"))
        if node.input[1] not in public and len(consumers[node.input[1]]) == 1:
            unused_shapes.add(node.input[1])
        node.input[1] = name + "_flat_shape"
        flattened.add(name)
        for user in users:
            restore[user.output[0]] = name + "_field_shape"

    # Drop old shape constants and stale annotations from pre-inferred graphs.
    for i in reversed(range(len(graph.value_info))):
        if graph.value_info[i].name in flattened or graph.value_info[i].name in unused_shapes:
            del graph.value_info[i]
    for i in reversed(range(len(graph.node))):
        node = graph.node[i]
        name = node.output[0]
        if name in unused_shapes:
            del graph.node[i]
        elif name in restore:
            node.output[0] = name + "_flat"
            reshape = onnx.helper.make_node(
                "Reshape", [node.output[0], restore[name]], [name], name=name + "_restore"
            )
            graph.node.insert(i + 1, reshape)


def register_missing_torch_ops() -> None:
    """onnx2torch emits torch.greater/less and resolve_conj; coremltools 9.0 lacks those names."""
    reg = _TORCH_OPS_REGISTRY.name_to_func_mapping
    for alias, target in (("greater", "gt"), ("less", "lt"), ("greater_equal", "ge"), ("less_equal", "le")):
        if alias not in reg and target in reg:
            reg[alias] = reg[target]

    def _identity(context, node):  # no-ops on real tensors
        context.add(context[node.inputs[0]], node.name)

    missing = [n for n in ("resolve_conj", "resolve_neg") if n not in reg]
    if missing:
        register_torch_op(_identity, torch_alias=missing)


def make_feeds(shapes: dict[str, list[int]], n: int, seed: int = 0) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    feeds = []
    for k in range(n):
        f = {}
        for name, shape in shapes.items():
            if name.startswith("rope_"):
                half = shape[-1]
                pos = (k * shape[0] + np.arange(shape[0]))[:, None]
                ang = pos * 10000.0 ** (-np.arange(half) / half)
                f[name] = (np.cos(ang) if name == "rope_cos" else np.sin(ang)).astype(np.float32)
            elif name.startswith("kv_valid"):
                f[name] = np.ones(shape, np.float32)
            else:
                scale = 0.05 if name in AUDIO_INPUTS else 0.1
                f[name] = (rng.standard_normal(shape) * scale).astype(np.float32)
        if "e_spk" in f and "mode" in f:
            # Exercise keep, mute and neutral with the same conventions as VoiceLock.
            mode = (1.0, -1.0, 0.0)[k % 3]
            f["mode"].fill(mode)
            if mode:
                f["e_spk"] /= np.linalg.norm(f["e_spk"])
            else:
                f["e_spk"].fill(0)
        feeds.append(f)
    return feeds


def loud_tone_feed(shapes: dict[str, list[int]], base: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """A 750 Hz cosine at amplitude 0.8 in both channels, as the SDK's STFT sees it.

    A 2048-sample Hann window at 48 kHz puts it in bin 32 with a coefficient of 409.6. Its square
    (167,772) overflows FP16 (max 65,504) unless the energy path stays in FP32.
    """
    f = dict(base)
    for name, shape in shapes.items():
        if name.endswith("_ri") and len(shape) == 4 and shape[-1] == 2:
            n_fft = 2 * (shape[2] - 1)
            rate = 16000 if n_fft == 640 else 48000
            t = np.arange(n_fft) / rate
            win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
            spec = np.fft.rfft(0.8 * np.cos(2 * np.pi * 750.0 * t) * win)
            side = name.startswith("s_")  # identical channels: the side signal is silent
            ri = np.zeros(shape, np.float32)
            if not side:
                ri[..., 0], ri[..., 1] = spec.real, spec.imag
            f[name] = ri
    return f


SPECTRAL_INPUTS = {"m_in_ri", "s_in_ri", "m_apply_ri", "s_apply_ri", "x_in_ri", "x_apply_ri"}
WEIGHT_OPS = ("linear", "matmul", "conv")


def _is_energy(op, depth: int = 0) -> bool:
    """A square, or a sum / epsilon add / clamp / sqrt fed by one."""
    if op is None or depth > 6:
        return False
    if op.op_type in ("pow", "square"):
        return True
    if op.op_type == "mul":
        x, y = op.inputs.get("x"), op.inputs.get("y")
        if x is not None and x is y:
            return True
    if op.op_type in ("add", "reduce_sum", "reduce_mean", "sqrt", "rsqrt", "maximum", "clip"):
        for v in op.inputs.values():
            producer = getattr(v, "op", None)
            if producer is not None and producer.op_type not in ("sqrt", "rsqrt") and _is_energy(producer, depth + 1):
                return True
    return False


def make_fp16_selector():
    """coremltools op_selector for FP16 packages: returning False keeps an op in FP32.

    Kept in FP32:
    - every op between the spectral inputs (in and apply) and the first linear/matmul/conv,
      where values are raw FFT coefficients (hundreds) and their squares (above 65,504);
    - squares anywhere (pow, square, mul(x, x)) with the sums and sqrt that follow them.
    Keeping only the squares stops the overflow but a loud tone still loses the output
    (0.4 dB SNR); keeping the whole spectral front end restores it (31.7 dB, ~ normal input).
    """
    memo: dict[str, bool] = {}

    def front_end(op, depth: int = 0) -> bool:
        if op is None or depth > 80:
            return False
        if op.name in memo:
            return memo[op.name]
        hit = False
        for value in op.inputs.values():
            for v in value if isinstance(value, (list, tuple)) else (value,):
                if getattr(v, "name", None) in SPECTRAL_INPUTS:
                    hit = True
                producer = getattr(v, "op", None)
                if producer is not None and producer.op_type not in WEIGHT_OPS and front_end(producer, depth + 1):
                    hit = True
        memo[op.name] = hit
        return hit

    return lambda op: not (_is_energy(op) or front_end(op))


# The host adds these outputs to the matching input spectrum.
CORRECTS = {"delta_ri": "x_apply_ri", "delta_vm_ri": "m_apply_ri", "delta_vs_ri": "s_apply_ri"}


def snr_db(ref: np.ndarray, test: np.ndarray, corrected: np.ndarray | None = None) -> float:
    """SNR of test against ref. inf when both are exactly equal (including both silent).

    A correction is measured against the audio it corrects when that is louder. A model that leaves
    a loud tone alone returns a correction close to zero, and rounding noise far below the audible
    output would otherwise count as a failure.
    """
    ref, test = ref.astype(np.float64).ravel(), test.astype(np.float64).ravel()
    err = float(np.sum((ref - test) ** 2))
    if err == 0.0:
        return float("inf")
    sig = float(np.sum(ref**2))
    if sig == 0.0:
        return float("-inf")  # silent reference but a non-silent prediction
    if corrected is not None:
        sig = max(sig, float(np.sum(corrected.astype(np.float64) ** 2)))
    return float(10 * np.log10(sig / err))


def check_parity(
    predict, feeds, refs, out_names, min_snr_db: float, silent_atol: float = 1e-6
) -> tuple[list[str], float]:
    """Predict once per feed and compare every output.

    Returns the violations and the worst SNR over the non-silent outputs, both from the same
    single prediction per feed (inf when every compared output matched exactly).
    """
    problems = []
    worst = float("inf")
    for k, (feed, ref) in enumerate(zip(feeds, refs)):
        got = predict(feed)
        for name, r in zip(out_names, ref):
            g = np.asarray(got[name], dtype=np.float32)
            if g.shape != np.shape(r):
                problems.append(f"feed {k} {name}: shape {g.shape} != {np.shape(r)}")
            elif not np.isfinite(g).all():
                problems.append(f"feed {k} {name}: non-finite values")
            elif not np.any(r):
                if np.max(np.abs(g)) > silent_atol:
                    problems.append(f"feed {k} {name}: reference is silent, prediction max {np.max(np.abs(g)):.2e}")
            else:
                snr = snr_db(np.asarray(r), g, feed.get(CORRECTS.get(name)))
                worst = min(worst, snr)
                if snr < min_snr_db:
                    problems.append(f"feed {k} {name}: SNR {snr:.1f} dB < {min_snr_db} dB")
    return problems, worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--precision", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    ap.add_argument("--target", default="iOS18", help="coremltools minimum deployment target")
    ap.add_argument("--min-snr-fp32", type=float, default=80.0, help="fail below this SNR for any output")
    ap.add_argument("--min-snr-fp16", type=float, default=20.0, help="fail below this SNR for any output")
    args = ap.parse_args()

    proto = onnx.load(str(args.onnx))
    in_names = [i.name for i in proto.graph.input]
    out_names = [o.name for o in proto.graph.output]
    shapes = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in proto.graph.input}
    if any(d <= 0 for s in shapes.values() for d in s):
        raise SystemExit("Only fixed-shape graphs are supported")

    fill_omitted_clip_bounds(proto)
    lower_voice_lock_reshapes(proto)
    register_missing_torch_ops()
    module = onnx_to_torch(proto).eval()
    feeds = make_feeds(shapes, 8)
    feeds.append(loud_tone_feed(shapes, feeds[0]))
    example = tuple(torch.from_numpy(feeds[0][n]) for n in in_names)
    with torch.no_grad():
        traced = torch.jit.trace(module, example, check_trace=False)

    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    refs = [sess.run(out_names, f) for f in feeds]
    bad_refs = [k for k, r in enumerate(refs) if not all(np.isfinite(x).all() for x in r)]
    if bad_refs:
        raise SystemExit(f"ONNX Runtime itself returned non-finite outputs for feeds {bad_refs}")
    args.out.mkdir(parents=True, exist_ok=True)

    failed = False
    for prec in args.precision:
        precision = (
            ct.precision.FLOAT32 if prec == "fp32"
            else ct.transform.FP16ComputePrecision(op_selector=make_fp16_selector())
        )
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name=n, shape=shapes[n], dtype=np.float32) for n in in_names],
            outputs=[ct.TensorType(name=n, dtype=np.float32) for n in out_names],
            convert_to="mlprogram",
            compute_precision=precision,
            minimum_deployment_target=getattr(ct.target, args.target),
        )
        mlmodel.short_description = f"HarmoChrono {args.name} ({prec}) converted from {args.onnx.name}"
        path = args.out / f"{args.name}_{prec}.mlpackage"
        mlmodel.save(str(path))
        # Parity on the CPU so the check is deterministic; per-unit numbers come from bench.py.
        cpu = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
        min_snr = args.min_snr_fp32 if prec == "fp32" else args.min_snr_fp16
        problems, worst = check_parity(cpu.predict, feeds, refs, out_names, min_snr)
        if problems:
            failed = True
            print(f"{path}: FAILED parity ({len(problems)} problems)")
            for p in problems[:20]:
                print("  " + p)
        else:
            print(f"{path}: OK, {len(feeds)} feeds incl. a 0.8 FS 750 Hz tone, every output finite,"
                  f" worst SNR {worst:.1f} dB (limit {min_snr} dB)")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
