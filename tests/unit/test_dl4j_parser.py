"""DL4J parser tests: probe, layout, tensors, truncation, hostile input, audit, XML round trip, real samples.

Real zips (Netron test models, weights stripped) are skipped unless ``PPARSE_DL4J_SAMPLES`` names their directory.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy
import pytest
from fixtures_dl4j import ADAM, MLP_PARAMS, SGD, dl4j_zip, layer, mlp_config, nd4j_array
from pparse_fixtures import bytes_extraction, file_extraction, parse_with, quiet, roundtrip, zip_bytes

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.dl4j import MODULE, meta, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.dl4j import Dl4j

REAL = os.environ.get("PPARSE_DL4J_SAMPLES")
# name -> (parameter count, tensor count): measured on the public samples (FORMAT-dl4j.md test vectors)
REAL_VECTORS = {
    "nasnetmobile_dl4j_inference.v1.zip": (5326716, 1126),  # separable convs as b, W, pW (yannt-96s)
    "tiny-yolo-voc_dl4j_inference.v2.zip": (15867885, 42),
    "unet_dl4j_segment_inference.v1.zip": (31466753, 134),
    "xception_dl4j_inference.v2.zip": (22910480, 236),
}


def parse(blob: bytes):
    return parse_with(MODULE, bytes_extraction(blob, "m.zip"), "dl4j")


def sample_of(blob: bytes) -> ProbeInput:
    return ProbeInput("m.zip", "m.zip", len(blob), blob[:65536], blob[-4096:] if len(blob) > 65536 else b"")


def test_array_header_legacy_and_wide() -> None:
    for alloc in ("JAVACPP", "HEAP", "LONG_SHAPE", "MIXED_DATA_TYPES"):
        h = meta.parse_array_header(nd4j_array([1.0, 2.0], alloc=alloc))
        assert (h["shape"], h["count"], h["dtype"], h["order"]) == ([1, 2], 2, "F32", "c")
        assert h["shape_type"] == ("INT" if alloc in meta.NARROW_ALLOC else "LONG")
    assert meta.parse_array_header(nd4j_array([1.0], dtype="DOUBLE"))["elem_size"] == 8


def test_array_header_rejects_garbage() -> None:
    good = nd4j_array([1.0])
    with pytest.raises(ValueError):
        meta.parse_array_header(b"\x00\x03ABC" + b"\x00" * 60)
    with pytest.raises(meta.NeedMore):
        meta.parse_array_header(good[:20])
    bad = bytearray(good)
    bad[good.index(b"INT") + 3 + 3] = 9      # rank no longer matches the shape-info length
    with pytest.raises(ValueError):
        meta.parse_array_header(bytes(bad))


def test_probe() -> None:
    assert probe(sample_of(dl4j_zip())).rank == Rank.STRUCTURE
    assert probe(sample_of(zip_bytes({"configuration.json": b"{}"}))) is None
    assert probe(sample_of(b"not a zip")) is None
    assert probe(sample_of(dl4j_zip(updater=True))).reason.endswith("updaterState.bin")


def test_layout_and_tensors() -> None:
    root = parse(dl4j_zip())
    v = root._value
    assert v["metadata"]["kind"] == "MultiLayerNetwork" and v["metadata"]["parameter_count"] == MLP_PARAMS
    names = list(v["tensor_info"])
    assert names == ["conv.b", "conv.W", "bn.gamma", "bn.beta", "bn.mean", "bn.var", "fc.W", "fc.b"]
    assert v["tensor_info"]["conv.W"]["shape"] == [2, 1, 3, 3]
    assert v["diagnostics"] == []
    assert v["tensors"]["fc.b"].value == struct.pack(">3f", *map(float, range(MLP_PARAMS - 3, MLP_PARAMS)))


def test_view_numpy() -> None:
    view = Dl4j()
    view.from_bytesio(__import__("io").BytesIO(dl4j_zip()))
    assert view.complete
    w = view.tensor("fc.W").as_numpy()
    assert w.shape == (4, 3)
    flat = numpy.arange(MLP_PARAMS - 15, MLP_PARAMS - 3, dtype=">f4")
    assert (w == flat.reshape((4, 3), order="F")).all()
    assert view.tensor("conv.W").get_type() == "F32"


def test_size_mismatch_yields_no_tensors() -> None:
    root = parse(dl4j_zip(params=[0.0] * (MLP_PARAMS + 1)))
    assert root._value["tensor_info"] == {}
    assert "add up" in root._value["diagnostics"][0]


def test_unknown_layer_is_diagnosed() -> None:
    cfg = mlp_config()
    cfg["confs"].append({"layer": layer("Convolution3D", nin=1, nout=1)})
    root = parse(dl4j_zip(config=cfg))
    assert root._value["tensor_info"] == {} and "no parameter layout rule" in root._value["diagnostics"][0]


def test_stripped_weights_keep_metadata() -> None:
    blob = zip_bytes({"configuration.json": __import__("json").dumps(mlp_config()).encode(),
                      "coefficients.bin": nd4j_array(None, count=MLP_PARAMS)})
    root = parse(blob)
    v = root._value
    assert len(v["tensor_info"]) == 8 and v["tensors"] == {}
    assert v["arrays"]["coefficients.bin"]["complete"] is False
    assert any(r["kind"] == "missing" for r in v["regions"])


def test_computation_graph_order() -> None:
    cfg = {
        "networkInputs": ["in"], "networkOutputs": ["b"],
        "vertices": {
            "b": {"@class": "org.deeplearning4j.nn.conf.graph.LayerVertex",
                  "layerConf": {"layer": layer("DenseLayer", nin=2, nout=1, hasBias=False)}},
            "a": {"@class": "org.deeplearning4j.nn.conf.graph.LayerVertex",
                  "layerConf": {"layer": layer("DenseLayer", nin=1, nout=2, hasBias=False)}},
        },
        "topologicalOrderStr": ["in", "a", "b"],
    }
    root = parse(dl4j_zip(params=[1.0, 2.0, 3.0, 4.0], config=cfg))
    assert list(root._value["tensor_info"]) == ["a.W", "b.W"]
    assert root._value["metadata"]["layer_order_source"] == "topologicalOrderStr"


def test_hostile_header_is_recorded() -> None:
    blob = zip_bytes({"configuration.json": b"{}", "coefficients.bin": b"\x00\x07JAVACPP" + b"\x7f" * 40})
    root = parse(blob)
    assert "error" in root._value["arrays"]["coefficients.bin"]
    assert root._value["config"]["kind"] == "unknown"
    blob = zip_bytes({"configuration.json": b"[" * 100000, "coefficients.bin": nd4j_array([1.0])})
    assert parse(blob)._value["config"]["kind"] == "unknown"


def test_not_dl4j_zip() -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        parse(zip_bytes({"a.txt": b"x"}))


def test_truncation_never_raises_wrongly() -> None:
    blob = dl4j_zip()
    for cut in range(0, len(blob), 7):
        try:
            with quiet():
                parse_with(MODULE, bytes_extraction(blob[:cut], "m.zip"), "dl4j")
        except (pparse.EndOfDataException, pparse.UnsupportedFormatException):
            pass


def test_audit_and_xml_roundtrip() -> None:
    extraction = bytes_extraction(dl4j_zip(), "m.zip")
    parse_with(MODULE, extraction, "dl4j")
    report = audit(extraction)
    assert report.ok, report.__dict__
    first, imported, second = roundtrip(extraction)
    assert first == second


@pytest.mark.skipif(not REAL, reason="PPARSE_DL4J_SAMPLES not set")
@pytest.mark.parametrize("name", sorted(REAL_VECTORS))
def test_real_samples(name: str) -> None:
    path = Path(REAL) / name
    if not path.exists():
        pytest.skip(f"{name} absent")
    root = parse_with(MODULE, file_extraction(path), "dl4j")
    count, tensors = REAL_VECTORS[name]
    v = root._value
    assert v["metadata"]["parameter_count"] == count and len(v["tensor_info"]) == tensors
    assert v["diagnostics"] == []


# ----- yannt-96s: more initializers, updater state, graph, current-generation headers -----


def _view(blob: bytes) -> Dl4j:
    view = Dl4j(tolerant=False)
    view.from_bytesio(__import__("io").BytesIO(blob))
    return view

LAYER_RULES = [
    # (layer, expected [(param, shape)], numParams formula from the initializer)
    (layer("LSTM", nin=3, nout=4), [("W", [3, 16]), ("RW", [4, 16]), ("b", [16])], 3 * 16 + 4 * 16 + 16),
    (layer("GravesLSTM", nin=3, nout=4), [("W", [3, 16]), ("RW", [4, 19]), ("b", [16])], 3 * 16 + 4 * 19 + 16),
    ({"gravesBidirectionalLSTM": {"nin": 2, "nout": 1}},
     [("WF", [2, 4]), ("RWF", [1, 7]), ("bF", [4]), ("WB", [2, 4]), ("RWB", [1, 7]), ("bB", [4])], 2 * (8 + 7 + 4)),
    (layer("recurrent.SimpleRnn", nin=3, nout=2, hasLayerNorm=True), [("W", [3, 2]), ("RW", [2, 2]), ("b", [2]), ("g", [4])],
     6 + 4 + 2 + 4),
    (layer("recurrent.Bidirectional", nin=3, nout=2, fwd=layer("LSTM", nin=3, nout=2), bwd=layer("LSTM", nin=3, nout=2)),
     [("fW", [3, 8]), ("fRW", [2, 8]), ("fb", [8]), ("bW", [3, 8]), ("bRW", [2, 8]), ("bb", [8])], 2 * (24 + 16 + 8)),
    (layer("DepthwiseConvolution2D", nin=2, nout=6, kernelSize=[3, 3], depthMultiplier=3), [("b", [6]), ("W", [3, 3, 2, 3])],
     6 + 2 * 3 * 9),
    (layer("SeparableConvolution2D", nin=2, nout=5, kernelSize=[3, 3], depthMultiplier=2),
     [("b", [5]), ("W", [2, 2, 3, 3]), ("pW", [5, 4, 1, 1])], 5 + 2 * 2 * 9 + 4 * 5),
    (layer("DenseLayer", nin=3, nout=2, hasLayerNorm=True), [("W", [3, 2]), ("b", [2]), ("g", [2])], 6 + 2 + 2),
    (layer("RnnOutputLayer", nin=3, nout=2), [("W", [3, 2]), ("b", [2])], 8),
    (layer("EmbeddingLayer", nin=10, nout=4, hasBias=False), [("W", [10, 4])], 40),
    ({"@class": "org.deeplearning4j.regressiontest.customlayer100a.CustomLayer", "nin": 2, "nout": 3},
     [("W", [2, 3]), ("b", [3])], 9),
    ({"dense": {"nin": 3, "nout": 4}}, [("W", [3, 4]), ("b", [4])], 16),
    ({"rnnoutput": {"nin": 4, "nout": 5}}, [("W", [4, 5]), ("b", [5])], 25),
    (layer("CnnLossLayer"), [], 0),
]


@pytest.mark.parametrize("cfg,expected,count", LAYER_RULES)
def test_initializer_rules(cfg, expected, count) -> None:
    params = meta.layer_params(cfg)
    assert [(p, shape) for p, shape, _ in params] == expected
    assert sum(numpy.prod(shape, dtype=int) for _, shape, _ in params) == count


def test_unrelated_custom_layer_has_no_rule() -> None:
    assert meta.layer_params({"@class": "com.example.CustomLayer", "nin": 2, "nout": 3}) is None


def _adam_mlp(bias_updater=None):
    cfg = mlp_config()
    for conf in cfg["confs"]:
        conf["layer"]["iupdater"] = ADAM
        if bias_updater:
            conf["layer"]["biasUpdater"] = bias_updater
    return cfg


def test_updater_state_adam_blocks() -> None:
    # Blocks: conv.b..bn.beta (Adam, 24) | bn.mean, bn.var (NoOp, no state) | fc.W, fc.b (Adam, 15).
    state = [float(i) for i in range(2 * 24 + 2 * 15)]
    view = _view(dl4j_zip(config=_adam_mlp(), updater=state))
    names = view.updater_names()
    assert names[:4] == ["conv.b/M", "conv.W/M", "bn.gamma/M", "bn.beta/M"] and names[4] == "conv.b/V"
    assert names[8:] == ["fc.W/M", "fc.b/M", "fc.W/V", "fc.b/V"] and not any("mean" in n for n in names)
    assert view.updater_tensor("conv.b/M").as_numpy().tolist() == [0.0, 1.0]  # M holds the block's first half
    assert view.updater_tensor("conv.b/V").as_numpy().tolist() == [24.0, 25.0]
    assert view.updater_tensor("fc.b/V").as_numpy().tolist() == [75.0, 76.0, 77.0]
    assert view.updater_tensor("fc.W/V").get_shape() == [4, 3] and view.diagnostics() == []


def test_bias_updater_splits_blocks() -> None:
    # Sgd biases (no state): blocks conv.b | conv.W, bn.gamma, bn.beta | bn.mean, bn.var | fc.W | fc.b.
    root = parse(dl4j_zip(config=_adam_mlp(SGD), updater=[0.0] * (2 * 22 + 2 * 12)))
    info = root._value["updater_info"]
    assert "conv.b/M" not in info and info["conv.W/M"]["elem_offset"] == 0
    assert info["conv.W/V"]["elem_offset"] == 22 and info["fc.W/M"]["elem_offset"] == 44
    assert info["fc.W/V"]["elem_offset"] == 56 and root._value["diagnostics"] == []


def test_batchnorm_log_std_param() -> None:
    assert [p for p, _, _ in meta.layer_params(layer("BatchNormalization", nout=2, useLogStd=True))] == [
        "gamma", "beta", "mean", "log10stdev"]


def test_legacy_or_mismatched_updater_is_diagnosed() -> None:
    cfg = mlp_config()
    for conf in cfg["confs"]:
        conf["layer"]["updater"] = "RMSPROP"
    root = parse(dl4j_zip(config=cfg, updater=True))
    assert root._value["updater_info"] == {} and "legacy updater 'RMSPROP'" in root._value["diagnostics"][0]
    root = parse(dl4j_zip(config=_adam_mlp(), updater=[0.0] * 5))
    assert root._value["updater_info"] == {} and "add up to" in root._value["diagnostics"][0]


@pytest.mark.parametrize("dtype,width", [("HALF", 2), ("DOUBLE", 8)])
def test_mixed_data_types_header(dtype, width) -> None:
    values = [float(i % 7) for i in range(MLP_PARAMS)]
    root = parse(dl4j_zip(params=values, alloc="MIXED_DATA_TYPES", dtype=dtype))
    coeff = root._value["arrays"]["coefficients.bin"]
    assert coeff["alloc"] == "MIXED_DATA_TYPES" and coeff["shape_type"] == "LONG" and coeff["elem_size"] == width
    view = _view(dl4j_zip(params=values, alloc="MIXED_DATA_TYPES", dtype=dtype))
    assert view.tensor("fc.b").as_numpy().tolist() == values[-3:]


def test_graph_multilayer_chain() -> None:
    view = _view(dl4j_zip())
    graph = view.graph()
    assert [n["name"] for n in graph["nodes"]] == ["conv", "bn", "fc"]
    assert [(e["source"], e["target"]) for e in graph["edges"]] == [("input", "conv"), ("conv", "bn"), ("bn", "fc")]
    assert graph["outputs"] == ["fc"] and graph["errors"] == []
    assert graph["nodes"][0]["tensors"] == ["conv.b", "conv.W"] and graph["nodes"][0]["attributes"]["kernelSize"] == [3, 3]


def test_graph_computation_graph_edges() -> None:
    vertex = "org.deeplearning4j.nn.conf.graph."
    cfg = {
        "networkInputs": ["in"], "networkOutputs": ["out"],
        "vertexInputs": {"a": ["in"], "m": ["a", "in"], "out": ["m", "ghost"]},
        "vertices": {
            "a": {"@class": vertex + "LayerVertex", "layerConf": {"layer": layer("DenseLayer", nin=1, nout=1, hasBias=False)}},
            "m": {"@class": vertex + "MergeVertex"},
            "out": {"@class": vertex + "LayerVertex", "layerConf": {"layer": layer("DenseLayer", nin=2, nout=1, hasBias=False)}},
        },
    }
    view = _view(dl4j_zip(params=[1.0, 2.0, 3.0], config=cfg))
    graph = view.graph()
    assert [(n["name"], n["op"]) for n in graph["nodes"]] == [("a", "DenseLayer"), ("m", "MergeVertex"), ("out", "DenseLayer")]
    assert {(e["source"], e["target"], e["position"]) for e in graph["edges"]} >= {("a", "m", 0), ("in", "m", 1)}
    assert graph["errors"] == ["'out' reads unknown vertex 'ghost'"]


DATA = Path(__file__).parents[1] / "data/dl4j"  # DL4J's own regression models, Apache-2.0 (SOURCE.txt)


def test_regression_forward_passes() -> None:
    """DL4J's own 1.0.0-beta6 regression models (real weights): numpy forward passes over pparse's slices reproduce
    the saved outputs (tests/labs/dl4j/forward.py). ``PPARSE_DL4J_REGRESSION`` may point at another copy."""
    REGRESSION = os.environ.get("PPARSE_DL4J_REGRESSION", str(DATA))
    import importlib.util

    spec = importlib.util.spec_from_file_location("dl4j_forward", Path(__file__).parents[1] / "labs/dl4j/forward.py")
    forward = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(forward)
    errors = forward.check(Path(REGRESSION))
    limits = {"CustomLayerExample_double": 1e-12, "CustomLayerExample_float": 1e-6, "CustomLayerExample_half": 2e-3,
              "SyntheticBidirectionalRNNGraph": 1e-6, "SyntheticCNN": 1e-6}  # fmt: skip
    assert set(errors) == set(limits)
    for name, error in errors.items():
        assert error < limits[name], (name, error)


@pytest.mark.parametrize("name,tensors", [
    ("080_ModelSerializer_Regression_MLP_1.zip", ["layer0.W", "layer0.b", "layer1.W", "layer1.b"]),
    ("080_ModelSerializer_Regression_LSTM_1.zip", ["layer0.W", "layer0.RW", "layer0.b", "layer1.WF", "layer1.RWF",
                                                   "layer1.bF", "layer1.WB", "layer1.RWB", "layer1.bB", "layer2.W",
                                                   "layer2.b"]),
])  # fmt: skip
def test_legacy_regression_models(name, tensors) -> None:
    """0.8.0 wrapper-object JSON (``dense``, ``gravesLSTM``, ...) with ``params = linspace(1..N)``: every slice
    holds the next run of the sequence, and the legacy updater enum is diagnosed."""
    view = Dl4j(tolerant=False).open_fpath(str(DATA / name))
    assert view.tensor_names() == tensors and view.updater_names() == []
    assert "legacy updater" in view.diagnostics()[0]
    expected = 1.0
    for tensor in tensors:
        flat = view.tensor(tensor).as_numpy().ravel(order="F")
        assert flat.tolist() == [expected + i for i in range(flat.size)]
        expected += flat.size
