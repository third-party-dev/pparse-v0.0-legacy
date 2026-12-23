"""JOYY VNN models. See docs/formats/FORMAT-vnnmodel.md."""

import io
import os
import struct
from pathlib import Path

import fixtures_vnnmodel as fx
import pytest
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.vnnmodel import probe
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.view.vnnmodel import Vnn

MODEL = fx.model()


def view(raw):
    return Vnn().from_bytesio(io.BytesIO(raw), "m.vnnmodel")


def one(layers, **options):
    return view(fx.model(["n"], fx.network(layers, **options), fx.target() * 8))


def test_probe():
    check_probe(probe, {"vnnmodel"}, [MODEL], "m.bin")
    assert probe(sample(MODEL, "m")).rank == Rank.STRUCTURE
    assert probe(sample(b"/N\0\0" + b"\xff" * 60, "m")) is None
    assert probe(sample(b"/N\0\0" + bytes(60), "m.vnnmodel")).rank == Rank.EXTENSION


def test_tensors():
    found = view(MODEL)
    tensors = {t["name"]: t for t in found.tensors()}
    assert found.errors == [] and len(tensors) == 7
    assert {n: t["shape"] for n, t in tensors.items() if n.startswith("first/")} == {
        "first/conv.weight": [4, 3, 3, 1], "first/conv.bias": [4], "first/up.weight": [4, 1, 3, 3],
        "first/fc.weight": [2, 20], "first/fc.bias": [2],
    }  # fmt: skip
    assert {t["type"] for t in tensors.values()} == {"F16"}
    assert found.tensor_values(tensors["first/conv.weight"]).ravel().tolist() == list(range(36))
    assert found.tensor_values(tensors["first/fc.bias"]).tolist() == [7, 8]


def test_graph():
    found = view(MODEL)
    first, second = found.graphs()
    assert first["errors"] == [] and second["errors"] == []
    assert (first["inputs"], first["outputs"], first["macs"]) == (["x"], ["fc"], fx.MACS)
    assert [n["op_type"] for n in first["nodes"]] == [layer[0][:-4] for layer in fx.LAYERS]
    edges = {(e["producer"], e["tensor"], e["consumer"], e["consumer_port"]) for e in first["edges"]}
    assert {(4, "up", 5, 0), (2, "leaky", 5, 1), (7, "resize", 8, 0), (5, "add", 8, 1)} <= edges and len(edges) == 13
    assert first["shapes"] == {
        "x": [3, 8, 8], "conv": [4, 8, 8], "leaky": [4, 8, 8], "max": [4, 4, 4], "up": [4, 8, 8], "add": [4, 8, 8],
        "shuffle": [16, 4, 4], "resize": [16, 8, 8], "cat": [20, 8, 8], "avg": [20, 1, 1], "flat": [20, 1, 1], "fc": [2, 1, 1],
    }  # fmt: skip
    conv, leaky = first["nodes"][1]["attributes"], first["nodes"][2]["attributes"]
    assert (conv["kernel"], conv["pads"], conv["groups"]) == ([3, 1], [1, 0, 1, 0], 1)
    assert leaky["activation_name"] == "LeakyRelu" and leaky["alpha"] == pytest.approx(0.2, abs=1e-4)


def test_metadata_and_targets():
    found = view(MODEL)
    meta = found.metadata()
    assert (meta["module"], meta["targets"]) == ("General", ["ARM-V8", "SSE2"])
    assert [(n["name"], n["version"], n["created"], n["description"]) for n in meta["networks"]] == [
        ("first", 1000001, "2021-06-05 04:03:02", "a test"), ("second", 1000001, "2021-06-05 04:03:02", "a test"),
    ]  # fmt: skip
    sse, arm = found.targets()
    assert (sse["network"], arm["network"], arm["slot"], len(sse["kernels"])) == ("first", "second", 3, 12)
    assert sse["kernels"][1]["quant"] == {"type": "InferenceParamConv2DQuant", "values": [10, 12]}
    assert sse["kernels"][1]["before"] == [{"input": "0", "kernel": "Transform", "quant": None}]


def test_every_byte_is_named():
    found = view(MODEL)
    regions = found.regions()
    assert [r["offset"] for r in regions[1:]] == [r["offset"] + r["length"] for r in regions[:-1]]
    assert found.coverage()["fraction"] == 1.0 and found.coverage()["total"] == len(MODEL)
    trailing = view(MODEL + b"more").regions()[-1]
    assert (trailing["kind"], trailing["length"]) == ("opaque", 4)


def test_graph_problems_are_reported():
    lone = [fx.LAYERS[0], ("ActivationInfo", 1, "a", ["ghost"], fx.LAYERS[2][4])]
    assert "layer a: input ghost has no producer before it" in one(lone, outputs=["a"]).graph()["errors"]
    assert "output zz is not a layer" in one(fx.LAYERS[:3], outputs=["zz"], macs=0).graph()["errors"]
    assert any("multiply-adds" in e for e in one(fx.LAYERS[:3], outputs=["leaky"], macs=5).graph()["errors"])
    assert any("says 9 uses" in e for e in one(fx.LAYERS[:3], outputs=["leaky"], macs=0, counts=9).graph()["errors"])


def replaced(index, layer):
    return fx.model(["n"], fx.network([*fx.LAYERS[:index], layer]), fx.target() * 8)


@pytest.mark.parametrize(
    "raw",
    [
        b"/N\0\1" + MODEL[4:],
        MODEL.replace(b"NetExtraInfo", b"NetExtraInfx", 1),
        fx.model(names=["other"], networks=b"") + b"\0" * 8,
        replaced(1, ("MysteryInfo", 99, "m", ["x"], b"")),
        replaced(1, ("Conv2dInfo", 2, "c", ["x"], struct.pack("<13HB", *fx.CONV, 0) + fx.halves([1] * 35) + fx.halves([]))),
        replaced(1, ("Conv2dInfo", 2, "c", ["x"], struct.pack("<13HB", *fx.CONV, 1) + struct.pack("<Q", 1 << 60))),
        MODEL.replace(b"InferenceParamConv2DQuant", b"InferenceParamConv2DQuanX"),
        b"/N\0\0" + struct.pack("<Q", 1 << 63) + bytes(64),
    ],
    ids=["magic", "tag", "network", "type", "weights", "count", "param", "length"],
)
def test_hostile(raw):
    found = view(raw)
    assert found.errors and isinstance(found.errors[0], (pparse.UnsupportedFormatException, pparse.EndOfDataException))
    assert sum(r["length"] for r in found.regions()) in (0, len(raw))


def test_zero_stride_and_scale():
    conv = struct.pack("<13HB", 3, 4, 1, 3, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0) + fx.halves([0] * 36) + fx.halves([])
    shuffles = [("PixelShuffleInfo", 21, "c", ["x"], struct.pack("<f", scale)) for scale in (float("nan"), float("inf"), 0.0, -1.0)]
    for layer in (("Conv2dInfo", 2, "c", ["x"], conv), *shuffles):
        found = one([fx.LAYERS[0], fx.LAYERS[1], layer], outputs=["c"])
        assert found.errors == [] and "c" not in found.graph()["shapes"]
    for bad in (float("nan"), float("inf")):
        layer = ("Upsample2dInfo", 10, "c", ["conv"], struct.pack("<ffBH", bad, 1, 0, 0))
        assert "c" not in one([*fx.LAYERS[:2], layer], outputs=["c"]).graph()["shapes"]


def test_truncated():
    check_truncation(Vnn, MODEL, "m.vnnmodel")


@pytest.mark.skipif("PPARSE_VNN_SAMPLES" not in os.environ, reason="PPARSE_VNN_SAMPLES: a directory of public .vnnmodel files")
def test_public_models():
    paths = sorted(Path(os.environ["PPARSE_VNN_SAMPLES"]).glob("*.vnnmodel"))
    assert paths
    for path in paths:
        found = Vnn().open_fpath(str(path))
        assert found.errors == [] and found.coverage()["fraction"] == 1.0, path
        assert [error for graph in found.graphs() for error in graph["errors"]] == [], path
