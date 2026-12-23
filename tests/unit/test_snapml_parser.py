"""SnapML ``.dnn`` (FORMAT-snapml.md): probe, layers, FP16 weights, graph, regions."""

import io
import os
import struct
from pathlib import Path

import numpy
import pytest
from format_checks import check_truncation, sample

from thirdparty.pparse.lazy.protobuf import probe
from thirdparty.pparse.lib.identify import Rank
from thirdparty.pparse.view.snapml import SnapML


def varint(n):
    out = b""
    while True:
        byte, n = n & 0x7F, n >> 7
        out += bytes([byte | (0x80 if n else 0)])
        if not n:
            return out


def field(number, value, wire=None):
    if isinstance(value, int) and wire is None:
        return varint(number << 3) + varint(value)
    if wire == 5:
        return varint(number << 3 | 5) + struct.pack("<f", value)
    if wire == 1:
        return varint(number << 3 | 1) + struct.pack("<Q", value)
    value = value.encode() if isinstance(value, str) else value
    return varint(number << 3 | 2) + varint(len(value)) + value


def tensor(dims, values):
    data = numpy.array(values, dtype="<f2").tobytes()
    data += bytes(-len(data) % 4)
    return b"".join(field(i + 1, d) for i, d in enumerate(dims)) + field(5, data)


def layer(name, kind, weights=(), **ints):
    numbers = {"filters": 3, "groups": 9, "stride_w": 109, "stride_h": 110, "kernel_w": 111, "kernel_h": 112}
    body = field(1, name) + field(2, kind) + b"".join(field(numbers[k], v) for k, v in ints.items())
    return body + b"".join(field(50, tensor(d, v)) for d, v in weights)


def node(body, inputs, outputs):
    return field(1, body) + b"".join(field(2, n) for n in inputs) + b"".join(field(3, n) for n in outputs)


def parameter(name, dims):
    return field(1, name) + field(2, b"".join(field(i + 1, d) for i, d in enumerate(dims)))


W = [0.5, -0.25, 1.0, 2.0, -1.5, 0.125]  # (2, 3, 1, 1)
B = [0.1, -0.1]  # (1, 2, 1, 1)
S = [3.0]  # (1, 1, 1, 1): odd count, padded
NODES = [
    node(layer("c1", "conv", [((2, 3, 1, 1), W), ((1, 2, 1, 1), B)], filters=2, groups=1, kernel_w=1, kernel_h=1), ["data"], ["c1"]),
    node(layer("r1", "relu"), ["c1"], ["r1"]),
    node(layer("e1", "eltwise", [((1, 1, 1, 1), S)]), ["r1", "c1"], ["out"]),
]


def model(parameters=True, hash_field=True):
    head = field(2, 1)
    if not parameters:
        head += b"".join(field(4, d) for d in (1, 3, 8, 8)) + field(7, "data")
    body = b"".join(field(10, n) for n in NODES)
    if parameters:
        body += field(12, parameter("data", (3, 8, 8, 1))) + field(13, parameter("out", (2, 8, 8, 1)))
    if hash_field:
        body += field(14, 0x0123456789ABCDEF, wire=1)
    return head + body


def load(raw, tolerant=False):
    return SnapML(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "m.dnn")


def test_probe():
    for raw in (model(), model(parameters=False)):
        for name in ("m.dnn", "model.bin"):
            found = probe(sample(raw, name))
            assert found.rank == Rank.STRUCTURE and found.label == "SnapML model"


def test_no_false_positives():
    from test_load_order import CASES

    for case_name, case in CASES.items():
        found = probe(sample(case.doc, case.name))
        assert found is None or found.label != "SnapML model", case_name
    assert probe(sample(b"RIFF" + bytes(60), "x.dnn")) is None or probe(sample(b"RIFF" + bytes(60), "x.dnn")).label != "SnapML model"
    assert probe(sample(b"IMGDNN" + bytes(58), "x.dnn")) is None or probe(sample(b"IMGDNN" + bytes(58), "x.dnn")).label != "SnapML model"


def test_tensors_and_values():
    raw = model()
    view = load(raw)
    assert view.problems() == []
    assert view.tensor_names() == ["c1.weight0", "c1.weight1", "e1.weight0"]
    assert [r["shape"] for r in view.records()] == [[2, 3, 1, 1], [1, 2, 1, 1], [1, 1, 1, 1]]
    assert [r["nbytes"] for r in view.records()] == [12, 4, 4]
    for name, values in zip(view.tensor_names(), (W, B, S)):
        tensor = view.tensor(name)
        assert tensor.as_numpy().ravel().tolist() == pytest.approx(values, rel=1e-3)
        start, end = tensor.get_offsets()
        assert raw[start:end] == tensor.get_data_bytes()


def test_graph_and_metadata():
    view = load(model())
    graph = view.graph()
    assert [(n["name"], n["op_type"]) for n in graph["nodes"]] == [("c1", "conv"), ("r1", "relu"), ("e1", "eltwise")]
    assert graph["nodes"][0]["attributes"] == {"filters": 2, "groups": 1, "kernel_w": 1, "kernel_h": 1}
    assert graph["inputs"] == [{"name": "data", "shape": [3, 8, 8, 1]}]
    assert graph["outputs"] == [{"name": "out", "shape": [2, 8, 8, 1]}]
    edge = {e["tensor"]: e for e in graph["edges"]}["c1"]
    assert edge == {"tensor": "c1", "producers": [0], "consumers": [1, 2]}
    assert graph["unresolved"] == [] and graph["missing_outputs"] == []
    assert view.metadata() == {"format": "snapml", "name": None, "version": 1, "field_14": 0x0123456789ABCDEF}


def test_legacy_inputs():
    view = load(model(parameters=False))
    assert view.inputs() == [{"name": "data", "shape": [1, 3, 8, 8]}]


def test_regions_tile():
    raw = model()
    regions = load(raw).regions()
    at = 0
    for region in regions:
        assert region["offset"] == at
        at += region["length"]
    assert at == len(raw)
    assert [r["name"] for r in regions if r["kind"] == "data"] == ["c1.weight0", "c1.weight1", "e1.weight0"]
    assert load(raw).coverage()["fraction"] == 1.0


def test_wrong_data_length_is_a_problem():
    bad = node(layer("c9", "conv", [((2, 2, 1, 1), [1.0, 2.0])]), ["data"], ["c9"])  # 4 elements, 4 bytes of data
    raw = field(2, 1) + field(10, bad)
    view = load(raw, tolerant=True)
    assert any("FP16 x 4 padded to 4 is 8" in p for p in view.problems())


def test_truncation():
    check_truncation(SnapML, model(), "m.dnn")


SAMPLES = os.environ.get("SNAPML_SAMPLE_DIR")
EXPECTED = {"brows_model.dnn": (116, 115), "add_beard_model.dnn": (114, 108), "remove_beard_model.dnn": (99, 94)}


@pytest.mark.skipif(not SAMPLES, reason="set SNAPML_SAMPLE_DIR to the public Netron .dnn samples")
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_public_samples(name):
    raw = (Path(SAMPLES) / name).read_bytes()
    assert probe(sample(raw, name)).label == "SnapML model"
    view = load(raw)
    tensors, layers = EXPECTED[name]
    assert len(view.records()) == tensors and len(view.graph()["nodes"]) == layers
    assert view.problems() == [] and view.coverage()["fraction"] == 1.0
    for tensor in view.tensors():
        values = tensor.as_numpy()
        assert numpy.isfinite(values.astype("f4")).all()
        assert tensor.get_data_bytes()[2 * values.size :] in (b"", b"\0\0")
