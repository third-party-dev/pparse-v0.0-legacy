"""Verify native MXNet NDArray streams and Symbol JSON against CPU fixtures."""

import hashlib
import io
import json
import os
import struct
from pathlib import Path

import numpy
import pytest

import thirdparty.pparse.lib as pparse
from pparse_fixtures import DATA_DIR, bytes_extraction, roundtrip
from thirdparty.pparse.lazy.mxnet import MODULE, configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.mxnet import Mxnet

FIXTURES = DATA_DIR / "mxnet"
PARAMS = (FIXTURES / "tiny-0000.params").read_bytes()
SYMBOL = (FIXTURES / "tiny-symbol.json").read_bytes()


def test_mxnet_producer_values_and_graph():
    model = Mxnet(tolerant=False).open_fpath(str(FIXTURES / "tiny-symbol.json"))
    assert model.complete
    record = model.root_node().value["params"].value["tensors"][0].value
    assert not record["data"].is_complete()
    weight, rows, csr = model.tensors()
    assert (weight.name, weight.get_type(), weight.get_shape()) == ("arg:weight", "F32", [2, 3])
    assert hashlib.sha256(weight.get_data_bytes()).hexdigest() == (
        "e2c0a71510b5394df7773b63fb5f54372b84c3564e67811bde7d665be227976d")
    assert rows.get_shape() == [3, 3]
    assert rows.as_array() == [[1, 2, 3]]
    assert [(idx.name, idx.as_array()) for idx in rows.aux()] == [("indices", [1])]
    assert csr.as_array() == [1, 2, 3]
    assert [(idx.name, idx.as_array()) for idx in csr.aux()] == [("indptr", [0, 2, 2, 3]), ("indices", [0, 2, 1])]
    assert model.metadata()["mxnet_version"] == ["int", 10901]
    graph = model.graph()
    assert graph["errors"] == []
    assert graph["inputs"] == [0]
    assert graph["outputs"][0]["node"] == 2
    assert graph["nodes"][1]["parameters"] == ["arg:weight"]
    assert graph["nodes"][2]["op_type"] == "elemwise_add"
    assert [ref["node"] for ref in graph["nodes"][2]["inputs"]] == [0, 1]
    report = audit(model._extraction)
    assert report.ok, str(report)


@pytest.mark.parametrize(("name", "version", "shape", "values"), [
    ("dense-v1.params", 1, [2, 3], [[0, 1, 2], [3, 4, 5]]),
    ("scalar-v3.params", 3, [], 42),
])
def test_mxnet_legacy_shape_and_numpy_scalar(name, version, shape, values):
    model = Mxnet(tolerant=False).open_fpath(str(FIXTURES / name))
    tensor, = model.tensors()
    assert tensor.record["version"] == version
    assert tensor.get_shape() == shape
    assert tensor.as_array() == values


def test_mxnet_symbol_without_parameters():
    model = Mxnet(tolerant=False).from_bytesio(io.BytesIO(SYMBOL), "missing-symbol.json")
    assert not model.tensors()
    assert model.graph()["inputs"] == [0, 1]
    assert model.root_node().value["regions"][0]["kind"] == "missing"


def test_mxnet_graph_keeps_subgraphs_and_invalid_indices():
    symbol = json.loads(SYMBOL)
    subgraph = json.loads(SYMBOL)
    symbol["nodes"][2]["subgraphs"] = [subgraph]
    symbol["nodes"][2]["inputs"].append([0, 5, 0])
    model = Mxnet(tolerant=False).from_bytesio(io.BytesIO(json.dumps(symbol).encode()), "nested-symbol.json")
    graph = model.graph()
    assert graph["errors"] == ["out-of-range node 2 inputs[2]"]
    assert graph["nodes"][2]["subgraphs"][0]["outputs"][0]["node"] == 2


def test_mxnet_named_npz():
    stream = io.BytesIO()
    numpy.savez(stream, weight=numpy.arange(6, dtype=numpy.float32).reshape((2, 3)))
    raw = stream.getvalue()
    match = probe(ProbeInput("test.params", "test.params", len(raw), raw))
    assert match.rank == Rank.STRUCTURE
    model = Mxnet(tolerant=False).from_bytesio(io.BytesIO(raw), "test.params")
    assert model.tensor("weight").as_array() == [[0, 1, 2], [3, 4, 5]]


def test_mxnet_probe_and_companion_claim(tmp_path):
    assert probe(ProbeInput("x.bin", "x.bin", len(PARAMS), PARAMS)).rank == Rank.MAGIC
    assert probe(ProbeInput("x-symbol.json", "x-symbol.json", len(SYMBOL), SYMBOL)).rank == Rank.STRUCTURE
    tvm = SYMBOL.replace(b"elemwise_add", b"tvm_op")
    assert probe(ProbeInput("x-symbol.json", "x-symbol.json", len(tvm), tvm)) is None
    for path in DATA_DIR.rglob("*"):
        if not path.is_file() or path.parent == FIXTURES or path.name.endswith((".params", "-symbol.json")):
            continue
        with path.open("rb") as stream:
            head = stream.read(4096)
        assert probe(ProbeInput(path.name, str(path), path.stat().st_size, head)) is None
    (tmp_path / "m-symbol.json").write_bytes(SYMBOL)
    (tmp_path / "m-0000.params").write_bytes(PARAMS)
    (tmp_path / "m-0010.params").write_bytes(PARAMS)
    (tmp_path / "m-0011.params").write_bytes(b"not params")
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    group, = result.groups.values()
    assert group.claim.parser == MODULE
    assert group.claim.members["params"].endswith("m-0010.params")
    assert Mxnet().open_fpath(str(tmp_path / "m-symbol.json"))._extraction.members()["params"].name().endswith("0010.params")


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_mxnet_xml_and_nested_offsets(fidelity):
    data = bytes_extraction(b"head" + PARAMS + b"tail").data()
    source = pparse.BytesExtraction("x.params", reader=pparse.Range(data.open(4), len(PARAMS)))
    node = configure_pparser()(source).new_result_root()
    node.load()
    tensor = node.value["tensors"][0].value
    assert tensor["offset"] == 64
    assert tensor["data"].value == PARAMS[64:88]
    report = audit(source)
    assert report.ok, str(report)
    first, _, second = roundtrip(source, fidelity=fidelity)
    assert first == second
    paired = Mxnet(tolerant=False).open_fpath(str(FIXTURES / "tiny-symbol.json"))
    first, _, second = roundtrip(paired._extraction, fidelity=fidelity)
    assert first == second


@pytest.mark.parametrize("cut", [0, 2, 23, 34, 64, 88, 130, 210, 340, 392])
def test_mxnet_resume(cut):
    stream = pparse.SplicedData(bytes_extraction(PARAMS).data())
    stream.add(0, cut)
    source = pparse.BytesExtraction("cut.params", reader=pparse.Range.open_ended(stream.open()))
    node = configure_pparser()(source).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        node.load()
    stream.add(cut, len(PARAMS) - cut)
    stream.finalize()
    node.load()
    assert node.value["names"] == ["arg:weight", "aux:rows", "aux:csr"]


@pytest.mark.parametrize(("offset", "fmt", "number", "error"), [
    (16, "<Q", 1 << 60, pparse.EndOfDataException),
    (32, "<i", 1 << 29, pparse.UnsupportedFormatException),
    (60, "<i", 100, pparse.UnsupportedFormatException),
])
def test_mxnet_hostile_headers(offset, fmt, number, error):
    body = bytearray(PARAMS)
    struct.pack_into(fmt, body, offset, number)
    view = Mxnet().from_bytesio(io.BytesIO(body))
    assert isinstance(view.errors[0], error)


def test_mxnet_public_legacy_lab():
    path = os.environ.get("MXNET_SQUEEZENET_SYMBOL")
    if not path:
        pytest.skip("public SqueezeNet lab files not installed")
    obj = Mxnet(tolerant=False).open_fpath(path)
    assert len(obj.tensors()) == 52 and all(t.record["version"] == 0 for t in obj.tensors())
    graph = obj.graph()
    assert graph["errors"] == [] and graph["inputs"] == [0, 119]
    assert len(graph["nodes"]) == 121
    assert graph["outputs"] == [{"node": 120, "output": 0, "version": None, "slot": 0}]
