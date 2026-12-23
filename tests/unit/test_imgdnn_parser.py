"""IMGDNN IR files (FORMAT-imgdnn.md): header from libimgdnn.so, synthetic NNVM JSON / TVM params bodies."""

import io

import pytest
from format_checks import check_probe, check_truncation, sample
from pparse_fixtures import DATA_DIR

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.imgdnn import body_kind, header_prefix_ok, parse_header, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import Rank
from thirdparty.pparse.view.imgdnn import Imgdnn, nnvm_graph

ARCH = (DATA_DIR / "imgdnn" / "tiny.json").read_bytes()
PARAMS = (DATA_DIR / "imgdnn" / "tiny.params").read_bytes()


def view(raw, name="m.dnn"):
    return Imgdnn(tolerant=False).from_bytesio(io.BytesIO(raw), name)


def test_header_layout():
    assert parse_header(b"IMGDNN001007\n") == (1, 7)
    assert parse_header(b"IMGDNN002003\nxyz") == (2, 3)
    assert header_prefix_ok(b"IMGDNN00") and header_prefix_ok(b"") and not header_prefix_ok(b"IMGDNN0a")
    for bad in (b"IMGDNN001007", b"IMGDNN011007\n", b"IMGDNN00a007\n", b"IMGDNN001007\r", b"IMGDNX001007\n"):
        assert parse_header(bad) is None, bad
    assert body_kind(b"  {") == "arch" and body_kind(PARAMS[13:]) == "params"
    assert body_kind(b"") is None and body_kind(PARAMS[13:17]) is None and body_kind(b"xyz") == "unknown"


def test_probe():
    check_probe(probe, {"imgdnn", "imgdnn-params"}, [ARCH, PARAMS], name="model.dnn")
    assert probe(sample(ARCH, "x.json")).rank == Rank.STRUCTURE
    assert "v1.7, params body" in probe(sample(PARAMS, "params")).reason
    assert probe(sample(b"IMGDNN" + bytes(20), "x.dnn")).rank == Rank.MAGIC
    assert probe(sample(b"IMGDN", "x.dnn")) is None


def test_arch_graph():
    v = view(ARCH, "tiny.json")
    assert v.metadata() == {"format": "imgdnn", "size": len(ARCH), "header": "valid", "ir_version": "1.7", "body": "arch"}
    graph = v.graph()
    assert graph["errors"] == []
    assert [n["op_type"] for n in graph["nodes"]] == ["null", "null", "elemwise_add"]
    assert graph["edges"] == [{"producer": 0, "output": 0, "consumer": 2, "input": 0},
                              {"producer": 1, "output": 0, "consumer": 2, "input": 1}]  # fmt: skip
    assert graph["arguments"] == [0, 1] and graph["outputs"] == [{"node": 2, "output": 0, "version": 0}]
    assert [r["kind"] for r in v.regions()] == ["known", "embedded:json"]
    assert v.coverage()["fraction"] == 1.0 and v.problems() == []
    assert audit(v._extraction).ok


def test_params_tensors():
    v = view(PARAMS, "tiny.params")
    assert v.kind() == "params" and v.graph() == {}
    (tensor,) = v.tensors()
    assert tensor.name == "p0" and tensor.get_type() == "F32" and tensor.as_array() == [[0, 1, 2], [3, 4, 5]]
    assert tensor.record["offset"] == 98  # offsets stay relative to the nested parameter stream
    assert v.regions()[1] == {"kind": "embedded:tvm", "name": "imgdnn_params", "offset": 13, "length": len(PARAMS) - 13,
                              "evidence": v.regions()[1]["evidence"]}  # fmt: skip
    assert v.coverage()["fraction"] == 1.0 and v.problems() == []


def test_other_versions_and_bodies():
    v = view(b"IMGDNN002000\n" + ARCH[13:])
    assert v.version() == "2.0" and any("accepts only 1.7" in p for p in v.problems())
    v = view(b"IMGDNN001007\n" + b"\x00binary")
    assert v.kind() == "unknown" and v.regions()[1]["kind"] == "opaque" and v.coverage()["fraction"] < 1
    v = Imgdnn().from_bytesio(io.BytesIO(b"IMGDNN001007\n"), "m.dnn")  # no body yet: waits for more bytes
    assert v.kind() is None and [r["name"] for r in v.regions()] == ["imgdnn_header"]
    v = view(b"IMGDNN" + bytes(range(250)))
    assert v.metadata()["header"] == "invalid" and v.regions()[0]["kind"] == "opaque"
    assert v.coverage()["fraction"] == 0.0


def test_wrong_magic_is_refused():
    with pytest.raises(pparse.UnsupportedFormatException):
        view(b"NOTDNN" + bytes(10))


def test_nnvm_graph_rejects_bad_references():
    doc = {"nodes": [{"op": "null", "name": "a", "inputs": []}, {"op": "relu", "name": "b", "inputs": [[5, 0, 0], [0, 3]]}],
           "node_row_ptr": [0, 1, 2], "arg_nodes": [1, 9], "heads": [[1, 0, 0], "x"]}  # fmt: skip
    graph = nnvm_graph(doc)
    assert graph["edges"] == [] and graph["arguments"] == [] and len(graph["outputs"]) == 1
    assert len(graph["errors"]) == 5
    assert nnvm_graph([1, 2]) == {} and nnvm_graph({"nodes": "x"}) == {}


@pytest.mark.parametrize("raw", [ARCH, PARAMS], ids=["arch", "params"])
def test_truncation(raw):
    check_truncation(Imgdnn, raw, "m.dnn")
