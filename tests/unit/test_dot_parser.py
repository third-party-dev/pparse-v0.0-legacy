import io
import json

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.dot import probe
from thirdparty.pparse.view.dot import Dot

LAB = DATA / "dot"
FILES = ("grammar.dot", "onnx.dot", "fx.dot", "undirected.gv")
NAMES = {"dot-grammar", "dot-onnx", "dot-fx", "dot-undirected"}


def load(raw, name="g.dot"):
    return Dot(tolerant=False).from_bytesio(io.BytesIO(raw), name)


def test_probe_and_no_false_positives():
    check_probe(probe, NAMES, [(LAB / name).read_bytes() for name in FILES], name="g.dot")


@pytest.mark.parametrize("name", FILES)
def test_matches_graphviz(name):
    view = load((LAB / name).read_bytes(), name)
    value = view.root_node().value
    oracle = json.loads((LAB / f"{name}.oracle.json").read_text())
    assert view.regions() == []
    assert value["name"] == oracle["name"].replace('\\"', '"') and value["directed"] == oracle["directed"]
    assert sorted(n["id"].replace("\n", "\\n") for n in value["nodes"]) == sorted(
        n.replace("\n", "\\n") for n in oracle["nodes"]
    )
    assert len(value["edges"]) == len(oracle["edges"])
    assert sorted(s["name"] for s in value["subgraphs"] if s["name"]) == oracle["subgraphs"]


def test_attributes_defaults_and_subgraphs():
    value = load((LAB / "grammar.dot").read_bytes()).root_node().value
    nodes = {n["id"]: n["attributes"] for n in value["nodes"]}
    assert nodes["a"] == dict(shape="box", color="red")
    assert nodes["b"] == dict(shape="box", color="blue", label="B joined")
    assert nodes["d"]["shape"] == "oval" and nodes["html"]["label"] == "<<b>bold</b> &amp; <i>x</i>>"
    assert value["attributes"] == dict(rankdir="LR", label="multiline", fontsize="10")
    first = value["edges"][0]
    assert (first["source_port"], first["target_port"], first["attributes"]) == ("p1:ne", "s", {"weight": "2"})
    assert value["subgraphs"][0]["attributes"] == {"label": "inner"}


def test_onnx_exporter():
    view = load((LAB / "onnx.dot").read_bytes())
    graph = view.graph()
    assert view.metadata()["exporter"] == "onnx"
    assert [(n["name"], n["op_type"]) for n in graph["nodes"]] == [("mm", "MatMul"), ("", "Relu")]
    assert graph["edges"] == [dict(producer=0, tensor="h", consumer=1)]
    assert graph["inputs"] == ["x", "w"] and graph["outputs"] == ["y"]


def test_fx_exporter():
    view = load((LAB / "fx.dot").read_bytes())
    graph = view.graph()
    assert view.metadata()["exporter"] == "torch.fx"
    ops = {n["name"]: n["op_type"] for n in graph["nodes"]}
    assert ops["linear"] == "torch.nn.modules.linear.Linear" and ops["relu"] == "torch.relu"
    assert graph["inputs"] == ["x"] and graph["outputs"] == ["output"]
    assert [(t["name"], t["type"], t["shape"]) for t in view.tensors()] == [
        ("linear.weight", "F32", [2, 3]), ("linear.bias", "F32", [2]),
    ]


@pytest.mark.parametrize("name", FILES)
def test_truncation(name):
    check_truncation(Dot, (LAB / name).read_bytes(), name, cuts=400)


def test_bad_input():
    for raw in (b"hello world", b"digraph { a -- b }", b"graph { a -> b }", b"digraph { [ }", b"digraph {" + b"{" * 1000):
        with pytest.raises(pparse.UnsupportedFormatException):
            load(raw)
    cut = Dot().from_bytesio(io.BytesIO(b'digraph { a -> b; c [label="unterminated'), "g.dot")
    assert len(cut.root_node().value["edges"]) == 1
    two = load(b"digraph a {} digraph b {}\n")
    assert two.regions()[0]["length"] == 14
    assert load(b"digraph a {} // done\n").regions() == []


def test_large_graph():
    raw = b"digraph {\n" + b"".join(b"n%d -> n%d;\n" % (i, i + 1) for i in range(3000)) + b"}\n"
    assert len(load(raw).root_node().value["edges"]) == 3000
