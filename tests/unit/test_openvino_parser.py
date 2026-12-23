import hashlib
import io
import json

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.openvino import probe
from thirdparty.pparse.view.openvino import OpenVino

LAB = DATA / "openvino"


def load(name):
    return OpenVino(tolerant=False).open_fpath(str(LAB / f"{name}.xml"))


def test_probe_and_no_false_positives():
    check_probe(probe, {"openvino"}, [(LAB / f"{n}.xml").read_bytes() for n in ("mlp", "branch")], name="m.xml")
    assert probe.__call__ is not None


@pytest.mark.parametrize("name", ["mlp", "branch"])
def test_against_the_framework(name):
    view = load(name)
    oracle = json.loads((LAB / f"{name}.oracle.json").read_text())
    tensors = {t["name"].rsplit("/", 1)[-1]: t for t in view.tensors()}
    assert set(tensors) == set(oracle["constants"])
    types = dict(f32="F32", f16="F16", i4="I4", u1="U1", string="STRING")
    for constant, want in oracle["constants"].items():
        found = tensors[constant]
        assert found["errors"] == [] and found["shape"] == want["shape"]
        assert found["type"] == types[{"int4_t": "i4", "uint1_t": "u1"}.get(want["type"], want["type"])]
        if "sha256" in want:
            assert hashlib.sha256(view.tensor_data(found)).hexdigest() == want["sha256"]
    assert all(r["kind"] == "padding" for r in view.regions())
    assert view.metadata()["rt_info"]["OpenVINO Runtime"] == oracle["openvino"]


def test_graph_edges_and_ports():
    view = load("mlp")
    graph = view.graph()
    assert graph["errors"] == [] and len(graph["edges"]) == 11
    nodes = {n["name"]: n for n in graph["nodes"]}
    assert nodes["mm"]["op_type"] == "MatMul" and nodes["mm"]["inputs"][0]["shape"] == [-1, 3]
    assert graph["inputs"] == [nodes["x"]["index"]] and len(graph["outputs"]) == 5


def test_control_flow_bodies_are_subgraphs():
    view = load("branch")
    graph = view.graph()
    assert graph["errors"] == []
    bodies = graph["subgraphs"]
    assert sorted(bodies) == ["If_24/else_body", "If_24/then_body"]
    assert all(len(body["edges"]) == 3 and body["errors"] == [] for body in bodies.values())
    attributes = next(n for n in graph["nodes"] if n["op_type"] == "If")["attributes"]
    assert attributes["then_port_map"][0]["kind"] == "input"
    assert [t["name"] for t in view.tensors()] == ["If_24/then_body/shift1", "If_24/else_body/shift2"]


def test_without_the_bin_metadata_remains():
    view = OpenVino(tolerant=False).from_bytesio(io.BytesIO((LAB / "mlp.xml").read_bytes()), "mlp.xml")
    assert len(view.tensors()) == 5 and view.tensor_data(view.tensors()[0]) is None
    assert view.regions()[0]["kind"] == "missing"


def test_hostile_extents_are_reported():
    raw = (LAB / "mlp.xml").read_bytes().replace(b'offset="40" size="24"', b'offset="999999999999" size="24"')
    view = OpenVino(bin=(LAB / "mlp.bin").read_bytes(), tolerant=False).from_bytesio(io.BytesIO(raw), "mlp.xml")
    bad = [t for t in view.tensors() if t["errors"]]
    assert [t["name"] for t in bad] == ["w"] and view.tensor_data(bad[0]) is None
    assert any(r["kind"] == "opaque" or r["kind"] == "padding" for r in view.regions())
    edges = (LAB / "mlp.xml").read_bytes().replace(b'to-layer="9"', b'to-layer="99"')
    assert OpenVino().from_bytesio(io.BytesIO(edges), "mlp.xml").graph()["errors"]


def test_not_a_net_and_truncation():
    with pytest.raises(pparse.UnsupportedFormatException):
        OpenVino(tolerant=False).from_bytesio(io.BytesIO(b"<a><layers/></a>"), "a.xml")
    check_truncation(OpenVino, (LAB / "branch.xml").read_bytes(), "b.xml")
