import io
import json
from pathlib import Path

import pytest
from pparse_fixtures import bytes_extraction

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import probe as json_probe
from thirdparty.pparse.lazy.onednn import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.onednn import OneDnn

LAB = Path(__file__).resolve().parent.parent / "labs" / "onednn"


def lt(ident, shape=(1, 4), dtype="f32"):
    return dict(id=ident, dtype=dtype, shape=list(shape), stride=[4, 1], layout_type="strided", property_type="undef")


def dump(ports=True, **top):
    doc = {"version": "3.7.0", "engine_kind": "cpu", "fpmath_mode": "strict"}
    doc.update(top)
    if ports:
        doc.update(input_ports=[0, 5], output_ports=[2])
    ops = [
        dict(id=0, name="MM", kind="MatMul", attrs={"transpose_a": {"type": "bool", "value": 0}},
             inputs=[lt(0), lt(5)], outputs=[lt(1)]),
        dict(id=1, name="R", kind="ReLU", attrs={}, inputs=[lt(1)], outputs=[lt(2)]),
    ]
    doc["graph"] = ops
    return json.dumps(doc, indent=2).encode()


def sample(raw, name="g.json"):
    return ProbeInput(name, name, len(raw), raw)


def test_onednn_probe_and_no_false_positives():
    raw = dump()
    match = probe(sample(raw))
    assert match.rank == Rank.STRUCTURE and "3.7.0" in match.reason
    assert probe(sample(raw, "g.bin")) is not None  # structure, not extension
    for other in (b'{"version": "1", "graph": []}', b'{"nodes": []}', b"[1,2]", b"\x00\x01", b'{"version":"1.0","engine_kind":"cpu"}'):
        assert probe(sample(other)) is None
    assert json_probe(sample(raw)).rank < match.rank or json_probe(sample(raw)).rank == Rank.MAGIC
    for path in LAB.glob("*.json"):
        assert probe(sample(path.read_bytes(), path.name)).rank == Rank.STRUCTURE


def test_onednn_view_graph_and_tensors():
    view = OneDnn(tolerant=False).from_bytesio(io.BytesIO(dump()), "g.json")
    assert view.complete
    assert view.metadata()["version"] == "3.7.0"
    graph = view.graph()
    assert [n["op_type"] for n in graph["nodes"]] == ["MatMul", "ReLU"]
    assert graph["edges"] == [dict(producer=0, tensor=1, consumer=1)]
    assert graph["inputs"] == [0, 5] and graph["outputs"] == [2] and graph["errors"] == []
    assert graph["nodes"][0]["attributes"]["transpose_a"] == dict(type="bool", value=0)
    tensors = {t["id"]: t for t in view.tensors()}
    assert tensors[0]["type"] == "F32" and tensors[0]["shape"] == [1, 4] and tensors[0]["nbytes"] is None
    assert view.regions() == []


def test_onednn_ports_are_advisory_and_unknown_shape():
    raw = json.loads(dump())
    raw["output_ports"] = [1]
    raw["graph"][1]["outputs"][0]["shape"] = [-1]
    view = OneDnn(tolerant=False).from_bytesio(io.BytesIO(json.dumps(raw).encode()), "g.json")
    graph = view.graph()
    assert "output_ports differ from the free tensors" in graph["errors"]
    assert {t["id"]: t for t in view.tensors()}[2]["shape"] is None


@pytest.mark.parametrize("name,ops", [("op__f32__relu", 1), ("op__f32__genindex", 1), ("op__f32__rmsnorm", 1)])
def test_onednn_lab_samples(name, ops):
    view = OneDnn(tolerant=False).from_bytesio(io.BytesIO((LAB / f"{name}.json").read_bytes()), f"{name}.json")
    assert view.complete and len(view.graph()["nodes"]) == ops


def test_onednn_lab_real_graph_flags_conflicting_tensor():
    raw = (LAB / "pattern__int8__int8_maxpool_add_mul_fusion.json").read_bytes()
    view = OneDnn(tolerant=False).from_bytesio(io.BytesIO(raw), "m.json")
    graph = view.graph()
    assert len(graph["nodes"]) > 5 and graph["edges"]
    assert any("4257" in e and "different metadata" in e for e in graph["errors"])


def test_onednn_truncation_and_wrong_json():
    raw = dump()
    for cut in (1, 30, len(raw) // 2, len(raw) - 1):
        view = OneDnn(tolerant=False).from_bytesio(io.BytesIO(raw[:cut]), "g.json")
        assert isinstance(view.errors[0], pparse.EndOfDataException)
    for bad in (b'{"version": "1", "engine_kind": "cpu", "graph": 3}', b'{"version": 1, "engine_kind": "cpu", "graph": []}'):
        with pytest.raises(pparse.UnsupportedFormatException):
            OneDnn(tolerant=False).from_bytesio(io.BytesIO(bad), "g.json")


def test_onednn_xml_round_trip_and_audit(tmp_path):
    extraction = bytes_extraction(dump(), "g.json")
    configure_pparser()(extraction).new_result_root().load()
    assert audit(extraction).ok
    path = tmp_path / "g.xml"
    pparse.save_xml(extraction, path, fidelity="resume")
    restored = OneDnn(extraction=pparse.load_xml(path))
    assert restored.graph()["edges"] == [dict(producer=0, tensor=1, consumer=1)]
