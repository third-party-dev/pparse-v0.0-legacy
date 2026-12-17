"""Flux and BSON.jl fixtures with local CPU producer oracles."""

import io
import os
import struct
from pathlib import Path

import pytest

import thirdparty.pparse.lib as pp
from pparse_fixtures import DATA_DIR, bytes_extraction, roundtrip
from thirdparty.pparse.lazy.bson import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.flux import Flux

DATA = DATA_DIR / "flux"
MODERN = (DATA / "modern.bson").read_bytes()


def test_flux_modern_dense_and_graph():
    model = Flux(tolerant=False).open_fpath(str(DATA / "modern.bson"))
    assert model.complete and model.metadata()["backref_count"] == 6
    all_tensors = model.tensors()
    assert len(all_tensors) == 4 and all(not tensor.record["data"].is_complete() for tensor in all_tensors)
    weight = model.tensor("model/layers/0/weight")
    assert weight.get_type() == "F32" and weight.get_shape() == [2, 3]
    assert weight.record["offset"] == 1183 and weight.record["nbytes"] == 24
    assert weight.as_array() == [[1, 3, 5], [2, 4, 6]]
    graph = model.graph()
    assert graph["errors"] == [] and graph["inputs"] == [0] and graph["outputs"] == [3]
    assert [node["op_type"] for node in graph["nodes"]] == ["Flux.Dense", "Flux.Dense", "NNlib.#softmax"]
    assert graph["nodes"][0]["attributes"]["activation"] == "NNlib.#relu"
    assert graph["nodes"][0]["parameters"][0]["offset"] == 1183
    assert graph["edges"][-1] == {"producer": 2, "tensor": 3, "consumer": None}


def test_flux_state_has_fields_and_no_graph():
    model = Flux(tolerant=False).open_fpath(str(DATA / "state.bson"))
    assert model.tensor("model_state/layers/0/weight").as_array() == [[1, 3, 5], [2, 4, 6]]
    assert model.tensor("model_state/layers/1/bias").as_array() == [11]
    assert model.graph() == {}


def test_flux_aliases_have_one_physical_location():
    model = Flux(tolerant=False).open_fpath(str(DATA / "aliases.bson"))
    first = model.tensor("model/layers/0/weight")
    second = model.tensor("model/layers/1/weight")
    assert first.record["backref"] == second.record["backref"] == 7
    assert second.record["alias_of"] == first.name
    assert first.record["offset"] == second.record["offset"] == 2733
    assert first.get_data_bytes() == second.get_data_bytes()


def test_flux_core_bits_array_types():
    model = Flux(tolerant=False).open_fpath(str(DATA / "bits.bson"))
    assert model.tensor("bits").get_type() == "C64"
    assert model.tensor("bits").as_array() == [1 + 2j, 3 + 4j]
    assert model.tensor("flags").as_array() == [True, False]
    assert model.tensor("scalar").as_array() == -5


def test_flux_probe_confirms_typed_document():
    match = probe(ProbeInput("m.bson", "m.bson", len(MODERN), MODERN))
    assert match.rank == Rank.STRUCTURE and match.label == "Flux BSON"
    renamed = MODERN.replace(b"Flux\0", b"Else\0")
    assert probe(ProbeInput("m.bson", "m.bson", len(renamed), renamed)).label == "BSON data"
    multi = MODERN + MODERN
    assert probe(ProbeInput("m.bson", "m.bson", len(multi), multi)).label == "BSON data"


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_flux_nested_audit_and_xml(fidelity):
    data = bytes_extraction(b"head" + MODERN + b"tail").data()
    extraction = pp.BytesExtraction("x.bson", reader=pp.Range(data.open(4), len(MODERN)))
    root = configure_pparser(defer_bytes=0)(extraction).new_result_root()
    root.load()
    model = Flux(extraction=extraction)
    assert model.tensor("model/layers/0/weight").record["offset"] == 1183
    assert model.coverage() == {"total": len(MODERN), "parsed": len(MODERN), "unparsed": 0}
    report = audit(extraction)
    assert report.ok, str(report)
    first, _, second = roundtrip(extraction, fidelity=fidelity)
    assert first == second


@pytest.mark.parametrize("cut", [0, 4, 23, 710, 1190, 3000])
def test_flux_progressive_resume(cut):
    data = pp.SplicedData(bytes_extraction(MODERN).data())
    data.add(0, cut)
    extraction = pp.BytesExtraction("x.bson", reader=pp.Range.open_ended(data.open()))
    root = configure_pparser(defer_bytes=0)(extraction).new_result_root()
    with pytest.raises(pp.EndOfDataException):
        root.load()
    data.add(cut, len(MODERN) - cut)
    data.finalize()
    root.load()
    assert Flux(extraction=extraction).tensor("model/layers/1/bias").as_array() == [11]


def _document(*fields):
    return struct.pack("<i", 5 + sum(map(len, fields))) + b"".join(fields) + b"\0"


def test_flux_cyclic_and_out_of_bounds_backrefs():
    def backref(index):
        return _document(b"\x02tag\0" + struct.pack("<i", 8) + b"backref\0",
                         b"\x12ref\0" + struct.pack("<q", index))
    body = _document(b"\x03model\0" + backref(1), b"\x03other\0" + backref(10),
                     b"\x04_backrefs\0" + _document(b"\x030\0" + backref(1)))
    model = Flux(tolerant=False).from_bytesio(io.BytesIO(body))
    assert model.tensors() == []
    assert model.diagnostics() == ["cyclic or over-deep BSON.jl backref 1", "invalid BSON.jl backref 10"]


def test_flux_legacy_oracle():
    path = os.environ.get("FLUX_LEGACY_BSON")
    if path is None:
        pytest.skip("public legacy Flux BSON fixture not installed")
    model = Flux(tolerant=False).open_fpath(path)
    assert len(model.tensors()) == 12 and model.metadata()["backref_count"] == 16
    assert model.tensor("model/layers/0/weight/data").get_shape() == [5, 10]
    graph = model.graph()
    assert [parameter["offset"] for node in graph["nodes"] for parameter in node["parameters"]] == [1275, 2313, 3372, 4250]
    assert [r["offset"] for r in model.opaque_regions()] == [740, 1789, 2837, 3726]
