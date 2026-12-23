"""TOSA: identification, tensors, graph, provenance, hostile and truncated input.

Layout and evidence: docs/formats/FORMAT-tosa.md. The samples are tiny ``flatc -b`` renderings of the
Apache-2.0 JSON examples of the TOSA serialization library (tests/labs/tosa/generate.sh).
"""

from __future__ import annotations

import io
import struct
from pathlib import Path

import pytest
from fixtures_tflite import tiny_tflite
from pparse_fixtures import roundtrip
from test_scan import probe_all

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import tosa_version
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lazy.tosa_json import probe as json_probe
from thirdparty.pparse.view.tosa import DTYPES, TOSA_V0_PATH, Tosa, _Schema

LABS = Path(__file__).resolve().parent.parent / "labs" / "tosa"
SELECT = (LABS / "select_2048x2048x3_i8.tosa").read_bytes()
CONV = (LABS / "conv2d_256x256x3_f32.tosa").read_bytes()
FC_V0 = (LABS / "fc_v0.80.tosa").read_bytes()
FC_V0_JSON = (LABS / "fc_v0.80.json").read_bytes()
CONV_JSON = (LABS / "conv2d_256x256x3_f32.json").read_bytes()


def view(data: bytes, name: str = "m.tosa") -> Tosa:
    return Tosa().from_bytesio(io.BytesIO(data), fname=name)


@pytest.fixture(scope="module")
def select() -> Tosa:
    v = view(SELECT)
    assert v.errors == []
    return v


@pytest.fixture(scope="module")
def conv() -> Tosa:
    v = view(CONV)
    assert v.errors == []
    return v


# ----- identification -----


def test_probe_reports_the_version_and_ranks() -> None:
    assert SELECT[4:8] == b"TOSA"
    assert tosa_version(SELECT[:4096]) == (1, 1, 0)
    assert probe_all("m.tosa", SELECT)["flatbuffers"] == Rank.STRUCTURE
    assert probe_all("m.bin", SELECT)["flatbuffers"] == Rank.STRUCTURE  # the identifier alone is enough


def test_probe_reason_names_the_version() -> None:
    from thirdparty.pparse.lib.container import sample_reader

    registry = pparse.default_registry()
    sample = sample_reader("m.tosa", "m.tosa", pparse.BytesIoData(io.BytesIO(SELECT)).open(), len(SELECT), 1 << 16, 1 << 16)
    match = registry.info("thirdparty.pparse.lazy.flatbuffers").run_probe(sample)
    assert match is not None and "version 1.1.0" in match.reason and match.label == "TOSA graph"


def test_no_false_positives_either_way() -> None:
    # TFLite is not TOSA, and a TOSA file is not TFLite.
    assert tosa_version(tiny_tflite()[:4096]) is None
    tflite_match = probe_all("m.tflite", tiny_tflite())
    assert tflite_match["flatbuffers"] == Rank.STRUCTURE
    registry = pparse.default_registry()
    from thirdparty.pparse.lib.container import sample_reader

    for name, data in (("m.tflite", tiny_tflite()), ("m.tosa", SELECT)):
        sample = sample_reader(name, name, pparse.BytesIoData(io.BytesIO(data)).open(), len(data), 1 << 16, 1 << 16)
        match = registry.info("thirdparty.pparse.lazy.flatbuffers").run_probe(sample)
        assert ("TOSA" in match.label) == (name == "m.tosa")


def test_tosa_version_is_none_on_garbage() -> None:
    for data in (b"", b"\x00" * 64, b"\xff" * 64, SELECT[:10]):
        assert tosa_version(data) is None


# ----- tensors -----


def test_every_schema_dtype_has_an_entry() -> None:
    names = set(_Schema.get().enums["DType"].values()) | set(_Schema.get(TOSA_V0_PATH).enums["DType"].values())
    assert names == set(DTYPES)


def test_tensors_and_declared_lengths(select: Tosa, conv: Tosa) -> None:
    t = select.tensors()
    assert [(x.name, x.type_name, x.get_shape()) for x in t][:2] == [
        ("input-0", "BOOL", [2048, 2048, 1]),
        ("input-1", "INT8", [2048, 2048, 3]),
    ]
    assert t[1].get_type() == "I8" and t[1].elem_count == 2048 * 2048 * 3 and t[1].nbytes == 2048 * 2048 * 3
    assert not any(x.has_data for x in t)
    # Constants carry their bytes inline; element count x dtype size equals the data length (E3).
    consts = [x for x in conv.tensors() if x.has_data]
    assert [x.name for x in consts] == ["const-weight", "const-bias"]
    assert [len(x.data) for x in consts] == [x.nbytes for x in consts] == [100, 12]
    assert consts[0].data[:4] == struct.pack("<f", 1.0)


# ----- graph -----


def test_operators_attributes_and_edges(conv: Tosa, select: Tosa) -> None:
    ops = conv.blocks()[0].operators
    assert [o.op_type for o in ops] == ["CONST", "CONST", "CONV2D"]
    assert ops[2].attribute_type == "Conv2dAttribute"
    assert {"pad", "stride", "dilation", "acc_type"} <= set(ops[2].attributes)
    assert ops[2].attributes["acc_type"] == "FP32"  # enum fields carry names
    assert ops[2].inputs[:3] == ["input-0", "const-weight", "const-bias"]
    g = select.graph()
    assert g["format"] == "tosa" and g["version"]["major"] == 1
    block = g["blocks"][0]
    assert block["name"] == "main/main" and block["nodes"][0]["op_type"] == "SELECT"
    by_tensor = {e["tensor"]: e for e in block["edges"]}
    assert by_tensor["input-0"]["source"] == {"graph_input": True} and by_tensor["input-0"]["consumers"] == [0]
    assert by_tensor["result-0"]["source"] == {"node": 0} and by_tensor["result-0"]["graph_output"]


def test_graph_is_consistent_and_a_bad_reference_is_found(select: Tosa, conv: Tosa) -> None:
    assert select.check_graph() == [] and conv.check_graph() == []
    # Rename one stored copy of "input-1": a tensor or a reference now dangles, by name.
    broken = bytearray(SELECT)
    at = broken.index(b"input-1")
    broken[at : at + 7] = b"input-9"
    problems = view(bytes(broken)).check_graph()
    assert any("has no tensor" in p and ("'input-1'" in p or "'input-9'" in p) for p in problems)


def test_provenance(select: Tosa) -> None:
    assert select.version == {"major": 1, "minor": 1, "patch": 0, "draft": True}
    assert select.metadata() == {"tosa_version": select.version, "schema": "1.x", "form": "flatbuffers"}


# ----- hostile and truncated input -----


def test_huge_vector_counts_finish_quickly_with_a_partial_tree() -> None:
    base = view(SELECT)
    regions = base._graph_table()["regions"].tell()  # u32 element count first
    data = bytearray(SELECT)
    data[regions : regions + 4] = struct.pack("<I", 0xFFFFFFF0)
    assert view(bytes(data)).errors, "the impossible count is reported"


def test_a_table_pointing_at_itself_does_not_hang() -> None:
    data = bytearray(SELECT)
    root = struct.unpack_from("<I", data, 0)[0]
    vt = root - struct.unpack_from("<i", data, root)[0]
    for slot in range(2):
        off = struct.unpack_from("<H", data, vt + 4 + 2 * slot)[0]
        if off:
            struct.pack_into("<I", data, root + off, 0)
    assert isinstance(view(bytes(data)).errors, list)  # bounded: errors or not


@pytest.mark.parametrize("cut", [0, 4, 8, 20, 100, 300, 500, 551])
def test_truncated_files_give_partial_results_without_raising(cut: int) -> None:
    assert isinstance(view(SELECT[:cut]).errors, list)


# ----- audit and XML round trip -----


@pytest.mark.parametrize("data", [SELECT, CONV], ids=["select", "conv"])
@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_audit_and_xml_round_trip(data: bytes, fidelity: str) -> None:
    v = view(data)
    report = audit(v._extraction)
    assert report.ok, str(report)
    first, _, second = roundtrip(v._extraction, fidelity=fidelity)
    assert first == second


# ----- schema per version, JSON form, file map -----


def test_a_0_80_file_is_read_with_the_0_80_schema() -> None:
    v = view(FC_V0)
    assert v.errors == [] and v.metadata()["schema"] == "0.80"
    ops = v.blocks()[0].operators
    # with the 1.x schema these would read RESIZE, RESIZE, FFT2D (the Op numbering changed)
    assert [o.op_type for o in ops] == ["CONST", "CONST", "FULLY_CONNECTED"]
    assert ops[2].attribute_type == "FullyConnectedAttribute" and ops[2].attributes == {}
    weight = v.blocks()[0].tensors[1]
    assert weight.type_name == "FP32" and len(weight.data) == weight.nbytes == 24 and weight.data[:4] == struct.pack("<f", 1.0)
    assert v.check_graph() == []


def test_probe_options_follow_the_version() -> None:
    from thirdparty.pparse.lazy.flatbuffers import probe

    match = probe(sample_of(FC_V0))
    assert match.rank == Rank.STRUCTURE and "schema 0.80" in match.reason and match.options["relative_path"].endswith("schema_v0.json")
    assert probe(sample_of(CONV)).options["relative_path"].endswith("tosa/schema.json")
    old = bytearray(FC_V0)
    at = old.index(struct.pack("<i", 80))  # Version._minor
    old[at : at + 4] = struct.pack("<i", 70)
    match = probe(sample_of(bytes(old)))
    assert match.rank == Rank.MAGIC and "unverified" in match.reason


def sample_of(raw: bytes):
    from format_checks import sample

    return sample(raw, "m.tosa")


@pytest.mark.parametrize("raw,schema", [(FC_V0_JSON, "0.80"), (CONV_JSON, "1.x")], ids=["v0", "v1"])
def test_json_form_gives_the_same_graph(raw: bytes, schema: str) -> None:
    v = view(raw, "m.json")
    assert v.errors == [] and v.metadata() == {"tosa_version": v.version, "schema": schema, "form": "json"}
    binary = view(FC_V0 if schema == "0.80" else CONV)
    assert [o.as_dict()["op_type"] for o in v.blocks()[0].operators] == [o.op_type for o in binary.blocks()[0].operators]
    assert [(t.name, t.type_name, t.get_shape(), t.data) for t in v.tensors()] == [(t.name, t.type_name, t.get_shape(), t.data) for t in binary.tensors()]
    assert v.check_graph() == [] and v.coverage()["fraction"] == 1.0


def test_json_probe_and_no_false_positives() -> None:
    from format_checks import check_probe

    assert json_probe(sample_of(FC_V0_JSON)).rank == Rank.STRUCTURE
    assert probe_all("m.json", CONV_JSON)["tosa_json"] == Rank.STRUCTURE
    assert json_probe(sample_of(b'{"regions": 1}')) is None
    check_probe(json_probe, {"tosa_json"}, [FC_V0_JSON, CONV_JSON])


def test_json_without_regions_is_refused() -> None:
    v = Tosa(tolerant=True).from_bytesio(io.BytesIO(b'{"version": {"_major": 1}, "blocks": [], "_major": 1}'), fname="m.json")
    assert isinstance(v.errors[0], pparse.UnsupportedFormatException)


@pytest.mark.parametrize("raw", [SELECT, CONV, FC_V0], ids=["select", "conv", "fc_v0"])
def test_regions_cover_every_byte(raw: bytes) -> None:
    regions = view(raw).regions()
    assert sum(r["length"] for r in regions) == len(raw)
    assert all(a["offset"] + a["length"] == b["offset"] for a, b in zip(regions, regions[1:]))
    assert view(raw).coverage()["fraction"] == 1.0


def test_constant_payloads_are_data_regions(conv: Tosa) -> None:
    data = [r for r in conv.regions() if r["kind"] == "data"]
    assert sorted(r["length"] for r in data) == [12, 100]


@pytest.mark.skipif(not __import__("os").environ.get("TOSA_SAMPLE_DIR"), reason="set TOSA_SAMPLE_DIR to public .tosa/.json files")
def test_public_samples() -> None:
    import os

    paths = sorted(p for p in Path(os.environ["TOSA_SAMPLE_DIR"]).iterdir() if p.suffix in (".tosa", ".json"))
    assert paths
    for path in paths:
        v = Tosa().open_fpath(str(path))
        assert v.errors == [], path
        assert all(len(t.data) == t.nbytes for t in v.tensors() if t.has_data and t.nbytes is not None), path
        assert v.coverage()["fraction"] > 0.99, path
