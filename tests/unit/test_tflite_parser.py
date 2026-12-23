"""TFLite: identification, tensors, graph, provenance, file map, hostile and truncated input, oracle.

Layout and evidence: docs/formats/FORMAT-tflite.md. The fixture is built with the standard library
(fixtures_tflite.py); real samples are optional (tests/labs/tflite/README.md).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
from fixtures_tflite import EXTERNAL_BYTES, FB, ZIP_MEMBERS, opcode_table, operator_table, subgraph_table, tables, tiny_tflite, u32
from test_scan import probe_all

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import tflite_version
from thirdparty.pparse.lazy.flatbuffers.meta import FlatbuffersSchema
from thirdparty.pparse.lazy.flatbuffers.state import FlatbuffersParsingBlob
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.view.tflite import TENSOR_TYPES, TFLite, _Schema

LABS = Path(__file__).resolve().parent.parent / "labs" / "tflite"


def view(data: bytes, name: str = "m.tflite") -> TFLite:
    return TFLite().from_bytesio(io.BytesIO(data), fname=name)


@pytest.fixture(scope="module")
def tiny() -> TFLite:
    v = view(tiny_tflite())
    assert v.errors == []
    return v


# ----- identification -----


def test_probe_reports_the_version_and_ranks() -> None:
    data = tiny_tflite()
    assert tflite_version(data[:4096]) == 3
    assert probe_all("m.tflite", data)["flatbuffers"] == Rank.STRUCTURE
    # The identifier alone is enough, with or without the name.
    assert probe_all("m.bin", data)["flatbuffers"] == Rank.STRUCTURE


def test_probe_reason_names_the_version() -> None:
    registry = pparse.default_registry()
    from thirdparty.pparse.lib.container import sample_reader

    data = tiny_tflite()
    sample = sample_reader("m.tflite", "m.tflite", pparse.BytesIoData(io.BytesIO(data)).open(), len(data), 1 << 16, 1 << 16)
    match = registry.info("thirdparty.pparse.lazy.flatbuffers").run_probe(sample)
    assert match is not None and "Model.version 3" in match.reason


def test_probe_without_the_identifier() -> None:
    data = bytearray(tiny_tflite())
    data[4:8] = b"\0\0\0\0"
    # Version 3 and a TFLite name: a plausible model whose identifier was dropped.
    for name in ("m.tflite", "m.lite", "m.tfl"):
        assert probe_all(name, bytes(data))["flatbuffers"] == Rank.MAGIC
    assert "flatbuffers" not in probe_all("m.bin", bytes(data))
    # Another version, or no vtable in the head: only the .tflite name counts, and never the others.
    assert probe_all("m.tflite", bytes(8) + bytes(64))["flatbuffers"] == Rank.EXTENSION
    assert "flatbuffers" not in probe_all("m.lite", bytes(8) + bytes(64))
    assert "flatbuffers" not in probe_all("m.tfl", b"\x01\x02")


def test_tflite_version_is_none_on_garbage() -> None:
    assert tflite_version(b"") is None
    assert tflite_version(b"\xff\xff\xff\xff" + b"TFL3" + bytes(16)) is None
    assert tflite_version(bytes(4) + b"TFL3" + bytes(16)) is None


# ----- tensors -----


def test_every_schema_tensor_type_has_a_dtype_entry() -> None:
    """A refreshed schema that adds a TensorType must be given a dtype (or an explicit opaque entry) here."""
    assert set(_Schema.get().enums["tflite.TensorType"].values()) == set(TENSOR_TYPES)


def test_tensors_of_every_subgraph(tiny: TFLite) -> None:
    assert [sg.name for sg in tiny.subgraphs()] == ["main", "then", "else"]
    main = tiny.subgraphs()[0]
    by_name = {t.name: t for t in main.tensors}
    assert [t.name for t in main.tensors] == ["cond", "x", "w", "y", "q", "n4", "z"]
    assert by_name["cond"].get_type() == "BOOL" and by_name["cond"].nbytes == 1
    assert by_name["x"].get_type() == "F32" and by_name["x"].type_id == 0  # the default type is absent in the file
    assert by_name["x"].get_shape() == [1, 4] and by_name["x"].nbytes == 16
    assert by_name["q"].get_type() == "I8"
    assert by_name["n4"].get_type() == "I4" and by_name["n4"].elem_count == 3 and by_name["n4"].nbytes == 2
    assert [t.name for t in tiny.subgraphs()[1].tensors] == ["a", "b"]


def test_per_channel_quantization(tiny: TFLite) -> None:
    q = tiny.subgraphs()[0].tensors[4].quantization
    assert q is not None
    assert q.scale == [0.5, 0.25] and q.zero_point == [0, 1] and q.quantized_dimension == 0
    assert tiny.subgraphs()[0].tensors[1].quantization is None


def test_inline_and_external_data(tiny: TFLite) -> None:
    w = tiny.tensor("w")
    ref = w.data_ref()
    assert ref["kind"] == "inline" and ref["length"] == 16
    assert struct.unpack("<4f", bytes(w.get_data_bytes())) == (1.0, 2.0, 3.0, 4.0)
    assert w.as_numpy().tolist() == [[1.0, 2.0, 3.0, 4.0]]
    # The location read from the table is the location of the bytes in the file.
    raw = tiny_tflite()
    assert raw[ref["offset"] : ref["offset"] + 16] == bytes(w.get_data_bytes())
    ext = tiny.subgraphs()[0].tensors[5].data_ref()
    assert ext["kind"] == "external-offset" and ext["length"] == len(EXTERNAL_BYTES)
    assert bytes(tiny.subgraphs()[0].tensors[5].get_data_bytes()) == EXTERNAL_BYTES
    assert tiny.subgraphs()[0].tensors[1].data_ref()["kind"] == "none"  # buffer 0: activations


def test_external_data_outside_the_file_is_an_error_not_a_guess() -> None:
    data = tiny_tflite(external=True, appended_zip=False)
    v = view(data[:-8])  # cut inside the external bytes
    t = v.subgraphs()[0].tensors[5]
    with pytest.raises(pparse.EndOfDataException):
        t.get_data_bytes()


# ----- graph -----


def test_operators_and_attributes(tiny: TFLite) -> None:
    ops = tiny.subgraphs()[0].operators
    assert [o.op_type for o in ops] == ["ADD", "IF"]
    assert ops[0].options_type == "AddOptions" and ops[0].options == {"fused_activation_function": "RELU"}
    assert ops[1].inputs == [0, 3] and ops[1].outputs == [6]
    assert [o.op_type for o in tiny.subgraphs()[1].operators] == ["MyOp"]  # CUSTOM shows its custom_code
    assert tiny.subgraphs()[1].operators[0].custom_options == b"\x01\x02"
    # The second options union (``builtin_options_2``) and a signed 64-bit field.
    op2 = tiny.subgraphs()[2].operators[0]
    assert op2.options_type == "StablehloConcatenateOptions" and op2.options == {"dimension": -2}


def test_subgraph_references_and_edges(tiny: TFLite) -> None:
    graph = tiny.graph()
    assert graph["format"] == "tflite" and len(graph["subgraphs"]) == 3
    node = graph["subgraphs"][0]["nodes"][1]
    assert node["subgraphs"] == [{"role": "then", "subgraph": 1}, {"role": "else", "subgraph": 2}]
    edges = {e["tensor"]: e for e in graph["subgraphs"][0]["edges"]}
    assert edges[3]["source"] == {"node": 0} and edges[3]["consumers"] == [1]
    assert edges[1]["source"] == {"graph_input": True} and edges[1]["consumers"] == [0]
    assert edges[2]["source"] == {"constant_or_variable": True}
    assert edges[6]["graph_output"] is True
    assert json.dumps(graph)  # the Graph export is plain JSON


def test_graph_is_consistent_and_a_bad_reference_is_found(tiny: TFLite) -> None:
    assert tiny.check_graph() == []
    bad = view(tiny_tflite(bad_subgraph_ref=True))
    assert any("subgraph 9 out of range" in p for p in bad.check_graph())


def test_signature_and_provenance(tiny: TFLite) -> None:
    assert tiny.signatures() == [{"key": "serving_default", "subgraph": 0, "inputs": {"x": 1}, "outputs": {"z": 6}}]
    meta = tiny.metadata()
    assert meta["version"] == 3 and meta["description"] == "pparse tiny"
    assert meta["entries"]["min_runtime_version"]["text"] == "1.5.0"
    assert [c["name"] for c in meta["operator_codes"]] == ["ADD", "MyOp", "IF"]


# ----- file map -----


def test_file_map_tiles_the_file_and_names_the_tail(tiny: TFLite) -> None:
    data = tiny_tflite()
    regions = tiny.file_map()
    pos = 0
    for r in regions:
        assert r["offset"] == pos, r
        pos += r["length"]
    assert pos == len(data)
    kinds = {r["kind"]: r for r in regions if r["kind"] in ("external", "embedded")}
    assert kinds["external"]["length"] == len(EXTERNAL_BYTES)
    assert kinds["embedded"]["format"] == "zip" and kinds["embedded"]["offset"] == kinds["external"]["offset"] + 16
    assert tiny.coverage()["fraction"] == 1.0


def test_appended_zip_has_file_absolute_offsets_and_parses(tiny: TFLite) -> None:
    info = tiny.appended_zip()
    data = tiny_tflite()
    assert info is not None and info["entries"] == len(ZIP_MEMBERS)
    assert data[info["offset"] : info["offset"] + 4] == b"PK\x03\x04"
    assert info["offset"] + info["length"] == len(data)
    zip_view = tiny.zip_view()
    assert zip_view is not None and zip_view.errors == []


def test_a_hole_between_known_regions_is_padding_or_opaque() -> None:
    from fixtures_tflite import with_appended_zip

    base = tiny_tflite(external=True, appended_zip=False)
    for gap, kind in ((bytes(16), "padding"), (b"\x01\x02\x03", "opaque")):
        v = view(with_appended_zip(base + gap, ZIP_MEMBERS))
        holes = [r for r in v.file_map() if r["kind"] in ("padding", "opaque")]
        # Inside the flatbuffer, the holes are alignment between objects (zero fill); the gap after it is named.
        assert all(r["kind"] == "padding" and r["fill"] == 0 for r in holes if r["offset"] < len(base))
        assert [(r["kind"], r["offset"], r["length"]) for r in holes if r["offset"] >= len(base)] == [(kind, len(base), len(gap))]
        assert v.appended_zip()["offset"] == len(base) + len(gap)
    # A flatbuffer has no end marker, but every object's extent is known: bytes after the last one are a hole.
    plain = tiny_tflite(external=False, appended_zip=False)
    assert view(plain + bytes(32)).file_map()[-1] == {
        "kind": "padding", "name": "padding", "offset": len(plain), "length": 32, "fill": 0, "evidence": "E3"
    }


def test_no_zip_and_a_lookalike_eocd_are_not_reported() -> None:
    plain = tiny_tflite(external=False, appended_zip=False)
    assert view(plain).appended_zip() is None
    fake = plain + b"PK\x05\x06" + bytes(18)  # EOCD with no entries
    assert view(fake).appended_zip() is None


# ----- hostile and truncated input -----


def _patched(offset_of: bytes, value: bytes, nth: int = 0) -> bytes:
    data = bytearray(tiny_tflite())
    at = -1
    for _ in range(nth + 1):
        at = data.index(offset_of, at + 1)
    data[at : at + len(value)] = value
    return bytes(data)


def test_huge_vector_counts_finish_quickly_with_a_partial_tree() -> None:
    data = bytearray(tiny_tflite())
    base = view(bytes(data))
    sg_vec = base._model()["subgraphs"].tell()  # the vector of subgraph tables: u32 count first
    data[sg_vec : sg_vec + 4] = struct.pack("<I", 0xFFFFFFF0)
    v = view(bytes(data))  # must neither hang nor allocate by count
    assert v.errors, "the impossible count is reported"
    # Same for a vector of scalars (a tensor shape).
    data = bytearray(tiny_tflite())
    shape = base.subgraphs()[0].tensors[1]._entry["shape"].tell()
    data[shape : shape + 4] = struct.pack("<I", 0x7FFFFFFF)
    assert view(bytes(data)).errors


def test_a_table_pointing_at_itself_does_not_hang() -> None:
    data = bytearray(tiny_tflite())
    root = struct.unpack_from("<I", data, 0)[0]
    # Every uoffset of the root table points back at the table's own first field.
    vt = root - struct.unpack_from("<i", data, root)[0]
    for slot in range(1, 4):
        off = struct.unpack_from("<H", data, vt + 4 + 2 * slot)[0]
        if off:
            struct.pack_into("<I", data, root + off, 0)
    v = view(bytes(data))  # bounded: the load finishes, errors or not
    assert isinstance(v.errors, list)


@pytest.mark.parametrize("cut", [0, 4, 8, 20, 100, 500, 1000, 1344, 1700, 1800])
def test_truncated_files_give_partial_results_without_raising(cut: int) -> None:
    v = view(tiny_tflite()[:cut])
    assert isinstance(v.errors, list)


def test_absent_fields_take_the_schema_defaults() -> None:
    from fixtures_tflite import FB, u32

    data = FB().build({0: u32(3)})
    v = view(data)
    assert v.errors == [] and v.version == 3 and v.subgraphs() == [] and v.operator_codes() == []


# ----- audit and the older API -----


def test_legacy_tensor_api_still_answers(tiny: TFLite) -> None:
    assert tiny.tensor_names() == ["cond", "x", "w", "y", "q", "n4", "z"]
    assert tiny.tensor("x").get_shape() == [1, 4]


# ----- real samples (optional) -----


def _sample_dirs() -> list[Path]:
    dirs = [Path(p) for p in os.environ.get("PPARSE_TFLITE_SAMPLES", "").split(os.pathsep) if p]
    root = Path(__file__).resolve().parent.parent / "data" / "models"
    return dirs + [root]


def _find(oracle: Dict[str, Any]) -> Optional[Path]:
    for base in _sample_dirs():
        if not base.exists():
            continue
        for path in base.rglob("*.tflite"):
            if path.stat().st_size == oracle["size"] and hashlib.sha256(path.read_bytes()).hexdigest() == oracle["sha256"]:
                return path
    return None


ORACLES = sorted(LABS.glob("*.oracle.json"))


@pytest.mark.parametrize("oracle_path", ORACLES, ids=lambda p: p.name.split(".")[0])
def test_oracle(oracle_path: Path) -> None:
    oracle = json.loads(oracle_path.read_text())
    path = _find(oracle)
    if path is None:
        pytest.skip(f"{oracle['name']} not available (set PPARSE_TFLITE_SAMPLES)")
    v = TFLite().open_fpath(str(path))
    assert v.errors == []
    assert v.version == oracle["version"] and v.description == oracle["description"]
    assert list(v.metadata()["entries"]) == oracle["metadata"]
    assert len(v._buffers()) == oracle["n_buffers"]
    assert len(v.subgraphs()) == len(oracle["subgraphs"])
    for sg, osg in zip(v.subgraphs(), oracle["subgraphs"]):
        assert sg.inputs == osg["inputs"] and sg.outputs == osg["outputs"]
        assert len(sg.tensors) == len(osg["tensors"])
        for t, ot in zip(sg.tensors, osg["tensors"]):
            assert (t.name, t.type_name, t.get_shape(), t.buffer_index) == (ot["name"], ot["type"], ot["shape"], ot["buffer"])
            data = t.get_data_bytes() if t.data_ref()["kind"] != "none" else b""
            assert len(data) == ot["nbytes"]
            if ot["sha256"]:
                assert hashlib.sha256(bytes(data)).hexdigest() == ot["sha256"]
            if ot["quantization"] and "scale" in ot["quantization"]:
                assert t.quantization is not None
                assert t.quantization.zero_point == ot["quantization"].get("zero_point", [])
        assert len(sg.operators) == len(osg["operators"])
        for op, oop in zip(sg.operators, osg["operators"]):
            assert (op.opcode_index, op.inputs, op.outputs) == (oop["opcode_index"], oop["inputs"], oop["outputs"])
            assert op.options_type == oop["options_type"]
    assert [c["name"] for c in v.metadata()["operator_codes"]]  # every code resolves to a name
    assert v.check_graph() == []
    regions = v.file_map()
    assert sum(r["length"] for r in regions) == oracle["size"]


@pytest.mark.parametrize("utype", [0, 200])
def test_unknown_or_none_union_type_is_kept_raw(utype: int) -> None:
    member = {"union_type": {"base_type": "Obj", "index": 0}, "value": 7}
    # Looked up by value, not by position, so an enum with holes works.
    assert FlatbuffersSchema.union_member({"values": [{"value": 0}, member]}, 7) is member
    assert FlatbuffersSchema.union_member({"values": [{"value": 0}, member]}, 1) is None

    model: Dict[int, Any] = {
        0: u32(3),
        2: tables([subgraph_table("g", [], [], [], [operator_table(0, [], [], options=(utype, {}))])]),
        1: tables([opcode_table(0)]),
    }
    v = view(FB().build(model))
    assert v.errors == []
    op = v.subgraphs()[0].operators[0]
    assert op.options_type is None and op.options == {}


def test_inline_offsets_of_a_nested_model() -> None:
    """Buffer locations stay relative to the model when it sits inside a larger file (yannt-r28)."""
    data = tiny_tflite()
    outer = pparse.BytesIoData(bytes_io=io.BytesIO(b"\xee" * 13 + data + b"\xee" * 7))
    nested = TFLite()
    extraction = pparse.BytesExtraction(name="m.tflite", reader=pparse.Range(outer.open(13), len(data)))
    factory = pparse.default_registry().parser(nested.PARSER_MODULE)
    factory(**nested.parser_options("m.tflite"))(extraction, nested.RESULT_KEY).new_result_root().load()
    nested._extraction = extraction
    nested._after_load()
    plain = TFLite().from_bytesio(io.BytesIO(data), "m.tflite")
    assert nested.tensor("w").data_ref() == plain.tensor("w").data_ref()
    assert nested.file_map() == plain.file_map()


# ----- per-object extents (yannt-t9l) -----


def _extents_of(v: TFLite) -> list[dict]:
    from thirdparty.pparse.lazy.flatbuffers.state import extents

    return extents(v.root_node())


def test_object_extents_tile_the_flatbuffer_with_only_alignment_between() -> None:
    data = tiny_tflite(external=False, appended_zip=False)
    found = _extents_of(view(data))
    kinds = {e["kind"] for e in found}
    assert kinds == {"root offset", "vtable", "table", "string", "vector"}
    assert found[0] == {"kind": "root offset", "offset": 0, "length": 4}
    end = 0
    for extent in found:
        assert extent["offset"] >= end, extent  # no two objects share a byte
        hole = data[end : extent["offset"]]
        assert not hole.strip(b"\0") or (end, hole) == (4, b"TFL3"), (end, hole)
        end = extent["offset"] + extent["length"]
    assert end == len(data)


def test_strings_include_their_terminator_and_tables_end_at_their_last_field() -> None:
    data = tiny_tflite(external=False, appended_zip=False)
    for extent in _extents_of(view(data)):
        start, length = extent["offset"], extent["length"]
        if extent["kind"] == "string":
            assert struct.unpack_from("<I", data, start)[0] == length - 5 and data[start + length - 1] == 0
        if extent["kind"] == "table":
            vtable = start - struct.unpack_from("<i", data, start)[0]
            assert 4 <= length <= struct.unpack_from("<H", data, vtable + 2)[0]


def test_large_byte_vectors_stay_unloaded_and_keep_their_extent() -> None:
    class Deferring(TFLite):
        def parser_options(self, fname: str) -> dict:
            return dict(super().parser_options(fname), defer_bytes=4)

    data = tiny_tflite(external=False, appended_zip=False)
    deferring = Deferring().from_bytesio(io.BytesIO(data), fname="m.tflite")
    found = _extents_of(deferring)
    assert found == _extents_of(view(data))
    assert any(isinstance(n.ctx().state(), FlatbuffersParsingBlob) for n in _all_nodes(deferring.root_node()))


def _all_nodes(root: pparse.Node) -> list:
    out, pending = [], [root]
    while pending:
        node = pending.pop()
        out.append(node)
        value = node._value
        children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else (value,)
        pending.extend(child for child in children if isinstance(child, pparse.Node))
    return out


def test_extents_survive_save_and_restore() -> None:
    v = view(tiny_tflite(external=False, appended_zip=False))
    expected = _extents_of(v)
    restored = pparse.load_xml(pparse.save_xml_string(v._extraction, fidelity="resume").encode())
    from thirdparty.pparse.lazy.flatbuffers.state import extents

    assert extents(restored.results()[v.RESULT_KEY]) == expected


def test_file_map_names_alignment_between_objects_as_padding(tiny: TFLite) -> None:
    regions = tiny.file_map()
    inner = [r for r in regions if r["kind"] == "padding" and r["offset"] < 1000]
    assert inner and all(r["length"] < 16 and r["fill"] == 0 for r in inner)
    assert {r["name"] for r in regions if r["kind"] == "structure"} == {"root offset + file identifier", "flatbuffers objects"}
