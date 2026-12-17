"""Samsung .nnc: identification, regions, tensors, graph, provenance, hostile and truncated input.

Layout and evidence: docs/formats/FORMAT-nnc.md. Fixtures are synthetic (fixtures_nnc.py). The vendor files
are not in the repository: fetch them with tests/labs/nnc/fetch_samples.sh and set NNC_VENDOR_DIR.
"""

from __future__ import annotations

import io
import json
import os
import struct
from pathlib import Path

import pytest
from fixtures_nnc import CDATA, ISA, WEIGHT, ennc, ncp, nnc3
from fixtures_tflite import tiny_tflite
from test_scan import probe_all

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.nnc import meta
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.lib.identify import ProbeInput
from thirdparty.pparse.view.nnc import NNC

LABS = Path(__file__).resolve().parent.parent / "labs" / "nnc"
VENDOR = os.environ.get("NNC_VENDOR_DIR")

CASES = {"ennc-v27": lambda: ennc(27), "nnc3-v28": lambda: nnc3(28), "nnc3-v29": lambda: nnc3(29)}


def view(data: bytes, name: str = "m.nnc") -> NNC:
    return NNC().from_bytesio(io.BytesIO(data), fname=name)


def assert_tiles(v: NNC, size: int) -> None:
    cursor = 0
    for region in v.regions():
        assert region["offset"] == cursor and region["length"] > 0
        cursor += region["length"]
    assert cursor == size


def region_bytes(v: NNC, name: str) -> bytes:
    region = next(r for r in v.regions() if r["name"] == name)
    return v.read_range(region["offset"], region["length"])


# ----- identification -----


@pytest.mark.parametrize("name", sorted(CASES))
def test_probe(name: str) -> None:
    data = CASES[name]()
    assert probe_all("m.nnc", data) == {"nnc": Rank.STRUCTURE}
    assert probe_all("m.bin", data) == {"nnc": Rank.STRUCTURE}
    sample = ProbeInput("m", "m", len(data), data[: 1 << 16])
    match = pparse.default_registry().info("thirdparty.pparse.lazy.nnc").run_probe(sample)
    assert match is not None and "version" in match.reason.lower()


def test_probe_weak_signals_and_other_formats() -> None:
    assert probe_all("m.bin", nnc3()[:64]) == {"nnc": Rank.MAGIC}
    assert probe_all("m.nnc", b"\x00\x04\x02\x00" * 4)["nnc"] == Rank.EXTENSION
    assert "nnc" not in probe_all("m.tflite", tiny_tflite())


@pytest.mark.parametrize("path", sorted((LABS / "mpeg").glob("*.nnc")), ids=lambda p: p.stem)
def test_mpeg_streams_match_by_name_only(path: Path) -> None:
    assert probe_all(path.name, path.read_bytes()).get("nnc") == Rank.EXTENSION


# ----- layout, tensors, graph, provenance -----


@pytest.mark.parametrize("name", sorted(CASES))
def test_parse(name: str) -> None:
    data = CASES[name]()
    v = view(data)
    assert v.errors == [] and v.problems() == [] and v.check_graph() == []
    assert_tiles(v, len(data))
    assert region_bytes(v, "isa[0]") == ISA
    assert region_bytes(v, "weight[0]") == WEIGHT
    assert region_bytes(v, "cdata[0]") == CDATA
    assert {r["kind"] for r in v.regions()} == {"structure", "opaque", "padding"}

    (sg,) = v.subgraphs()
    assert [t.name for t in sg.tensors] == ["input_0", "input_half", "output_half", "output_0", "NPU_BINARY"]
    assert [t.type_name for t in sg.tensors] == ["FLOAT32", "FLOAT16", "FLOAT16", "FLOAT32", "UINT8"]
    assert [op.op_type for op in sg.operators] == ["CAST", "ENN_NPU", "CAST"]
    assert [op.target_hw for op in sg.operators] == [1, 4, 1]
    assert sg.operators[0].options["out_data_type"] == "FLOAT16"
    assert (sg.inputs, sg.outputs) == ([0], [3])
    edges = {e["tensor"]: e for e in v.graph()["subgraphs"][0]["edges"]}
    assert edges[1]["source"] == {"node": 0} and edges[1]["consumers"] == [1]

    constant = sg.tensors[4]
    assert constant.get_data_bytes()[:4] == struct.pack("<I", meta.NCP_MAGIC)
    assert not constant.as_dict()["length_mismatch"]

    md = v.metadata()
    assert md["ncp_model_name"] == "tiny" and md["signature_keys"] == ["Ev0.0.0@Lv0.0.0@Root"]
    assert md["graph_names"] == ["tiny_simplify"]
    assert md["npu"]["binary_name"] == "tiny_npu" and md["npu"]["encrypted"] == []
    assert md["npu"]["info"]["NPUC_VERSION"] == "v0.0.test" and md["npu"]["info"]["SOC_TYPE"] == "Root"
    assert md["ncp_build"] == ["CDI:test"] * len(meta.NCP_LAYOUTS[md["ncp_version"]].build_strings)


def test_wrapper_sections_are_child_extractions() -> None:
    v = view(nnc3(29))
    names = [c.name().rsplit("/", 1)[-1] for c in v._extraction.children()]
    assert names == ["model.ennc", "npu_binary.ncp", "weight_binary.bin", "bias_binary.bin"]


def test_deferred_inline_ncp_stays_unloaded() -> None:
    blob = ncp(27) + bytes(100_000)
    v = view(ennc(27, payload=blob))
    assert v.errors == [] and v.problems() == []
    buffer = v._buffers()[1].value
    assert buffer["data"]._value is pparse.UNLOADED_VALUE
    assert v.tensor("NPU_BINARY").get_data_bytes() == blob


def test_encrypted_strings_are_marked_and_left_alone() -> None:
    npu = view(nnc3(28, encrypted=True)).metadata()["npu"]
    assert npu["encrypted"] == ["COMPILED_COMMAND", "NAME"]
    assert npu["info"]["COMPILED_COMMAND"] == "00ff17"


def test_unknown_ncp_version_stays_opaque() -> None:
    blob = bytearray(ncp(28))
    struct.pack_into("<I", blob, 4, 31)
    data = nnc3(28, payload=bytes(blob))
    v = view(data)
    assert v.errors == [] and v.problems() == ["NCP version 31 is unknown"]
    assert_tiles(v, len(data))
    assert next(r for r in v.regions() if r["name"] == "ncp_unparsed")["length"] == len(blob) - 20


@pytest.mark.parametrize("name", sorted(CASES))
def test_nested_file_parses_like_a_top_level_one(name: str) -> None:
    data = CASES[name]()
    outer = pparse.BytesExtraction(
        name="outer.bin", reader=pparse.BytesIoData(io.BytesIO(b"J" * 13 + data + b"T" * 40)).open()
    )
    inner = pparse.BytesExtraction.child_of(outer, "inner.nnc", pparse.Range(outer.data().open(13), len(data)))
    nested = NNC(extraction=inner)
    factory = pparse.default_registry().parser(NNC.PARSER_MODULE)
    factory()(inner, "nnc").new_result_root().load()
    top = view(data)
    assert nested.regions() == top.regions() and nested.problems() == []
    assert nested.graph() == top.graph()
    for t in ("NPU_BINARY", "input_0"):
        assert nested.tensor(t).as_dict() == top.tensor(t).as_dict()
    assert nested.tensor("NPU_BINARY").get_data_bytes() == top.tensor("NPU_BINARY").get_data_bytes()
    assert nested.metadata() == top.metadata()


# ----- truncated and hostile input -----


@pytest.mark.parametrize("name", sorted(CASES))
def test_truncated_input_keeps_a_partial_tree(name: str) -> None:
    data = CASES[name]()
    full = view(data)
    cuts = {1, 8, 40, len(data) - 1}
    cuts |= {r["offset"] + d for r in full.regions() for d in (0, 1)}
    for cut in sorted(c for c in cuts if 0 < c < len(data)):
        v = view(data[:cut])
        # A cut inside trailing zero padding still parses; otherwise more data is wanted.
        assert all(isinstance(e, pparse.EndOfDataException) for e in v.errors), (cut, v.errors)


def patched(data: bytes, at: int, value: int, fmt: str = "<I") -> bytes:
    out = bytearray(data)
    struct.pack_into(fmt, out, at, value)
    return bytes(out)


def test_hostile_wrapper() -> None:
    data = nnc3(29)
    for bad in (patched(data, 0x18, 0xFFFFFFFF), patched(data, 0x08, 0x10), patched(data, 0x10, 2, "<Q")):
        assert isinstance(view(bad).errors[0], pparse.UnsupportedFormatException)
    # A section past the end wants more data; the model is already readable.
    v = view(patched(data, 0x20 + 16, 1 << 60, "<Q"))
    assert isinstance(v.errors[0], pparse.EndOfDataException)
    assert [t.name for t in v.subgraphs()[0].tensors][0] == "input_0"
    # Overlapping sections are reported and the map still has no overlaps.
    first = struct.unpack_from("<Q", data, 0x20 + 8)[0]
    overlap = patched(data, 0x20 + 24 + 8, first, "<Q")
    v = view(overlap)
    assert v.errors == [] and any("overlaps" in p for p in v.problems())
    assert_tiles(v, len(overlap))


@pytest.mark.parametrize(
    "what,expected",
    [("vector-count", "vector"), ("address-index", "address index"), ("isa-extent", "outside its bounds")],
)
def test_hostile_ncp(what: str, expected: str) -> None:
    layout = meta.NCP_LAYOUTS[28]
    blob = ncp(28)
    if what == "vector-count":
        blob = patched(blob, layout.vectors["memory"][1], 0xFFFFFFFF)
    elif what == "address-index":
        blob = ncp(28, address_index=99)
    else:
        group = struct.unpack_from("<I", blob, layout.vectors["group"][0])[0]
        blob = patched(blob, group + layout.group[1], 0xFFFFFFF0)
    data = nnc3(28, payload=blob)
    v = view(data)
    assert v.errors == []
    assert any(expected in p for p in v.problems()), v.problems()
    assert_tiles(v, len(data))


def test_unknown_union_type_keeps_the_rest() -> None:
    v = view(nnc3(28, options_type=200))
    assert v.errors == []
    assert [op.op_type for op in v.subgraphs()[0].operators] == ["CAST", "ENN_NPU", "CAST"]
    assert v.metadata()["npu"] is None


def test_not_an_nnc_file() -> None:
    assert isinstance(view(b"\x00\x04\x02\x00" * 8).errors[0], pparse.UnsupportedFormatException)


# ----- vendor files (optional) -----


@pytest.mark.skipif(not VENDOR, reason="NNC_VENDOR_DIR is not set")
@pytest.mark.parametrize("name", sorted(json.loads((LABS / "graphs.json").read_text())))
def test_vendor_file_matches_the_oracles(name: str) -> None:
    path = Path(VENDOR or ".") / name
    if not path.exists():
        pytest.skip(f"{name} not fetched")
    regions = json.loads((LABS / "regions.json").read_text())[name]["regions"]
    expected = json.loads((LABS / "graphs.json").read_text())[name]
    assert probe_all(name, path.read_bytes()) == {"nnc": Rank.STRUCTURE}
    v = NNC().open_fpath(str(path))
    assert v.errors == [] and v.problems() == [] and v.check_graph() == []
    assert_tiles(v, path.stat().st_size)
    named = [[r["name"], r["offset"], r["length"]] for r in v.regions() if r["kind"] in ("structure", "opaque")]
    assert named == sorted((r for r in regions if r[2]), key=lambda r: (r[1], r[2]))
    (sg,) = v.subgraphs()

    def ref(i: int) -> list:
        return [sg.tensors[i].name, sg.tensors[i].type_name, sg.tensors[i].get_shape()]

    assert {
        "version": v.version, "graph": sg.name, "tensors": len(sg.tensors),
        "ops": [op.op_type for op in sg.operators],
        "inputs": [ref(i) for i in sg.inputs], "outputs": [ref(i) for i in sg.outputs],
        "constants": [ref(t.index) for t in sg.tensors if t.buffer_index],
    } == expected
    info = v.metadata()["npu"]["info"]
    assert info["NPUC_VERSION"] and info["SOC_TYPE"]
