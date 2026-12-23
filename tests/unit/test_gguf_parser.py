"""GGUF parser tests: fixture writer cases, hostile input, truncation and resume, lab samples, real samples.

Real samples are skipped when absent: set ``PPARSE_GGUF_SAMPLES`` to a directory holding the files listed in
docs/formats/FORMAT-gguf.md. The generated lab samples (``tests/labs/gguf/samples``) are in git.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pytest
from fixtures_gguf import ARRAY, BOOL, F32, F64, I8, I16, I32, I64, STRING, U8, U16, U32, U64, encode_kv, gguf_bytes, tensor
from pparse_fixtures import XML_DOC, bytes_extraction, file_extraction, om_bytes, parse_with, safetensors_bytes, unwrap, zip_bytes
from test_xml_parsers import roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.pparse_gguf import register_pparse_gguf
from thirdparty.pparse.lazy.gguf import MODULE, configure_pparser, probe, shard_sets
from thirdparty.pparse.lazy.gguf import meta
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.gguf import Gguf

LABS = Path(__file__).resolve().parent.parent / "labs" / "gguf"
SAMPLES = LABS / "samples"
REAL = os.environ.get("PPARSE_GGUF_SAMPLES")


def parse(data: bytes, name: str = "m.gguf") -> Tuple[Any, pparse.Node]:
    extraction = bytes_extraction(data, name)
    return extraction, parse_with(MODULE, extraction, "gguf")


def view(data: bytes) -> Gguf:
    return Gguf(tolerant=False).from_bytesio(io.BytesIO(data))


def snap(root: pparse.Node) -> Any:
    """The root value with plain values everywhere; tensor data nodes are left out (they stay unloaded)."""
    value = dict(root._value)
    value["tensors"] = [{k: v for k, v in t.items() if k != "data"} for t in value.get("tensors", [])]
    return unwrap(value)


def rich() -> bytes:
    """Every value type, nested and empty arrays, big scalar array, three tensors."""
    big = (U8, [i % 251 for i in range(70000)])
    kvs = [
        ("general.architecture", STRING, "llama"), ("t.u8", U8, 7), ("t.i8", I8, -7), ("t.u16", U16, 700),
        ("t.i16", I16, -700), ("t.u32", U32, 70000), ("t.i32", I32, -70000), ("t.f32", F32, 1.5),
        ("t.bool", BOOL, True), ("t.str", STRING, "hello"), ("t.empty", STRING, ""), ("t.u64", U64, 1 << 40),
        ("t.i64", I64, -(1 << 40)), ("t.f64", F64, 2.25), ("t.arr_i32", ARRAY, (I32, [1, 2, 3])),
        ("t.arr_empty", ARRAY, (U8, [])), ("t.arr_str", ARRAY, (STRING, ["a", "", "ccc"])),
        ("t.arr_nested", ARRAY, (ARRAY, [(U16, [1, 2]), (STRING, ["x"]), (U8, [])])),
        ("t.big", ARRAY, big),
    ]  # fmt: skip
    tensors = [tensor("a", [3, 2]), tensor("b", [5], 1), tensor("c", [4], 26)]
    return gguf_bytes(kvs, tensors)


RICH = rich()


# ----- probe -----


def sample(data: bytes, size: Optional[int] = None, name: str = "x.bin") -> ProbeInput:
    return ProbeInput(name, name, len(data) if size is None else size, data[:65536])


@pytest.mark.parametrize("version,endian", [(1, "<"), (2, "<"), (3, "<"), (3, ">"), (2, ">")])
def test_probe_versions(version: int, endian: str) -> None:
    data = gguf_bytes(version=version, endian=endian, tensors=[tensor("a", [4])])
    match = probe(sample(data))
    assert match is not None and match.rank == Rank.STRUCTURE
    assert f"v{version}" in match.reason and (">" not in endian or "big-endian" in match.reason)


def test_probe_weak_and_negative() -> None:
    data = gguf_bytes()
    assert probe(sample(b"GGUF\x09\x00\x00\x00" + data[8:])).rank == Rank.MAGIC  # unknown version
    assert probe(sample(b"GGUF\x00\x00\x00\x01" + data[8:])).rank == Rank.MAGIC  # v1 cannot be big-endian
    assert probe(sample(b"GGUF")).rank == Rank.MAGIC
    huge = data[:8] + struct.pack("<QQ", 1 << 60, 1) + data[24:]
    assert probe(sample(huge)).rank == Rank.MAGIC  # counts exceed the size
    assert probe(sample(huge, size=None)) is not None
    assert probe(ProbeInput("m.gguf", "m.gguf", 0, b"")).rank == Rank.EXTENSION
    assert probe(sample(b"GGML" + data[4:])) is None


def test_probe_no_false_positives() -> None:
    docs = [safetensors_bytes({"x": (3,)}), om_bytes(), zip_bytes({"a": b"hello"}), XML_DOC if isinstance(XML_DOC, bytes) else XML_DOC.encode(), b"{}", b""]
    assert [probe(sample(d, name="x.bin")) for d in docs] == [None] * len(docs)
    registry = pparse.default_registry()
    assert MODULE in registry.parsers()
    parser = configure_pparser()
    assert parser.match_magic(bytes_extraction(gguf_bytes()).data().open()) is True
    assert parser.match_magic(bytes_extraction(b"GGUF\x07\0\0\0").data().open()) is False
    assert parser.match_extension("a.gguf") and not parser.match_extension("a.bin")


# ----- positive -----


def test_rich_file_parses_and_tiles() -> None:
    _extraction, root = parse(RICH)
    v = root._value
    assert (v["version"], v["endian"], v["tensor_count"], v["metadata_count"]) == (3, "<", 3, 19)
    assert v["alignment"] == 32 and v["tiled"] and v["data_end"] == len(RICH) == v["data_start"] + v["data_size"]
    assert [t["name"] for t in v["tensors"]] == ["a", "b", "c"]
    assert v["tensors"][0]["shape"] == [2, 3] and v["tensors"][0]["nbytes"] == 24
    assert [t["offset"] for t in v["tensors"]] == [0, 32, 64]
    assert [r["kind"] for r in v["regions"] if r["kind"] != "padding"] == ["header", "metadata", "tensor_infos", "tensor", "tensor", "tensor"]
    g = view(RICH)
    assert g.kv("t.arr_nested") == [[1, 2], ["x"], []]
    assert g.kv("t.arr_str") == ["a", "", "ccc"] and g.kv("t.arr_empty") == []
    assert g.kv("t.big") == [i % 251 for i in range(70000)]
    assert g.metadata()["t.arr_i32"] == [1, 2, 3] and g.metadata()["t.bool"] is True
    assert g.metadata()["t.f32"] == 1.5 and g.metadata()["t.i64"] == -(1 << 40)
    assert g.coverage() == dict(known=len(RICH) - sum(r["length"] for r in g.regions() if r["kind"] == "padding"), padding=g.coverage()["padding"], opaque=0, size=len(RICH))
    assert g.coverage()["opaque"] == 0
    # data nodes stay unloaded until asked for
    assert all(not t["data"].is_loaded() for t in v["tensors"])
    assert bytes(g.tensor("b").get_data_bytes()) == bytes([2]) * 10


@pytest.mark.parametrize("version,endian", [(1, "<"), (2, "<"), (3, ">")])
def test_versions_and_endianness(version: int, endian: str) -> None:
    kvs = [("general.architecture", STRING, "x"), ("n", U32, 5), ("a", ARRAY, (I32, [1, -2])), ("s", ARRAY, (STRING, ["p", "q"]))]
    data = gguf_bytes(kvs, [tensor("w", [2, 3], 0, data=struct.pack(endian + "6f", *range(6)))], version=version, endian=endian)
    g = view(data)
    assert (g.version(), g.endian()) == (version, endian)
    assert g.kv("a") == [1, -2] and g.kv("s") == ["p", "q"] and g.metadata()["n"] == 5
    t = g.tensor("w")
    assert t.get_shape() == [3, 2] and t.get_type() == "F32"
    assert t.as_numpy().tolist() == [[0, 1], [2, 3], [4, 5]]
    assert g.coverage()["opaque"] == 0
    assert g._value()["version_evidence"] == ("source-only" if version == 1 else "samples")


def test_alignment_and_zero_tensors() -> None:
    data = gguf_bytes([("general.alignment", U32, 64)], [tensor("a", [3]), tensor("b", [3])], alignment=64)
    g = view(data)
    v = g._value()
    assert v["alignment"] == 64 and v["data_start"] % 64 == 0 and v["tiled"] and g.coverage()["opaque"] == 0
    with_pad = view(gguf_bytes(pad_after_infos=True))
    assert with_pad.regions()[-1]["kind"] == "padding" and with_pad.coverage()["opaque"] == 0
    without = view(gguf_bytes(pad_after_infos=False))
    assert [r["kind"] for r in without.regions()] == ["header", "metadata"] and without.coverage()["opaque"] == 0
    assert all(r["verified"] for r in with_pad.verify_padding() if r["kind"] == "padding")


def test_every_listed_ggml_type_has_a_size() -> None:
    ids = sorted(meta.GGML_TYPES)
    assert ids[0] == 0 and ids[-1] == 43 and {4, 5, 31, 32, 33, 36, 37, 38, 44} & set(ids) == set()
    assert meta.GGML_TYPES[9][2] == 36 and meta.GGML_TYPES[19][2] == 50 and meta.GGML_TYPES[21][2] == 110
    specs = [tensor(f"t{i}", [meta.GGML_TYPES[i][1] * 2], i, nbytes=meta.GGML_TYPES[i][2] * 2) for i in ids]
    g = view(gguf_bytes(tensors=specs))
    assert g._value()["tiled"] and [t.nbytes for t in g.tensors()] == [s["nbytes"] for s in specs]
    assert g.tensors()[ids.index(43)].get_type() == "F8_E4M3" and g.tensors()[ids.index(9)].is_quantized()
    with pytest.raises(NotImplementedError):
        g.tensors()[ids.index(2)].as_numpy()


def test_unknown_types_degrade_to_opaque() -> None:
    for unknown in (4, 44, 1000):
        data = gguf_bytes(tensors=[tensor("a", [4]), tensor("u", [64], unknown, nbytes=64), tensor("z", [4])])
        g = view(data)
        info = g._value()["tensors"][1]
        assert info["nbytes"] is None and info["data"] is None and info["type"] == f"UNKNOWN({unknown})"
        assert not g._value()["tiled"] and g._value()["data_end"] is None
        kinds = [r["kind"] for r in g.regions()]
        assert kinds[-1] == "opaque" and g.regions()[-1]["length"] == len(data) - g.regions()[-1]["offset"]
        assert g._value()["tensors"][2]["data"] is not None  # later tensors keep their own data nodes
        assert g.coverage()["opaque"] > 0 and g.tensor("a").get_data_bytes() == bytes([1]) * 16


def test_dims_not_a_multiple_of_the_block() -> None:
    g = view(gguf_bytes(tensors=[tensor("q", [33], 2, nbytes=36)]))
    info = g._value()["tensors"][0]
    assert info["nbytes"] is None and "block size" in info["errors"][0] and not g._value()["tiled"]


def test_trailing_bytes_are_opaque() -> None:
    g = view(gguf_bytes(tensors=[tensor("a", [3])], trailing=b"\x07" * 10))
    last = g.regions()[-1]
    assert (last["kind"], last["name"], last["length"]) == ("opaque", "trailing", 10) and g.coverage()["opaque"] == 10


# ----- hostile input -----


def bad(data: bytes) -> Tuple[Any, pparse.Node]:
    extraction = bytes_extraction(data, "m.gguf")
    parser = configure_pparser()(extraction, "gguf")
    root = parser.new_result_root()
    start = time.time()
    with pytest.raises(pparse.UnsupportedFormatException):
        root.load()
    assert time.time() - start < 1
    return extraction, root


def kv_head(key: bytes, vtype: int) -> bytes:
    return struct.pack("<Q", len(key)) + key + struct.pack("<I", vtype)


def with_kv(raw_kv: bytes) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + raw_kv


@pytest.mark.parametrize("count", [1 << 60, (1 << 64) - 1])
def test_huge_counts(count: int) -> None:
    bad(gguf_bytes(tensor_count=count))
    bad(gguf_bytes(kv_count=count))


@pytest.mark.parametrize("count", [10**9, 5000])
def test_counts_the_file_cannot_hold_end_as_a_truncated_file(count: int) -> None:
    """No node or list is sized from a count: the records that exist are read, then the data runs out."""
    for kwargs in (dict(tensor_count=count), dict(kv_count=count)):
        extraction = bytes_extraction(gguf_bytes([("a", U32, 1)], pad_after_infos=False, **kwargs), "m.gguf")
        root = configure_pparser()(extraction, "gguf").new_result_root()
        start = time.time()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        assert time.time() - start < 1 and root._value["metadata"] == {"a": 1}


def test_bad_magic_and_version() -> None:
    bad(b"GGML" + gguf_bytes()[4:])
    bad(b"GGUF" + struct.pack("<I", 4) + gguf_bytes()[8:])
    bad(b"GGUF" + struct.pack("<I", 0) + gguf_bytes()[8:])
    bad(b"GGUF" + struct.pack(">I", 1) + gguf_bytes()[8:])  # v1 has no big-endian files


@pytest.mark.parametrize(
    "raw",
    [
        kv_head(b"k", 8) + struct.pack("<Q", 1 << 62),  # string length above the limit
        kv_head(b"k", 9) + struct.pack("<IQ", 8, 1 << 31),  # array count above the limit
        kv_head(b"k", 9) + struct.pack("<IQ", 13, 1),  # unknown element type
        kv_head(b"k", 13) + b"\0" * 8,  # unknown value type
        struct.pack("<Q", 1 << 40) + b"kk",  # key length above the limit
    ],
)
def test_hostile_kv(raw: bytes) -> None:
    bad(with_kv(raw))


@pytest.mark.parametrize(
    "raw",
    [
        kv_head(b"k", 8) + struct.pack("<Q", 1000) + b"abc",  # string past the end
        kv_head(b"k", 9) + struct.pack("<IQ", 0, 1 << 29) + b"xx",  # u8 array that cannot fit
        kv_head(b"k", 9) + struct.pack("<IQ", 8, 1 << 29) + b"xx",  # string array that cannot fit
        kv_head(b"k", 9) + struct.pack("<IQ", 9, 1 << 29),  # array of arrays that cannot fit
    ],
)
def test_lengths_past_the_end_look_like_a_truncated_file(raw: bytes) -> None:
    extraction = bytes_extraction(with_kv(raw), "m.gguf")
    root = configure_pparser()(extraction, "gguf").new_result_root()
    start = time.time()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    assert time.time() - start < 1


def test_unknown_value_type_keeps_the_prefix() -> None:
    extraction = bytes_extraction(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + encode_kv("a", U32, 5) + kv_head(b"b", 13) + b"\0" * 8)
    root = configure_pparser()(extraction, "gguf").new_result_root()
    with pytest.raises(pparse.UnsupportedFormatException):
        root.load()
    assert root._value["metadata"] == {"a": 5}


def test_hostile_tensor_infos() -> None:
    def infos(raw: bytes, count: int = 1) -> bytes:
        return b"GGUF" + struct.pack("<IQQ", 3, count, 0) + raw

    bad(infos(struct.pack("<Q", 1) + b"x" + struct.pack("<I", 5) + b"\0" * 64))  # n_dims 5
    bad(infos(struct.pack("<Q", 1 << 50) + b"x"))  # name length
    extraction = bytes_extraction(infos(struct.pack("<Q", 1) + b"x" + struct.pack("<I", 4) + b"\0" * 8), "m.gguf")
    with pytest.raises(pparse.EndOfDataException):  # info past the end: a cut file
        configure_pparser()(extraction, "gguf").new_result_root().load()


def test_huge_and_misplaced_tensors_do_not_crash() -> None:
    huge = view(gguf_bytes(tensors=[tensor("a", [1 << 40, 1 << 40], 0, nbytes=8)]))
    info = huge._value()["tensors"][0]
    assert info["nbytes"] == (1 << 80) * 4 and info["data"] is not None
    assert huge.coverage()["opaque"] >= 0
    past = view(gguf_bytes(tensors=[tensor("a", [3], offset=1 << 40)]))
    assert not past._value()["tiled"] and "running offset" in past._value()["tensors"][0]["errors"][0]
    for offsets in ([0, 64, 32], [0, 0], [0, 96]):  # out of order, overlap, gap
        specs = [tensor(f"t{i}", [3], offset=o) for i, o in enumerate(offsets)]
        g = view(gguf_bytes(tensors=specs))
        assert not g._value()["tiled"] and g.regions()[-1]["kind"] == "opaque"


def test_duplicates_are_recorded_first_wins() -> None:
    g = view(gguf_bytes([("k", U32, 1), ("k", U32, 2)], [tensor("a", [3]), tensor("a", [3])]))
    assert g.metadata()["k"] == 1 and g._value()["duplicate_keys"][0]["key"] == "k"
    assert all("duplicate tensor name" in t.errors for t in g.tensors()) and g.tensor("a").get_shape() == [3]


@pytest.mark.parametrize("kv,expected", [(("general.alignment", U32, 0), 32), (("general.alignment", U32, 48), 32), (("general.alignment", U64, 64), 32)])
def test_bad_alignment_falls_back(kv: Tuple[str, int, int], expected: int) -> None:
    g = view(gguf_bytes([kv], [tensor("a", [3])]))
    assert g._value()["alignment"] == expected and g._value()["alignment_error"]


def test_deeply_nested_arrays_use_no_recursion() -> None:
    depth = 10000
    body = (struct.pack("<IQ", 9, 1) * depth) + struct.pack("<IQ", 0, 0)
    data = with_kv(kv_head(b"deep", 9) + body)
    start = time.time()
    extraction, root = parse(data)
    assert time.time() - start < 5
    g = view(data)
    out = g.kv("deep")
    levels = 0
    while out:
        out = out[0]
        levels += 1
    assert levels == depth - 1 or levels == depth
    assert audit(extraction).ok


# ----- truncation and resume -----


def _full_snapshot(data: bytes) -> Any:
    return snap(parse(data)[1])


def _spliced(data: bytes, cut: int) -> Tuple[pparse.SplicedData, pparse.Node]:
    spliced = pparse.SplicedData(bytes_extraction(data, "m.gguf").data())
    spliced.add(0, cut)
    parser = configure_pparser().from_reader(pparse.Range.open_ended(spliced.open()))
    return spliced, parser.new_result_root()


SMALL = gguf_bytes(
    [("a", U32, 1), ("s", STRING, "hello"), ("n", ARRAY, (ARRAY, [(U8, [1, 2]), (STRING, ["x", "yy"])])),
     ("l", ARRAY, (STRING, ["p", "q", "r"])), ("f", ARRAY, (F32, [1.0, 2.0]))],
    [tensor("a", [3, 2]), tensor("b", [5], 1)],
)


def test_truncation_at_every_byte_resumes_to_the_full_parse() -> None:
    full = _full_snapshot(SMALL)
    full_keys = list(full["metadata"])
    for cut in range(1, len(SMALL)):
        spliced, root = _spliced(SMALL, cut)
        try:
            root.load()
            stopped = False
        except pparse.EndOfDataException:
            stopped = True
        partial = root._value.get("metadata", {})
        assert all(k in full_keys and not isinstance(v, pparse.Node) and full["metadata"][k] == v for k, v in partial.items() if not isinstance(v, pparse.Node)), cut
        if stopped:
            spliced.add(cut, len(SMALL) - cut)
            spliced.finalize()
            root.load()
        assert snap(root) == full, cut


def test_resume_on_the_big_file_at_a_few_cuts() -> None:
    full = _full_snapshot(RICH)
    for cut in (1, 9, 100, 4000, 70500, len(RICH) - 60):
        spliced, root = _spliced(RICH, cut)
        try:
            root.load()
            stopped = False
        except pparse.EndOfDataException:
            stopped = True
        assert stopped == (cut < full["infos_end"]), cut  # tensor data is never needed to finish
        spliced.add(cut, len(RICH) - cut)
        spliced.finalize()
        root.load()
        assert snap(root) == full, cut


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_and_audit(fidelity: str, tmp_path: Path) -> None:
    path = tmp_path / "rich.gguf"
    path.write_bytes(RICH)
    extraction = file_extraction(path)
    parse_with(MODULE, extraction, "gguf")
    first, imported, second = roundtrip(extraction, fidelity=fidelity)
    assert first == second
    assert audit(extraction).ok, str(audit(extraction))
    tensors = pparse.load_xml(first.encode()).results()["gguf"].value["tensors"]
    assert all(not t["data"].is_loaded() for t in tensors)


def test_xml_resume_of_a_partial_parse(tmp_path: Path) -> None:
    full = _full_snapshot(SMALL)
    cut = 120
    path = tmp_path / "partial.gguf"
    path.write_bytes(SMALL[:cut])
    partial = pparse.FileData(path=str(path))
    parser = configure_pparser().from_reader(pparse.Range(partial.open(), partial.length))
    root = parser.new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    xml = pparse.save_xml_string(parser.source(), fidelity="resume")
    path.write_bytes(SMALL)
    imported = pparse.load_xml(xml.encode(), allow_append=True)
    resumed = imported.results()["gguf"]
    resumed.load()
    assert snap(resumed) == full


def test_window_inside_another_extraction() -> None:
    """Alignment and offsets are measured from the GGUF start, not from byte 0 of the outer data."""
    inner = gguf_bytes([("general.alignment", U32, 64)], [tensor("a", [3]), tensor("b", [3])], alignment=64)
    outer = b"#" * 5 + inner + b"tail"
    data = bytes_extraction(outer, "outer").data()
    parser = configure_pparser().from_reader(pparse.Range(data.open(5), len(inner)))
    root = parser.new_result_root()
    root.load()
    v = root._value
    assert v["tiled"] and v["data_start"] % 64 == 0 and v["data_end"] == len(inner)
    assert bytes(v["tensors"][1]["data"].value) == bytes([2]) * 12


# ----- lab samples -----


LAB_FILES = sorted(SAMPLES.glob("*.gguf"))


def oracle() -> Dict[str, Any]:
    path = SAMPLES / "oracle.json"
    if not path.exists():
        pytest.skip("oracle.json absent")
    return json.loads(path.read_text())


@pytest.mark.parametrize("path", LAB_FILES, ids=lambda p: p.name)
def test_lab_samples_tile_and_match_the_oracle(path: Path) -> None:
    g = Gguf(tolerant=False).open_fpath(str(path))
    v = g._value()
    assert v["tiled"] and g.coverage()["opaque"] == 0 and g.coverage()["size"] == path.stat().st_size
    expected = oracle()[path.name]
    # GGUFReader.shape is the stored dims order (ggml ne), not the numpy order
    assert [(t["name"], t["type"], t["dims"], t["abs_offset"], t["nbytes"]) for t in v["tensors"]] == [
        (e["name"], e["type"], e["shape"], e["data_offset"], e["n_bytes"]) for e in expected["tensors"]
    ]
    assert g.endian() == expected["endian"] and v["alignment"] == expected["alignment"]


def test_lab_split_set_counts() -> None:
    shards = [Gguf(tolerant=False).open_fpath(str(SAMPLES / f"split-0000{n}-of-00003.gguf")) for n in (1, 2, 3)]
    assert [s.split()["no"] for s in shards] == [0, 1, 2]
    assert sum(len(s.tensor_names()) for s in shards) == shards[0].split()["tensors_count"] == 5
    assert all(s.split()["count"] == 3 for s in shards)
    assert len(shards[1].metadata()) == 3


def test_lab_bigendian_and_allquant() -> None:
    be = Gguf(tolerant=False).open_fpath(str(SAMPLES / "bigendian.gguf"))
    assert be.endian() == ">" and be.tensors()[0].as_numpy().dtype.str == ">f4"
    allq = Gguf(tolerant=False).open_fpath(str(SAMPLES / "allquant.gguf"))
    assert {t.get_type() for t in allq.tensors()} >= {"Q4_K", "IQ2_XS", "BF16", "F64"}
    assert allq.coverage()["opaque"] == 0


# ----- real samples (skipped when absent) -----


def real(name: str) -> Path:
    if not REAL or not (Path(REAL) / name).exists():
        pytest.skip(f"{name} not in PPARSE_GGUF_SAMPLES")
    return Path(REAL) / name


def test_real_stories260k_vectors() -> None:
    g = Gguf(tolerant=False).open_fpath(str(real("stories260K.gguf")))
    v = g._value()
    assert (v["metadata_count"], v["tensor_count"], v["kv_end"], v["infos_end"], v["data_start"], v["data_size"]) == (
        19, 48, 11347, 14152, 14176, 1171200,
    )
    assert g.coverage() == dict(known=1185376 - 24, padding=24, opaque=0, size=1185376)
    first = g.tensors()[0]
    assert (first.name, first.get_shape(), first.nbytes, first.get_offsets()[0]) == ("token_embd.weight", [512, 64], 131072, 14176)
    assert len(g.kv("tokenizer.ggml.tokens")) == 512 if "tokenizer.ggml.tokens" in g.metadata() else True


def test_real_big_endian_matches_little_endian() -> None:
    le = Gguf(tolerant=False).open_fpath(str(real("stories260K.gguf")))
    be = Gguf(tolerant=False).open_fpath(str(real("stories260K-be.gguf")))
    assert be.endian() == ">" and le.endian() == "<"
    assert [t["name"] for t in be._value()["tensors"]] == [t["name"] for t in le._value()["tensors"]]
    a, b = le.tensor("output_norm.weight").as_numpy(), be.tensor("output_norm.weight").as_numpy()
    assert (a == b).all()


def test_real_quantized_and_split() -> None:
    q4 = Gguf(tolerant=False).open_fpath(str(real("stories15M-q4_0.gguf")))
    assert len(q4.tensor_names()) == 57 and q4._value()["tiled"] and q4.coverage()["opaque"] == 0
    assert {t.get_type() for t in q4.tensors()} == {"F32", "Q4_0", "Q8_0"}
    shards = [Gguf(tolerant=False).open_fpath(str(real(f"stories15M-q8_0-0000{n}-of-00003.gguf"))) for n in (1, 2, 3)]
    assert [len(s.tensor_names()) for s in shards] == [2, 7, 48] and shards[0].split()["tensors_count"] == 57


# ----- shards and listings -----

SPLIT = [f"split-{no:05d}-of-00003.gguf" for no in (1, 2, 3)]


def _shards(folder: Path, names: Any) -> Path:
    for name in names:
        shutil.copy(SAMPLES / name, folder / name)
    return folder


def test_scan_groups_shards_and_parses_every_one(tmp_path: Path) -> None:
    result = Scanner(ScanConfig()).scan(str(_shards(tmp_path, SPLIT)))
    (group,) = result.groups.values()
    assert group.claim.rank == Rank.STRUCTURE and group.claim.anchor.endswith(SPLIT[0]) and set(group.claim.members) == {"shard2", "shard3"}
    root = group.extraction.results()["gguf"]
    root.load()  # a scan only identifies GGUF files
    assert sorted(root._value["shards"]) == [2, 3]
    view = Gguf(extraction=group.extraction)
    status = view.split_status()
    assert (status["present"], status["missing"], status["tensor_count"], status["errors"]) == ([1, 2, 3], [], 5, [])


def test_missing_and_misnamed_shards(tmp_path: Path) -> None:
    folder = _shards(tmp_path, (SPLIT[0], SPLIT[2]))
    (group,) = Scanner(ScanConfig()).scan(str(folder)).groups.values()
    assert group.claim.rank == Rank.MAGIC
    status = Gguf().open_fpath(str(folder / SPLIT[0])).split_status()
    assert (status["present"], status["missing"]) == ([1, 3], [2])
    shutil.copy(SAMPLES / SPLIT[2], folder / SPLIT[1])  # shard 3 under the name of shard 2
    status = Gguf().open_fpath(str(folder / SPLIT[0])).split_status()
    assert any("shard 2 says" in error for error in status["errors"])
    (folder / SPLIT[0]).unlink()  # the first shard holds the metadata: no group without it
    assert not Scanner(ScanConfig()).scan(str(folder)).groups
    assert shard_sets(["a-00004-of-00003.gguf", "a-00000-of-00003.gguf", "b.gguf"]) == {}


def test_cli_listings(capsys: Any) -> None:
    cli = argparse.ArgumentParser()
    cli.set_defaults(verbose=0, log_level=[], breakpoint=False)
    register_pparse_gguf(cli.add_subparsers(required=True))
    for words, expected in (
        (["tensors", str(SAMPLES / "plain.gguf")], "F32"),
        (["tensors", "--all-shards", str(SAMPLES / SPLIT[1])], "3: "),
        (["kv", str(SAMPLES / "plain.gguf")], "general.architecture"),
    ):
        args = cli.parse_args(["gguf", *words])
        args.func(args)
        assert expected in capsys.readouterr().out
