"""tar parser (PLAN-tar). Archives come from the fixture writer; Python's ``tarfile`` is never used."""

from __future__ import annotations

import gzip
import hashlib
import random
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fixtures_tar import BLOCK, tar_bytes
from pparse_fixtures import bytes_extraction, deep, roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tar import meta, probe
from thirdparty.pparse.lazy.tar.container import TarContainer, tar_root
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.tar import Tar

MODULE = "thirdparty.pparse.lazy.tar"


def _data(n: int, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(n))


LONG = "deep/" * 30 + "a_very_long_file_name_" + "x" * 40 + ".bin"  # 214 bytes
FILES = {"a.txt": _data(3000, 1), "dir/b.bin": _data(512, 2), "c": b"", LONG: b"long path data"}


def _entries() -> List[Dict[str, Any]]:
    return [
        {"path": "a.txt", "data": FILES["a.txt"], "mode": 0o640, "uid": 1000, "gid": 100, "uname": "u", "gname": "g"},
        {"path": "dir/", "type": "5"},
        {"path": "dir/b.bin", "data": FILES["dir/b.bin"], "mtime": 1733011299},
        {"path": "c", "data": b""},
        {"path": "sym", "type": "2", "linkpath": "a.txt"},
        {"path": "hard", "type": "1", "linkpath": "a.txt"},
        {"path": LONG, "data": FILES[LONG]},
    ]


DIALECTS = [
    pytest.param("v7", "gnu", id="v7"),
    pytest.param("ustar", "gnu", id="ustar"),
    pytest.param("gnu", "gnu", id="gnu"),
    pytest.param("pax", "gnu", id="pax"),
    pytest.param("pax", "bsdtar", id="pax-bsdtar"),
    pytest.param("pax", "posix", id="pax-posix"),
]


def _tar(entries: List[Dict[str, Any]], dialect: str = "ustar", **kw: Any) -> Any:
    return bytes_extraction(tar_bytes(entries, dialect, **kw), "t.tar")


def _files(ex: Any) -> Dict[str, bytes]:
    c = TarContainer()
    return {e.key["path"]: c.read(ex, e, 1 << 24) for e in c.entries(ex)}


def _dialect_entries(dialect: str) -> List[Dict[str, Any]]:
    ents = _entries()
    if dialect == "v7":
        ents = [e for e in ents if len(e["path"]) <= 100]
    return ents


@pytest.mark.parametrize("dialect,style", DIALECTS)
def test_dialects_give_the_same_files(dialect: str, style: str) -> None:
    ex = _tar(_dialect_entries(dialect), dialect, style=style)
    expect = {k: v for k, v in FILES.items() if dialect != "v7" or len(k) <= 100}
    if dialect == "ustar":  # ustar splits a long path into prefix + name where it can
        expect = dict(FILES)
    assert _files(ex) == expect
    root = tar_root(ex)._value
    assert root["end"] is not None and root["dialect"] in (dialect, "mixed")


def test_entry_fields_are_effective_values() -> None:
    ex = _tar(_entries(), "pax", style="bsdtar")
    by_path = {n._value["path"]: n._value for n in tar_root(ex)._value["entries"] if n._value["type"] != "pax"}
    a = by_path["a.txt"]
    assert (a["mode"], a["uid"], a["gid"], a["uname"], a["gname"], a["size"], a["type"]) == (0o640, 1000, 100, "u", "g", 3000, "file")
    assert by_path["dir/"]["type"] == "dir" and by_path["dir/"]["data_child"] is None
    assert by_path["sym"]["type"] == "symlink" and by_path["sym"]["linkpath"] == "a.txt"
    assert by_path["hard"]["type"] == "hardlink" and by_path["hard"]["size"] == 0
    assert by_path[LONG]["pax"]["path"] == LONG and by_path["dir/b.bin"]["mtime"] == 1733011299.0
    assert by_path["a.txt"]["pax"]["LIBARCHIVE.creationtime"]


def test_gnu_long_names_and_links() -> None:
    long_link = "t/" * 80 + "target"
    ex = _tar([{"path": LONG, "data": b"x"}, {"path": "l", "type": "2", "linkpath": long_link}], "gnu")
    entries = [n._value for n in tar_root(ex)._value["entries"]]
    assert [e["type"] for e in entries] == ["gnu-longname", "file", "gnu-longlink", "symlink"]
    assert entries[1]["path"] == LONG and entries[1]["gnu_long"] == {"name": True, "link": False}
    assert entries[3]["linkpath"] == long_link and entries[3]["gnu_long"]["link"] is True


def test_pax_mtime_fraction_and_global_header() -> None:
    ex = _tar([{"path": "f", "data": b"1", "mtime": 1733011200.25}], "pax", style="posix", globals_={"comment": "hi", "uname": "root"})
    root = tar_root(ex)._value
    entry = [n._value for n in root["entries"] if n._value["type"] == "file"][0]
    assert root["globals"] == {"comment": "hi", "uname": "root"}
    assert entry["mtime"] == 1733011200.25 and entry["uname"] == "root"  # the global applies to later entries


def test_ustar_prefix_name_split() -> None:
    path = "p" * 100 + "/" + "n" * 90  # 191 bytes: only fits as prefix + name
    ex = _tar([{"path": path, "data": b"split"}], "ustar")
    (v,) = [n._value for n in tar_root(ex)._value["entries"]]
    assert v["path"] == path and v["header"]["prefix"] == "p" * 100


def test_special_types_and_unknown_flags_are_skipped_not_fatal() -> None:
    ents = [
        {"path": "vol", "type": "V", "data": b""},
        {"path": "dump", "type": "D", "data": b"dumpdir data"},
        {"path": "weird", "type": "Z", "data": b"vendor ext"},
        {"path": "after", "data": b"after"},
    ]
    ex = _tar(ents, "gnu")
    types = [n._value["type"] for n in tar_root(ex)._value["entries"]]
    assert types == ["volume", "dumpdir", "unknown", "file"]
    assert _files(ex)["after"] == b"after"


# ----- numbers and checksums -----


@pytest.mark.parametrize(
    "field,value",
    [(b"0000644\0", 0o644), (b"   644 \0", 0o644), (b"\0" * 8, 0), (b"\x80\0\0\0\0\0\x01\x00", 256), (b"\xff" * 7 + b"\xfe", -2)],
)
def test_parse_number(field: bytes, value: int) -> None:
    assert meta.parse_number(field) == value


def test_base256_sizes_over_8gib_without_data() -> None:
    real = 10 * 1024**3
    ents = [{"path": "huge", "data": b"", "sparse": {"map": [(0, 0)], "format": "gnu-old", "real_size": real}}]
    ex = _tar(ents, "gnu")
    (v,) = [n._value for n in tar_root(ex)._value["entries"]]
    assert v["sparse"]["real_size"] == real and v["header"]["realsize"] == real
    big = tar_bytes([{"path": "b", "data": b"yy", "base256": True}], "gnu")
    assert big[100:108] == b"0000644\0" and big[124] == 0x80  # base-256 size
    assert _files(bytes_extraction(big, "b.tar")) == {"b": b"yy"}


def test_signed_checksum_accepted_and_bad_checksum_raises() -> None:
    ents = [{"path": "naïve-ü.txt", "data": b"x"}]
    assert _files(_tar(ents, "ustar", checksum="signed")) == {"naïve-ü.txt": b"x"}
    raw = bytearray(tar_bytes([{"path": "a", "data": b"x"}, {"path": "b", "data": b"y"}]))
    raw[BLOCK * 2 + 10] ^= 0xFF  # corrupt the second header
    ex = bytes_extraction(bytes(raw), "t.tar")
    with pytest.raises(pparse.UnsupportedFormatException):
        pparse.default_registry().parser(MODULE)()(ex, "tar").new_result_root().load()
    root = ex.results()["tar"]
    assert root._value["entries"][0]._value["path"] == "a"  # earlier entries are kept


def test_recover_mode_resynchronises() -> None:
    raw = bytearray(tar_bytes([{"path": "a", "data": b"x" * 600}, {"path": "b", "data": b"y"}, {"path": "c", "data": b"z"}]))
    second = BLOCK * 3  # header of "b"
    raw[second + 20] ^= 0xFF
    ex = bytes_extraction(bytes(raw), "t.tar")
    root = pparse.default_registry().parser(MODULE)(recover=True)(ex, "tar").new_result_root()
    root.load()
    types = [n._value["type"] for n in root._value["entries"]]
    assert types == ["file", "junk", "file"] and root._value["recovered"] == [{"offset": second, "skipped": BLOCK * 2}]
    assert root._value["end"] is not None


# ----- sparse -----


SPARSE_FORMATS = ["gnu-old", "pax-0.0", "pax-0.1", "pax-1.0"]


def _sparse_file(segments: List[Any], real: int) -> bytes:
    buf = bytearray(real)
    for i, (o, n) in enumerate(segments):
        buf[o : o + n] = bytes((j * 31 + i) % 250 + 1 for j in range(n))
    return bytes(buf)


@pytest.mark.parametrize("fmt", SPARSE_FORMATS)
@pytest.mark.parametrize(
    "segments,real",
    [
        ([(0, 512), (50000, 512), (99488, 512)], 100000),
        ([(7, 100), (1000, 3), (4096, 1000)], 9000),  # byte-exact, trailing hole
        ([(i * 700, 60) for i in range(50)], 36000),  # more than 4 + 21 segments: extension blocks
        ([(0, 0)], 4096),  # all hole
        ([(4096, 4096), (12288, 1002), (13290, 0)], 13290),  # as GNU tar writes it: ends with (realsize, 0)
    ],
)
def test_sparse_files_read_back_with_zero_holes(fmt: str, segments: list, real: int) -> None:
    content = _sparse_file(segments, real)
    dialect = "gnu" if fmt == "gnu-old" else "pax"
    ex = _tar([{"path": "s.bin", "data": content, "sparse": {"map": segments, "format": fmt}}, {"path": "t", "data": b"tail"}], dialect)
    assert _files(ex) == {"s.bin": content, "t": b"tail"}
    root = tar_root(ex)._value
    sparse = [n._value for n in root["entries"] if n._value["type"] == "file"][0]["sparse"]
    assert sparse["format"] == fmt and sparse["real_size"] == real
    child = ex.children()[0]
    assert isinstance(child.data(), pparse.SplicedData) and isinstance(child.provenance(), pparse.Spliced)


def test_huge_hole_costs_no_memory_until_read() -> None:
    real = 5 * 1024**3
    ents = [{"path": "h", "data": b"abc", "sparse": {"map": [(0, 3)], "format": "pax-1.0", "real_size": real}}]
    ex = _tar(ents, "pax")
    c = TarContainer()
    (e,) = list(c.entries(ex))
    assert e.size == real
    assert c.open_entry(ex, e).open().peek(8) == b"abc\0\0\0\0\0"


# ----- determinism of the writer -----


def test_writer_is_deterministic() -> None:
    a = tar_bytes(_entries(), "pax", style="bsdtar")
    assert a == tar_bytes(_entries(), "pax", style="bsdtar")
    assert hashlib.sha256(tar_bytes([{"path": "f", "data": b"data" * 200, "mtime": 5}], "ustar")).hexdigest() == (
        "7476620b57475f2795caaef63db8460ca48cbcea66115cb11ba9adf109ca6492"
    )


# ----- truncation, resume, laziness -----


def _multi_dialect() -> bytes:
    sp = _sparse_file([(0, 512), (8192, 512)], 9000)
    return tar_bytes(
        [
            {"path": LONG, "data": _data(700, 3), "mtime": 1733011200.5},
            {"path": "s.bin", "data": sp, "sparse": {"map": [(0, 512), (8192, 512)], "format": "pax-1.0"}},
            {"path": "z", "data": _data(1500, 4)},
        ],
        "pax",
        style="posix",
    )


def _walk(raw: bytes) -> Any:
    ex = bytes_extraction(raw, "t.tar")
    root = pparse.default_registry().parser(MODULE)()(ex, "tar").new_result_root()
    try:
        root.load()
    except pparse.EndOfDataException:
        pass
    return ex, root


def test_truncation_gives_only_end_of_data_and_a_prefix_of_the_parse() -> None:
    full = _multi_dialect()
    _, full_root = _walk(full)
    full_entries = [(n._value["path"], n._value["size"]) for n in full_root._value["entries"] if n._value["type"] == "file"]
    rng = random.Random(9)
    cuts = sorted(set(range(0, len(full), BLOCK)) | {rng.randrange(len(full)) for _ in range(60)})
    for cut in cuts:
        ex, root = _walk(full[:cut])
        got = [(n._value["path"], n._value["size"]) for n in root._value["entries"] if n._value.get("type") == "file"]
        done = [n for n in root._value["entries"] if n._value.get("status") == "complete" and n._value.get("type") == "file"]
        assert got == full_entries[: len(got)], cut
        for n in done:
            stored = n._value["size"] - n._value.get("map_length", 0)  # pax 1.0: size includes the map
            assert n._value["data_offset"] + -(-stored // BLOCK) * BLOCK <= cut, cut
        partial = [n for n in root._value["entries"] if n._value.get("status") == "partial" and n._value.get("data_child") is not None]
        for n in partial:  # partial data is a prefix of the member
            v = n._value
            child = ex.children()[v["data_child"]]
            avail = max(0, cut - v["data_offset"])
            assert child.open().peek(min(avail, 100)) == full[v["data_offset"] : v["data_offset"] + min(avail, 100)] or v["sparse"], cut


def test_resume_after_append(tmp_path: Path) -> None:
    full = _multi_dialect()
    path = tmp_path / "t.tar"
    for cut in list(range(BLOCK, len(full), 1500)) + [len(full) - 1]:
        path.write_bytes(full[:cut])
        data = pparse.FileData(path=str(path))
        ex = pparse.BytesExtraction(name="t.tar", reader=pparse.Range(data.open(), data.length))
        root = pparse.default_registry().parser(MODULE)()(ex, "tar").new_result_root()
        try:
            root.load()
        except pparse.EndOfDataException:
            pass
        state = pparse.save_xml_string(ex, fidelity="resume")
        path.write_bytes(full)
        resumed = pparse.load_xml(state.encode(), allow_append=True)
        r = resumed.results()["tar"]
        r.load()
        assert r._value["end"] is not None and len(r._value["entries"]) == 6, cut  # g, x, file, x, file, file


def test_no_member_data_is_read_while_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    big = _data(2_000_000, 7)
    raw = tar_bytes([{"path": "big", "data": big}, {"path": "next", "data": b"n"}])
    ex = bytes_extraction(raw, "t.tar")
    seen: list = []
    data = ex.data()
    real = data.peek
    monkeypatch.setattr(data, "peek", lambda cursor, n: (seen.append(n), real(cursor, n))[1])
    tar_root(ex)
    assert max(seen) <= 4 * BLOCK, max(seen)  # headers and the last data byte only


# ----- gzip composition, probe, view, scanner -----


def test_probe() -> None:
    def p(name: str, raw: bytes) -> Any:
        return probe(ProbeInput(name, name, len(raw), raw[:4096]))

    assert p("a.tar", tar_bytes([{"path": "a", "data": b"1"}], "ustar")).rank == Rank.STRUCTURE
    assert p("a.tar", tar_bytes([{"path": "a", "data": b"1"}], "v7")).rank == Rank.MAGIC
    assert p("a.bin", tar_bytes([{"path": "a", "data": b"1"}], "v7")) is None
    assert p("a.tar", bytes(2048)) is None and p("a.tar", b"not a tar" * 100) is None


def test_view_reads_tar_gz_through_the_gzip_payload(tmp_path: Path) -> None:
    raw = tar_bytes(_dialect_entries("gnu"), "gnu")
    path = tmp_path / "m.tar.gz"
    path.write_bytes(gzip.compress(raw, mtime=0))
    view = Tar().open_compressed(str(path))
    assert view.complete and view.open("a.txt").read(10) == FILES["a.txt"][:10]
    assert view.open("dir/b.bin").peek(512) == FILES["dir/b.bin"]
    assert view.entry("hard")["path"] == "a.txt"  # hard links resolve
    assert view.status()["dialect"] == "gnu" and view.status()["end"] is not None
    plain = tmp_path / "m.tar"
    plain.write_bytes(raw)
    assert Tar().open_compressed(str(plain)).open(LONG).peek(100) == FILES[LONG]


def test_scanner_composes_gzip_and_tar(tmp_path: Path) -> None:
    import json

    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    raw = tar_bytes([{"path": "data/d.json", "data": json.dumps({"k": [1, 2]}).encode()}, {"path": "readme", "data": b"hi"}], "ustar")
    (tmp_path / "bundle.tar.gz").write_bytes(gzip.compress(raw, mtime=0))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    names = [p for p in result.extractions]
    assert any(p.endswith("data/d.json") for p in names), names
    js = next(result.extractions[p] for p in names if p.endswith("data/d.json"))
    from pparse_fixtures import unwrap

    assert unwrap(js.results()["json"]) == {"k": [1, 2]}


# ----- XML and audit -----


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_and_audit(fidelity: str) -> None:
    ex, root = _walk(_multi_dialect())
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert first == second
    assert {k: deep(v) for k, v in imported.results().items()} == {k: deep(v) for k, v in ex.results().items()}
    report = audit(ex)
    assert report.ok, str(report)
    c = imported.children()[0]
    assert c.open().peek(16)


def _links(pairs, files=()):
    """A tar of hard links ``(name, target)``, after regular ``(name, data)`` files; built with the standard library."""
    import io
    import tarfile

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in files:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        for name, target in pairs:
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.LNKTYPE, target
            archive.addfile(info)
    return Tar(tolerant=False).from_bytesio(io.BytesIO(raw.getvalue()))


@pytest.mark.parametrize(
    "pairs, start, cycle",
    [
        ([("loop", "loop")], "loop", "loop -> loop"),
        ([("a", "b"), ("b", "a")], "a", "a -> b -> a"),
        ([("x", "a"), ("a", "b"), ("b", "c"), ("c", "a")], "x", "a -> b -> c -> a"),
    ],
)
def test_hard_link_cycles_are_refused(pairs, start, cycle):
    view = _links(pairs)
    with pytest.raises(ValueError, match=f"hard link cycle: {cycle}$"):
        view.entry(start)
    with pytest.raises(ValueError, match="hard link cycle"):
        view.open(start)


def test_long_hard_link_chain_resolves_without_recursion():
    count = 10_000
    pairs = [(f"l{index}", f"l{index + 1}" if index + 1 < count else "real") for index in range(count)]
    view = _links(pairs, files=[("real", b"payload")])
    assert view.entry("l0")["path"] == "real"
    assert view.open("l0").peek(7) == b"payload"


def test_hard_link_to_a_missing_target_names_it():
    with pytest.raises(KeyError, match="gone"):
        _links([("link", "gone")]).entry("link")
