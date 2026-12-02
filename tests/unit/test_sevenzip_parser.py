"""7z parser, phase 1 (PLAN-7z): plain headers, listing, Copy folders readable. Archives come from the fixture writer."""

from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from fixtures_7z import sevenzip_bytes
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.sevenzip.container import SevenZipContainer, sevenzip_root
from thirdparty.pparse.lazy.sevenzip import meta, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.sevenzip import SevenZip

MODULE = "thirdparty.pparse.lazy.sevenzip"
RNG = random.Random(11)
FILES: Dict[str, Optional[bytes]] = {
    "d": None,
    "d/a.txt": b"hello 7z\n" * 300,
    "e": b"",
    "b.bin": bytes(RNG.getrandbits(8) for _ in range(900)),
    "ünï/日本.txt": "text ü\n".encode() * 40,
}


def _random(n: int, seed: int) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(n))


def _view(raw: bytes) -> SevenZip:
    return SevenZip().from_bytesio(io.BytesIO(raw), "x.7z")


@pytest.mark.parametrize("solid", [True, False])
def test_copy_archives_list_and_read(solid: bool) -> None:
    v = _view(sevenzip_bytes(FILES, "copy", solid))
    assert not v.errors
    by_name = {f["name"]: f for f in v.files()}
    assert list(by_name) == list(FILES)
    for name, content in FILES.items():
        f = by_name[name]
        if content is None:
            assert f["status"] == "dir" and f["is_dir"] and f["data_child"] is None
        elif content == b"":
            assert f["status"] == "empty" and v.open(name).peek(5) == b""
        else:
            assert f["status"] == "ok" and f["size"] == len(content) and v.open(name).peek(len(content) + 5) == content
            assert f["crc"] == (__import__("zlib").crc32(content) & 0xFFFFFFFF)
    assert len(v.folders()) == (1 if solid else 3) and v.folders()[0]["supported"] is True
    assert sum(f["solid_files"] for f in v.folders()) == 3
    assert [f["offset_in_folder"] for f in v.files() if f["status"] == "ok"][:1] == [0]
    assert v.status()["expected_size"] == len(sevenzip_bytes(FILES, "copy", solid))


def test_file_properties_options() -> None:
    raw = sevenzip_bytes(
        FILES, "copy", unix_modes={"d/a.txt": 0o100644, "d": 0o40755}, start_pos={"b.bin": 777}, dummy_before_names=6,
        pack_crcs=True, mtime=133_000_000_000_000_000,
    )
    v = _view(raw)
    f = {x["name"]: x for x in v.files()}
    assert f["d/a.txt"]["mode"] == 0o100644 and f["d"]["mode"] == 0o40755 and f["b.bin"]["mode"] is None
    assert f["b.bin"]["start_pos"] == 777 and f["d"]["start_pos"] is None
    assert f["d"]["mtime"] == pytest.approx(133_000_000_000_000_000 / 1e7 - 11644473600)
    assert f["d/a.txt"]["mtime"] == pytest.approx(f["d"]["mtime"] + 1.0) and f["d"]["attributes"] & 0x10
    assert len(v.root_node().value["pack"]["crcs"]) == 1 and v.root_node().value["pack"]["crcs"][0] is not None


def test_anti_items_and_only_empty_entries() -> None:
    v = _view(sevenzip_bytes({"keep": b"k" * 10, "gone": b"", "gonedir": None}, "copy", anti=("gone", "gonedir")))
    assert [(f["name"], f["status"], f["anti"]) for f in v.files()] == [
        ("keep", "ok", False), ("gone", "anti", True), ("gonedir", "anti", True)
    ]
    v = _view(sevenzip_bytes({"d": None, "e": b""}, "lzma2"))
    assert [f["status"] for f in v.files()] == ["dir", "empty"] and v.folders() == []


@pytest.mark.parametrize("coders", ["lzma", "lzma2", "bcj+lzma2", "delta+lzma2", "delta+lzma", "deflate", "bzip2"])
@pytest.mark.parametrize("filter_first", [False, True])
@pytest.mark.parametrize("solid", [True, False], ids=["solid", "non-solid"])
def test_coded_folders_decode_through_the_folder_codec(coders: str, filter_first: bool, solid: bool) -> None:
    v = _view(sevenzip_bytes(FILES, coders, solid, filter_first=filter_first))
    assert not v.errors
    names = [c["name"] for c in v.folders()[0]["coders"]]
    assert all(f["supported"] is True for f in v.folders())
    if solid:
        (folder,) = v.folders()
        assert folder["unpack_size"] == sum(len(c or b"") for c in FILES.values())
    if coders in ("bcj+lzma2", "delta+lzma2", "delta+lzma"):
        # the graph, not the order, says which coder feeds which
        folder = v.folders()[0]
        filt = "BCJ-x86" if coders.startswith("bcj") else "Delta"
        lz = "LZMA" if coders.endswith("lzma") else "LZMA2"
        assert sorted(names) == sorted([lz, filt])
        lzma_i, filt_i = names.index(lz), names.index(filt)
        assert folder["bind_pairs"] == [(filt_i, lzma_i)] and folder["packed"] == [lzma_i]
        assert meta.main_out_stream(folder) == filt_i
    assert [f["status"] for f in v.files()] == ["dir", "ok", "empty", "ok", "ok"]
    for name, content in FILES.items():
        if content:
            assert v.open(name).peek(len(content) + 1) == content, name


def test_bcj_before_lzma1_is_unsupported_for_now() -> None:
    v = _view(sevenzip_bytes(FILES, "bcj+lzma", True))
    (folder,) = v.folders()
    assert not v.errors and folder["supported"] == "unsupported: BCJ before LZMA1"  # PLAN-7z-bcj-lzma1.md
    assert [f["status"] for f in v.files()] == ["dir", "unsupported", "empty", "unsupported", "unsupported"]


def test_a_non_solid_read_decodes_only_its_folder() -> None:
    files = {f"f{i}": _random(50_000, i) for i in range(4)}
    raw = sevenzip_bytes(files, "lzma2", solid=False)
    ex = bytes_extraction(raw, "a.7z")
    c = SevenZipContainer()
    entries = {e.key["name"]: e for e in c.entries(ex)}
    assert c.read(ex, entries["f2"], 1 << 20) == files["f2"]
    decoded = {i: ex.children()[f["data_child"]].data().stats()["decoded"] for i, f in enumerate(sevenzip_root(ex)._value["folders"])}
    assert decoded == {0: 0, 1: 0, 2: 50_000, 3: 0}


def test_file_crc_is_checked_on_a_whole_read() -> None:
    raw = sevenzip_bytes({"a": b"abc" * 1000, "b": b"xyz" * 1000}, "lzma2", solid=True)
    ex = bytes_extraction(raw, "a.7z")
    root = sevenzip_root(ex)._value
    root["files"][1]["crc"] ^= 1  # as if the archive recorded another CRC
    c = SevenZipContainer()
    entries = {e.key["name"]: e for e in c.entries(ex)}
    assert c.read(ex, entries["a"], 1 << 20) == b"abc" * 1000
    with pytest.raises(pparse.UnsupportedFormatException, match="CRC"):
        c.read(ex, entries["b"], 1 << 20)


@pytest.mark.parametrize("kind,label", [("ppmd", "PPMd"), ("deflate64", "Deflate64"), ("bcj2", "BCJ2"), ("aes", "7zAES")])
def test_unsupported_coders_do_not_stop_the_listing(kind: str, label: str) -> None:
    v = _view(sevenzip_bytes({"a": b"x" * 400, "b": b"y" * 100}, kind))
    assert not v.errors and [f["status"] for f in v.files()] == ["unsupported", "unsupported"]
    assert v.folders()[0]["supported"] == f"unsupported: {label}"
    assert v.status()["unsupported"] == [f"unsupported: {label}"]
    with pytest.raises(ValueError):
        v.open("a")


def test_bcj2_folder_graph_has_four_packed_streams() -> None:
    (folder,) = _view(sevenzip_bytes({"a": b"x" * 400}, "bcj2")).folders()
    assert folder["coders"][0]["in"] == 4 and folder["packed"] == [0, 1, 2, 3] and len(folder["pack_streams"]) == 4


@pytest.mark.parametrize("header_coders", ["lzma", "lzma2", "deflate", "bzip2", "copy"])
def test_encoded_header_gives_the_plain_listing(header_coders: str) -> None:
    plain = _view(sevenzip_bytes(FILES, "lzma2", True))
    encoded = _view(sevenzip_bytes(FILES, "lzma2", True, encode_header=True, header_coders=header_coders))
    assert not encoded.errors and encoded.root_node().value["header_encoded"] is True
    assert [(f["name"], f["size"], f["crc"], f["status"]) for f in encoded.files()] == [
        (f["name"], f["size"], f["crc"], f["status"]) for f in plain.files()
    ]
    assert encoded.open("b.bin").peek(10**6) == FILES["b.bin"]


def test_encrypted_header_is_reported() -> None:
    v = _view(sevenzip_bytes(FILES, "lzma2", True, encode_header=True, header_coders="aes"))
    assert v.errors and "encrypted header" in str(v.errors[0])


def test_corrupt_header_and_signature() -> None:
    raw = bytearray(sevenzip_bytes(FILES, "copy"))
    raw[-5] ^= 0xFF
    assert isinstance(_view(bytes(raw)).errors[0], pparse.UnsupportedFormatException)
    assert "CRC" in str(_view(bytes(raw)).errors[0])
    with pytest.raises(pparse.UnsupportedFormatException):
        parse_with(MODULE, bytes_extraction(b"PK\x03\x04" + bytes(40), "x.7z"), "7z")
    bad_ver = bytearray(sevenzip_bytes(FILES, "copy"))
    bad_ver[6] = 1
    with pytest.raises(pparse.UnsupportedFormatException):
        parse_with(MODULE, bytes_extraction(bytes(bad_ver), "x.7z"), "7z")


def test_truncation_reports_exact_missing_bytes_and_resumes(tmp_path: Path) -> None:
    raw = sevenzip_bytes(FILES, "copy")
    expected = 32 + int.from_bytes(raw[12:20], "little") + int.from_bytes(raw[20:28], "little")
    assert expected == len(raw)
    for cut in sorted(set(range(0, len(raw), 53)) | {31, 32, 33, len(raw) - 1}):
        ex = bytes_extraction(raw[:cut], "x.7z")
        root = pparse.default_registry().parser(MODULE)()(ex, "7z").new_result_root()
        with pytest.raises(pparse.EndOfDataException) as info:
            root.load()
        if cut >= 32:
            assert root._value["expected_size"] == len(raw)  # known as soon as the signature is read
            assert info.value.available is not None and info.value.needed is not None and info.value.needed > info.value.available
    path = tmp_path / "x.7z"
    for cut in (40, 700, len(raw) - 1):
        path.write_bytes(raw[:cut])
        data = pparse.FileData(path=str(path))
        ex = pparse.BytesExtraction(name="x.7z", reader=pparse.Range(data.open(), data.length))
        root = pparse.default_registry().parser(MODULE)()(ex, "7z").new_result_root()
        try:
            root.load()
        except pparse.EndOfDataException:
            pass
        state = pparse.save_xml_string(ex, fidelity="resume")
        path.write_bytes(raw)
        resumed = pparse.load_xml(state.encode(), allow_append=True).results()["7z"]
        resumed.load()
        assert [f["name"] for f in resumed.value["files"]] == list(FILES), cut


def test_parse_reads_only_the_signature_and_the_header(monkeypatch: pytest.MonkeyPatch) -> None:
    big = {"big.bin": bytes(3_000_000), "small": b"s"}
    raw = sevenzip_bytes(big, "copy")
    ex = bytes_extraction(raw, "x.7z")
    seen: List[Any] = []
    data = ex.data()
    real = data.peek
    monkeypatch.setattr(data, "peek", lambda cursor, n: (seen.append((cursor.tell(), n)), real(cursor, n))[1])
    parse_with(MODULE, ex, "7z")
    assert all(n <= 4096 for _, n in seen), seen  # never the 3 MB of pack data


def test_probe_container_and_scanner(tmp_path: Path) -> None:
    from fixtures_tar import tar_bytes

    from thirdparty.pparse.lazy.sevenzip.container import SevenZipContainer
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    raw = sevenzip_bytes({"data/d.json": json.dumps({"k": [1, 2]}).encode(), "dir": None, "empty": b""}, "copy")

    def p(name: str, data: bytes) -> Any:
        return probe(ProbeInput(name, name, len(data), data[:4096]))

    assert p("a.7z", raw).rank == Rank.STRUCTURE and p("a.7z", raw[:10]).rank == Rank.MAGIC
    broken = bytearray(raw)
    broken[9] ^= 1
    assert p("a.7z", bytes(broken)).rank == Rank.MAGIC and p("a.7z", b"PK\x03\x04") is None
    ex = bytes_extraction(raw, "d.7z")
    c = SevenZipContainer()
    entries = list(c.entries(ex))
    assert [e.name for e in entries] == ["d.json", "empty"] and entries[0].size == len(json.dumps({"k": [1, 2]}))
    assert c.read(ex, entries[0], 1 << 20) == json.dumps({"k": [1, 2]}).encode()
    assert c.sample(ex, entries[0]).head == c.read(ex, entries[0], 1 << 20)
    (tmp_path / "d.7z").write_bytes(raw)
    (tmp_path / "t.7z").write_bytes(sevenzip_bytes({"inner.tar": tar_bytes([{"path": "m/x.json", "data": b'{"a": 2}'}])}, "copy"))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    names = list(result.extractions)
    js = next(result.extractions[n] for n in names if n.endswith("d.7z/data/d.json"))
    assert unwrap(js.results()["json"]) == {"k": [1, 2]}
    assert any(n.endswith("inner.tar/m/x.json") for n in names), names  # 7z -> tar -> member


def test_number_and_vli_decoding_match_the_writer() -> None:
    import fixtures_7z as w

    for value in (0, 0x7F, 0x80, 0x3FFF, 0x4000, 2**32, 2**56, 2**64 - 1):
        assert meta._Reader(w.number(value)).number() == value


@pytest.mark.parametrize("coders", ["copy", "lzma", "bcj+lzma2"])
@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_and_audit(fidelity: str, coders: str, tmp_path: Path) -> None:
    path = tmp_path / "x.7z"
    path.write_bytes(sevenzip_bytes(FILES, coders, False, unix_modes={"d/a.txt": 0o100644}))
    v = SevenZip().open_fpath(str(path))
    ex = v._extraction
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert first == second
    assert {k: deep(x) for k, x in imported.results().items()} == {k: deep(x) for k, x in ex.results().items()}
    report = audit(ex)
    assert report.ok, str(report)
    c = SevenZipContainer()
    entries = {e.key["name"]: e for e in c.entries(imported)}
    assert c.read(imported, entries["d/a.txt"], 10**6) == FILES["d/a.txt"]
    if coders != "copy":
        assert 'recipe="7z-folder"' in first and "chain" in first  # the folder's coder chain travels as params
