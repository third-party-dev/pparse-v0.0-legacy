"""gzip parser (PLAN-gzip phases 1-3). All data is generated here (gzip/zlib create only)."""

from __future__ import annotations

import gzip
import json
import random
import struct
import zlib
from pathlib import Path
from typing import Any, List, Optional

import pytest
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gzip import meta, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.gzip"


def _text(n: int, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.choice(b"abcdefgh \n") for _ in range(n))


def _deflate(data: bytes) -> bytes:
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    return c.compress(data) + c.flush()


def member(
    data: bytes,
    *,
    name: Optional[str] = None,
    comment: Optional[str] = None,
    extra: Optional[bytes] = None,
    hcrc: bool = False,
    mtime: int = 1733011200,
    bad_crc: bool = False,
) -> bytes:
    """A gzip member built by hand, so every header flag is exercised."""
    flags = (meta.FEXTRA if extra is not None else 0) | (meta.FNAME if name is not None else 0)
    flags |= (meta.FCOMMENT if comment is not None else 0) | (meta.FHCRC if hcrc else 0)
    head = b"\x1f\x8b\x08" + bytes([flags]) + struct.pack("<IBB", mtime, 0, 3)
    if extra is not None:
        head += struct.pack("<H", len(extra)) + extra
    if name is not None:
        head += name.encode("latin-1") + b"\0"
    if comment is not None:
        head += comment.encode("latin-1") + b"\0"
    if hcrc:
        head += struct.pack("<H", zlib.crc32(head) & 0xFFFF)
    crc = zlib.crc32(data) & 0xFFFFFFFF
    return head + _deflate(data) + struct.pack("<II", crc ^ (1 if bad_crc else 0), len(data) & 0xFFFFFFFF)


def bgzf_member(data: bytes) -> bytes:
    raw = _deflate(data)
    bsize = 12 + 6 + len(raw) + 8 - 1
    head = b"\x1f\x8b\x08\x04" + struct.pack("<IBB", 0, 0, 0xFF) + struct.pack("<H", 6) + b"BC" + struct.pack("<HH", 2, bsize)
    return head + raw + struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data))


def _parse(raw: bytes, name: str = "x.gz") -> Any:
    ex = bytes_extraction(raw, name)
    root = parse_with(MODULE, ex, "gzip")
    return ex, root


def _chain(root: Any) -> List[Any]:
    out, node = [], root.value["members"][0]
    while node is not None:
        v = node.value
        out.append(v)
        v["next"].load()
        node = v["next"].value["member"]
    return out


def _payload(ex: Any, n: int = 1 << 24) -> bytes:
    return ex.children()[0].open().peek(n)


@pytest.mark.parametrize("name", [None, "model.tar", "näme.bin"])
@pytest.mark.parametrize("comment", [None, "a comment é"])
@pytest.mark.parametrize("extra", [None, b"AB\x03\x00xyz"])
@pytest.mark.parametrize("hcrc", [False, True])
def test_header_flag_combinations(name: Optional[str], comment: Optional[str], extra: Optional[bytes], hcrc: bool) -> None:
    data = _text(2000)
    ex, root = _parse(member(data, name=name, comment=comment, extra=extra, hcrc=hcrc))
    (m,) = _chain(root)
    assert (m["name"], m["comment"]) == (name, comment) and m["mtime"] == 1733011200 and m["os_name"] == "Unix"
    assert m["crc_ok"] is True and m["out_length"] == len(data) and m["data_offset"] == m["offset"] + 10 + (
        0 if extra is None else 2 + len(extra)
    ) + (0 if name is None else len(name.encode("latin-1")) + 1) + (0 if comment is None else len(comment.encode("latin-1")) + 1) + (2 if hcrc else 0)
    assert (m["header_crc_ok"] is True) if hcrc else (m["header_crc_ok"] is None)
    assert m["extra"] == ([] if extra is None else [{"si": "AB", "data": b"xyz"}])
    assert _payload(ex) == data
    assert ex.children()[0].name() == (name or "x")


def test_bad_header_crc_is_reported() -> None:
    raw = bytearray(member(b"abc", hcrc=True))
    raw[10] ^= 0xFF
    _, root = _parse(bytes(raw))
    assert _chain(root)[0]["header_crc_ok"] is False


@pytest.mark.parametrize("raw", [b"\x1f\x8b\x08\xe0" + bytes(6), b"\x1f\x8b\x07\x00" + bytes(6), b"PK\x03\x04" + bytes(20)])
def test_bad_magic_or_reserved_bits(raw: bytes) -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        _parse(raw)


def test_multi_member_is_the_concatenation_and_crc_per_member() -> None:
    parts = [_text(3000, 1), _text(10, 2), b"", _text(70_000, 3)]
    ex, root = _parse(b"".join(member(p, name=f"m{i}") for i, p in enumerate(parts)))
    chain = _chain(root)
    assert [m["index"] for m in chain] == [0, 1, 2, 3] and all(m["crc_ok"] for m in chain)
    assert [m["out_length"] for m in chain] == [len(p) for p in parts]
    assert [m["out_offset"] for m in chain] == [0, 3000, 3010, 3010]
    assert _payload(ex) == b"".join(parts)
    assert ex.children()[0].open().length() == sum(map(len, parts))


def test_broken_crc_is_reported_not_raised() -> None:
    ex, root = _parse(member(b"hello world", bad_crc=True) + member(b"fine"))
    chain = _chain(root)
    assert [m["crc_ok"] for m in chain] == [False, True]
    # The codec is strict about real data errors: reading the payload through the bad member raises.
    with pytest.raises(pparse.UnsupportedFormatException):
        _payload(ex)


@pytest.mark.parametrize("kind,pad,expect", [("zero", bytes(512), "zero"), ("garbage", b"not gzip at all", "garbage"), (None, b"", None)])
def test_trailing_bytes(kind: Optional[str], pad: bytes, expect: Optional[str]) -> None:
    _, root = _parse(member(b"data" * 50) + pad)
    last = _chain(root)[-1]["next"].value
    assert last["trailing_kind"] == expect and last["trailing_bytes"] == len(pad)


def test_bgzf_lists_members_without_decompressing(monkeypatch: pytest.MonkeyPatch) -> None:
    parts = [_text(5000, i) for i in range(6)]
    raw = b"".join(bgzf_member(p) for p in parts) + meta.BGZF_EOF
    assert meta.BGZF_EOF == bgzf_member(b"")  # the fixed 28-byte EOF member
    monkeypatch.setattr(meta, "inflate_extent", lambda *a, **k: pytest.fail("decompressed a BGZF member"))
    ex, root = _parse(raw, "x.bgz")
    assert root.value["bgzf"] is True
    chain = _chain(root)
    assert [m["out_length"] for m in chain] == [5000] * 6 + [0]
    assert all(m["crc_ok"] is None for m in chain) and chain[1]["offset"] == chain[0]["bsize"]
    monkeypatch.undo()
    assert _payload(ex) == b"".join(parts)


@pytest.mark.parametrize("cut_trailing_member", [False, True])
def test_truncation_at_every_byte(cut_trailing_member: bool) -> None:
    parts = [_text(300, 1), _text(200, 2)]
    full = b"".join(member(p, name="n") for p in parts)
    expected = b"".join(parts)
    first_end = len(member(parts[0], name="n"))
    for cut in range(len(full)):
        ex = bytes_extraction(full[:cut], "x.gz")
        try:
            root = parse_with(MODULE, ex, "gzip")
            chain: list = []
            node = root.value["members"][0]
            while node is not None:
                chain.append(node.value)
                node.value["next"].load()
                node = node.value["next"].value["member"]
        except pparse.EndOfDataException:
            pass
        else:
            assert cut >= first_end, cut  # only a complete tail can be walked without EndOfData
        kids = ex.children()
        if kids:
            reader = kids[0].open()
            try:
                got = reader.peek(len(expected) + 10)
            except pparse.EndOfDataException:
                got = reader.peek(reader.known_left())
            assert expected.startswith(got), cut


def test_resume_after_append(tmp_path: Path) -> None:
    full = member(_text(400, 1), name="n") + member(_text(300, 2))
    path = tmp_path / "x.gz"
    for cut in range(12, len(full), 17):
        path.write_bytes(full[:cut])
        data = pparse.FileData(path=str(path))
        ex = pparse.BytesExtraction(name="x.gz", reader=pparse.Range(data.open(), data.length))
        root = pparse.default_registry().parser(MODULE)()(ex, "gzip").new_result_root()
        try:
            root.load()
        except pparse.EndOfDataException:
            pass
        state = pparse.save_xml_string(ex, fidelity="resume")
        path.write_bytes(full)
        resumed = pparse.load_xml(state.encode(), allow_append=True).results()["gzip"]
        resumed.load()
        assert _chain(resumed)[-1]["crc_ok"] is True, cut


def test_payload_names() -> None:
    assert meta.payload_name("a/b/model.tar.gz", None) == "model.tar"
    assert meta.payload_name("m.tgz", None) == "m.tar" and meta.payload_name("m.taz", None) == "m.tar"
    assert meta.payload_name("m.gz", "stored.bin") == "stored.bin" and meta.payload_name("blob", None) == "blob.out"


# ----- probe, container, scanner -----


def _probe(name: str, data: bytes) -> Any:
    return probe(ProbeInput(name, name, len(data), data[:4096]))


def test_probe() -> None:
    assert _probe("a.gz", member(b"x")).rank == Rank.STRUCTURE
    assert _probe("a.bgz", bgzf_member(b"x")).label == "BGZF (blocked gzip)"
    assert _probe("a.gz", b"\x1f\x8b\x08" + b"\xff" * 20) is None  # reserved flag bits
    assert _probe("a.bin", b"PK\x03\x04" + bytes(40)) is None
    assert _probe("a.gz", member(b"x")[:3]).rank == Rank.MAGIC


def test_container_entry_and_sample_are_light() -> None:
    from thirdparty.pparse.lazy.gzip.container import GzipContainer

    data = json.dumps({"a": list(range(20000))}).encode()
    ex = bytes_extraction(member(data, name="d.json"), "d.json.gz")
    c = GzipContainer()
    (entry,) = list(c.entries(ex))
    assert entry.name == "d.json" and entry.size == len(data)
    sample = c.sample(ex, entry)
    assert sample.head == data[: len(sample.head)] and 0 < len(sample.head) <= 1 << 16 and sample.tail == b""
    assert c.open_entry(ex, entry).open().peek(len(data)) == data
    assert c.read(ex, entry, 1 << 22) == data


def test_scanner_recurses_into_gzip_payloads(tmp_path: Path) -> None:
    import pickle

    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    (tmp_path / "d.json.gz").write_bytes(gzip.compress(json.dumps({"deep": [1, 2, 3]}).encode(), mtime=0))
    (tmp_path / "p.pkl.gz").write_bytes(gzip.compress(pickle.dumps({"k": "v"}, 2), mtime=0))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    st = {p: r.status for p, r in result.records.items()} if hasattr(result, "records") else {}
    inner = [p for p in result.extractions if p.endswith(("d.json.gz/d.json", "p.pkl.gz/p.pkl", "d.json", "p.pkl"))]
    assert len(inner) >= 2, (st, list(result.extractions))
    js = next(result.extractions[p] for p in inner if p.endswith("d.json"))
    assert unwrap(js.results()["json"]) == {"deep": [1, 2, 3]}


# ----- XML and audit -----


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_and_audit(fidelity: str) -> None:
    data = _text(5000)
    ex, root = _parse(member(data, name="n") + member(b"tail"))
    _chain(root)
    ex.children()[0].open().peek(100)
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert first == second
    assert {k: deep(v) for k, v in imported.results().items()} == {k: deep(v) for k, v in ex.results().items()}
    assert imported.children()[0].open().peek(len(data) + 4) == data + b"tail"
    report = audit(ex)
    assert report.ok, str(report)


def test_identify_style_load_reads_only_the_first_header() -> None:
    """Listing a .gz costs one header read: no DEFLATE data is decompressed or even walked."""
    raw = member(_text(400_000, 5), name="big") + member(b"later")
    ex = bytes_extraction(raw, "big.gz")
    seen = []
    data = ex.data()
    real_peek = data.peek
    data.peek = lambda cursor, n: (seen.append((cursor.tell(), n)), real_peek(cursor, n))[1]  # type: ignore[method-assign]
    parse_with(MODULE, ex, "gzip")
    assert all(off < 64 and n <= 64 * 1024 for off, n in seen), seen
