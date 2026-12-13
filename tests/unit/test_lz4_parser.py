"""lz4 container parser (TASK-18.15). Frames: tests/data/lz4 (reference lz4 tool) and hand-built ones."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any, List, Tuple

import pytest
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip, unwrap
from test_codec_lz4 import MANIFEST, _block, _check, _frame, _raw

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.lz4 import meta, probe
from thirdparty.pparse.lazy.lz4.container import Lz4Container
from thirdparty.pparse.lib import checkpoints
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.data import DerivedData
from thirdparty.pparse.lib.derive import derive_field, sniff_codec
from thirdparty.pparse.lib.identify import ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.lz4"
DOC = json.dumps({"k": [1, 2, 3]}).encode()


def _stored(payload: bytes) -> bytes:
    """An LZ4 frame holding ``payload`` in stored (uncompressed) 64 KiB blocks."""
    blocks = [_block(payload[i : i + (64 << 10)], stored=True) for i in range(0, len(payload), 64 << 10)]
    return _frame(blocks)


def _p(name: str, data: bytes) -> Any:
    return probe(ProbeInput(name, name, len(data), data[:65536]))


def _parse(raw: bytes, name: str = "x.lz4") -> Tuple[Any, Any]:
    ex = bytes_extraction(raw, name)
    return ex, parse_with(MODULE, ex, "lz4")


def _payload(ex: Any) -> bytes:
    (child,) = ex.children()
    return bytes(child.open().peek(1 << 30))


# ----- identification -----


@pytest.mark.parametrize("name", sorted(n for n in MANIFEST if n != "small-legacy.lz4"))
def test_probe_reference_frames(name: str) -> None:
    raw = _raw(name)
    assert _p(name, raw).rank == Rank.STRUCTURE and _p("blob.bin", raw).rank == Rank.STRUCTURE


def test_probe_rejects_bad_descriptors_and_marks_legacy() -> None:
    good = _stored(b"abc")
    for i, value in ((4, 0x24), (4, 0x66), (5, 0xC0), (5, 0x30), (6, good[6] ^ 0xFF)):
        bad = bytearray(good)
        bad[i] = value
        assert _p("x.lz4", bytes(bad)) is None, (i, value)
    legacy = _raw("small-legacy.lz4")
    m = _p("x.bin", legacy)
    assert m.rank == Rank.MAGIC and "legacy" in m.reason
    assert _p("x.lz4", b"\x04\x22") is None and _p("x.bin", bytes(range(256))) is None
    dict_frame = _frame([], flg=0x61, dict_id=7)
    assert _p("x.lz4", dict_frame).rank == Rank.STRUCTURE and "dictionary" in _p("x.lz4", dict_frame).reason


def test_probe_follows_skippable_frames() -> None:
    raw = struct.pack("<II", 0x184D2A50, 6) + b"skipme" + _stored(DOC)
    m = _p("x.bin", raw)
    assert m.rank == Rank.STRUCTURE and "skippable" in m.reason
    assert meta.first_frame(raw) == ("frame", 14)
    assert _p("x.bin", struct.pack("<II", 0x184D2A50, 1 << 20) + b"x" * 100) is None  # frame not in the head


# ----- container, payload, scanner -----


def test_payload_names() -> None:
    assert meta.payload_name("a/d.json.lz4") == "d.json" and meta.payload_name("m.tlz4") == "m.tar"
    assert meta.payload_name("m.tar.LZ4") == "m.tar" and meta.payload_name("blob") == "blob.out"


@pytest.mark.parametrize("name", sorted(n for n in MANIFEST if n != "small-legacy.lz4"))
def test_payload_matches_the_reference(name: str) -> None:
    ex, root = _parse(_raw(name), name)
    assert root.value["payload_name"] == name[:-4]
    _check(name, _payload(ex))


def test_container_entry_and_sample() -> None:
    raw = _raw("text-b4-linked.lz4")
    ex = bytes_extraction(raw, "t.txt.lz4")
    c = Lz4Container()
    (entry,) = list(c.entries(ex))
    assert entry.name == "t.txt" and entry.size is None
    head = c.sample(ex, entry).head
    assert len(head) == 65536 and c.read(ex, entry, 1 << 20)[:65536] == head
    with pytest.raises(pparse.UnsupportedFormatException, match="legacy"):
        list(c.entries(bytes_extraction(_raw("small-legacy.lz4"), "l.lz4")))


def test_scanner_unwraps_lz4(tmp_path: Path) -> None:
    from fixtures_tar import tar_bytes

    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    (tmp_path / "d.json.lz4").write_bytes(_stored(DOC))
    (tmp_path / "bundle").write_bytes(_stored(tar_bytes([{"path": "in/e.json", "data": b'{"a": 1}'}])))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    names = list(result.extractions)
    js = next(result.extractions[n] for n in names if n.endswith("d.json.lz4/d.json"))
    assert unwrap(js.results()["json"]) == {"k": [1, 2, 3]}
    assert any(n.endswith("in/e.json") for n in names), names  # lz4 (no suffix) -> tar -> member


def test_concatenated_and_skippable_frames() -> None:
    raw = _stored(b"one ") + struct.pack("<II", 0x184D2A5F, 3) + b"abc" + _raw("small.lz4")
    ex, _root = _parse(raw)
    assert _payload(ex) == b"one " + b"hello lz4 hello lz4 hello lz4!\n"


# ----- errors -----


def test_trailing_garbage_and_truncation_surface_from_the_payload() -> None:
    ex, _root = _parse(_raw("small.lz4") + b"junk")
    with pytest.raises(pparse.UnsupportedFormatException, match="data after lz4 frame"):
        _payload(ex)
    raw = _raw("text-b4-blockcrc-size.lz4")
    for cut in (0, 2, 5, 10, 300, len(raw) // 2, len(raw) - 1):
        ex = bytes_extraction(raw[:cut], "t.lz4")
        with pytest.raises(pparse.EndOfDataException):
            parse_with(MODULE, ex, "lz4")
            _payload(ex)


def test_not_lz4_is_refused() -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        _parse(b"PK\x03\x04" + bytes(40))
    with pytest.raises(pparse.UnsupportedFormatException, match="legacy"):
        _parse(_raw("small-legacy.lz4"))


def test_ratio_limit_applies() -> None:
    raw = _raw("zeros-b4.lz4")  # 300,000 zeros in 1,262 bytes (about 238:1)
    src = pparse.BytesIoData(io.BytesIO(raw))
    strict = checkpoints.CheckpointPolicy(max_ratio={"lz4": 50}, ratio_grace=1024)
    with pytest.raises(pparse.UnsupportedFormatException, match="more than 50:1"):
        DerivedData(src, "lz4", 0, len(raw), None, policy=strict)._bytes_at(0, 300_000)
    assert len(DerivedData(src, "lz4", 0, len(raw), None)._bytes_at(0, 300_000)) == 300_000  # default 256:1


# ----- field probing -----


def test_sniff_codec_and_field_children() -> None:
    raw = _raw("text-b4-linked.lz4")
    assert sniff_codec(raw) == "lz4" and sniff_codec(_frame([], bd=0x30)) is None
    outer = b"HEAD" + raw + b"TAIL"
    ex = bytes_extraction(outer, "container.bin")
    child = derive_field(ex, "lz4", pparse.Range(ex.data().open(4), len(raw)))
    _check("text-b4-linked.lz4", bytes(child.open().peek(1 << 20)))


# ----- loading, XML, audit -----


def test_identify_style_load_reads_only_the_head() -> None:
    raw = _raw("text-default.lz4")
    ex = bytes_extraction(raw, "x.lz4")
    seen: List[Tuple[int, int]] = []
    data = ex.data()
    real = data.peek
    data.peek = lambda cursor, n: (seen.append((cursor.tell(), n)), real(cursor, n))[1]  # type: ignore[method-assign]
    parse_with(MODULE, ex, "lz4")
    assert all(off == 0 and n <= 1 << 16 for off, n in seen), seen  # the head only; nothing is decoded


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_and_audit(fidelity: str) -> None:
    ex, _root = _parse(_raw("text-b4-linked.lz4"), "t.lz4")
    ex.children()[0].open().peek(100)
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert first == second
    assert {k: deep(x) for k, x in imported.results().items()} == {k: deep(x) for k, x in ex.results().items()}
    report = audit(ex)
    assert report.ok, str(report)
    assert imported.children()[0].open().peek(20) == _payload(ex)[:20]
