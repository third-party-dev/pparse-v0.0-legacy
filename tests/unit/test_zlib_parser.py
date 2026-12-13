"""zlib container parser (TASK-18.13). Streams come from the stdlib ``zlib`` module (creation only)."""

from __future__ import annotations

import io
import json
import random
import zlib
from pathlib import Path
from typing import Any, List, Tuple

import pytest
from pparse_fixtures import bytes_extraction, deep, parse_with, roundtrip, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zlib import meta, probe
from thirdparty.pparse.lazy.zlib.container import ZlibContainer
from thirdparty.pparse.lib import checkpoints
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.zlib"
DOC = json.dumps({"k": [1, 2, 3], "text": "zlib " * 50}).encode()


def _p(name: str, data: bytes) -> Any:
    return probe(ProbeInput(name, name, len(data), data[:65536]))


def _parse(raw: bytes, name: str = "d.json.z") -> Tuple[Any, Any]:
    ex = bytes_extraction(raw, name)
    return ex, parse_with(MODULE, ex, "zlib")


def _payload(ex: Any) -> bytes:
    (child,) = ex.children()
    return bytes(child.open().peek(1 << 30))


def _end(root: Any) -> dict:
    node = root.value["stream_end"]
    node.load()
    return unwrap(node)


# ----- identification -----


def test_probe_ranks() -> None:
    raw = zlib.compress(DOC)
    assert _p("d.json.z", raw).rank == Rank.STRUCTURE
    assert _p("model.joblib", raw).rank == Rank.STRUCTURE  # no suffix needed when the stream decodes
    assert _p("tiny.bin", zlib.compress(b"")).rank == Rank.STRUCTURE  # a whole (empty) stream
    junk = b"\x78\x9c" + bytes(range(200, 256)) * 4
    assert _p("x.z", junk).rank == Rank.MAGIC and _p("x.bin", junk) is None
    assert _p("x.bin", b"x\x01") is None  # a valid header and nothing else: proves nothing
    assert _p("x.z", b"x\x01").rank == Rank.MAGIC
    assert _p("x.bin", b"xyz") is None and _p("x.z", b"\x1f\x8b\x08\x00") is None


def test_preset_dictionary_is_identified_by_name_only_and_refused() -> None:
    c = zlib.compressobj(zdict=b"dictionary words")
    raw = c.compress(DOC) + c.flush()
    assert meta.needs_dictionary(raw)
    assert _p("d.zlib", raw).rank == Rank.MAGIC and "dictionary" in _p("d.zlib", raw).reason
    assert _p("d.bin", raw) is None
    with pytest.raises(pparse.UnsupportedFormatException, match="dictionary"):
        list(ZlibContainer().entries(bytes_extraction(raw, "d.zlib")))
    with pytest.raises(pparse.UnsupportedFormatException, match="dictionary"):
        _parse(raw, "d.zlib")


def test_no_false_structure_matches_on_random_data_with_a_valid_header() -> None:
    """20,000 random buffers given a valid 0x78 header: none may decode as a zlib stream."""
    rng = random.Random(1813)
    hits = 0
    for _ in range(20_000):
        flg = rng.choice([f for f in range(256) if (0x78 << 8 | f) % 31 == 0 and not f & 0x20])
        buf = bytes([0x78, flg]) + bytes(rng.getrandbits(8) for _ in range(rng.choice((64, 512, 4096))))
        m = _p("blob.bin", buf)
        hits += m is not None and m.rank == Rank.STRUCTURE
    assert hits == 0


def test_text_starting_with_x_is_not_claimed() -> None:
    for text in (b"x = 1\n", b"xml is not here\n" * 10, b"x\x9c is two bytes of text"):
        assert _p("notes.txt", text) is None


# ----- container and scanner -----


def test_payload_names() -> None:
    assert meta.payload_name("a/m.pkl.z") == "m.pkl" and meta.payload_name("m.ZLIB") == "m"
    assert meta.payload_name("x.zz") == "x" and meta.payload_name("blob") == "blob.out" and meta.payload_name(".z") == ".z.out"


def test_container_entry_and_sample() -> None:
    raw = zlib.compress(DOC)
    ex = bytes_extraction(raw, "d.json.z")
    c = ZlibContainer()
    (entry,) = list(c.entries(ex))
    assert entry.name == "d.json" and entry.size is None
    assert c.sample(ex, entry).head == DOC
    assert c.read(ex, entry, 1 << 20) == DOC


def test_scanner_unwraps_zlib(tmp_path: Path) -> None:
    from fixtures_tar import tar_bytes

    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    (tmp_path / "d.json.z").write_bytes(zlib.compress(DOC))
    (tmp_path / "bundle").write_bytes(zlib.compress(tar_bytes([{"path": "in/e.json", "data": b'{"a": 1}'}])))
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    names = list(result.extractions)
    js = next(result.extractions[n] for n in names if n.endswith("d.json.z/d.json"))
    assert unwrap(js.results()["json"]) == json.loads(DOC)
    assert any(n.endswith("in/e.json") for n in names), names  # zlib (no suffix) -> tar -> member


@pytest.mark.parametrize("wbits", [9, 10, 12, 15])
@pytest.mark.parametrize("level", [0, 1, 6, 9])
def test_levels_and_window_sizes(level: int, wbits: int) -> None:
    c = zlib.compressobj(level, zlib.DEFLATED, wbits)
    raw = c.compress(DOC * 20) + c.flush()
    assert meta.looks_like_header(raw)
    ex, root = _parse(raw)
    assert root.value["window_bits"] == (raw[0] >> 4) + 8 and 9 <= root.value["window_bits"] <= 15
    assert _p("d.bin", raw).rank == Rank.STRUCTURE  # identified by decoding, whatever the window size
    assert _payload(ex) == DOC * 20
    end = _end(root)
    assert end["stream_length"] == len(raw) and end["payload_length"] == len(DOC) * 20 and end["trailing_bytes"] == 0


# ----- errors, truncation, trailing bytes -----


def test_corrupt_adler_and_data() -> None:
    raw = bytearray(zlib.compress(DOC))
    raw[-1] ^= 1
    ex, root = _parse(bytes(raw))
    with pytest.raises(pparse.UnsupportedFormatException):
        _payload(ex)
    with pytest.raises(pparse.UnsupportedFormatException):
        _end(root)
    raw = bytearray(zlib.compress(DOC))
    raw[5] ^= 0xFF
    ex, _root = _parse(bytes(raw))
    with pytest.raises(pparse.UnsupportedFormatException):
        _payload(ex)


def test_truncation_gives_only_end_of_data() -> None:
    raw = zlib.compress(DOC)
    for cut in range(len(raw)):
        ex = bytes_extraction(raw[:cut], "d.json.z")
        with pytest.raises(pparse.EndOfDataException):
            root = parse_with(MODULE, ex, "zlib")
            _payload(ex)
            _end(root)


@pytest.mark.parametrize("tail,kind", [(b"", None), (bytes(40), "zero"), (b"junk here", "garbage")])
def test_trailing_bytes_are_recorded(tail: bytes, kind: Any) -> None:
    raw = zlib.compress(DOC)
    ex, root = _parse(raw + tail)
    assert _payload(ex) == DOC  # the codec stops at the Adler-32
    end = _end(root)
    assert end["stream_length"] == len(raw) and end["trailing_bytes"] == len(tail) and end["trailing_kind"] == kind


def test_ratio_limit_stops_stream_end() -> None:
    raw = zlib.compress(bytes(4 << 20), 9)
    old = checkpoints.set_default_policy(checkpoints.CheckpointPolicy(max_ratio={"zlib": 10}))
    try:
        _ex, root = _parse(raw, "zeros.z")
        with pytest.raises(pparse.UnsupportedFormatException, match="ratio"):
            _end(root)
    finally:
        checkpoints.set_default_policy(old)


# ----- loading, XML, audit -----


def test_identify_style_load_reads_only_the_header() -> None:
    raw = zlib.compress(DOC * 1000)
    ex = bytes_extraction(raw, "x.z")
    seen: List[Tuple[int, int]] = []
    data = ex.data()
    real = data.peek
    data.peek = lambda cursor, n: (seen.append((cursor.tell(), n)), real(cursor, n))[1]  # type: ignore[method-assign]
    parse_with(MODULE, ex, "zlib")
    assert all(off < 16 and n <= 64 for off, n in seen), seen


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_round_trip_and_audit(fidelity: str, tmp_path: Path) -> None:
    raw = zlib.compress(DOC * 50) + b"tail"
    ex, root = _parse(raw)
    _end(root)
    ex.children()[0].open().peek(100)
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert first == second
    assert {k: deep(x) for k, x in imported.results().items()} == {k: deep(x) for k, x in ex.results().items()}
    report = audit(ex)
    assert report.ok, str(report)
    assert imported.children()[0].open().peek(20) == (DOC * 50)[:20]


def test_reads_through_a_memoryview_source(tmp_path: Path) -> None:
    path = tmp_path / "d.json.z"
    path.write_bytes(zlib.compress(DOC))
    from pparse_fixtures import file_extraction

    ex = file_extraction(path)
    parse_with(MODULE, ex, "zlib")
    assert _payload(ex) == DOC
    assert io.BytesIO(_payload(ex)).read() == DOC
