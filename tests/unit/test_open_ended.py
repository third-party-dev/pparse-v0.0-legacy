"""Open-ended lengths (PLAN-checkpoints-1-codecs, phase 1b).

``DerivedData(length=None)`` decodes on demand and learns its length when the
stream ends; ``Range.open_ended`` runs to the end of such data. All inputs are
generated here from fixed seeds.
"""

from __future__ import annotations

import bz2
import gzip
import io
import pickle
import random
import zlib
from typing import Callable, Dict, List, Tuple

import pytest
from pparse_fixtures import bytes_extraction, parse_with, unwrap

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.audit import audit


def _text(n: int, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefghij") for _ in range(rng.randrange(2, 9))) for _ in range(300)]
    out = bytearray()
    while len(out) < n:
        out += rng.choice(words) + rng.choice([b" ", b" ", b"\n"])
    return bytes(out[:n])


def _raw_deflate(data: bytes) -> bytes:
    c = zlib.compressobj(wbits=-15)
    return c.compress(data) + c.flush()


def _members(payload: bytes, n: int) -> List[bytes]:
    step = max(1, len(payload) // n)
    return [payload[i : i + step] for i in range(0, len(payload), step)]


# name -> encoder of the whole payload (multi-member for gzip/bzip2)
ENCODERS: Dict[str, Callable[[bytes], bytes]] = {
    "deflate-raw": _raw_deflate,
    "zlib": zlib.compress,
    "gzip": lambda p: b"".join(gzip.compress(m, mtime=0) for m in _members(p, 4)),
    "bzip2": lambda p: b"".join(bz2.compress(m) for m in _members(p, 3)),
}


def _derived(name: str, payload: bytes) -> Tuple[pparse.DerivedData, bytes]:
    raw = ENCODERS[name](payload)
    source = pparse.BytesIoData(io.BytesIO(b"HEAD" + raw + b"TAIL"))
    return pparse.DerivedData(source, name, 4, len(raw), None), raw


@pytest.fixture
def small_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink the decode window so a few hundred KiB exercise windows and checkpoints."""
    monkeypatch.setattr(pparse.DerivedData, "WINDOW", 16 << 10)
    monkeypatch.setattr(pparse.DerivedData, "CHECKPOINT", 8 << 10)
    monkeypatch.setattr(pparse.DerivedData, "IN_CHUNK", 4 << 10)


# ----- DerivedData of pending length -----


@pytest.mark.parametrize("name", sorted(ENCODERS))
@pytest.mark.parametrize("seed", [1, 2])
def test_random_chunks_learn_the_length_at_the_end(name: str, seed: int, small_window: None) -> None:
    payload = _text(200_000, seed)
    data, _ = _derived(name, payload)
    rng = random.Random(seed)
    got = bytearray()
    while True:
        n = rng.randrange(1, 30_000)
        piece = data.open(len(got)).peek(n)
        got += piece
        if len(piece) < n:
            break  # a short read: the end
        assert data.known_length() >= len(got)
        assert data.length is None or len(got) == len(payload)  # pending until the end
    assert bytes(got) == payload
    assert data.complete and data.length == len(payload)
    assert data.open(len(payload) - 5).peek(100) == payload[-5:]  # short read once known


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_backward_reads_after_moving_on(name: str, small_window: None) -> None:
    payload = _text(150_000, 7)
    data, _ = _derived(name, payload)
    rng = random.Random(7)
    for _ in range(40):
        start = rng.randrange(0, len(payload))
        n = rng.randrange(1, 5000)
        assert data.open(start).peek(n) == payload[start : start + n]


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_resolve_and_buffer(name: str) -> None:
    payload = _text(50_000, 3)
    data, _ = _derived(name, payload)
    assert data.resolve() == len(payload)
    assert data.buffer().getvalue() == payload


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_truncated_source_raises_end_of_data_and_resumes_after_append(name: str, small_window: None) -> None:
    payload = _text(60_000, 4)
    raw = ENCODERS[name](payload)
    bio = io.BytesIO(raw[: len(raw) // 2])
    data = pparse.DerivedData(pparse.BytesIoData(bio), name, 0, len(raw), None)
    with pytest.raises(pparse.EndOfDataException):
        data.open(0).peek(len(payload))
    with pytest.raises(pparse.EndOfDataException):
        data.resolve()
    assert data.length is None
    early = data.known_length()
    assert data.open(0).peek(early) == payload[:early]
    bio.seek(0, io.SEEK_END)
    bio.write(raw[len(raw) // 2 :])
    assert data.open(0).peek(len(payload) + 10) == payload
    assert data.length == len(payload)


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_stream_cut_short_for_good_raises_end_of_data(name: str) -> None:
    payload = _text(20_000, 5)
    raw = ENCODERS[name](payload)[:-7]
    data = pparse.DerivedData(pparse.BytesIoData(io.BytesIO(raw)), name, 0, len(raw), None)
    with pytest.raises(pparse.EndOfDataException):
        data.resolve()


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_corrupt_stream_raises_unsupported_format(name: str) -> None:
    raw = bytearray(ENCODERS[name](_text(20_000, 6)))
    for i in range(len(raw) // 3, len(raw) // 3 + 40):
        raw[i] ^= 0x5A
    data = pparse.DerivedData(pparse.BytesIoData(io.BytesIO(bytes(raw))), name, 0, len(raw), None)
    with pytest.raises(pparse.UnsupportedFormatException):
        data.resolve()


def test_stored_with_pending_length_takes_the_source_length() -> None:
    data = pparse.DerivedData(pparse.BytesIoData(io.BytesIO(b"abcdef")), "stored", 1, 4, None)
    assert data.length == 4 and data.open(0).peek(10) == b"bcde"


def test_known_length_mismatch_still_raises_value_error() -> None:
    payload = _text(10_000, 8)
    raw = zlib.compress(payload)
    data = pparse.DerivedData(pparse.BytesIoData(io.BytesIO(raw)), "zlib", 0, len(raw), len(payload) + 1)
    with pytest.raises(ValueError):
        data.buffer()


@pytest.mark.parametrize("name", ["gzip", "bzip2", "zlib"])
def test_large_known_length_is_windowed(name: str, monkeypatch: pytest.MonkeyPatch, small_window: None) -> None:
    """Every streamable codec, not only deflate-raw, now uses the bounded window for big outputs."""
    monkeypatch.setattr(pparse.DerivedData, "BUFFER_MAX", 32 << 10)
    payload = _text(120_000, 9)
    raw = ENCODERS[name](payload)
    data = pparse.DerivedData(pparse.BytesIoData(io.BytesIO(raw)), name, 0, len(raw), len(payload))
    assert data.windowed
    assert data.open(100_000).peek(50) == payload[100_000:100_050]
    assert data.open(10).peek(50) == payload[10:60]
    assert not data.is_materialized()


# ----- Range.open_ended -----


def test_open_ended_range_queries(small_window: None) -> None:
    payload = _text(80_000, 10)
    data, _ = _derived("zlib", payload)
    r = pparse.Range.open_ended(data.open(100))
    assert r.is_pending() and r.is_open_ended() and r.final_length() is None
    assert r.known_length() == 0 and r.known_left() == 0
    assert r.read(1000) == payload[100:1100]
    assert r.known_length() >= 1000 and r.is_pending()
    assert not r.ends_at(r.tell())
    d = r.dup()
    assert d.is_open_ended() and d.tell() == r.tell()
    assert r.seek(70_000) == 70_000  # no upper clamp while pending
    assert r.left() == len(payload) - 70_000  # resolves
    assert not r.is_pending() and r.final_length() == len(payload) - 100
    assert r.ends_at(len(payload)) and not r.ends_at(len(payload) - 1)
    assert r.seek(10**9) == len(payload)  # clamped once known
    assert d.length() == len(payload) - 100  # the dup sees the same data


def test_open_ended_range_over_known_data_is_fixed() -> None:
    r = pparse.Range.open_ended(pparse.BytesIoData(io.BytesIO(b"0123456789")).open(3))
    assert not r.is_pending() and r.length() == 7 and r.read(100) == b"3456789"


def test_ends_at_decodes_only_a_little(small_window: None) -> None:
    payload = _text(200_000, 11)
    data, _ = _derived("zlib", payload)
    r = pparse.Range.open_ended(data.open())
    assert not r.ends_at(0)
    assert data.known_length() < 50_000


def test_truncate_fixes_a_pending_range() -> None:
    data, _ = _derived("zlib", _text(30_000, 12))
    r = pparse.Range.open_ended(data.open())
    r.truncate(100)
    assert not r.is_open_ended() and r.length() == 100 and data.length is None


def test_range_rejects_none_length() -> None:
    with pytest.raises(ValueError):
        pparse.Range(pparse.BytesIoData(io.BytesIO(b"x")).open(), None)


def test_node_over_pending_range_has_no_length_yet() -> None:
    data, _ = _derived("gzip", _text(30_000, 13))
    node = pparse.Node.synthetic(pparse.Range.open_ended(data.open()), None)
    assert not node.has_length() and node.length() is None
    assert not node.ends_at(10)
    data.resolve()
    assert node.has_length() and node.length() == 30_000 and node.ends_at(30_000)


# ----- a parser over open-ended data -----


def _child_over_pending(name: str, payload: bytes) -> Tuple[pparse.BytesExtraction, pparse.BytesExtraction]:
    raw = ENCODERS[name](payload)
    parent = bytes_extraction(raw, f"payload.{name}")
    data = pparse.DerivedData(parent.data(), name, 0, len(raw), None)
    child = pparse.BytesExtraction(
        name="payload", reader=pparse.Range.open_ended(data.open()), provenance=pparse.Derived(parent, name, 0, len(raw))
    )
    parent.add_child(child)
    return parent, child


@pytest.mark.parametrize("name", ["zlib", "gzip", "bzip2"])
def test_pickle_parses_from_open_ended_data(name: str) -> None:
    obj = {"a": [1, 2, 3], "b": "text", "c": list(range(500))}
    _, child = _child_over_pending(name, pickle.dumps(obj, protocol=2))
    root = parse_with("thirdparty.pparse.lazy.pickle", child, "pkl")
    assert unwrap(root._value[0]._value[-1]) == obj
    assert child.data().complete


# ----- XML (document version 3) -----


def test_xml_round_trip_with_pending_length(tmp_path) -> None:
    payload = _text(40_000, 14)
    parent, child = _child_over_pending("gzip", payload)
    child.data().open(0).peek(100)  # partly decoded, still pending
    xml = pparse.save_xml_string(parent)
    assert '<pparse version="3"' in xml
    assert 'size="pending"' in xml and 'length="pending"' in xml
    got = pparse.load_xml(xml.encode()).children()[0]
    data = got.data()
    assert isinstance(data, pparse.DerivedData) and data.length is None
    assert got.open().is_pending()
    assert data.open(0).peek(len(payload) + 1) == payload
    assert data.length == len(payload) and got.open().length() == len(payload)


def test_xml_after_completion_writes_numbers() -> None:
    payload = _text(5_000, 15)
    parent, child = _child_over_pending("zlib", payload)
    child.data().resolve()
    xml = pparse.save_xml_string(parent)
    assert "pending" not in xml and '<pparse version="2"' in xml
    got = pparse.load_xml(xml.encode()).children()[0]
    assert got.data().length == len(payload)


def test_pending_document_validates_against_xsd(tmp_path) -> None:
    etree = pytest.importorskip("lxml.etree")
    from importlib import resources

    parent, _ = _child_over_pending("bzip2", _text(5_000, 16))
    xsd = resources.files("thirdparty.pparse.data") / "pparse-1.xsd"
    schema = etree.XMLSchema(etree.parse(str(xsd)))
    doc = etree.fromstring(pparse.save_xml_string(parent).encode())
    assert schema.validate(doc), schema.error_log


# ----- audit -----


def test_audit_accepts_pending_over_derived_data() -> None:
    parent, child = _child_over_pending("zlib", pickle.dumps({"x": 1}, protocol=2))
    parse_with("thirdparty.pparse.lazy.pickle", child, "pkl")
    report = audit(parent)
    assert not report.pending, str(report)


def test_audit_flags_pending_over_other_data() -> None:
    class Endless(pparse.BytesIoData):
        """In-memory data that does not know its length (like a pipe)."""

        def __init__(self, raw: bytes) -> None:
            super().__init__(io.BytesIO(raw))
            self.length = None

    data = Endless(b"0123456789")
    extraction = pparse.BytesExtraction(name="pipe", reader=pparse.Range.open_ended(data.open()))
    report = audit(extraction)
    assert report.pending and "Endless" in report.pending[0][1] and not report.ok


# ----- truncation is EndOfDataException, never a format error -----


@pytest.mark.parametrize("name", sorted(ENCODERS))
@pytest.mark.parametrize("known", [False, True])
def test_every_truncation_raises_only_end_of_data(name: str, known: bool) -> None:
    """Cut the source at every byte (including between members): only EndOfDataException."""
    payload = _text(3000, 17)
    raw = ENCODERS[name](payload)
    for cut in range(len(raw)):
        data = pparse.DerivedData(
            pparse.BytesIoData(io.BytesIO(raw[:cut])), name, 0, len(raw), len(payload) if known else None
        )
        with pytest.raises(pparse.EndOfDataException):
            data.open(0).peek(len(payload) + 1)
            data.resolve()
