"""Field transforms, spliced transform inputs, field probing and safety limits (PLAN-checkpoints-3-paths §4-§6, §9).

Data is generated here (stdlib zlib/gzip/bz2 create only).
"""

from __future__ import annotations

import bz2
import gzip
import io
import json
import lzma
import random
import struct
import zlib
from pathlib import Path

import pytest
from pparse_fixtures import bytes_extraction

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib import checkpoints as cpmod
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.checkpoints import CheckpointPolicy
from thirdparty.pparse.lib.data import DerivedData, SplicedData


def _text(n: int, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    words = [bytes(rng.choice(b"abcdefghij") for _ in range(rng.randrange(2, 9))) for _ in range(400)]
    out = bytearray()
    while len(out) < n:
        out += rng.choice(words) + b" "
    return bytes(out[:n])


BODY = _text(400_000, 5)
Z = zlib.compress(BODY, 6)


# ----- derive_field over a range -----


def test_field_range_becomes_a_derived_child_and_round_trips() -> None:
    raw = b"HEADER--" + Z + b"--TRAILER"
    ex = bytes_extraction(raw, "f.bin")
    child = pparse.derive_field(ex, "zlib", pparse.Range(ex.data().open(8), len(Z)), length=len(BODY))
    assert child.name() == "f.bin@8.zlib" and child.open().peek(len(BODY) + 1) == BODY
    assert isinstance(child.provenance(), pparse.Derived) and audit(ex).ok
    loaded = pparse.load_xml(pparse.save_xml_string(ex, inline_buffer_max=1 << 20).encode())
    assert loaded.children()[0].open().peek(100) == BODY[:100]


def test_parser_derive_uses_the_node_range() -> None:
    raw = b"x" * 10 + Z
    ex = bytes_extraction(raw, "f.bin")
    parser = pparse.default_registry().parser("thirdparty.pparse.lazy.json")()(ex, "json")
    node = pparse.Node.synthetic(pparse.Range(ex.data().open(10), len(Z)), pparse.UNLOADED_VALUE, len(Z))
    child = parser.derive(node, "zlib")
    assert child.name() == "f.bin@a.zlib" and child.open().peek(50) == BODY[:50]


def test_field_range_must_be_in_the_extraction() -> None:
    ex = bytes_extraction(Z, "f.bin")
    other = bytes_extraction(Z, "g.bin")
    with pytest.raises(ValueError):
        pparse.derive_field(ex, "zlib", pparse.Range(other.data().open(0), len(Z)))


# ----- spliced inputs (PNG-like chunks), growing -----


def _chunked(stream: bytes, size: int) -> tuple:
    """A chunk file: each piece of ``stream`` behind an 8-byte header, with junk between."""
    out, pieces = bytearray(b"CHNKFILE"), []
    for i in range(0, len(stream), size):
        part = stream[i : i + size]
        out += struct.pack(">I", len(part)) + b"IDAT"
        pieces.append((len(out), len(part)))
        out += part + b"\xee" * 7
    return bytes(out), pieces


def test_spliced_input_grows_and_checkpoints_use_spliced_coordinates() -> None:
    raw, pieces = _chunked(Z, 20_000)
    ex = bytes_extraction(raw, "img.chunks")
    spliced = SplicedData(ex.data())
    old = cpmod.set_default_policy(CheckpointPolicy(persist=True, spacing=64 << 10, min_stream=0))
    try:
        third = len(pieces) // 3
        for off, n in pieces[:third]:
            spliced.add(off, n)
        child = pparse.derive_field(ex, "zlib", spliced, name="img.zlib")
        data = child.data()
        with pytest.raises(pparse.EndOfDataException):
            child.open().peek(len(BODY))
        got = data.known_length()
        assert 0 < got < len(BODY) and child.open().peek(got) == BODY[:got]
        for off, n in pieces[third:]:
            spliced.add(off, n)
        spliced.finalize()
        assert child.open().peek(len(BODY) + 1) == BODY
    finally:
        cpmod.set_default_policy(old)
    idx = data.index
    assert idx.checkpoints and all(cp.in_bit // 8 < spliced.length for cp in idx.checkpoints)
    fresh = DerivedData(spliced, "zlib", 0, spliced.length, None, index=idx, policy=CheckpointPolicy())
    last = idx.checkpoints[-1]
    assert fresh._bytes_at(last.out, 1000) == BODY[last.out : last.out + 1000]
    assert fresh.stats()["persistent_restores"] == 1
    assert audit(ex).ok
    loaded = pparse.load_xml(pparse.save_xml_string(ex, inline_buffer_max=1 << 20).encode())
    assert [c.name() for c in loaded.children()] == ["img.zlib.input"]
    assert loaded.children()[0].children()[0].open().peek(64) == BODY[:64]


# ----- codec sniffing and field probing -----


@pytest.mark.parametrize(
    "make,codec",
    [
        (lambda b: gzip.compress(b, mtime=0), "gzip"),
        (lambda b: zlib.compress(b), "zlib"),
        (lambda b: bz2.compress(b), "bzip2"),
        (lambda b: lzma.compress(b), "xz"),
    ],
    ids=["gzip", "zlib", "bzip2", "xz"],
)
def test_sniff_codec_confirms_by_decoding(make, codec: str) -> None:
    assert pparse.sniff_codec(make(BODY)[: 64 * 1024]) == codec


def test_sniff_codec_rejects_weak_magic_and_names_zstd() -> None:
    assert pparse.sniff_codec(b"\x78\x9c" + bytes(random.Random(1).getrandbits(8) for _ in range(4000))) is None
    assert pparse.sniff_codec(b"\x28\xb5\x2f\xfd" + bytes(100)) == "zstd"
    assert pparse.sniff_codec(b"plain text" * 100) is None


def _safetensors_with_blob(blob: bytes) -> bytes:
    header = json.dumps({"blob": {"dtype": "U8", "shape": [len(blob)], "data_offsets": [0, len(blob)]}}).encode()
    return struct.pack("<Q", len(header)) + header + blob


def test_scan_probe_fields_derives_and_parses_a_compressed_field(tmp_path: Path) -> None:
    from thirdparty.pparse.scan.scanner import ScanConfig, Scanner

    rng = random.Random(2)
    doc = {"values": [rng.random() for _ in range(5000)]}
    (tmp_path / "m.safetensors").write_bytes(_safetensors_with_blob(gzip.compress(json.dumps(doc).encode(), mtime=0)))
    off_config = Scanner(ScanConfig()).scan(str(tmp_path))
    assert not any("@" in p for p in off_config.extractions)  # off by default

    result = Scanner(ScanConfig.from_dict({"probe_fields": True, "probe_fields_min": "1K"})).scan(str(tmp_path))
    derived = [p for p in result.extractions if p.endswith(".gzip")]
    assert len(derived) == 1 and "m.safetensors@" in derived[0]
    js = result.extractions[derived[0]]  # the derived child is the decoded field: probed and parsed as JSON
    assert json.loads(js.open().peek(10**7)) == doc
    from pparse_fixtures import unwrap

    assert unwrap(js.results()["json"]) == doc


# ----- safety limits -----


def test_nested_gzip_beyond_the_depth_limit_is_refused() -> None:
    payload = b"core"
    for _ in range(10):
        payload = gzip.compress(payload, mtime=0)
    data: object = pparse.BytesIoData(io.BytesIO(payload))
    depth = 0
    with pytest.raises(pparse.UnsupportedFormatException, match="transform depth limit"):
        for _ in range(10):
            data = DerivedData(data, "gzip", 0, None, None)
            depth += 1
            data.resolve()
    assert depth == CheckpointPolicy().max_transform_depth


def test_bzip2_of_zeros_trips_the_ratio_limit() -> None:
    raw = bz2.compress(bytes(16 << 20))
    data = DerivedData(pparse.BytesIoData(io.BytesIO(raw)), "bzip2", 0, len(raw), None)
    with pytest.raises(pparse.UnsupportedFormatException, match="suspected compression bomb"):
        data._bytes_at(0, 16 << 20)


def test_ratio_limit_is_per_codec_and_configurable() -> None:
    raw = zlib.compress(bytes(8 << 20), 9)  # about 1000:1, under DEFLATE's 1032:1
    src = pparse.BytesIoData(io.BytesIO(raw))
    assert len(DerivedData(src, "zlib", 0, len(raw), None)._bytes_at(0, 8 << 20)) == 8 << 20
    strict = CheckpointPolicy(max_ratio={"zlib": 100})
    with pytest.raises(pparse.UnsupportedFormatException, match="more than 100:1"):
        DerivedData(src, "zlib", 0, len(raw), None, policy=strict)._bytes_at(0, 8 << 20)


def test_repeat_detection_refuses_a_transform_with_its_enclosing_input() -> None:
    raw = zlib.compress(BODY)
    outer = DerivedData(pparse.BytesIoData(io.BytesIO(raw)), "stored", 0, len(raw), None)  # identity
    inner = DerivedData(outer, "zlib", 0, len(raw), None)
    with pytest.raises(pparse.UnsupportedFormatException, match="repeated transform"):
        inner._bytes_at(0, 10)
    allowed = DerivedData(outer, "zlib", 0, len(raw), None, policy=CheckpointPolicy(repeat_check=False))
    assert allowed._bytes_at(0, 10) == BODY[:10]


def test_audit_transform_check_reports_depth_over_the_policy() -> None:
    raw = gzip.compress(gzip.compress(BODY, mtime=0), mtime=0)
    ex = bytes_extraction(raw, "x.gz.gz")
    from thirdparty.pparse.lib.derive import derive_payload

    inner = derive_payload(derive_payload(ex, "x.gz", "gzip"), "x", "gzip")
    assert audit(ex).ok
    inner.data().policy = CheckpointPolicy(max_transform_depth=1)
    report = audit(ex)
    assert any("nested transforms" in p for _, p in report.checkpoints)
