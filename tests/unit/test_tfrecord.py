"""TFRecord tests using the independently verified lab vectors."""
from __future__ import annotations

import gzip
import io
import struct
import zlib
from pathlib import Path

import pytest
from fixtures_tfrecord import TFRECORD_OPAQUE
from pparse_fixtures import bytes_extraction
from test_xml_parsers import roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tfrecord import MODULE, configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.crc32c import crc32c, mask_crc32c
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.tfrecord import TfRecord



def frame(payload: bytes) -> bytes:
    length = struct.pack("<Q", len(payload))
    return length + struct.pack("<I", mask_crc32c(crc32c(length))) + payload + struct.pack(
        "<I", mask_crc32c(crc32c(payload))
    )


def test_known_checksums_and_opaque_frames() -> None:
    assert crc32c(b"123456789") == 0xE3069283
    assert crc32c(b"456789", crc32c(b"123")) == 0xE3069283
    assert frame(b"") + frame(b"\xff\0raw") == TFRECORD_OPAQUE
    view = TfRecord(tolerant=False).from_bytesio(io.BytesIO(TFRECORD_OPAQUE))
    assert [record["offset"] for record in view.records] == [0, 16]
    assert [record["checksum"] for record in view.records] == ["verified", "verified"]
    assert bytes(view.payload(1).read(50)) == b"\xff\0raw"
    assert view.coverage()["framing_bytes"] == 32
    assert view.coverage()["payload_bytes"] == 5
    assert TfRecord().from_bytesio(io.BytesIO()).records == []


def test_probe_ranks_and_validation() -> None:
    def rank(doc: bytes, size: int | None, name: str = "x.bin") -> Rank | None:
        match = probe(ProbeInput(name, name, size, doc))
        return match.rank if match else None

    big = frame(b"a" * 8192)
    assert rank(big[:4096], len(big)) == Rank.STRUCTURE
    assert rank(big[:4096], None) is None
    assert rank(big[:4096], None, "data.tfrec") == Rank.EXTENSION
    assert rank(TFRECORD_OPAQUE, len(TFRECORD_OPAQUE)) == Rank.STRUCTURE
    assert rank(TFRECORD_OPAQUE[:11] + b"X" + TFRECORD_OPAQUE[12:], len(TFRECORD_OPAQUE)) is None
    assert rank(TFRECORD_OPAQUE[:15] + b"X", len(TFRECORD_OPAQUE)) is None
    assert rank(b"", 0, "data.tfrecord") == Rank.EXTENSION


def test_damage_is_bounded() -> None:
    bad_payload = TFRECORD_OPAQUE[:15] + b"X" + TFRECORD_OPAQUE[16:]
    view = TfRecord(tolerant=False).from_bytesio(io.BytesIO(bad_payload))
    assert [record["checksum"] for record in view.records] == ["mismatch", "verified"]
    bad_length = TFRECORD_OPAQUE[:20] + b"X" + TFRECORD_OPAQUE[21:]
    view = TfRecord(tolerant=False).from_bytesio(io.BytesIO(bad_length))
    assert len(view.records) == 1
    assert view.coverage()["opaque_suffix"]["length"] == 21
    length = struct.pack("<Q", (1 << 64) - 1)
    huge = length + struct.pack("<I", mask_crc32c(crc32c(length)))
    view = TfRecord(tolerant=False).from_bytesio(io.BytesIO(huge))
    assert view.coverage()["opaque_suffix"]["evidence"] == "record size exceeds limit"


@pytest.mark.parametrize("cut", [1, 15, 16, 20, 28, 30, 33, 36])
def test_resume(cut: int) -> None:
    raw = bytes_extraction(TFRECORD_OPAQUE, "records").data()
    data = pparse.SplicedData(raw)
    data.add(0, cut)
    parser = configure_pparser().from_reader(pparse.Range.open_ended(data.open()))
    root = parser.new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    data.add(cut, len(TFRECORD_OPAQUE) - cut)
    data.finalize()
    root.load()
    assert [record.value["checksum"] for record in root.value["records"]] == ["verified", "verified"]
    assert root.value["pending"] is None


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_audit_xml_and_window(fidelity: str) -> None:
    data = bytes_extraction(b"head" + TFRECORD_OPAQUE + b"tail", "outer").data()
    parser = configure_pparser().from_reader(pparse.Range(data.open(4), len(TFRECORD_OPAQUE)))
    root = parser.new_result_root()
    root.load()
    assert root.value["records"][0].value["offset"] == 0
    first, _, second = roundtrip(parser.source(), fidelity=fidelity)
    assert first == second
    report = audit(parser.source())
    assert report.ok, str(report)


@pytest.mark.parametrize("codec", ["raw", "gz", "zlib"])
def test_event_graph_scanner(codec: str, tmp_path: Path) -> None:
    marker = frame(b"\x1a\x0dbrain.Event:2\x52\x08\x0a\x06writer")
    graph = b"\x0a\x03abc"
    doc = marker + frame(b"\x10\x05\x22\x05" + graph) + frame(b"\x4a\x05" + graph)
    if codec == "gz":
        wire = gzip.compress(doc)
    elif codec == "zlib":
        wire = zlib.compress(doc)
    else:
        wire = doc
    name = "events.out.tfevents.test" + ("" if codec == "raw" else f".{codec}")
    (tmp_path / name).write_bytes(wire)
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    ex = next(ex for ex in result.extractions.values() if "tfrecord" in ex.results())
    root = ex.results()["tfrecord"]
    assert root.value["event_version"] == 2
    assert root.value["records"][0].value["event"]["writer"] == "writer"
    children = [child for child in ex.children() if child.name().endswith("GraphDef.pb")]
    assert len(children) == 2
    assert all(bytes(child.open().peek(20)) == graph for child in children)
    assert all(child.results()["protobuf"].value["_unknown_fields"][0]["length"] == 3 for child in children)
    assert MODULE in pparse.default_registry().parsers()


def test_partial_xml_resume(tmp_path: Path) -> None:
    path = tmp_path / "partial.tfrecord"
    path.write_bytes(TFRECORD_OPAQUE[:30])
    partial = pparse.FileData(path=str(path))
    parser = configure_pparser().from_reader(pparse.Range(partial.open(), partial.length))
    root = parser.new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    assert root._value["pending"]["length"] == 2
    encoded = pparse.save_xml_string(parser.source(), fidelity="resume")
    path.write_bytes(TFRECORD_OPAQUE)
    imported = pparse.load_xml(encoded.encode(), allow_append=True)
    resumed = imported.results()["tfrecord"]
    assert len(resumed._value["records"]) == 2
    resumed.load()
    assert [rec.value["checksum"] for rec in resumed.value["records"]] == ["verified", "verified"]


def test_checksum_budget_leaves_large_payload_lazy() -> None:
    raw = frame(b"x" * 8192) + frame(b"y")
    extraction = bytes_extraction(raw, "large.tfrecord")
    data = extraction.data()
    read = data.peek
    sizes = []

    def track(cursor: pparse.Cursor, size: int) -> bytes:
        sizes.append(size)
        return read(cursor, size)

    data.peek = track
    root = configure_pparser(checksum_bytes=1)(extraction).new_result_root()
    root.load()
    assert [rec.value["checksum"] for rec in root.value["records"]] == ["unverified", "verified"]
    assert max(sizes) <= 12
