"""Zip parser (``thirdparty.pparse.lazy.zip``): entry layouts, data descriptors and zip64."""

from __future__ import annotations

import io
import struct
import zipfile
from typing import Any, Dict

import pytest
from pparse_fixtures import _Unseekable, bytes_extraction, parse_with, zip64_end_records, zip_bytes

import thirdparty.pparse.lib as pparse

FILES = {"a/x.txt": b"hello" * 2000, "empty": b"", "b.bin": bytes(range(256)) * 10, "last-empty": b""}

COMPRESSIONS = [pytest.param(zipfile.ZIP_STORED, id="stored"), pytest.param(zipfile.ZIP_DEFLATED, id="deflated")]
DESCRIPTORS = [pytest.param(True, id="descriptor"), pytest.param(False, id="sizes-in-header")]


def _entries(blob: bytes) -> Dict[str, Any]:
    root = parse_with("thirdparty.pparse.lazy.zip", bytes_extraction(blob, "z.zip"), "zip")
    return {e._value["fname"]: e._value for e in root._value}


def _contents(blob: bytes) -> Dict[str, bytes]:
    return {name: meta["decomp_data"].value.getvalue() for name, meta in _entries(blob).items()}


def _zip64_bytes(files: Dict[str, bytes], compression: int, streamed: bool) -> bytes:
    """Every entry written with ``force_zip64``: 0xFFFFFFFF sizes in the local header, the real
    sizes in the zip64 extra field and, when streamed, a 24-byte data descriptor."""
    stream: Any = _Unseekable() if streamed else io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=compression) as zf:
        for name, data in files.items():
            with zf.open(name, "w", force_zip64=True) as fobj:
                fobj.write(data)
    return stream.buf.getvalue() if streamed else stream.getvalue()


@pytest.mark.parametrize("descriptor", DESCRIPTORS)
@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_entry_layouts(compression: int, descriptor: bool) -> None:
    assert _contents(zip_bytes(FILES, compression, data_descriptors=descriptor)) == FILES


@pytest.mark.parametrize("streamed", [pytest.param(True, id="streamed"), pytest.param(False, id="seekable")])
@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_zip64_entries(compression: int, streamed: bool) -> None:
    blob = _zip64_bytes(FILES, compression, streamed)
    entries = _entries(blob)
    assert {name: meta["decomp_data"].value.getvalue() for name, meta in entries.items()} == FILES
    for name, meta in entries.items():
        assert meta["zip64"] is True
        assert 0xFFFFFFFF not in (meta["comp_size"], meta["uncomp_size"])
        if streamed:
            desc = meta["zip_desc"]
            assert (desc["uncomp_size"], desc["crc32"]) == (len(FILES[name]), zipfile.crc32(FILES[name]))


def test_zip64_local_header_with_only_marked_size() -> None:
    """Writers that put only the marked field in the zip64 extra (not both sizes) still parse."""
    data = b"stored-bytes" * 10
    blob = bytearray(zip_bytes({"m": data}, zipfile.ZIP_STORED, data_descriptors=False))
    nlen, xlen = struct.unpack_from("<HH", blob, 26)
    assert xlen == 0
    struct.pack_into("<I", blob, 22, 0xFFFFFFFF)  # uncompressed size -> zip64 marker
    struct.pack_into("<H", blob, 28, 12)
    extra = struct.pack("<HHQ", 1, 8, len(data))
    blob[30 + nlen : 30 + nlen] = extra
    meta = _entries(bytes(blob))["m"]
    assert meta["zip64"] is True and meta["uncomp_size"] == len(data) == meta["comp_size"]
    assert meta["decomp_data"].value.getvalue() == data


def test_zip64_end_records() -> None:
    """Archives whose end records are zip64 (torch.save) parse; the parser stops at the central directory."""
    blob = zip64_end_records(zip_bytes(FILES, zipfile.ZIP_STORED, data_descriptors=True))
    assert _contents(blob) == FILES


def test_zip64_marker_without_extra_field_is_an_error() -> None:
    import thirdparty.pparse.lib as pparse

    blob = bytearray(zip_bytes({"m": b"abc"}, zipfile.ZIP_STORED, data_descriptors=False))
    struct.pack_into("<I", blob, 22, 0xFFFFFFFF)
    with pytest.raises(pparse.UnsupportedFormatException, match="zip64 size marker"):
        _entries(bytes(blob))


# ----- stored entries ended by a data descriptor (no central directory needed) -----

SIG = b"PK\x07\x08"


def _decoy(payload_before: bytes) -> bytes:
    """A fake descriptor whose sizes match the data before it but whose CRC does not."""
    n = len(payload_before)
    return SIG + struct.pack("<III", (zipfile.crc32(payload_before) ^ 1) & 0xFFFFFFFF, n, n)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(bytes(range(256)) * 20 + SIG + bytes(range(256)) * 20, id="signature-inside"),
        pytest.param(SIG + b"after", id="signature-first"),
        pytest.param(b"x" * 100 + _decoy(b"x" * 100) + b"y" * 50, id="decoy-descriptor"),
        pytest.param(b"tail" + SIG[:3], id="partial-signature-at-end"),
    ],
)
@pytest.mark.parametrize("zip64", [False, True])
def test_stored_descriptor_entry_with_signature_bytes_in_data(payload: bytes, zip64: bool) -> None:
    files = {"a.bin": payload, "b.txt": b"second"}
    blob = _zip64_bytes(files, zipfile.ZIP_STORED, True) if zip64 else zip_bytes(files, zipfile.ZIP_STORED, True)
    assert _contents(blob) == files


def test_truncated_streamed_zip_keeps_complete_entries() -> None:
    """Forward parsing: cut before the central directory, every complete entry is still read."""
    files = {f"e{i}": bytes([i]) * (300 + i) + SIG + b"z" * i for i in range(5)}
    blob = zip_bytes(files, zipfile.ZIP_STORED, True)
    cut = blob.index(b"PK\x01\x02")  # start of the central directory
    import thirdparty.pparse.lib as pparse

    factory = pparse.default_registry().parser("thirdparty.pparse.lazy.zip")
    root = factory()(bytes_extraction(blob[:cut], "z.zip"), "zip").new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()  # "no more data *now*" at the cut ...
    got = {e._value["fname"]: e._value["decomp_data"].value.getvalue() for e in root._value}
    assert got == files  # ... but every complete entry is already parsed


# ----- entries on DerivedData (format version 2, PLAN-checkpoints-3-paths §7) -----


def _big_text(n: int) -> bytes:
    import random

    rng = random.Random(9)
    words = [bytes(rng.choice(b"abcdefghij") for _ in range(rng.randrange(2, 9))) for _ in range(400)]
    out = bytearray()
    while len(out) < n:
        out += rng.choice(words) + b" "
    return bytes(out[:n])


def test_parse_does_not_inflate_entries() -> None:
    payload = _big_text(300_000)
    blob = zip_bytes({"a.txt": payload, "b.txt": b"tail"}, zipfile.ZIP_DEFLATED, data_descriptors=False)
    extraction = bytes_extraction(blob, "x.zip")  # sizes in the local headers: the end needs no decoding
    root = parse_with("thirdparty.pparse.lazy.zip", extraction, "zip")
    entries = {e.value["fname"]: e.value for e in root.value}
    child = extraction.children()[entries["a.txt"]["data_child"]]
    assert child.data().stats()["decoded"] == 0 and not entries["a.txt"]["decomp_data"].is_loaded()
    assert entries["a.txt"]["decomp_data"].value.getvalue() == payload  # loads from its own range
    assert pparse.locate(entries["a.txt"]["decomp_data"]).steps[2].codec == "deflate-raw"


@pytest.mark.parametrize("persist", [True, False], ids=["persist", "no-persist"])
def test_midway_save_inside_a_deflate_entry_resumes(persist: bool, tmp_path) -> None:
    from thirdparty.pparse.lib import checkpoints as cpmod
    from thirdparty.pparse.lib.checkpoints import CheckpointPolicy

    payload = _big_text(1_500_000)
    blob = zip_bytes({"big.txt": payload, "after.txt": b"after"}, zipfile.ZIP_DEFLATED, data_descriptors=True)
    path = tmp_path / "x.zip"
    cut = blob.index(b"after.txt") // 2  # inside big.txt's deflate data: its sizes are only in the descriptor
    path.write_bytes(blob[:cut])
    old = cpmod.set_default_policy(CheckpointPolicy(persist=persist, spacing=128 << 10, min_stream=0))
    try:
        data = pparse.FileData(path=str(path))
        ex = pparse.BytesExtraction(name="x.zip", reader=pparse.Range(data.open(), data.length))
        root = pparse.default_registry().parser("thirdparty.pparse.lazy.zip")()(ex, "zip").new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        state = pparse.save_xml_string(ex, fidelity="resume")
    finally:
        cpmod.set_default_policy(old)
    assert ("<frontier " in state) == persist

    path.write_bytes(blob)
    loaded = pparse.load_xml(state.encode(), allow_append=True)
    resumed = loaded.results()["zip"]
    resumed.load()
    entries = {e.value["fname"]: e.value for e in resumed.value}
    assert sorted(entries) == ["after.txt", "big.txt"]
    big = loaded.children()[entries["big.txt"]["data_child"]].data()
    decoded = big.stats()["decoded"]
    if persist:
        frontier = big.index.frontier
        assert frontier is not None and decoded <= len(payload) - frontier.out + pparse.DerivedData.IN_CHUNK
    else:
        assert decoded >= len(payload)  # no frontier: the entry is decoded from its start
    assert entries["big.txt"]["decomp_data"].value.getvalue() == payload
    assert entries["after.txt"]["decomp_data"].value.getvalue() == b"after"


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
@pytest.mark.parametrize("descriptor", DESCRIPTORS)
@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_format_v2_round_trip_is_audit_clean(compression: int, descriptor: bool, fidelity: str) -> None:
    """Entries as child extractions (format_version 2): the audit is clean before and after an XML round trip."""
    from pparse_fixtures import roundtrip

    from thirdparty.pparse.lib.audit import audit

    ex = bytes_extraction(zip_bytes(FILES, compression, data_descriptors=descriptor), "z.zip")
    root = parse_with("thirdparty.pparse.lazy.zip", ex, "zip")
    assert {e._value["fname"]: e._value["decomp_data"].value.getvalue() for e in root._value} == FILES
    report = audit(ex)
    assert report.ok, report
    first, imported, second = roundtrip(ex, fidelity=fidelity)
    assert 'format_version="2"' in first and first == second
    report = audit(imported)
    assert report.ok, report
