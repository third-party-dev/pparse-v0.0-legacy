"""Zip parser (``thirdparty.pparse.lazy.zip``): entry layouts, data descriptors and zip64."""

from __future__ import annotations

import io
import struct
import zipfile
from typing import Any, Dict

import pytest

from pparse_fixtures import _Unseekable, bytes_extraction, parse_with, zip64_end_records, zip_bytes

FILES = {"a/x.txt": b"hello" * 2000, "empty": b"", "b.bin": bytes(range(256)) * 10, "last-empty": b""}

COMPRESSIONS = [pytest.param(zipfile.ZIP_STORED, id="stored"), pytest.param(zipfile.ZIP_DEFLATED, id="deflated")]
DESCRIPTORS = [pytest.param(True, id="descriptor"), pytest.param(False, id="sizes-in-header")]


def _entries(blob: bytes) -> Dict[str, Any]:
    root = parse_with("thirdparty.pparse.lazy.zip", bytes_extraction(blob, "z.zip"), "zip")
    return {e._value["fname"]: e._value for e in root._value}


def _contents(blob: bytes) -> Dict[str, bytes]:
    return {name: meta["decomp_data"]._value.getvalue() for name, meta in _entries(blob).items()}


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
    assert {name: meta["decomp_data"]._value.getvalue() for name, meta in entries.items()} == FILES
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
    assert meta["decomp_data"]._value.getvalue() == data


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
