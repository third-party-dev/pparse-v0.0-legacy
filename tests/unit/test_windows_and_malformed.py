"""Session C review fixes: parsers stay inside their extraction's window, nested pending
payloads decode, a cut between members is "not yet", and malformed headers are format errors.

All data is generated here (fixture writers; stdlib codecs only to create inputs).
"""

from __future__ import annotations

import bz2
import gzip
import io
import random
import struct
from pathlib import Path
from typing import Any

import pytest
from fixtures_tar import BLOCK, tar_bytes
from fixtures_xz import xz_bytes
from pparse_fixtures import bytes_extraction, parse_with

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gzip.container import GzipContainer
from thirdparty.pparse.lazy.sevenzip import meta as sz_meta
from thirdparty.pparse.lazy.tar.container import entry_extraction, tar_root
from thirdparty.pparse.lazy.xz.container import XzContainer
from thirdparty.pparse.lib.data import DerivedData
from thirdparty.pparse.view.xz import Xz

BZIP2 = "thirdparty.pparse.lazy.bzip2"
GZIP = "thirdparty.pparse.lazy.gzip"
TAR = "thirdparty.pparse.lazy.tar"
XZ = "thirdparty.pparse.lazy.xz"


def _window(outer: bytes, start: int, length: int, name: str) -> Any:
    """``outer[start:start+length]`` as a ``Slice`` child: the bytes after it belong to someone else."""
    parent = bytes_extraction(outer, "outer.bin")
    return pparse.BytesExtraction.child_of(
        parent, name, pparse.Range(parent.data().open(start), length), provenance=pparse.Slice(parent, start, length)
    )


# ----- a stream nested in a container stops at its window -----


def test_bzip2_in_a_window_does_not_take_the_next_files_stream() -> None:
    a, b = bz2.compress(b"first " * 100), bz2.compress(b"second " * 100)
    ex = _window(a + b, 0, len(a), "a.bz2")
    stream = parse_with(BZIP2, ex, "bz").value["streams"][0]
    stream.value["blocks"].load()
    assert stream.value["next"] is None and stream.value["trailing_bytes"] == 0
    assert ex.children()[0].open().peek(10**6) == b"first " * 100


@pytest.mark.parametrize("gap", [b"", bytes(8)], ids=["adjacent", "zeros-after"])
def test_xz_in_a_window_does_not_take_the_next_files_stream_or_padding(gap: bytes) -> None:
    a, b = xz_bytes([b"one" * 50], 1), xz_bytes([b"two" * 50], 1)
    ex = _window(a + gap + b, 0, len(a), "a.xz")
    stream = parse_with(XZ, ex, "xz").value["streams"][0]
    stream.value["blocks"].load()
    v = stream.value
    assert v["next"] is None and v["padding"] == 0 and v["trailing_bytes"] == 0 and v["footer"] is not None


def test_tar_cut_inside_its_window_keeps_the_member_partial_and_bounded() -> None:
    content = bytes(range(256)) * 8
    tar = tar_bytes([{"path": "f", "data": content}], "ustar")
    cut = BLOCK + 1000
    ex = _window(tar[:cut] + b"Z" * 4096, 0, cut, "t.tar")  # the outer data goes on past the cut
    entry = tar_root(ex)._value["entries"][0].value
    assert entry["status"] == "partial"
    child = entry_extraction(ex, entry)
    assert child.open().peek(1 << 16) == content[:1000]


# ----- a payload of a payload (pending source length) -----


def test_gzip_inside_an_xz_payload_decodes_while_the_xz_length_is_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DerivedData, "IN_CHUNK", 1024)  # decode in small steps so the xz payload stays pending
    content = random.Random(5).getrandbits(8 * 65536).to_bytes(65536, "little")
    ex = bytes_extraction(xz_bytes([gzip.compress(content, mtime=0)], 1), "p.gz.xz")
    xz = XzContainer()
    payload = xz.open_entry(ex, next(xz.entries(ex)))
    gz = GzipContainer()
    entry = next(gz.entries(payload))
    assert payload.open().is_pending()  # the gzip payload is derived over a window whose end is unknown
    assert gz.read(payload, entry, 1 << 20) == content

    state = pparse.save_xml_string(ex, inline_buffer_max=1 << 20)
    assert 'length="pending"' in state  # the gzip payload's source window runs to the end of a pending payload
    imported = pparse.load_xml(state.encode())
    inner = imported.children()[0].children()[0]
    assert inner.open().peek(1 << 20) == content


# ----- a cut between members is "not yet", and resumes -----


def test_gzip_cut_one_byte_into_the_next_member_waits_then_resumes(tmp_path: Path) -> None:
    a, b = gzip.compress(b"A" * 1000, mtime=0), gzip.compress(b"B" * 1000, mtime=0)
    path = tmp_path / "x.gz"
    path.write_bytes((a + b)[: len(a) + 1])
    data = pparse.FileData(path=str(path))
    ex = pparse.BytesExtraction(name="x.gz", reader=pparse.Range(data.open(), data.length))
    root = pparse.default_registry().parser(GZIP)()(ex, "gzip").new_result_root()
    root.load()
    first = root.value["members"][0].value
    with pytest.raises(pparse.EndOfDataException):
        first["next"].load()  # one byte of a member header is a cut, not trailing garbage
    state = pparse.save_xml_string(ex, fidelity="resume")

    path.write_bytes(a + b)
    resumed = pparse.load_xml(state.encode(), allow_append=True).results()["gzip"]
    resumed.load()
    nxt = resumed.value["members"][0].value["next"]
    nxt.load()
    second = nxt.value["member"]
    assert second is not None and second.value["index"] == 1


def test_bzip2_cut_inside_the_next_stream_header_is_end_of_data() -> None:
    a, b = bz2.compress(b"first " * 100), bz2.compress(b"second " * 100)
    ex = bytes_extraction(a + b[:2], "x.bz2")
    stream = parse_with(BZIP2, ex, "bz").value["streams"][0]
    with pytest.raises(pparse.EndOfDataException):
        stream.value["blocks"].load()


# ----- recover mode and malformed metadata -----


def test_recover_mode_finds_the_end_marker_after_a_corrupt_last_header() -> None:
    raw = bytearray(tar_bytes([{"path": "a", "data": b"x" * 10}, {"path": "b", "data": b"y" * 10}], "ustar"))
    second = 2 * BLOCK
    raw[second : second + 1] = b"?"  # breaks the second header's checksum
    ex = bytes_extraction(bytes(raw), "t.tar")
    root = pparse.default_registry().parser(TAR)(recover=True)(ex, "tar").new_result_root()
    root.load()  # used to scan past the end marker to EOF
    assert root._value["end"] is not None and len(root._value["recovered"]) == 1


@pytest.mark.parametrize(
    "records",
    [{"size": "abc"}, {"uid": ""}, {"mtime": "noon"}, {"GNU.sparse.realsize": "1e3", "GNU.sparse.map": "0,1"}],
    ids=["size", "uid", "mtime", "sparse-realsize"],
)
def test_malformed_pax_numbers_are_format_errors(records: dict) -> None:
    ex = bytes_extraction(tar_bytes([{"path": "a", "data": b"x", "pax": records}], "pax"), "t.tar")
    with pytest.raises(pparse.UnsupportedFormatException):
        parse_with(TAR, ex, "tar")


# 7z headers: PackInfo (1 stream of 5 bytes), one Copy folder, then the part under test.
_PACK = bytes([0x01, 0x04, 0x06, 0x00, 0x01, 0x09, 0x05, 0x00])
_FOLDER = bytes([0x07, 0x0B, 0x01, 0x00, 0x01, 0x01, 0x00])


@pytest.mark.parametrize(
    "tail",
    [
        bytes([0x00, 0x00, 0x00]),  # UnpackInfo without kCodersUnpackSize
        bytes([0x0C, 0x05, 0x00, 0x08, 0x0D, 0x03, 0x00, 0x00, 0x00]),  # 3 substreams, no kSize
    ],
    ids=["no-unpack-size", "substreams-without-sizes"],
)
def test_inconsistent_7z_headers_are_format_errors(tail: bytes) -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        sz_meta.parse_header(_PACK + _FOLDER + tail)


def test_xz_index_claiming_more_records_than_blocks_is_a_format_error() -> None:
    raw = xz_bytes([b"abc" * 10], 1)
    backward = (struct.unpack_from("<I", raw, len(raw) - 8)[0] + 1) * 4
    index = len(raw) - 12 - backward
    # 2**27 records; the bytes that follow parse as records, so only the walked block count can tell
    bad = raw[: index + 1] + b"\x80\x80\x80\x40" + raw[index + 2 :] + b"\x01" * 4096
    stream = parse_with(XZ, bytes_extraction(bad, "x.xz"), "xz").value["streams"][0]
    with pytest.raises(pparse.UnsupportedFormatException):
        stream.value["blocks"].load()


def test_xz_stream_padding_not_a_multiple_of_four_is_flagged() -> None:
    raw = xz_bytes([b"a"], 1) + bytes(3) + xz_bytes([b"b"], 1)
    streams = Xz().from_bytesio(io.BytesIO(raw), "x.xz").streams()
    assert [s["padding"] for s in streams] == [3, 0] and streams[0]["padding_ok"] is False
