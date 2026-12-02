"""Zip container: forward listing from local headers; the central directory only verifies.

pparse reads every format from start to finish, so a truncated archive still
lists (and opens) every member before the cut. Archives are generated here.
"""

from __future__ import annotations

import io
import logging
import pickle
import struct
import zipfile
from typing import Dict, Tuple

import pytest
from pparse_fixtures import bytes_extraction, zip64_end_records, zip_bytes

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zip.container import ZipContainer, local_header_names

SIG = b"PK\x07\x08"
FILES: Dict[str, bytes] = {
    "a.txt": b"hello world " * 300,
    "dir/b.bin": bytes(range(256)) * 12 + SIG + bytes(range(256)) * 3,  # descriptor signature inside
    "c.txt": b"short",
    "d.bin": bytes((i * 7) & 0xFF for i in range(5000)),
}
LAYOUTS = [
    pytest.param(zipfile.ZIP_STORED, False, id="stored"),
    pytest.param(zipfile.ZIP_STORED, True, id="stored-descriptor"),
    pytest.param(zipfile.ZIP_DEFLATED, False, id="deflated"),
    pytest.param(zipfile.ZIP_DEFLATED, True, id="deflated-descriptor"),
]


def _listing(blob: bytes, name: str = "z.zip") -> Dict[str, object]:
    extraction = bytes_extraction(blob, name)
    container = ZipContainer()
    return {e.key.name: (e, container, extraction) for e in container.entries(extraction)}


def _member_spans(blob: bytes) -> Dict[str, Tuple[int, int]]:
    """``(data end, end after any descriptor)`` of each member, from zipfile's own reading."""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        infos = sorted(zf.infolist(), key=lambda i: i.header_offset)
        cd_start = blob.index(b"PK\x01\x02")
        ends = [i.header_offset for i in infos[1:]] + [cd_start]
        spans = {}
        for info, after in zip(infos, ends):
            nlen, xlen = struct.unpack_from("<HH", blob, info.header_offset + 26)
            spans[info.filename] = (info.header_offset + 30 + nlen + xlen + info.compress_size, after)
        return spans


def _complete_at(spans: Dict[str, Tuple[int, int]], cut: int, compression: int, descriptor: bool) -> list:
    """Members fully readable at ``cut``: the data must be there; a stored member with a
    descriptor also needs its descriptor (nothing else marks where its data ends)."""
    need = 1 if compression == zipfile.ZIP_STORED and descriptor else 0
    return [n for n in FILES if spans[n][need] <= cut]


@pytest.mark.parametrize("compression,descriptor", LAYOUTS)
def test_complete_archive_lists_in_file_order(compression: int, descriptor: bool) -> None:
    listing = _listing(zip_bytes(FILES, compression, data_descriptors=descriptor))
    assert list(listing) == list(FILES)
    for name, (entry, container, extraction) in listing.items():
        assert entry.key.source == "local" and not entry.key.truncated
        assert container.read(extraction, entry, 1 << 20) == FILES[name]


@pytest.mark.parametrize("compression,descriptor", LAYOUTS)
def test_truncated_archive_lists_every_member_before_the_cut(compression: int, descriptor: bool) -> None:
    blob = zip_bytes(FILES, compression, data_descriptors=descriptor)
    spans = _member_spans(blob)
    cd_start = blob.index(b"PK\x01\x02")
    marks = {e for pair in spans.values() for e in pair}
    cuts = sorted(set(range(0, cd_start, 97)) | marks | {e - 1 for e in marks} | {e + 1 for e in marks})
    for cut in cuts:
        complete = _complete_at(spans, cut, compression, descriptor)
        try:
            listing = _listing(blob[:cut])
        except pparse.EndOfDataException:
            assert cut < 30 + len("a.txt") and not complete, cut  # only a cut inside the first header
            continue
        got_complete = [n for n, (e, _, _) in listing.items() if not e.key.truncated]
        assert got_complete == complete, cut
        for name, (entry, container, extraction) in listing.items():
            got = container.read(extraction, entry, 1 << 20)
            if entry.key.truncated:
                assert FILES[name].startswith(got), (cut, name)  # a prefix of the member
            else:
                assert got == FILES[name], (cut, name)


@pytest.mark.parametrize("compression,descriptor", LAYOUTS)
def test_opened_truncated_member_reads_then_end_of_data(compression: int, descriptor: bool) -> None:
    blob = zip_bytes(FILES, compression, data_descriptors=descriptor)
    spans = _member_spans(blob)
    cut = spans["a.txt"][1] + 30 + len("dir/b.bin") + 150  # 150 bytes into dir/b.bin's data
    listing = _listing(blob[:cut])
    entry, container, extraction = listing["dir/b.bin"]
    assert entry.key.truncated and list(listing) == ["a.txt", "dir/b.bin"]
    reader = container.open_entry(extraction, entry).open()
    want = len(FILES["dir/b.bin"])
    try:
        got = reader.peek(want)  # stored: a short read
    except pparse.EndOfDataException:
        got = reader.peek(reader.known_left())  # deflated: what could be decoded
    assert got and len(got) < want and FILES["dir/b.bin"].startswith(got)


def test_member_the_walk_cannot_reach_comes_from_the_central_directory(caplog: pytest.LogCaptureFixture) -> None:
    blob = bytearray(zip_bytes(FILES, zipfile.ZIP_STORED, data_descriptors=False))
    second = blob.index(b"PK\x03\x04", 1)
    blob[second : second + 4] = b"XX\x03\x04"  # break the second local header's signature
    with caplog.at_level(logging.WARNING):
        listing = _listing(bytes(blob))
    assert list(listing)[0] == "a.txt" and set(listing) == set(FILES)
    assert listing["dir/b.bin"][0].key.source == "central"
    assert "not reached by the local headers" in caplog.text


def test_zip64_and_appended_archive_without_central_directory() -> None:
    files = {"archive/data.pkl": pickle.dumps({"w": 1}, 2), "archive/data/0": bytes(range(256)) * 40}
    blob = zip64_end_records(zip_bytes(files, zipfile.ZIP_STORED, data_descriptors=True))
    cut = blob.index(b"PK\x01\x02")
    listing = _listing(b"P" * 999 + blob[:cut], "m.pt")
    assert list(listing) == list(files)
    for name, (entry, container, extraction) in listing.items():
        assert container.read(extraction, entry, 1 << 20) == files[name]


def test_local_header_names_and_truncated_pytorch_probe() -> None:
    from thirdparty.pparse.lazy.pytorch import probe
    from thirdparty.pparse.lib.container import sample_reader

    files = {"archive/data.pkl": pickle.dumps({"w": 1}, 2), "archive/data/0": bytes(range(256)) * 4000}
    blob = zip_bytes(files, zipfile.ZIP_STORED, data_descriptors=True)
    head = blob[:4096]  # a truncated checkpoint: no central directory
    assert local_header_names(head)[0] == "archive/data.pkl"
    extraction = bytes_extraction(head, "m.bin")
    sample = sample_reader("m.bin", "m.bin", extraction.open(), len(head), 1 << 16, 1 << 16)
    match = probe(sample)
    assert match is not None and "data.pkl" in match.reason


def test_not_a_zip_is_refused() -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        list(ZipContainer().entries(bytes_extraction(b"plain text, no zip here" * 10, "x.zip")))
