"""lz4 codec tests (TASK-102): pure-Python frame and block decoding, xxHash32.

Fixtures in tests/data/lz4 were written by the reference lz4 tool (v1.9.4) outside pparse;
tests/labs/lz4/gen.py regenerates them and manifest.json holds the expected outputs. No lz4
or xxhash package is imported here.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path
from typing import List, Optional

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.codecs.lz4 import Lz4FrameDecoder
from thirdparty.pparse.codecs.lz4.block import decode_block
from thirdparty.pparse.codecs.lz4.xxh32 import Xxh32, xxh32
from thirdparty.pparse.lib import codecs
from thirdparty.pparse.lib.data import DerivedData

DATA = Path(__file__).parent.parent / "data" / "lz4"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
GOOD = sorted(name for name in MANIFEST if name != "small-legacy.lz4")


def _raw(name: str) -> bytes:
    return (DATA / name).read_bytes()


def _check(name: str, out: bytes) -> None:
    want = MANIFEST[name]
    assert len(out) == want["size"]
    assert hashlib.sha256(out).hexdigest() == want["sha256"]


def _frame(blocks: List[bytes], flg: int = 0x60, bd: int = 0x40, content_size: Optional[int] = None, dict_id: Optional[int] = None, end: bytes = b"\0\0\0\0", trailer: bytes = b"") -> bytes:
    """A hand-built frame: ``blocks`` are complete block records (size field included)."""
    desc = bytes([flg, bd])
    if content_size is not None:
        desc += struct.pack("<Q", content_size)
    if dict_id is not None:
        desc += struct.pack("<I", dict_id)
    hc = (xxh32(desc) >> 8) & 0xFF
    return b"\x04\x22\x4d\x18" + desc + bytes([hc]) + b"".join(blocks) + end + trailer


def _block(payload: bytes, stored: bool = False) -> bytes:
    return struct.pack("<I", len(payload) | (0x80000000 if stored else 0)) + payload


def _lz4(raw: bytes) -> bytes:
    return codecs.codec("lz4").decompress(raw)


# ----- xxHash32 -----


def test_xxh32_known_answers() -> None:
    """Values from xxhsum -H0 (xxHash 0.8, Alpine) on the same inputs."""
    assert xxh32(b"") == 0x02CC5D05
    assert xxh32(b"a") == 0x550D7456
    assert xxh32(b"abc") == 0x32D153FF
    assert xxh32(b"0123456789abcdef0123456789") == 0xF2DC139C
    assert xxh32(b"hello lz4 hello lz4 hello lz4!\n") == 0xEBAE07D2


def test_xxh32_streaming_and_copy() -> None:
    data = bytes(range(256)) * 7
    for step in (1, 3, 15, 16, 17, 100):
        h = Xxh32()
        for i in range(0, len(data), step):
            h.update(data[i : i + step])
        assert h.digest() == xxh32(data)
    h = Xxh32()
    h.update(data[:50])
    c = h.copy()
    h.update(data[50:])
    c.update(b"other")
    assert h.digest() == xxh32(data) and c.digest() == xxh32(data[:50] + b"other")


# ----- reference frames -----


def test_registered() -> None:
    c = codecs.codec("lz4")
    assert c.name == "lz4" and c.streamable and c.checkpointable and c.multi_member
    assert c.resume_class == "start"


@pytest.mark.parametrize("name", GOOD)
def test_reference_frames_decode(name: str) -> None:
    _check(name, _lz4(_raw(name)))


def test_fixtures_cover_the_frame_options() -> None:
    """The fixture set exercises each descriptor flag (FLG byte at offset 4)."""
    flg = {name: _raw(name)[4] for name in GOOD}
    assert flg["text-b4-independent.lz4"] & 0x20 and not flg["text-b4-linked.lz4"] & 0x20
    assert flg["text-b4-blockcrc-size.lz4"] & 0x10 and flg["text-b4-blockcrc-size.lz4"] & 0x08
    assert flg["text-b5-blockcrc.lz4"] & 0x10 and _raw("text-b5-blockcrc.lz4")[5] >> 4 == 5
    assert not flg["text-hc-linked.lz4"] & 0x20
    assert flg["text-default.lz4"] & 0x04 and not flg["text-b4-nocrc.lz4"] & 0x04
    assert struct.unpack_from("<I", _raw("rand-b4.lz4"), 7)[0] & 0x80000000  # first block stored uncompressed


def test_legacy_frame_is_unsupported() -> None:
    with pytest.raises(pparse.UnsupportedFormatException, match="legacy"):
        _lz4(_raw("small-legacy.lz4"))


def test_concatenated_and_skippable_frames() -> None:
    a, b = _raw("small.lz4"), _raw("text-b4-linked.lz4")
    skip = struct.pack("<II", 0x184D2A5A, 5) + b"\xff" * 5
    out = _lz4(skip + a + skip + b + struct.pack("<II", 0x184D2A50, 0))
    small, text = _lz4(a), _lz4(b)
    assert out == small + text


@pytest.mark.parametrize("tail", [b"\0" * 8, b"junk", b"\x04\x22"])
def test_data_after_a_frame(tail: bytes) -> None:
    """Trailing bytes are not taken as padding (zeros included): unknown data is reported."""
    raw = _raw("small.lz4") + tail
    exc = pparse.EndOfDataException if tail == b"\x04\x22" else pparse.UnsupportedFormatException
    with pytest.raises(exc):
        _lz4(raw)


# ----- streaming -----


def _stream(raw: bytes, step: int, max_length: int = 0) -> bytes:
    """Feed like DerivedData: drain while the decoder holds output, else give more input."""
    dec = Lz4FrameDecoder()
    out = []
    pos = 0
    while True:
        if not dec.needs_input:
            out.append(dec.decompress(b"", max_length))
            continue
        if pos >= len(raw):
            break
        out.append(dec.decompress(raw[pos : pos + step], max_length))
        assert dec.unconsumed_tail == b""
        pos += step
    assert dec.eof
    return b"".join(out)


@pytest.mark.parametrize("name", ["small.lz4", "text-b4-linked.lz4", "text-b4-blockcrc-size.lz4", "zeros-b4.lz4"])
@pytest.mark.parametrize("step,max_length", [(1, 0), (7, 1000), (4096, 333), (1 << 20, 0)])
def test_chunked_feeding(name: str, step: int, max_length: int) -> None:
    _check(name, _stream(_raw(name), step, max_length))


def test_max_length_is_honoured() -> None:
    dec = Lz4FrameDecoder()
    first = dec.decompress(_raw("zeros-b4.lz4"), 1000)
    assert len(first) == 1000 and not dec.needs_input
    total = len(first)
    while not dec.needs_input:
        chunk = dec.decompress(b"", 1000)
        assert len(chunk) <= 1000
        total += len(chunk)
    assert total == 300_000 and dec.eof


def test_copy_resumes_identically() -> None:
    raw = _raw("text-b4-linked.lz4")
    dec = Lz4FrameDecoder()
    head = dec.decompress(raw[:2000])
    twin = dec.copy()
    rest = dec.decompress(raw[2000:])
    assert twin.decompress(raw[2000:]) == rest
    _check("text-b4-linked.lz4", head + rest)


@pytest.mark.parametrize("name", ["small.lz4", "empty.lz4", "text-b4-blockcrc-size.lz4"])
def test_truncation_only_raises_end_of_data(name: str) -> None:
    raw = _raw(name)
    for cut in range(len(raw)):
        with pytest.raises(pparse.EndOfDataException):
            _lz4(raw[:cut])


def test_derived_data_random_access() -> None:
    """Through DerivedData: windowed reads, backwards reads (in-session checkpoints use copy())."""
    raw = _raw("text-b4-linked.lz4")
    want = _lz4(raw)
    data = DerivedData(pparse.BytesIoData(io.BytesIO(raw)), "lz4", 0, len(raw), None)
    assert data._bytes_at(len(want) - 100, 100) == want[-100:]
    assert data._bytes_at(70_000, 5000) == want[70_000:75_000]
    assert data._bytes_at(0, 64) == want[:64]
    assert data.resolve() == len(want)


# ----- malformed input -----


def _bad(raw: bytes, match: str) -> None:
    with pytest.raises(pparse.UnsupportedFormatException, match=match):
        _lz4(raw)


def test_bad_magic() -> None:
    _bad(b"\x04\x22\x4d\x19" + b"\0" * 8, "bad magic")


def test_descriptor_checks() -> None:
    _bad(_frame([], flg=0x20), "version")
    _bad(_frame([], flg=0x62), "reserved")
    _bad(_frame([], bd=0xC0), "reserved")
    _bad(_frame([], bd=0x40 | 0x01), "reserved")
    _bad(_frame([], bd=0x30), "block maximum size id 3")
    raw = bytearray(_frame([]))
    raw[6] ^= 0xFF
    _bad(bytes(raw), "header checksum")
    with pytest.raises(pparse.UnsupportedFormatException, match="dictionary"):
        _lz4(_frame([], flg=0x61, dict_id=0x1234))


def test_minimal_frames() -> None:
    assert _lz4(_frame([])) == b""
    assert _lz4(_frame([_block(b"abc", stored=True)])) == b"abc"
    assert _lz4(_frame([_block(b"\x30abc")])) == b"abc"  # one sequence, 3 literals


def test_block_size_over_the_maximum() -> None:
    _bad(_frame([struct.pack("<I", (64 << 10) + 1)]), "exceeds the frame's maximum")


def test_checksums_are_verified() -> None:
    raw = bytearray(_raw("text-b4-blockcrc-size.lz4"))
    raw[20] ^= 0x01  # inside the first block's data
    with pytest.raises(pparse.UnsupportedFormatException):
        _lz4(bytes(raw))
    raw = bytearray(_raw("text-default.lz4"))
    raw[-1] ^= 0x01  # the content checksum
    _bad(bytes(raw), "content checksum")
    blk = _block(b"\x30abc")
    _bad(_frame([blk + b"\0\0\0\0"], flg=0x70), "block checksum")
    good = _frame([blk + struct.pack("<I", xxh32(b"\x30abc"))], flg=0x70)
    assert _lz4(good) == b"abc"


def test_linked_blocks_with_block_checksums() -> None:
    """The lz4 CLI cannot write this combination (see tests/labs/lz4/README.md), so build it."""
    b1, b2 = b"\x40abcd", b"\x00\x04\x00\x00"  # block 2 is one match into block 1
    blocks = [_block(b) + struct.pack("<I", xxh32(b)) for b in (b1, b2)]
    assert _lz4(_frame(blocks, flg=0x50)) == b"abcdabcd"
    with pytest.raises(pparse.UnsupportedFormatException, match="before the start"):
        _lz4(_frame(blocks, flg=0x70))  # the same blocks, independent: block 2 cannot reach block 1


def test_content_size_is_checked() -> None:
    _bad(_frame([_block(b"abc", stored=True)], flg=0x68, content_size=4), "content size")
    _bad(_frame([_block(b"abcde", stored=True)], flg=0x68, content_size=4), "content size")
    assert _lz4(_frame([_block(b"abcd", stored=True)], flg=0x68, content_size=4)) == b"abcd"


@pytest.mark.parametrize(
    "payload,match",
    [
        (b"\x10a\x00\x00", "offset 0"),
        (b"\x10a\x02\x00\x00", "before the start"),
        (b"\x50ab", "literals run past"),
        (b"\xf0", "literal length runs past"),
        (b"\xf0\xff", "literal length runs past"),
        (b"\x1fa\x01\x00", "match length runs past"),
        (b"\x10a\x01", "offset runs past"),
        (b"\x10a\x01\x00", "last sequence"),
    ],
)
def test_corrupt_blocks(payload: bytes, match: str) -> None:
    with pytest.raises(pparse.UnsupportedFormatException, match=match):
        decode_block(payload)
    _bad(_frame([_block(payload)]), match)


def test_block_output_is_bounded() -> None:
    """A match that would grow a block past the frame's maximum is refused (bomb bound)."""
    run = b"\x1f" + b"a" + b"\x01\x00" + b"\xff" * 300 + b"\x00" + b"\x00"  # ~76,000 bytes from one match
    with pytest.raises(pparse.UnsupportedFormatException, match="exceeds"):
        decode_block(run, max_out=64 << 10)
    _bad(_frame([_block(run)]), "exceeds")
    assert len(decode_block(run, max_out=1 << 20)) == 1 + 15 + 4 + 255 * 300


def test_overlapping_and_dictionary_matches() -> None:
    assert decode_block(b"\x1fa\x01\x00\x05\x00") == b"a" * 25  # offset 1 repeats one byte (match 15+5+4)
    assert decode_block(b"\x42abcd\x03\x00\x00") == b"abcdbcdbcd"  # offset 3, match 6: overlapping
    assert decode_block(b"\x00\x02\x00\x00", dictionary=b"xyz") == b"yzyz"  # reaches into the dictionary
    with pytest.raises(pparse.UnsupportedFormatException, match="before the start"):
        decode_block(b"\x00\x04\x00\x00", dictionary=b"xyz")
