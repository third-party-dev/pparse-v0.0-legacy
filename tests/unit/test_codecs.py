"""Codec registry tests (PLAN-checkpoints-1-codecs, phase 1a)."""

from __future__ import annotations

import bz2
import gzip
import random
import zlib

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib import codecs


def _data(n: int = 5000, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.choice(b"abcdefgh \n") for _ in range(n))


def _raw_deflate(data: bytes) -> bytes:
    c = zlib.compressobj(wbits=-15)
    return c.compress(data) + c.flush()


def test_aliases_resolve_to_canonical() -> None:
    assert codecs.codec("zip-inflate") is codecs.codec("deflate-raw")
    assert codecs.codec("zip-stored") is codecs.codec("stored")
    assert set(codecs.CODEC_NAMES) == {"stored", "deflate-raw", "zlib", "gzip", "bzip2", "xz", "lzma-alone", "7z-folder"}


def test_unknown_codec_is_refused() -> None:
    with pytest.raises(ValueError):
        codecs.codec("gunzip")


@pytest.mark.parametrize(
    "name,encode",
    [
        ("stored", bytes),
        ("deflate-raw", _raw_deflate),
        ("zlib", zlib.compress),
        ("gzip", lambda d: gzip.compress(d, mtime=0)),
        ("bzip2", bz2.compress),
    ],
)
def test_round_trip(name: str, encode) -> None:  # type: ignore[no-untyped-def]
    data = _data()
    assert codecs.codec(name).decompress(encode(data)) == data


def test_gzip_multi_member_and_padding() -> None:
    a, b = _data(300, 2), _data(400, 3)
    raw = gzip.compress(a, mtime=0) + gzip.compress(b, mtime=0) + b"\0" * 20
    assert codecs.codec("gzip").decompress(raw) == a + b


def test_bzip2_concatenated_streams() -> None:
    a, b = _data(300, 4), _data(400, 5)
    assert codecs.codec("bzip2").decompress(bz2.compress(a) + bz2.compress(b)) == a + b


@pytest.mark.parametrize("name,encode", [("zlib", zlib.compress), ("gzip", gzip.compress), ("bzip2", bz2.compress)])
def test_truncation_only_raises_end_of_data(name: str, encode) -> None:  # type: ignore[no-untyped-def]
    raw = encode(_data(400))
    for cut in range(len(raw)):
        with pytest.raises(pparse.EndOfDataException):
            codecs.codec(name).decompress(raw[:cut])


def test_gzip_header_flags() -> None:
    import io

    buf = io.BytesIO()
    with gzip.GzipFile(filename="model.tar", fileobj=buf, mode="wb", mtime=0) as f:
        f.write(b"hello")
    raw = buf.getvalue()
    assert codecs.gzip_header_length(raw) == 10 + len(b"model.tar") + 1
    with pytest.raises(pparse.UnsupportedFormatException):
        codecs.gzip_header_length(b"\x1f\x8b\x08\xe0" + b"\0" * 6)


def test_gzip_corrupt_crc_is_unsupported() -> None:
    raw = bytearray(gzip.compress(b"hello world", mtime=0))
    raw[-8] ^= 1
    with pytest.raises(pparse.UnsupportedFormatException):
        codecs.codec("gzip").decompress(bytes(raw))


def test_derived_records_canonical_codec() -> None:
    from pparse_fixtures import bytes_extraction

    prov = pparse.Derived(bytes_extraction(b""), "zip-inflate", 0, 0)
    assert prov.recipe == "zip-inflate" and prov.codec == "deflate-raw"
    assert pparse.Derived(bytes_extraction(b""), "gzip", 0, 0).codec == "gzip"


# ----- session B review fixes -----


def test_gzip_header_with_name_works_on_a_memoryview(tmp_path) -> None:
    """A memory-mapped source peeks a memoryview, which has no .find (review finding)."""
    data = _data()
    raw = gzip.compress(data, mtime=0)
    named = raw[:3] + bytes([raw[3] | 0x08]) + raw[4:10] + b"model.bin\0" + raw[10:]
    assert codecs.gzip_header_length(memoryview(named)) == 10 + len(b"model.bin\0")
    assert codecs.codec("gzip").decompress(memoryview(named)) == data
    path = tmp_path / "named.gz"
    path.write_bytes(named)
    derived = pparse.DerivedData(pparse.FileMmapData(str(path)), "gzip", 0, len(named), len(data))
    assert bytes(derived.open(0).peek(len(data))) == data


def test_many_members_decode_in_order() -> None:
    members = [_data(300, seed=i) for i in range(200)]
    raw = b"".join(gzip.compress(m, mtime=0) for m in members) + b"\0" * 64
    assert codecs.codec("gzip").decompress(raw) == b"".join(members)
    raw = b"".join(bz2.compress(m) for m in members[:20]) + b"\0" * 64
    assert codecs.codec("bzip2").decompress(raw) == b"".join(members[:20])


def test_padding_alone_is_not_a_stream() -> None:
    for name in ("gzip", "bzip2"):
        with pytest.raises(pparse.UnsupportedFormatException):
            codecs.codec(name).decompress(b"\0" * 32)


@pytest.mark.parametrize(
    "name,raw",
    [
        ("zlib", b"x\x9c\xff\xff\xff"),
        ("deflate-raw", b"\xff\xff\xff"),
        ("gzip", gzip.compress(b"x" * 100, mtime=0)[:10] + b"\xff\xff\xff" + b"\0" * 8),
        ("bzip2", bz2.compress(b"x" * 100)[:10] + b"\xff" * 30),
    ],
)
def test_corrupt_input_raises_unsupported_format(name: str, raw: bytes) -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        codecs.codec(name).decompress(raw)


def test_truncated_raw_deflate_raises_end_of_data() -> None:
    raw = _raw_deflate(_data())
    with pytest.raises(pparse.EndOfDataException):
        codecs.codec("deflate-raw").decompress(raw[:-10])
