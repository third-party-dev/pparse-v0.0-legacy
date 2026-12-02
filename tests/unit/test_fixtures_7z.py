"""The 7z fixture writer (PLAN-7z §10): determinism and every option, checked at the byte level.

There are no golden archives, so each option is checked here directly. During
development every coder chain x solid x header encoding, and each option, was
also checked with 7-Zip 26.00 (``7z t``, ``7z x`` compared with the inputs,
``7z l -slt``); that is not a test dependency.
"""

from __future__ import annotations

import bz2
import hashlib
import lzma
import random
import struct
import zlib
from typing import Dict, Optional

import pytest
from pparse_fixtures import sevenzip_bytes

import fixtures_7z as w

FILES: Dict[str, Optional[bytes]] = {"d": None, "d/x.txt": b"x" * 100, "e": b"", "y.bin": bytes(range(256))}


def _data(n: int = 5000, seed: int = 3) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.choice(b"abcdefgh \n") for _ in range(n))


def _parts(blob: bytes) -> tuple:
    """``(packed bytes, next header)`` located through the signature header, checking its CRCs."""
    assert blob[:6] == w.SIGNATURE and blob[6:8] == bytes(w.VERSION)
    (start_crc,) = struct.unpack_from("<I", blob, 8)
    assert start_crc == zlib.crc32(blob[12:32])
    offset, size, crc = struct.unpack_from("<QQI", blob, 12)
    header = blob[32 + offset : 32 + offset + size]
    assert len(header) == size and zlib.crc32(header) == crc and 32 + offset + size == len(blob)
    return blob[32 : 32 + offset], header


def _number_decode(buf: bytes, pos: int = 0) -> tuple:
    """7zFormat.txt's NUMBER table, written independently of the writer."""
    first = buf[pos]
    mask = 0x80
    extra = 0
    while extra < 8 and first & mask:
        extra += 1
        mask >>= 1
    low = int.from_bytes(buf[pos + 1 : pos + 1 + extra], "little")
    high = (first & (mask - 1)) if extra < 8 else 0
    return (high << (8 * extra)) + low, pos + 1 + extra


# ----- primitives -----


@pytest.mark.parametrize(
    "value,size",
    [(0, 1), (0x7F, 1), (0x80, 2), (0x3FFF, 2), (0x4000, 3), (0x1FFFFF, 3), (1 << 49, 8), ((1 << 56) - 1, 8), (1 << 56, 9), ((1 << 64) - 1, 9)],
)
def test_number_encoding(value: int, size: int) -> None:
    raw = w.number(value)
    assert len(raw) == size and _number_decode(raw) == (value, size)


def test_bit_field_is_msb_first() -> None:
    assert w.bit_field([True, False, False, False, False, False, False, False, True]) == b"\x80\x80"


@pytest.mark.parametrize("dict_size,prop", [(4096, 0), (6144, 1), (1 << 16, 8), (3 << 16, 11), (1 << 20, 16), (1 << 30, 36)])
def test_lzma2_dict_prop(dict_size: int, prop: int) -> None:
    assert w.lzma2_dict_prop(dict_size) == prop


# ----- determinism -----


def test_copy_archives_have_fixed_digests() -> None:
    """The copy coder needs no compression library, so its bytes are pinned everywhere."""
    assert hashlib.sha256(sevenzip_bytes(FILES, "copy")).hexdigest() == (
        "6814741bb2f43f787fc121983721eed8b4a696bd2d73e568baf10b327fe2bc3c"
    )
    blob = sevenzip_bytes(FILES, "copy", solid=False, unix_modes={"d/x.txt": 0o100600}, dummy_before_names=2)
    assert hashlib.sha256(blob).hexdigest() == "70215c97d6dba6438ea3f8d8a54c990c186fa4e7cdee67d579eefde9d7d6c9bc"


@pytest.mark.parametrize("coders", w.CODERS + w.UNSUPPORTED)
@pytest.mark.parametrize("solid", [True, False])
@pytest.mark.parametrize("encode_header", [False, True])
def test_same_spec_same_bytes(coders: str, solid: bool, encode_header: bool) -> None:
    files = {"a": _data(3000, 1), "b/c": _data(2000, 2), "d": b"", "e": None}
    one = sevenzip_bytes(files, coders, solid, encode_header)
    assert one == sevenzip_bytes(dict(files), coders, solid, encode_header)
    _parts(one)


# ----- packed data decodes with the stdlib (one file, so the packed stream is all of it) -----


def _decoders() -> dict:
    lzma2 = [{"id": lzma.FILTER_LZMA2, "dict_size": w.LZMA2_DICT}]
    lzma1 = {"id": lzma.FILTER_LZMA1, "dict_size": w.LZMA_DICT, "lc": 3, "lp": 0, "pb": 2}
    return {
        "copy": lambda p: p,
        "lzma": lambda p: lzma.LZMADecompressor(
            lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA1, "dict_size": w.LZMA_DICT, "lc": 3, "lp": 0, "pb": 2}]
        ).decompress(p),
        "lzma2": lambda p: lzma.decompress(p, lzma.FORMAT_RAW, filters=lzma2),
        "bcj+lzma2": lambda p: lzma.decompress(p, lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_X86}] + lzma2),
        "delta+lzma2": lambda p: lzma.decompress(
            p, lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_DELTA, "dist": w.DELTA_DIST}] + lzma2
        ),
        "bcj+lzma": lambda p: lzma.decompress(p, lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_X86}, lzma1]),
        "delta+lzma": lambda p: lzma.decompress(
            p, lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_DELTA, "dist": w.DELTA_DIST}, lzma1]
        ),
        "deflate": lambda p: zlib.decompress(p, -15),
        "bzip2": bz2.decompress,
    }


@pytest.mark.parametrize("coders", w.CODERS)
def test_packed_stream_decodes_to_the_file(coders: str) -> None:
    data = _data()
    packed, _ = _parts(sevenzip_bytes({"f": data}, coders))
    assert _decoders()[coders](packed)[: len(data)] == data


def test_solid_concatenates_and_non_solid_splits() -> None:
    a, b = _data(3000, 1), _data(2000, 2)
    packed, _ = _parts(sevenzip_bytes({"a": a, "b": b}, "copy", solid=True))
    assert packed == a + b
    packed, header = _parts(sevenzip_bytes({"a": a, "b": b}, "copy", solid=False))
    assert packed == a + b and header.count(bytes([w.K_FOLDER])) >= 1


# ----- folder layout -----


@pytest.mark.parametrize("kind,filter_id", [("bcj+lzma2", w.ID_BCJ_X86), ("delta+lzma2", w.ID_DELTA)])
def test_filter_chain_coder_order(kind: str, filter_id: bytes) -> None:
    _, folder = w.encode_folder(kind, _data())
    assert [c.method for c in folder.coders] == [w.ID_LZMA2, filter_id]  # 7-Zip's order
    assert folder.bind_pairs == [(1, 0)] and folder.packed == [0]
    _, folder = w.encode_folder(kind, _data(), filter_first=True)
    assert [c.method for c in folder.coders] == [filter_id, w.ID_LZMA2]
    assert folder.bind_pairs == [(0, 1)] and folder.packed == [1]
    _, header = _parts(sevenzip_bytes({"f": _data()}, kind, filter_first=True))
    assert filter_id + b"\x21" in header  # the filter coder's ID, then the LZMA2 coder's flags byte


@pytest.mark.parametrize(
    "kind,method", [("ppmd", w.ID_PPMD), ("deflate64", w.ID_DEFLATE64), ("bcj2", w.ID_BCJ2), ("aes", w.ID_AES)]
)
def test_unsupported_coders_are_named_in_the_header(kind: str, method: bytes) -> None:
    packed, header = _parts(sevenzip_bytes({"a": _data(), "b": _data(100, 9)}, kind))
    assert method in header and packed
    if kind == "bcj2":
        _, folder = w.encode_folder("bcj2", _data())
        assert folder.coders[0].num_in == 4 and folder.packed == [0, 1, 2, 3]


def test_aes_properties_are_well_formed() -> None:
    """7zAES props: byte 0 has NumCyclesPower and the salt (0x80) / IV (0x40) flags, byte 1 the sizes."""
    _, folder = w.encode_folder("aes", _data())
    props = folder.coders[0].props
    salt = ((props[0] >> 7) & 1) + (props[1] >> 4)
    iv = ((props[0] >> 6) & 1) + (props[1] & 0x0F)
    assert props[0] & 0x3F == 19 and len(props) == 2 + salt + iv


# ----- encoded headers -----


@pytest.mark.parametrize("header_coders", ["lzma", "lzma2", "copy"])
def test_encoded_header_unpacks_to_the_plain_header(header_coders: str) -> None:
    plain_packed, plain = _parts(sevenzip_bytes(FILES, "lzma2"))
    packed, encoded = _parts(sevenzip_bytes(FILES, "lzma2", encode_header=True, header_coders=header_coders))
    assert encoded[0] == w.K_ENCODED_HEADER and packed.startswith(plain_packed)
    header_stream = packed[len(plain_packed) :]
    decode = _decoders()[header_coders]
    assert decode(header_stream)[: len(plain)] == plain
    assert struct.pack("<I", zlib.crc32(plain)) in encoded  # the folder CRC of the real header


def test_encrypted_header_uses_the_aes_coder() -> None:
    _, encoded = _parts(sevenzip_bytes(FILES, "lzma2", encode_header=True, header_coders="aes"))
    assert encoded[0] == w.K_ENCODED_HEADER and w.ID_AES in encoded


# ----- 7-Zip conventions (writer options) -----


def _property(info: bytes, prop_id: int) -> bytes:
    """Body of property ``prop_id`` in a FilesInfo block (``info[0]`` is ``kFilesInfo``)."""
    header = info
    assert header[0] == w.K_FILES_INFO
    _, pos = _number_decode(header, 1)  # NumFiles
    while header[pos] != w.K_END:
        pid = header[pos]
        size, pos = _number_decode(header, pos + 1)
        if pid == prop_id:
            return header[pos : pos + size]
        pos += size
    raise AssertionError(f"property {prop_id:#x} not found")


def _files_header(files: Dict[str, Optional[bytes]], **opts) -> bytes:
    """The archive's FilesInfo block: located exactly as the end of its (plain) header."""
    header = _parts(sevenzip_bytes(files, "copy", **opts))[1]
    kw = dict(mtime=w.FIXED_FILETIME, attributes=True, unix_modes={}, anti=(), start_pos={}, dummy_before_names=0)
    kw.update(opts)
    info = w.files_info([w._Entry(n, d) for n, d in files.items()], **kw)
    assert header.endswith(info + bytes([w.K_END]))  # FilesInfo, then the header's kEnd
    return info


def test_dummy_padding_comes_before_names() -> None:
    header = _files_header(FILES, dummy_before_names=5)
    assert _property(header, w.K_DUMMY) == bytes(5)
    assert header.index(bytes([w.K_DUMMY, 5]) + bytes(5)) < header.index(bytes([w.K_NAMES]))


def test_names_are_utf16_nul_terminated() -> None:
    files = {"ü/日本.txt": b"1", "plain": b"2"}
    body = _property(_files_header(files), w.K_NAMES)
    assert body == b"\x00" + "ü/日本.txt\0plain\0".encode("utf-16-le")


def test_attributes_and_unix_modes() -> None:
    body = _property(_files_header(FILES, unix_modes={"d/x.txt": 0o100644, "d": 0o40755}), w.K_ATTRIBUTES)
    assert body[:2] == b"\x01\x00"
    attrs = struct.unpack_from("<4I", body, 2)
    assert attrs[0] == w.FILE_ATTRIBUTE_DIRECTORY | w.FILE_ATTRIBUTE_UNIX_EXTENSION | (0o40755 << 16)
    assert attrs[1] == w.FILE_ATTRIBUTE_ARCHIVE | w.FILE_ATTRIBUTE_UNIX_EXTENSION | (0o100644 << 16)
    assert attrs[2:] == (w.FILE_ATTRIBUTE_ARCHIVE, w.FILE_ATTRIBUTE_ARCHIVE)
    with pytest.raises(AssertionError):
        _property(_files_header(FILES, attributes=False), w.K_ATTRIBUTES)


def test_empty_stream_and_empty_file_bits() -> None:
    header = _files_header(FILES)  # d (dir), d/x.txt, e (empty file), y.bin
    assert _property(header, w.K_EMPTY_STREAM) == w.bit_field([True, False, True, False])
    assert _property(header, w.K_EMPTY_FILE) == w.bit_field([False, True])  # over the empty streams: d, e


def test_anti_items() -> None:
    files = {"keep": b"k", "gone": b"", "gonedir": None}
    header = _files_header(files, anti=("gone", "gonedir"))
    assert _property(header, w.K_ANTI) == w.bit_field([True, True])
    with pytest.raises(ValueError):
        sevenzip_bytes(files, "copy", anti=("keep",))


def test_start_pos() -> None:
    body = _property(_files_header(FILES, start_pos={"y.bin": 12345}), w.K_START_POS)
    assert body == b"\x00" + w.bit_field([False, False, False, True]) + b"\x00" + struct.pack("<Q", 12345)


def test_fixed_times() -> None:
    body = _property(_files_header(FILES), w.K_MTIME)
    assert body[:2] == b"\x01\x00"
    assert struct.unpack_from("<4Q", body, 2) == tuple(w.FIXED_FILETIME + i * 10_000_000 for i in range(4))


def test_pack_crcs() -> None:
    packed, header = _parts(sevenzip_bytes({"a": b"abc", "b": b"defg"}, "copy", solid=False, pack_crcs=True))
    assert w.digests([zlib.crc32(b"abc"), zlib.crc32(b"defg")]) in header and packed == b"abcdefg"


def test_only_empty_entries_have_no_streams() -> None:
    packed, header = _parts(sevenzip_bytes({"d": None, "e": b""}, "lzma2"))
    assert packed == b"" and bytes([w.K_MAIN_STREAMS_INFO]) not in header[:2]
