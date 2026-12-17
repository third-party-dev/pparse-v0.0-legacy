"""Tiny OCDBT v0 objects from the documented column layouts."""

import struct

from thirdparty.pparse.lib.crc32c import crc32c


def varint(value: int) -> bytes:
    parts = bytearray()
    while value >= 128:
        parts.append((value & 127) | 128)
        value >>= 7
    parts.append(value)
    return bytes(parts)


def cols(*values: int) -> bytes:
    return b"".join(map(varint, values))


def envelope(magic: str, body: bytes, *, mode: int = 0) -> bytes:
    header = bytes.fromhex(magic) + struct.pack("<QBB", len(body) + 18, 0, mode)
    raw = header + body
    return raw + struct.pack("<I", crc32c(raw))


def manifest(path: bytes, base: int, length: int, *, height: int = 1) -> bytes:
    config = b"\xab" * 16 + cols(0, 8, 128, 2, 0)
    files = cols(1, len(path), base) + path
    version = cols(1, 1, height, 0, 0, length, 1, length, 0) + struct.pack("<Q", 123)
    return envelope("0cdb3a2a", config + files + version + b"\0")


def interior(path: bytes, base: int, length: int) -> bytes:
    files = cols(1, len(path), base) + path
    entries = cols(1, 5, 5) + b"test/" + cols(0, 0, length, 1, length, 0)
    return envelope("0cdb20de", b"\x01" + files + entries)


def leaf(path: bytes, base: int, value: bytes) -> bytes:
    files = cols(1, len(path), base) + path
    entries = cols(1, 7) + b".zarray" + cols(len(value), 1, 0, 0)
    return envelope("0cdb20de", b"\0" + files + entries)


VALUE = b'{"zarr_format":2}'
LEAF = leaf(b"c/value", 2, VALUE)
INTERIOR = interior(b"b/leaf", 2, len(LEAF))
ANCHOR = manifest(b"a/root", 2, len(INTERIOR))
STORE = {b"manifest.ocdbt": ANCHOR, b"a/root": INTERIOR, b"a/b/leaf": LEAF, b"a/b/c/value": VALUE}
