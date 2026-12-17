"""LevelDB-style table footer and restart-array layout shared by the probe and parser."""

from __future__ import annotations

import struct
from typing import Callable

MAGIC = bytes.fromhex("57 fb 80 8b 24 75 47 db")
FOOTER = 48
TRAILER = 5
ENTRY_LIMIT = 100_000
MAX_BLOCK = 64 << 20
CHUNK = 64 << 10


def varints(data: bytes, count: int, bits: int) -> tuple[list[int], int]:
    """Read unsigned bounded LEB128 fields from a small header."""
    values = []
    pos = 0
    width = (bits + 6) // 7
    for _ in range(count):
        value = 0
        for i in range(width):
            if pos >= len(data):
                raise ValueError("short varint")
            byte = data[pos]
            pos += 1
            value |= (byte & 127) << (7 * i)
            if byte < 128:
                if value >= 1 << bits:
                    raise ValueError("varint overflow")
                values.append(value)
                break
        else:
            raise ValueError("unterminated varint")
    return values, pos


def footer(data: bytes, size: int) -> tuple[list[int], list[int], int]:
    if len(data) != FOOTER or data[-8:] != MAGIC:
        raise ValueError("missing table footer magic")
    handles, padding = varints(data[:40], 4, 64)
    for offset, length in (handles[0:2], handles[2:4]):
        if offset + length + TRAILER > size - FOOTER:
            raise ValueError("footer block handle exceeds table")
    a, al, b, bl = handles
    if not (a + al + TRAILER <= b or b + bl + TRAILER <= a):
        raise ValueError("index and metaindex overlap")
    return handles[:2], handles[2:], padding


def restarts(read: Callable[[int, int], bytes], length: int) -> tuple[int, list[int]]:
    if length < 4:
        raise ValueError("missing restart count")
    count, = struct.unpack("<I", read(length - 4, 4))
    if count > min((length - 4) // 4, ENTRY_LIMIT):
        raise ValueError("restart count exceeds block or limit")
    end = length - 4 * (count + 1)
    raw = read(end, 4 * count)
    offsets = [offset for offset, in struct.iter_unpack("<I", raw)]
    if end == 0 and offsets in ([], [0]):
        return end, offsets
    if not offsets or offsets[0] or offsets[-1] >= end or any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("invalid restart offsets")
    return end, offsets
