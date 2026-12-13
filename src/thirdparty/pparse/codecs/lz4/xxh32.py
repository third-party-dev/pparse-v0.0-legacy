"""xxHash32 in pure Python (the checksum of the LZ4 frame format).

Written from the xxHash specification (https://github.com/Cyan4973/xxHash/blob/dev/doc/xxhash_spec.md,
"xxh32 algorithm description"). ``Xxh32`` is streaming and cheap to ``copy()`` (it holds only
integers and fewer than 16 buffered bytes), so a decoder checkpoint can carry it.
"""

from __future__ import annotations

import struct

P1 = 0x9E3779B1
P2 = 0x85EBCA77
P3 = 0xC2B2AE3D
P4 = 0x27D4EB2F
P5 = 0x165667B1
M = 0xFFFFFFFF

_STRIPES = struct.Struct("<4I")


def _rotl(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & M


class Xxh32:
    """Streaming xxHash32: ``update()`` any number of times, then ``digest()`` (an int)."""

    __slots__ = ("seed", "v1", "v2", "v3", "v4", "total", "buf")


    def __init__(self, seed: int = 0) -> None:
        self.seed = seed & M
        self.v1 = (self.seed + P1 + P2) & M
        self.v2 = (self.seed + P2) & M
        self.v3 = self.seed
        self.v4 = (self.seed - P1) & M
        self.total = 0
        self.buf = b""


    def copy(self) -> Xxh32:
        other = Xxh32.__new__(Xxh32)
        other.seed, other.v1, other.v2, other.v3, other.v4 = self.seed, self.v1, self.v2, self.v3, self.v4
        other.total, other.buf = self.total, self.buf
        return other


    def update(self, data: bytes) -> None:
        if not data:
            return
        self.total += len(data)
        if self.buf:
            data = self.buf + bytes(data)
        n = len(data) - len(data) % 16
        if n:
            v1, v2, v3, v4 = self.v1, self.v2, self.v3, self.v4
            for a, b, c, d in _STRIPES.iter_unpack(memoryview(data)[:n]):
                v1 = (v1 + a * P2) & M
                v1 = (((v1 << 13) | (v1 >> 19)) & M) * P1 & M
                v2 = (v2 + b * P2) & M
                v2 = (((v2 << 13) | (v2 >> 19)) & M) * P1 & M
                v3 = (v3 + c * P2) & M
                v3 = (((v3 << 13) | (v3 >> 19)) & M) * P1 & M
                v4 = (v4 + d * P2) & M
                v4 = (((v4 << 13) | (v4 >> 19)) & M) * P1 & M
            self.v1, self.v2, self.v3, self.v4 = v1, v2, v3, v4
        self.buf = bytes(data[n:])


    def digest(self) -> int:
        if self.total >= 16:
            h = (_rotl(self.v1, 1) + _rotl(self.v2, 7) + _rotl(self.v3, 12) + _rotl(self.v4, 18)) & M
        else:
            h = (self.seed + P5) & M
        h = (h + self.total) & M
        buf = self.buf
        i = 0
        while i + 4 <= len(buf):
            (lane,) = struct.unpack_from("<I", buf, i)
            h = _rotl((h + lane * P3) & M, 17) * P4 & M
            i += 4
        while i < len(buf):
            h = _rotl((h + buf[i] * P5) & M, 11) * P1 & M
            i += 1
        h ^= h >> 15
        h = h * P2 & M
        h ^= h >> 13
        h = h * P3 & M
        h ^= h >> 16
        return h


def xxh32(data: bytes, seed: int = 0) -> int:
    """xxHash32 of ``data``."""
    h = Xxh32(seed)
    h.update(data)
    return h.digest()
