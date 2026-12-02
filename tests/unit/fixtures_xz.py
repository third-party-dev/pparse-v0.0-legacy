"""An xz writer for tests (PLAN-xz §11): multi-block streams, sized block headers, filter chains.

Built from the xz file format specification. Block data comes from ``lzma`` (``FORMAT_RAW``);
everything is deterministic. ``xz_bytes(pieces, ...)`` writes one stream with one block per
piece; the index and footer are hand-built.
"""

from __future__ import annotations

import hashlib
import lzma
import struct
import zlib
from typing import Any, Dict, List, Optional, Sequence

CHECK_SIZES = {0: 0, 1: 4, 4: 8, 10: 32}
_CRC64_POLY = 0xC96C5795D7870F42


def _crc64_table() -> List[int]:
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ _CRC64_POLY if c & 1 else c >> 1
        table.append(c)
    return table


_TABLE = _crc64_table()


def crc64(data: bytes) -> int:
    crc = 0xFFFFFFFFFFFFFFFF
    for b in data:
        crc = _TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFFFFFFFFFF


def check_bytes(check: int, data: bytes) -> bytes:
    if check == 0:
        return b""
    if check == 1:
        return struct.pack("<I", zlib.crc32(data) & 0xFFFFFFFF)
    if check == 4:
        return struct.pack("<Q", crc64(data))
    if check == 10:
        return hashlib.sha256(data).digest()
    raise ValueError(f"unsupported check type {check}")


def vli(value: int) -> bytes:
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def stream_header(check: int) -> bytes:
    flags = bytes([0, check])
    return b"\xfd7zXZ\x00" + flags + struct.pack("<I", zlib.crc32(flags) & 0xFFFFFFFF)


def block_header(filters: Sequence[Dict[str, Any]], comp: Optional[int] = None, uncomp: Optional[int] = None) -> bytes:
    """``filters``: ``[{"id": int, "props": bytes}, ...]`` in xz order (last is LZMA2)."""
    flags = len(filters) - 1
    body = b""
    if comp is not None:
        flags |= 0x40
        body += vli(comp)
    if uncomp is not None:
        flags |= 0x80
        body += vli(uncomp)
    for f in filters:
        body += vli(f["id"]) + vli(len(f["props"])) + f["props"]
    raw = bytes([0, flags]) + body
    size = -(-(len(raw) + 4) // 4) * 4
    raw = bytes([size // 4 - 1]) + raw[1:] + bytes(size - 4 - len(raw))
    return raw + struct.pack("<I", zlib.crc32(raw) & 0xFFFFFFFF)


CHAINS = {
    "lzma2": ([], [{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 20}]),
    "bcj+lzma2": ([{"id": 0x04, "props": b""}], [{"id": lzma.FILTER_X86}, {"id": lzma.FILTER_LZMA2, "dict_size": 1 << 20}]),
    "delta+lzma2": (
        [{"id": 0x03, "props": bytes([3])}],
        [{"id": lzma.FILTER_DELTA, "dist": 4}, {"id": lzma.FILTER_LZMA2, "dict_size": 1 << 20}],
    ),
}
LZMA2_1MIB = {"id": 0x21, "props": bytes([16])}  # dictionary size byte 16 = 1 MiB


def block(data: bytes, check: int, chain: str = "lzma2", sizes: bool = False) -> bytes:
    """One block: header, LZMA2 data, padding, check."""
    pre, raw_filters = CHAINS[chain]
    packed = lzma.compress(data, lzma.FORMAT_RAW, filters=raw_filters)
    header = block_header(pre + [LZMA2_1MIB], len(packed) if sizes else None, len(data) if sizes else None)
    body = header + packed
    return body + bytes(-len(body) % 4) + check_bytes(check, data)


def fake_block(comp: int, uncomp: int, check: int, filter_id: int = 0x7F) -> bytes:
    """A block with an unknown filter and arbitrary packed bytes (sizes in the header, so it can be skipped)."""
    packed = bytes((i * 7) & 0xFF for i in range(comp))
    body = block_header([{"id": filter_id, "props": b"\x01\x02"}], comp, uncomp) + packed
    return body + bytes(-len(body) % 4) + bytes(CHECK_SIZES[check])


def index(records: Sequence[tuple]) -> bytes:
    body = b"\x00" + vli(len(records)) + b"".join(vli(u) + vli(n) for u, n in records)
    body += bytes(-(len(body) + 4) % 4)
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def footer(check: int, index_len: int) -> bytes:
    tail = struct.pack("<I", index_len // 4 - 1) + bytes([0, check])
    return struct.pack("<I", zlib.crc32(tail) & 0xFFFFFFFF) + tail + b"YZ"


def xz_bytes(
    pieces: Sequence[bytes], check: int = 4, chain: str = "lzma2", sizes: bool = False, with_index: bool = True
) -> bytes:
    """A stream with one block per piece (``with_index=False`` leaves out the index and footer)."""
    out = stream_header(check)
    recs = []
    pre, raw_filters = CHAINS[chain]
    for piece in pieces:
        blk = block(piece, check, chain, sizes)
        packed = len(lzma.compress(piece, lzma.FORMAT_RAW, filters=raw_filters))
        recs.append(((blk[0] + 1) * 4 + packed + CHECK_SIZES[check], len(piece)))  # unpadded size, uncompressed size
        out += blk
    if not with_index:
        return out
    idx = index(recs)
    return out + idx + footer(check, len(idx))
