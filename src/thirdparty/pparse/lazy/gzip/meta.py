"""gzip (RFC 1952) constants and header helpers, shared by the parser and its container."""

from __future__ import annotations

import struct
import zlib
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse

MAGIC = b"\x1f\x8b\x08"
FIXED_LEN = 10
TRAILER_LEN = 8
MAX_STRING = 64 * 1024

FTEXT, FHCRC, FEXTRA, FNAME, FCOMMENT = 0x01, 0x02, 0x04, 0x08, 0x10
RESERVED = 0xE0

OS_NAMES = {
    0: "FAT",
    1: "Amiga",
    2: "VMS",
    3: "Unix",
    4: "VM/CMS",
    5: "Atari TOS",
    6: "HPFS",
    7: "Macintosh",
    8: "Z-System",
    9: "CP/M",
    10: "TOPS-20",
    11: "NTFS",
    12: "QDOS",
    13: "Acorn RISCOS",
    255: "unknown",
}

# The empty member that ends every BGZF file.
BGZF_EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


def header_crc16(header: bytes) -> int:
    """Low 16 bits of the CRC-32 of the header bytes (the FHCRC value)."""
    return zlib.crc32(header) & 0xFFFF


def split_extra(extra: bytes) -> List[Dict[str, Any]]:
    """Split an FEXTRA field into ``{"si": "BC", "data": bytes}`` subfields (a short tail is kept as one)."""
    out = []
    pos = 0
    while pos + 4 <= len(extra):
        si1, si2, length = struct.unpack_from("<BBH", extra, pos)
        body = extra[pos + 4 : pos + 4 + length]
        out.append({"si": bytes([si1, si2]).decode("latin-1"), "data": body})
        pos += 4 + length
    if pos < len(extra):
        out.append({"si": "", "data": extra[pos:]})
    return out


def bgzf_bsize(subfields: List[Dict[str, Any]]) -> Optional[int]:
    """BGZF's total member size (``BSIZE`` + 1) from a ``BC`` subfield, or ``None``."""
    for sub in subfields:
        if sub["si"] == "BC" and len(sub["data"]) == 2:
            return struct.unpack("<H", sub["data"])[0] + 1
    return None


def payload_name(archive_name: str, fname: Optional[str]) -> str:
    """Name of the decompressed payload: the stored name, else the archive name without ``.gz``."""
    if fname:
        return fname
    base = archive_name.replace("\\", "/").rsplit("/", 1)[-1]
    low = base.lower()
    if low.endswith((".tgz", ".taz")):
        return base[: -len(".tgz")] + ".tar"
    if low.endswith(".gz"):
        return base[: -len(".gz")] or "payload"
    return base + ".out" if base else "payload"


def looks_like_header(head: bytes) -> bool:
    """Whether ``head`` starts with a plausible gzip member header (fixed part)."""
    if len(head) < FIXED_LEN or head[:3] != MAGIC or head[3] & RESERVED:
        return False
    return head[8] in (0, 2, 4) and (head[9] in OS_NAMES)


def inflate_extent(data: Any, offset: int, end: Optional[int]) -> tuple:
    """Find where a raw DEFLATE stream starting at ``offset`` ends, discarding its output.

    Returns:
        ``(compressed_length, output_length, crc32)``.

    Raises:
        EndOfDataException: If the data ends before the stream does.
        UnsupportedFormatException: If the stream is corrupt.
    """
    dec = zlib.decompressobj(-zlib.MAX_WBITS)
    pos = offset
    size = crc = 0
    pending = b""
    while not dec.eof:
        if pending:
            chunk = pending
        else:
            want = 1 << 20 if end is None else min(1 << 20, end - pos)
            chunk = bytes(data.open(pos).peek(want)) if want > 0 else b""
            if not chunk:
                raise pparse.EndOfDataException("gzip member ends early", offset=pos)
            pos += len(chunk)
        try:
            out = dec.decompress(chunk, 1 << 20)
        except zlib.error as e:
            raise pparse.UnsupportedFormatException(f"corrupt deflate data ({e})", offset=offset) from None
        pending = dec.unconsumed_tail
        size += len(out)
        crc = zlib.crc32(out, crc)
    return pos - len(dec.unused_data) - offset, size, crc & 0xFFFFFFFF
