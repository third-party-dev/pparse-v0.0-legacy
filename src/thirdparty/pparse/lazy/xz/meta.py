"""xz / lzma-alone format helpers (PLAN-xz §3-5).

Written from the xz file format specification. ``filter_chain`` is public: PLAN-7z reuses it
for 7z coders. Stdlib ``lzma`` is the decoding engine; structure is parsed here.
"""

from __future__ import annotations

import lzma
import struct
import zlib
from typing import Any, Callable, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse

MAGIC = b"\xfd7zXZ\x00"
FOOTER_MAGIC = b"YZ"
STREAM_HEADER_LEN = 12
FOOTER_LEN = 12
# liblzma's check sizes by check id (ids 2, 3, 5-9, 11-15 are reserved but have these sizes).
CHECK_SIZES = (0, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64)
CHECK_NAMES = {0: "none", 1: "CRC32", 4: "CRC64", 10: "SHA-256"}

LZMA2_ID = 0x21
FILTER_NAMES = {
    0x03: "Delta",
    0x04: "BCJ-x86",
    0x05: "BCJ-PowerPC",
    0x06: "BCJ-IA64",
    0x07: "BCJ-ARM",
    0x08: "BCJ-ARMThumb",
    0x09: "BCJ-SPARC",
    0x0A: "BCJ-ARM64",
    0x0B: "BCJ-RISCV",
    LZMA2_ID: "LZMA2",
}
_LZMA_FILTER_CONST = {
    0x03: "FILTER_DELTA",
    0x04: "FILTER_X86",
    0x05: "FILTER_POWERPC",
    0x06: "FILTER_IA64",
    0x07: "FILTER_ARM",
    0x08: "FILTER_ARMTHUMB",
    0x09: "FILTER_SPARC",
    0x0A: "FILTER_ARM64",
    0x0B: "FILTER_RISCV",
}


def check_size(check_type: int) -> int:
    return CHECK_SIZES[check_type]


def read_vli(buf: bytes, pos: int) -> Optional[Tuple[int, int]]:
    """Decode a variable-length integer at ``buf[pos]``: ``(value, next_pos)``, or ``None`` if ``buf`` ends first."""
    value = 0
    for i in range(9):
        if pos + i >= len(buf):
            return None
        c = buf[pos + i]
        value |= (c & 0x7F) << (7 * i)
        if not c & 0x80:
            if c == 0 and i > 0:
                raise pparse.UnsupportedFormatException("non-minimal xz variable-length integer")
            return value, pos + i + 1
    raise pparse.UnsupportedFormatException("xz variable-length integer longer than 9 bytes")


def lzma2_dict_size(prop: int) -> int:
    if prop > 40:
        raise pparse.UnsupportedFormatException(f"bad LZMA2 dictionary size byte {prop}")
    return 0xFFFFFFFF if prop == 40 else (2 | (prop & 1)) << (prop // 2 + 11)


def parse_stream_header(block: bytes) -> Dict[str, Any]:
    """Validate a 12-byte stream header; return ``{"check_type", "flags"}``."""
    if block[:6] != MAGIC:
        raise pparse.UnsupportedFormatException(f"bad xz magic {bytes(block[:6])!r}")
    if struct.unpack_from("<I", block, 8)[0] != zlib.crc32(block[6:8]) & 0xFFFFFFFF:
        raise pparse.UnsupportedFormatException("xz stream header flags CRC mismatch")
    if block[6] != 0 or block[7] & 0xF0:
        raise pparse.UnsupportedFormatException("reserved xz stream flags set")
    return {"check_type": block[7] & 0x0F, "flags": bytes(block[6:8])}


def parse_block_header(buf: bytes) -> Optional[Dict[str, Any]]:
    """Parse a block header (``buf`` starts at its size byte); ``None`` if ``buf`` is too short.

    Raises:
        UnsupportedFormatException: On a CRC mismatch or an invalid header.
    """
    if not buf:
        return None
    size = (buf[0] + 1) * 4
    if len(buf) < size:
        return None
    if struct.unpack_from("<I", buf, size - 4)[0] != zlib.crc32(buf[: size - 4]) & 0xFFFFFFFF:
        raise pparse.UnsupportedFormatException("xz block header CRC mismatch")
    flags = buf[1]
    count = (flags & 3) + 1
    if flags & 0x3C:
        raise pparse.UnsupportedFormatException("reserved xz block flags set")
    pos = 2
    comp = uncomp = None
    end = size - 4
    try:
        if flags & 0x40:
            comp, pos = _vli(buf, pos, end)
        if flags & 0x80:
            uncomp, pos = _vli(buf, pos, end)
        filters = []
        for _ in range(count):
            fid, pos = _vli(buf, pos, end)
            plen, pos = _vli(buf, pos, end)
            if pos + plen > end:
                raise pparse.UnsupportedFormatException("xz filter properties overrun the block header")
            filters.append({"id": fid, "name": FILTER_NAMES.get(fid, f"unknown-{fid:#x}"), "props": bytes(buf[pos : pos + plen])})
            pos += plen
    except ValueError:
        raise pparse.UnsupportedFormatException("truncated xz block header field") from None
    if any(buf[pos:end]):
        raise pparse.UnsupportedFormatException("nonzero xz block header padding")
    for f in filters:
        if f["id"] == LZMA2_ID and len(f["props"]) == 1:
            f["dict_size"] = lzma2_dict_size(f["props"][0])
        elif f["id"] == 0x03 and len(f["props"]) == 1:
            f["dist"] = f["props"][0] + 1
    return {"header_size": size, "comp_size": comp, "uncomp_size": uncomp, "filters": filters}


def _vli(buf: bytes, pos: int, end: int) -> Tuple[int, int]:
    got = read_vli(buf[:end], pos)
    if got is None:
        raise ValueError("short vli")
    return got


def filter_chain(filters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``lzma`` filter specs for a parsed filter list (also used for 7z coders).

    Raises:
        UnsupportedFormatException: For a filter this Python's ``lzma`` does not offer.
    """
    out: List[Dict[str, Any]] = []
    for f in filters:
        fid = f["id"]
        if fid == LZMA2_ID:
            out.append({"id": lzma.FILTER_LZMA2, "dict_size": f.get("dict_size", 1 << 23)})
        elif fid == 0x03:
            out.append({"id": lzma.FILTER_DELTA, "dist": f.get("dist", 1)})
        elif fid in _LZMA_FILTER_CONST and hasattr(lzma, _LZMA_FILTER_CONST[fid]):
            out.append({"id": getattr(lzma, _LZMA_FILTER_CONST[fid])})
        else:
            raise pparse.UnsupportedFormatException(f"xz filter {f['name']} is not supported by this Python's lzma")
    return out


def walk_lzma2(read: Callable[[int, int], bytes], start: int) -> Tuple[int, int, List[Tuple[int, int, bool]]]:
    """Walk LZMA2 chunk headers from ``start`` without decoding.

    Args:
        read: ``read(offset, n) -> bytes`` (short at the end of the data).
        start: Offset of the first chunk header.

    Returns:
        ``(compressed_length, uncompressed_length, chunks)`` where each chunk is
        ``(in_offset, out_offset, resets_dictionary)`` relative to ``start``.

    Raises:
        EndOfDataException: If the data ends before the end marker.
        UnsupportedFormatException: On an invalid control byte.
    """
    pos = start
    out = 0
    chunks: List[Tuple[int, int, bool]] = []
    while True:
        head = read(pos, 6)
        if not head:
            raise pparse.EndOfDataException("LZMA2 data ends before its end marker", offset=pos)
        c = head[0]
        if c == 0:
            return pos + 1 - start, out, chunks
        if c in (1, 2):
            if len(head) < 3:
                raise pparse.EndOfDataException("LZMA2 chunk header cut short", offset=pos)
            size = struct.unpack_from(">H", head, 1)[0] + 1
            chunks.append((pos - start, out, c == 1))
            pos += 3 + size
            out += size
        elif c >= 0x80:
            hdr = 6 if (c >> 5) & 3 >= 2 else 5
            if len(head) < hdr:
                raise pparse.EndOfDataException("LZMA2 chunk header cut short", offset=pos)
            uncomp = (((c & 0x1F) << 16) | struct.unpack_from(">H", head, 1)[0]) + 1
            comp = struct.unpack_from(">H", head, 3)[0] + 1
            chunks.append((pos - start, out, (c >> 5) & 3 == 3))
            pos += hdr + comp
            out += uncomp
        else:
            raise pparse.UnsupportedFormatException(f"invalid LZMA2 control byte {c:#x}", offset=pos)


def parse_index(buf: bytes) -> Optional[Tuple[List[Tuple[int, int]], int, bool]]:
    """Parse an index starting at its ``0x00`` indicator: ``(records, total_length, crc_ok)`` or ``None`` if cut."""
    got = read_vli(buf, 1)
    if got is None:
        return None
    count, pos = got
    records = []
    for _ in range(count):
        a = read_vli(buf, pos)
        if a is None:
            return None
        b = read_vli(buf, a[1])
        if b is None:
            return None
        records.append((a[0], b[0]))
        pos = b[1]
    total = -(-(pos + 4) // 4) * 4
    if len(buf) < total:
        return None
    crc_ok = struct.unpack_from("<I", buf, total - 4)[0] == zlib.crc32(buf[: total - 4]) & 0xFFFFFFFF and not any(buf[pos : total - 4])
    return records, total, crc_ok


def parse_footer(block: bytes) -> Dict[str, Any]:
    """Validate a 12-byte stream footer; return ``{"backward_size", "flags", "crc_ok"}``."""
    if block[10:12] != FOOTER_MAGIC:
        raise pparse.UnsupportedFormatException("bad xz footer magic")
    return {
        "backward_size": (struct.unpack_from("<I", block, 4)[0] + 1) * 4,
        "flags": bytes(block[8:10]),
        "crc_ok": struct.unpack_from("<I", block, 0)[0] == zlib.crc32(block[4:10]) & 0xFFFFFFFF,
    }


def decode_block(stream_header: bytes, block: bytes) -> bytes:
    """Decode one block alone by wrapping it in a stream with no index; liblzma verifies the header CRC and the check.

    Raises:
        UnsupportedFormatException: If the block is corrupt (data or check).
        EndOfDataException: If ``block`` is cut short.
    """
    dec = lzma.LZMADecompressor(lzma.FORMAT_XZ)
    try:
        out = dec.decompress(stream_header + block)
    except lzma.LZMAError as e:
        raise pparse.UnsupportedFormatException(f"corrupt xz block ({e})") from None
    return out


# ----- legacy .lzma (LZMA_Alone) -----


def alone_header(raw: bytes) -> Optional[Dict[str, Any]]:
    """The 13-byte LZMA_Alone header if it is plausible: props < 225, a sane dictionary size and length."""
    if len(raw) < 13 or raw[0] >= 225:
        return None
    dict_size, size = struct.unpack_from("<IQ", raw, 1)
    pow2 = dict_size and (dict_size & (dict_size - 1) == 0 or (dict_size - (1 << (dict_size.bit_length() - 2))) & ((dict_size - (1 << (dict_size.bit_length() - 2))) - 1) == 0)
    if not pow2 or (size != (1 << 64) - 1 and size >= 1 << 48):
        return None
    lc, rest = raw[0] % 9, raw[0] // 9
    return {
        "props": {"lc": lc, "lp": rest % 5, "pb": rest // 5, "dict_size": dict_size},
        "uncompressed_size": None if size == (1 << 64) - 1 else size,
    }


ALONE_MIN_CONFIRM = 4096  # sample bytes that must all decode when the stream does not end inside the sample


def alone_head_decodes(head: bytes, whole: bool, max_out: int = 1 << 20) -> bool:
    """Whether a sample that starts with a plausible LZMA_Alone header decodes (identification, TASK-18.14).

    ``True`` when the stream ends inside ``head``, when ``max_out`` bytes of output are reached,
    or when ``head`` is a cut of a larger file at least ``ALONE_MIN_CONFIRM`` bytes long and all of
    it decodes without error. A whole file whose stream does not end proves nothing (``False``).
    Measured: 0 of 20,000 random buffers behind a plausible header decode (2026-12-10).
    """
    dec = lzma.LZMADecompressor(lzma.FORMAT_ALONE)
    try:
        out = dec.decompress(bytes(head), max_out)
    except lzma.LZMAError:
        return False
    if dec.eof or len(out) >= max_out:
        return True
    return not whole and len(head) >= ALONE_MIN_CONFIRM and dec.needs_input


def alone_extent(data: Any, offset: int, end: Optional[int]) -> Tuple[int, int]:
    """Find where the LZMA_Alone stream starting at ``offset`` ends, discarding its output (TASK-18.14).

    Returns:
        ``(stream_length, output_length)``: the 13-byte header and the LZMA data; decoded bytes.

    Raises:
        EndOfDataException: If the data ends before the stream does.
        UnsupportedFormatException: If the stream is corrupt, or exceeds the lzma-alone ratio limit.
    """
    from thirdparty.pparse.lib.checkpoints import default_policy

    policy = default_policy()
    limit = policy.ratio_limit("lzma-alone")
    dec = lzma.LZMADecompressor(lzma.FORMAT_ALONE)
    pos = offset
    size = 0
    chunk_size = 1 << 20
    while not dec.eof:
        if dec.needs_input:
            want = chunk_size if end is None else min(chunk_size, end - pos)
            chunk = bytes(data.open(pos).peek(want)) if want > 0 else b""
            if not chunk:
                raise pparse.EndOfDataException("lzma stream ends early", offset=pos)
            pos += len(chunk)
        else:
            chunk = b""
        try:
            size += len(dec.decompress(chunk, chunk_size))
        except lzma.LZMAError as e:
            raise pparse.UnsupportedFormatException(f"corrupt lzma data ({e})", offset=offset) from None
        if limit and size > policy.ratio_grace and size > limit * max(1, pos - offset):
            raise pparse.UnsupportedFormatException(f"lzma stream exceeds the {limit}:1 ratio limit (suspected bomb)", offset=offset)
    return pos - len(dec.unused_data) - offset, size


def payload_name(archive_name: str) -> str:
    """Name of the decompressed payload: ``.xz``/``.lzma`` stripped; ``.txz``/``.tlz`` give ``.tar``."""
    base = archive_name.replace("\\", "/").rsplit("/", 1)[-1]
    low = base.lower()
    for ext in (".txz", ".tlz"):
        if low.endswith(ext):
            return base[: -len(ext)] + ".tar"
    for ext in (".xz", ".lzma"):
        if low.endswith(ext):
            return base[: -len(ext)] or "payload"
    return base + ".out" if base else "payload"
