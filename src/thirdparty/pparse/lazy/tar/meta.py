"""tar format helpers (PLAN-tar §3): numbers, checksum, header decoding, pax records, sparse maps.

Written from the POSIX ustar/pax and GNU tar format descriptions. Python's
``tarfile`` is never used.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse

BLOCK = 512
MAX_META = 16 << 20

TYPE_NAMES = {
    "0": "file",
    "\0": "file",
    "1": "hardlink",
    "2": "symlink",
    "3": "chardev",
    "4": "blockdev",
    "5": "dir",
    "6": "fifo",
    "7": "file",  # contiguous file
    "x": "pax",
    "g": "pax-global",
    "L": "gnu-longname",
    "K": "gnu-longlink",
    "S": "file",  # GNU old sparse
    "V": "volume",
    "M": "continuation",
    "D": "dumpdir",
}
NO_DATA_TYPES = frozenset("123456")  # size field is ignored for links, devices, directories, FIFOs
META_TYPES = frozenset("xgLK")

GNU_MAGIC = b"ustar  \0"
POSIX_MAGIC = b"ustar\x0000"


def parse_number(field: bytes) -> int:
    """Decode an octal (NUL/space terminated) or GNU base-256 number field."""
    if field and field[0] & 0x80:
        if field[0] == 0xFF:  # negative, two's complement over the whole field
            return int.from_bytes(field, "big") - (1 << (8 * len(field)))
        return int.from_bytes(bytes([field[0] & 0x7F]) + field[1:], "big")
    text = field.split(b"\0", 1)[0].strip(b" ")
    if not text:
        return 0
    try:
        return int(text, 8)
    except ValueError:
        raise pparse.UnsupportedFormatException(f"bad octal number {bytes(field)!r}") from None


def is_octal_field(field: bytes) -> bool:
    """Whether ``field`` is a plausible octal number (or empty)."""
    text = field.split(b"\0", 1)[0].strip(b" ")
    return all(c in b"01234567" for c in text)


def checksums(block: bytes) -> Tuple[int, int]:
    """``(unsigned, signed)`` sums of the header block with the checksum field counted as spaces."""
    masked = block[:148] + b" " * 8 + block[156:]
    return sum(masked), sum(b - 256 if b > 127 else b for b in masked)


def checksum_ok(block: bytes) -> bool:
    """Whether the stored checksum matches the unsigned or the signed sum (old SunOS tars)."""
    try:
        stored = parse_number(block[148:156])
    except pparse.UnsupportedFormatException:
        return False
    return stored in checksums(block)


def _text(field: bytes) -> str:
    return bytes(field.split(b"\0", 1)[0]).decode("utf-8", "replace")


def decode_header(block: bytes) -> Dict[str, Any]:
    """Decode a 512-byte header block into raw fields (before pax/GNU overrides)."""
    magic = bytes(block[257:265])
    gnu = magic == GNU_MAGIC
    posix = magic[:6] == b"ustar\0"
    flag = chr(block[156])
    h: Dict[str, Any] = {
        "name": _text(block[0:100]),
        "mode": parse_number(block[100:108]),
        "uid": parse_number(block[108:116]),
        "gid": parse_number(block[116:124]),
        "size": parse_number(block[124:136]),
        "mtime": parse_number(block[136:148]),
        "checksum": parse_number(block[148:156]),
        "checksum_ok": checksum_ok(block),
        "typeflag": flag,
        "linkname": _text(block[157:257]),
        "magic": magic.decode("latin-1"),
        "uname": _text(block[265:297]),
        "gname": _text(block[297:329]),
        "devmajor": parse_number(block[329:337]) if block[329] else 0,
        "devminor": parse_number(block[337:345]) if block[337] else 0,
        "dialect": "gnu" if gnu else ("ustar" if posix else "v7"),
    }
    if posix:
        h["prefix"] = _text(block[345:500])
    if gnu:
        h["isextended"] = bool(block[482])
        h["realsize"] = parse_number(block[483:495]) if block[483] else 0
        h["sparse"] = sparse_pairs(block[386:482])
    return h


def sparse_pairs(raw: bytes) -> List[Tuple[int, int]]:
    """``(offset, numbytes)`` pairs from a GNU sparse descriptor area; empty slots end the list."""
    out = []
    for i in range(0, len(raw) - 23, 24):
        if not raw[i]:
            break
        out.append((parse_number(raw[i : i + 12]), parse_number(raw[i + 12 : i + 24])))
    return out


def parse_pax(data: bytes) -> List[Tuple[str, str]]:
    """Parse pax records ``"%d %s=%s\\n"`` into an ordered ``(key, value)`` list.

    Raises:
        UnsupportedFormatException: On a malformed record.
    """
    out = []
    pos = 0
    while pos < len(data):
        sp = data.find(b" ", pos)
        if sp < 0 or not data[pos:sp].isdigit():
            raise pparse.UnsupportedFormatException(f"bad pax record at {pos}")
        length = int(data[pos:sp])
        if length <= sp - pos + 1 or pos + length > len(data) or data[pos + length - 1 : pos + length] != b"\n":
            raise pparse.UnsupportedFormatException(f"bad pax record length at {pos}")
        record = data[sp + 1 : pos + length - 1]
        eq = record.find(b"=")
        if eq < 0:
            raise pparse.UnsupportedFormatException(f"pax record without '=' at {pos}")
        out.append((record[:eq].decode("utf-8", "replace"), record[eq + 1 :].decode("utf-8", "replace")))
        pos += length
    return out


def pax_sparse(records: List[Tuple[str, str]], offset: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Sparse info carried by pax keys: formats 0.0 and 0.1 (map in the keys) or 1.0 (map in the data).

    Raises:
        UnsupportedFormatException: On a malformed number or an inconsistent map.
    """
    try:
        return _pax_sparse(records)
    except ValueError:
        raise pparse.UnsupportedFormatException("bad GNU.sparse pax record", offset=offset) from None


def _pax_sparse(records: List[Tuple[str, str]]) -> Optional[Dict[str, Any]]:
    d = dict(records)
    if not any(k.startswith("GNU.sparse.") for k in d):
        return None
    real = int(d.get("GNU.sparse.realsize") or d.get("GNU.sparse.size") or 0)
    if d.get("GNU.sparse.major") == "1" and d.get("GNU.sparse.minor") == "0":
        return {"map": [], "real_size": real, "format": "pax-1.0"}
    if "GNU.sparse.map" in d:
        nums = [int(x) for x in d["GNU.sparse.map"].split(",") if x != ""]
        if len(nums) % 2:
            raise pparse.UnsupportedFormatException("odd number of values in GNU.sparse.map")
        return {"map": list(zip(nums[0::2], nums[1::2])), "real_size": real, "format": "pax-0.1"}
    offsets = [int(v) for k, v in records if k == "GNU.sparse.offset"]
    sizes = [int(v) for k, v in records if k == "GNU.sparse.numbytes"]
    if len(offsets) != len(sizes):
        raise pparse.UnsupportedFormatException("GNU.sparse.offset/numbytes mismatch")
    return {"map": list(zip(offsets, sizes)), "real_size": real, "format": "pax-0.0"}


def parse_pax10_map(data: bytes) -> Optional[Tuple[List[Tuple[int, int]], int]]:
    """Parse a pax 1.0 sparse map from the start of the data.

    Returns:
        ``(map, padded_length)``, or ``None`` if ``data`` ends before the map does.
    """
    if b"\n" not in data:
        return None  # not even the count line is complete
    lines = data.split(b"\n")
    try:
        count = int(lines[0])
    except ValueError:
        raise pparse.UnsupportedFormatException("bad pax 1.0 sparse map") from None
    if len(lines) - 1 < 1 + 2 * count:  # the last element is an unfinished (maybe empty) line
        return None
    nums = []
    for line in lines[1 : 1 + 2 * count]:
        if not line.isdigit():
            raise pparse.UnsupportedFormatException("bad pax 1.0 sparse map")
        nums.append(int(line))
    used = sum(len(x) + 1 for x in lines[: 1 + 2 * count])
    return list(zip(nums[0::2], nums[1::2])), -(-used // BLOCK) * BLOCK


def check_sparse_map(entries: List[Tuple[int, int]], real_size: int) -> None:
    """Sparse segments must be ordered, non-overlapping and inside the real size."""
    end = 0
    for off, length in entries:
        if off < end or length < 0:
            raise pparse.UnsupportedFormatException("bad sparse map")
        end = off + length
    if end > real_size:
        raise pparse.UnsupportedFormatException("sparse map exceeds the real size")
