"""Deterministic RAR writer for tests (TASK-1 plan §9). There are no stored archives.

It writes headers and CRCs for both generations exactly, and member data as it is given:
``store`` members are real; a "compressed" or "encrypted" member is the header for one with
arbitrary bytes as its data (the parser lists such members and never decodes them).

Checked at development time against ``7z`` and ``unar`` (list, test, extract) for the stored
cases; the unit tests do not run those tools.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SIG5 = b"Rar!\x1a\x07\x01\x00"
SIG4 = b"Rar!\x1a\x07\x00"


def vint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


# ----- RAR5 -----


def block5(
    kind: int, flags: int, body: bytes, extra: bytes = b"", data: Optional[bytes] = None, data_size: Optional[int] = None
) -> bytes:
    """One RAR5 block. ``data_size`` overrides the declared size of the data area."""
    if extra:
        flags |= 0x01
    if data is not None:
        flags |= 0x02
    header = vint(kind) + vint(flags)
    if extra:
        header += vint(len(extra))
    if data is not None:
        header += vint(len(data) if data_size is None else data_size)
    header += body + extra
    sized = vint(len(header)) + header
    return struct.pack("<I", zlib.crc32(sized)) + sized + (data or b"")


def record5(kind: int, body: bytes) -> bytes:
    inner = vint(kind) + body
    return vint(len(inner)) + inner


def time_record5(
    mtime: Optional[float] = None, ctime: Optional[float] = None, atime: Optional[float] = None, unix: bool = True, ns: bool = False
) -> bytes:
    flags = (1 if unix else 0) | (2 if mtime is not None else 0) | (4 if ctime is not None else 0)
    flags |= (8 if atime is not None else 0) | (16 if ns and unix else 0)
    body = vint(flags)
    present = [t for t in (mtime, ctime, atime) if t is not None]
    for t in present:
        body += struct.pack("<I", int(t)) if unix else struct.pack("<Q", int(round((t + 11644473600) * 1e7)))
    if ns and unix:
        for t in present:
            body += struct.pack("<I", int(round((t - int(t)) * 1e9)))
    return record5(3, body)


def crypt_fields5(check: bool = True, tweaked: bool = True, kdf: int = 15, iv: Optional[bytes] = b"I" * 16) -> bytes:
    body = vint(0) + vint((1 if check else 0) | (2 if tweaked else 0)) + bytes([kdf]) + b"S" * 16
    if iv is not None:
        body += iv
    if check:
        body += b"C" * 12
    return body


def encryption_record5(**kwargs: Any) -> bytes:
    return record5(1, crypt_fields5(**kwargs))


def hash_record5(digest: bytes = bytes(range(32))) -> bytes:
    return record5(2, vint(0) + digest)


def version_record5(number: int) -> bytes:
    return record5(4, vint(0) + vint(number))


def redirect_record5(kind: int, target: str, is_dir: bool = False) -> bytes:
    raw = target.encode()
    return record5(5, vint(kind) + vint(1 if is_dir else 0) + vint(len(raw)) + raw)


def owner_record5(
    user: Optional[str] = None, group: Optional[str] = None, uid: Optional[int] = None, gid: Optional[int] = None
) -> bytes:
    flags = (1 if user is not None else 0) | (2 if group is not None else 0)
    flags |= (4 if uid is not None else 0) | (8 if gid is not None else 0)
    body = vint(flags)
    for text in (user, group):
        if text is not None:
            body += vint(len(text.encode())) + text.encode()
    for number in (uid, gid):
        if number is not None:
            body += vint(number)
    return record5(6, body)


def main5(
    volume: bool = False, volume_number: int = 0, solid: bool = False, recovery: bool = False, locked: bool = False,
    extra: bytes = b"",
) -> bytes:  # fmt: skip
    flags = (1 if volume else 0) | (2 if volume_number else 0) | (4 if solid else 0)
    flags |= (8 if recovery else 0) | (16 if locked else 0)
    body = vint(flags) + (vint(volume_number) if volume_number else b"")
    return block5(1, 0, body, extra)


def file5(
    name: str,
    data: bytes = b"",
    *,
    mtime: Optional[int] = 1_700_000_000,
    crc: Any = True,
    is_dir: bool = False,
    method: int = 0,
    solid: bool = False,
    dict_exp: int = 0,
    version: int = 0,
    size: Optional[int] = None,
    unknown_size: bool = False,
    host: int = 1,
    attributes: Optional[int] = None,
    extra: bytes = b"",
    service: bool = False,
    split_before: bool = False,
    split_after: bool = False,
    data_size: Optional[int] = None,
    flags: int = 0,
) -> bytes:
    """A RAR5 file (or service) block followed by ``data``. ``crc=True`` computes it from ``data``."""
    if crc is True:
        crc = zlib.crc32(data)
    fflags = (1 if is_dir else 0) | (2 if mtime is not None else 0) | (4 if crc is not None else 0)
    fflags |= 8 if unknown_size else 0
    if attributes is None:
        attributes = (0o040755 if is_dir else 0o100644) if host == 1 else (0x10 if is_dir else 0x20)
    raw = name.encode("utf-8")
    body = vint(fflags) + vint(len(data) if size is None else size) + vint(attributes)
    if mtime is not None:
        body += struct.pack("<I", mtime)
    if crc is not None:
        body += struct.pack("<I", crc)
    body += vint(version | (0x40 if solid else 0) | (method << 7) | (dict_exp << 10))
    body += vint(host) + vint(len(raw)) + raw
    flags |= (0x08 if split_before else 0) | (0x10 if split_after else 0)
    return block5(3 if service else 2, flags, body, extra, None if is_dir else data, data_size)


def end5(more: bool = False) -> bytes:
    return block5(5, 0, vint(1 if more else 0))


def crypt_header5(check: bool = True) -> bytes:
    """The archive encryption header: every later header is encrypted."""
    return block5(4, 0, crypt_fields5(check=check, tweaked=False, iv=None))


def rar5(blocks: Iterable[bytes], sfx: bytes = b"", end: Optional[bytes] = None, **main: Any) -> bytes:
    """A RAR5 archive: signature, main header, ``blocks``, end header (``end=b""`` leaves it out)."""
    return sfx + SIG5 + main5(**main) + b"".join(blocks) + (end5() if end is None else end)


# ----- RAR4 -----


def dos_time(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> int:
    return (year - 1980) << 25 | month << 21 | day << 16 | hour << 11 | minute << 5 | second // 2


def block4(kind: int, flags: int, body: bytes, data: bytes = b"") -> bytes:
    header = struct.pack("<BHH", kind, flags, 7 + len(body)) + body
    return struct.pack("<H", zlib.crc32(header) & 0xFFFF) + header + data


def main4(
    volume: bool = False, solid: bool = False, new_naming: bool = False, first: bool = False, encrypted: bool = False,
    locked: bool = False, recovery: bool = False,
) -> bytes:  # fmt: skip
    flags = (0x0001 if volume else 0) | (0x0004 if locked else 0) | (0x0008 if solid else 0)
    flags |= (0x0010 if new_naming else 0) | (0x0040 if recovery else 0) | (0x0080 if encrypted else 0)
    flags |= 0x0100 if first else 0
    return block4(0x73, flags, bytes(6))


def packed_name4(name: str) -> bytes:
    """``plain name, 0, UTF-16 code units`` in the simplest packed form (two bytes a unit)."""
    plain = name.encode("ascii", "replace")
    units = struct.unpack(f"<{len(name.encode('utf-16-le')) // 2}H", name.encode("utf-16-le"))
    enc = bytearray([0])
    for i in range(0, len(units), 4):
        group = units[i : i + 4]
        flag = 0
        for j in range(len(group)):
            flag |= 2 << (6 - 2 * j)
        enc.append(flag)
        for unit in group:
            enc += struct.pack("<H", unit)
    return plain + b"\0" + bytes(enc)


def file4(
    name: str,
    data: bytes = b"",
    *,
    ftime: int = dos_time(2023, 11, 14, 22, 13, 20),
    crc: Any = True,
    is_dir: bool = False,
    method: int = 0,
    solid: bool = False,
    dict_bits: int = 0,
    unp_ver: int = 29,
    size: Optional[int] = None,
    host: int = 3,
    attributes: Optional[int] = None,
    unicode_name: bool = False,
    raw_name: Optional[bytes] = None,
    large: bool = False,
    salt: Optional[bytes] = None,
    encrypted: bool = False,
    ext_time: bytes = b"",
    service: bool = False,
    split_before: bool = False,
    split_after: bool = False,
    data_size: Optional[int] = None,
) -> bytes:
    """A RAR4 file block (or new-style sub-block) followed by ``data``."""
    if crc is True:
        crc = zlib.crc32(data)
    if attributes is None:
        attributes = (0o040755 if is_dir else 0o100644) if host == 3 else (0x10 if is_dir else 0x20)
    raw = raw_name if raw_name is not None else (packed_name4(name) if unicode_name else name.encode("utf-8"))
    flags = 0x8000 | (0x01 if split_before else 0) | (0x02 if split_after else 0) | (0x04 if encrypted else 0)
    flags |= (0x10 if solid else 0) | ((7 if is_dir else dict_bits) << 5) | (0x100 if large else 0)
    flags |= (0x200 if unicode_name or raw_name is not None and b"\0" in raw_name else 0)
    flags |= (0x400 if salt is not None else 0) | (0x1000 if ext_time else 0)
    pack = len(data) if data_size is None else data_size
    unpacked = len(data) if size is None else size
    body = struct.pack(
        "<IIBIIBBHI", pack & 0xFFFFFFFF, unpacked & 0xFFFFFFFF, host, crc or 0, ftime, unp_ver, 0x30 + method, len(raw), attributes
    )
    if large:
        body += struct.pack("<II", pack >> 32, unpacked >> 32)
    body += raw + (salt or b"") + ext_time
    return block4(0x7A if service else 0x74, flags, body, data)


def end4(more: bool = False, volume_number: Optional[int] = None, data_crc: Optional[int] = None) -> bytes:
    flags = 0x4000 | (0x0001 if more else 0) | (0x0002 if data_crc is not None else 0)
    flags |= 0x0008 if volume_number is not None else 0
    body = b""
    if data_crc is not None:
        body += struct.pack("<I", data_crc)
    if volume_number is not None:
        body += struct.pack("<H", volume_number)
    return block4(0x7B, flags, body)


def rar4(blocks: Iterable[bytes], sfx: bytes = b"", end: Optional[bytes] = None, **main: Any) -> bytes:
    """A RAR4 archive: marker, main header, ``blocks``, end header (``end=b""`` leaves it out)."""
    return sfx + SIG4 + main4(**main) + b"".join(blocks) + (end4() if end is None else end)


# ----- both -----


def stored(files: Sequence[Tuple[str, bytes]], generation: int = 5, **kwargs: Any) -> bytes:
    """An archive of stored files; a name ending in ``/`` is a directory."""
    make, pack = (file5, rar5) if generation == 5 else (file4, rar4)
    blocks: List[bytes] = []
    for name, data in files:
        if name.endswith("/"):
            blocks.append(make(name.rstrip("/"), is_dir=True, crc=None if generation == 5 else 0))
        else:
            blocks.append(make(name, data))
    return pack(blocks, **kwargs)


SAMPLE_FILES: List[Tuple[str, bytes]] = [
    ("readme.txt", b"hello rar\n"),
    ("models/", b""),
    ("models/weights.bin", bytes(range(256)) * 20),
    ("models/empty", b""),
    ("über/中文.txt", "unicode ✓\n".encode()),
]


def expected(files: Sequence[Tuple[str, bytes]] = SAMPLE_FILES) -> Dict[str, bytes]:
    return {name: data for name, data in files if not name.endswith("/")}


# ----- volume sets -----


def volume_name(base: str, index: int, new_naming: bool = True, width: int = 1) -> str:
    """The file name of volume ``index`` (0 = first)."""
    if new_naming:
        return f"{base}.part{index + 1:0{width}d}.rar"
    return f"{base}.rar" if index == 0 else f"{base}.{'rstuvwxyz'[(index - 1) // 100]}{(index - 1) % 100:02d}"


def volume_set(
    files: Sequence[Tuple[str, bytes]],
    capacity: int,
    generation: int = 5,
    new_naming: bool = True,
    base: str = "set",
    width: int = 1,
) -> Dict[str, bytes]:
    """A set of volumes, each holding at most ``capacity`` bytes of stored member data.

    A file that does not fit is cut: every piece but the last carries the CRC of its own
    bytes, the last piece the CRC of the whole file (checked with ``7z t``).
    """
    make = file5 if generation == 5 else file4
    volumes: List[List[bytes]] = [[]]
    room = capacity
    for name, data in files:
        pos, first = 0, True
        while True:
            take = min(len(data) - pos, room)
            last = pos + take == len(data)
            if take == 0 and not last:
                volumes.append([])
                room = capacity
                continue
            part = data[pos : pos + take]
            crc = zlib.crc32(data) if last else zlib.crc32(part)
            volumes[-1].append(make(name, part, size=len(data), crc=crc, split_before=not first, split_after=not last))
            room -= take
            pos += take
            first = False
            if last:
                break
            volumes.append([])
            room = capacity
    out: Dict[str, bytes] = {}
    for i, blocks in enumerate(volumes):
        more = i + 1 < len(volumes)
        if generation == 5:
            raw = SIG5 + main5(volume=True, volume_number=i) + b"".join(blocks) + end5(more=more)
        else:
            raw = SIG4 + main4(volume=True, new_naming=new_naming, first=i == 0) + b"".join(blocks)
            raw += end4(more=more, volume_number=i)
        out[volume_name(base, i, new_naming, width)] = raw
    return out


VOLUME_FILES: List[Tuple[str, bytes]] = [
    ("first.txt", b"first file\n" * 20),
    ("big.bin", bytes(range(256)) * 9),
    ("small.txt", b"small"),
    ("tail.bin", bytes(reversed(range(256))) * 3),
]
