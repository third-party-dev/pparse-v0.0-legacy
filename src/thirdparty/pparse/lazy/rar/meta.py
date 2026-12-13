"""RAR header layouts, both generations (docs: PLAN in TASK-1 §3).

Everything here works on ``bytes`` already read by a state: nothing reads the file. A header
that does not fit its own declared size is a format error (``UnsupportedFormatException``);
"not enough data yet" is decided by the states, from the framing helpers ``frame5``/``frame4``.

RAR5 (signature ``Rar!\\x1a\\x07\\x01\\x00``) frames every block as::

    u32 crc32 | vint header_size | header_size bytes: vint type, vint flags, [vint extra_size],
    [vint data_size], type-specific fields, extra area | data area (data_size bytes)

RAR 1.5-4.x ("RAR4", signature ``Rar!\\x1a\\x07\\x00``)::

    u16 crc (low half of a CRC-32 of the bytes after it) | u8 type | u16 flags | u16 head_size |
    [u32 add_size when flags & 0x8000] ... | data (add_size bytes)

Written from the published RAR technical notes; no UnRAR source was used.
"""

from __future__ import annotations

import calendar
import struct
import zlib
from typing import Any, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse

SIG5 = b"Rar!\x1a\x07\x01\x00"
SIG4 = b"Rar!\x1a\x07\x00"
SIG_COMMON = b"Rar!\x1a\x07"

MAX_SFX = 1 << 20  # how far a self-extractor's signature is searched for
RECOVER_MAX = 64 << 20  # how far the next header is searched for after a damaged one (recover=True)
MAX_HEADER5 = (1 << 21) - 1  # the header size is a vint of at most 3 bytes
FRAME4 = 7  # crc, type, flags, head_size

# RAR5 block types
MAIN5, FILE5, SERVICE5, CRYPT5, END5 = 1, 2, 3, 4, 5
# RAR5 block flags
HF_EXTRA, HF_DATA, HF_SKIP_UNKNOWN, HF_SPLIT_BEFORE, HF_SPLIT_AFTER, HF_CHILD, HF_INHERITED = 1, 2, 4, 8, 16, 32, 64

# RAR4 block types
MARK4, MAIN4, FILE4, COMMENT4, AV4, SUB4, PROTECT4, SIGN4, NEWSUB4, END4 = 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x7B
LONG_BLOCK4 = 0x8000  # an add_size field follows the frame
SKIP_UNKNOWN4 = 0x4000

HOST_OS5 = {0: "windows", 1: "unix"}
HOST_OS4 = {0: "msdos", 1: "os2", 2: "windows", 3: "unix", 4: "macos", 5: "beos"}
REDIRECT5 = {1: "symlink", 2: "symlink", 3: "junction", 4: "hardlink", 5: "copy"}


def bad(message: str, offset: Optional[int] = None) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(message, offset=offset)


def read_vint(buf: bytes, pos: int) -> Optional[Tuple[int, int]]:
    """``(value, next position)`` of the vint at ``pos``, or ``None`` when ``buf`` ends inside it.

    7 bits a byte, low bits first, the high bit set on every byte but the last; at most 10
    bytes (64 bits). A longer one is a format error.
    """
    value = 0
    for i in range(10):
        if pos + i >= len(buf):
            return None
        byte = buf[pos + i]
        value |= (byte & 0x7F) << (7 * i)
        if not byte & 0x80:
            return value & 0xFFFFFFFFFFFFFFFF, pos + i + 1
    raise bad("rar5 vint longer than 10 bytes")


class Fields:
    """Reads fields in order from one header; running out of bytes is a format error."""


    def __init__(self, buf: bytes, pos: int = 0, end: Optional[int] = None, offset: int = 0) -> None:
        self.buf = buf
        self.pos = pos
        self.end = len(buf) if end is None else end
        self.offset = offset  # file offset of buf[0], for error messages


    def left(self) -> int:
        return self.end - self.pos


    def take(self, n: int, what: str) -> bytes:
        if n < 0 or n > self.end - self.pos:
            raise bad(f"rar header too short for {what}", self.offset + self.pos)
        out = self.buf[self.pos : self.pos + n]
        self.pos += n
        return out


    def vint(self, what: str) -> int:
        got = read_vint(self.buf[: self.end], self.pos)
        if got is None:
            raise bad(f"rar header too short for {what}", self.offset + self.pos)
        value, self.pos = got
        return value


    def u8(self, what: str) -> int:
        return self.take(1, what)[0]


    def u16(self, what: str) -> int:
        return int(struct.unpack("<H", self.take(2, what))[0])


    def u32(self, what: str) -> int:
        return int(struct.unpack("<I", self.take(4, what))[0])


    def u64(self, what: str) -> int:
        return int(struct.unpack("<Q", self.take(8, what))[0])


# ----- times -----


def dos_time(value: int) -> Optional[float]:
    """Seconds since the epoch for a DOS date and time (which has no time zone: read as UTC)."""
    second, minute, hour = (value & 0x1F) * 2, (value >> 5) & 0x3F, (value >> 11) & 0x1F
    day, month, year = (value >> 16) & 0x1F, (value >> 21) & 0x0F, ((value >> 25) & 0x7F) + 1980
    if not (1 <= month <= 12 and 1 <= day <= 31 and hour < 24 and minute < 60 and second < 60):
        return None
    try:
        return float(calendar.timegm((year, month, day, hour, minute, second, 0, 0, 0)))
    except (ValueError, OverflowError):
        return None


def filetime(value: int) -> float:
    """Seconds since the epoch for a Windows FILETIME (100 ns units since 1601)."""
    return value / 1e7 - 11644473600.0


# ----- RAR5 -----


def frame5(buf: bytes) -> Optional[Tuple[int, int, int]]:
    """``(crc, header_size, prefix length)`` from the first bytes of a block, or ``None`` if ``buf`` is too short."""
    if len(buf) < 5:
        return None
    got = read_vint(buf[:7], 4)
    if got is None:
        if len(buf) >= 7:
            raise bad("rar5 header size field longer than 3 bytes")
        return None
    size, pos = got
    if size == 0 or size > MAX_HEADER5:
        raise bad(f"bad rar5 header size {size}")
    return int(struct.unpack("<I", buf[:4])[0]), size, pos


def crc5_ok(block: bytes) -> bool:
    """Whether a whole RAR5 header (crc, size, header bytes) matches its CRC."""
    return zlib.crc32(block[4:]) == struct.unpack("<I", block[:4])[0]


def dict_size5(info: int) -> Tuple[int, int]:
    """``(algorithm version, dictionary size in bytes)`` from the compression information field."""
    version = info & 0x3F
    if version == 0:
        return version, (128 << 10) << ((info >> 10) & 0x0F)
    # RAR 7: a 5-bit exponent and a 5-bit fraction in 1/32 of the exponent's size.
    size = (128 << 10) << ((info >> 10) & 0x1F)
    return version, size + (size >> 5) * ((info >> 15) & 0x1F)


def parse5(header: bytes, offset: int = 0) -> Dict[str, Any]:
    """Decode the ``header_size`` bytes of a RAR5 block (from the type field on).

    Returns ``{"type", "flags", "data_size", "extra": [(type, bytes)], ...type fields...}``.
    """
    f = Fields(header, offset=offset)
    out: Dict[str, Any] = {"generation": 5, "type": f.vint("block type"), "flags": f.vint("block flags")}
    flags = out["flags"]
    extra_size = f.vint("extra area size") if flags & HF_EXTRA else 0
    out["data_size"] = f.vint("data area size") if flags & HF_DATA else 0
    if extra_size > f.left():
        raise bad("rar5 extra area larger than its header", offset)
    f.end -= extra_size  # the type-specific fields stop where the extra area starts
    kind = out["type"]
    if kind == MAIN5:
        aflags = f.vint("archive flags")
        out.update(
            {
                "volume": bool(aflags & 1),
                "volume_number": f.vint("volume number") if aflags & 2 else 0,
                "solid": bool(aflags & 4),
                "recovery_record": bool(aflags & 8),
                "locked": bool(aflags & 16),
            }
        )
    elif kind in (FILE5, SERVICE5):
        fflags = f.vint("file flags")
        size = f.vint("unpacked size")
        out["attributes"] = f.vint("attributes")
        out["mtime"] = float(f.u32("mtime")) if fflags & 2 else None
        out["crc"] = f.u32("data crc") if fflags & 4 else None
        info = f.vint("compression information")
        host = f.vint("host os")
        name = f.take(f.vint("name length"), "name")
        version, dictionary = dict_size5(info)
        out.update(
            {
                "is_dir": bool(fflags & 1),
                "size": None if fflags & 8 else size,
                "version": version,
                "solid": bool(info & 0x40),
                "method": (info >> 7) & 7,
                "dict_size": dictionary,
                "host_os": HOST_OS5.get(host, f"unknown-{host}"),
                "name": name.decode("utf-8", "replace"),
                "split_before": bool(flags & HF_SPLIT_BEFORE),
                "split_after": bool(flags & HF_SPLIT_AFTER),
            }
        )
    elif kind == CRYPT5:
        out["encryption"] = _crypt5(f, with_iv=False)
    elif kind == END5:
        out["more_volumes"] = bool(f.vint("end flags") & 1)
    f.pos, f.end = f.end, f.end + extra_size
    out["extra"] = _extra5(f) if kind in (MAIN5, FILE5, SERVICE5) else []
    if kind in (FILE5, SERVICE5):
        _file_extra5(out)
    return out


def _extra5(f: Fields) -> List[Tuple[int, bytes]]:
    records = []
    while f.left() > 0:
        size = f.vint("extra record size")
        body = Fields(f.take(size, "extra record"), offset=f.offset + f.pos - size)
        records.append((body.vint("extra record type"), body.buf[body.pos :]))
    return records


def _crypt5(f: Fields, with_iv: bool) -> Dict[str, Any]:
    version = f.vint("encryption version")
    flags = f.vint("encryption flags")
    out = {
        "cipher": "aes-256-cbc" if version == 0 else f"unknown-{version}",
        "kdf_count": f.u8("kdf count"),
        "salt": f.take(16, "salt"),
        "iv": f.take(16, "iv") if with_iv else None,
        "password_check": bool(flags & 1),
        "tweaked_checksums": bool(flags & 2),
        "check": None,
    }
    if flags & 1:
        out["check"] = f.take(12, "password check value")
    return out


def _file_extra5(out: Dict[str, Any]) -> None:
    """Fill the fields that live in a file header's extra area. A record that does not parse is kept raw."""
    out.update({"encryption": None, "hash": None, "ctime": None, "atime": None, "redirect": None, "owner": None})
    out["file_version"] = None
    unknown = []
    for kind, body in out["extra"]:
        f = Fields(body)
        try:
            if kind == 1:
                out["encryption"] = _crypt5(f, with_iv=True)
            elif kind == 2:
                algo = f.vint("hash type")
                if algo == 0:
                    out["hash"] = {"blake2sp": f.take(32, "hash").hex()}
                else:
                    out["hash"] = {f"unknown-{algo}": body[f.pos :].hex()}
            elif kind == 3:
                flags = f.vint("time flags")
                unix = bool(flags & 1)
                times: Dict[str, Optional[float]] = {}
                for name, bit in (("mtime", 2), ("ctime", 4), ("atime", 8)):
                    if flags & bit:
                        times[name] = float(f.u32(name)) if unix else filetime(f.u64(name))
                if unix and flags & 16:
                    for name, bit in (("mtime", 2), ("ctime", 4), ("atime", 8)):
                        if flags & bit:
                            times[name] = (times[name] or 0.0) + (f.u32(name) & 0x3FFFFFFF) / 1e9
                out.update(times)
            elif kind == 4:
                f.vint("version flags")
                out["file_version"] = f.vint("file version")
            elif kind == 5:
                rtype = f.vint("redirection type")
                rflags = f.vint("redirection flags")
                target = f.take(f.vint("redirection name length"), "redirection name").decode("utf-8", "replace")
                out["redirect"] = {"type": REDIRECT5.get(rtype, f"unknown-{rtype}"), "target": target, "dir": bool(rflags & 1)}
            elif kind == 6:
                flags = f.vint("owner flags")
                owner: Dict[str, Any] = {"user": None, "group": None, "uid": None, "gid": None}
                if flags & 1:
                    owner["user"] = f.take(f.vint("user name length"), "user name").decode("utf-8", "replace")
                if flags & 2:
                    owner["group"] = f.take(f.vint("group name length"), "group name").decode("utf-8", "replace")
                if flags & 4:
                    owner["uid"] = f.vint("uid")
                if flags & 8:
                    owner["gid"] = f.vint("gid")
                out["owner"] = owner
            else:
                unknown.append(kind)
        except pparse.UnsupportedFormatException:
            unknown.append(kind)
    out["extra_unparsed"] = unknown


# ----- RAR4 -----


def frame4(buf: bytes) -> Optional[Tuple[int, int, int, int]]:
    """``(crc16, type, flags, head_size)`` of a RAR4 block, or ``None`` if ``buf`` is shorter than the frame."""
    if len(buf) < FRAME4:
        return None
    crc, kind, flags, size = struct.unpack("<HBHH", buf[:FRAME4])
    if size < FRAME4:
        raise bad(f"bad rar4 header size {size}")
    return crc, kind, flags, size


def crc4_ok(block: bytes) -> bool:
    """Whether a whole RAR4 header matches its 16-bit CRC."""
    return zlib.crc32(block[2:]) & 0xFFFF == struct.unpack("<H", block[:2])[0]


def unicode_name4(raw: bytes) -> str:
    """A RAR4 name stored as ``plain name, 0, packed UTF-16`` (the plain name alone when there is no 0)."""
    zero = raw.find(b"\0")
    if zero < 0:
        return raw.decode("utf-8", "replace")
    plain, enc = raw[:zero], raw[zero + 1 :]
    if not enc:
        return plain.decode("utf-8", "replace")
    high = enc[0] << 8
    pos, flags, bits = 1, 0, 0
    out: List[int] = []
    limit = len(raw) * 2 + 2  # a packed name is never longer than this
    while pos < len(enc) and len(out) < limit:
        if bits == 0:
            flags, bits = enc[pos], 8
            pos += 1
            if pos >= len(enc):
                break
        bits -= 2
        mode = (flags >> bits) & 3
        if mode == 0:
            out.append(enc[pos])
            pos += 1
        elif mode == 1:
            out.append(enc[pos] | high)
            pos += 1
        elif mode == 2:
            if pos + 1 >= len(enc):
                break
            out.append(enc[pos] | enc[pos + 1] << 8)
            pos += 2
        else:
            count = enc[pos]
            pos += 1
            correction = None
            if count & 0x80:
                if pos >= len(enc):
                    break
                correction = enc[pos]
                pos += 1
            for _ in range((count & 0x7F) + 2):
                at = len(out)
                if at >= len(plain) or len(out) >= limit:
                    break
                out.append(plain[at] if correction is None else ((plain[at] + correction) & 0xFF) | high)
    return struct.pack(f"<{len(out)}H", *out).decode("utf-16-le", "replace")


def _ext_time4(f: Fields, mtime: Optional[float]) -> Dict[str, Optional[float]]:
    flags = f.u16("extended time flags")
    out: Dict[str, Optional[float]] = {"mtime": mtime, "ctime": None, "atime": None, "arctime": None}
    for i, name in ((3, "mtime"), (2, "ctime"), (1, "atime"), (0, "arctime")):
        mode = (flags >> (i * 4)) & 0x0F
        if not mode & 8:
            continue
        base = out["mtime"] if name == "mtime" else dos_time(f.u32(name))
        rem = 0
        for _ in range(mode & 3):
            rem = (f.u8(name) << 16) | (rem >> 8)
        if base is not None:
            base += (1 if mode & 4 else 0) + rem / 1e7
        out[name] = base
    return out


def parse4(header: bytes, offset: int = 0) -> Dict[str, Any]:
    """Decode a whole RAR4 block header (``head_size`` bytes, from the CRC on).

    Returns ``{"type", "flags", "data_size", ...type fields...}``; ``data_size`` is the size of
    the data that follows the header.
    """
    f = Fields(header, offset=offset)
    f.u16("crc")
    kind, flags = f.u8("type"), f.u16("flags")
    f.u16("header size")
    out: Dict[str, Any] = {"generation": 4, "type": kind, "flags": flags, "data_size": 0}
    if kind == MAIN4:
        out.update(
            {
                "volume": bool(flags & 0x0001),
                "locked": bool(flags & 0x0004),
                "solid": bool(flags & 0x0008),
                "new_naming": bool(flags & 0x0010),
                "recovery_record": bool(flags & 0x0040),
                "headers_encrypted": bool(flags & 0x0080),
                "first_volume": bool(flags & 0x0100),
            }
        )
    elif kind in (FILE4, NEWSUB4):
        pack, size = f.u32("packed size"), f.u32("unpacked size")
        host = f.u8("host os")
        crc = f.u32("file crc")
        mtime = dos_time(f.u32("file time"))
        version, method = f.u8("unpack version"), f.u8("method")
        name_size, attributes = f.u16("name size"), f.u32("attributes")
        if flags & 0x0100:
            pack |= f.u32("high packed size") << 32
            size |= f.u32("high unpacked size") << 32
        raw = f.take(name_size, "name")
        salt = f.take(8, "salt") if flags & 0x0400 else None
        times = _ext_time4(f, mtime) if flags & 0x1000 and f.left() >= 2 else {"mtime": mtime, "ctime": None, "atime": None}
        dictionary = (flags >> 5) & 7
        out.update(
            {
                "data_size": pack,
                "is_dir": dictionary == 7,
                "size": size,
                "attributes": attributes,
                "crc": crc,
                "version": version,
                "solid": bool(flags & 0x0010),
                "method": method - 0x30 if 0x30 <= method <= 0x35 else method,
                "dict_size": 0 if dictionary == 7 else (64 << 10) << dictionary,
                "host_os": HOST_OS4.get(host, f"unknown-{host}"),
                "name": unicode_name4(raw) if flags & 0x0200 else raw.decode("utf-8", "replace"),
                "split_before": bool(flags & 0x0001),
                "split_after": bool(flags & 0x0002),
                "mtime": times["mtime"],
                "ctime": times["ctime"],
                "atime": times["atime"],
                "hash": None,
                "redirect": None,
                "owner": None,
                "file_version": None,
                "extra_unparsed": [],
                "encryption": None,
            }
        )
        if flags & 0x0004:
            cipher = "aes-128-cbc" if version >= 29 else "legacy"
            out["encryption"] = {
                "cipher": cipher, "kdf_count": None, "salt": salt, "iv": None,
                "password_check": False, "tweaked_checksums": False, "check": None,
            }  # fmt: skip
    elif kind == END4:
        out["more_volumes"] = bool(flags & 0x0001)
        if flags & 0x0002:
            out["archive_crc"] = f.u32("archive data crc")
        if flags & 0x0008:
            out["volume_number"] = f.u16("volume number")
    elif flags & LONG_BLOCK4:
        out["data_size"] = f.u32("add size")
    return out


def unix_mode(header: Dict[str, Any]) -> Optional[int]:
    """The Unix mode bits when the header was written on Unix."""
    return header["attributes"] & 0xFFFF if header.get("host_os") == "unix" else None
