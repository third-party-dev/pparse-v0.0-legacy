"""A tar archive writer for tests (PLAN-tar §9). Python's ``tarfile`` is never used.

Written from the POSIX ustar/pax and GNU tar format descriptions. Everything is
generated at test time and deterministically (fixed times, ids and names), so a
fixed spec always gives the same bytes.

``tar_bytes(entries, dialect=..., style=..., checksum=..., pad_record=..., end_marker=...)``:

- ``dialect``: ``"v7"``, ``"ustar"``, ``"gnu"`` or ``"pax"``.
- ``style`` (pax/gnu conventions): ``"gnu"`` (default; ``././@LongLink``, base-256, old sparse),
  ``"bsdtar"`` (a pax ``x`` header for every entry, with ``mtime`` and ``LIBARCHIVE.creationtime``;
  ``SCHILY.xattr.*`` and other keys come from an entry's ``pax``), ``"posix"`` (plain pax with a
  ``g`` global header).
- Sparse pax layouts follow GNU tar (checked against GNU tar 1.35 output): 0.0 keeps the real
  name in the header; 0.1 and 1.0 use ``GNUSparseFile.0/<name>`` plus ``GNU.sparse.name``.
- ``checksum``: ``"unsigned"`` or ``"signed"`` (old SunOS tars sum signed bytes).
- ``pad_record``: pad to a 10240-byte record after the end marker; ``end_marker=False`` writes
  a streamed tar with no end blocks.

An entry is a dict: ``path``, ``data`` (the logical content), ``type`` (typeflag, default ``"0"``),
``linkpath``, ``mode``, ``uid``, ``gid``, ``uname``, ``gname``, ``mtime`` (int or float),
``base256`` (force base-256 numbers), ``pax`` (extra pax records), and for sparse files
``sparse={"map": [(offset, length), ...], "format": "gnu-old"|"pax-0.0"|"pax-0.1"|"pax-1.0"}``
(``data`` is the whole logical file; bytes outside the map must be zero; ``real_size`` may
claim a larger logical size than ``data`` holds, so huge sparse files cost nothing).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

BLOCK = 512
RECORD = 10240
FIXED_MTIME = 1733011200


def _octal(value: int, width: int) -> bytes:
    """``width - 1`` octal digits and a NUL; GNU base-256 when the value does not fit."""
    text = b"%0*o" % (width - 1, value) if value >= 0 else b""
    if value < 0 or len(text) > width - 1:
        return base256(value, width)
    return text + b"\0"


def base256(value: int, width: int) -> bytes:
    """GNU base-256: a leading 0x80 (positive) or 0xff (negative) and a big-endian number."""
    if value >= 0:
        return bytes([0x80]) + value.to_bytes(width - 1, "big")
    return (value + (1 << (8 * width))).to_bytes(width, "big")


def _field(raw: bytes, width: int) -> bytes:
    if len(raw) > width:
        raise ValueError(f"{raw!r} does not fit a {width}-byte field")
    return raw + bytes(width - len(raw))


def header_block(
    name: bytes,
    *,
    typeflag: str = "0",
    size: int = 0,
    mode: int = 0o644,
    uid: int = 0,
    gid: int = 0,
    mtime: int = FIXED_MTIME,
    linkname: bytes = b"",
    magic: bytes = b"ustar\x0000",
    uname: str = "",
    gname: str = "",
    prefix: bytes = b"",
    checksum: str = "unsigned",
    base256_numbers: bool = False,
    extra: Optional[Dict[int, bytes]] = None,
) -> bytes:
    """One 512-byte header. ``extra`` overlays raw bytes at offsets (GNU sparse fields)."""
    num = (lambda v, w: base256(v, w)) if base256_numbers else _octal
    blk = bytearray(BLOCK)
    blk[0:100] = _field(name, 100)
    blk[100:108] = _octal(mode, 8)
    blk[108:116] = num(uid, 8)
    blk[116:124] = num(gid, 8)
    blk[124:136] = num(size, 12)
    blk[136:148] = num(mtime, 12)
    blk[148:156] = b" " * 8
    blk[156:157] = typeflag.encode("latin-1")
    blk[157:257] = _field(linkname, 100)
    blk[257:265] = _field(magic, 8)
    blk[265:297] = _field(uname.encode(), 32)
    blk[297:329] = _field(gname.encode(), 32)
    if magic != b"":
        blk[329:337] = _octal(0, 8)
        blk[337:345] = _octal(0, 8)
    blk[345:500] = _field(prefix, 155)
    for off, raw in (extra or {}).items():
        blk[off : off + len(raw)] = raw
    total = sum(blk) if checksum == "unsigned" else sum(b - 256 if b > 127 else b for b in blk)
    blk[148:156] = b"%06o\0 " % (total & 0o777777)
    return bytes(blk)


def pax_record(key: str, value: str) -> bytes:
    """``"%d %s=%s\\n"`` where the length counts the whole record, including its own digits."""
    body = f" {key}={value}\n".encode()
    n = len(body) + 1
    while len(str(n)) + len(body) != n:
        n = len(str(n)) + len(body)
    return str(n).encode() + body


def _pad(data: bytes) -> bytes:
    return data + bytes(-len(data) % BLOCK)


def _fmt_time(t: float) -> str:
    return str(int(t)) if float(t).is_integer() else f"{t:.9f}".rstrip("0")


def _stored_and_map(entry: Dict[str, Any]) -> Tuple[bytes, List[Tuple[int, int]], int]:
    data = entry.get("data", b"")
    segments = [(o, n) for o, n in entry["sparse"]["map"]]
    stored = b"".join(data[o : o + n] for o, n in segments)
    return stored, segments, entry["sparse"].get("real_size", len(data))


def _meta_entry(flag: str, name: bytes, body: bytes, *, magic: bytes, checksum: str) -> bytes:
    return header_block(name, typeflag=flag, size=len(body), magic=magic, checksum=checksum, mode=0o644) + _pad(body)


def _entry_blocks(entry: Dict[str, Any], dialect: str, style: str, checksum: str) -> bytes:
    path = entry["path"]
    data = entry.get("data", b"")
    flag = entry.get("type", "0")
    linkpath = entry.get("linkpath", "")
    sparse = entry.get("sparse")
    mtime = entry.get("mtime", FIXED_MTIME)
    out = b""
    pax: Dict[str, str] = {}
    pax_order: List[Tuple[str, str]] = []
    gnu_magic = b"ustar  \0"
    magic = {"v7": b"", "gnu": gnu_magic}.get(dialect, b"ustar\x0000")
    name_b, link_b = path.encode(), linkpath.encode()
    prefix = b""
    stored = data
    size = 0 if flag in "123456" else len(data)
    extra: Dict[int, bytes] = {}
    base256_numbers = bool(entry.get("base256"))
    typeflag = flag

    # ---- sparse layouts ----
    pre = b""  # data stored before the file content (pax 1.0 map)
    if sparse is not None:
        stored, segments, real = _stored_and_map(entry)
        size = len(stored)
        fmt = sparse["format"]
        if fmt == "gnu-old":
            typeflag = "S"
            magic = gnu_magic
            first, rest = segments[:4], segments[4:]
            area = b"".join(_octal(o, 12) + _octal(n, 12) for o, n in first)
            extra[386] = area
            extra[482] = b"\x01" if rest else b"\x00"
            extra[483] = _octal(real, 12)
            ext = b""
            for i in range(0, len(rest), 21):
                chunk = rest[i : i + 21]
                blk = bytearray(BLOCK)
                blk[: 24 * len(chunk)] = b"".join(_octal(o, 12) + _octal(n, 12) for o, n in chunk)
                blk[504] = 1 if i + 21 < len(rest) else 0
                ext += bytes(blk)
            pre_blocks = ext
        else:
            pre_blocks = b""
            real_name = path
            if fmt != "pax-0.0":  # 0.0 keeps the real name in the header (as GNU tar writes it)
                name_b = f"GNUSparseFile.0/{path.rsplit('/', 1)[-1]}".encode()
            if fmt == "pax-0.0":
                pax_order += [("GNU.sparse.size", str(real)), ("GNU.sparse.numblocks", str(len(segments)))]
                for o, n in segments:
                    pax_order += [("GNU.sparse.offset", str(o)), ("GNU.sparse.numbytes", str(n))]
            elif fmt == "pax-0.1":
                pax_order += [("GNU.sparse.size", str(real)), ("GNU.sparse.numblocks", str(len(segments)))]
                pax_order.append(("GNU.sparse.map", ",".join(f"{o},{n}" for o, n in segments)))
                pax_order.append(("GNU.sparse.name", real_name))
            elif fmt == "pax-1.0":
                pax_order += [("GNU.sparse.major", "1"), ("GNU.sparse.minor", "0"), ("GNU.sparse.name", real_name),
                              ("GNU.sparse.realsize", str(real))]
                text = f"{len(segments)}\n" + "".join(f"{o}\n{n}\n" for o, n in segments)
                pre = _pad(text.encode())
                size = len(pre) + len(stored)
            else:
                raise ValueError(f"unknown sparse format {fmt!r}")
            magic = b"ustar\x0000"
        data_out = stored
    else:
        pre_blocks = b""
        data_out = data if flag not in "123456" else b""

    # ---- names ----
    def too_long(b: bytes) -> bool:
        return len(b) > 100

    if too_long(name_b) or not name_b.isascii() and dialect == "pax" and style == "bsdtar":
        if dialect == "pax":
            pax_order.append(("path", path))
        elif dialect == "gnu":
            out += _meta_entry("L", b"././@LongLink", name_b + b"\0", magic=gnu_magic, checksum=checksum)
            name_b = name_b[:100]
        elif dialect == "ustar":
            cut = path.rfind("/", 0, 156)
            while cut > 0 and len(path[cut + 1 :].encode()) > 100:
                cut = path.rfind("/", 0, cut)
            if cut <= 0 or len(path[cut + 1 :].encode()) > 100 or len(path[:cut].encode()) > 155:
                raise ValueError(f"{path!r} cannot be split into ustar prefix and name")
            prefix, name_b = path[:cut].encode(), path[cut + 1 :].encode()
        else:
            raise ValueError("path too long for v7")
        if dialect == "pax":
            name_b = name_b[:100]
    if too_long(link_b):
        if dialect == "pax":
            pax_order.append(("linkpath", linkpath))
            link_b = link_b[:100]
        elif dialect == "gnu":
            out += _meta_entry("K", b"././@LongLink", link_b + b"\0", magic=gnu_magic, checksum=checksum)
            link_b = link_b[:100]
        else:
            raise ValueError("link target too long")

    # ---- pax extras ----
    if dialect == "pax":
        if style == "bsdtar":
            pax_order.append(("mtime", _fmt_time(float(mtime))) if float(mtime) != int(mtime) else ("mtime", str(int(mtime))))
            pax_order.append(("LIBARCHIVE.creationtime", str(FIXED_MTIME - 10)))
        elif float(mtime) != int(mtime):
            pax_order.append(("mtime", _fmt_time(float(mtime))))
        if size > 0o77777777777 and "size" not in pax:
            pax_order.append(("size", str(size)))
        for k, v in sorted(entry.get("pax", {}).items()):
            pax_order.append((k, str(v)))
        if pax_order:
            body = b"".join(pax_record(k, v) for k, v in pax_order)
            xname = b"././@PaxHeader" if style == "bsdtar" else f"PaxHeaders.0/{path.rsplit('/', 1)[-1]}".encode()[:100]
            out += _meta_entry("x", xname, body, magic=b"ustar\x0000", checksum=checksum)
    elif entry.get("pax"):
        raise ValueError("pax records need dialect='pax'")

    header_size = size
    if dialect == "pax" and size > 0o77777777777:
        header_size = 0
    head = header_block(
        name_b,
        typeflag=typeflag,
        size=header_size,
        mode=entry.get("mode", 0o755 if flag == "5" else 0o644),
        uid=entry.get("uid", 0),
        gid=entry.get("gid", 0),
        mtime=int(mtime),
        linkname=link_b,
        magic=magic,
        uname=entry.get("uname", ""),
        gname=entry.get("gname", ""),
        prefix=prefix,
        checksum=checksum,
        base256_numbers=base256_numbers,
        extra=extra,
    )
    body = pre_blocks + (pre + data_out if sparse is not None and sparse["format"] == "pax-1.0" else data_out)
    return out + head + (_pad(body) if flag not in "123456" else b"")


def tar_bytes(
    entries: Sequence[Dict[str, Any]],
    dialect: str = "ustar",
    style: str = "gnu",
    checksum: str = "unsigned",
    pad_record: bool = True,
    end_marker: bool = True,
    globals_: Optional[Dict[str, str]] = None,
) -> bytes:
    """Build a tar archive (see the module docstring)."""
    if dialect not in ("v7", "ustar", "gnu", "pax") or style not in ("gnu", "bsdtar", "posix") or checksum not in ("unsigned", "signed"):
        raise ValueError("unknown dialect, style or checksum")
    out = b""
    if dialect == "pax" and style == "posix":
        recs = globals_ if globals_ is not None else {"comment": "pparse fixture"}
        out += _meta_entry("g", b"pax_global_header", b"".join(pax_record(k, v) for k, v in recs.items()),
                           magic=b"ustar\x0000", checksum=checksum)
    for entry in entries:
        out += _entry_blocks(entry, dialect, style, checksum)
    if end_marker:
        out += bytes(2 * BLOCK)
        if pad_record:
            out += bytes(-len(out) % RECORD)
    return out
