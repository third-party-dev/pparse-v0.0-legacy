"""A small 7z archive writer for tests (PLAN-7z §10).

Python's standard library cannot write 7z, so test archives are built here,
from 7-Zip's format description (``7zFormat.txt``). Everything is generated
at test time and deterministically: contents come from the caller, times
are fixed, and a fixed spec always gives the same bytes (for a given
zlib/liblzma/libbz2; the ``copy`` coder needs none of them).

Packed data comes from ``lzma`` (``FORMAT_RAW``), ``zlib`` (raw deflate) and
``bz2``. Coders without a stdlib encoder (PPMd, Deflate64, BCJ2, AES) are
written as folders with the right coder ID and properties over arbitrary
deterministic packed bytes: a parser only lists and reports them.

Entry point: ``sevenzip_bytes``. ``None`` as a file's content means a
directory, ``b""`` an empty file.
"""

from __future__ import annotations

import bz2
import lzma
import random
import struct
import zlib
from dataclasses import dataclass, field
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

SIGNATURE = b"7z\xbc\xaf\x27\x1c"
VERSION = (0, 4)
FIXED_FILETIME = 133_000_000_000_000_000  # 2022-06-18, in 100 ns units since 1601

# Property IDs (7zFormat.txt)
K_END = 0x00
K_HEADER = 0x01
K_MAIN_STREAMS_INFO = 0x04
K_FILES_INFO = 0x05
K_PACK_INFO = 0x06
K_UNPACK_INFO = 0x07
K_SUBSTREAMS_INFO = 0x08
K_SIZE = 0x09
K_CRC = 0x0A
K_FOLDER = 0x0B
K_CODERS_UNPACK_SIZE = 0x0C
K_NUM_UNPACK_STREAM = 0x0D
K_EMPTY_STREAM = 0x0E
K_EMPTY_FILE = 0x0F
K_ANTI = 0x10
K_NAMES = 0x11
K_MTIME = 0x14
K_ATTRIBUTES = 0x15
K_ENCODED_HEADER = 0x17
K_START_POS = 0x18
K_DUMMY = 0x19

FILE_ATTRIBUTE_DIRECTORY = 0x10
FILE_ATTRIBUTE_ARCHIVE = 0x20
FILE_ATTRIBUTE_UNIX_EXTENSION = 0x8000

# Coder IDs
ID_COPY = b"\x00"
ID_DELTA = b"\x03"
ID_BCJ_X86 = b"\x03\x03\x01\x03"
ID_LZMA = b"\x03\x01\x01"
ID_LZMA2 = b"\x21"
ID_DEFLATE = b"\x04\x01\x08"
ID_BZIP2 = b"\x04\x02\x02"
ID_BCJ2 = b"\x03\x03\x01\x1b"
ID_PPMD = b"\x03\x04\x01"
ID_DEFLATE64 = b"\x04\x01\x09"
ID_AES = b"\x06\xf1\x07\x01"

CODERS = ("copy", "lzma", "lzma2", "bcj+lzma2", "delta+lzma2", "bcj+lzma", "delta+lzma", "deflate", "bzip2")
UNSUPPORTED = ("ppmd", "deflate64", "bcj2", "aes")

LZMA_DICT = 1 << 16
LZMA2_DICT = 1 << 20
DELTA_DIST = 4


# ----- primitives -----


def number(value: int) -> bytes:
    """7z ``NUMBER``: the first byte's leading 1-bits count the extra (little-endian) bytes."""
    if value < 0:
        raise ValueError("NUMBER must be >= 0")
    for extra in range(8):
        if extra < 7 and value < 1 << (7 * (extra + 1)):
            high = value >> (8 * extra)
            first = ((0xFF << (8 - extra)) & 0xFF) | high
            return bytes([first]) + (value & ((1 << (8 * extra)) - 1)).to_bytes(extra, "little")
        if extra == 7 and value < 1 << 56:
            return b"\xfe" + value.to_bytes(7, "little")
    return b"\xff" + value.to_bytes(8, "little")


def bit_field(flags: Sequence[bool]) -> bytes:
    """Booleans packed most-significant bit first."""
    out = bytearray((len(flags) + 7) // 8)
    for i, flag in enumerate(flags):
        if flag:
            out[i // 8] |= 0x80 >> (i % 8)
    return bytes(out)


def digests(crcs: Sequence[Optional[int]]) -> bytes:
    """``Digests``: AllAreDefined, [defined bit field], the defined CRCs."""
    defined = [c is not None for c in crcs]
    head = b"\x01" if all(defined) else b"\x00" + bit_field(defined)
    return head + b"".join(struct.pack("<I", c) for c in crcs if c is not None)


def _defined_vector(defined: Sequence[bool]) -> bytes:
    """``AllAreDefined`` byte, then a bit field when not all are."""
    return b"\x01" if all(defined) else b"\x00" + bit_field(defined)


def lzma2_dict_prop(dict_size: int) -> int:
    """The LZMA2 property byte for the smallest dictionary >= ``dict_size``."""
    for p in range(40):
        if (2 | (p & 1)) << (p // 2 + 11) >= dict_size:
            return p
    return 40


def _random_bytes(n: int, seed: int) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(n))


# ----- folders -----


@dataclass
class Coder:
    """One coder of a folder."""

    method: bytes
    props: bytes = b""
    num_in: int = 1
    num_out: int = 1


    def encode(self) -> bytes:
        complex_ = (self.num_in, self.num_out) != (1, 1)
        flags = len(self.method) | (0x10 if complex_ else 0) | (0x20 if self.props else 0)
        out = bytes([flags]) + self.method
        if complex_:
            out += number(self.num_in) + number(self.num_out)
        if self.props:
            out += number(len(self.props)) + self.props
        return out


@dataclass
class Folder:
    """A folder: coders, bind pairs ``(in_index, out_index)``, packed stream in-indices, out sizes."""

    coders: List[Coder]
    bind_pairs: List[Tuple[int, int]] = field(default_factory=list)
    packed: List[int] = field(default_factory=lambda: [0])
    unpack_sizes: List[int] = field(default_factory=list)  # one per coder out-stream, in order
    crc: Optional[int] = None


    def encode(self) -> bytes:
        out = number(len(self.coders)) + b"".join(c.encode() for c in self.coders)
        for in_index, out_index in self.bind_pairs:
            out += number(in_index) + number(out_index)
        if len(self.packed) > 1:
            out += b"".join(number(i) for i in self.packed)
        return out


def encode_folder(kind: str, data: bytes, seed: int = 0, filter_first: bool = False) -> Tuple[List[bytes], Folder]:
    """Compress ``data`` with coder chain ``kind``; return its packed streams and folder.

    For a filter chain (``bcj+lzma2``, ``delta+lzma2``) 7-Zip lists LZMA2 as
    coder 0 and the filter as coder 1, bound ``(in 1 <- out 0)``; the folder's
    output is the filter's (unbound) output. ``filter_first`` writes the other
    valid order (filter as coder 0), so a reader must follow the bind pairs.
    """
    n = len(data)
    if kind == "copy":
        return [data], Folder([Coder(ID_COPY)], unpack_sizes=[n])
    if kind == "lzma":
        props = bytes([(2 * 5 + 0) * 9 + 3]) + struct.pack("<I", LZMA_DICT)  # lc=3 lp=0 pb=2
        filters = [{"id": lzma.FILTER_LZMA1, "dict_size": LZMA_DICT, "lc": 3, "lp": 0, "pb": 2}]
        return [lzma.compress(data, lzma.FORMAT_RAW, filters=filters)], Folder([Coder(ID_LZMA, props)], unpack_sizes=[n])
    lzma2 = Coder(ID_LZMA2, bytes([lzma2_dict_prop(LZMA2_DICT)]))
    lzma2_filter = {"id": lzma.FILTER_LZMA2, "dict_size": LZMA2_DICT}
    if kind == "lzma2":
        return [lzma.compress(data, lzma.FORMAT_RAW, filters=[lzma2_filter])], Folder([lzma2], unpack_sizes=[n])
    if kind in ("bcj+lzma2", "delta+lzma2", "bcj+lzma", "delta+lzma"):
        if kind.startswith("bcj"):
            pre, pre_filter = Coder(ID_BCJ_X86), {"id": lzma.FILTER_X86}
        else:
            pre, pre_filter = Coder(ID_DELTA, bytes([DELTA_DIST - 1])), {"id": lzma.FILTER_DELTA, "dist": DELTA_DIST}
        if kind.endswith("lzma"):  # LZMA1 (stdlib's raw encoder writes an end marker; 7-Zip does not)
            props = bytes([(2 * 5 + 0) * 9 + 3]) + struct.pack("<I", LZMA_DICT)
            lzma2 = Coder(ID_LZMA, props)
            lzma2_filter = {"id": lzma.FILTER_LZMA1, "dict_size": LZMA_DICT, "lc": 3, "lp": 0, "pb": 2}
        packed = lzma.compress(data, lzma.FORMAT_RAW, filters=[pre_filter, lzma2_filter])
        if filter_first:
            # coder 0 (the filter) reads coder 1's (LZMA2's) output; coder 1's input is the packed stream
            return [packed], Folder([pre, lzma2], bind_pairs=[(0, 1)], packed=[1], unpack_sizes=[n, n])
        # 7-Zip's order: coder 1 (the filter) reads coder 0's (LZMA2's) output
        return [packed], Folder([lzma2, pre], bind_pairs=[(1, 0)], packed=[0], unpack_sizes=[n, n])
    if kind == "deflate":
        c = zlib.compressobj(9, zlib.DEFLATED, -15)
        return [c.compress(data) + c.flush()], Folder([Coder(ID_DEFLATE)], unpack_sizes=[n])
    if kind == "bzip2":
        return [bz2.compress(data, 9)], Folder([Coder(ID_BZIP2)], unpack_sizes=[n])
    # No stdlib encoder: the right coder over arbitrary deterministic bytes.
    fake = max(16, n // 2)
    if kind == "ppmd":
        return [_random_bytes(fake, seed)], Folder([Coder(ID_PPMD, bytes([6]) + struct.pack("<I", 16 << 20))], unpack_sizes=[n])
    if kind == "deflate64":
        return [_random_bytes(fake, seed)], Folder([Coder(ID_DEFLATE64)], unpack_sizes=[n])
    if kind == "aes":
        # 7zAES props: byte 0 = NumCyclesPower (19) | 0x40 (an IV follows); byte 1 low nibble = IV size - 1
        props = bytes([0x40 | 19, 0x0F]) + _random_bytes(16, seed + 1)
        return [_random_bytes((fake + 15) // 16 * 16, seed)], Folder([Coder(ID_AES, props)], unpack_sizes=[n])
    if kind == "bcj2":
        streams = [_random_bytes(max(4, fake // 4), seed + i) for i in range(4)]
        return streams, Folder([Coder(ID_BCJ2, num_in=4, num_out=1)], packed=[0, 1, 2, 3], unpack_sizes=[n])
    raise ValueError(f"unknown 7z coder chain {kind!r}; expected one of {CODERS + UNSUPPORTED}")


# ----- streams info -----


def pack_info(pack_pos: int, sizes: Sequence[int], crcs: Optional[Sequence[int]] = None) -> bytes:
    out = bytes([K_PACK_INFO]) + number(pack_pos) + number(len(sizes))
    out += bytes([K_SIZE]) + b"".join(number(s) for s in sizes)
    if crcs is not None:
        out += bytes([K_CRC]) + digests(crcs)
    return out + bytes([K_END])


def unpack_info(folders: Sequence[Folder]) -> bytes:
    out = bytes([K_UNPACK_INFO, K_FOLDER]) + number(len(folders)) + b"\x00"  # External = 0
    out += b"".join(f.encode() for f in folders)
    out += bytes([K_CODERS_UNPACK_SIZE]) + b"".join(number(s) for f in folders for s in f.unpack_sizes)
    crcs = [f.crc for f in folders]
    if any(c is not None for c in crcs):
        out += bytes([K_CRC]) + digests(crcs)
    return out + bytes([K_END])


def substreams_info(per_folder: Sequence[Sequence[bytes]]) -> bytes:
    out = bytes([K_SUBSTREAMS_INFO])
    if any(len(s) != 1 for s in per_folder):
        out += bytes([K_NUM_UNPACK_STREAM]) + b"".join(number(len(s)) for s in per_folder)
    sizes = [len(x) for s in per_folder for x in s[:-1]]  # the last of each folder is implied
    if sizes:
        out += bytes([K_SIZE]) + b"".join(number(n) for n in sizes)
    out += bytes([K_CRC]) + digests([zlib.crc32(x) for s in per_folder for x in s])
    return out + bytes([K_END])


# ----- files info -----


def _property(prop_id: int, body: bytes) -> bytes:
    return bytes([prop_id]) + number(len(body)) + body


@dataclass
class _Entry:
    name: str
    data: Optional[bytes]  # None: directory

    @property
    def has_stream(self) -> bool:
        return bool(self.data)


def files_info(
    entries: Sequence[_Entry],
    *,
    mtime: int,
    attributes: bool,
    unix_modes: Mapping[str, int],
    anti: Iterable[str],
    start_pos: Mapping[str, int],
    dummy_before_names: int,
) -> bytes:
    anti = set(anti)
    out = bytes([K_FILES_INFO]) + number(len(entries))
    empty_stream = [not e.has_stream for e in entries]
    if any(empty_stream):
        out += _property(K_EMPTY_STREAM, bit_field(empty_stream))
        empties = [e for e in entries if not e.has_stream]
        empty_file = [e.data is not None for e in empties]
        if any(empty_file):
            out += _property(K_EMPTY_FILE, bit_field(empty_file))
        if anti:
            out += _property(K_ANTI, bit_field([e.name in anti for e in empties]))
    if dummy_before_names:
        out += _property(K_DUMMY, bytes(dummy_before_names))
    names = b"".join(e.name.encode("utf-16-le") + b"\0\0" for e in entries)
    out += _property(K_NAMES, b"\x00" + names)  # External = 0
    times = b"".join(struct.pack("<Q", mtime + i * 10_000_000) for i in range(len(entries)))
    out += _property(K_MTIME, b"\x01\x00" + times)  # all defined, External = 0
    if attributes:
        values = []
        for e in entries:
            attr = FILE_ATTRIBUTE_DIRECTORY if e.data is None else FILE_ATTRIBUTE_ARCHIVE
            if e.name in unix_modes:
                attr |= FILE_ATTRIBUTE_UNIX_EXTENSION | (unix_modes[e.name] << 16)
            values.append(attr)
        out += _property(K_ATTRIBUTES, b"\x01\x00" + b"".join(struct.pack("<I", a) for a in values))
    if start_pos:
        defined = [e.name in start_pos for e in entries]
        body = _defined_vector(defined) + b"\x00" + b"".join(struct.pack("<Q", start_pos[e.name]) for e in entries if e.name in start_pos)
        out += _property(K_START_POS, body)
    return out + bytes([K_END])


# ----- archive -----


def sevenzip_bytes(
    files: Mapping[str, Optional[bytes]],
    coders: str = "lzma2",
    solid: bool = True,
    encode_header: bool = False,
    *,
    header_coders: str = "lzma",
    pack_crcs: bool = False,
    mtime: int = FIXED_FILETIME,
    attributes: bool = True,
    unix_modes: Optional[Mapping[str, int]] = None,
    anti: Iterable[str] = (),
    start_pos: Optional[Mapping[str, int]] = None,
    dummy_before_names: int = 0,
    filter_first: bool = False,
    seed: int = 7,
) -> bytes:
    """Build a 7z archive.

    Args:
        files: ``{name: content}`` in archive order; ``None`` is a directory,
            ``b""`` an empty file. Names use ``/``.
        coders: Coder chain for the file data: one of ``CODERS`` or
            ``UNSUPPORTED`` (written over arbitrary bytes).
        solid: One folder for all non-empty files (else one folder per file).
        encode_header: Store the header as an ``EncodedHeader``, packed with
            ``header_coders`` (``"aes"`` gives an encrypted header).
        pack_crcs: Write CRCs of the packed streams in ``PackInfo``.
        mtime: FILETIME of the first entry (later entries add one second each).
        attributes: Write ``kAttributes``.
        unix_modes: ``{name: st_mode}`` stored in the attribute high bits
            (with ``FILE_ATTRIBUTE_UNIX_EXTENSION``), as p7zip/7-Zip do.
        anti: Names of anti-items (must be empty: ``None`` or ``b""``).
        start_pos: ``{name: value}`` for ``kStartPos``.
        dummy_before_names: Zero bytes of ``kDummy`` padding written before ``kNames``.
        filter_first: Write filter chains with the filter as coder 0 (see
            ``encode_folder``); the default is 7-Zip's order.
        seed: Seed for the arbitrary bytes of unsupported coders.

    Returns:
        The archive bytes.
    """
    entries = [_Entry(name, data) for name, data in files.items()]
    for name in anti:
        if files.get(name, b"x"):
            raise ValueError(f"anti-item {name!r} must be empty")
    streams = [e.data for e in entries if e.has_stream]
    groups: List[List[bytes]] = ([streams] if streams else []) if solid else [[s] for s in streams]

    packed: List[bytes] = []
    folders: List[Folder] = []
    for i, group in enumerate(groups):
        streams_out, folder = encode_folder(coders, b"".join(group), seed + i, filter_first)
        packed += streams_out
        folders.append(folder)

    header = bytes([K_HEADER])
    if folders:
        header += bytes([K_MAIN_STREAMS_INFO])
        header += pack_info(0, [len(p) for p in packed], [zlib.crc32(p) for p in packed] if pack_crcs else None)
        header += unpack_info(folders) + substreams_info(groups) + bytes([K_END])
    header += files_info(
        entries,
        mtime=mtime,
        attributes=attributes,
        unix_modes=unix_modes or {},
        anti=anti,
        start_pos=start_pos or {},
        dummy_before_names=dummy_before_names,
    )
    header += bytes([K_END])

    body = b"".join(packed)
    if encode_header:
        h_streams, h_folder = encode_folder(header_coders, header, seed + 1000)
        h_folder.crc = zlib.crc32(header)
        next_header = bytes([K_ENCODED_HEADER]) + pack_info(len(body), [len(s) for s in h_streams])
        next_header += unpack_info([h_folder]) + bytes([K_END])
        body += b"".join(h_streams)
    else:
        next_header = header

    start = struct.pack("<QQI", len(body), len(next_header), zlib.crc32(next_header))
    signature = SIGNATURE + bytes(VERSION) + struct.pack("<I", zlib.crc32(start)) + start
    return signature + body + next_header
