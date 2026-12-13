"""HDF5 constants and decoders of structures held in a ``bytes`` (docs/formats/FORMAT-hdf5.md).

Nothing here reads a file. A decoder gets the bytes of one structure and raises
``Short`` when it needs more of them, ``ValueError`` when they are not valid or
not supported. Sizes and counts come from the file, so every decoder checks them
against the bytes it has before it builds anything.
"""

from __future__ import annotations

import struct
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple

SIGNATURE = b"\x89HDF\r\n\x1a\n"
EXTENSIONS = (".h5", ".hdf5", ".hd5", ".he5")

MAX_RANK = 32
MAX_FILTERS = 32
MAX_TYPE_DEPTH = 32
# Largest page-bits value of a fixed array taken as real (the HDF5 library writes 10).
MAX_PAGE_BITS = 32
# Deepest version 2 B-tree walked, and its largest node (the HDF5 library writes nodes of 512 and 2048 bytes).
MAX_TREE_DEPTH = 16
MAX_TREE_NODE = 1 << 24
# Rows of a fractal heap indirect block: a row doubles the block size, so more cannot be addressed with 64 bits.
MAX_HEAP_ROWS = 66
# Past this, a user block would be larger than any probe head; the HDF5 library has no limit.
MAX_SIGNATURE_OFFSET = 1 << 30
DEFAULT_CHUNK_K = 32

MSG_NIL = 0x00
MSG_DATASPACE = 0x01
MSG_LINK_INFO = 0x02
MSG_DATATYPE = 0x03
MSG_FILL_OLD = 0x04
MSG_FILL = 0x05
MSG_LINK = 0x06
MSG_EXTERNAL_FILES = 0x07
MSG_LAYOUT = 0x08
MSG_FILTERS = 0x0B
MSG_ATTRIBUTE = 0x0C
MSG_CONTINUATION = 0x10
MSG_SYMBOL_TABLE = 0x11
MSG_ATTRIBUTE_INFO = 0x15

MESSAGE_NAMES = {
    0x00: "nil",
    0x01: "dataspace",
    0x02: "link_info",
    0x03: "datatype",
    0x04: "fill_value_old",
    0x05: "fill_value",
    0x06: "link",
    0x07: "external_files",
    0x08: "layout",
    0x09: "bogus",
    0x0A: "group_info",
    0x0B: "filter_pipeline",
    0x0C: "attribute",
    0x0D: "comment",
    0x0E: "modification_time_old",
    0x0F: "shared_message_table",
    0x10: "continuation",
    0x11: "symbol_table",
    0x12: "modification_time",
    0x13: "btree_k_values",
    0x14: "driver_info",
    0x15: "attribute_info",
    0x16: "reference_count",
    0x17: "file_space_info",
}

FILTER_DEFLATE = 1
FILTER_SHUFFLE = 2
FILTER_FLETCHER32 = 3
FILTER_NAMES = {1: "deflate", 2: "shuffle", 3: "fletcher32", 4: "szip", 5: "nbit", 6: "scaleoffset"}

TYPE_CLASSES = (
    "fixed",
    "float",
    "time",
    "string",
    "bitfield",
    "opaque",
    "compound",
    "reference",
    "enum",
    "vlen",
    "array",
    "complex",
)
_PADDING = ("nullterm", "nullpad", "spacepad")
_CHARSET = ("ascii", "utf-8")
_INT_CODES = {1: "b", 2: "h", 4: "i", 8: "q"}
_FLOAT_CODES = {2: "e", 4: "f", 8: "d"}
# (exponent bits, mantissa bits) of the IEEE formats, by size.
_IEEE = {2: (5, 10), 4: (8, 23), 8: (11, 52)}


class Short(Exception):
    """A decoder needs ``needed`` bytes and was given fewer."""


    def __init__(self, needed: int) -> None:
        super().__init__(f"need {needed} bytes")
        self.needed = needed


def need(buf: bytes, n: int) -> None:
    if len(buf) < n:
        raise Short(n)


def uint(buf: bytes, pos: int, n: int) -> int:
    if pos < 0 or pos + n > len(buf):
        raise ValueError("field runs past the end of its structure")
    return int.from_bytes(buf[pos : pos + n], "little")


def address(buf: bytes, pos: int, n: int) -> Optional[int]:
    """An address field: ``None`` when it is the undefined address (all ones)."""
    value = uint(buf, pos, n)
    return None if value == (1 << (8 * n)) - 1 else value


def text(data: bytes) -> str:
    """Names and strings: UTF-8, or Latin-1 when the bytes are not valid UTF-8 (nothing is lost)."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def cstring(buf: bytes, pos: int, limit: Optional[int] = None) -> bytes:
    """The bytes from ``pos`` to the next NUL, which must come before ``limit``."""
    limit = len(buf) if limit is None else min(limit, len(buf))
    end = buf.find(b"\x00", pos, limit)
    if end < 0:
        raise ValueError("string is not terminated")
    return buf[pos:end]


def pad8(n: int) -> int:
    return (n + 7) & ~7


# ----- checksums -----


def _rot(x: int, k: int) -> int:
    return ((x << k) | (x >> (32 - k))) & 0xFFFFFFFF


def lookup3(key: bytes, seed: int = 0) -> int:
    """Jenkins lookup3 ``hashlittle``: the checksum of the version 2 structures and the link-name hash."""
    m = 0xFFFFFFFF
    n = len(key)
    a = b = c = (0xDEADBEEF + n + seed) & m
    pos = 0
    while n > 12:
        a = (a + int.from_bytes(key[pos : pos + 4], "little")) & m
        b = (b + int.from_bytes(key[pos + 4 : pos + 8], "little")) & m
        c = (c + int.from_bytes(key[pos + 8 : pos + 12], "little")) & m
        a = (a - c) & m
        a ^= _rot(c, 4)
        c = (c + b) & m
        b = (b - a) & m
        b ^= _rot(a, 6)
        a = (a + c) & m
        c = (c - b) & m
        c ^= _rot(b, 8)
        b = (b + a) & m
        a = (a - c) & m
        a ^= _rot(c, 16)
        c = (c + b) & m
        b = (b - a) & m
        b ^= _rot(a, 19)
        a = (a + c) & m
        c = (c - b) & m
        c ^= _rot(b, 4)
        b = (b + a) & m
        pos += 12
        n -= 12
    if n == 0:
        return c
    tail = key[pos : pos + n] + bytes(12 - n)
    a = (a + int.from_bytes(tail[0:4], "little")) & m
    b = (b + int.from_bytes(tail[4:8], "little")) & m
    c = (c + int.from_bytes(tail[8:12], "little")) & m
    c ^= b
    c = (c - _rot(b, 14)) & m
    a ^= c
    a = (a - _rot(c, 11)) & m
    b ^= a
    b = (b - _rot(a, 25)) & m
    c ^= b
    c = (c - _rot(b, 16)) & m
    a ^= c
    a = (a - _rot(c, 4)) & m
    b ^= a
    b = (b - _rot(a, 14)) & m
    c ^= b
    c = (c - _rot(b, 24)) & m
    return c


def fletcher32(data: bytes) -> int:
    """The checksum the fletcher32 filter appends to a chunk (stored little-endian)."""
    even = len(data) & ~1
    words = struct.unpack(f">{even // 2}H", data[:even])
    sum1 = sum2 = 0
    for start in range(0, len(words), 360):
        for word in words[start : start + 360]:
            sum1 += word
            sum2 += sum1
        sum1 = (sum1 & 0xFFFF) + (sum1 >> 16)
        sum2 = (sum2 & 0xFFFF) + (sum2 >> 16)
    if len(data) & 1:
        sum1 += data[-1] << 8
        sum2 += sum1
        sum1 = (sum1 & 0xFFFF) + (sum1 >> 16)
        sum2 = (sum2 & 0xFFFF) + (sum2 >> 16)
    sum1 = (sum1 & 0xFFFF) + (sum1 >> 16)
    sum2 = (sum2 & 0xFFFF) + (sum2 >> 16)
    return (sum2 << 16) | sum1


def unshuffle(data: bytes, size: int) -> bytes:
    """Undo the shuffle filter for elements of ``size`` bytes."""
    count = len(data) // size if size > 1 else 0
    if not count:
        return data
    out = bytearray(len(data))
    for k in range(size):
        out[k : count * size : size] = data[k * count : (k + 1) * count]
    out[count * size :] = data[count * size :]
    return bytes(out)


# ----- superblock -----


def signature_offsets(limit: int) -> Iterator[int]:
    """Where a signature may be: 0, then 512, 1024, 2048, ... below ``limit``."""
    yield 0
    offset = 512
    while offset < min(limit, MAX_SIGNATURE_OFFSET + 1):
        yield offset
        offset *= 2


def superblock(buf: bytes) -> Dict[str, Any]:
    """Decode the superblock that starts (with its signature) at ``buf[0]``.

    Returns the fields, with ``length`` (bytes of the superblock) and, for
    versions 2 and 3, ``checksum_ok``.
    """
    need(buf, 16)
    if buf[:8] != SIGNATURE:
        raise ValueError("no HDF5 signature")
    version = buf[8]
    if version > 3:
        raise ValueError(f"HDF5 superblock version {version} is not known")
    if version < 2:
        if buf[9:13] != bytes(4):
            raise ValueError("HDF5 superblock version bytes are not zero")
        o, n = buf[13], buf[14]
    else:
        o, n = buf[9], buf[10]
    if o not in (2, 4, 8) or n not in (2, 4, 8):
        raise ValueError(f"HDF5 size of offsets {o} / lengths {n} is not supported")

    if version >= 2:
        length = 12 + 4 * o + 4
        need(buf, length)
        return {
            "version": version,
            "size_of_offsets": o,
            "size_of_lengths": n,
            "flags": buf[11],
            "base_address": address(buf, 12, o),
            "extension_address": address(buf, 12 + o, o),
            "eof_address": address(buf, 12 + 2 * o, o),
            "root_address": address(buf, 12 + 3 * o, o),
            "checksum_ok": lookup3(buf[: length - 4]) == uint(buf, length - 4, 4),
            "length": length,
        }

    pos = 24 + (4 if version == 1 else 0)
    length = pos + 4 * o + symbol_entry_size(o)
    need(buf, length)
    entry = symbol_entries(buf[pos + 4 * o : length], 1, o)[0]
    return {
        "version": version,
        "free_space_version": buf[9],
        "root_version": buf[10],
        "shared_header_version": buf[12],
        "size_of_offsets": o,
        "size_of_lengths": n,
        "group_leaf_k": uint(buf, 16, 2),
        "group_internal_k": uint(buf, 18, 2),
        "flags": uint(buf, 20, 4),
        "chunk_k": uint(buf, 24, 2) if version == 1 else DEFAULT_CHUNK_K,
        "base_address": address(buf, pos, o),
        "free_space_address": address(buf, pos + o, o),
        "eof_address": address(buf, pos + 2 * o, o),
        "driver_address": address(buf, pos + 3 * o, o),
        "root_address": entry.address,
        "root_cache_type": entry.cache_type,
        "length": length,
    }


class Geometry(NamedTuple):
    """What every structure of a file depends on.

    Attributes:
        origin: Absolute offset, in the extraction's data, that addresses count from.
        o: Size of offsets.
        n: Size of lengths.
        leaf_k: Group leaf node K (a symbol table node holds up to ``2 * leaf_k`` entries).
        internal_k: Group B-tree K.
        chunk_k: Chunk B-tree K.
        eof: End-of-file address as stored (it counts from the start of the file), or ``None``.
    """

    origin: int
    o: int
    n: int
    leaf_k: int
    internal_k: int
    chunk_k: int
    eof: Optional[int]


# ----- old-style groups -----


class SymbolEntry(NamedTuple):
    name_offset: int
    address: Optional[int]
    cache_type: int
    scratch: bytes


def symbol_entry_size(o: int) -> int:
    return 2 * o + 24


def symbol_entries(buf: bytes, count: int, o: int) -> List[SymbolEntry]:
    size = symbol_entry_size(o)
    need(buf, count * size)
    return [
        SymbolEntry(
            uint(buf, pos, o), address(buf, pos + o, o), uint(buf, pos + 2 * o, 4), buf[pos + 2 * o + 8 : pos + size]
        )
        for pos in range(0, count * size, size)
    ]


def tree_node_size(k: int, key: int, o: int) -> int:
    """Bytes of a version 1 B-tree node: header, ``2k + 1`` keys and ``2k`` child addresses."""
    return 8 + 2 * o + (2 * k + 1) * key + 2 * k * o


class TreeHeader(NamedTuple):
    type: int
    level: int
    used: int


def tree_header(buf: bytes) -> TreeHeader:
    need(buf, 8)
    if buf[:4] != b"TREE":
        raise ValueError("no TREE signature at a B-tree node address")
    return TreeHeader(buf[4], buf[5], uint(buf, 6, 2))


# ----- header messages -----


def dataspace(body: bytes, n: int) -> Dict[str, Any]:
    """Dataspace message: ``shape`` is ``[]`` for a scalar and ``None`` for a null dataspace."""
    version, rank, flags = uint(body, 0, 1), uint(body, 1, 1), uint(body, 2, 1)
    if version not in (1, 2):
        raise ValueError(f"dataspace version {version} is not supported")
    if rank > MAX_RANK:
        raise ValueError(f"dataspace rank {rank} is more than {MAX_RANK}")
    kind = "simple" if rank else "scalar"
    pos = 8
    if version == 2:
        pos = 4
        space_type = uint(body, 3, 1)
        if space_type > 2:
            raise ValueError(f"dataspace type {space_type} is not known")
        kind = ("scalar", "simple", "null")[space_type]
    shape = [uint(body, pos + i * n, n) for i in range(rank)]
    maxshape: List[Optional[int]] = list(shape)
    if flags & 1:
        maxshape = [address(body, pos + (rank + i) * n, n) for i in range(rank)]
    if kind == "null":
        return {"version": version, "type": kind, "shape": None, "maxshape": None}
    return {"version": version, "type": kind, "shape": shape, "maxshape": maxshape}


def element_count(shape: Optional[List[int]]) -> int:
    if shape is None:
        return 0
    count = 1
    for dim in shape:
        count *= dim
    return count


def _order(flags: int) -> str:
    low, vax = flags & 1, (flags >> 6) & 1
    return "vax" if vax else (">" if low else "<")


def _padded_name(buf: bytes, pos: int, padded: bool) -> Tuple[str, int]:
    name = cstring(buf, pos)
    size = len(name) + 1
    return text(name), pos + (pad8(size) if padded else size)


def datatype(buf: bytes, pos: int = 0, depth: int = 0) -> Tuple[Dict[str, Any], int]:
    """Decode the datatype at ``buf[pos]``; returns it and the position after it.

    ``name`` is the pparse dtype name (``F32``, ``I64``, ...) when the type has one.
    """
    if depth > MAX_TYPE_DEPTH:
        raise ValueError(f"datatype nested deeper than {MAX_TYPE_DEPTH}")
    head = uint(buf, pos, 1)
    cls, version = head & 15, head >> 4
    flags, size = uint(buf, pos + 1, 3), uint(buf, pos + 4, 4)
    if cls >= len(TYPE_CLASSES):
        raise ValueError(f"datatype class {cls} is not known")
    if not 1 <= version <= 5:
        raise ValueError(f"datatype version {version} (class {TYPE_CLASSES[cls]}) is not supported")
    # Versions 4 and 5 add reference and complex types; the classes decoded here keep the version 3 form.
    out: Dict[str, Any] = {"class": TYPE_CLASSES[cls], "version": version, "size": size}
    pos += 8

    if cls == 0 or cls == 4:  # fixed-point, bitfield
        out["order"] = ">" if flags & 1 else "<"
        out["bit_offset"], out["precision"] = uint(buf, pos, 2), uint(buf, pos + 2, 2)
        if cls == 0:
            out["signed"] = bool(flags & 8)
            if size in _INT_CODES and out["bit_offset"] == 0 and out["precision"] == 8 * size:
                out["name"] = ("I" if out["signed"] else "U") + str(8 * size)
        return out, pos + 4
    if cls == 1:  # floating-point
        out["order"] = _order(flags)
        out["bit_offset"], out["precision"] = uint(buf, pos, 2), uint(buf, pos + 2, 2)
        out["exponent_bits"], out["mantissa_bits"] = uint(buf, pos + 5, 1), uint(buf, pos + 7, 1)
        uint(buf, pos + 8, 4)
        if _IEEE.get(size) == (out["exponent_bits"], out["mantissa_bits"]) and out["order"] != "vax":
            out["name"] = "F" + str(8 * size)
        return out, pos + 12
    if cls == 2:  # time
        out["order"] = ">" if flags & 1 else "<"
        out["precision"] = uint(buf, pos, 2)
        return out, pos + 2
    if cls == 3:  # string
        padding, charset = flags & 15, (flags >> 4) & 15
        out["padding"] = _PADDING[padding] if padding < 3 else padding
        out["charset"] = _CHARSET[charset] if charset < 2 else charset
        return out, pos
    if cls == 5:  # opaque
        length = flags & 0xFF
        uint(buf, pos, length)
        out["tag"] = text(buf[pos : pos + length].split(b"\x00")[0])
        return out, pos + length
    if cls == 7:  # reference
        kind = flags & 15
        out["reference"] = ("object", "region")[kind] if kind < 2 else kind
        return out, pos
    if cls == 6:  # compound
        members = []
        offset_size = 1 if size < 1 << 8 else 2 if size < 1 << 16 else 3 if size < 1 << 24 else 4
        for _ in range(flags & 0xFFFF):
            name, pos = _padded_name(buf, pos, version < 3)
            member: Dict[str, Any] = {"name": name}
            if version >= 3:
                member["offset"] = uint(buf, pos, offset_size)
                pos += offset_size
            else:
                member["offset"] = uint(buf, pos, 4)
                pos += 4
            if version == 1:
                rank = uint(buf, pos, 1)
                if rank > 4:
                    raise ValueError("compound member with more than 4 dimensions")
                if rank:
                    member["dims"] = [uint(buf, pos + 12 + 4 * i, 4) for i in range(rank)]
                uint(buf, pos, 28)
                pos += 28
            member["dtype"], pos = datatype(buf, pos, depth + 1)
            members.append(member)
        out["members"] = members
        return out, pos
    if cls == 8:  # enumeration
        out["base"], pos = datatype(buf, pos, depth + 1)
        names = []
        for _ in range(flags & 0xFFFF):
            name, pos = _padded_name(buf, pos, version < 3)
            names.append(name)
        width = out["base"]["size"]
        uint(buf, pos, width * len(names))
        signed = bool(out["base"].get("signed"))
        order = "big" if out["base"].get("order") == ">" else "little"
        numeric = out["base"]["class"] == "fixed"
        out["members"] = [
            [
                name,
                int.from_bytes(buf[pos + i * width : pos + (i + 1) * width], order, signed=signed)
                if numeric
                else buf[pos + i * width : pos + (i + 1) * width],
            ]
            for i, name in enumerate(names)
        ]
        return out, pos + width * len(names)
    if cls == 9:  # variable-length
        kind, padding, charset = flags & 15, (flags >> 4) & 15, (flags >> 8) & 15
        out["kind"] = ("sequence", "string")[kind] if kind < 2 else kind
        if kind == 1:
            out["padding"] = _PADDING[padding] if padding < 3 else padding
            out["charset"] = _CHARSET[charset] if charset < 2 else charset
        out["base"], pos = datatype(buf, pos, depth + 1)
        return out, pos
    if cls == 10:  # array
        if version < 2:
            raise ValueError("array datatype version 1 does not exist")
        rank = uint(buf, pos, 1)
        if rank > MAX_RANK:
            raise ValueError(f"array datatype rank {rank} is more than {MAX_RANK}")
        pos += 4 if version == 2 else 1
        out["dims"] = [uint(buf, pos + 4 * i, 4) for i in range(rank)]
        pos += (8 if version == 2 else 4) * rank
        out["base"], pos = datatype(buf, pos, depth + 1)
        return out, pos
    raise ValueError(f"datatype class {TYPE_CLASSES[cls]} is not supported")


CHUNK_INDEXES = {1: "single", 2: "implicit", 3: "fixed_array", 4: "extensible_array", 5: "btree_v2"}
# Signature of the header a chunk index address points at, for an index that is reported and not read.
INDEX_HEADERS = {"extensible_array": b"EAHD", "btree_v2": b"BTHD"}


def layout(body: bytes, o: int, n: int) -> Dict[str, Any]:
    """Data Layout message.

    ``supported`` is false for the forms this parser does not read (versions 1
    and 2, virtual storage, a chunk index type that is not known); the
    message's bytes are then all that is reported.

    A chunked layout has ``chunk`` (the chunk's dimensions), ``element_size``,
    ``index`` and ``address`` (of the index; of the chunk for ``single``; of the
    first chunk for ``implicit``). Version 4 and 5 add ``flags`` and, by index,
    ``filtered_size`` and ``filter_mask`` (a filtered single chunk) or
    ``page_bits`` (fixed array), ``earray`` (the five extensible array
    parameters, in the message's order) or ``node_size`` (version 2 B-tree).
    """
    version = uint(body, 0, 1)
    out: Dict[str, Any] = {"version": version, "supported": False}
    if version not in (3, 4, 5):
        return out
    cls = uint(body, 1, 1)
    out["class"] = ("compact", "contiguous", "chunked", "virtual")[cls] if cls < 4 else cls
    if cls == 0:
        size = uint(body, 2, 2)
        uint(body, 4, size)
        out.update(supported=True, size=size, data_offset=4)
    elif cls == 1:
        out.update(supported=True, address=address(body, 2, o), size=uint(body, 2 + o, n))
    elif cls == 2 and version == 3:
        rank = uint(body, 2, 1)
        if not 1 <= rank <= MAX_RANK + 1:
            raise ValueError(f"chunk rank {rank} is out of range")
        dims = [uint(body, 3 + o + 4 * i, 4) for i in range(rank)]
        out.update(
            supported=True, address=address(body, 3, o), chunk=dims[:-1], element_size=dims[-1], index="btree_v1"
        )
    elif cls == 2:
        flags, rank, width = uint(body, 2, 1), uint(body, 3, 1), uint(body, 4, 1)
        if not 1 <= rank <= MAX_RANK + 1:
            raise ValueError(f"chunk rank {rank} is out of range")
        if not 1 <= width <= 8:
            raise ValueError(f"chunk dimension width {width} is out of range")
        dims = [uint(body, 5 + width * i, width) for i in range(rank)]
        pos = 5 + width * rank
        index = uint(body, pos, 1)
        pos += 1
        out.update(flags=flags, chunk=dims[:-1], element_size=dims[-1], index=CHUNK_INDEXES.get(index, index))
        if index == 1:
            if flags & 2:
                out.update(filtered_size=uint(body, pos, n), filter_mask=uint(body, pos + n, 4))
                pos += n + 4
        elif index == 3:
            out["page_bits"] = uint(body, pos, 1)
            pos += 1
        elif index == 4:
            out["earray"] = [uint(body, pos + i, 1) for i in range(5)]
            pos += 5
        elif index == 5:
            out["node_size"] = uint(body, pos, 4)
            pos += 6
        elif index != 2:
            return out
        out.update(supported=True, address=address(body, pos, o))
    return out


class Link(NamedTuple):
    """A Link message: ``kind`` is ``hard`` (``target`` an address), ``soft`` (a path), ``external`` (``[file, path]``) or the type number (``target`` the raw value)."""

    name: str
    kind: Any
    target: Any


def link(body: bytes, o: int) -> Link:
    version, flags = uint(body, 0, 1), uint(body, 1, 1)
    if version != 1:
        raise ValueError(f"link message version {version} is not supported")
    pos = 2
    kind = 0
    if flags & 8:
        kind = uint(body, pos, 1)
        pos += 1
    if flags & 4:  # creation order
        pos += 8
    if flags & 16:  # character set of the name
        pos += 1
    width = 1 << (flags & 3)
    length = uint(body, pos, width)
    pos += width
    uint(body, pos, length)
    name = text(body[pos : pos + length])
    pos += length
    if kind == 0:
        target = address(body, pos, o)
        if target is None:
            raise ValueError(f"hard link {name!r} to the undefined address")
        return Link(name, "hard", target)
    size = uint(body, pos, 2)
    uint(body, pos + 2, size)
    value = body[pos + 2 : pos + 2 + size]
    if kind == 1:
        return Link(name, "soft", text(value.split(b"\x00")[0]))
    if kind == 64:
        # One byte of version and flags, then the file name and the object path, each NUL-terminated.
        file = cstring(value, 1)
        return Link(name, "external", [text(file), text(cstring(value, 1 + len(file) + 1))])
    return Link(name, kind, value)


def storage_info(body: bytes, o: int, index_width: int) -> Dict[str, Any]:
    """Link Info (``index_width`` 8) or Attribute Info (2) message: where dense storage is, if there is any."""
    version, flags = uint(body, 0, 1), uint(body, 1, 1)
    if version != 0:
        raise ValueError(f"storage info message version {version} is not supported")
    pos = 2 + (index_width if flags & 1 else 0)
    out = {"flags": flags, "heap": address(body, pos, o), "name_tree": address(body, pos + o, o), "order_tree": None}
    if flags & 2:
        out["order_tree"] = address(body, pos + 2 * o, o)
    return out


def checksum_ok(block: bytes) -> bool:
    """Whether the last four bytes of ``block`` are the lookup3 checksum of the rest."""
    return len(block) >= 4 and lookup3(block[:-4]) == int.from_bytes(block[-4:], "little")


def fractal_heap_header_size(head: bytes, o: int, n: int) -> int:
    """Bytes of the ``FRHP`` header whose first 9 bytes are ``head`` (it is longer when the heap is filtered)."""
    filters = uint(head, 7, 2)
    return 26 + 12 * n + 3 * o + ((n + 4 + filters) if filters else 0)


def btree2_header_size(o: int, n: int) -> int:
    return 22 + o + n


def enc_size(value: int) -> int:
    """Bytes the HDF5 library uses for a field that must hold ``value``."""
    return (max(value.bit_length(), 1) - 1) // 8 + 1


def _log2(value: int, what: str) -> int:
    if value < 1 or value & (value - 1):
        raise ValueError(f"{what} {value} is not a power of two")
    return value.bit_length() - 1


# ----- version 2 B-tree -----

# Record types: huge heap objects (1-4), link name and creation order (5, 6), attribute name and
# creation order (8, 9), chunks without and with filters (10, 11).
TREE_HUGE = (1, 2, 3, 4)
TREE_LINK_NAME, TREE_LINK_ORDER = 5, 6
TREE_ATTRIBUTE_NAME, TREE_ATTRIBUTE_ORDER = 8, 9
TREE_CHUNK, TREE_CHUNK_FILTERED = 10, 11


class Tree2(NamedTuple):
    """A version 2 B-tree header (``BTHD``)."""

    type: int
    node_size: int
    record_size: int
    depth: int
    root: Optional[int]
    root_records: int
    total: int
    checksum_ok: bool


def btree2_header(buf: bytes, o: int, n: int) -> Tree2:
    size = btree2_header_size(o, n)
    need(buf, size)
    if buf[:4] != b"BTHD":
        raise ValueError("no BTHD signature at a version 2 B-tree address")
    if buf[4] != 0:
        raise ValueError(f"version 2 B-tree version {buf[4]} is not supported")
    return Tree2(
        buf[5],
        uint(buf, 6, 4),
        uint(buf, 10, 2),
        uint(buf, 12, 2),
        address(buf, 16, o),
        uint(buf, 16 + o, 2),
        uint(buf, 18 + o, n),
        checksum_ok(buf[:size]),
    )


def btree2_levels(node_size: int, record_size: int, depth: int, o: int) -> List[List[int]]:
    """Per level, from the leaves (0) up: ``[most records in a node, bytes of a child's record count, bytes of a child's total count]``.

    The two widths are those of the pointers in a node of that level (0 for a leaf).
    """
    if not record_size:
        raise ValueError("version 2 B-tree record size is 0")
    if node_size > MAX_TREE_NODE:
        raise ValueError(f"version 2 B-tree node size {node_size} is more than {MAX_TREE_NODE}")
    if depth > MAX_TREE_DEPTH:
        raise ValueError(f"version 2 B-tree depth {depth} is more than {MAX_TREE_DEPTH}")
    most = (node_size - 10) // record_size
    if most < 1:
        raise ValueError(f"version 2 B-tree node of {node_size} bytes holds no record of {record_size}")
    # One width for every 'records in the child' field of the tree: that of a full leaf.
    count_width = enc_size(most)
    levels = [[most, 0, 0]]
    total, total_width = most, 0
    for _ in range(depth):
        pointer = o + count_width + total_width
        most = (node_size - 10 - pointer) // (record_size + pointer)
        if most < 1:
            raise ValueError(f"version 2 B-tree node of {node_size} bytes holds no record and two children")
        levels.append([most, count_width, total_width])
        total = (most + 1) * total + most
        total_width = enc_size(total)
    return levels


def btree2_node_size(records: int, level: int, record_size: int, o: int, count_width: int, total_width: int) -> int:
    """Bytes used by a node of ``records`` records (its checksum included)."""
    children = (records + 1) * (o + count_width + total_width) if level else 0
    return 6 + records * record_size + children + 4


def btree2_node(
    buf: bytes, kind: int, level: int, records: int, record_size: int, o: int, count_width: int, total_width: int
) -> Tuple[List[bytes], List[Tuple[Optional[int], int]], bool]:
    """A leaf (``BTLF``, level 0) or internal (``BTIN``) node: its records, ``(address, records)`` of each child, and whether its checksum matches."""
    size = btree2_node_size(records, level, record_size, o, count_width, total_width)
    need(buf, size)
    signature = b"BTIN" if level else b"BTLF"
    if buf[:4] != signature:
        raise ValueError(f"no {signature.decode()} signature at a version 2 B-tree node address")
    if buf[4] != 0 or buf[5] != kind:
        raise ValueError(f"version 2 B-tree node of version {buf[4]} and type {buf[5]} in a tree of type {kind}")
    found = [buf[6 + i * record_size : 6 + (i + 1) * record_size] for i in range(records)]
    children: List[Tuple[Optional[int], int]] = []
    if level:
        pos = 6 + records * record_size
        for _ in range(records + 1):
            children.append((address(buf, pos, o), uint(buf, pos + o, count_width)))
            pos += o + count_width + total_width
    return found, children, checksum_ok(buf[:size])


# ----- fractal heap -----


class Heap(NamedTuple):
    """A fractal heap header (``FRHP``) and what follows from it.

    Attributes:
        offset_size: Bytes of a heap offset (in an ID and in a block header).
        length_size: Bytes of the length in the ID of a managed object.
        direct_rows: Rows of an indirect block that hold direct blocks; later rows hold indirect blocks.
        block_header: Bytes before the data of a direct block.
    """

    id_length: int
    filter_length: int
    flags: int
    max_managed: int
    huge_tree: Optional[int]
    width: int
    start: int
    max_direct: int
    max_bits: int
    root: Optional[int]
    rows: int
    length: int
    checksum_ok: bool
    offset_size: int
    length_size: int
    direct_rows: int
    block_header: int


def fractal_heap_header(buf: bytes, o: int, n: int) -> Heap:
    need(buf, 9)
    if buf[:4] != b"FRHP":
        raise ValueError("no FRHP signature at a fractal heap address")
    if buf[4] != 0:
        raise ValueError(f"fractal heap version {buf[4]} is not supported")
    length = fractal_heap_header_size(buf, o, n)
    need(buf, length)
    pos = 14 + 10 * n + 2 * o
    width, start, most = uint(buf, pos, 2), uint(buf, pos + 2, n), uint(buf, pos + 2 + n, n)
    bits = uint(buf, pos + 2 + 2 * n, 2)
    flags = buf[9]
    _log2(width, "fractal heap table width")
    if bits > 64 or not bits:
        raise ValueError(f"fractal heap of {bits} address bits")
    if _log2(most, "fractal heap direct block size") < _log2(start, "fractal heap starting block size"):
        raise ValueError("fractal heap starting block is larger than its largest direct block")
    offset_size = (bits + 7) // 8
    max_managed = uint(buf, 10, 4)
    return Heap(
        id_length=uint(buf, 5, 2),
        filter_length=uint(buf, 7, 2),
        flags=flags,
        max_managed=max_managed,
        huge_tree=address(buf, 14 + n, o),
        width=width,
        start=start,
        max_direct=most,
        max_bits=bits,
        root=address(buf, pos + 6 + 2 * n, o),
        rows=uint(buf, pos + 6 + 2 * n + o, 2),
        length=length,
        checksum_ok=checksum_ok(buf[:length]),
        offset_size=offset_size,
        length_size=min((_log2(most, "") + 7) // 8, enc_size(max_managed)),
        direct_rows=_log2(most, "") - _log2(start, "") + 2,
        block_header=5 + o + offset_size + (4 if flags & 2 else 0),
    )


def heap_row(start: int, width: int, row: int) -> Tuple[int, int]:
    """``(heap offset of the row inside its indirect block, size of each of its blocks)``."""
    if row == 0:
        return 0, start
    return (start * width) << (row - 1), start << (row - 1)


def heap_child_rows(start: int, width: int, size: int) -> int:
    """Rows of the indirect block that stands for a block of ``size`` bytes."""
    return _log2(size, "block size") - _log2(start, "") - _log2(width, "") + 1


def heap_id(ident: bytes, heap: List[int], o: int, n: int) -> Tuple[Any, ...]:
    """Decode a fractal heap ID.

    ``heap`` is ``[id length, offset size, length size, filtered]``. Returns
    ``("managed", offset, length)``, ``("tiny", start, length)`` (the object is
    ``ident[start : start + length]``), ``("huge", address, length)`` or
    ``("key", number)`` (the ID of a record in the heap's huge-object B-tree).
    """
    id_length, offset_size, length_size, filtered = heap
    if len(ident) < id_length or id_length < 1:
        raise ValueError("fractal heap ID is shorter than the heap's ID length")
    if ident[0] >> 6:
        raise ValueError(f"fractal heap ID version {ident[0] >> 6} is not known")
    kind = (ident[0] >> 4) & 3
    room = id_length - 1
    if kind == 0:
        return ("managed", uint(ident, 1, offset_size), uint(ident, 1 + offset_size, length_size))
    if kind == 2:
        if room <= 17:
            start, length = 1, (ident[0] & 15) + 1
        else:
            start, length = 2, (((ident[0] & 15) << 8) | ident[1]) + 1
        if start + length > id_length:
            raise ValueError("tiny heap object is longer than its ID")
        return ("tiny", start, length)
    if kind == 1:
        if filtered:
            raise ValueError("huge object of a filtered fractal heap is not supported")
        if room >= o + n:
            where = address(ident, 1, o)
            if where is None:
                raise ValueError("huge heap object at the undefined address")
            return ("huge", where, uint(ident, 1 + o, n))
        return ("key", uint(ident, 1, min(room, 8)))
    raise ValueError("fractal heap ID type 3 is not known")


# ----- extensible array -----


def extensible_array_header_size(o: int, n: int) -> int:
    return 16 + 6 * n + o


class ExtensibleArray(NamedTuple):
    """An extensible array header (``EAHD``).

    Attributes:
        index_elements: Elements held in the index block.
        min_elements: Elements of the smallest data block.
        min_pointers: Data block addresses of the first super block that is a block of its own.
        offset_size: Bytes of the block offset in a super block and a data block.
        blocks: Data block addresses held in the index block.
        first_super: Number of the first super block that has a block; the earlier ones are the index block's data blocks.
        supers: Super blocks in all.
    """

    client: int
    entry_size: int
    max_bits: int
    index_elements: int
    min_elements: int
    min_pointers: int
    page_bits: int
    index_address: Optional[int]
    checksum_ok: bool
    offset_size: int
    blocks: int
    first_super: int
    supers: int


def extensible_array_header(buf: bytes, o: int, n: int) -> ExtensibleArray:
    size = extensible_array_header_size(o, n)
    need(buf, size)
    if buf[:4] != b"EAHD":
        raise ValueError("no EAHD signature at an extensible array address")
    if buf[4] != 0:
        raise ValueError(f"extensible array version {buf[4]} is not supported")
    client, entry, bits, index, low, pointers, page = buf[5], buf[6], buf[7], buf[8], buf[9], buf[10], buf[11]
    if client > 1:
        raise ValueError(f"extensible array client {client} is not known")
    if (entry != o) if client == 0 else not o + 4 < entry <= o + 12:
        raise ValueError(f"extensible array entry size {entry} does not fit client {client}")
    if page > MAX_PAGE_BITS:
        raise ValueError(f"extensible array page bits {page} is out of range")
    low_bits = _log2(low, "extensible array data block size")
    first = 2 * _log2(pointers, "extensible array pointer count")
    if bits > 64 or bits < low_bits or pointers < 2:
        raise ValueError("extensible array parameters are out of range")
    supers = 1 + bits - low_bits
    return ExtensibleArray(
        client,
        entry,
        bits,
        index,
        low,
        pointers,
        page,
        address(buf, 12 + 6 * n, o),
        checksum_ok(buf[:size]),
        (bits + 7) // 8,
        2 * (pointers - 1),
        first,
        supers,
    )


def extensible_array_super(number: int, min_elements: int) -> Tuple[int, int, int]:
    """Super block ``number``: ``(data blocks, elements of each, elements before it past the index block's)``."""
    return 1 << (number // 2), min_elements << ((number + 1) // 2), ((1 << number) - 1) * min_elements


class FixedArray(NamedTuple):
    client: int
    entry_size: int
    page_bits: int
    count: int
    data_address: Optional[int]
    checksum_ok: bool


def fixed_array_header_size(o: int, n: int) -> int:
    return 12 + n + o


def fixed_array_header(buf: bytes, o: int, n: int) -> FixedArray:
    need(buf, fixed_array_header_size(o, n))
    if buf[:4] != b"FAHD":
        raise ValueError("no FAHD signature at a fixed array address")
    if buf[4] != 0:
        raise ValueError(f"fixed array version {buf[4]} is not supported")
    client, entry, bits = buf[5], buf[6], buf[7]
    if client > 1:
        raise ValueError(f"fixed array client {client} is not known")
    if (entry != o) if client == 0 else not o + 4 < entry <= o + 12:
        raise ValueError(f"fixed array entry size {entry} does not fit client {client}")
    if bits > MAX_PAGE_BITS:
        raise ValueError(f"fixed array page bits {bits} is out of range")
    return FixedArray(
        client, entry, bits, uint(buf, 8, n), address(buf, 8 + n, o), checksum_ok(buf[: fixed_array_header_size(o, n)])
    )


def filter_pipeline(body: bytes) -> List[Dict[str, Any]]:
    version, count = uint(body, 0, 1), uint(body, 1, 1)
    if version not in (1, 2):
        raise ValueError(f"filter pipeline version {version} is not supported")
    if count > MAX_FILTERS:
        raise ValueError(f"filter pipeline with {count} filters")
    pos = 8 if version == 1 else 2
    filters = []
    for _ in range(count):
        ident = uint(body, pos, 2)
        pos += 2
        name_length = 0
        if version == 1 or ident >= 256:
            name_length = uint(body, pos, 2)
            pos += 2
        flags, nvalues = uint(body, pos, 2), uint(body, pos + 2, 2)
        pos += 4
        uint(body, pos, name_length)
        name = text(body[pos : pos + name_length].split(b"\x00")[0])
        pos += pad8(name_length) if version == 1 else name_length
        values = [uint(body, pos + 4 * i, 4) for i in range(nvalues)]
        pos += 4 * nvalues + (4 if version == 1 and nvalues % 2 else 0)
        filters.append({"id": ident, "name": name or FILTER_NAMES.get(ident, ""), "flags": flags, "values": values})
    return filters


def fill_value(body: bytes, old: bool) -> Optional[bytes]:
    """The fill value of a Fill Value message, or ``None`` when none is defined."""
    if old:
        size = uint(body, 0, 4)
        uint(body, 4, size)
        return body[4 : 4 + size] if size else None
    version = uint(body, 0, 1)
    if version in (1, 2):
        if version == 2 and not uint(body, 3, 1):
            return None
        pos = 4
    elif version == 3:
        if not uint(body, 1, 1) & 0x20:
            return None
        pos = 2
    else:
        raise ValueError(f"fill value version {version} is not supported")
    size = uint(body, pos, 4)
    uint(body, pos + 4, size)
    return body[pos + 4 : pos + 4 + size] if size else None


class Attribute(NamedTuple):
    name: str
    dtype: Dict[str, Any]
    space: Dict[str, Any]
    data_offset: int


def attribute(body: bytes, n: int) -> Attribute:
    """Attribute message: name, datatype, dataspace, and where its data starts in ``body``."""
    version = uint(body, 0, 1)
    if version not in (1, 2, 3):
        raise ValueError(f"attribute version {version} is not supported")
    if version > 1 and uint(body, 1, 1) & 3:
        raise ValueError("attribute with a shared datatype or dataspace is not supported")
    name_size, type_size, space_size = uint(body, 2, 2), uint(body, 4, 2), uint(body, 6, 2)
    pos = 9 if version == 3 else 8
    step: Callable[[int], int] = pad8 if version == 1 else (lambda size: size)
    uint(body, pos, name_size)
    name = text(body[pos : pos + name_size].split(b"\x00")[0])
    pos += step(name_size)
    uint(body, pos, type_size)
    dtype, _ = datatype(body[pos : pos + type_size])
    pos += step(type_size)
    uint(body, pos, space_size)
    space = dataspace(body[pos : pos + space_size], n)
    pos += step(space_size)
    return Attribute(name, dtype, space, pos)


# ----- values -----


class Vlen(NamedTuple):
    """A variable-length string still in the global heap."""

    length: int
    address: int
    index: int


def string(raw: bytes, padding: Any) -> Any:
    """A fixed or variable-length string value: ``str``, or the bytes when they are not UTF-8."""
    if padding == "spacepad":
        raw = raw.rstrip(b" ")
    elif padding == "nullpad":
        raw = raw.rstrip(b"\x00")
    else:
        raw = raw.split(b"\x00")[0]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw


def decodable(dtype: Dict[str, Any]) -> bool:
    """Whether ``decode`` gives values for ``dtype`` (else the raw bytes are kept)."""
    arrays = False
    for _ in range(MAX_TYPE_DEPTH + 1):
        cls = dtype["class"]
        arrays = arrays or cls == "array"
        if cls == "fixed":
            return "name" in dtype
        if cls == "float":
            return "name" in dtype
        if cls == "string":
            return dtype["size"] > 0
        if cls == "vlen":
            # An array of variable-length strings is kept raw.
            return dtype["kind"] == "string" and not arrays
        if cls not in ("enum", "array"):
            return False
        dtype = dtype["base"]
    return False


def decode(dtype: Dict[str, Any], data: bytes, count: int, o: int) -> List[Any]:
    """``count`` elements of ``dtype`` from ``data``, as a flat list.

    Integers, floats, fixed strings, enumerations of integers (their integer
    values) and arrays of these are decoded. A variable-length string is a
    ``Vlen``. ``decodable(dtype)`` must hold and ``data`` must be ``count *
    dtype["size"]`` bytes.
    """
    dims: List[List[int]] = []
    while dtype["class"] in ("enum", "array"):
        if dtype["class"] == "array":
            dims.append(dtype["dims"])
            count *= element_count(dtype["dims"])
        dtype = dtype["base"]
    cls, size = dtype["class"], dtype["size"]
    if count * size != len(data):
        raise ValueError("value bytes do not match the element count and size")
    values: List[Any]
    if cls in ("fixed", "float"):
        code = _INT_CODES[size] if cls == "fixed" else _FLOAT_CODES[size]
        if cls == "fixed" and not dtype["signed"]:
            code = code.upper()
        values = list(struct.unpack(f"{dtype['order']}{count}{code}", data))
    elif cls == "string":
        values = [string(data[i : i + size], dtype["padding"]) for i in range(0, len(data), size)]
    else:
        if size != 8 + o:
            raise ValueError("variable-length element size does not match the size of offsets")
        values = [
            Vlen(uint(data, i, 4), uint(data, i + 4, o), uint(data, i + 4 + o, 4)) for i in range(0, len(data), size)
        ]
    for shape in reversed(dims):
        values = nest(values, [len(values) // max(1, element_count(shape))] + shape)
    return values


def nest(flat: List[Any], shape: List[int]) -> List[Any]:
    """``flat`` as nested lists of ``shape`` (row-major)."""
    if not element_count(shape):
        return []
    for dim in reversed(shape[1:]):
        flat = [flat[i : i + dim] for i in range(0, len(flat), dim)]
    return flat
