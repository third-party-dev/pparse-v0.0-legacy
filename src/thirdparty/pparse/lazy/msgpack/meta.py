"""MessagePack type bytes (docs/formats/FORMAT-msgpack.md, "Structures")."""

from __future__ import annotations

import struct
from typing import NamedTuple, Optional, Tuple

EXTENSIONS = (".msgpack", ".mpack", ".mpk")

TIMESTAMP_EXT_TYPE = -1


class Format(NamedTuple):
    """What the first byte of an element says.

    Attributes:
        name: Format name in the spec (``"map 16"``).
        kind: ``nil``, ``bool``, ``int``, ``float``, ``str``, ``bin``, ``ext``, ``array``, ``map``
            or ``invalid``.
        header_len: Bytes before the body: type byte, length or count field, ext type.
        size_len: Width of the big-endian length or count field after the type byte (0: none).
        size: Body length or entry count when there is no such field.
    """

    name: str
    kind: str
    header_len: int = 1
    size_len: int = 0
    size: int = 0


class Header(NamedTuple):
    """One decoded element header.

    Attributes:
        kind: See ``Format.kind``.
        header_len: Bytes before the body.
        body_len: Bytes of the body (0 for containers, whose body is their children).
        children: Elements that follow as children (2 per map entry).
    """

    kind: str
    header_len: int
    body_len: int
    children: int


def _build_formats() -> Tuple[Format, ...]:
    table = {}
    for byte in range(0x00, 0x80):
        table[byte] = Format("positive fixint", "int")
    for count in range(16):
        table[0x80 + count] = Format("fixmap", "map", size=count)
        table[0x90 + count] = Format("fixarray", "array", size=count)
    for length in range(32):
        table[0xA0 + length] = Format("fixstr", "str", size=length)
    table[0xC0] = Format("nil", "nil")
    table[0xC1] = Format("never used", "invalid")
    table[0xC2] = Format("false", "bool")
    table[0xC3] = Format("true", "bool")
    for i, width in enumerate((1, 2, 4)):
        bits = 8 * width
        table[0xC4 + i] = Format(f"bin {bits}", "bin", 1 + width, width)
        table[0xC7 + i] = Format(f"ext {bits}", "ext", 2 + width, width)
        table[0xD9 + i] = Format(f"str {bits}", "str", 1 + width, width)
    table[0xCA] = Format("float 32", "float", size=4)
    table[0xCB] = Format("float 64", "float", size=8)
    for i, width in enumerate((1, 2, 4, 8)):
        table[0xCC + i] = Format(f"uint {8 * width}", "int", size=width)
        table[0xD0 + i] = Format(f"int {8 * width}", "int", size=width)
    for i, length in enumerate((1, 2, 4, 8, 16)):
        table[0xD4 + i] = Format(f"fixext {length}", "ext", 2, size=length)
    for i, width in enumerate((2, 4)):
        table[0xDC + i] = Format(f"array {8 * width}", "array", 1 + width, width)
        table[0xDE + i] = Format(f"map {8 * width}", "map", 1 + width, width)
    for byte in range(0xE0, 0x100):
        table[byte] = Format("negative fixint", "int")
    return tuple(table[byte] for byte in range(0x100))


# Indexed by the first byte.
FORMATS = _build_formats()


def header(buf: bytes, pos: int = 0) -> Optional[Header]:
    """Decode the element header at ``buf[pos:]``.

    Only the header has to be in ``buf``; the body may run past its end.

    Returns:
        The header, or ``None`` if ``buf`` ends inside it.

    Raises:
        ValueError: If the type byte is ``0xc1``.
    """
    if pos >= len(buf):
        return None
    fmt = FORMATS[buf[pos]]
    if fmt.kind == "invalid":
        raise ValueError(f"invalid MessagePack type byte 0x{buf[pos]:02x}")
    if pos + fmt.header_len > len(buf):
        return None
    size = fmt.size
    if fmt.size_len:
        size = int.from_bytes(buf[pos + 1 : pos + 1 + fmt.size_len], "big")
    if fmt.kind == "array":
        return Header(fmt.kind, fmt.header_len, 0, size)
    if fmt.kind == "map":
        return Header(fmt.kind, fmt.header_len, 0, 2 * size)
    return Header(fmt.kind, fmt.header_len, size, 0)


def ext_type(buf: bytes, pos: int, head: Header) -> int:
    """The signed type of the ext element whose header ``head`` starts at ``buf[pos]``."""
    value = buf[pos + head.header_len - 1]
    return value - 0x100 if value > 0x7F else value


def decode_timestamp(payload: bytes) -> Tuple[int, int]:
    """Decode the payload of a Timestamp ext (type -1).

    Returns:
        ``(seconds since the epoch, nanoseconds)``.

    Raises:
        ValueError: If the length is not 4, 8 or 12, or the nanoseconds exceed 999,999,999.
    """
    if len(payload) == 4:
        seconds, nanoseconds = struct.unpack(">I", payload)[0], 0
    elif len(payload) == 8:
        value = struct.unpack(">Q", payload)[0]
        seconds, nanoseconds = value & ((1 << 34) - 1), value >> 34
    elif len(payload) == 12:
        nanoseconds, seconds = struct.unpack(">Iq", payload)
    else:
        raise ValueError(f"timestamp payload must be 4, 8 or 12 bytes, got {len(payload)}")
    if nanoseconds > 999_999_999:
        raise ValueError(f"timestamp nanoseconds out of range: {nanoseconds}")
    return seconds, nanoseconds
