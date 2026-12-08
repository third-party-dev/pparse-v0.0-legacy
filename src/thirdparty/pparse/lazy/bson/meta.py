"""BSON 1.1 element layout (docs/formats/FORMAT-bson.md)."""

from __future__ import annotations

from typing import Callable, NamedTuple, Tuple, Union

EXTENSIONS = (".bson",)

# Type byte: name.
TYPES = {
    0x01: "double", 0x02: "string", 0x03: "document", 0x04: "array", 0x05: "binary", 0x06: "undefined",
    0x07: "objectid", 0x08: "bool", 0x09: "datetime", 0x0A: "null", 0x0B: "regex", 0x0C: "dbpointer",
    0x0D: "javascript", 0x0E: "symbol", 0x0F: "code_w_s", 0x10: "int32", 0x11: "timestamp", 0x12: "int64",
    0x13: "decimal128", 0xFF: "minkey", 0x7F: "maxkey",
}  # fmt: skip

_FIXED = {
    "double": 8, "undefined": 0, "objectid": 12, "bool": 1, "datetime": 8, "null": 0, "int32": 4,
    "timestamp": 8, "int64": 8, "decimal128": 16, "minkey": 0, "maxkey": 0,
}  # fmt: skip

# int32 size, terminator.
MIN_DOCUMENT = 5
# int32 size, empty string (5), empty document (5).
MIN_CODE_W_S = 14

# get(offset, n): up to n bytes at offset from the current position.
Get = Callable[[int, int], bytes]


class Short(Exception):
    """The data ends before ``needed`` bytes from the current position."""

    def __init__(self, needed: int) -> None:
        super().__init__(needed)
        self.needed = needed


class Element(NamedTuple):
    """One element.

    Attributes:
        kind: See ``TYPES``.
        key: The raw key, without its NUL.
        offset: Where the value starts, from the element's type byte.
        length: Value length in bytes.
    """

    kind: str
    key: bytes
    offset: int
    length: int


def exact(get: Get, offset: int, n: int) -> bytes:
    data = get(offset, n)
    if len(data) < n:
        raise Short(offset + n)
    return data


def int32(get: Get, offset: int, limit: int) -> int:
    """The int32 at ``offset``, which must end at or before ``limit``."""
    if offset + 4 > limit:
        raise ValueError("BSON size field past the end of its document")
    return int.from_bytes(exact(get, offset, 4), "little", signed=True)


def cstring(get: Get, offset: int, limit: int) -> Tuple[bytes, int]:
    """``(bytes, offset past the NUL)``; the NUL must come before ``limit``."""
    window = 64
    while True:
        want = max(0, min(window, limit - offset))
        data = get(offset, want)
        nul = data.find(0)
        if nul >= 0:
            return data[:nul], offset + nul + 1
        if len(data) < want:
            raise Short(offset + len(data) + 1)
        if want >= limit - offset:
            raise ValueError("unterminated BSON cstring")
        window *= 4


def string_end(get: Get, offset: int, limit: int) -> int:
    """Check the string (int32 length, bytes, NUL) at ``offset``; return the offset past it."""
    length = int32(get, offset, limit)
    end = offset + 4 + length
    if length < 1 or end > limit:
        raise ValueError(f"bad BSON string length {length}")
    if exact(get, end - 1, 1) != b"\x00":
        raise ValueError("BSON string not NUL terminated")
    return end


def document_size(get: Get, offset: int, limit: Union[int, None] = None) -> int:
    """The declared size of the document at ``offset``; it must end at or before ``limit``."""
    size = int32(get, offset, offset + 4 if limit is None else limit)
    if size < MIN_DOCUMENT or (limit is not None and offset + size > limit):
        raise ValueError(f"bad BSON document size {size}")
    return size


def element(get: Get, limit: int) -> Element:
    """Decode the layout of the element at offset 0, which must end at or before ``limit``.

    The value is checked to be there, but only its length fields and string
    terminators are read.

    Raises:
        Short: If the data ends inside the element.
        ValueError: If the element is malformed.
    """
    first = exact(get, 0, 1)[0]
    kind = TYPES.get(first)
    if kind is None:
        raise ValueError(f"unknown BSON element type 0x{first:02x}")
    key, start = cstring(get, 1, limit)

    if kind in _FIXED:
        end = start + _FIXED[kind]
    elif kind in ("string", "javascript", "symbol"):
        end = string_end(get, start, limit)
    elif kind in ("document", "array"):
        end = start + document_size(get, start, limit)
    elif kind == "binary":
        length = int32(get, start, limit)
        if length < 0:
            raise ValueError(f"bad BSON binary length {length}")
        end = start + 5 + length
    elif kind == "regex":
        end = cstring(get, cstring(get, start, limit)[1], limit)[1]
    elif kind == "dbpointer":
        end = string_end(get, start, limit) + 12
    else:  # code_w_s
        total = int32(get, start, limit)
        if total < MIN_CODE_W_S:
            raise ValueError(f"bad BSON code_w_s length {total}")
        end = start + total

    if end > limit:
        raise ValueError(f"BSON {kind} runs past the end of its document")
    # A document is allowed to be cut: it is parsed as far as it goes.
    if end > start and kind not in ("document", "array") and not get(end - 1, 1):
        raise Short(end)
    if kind == "bool" and exact(get, start, 1)[0] > 1:
        raise ValueError("bad BSON bool")
    return Element(kind, key, start, end - start)
