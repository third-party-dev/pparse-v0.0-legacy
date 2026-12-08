"""UBJSON Draft 12 layout (docs/formats/FORMAT-ubjson.md)."""

from __future__ import annotations

from typing import Callable, NamedTuple, Tuple

EXTENSIONS = (".ubj", ".ubjson")

# Markers of fixed-width values: payload width.
WIDTHS = {"Z": 0, "N": 0, "T": 0, "F": 0, "i": 1, "U": 1, "I": 2, "l": 4, "L": 8, "d": 4, "D": 8, "C": 1}
INTEGERS = "iUIlL"
# Element types whose arrays are one packed block: dtype name (values are big-endian).
DTYPES = {
    "i": "int8", "U": "uint8", "I": "int16", "l": "int32", "L": "int64",
    "d": "float32", "D": "float64", "C": "char",
}  # fmt: skip
# Element types that take no bytes.
EMPTY = "ZTFN"
MARKERS = frozenset(WIDTHS) | frozenset("SH[{")

# No data is this long; larger sizes cannot be a truncated file.
MAX_SIZE = 2**62

# get(offset, n): up to n bytes at offset from the current position.
Get = Callable[[int, int], bytes]


class Short(Exception):
    """The data ends before ``needed`` bytes from the current position."""

    def __init__(self, needed: int) -> None:
        super().__init__(needed)
        self.needed = needed


class Item(NamedTuple):
    """One value, without its marker.

    Attributes:
        kind: ``scalar``, ``string``, ``high``, ``array`` or ``object`` (parsed
            element by element), ``typed`` (a packed array) or ``repeat`` (an
            array whose type takes no bytes).
        offset: Where the payload starts; for a container, past its header.
        length: Payload bytes (0 for a container, whose elements follow).
        dtype: The ``$`` type of a container, or ``""``.
        count: The ``#`` count of a container, or -1.
    """

    kind: str
    offset: int
    length: int
    dtype: str = ""
    count: int = -1


def exact(get: Get, offset: int, n: int) -> bytes:
    data = get(offset, n)
    if len(data) < n:
        raise Short(offset + n)
    return data


def marker(get: Get, offset: int) -> str:
    return chr(exact(get, offset, 1)[0])


def integer(get: Get, offset: int) -> Tuple[int, int]:
    """A length or count (integer marker and value): ``(value, offset past it)``."""
    kind = marker(get, offset)
    if kind not in INTEGERS:
        raise ValueError(f"bad UBJSON length marker {kind!r}")
    width = WIDTHS[kind]
    value = int.from_bytes(exact(get, offset + 1, width), "big", signed=kind != "U")
    if value < 0 or value > MAX_SIZE:
        raise ValueError(f"bad UBJSON length {value}")
    return value, offset + 1 + width


def present(get: Get, offset: int, length: int) -> None:
    """Check that ``length`` bytes are there by reading only the last one."""
    if length and not get(offset + length - 1, 1):
        raise Short(offset + length)


def item(get: Get, kind: str, offset: int) -> Item:
    """Decode the layout of the value of type ``kind`` whose body starts at ``offset``.

    Raises:
        Short: If the data ends inside it (a container: inside its header).
        ValueError: If it is malformed.
    """
    if kind in WIDTHS:
        data = exact(get, offset, WIDTHS[kind])
        if kind == "C" and data[0] > 127:
            raise ValueError("UBJSON char above 127")
        return Item("scalar", offset, len(data))
    if kind in ("S", "H"):
        length, start = integer(get, offset)
        present(get, start, length)
        return Item("string" if kind == "S" else "high", start, length)
    if kind not in ("[", "{"):
        raise ValueError(f"unknown UBJSON marker {kind!r}")

    name = "array" if kind == "[" else "object"
    dtype, count = "", -1
    head = marker(get, offset)
    if head == "$":
        dtype = marker(get, offset + 1)
        if dtype not in MARKERS:
            raise ValueError(f"unknown UBJSON container type {dtype!r}")
        offset += 2
        head = marker(get, offset)
        if head != "#":
            raise ValueError("UBJSON container type without a count")
    if head == "#":
        count, offset = integer(get, offset + 1)
    if name == "array" and dtype and dtype in DTYPES:
        length = count * WIDTHS[dtype]
        if length > MAX_SIZE:
            raise ValueError(f"UBJSON array of {length} bytes")
        present(get, offset, length)
        return Item("typed", offset, length, dtype, count)
    if name == "array" and dtype and dtype in EMPTY:
        return Item("repeat", offset, 0, dtype, count)
    return Item(name, offset, 0, dtype, count)
