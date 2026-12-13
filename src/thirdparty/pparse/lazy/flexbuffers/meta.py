"""FlexBuffers type codes and layout rules (docs/formats/FORMAT-flexbuffers.md).

Everything here is pure: helpers get the few bytes they decode, never the buffer.
"""

from __future__ import annotations

import struct
from typing import Any, List, Optional, Tuple

NULL, INT, UINT, FLOAT, KEY, STRING, INDIRECT_INT, INDIRECT_UINT, INDIRECT_FLOAT = range(9)
MAP, VECTOR, VECTOR_INT, VECTOR_UINT, VECTOR_FLOAT, VECTOR_KEY, VECTOR_STRING_DEPRECATED = range(9, 16)
FIXED_FIRST, FIXED_LAST = 16, 24
BLOB, BOOL, VECTOR_BOOL = 25, 26, 36

WIDTHS = (1, 2, 4, 8)

NAMES = {
    NULL: "null", INT: "int", UINT: "uint", FLOAT: "float", KEY: "key", STRING: "string",
    INDIRECT_INT: "indirect_int", INDIRECT_UINT: "indirect_uint", INDIRECT_FLOAT: "indirect_float",
    MAP: "map", VECTOR: "vector", VECTOR_INT: "vector_int", VECTOR_UINT: "vector_uint",
    VECTOR_FLOAT: "vector_float", VECTOR_KEY: "vector_key", VECTOR_STRING_DEPRECATED: "vector_string",
    BLOB: "blob", BOOL: "bool", VECTOR_BOOL: "vector_bool",
}  # fmt: skip
for _code in range(FIXED_FIRST, FIXED_LAST + 1):
    NAMES[_code] = f"vector_{('int', 'uint', 'float')[(_code - 16) % 3]}{(_code - 16) // 3 + 2}"

INLINE = frozenset((NULL, INT, UINT, FLOAT, BOOL))
INDIRECT = {INDIRECT_INT: INT, INDIRECT_UINT: UINT, INDIRECT_FLOAT: FLOAT}
KEY_VECTORS = frozenset((VECTOR_KEY, VECTOR_STRING_DEPRECATED))


def packed(byte: int) -> Tuple[int, int]:
    """``(type code, byte width)`` of a packed type byte."""
    return byte >> 2, 1 << (byte & 3)


def typed_vector(ftype: int) -> Optional[Tuple[int, Optional[int]]]:
    """``(element type, fixed length or None)`` of a typed vector of scalars, else ``None``."""
    if ftype in (VECTOR_INT, VECTOR_UINT, VECTOR_FLOAT):
        return ftype - 10, None
    if ftype == VECTOR_BOOL:
        return BOOL, None
    if FIXED_FIRST <= ftype <= FIXED_LAST:
        return (ftype - FIXED_FIRST) % 3 + 1, (ftype - FIXED_FIRST) // 3 + 2
    return None


def prefix_len(ftype: int, width: int) -> int:
    """Bytes before the target that belong to the structure."""
    if ftype == MAP:
        return 3 * width
    if ftype in (STRING, BLOB, VECTOR, VECTOR_INT, VECTOR_UINT, VECTOR_FLOAT, VECTOR_BOOL) or ftype in KEY_VECTORS:
        return width
    return 0


def uint(data: bytes) -> int:
    return int.from_bytes(data, "little")


def float_ok(element_type: int, width: int) -> bool:
    """Floats of width 1 and 2 have no defined encoding."""
    return element_type != FLOAT or width >= 4


def scalar(ftype: int, data: bytes) -> Any:
    """Decode an inline (or indirect) scalar from its ``len(data)`` bytes."""
    if ftype == NULL:
        return None
    if ftype == BOOL:
        return any(data)
    if ftype == INT:
        return int.from_bytes(data, "little", signed=True)
    if ftype == UINT:
        return int.from_bytes(data, "little")
    return struct.unpack("<f" if len(data) == 4 else "<d", data)[0]


_FORMATS = {
    INT: {1: "b", 2: "h", 4: "i", 8: "q"},
    UINT: {1: "B", 2: "H", 4: "I", 8: "Q"},
    FLOAT: {4: "f", 8: "d"},
    BOOL: {1: "B", 2: "H", 4: "I", 8: "Q"},
}


def scalars(element_type: int, width: int, data: bytes) -> List[Any]:
    """The elements of a typed vector as Python numbers."""
    values = struct.unpack(f"<{len(data) // width}{_FORMATS[element_type][width]}", data)
    return [bool(v) for v in values] if element_type == BOOL else list(values)


def root(tail: bytes, size: int) -> Optional[Tuple[int, int, int]]:
    """``(root width, packed type byte, root slot offset)`` from the last bytes of ``size`` bytes of data.

    ``None`` when no FlexBuffers root can be there.
    """
    if size < 3 or len(tail) < 2:
        return None
    width, kind = tail[-1], tail[-2]
    if width not in WIDTHS or width + 2 > size:
        return None
    return width, kind, size - 2 - width
