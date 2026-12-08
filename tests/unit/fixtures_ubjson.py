"""A small UBJSON encoder for the unit tests (no ubjson library).

``ubj(value)`` writes unoptimized containers and the smallest integer type.
``Typed`` is a packed array, ``High`` a high-precision number, ``Pairs`` an
object with any keys, ``Raw`` bytes written as they are. The encoder is a loop,
so depth is unlimited.
"""

from __future__ import annotations

import struct
from typing import Any, List, NamedTuple, Tuple


class Typed(NamedTuple):
    dtype: str
    values: List[Any]


class High(NamedTuple):
    digits: str


class Pairs(NamedTuple):
    items: List[Tuple[str, Any]]


class Raw(NamedTuple):
    data: bytes


CODES = {"i": "b", "U": "B", "I": "h", "l": "i", "L": "q", "d": "f", "D": "d"}


def number(kind: str, value: Any) -> bytes:
    return struct.pack(">" + CODES[kind], value)


def integer(n: int) -> bytes:
    """Marker and value, as used for lengths and counts too."""
    for kind, low, high in (("i", -128, 128), ("U", 0, 256), ("I", -(2**15), 2**15), ("l", -(2**31), 2**31)):
        if low <= n < high:
            return kind.encode() + number(kind, n)
    return b"L" + number("L", n)


def text(value: Any) -> bytes:
    data = value if isinstance(value, bytes) else value.encode()
    return integer(len(data)) + data


def typed_data(value: Typed) -> bytes:
    if value.dtype == "C":
        return "".join(value.values).encode()
    return b"".join(number(value.dtype, v) for v in value.values)


def _scalar(value: Any) -> bytes:
    if isinstance(value, Raw):
        return value.data
    if value is None:
        return b"Z"
    if isinstance(value, bool):
        return b"T" if value else b"F"
    if isinstance(value, int):
        return integer(value)
    if isinstance(value, float):
        return b"D" + number("D", value)
    if isinstance(value, str):
        return b"S" + text(value)
    if isinstance(value, High):
        return b"H" + text(value.digits)
    if isinstance(value, Typed):
        return b"[$" + value.dtype.encode() + b"#" + integer(len(value.values)) + typed_data(value)
    raise TypeError(type(value))


def ubj(value: Any) -> bytes:
    out: List[bytes] = []
    stack: List[Any] = [(False, value)]
    while stack:
        literal, item = stack.pop()
        if literal:
            out.append(item)
        elif isinstance(item, (dict, Pairs, list)):
            is_list = isinstance(item, list)
            entries = [(None, v) for v in item] if is_list else (item.items() if isinstance(item, dict) else item.items)
            parts: List[Any] = [(True, b"[" if is_list else b"{")]
            for key, child in entries:
                if not is_list:
                    parts.append((True, text(key)))
                parts.append((False, child))
            parts.append((True, b"]" if is_list else b"}"))
            stack.extend(reversed(parts))
        else:
            out.append(_scalar(item))
    return b"".join(out)
