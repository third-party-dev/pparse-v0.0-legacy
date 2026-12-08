"""A small BSON encoder for the unit tests (no bson library).

``doc(value)`` encodes a dict, or a list of ``(key, value)`` pairs (duplicates
allowed). ``E(type, payload)`` is any element value given as raw payload bytes,
``Bin`` a binary with a subtype. The encoder is a loop, so depth is unlimited.
"""

from __future__ import annotations

import struct
from typing import Any, List, NamedTuple


class E(NamedTuple):
    type: int
    payload: bytes = b""


class Bin(NamedTuple):
    subtype: int
    data: bytes


def i32(n: int) -> bytes:
    return struct.pack("<i", n)


def string(text: Any) -> bytes:
    data = text if isinstance(text, bytes) else text.encode()
    return i32(len(data) + 1) + data + b"\x00"


def binary(data: bytes, subtype: int = 0) -> E:
    return E(0x05, i32(len(data)) + bytes([subtype]) + data)


def _scalar(value: Any) -> E:
    if isinstance(value, E):
        return value
    if isinstance(value, Bin):
        return binary(value.data, value.subtype)
    if value is None:
        return E(0x0A)
    if isinstance(value, bool):
        return E(0x08, bytes([value]))
    if isinstance(value, int):
        if -(2**31) <= value < 2**31:
            return E(0x10, i32(value))
        return E(0x12, struct.pack("<q", value))
    if isinstance(value, float):
        return E(0x01, struct.pack("<d", value))
    if isinstance(value, str):
        return E(0x02, string(value))
    if isinstance(value, bytes):
        return binary(value)
    raise TypeError(type(value))


def _items(value: Any, array: bool) -> List[Any]:
    if array:
        return [(str(i), v) for i, v in enumerate(value)]
    return list(value.items() if isinstance(value, dict) else value)


def doc(value: Any, array: bool = False) -> bytes:
    # Each frame: remaining items, encoded elements, header to prefix in the parent.
    stack = [(iter(_items(value, array)), [], b"")]
    while True:
        items, parts, header = stack[-1]
        for key, item in items:
            name = (key if isinstance(key, bytes) else key.encode()) + b"\x00"
            if isinstance(item, (dict, list)):
                is_array = isinstance(item, list)
                stack.append((iter(_items(item, is_array)), [], bytes([4 if is_array else 3]) + name))
                break
            element = _scalar(item)
            parts.append(bytes([element.type]) + name + element.payload)
        else:
            stack.pop()
            body = b"".join(parts)
            encoded = i32(len(body) + 5) + body + b"\x00"
            if not stack:
                return encoded
            stack[-1][1].append(header + encoded)
