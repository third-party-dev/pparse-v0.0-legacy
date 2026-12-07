"""A small MessagePack encoder for the unit tests (no msgpack library).

``pack(obj)`` uses the shortest format. ``As(name, value)`` forces a format by
its spec name (``As("uint 64", 1)``), ``Ext`` is an extension value and
``Pairs`` a map given as ``(key, value)`` pairs (any keys, duplicates allowed).
Hostile inputs are written as raw bytes, or with ``Raw``.
"""

from __future__ import annotations

import struct
from typing import Any, List, NamedTuple, Tuple


class As(NamedTuple):
    format: str
    value: Any


class Ext(NamedTuple):
    type: int
    data: bytes


class Pairs(NamedTuple):
    items: List[Tuple[Any, Any]]


class Raw(NamedTuple):
    data: bytes


_INTS = {f"uint {8 * w}": (0xCC + i, w, False) for i, w in enumerate((1, 2, 4, 8))}
_INTS.update({f"int {8 * w}": (0xD0 + i, w, True) for i, w in enumerate((1, 2, 4, 8))})
_SIZED = {
    **{f"str {8 * w}": (0xD9 + i, w) for i, w in enumerate((1, 2, 4))},
    **{f"bin {8 * w}": (0xC4 + i, w) for i, w in enumerate((1, 2, 4))},
    **{f"ext {8 * w}": (0xC7 + i, w) for i, w in enumerate((1, 2, 4))},
    "array 16": (0xDC, 2),
    "array 32": (0xDD, 4),
    "map 16": (0xDE, 2),
    "map 32": (0xDF, 4),
}
_FIXEXT = {1: 0xD4, 2: 0xD5, 4: 0xD6, 8: 0xD7, 16: 0xD8}


def _int_format(n: int) -> str:
    if -32 <= n <= 127:
        return "fixint"
    for bits in (8, 16, 32, 64):
        if 0 <= n < 1 << bits:
            return f"uint {bits}"
        if -(1 << (bits - 1)) <= n < 0:
            return f"int {bits}"
    raise ValueError(f"integer out of range: {n}")


def _head(forced: str, kind: str, size: int) -> bytes:
    """Header of a str, bin, array or map of ``size`` bytes or entries."""
    fix = {"str": (0xA0, 32), "array": (0x90, 16), "map": (0x80, 16)}.get(kind)
    if not forced:
        if fix and size < fix[1]:
            forced = "fix" + kind
        else:
            widths = (8, 16, 32) if kind in ("str", "bin") else (16, 32)
            forced = next(f"{kind} {bits}" for bits in widths if size < 1 << bits)
    if forced == "fix" + kind:
        assert fix and size < fix[1]
        return bytes([fix[0] | size])
    first, width = _SIZED[forced]
    return bytes([first]) + size.to_bytes(width, "big")


def pack(obj: Any) -> bytes:
    """Encode ``obj`` (a work list instead of recursion, so any depth is fine)."""
    out = bytearray()
    work: List[Any] = [obj]
    while work:
        value, forced = work.pop(), ""
        if isinstance(value, As):
            forced, value = value
        if isinstance(value, Raw):
            out += value.data
        elif value is None:
            out += b"\xc0"
        elif isinstance(value, bool):
            out += b"\xc3" if value else b"\xc2"
        elif isinstance(value, int):
            fmt = forced or _int_format(value)
            if fmt == "fixint":
                out += struct.pack("b", value)
            else:
                first, width, signed = _INTS[fmt]
                out += bytes([first]) + value.to_bytes(width, "big", signed=signed)
        elif isinstance(value, float):
            single = forced == "float 32"
            out += (b"\xca" if single else b"\xcb") + struct.pack(">f" if single else ">d", value)
        elif isinstance(value, str):
            data = value.encode("utf-8")
            out += _head(forced, "str", len(data)) + data
        elif isinstance(value, bytes):
            out += _head(forced, "bin", len(value)) + value
        elif isinstance(value, Ext):
            size = len(value.data)
            if not forced and size in _FIXEXT:
                out += bytes([_FIXEXT[size]])
            else:
                forced = forced or next(f"ext {bits}" for bits in (8, 16, 32) if size < 1 << bits)
                first, width = _SIZED[forced]
                out += bytes([first]) + size.to_bytes(width, "big")
            out += struct.pack("b", value.type) + value.data
        elif isinstance(value, (list, tuple)) and not isinstance(value, Pairs):
            out += _head(forced, "array", len(value))
            work.extend(reversed(value))
        else:
            items = value.items if isinstance(value, Pairs) else list(value.items())
            out += _head(forced, "map", len(items))
            for key, item in reversed(items):
                work += [item, key]
    return bytes(out)
